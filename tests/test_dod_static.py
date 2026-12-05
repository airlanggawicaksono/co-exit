"""Static DoD gates (PLAN_v1 sec. 8 rows 2, 13, 14, 15, 18 with PLAN_v1_1 A2, A6, N5, N8, minors 4, 5, 17).

Select one gate with -k:

| -k        | DoD | Gate                                                                                  |
|-----------|-----|---------------------------------------------------------------------------------------|
| py310     | 14  | Board-side files parse as Python 3.10, use no 3.11+ API and no tomllib or tomli       |
| imports   | 13  | Banned third-party imports                                                            |
| knob      | 18  | Number literals outside the ignore set and allow.toml [knob]; config fields defaults  |
| secret    | 15  | Secret patterns in repo text files, minus allow.toml [secret]                         |
| forbidden | 15  | Files that must never be tracked                                                      |
| scope     | 2   | Files under src, tests, tools, configs equal the plan list (0 missing, 0 extra)       |

Repo files = `git ls-files --cached --others --exclude-standard`: tracked files plus new files that are not
ignored, so a gate fails before a bad file is committed. Each checker has a self-test on small snippets, so a
checker that stops detecting fails as well. Findings never print the matched secret text.
"""

import ast
import functools
import re
import subprocess
from collections.abc import Iterable, Iterator
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
ALLOW_TOML = ROOT / "tools" / "dod" / "allow.toml"


def _under(path: str, prefixes: tuple[str, ...]) -> bool:
    """Return True when path equals an entry, or lies below an entry that ends with "/" ("" = every path)."""
    return any(path == p or ((not p or p.endswith("/")) and path.startswith(p)) for p in prefixes)


@functools.cache
def _repo_files() -> tuple[str, ...]:
    """Return the sorted repo-relative paths of tracked and new non-ignored files that exist on disk."""
    cmd = ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout.decode("utf-8")
    return tuple(sorted({p for p in out.split("\0") if p and (ROOT / p).is_file()}))


def _files_under(prefixes: tuple[str, ...], suffix: str) -> list[str]:
    """Return the repo files with the suffix below one of the prefixes."""
    return [p for p in _repo_files() if p.endswith(suffix) and _under(p, prefixes)]


def _read(path: str) -> str:
    """Return the UTF-8 text of a repo file."""
    return (ROOT / path).read_text(encoding="utf-8")


def _allow(section: str) -> dict[str, str]:
    """Return one table of tools/dod/allow.toml after checking that every entry has a reason."""
    with ALLOW_TOML.open("rb") as fh:
        table = tomllib.load(fh)[section]
    empty = sorted(k for k, why in table.items() if not (isinstance(why, str) and why.strip()))
    assert empty == [], f"allow.toml [{section}] entries without a reason: {empty}"
    return table


# ================================================================ py310 (DoD 14, minor 4, A2)
# Port of the legacy checker (extract dfb57f0 exp2/tests/test_py310_compat.py:19-98) plus tomli (A2).
# ast.parse(feature_version=(3, 10)) on 3.13 still accepts PEP 701 f-strings, hence the f-string check.
FEATURE_VERSION = (3, 10)
PY310_SCOPE = (
    "src/coexit/__init__.py",  # imported by every coexit import
    "src/coexit/core/",
    "src/coexit/shared/",
    "src/coexit/board/",
    "src/coexit/sim_grid.py",
    # The board runs these under its Python 3.10 venv (DoD 14 board command).
    "conftest.py",
    "tests/rig.py",
    "tests/test_dod_c1_decisions.py",
    "tests/test_dod_c5_serving.py",
    "tests/test_dod_simulator.py",
    "tests/test_e2e_fake_run.py",
)
FORBIDDEN_ATTRS = frozenset(
    {
        ("datetime", "UTC"),
        ("typing", "Self"),
        ("typing", "override"),
        ("math", "cbrt"),
        ("numpy", "trapz"),
        ("numpy", "trapezoid"),
        ("itertools", "batched"),
    }
)
FORBIDDEN_MODULES = frozenset({"tomllib", "tomli"})  # A2: the board side reads JSON only
FORBIDDEN_NAMES = frozenset({"ExceptionGroup", "BaseExceptionGroup"})


def _quote_of(segment: str) -> str | None:
    """Return the opening quote (single, double or triple) of a string literal source segment."""
    s = segment.lstrip("rRbBfFuU")
    if s[:3] in ('"""', "'''"):
        return s[:3]
    return s[:1] if s[:1] in ("'", '"') else None


def _same_quote_clash(outer: str | None, inner: str | None) -> bool:
    """Return True when `inner` cannot sit inside an f-string expression quoted with `outer` on 3.10."""
    if outer is None or inner is None or outer[0] != inner[0]:
        return False
    return len(outer) == 1 or len(inner) == 3


def _fstring_findings(tree: ast.AST, src: str) -> list[tuple[int, str]]:
    """Return the PEP 701 f-string constructs (3.12+ only) as (line, problem)."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        outer = _quote_of(ast.get_source_segment(src, node) or "")
        for fv in (v for v in node.values if isinstance(v, ast.FormattedValue)):
            if "\\" in (ast.get_source_segment(src, fv.value) or ""):
                out.append((fv.value.lineno, "backslash inside f-string expression (3.12+ only)"))
            for sub in ast.walk(fv.value):
                is_str = isinstance(sub, ast.JoinedStr) or (
                    isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                )
                if is_str and _same_quote_clash(outer, _quote_of(ast.get_source_segment(src, sub) or "")):
                    out.append((sub.lineno, "f-string nested with the same quote (3.12+ only)"))
    return out


def _from_findings(node: ast.ImportFrom) -> list[tuple[int, str]]:
    """Return the forbidden parts of one `from x import y` statement."""
    top = (node.module or "").split(".")[0]
    out = [(node.lineno, f"import from {node.module}")] if top in FORBIDDEN_MODULES else []
    for a in node.names:
        if (top, a.name) in FORBIDDEN_ATTRS:
            out.append((node.lineno, f"from {node.module} import {a.name}"))
        if a.name in FORBIDDEN_NAMES:
            out.append((node.lineno, f"import of {a.name}"))
    return out


def _import_findings(tree: ast.AST) -> tuple[list[tuple[int, str]], dict[str, str]]:
    """Return the forbidden imports and the map local name -> imported top-level module."""
    found: list[tuple[int, str]] = []
    alias: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                alias[a.asname or top] = top
                if top in FORBIDDEN_MODULES:
                    found.append((node.lineno, f"import {a.name}"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            found += _from_findings(node)
    return found, alias


def _usage_findings(tree: ast.AST, alias: dict[str, str]) -> list[tuple[int, str]]:
    """Return uses of forbidden attributes and names, and `except*` blocks."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            mod = alias.get(node.value.id)
            if (mod, node.attr) in FORBIDDEN_ATTRS:
                found.append((node.lineno, f"{mod}.{node.attr}"))
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            found.append((node.lineno, f"name {node.id}"))
        elif type(node).__name__ == "TryStar":
            found.append((node.lineno, "except* (3.11+ only)"))
    return found


def scan_py310(src: str, filename: str = "<src>") -> list[str]:
    """Return 'file:line: problem' strings for constructs that Python 3.10 rejects; empty means clean."""
    try:
        tree = ast.parse(src, filename=filename, feature_version=FEATURE_VERSION)
    except SyntaxError as exc:
        return [f"{filename}:{exc.lineno}: syntax not valid on 3.10: {exc.msg}"]
    found, alias = _import_findings(tree)
    found += _usage_findings(tree, alias) + _fstring_findings(tree, src)
    return [f"{filename}:{line}: {msg}" for line, msg in sorted(found)]


BAD_SNIPPETS = {
    "tomllib": "import tomllib\n",
    "tomllib_from": "from tomllib import loads\n",
    "tomli": "import tomli\n",
    "tomli_from": "from tomli import loads\n",
    "datetime_UTC": "import datetime\nx = datetime.UTC\n",
    "datetime_UTC_from": "from datetime import UTC\n",
    "typing_Self": "import typing\nS = typing.Self\n",
    "typing_Self_from": "from typing import Self\n",
    "typing_override": "from typing import override\n",
    "typing_override_attr": "import typing as t\n" + "@t.override\ndef f(): pass\n",  # split: email pattern
    "math_cbrt": "import math\nx = math.cbrt(8)\n",
    "np_trapz": "import numpy as np\nx = np.trapz([1], [1])\n",
    "numpy_trapz": "import numpy\nx = numpy.trapz([1], [1])\n",
    "np_trapezoid": "import numpy as np\nx = np.trapezoid([1], [1])\n",
    "np_trapz_from": "from numpy import trapz\n",
    "itertools_batched": "import itertools\nx = list(itertools.batched([1], 1))\n",
    "itertools_batched_from": "from itertools import batched\n",
    "ExceptionGroup": "x = ExceptionGroup('m', [ValueError()])\n",
    "BaseExceptionGroup": "raise BaseExceptionGroup('m', [ValueError()])\n",
    "except_star": "try:\n    pass\nexcept* ValueError:\n    pass\n",
    "pep695_def": "def f[T](x: T) -> T:\n    return x\n",
    "type_statement": "type X = int\n",
    "fstring_same_double": 'd = {"k": 1}\nx = f"{d["k"]}"\n',
    "fstring_same_single": "d = {'k': 1}\nx = f'{d['k']}'\n",
    "fstring_triple_nested_triple": 'x = f"""{"""a"""}"""\n',
    "fstring_nested_fstring": 'x = f"{f"{1}"}"\n',
    "fstring_backslash": "x = f\"{'\\n'.join([])}\"\n",
}

GOOD_SOURCE = '''
import math
import numpy as np
from datetime import datetime, timezone
from itertools import islice
from typing import Optional


def trapezoid(t, y):
    return sum((t[i + 1] - t[i]) * (y[i + 1] + y[i]) / 2 for i in range(len(t) - 1))


d = {"k": 1}
a = f"{d['k']}"
b = f'{d["k"]}'
c = f"""{d["k"]}"""
e = f"{d['k']:>4} {math.sqrt(4)!r}"
n = chr(10)
g = f"{n.join(['a', 'b'])}"
now = datetime.now(timezone.utc)
arr = np.sum(np.asarray([1.0, 2.0]))
try:
    pass
except (ValueError, KeyError):
    pass
match d:
    case {"k": 1}:
        pass
'''


@pytest.mark.parametrize("name", sorted(BAD_SNIPPETS))
def test_py310_checker_flags_bad_snippet(name):
    """The checker flags every forbidden construct."""
    assert scan_py310(BAD_SNIPPETS[name], filename=name), f"checker missed {name}"


def test_py310_checker_accepts_clean_source():
    """The checker accepts 3.10-clean source."""
    assert scan_py310(GOOD_SOURCE) == []


def test_py310_checker_reports_file_and_line():
    """A finding names the file and the line."""
    assert scan_py310("x = 1\nimport tomllib\n", filename="demo.py") == ["demo.py:2: import tomllib"]


def test_py310_board_side_files_clean():
    """Every board-side file is Python 3.10 clean."""
    found = [f for p in _files_under(PY310_SCOPE, ".py") for f in scan_py310(_read(p), filename=p)]
    assert found == [], "\n".join(found)


# ================================================================ imports (DoD 13 static part)
TORCH_FAMILY = frozenset({"torch", "transformers", "cv2", "datasets"})
BOARD_SIDE = ("src/coexit/__init__.py", "src/coexit/core/", "src/coexit/shared/", "src/coexit/board/")
BANNED_IMPORTS = (
    # (top-level modules, files the ban applies to, files exempt from it, reason)
    (TORCH_FAMILY, ("",), ("src/coexit/board/families/",), "allowed only in src/coexit/board/families"),
    (frozenset({"pandas", "scipy", "sklearn"}), ("src/",), (), "not used in src (PLAN_v1 D1, sec. 4g)"),
    (frozenset({"matplotlib"}), (*BOARD_SIDE, "src/coexit/sim_grid.py"), (), "board side (PLAN_v1 sec. 1.2)"),
)


def _imported_tops(tree: ast.AST) -> list[tuple[int, str]]:
    """Return (line, top-level module) of every absolute import."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name.split(".")[0]) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            out.append((node.lineno, node.module.split(".")[0]))
    return out


def scan_imports(src: str, path: str) -> list[str]:
    """Return 'file:line: import x (reason)' strings for banned imports of one file."""
    found = []
    for line, top in _imported_tops(ast.parse(src, filename=path)):
        for modules, applies, exempt, why in BANNED_IMPORTS:
            if top in modules and _under(path, applies) and not _under(path, exempt):
                found.append(f"{path}:{line}: import {top} ({why})")
    return found


def test_imports_checker_flags_banned_modules():
    """The checker applies each ban only where the plan puts it."""
    assert scan_imports("import torch.nn\n", "src/coexit/core/x.py")
    assert scan_imports("from transformers import AutoModel\n", "tests/x.py")
    assert scan_imports("import torch\n", "src/coexit/board/families/bert.py") == []
    assert scan_imports("from pandas import DataFrame\n", "src/coexit/analysis/x.py")
    assert scan_imports("import scipy.stats\n", "tools/x.py") == []
    assert scan_imports("import matplotlib.pyplot as plt\n", "src/coexit/board/x.py")
    assert scan_imports("import matplotlib\n", "src/coexit/analysis/figures/x.py") == []
    assert scan_imports("from . import torch\n", "src/coexit/core/x.py") == []


def test_imports_no_banned_module():
    """No repo Python file outside paper/ imports a banned module."""
    files = [p for p in _repo_files() if p.endswith(".py") and not p.startswith("paper/")]
    found = [f for p in files for f in scan_imports(_read(p), p)]
    assert found == [], "\n".join(found)


# ================================================================ knob (DoD 18, A6, N5)
KNOB_SCOPE = (
    "src/coexit/core/",
    "src/coexit/board/",
    "src/coexit/sim_grid.py",
    "src/coexit/analysis/numbers/",
    "src/coexit/analysis/figures/style.py",  # takes its values from configs/analysis.toml (A6)
)
KNOB_IGNORE = frozenset({0, 1, -1, 2, 100, 1e3, 1e6, 1e9, 1e-3, 1e-9, 1e-12})  # unit and tolerance constants
CONFIG_MODULE = "src/coexit/core/config.py"  # knob fields: no default (PLAN_v1 sec. 2.1)


def _module_name(path: str) -> str:
    """Return the dotted module name of a src file ("src/coexit/core/plan.py" -> "coexit.core.plan")."""
    name = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
    return name.removesuffix(".__init__")


def _is_number(node: ast.AST) -> bool:
    """Return True for an int or float literal. bool is excluded explicitly (N5)."""
    if not isinstance(node, ast.Constant):
        return False
    return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def _signed_number(node: ast.AST) -> int | float | None:
    """Return the value of a number literal, with the sign of a unary minus or plus; else None."""
    if _is_number(node):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and _is_number(node.operand)
    ):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    return None


def _child_scope(node: ast.AST, scope: tuple[str, ...], in_def: bool) -> tuple[tuple[str, ...], bool]:
    """Return (scope, inside a function) below node.

    A class or function adds its name. Outside functions, an assignment adds its target names
    ("EXIT_RANGE", "A,B" for `A, B = ...`), so a module or class constant gets its own key.
    """
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return (*scope, node.name), in_def or not isinstance(node, ast.ClassDef)
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and not in_def:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = ",".join(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
        return ((*scope, names) if names else scope), in_def
    return scope, in_def


def _number_literals(
    node: ast.AST, scope: tuple[str, ...] = (), in_def: bool = False
) -> Iterator[tuple[int, str, int | float]]:
    """Yield (line, qualname, value) of every number literal below node ("<module>" = no scope)."""
    scope, in_def = _child_scope(node, scope, in_def)
    value = _signed_number(node)
    if value is not None:
        yield node.lineno, ".".join(scope) or "<module>", value
        return
    for child in ast.iter_child_nodes(node):
        yield from _number_literals(child, scope, in_def)


def knob_findings(src: str, path: str, allowed: dict[str, str]) -> list[str]:
    """Return '<module>:<qualname>:<value>  (file:line)' per literal outside the ignore set and allow list."""
    module = _module_name(path)
    found = []
    for line, qualname, value in _number_literals(ast.parse(src, filename=path)):
        key = f"{module}:{qualname}:{value!r}"
        if value not in KNOB_IGNORE and key not in allowed:
            found.append(f"{key}  ({path}:{line})")
    return found


def _call_name(func: ast.expr) -> str | None:
    """Return the called name of `Field(...)` or `pydantic.Field(...)`."""
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _is_ellipsis(node: ast.expr) -> bool:
    """Return True for the literal `...` (pydantic: required)."""
    return isinstance(node, ast.Constant) and node.value is Ellipsis


def _field_default(value: ast.expr) -> ast.expr | None:
    """Return the default expression of a class field value, or None when the field is required."""
    if not (isinstance(value, ast.Call) and _call_name(value.func) == "Field"):
        return value
    for kw in value.keywords:
        if kw.arg == "default_factory":
            return kw.value
        if kw.arg == "default":
            return None if _is_ellipsis(kw.value) else kw.value
    if value.args and not _is_ellipsis(value.args[0]):
        return value.args[0]
    return None


def config_default_findings(src: str, path: str) -> list[str]:
    """Return 'file:line: Class.field has a default' for defaults other than a schema string or None."""
    found = []
    for cls in (n for n in ast.walk(ast.parse(src, filename=path)) if isinstance(n, ast.ClassDef)):
        for stmt in cls.body:
            if not (isinstance(stmt, ast.AnnAssign) and stmt.value and isinstance(stmt.target, ast.Name)):
                continue
            if "ClassVar" in ast.unparse(stmt.annotation):
                continue
            default = _field_default(stmt.value)
            allowed = isinstance(default, ast.Constant) and (
                default.value is None or isinstance(default.value, str)
            )
            if default is not None and not allowed:
                found.append(f"{path}:{stmt.lineno}: {cls.name}.{stmt.target.id} has a default")
    return found


KNOB_SNIPPET = """
TIMEOUT_S = 30
UNITS = (0, 1, -1, 2, 100, 1e3, 1e6, 1e9, 1e-3, 1e-9, 1e-12, 1000, 0.0)
FLAG = True
run(42)
class Policy:
    margin: float = 0.25
    def decide(self, x=0.5):
        y = 3.5
        return x * -4 + 7 + y
"""

CONFIG_SNIPPET = """
class Cell(Frozen):
    schema: Literal["coexit.cell/1"] = "coexit.cell/1"
    name: str
    rho: float = Field(gt=0)
    revision: str | None = None
    order: ClassVar[tuple] = (3, 4)
    reps: int = 3
    cap_margin: float = Field(0.05, ge=-1)
    seeds: list[int] = Field(default_factory=list)
    n: int = Field(..., ge=1)
    compile: bool = False
"""


def test_knob_checker_flags_literals():
    """The scan skips the ignore set, bools and allowed keys, keeps the sign and names the scope."""
    allowed = {"coexit.core.demo:Policy.decide:7": "reason"}
    keys = sorted(f.split()[0] for f in knob_findings(KNOB_SNIPPET, "src/coexit/core/demo.py", allowed))
    assert keys == [
        "coexit.core.demo:<module>:42",
        "coexit.core.demo:Policy.decide:-4",
        "coexit.core.demo:Policy.decide:0.5",
        "coexit.core.demo:Policy.decide:3.5",
        "coexit.core.demo:Policy.margin:0.25",
        "coexit.core.demo:TIMEOUT_S:30",
    ]


def test_knob_checker_flags_config_defaults():
    """Only a schema string or None may be a default of a config field."""
    found = config_default_findings(CONFIG_SNIPPET, "demo.py")
    assert [f.split()[1] for f in found] == ["Cell.reps", "Cell.cap_margin", "Cell.seeds", "Cell.compile"]


def test_knob_literals_outside_allow_list():
    """No number literal in knob scope is outside the ignore set and allow.toml [knob]."""
    allowed = _allow("knob")
    found = [f for p in _files_under(KNOB_SCOPE, ".py") for f in knob_findings(_read(p), p, allowed)]
    assert found == [], f"{len(found)} knob literals; move them to configs/ or allow them:\n" + "\n".join(
        found
    )


def test_knob_config_fields_have_no_default():
    """Config fields in core/config.py carry no default (values live in configs/defaults.toml)."""
    found = (
        config_default_findings(_read(CONFIG_MODULE), CONFIG_MODULE) if CONFIG_MODULE in _repo_files() else []
    )
    assert found == [], "\n".join(found)


# ================================================================ secret (DoD 15, minor 17)
SECRET_PATTERNS = {
    "hf token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "password assignment": re.compile(r"(?i)(sudo_pw|password)\s*[=:]"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "home path": re.compile(r"/home/[a-z_][a-z0-9_-]*"),  # board user names (minor 17: session.json)
}
# allow.toml quotes the allowed texts themselves; numbers.tex is generated and its cxn@<key> macro names
# match the email regex (keys validated against the golden set by texout).
SECRET_SKIP = frozenset({"tools/dod/allow.toml", "paper/numbers.tex"})
BINARY_SUFFIXES = (".gz", ".pdf", ".png", ".jpg", ".zip", ".pt")


def _text(path: str) -> str | None:
    """Return the text of a repo file, or None for a binary file (known suffix or a NUL byte)."""
    if path.endswith(BINARY_SUFFIXES):
        return None
    data = (ROOT / path).read_bytes()
    return None if b"\0" in data[:8192] else data.decode("utf-8", errors="replace")


def secret_findings(text: str, path: str, allowed: dict[str, str]) -> list[str]:
    """Return 'file:line: pattern' for secret pattern hits that no '<glob>:<text>' allow key covers."""
    pairs = [(glob, want) for glob, _, want in (key.partition(":") for key in allowed)]
    found = []
    for name, pattern in SECRET_PATTERNS.items():
        for m in pattern.finditer(text):
            if not any(fnmatchcase(path, glob) and m.group(0) == want for glob, want in pairs):
                line = text.count("\n", 0, m.start()) + 1
                found.append(f"{path}:{line}: {name}")
    return found


def test_secret_checker_flags_patterns():
    """Each pattern fires; an allow key covers only its own text in its own files."""
    bad = {
        "hf token": "token = 'hf_" + "Ab3" * 8 + "'",
        "password assignment": "SUDO" + "_PW='x'",
        "private key": "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
        "email": "contact: a.b" + "@" + "example.org",
        "home path": "root = '/ho" + "me/alice/runs'",
    }
    for name, text in bad.items():
        assert [f.split(": ", 1)[1] for f in secret_findings(text, "x.py", {})] == [name], name
    clean = "hf_short pass phrase /home/<user>/x"
    assert secret_findings(clean, "x.py", {}) == []
    allowed = {"paper/*.tex:a.b" + "@" + "example.org": "template placeholder"}
    assert secret_findings(bad["email"], "paper/main.tex", allowed) == []
    assert secret_findings(bad["email"], "src/x.py", allowed)


def test_secret_patterns_absent():
    """No repo text file holds a secret pattern outside allow.toml [secret]."""
    allowed = _allow("secret")
    found = []
    for path in _repo_files():
        text = None if path in SECRET_SKIP else _text(path)
        found += secret_findings(text, path, allowed) if text is not None else []
    assert found == [], "\n".join(found)


# ================================================================ forbidden (DoD 15, N8)
FORBIDDEN_FILES = {
    "laptop local config": re.compile(r"^configs/laptop_local\.toml$"),
    "board local config": re.compile(r"^configs/board_local\.json$"),
    ".env file": re.compile(r"(^|/)\.env(\.[^/]+)?$"),
    "notebook": re.compile(r"\.ipynb$"),
    "idea/ folder": re.compile(r"(^|/)idea/"),
    "laporanugm/ folder": re.compile(r"(^|/)laporanugm/"),
}


def forbidden_findings(paths: Iterable[str]) -> list[str]:
    """Return 'path: kind' for every path that must never be tracked."""
    return [f"{p}: {kind}" for p in paths for kind, rx in FORBIDDEN_FILES.items() if rx.search(p)]


def test_forbidden_checker_flags_paths():
    """The checker flags the N8 files and keeps the example configs."""
    bad = ["configs/laptop_local.toml", "configs/board_local.json", ".env", "src/.env.local"]
    bad += ["notes/run.ipynb", "idea/plan.md", "laporanugm/report.pdf"]
    good = ["configs/laptop_local.example.toml", "configs/board_local.example.json", "src/coexit/envs.py"]
    assert [f.split(": ")[0] for f in forbidden_findings(bad + good)] == bad


def test_forbidden_files_not_in_repo():
    """No forbidden file is tracked or waiting to be added."""
    found = forbidden_findings(_repo_files())
    assert found == [], "\n".join(found)


# ================================================================ scope (DoD 2, minor 5)
SCOPE_DIRS = ("src/", "tests/", "tools/", "configs/")


def _paths(folder: str, names: str) -> list[str]:
    """Return folder/name for each space-separated name."""
    return [f"{folder}/{n}" for n in names.split()]


PKG = "src/coexit"
EXPECTED_FILES = frozenset(
    # configs: S0.1 (analysis, the two local examples of A2), S0.2 (defaults, device), S4 (7 experiments), S8
    _paths("configs", "defaults.toml analysis.toml laptop_local.example.toml board_local.example.json")
    + _paths("configs/device", "orin_nano_maxn.toml")
    + _paths("configs/device", "orin_nano_15w.toml orin_nano_25w.toml")  # device / model-set extension
    + _paths(
        "configs/experiments",
        "profile.toml main.toml main_extra.toml nogate.toml lp.toml deadline_201.toml deadline_670.toml"
        " sim_pilot.toml profile_vision.toml"
        " profile_n15w.toml profile_n25w.toml main_maxn_f612.toml main_maxn_f816.toml",  # device / model-set extension
    )
    # src: sec. 1.1
    + _paths(PKG, "__init__.py __main__.py sim_grid.py")
    + _paths(
        f"{PKG}/core",
        "__init__.py request_types.py scheduler_types.py config.py records.py arrivals.py linear_slowdown.py"
        " measured_slowdown.py admission.py policies.py metrics.py intervals.py plan.py simulator.py",
    )
    + _paths(f"{PKG}/shared", "__init__.py files.py rundir.py provenance.py logs.py")
    + _paths(f"{PKG}/shared", "model_files.py")  # device / model-set extension
    + _paths(
        f"{PKG}/board",
        "__init__.py __main__.py root_helper_client.py root_helper.py clocks.py telemetry.py"
        " fake_board_tree.py launch.sh protocol.py dispatcher.py server.py session.py",
    )
    + _paths(
        f"{PKG}/board/families",
        "__init__.py base.py bert.py llama.py yolo.py fake.py vision_encoder.py dinov2.py dinov3.py vit.py",
    )
    + _paths(
        f"{PKG}/analysis",
        "__init__.py __main__.py build_steps.py ingest.py raw_runs.py significance.py profiling.py"
        " type_table.py slowdown_fit.py mlp.py board_runs.py texout.py"
        " model_set.py run_summary.py",  # device / model-set extension
    )
    + _paths(
        f"{PKG}/analysis/numbers",
        "__init__.py slowdown.py capacity.py setup.py main_table.py main_prose.py requests.py lp.py"
        " deadline.py theta.py",
    )
    + _paths(
        f"{PKG}/analysis/figures",
        "__init__.py style.py slowdown.py capacity.py main_runs.py lp_case.py theta.py overview.py",
    )
    # tools: S0.4a/b/c, coordinator (README), S0.5
    + _paths("tools/legacy", "fx_runtime.py fx_sim.py fx_golden.py README.md")
    + _paths("tools/dod", "unused_functions.py allow.toml vulture_whitelist.py")
    # tests: sec. 7.1 (12 test files) and their helpers
    + _paths(
        "tests",
        "test_dod_static.py test_dod_c1_decisions.py test_dod_c2_arrivals.py test_dod_data.py"
        " test_dod_c3_plans.py test_dod_sudo.py fake_sudo.py test_dod_simulator.py rig.py"
        " test_dod_c5_serving.py test_e2e_fake_run.py test_vision_dnns.py"
        " test_device_and_models.py test_dry_run_models.py test_model_set.py test_new_experiments.py",  # device / model-set extension
    )
    + _paths(
        "tests/golden",
        "tokens.py test_dod_golden_complete.py test_dod_tier_a.py test_dod_tier_b.py README.md"
        " DISCREPANCIES.md",
    )
    + _paths(
        "tests/golden/paper_numbers",  # A3 + N7: 11 part files
        "abstract.toml introduction.toml related.toml model.toml method.toml setup.toml"
        " results_profiling.toml results_main.toml results_lp.toml results_rest.toml"
        " discussion_conclusions.toml",
    )
    + _paths("tests/golden/legacy", "SHA256SUMS SCOPE.toml")
    + _paths("tests/fixtures/legacy", "serving_disp.jsonl.gz serving_srv.jsonl.gz")
    + _paths("tests/fixtures/sim", "config.resolved.json")  # N2
    + _paths("tests/fixtures/e2e", "plan.json config.resolved.json")  # A2
)
EXPECTED_GLOBS = (
    "tests/golden/legacy/*",  # S0.4c golden copies (sec. 3.4)
    "tests/fixtures/legacy/decisions_*.jsonl.gz",  # S0.4a
    "tests/fixtures/legacy/sequences_*.jsonl.gz",  # S0.4a
    "tests/fixtures/legacy/sim_*.jsonl.gz",  # S0.4b
    "tests/fixtures/legacy/figdata/*.json",  # S0.4c
    "tests/fixtures/sim/*",  # S8
    "tests/fixtures/e2e/*",  # S11
)


def _scope_files() -> list[str]:
    """Return the repo files under src, tests, tools and configs."""
    return [p for p in _repo_files() if p.startswith(SCOPE_DIRS)]


def test_scope_no_missing_file():
    """Every file and glob of PLAN_v1 sec. 1.1 and 7.1 (with the v1.1 renames) exists."""
    files = set(_scope_files())
    missing = sorted(EXPECTED_FILES - files)
    missing += [f"{g} (no match)" for g in EXPECTED_GLOBS if not any(fnmatchcase(f, g) for f in files)]
    assert missing == [], f"{len(missing)} missing:\n" + "\n".join(missing)


def test_scope_no_extra_file():
    """No file under src, tests, tools or configs lies outside the plan list."""
    extra = [
        f
        for f in _scope_files()
        if f not in EXPECTED_FILES and not any(fnmatchcase(f, g) for g in EXPECTED_GLOBS)
    ]
    assert extra == [], f"{len(extra)} extra:\n" + "\n".join(extra)
