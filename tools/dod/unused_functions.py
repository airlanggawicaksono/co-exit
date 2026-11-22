"""List every src function that no coverage run executed (DoD 3, PLAN_v1 sec. 8 row 3).

Usage (from the repo root):

    python tools/dod/unused_functions.py outputs/derived/coverage.json tools/dod/allow.toml

A function is unused when none of its body lines is in the `executed_lines` of its file in coverage.json.
A file that coverage.json does not list counts as never executed. Stubs are skipped: a body of only a
docstring, `...` or `pass` (protocol methods) has no line to execute. Functions that match a key of
allow.toml [board_only] ("<module>:<qualname>", fnmatch glob) are allowed; every entry needs a reason.

Output: one line `<file>:<line>: <module>:<qualname>` per unused function, then one summary line.
Exit code: 0 = no unused function, 1 = unused functions or bad input.
"""

import ast
import json
import sys
from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "coexit"
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
USAGE = "usage: python tools/dod/unused_functions.py <coverage.json> <allow.toml>"


def _executed_lines(coverage_json: Path) -> dict[Path, set[int]]:
    """Return the executed line numbers per resolved file path (relative keys: repo root)."""
    files = json.loads(coverage_json.read_text(encoding="utf-8"))["files"]
    return {(ROOT / name).resolve(): set(data["executed_lines"]) for name, data in files.items()}


def _board_only(allow_toml: Path) -> dict[str, str]:
    """Return allow.toml [board_only]; stop when an entry has no reason."""
    with allow_toml.open("rb") as fh:
        table = tomllib.load(fh).get("board_only", {})
    empty = sorted(k for k, why in table.items() if not (isinstance(why, str) and why.strip()))
    if empty:
        raise SystemExit(f"allow.toml [board_only] entries without a reason: {empty}")
    return table


def _is_stub(stmt: ast.stmt) -> bool:
    """Return True for `pass` or a bare `...`."""
    if isinstance(stmt, ast.Pass):
        return True
    return (
        isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis
    )


def _body_lines(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    """Return the line numbers of the body statements, without the docstring; empty for a stub."""
    body = func.body[1:] if ast.get_docstring(func, clean=False) is not None else func.body
    if all(_is_stub(s) for s in body):
        return set()
    return {line for s in body for line in range(s.lineno, (s.end_lineno or s.lineno) + 1)}


def _functions(node: ast.AST, scope: tuple[str, ...] = ()) -> Iterator[tuple[int, str, set[int]]]:
    """Yield (def line, qualname, body lines) of every function below node, nested ones included."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (*FUNCTION_NODES, ast.ClassDef)):
            inner = (*scope, child.name)
            if isinstance(child, FUNCTION_NODES):
                yield child.lineno, ".".join(inner), _body_lines(child)
            yield from _functions(child, inner)
        else:
            yield from _functions(child, scope)


def _module_name(path: Path) -> str:
    """Return the dotted module name of a src file ("src/coexit/core/plan.py" -> "coexit.core.plan")."""
    parts = path.relative_to(SRC.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def unused_functions(coverage_json: Path, allow_toml: Path) -> tuple[list[str], int]:
    """Return the unused function lines and the number of unused functions allowed by [board_only]."""
    executed = _executed_lines(coverage_json)
    allowed = _board_only(allow_toml)
    found, n_allowed = [], 0
    for path in sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts):
        lines = executed.get(path.resolve(), set())
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, qualname, body in _functions(tree):
            key = f"{_module_name(path)}:{qualname}"
            if not body or body & lines:
                continue
            if any(fnmatchcase(key, pattern) for pattern in allowed):
                n_allowed += 1
            else:
                found.append(f"{path.relative_to(ROOT).as_posix()}:{lineno}: {key}")
    return found, n_allowed


def main(argv: list[str]) -> int:
    """Print the unused functions; return 0 when there is none, else 1."""
    if len(argv) != 2:
        print(USAGE, file=sys.stderr)
        return 1
    found, n_allowed = unused_functions(Path(argv[0]), Path(argv[1]))
    for line in found:
        print(line)
    print(f"unused functions: {len(found)} (allowed by [board_only]: {n_allowed})")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
