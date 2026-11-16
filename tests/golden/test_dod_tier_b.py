"""DoD 5 (tier B): every derived file of the build equals its legacy golden copy (PLAN_v1 sec. 4(b)).

The entries, their columns, exclusions (each with a reason), row order and tolerances live in
tests/golden/legacy/SCOPE.toml (written once by tools/legacy/fx_golden.py). `-k sums` checks the golden copy itself
(SHA256SUMS and SCOPE coverage) and passes before any build. Every other test needs outputs/derived or
outputs/figdata and fails through conftest.need until the build step of its entry ran.
"""

import csv
import gzip
import hashlib
import io
import json
import math
import re
from pathlib import Path

import pytest
import tomllib

from conftest import need

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "tests" / "golden" / "legacy"
FIGDATA = ROOT / "tests" / "fixtures" / "legacy" / "figdata"
SCOPE = tomllib.loads((GOLD / "SCOPE.toml").read_text(encoding="utf-8"))
ENTRIES = SCOPE["entry"]
REL, ABS = SCOPE["default"]["rel"], SCOPE["default"]["abs"]
BUILD = '"$PY" -m coexit.analysis build --step {}'
INT = re.compile(r"-?\d+\Z")
SHOW = 10  # differing cells listed in a failure message


# --------------------------------------------------------------------------------------------- readers
def _bytes(path: Path) -> bytes:
    """Bytes of path, or the uncompressed bytes of path.gz when only that exists (sha rule of D4)."""
    if path.exists():
        return path.read_bytes()
    return gzip.decompress(path.with_name(path.name + ".gz").read_bytes())


def _exists(path: Path) -> bool:
    return path.exists() or path.with_name(path.name + ".gz").exists()


def _csv(path: Path) -> list[list[str]]:
    return list(csv.reader(io.StringIO(_bytes(path).decode("utf-8"), newline="")))


def _new(entry: dict) -> Path:
    return need(ROOT / entry["new"], BUILD.format(entry["step"]))


# --------------------------------------------------------------------------------------------- leaf rules
def _close(a: float, b: float, rel: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=rel, abs_tol=ABS)


def _same_text(golden: str, new: str, rel: float) -> bool:
    """CSV cell rule: empty == empty; integer literal exact; other numbers isclose; anything else string-exact."""
    if golden == new:
        return True
    if not golden or not new:
        return False
    if INT.match(golden):
        return bool(INT.match(new)) and int(golden) == int(new)
    try:
        return _close(float(golden), float(new), rel)
    except ValueError:
        return False


def _same_value(golden, new_text: str, rel: float) -> bool:
    """figdata rule: JSON null -> empty cell; int -> integer literal; float -> isclose; string -> exact."""
    if golden is None:
        return new_text == ""
    if isinstance(golden, int):
        return bool(INT.match(new_text)) and int(new_text) == golden
    if isinstance(golden, float):
        try:
            return _close(golden, float(new_text), rel)
        except ValueError:
            return False
    return new_text == golden


def _num(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _same_leaf(golden, new, rel: float) -> bool:
    """JSON leaf rule: numbers isclose when either side is a float, otherwise equal with the same type."""
    if _num(golden) and _num(new) and (isinstance(golden, float) or isinstance(new, float)):
        return _close(float(golden), float(new), rel)
    return type(golden) is type(new) and golden == new


def _match(path: str, patterns) -> str | None:
    """Longest pattern that covers path ('a.b', 'types[].klass'; [] = every list item)."""
    plain = re.sub(r"\[\d+\]", "[]", path)
    hits = [p for p in patterns if plain == p or plain.startswith((p + ".", p + "["))]
    return max(hits, key=len) if hits else None


def _diff_json(golden, new, path: str, entry: dict, out: list[str]) -> None:
    """Append one line per differing leaf (or shape) of golden vs new to out; excluded paths are skipped."""
    if path and _match(path, entry.get("exclude", {})):
        return
    if isinstance(golden, dict) and isinstance(new, dict):
        for k in sorted(set(golden) | set(new)):
            sub = f"{path}.{k}" if path else k
            if _match(sub, entry.get("exclude", {})):
                continue
            if k not in golden or k not in new:
                out.append(f"{sub}: only in {'golden' if k in golden else 'new'}")
            else:
                _diff_json(golden[k], new[k], sub, entry, out)
    elif isinstance(golden, list) and isinstance(new, list) and len(golden) == len(new):
        for i, (g, n) in enumerate(zip(golden, new, strict=True)):
            _diff_json(g, n, f"{path}[{i}]", entry, out)
    else:
        rel = entry.get("rel", {}).get(_match(path, entry.get("rel", {})) or "", REL)
        if not _same_leaf(golden, new, rel):
            out.append(f"{path}: golden {str(golden)[:80]!r} new {str(new)[:80]!r}")


# --------------------------------------------------------------------------------------------- per kind
def _check_csv(entry: dict) -> None:
    new = _new(entry)
    g_head, *g_rows = _csv(ROOT / entry["golden"])
    n_head, *n_rows = _csv(new)
    cols = entry["columns"]
    missing = [c for c in cols if c not in n_head]
    assert not missing, f"{entry['new']} lacks compared columns {missing}"
    assert len(n_rows) == len(g_rows), f"{entry['new']}: {len(n_rows)} rows, golden {len(g_rows)}"
    gi, ni = [g_head.index(c) for c in cols], [n_head.index(c) for c in cols]
    ki = [g_head.index(c) for c in entry["key"]]
    rel = entry.get("rel", {})
    bad = [
        f"row {k + 2} {[g[i] for i in ki]} {c}: golden {g[a]!r} new {n[b]!r}"
        for k, (g, n) in enumerate(zip(g_rows, n_rows, strict=True))
        for c, a, b in zip(cols, gi, ni, strict=True)
        if not _same_text(g[a], n[b], rel.get(c, REL))
    ]
    assert not bad, f"{entry['new']}: {len(bad)} cells differ; first: " + "; ".join(bad[:SHOW])


def _check_json(entry: dict) -> None:
    new = json.loads(_new(entry).read_bytes())
    golden = json.loads(_bytes(ROOT / entry["golden"]))
    if entry["model"]:
        from coexit.core import records  # S0.2 module, needed only once the build exists

        model = getattr(records, entry["model"])
        golden = model.from_legacy(golden).model_dump(mode="json")
        new = model.model_validate(new).model_dump(mode="json")
    bad: list[str] = []
    _diff_json(golden, new, "", entry, bad)
    assert not bad, f"{entry['new']}: {len(bad)} values differ; first: " + "; ".join(bad[:SHOW])


def _check_figdata(entry: dict) -> None:
    new = _new(entry)
    fix = json.loads((ROOT / entry["golden"]).read_bytes())
    head, *rows = _csv(new)
    assert head == entry["columns"], f"{entry['new']} header {head}, contract {entry['columns']}"
    assert len(rows) == len(fix["rows"]), f"{entry['new']}: {len(rows)} rows, fixture {len(fix['rows'])}"
    rel = entry.get("rel", {})
    bad = [
        f"row {k + 2} {c}: fixture {g!r} new {t!r}"
        for k, (grow, nrow) in enumerate(zip(fix["rows"], rows, strict=True))
        for c, g, t in zip(head, grow, nrow, strict=True)
        if not _same_value(g, t, rel.get(c, REL))
    ]
    assert not bad, f"{entry['new']}: {len(bad)} cells differ; first: " + "; ".join(bad[:SHOW])


CHECK = {"csv": _check_csv, "json": _check_json, "figdata": _check_figdata}


# --------------------------------------------------------------------------------------------- tests
def test_sums():
    """SHA256SUMS lists every golden and figdata file once, and every sha matches (uncompressed bytes)."""
    listed = dict(
        reversed(line.split("  ", 1)) for line in (GOLD / "SHA256SUMS").read_text("utf-8").splitlines()
    )
    files = {
        p.relative_to(ROOT).as_posix().removesuffix(".gz")
        for top in (GOLD, FIGDATA)
        for p in top.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    assert files == set(listed), (
        f"not listed {sorted(files - set(listed))}; missing {sorted(set(listed) - files)}"
    )
    bad = [p for p, sha in listed.items() if hashlib.sha256(_bytes(ROOT / p)).hexdigest() != sha]
    assert not bad, f"sha256 differs: {bad}"


def test_sums_scope():
    """Every SCOPE entry has its golden file, and its columns plus exclusions cover the golden header exactly."""
    problems = []
    for e in ENTRIES:
        golden = ROOT / e["golden"]
        if not _exists(golden):
            problems.append(f"{e['id']}: no {e['golden']}")
        elif e["kind"] == "csv":
            head, excl = _csv(golden)[0], e.get("exclude", {})
            if sorted([*e["columns"], *excl]) != sorted(head) or not all(r.strip() for r in excl.values()):
                problems.append(f"{e['id']}: columns + exclude != golden header {head}")
        elif e["kind"] == "figdata" and json.loads(golden.read_bytes())["header"] != e["columns"]:
            problems.append(f"{e['id']}: fixture header != columns")
    assert len({e["id"] for e in ENTRIES}) == len(ENTRIES), "duplicate SCOPE ids"
    assert not problems, "; ".join(problems)


@pytest.mark.build
@pytest.mark.parametrize("entry", ENTRIES, ids=[e["id"] for e in ENTRIES])
def test_tier_b(entry):
    """The build output of the entry equals its golden copy under the SCOPE rules."""
    CHECK[entry["kind"]](entry)
