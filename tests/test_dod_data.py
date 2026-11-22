"""DoD 20: data/raw holds the 10 legacy sessions, verified, and data/frozen matches freeze.json.

PLAN_v1 sec. 3.1-3.3 and sec. 8 row 20, PLAN_v1_1 minor 3 (1355 copied files, all with a matching reference,
335,548 rows, 0 invalid). Needs data/raw (ingest) and configs/laptop_local.toml (the BK and FR paths).

    "$PY" -m pytest tests/test_dod_data.py -q -p no:cacheprovider -rs
"""

import gzip
import hashlib
import json
import posixpath
import tarfile
from functools import cache
from pathlib import Path

import pytest
import tomllib

from coexit.analysis import raw_runs
from coexit.analysis.ingest import ingest_legacy
from coexit.core.config import AnalysisConfig, LaptopLocal
from coexit.core.records import LegacyImport, RequestRow
from coexit.shared.files import sha256_content
from conftest import need

pytestmark = pytest.mark.data
ROOT = Path(__file__).resolve().parents[1]
RAW, FROZEN = ROOT / "data" / "raw", ROOT / "data" / "frozen"
INGEST = '"$PY" -c "from coexit.analysis.ingest import ingest_legacy; ..." (PLAN_v1_1 minor 16)'
# run_id: (copied files, conditions, has session.json). PLAN_v1 sec. 3.1, PLAN_v1_1 minor 3.
EXPECTED = {
    "legacy_run1": (428, 215, True),
    "legacy_run1b": (160, 79, True),
    "legacy_run1d": (201, 99, True),
    "legacy_run1e": (42, 21, True),
    "legacy_run3": (212, 105, False),
    "legacy_run3x": (59, 28, True),
    "legacy_run3_nogate": (45, 21, True),
    "legacy_run3lp": (143, 70, True),
    "legacy_run3dl_201": (32, 15, False),
    "legacy_run3dl_670": (33, 15, True),
}
N_FILES, N_ROWS = 1355, 335_548


@cache
def _local() -> LaptopLocal:
    path = need(
        ROOT / "configs" / "laptop_local.toml", "copy configs/laptop_local.example.toml, set the paths"
    )
    return LaptopLocal(**tomllib.loads(path.read_text(encoding="utf-8")))


def _import(run: str) -> LegacyImport:
    path = need(RAW / run / "import.json", INGEST)
    return LegacyImport.model_validate_json(path.read_text(encoding="utf-8"))


def _content_sha(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@cache
def _reference(ref: str) -> dict[str, str]:
    """Return {path below BK: sha256} of one reference (sha256sum list or tgz); its paths are below its folder."""
    path, root, out = _local().legacy_root / ref, posixpath.dirname(ref), {}
    if ref.endswith(".tgz"):
        with tarfile.open(path, "r:gz") as tf:
            for m in (m for m in tf if m.isfile()):
                key = posixpath.normpath(posixpath.join(root, m.name.lstrip("./")))
                out[key] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
        return out
    for line in filter(str.strip, path.read_text(encoding="utf-8").splitlines()):
        sha, name = line.split(None, 1)
        out[posixpath.normpath(posixpath.join(root, name.strip().lstrip("*").removeprefix("./")))] = sha
    return out


def test_runs_layout():
    """10 run folders, each with import.json, SHA256SUMS, plan.json, telemetry, its conditions (sec. 3.1)."""
    assert sorted(p.name for p in need(RAW, INGEST).iterdir()) == sorted(EXPECTED)
    for run, (_, n_conditions, has_session) in EXPECTED.items():
        d = RAW / run
        for name in (
            "import.json",
            "SHA256SUMS",
            "plan.json",
            "telemetry/clocks.csv.gz",
            "telemetry/meta.json",
        ):
            assert (d / name).is_file(), f"{run}: {name} missing"
        assert (d / "session.json").is_file() == has_session == _import(run).has_session_json, run
        assert sum((p / "manifest.json").is_file() for p in d.iterdir()) == n_conditions, run
        assert not list(d.rglob("requests.jsonl")) and not list(d.rglob("clocks.csv")), f"{run}: not gzipped"


def test_sha256sums_verified():
    """Every SHA256SUMS line matches the uncompressed stored bytes; no file outside SHA256SUMS."""
    for run in EXPECTED:
        d, sums = RAW / run, {}
        for line in need(RAW / run / "SHA256SUMS", INGEST).read_text(encoding="utf-8").splitlines():
            sha, name = line.split("  ", 1)
            sums[name if (d / name).is_file() else name + ".gz"] = sha
        bad = [name for name, sha in sums.items() if _content_sha(d / name) != sha]
        assert bad == [], f"{run}: {len(bad)} SHA256SUMS mismatches, e.g. {bad[:3]}"
        stored = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
        assert stored == set(sums) | {"SHA256SUMS", "import.json"}, run


def test_references_match():
    """1355 copied files, each with a reference (verified_by none = 0) whose sha256 equals the copy (minor 3)."""
    counts, none, bad = {}, [], []
    for run in EXPECTED:
        imp = _import(run)
        counts[run] = len(imp.files)
        none += [f"{run}/{f.path}" for f in imp.files if f.verified_by == "none"]
        for f in (f for f in imp.files if f.ref is not None):
            if _reference(f.ref).get(posixpath.join(imp.source_dir, f.path)) != f.sha256:
                bad.append(f"{run}/{f.path} vs {f.ref}")
    assert counts == {run: n for run, (n, _, _) in EXPECTED.items()}
    assert sum(counts.values()) == N_FILES
    assert (none, bad) == ([], []), (
        f"verified_by none: {len(none)}, reference mismatches: {len(bad)} {bad[:3]}"
    )


def test_rows_valid():
    """Every mapped row of every set validates as a RequestRow: 335,548 rows, 0 invalid (sec. 2.9)."""
    cfg_path = ROOT / "configs" / "analysis.toml"
    cfg = AnalysisConfig.model_validate(tomllib.loads(cfg_path.read_text(encoding="utf-8")))
    valid, invalid, recorded = 0, [], 0
    for set_name in cfg.sets:
        for run in raw_runs.runs(cfg, set_name):
            recorded += _import(run.run_id).rows_valid + _import(run.run_id).rows_invalid
            for m in (m for m in raw_runs.conditions(run) if m.mode != "idle"):
                ctx = {"mode": m.mode, "lp": bool(getattr(m.method_config, "limited_preemption", False))}
                for row in raw_runs.rows(run, m.condition_id):
                    try:
                        RequestRow.model_validate(row, context=ctx)
                        valid += 1
                    except ValueError as err:
                        invalid.append(f"{run.run_id}/{m.condition_id}/{row['req_id']}: {err}")
    assert (valid, recorded, invalid[:3]) == (N_ROWS, N_ROWS, [])


def test_verify_mode():
    """ingest_legacy in verify mode finds 0 problems (every reference that lists a file, SHA256SUMS, rows)."""
    need(RAW, INGEST)
    assert ingest_legacy(_local(), verify=True) == 0


def test_frozen_shas():
    """data/frozen shas == SOURCES.toml; the four freeze.json inputs match (freeze.json:11-13, :15)."""
    sources = tomllib.loads((FROZEN / "SOURCES.toml").read_text(encoding="utf-8"))["file"]
    freeze_path = _local().legacy_repo / "exp2" / "frozen" / "run2" / "freeze.json"
    inputs = json.loads(freeze_path.read_text(encoding="utf-8"))["inputs"]
    checked = 0
    for f in sources:
        assert sha256_content(FROZEN / f["stored_as"]) == f["sha256"], f["path"]
        if f["check"].startswith("freeze.json inputs."):
            assert inputs[f["check"].removeprefix("freeze.json inputs.")] == f["sha256"], f["path"]
            checked += 1
    stored = {p.relative_to(FROZEN).as_posix() for p in FROZEN.rglob("*") if p.is_file()}
    assert stored == {f["stored_as"] for f in sources} | {"SOURCES.toml"}
    assert checked == 4
