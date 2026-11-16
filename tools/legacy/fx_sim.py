"""Write the d2 simulator fixtures and measure the d1 subset baseline with the OLD simulator (S0.4b).

The tool runs the old pilot runner ``exp2.model.coexit_pilot`` of the git-archive extract dfb57f0 (old HEAD) in a
separate Python process (``-I -B``, the extract first on ``sys.path``). Inputs are the frozen files of FR, checked
against the ``inputs_sha256`` of the v2 pilot meta.json. The grid settings start from the v2 meta.json ``args``.

d2 fixtures   tests/fixtures/legacy/sim_<truth>_<sampling>.jsonl.gz for truth m1|cells and sampling on|off.
              One line = one reps.csv row of the old runner: string values as written (repr floats), sorted keys,
              sim_runtime_s dropped (wall time). Grid: the 5 v2 methods x the 3 smoke cells of plan_run3.py:59
              x 2 reps x the 3 v2 deadline scales, n 60, warm-up 10 (coexit_pilot.py:68), v2 seed, f and deadlines.
d1 baseline   The old runner on the laptop subset 1 rep x the 7 cells of plan_run3.py:56-58 x 5 methods x scale 1.0
              with the v2 config (truth cells, sampling on, n 550, warm-up 50). Every row is compared with the v2
              board row of the same key, all columns except sim_runtime_s. The tool prints the mismatch count.

Run from the co-exit root (writes only the 4 fixture files and a temporary directory):

    "$PY" tools/legacy/fx_sim.py        exit 0 done (the d1 count is printed, not judged), 2 input or old-run error
"""

import csv
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CX = Path(__file__).resolve().parents[2]
LEGACY = Path(r"D:\earlyexit\coexit_legacy\dfb57f0")  # git archive extract of the old HEAD
FR = Path(r"D:\earlyexit\EarlyExitMonoRepo\exp2\frozen\run2")  # frozen inputs (LF, the v2 pilot read these)
V2 = Path(r"D:\earlyexit\jetson_backup_20261020\coexit_pilot_20261022_v2")  # v2 pilot: meta.json, reps.csv
OUT = CX / "tests" / "fixtures" / "legacy"

INPUTS = {  # v2 meta.json inputs_sha256 key -> file under FR that the old runner reads
    "types": "types.json",
    "slowdown": "slowdown.json",
    "power": "power.json",
    "run1_dir/corun.csv": "run1_csv/corun.csv",
    "run1_dir/corun_samples.csv": "run1_csv/corun_samples.csv",
}
SMOKE_CELLS = {"rhos": [1.2], "gamma_rhos": [0.9]}  # A 1.2, B 1.2, B gamma 0.9 (plan_run3.py:59)
MAIN_CELLS = {"rhos": [0.6, 0.9, 1.2], "gamma_rhos": [0.9]}  # the 7 board cells (plan_run3.py:56-58)
D2_SIZE = {"reps": 2, "n_requests": 60, "n_warmup": 10}  # smoke sizes (coexit_pilot.py:68)
D1_SIZE = {"reps": 1, "deadline_scales": [1.0]}  # laptop subset; n and warm-up stay as in v2
COMBOS = (("m1", "on"), ("m1", "off"), ("cells", "on"), ("cells", "off"))
WALL_COL = "sim_runtime_s"
KEY_COLS = ("method", "mix", "arrival", "cv_a", "rho", "deadline_scale", "rep", "seed", "family")
_WORKER = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from exp2.model import coexit_pilot; sys.exit(coexit_pilot.main(sys.argv[2:]))"
)


def _sha256(path: Path) -> str:
    """Return the sha256 hex digest of the file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_inputs(meta: dict) -> None:
    """Exit 2 unless every FR input has the sha256 that the v2 pilot recorded."""
    want = meta["inputs_sha256"]
    bad = [key for key, rel in INPUTS.items() if _sha256(FR / rel) != want[key]]
    if bad:
        sys.exit(f"fx_sim: FR inputs differ from {V2 / 'meta.json'}: {bad}")


def _nums(xs: list) -> str:
    """Format a list of numbers as the comma list of the old CLI (repr floats)."""
    return ",".join(repr(float(x)) for x in xs)


def _argv(args: dict, out: Path) -> list[str]:
    """Build the old coexit_pilot argv from an args dict with the v2 meta.json names.

    Args:
        args: The v2 meta.json ``args`` with this run's overrides.
        out: The output directory of the old runner.

    Returns:
        The argument list for ``coexit_pilot.main``.
    """
    argv = ["--types", str(FR / "types.json"), "--slowdown", str(FR / "slowdown.json")]
    argv += ["--power", str(FR / "power.json"), "--run1-dir", str(FR / "run1_csv"), "--out", str(out)]
    argv += ["--deadlines", ",".join(f"{fam}={s!r}" for fam, s in args["deadlines"].items())]
    argv += ["--deadline-scales", _nums(args["deadline_scales"]), "--mixes", ",".join(args["mixes"])]
    argv += ["--rhos", _nums(args["rhos"]), "--gamma-mix", args["gamma_mix"]]
    argv += ["--gamma-rhos", _nums(args["gamma_rhos"]), "--gamma-cv", repr(float(args["gamma_cv"]))]
    argv += ["--methods", ",".join(args["methods"]), "--reps", str(args["reps"])]
    argv += ["--n-requests", str(args["n_requests"]), "--n-warmup", str(args["n_warmup"])]
    argv += [
        "--seed",
        str(args["seed"]),
        "--f-mhz",
        str(args["f_mhz"]),
        "--sim-slowdown",
        args["sim_slowdown"],
    ]
    if args["no_sample_slowdown"]:
        argv.append("--no-sample-slowdown")
    return argv


def _run_old(args: dict) -> tuple[list[dict], float]:
    """Run the old pilot runner once in a separate process.

    Args:
        args: The v2 meta.json ``args`` with this run's overrides.

    Returns:
        The reps.csv rows as string dicts without sim_runtime_s, and the wall time in seconds.
    """
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fx_sim_") as tmp:
        cmd = [sys.executable, "-I", "-B", "-c", _WORKER, str(LEGACY), *_argv(args, Path(tmp))]
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            sys.exit(f"fx_sim: old runner exit {proc.returncode}:\n{proc.stderr[-3000:]}")
        with open(Path(tmp) / "reps.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    for row in rows:
        del row[WALL_COL]
    return rows, time.perf_counter() - t0


def _write_fixture(path: Path, rows: list[dict]) -> tuple[str, str]:
    """Write rows as gzipped JSON lines with fixed bytes (sorted keys, gzip mtime 0, no file name).

    Args:
        path: The fixture file.
        rows: The rows to write, one JSON object per line.

    Returns:
        The sha256 of the file bytes and the sha256 of the uncompressed bytes.
    """
    text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        gz.write(text)
    path.write_bytes(buf.getvalue())
    return hashlib.sha256(buf.getvalue()).hexdigest(), hashlib.sha256(text).hexdigest()


def _key(row: dict) -> tuple:
    return tuple(row[c] for c in KEY_COLS)


def _d1_compare(rows: list[dict]) -> dict:
    """Compare the old laptop rows with the v2 board rows of the same key.

    Args:
        rows: The old runner rows of the d1 subset (without sim_runtime_s).

    Returns:
        Counts: rows compared, rows missing in v2, rows that differ, fields that differ, and the first differences.
    """
    with open(V2 / "reps.csv", newline="", encoding="utf-8") as fh:
        board = {_key(r): r for r in csv.DictReader(fh)}
    out = {"rows": len(rows), "missing_in_v2": 0, "rows_differ": 0, "fields_differ": 0, "first": []}
    for row in rows:
        ref = board.get(_key(row))
        if ref is None:
            out["missing_in_v2"] += 1
            continue
        diff = [c for c in row if row[c] != ref[c]]
        out["rows_differ"] += bool(diff)
        out["fields_differ"] += len(diff)
        out["first"] += [(_key(row), c, row[c], ref[c]) for c in diff][: max(0, 5 - len(out["first"]))]
    return out


def main() -> int:
    """Write the four d2 fixtures, then print the d1 subset baseline.

    Returns:
        0 when every old run finished (input or run errors exit 2 earlier).
    """
    t_start = time.perf_counter()
    meta = json.loads((V2 / "meta.json").read_text(encoding="utf-8"))
    _check_inputs(meta)
    OUT.mkdir(parents=True, exist_ok=True)
    for truth, sampling in COMBOS:
        over = {"sim_slowdown": truth, "no_sample_slowdown": sampling == "off"}
        rows, wall = _run_old(dict(meta["args"], **SMOKE_CELLS, **D2_SIZE, **over))
        path = OUT / f"sim_{truth}_{sampling}.jsonl.gz"
        sha_gz, sha_raw = _write_fixture(path, rows)
        print(
            f"{path.relative_to(CX).as_posix()}: {len(rows)} rows, sha256 {sha_gz}, "
            f"uncompressed sha256 {sha_raw}, {wall:.1f} s"
        )
    rows, wall = _run_old(dict(meta["args"], **MAIN_CELLS, **D1_SIZE))
    res = _d1_compare(rows)
    print(
        f"d1 subset (1 rep x 7 cells x 5 methods x scale 1.0, old HEAD on the laptop vs v2 board): "
        f"{res['rows']} rows, {res['missing_in_v2']} missing in v2, {res['rows_differ']} rows differ, "
        f"{res['fields_differ']} fields differ, {wall:.1f} s"
    )
    for key, col, new, ref in res["first"]:
        print(f"  differs {key} {col}: laptop {new!r} board {ref!r}")
    print(f"fx_sim: total {time.perf_counter() - t_start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
