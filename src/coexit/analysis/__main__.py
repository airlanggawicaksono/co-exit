"""Laptop analysis CLI: ``build``, ``ingest-legacy``, ``ingest-run``, ``model-set`` and ``summarize-ext``.

Run it from the repository with ``python -m coexit.analysis <command>`` (PLAN_v1 sec. 2.6-2.7; v1.1 A5, N6,
minor 16; the last three: round-1 PLAN_v1 A8). ``build`` reads configs/analysis.toml (the only run selector).
``ingest-legacy`` reads configs/laptop_local.toml (paths of this laptop). The exit code is 0 on success and 1
on a clear error, printed as one "error:" line.

| Command | Reads | Writes (defaults) |
|---|---|---|
| build [--step a,b] [--force] | configs/analysis.toml, data/raw | outputs/derived |
| ingest-legacy [--verify] | configs/laptop_local.toml | data/raw/legacy_* |
| ingest-run <src> [--dest DIR] | runs/<run_id> with DONE.json | data/raw/<run_id> |
| model-set <set_id> --runs RID [RID ...] [--loco] [--raw-dir DIR] [--out DIR] [--work DIR] | data/raw_ext/<run_id> | data/models/<set_id>, outputs/derived/ext/models/<set_id>/profiling |
| summarize-ext <name> --runs RID [RID ...] [--raw-dir DIR] [--out DIR] | data/raw_ext/<run_id> | outputs/derived/ext/<name> |

model-set prints one "skipped: <run> <condition> <reason>" line per skipped condition and their count (also when
it writes the set), then one "error:" line per coverage problem and writes nothing into the set folder.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar

import tomllib
from pydantic import BaseModel

from coexit.analysis.build_steps import STEPS, BuildError, build
from coexit.analysis.ingest import ingest_legacy, ingest_run
from coexit.analysis.model_set import build_model_set
from coexit.analysis.run_summary import summarize_runs
from coexit.core.config import AnalysisConfig, LaptopLocal, validate
from coexit.core.request_types import ContractError

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS_TOML = "configs/analysis.toml"
LOCAL_TOML = "configs/laptop_local.toml"
RAW_EXT = Path("data", "raw_ext")
MODELS = Path("data", "models")
EXT_DERIVED = Path("outputs", "derived", "ext")
M = TypeVar("M", bound=BaseModel)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m coexit.analysis", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="run the build steps whose inputs or code changed")
    b.add_argument(
        "--step",
        help="comma-separated step names; runs only these, never their upstream steps. Steps: "
        + ", ".join(s.name for s in STEPS),
    )
    b.add_argument("--force", action="store_true", help="ignore the stamps and run every selected step")
    i = sub.add_parser("ingest-legacy", help="copy the legacy sessions of the Jetson backup into data/raw")
    i.add_argument(
        "--verify", action="store_true", help="verify data/raw against SHA256SUMS and the reference hashes"
    )
    r = sub.add_parser(
        "ingest-run", help="copy one finished board run (with DONE.json) into data/raw/<run_id>"
    )
    r.add_argument("src", type=Path, help="the run directory, runs/<run_id>")
    r.add_argument("--dest", type=Path, help="import folder (default data/raw; new slices: data/raw_ext)")
    m = sub.add_parser("model-set", help="build data/models/<set_id> from imported profiling runs")
    m.add_argument("set_id", help="<board>_<mode>_<families>, e.g. orin_nano_15w_paper")
    m.add_argument("--loco", action="store_true", help="also write loco_selection.json (LOCO over M0-M4)")
    s = sub.add_parser("summarize-ext", help="write runs/reps/summary/lp.csv of imported open runs")
    s.add_argument("name", help="summary name, the folder below outputs/derived/ext")
    for p in (m, s):
        p.add_argument("--runs", nargs="+", required=True, metavar="RID", help="imported run ids, in order")
        p.add_argument("--raw-dir", type=Path, help="import folder (default data/raw_ext)")
        p.add_argument("--out", type=Path, help="output folder (default: see the command table)")
    m.add_argument(
        "--work",
        type=Path,
        help="profiling CSV folder (default outputs/derived/ext/models/<set_id>/profiling)",
    )
    return parser


def _load(rel: str, model: type[M], hint: str) -> M:
    path = ROOT / rel
    if not path.is_file():
        raise BuildError(f"missing {rel}; create it with: {hint}")
    with path.open("rb") as fh:
        return validate(model, tomllib.load(fh), rel)


def _step_names(text: str | None) -> list[str] | None:
    return None if text is None else [n.strip() for n in text.split(",") if n.strip()]


def _model_set(args: argparse.Namespace) -> int:
    raw = args.raw_dir or ROOT / RAW_EXT
    out = args.out or ROOT / MODELS / args.set_id
    work = args.work or ROOT / EXT_DERIVED / "models" / args.set_id / "profiling"
    problems, skipped = build_model_set(args.set_id, args.runs, raw, out, work, args.loco)
    for run_id, cid, why in skipped:
        print(f"skipped: {run_id} {cid} {why}", file=sys.stderr)
    if skipped:
        print(f"skipped conditions: {len(skipped)}", file=sys.stderr)
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    if not problems:
        print(f"wrote {out}")
    return int(bool(problems))


def _summarize_ext(args: argparse.Namespace) -> int:
    out = args.out or ROOT / EXT_DERIVED / args.name
    counts = summarize_runs(args.name, args.runs, args.raw_dir or ROOT / RAW_EXT, out)
    print(f"wrote {out}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return 0


EXT_COMMANDS = {"model-set": _model_set, "summarize-ext": _summarize_ext}


def _run(args: argparse.Namespace) -> int:
    if args.command == "build":
        cfg = _load(ANALYSIS_TOML, AnalysisConfig, f"git checkout -- {ANALYSIS_TOML}")
        build(ROOT, cfg, _step_names(args.step), args.force)
        return 0
    if args.command == "ingest-run":
        return ingest_run(args.src, args.dest or ROOT / "data" / "raw")
    if args.command in EXT_COMMANDS:
        return EXT_COMMANDS[args.command](args)
    local = _load(LOCAL_TOML, LaptopLocal, "copy configs/laptop_local.example.toml and set the paths")
    return ingest_legacy(local, args.verify)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one CLI command.

    Args:
        argv: Arguments without the program name; None reads sys.argv.

    Returns:
        The exit code: 0 ok, 1 error; ingest commands return the code of the ingest function.
    """
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (BuildError, ContractError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except ValueError as err:  # a profiling condition that cannot be computed (model-set, summarize-ext)
        if args.command not in EXT_COMMANDS:
            raise
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
