"""Laptop analysis CLI: ``build [--step a,b] [--force]``, ``ingest-legacy [--verify]`` and ``ingest-run <src>``.

Run it from the repository with ``python -m coexit.analysis <command>`` (PLAN_v1 sec. 2.6-2.7; v1.1 A5, N6, minor 16).
``build`` reads configs/analysis.toml (the only run selector). ``ingest-legacy`` reads configs/laptop_local.toml (paths
of this laptop). The exit code is 0 on success and 1 on a clear error, printed as one "error:" line.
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
from coexit.core.config import AnalysisConfig, LaptopLocal, validate
from coexit.core.request_types import ContractError

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS_TOML = "configs/analysis.toml"
LOCAL_TOML = "configs/laptop_local.toml"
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
    return parser


def _load(rel: str, model: type[M], hint: str) -> M:
    path = ROOT / rel
    if not path.is_file():
        raise BuildError(f"missing {rel}; create it with: {hint}")
    with path.open("rb") as fh:
        return validate(model, tomllib.load(fh), rel)


def _step_names(text: str | None) -> list[str] | None:
    return None if text is None else [n.strip() for n in text.split(",") if n.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    """Run one CLI command.

    Args:
        argv: Arguments without the program name; None reads sys.argv.

    Returns:
        The exit code: 0 ok, 1 error; ingest commands return the code of the ingest function.
    """
    args = _parser().parse_args(argv)
    try:
        if args.command == "build":
            cfg = _load(ANALYSIS_TOML, AnalysisConfig, f"git checkout -- {ANALYSIS_TOML}")
            build(ROOT, cfg, _step_names(args.step), args.force)
            return 0
        if args.command == "ingest-run":
            return ingest_run(args.src, ROOT / "data" / "raw")
        local = _load(LOCAL_TOML, LaptopLocal, "copy configs/laptop_local.example.toml and set the paths")
        return ingest_legacy(local, args.verify)
    except (BuildError, ContractError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
