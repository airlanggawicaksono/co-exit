"""Board CLI: preflight, run and dry-run of one plan (PLAN_v1 sec. 5.4 and 5.5).

    python -m coexit.board preflight --plan P --out O --local configs/board_local.json --sudo nopasswd|stdin
    python -m coexit.board run       --plan P --out O --local configs/board_local.json --sudo nopasswd|stdin
    python -m coexit.board dry-run   --plan P --out O

| Command | Does | Exit |
|---|---|---|
| preflight | every check of `run` plus the sudo probe (helper hello, then stop); starts nothing else | 0 ok, 2 refused |
| run | the board run into OUT (resume when OUT holds the same plan), DONE.json last | 0 ok, 1 failed, 2 refused |
| dry-run | `run` with fake adapters (servers/fake_<family>.json) and a fake board tree (OUT/dryroot) | as run |

P is plan.json of the laptop CLI (`python -m coexit plan`); config.resolved.json must lie next to it. launch.sh
calls preflight in the foreground and run as a setsid nohup daemon. In sudo mode stdin the one secret line comes
on stdin (launch.sh pipes it only from a terminal). The board reads JSON only (Python 3.10, no TOML).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from coexit.board import session


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m coexit.board", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("preflight", "check the plan, inputs, board paths, OUT and the sudo mode; start nothing"),
        ("run", "run or resume the plan on the board"),
        ("dry-run", "run the plan with fake adapters and a fake board tree"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--plan", type=Path, required=True, help="plan.json (config.resolved.json next to it)")
        p.add_argument("--out", type=Path, required=True, help="run directory (absent, empty or same plan)")
        if name != "dry-run":
            p.add_argument("--local", type=Path, required=True, help="configs/board_local.json")
            p.add_argument(
                "--sudo", choices=("nopasswd", "stdin"), required=True, help="sudo mode of the helper"
            )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Run one board command; return its exit code."""
    args = _parser().parse_args(argv)
    if args.command == "preflight":
        return session.preflight(args.plan, args.out, args.local, args.sudo)
    if args.command == "run":
        return session.run(args.plan, args.out, args.local, args.sudo)
    return session.run(args.plan, args.out, None, "dry")


if __name__ == "__main__":
    sys.exit(main())
