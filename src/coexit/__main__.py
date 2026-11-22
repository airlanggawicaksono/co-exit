"""Laptop CLI: build the files of one board run from the config layers.

    python -m coexit plan configs/experiments/<e>.toml [--set a.b=v ...] --out <dir>

| Step | Action |
|---|---|
| 1 | Read the layers in this order: configs/defaults.toml, configs/device/orin_nano_maxn.toml, the experiment file, then each --set (tables merge, lists replace; v is JSON, else a string) |
| 2 | Validate once (coexit.core.config.resolve) and write <dir>/config.resolved.json |
| 3 | Open and profile experiments: build the plan (coexit.core.plan) against data/frozen/types.json.gz and write <dir>/plan.json. Kind "sim" stops after step 2: the simulator reads config.resolved.json only |

Both files are rewritten on every call; the same inputs give the same bytes. Exit 0 on success, 2 on an unreadable
file or a contract violation (one line per problem on stderr); argparse exits 2 on a usage error.
This is the only module outside coexit.analysis that reads TOML. The board reads the JSON files only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tomllib

from coexit.core.config import Experiment, parse_set, resolve
from coexit.core.plan import build_plan
from coexit.core.records import Plan, TypeTable
from coexit.shared.files import sha256_content, write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = ROOT / "configs" / "defaults.toml"
DEVICE = ROOT / "configs" / "device" / "orin_nano_maxn.toml"  # the board of every run so far
TYPES = ROOT / "data" / "frozen" / "types.json.gz"  # legacy exp2.types/1, read through TypeTable.from_legacy
SLOWDOWN = ROOT / "data" / "frozen" / "slowdown.json"  # the M1 model the board loads with the plan


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m coexit", description="Laptop tools of the CoExit experiments."
    )
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="write config.resolved.json and plan.json for one experiment")
    plan.add_argument("experiment", type=Path, help="experiment file, e.g. configs/experiments/main.toml")
    plan.add_argument(
        "--set",
        dest="sets",
        action="append",
        default=[],
        metavar="A.B=V",
        help="override one value after the experiment file (repeatable), e.g. experiment.reps=1",
    )
    plan.add_argument("--out", type=Path, required=True, help="output directory (created if absent)")
    return ap


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _resolve(experiment: Path, sets: Sequence[str]) -> Experiment:
    """Merge defaults, device, experiment file and --set layers, then validate once."""
    layers = [_read_toml(p) for p in (DEFAULTS, DEVICE, experiment)]
    return resolve([*layers, *(parse_set(s) for s in sets)])


def _build_plan(cfg: Experiment) -> Plan:
    """Build the plan against the frozen types; plan.inputs records the sha256 of both frozen model files."""
    with gzip.open(TYPES, "rt", encoding="utf-8") as fh:
        types = TypeTable.from_legacy(json.load(fh))
    return build_plan(cfg, types, sha256_content(TYPES), sha256_content(SLOWDOWN))


def _write_run_files(experiment: Path, sets: Sequence[str], out: Path) -> list[str]:
    """Write the files of one experiment into out; return one summary line per file."""
    cfg = _resolve(experiment, sets)
    write_json_atomic(out / "config.resolved.json", cfg.model_dump(mode="json"))
    lines = [
        f"wrote {out / 'config.resolved.json'}: experiment {cfg.experiment.name} ({cfg.experiment.kind})"
    ]
    if cfg.experiment.kind == "sim":
        return lines
    plan = _build_plan(cfg)
    write_json_atomic(out / "plan.json", plan.model_dump(mode="json"))
    n = len(plan.conditions)
    lines.append(f"wrote {out / 'plan.json'}: {n} conditions, estimated_wall_s {plan.estimated_wall_s}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; return the exit code (0 ok, 2 unreadable file or contract violation)."""
    args = _parser().parse_args(argv)
    try:
        lines = _write_run_files(args.experiment, args.sets, args.out)
    except (OSError, ValueError) as exc:  # ValueError covers ContractError and TOMLDecodeError
        print(f"coexit {args.command}: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
