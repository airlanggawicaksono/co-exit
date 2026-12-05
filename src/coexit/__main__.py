"""Laptop CLI: build the files of one board run from the config layers.

    python -m coexit plan configs/experiments/<e>.toml [--device <device.toml>] [--set a.b=v ...] --out <dir>

| Step | Action |
|---|---|
| 1 | Read the layers in this order: configs/defaults.toml, the device file (--device, default configs/device/orin_nano_maxn.toml), the experiment file, then each --set (tables merge, lists replace; v is JSON, else a string) |
| 2 | Validate once (coexit.core.config.resolve). Kind "sim" goes to step 6: the simulator reads config.resolved.json only |
| 3 | Open and profile experiments: find the model files (coexit.shared.model_files): data/frozen, or data/models/<models>/ when the config names a model set |
| 4 | Open experiments: the device of the config (name, power mode, EMC) must equal the device of the model files (rule R6). The device of data/frozen is the [device] of configs/device/orin_nano_maxn.toml |
| 5 | Build the plan (coexit.core.plan; open plans first pass the coverage rules R1-R4); plan.inputs records the sha256 of the types and slowdown files |
| 6 | Only now write <dir>/config.resolved.json, then <dir>/plan.json (not for kind "sim") |

Nothing is written before every check has passed, so a refused call leaves <dir> as it was: an earlier plan.json
never ends up next to a config it was not built from. On success both files are rewritten; the same inputs give
the same bytes. Exit 0 on success, 2 on an unreadable file, a contract violation, a coverage failure, a missing
model set or a device mismatch (one line per problem on stderr); argparse exits 2 on a usage error.
This is the only module outside coexit.analysis that reads TOML. The board reads the JSON files only.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tomllib

from coexit.core.config import Experiment, OpenExperiment, parse_set, resolve
from coexit.core.plan import build_plan
from coexit.core.records import Plan
from coexit.core.request_types import ContractError
from coexit.shared.files import sha256_content, write_json_atomic
from coexit.shared.model_files import (
    DEVICE_KEYS,
    ModelFiles,
    load_device,
    load_slowdown,
    load_types,
    model_files,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = ROOT / "configs" / "defaults.toml"
DEFAULT_DEVICE = ROOT / "configs" / "device" / "orin_nano_maxn.toml"  # the board of the frozen tables
MODEL_ROOT = ROOT  # root of data/frozen and data/models (tests point it at a tmp folder)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m coexit", description="Laptop tools of the CoExit experiments."
    )
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="write config.resolved.json and plan.json for one experiment")
    plan.add_argument("experiment", type=Path, help="experiment file, e.g. configs/experiments/main.toml")
    plan.add_argument(
        "--device",
        type=Path,
        default=None,
        help="device file (layer 2); default configs/device/orin_nano_maxn.toml",
    )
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


def _resolve(experiment: Path, device: Path, sets: Sequence[str]) -> Experiment:
    """Merge defaults, device, experiment file and --set layers, then validate once."""
    layers = [_read_toml(p) for p in (DEFAULTS, device, experiment)]
    return resolve([*layers, *(parse_set(s) for s in sets)])


def _describe(device: dict[str, Any]) -> str:
    return (
        f"{device['name']} power mode {device['power_mode_name']} (id {device['power_mode_id']},"
        f" EMC {device['emc_mhz']} MHz)"
    )


def _check_device(cfg: Experiment, files: ModelFiles) -> None:
    """Rule R6: the device of the config equals the device the model files were measured on.

    Raises:
        ContractError: The name, power mode id, power mode name or EMC rate differ.
    """
    table = load_device(files)
    if table is None:
        table = _read_toml(DEFAULT_DEVICE)["device"]
    want = {k: table[k] for k in DEVICE_KEYS}
    have = {k: getattr(cfg.device, k) for k in DEVICE_KEYS}
    if have != want:
        source = "frozen" if files.models is None else f"models {files.models}"
        raise ContractError(
            f"coverage: device {_describe(have)} differs from the device of the {source} types"
            f" ({_describe(want)}); name a model set measured on this device"
        )


def _build_plan(cfg: Experiment) -> Plan:
    """Build the plan against the model files of the config; plan.inputs records the sha256 of both files."""
    files = model_files(MODEL_ROOT, cfg.models)
    if isinstance(cfg.experiment, OpenExperiment):
        _check_device(cfg, files)
    types, slowdown = load_types(files), load_slowdown(files)
    return build_plan(
        cfg, types, sha256_content(files.types_path), sha256_content(files.slowdown_path), slowdown
    )


def _write_run_files(experiment: Path, device: Path, sets: Sequence[str], out: Path) -> list[str]:
    """Write the files of one experiment into out; return one summary line per file.

    The plan is built and checked before the first write, so a refusal writes nothing.
    """
    cfg = _resolve(experiment, device, sets)
    plan = None if cfg.experiment.kind == "sim" else _build_plan(cfg)
    write_json_atomic(out / "config.resolved.json", cfg.model_dump(mode="json"))
    lines = [
        f"wrote {out / 'config.resolved.json'}: experiment {cfg.experiment.name} ({cfg.experiment.kind})"
    ]
    if plan is None:
        return lines
    write_json_atomic(out / "plan.json", plan.model_dump(mode="json"))
    n = len(plan.conditions)
    lines.append(f"wrote {out / 'plan.json'}: {n} conditions, estimated_wall_s {plan.estimated_wall_s}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; return the exit code (0 ok, 2 unreadable file, contract violation or coverage failure)."""
    args = _parser().parse_args(argv)
    device = DEFAULT_DEVICE if args.device is None else args.device
    try:
        lines = _write_run_files(args.experiment, device, args.sets, args.out)
    except (OSError, ValueError) as exc:  # ValueError covers ContractError and TOMLDecodeError
        print(f"coexit {args.command}: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
