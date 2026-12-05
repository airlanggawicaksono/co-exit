"""Model files of a plan: the types table, the slowdown model and the device they were measured on.

| models | Folder | Schemas | Device |
|---|---|---|---|
| None | <root>/data/frozen | legacy exp2.types/1 and exp2.slowdown/1 (`from_legacy`) | none: the paper board, the [device] of configs/device/orin_nano_maxn.toml |
| <set_id> | <root>/data/models/<set_id> | coexit.types/1 and coexit.slowdown/1 | device.json: exactly the keys of DEVICE_KEYS |

A model set is written by ``python -m coexit.analysis model-set <set_id> --runs ...``. The laptop CLI and the board
session both find, hash and load the files through this module, so plan.inputs and the run read the same paths.
Standard library and coexit.core only (Python 3.10).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path
from typing import Any

from coexit.core.config import validate
from coexit.core.records import SlowdownFile, TypeTable
from coexit.core.request_types import ContractError

TYPES_NAME, SLOWDOWN_NAME, DEVICE_NAME = "types.json.gz", "slowdown.json", "device.json"
DEVICE_KEYS = ("name", "power_mode_id", "power_mode_name", "emc_mhz")  # the device fields a model set records


@dataclasses.dataclass(frozen=True)
class ModelFiles:
    """The files of the frozen tables (models None) or of one model set."""

    models: str | None
    types_path: Path
    slowdown_path: Path
    device_path: Path | None
    """device.json of a model set; None for the frozen tables."""


def model_files(root: Path, models: str | None) -> ModelFiles:
    """Return the model files of ``models`` under the repo root ``root``.

    Args:
        root: Repo root (coexit.__main__.MODEL_ROOT, coexit.board.session.MODEL_ROOT).
        models: Model set id (config key ``models``); None = data/frozen.

    Raises:
        ContractError: A file of the model set is missing (one per call, the first missing in the order types,
            slowdown, device).
    """
    if models is None:
        frozen = root / "data" / "frozen"
        return ModelFiles(None, frozen / TYPES_NAME, frozen / SLOWDOWN_NAME, None)
    folder = root / "data" / "models" / models
    types_path, slowdown_path, device_path = (folder / n for n in (TYPES_NAME, SLOWDOWN_NAME, DEVICE_NAME))
    for path in (types_path, slowdown_path, device_path):
        if not path.is_file():
            raise ContractError(
                f"models {models}: {path} not found; build it with python -m coexit.analysis model-set {models}"
                " --runs ..."
            )
    return ModelFiles(models, types_path, slowdown_path, device_path)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_types(files: ModelFiles) -> TypeTable:
    """Return the types table: TypeTable.from_legacy for the frozen file, else the native coexit.types/1 file."""
    with gzip.open(files.types_path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if files.models is None:
        return TypeTable.from_legacy(data)
    return validate(TypeTable, data, str(files.types_path))


def load_slowdown(files: ModelFiles) -> SlowdownFile:
    """Return the slowdown model: SlowdownFile.from_legacy for the frozen file, else the native file."""
    data = _read_json(files.slowdown_path)
    if files.models is None:
        return SlowdownFile.from_legacy(data)
    return validate(SlowdownFile, data, str(files.slowdown_path))


def load_device(files: ModelFiles) -> dict[str, Any] | None:
    """Return the device of a model set ({DEVICE_KEYS}); None for the frozen tables.

    Raises:
        ContractError: device.json is not an object with exactly the keys of DEVICE_KEYS.
    """
    if files.device_path is None:
        return None
    data = _read_json(files.device_path)
    if not isinstance(data, dict) or sorted(data) != sorted(DEVICE_KEYS):
        got = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise ContractError(
            f"{files.device_path}: expected exactly the keys {sorted(DEVICE_KEYS)}, got {got}"
        )
    return data
