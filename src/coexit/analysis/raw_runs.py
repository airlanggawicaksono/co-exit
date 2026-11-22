"""Read imported runs: the runs of an analysis set, their condition manifests and their request rows.

```
configs/analysis.toml sets.<name>.runs --runs()--> [RunRef] --conditions()--> Manifest (sorted condition id)
                                                            --rows()-------> RequestRow fields, one dict per row
```

A legacy run (data/raw/legacy_*, import.json) is converted on read: manifests through
ingest.manifest_from_legacy (deadlines_s from plan.json), rows through ingest.map_legacy_row. A new run
(run.json) already holds the new formats. Rows are streamed, never held in full; ingest validated them.
Conditions come in sorted condition-id order, as the legacy analysis read them (run3.py:265).
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from coexit.analysis.ingest import IMPORT, RAW_DIR, manifest_from_legacy, map_legacy_row, stored_name
from coexit.core.config import AnalysisConfig, validate
from coexit.core.records import LegacyImport, Manifest
from coexit.core.request_types import ContractError
from coexit.shared.files import read_jsonl


@dataclasses.dataclass(frozen=True)
class RunRef:
    """One imported run of a set."""

    run_id: str
    path: Path
    legacy: bool
    session_id: str
    """Legacy: session.json session_id, else the session folder name (run3.py:262); new runs: run_id."""


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _ref(run_id: str, raw_dir: Path) -> RunRef:
    path = raw_dir / run_id
    if (path / IMPORT).is_file():
        imp = validate(LegacyImport, _read_json(path / IMPORT), str(path / IMPORT))
        sid = _read_json(path / "session.json")["session_id"] if imp.has_session_json else None
        return RunRef(run_id, path, True, sid or Path(imp.source_dir).name)
    if (path / "run.json").is_file():
        return RunRef(run_id, path, False, run_id)
    raise ContractError(f"{path}: no import.json or run.json; import it first (ingest_legacy or ingest_run)")


def runs(cfg: AnalysisConfig, set_name: str, raw_dir: Path = RAW_DIR) -> list[RunRef]:
    """Return the runs of one analysis set, in the set order (the first kept condition id wins downstream).

    Raises:
        ContractError: Unknown set, or a run that is not imported.
    """
    if set_name not in cfg.sets:
        raise ContractError(f"analysis set {set_name!r} not in configs/analysis.toml sets {sorted(cfg.sets)}")
    return [_ref(run_id, raw_dir) for run_id in cfg.sets[set_name].runs]


def _condition_ids(run: RunRef) -> list[str]:
    return sorted(p.name for p in run.path.iterdir() if (p / "manifest.json").is_file())


def conditions(run: RunRef) -> Iterator[Manifest]:
    """Yield the Manifest of every condition of a run (idle, closed and open), sorted by condition id."""
    plan = (
        {c["condition_id"]: c for c in _read_json(run.path / "plan.json")["conditions"]} if run.legacy else {}
    )
    for cid in _condition_ids(run):
        data = _read_json(run.path / cid / "manifest.json")
        if run.legacy:
            yield manifest_from_legacy(data, plan.get(data["condition_id"]))
        else:
            yield validate(Manifest, data, str(run.path / cid / "manifest.json"))


def rows(run: RunRef, cid: str) -> Iterator[dict[str, Any]]:
    """Yield the request rows of one condition in file order, with the RequestRow fields.

    Raises:
        ContractError: The condition has no requests file (idle conditions have none).
    """
    path = run.path / stored_name(f"{cid}/requests.jsonl")
    if not path.is_file():
        raise ContractError(f"{path}: no requests file for condition {cid}")
    if not run.legacy:
        yield from read_jsonl(path)
        return
    legacy = _read_json(run.path / cid / "manifest.json")
    for row in read_jsonl(path):
        yield map_legacy_row(row, legacy)
