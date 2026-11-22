"""Board run directory: the run id, the file layout, DONE.json and the OUT rule (PLAN_v1 sec. 2.8, 5.4).

Standard library and core only (Python 3.10)::

    runs/<UTC yyyymmdd-hhmmss>_<name>_<config_sha[:8]>/
      plan.json  config.resolved.json  run.json  git.diff (dirty only)  log.jsonl
      telemetry/{clocks.csv, power.csv, meta.json}  servers/<fam>.log
      <condition_id>/{manifest.json, requests.jsonl}
      DONE.json (written last)

The OUT rule never deletes anything: OUT may be absent, empty, or hold a plan.json with the same plan sha256
(resume). Anything else is refused.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
from pathlib import Path
from typing import Literal

from coexit.core.config import validate
from coexit.core.records import DoneFile
from coexit.core.request_types import ContractError
from coexit.shared.files import write_json_atomic


def run_id(name: str, config_sha256: str, now: datetime.datetime | None = None) -> str:
    """Return ``<UTC yyyymmdd-hhmmss>_<name>_<config_sha256[:8]>``; ``now`` defaults to the current UTC time."""
    when = now or datetime.datetime.now(datetime.timezone.utc)
    return f"{when.astimezone(datetime.timezone.utc):%Y%m%d-%H%M%S}_{name}_{config_sha256[:8]}"


@dataclasses.dataclass(frozen=True)
class RunDir:
    """The paths of one run directory (nothing is created here)."""

    root: Path

    @property
    def plan(self) -> Path:
        """plan.json."""
        return self.root / "plan.json"

    @property
    def config(self) -> Path:
        """config.resolved.json."""
        return self.root / "config.resolved.json"

    @property
    def run_json(self) -> Path:
        """run.json (RunManifest)."""
        return self.root / "run.json"

    @property
    def git_diff(self) -> Path:
        """git.diff, written only when the code tree is dirty."""
        return self.root / "git.diff"

    @property
    def log(self) -> Path:
        """log.jsonl (events only)."""
        return self.root / "log.jsonl"

    @property
    def telemetry(self) -> Path:
        """telemetry/ (clocks.csv, power.csv, meta.json)."""
        return self.root / "telemetry"

    @property
    def servers(self) -> Path:
        """servers/ (one <family>.log per server)."""
        return self.root / "servers"

    @property
    def done(self) -> Path:
        """DONE.json, written last."""
        return self.root / "DONE.json"

    def manifest(self, condition_id: str) -> Path:
        """<condition_id>/manifest.json."""
        return self.root / condition_id / "manifest.json"

    def requests(self, condition_id: str) -> Path:
        """<condition_id>/requests.jsonl."""
        return self.root / condition_id / "requests.jsonl"


def write_done(run: RunDir, done: DoneFile) -> None:
    """Write DONE.json atomically (the last file of a run)."""
    write_json_atomic(run.done, done.model_dump(mode="json"))


def read_done(run: RunDir) -> DoneFile | None:
    """Return the validated DONE.json, or None when the run has none (still running or crashed)."""
    if not run.done.is_file():
        return None
    return validate(DoneFile, json.loads(run.done.read_text(encoding="utf-8")), str(run.done))


def check_out_dir(out: Path, plan_sha256: str) -> Literal["new", "resume"]:
    """Apply the OUT rule: "new" for an absent or empty OUT, "resume" for OUT with the same plan sha256.

    Raises:
        ContractError: OUT is a file, holds other files without plan.json, or holds a different plan.
    """
    if not out.exists():
        return "new"
    if not out.is_dir():
        raise ContractError(f"OUT {out} is a file, not a run directory")
    plan = RunDir(out).plan
    if not plan.is_file():
        if any(out.iterdir()):
            raise ContractError(
                f"OUT {out} is not empty and has no plan.json; nothing is deleted, choose a new OUT"
            )
        return "new"
    got = json.loads(plan.read_text(encoding="utf-8")).get("sha256")
    if got != plan_sha256:
        raise ContractError(
            f"OUT {out} holds plan {got}, not {plan_sha256}; nothing is deleted, choose a new OUT"
        )
    return "resume"
