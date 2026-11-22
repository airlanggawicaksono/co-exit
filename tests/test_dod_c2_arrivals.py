"""DoD 7 (c2): the new arrival schedule and family deadlines rebuild every legacy open run in data/raw.

For every open condition (manifest mode "open") of data/raw/legacy_*/, core.arrivals.schedule(workload, n_requests,
seed) and core.arrivals.queued_requests(deadlines_s, ...) of its plan condition must give, for every request row:

    t_arrival - t0,  the arrival type (req_type_id, else type_id; legacy run3.py:53-60),  t_deadline - t_arrival

The legacy files do not store t0, so t0 = the row time of the first scheduled request minus its schedule time.
Target: 254 of 254 runs, 0 mismatched rows. data/raw is written by the coordinator's B0 step; until then this
test fails through conftest.need (never skips).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from coexit.core.arrivals import queued_requests, schedule
from coexit.core.records import Workload
from coexit.shared.files import read_jsonl
from conftest import need

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
N_OPEN_RUNS = 254  # PLAN_v1 sec. 4(c): open runs of run3, run3x, run3_nogate, run3lp, run3dl_201, run3dl_670


def _open_runs(raw: Path) -> Iterator[tuple[Path, dict]]:
    """Yield (condition dir, legacy plan condition) for every open condition of every legacy session."""
    for session in sorted(raw.glob("legacy_*")):
        plan = json.loads((session / "plan.json").read_text(encoding="utf-8"))
        conditions = {c["condition_id"]: c for c in plan["conditions"]}
        for path in sorted(session.glob("*/manifest.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("mode") == "open":
                yield path.parent, conditions[manifest["condition_id"]]


def _row_key(row: dict, t0_ns: int) -> tuple:
    dl = row["t_deadline_ns"]
    rel = None if dl is None else dl - row["t_arrival_ns"]
    return row["t_arrival_ns"] - t0_ns, row.get("req_type_id", row["type_id"]), rel


def _mismatched_rows(cdir: Path, cond: dict) -> int:
    """Number of rows that differ from the rebuilt schedule; a missing or extra row counts as one."""
    rows = {r["req_id"]: r for r in read_jsonl(cdir / "requests.jsonl.gz")}
    sched = schedule(Workload.model_validate(cond["workload"]), cond["n_requests"], cond["seed"])
    extra = len(set(rows) ^ {a.req_id for a in sched})
    if extra or not sched:
        return extra or len(rows) or 1
    t0 = rows[sched[0].req_id]["t_arrival_ns"] - sched[0].t_arrival_ns
    queued = queued_requests(cond["deadlines_s"], sched, t0)
    want = [
        (a.t_arrival_ns, q.type_id, q.t_deadline_ns - q.t_arrival_ns)
        for a, q in zip(sched, queued, strict=True)
    ]
    return sum(_row_key(rows[a.req_id], t0) != w for a, w in zip(sched, want, strict=True))


@pytest.mark.data
def test_c2_arrivals() -> None:
    raw = need(
        RAW, "the coordinator's B0 step (ingest the legacy sessions: python -m coexit.analysis ingest-legacy)"
    )
    runs = list(_open_runs(raw))
    bad = {}
    for cdir, cond in runs:
        n = _mismatched_rows(cdir, cond)
        if n:
            bad[f"{cdir.parent.name}/{cdir.name}"] = n
    assert len(runs) == N_OPEN_RUNS, f"{len(runs)} open runs in data/raw, expected {N_OPEN_RUNS}"
    assert bad == {}, f"{len(bad)} of {len(runs)} runs have mismatched rows: {dict(list(bad.items())[:5])}"
