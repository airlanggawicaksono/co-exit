"""DoD 9 (c5): the new Dispatcher and ExitServer serve exactly as the legacy build 7cd1616 on a virtual clock.

| Fixture | One line | Check |
|---|---|---|
| serving_disp.jsonl.gz | (scenario, method): 39 scenarios x 8 methods | rows, ctl, sent, summary equal |
| serving_srv.jsonl.gz | one server scenario (49) | sent, n_poll, return equal |

The fixture format is in the docstring of tools/legacy/fx_runtime.py. The rigs are the legacy rigs, ported in
tests/rig.py. Legacy rows go through analysis.ingest.map_legacy_row (the RequestRow fields). The legacy summary
key "freq" (the dropped frequency actuator) is not compared. Types are the TAU_S fakes of the old LP rig, M1 comes
from data/frozen, and the method parameters are the legacy values (as in tests/test_dod_c1_decisions.py). Python
3.10, no TOML: the board runs this file too (DoD 14). Target: 100 % of rows, ctl, sent and n_poll.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from coexit.analysis.ingest import map_legacy_row
from coexit.core.arrivals import Arrival, queued_requests
from coexit.core.config import FamilyConfig, MethodConfig
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.policies import ExitPolicy, make_policy
from coexit.core.records import RequestRow, SlowdownFile
from coexit.core.scheduler_types import QueuedReq, TypeInfo
from coexit.shared.files import read_jsonl
from tests import rig

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "legacy"
N_SCENARIOS, N_SERVER = (
    39,
    49,
)  # fx_runtime: 15 fixed + 24 mix-B dispatcher scenarios; 19 fixed + 30 seeded servers
MENU = {"bert": (5, 23), "llama": (3, 15), "yolo": (1, 5)}  # legacy contracts.py:373 EXIT_MENU
METHODS = {  # legacy exits.py:61-75 _ROWS without the spec fields that MethodConfig dropped
    "all_final": {"rule": "target"},
    "all_early": {"rule": "floor"},
    "edgeserving": {"rule": "edgeserving", "C": 10.0, "tau_stat": "p95", "preempt_llama_at_token": False},
    "greedy": {"rule": "greedy", "tau_stat": "p95"},
    "coexit": {"rule": "coexit", "tau_stat": "p95", "cap_margin": 0.053, "preempt_llama_at_token": False},
    "coexit_nogate": {
        "rule": "coexit",
        "tau_stat": "p95",
        "cap_margin": -1.0,
        "preempt_llama_at_token": False,
    },
    "edgeserving_lp": {"rule": "edgeserving", "C": 10.0, "tau_stat": "p95", "preempt_llama_at_token": True},
    "coexit_lp": {"rule": "coexit", "tau_stat": "p95", "cap_margin": 0.053, "preempt_llama_at_token": True},
}


def _drop_pauses(done: dict[str, Any]) -> dict[str, Any]:
    """done_hook "drop_pauses" of the old rig (test_dispatcher_lp.py:274-277)."""
    done = dict(done)
    done.pop("pauses", None)
    return done


@pytest.fixture(scope="module")
def slowdown_model() -> LinearSlowdownModel:
    with open(ROOT / "data" / "frozen" / "slowdown.json", encoding="utf-8") as fh:
        return LinearSlowdownModel.from_file(SlowdownFile.from_legacy(json.load(fh)))


def _policy(method: str, types: dict[str, TypeInfo], slowdown_model: LinearSlowdownModel) -> ExitPolicy:
    families = {
        fam: FamilyConfig(shallow_exit=lo, final_exit=hi, deadline_s=1.0, model_id=fam, compile="off")
        for fam, (lo, hi) in MENU.items()
    }
    return make_policy(
        method, TypeAdapter(MethodConfig).validate_python(METHODS[method]), types, slowdown_model, families
    )


def _items(schedule: list[dict[str, Any]], deadlines_s: dict[str, float] | None) -> list[QueuedReq]:
    """Legacy schedule items -> QueuedReq (times after t0); a missing deadline gets the family deadline."""
    assert all(it["k_override"] is None for it in schedule)
    arrivals = [Arrival(it["req_id"], it["type_id"], it["t_arrival_ns"]) for it in schedule]
    filled = queued_requests(deadlines_s, arrivals, 0) if deadlines_s else [None] * len(arrivals)
    out = []
    for it, f in zip(schedule, filled, strict=True):
        dl = it["t_deadline_ns"] if it["t_deadline_ns"] is not None or f is None else f.t_deadline_ns
        out.append(
            QueuedReq(it["req_id"], it["type_id"], it["type_id"].split(":")[0], it["t_arrival_ns"], dl)
        )
    return out


def _serve(
    line: dict[str, Any], types: dict[str, TypeInfo], slowdown_model: LinearSlowdownModel, out: Path
) -> dict[str, Any]:
    """Run one dispatcher scenario on the new rig; return what the fixture line records."""
    sc, kw = line["scenario"], dict(line["scenario"]["rig"])
    if "done_hook" in kw:
        kw["done_hook"] = {"drop_pauses": _drop_pauses}[kw["done_hook"]]
    d = rig.VirtualLPDispatcher(types, **kw)
    cond = sc["cond"]
    policy = _policy(line["method"], types, slowdown_model)
    items = _items(line["schedule"], cond.get("deadlines_s"))
    summary = d.run_open(
        cond["condition_id"], items, policy, out, f_mhz=cond["gpu_mhz"], n_warmup=cond["n_warmup"]
    )
    rows = list(read_jsonl(out / "requests.jsonl"))
    ctx = {"mode": "open", "lp": policy.uses_limited_preemption}
    for r in rows:
        RequestRow.model_validate(r, context=ctx)
    sent = {fam: a.sent_msgs() for fam, (a, _b) in d.pairs.items() if a.sent}
    return {"rows": rows, "ctl": d.ctl, "sent": sent, "summary": summary}


def _legacy(line: dict[str, Any]) -> dict[str, Any]:
    cond = line["scenario"]["cond"]
    manifest = {"condition_id": cond["condition_id"], "mode": "open"}
    summary = {k: v for k, v in line["summary"].items() if k != "freq"}
    rows = [map_legacy_row(r, manifest) for r in line["rows"]]
    return {"rows": rows, "ctl": line["ctl"], "sent": line["sent"], "summary": summary}


@pytest.mark.parametrize("method", list(METHODS))
def test_c5_dispatcher(method: str, slowdown_model: LinearSlowdownModel, tmp_path: Path) -> None:
    types = rig.tau_types()
    lines = [x for x in read_jsonl(FIXTURES / "serving_disp.jsonl.gz") if x["method"] == method]
    assert len(lines) == N_SCENARIOS
    bad = []
    for k, line in enumerate(lines):
        got, want = _serve(line, types, slowdown_model, tmp_path / f"s{k:02d}"), _legacy(line)
        diff = [part for part in want if got[part] != want[part]]
        if diff:
            bad.append((line["scenario"]["name"], diff))
    assert bad == [], f"{method}: {len(bad)} of {len(lines)} scenarios differ (scenario, parts): {bad[:5]}"


def test_c5_server() -> None:
    lines = list(read_jsonl(FIXTURES / "serving_srv.jsonl.gz"))
    assert len(lines) == N_SERVER
    bad = []
    for line in lines:
        sc = line["scenario"]
        adapter = rig.BoomAt5 if sc["adapter"] == "boom_at_5" else rig.FakeAdapter
        srv, conn = rig.make_server(sc["family"], sc["exit"], sc["seg_ms"], adapter)
        for t_ms, msg in line["inbox"]:
            conn.at(t_ms, msg.encode("utf-8") if isinstance(msg, str) else msg)
        if sc["close_peer"]:
            conn._peer.close()
        try:
            ret = srv.serve(conn)
        except ValueError:  # unknown op or unparseable message (the old tests pin ValueError)
            ret = "raise:ValueError"
        got = {"sent": conn.sent_msgs(), "n_poll": conn.n_poll, "return": ret}
        diff = [k for k in got if got[k] != line[k]]
        if diff:
            bad.append((sc["name"], diff))
    assert bad == [], f"{len(bad)} of {len(lines)} server scenarios differ (scenario, parts): {bad[:5]}"
