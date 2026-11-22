"""DoD 6 (c1): the new exit policies and AdmissionCore make the decisions of the legacy build 7cd1616.

| Fixture | Content | Check |
|---|---|---|
| decisions_<method>.jsonl.gz | 2000 seeded views per method | ExitPolicy.decide == legacy admit_exits, pause_ids |
| sequences_<method>.jsonl.gz | 7 cells x 5 seeds per method | every AdmissionCore Decision == the legacy Decision |

The fixture format is in the docstring of tools/legacy/fx_runtime.py. Types and M1 come from data/frozen. The
method parameters and the exit menu are the legacy values (exits.py:61-75 _ROWS; contracts.py:372-375 EDGESERVING_C,
EXIT_MENU, COEXIT_CAP_MARGIN), which configs/defaults.toml copies. This file also runs on the board under Python 3.10
(DoD 14), so it reads no TOML. Target: 100 % of 16000 views and 280 sequences.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from coexit.core.admission import AdmissionCore
from coexit.core.config import FamilyConfig, MethodConfig
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.policies import ExitPolicy, make_policy
from coexit.core.records import SlowdownFile, TypeTable
from coexit.core.scheduler_types import Decision, DispatchView, InServiceReq, PreemptionState, QueuedReq
from coexit.shared.files import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "legacy"
FROZEN = ROOT / "data" / "frozen"
N_VIEWS, N_SEQUENCES = 2000, 35  # fx_runtime.py:80-82 N_VIEWS; 7 cells x N_REPS 5
F_MHZ = 1020  # gpu_mhz of the old rig condition (exp2/tests/test_serve_dispatcher.py:64) = plan_run3.py:54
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
DECISION_FIELDS = ("admitted", "expired", "n_in_service_at_admit", "run_type_ids", "pause_ids")


@pytest.fixture(scope="module")
def frozen() -> tuple[dict, LinearSlowdownModel, int]:
    """(type infos, M1, f_max) from the verbatim frozen model files."""
    with gzip.open(FROZEN / "types.json.gz", "rt", encoding="utf-8") as fh:
        table = TypeTable.from_legacy(json.load(fh))
    with open(FROZEN / "slowdown.json", encoding="utf-8") as fh:
        slowdown_model = LinearSlowdownModel.from_file(SlowdownFile.from_legacy(json.load(fh)))
    return table.type_infos(), slowdown_model, table.f_max_mhz


def _policy(method: str, frozen: tuple[dict, LinearSlowdownModel, int]) -> ExitPolicy:
    types, slowdown_model, _ = frozen
    # Only floor_exit and target_exit reach the policies; the other fields are required by FamilyConfig.
    families = {
        fam: FamilyConfig(shallow_exit=lo, final_exit=hi, deadline_s=1.0, model_id=fam, compile="off")
        for fam, (lo, hi) in MENU.items()
    }
    config = TypeAdapter(MethodConfig).validate_python(METHODS[method])
    return make_policy(method, config, types, slowdown_model, families)


def _queued(o: dict) -> QueuedReq:
    assert o["k_override"] is None, o  # the new QueuedReq has no k_override; ExitPolicy never read it
    return QueuedReq(o["req_id"], o["type_id"], o["family"], o["t_arrival_ns"], o["t_deadline_ns"])


def _view(o: dict, f_max: int) -> DispatchView:
    """Legacy DispatchView.to_json -> DispatchView; f_current_mhz None -> f_max (PLAN_v1_1 S0.6 D8)."""
    in_service = tuple(
        InServiceReq(x["req_id"], x["type_id"], x["family"], x["t_admit_ns"], x.get("t_deadline_ns"))
        for x in o["in_service"]
    )
    f = o["f_current_mhz"]
    return DispatchView(
        o["now_ns"], tuple(_queued(q) for q in o["queue"]), in_service, f_max if f is None else f
    )


def _lp(o: dict | None) -> PreemptionState | None:
    if o is None:
        return None
    return PreemptionState(dict(o["paused"]), set(o["pause_pending"]), dict(o["paused_ns"]))


def _load_lp(lp: PreemptionState, o: dict) -> None:
    """Overwrite the dispatcher-owned LP state with the recorded state (the legacy Recorder logged it)."""
    lp.paused.clear()
    lp.paused.update(o["paused"])
    lp.pause_pending.clear()
    lp.pause_pending.update(o["pause_pending"])
    lp.paused_ns.clear()
    lp.paused_ns.update(o["paused_ns"])


def _decide(policy: ExitPolicy, line: dict, f_max: int) -> dict:
    dec = policy.decide(_view(line["view"], f_max), _lp(line["lp"]))
    return {
        "admit_exits": [list(pair) for pair in zip(dec.admitted, dec.run_type_ids, strict=True)],
        "pause_ids": list(dec.pause_ids),
    }


def _fields(dec: Decision) -> dict:
    return {name: list(getattr(dec, name)) for name in DECISION_FIELDS}


def _call(core: AdmissionCore, kind: str, payload: object, now_ns: int) -> Decision:
    if kind == "arrive":
        return core.arrive(_queued(payload), now_ns)
    if kind == "done":
        return core.done(payload, now_ns)
    assert kind == "tick", kind
    return core.tick(now_ns)


def _first_difference(method: str, line: dict, frozen: tuple[dict, LinearSlowdownModel, int]) -> int | None:
    """Index of the first event whose Decision differs from the legacy one, or None."""
    policy = _policy(method, frozen)  # one policy per sequence, as in fx_runtime._sequence
    lp = PreemptionState() if policy.uses_limited_preemption else None
    core = AdmissionCore(policy, F_MHZ, lp)
    for k, ((kind, payload, now_ns, lp_before), want) in enumerate(
        zip(line["events"], line["decisions"], strict=True)
    ):
        if lp_before is not None:
            _load_lp(lp, lp_before)
        got = _fields(_call(core, kind, payload, now_ns))
        if want["commanded_f"] is not None or got != {name: want[name] for name in DECISION_FIELDS}:
            return k
    return None


@pytest.mark.parametrize("method", list(METHODS))
def test_c1_views(method: str, frozen: tuple[dict, LinearSlowdownModel, int]) -> None:
    policy = _policy(method, frozen)  # one policy serves every view of a method, as in fx_runtime
    lines = list(read_jsonl(FIXTURES / f"decisions_{method}.jsonl.gz"))
    assert len(lines) == N_VIEWS
    bad = [k for k, line in enumerate(lines) if _decide(policy, line, frozen[2]) != line["out"]]
    assert bad == [], f"{method}: {len(bad)} of {len(lines)} views differ; first {bad[:5]}"


@pytest.mark.parametrize("method", list(METHODS))
def test_c1_sequences(method: str, frozen: tuple[dict, LinearSlowdownModel, int]) -> None:
    lines = list(read_jsonl(FIXTURES / f"sequences_{method}.jsonl.gz"))
    assert len(lines) == N_SEQUENCES
    found = [(line["cell"], line["seed"], _first_difference(method, line, frozen)) for line in lines]
    bad = [x for x in found if x[2] is not None]
    assert bad == [], f"{method}: {len(bad)} of {len(lines)} sequences differ (cell, seed, event): {bad[:5]}"
