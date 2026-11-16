"""DoD 8 (c3): the laptop CLI rebuilds every legacy board plan (PLAN_v1 sec. 4(c), PLAN_v1_1 minor 5 and N3).

Each case runs `coexit.__main__.main(["plan", <experiment toml>, "--out", <tmp>])`, re-reads plan.json and
config.resolved.json through their models (as the board does), and compares the plan with the legacy plan.json that
ingest copied to data/raw. The legacy fields are mapped to the new names first:

| Legacy | New |
|---|---|
| session.families, session.exits | plan.families keys (in order), plan.exits |
| session.emc_mhz | config.resolved.json device.emc_mhz |
| session.settle_s, idle_window_s, n_inputs, preprocess | plan.session |
| condition policy_key | condition method |
| condition policy.params (exit_rule -> rule; preempt_llama_at_token false when absent) | condition method_config |

Excluded: freeze and sha256 (plan level), freeze_condition_id, alpha (always null) and the policy fields the new
runtime dropped (k_short, k_long, order, lane_cap, f_rule); policy.name == policy_key and policy.f_mhz == gpu_mhz
are asserted. Everything else, estimated_wall_s, order_seed and the arrival rate included, is exact.
main_extra is the ordered subset of a 5-repeat (edgeserving, coexit) plan: keep_repeats [3, 4].
data/raw exists only after ingest (coordinator step B0); until then every case fails through conftest.need.
"""

import json
from pathlib import Path

import pytest

from coexit.__main__ import main
from coexit.core.config import Experiment
from coexit.core.records import Plan
from conftest import need

ROOT = Path(__file__).resolve().parents[1]
INGEST = '"$PY" -m coexit.analysis ingest-legacy --verify (coordinator step B0)'
CASES = {  # experiment file -> legacy run id in data/raw (legacy plan file)
    "profile": "legacy_run1",  # plans/plan_run1_3fam.json, 215 conditions
    "main": "legacy_run3",  # plan_run3.json, 105
    "main_extra": "legacy_run3x",  # plan_run3_extra.json, 28
    "nogate": "legacy_run3_nogate",  # plan_run3_nogate.json, 21
    "lp": "legacy_run3lp",  # plan_run3lp.json, 70
    "deadline_201": "legacy_run3dl_201",  # plan_run3dl_201.json, 15
    "deadline_670": "legacy_run3dl_670",  # plan_run3dl_670.json, 15
}
SESSION = ("settle_s", "idle_window_s", "n_inputs", "preprocess")
DROPPED = ("policy_key", "policy", "freeze_condition_id", "alpha")


def _legacy_method(policy: dict) -> dict:
    """Map a legacy policy spec to the new method config."""
    params = dict(policy["params"])
    rule = params.pop("exit_rule")
    if rule in ("edgeserving", "coexit"):
        params.setdefault("preempt_llama_at_token", False)
    return {"rule": rule, **params}


def _legacy_condition(cond: dict) -> dict:
    """Return a legacy condition with the new field names (closed and idle conditions are unchanged)."""
    if cond["mode"] != "open":
        return cond
    policy = cond["policy"]
    assert (policy["name"], policy["f_mhz"]) == (cond["policy_key"], cond["gpu_mhz"]), cond["condition_id"]
    assert cond["alpha"] is None, cond["condition_id"]
    kept = {k: v for k, v in cond.items() if k not in DROPPED}
    return {**kept, "method": cond["policy_key"], "method_config": _legacy_method(policy)}


def legacy_view(plan: dict) -> tuple[dict, list[dict]]:
    """Return (plan-level fields, conditions) of a legacy plan in the new names."""
    s = plan["session"]
    head = {"kind": plan["kind"], "families": s["families"], "exits": s["exits"], "emc_mhz": s["emc_mhz"]}
    head |= {k: s[k] for k in SESSION}
    head |= {"estimated_wall_s": plan["estimated_wall_s"], "order_seed": plan.get("order_seed")}
    return head, [_legacy_condition(c) for c in plan["conditions"]]


def new_view(plan: dict, cfg: dict) -> tuple[dict, list[dict]]:
    """Return (plan-level fields, conditions) of a new plan and its resolved config."""
    s = plan["session"]
    head = {"kind": plan["kind"], "families": list(plan["families"]), "exits": plan["exits"]}
    head |= {"emc_mhz": cfg["device"]["emc_mhz"], **{k: s[k] for k in SESSION}}
    head |= {"estimated_wall_s": plan["estimated_wall_s"], "order_seed": plan["order_seed"]}
    return head, plan["conditions"]


def compare(new: tuple[dict, list[dict]], old: tuple[dict, list[dict]]) -> None:
    """Assert equal plan-level fields, the same condition ids in the same order and equal conditions."""
    assert new[0] == old[0]
    assert [c["condition_id"] for c in new[1]] == [c["condition_id"] for c in old[1]]
    bad = [n["condition_id"] for n, o in zip(new[1], old[1], strict=True) if n != o]
    assert bad == [], f"{len(bad)} of {len(old[1])} conditions differ, first {bad[0]}"


def build(experiment: str, out: Path) -> tuple[dict, dict]:
    """Run the CLI for one experiment file; return (plan.json, config.resolved.json) after a model re-read."""
    toml = ROOT / "configs" / "experiments" / f"{experiment}.toml"
    assert main(["plan", str(toml), "--out", str(out)]) == 0
    plan_text = (out / "plan.json").read_text(encoding="utf-8")
    cfg_text = (out / "config.resolved.json").read_text(encoding="utf-8")
    Plan.model_validate_json(plan_text)  # the sha256 check included
    Experiment.model_validate_json(cfg_text)
    return json.loads(plan_text), json.loads(cfg_text)


@pytest.mark.data
@pytest.mark.parametrize(("experiment", "run_id"), CASES.items())
def test_c3_plan_equals_legacy(experiment: str, run_id: str, tmp_path: Path) -> None:
    legacy = json.loads(
        need(ROOT / "data" / "raw" / run_id / "plan.json", INGEST).read_text(encoding="utf-8")
    )
    plan, cfg = build(experiment, tmp_path)
    compare(new_view(plan, cfg), legacy_view(legacy))
