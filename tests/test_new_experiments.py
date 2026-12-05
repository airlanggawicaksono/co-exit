"""The four new experiment files and the two new device files plan on the laptop (PLAN_v1 stream D).

Covered: every experiment plans with exit code 0 using its device file; condition counts and the estimated wall
time; the run-clock deadlines of the two MAXN mains equal k x solo P95 of the final type at the run clock; each k is
the paper ratio (defaults deadline / solo P95 at the table's top level, 4 decimals); the arrival rate follows the run
clock; the level sets of the profiling files; config.resolved.json carries the device file used.
Tests are laptop side (tomllib, no torch) and write only under tmp_path.
"""

import gzip
import json
from pathlib import Path

import pytest
import tomllib

from coexit.__main__ import main
from coexit.core.arrivals import rate_for_load
from coexit.core.records import TypeTable

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "configs" / "experiments"
DEV = ROOT / "configs" / "device"
FROZEN_TYPES = ROOT / "data" / "frozen" / "types.json.gz"
DEFAULTS = ROOT / "configs" / "defaults.toml"

MAINS = {"main_maxn_f612": 612, "main_maxn_f816": 816}
PROFILES = {
    # name: (device file, conditions, estimated_wall_s, intended main clock)
    "profile_n15w": ("orin_nano_15w", 196, 6920.0, 612),
    "profile_n25w": ("orin_nano_25w", 215, 7585.0, 918),
}
DEVICE_FILES = ["orin_nano_maxn", "orin_nano_15w", "orin_nano_25w"]


def _toml(path: Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def _plan(tmp_path: Path, name: str, device: str | None) -> tuple[dict, dict]:
    argv = ["plan", str(EXP / f"{name}.toml")]
    if device is not None:
        argv += ["--device", str(DEV / f"{device}.toml")]
    out = tmp_path / name
    assert main([*argv, "--out", str(out)]) == 0
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    cfg = json.loads((out / "config.resolved.json").read_text(encoding="utf-8"))
    return plan, cfg


@pytest.fixture(scope="module")
def frozen_types() -> TypeTable:
    with gzip.open(FROZEN_TYPES, "rt", encoding="utf-8") as f:
        return TypeTable.from_legacy(json.load(f))


@pytest.fixture(scope="module")
def defaults() -> dict:
    return _toml(DEFAULTS)


def _final_p95(types: TypeTable, defaults: dict, fam: str, f_mhz: int) -> float:
    final = defaults["families"][fam]["target_exit"]
    spec = next(t for t in types.types if t.type_id == f"{fam}:{final}")
    return spec.tau_s[f_mhz].p95


@pytest.mark.parametrize("name", sorted(MAINS))
def test_main_plans_with_105_conditions(tmp_path: Path, name: str) -> None:
    plan, cfg = _plan(tmp_path, name, None)
    assert len(plan["conditions"]) == 105
    assert all(c["gpu_mhz"] == MAINS[name] for c in plan["conditions"])
    assert cfg["device"]["power_mode_name"] == "MAXN_SUPER"


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profile_plans_with_counts_and_device(tmp_path: Path, name: str) -> None:
    device, n_cond, wall_s, _ = PROFILES[name]
    plan, cfg = _plan(tmp_path, name, device)
    assert len(plan["conditions"]) == n_cond
    assert plan["estimated_wall_s"] == wall_s
    dev = _toml(DEV / f"{device}.toml")["device"]
    for key in ("power_mode_name", "power_mode_id", "emc_mhz"):
        assert cfg["device"][key] == dev[key]


@pytest.mark.parametrize("name", sorted(MAINS))
def test_main_deadlines_follow_run_clock(
    tmp_path: Path, name: str, frozen_types: TypeTable, defaults: dict
) -> None:
    f_mhz = MAINS[name]
    k = _toml(EXP / f"{name}.toml")["experiment"]["run_clock"]["deadline_k"]
    plan, _ = _plan(tmp_path, name, None)
    seen: set[str] = set()
    for cond in plan["conditions"]:
        assert cond["deadlines_s"]
        for fam, got in cond["deadlines_s"].items():
            want = k[fam] * _final_p95(frozen_types, defaults, fam, f_mhz)
            assert abs(got - want) <= 1e-12
            seen.add(fam)
    assert seen == {"bert", "llama", "yolo"}


@pytest.mark.parametrize("name", sorted(MAINS))
def test_k_is_the_paper_ratio(name: str, frozen_types: TypeTable, defaults: dict) -> None:
    k = _toml(EXP / f"{name}.toml")["experiment"]["run_clock"]["deadline_k"]
    assert set(k) == {"bert", "llama", "yolo"}
    for fam, value in k.items():
        top = _final_p95(frozen_types, defaults, fam, frozen_types.f_max_mhz)
        assert value == round(defaults["families"][fam]["deadline_s"] / top, 4)


@pytest.mark.parametrize("name", sorted(MAINS))
def test_main_rate_follows_run_clock(tmp_path: Path, name: str, frozen_types: TypeTable) -> None:
    plan, _ = _plan(tmp_path, name, None)
    checked = set()
    for cond in plan["conditions"]:
        w = cond["workload"]
        if (w["name"], w["arrival"]) in checked or w["arrival"] != "poisson" or w["rho"] != 0.9:
            continue
        checked.add((w["name"], w["arrival"]))
        want = rate_for_load(w["rho"], w, frozen_types, MAINS[name])
        assert w["rate_per_s"] == pytest.approx(want, rel=1e-12)
    assert checked == {("mixA", "poisson"), ("mixB", "poisson")}


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profile_level_sets(name: str) -> None:
    device, _, _, main_clock = PROFILES[name]
    exp = _toml(EXP / f"{name}.toml")["experiment"]
    levels = _toml(DEV / f"{device}.toml")["device"]["gpu_levels_mhz"]
    solo, corun, held = exp["solo_levels_mhz"], exp["corun_levels_mhz"], exp["heldout_level_mhz"]
    assert set(corun) <= set(solo)
    assert max(solo) == max(levels)
    assert held in levels
    assert held not in solo and held not in corun
    assert main_clock in corun


def test_device_files_share_a_name() -> None:
    names = {_toml(DEV / f"{d}.toml")["device"]["name"] for d in DEVICE_FILES}
    assert names == {"jetson_orin_nano_super"}
