"""The laptop plan CLI with a device file, a model set and the run-clock load rule (PLAN_v1 A1-A5, stream K).

| Case | Want |
|---|---|
| paper experiments, no --device, no models, no run_clock | the bytes of today (PLAN_v0 sha256), no new key in the dumps |
| --device | the device layer is the named file; the default is configs/device/orin_nano_maxn.toml |
| models = <set_id> | the plan reads data/models/<set_id>/ (MODEL_ROOT is a tmp folder); a missing set exits 2 |
| coverage R1, R2a, R2b (shallow type), R3, R4, R6 | exit 2 with the exact line of the rule |
| experiment.run_clock | rate at gpu_mhz; deadline = k_f x P95 of the final type at gpu_mhz, computed from the table |

Every expected deadline is computed from data/frozen/types.json.gz; k_f = round(families.<f>.deadline_s / P95 of the
final type at f_max, 4) is computed as well, so no llama or yolo deadline literal is pinned here.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import coexit.__main__ as cli
from coexit.core.arrivals import rate_for_load
from coexit.core.config import DeviceConfig, Experiment, validate
from coexit.core.plan import check_open_coverage
from coexit.core.request_types import ContractError
from coexit.shared.files import sha256_content, sha256_file
from coexit.shared.model_files import (
    DEVICE_NAME,
    SLOWDOWN_NAME,
    TYPES_NAME,
    load_slowdown,
    load_types,
    model_files,
)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs" / "experiments"
PAPER_SHA256 = {  # PLAN_v0 "Plan sha256 today" (commit 3d75f9a): plan.json, config.resolved.json
    "main": (
        "31fc0e288f30693d60e60eddb1d04d64210dcf56e3a877058f7326c72dd17dff",
        "820fbd8ed84782750f1bd4f65e696e20adc4d2042f7e23d87e442e6d3c1d5d00",
    ),
    "profile_vision": (
        "a55f476506588437f125440efbb7b30d3359c062ba04d29a4f8839c914a0e1d8",
        "0d301700216959f2a5073dcfbdb12ac77b6096b7c609b9022920f3e4ecbdd935",
    ),
}
MAXN = {
    "name": "jetson_orin_nano_super",
    "power_mode_id": 2,
    "power_mode_name": "MAXN_SUPER",
    "emc_mhz": 3199.0,
}
N15W = {"name": "jetson_orin_nano_super", "power_mode_id": 0, "power_mode_name": "15W", "emc_mhz": 2133.0}
DEVICE_REST = {
    "gpu_levels_mhz": [306, 408, 510, 612, 714, 816, 918, 1020],
    "memory_gb": 8,
    "l4t_release": "R36.5",
}
N15W_LEVELS = [306, 408, 510, 612]
VISION_FAMILY = '{"floor_exit": 2, "target_exit": 11, "deadline_s": 0.1, "model_id": "x", "compile": "on"}'


def _plan(capsys, out: Path, *args: str, exp: str = "main") -> tuple[int, str]:
    """Run `python -m coexit plan <exp> <args> --out <out>`; return (exit code, stderr)."""
    rc = cli.main(["plan", str(EXPERIMENTS / f"{exp}.toml"), *args, "--out", str(out)])
    return rc, capsys.readouterr().err


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _device_toml(path: Path, device: dict, **rest) -> Path:
    """Write a device file (layer 2) with the four model-set keys and the rest of the MAXN file."""
    fields = {**device, **DEVICE_REST, **rest}
    lines = ["[device]", *(f"{k} = {json.dumps(v)}" for k, v in fields.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _model_set(
    root: Path,
    set_id: str,
    device: dict,
    drop_beta: str | None = None,
    drop_tau: tuple[str, int] | None = None,
) -> Path:
    """Write data/models/<set_id>/ under root: the frozen tables in the native schemas and device.json.

    drop_beta removes every beta of one family; drop_tau = (type id, level) removes one solo time.
    """
    frozen = model_files(ROOT, None)
    folder = root / "data" / "models" / set_id
    folder.mkdir(parents=True)
    types = load_types(frozen).model_dump(mode="json")
    if drop_tau is not None:
        spec = next(t for t in types["types"] if t["type_id"] == drop_tau[0])
        del spec["tau_s"][str(drop_tau[1])]
    with gzip.GzipFile(folder / TYPES_NAME, "wb", compresslevel=9, mtime=0) as fh:
        fh.write(json.dumps(types).encode("utf-8"))
    slowdown = load_slowdown(frozen).model_dump(mode="json")
    if drop_beta is not None:
        beta = slowdown["params"]["beta"]
        slowdown["params"]["beta"] = {k: v for k, v in beta.items() if not k.startswith(f"{drop_beta}|")}
    (folder / SLOWDOWN_NAME).write_text(json.dumps(slowdown), encoding="utf-8")
    (folder / DEVICE_NAME).write_text(json.dumps(device), encoding="utf-8")
    return folder


def _frozen():
    return load_types(model_files(ROOT, None))


def _main_config(capsys, tmp_path: Path) -> Experiment:
    rc, err = _plan(capsys, tmp_path / "paper")
    assert rc == 0, err
    return validate(Experiment, _json(tmp_path / "paper" / "config.resolved.json"), "config.resolved.json")


# ----------------------------------------------------------------------------------------------- device
def test_power_mode_name_accepts_board_names_and_refuses_lower_case():
    for name in ("15W", "25W", "MAXN_SUPER"):
        assert validate(DeviceConfig, {**MAXN, **DEVICE_REST, "power_mode_name": name}, "device")
    with pytest.raises(ContractError, match="power_mode_name"):
        validate(DeviceConfig, {**MAXN, **DEVICE_REST, "power_mode_name": "15w"}, "device")


def test_device_option_is_used_and_default_unchanged(tmp_path, capsys):
    rc, err = _plan(capsys, tmp_path / "default")
    assert rc == 0, err
    rc, err = _plan(capsys, tmp_path / "named", "--device", str(cli.DEFAULT_DEVICE))
    assert rc == 0, err
    for name in ("plan.json", "config.resolved.json"):
        assert sha256_file(tmp_path / "named" / name) == sha256_file(tmp_path / "default" / name)
    other = _device_toml(tmp_path / "big.toml", MAXN, memory_gb=16)
    rc, err = _plan(capsys, tmp_path / "big", "--device", str(other))
    assert rc == 0, err
    assert _json(tmp_path / "big" / "config.resolved.json")["device"]["memory_gb"] == 16


# ----------------------------------------------------------------------------------------------- paper bytes
@pytest.mark.parametrize("exp", sorted(PAPER_SHA256))
def test_paper_plans_keep_their_bytes(exp, tmp_path, capsys):
    rc, err = _plan(capsys, tmp_path, exp=exp)
    assert rc == 0, err
    plan_sha, config_sha = PAPER_SHA256[exp]
    assert sha256_file(tmp_path / "plan.json") == plan_sha
    assert sha256_file(tmp_path / "config.resolved.json") == config_sha
    resolved = _json(tmp_path / "config.resolved.json")
    assert "models" not in resolved
    assert "run_clock" not in resolved["experiment"]


def test_rate_for_load_default_level_is_f_max():
    types = _frozen()
    mix = {"types": ["bert:23", "yolo:5"], "probs": [0.5, 0.5]}
    assert rate_for_load(0.6, mix, types) == rate_for_load(0.6, mix, types, None)
    assert rate_for_load(0.6, mix, types) == rate_for_load(0.6, mix, types, types.f_max_mhz)
    with pytest.raises(ContractError, match="no solo time at 918 MHz"):
        rate_for_load(0.6, mix, types, 918)


# ----------------------------------------------------------------------------------------------- model sets
def test_missing_model_set_exits_2(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "MODEL_ROOT", tmp_path)
    rc, err = _plan(capsys, tmp_path / "out", "--set", "models=absent_set")
    assert rc == 2
    assert "models absent_set: " in err
    assert "not found; build it with python -m coexit.analysis model-set absent_set --runs ..." in err


def test_native_model_set_plans_with_its_own_sha256(tmp_path, capsys, monkeypatch):
    rc, err = _plan(capsys, tmp_path / "paper")
    assert rc == 0, err
    folder = _model_set(tmp_path / "root", "orin_nano_maxn_test", MAXN)
    monkeypatch.setattr(cli, "MODEL_ROOT", tmp_path / "root")
    rc, err = _plan(capsys, tmp_path / "set", "--set", "models=orin_nano_maxn_test")
    assert rc == 0, err
    plan = _json(tmp_path / "set" / "plan.json")
    assert plan["inputs"]["types_sha256"] == sha256_content(folder / TYPES_NAME)
    assert plan["inputs"]["slowdown_sha256"] == sha256_content(folder / SLOWDOWN_NAME)
    assert plan["inputs"]["types_sha256"] != _json(tmp_path / "paper" / "plan.json")["inputs"]["types_sha256"]
    assert plan["conditions"] == _json(tmp_path / "paper" / "plan.json")["conditions"]  # same table content
    assert _json(tmp_path / "set" / "config.resolved.json")["models"] == "orin_nano_maxn_test"


def test_model_set_without_yolo_betas_exits_2_with_r4(tmp_path, capsys, monkeypatch):
    _model_set(tmp_path, "no_yolo", MAXN, drop_beta="yolo")
    monkeypatch.setattr(cli, "MODEL_ROOT", tmp_path)
    rc, err = _plan(capsys, tmp_path / "out", "--set", "models=no_yolo")
    assert rc == 2
    assert "  slowdown has no beta for yolo at 1020 MHz (betas at [])\n" in err
    assert "beta for bert" not in err


def test_shallow_type_without_solo_time_at_the_clock_exits_2_with_r2b(tmp_path, capsys, monkeypatch):
    """The shallow type of a mix family is in M although no mix holds it (every method but All-Final runs it).

    TypeTable itself requires a solo time at every co-run level, so a missing one can only sit at a level outside
    them: 714 MHz, which also gives the R1 line.
    """
    _model_set(tmp_path, "no_yolo1_714", MAXN, drop_tau=("yolo:1", 714))
    monkeypatch.setattr(cli, "MODEL_ROOT", tmp_path)
    rc, err = _plan(
        capsys, tmp_path / "out", "--set", "models=no_yolo1_714", "--set", "experiment.gpu_mhz=714"
    )
    assert rc == 2
    assert "  type yolo:1 has no solo time at 714 MHz (levels [408, 612, 816, 1020])\n" in err
    assert "type yolo:5 has no solo time" not in err  # the final type keeps its 714 time
    assert "  experiment.gpu_mhz 714 is not a co-run level of the types table" in err


def test_sim_kind_refuses_models(tmp_path, capsys):
    rc, err = _plan(capsys, tmp_path, "--set", "models=orin_nano_maxn_test", exp="sim_pilot")
    assert rc == 2
    assert "experiment kind sim reads data/frozen only; models must be absent" in err


# ----------------------------------------------------------------------------------------------- coverage
def test_clock_outside_corun_levels_exits_2_with_r1(tmp_path, capsys):
    rc, err = _plan(capsys, tmp_path / "f918", "--set", "experiment.gpu_mhz=918")
    assert rc == 2
    line = "experiment.gpu_mhz 918 is not a co-run level of the types table; covered levels [612, 816, 1020]"
    assert err.startswith("coexit plan: coverage:\n  " + line + "\n")
    for f in (612, 816):
        rc, err = _plan(capsys, tmp_path / f"f{f}", "--set", f"experiment.gpu_mhz={f}")
        assert rc == 0, err


def test_vision_mix_without_models_exits_2_with_r2a(tmp_path, capsys):
    rc, err = _plan(
        capsys,
        tmp_path,
        "--set",
        f"families.dinov2={VISION_FAMILY}",
        "--set",
        'mixes.V={"dinov2:11": 0.5, "bert:23": 0.5}',
        "--set",
        'experiment.cells=[{"mix": "V", "arrival": "poisson", "cv_a": 1.0, "rho": 0.6}]',
    )
    assert rc == 2
    assert "  type dinov2:11 is not in the types table (families ['bert', 'llama', 'yolo'])\n" in err
    assert "bert:23" not in err


def test_slowdown_other_than_m1_fails_r3(tmp_path, capsys):
    cfg = _main_config(capsys, tmp_path)
    types, slowdown = _frozen(), load_slowdown(model_files(ROOT, None))
    check_open_coverage(cfg, types, slowdown)  # the paper slice is covered
    with pytest.raises(ContractError, match="slowdown model is M4; the runtime needs M1"):
        check_open_coverage(cfg, types, slowdown.model_copy(update={"name": "M4"}))


def test_device_other_than_the_tables_exits_2_with_r6(tmp_path, capsys, monkeypatch):
    device = _device_toml(tmp_path / "n15w.toml", N15W, gpu_levels_mhz=N15W_LEVELS)
    rc, err = _plan(capsys, tmp_path / "frozen", "--device", str(device), "--set", "experiment.gpu_mhz=612")
    assert rc == 2
    want = (
        "coexit plan: coverage: device jetson_orin_nano_super power mode 15W (id 0, EMC 2133.0 MHz) differs from"
        " the device of the frozen types (jetson_orin_nano_super power mode MAXN_SUPER (id 2, EMC 3199.0 MHz));"
        " name a model set measured on this device\n"
    )
    assert err == want
    _model_set(tmp_path / "root", "orin_nano_15w_test", N15W)  # a set measured on this device is accepted
    monkeypatch.setattr(cli, "MODEL_ROOT", tmp_path / "root")
    args = ("--device", str(device), "--set", "experiment.gpu_mhz=612", "--set", "models=orin_nano_15w_test")
    rc, err = _plan(capsys, tmp_path / "set", *args)
    assert rc == 0, err
    assert _json(tmp_path / "set" / "config.resolved.json")["device"]["power_mode_name"] == "15W"


# ----------------------------------------------------------------------------------------------- run clock
def _deadline_k(cfg: Experiment, types) -> dict[str, float]:
    """k_f = round(families.<f>.deadline_s / P95 of the final type at f_max, 4) (PLAN_v1 orchestrator override)."""
    specs = {t.type_id: t for t in types.types}
    return {
        f: round(c.deadline_s / specs[f"{f}:{c.final_exit}"].tau_s[types.f_max_mhz].p95, 4)
        for f, c in cfg.families.items()
    }


def test_run_clock_rate_and_deadlines_follow_the_clock(tmp_path, capsys):
    cfg, types = _main_config(capsys, tmp_path), _frozen()
    specs = {t.type_id: t for t in types.types}
    k = _deadline_k(cfg, types)
    rule = json.dumps({"deadline_k": k})
    args = ("--set", "experiment.gpu_mhz=612", "--set", f"experiment.run_clock={rule}")
    rc, err = _plan(capsys, tmp_path / "clock", *args)
    assert rc == 0, err
    assert _json(tmp_path / "clock" / "config.resolved.json")["experiment"]["run_clock"] == {"deadline_k": k}
    conds = _json(tmp_path / "clock" / "plan.json")["conditions"]
    for c in conds:
        w = c["workload"]
        assert w["rate_per_s"] == rate_for_load(w["rho"], w, types, 612)
        for f, d in c["deadlines_s"].items():
            assert d == k[f] * specs[f"{f}:{cfg.families[f].final_exit}"].tau_s[612].p95
    first = next(c for c in conds if c["condition_id"].startswith("A_p_rho060_"))
    assert round(first["workload"]["rate_per_s"], 4) == 5.4439
    assert abs(first["deadlines_s"]["bert"] - 0.159298455792) < 1e-12
    # Without run_clock the clock changes nothing in the load: rate at f_max, deadlines of the families.
    rc, err = _plan(capsys, tmp_path / "paper612", "--set", "experiment.gpu_mhz=612")
    assert rc == 0, err
    paper = next(
        c
        for c in _json(tmp_path / "paper612" / "plan.json")["conditions"]
        if c["condition_id"].startswith("A_p_rho060_")
    )
    assert round(paper["workload"]["rate_per_s"], 4) == 8.5571
    assert paper["deadlines_s"] == {f: cfg.families[f].deadline_s for f in paper["deadlines_s"]}


FULL_K = '{"deadline_k": {"bert": 1.5, "llama": 1.5, "yolo": 1.5}}'


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        (
            [f"experiment.run_clock={FULL_K}", 'experiment.deadlines_s={"bert": 0.2}'],
            "experiment.run_clock and experiment.deadlines_s are exclusive",
        ),
        (
            [f"experiment.run_clock={FULL_K}", "experiment.run_clock.deadline_k.bert=0.9"],
            "deadline_k.bert: Input should be greater than or equal to 1",
        ),
        (
            ['experiment.run_clock={"deadline_k": {"bert": 1.5, "yolo": 1.5}}'],
            "experiment.run_clock.deadline_k: no k for family(ies) ['llama']",
        ),
        (  # refused by the config, not by the JSON writer ("Out of range float values ...")
            [f"experiment.run_clock={FULL_K}", "experiment.run_clock.deadline_k.bert=Infinity"],
            "experiment.open.run_clock.deadline_k.bert: Input should be a finite number",
        ),
    ],
    ids=["with_deadlines_s", "k_below_1", "family_without_k", "k_infinite"],
)
def test_run_clock_refusals(sets, message, tmp_path, capsys):
    rc, err = _plan(capsys, tmp_path / "out", *(a for s in sets for a in ("--set", s)))
    assert rc == 2
    assert message in err
    assert not (tmp_path / "out").exists()


# ----------------------------------------------------------------------------------------------- refusals write nothing
def _refusal_args(kind: str, tmp_path: Path) -> list[str]:
    """Arguments of a plan that resolves but is refused afterwards (R6, R1 or a missing model set)."""
    if kind == "device":
        device = _device_toml(tmp_path / "n15w.toml", N15W, gpu_levels_mhz=N15W_LEVELS)
        return ["--device", str(device), "--set", "experiment.gpu_mhz=612"]
    if kind == "clock":
        return ["--set", "experiment.gpu_mhz=918"]
    return ["--set", "models=absent_set"]


@pytest.mark.parametrize("kind", ["device", "clock"])
def test_refused_replan_leaves_the_folder_unchanged(kind, tmp_path, capsys):
    out = tmp_path / "out"
    rc, err = _plan(capsys, out, "--set", "experiment.gpu_mhz=612")
    assert rc == 0, err
    before = {p.name: sha256_file(p) for p in out.iterdir()}
    assert sorted(before) == ["config.resolved.json", "plan.json"]
    rc, err = _plan(capsys, out, *_refusal_args(kind, tmp_path))
    assert rc == 2
    assert "coverage:" in err
    assert {p.name: sha256_file(p) for p in out.iterdir()} == before


@pytest.mark.parametrize("kind", ["device", "clock", "missing_set"])
def test_refused_plan_into_a_new_folder_writes_nothing(kind, tmp_path, capsys, monkeypatch):
    if kind == "missing_set":
        monkeypatch.setattr(cli, "MODEL_ROOT", tmp_path)
    out = tmp_path / "new"
    rc, err = _plan(capsys, out, *_refusal_args(kind, tmp_path))
    assert rc == 2, err
    assert not (out / "config.resolved.json").exists()
    assert not (out / "plan.json").exists()
