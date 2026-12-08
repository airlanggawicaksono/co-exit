"""The dry run with families missing from the types table and with a named model set (PLAN_v1 A6, stream B).

| Test | Plan | Checks |
|---|---|---|
| test_vision_dry_run_with_synthetic_specs | profile_vision.toml with the --set values of DoD row D6 | DONE ok, every non-idle condition has rows, 6 fake_spec_synthetic warnings (3 families x 2 exits) |
| test_model_set_supplies_the_fake_timings | main.toml, one cell, --set models=<id> (DoD row D7 shortening) | plan rc 0; DONE ok; fake_bert.json exit 23 = twice the frozen p50 rule; other types = the frozen rule |
| test_changed_model_set_file_refuses_the_run | the same plan; one byte of the types content changed afterwards | exit 2, stderr "sha256(... != plan.inputs" |
| test_resume_with_nothing_left_keeps_the_server_record | tests/fixtures/e2e/closed, run then resumed | every run.json write of the resume keeps the servers and idle windows of the first attempt |
| test_dead_server_stops_the_session | the same plan; the yolo server killed before solo yolo | DONE failed "server: ..." naming yolo; that condition invalid; the co-run condition never starts; the resume runs only those two |

The model set is the frozen tables converted to the native schemas (TypeTable.from_legacy, SlowdownFile.from_legacy)
with every solo time of bert:23 doubled, and device.json = the [device] of configs/device/orin_nano_maxn.toml.
coexit.__main__.MODEL_ROOT and coexit.board.session.MODEL_ROOT point at a tmp folder. Every path is under tmp.
Dry runs sleep in real time: the vision run takes about 50 s, the model-set run about 15 s.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import tomllib

import coexit.__main__ as cli
from coexit.board import session
from coexit.board.__main__ import main as board_main
from coexit.core.records import SlowdownFile, TypeTable
from coexit.core.request_types import type_id
from coexit.shared.files import read_jsonl
from coexit.shared.model_files import DEVICE_KEYS, DEVICE_NAME, SLOWDOWN_NAME, TYPES_NAME, model_files

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs" / "experiments"
DEVICE_FILE = ROOT / "configs" / "device" / "orin_nano_maxn.toml"
CLOSED_PLAN = ROOT / "tests" / "fixtures" / "e2e" / "closed" / "plan.json"  # idle, solo x2, co-run
SET_ID = "dry_bert_x2"
DOUBLED = "bert:23"
SHORT_SESSION = ("session.idle_window_s=0.2", "session.settle_s=0.0", "session.warmup_iters=5")
D6_SETS = ("experiment.duration_s=0.5", "experiment.repeats=1", *SHORT_SESSION)
D7_SETS = (
    "experiment.reps=1",
    "experiment.n_requests=30",
    "experiment.n_warmup=5",
    'experiment.cells=[{"mix":"A","arrival":"poisson","cv_a":1.0,"rho":0.9}]',
    "session.settle_s=0.0",
    "session.idle_window_s=0.2",
    "session.warmup_iters=5",
)
PORT_FLAKE = re.compile(r"PermissionError.*server_\w+\.port")  # known Windows flake: one retry, nothing else


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _plan(exp: str, sets: tuple[str, ...], out: Path) -> int:
    args = [f for s in sets for f in ("--set", s)]
    return cli.main(["plan", str(EXPERIMENTS / f"{exp}.toml"), *args, "--out", str(out)])


def _dry(plan: Path, out: Path) -> int:
    return board_main(["dry-run", "--plan", str(plan), "--out", str(out)])


def _dry_run(plan: Path, out: Path) -> tuple[int, Path]:
    """Dry-run plan into out; rerun once into a fresh folder on the port-file PermissionError flake only."""
    rc = _dry(plan, out)
    done = out / "DONE.json"
    if rc != 0 and done.is_file() and PORT_FLAKE.search(str(_json(done).get("stop_reason"))):
        out = out.with_name(out.name + "_retry")
        rc = _dry(plan, out)
    return rc, out


def _events(run: Path, name: str) -> list[dict[str, Any]]:
    return [e for e in read_jsonl(run / "log.jsonl") if e["event"] == name]


def _fake_rule(spec: dict[str, Any], f_max: int) -> tuple[list[float], float]:
    """The dry-run timing rule of session._fake_specs: solo p50 at f_max, head_frac in the head, the rest evenly."""
    ms = spec["tau_s"][str(f_max)]["p50"] * 1e3
    seg = ms * (1 - spec["head_frac"]) / len(spec["ckpts"])
    return [seg] * len(spec["ckpts"]), ms * spec["head_frac"]


def _frozen_native() -> tuple[dict[str, Any], dict[str, Any]]:
    """The frozen types and slowdown tables, converted to the native schemas (JSON dumps)."""
    frozen = model_files(ROOT, None)
    with gzip.open(frozen.types_path, "rt", encoding="utf-8") as fh:
        types = TypeTable.from_legacy(json.load(fh)).model_dump(mode="json")
    slowdown = SlowdownFile.from_legacy(_json(frozen.slowdown_path)).model_dump(mode="json")
    return types, slowdown


def _write_model_set(root: Path) -> Path:
    """Write data/models/SET_ID/ under root: the frozen tables with every solo time of bert:23 doubled."""
    types, slowdown = _frozen_native()
    spec = next(t for t in types["types"] if t["type_id"] == DOUBLED)
    for tau in spec["tau_s"].values():
        tau.update({k: 2 * tau[k] for k in ("p50", "mean", "p95")}, samples=[2 * s for s in tau["samples"]])
    with DEVICE_FILE.open("rb") as fh:
        device = tomllib.load(fh)["device"]
    folder = root / "data" / "models" / SET_ID
    folder.mkdir(parents=True)
    with gzip.GzipFile(folder / TYPES_NAME, "wb", mtime=0) as fh:
        fh.write(json.dumps(types).encode("utf-8"))
    (folder / SLOWDOWN_NAME).write_text(json.dumps(slowdown), encoding="utf-8")
    (folder / DEVICE_NAME).write_text(json.dumps({k: device[k] for k in DEVICE_KEYS}), encoding="utf-8")
    return folder


# ----------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def vision_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """(plan dir, run dir) of the shortened profile_vision dry run (DoD row D6)."""
    tmp = tmp_path_factory.mktemp("vision")
    assert _plan("profile_vision", D6_SETS, tmp / "plan") == 0
    rc, run = _dry_run(tmp / "plan" / "plan.json", tmp / "run")
    assert rc == 0, _json(run / "DONE.json")["stop_reason"]
    return tmp / "plan", run


@pytest.fixture(scope="module")
def model_set_plan(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Path, int]]:
    """(model root, plan dir, plan rc) of a one-cell main plan that names the tmp model set."""
    tmp = tmp_path_factory.mktemp("models")
    root = tmp / "root"
    _write_model_set(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cli, "MODEL_ROOT", root)
        mp.setattr(session, "MODEL_ROOT", root)
        rc = _plan("main", (f"models={SET_ID}", *D7_SETS), tmp / "plan")
        yield root, tmp / "plan", rc


# ----------------------------------------------------------------------------------------------- tests
def test_vision_dry_run_with_synthetic_specs(vision_run: tuple[Path, Path]) -> None:
    """Types missing from the frozen table get FAKE_SEGMENT_MS segments and one warning each; the run is ok."""
    plan_dir, run = vision_run
    plan, done = _json(plan_dir / "plan.json"), _json(run / "DONE.json")
    assert (done["status"], done["stop_reason"]) == ("ok", None)
    busy = [c["condition_id"] for c in plan["conditions"] if c["mode"] != "idle"]
    assert busy and [c for c in busy if done["rows"].get(c, 0) <= 0] == []
    warned = _events(run, "fake_spec_synthetic")
    assert len(warned) == 6
    want = {(fam, e) for fam, exits in plan["exits"].items() for e in exits}
    assert {(w["family"], w["exit"]) for w in warned} == want
    assert {w["seg_ms"] for w in warned} == {session.FAKE_SEGMENT_MS}
    for fam, exits in plan["exits"].items():
        spec = _json(run / "servers" / f"fake_{fam}.json")
        for e in exits:
            assert set(spec["types"][str(e)]["seg_ms"]) == {session.FAKE_SEGMENT_MS}
            assert spec["types"][str(e)]["head_ms"] == 0.0


def test_model_set_supplies_the_fake_timings(model_set_plan: tuple[Path, Path, int], tmp_path: Path) -> None:
    """A plan naming a model set plans, dry-runs ok, and its fake specs follow the model set's table."""
    _root, plan_dir, rc = model_set_plan
    assert rc == 0
    cfg = _json(plan_dir / "config.resolved.json")
    assert cfg["models"] == SET_ID
    run_rc, run = _dry_run(plan_dir / "plan.json", tmp_path / "run")
    done = _json(run / "DONE.json")
    assert (run_rc, done["status"], done["stop_reason"]) == (0, "ok", None)
    assert _events(run, "fake_spec_synthetic") == []
    frozen, _ = _frozen_native()
    by_id = {t["type_id"]: t for t in frozen["types"]}
    f_max = frozen["f_max_mhz"]
    exits = _json(plan_dir / "plan.json")["exits"]
    for fam, fam_exits in exits.items():
        spec = _json(run / "servers" / f"fake_{fam}.json")["types"]
        for e in fam_exits:
            seg, head = _fake_rule(by_id[type_id(fam, e)], f_max)
            if type_id(fam, e) == DOUBLED:
                seg, head = [2 * s for s in seg], 2 * head
            assert spec[str(e)]["seg_ms"] == pytest.approx(seg, rel=1e-12)
            assert spec[str(e)]["head_ms"] == pytest.approx(head, rel=1e-12)
    assert DOUBLED in {type_id(f, e) for f, fe in exits.items() for e in fe}


def test_changed_model_set_file_refuses_the_run(
    model_set_plan: tuple[Path, Path, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One byte of the types content changed after planning: the dry run exits 2 before writing anything."""
    root, plan_dir, rc = model_set_plan
    assert rc == 0
    copy = tmp_path / "root"
    shutil.copytree(root, copy)
    monkeypatch.setattr(session, "MODEL_ROOT", copy)
    path = copy / "data" / "models" / SET_ID / TYPES_NAME
    content = gzip.decompress(path.read_bytes())
    i = content.index(b", ")
    changed = content[: i + 1] + b"\n" + content[i + 2 :]  # one byte: a space becomes a newline (still JSON)
    assert len(changed) == len(content) and changed != content
    path.write_bytes(gzip.compress(changed, mtime=0))
    capsys.readouterr()
    out = tmp_path / "run"
    assert _dry(plan_dir / "plan.json", out) == 2
    err = capsys.readouterr().err
    assert "sha256(" in err and "!= plan.inputs" in err
    assert not out.exists()


def test_resume_with_nothing_left_keeps_the_server_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume that starts no server keeps the servers and idle windows of run.json, at its start and its end."""
    monkeypatch.setattr(session, "MODEL_ROOT", ROOT)  # data/frozen; model_set_plan moved it
    rc, run = _dry_run(CLOSED_PLAN, tmp_path / "run")
    assert rc == 0
    first = _json(run / "run.json")
    assert set(first["servers"]) == set(_json(CLOSED_PLAN)["exits"]) and first["idle"]["pre"] is not None
    written = []
    write = session.Session.write_run_json

    def write_and_keep(self: session.Session, exit_code: int | None) -> None:
        write(self, exit_code)
        written.append(_json(run / "run.json"))

    monkeypatch.setattr(session.Session, "write_run_json", write_and_keep)
    assert _dry(CLOSED_PLAN, run) == 0  # resume: every condition has a valid manifest, no server starts
    assert [w["exit_code"] for w in written] == [None, 0]
    for w in written:
        assert (w["servers"], w["idle"]) == (first["servers"], first["idle"])


def test_dead_server_stops_the_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The yolo server dies before its solo condition: that condition is invalid and no later condition runs."""
    monkeypatch.setattr(session, "MODEL_ROOT", ROOT)  # data/frozen; model_set_plan moved it
    execute = session.Session._execute

    def kill_yolo_first(self: session.Session, disp: Any, cond: Any) -> Any:
        if cond.condition_id == "solo_yolo-5_f1020_r0":
            self.procs["yolo"].kill()
            self.procs["yolo"].wait()
        return execute(self, disp, cond)

    monkeypatch.setattr(session.Session, "_execute", kill_yolo_first)
    rc, run = _dry_run(CLOSED_PLAN, tmp_path / "run")
    done = _json(run / "DONE.json")
    assert (rc, done["status"]) == (1, "failed")
    assert done["stop_reason"].startswith("server: ") and "yolo" in done["stop_reason"]
    died = _json(run / "solo_yolo-5_f1020_r0" / "manifest.json")
    assert not died["valid"] and "yolo" in died["invalid_reason"]
    assert _json(run / "solo_bert-23_f1020_r0" / "manifest.json")["valid"]
    started = [e["condition_id"] for e in _events(run, "condition_start")]
    assert started == ["idle_f1020", "solo_bert-23_f1020_r0", "solo_yolo-5_f1020_r0"]

    monkeypatch.setattr(session.Session, "_execute", execute)
    n_before = len(_events(run, "condition_start"))
    assert _dry(CLOSED_PLAN, run) == 0  # the resume starts fresh servers and runs only what is left
    again = [e["condition_id"] for e in _events(run, "condition_start")][n_before:]
    assert again == ["solo_yolo-5_f1020_r0", "c001_f1020_r0"]
    assert set(_json(run / "run.json")["servers"]) == {"bert", "yolo"}
