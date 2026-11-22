"""DoD 11 (e2e) and DoD 17 (logging): one dry run of the committed fake plan, then its ingest and summary.

| Test | Side | Checks |
|---|---|---|
| test_e2e_board_run | board (Python 3.10; DoD 14 runs -k board_run) | DONE.json ok and its sha256; manifests and rows valid; log.jsonl run_start .. run_end, level from config, no per-request line; resume skips every condition; another plan on the same OUT and a board without model code are refused |
| test_e2e_ingest_summarize | laptop | analysis.ingest.ingest_run of the run, then core.metrics.run_metrics and summarize |

tests/fixtures/e2e/{plan.json, config.resolved.json} were written once by the laptop CLI (S11, 2026-11-17):

    python -m coexit plan configs/experiments/main.toml --set experiment.name=e2e
        --set 'experiment.cells=[{"mix":"A","arrival":"poisson","cv_a":1.0,"rho":0.6}]'
        --set 'experiment.methods=["edgeserving","coexit"]' --set experiment.reps=1 --set experiment.n_requests=30
        --set experiment.n_warmup=5 --set experiment.condition_prefix=e2e_ --set session.settle_s=0.0
        --set session.idle_window_s=0.2 --set session.warmup_iters=5 --out tests/fixtures/e2e

2 conditions x 30 requests = 60 rows; the dry run spawns the root helper, the telemetry sampler and two fake servers.

test_e2e_board_run_closed runs the closed-loop path (Dispatcher.run_closed, idle and closed manifests) on
tests/fixtures/e2e/closed/, written once by `python -m coexit plan e2e_closed.toml --set session.settle_s=0.0
--set session.idle_window_s=0.2 --set session.warmup_iters=5 --out tests/fixtures/e2e/closed` from this file:

    [experiment]
    kind = "profile"
    name = "e2e_closed"
    exits = { bert = [23], yolo = [5] }
    solo_levels_mhz = [1020]
    corun_levels_mhz = [1020]
    repeats = 1
    heldout_frac = 0.0
    split_seed = 0
    duration_s = 0.5
    n_warmup = 1

(4 conditions: idle_f1020, solo bert:23, solo yolo:5, co-run bert:23 + yolo:5; the c5 fixtures have no closed run.)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from coexit.board.__main__ import main
from coexit.core.config import validate
from coexit.core.records import Manifest, Plan, RequestRow, RunManifest, seal_plan
from coexit.shared.files import read_jsonl, sha256_file
from coexit.shared.rundir import RunDir, read_done

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "e2e"


def _plan() -> Plan:
    return validate(Plan, json.loads((FIXTURE / "plan.json").read_text(encoding="utf-8")), "e2e plan")


def _events(run: Path) -> list[dict[str, Any]]:
    return list(read_jsonl(run / "log.jsonl"))


def _dry(plan: Path, out: Path) -> int:
    return main(["dry-run", "--plan", str(plan), "--out", str(out)])


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("e2e") / "run"
    assert _dry(FIXTURE / "plan.json", out) == 0
    return out


def _check_run(run: Path, plan: Plan) -> None:
    """DONE.json ok, its sha256 and row counts, every manifest valid, every row a RequestRow, run.json."""
    done = read_done(RunDir(run))
    assert done is not None and (done.status, done.stop_reason) == ("ok", None)
    assert done.rows == {c.condition_id: c.n_requests for c in plan.conditions}
    assert {rel: sha256_file(run / rel) for rel in done.sha256} == done.sha256
    for cond in plan.conditions:
        m = validate(
            Manifest, json.loads((run / cond.condition_id / "manifest.json").read_bytes()), "manifest"
        )
        assert m.valid and m.n_requests == cond.n_requests
        ctx = {"mode": "open", "lp": bool(getattr(cond.method_config, "limited_preemption", False))}
        for row in read_jsonl(run / cond.condition_id / "requests.jsonl"):
            RequestRow.model_validate(row, context=ctx)
    meta = validate(RunManifest, json.loads((run / "run.json").read_bytes()), "run.json")
    assert (meta.sudo_mode, meta.exit_code, meta.plan_sha256) == ("dry", 0, plan.sha256)


def _check_log(events: list[dict[str, Any]], served: bool) -> None:
    """Events only, level INFO from config.resolved.json, one run_start first and run_end last."""
    names = [e["event"] for e in events]
    assert names[0] == "run_start" and names[-1] == "run_end" and names.count("run_start") == 1
    assert {"config", "sudo_mode"} <= set(names)
    assert served == ({"server_ready", "condition_start", "condition_end"} <= set(names))
    assert not [e for e in events if "req_id" in e or e["lvl"] in ("DEBUG", "ERROR")]


def _board_without_code(tmp: Path) -> Path:
    """A board_local.json whose paths exist but whose model code dirs are empty."""
    local = {
        "code_dirs": {"bert": str(tmp), "yolo": str(tmp)}, "hf_home": str(tmp),
        "dataset_dirs": {"bert": str(tmp), "yolo": str(tmp)}, "root_helper_path": str(tmp / "root_helper.py"),
        "venv_python": sys.executable,
    }  # fmt: skip
    path = tmp / "board_local.json"
    path.write_text(json.dumps(local), encoding="utf-8", newline="\n")
    return path


def test_e2e_board_run(run_dir: Path, tmp_path: Path) -> None:
    plan = _plan()
    _check_run(run_dir, plan)
    _check_log(_events(run_dir), served=True)
    rows_sha = {
        c.condition_id: sha256_file(run_dir / c.condition_id / "requests.jsonl") for c in plan.conditions
    }

    n_before = len(_events(run_dir))
    assert _dry(FIXTURE / "plan.json", run_dir) == 0  # resume: every condition has a valid manifest
    again = _events(run_dir)[n_before:]
    _check_log(again, served=False)
    assert {e["condition_id"] for e in again if e["event"] == "condition_skip"} == set(rows_sha)
    assert not [e for e in again if e["event"] in ("condition_start", "server_spawn")]
    assert rows_sha == {cid: sha256_file(run_dir / cid / "requests.jsonl") for cid in rows_sha}
    _check_run(run_dir, plan)

    other = tmp_path / "other"
    other.mkdir()
    body = {k: v for k, v in plan.model_dump(mode="json").items() if k != "sha256"}
    sealed = seal_plan({**body, "name": "e2e_other"})
    (other / "plan.json").write_text(
        json.dumps(sealed.model_dump(mode="json")), encoding="utf-8", newline="\n"
    )
    shutil.copyfile(FIXTURE / "config.resolved.json", other / "config.resolved.json")
    done_sha = sha256_file(run_dir / "DONE.json")
    assert _dry(other / "plan.json", run_dir) == 2  # OUT holds another plan: refused, nothing written
    local = ["--local", str(_board_without_code(tmp_path)), "--sudo", "nopasswd"]
    fresh = ["--plan", str(FIXTURE / "plan.json"), "--out", str(tmp_path / "fresh")]
    assert main(["preflight", *fresh, *local]) == 2  # no model code on this "board"
    assert sha256_file(run_dir / "DONE.json") == done_sha and not (tmp_path / "fresh").exists()


def test_e2e_board_run_closed(tmp_path: Path) -> None:
    plan_path = FIXTURE / "closed" / "plan.json"
    plan = validate(Plan, json.loads(plan_path.read_text(encoding="utf-8")), "e2e closed plan")
    out = tmp_path / "run"
    assert _dry(plan_path, out) == 0
    done = read_done(RunDir(out))
    assert done is not None and done.status == "ok"
    _check_log(_events(out), served=True)
    for cond in plan.conditions:
        m = validate(
            Manifest, json.loads((out / cond.condition_id / "manifest.json").read_bytes()), "manifest"
        )
        assert m.valid and m.mode == cond.mode
        if cond.mode != "closed":
            continue
        got = list(read_jsonl(out / cond.condition_id / "requests.jsonl"))
        assert got and len(got) == done.rows[cond.condition_id] == m.n_requests
        for row in got:
            RequestRow.model_validate(row, context={"mode": "closed", "lp": False})
        assert {r["arrival_type_id"] for r in got} == set(cond.corun_types)


def test_e2e_ingest_summarize(run_dir: Path, tmp_path: Path) -> None:
    from coexit.analysis.ingest import ingest_run
    from coexit.analysis.raw_runs import RunRef, conditions, rows
    from coexit.core.metrics import REPS_COLS, run_metrics, summarize
    from coexit.shared.files import fmt_repr

    assert ingest_run(run_dir, tmp_path) == 0
    run_id = json.loads((run_dir / "run.json").read_bytes())["run_id"]
    ref = RunRef(run_id, tmp_path / run_id, False, run_id)
    plan = _plan()
    reps = []
    for m in conditions(ref):
        assert m.workload is not None and m.deadlines_s is not None
        floors = {f: plan.families[f].shallow_exit for f in m.workload.families()}
        key = {
            "method": m.method, "mix": m.workload.name, "arrival": m.workload.arrival, "cv_a": m.workload.cv_a,
            "rho": m.workload.rho, "rate_per_s": m.workload.rate_per_s, "deadline_scale": 1.0, "rep": m.repeat,
            "seed": m.seed, "sim_runtime_s": (m.t_mono_end_ns - m.t_mono_start_ns) / 1e9,
        }  # fmt: skip
        for fam, block in run_metrics(list(rows(ref, m.condition_id)), m.n_warmup, floors).items():
            row = {**key, **block, "family": fam, "deadline_s": m.deadlines_s.get(fam)}
            row["sim_runtime_s"] = key["sim_runtime_s"] if fam == "all" else None
            reps.append({c: fmt_repr(row[c]) for c in REPS_COLS})
    summary = summarize(reps)
    assert sorted((r["method"], r["family"]) for r in summary) == [
        (m, f) for m in ("coexit", "edgeserving") for f in ("all", "bert", "yolo")
    ]
    assert all(r["n_reps"] == 1 and 0.0 <= r["viol_mean"] <= 1.0 for r in summary)
    assert all(r["d_viol_vs_edgeserving_mean"] is not None for r in summary)
