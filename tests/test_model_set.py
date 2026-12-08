"""Stream E (PLAN_v1 A7, A8; D10, D13, D14): ingest scrub, model sets from new profiling runs, summarize-ext.

| Test | Checks |
|---|---|
| test_scrub_home_paths | the HOME_PATH rule replaces board home dirs only |
| test_scrub_home_paths_whole_user_name | a user name with a dot or a capital letter is replaced whole; a scrubbed path and /home/[ stay |
| test_ingest_scrubs_home_path | D14: a fake home path appended to log.jsonl is scrubbed; scrubbed.json; SHA256SUMS = stored bytes |
| test_m1_slowdown_file | name M1, selection None, beta of the least-squares rule, held-out MAPE under M1; validates |
| test_loco_record | a LOCO selection of M4 is recorded as selected M4 (the runtime file stays M1) |
| test_coverage_problems | frozen tables are covered; a slowdown without yolo betas gives one line per level |
| test_table_gaps_dropped_corun_size | every planned train cell of one co-run size of a DNN at a level skipped: one line per DNN |
| test_memory_new_run_needs_ready | profiling._memory of a new run reads run.json; ready None is a ContractError |
| test_model_set_end_to_end | D10: profile plan, dry run, ingest-run --dest, model-set: exit 0, files, beta keys, rerun no-op |
| test_model_set_refusals | other content in the set folder, runs on two devices: exit 1 or problems, nothing written |
| test_model_set_resumed_run_without_servers | run.json servers {} (a resume after the end): one "error:" line, no traceback |
| test_model_set_no_kept_solo | every solo condition skipped: one coverage line, the skipped conditions on stderr |
| test_model_set_single_family | a profile run with one family has no co-run cell: exit 1, nothing written |
| test_model_set_type_without_solo | a planned type whose solo repeats were all skipped: exit 1, nothing written |
| test_model_set_prints_skipped_conditions | a skipped co-run condition is printed to stderr also when the set is written |
| test_summarize_ext | D13: the e2e open fixture: 6 summary rows; runs.csv has gpu_lock_frac and emc_lock_frac |

The dry runs sleep in real time; each is made once per module (about 45 s in total on the laptop).
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
from pathlib import Path

import pytest
import tomllib

from coexit.__main__ import main as plan_main
from coexit.analysis import model_set, profiling
from coexit.analysis.__main__ import main as analysis_main
from coexit.analysis.ingest import SCRUBBED, ingest_run, read_sums, scrub_home_paths, stored_name
from coexit.analysis.model_set import (
    DEVICE_KEYS,
    build_model_set,
    coverage_problems,
    loco_record,
    m1_slowdown_file,
)
from coexit.analysis.raw_runs import RunRef
from coexit.board.__main__ import main as board_main
from coexit.core.config import validate
from coexit.core.records import SlowdownFile, TypeTable
from coexit.core.request_types import ContractError
from coexit.shared.files import read_csv, sha256_content, sha256_file

ROOT = Path(__file__).resolve().parents[1]
E2E_OPEN_PLAN = ROOT / "tests" / "fixtures" / "e2e" / "plan.json"
FAKE_HOME = "/ho" + "me/alice"
HOME_RE = re.compile(r"/home/[a-z_][a-z0-9_-]*")
SETS = [
    "session.clocks_hz=20.0",
    "session.settle_s=0.0",
    "session.idle_window_s=0.2",
    "session.warmup_iters=5",
]
PROFILE = """[experiment]
kind = "profile"
name = "{name}"
exits = {exits}
solo_levels_mhz = [1020]
corun_levels_mhz = [1020]
repeats = 1
heldout_frac = 0.0
split_seed = 0
duration_s = 2.0
n_warmup = 1
"""


def _frozen() -> tuple[TypeTable, SlowdownFile]:
    with gzip.open(ROOT / "data" / "frozen" / "types.json.gz", "rt", encoding="utf-8") as fh:
        types = TypeTable.from_legacy(json.load(fh))
    slowdown = json.loads((ROOT / "data" / "frozen" / "slowdown.json").read_text(encoding="utf-8"))
    return types, SlowdownFile.from_legacy(slowdown)


def _dry_run(plan: Path, out: Path) -> Path:
    assert board_main(["dry-run", "--plan", str(plan), "--out", str(out)]) == 0
    return out


def _profile_run(base: Path, name: str, exits: str) -> Path:
    """Plan a short closed-loop profile with the laptop CLI and dry-run it; return the run folder."""
    toml = base / f"{name}.toml"
    toml.write_text(PROFILE.format(name=name, exits=exits), encoding="utf-8")
    sets = [a for s in SETS for a in ("--set", s)]
    assert plan_main(["plan", str(toml), *sets, "--out", str(base / f"{name}_plan")]) == 0
    return _dry_run(base / f"{name}_plan" / "plan.json", base / f"{name}_run")


def _run_id(run: Path) -> str:
    return json.loads((run / "run.json").read_text(encoding="utf-8"))["run_id"]


@pytest.fixture(scope="module")
def profile_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """bert:23 and yolo:5, solo and co-run at 1020 MHz (idle, 2 solo, 1 co-run cell)."""
    return _profile_run(tmp_path_factory.mktemp("profile"), "e2e_model_set", "{ bert = [23], yolo = [5] }")


@pytest.fixture(scope="module")
def raw_ext(profile_run: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    dest = tmp_path_factory.mktemp("raw_ext")
    assert analysis_main(["ingest-run", str(profile_run), "--dest", str(dest)]) == 0
    return dest


# ------------------------------------------------------------------------------------------- ingest scrub
def test_scrub_home_paths():
    data = f"a {FAKE_HOME}/runs/x b /ho".encode() + b"me/bob_2 c /homework/x d /home/<user>/y"
    out, n = scrub_home_paths(data)
    assert n == 2
    assert out == b"a /home/<user>/runs/x b /home/<user> c /homework/x d /home/<user>/y"
    assert scrub_home_paths(b"no path") == (b"no path", 0)


def test_scrub_home_paths_whole_user_name():
    home = "/ho" + "me/"
    data = f'a {home}early.exp/x b {home}Alice c "{home}bob" d {home}<user>/y e /homework/x f {home}[a-z]'.encode()
    out, n = scrub_home_paths(data)
    assert n == 3
    assert (
        out
        == b'a /home/<user>/x b /home/<user> c "/home/<user>" d /home/<user>/y e /homework/x f /home/[a-z]'
    )
    assert scrub_home_paths(out) == (out, 0)  # a re-import gives the same bytes


def test_ingest_scrubs_home_path(profile_run: Path, raw_ext: Path, tmp_path: Path):
    plain = raw_ext / _run_id(profile_run)
    assert not (plain / SCRUBBED).exists()

    src = tmp_path / "src"
    shutil.copytree(profile_run, src)
    line = json.dumps({"event": "note", "out": f"{FAKE_HOME}/runs/{_run_id(src)}"}) + "\n"
    with (src / "log.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
    done = json.loads((src / "DONE.json").read_text(encoding="utf-8"))
    original = sha256_file(src / "log.jsonl")
    done["sha256"]["log.jsonl"] = original
    (src / "DONE.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8", newline="\n")

    dest = tmp_path / "raw_ext"
    assert ingest_run(src, dest) == 0
    out = dest / _run_id(src)
    stored = [p for p in out.rglob("*") if p.is_file() and not p.name.endswith(".gz")]
    assert [p for p in stored if HOME_RE.search(p.read_text(encoding="utf-8"))] == []
    assert "/home/<user>/runs/" in (out / "log.jsonl").read_text(encoding="utf-8")
    assert json.loads((out / SCRUBBED).read_text(encoding="utf-8")) == {
        "log.jsonl": {"original_sha256": original, "replacements": 1}
    }
    sums = read_sums(out)
    assert SCRUBBED not in sums and "log.jsonl" in sums
    assert {rel: sha256_content(out / stored_name(rel)) for rel in sums} == sums
    assert sums["log.jsonl"] != original
    assert ingest_run(src, dest) == 0  # a second import finds the same bytes


# ------------------------------------------------------------------------------------------- slowdown
def test_m1_slowdown_file():
    types, _ = _frozen()
    pair = "bert:23|yolo:5"
    rows = [
        {"cell_id": "c1", "split": "train", "type_id": "bert:23", "family": "bert", "A": pair, "f_mhz": 1020,
         "s_p50": 1.2},
        {"cell_id": "c1", "split": "train", "type_id": "yolo:5", "family": "yolo", "A": pair, "f_mhz": 1020,
         "s_p50": 1.5},
        {"cell_id": "c2", "split": "heldout", "type_id": "bert:5", "family": "bert", "A": "bert:5|yolo:5",
         "f_mhz": 1020, "s_p50": 1.1},
    ]  # fmt: skip
    sd = m1_slowdown_file(rows, types)
    assert (sd.name, sd.selection) == ("M1", None)
    assert sd.params["beta"] == pytest.approx({"bert|1020": 0.2, "yolo|1020": 0.5})
    assert set(sd.heldout_mape) == {"M1"}
    assert sorted(sd.residuals) == ["bert|2", "yolo|2"]
    assert validate(SlowdownFile, sd.model_dump(mode="json"), "round trip") == sd


def test_loco_record():
    sel = {"method": "loco", "loco_mdape": {"M0": 9.0, "M1": 20.0, "M4": 3.0}, "selected": "M4"}
    m4 = {
        "name": "M4", "params": {}, "residuals": {}, "heldout_mape": {"M4": 2.5}, "fit_rows_sha256": "0" * 64,
        "selection": sel,
    }  # fmt: skip
    rec = loco_record(validate(SlowdownFile, m4, "m4"))
    assert rec == {**sel, "heldout_mape": {"M4": 2.5}}
    with pytest.raises(ContractError):
        loco_record(validate(SlowdownFile, {**m4, "name": "M1", "selection": None}, "m1"))


def test_coverage_problems():
    types, slowdown = _frozen()
    assert coverage_problems(types, slowdown) == []
    beta = {k: v for k, v in slowdown.params["beta"].items() if not k.startswith("yolo|")}
    no_yolo = slowdown.model_copy(update={"params": {"beta": beta}})
    assert coverage_problems(types, no_yolo) == [
        f"coverage: no beta for yolo at {f} MHz" for f in types.corun_levels_mhz
    ]


def test_table_gaps_dropped_corun_size(tmp_path: Path):
    cells = {"c001": ["bert:23", "yolo:5"], "c002": ["bert:23", "llama:3"], "c003": ["llama:3", "yolo:5"]}
    cells["c004"] = ["bert:23", "llama:3", "yolo:5"]
    conditions = [
        {"condition_id": f"{cid}_f612_r0", "gpu_mhz": 612, "cell": cell, "split": "train"}
        for cid, cell in cells.items()
    ]
    conditions.append(
        {"condition_id": "solo_bert-23_f612_r0", "gpu_mhz": 612, "cell": ["bert:23"], "split": "solo"}
    )
    plan = {"exits": {"bert": [23], "llama": [3], "yolo": [5]}, "conditions": conditions}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    tables = {
        "solo": [{"type_id": t, "f_mhz": 612} for t in ("bert:23", "llama:3", "yolo:5")],
        "corun": [
            {"cell_id": cid, "split": "train", "f_mhz": 612, "type_id": t, "family": t.split(":")[0],
             "A": "|".join(cells[cid])}
            for cid in ("c001", "c002", "c003") for t in cells[cid]
        ],
    }  # fmt: skip
    planned = model_set._planned_coverage([RunRef("r", tmp_path, False, "r")])
    assert model_set._table_gaps(tables, ["r"], planned) == [
        f"coverage: {fam} at 612 MHz has no kept train cell of 3 DNNs (the plan holds 1, none was kept)"
        for fam in ("bert", "llama", "yolo")
    ]
    tables["corun"] += [{**r, "cell_id": "c004", "A": "|".join(cells["c004"])} for r in tables["corun"][:1]]
    assert model_set._table_gaps(tables, ["r"], planned) == [
        f"coverage: {fam} at 612 MHz has no kept train cell of 3 DNNs (the plan holds 1, none was kept)"
        for fam in ("llama", "yolo")
    ]


def test_memory_new_run_needs_ready(profile_run: Path, raw_ext: Path, tmp_path: Path):
    rid = _run_id(profile_run)
    mem: dict = {}
    profiling._memory(RunRef(rid, raw_ext / rid, False, rid), mem)
    assert sorted(mem) == [("bert", 23), ("yolo", 5)]
    run = tmp_path / rid
    run.mkdir()
    shutil.copy2(raw_ext / rid / "plan.json", run / "plan.json")  # _memory checks the families of the plan
    meta = json.loads((raw_ext / rid / "run.json").read_text(encoding="utf-8"))
    meta["servers"]["yolo"]["ready"] = None
    (run / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ContractError, match="yolo has no ready message"):
        profiling._memory(RunRef(rid, run, False, rid), {})


# ------------------------------------------------------------------------------------------- model set
def _model_set(set_id: str, rids: list[str], raw: Path, out: Path, work: Path) -> int:
    args = [
        "model-set",
        set_id,
        "--runs",
        *rids,
        "--raw-dir",
        str(raw),
        "--out",
        str(out),
        "--work",
        str(work),
    ]
    return analysis_main(args)


def test_model_set_end_to_end(profile_run: Path, raw_ext: Path, tmp_path: Path):
    rid = _run_id(profile_run)
    out, work = tmp_path / "models" / "e2e", tmp_path / "work"
    assert _model_set("e2e", [rid], raw_ext, out, work) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "SOURCES.toml",
        "device.json",
        "slowdown.json",
        "types.json.gz",
    ]

    sd = validate(SlowdownFile, json.loads((out / "slowdown.json").read_text(encoding="utf-8")), "slowdown")
    assert (sd.name, sd.selection, sd.heldout_mape) == ("M1", None, {})
    assert set(sd.params["beta"]) == {"bert|1020", "yolo|1020"}
    raw_types = (out / "types.json.gz").read_bytes()
    assert raw_types[4:8] == b"\0\0\0\0"  # gzip mtime 0
    types = validate(TypeTable, json.loads(gzip.decompress(raw_types)), "types")
    assert [t.type_id for t in types.types] == ["bert:23", "yolo:5"] and types.corun_levels_mhz == (1020,)

    device = json.loads((out / "device.json").read_text(encoding="utf-8"))
    cfg = json.loads((profile_run / "config.resolved.json").read_text(encoding="utf-8"))
    assert tuple(device) == DEVICE_KEYS and device == {k: cfg["device"][k] for k in DEVICE_KEYS}

    sources = tomllib.loads((out / "SOURCES.toml").read_text(encoding="utf-8"))
    assert (sources["model_set"], sources["runs"], sources["runtime_slowdown"], sources["loco"]) == (
        "e2e",
        [rid],
        "M1",
        "not run",
    )
    sha = sources["sha256"]
    assert sha["types.json.gz"] == sha256_content(out / "types.json.gz")
    assert sha["slowdown.json"] == sha256_file(out / "slowdown.json")
    assert sha["device.json"] == sha256_file(out / "device.json")
    csvs = {f"profiling/{k}.csv": sha256_file(work / f"{k}.csv") for k in profiling.COLUMNS}
    assert {k: v for k, v in sha.items() if k.startswith("profiling/")} == csvs

    before = {p.name: sha256_file(p) for p in out.iterdir()}
    assert _model_set("e2e", [rid], raw_ext, out, work) == 0  # rerun: same content, nothing changes
    assert {p.name: sha256_file(p) for p in out.iterdir()} == before


def test_model_set_refusals(profile_run: Path, raw_ext: Path, tmp_path: Path, capsys: pytest.CaptureFixture):
    rid = _run_id(profile_run)
    out = tmp_path / "busy"
    out.mkdir()
    (out / "notes.txt").write_text("x", encoding="utf-8")
    assert _model_set("busy", [rid], raw_ext, out, tmp_path / "w1") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error: ") and "other content" in err[0]
    assert [p.name for p in out.iterdir()] == ["notes.txt"]

    raw2 = tmp_path / "raw2"
    shutil.copytree(raw_ext / rid, raw2 / rid)
    shutil.copytree(raw_ext / rid, raw2 / f"{rid}_b")
    cfg_path = raw2 / f"{rid}_b" / "config.resolved.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["device"]["power_mode_name"] = "15W"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    problems, _ = build_model_set("two", [rid, f"{rid}_b"], raw2, tmp_path / "two", tmp_path / "w2", False)
    assert len(problems) == 1 and problems[0].startswith("device: the runs disagree")
    assert not (tmp_path / "two").exists()


def _copy_run(raw: Path, rid: str, dest: Path) -> Path:
    shutil.copytree(raw / rid, dest / rid)
    return dest / rid


def _skip_conditions(run: Path, cells: list[list[str]]) -> list[str]:
    """Mark every condition of the run whose cell is one of cells invalid; return their condition ids."""
    out = []
    for path in sorted(run.glob("*/manifest.json")):
        man = json.loads(path.read_text(encoding="utf-8"))
        if man.get("cell") in cells:
            man.update(valid=False, invalid_reason="test")
            path.write_text(json.dumps(man), encoding="utf-8")
            out.append(man["condition_id"])
    return out


def test_model_set_resumed_run_without_servers(
    profile_run: Path, raw_ext: Path, tmp_path: Path, capsys: pytest.CaptureFixture
):
    rid = _run_id(profile_run)
    run = _copy_run(raw_ext, rid, tmp_path / "raw")
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    (run / "run.json").write_text(json.dumps({**meta, "servers": {}}), encoding="utf-8")
    out = tmp_path / "models" / "resumed"
    assert _model_set("resumed", [rid], tmp_path / "raw", out, tmp_path / "work") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error: ") and rid in err[0]
    assert "bert, yolo" in err[0] and "resumed after it had finished" in err[0]
    assert not out.exists()


def test_model_set_no_kept_solo(
    profile_run: Path, raw_ext: Path, tmp_path: Path, capsys: pytest.CaptureFixture
):
    rid = _run_id(profile_run)
    run = _copy_run(raw_ext, rid, tmp_path / "raw")
    skipped = _skip_conditions(run, [["bert:23"], ["yolo:5"]])
    out = tmp_path / "models" / "no_solo"
    assert _model_set("no_solo", [rid], tmp_path / "raw", out, tmp_path / "work") == 1
    err = capsys.readouterr().err.strip().splitlines()
    corun = next(p.parent.name for p in run.glob("c*/manifest.json"))
    assert err == [
        *(f"skipped: {rid} {cid} manifest invalid: test" for cid in skipped),
        f"skipped: {rid} {corun} no_solo_baseline:bert:23@1020",
        "skipped conditions: 3",
        f"error: coverage: no kept solo condition in the runs {[rid]!r}",
    ]
    assert not out.exists()


@pytest.fixture(scope="module")
def single_raw(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    run = _profile_run(tmp_path_factory.mktemp("single"), "e2e_single", "{ bert = [23] }")
    dest = tmp_path_factory.mktemp("single_raw")
    assert ingest_run(run, dest) == 0
    return dest, _run_id(run)


def test_model_set_single_family(single_raw: tuple[Path, str], tmp_path: Path, capsys: pytest.CaptureFixture):
    raw, rid = single_raw
    out = tmp_path / "models" / "single"
    assert _model_set("single", [rid], raw, out, tmp_path / "work") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert err == [f"error: coverage: no kept co-run condition in the runs {[rid]!r}; no beta can be fitted"]
    assert not out.exists()


@pytest.fixture(scope="module")
def three_type_raw(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """bert:5, bert:23 and yolo:5 at 1020 MHz: two co-run cells, bert:5|yolo:5 and bert:23|yolo:5."""
    run = _profile_run(tmp_path_factory.mktemp("three"), "e2e_three", "{ bert = [5, 23], yolo = [5] }")
    dest = tmp_path_factory.mktemp("three_raw")
    assert ingest_run(run, dest) == 0
    return dest, _run_id(run)


def test_model_set_type_without_solo(
    three_type_raw: tuple[Path, str], tmp_path: Path, capsys: pytest.CaptureFixture
):
    raw, rid = three_type_raw
    run = _copy_run(raw, rid, tmp_path / "raw")
    assert _skip_conditions(run, [["bert:5"]]) == ["solo_bert-5_f1020_r0"]
    out = tmp_path / "models" / "no_bert5"
    assert _model_set("no_bert5", [rid], tmp_path / "raw", out, tmp_path / "work") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert f"skipped: {rid} solo_bert-5_f1020_r0 manifest invalid: test" in err
    assert any(e.startswith(f"skipped: {rid} c") and e.endswith("no_solo_baseline:bert:5@1020") for e in err)
    assert [e for e in err if e.startswith("error: ")] == [
        "error: coverage: type bert:5 has no solo time at 1020 MHz"
    ]
    assert not out.exists()


def test_model_set_prints_skipped_conditions(
    three_type_raw: tuple[Path, str], tmp_path: Path, capsys: pytest.CaptureFixture
):
    raw, rid = three_type_raw
    run = _copy_run(raw, rid, tmp_path / "raw")
    [cid] = _skip_conditions(run, [["bert:5", "yolo:5"]])
    out = tmp_path / "models" / "one_skip"
    assert _model_set("one_skip", [rid], tmp_path / "raw", out, tmp_path / "work") == 0
    captured = capsys.readouterr()
    assert captured.err.strip().splitlines() == [
        f"skipped: {rid} {cid} manifest invalid: test",
        "skipped conditions: 1",
    ]
    assert captured.out.startswith("wrote ") and (out / "types.json.gz").is_file()


# ------------------------------------------------------------------------------------------- summarize-ext
def test_summarize_ext(tmp_path: Path):
    run = _dry_run(E2E_OPEN_PLAN, tmp_path / "run")
    raw = tmp_path / "raw_ext"
    assert ingest_run(run, raw) == 0
    rid, out = _run_id(run), tmp_path / "ext" / "e2e"
    args = ["summarize-ext", "e2e", "--runs", rid, "--raw-dir", str(raw), "--out", str(out)]
    assert analysis_main(args) == 0
    summary = read_csv(out / "summary.csv")
    assert len(summary) == 6
    assert sorted((r["method"], r["family"]) for r in summary) == [
        (m, f) for m in ("coexit", "edgeserving") for f in ("all", "bert", "yolo")
    ]
    runs = read_csv(out / "runs.csv")
    assert len(runs) == 2 and {"gpu_lock_frac", "emc_lock_frac"} <= set(runs[0])
    assert all(float(r["gpu_lock_frac"]) == 1.0 for r in runs)
    assert len(read_csv(out / "reps.csv")) == 6 and read_csv(out / "lp.csv") == []  # lp.csv: header only
