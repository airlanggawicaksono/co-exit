"""Board session: the preflight and the run of one plan, writing the run directory (PLAN_v1 sec. 2.8, 5.3-5.5).

    preflight(plan, out, local, mode) -> 0 | 2      checks only; mode nopasswd or stdin
    run(plan, out, local, mode)       -> 0 | 1 | 2  mode nopasswd, stdin, or dry (fake adapters, fake board tree)

```
1 checks  plan.json + config.resolved.json (next to it) validate and agree; sha256 of the model files
          types.json.gz and slowdown.json == plan.inputs; board paths and model code (not dry); OUT rule
          (shared.rundir.check_out_dir) -> a failure prints one line and exits 2; nothing is written
2 OUT     plan.json, config.resolved.json (new run), log.jsonl (events, appended), run.json (start)
3 board   root helper hello first (stdin: one secret line from stdin, written once to sudo, then dropped);
          power mode, snapshot, jetson_clocks --store
4 serve   conditions with a valid manifest are skipped (condition_skip). If any is left: telemetry, idle window
          "pre", servers one at a time (spawn, port file, connect, ready), each condition (pin, settle, run,
          manifest.json), idle window "post"
5 end     always: stop servers and telemetry, jetson_clocks --restore, snapshot, close the helper; run.json (end),
          run_end, DONE.json last (rows per condition, sha256 of every file)
```

DONE.json status: ok (every condition has a valid manifest), failed (stop_reason "sudo", "board: ...",
"server: ...", "<n> invalid condition(s) ..." or the error), killed (SIGTERM, e.g. the launch.sh watchdog).
Exit code 0 ok, 1 failed or killed, 2 refused before the run. A condition that fails gets valid false and the
next one still runs; a resume runs it again. A server that dies ends the run ("server: ...") after the manifest
of its condition, so the resume starts fresh servers. A resume that starts no server keeps the servers and idle
windows of the earlier run.json.

Model files (coexit.shared.model_files under MODEL_ROOT, the paths the laptop CLI hashed): data/frozen when
config.resolved.json has no ``models`` key, else data/models/<models>/ (a missing file refuses the run).

The dry run writes fake specs (servers/fake_<family>.json: the solo p50 at f_max of the type table, spread evenly
over the checkpoints; with a model set its table supplies the times) and a fake board tree (dryroot/). A type
missing from the table (e.g. a vision family before its model set exists) gets FAKE_SEGMENT_MS per segment, no
head, and one fake_spec_synthetic warning in log.jsonl; a board run never takes this fallback.
Ported from the legacy exp2/serve/run_session.py of build 7cd1616 (:54-400) with the input sha256 of Plan.inputs
in place of the freeze, the resume of plan_run3.py:102-109 and the run directory of PLAN_v1 sec. 2.8.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from coexit.board import families, protocol
from coexit.board.clocks import RUN_TIMEOUT_S, BoardClocks
from coexit.board.dispatcher import Dispatcher
from coexit.board.fake_board_tree import make_dry_root
from coexit.board.families.base import LoadConfig
from coexit.board.families.fake import FakeSpec, uniform_types
from coexit.board.root_helper_client import (
    SudoError,
    SudoMode,
    env_without_secret,
    open_root_helper,
    read_secret,
)
from coexit.core.arrivals import queued_requests, schedule
from coexit.core.config import BoardLocal, Experiment, config_sha256, validate
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.policies import make_policy
from coexit.core.records import (
    ClosedCondition,
    CodeInput,
    DoneFile,
    IdleCondition,
    IdleInfo,
    IdleWindow,
    Manifest,
    OpenCondition,
    Plan,
    RunManifest,
    ServerInfo,
    TypeTable,
)
from coexit.core.request_types import ClockError, ContractError, InputError, type_id
from coexit.core.scheduler_types import TypeInfo
from coexit.shared.files import sha256_content, sha256_file, write_json_atomic
from coexit.shared.logs import start_run_logging, stop_run_logging
from coexit.shared.model_files import load_slowdown, load_types, model_files
from coexit.shared.provenance import board_info, git_info, host_info
from coexit.shared.rundir import RunDir, check_out_dir, run_id, write_done

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = ROOT  # root of data/frozen and data/models (tests point it at a tmp folder)
FAKE_SEGMENT_MS = 2.0  # dry run: segment time of a type missing from the types table (no solo time to copy)
READY_TIMEOUT_S = 600.0  # wait for each server's port file (legacy run_session --ready-timeout)
RECV_READY_S = 30.0  # wait for the ready message after connecting (legacy :50)
STOP_WAIT_S = 15.0  # wait for a server or the sampler to exit before kill (legacy :49)
NO_CONN_WAIT_S = 0.1  # a server that never connected gets this long before kill (legacy :214)
EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
_MANIFEST_KEYS_FROM_PLAN = {
    "open": ("repeat", "n_warmup", "seed", "method", "method_config", "workload", "deadlines_s"),
    "closed": ("repeat", "n_warmup", "cell", "split"),
    "idle": (),
}  # the plan fields a manifest repeats (legacy run_session.py:255-264)
Condition = OpenCondition | ClosedCondition | IdleCondition


class ServerNotReadyError(RuntimeError):
    """A family server did not start, publish its port or send a valid ready message, or died in a condition."""


class _KilledError(BaseException):
    """SIGTERM arrived (the watchdog or an operator): the run ends as "killed"."""


@dataclasses.dataclass(frozen=True)
class RunInputs:
    """The validated files of one run."""

    plan: Plan
    cfg: Experiment
    types: TypeTable
    slowdown_model: LinearSlowdownModel | None
    plan_path: Path
    config_path: Path


# ----------------------------------------------------------------------------------------------- inputs
def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_sha(path: Path, want: str) -> None:
    got = sha256_content(path)
    if got != want:
        raise InputError(f"sha256({path.name}) {got} != plan.inputs {want}")


def load_inputs(plan_path: Path) -> RunInputs:
    """Validate plan.json and the config.resolved.json next to it, then load the model files of the config.

    The model files are those of ``cfg.models`` under MODEL_ROOT (coexit.shared.model_files): data/frozen when
    the config names no model set, else data/models/<models>/. The laptop CLI hashed the same paths.

    Raises:
        ContractError: A file breaks its model, the config does not belong to the plan, or a file of the named
            model set is missing.
        InputError: A model file differs from the sha256 that plan.inputs records.
    """
    plan_path = Path(plan_path)
    plan = validate(Plan, _read_json(plan_path), str(plan_path))
    config_path = plan_path.parent / "config.resolved.json"
    cfg = validate(Experiment, _read_json(config_path), str(config_path))
    bad = [f for f, fam in plan.families.items() if cfg.families.get(f) != fam]
    if cfg.session != plan.session or bad:
        raise ContractError(
            f"{config_path} does not belong to {plan_path} (session or families {bad} differ)"
        )
    files = model_files(MODEL_ROOT, cfg.models)
    _check_sha(files.types_path, plan.inputs.types_sha256)
    types = load_types(files)
    slowdown_model = None
    if plan.inputs.slowdown_sha256 is not None:
        _check_sha(files.slowdown_path, plan.inputs.slowdown_sha256)
        slowdown_model = LinearSlowdownModel.from_file(load_slowdown(files))
    return RunInputs(plan, cfg, types, slowdown_model, plan_path, config_path)


def load_local(path: Path) -> BoardLocal:
    """Validate configs/board_local.json (the board paths)."""
    return validate(BoardLocal, _read_json(path), str(path))


def _load_config(plan: Plan, fam: str, local: BoardLocal) -> LoadConfig:
    return LoadConfig(
        plan.families[fam], plan.session, local.code_dirs.get(fam), local.dataset_dirs.get(fam),
        local.hf_home, "dataset",
    )  # fmt: skip


def check_board(plan: Plan, local: BoardLocal) -> None:
    """Check the board paths and, per family, the model code and weights against plan.inputs.code.

    Raises:
        InputError: A path is missing, a family has no dataset dir, or the code differs from the plan.
    """
    no_data = [f for f in plan.families if f not in local.dataset_dirs]
    paths = [
        local.hf_home,
        local.venv_python,
        *(local.dataset_dirs[f] for f in plan.families if f not in no_data),
    ]
    missing = [p for p in paths if not Path(p).exists()]
    if no_data or missing:
        raise InputError(f"board_local: no dataset_dirs for {no_data}; missing paths {missing}")
    for fam in plan.families:
        families.check_code(fam, _load_config(plan, fam, local), plan.inputs.code.get(fam, CodeInput()))


def _load_and_check(
    plan_path: Path, out: Path, local_path: Path | None
) -> tuple[RunInputs, BoardLocal | None, str]:
    inp = load_inputs(plan_path)
    local = None if local_path is None else load_local(local_path)
    if local is not None:
        check_board(inp.plan, local)
    return inp, local, check_out_dir(Path(out), inp.plan.sha256)


def preflight(plan_path: Path, out: Path, local_path: Path, mode: SudoMode) -> int:
    """Run every check of a board run and probe the sudo mode (hello, then stop); start nothing else.

    Returns:
        0 when the run may start, 2 otherwise (one "preflight refused" line on stderr).
    """
    try:
        inp, local, state = _load_and_check(plan_path, out, local_path)
        assert local is not None
        secret = read_secret(sys.stdin) if mode == "stdin" else None
        open_root_helper(mode, helper_path=local.root_helper_path, secret=secret).close()
        del secret
    except (ClockError, InputError, OSError, ValueError) as exc:  # SudoError and ContractError included
        print(f"preflight refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    n = len(inp.plan.conditions)
    print(f"preflight ok: plan {inp.plan.name} ({n} conditions), OUT {out} ({state}), sudo {mode}")
    return EXIT_OK


# ----------------------------------------------------------------------------------------------- run
def run(plan_path: Path, out: Path, local_path: Path | None, mode: SudoMode) -> int:
    """Run (or resume) one plan into OUT and write DONE.json last.

    Args:
        plan_path: plan.json of the laptop CLI; config.resolved.json must lie next to it.
        out: The run directory (OUT rule of shared.rundir.check_out_dir).
        local_path: configs/board_local.json; None in a dry run.
        mode: nopasswd, stdin or dry.

    Returns:
        0 when DONE.json says ok, 1 when it says failed or killed, 2 when the checks refused the run.
    """
    try:
        inp, local, state = _load_and_check(plan_path, out, local_path)
    except (OSError, ValueError, InputError) as exc:
        print(f"run refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    rd = RunDir(Path(out))
    rd.root.mkdir(parents=True, exist_ok=True)
    if state == "new":
        shutil.copyfile(inp.plan_path, rd.plan)
        shutil.copyfile(inp.config_path, rd.config)
    listener = start_run_logging(rd.log, inp.cfg.log_level, "a")
    log.info(
        "run_start", extra={"fields": {"out": str(rd.root), "resume": state == "resume", "pid": os.getpid()}}
    )
    sess = Session(inp, rd, mode, local_path, local)
    status, reason = _run_catching_failures(sess)
    sess.write_run_json(EXIT_OK if status == "ok" else EXIT_FAILED)
    log.info("run_end", extra={"fields": {"status": status, "stop_reason": reason}})
    stop_run_logging(listener)
    write_done(
        rd,
        DoneFile(status=status, stop_reason=reason, rows=_row_counts(rd, inp.plan), sha256=_file_sha256s(rd)),
    )
    return EXIT_OK if status == "ok" else EXIT_FAILED


def _on_sigterm(signum: int, frame: object) -> None:
    raise _KilledError(signum)


def _run_catching_failures(sess: Session) -> tuple[str, str | None]:
    """Run the session; turn SIGTERM and every failure into (DONE status, stop_reason) plus one error event."""
    prev = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return sess.run()
    except _KilledError:
        log.error("error", extra={"fields": {"stage": "run", "error": "killed by SIGTERM"}})
        return "killed", "SIGTERM"
    except SudoError as exc:
        log.error("error", extra={"fields": {"stage": "sudo", "error": str(exc)}})
        return "failed", "sudo"
    except (ClockError, ServerNotReadyError) as exc:
        stage = "board" if isinstance(exc, ClockError) else "server"
        log.error("error", extra={"fields": {"stage": stage, "error": str(exc)}})
        return "failed", f"{stage}: {exc}"
    except Exception as exc:  # any other failure ends the run as failed, with its traceback in the log
        log.exception("error", extra={"fields": {"stage": "run", "error": f"{type(exc).__name__}: {exc}"}})
        return "failed", f"{type(exc).__name__}: {exc}"
    finally:
        signal.signal(signal.SIGTERM, prev)


def _is_condition_done(rd: RunDir, cid: str) -> bool:
    """True when <cid>/manifest.json is a valid Manifest with valid true (legacy plan_run3.py:102-109)."""
    try:
        m = validate(Manifest, _read_json(rd.manifest(cid)), str(rd.manifest(cid)))
    except (OSError, ValueError):  # missing, partial or invalid
        return False
    return m.valid and m.condition_id == cid


def _row_counts(rd: RunDir, plan: Plan) -> dict[str, int]:
    out = {}
    for c in plan.conditions:
        path = rd.requests(c.condition_id)
        if path.is_file():
            with open(path, encoding="utf-8") as fh:
                out[c.condition_id] = sum(1 for line in fh if line.strip())
    return out


def _file_sha256s(rd: RunDir) -> dict[str, str]:
    """sha256 of every file of the run directory except DONE.json itself."""
    files = sorted(p for p in rd.root.rglob("*") if p.is_file() and p != rd.done)
    return {p.relative_to(rd.root).as_posix(): sha256_file(p) for p in files}


def _child_env_with_src() -> dict[str, str]:
    """env_without_secret() with ROOT/src first on PYTHONPATH, so `python -m coexit.board.*` imports this checkout."""
    env = env_without_secret()
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT / "src"), env.get("PYTHONPATH")) if p)
    return env


def _stop(proc: subprocess.Popen[bytes], timeout_s: float) -> None:
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()  # accept() has no timeout: never leave a server behind
        proc.wait()


class Session:
    """The board side of one run: helper, telemetry, servers, conditions. Call run() once."""

    def __init__(
        self, inp: RunInputs, rd: RunDir, mode: SudoMode, local_path: Path | None, local: BoardLocal | None
    ) -> None:
        self.inp, self.plan, self.cfg, self.rd = inp, inp.plan, inp.cfg, rd
        self.mode, self.local_path, self.local = mode, local_path, local
        self.infos: dict[str, TypeInfo] = inp.types.type_infos()
        self.config_sha = config_sha256(inp.cfg)
        self.run_id = self._run_id()
        self.t_wall_start = time.time_ns()
        self.git, self.host = git_info(ROOT, rd.git_diff), host_info()
        self.board: BoardClocks | None = None
        self.fake_root: Path | None = None
        self.stored = False
        self.nvpmodel: str | None = None
        self.snap: dict[str, dict[str, Any] | None] = {"start": None, "end": None}
        self.restore_error: str | None = None
        self.telemetry: subprocess.Popen[bytes] | None = None
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self.conns: dict[str, Any] = {}
        self.servers: dict[str, ServerInfo] = {}
        self.idle: dict[str, IdleWindow | None] = {"pre": None, "post": None}
        self.earlier_servers, self.earlier_idle = self._earlier_record()
        log.info("config", extra={"fields": {
            "run_id": self.run_id, "plan": self.plan.name, "kind": self.plan.kind, "plan_sha256": self.plan.sha256,
            "config_sha256": self.config_sha, "n_conditions": len(self.plan.conditions), "sudo_mode": mode,
        }})  # fmt: skip

    def _run_id(self) -> str:
        """Keep the run id of an earlier attempt (resume), else a new one."""
        try:
            return str(_read_json(self.rd.run_json)["run_id"])
        except (OSError, ValueError, KeyError, TypeError):
            return run_id(self.plan.name, self.config_sha)

    def _earlier_record(self) -> tuple[dict[str, ServerInfo], IdleInfo]:
        """The servers and idle windows in the run.json of an earlier attempt (resume), else empty ones."""
        try:
            earlier = validate(RunManifest, _read_json(self.rd.run_json), str(self.rd.run_json))
        except (OSError, ValueError):  # a new run, or a partial run.json
            return {}, IdleInfo(pre=None, post=None)
        return dict(earlier.servers), earlier.idle

    def write_run_json(self, exit_code: int | None) -> None:
        """Write run.json: at the start (exit_code None) and again at the end.

        An attempt that has started no server keeps the servers of the earlier attempt, and one that has timed
        no idle window keeps its idle windows, so a resume never drops the ready messages (memory) of the run.
        """
        dry = self.mode == "dry"
        idle = IdleInfo(pre=self.idle["pre"], post=self.idle["post"])
        if idle.pre is None and idle.post is None:
            idle = self.earlier_idle
        board = board_info(
            None if dry else self.nvpmodel,
            None if dry else self.snap["start"],
            None if dry else self.snap["end"],
        )
        manifest = RunManifest(
            run_id=self.run_id, kind=self.plan.kind, config_sha256=self.config_sha, plan_sha256=self.plan.sha256,
            git=self.git, host=self.host, board=board, sudo_mode=self.mode,
            servers=self.servers or self.earlier_servers, idle=idle,
            conditions=tuple(c.condition_id for c in self.plan.conditions if self.rd.manifest(c.condition_id).is_file()),
            t_wall_start_ns=self.t_wall_start, t_wall_end_ns=None if exit_code is None else time.time_ns(),
            exit_code=exit_code,
        )  # fmt: skip
        write_json_atomic(self.rd.run_json, manifest.model_dump(mode="json"))

    # ------------------------------------------------------------------------------------------- flow
    def run(self) -> tuple[str, str | None]:
        """Run every condition that has no valid manifest yet; return (DONE status, stop_reason)."""
        self.write_run_json(None)
        try:
            self._open_board()
            todo = [c for c in self.plan.conditions if not self._skip(c)]
            if todo:
                self._serve(todo)
        finally:
            self._shutdown()
        if self.restore_error is not None:
            return "failed", f"board: {self.restore_error}"
        bad = [
            c.condition_id for c in self.plan.conditions if not _is_condition_done(self.rd, c.condition_id)
        ]
        return ("ok", None) if not bad else ("failed", f"{len(bad)} invalid condition(s), first {bad[0]}")

    def _skip(self, cond: Condition) -> bool:
        if not _is_condition_done(self.rd, cond.condition_id):
            return False
        log.info("condition_skip", extra={"fields": {"condition_id": cond.condition_id}})
        return True

    def _open_board(self) -> None:
        """The root helper hello first, then power mode, snapshot and jetson_clocks --store."""
        if self.mode == "dry":
            self.fake_root = make_dry_root(self.rd.root / "dryroot", self.cfg.device.gpu_levels_mhz)
        secret = read_secret(sys.stdin) if self.mode == "stdin" else None
        helper_path = None if self.local is None else self.local.root_helper_path
        helper = open_root_helper(self.mode, helper_path=helper_path, fake_root=self.fake_root, secret=secret)
        del secret
        self.board = BoardClocks(helper)
        self.board.ensure_power_mode(self.cfg.device.power_mode_id)
        if self.mode != "dry":
            self.nvpmodel = helper.run(["nvpmodel", "-q"], RUN_TIMEOUT_S)[1].strip()
        self.snap["start"] = self.board.snapshot()
        self.board.store_jetson_clocks()
        self.stored = True

    def _serve(self, todo: list[Condition]) -> None:
        self._start_telemetry()
        self.idle["pre"] = self._idle_window("pre")
        self._start_servers()
        disp = Dispatcher(self.conns, self.infos, n_inputs=self.plan.session.n_inputs)
        for cond in todo:
            self._run_condition(disp, cond)
        self.idle["post"] = self._idle_window("post")

    def _shutdown(self) -> None:
        """Stop servers and telemetry, restore the clocks, take the end snapshot and close the helper."""
        self._stop_servers()
        if self.telemetry is not None:
            with contextlib.suppress(OSError):
                self.telemetry.stdin.close()  # EOF on stdin stops the sampler
            _stop(self.telemetry, STOP_WAIT_S)
            self.telemetry = None
        if self.board is None:
            return
        try:
            if self.stored:
                self.board.restore_jetson_clocks()
            self.snap["end"] = self.board.snapshot()
        except ClockError as exc:
            self.restore_error = f"restore failed: {exc}"
            log.error("error", extra={"fields": {"stage": "restore", "error": str(exc)}})
        finally:
            self.board.close()

    # ------------------------------------------------------------------------------------------- board parts
    def _start_telemetry(self) -> None:
        s = self.plan.session
        cmd = [sys.executable, "-m", "coexit.board.telemetry", "--out", str(self.rd.telemetry)]
        cmd += ["--clocks-hz", str(s.clocks_hz)] + ([] if s.power_hz is None else ["--hz", str(s.power_hz)])
        if self.fake_root is not None:
            cmd += ["--sysfs-root", str(self.fake_root), "--no-tegrastats"]
        self.telemetry = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, cwd=str(ROOT), env=_child_env_with_src()
        )

    def _idle_window(self, name: str) -> IdleWindow | None:
        """Pin the highest level of the plan, settle, then time an idle window (None when idle_window_s is 0)."""
        s = self.plan.session
        if s.idle_window_s <= 0 or self.board is None:
            return None
        back = self.board.pin(max(c.gpu_mhz for c in self.plan.conditions), self.cfg.device.emc_mhz)
        time.sleep(s.settle_s)
        log.info("idle_start", extra={"fields": {"window": name, "gpu_mhz": back["gpu_mhz"]}})
        t0 = time.monotonic_ns()
        time.sleep(s.idle_window_s)
        t1 = time.monotonic_ns()
        log.info("idle_end", extra={"fields": {"window": name, "wall_s": (t1 - t0) / 1e9}})
        return IdleWindow(t0_ns=t0, t1_ns=t1, gpu_mhz=back["gpu_mhz"])

    def _fake_specs(self) -> dict[str, Path]:
        """Write one fake spec per family: solo p50 at f_max, head_frac of it in the head, the rest evenly.

        A type missing from the types table gets FAKE_SEGMENT_MS per segment and no head, plus one
        fake_spec_synthetic warning. Only the dry run calls this.
        """
        f = self.inp.types.f_max_mhz
        out = {}
        for fam, exits in self.plan.exits.items():
            types = {}
            for e in exits:
                info = self.infos.get(type_id(fam, e))
                if info is None:
                    types.update(uniform_types(fam, [e], FAKE_SEGMENT_MS, 0.0))
                    fields = {"family": fam, "exit": e, "seg_ms": FAKE_SEGMENT_MS}
                    log.warning("fake_spec_synthetic", extra={"fields": fields})
                    continue
                ms = info.tau[f][0] * 1e3
                types.update(
                    uniform_types(fam, [e], ms * (1 - info.head_frac) / len(info.ckpts), ms * info.head_frac)
                )
            spec = FakeSpec(family=fam, clock="sleep", load_s=0.0, first_infer_s=0.0, types=types)
            out[fam] = self.rd.servers / f"fake_{fam}.json"
            write_json_atomic(out[fam], spec.model_dump(mode="json"))
        return out

    def _start_servers(self) -> None:
        """One at a time: spawn, wait for the port file, connect, read ready (t_ready(i) <= t_spawn(i + 1))."""
        self.rd.servers.mkdir(parents=True, exist_ok=True)
        specs = self._fake_specs() if self.mode == "dry" else {}
        for fam in self.plan.exits:
            self.servers[fam] = self._start_server(fam, specs.get(fam))

    def _start_server(self, fam: str, spec: Path | None) -> ServerInfo:
        port_file = self.rd.servers / f"server_{fam}.port"
        port_file.unlink(missing_ok=True)  # the port of an earlier attempt is stale
        cmd = [sys.executable, "-m", "coexit.board.server", "--plan", str(self.rd.plan), "--family", fam]
        cmd += ["--out", str(self.rd.servers)]
        cmd += ["--fake-spec", str(spec)] if spec is not None else ["--local", str(self.local_path)]
        log.info("server_spawn", extra={"fields": {"family": fam}})
        t_spawn = time.monotonic_ns()
        with open(self.rd.servers / f"{fam}.log", "ab") as fh:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                cwd=str(ROOT),
                env=_child_env_with_src(),
            )
        self.procs[fam] = proc
        try:
            port = protocol.wait_port_file(port_file, READY_TIMEOUT_S, proc)
            self.conns[fam] = protocol.connect(port)
            ready = protocol.validate_message(
                protocol.ReadyMsg, protocol.recv(self.conns[fam], timeout_s=RECV_READY_S)
            )
        except (TimeoutError, RuntimeError, EOFError, OSError, ContractError) as exc:
            raise ServerNotReadyError(f"server {fam} not ready: {type(exc).__name__}: {exc}") from exc
        t_ready = time.monotonic_ns()
        fields = {"family": fam, "pid": proc.pid, "wall_s": (t_ready - t_spawn) / 1e9}
        log.info("server_ready", extra={"fields": fields})
        return ServerInfo(pid=proc.pid, t_spawn_ns=t_spawn, t_ready_ns=t_ready, ready=ready)

    def _stop_servers(self) -> None:
        for conn in self.conns.values():
            with contextlib.suppress(OSError, ValueError):
                protocol.send(conn, {"op": "stop"})
        for fam, proc in self.procs.items():
            _stop(proc, STOP_WAIT_S if fam in self.conns else NO_CONN_WAIT_S)
        for conn in self.conns.values():
            with contextlib.suppress(OSError):
                conn.close()
        self.conns, self.procs = {}, {}

    # ------------------------------------------------------------------------------------------- conditions
    def _run_condition(self, disp: Dispatcher, cond: Condition) -> None:
        """Pin, settle, run and write manifest.json; a failure marks the condition invalid and returns.

        Raises:
            ServerNotReadyError: A server died; the condition is written invalid first, then the run stops.
        """
        cid = cond.condition_id
        (self.rd.root / cid).mkdir(parents=True, exist_ok=True)
        log.info("condition_start", extra={"fields": {"condition_id": cid, "mode": cond.mode}})
        start = (time.time_ns(), time.monotonic_ns())
        readback, summary, reason = None, None, None
        try:
            assert self.board is not None
            readback = self.board.pin(cond.gpu_mhz, self.cfg.device.emc_mhz)
            time.sleep(self.plan.session.settle_s)
            summary = self._execute(disp, cond)
            if summary is not None and summary["dead_servers"]:
                reason = "server died: " + json.dumps(summary["dead_servers"], sort_keys=True)
        except (
            Exception
        ) as exc:  # ClockError, ValueError or a dispatcher failure: the next condition still runs
            log.exception("condition_error", extra={"fields": {"condition_id": cid, "error": str(exc)}})
            reason = f"{type(exc).__name__}: {exc}"
        manifest = self._manifest(cond, readback, summary, reason, start)
        write_json_atomic(self.rd.manifest(cid), manifest.model_dump(mode="json"))
        fields = {"condition_id": cid, "valid": reason is None, "invalid_reason": reason,
                  "rows": None if summary is None else summary["n_rows"],
                  "outcomes": None if summary is None else summary["outcomes"],
                  "wall_s": (time.monotonic_ns() - start[1]) / 1e9}  # fmt: skip
        log.info("condition_end", extra={"fields": fields})
        if summary is not None and summary["dead_servers"]:  # dead for every later condition too
            raise ServerNotReadyError(f"{reason} in {cid}")

    def _execute(self, disp: Dispatcher, cond: Condition) -> dict[str, Any] | None:
        out = self.rd.root / cond.condition_id
        if isinstance(cond, IdleCondition):
            time.sleep(cond.duration_s)
            return None
        if isinstance(cond, ClosedCondition):
            return disp.run_closed(
                cond.condition_id, cond.corun_types, out, duration_s=cond.duration_s, n_warmup=cond.n_warmup
            )
        items = queued_requests(cond.deadlines_s, schedule(cond.workload, cond.n_requests, cond.seed), 0)
        policy = make_policy(
            cond.method, cond.method_config, self.infos, self.inp.slowdown_model, self.plan.families
        )
        return disp.run_open(
            cond.condition_id, items, policy, out, f_mhz=cond.gpu_mhz, n_warmup=cond.n_warmup
        )

    def _manifest(
        self,
        cond: Condition,
        readback: dict[str, Any] | None,
        summary: dict[str, Any] | None,
        reason: str | None,
        start: tuple[int, int],
    ) -> Manifest:
        data = cond.model_dump(mode="json")
        out: dict[str, Any] = {
            "condition_id": cond.condition_id, "mode": cond.mode, "arm": cond.arm, "gpu_mhz": cond.gpu_mhz,
            "emc_mhz": readback["emc_mhz"] if readback else self.cfg.device.emc_mhz,
            "t_wall_start_ns": start[0], "t_mono_start_ns": start[1], "t_mono_end_ns": time.monotonic_ns(),
            "settle_s": self.plan.session.settle_s, "valid": reason is None, "invalid_reason": reason,
            "board_readback": readback,
        }  # fmt: skip
        out.update((k, data[k]) for k in _MANIFEST_KEYS_FROM_PLAN[cond.mode])
        if cond.mode != "idle":
            out["n_requests"] = summary["n_requests"] if summary is not None else data.get("n_requests")
        return validate(Manifest, out, f"manifest {cond.condition_id}")
