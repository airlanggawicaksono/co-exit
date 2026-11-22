"""Family exit server: one process per model family, every exit of the plan resident and warm.

    python -m coexit.board.server --plan PLAN --family F --out DIR (--local BOARD_LOCAL_JSON | --fake-spec SPEC)
                                                                                                 exit 0, 2

Start-up, in this order (legacy exp2/serve/server.py of build 7cd1616, K5/K6/K7):

| Step | Action |
|---|---|
| 1 | Read plan.json; F must be a key of plan.exits and session.warmup_iters >= CV_WINDOW |
| 2 | TORCHINDUCTOR_* env, count the files already in the inductor cache (prepare_inductor_env) |
| 3 | --local: families.setup_compile(families.F.compile) and the real adapter. --fake-spec: FakeAdapter, "off" |
| 4 | adapter.load(exits, cfg) + make_inputs, then warm EVERY exit up to a stable CV (ExitServer.warm_up) |
| 5 | Bind, write DIR/server_F.port, accept ONE connection, send ``ready`` |
| 6 | Single-threaded loop: run -> done, ping -> pong, stop or EOF -> exit 0; a stale pause/resume (llama) is ignored |

Truncation (K7), one definition in coexit.core.request_types. For a ``run``: begin; for each checkpoint: advance,
adapter.sync(), read the clock, stop after the first checkpoint that finished later than the deadline (its segment
still ran on the GPU); ids.truncation_outcome() turns the times into (reached, outcome); finish(state, reached) runs
the head AFTER the decision. The head is measured into t_end_ns but never charged to the deadline. miss ->
completion 0. Every exit runs its default checkpoints (ids.default_checkpoints).

Limited preemption (board LP plan, owner 2026-10-26). Every llama request served by serve() reads the messages
already waiting (conn.poll(0)) after every on-time, non-last token k, in every method (the server never knows the
method). A ``pause`` for its req_id -> ``paused`` (tokens_done k, t_pause_ns), then the server blocks in recv with
the KV cache kept: ping is answered, a duplicate pause or a pause/resume for another req_id is ignored, stop or EOF
ends the server, ``resume`` continues at token k+1. run, stop and unknown ops read at a token boundary wait, in
order, for after the request. ``done`` carries pauses = [[tokens_done, t_pause_ns, t_resume_ns], ...] only when
non-empty. Other families never poll.

Errors never kill the loop silently: an adapter exception or an unservable request comes back as a ``done`` with
outcome "error" and err "<ExcType>: <msg>". A message with an unknown op, or an unparseable one, stops the server
loudly with ValueError (the dispatcher then sees EOF at once instead of waiting for a reply that never comes).

Events (logger coexit.board.server, one text line each on stderr): request_failed, compile_eager_fallback,
server_ready, dispatcher_gone, server_stopped, start_failed (exit 2). torch, transformers and cv2 are never
imported here; only the adapters (coexit.board.families.<family>) load them.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from coexit.board import families, protocol
from coexit.board.families.base import FamilyAdapter, LoadConfig
from coexit.board.families.fake import FakeAdapter
from coexit.core.config import BoardLocal, validate
from coexit.core.records import Plan
from coexit.core.request_types import (
    FAMILIES,
    completion,
    default_checkpoints,
    parse_type_id,
    truncation_outcome,
    type_id,
)
from coexit.shared.logs import ROOT_LOGGER, TextFormatter

log = logging.getLogger("coexit.board.server")  # not __name__: under `python -m` that is "__main__"

CV_WINDOW = 5  # warm-up stability is judged on the last CV_WINDOW inferences (legacy server.py:45)
CV_MAX = 0.05  # stop warming once their coefficient of variation is below this (legacy server.py:46)
WARMUP_MAX_FACTOR = 5  # cap: at most WARMUP_MAX_FACTOR * min_iters inferences per exit (legacy server.py:48)


def coefficient_of_variation(samples: Sequence[float]) -> float:
    """Return the sample stdev / mean of samples; 0.0 when undefined (fewer than 2 samples, or a mean <= 0)."""
    if len(samples) < 2:
        return 0.0
    mean = statistics.fmean(samples)
    if mean <= 0:
        return 0.0
    return statistics.stdev(samples) / mean


def prepare_inductor_env() -> int:
    """Set the inductor cache env before anything loads; return how many files the cache already holds.

    TORCHINDUCTOR_CACHE_DIR keeps an explicit value, else ~/.cache/exp2_inductor (the legacy dir, so the warm
    cache of the board stays warm). FX_GRAPH_CACHE=1 and COMPILE_THREADS=1 are forced (parallel inductor workers
    fail to pickle on Tegra). The count lands in ready.warmup.inductor_cache_files_at_start, so a cold and a warm
    cache are told apart afterwards.
    """
    default = os.path.join(os.path.expanduser("~"), ".cache", "exp2_inductor")
    cache_dir = os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", default)
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    return sum(len(files) for _, _, files in os.walk(cache_dir))


def versions_info(compile_state: str) -> dict[str, str | None]:
    """Return ready.versions; torch, transformers and cuda come from modules ALREADY loaded (None when not)."""
    torch = sys.modules.get("torch")
    transformers = sys.modules.get("transformers")
    v = sys.version_info
    return {
        "python": f"{v.major}.{v.minor}.{v.micro}",
        "torch": getattr(torch, "__version__", None),
        "transformers": getattr(transformers, "__version__", None),
        "cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "compile": compile_state,
    }


class _StopWhilePaused(Exception):  # noqa: N818  it is a control signal, not an error
    """stop, or the dispatcher gone, while a request is paused: serve() returns reason, the request ends there."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ExitServer:
    """The request loop for one family. The adapter is K6; clock returns int ns like time.monotonic_ns."""

    def __init__(
        self,
        adapter: FamilyAdapter,
        family: str,
        exits: Sequence[int],
        *,
        n_inputs: int,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if getattr(adapter, "family", None) != family:
            raise ValueError(
                f"adapter family {getattr(adapter, 'family', None)!r} != server family {family!r}"
            )
        exits = list(exits)
        if not exits or len(set(exits)) != len(exits):
            raise ValueError(f"exits must be a non-empty list without duplicates, got {exits!r}")
        for e in exits:
            type_id(family, e)  # range check, ContractError (a ValueError)
        if not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError(f"n_inputs must be a positive int, got {n_inputs!r}")
        self.adapter, self.family, self.exits = adapter, family, exits
        self.n_inputs, self._clock = n_inputs, clock
        self._ckpts: dict[int, list[int]] = {}
        self._conn: Any = None  # set by serve(): only then can a llama request read at a token boundary
        self._backlog: collections.deque[Any] = collections.deque()  # messages (or read errors) for serve()

    # ------------------------------------------------------------------------------------------ start-up
    def load(self, cfg: LoadConfig) -> float:
        """Load the adapter and its inputs, then check its checkpoints against coexit.core.request_types.

        Args:
            cfg: What adapter.load reads; make_inputs uses cfg.session.input_seed and cfg.session.preprocess.

        Returns:
            The load time in seconds (load and make_inputs).

        Raises:
            ValueError: The adapter's checkpoints of an exit differ from ids.default_checkpoints.
        """
        t0 = self._clock()
        self.adapter.load(tuple(self.exits), cfg)
        self.adapter.make_inputs(self.n_inputs, cfg.session.input_seed, cfg.session.preprocess)
        for e in self.exits:
            want = default_checkpoints(self.family, e)
            got = list(self.adapter.checkpoints(e))
            if got != want:
                raise ValueError(
                    f"adapter checkpoints for {type_id(self.family, e)} are {got}, "
                    f"ids.default_checkpoints says {want}"
                )
            self._ckpts[e] = got
        return (self._clock() - t0) / 1e9

    def warm_up(self, min_iters: int) -> dict[str, dict[str, float]]:
        """Warm every exit through the serving path (checkpoints, sync, head), one exit after the other.

        Per exit: one cold inference (first_infer_s), then reset_peak and more inferences until there are at least
        min_iters and the CV of the last CV_WINDOW is below CV_MAX, or until the cap. act_mb is the peak allocation
        of those warm inferences above the allocation right after reset_peak. A CV that never settles is reported
        in cv_last5, not hidden.

        Returns:
            {"first_infer_s", "n_warm", "cv_last5", "act_mb"}, each keyed by the exit as text.
        """
        if not isinstance(min_iters, int) or min_iters < 1:
            raise ValueError(f"min_iters must be a positive int, got {min_iters!r}")
        cap = min_iters * WARMUP_MAX_FACTOR
        out: dict[str, dict[str, float]] = {"first_infer_s": {}, "n_warm": {}, "cv_last5": {}, "act_mb": {}}
        for e in self.exits:
            durs: list[float] = []
            self._timed_inference(e, 0, durs)
            self.adapter.reset_peak()
            base = self.adapter.mem_stats()["torch_peak_alloc_mb"]
            while len(durs) < cap:
                if len(durs) >= min_iters and coefficient_of_variation(durs[-CV_WINDOW:]) < CV_MAX:
                    break
                self._timed_inference(e, len(durs) % self.n_inputs, durs)
            peak = self.adapter.mem_stats()["torch_peak_alloc_mb"]
            key = str(e)
            out["first_infer_s"][key] = durs[0]
            out["n_warm"][key] = len(durs)
            out["cv_last5"][key] = coefficient_of_variation(durs[-CV_WINDOW:])
            out["act_mb"][key] = max(0.0, peak - base)
        return out

    def _timed_inference(self, exit: int, input_idx: int, durs: list[float]) -> None:
        t0 = self._clock()
        self._execute(exit, input_idx, None, {})
        durs.append((self._clock() - t0) / 1e9)

    def ready_message(
        self, *, load_s: float, warm: dict[str, Any], compile_state: str, cache_files: int, input_source: str
    ) -> dict[str, Any]:
        """Return the K5 ``ready`` message, checked with protocol.validate_message(protocol.ReadyMsg, ...) before it can be sent."""
        mem = self.adapter.mem_stats()
        msg = {
            "op": "ready",
            "family": self.family,
            "pid": os.getpid(),
            "exits_warmed": list(self.exits),
            "warmup": {"load_s": load_s, **warm, "inductor_cache_files_at_start": cache_files},
            "input_source": input_source,
            "versions": versions_info(compile_state),
            "mem": {"torch_reserved_mb": mem["torch_reserved_mb"], "rss_mb": mem["rss_mb"]},
            "t_ready_ns": self._clock(),
        }
        return protocol.validate_message(protocol.ReadyMsg, msg)

    # ------------------------------------------------------------------------------------------ one request (K7)
    def _execute(
        self,
        exit: int,
        input_idx: int,
        deadline_ns: int | None,
        trace: dict[str, Any],
        req: dict | None = None,
    ) -> tuple[int | None, str]:
        """Run one request. Fills trace["t_start"], trace["ckpt"], trace["pauses"] as it goes (a failure keeps the trace).

        Returns (reached, outcome). The head for reached runs here, after the decision; t_end is set last.
        req (the run message) lets a llama request served by serve() read messages at its token boundaries.
        """
        adapter, ckpts = self.adapter, self._ckpts[exit]
        trace["ckpt"] = pairs = []
        trace["pauses"] = pauses = []
        poll = req is not None and self.family == "llama" and self._conn is not None
        trace["t_start"] = self._clock()
        state = adapter.begin(input_idx, exit)
        t_ckpt = []
        for c in ckpts:
            adapter.advance(state, c)
            adapter.sync()
            t = self._clock()
            t_ckpt.append(t)
            pairs.append([c, t])
            if deadline_ns is not None and t > deadline_ns:
                break  # this segment overran: it ran, nothing after it does
            if poll and c != ckpts[-1]:
                p = self._poll_at_preemption_point(req, c)
                if p is not None:
                    pauses.append(p)
        reached, outcome = truncation_outcome(ckpts, t_ckpt, deadline_ns)
        adapter.finish(state, reached)
        trace["t_end"] = self._clock()
        return reached, outcome

    def _poll_at_preemption_point(self, req: dict[str, Any], k: int) -> list[int] | None:
        """Read every message already waiting after on-time, non-last llama token k (limited preemption).

        ping -> pong now. A pause for this request -> ``paused``, then block until its resume and return
        [k, t_pause_ns, t_resume_ns]. A duplicate pause, or a pause/resume for another req_id, is stale: ignored.
        run, stop, unknown ops and unreadable messages wait in self._backlog, in order, for serve() after the
        request. stop, or the dispatcher gone, while paused -> _StopWhilePaused. Returns None when the request did not pause.
        """
        conn, t_pause = self._conn, None
        while True:
            try:
                if t_pause is None and not conn.poll(0):
                    return None
                msg = protocol.recv(conn)
            except (EOFError, OSError) as e:
                if t_pause is not None:
                    raise _StopWhilePaused("disconnect") from e
                self._backlog.append(e)  # serve() sees the dispatcher gone after the request
                return None
            except Exception as e:  # noqa: BLE001  unparseable: serve() raises it after the request
                self._backlog.append(e)
                continue
            t_pause, resumed = self._handle_message_at_preemption_point(msg, req, k, t_pause)
            if resumed is not None:
                return resumed

    def _handle_message_at_preemption_point(
        self, msg: dict[str, Any], req: dict[str, Any], k: int, t_pause: int | None
    ) -> tuple[int | None, list[int] | None]:
        """Act on one message read at token k; return (t_pause, [k, t_pause, t_resume] once resumed, else None)."""
        op, is_this_request = msg.get("op"), msg.get("req_id") == req["req_id"]
        if op == "ping":
            self._reply(self._conn, {"op": "pong", "t_ns": self._clock()})
        elif op == "pause" and is_this_request and t_pause is None:
            t_pause = self._clock()
            paused = {"op": "paused", "req_id": req["req_id"], "type_id": req["type_id"], "tokens_done": k}
            self._reply(self._conn, {**paused, "t_pause_ns": t_pause})
        elif op == "resume" and is_this_request and t_pause is not None:
            return t_pause, [k, t_pause, self._clock()]
        elif op == "stop" and t_pause is not None:
            raise _StopWhilePaused("stop")
        elif op not in ("pause", "resume"):  # run, stop, unknown op: kept for after the request
            self._backlog.append(msg)
        return t_pause, None

    @staticmethod
    def _reply(conn: Any, msg: dict[str, Any]) -> None:
        try:
            protocol.send(conn, msg)
        except OSError as e:
            raise _StopWhilePaused("disconnect") from e

    def _check_run(self, msg: dict[str, Any], done: dict[str, Any]) -> tuple[str, int]:
        """Return (family, exit) of a servable run; ValueError (ContractError) when it cannot be served.

        done["target"] is set first, so a message with a bad field but a parseable type_id still gets a valid done.
        """
        family, exit = parse_type_id(msg.get("type_id"))
        done["target"] = default_checkpoints(family, exit)[-1]
        protocol.validate_message(protocol.RunMsg, msg)
        if family != self.family:
            raise ValueError(f"family {family!r} is not this server's family {self.family!r}")
        if exit not in self._ckpts:
            raise ValueError(f"exit {exit} is not warmed (warmed exits: {self.exits})")
        if msg["input_idx"] >= self.n_inputs:
            raise ValueError(f"input_idx {msg['input_idx']} outside 0..{self.n_inputs - 1}")
        return family, exit

    def handle_run(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Return the K5 ``done`` of a ``run`` message.

        Never raises for a bad request or a failing adapter: outcome "error", err "<ExcType>: <msg>".

        Raises:
            _StopWhilePaused: stop, or the dispatcher gone, while the (llama) request was paused.
        """
        done: dict[str, Any] = {
            "op": "done", "req_id": msg.get("req_id"), "type_id": msg.get("type_id"), "t_recv_ns": self._clock(),
            "t_start_ns": None, "t_end_ns": None, "reached": None, "target": None, "completion": 0.0,
            "outcome": "error", "ckpt": [], "tokens_done": None, "err": None,
        }  # fmt: skip
        trace: dict[str, Any] = {}
        try:
            family, exit = self._check_run(msg, done)
            reached, outcome = self._execute(exit, msg["input_idx"], msg["deadline_ns"], trace, msg)
        except _StopWhilePaused:
            raise  # stop or EOF while paused: serve() returns
        except Exception as e:  # noqa: BLE001  reported to the dispatcher as outcome "error", the loop goes on
            err = f"{type(e).__name__}: {e}"
            log.warning("request_failed", extra={"fields": {"req_id": msg.get("req_id"), "err": err}})
            started = trace.get("t_start")
            t_end = None if started is None else self._clock()
            done.update(t_start_ns=started, t_end_ns=t_end, ckpt=trace.get("ckpt", []), err=err)
        else:
            done.update(
                t_start_ns=trace["t_start"], t_end_ns=trace["t_end"], reached=reached, outcome=outcome,
                completion=completion(family, exit, reached), ckpt=trace["ckpt"],
                tokens_done=reached if family == "llama" else None,
            )  # fmt: skip
        if trace.get("pauses"):
            done["pauses"] = trace["pauses"]
        return done

    # ------------------------------------------------------------------------------------------ loop
    def _next_msg(self, conn: Any) -> dict[str, Any]:
        """Return what a llama request read at its token boundaries first, in order, then the next message."""
        msg = self._backlog.popleft() if self._backlog else protocol.recv(conn)
        if isinstance(msg, Exception):
            raise msg  # a read that failed at a token boundary
        return msg

    def serve(self, conn: Any) -> str:
        """Answer messages one at a time until stop or until the dispatcher goes away.

        Args:
            conn: The dispatcher connection (anything with send_bytes, recv_bytes and poll).

        Returns:
            "stop" after a stop message, "disconnect" when the dispatcher is gone.

        Raises:
            ValueError: A message with an unknown op, or one that cannot be parsed.
        """
        self._conn = conn
        while True:
            try:
                msg = self._next_msg(conn)
            except (EOFError, OSError) as e:
                log.warning("dispatcher_gone", extra={"fields": {"error": type(e).__name__}})
                return "disconnect"
            op = msg.get("op")
            if op == "stop":
                return "stop"
            if op in ("pause", "resume") and self.family == "llama":
                continue  # stale: its request already ended
            if op == "ping":
                reply = {"op": "pong", "t_ns": self._clock()}
            elif op == "run":
                try:
                    reply = self.handle_run(msg)
                except _StopWhilePaused as e:  # stop is logged by server_stopped; a lost dispatcher warns
                    if e.reason == "disconnect":
                        fields = {"req_id": msg.get("req_id"), "while": "paused"}
                        log.warning("dispatcher_gone", extra={"fields": fields})
                    return e.reason
            else:
                raise ValueError(f"unknown op {op!r} in message {msg!r}")
            try:
                protocol.send(conn, reply)
            except OSError as e:
                log.warning(
                    "dispatcher_gone", extra={"fields": {"error": type(e).__name__, "while": "reply"}}
                )
                return "disconnect"


# ---------------------------------------------------------------------------------------------- process level
def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m coexit.board.server",
        allow_abbrev=False,
        description="Family exit server: warm every exit of the plan, then serve run/ping/stop (K5).",
    )
    p.add_argument("--plan", required=True, help="plan.json of the run")
    p.add_argument("--family", required=True, choices=FAMILIES)
    p.add_argument("--out", required=True, help="directory for server_<family>.port")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", help="board_local.json: the real adapter on dataset inputs")
    source.add_argument("--fake-spec", help="coexit.fake_spec/1 JSON (clock 'sleep'): the fake adapter")
    return p


def _log_to_stderr() -> None:
    """One text line per coexit event on stderr (the session sends it to servers/<family>.log), as telemetry."""
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(TextFormatter())
    logging.getLogger(ROOT_LOGGER).addHandler(console)
    logging.getLogger(ROOT_LOGGER).setLevel(logging.INFO)


def _read_json(flag: str, path: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{flag} {path}: {e}") from e


def _read_plan(path: str, family: str) -> Plan:
    """Return the validated plan; ValueError when it has no exits for family or too few warm-up iterations."""
    plan = validate(Plan, _read_json("--plan", path), path)
    if family not in plan.exits:
        raise ValueError(f"--family {family}: not in the plan exits {sorted(plan.exits)}")
    if plan.session.warmup_iters < CV_WINDOW:
        raise ValueError(f"session.warmup_iters {plan.session.warmup_iters} < {CV_WINDOW} (the CV window)")
    return plan


def _real_adapter(local_path: str, family: str, plan: Plan) -> tuple[FamilyAdapter, str, LoadConfig]:
    """Return (adapter, compile state, LoadConfig) of the real adapter on the board paths of board_local.json."""
    local = validate(BoardLocal, _read_json("--local", local_path), local_path)
    fam_cfg = plan.families[family]
    families.use_hf_home(local.hf_home)
    compile_state = families.setup_compile(fam_cfg.compile)
    adapter = families.get_adapter(family)
    code_dir, data_dir = local.code_dirs.get(family), local.dataset_dirs.get(family)
    cfg = LoadConfig(fam_cfg, plan.session, code_dir, data_dir, local.hf_home, "dataset")
    return adapter, compile_state, cfg


def _fake_adapter(spec_path: str, family: str, plan: Plan) -> tuple[FamilyAdapter, str, LoadConfig]:
    """Return (adapter, "off", LoadConfig) of a FakeAdapter; ValueError when the spec cannot serve the plan."""
    try:
        adapter = FakeAdapter.from_file(spec_path)
    except (OSError, ValueError) as e:  # unreadable file, bad JSON, bad spec, virtual clock
        raise ValueError(f"--fake-spec {spec_path}: {e}") from e
    if adapter.family != family:
        raise ValueError(f"--fake-spec {spec_path} is for family {adapter.family!r}, not {family!r}")
    missing = [e for e in plan.exits[family] if e not in adapter.spec.types]
    if missing:
        raise ValueError(f"--fake-spec {spec_path} has no entry for exit(s) {missing}")
    cfg = LoadConfig(plan.families[family], plan.session, None, None, None, "synthetic")
    return adapter, "off", cfg


def _publish_and_serve(srv: ExitServer, ready: dict[str, Any], out_dir: Path) -> str:
    """Listen, write the port file, accept ONE dispatcher, send ready and serve; return the serve() reason."""
    listener = protocol.listen()
    try:
        protocol.write_port_file(out_dir / f"server_{srv.family}.port", protocol.listener_port(listener))
        conn = listener.accept()
        try:
            protocol.send(conn, ready)
            log.info("server_ready", extra={"fields": {"family": srv.family, "exits": list(srv.exits)}})
            return srv.serve(conn)
        finally:
            conn.close()
    finally:
        listener.close()


def _run(srv: ExitServer, cfg: LoadConfig, out_dir: Path, *, compile_state: str, cache_files: int) -> int:
    """Load, warm, publish the port, accept the dispatcher, send ready, serve. Returns the exit code."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if compile_state == "eager_fallback":
        log.warning("compile_eager_fallback", extra={"fields": {"family": srv.family}})
    load_s = srv.load(cfg)
    warm = srv.warm_up(cfg.session.warmup_iters)
    ready = srv.ready_message(
        load_s=load_s, warm=warm, compile_state=compile_state, cache_files=cache_files,
        input_source=cfg.session.preprocess,
    )  # fmt: skip
    reason = _publish_and_serve(srv, ready, out_dir)
    log.info("server_stopped", extra={"fields": {"reason": reason}})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the server CLI; return the exit code (0 after stop or EOF, 2 on a bad plan, board_local or spec).

    Args:
        argv: Command line without the program name; None reads sys.argv.
    """
    args = _parser().parse_args(argv)
    _log_to_stderr()
    try:
        plan = _read_plan(args.plan, args.family)
        cache_files = prepare_inductor_env()
        if args.local is not None:
            adapter, compile_state, cfg = _real_adapter(args.local, args.family, plan)
        else:
            adapter, compile_state, cfg = _fake_adapter(args.fake_spec, args.family, plan)
    except (OSError, ValueError) as e:
        log.error("start_failed", extra={"fields": {"error": str(e)}})
        return 2
    srv = ExitServer(adapter, args.family, plan.exits[args.family], n_inputs=plan.session.n_inputs)
    return _run(srv, cfg, Path(args.out), compile_state=compile_state, cache_files=cache_files)


if __name__ == "__main__":
    sys.exit(main())
