"""Virtual-clock rigs of the c5 serving check: a verbatim port of the legacy rigs of build 7cd1616.

| Rig | Legacy source | Use |
|---|---|---|
| FakeClock, FakeConn | exp2/tests/mocks.py:39-172 | int ns clock that moves only when told; in-memory wire |
| TimedConn | exp2/tests/test_serve_server_lp.py:24-39 | FakeConn that delivers each message at an exact time |
| make_server, BoomAt5 | test_serve_server_lp.py:42-49, :222-226 | ExitServer + virtual FakeAdapter |
| emulate_done | test_serve_dispatcher.py:71-90 | the done a server sends for a run (checkpoints spread evenly) |
| VirtualDispatcher | test_serve_dispatcher.py:93-148 | the real Dispatcher with only _poll replaced |
| VirtualLPDispatcher | test_dispatcher_lp.py:30-146 | + a llama server emulated token by token (pause, resume) |
| tau_types | test_dispatcher_lp.py:20-27, mocks.py:408-475 | the TAU_S type table of the old rig as TypeInfo |

Dropped from the legacy rigs: the FakeBoard (no frequency actuator), the reply hook and the arrival lag of
VirtualDispatcher (no fixture scenario used them), and the vision family. Python 3.10, no torch.
"""

from __future__ import annotations

import collections
import heapq
import json
import threading
from collections.abc import Callable, Mapping
from typing import Any

from coexit.board import protocol
from coexit.board.dispatcher import Dispatcher
from coexit.board.families.base import LoadConfig
from coexit.board.families.fake import FakeAdapter, FakeSpec, uniform_types
from coexit.board.server import ExitServer
from coexit.core.config import FamilyConfig, SessionConfig
from coexit.core.request_types import (
    FAMILIES,
    LLAMA_TOKENS,
    completion,
    default_checkpoints,
    parse_type_id,
    truncation_outcome,
)
from coexit.core.scheduler_types import TypeInfo

MS = 1_000_000
NS = 1_000_000_000
ORIGIN = 7_000_000_000  # virtual clock origin of the dispatcher rig (test_serve_dispatcher.py:40)
T0 = 1_000_000_000  # virtual clock origin of the server rig (test_serve_server_lp.py:18)
TAU_S = {"bert:5": 0.02, "bert:23": 0.08, "yolo:1": 0.04, "yolo:5": 0.06, "llama:3": 0.6, "llama:15": 3.2}
LEVELS = (612, 1020)  # mocks.make_types_json default levels (mocks.py:449)


# ===================================================================================================== clock
class FakeClock:
    """Callable returning int nanoseconds, like time.monotonic_ns. Time moves only when a test moves it."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now = int(start_ns)
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            return self._now

    def advance_ns(self, ns: int) -> int:
        ns = int(ns)
        if ns < 0:
            raise ValueError(f"a clock cannot go backwards: advance_ns({ns})")
        with self._lock:
            self._now += ns
            return self._now

    def set_ns(self, ns: int) -> None:
        with self._lock:
            if ns < self._now:
                raise ValueError(f"a clock cannot go backwards: set_ns({ns}) < {self._now}")
            self._now = int(ns)


# ===================================================================================================== wire
class FakeConn:
    """In-memory stand-in for a multiprocessing Connection: send_bytes, recv_bytes, poll, close.

    FakeConn.pair() returns two connected ends. Without a clock it behaves like a real pipe (blocking, thread
    safe). With clock=FakeClock it is a single-threaded discrete-event channel: a message sent at t is delivered
    at t + latency_ns, poll(timeout) moves the clock to the delivery time (or burns the whole timeout when nothing
    is due), and a recv with nothing in flight raises RuntimeError("deadlock ...") instead of hanging.
    `sent` keeps every payload this end sent.
    """

    def __init__(self, clock: FakeClock | None = None, latency_ns: int = 0) -> None:
        self._clock = clock
        self._latency = int(latency_ns)
        self._inbox: collections.deque[tuple[int, bytes]] = collections.deque()
        self._cv = threading.Condition()
        self._peer: FakeConn | None = None
        self._peer_closed = False
        self.closed = False
        self.sent: list[bytes] = []

    @classmethod
    def pair(cls, clock: FakeClock | None = None, latency_ns: int = 0) -> tuple[Any, Any]:
        a, b = cls(clock, latency_ns), cls(clock, latency_ns)
        a._peer, b._peer = b, a
        return a, b

    def _check_open(self) -> None:
        if self.closed:
            raise OSError("handle is closed")

    def send_bytes(self, data: bytes) -> None:
        self._check_open()
        peer = self._peer
        assert peer is not None
        if peer.closed:
            raise BrokenPipeError("peer is closed")
        data = bytes(data)
        self.sent.append(data)
        due = (self._clock() + self._latency) if self._clock is not None else 0
        with peer._cv:
            peer._inbox.append((due, data))
            peer._cv.notify_all()

    def sent_msgs(self) -> list[dict[str, Any]]:
        return [json.loads(b.decode("utf-8")) for b in self.sent]

    def _ready(self) -> bool:
        return bool(self._inbox) or self._peer_closed

    def poll(self, timeout: float | None = 0.0) -> bool:
        self._check_open()
        with self._cv:
            if self._clock is None:
                self._cv.wait_for(self._ready, None if timeout is None else max(0.0, timeout))
                return self._ready()
            if self._peer_closed and not self._inbox:
                return True
            now = self._clock()
            if self._inbox and self._inbox[0][0] <= now:
                return True
            wait_ns = None if timeout is None else round(max(0.0, timeout) * 1e9)
            if self._inbox:
                due = self._inbox[0][0]
                if wait_ns is None or now + wait_ns >= due:
                    self._clock.advance_ns(due - now)
                    return True
            elif wait_ns is None:
                raise RuntimeError("deadlock: poll(None) with nothing in flight on a virtual-clock FakeConn")
            self._clock.advance_ns(wait_ns)
            return False

    def recv_bytes(self) -> bytes:
        self._check_open()
        with self._cv:
            if self._clock is None:
                self._cv.wait_for(self._ready)
            elif not self._inbox and not self._peer_closed:
                raise RuntimeError("deadlock: recv_bytes with nothing in flight on a virtual-clock FakeConn")
            if self._inbox:
                due, data = self._inbox.popleft()
                if self._clock is not None and due > self._clock():
                    self._clock.advance_ns(due - self._clock())
                return data
            raise EOFError

    def close(self) -> None:
        with self._cv:
            if self.closed:
                return
            self.closed = True
            self._cv.notify_all()
        peer = self._peer
        assert peer is not None
        with peer._cv:
            peer._peer_closed = True
            peer._cv.notify_all()


class TimedConn(FakeConn):
    """FakeConn on a virtual clock. at(ms, msg) delivers msg at T0 + ms. n_poll counts poll() calls."""

    def __init__(self, clock: FakeClock | None = None, latency_ns: int = 0) -> None:
        super().__init__(clock, latency_ns)
        self.n_poll = 0

    def at(self, ms: float, msg: dict[str, Any] | bytes) -> TimedConn:
        data = msg if isinstance(msg, bytes) else json.dumps(msg).encode("utf-8")
        self._inbox.append((T0 + round(ms * MS), data))
        self._inbox = collections.deque(
            sorted(self._inbox, key=lambda m: m[0])
        )  # stable: same time keeps order
        return self

    def poll(self, timeout: float | None = 0.0) -> bool:
        self.n_poll += 1
        return super().poll(timeout)


# ===================================================================================================== server rig
class BoomAt5(FakeAdapter):
    """FakeAdapter whose advance to checkpoint 5 raises (test_serve_server_lp.py:222-226)."""

    def advance(self, state: Any, ckpt: int) -> None:
        if ckpt == 5:
            raise RuntimeError("boom at token 5")
        super().advance(state, ckpt)


def load_config(family: str, n_inputs: int) -> LoadConfig:
    """LoadConfig of the server rig (legacy CFG of test_serve_server_lp.py:20-21: per_request, seed 0, event)."""
    llama = family == "llama"
    fam = FamilyConfig(
        shallow_exit=0, final_exit=1, deadline_s=1.0, model_id="fake", compile="off",
        tokens=LLAMA_TOKENS if llama else None, prompt_tokens=None,
    )  # fmt: skip
    session = SessionConfig(
        settle_s=0.0, idle_window_s=0.0, n_inputs=n_inputs, input_seed=0, preprocess="per_request",
        warmup_iters=5, sync="event", clocks_hz=1.0, memory_watchdog_mb=1,
    )  # fmt: skip
    return LoadConfig(fam, session, None, None, None, "synthetic")


def make_server(
    family: str, exit: int, seg_ms: float, adapter_cls: type[FakeAdapter] = FakeAdapter
) -> tuple[ExitServer, TimedConn]:
    """(ExitServer, server end of a TimedConn pair). The clock starts at T0; load and first inference cost 0."""
    clock = FakeClock(T0)
    spec = FakeSpec(
        family=family, clock="virtual", load_s=0.0, first_infer_s=0.0,
        types=uniform_types(family, [exit], seg_ms, 0.0),
    )  # fmt: skip
    srv = ExitServer(adapter_cls(spec, clock), family, [exit], n_inputs=4, clock=clock)
    srv.load(load_config(family, 4))
    conn, _ = TimedConn.pair(clock)
    return srv, conn


# ===================================================================================================== types
def tau_types() -> dict[str, TypeInfo]:
    """The TAU_S table of the old LP rig as built by mocks.make_types: one tau at every level, head_frac 0.1
    (0 for llama), ckpt_frac linear up to 1 - head_frac and rounded to 9 significant digits."""
    out = {}
    for tid, tau in TAU_S.items():
        fam, exit = parse_type_id(tid)
        ckpts = default_checkpoints(fam, exit)
        head = 0.0 if fam == "llama" else 0.1
        frac = {c: float(f"{(1.0 - head) * (k + 1) / len(ckpts):.9g}") for k, c in enumerate(ckpts)}
        out[tid] = TypeInfo(
            type_id=tid, family=fam, exit=exit, ckpts=tuple(ckpts), ckpt_frac=frac, head_frac=head,
            tau={f: (tau, tau, tau) for f in LEVELS}, samples={f: (tau,) for f in LEVELS},
        )  # fmt: skip
    return out


# ===================================================================================================== dispatcher rigs
def emulate_done(run: Mapping[str, Any], t_start: int, service_ns: int, truncate: bool) -> tuple[dict, int]:
    """What a server answers to `run`: checkpoints spread evenly over service_ns; with a deadline the first late
    checkpoint is the last one recorded (the segment keeps the GPU). Returns (done message, t_end_ns)."""
    fam, ex = parse_type_id(run["type_id"])
    ckpts = default_checkpoints(fam, ex)
    times = [t_start + (service_ns * (i + 1)) // len(ckpts) for i in range(len(ckpts))]
    dl = run["deadline_ns"] if truncate else None
    keep = len(ckpts)
    if dl is not None:
        for i, t in enumerate(times):
            if t > dl:
                keep = i + 1
                break
    reached, outcome = truncation_outcome(ckpts, times[:keep], dl)
    t_end = times[keep - 1]
    done = {
        "op": "done", "req_id": run["req_id"], "type_id": run["type_id"], "t_recv_ns": t_start,
        "t_start_ns": t_start, "t_end_ns": t_end, "reached": reached, "target": ckpts[-1],
        "completion": completion(fam, ex, reached), "outcome": outcome,
        "ckpt": [[c, t] for c, t in zip(ckpts[:keep], times[:keep], strict=True)],
        "tokens_done": reached if fam == "llama" and reached else None, "err": None,
    }  # fmt: skip
    return done, t_end


class VirtualDispatcher(Dispatcher):
    """The real Dispatcher; only _poll is virtual. Every `run` the dispatcher sends is picked up from its FakeConn
    (conn.sent) and answered at t_admit + service. Ties: a completion is delivered before an arrival that is due
    at the same instant."""

    def __init__(
        self,
        types: Mapping[str, TypeInfo],
        *,
        service: Mapping[str, int] | None = None,
        truncate: bool = False,
    ) -> None:
        self.vclock = FakeClock(start_ns=ORIGIN)
        self.pairs = {f: FakeConn.pair() for f in FAMILIES}
        super().__init__({f: a for f, (a, _b) in self.pairs.items()}, types, n_inputs=32, clock=self.vclock)
        self._service = dict(service or {})
        self._truncate = truncate
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq = 0
        self._scanned = {f: 0 for f in self.pairs}
        self.runs: list[dict] = []

    def service_ns(self, type_id: str) -> int:
        if type_id in self._service:
            return self._service[type_id]
        return round(self.types[type_id].tau[max(LEVELS)][0] * NS)

    def _scan(self) -> None:
        for f, (a, _b) in self.pairs.items():
            msgs = a.sent_msgs()
            for m in msgs[self._scanned[f] :]:
                if m["op"] != "run":
                    continue
                protocol.validate_message(protocol.RunMsg, m)
                self.runs.append(m)
                done, t_end = emulate_done(m, m["t_admit_ns"], self.service_ns(m["type_id"]), self._truncate)
                heapq.heappush(self._heap, (max(t_end, m["t_admit_ns"]), self._seq, f, done))
                self._seq += 1
            self._scanned[f] = len(msgs)

    def _poll(self, timeout_ns: int) -> list[tuple[str, Any, int]]:
        self._scan()
        now = self.vclock()
        limit = now + timeout_ns
        if self._heap and self._heap[0][0] <= limit:
            t, _, fam, msg = heapq.heappop(self._heap)
            self.vclock.set_ns(max(t, now))
            return [(fam, msg, self.vclock())]
        self.vclock.set_ns(limit)
        return []


class VirtualLPDispatcher(VirtualDispatcher):
    """VirtualDispatcher whose llama server pauses at token boundaries (the server semantics of PLAN PL3 1.2).

    A llama run of service s runs token j at t_seg + (j - k) * s/32 (k tokens done when the segment started at
    t_seg). The first late token or token 32 ends the run (K7). A `pause` read at t_req (the scan time) stops the
    run at the first token boundary t_j >= t_req that is on time and not the last: `paused` (tokens_done j,
    t_pause_ns t_j) is sent and the server waits. A `resume` read at t restarts it at t + resume_lag_ns. A pause or
    resume that does not apply is stale: counted in .stale, otherwise ignored. The done carries pauses
    [[j, t_pause, t_resume], ...] when non-empty. die_at_ns: the llama connection breaks then. done_hook(done)
    edits the llama done before it is sent. .ctl lists [op, req_id, t_ns] of every pause/resume sent.
    """

    def __init__(
        self,
        types: Mapping[str, TypeInfo],
        *,
        resume_lag_ns: int = 0,
        die_at_ns: int | None = None,
        done_hook: Callable[[dict], dict] | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(types, **kw)
        self._resume_lag = resume_lag_ns
        self._die_at = die_at_ns
        self._done_hook = done_hook
        self._job: dict[str, Any] | None = None
        self.ctl: list[list[Any]] = []
        self.stale = 0

    def _scan(self) -> None:
        a = self.pairs["llama"][0]
        msgs = a.sent_msgs()
        now = self.vclock()
        for m in msgs[self._scanned["llama"] :]:
            self._llama_msg(m, now)
        self._scanned["llama"] = len(msgs)
        super()._scan()  # other families: answered at t_admit + service

    def _llama_msg(self, m: dict[str, Any], now: int) -> None:
        job = self._job
        if m["op"] == "run":
            protocol.validate_message(protocol.RunMsg, m)
            assert job is None, "a second llama run while one is in service"
            self.runs.append(m)
            self._job = {
                "run": m, "step": self.service_ns(m["type_id"]) // LLAMA_TOKENS, "k": 0, "t_seg": m["t_admit_ns"],
                "times": [], "pend": None, "paused": False, "pauses": [],
            }  # fmt: skip
            return
        assert sorted(m) == ["op", "req_id"] and m["op"] in ("pause", "resume"), m
        self.ctl.append([m["op"], m["req_id"], now])
        mine = job is not None and job["run"]["req_id"] == m["req_id"]
        if m["op"] == "pause" and mine and not job["paused"] and job["pend"] is None:
            job["pend"] = now
        elif m["op"] == "resume" and mine and job["paused"]:
            t = now + self._resume_lag
            job.update(paused=False, t_seg=t)
            job["pauses"][-1][2] = t
        else:
            self.stale += 1

    def _llama_event(self) -> tuple[int, str, int] | None:
        """(t_ns, "paused" | "done", token) of the next llama message, or None (no run, or paused)."""
        job = self._job
        if job is None or job["paused"]:
            return None
        dl, k = job["run"]["deadline_ns"], job["k"]
        for j in range(k + 1, LLAMA_TOKENS + 1):
            t = job["t_seg"] + (j - k) * job["step"]
            if j == LLAMA_TOKENS or (dl is not None and t > dl):
                return t, "done", j
            if job["pend"] is not None and t >= job["pend"]:
                return t, "paused", j
        raise AssertionError("unreachable")

    def _llama_fire(self, t: int, kind: str, j: int) -> dict[str, Any]:
        job = self._job
        assert job is not None
        run, k = job["run"], job["k"]
        job["times"] += [job["t_seg"] + (i - k) * job["step"] for i in range(k + 1, j + 1)]
        job["k"] = j
        if kind == "paused":
            job.update(paused=True, pend=None)
            job["pauses"].append([j, t, None])
            return {
                "op": "paused", "req_id": run["req_id"], "type_id": run["type_id"], "tokens_done": j,
                "t_pause_ns": t,
            }  # fmt: skip
        fam, ex = parse_type_id(run["type_id"])
        ckpts = default_checkpoints(fam, ex)
        times = job["times"]
        reached, outcome = truncation_outcome(ckpts[: len(times)], times, run["deadline_ns"])
        done = {
            "op": "done", "req_id": run["req_id"], "type_id": run["type_id"], "t_recv_ns": run["t_admit_ns"],
            "t_start_ns": run["t_admit_ns"], "t_end_ns": t, "reached": reached, "target": ckpts[-1],
            "completion": completion(fam, ex, reached), "outcome": outcome,
            "ckpt": [[c, x] for c, x in zip(ckpts, times, strict=False)], "tokens_done": reached if reached else None,
            "err": None,
        }  # fmt: skip
        if job["pauses"]:
            done["pauses"] = [list(p) for p in job["pauses"]]
        if job["pend"] is not None:  # a pause that found no boundary: read later, ignored
            self.stale += 1
        self._job = None
        return done if self._done_hook is None else self._done_hook(done)

    def _poll(self, timeout_ns: int) -> list[tuple[str, Any, int]]:
        self._scan()
        now = self.vclock()
        limit = now + timeout_ns
        cands: list[tuple[int, int, Any]] = []
        if self._heap:
            cands.append((self._heap[0][0], 0, None))
        ev = self._llama_event()
        if ev is not None:
            cands.append((ev[0], 1, ev))
        if self._die_at is not None:
            cands.append((self._die_at, 2, None))
        if not cands or min(cands)[0] > limit:
            self.vclock.set_ns(limit)
            return []
        t, which, ev = min(cands)
        self.vclock.set_ns(max(t, now))
        if which == 0:
            _, _, fam, msg = heapq.heappop(self._heap)
            return [(fam, msg, self.vclock())]
        if which == 2:
            self._die_at, self._job = None, None
            return [("llama", EOFError("the llama server died"), self.vclock())]
        return [("llama", self._llama_fire(*ev), self.vclock())]
