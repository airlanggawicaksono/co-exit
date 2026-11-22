"""Dispatcher: the client side of the family servers, one event loop per condition.

    d = Dispatcher(conns, types, n_inputs=32, clock=time.monotonic_ns)
        conns   {family: Connection to that family's server} (protocol.connect, or a test double with send_bytes,
                recv_bytes and poll)
        types   {type_id: TypeInfo} (records.TypeTable.type_infos())
    d.run_open(condition_id, arrivals, policy, out_dir, f_mhz=1020, n_warmup=50)       -> summary dict
    d.run_closed(condition_id, cell, out_dir, duration_s=10.0, n_warmup=3)          -> summary dict
Both write <out_dir>/requests.jsonl, one RequestRow per request (validated at emit).

arrivals holds the open arrivals as QueuedReq with times after the condition start t0 (core.arrivals.queued_requests with
t0_ns 0); t_deadline_ns None means no deadline. One thread runs the loop. It waits on every server connection at
once (multiprocessing.connection.wait), so the thread that reads a done also acts on it. Per event the loop reads
every ready message, then fires the next arrival once it is due; a completion at the same instant goes first.
Every admission decision comes from core.admission.AdmissionCore: the loop only carries it out (rows for the
expired, `run` for the admitted, pause and resume for the LLaMA requests of a limited-preemption method).

Time and rows
    t0                  clock() when the condition starts; arrival times are offsets from it.
    t_arrival_ns        the SCHEDULED arrival (t0 + offset), also when the loop wakes late; t_arrival_actual_ns is
                        when the loop handled it. Response time t_done_ns - t_arrival_ns counts the lateness.
    expired_in_queue    dropped by AdmissionCore (now >= deadline) at the next event, never sent: t_done_ns =
                        t_deadline_ns, completion 0, no admit or server fields.
    run_type_id         the type the exit policy chose at admit (Decision.run_type_ids), sent in `run`;
                        arrival_type_id keeps the arrival type. A row that never ran has run_type_id None.
    now                 max(clock(), stamp of the message) for every message event (the stamp is taken right
                        after the wait returns); t_done_ns is the stamp of the done.
    closed loop         every tenant starts at t0, then sends its next request the moment the previous one is
                        done, until t0 + duration_s; requests in flight at the end are awaited. t_arrival =
                        t_admit, no deadline; is_warmup marks the first n_warmup of each type.

Limited preemption (policy.uses_limited_preemption: edgeserving_lp, coexit_lp)
    pause       after the admits of every Decision, {"op": "pause"} goes out for each of Decision.pause_ids that is
                in flight, not paused and not pending; it joins PreemptionState.pause_pending with t_req = now. Only llama
                requests pause (another family: RuntimeError, a policy bug).
    paused      pending -> PreemptionState.paused[req_id] = tokens_done; the row gets [tokens_done, t_req, t_pause, None]
                and core.tick(now) decides at once. An invalid or not pending `paused` is only counted.
    resume      after every applied Decision: a request is paused, every request in flight is paused and no pause
                is pending -> {"op": "resume"}, PreemptionState.paused_ns[req_id] += now - t_pause.
    done        cancels a pending pause (the server ignores the stale one). The row pauses are the done's
                [[tokens_done, t_pause, t_resume], ...] with t_req merged in; a done that disagrees with the
                `paused` messages is an invalid done. Every row of an LP method has pauses ([] if never paused).
    hang timer  skips paused requests; for the others it runs from max(t_admit, last resume).

Failure handling (nothing is lost, nothing hangs)
    A server whose connection breaks, whose send fails, or that does not answer within HANG_TIMEOUT_NS is dead
    (summary["dead_servers"], kept for later conditions of this Dispatcher). Its in-flight requests and every later
    request of that family become outcome "error" rows with the reason in err. A done that fails protocol.DoneMsg is an
    error row too; a message nobody waits for is only counted (unexpected_msgs). With nothing in flight and no
    arrival left, requests still queued become error rows ("never admitted"). After the loop the number of rows
    must equal the number of requests.

Summary (JSON-able): condition_id, mode, n_requests, n_rows, outcomes {outcome: count}, t0_ns, t_end_ns,
max_arrival_lag_ns, unexpected_msgs, dead_servers {family: reason}.
Ported from the legacy exp2/serve/dispatcher.py of build 7cd1616 (:94-649) without the frequency actuator, the
Policy fallback and the alpha deadlines; tests/test_dod_c5_serving.py proves the rows, messages and summaries equal.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from multiprocessing import connection
from typing import Any

from coexit.board import protocol
from coexit.core.admission import AdmissionCore
from coexit.core.config import validate
from coexit.core.policies import ExitPolicy
from coexit.core.records import RequestRow
from coexit.core.request_types import ContractError, parse_type_id
from coexit.core.scheduler_types import Decision, PreemptionState, QueuedReq, TypeInfo

NS_PER_S = 1_000_000_000
HANG_TIMEOUT_NS = 120 * NS_PER_S  # a request in service this long means the server is gone (legacy :94)
SPIN_NS = 1_500_000  # the last stretch before an arrival is spun, not slept (timer granularity, legacy :95)
POLL_SLEEP_S = 0.0002  # poll-only test doubles: pause between polls (legacy :96)
Event = tuple[str, Any, int]  # (family, message or exception, stamp_ns)


class _ServerDownError(Exception):
    """The server of this family cannot take or answer requests."""


class Dispatcher:
    """Runs conditions against the family servers; dead servers stay dead for the later conditions."""

    def __init__(
        self,
        conns: Mapping[str, Any],
        types: Mapping[str, TypeInfo],
        *,
        n_inputs: int,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        """Keep the connections, the type infos, the server input count and the clock (int ns)."""
        if int(n_inputs) < 1:
            raise ValueError(f"n_inputs must be >= 1, got {n_inputs!r}")
        self.conns = dict(conns)
        self.types = types
        self.clock = clock
        self.n_inputs = int(n_inputs)
        self._dead: dict[str, str] = {}

    def run_open(
        self,
        condition_id: str,
        arrivals: Sequence[QueuedReq],
        policy: ExitPolicy,
        out_dir: str | os.PathLike[str],
        *,
        f_mhz: int,
        n_warmup: int,
    ) -> dict[str, Any]:
        """Serve one open condition and return its summary.

        Args:
            condition_id: Id written into every row.
            arrivals: Arrivals with times after t0, in any order (sorted stably by t_arrival_ns).
            policy: The exit policy of the condition's method.
            out_dir: Directory of requests.jsonl (created).
            f_mhz: Pinned GPU level that every policy view carries.
            n_warmup: The first n_warmup arrivals get is_warmup true.
        """
        core = AdmissionCore(policy, f_mhz, PreemptionState() if policy.uses_limited_preemption else None)
        return _OpenRun(self, condition_id, arrivals, core, out_dir, n_warmup).execute()

    def run_closed(
        self,
        condition_id: str,
        cell: Sequence[str],
        out_dir: str | os.PathLike[str],
        *,
        duration_s: float,
        n_warmup: int,
    ) -> dict[str, Any]:
        """Serve one closed-loop cell (one type per family) for duration_s and return its summary."""
        return _ClosedRun(self, condition_id, cell, out_dir, duration_s, n_warmup).execute()

    # ---------------------------------------------------------------------------------------- waiting
    def _poll(self, timeout_ns: int) -> list[Event]:
        """Wait up to timeout_ns for server messages; the only place the loop blocks (tests replace it).

        The stamp is taken right after the wait returns, before the message is decoded. An exception in the
        second slot means the connection is gone.
        """
        live = {conn: fam for fam, conn in self.conns.items() if fam not in self._dead}
        out: list[Event] = []
        for conn, fam in list(live.items()):
            if getattr(conn, "closed", False):
                out.append((fam, EOFError("connection closed on our side"), self.clock()))
                del live[conn]
        if out:
            return out
        if not live:
            time.sleep(timeout_ns / 1e9)
            return []
        ready = self._wait(list(live), timeout_ns)
        stamp = self.clock()
        for conn in ready:
            try:
                out.append((live[conn], protocol.recv(conn), stamp))
            except (EOFError, OSError, ValueError) as exc:  # ValueError covers bad JSON and ContractError
                out.append((live[conn], exc, stamp))
        return out

    @staticmethod
    def _wait(objs: list[Any], timeout_ns: int) -> list[Any]:
        if all(hasattr(c, "fileno") for c in objs):
            ready = connection.wait(objs, max(0, timeout_ns - SPIN_NS) / 1e9)
            end = time.monotonic_ns() + min(timeout_ns, SPIN_NS)
            while not ready and time.monotonic_ns() < end:
                ready = connection.wait(objs, 0)
            return list(ready)
        end = time.monotonic_ns() + timeout_ns  # test doubles that only have poll()
        while True:
            ready = [c for c in objs if c.poll(0)]
            if ready or time.monotonic_ns() >= end:
                return ready
            time.sleep(POLL_SLEEP_S)


class _ConditionRun:
    """State of one condition. Single threaded: only Dispatcher.run_* callers touch it."""

    mode = ""

    def __init__(
        self, disp: Dispatcher, condition_id: str, out_dir: str | os.PathLike[str], n_warmup: int
    ) -> None:
        self.dispatcher = disp
        self.condition_id = condition_id
        self.out_dir = os.fspath(out_dir)
        self.n_warmup = int(n_warmup)
        self.lp = False  # limited preemption (set by an open run of an LP method)
        self.open_rows: dict[str, dict[str, Any]] = {}  # every request that is queued or in service
        self.inflight: set[str] = set()  # sent to a server and not answered yet
        self.counts: Counter[str] = Counter()
        self.n_rows = self.n_unexpected_msgs = self.max_arrival_lag_ns = 0
        self.t0 = 0
        self.rows_file: Any = None
        self._input_next: dict[str, int] = {}
        self._paused: dict[str, int] = {}  # LP: req_id -> tokens_done (the PreemptionState dict on an LP run)
        self._pending: set[str] = set()  # LP: pause sent, no `paused` yet
        self._paused_ns: dict[str, int] = {}  # LP: req_id -> total paused ns
        self._t_req: dict[str, int] = {}  # LP: req_id -> when its pending pause was sent
        # req_id -> last resume (hang timer start; t_admit when absent)
        self._hang_timer_start_ns: dict[str, int] = {}

    # ---------------------------------------------------------------------------------------- run
    def execute(self) -> dict[str, Any]:
        """Run the condition to its end and return the summary (RuntimeError if a row is missing)."""
        d = self.dispatcher
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, "requests.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
            self.rows_file = fh
            self.t0 = d.clock()
            self._start()
            self._loop()
            t_end = d.clock()
        n = self._n_requests()
        if self.open_rows or self.n_rows != n:
            raise RuntimeError(
                f"{self.condition_id}: {self.n_rows} rows for {n} requests ({len(self.open_rows)} still open)"
            )
        return {
            "condition_id": self.condition_id, "mode": self.mode, "n_requests": n, "n_rows": self.n_rows,
            "outcomes": dict(self.counts), "t0_ns": self.t0, "t_end_ns": t_end,
            "max_arrival_lag_ns": self.max_arrival_lag_ns, "unexpected_msgs": self.n_unexpected_msgs,
            "dead_servers": dict(d._dead),
        }  # fmt: skip

    def _loop(self) -> None:
        d = self.dispatcher
        while True:
            now = d.clock()
            self._check_hangs(now)
            if self._finished():
                return
            if self._stuck():
                self._drain_stuck(d.clock())
                return
            if self._paused and not self._pending and all(r in self._paused for r in self.inflight):
                raise RuntimeError(
                    f"{self.condition_id}: {sorted(self._paused)} paused with nothing running (resume missed)"
                )
            due = self._next_arrival()
            wake = [t for t in (due, self._hang_wake()) if t is not None]
            if not wake:
                raise RuntimeError(f"{self.condition_id}: the event loop has nothing to wait for")
            events = d._poll(max(0, min(wake) - now))
            if events:
                for fam, msg, stamp in events:  # completions first: they beat an arrival due at once
                    self._on_message(fam, msg, stamp)
                continue
            now = d.clock()
            if due is not None and due <= now:
                self._release_next_arrival(now)

    # ---------------------------------------------------------------------------------------- hooks (stubs)
    def _start(self) -> None: ...

    def _n_requests(self) -> int: ...

    def _finished(self) -> bool: ...

    def _stuck(self) -> bool: ...

    def _next_arrival(self) -> int | None: ...

    def _release_next_arrival(self, now: int) -> None: ...

    def _on_request_left_service(self, row: dict[str, Any], now: int) -> Decision | None:
        """A request left service: return a Decision to carry out, or None."""

    def _apply(self, decisions: list[Decision | None], now: int) -> None: ...

    def _drain_stuck(self, now: int) -> None: ...

    def _tick(self, now: int) -> Decision | None: ...

    # ---------------------------------------------------------------------------------------- rows
    def _new_row(self, rid: str, type_id: str, t_arr: int, now: int, warm: bool) -> dict[str, Any]:
        """A row handled at now: no deadline and an empty queue until the open run sets them."""
        return {
            "condition_id": self.condition_id, "req_id": rid, "family": parse_type_id(type_id)[0],
            "arrival_type_id": type_id, "run_type_id": None, "t_arrival_ns": t_arr, "t_arrival_actual_ns": now,
            "t_deadline_ns": None, "t_admit_ns": None, "t_srv_recv_ns": None, "t_start_ns": None, "t_end_ns": None,
            "t_done_ns": None, "n_in_service_at_admit": None, "queue_len_at_arrival": 0, "reached": None,
            "completion": 0.0, "outcome": None, "tokens_done": None, "ckpt": [], "pauses": [] if self.lp else None,
            "is_warmup": bool(warm), "err": None,
        }  # fmt: skip

    def _emit(self, row: dict[str, Any]) -> None:
        ctx = {"mode": self.mode, "lp": self.lp}
        try:
            validate(RequestRow, row, "request row", context=ctx)
        except ContractError as exc:  # a bug must not cost the request its row
            row.update(outcome="error", err=f"invalid row ({row['outcome']}): {exc}", reached=None,
                       completion=0.0, ckpt=[], tokens_done=None)  # fmt: skip
            validate(RequestRow, row, "request row", context=ctx)
        self.rows_file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self.rows_file.flush()
        self.counts[row["outcome"]] += 1
        self.n_rows += 1

    @staticmethod
    def _error_now(row: dict[str, Any], reason: str, now: int) -> None:
        row.update(outcome="error", err=reason, reached=None, completion=0.0, ckpt=[], tokens_done=None,
                   t_done_ns=now)  # fmt: skip

    # ---------------------------------------------------------------------------------------- sending
    def _send(self, row: dict[str, Any], now: int) -> None:
        fam = row["family"]
        if fam in self.dispatcher._dead:
            raise _ServerDownError(f"server {fam} is down: {self.dispatcher._dead[fam]}")
        idx = self._input_next.get(fam, 0)
        self._input_next[fam] = (idx + 1) % self.dispatcher.n_inputs
        run = row["run_type_id"]
        msg = {"op": "run", "req_id": row["req_id"], "type_id": run, "exit": parse_type_id(run)[1],
               "input_idx": idx, "deadline_ns": row["t_deadline_ns"], "t_admit_ns": now}  # fmt: skip
        try:
            protocol.send(self.dispatcher.conns[fam], msg)
        except (OSError, EOFError, ValueError) as exc:
            reason = f"send to {fam} server failed: {type(exc).__name__}: {exc}"
            self.dispatcher._dead.setdefault(fam, reason)
            raise _ServerDownError(reason) from exc
        self.inflight.add(row["req_id"])

    # ---------------------------------------------------------------------------------------- events
    def _on_message(self, fam: str, msg: Any, stamp: int) -> None:
        now = max(self.dispatcher.clock(), stamp)
        if isinstance(msg, BaseException):
            self._kill(fam, f"connection to the {fam} server lost: {type(msg).__name__}: {msg}", now)
            return
        rid = msg.get("req_id")
        if self.lp and msg.get("op") == "paused":
            self._on_paused(msg, now)
            return
        if msg.get("op") != "done" or rid not in self.inflight:
            self.n_unexpected_msgs += 1
            return
        row = self.open_rows[rid]
        try:
            protocol.validate_message(protocol.DoneMsg, msg)
            if msg["type_id"] != row["run_type_id"]:
                raise ContractError(f"type_id {msg['type_id']!r}, expected {row['run_type_id']!r}")
            pauses = self._merged_pauses(row, msg) if self.lp else None
        except ContractError as exc:
            self._error_now(row, f"invalid done message: {exc}", stamp)
        else:
            row.update(t_srv_recv_ns=msg["t_recv_ns"], t_start_ns=msg["t_start_ns"], t_end_ns=msg["t_end_ns"],
                       reached=msg["reached"], completion=msg["completion"], outcome=msg["outcome"],
                       tokens_done=msg["tokens_done"], ckpt=[list(p) for p in msg["ckpt"]], err=msg["err"],
                       t_done_ns=stamp)  # fmt: skip
            if pauses is not None:
                row["pauses"] = pauses
        self._apply([self._finish(rid, now)], now)

    def _finish(self, rid: str, now: int) -> Decision | None:
        row = self.open_rows.pop(rid)
        self.inflight.discard(rid)
        self._paused.pop(rid, None)  # LP: a done (or error) cancels a pending pause
        self._pending.discard(rid)
        self._paused_ns.pop(rid, None)
        self._t_req.pop(rid, None)
        self._hang_timer_start_ns.pop(rid, None)
        self._emit(row)
        return self._on_request_left_service(row, now)

    # ---------------------------------------------------------------------------------------- LP (pause / resume)
    def _on_paused(self, msg: dict[str, Any], now: int) -> None:
        """The llama server stopped at a token boundary: record it, then decide again (core.tick)."""
        rid = msg.get("req_id")
        try:
            protocol.validate_message(protocol.PausedMsg, msg)
            ok = rid in self._pending and msg["type_id"] == self.open_rows[rid]["run_type_id"]
        except ContractError:
            ok = False
        if not ok:
            self.n_unexpected_msgs += 1
            return
        self._pending.discard(rid)
        self._paused[rid] = msg["tokens_done"]
        self.open_rows[rid]["pauses"].append(
            [msg["tokens_done"], self._t_req.pop(rid), msg["t_pause_ns"], None]
        )
        self._apply([self._tick(now)], now)

    @staticmethod
    def _merged_pauses(row: dict[str, Any], msg: dict[str, Any]) -> list[list[Any]]:
        """The done's [[tokens_done, t_pause, t_resume], ...] with the t_req of this loop: the row's pauses."""
        srv, mine = msg.get("pauses", []), row["pauses"]
        if [(p[0], p[1]) for p in srv] != [(p[0], p[2]) for p in mine]:
            raise ContractError(f"pauses {srv} disagree with the paused messages {mine}")
        return [[tok, m[1], t_pause, t_resume] for (tok, t_pause, t_resume), m in zip(srv, mine, strict=True)]

    def _send_control(self, rid: str, op: str, now: int) -> bool:
        """Send {"op": op, "req_id": rid} to the llama server; False when the send failed (server now dead)."""
        fam = self.open_rows[rid]["family"]
        if fam != "llama":
            raise RuntimeError(
                f"{self.condition_id}: the policy asked to {op} {rid}, a {fam} request (only llama pauses)"
            )
        try:
            protocol.send(self.dispatcher.conns[fam], {"op": op, "req_id": rid})
        except (OSError, EOFError, ValueError) as exc:
            self._kill(fam, f"send to {fam} server failed: {type(exc).__name__}: {exc}", now)
            return False
        return True

    def _pause(self, ids: Sequence[str], now: int) -> None:
        """Decision.pause_ids: pause each request that is in flight, not paused and not pending."""
        for rid in ids:
            idle = rid in self.inflight and rid not in self._paused and rid not in self._pending
            if idle and self._send_control(rid, "pause", now):
                self._pending.add(rid)
                self._t_req[rid] = now

    def _resume_idle(self, now: int) -> None:
        """A request is paused, every request in flight is paused and no pause is pending -> resume it."""
        if not self._paused or self._pending or any(r not in self._paused for r in self.inflight):
            return
        for rid in sorted(self._paused):
            del self._paused[rid]
            if self._send_control(rid, "resume", now):
                p = self.open_rows[rid]["pauses"][-1]
                p[-1] = now  # t_resume_ns, the last field of [tokens_done, t_req, t_pause, t_resume]
                self._paused_ns[rid] = self._paused_ns.get(rid, 0) + now - p[2]
                self._hang_timer_start_ns[rid] = now

    # ---------------------------------------------------------------------------------------- failures
    def _fail(self, rid: str, reason: str, now: int) -> Decision | None:
        self._error_now(self.open_rows[rid], reason, now)
        return self._finish(rid, now)

    def _kill(self, fam: str, reason: str, now: int) -> None:
        self.dispatcher._dead.setdefault(fam, reason)
        mine = [rid for rid in sorted(self.inflight) if self.open_rows[rid]["family"] == fam]
        self._apply([self._fail(rid, self.dispatcher._dead[fam], now) for rid in mine], now)

    def _check_hangs(self, now: int) -> None:
        for rid in sorted(self.inflight):
            row = self.open_rows.get(rid)
            if row is None or rid in self._paused:  # a paused request waits for us, not the server
                continue
            fam = row["family"]
            if (
                fam not in self.dispatcher._dead
                and now - self._hang_timer_start_ns.get(rid, row["t_admit_ns"]) >= HANG_TIMEOUT_NS
            ):
                reason = f"no reply from the {fam} server for {HANG_TIMEOUT_NS / 1e9:g} s (request {rid})"
                self._kill(fam, reason, now)

    def _hang_wake(self) -> int | None:
        starts = [
            self._hang_timer_start_ns.get(r, self.open_rows[r]["t_admit_ns"])
            for r in self.inflight
            if r not in self._paused
        ]
        return min(starts) + HANG_TIMEOUT_NS if starts else None


class _OpenRun(_ConditionRun):
    mode = "open"

    def __init__(
        self,
        disp: Dispatcher,
        condition_id: str,
        arrivals: Sequence[QueuedReq],
        core: AdmissionCore,
        out_dir: str | os.PathLike[str],
        n_warmup: int,
    ) -> None:
        super().__init__(disp, condition_id, out_dir, n_warmup)
        self.items = sorted(arrivals, key=lambda it: it.t_arrival_ns)
        dup = sorted(i for i, n in Counter(it.req_id for it in self.items).items() if n > 1)
        if dup:
            raise ValueError(f"duplicate req_id in the schedule: {dup}")
        for it in self.items:
            if it.type_id not in disp.types:
                raise ContractError(f"schedule has an unknown type {it.type_id!r}")
            if it.family not in disp.conns:
                raise ValueError(
                    f"schedule has a {it.type_id} request but no connection for family {it.family!r}"
                )
        self.next_arrival_index = 0
        self.core = core
        self.lp = core.lp is not None
        if core.lp is not None:  # the policy reads this state; the loop fills it
            self._paused, self._pending, self._paused_ns = (
                core.lp.paused,
                core.lp.pause_pending,
                core.lp.paused_ns,
            )

    def _start(self) -> None:
        pass

    def _n_requests(self) -> int:
        return len(self.items)

    def _finished(self) -> bool:
        return self.next_arrival_index >= len(self.items) and not self.open_rows

    def _stuck(self) -> bool:
        return self.next_arrival_index >= len(self.items) and bool(self.open_rows) and not self.inflight

    def _drain_stuck(self, now: int) -> None:
        for rid in list(self.open_rows):
            row = self.open_rows.pop(rid)
            self._error_now(row, "never admitted: nothing in service and no arrival left", now)
            self._emit(row)

    def _next_arrival(self) -> int | None:
        return (
            None
            if self.next_arrival_index >= len(self.items)
            else self.t0 + self.items[self.next_arrival_index].t_arrival_ns
        )

    def _release_next_arrival(self, now: int) -> None:
        it = self.items[self.next_arrival_index]
        warm = self.next_arrival_index < self.n_warmup
        self.next_arrival_index += 1
        t_arr = self.t0 + it.t_arrival_ns
        t_dl = None if it.t_deadline_ns is None else self.t0 + it.t_deadline_ns
        self.max_arrival_lag_ns = max(self.max_arrival_lag_ns, now - t_arr)
        row = self._new_row(it.req_id, it.type_id, t_arr, now, warm)
        row.update(t_deadline_ns=t_dl, queue_len_at_arrival=len(self.core.view(now).queue))
        if it.family in self.dispatcher._dead:
            self._error_now(row, f"server {it.family} is down: {self.dispatcher._dead[it.family]}", now)
            self._emit(row)
            return
        self.open_rows[it.req_id] = row
        req = QueuedReq(it.req_id, it.type_id, it.family, t_arr, t_dl)
        self._apply([self.core.arrive(req, now)], now)

    def _on_request_left_service(self, row: dict[str, Any], now: int) -> Decision | None:
        return self.core.done(row["req_id"], now)

    def _tick(self, now: int) -> Decision | None:
        return self.core.tick(now)

    def _apply(self, decisions: list[Decision | None], now: int) -> None:
        todo = list(decisions)
        while todo:
            dec = todo.pop(0)
            if dec is None:
                continue
            for rid in dec.expired:
                row = self.open_rows.pop(rid)
                row.update(t_done_ns=row["t_deadline_ns"], outcome="expired_in_queue", reached=None,
                           completion=0.0, ckpt=[], err=None)  # fmt: skip
                self._emit(row)
            runs = dec.run_type_ids or (None,) * len(dec.admitted)
            for rid, n_at, run in zip(dec.admitted, dec.n_in_service_at_admit, runs, strict=True):
                row = self.open_rows[rid]
                row.update(
                    run_type_id=run or row["arrival_type_id"], t_admit_ns=now, n_in_service_at_admit=n_at
                )
                try:
                    self._send(row, now)
                except _ServerDownError as exc:
                    todo.append(self._fail(rid, str(exc), now))
            if self.lp:
                self._pause(dec.pause_ids, now)  # after the admits: the view the policy read
        if self.lp:
            self._resume_idle(now)


class _ClosedRun(_ConditionRun):
    mode = "closed"

    def __init__(
        self,
        disp: Dispatcher,
        condition_id: str,
        cell: Sequence[str],
        out_dir: str | os.PathLike[str],
        duration_s: float,
        n_warmup: int,
    ) -> None:
        super().__init__(disp, condition_id, out_dir, n_warmup)
        self.cell = list(cell)
        fams = [parse_type_id(t)[0] for t in self.cell]
        if len(set(fams)) != len(fams):
            raise ValueError(
                f"closed cell {self.cell} has two types of one family; a server runs one at a time"
            )
        missing = [f for f in fams if f not in disp.conns]
        if missing:
            raise ValueError(f"closed cell {self.cell} needs a connection for family(ies) {missing}")
        self.duration_ns = round(float(duration_s) * NS_PER_S)
        self.t_stop = 0
        self.n_launched = 0
        self._per_type: Counter[str] = Counter()

    def _start(self) -> None:
        self.t_stop = self.t0 + self.duration_ns
        for tid in self.cell:  # the barrier: every tenant starts at this one instant
            self._launch(tid, self.t0)

    def _n_requests(self) -> int:
        return self.n_launched

    def _finished(self) -> bool:
        return not self.inflight

    def _stuck(self) -> bool:
        return False

    def _next_arrival(self) -> int | None:
        return None

    def _launch(self, tid: str, now: int) -> None:
        self.n_launched += 1
        warm = self._per_type[tid] < self.n_warmup
        self._per_type[tid] += 1
        row = self._new_row(f"r{self.n_launched:06d}", tid, now, now, warm)
        row.update(run_type_id=tid, t_admit_ns=now, n_in_service_at_admit=len(self.inflight))
        self.open_rows[row["req_id"]] = row
        try:
            self._send(row, now)
        except _ServerDownError as exc:
            self._fail(row["req_id"], str(exc), now)

    def _on_request_left_service(self, row: dict[str, Any], now: int) -> Decision | None:
        if row["family"] not in self.dispatcher._dead and now < self.t_stop:
            self._launch(row["run_type_id"], now)
        return None

    def _apply(self, decisions: list[Decision | None], now: int) -> None:
        pass
