"""Event simulator of one open-loop condition on the board: latency only.

    simulate(requests, policy, system, seed) -> [trace row]     one row per request, in request order

```
requests (arrival order) --> AdmissionCore + ExitPolicy --admit at an exit--> jobs on the GPU --> trace rows
                                    ^                                             |
                                    +---------- done / expired_in_queue ----------+
```

| Part | Model |
|---|---|
| admission | every arrival and completion goes through coexit.core.admission.AdmissionCore and the exit policy |
| run type | the type the policy admits the request as (Decision.run_type_ids); tau and checkpoints are of the run type |
| job size | one uniform quantile u per request; solo time = sorted solo samples of the run type at f_mhz, index int(u n) |
| progress | a job advances 1 / s solo-seconds per second; s = slowdown(type, A, f_mhz), A = the run types in service (with multiplicity, in type id order); s is drawn again for every type present each time A changes |
| truncation | checkpoint c finishes at ckpt_frac[c] x solo time; the first checkpoint later than the deadline stops the segments (that segment keeps the GPU), then the head (head_frac) runs for `reached`; a miss has no head |
| expiry | a queued request with now >= deadline is dropped at the next event: t_done = t_deadline, completion 0 |
| streams | PCG64([seed, 1]) draws the job-size quantiles, PCG64([seed, 2]) the slowdown samples |

The clock is an int ns. At equal times a job event comes before an arrival, and the job of the lowest type id slot
wins. Jobs of one type share a virtual clock W (solo-seconds served), so one event costs O(types + log jobs).
Every request needs a deadline (sim_grid sets the family deadlines). Trace rows use the RequestRow names
(arrival_type_id, run_type_id, ...) that coexit.core.metrics reads.

Ported from the legacy exp2/model/simulator.py of build dfb57f0 (:60-98, :108-586) without power, frequency
commands, the Policy fallback, alpha, tagging, limited preemption and the per-rep statistics (the runner computes
the pilot metrics from the trace). The floats follow the legacy operations in the same order (DoD 10).
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from coexit.core.admission import AdmissionCore
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.measured_slowdown import MeasuredSlowdown
from coexit.core.policies import ExitPolicy
from coexit.core.request_types import ContractError, completion, truncation_outcome
from coexit.core.scheduler_types import Decision, QueuedReq, TypeInfo

_NS = 1e9
_ROUND_UP = 0.5  # an event time in s becomes int ns by round half up (legacy simulator.py:196)
_EPS_FRAC = 1e-12  # a head shorter than this share of the job is not simulated
_SIZE_STREAM, _SLOWDOWN_STREAM = 1, 2  # PCG64([seed, k]) stream ids (legacy simulator.py:549-550)


@dataclass(frozen=True)
class SimulatedBoard:
    """The simulated board: request types, the slowdown truth and the pinned GPU level."""

    types: Mapping[str, TypeInfo]
    """Every type of the type table by type_id (records.TypeTable.type_infos())."""
    slowdown: LinearSlowdownModel | MeasuredSlowdown
    """Simulator truth: M1, or the measured co-run cells with the M1 fallback."""
    f_mhz: int
    sample: bool
    """True: draw one slowdown per change of the co-run set (slowdown.sample); False: slowdown.predict."""


@dataclass(slots=True)
class _Job:
    """A request in service; its heap key is the W[slot] at which it reaches the share next_share of its solo time.

    tau is the solo time. event_kind 0: the next event is checkpoint index ckpt_index at share next_share; event_kind 1: the next event is
    the end of the job.
    """

    req_index: int
    slot: int
    tau: float
    deadline_ns: int
    next_share: float
    ckpt_index: int = 0
    event_kind: int = 0
    t_ck: list[int] = field(default_factory=list)
    reached: int | None = None
    outcome: str | None = None


def simulate(
    requests: Sequence[QueuedReq], policy: ExitPolicy, system: SimulatedBoard, seed: int
) -> list[dict[str, Any]]:
    """Simulate one condition and return its trace.

    Args:
        requests: The queued requests in arrival order, each with a deadline; their times are ns from t0 = 0.
        policy: The exit policy of the method; one without limited preemption (the board alone pauses LLaMA).
        system: Types, slowdown truth, GPU level and the sampling switch.
        seed: Seed of the two random streams (the runner passes seed + rep).

    Returns:
        One dict per request with req_id, family, arrival_type_id, run_type_id, t_arrival_ns, t_deadline_ns,
        t_admit_ns, t_end_ns, t_done_ns, outcome, reached, completion, n_in_service_at_admit,
        queue_len_at_arrival and ckpt ([[checkpoint, t_ns]] of the finished checkpoints).

    Raises:
        ValueError: Arrival times decrease, a req_id repeats, a request has no deadline, the policy preempts, or a
            slowdown is not finite and > 0.
        ContractError: A run type has no solo samples at system.f_mhz.
        RuntimeError: The run ends with requests left (the policy admits nothing while the system is idle).
    """
    reqs = list(requests)
    if any(b.t_arrival_ns < a.t_arrival_ns for a, b in itertools.pairwise(reqs)):
        raise ValueError("requests: t_arrival_ns must not decrease")
    if len({q.req_id for q in reqs}) != len(reqs):
        raise ValueError("requests: req_id values must be unique")
    if any(q.t_deadline_ns is None for q in reqs):
        raise ValueError("requests: every request needs a deadline")
    run = _Simulation(reqs, policy, system, seed)
    run.run()
    return run.trace()


class _Simulation:
    """The event loop of one simulation and the per-request results."""

    def __init__(self, reqs: list[QueuedReq], policy: ExitPolicy, system: SimulatedBoard, seed: int) -> None:
        self.reqs, self.system = reqs, system
        self.index_of = {q.req_id: i for i, q in enumerate(reqs)}
        self.slots = sorted({q.type_id for q in reqs} | set(system.types))  # a slot for any run type
        self.slot_of = {t: k for k, t in enumerate(self.slots)}
        self.infos = [system.types[t] for t in self.slots]
        self.ckpt_shares = [tuple(info.ckpt_frac[c] for c in info.ckpts) for info in self.infos]
        n, nt = len(reqs), len(self.slots)
        self.served_solo_s, self.slowdown, self.n_running = [0.0] * nt, [1.0] * nt, [0] * nt
        self.heaps: list[list[tuple[float, int, _Job]]] = [[] for _ in range(nt)]
        self.seq = 0
        self.core = AdmissionCore(policy, system.f_mhz, None)
        self.size_quantiles = np.random.Generator(np.random.PCG64([seed, _SIZE_STREAM])).random(n).tolist()
        self.rng = np.random.Generator(np.random.PCG64([seed, _SLOWDOWN_STREAM]))
        self.now = self.n_queued = self.n_in_service = 0
        self.run_set_changed = False
        self.outcomes: list[str | None] = [None] * n
        self.t_done_ns: list[int | None] = [None] * n
        self.t_admit: list[int | None] = [None] * n
        self.t_end: list[int | None] = [None] * n
        self.reached: list[int | None] = [None] * n
        self.n_in_service_at_admit: list[int | None] = [None] * n
        self.queue_len_at_arrival: list[int | None] = [None] * n
        self.t_cks: list[list[int]] = [[] for _ in range(n)]
        self.run_slot: list[int | None] = [None] * n  # slot of the run type; None = never admitted

    def run(self) -> None:
        """Process the events until every request is done."""
        n, i_next = len(self.reqs), 0
        while True:
            t_job, slot = self._next_job()
            t_arr = self.reqs[i_next].t_arrival_ns if i_next < n else None
            if t_job is None and t_arr is None:
                break
            if t_job is not None and (t_arr is None or t_job <= t_arr):  # a job event wins a tie
                self._advance_clock(t_job)
                self._job_event(slot)
            else:
                self._advance_clock(t_arr)
                self._arrival(i_next)
                i_next += 1
            if self.run_set_changed:
                self._refresh()
        if self.n_queued or self.n_in_service:
            raise RuntimeError(
                f"simulation ended with {self.n_queued} queued and {self.n_in_service} in service: "
                "the policy admits nothing while the system is idle"
            )

    def _next_job(self) -> tuple[int | None, int]:
        """Return (time, slot) of the earliest job event, or (None, -1) when no job is in service."""
        t_job, best = None, -1
        for slot, heap in enumerate(self.heaps):
            if heap:
                eta = (heap[0][0] - self.served_solo_s[slot]) * self.slowdown[slot]
                t = self.now + (int(eta * _NS + _ROUND_UP) if eta > 0.0 else 0)
                if t_job is None or t < t_job:
                    t_job, best = t, slot
        return t_job, best

    def _advance_clock(self, t: int) -> None:
        """Move the clock to t: every type in service serves dt / s solo-seconds."""
        dt_ns = t - self.now
        if dt_ns > 0:
            dt = dt_ns / _NS
            for slot, c in enumerate(self.n_running):
                if c:
                    self.served_solo_s[slot] += dt / self.slowdown[slot]
            self.now = t

    def _refresh(self) -> None:
        """The co-run set A changed: a new slowdown for every type present, drawn in type id order."""
        system = self.system
        group = tuple(t for t, c in zip(self.slots, self.n_running, strict=True) for _ in range(c))
        for slot, c in enumerate(self.n_running):
            if c:
                tid = self.slots[slot]
                if system.sample:
                    s = system.slowdown.sample(tid, group, system.f_mhz, self.rng)
                else:
                    s = system.slowdown.predict(tid, group, system.f_mhz)
                if not 0.0 < s < math.inf:
                    raise ValueError(f"slowdown of {tid} with A={group} at {system.f_mhz} MHz is {s!r}")
                self.slowdown[slot] = s
        self.run_set_changed = False

    def _arrival(self, i: int) -> None:
        self.queue_len_at_arrival[i] = self.n_queued
        self.n_queued += 1
        self._decide(self.core.arrive(self.reqs[i], self.now))

    def _decide(self, dec: Decision) -> None:
        """Record the expired requests, then start every admitted one at its run type."""
        for rid in dec.expired:
            i = self.index_of[rid]
            self.n_queued -= 1
            self.outcomes[i] = "expired_in_queue"
            self.t_done_ns[i] = self.reqs[i].t_deadline_ns
        for rid, nsa, run in zip(dec.admitted, dec.n_in_service_at_admit, dec.run_type_ids, strict=True):
            i = self.index_of[rid]
            slot = self.run_slot[i] = self.slot_of[run]
            self.n_queued -= 1
            self.n_in_service += 1
            self.n_running[slot] += 1
            self._start(i, slot, nsa)
            self.run_set_changed = True

    def _start(self, i: int, slot: int, nsa: int) -> None:
        info, u = self.infos[slot], self.size_quantiles[i]
        samples = info.samples.get(self.system.f_mhz)
        if samples is None:
            raise ContractError(f"{info.type_id} has no tau samples at {self.system.f_mhz} MHz")
        tau = samples[int(u * len(samples))]
        job = _Job(i, slot, tau, self.reqs[i].t_deadline_ns, self.ckpt_shares[slot][0])
        self.t_admit[i], self.n_in_service_at_admit[i] = self.now, nsa
        self._push(job, 0.0)

    def _push(self, job: _Job, p_now: float) -> None:
        """Queue the job from share p_now of its solo time to its next target share."""
        key = self.served_solo_s[job.slot] + (job.next_share - p_now) * job.tau
        heapq.heappush(self.heaps[job.slot], (key, self.seq, job))
        self.seq += 1

    def _job_event(self, slot: int) -> None:
        """A job reached its target: the next segment, its head, or the end."""
        job = heapq.heappop(self.heaps[slot])[2]
        if job.event_kind == 1:
            self._finish(job)
            return
        fr, k = self.ckpt_shares[slot], job.ckpt_index
        job.t_ck.append(self.now)
        if self.now <= job.deadline_ns and k < len(fr) - 1:  # on time and not the last checkpoint
            job.ckpt_index, job.next_share = k + 1, fr[k + 1]
            self._push(job, fr[k])
            return
        info = self.infos[slot]
        job.reached, job.outcome = truncation_outcome(info.ckpts, job.t_ck, job.deadline_ns)
        if job.outcome == "complete":
            rest = 1.0 - fr[k]
        elif job.reached is None:
            rest = 0.0
        else:
            rest = info.head_frac
        if rest > _EPS_FRAC:  # the head runs after the decision
            job.event_kind, job.next_share = 1, fr[k] + rest
            self._push(job, fr[k])
        else:
            self._finish(job)

    def _finish(self, job: _Job) -> None:
        i = job.req_index
        self.n_running[job.slot] -= 1
        self.n_in_service -= 1
        self.outcomes[i], self.reached[i] = job.outcome, job.reached
        self.t_done_ns[i] = self.t_end[i] = self.now
        self.t_cks[i] = job.t_ck
        self.run_set_changed = True
        self._decide(self.core.done(self.reqs[i].req_id, self.now))

    def trace(self) -> list[dict[str, Any]]:
        """Return one row per request, in request order."""
        rows = []
        for i, q in enumerate(self.reqs):
            slot, r = self.run_slot[i], self.reached[i]
            run = None if slot is None else self.infos[slot]
            rows.append(
                {
                    "req_id": q.req_id,
                    "family": q.family,
                    "arrival_type_id": q.type_id,
                    "run_type_id": None if run is None else run.type_id,
                    "t_arrival_ns": q.t_arrival_ns,
                    "t_deadline_ns": q.t_deadline_ns,
                    "t_admit_ns": self.t_admit[i],
                    "t_end_ns": self.t_end[i],
                    "t_done_ns": self.t_done_ns[i],
                    "outcome": self.outcomes[i],
                    "reached": r,
                    "completion": 0.0 if run is None or r is None else completion(run.family, run.exit, r),
                    "n_in_service_at_admit": self.n_in_service_at_admit[i],
                    "queue_len_at_arrival": self.queue_len_at_arrival[i],
                    "ckpt": []
                    if run is None
                    else [[c, t] for c, t in zip(run.ckpts, self.t_cks[i], strict=False)],
                }
            )
        return rows
