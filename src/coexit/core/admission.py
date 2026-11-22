"""AdmissionCore: the one place that turns dispatch events into policy views and Decisions.

    AdmissionCore(policy, f_mhz, lp)   .arrive(request, now_ns) / .done(req_id, now_ns) / .tick(now_ns) -> Decision
                                       .view(now_ns) -> DispatchView

Per event: apply the event, drop the queued requests with now_ns >= t_deadline_ns (Decision.expired, queue
order; the caller records them as expired_in_queue at their deadline), then policy.decide(view, lp). The core
works on copies and commits only after the policy returned, so a raising policy leaves it unchanged. tick()
decides again without a new event (the dispatcher calls it after the server confirms a pause).

The dispatcher owns the PreemptionState (paused, pause_pending, paused_ns) and passes the same object here; the core
hands it to the policy on every call. Not thread safe: the caller serialises the events.
Ported from the legacy exp2/policies.py:221-304 of build 7cd1616 without desired_f and the commanded level.
"""

from __future__ import annotations

import dataclasses

from coexit.core.policies import ExitPolicy
from coexit.core.request_types import parse_type_id
from coexit.core.scheduler_types import Decision, DispatchView, InServiceReq, PreemptionState, QueuedReq


class AdmissionCore:
    """Queue and in-service state of one condition; every event returns the Decision of the policy."""

    def __init__(self, policy: ExitPolicy, f_mhz: int, lp: PreemptionState | None) -> None:
        """Start with an empty queue and nothing in service.

        Args:
            policy: The exit policy of the condition's method.
            f_mhz: The pinned GPU level of the condition; every view carries it.
            lp: The dispatcher's limited-preemption state; given exactly when policy.uses_limited_preemption.

        Raises:
            ValueError: lp is given for a policy without preemption, or missing for one with it.
        """
        if (lp is not None) != policy.uses_limited_preemption:
            raise ValueError(f"{policy.name}: pass a PreemptionState exactly when the policy preempts")
        self.policy = policy
        self.f_mhz = f_mhz
        self.lp = lp
        self._queue: list[QueuedReq] = []  # arrival order
        self._in_service: dict[str, InServiceReq] = {}
        self._known_req_ids: set[str] = set()  # req_id of every queued or in-service request
        # earliest t_deadline_ns in the queue (None: no queued deadline)
        self._earliest_deadline_ns: int | None = None

    def view(self, now_ns: int) -> DispatchView:
        """Return the current state as a policy view at now_ns (expired requests not dropped)."""
        return DispatchView(now_ns, tuple(self._queue), tuple(self._in_service.values()), self.f_mhz)

    def arrive(self, request: QueuedReq, now_ns: int) -> Decision:
        """Queue a new request and decide.

        Raises:
            ValueError: The req_id is already queued or in service.
        """
        if request.req_id in self._known_req_ids:
            raise ValueError(f"duplicate req_id {request.req_id!r}")
        earliest_deadline_ns = self._earliest_deadline_ns
        if request.t_deadline_ns is not None and (
            earliest_deadline_ns is None or request.t_deadline_ns < earliest_deadline_ns
        ):
            earliest_deadline_ns = request.t_deadline_ns
        dec = self._step([*self._queue, request], dict(self._in_service), earliest_deadline_ns, now_ns)
        self._known_req_ids.add(request.req_id)
        self._known_req_ids.difference_update(dec.expired)
        return dec

    def done(self, req_id: str, now_ns: int) -> Decision:
        """Release a finished request and decide.

        Raises:
            KeyError: req_id is not in service.
        """
        if req_id not in self._in_service:
            raise KeyError(f"done() for {req_id!r}, which is not in service")
        in_service = dict(self._in_service)
        del in_service[req_id]
        dec = self._step(list(self._queue), in_service, self._earliest_deadline_ns, now_ns)
        self._known_req_ids.discard(req_id)
        self._known_req_ids.difference_update(dec.expired)
        return dec

    def tick(self, now_ns: int) -> Decision:
        """Drop the expired requests and decide again without a new event."""
        dec = self._step(list(self._queue), dict(self._in_service), self._earliest_deadline_ns, now_ns)
        self._known_req_ids.difference_update(dec.expired)
        return dec

    def _step(
        self,
        queue: list[QueuedReq],
        in_service: dict[str, InServiceReq],
        earliest_deadline_ns: int | None,
        now_ns: int,
    ) -> Decision:
        """Decide on copies, then commit."""
        expired: tuple[str, ...] = ()
        if earliest_deadline_ns is not None and now_ns >= earliest_deadline_ns:
            expired = tuple(
                r.req_id for r in queue if r.t_deadline_ns is not None and now_ns >= r.t_deadline_ns
            )
            gone = set(expired)
            queue = [r for r in queue if r.req_id not in gone]
        view = DispatchView(now_ns, tuple(queue), tuple(in_service.values()), self.f_mhz)
        dec = self.policy.decide(view, self.lp)
        if dec.admitted:
            queue = _admit(dec, queue, in_service, now_ns)
        if expired or dec.admitted:
            earliest_deadline_ns = min(
                (r.t_deadline_ns for r in queue if r.t_deadline_ns is not None), default=None
            )
        self._queue, self._in_service, self._earliest_deadline_ns = queue, in_service, earliest_deadline_ns
        return dataclasses.replace(dec, expired=expired)


def _admit(
    dec: Decision, queue: list[QueuedReq], in_service: dict[str, InServiceReq], now_ns: int
) -> list[QueuedReq]:
    """Put the admits in service (run type, t_admit = now) and return the queue without them."""
    by_id = {r.req_id: r for r in queue}
    for rid, run in zip(dec.admitted, dec.run_type_ids, strict=True):
        r = by_id.get(rid)
        if r is None or rid in in_service:
            raise RuntimeError(f"policy admitted {rid!r}, which is not a queued request (or admitted twice)")
        if parse_type_id(run)[0] != r.family:
            raise RuntimeError(f"policy runs {rid!r} ({r.family}) as {run!r}, a type of another family")
        in_service[rid] = InServiceReq(rid, run, r.family, now_ns, r.t_deadline_ns)
    taken = set(dec.admitted)
    return [r for r in queue if r.req_id not in taken]
