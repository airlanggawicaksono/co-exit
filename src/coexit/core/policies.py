"""Exit policies: which queued requests to admit now and at which exit (CoExit and the baselines).

    make_policy(name, method, types, slowdown_model, families) -> ExitPolicy
    ExitPolicy.decide(view, lp) -> Decision (admitted, n_in_service_at_admit, run_type_ids, pause_ids)

| rule | Admit | Exit |
|---|---|---|
| target | the head of every family with no job in service, in queue order | target |
| floor | same | floor |
| greedy | same | target if now + tau(target) s(target, A + target) <= deadline, else floor |
| coexit | same, or WAIT | the option with the fewest late jobs in a fluid look-ahead (_predict_deadline_misses) |
| edgeserving | one job, only when no job runs: the family head with the smallest urgency S | target if now + tau(target) <= deadline, else floor |

A = the run types in service plus the admits of the same call; s = M1; tau = solo time at view.f_mhz (tau_stat).
coexit first makes the co-running decision: with >= 1 job in service it co-runs only when the predicted capacity of
A + final, sum of 1/s_t, is >= 1 + cap_margin (cap_margin -1 removes the check).

Limited preemption (preempt_llama_at_token, the dispatcher keeps the PreemptionState and passes it in):
    edgeserving_lp  a paused request does not count as in service; pause every running LLaMA request with a
                    deadline (not paused, no pause pending) while a non-LLaMA request with no deadline or
                    now < its deadline waits (read on the view after the admits).
    coexit_lp       a pending pause blocks every admit; while only an on-time LLaMA request L runs, the options add
                    PREEMPT: pause L at its next token boundary (never its last token), then r runs alone.

Points the legacy contract decided (exits.py:25-39), kept:
    - A WAIT keeps its family's turn: the requests of that family behind it are not candidates in the same call.
    - "WAIT if >= 1 job in service" counts the jobs admitted earlier in the same call.
    - Every queued family must have an exit menu (ContractError).
    - edgeserving needs a deadline with D > 0 on every queued request (ContractError); S values closer than 1e-9
      are a tie, broken by the earliest arrival.
    - served time of a running request = now - t_admit - paused_ns.

Ported from the legacy exp2/exits.py:108-394 of build 7cd1616 without greedy_gate and desired_f; the legacy
pause_ids(view after the admits) and its _pause_pick state are folded into decide(). The decisions are equal on
16000 views and 280 AdmissionCore sequences (tests/test_dod_c1_decisions.py).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from coexit.core.config import FamilyConfig, MethodConfig
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.request_types import ContractError, type_id
from coexit.core.scheduler_types import (
    Decision,
    DispatchView,
    InServiceReq,
    PreemptionState,
    QueuedReq,
    TypeInfo,
)

_NS = 1e9
_TIE_EPS = 1e-9  # edgeserving: S values closer than this are a tie
_TAU_STAT_INDEX = {"p50": 0, "mean": 1, "p95": 2}  # index into TypeInfo.tau[f]
_PREEMPTIBLE_FAMILY = "llama"  # the only family whose server pauses at a token boundary
_NO_PREEMPTION = PreemptionState()  # read only: nothing paused, nothing pending

# type_id, family, solo seconds left, deadline - now (s) or None
PredictedRequest = tuple[str, str, float, "float | None"]
CandidateDecision = "str | None | _PauseDecision"  # run type, None = WAIT, or _PauseDecision


@dataclass(frozen=True, slots=True)
class _PauseDecision:
    """coexit_lp option: pause the running LLaMA request req_id at its next token boundary; r then runs alone."""

    req_id: str


@dataclass(frozen=True, slots=True)
class _PredictionInputs:
    """Fixed inputs of one look-ahead: GPU level f_mhz, now, the queue head r and the other queued requests."""

    f_mhz: int
    now: int
    head: QueuedReq
    others: list[QueuedReq]


def make_policy(
    name: str,
    method: MethodConfig,
    types: Mapping[str, TypeInfo],
    slowdown_model: LinearSlowdownModel | None,
    families: Mapping[str, FamilyConfig],
) -> ExitPolicy:
    """Build the exit policy of one method.

    Args:
        name: Method name (a key of the config methods), kept as policy.name.
        method: The method config; method.rule selects the rule.
        types: Hot-path type infos by type_id (records.TypeTable.type_infos()).
        slowdown_model: The slowdown model. greedy and coexit need it; the other rules ignore it (None allowed).
        families: Family configs; floor_exit and target_exit of each family form its exit menu.

    Raises:
        ContractError: A shallow or final type of exit_types is not in types.
        ValueError: greedy or coexit without slowdown_model.
    """
    exit_types = {
        fam: (type_id(fam, cfg.shallow_exit), type_id(fam, cfg.final_exit)) for fam, cfg in families.items()
    }
    missing = sorted({t for pair in exit_types.values() for t in pair} - set(types))
    if missing:
        raise ContractError(f"exit menu: type(s) {missing} are not in the type table")
    if method.rule in ("greedy", "coexit") and slowdown_model is None:
        raise ValueError(f"rule {method.rule!r} needs the slowdown model M1")
    return ExitPolicy(name, method, types, slowdown_model, exit_types)


def _seconds_until(t_ns: int | None, now_ns: int) -> float | None:
    """Seconds from now to t_ns; None stays None (no deadline: never late)."""
    return None if t_ns is None else (t_ns - now_ns) / _NS


def _waited_and_relative_deadline(q: QueuedReq, now_ns: int) -> tuple[float, float]:
    """(seconds waited, relative deadline D in seconds) of a queued request (edgeserving)."""
    if q.t_deadline_ns is None:
        raise ContractError(f"edgeserving needs a deadline on every queued request; {q.req_id} has none")
    d = (q.t_deadline_ns - q.t_arrival_ns) / _NS
    if not d > 0:
        raise ContractError(f"edgeserving: {q.req_id} has a non-positive relative deadline {d}")
    return (now_ns - q.t_arrival_ns) / _NS, d


class ExitPolicy:
    """The admission and exit rule of one method. Between calls it keeps only a memo of M1 predictions."""

    def __init__(
        self,
        name: str,
        method: MethodConfig,
        types: Mapping[str, TypeInfo],
        slowdown_model: LinearSlowdownModel | None,
        exit_types: Mapping[str, tuple[str, str]],
    ) -> None:
        """Use make_policy; exit_types maps a family to its (shallow type, final type)."""
        self.name = name
        self.rule = method.rule
        self.uses_limited_preemption = bool(getattr(method, "limited_preemption", False))
        self.types = types
        self.slowdown_model = slowdown_model
        self.exit_types = dict(exit_types)
        stat = getattr(method, "tau_stat", None)
        self._stat = None if stat is None else _TAU_STAT_INDEX[stat]
        self._score_cap = getattr(method, "C", None)
        self._log_score_cap = None if self._score_cap is None else math.log(self._score_cap)
        self._margin_delta = getattr(method, "margin_delta", None)
        self._slowdown_memo: dict[tuple[str, tuple[str, ...], int], float] = {}

    def decide(self, view: DispatchView, lp: PreemptionState | None) -> Decision:
        """Return the admits in admit order, their run types and the LLaMA requests to pause.

        Args:
            view: The queue (arrival order, expired requests already dropped), the jobs in service and f_mhz.
            lp: The limited-preemption state of the dispatcher; None = nothing paused, nothing pending.

        Returns:
            Decision with expired = (); n_in_service_at_admit counts the jobs in service just before each admit.

        Raises:
            ContractError: A queued family has no exit menu, edgeserving finds a queued request without a positive
                relative deadline, or a type has no solo time at view.f_mhz.
        """
        lp = _NO_PREEMPTION if lp is None else lp
        for q in view.queue:
            if q.family not in self.exit_types:
                raise ContractError(
                    f"exit choice: family {q.family!r} has no exit menu ({sorted(self.exit_types)})"
                )
        pause = None
        if not view.queue:
            pairs = []
        elif self.rule == "edgeserving":
            pairs = self._edgeserving_decision(view, lp)
        else:
            pairs, pause = self._decide_queue_heads(view, lp)
        n_in_service = len(view.in_service)
        return Decision(
            admitted=tuple(rid for rid, _ in pairs),
            n_in_service_at_admit=tuple(range(n_in_service, n_in_service + len(pairs))),
            run_type_ids=tuple(run for _, run in pairs),
            pause_ids=self._requests_to_pause(view, lp, pairs, pause),
        )

    # ------------------------------------------------------------------------------------------------ helpers
    def _solo_latency(self, tid: str, f: int) -> float:
        try:
            return self.types[tid].tau[f][self._stat]
        except KeyError:
            raise ContractError(f"tau: no solo time for {tid!r} at {f} MHz") from None

    def _predicted_slowdown(self, tid: str, group: Sequence[str], f: int) -> float:
        key = (tid, tuple(sorted(group)), f)
        v = self._slowdown_memo.get(key)
        if v is None:
            v = self._slowdown_memo[key] = float(self.slowdown_model.predict(tid, key[1], f))
        return v

    def _corun_blocked(self, group: list[str], final: str, f: int) -> bool:
        """Co-running decision: True (WAIT) when >= 1 job runs and sum of 1/s_t over group + final < 1 + margin_delta."""
        if not group:
            return False
        group = [*group, final]
        return sum(1.0 / self._predicted_slowdown(t, group, f) for t in group) < 1.0 + self._margin_delta

    def _requests_to_pause(
        self, view: DispatchView, lp: PreemptionState, pairs: list[tuple[str, str]], pause: str | None
    ) -> tuple[str, ...]:
        """LLaMA requests to pause at the next token boundary, read on the view after the admits."""
        if not self.uses_limited_preemption:
            return ()
        if self.rule == "coexit":
            return () if pause is None else (pause,)
        now, taken = view.now_ns, {rid for rid, _ in pairs}
        waiting = [q for q in view.queue if q.req_id not in taken]
        if not any(
            q.family != _PREEMPTIBLE_FAMILY and (q.t_deadline_ns is None or now < q.t_deadline_ns)
            for q in waiting
        ):
            return ()
        by_id = {q.req_id: q for q in view.queue}
        jobs = [(x.req_id, x.family, x.t_deadline_ns) for x in view.in_service]
        jobs += [(rid, by_id[rid].family, by_id[rid].t_deadline_ns) for rid, _ in pairs]
        return tuple(
            rid
            for rid, fam, dl in jobs
            if fam == _PREEMPTIBLE_FAMILY
            and dl is not None
            and rid not in lp.paused
            and rid not in lp.pause_pending
        )

    # ------------------------------------------------------------------------------------------------ per family
    def _decide_queue_heads(
        self, view: DispatchView, lp: PreemptionState
    ) -> tuple[list[tuple[str, str]], str | None]:
        """target, floor, greedy, coexit: one candidate per family, in queue order. -> (pairs, request to pause)."""
        if self.uses_limited_preemption and any(x.req_id in lp.pause_pending for x in view.in_service):
            return [], None  # coexit_lp: a pending pause -> no admit until the tick
        busy_dnns = {x.family for x in view.in_service}  # a paused request keeps its family busy
        running_types = [x.type_id for x in view.in_service]  # run types in service, incl. this call's admits
        admitted: list[tuple[QueuedReq, str]] = []
        for r in view.queue:
            if r.family in busy_dnns:
                continue
            busy_dnns.add(r.family)  # an admit makes it busy; a WAIT keeps the family's turn
            pick = self._decide_head(view, lp, r, running_types, admitted)
            if isinstance(pick, _PauseDecision):  # pause L; r keeps its turn and later candidates WAIT
                return [(q.req_id, t) for q, t in admitted], pick.req_id
            if pick is not None:
                admitted.append((r, pick))
                running_types.append(pick)
        return [(q.req_id, t) for q, t in admitted], None

    def _decide_head(
        self,
        view: DispatchView,
        lp: PreemptionState,
        r: QueuedReq,
        running_types: list[str],
        admitted: list[tuple[QueuedReq, str]],
    ) -> CandidateDecision:
        """Run type of the candidate r, None for WAIT, or _PauseDecision (coexit_lp)."""
        shallow, final = self.exit_types[r.family]
        if self.rule == "target":
            return final
        if self.rule == "floor":
            return shallow
        if self.rule == "greedy":
            f = view.f_mhz
            done = (
                view.now_ns
                + self._solo_latency(final, f)
                * self._predicted_slowdown(final, [*running_types, final], f)
                * _NS
            )
            return final if r.t_deadline_ns is None or done <= r.t_deadline_ns else shallow
        return self._coexit_decision(view, lp, r, admitted)

    # ------------------------------------------------------------------------------------------------ coexit
    def _coexit_decision(
        self, view: DispatchView, lp: PreemptionState, r: QueuedReq, admitted: list[tuple[QueuedReq, str]]
    ) -> CandidateDecision:
        """Options in this order, the first with the fewest late jobs wins.

        PREEMPT(final) if r is on time, co-run(final) if co-running is allowed and r is on time, PREEMPT(shallow),
        co-run(shallow) if co-running is allowed, WAIT if a job runs. PREEMPT exists only for coexit_lp, before any admit of
        the call, while only L runs (_pause_point). A paused request is not in A, the co-running decision or the running jobs, and is no
        job for WAIT; it waits in the look-ahead as held.
        """
        f, now = view.f_mhz, view.now_ns
        shallow, final = self.exit_types[r.family]
        live = [x for x in view.in_service if x.req_id not in lp.paused]
        a0 = [x.type_id for x in live]
        corun_allowed = not self._corun_blocked([*a0, *(t for _, t in admitted)], final, f)
        pause_point = (
            self._pause_point(f, now, live, a0, lp) if self.uses_limited_preemption and not admitted else None
        )
        if not corun_allowed and pause_point is None:
            return None  # co-running gains less than the margin: wait (serial)
        running = self._running_requests(view, lp, live, a0, admitted)
        held = self._paused_requests(view, lp)
        taken = {q.req_id for q, _ in admitted}
        look = _PredictionInputs(f, now, r, [q for q in view.queue if q is not r and q.req_id not in taken])
        options: list[tuple[int, CandidateDecision]] = []
        if pause_point is not None:  # PREEMPT: on [0, d] only L runs, then L is held and r starts
            d, w_after, job = pause_point
            held_cut = [*held, (job.type_id, job.family, w_after, _seconds_until(job.t_deadline_ns, now))]
            stop = _PauseDecision(job.req_id)
            late, r_on_time = self._predict_deadline_misses(look, [], final, held_cut, d)
            if r_on_time:
                options.append((late, stop))
        if corun_allowed:
            late, r_on_time = self._predict_deadline_misses(look, running, final, held, 0.0)
            if r_on_time:
                options.append((late, final))
        if pause_point is not None:
            options.append((self._predict_deadline_misses(look, [], shallow, held_cut, d)[0], stop))
        if corun_allowed:
            options.append((self._predict_deadline_misses(look, running, shallow, held, 0.0)[0], shallow))
        if running:
            options.append((self._predict_deadline_misses(look, running, None, held, 0.0)[0], None))
        best = min(n for n, _ in options)
        return next(o for n, o in options if n == best)

    def _running_requests(
        self,
        view: DispatchView,
        lp: PreemptionState,
        live: list[InServiceReq],
        a0: list[str],
        admitted: list[tuple[QueuedReq, str]],
    ) -> list[PredictedRequest]:
        """The live jobs (solo seconds left = tau - served / s(A0)) and the admits of this call (tau)."""
        f, now = view.f_mhz, view.now_ns
        out = []
        for x in live:
            served = (now - x.t_admit_ns - lp.paused_ns.get(x.req_id, 0)) / _NS
            left = self._solo_latency(x.type_id, f) - served / self._predicted_slowdown(x.type_id, a0, f)
            out.append((x.type_id, x.family, max(0.0, left), _seconds_until(x.t_deadline_ns, now)))
        out += [
            (t, q.family, self._solo_latency(t, f), _seconds_until(q.t_deadline_ns, now)) for q, t in admitted
        ]
        return out

    def _paused_requests(self, view: DispatchView, lp: PreemptionState) -> list[PredictedRequest]:
        """The paused jobs; solo seconds left = tau (1 - ckpt_frac of the paused token)."""
        f, now = view.f_mhz, view.now_ns
        return [
            (
                x.type_id,
                x.family,
                self._solo_latency(x.type_id, f)
                * (1.0 - self.types[x.type_id].ckpt_frac[lp.paused[x.req_id]]),
                _seconds_until(x.t_deadline_ns, now),
            )
            for x in view.in_service
            if x.req_id in lp.paused
        ]

    def _pause_point(
        self, f: int, now: int, live: list[InServiceReq], a0: list[str], lp: PreemptionState
    ) -> tuple[float, float, InServiceReq] | None:
        """coexit_lp, only L runs: (d, w_after, L) or None.

        L = the one running request, LLaMA, with a deadline and now < its deadline. served_L = (now - t_admit -
        paused_ns[L]) / s_L(A0), p = served_L / tau_L, c* = the first checkpoint with ckpt_frac > p, which must not
        be the last token. d = (frac[c*] - p) tau_L s_L(A0) seconds to the boundary; w_after = tau_L (1 - frac[c*])
        solo seconds left after the pause.
        """
        if len(live) != 1:
            return None
        job = live[0]
        if job.family != _PREEMPTIBLE_FAMILY or job.t_deadline_ns is None or now >= job.t_deadline_ns:
            return None
        info = self.types[job.type_id]
        tau, s = self._solo_latency(job.type_id, f), self._predicted_slowdown(job.type_id, a0, f)
        p = (now - job.t_admit_ns - lp.paused_ns.get(job.req_id, 0)) / _NS / s / tau
        c = next((c for c in info.ckpts if info.ckpt_frac[c] > p), None)
        if c is None or c == info.ckpts[-1]:
            return None  # L is at its last token: the server will not pause it
        frac = info.ckpt_frac[c]
        return (frac - p) * tau * s, tau * (1.0 - frac), job

    # ------------------------------------------------------------------------------------------------ look-ahead
    def _predict_deadline_misses(
        self,
        look: _PredictionInputs,
        running: list[PredictedRequest],
        head_type: str | None,
        held: list[PredictedRequest],
        pause_delay_s: float,
    ) -> tuple[int, bool | None]:
        """Deterministic fluid look-ahead with no future arrivals. -> (number of late jobs, r on time).

        head_type None = WAIT: r heads its family queue and the family is blocked until the first completion. Every
        other queued request starts at its shallow exit at the first instant its family has no active job. held =
        paused jobs: they do not advance, keep their family busy and resume when no job is active (after the free
        families start). pause_delay_s (PREEMPT) = the time L pauses: r and the queued requests start at pause_delay_s, L is held.
        """
        r = look.head
        active = [[tid, fam, w, dl, False] for tid, fam, w, dl in running]
        paused = [[tid, fam, w, dl, False] for tid, fam, w, dl in held]
        blocked = None
        if head_type is None:
            blocked, waiting = r.family, [r, *look.others]
        else:
            active.append(
                [
                    head_type,
                    r.family,
                    self._solo_latency(head_type, look.f_mhz),
                    _seconds_until(r.t_deadline_ns, look.now),
                    True,
                ]
            )
            waiting = look.others
        pending: dict[str, deque[QueuedReq]] = {}  # family -> FIFO of queued requests (r first when it waits)
        for q in waiting:
            pending.setdefault(q.family, deque()).append(q)
        n_misses, r_on_time, t = 0, None, pause_delay_s
        self._start_idle_queue_heads(look, active, paused, pending, blocked)
        while active:
            t, active, late, r_late = self._advance_to_next_finish(active, look.f_mhz, t)
            n_misses += late
            if r_late is not None:
                r_on_time = not r_late
            self._start_idle_queue_heads(look, active, paused, pending, None)
        if any(pending.values()):
            raise RuntimeError("coexit rollout stalled with queued requests left")
        return n_misses, r_on_time

    def _advance_to_next_finish(
        self, active: list[list], f: int, t: float
    ) -> tuple[float, list[list], int, bool | None]:
        """Run the active jobs to the first completion. -> (t, jobs left, late completions, r late or None)."""
        group = [j[0] for j in active]
        s = [self._predicted_slowdown(j[0], group, f) for j in active]
        finish = [j[2] * sj for j, sj in zip(active, s, strict=True)]
        dt = min(finish)
        t += dt
        still, n_misses, r_late = [], 0, None
        for j, sj, fin in zip(active, s, finish, strict=True):
            _, _, w, dl, is_r = j
            if fin <= dt:
                late = dl is not None and t > dl
                n_misses += late
                if is_r:
                    r_late = late
            else:
                j[2] = w - dt / sj
                still.append(j)
        return t, still, n_misses, r_late

    def _start_idle_queue_heads(
        self,
        look: _PredictionInputs,
        active: list[list],
        held: list[list],
        pending: dict[str, deque],
        blocked: str | None,
    ) -> None:
        """Start the head of every free family at its shallow exit, by head arrival; resume held jobs when idle."""
        busy = {j[1] for j in active} | {j[1] for j in held}
        free = [fam for fam, fifo in pending.items() if fifo and fam not in busy and fam != blocked]
        for fam in sorted(free, key=lambda fam: pending[fam][0].t_arrival_ns):
            q = pending[fam].popleft()
            tid = self.exit_types[fam][0]
            active.append(
                [
                    tid,
                    fam,
                    self._solo_latency(tid, look.f_mhz),
                    _seconds_until(q.t_deadline_ns, look.now),
                    q is look.head,
                ]
            )
        if held and not active:  # a paused job resumes when no job is active
            active.extend(held)
            del held[:]

    # ------------------------------------------------------------------------------------------------ edgeserving
    def _edgeserving_decision(self, view: DispatchView, lp: PreemptionState) -> list[tuple[str, str]]:
        """One admit (k = 1), only when no unpaused job is in service.

        The head h of each family runs at e*(h) = final if now + tau(final) <= deadline(h), else shallow. Admit the
        head with the smallest S(h) = sum over the other queued r of min(exp((wait_r + tau_e*(h)) / D_r - 1), C);
        tie -> earliest arrival. edgeserving_lp: a paused request's family is not a candidate.
        """
        if any(x.req_id not in lp.paused for x in view.in_service):
            return []
        now, f = view.now_ns, view.f_mhz
        waits_and_deadlines = [_waited_and_relative_deadline(q, now) for q in view.queue]
        best, seen = None, {x.family for x in view.in_service}  # only paused jobs are left in service
        for h, r in enumerate(view.queue):
            if r.family in seen:
                continue
            seen.add(r.family)
            shallow, final = self.exit_types[r.family]
            e = final if now + self._solo_latency(final, f) * _NS <= r.t_deadline_ns else shallow
            key = (
                round(self._stability_score(waits_and_deadlines, h, self._solo_latency(e, f)) / _TIE_EPS),
                r.t_arrival_ns,
                h,
            )
            if best is None or key < best[0]:
                best = (key, r.req_id, e)
        return [] if best is None else [(best[1], best[2])]

    def _stability_score(self, waits_and_deadlines: list[tuple[float, float]], h: int, tau: float) -> float:
        """S(h): sum over j != h of min(exp((wait_j + tau) / D_j - 1), C)."""
        score = 0.0
        for j, (wait, d) in enumerate(waits_and_deadlines):
            if j != h:
                x = (wait + tau) / d - 1.0
                score += self._score_cap if x >= self._log_score_cap else math.exp(x)
        return score
