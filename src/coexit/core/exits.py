"""Exit policies: which queued requests to admit now and at which exit (CoExit and the baselines).

    make_policy(name, method, types, m1, families) -> ExitPolicy
    ExitPolicy.decide(view, lp) -> Decision (admitted, n_in_service_at_admit, run_type_ids, pause_ids)

| rule | Admit | Exit |
|---|---|---|
| target | the head of every family with no job in service, in queue order | target |
| floor | same | floor |
| greedy | same | target if now + tau(target) s(target, A + target) <= deadline, else floor |
| coexit | same, or WAIT | the option with the fewest late jobs in a fluid look-ahead (_rollout) |
| edgeserving | one job, only when no job runs: the family head with the smallest urgency S | target if now + tau(target) <= deadline, else floor |

A = the run types in service plus the admits of the same call; s = M1; tau = solo time at view.f_mhz (tau_stat).
coexit first applies the capacity gate: with >= 1 job in service it co-runs only when the predicted capacity of
A + target, sum of 1/s_t, is >= 1 + cap_margin (cap_margin -1 removes the gate).

Limited preemption (preempt_llama_at_token, the dispatcher keeps the LPState and passes it in):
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
from coexit.core.hot import Decision, DispatchView, InServiceReq, LPState, QueuedReq, TypeInfo
from coexit.core.ids import ContractError, type_id
from coexit.core.slowdown import M1

_NS = 1e9
_TIE_EPS = 1e-9  # edgeserving: S values closer than this are a tie
_STAT = {"p50": 0, "mean": 1, "p95": 2}  # index into TypeInfo.tau[f]
_LLAMA = "llama"  # the only family whose server pauses at a token boundary
_NO_LP = LPState()  # read only: nothing paused, nothing pending

Job = tuple[str, str, float, "float | None"]  # type_id, family, solo seconds left, deadline - now (s) or None
Pick = "str | None | _Preempt"  # run type, None = WAIT, or _Preempt


@dataclass(frozen=True, slots=True)
class _Preempt:
    """coexit_lp option: pause the running LLaMA request req_id at its next token boundary; r then runs alone."""

    req_id: str


@dataclass(frozen=True, slots=True)
class _Look:
    """Fixed inputs of one look-ahead: GPU level, now, the candidate r and the other queued requests."""

    f: int
    now: int
    r: QueuedReq
    others: list[QueuedReq]


def make_policy(
    name: str,
    method: MethodConfig,
    types: Mapping[str, TypeInfo],
    m1: M1 | None,
    families: Mapping[str, FamilyConfig],
) -> ExitPolicy:
    """Build the exit policy of one method.

    Args:
        name: Method name (a key of the config methods), kept as policy.name.
        method: The method config; method.rule selects the rule.
        types: Hot-path type infos by type_id (records.TypeTable.type_infos()).
        m1: The slowdown model. greedy and coexit need it; the other rules ignore it (None allowed).
        families: Family configs; floor_exit and target_exit of each family form its exit menu.

    Raises:
        ContractError: A floor or target type of the menu is not in types.
        ValueError: greedy or coexit without m1.
    """
    menu = {
        fam: (type_id(fam, cfg.floor_exit), type_id(fam, cfg.target_exit)) for fam, cfg in families.items()
    }
    missing = sorted({t for pair in menu.values() for t in pair} - set(types))
    if missing:
        raise ContractError(f"exit menu: type(s) {missing} are not in the type table")
    if method.rule in ("greedy", "coexit") and m1 is None:
        raise ValueError(f"rule {method.rule!r} needs the slowdown model M1")
    return ExitPolicy(name, method, types, m1, menu)


def _rel(t_ns: int | None, now_ns: int) -> float | None:
    """Seconds from now to t_ns; None stays None (no deadline: never late)."""
    return None if t_ns is None else (t_ns - now_ns) / _NS


def _wait_and_slack(q: QueuedReq, now_ns: int) -> tuple[float, float]:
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
        m1: M1 | None,
        menu: Mapping[str, tuple[str, str]],
    ) -> None:
        """Use make_policy; menu maps a family to its (floor type, target type)."""
        self.name = name
        self.rule = method.rule
        self.preempt = bool(getattr(method, "preempt_llama_at_token", False))
        self.types = types
        self.m1 = m1
        self.menu = dict(menu)
        stat = getattr(method, "tau_stat", None)
        self._stat = None if stat is None else _STAT[stat]
        self._clip = getattr(method, "C", None)
        self._log_clip = None if self._clip is None else math.log(self._clip)
        self._cap_margin = getattr(method, "cap_margin", None)
        self._s_memo: dict[tuple[str, tuple[str, ...], int], float] = {}

    def decide(self, view: DispatchView, lp: LPState | None) -> Decision:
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
        lp = _NO_LP if lp is None else lp
        for q in view.queue:
            if q.family not in self.menu:
                raise ContractError(
                    f"exit choice: family {q.family!r} has no exit menu ({sorted(self.menu)})"
                )
        pause = None
        if not view.queue:
            pairs = []
        elif self.rule == "edgeserving":
            pairs = self._edgeserving(view, lp)
        else:
            pairs, pause = self._per_family(view, lp)
        n0 = len(view.in_service)
        return Decision(
            admitted=tuple(rid for rid, _ in pairs),
            n_in_service_at_admit=tuple(range(n0, n0 + len(pairs))),
            run_type_ids=tuple(run for _, run in pairs),
            pause_ids=self._pause_ids(view, lp, pairs, pause),
        )

    # ------------------------------------------------------------------------------------------------ helpers
    def _tau(self, tid: str, f: int) -> float:
        try:
            return self.types[tid].tau[f][self._stat]
        except KeyError:
            raise ContractError(f"tau: no solo time for {tid!r} at {f} MHz") from None

    def _s(self, tid: str, group: Sequence[str], f: int) -> float:
        key = (tid, tuple(sorted(group)), f)
        v = self._s_memo.get(key)
        if v is None:
            v = self._s_memo[key] = float(self.m1.predict(tid, key[1], f))
        return v

    def _gate_waits(self, group: list[str], target: str, f: int) -> bool:
        """Capacity gate: True (WAIT) when >= 1 job runs and sum of 1/s_t over group + target < 1 + cap_margin."""
        if not group:
            return False
        group = [*group, target]
        return sum(1.0 / self._s(t, group, f) for t in group) < 1.0 + self._cap_margin

    def _pause_ids(
        self, view: DispatchView, lp: LPState, pairs: list[tuple[str, str]], pause: str | None
    ) -> tuple[str, ...]:
        """LLaMA requests to pause at the next token boundary, read on the view after the admits."""
        if not self.preempt:
            return ()
        if self.rule == "coexit":
            return () if pause is None else (pause,)
        now, taken = view.now_ns, {rid for rid, _ in pairs}
        waiting = [q for q in view.queue if q.req_id not in taken]
        if not any(
            q.family != _LLAMA and (q.t_deadline_ns is None or now < q.t_deadline_ns) for q in waiting
        ):
            return ()
        by_id = {q.req_id: q for q in view.queue}
        jobs = [(x.req_id, x.family, x.t_deadline_ns) for x in view.in_service]
        jobs += [(rid, by_id[rid].family, by_id[rid].t_deadline_ns) for rid, _ in pairs]
        return tuple(
            rid
            for rid, fam, dl in jobs
            if fam == _LLAMA and dl is not None and rid not in lp.paused and rid not in lp.pause_pending
        )

    # ------------------------------------------------------------------------------------------------ per family
    def _per_family(self, view: DispatchView, lp: LPState) -> tuple[list[tuple[str, str]], str | None]:
        """target, floor, greedy, coexit: one candidate per family, in queue order. -> (pairs, request to pause)."""
        if self.preempt and any(x.req_id in lp.pause_pending for x in view.in_service):
            return [], None  # coexit_lp: a pending pause -> no admit until the tick
        busy = {x.family for x in view.in_service}  # a paused request keeps its family busy
        run = [x.type_id for x in view.in_service]  # run types in service, incl. this call's admits
        admitted: list[tuple[QueuedReq, str]] = []
        for r in view.queue:
            if r.family in busy:
                continue
            busy.add(r.family)  # an admit makes it busy; a WAIT keeps the family's turn
            pick = self._pick(view, lp, r, run, admitted)
            if isinstance(pick, _Preempt):  # pause L; r keeps its turn and later candidates WAIT
                return [(q.req_id, t) for q, t in admitted], pick.req_id
            if pick is not None:
                admitted.append((r, pick))
                run.append(pick)
        return [(q.req_id, t) for q, t in admitted], None

    def _pick(
        self,
        view: DispatchView,
        lp: LPState,
        r: QueuedReq,
        run: list[str],
        admitted: list[tuple[QueuedReq, str]],
    ) -> Pick:
        """Run type of the candidate r, None for WAIT, or _Preempt (coexit_lp)."""
        floor, target = self.menu[r.family]
        if self.rule == "target":
            return target
        if self.rule == "floor":
            return floor
        if self.rule == "greedy":
            f = view.f_mhz
            done = view.now_ns + self._tau(target, f) * self._s(target, [*run, target], f) * _NS
            return target if r.t_deadline_ns is None or done <= r.t_deadline_ns else floor
        return self._coexit(view, lp, r, admitted)

    # ------------------------------------------------------------------------------------------------ coexit
    def _coexit(
        self, view: DispatchView, lp: LPState, r: QueuedReq, admitted: list[tuple[QueuedReq, str]]
    ) -> Pick:
        """Options in this order, the first with the fewest late jobs wins.

        PREEMPT(target) if r is on time, co-run(target) if the gate passes and r is on time, PREEMPT(floor),
        co-run(floor) if the gate passes, WAIT if a job runs. PREEMPT exists only for coexit_lp, before any admit of
        the call, while only L runs (_lp_cut). A paused request is not in A, the gate or the running jobs, and is no
        job for WAIT; it waits in the look-ahead as held.
        """
        f, now = view.f_mhz, view.now_ns
        floor, target = self.menu[r.family]
        live = [x for x in view.in_service if x.req_id not in lp.paused]
        a0 = [x.type_id for x in live]
        gate = not self._gate_waits([*a0, *(t for _, t in admitted)], target, f)
        cut = self._lp_cut(f, now, live, a0, lp) if self.preempt and not admitted else None
        if not gate and cut is None:
            return None  # co-running gains less than the margin: wait (serial)
        running = self._running(view, lp, live, a0, admitted)
        held = self._held(view, lp)
        taken = {q.req_id for q, _ in admitted}
        look = _Look(f, now, r, [q for q in view.queue if q is not r and q.req_id not in taken])
        options: list[tuple[int, Pick]] = []
        if cut is not None:  # PREEMPT: on [0, d] only L runs, then L is held and r starts
            d, w_after, job = cut
            held_cut = [*held, (job.type_id, job.family, w_after, _rel(job.t_deadline_ns, now))]
            stop = _Preempt(job.req_id)
            late, r_on_time = self._rollout(look, [], target, held_cut, d)
            if r_on_time:
                options.append((late, stop))
        if gate:
            late, r_on_time = self._rollout(look, running, target, held, 0.0)
            if r_on_time:
                options.append((late, target))
        if cut is not None:
            options.append((self._rollout(look, [], floor, held_cut, d)[0], stop))
        if gate:
            options.append((self._rollout(look, running, floor, held, 0.0)[0], floor))
        if running:
            options.append((self._rollout(look, running, None, held, 0.0)[0], None))
        best = min(n for n, _ in options)
        return next(o for n, o in options if n == best)

    def _running(
        self,
        view: DispatchView,
        lp: LPState,
        live: list[InServiceReq],
        a0: list[str],
        admitted: list[tuple[QueuedReq, str]],
    ) -> list[Job]:
        """The live jobs (solo seconds left = tau - served / s(A0)) and the admits of this call (tau)."""
        f, now = view.f_mhz, view.now_ns
        out = []
        for x in live:
            served = (now - x.t_admit_ns - lp.paused_ns.get(x.req_id, 0)) / _NS
            left = self._tau(x.type_id, f) - served / self._s(x.type_id, a0, f)
            out.append((x.type_id, x.family, max(0.0, left), _rel(x.t_deadline_ns, now)))
        out += [(t, q.family, self._tau(t, f), _rel(q.t_deadline_ns, now)) for q, t in admitted]
        return out

    def _held(self, view: DispatchView, lp: LPState) -> list[Job]:
        """The paused jobs; solo seconds left = tau (1 - ckpt_frac of the paused token)."""
        f, now = view.f_mhz, view.now_ns
        return [
            (
                x.type_id,
                x.family,
                self._tau(x.type_id, f) * (1.0 - self.types[x.type_id].ckpt_frac[lp.paused[x.req_id]]),
                _rel(x.t_deadline_ns, now),
            )
            for x in view.in_service
            if x.req_id in lp.paused
        ]

    def _lp_cut(
        self, f: int, now: int, live: list[InServiceReq], a0: list[str], lp: LPState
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
        if job.family != _LLAMA or job.t_deadline_ns is None or now >= job.t_deadline_ns:
            return None
        info = self.types[job.type_id]
        tau, s = self._tau(job.type_id, f), self._s(job.type_id, a0, f)
        p = (now - job.t_admit_ns - lp.paused_ns.get(job.req_id, 0)) / _NS / s / tau
        c = next((c for c in info.ckpts if info.ckpt_frac[c] > p), None)
        if c is None or c == info.ckpts[-1]:
            return None  # L is at its last token: the server will not pause it
        frac = info.ckpt_frac[c]
        return (frac - p) * tau * s, tau * (1.0 - frac), job

    # ------------------------------------------------------------------------------------------------ look-ahead
    def _rollout(
        self, look: _Look, running: list[Job], r_type: str | None, held: list[Job], t0: float
    ) -> tuple[int, bool | None]:
        """Deterministic fluid look-ahead with no future arrivals. -> (number of late jobs, r on time).

        r_type None = WAIT: r heads its family queue and the family is blocked until the first completion. Every
        other queued request starts at its floor exit at the first instant its family has no active job. held =
        paused jobs: they do not advance, keep their family busy and resume when no job is active (after the free
        families start). t0 (PREEMPT) = the time L pauses: r and the queued requests start at t0, L is held.
        """
        r = look.r
        active = [[tid, fam, w, dl, False] for tid, fam, w, dl in running]
        paused = [[tid, fam, w, dl, False] for tid, fam, w, dl in held]
        blocked = None
        if r_type is None:
            blocked, waiting = r.family, [r, *look.others]
        else:
            active.append(
                [r_type, r.family, self._tau(r_type, look.f), _rel(r.t_deadline_ns, look.now), True]
            )
            waiting = look.others
        pending: dict[str, deque[QueuedReq]] = {}  # family -> FIFO of queued requests (r first when it waits)
        for q in waiting:
            pending.setdefault(q.family, deque()).append(q)
        n_late, r_on_time, t = 0, None, t0
        self._start_free(look, active, paused, pending, blocked)
        while active:
            t, active, late, r_late = self._advance(active, look.f, t)
            n_late += late
            if r_late is not None:
                r_on_time = not r_late
            self._start_free(look, active, paused, pending, None)
        if any(pending.values()):
            raise RuntimeError("coexit rollout stalled with queued requests left")
        return n_late, r_on_time

    def _advance(self, active: list[list], f: int, t: float) -> tuple[float, list[list], int, bool | None]:
        """Run the active jobs to the first completion. -> (t, jobs left, late completions, r late or None)."""
        group = [j[0] for j in active]
        s = [self._s(j[0], group, f) for j in active]
        finish = [j[2] * sj for j, sj in zip(active, s, strict=True)]
        dt = min(finish)
        t += dt
        still, n_late, r_late = [], 0, None
        for j, sj, fin in zip(active, s, finish, strict=True):
            _, _, w, dl, is_r = j
            if fin <= dt:
                late = dl is not None and t > dl
                n_late += late
                if is_r:
                    r_late = late
            else:
                j[2] = w - dt / sj
                still.append(j)
        return t, still, n_late, r_late

    def _start_free(
        self,
        look: _Look,
        active: list[list],
        held: list[list],
        pending: dict[str, deque],
        blocked: str | None,
    ) -> None:
        """Start the head of every free family at its floor exit, by head arrival; resume held jobs when idle."""
        busy = {j[1] for j in active} | {j[1] for j in held}
        free = [fam for fam, fifo in pending.items() if fifo and fam not in busy and fam != blocked]
        for fam in sorted(free, key=lambda fam: pending[fam][0].t_arrival_ns):
            q = pending[fam].popleft()
            tid = self.menu[fam][0]
            active.append([tid, fam, self._tau(tid, look.f), _rel(q.t_deadline_ns, look.now), q is look.r])
        if held and not active:  # a paused job resumes when no job is active
            active.extend(held)
            del held[:]

    # ------------------------------------------------------------------------------------------------ edgeserving
    def _edgeserving(self, view: DispatchView, lp: LPState) -> list[tuple[str, str]]:
        """One admit (k = 1), only when no unpaused job is in service.

        The head h of each family runs at e*(h) = target if now + tau(target) <= deadline(h), else floor. Admit the
        head with the smallest S(h) = sum over the other queued r of min(exp((wait_r + tau_e*(h)) / D_r - 1), C);
        tie -> earliest arrival. edgeserving_lp: a paused request's family is not a candidate.
        """
        if any(x.req_id not in lp.paused for x in view.in_service):
            return []
        now, f = view.now_ns, view.f_mhz
        info = [_wait_and_slack(q, now) for q in view.queue]
        best, seen = None, {x.family for x in view.in_service}  # only paused jobs are left in service
        for h, r in enumerate(view.queue):
            if r.family in seen:
                continue
            seen.add(r.family)
            floor, target = self.menu[r.family]
            e = target if now + self._tau(target, f) * _NS <= r.t_deadline_ns else floor
            key = (round(self._urgency(info, h, self._tau(e, f)) / _TIE_EPS), r.t_arrival_ns, h)
            if best is None or key < best[0]:
                best = (key, r.req_id, e)
        return [] if best is None else [(best[1], best[2])]

    def _urgency(self, info: list[tuple[float, float]], h: int, tau: float) -> float:
        """S(h): sum over j != h of min(exp((wait_j + tau) / D_j - 1), C)."""
        score = 0.0
        for j, (wait, d) in enumerate(info):
            if j != h:
                x = (wait + tau) / d - 1.0
                score += self._clip if x >= self._log_clip else math.exp(x)
        return score
