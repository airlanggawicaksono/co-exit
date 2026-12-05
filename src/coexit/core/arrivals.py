"""Open-loop arrival schedules, family deadlines and the arrival rate of an offered load.

Ported without change from the legacy build 7cd1616: exp2/arrivals.py:16-70 (schedule), contracts.py:1150-1171
(with_family_deadlines, rate_for_load) and serve/dispatcher.py:544-545 (absolute times).

    schedule(workload, n, seed)          -> [Arrival]     times relative to the condition start t0
    queued_requests(families, arrivals, t0_ns) -> [QueuedReq]   absolute times, deadline = arrival + family deadline
    rate_for_load(rho, workload, types, f_mhz) -> rate_per_s    rho / sum_j p_j tau_j(f).mean, f = f_mhz or f_max

Draw order from one PCG64(seed) generator: n inter-arrival gaps first, then n independent type indices.

| arrival | gaps |
|---|---|
| poisson | exponential, mean 1 / rate_per_s |
| gamma | shape 1 / cv_a**2, scale mean * cv_a**2 (mean gap 1 / rate_per_s, coefficient of variation cv_a) |
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from coexit.core.records import TypeTable, Workload
from coexit.core.request_types import ContractError, parse_type_id
from coexit.core.scheduler_types import QueuedReq

_NS = 1e9


@dataclass(frozen=True, slots=True)
class Arrival:
    """One scheduled request. t_arrival_ns is relative to the condition start t0."""

    req_id: str
    type_id: str
    t_arrival_ns: int


def schedule(workload: Workload, n: int, seed: int) -> list[Arrival]:
    """Return the seeded open-loop schedule of n requests, in arrival order.

    Args:
        workload: Types, probabilities (draw order = list order), arrival process, cv_a and rate_per_s.
        n: Number of requests; 0 gives [].
        seed: Seed of the PCG64 generator (the same seed gives the same schedule for every method).

    Raises:
        ValueError: n < 0.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0:
        return []
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    mean = 1.0 / workload.rate_per_s
    if workload.arrival == "poisson":
        gaps = rng.exponential(mean, n)
    else:
        cv = workload.cv_a
        gaps = rng.gamma(1.0 / cv**2, mean * cv**2, n)
    t_ns = np.rint(np.cumsum(gaps) * _NS).astype(np.int64).tolist()
    probs = np.asarray(workload.probs, dtype=float)
    picks = rng.choice(len(workload.types), size=n, p=probs / probs.sum()).tolist()
    return [
        Arrival(f"r{i + 1:06d}", workload.types[j], t)
        for i, (t, j) in enumerate(zip(t_ns, picks, strict=True))
    ]


def queued_requests(
    families: Mapping[str, float], arrivals: Sequence[Arrival], t0_ns: int
) -> list[QueuedReq]:
    """Return the queued requests of a schedule with absolute times and family deadlines.

    t_arrival_ns = t0_ns + the schedule time; t_deadline_ns = t_arrival_ns + round(families[family] * 1e9).

    Args:
        families: Relative deadline in seconds per family (OpenCondition.deadlines_s, already scaled).
        arrivals: The schedule.
        t0_ns: Condition start (monotonic ns); 0 keeps the schedule times.

    Raises:
        ContractError: A request family has no deadline.
    """
    d_ns = {fam: round(s * _NS) for fam, s in families.items()}
    out = []
    for a in arrivals:
        fam = parse_type_id(a.type_id)[0]
        if fam not in d_ns:
            raise ContractError(f"queued_requests: no deadline for family {fam!r} (have {sorted(d_ns)})")
        t = t0_ns + a.t_arrival_ns
        out.append(QueuedReq(a.req_id, a.type_id, fam, t, t + d_ns[fam]))
    return out


def rate_for_load(
    rho: float, workload: Workload | Mapping[str, Any], types: TypeTable, f_mhz: int | None = None
) -> float:
    """Return the arrival rate (1/s) that offers load rho: rho / sum_j p_j tau_j(f).mean (never the p50).

    Args:
        rho: Offered load, > 0.
        workload: A Workload or a dict with "types" and "probs" (the rate is not known yet).
        types: The type table; tau is the solo mean at level f.
        f_mhz: Level f of tau; None = types.f_max_mhz (the paper rule, the same float operations as before the
            argument existed).

    Raises:
        ContractError: rho is not a positive finite number, a type is unknown or has no solo time at f, or the
            mean service is not > 0.
    """
    if isinstance(rho, bool) or not isinstance(rho, (int, float)) or not (math.isfinite(rho) and rho > 0):
        raise ContractError(f"rho: must be > 0, got {rho!r}")
    ids = workload["types"] if isinstance(workload, Mapping) else workload.types
    probs = workload["probs"] if isinstance(workload, Mapping) else workload.probs
    specs = {t.type_id: t for t in types.types}
    unknown = [tid for tid in ids if tid not in specs]
    if unknown:
        raise ContractError(f"rate_for_load: unknown type_id(s) {unknown}")
    f = types.f_max_mhz if f_mhz is None else f_mhz
    untimed = [tid for tid in ids if f not in specs[tid].tau_s]
    if untimed:
        raise ContractError(f"rate_for_load: type_id(s) {untimed} have no solo time at {f} MHz")
    mean_service = sum(p * specs[tid].tau_s[f].mean for tid, p in zip(ids, probs, strict=True))
    if not mean_service > 0:
        raise ContractError("rate_for_load: mean service time is not positive")
    return rho / mean_service
