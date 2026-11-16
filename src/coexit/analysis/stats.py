"""Statistical tests of the paper numbers: MAPE, Holm, Spearman and the three legacy Student-t p values.

Laptop side (Python 3.13, numpy, no scipy). Phase 1 ports every legacy implementation verbatim (PLAN_v1 sec. 4g):
the same float operations in the same order, so each result is bitwise equal to the script that printed the
paper number. Phase 2 replaces the three p values by one (PLAN_v1 sec. 4h).

| Function | Legacy source | Method |
|---|---|---|
| mape | exp2/stats.py:52-59 (dfb57f0) | mean(abs(pred - meas) / abs(meas)) * 100, numpy |
| holm | exp2/stats.py:283-295 (= a1_stats.py:128-135, dl_stats.py:98-102) | step-down, running max, cap 1 |
| holm_thresholds | a1_stats.py:138-144 | alpha / (m - rank), rank = position in ascending p (stable) |
| spearman | exp2/stats.py:298-323 | Pearson (np.corrcoef) on average ranks; None when n < 2 or constant |
| p_two_sided_a1 | idea r1/a1_stats.py:49-93 | I_{df/(df+t^2)}(df/2, 1/2), NR betacf, tol 1e-15, 399 iterations, raises |
| t_table_a1 | a1_stats.py:96-118 | {df: round(t, 4)} for df 1..29, t by 200 bisection steps on p_two_sided_a1 |
| summ_a1 | a1_stats.py:180-188 | n, numpy mean, half-width t_table_a1(0.05)[n - 1] * std(ddof 1) / sqrt(n) |
| paired_a1 | a1_stats.py:191-209 | paired t on the shared seeds: mean, sd, se, t, p_two_sided_a1, 95 % and 90 % CI |
| p_one_sided_dl | idea r1/dl_stats.py:12-44 | betai with log(1 - x), betacf tol 3e-12, 299 iterations, no raise |
| p_two_sided_rd7 | RESULTS_RUN3_PROVENANCE.md:820-826, :840 | 2 * (1 - CDF), CDF by Simpson's rule, 20000 steps |

The interval helpers (p_nearest_rank, mean_ci, paired_diff_ci, T975) live in coexit.core.stats, because the
simulator runner needs them too. p_two_sided_rd7 sums with the built-in sum, which is compensated on Python 3.12
and later, so it equals rd7 only when both run on the same side of 3.12.
"""

from __future__ import annotations

import functools
import math
import types
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from coexit.core.stats import finite_floats

_TINY = 1e-300
ALPHA = 0.05
"""Significance level of the Holm tests (a1_stats.py:27)."""


def mape(pred: Sequence[float], meas: Sequence[float]) -> float:
    """Return mean(|pred - meas| / |meas|) * 100.

    Raises:
        ValueError: Empty input, different lengths, a NaN or inf value, or a zero in meas.
    """
    p, m = finite_floats(pred), finite_floats(meas)
    if p.shape != m.shape or p.size == 0:
        raise ValueError("mape: pred and meas must be non-empty and the same length")
    if np.any(m == 0.0):
        raise ValueError("mape: meas contains 0")
    return float(np.mean(np.abs(p - m) / np.abs(m)) * 100.0)


def holm(pvals: Sequence[float]) -> list[float]:
    """Return the Holm step-down adjusted p values in input order.

    Sorted ascending (stable), p_(i) * (m - i), running maximum, capped at 1. Reject where adjusted <= alpha.

    Raises:
        ValueError: A p value outside [0, 1] or NaN.
    """
    ps = list(pvals)
    for p in ps:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"holm: p values must be in [0, 1], got {p!r}")
    m = len(ps)
    out, run = [0.0] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: ps[j])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def holm_thresholds(pvals: Sequence[float], alpha: float = ALPHA) -> list[float]:
    """Return the Holm threshold alpha / (m - rank) of each test in input order (a1_stats.py:138-144).

    rank is the position of the p value in ascending order (stable sort, as holm).
    """
    ps = list(pvals)
    m = len(ps)
    out = [0.0] * m
    for rank, i in enumerate(sorted(range(m), key=lambda j: ps[j])):
        out[i] = alpha / (m - rank)
    return out


def _ranks(xs: Sequence[float]) -> list[float]:
    """Return the average ranks (1-based) with ties."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Return the Spearman rank correlation, or None when n < 2 or either side is constant.

    Raises:
        ValueError: x and y differ in length, or hold NaN or inf.
    """
    xa, ya = finite_floats(x), finite_floats(y)
    if xa.size != ya.size:
        raise ValueError("spearman: x and y must have the same length")
    if xa.size < 2:
        return None
    rx, ry = np.array(_ranks(list(xa))), np.array(_ranks(list(ya)))
    if np.ptp(rx) == 0.0 or np.ptp(ry) == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ----------------------------------------------------------------------------- a1_stats.py (NR betacf)
def _betacf_a1(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (NR betacf, modified Lentz; a1_stats.py:49-74)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            return h
    raise RuntimeError(f"betacf did not converge (a={a!r} b={b!r} x={x!r})")


def _betai_a1(a: float, b: float, x: float) -> float:
    """Return the regularized incomplete beta I_x(a, b) (a1_stats.py:77-86)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf_a1(a, b, x) / a
    return 1.0 - bt * _betacf_a1(b, a, 1.0 - x) / b


def p_two_sided_a1(t: float, df: float) -> float:
    """Return the two-sided p of Student's t with df degrees of freedom (a1_stats.py:89-93).

    Raises:
        RuntimeError: The continued fraction does not converge in 399 iterations.
    """
    if math.isinf(t):
        return 0.0
    return min(1.0, max(0.0, _betai_a1(df / 2.0, 0.5, df / (df + t * t))))


def _t_crit_a1(p2: float, df: int) -> float:
    """Return t > 0 whose two-sided p equals p2: 200 bisection steps on [0, 1000] (a1_stats.py:96-105)."""
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if p_two_sided_a1(mid, df) > p2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@functools.cache
def t_table_a1(p2: float) -> Mapping[int, float]:
    """Return {df: t quantile rounded to 4 decimals} for df 1..29 (a1_stats.py:117-118, read-only).

    a1 used p2 0.05 for the 95 % intervals (its T975) and p2 0.10 for the 90 % intervals (its T95).
    """
    return types.MappingProxyType({df: round(_t_crit_a1(p2, df), 4) for df in range(1, 30)})


def summ_a1(x: Sequence[float] | None) -> dict[str, Any] | None:
    """Return {"n", "mean", "hw"}: the mean and the 95 % half-width over repeats (a1_stats.py:180-188).

    Pass the values in reps.csv row order (the pandas group order of a1) and an empty cell as NaN; numpy then
    propagates NaN as in a1. hw is NaN for one value. None for None or empty input.

    Raises:
        KeyError: More than 30 values (the a1 table stops at df 29).
    """
    if x is None or len(x) == 0:
        return None
    a = np.asarray(x, float)
    n = a.size
    m = float(a.mean())
    if n < 2:
        return {"n": n, "mean": m, "hw": float("nan")}
    return {"n": n, "mean": m, "hw": t_table_a1(0.05)[n - 1] * float(a.std(ddof=1)) / math.sqrt(n)}


def paired_a1(sa: Mapping[Any, float], sb: Mapping[Any, float], scale: float) -> dict[str, Any]:
    """Return the paired t statistics of scale * (a - b) over the shared seeds (a1_stats.py:191-209).

    Zero spread gives t 0 (mean 0) or +-inf and p 1 or 0. The result keys are n, df, mean, sd, se, t, p, lo95,
    hi95, lo90, hi90, excl0 (the 95 % interval excludes 0) and seeds; a1 also echoed a, b, cell, fam and col.

    Args:
        sa: {seed: value} of method a (a1: the reps.csv column indexed by seed; seeds as int).
        sb: {seed: value} of method b.
        scale: Factor of the difference (100.0 for percentage points, 1.0 for depth).

    Raises:
        ValueError: Fewer than 2 shared seeds (df 0 reaches math.lgamma(0), as in a1).
        KeyError: More than 30 shared seeds (the a1 tables cover df 1..29).
    """
    seeds = sorted(set(sa) & set(sb))
    d = scale * (np.asarray([sa[s] for s in seeds], float) - np.asarray([sb[s] for s in seeds], float))
    n = d.size
    df = n - 1
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    if sd == 0.0:
        t = 0.0 if m == 0.0 else math.copysign(math.inf, m)
        p = 1.0 if m == 0.0 else 0.0
    else:
        t = m / se
        p = p_two_sided_a1(abs(t), df)
    h95, h90 = t_table_a1(0.05)[df] * se, t_table_a1(0.10)[df] * se
    return {
        "n": n, "df": df, "mean": m, "sd": sd, "se": se, "t": t, "p": p, "lo95": m - h95, "hi95": m + h95,
        "lo90": m - h90, "hi90": m + h90, "excl0": (m - h95) > 0 or (m + h95) < 0, "seeds": seeds,
    }  # fmt: skip


# ----------------------------------------------------------------------------- dl_stats.py (one-sided)
def _betacf_dl(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function, tolerance 3e-12, no raise (dl_stats.py:12-29)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > _TINY else _TINY)
            c = 1.0 + aa / c
            c = c if abs(c) > _TINY else _TINY
            de = d * c
            h *= de
        if abs(de - 1.0) < 3e-12:
            break
    return h


def _betai_dl(a: float, b: float, x: float) -> float:
    """Return the regularized incomplete beta I_x(a, b) with log(1 - x) (dl_stats.py:32-38)."""
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf_dl(a, b, x) / a
    return 1.0 - bt * _betacf_dl(b, a, 1.0 - x) / b


def p_one_sided_dl(t: float, df: float, sign: int) -> float:
    """Return the one-sided p of Student's t for the predicted sign (dl_stats.py:41-44).

    Args:
        t: t statistic.
        df: Degrees of freedom.
        sign: -1 when the prediction is a difference < 0, +1 when it is > 0.
    """
    p2 = _betai_dl(df / 2.0, 0.5, df / (df + t * t))
    return p2 / 2.0 if t * sign > 0 else 1.0 - p2 / 2.0


# ----------------------------------------------------------------------------- rd7.py (Simpson CDF)
def _t_cdf_rd7(t: float, df: int) -> float:
    """Return the Student-t CDF at t: Simpson's rule on the pdf over [0, |t|], 20000 steps (provenance :820-826)."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))

    def f(x: float) -> float:
        return c * (1 + x * x / df) ** (-(df + 1) / 2)

    n, a, b = 20000, 0.0, abs(t)
    h = (b - a) / n
    s = f(a) + f(b) + sum((4 if i % 2 else 2) * f(a + i * h) for i in range(1, n))
    return 0.5 + math.copysign(s * h / 3, t)


def p_two_sided_rd7(t: float, df: int) -> float:
    """Return the two-sided p 2 * (1 - CDF(|t|)) of rd7 (provenance :840).

    rd7 passed abs(m) / se. abs(m / se) is the same float because division is symmetric in the sign.
    """
    return 2 * (1 - _t_cdf_rd7(abs(t), df))
