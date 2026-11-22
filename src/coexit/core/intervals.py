"""Order statistics and the 95 % Student-t confidence intervals shared by the simulator runner and the analysis.

Python 3.10, standard library and numpy. Verbatim port of the legacy exp2/stats.py of build dfb57f0 (:13-49,
:176-208): the same float operations in the same order, so every result is bitwise equal to the legacy one.

| Function | Legacy | Rule |
|---|---|---|
| percentile_nearest_rank | stats.py:38-49 | sorted(xs)[ceil(q * n - 1e-9) - 1]; the 1e-9 absorbs float noise (0.07 * 100) |
| mean_ci | stats.py:176-183 | numpy mean, std ddof 1, T975[n - 2] (df floored); needs n >= 2 |
| paired_diff_ci | stats.py:201-208 | mean_ci of the numpy differences a - b |

Anything that cannot be computed honestly raises ValueError (empty input, NaN, n < 2 for an interval).
The p values and the other tests live in coexit.analysis.significance.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

T975 = (
    12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
    2.2010, 2.1788, 2.1604, 2.1448, 2.1315, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
    2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423,
)  # fmt: skip
"""Two-sided 95 % Student-t quantiles for df 1..30 (legacy stats.py:14-16). T975[df - 1]."""
Z975 = 1.96
"""Normal quantile used above df 30 (legacy stats.py:17)."""


def finite_floats(xs: Iterable[float]) -> np.ndarray:
    """Return a 1-D float64 array of a numeric iterable (legacy stats.py:21-28).

    Raises:
        ValueError: The input is not 1-D, or it holds NaN or inf.
    """
    a = np.asarray(list(xs) if not hasattr(xs, "__len__") else xs, dtype=float)
    if a.ndim != 1:
        raise ValueError("expected a 1-D sequence of numbers")
    if not np.all(np.isfinite(a)):
        raise ValueError("input contains NaN or inf")
    return a


def _t975(df: float) -> float:
    """Return the 95 % quantile for a (possibly fractional) df: floor(df), the conservative choice."""
    d = max(1, math.floor(df + 1e-9))
    return T975[d - 1] if d <= len(T975) else Z975


def percentile_nearest_rank(xs: Iterable[float], q: float) -> float:
    """Return the nearest-rank quantile sorted(xs)[ceil(q * n) - 1], an element of xs (q 0 gives the minimum).

    Args:
        xs: Values; any iterable of comparable numbers.
        q: Quantile in [0, 1].

    Raises:
        ValueError: Empty input, q outside [0, 1], or a NaN value.
    """
    vals = list(xs)
    n = len(vals)
    if n == 0:
        raise ValueError("percentile_nearest_rank: empty input")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"percentile_nearest_rank: q must be in [0, 1], got {q!r}")
    if any(math.isnan(v) for v in vals):
        raise ValueError("percentile_nearest_rank: input contains NaN")
    rank = math.ceil(q * n - 1e-9)  # the 1e-9 absorbs float noise such as 0.07 * 100 == 7.000000000000001
    return sorted(vals)[min(max(rank, 1), n) - 1]


def mean_ci(xs: Iterable[float]) -> tuple[float, float, float]:
    """Return (mean, lo, hi): the Student-t 95 % interval of the mean.

    Raises:
        ValueError: Fewer than 2 values, or a NaN or inf value.
    """
    x = finite_floats(xs)
    if x.size < 2:
        raise ValueError("mean_ci: needs at least 2 values")
    m = float(x.mean())
    half = _t975(x.size - 1) * float(x.std(ddof=1)) / math.sqrt(x.size)
    return m, m - half, m + half


def paired_diff_ci(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Return (mean(a - b), lo, hi): the Student-t 95 % interval of the paired differences.

    Raises:
        ValueError: a and b differ in length, fewer than 2 pairs, or a NaN or inf value.
    """
    xa, xb = finite_floats(a), finite_floats(b)
    if xa.size != xb.size:
        raise ValueError("paired_diff_ci: a and b must have the same length")
    if xa.size < 2:
        raise ValueError("paired_diff_ci: needs at least 2 pairs")
    return mean_ci(xa - xb)
