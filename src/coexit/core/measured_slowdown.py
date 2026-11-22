"""MeasuredSlowdown: the measured profiling co-run cells as the ground-truth slowdown of the simulator.

M1 sees only |A| and the family, so it cannot tell which exit runs (1020 MHz next to bert:5: llama:15 measured
about 1.17, llama:3 about 1.61, M1 gives 1.50 for both). The policies keep predicting with M1; the simulator reads
its truth here. Same interface as coexit.core.linear_slowdown.LinearSlowdownModel: predict(i, A, f_mhz) and sample(i, A, f_mhz, rng).

MeasuredKey = (tuple(sorted(A)), int(f_mhz), type_id), built from corun.csv rows (A = type ids joined by "|") and
corun_samples.csv rows (cell_id -> A through corun.csv). Every split is used: this is measured truth, not a fit.

| Method | Value for a measured key |
|---|---|
| predict | median of s_p50 over every row (cell, repeat) of the key |
| sample | one uniform draw from the pooled per-request samples of the key |

A key with no measurement goes to `fallback` (M1); coverage() counts those calls. A keeps duplicates: two jobs of
one type form a set no profiling cell measured, so that key goes to the fallback.
Ported from the legacy exp2/model/cell_slowdown.py:20-74 of build 7cd1616; the CSV reading moved to sim_grid.py.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from coexit.core.linear_slowdown import LinearSlowdownModel

MeasuredKey = tuple[tuple[str, ...], int, str]


def _measured_key(i: str, group: Sequence[str], f_mhz: Any) -> MeasuredKey:
    return tuple(sorted(group)), int(f_mhz), i


class MeasuredSlowdown:
    """Measured co-run slowdowns with a fallback model for unmeasured keys."""

    def __init__(
        self,
        s_p50: Mapping[MeasuredKey, Sequence[float]],
        samples: Mapping[MeasuredKey, Sequence[float]],
        fallback: LinearSlowdownModel,
    ) -> None:
        """Build the table.

        Args:
            s_p50: s_p50 of every row of each key.
            samples: Per-request slowdown samples of each key.
            fallback: Model for every key absent from them.
        """
        self.median_slowdown = {k: float(statistics.median(v)) for k, v in s_p50.items()}
        self.samples = {k: tuple(float(x) for x in v) for k, v in samples.items()}
        self.fallback = fallback
        self.fallback_calls = 0

    @classmethod
    def from_rows(
        cls,
        corun: Iterable[Mapping[str, Any]],
        corun_samples: Iterable[Mapping[str, Any]],
        fallback: LinearSlowdownModel,
    ) -> MeasuredSlowdown:
        """Build the table from corun.csv and corun_samples.csv rows (str cells, as shared.files.read_csv gives).

        Raises:
            ValueError: A cell has two sets, or a sample row names a cell that corun.csv does not have.
        """
        cell_set: dict[str, tuple[str, ...]] = {}
        s_p50: dict[MeasuredKey, list[float]] = {}
        for r in corun:
            group = tuple(r["A"].split("|"))
            if cell_set.setdefault(r["cell_id"], group) != group:
                raise ValueError(
                    f"corun.csv: cell {r['cell_id']} has two sets {cell_set[r['cell_id']]} and {group}"
                )
            s_p50.setdefault(_measured_key(r["type_id"], group, r["f_mhz"]), []).append(float(r["s_p50"]))
        samples: dict[MeasuredKey, list[float]] = {}
        for r in corun_samples:
            if r["cell_id"] not in cell_set:
                raise ValueError(f"corun_samples.csv: cell {r['cell_id']} is not in corun.csv")
            samples.setdefault(_measured_key(r["type_id"], cell_set[r["cell_id"]], r["f_mhz"]), []).append(
                float(r["s"])
            )
        return cls(s_p50, samples, fallback)

    @staticmethod
    def _alone(group: Sequence[str]) -> bool:
        if len(group) < 1:
            raise ValueError("A must contain the type itself")
        return len(group) == 1

    def predict(self, i: str, group: Sequence[str], f_mhz: int) -> float:
        """Return the measured median slowdown of i in group at f_mhz, else the fallback prediction."""
        if self._alone(group):
            return 1.0
        s = self.median_slowdown.get(_measured_key(i, group, f_mhz))
        if s is not None:
            return s
        self.fallback_calls += 1
        return self.fallback.predict(i, group, f_mhz)

    def sample(self, i: str, group: Sequence[str], f_mhz: int, rng: np.random.Generator) -> float:
        """Return one measured per-request slowdown of i in group at f_mhz, else a fallback sample."""
        if self._alone(group):
            return 1.0
        pool = self.samples.get(_measured_key(i, group, f_mhz))
        if not pool:
            self.fallback_calls += 1
            return self.fallback.sample(i, group, f_mhz, rng)
        return pool[int(rng.integers(len(pool)))]

    def coverage(self) -> dict[str, int]:
        """Return the number of measured keys and of calls that went to the fallback."""
        return {"measured_keys": len(self.median_slowdown), "fallback_calls": self.fallback_calls}
