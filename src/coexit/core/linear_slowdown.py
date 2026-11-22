"""Runtime co-run slowdown model M1, the model CoExit and Deadline-Greedy predict with.

s_i(A, f) is the slowdown of type i when the set A (which includes i) runs together at GPU level f:

    s_i(A, f) = 1                                       when A = {i}
    s_i(A, f) = max(1, 1 + beta_family(i)(f) (|A| - 1))  otherwise

beta comes from the fitted level of the family nearest to f (the first one in file order on a tie). A family
with no fit uses the mean of all betas. sample() multiplies the prediction by one residual drawn from the pool
"<family>|<|A|>", or from every pool of the family when that pool is empty.

Ported from the legacy exp2/model/slowdown.py of build 7cd1616 (:42-51 _near_fam, :102-120 predict and sample,
:152-173 M1, :316-326 from_json), M1 only. The fit lives in coexit.analysis.slowdown_fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from coexit.core.records import SlowdownFile
from coexit.core.request_types import ContractError


class LinearSlowdownModel:
    """M1: one interference slope beta per (family, GPU level)."""

    def __init__(
        self, beta: Mapping[tuple[str, int], float], residuals: Mapping[str, Sequence[float]]
    ) -> None:
        """Build the model.

        Args:
            beta: Slope per (family, level in MHz), in file order.
            residuals: Pools of measured / predicted ratios keyed "<family>|<co-run size>".
        """
        self.beta = dict(beta)
        self.residuals = {k: list(v) for k, v in residuals.items()}
        self._default = float(np.mean(list(self.beta.values()))) if self.beta else 0.0

    @classmethod
    def from_file(cls, sd: SlowdownFile) -> LinearSlowdownModel:
        """Build M1 from a slowdown file (params.beta keyed "<family>|<level>").

        Raises:
            ContractError: The file holds another model than M1.
        """
        if sd.name != "M1":
            raise ContractError(f"slowdown: the runtime needs model M1, got {sd.name}")
        beta = {}
        for key, value in sd.params["beta"].items():
            fam, level = key.split("|")
            beta[(fam, int(level))] = float(value)
        return cls(beta, sd.residuals)

    def _beta(self, fam: str, f_mhz: int) -> float:
        levels = [k for k in self.beta if k[0] == fam]
        if not levels:
            return self._default
        return self.beta[min(levels, key=lambda k: abs(k[1] - f_mhz))]

    def predict(self, i: str, group: Sequence[str], f_mhz: int) -> float:
        """Return s_i(group, f_mhz); group lists the type ids that run together, i included.

        Raises:
            ValueError: group is empty.
        """
        if len(group) < 1:
            raise ValueError("A must contain the type itself")
        if len(group) == 1:
            return 1.0
        fam = i.split(":")[0]
        return max(1.0, float(1.0 + self._beta(fam, int(f_mhz)) * (len(group) - 1)))

    def sample(self, i: str, group: Sequence[str], f_mhz: int, rng: np.random.Generator) -> float:
        """Return predict(i, group, f_mhz) times one residual of the pool of (family, |group|)."""
        base = self.predict(i, group, f_mhz)
        if len(group) == 1:
            return base
        fam = i.split(":")[0]
        pool = self.residuals.get(f"{fam}|{len(group)}")
        if not pool:
            pool = [x for k in sorted(self.residuals) if k.split("|")[0] == fam for x in self.residuals[k]]
        if not pool:
            return base
        return base * pool[int(rng.integers(len(pool)))]
