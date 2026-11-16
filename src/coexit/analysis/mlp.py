"""Small numpy MLP of the M4 slowdown model (coexit.analysis.slowdown_fit).

ReLU hidden layers, L2 weight penalty, full-batch Adam, sigmoid output scaled to [lo, hi]. Deterministic for a
seed. Verbatim port of the legacy exp2/model/mlp.py:1-67 of build dfb57f0: the same numpy operations in the
same order. from_dict is dropped (the runtime loads M1 only). M4 is never printed (tier B: rel 1e-6).

| Item | Value (legacy mlp.py) |
|---|---|
| init | W ~ normal(0, sqrt(2 / fan_in)), default_rng(seed); b = 0; output bias = logit of the mean target |
| loss | mean squared error of the scaled output plus l2 * sum(W ** 2) |
| Adam | lr 0.01, beta1 0.9, beta2 0.999, eps 1e-8, EPOCHS full-batch steps |
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np

EPOCHS = 1500
"""Full-batch Adam steps of one fit (legacy mlp.py:33)."""
LR = 0.01
"""Adam step size (legacy mlp.py:33)."""


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class MLP:
    """Fully connected ReLU network with one output in [lo, hi]."""

    def __init__(self, n_in: int, hidden: Sequence[int], l2: float, seed: int, lo: float, hi: float) -> None:
        """Draw the initial weights.

        Args:
            n_in: Number of input features.
            hidden: Width of each hidden layer.
            l2: Weight penalty factor.
            seed: Seed of numpy.random.default_rng for the initial weights.
            lo: Lowest output.
            hi: Highest output.
        """
        self.n_in, self.hidden, self.l2, self.seed = int(n_in), tuple(hidden), float(l2), int(seed)
        self.lo, self.hi = float(lo), float(hi)
        rng = np.random.default_rng(self.seed)
        sizes = (self.n_in, *self.hidden, 1)
        self.W = [rng.normal(0.0, np.sqrt(2.0 / a), size=(a, b)) for a, b in itertools.pairwise(sizes)]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, x: np.ndarray) -> list[np.ndarray]:
        acts = [x]
        for k, (w, b) in enumerate(zip(self.W, self.b, strict=True)):
            z = acts[-1] @ w + b
            acts.append(z if k == len(self.W) - 1 else np.maximum(z, 0.0))
        return acts

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the output for every row of x."""
        z = self._forward(np.asarray(x, dtype=float))[-1][:, 0]
        return self.lo + (self.hi - self.lo) * _sigmoid(z)

    def fit(self, x: np.ndarray, y: np.ndarray) -> MLP:
        """Train on the rows of x and the targets y with EPOCHS full-batch Adam steps; return self."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        p = min(max((float(y.mean()) - self.lo) / (self.hi - self.lo), 1e-3), 1 - 1e-3)
        self.b[-1][:] = np.log(p / (1.0 - p))  # start at the mean target
        params = self.W + self.b
        m = [np.zeros_like(a) for a in params]
        v = [np.zeros_like(a) for a in params]
        n, depth = len(y), len(self.W)
        for t in range(1, EPOCHS + 1):
            acts = self._forward(x)
            sg = _sigmoid(acts[-1][:, 0])
            out = self.lo + (self.hi - self.lo) * sg
            delta = (2.0 / n * (out - y) * (self.hi - self.lo) * sg * (1.0 - sg))[:, None]
            g_w, g_b = [None] * depth, [None] * depth
            for k in range(depth - 1, -1, -1):
                g_w[k] = acts[k].T @ delta + 2.0 * self.l2 * self.W[k]
                g_b[k] = delta.sum(axis=0)
                if k:
                    delta = (delta @ self.W[k].T) * (acts[k] > 0)
            for j, g in enumerate(g_w + g_b):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                params[j] -= LR * (m[j] / (1 - 0.9**t)) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return the network as JSON types (the params of an M4 slowdown file)."""
        return {
            "n_in": self.n_in, "hidden": list(self.hidden), "l2": self.l2, "seed": self.seed, "lo": self.lo,
            "hi": self.hi, "W": [w.tolist() for w in self.W], "b": [b.tolist() for b in self.b],
        }  # fmt: skip
