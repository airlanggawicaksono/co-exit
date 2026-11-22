"""slowdown.json: fit the co-run slowdown models M0-M4 and select one by leave-one-cell-out MdAPE (sec. 2.7).

Port of the legacy exp2/model/slowdown.py of build dfb57f0 (:24-40, :53-66, :90-100, :132-396): the same float
operations in the same order. The fitted file is written in the new schema coexit.slowdown/1
(core.records.SlowdownFile); the runtime reads M1 through coexit.core.linear_slowdown.

```
profiling/corun.csv (split != heldout = train) + types.json
    --LOCO over the sorted train cells, every model--> loco.csv, selection.loco_mdape
    --select (D32-7), fit every model on all train rows--> slowdown.json (selected model) + heldout MAPE
    --held-out cells--> slowdown_heldout_cells.json {model: {cell: median APE %}}
```

s_i(A, f) is the slowdown of type i when the set A (i included) runs together at GPU level f. Every model
predicts 1 for A = {i} and at least 1 otherwise. u_i(f) = types.json u of the level nearest to f.

| Model | s_i(A, f) for abs(A) > 1 |
|---|---|
| M0 | abs(A) / c(f), c(f) = mean of abs(A) / s over the rows at f |
| M1 | 1 + beta_family(f) (abs(A) - 1), least squares through (1, 1) per family and level (core.linear_slowdown.LinearSlowdownModel) |
| M2 | (1 - u_i) + u_i max(1, U_A / eta(f)), U_A = sum of u over A, eta on the grid 0.200, 0.201, ..., 1.000 |
| M3 | M2 max(0.1, 1 + sum over the other tenants of kappa_family(f)), kappa from the pairs |
| M4lin | ridge (lambda 1) on standardized [type one-hot, f / f_max, U_A, abs(A)], per family and pooled "*" |
| M4 | 64-32 ReLU MLP (coexit.analysis.mlp) on the same features, output in [1, max(1.25 max s, 1.05)] |

Selection (D32-7): the first of M1, M2, M3, M4lin, M4 whose LOCO MdAPE is at most 10 % and below M0, else the
lowest MdAPE. A LOCO fold leaves one train cell out with all its levels. A fit that receives a held-out row
raises HeldOutError. Held-out cells are only reported. Sums of u add left to right (profiling.left_sum).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from coexit.analysis.build_steps import BuildContext, StepResult
from coexit.analysis.mlp import MLP
from coexit.analysis.profiling import OUT, left_sum, read_table
from coexit.analysis.significance import mape
from coexit.core import linear_slowdown as runtime
from coexit.core.config import validate
from coexit.core.records import SlowdownFile, TypeTable
from coexit.core.request_types import HeldOutError
from coexit.shared.files import fmt_repr, write_csv_atomic, write_json_atomic

FitRow = tuple[str, str, tuple[str, ...], int, float]
"""(type_id, family, A, f_mhz, s_p50) of one corun.csv row."""
SELECTION_ORDER = ("M1", "M2", "M3", "M4lin", "M4")
"""Selection order, simplest first; M0 is the baseline (legacy slowdown.py:24)."""
MODEL_IDS = ("M0", *SELECTION_ORDER)
SELECTION_MDAPE_MAX_PCT = 10.0
"""Selection threshold of the LOCO MdAPE in % (legacy slowdown.py:25, D32-7)."""
SEED = 0
"""Seed of the M4 initial weights (legacy slowdown.py:404)."""
LOCO_COLS = ("cell_id", "type_id", "A", "f_mhz", "s_p50", *MODEL_IDS)
"""loco.csv: one row per train row (cells sorted, file order inside), the LOCO prediction of every model."""


def _rows(raw: Sequence[Mapping[str, Any]], check: bool = True) -> list[FitRow]:
    """Return the fit rows of corun.csv rows; HeldOutError on a held-out row when check."""
    out = []
    for r in raw:
        if check and r.get("split") == "heldout":
            raise HeldOutError("fit received a split == 'heldout' row")
        tid = r["type_id"]
        out.append(
            (tid, r.get("family") or tid.split(":")[0], tuple(r["A"].split("|")), int(r["f_mhz"]), r["s_p50"])
        )
    return out


def _nearest_level_value(d: Mapping[int, float], f: int, default: float | None = None) -> float | None:
    if not d:
        return default
    return d[f] if f in d else d[min(d, key=lambda k: abs(k - f))]


def _nearest_family_level_value(
    d: Mapping[tuple[str, int], float], fam: str, f: int, default: float
) -> float:
    ks = [k for k in d if k[0] == fam]
    return default if not ks else d[min(ks, key=lambda k: abs(k[1] - f))]


def _pair_keys(d: Mapping[tuple[str, int], float]) -> dict[str, float]:
    return {f"{k[0]}|{k[1]}": v for k, v in d.items()}


def _int_keys(d: Mapping[int, float]) -> dict[str, float]:
    return {str(k): v for k, v in d.items()}


# ------------------------------------------------------------------------------------------- models
class _Model:
    """A slowdown model: fit(rows) sets the parameters and `params` (their JSON form), predict(i, A, f)."""

    name: ClassVar[str] = ""

    def __init__(self, types: TypeTable, seed: int) -> None:
        self.u = {t.type_id: t.u for t in types.types}
        self.type_ids = [t.type_id for t in types.types]
        self.f_max = types.f_max_mhz
        self.seed = seed
        self.params: dict[str, Any] = {}

    def _busy_fraction(self, i: str, f: int) -> float:
        return _nearest_level_value(self.u[i], f)

    def _sum_busy_fraction(self, group: Sequence[str], f: int) -> float:
        return left_sum(self._busy_fraction(t, f) for t in group)

    def fit(self, rows: Sequence[FitRow]) -> _Model:
        """Fit the parameters on rows; return self."""

    def _pred(self, i: str, group: tuple[str, ...], f: int) -> float: ...

    def predict(self, i: str, group: Sequence[str], f_mhz: int) -> float:
        """Return s_i(group, f_mhz): 1 when i runs alone, else at least 1."""
        if len(group) < 1:
            raise ValueError("A must contain the type itself")
        if len(group) == 1:
            return 1.0
        return max(1.0, float(self._pred(i, tuple(group), int(f_mhz))))


class ConstantThroughputModel(_Model):
    """One capacity c(f) per level."""

    name = "M0"

    def fit(self, rows: Sequence[FitRow]) -> ConstantThroughputModel:
        """Fit c(f) = mean of abs(A) / s; return self."""
        by: dict[int, list[float]] = {}
        for _, _, group, f, s in rows:
            if len(group) > 1:
                by.setdefault(f, []).append(len(group) / s)
        self.c = {f: float(np.mean(v)) for f, v in by.items()} or {0: 1.0}
        self.params = {"c": _int_keys(self.c)}
        return self

    def _pred(self, i: str, group: tuple[str, ...], f: int) -> float:
        return len(group) / _nearest_level_value(self.c, f)


class LinearSlowdownFit(_Model):
    """One interference slope beta per family and level; predictions by coexit.core.linear_slowdown.LinearSlowdownModel."""

    name = "M1"

    def fit(self, rows: Sequence[FitRow]) -> LinearSlowdownFit:
        """Fit beta = sum((s - 1)(abs(A) - 1)) / sum((abs(A) - 1) ** 2) per family and level; return self."""
        num: dict[tuple[str, int], float] = {}
        den: dict[tuple[str, int], float] = {}
        for _, fam, group, f, s in rows:
            if len(group) > 1:
                k = (fam, f)
                num[k] = num.get(k, 0.0) + (s - 1.0) * (len(group) - 1)
                den[k] = den.get(k, 0.0) + (len(group) - 1) ** 2
        beta = {k: num[k] / den[k] for k in num}
        self.runtime = runtime.LinearSlowdownModel(beta, {})
        self.params = {"beta": _pair_keys(beta)}
        return self

    def _pred(self, i: str, group: tuple[str, ...], f: int) -> float:
        return self.runtime.predict(i, group, f)


class BusyFractionModel(_Model):
    """Utilization model with one oversubscription level eta(f) per level."""

    name = "M2"
    _GRID = np.arange(0.20, 1.0005, 0.001)

    def _busy_fraction_prediction(self, i: str, group: tuple[str, ...], f: int) -> float:
        u = self._busy_fraction(i, f)
        return (1.0 - u) + u * max(
            1.0, self._sum_busy_fraction(group, f) / _nearest_level_value(self.eta, f, 1.0)
        )

    def fit(self, rows: Sequence[FitRow]) -> BusyFractionModel:
        """Fit eta(f) by grid search on the squared relative error (largest eta on a tie); return self."""
        by: dict[int, list[tuple[float, float, float]]] = {}
        for tid, _, group, f, s in rows:
            if len(group) > 1:
                by.setdefault(f, []).append(
                    (self._busy_fraction(tid, f), self._sum_busy_fraction(group, f), s)
                )
        self.eta = {}
        for f, v in by.items():
            u, big_u, s = (np.array(x) for x in zip(*v, strict=True))
            pred = (1.0 - u[:, None]) + u[:, None] * np.maximum(1.0, big_u[:, None] / self._GRID[None, :])
            loss = (((pred - s[:, None]) / s[:, None]) ** 2).sum(axis=0)
            best = np.flatnonzero(loss <= loss.min() + 1e-12)
            self.eta[f] = float(self._GRID[best[-1]])
        self.params = {"eta": _int_keys(self.eta)}
        return self

    def _pred(self, i: str, group: tuple[str, ...], f: int) -> float:
        return self._busy_fraction_prediction(i, group, f)


class BusyFractionCoRunnerModel(BusyFractionModel):
    """M2 times a co-runner factor kappa per family of the other tenant and level."""

    name = "M3"

    def fit(self, rows: Sequence[FitRow]) -> BusyFractionCoRunnerModel:
        """Fit M2, then kappa = mean of s / M2 - 1 over the pairs; return self."""
        super().fit(rows)
        acc: dict[tuple[str, int], list[float]] = {}
        for tid, _, group, f, s in rows:
            if len(group) == 2:
                other = list(group)
                other.remove(tid)
                acc.setdefault((other[0].split(":")[0], f), []).append(
                    s / self._busy_fraction_prediction(tid, group, f) - 1.0
                )
        self.kappa = {k: float(np.mean(v)) for k, v in acc.items()}
        self.params = {"eta": _int_keys(self.eta), "kappa": _pair_keys(self.kappa)}
        return self

    def _pred(self, i: str, group: tuple[str, ...], f: int) -> float:
        others = list(group)
        others.remove(i)
        k = left_sum(_nearest_family_level_value(self.kappa, o.split(":")[0], f, 0.0) for o in others)
        return self._busy_fraction_prediction(i, group, f) * max(0.1, 1.0 + k)


class _PerDnnRegression(_Model):
    """One regressor per family plus a pooled fallback "*" on [type one-hot, f / f_max, U_A, abs(A)]."""

    def _features(self, i: str, group: tuple[str, ...], f: int) -> np.ndarray:
        oh = [1.0 if t == i else 0.0 for t in self.type_ids]
        return np.array([*oh, f / self.f_max, self._sum_busy_fraction(group, f), float(len(group))])

    def _fit_regressor(self, z: np.ndarray, y: np.ndarray) -> Any: ...

    def _predict_regressor(self, reg: Any, z: np.ndarray) -> np.ndarray: ...

    def _regressor_params(self, reg: Any) -> dict[str, Any]: ...

    def fit(self, rows: Sequence[FitRow]) -> _PerDnnRegression:
        """Standardize the features and fit one regressor per family and one on all rows; return self."""
        rows = [r for r in rows if len(r[2]) > 1]
        groups = {"*": rows}
        for r in rows:
            groups.setdefault(r[1], []).append(r)
        self.state = {}
        for key, rs in groups.items():
            x = np.array([self._features(t, group, f) for t, _, group, f, _ in rs])
            y = np.array([r[4] for r in rs])
            mu, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd == 0.0] = 1.0
            self.state[key] = {"mu": mu, "sd": sd, "reg": self._fit_regressor((x - mu) / sd, y)}
        state = {
            k: {"mu": s["mu"].tolist(), "sd": s["sd"].tolist(), "reg": self._regressor_params(s["reg"])}
            for k, s in self.state.items()
        }
        self.params = {"type_ids": list(self.type_ids), "f_max": self.f_max, "state": state}
        return self

    def _pred(self, i: str, group: tuple[str, ...], f: int) -> float:
        st = self.state.get(i.split(":")[0]) or self.state["*"]
        z = ((self._features(i, group, f) - st["mu"]) / st["sd"])[None, :]
        return float(self._predict_regressor(st["reg"], z)[0])


class RidgeModel(_PerDnnRegression):
    """Ridge regression per family."""

    name = "M4lin"
    LAM = 1.0

    def _fit_regressor(self, z: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        b0 = float(y.mean())
        w = np.linalg.solve(z.T @ z + self.LAM * np.eye(z.shape[1]), z.T @ (y - b0))
        return {"w": w, "b0": b0}

    def _predict_regressor(self, reg: dict[str, Any], z: np.ndarray) -> np.ndarray:
        return z @ reg["w"] + reg["b0"]

    def _regressor_params(self, reg: dict[str, Any]) -> dict[str, Any]:
        return {"w": reg["w"].tolist(), "b0": reg["b0"]}


class MlpModel(_PerDnnRegression):
    """64-32 ReLU MLP per family."""

    name = "M4"

    def _fit_regressor(self, z: np.ndarray, y: np.ndarray) -> MLP:
        hi = max(1.25 * float(y.max()), 1.05)
        return MLP(z.shape[1], (64, 32), l2=1e-4, seed=self.seed, lo=1.0, hi=hi).fit(z, y)

    def _predict_regressor(self, reg: MLP, z: np.ndarray) -> np.ndarray:
        return reg.predict(z)

    def _regressor_params(self, reg: MLP) -> dict[str, Any]:
        return reg.to_dict()


MODELS: dict[str, type[_Model]] = {
    c.name: c
    for c in (
        ConstantThroughputModel,
        LinearSlowdownFit,
        BusyFractionModel,
        BusyFractionCoRunnerModel,
        RidgeModel,
        MlpModel,
    )
}


# ------------------------------------------------------------------------------------------- selection
def _cell_of(r: Mapping[str, Any]) -> str:
    return r.get("cell_id") or r["A"]


def _fit_all(rows: Sequence[FitRow], types: TypeTable) -> dict[str, _Model]:
    return {n: MODELS[n](types, SEED).fit(rows) for n in MODEL_IDS}


def _abs_pct_error(m: _Model, row: FitRow) -> float:
    tid, _, group, f, y = row
    return 100.0 * abs(m.predict(tid, group, f) - y) / y


def leave_one_cell_out(train: Sequence[Mapping[str, Any]], types: TypeTable) -> list[dict[str, Any]]:
    """Return the loco.csv rows: every train row predicted by every model fitted without the row's cell.

    Raises:
        HeldOutError: train holds a held-out row.
    """
    out = []
    for cell in sorted({_cell_of(r) for r in train}):
        models = _fit_all(_rows([r for r in train if _cell_of(r) != cell]), types)
        for tid, _, group, f, y in _rows([r for r in train if _cell_of(r) == cell], check=False):
            preds = {n: m.predict(tid, group, f) for n, m in models.items()}
            out.append(
                {"cell_id": cell, "type_id": tid, "A": "|".join(group), "f_mhz": f, "s_p50": y, **preds}
            )
    return out


def loco_mdape(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Return {model: median APE (%) of the LOCO predictions over all rows} (legacy slowdown.py:353-367)."""
    return {
        n: float(np.median([100.0 * abs(r[n] - r["s_p50"]) / r["s_p50"] for r in rows])) for n in MODEL_IDS
    }


def select_model(mdape: Mapping[str, float]) -> str:
    """Return the first of SELECTION_ORDER with MdAPE <= SELECTION_MDAPE_MAX_PCT and below M0, else the lowest (D32-7)."""
    for name in SELECTION_ORDER:
        if name in mdape and mdape[name] <= SELECTION_MDAPE_MAX_PCT and mdape[name] < mdape["M0"]:
            return name
    return min(mdape, key=lambda k: mdape[k])


def _heldout(models: Mapping[str, _Model], held: Sequence[Mapping[str, Any]]) -> tuple[dict, dict]:
    """Return ({model: pooled MAPE %}, {model: {cell: median APE %}}) of the held-out rows (:330-377)."""
    if not held:
        return {}, {}
    rows = _rows(held, check=False)
    meas = [r[4] for r in rows]
    by: dict[str, list[FitRow]] = {}
    for raw, row in zip(held, rows, strict=True):
        by.setdefault(_cell_of(raw), []).append(row)
    mapes = {n: mape([m.predict(t, group, f) for t, _, group, f, _ in rows], meas) for n, m in models.items()}
    cells = {
        n: {c: float(np.median([_abs_pct_error(m, r) for r in v])) for c, v in sorted(by.items())}
        for n, m in models.items()
    }
    return mapes, cells


def _fit_rows_sha256(rows: Sequence[FitRow]) -> str:
    blob = json.dumps([[r[0], list(r[2]), r[3], r[4]] for r in rows], separators=(",", ":"))
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


def fit_select(corun: Sequence[Mapping[str, Any]], types: TypeTable) -> tuple[SlowdownFile, dict, list[dict]]:
    """Select by LOCO over the train cells, fit every model on all train rows and report the held-out cells.

    Returns:
        (slowdown file of the selected model, {model: {held-out cell: median APE %}}, loco.csv rows).
    """
    train = [r for r in corun if r.get("split") != "heldout"]
    held = [r for r in corun if r.get("split") == "heldout"]
    loco_rows = leave_one_cell_out(train, types)
    mdape = loco_mdape(loco_rows)
    name = select_model(mdape)
    fit_rows = _rows(train)
    models = _fit_all(fit_rows, types)
    heldout_mape, heldout_cells = _heldout(models, held)
    residuals: dict[str, list[float]] = {}
    for tid, fam, group, f, s in fit_rows:
        if len(group) > 1:
            residuals.setdefault(f"{fam}|{len(group)}", []).append(s / models[name].predict(tid, group, f))
    sd = {
        "name": name, "params": models[name].params, "residuals": residuals, "heldout_mape": heldout_mape,
        "fit_rows_sha256": _fit_rows_sha256(fit_rows),
        "selection": {"method": "loco", "loco_mdape": mdape, "selected": name},
    }  # fmt: skip
    return validate(SlowdownFile, sd, "slowdown.json"), heldout_cells, loco_rows


def run(ctx: BuildContext) -> StepResult:
    """Build step "slowdown": write profiling/{slowdown.json, slowdown_heldout_cells.json, loco.csv}."""
    prof = ctx.root / OUT
    corun = read_table(prof / "corun.csv")
    types = validate(TypeTable, json.loads((prof / "types.json").read_text(encoding="utf-8")), "types.json")
    sd, heldout_cells, loco_rows = fit_select(corun, types)
    write_json_atomic(prof / "slowdown.json", sd.model_dump(mode="json"))
    write_json_atomic(prof / "slowdown_heldout_cells.json", heldout_cells)
    write_csv_atomic(prof / "loco.csv", LOCO_COLS, loco_rows, fmt_repr)
    return StepResult(rows_in=len(corun), rows_out=len(loco_rows))
