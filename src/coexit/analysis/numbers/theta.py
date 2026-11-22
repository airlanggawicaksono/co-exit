"""Theta numbers: the shallow-exit quality grid and the break-even qualities theta* of the paper (results.tex:180-190).

Step numbers_theta (PLAN_v1 sec. 1.3 and 4a). It also writes outputs/derived/theta/theta_sensitivity.csv, the
legacy quality_sens table (tier B). Every value is computed here from data/raw, outputs/derived/main and
configs/analysis.toml. No printed value is typed in this module.

```
outputs/derived/main/runs.csv kept runs --raw_runs.rows--> per run and family (n, n_t, n_f)
    --check: Q(1) == 1 - slo_violation_ratio of outputs/derived/main/reps.csv, same n
    --CoExit vs COMPARED_METHODS, family all--------------------------> theta_sensitivity.csv (quality_sens.table)
    --mean paired Q_a(theta) - Q_b(theta) per cell, grid theta_step--> theta* per cell --> min, max --> 13 PaperNumber
```

Q(theta) of a run = (n_t + theta n_f) / n: n = measured requests (not warm-up), n_t and n_f = requests on time
(outcome complete, t_done <= t_deadline) at the final and the shallow exit of their run type. The floor and target
exits come from the plan.json of the run. theta* of a pair (a, b) in a cell = first zero of the linear
interpolation of the mean paired difference over the grid, paired by (rep, seed) (quality_sens.break_even). Q is
linear in theta, so the grid root equals the exact root of lp_paired and a2_requests.

| Key (results_rest.) | Pair, family, cells | Statistic | Legacy source |
|---|---|---|---|
| theta_min, theta_max, theta_grid_step | grid 0, theta_step, ..., 1 | first, last, step | quality_sens.py:42 |
| theta_star_es_b_min/max | CoExit - EdgeServing, all, mix B | min, max of theta* | quality_sens.py:156-178 |
| theta_es_lp_lower_max | CoExit - EdgeServing-LP, all, mix B | largest grid theta with the CI below 0 up to it, all cells | lp_paired.py:84-102 |
| theta_star_es_lp_b_min/max | CoExit - EdgeServing-LP, all, mix B | min, max of theta* | lp_paired.py:84-102 |
| theta_quality_es_lp_bert_yolo | CoExit - EdgeServing-LP, bert and yolo, mix B | min of theta* (none skipped) | a2_requests.py:500-520 |
| theta_star_ae_coexit_min/max | CoExit - All-Early, all, every cell | min, max of theta* | quality_sens.py:156-178 |
| theta_star_ae_es_lp_min/max | EdgeServing-LP - All-Early, all, every cell | min, max of theta* | lp_paired.py:84-107 |

The legacy lp_paired script tested theta_es_lp_lower_max on its own grid 0, 0.25, 0.5, 0.75, 0.97, 1. That grid is
not in configs/, so this module tests the configured theta grid (the grid of the fig:run3-theta caption).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Sequence
from typing import Any

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import DERIVED, BuildContext
from coexit.analysis.raw_runs import RunRef
from coexit.core.config import (
    ALL_EARLY,
    ALL_FINAL,
    COEXIT,
    COEXIT_UNRESTRICTED,
    DEADLINE_GREEDY,
    EDGESERVING,
    EDGESERVING_LP,
)
from coexit.core.intervals import mean_ci, paired_diff_ci
from coexit.core.records import PaperNumber
from coexit.core.request_types import ContractError, parse_type_id
from coexit.shared.files import fmt_repr, read_csv, write_csv_atomic

log = logging.getLogger(__name__)

STEP = "numbers_theta"
OUT_CSV = f"{DERIVED}/theta/theta_sensitivity.csv"
KEY = "results_rest."
COMPARED_METHODS = (EDGESERVING, ALL_EARLY, DEADLINE_GREEDY, COEXIT_UNRESTRICTED, ALL_FINAL)
"""Methods of the theta_sensitivity table, compared with COEXIT in this order (legacy quality_sens.py:43-44)."""
COLS = (
    "kind", "mix", "arrival", "cv_a", "rho", "method", "other", "rep", "seed", "n", "theta", "value", "ci_lo",
    "ci_hi",
)  # fmt: skip
"""Columns of theta_sensitivity.csv (legacy quality_sens.py:46-47)."""
TOL = 1e-9
"""Largest allowed |Q(1) - (1 - slo_violation_ratio)| (legacy quality_sens.py:45)."""
_QS = "7cd1616 exp2/analyze/quality_sens.py"
_LP = "idea/exp2_queue_or_run/lp_results/lp_paired.py"
_A2 = "idea/exp2_queue_or_run/r1/a2_requests.py"

OnTimeCounts = tuple[int, int, int]
"""(n measured, n on time at the final exit, n on time at the shallow exit) of one run and family."""
GridCell = tuple[str, str, float, float]
"""(mix, arrival, cv_a, rho)."""
Runs = dict[tuple[str, GridCell, str], dict[tuple[int, int], OnTimeCounts]]
"""(method, cell, family) -> {(rep, seed): counts}, the runs in runs.csv order."""
Row = dict[str, Any]


# ------------------------------------------------------------------------------------------- score
def theta_grid(step: float) -> tuple[float, ...]:
    """Return the grid 0, step, ..., 1 as i / n (legacy THETAS = i / 10, quality_sens.py:42).

    Raises:
        ContractError: 1 is not a whole number of steps.
    """
    n = round(1 / step)
    if n < 1 or not math.isclose(n * step, 1, abs_tol=TOL):
        raise ContractError(f"{STEP}: theta_step {step!r} does not divide [0, 1] into whole steps")
    return tuple(i / n for i in range(n + 1))


def q_score(c: OnTimeCounts, theta: float) -> float:
    """Return Q(theta) = (n_t + theta n_f) / n of one run (legacy quality_sens.py:72-75)."""
    n, nt, nf = c
    return (nt + theta * nf) / n


def break_even(thetas: Sequence[float], diffs: Sequence[float]) -> float | None:
    """Return the first theta where the linear interpolation of diffs is 0; None without a sign change.

    Verbatim port of the legacy quality_sens.py:78-86.
    """
    for i, (t0, d0) in enumerate(zip(thetas, diffs, strict=True)):
        if d0 == 0:
            return t0
        if i + 1 < len(thetas) and d0 * diffs[i + 1] < 0:
            t1, d1 = thetas[i + 1], diffs[i + 1]
            return t0 + (t1 - t0) * d0 / (d0 - d1)
    return None


# ------------------------------------------------------------------------------------------- data
def _exits(ref: RunRef) -> dict[str, tuple[int, int]]:
    """Return {family: (floor exit, target exit)} of a run from its plan.json."""
    plan = json.loads((ref.path / "plan.json").read_text(encoding="utf-8"))
    if ref.legacy:
        return {fam: (floor, target) for fam, (floor, target) in plan["session"]["exits"].items()}
    return {fam: (c["floor_exit"], c["target_exit"]) for fam, c in plan["families"].items()}


def counts(rows: Iterable[Row], exits: dict[str, tuple[int, int]], cid: str) -> dict[str, OnTimeCounts]:
    """Return {family and "all": counts} of the measured rows of one run (legacy quality_sens.py:53-69).

    Raises:
        ContractError: An on-time request ran at neither exit, or the run has no measured request.
    """
    acc: dict[str, list[int]] = {}
    for r in rows:
        if r["is_warmup"]:
            continue
        dl = r["t_deadline_ns"]
        hit_t = hit_f = 0
        if r["outcome"] == "complete" and (dl is None or r["t_done_ns"] <= dl):
            fam, ex = parse_type_id(r["run_type_id"])
            floor, target = exits[fam]
            if ex not in (floor, target):
                raise ContractError(
                    f"{cid} {r['req_id']}: run exit {ex} is neither floor {floor} nor target {target}"
                )
            hit_t, hit_f = int(ex == target), int(ex == floor)
        for key in (r["family"], "all"):
            c = acc.setdefault(key, [0, 0, 0])
            c[0], c[1], c[2] = c[0] + 1, c[1] + hit_t, c[2] + hit_f
    if "all" not in acc:
        raise ContractError(f"{cid}: no measured request")
    return {k: (n, nt, nf) for k, (n, nt, nf) in acc.items()}


def _cell(r: Row) -> GridCell:
    return r["mix"], r["arrival"], float(r["cv_a"]), float(r["rho"])


def load_runs(ctx: BuildContext) -> tuple[Runs, int]:
    """Return the counts of every kept run of runs.csv of the step set, and the request rows read.

    Raises:
        ContractError: A kept run of an unknown session, or a (method, cell, rep, seed) seen twice.
    """
    refs = {r.session_id: r for r in raw_runs.runs(ctx.cfg, ctx.set_name, ctx.root / "data" / "raw")}
    exits = {sid: _exits(ref) for sid, ref in refs.items()}
    out: Runs = {}
    n_rows = 0
    for run in read_csv(ctx.root / DERIVED / ctx.set_name / "runs.csv"):
        if run["kept"] != "1":
            continue
        if run["session_id"] not in refs:
            raise ContractError(f"{STEP}: runs.csv session {run['session_id']} is not in set {ctx.set_name}")
        sid, cid = run["session_id"], run["condition_id"]
        rows = list(raw_runs.rows(refs[sid], cid))
        n_rows += len(rows)
        rk = (int(run["rep"]), int(run["seed"]))
        for fam, c in counts(rows, exits[sid], cid).items():
            by = out.setdefault((run["method"], _cell(run), fam), {})
            if rk in by:
                raise ContractError(f"{STEP}: {run['method']} {_cell(run)} rep, seed {rk} kept twice")
            by[rk] = c
    return out, n_rows


def max_score_violation_gap(by: Runs, reps: Iterable[Row]) -> float:
    """Return max |Q(1) - (1 - slo_violation_ratio)| over every run and family (legacy quality_sens.py:120-137).

    Raises:
        ContractError: The run sets differ, an n differs, or a difference exceeds TOL.
    """
    want = {(r["method"], _cell(r), r["family"], int(r["rep"]), int(r["seed"])): r for r in reps}
    got = {(m, cell, fam, *k): c for (m, cell, fam), d in by.items() for k, c in d.items()}
    if set(want) != set(got):
        only = sorted(set(got) ^ set(want), key=str)
        raise ContractError(f"{STEP}: {len(only)} runs differ between the rows and reps.csv, first {only[0]}")
    worst = 0.0
    for key, c in got.items():
        err = abs(q_score(c, 1) - (1 - float(want[key]["slo_violation_ratio"])))
        if int(want[key]["n"]) != c[0] or err > TOL:
            raise ContractError(f"{STEP}: {key}: Q(1) {q_score(c, 1)!r} vs reps.csv, n {c[0]}")
        worst = max(worst, err)
    return worst


# ------------------------------------------------------------------------------------------- pairs
def paired(
    by: Runs, a: str, b: str, cell: GridCell, fam: str, grid: Sequence[float]
) -> tuple[int, list[tuple]]:
    """Return (pairs, [(mean, lo, hi) of Q_a - Q_b per theta]) over the shared (rep, seed) of one cell.

    One pair gives (difference, None, None) (legacy quality_sens.py:167-175); no pair gives (0, []).
    """
    ra, rb = by.get((a, cell, fam), {}), by.get((b, cell, fam), {})
    keys = sorted(set(ra) & set(rb))
    out = []
    for th in grid if keys else ():
        qa, qb = [q_score(ra[k], th) for k in keys], [q_score(rb[k], th) for k in keys]
        out.append(paired_diff_ci(qa, qb) if len(keys) >= 2 else (qa[0] - qb[0], None, None))
    return len(keys), out


def _cells(by: Runs, a: str, b: str, fam: str, mix: str | None) -> list[GridCell]:
    """Return the sorted cells where both methods ran (of one mix, or every mix for None)."""
    both = {c for (m, c, f) in by if m == a and f == fam} & {c for (m, c, f) in by if m == b and f == fam}
    return sorted(c for c in both if mix is None or c[0] == mix)


def theta_stars(by: Runs, a: str, b: str, grid: Sequence[float], fam: str, mix: str | None) -> list[float]:
    """Return theta* of a versus b in every cell that has one (cells without a sign change are left out)."""
    stars = [
        break_even(grid, [d[0] for d in paired(by, a, b, c, fam, grid)[1]])
        for c in _cells(by, a, b, fam, mix)
    ]
    return [t for t in stars if t is not None]


def max_theta_below_zero(by: Runs, a: str, b: str, mix: str, grid: Sequence[float]) -> float:
    """Return the largest grid theta up to which the 95 % CI of mean paired Q_a - Q_b lies below 0 in every cell.

    The CI of every grid theta up to the result lies below 0 in every cell of mix (legacy lp_paired.py:96-99:
    mean negative and |mean| > half width).

    Raises:
        ContractError: The CI is not below 0 at theta = 0 in some cell, or no cell has two pairs.
    """
    diffs = [paired(by, a, b, c, "all", grid)[1] for c in _cells(by, a, b, "all", mix)]
    best = None
    for i, th in enumerate(grid):
        if not diffs or not all(d[i][2] is not None and d[i][2] < 0 for d in diffs):
            break
        best = th
    if best is None:
        raise ContractError(f"{STEP}: {a} - {b} in mix {mix}: the CI is not below 0 at the first theta")
    return best


# ------------------------------------------------------------------------------------------- table
def _row(kind: str, cell: GridCell, method: str, **kw: Any) -> Row:
    mix, arrival, cv_a, rho = cell
    base = {"kind": kind, "mix": mix, "arrival": arrival, "cv_a": cv_a, "rho": rho, "method": method}
    return {**dict.fromkeys(COLS), **base, **kw}


def _method_rows(
    cell: GridCell, method: str, runs: dict[tuple[int, int], OnTimeCounts], grid: Sequence[float]
) -> list[Row]:
    """Return the kind run and kind mean rows of one method in one cell (legacy quality_sens.py:158-164)."""
    out = [
        _row("run", cell, method, rep=rep, seed=seed, n=c[0], theta=th, value=q_score(c, th))
        for (rep, seed), c in sorted(runs.items())
        for th in grid
    ]
    for th in grid:
        xs = [q_score(c, th) for c in runs.values()]
        m, lo, hi = mean_ci(xs) if len(xs) >= 2 else (xs[0], None, None)
        out.append(_row("mean", cell, method, n=len(xs), theta=th, value=m, ci_lo=lo, ci_hi=hi))
    return out


def table(by: Runs, grid: Sequence[float]) -> list[Row]:
    """Return the theta_sensitivity.csv rows: kinds run, mean, diff and theta_star (legacy quality_sens.py:144-178).

    Only COEXIT and COMPARED_METHODS enter the table, family "all".
    """
    methods = (COEXIT, *COMPARED_METHODS)
    out: list[Row] = []
    for cell in sorted({c for (m, c, f) in by if f == "all" and m in methods}):
        for m in sorted({m for (m, c, f) in by if c == cell and f == "all" and m in methods}):
            out += _method_rows(cell, m, by[(m, cell, "all")], grid)
        for other in COMPARED_METHODS:
            n, diffs = paired(by, COEXIT, other, cell, "all", grid)
            if not n:
                continue
            out += [
                _row("diff", cell, COEXIT, other=other, n=n, theta=th, value=d[0], ci_lo=d[1], ci_hi=d[2])
                for th, d in zip(grid, diffs, strict=True)
            ]
            ts = break_even(grid, [d[0] for d in diffs])
            out.append(_row("theta_star", cell, COEXIT, other=other, n=n, value="none" if ts is None else ts))
    return out


# ------------------------------------------------------------------------------------------- numbers
def _num(key: str, value: float, fmt: str, source: str) -> PaperNumber:
    return PaperNumber(
        key=KEY + key, value=value, fmt=fmt, printed=format(value, fmt), source=f"{STEP}: {source}"
    )


def _min_max(key: str, values: Sequence[float], source: str) -> list[PaperNumber]:
    """Return <key>_min and <key>_max of values, rounded .2f."""
    if not values:
        raise ContractError(f"{STEP}: no theta* for {key}")
    return [_num(f"{key}_min", min(values), ".2f", source), _num(f"{key}_max", max(values), ".2f", source)]


def numbers(by: Runs, grid: Sequence[float], step: float) -> list[PaperNumber]:
    """Return the 13 theta numbers, in the order of tests/golden/paper_numbers/results_rest.toml."""
    bert_yolo = [
        t for fam in ("bert", "yolo") for t in theta_stars(by, COEXIT, EDGESERVING_LP, grid, fam, "B")
    ]
    if not bert_yolo:
        raise ContractError(f"{STEP}: no BERT or YOLO theta* of {COEXIT} versus {EDGESERVING_LP} in mix B")
    return [
        _num("theta_min", grid[0], "g", f"{_QS}:42 (THETAS, configs/analysis.toml theta_step)"),
        _num("theta_max", grid[-1], "g", f"{_QS}:42 (THETAS)"),
        _num("theta_grid_step", step, "g", f"{_QS}:42 (THETAS), configs/analysis.toml theta_step"),
        *_min_max(
            "theta_star_es_b", theta_stars(by, COEXIT, EDGESERVING, grid, "all", "B"), f"{_QS}:156-178"
        ),
        _num(
            "theta_es_lp_lower_max",
            max_theta_below_zero(by, COEXIT, EDGESERVING_LP, "B", grid),
            ".2f",
            f"{_LP}:84-102 (on the theta grid)",
        ),
        *_min_max(
            "theta_star_es_lp_b", theta_stars(by, COEXIT, EDGESERVING_LP, grid, "all", "B"), f"{_LP}:84-102"
        ),
        _num("theta_quality_es_lp_bert_yolo", min(bert_yolo), ".2f", f"{_A2}:500-520 (theta_pair), :646-681"),
        *_min_max(
            "theta_star_ae_coexit", theta_stars(by, COEXIT, ALL_EARLY, grid, "all", None), f"{_QS}:156-178"
        ),
        *_min_max(
            "theta_star_ae_es_lp",
            theta_stars(by, EDGESERVING_LP, ALL_EARLY, grid, "all", None),
            f"{_LP}:84-107",
        ),
    ]


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Write outputs/derived/theta/theta_sensitivity.csv and return the theta numbers.

    Args:
        ctx: Build context; ctx.set_name is the set of the main runs.

    Returns:
        One PaperNumber per data and config key of the module theta.
    """
    grid = theta_grid(ctx.cfg.theta_step)
    by, n_rows = load_runs(ctx)
    worst = max_score_violation_gap(by, read_csv(ctx.root / DERIVED / ctx.set_name / "reps.csv"))
    rows = table(by, grid)
    write_csv_atomic(ctx.root / OUT_CSV, COLS, rows, fmt_repr)
    out = numbers(by, grid, ctx.cfg.theta_step)
    fields = {"runs": len({(m, c, *k) for (m, c, _), d in by.items() for k in d}), "rows_in": n_rows,
              "q1_max_abs_diff": worst, "table_rows": len(rows), "numbers": len(out)}  # fmt: skip
    log.info(STEP, extra={"fields": fields})
    return out
