"""Pilot metrics of one run (reps.csv rows) and their summary over repeats (summary.csv rows).

Python 3.10. Verbatim port of the legacy exp2/model/coexit_pilot.py of build dfb57f0 (:69-71, :88-134, :270-348),
split out of the module that imports the simulator. The board runs (analysis) and the simulator runner use it.

    request rows --run_metrics--> {family: block, "all": block} --caller adds the key columns--> reps.csv rows
    reps.csv rows (str cells) --complete_runs--> --summarize--> summary.csv rows

| Metric (one block) | Definition (legacy contracts "Pilot metrics") |
|---|---|
| success | outcome complete and t_done_ns <= t_deadline_ns (no deadline: complete) |
| R | t_done - t_arrival in s; an expired request counts R = t_deadline - t_arrival |
| p95_R_s, p99_R_s | coexit.core.intervals.percentile_nearest_rank of R; mean_R_s = math.fsum(R) / n |
| mean_norm_depth | sum over successes of depth(run type) / depth(arrival type), divided by n |
| share_floor | admitted requests that ran the floor exit / admitted requests (None if none) |

Request rows carry the fields of coexit.core.records.RequestRow: family, arrival_type_id, run_type_id (None when
the request never ran), outcome, t_arrival_ns, t_deadline_ns, t_done_ns. A family with no measured request gets
n 0 and None rates. summarize reads the cells as text (as written by shared.files.fmt_repr), groups the complete
runs by GROUP_COLS in first-seen order and pairs repeats with the baseline by (rep, seed). Means of 2 or more
values use numpy (mean_ci); a single value uses math.fsum. Writing summarize rows with shared.files.fmt_repr
gives the legacy summary.csv bytes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from coexit.core.intervals import mean_ci, paired_diff_ci, percentile_nearest_rank
from coexit.core.request_types import ContractError, backbone_depth, parse_type_id, type_id

REPS_COLS = (
    "method", "mix", "arrival", "cv_a", "rho", "rate_per_s", "deadline_scale", "rep", "seed", "family", "deadline_s",
    "n", "n_success", "slo_violation_ratio", "p95_R_s", "p99_R_s", "mean_R_s", "mean_norm_depth", "share_floor",
    "n_admitted", "n_complete_late", "n_truncated", "n_miss", "n_expired", "sim_runtime_s",
)  # fmt: skip
"""Columns of reps.csv (legacy contracts.COEXIT_PILOT_COLS, contracts.py:1072-1075)."""
SUMMARY_COLS = (
    "method", "mix", "arrival", "cv_a", "rho", "deadline_scale", "family", "n_reps", "viol_mean", "viol_ci_lo",
    "viol_ci_hi", "depth_mean", "depth_ci_lo", "depth_ci_hi", "p95_R_s_mean", "p99_R_s_mean", "share_floor_mean",
    "d_viol_vs_edgeserving_mean", "d_viol_vs_edgeserving_lo", "d_viol_vs_edgeserving_hi",
)  # fmt: skip
"""Columns of summary.csv (legacy contracts.COEXIT_SUMMARY_COLS, contracts.py:1076-1079)."""
KEY_COLS = ("method", "mix", "arrival", "cv_a", "rho", "deadline_scale", "rep", "seed")
"""Columns that identify one run (one simulation or one board condition)."""
GROUP_COLS = ("method", "mix", "arrival", "cv_a", "rho", "deadline_scale", "family")
"""Columns of one summary row: a run key without rep and seed, plus the family."""
BASELINE = "edgeserving"
"""Method that d_viol_vs_edgeserving compares against."""
_NS = 1e9

Row = Mapping[str, Any]


def _empty_group_metrics(n: int) -> dict[str, Any]:
    return {
        "n": n, "n_success": 0, "slo_violation_ratio": None, "p95_R_s": None, "p99_R_s": None, "mean_R_s": None,
        "mean_norm_depth": None, "share_floor": None, "n_admitted": 0, "n_complete_late": 0, "n_truncated": 0,
        "n_miss": 0, "n_expired": 0,
    }  # fmt: skip


def _group_metrics(rows: Sequence[Row], shallow_types: Mapping[str, str]) -> dict[str, Any]:
    """Return the pilot metrics of one group of measured request rows (legacy coexit_pilot.py:88-120)."""
    out = _empty_group_metrics(len(rows))
    if not rows:
        return out
    response_times_s, depth_sum, n_floor = [], 0.0, 0
    counts = {"expired_in_queue": "n_expired", "truncated": "n_truncated", "miss": "n_miss"}
    for r in rows:
        outcome, deadline_ns = r["outcome"], r["t_deadline_ns"]
        response_times_s.append(
            ((deadline_ns if outcome == "expired_in_queue" else r["t_done_ns"]) - r["t_arrival_ns"]) / _NS
        )
        if outcome in counts:
            out[counts[outcome]] += 1
        run = r["run_type_id"]
        if run is not None:
            out["n_admitted"] += 1
            n_floor += run == shallow_types[r["family"]]
        if outcome != "complete":
            continue
        if deadline_ns is None or r["t_done_ns"] <= deadline_ns:
            out["n_success"] += 1
            depth_sum += backbone_depth(*parse_type_id(run)) / backbone_depth(
                *parse_type_id(r["arrival_type_id"])
            )
        else:
            out["n_complete_late"] += 1
    n = len(rows)
    srt = sorted(response_times_s)
    out.update(
        slo_violation_ratio=1.0 - out["n_success"] / n,
        p95_R_s=percentile_nearest_rank(srt, 0.95),
        p99_R_s=percentile_nearest_rank(srt, 0.99),
        mean_R_s=math.fsum(response_times_s) / n,
        mean_norm_depth=depth_sum / n,
        share_floor=n_floor / out["n_admitted"] if out["n_admitted"] else None,
    )
    return out


def run_metrics(
    rows: Iterable[Row], n_warmup: int, floor_exits: Mapping[str, int]
) -> dict[str, dict[str, Any]]:
    """Return {family: block for each family of floor_exits, "all": block} of the request rows of one run.

    The first n_warmup rows in arrival order (stable sort on t_arrival_ns) are warm-up and are left out.

    Args:
        rows: Request rows with the RequestRow fields listed in the module docstring.
        n_warmup: Number of warm-up rows.
        floor_exits: {family: floor exit} of the families of the workload, in the order of the output.

    Raises:
        ContractError: A row has no run_type_id key.
    """
    srt = sorted(rows, key=lambda r: r["t_arrival_ns"])
    missing = [r.get("req_id") for r in srt if "run_type_id" not in r]
    if missing:
        raise ContractError(f"{len(missing)} request rows have no run_type_id (first {missing[0]!r})")
    shallow_types = {fam: type_id(fam, ex) for fam, ex in floor_exits.items()}
    measured = srt[n_warmup:]
    out = {
        fam: _group_metrics([r for r in measured if r["family"] == fam], shallow_types)
        for fam in shallow_types
    }
    out["all"] = _group_metrics(measured, shallow_types)
    return out


def _key(row: Row) -> tuple[Any, ...]:
    return tuple(row[c] for c in KEY_COLS)


def complete_runs(rep_rows: Iterable[Row]) -> tuple[list[Row], set[tuple[Any, ...]]]:
    """Return (rows of the complete runs, their KEY_COLS keys) of reps.csv rows (legacy coexit_pilot.py:274-289).

    A run is complete when its "all" row has a non-empty sim_runtime_s. The reader must drop lines of the wrong
    width first (legacy :286).
    """
    rows = list(rep_rows)
    done = {_key(r) for r in rows if r["family"] == "all" and r["sim_runtime_s"] != ""}
    return [r for r in rows if _key(r) in done], done


def _nums(rows: Iterable[Row], col: str) -> list[float]:
    return [float(r[col]) for r in rows if r[col] != ""]


def _mean(xs: Sequence[float]) -> float | None:
    return math.fsum(xs) / len(xs) if xs else None


def _mean_and_ci(xs: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    return mean_ci(xs) if len(xs) >= 2 else (_mean(xs), None, None)


def _diff_vs_baseline(mine: Mapping[Any, float], base: Mapping[Any, float]) -> tuple[Any, Any, Any]:
    """Return (mean, lo, hi) of the violation of mine minus the baseline, paired by (rep, seed)."""
    pairs = sorted(set(mine) & set(base), key=lambda k: (int(k[0]), int(k[1])))
    a, b = [mine[k] for k in pairs], [base[k] for k in pairs]
    if len(pairs) >= 2:
        return paired_diff_ci(a, b)
    return (a[0] - b[0] if pairs else None), None, None


def summarize(rep_rows: Iterable[Row]) -> list[dict[str, Any]]:
    """Return the summary.csv rows (keys SUMMARY_COLS) of the complete runs in reps.csv rows.

    Args:
        rep_rows: reps.csv rows with text cells ("" = empty), e.g. shared.files.read_csv output.

    Raises:
        ContractError: No complete run.
    """
    rows = complete_runs(rep_rows)[0]
    if not rows:
        raise ContractError("reps rows hold no complete run to summarize")
    groups: dict[tuple[Any, ...], list[Row]] = {}
    for r in rows:
        groups.setdefault(tuple(r[c] for c in GROUP_COLS), []).append(r)
    viol = {
        g: {
            (r["rep"], r["seed"]): float(r["slo_violation_ratio"])
            for r in rs
            if r["slo_violation_ratio"] != ""
        }
        for g, rs in groups.items()
    }
    out = []
    for g, rs in groups.items():
        d = _diff_vs_baseline(viol[g], viol.get((BASELINE, *g[1:]), {}))
        viol_ci, depth_ci = (
            _mean_and_ci(_nums(rs, "slo_violation_ratio")),
            _mean_and_ci(_nums(rs, "mean_norm_depth")),
        )
        row = dict(
            zip(GROUP_COLS, g, strict=True), n_reps=len(rs), viol_mean=viol_ci[0], viol_ci_lo=viol_ci[1], viol_ci_hi=viol_ci[2],
            depth_mean=depth_ci[0], depth_ci_lo=depth_ci[1], depth_ci_hi=depth_ci[2],
            p95_R_s_mean=_mean(_nums(rs, "p95_R_s")), p99_R_s_mean=_mean(_nums(rs, "p99_R_s")),
            share_floor_mean=_mean(_nums(rs, "share_floor")), d_viol_vs_edgeserving_mean=d[0],
            d_viol_vs_edgeserving_lo=d[1], d_viol_vs_edgeserving_hi=d[2],
        )  # fmt: skip
        out.append({c: row[c] for c in SUMMARY_COLS})
    return out
