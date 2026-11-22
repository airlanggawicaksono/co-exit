"""Board-run analysis of one analysis set: runs.csv, reps.csv, summary.csv and lp.csv (PLAN_v1 sec. 1.3, 2.7).

Port of the legacy exp2/analyze/run3.py of build dfb57f0 (:47-217, :272-310). The simulator comparison
(compare.csv, :219-269) is dropped. lp.csv counts measured requests only (monorepo commit 0c98ee4, the
analysis_*_nowarm golden files).

```
configs/analysis.toml sets.<set>.runs (in order) --raw_runs.conditions (sorted id), open only--> runs.csv row
    kept condition --raw_runs.rows--> core.metrics.run_metrics --> reps.csv rows (workload families, then "all")
    reps.csv rows as text --core.metrics.summarize--> summary.csv rows
    kept condition whose rows carry pauses (an LP method) --> lp.csv row
```

| File | One row per | Rule (legacy run3.py) |
|---|---|---|
| runs.csv | open condition | kept 0: invalid:<reason>, invalid:no t_mono_end_ns, duplicate (:204-209) |
| reps.csv | kept condition and family, then "all" | deadline_scale 1.0, sim_runtime_s = wall_s (:175-197) |
| summary.csv | method, cell and family | core.metrics.summarize of the reps.csv text cells (:299) |
| lp.csv | kept LP condition | measured rows; admits, dones, n_overlap of every row (:141-172) |

| Column | Definition |
|---|---|
| screen columns | clocks.csv rows in [t_mono_start + settle_s, t_mono_end], manifest GPU and EMC level |
| p99_arrival_lag_ms | p99 nearest rank of t_arrival_actual - t_arrival in ms (:198-199) |
| p99_dispatch_ms | p99 nearest rank of t_srv_recv - t_admit in ms (:200) |
| deadline_s | the one relative deadline of the family; empty on "all" (:76-86) |
| share_floor | floor exit of the run plan: legacy session.exits[fam][0], new families.<fam>.floor_exit |

The screen columns port the legacy exp2/analyze/screen.py:24-39 (run3.py:184-187).

Cells are written with shared.files.fmt_repr (legacy coexit_pilot._fmt), so the bytes equal the legacy files.
Duplicate condition ids: the runs of a set come in configs/analysis.toml order, conditions by id, and the
first kept copy wins. lp.csv holds only its header when no kept condition carries pauses.
"""

from __future__ import annotations

import bisect
import json
import logging
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import DERIVED, BuildContext, StepResult
from coexit.analysis.ingest import stored_name
from coexit.analysis.raw_runs import RunRef
from coexit.core.intervals import percentile_nearest_rank
from coexit.core.metrics import REPS_COLS, SUMMARY_COLS, run_metrics, summarize
from coexit.core.records import Manifest
from coexit.core.request_types import ContractError, parse_type_id
from coexit.shared.files import fmt_repr, read_csv, write_csv_atomic

log = logging.getLogger(__name__)

RUNS_COLS = (
    "session_id", "condition_id", "method", "mix", "arrival", "cv_a", "rho", "rep", "seed", "kept", "reason",
    "n_rows", "n_error", "screen_ok", "gpu_lock_frac", "emc_lock_frac", "max_tj_c", "min_mem_available_mb",
    "p99_arrival_lag_ms", "p99_dispatch_ms", "wall_s",
)  # fmt: skip
"""Columns of runs.csv (legacy contracts.RUN3_RUNS_COLS, contracts.py:1080-1083)."""
LP_COLS = (
    "session_id", "condition_id", "method", "mix", "arrival", "cv_a", "rho", "rep", "seed", "n_llama",
    "n_paused_requests", "n_pauses", "n_empty_pauses", "paused_ms_p50", "paused_ms_max",
    "boundary_wait_ms_p50", "boundary_wait_ms_p95", "boundary_wait_ms_max", "handoff_ms_p50",
    "handoff_ms_p95", "resume_gap_ms_p50", "resume_gap_ms_p95", "first_token_penalty_ms_p50",
    "first_token_penalty_ms_p95", "n_overlap",
)  # fmt: skip
"""Columns of lp.csv (legacy contracts.RUN3_LP_COLS, contracts.py:1084-1088)."""
DEADLINE_SCALE = 1.0
"""Board runs use the plan deadlines unscaled (legacy run3.py:48)."""
SCREEN_GPU_LOCK_MIN = 0.99
"""screen_ok needs at least this share of clock rows at the pinned GPU level (legacy contracts.py:347)."""
SCREEN_EMC_LOCK_MIN = 0.99
"""screen_ok needs at least this share of logged EMC rows at the EMC level (legacy contracts.py:347)."""
SCREEN_LOCK_TOL_MHZ = 1.0
"""A clock row is at the level when it lies within this many MHz (legacy contracts.py:347)."""
SCREEN_TJ_COL = "temp_tj_thermal_mc"
"""Junction temperature column; without it max_tj_c is the max of all temp_ columns (contracts.py:348)."""
_SCREEN_COLS = ("screen_ok", "gpu_lock_frac", "emc_lock_frac", "max_tj_c", "min_mem_available_mb")
_CLOCK_COLS = ("t_mono_ns", "gpu_cur_hz", "emc_mhz", "mem_available_kb")
_NS = 1e9
_MS = 1e6

Row = dict[str, Any]


# ------------------------------------------------------------------------------------------- screen
def _parse_csv_value(text: str | None) -> int | float | None:
    if text is None or text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return float(text)


def _read_clocks(ref: RunRef) -> list[Row]:
    """Return the typed clock rows of a run (empty cell = None); [] when the run has no clocks.csv."""
    path = ref.path / stored_name("telemetry/clocks.csv")
    if not path.is_file():
        return []
    return [
        {k: _parse_csv_value(v) for k, v in row.items() if k in _CLOCK_COLS or k.startswith("temp_")}
        for row in read_csv(path)
    ]


def _lock_frac(rows: Sequence[Row], key: str, scale: float, target: float | None) -> float | None:
    vals = [r[key] / scale for r in rows if r.get(key) is not None]
    if target is None or not vals:
        return None
    return sum(1 for v in vals if abs(v - target) <= SCREEN_LOCK_TOL_MHZ) / len(vals)


def _max_tj_c(rows: Sequence[Row]) -> float | None:
    vals = [r[SCREEN_TJ_COL] for r in rows if r.get(SCREEN_TJ_COL) is not None]
    if not vals:
        vals = [v for r in rows for k, v in r.items() if k.startswith("temp_") and v is not None]
    return max(vals) / 1000 if vals else None


def _clock_screen(clocks: Sequence[Row], t0_ns: int, t1_ns: int, gpu_mhz: int, emc_mhz: float | None) -> Row:
    """Return the runs.csv screen columns of the clock rows with t0_ns <= t_mono_ns <= t1_ns."""
    rows = [r for r in clocks if t0_ns <= r["t_mono_ns"] <= t1_ns]
    gpu = _lock_frac(rows, "gpu_cur_hz", _MS, gpu_mhz)
    emc = _lock_frac(rows, "emc_mhz", 1.0, emc_mhz)
    mem = [r["mem_available_kb"] for r in rows if r.get("mem_available_kb") is not None]
    ok = (
        bool(rows)
        and (gpu is None or gpu >= SCREEN_GPU_LOCK_MIN)
        and (emc is None or emc >= SCREEN_EMC_LOCK_MIN)
    )
    return {
        "screen_ok": 1 if ok else 0, "gpu_lock_frac": gpu, "emc_lock_frac": emc, "max_tj_c": _max_tj_c(rows),
        "min_mem_available_mb": min(mem) / 1024 if mem else None,
    }  # fmt: skip


# ------------------------------------------------------------------------------------------- lp
def _ms(xs: Sequence[float], q: float | None = None) -> float | None:
    """Return the nearest-rank quantile q of ns values (q None: the max) in ms; None when xs is empty."""
    if not xs:
        return None
    return (max(xs) if q is None else percentile_nearest_rank(xs, q)) / _MS


def _first_token_penalties(r: Row) -> list[float]:
    """Return the first-token penalty in ns of every closed pause of row r (run3.py:101-110).

    Penalty = (ckpt time of token k + 1 - t_resume) - the median gap between consecutive token checkpoints
    with no pause between them; token 1 (prefill) is excluded from the gaps.
    """
    t = dict(r["ckpt"])
    after = {p[0] + 1 for p in r["pauses"]}
    gaps = [t[j] - t[j - 1] for j in t if j >= 2 and j - 1 in t and j not in after]
    if not gaps:
        return []
    med = statistics.median(gaps)
    return [t[k + 1] - tr - med for k, _, _, tr in r["pauses"] if tr is not None and k + 1 in t]


def _segments(r: Row) -> list[tuple[int, int]]:
    """Return [t_start_ns, t_end_ns] of row r minus its pause intervals; [] when either end is null."""
    a, b = r["t_start_ns"], r["t_end_ns"]
    if a is None or b is None:
        return []
    segs = []
    for _, _, tp, tr in r["pauses"]:
        segs.append((a, tp))
        if tr is None:
            return segs
        a = tr
    return [*segs, (a, b)]


def _n_overlap(rows: Sequence[Row]) -> int:
    """Return the number of row pairs whose segments overlap (touching ends do not)."""
    segs = sorted((a, b, i) for i, r in enumerate(rows) for a, b in _segments(r) if a < b)
    pairs = set()
    for n, (_, b, i) in enumerate(segs):
        for m in range(n + 1, len(segs)):
            a2, _, j = segs[m]
            if a2 >= b:
                break
            if j != i:
                pairs.add((min(i, j), max(i, j)))
    return len(pairs)


def _pause_times(
    paused: Sequence[Row], admits: Sequence[int], dones: Sequence[int]
) -> tuple[list[int], list[int], list[int], int]:
    """Return (boundary waits, handoffs, resume gaps in ns, empty pauses) of the pauses (run3.py:153-164)."""
    wait: list[int] = []
    hand: list[int] = []
    gap: list[int] = []
    n_empty = 0
    for r in paused:
        for _, t_req, tp, tr in r["pauses"]:
            wait.append(tp - t_req)
            if tr is None:
                continue
            i = bisect.bisect_left(admits, tp)
            if i == len(admits) or admits[i] > tr:
                n_empty += 1
                continue
            hand.append(admits[i] - tp)
            j = bisect.bisect_right(dones, tr)
            if j and dones[j - 1] >= tp:
                gap.append(tr - dones[j - 1])
    return wait, hand, gap, n_empty


def _preemption_row(run: Row, rows: Sequence[Row]) -> Row:
    """Return the lp.csv row of one LP condition (run3.py:141-172).

    Request values come from the measured rows; admits, dones and n_overlap from every row.
    """
    admits = sorted(r["t_admit_ns"] for r in rows if r["t_admit_ns"] is not None)
    dones = sorted(r["t_done_ns"] for r in rows if r["t_admit_ns"] is not None)
    meas = [r for r in rows if not r["is_warmup"]]
    paused = [r for r in meas if r["pauses"]]
    per_req, first_token_penalties = [], []
    for r in paused:
        closed = [tr - tp for _, _, tp, tr in r["pauses"] if tr is not None]
        per_req += [sum(closed)] if closed else []
        first_token_penalties += _first_token_penalties(r)
    wait, hand, gap, n_empty = _pause_times(paused, admits, dones)
    return dict(
        {k: run[k] for k in LP_COLS if k in run},
        n_llama=sum(r["family"] == "llama" and r["t_admit_ns"] is not None for r in meas),
        n_paused_requests=len(paused), n_pauses=sum(len(r["pauses"]) for r in meas), n_empty_pauses=n_empty,
        paused_ms_p50=_ms(per_req, 0.5), paused_ms_max=_ms(per_req), boundary_wait_ms_p50=_ms(wait, 0.5),
        boundary_wait_ms_p95=_ms(wait, 0.95), boundary_wait_ms_max=_ms(wait), handoff_ms_p50=_ms(hand, 0.5),
        handoff_ms_p95=_ms(hand, 0.95), resume_gap_ms_p50=_ms(gap, 0.5), resume_gap_ms_p95=_ms(gap, 0.95),
        first_token_penalty_ms_p50=_ms(first_token_penalties, 0.5), first_token_penalty_ms_p95=_ms(first_token_penalties, 0.95),
        n_overlap=_n_overlap(rows),
    )  # fmt: skip


# ------------------------------------------------------------------------------------------- one condition
def _check_condition_rows(rows: Sequence[Row], man: Manifest) -> None:
    """Check the arrival types and the warm-up flags of the rows of one kept condition (run3.py:66-73).

    Raises:
        ContractError: An arrival type is not a workload type, or is_warmup does not mark the first n_warmup
            rows in arrival order.
    """
    cid, types, w = man.condition_id, man.workload.types, man.n_warmup
    bad = sorted({r["arrival_type_id"] for r in rows} - set(types))
    if bad:
        raise ContractError(f"{cid}: arrival types {bad} are not workload types {list(types)}")
    warm = [r["is_warmup"] for r in sorted(rows, key=lambda r: r["t_arrival_ns"])]
    if warm != [i < w for i in range(len(warm))]:
        raise ContractError(f"{cid}: is_warmup does not mark the first n_warmup={w} rows in arrival order")


def _deadlines(rows: Sequence[Row], families: Sequence[str], cid: str) -> dict[str, float]:
    """Return {family: relative deadline s}; ContractError unless a family has one (run3.py:76-86)."""
    out = {}
    for fam in families:
        d = {
            None if r["t_deadline_ns"] is None else r["t_deadline_ns"] - r["t_arrival_ns"]
            for r in rows
            if r["family"] == fam
        }
        if len(d) != 1 or None in d:
            raise ContractError(
                f"{cid}: family {fam} needs one relative deadline, got {sorted(d, key=str)} ns"
            )
        out[fam] = d.pop() / _NS
    return out


def _p99_ms(rows: Sequence[Row], k1: str, k0: str) -> float | None:
    xs = [r[k1] - r[k0] for r in rows if r[k1] is not None and r[k0] is not None]
    return percentile_nearest_rank(xs, 0.99) / _MS if xs else None


def _key_columns(man: Manifest) -> Row:
    wl = man.workload
    return {
        "method": man.method, "mix": wl.name.removeprefix("mix"), "arrival": wl.arrival,
        "cv_a": float(wl.cv_a), "rho": float(wl.rho), "rep": man.repeat, "seed": man.seed,
    }  # fmt: skip


def _run_row(session_id: str, man: Manifest, clocks: Sequence[Row], reason: str | None) -> Row:
    """Return the runs.csv row of one open condition before its rows are read (run3.py:178-187)."""
    t0, t1 = man.t_mono_start_ns, man.t_mono_end_ns
    run = dict(
        _key_columns(man), session_id=session_id, condition_id=man.condition_id, kept=int(reason is None),
        reason=reason, n_rows=None, n_error=None, p99_arrival_lag_ms=None, p99_dispatch_ms=None,
        wall_s=None if t1 is None else (t1 - t0) / _NS, **dict.fromkeys(_SCREEN_COLS),
    )  # fmt: skip
    if t1 is not None:
        run.update(_clock_screen(clocks, t0 + round(man.settle_s * _NS), t1, man.gpu_mhz, man.emc_mhz))
    return run


def _rep_rows(man: Manifest, rows: Sequence[Row], floors: Mapping[str, int], run: Row) -> list[Row]:
    """Return the reps.csv rows of one kept condition; fill the row counts of its runs.csv row (:190-200)."""
    wl = man.workload
    fams = list(dict.fromkeys(parse_type_id(t)[0] for t in wl.types))
    _check_condition_rows(rows, man)
    dls = _deadlines(rows, fams, man.condition_id)
    blocks = run_metrics(rows, man.n_warmup, {f: floors[f] for f in fams})
    rep = dict(
        _key_columns(man),
        rate_per_s=float(wl.rate_per_s),
        deadline_scale=DEADLINE_SCALE,
        sim_runtime_s=run["wall_s"],
    )
    run.update(
        n_rows=len(rows), n_error=sum(r["outcome"] == "error" for r in rows),
        p99_arrival_lag_ms=_p99_ms(rows, "t_arrival_actual_ns", "t_arrival_ns"),
        p99_dispatch_ms=_p99_ms(rows, "t_srv_recv_ns", "t_admit_ns"),
    )  # fmt: skip
    return [dict(rep, family=f, deadline_s=dls.get(f), **blocks[f]) for f in [*fams, "all"]]


def _reason(man: Manifest, seen: set[str]) -> str | None:
    if not man.valid:
        return f"invalid:{man.invalid_reason}"
    if man.t_mono_end_ns is None:  # a kept run needs its wall time
        return "invalid:no t_mono_end_ns"
    return "duplicate" if man.condition_id in seen else None


def _shallow_exits(ref: RunRef) -> dict[str, int]:
    """Return {family: floor exit} of a run from its plan.json (legacy session.exits, else Plan.families)."""
    plan = json.loads((ref.path / "plan.json").read_text(encoding="utf-8"))
    if ref.legacy:
        return {fam: exits[0] for fam, exits in plan["session"]["exits"].items()}
    return {fam: cfg["floor_exit"] for fam, cfg in plan["families"].items()}


# ------------------------------------------------------------------------------------------- set
def analyze(refs: Sequence[RunRef]) -> tuple[list[Row], list[Row], list[Row], int]:
    """Return (runs.csv rows, reps.csv rows, lp.csv rows, request rows read) of the runs of one set.

    Runs come in set order and conditions in condition-id order: the first kept copy of a condition id wins.

    Args:
        refs: The runs of the set, from analysis.raw_runs.runs.

    Raises:
        ContractError: No open condition, or a kept condition fails a row check.
    """
    runs, reps, lps, seen, n_in = [], [], [], set(), 0
    for ref in refs:
        clocks, floors = _read_clocks(ref), _shallow_exits(ref)
        for man in raw_runs.conditions(ref):
            if man.mode != "open":
                continue
            reason = _reason(man, seen)
            run = _run_row(ref.session_id, man, clocks, reason)
            runs.append(run)
            if reason is not None:
                continue
            seen.add(man.condition_id)
            rows = list(raw_runs.rows(ref, man.condition_id))
            n_in += len(rows)
            reps += _rep_rows(man, rows, floors, run)
            if any(r["pauses"] is not None for r in rows):
                lps.append(_preemption_row(run, rows))
    if not runs:
        raise ContractError(f"no open condition in the runs {[r.run_id for r in refs]}")
    return runs, reps, lps, n_in


def run(ctx: BuildContext) -> StepResult:
    """Write outputs/derived/<set>/{runs,reps,summary,lp}.csv of the board set of the step.

    Args:
        ctx: Build context; ctx.set_name selects the analysis set.

    Returns:
        rows_in = request rows of the kept conditions, rows_out = rows written over the four files.
    """
    refs = raw_runs.runs(ctx.cfg, ctx.set_name, ctx.root / "data" / "raw")
    runs, reps, lps, n_in = analyze(refs)
    summary = summarize([{c: fmt_repr(r[c]) for c in REPS_COLS} for r in reps])
    out = ctx.root / DERIVED / ctx.set_name
    for name, cols, rows in (
        ("runs", RUNS_COLS, runs), ("reps", REPS_COLS, reps), ("summary", SUMMARY_COLS, summary),
        ("lp", LP_COLS, lps),
    ):  # fmt: skip
        write_csv_atomic(out / f"{name}.csv", cols, rows, fmt_repr)
    kept = [r for r in runs if r["kept"]]
    fields = {
        "set": ctx.set_name, "runs": len(runs), "kept": len(kept), "reps": len(reps), "summary": len(summary),
        "lp": len(lps), "flagged": sum(r["screen_ok"] != 1 for r in kept),
    }  # fmt: skip
    log.info("board_runs", extra={"fields": fields})
    return StepResult(rows_in=n_in, rows_out=len(runs) + len(reps) + len(summary) + len(lps))
