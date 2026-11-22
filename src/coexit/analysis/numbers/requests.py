"""Printed numbers of the per-request analysis of the main board set (PLAN_v1 sec. 1.3, row numbers/requests).

Port of R/idea/exp2_queue_or_run/r1/a2_requests.py (:174-512), only the parts behind a printed number: Q1 and
Q6 (start context of BERT and YOLO requests in mix B, :377-418, facts :756-780 and :863-868) and Q3 (the progress
model replayed on the measured co-runner timeline, :451-484, err_stats :488-493).

```
configs/analysis.toml sets.main --raw_runs.runs / raw_runs.conditions--> kept open conditions (set order, sorted id)
    --raw_runs.rows--> Timeline of the run: in-service segments and pause intervals of every row (warm-up included)
        Q1, Q6: start class of every measured, started BERT or YOLO request of mix B --> results_lp.*
        Q3: predicted vs measured in-service time of every measured complete request --> results_profiling.*
data/frozen/slowdown.json (M1 beta) and types.json.gz (P95 solo time per run type) --^
```

| Rule | Definition (a2_requests.py) |
|---|---|
| kept | open, valid, t_mono_end_ns set, first copy of a condition id in set order (as analysis.board_runs) |
| measured | rows after the first n_warmup in arrival order; is_warmup must mark exactly those (:333-337) |
| on time | outcome complete and (no deadline or t_done_ns <= t_deadline_ns) (:312-314) |
| run exit | exit of run_type_id; None when the request was never admitted (:317-323) |
| shallow, final | run exit == floor / final exit of the family in the run plan (legacy session.exits) |
| segments | [t_start_ns, t_end_ns] minus the pause intervals [t_pause, t_resume] (:174-184) |
| start class | at t_start_ns: (c) a LLaMA segment is active, else (b) t_start_ns lies in a LLaMA pause interval, else (d) another BERT or YOLO segment is active, else (a) alone (:387-392) |
| progress | rate 1 / s, s = 1 + beta_fam(f) (|A(t)| - 1), work = P95 solo time of the run type at f, no progress in own pauses, f = GPU level of the condition (:248-273) |
| APE | abs(pred - meas) / meas of the in-service time t_end - t_start minus own pauses (:468-475) |

Shares are pooled over the repeats of a cell; a printed range is the min and max over the mix B cells. Q3 drops the
legacy filter reached != target (:457): RequestRow requires reached == target for outcome complete and ingest
validated every row, so the filter selects nothing (the legacy run excluded 0 rows with it).
"""

from __future__ import annotations

import bisect
import gzip
import itertools
import json
import logging
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import BuildContext
from coexit.analysis.raw_runs import RunRef
from coexit.core.config import COEXIT, COEXIT_LP, EDGESERVING_LP
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.records import Manifest, PaperNumber, SlowdownFile, TypeTable
from coexit.core.request_types import ContractError, parse_type_id

log = logging.getLogger(__name__)

SRC = "numbers_requests: R/idea/exp2_queue_or_run/r1/a2_requests.py"
MIX = "B"
"""Q1 and Q6 read the mix B conditions only (a2_requests.py:378)."""
Q1_METHODS = (EDGESERVING_LP, COEXIT_LP, COEXIT)
"""Methods whose start context is classified (a2_requests.py:53)."""
SHORT_DNNS = frozenset({"bert", "yolo"})
LONG_DNN = "llama"
START_CONTEXTS = ("a", "b", "c", "d")
"""Start classes: (a) alone, (b) LLaMA paused, (c) co-run with a running LLaMA, (d) co-run with BERT or YOLO only."""
WORK_STAT = "p95"
"""Solo time statistic used as the work of a request (a2_requests.py:473, CoExit tau_stat p95)."""

Row = dict[str, Any]
Seg = tuple[int, int]
MixBCell = tuple[str, float, float]  # (arrival, cv_a, rho) of a mix B cell
Exits = dict[str, tuple[int, int]]
ProgressModel = tuple[LinearSlowdownModel, dict[str, dict[int, float]]]


# ------------------------------------------------------------------------------------------- run geometry
def _segments(r: Row) -> list[Seg]:
    """Return [t_start_ns, t_end_ns] of row r minus its pause intervals; [] when either end is null."""
    a, b = r["t_start_ns"], r["t_end_ns"]
    if a is None or b is None:
        return []
    segs = []
    for _, _, tp, tr in r["pauses"] or ():
        segs.append((a, tp))
        if tr is None:
            return segs
        a = tr
    return [*segs, (a, b)]


def _in_service_s(own: Sequence[Seg], t0: float, t1: float) -> float:
    """Return the seconds of [t0, t1] outside the gaps between the segments own (a2_requests.py:276-284).

    Time after the last segment counts as in service, because a prediction may run past the measured end.
    """
    pause = 0.0
    for (_, b0), (a1, _) in itertools.pairwise(own):
        lo, hi = max(b0, t0), min(a1, t1)
        if hi > lo:
            pause += hi - lo
    return (t1 - t0 - pause) / 1e9


class Timeline:
    """In-service segments and pause intervals of every row of one run, searchable by time (a2_requests.py:187)."""

    def __init__(self, rows: Sequence[Row]) -> None:
        """Index the segments of every row (warm-up rows included as co-runners).

        Args:
            rows: Every request row of one condition, in file order.
        """
        self.own = [[(a, b) for a, b in _segments(r) if a < b] for r in rows]
        self.segs = sorted((a, b, i) for i, own in enumerate(self.own) for a, b in own)
        self.starts = [s[0] for s in self.segs]
        self.maxdur = max((b - a for a, b, _ in self.segs), default=0)
        ev: Counter[int] = Counter()
        for a, b, _ in self.segs:
            ev[a] += 1
            ev[b] -= 1
        self.times = sorted(ev)
        self.n_active = list(itertools.accumulate(ev[t] for t in self.times))
        # An open pause (t_resume null) ends at t_end, else t_done, else at its own start (a2_requests.py:210-217).
        self.pauses = [
            (tp, tr if tr is not None else r["t_end_ns"] or r["t_done_ns"] or tp, i)
            for i, r in enumerate(rows)
            for _, _, tp, tr in r["pauses"] or ()
        ]

    def active_at(self, t: int, me: int) -> set[int]:
        """Return the rows other than me with a segment a <= t < b."""
        out = set()
        lo = t - self.maxdur
        for k in range(bisect.bisect_right(self.starts, t) - 1, -1, -1):
            a, b, i = self.segs[k]
            if a < lo:
                break
            if b > t and i != me:
                out.add(i)
        return out

    def paused_at(self, t: int) -> set[int]:
        """Return the rows with a pause interval tp <= t < tr."""
        return {i for tp, tr, i in self.pauses if tp <= t < tr}

    def predict_end(self, me: int, work_s: float, beta: float) -> float:
        """Return the predicted t_end (ns) of row me under the progress model (a2_requests.py:248-273).

        Progress is 1 / s per second, s = 1 + beta (|A| - 1), |A| from the measured timeline. Row me makes no
        progress inside its own measured pauses and keeps running after its measured end until its work is done.
        """
        own, times, n_active = self.own[me], self.times, self.n_active
        t = float(own[0][0])
        k = bisect.bisect_right(times, own[0][0]) - 1
        p, j = 0.0, 0
        while True:
            tb = times[k + 1] if k + 1 < len(times) else math.inf
            while j < len(own) and t >= own[j][1]:
                j += 1
            if j == len(own):
                n = (n_active[k] if k >= 0 else 0) + 1
            elif t < own[j][0]:  # inside a measured pause of me: no progress
                t, k = float(tb), k + 1
                continue
            else:
                n = n_active[k]
            s = 1.0 + beta * (n - 1)
            need = (work_s - p) * s * 1e9
            if t + need <= tb:
                return t + need
            p += (tb - t) / 1e9 / s
            t, k = float(tb), k + 1


# ------------------------------------------------------------------------------------------- rows
def _met_deadline(r: Row) -> bool:
    dl = r["t_deadline_ns"]
    return r["outcome"] == "complete" and (dl is None or r["t_done_ns"] <= dl)


def _run_exit(r: Row) -> int | None:
    return None if r["run_type_id"] is None else parse_type_id(r["run_type_id"])[1]


def _measured(rows: Sequence[Row], man: Manifest) -> list[int]:
    """Return the indices of the rows after the first n_warmup in arrival order.

    Raises:
        ContractError: is_warmup does not mark exactly the first n_warmup rows.
    """
    order = sorted(range(len(rows)), key=lambda i: rows[i]["t_arrival_ns"])
    w = man.n_warmup
    if [rows[i]["is_warmup"] for i in order] != [k < w for k in range(len(order))]:
        raise ContractError(f"{man.condition_id}: is_warmup does not mark the first n_warmup={w} rows")
    return order[w:]


def _kept(man: Manifest, seen: set[str]) -> bool:
    """Return True for a kept open condition and record its id (legacy run3.py:204-209, analysis.board_runs)."""
    if man.mode != "open" or not man.valid or man.t_mono_end_ns is None or man.condition_id in seen:
        return False
    seen.add(man.condition_id)
    return True


def _exits(ref: RunRef) -> Exits:
    """Return {family: (floor exit, final exit)} of the run plan (legacy session.exits, new Plan.families)."""
    plan = json.loads((ref.path / "plan.json").read_text(encoding="utf-8"))
    if ref.legacy:
        return {fam: (exits[0], exits[1]) for fam, exits in plan["session"]["exits"].items()}
    return {fam: (c["floor_exit"], c["target_exit"]) for fam, c in plan["families"].items()}


def _model(frozen: Path) -> ProgressModel:
    """Return M1 and {run type: {GPU level: work s}} from the frozen model files the board ran with."""
    slowdown_model = LinearSlowdownModel.from_file(
        SlowdownFile.from_legacy(json.loads((frozen / "slowdown.json").read_text(encoding="utf-8")))
    )
    with gzip.open(frozen / "types.json.gz", "rt", encoding="utf-8") as fh:
        table = TypeTable.from_legacy(json.load(fh))
    work = {t.type_id: {f: getattr(s, WORK_STAT) for f, s in t.tau_s.items()} for t in table.types}
    return slowdown_model, work


# ------------------------------------------------------------------------------------------- accumulate
@dataclass
class _RequestCounts:
    """Counts and errors pooled over the kept conditions."""

    runs: int = 0
    start: Counter[tuple[str, MixBCell, str]] = field(default_factory=Counter)
    """(method, cell, start class) -> started measured BERT and YOLO requests of mix B."""
    shallow: Counter[MixBCell] = field(default_factory=Counter)
    """cell -> CoExit class (c) requests at the shallow exit."""
    corun: Counter[str] = field(default_factory=Counter)
    """n, final, final_on of the CoExit class (c) requests, pooled over the mix B cells (Q6)."""
    ape: defaultdict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    """family -> APE of the predicted in-service time (Q3)."""


def _start_class(rows: Sequence[Row], tl: Timeline, i: int) -> str:
    t = rows[i]["t_start_ns"]
    act = {rows[k]["family"] for k in tl.active_at(t, i)}
    if LONG_DNN in act:
        return "c"
    if any(rows[k]["family"] == LONG_DNN for k in tl.paused_at(t) if k != i):
        return "b"
    return "d" if act & SHORT_DNNS else "a"


def _count_start_contexts(
    acc: _RequestCounts, man: Manifest, rows: Sequence[Row], meas: Sequence[int], tl: Timeline, exits: Exits
) -> None:
    """Count the start class of the measured, started BERT and YOLO requests (Q1, Q6: a2_requests.py:377-417)."""
    wl = man.workload
    cell = (wl.arrival, wl.cv_a, wl.rho)
    for i in meas:
        r = rows[i]
        if r["family"] not in SHORT_DNNS or r["t_start_ns"] is None:
            continue
        cls = _start_class(rows, tl, i)
        acc.start[(man.method, cell, cls)] += 1
        if man.method != COEXIT or cls != "c":
            continue
        ex, (floor, final) = _run_exit(r), exits[r["family"]]
        acc.shallow[cell] += ex == floor
        acc.corun["n"] += 1
        acc.corun["final"] += ex == final
        acc.corun["final_on"] += ex == final and _met_deadline(r)


def _add_progress_errors(
    acc: _RequestCounts,
    man: Manifest,
    rows: Sequence[Row],
    meas: Sequence[int],
    tl: Timeline,
    model: ProgressModel,
) -> None:
    """Add the APE of every measured complete request with a segment (Q3: a2_requests.py:451-484)."""
    slowdown_model, work = model
    f = man.gpu_mhz
    for i in meas:
        r, own = rows[i], tl.own[i]
        if r["outcome"] != "complete" or not own:
            continue
        fam = r["family"]
        meas_s = _in_service_s(own, own[0][0], own[-1][1])
        t_pred = tl.predict_end(i, work[r["run_type_id"]][f], slowdown_model.beta[(fam, f)])
        pred_s = _in_service_s(own, own[0][0], t_pred)
        acc.ape[fam].append(abs((pred_s - meas_s) / meas_s))


def _add(acc: _RequestCounts, ref: RunRef, man: Manifest, exits: Exits, model: ProgressModel) -> None:
    """Add one kept condition to the accumulators."""
    rows = list(raw_runs.rows(ref, man.condition_id))
    meas, tl = _measured(rows, man), Timeline(rows)
    acc.runs += 1
    if man.workload.name.removeprefix("mix") == MIX and man.method in Q1_METHODS:
        _count_start_contexts(acc, man, rows, meas, tl, exits)
    _add_progress_errors(acc, man, rows, meas, tl, model)


# ------------------------------------------------------------------------------------------- numbers
def _cells(acc: _RequestCounts, method: str) -> list[MixBCell]:
    return sorted({c for m, c, _ in acc.start if m == method})


def _shares(acc: _RequestCounts, method: str, cls: str) -> list[float]:
    """Return the percent share of start class cls among the started requests, per mix B cell."""
    return [
        100.0 * acc.start[(method, c, cls)] / sum(acc.start[(method, c, k)] for k in START_CONTEXTS)
        for c in _cells(acc, method)
    ]


def _shallow_shares(acc: _RequestCounts) -> list[float]:
    """Return the percent of CoExit class (c) requests at the shallow exit, per mix B cell."""
    return [100.0 * acc.shallow[c] / acc.start[(COEXIT, c, "c")] for c in _cells(acc, COEXIT)]


def _mdape_pct(xs: Sequence[float]) -> float:
    if not xs:
        raise ContractError("numbers_requests: Q3 found no complete request of a family")
    return 100 * statistics.median(xs)


def _num(key: str, value: float, fmt: str, lines: str) -> PaperNumber:
    return PaperNumber(key=key, value=value, fmt=fmt, printed=format(value, fmt), source=f"{SRC}:{lines}")


def _numbers(acc: _RequestCounts) -> list[PaperNumber]:
    """Return the 16 printed numbers of the module, in the order of the golden files."""
    out = []
    for key, vals, fmt, lines in (
        ("results_lp.es_lp_start_paused_share_b", _shares(acc, EDGESERVING_LP, "b"), ".0f", "377-401 Q1 (b)"),
        ("results_lp.coexit_start_llama_run_share_b", _shares(acc, COEXIT, "c"), ".0f", "377-401 Q1 (c)"),
        ("results_lp.coexit_corun_shallow_share_b", _shallow_shares(acc), ".1f", "393-401 Q1 shallow (c)"),
        ("results_lp.coexit_lp_start_paused_share_b", _shares(acc, COEXIT_LP, "b"), ".0f", "377-401 Q1 (b)"),
        (
            "results_lp.coexit_lp_start_llama_run_share_b",
            _shares(acc, COEXIT_LP, "c"),
            ".1f",
            "377-401 Q1 (c)",
        ),
    ):
        out += [_num(f"{key}_min_pct", min(vals), fmt, lines), _num(f"{key}_max_pct", max(vals), fmt, lines)]
    corun_counts = acc.corun
    out += [
        _num("results_lp.coexit_corun_n", corun_counts["n"], "d", "403-417 Q6 n"),
        _num("results_lp.coexit_corun_n_final", corun_counts["final"], "d", "409-415 Q6 final"),
        _num("results_lp.coexit_corun_n_final_on_time", corun_counts["final_on"], "d", "409-412 Q6 final_on"),
    ]
    out += [
        _num(
            f"results_profiling.progress_mdape_{fam}_pct",
            _mdape_pct(acc.ape[fam]),
            ".1f",
            "451-493 Q3 median",
        )
        for fam in ("bert", "yolo", "llama")
    ]
    return out


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Compute the printed numbers of the per-request analysis of the step's board set.

    Args:
        ctx: Build context; ctx.set_name is the main board set, data/frozen holds the model files.

    Returns:
        One PaperNumber per golden key of module "requests".
    """
    model = _model(ctx.root / "data" / "frozen")
    acc, seen = _RequestCounts(), set()
    for ref in raw_runs.runs(ctx.cfg, ctx.set_name, ctx.root / "data" / "raw"):
        exits = _exits(ref)
        for man in raw_runs.conditions(ref):
            if _kept(man, seen):
                _add(acc, ref, man, exits, model)
    fields = {
        "runs": acc.runs, "started": sum(acc.start.values()), **acc.corun,
        "q3_n": {fam: len(xs) for fam, xs in sorted(acc.ape.items())},
    }  # fmt: skip
    log.info("numbers_requests", extra={"fields": fields})
    return _numbers(acc)
