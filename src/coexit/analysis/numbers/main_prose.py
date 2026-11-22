"""Prose numbers of the main runs: abstract, introduction, results 6.3, 6.4 and 6.7, discussion.

Step numbers_main_prose (PLAN_v1 sec. 1.3 and 4a). Inputs: the raw rows of analysis set ``main`` (data/raw),
outputs/derived/main/{reps,summary,runs}.csv and configs/. The main experiment config gives the repeats of the
CDF cell and the family deadlines.

```
reps.csv    --paired by seed, shared seeds (rd7 B, rd7b)--> violation reductions in points  -> 9 keys
summary.csv --minimum and maximum over cells (res6 E, rd7 A, res6 A)-------------------------> 12 keys
data/raw    --measured rows of the conditions (res6 J, fig6chk a)----------------------------> 4 keys
runs.csv    --p99 release delay of the kept runs (res6 G)-------------------------------------> 5 keys
```

| Keys | Legacy source (R/idea/exp2_queue_or_run/notes/provenance/RESULTS_RUN3_PROVENANCE.md) |
|---|---|
| ``*viol_gain*``, greedy_vs_unrestricted_viol_a12_pp | rd7 [B] :853-859, rd7b :912-927, res6 [D3] :381 |
| es_*_viol_b_*, ``*shallow_share*``, all_early_* | res6 [E] :387-394, rd7 [A] :844-847, res6 [A] :353-355 |
| ``*corun_share*``, coexit_started_a_n | res6.py [J] :457-478 |
| es_expired_share_b_pct | fig6chk.py (a) :741-752 |
| release_p99_* | res6.py [G] :412-426; the bound in percent of the deadline :173 |

A reduction is the base method (EdgeServing unless named) minus the method, in percentage points, so the paper
prints it as "N points fewer". Every printed string is rounded from the raw value. A cell is the text key
(mix, arrival, rho) of the CSV columns, as the legacy scripts wrote it.
"""

from __future__ import annotations

import logging
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import tomllib

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import DERIVED, BuildContext
from coexit.core.config import (
    ALL_EARLY,
    COEXIT,
    COEXIT_UNRESTRICTED,
    DEADLINE_GREEDY,
    EDGESERVING,
    Experiment,
    resolve,
)
from coexit.core.records import Manifest, PaperNumber
from coexit.shared.files import fmt_repr, read_csv

log = logging.getLogger(__name__)

STEP = "numbers_main_prose"
CONFIG_LAYERS = (
    "configs/defaults.toml",
    "configs/device/orin_nano_maxn.toml",
    "configs/experiments/main.toml",
)
CDF_CELL = ("B", "poisson", "0.9")  # fig6chk (a): the CDF cell of mix B at load 0.9 (discussion.tex:27)
LOOKAHEAD_ROW_CELL = ("A", "poisson", "1.2")  # res6 [D3]: the mix A cell at load 1.2 of the look-ahead row
PROV = "RESULTS_RUN3_PROVENANCE.md"

CellText = tuple[str, str, str]
Row = Mapping[str, Any]
Viol = dict[tuple[CellText, str], dict[str, float]]


def _num(key: str, value: float, fmt: str, source: str, printed: str | None = None) -> PaperNumber:
    """Return one PaperNumber; printed is format(value, fmt) unless given."""
    text = format(value, fmt) if printed is None else printed
    return PaperNumber(key=key, value=value, fmt=fmt, printed=text, source=f"{STEP}: {source}")


def _main_experiment(root: Path) -> Experiment:
    """Resolve the main experiment as the laptop CLI does: defaults, device, experiments/main.toml."""
    return resolve([tomllib.loads((root / p).read_text(encoding="utf-8")) for p in CONFIG_LAYERS])


# ------------------------------------------------------------------------------- paired reductions
def _viol_by_seed(reps: Iterable[Row]) -> Viol:
    """Return {(cell, method): {seed: violation ratio}} of the family "all" rows (rd7b, :917-920)."""
    out: Viol = defaultdict(dict)
    for r in reps:
        if r["family"] == "all":
            out[(r["mix"], r["arrival"], r["rho"]), r["method"]][r["seed"]] = float(r["slo_violation_ratio"])
    return dict(out)


def _reduction_pp(viol: Viol, cell: CellText, method: str, base: str) -> float:
    """Return the mean over the shared seeds of 100 x (base - method) violation (rd7b, :922-926)."""
    mine, other = viol[cell, method], viol[cell, base]
    return statistics.mean([100 * (other[s] - mine[s]) for s in sorted(mine.keys() & other.keys())])


def _paired_numbers(viol: Viol) -> list[PaperNumber]:
    """Return the 9 keys of the paired violation reductions (rd7 [B], rd7b, res6 [D3])."""
    cells_b = sorted({c for c, _ in viol if c[0] == "B"})
    greedy = {c: _reduction_pp(viol, c, DEADLINE_GREEDY, EDGESERVING) for c in cells_b}
    coexit = [_reduction_pp(viol, c, COEXIT, EDGESERVING) for c in cells_b]
    further = [_reduction_pp(viol, c, COEXIT, DEADLINE_GREEDY) for c in cells_b]
    poisson = [v for c, v in greedy.items() if c[1] == "poisson"]
    (gamma,) = [v for c, v in greedy.items() if c[1] == "gamma"]
    src = f"rd7.py [B] and rd7b.py ({PROV}:853-859, :912-927), reps.csv family all, mix B, shared seeds"
    vs_es, vs_greedy = f"EdgeServing - Deadline-Greedy, {src}", f"Deadline-Greedy - CoExit, {src}"
    d3 = f"CoExit-Unrestricted - Deadline-Greedy, A Poisson 1.2, res6.py [D3] ({PROV}:381), rd7b pairing"
    return [
        _num("abstract.viol_gain_min_pp", min(greedy.values()), ".0f", vs_es),
        _num("introduction.coexit_viol_gain_min_pp", min(coexit), ".0f", f"EdgeServing - CoExit, {src}"),
        _num("introduction.greedy_viol_gain_max_pp", max(greedy.values()), ".0f", vs_es),
        _num("results_main.greedy_viol_gain_b_poisson_min_pp", min(poisson), ".1f", vs_es),
        _num("results_main.greedy_viol_gain_b_poisson_max_pp", max(poisson), ".1f", vs_es),
        _num("results_main.greedy_viol_gain_gamma_pp", gamma, ".1f", vs_es),
        _num("results_main.further_viol_gain_b_min_pp", min(further), ".1f", vs_greedy),
        _num("results_main.further_viol_gain_b_max_pp", max(further), ".1f", vs_greedy),
        _num(
            "results_rest.greedy_vs_unrestricted_viol_a12_pp",
            _reduction_pp(viol, LOOKAHEAD_ROW_CELL, DEADLINE_GREEDY, COEXIT_UNRESTRICTED),
            ".1f",
            d3,
        ),
    ]


# ------------------------------------------------------------------------------- summary ranges
def _column(
    summary: Sequence[Row], method: str, col: str, mix: str | None = None, families: Sequence[str] = ("all",)
) -> list[float]:
    """Return col of the summary rows of one method, one mix (None = every cell) and the given families."""
    return [
        float(r[col])
        for r in summary
        if r["method"] == method and r["family"] in families and mix in (None, r["mix"])
    ]


def _summary_numbers(summary: Sequence[Row]) -> list[PaperNumber]:
    """Return the 12 keys of the per-cell ranges of summary.csv (res6 [E], rd7 [A], res6 [A])."""
    es_short = _column(summary, EDGESERVING, "viol_mean", "B", ("bert", "yolo"))
    es_llama = _column(summary, EDGESERVING, "viol_mean", "B", ("llama",))
    co_floor = _column(summary, COEXIT, "share_floor_mean", "B")
    es_floor = _column(summary, EDGESERVING, "share_floor_mean", "B")
    ae_viol, ae_depth = _column(summary, ALL_EARLY, "viol_mean"), _column(summary, ALL_EARLY, "depth_mean")
    e = f"EdgeServing viol_mean per DNN, mix B, res6.py [E] ({PROV}:387-394)"
    a = f"share_floor_mean family all, mix B, rd7.py [A] ({PROV}:844-847)"
    ae = f"All-Early family all, 7 cells, res6.py [A] ({PROV}:353-355)"
    return [
        _num("results_main.es_short_viol_b_min_pct", 100 * min(es_short), ".0f", f"BERT and YOLO, {e}"),
        _num("results_main.es_short_viol_b_max_pct", 100 * max(es_short), ".0f", f"BERT and YOLO, {e}"),
        _num("results_main.es_llama_viol_b_min_pct", 100 * min(es_llama), ".0f", f"LLaMA, {e}"),
        _num("results_main.es_llama_viol_b_max_pct", 100 * max(es_llama), ".0f", f"LLaMA, {e}"),
        _num("results_main.coexit_shallow_share_b_min_pct", 100 * min(co_floor), ".0f", f"CoExit {a}"),
        _num("results_main.coexit_shallow_share_b_max_pct", 100 * max(co_floor), ".0f", f"CoExit {a}"),
        _num("results_main.es_shallow_share_b_min_pct", 100 * min(es_floor), ".0f", f"EdgeServing {a}"),
        _num("results_main.es_shallow_share_b_max_pct", 100 * max(es_floor), ".0f", f"EdgeServing {a}"),
        _num("results_main.all_early_viol_min_pct", 100 * min(ae_viol), ".1f", f"viol_mean, {ae}"),
        _num("results_main.all_early_viol_max_pct", 100 * max(ae_viol), ".1f", f"viol_mean, {ae}"),
        _num("results_main.all_early_depth_min", min(ae_depth), ".2f", f"depth_mean, {ae}"),
        _num("results_main.all_early_depth_max", max(ae_depth), ".2f", f"depth_mean, {ae}"),
    ]


# ------------------------------------------------------------------------------- raw request rows
def _cell_of(man: Manifest) -> CellText:
    """Return the CSV text key of an open condition (as board_runs writes mix, arrival and rho)."""
    wl = man.workload
    return wl.name.removeprefix("mix"), wl.arrival, fmt_repr(float(wl.rho))


def _started(rows: Iterable[Row]) -> tuple[int, int]:
    """Return (measured rows that started, of them started next to a running one) (res6 [J], :467-473)."""
    n = k = 0
    for q in rows:
        if q["is_warmup"] or q["t_admit_ns"] is None:
            continue
        n += 1
        k += (q["n_in_service_at_admit"] or 0) > 0
    return n, k


def _expired(rows: Iterable[Row]) -> tuple[int, int]:
    """Return (measured rows, of them expired in the queue) (fig6chk (a), :746-748)."""
    measured = [q for q in rows if not q["is_warmup"]]
    return len(measured), sum(q["outcome"] == "expired_in_queue" for q in measured)


def _raw_counts(ctx: BuildContext, repeats: range) -> dict[tuple[str, str], list[int]]:
    """Return {(method, mix): [rows, hits]} over the valid open conditions of the set of the step.

    CoExit and CoExit-Unrestricted count started rows and co-run starts (res6 [J]). EdgeServing counts
    measured and expired rows of CDF_CELL in the given repeats only (fig6chk (a)).
    """
    acc: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for ref in raw_runs.runs(ctx.cfg, ctx.set_name, ctx.root / "data" / "raw"):
        for man in raw_runs.conditions(ref):
            if man.mode != "open" or not man.valid:
                continue
            cell = _cell_of(man)
            if man.method in (COEXIT, COEXIT_UNRESTRICTED):
                n, k = _started(raw_runs.rows(ref, man.condition_id))
            elif man.method == EDGESERVING and cell == CDF_CELL and man.repeat in repeats:
                n, k = _expired(raw_runs.rows(ref, man.condition_id))
            else:
                continue
            acc[man.method, cell[0]][0] += n
            acc[man.method, cell[0]][1] += k
    return dict(acc)


def _raw_numbers(acc: Mapping[tuple[str, str], Sequence[int]]) -> list[PaperNumber]:
    """Return the 4 keys of the raw request rows (res6 [J], fig6chk (a))."""
    (n_b, k_b), (n_a, _), (n_u, k_u) = acc[COEXIT, "B"], acc[COEXIT, "A"], acc[COEXIT_UNRESTRICTED, "A"]
    n_e, k_e = acc[EDGESERVING, "B"]
    j = f"measured rows with t_admit_ns, res6.py [J] ({PROV}:457-478)"
    f6 = f"EdgeServing {k_e} of {n_e} measured rows expired_in_queue, fig6chk.py (a) ({PROV}:741-752)"
    return [
        _num(
            "results_main.coexit_corun_share_b_pct", 100 * k_b / n_b, ".0f", f"CoExit mix B {k_b}/{n_b}, {j}"
        ),
        _num("results_main.coexit_started_a_n", n_a, "d", f"CoExit mix A, {j}"),
        _num(
            "results_rest.unrestricted_corun_share_a_pct", 100 * k_u / n_u, ".0f", f"mix A {k_u}/{n_u}, {j}"
        ),
        _num("discussion_conclusions.es_expired_share_b_pct", 100 * k_e / n_e, ".0f", f6),
    ]


# ------------------------------------------------------------------------------- release delay
def _release_numbers(runs: Iterable[Row], deadline_ms: float) -> list[PaperNumber]:
    """Return the 5 keys of the per-run p99 release delay of the kept runs (res6 [G])."""
    lag: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        if r["kept"] == "1":
            lag[r["method"]].append(float(r["p99_arrival_lag_ms"]))
    co, ae = lag[COEXIT], lag[ALL_EARLY]
    bound = 100 * max(co + ae) / deadline_ms
    g = f"p99_arrival_lag_ms of the kept runs, runs.csv, res6.py [G] ({PROV}:412-426)"
    pct = f"largest CoExit or All-Early value / {deadline_ms:g} ms, next integer above ({PROV}:173)"
    return [
        _num(
            "results_rest.release_p99_coexit_median_ms", statistics.median(co), ".2f", f"median, CoExit, {g}"
        ),
        _num("results_rest.release_p99_coexit_max_ms", max(co), ".2f", f"maximum, CoExit, {g}"),
        _num(
            "results_rest.release_p99_all_early_median_ms",
            statistics.median(ae),
            ".2f",
            f"median, All-Early, {g}",
        ),
        _num("results_rest.release_p99_all_early_max_ms", max(ae), ".2f", f"maximum, All-Early, {g}"),
        _num(
            "results_rest.release_p99_max_pct_of_deadline", bound, "floor+1", pct, str(math.floor(bound) + 1)
        ),
    ]


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Return the main_prose numbers of the paper.

    Args:
        ctx: Build context of step numbers_main_prose (analysis set main).

    Returns:
        One PaperNumber per data and config key of module main_prose in tests/golden/paper_numbers/.
    """
    exp = _main_experiment(ctx.root)
    derived = ctx.root / DERIVED / ctx.set_name
    reps, summary, runs = (read_csv(derived / f"{name}.csv") for name in ("reps", "summary", "runs"))
    acc = _raw_counts(ctx, range(exp.experiment.reps))
    deadline_ms = 1e3 * min(fam.deadline_s for fam in exp.families.values())
    log.info(
        STEP, extra={"fields": {"pooled_rows": {f"{m}/{mix}": v for (m, mix), v in sorted(acc.items())}}}
    )
    return [
        *_paired_numbers(_viol_by_seed(reps)),
        *_summary_numbers(summary),
        *_raw_numbers(acc),
        *_release_numbers(runs, deadline_ms),
    ]
