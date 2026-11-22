"""Figures of the co-run slowdown: fig_slowdown_fit and fig_slowdown_sets (step figures_slowdown).

Port of the paper version (``--no-titles``) of legacy exp2/analyze/figures.py:398-611: no title, no takeaway line.
The legacy notes and takeaway (LOCO MdAPE, bound ratios) are not drawn; the LOCO predictions go to the figdata only.

```
profiling/corun.csv + corun_samples.csv --> requests at 1020 MHz --+--> per (DNN, n): histograms -------+
data/frozen/slowdown.json (beta) ---------> model line 1 + beta (n - 1) --------------------------------+
data/frozen/types.json.gz (u) + corun.csv -> bound points (c, c_bar) ----------------------------------+--> fig_slowdown_fit
corun.csv -------------------------------> leave-one-cell-out predictions (figdata only) --------------+
                                            +--> per (set, DNN): median ---> capacity.set_heatmap ----> fig_slowdown_sets
```
"""

from __future__ import annotations

import collections
import gzip
import json
import statistics
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from coexit.analysis.build_steps import DERIVED, BuildContext, StepResult
from coexit.analysis.figures.capacity import (
    CAPACITY_LINES,
    LEVEL_COLOR,
    LEVELS,
    capacity_table,
    ordered_sets,
    set_heatmap,
)
from coexit.analysis.figures.style import FAMILY_NAME, apply_style, save
from coexit.core.config import FigureStyle
from coexit.shared.files import read_csv

PROF = f"{DERIVED}/profiling"
FROZEN_SLOWDOWN = "data/frozen/slowdown.json"
FROZEN_TYPES = "data/frozen/types.json.gz"
FIT, SETS = "fig_slowdown_fit", "fig_slowdown_sets"
FIT_COLUMNS = (
    "part",
    "family",
    "n_set",
    "bin_lo",
    "bin_hi",
    "count",
    "s_model",
    "A",
    "f_mhz",
    "c",
    "c_bar",
    "cell_id",
    "type_id",
    "s_p50",
    "pred_m0",
    "pred_m1",
)
SETS_COLUMNS = ("A", "family", "n", "s_median")

BOUND_SET_MARKER = {True: ("D", "Sets with LLaMA"), False: ("^", "BERT + YOLO only")}  # figures.py:462
SLOWDOWN_ROWS = ("bert", "yolo", "llama")  # figures.py:465: one histogram row per DNN, top to bottom
SLOWDOWN_F = 1020  # figures.py:466: the main runs ran at 1020 MHz
SLOWDOWN_BIN = 0.05  # figures.py:467: bin width, the same bins in every row
SET_SIZE_COLOR = {2: "#0072B2", 3: "#CC79A7"}  # figures.py:468: colour = set size n (Okabe-Ito)
SET_SIZE_LABEL = {2: "2 requests together", 3: "3 requests together"}  # figures.py:469
SLOWDOWN_LABEL = "Slowdown (running alone = 1)"  # figures.py:552 and :610

CsvRow = Mapping[str, str]
FitRow = tuple[str, str, tuple[str, ...], int, float]
"""(type_id, family, members of A, f, s_p50) of one corun.csv row (legacy figures.py:414-416)."""
Loco = tuple[str, str, int, float, float, float]
"""(cell_id, type_id, f, measured s_p50, prediction of M0, prediction of M1)."""
Bound = tuple[str, int, float, float]
"""(set A, f, measured system throughput c, throughput bound c_bar)."""
Samples = dict[tuple[str, int], list[float]]


# ------------------------------------------------------------------------------------------- inputs
def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _busy(path: Path) -> dict[tuple[str, int], float]:
    """Solo GPU busy fraction u per (type_id, f) of the legacy types.json (gzip), field types[].u."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        types = json.load(fh)
    return {(t["type_id"], int(f)): float(v) for t in types["types"] for f, v in t["u"].items()}


def _family(tid: str) -> str:
    return tid.split(":")[0]


def _mhz(row: CsvRow) -> int:
    return int(float(row["f_mhz"]))


# ------------------------------------------------------------------------------------------- data
def _beta_fit(rows: Sequence[FitRow]) -> dict[tuple[str, int], float]:
    """M1 beta per (family, f): s - 1 fitted on n - 1 without intercept (legacy figures.py:398-406)."""
    num: dict[tuple[str, int], float] = {}
    den: dict[tuple[str, int], float] = {}
    for _, fam, a, f, s in rows:
        if len(a) > 1:
            k = (fam, f)
            num[k] = num.get(k, 0.0) + (s - 1.0) * (len(a) - 1)
            den[k] = den.get(k, 0.0) + (len(a) - 1) ** 2
    return {k: num[k] / den[k] for k in num}


def _fit_rows(rows: Iterable[CsvRow]) -> list[FitRow]:
    return [
        (r["type_id"], _family(r["type_id"]), tuple(r["A"].split("|")), _mhz(r), float(r["s_p50"]))
        for r in rows
    ]


def _nearest(keys: Iterable[int], f: int) -> int:
    """The first key closest to f (legacy figures.py:429-431)."""
    return min(keys, key=lambda k: abs(k - f))


def _predict(cell: str, fit: Sequence[FitRow], held: Sequence[FitRow]) -> list[Loco]:
    """M0 and M1 predictions of the held-out rows of one cell from the other rows (legacy figures.py:422-432)."""
    per_f: dict[int, list[float]] = collections.defaultdict(list)
    for _, _, a, f, s in fit:
        per_f[f].append(len(a) / s)
    c0 = {f: float(np.mean(v)) for f, v in per_f.items()}
    beta = _beta_fit(fit)
    dflt = float(np.mean(list(beta.values())))
    out = []
    for tid, fam, a, f, y in held:
        fs = [k[1] for k in beta if k[0] == fam]
        b = beta[(fam, _nearest(fs, f))] if fs else dflt
        m0 = max(1.0, len(a) / c0[_nearest(c0, f)])
        out.append((cell, tid, f, y, m0, max(1.0, 1.0 + b * (len(a) - 1))))
    return out


def _loco_predictions(corun: Sequence[CsvRow]) -> list[Loco]:
    """Leave-one-cell-out predictions of M0 and M1 over the cells of split != heldout (legacy figures.py:409-433)."""
    train = [r for r in corun if r.get("split") != "heldout"]
    out: list[Loco] = []
    for cell in sorted({r["cell_id"] for r in train}):
        fit = _fit_rows(r for r in train if r["cell_id"] != cell)
        out += _predict(cell, fit, _fit_rows(r for r in train if r["cell_id"] == cell))
    return out


def _throughput_bound(us: Sequence[float]) -> float:
    """Max sum r_t subject to sum u_t r_t <= 1 and 0 <= r_t <= 1, lowest u first (legacy figures.py:440-451)."""
    left, c = 1.0, 0.0
    for u in sorted(us):
        r = min(1.0, left / u)
        c += r
        left -= u * r
        if left <= 1e-12:
            break
    return c


def _bound_points(corun: Sequence[CsvRow], u: Mapping[tuple[str, int], float]) -> list[Bound]:
    """One point per (set, f) of capacity_table, sorted (legacy figures.py:454-459)."""
    return [
        (a, f, c, _throughput_bound([u[(t, f)] for t in a.split("|")]))
        for (a, f), c in sorted(capacity_table(corun).items())
    ]


def _requests(corun: Sequence[CsvRow], samples: Iterable[CsvRow]) -> Iterator[tuple[str, str, float]]:
    """(set A, family, s) of every co-run request at SLOWDOWN_F; A from corun.csv on (cell_id, f_mhz, repeat).

    Legacy figures.py:472-495. The corun.csv column n counts samples, so the set size comes from A.
    """
    sets = {(r["cell_id"], _mhz(r), r["repeat"]): r["A"] for r in corun}
    for r in samples:
        key = (r["cell_id"], _mhz(r), r["repeat"])
        if key[1] == SLOWDOWN_F:
            yield sets[key], _family(r["type_id"]), float(r["s"])


def _slowdown_samples(corun: Sequence[CsvRow], samples: Iterable[CsvRow]) -> Samples:
    """{(family, n): [s]}, both exits of a family pooled (legacy figures.py:472-482)."""
    out: Samples = collections.defaultdict(list)
    for a, fam, s in _requests(corun, samples):
        out[(fam, len(a.split("|")))].append(s)
    return dict(out)


def _slowdown_by_set(
    corun: Sequence[CsvRow], samples: Iterable[CsvRow]
) -> dict[tuple[str, str], tuple[int, float]]:
    """{(A, family): (requests, median s)}, repeats and cells of A pooled (legacy figures.py:485-495)."""
    by: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    for a, fam, s in _requests(corun, samples):
        by[(a, fam)].append(s)
    return {k: (len(v), statistics.median(v)) for k, v in by.items()}


def _edges(samples: Samples) -> np.ndarray:
    """Common bin edges: multiples of SLOWDOWN_BIN that cover every sample and 1 (legacy figures.py:523-525)."""
    allv = [s for v in samples.values() for s in v]
    lo, hi = int(np.floor(min([*allv, 1.0]) / SLOWDOWN_BIN)), int(np.ceil(max(allv) / SLOWDOWN_BIN))
    return np.arange(lo, hi + 1) * SLOWDOWN_BIN


# ------------------------------------------------------------------------------------------- fig_slowdown_fit
def _draw_rows(
    fig: Figure, gs: GridSpec, samples: Samples, beta: Mapping[str, float], edges: np.ndarray, hspace: float
) -> None:
    """Left panel: one row per DNN, share of requests per bin and set size, dashed model line (figures.py:535-558)."""
    rows_ax = [fig.add_subplot(gs[0, 0])]
    rows_ax += [fig.add_subplot(gs[i, 0], sharex=rows_ax[0]) for i in (1, 2)]
    for a, fam in zip(rows_ax, SLOWDOWN_ROWS, strict=True):
        for n, col in SET_SIZE_COLOR.items():
            v = samples.get((fam, n))
            if v:
                a.hist(v, bins=edges, weights=np.full(len(v), 1.0 / len(v)), color=col, alpha=0.6, zorder=2)
            a.axvline(1.0 + beta[fam] * (n - 1), color=col, linestyle="--", linewidth=1.5, zorder=3)
        a.axvline(1.0, color="black", linewidth=0.8, zorder=3)
        a.set_ylabel(FAMILY_NAME[fam])
        a.grid(linewidth=0.3, alpha=0.6)
    for a in rows_ax[:-1]:
        a.tick_params(labelbottom=False)
    rows_ax[0].set_xlim(edges[0] - 2 * SLOWDOWN_BIN, edges[-1] + 2 * SLOWDOWN_BIN)
    rows_ax[0].xaxis.set_major_locator(MultipleLocator(0.5))
    rows_ax[-1].set_xlabel(SLOWDOWN_LABEL)
    rows_ax[0].set_title("Measured slowdown", fontweight="bold")
    _rows_legend(rows_ax[-1], hspace)


def _rows_legend(ax: Axes, hspace: float) -> None:
    """Legend below the left rows, the same drop as the right legend: 0.2 x (3 + 2 hspace) rows (figures.py:554-558)."""
    h = [mpatches.Patch(color=SET_SIZE_COLOR[n], alpha=0.6, label=SET_SIZE_LABEL[n]) for n in SET_SIZE_COLOR]
    h.append(Line2D([], [], color="#555555", linestyle="--", linewidth=1.5, label="Linear slowdown model"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.2 * (3 + 2 * hspace)), handlelength=1.6)


def _draw_bound(bx: Axes, pts: Sequence[Bound]) -> None:
    """Right panel: measured system throughput against the throughput bound per (set, f) (figures.py:561-584)."""
    cs, cbs = [p[2] for p in pts], [p[3] for p in pts]
    hi = max(cs + cbs) + 0.04  # figures.py:562-563: 0.04 margin around the points
    xlo, ylo = min(cbs) - 0.04, min([*cs, 1.0]) - 0.04
    bx.plot([min(xlo, ylo), hi], [min(xlo, ylo), hi], color="black", linewidth=1.0, zorder=2)
    bx.axhline(1.0, color="black", linestyle="--", linewidth=1.0, zorder=2)
    bx.text(hi - 0.12, hi - 0.1, r"$c(A) = \bar{c}(A)$", ha="right", va="bottom")  # figures.py:566
    bx.text(hi - 0.015, 0.99, r"$c(A) = 1$", ha="right", va="top")  # figures.py:567
    for f in LEVELS:
        for llama, (mk, _lab) in BOUND_SET_MARKER.items():
            sel = [p for p in pts if p[1] == f and ("llama" in p[0]) == llama]
            bx.scatter(
                [p[3] for p in sel],
                [p[2] for p in sel],
                s=30,
                color=LEVEL_COLOR[f],
                marker=mk,
                edgecolor="black",
                linewidth=0.4,
                zorder=3,
            )
    bx.set_xlim(xlo, hi)
    bx.set_ylim(ylo, hi)
    bx.set_xlabel(r"Throughput bound $\bar{c}(A)$")
    bx.set_ylabel(r"System throughput $c(A)$")
    bx.set_title("Throughput bound", fontweight="bold")
    _bound_legend(bx)
    bx.set_box_aspect(1)
    bx.grid(linewidth=0.3, alpha=0.6)


def _bound_legend(bx: Axes) -> None:
    """Legend below the right panel: the GPU frequency colours and the set markers (figures.py:578-582)."""
    h: list[Any] = [mpatches.Patch(color=LEVEL_COLOR[f], label=f"{f} MHz") for f in LEVELS]
    h += [
        Line2D(
            [],
            [],
            color="#9A9A9A",
            marker=mk,
            markersize=7,
            linestyle="none",
            markeredgecolor="black",
            markeredgewidth=0.4,
            label=lab,
        )
        for mk, lab in BOUND_SET_MARKER.values()
    ]
    bx.legend(
        handles=h,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
    )


def _fit_figure(
    style: FigureStyle, samples: Samples, beta: Mapping[str, float], pts: Sequence[Bound], edges: np.ndarray
) -> Figure:
    """Draw fig_slowdown_fit, paper layout in inches (legacy figures.py:526-590, the --no-titles branch)."""
    apply_style("print", style)
    # figures.py:528-531: the right panel is square, the three left rows fill the same height; PDF <= 7 in
    w, left, right, wspace, hspace = 6.6, 0.14, 0.98, 0.35, 0.3
    side = (right - left) * w / (2 + wspace)
    top_in, bottom_in = 0.22, 1.45
    h_in = top_in + side + bottom_in
    fig = plt.figure(figsize=(w, h_in))
    gs = fig.add_gridspec(3, 2)
    _draw_rows(fig, gs, samples, beta, edges, hspace)
    bx = fig.add_subplot(gs[:, 1])
    fig.text(0.01, (bottom_in + side / 2) / h_in, "Share of requests", rotation=90, ha="left", va="center")
    _draw_bound(bx, pts)
    fig.subplots_adjust(
        left=left, right=right, bottom=bottom_in / h_in, top=1 - top_in / h_in, wspace=wspace, hspace=hspace
    )
    return fig


def _fit_figdata(
    samples: Samples, beta: Mapping[str, float], edges: np.ndarray, pts: Sequence[Bound], loco: Sequence[Loco]
) -> list[dict[str, object]]:
    """Rows of the parts hist, line, bound and loco (SCOPE figdata-fig_slowdown_fit)."""
    out: list[dict[str, object]] = []
    for fam in SLOWDOWN_ROWS:
        for n in SET_SIZE_COLOR:
            v = samples.get((fam, n), [])
            counts = np.histogram(v, bins=edges)[0]
            out += [
                {
                    "part": "hist",
                    "family": fam,
                    "n_set": n,
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "count": int(k),
                }
                for lo, hi, k in zip(edges[:-1], edges[1:], counts, strict=True)
            ]
            s_model = 1.0 + beta[fam] * (n - 1)
            out.append({"part": "line", "family": fam, "n_set": n, "count": len(v), "s_model": s_model})
    out += [{"part": "bound", "A": a, "f_mhz": f, "c": c, "c_bar": cb} for a, f, c, cb in pts]
    out += [
        {"part": "loco", "f_mhz": f, "cell_id": cell, "type_id": t, "s_p50": y, "pred_m0": m0, "pred_m1": m1}
        for cell, t, f, y, m0, m1 in loco
    ]
    return out


def _fit(ctx: BuildContext, corun: Sequence[CsvRow], sample_rows: Sequence[CsvRow]) -> int:
    """Draw and save fig_slowdown_fit; return the figdata row count."""
    samples = _slowdown_samples(corun, sample_rows)
    if not samples:
        raise ValueError(f"no co-run request at {SLOWDOWN_F} MHz in {PROF}/corun_samples.csv")
    sd = _json(ctx.root / FROZEN_SLOWDOWN)
    beta = {fam: float(sd["params"]["beta"][f"{fam}|{SLOWDOWN_F}"]) for fam in SLOWDOWN_ROWS}
    pts = _bound_points(corun, _busy(ctx.root / FROZEN_TYPES))
    edges = _edges(samples)
    fig = _fit_figure(ctx.cfg.figure, samples, beta, pts, edges)
    data = _fit_figdata(samples, beta, edges, pts, _loco_predictions(corun))
    return save(fig, FIT, data, FIT_COLUMNS, ctx.root, tight=True)


# ------------------------------------------------------------------------------------------- fig_slowdown_sets
def _sets(ctx: BuildContext, corun: Sequence[CsvRow], sample_rows: Sequence[CsvRow]) -> int:
    """Draw and save fig_slowdown_sets, the median slowdown per (set, DNN) (legacy figures.py:593-611)."""
    sd = _slowdown_by_set(corun, sample_rows)
    cells = {k: med for k, (_n, med) in sd.items()}
    fig = set_heatmap(
        ctx.cfg.figure,
        ordered_sets({r["A"] for r in corun}),
        [(fam, FAMILY_NAME[fam]) for fam in CAPACITY_LINES],
        cells,
        "Blues",
        Normalize(vmin=1.0, vmax=max(cells.values())),
        SLOWDOWN_LABEL,
    )
    data = [{"A": a, "family": fam, "n": n, "s_median": med} for (a, fam), (n, med) in sorted(sd.items())]
    return save(fig, SETS, data, SETS_COLUMNS, ctx.root, tight=True)


def run(ctx: BuildContext) -> StepResult:
    """Build step figures_slowdown: draw fig_slowdown_fit and fig_slowdown_sets with their figdata.

    Args:
        ctx: Build context; the step reads outputs/derived/profiling/{corun,corun_samples}.csv,
            data/frozen/slowdown.json (beta) and data/frozen/types.json.gz (u).

    Returns:
        rows_in = corun.csv plus corun_samples.csv rows, rows_out = figdata rows of both figures.
    """
    corun = read_csv(ctx.root / PROF / "corun.csv")
    samples = read_csv(ctx.root / PROF / "corun_samples.csv")
    rows_out = _fit(ctx, corun, samples) + _sets(ctx, corun, samples)
    return StepResult(rows_in=len(corun) + len(samples), rows_out=rows_out)
