"""Figures of the main runs: fig_run3_main and fig_tradeoff (legacy exp2/analyze/fig_run3.py:234-289, :482-558).

```
outputs/derived/main/summary.csv --summary_table--> {cell: {method: CI}} --_draw_main-----> fig_run3_main.pdf + .csv
outputs/derived/main/reps.csv ----tradeoff_table--> {cell: {method: CI}} --_draw_tradeoff-> fig_tradeoff.pdf + .csv
                                  (family "all", deadline scale 1.0; cell = (mix, arrival, rho))
```

Paper version only (the legacy ``--no-titles`` branch): no title and no takeaway line, the captions are in LaTeX.
The layout numbers are those of the legacy functions, so the figures look like the current paper PDFs.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from coexit.analysis.build_steps import BuildContext, StepResult
from coexit.analysis.figures.style import (
    GRID_GREY,
    LP_METHODS,
    METHOD_NAME,
    METHOD_STYLE,
    METHODS,
    apply_style,
    save,
)
from coexit.core.intervals import mean_ci
from coexit.core.request_types import ContractError
from coexit.shared.files import read_csv

log = logging.getLogger(__name__)

CellKey = tuple[str, str, float]
"""(mix, arrival, rho) of one cell of the main runs."""
Slot = tuple[str, float]
"""(arrival, rho) of one cell within a mix."""
Point = dict[str, float]
"""Columns of one (cell, method): <metric>_mean, <metric>_ci_lo, <metric>_ci_hi (and n in fig_tradeoff)."""
Table = dict[CellKey, dict[str, Point]]
Err = list[list[float]]
"""[[lower], [upper]] error bar lengths of one point."""

MIX_TITLE = {"A": "Mix A (BERT + YOLO)", "B": "Mix B (BERT + YOLO + LLaMA)"}  # fig_run3.py:46
STEP = 0.3  # fig_run3.py:50, x distance of a cell with another arrival process
MAIN_SPREAD = 0.7  # fig_run3.py:52, the methods of one cell share this part of the cell width
MAIN_MS = (5.5, 8.5)  # fig_run3.py:53, marker size (pt) of [other marker, star]
TRADEOFF_MS = (7, 10)  # fig_run3.py:538, marker size (pt) of [other marker, star]
SUMMARY_NUM = ("viol_mean", "viol_ci_lo", "viol_ci_hi", "depth_mean", "depth_ci_lo", "depth_ci_hi")  # :54
METRICS = (("viol", "Violation ratio"), ("depth", "Normalized depth"))  # fig_run3.py:252
TRADEOFF_METHODS = METHODS + LP_METHODS  # fig_run3.py:482
TRADEOFF_MIX = "B"  # fig_run3.py:518
TRADEOFF_CELLS = (
    ("poisson", 0.6),
    ("poisson", 0.9),
    ("poisson", 1.2),
    ("gamma", 0.9),
)  # :483, one panel each
REPS_COL = {"viol": "slo_violation_ratio", "depth": "mean_norm_depth"}  # fig_run3.py:484
KEY_COLS = ("mix", "arrival", "rho", "method")
MAIN_COLS = (*KEY_COLS, *SUMMARY_NUM)  # SCOPE.toml figdata-fig_run3_main
TRADEOFF_COLS = (*KEY_COLS, "n", *SUMMARY_NUM)  # SCOPE.toml figdata-fig_tradeoff


# ------------------------------------------------------------------------------------------------ tables
def _nominal(rows: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    """Return the rows of family "all" at deadline scale 1.0 (fig_run3.py:75, :493)."""
    return [r for r in rows if r["family"] == "all" and float(r["deadline_scale"]) == 1.0]


def summary_table(rows: Sequence[Mapping[str, str]]) -> Table:
    """Return {cell: {method: SUMMARY_NUM floats}} of summary.csv rows (legacy fig_run3.py:71-77).

    Args:
        rows: Rows of outputs/derived/main/summary.csv.

    Returns:
        Family "all" at deadline scale 1.0, every method of the file.
    """
    tab: Table = defaultdict(dict)
    for r in _nominal(rows):
        tab[(r["mix"], r["arrival"], float(r["rho"]))][r["method"]] = {k: float(r[k]) for k in SUMMARY_NUM}
    return dict(tab)


def tradeoff_table(rows: Sequence[Mapping[str, str]]) -> Table:
    """Return {cell: {method: n and the CI of viol and depth}} of reps.csv rows (legacy fig_run3.py:487-503).

    The interval is the Student-t 95 % interval of the mean over the repeats; one repeat gives the mean three times.

    Args:
        rows: Rows of outputs/derived/main/reps.csv, one row per run.

    Returns:
        Family "all" at deadline scale 1.0, every method of the file; n is the number of repeats (an int).
    """
    runs: dict[tuple[str, str, float, str], list[Mapping[str, str]]] = defaultdict(list)
    for r in _nominal(rows):
        runs[(r["mix"], r["arrival"], float(r["rho"]), r["method"])].append(r)
    tab: Table = defaultdict(dict)
    for (mix, arrival, rho, method), rs in runs.items():
        v: Point = {"n": len(rs)}
        for metric, col in REPS_COL.items():
            xs = [float(r[col]) for r in rs]
            mean, lo, hi = mean_ci(xs) if len(xs) > 1 else (xs[0],) * 3
            v.update({f"{metric}_mean": mean, f"{metric}_ci_lo": lo, f"{metric}_ci_hi": hi})
        tab[(mix, arrival, rho)][method] = v
    return dict(tab)


def _figdata(tab: Table, cells: Sequence[CellKey], methods: Sequence[str]) -> list[dict[str, object]]:
    """Return one figdata row per (cell, method) present, sorted by (mix, arrival, rho, method)."""
    keys = sorted((c, m) for c in cells for m in methods if m in tab[c])
    return [dict(zip(KEY_COLS, (*c, m), strict=True)) | tab[c][m] for c, m in keys]


# ------------------------------------------------------------------------------------------------ drawing
def _positions(cells: Sequence[Slot]) -> tuple[dict[Slot, tuple[float, str]], bool]:
    """Return {(arrival, rho): (x, tick label)} of one mix and whether a separator is drawn (fig_run3.py:155-164).

    Poisson cells sit at their load; cells with another arrival process sit to the right of the Poisson loads.
    """
    pois = sorted(rho for a, rho in cells if a == "poisson")
    other = sorted((a, rho) for a, rho in cells if a != "poisson")
    right = pois[-1] if pois else 0.0
    pos = {("poisson", rho): (rho, f"{rho:g}") for rho in pois}
    for k, (a, rho) in enumerate(other):
        pos[(a, rho)] = (right + STEP * (k + 1), f"{rho:g}\n{a.capitalize()}")
    return pos, bool(other and pois)


def _err(v: Point, metric: str) -> Err:
    """Return the error bar lengths of one point from the CI of metric, clipped at 0 (fig_run3.py:506-509)."""
    m = v[f"{metric}_mean"]
    return [[max(m - v[f"{metric}_ci_lo"], 0.0)], [max(v[f"{metric}_ci_hi"] - m, 0.0)]]


def _point(
    ax: Axes, method: str, xy: tuple[float, float], err: tuple[Err | None, Err], sizes: Sequence[float]
) -> None:
    """Draw one method point: the 95 % CI whiskers (xerr, yerr), then the marker on top."""
    col, mk, _ls, mfc = METHOD_STYLE[method]
    ax.errorbar(
        [xy[0]],
        [xy[1]],
        xerr=err[0],
        yerr=err[1],
        fmt="none",
        ecolor=col,
        elinewidth=1.0,
        capsize=2,
        zorder=2,
    )
    ax.plot(
        [xy[0]],
        [xy[1]],
        linestyle="none",
        marker=mk,
        color=col,
        markerfacecolor=mfc or col,
        markersize=sizes[mk == "*"],
        zorder=3,
        label=METHOD_NAME[method],
    )


def _handles(methods: Sequence[str], sizes: Sequence[float]) -> list[Line2D]:
    """Return marker-only legend handles; sizes = (marker size of other markers, of the star)."""
    return [
        Line2D(
            [],
            [],
            linestyle="none",
            color=METHOD_STYLE[m][0],
            marker=METHOD_STYLE[m][1],
            markerfacecolor=METHOD_STYLE[m][3] or METHOD_STYLE[m][0],
            markersize=sizes[METHOD_STYLE[m][1] == "*"],
            label=METHOD_NAME[m],
        )
        for m in methods
    ]


def _main_panel(
    ax: Axes, data: Mapping[Slot, Mapping[str, Point]], order: Sequence[Slot], metric: str
) -> set[str]:
    """Draw one metric of one mix: per cell (x = index) the methods side by side (fig_run3.py:254-266)."""
    drawn = set()
    for x, c in enumerate(order):
        for k, meth in enumerate(METHODS):
            v = data[c].get(meth)
            if v is None:
                continue
            drawn.add(meth)
            xm = x + (k - (len(METHODS) - 1) / 2) * MAIN_SPREAD / len(METHODS)
            _point(ax, meth, (xm, v[f"{metric}_mean"]), (None, _err(v, metric)), MAIN_MS)
    return drawn


def _draw_main(tab: Table) -> Figure:
    """Draw fig_run3_main: violation ratio (top) and normalized depth (bottom), one column per mix (:234-289)."""
    mixes = sorted({c[0] for c in tab})
    data = {mix: {(a, rho): v for (m, a, rho), v in tab.items() if m == mix} for mix in mixes}
    ratios = [len(data[mix]) for mix in mixes]
    fig, axes = plt.subplots(
        2, len(mixes), figsize=(6.9, 4.8), sharex="col", sharey="row", squeeze=False, width_ratios=ratios
    )
    drawn: set[str] = set()
    for j, mix in enumerate(mixes):
        pos, sep = _positions(list(data[mix]))
        order = sorted(pos, key=lambda c: pos[c][0])  # Poisson by load, then the other arrival processes
        for i, (metric, ylabel) in enumerate(METRICS):
            ax = axes[i, j]
            drawn |= _main_panel(ax, data[mix], order, metric)
            if sep:  # before the first cell of another arrival process
                n_pois = sum(c[0] == "poisson" for c in order)
                ax.axvline(n_pois - 0.5, color=GRID_GREY, linestyle=":", linewidth=1.2, zorder=1)
            ax.grid(axis="y", color=GRID_GREY, linewidth=0.5, alpha=0.6)
            if j == 0:
                ax.set_ylabel(ylabel)
        axes[0, j].set_title(MIX_TITLE.get(mix, f"Mix {mix}"), fontweight="bold")
        axes[1, j].set_xticks(range(len(order)), [pos[c][1] for c in order])
        axes[1, j].set_xlim(-0.5, len(order) - 0.5)
        axes[1, j].set_xlabel(r"Load $\rho$")
    fig.align_xlabels(axes[1])  # the two-line tick of a Gamma cell would push one x label lower
    fig.align_ylabels(axes[:, 0])
    handles = _handles([m for m in METHODS if m in drawn], MAIN_MS)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.13, top=0.8, wspace=0.08, hspace=0.12)
    return fig


def _draw_tradeoff(tab: Table, cells: Sequence[CellKey]) -> Figure:
    """Draw fig_tradeoff: violation ratio (x) against normalized depth (y), one panel per cell (:512-558)."""
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 6.3), sharex=True, sharey=True, squeeze=False)
    drawn = set()
    for ax, cell in zip(axes.flat, cells, strict=False):
        for meth in TRADEOFF_METHODS:
            v = tab[cell].get(meth)
            if v is None:
                continue
            drawn.add(meth)
            xy = (v["viol_mean"], v["depth_mean"])
            _point(ax, meth, xy, (_err(v, "viol"), _err(v, "depth")), TRADEOFF_MS)
        ax.set_title(rf"{cell[1].capitalize()}, $\rho$ = {cell[2]:g}", fontweight="bold")
        ax.grid(color=GRID_GREY, linewidth=0.5, alpha=0.6)
    for ax in axes.flat[len(cells) :]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Violation ratio")
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalized depth")
    arrow = {"arrowstyle": "->", "color": "black", "linewidth": 1.0}
    axes[0, 0].annotate(
        "better",
        xy=(0.74, 0.95),
        xytext=(0.95, 0.74),
        xycoords="axes fraction",
        ha="right",
        va="top",
        arrowprops=arrow,
    )
    handles = _handles([m for m in TRADEOFF_METHODS if m in drawn], TRADEOFF_MS)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.08, top=0.86, wspace=0.08, hspace=0.2)
    return fig


# ------------------------------------------------------------------------------------------------ step
def _tradeoff_cells(tab: Table) -> list[CellKey]:
    """Return the mix B cells of TRADEOFF_CELLS that have rows; log a warning for each missing one."""
    cells = [(TRADEOFF_MIX, a, rho) for a, rho in TRADEOFF_CELLS]
    for c in cells:
        if c not in tab:
            log.warning("panel_missing", extra={"fields": {"figure": "fig_tradeoff", "cell": list(c)}})
    return [c for c in cells if c in tab]


def run(ctx: BuildContext) -> StepResult:
    """Build fig_run3_main from summary.csv and fig_tradeoff from reps.csv of the main set.

    Args:
        ctx: Build context; ``ctx.step.inputs[0]`` is outputs/derived/main.

    Returns:
        rows_in: summary.csv plus reps.csv rows read; rows_out: figdata rows written.

    Raises:
        ContractError: No row of family "all" at deadline scale 1.0 for one of the figures.
    """
    folder = ctx.root / ctx.step.inputs[0]
    summary, reps = read_csv(folder / "summary.csv"), read_csv(folder / "reps.csv")
    main, trade = summary_table(summary), tradeoff_table(reps)
    cells = _tradeoff_cells(trade)
    if not main or not cells:
        raise ContractError(
            f"{folder}: no family 'all' row at deadline scale 1.0 (summary.csv or mix B of reps.csv)"
        )
    apply_style("print", ctx.cfg.figure)
    out = save(_draw_main(main), "fig_run3_main", _figdata(main, list(main), METHODS), MAIN_COLS, ctx.root)
    apply_style("print", ctx.cfg.figure)
    rows = _figdata(trade, cells, TRADEOFF_METHODS)
    out += save(_draw_tradeoff(trade, cells), "fig_tradeoff", rows, TRADEOFF_COLS, ctx.root)
    return StepResult(rows_in=len(summary) + len(reps), rows_out=out)
