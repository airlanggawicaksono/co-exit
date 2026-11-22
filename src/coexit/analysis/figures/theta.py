"""Figure fig_run3_theta: quality score Q(theta) versus the shallow-exit quality theta (results.tex fig:run3-theta).

Step figures_theta. Port of the paper version (``--no-titles``) of legacy exp2/analyze/quality_sens.py:191-246
fig_theta: no suptitle, no takeaway line. The legacy function ran inside rc_context(PRINT_RC) but called _style()
first (:191, :206), so every text is at the base size.

```
outputs/derived/theta/theta_sensitivity.csv (numbers_theta, the quality_sens table)
    --_drawn_rows: kind mean of METHODS + kind theta_star vs All-Early, cells FIG_CELLS, table order-->
    --fig_theta: one panel per cell, Q(theta) line + 95 % CI band per method, theta* dotted-->
    --save--> paper/figs/fig_run3_theta.pdf + outputs/figdata/fig_run3_theta.csv (the drawn rows)
```

The step lists set:main and outputs/derived/main as inputs too; this module reads neither.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from coexit.analysis.build_steps import DERIVED, BuildContext, StepResult
from coexit.analysis.figures.style import GRID_GREY, METHOD_NAME, METHOD_STYLE, METHODS, apply_style, save
from coexit.core.config import ALL_EARLY, COEXIT
from coexit.core.request_types import ContractError
from coexit.shared.files import read_csv

FIG = "fig_run3_theta"
IN_CSV = f"{DERIVED}/theta/theta_sensitivity.csv"
COLS = (
    "kind",
    "mix",
    "arrival",
    "cv_a",
    "rho",
    "method",
    "other",
    "rep",
    "seed",
    "n",
    "theta",
    "value",
    "ci_lo",
    "ci_hi",
)
"""Columns of the quality_sens table and of the figdata CSV (quality_sens.py:46)."""
# theta* drawn: COEXIT versus ALL_EARLY (quality_sens.py:43, :200)
FIG_CELLS = (("A", "poisson", 0.9), ("B", "poisson", 0.9), ("B", "gamma", 0.9))
"""(mix, arrival, rho) of the panels, in panel order (quality_sens.py:48)."""
NO_BREAK_EVEN = "none"  # theta_star value without a sign change (quality_sens.py:177)
_INTS = ("rep", "seed", "n")
_FLOATS = ("cv_a", "rho", "theta", "value", "ci_lo", "ci_hi")

Row = dict[str, Any]
Spec = tuple[str, str, float]


def _parse(row: Mapping[str, str]) -> Row:
    """Type one table row: empty -> None, rep/seed/n int, numbers float, "none" and names stay strings."""
    out: Row = {}
    for col in COLS:
        text = row[col]
        if text == "":
            out[col] = None
        elif col in _INTS:
            out[col] = int(text)
        elif col in _FLOATS and text != NO_BREAK_EVEN:
            out[col] = float(text)
        else:
            out[col] = text
    return out


def _drawn_rows(table: Sequence[Mapping[str, str]]) -> list[Row]:
    """Rows fig_theta draws, typed, in table order (quality_sens.py:194-202)."""
    rows = [_parse(r) for r in table]
    return [
        r
        for r in rows
        if (r["mix"], r["arrival"], r["rho"]) in FIG_CELLS
        and (
            (r["kind"] == "mean" and r["method"] in METHODS)
            or (r["kind"] == "theta_star" and r["other"] == ALL_EARLY)
        )
    ]


def _marker_size(method: str) -> int:
    """Marker size: 7 for CoExit and CoExit-Unrestricted, 5 otherwise (quality_sens.py:221, :235)."""
    return 7 if method.startswith(COEXIT) else 5


def _line(ax: Axes, method: str, pts: Sequence[Row]) -> None:
    """Draw Q(theta) of one method with its 95 % CI band when every point has one (quality_sens.py:215-221)."""
    col, mk, ls, mfc = METHOD_STYLE[method]
    th = np.array([p["theta"] for p in pts])
    if all(p["ci_lo"] is not None for p in pts):
        ax.fill_between(
            th,
            [p["ci_lo"] for p in pts],
            [p["ci_hi"] for p in pts],
            color=col,
            alpha=0.15,
            linewidth=0,
            zorder=1,
        )
    ax.plot(
        th,
        np.array([p["value"] for p in pts]),
        color=col,
        linestyle=ls,
        linewidth=1.3,
        marker=mk,
        markevery=2,
        markersize=_marker_size(method),
        markerfacecolor=mfc or col,
        zorder=3,
    )


def _panel(
    ax: Axes, spec: Spec, by_method: Mapping[str, list[Row]], star: float | None, ticks: Sequence[float]
) -> list[str]:
    """Draw one cell and return its drawn methods in METHODS order (quality_sens.py:209-231)."""
    drawn = []
    for method in METHODS:
        pts = sorted(by_method.get(method, []), key=lambda p: p["theta"])
        if pts:
            drawn.append(method)
            _line(ax, method, pts)
    if star is not None:
        ax.axvline(star, color="black", linestyle=":", linewidth=1.1, zorder=2)
        # x offset 0.03, y 0.03 of the axis height, 9 pt (quality_sens.py:224-225)
        ax.text(
            star - 0.03,
            0.03,
            rf"$\theta^*$ = {star:.2f}",
            ha="right",
            va="bottom",
            fontsize=9,
            transform=ax.get_xaxis_transform(),
        )
    mix, arrival, rho = spec
    ax.set_title(rf"Mix {mix}, {arrival.capitalize()}, $\rho$ = {rho:g}", fontweight="bold")
    ax.set_xlim(-0.03, 1.03)  # quality_sens.py:228
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel(r"Shallow-exit quality $\theta$")
    ax.grid(axis="y", color=GRID_GREY, linewidth=0.5, alpha=0.6)
    return drawn


def _legend(fig: Figure, drawn: Sequence[str]) -> None:
    """Add the legend above the panels: the drawn methods, then theta* (quality_sens.py:233-240)."""
    handles = [
        Line2D(
            [],
            [],
            color=METHOD_STYLE[m][0],
            marker=METHOD_STYLE[m][1],
            linestyle=METHOD_STYLE[m][2],
            markerfacecolor=METHOD_STYLE[m][3] or METHOD_STYLE[m][0],
            markersize=_marker_size(m),
            label=METHOD_NAME[m],
        )
        for m in drawn
    ]
    label = rf"$\theta^*$: {METHOD_NAME[COEXIT]} = {METHOD_NAME[ALL_EARLY]}"
    handles.append(Line2D([], [], color="black", linestyle=":", linewidth=1.1, label=label))
    # paper branch: anchor y 1.0; handlelength 2.0, columnspacing 0.6 keep the width within 7 in (:238-240)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        handlelength=2.0,
        columnspacing=0.6,
    )


def fig_theta(rows: Sequence[Row]) -> Figure:
    """Draw fig_run3_theta, the paper version of legacy quality_sens.py:191-246.

    Args:
        rows: The drawn table rows (kind mean of METHODS, kind theta_star versus All-Early, cells FIG_CELLS).

    Returns:
        One panel per FIG_CELLS cell with mean rows: Q(theta) per method with its 95 % CI band, theta* dotted.

    Raises:
        ContractError: No FIG_CELLS cell has a mean row.
    """
    mean: dict[Spec, dict[str, list[Row]]] = {}
    star: dict[Spec, float] = {}
    for r in rows:
        spec = (r["mix"], r["arrival"], r["rho"])
        if r["kind"] == "mean":
            mean.setdefault(spec, {}).setdefault(r["method"], []).append(r)
        elif r["value"] != NO_BREAK_EVEN:
            star[spec] = r["value"]
    panels = [s for s in FIG_CELLS if s in mean]
    if not panels:
        raise ContractError(f"{FIG}: no mean row in the cells {FIG_CELLS}")
    ticks = sorted({r["theta"] for r in rows if r["kind"] == "mean"})[::2]  # legacy THETAS[::2] (:229)
    # paper branch: figsize (6.9, 3.3) (quality_sens.py:207)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.9, 3.3), sharey=True, squeeze=False)
    drawn: list[str] = []
    for ax, spec in zip(axes[0], panels, strict=True):
        drawn += [m for m in _panel(ax, spec, mean[spec], star.get(spec), ticks) if m not in drawn]
    axes[0, 0].set_ylabel(r"Quality score $Q(\theta)$")
    _legend(fig, drawn)
    # paper branch: bottom 0.15, top 0.72 (quality_sens.py:241-242)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.15, top=0.72, wspace=0.08)
    return fig


def run(ctx: BuildContext) -> StepResult:
    """Build fig_run3_theta from outputs/derived/theta/theta_sensitivity.csv.

    Args:
        ctx: Build context; the step reads ctx.root and ctx.cfg.figure.

    Returns:
        rows_in = table rows read, rows_out = figdata rows written.
    """
    table = read_csv(ctx.root / IN_CSV)
    rows = _drawn_rows(table)
    apply_style("base", ctx.cfg.figure)
    fig = fig_theta(rows)
    return StepResult(len(table), save(fig, FIG, rows, COLS, ctx.root, tight=True))
