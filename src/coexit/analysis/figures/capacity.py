"""Figure fig_capacity and the co-run set heatmap that fig_slowdown_sets shares (legacy figures.py:62-294).

```
outputs/derived/profiling/corun.csv
   --capacity_table--> {(A, f_mhz): median over repeats of sum 1/s_p50}
   --set_heatmap-----> rows = GPU frequencies, columns = sets in three groups
   --save------------> paper/figs/fig_capacity.pdf + outputs/figdata/fig_capacity.csv (A, f_mhz, c)
```

Port of the paper branch (``--no-titles``) of the legacy exp2/analyze/figures.py: no title band, no takeaway band.
The layout numbers are the legacy ones, each with its source line. figures/slowdown.py imports LEVELS, LEVEL_COLOR,
CAPACITY_LINES, capacity_table, ordered_sets and set_heatmap: their names and signatures are frozen.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.transforms import offset_copy

from coexit.analysis.build_steps import DERIVED, BuildContext, StepResult
from coexit.analysis.figures.style import FAMILY_NAME, apply_style, save
from coexit.core.config import FigureStyle
from coexit.core.request_types import EXIT_RANGE, backbone_depth, parse_type_id
from coexit.shared.files import read_csv

NAME = "fig_capacity"
HEADER = ("A", "f_mhz", "c")  # tests/golden/legacy/SCOPE.toml figdata-fig_capacity columns
CORUN = f"{DERIVED}/profiling/corun.csv"

LEVELS: tuple[int, ...] = (612, 816, 1020)  # figures.py:62
LEVEL_COLOR: dict[int, str] = {612: "#56B4E9", 816: "#E69F00", 1020: "#D55E00"}  # figures.py:63
GROUPS = ("BERT + YOLO pairs", "Sets with LLaMA exit 3", "Sets with LLaMA exit 15")  # figures.py:69
CAPACITY_LINES = ("bert", "llama", "yolo")  # figures.py:211: line k of a column label = DNN k

# Layout in inches (figures.py:263-266), paper branch: title_h = take_h = 0.
_WIDTH, _LEFT, _RIGHT, _BAR_X, _BAR_W = 6.8, 0.7, 0.05, 4.0, 2.75
_BAND, _HEAT, _UNDER, _BAR, _TICKS = 0.42, 1.02, 0.62, 0.12, 0.22
_GAP = 0.4  # width of the masked column between two groups (figures.py:252)
_LINESPACING = 1.1  # column labels, DNN names and group labels (figures.py:279, :282, :286)


# --------------------------------------------------------------------------------------------- data
def _set_group(set_a: str) -> str:
    """Return the group of set A: with LLaMA exit 3, with LLaMA exit 15, else a BERT + YOLO pair (figures.py:137)."""
    if "llama:3" in set_a:
        return GROUPS[1]
    if "llama:15" in set_a:
        return GROUPS[2]
    return GROUPS[0]


def _corun_cells(
    rows: Iterable[Mapping[str, str]],
) -> dict[tuple[str, int, str, str], list[Mapping[str, str]]]:
    """Group corun rows by (A, f_mhz, source, repeat); source "d" marks a Run 1d cell_id "d_..." (figures.py:145)."""
    by: dict[tuple[str, int, str, str], list[Mapping[str, str]]] = defaultdict(list)
    for r in rows:
        source = "d" if r["cell_id"].startswith("d_") else "c"
        by[(r["A"], int(float(r["f_mhz"])), source, r["repeat"])].append(r)
    return by


def capacity_table(rows: Sequence[Mapping[str, str]]) -> dict[tuple[str, int], float]:
    """Return the system throughput of every co-run set and GPU frequency (figures.py:153-158).

    Args:
        rows: The rows of outputs/derived/profiling/corun.csv, one per member type of a measured cell.

    Returns:
        {(A, f_mhz): median over the repeats of sum over the members of 1 / s_p50}. The Run 1d repeats replace the
        others where Run 1d measured the same set and frequency.
    """
    cap: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(dict)
    for (set_a, f, source, _repeat), members in _corun_cells(rows).items():
        cap[(set_a, f)].setdefault(source, []).append(sum(1.0 / float(x["s_p50"]) for x in members))
    return {k: statistics.median(v.get("d", v.get("c"))) for k, v in cap.items()}


def ordered_sets(sets: Iterable[str]) -> list[str]:
    """Return the distinct sets in drawing order: by group in GROUPS order, then by name (figures.py:175).

    Args:
        sets: Set strings A such as "bert:5|yolo:1"; a set may repeat.

    Returns:
        Each set once, BERT + YOLO pairs first, then the sets with LLaMA exit 3, then those with LLaMA exit 15.
    """
    return sorted(set(sets), key=lambda s: (GROUPS.index(_set_group(s)), s))


def _group_spans(sets: Sequence[str]) -> list[tuple[str, int, int]]:
    """Return (group, first index, last index) of every group present in sets (figures.py:179-185)."""
    spans = []
    for g in GROUPS:
        idx = [i for i, s in enumerate(sets) if _set_group(s) == g]
        if idx:
            spans.append((g, idx[0], idx[-1]))
    return spans


def _depth_text(family: str, exit_idx: int) -> str:
    """Return the normalized depth of an exit with at most two decimals: "0.25", "0.41" or "1" (figures.py:198-208).

    The normalized depth is the depth of the exit over the depth of the last exit of the family.
    """
    ratio = backbone_depth(family, exit_idx) / backbone_depth(family, EXIT_RANGE[family][1])
    return f"{ratio:.2f}".rstrip("0").rstrip(".")


def _depth_label(set_a: str) -> str:
    """Return the column label of set A: one line per DNN of CAPACITY_LINES (figures.py:214-219).

    A line holds the normalized depth of the member without the leading zero (".25", "1"), blank if the DNN is not
    in the set.
    """
    member = dict(parse_type_id(t) for t in set_a.split("|"))
    return "\n".join(
        _depth_text(fam, member[fam]).lstrip("0") if fam in member else "" for fam in CAPACITY_LINES
    )


# --------------------------------------------------------------------------------------------- drawing
def _columns(sets: Sequence[str]) -> tuple[list[float], list[float], list[str | None]]:
    """Return the column centres, the cell edges and the columns, None for a gap between two groups (:249-256)."""
    xs: list[float] = []
    edges = [-0.5]
    cols: list[str | None] = []
    for k, s in enumerate(sets):
        if k and _set_group(s) != _set_group(sets[k - 1]):
            edges.append(edges[-1] + _GAP)
            cols.append(None)
        xs.append(edges[-1] + 0.5)
        edges.append(edges[-1] + 1.0)
        cols.append(s)
    return xs, edges, cols


def _cell_text(
    ax: Axes, mesh: QuadMesh, values: Sequence[tuple[float, int, float]], luminance: float
) -> None:
    """Print each value (x, row, value) with two decimals, rotated, white on a dark cell (figures.py:271-276)."""
    for x, i, v in values:
        r, g, b, _ = mesh.cmap(mesh.norm(v))
        dark = 0.299 * r + 0.587 * g + 0.114 * b < luminance  # luma weights of figures.py:276
        ax.text(x, i, f"{v:.2f}", rotation=90, ha="center", va="center", color="white" if dark else "black")


def _label_axes(
    fig: Figure, ax: Axes, sets: Sequence[str], xs: Sequence[float], rows: Sequence[tuple[object, str]]
) -> None:
    """Draw the row labels, the column labels, the DNN names and the group labels; hide the spines (:277-288)."""
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows])
    ax.set_xticks(xs, [_depth_label(s) for s in sets], linespacing=_LINESPACING)
    ax.tick_params(length=0)
    # the DNN of each label line, right-aligned with the row labels and level with the column labels
    pad = offset_copy(
        ax.transAxes,
        fig,
        x=-ax.yaxis.get_major_ticks()[0].get_pad(),
        y=-ax.xaxis.get_major_ticks()[0].get_pad(),
        units="points",
    )
    names = "\n".join(FAMILY_NAME[fam] for fam in CAPACITY_LINES)
    ax.text(0, 0, names, ha="right", va="top", linespacing=_LINESPACING, transform=pad)
    shown = {  # display names of the groups, two lines (figures.py:259-260)
        GROUPS[0]: "BERT + YOLO\npairs",
        GROUPS[1]: f"Sets with LLaMA\nat depth {_depth_text('llama', 3)}",
        GROUPS[2]: f"Sets with LLaMA\nat depth {_depth_text('llama', 15)}",
    }
    for g, a, b in _group_spans(sets):
        x = (xs[a] + xs[b]) / 2
        ax.text(x, -0.6, shown[g], ha="center", va="bottom", fontweight="bold", linespacing=_LINESPACING)
    for spine in ax.spines.values():
        spine.set_visible(False)


# Seven arguments: the frozen signature that figures/slowdown.py calls (module brief of S21), hence the noqa.
def set_heatmap(  # noqa: PLR0913, PLR0917
    style: FigureStyle,
    sets: Sequence[str],
    rows: Sequence[tuple[object, str]],
    cells: Mapping[tuple[str, object], float],
    cmap: str,
    norm: Normalize,
    bar_label: str,
) -> Figure:
    """Draw the set heatmap of fig_capacity and fig_slowdown_sets, the paper branch of figures.py:244-294.

    Columns: the sets in the given order, a masked gap column between two groups, a bold group label above each
    group, the column label of _depth_label, and the DNN of each label line named once on the left. Rows: top to
    bottom. Cell (key, A) shows cells[(A, key)] with two decimals, rotated, white on a dark cell; a cell missing from
    cells is masked and has no text. A horizontal colour bar with bar_label on its left sits under the column labels.

    Args:
        style: configs/analysis.toml [figure]; heatmap font size and the white-text luminance.
        sets: Column sets in drawing order (ordered_sets).
        rows: [(key, row label)], top to bottom.
        cells: {(A, key): value} of the drawn cells.
        cmap: Matplotlib colour map name.
        norm: Colour norm of the cell values.
        bar_label: Text left of the colour bar.

    Returns:
        The figure with its subplots_adjust set, not saved: the caller calls save(..., tight=True).
    """
    apply_style("heatmap", style)
    xs, edges, cols = _columns(sets)
    grid = np.ma.masked_invalid(
        [[cells.get((s, key), np.nan) if s is not None else np.nan for s in cols] for key, _ in rows]
    )
    height = _BAND + _HEAT + _UNDER + _BAR + _TICKS
    fig, ax = plt.subplots(figsize=(_WIDTH, height))
    y_edges = np.arange(len(rows) + 1) - 0.5
    mesh = ax.pcolormesh(edges, y_edges, grid, cmap=cmap, norm=norm, edgecolors="face", linewidth=0.2)
    values = [
        (x, i, cells[(s, key)])
        for i, (key, _) in enumerate(rows)
        for x, s in zip(xs, sets, strict=True)
        if (s, key) in cells
    ]
    _cell_text(ax, mesh, values, style.white_text_luminance)
    _label_axes(fig, ax, sets, xs, rows)
    cax = fig.add_axes((_BAR_X / _WIDTH, _TICKS / height, _BAR_W / _WIDTH, _BAR / height))
    fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cax.text(-0.03, 0.5, bar_label, transform=cax.transAxes, ha="right", va="center")
    fig.subplots_adjust(
        left=_LEFT / _WIDTH,
        right=1 - _RIGHT / _WIDTH,
        top=1 - _BAND / height,
        bottom=(_TICKS + _BAR + _UNDER) / height,
    )
    return fig


# --------------------------------------------------------------------------------------------- step
def fig_capacity(style: FigureStyle, cap: Mapping[tuple[str, int], float]) -> Figure:
    """Draw fig_capacity: system throughput per co-run set (columns) and GPU frequency (rows, 612 MHz on top).

    Legacy figures.py:223-241. The diverging colour scale is centred on serial execution (1.0) and spans at least
    0.85 to 1.35.

    Args:
        style: configs/analysis.toml [figure].
        cap: capacity_table of corun.csv.

    Returns:
        The unsaved figure of set_heatmap.
    """
    sets = ordered_sets(s for s, _ in cap)
    vals = [cap[(s, f)] for s in sets for f in LEVELS if (s, f) in cap]  # the drawn cells
    norm = TwoSlopeNorm(vcenter=1.0, vmin=min(0.85, min(vals)), vmax=max(1.35, max(vals)))
    rows = [(f, f"{f} MHz") for f in LEVELS]
    return set_heatmap(style, sets, rows, cap, "RdBu_r", norm, "System throughput (serial execution = 1.0)")


def run(ctx: BuildContext) -> StepResult:
    """Build step figures_capacity: draw fig_capacity from corun.csv and write its PDF and figdata CSV.

    Args:
        ctx: Build context; reads outputs/derived/profiling/corun.csv under ctx.root.

    Returns:
        rows_in = corun.csv rows; rows_out = figdata rows, one per (A, f_mhz) of capacity_table, sorted by
        (A, f_mhz).
    """
    rows = read_csv(ctx.root / CORUN)
    cap = capacity_table(rows)
    fig = fig_capacity(ctx.cfg.figure, cap)
    data = [{"A": s, "f_mhz": f, "c": c} for (s, f), c in sorted(cap.items())]
    return StepResult(rows_in=len(rows), rows_out=save(fig, NAME, data, HEADER, ctx.root, tight=True))
