"""One LLaMA request under CoExit and CoExit-LP on the same arrival trace (figure fig_lp_case of the paper).

```
data/raw set dl201 --raw_runs.rows--> one condition per panel (PANELS) --case(REQ_ID)--> Case
   Case --figdata(): part llama, run, pause, other--> outputs/figdata/fig_lp_case.csv
   Case --draw(): stacked panels, shared x axis----> paper/figs/fig_lp_case.pdf (page SIZE, no crop)
```

Port of the legacy dfb57f0 exp2/analyze/fig_lp_case.py. Time 0 of a panel = t_arrival_ns of the request in that
run (each run has its own clock origin). Lane LLaMA: running segments = [t_start, t_end] minus the pauses
[t_pause, t_resume] (t_resume null: t_end), pauses hatched. Lane BERT, YOLO: one bar [t_start, t_end] per request
that overlaps the LLaMA lifetime [t_admit, t_end], in sub-rows when bars overlap in time. A bar is final when its
exit is at least configs/defaults.toml families.<family>.target_exit, else shallow. A dashed line marks the LLaMA
deadline. One "lp_case_panel" info event per panel replaces the legacy caption print (summary, :81-87).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import string
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import tomllib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import BuildContext, StepResult
from coexit.analysis.figures.style import FAMILY_NAME, GRID_GREY, METHOD_NAME, apply_style, save
from coexit.core.config import FamilyConfig, validate
from coexit.core.request_types import ContractError, default_checkpoints, parse_type_id

log = logging.getLogger(__name__)

Row = Mapping[str, Any]

FIGURE = "fig_lp_case"
SET = "dl201"  # configs/analysis.toml sets.dl201 = legacy session_run3dl_201 (steps.py _FIGURES lp_case)
# Selection: exp2-method-grounding CONTEXT.md:839 (fig_lp_case --runs .../dl201_B_p_rho090_coexit_r0
# .../dl201_B_p_rho090_coexit_lp_r0 --labels CoExit CoExit-LP --req r000434). (method, condition id), top to bottom.
PANELS = (("coexit", "dl201_B_p_rho090_coexit_r0"), ("coexit_lp", "dl201_B_p_rho090_coexit_lp_r0"))
REQ_ID = "r000434"
DEFAULTS = "configs/defaults.toml"
HEADER = (
    "panel",
    "part",
    "req_id",
    "family",
    "exit",
    "final",
    "t0_s",
    "t1_s",
    "sub",
    "deadline_s",
    "paused_ms",
    "outcome",
    "reached",
    "target",
    "on_time",
)  # tests/golden/legacy/SCOPE.toml entry figdata-fig_lp_case columns
OTHER_FAMILIES = ("bert", "yolo")  # fig_lp_case.py:52, the families of the lower lane
FINAL_C, SHALLOW_C, PAUSE_C = "#0072B2", "#56B4E9", "#7F7F7F"  # fig_lp_case.py:31
OUTCOME_TEXT = {"truncated": "stopped at the next deadline check"}  # fig_lp_case.py:32
SIZE = (6.97, 2.7)  # fig_lp_case.py:33, text width (in)
BAR_H, Y_LLAMA = 0.5, 0.85  # fig_lp_case.py:34, bar height and y of the LLaMA lane (lane BERT, YOLO at y = 0)
LABEL_GAP_S = (
    0.2  # fig_lp_case.py:35, family labels closer than this share one label or the later one is dropped
)
_NS, _MS = 1e9, 1e6


@dataclasses.dataclass(frozen=True)
class Bar:
    """One BERT or YOLO request in the LLaMA lifetime; times in s since the LLaMA arrival."""

    req_id: str
    family: str
    exit: int
    final: bool
    t0: float
    t1: float
    sub: int
    """Sub-row of the lower lane: the first one free at t0."""


@dataclasses.dataclass(frozen=True)
class Case:
    """The drawable intervals of one LLaMA request in one run (legacy case dict, fig_lp_case.py:39-65)."""

    req_id: str
    family: str
    exit: int
    final: bool
    start: float
    end: float
    deadline: float | None
    run: list[tuple[float, float]]
    pause: list[tuple[float, float]]
    paused_ms: float
    outcome: str
    reached: int | None
    target: int
    on_time: bool
    others: list[Bar]


def final_exits(root: Path) -> dict[str, int]:
    """Return the final (target) exit per family from configs/defaults.toml; a lower exit is shallow.

    Raises:
        ContractError: A family table does not validate as FamilyConfig.
    """
    with (root / DEFAULTS).open("rb") as fh:
        families = tomllib.load(fh)["families"]
    return {
        name: validate(FamilyConfig, fam, f"{DEFAULTS} families.{name}").final_exit
        for name, fam in families.items()
    }


def _others(rows: Sequence[Row], llama: Row, final_exit: Mapping[str, int]) -> list[Bar]:
    """Return the BERT and YOLO requests whose [t_start, t_end] overlaps [t_admit, t_end] of llama, by start."""
    t_arr, t_end = llama["t_arrival_ns"], llama["t_end_ns"]
    near = [
        r
        for r in rows
        if r["family"] in OTHER_FAMILIES
        and r["t_start_ns"] is not None
        and r["t_end_ns"] is not None
        and r["t_start_ns"] < t_end
        and r["t_end_ns"] > llama["t_admit_ns"]
    ]
    out: list[Bar] = []
    free_at: list[int] = []
    for r in sorted(near, key=lambda r: r["t_start_ns"]):
        sub = next((k for k, t in enumerate(free_at) if t <= r["t_start_ns"]), len(free_at))
        free_at[sub : sub + 1] = [r["t_end_ns"]]
        fam, ex = parse_type_id(r["run_type_id"])
        t0, t1 = (r["t_start_ns"] - t_arr) / _NS, (r["t_end_ns"] - t_arr) / _NS
        out.append(Bar(r["req_id"], fam, ex, ex >= final_exit[fam], t0, t1, sub))
    return out


def case(rows: Sequence[Row], req_id: str, final_exit: Mapping[str, int]) -> Case:
    """Return the drawable intervals of the LLaMA request req_id in one run, in s since its own t_arrival_ns.

    run = [t_start, t_end] minus the pauses (t_resume null: t_end). target = the last checkpoint of the run type
    (the rule of coexit.core.records RequestRow); on_time = no deadline or t_done <= deadline.

    Args:
        rows: Every request row of the run (RequestRow fields).
        req_id: The LLaMA request.
        final_exit: Final exit per family (final_exits).

    Raises:
        ContractError: The request is missing or never ran.
    """
    llama = next((r for r in rows if r["req_id"] == req_id), None)
    if llama is None or llama["t_start_ns"] is None:
        raise ContractError(f"request {req_id} is missing or never ran")
    t_arr, t_end, dl = llama["t_arrival_ns"], llama["t_end_ns"], llama["t_deadline_ns"]
    pauses = [(p[2], t_end if p[3] is None else p[3]) for p in llama["pauses"] or ()]
    cuts = [(t - t_arr) / _NS for t in [llama["t_start_ns"], *(t for p in pauses for t in p), t_end]]
    fam, ex = parse_type_id(llama["run_type_id"])
    return Case(
        req_id=req_id,
        family=fam,
        exit=ex,
        final=ex >= final_exit[fam],
        start=cuts[0],
        end=cuts[-1],
        deadline=None if dl is None else (dl - t_arr) / _NS,
        run=list(zip(cuts[::2], cuts[1::2], strict=True)),
        pause=list(zip(cuts[1:-1:2], cuts[2:-1:2], strict=True)),
        paused_ms=sum(b - a for a, b in pauses) / _MS,
        outcome=llama["outcome"],
        reached=llama["reached"],
        target=default_checkpoints(fam, ex)[-1],
        on_time=dl is None or llama["t_done_ns"] <= dl,
        others=_others(rows, llama, final_exit),
    )


def end_text(c: Case) -> str:
    """Return '<reached> of <target> tokens, <how>', the label at the end of the LLaMA bar (fig_lp_case.py:68-74)."""
    if c.outcome == "complete":
        how = "on time" if c.on_time else "late"
    else:
        how = OUTCOME_TEXT.get(c.outcome, c.outcome.replace("_", " "))
    return f"{c.reached or 0} of {c.target} tokens, {how}"


def _labels(others: Sequence[Bar]) -> list[tuple[float, str]]:
    """Return [(x, family)] of the family labels (fig_lp_case.py:90-104).

    One label per run of same-family bars less than LABEL_GAP_S apart, at its centre (at least LABEL_GAP_S / 2 from
    time 0); a label closer than LABEL_GAP_S to the previous one is dropped.
    """
    groups: list[list[Any]] = []
    for b in others:
        if groups and groups[-1][0] == b.family and b.t0 - groups[-1][2] < LABEL_GAP_S:
            groups[-1][2] = b.t1
        else:
            groups.append([b.family, b.t0, b.t1])
    out: list[tuple[float, str]] = []
    for fam, t0, t1 in groups:
        x = max((t0 + t1) / 2, LABEL_GAP_S / 2)
        if not out or x - out[-1][0] >= LABEL_GAP_S:
            out.append((x, fam))
    return out


def _colour(final: bool) -> str:
    return FINAL_C if final else SHALLOW_C


def _bars(ax: Axes, c: Case) -> None:
    """Draw the LLaMA run and pause segments, the BERT and YOLO bars in sub-rows and their family labels."""
    # fig_lp_case.py:109, a white edge keeps adjacent bars apart
    bar = {"edgecolor": "white", "linewidth": 0.8}
    y_llama = (Y_LLAMA - BAR_H / 2, BAR_H)
    ax.broken_barh([(a, b - a) for a, b in c.run], y_llama, facecolors=_colour(c.final), **bar)
    ax.broken_barh(
        [(a, b - a) for a, b in c.pause],
        y_llama,
        facecolors="white",
        edgecolor=PAUSE_C,
        hatch="////",
        linewidth=0.8,
    )
    n = 1 + max((b.sub for b in c.others), default=0)
    for b in c.others:
        y = (BAR_H / 2 - (b.sub + 1) * BAR_H / n, BAR_H / n)
        ax.broken_barh([(b.t0, b.t1 - b.t0)], y, facecolors=_colour(b.final), **bar)
    for x, fam in _labels(c.others):
        ax.text(x, -BAR_H / 2 - 0.06, FAMILY_NAME[fam], ha="center", va="top")  # fig_lp_case.py:119


def _panel(ax: Axes, c: Case, title: str) -> None:
    """Draw lane LLaMA at y = Y_LLAMA and lane BERT, YOLO at y = 0 with its family labels (fig_lp_case.py:107-130)."""
    _bars(ax, c)
    if c.deadline is not None:
        ax.axvline(c.deadline, color="black", linestyle="--", linewidth=1.2, zorder=3)
    ax.text(
        c.end,
        Y_LLAMA + BAR_H / 2 + 0.06,
        end_text(c),
        ha="right",
        va="bottom",
        zorder=4,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
    )  # fig_lp_case.py:122-123
    ax.annotate(
        title,
        (0.0, 1.0),
        xycoords="axes fraction",
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        fontweight="bold",
    )  # fig_lp_case.py:124-125
    ax.set_yticks([Y_LLAMA, 0], ["LLaMA", "BERT, YOLO"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.9, 1.75)  # fig_lp_case.py:128
    ax.grid(axis="x", color=GRID_GREY, linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)


def _legend_handles() -> list[Any]:
    """Return the four legend entries of fig_lp_case.py:142-145."""
    return [
        mpatches.Patch(facecolor=FINAL_C, label="Final exit"),
        mpatches.Patch(facecolor=SHALLOW_C, label="Shallow exit"),
        mpatches.Patch(facecolor="white", edgecolor=PAUSE_C, hatch="////", label="Pause"),
        Line2D([], [], color="black", linestyle="--", linewidth=1.2, label="LLaMA deadline"),
    ]


def draw(cases: Sequence[Case], titles: Sequence[str]) -> Figure:
    """Return the stacked panels with a shared x axis, one per case, top to bottom (fig_lp_case.py:133-154).

    Call apply_style("print", ...) first. The x axis ends at the next 0.1 s above max(end, deadline) + 0.1.
    """
    fig, axes = plt.subplots(len(cases), 1, figsize=SIZE, sharex=True, squeeze=False)
    for ax, c, title in zip(axes[:, 0], cases, titles, strict=True):
        _panel(ax, c, title)
    right = max(max(c.end, c.deadline or 0.0) for c in cases)
    axes[-1, 0].set_xlim(0.0, math.ceil((right + 0.1) * 10) / 10)  # fig_lp_case.py:140
    axes[-1, 0].set_xlabel("Time since the LLaMA request arrived (s)")
    fig.legend(
        handles=_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        handlelength=1.8,
        columnspacing=1.5,
    )  # fig_lp_case.py:146-147
    fig.subplots_adjust(left=0.15, right=0.99, top=0.86, bottom=0.17, hspace=0.25)  # fig_lp_case.py:148
    return fig


def figdata(panel: str, c: Case) -> list[dict[str, object]]:
    """Return the figdata rows of one panel: part llama, then the run and pause segments, then part other."""
    head = {"panel": panel}
    rows: list[dict[str, object]] = [
        {
            **head,
            "part": "llama",
            "req_id": c.req_id,
            "family": c.family,
            "exit": c.exit,
            "final": c.final,
            "t0_s": c.start,
            "t1_s": c.end,
            "deadline_s": c.deadline,
            "paused_ms": c.paused_ms,
            "outcome": c.outcome,
            "reached": c.reached,
            "target": c.target,
            "on_time": c.on_time,
        }
    ]
    for part, segments in (("run", c.run), ("pause", c.pause)):
        rows += [{**head, "part": part, "t0_s": a, "t1_s": b} for a, b in segments]
    rows += [
        {
            **head,
            "part": "other",
            "req_id": b.req_id,
            "family": b.family,
            "exit": b.exit,
            "final": b.final,
            "t0_s": b.t0,
            "t1_s": b.t1,
            "sub": b.sub,
        }
        for b in c.others
    ]
    return rows


def _condition_rows(refs: Sequence[raw_runs.RunRef], cid: str) -> list[dict[str, Any]]:
    """Return every request row of condition cid from the first run of the set that holds it."""
    for ref in refs:
        if (ref.path / cid / "manifest.json").is_file():
            return list(raw_runs.rows(ref, cid))
    raise ContractError(f"analysis set {SET}: no run holds condition {cid}")


def _log_panel(panel: str, c: Case) -> None:
    """Log the caption facts of one panel (replaces the legacy summary print, fig_lp_case.py:81-87)."""
    others = [
        f"{FAMILY_NAME[b.family]} exit {b.exit} ({'final' if b.final else 'shallow'})" for b in c.others
    ]
    fields = {
        "panel": panel,
        "req_id": c.req_id,
        "exit": c.exit,
        "final": c.final,
        "start_s": round(c.start, 3),
        "end_s": round(c.end, 3),
        "deadline_s": c.deadline,
        "outcome": c.outcome,
        "tokens": f"{c.reached or 0} of {c.target}",
        "pauses": len(c.pause),
        "paused_ms": round(c.paused_ms),
        "others": others,
    }
    log.info("lp_case_panel", extra={"fields": fields})


def run(ctx: BuildContext) -> StepResult:
    """Draw fig_lp_case (step figures_lp_case).

    Args:
        ctx: Build context; reads the PANELS conditions of the dl201 set and configs/defaults.toml [families].

    Returns:
        rows_in = request rows read (both conditions), rows_out = figdata rows written.
    """
    final_exit = final_exits(ctx.root)
    refs = raw_runs.runs(ctx.cfg, SET, ctx.root / "data" / "raw")
    cases: list[Case] = []
    data: list[dict[str, object]] = []
    titles: list[str] = []
    rows_in = 0
    for tag, (method, cid) in zip(string.ascii_lowercase, PANELS, strict=False):
        rows = _condition_rows(refs, cid)
        rows_in += len(rows)
        c, panel = case(rows, REQ_ID, final_exit), METHOD_NAME[method]
        _log_panel(panel, c)
        cases.append(c)
        data += figdata(panel, c)
        titles.append(f"({tag}) {panel}")
    apply_style("print", ctx.cfg.figure)
    rows_out = save(draw(cases, titles), FIGURE, data, HEADER, ctx.root, tight=False)
    return StepResult(rows_in=rows_in, rows_out=rows_out)
