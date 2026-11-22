"""Overview figure of CoExit and CoExit-LP at one scheduling event (paper Section 4.1, fig:coexit-overview).

```
configs/defaults.toml      f, delta, families (exits, D_m) --+
data/frozen/slowdown.json  params.beta["<fam>|<f>"] ---------+--> overview_numbers() --> Overview
data/frozen/types.json.gz  tau_s[f].p95 of bert floor, target +                              |
                                                                                             v
   +--------+--------------------+------------------------+        _draw(): one Figure, one Axes
   | Inputs | (a) queues, run A  | (b) slowdown, gate     |        whose data units are inches
   +--------+--------------------+------------------------+                     |
   | (c) decisions, finish times, misses | (d) selection  |                     v
   +-------------------------------------+----------------+    save(tight=False) --> paper/figs/<fig>.pdf
                                                                                 --> outputs/figdata/<fig>.csv
```

Port of the flat script paper/figs_src/fig_coexit_overview.py (HEAD 8f182fb), which draws no title. A ":N"
comment points to line N of that script. Layout numbers (inches, points) and figure-selection literals stay
here (PLAN_v1_1 A6: figures/ is outside the knob scope).

Numbers drawn (script docstring :14-27):

| Number | Source |
|---|---|
| f | configs/defaults.toml [experiment_defaults.open] gpu_mhz |
| beta_m | data/frozen/slowdown.json params.beta["<fam>|<f>"] |
| c_hat of a pair | sum over the pair of 1 / (1 + beta_m) |
| allowed | c_hat >= 1 + delta, the CoExit gate (core/policies.py:197-202) |
| delta | methods.coexit.cap_margin |
| D_m and d_r | families.<fam>.deadline_s |
| shallow, final | data/frozen/types.json.gz P95 solo latency at f of bert floor_exit, target_exit |
| S_B | 1 + beta_bert |

Two assumed values of the illustrative example stay literals (:22-24): the next preemption point of LLaMA,
12 ms after T, and 0.85 s of LLaMA solo work left under wait.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import tomllib
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.text import Text

from coexit.analysis.build_steps import BuildContext, StepResult
from coexit.analysis.figures.style import FAMILY_COLOR, FAMILY_NAME, METHOD_NAME, apply_style, save
from coexit.core.config import COEXIT, COEXIT_LP, CoExitRule, FamilyConfig, validate
from coexit.core.records import SlowdownFile, TypeTable
from coexit.core.request_types import ContractError, type_id

NAME = "fig_coexit_overview"
HEADER = ("part", "item", "value")
DEFAULTS = "configs/defaults.toml"
FROZEN_SLOWDOWN = "data/frozen/slowdown.json"
FROZEN_TYPES = "data/frozen/types.json.gz"
R_FAMILY, A_FAMILY = "bert", "llama"  # :19 the queue head r is BERT, the run set A holds one LLaMA request
PAIRS = (("bert", "yolo"), ("bert", "llama"), ("yolo", "llama"))  # :213 the pairs of panel (b)
# Candidate decisions (label, mode, exit of r) in the tie order "deeper exit first" (:252-262, :321-322).
DECISIONS = (
    ("pause + final", "pause", "target"),
    ("co-run final", "corun", "target"),
    ("pause + shallow", "pause", "floor"),
    ("co-run shallow", "corun", "floor"),
    ("wait", "wait", None),
)
EXPECTED_SELECTION = {COEXIT: "co-run shallow", COEXIT_LP: "pause + final"}  # :27, as panel (d) draws
T_TOK_MS = 12.0  # :22-23, :250 assumed next preemption point of LLaMA after T
LLAMA_LEFT_MS = 850.0  # :24 assumed LLaMA solo work left under wait

W, H = 5.15, 3.2  # :40 inches; width = \textwidth of sn-jnl (31 pc)
COL = FAMILY_COLOR  # :41
INK, GREY, MID = "#1A1A1A", "#5F6670", "#9AA3AD"  # :42
PANEL_BG, PANEL_EDGE, INPUT_BG = "#F3F5F8", "#B4BDC8", "#FBF7EE"  # :43
BAR_GREY = "#8C96A3"  # :219
FS_T, FS = 8.0, 7.0  # :44 pt; configs [figure] has no overview sizes
AP = "A" + chr(0x2032)  # :45 A prime as the Unicode prime (the TeX prime sits too high in STIX mathtext)
ARR = r"$\rightarrow$"  # :46
OVERVIEW_RC = {  # :48-51; pdf.fonttype comes from configs/analysis.toml through apply_style
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": FS,
    "hatch.linewidth": 0.55,
}
LP_DASH = (0, (2.2, 1.4))  # :279, :305
HATCH = "//////"  # :274, :312

# Layout in inches (:138-146).
BOT_Y0, BOT_H = 0.03, 1.56
TOP_Y0, TOP_H = 1.69, 1.48
IN_X0, IN_W = 0.04, 0.90
A_X0, A_W = 1.04, 1.80
B_X0, B_W = 2.96, 2.15
C_X0, C_W = 0.04, 3.46
D_X0, D_W = 3.62, 1.49
TOP = TOP_Y0 + TOP_H
BTOP = BOT_Y0 + BOT_H
ROW_Y = {"bert": TOP - 0.76, "yolo": TOP - 0.98, "llama": TOP - 1.20}  # :170 queue rows of panel (a)
QX0, QX1, QH = A_X0 + 0.58, A_X0 + 0.94, 0.14  # :172
GX0, GX1 = A_X0 + 1.07, A_X0 + 1.74  # :173
N_TOK = 8  # :194 LLaMA tokens drawn in the GPU lane
XB0, K_IN = B_X0 + 0.72, 0.65 / 0.25  # :214 x of throughput 1.0, inches per unit of throughput
BAR_Y = (TOP - 1.01, TOP - 1.13, TOP - 1.25)  # :216
OX0, OW = C_X0 + 0.06, 0.84  # :234 decision labels
TX0, TX1, TMAX_MS = C_X0 + 0.98, C_X0 + 2.33, 180.0  # :235 time axis, ms after T
LX = C_X0 + 2.47  # :236 deadline-miss column
ROW_C_Y = tuple(BTOP - 0.655 - 0.13 * i for i in range(len(DECISIONS)))  # :263
LH, RH, LOFF, ROFF = 0.05, 0.068, 0.04, -0.03  # :264 LLaMA and r lane heights and offsets


@dataclass(frozen=True)
class CandidateDecision:
    """One candidate decision of panel (c): its predicted finish of r and its deadline misses."""

    label: str
    mode: str
    """One of: pause (CoExit-LP only), corun, wait."""
    finish_ms: float
    """Predicted finish time of r after T."""
    misses: int
    in_o: bool
    """False only for a co-run decision that misses: it is not in O_r."""


@dataclass(frozen=True)
class Overview:
    """Every data and config number the overview figure draws."""

    f_mhz: int
    beta: dict[str, float]
    delta: float
    deadline_s: dict[str, float]
    tau_p95_s: dict[str, float]
    """P95 solo latency at f of the floor and target type of r, keyed by type id."""
    throughput: dict[tuple[str, str], float]
    allowed: dict[tuple[str, str], bool]
    decisions: tuple[CandidateDecision, ...]
    selected: dict[str, str]
    """Method -> label of the selected decision."""


# ----------------------------------------------------------------------------------------------- numbers
def _defaults(root: Path) -> tuple[int, float, dict[str, FamilyConfig]]:
    """Return (f, delta, families) from configs/defaults.toml."""
    with (root / DEFAULTS).open("rb") as fh:
        raw = tomllib.load(fh)
    fams = {n: validate(FamilyConfig, d, f"{DEFAULTS} families.{n}") for n, d in raw["families"].items()}
    gate = validate(CoExitRule, raw["methods"][COEXIT], f"{DEFAULTS} methods.{COEXIT}")
    return int(raw["experiment_defaults"]["open"]["gpu_mhz"]), gate.margin_delta, fams


def _frozen(root: Path, f_mhz: int) -> tuple[dict[str, float], dict[str, float]]:
    """Return (beta per family at f, P95 solo latency in s per type id at f) from data/frozen."""
    sd = SlowdownFile.from_legacy(json.loads((root / FROZEN_SLOWDOWN).read_text(encoding="utf-8")))
    beta = {fam: float(sd.params["beta"][f"{fam}|{f_mhz}"]) for fam in FAMILY_NAME}
    with gzip.open(root / FROZEN_TYPES, "rt", encoding="utf-8") as fh:
        types = TypeTable.from_legacy(json.load(fh))
    return beta, {t.type_id: t.tau_s[f_mhz].p95 for t in types.types if f_mhz in t.tau_s}


def decisions(tau_ms: Mapping[str, float], s_r: float, dr_ms: float) -> tuple[CandidateDecision, ...]:
    """Predict the finish of r and the deadline misses of each candidate decision (script docstring :19-26).

    Args:
        tau_ms: P95 solo latency of r in ms, keyed "floor" (shallow exit) and "target" (final exit).
        s_r: Predicted slowdown of r next to LLaMA, 1 + beta_r.
        dr_ms: Relative deadline of r in ms.

    Returns:
        The decisions in tie order. Pause: r starts at the next preemption point and runs solo. Co-run: r runs
        slowed by s_r from T. Wait: r starts when LLaMA ends and runs its shallow exit (its earliest finish).
    """
    out = []
    for label, mode, exit_kind in DECISIONS:
        if mode == "pause":
            finish = T_TOK_MS + tau_ms[exit_kind]
        elif mode == "corun":
            finish = tau_ms[exit_kind] * s_r
        else:
            finish = LLAMA_LEFT_MS + tau_ms["floor"]
        miss = int(finish > dr_ms)
        out.append(CandidateDecision(label, mode, finish, miss, not (mode == "corun" and miss)))
    return tuple(out)


def select(decs: Sequence[CandidateDecision], pause: bool) -> str:
    """Return the label of the decision in O_r with the fewest misses; ties go to the earlier (deeper) one.

    Args:
        decs: Candidate decisions in tie order.
        pause: True for CoExit-LP; CoExit has no pause decisions (script docstring :25-27).
    """
    cands = [d for d in decs if d.in_o and (pause or d.mode != "pause")]
    return min(cands, key=lambda d: d.misses).label


def overview_numbers(root: Path) -> Overview:
    """Compute every number of the figure from configs/defaults.toml and data/frozen.

    Raises:
        ContractError: The selections differ from the ones panel (d) draws (co-run shallow, pause + final).
    """
    f_mhz, delta, fams = _defaults(root)
    beta, p95 = _frozen(root, f_mhz)
    r_cfg = fams[R_FAMILY]
    ids = {"floor": type_id(R_FAMILY, r_cfg.shallow_exit), "target": type_id(R_FAMILY, r_cfg.final_exit)}
    thr = {pair: sum(1.0 / (1.0 + beta[m]) for m in pair) for pair in PAIRS}
    decs = decisions({k: p95[t] * 1e3 for k, t in ids.items()}, 1.0 + beta[R_FAMILY], r_cfg.deadline_s * 1e3)
    selected = {COEXIT: select(decs, pause=False), COEXIT_LP: select(decs, pause=True)}
    if selected != EXPECTED_SELECTION:
        raise ContractError(f"{NAME}: selections {selected} differ from the drawn {EXPECTED_SELECTION}")
    return Overview(
        f_mhz=f_mhz,
        beta=beta,
        delta=delta,
        deadline_s={n: c.deadline_s for n, c in fams.items()},
        tau_p95_s={t: p95[t] for t in ids.values()},
        throughput=thr,
        allowed={pair: v >= 1.0 + delta for pair, v in thr.items()},
        decisions=decs,
        selected=selected,
    )


def figdata(ov: Overview) -> list[dict[str, object]]:
    """Return the figdata rows (part, item, value): one row per data or config number the figure draws."""
    rows: list[dict[str, object]] = [{"part": "gpu_mhz", "item": "open", "value": ov.f_mhz}]
    rows += [{"part": "beta", "item": fam, "value": ov.beta[fam]} for fam in ROW_Y]
    rows += [{"part": "deadline_s", "item": fam, "value": ov.deadline_s[fam]} for fam in ROW_Y]
    rows.append({"part": "margin", "item": COEXIT, "value": ov.delta})
    for pair in PAIRS:
        item = "+".join(pair)
        rows.append({"part": "throughput", "item": item, "value": ov.throughput[pair]})
        rows.append({"part": "allowed", "item": item, "value": ov.allowed[pair]})
    rows += [{"part": "tau_p95_s", "item": t, "value": s} for t, s in ov.tau_p95_s.items()]
    for d in ov.decisions:
        rows.append({"part": "finish_ms", "item": d.label, "value": d.finish_ms})
        rows.append({"part": "misses", "item": d.label, "value": d.misses})
    rows += [{"part": "selected", "item": m, "value": label} for m, label in ov.selected.items()]
    return rows


# ------------------------------------------------------------------------------------------ drawing helpers
def _tint(c: str, f: float) -> tuple[float, float, float]:
    """Mix colour c with white; f = share of c (:54-57)."""
    r, g, b = to_rgb(c)
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


def _text(ax: Axes, x: float, y: float, s: str, size: float = FS, **kw: object) -> Text:
    """Write s at (x, y) in inches; left aligned, vertically centred, ink colour by default (:68-72)."""
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    kw.setdefault("color", INK)
    return ax.text(x, y, s, fontsize=size, **kw)


def _width_in(ax: Axes, t: Text) -> float:
    """Return the rendered width of a text artist in inches (:75-77)."""
    fig = ax.get_figure(root=True)
    return t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi


def _box(ax: Axes, xywh: tuple[float, float, float, float], r: float = 0.025, **kw: object) -> None:
    """Draw a rounded box; kw override the face, edge, width, style and zorder defaults (:80-84)."""
    x, y, w, h = xywh
    props = {"fc": "white", "ec": INK, "lw": 0.6, "ls": "-", "zorder": 2, **kw}
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **props))


def _rect(ax: Axes, xywh: tuple[float, float, float, float], fc: object, **kw: object) -> None:
    """Draw a plain rectangle, no edge and zorder 3 by default (:87-90)."""
    x, y, w, h = xywh
    ax.add_patch(Rectangle((x, y), w, h, **{"fc": fc, "ec": "none", "lw": 0.0, "zorder": 3, **kw}))


def _arrow(
    ax: Axes, p0: tuple[float, float], p1: tuple[float, float], lw: float = 0.9, ms: float = 7
) -> None:
    """Draw a filled-head arrow from p0 to p1 (:93-96)."""
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=INK, zorder=5, shrinkA=0, shrinkB=0
        )
    )


def _step_head(
    ax: Axes, xy: tuple[float, float], n: int, name: str, sigs: Sequence[str], sig_dx: float = 0.16
) -> None:
    """Draw a black numbered circle, the bold step name and the input -> output lines below it (:99-110)."""
    x, y = xy
    ax.add_patch(Circle((x + 0.066, y), 0.066, fc="black", ec="none", zorder=6))
    _text(ax, x + 0.066, y - 0.004, str(n), ha="center", color="white", weight="bold", zorder=7)
    _text(ax, x + 0.16, y, name, weight="bold")
    for k, s in enumerate(sigs):
        _text(ax, x + sig_dx, y - 0.122 * (k + 1), s)


def _title2(ax: Axes, xy: tuple[float, float], first: str, second: str) -> None:
    """Draw a two-line panel title; line 2 starts under the word after the panel letter (:113-119)."""
    x, y = xy
    _text(ax, x, y, first, size=FS_T, weight="bold")
    lead = _text(ax, x, -1, first.split(" ")[0] + " ", size=FS_T, weight="bold")
    _text(ax, x + _width_in(ax, lead), y - 0.12, second, size=FS_T, weight="bold")
    lead.remove()


def _check(ax: Axes, x: float, y: float, color: str = INK) -> None:
    """Draw a check mark centred near (x, y) (:122-124)."""
    ax.plot(
        [x - 0.035, x - 0.010, x + 0.040],
        [y, y - 0.030, y + 0.038],
        color=color,
        lw=1.1,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=6,
    )


def _cross(ax: Axes, x: float, y: float, color: str = INK) -> None:
    """Draw a cross centred at (x, y) (:127-130)."""
    d = 0.028
    for dy in (d, -d):
        ax.plot([x - d, x + d], [y - dy, y + dy], color=color, lw=1.1, solid_capstyle="round", zorder=6)


def _panel(ax: Axes, xywh: tuple[float, float, float, float], fc: str = PANEL_BG) -> None:
    """Draw the background box of a panel (:133-134)."""
    _box(ax, xywh, r=0.05, fc=fc, ec=PANEL_EDGE, lw=0.7, zorder=0)


def _time_to_x(ms: float) -> float:
    """Return the x in inches of a time in ms after T on the time axis of panel (c) (:246-247)."""
    return TX0 + (TX1 - TX0) * ms / TMAX_MS


# ----------------------------------------------------------------------------------------------- panels
def _inputs(ax: Axes, ov: Overview) -> None:
    """Draw the inputs column: cost profile, slowdown model, margin delta (:149-162)."""
    _panel(ax, (IN_X0, TOP_Y0, IN_W, TOP_H), fc=INPUT_BG)
    _text(ax, IN_X0 + 0.06, TOP - 0.095, "Inputs", size=FS_T, weight="bold")
    _text(ax, IN_X0 + 0.06, TOP - 0.215, "(profiled offline)", color=GREY)
    boxes = (
        ("Cost profile:", "P95 solo latency", r"$\tau_t$"),
        ("Linear slowdown", "model, coefficients", r"$\beta_m$"),
        (rf"Margin $\delta$ = {ov.delta:g}",),
    )
    bx, bw, y = IN_X0 + 0.04, IN_W - 0.08, TOP - 0.29
    for lines in boxes:
        h = 0.07 + 0.12 * len(lines)
        _box(ax, (bx, y - h, bw, h), ec=MID)
        for k, ln in enumerate(lines):
            _text(ax, bx + 0.04, y - 0.095 - 0.12 * k, ln)
        y -= h + 0.05


def _panel_a(ax: Axes, ov: Overview) -> None:
    """Draw panel (a): the three queues with their deadlines and the queue head r (step 1, :165-186)."""
    _panel(ax, (A_X0, TOP_Y0, A_W, TOP_H))
    _text(ax, A_X0 + 0.06, TOP - 0.095, "(a) Queues and running requests", size=FS_T, weight="bold")
    sigs = [rf"queues, run set $A$ at time $T$  {ARR}", r"queue head $r$"]
    _step_head(ax, (A_X0 + 0.05, TOP - 0.25), 1, "Queue head", sigs)
    for fam, yc in ROW_Y.items():
        _text(ax, A_X0 + 0.06, yc + 0.045, FAMILY_NAME[fam], size=7.5, weight="bold", color=COL[fam])
        _text(ax, A_X0 + 0.06, yc - 0.065, rf"$D_m$: {ov.deadline_s[fam]:g} s")
        top, bot = yc + QH / 2, yc - QH / 2
        ax.plot([QX0, QX1, QX1, QX0], [top, top, bot, bot], color=INK, lw=0.7, zorder=3)
        ax.plot([QX1 - 0.16] * 2, [bot, top], color=MID, lw=0.4, zorder=3)
        _arrow(ax, (QX1 + 0.015, yc), (GX0 - 0.015, yc), lw=0.7, ms=6)
    yb, yl = ROW_Y[R_FAMILY], ROW_Y[A_FAMILY]
    _rect(ax, (QX1 - 0.14, yb - 0.055, 0.12, 0.11), COL[R_FAMILY], ec=INK, lw=1.0, zorder=4)
    _text(ax, QX1 - 0.08, yb - 0.003, r"$r$", ha="center", color="white", zorder=5)
    _text(ax, QX1, yb + 0.155, r"queue head $r$", ha="right")
    fc = _tint(COL[A_FAMILY], 0.35)
    _rect(ax, (QX1 - 0.14, yl - 0.055, 0.12, 0.11), fc, ec=COL[A_FAMILY], lw=0.6, zorder=4)
    _gpu(ax)


def _gpu(ax: Axes) -> None:
    """Draw the GPU box of panel (a): idle lanes, LLaMA tokens, next preemption point (:187-203)."""
    yb, yl = ROW_Y["bert"], ROW_Y["llama"]
    _box(ax, (GX0, yl - 0.10, GX1 - GX0, yb - yl + 0.20), lw=0.8)
    _text(ax, (GX0 + GX1) / 2, yb + 0.155, r"GPU, run set $A$", ha="center")
    for fam in ("bert", "yolo"):
        yc = ROW_Y[fam]
        lane = (GX0 + 0.05, yc - 0.05, GX1 - GX0 - 0.10, 0.10)
        _box(ax, lane, r=0.015, fc="none", ec=MID, lw=0.5, ls=(0, (2, 1.5)))
        _text(ax, (GX0 + GX1) / 2, yc - 0.004, "idle", ha="center", color=GREY, style="italic")
    tw = (GX1 - GX0 - 0.10) / N_TOK
    for k in range(N_TOK):
        x = GX0 + 0.05 + k * tw
        fc = COL["llama"] if k < 4 else _tint(COL["llama"], 0.25)
        _rect(ax, (x, yl - 0.045, tw, 0.09), fc, ec="white", lw=0.5)
        if k == 4:
            _rect(ax, (x, yl - 0.045, tw * 0.55, 0.09), COL["llama"])
    xb = GX0 + 0.05 + 5 * tw
    ax.plot([xb, xb], [yl - 0.075, yl + 0.075], color=INK, lw=1.3, zorder=6)
    ax.plot([xb, xb], [yl - 0.075, yl - 0.15], color=INK, lw=0.6, zorder=6)
    _text(ax, A_X0 + A_W - 0.04, yl - 0.195, "next preemption point (token boundary)", ha="right")


def _panel_b(ax: Axes, ov: Overview) -> None:
    """Draw panel (b): slowdown prediction and co-running decision (steps 2 and 3, :206-212)."""
    _panel(ax, (B_X0, TOP_Y0, B_W, TOP_H))
    _title2(ax, (B_X0 + 0.06, TOP - 0.095), "(b) Slowdown prediction and", "co-running decision")
    sig2 = rf"linear slowdown model: ${AP}$ ($A$ plus $r$)  {ARR}  $\hat{{s}}_t({AP})$"
    _step_head(ax, (B_X0 + 0.05, TOP - 0.36), 2, "Slowdown prediction", [sig2])
    sig3 = rf"$\hat{{s}}_t({AP})$, $\delta$  {ARR}  co-run allowed or not"
    _step_head(ax, (B_X0 + 0.05, TOP - 0.63), 3, "Co-running decision", [sig3])
    head = rf"predicted system throughput $\hat{{c}}({AP})$ at {ov.f_mhz} MHz"
    _text(ax, B_X0 + 0.06, TOP - 0.89, head, color=GREY)
    _bars(ax, ov)


def _bars(ax: Axes, ov: Overview) -> None:
    """Draw the predicted system throughput of each pair against 1 and 1 + delta (:213-227)."""
    xd = XB0 + ov.delta * K_IN
    for pair, yc in zip(PAIRS, BAR_Y, strict=True):
        v, ok = ov.throughput[pair], ov.allowed[pair]
        _text(ax, XB0 - 0.05, yc, "+".join(FAMILY_NAME[m] for m in pair), ha="right")
        _rect(ax, (XB0, yc - 0.042, (v - 1.0) * K_IN, 0.084), BAR_GREY)
        xv = max(XB0 + (v - 1.0) * K_IN, xd) + 0.04
        _text(ax, xv, yc, f"{v:.3f}")
        (_check if ok else _cross)(ax, xv + 0.30, yc)
        _text(ax, xv + 0.38, yc, "allowed" if ok else "not allowed", color=GREY)
    span = [BAR_Y[-1] - 0.062, BAR_Y[0] + 0.065]
    ax.plot([XB0, XB0], span, color=INK, lw=0.6, zorder=4)
    ax.plot([xd, xd], span, color=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=4)
    _text(ax, XB0, BAR_Y[-1] - 0.118, "1", ha="center")
    _text(ax, xd + 0.02, BAR_Y[-1] - 0.118, r"$1+\delta$")


def _panel_c(ax: Axes, ov: Overview) -> None:
    """Draw panel (c): candidate decisions, finish-time prediction, deadline misses (steps 4-6, :230-243)."""
    _panel(ax, (C_X0, BOT_Y0, C_W, BOT_H))
    _text(ax, C_X0 + 0.06, BTOP - 0.095, "(c) Finish-time prediction", size=FS_T, weight="bold")
    note = rf"illustrative: $r$ is {FAMILY_NAME[R_FAMILY]}, $A$ holds {FAMILY_NAME[A_FAMILY]}"
    _text(ax, C_X0 + C_W - 0.06, BTOP - 0.095, note, ha="right", style="italic", color=GREY)
    hy = BTOP - 0.255
    sig4 = [r"$r$, $A$, co-running decision", rf"{ARR} $\mathcal{{O}}_r$"]
    _step_head(ax, (C_X0 + 0.05, hy), 4, "Candidate decisions", sig4, sig_dx=0.0)
    sig5 = [rf"$o$, $\tau_t$, $\hat{{s}}$  {ARR}", r"predicted finish times $x_j(o)$"]
    _step_head(ax, (C_X0 + 1.21, hy), 5, "Finish-time prediction", sig5, sig_dx=0.0)
    sig6 = [rf"$x_j(o)$, $d_j$ {ARR} predicted", r"deadline misses $L(o)$"]
    _step_head(ax, (LX, hy), 6, "Deadline misses", sig6, sig_dx=0.0)
    for d, yc in zip(ov.decisions, ROW_C_Y, strict=True):
        _decision_row(ax, d, yc)
    _time_axis(ax, ov.deadline_s[R_FAMILY] * 1e3)
    _legend(ax)


def _segments(d: CandidateDecision) -> tuple[list[tuple[float, float, str]], list[tuple[float, float, str]]]:
    """Return the (start ms, end ms, kind) segments of the LLaMA lane and the r lane (:252-262)."""
    end = min(d.finish_ms, TMAX_MS)
    if d.mode == "pause":
        llama = [(0.0, T_TOK_MS, "solo"), (T_TOK_MS, end, "paused"), (end, TMAX_MS, "solo")]
        return llama, [(T_TOK_MS, end, "solo")]
    if d.mode == "corun":
        return [(0.0, end, "corun"), (end, TMAX_MS, "solo")], [(0.0, end, "corun")]
    return [(0.0, TMAX_MS, "solo")], []


def _draw_segment(ax: Axes, seg: tuple[float, float, str], lane: tuple[float, float], fam: str) -> None:
    """Draw one lane segment: solo full colour, co-run tinted, paused hatched (:267-274)."""
    a, b, kind = seg
    yc, h = lane
    xywh = (_time_to_x(a), yc - h / 2, _time_to_x(b) - _time_to_x(a), h)
    if kind == "solo":
        _rect(ax, xywh, COL[fam])
    elif kind == "corun":
        _rect(ax, xywh, _tint(COL[fam], 0.38))
    else:
        _rect(ax, xywh, "white", ec=COL[fam], lw=0.5, hatch=HATCH)


def _note(d: CandidateDecision) -> str | None:
    """Return the italic note in the r lane of a decision that misses, else None (:256, :261)."""
    if d.mode == "corun" and d.misses:
        return r"$r$ misses $d_r$: not in $\mathcal{O}_r$"
    if d.mode == "wait" and d.misses:
        return rf"$r$ blocked by {FAMILY_NAME[A_FAMILY]}: misses $d_r$"
    return None


def _decision_row(ax: Axes, d: CandidateDecision, yc: float) -> None:
    """Draw one decision: label box, LLaMA and r lanes, note, misses and check or cross (:277-289)."""
    lp = d.mode == "pause"
    style = {"ec": INK, "lw": 0.7, "ls": LP_DASH} if lp else {"ec": MID, "lw": 0.5, "ls": "-"}
    _box(ax, (OX0, yc - 0.055, OW, 0.11), **style)
    _text(ax, OX0 + 0.05, yc - 0.003, d.label, size=7.5, color=INK if d.in_o else GREY)
    lsegs, rsegs = _segments(d)
    for s in lsegs:
        _draw_segment(ax, s, (yc + LOFF, LH), A_FAMILY)
    for s in rsegs:
        _draw_segment(ax, s, (yc + ROFF, RH), R_FAMILY)
    note = _note(d)
    if note:
        _text(
            ax, _time_to_x(3), yc + ROFF - 0.003, note, color=INK if rsegs else GREY, style="italic", zorder=6
        )
    c = INK if d.in_o else MID
    _text(ax, LX + 0.16, yc, str(d.misses), size=7.5, ha="center", color=c)
    (_cross if d.misses else _check)(ax, LX + 0.33, yc, color=c)


def _time_axis(ax: Axes, dr_ms: float) -> None:
    """Draw the deadline d_r of r and the time axis of panel (c) (:290-297)."""
    ya = ROW_C_Y[-1] - 0.095
    ax.plot(
        [_time_to_x(dr_ms)] * 2, [ya, ROW_C_Y[0] + 0.075], color=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=5
    )
    ax.plot([_time_to_x(0), _time_to_x(TMAX_MS)], [ya, ya], color=INK, lw=0.6, zorder=4)
    for ms, lab in ((0.0, "0"), (50.0, "50"), (dr_ms, r"$d_r$"), (150.0, "150")):  # :294 ticks
        ax.plot([_time_to_x(ms)] * 2, [ya, ya - 0.03], color=INK, lw=0.6, zorder=4)
        _text(ax, _time_to_x(ms), ya - 0.075, lab, ha="center")
    _text(ax, _time_to_x(TMAX_MS) + 0.05, ya - 0.075, r"time after $T$ (ms)")


def _legend_key(ax: Axes, x: float, ly: float, kind: str, fam: str) -> None:
    """Draw the key of one legend item of panel (c) (:303-312)."""
    if kind == "lp":
        _box(ax, (x, ly - 0.045, 0.16, 0.09), r=0.012, lw=0.7, ls=LP_DASH)
    elif kind == "corun":
        _rect(ax, (x, ly - 0.035, 0.08, 0.07), _tint(COL[A_FAMILY], 0.38))
        _rect(ax, (x + 0.08, ly - 0.035, 0.08, 0.07), _tint(COL[R_FAMILY], 0.38))
    elif kind == "solo":
        _rect(ax, (x, ly - 0.035, 0.16, 0.07), COL[fam])
    else:
        _rect(ax, (x, ly - 0.035, 0.16, 0.07), "white", ec=COL[fam], lw=0.5, hatch=HATCH)


def _legend(ax: Axes) -> None:
    """Draw the legend row of panel (c); each key follows the width of the previous label (:298-314)."""
    ly = BOT_Y0 + 0.075
    items = (
        ("solo", A_FAMILY, FAMILY_NAME[A_FAMILY]),
        ("solo", R_FAMILY, r"$r$"),
        ("corun", "", "co-running"),
        ("paused", A_FAMILY, "paused"),
        ("lp", "", f"{METHOD_NAME[COEXIT_LP]} only"),
    )
    x = C_X0 + 0.10
    for kind, fam, lab in items:
        _legend_key(ax, x, ly, kind, fam)
        t = _text(ax, x + 0.20, ly - 0.003, lab)
        x += 0.20 + _width_in(ax, t) + 0.14


def _panel_d(ax: Axes, ov: Overview) -> None:
    """Draw panel (d): the decisions in tie order and the method that selects each (step 7, :317-330)."""
    _panel(ax, (D_X0, BOT_Y0, D_W, BOT_H))
    _title2(ax, (D_X0 + 0.06, BTOP - 0.095), "(d) Deadline-aware", "exit selection")
    sig7 = [rf"all $L(o)$ {ARR} $o^\ast$, fewest misses"]
    _step_head(ax, (D_X0 + 0.05, BTOP - 0.355), 7, "Exit selection", sig7)
    _text(ax, D_X0 + 0.07, BTOP - 0.595, "ties: deeper exit first", color=GREY)
    who = {label: METHOD_NAME[m] for m, label in ov.selected.items()}
    cy = BTOP - 0.69
    for d in ov.decisions:
        _box(ax, (D_X0 + 0.07, cy - 0.039, 0.76, 0.078), r=0.015, ec=MID, lw=0.5)
        _text(ax, D_X0 + 0.11, cy - 0.003, d.label)
        if d.label in who:
            _arrow(ax, (D_X0 + 0.96, cy), (D_X0 + 0.86, cy), lw=0.7, ms=5)
            _text(ax, D_X0 + 0.98, cy - 0.003, who[d.label], weight="bold")
        cy -= 0.09
    _actions(ax, cy)


def _actions(ax: Axes, cy: float) -> None:
    """Draw the action of the selected decision below the tie list of panel (d) (:331-337)."""
    _text(ax, D_X0 + 0.07, cy - 0.003, rf"$o^\ast$ {ARR} action", color=GREY)
    acts = (
        r"start $r$ at the exit of $o^\ast$",
        f"pause {FAMILY_NAME[A_FAMILY]}, decide again",
        r"$r$ stays at its queue head",
    )
    cy -= 0.108
    for lab in acts:
        _box(ax, (D_X0 + 0.07, cy - 0.044, D_W - 0.14, 0.088), r=0.015)
        _text(ax, D_X0 + 0.12, cy - 0.003, lab)
        cy -= 0.105


def _flow(ax: Axes) -> None:
    """Draw the flow arrows (a) -> (b) -> (c) -> (d) (:340-342)."""
    yb = ROW_Y["bert"]
    _arrow(ax, (A_X0 + A_W + 0.01, yb), (B_X0 - 0.01, yb), lw=1.0, ms=8)
    _arrow(ax, (B_X0 + 0.29, TOP_Y0 - 0.005), (B_X0 + 0.29, BTOP + 0.005), lw=1.0, ms=8)
    _arrow(ax, (C_X0 + C_W + 0.01, BOT_Y0 + 0.85), (D_X0 - 0.01, BOT_Y0 + 0.85), lw=1.0, ms=8)


def _draw(ov: Overview) -> Figure:
    """Draw the whole figure on one Axes whose data units are inches (:60-65)."""
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    for part in (_inputs, _panel_a, _panel_b, _panel_c, _panel_d):
        part(ax, ov)
    _flow(ax)
    return fig


def run(ctx: BuildContext) -> StepResult:
    """Build step figures_overview: write paper/figs/fig_coexit_overview.pdf and its figdata CSV.

    Args:
        ctx: Build context; the step reads data/frozen/{slowdown.json, types.json.gz} and
            configs/defaults.toml.

    Returns:
        rows_in None (no row table is read), rows_out = figdata rows.
    """
    ov = overview_numbers(ctx.root)
    apply_style("base", ctx.cfg.figure)
    plt.rcParams.update(OVERVIEW_RC)
    n = save(_draw(ov), NAME, figdata(ov), HEADER, ctx.root, tight=False)
    return StepResult(rows_in=None, rows_out=n)
