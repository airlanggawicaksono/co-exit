"""Overview figure of CoExit and CoExit-LP at one scheduling event (Section 4.1, label fig:coexit-overview).

Spec: idea/exp2_queue_or_run/METHOD_FIG_CONTRACT.md sections 1, 2, 4 and 5 (no equations inside the figure; every
step shows its input and its output in function notation), with the names of STORY_LP_CONTRACT.md sections 10 and 12
(domain terms only: queue head, linear slowdown model, co-running decision, predicted system throughput, candidate
decisions, finish-time prediction, deadline misses, exit selection, preemption point, shallow and final exit).
Steps 1 to 7 match the step table of METHOD_FIG_CONTRACT.md section 1.

Run (matplotlib only, no data files):
    python -I idea/exp2_queue_or_run/paper/figs_src/fig_coexit_overview.py
Out:
    idea/exp2_queue_or_run/paper/figs/fig_coexit_overview.pdf (vector) and .png (200 dpi preview)

Numbers in the figure:
- Predicted system throughput at 1020 MHz (method.tex): BERT+YOLO 1.016, BERT+LLaMA 1.158, YOLO+LLaMA 1.193.
  Source: exp2/frozen/run2/slowdown.json params.beta at 1020 MHz (bert 1.0389, yolo 0.9031, llama 0.4988),
  throughput of a pair = sum over the pair of 1 / (1 + beta_m).
- Margin delta = 0.053 (held-out MAPE of the linear slowdown model, method.tex).
- Illustrative example (panel c): r = BERT arrives at T, deadline d_r = T + 0.1 s, run set A = {one LLaMA request}.
  P95 solo latency at 1020 MHz (setup.tex tab:setup-dnns): BERT shallow exit 22.7 ms, final exit 77.4 ms.
  Predicted slowdown of BERT next to LLaMA: 1 + 1.0389 = 2.04, so co-run final ends at 77.4 x 2.04 = 158 ms (r misses
  its deadline, so this decision is not in O_r) and co-run shallow at 22.7 x 2.04 = 46 ms. The next preemption point
  of LLaMA is assumed 12 ms after T, so pause + final ends at 12 + 77.4 = 89 ms and pause + shallow at 12 + 22.7 =
  35 ms. Under wait, r is blocked until LLaMA ends (about 0.85 s of solo work left, assumed), so r misses.
  Deadline misses: pause + final 0, co-run final 1, pause + shallow 0, co-run shallow 0, wait 1.
  Ties go to the deeper exit: pause + final, co-run final, pause + shallow, co-run shallow, wait.
  CoExit (no pause decisions) selects co-run shallow, CoExit-LP selects pause + final.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"

W, H = 5.15, 3.2                      # inches; width = \textwidth of sn-jnl (31 pc)
COL = {"bert": "#0072B2", "yolo": "#009E73", "llama": "#D55E00"}   # exp2/analyze/figures.py FAMILY_COLOR
INK, GREY, MID = "#1A1A1A", "#5F6670", "#9AA3AD"
PANEL_BG, PANEL_EDGE, INPUT_BG = "#F3F5F8", "#B4BDC8", "#FBF7EE"
FS_T, FS = 8.0, 7.0                   # pt; panel titles 8 pt, everything else 7 pt (the minimum at final size)
AP = "A′"                         # A prime as the Unicode prime (the TeX prime sits too high in STIX mathtext)
ARR = r"$\rightarrow$"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.55,
})


def tint(c, f):
    """Mix colour c with white; f = share of c."""
    r, g, b = to_rgb(c)
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def text(x, y, s, size=FS, **kw):
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    kw.setdefault("color", INK)
    return ax.text(x, y, s, fontsize=size, **kw)


def width_in(t):
    """Rendered width of a text artist, in inches."""
    return t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi


def box(x, y, w, h, fc="white", ec=INK, lw=0.6, ls="-", r=0.025, z=2, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       zorder=z, **kw)
    ax.add_patch(p)
    return p


def rect(x, y, w, h, fc, ec="none", lw=0.0, z=3, **kw):
    p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, **kw)
    ax.add_patch(p)
    return p


def arrow(p0, p1, lw=0.9, ms=7, color=INK, z=5, **kw):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, zorder=z,
                        shrinkA=0, shrinkB=0, **kw)
    ax.add_patch(a)


def step_no(x, y, n):
    """Black numbered circle with a white digit (steps 1 to 7, once each)."""
    ax.add_patch(Circle((x, y), 0.066, fc="black", ec="none", zorder=6))
    text(x, y - 0.004, str(n), ha="center", color="white", weight="bold", zorder=7)


def step_head(x, y, n, name, sigs, sig_dx=0.16, dy=0.122):
    """Step header: numbered circle and bold step name, then the input -> output lines below it."""
    step_no(x + 0.066, y, n)
    text(x + 0.16, y, name, weight="bold")
    for k, s in enumerate(sigs):
        text(x + sig_dx, y - dy * (k + 1), s)


def title2(x, y, first, second, dy=0.12):
    """Two-line panel title; the second line starts under the first word after the panel letter."""
    t = text(x, y, first, size=FS_T, weight="bold")
    lead = text(x, -1, first.split(" ")[0] + " ", size=FS_T, weight="bold")
    text(x + width_in(lead), y - dy, second, size=FS_T, weight="bold")
    lead.remove()
    return t


def check(x, y, color=INK):
    ax.plot([x - 0.035, x - 0.010, x + 0.040], [y, y - 0.030, y + 0.038],
            color=color, lw=1.1, solid_capstyle="round", solid_joinstyle="round", zorder=6)


def cross(x, y, color=INK):
    d = 0.028
    ax.plot([x - d, x + d], [y - d, y + d], color=color, lw=1.1, solid_capstyle="round", zorder=6)
    ax.plot([x - d, x + d], [y + d, y - d], color=color, lw=1.1, solid_capstyle="round", zorder=6)


def panel(x, y, w, h, fc=PANEL_BG):
    box(x, y, w, h, fc=fc, ec=PANEL_EDGE, lw=0.7, r=0.05, z=0)


# ------------------------------------------------------------------------------------------------ layout (inches)
BOT_Y0, BOT_H = 0.03, 1.56           # bottom row: (c) and (d)
TOP_Y0, TOP_H = 1.69, 1.48           # top row: inputs, (a) and (b)
IN_X0, IN_W = 0.04, 0.90             # inputs column
A_X0, A_W = 1.04, 1.80
B_X0, B_W = 2.96, 2.15
C_X0, C_W = 0.04, 3.46
D_X0, D_W = 3.62, 1.49
TOP = TOP_Y0 + TOP_H                 # 3.17
BTOP = BOT_Y0 + BOT_H                # 1.59

# ------------------------------------------------------------------------------------------------ inputs
panel(IN_X0, TOP_Y0, IN_W, TOP_H, fc=INPUT_BG)
text(IN_X0 + 0.06, TOP - 0.095, "Inputs", size=FS_T, weight="bold")
text(IN_X0 + 0.06, TOP - 0.215, "(profiled offline)", color=GREY)
ins = [["Cost profile:", "P95 solo latency", r"$\tau_t$"],
       ["Linear slowdown", "model, coefficients", r"$\beta_m$"],
       [r"Margin $\delta$ = 0.053"]]
bx, bw = IN_X0 + 0.04, IN_W - 0.08
y = TOP - 0.29
for lines in ins:
    h = 0.07 + 0.12 * len(lines)
    box(bx, y - h, bw, h, fc="white", ec=MID, lw=0.6)
    for k, ln in enumerate(lines):
        text(bx + 0.04, y - 0.095 - 0.12 * k, ln)
    y -= h + 0.05

# ------------------------------------------------------------------------------------------------ (a) step 1
panel(A_X0, TOP_Y0, A_W, TOP_H)
text(A_X0 + 0.06, TOP - 0.095, "(a) Queues and running requests", size=FS_T, weight="bold")
step_head(A_X0 + 0.05, TOP - 0.25, 1, "Queue head",
          [rf"queues, run set $A$ at time $T$  {ARR}", r"queue head $r$"])

rows = {"bert": TOP - 0.76, "yolo": TOP - 0.98, "llama": TOP - 1.20}
names = {"bert": ("BERT", r"$D_m$: 0.1 s"), "yolo": ("YOLO", r"$D_m$: 0.1 s"), "llama": ("LLaMA", r"$D_m$: 3.35 s")}
qx0, qx1, qh = A_X0 + 0.58, A_X0 + 0.94, 0.14
gx0, gx1 = A_X0 + 1.07, A_X0 + 1.74
for fam, yc in rows.items():
    nm, dl = names[fam]
    text(A_X0 + 0.06, yc + 0.045, nm, size=7.5, weight="bold", color=COL[fam])
    text(A_X0 + 0.06, yc - 0.065, dl)
    ax.plot([qx0, qx1, qx1, qx0], [yc + qh / 2, yc + qh / 2, yc - qh / 2, yc - qh / 2], color=INK, lw=0.7, zorder=3)
    ax.plot([qx1 - 0.16] * 2, [yc - qh / 2, yc + qh / 2], color=MID, lw=0.4, zorder=3)
    arrow((qx1 + 0.015, yc), (gx0 - 0.015, yc), lw=0.7, ms=6)
yb = rows["bert"]
rect(qx1 - 0.14, yb - 0.055, 0.12, 0.11, fc=COL["bert"], ec=INK, lw=1.0, z=4)
text(qx1 - 0.08, yb - 0.003, r"$r$", ha="center", color="white", zorder=5)
text(qx1, yb + 0.155, r"queue head $r$", ha="right")
yl = rows["llama"]
rect(qx1 - 0.14, yl - 0.055, 0.12, 0.11, fc=tint(COL["llama"], 0.35), ec=COL["llama"], lw=0.6, z=4)
# GPU box with one lane per DNN server
box(gx0, rows["llama"] - 0.10, gx1 - gx0, rows["bert"] - rows["llama"] + 0.20, fc="white", ec=INK, lw=0.8)
text((gx0 + gx1) / 2, rows["bert"] + 0.155, r"GPU, run set $A$", ha="center")
for fam in ("bert", "yolo"):
    yc = rows[fam]
    box(gx0 + 0.05, yc - 0.05, gx1 - gx0 - 0.10, 0.10, fc="none", ec=MID, lw=0.5, ls=(0, (2, 1.5)), r=0.015)
    text((gx0 + gx1) / 2, yc - 0.004, "idle", ha="center", color=GREY, style="italic")
n_tok, tw = 8, (gx1 - gx0 - 0.10) / 8
for k in range(n_tok):
    x = gx0 + 0.05 + k * tw
    rect(x, yl - 0.045, tw, 0.09, fc=COL["llama"] if k < 4 else tint(COL["llama"], 0.25), ec="white", lw=0.5, z=3)
    if k == 4:
        rect(x, yl - 0.045, tw * 0.55, 0.09, fc=COL["llama"], ec="none", z=3)
xb = gx0 + 0.05 + 5 * tw
ax.plot([xb, xb], [yl - 0.075, yl + 0.075], color=INK, lw=1.3, zorder=6)
ax.plot([xb, xb], [yl - 0.075, yl - 0.15], color=INK, lw=0.6, zorder=6)
text(A_X0 + A_W - 0.04, yl - 0.195, "next preemption point (token boundary)", ha="right")

# ------------------------------------------------------------------------------------------------ (b) steps 2, 3
panel(B_X0, TOP_Y0, B_W, TOP_H)
title2(B_X0 + 0.06, TOP - 0.095, "(b) Slowdown prediction and", "co-running decision")
step_head(B_X0 + 0.05, TOP - 0.36, 2, "Slowdown prediction",
          [rf"linear slowdown model: ${AP}$ ($A$ plus $r$)  {ARR}  $\hat{{s}}_t({AP})$"])
step_head(B_X0 + 0.05, TOP - 0.63, 3, "Co-running decision",
          [rf"$\hat{{s}}_t({AP})$, $\delta$  {ARR}  co-run allowed or not"])
text(B_X0 + 0.06, TOP - 0.89, rf"predicted system throughput $\hat{{c}}({AP})$ at 1020 MHz", color=GREY)
pairs = [("BERT+YOLO", 1.016, False), ("BERT+LLaMA", 1.158, True), ("YOLO+LLaMA", 1.193, True)]
xb0, k_in = B_X0 + 0.72, 0.65 / 0.25          # x of throughput 1.0, inches per unit of throughput
xd = xb0 + 0.053 * k_in
ys = [TOP - 1.01, TOP - 1.13, TOP - 1.25]
for (lab, v, ok), yc in zip(pairs, ys):
    text(xb0 - 0.05, yc, lab, ha="right")
    rect(xb0, yc - 0.042, (v - 1.0) * k_in, 0.084, fc="#8C96A3", z=3)
    xv = max(xb0 + (v - 1.0) * k_in, xd) + 0.04
    text(xv, yc, f"{v:.3f}")
    (check if ok else cross)(xv + 0.30, yc)
    text(xv + 0.38, yc, "allowed" if ok else "not allowed", color=GREY)
ax.plot([xb0, xb0], [ys[-1] - 0.062, ys[0] + 0.065], color=INK, lw=0.6, zorder=4)
ax.plot([xd, xd], [ys[-1] - 0.062, ys[0] + 0.065], color=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=4)
text(xb0, ys[-1] - 0.118, "1", ha="center")
text(xd + 0.02, ys[-1] - 0.118, r"$1+\delta$")

# ------------------------------------------------------------------------------------------------ (c) steps 4-6
panel(C_X0, BOT_Y0, C_W, BOT_H)
text(C_X0 + 0.06, BTOP - 0.095, "(c) Finish-time prediction", size=FS_T, weight="bold")
text(C_X0 + C_W - 0.06, BTOP - 0.095, r"illustrative: $r$ is BERT, $A$ holds LLaMA",
     ha="right", style="italic", color=GREY)
ox0, ow = C_X0 + 0.06, 0.84                  # decision labels
tx0, tx1, TMAX = C_X0 + 0.98, C_X0 + 2.33, 180.0   # time axis, ms after T
lx = C_X0 + 2.47                             # deadline-miss column
hy = BTOP - 0.255
step_head(C_X0 + 0.05, hy, 4, "Candidate decisions", [r"$r$, $A$, co-running decision", rf"{ARR} $\mathcal{{O}}_r$"],
          sig_dx=0.0)
step_head(C_X0 + 1.21, hy, 5, "Finish-time prediction",
          [rf"$o$, $\tau_t$, $\hat{{s}}$  {ARR}", r"predicted finish times $x_j(o)$"], sig_dx=0.0)
step_head(lx, hy, 6, "Deadline misses", [rf"$x_j(o)$, $d_j$ {ARR} predicted", r"deadline misses $L(o)$"],
          sig_dx=0.0)


def tx(ms):
    return tx0 + (tx1 - tx0) * ms / TMAX


T_TOK, S_B = 12.0, 2.04                      # assumed next preemption point (ms); predicted slowdown of BERT
SHALLOW, FINAL, DR = 22.7, 77.4, 100.0
decs = [  # label, CoExit-LP only, LLaMA segments, r segments, deadline misses, note in the r lane, in O_r
    ("pause + final", True, [(0, T_TOK, "solo"), (T_TOK, T_TOK + FINAL, "paused"), (T_TOK + FINAL, TMAX, "solo")],
     [(T_TOK, T_TOK + FINAL, "solo")], 0, None, True),
    ("co-run final", False, [(0, FINAL * S_B, "corun"), (FINAL * S_B, TMAX, "solo")],
     [(0, FINAL * S_B, "corun")], 1, r"$r$ misses $d_r$: not in $\mathcal{O}_r$", False),
    ("pause + shallow", True, [(0, T_TOK, "solo"), (T_TOK, T_TOK + SHALLOW, "paused"),
                               (T_TOK + SHALLOW, TMAX, "solo")], [(T_TOK, T_TOK + SHALLOW, "solo")], 0, None, True),
    ("co-run shallow", False, [(0, SHALLOW * S_B, "corun"), (SHALLOW * S_B, TMAX, "solo")],
     [(0, SHALLOW * S_B, "corun")], 0, None, True),
    ("wait", False, [(0, TMAX, "solo")], [], 1, r"$r$ blocked by LLaMA: misses $d_r$", True),
]
row_y = [BTOP - 0.655 - 0.13 * i for i in range(len(decs))]
LH, RH, LOFF, ROFF = 0.05, 0.068, 0.04, -0.03


def seg(x0ms, x1ms, yc, h, fam, kind):
    x0, w = tx(x0ms), tx(x1ms) - tx(x0ms)
    if kind == "solo":
        rect(x0, yc - h / 2, w, h, fc=COL[fam], z=3)
    elif kind == "corun":
        rect(x0, yc - h / 2, w, h, fc=tint(COL[fam], 0.38), z=3)
    else:
        rect(x0, yc - h / 2, w, h, fc="white", ec=COL[fam], lw=0.5, z=3, hatch="//////")


for (lab, lp, lsegs, rsegs, miss, note, in_o), yc in zip(decs, row_y):
    box(ox0, yc - 0.055, ow, 0.11, fc="white", ec=INK if lp else MID, lw=0.7 if lp else 0.5,
        ls=(0, (2.2, 1.4)) if lp else "-")
    text(ox0 + 0.05, yc - 0.003, lab, size=7.5, color=INK if in_o else GREY)
    for a, b, kind in lsegs:
        seg(a, b, yc + LOFF, LH, "llama", kind)
    for a, b, kind in rsegs:
        seg(a, b, yc + ROFF, RH, "bert", kind)
    if note:
        text(tx(3), yc + ROFF - 0.003, note, color=INK if rsegs else GREY, style="italic", zorder=6)
    c = INK if in_o else MID
    text(lx + 0.16, yc, str(miss), size=7.5, ha="center", color=c)
    (cross if miss else check)(lx + 0.33, yc, color=c)
# deadline of r and time axis
ya = row_y[-1] - 0.095
ax.plot([tx(DR)] * 2, [ya, row_y[0] + 0.075], color=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=5)
ax.plot([tx(0), tx(TMAX)], [ya, ya], color=INK, lw=0.6, zorder=4)
for ms, lab in ((0, "0"), (50, "50"), (DR, r"$d_r$"), (150, "150")):
    ax.plot([tx(ms)] * 2, [ya, ya - 0.03], color=INK, lw=0.6, zorder=4)
    text(tx(ms), ya - 0.075, lab, ha="center")
text(tx(TMAX) + 0.05, ya - 0.075, r"time after $T$ (ms)")
# legend
ly = BOT_Y0 + 0.075
items = [("solo", "llama", "LLaMA"), ("solo", "bert", r"$r$"), ("corun", None, "co-running"),
         ("paused", "llama", "paused"), ("lp", None, "CoExit-LP only")]
x = C_X0 + 0.10
for kind, fam, lab in items:
    if kind == "lp":
        box(x, ly - 0.045, 0.16, 0.09, fc="white", ec=INK, lw=0.7, ls=(0, (2.2, 1.4)), r=0.012)
    elif kind == "corun":
        rect(x, ly - 0.035, 0.08, 0.07, fc=tint(COL["llama"], 0.38), z=3)
        rect(x + 0.08, ly - 0.035, 0.08, 0.07, fc=tint(COL["bert"], 0.38), z=3)
    elif kind == "solo":
        rect(x, ly - 0.035, 0.16, 0.07, fc=COL[fam], z=3)
    else:
        rect(x, ly - 0.035, 0.16, 0.07, fc="white", ec=COL[fam], lw=0.5, z=3, hatch="//////")
    t = text(x + 0.20, ly - 0.003, lab)
    x += 0.20 + width_in(t) + 0.14

# ------------------------------------------------------------------------------------------------ (d) step 7
panel(D_X0, BOT_Y0, D_W, BOT_H)
title2(D_X0 + 0.06, BTOP - 0.095, "(d) Deadline-aware", "exit selection")
step_head(D_X0 + 0.05, BTOP - 0.355, 7, "Exit selection", [rf"all $L(o)$ {ARR} $o^\ast$, fewest misses"])
text(D_X0 + 0.07, BTOP - 0.595, "ties: deeper exit first", color=GREY)
ties = [("pause + final", "CoExit-LP"), ("co-run final", None), ("pause + shallow", None),
        ("co-run shallow", "CoExit"), ("wait", None)]
cy = BTOP - 0.69
for lab, who in ties:
    box(D_X0 + 0.07, cy - 0.039, 0.76, 0.078, fc="white", ec=MID, lw=0.5, r=0.015)
    text(D_X0 + 0.11, cy - 0.003, lab)
    if who:
        arrow((D_X0 + 0.96, cy), (D_X0 + 0.86, cy), lw=0.7, ms=5)
        text(D_X0 + 0.98, cy - 0.003, who, weight="bold")
    cy -= 0.09
text(D_X0 + 0.07, cy - 0.003, rf"$o^\ast$ {ARR} action", color=GREY)
acts = [r"start $r$ at the exit of $o^\ast$", "pause LLaMA, decide again", r"$r$ stays at its queue head"]
cy -= 0.108
for lab in acts:
    box(D_X0 + 0.07, cy - 0.044, D_W - 0.14, 0.088, fc="white", ec=INK, lw=0.6, r=0.015)
    text(D_X0 + 0.12, cy - 0.003, lab)
    cy -= 0.105

# ------------------------------------------------------------------------------------------------ flow arrows
arrow((A_X0 + A_W + 0.01, rows["bert"]), (B_X0 - 0.01, rows["bert"]), lw=1.0, ms=8)
arrow((B_X0 + 0.29, TOP_Y0 - 0.005), (B_X0 + 0.29, BTOP + 0.005), lw=1.0, ms=8)
arrow((C_X0 + C_W + 0.01, BOT_Y0 + 0.85), (D_X0 - 0.01, BOT_Y0 + 0.85), lw=1.0, ms=8)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_coexit_overview.pdf")
fig.savefig(OUT / "fig_coexit_overview.png", dpi=200)
print("wrote", OUT / "fig_coexit_overview.pdf", OUT / "fig_coexit_overview.png")
