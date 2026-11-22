"""Numbers of the main-run tables: tab:results-main, rows H2 to H4 of tab:results-hyp and tab:results-ablation.

Step numbers_main_table (PLAN_v1 sec. 4a). Input: outputs/derived/main/{summary,reps}.csv, only the rows of family
"all" at deadline scale 1.0 (a1_stats.py:150-154). A cell is (mix, arrival, rho) as the CSV files store it; its key id
is "<mix>_<rho>", plus "_gamma" for Gamma arrivals (a_0.6, b_0.9_gamma).

| Key group | Statistic | Legacy source |
|---|---|---|
| tab_main.{viol,depth} | summary.csv mean, (ci_hi - ci_lo) / 2 | tabs6.py pm() (provenance :515-527), tabs6b.py |
| tab_main.{p99,shallow} | summary.csv p99_R_s_mean, share_floor_mean | tabs6.py (:531-533), rd7.py [A] (:844-847) |
| h2_*, mixa_*, abstract | CoExit - EdgeServing, Holm over 7 cells | a1_stats.py :191-209, :330-342, :376; res6 [B2] |
| h4_* | CoExit - Deadline-Greedy | a1_stats.py :345-374; res6.py [D2] |
| abl_*, tab_ablation.* | Unrestricted - CoExit, Greedy - Unrestricted | res6.py [C], [C2], [D3], [D4] (provenance :366-385) |

Every paired difference goes through analysis.significance.paired_a1 (numpy mean, std ddof 1, a1 t table, a1 p). A "gain" is
the other method minus CoExit, so it is minus the paired mean of CoExit minus the other method. Violation differences
are in percentage points (scale 100), depth differences in depth units. A zero half-width (zero spread of the values)
gets the dagger mark of the paper. Every printed string is formatted from the raw value, never from a rounded one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from coexit.analysis.build_steps import BuildContext
from coexit.analysis.significance import holm, paired_a1
from coexit.core.records import PaperNumber
from coexit.shared.files import read_csv

CellText = tuple[str, str, str]
"""(mix, arrival, rho), the strings of the CSV files."""
Reps = dict[tuple[str, CellText], dict[int, dict[str, str]]]
"""reps.csv rows by (method, cell), then by seed."""

STEP = "numbers_main_table"
TABLE_METHODS = ("all_final", "all_early", "edgeserving", "greedy", "coexit")
"""Columns of tab:results-main, in table order (tabs6.py METH)."""
PERCENT_POINTS = 100.0
"""Scale of a violation difference: percentage points (a1_stats.py MEAS viol)."""
DEPTH_SCALE = 1.0
"""Scale of a depth difference (a1_stats.py MEAS depth)."""
VIOL_COL, DEPTH_COL = "slo_violation_ratio", "mean_norm_depth"
DAGGER_MAIN = "^\\dagger"
"""Mark of a zero half-width in tab:results-main (provenance :264)."""
DAGGER_ABLATION = "$^\\dagger$"
"""Mark of a zero-width CI counted in tab:results-ablation."""
ABLATION = (
    ("unrestricted", "unrestricted_minus_coexit", "coexit_nogate", "coexit"),
    ("greedy", "greedy_minus_unrestricted", "greedy", "coexit_nogate"),
)
"""(count key name, table row, method a, method b) of a - b; res6.py blocks C/C2 and D3/D4 (D sign flipped)."""

_SRC_TAB = "summary.csv; provenance :515-533 tabs6.py, :601-608 tabs6b.py, :844-847 rd7.py [A]"
_SRC_H2 = "reps.csv; a1_stats.py:191-209 paired, :330-342 hyp_table, :376 H2, :128-135 holm; res6.py [B2]"
_SRC_H4 = "reps.csv; a1_stats.py:191-209 paired, :345-374 hyp_table H4; res6.py [D2]"
_SRC_ABL = "reps.csv; provenance :366-385 res6.py paired [C], [C2], [D3], [D4]"


def _cell(row: dict[str, str]) -> CellText:
    return row["mix"], row["arrival"], row["rho"]


def _cell_id(cell: CellText) -> str:
    """Return the key id of a cell: "a_0.6", "b_0.9_gamma"."""
    mix, arrival, rho = cell
    return f"{mix.lower()}_{rho}" + ("_gamma" if arrival == "gamma" else "")


def _num(key: str, value: float, fmt: str, source: str) -> PaperNumber:
    return PaperNumber(key=key, value=value, fmt=fmt, printed=fmt % value, source=f"{STEP}: {source}")


def _load(ctx: BuildContext) -> tuple[dict[tuple[str, CellText], dict[str, str]], Reps, list[CellText]]:
    """Return summary rows by (method, cell), reps rows by (method, cell) and seed, and the cells in file order."""
    folder = ctx.root / ctx.step.inputs[0]

    def rows(name: str) -> list[dict[str, str]]:
        found = read_csv(folder / name)
        return [r for r in found if r["family"] == "all" and float(r["deadline_scale"]) == 1.0]

    summary = {(r["method"], _cell(r)): r for r in rows("summary.csv")}
    reps: Reps = {}
    for r in rows("reps.csv"):
        reps.setdefault((r["method"], _cell(r)), {})[int(r["seed"])] = r
    cells = list(dict.fromkeys(c for m, c in summary if m == "coexit"))
    return summary, reps, cells


def _paired(reps: Reps, a: str, b: str, cell: CellText, col: str, scale: float) -> dict[str, Any]:
    """Return paired_a1 of scale * (a - b) over the seeds both methods share in the cell."""
    sa = {s: float(r[col]) for s, r in reps[(a, cell)].items()}
    sb = {s: float(r[col]) for s, r in reps[(b, cell)].items()}
    return paired_a1(sa, sb, scale)


def _by_id(cells: Sequence[CellText], ident: str) -> CellText:
    return next(c for c in cells if _cell_id(c) == ident)


def _tab_main(
    summary: dict[tuple[str, CellText], dict[str, str]], cells: Sequence[CellText]
) -> list[PaperNumber]:
    """Return panels (a) to (d) of tab:results-main: 5 methods x 7 cells."""
    out = []
    for cell in cells:
        for m in TABLE_METHODS:
            r, key = summary[(m, cell)], f"{_cell_id(cell)}.{m}"
            for panel in ("viol", "depth"):
                pre = f"results_main.tab_main.{panel}.{key}"
                hw = (float(r[f"{panel}_ci_hi"]) - float(r[f"{panel}_ci_lo"])) / 2
                hw_fmt = "%.3f" + (DAGGER_MAIN if hw == 0.0 else "")
                out.append(_num(f"{pre}.mean", float(r[f"{panel}_mean"]), "%.3f", _SRC_TAB))
                out.append(_num(f"{pre}.hw", hw, hw_fmt, _SRC_TAB))
            for panel, col in (("p99", "p99_R_s_mean"), ("shallow", "share_floor_mean")):
                out.append(_num(f"results_main.tab_main.{panel}.{key}", float(r[col]), "%.3f", _SRC_TAB))
    return out


def _gain_ci(prefix: str, r: dict[str, Any], src: str) -> list[PaperNumber]:
    """Return the gain (minus the paired mean) and its 95 % CI ends (minus hi95, minus lo95) in points, %.1f."""
    return [
        _num(f"{prefix}_pp", -r["mean"], "%.1f", src),
        _num(f"{prefix}_ci_lo_pp", -r["hi95"], "%.1f", src),
        _num(f"{prefix}_ci_hi_pp", -r["lo95"], "%.1f", src),
    ]


def _h2(reps: Reps, cells: Sequence[CellText]) -> list[PaperNumber]:
    """Return row H2 (and H3) of tab:results-hyp and the upper end of the abstract range."""
    viol = {c: _paired(reps, "coexit", "edgeserving", c, VIOL_COL, PERCENT_POINTS) for c in cells}
    depth = {c: _paired(reps, "coexit", "edgeserving", c, DEPTH_COL, DEPTH_SCALE) for c in cells}
    p_holm = dict(zip(cells, holm([viol[c]["p"] for c in cells]), strict=True))
    mix_a, mix_b = [c for c in cells if c[0] == "A"], [c for c in cells if c[0] == "B"]
    gain_a, gain_b = [-viol[c]["mean"] for c in mix_a], [-viol[c]["mean"] for c in mix_b]
    depth_b = [depth[c]["mean"] for c in mix_b]
    a06, k = _by_id(cells, "a_0.6"), "results_main."
    return [
        _num("abstract.viol_gain_max_pp", max(abs(viol[c]["mean"]) for c in mix_b), "%.0f", _SRC_H2),
        _num(k + "h2_viol_gain_b_min_pp", min(gain_b), "%.1f", _SRC_H2),
        _num(k + "h2_viol_gain_b_max_pp", max(gain_b), "%.1f", _SRC_H2),
        _num(k + "h2_depth_gain_b_min", min(depth_b), "%.3f", _SRC_H2),
        _num(k + "h2_depth_gain_b_max", max(depth_b), "%.3f", _SRC_H2),
        *_gain_ci(k + "h2_viol_gain_a06", viol[a06], _SRC_H2),
        _num(k + "h2_p_a06", viol[a06]["p"], "%.3f", _SRC_H2),
        _num(k + "h2_p_holm_a06", p_holm[a06], "%.3f", _SRC_H2),
        _num(k + "mixa_viol_gain_min_pp", min(gain_a), "%.1f", _SRC_H2),
        _num(k + "mixa_viol_gain_max_pp", max(gain_a), "%.1f", _SRC_H2),
    ]


def _h4(reps: Reps, cells: Sequence[CellText]) -> list[PaperNumber]:
    """Return row H4 of tab:results-hyp: CoExit against Deadline-Greedy over the 7 cells."""
    viol = [_paired(reps, "coexit", "greedy", c, VIOL_COL, PERCENT_POINTS) for c in cells]
    depth = [_paired(reps, "coexit", "greedy", c, DEPTH_COL, DEPTH_SCALE) for c in cells]
    by_id = {_cell_id(c): r for c, r in zip(cells, viol, strict=True)}
    gain = [-r["mean"] for r in viol]
    k = "results_main.h4_"
    return [
        _num(k + "n_cells_lower", sum(r["mean"] < 0 for r in viol), "%d", _SRC_H4),
        _num(k + "viol_gain_min_pp", min(gain), "%.1f", _SRC_H4),
        _num(k + "viol_gain_max_pp", max(gain), "%.1f", _SRC_H4),
        _num(k + "n_cells_ci_excl0", sum(r["excl0"] for r in viol), "%d", _SRC_H4),
        *_gain_ci(k + "viol_gain_a09", by_id["a_0.9"], _SRC_H4),
        *_gain_ci(k + "viol_gain_gamma", by_id["b_0.9_gamma"], _SRC_H4),
        _num(k + "p_min", min(r["p"] for r in viol), "%.3f", _SRC_H4),
        _num(k + "depth_gain_min", min(r["mean"] for r in depth), "%.3f", _SRC_H4),
        _num(k + "depth_gain_max", max(r["mean"] for r in depth), "%.3f", _SRC_H4),
        _num(k + "depth_n_cells_ci_excl0", sum(r["excl0"] for r in depth), "%d", _SRC_H4),
    ]


def _ablation(reps: Reps, cells: Sequence[CellText]) -> list[PaperNumber]:
    """Return tab:results-ablation: per row, mix and metric the lowest, highest and CI-excludes-0 count."""
    by_mix = {mix: [c for c in cells if c[0] == mix] for mix in ("A", "B")}
    metrics = (("depth", DEPTH_COL, DEPTH_SCALE, "%+.3f"), ("viol", VIOL_COL, PERCENT_POINTS, "%+.1f"))
    out, zero_hw = [], {}
    for name, row, a, b in ABLATION:
        for mix, group in by_mix.items():
            for metric, col, scale, fmt in metrics:
                rs = [_paired(reps, a, b, c, col, scale) for c in group]
                tag, means = f"{mix.lower()}_{metric}", [r["mean"] for r in rs]
                zero_hw[(name, mix, metric)] = any(r["sd"] == 0.0 for r in rs)
                n_excl = sum(r["excl0"] for r in rs)
                out += [
                    _num(f"results_rest.tab_ablation.{row}.{tag}_min", min(means), fmt, _SRC_ABL),
                    _num(f"results_rest.tab_ablation.{row}.{tag}_max", max(means), fmt, _SRC_ABL),
                    _num(f"results_rest.abl_{name}_{tag}_n_excl", n_excl, "%d", _SRC_ABL),
                ]
    dagger = DAGGER_ABLATION if zero_hw[("unrestricted", "B", "viol")] else ""
    return [
        *out,
        _num("results_rest.abl_n_cells_a", len(by_mix["A"]), "%d", _SRC_ABL),
        _num("results_rest.abl_n_cells_b", len(by_mix["B"]), "%d", _SRC_ABL),
        _num("results_rest.abl_n_cells_b_dagger", len(by_mix["B"]), "%d" + dagger, _SRC_ABL),
    ]


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Return every main_table number of the paper (step numbers_main_table).

    Args:
        ctx: Build context; ``ctx.step.inputs[0]`` is the folder of the main-set summary.csv and reps.csv.

    Returns:
        One PaperNumber per golden data key of module main_table.
    """
    summary, reps, cells = _load(ctx)
    return [*_tab_main(summary, cells), *_h2(reps, cells), *_h4(reps, cells), *_ablation(reps, cells)]
