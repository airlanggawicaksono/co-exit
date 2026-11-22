"""Numbers of the limited-preemption runs: tab:results-lp, its prose, the abstract and introduction ranges, LP costs.

Step numbers_lp. Inputs: outputs/derived/main/reps.csv and lp.csv (step board_main), and the floor and target exits
of configs/defaults.toml [families] (the shallow depth ratio of theta*).

```
reps.csv (deadline scale 1.0) --(method, cell, family) -> {seed: row}--> paired t, mean over repeats, theta*
lp.csv (mix B runs) ------------------------------------------------> per-run extremes, pooled ratios
```

| Group | Statistic | Legacy source |
|---|---|---|
| ranges | per cell the mean paired difference (or the mean over repeats); the cells with the smallest and largest abs | a1_stats.py:385-399 (Q3), :273-289 (Q1) |
| bounds | per cell max(abs lo95, abs hi95) of the paired 95 % t interval; maximum over the cells | a1_stats.py:438-465 (Q4) |
| table | mean paired difference; dagger = Holm-adjusted p over the printed differences <= ALPHA, ns = CI holds 0 | a1_stats.py:389-407 |
| theta* | break-even quality of CoExit against EdgeServing-LP, pooled over the families | lp_paired.py:66-102 |
| costs | lp.csv of the mix B runs: per-run extremes and pooled ratios | run3.py:141-172 (_lp) |

``value`` is the raw value in the orientation of the source (CoExit minus EdgeServing-LP stays negative). ``fmt`` is
"[op:]spec": op abs, neg or pct (x 100) is applied before ``format(v, spec)``. A table difference cell appends its
mark to the formatted number. Every value is rounded once, from the raw value.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import tomllib

from coexit.analysis.build_steps import DERIVED, BuildContext
from coexit.analysis.significance import ALPHA, holm, paired_a1, summ_a1
from coexit.core.config import COEXIT, COEXIT_LP, EDGESERVING, EDGESERVING_LP, FamilyConfig, validate
from coexit.core.records import PaperNumber
from coexit.core.request_types import FAMILIES, ContractError, backbone_depth
from coexit.shared.files import read_csv

MAIN = f"{DERIVED}/main"
DEFAULTS = "configs/defaults.toml"
MEASURES = {  # a1_stats.py:46-48 MEAS: family, reps.csv column, scale (percentage points for violations)
    "viol": ("all", "slo_violation_ratio", 100.0),
    "depth": ("all", "mean_norm_depth", 1.0),
    "llama": ("llama", "slo_violation_ratio", 100.0),
}
DAGGER, NS = "^\\dagger", "^{\\mathrm{ns}}"
_OPS: dict[str, Callable[[float], float]] = {
    "": lambda v: v,
    "abs": abs,
    "neg": lambda v: -v,
    "pct": lambda v: 100 * v,
}
_Q1 = "a1_stats.py:273-289 (Q1, mean over repeats, summ :180-188)"
_Q3 = "a1_stats.py:385-399 (Q3, paired by seed :191-209)"
_Q4 = "a1_stats.py:438-465 (Q4, max abs 95 % bound)"
_HOLM = "a1_stats.py:389-407 (TAB6, Holm over the printed differences)"
_THETA = "lp_paired.py:66-102 (q_parts, q_paired)"
_COSTS = "run3.py:141-172 (_lp)"

CellKey = tuple[str, str, float]
"""(mix, arrival, rho) of one workload cell."""
Comparison = tuple[str, str, str]
"""(method a, method b, measure): the paired difference a - b of one MEASURES entry."""

# Ranges "x to y" over the mix B cells: (key template, comparison, fmt, ends). a1_stats.py:385-399 (Q3).
PAIRED_RANGES: tuple[tuple[str, Comparison, str, tuple[str, ...]], ...] = (
    ("abstract.lp_depth_gain_{}", (COEXIT, EDGESERVING_LP, "depth"), "abs:.2f", ("min", "max")),
    ("abstract.llama_viol_gain_{}_pp", (COEXIT, EDGESERVING_LP, "llama"), "abs:.0f", ("min", "max")),
    ("introduction.es_lp_viol_gain_{}_pp", (EDGESERVING_LP, EDGESERVING, "viol"), "abs:.0f", ("min", "max")),
    ("results_lp.es_lp_vs_es_viol_b_{}_pp", (EDGESERVING_LP, EDGESERVING, "viol"), "abs:.1f", ("min", "max")),
    ("results_lp.coexit_vs_es_lp_viol_b_{}_pp", (COEXIT, EDGESERVING_LP, "viol"), "abs:.1f", ("min", "max")),
    ("results_lp.es_lp_vs_coexit_depth_b_{}", (COEXIT, EDGESERVING_LP, "depth"), "abs:.3f", ("min", "max")),
    (
        "results_lp.es_lp_vs_es_llama_viol_b_{}_pp",
        (EDGESERVING_LP, EDGESERVING, "llama"),
        ".1f",
        ("min", "max"),
    ),
    (
        "results_lp.coexit_vs_es_lp_llama_viol_b_{}_pp",
        (COEXIT, EDGESERVING_LP, "llama"),
        "abs:.1f",
        ("min", "max"),
    ),
    ("results_lp.coexit_lp_vs_coexit_depth_b_{}", (COEXIT_LP, COEXIT, "depth"), ".3f", ("min", "max")),
    (
        "results_lp.coexit_lp_vs_es_lp_depth_b_{}_gap",
        (COEXIT_LP, EDGESERVING_LP, "depth"),
        "abs:.3f",
        ("max",),
    ),
)
# Ranges of the mean over repeats in the mix B cells: (key template, (method, family, column), fmt). Q1.
MEAN_RANGES: tuple[tuple[str, tuple[str, str, str], str], ...] = (
    ("results_lp.es_lp_shallow_share_b_{}_pct", (EDGESERVING_LP, "all", "share_floor"), "pct:.0f"),
    ("results_lp.es_lp_llama_viol_b_{}_pct", (EDGESERVING_LP, "llama", "slo_violation_ratio"), "pct:.1f"),
    ("results_lp.coexit_lp_llama_viol_b_{}_pct", (COEXIT_LP, "llama", "slo_violation_ratio"), "pct:.1f"),
    ("results_lp.coexit_llama_viol_b_{}_pct", (COEXIT, "llama", "slo_violation_ratio"), "pct:.1f"),
)
# Equivalence bounds: (key, comparison, mix, fmt). a1_stats.py:438-465 (Q4).
BOUNDS: tuple[tuple[str, Comparison, str, str], ...] = (
    ("results_main.mixa_viol_equiv_bound_pp", (COEXIT, EDGESERVING, "viol"), "A", ".1f"),
    ("results_main.mixa_depth_equiv_bound", (COEXIT, EDGESERVING, "depth"), "A", ".3f"),
    ("results_lp.mixa_es_lp_viol_equiv_bound_pp", (EDGESERVING_LP, EDGESERVING, "viol"), "A", ".1f"),
    ("results_lp.mixa_es_lp_depth_equiv_bound", (EDGESERVING_LP, EDGESERVING, "depth"), "A", ".3f"),
    ("results_lp.coexit_lp_equiv_bound_pp", (COEXIT_LP, EDGESERVING_LP, "viol"), "B", ".1f"),
)
# The difference columns of tab:results-lp (a1_stats.py:389-391 TAB6): (column key, comparison, fmt).
TABLE: tuple[tuple[str, Comparison, str], ...] = (
    ("es_lp_minus_es.viol", (EDGESERVING_LP, EDGESERVING, "viol"), "+.1f"),
    ("es_lp_minus_es.depth", (EDGESERVING_LP, EDGESERVING, "depth"), "+.3f"),
    ("coexit_minus_es_lp.viol", (COEXIT, EDGESERVING_LP, "viol"), "+.1f"),
    ("coexit_minus_es_lp.llama_viol", (COEXIT, EDGESERVING_LP, "llama"), "+.1f"),
    ("coexit_minus_es_lp.depth", (COEXIT, EDGESERVING_LP, "depth"), "+.3f"),
)
GAMMA_CELL_COMPARISON: Comparison = (COEXIT_LP, EDGESERVING_LP, "viol")
"""CoExit-LP minus EdgeServing-LP in the Gamma cell, printed as fewer misses (sign flipped)."""


def _num(key: str, value: float, fmt: str, source: str, mark: str = "") -> PaperNumber:
    """Return the PaperNumber of one raw value; fmt is "[op:]spec" (module docstring)."""
    op, _, spec = fmt.rpartition(":")
    printed = format(_OPS[op](value), spec) + mark
    return PaperNumber(key=key, value=value, fmt=fmt, printed=printed, source=f"numbers_lp; {source}")


@dataclasses.dataclass(frozen=True)
class RepsTable:
    """reps.csv rows at deadline scale 1.0, grouped as a1_stats.py:78-81 IDX: (method, cell, family) -> {seed: row}.

    The rows of a group keep the reps.csv order (the pandas group order of a1); the seeds are ints.
    """

    groups: Mapping[tuple[str, CellKey, str], Mapping[int, Mapping[str, str]]]
    cells: tuple[CellKey, ...]
    """Cells in the order of their first row."""

    @classmethod
    def load(cls, path: Path) -> RepsTable:
        """Read reps.csv and keep the rows at deadline scale 1.0 (a1_stats.py:62-63).

        Raises:
            ContractError: Two rows of one (method, cell, family) share a seed (a1_stats.py:80).
        """
        groups: dict[tuple[str, CellKey, str], dict[int, Mapping[str, str]]] = {}
        cells: list[CellKey] = []
        for row in read_csv(path):
            if float(row["deadline_scale"]) != 1.0:
                continue
            cell = (row["mix"], row["arrival"], float(row["rho"]))
            if cell not in cells:
                cells.append(cell)
            group = groups.setdefault((row["method"], cell, row["family"]), {})
            seed = int(row["seed"])
            if seed in group:
                raise ContractError(
                    f"{path}: two rows for {row['method']} {cell} {row['family']} seed {seed}"
                )
            group[seed] = row
        return cls(groups, tuple(cells))

    def mix(self, name: str) -> list[CellKey]:
        """Return the cells of one mix in reps.csv order."""
        return [c for c in self.cells if c[0] == name]

    def column(self, method: str, cell: CellKey, family: str, col: str) -> dict[int, float]:
        """Return {seed: value} of one column (a1_stats.py:87-89 get)."""
        return {seed: float(row[col]) for seed, row in self.groups[(method, cell, family)].items()}

    def paired(self, comparison: Comparison, cell: CellKey) -> dict[str, Any]:
        """Return the paired t statistics of scale * (a - b) over the shared seeds (analysis.significance.paired_a1)."""
        a, b, measure = comparison
        family, col, scale = MEASURES[measure]
        return paired_a1(self.column(a, cell, family, col), self.column(b, cell, family, col), scale)

    def mean(self, method: str, cell: CellKey, family: str, col: str) -> float:
        """Return the mean over the repeats of one column (analysis.significance.summ_a1)."""
        return summ_a1(list(self.column(method, cell, family, col).values()))["mean"]


def _label(cell: CellKey) -> str:
    """Return the table row key of a cell: b_0.6, b_0.9_gamma (a Poisson cell has no arrival suffix)."""
    mix, arrival, rho = cell
    return f"{mix.lower()}_{rho!r}" + ("" if arrival == "poisson" else f"_{arrival}")


def _ends(
    template: str, values: Sequence[float], fmt: str, source: str, ends: Sequence[str]
) -> list[PaperNumber]:
    """Return the "min" and "max" numbers of a range: the values with the smallest and the largest abs."""
    pick = {"min": min(values, key=abs), "max": max(values, key=abs)}
    return [_num(template.format(end), pick[end], fmt, source) for end in ends]


def ranges(reps: RepsTable) -> list[PaperNumber]:
    """Return the ranges over the mix B cells of the paired differences and of the means over repeats."""
    cells = reps.mix("B")
    out: list[PaperNumber] = []
    for template, comparison, fmt, ends in PAIRED_RANGES:
        values = [reps.paired(comparison, c)["mean"] for c in cells]
        out += _ends(template, values, fmt, _Q3, ends)
    for template, (method, family, col), fmt in MEAN_RANGES:
        values = [reps.mean(method, c, family, col) for c in cells]
        out += _ends(template, values, fmt, _Q1, ("min", "max"))
    return out


def bounds(reps: RepsTable) -> list[PaperNumber]:
    """Return the equivalence bounds: the maximum over the cells of a mix of max(abs lo95, abs hi95)."""
    out = []
    for key, comparison, mix, fmt in BOUNDS:
        stats = [reps.paired(comparison, c) for c in reps.mix(mix)]
        out.append(_num(key, max(max(abs(r["lo95"]), abs(r["hi95"])) for r in stats), fmt, _Q4))
    return out


def gamma_cell_numbers(reps: RepsTable) -> list[PaperNumber]:
    """Return the mean and the 95 % interval of GAMMA_CELL_COMPARISON in the one Gamma cell of mix B, as fewer misses.

    Raises:
        ContractError: Mix B does not have exactly one Gamma cell.
    """
    cells = [c for c in reps.mix("B") if c[1] == "gamma"]
    if len(cells) != 1:
        raise ContractError(f"{MAIN}/reps.csv: expected one Gamma cell in mix B, found {cells}")
    r = reps.paired(GAMMA_CELL_COMPARISON, cells[0])
    key = "results_lp.coexit_lp_vs_es_lp_viol_gamma"
    return [
        _num(f"{key}_pp", r["mean"], "neg:.1f", _Q3),
        _num(f"{key}_ci_lo_pp", r["hi95"], "neg:.1f", _Q3),
        _num(f"{key}_ci_hi_pp", r["lo95"], "neg:.1f", _Q3),
    ]


def lp_table_numbers(reps: RepsTable, ratios: Mapping[str, float]) -> list[PaperNumber]:
    """Return the cells of tab:results-lp (mix B rows) and the size of its Holm family.

    Args:
        reps: The grouped reps.csv rows.
        ratios: Shallow depth ratio per family (shallow_ratios).
    """
    family = [(c, col, comparison, fmt) for c in reps.mix("B") for col, comparison, fmt in TABLE]
    stats = [reps.paired(comparison, c) for c, _, comparison, _ in family]
    adjusted = holm([r["p"] for r in stats])
    out = [_num("results_lp.tab_lp_n_holm_differences", len(family), "d", _HOLM)]
    for (c, col, _, fmt), r, p_holm in zip(family, stats, adjusted, strict=True):
        mark = DAGGER if p_holm <= ALPHA else ("" if r["excl0"] else NS)
        out.append(_num(f"results_lp.tab_lp.{_label(c)}.{col}", r["mean"], fmt, f"{_Q3}; {_HOLM}", mark))
    for c in reps.mix("B"):
        value = theta_star(reps, ratios, (COEXIT, EDGESERVING_LP), c)
        out.append(_num(f"results_lp.tab_lp.{_label(c)}.theta_star", value, ".2f", _THETA))
    return out


def shallow_ratios(root: Path) -> dict[str, float]:
    """Return backbone_depth(floor exit) / backbone_depth(target exit) per family from configs/defaults.toml (lp_paired.py:68 RATIO).

    Raises:
        ContractError: A family table does not validate as FamilyConfig.
    """
    with (root / DEFAULTS).open("rb") as fh:
        families = tomllib.load(fh)["families"]
    out = {}
    for name in FAMILIES:  # bert, llama, yolo: the order of the legacy RATIO dict, which fixes the float sums
        fam = validate(FamilyConfig, families[name], f"{DEFAULTS} families.{name}")
        out[name] = backbone_depth(name, fam.shallow_exit) / backbone_depth(name, fam.final_exit)
    return out


def _q_parts(
    reps: RepsTable, ratios: Mapping[str, float], method: str, cell: CellKey, seed: int
) -> tuple[float, float]:
    """Return (n_t / n, n_f / n) of one run, pooled over the family rows (lp_paired.py:71-81)."""
    nt = nf = n = 0.0
    for family, r in ratios.items():
        row = reps.groups.get((method, cell, family), {}).get(seed)
        if row is None:
            continue
        k = float(row["n"])
        s = 1 - float(row["slo_violation_ratio"])
        t = (float(row["mean_norm_depth"]) - r * s) / (1 - r)
        nt, nf, n = nt + k * t, nf + k * (s - t), n + k
    return nt / n, nf / n


def theta_star(reps: RepsTable, ratios: Mapping[str, float], pair: tuple[str, str], cell: CellKey) -> float:
    """Return theta* = -d0 / (d1 - d0), where the mean Q of the two methods is equal (lp_paired.py:84-102).

    d0 and d1 are the statistics.mean over the shared seeds of 100 (Q_a - Q_b) at theta 0 and 1. NaN when d1 == d0.
    """
    a, b = pair
    seeds = sorted(set(reps.groups[(a, cell, "all")]) & set(reps.groups[(b, cell, "all")]))
    d0, d1 = [], []
    for seed in seeds:
        ta, fa = _q_parts(reps, ratios, a, cell, seed)
        tb, fb = _q_parts(reps, ratios, b, cell, seed)
        d0.append(100 * (ta - tb))
        d1.append(100 * ((ta + fa) - (tb + fb)))
    m0, m1 = statistics.mean(d0), statistics.mean(d1)
    return -m0 / (m1 - m0) if m1 != m0 else math.nan


def preemption_cost_numbers(rows: Sequence[Mapping[str, str]]) -> list[PaperNumber]:
    """Return the LP costs of the mix B preemption runs of lp.csv: per-run extremes and pooled ratios.

    Empty cells (runs without a pause) are skipped, as lp_paired.py:121 did.
    """
    runs = [r for r in rows if r["mix"] == "B"]

    def col(name: str) -> list[float]:
        return [float(r[name]) for r in runs if r[name] != ""]

    def total(name: str) -> int:
        return sum(int(r[name]) for r in runs)

    wait, paused = col("boundary_wait_ms_p50"), col("paused_ms_p50")
    share = 100 * total("n_paused_requests") / total("n_llama")
    per_paused = total("n_pauses") / total("n_paused_requests")
    return [
        _num("results_rest.lp_boundary_wait_p50_min_ms", min(wait), ".1f", _COSTS),
        _num("results_rest.lp_boundary_wait_p50_max_ms", max(wait), ".1f", _COSTS),
        _num("results_rest.lp_boundary_wait_max_ms", max(col("boundary_wait_ms_max")), ".1f", _COSTS),
        _num("results_rest.lp_paused_share_pct", share, ".0f", f"{_COSTS}, pooled"),
        _num("results_rest.lp_pauses_per_paused", per_paused, ".1f", f"{_COSTS}, pooled"),
        _num("results_rest.lp_paused_ms_p50_min", min(paused), ".0f", _COSTS),
        _num("results_rest.lp_paused_ms_p50_max", max(paused), ".0f", _COSTS),
    ]


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Return every number of the lp module.

    Args:
        ctx: Build context; reads outputs/derived/main/{reps,lp}.csv and configs/defaults.toml.
    """
    reps = RepsTable.load(ctx.root / MAIN / "reps.csv")
    out = [
        *ranges(reps),
        *bounds(reps),
        *gamma_cell_numbers(reps),
        *lp_table_numbers(reps, shallow_ratios(ctx.root)),
    ]
    return out + preemption_cost_numbers(read_csv(ctx.root / MAIN / "lp.csv"))
