"""Numbers of the LLaMA deadline runs: results.tex sec:results-deadline and the LP case of fig:lp-case.

```
outputs/derived/dl201/reps.csv --H5, H7 paired by seed--+--Holm over H5, H6, H7--> effect, CI, p keys
outputs/derived/dl670/reps.csv --H6 paired by seed------+
dl201 + dl670 reps.csv --mean LLaMA violation over the repeats, x100--> dl*_llama_viol_*_pct
dl201/runs.csv kept runs --raw_runs.rows (data/raw, set dl201)--> CoExit-LP misses and pauses, the LP case request
```

| Keys | Legacy source | Rule |
|---|---|---|
| h5_*, h6_*, h7_* | idea r1/dl_stats.py:79-102 | statistics.mean and stdev over the shared seeds, T975, one-sided p, Holm |
| dl*_llama_viol_*_pct | dl_stats.py:63-77 | statistics.mean of the LLaMA slo_violation_ratio over the repeats, x100 |
| dl201_coexit_lp_* | lost script dl_pause_misses, rebuilt (PLAN_v1 sec. 4e) | measured LLaMA rows of the kept CoExit-LP runs |
| lp_case_* | dfb57f0 exp2/analyze/fig_lp_case.py:39-87 | one LLaMA request in one repeat of CoExit and CoExit-LP |

dl_stats pairs a - b. The paper prints the effect in the predicted direction, sign x (a - b), so H5 and H7 read as
"points fewer". A request misses its deadline unless it completes by it (the success rule of coexit.core.metrics).
Time in pauses of a request = sum of t_resume - t_pause over its pauses. An open pause (t_resume null) has no
value under this definition, so it raises instead of picking a rule.
"""

from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import DERIVED, BuildContext
from coexit.analysis.significance import holm, p_one_sided_dl
from coexit.core.intervals import T975
from coexit.core.records import PaperNumber
from coexit.core.request_types import ContractError
from coexit.shared.files import read_csv

log = logging.getLogger(__name__)

PREFIX = "results_rest."
"""Key prefix: the golden entries live in tests/golden/paper_numbers/results_rest.toml."""
SHORT, LONG = "dl201", "dl670"
"""Analysis sets of the runs at the 2.01 s and the 6.70 s LLaMA deadline (configs/analysis.toml)."""
LP_CASE = ("r000434", 0)
"""req_id and repeat of the LP case request (exp2-method-grounding CONTEXT.md:839, fig_lp_case --req)."""
_VIOL, _NS, _MS = "slo_violation_ratio", 1e9, 1e6
_STATS = "idea r1/dl_stats.py"

Row = Mapping[str, Any]
BySeed = dict[tuple[str, str], dict[str, Row]]
"""{(method, family): {seed: reps.csv row}} of one analysis set."""


@dataclass(frozen=True)
class Hypothesis:
    """One hypothesis of the deadline runs (dl_stats.py:79-81) and the keys and formats it prints."""

    tag: str
    """Key stem of the p values (h5, h6, h7)."""
    effect: str
    """Key of the mean effect in the predicted direction."""
    ci: str
    """Key stem of the CI ends of the effect (+ _ci_lo, _ci_hi)."""
    set_name: str
    a: str
    b: str
    family: str
    col: str
    sign: int
    """-1: a - b < 0 is predicted, +1: a - b > 0 is predicted."""
    scale: float
    fmt: str
    fmt_ci: str
    fmt_p_holm: str
    fmt_p_one: str | None
    """Format of the unadjusted one-sided p, None when the paper does not print it."""


HYPOTHESES = (
    # tag, effect key, CI key stem, set, a, b, family, column, sign, scale, fmt, fmt_ci, fmt_p_holm, fmt_p_one
    Hypothesis("h5", "h5_llama_viol_fewer_pp", "h5_llama_viol_fewer", SHORT, "coexit_lp", "edgeserving_lp",
               "llama", _VIOL, -1, 100.0, ".1f", "+.1f", ".2f", None),
    Hypothesis("h6", "h6_depth_diff", "h6_depth_diff", LONG, "edgeserving_lp", "coexit",
               "all", "mean_norm_depth", 1, 1.0, ".3f", ".3f", ".3f", None),
    Hypothesis("h7", "h7_viol_fewer_pp", "h7_viol_fewer", SHORT, "coexit", "edgeserving_lp",
               "all", _VIOL, -1, 100.0, ".1f", "+.1f", ".3f", ".3f"),
)  # fmt: skip
"""H5-H7 in the Holm input order of dl_stats.py:79-81."""
MEANS = (
    ("dl201_llama_viol_es_lp_pct", SHORT, "edgeserving_lp"),
    ("dl670_llama_viol_es_lp_pct", LONG, "edgeserving_lp"),
    ("dl201_llama_viol_coexit_pct", SHORT, "coexit"),
    ("dl201_llama_viol_coexit_lp_pct", SHORT, "coexit_lp"),
    ("dl670_llama_viol_coexit_lp_pct", LONG, "coexit_lp"),
)
"""(key, set, method) of the mean LLaMA violation ratios over the repeats, printed x100 with .1f."""


def _num(key: str, value: float, fmt: str, source: str) -> PaperNumber:
    return PaperNumber(key=PREFIX + key, value=value, fmt=fmt, printed=format(value, fmt), source=source)


def _by_seed(path: Path) -> BySeed:
    """Return {(method, family): {seed: row}} of a reps.csv; a later row of a seed wins (dl_stats.py:58-59)."""
    by: BySeed = {}
    for r in read_csv(path):
        by.setdefault((r["method"], r["family"]), {})[r["seed"]] = r
    return by


def paired_one_sided(by: BySeed, h: Hypothesis) -> tuple[float, float, float]:
    """Return (mean, 95 % half-width, one-sided p) of scale x (a - b) over the shared seeds (dl_stats.py:83-96).

    Args:
        by: Rows of the analysis set of the hypothesis.
        h: The hypothesis.

    Raises:
        KeyError: The set has no row of a or b for the family.
        ValueError: Fewer than 2 shared seeds or an empty cell.
    """
    da, db = by[(h.a, h.family)], by[(h.b, h.family)]
    xs = [h.scale * (float(da[s][h.col]) - float(db[s][h.col])) for s in sorted(set(da) & set(db))]
    n = len(xs)
    if n < 2:
        raise ValueError(f"{h.tag}: {n} shared seeds of {h.a} and {h.b}; a paired t-test needs 2")
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    hw = T975[n - 2] * sd / math.sqrt(n)
    if sd > 0:
        return m, hw, p_one_sided_dl(m / (sd / math.sqrt(n)), n - 1, h.sign)
    return m, hw, 0.0 if m * h.sign > 0 else 1.0


def _hypothesis_numbers(sets: Mapping[str, BySeed], src: str) -> list[PaperNumber]:
    """Return the effect, CI and p keys of H5-H7; Holm runs over the three one-sided p (dl_stats.py:98-102)."""
    tests = [paired_one_sided(sets[h.set_name], h) for h in HYPOTHESES]
    adjusted = holm([p for _, _, p in tests])
    out = []
    for h, (m, hw, p), p_holm in zip(HYPOTHESES, tests, adjusted, strict=True):
        effect, where = h.sign * m, f"{src} {DERIVED}/{h.set_name}/reps.csv; {_STATS}:79-102"
        out += [
            _num(h.effect, effect, h.fmt, where),
            _num(f"{h.ci}_ci_lo", effect - hw, h.fmt_ci, where),
            _num(f"{h.ci}_ci_hi", effect + hw, h.fmt_ci, where),
            _num(f"{h.tag}_p_holm", p_holm, h.fmt_p_holm, where),
        ]
        if h.fmt_p_one is not None:
            out.append(_num(f"{h.tag}_p_one_sided", p, h.fmt_p_one, where))
    return out


def _mean_numbers(sets: Mapping[str, BySeed], src: str) -> list[PaperNumber]:
    """Return the mean LLaMA violation ratio x100 of each MEANS entry (dl_stats.py:63-77, column llamaV)."""
    out = []
    for key, set_name, method in MEANS:
        value = statistics.mean(float(r[_VIOL]) for r in sets[set_name][(method, "llama")].values()) * 100.0
        out.append(_num(key, value, ".1f", f"{src} {DERIVED}/{set_name}/reps.csv; {_STATS}:63-77"))
    return out


def _llama_rows(ctx: BuildContext, method: str) -> dict[int, list[Row]]:
    """Return {repeat: LLaMA request rows} of the kept runs of a method at 2.01 s (kept in dl201/runs.csv)."""
    refs = {ref.session_id: ref for ref in raw_runs.runs(ctx.cfg, SHORT, ctx.root / "data" / "raw")}
    out: dict[int, list[Row]] = {}
    for run in read_csv(ctx.root / DERIVED / SHORT / "runs.csv"):
        if run["method"] == method and int(run["kept"]):
            rows = raw_runs.rows(refs[run["session_id"]], run["condition_id"])
            out.setdefault(int(run["rep"]), []).extend(r for r in rows if r["family"] == "llama")
    return out


def _met_deadline(row: Row) -> bool:
    """Return True when the request completed by its deadline (success rule of coexit.core.metrics)."""
    dl = row["t_deadline_ns"]
    return row["outcome"] == "complete" and (dl is None or row["t_done_ns"] <= dl)


def pause_ms(row: Row) -> float:
    """Return the time in pauses of one request in ms: the sum of t_resume - t_pause over its pauses.

    Args:
        row: Request row; pauses are [tokens_done, t_req_ns, t_pause_ns, t_resume_ns] (None = not an LP method).

    Raises:
        ContractError: A pause has no t_resume, so the definition gives no value.
    """
    pauses = row["pauses"] or ()
    if any(tr is None for *_, tr in pauses):
        raise ContractError(
            f"{row['condition_id']} {row['req_id']}: open pause (t_resume null), no pause time"
        )
    return sum(tr - tp for _, _, tp, tr in pauses) / _MS


def _pause_numbers(by_rep: Mapping[int, Sequence[Row]], src: str) -> list[PaperNumber]:
    """Return the CoExit-LP miss and pause keys over the measured LLaMA rows of every repeat (sec. 4e)."""
    rows = [r for reps in by_rep.values() for r in reps if not r["is_warmup"]]
    missed = [r for r in rows if not _met_deadline(r)]
    paused_missed = [r for r in missed if r["pauses"]]
    paused_met = [r for r in rows if r["pauses"] and _met_deadline(r)]
    counts = {
        "n": len(rows),
        "missed": len(missed),
        "paused_missed": len(paused_missed),
        "paused_met": len(paused_met),
    }
    log.info("deadline_pauses", extra={"fields": {"repeats": sorted(by_rep), **counts}})
    where = f"{src} data/raw set {SHORT}, kept coexit_lp runs; dl_pause_misses (PLAN_v1 sec. 4e)"
    return [
        _num("dl201_coexit_lp_missed", len(missed), "d", where),
        _num("dl201_coexit_lp_missed_paused", len(paused_missed), "d", where),
        _num("dl201_coexit_lp_pause_ms_missed", statistics.mean(map(pause_ms, paused_missed)), ".0f", where),
        _num("dl201_coexit_lp_pause_ms_on_time", statistics.mean(map(pause_ms, paused_met)), ".0f", where),
    ]


def _case_row(by_rep: Mapping[int, Sequence[Row]], method: str) -> Row:
    """Return the row of the LP case request in the case repeat of one method."""
    req, rep = LP_CASE
    found = [r for r in by_rep.get(rep, ()) if r["req_id"] == req]
    if len(found) != 1:
        raise ContractError(f"{method} repeat {rep}: {len(found)} LLaMA rows with req_id {req}, expected 1")
    return found[0]


def _case_numbers(coexit: Row, coexit_lp: Row, src: str) -> list[PaperNumber]:
    """Return the LP case keys: CoExit end time, CoExit-LP pause time and tokens (fig_lp_case.py:39-87)."""
    req, rep = LP_CASE
    where = f"{src} data/raw set {SHORT} {req} repeat {rep}; dfb57f0 exp2/analyze/fig_lp_case.py:39-87"
    return [
        _num("lp_case_coexit_end_s", (coexit["t_end_ns"] - coexit["t_arrival_ns"]) / _NS, ".2f", where),
        _num("lp_case_coexit_lp_pause_ms", pause_ms(coexit_lp), ".0f", where),
        _num("lp_case_coexit_lp_tokens_done", coexit_lp["reached"], "d", where),
    ]


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Return every deadline number of the paper (step numbers_deadline).

    Args:
        ctx: Build context; reads outputs/derived/{dl201,dl670}/reps.csv, dl201/runs.csv and the dl201 set rows.

    Returns:
        One PaperNumber per data key of module deadline in tests/golden/paper_numbers.
    """
    src = ctx.step.name
    sets = {s: _by_seed(ctx.root / DERIVED / s / "reps.csv") for s in (SHORT, LONG)}
    coexit, coexit_lp = _llama_rows(ctx, "coexit"), _llama_rows(ctx, "coexit_lp")
    return [
        *_hypothesis_numbers(sets, src),
        *_mean_numbers(sets, src),
        *_pause_numbers(coexit_lp, src),
        *_case_numbers(_case_row(coexit, "coexit"), _case_row(coexit_lp, "coexit_lp"), src),
    ]
