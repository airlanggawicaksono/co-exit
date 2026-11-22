"""Capacity numbers: measured system throughput, throughput bound, busy fractions and the co-running decision.

Step numbers_capacity (PLAN_v1 sec. 1.3 and 4a). Every value is computed here from the build outputs, the frozen
runtime model and configs/. No printed value is typed in this module.

```
outputs/derived/profiling/corun.csv  --capacity_reps, median over repeats--> c(A, f)
outputs/derived/profiling/types.json --u per (type, clock), throughput_bound--> c_bar(A, f)
data/frozen/slowdown.json            --M1 beta, the model CoExit ran with---> c_hat(A, f)
configs/ defaults + device + experiments/main.toml --> main-run clock, LLaMA exits, CoExit cap_margin
                                     --> 60 points (A, f) --> 23 PaperNumber
```

| Quantity | Rule (legacy source) |
|---|---|
| c(A, f) | Median over repeats of sum over the members of 1 / s_p50; Run 1d rows (cell_id d_) replace |
|         | the other rows of the same (A, f) (exp2/analyze/figures.py:137-158 capacity_table) |
| c_bar(A, f) | max sum r_t, sum u_t r_t <= 1, 0 <= r_t <= 1, lowest u first (figures.py:217-228) |
| c_hat(A, f) | Sum over the members of 1 / s_hat, s_hat of core.linear_slowdown.LinearSlowdownModel (r1/a3_profiling.py:144-152) |
| Rank correlation | Spearman with average ranks (a3_profiling.py:93-109, Q4d :706-714) |
| Rejects above one | Points with c >= 1 and c_hat < 1 + cap_margin, the gate rejects them (a3 :745-760) |
| Repeat spread | max - min over the repeats; the point with the largest spread is the exception (a3 :171-175) |
| Busy fraction | types.json u of each type at the main-run clock (exp2/model/build_types.py:50-54) |
| Main-run clock | gpu_mhz of experiments/main.toml (fig:char-capacity: "The main runs used 1020 MHz") |
| Low clock | The lowest co-run level of types.json (discussion.tex:17, "the lower clock") |

The sums of 1 / s_p50 use the built-in sum and the medians use statistics.median, as figures.py did (sec. 4g).
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import tomllib

from coexit.analysis.build_steps import DERIVED, BuildContext
from coexit.analysis.significance import spearman
from coexit.core.config import COEXIT, CoExitRule, Experiment, OpenExperiment, resolve, validate
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.records import PaperNumber, SlowdownFile, TypeTable
from coexit.core.request_types import ContractError, type_id
from coexit.shared.files import read_csv

log = logging.getLogger(__name__)

STEP = "numbers_capacity"
PROF = f"{DERIVED}/profiling"
FROZEN_SLOWDOWN = "data/frozen/slowdown.json"
CONFIG_LAYERS = (
    "configs/defaults.toml",
    "configs/device/orin_nano_maxn.toml",
    "configs/experiments/main.toml",
)
"""The layers of the main board run, in merge order: its gpu_mhz is the main-run clock."""
# COEXIT: the method whose cap_margin defines the co-running decision of the paper (method.tex Eq. gate).
LLAMA = "llama"
REMEASURED_CELL_PREFIX = "d_"
"""cell_id prefix of the Run 1d rows (legacy figures.py:70-75)."""
_FIG = "exp2/analyze/figures.py"
_A3 = "idea/exp2_queue_or_run/r1/a3_profiling.py"
_CAP1020 = "cap1020.py (idea/exp2_queue_or_run/notes/provenance/RESULTS_RUN3_PROVENANCE.md:686-713)"


@dataclass(frozen=True)
class SetClockPoint:
    """One profiled (set, clock): measured system throughput, its repeats, the bound and the M1 prediction."""

    members: tuple[str, ...]
    f_mhz: int
    c: float
    reps: tuple[float, ...]
    c_bar: float
    c_hat: float

    @property
    def spread(self) -> float:
        """Return max - min of the per-repeat system throughput."""
        return max(self.reps) - min(self.reps)


def capacity_reps(rows: Iterable[Mapping[str, str]]) -> dict[tuple[str, int], list[float]]:
    """Return the per-repeat system throughput of every (set, clock) of corun.csv.

    Per (set A, clock f, source, repeat) the value is the sum over the members of 1 / s_p50. The Run 1d rows replace
    the other rows of the same (A, f), as in legacy figures.py:137-158 (capacity_table without the median).

    Args:
        rows: corun.csv rows as strings (shared.files.read_csv).

    Returns:
        {(A, f): [one value per repeat, in first-seen order]}.
    """
    inv: dict[tuple[str, int, str, str], list[float]] = defaultdict(list)
    for r in rows:
        src = "d" if r["cell_id"].startswith(REMEASURED_CELL_PREFIX) else "c"
        inv[(r["A"], int(float(r["f_mhz"])), src, r["repeat"])].append(1.0 / float(r["s_p50"]))
    by_src: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(dict)
    for (a, f, src, _rep), xs in inv.items():
        by_src[(a, f)].setdefault(src, []).append(sum(xs))
    return {k: v["d"] if "d" in v else v["c"] for k, v in by_src.items()}


def throughput_bound(us: Sequence[float]) -> float:
    """Return c_bar = max sum r_t subject to sum u_t r_t <= 1 and 0 <= r_t <= 1 (legacy figures.py:217-228).

    Args:
        us: Solo GPU busy fraction u_t of each member. The lowest u fills the GPU first (fractional knapsack).
    """
    left, c = 1.0, 0.0
    for u in sorted(us):
        r = min(1.0, left / u)
        c += r
        left -= u * r
        if left <= 1e-12:
            break
    return c


def points(
    rows: Iterable[Mapping[str, str]], u: Mapping[tuple[str, int], float], slowdown_model: LinearSlowdownModel
) -> list[SetClockPoint]:
    """Return one SetClockPoint per (set, clock) of corun.csv, sorted by (set, clock) as legacy figures.py:231-236.

    Args:
        rows: corun.csv rows as strings.
        u: Solo GPU busy fraction per (type_id, clock), types.json u.
        slowdown_model: The runtime slowdown model; c_hat = sum over the members of 1 / s_hat.
    """
    out = []
    for (a, f), reps in sorted(capacity_reps(rows).items()):
        members = tuple(a.split("|"))
        c_bar = throughput_bound([u[(t, f)] for t in members])
        c_hat = sum(1.0 / slowdown_model.predict(t, members, f) for t in members)
        out.append(SetClockPoint(members, f, statistics.median(reps), tuple(reps), c_bar, c_hat))
    return out


def _experiment(root: Path) -> Experiment:
    layers = []
    for rel in CONFIG_LAYERS:
        with (root / rel).open("rb") as fh:
            layers.append(tomllib.load(fh))
    return resolve(layers)


def _main_clock(cfg: Experiment) -> int:
    if not isinstance(cfg.experiment, OpenExperiment):
        raise ContractError(f"{CONFIG_LAYERS[-1]}: the main run must be an open experiment")
    return cfg.experiment.gpu_mhz


def _margin_delta(cfg: Experiment) -> float:
    method = cfg.methods.get(COEXIT)
    if not isinstance(method, CoExitRule):
        raise ContractError(f"configs/defaults.toml: methods.{COEXIT} must be a coexit rule")
    return method.margin_delta


def _num(key: str, value: float, fmt: str, source: str) -> PaperNumber:
    return PaperNumber(key=key, value=value, fmt=fmt, printed=format(value, fmt), source=f"{STEP} {source}")


def _min_max(key: str, values: Sequence[float], fmt: str, source: str) -> list[PaperNumber]:
    """Return the numbers <key>_min and <key>_max of values."""
    if not values:
        raise ContractError(f"{STEP}: no value for {key}")
    return [_num(f"{key}_min", min(values), fmt, source), _num(f"{key}_max", max(values), fmt, source)]


def _rank_corr(score: Sequence[float], c: Sequence[float]) -> float:
    rho = spearman(score, c)
    if rho is None:
        raise ContractError(f"{STEP}: rank correlation undefined (fewer than 2 points or a constant side)")
    return rho


def _capacity(pts: Sequence[SetClockPoint], f_main: int, final: str, shallow: str) -> list[PaperNumber]:
    """Return the point count and the throughput ranges of the three set groups at the main-run clock."""
    key, src = "results_profiling.capacity_1020", f"{_FIG}:153-156 capacity_table; {_CAP1020}"
    at = [p for p in pts if p.f_mhz == f_main]
    pairs = [p.c for p in at if not any(t.startswith(f"{LLAMA}:") for t in p.members)]
    return [
        _num("results_profiling.n_bound_points", len(pts), "d", f"{_FIG}:454-459 bound_points"),
        *_min_max(f"{key}_llama_final", [p.c for p in at if final in p.members], ".2f", src),
        *_min_max(f"{key}_llama_shallow", [p.c for p in at if shallow in p.members], ".2f", src),
        *_min_max(f"{key}_pairs", pairs, ".2f", src),
    ]


def _spread(pts: Sequence[SetClockPoint]) -> list[PaperNumber]:
    """Return the largest repeat spread outside the exception and the repeat range of the exception."""
    exc = max(pts, key=lambda p: p.spread)
    log.info(
        "capacity_exception",
        extra={"fields": {"set": "|".join(exc.members), "f_mhz": exc.f_mhz, "spread": exc.spread}},
    )
    src = f"{_A3}:171-175 CAP_REPS"
    rest = [p.spread for p in pts if p is not exc]
    return [
        _num("results_profiling.capacity_repeat_range_max", max(rest), ".3f", src),
        *_min_max("results_profiling.capacity_exception_rep", exc.reps, ".3f", src),
    ]


def _bound(pts: Sequence[SetClockPoint], margin: float) -> list[PaperNumber]:
    """Return the bound ratio range, both rank correlations and the gate rejects above one."""
    c = [p.c for p in pts]
    src = f"{_A3}:706-714 Q4d"
    rejects = sum(1 for p in pts if p.c >= 1.0 and p.c_hat < 1.0 + margin)
    return [
        *_min_max("results_profiling.c_over_bound", [p.c / p.c_bar for p in pts], ".2f", f"{_FIG}:515 ratio"),
        _num("results_profiling.bound_rank_corr", _rank_corr([p.c_bar for p in pts], c), ".2f", src),
        _num("results_profiling.m1_rank_corr", _rank_corr([p.c_hat for p in pts], c), ".2f", src),
        _num("results_profiling.gate_rejects_above_one", rejects, "d", f"{_A3}:745-760 score_rows"),
    ]


def _low_clock(pts: Sequence[SetClockPoint], f_low: int, final: str) -> list[PaperNumber]:
    """Return the throughput and bound ranges of the LLaMA-final sets at the low clock."""
    sel = [p for p in pts if p.f_mhz == f_low and final in p.members]
    key = "discussion_conclusions"
    return [
        *_min_max(f"{key}.c612_llama_final", [p.c for p in sel], ".2f", f"{_A3}:253-258 _rng"),
        *_min_max(f"{key}.bound612_llama_final", [p.c_bar for p in sel], ".2f", f"{_A3}:560-570, :652-655"),
    ]


def _busy(types: TypeTable, f_main: int) -> list[PaperNumber]:
    """Return the solo busy fraction ranges of LLaMA and of BERT and YOLO at the main-run clock."""
    src = "exp2/model/build_types.py:50-54 u"
    llama = [float(t.u[f_main]) for t in types.types if t.family == LLAMA]
    other = [float(t.u[f_main]) for t in types.types if t.family != LLAMA]
    return [
        *_min_max("model.busy_llama", llama, ".2f", src),
        *_min_max("model.busy_bert_yolo", other, ".2f", src),
    ]


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Compute every capacity number of the paper (results.tex:22-29, discussion.tex:17, model.tex:46).

    Args:
        ctx: Build context; the step reads outputs/derived/profiling/{corun.csv, types.json},
            data/frozen/slowdown.json and the config layers of the main run.

    Returns:
        One PaperNumber per golden data or config key of module capacity.

    Raises:
        ContractError: A config or input breaks its contract, or a number has no value.
    """
    root = ctx.root
    cfg = _experiment(root)
    types_path = root / PROF / "types.json"
    types = validate(TypeTable, json.loads(types_path.read_text(encoding="utf-8")), str(types_path))
    frozen = json.loads((root / FROZEN_SLOWDOWN).read_text(encoding="utf-8"))
    u = {(t.type_id, f): float(v) for t in types.types for f, v in t.u.items()}
    pts = points(
        read_csv(root / PROF / "corun.csv"),
        u,
        LinearSlowdownModel.from_file(SlowdownFile.from_legacy(frozen)),
    )
    llama = cfg.families[LLAMA]
    final, shallow = type_id(LLAMA, llama.final_exit), type_id(LLAMA, llama.shallow_exit)
    f_main = _main_clock(cfg)
    return [
        *_capacity(pts, f_main, final, shallow),
        *_spread(pts),
        *_bound(pts, _margin_delta(cfg)),
        *_low_clock(pts, types.corun_levels_mhz[0], final),
        *_busy(types, f_main),
    ]
