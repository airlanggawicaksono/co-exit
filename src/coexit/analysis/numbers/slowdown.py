"""Printed numbers of the co-run slowdown model and the profiling runs (step numbers_slowdown, PLAN_v1 sec. 4a).

```
configs/ (main experiment, method coexit) -----------------------> run clock f, margin delta, floor/target exits
data/frozen/{types.json.gz, slowdown.json} (run-time model) ------> solo P95 tau, M1 predictions s_hat and c_hat
outputs/derived/profiling/{slowdown.json, corun*.csv} (refit) ----> stored fit errors, measured slowdown per request
data/raw set profiling (manifests + the skip rule of profiling) --> profiling time of the minimal fit design
                                       v
                 list[PaperNumber] -> outputs/derived/numbers/slowdown.json
```

| Group | Numbers | Legacy source |
|---|---|---|
| fit | LOCO MdAPE M0/M1, held-out MAPE M0/M1/M4lin, held-out MAPE of M1 at f, threshold | slowdown.json; slowdown.py:25; a3_profiling.py:378 |
| gate | delta, c_hat of the profiled sets at f, margins with the same decisions | res6 K (RESULTS_RUN3_PROVENANCE.md:480-490) |
| sets | median slowdown per (set, DNN) at f, requests per cell, histogram bin width | figures.py:467, :485-495, :601 |
| latency | solo P95, predicted latency with one LLaMA co-runner, measured latency next to LLaMA | a3_profiling.py Q2 :286-353 |
| share | co-run requests at f with s > (1 + delta) s_hat | a3_profiling.py Q3d :471-482 |
| cost | profiling time per clock of the design "8 triples, 1 repeat" | a3_profiling.py Q5d :901-940 |

Every M1 prediction uses the frozen model that CoExit ran with. Every stored fit statistic comes from the refit
(PLAN_v1 sec. 2.7). Tier B proves that both agree. "At f" means the GPU clock of the main runs (legacy
figures.py:466 SLOWDOWN_F, "the main runs ran at 1020 MHz"), read from the main experiment config.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import statistics
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tomllib

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import BuildContext
from coexit.analysis.profiling import OUT, analyze, read_table
from coexit.analysis.slowdown_fit import SELECTION_MDAPE_MAX_PCT
from coexit.core.config import COEXIT, Experiment, resolve, validate
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.records import PaperNumber, SlowdownFile, TypeTable
from coexit.core.request_types import parse_type_id, type_id

STEP = "numbers_slowdown"
CONFIG_LAYERS = (
    "configs/defaults.toml",
    "configs/device/orin_nano_maxn.toml",
    "configs/experiments/main.toml",
)
"""Config layers of the main runs: their GPU clock and the CoExit margin."""
FROZEN_TYPES = "data/frozen/types.json.gz"
FROZEN_SLOWDOWN = "data/frozen/slowdown.json"
REFIT = f"{OUT}/slowdown.json"
SLOWDOWN_BIN = 0.05
"""Bin width of the slowdown histograms of fig_slowdown_fit (legacy figures.py:467 SLOWDOWN_BIN)."""
LLAMA = "llama"
REMEASURED_CELL_PREFIX = "d_"
"""Cell ids of Run 1d, which re-measured some sets with longer windows (legacy a3_profiling.py:156)."""
_KEY = ("cell_id", "f_mhz", "repeat", "type_id")
_CORUN_SPLITS = ("train", "heldout")
_SOLO_SPLITS = ("solo", "solo_heldout_level")
Row = dict[str, Any]


@dataclasses.dataclass(frozen=True)
class _SlowdownInputs:
    """What every group of numbers reads."""

    f: int
    """GPU clock of the main runs in MHz."""
    delta: float
    """Co-running margin of CoExit (cap_margin)."""
    exits: dict[str, tuple[int, int]]
    """Family -> (floor exit, target exit)."""
    types: TypeTable
    slowdown_model: LinearSlowdownModel
    """The frozen run-time model."""
    refit: SlowdownFile
    corun: list[Row]
    samples: list[Row]
    """corun_samples.csv rows with A and tau_solo_p50 of their corun.csv row."""


# ------------------------------------------------------------------------------------------- inputs
def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _config(root: Path) -> Experiment:
    layers = []
    for rel in CONFIG_LAYERS:
        with (root / rel).open("rb") as fh:
            layers.append(tomllib.load(fh))
    return resolve(layers)


def _join(corun: Sequence[Row], samples: Sequence[Row]) -> list[Row]:
    """Add A and tau_solo_p50 of the corun.csv row of each request (legacy a3_profiling.py:306-311)."""
    by = {tuple(r[k] for k in _KEY): r for r in corun}
    out = []
    for s in samples:
        key = tuple(s[k] for k in _KEY)
        if key not in by:
            raise ValueError(f"corun_samples row {key} has no corun.csv row")
        out.append({**s, "A": by[key]["A"], "tau_solo_p50": by[key]["tau_solo_p50"]})
    return out


def _inputs(root: Path) -> _SlowdownInputs:
    cfg = _config(root)
    with gzip.open(root / FROZEN_TYPES, "rt", encoding="utf-8") as fh:
        types = TypeTable.from_legacy(json.load(fh))
    corun = read_table(root / OUT / "corun.csv")
    return _SlowdownInputs(
        f=cfg.experiment.gpu_mhz,
        delta=cfg.methods[COEXIT].margin_delta,
        exits={fam: (c.shallow_exit, c.final_exit) for fam, c in cfg.families.items()},
        types=types,
        slowdown_model=LinearSlowdownModel.from_file(SlowdownFile.from_legacy(_json(root / FROZEN_SLOWDOWN))),
        refit=validate(SlowdownFile, _json(root / REFIT), REFIT),
        corun=corun,
        samples=_join(corun, read_table(root / OUT / "corun_samples.csv")),
    )


# ------------------------------------------------------------------------------------------- helpers
def _num(key: str, value: float, fmt: str, source: str) -> PaperNumber:
    return PaperNumber(key=key, value=value, fmt=fmt, printed=format(value, fmt), source=f"{STEP} {source}")


def _range(stem: str, values: Sequence[float], fmt: str, source: str, unit: str = "") -> list[PaperNumber]:
    """Return the keys <stem>_min<unit> and <stem>_max<unit>."""
    return [
        _num(f"{stem}_min{unit}", min(values), fmt, source),
        _num(f"{stem}_max{unit}", max(values), fmt, source),
    ]


def _only(values: Iterable[float], what: str) -> float:
    """Return the one distinct value; the paper states it as one number."""
    distinct = set(values)
    if len(distinct) != 1:
        raise ValueError(f"{what}: expected one value, got {sorted(distinct)}")
    return distinct.pop()


def _set_members(a: str) -> tuple[str, ...]:
    return tuple(a.split("|"))


def _family(tid: str) -> str:
    return parse_type_id(tid)[0]


def _set_has_dnn(a: str, family: str) -> bool:
    return any(_family(t) == family for t in _set_members(a))


def _type_of(inp: _SlowdownInputs, family: str, final: bool) -> str:
    floor, target = inp.exits[family]
    return type_id(family, target if final else floor)


def _predicted_system_throughput(slowdown_model: LinearSlowdownModel, a: str, f: int) -> float:
    """M1 predicted system throughput sum over A of 1 / s_hat (legacy a3_profiling.py:149-151)."""
    group = _set_members(a)
    return sum(1.0 / slowdown_model.predict(t, group, f) for t in group)


def _prefer_remeasured(rows: Sequence[Row]) -> list[Row]:
    """Run 1d rows replace the Run 1 rows of the same set and clock (legacy a3_profiling.py:161-167)."""
    d = {(r["A"], r["f_mhz"]) for r in rows if r["cell_id"].startswith(REMEASURED_CELL_PREFIX)}
    return [
        r for r in rows if r["cell_id"].startswith(REMEASURED_CELL_PREFIX) or (r["A"], r["f_mhz"]) not in d
    ]


# ------------------------------------------------------------------------------------------- groups
def _fit_numbers(inp: _SlowdownInputs) -> list[PaperNumber]:
    """Stored fit errors of the refit, the selection threshold and the held-out MAPE of M1 at f alone."""
    sel = inp.refit.selection
    if sel is None:
        raise ValueError(f"{REFIT} has no selection block")
    held = [r for r in inp.corun if r["split"] == "heldout" and r["f_mhz"] == inp.f]
    pred = [inp.slowdown_model.predict(r["type_id"], _set_members(r["A"]), inp.f) for r in held]
    ape = [100 * abs(p - r["s_p50"]) / r["s_p50"] for p, r in zip(pred, held, strict=True)]
    mape = inp.refit.heldout_mape
    return [
        _num("results_profiling.loco_mdape_m1_pct", sel.loco_mdape["M1"], ".1f", f"{REFIT} loco_mdape.M1"),
        _num("results_profiling.loco_mdape_m0_pct", sel.loco_mdape["M0"], ".1f", f"{REFIT} loco_mdape.M0"),
        _num("results_profiling.heldout_mape_m1_pct", mape["M1"], ".1f", f"{REFIT} heldout_mape.M1"),
        _num("results_main.heldout_mape_m0_pct", mape["M0"], ".1f", f"{REFIT} heldout_mape.M0"),
        _num("method.heldout_mape_ridge_pct", mape["M4lin"], ".1f", f"{REFIT} heldout_mape.M4lin"),
        _num(
            "results_profiling.heldout_mape_m1_1020_pct",
            float(np.mean(ape)),
            ".1f",
            "corun.csv split heldout at f, frozen M1, mean APE of s_p50 (a3_profiling.py:378)",
        ),
        _num(
            "method.loco_mdape_target_pct",
            SELECTION_MDAPE_MAX_PCT,
            ".0f",
            "analysis.slowdown_fit.TARGET_MAPE (legacy slowdown.py:25)",
        ),
    ]


def _corun_decision_numbers(inp: _SlowdownInputs) -> list[PaperNumber]:
    """M1 c_hat of the profiled sets at f and the margins that keep the decisions of delta (res6 K)."""
    c = {
        a: _predicted_system_throughput(inp.slowdown_model, a, inp.f)
        for a in sorted({r["A"] for r in inp.corun if r["f_mhz"] == inp.f})
    }
    with_llama = [v for a, v in c.items() if _set_has_dnn(a, LLAMA)]
    allowed = [v - 1 for v in c.values() if v >= 1 + inp.delta]
    blocked = [v - 1 for v in c.values() if v < 1 + inp.delta]
    src = "frozen M1 c_hat of the corun.csv sets at f (provenance :480-490)"
    return [
        _num(
            "method.gate_margin_delta", inp.delta, ".3f", f"configs/defaults.toml methods.{COEXIT}.cap_margin"
        ),
        _num(
            "method.chat_bert_yolo",
            _only((v for a, v in c.items() if not _set_has_dnn(a, LLAMA)), "c_hat of the sets without LLaMA"),
            ".3f",
            src,
        ),
        *_range("method.chat_llama_sets", with_llama, ".3f", src),
        _num(
            "method.margin_same_decisions_min", max(blocked), ".3f", f"{src}: max c_hat - 1 below 1 + delta"
        ),
        _num(
            "method.margin_same_decisions_max",
            min(allowed),
            ".3f",
            f"{src}: min c_hat - 1 at or above 1 + delta",
        ),
    ]


def _cells(inp: _SlowdownInputs) -> dict[tuple[str, str], list[float]]:
    """{(set A, family): slowdown s of every request at f}, Run 1 and Run 1d pooled (legacy figures.py:485-495)."""
    by: dict[tuple[str, str], list[float]] = {}
    for r in inp.samples:
        if r["f_mhz"] == inp.f:
            by.setdefault((r["A"], _family(r["type_id"])), []).append(r["s"])
    return by


def _set_numbers(inp: _SlowdownInputs) -> list[PaperNumber]:
    """Cells of fig_slowdown_sets: median slowdown and request count per (set, DNN) at f (figures.py:601)."""
    cells = _cells(inp)
    med = {k: statistics.median(v) for k, v in cells.items()}
    shallow, final = _type_of(inp, LLAMA, final=False), _type_of(inp, LLAMA, final=True)

    def pick(pair: bool, llama_cell: bool, member: str | None = None) -> list[float]:
        """Medians of the cells of two-member (pair) or three-member sets, of LLaMA or of BERT and YOLO."""
        return [
            m
            for (a, fam), m in med.items()
            if (len(_set_members(a)) == 2) == pair
            and (fam == LLAMA) == llama_cell
            and (member is None or member in _set_members(a))
        ]

    src, s = (
        "corun_samples.csv at f, median per (set, DNN) (figures.py:485-495)",
        "results_profiling.slowdown",
    )
    n_src = "corun_samples.csv at f, requests per (set, DNN) (figures.py:485-495)"
    return [
        *_range(f"{s}_pair_bert_yolo", pick(True, False), ".2f", src),
        *_range(f"{s}_triple_bert_yolo", pick(False, False), ".2f", src),
        *_range(f"{s}_pair_llama3_bert_yolo", pick(True, False, shallow), ".2f", src),
        *_range(f"{s}_pair_llama15_llama", pick(True, True, final), ".2f", src),
        *_range(f"{s}_pair_llama3_llama", pick(True, True, shallow), ".2f", src),
        *_range("results_profiling.sets_cell_requests_llama", [len(v) for k, v in cells.items() if k[1] == LLAMA], "d", n_src),
        *_range("results_profiling.sets_cell_requests_bert_yolo", [len(v) for k, v in cells.items() if k[1] != LLAMA], "d", n_src),
        _num("results_profiling.hist_bin_width", SLOWDOWN_BIN, ".2f", "SLOWDOWN_BIN (legacy figures.py:467)"),
    ]  # fmt: skip


def _measured_latency(inp: _SlowdownInputs) -> dict[str, list[float]]:
    """{type: [median latency in ms per profiled set with LLaMA at f]} of the BERT and YOLO types.

    Latency of a request = s x tau_solo_p50 of its corun.csv row, Run 1d rows first, repeats pooled (legacy
    a3_profiling.py:312-335).
    """
    by: dict[tuple[str, str], list[float]] = {}
    for r in _prefer_remeasured(inp.samples):
        if r["f_mhz"] == inp.f and _set_has_dnn(r["A"], LLAMA) and _family(r["type_id"]) != LLAMA:
            by.setdefault((r["type_id"], r["A"]), []).append(r["s"] * r["tau_solo_p50"])
    out: dict[str, list[float]] = {}
    for (tid, _a), lat in sorted(by.items()):
        out.setdefault(tid, []).append(1e3 * float(np.median(lat)))
    return out


def _latency_numbers(inp: _SlowdownInputs) -> list[PaperNumber]:
    """Solo P95, predicted latency with one LLaMA co-runner and measured latency next to LLaMA at f (Q2)."""
    tau = {t.type_id: t.tau_s[inp.f].p95 for t in inp.types.types}
    co = _type_of(inp, LLAMA, final=True)
    pairs = [a for a in {r["A"] for r in inp.corun if r["f_mhz"] == inp.f} if len(_set_members(a)) == 2]
    llama_pred = (
        inp.slowdown_model.predict(t, _set_members(a), inp.f)
        for a in pairs
        for t in _set_members(a)
        if _family(t) == LLAMA
    )
    lat = _measured_latency(inp)
    p95 = "data/frozen/types.json.gz tau_s[f].p95"
    out = [
        _num("introduction.bert_final_solo_p95_ms", 1e3 * tau[_type_of(inp, "bert", final=True)], ".0f", p95),
        _num(
            "results_profiling.slowdown_pred_pair_llama",
            _only(llama_pred, "M1 prediction of LLaMA with one co-runner"),
            ".2f",
            "frozen M1 s_hat of LLaMA in the two-member sets at f (figures.py:522)",
        ),
    ]
    for fam in sorted(f for f in inp.exits if f != LLAMA):
        for final, kind in ((True, "final"), (False, "shallow")):
            tid = _type_of(inp, fam, final)
            pred = 1e3 * inp.slowdown_model.predict(tid, (tid, co), inp.f) * tau[tid]
            src = f"frozen M1 s_hat with {co} x {p95} (a3_profiling.py:286-303)"
            out.append(_num(f"results_profiling.pred_latency_pair_{fam}_{kind}_ms", pred, ".1f", src))
        src = "corun_samples.csv s x tau_solo_p50, median per set with LLaMA (a3_profiling.py:306-353)"
        stem = f"results_profiling.median_latency_llama_sets_{fam}_final"
        out += _range(stem, lat[_type_of(inp, fam, final=True)], ".0f", src, unit="_ms")
    return out


def _share_number(inp: _SlowdownInputs) -> PaperNumber:
    """Share of the co-run requests at f whose slowdown exceeds (1 + delta) times the M1 prediction (Q3d)."""
    rows = [r for r in inp.samples if r["f_mhz"] == inp.f]
    over = sum(
        r["s"] / inp.slowdown_model.predict(r["type_id"], _set_members(r["A"]), inp.f) > 1 + inp.delta
        for r in rows
    )
    return _num(
        "results_profiling.underpredicted_share_1020_pct",
        100 * over / len(rows),
        ".1f",
        "corun_samples.csv at f, s / s_hat > 1 + delta, frozen M1 (a3_profiling.py:471-482)",
    )


def _spans(
    runs: Sequence[raw_runs.RunRef], skipped: set[tuple[str, str]]
) -> tuple[dict[tuple[str, int, int], float], dict[tuple[str, int], list[float]]]:
    """Return the condition spans in s of the kept co-run and solo conditions (legacy a3_profiling.py:606-639).

    Co-run: {(cell id, MHz, manifest repeat): span}, a later run of the set replaces an earlier one, as the legacy
    dict did. Solo: {(type, MHz): [span]}. Span = t_mono_end - t_mono_start (includes the settle time).
    """
    corun: dict[tuple[str, int, int], float] = {}
    solo: dict[tuple[str, int], list[float]] = {}
    for run in runs:
        for man in raw_runs.conditions(run):
            if man.mode != "closed" or (run.run_id, man.condition_id) in skipped:
                continue
            span = (man.t_mono_end_ns - man.t_mono_start_ns) / 1e9
            if man.split in _CORUN_SPLITS:
                corun[(man.condition_id.rsplit("_f", 1)[0], man.gpu_mhz, man.repeat)] = span
            elif man.split in _SOLO_SPLITS:
                solo.setdefault(("|".join(man.corun_types), man.gpu_mhz), []).append(span)
    return corun, solo


def _cost_numbers(ctx: BuildContext, inp: _SlowdownInputs) -> list[PaperNumber]:
    """Profiling time per clock of the design "8 triples, 1 repeat" (legacy a3_profiling.py:908-940).

    Per clock: the spans of the three-member sets at repeat 0 (Run 1d rows first) plus, per repeat, the median solo
    span of every request type. Kept conditions are those the profiling step does not skip.
    """
    runs = raw_runs.runs(ctx.cfg, ctx.set_name, ctx.root / "data" / "raw")
    skipped = {(run_id, cid) for run_id, cid, _why in analyze(runs)[1].skipped}
    spans, solo = _spans(runs, skipped)
    pref = _prefer_remeasured(inp.corun)
    cost = []
    for f in sorted({r["f_mhz"] for r in inp.corun}):
        keys = sorted(
            {
                (r["cell_id"], r["repeat"])
                for r in pref
                if r["f_mhz"] == f and len(_set_members(r["A"])) > 2 and r["repeat"] == 0
            }
        )
        solo_s = sum(float(np.median(solo[(t.type_id, f)])) for t in inp.types.types)
        cost.append(sum(spans[(c, f, rep)] for c, rep in keys) + len({rep for _, rep in keys}) * solo_s)
    src = "manifest spans of the kept conditions of set profiling (a3_profiling.py:901-940)"
    return _range("method.min_fit_profiling_s", cost, ".0f", src)


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Build step numbers_slowdown: the printed numbers of the slowdown model and the profiling runs.

    Args:
        ctx: Build context; the step reads set profiling, outputs/derived/profiling and data/frozen.

    Returns:
        One PaperNumber per golden key of module "slowdown".
    """
    inp = _inputs(ctx.root)
    return [
        *_fit_numbers(inp),
        *_corun_decision_numbers(inp),
        *_set_numbers(inp),
        *_latency_numbers(inp),
        _share_number(inp),
        *_cost_numbers(ctx, inp),
    ]
