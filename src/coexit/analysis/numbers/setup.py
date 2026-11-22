"""Setup numbers: the DNN and platform tables, the workload, the run counts and the exit depths (PLAN_v1 sec. 4a).

Build step ``numbers_setup``: one PaperNumber per golden key of module ``setup`` (setup.tex, model.tex:21 and :63,
results_main, results_rest and abstract entries). Old sources (PLAN_v1 sec. 1.3): the tau fields of build_types,
a1_stats Q6 (:504-565), a3_profiling Q5 (:792-958), runs.csv wall_s and the screen_window columns, contracts.depth
(:578-585).

```
configs/{defaults,device/*,experiments/*}.toml --resolve--> exits, depths, deadlines, mixes, loads, seeds, n, MHz, C
data/frozen/types.json.gz -------------------------------> solo tau (P95, mean), sample counts, rates, work share
outputs/derived/{main,dl201,dl670}/runs.csv (kept rows) --> run counts, board hours, max Tj, min MemAvailable
outputs/derived/profiling/corun.csv ----------------------> co-run sets and co-run clocks
data/raw/<profiling runs> + profiling.analyze (screen) --> board hours of the conditions of the M1 fit
data/raw/<board runs>/session.json -----------------------> Python, PyTorch, Transformers and CUDA versions
src/coexit/board/families/{bert,yolo}.py (read as text) --> BERT tokens and YOLO image size
```

| Rule | Content |
|---|---|
| One string for several values | The paper prints one number for equal values (both mix probabilities, both deadlines): their formatted strings must agree, else ContractError |
| Board hours | Sum of runs.csv wall_s or of manifest spans t_mono_end - t_mono_start, divided by one hour (math.fsum) |
| Solo tau | types.json tau_s at the main-run clock; BERT and YOLO in ms, LLaMA in s (tab:setup-dnns) |
| Rates | core.arrivals.rate_for_load of the mix B cells times the type probability (the rate the board used) |
| Percentile labels | The highest percentile column of runs.csv / summary.csv (the tail statistic the paper names) |
| No source | Board memory, L4T release and the plan push lead are typed by hand: printed "??" and a warning |
"""

from __future__ import annotations

import ast
import gzip
import json
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import tomllib

from coexit.analysis import profiling, raw_runs
from coexit.analysis.build_steps import DERIVED, BuildContext
from coexit.core.arrivals import rate_for_load
from coexit.core.config import EdgeServingRule, Experiment, OpenExperiment, resolve
from coexit.core.intervals import Z975
from coexit.core.records import Manifest, PaperNumber, TypeTable
from coexit.core.request_types import EXIT_RANGE, ContractError, backbone_depth, parse_type_id, type_id
from coexit.shared.files import read_csv

log = logging.getLogger(__name__)

STEP = "numbers_setup"
LAYERS = ("configs/defaults.toml", "configs/device/orin_nano_maxn.toml")
"""Config layers below every experiment file."""
OPEN_EXPERIMENTS = ("main", "main_extra", "nogate", "lp", "deadline_201", "deadline_670")
"""configs/experiments/<name>.toml of the main, preemption and deadline runs."""
LP_EXPERIMENT = "lp"
DL_EXPERIMENTS = ("deadline_201", "deadline_670")
DL_SETS = ("dl201", "dl670")
BOARD_SETS = ("main", *DL_SETS)
MIX_A, MIX_B = "A", "B"
TAU_UNITS = {"bert": (1e3, ".1f"), "yolo": (1e3, ".1f"), "llama": (1, ".3f")}
"""tab:setup-dnns: (factor from s, format) per family, BERT and YOLO in ms, LLaMA in s."""
CODE_FACTS = {
    "setup.bert_seq_tokens": ("src/coexit/board/families/bert.py", "MAX_SEQ_LENGTH"),
    "setup.yolo_img_w_px": ("src/coexit/board/families/yolo.py", "IMG_SIZE"),
    "setup.yolo_img_h_px": ("src/coexit/board/families/yolo.py", "IMG_SIZE"),
}
"""Model input sizes that only the board adapters hold (analysis never imports board, so the file is read as text)."""
UNSOURCED = {
    "setup.plan_push_lead_min": "the push time of the plan code is only in the reflog of the old repository",
}
"""Keys typed by hand in the paper with no source in data or config (candidate DISCREPANCIES rows)."""
NO_SOURCE = "??"
HOUR_S = timedelta(hours=1).total_seconds()


# ------------------------------------------------------------------------------------------- helpers
def _num(key: str, value: float | str, fmt: str, source: str) -> PaperNumber:
    return PaperNumber(key=key, value=value, fmt=fmt, printed=format(value, fmt), source=f"{STEP} {source}")


def _one_shared_value(key: str, values: Sequence[int | float | str], fmt: str, source: str) -> PaperNumber:
    """Return one printed number that stands for several values; their printed strings must agree."""
    printed = {format(v, fmt) for v in values}
    if len(printed) != 1:
        raise ContractError(
            f"{STEP}: {key} prints {sorted(printed)} for {list(values)}, the paper prints one"
        )
    value = values[0] if len(set(values)) == 1 else " / ".join(repr(v) for v in values)
    return PaperNumber(key=key, value=value, fmt=fmt, printed=printed.pop(), source=f"{STEP} {source}")


def _whole_number(x: float, what: str) -> int:
    if not float(x).is_integer():
        raise ContractError(f"{STEP}: {what} = {x!r} is not a whole number")
    return int(x)


def _toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _by_family(mix: Mapping[str, float]) -> dict[str, float]:
    """Return {family: probability} of a mix with one type per family."""
    out = {parse_type_id(tid)[0]: p for tid, p in mix.items()}
    if len(out) != len(mix):
        raise ContractError(f"{STEP}: mix {dict(mix)} has two types of one family")
    return out


def _percentile(columns: Iterable[str], pattern: str) -> int:
    """Return the highest percentile q of the columns that match ``pattern`` (one group: the digits of q)."""
    found = sorted(int(m.group(1)) for c in columns if (m := re.fullmatch(pattern, c)))
    if not found:
        raise ContractError(f"{STEP}: no column matches {pattern!r}")
    return found[-1]


def experiments(root: Path) -> dict[str, Experiment]:
    """Return the resolved config of every experiment of OPEN_EXPERIMENTS.

    Args:
        root: Repository root.

    Raises:
        ContractError: A config layer does not validate, or an experiment is not open.
    """
    base = [_toml(root / rel) for rel in LAYERS]
    out = {}
    for name in OPEN_EXPERIMENTS:
        cfg = resolve([*base, _toml(root / "configs" / "experiments" / f"{name}.toml")])
        if not isinstance(cfg.experiment, OpenExperiment):
            raise ContractError(f"configs/experiments/{name}.toml: expected an open experiment")
        out[name] = cfg
    return out


def frozen_types(root: Path) -> TypeTable:
    """Return the types table that the board runs used (data/frozen/types.json.gz, legacy schema)."""
    with gzip.open(root / "data" / "frozen" / "types.json.gz", "rt", encoding="utf-8") as fh:
        return TypeTable.from_legacy(json.load(fh))


# ------------------------------------------------------------------------------------------- config numbers
def _depth_ratio(cfg: Experiment, fam: str) -> float:
    """Normalized depth of the floor exit: depth(floor) / depth(last exit) (legacy figures.depth_ratio)."""
    return backbone_depth(fam, cfg.families[fam].shallow_exit) / backbone_depth(fam, EXIT_RANGE[fam][1])


def _depth_num(key: str, ratios: Sequence[float]) -> PaperNumber:
    """Return the ratio at two decimals without trailing zeros (legacy figures._depth_text)."""
    n = _one_shared_value(
        key, ratios, ".2f", "configs/defaults.toml families.*.floor_exit + core.request_types.backbone_depth"
    )
    return n.model_copy(update={"printed": n.printed.rstrip("0").rstrip("."), "fmt": ".2f stripped"})


def _model_numbers(cfg: Experiment) -> list[PaperNumber]:
    """Exits, depths, layers and LLaMA tokens of tab:setup-dnns; the shallow depths of model.tex:21."""
    out = []
    for fam, fc in cfg.families.items():
        src = f"configs/defaults.toml families.{fam}"
        for level, ex in (("shallow", fc.shallow_exit), ("final", fc.final_exit)):
            out.append(_num(f"setup.{fam}_exit_{level}", ex, "d", src))
            out.append(
                _num(
                    f"setup.{fam}_depth_{level}",
                    backbone_depth(fam, ex),
                    "d",
                    f"{src} + core.request_types.backbone_depth",
                )
            )
    for fam in ("bert", "llama"):
        layers = backbone_depth(fam, EXIT_RANGE[fam][1])
        out.append(
            _num(
                f"setup.{fam}_n_layers",
                layers,
                "d",
                "core.request_types.backbone_depth of the last exit of EXIT_RANGE",
            )
        )
    llama, src = cfg.families["llama"], "configs/defaults.toml families.llama"
    return [
        *out,
        _num("setup.llama_prompt_tokens", llama.prompt_tokens, "d", f"{src}.prompt_tokens"),
        _num("setup.llama_gen_tokens", llama.tokens, "d", f"{src}.tokens"),
        _num("setup.llama_tokens_after_first", llama.tokens - 1, "d", f"{src}.tokens - 1"),
        _depth_num("model.depth_shallow_bert_llama", [_depth_ratio(cfg, "bert"), _depth_ratio(cfg, "llama")]),
        _depth_num("model.depth_shallow_yolo", [_depth_ratio(cfg, "yolo")]),
    ]


def _run_numbers(cfgs: Mapping[str, Experiment]) -> list[PaperNumber]:
    """Clock, EMC, telemetry rate, request counts, seeds and repeats of the main, preemption and deadline runs."""
    exp = {name: cfg.experiment for name, cfg in cfgs.items()}
    every, cfg = list(exp.values()), cfgs["main"]
    src = "configs/defaults.toml [experiment_defaults.open] + configs/experiments/*.toml"
    dl_reps = [exp[name].reps for name in DL_EXPERIMENTS]
    return [
        _one_shared_value("setup.gpu_mhz", [e.gpu_mhz for e in every], "d", f"{src} gpu_mhz"),
        _one_shared_value("setup.n_requests", [e.n_requests for e in every], "d", f"{src} n_requests"),
        _one_shared_value("setup.n_warmup", [e.n_warmup for e in every], "d", f"{src} n_warmup"),
        _one_shared_value(
            "results_main.n_measured_requests", [e.n_requests - e.n_warmup for e in every], "d", src
        ),
        _one_shared_value("setup.seed_base", [e.seed_base for e in every], "d", f"{src} seed_base"),
        _num("results_main.n_cells", len(exp["main"].cells), "d", "configs/experiments/main.toml cells"),
        _num("setup.n_lp_traces", exp[LP_EXPERIMENT].reps, "d", "configs/experiments/lp.toml reps"),
        _one_shared_value("setup.n_dl_traces", dl_reps, "d", "configs/experiments/deadline_*.toml reps"),
        _one_shared_value(
            "results_rest.dl_n_seeds", dl_reps, "d", "configs/experiments/deadline_*.toml reps"
        ),
        _num(
            "setup.emc_mhz", _whole_number(cfg.device.emc_mhz, "device.emc_mhz"), "d", f"{LAYERS[1]} emc_mhz"
        ),
        _num("setup.board_mem_gb", cfg.device.memory_gb, "d", f"{LAYERS[1]} memory_gb"),
        PaperNumber(
            key="setup.l4t_release",
            value=cfg.device.l4t_release,
            fmt="strip R",
            printed=cfg.device.l4t_release.removeprefix("R"),
            source=f"{LAYERS[1]} l4t_release",
        ),
        _num(
            "setup.telemetry_hz",
            _whole_number(cfg.session.clocks_hz, "session.clocks_hz"),
            "d",
            f"{LAYERS[0]} clocks_hz",
        ),
    ]


def _method_numbers(cfg: Experiment) -> list[PaperNumber]:
    """EdgeServing tau statistic and cap C; the confidence level of the t intervals (core.intervals)."""
    edge = [m for m in cfg.methods.values() if isinstance(m, EdgeServingRule)]
    stats = [_percentile([m.tau_stat], r"p(\d+)") for m in edge]
    level = 100 * math.erf(Z975 / math.sqrt(2))  # two-sided coverage of the quantile that ends the t table
    return [
        _one_shared_value(
            "setup.tau_percentile", stats, "d", "configs/defaults.toml methods.<edgeserving>.tau_stat"
        ),
        _one_shared_value(
            "setup.edgeserving_c",
            [_whole_number(m.C, "C") for m in edge],
            "d",
            "configs/defaults.toml methods.*.C",
        ),
        _num("setup.ci_level_pct", level, ".0f", "core.intervals.Z975 (T975 table, mean_ci)"),
    ]


def _workload_numbers(cfg: Experiment, main: OpenExperiment) -> list[PaperNumber]:
    """Mix probabilities, offered loads and the Gamma CV of the main cells."""
    a, b = _by_family(cfg.mixes[MIX_A]), _by_family(cfg.mixes[MIX_B])
    src_mix, src_cell = "configs/defaults.toml mixes", "configs/experiments/main.toml cells"
    rhos = sorted({c.rho for c in main.cells})
    return [
        _one_shared_value("setup.mix_a_p", list(a.values()), ".1f", f"{src_mix}.{MIX_A}"),
        _one_shared_value("setup.mix_b_p_bert_yolo", [b["bert"], b["yolo"]], ".1f", f"{src_mix}.{MIX_B}"),
        _num("setup.mix_b_p_llama", b["llama"], ".1f", f"{src_mix}.{MIX_B}"),
        _one_shared_value(
            "setup.gamma_cv", [c.cv_a for c in main.cells if c.arrival == "gamma"], ".1f", src_cell
        ),
        *(
            _num(f"setup.rho_{n}", r, ".1f", src_cell)
            for n, r in zip(("low", "mid", "high"), rhos, strict=True)
        ),
    ]


def _deadline_numbers(cfg: Experiment, exp: Mapping[str, Any]) -> list[PaperNumber]:
    """Deadlines of the main runs and the two LLaMA deadlines of the deadline runs with their factors."""
    fam, src = cfg.families, "configs/defaults.toml families.*.deadline_s"
    short = [fam["bert"].deadline_s, fam["yolo"].deadline_s]
    base = fam["llama"].deadline_s
    lo, hi = sorted((exp[name].deadlines_s or {})["llama"] for name in DL_EXPERIMENTS)
    src_dl = "configs/experiments/deadline_*.toml deadlines_s.llama"
    return [
        _one_shared_value("setup.deadline_short_s", short, ".1f", src),
        _one_shared_value("results_rest.deadline_short_ms", [d * 1e3 for d in short], ".0f", src),
        _num("setup.deadline_llama_s", base, ".2f", src),
        _num("setup.deadline_llama_short_s", lo, ".2f", src_dl),
        _num("setup.deadline_llama_long_s", hi, ".2f", src_dl),
        _num("results_rest.dl_short_factor", lo / base, ".1f", f"{src_dl} / families.llama.deadline_s"),
        _num("results_rest.dl_long_factor", hi / base, ".0f", f"{src_dl} / families.llama.deadline_s"),
    ]


# ------------------------------------------------------------------------------------------- types numbers
def _tau_numbers(cfg: Experiment, types: TypeTable, f_mhz: int) -> list[PaperNumber]:
    """Solo tau P95 and mean of the floor and target types (tab:setup-dnns), their sample counts, model.tex:63."""
    specs = {t.type_id: t for t in types.types}
    src = f"data/frozen/types.json.gz tau_s[{f_mhz}]"
    out, counts = [], []
    for fam, (scale, fmt) in TAU_UNITS.items():
        fc = cfg.families[fam]
        for level, ex in (("shallow", fc.shallow_exit), ("final", fc.final_exit)):
            tau = specs[type_id(fam, ex)].tau_s[f_mhz]
            counts.append(len(tau.samples))
            out.append(_num(f"setup.tab_dnns.tau.{fam}.{level}_p95", tau.p95 * scale, fmt, f"{src}.p95"))
            out.append(_num(f"setup.tab_dnns.tau.{fam}.{level}_mean", tau.mean * scale, fmt, f"{src}.mean"))
    llama_floor = specs[type_id("llama", cfg.families["llama"].shallow_exit)].tau_s[f_mhz]
    return [
        *out,
        _num("model.llama_shallow_solo_s", llama_floor.p95, ".2f", f"{src}.p95 of the LLaMA floor type"),
        _num("setup.n_solo_requests_min", min(counts), "d", f"{src}.samples of the six types"),
        _num("setup.n_solo_requests_max", max(counts), "d", f"{src}.samples of the six types"),
    ]


def _rate_numbers(cfg: Experiment, main: OpenExperiment, types: TypeTable, f_mhz: int) -> list[PaperNumber]:
    """Arrival rates per DNN of the mix B cells and the LLaMA share of the mix B solo work (a1_stats Q6)."""
    mix = cfg.mixes[MIX_B]
    p = _by_family(mix)
    workload = {"types": list(mix), "probs": list(mix.values())}
    src = f"core.arrivals.rate_for_load(rho, mixes.{MIX_B}, data/frozen/types.json.gz) x p"
    out, mix_tag = [], MIX_B.lower()
    for rho in sorted({c.rho for c in main.cells if c.mix == MIX_B}):
        rate, rho_tag = rate_for_load(rho, workload, types), f"rho{round(rho * 100):03d}"
        bert_yolo = [rate * p["bert"], rate * p["yolo"]]
        out.append(_one_shared_value(f"setup.rate_{mix_tag}_bert_yolo_{rho_tag}", bert_yolo, ".2f", src))
        out.append(_num(f"setup.rate_{mix_tag}_llama_{rho_tag}", rate * p["llama"], ".2f", src))
    specs = {t.type_id: t for t in types.types}
    work = {parse_type_id(tid)[0]: pr * specs[tid].tau_s[f_mhz].mean for tid, pr in mix.items()}
    share = 100 * work["llama"] / math.fsum(work.values())
    src_share = f"p x types.json tau_s[{f_mhz}].mean of mixes.{MIX_B}"
    return [*out, _num("setup.mix_b_llama_work_share_pct", share, ".0f", src_share)]


# ------------------------------------------------------------------------------------------- board runs
def _kept(root: Path, set_name: str) -> list[dict[str, str]]:
    return [r for r in read_csv(root / DERIVED / set_name / "runs.csv") if int(r["kept"]) == 1]


def _hours(rows: Iterable[Mapping[str, str]]) -> float:
    return math.fsum(float(r["wall_s"]) for r in rows) / HOUR_S


def _board_run_numbers(root: Path, lp_methods: set[str]) -> list[PaperNumber]:
    """Counts, board hours, max Tj and min MemAvailable of the kept main, preemption and deadline runs."""
    main = _kept(root, "main")
    dl = {s: _kept(root, s) for s in DL_SETS}
    lp = [r for r in main if r["method"] in lp_methods]
    rest = [r for r in main if r["method"] not in lp_methods]
    every = main + [r for s in DL_SETS for r in dl[s]]
    src = "outputs/derived/{main,dl201,dl670}/runs.csv kept rows"
    summary = read_csv(root / DERIVED / "main" / "summary.csv")
    return [
        _num("abstract.n_board_runs", len(every), "d", src),
        _num("setup.n_main_runs", len(rest), "d", f"{src}, methods outside {LP_EXPERIMENT}.toml"),
        _num("setup.main_wall_h", _hours(rest), ".1f", f"{src} wall_s"),
        _num("setup.n_lp_runs", len(lp), "d", f"{src}, methods of {LP_EXPERIMENT}.toml"),
        _num("setup.lp_wall_h", _hours(lp), ".1f", f"{src} wall_s"),
        _num("setup.n_dl_runs", sum(len(v) for v in dl.values()), "d", src),
        _one_shared_value(
            "setup.dl_wall_h_per_deadline", [_hours(dl[s]) for s in DL_SETS], ".2f", f"{src} wall_s"
        ),
        _num("setup.max_tj_c", max(float(r["max_tj_c"]) for r in every), ".1f", f"{src} max_tj_c"),
        _num("setup.min_mem_available_mb", min(float(r["min_mem_available_mb"]) for r in every), ".1f", src),
        _num("results_main.p99_percentile", _percentile(summary[0], r"p(\d+)_R_s_mean"), "d", "summary.csv"),
        _num(
            "results_rest.release_delay_percentile", _percentile(main[0], r"p(\d+)_arrival_lag_ms"), "d", src
        ),
    ]


# ------------------------------------------------------------------------------------------- raw runs
def _fit_role(man: Manifest, corun_levels: set[int]) -> bool:
    """True for a co-run train condition or a solo condition at a co-run clock (a3_profiling.py:815-826)."""
    if man.split == "train":
        return True
    return man.split != "heldout" and man.gpu_mhz in corun_levels


def _fit_hours(ctx: BuildContext, corun_levels: set[int]) -> tuple[float, int]:
    """Board hours and count of the kept profiling conditions that fed the M1 fit (a3_profiling Q5b FIT TOTAL)."""
    runs = raw_runs.runs(ctx.cfg, "profiling", ctx.root / "data" / "raw")
    _, acc = profiling.analyze(runs)  # the same screen as the profiling tables
    dropped = {(run_id, cid) for run_id, cid, _ in acc.skipped}
    spans = []
    for run in runs:
        for man in raw_runs.conditions(run):
            if (
                man.mode != "closed"
                or (run.run_id, man.condition_id) in dropped
                or not _fit_role(man, corun_levels)
            ):
                continue
            if man.t_mono_end_ns is None:
                raise ContractError(f"{run.run_id}/{man.condition_id}: kept condition without t_mono_end_ns")
            spans.append((man.t_mono_end_ns - man.t_mono_start_ns) / 1e9)
    return math.fsum(spans) / HOUR_S, len(spans)


def _profiling_numbers(ctx: BuildContext) -> list[PaperNumber]:
    """Co-run sets and clocks of corun.csv; board hours of the M1 fit conditions."""
    corun = read_csv(ctx.root / DERIVED / "profiling" / "corun.csv")
    levels = sorted({int(r["f_mhz"]) for r in corun})
    low, mid, _high = levels
    hours, n = _fit_hours(ctx, set(levels))
    log.info("fit_conditions", extra={"fields": {"step": STEP, "n": n, "hours": hours}})
    src = "outputs/derived/profiling/corun.csv"
    return [
        _num("setup.n_cosets", len({r["A"] for r in corun}), "d", f"{src} distinct A"),
        _num("setup.gpu_mhz_low", low, "d", f"{src} f_mhz"),
        _num("setup.gpu_mhz_mid", mid, "d", f"{src} f_mhz"),
        _num(
            "setup.profiling_wall_h",
            hours,
            ".2f",
            "data/raw profiling manifests, train + solo at co-run clocks",
        ),
    ]


def _versions(ctx: BuildContext) -> dict[str, list[str]]:
    """Return every recorded version per name over the session.json files of the board sets."""
    found: dict[str, list[str]] = {"python": [], "torch": [], "transformers": [], "cuda": []}
    for set_name in BOARD_SETS:
        for run in raw_runs.runs(ctx.cfg, set_name, ctx.root / "data" / "raw"):
            path = run.path / "session.json"
            if not path.is_file():  # session_run3 and session_run3dl_201 have none (PLAN_v1 sec. 3.1)
                continue
            session = json.loads(path.read_text(encoding="utf-8"))
            found["python"].append(session["host"]["python"])
            for server in session["servers"].values():
                for name, version in server["ready"]["versions"].items():
                    if name in found and version is not None:
                        found[name].append(version)
    return found


def _minor_patch(version: str) -> tuple[str, str]:
    """Split "major.minor.patch" into ("major.minor", "patch")."""
    try:
        major, minor, patch = version.split(".")
    except ValueError:
        raise ContractError(f"{STEP}: version {version!r} is not major.minor.patch") from None
    return f"{major}.{minor}", patch


def _version_numbers(ctx: BuildContext) -> list[PaperNumber]:
    """CUDA, Python, PyTorch and Transformers versions of tab:setup-platform; every session must agree."""
    found = _versions(ctx)
    src = "data/raw/<main, dl201, dl670 runs>/session.json"
    out = [
        _one_shared_value("setup.cuda_version", found["cuda"], "s", f"{src} servers.*.ready.versions.cuda")
    ]
    for name in ("python", "torch", "transformers"):
        split = [_minor_patch(v) for v in found[name]]
        out.append(
            _one_shared_value(f"setup.{name}_version_minor", [s[0] for s in split], "s", f"{src} {name}")
        )
        out.append(
            _one_shared_value(f"setup.{name}_version_patch", [s[1] for s in split], "s", f"{src} {name}")
        )
    return out


# ------------------------------------------------------------------------------------------- code, no source
def _code_constant(root: Path, rel: str, name: str) -> int:
    """Return the literal of a top-level ``name = <literal>`` in a source file, read as text (no import)."""
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ContractError(f"{rel}: no top-level assignment {name} = <literal>")


def _code_numbers(root: Path) -> list[PaperNumber]:
    """BERT sequence length and YOLO image size of the board adapters (CODE_FACTS)."""
    return [
        _num(key, _code_constant(root, rel, name), "d", f"{rel} {name}")
        for key, (rel, name) in CODE_FACTS.items()
    ]


def _unsourced_numbers() -> list[PaperNumber]:
    """The keys of UNSOURCED: printed NO_SOURCE, one warning each."""
    out = []
    for key, why in UNSOURCED.items():
        log.warning("no_source", extra={"fields": {"step": STEP, "key": key, "reason": why}})
        out.append(
            PaperNumber(key=key, value="", fmt="none", printed=NO_SOURCE, source=f"{STEP} no source: {why}")
        )
    return out


def run(ctx: BuildContext) -> list[PaperNumber]:
    """Build step numbers_setup: every data and config number of module setup.

    Args:
        ctx: Build context. The step reads configs/, data/frozen/types.json.gz, outputs/derived/{profiling,main,
            dl201,dl670}, the data/raw runs of the sets profiling, main, dl201 and dl670, and two board adapter files.

    Returns:
        One PaperNumber per golden key of module setup (97).

    Raises:
        ContractError: A config does not validate, values that the paper prints as one number disagree, or a
            source has no value.
    """
    cfgs = experiments(ctx.root)
    cfg, exp = cfgs["main"], {name: c.experiment for name, c in cfgs.items()}
    types, f_mhz = frozen_types(ctx.root), exp["main"].gpu_mhz
    return [
        *_model_numbers(cfg),
        *_run_numbers(cfgs),
        *_method_numbers(cfg),
        *_workload_numbers(cfg, exp["main"]),
        *_deadline_numbers(cfg, exp),
        *_tau_numbers(cfg, types, f_mhz),
        *_rate_numbers(cfg, exp["main"], types, f_mhz),
        *_board_run_numbers(ctx.root, set(exp[LP_EXPERIMENT].methods)),
        *_profiling_numbers(ctx),
        *_version_numbers(ctx),
        *_code_numbers(ctx.root),
        *_unsourced_numbers(),
    ]
