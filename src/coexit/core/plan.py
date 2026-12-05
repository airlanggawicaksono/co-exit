"""Plan builders: one resolved experiment config -> the ordered conditions of one board run (plan.json).

| Experiment | Plan kind | Conditions | Legacy source |
|---|---|---|---|
| OpenExperiment | open | cells x methods x repeats | exp2/model/plan_run3.py (7cd1616; the cell and deadline options of 66e233b) |
| ProfileExperiment | closed | idle, solo and co-run cells | exp2/model/plan_run1.py (131f1f1) |

Open plans:

- Condition id ``<condition_prefix><cell>_<method>_r<repeat>``, cell id see `cell_id`.
- Seed of repeat r = seed_base + r, so every method of a repeat sees the same arrivals (common random numbers).
- Order: block r holds every (cell, method) of repeat r, in cells x methods order. One numpy PCG64(seed_base +
  order_seed_offset) permutes block 0, then block 1, and so on. Blocks run in order. The cell order and the
  method order of the experiment are therefore load-bearing.
- keep_repeats drops the other repeats after the permutation, so a kept condition keeps its place.
- Each server loads the floor and the target exit of its family.
- Rate and deadlines (f = experiment.gpu_mhz, final type of a family = "<family>:<families.<family>.final_exit>"):

| Rule | Rate of a cell | Deadline of a family |
|---|---|---|
| paper (no experiment.run_clock) | rho / sum_j p_j tau_j(f_max).mean | experiment.deadlines_s[family] if set, else families.<family>.deadline_s |
| run clock (experiment.run_clock) | rho / sum_j p_j tau_j(f).mean | deadline_k[family] x tau_s[f].p95 of the final type, not rounded |

Coverage (`check_open_coverage`, before any open plan): M = the types of the cells' mixes plus the final and the
shallow type of each of their families (every method but All-Final can run the shallow exit, and the policies
need its solo time at f), F = their families. One line per problem:

| Rule | Check |
|---|---|
| R1 | f is a co-run level of the types table |
| R2a, R2b | every type of M (mix, final and shallow types) is in the table and has a solo time at f |
| R3 | the slowdown model, when given, is M1 (the runtime loads M1 only) |
| R4 | the slowdown has a beta at exactly f for every family of F (no nearest-level or mean fallback) |

R5 (deadline_k >= 1) is a config rule; R6 (the device of the model files) is checked by the laptop CLI.

Closed plans: idle conditions at every solo level, then solo conditions per type, level and repeat, then co-run
conditions per cell, level and repeat. Co-run cells are every combination of 2 or more families with one exit
each. Per cell size, round(heldout_frac x count) cells are held out by a numpy default_rng(split_seed)
permutation. A solo condition at heldout_level_mhz has split "solo_heldout_level".

estimated_wall_s = 2 idle windows + per condition (settle_s + run time); open plans round it to 0.1 s.
Pure core module: the laptop CLI (coexit.__main__) reads the files (shared.model_files) and passes the types, the
slowdown model and their sha256.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from coexit.core.arrivals import rate_for_load
from coexit.core.config import CellConfig, Experiment, OpenExperiment, ProfileExperiment, SessionConfig
from coexit.core.records import Plan, SlowdownFile, TypeTable, seal_plan
from coexit.core.request_types import FAMILIES, ContractError, parse_type_id, type_id

ConditionDict = dict[str, Any]
OpenCell = tuple[str, dict[str, Any], dict[str, float]]  # (cell id, workload, deadline per family of the mix)
RUNTIME_SLOWDOWN = "M1"  # the only slowdown model the board runtime loads (core.linear_slowdown)


def build_plan(
    cfg: Experiment,
    types: TypeTable,
    types_sha256: str,
    slowdown_sha256: str | None,
    slowdown: SlowdownFile | None = None,
) -> Plan:
    """Build and seal the plan of an open or a profile experiment.

    Args:
        cfg: The resolved experiment config.
        types: Request types. An open cell gets the arrival rate that offers its rho (core.arrivals.rate_for_load).
        types_sha256: sha256 of the uncompressed types file, written to plan.inputs.
        slowdown_sha256: sha256 of the slowdown file, written to plan.inputs; None = no slowdown file.
        slowdown: The slowdown model behind slowdown_sha256, checked by the coverage rules R3 and R4 of an open
            plan; None skips them.

    Returns:
        The validated plan with its sha256.

    Raises:
        ContractError: The experiment kind has no plan ("sim"), an open plan is not covered by the tables
            (`check_open_coverage`), or the plan breaks a Plan rule.
    """
    exp = cfg.experiment
    if isinstance(exp, OpenExperiment):
        check_open_coverage(cfg, types, slowdown)
        body = _open_body(cfg, exp, types)
    elif isinstance(exp, ProfileExperiment):
        body = _closed_body(cfg.session, exp)
    else:
        raise ContractError(f"experiment kind {exp.kind!r} has no plan; it uses config.resolved.json only")
    families = {f: cfg.families[f] for f in body["exits"]}
    code = {f: {"revision": c.revision, "weights_sha256": c.weights_sha256} for f, c in families.items()}
    return seal_plan(
        {
            "name": exp.name,
            "session": cfg.session.model_dump(mode="json"),
            "families": {f: c.model_dump(mode="json") for f, c in families.items()},
            "inputs": {"types_sha256": types_sha256, "slowdown_sha256": slowdown_sha256, "code": code},
            **body,
        }
    )


def cell_id(cell: CellConfig) -> str:
    """Return the id of a cell: "<mix>_<p | g<10 x cv_a>>_rho<100 x rho, 3 digits>" (legacy plan_run3.py:61-64).

    Examples: "A_p_rho060" for (A, poisson, rho 0.6); "B_g20_rho090" for (B, gamma, cv_a 2.0, rho 0.9).
    """
    arrival = "p" if cell.arrival == "poisson" else f"g{_tenths(cell.cv_a)}"
    return f"{cell.mix}_{arrival}_rho{round(cell.rho * 100):03d}"


def _tenths(x: float) -> int:
    """Return x in tenths, rounded to an integer (2.0 -> 20): the one-decimal text of x without its dot."""
    return int(f"{x:.1f}".replace(".", ""))


def _estimated_wall_s(session: SessionConfig, run_s: Iterable[float]) -> float:
    """Return 2 idle windows + the sum of (settle_s + run time) per condition (legacy plan_run3.py:67-69)."""
    return 2 * session.idle_window_s + sum(session.settle_s + s for s in run_s)


# ----------------------------------------------------------------------------------------------- open plans
def check_open_coverage(cfg: Experiment, types: TypeTable, slowdown: SlowdownFile | None) -> None:
    """Check that the tables cover the open experiment at its clock (rules R1-R4 of the module docstring).

    Other experiment kinds pass unchecked.

    Args:
        cfg: The resolved experiment config.
        types: The types table the plan is built against.
        slowdown: The slowdown model of plan.inputs; None skips R3 and R4.

    Raises:
        ContractError: "coverage:" and one line per problem.
    """
    exp = cfg.experiment
    if not isinstance(exp, OpenExperiment):
        return
    f = exp.gpu_mhz
    mix_types = [t for c in exp.cells for t in cfg.mixes[c.mix]]
    fams = sorted({parse_type_id(t)[0] for t in mix_types})
    exits = [(g, e) for g in fams for e in (cfg.families[g].final_exit, cfg.families[g].shallow_exit)]
    wanted = list(dict.fromkeys([*mix_types, *(type_id(g, e) for g, e in exits)]))
    lines = []
    corun = list(types.corun_levels_mhz)
    if f not in corun:
        lines.append(
            f"experiment.gpu_mhz {f} is not a co-run level of the types table; covered levels {corun}"
        )
    specs = {t.type_id: t for t in types.types}
    for tid in wanted:
        spec = specs.get(tid)
        if spec is None:
            lines.append(f"type {tid} is not in the types table (families {sorted(types.families)})")
        elif f not in spec.tau_s:
            lines.append(f"type {tid} has no solo time at {f} MHz (levels {sorted(spec.tau_s)})")
    if slowdown is not None:
        lines += _slowdown_coverage(slowdown, fams, f)
    if lines:
        raise ContractError("coverage:\n  " + "\n  ".join(lines))


def _slowdown_coverage(slowdown: SlowdownFile, fams: Sequence[str], f_mhz: int) -> list[str]:
    """Return the R3 and R4 lines: the model is M1 and has a beta "<family>|<f_mhz>" for every family."""
    lines = []
    if slowdown.name != RUNTIME_SLOWDOWN:
        lines.append(f"slowdown model is {slowdown.name}; the runtime needs {RUNTIME_SLOWDOWN}")
    beta = slowdown.params.get("beta")
    keys = [str(k) for k in beta] if isinstance(beta, Mapping) else []
    for fam in fams:
        if f"{fam}|{f_mhz}" not in keys:
            levels = sorted(int(k.partition("|")[2]) for k in keys if k.partition("|")[0] == fam)
            lines.append(f"slowdown has no beta for {fam} at {f_mhz} MHz (betas at {levels})")
    return lines


def _open_body(cfg: Experiment, exp: OpenExperiment, types: TypeTable) -> dict[str, Any]:
    """Return kind, exits, conditions, estimated_wall_s and order_seed of an open plan (plan_run3.py:72-100)."""
    deadlines = _deadlines(cfg, exp, types)
    cells: list[OpenCell] = []
    for c in exp.cells:
        workload = _workload(cfg, exp, c, types)
        fams = sorted({parse_type_id(t)[0] for t in workload["types"]})
        cells.append((cell_id(c), workload, {f: deadlines[f] for f in fams}))
    order_seed = exp.seed_base + exp.order_seed_offset
    rng = np.random.Generator(np.random.PCG64(order_seed))
    conds: list[ConditionDict] = []
    for rep in range(exp.reps):
        block = [_open_condition(cfg, exp, cell, m, rep) for cell in cells for m in exp.methods]
        conds += [block[i] for i in rng.permutation(len(block))]
    if exp.keep_repeats is not None:
        conds = [c for c in conds if c["repeat"] in exp.keep_repeats]
    used = {parse_type_id(t)[0] for _, workload, _ in cells for t in workload["types"]}
    loaded_exits = {
        f: [cfg.families[f].shallow_exit, cfg.families[f].final_exit] for f in FAMILIES if f in used
    }
    run_s = [c["n_requests"] / c["workload"]["rate_per_s"] for c in conds]
    return {
        "kind": "open",
        "exits": loaded_exits,
        "conditions": conds,
        "estimated_wall_s": round(_estimated_wall_s(cfg.session, run_s), 1),
        "order_seed": order_seed,
    }


def _deadlines(cfg: Experiment, exp: OpenExperiment, types: TypeTable) -> dict[str, float]:
    """Return the relative deadline of every family of the cells' mixes (paper or run-clock rule)."""
    fams = sorted({parse_type_id(t)[0] for c in exp.cells for t in cfg.mixes[c.mix]})
    if exp.run_clock is None:
        override = exp.deadlines_s or {}
        return {f: override.get(f, cfg.families[f].deadline_s) for f in fams}
    k = exp.run_clock.deadline_k
    specs = {t.type_id: t for t in types.types}
    final = {f: specs[type_id(f, cfg.families[f].final_exit)] for f in fams}
    return {f: k[f] * final[f].tau_s[exp.gpu_mhz].p95 for f in fams}


def _workload(cfg: Experiment, exp: OpenExperiment, cell: CellConfig, types: TypeTable) -> dict[str, Any]:
    """Return the workload of a cell: its mix and the rate that offers rho (legacy coexit_pilot.py:412-416).

    The rate uses tau at f_max (paper rule) or at experiment.gpu_mhz (run-clock rule).
    """
    mix = cfg.mixes[cell.mix]
    workload: dict[str, Any] = {
        "name": f"mix{cell.mix}",
        "types": list(mix),
        "probs": list(mix.values()),
        "rho": cell.rho,
        "arrival": cell.arrival,
        "cv_a": cell.cv_a,
    }
    f_mhz = None if exp.run_clock is None else exp.gpu_mhz
    workload["rate_per_s"] = rate_for_load(cell.rho, workload, types, f_mhz)
    return workload


def _open_condition(
    cfg: Experiment, exp: OpenExperiment, cell: OpenCell, method: str, rep: int
) -> ConditionDict:
    """Return one open condition: a method on a cell in one repeat."""
    cid, workload, deadlines = cell
    return {
        "condition_id": f"{exp.condition_prefix}{cid}_{method}_r{rep}",
        "mode": "open",
        "arm": "pinned",
        "gpu_mhz": exp.gpu_mhz,
        "method": method,
        "method_config": cfg.methods[method].model_dump(mode="json"),
        "workload": workload,
        "deadlines_s": dict(deadlines),
        "n_requests": exp.n_requests,
        "n_warmup": exp.n_warmup,
        "seed": exp.seed_base + rep,
        "repeat": rep,
    }


# ----------------------------------------------------------------------------------------------- closed plans
def _closed_body(session: SessionConfig, exp: ProfileExperiment) -> dict[str, Any]:
    """Return kind, exits, conditions and estimated_wall_s of a profiling plan (legacy plan_run1.py:36-68)."""
    exits = {f: list(exp.exits[f]) for f in FAMILIES if exp.exits.get(f)}
    held = exp.heldout_level_mhz
    levels = [*exp.solo_levels_mhz, *([] if held is None else [held])]
    cells = _corun_sets(exits)
    splits = _split_corun_sets(cells, exp.heldout_frac, exp.split_seed)
    reps = range(exp.repeats)
    conds: list[ConditionDict] = [
        {
            "condition_id": f"idle_f{f}",
            "mode": "idle",
            "arm": "pinned",
            "gpu_mhz": f,
            "duration_s": exp.duration_s,
        }
        for f in levels
    ]
    for tid in (type_id(f, e) for f, es in exits.items() for e in es):
        for f in levels:
            split = "solo_heldout_level" if f == held else "solo"
            conds += [
                _closed_condition(exp, f"solo_{tid.replace(':', '-')}_f{f}_r{r}", f, (tid,), split, r)
                for r in reps
            ]
    for i, cell in enumerate(cells, start=1):
        for f in exp.corun_levels_mhz:
            conds += [_closed_condition(exp, f"c{i:03d}_f{f}_r{r}", f, cell, splits[cell], r) for r in reps]
    run_s = [c["duration_s"] for c in conds]
    return {
        "kind": "closed",
        "exits": exits,
        "conditions": conds,
        "estimated_wall_s": _estimated_wall_s(session, run_s),
    }


def _closed_condition(
    exp: ProfileExperiment, cid: str, f_mhz: int, corun_types: Sequence[str], split: str, rep: int
) -> ConditionDict:
    """Return one closed condition: a solo or co-run cell at one GPU level in one repeat."""
    return {
        "condition_id": cid,
        "mode": "closed",
        "arm": "pinned",
        "gpu_mhz": f_mhz,
        "cell": list(corun_types),
        "duration_s": exp.duration_s,
        "n_warmup": exp.n_warmup,
        "split": split,
        "repeat": rep,
    }


def _corun_sets(exits: Mapping[str, Sequence[int]]) -> list[tuple[str, ...]]:
    """Return every co-run cell of 2 or more distinct families, one exit each; order: size, families, exits."""
    fams = list(exits)
    cells = []
    for size in range(2, len(fams) + 1):
        for combo in itertools.combinations(fams, size):
            for pick in itertools.product(*[exits[f] for f in combo]):
                cells.append(tuple(type_id(f, e) for f, e in zip(combo, pick, strict=True)))
    return cells


def _split_corun_sets(
    cells: Sequence[tuple[str, ...]], heldout_frac: float, seed: int
) -> dict[tuple[str, ...], str]:
    """Return {cell: "train" | "heldout"}: per cell size, round(heldout_frac x count) cells are held out."""
    rng = np.random.default_rng(seed)
    out = {}
    for size in sorted({len(c) for c in cells}):
        group = [c for c in cells if len(c) == size]
        held = {int(i) for i in rng.permutation(len(group))[: round(heldout_frac * len(group))]}
        out.update({c: "heldout" if i in held else "train" for i, c in enumerate(group)})
    return out
