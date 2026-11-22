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
- Deadline of a family = experiment.deadlines_s[family] if set, else families.<family>.deadline_s.
- Each server loads the floor and the target exit of its family.

Closed plans: idle conditions at every solo level, then solo conditions per type, level and repeat, then co-run
conditions per cell, level and repeat. Co-run cells are every combination of 2 or more families with one exit
each. Per cell size, round(heldout_frac x count) cells are held out by a numpy default_rng(split_seed)
permutation. A solo condition at heldout_level_mhz has split "solo_heldout_level".

estimated_wall_s = 2 idle windows + per condition (settle_s + run time); open plans round it to 0.1 s.
Pure core module: the laptop CLI (coexit.__main__) reads the files and passes the types and their sha256.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from coexit.core.arrivals import rate_for_load
from coexit.core.config import CellConfig, Experiment, OpenExperiment, ProfileExperiment, SessionConfig
from coexit.core.records import Plan, TypeTable, seal_plan
from coexit.core.request_types import FAMILIES, ContractError, parse_type_id, type_id

ConditionDict = dict[str, Any]


def build_plan(cfg: Experiment, types: TypeTable, types_sha256: str, slowdown_sha256: str | None) -> Plan:
    """Build and seal the plan of an open or a profile experiment.

    Args:
        cfg: The resolved experiment config.
        types: Request types. An open cell gets the arrival rate that offers its rho (core.arrivals.rate_for_load).
        types_sha256: sha256 of the uncompressed types file, written to plan.inputs.
        slowdown_sha256: sha256 of the slowdown file, written to plan.inputs; None = no slowdown file.

    Returns:
        The validated plan with its sha256.

    Raises:
        ContractError: The experiment kind has no plan ("sim"), or the plan breaks a Plan rule.
    """
    exp = cfg.experiment
    if isinstance(exp, OpenExperiment):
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
def _open_body(cfg: Experiment, exp: OpenExperiment, types: TypeTable) -> dict[str, Any]:
    """Return kind, exits, conditions, estimated_wall_s and order_seed of an open plan (plan_run3.py:72-100)."""
    cells = [(cell_id(c), _workload(cfg, c, types)) for c in exp.cells]
    order_seed = exp.seed_base + exp.order_seed_offset
    rng = np.random.Generator(np.random.PCG64(order_seed))
    conds: list[ConditionDict] = []
    for rep in range(exp.reps):
        block = [
            _open_condition(cfg, exp, cid, workload, m, rep) for cid, workload in cells for m in exp.methods
        ]
        conds += [block[i] for i in rng.permutation(len(block))]
    if exp.keep_repeats is not None:
        conds = [c for c in conds if c["repeat"] in exp.keep_repeats]
    used = {parse_type_id(t)[0] for _, workload in cells for t in workload["types"]}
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


def _workload(cfg: Experiment, cell: CellConfig, types: TypeTable) -> dict[str, Any]:
    """Return the workload of a cell: its mix and the rate that offers rho (legacy coexit_pilot.py:412-416)."""
    mix = cfg.mixes[cell.mix]
    workload: dict[str, Any] = {
        "name": f"mix{cell.mix}",
        "types": list(mix),
        "probs": list(mix.values()),
        "rho": cell.rho,
        "arrival": cell.arrival,
        "cv_a": cell.cv_a,
    }
    workload["rate_per_s"] = rate_for_load(cell.rho, workload, types)
    return workload


def _open_condition(
    cfg: Experiment, exp: OpenExperiment, cell: str, workload: dict[str, Any], method: str, rep: int
) -> ConditionDict:
    """Return one open condition: a method on a cell in one repeat."""
    fams = sorted({parse_type_id(t)[0] for t in workload["types"]})
    override = exp.deadlines_s or {}
    return {
        "condition_id": f"{exp.condition_prefix}{cell}_{method}_r{rep}",
        "mode": "open",
        "arm": "pinned",
        "gpu_mhz": exp.gpu_mhz,
        "method": method,
        "method_config": cfg.methods[method].model_dump(mode="json"),
        "workload": workload,
        "deadlines_s": {f: override.get(f, cfg.families[f].deadline_s) for f in fams},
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
