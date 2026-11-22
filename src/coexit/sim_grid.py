"""Simulator grid runner: run one resolved sim config, write reps.csv, summary.csv and meta.json (resumable).

    python -m coexit.sim_grid <dir>/config.resolved.json --out OUT        exit 0 ok, 2 contract or input error

The laptop CLI writes the config (``python -m coexit plan configs/experiments/sim_pilot.toml --out <dir>``). This
module reads that JSON file only, never TOML, so it runs on the board under Python 3.10. It imports core and shared.

```
config.resolved.json + data/frozen --> per (scale, cell, rep, method): simulate --> run_metrics --> reps.csv (append)
                                                                    complete runs of reps.csv --> summary.csv
```

| Item | Rule (legacy exp2/model/coexit_pilot.py of build dfb57f0, :138-546) |
|---|---|
| Grid | deadline_scales x cells x reps x methods, in this loop order. Cells: every mix (poisson, cv_a 1.0) at every rho, then gamma_mix (gamma, cv_a gamma_cv) at every gamma rho |
| Arrivals | rate = arrivals.rate_for_load(rho, mix, types). Rep r: arrivals.schedule(workload, n, seed + r) and deadline = families.<f>.deadline_s x scale; one schedule per (scale, cell, rep), shared by every method |
| Simulation | core.simulator.simulate with seed + r. The policies predict with M1; the truth is M1 or the measured cells (MeasuredSlowdown with the M1 fallback) |
| reps.csv | core.metrics.REPS_COLS: one row per family of the mix, then one "all" row, cells through shared.files.fmt_repr; flushed after every simulation |
| summary.csv | core.metrics.summarize over the complete runs, written at the end |
| meta.json | config and input sha256, the config, git, host, warnings, counts, start, end, wall_s; written at the start and at the end |
| log.jsonl | events run_start, warning, sim_end (one per simulation), run_end, error (shared.logs) |
| Resume | a run whose "all" row is complete is skipped; the rows of an unfinished run are dropped; OUT with runs of another config or other inputs exits 2 |

Inputs: data/frozen/types.json.gz and data/frozen/slowdown.json (M1) of this repository. Truth "cells" adds
<cells_dir>/corun.csv and corun_samples.csv (each may be stored as .gz); cells_dir is relative to the repository
root. Methods with limited preemption are refused (the board alone pauses LLaMA). A warning (log and meta.json, the
run goes on) names every shallow exit whose solo p95 at f_mhz is above its deadline.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import itertools
import json
import logging
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from coexit.core.arrivals import queued_requests, rate_for_load, schedule
from coexit.core.config import Experiment, SimExperiment, config_sha256, validate
from coexit.core.linear_slowdown import LinearSlowdownModel
from coexit.core.measured_slowdown import MeasuredSlowdown
from coexit.core.metrics import KEY_COLS, REPS_COLS, SUMMARY_COLS, complete_runs, run_metrics, summarize
from coexit.core.policies import make_policy
from coexit.core.records import SlowdownFile, TypeTable, Workload
from coexit.core.request_types import ContractError, parse_type_id, type_id
from coexit.core.scheduler_types import QueuedReq
from coexit.core.simulator import SimulatedBoard, simulate
from coexit.shared.files import fmt_repr, read_csv, sha256_content, write_csv_atomic, write_json_atomic
from coexit.shared.logs import start_run_logging, stop_run_logging
from coexit.shared.provenance import git_info, host_info

ROOT = Path(__file__).resolve().parents[2]
TYPES = ROOT / "data" / "frozen" / "types.json.gz"  # legacy exp2.types/1, read through TypeTable.from_legacy
SLOWDOWN = ROOT / "data" / "frozen" / "slowdown.json"  # the M1 model of the board runs
MEASURED_CORUN_FILES = ("corun.csv", "corun_samples.csv")  # measured co-run cells (truth "cells")
log = logging.getLogger("coexit.sim_grid")  # not __name__: "python -m" runs it as __main__

GridCell = tuple[str, str, float, float]  # mix, arrival, cv_a, rho
Row = dict[str, Any]


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _families(type_ids: Iterable[str]) -> list[str]:
    """Return the families of the type ids in first-seen order (the row order of reps.csv)."""
    return list(dict.fromkeys(parse_type_id(t)[0] for t in type_ids))


def _run_key(row: Row) -> tuple[str, ...]:
    """Return the run key of a row as reps.csv writes it (core.metrics.KEY_COLS, text cells)."""
    return tuple(fmt_repr(row[c]) for c in KEY_COLS)


def _sim_experiment(cfg: Experiment) -> SimExperiment:
    """Return the sim experiment of cfg after the rules the config models do not hold."""
    exp = cfg.experiment
    if not isinstance(exp, SimExperiment):
        raise ContractError(f"sim_grid: experiment.kind must be 'sim', got {exp.kind!r}")
    if exp.n_warmup >= exp.n_requests:
        raise ContractError("sim_grid: experiment.n_warmup must be < experiment.n_requests")
    lp = [m for m in exp.methods if getattr(cfg.methods[m], "limited_preemption", False)]
    if lp:
        raise ContractError(f"sim_grid: {lp} pause LLaMA at token boundaries; only the board runs them")
    return exp


def _cells(exp: SimExperiment) -> list[GridCell]:
    """Return the cells in run order: every mix with poisson arrivals, then gamma_mix with gamma arrivals."""
    out = [(mix, "poisson", 1.0, rho) for mix in exp.mixes for rho in exp.rhos]
    return out + [(exp.gamma_mix, "gamma", exp.gamma_cv, rho) for rho in exp.gamma_rhos]


def _cell_file(folder: Path, name: str) -> Path:
    """Return folder/name, or folder/name.gz when only the gzipped copy exists (data/frozen stores it so)."""
    path = folder / name
    return path if path.exists() else folder / f"{name}.gz"


def _load(exp: SimExperiment) -> tuple[TypeTable, LinearSlowdownModel, SimulatedBoard, dict[str, str]]:
    """Read the frozen types and M1 and build the truth; return them and the sha256 of every input file."""
    with gzip.open(TYPES, "rt", encoding="utf-8") as fh:
        table = TypeTable.from_legacy(json.load(fh))
    with open(SLOWDOWN, encoding="utf-8") as fh:
        slowdown_model = LinearSlowdownModel.from_file(SlowdownFile.from_legacy(json.load(fh)))
    hashes = {"types": sha256_content(TYPES), "slowdown": sha256_content(SLOWDOWN)}
    truth: LinearSlowdownModel | MeasuredSlowdown = slowdown_model
    if exp.truth == "cells":
        corun, samples = (_cell_file(ROOT / str(exp.cells_dir), name) for name in MEASURED_CORUN_FILES)
        truth = MeasuredSlowdown.from_rows(read_csv(corun), read_csv(samples), slowdown_model)
        files = zip(MEASURED_CORUN_FILES, (corun, samples), strict=True)
        hashes.update({f"cells/{name}": sha256_content(path) for name, path in files})
    return (
        table,
        slowdown_model,
        SimulatedBoard(table.type_infos(), truth, exp.f_mhz, exp.sample_slowdown),
        hashes,
    )


def _workload(cfg: Experiment, cell: GridCell, table: TypeTable) -> Workload:
    mix, arrival, cv_a, rho = cell
    probs = cfg.mixes[mix]
    wl = {"name": f"mix{mix}", "types": list(probs), "probs": list(probs.values()), "rho": rho}
    wl.update(arrival=arrival, cv_a=cv_a, rate_per_s=rate_for_load(rho, wl, table))
    return validate(Workload, wl, f"workload of mix {mix}")


def _shallow_exit_warnings(cfg: Experiment, exp: SimExperiment, table: TypeTable) -> list[str]:
    """Return one line per (family, scale) whose shallow exit misses its deadline even alone (solo p95)."""
    specs = {t.type_id: t for t in table.types}
    fams = sorted({fam for cell in _cells(exp) for fam in _families(cfg.mixes[cell[0]])})
    out = []
    for fam, scale in itertools.product(fams, exp.deadline_scales):
        tid = type_id(fam, cfg.families[fam].shallow_exit)
        p95, dl = specs[tid].tau_s[exp.f_mhz].p95, cfg.families[fam].deadline_s * scale
        if p95 > dl:
            out.append(
                f"solo p95 of {tid} at {exp.f_mhz} MHz is {p95:.4f} s > deadline {dl:.4f} s (scale {scale})"
            )
    return out


def _read_reps(path: Path) -> tuple[list[dict[str, str]], set[tuple[str, ...]], bool]:
    """Return (rows of the complete runs, their keys, clean); clean is False when the file must be rewritten.

    Lines of the wrong width are dropped. A file without a final newline is not clean (legacy :274-289).
    """
    if not path.exists() or path.stat().st_size == 0:
        return [], set(), True
    with open(path, newline="", encoding="utf-8") as fh:
        text = fh.read()
    lines = text.splitlines()
    if tuple(next(csv.reader(lines[:1]), ())) != REPS_COLS:
        raise ContractError(f"{path}: header differs from coexit.core.metrics.REPS_COLS")
    data = [ln for ln in lines[1:] if ln]
    rows = [dict(zip(REPS_COLS, r, strict=True)) for r in csv.reader(data) if len(r) == len(REPS_COLS)]
    kept, done = complete_runs(rows)
    return kept, done, len(kept) == len(data) and text.endswith("\n")


def _check_resume(meta_path: Path, want: Mapping[str, Any], done: set[tuple[str, ...]]) -> None:
    """Refuse to add runs to OUT when its finished runs used another config or other inputs."""
    if not done or not meta_path.exists():
        return
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    diff = sorted(k for k in want if old.get(k) != want[k])
    if diff:
        raise ContractError(f"{meta_path.parent} holds runs with another {', '.join(diff)}; use a new --out")


class _SimGrid:
    """The simulations of one sim config in run order, with the inputs they share."""

    def __init__(
        self,
        cfg: Experiment,
        exp: SimExperiment,
        table: TypeTable,
        slowdown_model: LinearSlowdownModel,
        system: SimulatedBoard,
    ) -> None:
        self.cfg, self.exp, self.slowdown_model, self.system = cfg, exp, slowdown_model, system
        self.cells = [(cell, _workload(cfg, cell, table)) for cell in _cells(exp)]
        self.total = len(exp.deadline_scales) * len(self.cells) * exp.reps * len(exp.methods)

    def run(self, fh: TextIO, done: set[tuple[str, ...]]) -> int:
        """Append the rows of every simulation whose key is not in done; return the number of simulations run."""
        writer, exp, k, n_run = csv.writer(fh, lineterminator="\n"), self.exp, 0, 0
        for scale, (cell, wl), rep in itertools.product(exp.deadline_scales, self.cells, range(exp.reps)):
            dl = {fam: f.deadline_s * scale for fam, f in self.cfg.families.items()}
            base = dict(zip(("mix", "arrival", "cv_a", "rho"), cell, strict=True), rate_per_s=wl.rate_per_s)
            base.update(deadline_scale=scale, rep=rep, seed=exp.seed + rep)
            todo = [m for m in exp.methods if _run_key({**base, "method": m}) not in done]
            k += len(exp.methods) - len(todo)
            reqs = queued_requests(dl, schedule(wl, exp.n_requests, base["seed"]), 0) if todo else []
            for method in todo:
                k += 1
                rows, wall = self._simulate_cell({**base, "method": method}, wl, reqs, dl)
                writer.writerows([fmt_repr(row[c]) for c in REPS_COLS] for row in rows)
                fh.flush()
                n_run += 1
                fields = {"k": k, "total": self.total, "method": method, **base, "wall_s": wall}
                log.info("sim_end", extra={"fields": fields})
        return n_run

    def _simulate_cell(
        self, base: Row, wl: Workload, reqs: Sequence[QueuedReq], dl: Mapping[str, float]
    ) -> tuple[list[Row], float]:
        """Simulate one run; return its reps rows (one per family, then "all") and the simulation wall time."""
        policy = make_policy(
            base["method"],
            self.cfg.methods[base["method"]],
            self.system.types,
            self.slowdown_model,
            self.cfg.families,
        )
        t0 = time.perf_counter()
        trace = simulate(reqs, policy, self.system, base["seed"])
        wall = time.perf_counter() - t0
        floors = {fam: self.cfg.families[fam].shallow_exit for fam in _families(wl.types)}
        blocks = run_metrics(trace, self.exp.n_warmup, floors)
        rows = [
            dict(base, sim_runtime_s=wall, family=fam, deadline_s=None if fam == "all" else dl[fam], **block)
            for fam, block in blocks.items()
        ]
        return rows, wall


def run(cfg: Experiment, out: Path) -> dict[str, Any]:
    """Run the grid of a sim config into out (resume when out holds runs of it); return the final meta.json.

    Raises:
        ContractError: Not a sim config, n_warmup >= n_requests, a limited-preemption method, a reps.csv with
            another header, or out holds finished runs of another config or other inputs.
    """
    exp = _sim_experiment(cfg)
    t_start, start = time.perf_counter(), _now()
    table, slowdown_model, system, hashes = _load(exp)
    reps_path, meta_path = out / "reps.csv", out / "meta.json"
    rows, done, clean = _read_reps(reps_path)
    want = {"config_sha256": config_sha256(cfg), "inputs_sha256": hashes}
    _check_resume(meta_path, want, done)
    if not clean:
        write_csv_atomic(reps_path, REPS_COLS, rows, fmt_repr)
    grid, warnings = (
        _SimGrid(cfg, exp, table, slowdown_model, system),
        _shallow_exit_warnings(cfg, exp, table),
    )
    meta = {**want, "config": cfg.model_dump(mode="json"), "git": git_info(ROOT).model_dump(mode="json")}
    meta.update(host=host_info().model_dump(mode="json"), warnings=warnings, n_sims_total=grid.total)
    meta.update(n_sims_run=0, n_sims_skipped=0, start=start, end=None, wall_s=None)
    write_json_atomic(meta_path, meta)
    log.info(
        "run_start", extra={"fields": {"out": str(out), "n_sims_total": grid.total, "n_done": len(done)}}
    )
    for msg in warnings:
        log.warning("warning", extra={"fields": {"msg": msg}})
    new_file = not reps_path.exists() or reps_path.stat().st_size == 0
    with open(reps_path, "a", newline="", encoding="utf-8") as fh:
        if new_file:
            csv.writer(fh, lineterminator="\n").writerow(REPS_COLS)
        n_run = grid.run(fh, done)
    write_csv_atomic(out / "summary.csv", SUMMARY_COLS, summarize(_read_reps(reps_path)[0]), fmt_repr)
    meta.update(n_sims_run=n_run, n_sims_skipped=grid.total - n_run, end=_now())
    meta["wall_s"] = time.perf_counter() - t_start
    write_json_atomic(meta_path, meta)
    log.info("run_end", extra={"fields": {"n_sims_run": n_run, "wall_s": meta["wall_s"]}})
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; return the exit code (0 ok, 2 unreadable file, contract violation or failed simulation)."""
    ap = argparse.ArgumentParser(
        prog="python -m coexit.sim_grid", description="Run the simulator grid of a config."
    )
    ap.add_argument(
        "config", type=Path, help="config.resolved.json of a sim experiment (python -m coexit plan)"
    )
    ap.add_argument("--out", type=Path, required=True, help="output directory; a rerun resumes it")
    args = ap.parse_args(argv)
    try:
        cfg = validate(Experiment, json.loads(args.config.read_text(encoding="utf-8")), str(args.config))
        listener = start_run_logging(args.out / "log.jsonl", cfg.log_level, "a")
    except (OSError, ValueError) as exc:  # ValueError covers ContractError and invalid JSON
        print(f"coexit.sim_grid: {exc}", file=sys.stderr)
        return 2
    try:
        run(cfg, args.out)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        log.exception("error", extra={"fields": {"error": f"{type(exc).__name__}: {exc}"}})
        return 2
    finally:
        stop_run_logging(listener)
    return 0


if __name__ == "__main__":
    sys.exit(main())
