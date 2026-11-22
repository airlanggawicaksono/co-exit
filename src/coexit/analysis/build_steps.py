"""Ordered analysis build steps with stamps (PLAN_v1 sec. 2.6-2.7, sec. 5.3; v1.1 A5 and N6).

A step is one function ``run(ctx: BuildContext) -> StepResult`` in a module of coexit.analysis. A numbers step
returns ``list[PaperNumber]`` instead; the frame writes that list to outputs/derived/numbers/<module>.json, the file
the tier-A test reads. Steps run in the order of ``STEPS``. A selection (``build --step a,b``) runs only the named
steps and never their upstream steps: a missing input fails with the command that makes it.

The stamp outputs/derived/stamps/<step>.json holds the sha256 of every input, of the code (the step's ``code``
files, core/, shared/, analysis/{raw_runs,significance,ingest,build_steps}.py and configs/) and of every output. A build skips a step
whose stamp still matches; ``force`` ignores the stamps.

Events go to outputs/derived/build.log.jsonl, overwritten per build: build_start, step_start, step_skip, step_end
(rows in and out, wall s) and build_end. A step logs its own ``warning`` events.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coexit.core.config import AnalysisConfig
from coexit.core.records import PaperNumber
from coexit.shared.files import sha256_file, write_json_atomic
from coexit.shared.logs import start_run_logging, stop_run_logging

log = logging.getLogger(__name__)

DERIVED = "outputs/derived"
LOG_FILE = f"{DERIVED}/build.log.jsonl"
STAMPS = f"{DERIVED}/stamps"
CMD = "python -m coexit.analysis"
_ABSENT = "absent"
_COMMON = (
    "configs",
    "src/coexit/core",
    "src/coexit/shared",
    "src/coexit/analysis/raw_runs.py",
    "src/coexit/analysis/significance.py",
    "src/coexit/analysis/ingest.py",
    "src/coexit/analysis/build_steps.py",
)


class BuildError(RuntimeError):
    """The analysis CLI cannot do what was asked: unknown step, module not built yet, missing input or output."""


@dataclass(frozen=True)
class Step:
    """One build step (PLAN_v1 sec. 2.7).

    Attributes:
        name: Name for ``build --step``.
        entry_point: "module:function" of the step function.
        inputs: "set:<name>" (the data/raw/<run> folders of an analysis set, in set order) or a repo path. A folder
            input must exist; its stamp covers every file under it.
        outputs: Repo paths of the files the step writes. Each must exist after the step.
        code: Repo paths of the source files of the step, its module first.
    """

    name: str
    entry_point: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    code: tuple[str, ...]

    @property
    def module(self) -> str:
        """Dotted module name of the entry_point."""
        return self.entry_point.partition(":")[0]

    @property
    def sets(self) -> tuple[str, ...]:
        """Names of the analysis sets the step reads."""
        return tuple(i.removeprefix("set:") for i in self.inputs if i.startswith("set:"))


@dataclass(frozen=True)
class StepResult:
    """What a step reports for its step_end event (rows_in None = not counted)."""

    rows_in: int | None
    rows_out: int


@dataclass(frozen=True)
class BuildContext:
    """What a step function gets: the repo root, the analysis config and its own Step."""

    root: Path
    cfg: AnalysisConfig
    step: Step

    @property
    def set_name(self) -> str:
        """Return the one analysis set of the step (profiling, board_<set>).

        Raises:
            BuildError: The step reads no set or more than one.
        """
        if len(self.step.sets) != 1:
            raise BuildError(f"step {self.step.name} reads {len(self.step.sets)} analysis sets, not 1")
        return self.step.sets[0]


def _step(
    name: str, module: str, inputs: Sequence[str], outputs: Sequence[str], helpers: Sequence[str] = ()
) -> Step:
    path = "src/coexit/analysis/" + module.replace(".", "/") + ".py"
    return Step(name, f"coexit.analysis.{module}:run", tuple(inputs), tuple(outputs), (path, *helpers))


def _derived(*names: str) -> tuple[str, ...]:
    return tuple(f"{DERIVED}/{n}" for n in names)


def _numbers_out(module: str) -> str:
    return f"{DERIVED}/numbers/{module}.json"


_PROF = f"{DERIVED}/profiling"
_PROF_CSV = tuple(
    f"{_PROF}/{n}.csv" for n in ("corun", "corun_samples", "solo", "solo_samples", "ckpt", "mem")
)
_TYPES = f"{_PROF}/types.json"
_FROZEN = "data/frozen"
_STYLE = "src/coexit/analysis/figures/style.py"
_BOARD_FILES = ("runs", "reps", "summary", "lp")
# numbers module -> inputs (PLAN_v1 sec. 4a, v1.1 A4: raw sets only for the modules that read raw rows).
_NUMBERS: dict[str, tuple[str, ...]] = {
    "slowdown": ("set:profiling", *_derived("profiling"), _FROZEN),
    "capacity": (*_derived("profiling"), _FROZEN),
    "setup": (
        "set:profiling",
        "set:main",
        "set:dl201",
        "set:dl670",
        *_derived("profiling", "main", "dl201", "dl670"),
        _FROZEN,
        "src/coexit/board/families/bert.py",
        "src/coexit/board/families/yolo.py",
    ),
    "main_table": _derived("main"),
    "main_prose": ("set:main", *_derived("main")),
    "requests": ("set:main", _FROZEN),
    "lp": _derived("main"),
    "deadline": ("set:dl201", *_derived("dl201", "dl670")),
    "theta": ("set:main", *_derived("main")),
}
_NUMBERS_EXTRA = {"theta": (f"{DERIVED}/theta/theta_sensitivity.csv",)}
_PROFILING_PY = "src/coexit/analysis/profiling.py"
# Analysis modules a step imports beyond load/stats/ingest (G3 hand-backs), covered by its code stamp.
_NUMBERS_HELPERS = {
    "slowdown": (_PROFILING_PY, "src/coexit/analysis/slowdown_fit.py", "src/coexit/analysis/mlp.py"),
    "setup": (_PROFILING_PY,),
}
# figures module -> (figure names, inputs) (v1.1 minor 9).
_FIGURES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "slowdown": (("fig_slowdown_fit", "fig_slowdown_sets"), (*_derived("profiling"), _FROZEN)),
    "capacity": (("fig_capacity",), _derived("profiling")),
    "main_runs": (("fig_run3_main", "fig_tradeoff"), _derived("main")),
    "lp_case": (("fig_lp_case",), ("set:dl201",)),
    "theta": (("fig_run3_theta",), _derived("theta")),
    "overview": (("fig_coexit_overview",), (_FROZEN,)),
}
_FIGURES_HELPERS = {"slowdown": ("src/coexit/analysis/figures/capacity.py",)}

STEPS: tuple[Step, ...] = (
    _step("profiling", "profiling", ["set:profiling"], _PROF_CSV),
    _step("types", "type_table", _PROF_CSV, [_TYPES]),
    _step(
        "slowdown",
        "slowdown_fit",
        [*_PROF_CSV, _TYPES],
        [f"{_PROF}/{n}" for n in ("slowdown.json", "slowdown_heldout_cells.json", "loco.csv")],
        ["src/coexit/analysis/mlp.py"],
    ),
    *(
        _step(f"board_{s}", "board_runs", [f"set:{s}"], [f"{DERIVED}/{s}/{n}.csv" for n in _BOARD_FILES])
        for s in ("main", "dl201", "dl670")
    ),
    *(
        _step(
            f"numbers_{m}",
            f"numbers.{m}",
            ins,
            [_numbers_out(m), *_NUMBERS_EXTRA.get(m, ())],
            _NUMBERS_HELPERS.get(m, ()),
        )
        for m, ins in _NUMBERS.items()
    ),
    *(
        _step(
            f"figures_{m}",
            f"figures.{m}",
            ins,
            [p for f in figs for p in (f"paper/figs/{f}.pdf", f"outputs/figdata/{f}.csv")],
            [_STYLE, *_FIGURES_HELPERS.get(m, ())],
        )
        for m, (figs, ins) in _FIGURES.items()
    ),
    _step(
        "texout",
        "texout",
        [*_derived("numbers"), "tests/golden/paper_numbers", "src/coexit", "data/raw", _FROZEN],
        ["paper/numbers.tex", "outputs/BUILD.json"],
    ),
)


def select(names: Sequence[str] | None) -> list[Step]:
    """Return the steps to run in build order: every step for None, else only the named ones.

    Raises:
        BuildError: The list is empty or names an unknown step.
    """
    if names is None:
        return list(STEPS)
    known = [s.name for s in STEPS]
    unknown = [n for n in names if n not in known]
    if unknown or not names:
        raise BuildError(
            f"unknown step {', '.join(map(repr, unknown)) or '(none given)'}; steps: {', '.join(known)}"
        )
    return [s for s in STEPS if s.name in names]


def _resolve(steps: Sequence[Step]) -> list[tuple[Step, Callable[[BuildContext], Any]]]:
    missing = [s for s in steps if importlib.util.find_spec(s.module) is None]
    if missing:
        listing = "; ".join(f"{s.name} ({s.code[0]})" for s in missing)
        raise BuildError(f"step module not built yet: {listing}")
    plan = []
    for s in steps:
        fn = getattr(importlib.import_module(s.module), s.entry_point.partition(":")[2], None)
        if not callable(fn):
            raise BuildError(f"step {s.name}: {s.entry_point} is not a function")
        plan.append((s, fn))
    return plan


def _need(rel: str) -> str:
    """Return the conftest.need style message for a missing repo path."""
    makers = [s.name for s in STEPS if any(o == rel or o.startswith(rel + "/") for o in s.outputs)]
    if makers:
        cmd = f"{CMD} build --step {','.join(makers)}"
    elif rel == "data/raw" or rel.startswith("data/raw/legacy_"):
        cmd = f"{CMD} ingest-legacy"
    elif rel.startswith("data/raw/"):
        cmd = f"{CMD} ingest-run runs/{rel.removeprefix('data/raw/')}"
    else:
        cmd = f"git checkout -- {rel}"
    return f"missing {rel}; create it with: {cmd}"


def _rel(root: Path, filename: str) -> str:
    p = Path(filename).resolve()
    return p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)


def _sha_path(root: Path, rel: str) -> str:
    """Return the sha256 of a file, of the sorted (path, sha256) lines of a folder, or "absent"."""
    p = root / rel
    if p.is_file():
        return sha256_file(p)
    if not p.is_dir():
        return _ABSENT
    files = sorted((f.relative_to(p).as_posix(), f) for f in p.rglob("*") if f.is_file())
    text = "".join(f"{name} {sha256_file(f)}\n" for name, f in files if "__pycache__" not in name.split("/"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _shas(root: Path, rels: Sequence[str]) -> list[list[str]]:
    return [[rel, _sha_path(root, rel)] for rel in rels]


def _input_paths(cfg: AnalysisConfig, step: Step) -> list[str]:
    paths: list[str] = []
    for item in step.inputs:
        if not item.startswith("set:"):
            paths.append(item)
        elif (name := item.removeprefix("set:")) in cfg.sets:
            paths += [f"data/raw/{run}" for run in cfg.sets[name].runs]
        else:
            raise BuildError(f"step {step.name}: configs/analysis.toml has no set {name!r}")
    return paths


def _stale(
    root: Path, step: Step, old: dict[str, Any] | None, inputs: list[list[str]], code: list[list[str]]
) -> str | None:
    if old is None:
        return "no stamp"
    if old.get("inputs") != inputs:
        return "inputs changed"
    if old.get("code") != code:
        return "code changed"
    if old.get("outputs") != _shas(root, step.outputs):
        return "outputs changed"
    return None


def _write_numbers(root: Path, step: Step, out: object) -> StepResult:
    if not isinstance(out, list) or not all(isinstance(n, PaperNumber) for n in out):
        raise BuildError(f"step {step.name}: {step.entry_point} must return list[PaperNumber]")
    dup = sorted(k for k, c in Counter(n.key for n in out).items() if c > 1)
    if dup:
        raise BuildError(f"step {step.name}: duplicate keys {dup}")
    write_json_atomic(
        root / _numbers_out(step.module.rpartition(".")[2]), [n.model_dump(mode="json") for n in out]
    )
    return StepResult(rows_in=None, rows_out=len(out))


def _call(root: Path, cfg: AnalysisConfig, step: Step, fn: Callable[[BuildContext], Any]) -> StepResult:
    try:
        out = fn(BuildContext(root=root, cfg=cfg, step=step))
    except FileNotFoundError as err:
        if err.filename is None:
            raise
        raise BuildError(f"step {step.name}: {_need(_rel(root, err.filename))}") from err
    if step.module.startswith("coexit.analysis.numbers."):
        return _write_numbers(root, step, out)
    if not isinstance(out, StepResult):
        raise BuildError(
            f"step {step.name}: {step.entry_point} returned {type(out).__name__}, not StepResult"
        )
    return out


def _run_step(
    root: Path, cfg: AnalysisConfig, step: Step, fn: Callable[[BuildContext], Any], force: bool
) -> bool:
    """Run one step unless its stamp matches; return True when it ran."""
    paths = _input_paths(cfg, step)
    missing = [p for p in paths if not (root / p).exists()]
    if missing:
        raise BuildError(f"step {step.name}: " + "; ".join(_need(p) for p in missing))
    inputs, code = _shas(root, paths), _shas(root, [*step.code, *_COMMON])
    stamp = root / STAMPS / f"{step.name}.json"
    old = json.loads(stamp.read_text(encoding="utf-8")) if stamp.is_file() else None
    reason = "forced" if force else _stale(root, step, old, inputs, code)
    if reason is None:
        log.info("step_skip", extra={"fields": {"step": step.name}})
        return False
    log.info("step_start", extra={"fields": {"step": step.name, "reason": reason}})
    t0 = time.perf_counter()
    result = _call(root, cfg, step, fn)
    wall_s = round(time.perf_counter() - t0, 3)
    absent = [o for o in step.outputs if not (root / o).is_file()]
    if absent:
        raise BuildError(f"step {step.name} did not write: {', '.join(absent)}")
    write_json_atomic(
        stamp, {"step": step.name, "inputs": inputs, "code": code, "outputs": _shas(root, step.outputs)}
    )
    fields = {"step": step.name, "rows_in": result.rows_in, "rows_out": result.rows_out, "wall_s": wall_s}
    log.info("step_end", extra={"fields": fields})
    return True


def build(root: Path, cfg: AnalysisConfig, names: Sequence[str] | None, force: bool) -> None:
    """Run the selected steps in build order; log the events to outputs/derived/build.log.jsonl.

    Args:
        root: Repository root.
        cfg: configs/analysis.toml, validated.
        names: Step names to run (only these, never their upstream steps), or None for every step.
        force: Ignore the stamps and run every selected step.

    Raises:
        BuildError: Unknown step, step module not built yet, missing input or output. The first failure stops.
    """
    plan = _resolve(select(names))
    listener = start_run_logging(root / LOG_FILE, cfg.log_level, mode="w")
    t0, counts, done, error = time.perf_counter(), {"run": 0, "skipped": 0}, False, None
    try:
        log.info("build_start", extra={"fields": {"steps": [s.name for s, _ in plan], "force": force}})
        for step, fn in plan:
            counts["run" if _run_step(root, cfg, step, fn, force) else "skipped"] += 1
        done = True
    except Exception as err:
        error = f"{type(err).__name__}: {err}"
        raise
    finally:
        wall_s = round(time.perf_counter() - t0, 3)
        fields = {"status": "ok" if done else "failed", **counts, "wall_s": wall_s, "error": error}
        log.log(logging.INFO if done else logging.ERROR, "build_end", extra={"fields": fields})
        stop_run_logging(listener)
