"""Model sets: the timing tables of one device, power mode and family set, built from new profiling runs.

PLAN_v1 A7, A8. The paper tables (data/frozen) stay as they are; every new slice (Orin Nano 15W and 25W, other
clocks, the vision families) gets its own folder data/models/<set_id>, which the laptop plan CLI and the board
session read when an experiment names it (models = "<set_id>").

```
data/raw_ext/<run_id> (ingest-run imports, in --runs order)
    --profiling.analyze--> <work>/{corun,corun_samples,solo,solo_samples,ckpt,mem}.csv
    --type_table.build_types--> types.json.gz (coexit.types/1)
    --M1 fit on the train co-run rows (slowdown_fit.LinearSlowdownFit)--> slowdown.json
    --config.resolved.json [device] of every run (must agree)--> device.json
    --coverage: tau and beta of every family at every co-run level--> a gap writes nothing into data/models
    --> SOURCES.toml; with --loco also loco_selection.json (slowdown_fit.fit_select)
```

| File | Content |
|---|---|
| types.json.gz | the TypeTable of the profiling CSVs, gzip mtime 0 |
| slowdown.json | SlowdownFile name "M1", selection null (the runtime needs M1), one beta per family and level, residuals vs M1, heldout_mape {"M1": x} or {} without held-out cells |
| device.json | exactly name, power_mode_id, power_mode_name, emc_mhz of the runs' config.resolved.json |
| SOURCES.toml | model_set, runs, raw_dir, runtime_slowdown "M1", loco ("not run" or "loco_selection.json"), [sha256] of the model files (types.json.gz: content) and the six CSVs |
| loco_selection.json | only with --loco: method, loco_mdape, selected and heldout_mape of the LOCO selection over M0-M4 |

| Rule | Check |
|---|---|
| runs | every run is an ingest-run import (run.json); all runs have the same device |
| coverage | a kept solo and co-run condition exist; the highest solo level is a co-run level; every type (also every type of the plan.json exits) has a solo time and every family a beta at every co-run level (no nearest level, no mean default); every family keeps a train cell of every co-run size the plan holds at each level |
| output | an existing set folder must hold only the same files with the same content (a rerun is a no-op) |
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coexit.analysis import profiling, slowdown_fit
from coexit.analysis.ingest import _write_once
from coexit.analysis.raw_runs import RunRef
from coexit.analysis.run_summary import run_refs
from coexit.analysis.type_table import build_types
from coexit.core.config import validate
from coexit.core.records import SlowdownFile, TypeTable
from coexit.core.request_types import ContractError, parse_type_id, type_id
from coexit.shared.files import fmt_12g, sha256_content, sha256_file, write_csv_atomic
from coexit.shared.model_files import DEVICE_KEYS, DEVICE_NAME, SLOWDOWN_NAME, TYPES_NAME

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
# The set file names and DEVICE_KEYS (the device fields the laptop plan CLI compares) come from
# coexit.shared.model_files, the reader of the set.
SOURCES_NAME, LOCO_NAME = "SOURCES.toml", "loco_selection.json"
RUNTIME_SLOWDOWN = "M1"
"""The slowdown model the runtime loads (core.linear_slowdown); the set file always holds it."""
LOCO_MIN_CELLS = 2
"""Leave-one-cell-out fits every model without one train cell, so it needs a second cell to fit on."""
Row = dict[str, Any]


# ------------------------------------------------------------------------------------------- slowdown
def m1_slowdown_file(corun_rows: Sequence[Mapping[str, Any]], types: TypeTable) -> SlowdownFile:
    """Return the runtime slowdown file: M1 fitted on the train rows of corun.csv, no selection record.

    The fit, the held-out MAPE and the fit-row hash are those of slowdown_fit.fit_select for M1; the residuals
    are s / M1 prediction per "<family>|<co-run size>" over the train rows.

    Args:
        corun_rows: corun.csv rows as read by profiling.read_table (split "heldout" rows are only reported).
        types: The TypeTable of the same profiling CSVs.

    Raises:
        ContractError: The file breaks a SlowdownFile rule.
    """
    train = [r for r in corun_rows if r.get("split") != "heldout"]
    held = [r for r in corun_rows if r.get("split") == "heldout"]
    fit_rows = slowdown_fit._rows(train)
    m1 = slowdown_fit.LinearSlowdownFit(types, slowdown_fit.SEED).fit(fit_rows)
    heldout_mape, _ = slowdown_fit._heldout({RUNTIME_SLOWDOWN: m1}, held)
    residuals: dict[str, list[float]] = {}
    for tid, fam, group, f, s in fit_rows:
        if len(group) > 1:
            residuals.setdefault(f"{fam}|{len(group)}", []).append(s / m1.predict(tid, group, f))
    sd = {
        "name": RUNTIME_SLOWDOWN, "params": m1.params, "residuals": residuals, "heldout_mape": heldout_mape,
        "fit_rows_sha256": slowdown_fit._fit_rows_sha256(fit_rows), "selection": None,
    }  # fmt: skip
    return validate(SlowdownFile, sd, SLOWDOWN_NAME)


def loco_record(fitted: SlowdownFile) -> dict[str, Any]:
    """Return the loco_selection.json record of a fit_select result (which may select a model other than M1).

    Raises:
        ContractError: The file has no selection record.
    """
    sel = fitted.selection
    if sel is None:
        raise ContractError(f"slowdown model {fitted.name} has no LOCO selection record")
    return {
        "method": sel.method, "loco_mdape": dict(sel.loco_mdape), "selected": sel.selected,
        "heldout_mape": dict(fitted.heldout_mape),
    }  # fmt: skip


# ------------------------------------------------------------------------------------------- coverage
def coverage_problems(types: TypeTable, slowdown: SlowdownFile) -> list[str]:
    """Return one line per gap: a family without a beta, or a type without a solo time, at a co-run level."""
    beta = slowdown.params.get("beta", {})
    out = [
        f"coverage: type {t.type_id} has no solo time at {f} MHz"
        for t in types.types
        for f in types.corun_levels_mhz
        if f not in t.tau_s
    ]
    return out + [
        f"coverage: no beta for {fam} at {f} MHz"
        for fam in sorted(types.families)
        for f in types.corun_levels_mhz
        if f"{fam}|{f}" not in beta
    ]


def _planned_coverage(refs: Sequence[RunRef]) -> tuple[list[str], dict[tuple[str, int, int], set[str]]]:
    """Return (the planned types, the planned train cells) of the plan.json of the runs.

    The types are every DNN times each of its exits; the cells are {(family, level, co-run size): the train
    cells "<type>|<type>..." that hold the family}.
    """
    types: dict[str, None] = {}
    cells: dict[tuple[str, int, int], set[str]] = {}
    for ref in refs:
        plan = json.loads((ref.path / "plan.json").read_text(encoding="utf-8"))
        types.update((type_id(fam, ex), None) for fam, exits in plan["exits"].items() for ex in exits)
        for c in plan["conditions"]:
            if c.get("split") == "train":
                for fam in {parse_type_id(t)[0] for t in c["cell"]}:
                    cells.setdefault((fam, c["gpu_mhz"], len(c["cell"])), set()).add("|".join(c["cell"]))
    return list(types), cells


def _table_gaps(
    tables: Mapping[str, Sequence[Row]],
    run_ids: Sequence[str],
    planned: tuple[Sequence[str], Mapping[tuple[str, int, int], set[str]]],
) -> list[str]:
    """Return the gaps that keep a model set from being built (one line each).

    The gaps: no solo or co-run row, f_max not a co-run level, a type (of the solo rows or of the plan) without
    a solo time at a co-run level, every planned train cell of one co-run size of a family at a level skipped.
    """
    solo_levels = {(r["type_id"], r["f_mhz"]) for r in tables["solo"]}
    if not solo_levels:
        return [f"coverage: no kept solo condition in the runs {list(run_ids)}"]
    corun_levels = sorted({r["f_mhz"] for r in tables["corun"]})
    if not corun_levels:
        return [f"coverage: no kept co-run condition in the runs {list(run_ids)}; no beta can be fitted"]
    f_max = max(f for _, f in solo_levels)
    out = (
        []
        if f_max in corun_levels
        else [f"coverage: the highest solo level {f_max} MHz is not a co-run level {corun_levels}"]
    )
    planned_types, planned_cells = planned
    kept = {
        (r["family"], r["f_mhz"], len(r["A"].split("|"))) for r in tables["corun"] if r["split"] == "train"
    }
    return (
        out
        + [
            f"coverage: type {tid} has no solo time at {f} MHz"
            for tid in dict.fromkeys([*(r["type_id"] for r in tables["solo"]), *planned_types])
            for f in corun_levels
            if (tid, f) not in solo_levels
        ]
        + [
            f"coverage: {fam} at {f} MHz has no kept train cell of {size} DNNs "
            f"(the plan holds {len(cells)}, none was kept)"
            for (fam, f, size), cells in sorted(planned_cells.items())
            if (fam, f, size) not in kept
        ]
    )


# ------------------------------------------------------------------------------------------- inputs
def _device(refs: Sequence[RunRef]) -> tuple[dict[str, Any] | None, list[str]]:
    """Return (the DEVICE_KEYS of the runs' config.resolved.json, problems); the runs must agree."""
    devices = {}
    for ref in refs:
        cfg = json.loads((ref.path / "config.resolved.json").read_text(encoding="utf-8"))
        devices[ref.run_id] = {k: cfg["device"][k] for k in DEVICE_KEYS}
    first = next(iter(devices.values()))
    if all(d == first for d in devices.values()):
        return first, []
    return None, [f"device: the runs disagree on the device: {devices}"]


def _profile(
    refs: Sequence[RunRef], work_dir: Path
) -> tuple[dict[str, list[Row]], list[tuple[str, str, str]]]:
    """Write the six profiling CSVs of the runs into work_dir; return their rows as read back and the skips.

    The skips are the skipped conditions (run, condition id, reason) of profiling.analyze.
    """
    tables, acc = profiling.analyze(refs)
    for run_id, cid, why in acc.skipped:
        log.info("condition_skip", extra={"fields": {"run": run_id, "condition_id": cid, "reason": why}})
    for kind, cols in profiling.COLUMNS.items():
        write_csv_atomic(work_dir / f"{kind}.csv", cols, tables[kind], fmt_12g)
    return {kind: profiling.read_table(work_dir / f"{kind}.csv") for kind in profiling.COLUMNS}, acc.skipped


def _json_bytes(obj: object) -> bytes:
    """Return the bytes of shared.files.write_json_atomic: indent 2, no NaN, one final newline."""
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _rel(path: Path) -> str:
    """Return path relative to the repository when it lies inside it, else as given (forward slashes)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _sources(set_id: str, refs: Sequence[RunRef], raw_dir: Path, sha: Mapping[str, str], loco: bool) -> bytes:
    """Return SOURCES.toml: the runs, the raw folder, the runtime model and the sha256 of the files."""
    lines = [
        f"model_set = {json.dumps(set_id)}",
        f"runs = {json.dumps([r.run_id for r in refs])}",
        f"raw_dir = {json.dumps(_rel(raw_dir))}",
        f"runtime_slowdown = {json.dumps(RUNTIME_SLOWDOWN)}",
        f"loco = {json.dumps(LOCO_NAME if loco else 'not run')}",
        "",
        "[sha256]",
        *(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in sha.items()),
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


# ------------------------------------------------------------------------------------------- output
def _check_out(out_dir: Path, payloads: Mapping[str, bytes]) -> None:
    """Refuse an existing out_dir that holds another file, or one of the files with other content.

    Raises:
        ContractError: out_dir is a file, or holds other content.
    """
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise ContractError(f"{out_dir}: exists and is not a folder")
    stored = {p.relative_to(out_dir).as_posix(): p for p in out_dir.rglob("*") if p.is_file()}
    extra = sorted(set(stored) - set(payloads))
    differ = sorted(
        n
        for n, p in stored.items()
        if n in payloads and sha256_content(p) != hashlib.sha256(payloads[n]).hexdigest()
    )
    if extra or differ:
        raise ContractError(
            f"{out_dir}: holds other content (other files {extra}, changed files {differ}); "
            "a model set is written once: choose a new set id or remove the folder"
        )


def _payloads(
    set_id: str, refs: Sequence[RunRef], raw_dir: Path, work_dir: Path, built: Mapping[str, Any], loco: bool
) -> dict[str, bytes]:
    """Return {file name: content bytes (types.json.gz uncompressed)} of the model set folder."""
    out = {
        TYPES_NAME: _json_bytes(built["types"].model_dump(mode="json")),
        SLOWDOWN_NAME: _json_bytes(built["slowdown"].model_dump(mode="json")),
        DEVICE_NAME: _json_bytes(built["device"]),
    }
    sha = {name: hashlib.sha256(data).hexdigest() for name, data in out.items()}
    sha |= {f"profiling/{k}.csv": sha256_file(work_dir / f"{k}.csv") for k in profiling.COLUMNS}
    if loco:
        out[LOCO_NAME] = _json_bytes(built["loco"])
    out[SOURCES_NAME] = _sources(set_id, refs, raw_dir, sha, loco)
    return out


def build_model_set(
    set_id: str, run_ids: Sequence[str], raw_dir: Path, out_dir: Path, work_dir: Path, loco: bool
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Build the model set set_id from imported profiling runs; return (problems, skipped conditions).

    No problem means the set was written.

    Args:
        set_id: Name of the set, <board>_<mode>_<families>, e.g. orin_nano_15w_paper.
        run_ids: Imported runs below raw_dir, in order (repeats of later runs follow those of earlier ones).
        raw_dir: Folder of the ingest-run imports, e.g. data/raw_ext.
        out_dir: The set folder, e.g. data/models/<set_id>; nothing is written into it on a problem.
        work_dir: Folder of the six profiling CSVs (always written), e.g.
            outputs/derived/ext/models/<set_id>/profiling.
        loco: Also run the LOCO selection over M0-M4 and write loco_selection.json (fits every model per
            left-out cell; needs LOCO_MIN_CELLS train cells).

    Returns:
        (problems, skipped). problems: one line per problem: "coverage: ..." per coverage gap (the types and
        train cells come from the plan.json of the runs), "device: ..." when the runs disagree, "loco: ..." when
        --loco has too few train cells. skipped: (run, condition id, reason) of every skipped condition.

    Raises:
        ContractError: A run is not imported, the TypeTable or SlowdownFile rules fail, or out_dir holds other
            content.
        ValueError: A profiling condition cannot be computed (profiling.analyze).
    """
    refs = run_refs(run_ids, raw_dir)
    device, problems = _device(refs)
    tables, skipped = _profile(refs, Path(work_dir))
    problems += _table_gaps(tables, run_ids, _planned_coverage(refs))
    n_cells = len({r["cell_id"] for r in tables["corun"] if r["split"] != "heldout"})
    if loco and n_cells < LOCO_MIN_CELLS:
        problems.append(f"loco: needs at least {LOCO_MIN_CELLS} train co-run cells, the runs have {n_cells}")
    if problems:
        return problems, skipped
    types = build_types(Path(work_dir))
    slowdown = m1_slowdown_file(tables["corun"], types)
    problems = coverage_problems(types, slowdown)
    if problems:
        return problems, skipped
    built = {"types": types, "slowdown": slowdown, "device": device}
    if loco:
        built["loco"] = loco_record(slowdown_fit.fit_select(tables["corun"], types)[0])
    payloads = _payloads(set_id, refs, raw_dir, Path(work_dir), built, loco)
    _check_out(Path(out_dir), payloads)
    for name, data in payloads.items():
        _write_once(Path(out_dir) / name, data, gz=name.endswith(".gz"))
    fields = {
        "model_set": set_id, "runs": list(run_ids), "out": str(out_dir), "types": len(types.types),
        "beta": sorted(slowdown.params["beta"]), "loco": loco,
    }  # fmt: skip
    log.info("model_set_written", extra={"fields": fields})
    return [], skipped
