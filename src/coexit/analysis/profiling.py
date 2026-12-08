"""Profiling tables: the six run1 CSVs of the closed-loop profiling sessions (PLAN_v1 sec. 1.3, 2.7).

Port of the legacy exp2/analyze/closed_loop.py of build dfb57f0 (:37-56, :69-146, :148-310) without energy,
idle power, warm-up, the bootstrap intervals, ess, offsets.csv and screen.csv.

```
configs/analysis.toml sets.profiling.runs (in order)
    --raw_runs.conditions + raw_runs.rows, closed conditions only--> kept solo and co-run conditions (repeats shifted)
    --solo baselines--> outputs/derived/profiling/{solo,solo_samples,corun,corun_samples,ckpt,mem}.csv
```

| Quantity | Rule (legacy closed_loop.py) |
|---|---|
| tau | (t_done - t_admit) / 1e9 of the measured (non warm-up) rows, sorted by t_admit (stable) |
| solo window | [first t_admit, last t_done]; u = mean gpu_load_permille / 1000 of the clock rows inside |
| co-run window | [max over tenants of the first t_admit, min over tenants of the last t_done]; rows inside |
| s | tau / tau_solo_p50; baseline = solo p50 of the same session, type and level, else the pooled solo p50 |
| skip | invalid manifest, a non-complete measured row, < 10 measured rows of a tenant (AM1), no baseline |
| repeats | the repeats of a later session continue after the repeats kept from earlier sessions (D4) |
| ckpt | per type, level and checkpoint: p50 of the checkpoint time share and of the head share (solo rows) |
| mem | per family and exit: max over sessions of torch_reserved_mb and the warm-up act_mb (session.json; new runs: run.json) |

Means add left to right (`left_sum`): the legacy ran on Python < 3.12, where the built-in sum is not
compensated. Cells are written with shared.files.fmt_12g, as the legacy writer did (closed_loop.py:51-56).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import operator
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from coexit.analysis import raw_runs
from coexit.analysis.build_steps import DERIVED, BuildContext, StepResult
from coexit.analysis.ingest import stored_name
from coexit.analysis.raw_runs import RunRef
from coexit.core.intervals import percentile_nearest_rank
from coexit.core.records import Manifest
from coexit.core.request_types import ContractError, parse_type_id
from coexit.shared.files import fmt_12g, read_csv, write_csv_atomic

log = logging.getLogger(__name__)

OUT = f"{DERIVED}/profiling"
COLUMNS: dict[str, tuple[str, ...]] = {
    "corun": (
        "cell_id", "split", "f_mhz", "repeat", "type_id", "family", "A", "n", "n_window", "s_p50", "s_mean",
        "s_p95", "tau_solo_p50", "U_A", "window_s",
    ),
    "corun_samples": ("cell_id", "f_mhz", "repeat", "type_id", "s"),
    "solo": ("type_id", "f_mhz", "repeat", "n", "tau_p50", "tau_mean", "tau_p95", "u", "window_s"),
    "solo_samples": ("type_id", "f_mhz", "repeat", "tau_s"),
    "ckpt": ("type_id", "f_mhz", "ckpt", "frac_p50", "head_frac_p50"),
    "mem": ("family", "exit", "resident_mb", "act_mb"),
}  # fmt: skip
"""Columns of each file: legacy contracts.RUN1_CSV_COLS (contracts.py:1055-1066) without the dropped ones."""
MIN_MEASURED_REQ_PER_TENANT = 10
"""AM1: a tenant with fewer measured rows skips the condition (legacy contracts.py:346)."""
_STR_COLS = frozenset({"cell_id", "split", "type_id", "family", "A"})
_INT_COLS = frozenset({"f_mhz", "repeat", "n", "n_window", "ckpt", "exit"})
_SOLO_SPLITS = ("solo", "solo_heldout_level")
_CORUN_SPLITS = ("train", "heldout")
Row = dict[str, Any]


def left_sum(xs: Iterable[float]) -> float:
    """Return the sum of xs added left to right from 0 (the built-in sum of Python < 3.12)."""
    return functools.reduce(operator.add, xs, 0)


def read_table(path: Path) -> list[Row]:
    """Return the rows of a profiling CSV with typed cells: str, int or float columns, empty cell -> None.

    The column types are those of the legacy contracts.read_csv (contracts.py:2355-2395).
    """
    return [{col: _cell(col, text) for col, text in row.items()} for row in read_csv(path)]


def _cell(col: str, text: str) -> str | int | float | None:
    if text == "":
        return None
    if col in _STR_COLS:
        return text
    return int(text) if col in _INT_COLS else float(text)


def _p50(xs: Sequence[float]) -> float:
    return float(percentile_nearest_rank(xs, 0.5))


def _tau(rows: Iterable[Row]) -> list[float]:
    return [(r["t_done_ns"] - r["t_admit_ns"]) / 1e9 for r in rows]


def _type_sort_key(type_id: str) -> tuple[str, int]:
    return parse_type_id(type_id)


# ------------------------------------------------------------------------------------------- one session
@dataclasses.dataclass
class _CorunWindow:
    """One kept co-run condition before its solo baselines are known."""

    run_id: str
    condition_id: str
    cell_id: str
    split: str
    f_mhz: int
    repeat: int
    cell: tuple[str, ...]
    n: dict[str, int]
    """Measured rows per tenant."""
    tau: dict[str, list[float]]
    """tau of the rows inside the co-run window, per tenant."""
    window_s: float
    session: int


@dataclasses.dataclass
class _ProfilingTables:
    """What the sessions add up to, in session order."""

    solo: list[Row] = dataclasses.field(default_factory=list)
    samples: list[Row] = dataclasses.field(default_factory=list)
    corun: list[_CorunWindow] = dataclasses.field(default_factory=list)
    ckpt: dict[tuple[str, int, int], tuple[list[float], list[float]]] = dataclasses.field(
        default_factory=dict
    )
    mem: dict[tuple[str, int], tuple[float, float]] = dataclasses.field(default_factory=dict)
    seen_solo: dict[tuple[str, int], int] = dataclasses.field(default_factory=dict)
    seen_corun: dict[tuple[str, int], int] = dataclasses.field(default_factory=dict)
    skipped: list[tuple[str, str, str]] = dataclasses.field(default_factory=list)
    rows_read: int = 0


def _clock_load(run: RunRef) -> list[tuple[int, float]]:
    """Return (t_mono_ns, GPU load share) of every clock row, in file order."""
    rows = read_csv(run.path / stored_name("telemetry/clocks.csv"))
    return [(int(r["t_mono_ns"]), int(r["gpu_load_permille"]) / 1000) for r in rows]


def _mean_busy_fraction(clocks: Sequence[tuple[int, float]], lo: int, hi: int, where: str) -> float:
    load_share = [u for t, u in clocks if lo <= t <= hi]
    if not load_share:
        raise ValueError(f"no clock samples in window [{lo}, {hi}] ns of {where}")
    return left_sum(load_share) / len(load_share)


def _memory(run: RunRef, mem: dict[tuple[str, int], tuple[float, float]]) -> None:
    """Fold the server memory of a run into mem (legacy closed_loop.py:172-175).

    A legacy run (or any run with a session.json) reads session.json servers.<fam>.ready; a new run reads the
    same ready message from run.json servers.<fam>.ready (the board session writes no session.json).

    Raises:
        ContractError: A family of the plan.json exits of a new run has no server in run.json, or a server of a
            new run has no ready message.
    """
    if run.legacy or (run.path / "session.json").is_file():
        session = json.loads((run.path / "session.json").read_text(encoding="utf-8"))
    else:
        session = json.loads((run.path / "run.json").read_text(encoding="utf-8"))
        planned = json.loads((run.path / "plan.json").read_text(encoding="utf-8"))["exits"]
        missing = [fam for fam in planned if fam not in session["servers"]]
        if missing:
            raise ContractError(
                f"{run.path / 'run.json'}: run {run.run_id} has no server memory for {', '.join(missing)}; "
                "the run was probably resumed after it had finished, and the resume wrote run.json without "
                "the servers (and their memory values) of the earlier attempt"
            )
        for fam, server in session["servers"].items():
            if server["ready"] is None:
                raise ContractError(f"{run.path / 'run.json'}: server {fam} has no ready message")
    for fam, server in session["servers"].items():
        ready = server["ready"]
        for ex in ready["exits_warmed"]:
            old = mem.get((fam, ex), (0.0, 0.0))
            act = ready["warmup"]["act_mb"][str(ex)]
            mem[(fam, ex)] = (max(old[0], ready["mem"]["torch_reserved_mb"]), max(old[1], act))


def _too_few_requests(counts: Mapping[str, int]) -> str | None:
    """AM1 reason for the first tenant in sorted order with too few measured rows, else None."""
    for tid in sorted(counts):
        if counts[tid] < MIN_MEASURED_REQ_PER_TENANT:
            return f"few_requests:{tid}={counts[tid]}"
    return None


def _invalid_reason(man: Manifest, rows: Sequence[Row]) -> str | None:
    if not man.valid:
        return f"manifest invalid: {man.invalid_reason}"
    bad = [r for r in rows if r["outcome"] != "complete"]
    return f"{len(bad)} non-complete row(s), first: {bad[0]['err']}" if bad else None


def _corun_window(per: dict[str, list[Row]]) -> tuple[int | None, int | None, dict[str, list[Row]]]:
    """Return (lo, hi, rows fully inside per tenant); a tenant without rows gives lo = hi = None."""
    if not all(per.values()):
        return None, None, per
    lo = max(v[0]["t_admit_ns"] for v in per.values())
    hi = min(max(r["t_done_ns"] for r in v) for v in per.values())
    if hi <= lo:
        return lo, hi, {t: [] for t in per}
    return (
        lo,
        hi,
        {t: [r for r in v if r["t_admit_ns"] >= lo and r["t_done_ns"] <= hi] for t, v in per.items()},
    )


def _corun(
    man: Manifest, rows: Sequence[Row], run_id: str, session: int
) -> tuple[str | None, _CorunWindow | None]:
    """Return (skip reason, None) or (None, the kept co-run condition) (closed_loop.py:184-186, :224-231)."""
    cell = tuple(man.corun_types)
    per = {t: [r for r in rows if r["arrival_type_id"] == t] for t in cell}
    lo, hi, inside = _corun_window(per)
    why = _too_few_requests({t: len(v) for t, v in inside.items()})
    if why is not None:
        return why, None
    # AM1 (minimum 10 > 0) already skipped a tenant without rows and an empty window, so lo < hi here.
    return None, _CorunWindow(
        run_id=run_id,
        condition_id=man.condition_id,
        cell_id=man.condition_id.rsplit("_f", 1)[0],
        split=man.split,
        f_mhz=man.gpu_mhz,
        repeat=man.repeat,
        cell=cell,
        n={t: len(v) for t, v in per.items()},
        tau={t: _tau(v) for t, v in inside.items()},
        window_s=(hi - lo) / 1e9,
        session=session,
    )


def _solo(
    man: Manifest, rows: Sequence[Row], clocks: Sequence[tuple[int, float]], acc: _ProfilingTables
) -> list[Row]:
    """Return the solo.csv and solo_samples.csv rows of a kept solo condition; add its checkpoint shares."""
    if man.corun_types is None or len(man.corun_types) != 1:
        raise ValueError(f"{man.condition_id}: solo condition with cell {man.corun_types}")
    tid, f, rep = man.corun_types[0], man.gpu_mhz, man.repeat
    tau = _tau(rows)
    lo, hi = rows[0]["t_admit_ns"], max(r["t_done_ns"] for r in rows)
    solo = {
        "type_id": tid, "f_mhz": f, "repeat": rep, "n": len(tau), "tau_p50": _p50(tau),
        "tau_mean": left_sum(tau) / len(tau), "tau_p95": float(percentile_nearest_rank(tau, 0.95)),
        "u": _mean_busy_fraction(clocks, lo, hi, man.condition_id), "window_s": (hi - lo) / 1e9,
    }  # fmt: skip
    for r in rows:
        span = r["t_end_ns"] - r["t_start_ns"]
        if span <= 0:
            raise ValueError(f"{man.condition_id} {r['req_id']}: t_end <= t_start")
        head = (r["t_end_ns"] - r["ckpt"][-1][1]) / span
        for c, t in r["ckpt"]:
            shares = acc.ckpt.setdefault((tid, f, c), ([], []))
            shares[0].append((t - r["t_start_ns"]) / span)
            shares[1].append(head)
    return [solo, *({"type_id": tid, "f_mhz": f, "repeat": rep, "tau_s": t} for t in tau)]


def _shift_repeats(
    solo: list[Row], samples: list[Row], corun: list[_CorunWindow], acc: _ProfilingTables, session: int
) -> None:
    """D4: shift the repeats of this session past those of earlier sessions (closed_loop.py:234-245)."""
    shift = {k: acc.seen_solo.get(k, 0) for k in {(r["type_id"], r["f_mhz"]) for r in solo}}
    for r in solo + samples:
        r["repeat"] += shift[(r["type_id"], r["f_mhz"])]
        r["_session"] = session
    for r in solo:
        key = (r["type_id"], r["f_mhz"])
        acc.seen_solo[key] = acc.seen_solo.get(key, 0) + 1
    shift_c = {(c.cell_id, c.f_mhz): acc.seen_corun.get((c.cell_id, c.f_mhz), 0) for c in corun}
    for c in corun:
        c.repeat += shift_c[(c.cell_id, c.f_mhz)]
    for c in corun:
        acc.seen_corun[(c.cell_id, c.f_mhz)] = acc.seen_corun.get((c.cell_id, c.f_mhz), 0) + 1


def _session(run: RunRef, session: int, acc: _ProfilingTables) -> None:
    """Add the kept closed conditions of one run to acc (legacy closed_loop.py:153-248)."""
    clocks = _clock_load(run)
    _memory(run, acc.mem)
    solo: list[Row] = []
    samples: list[Row] = []
    corun: list[_CorunWindow] = []
    for man in raw_runs.conditions(run):
        if man.mode == "idle":
            continue
        if man.mode != "closed":
            raise ValueError(f"{man.condition_id}: unexpected mode {man.mode!r} in a closed session")
        every = list(raw_runs.rows(run, man.condition_id))
        acc.rows_read += len(every)
        rows = sorted((r for r in every if not r["is_warmup"]), key=lambda r: r["t_admit_ns"])
        why, kept = _invalid_reason(man, rows), None
        if why is None and man.split in _CORUN_SPLITS:
            why, kept = _corun(man, rows, run.run_id, session)
        elif why is None and man.corun_types is not None and len(man.corun_types) == 1:
            why = _too_few_requests(
                {man.corun_types[0]: sum(1 for r in rows if r["arrival_type_id"] == man.corun_types[0])}
            )
        if why is not None:
            acc.skipped.append((run.run_id, man.condition_id, why))
        elif kept is not None:
            corun.append(kept)
        else:
            first, *rest = _solo(man, rows, clocks, acc)
            solo.append(first)
            samples += rest
    _shift_repeats(solo, samples, corun, acc, session)
    acc.solo += solo
    acc.samples += samples
    acc.corun += corun


# ------------------------------------------------------------------------------------------- all sessions
def _corun_rows(
    acc: _ProfilingTables, solo_p50: Mapping, own_p50: Mapping, busy_fraction: Mapping
) -> tuple[list[Row], list[Row]]:
    """Return the corun.csv and corun_samples.csv rows (legacy closed_loop.py:274-296)."""
    corun: list[Row] = []
    samples: list[Row] = []
    for c in sorted(acc.corun, key=lambda c: (c.cell_id, c.f_mhz, c.repeat)):
        miss = [t for t in c.cell if (t, c.f_mhz) not in solo_p50]
        if miss:
            acc.skipped.append((c.run_id, c.condition_id, f"no_solo_baseline:{miss[0]}@{c.f_mhz}"))
            continue
        u_a = left_sum(busy_fraction[(t, c.f_mhz)] for t in c.cell)
        for t in c.cell:
            base = own_p50.get((c.session, t, c.f_mhz), solo_p50[(t, c.f_mhz)])
            s = [x / base for x in c.tau[t]]
            corun.append({
                "cell_id": c.cell_id, "split": c.split, "f_mhz": c.f_mhz, "repeat": c.repeat, "type_id": t,
                "family": parse_type_id(t)[0], "A": "|".join(c.cell), "n": c.n[t], "n_window": len(s),
                "s_p50": _p50(s), "s_mean": left_sum(s) / len(s), "s_p95": float(percentile_nearest_rank(s, 0.95)),
                "tau_solo_p50": base, "U_A": u_a, "window_s": c.window_s,
            })  # fmt: skip
            samples += [
                {"cell_id": c.cell_id, "f_mhz": c.f_mhz, "repeat": c.repeat, "type_id": t, "s": x} for x in s
            ]
    return corun, samples


def _tables(acc: _ProfilingTables) -> dict[str, list[Row]]:
    """Return the six tables from the kept conditions of every session (legacy closed_loop.py:250-310)."""
    keys = [(r["type_id"], r["f_mhz"], r["repeat"]) for r in acc.solo]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate solo (type, f, repeat) across the given sessions")
    solo = sorted(acc.solo, key=lambda r: (_type_sort_key(r["type_id"]), r["f_mhz"], r["repeat"]))
    samples = sorted(
        acc.samples, key=lambda r: (_type_sort_key(r["type_id"]), r["f_mhz"], r["repeat"])
    )  # stable
    pooled: dict[tuple[str, int], list[float]] = {}
    own: dict[tuple[int, str, int], list[float]] = {}
    for r in samples:
        pooled.setdefault((r["type_id"], r["f_mhz"]), []).append(r["tau_s"])
        own.setdefault((r["_session"], r["type_id"], r["f_mhz"]), []).append(r["tau_s"])
    u_by: dict[tuple[str, int], list[float]] = {}
    for r in solo:
        u_by.setdefault((r["type_id"], r["f_mhz"]), []).append(r["u"])
    busy_fraction = {k: left_sum(v) / len(v) for k, v in u_by.items()}
    solo_p50 = {k: _p50(v) for k, v in pooled.items()}
    corun, corun_samples = _corun_rows(acc, solo_p50, {k: _p50(v) for k, v in own.items()}, busy_fraction)
    ckpt = [
        {"type_id": tid, "f_mhz": f, "ckpt": c, "frac_p50": _p50(fr), "head_frac_p50": _p50(hd)}
        for (tid, f, c), (fr, hd) in sorted(
            acc.ckpt.items(), key=lambda kv: (_type_sort_key(kv[0][0]), *kv[0][1:])
        )
    ]
    mem = [
        {"family": fam, "exit": ex, "resident_mb": v[0], "act_mb": v[1]}
        for (fam, ex), v in sorted(acc.mem.items())
    ]
    return {
        "corun": corun, "corun_samples": corun_samples, "solo": solo, "solo_samples": samples, "ckpt": ckpt,
        "mem": mem,
    }  # fmt: skip


def analyze(runs: Sequence[RunRef]) -> tuple[dict[str, list[Row]], _ProfilingTables]:
    """Return the six profiling tables of the runs (in set order) and the accumulator (skips, rows read).

    Raises:
        ValueError: A condition cannot be computed honestly (solo cell of two types, t_end <= t_start, no
            clock rows in a solo window, duplicate solo repeats, a mode other than closed or idle).
    """
    acc = _ProfilingTables()
    for session, run in enumerate(runs):
        _session(run, session, acc)
    return _tables(acc), acc


def run(ctx: BuildContext) -> StepResult:
    """Build step "profiling": write the six CSVs of COLUMNS into outputs/derived/profiling/."""
    runs = raw_runs.runs(ctx.cfg, ctx.set_name, ctx.root / "data" / "raw")
    tables, acc = analyze(runs)
    for run_id, cid, why in acc.skipped:
        log.info("condition_skip", extra={"fields": {"run": run_id, "condition_id": cid, "reason": why}})
    for kind, cols in COLUMNS.items():
        write_csv_atomic(ctx.root / OUT / f"{kind}.csv", cols, tables[kind], fmt_12g)
    return StepResult(rows_in=acc.rows_read, rows_out=sum(len(t) for t in tables.values()))
