"""types.json: the TypeTable of the measured request types, built from the profiling CSVs (PLAN_v1 sec. 2.7).

Port of the legacy exp2/model/build_types.py:23-73 of build dfb57f0 without klass, split_classes and alpha
(PLAN_v1 sec. 1.3). The file is written in the new schema coexit.types/1 (core.records.TypeTable).

```
outputs/derived/profiling/{solo,solo_samples,corun,ckpt,mem}.csv --build_types()--> profiling/types.json
```

| Field | Rule (legacy build_types.py) |
|---|---|
| f_levels_mhz, corun_levels_mhz | sorted levels of solo.csv and corun.csv; f_max_mhz = highest solo level |
| types | one per type of solo.csv, in its row order |
| tau_s[f] | nearest-rank p50 and p95, the left-to-right mean and the samples of solo_samples.csv at level f |
| ckpt_frac, head_frac | ckpt.csv frac_p50 at f_max; head_frac_p50 of the last checkpoint (llama: 0) |
| u[f] | mean of the solo.csv u over the repeats at level f |
| act_mb, families.resident_mb | mem.csv; resident_mb = the max over the exits of the family |
| llama_tokens, llama_prompt_tokens | core.request_types.LLAMA_TOKENS and LLAMA_PROMPT_TOKENS (legacy constants) |
| provenance | the five CSV names and their sha256 |
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coexit.analysis.build_steps import BuildContext, StepResult
from coexit.analysis.profiling import OUT, Row, left_sum, read_table
from coexit.core.config import validate
from coexit.core.intervals import percentile_nearest_rank
from coexit.core.records import TypeTable
from coexit.core.request_types import LLAMA_PROMPT_TOKENS, LLAMA_TOKENS, default_checkpoints, parse_type_id
from coexit.shared.files import sha256_file, write_json_atomic

SOURCES = ("ckpt.csv", "corun.csv", "mem.csv", "solo.csv", "solo_samples.csv")
"""The CSV files a TypeTable is built from (legacy build_types.py:23)."""


def _by_type_level(rows: Sequence[Row], col: str) -> dict[tuple[str, int], list[Any]]:
    """Return {(type_id, f_mhz): [row[col], ...]} in file order."""
    out: dict[tuple[str, int], list[Any]] = {}
    for r in rows:
        out.setdefault((r["type_id"], r["f_mhz"]), []).append(r[col])
    return out


def _type_spec(tid: str, levels: Sequence[int], f_max: int, t: Mapping[str, Any]) -> dict[str, Any]:
    """Return the TypeSpec dict of one type (legacy build_types.py:40-60)."""
    fam, ex = parse_type_id(tid)
    tau_s = {}
    for f in levels:
        xs = t["tau"].get((tid, f))
        if xs:
            tau_s[f] = {
                "p50": percentile_nearest_rank(xs, 0.5), "mean": left_sum(xs) / len(xs),
                "p95": percentile_nearest_rank(xs, 0.95), "samples": xs,
            }  # fmt: skip
    rows = [r for r in t["ckpt"] if r["type_id"] == tid and r["f_mhz"] == f_max]
    u = {f: left_sum(us) / len(us) for f in levels if (us := t["u"].get((tid, f)))}
    return {
        "type_id": tid, "family": fam, "exit": ex, "ckpts": default_checkpoints(fam, ex), "tau_s": tau_s,
        "ckpt_frac": {r["ckpt"]: r["frac_p50"] for r in rows},
        "head_frac": 0.0 if fam == "llama" else rows[-1]["head_frac_p50"], "u": u,
        "act_mb": float(t["mem"][(fam, ex)]["act_mb"]),
    }  # fmt: skip


def build_types(prof_dir: Path) -> TypeTable:
    """Return the TypeTable of the profiling CSVs in prof_dir.

    Raises:
        ContractError: The table breaks a TypeTable rule (core.records).
        FileNotFoundError: A profiling CSV is missing.
    """
    solo = read_table(prof_dir / "solo.csv")
    corun = read_table(prof_dir / "corun.csv")
    levels = sorted({r["f_mhz"] for r in solo})
    t = {
        "tau": _by_type_level(read_table(prof_dir / "solo_samples.csv"), "tau_s"),
        "u": _by_type_level(solo, "u"),
        "ckpt": read_table(prof_dir / "ckpt.csv"),
        "mem": {(m["family"], m["exit"]): m for m in read_table(prof_dir / "mem.csv")},
    }
    types = [_type_spec(tid, levels, levels[-1], t) for tid in dict.fromkeys(r["type_id"] for r in solo)]
    families: dict[str, dict[str, float]] = {}
    for spec in types:
        mb = float(t["mem"][(spec["family"], spec["exit"])]["resident_mb"])
        families[spec["family"]] = {
            "resident_mb": max(mb, families.get(spec["family"], {}).get("resident_mb", 0.0))
        }
    table = {
        "f_levels_mhz": levels, "corun_levels_mhz": sorted({r["f_mhz"] for r in corun}),
        "f_max_mhz": levels[-1],
        "llama_tokens": LLAMA_TOKENS, "llama_prompt_tokens": LLAMA_PROMPT_TOKENS, "families": families,
        "types": types,
        "provenance": {"sources": list(SOURCES), "sha256": {s: sha256_file(prof_dir / s) for s in SOURCES}},
    }  # fmt: skip
    return validate(TypeTable, table, str(prof_dir / "types.json"))


def run(ctx: BuildContext) -> StepResult:
    """Build step "types": write outputs/derived/profiling/types.json (schema coexit.types/1)."""
    prof = ctx.root / OUT
    table = build_types(prof)
    write_json_atomic(prof / "types.json", table.model_dump(mode="json"))
    rows_in = sum(len(s.samples) for spec in table.types for s in spec.tau_s.values())
    return StepResult(rows_in=rows_in, rows_out=len(table.types))
