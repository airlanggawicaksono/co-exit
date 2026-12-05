"""Summary tables of new board runs outside the paper sets (PLAN_v1 A7, A8: summarize-ext).

The paper sets come from configs/analysis.toml (analysis.board_runs, build step). Runs of the new slices
(other power modes, other clocks, vision) are named on the command line and written outside the paper outputs:

```
data/raw_ext/<run_id> (ingest-run imports, in --runs order)
    --board_runs.analyze--> runs.csv, reps.csv, lp.csv rows
    --core.metrics.summarize of the reps.csv text cells--> summary.csv rows
    --> outputs/derived/ext/<name>/{runs,reps,summary,lp}.csv
```

| File | Columns | Rule |
|---|---|---|
| runs.csv | board_runs.RUNS_COLS | one row per open condition, with gpu_lock_frac and emc_lock_frac |
| reps.csv | core.metrics.REPS_COLS | kept condition and family, then "all" |
| summary.csv | core.metrics.SUMMARY_COLS | method, cell and family |
| lp.csv | board_runs.LP_COLS | kept LP condition (header only when none) |

Cells are written with shared.files.fmt_repr, as the paper set step writes them.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from coexit.analysis import board_runs
from coexit.analysis.raw_runs import RunRef
from coexit.core.metrics import REPS_COLS, SUMMARY_COLS, summarize
from coexit.core.request_types import ContractError
from coexit.shared.files import fmt_repr, write_csv_atomic

log = logging.getLogger(__name__)


def run_refs(run_ids: Sequence[str], raw_dir: Path) -> list[RunRef]:
    """Return the RunRef of every imported new run (run.json present), in the given order.

    Raises:
        ContractError: No run id, a repeated run id, or a run that is not an ingest-run import below raw_dir.
    """
    if not run_ids:
        raise ContractError("no run given; name at least one with --runs")
    if len(set(run_ids)) != len(run_ids):
        raise ContractError(f"a run is named twice in --runs {list(run_ids)}")
    out = []
    for run_id in run_ids:
        path = Path(raw_dir) / run_id
        if not (path / "run.json").is_file():
            raise ContractError(
                f"{path}: no run.json; import the run first with "
                f"python -m coexit.analysis ingest-run <run> --dest {raw_dir}"
            )
        out.append(RunRef(run_id, path, False, run_id))
    return out


def summarize_runs(name: str, run_ids: Sequence[str], raw_dir: Path, out_dir: Path) -> dict[str, int]:
    """Write runs.csv, reps.csv, summary.csv and lp.csv of the open conditions of the runs into out_dir.

    Args:
        name: Name of the summary (log only; the CLI puts it into the default out_dir).
        run_ids: Imported runs below raw_dir, in order (the first kept copy of a condition id wins).
        raw_dir: Folder of the ingest-run imports, e.g. data/raw_ext.
        out_dir: Output folder, e.g. outputs/derived/ext/<name>.

    Returns:
        {"runs", "reps", "summary", "lp": rows written per file, "rows_in": request rows read}.

    Raises:
        ContractError: A run is not imported, the runs hold no open condition, or a row check fails.
    """
    runs, reps, lps, n_in = board_runs.analyze(run_refs(run_ids, raw_dir))
    summary = summarize([{c: fmt_repr(r[c]) for c in REPS_COLS} for r in reps])
    tables = (
        ("runs", board_runs.RUNS_COLS, runs), ("reps", REPS_COLS, reps), ("summary", SUMMARY_COLS, summary),
        ("lp", board_runs.LP_COLS, lps),
    )  # fmt: skip
    for kind, cols, rows in tables:
        write_csv_atomic(Path(out_dir) / f"{kind}.csv", cols, rows, fmt_repr)
    counts = {kind: len(rows) for kind, _, rows in tables} | {"rows_in": n_in}
    log.info("summarize_ext", extra={"fields": {"name": name, "out": str(out_dir), **counts}})
    return counts
