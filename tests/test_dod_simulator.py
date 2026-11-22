"""DoD 10 (d2, d1 subset): the new simulator runner writes the reps.csv rows of the legacy simulator.

| Check | Grid (overrides of tests/fixtures/sim/config.resolved.json) | Reference | Target |
|---|---|---|---|
| d2 | 5 methods x cells A 1.2, B 1.2, B gamma 0.9 x 2 reps x scales 0.75, 1.0, 1.5; n 60, warm-up 10; truth m1 or cells; sampling on or off | tests/fixtures/legacy/sim_<truth>_<on or off>.jsonl.gz (old simulator of extract dfb57f0, tools/legacy/fx_sim.py) | 100 % of the rows equal, in file order |
| d1 subset | 1 rep x the 7 board cells x 5 methods x scale 1.0; n 550, warm-up 50, truth cells, sampling on (the v2 config) | tests/golden/legacy/sim_v2/reps.csv.gz (the v2 board rows) on the key (method, mix, arrival, cv_a, rho, deadline_scale, rep, seed, family) | mismatches == the S0.4b baseline, 0 |

Rows are compared as the text cells of reps.csv without sim_runtime_s (wall time). Each case writes its config into
tmp_path and calls the CLI main() of coexit.sim_grid, which reads only that JSON file. The test reads no TOML, so it
also runs on the board under Python 3.10 (DoD 14).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from coexit import sim_grid
from coexit.core.config import Experiment, deep_merge, validate
from coexit.shared.files import read_csv, read_jsonl, write_json_atomic
from conftest import need

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tests" / "fixtures" / "sim" / "config.resolved.json"
MAKE_CONFIG = '"$PY" -m coexit plan configs/experiments/sim_pilot.toml --out tests/fixtures/sim'
LEGACY = ROOT / "tests" / "fixtures" / "legacy"
BOARD = ROOT / "tests" / "golden" / "legacy" / "sim_v2" / "reps.csv.gz"
WALL = "sim_runtime_s"
KEY = ("method", "mix", "arrival", "cv_a", "rho", "deadline_scale", "rep", "seed", "family")
# The grids of tools/legacy/fx_sim.py:44-47; everything else is the v2 config of the fixture.
D2_GRID = {"rhos": [1.2], "gamma_rhos": [0.9], "reps": 2, "n_requests": 60, "n_warmup": 10}
D1_GRID = {"rhos": [0.6, 0.9, 1.2], "gamma_rhos": [0.9], "reps": 1, "deadline_scales": [1.0]}
TRUTH = {"m1": {"truth": "m1", "cells_dir": None}, "cells": {}}  # the fixture config already has truth cells
SAMPLING = {"on": True, "off": False}
N_D2_ROWS = 330  # (3 + 4 + 4 family rows) x 5 methods x 2 reps x 3 scales
N_D1_ROWS = 125  # (3 x 3 + 4 x 3 + 4) family rows x 5 methods


def _run(tmp_path: Path, over: dict[str, Any]) -> list[dict[str, str]]:
    """Run sim_grid main() on the fixture config with experiment overrides; return the reps rows without wall time."""
    base = json.loads(need(CONFIG, MAKE_CONFIG).read_text(encoding="utf-8"))
    cfg = validate(Experiment, deep_merge(base, {"experiment": over}), "test config")
    path = tmp_path / "config.resolved.json"
    write_json_atomic(path, cfg.model_dump(mode="json"))
    out = tmp_path / "out"
    assert sim_grid.main([str(path), "--out", str(out)]) == 0
    return [{k: v for k, v in row.items() if k != WALL} for row in read_csv(out / "reps.csv")]


@pytest.mark.parametrize(
    ("truth", "sampling"), [("m1", "on"), ("m1", "off"), ("cells", "on"), ("cells", "off")]
)
def test_d2_rows_equal_legacy(tmp_path: Path, truth: str, sampling: str) -> None:
    want = list(read_jsonl(LEGACY / f"sim_{truth}_{sampling}.jsonl.gz"))
    assert len(want) == N_D2_ROWS
    got = _run(tmp_path, {**D2_GRID, **TRUTH[truth], "sample_slowdown": SAMPLING[sampling]})
    bad = [k for k, (g, w) in enumerate(zip(got, want, strict=False)) if g != w]
    assert len(got) == len(want), f"{len(got)} rows, legacy {len(want)}"
    assert bad == [], (
        f"{len(bad)} of {len(want)} rows differ; first {bad[:5]}: {got[bad[0]]} != {want[bad[0]]}"
    )


def test_d1_subset_equals_board(tmp_path: Path) -> None:
    board = {tuple(r[c] for c in KEY): {k: v for k, v in r.items() if k != WALL} for r in read_csv(BOARD)}
    got = _run(tmp_path, D1_GRID)
    assert len(got) == N_D1_ROWS
    bad = [tuple(row[c] for c in KEY) for row in got if board.get(tuple(row[c] for c in KEY)) != row]
    assert bad == [], (
        f"{len(bad)} of {len(got)} rows differ from the v2 board rows (baseline 0); first {bad[:5]}"
    )
