"""The vision encoders (dinov2, dinov3, vit): model facts, the profiling plan and the loader contract.

Laptop only: no torch, no transformers, no download. A loader is imported and created, never loaded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from coexit.board.families import adapter_class
from coexit.core.request_types import (
    CHECKPOINT_KIND,
    FAMILIES,
    ContractError,
    completion,
    default_checkpoints,
    parse_type_id,
)

ROOT = Path(__file__).resolve().parents[1]
VISION = ("dinov2", "dinov3", "vit")


def test_paper_dnns_stay_first():
    """The paper's three DNNs keep their place, so the plans of the paper keep their order."""
    assert ("bert", "llama", "yolo", *VISION) == FAMILIES


def test_paper_checkpoints_unchanged():
    assert default_checkpoints("bert", 23) == [3, 7, 11, 15, 19, 23]
    assert default_checkpoints("bert", 5) == [3, 5]
    assert default_checkpoints("yolo", 5) == [0, 1, 2, 3, 4, 5]
    assert default_checkpoints("llama", 15) == list(range(1, 33))


@pytest.mark.parametrize("family", VISION)
def test_model_facts(family):
    assert CHECKPOINT_KIND[family] == "layers"
    assert default_checkpoints(family, 11) == [3, 7, 11]
    assert default_checkpoints(family, 2) == [2]
    assert completion(family, 11, 7) == 8 / 12
    assert parse_type_id(f"{family}:11") == (family, 11)
    with pytest.raises(ContractError):
        parse_type_id(f"{family}:12")


def test_unknown_name_refused():
    with pytest.raises(ContractError):
        parse_type_id("dino:3")


def test_profile_plan(tmp_path):
    """The laptop plan command builds the vision profiling plan; it loads no model."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [
        sys.executable,
        "-m",
        "coexit",
        "plan",
        "configs/experiments/profile_vision.toml",
        "--out",
        str(tmp_path),
    ]
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert plan["exits"] == {f: [2, 11] for f in VISION}
    assert len(plan["conditions"]) == 215
    assert plan["conditions"][-1]["cell"] == [f"{f}:11" for f in VISION]


@pytest.mark.parametrize("family", VISION)
def test_loader_contract(family):
    cls = adapter_class(family)
    assert cls.__name__ == f"{family.capitalize()}Adapter"
    assert cls.family == family
    assert cls.code_files == ()
    assert cls.weights_file is None
    loader = cls()
    assert loader.checkpoints(11) == [3, 7, 11]
    assert loader.checkpoints(2) == [2]
    with pytest.raises(ContractError):
        loader.checkpoints(12)
    with pytest.raises(RuntimeError):
        loader.make_inputs(4, 0, "per_request")
    with pytest.raises(RuntimeError):
        loader.sync()


def test_loader_import_needs_no_torch():
    """Importing the loader modules must not import torch or transformers (families/__init__.py:13)."""
    code = (
        "import sys\n"
        "import coexit.board.families.vision_encoder, coexit.board.families.dinov2\n"
        "import coexit.board.families.dinov3, coexit.board.families.vit\n"
        "bad = [m for m in ('torch', 'transformers', 'PIL') if m in sys.modules]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=False).returncode == 0
