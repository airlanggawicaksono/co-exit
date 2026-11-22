"""YOLOv9 gelan-m-ee family adapter (legacy exp2/serve/fam_yolo.py:1-275, build 7cd1616).

One request = one IMG_SIZE x IMG_SIZE letterboxed image through backbone modules 0..YOLO_EXIT_MAX_DEPTH[exit],
then detection head HEAD_OFFSET + reached over all 3 scales (P3/P4/P5). A checkpoint is an exit index c:
``advance(state, c)`` runs the modules after the last one done, up to YOLO_EXIT_MAX_DEPTH[c]. Nothing restarts and
nothing is recomputed: the feature maps that heads read (the model's ``save`` list) stay in ``state.y``, so the head
of an earlier checkpoint can still run after a later segment used the GPU. ``finish(state, reached)`` runs only
that head, with no NMS, and copies one float to the host (the best class score).

Board inputs (PLAN_v1 sec. 5.2), all from LoadConfig:
    code_dir     the AnyTimeYolo checkout: yolov9 under model/yolov9 and early_exit under src. EarlyExitModel
                 subclasses the GPL DetectionModel, so the code is not vendored. gelan-m.pt (ckpts/) is loaded with
                 strict=False into src/early_exit/configs/gelan-m-ee.yaml; load() returns the key counts.
    dataset_dir  the COCO root; the validation folder is found as in the legacy loader (input_source "dataset").
"per_request" keeps the uint8 image on the host and begin() does the H2D copy and uint8 -> float / 255;
"preload" converts once in make_inputs and keeps float tensors on the device.
torch and the yolov9 packages (cv2, ...) are imported inside functions only.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Any

from coexit.board.families import (
    check_exits,
    check_index,
    check_inputs,
    code_root,
    is_plain_int,
    make_sync,
    mem_stats,
    reset_peak,
    setup_compile,
)
from coexit.board.families.base import LoadConfig
from coexit.core.request_types import EXIT_RANGE, YOLO_EXIT_MAX_DEPTH, InputError, default_checkpoints

IMG_SIZE = 640  # letterbox size of every legacy YOLO row (fam_yolo.py:31)
HEAD_OFFSET = YOLO_EXIT_MAX_DEPTH[EXIT_RANGE["yolo"][1]] + 1  # exit head 0 follows backbone/FPN modules 0..21
EE_YAML = "src/early_exit/configs/gelan-m-ee.yaml"
WEIGHTS = "ckpts/gelan-m.pt"
VAL_DIRS = ("val", "valid/images", "valid", "images/val2017", "val2017")


def _ensure_import_paths(root: Path) -> None:
    """Make ``early_exit`` (root/src) and the yolov9 packages ``models``, ``utils`` importable. Idempotent."""
    for p in (root / "model" / "yolov9", root / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _val_path(data_dir: Path) -> Path:
    """Return the validation image folder under data_dir (search order of the legacy ``_load_loader``)."""
    found = next((data_dir / p for p in VAL_DIRS if (data_dir / p).exists()), None)
    if found is not None:
        return found
    cands = [
        *data_dir.rglob("images/val2017"),
        *data_dir.rglob("val2017"),
        *data_dir.rglob("valid/images"),
        *data_dir.rglob("valid"),
    ]
    return cands[0] if cands else data_dir / "val"


def _data_dir(cfg: LoadConfig) -> Path:
    """Return LoadConfig.dataset_dir; InputError when it is not a directory."""
    if cfg.dataset_dir is None or not Path(cfg.dataset_dir).is_dir():
        raise InputError(
            f"yolo: COCO dataset dir {cfg.dataset_dir!r} is missing (board_local dataset_dirs.yolo)"
        )
    return Path(cfg.dataset_dir)


def _build_model(root: Path) -> tuple[Any, dict[str, int]]:
    """Return EarlyExitModel from the yaml plus the checkpoint (GPU if there is one, eval) and the key counts."""
    import torch

    _ensure_import_paths(root)
    from early_exit.model import EarlyExitModel

    model = EarlyExitModel(str(root / EE_YAML))
    ckpt = torch.load(str(root / WEIGHTS), map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, {"missing_keys": len(missing), "unexpected_keys": len(unexpected)}


def _compile_backbone(model: Any, enable: bool) -> int:
    """Wrap each of the HEAD_OFFSET backbone/FPN modules in torch.compile (heads stay eager); return the count."""
    if not enable:
        return 0
    import torch

    for idx in range(HEAD_OFFSET):
        model.model[idx] = torch.compile(model.model[idx])
    return HEAD_OFFSET


class YoloState:
    """Per-request state: ``y[i]`` is the output of module i if a head or a later module reads it, else None.

    len(y) is the index of the next module to run. ``out`` is the output of the last module run. ``ckpt`` is the
    last checkpoint (exit index) fully advanced to, -1 before the first one.
    """

    __slots__ = ("ckpt", "exit", "out", "y")

    def __init__(self, exit: int, out: Any) -> None:
        self.exit = exit
        self.out = out
        self.y: list[Any] = []
        self.ckpt = -1


class YoloAdapter:
    """YOLOv9 gelan-m with early-exit heads behind the exit server (FamilyAdapter)."""

    family = "yolo"
    code_files = (EE_YAML,)
    weights_file = WEIGHTS

    def __init__(self) -> None:
        self._model: Any = None
        self._save: frozenset[int] = frozenset()
        self._device: Any = None
        self._scale = 0.0  # uint8 max as a float, set by load()
        self._cfg: LoadConfig | None = None
        self._preprocess = "per_request"
        self._inputs: list[Any] | None = None
        self._sync: Any = None

    def _require_loaded(self) -> LoadConfig:
        if self._model is None or self._cfg is None:
            raise RuntimeError("load() must run first")
        return self._cfg

    def _to_input(self, raw: Any) -> Any:
        """Host uint8 (1, 3, S, S) -> float32 in [0, 1] on the model device (legacy ``.to(device).float() / 255``)."""
        return raw.to(self._device).float() / self._scale

    def _synthetic_images(self, n: int, seed: int) -> Any:
        import torch

        gen = torch.Generator().manual_seed(seed)
        shape = (n, self._model.yaml["ch"], IMG_SIZE, IMG_SIZE)
        return torch.randint(0, torch.iinfo(torch.uint8).max + 1, shape, generator=gen, dtype=torch.uint8)

    def _dataset_images(self, n: int, seed: int) -> Any:
        """N letterboxed uint8 images (n, 3, S, S) chosen by seed. rect=False: fixed shape, no recompiles."""
        import torch
        from utils.dataloaders import LoadImagesAndLabels

        path = _val_path(_data_dir(self._require_loaded()))
        ds = LoadImagesAndLabels(
            str(path), img_size=IMG_SIZE, batch_size=1, augment=False, hyp=None, rect=False
        )
        if len(ds) < n:
            raise RuntimeError(f"only {len(ds)} images in {path}, need {n}")
        return torch.stack([ds[i][0] for i in random.Random(seed).sample(range(len(ds)), n)])

    # ---- FamilyAdapter
    def load(self, exits: tuple[int, ...], cfg: LoadConfig) -> dict[str, object]:
        """Build the early-exit model from the checkout, load the weights (strict=False), compile the backbone."""
        import torch

        check_exits(self.family, exits, None)
        root = code_root(self.family, cfg)
        assert root is not None  # yolo has code files, so code_root returns a dir or raises
        if cfg.input_source == "dataset":
            _data_dir(cfg)  # fail before the model loads
        compile_state = setup_compile(cfg.family.compile)
        t0 = time.perf_counter()
        model, report = _build_model(root)
        need = HEAD_OFFSET + max(exits) + 1  # the head of the deepest exit is module HEAD_OFFSET + exit
        if len(model.model) < need:
            raise ValueError(f"model has {len(model.model)} modules, exit {max(exits)} needs {need}")
        self._model, self._save = model, frozenset(model.save)
        self._device = next(model.parameters()).device
        self._scale = float(torch.iinfo(torch.uint8).max)
        compiled = _compile_backbone(model, compile_state == "on")
        self._sync = make_sync(cfg.session.sync)
        self._cfg = cfg
        return {
            "load_s": time.perf_counter() - t0,
            "n_modules": len(model.model),
            "compiled_modules": compiled,
            "compile": compile_state,
            **report,
        }

    def make_inputs(self, n: int, seed: int, mode: str) -> None:
        """Build n images of LoadConfig.input_source; "preload" converts them on the GPU now."""
        check_inputs(n, mode)
        cfg = self._require_loaded()
        build = self._dataset_images if cfg.input_source == "dataset" else self._synthetic_images
        images = build(n, seed)
        want = (n, self._model.yaml["ch"], IMG_SIZE, IMG_SIZE)
        if tuple(images.shape) != want:
            raise ValueError(f"image batch shape {tuple(images.shape)}, expected {want}")
        views = [images[i : i + 1] for i in range(n)]
        self._preprocess = mode
        self._inputs = views if mode == "per_request" else [self._to_input(v) for v in views]

    def checkpoints(self, exit: int) -> list[int]:
        """Return the exit-index checkpoints of an exit."""
        check_exits(self.family, (exit,), None)
        return default_checkpoints(self.family, exit)

    def begin(self, input_idx: int, exit: int) -> YoloState:
        """Start a request; "per_request" does the H2D copy and uint8 -> float here."""
        if self._inputs is None:
            raise RuntimeError("make_inputs() must run before begin()")
        check_index(input_idx, len(self._inputs))
        check_exits(self.family, (exit,), None)
        x = self._inputs[input_idx]
        if self._preprocess == "per_request":
            x = self._to_input(x)  # the per-request host work: H2D copy and uint8 -> float
        return YoloState(exit, x)

    def advance(self, state: YoloState, ckpt: int) -> None:
        """Run the modules after the last one done, up to YOLO_EXIT_MAX_DEPTH[ckpt].

        An error propagates; a failed call leaves state at a module boundary (len(y) = next module), so a later
        call resumes there.
        """
        import torch

        if not is_plain_int(ckpt) or not state.ckpt < ckpt <= state.exit:
            raise ValueError(f"ckpt {ckpt!r} must be an int in ({state.ckpt}, {state.exit}]")
        self._require_loaded()
        model, max_d = self._model, YOLO_EXIT_MAX_DEPTH[ckpt]
        with torch.no_grad():
            while len(state.y) <= max_d:
                idx = len(state.y)
                m = model.model[idx]
                state.out = m(model._resolve_input(m, state.out, state.y))
                state.y.append(state.out if idx in self._save else None)
        state.ckpt = ckpt

    def sync(self) -> None:
        """Block until the queued GPU work finished."""
        if self._sync is None:
            raise RuntimeError("load() must run before sync()")
        self._sync()

    def finish(self, state: YoloState, reached: int | None) -> object:
        """Run head HEAD_OFFSET + reached on its saved maps; return the best class score. None does nothing.

        Reads only maps saved at or before checkpoint reached, so segments that ran after the last on-time
        checkpoint do not change the result. The head output is (box 4 + nc classes, anchors); the score is the
        maximum over the last nc channels (legacy ``pred[:, 4:, :]``).
        """
        import torch

        if reached is None:
            return None
        if not is_plain_int(reached) or not 0 <= reached <= state.ckpt:
            raise ValueError(f"reached {reached!r} outside 0..{state.ckpt}")
        self._require_loaded()
        head = self._model.model[HEAD_OFFSET + reached]
        with torch.no_grad():
            out = head(self._model._resolve_input(head, state.out, state.y))
        pred = out[0] if isinstance(out, (tuple, list)) else out
        return pred[:, -head.nc :, :].amax().item()

    def mem_stats(self) -> dict[str, float | None]:
        """Return torch_reserved_mb, torch_peak_alloc_mb and rss_mb."""
        return mem_stats()

    def reset_peak(self) -> None:
        """Reset the CUDA peak-allocation counter."""
        reset_peak()
