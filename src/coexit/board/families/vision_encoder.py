"""Shared loader of the vision encoders (DINOv2, DINOv3, ViT; base size, 12 layers) behind the exit server.

One request = one image through the embeddings and the first (exit + 1) encoder layers of a Hugging Face vision
transformer. A checkpoint is a layer index. ``advance(state, c)`` runs the embeddings on the first call, then the
encoder layers up to and including layer c, and keeps the hidden state of every checkpoint it reached. The server
stops at the first late checkpoint, so ``finish(state, reached)`` reads the hidden state of the last on-time
checkpoint: the final layer norm of the model on its class token, then one float copied to the host. There is no
classifier: nothing is trained and accuracy is not measured. A failing layer raises; there is no fallback path.

Board inputs, all from LoadConfig:
    model        transformers AutoModel, FamilyConfig.model_id at FamilyConfig.revision, from the HF cache
                 (hf_home) with local_files_only=True, float32, eval, no gradients. The image processor comes
                 from the same cache entry.
    code_dir     none (the model code is transformers).
    dataset_dir  a folder that holds the image files directly (input_source "dataset"), e.g. COCO val2017.
"per_request" keeps the pixel tensors on the host and begin() does the H2D copy; "preload" copies them in
make_inputs. A subclass sets ``family`` and the small hooks: where the layer list is (``layer_paths``), the name of
the final norm (``final_norm``) and the per-request keyword arguments of every layer (``_layer_kwargs``).
torch, transformers and PIL are imported inside functions only.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coexit.board.families import (
    check_exits,
    check_index,
    check_inputs,
    is_plain_int,
    make_sync,
    mem_stats,
    reset_peak,
    setup_compile,
    use_hf_home,
)
from coexit.board.families.base import LoadConfig
from coexit.board.families.bert import pick_indices
from coexit.core.config import FamilyConfig
from coexit.core.request_types import InputError, default_checkpoints

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


# --- transformers access that survives version changes ---------------------------------------------------------
def find_attribute(obj: Any, paths: Sequence[str]) -> Any:
    """Return the first attribute found along the dotted paths, tried in order.

    Raises:
        RuntimeError: None of the paths exists (the installed transformers names it differently).
    """
    for path in paths:
        found = obj
        for name in path.split("."):
            found = getattr(found, name, None)
            if found is None:
                break
        if found is not None:
            return found
    raise RuntimeError(
        f"{type(obj).__name__} has none of the attributes {list(paths)}; check the installed transformers"
    )


def layer_output(out: Any) -> Any:
    """Return the hidden state of a layer call: a tensor in recent transformers, a tuple's first item in older."""
    return out[0] if isinstance(out, (tuple, list)) else out


def processor_pixel_size(processor: Any) -> tuple[int, int]:
    """Return (height, width) of the processor output: the crop size when it crops, else the resize size.

    Raises:
        RuntimeError: The processor names no output height and width.
    """
    crops = getattr(processor, "do_center_crop", False)
    size = getattr(processor, "crop_size" if crops else "size", None)
    height, width = (None, None) if size is None else (size.get("height"), size.get("width"))
    if height is None or width is None:
        raise RuntimeError(f"{type(processor).__name__}: no output height and width in {size!r}")
    return height, width


# --- model loading ------------------------------------------------------------------------------------------------
def _load_model(family: FamilyConfig) -> Any:
    """Load the encoder from the HF cache on the GPU, float32, eval, no gradients."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(family.model_id, revision=family.revision, local_files_only=True)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").float().eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _compile_per_layer(layers: Any, enable: bool) -> int:
    """Wrap each encoder layer in torch.compile (shared by every exit); return the layer count."""
    if not enable:
        return 0
    import torch

    for i in range(len(layers)):
        layers[i] = torch.compile(layers[i])
    return len(layers)


# --- image input helpers (stdlib only) ----------------------------------------------------------------------------
def image_files(family: str, cfg: LoadConfig) -> list[Path]:
    """Return the sorted image files directly in LoadConfig.dataset_dir; InputError when there is none.

    Not recursive: a walk of a whole dataset tree (COCO, ImageNet) costs memory the board does not have.
    """
    root = Path(cfg.dataset_dir) if cfg.dataset_dir else None
    found = [] if root is None or not root.is_dir() else sorted(root.iterdir())
    images = [p for p in found if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
    if not images:
        raise InputError(
            f"{family}: no {IMAGE_SUFFIXES} image in dataset dir {cfg.dataset_dir!r} "
            f"(board_local dataset_dirs.{family})"
        )
    return images


@dataclass(slots=True)
class VisionEncoderState:
    """Per-request state: pixels, running hidden state and the hidden state of every checkpoint reached."""

    exit: int
    pixels: Any
    ckpts: list[int]
    hidden: Any = None
    """Output of the last finished layer; None until the embeddings ran."""
    layer_kwargs: dict[str, Any] = field(default_factory=dict)
    """Per-request keyword arguments of every layer (DINOv3: the rotary position embeddings)."""
    n_done: int = 0
    """Layers finished."""
    hiddens: dict[int, Any] = field(default_factory=dict)
    """Checkpoint -> hidden state after that layer."""


class VisionEncoderAdapter:
    """A Hugging Face vision encoder behind the exit server (FamilyAdapter); a subclass sets the family."""

    family: str
    code_files = ()
    weights_file = None
    layer_paths: tuple[str, ...]
    """Dotted paths of the encoder layer list on the model, tried in order (they move between versions)."""
    final_norm: str
    """Attribute name of the final layer norm on the model."""

    def __init__(self) -> None:
        self._model: Any = None
        self._embeddings: Any = None
        self._layers: Any = None
        self._norm: Any = None
        self._n_layers: int | None = None
        self._device: Any = None
        self._dtype: Any = None
        self._cfg: LoadConfig | None = None
        self._preprocess = "per_request"
        self._inputs: list[Any] | None = None
        self._sync: Any = None

    def _require_loaded(self) -> LoadConfig:
        if self._model is None or self._cfg is None:
            raise RuntimeError("load() must run first")
        return self._cfg

    def _processor(self) -> Any:
        from transformers import AutoImageProcessor

        fam = self._require_loaded().family
        return AutoImageProcessor.from_pretrained(fam.model_id, revision=fam.revision, local_files_only=True)

    def _to_model(self, pixels: Any) -> Any:
        """Copy pixels to the model device in the dtype of the model weights."""
        return pixels.to(device=self._device, dtype=self._dtype)

    def _synthetic_pixels(self, shape: tuple[int, ...], seed: int) -> Any:
        """Seeded random normalized pixels of the given shape."""
        import torch

        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))

    def _dataset_pixels(self, n: int, seed: int, processor: Any) -> Any:
        """N images of dataset_dir chosen by a seeded shuffle, through the image processor of the model."""
        from PIL import Image

        files = image_files(self.family, self._require_loaded())
        images = []
        for i in pick_indices(len(files), n, seed):
            with Image.open(files[i]) as img:
                images.append(img.convert("RGB"))
        return processor(images=images, return_tensors="pt")["pixel_values"]

    def _layer_kwargs(self, pixels: Any) -> dict[str, Any]:
        """Return the per-request keyword arguments of every layer, computed once with the embeddings."""
        return {}

    def _embed(self, state: VisionEncoderState) -> tuple[Any, dict[str, Any]]:
        """Segment 0: the embeddings and the per-request layer arguments."""
        import torch

        with torch.no_grad():
            return self._embeddings(state.pixels), self._layer_kwargs(state.pixels)

    def _layer(self, state: VisionEncoderState, i: int) -> Any:
        """Encoder layer i on the running hidden state; returns the new hidden state."""
        import torch

        with torch.no_grad():
            return layer_output(self._layers[i](state.hidden, **state.layer_kwargs))

    def _head(self, state: VisionEncoderState, reached: int) -> float:
        """The final norm on the class token of checkpoint reached; the sum of the result is the D2H."""
        import torch

        with torch.no_grad():
            pooled = self._norm(state.hiddens[reached][:, 0, :])
            return pooled.float().sum().item()

    # ---- FamilyAdapter
    def load(self, exits: tuple[int, ...], cfg: LoadConfig) -> dict[str, object]:
        """Load the model from the HF cache, find its layers and final norm, compile the layers."""
        check_exits(self.family, exits, None)
        if cfg.input_source == "dataset":
            image_files(self.family, cfg)  # fail before the model loads
        use_hf_home(cfg.hf_home)
        compile_state = setup_compile(cfg.family.compile)
        t0 = time.perf_counter()
        model = _load_model(cfg.family)
        self._embeddings = find_attribute(model, ("embeddings",))
        self._layers = find_attribute(model, self.layer_paths)
        self._norm = find_attribute(model, (self.final_norm,))
        self._n_layers = len(self._layers)
        check_exits(self.family, exits, self._n_layers)
        weight = next(model.parameters())
        self._device, self._dtype = weight.device, weight.dtype
        compiled = _compile_per_layer(self._layers, compile_state == "on")
        self._sync = make_sync(cfg.session.sync)
        self._model, self._cfg = model, cfg
        return {
            "load_s": time.perf_counter() - t0,
            "n_layers": self._n_layers,
            "compiled_layers": compiled,
            "compile": compile_state,
        }

    def make_inputs(self, n: int, seed: int, mode: str) -> None:
        """Build n pixel tensors of LoadConfig.input_source; "preload" moves them to the GPU now."""
        check_inputs(n, mode)
        cfg = self._require_loaded()
        processor = self._processor()
        want = (n, self._model.config.num_channels, *processor_pixel_size(processor))
        if cfg.input_source == "dataset":
            pixels = self._dataset_pixels(n, seed, processor)
        else:
            pixels = self._synthetic_pixels(want, seed)
        if tuple(pixels.shape) != want:
            raise ValueError(f"pixel batch shape {tuple(pixels.shape)}, expected {want}")
        if mode == "preload":
            pixels = self._to_model(pixels)
        self._preprocess = mode
        self._inputs = [pixels[i : i + 1] for i in range(n)]

    def checkpoints(self, exit: int) -> list[int]:
        """Return the layer checkpoints of an exit."""
        ckpts = default_checkpoints(self.family, exit)
        check_exits(self.family, (exit,), self._n_layers)
        return ckpts

    def begin(self, input_idx: int, exit: int) -> VisionEncoderState:
        """Start a request; "per_request" does the H2D copy of the pixel tensor here."""
        if self._inputs is None:
            raise RuntimeError("make_inputs() must run before begin()")
        check_index(input_idx, len(self._inputs))
        check_exits(self.family, (exit,), self._n_layers)
        pixels = self._inputs[input_idx]
        if self._preprocess == "per_request":  # the per-request host work: H2D copy of the pixels
            pixels = self._to_model(pixels)
        return VisionEncoderState(exit, pixels, default_checkpoints(self.family, exit))

    def advance(self, state: VisionEncoderState, ckpt: int) -> None:
        """Run the embeddings (first call) and the encoder layers up to and including layer ckpt."""
        if not is_plain_int(ckpt) or ckpt not in state.ckpts or ckpt < state.n_done:
            raise ValueError(
                f"ckpt {ckpt!r} must be a checkpoint of {state.ckpts} after layer {state.n_done - 1}"
            )
        if state.hidden is None:
            state.hidden, state.layer_kwargs = self._embed(state)
        for i in range(state.n_done, ckpt + 1):
            state.hidden = self._layer(state, i)
            state.n_done = i + 1
        state.hiddens[ckpt] = state.hidden

    def sync(self) -> None:
        """Block until the queued GPU work finished."""
        if self._sync is None:
            raise RuntimeError("load() must run before sync()")
        self._sync()

    def finish(self, state: VisionEncoderState, reached: int | None) -> object:
        """Run the final norm at checkpoint reached (one advanced to) and a small D2H; None does nothing."""
        if reached is None:
            return None
        if not is_plain_int(reached) or reached not in state.hiddens:
            raise ValueError(f"reached {reached!r} is not a checkpoint advanced to: {sorted(state.hiddens)}")
        return self._head(state, reached)

    def mem_stats(self) -> dict[str, float | None]:
        """Return torch_reserved_mb, torch_peak_alloc_mb and rss_mb."""
        return mem_stats()

    def reset_peak(self) -> None:
        """Reset the CUDA peak-allocation counter."""
        reset_peak()
