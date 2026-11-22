"""Adapter protocol: what the exit server needs from one model family (legacy contracts.py:972-986, K6).

The server creates an adapter without arguments and calls `load` once, then `make_inputs` once. One request
runs as ``begin`` -> ``advance`` for each checkpoint in order -> ``finish``. The server stops at the first late
checkpoint, so ``finish`` runs the head of the last ON-TIME checkpoint, not of the latest one. The real adapters
(coexit.board.families.bert, llama, yolo) import torch only inside their methods, never at module import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from coexit.core.config import FamilyConfig, SessionConfig


@dataclass(frozen=True, slots=True)
class LoadConfig:
    """What `FamilyAdapter.load` reads: the family and session config, and the board paths of the family."""

    family: FamilyConfig
    session: SessionConfig
    code_dir: str | None
    """Model code checkout (BoardLocal.code_dirs); None when the family needs none (llama)."""
    dataset_dir: str | None
    """Input data (BoardLocal.dataset_dirs); None for synthetic inputs."""
    hf_home: str | None
    input_source: Literal["dataset", "synthetic"]


class FamilyAdapter(Protocol):
    """One model family behind the exit server. Exits and checkpoints follow coexit.core.request_types."""

    family: str

    def load(self, exits: tuple[int, ...], cfg: LoadConfig) -> dict[str, object]:
        """Load the model, compile and warm the given exits; return a load report (e.g. missing keys)."""

    def make_inputs(self, n: int, seed: int, mode: str) -> None:
        """Prepare n inputs chosen with seed; mode "per_request" keeps them on the host, "preload" on the GPU."""

    def checkpoints(self, exit: int) -> list[int]:
        """Return the checkpoints of an exit; equals coexit.core.request_types.default_checkpoints(family, exit)."""

    def begin(self, input_idx: int, exit: int) -> object:
        """Start one request on input input_idx; per-request host preprocessing happens here."""

    def advance(self, state: object, ckpt: int) -> None:
        """Run every segment up to checkpoint ckpt and keep the state of every checkpoint reached."""

    def sync(self) -> None:
        """Block until the queued GPU work has finished."""

    def finish(self, state: object, reached: int | None) -> object:
        """Run the head at checkpoint reached and copy a small result to the host; None does nothing."""

    def mem_stats(self) -> dict[str, float | None]:
        """Return torch_reserved_mb, torch_peak_alloc_mb and rss_mb."""

    def reset_peak(self) -> None:
        """Reset the peak-allocation counter of torch_peak_alloc_mb."""
