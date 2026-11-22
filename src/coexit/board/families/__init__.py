"""Family registry and the torch helpers every adapter shares (legacy exp2/serve/families.py:1-147, build 7cd1616).

Adapter convention (one module per family, see coexit.board.families.base for the protocol)::

    module  coexit.board.families.<family>
    class   <Family>Adapter   (BertAdapter, LlamaAdapter, YoloAdapter)
    ctor    no arguments; the server passes a LoadConfig to adapter.load(exits, cfg)

Each adapter class names the files of its model code (``code_files``) and its weights file (``weights_file``),
relative to the board checkout ``LoadConfig.code_dir``. `code_input` measures them for Plan.inputs.code and
`check_code` fails before the first condition on a missing dir, a missing file or a sha mismatch.
The fake adapter (coexit.board.families.fake) is not in the registry: it needs a spec and a clock.
torch is imported only inside functions, so importing this package never loads torch.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from coexit.board.families.base import FamilyAdapter, LoadConfig
from coexit.core.config import canonical_json
from coexit.core.records import CodeInput
from coexit.core.request_types import EXIT_RANGE, FAMILIES, ContractError, InputError
from coexit.shared.files import sha256_file

log = logging.getLogger(__name__)

ADAPTER_CLASSES = {f: (f"coexit.board.families.{f}", f"{f.capitalize()}Adapter") for f in FAMILIES}
"""family -> (module, class) of its real adapter."""
SYNC_MODES = ("event", "spin")
PREPROCESS_MODES = ("per_request", "preload")
_THREADS_ENV = "TORCHINDUCTOR_COMPILE_THREADS"
_KIB = 1024.0  # bytes per KiB; memory is reported in MiB as in the legacy rows (families.py:16)


def adapter_class(family: str) -> type[Any]:
    """Return the adapter class of a family; imports only that family's module."""
    if family not in ADAPTER_CLASSES:
        raise ContractError(f"unknown family {family!r}; expected one of {sorted(ADAPTER_CLASSES)}")
    module_name, class_name = ADAPTER_CLASSES[family]
    return getattr(importlib.import_module(module_name), class_name)


def get_adapter(family: str) -> FamilyAdapter:
    """Return a fresh, unloaded real adapter of a family."""
    return adapter_class(family)()


# --- model code and weights of a board checkout (PLAN_v1 sec. 5.2) -------------------------------------------
def code_root(family: str, cfg: LoadConfig) -> Path | None:
    """Return the code checkout of a family, or None when it needs none (llama).

    Raises:
        InputError: The dir, a code file or the weights file is missing.
    """
    cls = adapter_class(family)
    needed = [*cls.code_files, *([cls.weights_file] if cls.weights_file else [])]
    if not needed:
        return None
    if cfg.code_dir is None or not Path(cfg.code_dir).is_dir():
        raise InputError(
            f"{family}: model code dir {cfg.code_dir!r} is missing (board_local code_dirs.{family})"
        )
    root = Path(cfg.code_dir)
    missing = [name for name in needed if not (root / name).is_file()]
    if missing:
        raise InputError(f"{family}: missing in {root}: {missing}")
    return root


def _git_commit(root: Path) -> str | None:
    """Return the HEAD commit of the git checkout that holds root, or None when there is none."""
    try:
        cmd = ["git", "-C", str(root), "rev-parse", "HEAD"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def code_input(family: str, cfg: LoadConfig) -> CodeInput:
    """Measure the code and weights a family server loads on this board (one Plan.inputs.code entry).

    code_sha256 is the sha256 of the canonical JSON {relative path: sha256 of the file} of ``code_files``.
    """
    root = code_root(family, cfg)
    if root is None:
        return CodeInput(revision=cfg.family.revision)
    cls = adapter_class(family)
    shas = {name: sha256_file(root / name) for name in cls.code_files}
    return CodeInput(
        revision=cfg.family.revision,
        code_commit=_git_commit(root),
        code_sha256=hashlib.sha256(canonical_json(shas).encode("ascii")).hexdigest() if shas else None,
        weights_sha256=sha256_file(root / cls.weights_file) if cls.weights_file else None,
    )


def check_code(family: str, cfg: LoadConfig, expected: CodeInput) -> CodeInput:
    """Return the measured entry after comparing every pinned (non-None) field of the plan with it.

    Raises:
        InputError: A dir or file is missing, or a pinned field differs from the board.
    """
    got = code_input(family, cfg)
    bad = [
        f"{key}: plan {want!r}, board {getattr(got, key)!r}"
        for key, want in expected.model_dump().items()
        if want is not None and getattr(got, key) != want
    ]
    if bad:
        raise InputError(f"{family}: model inputs differ from the plan: " + "; ".join(bad))
    return got


def use_hf_home(hf_home: str | None) -> None:
    """Point the Hugging Face cache at hf_home (BoardLocal.hf_home); None keeps the default cache.

    Raises:
        RuntimeError: huggingface_hub is already imported with another HF_HOME (the path would be ignored).
    """
    if hf_home is None:
        return
    if "huggingface_hub" in sys.modules and os.environ.get("HF_HOME") != hf_home:
        raise RuntimeError("HF_HOME must be set before huggingface_hub is imported")
    os.environ["HF_HOME"] = hf_home


# --- argument checks shared by the adapters ------------------------------------------------------------------
def is_plain_int(x: object) -> bool:
    """Return True for an int that is not a bool."""
    return isinstance(x, int) and not isinstance(x, bool)


def check_exits(family: str, exits: Sequence[int], n_layers: int | None) -> None:
    """Raise ValueError unless exits is non-empty and every exit is in range (n_layers - 1 once loaded)."""
    if not exits:
        raise ValueError("load() needs at least one exit")
    lo, hi = EXIT_RANGE[family]
    hi = hi if n_layers is None else n_layers - 1
    for e in exits:
        if not is_plain_int(e) or not lo <= e <= hi:
            raise ValueError(f"{family} exit {e!r} outside {lo}..{hi}")


def check_inputs(n: int, mode: str) -> None:
    """Raise ValueError unless n is a positive int and mode is a preprocess mode."""
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"preprocess mode {mode!r} not in {PREPROCESS_MODES}")
    if not is_plain_int(n) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")


def check_index(input_idx: int, size: int) -> None:
    """Raise ValueError unless input_idx is an int in 0..size - 1."""
    if not is_plain_int(input_idx) or not 0 <= input_idx < size:
        raise ValueError(f"input_idx {input_idx!r} outside 0..{size - 1}")


# --- compile setup (legacy families.py:34-85) -----------------------------------------------------------------
def _force_single_thread_inductor() -> None:
    """Compile in-process: on Tegra the parallel inductor workers fail to pickle '_thread.RLock'."""
    os.environ[_THREADS_ENV] = "1"
    try:
        import torch._inductor.config as ind

        ind.compile_threads = 1
    except ImportError as e:  # torch or inductor absent: the env var alone is still set
        log.warning("inductor_single_thread_skipped", extra={"fields": {"error": str(e)}})


def _compile_smoke_ok() -> bool:
    """Try to torch.compile a trivial kernel; True only if it runs end to end."""
    try:
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"

        @torch.compile
        def _f(x: Any) -> Any:
            return x * 2 + 1

        _f(torch.randn(2, device=dev))
        return True
    except Exception as e:  # noqa: BLE001  any compile or kernel error means "no compile"; it is logged
        log.warning("compile_smoke_failed", extra={"fields": {"error": f"{type(e).__name__}: {e}"}})
        return False


def setup_compile(want: str) -> str:
    """Return the compile state for FamilyConfig.compile: "on", "eager_fallback" or "off".

    "off" never compiles. "on" and "eager_fallback" run a smoke test and return "on" when it passes. When it fails,
    "eager_fallback" returns "eager_fallback" (eager layers) and "on" raises.

    Raises:
        RuntimeError: want is "on" and the smoke test failed.
    """
    if want == "off":
        return "off"
    _force_single_thread_inductor()
    ok = _compile_smoke_ok()
    if not ok and want == "on":
        raise RuntimeError(
            "torch.compile smoke test failed (pin triton to torch, or set compile 'eager_fallback')"
        )
    state = "on" if ok else "eager_fallback"
    log.info("compile_setup", extra={"fields": {"want": want, "state": state}})
    return state


# --- GPU sync (legacy families.py:88-111) ---------------------------------------------------------------------
def make_sync(mode: str) -> Callable[[], None]:
    """Return a callable that blocks until the queued GPU work finished; it does nothing without CUDA.

    "event": torch.cuda.Event(blocking=True), the CPU thread sleeps. "spin": torch.cuda.synchronize.
    """
    if mode not in SYNC_MODES:
        raise ValueError(f"sync mode {mode!r} not in {SYNC_MODES}")
    import torch

    if not torch.cuda.is_available():
        return lambda: None
    if mode == "spin":
        return torch.cuda.synchronize
    event = torch.cuda.Event(blocking=True)

    def sync() -> None:
        event.record()
        event.synchronize()

    return sync


# --- memory (legacy families.py:114-147) ----------------------------------------------------------------------
def rss_mb() -> float | None:
    """Return the resident set size of this process in MiB, or None where /proc is unavailable."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / _KIB
    return None


def mem_stats() -> dict[str, float | None]:
    """Return torch_reserved_mb, torch_peak_alloc_mb (0.0 without CUDA) and rss_mb."""
    import torch

    cuda = torch.cuda.is_available()
    mib = _KIB * _KIB
    return {
        "torch_reserved_mb": torch.cuda.memory_reserved() / mib if cuda else 0.0,
        "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / mib if cuda else 0.0,
        "rss_mb": rss_mb(),
    }


def reset_peak() -> None:
    """Reset the CUDA peak-allocation counter."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
