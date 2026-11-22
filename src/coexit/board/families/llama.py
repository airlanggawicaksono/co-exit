"""LLaMA-3.2-1B family adapter (legacy exp2/serve/fam_llama.py:1-235, build 7cd1616).

One request = a fixed prompt of FamilyConfig.prompt_tokens tokens, then ids.LLAMA_TOKENS greedy tokens through the
first (exit + 1) layers. Token 1 is the prefill; the later tokens are single-token decode steps with a KV cache.
A checkpoint is a token count, so ``advance(state, k)`` runs tokens until k are done. There is no separate head:
every token step ends in lm_head, so ``finish`` only reads the tokens back. EOS is ignored (always all tokens).
A failing decode step raises; there is no recompute fallback.

Board inputs (PLAN_v1 sec. 5.2), all from LoadConfig:
    model        transformers AutoModelForCausalLM, FamilyConfig.model_id at FamilyConfig.revision, bf16, from the
                 HF cache (hf_home) with local_files_only=True, so the gated model needs no token at run time.
                 The head is base.lm_head at every exit.
    code_dir     none (the model code is transformers).
    dataset_dir  the HF datasets cache of abisee/cnn_dailymail 3.0.0 (input_source "dataset"); None = default.
torch, transformers and datasets are imported inside functions only.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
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
from coexit.core.config import FamilyConfig
from coexit.core.request_types import LLAMA_TOKENS, ContractError, default_checkpoints

DTYPE = "bfloat16"
DATASET = ("abisee/cnn_dailymail", "3.0.0", "test")  # name, config, split (legacy fam_llama.py:127)


@contextlib.contextmanager
def _truncate_layers_at(base: Any, force_exit: int) -> Iterator[None]:
    """Expose only the first (force_exit + 1) layers to base.model.forward, then restore.

    Swapping base.model.layers and config.num_hidden_layers keeps one set of (compiled) layer modules for every
    exit, so changing exit does not recompile. The sliced layers keep their layer_idx 0..k, so a KV cache built
    under this view stays valid across calls.
    """
    from torch import nn

    full_layers = base.model.layers
    full_n = base.config.num_hidden_layers
    base.model.layers = nn.ModuleList(list(full_layers)[: force_exit + 1])
    base.config.num_hidden_layers = force_exit + 1
    try:
        yield
    finally:
        base.model.layers = full_layers
        base.config.num_hidden_layers = full_n


def _compile_per_layer(base: Any, enable: bool) -> int:
    """Wrap each decoder layer in torch.compile (shared by every exit); return the layer count."""
    if not enable:
        return 0
    import torch

    for i in range(len(base.model.layers)):
        base.model.layers[i] = torch.compile(base.model.layers[i])
    return len(base.model.layers)


def _build_model(family: FamilyConfig) -> Any:
    """Load the causal LM from the HF cache straight onto the GPU, eval, no gradients."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {
        "torch_dtype": getattr(torch, DTYPE),
        "revision": family.revision,
        "local_files_only": True,
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}  # straight onto the GPU: no CPU staging, no offload
        # device_map triggers a one-shot allocation of the whole model; with other servers resident it fails on
        # the board as "NVML_SUCCESS == r INTERNAL ASSERT FAILED" (2026-10-20). Load tensor by tensor instead.
        import transformers.modeling_utils as mu

        if hasattr(mu, "caching_allocator_warmup"):
            mu.caching_allocator_warmup = lambda *a, **k: None
    base = AutoModelForCausalLM.from_pretrained(family.model_id, **kwargs).eval()
    for p in base.parameters():
        p.requires_grad = False
    return base


class LlamaState:
    """Per-request state: prompt ids, KV cache, last token and the generated tokens."""

    __slots__ = ("exit", "ids", "last", "n_done", "past", "tokens")

    def __init__(self, exit: int, ids: Any) -> None:
        self.exit = exit
        self.ids = ids
        self.n_done = 0
        self.past: Any = None
        self.last: Any = None
        self.tokens: list[Any] = []


class LlamaAdapter:
    """LLaMA-3.2-1B behind the exit server (FamilyAdapter)."""

    family = "llama"
    code_files = ()
    weights_file = None

    def __init__(self) -> None:
        self._base: Any = None
        self._n_layers: int | None = None
        self._device: Any = None
        self._cfg: LoadConfig | None = None
        self._preprocess = "per_request"
        self._inputs: list[Any] | None = None
        self._sync: Any = None

    def _require_loaded(self) -> LoadConfig:
        if self._base is None or self._cfg is None:
            raise RuntimeError("load() must run first")
        return self._cfg

    def _prompt_tokens(self) -> int:
        n = self._require_loaded().family.prompt_tokens
        if n is None:
            raise ContractError("families.llama.prompt_tokens is not set")
        return n

    def _tokenizer(self) -> Any:
        from transformers import AutoTokenizer

        fam = self._require_loaded().family
        return AutoTokenizer.from_pretrained(fam.model_id, revision=fam.revision, local_files_only=True)

    def _synthetic_ids(self, n: int, seed: int) -> Any:
        """N random prompts below the first special token id (Llama-3: 128000)."""
        import torch

        gen = torch.Generator().manual_seed(seed)
        high = min(self._base.config.vocab_size, min(self._tokenizer().all_special_ids))
        return torch.randint(0, high, (n, self._prompt_tokens()), generator=gen)

    def _dataset_ids(self, n: int, seed: int) -> Any:
        """N rows of exactly prompt_tokens real-text token ids (CNN/DailyMail), shape (n, prompt_tokens)."""
        import torch
        from datasets import load_dataset

        want, tok = self._prompt_tokens(), self._tokenizer()
        name, config, split = DATASET
        ds = load_dataset(name, config, split=split, cache_dir=self._require_loaded().dataset_dir)
        rows = []
        for ex in ds.shuffle(seed=seed):
            ids = tok(ex["article"], truncation=True, max_length=want).input_ids
            if len(ids) == want:
                rows.append(ids)
            if len(rows) == n:
                return torch.tensor(rows, dtype=torch.int64)
        raise RuntimeError(f"only {len(rows)} articles with {want}+ tokens, need {n}")

    def _step(self, state: LlamaState) -> None:
        """Token n_done + 1: the prefill on the first call, one decode token after that."""
        import torch

        with torch.no_grad():
            cur = state.ids if state.n_done == 0 else state.last
            out = self._base.model(
                input_ids=cur, past_key_values=state.past, use_cache=True, return_dict=True
            )
            state.past = out.past_key_values
            logits = self._base.lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :]
            state.last = logits.argmax(dim=-1, keepdim=True)  # stays on the device: no host sync per token
        state.tokens.append(state.last)
        state.n_done += 1

    # ---- FamilyAdapter
    def load(self, exits: tuple[int, ...], cfg: LoadConfig) -> dict[str, object]:
        """Load the model from the HF cache and compile the decoder layers."""
        check_exits(self.family, exits, None)
        use_hf_home(cfg.hf_home)
        compile_state = setup_compile(cfg.family.compile)
        t0 = time.perf_counter()
        self._base = _build_model(cfg.family)
        self._n_layers = len(self._base.model.layers)
        check_exits(self.family, exits, self._n_layers)
        self._device = next(self._base.parameters()).device
        compiled = _compile_per_layer(self._base, compile_state == "on")
        self._sync = make_sync(cfg.session.sync)
        self._cfg = cfg
        return {
            "load_s": time.perf_counter() - t0,
            "n_layers": self._n_layers,
            "compiled_layers": compiled,
            "compile": compile_state,
        }

    def make_inputs(self, n: int, seed: int, mode: str) -> None:
        """Build n prompts of LoadConfig.input_source; "preload" moves them to the GPU now."""
        check_inputs(n, mode)
        cfg = self._require_loaded()
        ids = self._dataset_ids(n, seed) if cfg.input_source == "dataset" else self._synthetic_ids(n, seed)
        want = (n, self._prompt_tokens())
        if tuple(ids.shape) != want:
            raise ValueError(f"prompt ids shape {tuple(ids.shape)}, expected {want}")
        if mode == "preload":
            ids = ids.to(self._device)
        self._preprocess = mode
        self._inputs = list(ids.view(n, 1, want[1]))

    def checkpoints(self, exit: int) -> list[int]:
        """Return the token checkpoints of an exit."""
        check_exits(self.family, (exit,), self._n_layers)
        return default_checkpoints(self.family, exit)

    def begin(self, input_idx: int, exit: int) -> LlamaState:
        """Start a request; "per_request" does the H2D copy of the prompt here."""
        if self._inputs is None:
            raise RuntimeError("make_inputs() must run before begin()")
        check_index(input_idx, len(self._inputs))
        check_exits(self.family, (exit,), self._n_layers)
        ids = self._inputs[input_idx]
        if self._preprocess == "per_request":
            ids = ids.to(self._device)  # the per-request host work: H2D copy of the prompt
        return LlamaState(exit, ids)

    def advance(self, state: LlamaState, ckpt: int) -> None:
        """Run tokens until ckpt are done."""
        if not is_plain_int(ckpt) or not state.n_done < ckpt <= LLAMA_TOKENS:
            raise ValueError(f"ckpt {ckpt!r} must be an int in ({state.n_done}, {LLAMA_TOKENS}]")
        with _truncate_layers_at(self._base, state.exit):
            while state.n_done < ckpt:
                self._step(state)

    def sync(self) -> None:
        """Block until the queued GPU work finished."""
        if self._sync is None:
            raise RuntimeError("load() must run before sync()")
        self._sync()

    def finish(self, state: LlamaState, reached: int | None) -> object:
        """Read the first reached generated token ids back to the host (small D2H); None does nothing."""
        if reached is None:
            return None
        if not is_plain_int(reached) or not 1 <= reached <= state.n_done:
            raise ValueError(f"reached {reached!r} outside 1..{state.n_done}")
        import torch

        return torch.cat(state.tokens[:reached], dim=1)[0].tolist()

    def mem_stats(self) -> dict[str, float | None]:
        """Return torch_reserved_mb, torch_peak_alloc_mb and rss_mb."""
        return mem_stats()

    def reset_peak(self) -> None:
        """Reset the CUDA peak-allocation counter."""
        reset_peak()
