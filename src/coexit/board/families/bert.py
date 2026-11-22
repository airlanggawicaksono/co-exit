"""ElasticBERT-large family adapter (legacy exp2/serve/fam_bert.py:1-328, build 7cd1616).

One request = one SST-2 sentence padded to MAX_SEQ_LENGTH tokens, run through the first (exit + 1) encoder layers.
A checkpoint is a layer index. ``advance(state, c)`` runs the embeddings and the extended attention mask on the
first call, then the encoder layers up to and including layer c, and keeps the hidden state of every checkpoint
it reached. The server stops at the first late checkpoint, but that segment has already run, so
``finish(state, reached)`` reads the hidden state of the last on-time checkpoint: pooler[reached], classifier,
argmax().item(). A failing layer raises; there is no fallback path.

Board inputs (PLAN_v1 sec. 5.2), all from LoadConfig:
    code_dir     the ElasticBERT ``models`` folder of a board checkout (configuration_elasticbert.py and
                 modeling_elasticbert.py; not vendored, licence unknown). Its parent goes on sys.path.
    model        FamilyConfig.model_id at FamilyConfig.revision from the HF cache (hf_home), local files only.
                 Pretrained ElasticBERT-large with a random 2-class head: every exit costs the same as with a
                 fine-tuned head.
    dataset_dir  the GLUE SST-2 folder that holds dev.tsv (input_source "dataset").
torch and transformers are imported inside functions only.
"""

from __future__ import annotations

import csv
import importlib
import logging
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
    use_hf_home,
)
from coexit.board.families.base import LoadConfig
from coexit.core.config import FamilyConfig
from coexit.core.request_types import InputError, default_checkpoints

log = logging.getLogger(__name__)

NUM_LABELS = 2  # SST-2
MAX_SEQ_LENGTH = (
    128  # legacy benchmark_config/bert.py MAX_SEQ_LENGTH: the input length of every legacy BERT row
)
SST2_FILE = "dev.tsv"


# --- model loading (legacy fam_bert.py:45-131) ----------------------------------------------------------------
def _elasticbert(code_dir: Path) -> tuple[Any, Any]:
    """Return (ElasticBertConfig, ElasticBertForSequenceClassification) from the checkout package code_dir."""
    parent = str(code_dir.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    config = importlib.import_module(f"{code_dir.name}.configuration_elasticbert")
    modeling = importlib.import_module(f"{code_dir.name}.modeling_elasticbert")
    return config.ElasticBertConfig, modeling.ElasticBertForSequenceClassification


def _broadcast_pooler(model: Any) -> int:
    """Clone the one trained pooler into every empty pooler slot; return the number of slots filled.

    ElasticBert with num_output_layers=1 trains one pooler at current_pooler_num (= num_hidden_layers - 1) and
    leaves the other slots None. Every exit needs a pooler, so each empty slot gets a copy of the trained one.
    """
    enc = model.elasticbert.encoder
    pooler = getattr(enc, "pooler", None)
    src_idx = None if pooler is None else enc.current_pooler_num
    if src_idx is None or pooler[src_idx] is None:
        return 0
    src = pooler[src_idx]
    src_sd = src.state_dict()
    n_filled = 0
    for i in range(len(enc.pooler)):
        if i != src_idx and enc.pooler[i] is None:
            new_p = type(src)(model.config)
            new_p.load_state_dict(src_sd)
            enc.pooler[i] = new_p
            n_filled += 1
    if n_filled:
        log.info("pooler_broadcast", extra={"fields": {"source_slot": src_idx, "filled": n_filled}})
    return n_filled


def _load_model(family: FamilyConfig, code_dir: Path) -> Any:
    """Load ElasticBert with the full layer stack of the checkpoint (24 for large) on the GPU, eval, no grad.

    The exit is applied at run time by how far advance() goes, so one set of (compiled) layer modules serves
    every exit. num_hidden_layers stays at the native depth: forcing 12 broke elasticbert-large exits >= 12.
    """
    import torch

    config_cls, model_cls = _elasticbert(code_dir)
    pin = {"revision": family.revision, "local_files_only": True}
    cfg = config_cls.from_pretrained(family.model_id, num_labels=NUM_LABELS, num_output_layers=1, **pin)
    model = model_cls.from_pretrained(family.model_id, config=cfg, ignore_mismatched_sizes=True, **pin)
    _broadcast_pooler(model)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _check_poolers(model: Any, exits: tuple[int, ...]) -> None:
    """Raise unless every exit has a pooler module (a None slot would fail only at the first request)."""
    pooler = getattr(model.elasticbert.encoder, "pooler", None)
    if pooler is None:
        raise RuntimeError("the ElasticBERT checkpoint has no pooler modules")
    for e in exits:
        if e >= len(pooler) or pooler[e] is None:
            raise RuntimeError(f"no pooler for exit {e} after the broadcast ({len(pooler)} slots)")


def _compile_per_layer(enc: Any, enable: bool) -> int:
    """Wrap each encoder layer in torch.compile (shared by every exit); return the layer count."""
    if not enable:
        return 0
    import torch

    for i in range(len(enc.layer)):
        enc.layer[i] = torch.compile(enc.layer[i])
    return len(enc.layer)


# --- SST-2 input helpers (stdlib only, legacy fam_bert.py:134-155) --------------------------------------------
def read_sst2_sentences(path: Path) -> list[str]:
    """Return the sentences of a GLUE SST-2 tsv (header ``sentence<TAB>label``), raw: quotes are data."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        if not header or header[0] != "sentence":
            raise ValueError(f"{path}: expected a GLUE tsv with a 'sentence' header, got {header!r}")
        sentences = [row[0] for row in reader if row]
    if not sentences:
        raise ValueError(f"{path}: no sentences")
    return sentences


def pick_indices(total: int, n: int, seed: int) -> list[int]:
    """Return n row indices out of total: a seeded shuffle, repeated from the start when n > total."""
    if total < 1:
        raise ValueError("cannot pick from an empty pool")
    order = list(range(total))
    random.Random(seed).shuffle(order)
    return [order[i % total] for i in range(n)]


def _sst2_path(cfg: LoadConfig) -> Path:
    """Return dataset_dir/dev.tsv; InputError when it is missing."""
    path = Path(cfg.dataset_dir) / SST2_FILE if cfg.dataset_dir else None
    if path is None or not path.is_file():
        raise InputError(f"bert: SST-2 {SST2_FILE} not found in dataset dir {cfg.dataset_dir!r}")
    return path


class BertState:
    """Per-request state: input tensors, running hidden state and the hidden state of every checkpoint reached."""

    __slots__ = ("ckpts", "exit", "ext_mask", "hidden", "hiddens", "ids", "mask", "n_done", "types")

    def __init__(self, exit: int, inputs: tuple[Any, Any, Any], ckpts: list[int]) -> None:
        self.exit = exit
        self.ids, self.mask, self.types = inputs
        self.ckpts = ckpts
        self.hidden: Any = None  # output of the last finished layer; None until the embeddings ran
        self.ext_mask: Any = None
        self.n_done = 0  # layers finished
        self.hiddens: dict[int, Any] = {}  # checkpoint -> hidden state after that layer


class BertAdapter:
    """ElasticBERT-large behind the exit server (FamilyAdapter)."""

    family = "bert"
    code_files = ("configuration_elasticbert.py", "modeling_elasticbert.py")
    weights_file = None

    def __init__(self) -> None:
        self._model: Any = None
        self._n_layers: int | None = None
        self._device: Any = None
        self._cfg: LoadConfig | None = None
        self._preprocess = "per_request"
        self._inputs: list[tuple[Any, Any, Any]] | None = None
        self._sync: Any = None

    def _require_loaded(self) -> LoadConfig:
        if self._model is None or self._cfg is None:
            raise RuntimeError("load() must run first")
        return self._cfg

    def _tokenizer(self) -> Any:
        from transformers import BertTokenizer

        fam = self._require_loaded().family
        return BertTokenizer.from_pretrained(
            fam.model_id, do_lower_case=True, revision=fam.revision, local_files_only=True
        )

    def _synthetic_batch(self, n: int, seed: int) -> tuple[Any, Any, Any]:
        """N random token ids above every special token id of the tokenizer (legacy: above [MASK] = 103)."""
        import torch

        gen = torch.Generator().manual_seed(seed)
        vocab = self._model.config.vocab_size
        low = min(max(self._tokenizer().all_special_ids) + 1, vocab // 2)
        ids = torch.randint(low, vocab, (n, MAX_SEQ_LENGTH), generator=gen)
        return ids, torch.ones_like(ids), torch.zeros_like(ids)

    def _dataset_batch(self, n: int, seed: int) -> tuple[Any, Any, Any]:
        """N SST-2 dev sentences tokenized and padded to MAX_SEQ_LENGTH: (input_ids, attention_mask, types)."""
        sentences = read_sst2_sentences(_sst2_path(self._require_loaded()))
        picked = [sentences[i] for i in pick_indices(len(sentences), n, seed)]
        enc = self._tokenizer()(
            picked, max_length=MAX_SEQ_LENGTH, padding="max_length", truncation=True, return_tensors="pt"
        )
        return enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]

    def _embed(self, state: BertState) -> tuple[Any, Any]:
        """Segment 0: embeddings and the extended attention mask."""
        import torch

        with torch.no_grad():
            bert = self._model.elasticbert
            hidden = bert.embeddings(input_ids=state.ids, position_ids=None, token_type_ids=state.types)
            return hidden, bert.get_extended_attention_mask(state.mask, state.ids.shape)

    def _layer(self, state: BertState, i: int) -> Any:
        """Encoder layer i on the running hidden state; returns the new hidden state."""
        import torch

        with torch.no_grad():
            return self._model.elasticbert.encoder.layer[i](state.hidden, state.ext_mask, False)[0]

    def _head(self, state: BertState, reached: int) -> int:
        """pooler[reached] and the classifier on the hidden state of checkpoint reached; the class id is the D2H."""
        import torch

        with torch.no_grad():
            pooled = self._model.elasticbert.encoder.pooler[reached](state.hiddens[reached])
            logits = self._model.classifier(pooled)
            return int(logits.argmax(dim=-1).item())

    # ---- FamilyAdapter
    def load(self, exits: tuple[int, ...], cfg: LoadConfig) -> dict[str, object]:
        """Load the model from the checkout and the HF cache, check the poolers, compile the layers."""
        check_exits(self.family, exits, None)
        code_dir = code_root(self.family, cfg)
        assert code_dir is not None  # bert has code files, so code_root returns a dir or raises
        if cfg.input_source == "dataset":
            _sst2_path(cfg)  # fail before the model loads
        use_hf_home(cfg.hf_home)
        compile_state = setup_compile(cfg.family.compile)
        t0 = time.perf_counter()
        self._model = _load_model(cfg.family, code_dir)
        self._n_layers = len(self._model.elasticbert.encoder.layer)
        check_exits(self.family, exits, self._n_layers)
        _check_poolers(self._model, exits)
        self._device = next(self._model.parameters()).device
        compiled = _compile_per_layer(self._model.elasticbert.encoder, compile_state == "on")
        self._sync = make_sync(cfg.session.sync)
        self._cfg = cfg
        return {
            "load_s": time.perf_counter() - t0,
            "n_layers": self._n_layers,
            "compiled_layers": compiled,
            "compile": compile_state,
        }

    def make_inputs(self, n: int, seed: int, mode: str) -> None:
        """Tokenize n inputs of LoadConfig.input_source; "preload" moves them to the GPU now."""
        check_inputs(n, mode)
        cfg = self._require_loaded()
        build = self._dataset_batch if cfg.input_source == "dataset" else self._synthetic_batch
        ids, mask, types = build(n, seed)
        for name, t in (("input_ids", ids), ("attention_mask", mask), ("token_type_ids", types)):
            if tuple(t.shape) != (n, MAX_SEQ_LENGTH):
                raise ValueError(f"{name} shape {tuple(t.shape)}, expected {(n, MAX_SEQ_LENGTH)}")
        if mode == "preload":
            ids, mask, types = (t.to(self._device) for t in (ids, mask, types))
        self._preprocess = mode
        self._inputs = [(ids[i : i + 1], mask[i : i + 1], types[i : i + 1]) for i in range(n)]

    def checkpoints(self, exit: int) -> list[int]:
        """Return the layer checkpoints of an exit."""
        check_exits(self.family, (exit,), self._n_layers)
        return default_checkpoints(self.family, exit)

    def begin(self, input_idx: int, exit: int) -> BertState:
        """Start a request; "per_request" does the H2D copy of the three input tensors here."""
        if self._inputs is None:
            raise RuntimeError("make_inputs() must run before begin()")
        check_index(input_idx, len(self._inputs))
        check_exits(self.family, (exit,), self._n_layers)
        inputs = self._inputs[input_idx]
        if self._preprocess == "per_request":  # the per-request host work: H2D copy of the three tensors
            inputs = tuple(t.to(self._device) for t in inputs)
        return BertState(exit, inputs, default_checkpoints(self.family, exit))

    def advance(self, state: BertState, ckpt: int) -> None:
        """Run the embeddings (first call) and the encoder layers up to and including layer ckpt."""
        if not is_plain_int(ckpt) or ckpt not in state.ckpts or ckpt < state.n_done:
            raise ValueError(
                f"ckpt {ckpt!r} must be a checkpoint of {state.ckpts} after layer {state.n_done - 1}"
            )
        if state.hidden is None:
            state.hidden, state.ext_mask = self._embed(state)
        for i in range(state.n_done, ckpt + 1):
            state.hidden = self._layer(state, i)
            state.n_done = i + 1
        state.hiddens[ckpt] = state.hidden

    def sync(self) -> None:
        """Block until the queued GPU work finished."""
        if self._sync is None:
            raise RuntimeError("load() must run before sync()")
        self._sync()

    def finish(self, state: BertState, reached: int | None) -> object:
        """Run the head at checkpoint reached (one the request advanced to) and a small D2H; None does nothing."""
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
