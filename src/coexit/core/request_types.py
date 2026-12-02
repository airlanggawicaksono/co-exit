"""Model facts: families, exit ranges, checkpoints, depth, completion, the truncation outcome and the errors.

Pure Python 3.10, standard library only. Every other module imports this one, so the shared errors live here.
Ported from the legacy exp2/contracts.py of build 7cd1616 (:334-337, :364, :402-416, :552-640); the vision
family is dropped.

Truncation (legacy K7): a segment that crosses the deadline still runs on the GPU and its checkpoint time is
recorded, then the server stops. The head for ``reached`` runs after the decision and is not charged to the
deadline. expired_in_queue and miss have completion 0.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# Inclusive exit indices. bert, llama, yolo come first, in the legacy contracts.FAMILIES order: the plans of the
# paper keep their order. The vision encoders (base size, 12 layers) follow.
EXIT_RANGE = {
    "bert": (0, 23),
    "llama": (0, 15),
    "yolo": (0, 5),
    "dinov2": (0, 11),
    "dinov3": (0, 11),
    "vit": (0, 11),
}
# What a checkpoint of the family is: an encoder layer, an exit head or a generated token.
CHECKPOINT_KIND = {
    "bert": "layers",
    "llama": "tokens",
    "yolo": "exit_heads",
    "dinov2": "layers",
    "dinov3": "layers",
    "vit": "layers",
}
FAMILIES = tuple(EXIT_RANGE)
YOLO_EXIT_MAX_DEPTH = {0: 7, 1: 8, 2: 9, 3: 15, 4: 18, 5: 21}  # AnyTimeYolo/src/benchmark.py:51
LLAMA_TOKENS, LLAMA_PROMPT_TOKENS, BERT_CKPT_STRIDE = 32, 128, 4
_TYPE_ID = re.compile(r"([a-z][a-z0-9]*):(\d+)")
if set(CHECKPOINT_KIND) != set(EXIT_RANGE):
    raise RuntimeError("CHECKPOINT_KIND and EXIT_RANGE must name the same families")


class ContractError(ValueError):
    """A value violates a contract (schema, enum, range or cross-field rule)."""


class ClockError(RuntimeError):
    """A board clock or power-mode write was refused or did not read back."""


class HeldOutError(ValueError):
    """A slowdown fit received a row with split == "heldout"."""


class InputError(RuntimeError):
    """An input file of a run does not match the sha256 that the plan records."""


def _check_family_exit(family: str, exit: int) -> None:
    if family not in EXIT_RANGE:
        raise ContractError(f"family: {family!r} not in {FAMILIES}")
    if not isinstance(exit, int) or isinstance(exit, bool):
        raise ContractError(f"exit: expected int, got {exit!r}")
    lo, hi = EXIT_RANGE[family]
    if not lo <= exit <= hi:
        raise ContractError(f"exit: {family} exit {exit} outside {lo}..{hi}")


def type_id(family: str, exit: int) -> str:
    """Return the type id ``"<family>:<exit>"`` after checking the exit range."""
    _check_family_exit(family, exit)
    return f"{family}:{exit}"


def parse_type_id(text: str) -> tuple[str, int]:
    """Split ``"<family>:<exit>"`` into (family, exit); ContractError if it is malformed or out of range."""
    match = _TYPE_ID.fullmatch(text) if isinstance(text, str) else None
    if not match:
        raise ContractError(f"type_id: cannot parse {text!r} (expected '<family>:<exit>')")
    family, exit = match.group(1), int(match.group(2))
    _check_family_exit(family, exit)
    return family, exit


def backbone_depth(family: str, exit: int) -> int:
    """Return the backbone depth reached at ``exit``: bert and llama exit + 1, yolo YOLO_EXIT_MAX_DEPTH + 1."""
    _check_family_exit(family, exit)
    if family == "yolo":
        return YOLO_EXIT_MAX_DEPTH[exit] + 1
    return exit + 1


def default_checkpoints(family: str, exit: int) -> list[int]:
    """Return the checkpoints a request of this type passes: layers, exit heads or tokens (CHECKPOINT_KIND)."""
    _check_family_exit(family, exit)
    kind = CHECKPOINT_KIND[family]
    if kind == "layers":
        return [*range(3, exit, BERT_CKPT_STRIDE), exit]
    if kind == "exit_heads":
        return list(range(exit + 1))
    return list(range(1, LLAMA_TOKENS + 1))


def completion(family: str, exit: int, reached: int | None) -> float:
    """Return the finished share of the full depth: depth(reached) / depth(exit), llama reached / tokens.

    Args:
        family: Model family.
        exit: Exit index of the run type.
        reached: Last on-time checkpoint, or None when nothing finished (completion 0).
    """
    _check_family_exit(family, exit)
    if reached is None:
        return 0.0
    if not isinstance(reached, int) or isinstance(reached, bool):
        raise ContractError(f"reached: expected int or None, got {reached!r}")
    if family == "llama":
        if not 1 <= reached <= LLAMA_TOKENS:
            raise ContractError(f"reached: llama token count {reached} outside 1..{LLAMA_TOKENS}")
        return reached / LLAMA_TOKENS
    lo = EXIT_RANGE[family][0]
    if not lo <= reached <= exit:
        raise ContractError(f"reached: {family} reached {reached} outside {lo}..{exit}")
    return backbone_depth(family, reached) / backbone_depth(family, exit)


def truncation_outcome(
    ckpts: Sequence[int], t_ckpt_ns: Sequence[int], deadline_ns: int | None
) -> tuple[int | None, str]:
    """Return (reached or None, outcome) with outcome in complete, truncated, miss (legacy K7).

    Args:
        ckpts: Checkpoints of the run type, in order.
        t_ckpt_ns: Time of every finished checkpoint, including the first late one, and nothing after it.
        deadline_ns: Absolute deadline; None means every checkpoint must be present. Time == deadline is on time.

    Raises:
        ValueError: Entries after the first late one, or a short list with no late entry.
    """
    if not ckpts:
        raise ValueError("ckpts is empty")
    late = [] if deadline_ns is None else [i for i, t in enumerate(t_ckpt_ns) if t > deadline_ns]
    if not late:
        if len(t_ckpt_ns) != len(ckpts):
            raise ValueError(
                f"{len(t_ckpt_ns)} checkpoint times for {len(ckpts)} checkpoints and none is late"
            )
        return ckpts[-1], "complete"
    first = late[0]
    if len(t_ckpt_ns) > first + 1:
        raise ValueError(
            f"{len(t_ckpt_ns) - first - 1} checkpoint(s) recorded after the first late one (index {first})"
        )
    if first == 0:
        return None, "miss"
    return ckpts[first - 1], "truncated"
