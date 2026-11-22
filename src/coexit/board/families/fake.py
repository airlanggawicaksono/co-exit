"""Fake family adapter: waits instead of computing (legacy exp2/serve/fake_adapter.py, build 7cd1616).

The dry run, the c5 serving check and the e2e run use it. No torch, no GPU. The spec (`FakeSpec`) holds every
duration; ``uniform_types`` builds the types of a spec where every segment takes the same time::

    {"schema": "coexit.fake_spec/1", "family": "bert", "clock": "sleep", "load_s": 0.05, "first_infer_s": 0.02,
     "types": {"5": {"seg_ms": [20.0, 20.0], "head_ms": 5.0}}}

``seg_ms`` holds one duration per default checkpoint of the type; ``head_ms`` is what finish(reached) costs.

Clock modes
    "sleep"    time.sleep for every wait (the real clock: dry run, e2e).
    "virtual"  advance the clock object given to the constructor (anything with advance_ns(int)) and never sleep.
               The server must read its time from the same clock.

Every method call is appended to `calls`: ("load", exits) ("make_inputs", n, seed, mode) ("begin", input_idx,
exit) ("advance", ckpt) ("sync",) ("finish", reached) ("mem_stats",) ("reset_peak",) ("checkpoints", exit).

Behaviour the server relies on (legacy fake_adapter.py:17-24)
    * The first begin() of each exit after load() also waits first_infer_s (the compile and cuDNN warm-up cost).
    * advance(state, ckpt) runs every segment from the next unfinished checkpoint up to ckpt, so a jump straight
      to the target costs the sum of the skipped segments. ckpt must be a checkpoint after the last one advanced.
    * finish(state, reached) needs a finished checkpoint; None does nothing and costs nothing.
    * mem_stats(): torch_reserved_mb = 1000 + 10 per loaded exit, rss_mb = 2000, torch_peak_alloc_mb = 900 +
      the largest activation since reset_peak(), where the activation of an exit is 2 + 0.5 * depth MB.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, model_validator

from coexit.board.families import check_exits, check_index, check_inputs
from coexit.board.families.base import LoadConfig
from coexit.core.config import Family, FrozenModel, validate
from coexit.core.request_types import backbone_depth, default_checkpoints

# Fake memory model of the legacy fake adapter (fake_adapter.py:23-31), in MiB.
BASE_RESERVED_MB = 1e3
RESERVED_PER_EXIT_MB = 10.0
RSS_MB = 2000.0
BASE_ALLOC_MB = 900.0
ACT_BASE_MB = 2.0
ACT_PER_DEPTH_MB = 0.5


class FakeType(FrozenModel):
    """Durations of one fake type."""

    seg_ms: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]
    """One duration per default checkpoint of the type, in ms."""
    head_ms: NonNegativeFloat
    """Cost of finish(reached), in ms."""


class FakeSpec(FrozenModel):
    """A fake adapter spec (legacy exp2.fake_spec/1, contracts.py:2258-2278)."""

    schema_: Literal["coexit.fake_spec/1"] = Field("coexit.fake_spec/1", alias="schema")
    family: Family
    clock: Literal["sleep", "virtual"]
    load_s: NonNegativeFloat
    first_infer_s: NonNegativeFloat
    types: Annotated[dict[NonNegativeInt, FakeType], Field(min_length=1)]
    """exit -> durations; JSON keys are the exit as a string."""

    @model_validator(mode="after")
    def _check(self) -> FakeSpec:
        for exit, t in self.types.items():
            n = len(default_checkpoints(self.family, exit))
            if len(t.seg_ms) != n:
                raise ValueError(
                    f"types[{exit}].seg_ms has {len(t.seg_ms)} entries, needs one per checkpoint ({n})"
                )
        return self


def uniform_types(family: str, exits: Sequence[int], seg_ms: float, head_ms: float) -> dict[int, FakeType]:
    """Return FakeSpec.types where every segment takes seg_ms; llama has no head, so its head_ms is 0."""
    head = 0.0 if family == "llama" else head_ms
    return {e: FakeType(seg_ms=(seg_ms,) * len(default_checkpoints(family, e)), head_ms=head) for e in exits}


class VirtualClock(Protocol):
    """A test clock that the fake adapter moves instead of sleeping."""

    def advance_ns(self, ns: int) -> object:
        """Move the clock forward by ns nanoseconds."""


class FakeState:
    """Per-request state: the checkpoints of the exit and how many have finished."""

    __slots__ = ("ckpts", "exit", "n_done")

    def __init__(self, exit: int, ckpts: list[int]) -> None:
        self.exit = exit
        self.ckpts = ckpts
        self.n_done = 0

    @property
    def done(self) -> list[int]:
        """Return the finished checkpoints."""
        return self.ckpts[: self.n_done]


class FakeAdapter:
    """A FamilyAdapter that waits the durations of its spec instead of running a model."""

    def __init__(self, spec: FakeSpec, clock: VirtualClock | None = None) -> None:
        if spec.clock == "virtual" and clock is None:
            raise ValueError("a 'virtual' fake spec needs a clock object (anything with advance_ns)")
        self.spec = spec
        self.family = spec.family
        self._clock = clock
        self.calls: list[tuple[object, ...]] = []
        self.cfg: LoadConfig | None = None
        self._loaded: set[int] = set()
        self._first_done: set[int] = set()
        self._n_inputs: int | None = None
        self._peak_act = 0.0

    @classmethod
    def from_file(cls, path: str | Path, clock: VirtualClock | None = None) -> FakeAdapter:
        """Build the adapter from a fake spec JSON file; ContractError when the spec is invalid."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(validate(FakeSpec, data, str(path)), clock)

    # ---- helpers
    def _wait_ms(self, ms: float) -> None:
        ns = round(ms * 1e6)
        if ns <= 0:
            return
        if self.spec.clock == "virtual" and self._clock is not None:
            self._clock.advance_ns(ns)
        else:
            time.sleep(ns / 1e9)

    def _type(self, exit: int) -> FakeType:
        if exit not in self._loaded:
            raise ValueError(f"exit {exit!r} was not loaded (loaded: {sorted(self._loaded)})")
        return self.spec.types[exit]

    # ---- FamilyAdapter
    def load(self, exits: tuple[int, ...], cfg: LoadConfig) -> dict[str, object]:
        """Wait load_s and mark the exits loaded; every exit needs an entry in the spec."""
        check_exits(self.family, exits, None)
        missing = [e for e in exits if e not in self.spec.types]
        if missing:
            raise ValueError(f"exit(s) {missing} are not in the fake spec (have {sorted(self.spec.types)})")
        self.calls.append(("load", tuple(exits)))
        self.cfg = cfg
        self._wait_ms(self.spec.load_s * 1e3)
        self._loaded = set(exits)
        self._first_done = set()
        return {"load_s": self.spec.load_s, "fake": True, "exits": list(exits), "compile": "off"}

    def make_inputs(self, n: int, seed: int, mode: str) -> None:
        """Record the input count; a fake input has no content."""
        check_inputs(n, mode)
        self.calls.append(("make_inputs", n, seed, mode))
        self._n_inputs = n

    def checkpoints(self, exit: int) -> list[int]:
        """Return the default checkpoints of a loaded exit."""
        self._type(exit)
        self.calls.append(("checkpoints", exit))
        return default_checkpoints(self.family, exit)

    def begin(self, input_idx: int, exit: int) -> FakeState:
        """Start a request; the first one of each exit after load() waits first_infer_s."""
        self._type(exit)
        if self._n_inputs is None:
            raise RuntimeError("make_inputs() must run before begin()")
        check_index(input_idx, self._n_inputs)
        self.calls.append(("begin", input_idx, exit))
        if exit not in self._first_done:
            self._first_done.add(exit)
            self._wait_ms(self.spec.first_infer_s * 1e3)
        self._peak_act = max(
            self._peak_act, ACT_BASE_MB + ACT_PER_DEPTH_MB * backbone_depth(self.family, exit)
        )
        return FakeState(exit, default_checkpoints(self.family, exit))

    def advance(self, state: FakeState, ckpt: int) -> None:
        """Wait every segment from the next unfinished checkpoint up to ckpt."""
        segs = self._type(state.exit).seg_ms
        if ckpt not in state.ckpts or state.ckpts.index(ckpt) < state.n_done:
            raise ValueError(f"ckpt {ckpt!r} is not a checkpoint after {state.done[-1:]} in {state.ckpts}")
        upto = state.ckpts.index(ckpt) + 1
        self.calls.append(("advance", ckpt))
        self._wait_ms(sum(segs[state.n_done : upto]))
        state.n_done = upto

    def sync(self) -> None:
        """Record the call; a fake has no queued GPU work."""
        self.calls.append(("sync",))

    def finish(self, state: FakeState, reached: int | None) -> object:
        """Wait head_ms and return a small result; None does nothing."""
        self.calls.append(("finish", reached))
        if reached is None:
            return None
        if reached not in state.done:
            raise ValueError(f"reached {reached!r} is not a finished checkpoint (finished: {state.done})")
        self._wait_ms(self._type(state.exit).head_ms)
        return {"family": self.family, "exit": state.exit, "reached": reached}

    def mem_stats(self) -> dict[str, float | None]:
        """Return the fake memory model of the module docstring."""
        self.calls.append(("mem_stats",))
        return {
            "torch_reserved_mb": BASE_RESERVED_MB + RESERVED_PER_EXIT_MB * len(self._loaded),
            "torch_peak_alloc_mb": BASE_ALLOC_MB + self._peak_act,
            "rss_mb": RSS_MB,
        }

    def reset_peak(self) -> None:
        """Reset the largest activation."""
        self.calls.append(("reset_peak",))
        self._peak_act = 0.0
