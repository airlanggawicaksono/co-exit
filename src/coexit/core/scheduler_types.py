"""Hot-path records: slotted frozen dataclasses that the exit policies, the admission core and the dispatcher pass.

pydantic validates only at the boundaries (coexit.core.records). Inside the decision loop these plain
dataclasses are cheaper. Ported from the legacy exp2/contracts.py:805-867 and exp2/policies.py:211-218 of
build 7cd1616 without k_override, klass and commanded_f. Times are int ns from time.monotonic_ns().
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class QueuedReq:
    """A queued request. type_id is the arrival type; t_deadline_ns None means no deadline."""

    req_id: str
    type_id: str
    family: str
    t_arrival_ns: int
    t_deadline_ns: int | None = None


@dataclass(frozen=True, slots=True)
class InServiceReq:
    """A request in service. type_id is the type that RUNS (an exit policy may change the arrival type)."""

    req_id: str
    type_id: str
    family: str
    t_admit_ns: int
    t_deadline_ns: int | None = None


@dataclass(frozen=True, slots=True)
class DispatchView:
    """The snapshot a policy decides on. queue is in arrival order; f_mhz is the pinned GPU level."""

    now_ns: int
    queue: tuple[QueuedReq, ...]
    in_service: tuple[InServiceReq, ...]
    f_mhz: int


@dataclass(frozen=True, slots=True)
class Decision:
    """The result of one admission step.

    admitted, n_in_service_at_admit and run_type_ids are aligned; run_type_ids is () when every admitted
    request runs its arrival type. expired lists the requests dropped at their deadline. pause_ids lists the
    LLaMA requests to pause at the next token boundary (limited-preemption methods only).
    """

    admitted: tuple[str, ...] = ()
    expired: tuple[str, ...] = ()
    n_in_service_at_admit: tuple[int, ...] = ()
    run_type_ids: tuple[str, ...] = ()
    pause_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TypeInfo:
    """One request type for the hot path, built once per run by records.TypeTable.type_infos().

    tau maps a GPU level (MHz) to the solo service time (p50, mean, p95) in seconds. samples maps a level to
    the sorted solo samples in seconds. ckpt_frac maps a checkpoint to its share of the full solo time.
    """

    type_id: str
    family: str
    exit: int
    ckpts: tuple[int, ...]
    ckpt_frac: dict[int, float]
    head_frac: float
    tau: dict[int, tuple[float, float, float]]
    samples: dict[int, tuple[float, ...]]


@dataclass(slots=True)
class PreemptionState:
    """Limited-preemption state that the dispatcher writes and the policy reads (legacy exits.py:133-135).

    paused maps a req_id to its tokens_done; pause_pending holds the req_ids with a pause sent and neither
    paused nor done received; paused_ns maps a req_id to the ns spent in its closed pauses.
    """

    paused: dict[str, int] = field(default_factory=dict)
    pause_pending: set[str] = field(default_factory=set)
    paused_ns: dict[str, int] = field(default_factory=dict)
