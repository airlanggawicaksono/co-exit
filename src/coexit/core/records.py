"""Boundary records: pydantic models of every file the board writes and the analysis reads.

| Model | File |
|---|---|
| TypeTable | types.json (`from_legacy` reads the frozen exp2.types/1 file) |
| SlowdownFile | slowdown.json (`from_legacy` reads the frozen exp2.slowdown/1 file) |
| Plan + Open/Closed/IdleCondition | plan.json (`seal_plan` writes the sha256) |
| Manifest | <condition_id>/manifest.json |
| RunManifest, DoneFile | run.json, DONE.json |
| RequestRow | one line of requests.jsonl; validate with context {"mode": "open" or "closed", "lp": bool} |
| LegacyImport | data/raw/legacy_<session>/import.json |
| PaperNumber | one printed number of the paper |

The rules are those of the legacy validators in exp2/contracts.py of build 7cd1616: validate_types :1260-1337,
validate_request_row :1460-1530, validate_plan :1718-1828, validate_session :1939-1995, validate_manifest
:1998-2043 and validate_slowdown :2081-2108, without alpha, klass, freeze and the vision family.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import (
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

from coexit.core.config import (
    DirSafeId,
    Family,
    FamilyConfig,
    FrozenModel,
    Hex64,
    MethodConfig,
    Name,
    SessionConfig,
    TypeId,
    canonical_json,
    check_family_config,
    validate,
)
from coexit.core.request_types import ContractError, completion, default_checkpoints, parse_type_id
from coexit.core.scheduler_types import TypeInfo

Split = Literal["solo", "solo_heldout_level", "train", "heldout"]
SlowdownModelId = Literal["M0", "M1", "M2", "M3", "M4lin", "M4"]
Outcome = Literal["complete", "truncated", "miss", "expired_in_queue", "error"]
Fraction = Annotated[float, Field(ge=0, le=1)]
_FRAC_TOL = 0.05  # ckpt_frac[target] + head_frac must lie this close to 1 (legacy contracts.py:1333)


# ----------------------------------------------------------------------------------------------- types.json
class TauStats(FrozenModel):
    """Solo service time of one type at one level, in seconds."""

    p50: PositiveFloat
    mean: PositiveFloat
    p95: PositiveFloat
    samples: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _check(self) -> TauStats:
        if self.p50 > self.p95:
            raise ValueError("p50 > p95")
        return self


class TypeSpec(FrozenModel):
    """One request type: solo times per level, checkpoint shares, head share, GPU load and activation memory."""

    type_id: TypeId
    family: Family
    exit: NonNegativeInt
    ckpts: tuple[int, ...]
    tau_s: dict[int, TauStats]
    ckpt_frac: dict[int, float]
    """Share of the full solo time at which each checkpoint finishes, non-decreasing in (0, 1]."""
    head_frac: Fraction
    u: dict[int, Fraction]
    """Mean GPU load per level."""
    act_mb: NonNegativeFloat

    @model_validator(mode="after")
    def _check(self) -> TypeSpec:
        if parse_type_id(self.type_id) != (self.family, self.exit):
            raise ValueError(f"family/exit {self.family}/{self.exit} disagree with {self.type_id}")
        want = default_checkpoints(self.family, self.exit)
        if list(self.ckpts) != want or sorted(self.ckpt_frac) != want:
            raise ValueError(f"ckpts and the ckpt_frac keys must be the checkpoints {want}")
        fracs = [self.ckpt_frac[c] for c in want]
        falls = any(b < a - 1e-12 for a, b in itertools.pairwise(fracs))
        if falls or fracs[0] <= 0 or fracs[-1] > 1 + 1e-9:
            raise ValueError("ckpt_frac must be non-decreasing in (0, 1]")
        if self.family == "llama" and self.head_frac != 0:
            raise ValueError("llama has no separate head: head_frac must be 0")
        if abs(fracs[-1] + self.head_frac - 1) > _FRAC_TOL + 1e-9:
            raise ValueError(f"ckpt_frac[target] + head_frac = {fracs[-1] + self.head_frac} is not near 1")
        return self


class FamilyMemory(FrozenModel):
    """Resident memory of one family server."""

    resident_mb: NonNegativeFloat


class TypesProvenance(FrozenModel):
    """The run1 CSV files a TypeTable was built from, with their sha256."""

    sources: tuple[str, ...]
    sha256: dict[str, Hex64]


class TypeTable(FrozenModel):
    """types.json: the measured request types (legacy K1, without alpha, klass and heldout_level_mhz)."""

    schema_: Literal["coexit.types/1"] = Field("coexit.types/1", alias="schema")
    f_levels_mhz: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    corun_levels_mhz: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    f_max_mhz: PositiveInt
    llama_tokens: PositiveInt
    llama_prompt_tokens: PositiveInt
    families: dict[Family, FamilyMemory]
    types: Annotated[tuple[TypeSpec, ...], Field(min_length=1)]
    provenance: TypesProvenance

    @model_validator(mode="after")
    def _check(self) -> TypeTable:
        levels, corun = list(self.f_levels_mhz), list(self.corun_levels_mhz)
        if levels != sorted(set(levels)) or corun != sorted(set(corun)) or not set(corun) <= set(levels):
            raise ValueError(
                "levels must be strictly ascending and corun_levels_mhz a subset of f_levels_mhz"
            )
        if self.f_max_mhz != levels[-1] or self.f_max_mhz not in corun:
            raise ValueError("f_max_mhz must be max(f_levels_mhz) and a co-run level")
        ids = [t.type_id for t in self.types]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate type_id")
        need = {*corun, self.f_max_mhz}
        for t in self.types:
            if t.family not in self.families:
                raise ValueError(f"{t.type_id}: family missing from families")
            for name, by_level in (("tau_s", t.tau_s), ("u", t.u)):
                if not need <= set(by_level) <= set(levels):
                    raise ValueError(
                        f"{t.type_id}.{name}: levels must cover {sorted(need)} within f_levels_mhz"
                    )
        return self

    @classmethod
    def from_legacy(cls, d: dict[str, Any]) -> TypeTable:
        """Read a legacy exp2.types/1 table: drop alpha, heldout_level_mhz, klass and provenance.klass_rule."""
        if d.get("schema") != "exp2.types/1":
            raise ContractError(f"legacy types.json: schema must be 'exp2.types/1', got {d.get('schema')!r}")
        out = {k: v for k, v in d.items() if k not in ("schema", "alpha", "heldout_level_mhz")}
        out["types"] = [{k: v for k, v in t.items() if k != "klass"} for t in d.get("types", [])]
        out["provenance"] = {k: v for k, v in d.get("provenance", {}).items() if k != "klass_rule"}
        return validate(cls, out, "legacy types.json")

    def type_infos(self) -> dict[str, TypeInfo]:
        """Return the hot-path TypeInfo of every type, keyed by type_id (samples sorted)."""
        return {
            t.type_id: TypeInfo(
                type_id=t.type_id,
                family=t.family,
                exit=t.exit,
                ckpts=t.ckpts,
                ckpt_frac=dict(t.ckpt_frac),
                head_frac=t.head_frac,
                tau={f: (s.p50, s.mean, s.p95) for f, s in t.tau_s.items()},
                samples={f: tuple(sorted(s.samples)) for f, s in t.tau_s.items()},
            )
            for t in self.types
        }


# ----------------------------------------------------------------------------------------------- slowdown.json
class Selection(FrozenModel):
    """Model selection by leave-one-cell-out MdAPE (legacy D32-7)."""

    method: Literal["loco"]
    loco_mdape: dict[SlowdownModelId, NonNegativeFloat]
    selected: SlowdownModelId


class SlowdownFile(FrozenModel):
    """slowdown.json: one fitted co-run slowdown model. The runtime loader requires name M1."""

    schema_: Literal["coexit.slowdown/1"] = Field("coexit.slowdown/1", alias="schema")
    name: SlowdownModelId
    params: dict[str, Any]
    residuals: dict[
        Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9]*\|\d+$")], tuple[PositiveFloat, ...]
    ]
    """Residual pools keyed "<family>|<co-run size>"."""
    heldout_mape: dict[SlowdownModelId, NonNegativeFloat]
    fit_rows_sha256: Hex64
    selection: Selection | None = None

    @model_validator(mode="after")
    def _check(self) -> SlowdownFile:
        sel = self.selection
        if sel is not None and (sel.selected != self.name or sel.selected not in sel.loco_mdape):
            raise ValueError("selection.selected must equal name and be a key of selection.loco_mdape")
        return self

    @classmethod
    def from_legacy(cls, d: dict[str, Any]) -> SlowdownFile:
        """Read a legacy exp2.slowdown/1 file (same fields, new schema string)."""
        if d.get("schema") != "exp2.slowdown/1":
            raise ContractError(
                f"legacy slowdown.json: schema must be 'exp2.slowdown/1', got {d.get('schema')!r}"
            )
        return validate(cls, {k: v for k, v in d.items() if k != "schema"}, "legacy slowdown.json")


# ----------------------------------------------------------------------------------------------- plan.json
class Workload(FrozenModel):
    """The arrival process of one open condition (legacy K2)."""

    name: str
    types: Annotated[tuple[TypeId, ...], Field(min_length=1)]
    probs: tuple[NonNegativeFloat, ...]
    rho: PositiveFloat
    rate_per_s: PositiveFloat
    arrival: Literal["poisson", "gamma"]
    cv_a: PositiveFloat

    @model_validator(mode="after")
    def _check(self) -> Workload:
        if len(self.types) != len(self.probs) or len(set(self.types)) != len(self.types):
            raise ValueError("types and probs need the same length and unique types")
        if abs(sum(self.probs) - 1) > 1e-9:
            raise ValueError(f"probs sum to {sum(self.probs)}, not 1")
        if self.arrival == "poisson" and self.cv_a != 1:
            raise ValueError("arrival 'poisson' needs cv_a == 1.0")
        return self

    def families(self) -> list[str]:
        """Return the sorted families of the workload types."""
        return sorted({parse_type_id(t)[0] for t in self.types})


class OpenCondition(FrozenModel):
    """One open-loop condition: a method on a workload at a pinned GPU level."""

    condition_id: DirSafeId
    mode: Literal["open"]
    arm: Literal["pinned"]
    gpu_mhz: PositiveInt
    method: Name
    method_config: MethodConfig
    workload: Workload
    deadlines_s: dict[Family, PositiveFloat]
    n_requests: PositiveInt
    n_warmup: NonNegativeInt
    seed: int
    repeat: NonNegativeInt

    @model_validator(mode="after")
    def _check(self) -> OpenCondition:
        if sorted(self.deadlines_s) != self.workload.families():
            raise ValueError(f"deadlines_s keys must be the workload families {self.workload.families()}")
        return self


class ClosedCondition(FrozenModel):
    """One closed-loop profiling condition: a solo or co-run cell for a fixed duration."""

    model_config = ConfigDict(validate_by_name=True)

    condition_id: DirSafeId
    mode: Literal["closed"]
    arm: Literal["pinned"]
    gpu_mhz: PositiveInt
    corun_types: Annotated[tuple[TypeId, ...], Field(min_length=1, alias="cell")]
    """Request types that run together (one type = solo). Stored key: cell."""
    duration_s: PositiveFloat
    n_warmup: NonNegativeInt
    split: Split
    repeat: NonNegativeInt


class IdleCondition(FrozenModel):
    """An idle window at a pinned GPU level."""

    condition_id: DirSafeId
    mode: Literal["idle"]
    arm: Literal["pinned"]
    gpu_mhz: PositiveInt
    duration_s: PositiveFloat


Condition = Annotated[OpenCondition | ClosedCondition | IdleCondition, Field(discriminator="mode")]


class CodeInput(FrozenModel):
    """Expected model code and weights of one family; None = not pinned (legacy)."""

    revision: str | None = None
    code_commit: str | None = None
    code_sha256: Hex64 | None = None
    weights_sha256: Hex64 | None = None


class PlanInputs(FrozenModel):
    """Input files a plan was built for; preflight compares them before the first condition."""

    types_sha256: Hex64
    slowdown_sha256: Hex64 | None = None
    code: dict[Family, CodeInput]


class Plan(FrozenModel):
    """plan.json: the ordered conditions of one board run."""

    schema_: Literal["coexit.plan/1"] = Field("coexit.plan/1", alias="schema")
    kind: Literal["open", "closed"]
    name: Name
    session: SessionConfig
    families: dict[Family, FamilyConfig]
    exits: dict[Family, Annotated[tuple[NonNegativeInt, ...], Field(min_length=1)]]
    """Exits each server loads."""
    conditions: Annotated[tuple[Condition, ...], Field(min_length=1)]
    estimated_wall_s: NonNegativeFloat
    order_seed: NonNegativeInt | None = None
    inputs: PlanInputs
    sha256: Hex64
    """plan_sha256 of this plan; seal_plan writes it."""

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> Plan:
        if sorted(self.exits) != sorted(self.families):
            raise ValueError("exits keys must equal families keys")
        for fam, cfg in self.families.items():
            check_family_config(fam, cfg)
        if self.order_seed is not None and self.kind != "open":
            raise ValueError("order_seed is written only by open plans")
        ids = [c.condition_id for c in self.conditions]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate condition_id")
        for cond in self.conditions:
            self._check_condition(cond)
        if not (info.context or {}).get("seal") and self.sha256 != plan_sha256(self.model_dump(mode="json")):
            raise ValueError("sha256 != plan_sha256 of the plan")
        return self

    def _check_condition(self, cond: OpenCondition | ClosedCondition | IdleCondition) -> None:
        where = f"conditions[{cond.condition_id}]"
        if isinstance(cond, IdleCondition):
            return
        types = cond.workload.types if isinstance(cond, OpenCondition) else cond.corun_types
        for tid in types:
            fam, exit = parse_type_id(tid)
            if exit not in self.exits.get(fam, ()):
                raise ValueError(f"{where}: {tid} is not covered by exits")
        if isinstance(cond, OpenCondition):
            if self.kind != "open":
                raise ValueError(f"{where}: open conditions need plan kind 'open'")
            for fam in cond.workload.families():
                menu = (self.families[fam].shallow_exit, self.families[fam].final_exit)
                if not set(menu) <= set(self.exits[fam]):
                    raise ValueError(f"{where}: exits.{fam} must load the floor and target exits {menu}")


def plan_sha256(plan_json: dict[str, Any]) -> str:
    """Return the sha256 of the canonical JSON of a plan dict without its top-level "sha256"."""
    body = {k: v for k, v in plan_json.items() if k != "sha256"}
    return hashlib.sha256(canonical_json(body).encode("ascii")).hexdigest()


def seal_plan(data: dict[str, Any]) -> Plan:
    """Validate a plan dict without "sha256", then return it with its sha256 written."""
    placeholder = hashlib.sha256(b"").hexdigest()  # any hex64; the seal context skips the sha check
    draft = validate(Plan, {**data, "sha256": placeholder}, "plan", context={"seal": True})
    body = draft.model_dump(mode="json")
    return validate(Plan, {**body, "sha256": plan_sha256(body)}, "plan")


# ----------------------------------------------------------------------------------------------- run directory
class Manifest(FrozenModel):
    """<condition_id>/manifest.json: what one condition ran and whether it is valid."""

    model_config = ConfigDict(validate_by_name=True)

    schema_: Literal["coexit.manifest/1"] = Field("coexit.manifest/1", alias="schema")
    condition_id: DirSafeId
    mode: Literal["open", "closed", "idle"]
    arm: Literal["pinned"]
    gpu_mhz: PositiveInt
    emc_mhz: float | None
    t_wall_start_ns: PositiveInt
    t_mono_start_ns: int
    t_mono_end_ns: int | None
    settle_s: NonNegativeFloat
    valid: bool
    invalid_reason: str | None
    board_readback: dict[str, Any] | None
    repeat: NonNegativeInt | None = None
    n_requests: NonNegativeInt | None = None
    n_warmup: NonNegativeInt | None = None
    seed: int | None = None
    method: Name | None = None
    method_config: MethodConfig | None = None
    workload: Workload | None = None
    deadlines_s: dict[Family, PositiveFloat] | None = None
    corun_types: Annotated[tuple[TypeId, ...] | None, Field(alias="cell")] = None
    """Request types of a closed condition. Stored key: cell."""
    split: Split | None = None

    @model_validator(mode="after")
    def _check(self) -> Manifest:
        if self.t_mono_end_ns is not None and self.t_mono_end_ns < self.t_mono_start_ns:
            raise ValueError("t_mono_end_ns < t_mono_start_ns")
        if self.valid != (self.invalid_reason is None):
            raise ValueError("invalid_reason must be set exactly when valid is false")
        need = {
            "open": ("n_requests", "n_warmup", "seed", "method", "method_config", "workload", "deadlines_s"),
            "closed": ("corun_types", "split"),
            "idle": (),
        }[self.mode]
        missing = [k for k in need if getattr(self, k) is None]
        if missing:
            raise ValueError(f"mode {self.mode!r} needs {missing}")
        return self


class GitInfo(FrozenModel):
    """Code state of a run; diff_sha256 is set when the tree is dirty."""

    commit: str
    describe: str
    dirty: bool
    diff_sha256: Hex64 | None


class HostInfo(FrozenModel):
    """Interpreter and package versions of a run."""

    python: str
    numpy: str
    pydantic: str
    platform: str
    boot_id: str | None


class BoardInfo(FrozenModel):
    """Board state at the start and end of a run (None in a dry run)."""

    nv_tegra_release: str | None
    nvpmodel: str | None
    devfreq_start: dict[str, Any] | None
    devfreq_end: dict[str, Any] | None


class ServerInfo(FrozenModel):
    """One family server: pid, spawn and ready times, and its ready message."""

    pid: NonNegativeInt
    t_spawn_ns: int
    t_ready_ns: int | None
    ready: dict[str, Any] | None


class IdleWindow(FrozenModel):
    """An idle measurement window."""

    t0_ns: int
    t1_ns: int
    gpu_mhz: PositiveInt | None

    @model_validator(mode="after")
    def _check(self) -> IdleWindow:
        if self.t1_ns <= self.t0_ns:
            raise ValueError("t1_ns must be > t0_ns")
        return self


class IdleInfo(FrozenModel):
    """Idle windows before the first and after the last condition."""

    pre: IdleWindow | None
    post: IdleWindow | None


class RunManifest(FrozenModel):
    """run.json: written at the start of a run and rewritten at its end."""

    schema_: Literal["coexit.run/1"] = Field("coexit.run/1", alias="schema")
    run_id: DirSafeId
    kind: Literal["open", "closed"]
    config_sha256: Hex64
    plan_sha256: Hex64
    git: GitInfo
    host: HostInfo
    board: BoardInfo
    sudo_mode: Literal["nopasswd", "stdin", "dry"]
    servers: dict[Family, ServerInfo]
    idle: IdleInfo
    conditions: tuple[DirSafeId, ...]
    t_wall_start_ns: PositiveInt
    t_wall_end_ns: int | None = None
    exit_code: int | None = None

    @model_validator(mode="after")
    def _check(self) -> RunManifest:
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("duplicate condition ids")
        servers = sorted(self.servers.values(), key=lambda s: s.t_spawn_ns)
        if any(s.t_ready_ns is not None and s.t_ready_ns < s.t_spawn_ns for s in servers):
            raise ValueError("t_ready_ns < t_spawn_ns")
        for first, second in itertools.pairwise(servers):
            if first.t_ready_ns is None or first.t_ready_ns > second.t_spawn_ns:
                raise ValueError("servers start one at a time: each is ready before the next spawns")
        return self


class DoneFile(FrozenModel):
    """DONE.json, written last: final status, rows per condition, sha256 per file."""

    status: Literal["ok", "failed", "killed"]
    stop_reason: str | None
    rows: dict[DirSafeId, NonNegativeInt]
    sha256: dict[str, Hex64]


# ----------------------------------------------------------------------------------------------- requests.jsonl
class RequestRow(FrozenModel):
    """One request. Validate with context {"mode": "open" | "closed", "lp": bool} (lp = an LP method)."""

    condition_id: DirSafeId
    req_id: Annotated[str, Field(min_length=1)]
    family: Family
    arrival_type_id: TypeId
    run_type_id: TypeId | None
    """Type that ran; None = never ran."""
    t_arrival_ns: int
    t_arrival_actual_ns: int | None
    t_deadline_ns: int | None
    t_admit_ns: int | None
    t_srv_recv_ns: int | None
    t_start_ns: int | None
    t_end_ns: int | None
    t_done_ns: int
    n_in_service_at_admit: NonNegativeInt | None
    queue_len_at_arrival: NonNegativeInt
    reached: int | None
    completion: Fraction
    outcome: Outcome
    tokens_done: int | None
    ckpt: tuple[tuple[int, int], ...]
    """[checkpoint, t_ns] of every finished checkpoint."""
    pauses: tuple[tuple[int, int, int, int | None], ...] | None
    """[tokens_done, t_req_ns, t_pause_ns, t_resume_ns]; None = not an LP method, () = never paused."""
    is_warmup: bool
    err: str | None

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> RequestRow:
        ctx = info.context or {}
        if ctx.get("mode") not in ("open", "closed") or not isinstance(ctx.get("lp"), bool):
            raise ValueError('validate a RequestRow with context {"mode": "open" | "closed", "lp": bool}')
        target = _check_row_types(self)
        _check_row_outcome(self, target)
        _check_ckpt_order(self.ckpt)
        if ctx["mode"] == "closed" and (
            self.t_deadline_ns is not None or self.t_admit_ns not in (None, self.t_arrival_ns)
        ):
            raise ValueError("closed rows have t_deadline_ns null and t_arrival_ns == t_admit_ns")
        if (self.pauses is not None) != ctx["lp"]:
            raise ValueError("pauses is present exactly on rows of an LP method")
        if self.pauses:
            _check_row_pauses(self, self.pauses, target)
        return self


def _check_row_types(row: RequestRow) -> int | None:
    """Check the type fields and return the target checkpoint of the run type (None if it never ran)."""
    if parse_type_id(row.arrival_type_id)[0] != row.family:
        raise ValueError(f"arrival_type_id {row.arrival_type_id} is not of family {row.family}")
    if (row.run_type_id is None) != (row.t_admit_ns is None):
        raise ValueError("run_type_id is set exactly when t_admit_ns is set")
    if row.run_type_id is None:
        return None
    fam, exit = parse_type_id(row.run_type_id)
    if fam != row.family:
        raise ValueError(f"run_type_id {row.run_type_id} is not of family {row.family}")
    if row.reached is not None and abs(row.completion - completion(fam, exit, row.reached)) > 1e-3:
        raise ValueError(f"completion {row.completion} != completion({row.run_type_id}, {row.reached})")
    return default_checkpoints(fam, exit)[-1]


def _check_row_outcome(row: RequestRow, target: int | None) -> None:
    if (row.outcome == "error") != (row.err is not None):
        raise ValueError("err must be set exactly when outcome is 'error'")
    if row.outcome == "complete" and (row.reached is None or row.reached != target or row.completion != 1):
        raise ValueError("outcome 'complete' needs reached == target and completion 1.0")
    if row.outcome == "truncated" and (row.reached is None or target is None or row.reached >= target):
        raise ValueError("outcome 'truncated' needs reached < target")
    if row.outcome in ("miss", "expired_in_queue", "error") and (
        row.reached is not None or row.completion != 0
    ):
        raise ValueError(f"outcome {row.outcome!r} needs reached null and completion 0.0")
    if row.outcome == "expired_in_queue":
        ran = (row.t_admit_ns, row.t_srv_recv_ns, row.t_start_ns, row.t_end_ns, row.n_in_service_at_admit)
        if any(x is not None for x in ran) or row.ckpt or row.t_deadline_ns is None:
            raise ValueError(
                "expired_in_queue needs t_admit..t_end and n_in_service null, ckpt [] and a deadline"
            )
        if row.t_done_ns != row.t_deadline_ns:
            raise ValueError("expired_in_queue needs t_done_ns == t_deadline_ns")


def _check_ckpt_order(ckpt: Sequence[tuple[int, int]]) -> None:
    for (c0, t0), (c1, t1) in itertools.pairwise(ckpt):
        if c1 <= c0 or t1 < t0:
            raise ValueError("ckpt entries need increasing checkpoints and non-decreasing times")


def _check_row_pauses(
    row: RequestRow, pauses: Sequence[tuple[int, int, int, int | None]], target: int | None
) -> None:
    """LP pauses (legacy contracts.py:1427-1457): only llama rows that ran and did not miss pause."""
    if row.family != "llama" or target is None or row.outcome == "miss":
        raise ValueError("pauses is [] unless a llama row ran and did not miss")
    t_ck = None if row.outcome == "error" else dict(row.ckpt)
    prev: tuple[int, int | None] | None = None
    for i, (tok, t_req, t_pause, t_resume) in enumerate(pauses):
        if not 1 <= tok < target or (row.reached is not None and tok > row.reached):
            raise ValueError(f"pause tokens_done {tok} outside 1..{target - 1} or above reached")
        if t_resume is None and not (row.outcome == "error" and i == len(pauses) - 1):
            raise ValueError("t_resume_ns is null only in the last pause of an error row")
        if t_req > t_pause or (t_resume is not None and t_resume < t_pause):
            raise ValueError("pauses need t_req_ns <= t_pause_ns <= t_resume_ns")
        if prev is not None and (tok <= prev[0] or t_pause < (prev[1] or 0)):
            raise ValueError("pauses need increasing tokens_done and t_pause_ns >= the previous t_resume_ns")
        if t_ck is not None and (tok not in t_ck or t_ck[tok] > t_pause):
            raise ValueError(f"token {tok} has no checkpoint time <= t_pause_ns {t_pause}")
        prev = (tok, t_resume)


# ----------------------------------------------------------------------------------------------- data and paper
class ImportedFile(FrozenModel):
    """One copied legacy file; sha256 is over the uncompressed bytes."""

    path: str
    bytes: NonNegativeInt
    sha256: Hex64
    stored_as: str
    verified_by: Literal["board_list", "bk_manifest", "tgz", "none"]
    ref: str | None
    """The reference file that holds the expected sha256; None exactly when verified_by is "none"."""

    @model_validator(mode="after")
    def _check(self) -> ImportedFile:
        if (self.verified_by == "none") != (self.ref is None):
            raise ValueError('ref is null exactly when verified_by is "none"')
        return self


class ExcludedGlob(FrozenModel):
    """Files of a legacy session that were not copied, with the reason."""

    glob: str
    reason: str


class LegacyImport(FrozenModel):
    """import.json of one legacy session copied into data/raw."""

    schema_: Literal["coexit.legacy_import/1"] = Field("coexit.legacy_import/1", alias="schema")
    run_id: DirSafeId
    source_dir: str
    """Session directory relative to the legacy backup root."""
    build_commit: str
    build_dirty: bool | None
    build_evidence: str
    plan_file: str
    plan_sha256: Hex64
    has_session_json: bool
    files: tuple[ImportedFile, ...]
    excluded: tuple[ExcludedGlob, ...]
    history: tuple[str, ...]
    rows_valid: NonNegativeInt
    rows_invalid: NonNegativeInt
    notes: str

    @model_validator(mode="after")
    def _check(self) -> LegacyImport:
        paths = [f.path for f in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate file path")
        return self


class PaperNumber(FrozenModel):
    """One printed number of the paper, as a numbers step computed it."""

    key: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_.]+$")]
    value: int | float | str
    fmt: str
    printed: str
    """The exact string the paper prints."""
    source: str
    """Step and path:line of the definition."""
