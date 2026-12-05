"""Experiment configuration: pydantic models of the config layers, the layer merge and the config hash.

Layers merge in this order (tables merge, lists replace)::

    configs/defaults.toml -> configs/device/<d>.toml -> configs/experiments/<e>.toml -> --set a.b=v

`resolve` merges the parsed layers, puts the table ``experiment_defaults.<kind>`` of defaults.toml under
``experiment`` and validates the result once into `Experiment`. Knob fields have no default: every knob value
lives in configs/defaults.toml. This module reads no files (Python 3.10, no tomllib): the laptop CLI parses the
TOML, and the board reads only the resolved JSON. `AnalysisConfig`, `LaptopLocal` and `BoardLocal` are the other
config files. `validate` turns a pydantic ValidationError into one ContractError with one line per problem.

The optional keys added after the paper runs are left out of the dump when absent, so config.resolved.json and
the config hash of every paper experiment keep their bytes:

| Key | Absent | Set |
|---|---|---|
| models (top level) | plans read data/frozen | plans read data/models/<models>/ (shared.model_files); not for kind "sim" |
| experiment.run_clock (open) | paper rule: rate at f_max, deadlines families.<f>.deadline_s | rate and deadlines at experiment.gpu_mhz (`RunClockRule`); exclusive with experiment.deadlines_s |
"""

from __future__ import annotations

import difflib
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from coexit.core.request_types import (
    EXIT_RANGE,
    FAMILIES,
    LLAMA_PROMPT_TOKENS,
    LLAMA_TOKENS,
    ContractError,
    parse_type_id,
)

ORIN_NANO_EMC_LOCKABLE_MHZ = (
    204.0,
    665.6,
    2133.0,
    3199.0,
)  # Orin Nano EMC rates that lock (legacy contracts.py:365)
ModelT = TypeVar("ModelT", bound=BaseModel)


class FrozenModel(BaseModel):
    """Base of every config and record model: immutable, unknown keys refused, attribute docstrings kept."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", use_attribute_docstrings=True, serialize_by_alias=True
    )


def _type_id(text: str) -> str:
    parse_type_id(text)
    return text


Family = Literal[FAMILIES]  # the keys of request_types.EXIT_RANGE
TauStat = Literal["p50", "mean", "p95"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
Name = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
MixName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]  # legacy mixes "A", "B"
DirSafeId = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
]  # also a directory name
Hex64 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
TypeId = Annotated[str, AfterValidator(_type_id)]


def _check_mix(mix: dict[str, float]) -> dict[str, float]:
    if not mix:
        raise ValueError("a mix needs at least one type")
    total = sum(mix.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"probabilities sum to {total}, not 1")
    return mix


Mix = Annotated[dict[TypeId, NonNegativeFloat], AfterValidator(_check_mix)]
"""{type_id: probability}. The key order is the order of the arrival draw (legacy coexit_pilot.py:66-67)."""


class DeviceConfig(FrozenModel):
    """Layer 2: the board and its power mode."""

    name: str
    power_mode_id: int
    power_mode_name: Annotated[str, StringConstraints(pattern=r"^[A-Z0-9_]+$")]
    """nvpmodel name of the power mode as the board prints it: "15W", "25W", "MAXN_SUPER"."""
    emc_mhz: float
    """EMC rate locked for every condition; one of ORIN_NANO_EMC_LOCKABLE_MHZ."""
    gpu_levels_mhz: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    """GPU levels the board offers, strictly ascending."""
    memory_gb: PositiveInt
    """Shared LPDDR5 memory of the board, in GB."""
    l4t_release: str
    """Jetson Linux (L4T) release of the board, "R<major>.<minor>"."""

    @model_validator(mode="after")
    def _check(self) -> DeviceConfig:
        if self.emc_mhz not in ORIN_NANO_EMC_LOCKABLE_MHZ:
            raise ValueError(f"emc_mhz {self.emc_mhz} not in {ORIN_NANO_EMC_LOCKABLE_MHZ}")
        if list(self.gpu_levels_mhz) != sorted(set(self.gpu_levels_mhz)):
            raise ValueError(f"gpu_levels_mhz must be strictly ascending, got {list(self.gpu_levels_mhz)}")
        return self


class FamilyConfig(FrozenModel):
    """One model family: its exit menu, its deadline and the model it loads."""

    model_config = ConfigDict(validate_by_name=True)

    shallow_exit: Annotated[int, Field(alias="floor_exit")]
    """Exit of the shallow (early) type, the cheapest exit a method may choose. Stored key: floor_exit."""
    final_exit: Annotated[int, Field(alias="target_exit")]
    """Exit of the final type, the arrival type of every request. Stored key: target_exit."""
    deadline_s: PositiveFloat
    """Relative deadline of every request of this family (scale 1.0)."""
    model_id: str
    compile: Literal["on", "eager_fallback", "off"]
    revision: str | None = None
    """Pinned model revision; None = legacy, not pinned."""
    weights_sha256: Hex64 | None = None
    tokens: PositiveInt | None = None
    """Generated tokens per request (llama only; must equal ids.LLAMA_TOKENS)."""
    prompt_tokens: PositiveInt | None = None
    """Prompt length in tokens (llama only)."""


def check_family_config(name: str, fam: FamilyConfig) -> None:
    """Check the rules of one family that need its name.

    Raises:
        ContractError: floor and target outside EXIT_RANGE or not floor < target, or tokens on a wrong family.
    """
    lo, hi = EXIT_RANGE[name]
    if not lo <= fam.shallow_exit < fam.final_exit <= hi:
        raise ContractError(f"families.{name}: need {lo} <= floor_exit < target_exit <= {hi}")
    llama = name == "llama"
    if (fam.tokens is not None) != llama or (fam.prompt_tokens is not None) != llama:
        raise ContractError(f"families.{name}: tokens and prompt_tokens are set exactly for llama")
    if llama and fam.tokens != LLAMA_TOKENS:
        raise ContractError(f"families.llama: tokens must be {LLAMA_TOKENS} (the checkpoint list)")
    if llama and fam.prompt_tokens != LLAMA_PROMPT_TOKENS:
        raise ContractError(f"families.llama: prompt_tokens must be {LLAMA_PROMPT_TOKENS} (the legacy rows)")


class SessionConfig(FrozenModel):
    """Session knobs that every condition of a run shares (legacy plan_run2.py:32, launch.sh:9, server.py:340-345)."""

    settle_s: NonNegativeFloat
    idle_window_s: NonNegativeFloat
    n_inputs: PositiveInt
    """Inputs each server prepares; requests use them round robin."""
    input_seed: int
    """Seed of the input choice in each server."""
    preprocess: Literal["per_request", "preload"]
    warmup_iters: PositiveInt
    """Minimum warm inferences per exit before a server reports ready."""
    sync: Literal["event", "spin"]
    """GPU sync mode of the servers."""
    clocks_hz: PositiveFloat
    memory_watchdog_mb: PositiveInt
    """launch.sh kills the run when MemAvailable drops below this."""
    power_hz: PositiveFloat | None = None
    """Power sampler rate; None = no power sampler."""


class CellConfig(FrozenModel):
    """One workload cell: a mix, an arrival process and an offered load."""

    mix: MixName
    arrival: Literal["poisson", "gamma"]
    cv_a: PositiveFloat
    """Coefficient of variation of the inter-arrival times (1.0 for poisson)."""
    rho: PositiveFloat
    """Offered load: rate * mean solo service time at f_max."""

    @model_validator(mode="after")
    def _check(self) -> CellConfig:
        if self.arrival == "poisson" and self.cv_a != 1.0:
            raise ValueError("arrival 'poisson' needs cv_a == 1.0")
        return self


class FinalExitRule(FrozenModel):
    """All-Final: every request runs its final exit (rule id "target")."""

    rule: Literal["target"]


class ShallowExitRule(FrozenModel):
    """All-Early: every request runs its shallow exit (rule id "floor")."""

    rule: Literal["floor"]


class EdgeServingRule(FrozenModel):
    """EdgeServing: one job at a time, the head with the smallest urgency score S, deepest on-time exit."""

    model_config = ConfigDict(validate_by_name=True)

    rule: Literal["edgeserving"]
    C: Annotated[float, Field(gt=1)]
    """Cap of each urgency term exp(.) in S."""
    tau_stat: TauStat
    limited_preemption: Annotated[bool, Field(alias="preempt_llama_at_token")]
    """EdgeServing-LP: pause a running LLaMA request at a token boundary when a short request waits.
    Stored key: preempt_llama_at_token."""


class DeadlineGreedyRule(FrozenModel):
    """Deadline-Greedy: target exit if the predicted co-run finish is on time, else the floor exit."""

    rule: Literal["greedy"]
    tau_stat: TauStat


class CoExitRule(FrozenModel):
    """CoExit: capacity gate, then the option with the fewest predicted-late requests in a look-ahead."""

    model_config = ConfigDict(validate_by_name=True)

    rule: Literal["coexit"]
    tau_stat: TauStat
    margin_delta: Annotated[float, Field(ge=-1, alias="cap_margin")]
    """The gate admits a co-run only when the predicted capacity is >= 1 + margin_delta; -1 removes the gate.
    Stored key: cap_margin."""
    limited_preemption: Annotated[bool, Field(alias="preempt_llama_at_token")]
    """Pause a running LLaMA request at a token boundary (CoExit-LP). Stored key: preempt_llama_at_token."""


MethodConfig = Annotated[
    FinalExitRule | ShallowExitRule | EdgeServingRule | DeadlineGreedyRule | CoExitRule,
    Field(discriminator="rule"),
]

# Method ids of configs/defaults.toml [methods.*] (stored ids, kept as they are). The paper names of the ids are in
# analysis/figures/style.py METHOD_NAME; coexit_nogate is CoExit-Unrestricted, greedy is Deadline-Greedy.
COEXIT, COEXIT_LP, COEXIT_UNRESTRICTED = "coexit", "coexit_lp", "coexit_nogate"
EDGESERVING, EDGESERVING_LP = "edgeserving", "edgeserving_lp"
ALL_EARLY, ALL_FINAL, DEADLINE_GREEDY = "all_early", "all_final", "greedy"


class RunClockRule(FrozenModel):
    """Load rule of a run below f_max: rate and deadlines follow the run clock experiment.gpu_mhz.

    Rate of a cell = rho / sum_j p_j tau_j(gpu_mhz).mean; deadline of family f = deadline_k[f] x
    tau_s[gpu_mhz].p95 of the final type of f (core.plan). Absent = the paper rule (f_max rate, fixed deadlines).
    """

    deadline_k: Annotated[
        dict[Family, Annotated[float, Field(ge=1, allow_inf_nan=False)]], Field(min_length=1)
    ]
    """Deadline factor per family, finite and >= 1; it covers every family of the cells' mixes."""


class OpenExperiment(FrozenModel):
    """Board run with Poisson or Gamma arrivals: cells x methods x repeats (legacy plan_run3.py:72-100)."""

    kind: Literal["open"]
    name: Name
    methods: Annotated[tuple[Name, ...], Field(min_length=1)]
    """Methods to run, in method_order."""
    cells: Annotated[tuple[CellConfig, ...], Field(min_length=1)]
    reps: PositiveInt
    gpu_mhz: PositiveInt
    n_requests: PositiveInt
    n_warmup: NonNegativeInt
    seed_base: int
    """Arrival seed of repeat r = seed_base + r (common random numbers across methods)."""
    order_seed_offset: int
    """Order seed of the condition permutation = seed_base + order_seed_offset."""
    condition_prefix: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]*$")]
    keep_repeats: Annotated[tuple[NonNegativeInt, ...], Field(min_length=1)] | None = None
    """Keep only these repeats of the full plan; None keeps all."""
    deadlines_s: dict[Family, PositiveFloat] | None = None
    """Per-family deadline override; None uses families.<f>.deadline_s."""
    run_clock: RunClockRule | None = Field(None, exclude_if=lambda v: v is None)
    """Load rule at the run clock; None = the paper rule. Left out of the dump when None (paper bytes unchanged)."""

    @model_validator(mode="after")
    def _check(self) -> OpenExperiment:
        if self.n_warmup >= self.n_requests:
            raise ValueError("n_warmup must be < n_requests")
        keep = self.keep_repeats
        if keep is not None and (list(keep) != sorted(set(keep)) or keep[-1] >= self.reps):
            raise ValueError(f"keep_repeats must be strictly ascending repeats below reps {self.reps}")
        return self


class ProfileExperiment(FrozenModel):
    """Closed-loop profiling run: solo and co-run cells (legacy plan_run1.py:122-154)."""

    kind: Literal["profile"]
    name: Name
    exits: dict[Family, Annotated[tuple[NonNegativeInt, ...], Field(min_length=1)]]
    solo_levels_mhz: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    corun_levels_mhz: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    repeats: PositiveInt
    heldout_frac: Annotated[float, Field(ge=0, lt=1)]
    duration_s: PositiveFloat
    split_seed: int
    n_warmup: NonNegativeInt
    heldout_level_mhz: PositiveInt | None = None


class SimExperiment(FrozenModel):
    """Simulator grid (legacy coexit_pilot_20261022_v2/meta.json)."""

    kind: Literal["sim"]
    name: Name
    methods: Annotated[tuple[Name, ...], Field(min_length=1)]
    mixes: Annotated[tuple[MixName, ...], Field(min_length=1)]
    rhos: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]
    gamma_mix: MixName
    gamma_rhos: tuple[PositiveFloat, ...]
    gamma_cv: PositiveFloat
    deadline_scales: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]
    reps: PositiveInt
    n_requests: PositiveInt
    n_warmup: NonNegativeInt
    seed: int
    f_mhz: PositiveInt
    sample_slowdown: bool
    truth: Literal["m1", "cells"]
    cells_dir: str | None = None
    """Measured co-run cells (run1 CSV dir); needed when truth is "cells"."""

    @model_validator(mode="after")
    def _check(self) -> SimExperiment:
        if (self.truth == "cells") != (self.cells_dir is not None):
            raise ValueError("cells_dir is set exactly when truth is 'cells'")
        return self


ExperimentKind = Annotated[OpenExperiment | ProfileExperiment | SimExperiment, Field(discriminator="kind")]


def _check_methods(names: Sequence[str], methods: Mapping[str, Any], order: Sequence[str]) -> None:
    unknown = [n for n in names if n not in methods]
    if unknown:
        raise ContractError(f"experiment.methods: unknown method(s) {unknown}; known: {list(methods)}")
    want = sorted(set(names), key=list(order).index)
    if list(names) != want:
        raise ContractError(f"experiment.methods: list each method once, in method_order: {want}")


def _check_levels(levels: Sequence[int], device: DeviceConfig, where: str) -> None:
    bad = [f for f in levels if f not in device.gpu_levels_mhz]
    if bad:
        raise ContractError(
            f"{where}: level(s) {bad} not in device.gpu_levels_mhz {list(device.gpu_levels_mhz)}"
        )


class Experiment(FrozenModel):
    """The resolved experiment configuration (config.resolved.json)."""

    log_level: LogLevel
    device: DeviceConfig
    families: dict[Family, FamilyConfig]
    mixes: dict[MixName, Mix]
    method_order: Annotated[tuple[Name, ...], Field(min_length=1)]
    """Canonical method order (legacy exits.py:52-55 without greedy_gate)."""
    methods: dict[Name, MethodConfig]
    session: SessionConfig
    experiment: ExperimentKind
    models: DirSafeId | None = Field(None, exclude_if=lambda v: v is None)
    """Model set data/models/<models>/ the plan reads (shared.model_files); None = data/frozen. Left out of the
    dump when None (paper bytes unchanged)."""

    @model_validator(mode="after")
    def _check(self) -> Experiment:
        for name, fam in self.families.items():
            check_family_config(name, fam)
        if len(set(self.method_order)) != len(self.method_order):
            raise ContractError("method_order: duplicate method")
        outside = [m for m in self.methods if m not in self.method_order]
        if outside:
            raise ContractError(f"methods: {outside} missing from method_order")
        self._check_mixes()
        exp = self.experiment
        if isinstance(exp, ProfileExperiment):
            self._check_profile(exp)
            return self
        _check_methods(exp.methods, self.methods, self.method_order)
        if isinstance(exp, OpenExperiment):
            self._known_mixes([c.mix for c in exp.cells], "experiment.cells")
            _check_levels([exp.gpu_mhz], self.device, "experiment.gpu_mhz")
            self._known_families(exp.deadlines_s or {}, "experiment.deadlines_s")
            if exp.run_clock is not None:
                self._check_run_clock(exp, exp.run_clock)
        else:
            if self.models is not None:
                raise ContractError("experiment kind sim reads data/frozen only; models must be absent")
            self._known_mixes([*exp.mixes, exp.gamma_mix], "experiment.mixes")
            _check_levels([exp.f_mhz], self.device, "experiment.f_mhz")
        return self

    def _check_run_clock(self, exp: OpenExperiment, rule: RunClockRule) -> None:
        if exp.deadlines_s is not None:
            raise ContractError("experiment.run_clock and experiment.deadlines_s are exclusive")
        self._known_families(rule.deadline_k, "experiment.run_clock.deadline_k")
        used = {parse_type_id(t)[0] for c in exp.cells for t in self.mixes[c.mix]}
        missing = sorted(used - set(rule.deadline_k))
        if missing:
            raise ContractError(f"experiment.run_clock.deadline_k: no k for family(ies) {missing}")

    def _known_families(self, names: Sequence[str] | Mapping[str, Any], where: str) -> None:
        missing = [f for f in names if f not in self.families]
        if missing:
            raise ContractError(f"{where}: family(ies) {missing} not in families")

    def _known_mixes(self, names: Sequence[str], where: str) -> None:
        missing = [m for m in names if m not in self.mixes]
        if missing:
            raise ContractError(f"{where}: mix(es) {missing} not in mixes {list(self.mixes)}")

    def _check_mixes(self) -> None:
        for name, mix in self.mixes.items():
            for tid in mix:
                fam, exit = parse_type_id(tid)
                cfg = self.families.get(fam)
                if cfg is None or exit not in (cfg.shallow_exit, cfg.final_exit):
                    raise ContractError(f"mixes.{name}: {tid} is not the floor or target type of a family")

    def _check_profile(self, exp: ProfileExperiment) -> None:
        self._known_families(exp.exits, "experiment.exits")
        for fam, exits in exp.exits.items():
            if [e for e in exits if not EXIT_RANGE[fam][0] <= e <= EXIT_RANGE[fam][1]]:
                raise ContractError(f"experiment.exits.{fam}: exit outside {EXIT_RANGE[fam]}")
        held = [] if exp.heldout_level_mhz is None else [exp.heldout_level_mhz]
        _check_levels([*exp.solo_levels_mhz, *exp.corun_levels_mhz, *held], self.device, "experiment levels")
        if set(held) & {*exp.solo_levels_mhz, *exp.corun_levels_mhz}:
            raise ContractError("experiment.heldout_level_mhz must not be a solo or co-run level")


class AnalysisSet(FrozenModel):
    """One analysis set: its kind and its run ids. Order matters (the first kept condition id wins)."""

    kind: Literal["profiling", "board"]
    runs: Annotated[tuple[DirSafeId, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _check(self) -> AnalysisSet:
        if len(set(self.runs)) != len(self.runs):
            raise ValueError("run ids must be unique within a set")
        return self


class FigureStyle(FrozenModel):
    """Figure style (configs/analysis.toml [figure])."""

    font_size_pt: PositiveFloat
    print_font_size_pt: PositiveFloat
    heatmap_font_size_pt: PositiveFloat
    pdf_fonttype: PositiveInt
    png_dpi: PositiveInt
    white_text_luminance: Annotated[float, Field(ge=0, le=1)]
    """Heatmap cells darker than this luminance get white text."""


class AnalysisConfig(FrozenModel):
    """configs/analysis.toml: the only run selector of the analysis build."""

    log_level: LogLevel
    theta_step: PositiveFloat
    sets: dict[Name, AnalysisSet]
    figure: FigureStyle


class LaptopLocal(FrozenModel):
    """configs/laptop_local.toml: paths of this laptop (gitignored)."""

    legacy_repo: Path
    legacy_root: Path
    legacy_code: Path


class BoardLocal(FrozenModel):
    """configs/board_local.json: paths of the board (gitignored). Preflight checks that they exist."""

    code_dirs: dict[Family, str]
    hf_home: str
    dataset_dirs: dict[Family, str]
    root_helper_path: str
    venv_python: str


def _at(loc: Sequence[int | str]) -> str:
    return ".".join(str(p) for p in loc) + ": " if loc else ""


def explain_validation_error(err: ValidationError) -> str:
    """Return one line per problem; an unknown key next to a missing one becomes one 'did you mean' line."""
    errors = err.errors(include_url=False)
    missing = {tuple(e["loc"]) for e in errors if e["type"] == "missing"}
    lines, used = [], set()
    for e in errors:
        loc = tuple(e["loc"])
        if e["type"] != "extra_forbidden":
            continue
        near = [m[-1] for m in missing if m[:-1] == loc[:-1]]
        hint = difflib.get_close_matches(str(loc[-1]), [str(n) for n in near], n=1)
        used.update(m for m in missing if m[:-1] == loc[:-1] and str(m[-1]) in hint)
        tip = f" (did you mean {hint[0]!r}?)" if hint else ""
        lines.append(f"{_at(loc[:-1])}unknown key {loc[-1]!r}{tip}")
    for e in errors:
        loc = tuple(e["loc"])
        if e["type"] != "extra_forbidden" and loc not in used:
            msg = str(e["ctx"]["error"]) if e["type"] == "value_error" else e["msg"]
            lines.append(f"{_at(loc)}{msg}")
    return "\n  ".join(lines)


def validate(model: type[ModelT], data: object, source: str, context: dict[str, Any] | None = None) -> ModelT:
    """Validate ``data`` into ``model``; a ValidationError becomes one ContractError naming ``source``."""
    try:
        return model.model_validate(data, context=context)
    except ValidationError as err:
        raise ContractError(f"{source}:\n  {explain_validation_error(err)}") from err


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated by ``over``: tables merge recursively, every other value (lists too) replaces."""
    out = dict(base)
    for key, value in over.items():
        old = out.get(key)
        both = isinstance(old, Mapping) and isinstance(value, Mapping)
        out[key] = deep_merge(old, value) if both else value
    return out


def parse_set(item: str) -> dict[str, Any]:
    """Turn one ``--set a.b=v`` into the layer {"a": {"b": v}}; v is JSON, anything that is not JSON is a string."""
    path, sep, raw = item.partition("=")
    keys = path.strip().split(".")
    if not sep or not all(keys):
        raise ContractError(f"--set {item!r}: expected <table>.<key>=<value>")
    try:
        value: Any = json.loads(raw)
    except ValueError:
        value = raw
    for key in reversed(keys):
        value = {key: value}
    return value


def resolve(layers: Sequence[Mapping[str, Any]]) -> Experiment:
    """Merge the layers in order, apply ``experiment_defaults.<kind>`` under ``experiment``, validate once.

    Raises:
        ContractError: Any problem, one line each (unknown key, wrong tag, value out of range, cross rule).
    """
    merged: dict[str, Any] = {}
    for layer in layers:
        merged = deep_merge(merged, layer)
    defaults = merged.pop("experiment_defaults", {})
    exp = merged.get("experiment")
    if isinstance(exp, Mapping) and isinstance(defaults, Mapping):
        base = defaults.get(exp.get("kind"), {})
        if not isinstance(base, Mapping):
            raise ContractError(f"experiment_defaults.{exp.get('kind')}: expected a table")
        merged["experiment"] = deep_merge(base, exp)
    return validate(Experiment, merged, "experiment config")


def canonical_json(obj: object) -> str:
    """Return the deterministic JSON text behind every content hash (legacy contracts.py:1173-1175)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def config_sha256(cfg: Experiment) -> str:
    """Return the sha256 of the canonical JSON of the resolved config."""
    return hashlib.sha256(canonical_json(cfg.model_dump(mode="json")).encode("ascii")).hexdigest()
