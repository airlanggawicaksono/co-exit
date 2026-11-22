"""Wire between the dispatcher and the family servers: the transport and the message models.

Standard library and pydantic (Python 3.10). No authkey and no pickle: every message is one JSON object sent with
Connection.send_bytes. Only send_bytes, recv_bytes and poll are used, so a test double needs just those three::

    listener = listen()                          # loopback, ephemeral port; port = listener_port(listener)
    write_port_file(path, port)                  # atomic: tmp file, then os.replace
    port = wait_port_file(path, 60.0, proc)      # polls; TimeoutError, or RuntimeError if proc exited first
    conn = connect(port)
    send(conn, {"op": "ping"})
    msg = recv(conn, timeout_s=1.0)              # dict; TimeoutError if nothing arrives in time

| op | Direction | Model | Keys |
|---|---|---|---|
| ready | server -> dispatcher, once | ReadyMsg | family, pid, exits_warmed, warmup, input_source, versions, mem, t_ready_ns |
| run | dispatcher -> server | RunMsg | req_id, type_id, exit, input_idx, deadline_ns, t_admit_ns |
| done | server -> dispatcher | DoneMsg | the K7 result of one run; pauses only when non-empty |
| pause, resume | dispatcher -> llama server | (req_id only) | req_id |
| paused | llama server -> dispatcher | PausedMsg | req_id, type_id, tokens_done, t_pause_ns |
| ping / pong, stop | both | (none) | pong carries t_ns |

`validate_message(model, msg)` validates one received message and returns it unchanged (ContractError otherwise).
Ported from the legacy exp2/wire.py (:1-89, unchanged) and the message validators of exp2/contracts.py
(:1533-1636 validate_ready, validate_run, validate_done, validate_paused) of build 7cd1616.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import time
from multiprocessing.connection import Client, Connection, Listener
from typing import Annotated, Any, Literal, TypeVar

from pydantic import Field, NonNegativeFloat, NonNegativeInt, model_validator

from coexit.core.config import Family, FrozenModel, TypeId, validate
from coexit.core.records import Fraction
from coexit.core.request_types import ContractError, completion, default_checkpoints, parse_type_id

HOST = "127.0.0.1"
PORT_FILE_POLL_S = 0.02  # port file poll interval (legacy wire.py:23)
_REPLACE_TRIES, _REPLACE_WAIT_S = 50, 0.01  # Windows: a reader may hold the port file for a moment
MessageT = TypeVar("MessageT", bound=FrozenModel)
ReqId = Annotated[str, Field(min_length=1)]


# ----------------------------------------------------------------------------------------------- transport
def listen() -> Listener:
    """Listen on an ephemeral loopback port, without authentication."""
    return Listener((HOST, 0))


def listener_port(listener: Listener) -> int:
    """Return the port a listener is bound to."""
    return int(listener.address[1])


def write_port_file(path: str | os.PathLike[str], port: int) -> None:
    """Publish port so that a reader sees either no file or the complete number, never a partial write."""
    path = os.fspath(path)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        fh.write(f"{int(port)}\n")
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(_REPLACE_WAIT_S)


def wait_port_file(
    path: str | os.PathLike[str], timeout_s: float, proc: subprocess.Popen[bytes] | None = None
) -> int:
    """Poll for the port file and return the port.

    Raises:
        RuntimeError: proc exited before the file appeared.
        TimeoutError: No port file after timeout_s.
    """
    path = os.fspath(path)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with open(path, encoding="ascii") as fh:
                text = fh.read().strip()
            if text:
                return int(text)
        except (FileNotFoundError, ValueError):
            pass
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server process exited with code {proc.returncode} before writing {path}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"no port file {path} after {timeout_s} s")
        time.sleep(PORT_FILE_POLL_S)


def connect(port: int) -> Connection:
    """Connect to a server listening on the loopback port."""
    return Client((HOST, int(port)))


def send(conn: Any, msg: dict[str, Any]) -> None:
    """Send one message as compact JSON (no NaN)."""
    if not isinstance(msg, dict):
        raise TypeError(f"wire messages are dicts, got {type(msg).__name__}")
    conn.send_bytes(json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def recv(conn: Any, timeout_s: float | None = None) -> dict[str, Any]:
    """Return the next message. timeout_s None waits forever; EOFError and OSError pass through.

    Raises:
        TimeoutError: Nothing arrived within timeout_s.
        ContractError: The message is JSON but not an object (bad JSON raises ValueError).
    """
    if timeout_s is not None and not conn.poll(timeout_s):
        raise TimeoutError(f"no message within {timeout_s} s")
    obj = json.loads(conn.recv_bytes().decode("utf-8"))
    if not isinstance(obj, dict):
        raise ContractError(f"wire message is not an object: {obj!r}")
    return obj


def validate_message(model: type[MessageT], msg: dict[str, Any]) -> dict[str, Any]:
    """Validate one message against its model and return the same dict; ContractError when it is invalid."""
    validate(model, msg, f"{model.__name__} message")
    return msg


# ----------------------------------------------------------------------------------------------- messages
class RunMsg(FrozenModel):
    """run: serve one request at its run type (legacy validate_run)."""

    op: Literal["run"]
    req_id: ReqId
    type_id: TypeId
    exit: int
    input_idx: NonNegativeInt
    deadline_ns: int | None
    t_admit_ns: int

    @model_validator(mode="after")
    def _check(self) -> RunMsg:
        if self.exit != parse_type_id(self.type_id)[1]:
            raise ValueError(f"exit {self.exit} disagrees with type_id {self.type_id}")
        return self


class PausedMsg(FrozenModel):
    """paused: the llama request stopped after token tokens_done (1 .. target - 1) (legacy validate_paused)."""

    op: Literal["paused"]
    req_id: ReqId
    type_id: TypeId
    tokens_done: int
    t_pause_ns: int

    @model_validator(mode="after")
    def _check(self) -> PausedMsg:
        fam, exit = parse_type_id(self.type_id)
        if fam != "llama":
            raise ValueError(f"only a llama request pauses at a token boundary, got {self.type_id}")
        if not 1 <= self.tokens_done <= default_checkpoints(fam, exit)[-1] - 1:
            raise ValueError(f"tokens_done {self.tokens_done} outside 1..target - 1")
        return self


class DoneMsg(FrozenModel):
    """done: the result of one run (legacy validate_done). pauses is absent when the request never paused."""

    op: Literal["done"]
    req_id: ReqId
    type_id: TypeId
    t_recv_ns: int | None
    t_start_ns: int | None
    t_end_ns: int | None
    reached: int | None
    target: int
    completion: Fraction
    outcome: Literal["complete", "truncated", "miss", "error"]
    ckpt: tuple[tuple[int, int], ...]
    tokens_done: int | None
    err: str | None
    pauses: Annotated[tuple[tuple[int, int, int], ...], Field(min_length=1)] | None = None
    """[tokens_done, t_pause_ns, t_resume_ns] of every pause; the key is present only when non-empty."""

    @model_validator(mode="after")
    def _check(self) -> DoneMsg:
        fam, exit = parse_type_id(self.type_id)
        target = default_checkpoints(fam, exit)[-1]
        times = [t for t in (self.t_recv_ns, self.t_start_ns, self.t_end_ns) if t is not None]
        if times != sorted(times):
            raise ValueError("t_recv_ns <= t_start_ns <= t_end_ns violated")
        if self.target != target:
            raise ValueError(f"target {self.target} != {target}")
        if (self.outcome == "error") != (self.err is not None):
            raise ValueError("err must be set exactly when outcome is 'error'")
        self._check_outcome(fam, exit, target)
        if any(c1 <= c0 or t1 < t0 for (c0, t0), (c1, t1) in itertools.pairwise(self.ckpt)):
            raise ValueError("ckpt entries need increasing checkpoints and non-decreasing times")
        if self.pauses is not None:
            self._check_pauses(fam, target)
        return self

    def _check_outcome(self, fam: str, exit: int, target: int) -> None:
        reached, comp = self.reached, self.completion
        if reached is not None and abs(comp - completion(fam, exit, reached)) > 1e-3:
            raise ValueError(f"completion {comp} != completion({fam}, {exit}, {reached})")
        if self.outcome == "complete" and (reached != target or comp != 1.0):
            raise ValueError("outcome 'complete' needs reached == target and completion 1.0")
        if self.outcome == "truncated" and (reached is None or reached >= target):
            raise ValueError("outcome 'truncated' needs reached < target")
        if self.outcome in ("miss", "error") and (reached is not None or comp != 0.0):
            raise ValueError(f"outcome {self.outcome!r} needs reached null and completion 0.0")

    def _check_pauses(self, fam: str, target: int) -> None:
        """Legacy contracts.py:1427-1457 with entries [tokens_done, t_pause_ns, t_resume_ns]."""
        if fam != "llama" or self.outcome == "miss":
            raise ValueError("only a llama request that did not miss has pauses")
        t_ck = dict(self.ckpt)
        prev: tuple[int, int] | None = None
        for tok, t_pause, t_resume in self.pauses or ():
            if not 1 <= tok <= target - 1 or (self.reached is not None and tok > self.reached):
                raise ValueError(f"pause tokens_done {tok} outside 1..{target - 1} or above reached")
            if t_resume < t_pause or (prev is not None and (tok <= prev[0] or t_pause < prev[1])):
                raise ValueError("pauses need t_pause <= t_resume, increasing tokens, no overlap")
            if tok not in t_ck or t_ck[tok] > t_pause:
                raise ValueError(f"token {tok} has no checkpoint time <= t_pause_ns {t_pause}")
            prev = (tok, t_resume)


class Warmup(FrozenModel):
    """ready.warmup: load time and the warm-up of every exit (keys of the per-exit dicts: the exit as text)."""

    load_s: NonNegativeFloat
    first_infer_s: dict[str, NonNegativeFloat]
    n_warm: dict[str, NonNegativeInt]
    cv_last5: dict[str, NonNegativeFloat]
    act_mb: dict[str, NonNegativeFloat]
    inductor_cache_files_at_start: NonNegativeInt


class Versions(FrozenModel):
    """ready.versions: interpreter and the already loaded packages (None when not loaded)."""

    python: str
    torch: str | None
    transformers: str | None
    cuda: str | None
    compile: Literal["on", "eager_fallback", "off"]


class ReadyMem(FrozenModel):
    """ready.mem: memory of the server after the warm-up, in MiB."""

    torch_reserved_mb: NonNegativeFloat
    rss_mb: NonNegativeFloat


class ReadyMsg(FrozenModel):
    """ready: the server loaded and warmed every exit (legacy validate_ready)."""

    op: Literal["ready"]
    family: Family
    pid: NonNegativeInt
    exits_warmed: Annotated[tuple[int, ...], Field(min_length=1)]
    warmup: Warmup
    input_source: Literal["per_request", "preload", "dataset", "synthetic"]
    versions: Versions
    mem: ReadyMem
    t_ready_ns: int

    @model_validator(mode="after")
    def _check(self) -> ReadyMsg:
        for e in self.exits_warmed:
            parse_type_id(f"{self.family}:{e}")
        want = sorted(str(e) for e in self.exits_warmed)
        w = self.warmup
        if any(sorted(d) != want for d in (w.first_infer_s, w.n_warm, w.cv_last5, w.act_mb)):
            raise ValueError(f"warmup keys must be the exits_warmed {want}")
        return self
