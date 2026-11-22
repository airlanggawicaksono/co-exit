"""Client of the root helper: start it in one of three sudo modes, then write, read and run as root.

| Mode | Start command (`helper_argv`) | Secret |
|---|---|---|
| nopasswd | sudo -n /usr/bin/python3 -I -B <root_helper_path> | none: one sudoers NOPASSWD line for this argv |
| stdin | sudo -S -k -p "" /usr/bin/python3 -I -B <root_helper_path> | one line, written once to sudo, then dropped |
| dry | <python> -I -B <repo>/src/coexit/board/root_helper.py --fake-root DIR | none: no root, fake tree |

Start order (`open_root_helper`, PLAN_v1 sec. 5.5 and v1.1 minor 14)::

    nopasswd, stdin: sha256(<root_helper_path>) == sha256(repo root_helper.py), else SudoError
    stdin:           launch.sh pipes the secret into the daemon; read_secret(sys.stdin) takes that one line
    all:             Popen(argv, env=env_without_secret()) -> secret line (stdin only) -> wait for the hello -> requests

The client sends no request before the hello, because sudo may read more than one line from the pipe. The secret
is never written to a file, argv, log or env. Every child gets `env_without_secret`, which drops the legacy secret
variable. A start failure raises SudoError (a ClockError): the session then writes DONE.json status "failed" with
stop_reason "sudo". A later failure (refused, helper died, timed out, ok false) raises ClockError.
Ported from the legacy exp2/board/sysfs.py of build 7cd1616 (:1-185) without the env secret (:35-40).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Literal

from coexit.core.request_types import ClockError
from coexit.shared.files import sha256_file

log = logging.getLogger(__name__)

SudoMode = Literal["nopasswd", "stdin", "dry"]
"""The value of RunManifest.sudo_mode."""
HELPER_FILE = Path(__file__).resolve().with_name("root_helper.py")
SUDO_ARGV: tuple[str, ...] = ("sudo",)
SYSTEM_PYTHON = "/usr/bin/python3"
LEGACY_SECRET_ENV = "JETSON_SUDO_PW"
"""The legacy launch.sh exported the secret in this variable. It never reaches a child (legacy sysfs.py:75)."""
HELLO_TIMEOUT_S = 15.0  # legacy sysfs.py:26
REQUEST_TIMEOUT_S = 10.0  # legacy sysfs.py:27
_SUDO_FLAGS = {"nopasswd": ("-n",), "stdin": ("-S", "-k", "-p", "")}


class SudoError(ClockError):
    """The root helper did not start: sudo refused, a wrong secret, no hello in time, or a changed helper file."""


def helper_argv(
    mode: SudoMode, helper_path: str | None = None, fake_root: str | os.PathLike[str] | None = None
) -> list[str]:
    """Return the start command of the root helper in one sudo mode.

    Args:
        mode: nopasswd, stdin or dry.
        helper_path: Installed root-owned helper (BoardLocal.root_helper_path); nopasswd and stdin.
        fake_root: Fake board tree (coexit.board.fake_board_tree.make_dry_root); dry.

    Raises:
        ValueError: An unknown mode, or the path that the mode needs is missing.
    """
    if mode == "dry":
        if fake_root is None:
            raise ValueError("sudo mode 'dry' needs fake_root")
        return [sys.executable, "-I", "-B", str(HELPER_FILE), "--fake-root", str(fake_root)]
    if mode not in _SUDO_FLAGS:
        raise ValueError(f"unknown sudo mode {mode!r}; use nopasswd, stdin or dry")
    if helper_path is None:
        raise ValueError(f"sudo mode {mode!r} needs helper_path")
    return [*SUDO_ARGV, *_SUDO_FLAGS[mode], SYSTEM_PYTHON, "-I", "-B", str(helper_path)]


def check_installed_helper(helper_path: str) -> None:
    """Check that the installed helper has the bytes of the repo file.

    Raises:
        SudoError: The installed file cannot be read or differs from src/coexit/board/root_helper.py.
    """
    try:
        installed = sha256_file(helper_path)
    except OSError as exc:
        raise SudoError(f"cannot read the installed root helper {helper_path}: {exc}") from exc
    if installed != sha256_file(HELPER_FILE):
        raise SudoError(f"{helper_path} differs from {HELPER_FILE}; install the repo file again (root-owned)")


def read_secret(stream: IO[str]) -> str:
    """Return the first line of stream without its line end (stdin mode: launch.sh pipes the secret once).

    Raises:
        SudoError: The stream holds no line, or the line is empty.
    """
    line = stream.readline().rstrip("\r\n")
    if not line:
        raise SudoError("sudo mode stdin: no secret line on stdin (launch.sh pipes it only from a terminal)")
    return line


def env_without_secret() -> dict[str, str]:
    """Return a copy of this process env without the legacy secret variable; give it to every child process."""
    return {k: v for k, v in os.environ.items() if k != LEGACY_SECRET_ENV}


def _pump(stream: IO[str], out: queue.Queue[dict[str, Any] | None]) -> None:
    """Reader thread: put every JSON-object line on out, then None at EOF. Other lines are dropped."""
    for line in stream:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if isinstance(msg, dict):
            out.put(msg)
    out.put(None)


def _kill(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass


def _send_secret(proc: subprocess.Popen[str], secret: str) -> None:
    """Write the secret line once to sudo; an early sudo exit shows up in the hello wait with its exit code."""
    assert proc.stdin is not None
    try:
        proc.stdin.write(secret + "\n")
        proc.stdin.flush()
    except OSError:
        pass


def _wait_hello(proc: subprocess.Popen[str], replies: queue.Queue, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            msg = replies.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise SudoError(f"root helper sent no hello within {timeout_s:g} s (sudo stuck?)") from None
        if msg is None:
            try:
                rc = proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                rc = None
            raise SudoError(f"root helper exited before hello (rc={rc}); sudo refused or a wrong secret?")
        if msg.get("op") == "hello":
            return msg


class RootHelper:
    """A started root helper: write, read and run go over its stdin and stdout, one request at a time."""

    def __init__(
        self,
        proc: subprocess.Popen[str],
        replies: queue.Queue,
        reader: threading.Thread,
        hello: dict[str, Any],
    ) -> None:
        self._proc = proc
        self._replies = replies
        self._reader = reader
        self._lock = threading.Lock()
        self._closed = False
        self.hello = hello
        """The first line of the helper: op, pid, uid, fake_root."""

    @classmethod
    def start(
        cls, argv: Sequence[str], secret: str | None = None, hello_timeout_s: float = HELLO_TIMEOUT_S
    ) -> RootHelper:
        """Start argv, write the secret line once (stdin mode), then wait for the hello.

        Raises:
            SudoError: argv cannot start, or the process exits or stays silent before the hello.
        """
        try:
            proc = subprocess.Popen(
                list(argv),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=env_without_secret(),
            )
        except OSError as exc:
            raise SudoError(f"cannot start {argv[0]}: {exc}") from exc
        replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
        reader = threading.Thread(target=_pump, args=(proc.stdout, replies), daemon=True)
        reader.start()
        try:
            if secret is not None:
                _send_secret(proc, secret)
            hello = _wait_hello(proc, replies, hello_timeout_s)
        except BaseException:
            _kill(proc)
            raise
        return cls(proc, replies, reader, hello)

    def _request(self, msg: dict[str, Any], timeout_s: float = REQUEST_TIMEOUT_S) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise ClockError("root helper is closed")
            try:
                self._proc.stdin.write(json.dumps(msg) + "\n")
                self._proc.stdin.flush()
            except OSError as exc:
                raise ClockError(f"root helper is gone: {exc}") from exc
            reply = self._reply(msg["op"], timeout_s)
        if not reply["ok"]:
            raise ClockError(f"root helper {msg['op']} failed: {reply.get('err')}")
        return reply

    def _reply(self, op: str, timeout_s: float) -> dict[str, Any]:
        """Return the next reply line (it has "ok"); kill the helper on a timeout. Call with the lock held."""
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                reply = self._replies.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                _kill(self._proc)
                self._closed = True
                raise ClockError(f"root helper did not answer {op} within {timeout_s:g} s") from None
            if reply is None:
                self._closed = True
                raise ClockError(f"root helper exited while handling {op}")
            if "ok" in reply:
                return reply

    def write(self, path: str, value: object) -> str:
        """Write str(value) to path as root; return the content read back right after the write."""
        return self._request({"op": "write", "path": str(path), "value": str(value)})["readback"]

    def read(self, path: str) -> str:
        """Return the stripped content of path, read as root."""
        return self._request({"op": "read", "path": str(path)})["value"]

    def run(self, argv: Sequence[str], timeout_s: float) -> tuple[int, str]:
        """Run argv as root; return (returncode, stdout and stderr). A non-zero returncode is no error here."""
        msg = {"op": "run", "argv": [str(a) for a in argv], "timeout_s": timeout_s}
        reply = self._request(msg, timeout_s=timeout_s + REQUEST_TIMEOUT_S)
        return reply["rc"], reply["out"]

    def close(self) -> None:
        """Send stop and end the helper process; later calls raise ClockError. Calling close twice is fine."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._proc.stdin.write(json.dumps({"op": "stop"}) + "\n")
                self._proc.stdin.flush()
                self._proc.stdin.close()
                self._proc.wait(timeout=REQUEST_TIMEOUT_S)
            except (OSError, subprocess.TimeoutExpired):
                pass
            _kill(self._proc)
        self._reader.join(timeout=2)


def open_root_helper(
    mode: SudoMode,
    *,
    helper_path: str | None = None,
    fake_root: str | os.PathLike[str] | None = None,
    secret: str | None = None,
) -> RootHelper:
    """Check the installed helper, start it in one sudo mode, wait for the hello and log a sudo_mode event.

    Args:
        mode: nopasswd, stdin or dry (RunManifest.sudo_mode).
        helper_path: Installed root-owned helper (BoardLocal.root_helper_path); nopasswd and stdin.
        fake_root: Fake board tree (coexit.board.fake_board_tree.make_dry_root); dry.
        secret: The line that read_secret returned; stdin only.

    Raises:
        SudoError: The helper did not start, or the installed helper differs from the repo file.
        ValueError: An argument does not fit the mode.
    """
    if (secret is not None) != (mode == "stdin"):
        raise ValueError("a secret is given exactly in sudo mode 'stdin'")
    argv = helper_argv(mode, helper_path, fake_root)
    if mode != "dry":
        check_installed_helper(argv[-1])
    helper = RootHelper.start(argv, secret)
    fields = {"mode": mode, "helper_pid": helper.hello.get("pid"), "uid": helper.hello.get("uid")}
    log.info("sudo_mode", extra={"fields": fields})
    return helper
