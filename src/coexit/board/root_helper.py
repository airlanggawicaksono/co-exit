"""Root helper: a long-lived root process that writes allow-listed board files and runs allow-listed board tools.

coexit.board.root_helper_client starts it as a script, never with ``-m`` and never from a user directory::

    nopasswd  sudo -n /usr/bin/python3 -I -B <root_helper_path>
    stdin     sudo -S -k -p "" /usr/bin/python3 -I -B <root_helper_path>    (sudo reads the secret line first)
    dry       <python> -I -B src/coexit/board/root_helper.py --fake-root DIR (no root, paths re-rooted under DIR)

The installed copy is a root-owned file. The client checks that its sha256 equals this file before each start.
Standard library only (Python 3.10): this file runs as root, so it imports nothing from coexit.

Protocol: one JSON object per stdin line, one JSON object per stdout line. A line that is not a JSON object
gets no reply. The first stdout line is the hello::

    {"op": "hello", "pid": 1234, "uid": 0, "fake_root": null}
    {"op": "write", "path": P, "value": V}            -> {"ok": true, "readback": "<content of P after the write>"}
    {"op": "read", "path": P}                         -> {"ok": true, "value": "<content of P>"}
    {"op": "run", "argv": [...], "timeout_s": T}      -> {"ok": true, "rc": 0, "out": "<stdout and stderr>"}
    {"op": "stop"}                                    -> {"ok": true}
    any failure, a refused path or argv included      -> {"ok": false, "err": "..."}

Allow-list (PLAN_v1 sec. 5.5). Paths and argv must match exactly, before the dry re-rooting:

| Op | Allowed |
|---|---|
| write | GPU devfreq min_freq and max_freq; EMC mrq_rate_locked, state and rate; bwmgr_halt |
| read | the write files; devfreq available_frequencies and cur_freq; EMC min_rate and max_rate; boot_id |
| run | nvpmodel -q; nvpmodel -m 0, 1 or 2; jetson_clocks; jetson_clocks --store or --restore JETSON_CLOCKS_STORE |

Dry mode also emulates the kernel and the NVIDIA tools: devfreq refuses min_freq > max_freq and clamps cur_freq
into [min_freq, max_freq]; nvpmodel and jetson_clocks act on files under the fake root.
Ported from the legacy exp2/board/root_helper.py of build 7cd1616 (:1-190), with the allow-list added.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import subprocess
import sys
from collections.abc import Callable
from typing import IO, Any

DEVFREQ_DIR = "/sys/class/devfreq/17000000.gpu"
EMC_DIR = "/sys/kernel/debug/bpmp/debug/clk/emc"
BWMGR_HALT = "/sys/kernel/debug/bpmp/debug/bwmgr/bwmgr_halt"
BOOT_ID = "/proc/sys/kernel/random/boot_id"
JETSON_CLOCKS_STORE = "/root/coexit_jetson_clocks.store"
"""The one jetson_clocks --store/--restore file: fixed and root-owned, so no caller can name another path."""
NVPMODEL_STATE = "/etc/nvpmodel_state"
"""Dry mode only: the power mode id of the fake board."""
NVPMODEL_MODES = {
    0: "15W",
    1: "25W",
    2: "MAXN_SUPER",
}  # Orin Nano Super power modes (legacy root_helper.py:30)

GPU_MIN, GPU_MAX, GPU_CUR = (f"{DEVFREQ_DIR}/{name}" for name in ("min_freq", "max_freq", "cur_freq"))
GPU_LEVELS = f"{DEVFREQ_DIR}/available_frequencies"
EMC_WRITABLE = tuple(f"{EMC_DIR}/{name}" for name in ("mrq_rate_locked", "state", "rate"))
WRITABLE = frozenset({GPU_MIN, GPU_MAX, *EMC_WRITABLE, BWMGR_HALT})
READABLE = WRITABLE | {GPU_LEVELS, GPU_CUR, f"{EMC_DIR}/min_rate", f"{EMC_DIR}/max_rate", BOOT_ID}
RUNNABLE = frozenset(
    {
        ("nvpmodel", "-q"),
        *(("nvpmodel", "-m", str(mode)) for mode in NVPMODEL_MODES),
        ("jetson_clocks",),
        ("jetson_clocks", "--store", JETSON_CLOCKS_STORE),
        ("jetson_clocks", "--restore", JETSON_CLOCKS_STORE),
    }
)


def _allowed(path: object, allowed: frozenset[str], op: str) -> str:
    """Return path when it is in the allow-list of op; else raise PermissionError."""
    if not isinstance(path, str) or path not in allowed:
        raise PermissionError(f"refused: {op} {path!r} is not in the allow-list")
    return path


class RootOps:
    """The ops on the real board (fake_root None) or on the fake tree under fake_root (dry mode)."""

    def __init__(self, fake_root: str | None) -> None:
        self.fake_root = fake_root

    # ---- files
    def _real_path(self, path: str) -> str:
        if self.fake_root is None:
            return path
        return os.path.join(self.fake_root, path.lstrip("/"))

    def _read(self, path: str) -> str:
        with open(self._real_path(path), encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()

    def _write(self, path: str, value: str) -> None:
        real = self._real_path(path)
        if self.fake_root is not None:
            os.makedirs(os.path.dirname(real), exist_ok=True)
        with open(real, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(value)

    # ---- ops
    def op_write(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Write msg["value"] to the allow-listed msg["path"]; reply with the content read back."""
        path, value = _allowed(msg["path"], WRITABLE, "write"), str(msg["value"])
        if self.fake_root is not None:
            self._dry_check_devfreq(path, value)
        self._write(path, value)
        if self.fake_root is not None:
            self._dry_clamp_cur(path)
        return {"ok": True, "readback": self._read(path)}

    def op_read(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Reply with the content of the allow-listed msg["path"]."""
        return {"ok": True, "value": self._read(_allowed(msg["path"], READABLE, "read"))}

    def op_run(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Run the allow-listed msg["argv"] with msg["timeout_s"]; reply with rc and output (rc != 0 is no error)."""
        argv = tuple(str(a) for a in msg["argv"])
        if argv not in RUNNABLE:
            raise PermissionError(f"refused: run {list(argv)} is not in the allow-list")
        if self.fake_root is not None:
            rc, out = self._dry_run(argv)
        else:
            proc = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=float(msg["timeout_s"]),
                check=False,
            )
            rc, out = proc.returncode, proc.stdout
        return {"ok": True, "rc": rc, "out": out}

    # ---- dry-mode emulation
    def _dry_check_devfreq(self, path: str, value: str) -> None:
        """The kernel refuses min_freq > max_freq (EINVAL); emulate it so a wrong write order fails."""
        if path not in (GPU_MIN, GPU_MAX):
            return
        other = int(self._read(GPU_MAX if path == GPU_MIN else GPU_MIN))
        new = int(value)
        if (path == GPU_MIN and new > other) or (path == GPU_MAX and new < other):
            raise OSError(errno.EINVAL, "Invalid argument (min_freq > max_freq)")

    def _dry_clamp_cur(self, path: str) -> None:
        if path not in (GPU_MIN, GPU_MAX):
            return
        lo, hi, cur = (int(self._read(p)) for p in (GPU_MIN, GPU_MAX, GPU_CUR))
        self._write(GPU_CUR, str(min(max(cur, lo), hi)))

    def _dry_set_range(self, lo: int, hi: int) -> None:
        """Write min_freq and max_freq in the order that keeps min <= max (what the real tool does)."""
        order = (GPU_MAX, GPU_MIN) if lo >= int(self._read(GPU_MIN)) else (GPU_MIN, GPU_MAX)
        for path in order:
            self.op_write({"path": path, "value": lo if path == GPU_MIN else hi})

    def _dry_run(self, argv: tuple[str, ...]) -> tuple[int, str]:
        """Emulate one allow-listed command on the fake tree."""
        if argv == ("nvpmodel", "-q"):
            mode = int(self._read(NVPMODEL_STATE))
            return 0, f"NV Power Mode: {NVPMODEL_MODES[mode]}\n{mode}\n"
        if argv[0] == "nvpmodel":
            self._write(NVPMODEL_STATE, f"{argv[2]}\n")
        elif argv == ("jetson_clocks",):
            top = max(int(f) for f in self._read(GPU_LEVELS).split())
            self._dry_set_range(top, top)
        elif argv[1] == "--store":
            self._write(
                JETSON_CLOCKS_STORE,
                json.dumps({"min_freq": self._read(GPU_MIN), "max_freq": self._read(GPU_MAX)}),
            )
        else:
            state = json.loads(self._read(JETSON_CLOCKS_STORE))
            self._dry_set_range(int(state["min_freq"]), int(state["max_freq"]))
        return 0, ""


def serve(helper: RootOps, stdin: IO[str], stdout: IO[str]) -> int:
    """Send the hello, then answer one request per JSON line until stop or EOF; return the exit code 0."""

    def emit(obj: dict[str, Any]) -> None:
        stdout.write(json.dumps(obj) + "\n")
        stdout.flush()

    uid = os.getuid() if hasattr(os, "getuid") else -1
    emit({"op": "hello", "pid": os.getpid(), "uid": uid, "fake_root": helper.fake_root})
    ops: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "write": helper.op_write,
        "read": helper.op_read,
        "run": helper.op_run,
    }
    for line in stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        if msg.get("op") == "stop":
            emit({"ok": True})
            return 0
        try:
            if msg.get("op") not in ops:
                raise ValueError(f"unknown op {msg.get('op')!r}")
            reply = ops[msg["op"]](msg)
        except Exception as exc:  # noqa: BLE001 - every failure goes back to the client; the helper keeps serving
            reply = {"ok": False, "err": f"{type(exc).__name__}: {exc}"}
        emit(reply)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse --fake-root and serve stdin and stdout."""
    ap = argparse.ArgumentParser(description="CoExit root helper (allow-listed board writes and tools)")
    ap.add_argument("--fake-root", default=None, help="dry mode: re-root every path under this directory")
    args = ap.parse_args(argv)
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    return serve(RootOps(args.fake_root), sys.stdin, sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
