"""Fake `sudo` for tests/test_dod_sudo.py (run as a script, never imported).

Usage:  python fake_sudo.py --log FILE [--fake-root DIR] [--expect-sha256 HEX] [--refuse] [--delay-hello S]
                            -- SUDO_ARGS

SUDO_ARGS are the arguments after "sudo" in coexit.board.root_helper_client.helper_argv: the sudo flags -n, -S, -k and
-p PROMPT, then the command. The test points root_helper_client.SUDO_ARGV at this script. Behaviour, like the real sudo:

1. -S: read ONE line from stdin byte by byte (the secret); log only its length. --expect-sha256 set and the
   sha256 of the line differs: print "Sorry, try again." and exit 1. -n: read nothing from stdin.
2. --refuse: print "Sorry, try again." and exit 1 without starting the command.
3. Else run the command (with "--fake-root DIR" appended) and forward the rest of stdin to it line by line, and
   its stdout back. --delay-hello S holds the first line the command prints (the hello) for S seconds.

Every event is appended to --log as "<seq> <kind> <text>". Kinds: ARGV and ENV (JSON of sys.argv and os.environ,
so the test can check that the secret is in neither), PW (length only), NOPW, REFUSE, IN, OUT.
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import threading
import time


class Log:
    def __init__(self, path):
        self._path = path
        self._lock = threading.Lock()
        self._seq = 0

    def add(self, kind, text=""):
        with self._lock:
            self._seq += 1
            with open(self._path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(f"{self._seq} {kind} {text}\n")


def read_line_bytewise(fd=0):
    buf = b""
    while True:
        ch = os.read(fd, 1)
        if not ch or ch == b"\n":
            return buf
        buf += ch


def split_sudo_args(args):
    """Return (read_secret, command) from the sudo flags -n, -S, -k, -p PROMPT and the command after them."""
    read_secret, i = False, 0
    while i < len(args) and args[i].startswith("-"):
        read_secret = read_secret or args[i] == "-S"
        i += 2 if args[i] == "-p" else 1
    return read_secret, args[i:]


def forward_stdin(child, log):
    for raw in iter(sys.stdin.buffer.readline, b""):
        log.add("IN", raw.decode("utf-8", "replace").rstrip("\r\n"))
        try:
            child.stdin.write(raw)
            child.stdin.flush()
        except OSError:
            return
    with contextlib.suppress(OSError):
        child.stdin.close()


def refuse(log):
    log.add("REFUSE")
    sys.stderr.write("Sorry, try again.\n")
    sys.stderr.flush()
    return 1


def main(argv):
    split = argv.index("--")
    own, sudo_args = argv[:split], argv[split + 1 :]
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--fake-root", default=None)
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--refuse", action="store_true")
    ap.add_argument("--delay-hello", type=float, default=0.0)
    args = ap.parse_args(own)
    log = Log(args.log)
    log.add("ARGV", json.dumps(sys.argv))
    log.add("ENV", json.dumps(dict(os.environ)))
    read_secret, cmd = split_sudo_args(sudo_args)
    if read_secret:
        secret = read_line_bytewise(0).rstrip(b"\r")
        log.add("PW", f"len={len(secret)}")
        if args.expect_sha256 is not None and hashlib.sha256(secret).hexdigest() != args.expect_sha256:
            return refuse(log)
    else:
        log.add("NOPW")
    if args.refuse:
        return refuse(log)
    if args.fake_root is not None:
        cmd = [*cmd, "--fake-root", args.fake_root]
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    threading.Thread(target=forward_stdin, args=(child, log), daemon=True).start()
    first = True
    for raw in iter(child.stdout.readline, b""):
        if first and args.delay_hello > 0:
            time.sleep(args.delay_hello)
        first = False
        log.add("OUT", raw.decode("utf-8", "replace").rstrip("\r\n"))
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
    return child.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
