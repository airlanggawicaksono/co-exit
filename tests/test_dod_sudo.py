"""DoD 15 (sudo part, PLAN_v1 sec. 5.5 and v1.1 minor 14): the root helper in both sudo modes and in dry mode.

The real sudo never runs: root_helper_client.SUDO_ARGV points at tests/fake_sudo.py, which parses the sudo flags of
helper_argv, reads the secret line like ``sudo -S`` and logs its argv and env. The helper runs for real, in dry
mode under a fake board tree.

| Test | Proves |
|---|---|
| test_helper_argv_builds_the_start_commands | the exact nopasswd, stdin and dry commands |
| test_nopasswd_mode_passes_requests_through | -n: no secret read, every request forwarded after the hello |
| test_stdin_mode_secret_never_leaks | -S: the secret goes down the pipe once; not in env, argv, log.jsonl, any run file |
| test_refused_start_raises_sudo_error | a wrong secret or a refusing sudo -> SudoError (a ClockError), fast |
| test_no_hello_raises_sudo_error | a silent sudo -> SudoError after the hello timeout |
| test_installed_helper_must_equal_the_repo_file | the sha256 check of the installed helper |
| test_read_secret_takes_one_line | stdin mode reads one line; an empty stdin -> SudoError |
| test_dry_mode_refuses_outside_the_allow_list | refused writes, reads and runs; nothing written; the helper keeps serving |
| test_non_json_stdin_lines_get_no_reply | junk lines are dropped |
"""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from coexit.board import root_helper_client
from coexit.board.clocks import BoardClocks
from coexit.board.fake_board_tree import make_dry_root
from coexit.board.root_helper import BOOT_ID, DEVFREQ_DIR
from coexit.board.root_helper_client import HELPER_FILE, RootHelper, SudoError
from coexit.core.request_types import ClockError
from coexit.shared.logs import start_run_logging, stop_run_logging

FAKE_SUDO = Path(__file__).with_name("fake_sudo.py")
LEVELS = (306, 408, 510, 612, 714, 816, 918, 1020)  # configs/device/orin_nano_maxn.toml
MAX_F, MIN_F = f"{DEVFREQ_DIR}/max_freq", f"{DEVFREQ_DIR}/min_freq"
SECRET = "s3cret-for-fake-sudo-7"
DECOY = "stale-legacy-env-value-9"
SECRET_SHA = hashlib.sha256(SECRET.encode()).hexdigest()


@pytest.fixture
def run_dir(tmp_path):
    """A run directory that holds the fake board tree, the fake sudo log and log.jsonl."""
    path = tmp_path / "run"
    make_dry_root(path / "dry_root", LEVELS)
    return path


@pytest.fixture
def fake_sudo(monkeypatch, run_dir):
    """Return use(*flags): point root_helper_client at tests/fake_sudo.py with these flags and the dry tree of run_dir."""

    def use(*flags):
        prefix = [sys.executable, str(FAKE_SUDO), "--log", str(run_dir / "sudo.log")]
        prefix += ["--fake-root", str(run_dir / "dry_root"), *flags, "--"]
        monkeypatch.setattr(root_helper_client, "SUDO_ARGV", tuple(prefix))
        monkeypatch.setattr(root_helper_client, "SYSTEM_PYTHON", sys.executable)

    return use


def fake_log(run_dir):
    """Return the (kind, text) pairs of the fake sudo log ("<seq> <kind> <text>" per line)."""
    lines = (run_dir / "sudo.log").read_text(encoding="utf-8").splitlines()
    return [tuple(line.split(" ", 2)[1:]) for line in lines]


def fread(run_dir, path):
    return (run_dir / "dry_root" / path.lstrip("/")).read_text().strip()


def test_helper_argv_builds_the_start_commands(tmp_path):
    path = "/opt/coexit/root_helper.py"
    assert root_helper_client.helper_argv("nopasswd", path) == [
        "sudo",
        "-n",
        "/usr/bin/python3",
        "-I",
        "-B",
        path,
    ]
    assert root_helper_client.helper_argv("stdin", path) == [
        "sudo",
        "-S",
        "-k",
        "-p",
        "",
        "/usr/bin/python3",
        "-I",
        "-B",
        path,
    ]
    dry = [sys.executable, "-I", "-B", str(HELPER_FILE), "--fake-root", str(tmp_path)]
    assert root_helper_client.helper_argv("dry", fake_root=tmp_path) == dry
    with pytest.raises(ValueError, match="needs helper_path"):
        root_helper_client.helper_argv("nopasswd")


def test_nopasswd_mode_passes_requests_through(fake_sudo, run_dir):
    fake_sudo()
    helper = root_helper_client.open_root_helper("nopasswd", helper_path=str(HELPER_FILE))
    try:
        assert helper.hello["op"] == "hello"
        assert helper.write(MAX_F, 714000000) == "714000000"
        assert helper.read(MAX_F) == "714000000"
    finally:
        helper.close()
    rows = fake_log(run_dir)
    kinds = [k for k, _ in rows]
    assert "NOPW" in kinds and "PW" not in kinds
    assert [json.loads(t)["op"] for k, t in rows if k == "IN"] == ["write", "read", "stop"]
    hello_at = next(i for i, (k, t) in enumerate(rows) if k == "OUT" and '"hello"' in t)
    assert hello_at < kinds.index("IN")  # no request before the hello
    assert fread(run_dir, MAX_F) == "714000000"


def test_stdin_mode_secret_never_leaks(fake_sudo, run_dir, monkeypatch):
    monkeypatch.setenv(
        root_helper_client.LEGACY_SECRET_ENV, DECOY
    )  # a stale legacy export must not reach any child
    fake_sudo("--expect-sha256", SECRET_SHA)
    listener = start_run_logging(run_dir / "log.jsonl", "DEBUG")
    try:
        secret = root_helper_client.read_secret(io.StringIO(SECRET + "\n"))
        board = BoardClocks(
            root_helper_client.open_root_helper("stdin", helper_path=str(HELPER_FILE), secret=secret)
        )
        try:
            board.ensure_power_mode(2)
            board.store_jetson_clocks()
            assert board.pin(816, 3199.0) == {"arm": "pinned", "gpu_mhz": 816, "emc_mhz": 3199.0}
            assert board.snapshot()["power_mode_id"] == 2
            board.restore_jetson_clocks()
        finally:
            board.close()
    finally:
        stop_run_logging(listener)
    assert (fread(run_dir, MIN_F), fread(run_dir, MAX_F)) == ("306000000", "1020000000")
    rows = fake_log(run_dir)
    assert [t for k, t in rows if k == "PW"] == [f"len={len(SECRET)}"]
    assert root_helper_client.LEGACY_SECRET_ENV not in json.loads(next(t for k, t in rows if k == "ENV"))
    events = [json.loads(line)["event"] for line in (run_dir / "log.jsonl").read_text().splitlines()]
    assert "sudo_mode" in events and "clocks_set" in events
    files = [p for p in run_dir.rglob("*") if p.is_file()]
    assert len(files) > 40  # dry tree, store file, sudo.log, log.jsonl
    leaks = [p for p in files if SECRET.encode() in p.read_bytes() or DECOY.encode() in p.read_bytes()]
    assert leaks == []
    assert SECRET not in os.environ.values()
    assert DECOY not in root_helper_client.env_without_secret().values()


@pytest.mark.parametrize(
    ("mode", "flags", "secret"),
    [("stdin", ("--expect-sha256", SECRET_SHA), "the-wrong-one"), ("nopasswd", ("--refuse",), None)],
)
def test_refused_start_raises_sudo_error(fake_sudo, run_dir, mode, flags, secret):
    fake_sudo(*flags)
    start = time.monotonic()
    with pytest.raises(SudoError, match="exited before hello"):
        root_helper_client.open_root_helper(mode, helper_path=str(HELPER_FILE), secret=secret)
    assert time.monotonic() - start < root_helper_client.HELLO_TIMEOUT_S
    assert issubclass(SudoError, ClockError)
    assert "REFUSE" in [k for k, _ in fake_log(run_dir)]


def test_no_hello_raises_sudo_error(fake_sudo):
    fake_sudo("--delay-hello", "60")
    start = time.monotonic()
    with pytest.raises(SudoError, match="no hello within"):
        RootHelper.start(root_helper_client.helper_argv("nopasswd", str(HELPER_FILE)), hello_timeout_s=0.8)
    assert 0.7 < time.monotonic() - start < 10


def test_installed_helper_must_equal_the_repo_file(tmp_path):
    copy = tmp_path / "root_helper.py"
    shutil.copyfile(HELPER_FILE, copy)
    root_helper_client.check_installed_helper(str(copy))
    copy.write_bytes(HELPER_FILE.read_bytes() + b"# changed\n")
    with pytest.raises(SudoError, match="differs"):
        root_helper_client.check_installed_helper(str(copy))
    with pytest.raises(SudoError, match="cannot read"):
        root_helper_client.check_installed_helper(str(tmp_path / "missing.py"))


def test_read_secret_takes_one_line():
    assert root_helper_client.read_secret(io.StringIO("abc\r\nrest\n")) == "abc"
    with pytest.raises(SudoError, match="no secret line"):
        root_helper_client.read_secret(io.StringIO(""))


def test_dry_mode_refuses_outside_the_allow_list(tmp_path):
    root = make_dry_root(tmp_path / "root", LEVELS)
    helper = root_helper_client.open_root_helper("dry", fake_root=root)
    refused = [
        ("write", ("/etc/passwd", "x")),
        ("write", (f"{DEVFREQ_DIR}/../../../../etc/passwd", "x")),
        ("write", (f"{DEVFREQ_DIR}/governor", "performance")),
        ("read", ("/etc/shadow",)),
        ("run", (["reboot"], 1.0)),
        ("run", (["nvpmodel", "-m", "9"], 1.0)),
        ("run", (["jetson_clocks", "--store", "/tmp/store"], 1.0)),
    ]
    try:
        assert helper.hello["fake_root"] == str(root)
        for op, args in refused:
            with pytest.raises(ClockError, match="refused"):
                getattr(helper, op)(*args)
        assert helper.read(BOOT_ID) == "dry-boot"  # the helper keeps serving
    finally:
        helper.close()
    assert not (root / "etc" / "passwd").exists()
    assert not (root / "tmp").exists()
    assert (root / DEVFREQ_DIR.lstrip("/") / "governor").read_text().strip() == "nvhost_podgov"


def test_non_json_stdin_lines_get_no_reply(tmp_path):
    root = make_dry_root(tmp_path / "root", LEVELS)
    junk = ["not json at all\n", "\n", "[1, 2, 3]\n", '"a string"\n', "42\n", "{broken\n"]
    good = [json.dumps({"op": "read", "path": BOOT_ID}) + "\n", json.dumps({"op": "stop"}) + "\n"]
    argv = root_helper_client.helper_argv("dry", fake_root=root)
    res = subprocess.run(
        argv, input="".join(junk + good), capture_output=True, text=True, timeout=30, check=False
    )
    replies = [json.loads(line) for line in res.stdout.splitlines()]
    assert replies[0]["op"] == "hello"
    assert replies[1:] == [{"ok": True, "value": "dry-boot"}, {"ok": True}]
