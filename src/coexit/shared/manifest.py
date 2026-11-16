"""Run manifest parts: the code state (git), the host packages and the board release (run.json fields).

Standard library and core only (Python 3.10). Ported from the legacy exp2/serve/run_session.py of build 7cd1616
(git_info :114-124, the host and board blocks of write_session :313-326), with `git describe` and the diff file
added. Package versions come from the installed metadata, so numpy is never imported here.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from coexit.core.records import BoardInfo, GitInfo, HostInfo

GIT_TIMEOUT_S = 30
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
NV_TEGRA_RELEASE = Path("/etc/nv_tegra_release")


def _git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, timeout=GIT_TIMEOUT_S, check=True
    )
    return done.stdout


def git_info(repo: Path, diff_path: Path | None = None) -> GitInfo:
    """Return the code state of ``repo``; write ``git diff HEAD`` to ``diff_path`` when the tree is dirty.

    diff_sha256 is the sha256 of the ``git diff HEAD`` bytes when dirty (legacy run_session.py:121), else None.
    When git fails (no git, not a repo) the state is commit "unknown", dirty True and no diff (legacy :122-123).
    """
    try:
        commit = _git(repo, "rev-parse", "HEAD").decode("utf-8").strip() or "unknown"
        describe = _git(repo, "describe", "--always", "--dirty").decode("utf-8").strip() or commit
        dirty = bool(_git(repo, "status", "--porcelain").strip())
        diff = _git(repo, "diff", "HEAD") if dirty else None
    except (OSError, subprocess.SubprocessError):
        return GitInfo(commit="unknown", describe="unknown", dirty=True, diff_sha256=None)
    if diff is not None and diff_path is not None:
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        diff_path.write_bytes(diff)
    sha = None if diff is None else hashlib.sha256(diff).hexdigest()
    return GitInfo(commit=commit, describe=describe, dirty=dirty, diff_sha256=sha)


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _first_line(path: Path) -> str | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return lines[0].strip() if lines else None


def host_info() -> HostInfo:
    """Return the interpreter, the numpy and pydantic versions, the platform and the boot id (None off Linux)."""
    return HostInfo(
        python=platform.python_version(),
        numpy=_version("numpy"),
        pydantic=_version("pydantic"),
        platform=f"{sys.platform}-{platform.machine()}",
        boot_id=_first_line(BOOT_ID),
    )


def board_info(
    nvpmodel: str | None, devfreq_start: dict[str, Any] | None, devfreq_end: dict[str, Any] | None
) -> BoardInfo:
    """Return the board block of run.json: the L4T release line plus the given nvpmodel and devfreq readings.

    Args:
        nvpmodel: Output of ``nvpmodel -q`` (read through the root helper), None in a dry run.
        devfreq_start: GPU devfreq readback before the first condition, None in a dry run.
        devfreq_end: GPU devfreq readback after the last condition, None in a dry run.
    """
    return BoardInfo(
        nv_tegra_release=_first_line(NV_TEGRA_RELEASE),
        nvpmodel=nvpmodel,
        devfreq_start=devfreq_start,
        devfreq_end=devfreq_end,
    )
