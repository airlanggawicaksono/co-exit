"""Shared pytest helpers. A missing input fails the test; it never skips (DoD: 0 skipped)."""

from pathlib import Path

import pytest


def need(path, cmd: str) -> Path:
    """Return the path if it exists, else fail with the command that creates it."""
    p = Path(path)
    if not p.exists():
        pytest.fail(f"missing {p}; create it with: {cmd}", pytrace=False)
    return p
