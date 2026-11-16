"""DoD 4 (tier A): every data and config number of the paper equals the build output, string for string.

For each data or config entry of tests/golden/paper_numbers/*.toml (table cells included), the test reads
outputs/derived/numbers/<module>.json and compares its `printed` string with the golden `printed`. The file is a JSON
list of PaperNumber objects with at least `key` and `printed`. A missing file fails through conftest.need with the
build command, never skips. Keys with a decided row (owner column filled) in tests/golden/DISCREPANCIES.md are left
out. Test ids are "<module>:<key>", so one numbers slice runs with `-k "<module>:"` (the colon keeps `-k lp` from
also selecting keys that contain "lp").
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest

from conftest import need
from tests.golden.tokens import GOLDEN, Entry, load_part

ROOT = Path(__file__).resolve().parents[2]
NUMBERS = ROOT / "outputs" / "derived" / "numbers"
DISCREPANCIES = Path(__file__).resolve().parent / "DISCREPANCIES.md"


def decided_keys(path: Path = DISCREPANCIES) -> set[str]:
    """Return the keys of the DISCREPANCIES.md rows whose owner column is filled.

    Args:
        path: The DISCREPANCIES.md file. A missing file decides nothing.

    Returns:
        The decided keys.
    """
    if not path.exists():
        return set()
    header: list[str] | None = None
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("|") or set(line.strip()) <= set("|-: "):
            continue
        cells = [c.strip().strip("`").strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells if {"key", "owner"} <= set(cells) else None
            continue
        row = dict(zip(header, cells, strict=False))
        if row.get("key") and row.get("owner"):
            keys.add(row["key"])
    return keys


def _cases() -> list:
    """Return one pytest param per data or config entry that no DISCREPANCIES row decides."""
    decided = decided_keys()
    entries: list[Entry] = [e for path in sorted(GOLDEN.glob("*.toml")) for e in load_part(path)]
    cases = [
        pytest.param(e, id=f"{e.module}:{e.key}")
        for e in entries
        if e.kind in ("data", "config") and e.key not in decided
    ]
    return cases or [pytest.param(None, id="no-golden-entries")]


@cache
def built(module: str) -> dict[str, str]:
    """Return key -> printed of one numbers module output; fail when the build has not written it.

    Args:
        module: Name of the numbers module, for example "main_table".

    Returns:
        Map from key to printed string.
    """
    path = need(NUMBERS / f"{module}.json", f"python -m coexit.analysis build --step numbers_{module}")
    return {row["key"]: row["printed"] for row in json.loads(path.read_text(encoding="utf-8"))}


@pytest.mark.build
@pytest.mark.parametrize("entry", _cases())
def test_printed_equals_golden(entry: Entry | None) -> None:
    """The build prints the golden string for this key."""
    if entry is None:
        pytest.fail("tests/golden/paper_numbers/*.toml holds no data or config entry", pytrace=False)
    numbers = built(entry.module)
    assert entry.key in numbers, f"{entry.module}.json has no key {entry.key}"
    assert numbers[entry.key] == entry.printed
