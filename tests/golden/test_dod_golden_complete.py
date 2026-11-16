"""DoD 4 (completeness): every numeric token of the paper has exactly one golden entry.

The test reads paper/ and tests/golden/paper_numbers/*.toml in the repository, so it never skips. Per part it checks
the fields of each entry, that the entries cover the tokens of the part range exactly once, that each line hint and
`printed` string sit at their token, and that no ref entry is in the abstract. Across parts it checks the token counts,
the per-file entry counts, unique keys and refs. One part runs alone with `-k <part>`, for example `-k results_main`.
The file format is described in tests/golden/README.md.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import cache

import pytest

from conftest import need
from tests.golden.tokens import GOLDEN, Entry, Token, load_part, read_tex, tex_files, tokens

# Part file -> (tex file, first line, last line or None for the end). results.tex is split at its \subsection lines.
PARTS: dict[str, tuple[tuple[str, int, int | None], ...]] = {
    "abstract": (("main.tex", 1, None),),
    "introduction": (("sections/introduction.tex", 1, None),),
    "related": (("sections/related.tex", 1, None),),
    "model": (("sections/model.tex", 1, None),),
    "method": (("sections/method.tex", 1, None),),
    "setup": (("sections/setup.tex", 1, None),),
    "results_profiling": (("sections/results.tex", 1, 32),),
    "results_main": (("sections/results.tex", 33, 110),),
    "results_lp": (("sections/results.tex", 111, 145),),
    "results_rest": (("sections/results.tex", 146, None),),
    "discussion_conclusions": (("sections/discussion.tex", 1, None), ("sections/conclusions.tex", 1, None)),
}
# Measured on the paper copy (commit 5ebff0b), 872 in total. A paper update changes these on purpose.
TOKEN_COUNTS = {
    "main.tex": 7,
    "sections/conclusions.tex": 12,
    "sections/discussion.tex": 12,
    "sections/introduction.tex": 23,
    "sections/method.tex": 47,
    "sections/model.tex": 23,
    "sections/related.tex": 24,
    "sections/results.tex": 599,
    "sections/setup.tex": 125,
}
MODULES = frozenset(
    {"slowdown", "capacity", "setup", "main_table", "main_prose", "requests", "lp", "deadline", "theta"}
)
KINDS = frozenset({"data", "config", "cited", "structural", "ref"})
KEY = re.compile(r"[a-z0-9_.]+")
PRINTED = re.compile(r"(\$-\$|[-+])?\d+(\.\d+)?(\^\\dagger|\^\{\\mathrm\{ns\}\}|\$\^\\dagger\$)?")
SHOW = 40


@cache
def _tokens(tex: str) -> tuple[Token, ...]:
    """Return the tokens of one tex file."""
    return tuple(tokens(tex))


@cache
def _source(tex: str) -> str:
    """Return the source of one tex file."""
    return read_tex(tex)


@cache
def _entries(part: str) -> tuple[Entry, ...]:
    """Return the entries of one part file; fail when the file is missing."""
    path = need(GOLDEN / f"{part}.toml", "write it by hand (format: tests/golden/README.md)")
    return tuple(load_part(path))


def _all_entries() -> list[Entry]:
    """Return the entries of every part file."""
    return [e for part in sorted(PARTS) for e in _entries(part)]


def _report(problems: list[str]) -> str:
    """Return the first problems as one message."""
    more = f"\n... and {len(problems) - SHOW} more" if len(problems) > SHOW else ""
    return f"{len(problems)} problems:\n" + "\n".join(problems[:SHOW]) + more


def _where(e: Entry) -> str:
    """Return a short location of an entry for messages."""
    return f"{e.part}: {e.tex}#{e.token} line {e.line} ({e.key or 'ref ' + str(e.ref)})"


def _in_range(tok: Token, first: int, last: int | None) -> bool:
    """Return True when the token lies in the line range."""
    return tok.line >= first and (last is None or tok.line <= last)


def _range_tokens(part: str) -> dict[tuple[str, int], Token]:
    """Return the tokens of a part range, keyed by (tex, index)."""
    return {
        (tex, t.index): t
        for tex, first, last in PARTS[part]
        for t in _tokens(tex)
        if _in_range(t, first, last)
    }


def _ref_problems(e: Entry) -> list[str]:
    """Return the field problems of a ref entry."""
    problems = []
    if e.part == "abstract":
        problems.append(f"{_where(e)}: every abstract token gets its own key (no ref)")
    if not isinstance(e.ref, str) or not KEY.fullmatch(e.ref):
        problems.append(f"{_where(e)}: ref must be a key matching [a-z0-9_.]+")
    if e.key or e.module or e.definition or e.source or e.legacy is not None:
        problems.append(f"{_where(e)}: a ref entry has only tex, token, line, printed, kind and ref")
    return problems


def _key_problems(e: Entry) -> list[str]:
    """Return the field problems of a data, config, cited or structural entry."""
    where = _where(e)
    problems = []
    if not isinstance(e.key, str) or not KEY.fullmatch(e.key) or not e.key.startswith(e.part + "."):
        problems.append(f"{where}: key must match [a-z0-9_.]+ and start with '{e.part}.'")
    if e.ref is not None:
        problems.append(f"{where}: only a ref entry has ref")
    if not e.definition:
        problems.append(f"{where}: definition is missing")
    if e.kind in ("data", "config"):
        if e.module not in MODULES:
            problems.append(f"{where}: module {e.module!r} is not one of {sorted(MODULES)}")
        if not e.source:
            problems.append(f"{where}: source is missing")
    elif e.module is not None:
        problems.append(f"{where}: only data and config entries have a module")
    if e.kind == "cited" and not e.source:
        problems.append(f"{where}: a cited entry names the cited work in source")
    return problems


def _field_problems(e: Entry) -> list[str]:
    """Return every field problem of one entry."""
    problems = [f"{_where(e)}: unknown field {name}" for name in e.extra]
    if e.kind not in KINDS:
        return [*problems, f"{_where(e)}: kind {e.kind!r} is not one of {sorted(KINDS)}"]
    return problems + (_ref_problems(e) if e.kind == "ref" else _key_problems(e))


def _printed_at(e: Entry, tok: Token) -> bool:
    """Return True when `printed` is the tex text around the token and covers no other token."""
    src, size = _source(e.tex), len(e.printed)
    for start in range(max(0, tok.end - size), tok.start + 1):
        end = start + size
        if src.startswith(e.printed, start) and all(
            t is tok or t.end <= start or t.start >= end for t in _tokens(e.tex)
        ):
            return True
    return False


def _token_problems(e: Entry) -> list[str]:
    """Return the problems of the token, line and printed fields of one entry."""
    where = _where(e)
    if e.tex not in TOKEN_COUNTS:
        return [f"{where}: tex {e.tex!r} is not one of {sorted(TOKEN_COUNTS)}"]
    toks = _tokens(e.tex)
    if not isinstance(e.token, int) or not 0 <= e.token < len(toks):
        return [f"{where}: token must be an index in 0..{len(toks) - 1}"]
    tok = toks[e.token]
    problems = []
    if not e.cell and e.line != tok.line:
        problems.append(f"{where}: token {tok.text!r} is on line {tok.line}")
    if not isinstance(e.printed, str) or not PRINTED.fullmatch(e.printed):
        problems.append(f"{where}: printed {e.printed!r} does not match {PRINTED.pattern}")
    elif not _printed_at(e, tok):
        context = _source(e.tex)[max(0, tok.start - 25) : tok.end + 25].replace("\n", " ")
        problems.append(
            f"{where}: printed {e.printed!r} is not the text at token {tok.text!r}: ...{context}..."
        )
    return problems


def test_token_counts() -> None:
    """The tokenizer gives the measured count per tex file (872 in total)."""
    assert tex_files() == sorted(TOKEN_COUNTS, key=lambda tex: (tex != "main.tex", tex))
    assert {tex: len(_tokens(tex)) for tex in TOKEN_COUNTS} == TOKEN_COUNTS


def test_parts_cover_paper() -> None:
    """The part ranges cover every token of the paper exactly once."""
    owners = Counter(key for part in PARTS for key in _range_tokens(part))
    every = {(tex, t.index) for tex in TOKEN_COUNTS for t in _tokens(tex)}
    assert set(owners) == every
    assert all(n == 1 for n in owners.values())


@pytest.mark.parametrize("part", sorted(PARTS))
def test_part_fields(part: str) -> None:
    """Every entry of the part has the fields of its kind."""
    problems = [p for e in _entries(part) for p in _field_problems(e)]
    assert not problems, _report(problems)


@pytest.mark.parametrize("part", sorted(PARTS))
def test_part_tokens(part: str) -> None:
    """The entries of the part cover each token of its range once, at the right line and printed string."""
    entries = _entries(part)
    problems = [p for e in entries for p in _token_problems(e)]
    want = _range_tokens(part)
    seen = Counter((e.tex, e.token) for e in entries)
    problems += [f"{part}: {tex}#{i} has {n} entries" for (tex, i), n in sorted(seen.items()) if n > 1]
    problems += [
        f"{part}: no entry for {tex}#{i} {want[tex, i].text!r} (line {want[tex, i].line})"
        for tex, i in sorted(set(want) - set(seen))
    ]
    problems += [f"{part}: {tex}#{i} lies outside the part range" for tex, i in sorted(set(seen) - set(want))]
    assert not problems, _report(problems)


@pytest.mark.parametrize("tex", sorted(TOKEN_COUNTS))
def test_tex_entry_count(tex: str) -> None:
    """Per tex file, the entries of all parts (table cells and refs included) number the tokens."""
    assert sum(e.tex == tex for e in _all_entries()) == len(_tokens(tex))


def test_keys_unique() -> None:
    """No key appears twice across the part files (table cells included)."""
    counts = Counter(e.key for e in _all_entries() if e.kind != "ref")
    twice = sorted(key for key, n in counts.items() if n > 1)
    assert not twice, _report([f"key {key} appears {counts[key]} times" for key in twice])


def test_refs_resolve() -> None:
    """Every ref names a key of any part file that prints the same string."""
    entries = _all_entries()
    keys = {e.key: e for e in entries if e.kind != "ref"}
    problems = []
    for e in (e for e in entries if e.kind == "ref"):
        target = keys.get(e.ref)
        if target is None:
            problems.append(f"{_where(e)}: ref {e.ref!r} is not a key")
        elif target.printed != e.printed:
            problems.append(f"{_where(e)}: prints {e.printed!r} but {e.ref} prints {target.printed!r}")
    assert not problems, _report(problems)
