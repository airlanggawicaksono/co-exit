"""Numeric tokens of the paper copy, and the reader of the golden files that classify them.

The tokenizer is a port of the review tokenizer (872 tokens over the paper copy, kept at
R/.claude/work/coexit-clean-repo/tools/tokens.py). The cleaning rules are the same. One change keeps positions: a
cleaned span is blanked to spaces of the same length (newlines kept) instead of being removed, so every token keeps
its offset and its line in the tex source. The token sequence is the same as in the review tokenizer.

Token index = position of the token in its tex file, counted from 0. Only the abstract of main.tex is read.

The reader loads tests/golden/paper_numbers/<part>.toml and expands each [[table]] into one entry per cell.
tests/golden/README.md describes the file format.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import tomllib

PAPER = Path(__file__).resolve().parents[2] / "paper"
GOLDEN = Path(__file__).resolve().parent / "paper_numbers"
MAIN = "main.tex"
N_FIELDS = frozenset(
    {"key", "tex", "token", "line", "printed", "kind", "module", "definition", "source", "legacy", "ref"}
)
TABLE_FIELDS = frozenset(
    {
        "key",
        "tex",
        "kind",
        "module",
        "source",
        "rows",
        "cols",
        "first_tokens",
        "printed",
        "definition",
        "legacy",
    }
)
TABLE_REQUIRED = TABLE_FIELDS - {"legacy"}

_CMDS = (
    "label|ref|eqref|cite|citet|citep|includegraphics|input|usepackage|documentclass|bibliography|"
    "bibliographystyle|begin|end|todo|hspace|vspace|multicolumn|cmidrule|setlength|arraystretch"
)
_CLEAN = (
    re.compile(r"(?<!\\)%.*"),
    re.compile(r"\\(" + _CMDS + r")\*?(\[[^\]]*\])?\{[^}]*\}"),
    re.compile(r"\[(width|height|scale)=[^\]]*\]"),
    re.compile(r"[0-9.]+\\(linewidth|textwidth|columnwidth)"),
)
_NUMBER = re.compile(r"(?<![A-Za-z_\\])\d+(?:\.\d+)?")
_NOT_NEWLINE = re.compile(r"[^\n]")


@dataclass(frozen=True)
class Token:
    """One numeric token of a tex file.

    Attributes:
        tex: Path of the tex file relative to paper/, for example "sections/results.tex".
        index: Position of the token in its tex file, counted from 0.
        line: Line of the token in the tex file, counted from 1.
        start: Offset of the first character of the token in the tex source.
        end: Offset after the last character of the token.
        text: The digits of the token, for example "3.7".
    """

    tex: str
    index: int
    line: int
    start: int
    end: int
    text: str


def tex_files(paper: Path = PAPER) -> list[str]:
    """Return the tex files that hold tokens, as paths relative to paper/.

    Args:
        paper: The paper folder.

    Returns:
        "main.tex" first, then every "sections/<name>.tex" in sorted order.
    """
    return [MAIN, *sorted(f"sections/{p.name}" for p in (paper / "sections").glob("*.tex"))]


def read_tex(tex: str, paper: Path = PAPER) -> str:
    """Return the source of one tex file with universal newlines, as the review tokenizer read it.

    Args:
        tex: Path relative to paper/.
        paper: The paper folder.

    Returns:
        The file text.
    """
    return (paper / tex).read_text(encoding="utf-8")


def _blank(match: re.Match[str]) -> str:
    """Return the matched text with every character except newlines replaced by a space."""
    return _NOT_NEWLINE.sub(" ", match.group(0))


def clean(text: str, tex: str) -> str:
    """Blank the parts of a tex source that hold no printed number.

    Args:
        text: The tex source.
        tex: Path relative to paper/. For main.tex everything outside the abstract is blanked first.

    Returns:
        A string of the same length as text, with the same newlines.
    """
    if tex == MAIN:
        a = text.find("\\begin{abstract}")
        b = text.find("\\end{abstract}")
        a, b = (a, b) if a >= 0 else (len(text), len(text))
        text = _NOT_NEWLINE.sub(" ", text[:a]) + text[a:b] + _NOT_NEWLINE.sub(" ", text[b:])
    for pattern in _CLEAN:
        text = pattern.sub(_blank, text)
    return text


def tokens(tex: str, paper: Path = PAPER) -> list[Token]:
    """Return the numeric tokens of one tex file in source order.

    Args:
        tex: Path relative to paper/.
        paper: The paper folder.

    Returns:
        One Token per number, with index 0, 1, 2, ... in source order.
    """
    text = clean(read_tex(tex, paper), tex)
    found = []
    for index, m in enumerate(_NUMBER.finditer(text)):
        line = text.count("\n", 0, m.start()) + 1
        found.append(Token(tex, index, line, m.start(), m.end(), m.group(0)))
    return found


def all_tokens(paper: Path = PAPER) -> dict[str, list[Token]]:
    """Return the tokens of every tex file of the paper.

    Args:
        paper: The paper folder.

    Returns:
        Map from tex path (relative to paper/) to its tokens.
    """
    return {tex: tokens(tex, paper) for tex in tex_files(paper)}


@dataclass(frozen=True)
class Entry:
    """One golden entry: the classification of one token.

    Attributes:
        part: Stem of the golden file, for example "results_main".
        kind: One of data, config, cited, structural, ref.
        tex: Path of the tex file relative to paper/.
        token: Token index in that tex file.
        printed: The exact tex string of the number.
        key: The key; None for a ref entry.
        line: Line hint of a [[n]] entry; None for a table cell.
        module: The numbers module that computes a data or config entry.
        definition: What the number is: data set, methods, cells, statistic, repeats, rounding.
        source: Old script path:line or provenance line; the cite key of a cited entry.
        ref: For a ref entry, the key whose printed string this token repeats.
        legacy: Old raw value, when known.
        cell: True for an entry expanded from a [[table]].
        extra: Unknown field names (the completeness test reports them).
    """

    part: str
    kind: str
    tex: str
    token: int
    printed: str
    key: str | None = None
    line: int | None = None
    module: str | None = None
    definition: str | None = None
    source: str | None = None
    ref: str | None = None
    legacy: object = None
    cell: bool = False
    extra: tuple[str, ...] = ()


def _n_entry(part: str, d: dict) -> Entry:
    """Return the Entry of one [[n]] table of a golden file."""
    return Entry(
        part=part,
        kind=d.get("kind", ""),
        tex=d.get("tex", ""),
        token=d.get("token", -1),
        printed=d.get("printed", ""),
        key=d.get("key"),
        line=d.get("line"),
        module=d.get("module"),
        definition=d.get("definition"),
        source=d.get("source"),
        ref=d.get("ref"),
        legacy=d.get("legacy"),
        extra=tuple(sorted(set(d) - N_FIELDS)),
    )


def _check_table(t: dict) -> None:
    """Raise ValueError when a [[table]] has a wrong field set or inconsistent shapes."""
    name = t.get("key", "?")
    if set(t) - TABLE_FIELDS or TABLE_REQUIRED - set(t):
        raise ValueError(
            f"table {name}: unknown fields {sorted(set(t) - TABLE_FIELDS)}, missing {sorted(TABLE_REQUIRED - set(t))}"
        )
    rows, cols = t["rows"], t["cols"]
    shapes = [t["printed"]] + ([t["legacy"]] if "legacy" in t else [])
    if len(t["first_tokens"]) != len(rows) or any(
        len(grid) != len(rows) or any(len(r) != len(cols) for r in grid) for grid in shapes
    ):
        raise ValueError(
            f"table {name}: first_tokens, printed and legacy need {len(rows)} rows of {len(cols)} cells"
        )
    if set(t["definition"]) != set(cols):
        raise ValueError(f"table {name}: definition needs exactly one template per column {cols}")


def expand_table(part: str, t: dict) -> list[Entry]:
    """Return one Entry per cell of a [[table]] of a golden file.

    Cell key = "<key>.<row>.<col>". The cells of row r are the tokens first_tokens[r], first_tokens[r] + 1, ...
    in column order. The definition of a cell is the template of its column with "{row}" replaced by the row label.

    Args:
        part: Stem of the golden file.
        t: The parsed [[table]].

    Returns:
        The cell entries in row order.

    Raises:
        ValueError: When the table has a wrong field set or inconsistent shapes.
    """
    _check_table(t)
    legacy = t.get("legacy")
    cells = []
    for r, row in enumerate(t["rows"]):
        for c, col in enumerate(t["cols"]):
            cells.append(
                Entry(
                    part=part,
                    kind=t["kind"],
                    tex=t["tex"],
                    token=t["first_tokens"][r] + c,
                    printed=t["printed"][r][c],
                    key=f"{t['key']}.{row}.{col}",
                    module=t["module"],
                    definition=t["definition"][col].replace("{row}", row),
                    source=t["source"],
                    legacy=None if legacy is None else legacy[r][c],
                    cell=True,
                )
            )
    return cells


def load_part(path: Path) -> list[Entry]:
    """Return every entry of one golden file, with its tables expanded.

    Args:
        path: tests/golden/paper_numbers/<part>.toml.

    Returns:
        The [[n]] entries in file order, then the cells of each [[table]].

    Raises:
        ValueError: When the file has names other than n and table, or a malformed table.
    """
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(data) - {"n", "table"}:
        raise ValueError(f"{path.name}: only [[n]] and [[table]] are allowed, found {sorted(set(data))}")
    part = path.stem
    found = [_n_entry(part, d) for d in data.get("n", [])]
    for t in data.get("table", []):
        found.extend(expand_table(part, t))
    return found
