"""File helpers shared by the board and the analysis: gz-aware readers, atomic writers, number formats, sha256.

Standard library only (Python 3.10). A path that ends in ".gz" is read and written as gzip, always with
``gzip.GzipFile(filename="", mtime=0, compresslevel=9)`` so the bytes do not depend on the time or the name.
Every writer emits UTF-8 with LF line ends, CSV rows included (never CRLF). The canonical JSON of the hashes is
coexit.core.config.canonical_json (core cannot import this module).
"""

from __future__ import annotations

import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from coexit.core.request_types import ContractError

PathLike = str | os.PathLike[str]
_CHUNK = 1 << 20


def _is_gz(path: Path) -> bool:
    return path.suffix == ".gz"


def _open_text(path: Path, newline: str | None) -> IO[str]:
    if _is_gz(path):
        return gzip.open(path, "rt", encoding="utf-8", newline=newline)
    return open(path, encoding="utf-8", newline=newline)


def read_jsonl(path: PathLike) -> Iterator[dict[str, Any]]:
    """Yield one dict per non-blank line of a JSONL file (gzip when the name ends in .gz).

    Raises:
        ContractError: A line is not JSON or not an object; the message names the file and line.
    """
    p = Path(path)
    with _open_text(p, None) as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as err:
                raise ContractError(f"{p}:{n}: invalid JSON: {err}") from err
            if not isinstance(row, dict):
                raise ContractError(f"{p}:{n}: expected a JSON object")
            yield row


def read_csv(path: PathLike) -> list[dict[str, str]]:
    """Return the rows of a CSV file as dicts of strings (gzip when the name ends in .gz)."""
    with _open_text(Path(path), "") as fh:
        return list(csv.DictReader(fh))


def fmt_repr(value: object) -> str:
    """Format a cell as the legacy simulator did: None -> "", float -> repr (coexit_pilot.py:262-267)."""
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(float(value))
    return str(value)


def fmt_12g(value: object) -> str:
    """Format a cell as the legacy profiling did: None -> "", float -> ".12g" (closed_loop.py:51-56)."""
    if value is None:
        return ""
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value)


@contextlib.contextmanager
def _atomic(path: PathLike) -> Iterator[IO[bytes]]:
    """Open <path>.tmp for binary writing (gzip for .gz) and replace <path> with it only on success."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    try:
        with open(tmp, "wb") as raw:
            if _is_gz(p):
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
                    yield gz
            else:
                yield raw
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_csv_atomic(
    path: PathLike, header: Sequence[str], rows: Iterable[Mapping[str, object]], fmt: Callable[[object], str]
) -> None:
    """Write a CSV atomically: the header, then row[c] for every column c, each cell through ``fmt``."""
    with _atomic(path) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([fmt(row[c]) for c in header] for row in rows)


def write_json_atomic(path: PathLike, obj: object) -> None:
    """Write a JSON document atomically: indent 2, no NaN, LF line ends, one final newline."""
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    with _atomic(path) as raw:
        raw.write(text.encode("utf-8"))


def _sha256_of(fh: IO[bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: fh.read(_CHUNK), b""):
        digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: PathLike) -> str:
    """Return the sha256 of the bytes of a file as stored."""
    with open(path, "rb") as fh:
        return _sha256_of(fh)


def sha256_content(path: PathLike) -> str:
    """Return the sha256 of the content: the uncompressed bytes of a .gz file, else the file bytes."""
    p = Path(path)
    if not _is_gz(p):
        return sha256_file(p)
    with gzip.open(p, "rb") as fh:
        return _sha256_of(fh)
