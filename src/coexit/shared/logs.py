"""Run logging: one JSON event per line in a log file, plus one short text line per event on the console.

Standard library only (Python 3.10). Modules log events, never one line per request::

    log = logging.getLogger(__name__)
    log.info("condition_end", extra={"fields": {"condition_id": cid, "rows": n}})

One line of the log file = ``{"t": <UTC ISO>, "lvl", "logger", "event", **fields}``. A field named like one of the
four base keys is written as ``field_<name>``. The handlers run in a QueueListener thread, so a log call only
puts the record on a queue. Only loggers below ``coexit`` are captured.

| Caller | File | Mode |
|---|---|---|
| board run (S11) | runs/<run>/log.jsonl | "a": a resumed run keeps the events of the earlier attempt |
| analysis build (S7) | outputs/derived/build.log.jsonl | "w": overwritten per build (PLAN_v1 sec. 5.3) |
"""

from __future__ import annotations

import copy
import datetime
import json
import logging
import logging.handlers
import queue
import sys
from pathlib import Path
from typing import Any

from coexit.core.request_types import ContractError

ROOT_LOGGER = "coexit"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_BASE_KEYS = ("t", "lvl", "logger", "event")


def _utc_iso(created: float) -> str:
    stamp = datetime.datetime.fromtimestamp(created, tz=datetime.timezone.utc)
    return stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _fields(record: logging.LogRecord) -> dict[str, Any]:
    fields = getattr(record, "fields", None)
    return dict(fields) if isinstance(fields, dict) else {}


class JsonFormatter(logging.Formatter):
    """Format a record as one JSON object: the base keys, then the ``fields`` of the record."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the JSON line of one record (no trailing newline)."""
        out: dict[str, Any] = {
            "t": _utc_iso(record.created),
            "lvl": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in _fields(record).items():
            out[f"field_{key}" if key in _BASE_KEYS else key] = value
        if record.exc_text:
            out["exc"] = record.exc_text
        return json.dumps(out, default=str)


class TextFormatter(logging.Formatter):
    """Format a record as ``HH:MM:SS LEVEL logger event k=v ...`` for the console (the nohup log)."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the text line of one record."""
        clock = _utc_iso(record.created)[11:19]
        parts = [clock, record.levelname, record.name, record.getMessage()]
        parts += [f"{k}={v}" for k, v in _fields(record).items()]
        text = " ".join(str(p) for p in parts)
        return f"{text}\n{record.exc_text}" if record.exc_text else text


class _EventQueueHandler(logging.handlers.QueueHandler):
    """QueueHandler that keeps the event text clean: the traceback goes to exc_text, not into the message."""

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        rec = copy.copy(record)
        rec.msg, rec.args = record.getMessage(), None
        if record.exc_info:
            rec.exc_text = logging.Formatter().formatException(record.exc_info)
        rec.exc_info, rec.stack_info = None, None
        return rec


def start_run_logging(log_path: Path, level: str, mode: str = "a") -> logging.handlers.QueueListener:
    """Send the events of every ``coexit.*`` logger to ``log_path`` (JSON lines) and to stderr (text).

    Args:
        log_path: The JSON lines file; its folder is created.
        level: One of DEBUG, INFO, WARNING, ERROR (Experiment.log_level or AnalysisConfig.log_level).
        mode: "a" appends (board run, resume keeps earlier events), "w" overwrites (analysis build).

    Returns:
        The started listener; give it to `stop_run_logging`.

    Raises:
        ContractError: Unknown level or mode.
    """
    if level not in LEVELS or mode not in ("a", "w"):
        raise ContractError(
            f"logging: level must be one of {LEVELS} and mode 'a' or 'w', got {level!r}, {mode!r}"
        )
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_file = logging.FileHandler(path, mode=mode, encoding="utf-8")
    to_file.setFormatter(JsonFormatter())
    to_console = logging.StreamHandler(sys.stderr)
    to_console.setFormatter(TextFormatter())
    events: queue.Queue[logging.LogRecord] = queue.Queue()
    listener = logging.handlers.QueueListener(events, to_file, to_console)
    logger = logging.getLogger(ROOT_LOGGER)
    logger.setLevel(level)
    logger.addHandler(_EventQueueHandler(events))
    listener.start()
    return listener


def stop_run_logging(listener: logging.handlers.QueueListener) -> None:
    """Write every queued event, then detach and close the handlers of `start_run_logging`."""
    listener.stop()
    logger = logging.getLogger(ROOT_LOGGER)
    for handler in list(logger.handlers):
        if isinstance(handler, _EventQueueHandler) and handler.queue is listener.queue:
            logger.removeHandler(handler)
    for handler in listener.handlers:
        handler.close()
