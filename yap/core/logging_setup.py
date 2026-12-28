"""Stdlib logging for the CLI: a rotating file plus a stream, optionally JSON.

The sync job runs unattended from launchd, so the file handler is the record
of what happened; ``--json-logs`` makes those lines machine-readable.

Nothing here ever logs a credential. Adapters log the *presence* of a token,
never its value -- enforced by review, not by code.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

from yap.core.db.connection import make_private

LOGGER_NAME = "yap"
LOG_FILENAME = "sync.log"
MAX_BYTES = 2_000_000
BACKUP_COUNT = 5
TEXT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s %(message)s"
#: Marks a handler this module installed, and records what it was configured for.
_HANDLER_TAG = "_yap_handler_key"
#: Attributes every :class:`logging.LogRecord` carries; anything else is an ``extra``.
_RESERVED_FIELDS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the exception text folded in."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RESERVED_FIELDS and not key.startswith("_")
        }
        if extra:
            payload["extra"] = extra
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # ``default=str`` keeps a stray object in ``extra`` from killing the log line.
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(
    *,
    log_dir: Path,
    json_logs: bool = False,
    verbose: bool = False,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure and return the ``yap`` logger. Safe to call twice.

    Only the ``yap`` logger is touched -- never the root logger, so a
    host application (or pytest) keeps whatever it configured. Repeated calls
    with the same ``log_dir`` and ``json_logs`` reuse the handlers already
    installed; a call that changes either one replaces them. Handlers this
    module did not install are left alone.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    key = (str(log_dir), bool(json_logs))
    installed = [h for h in logger.handlers if hasattr(h, _HANDLER_TAG)]
    if installed and all(getattr(h, _HANDLER_TAG) == key for h in installed):
        return logger
    for handler in installed:
        logger.removeHandler(handler)
        handler.close()

    formatter: logging.Formatter = (
        JsonFormatter() if json_logs else logging.Formatter(TEXT_FORMAT)
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    make_private(log_dir / LOG_FILENAME)
    file_handler = RotatingFileHandler(
        log_dir / LOG_FILENAME,
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    stream_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    for handler in (file_handler, stream_handler):
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_TAG, key)
        logger.addHandler(handler)

    return logger
