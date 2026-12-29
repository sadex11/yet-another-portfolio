"""Who called the MCP endpoint, for what, and what came of it.

``mcp.log`` in the log folder (``[sync] log_dir``), readable only by its owner,
and standard error. Tokens are never written, and results are not either: the
log must not become a second copy of the portfolio.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Mapping
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from yap.core.analytics.common import text
from yap.core.db.connection import make_private

FILE_NAME = "mcp.log"
MAX_BYTES = 2_000_000
BACKUP_COUNT = 5
#: Refusals written per minute; the rest are counted, so a flood of bad
#: requests cannot push the real history out of the log.
REFUSALS_PER_MINUTE = 20

logger = logging.getLogger("yap.mcp.calls")


class _OwnerOnly(RotatingFileHandler):
    def _open(self) -> Any:
        make_private(Path(self.baseFilename))
        return super()._open()


def start(log_dir: Path) -> list[logging.Handler]:
    """Write to ``log_dir`` and standard error until :func:`stop`."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            _OwnerOnly(
                log_dir / FILE_NAME,
                maxBytes=MAX_BYTES,
                backupCount=BACKUP_COUNT,
                encoding="utf-8",
            )
        )
    except OSError as exc:
        print(f"MCP: cannot write the call log: {exc}", file=sys.stderr)
    for handler in handlers:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s mcp %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return handlers


def stop(handlers: list[logging.Handler]) -> None:
    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()


def _short(value: Any) -> Any:
    if isinstance(value, str):
        return text(value)
    if isinstance(value, list):
        return [_short(item) for item in value[:10]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return type(value).__name__


def call(
    client: str,
    tool: str,
    arguments: Mapping[str, Any],
    outcome: str,
    seconds: float,
) -> None:
    """One tool call. Names and values come from the caller, so they are cut."""
    shown = {
        str(text(str(key))): _short(value)
        for key, value in list(arguments.items())[:10]
        if value is not None
    }
    logger.info(
        "call client=%s tool=%r args=%r outcome=%s ms=%d",
        client,
        text(tool),
        shown,
        outcome,
        round(seconds * 1000),
    )


class Refusals:
    """Refused requests, at most :data:`REFUSALS_PER_MINUTE` lines a minute."""

    def __init__(self) -> None:
        self._since = 0.0
        self._written = 0
        self._dropped = 0

    def __call__(self, client: str, status: int, reason: str) -> None:
        now = time.monotonic()
        if now - self._since >= 60:
            if self._dropped:
                logger.warning("refused %d more requests, not listed", self._dropped)
            self._since, self._written, self._dropped = now, 0, 0
        if self._written >= REFUSALS_PER_MINUTE:
            self._dropped += 1
            return
        self._written += 1
        logger.warning("refused client=%s status=%d reason=%s", client, status, reason)
