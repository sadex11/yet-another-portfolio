"""Who called the MCP endpoint, for what, and what came of it.

``mcp.log`` in the log folder (``[sync] log_dir``), readable only by its owner,
and standard error. Tokens are never written, and results are not either: the
log must not become a second copy of the portfolio.
"""

from __future__ import annotations

import logging
import re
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
#: Refusals written per hour; the rest are counted. Even a flood that never
#: stops then writes well under 1 MB a day, so the real history stays.
REFUSALS_PER_HOUR = 60
#: Longest the arguments of one call are written.
MAX_ARGUMENTS = 500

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


def _scalar(value: Any) -> Any:
    if isinstance(value, str):
        return text(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and len(repr(value)) <= 30:
        return value
    return type(value).__name__


def _short(value: Any) -> Any:
    """``value`` in a few characters; nothing inside a container is opened."""
    if isinstance(value, list):
        return [_scalar(item) for item in value[:10]]
    return _scalar(value)


def _address(client: str) -> str:
    """An address as it is; anything else quoted, so it cannot pose as fields.

    Behind a proxy the address comes from ``X-Forwarded-For``.
    """
    if re.fullmatch(r"[0-9a-fA-F:.]{1,45}", client):
        return client
    return repr(text(client[:64]))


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
        "call client=%s tool=%r args=%s outcome=%s ms=%d",
        _address(client),
        text(tool),
        repr(shown)[:MAX_ARGUMENTS],
        outcome,
        round(seconds * 1000),
    )


class Refusals:
    """Refused requests, at most :data:`REFUSALS_PER_HOUR` lines an hour."""

    def __init__(self) -> None:
        self._since = 0.0
        self._written = 0
        self._dropped = 0

    def flush(self) -> None:
        """Write how many were not listed."""
        if self._dropped:
            logger.warning("refused %d more requests, not listed", self._dropped)
        self._dropped = 0

    def __call__(self, client: str, status: int, reason: str) -> None:
        now = time.monotonic()
        if now - self._since >= 3600:
            self.flush()
            self._since, self._written = now, 0
        if self._written >= REFUSALS_PER_HOUR:
            self._dropped += 1
            return
        self._written += 1
        logger.warning(
            "refused client=%s status=%d reason=%s", _address(client), status, reason
        )
