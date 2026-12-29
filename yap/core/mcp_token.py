"""The token MCP clients send. Only its SHA-256 digest is stored, with the
dates it is valid between.

``cli mcp token`` writes ``mcp.token`` next to the config file (mode 0600).
Without the file the MCP endpoint is off. It is separate from the web login
(:mod:`yap.core.auth`): that check is slow on purpose, which suits a person
typing a password and not a client sending a token with every request. A long
random token needs no slow hash.

No Streamlit here.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from yap.core.config import config_path

FILE_NAME = "mcp.token"
DEFAULT_DAYS = 90
MAX_DAYS = 365
#: A machine without a battery-backed clock can start a little in the past.
CLOCK_TOLERANCE = timedelta(days=1)
_DIGEST = re.compile(r"[0-9a-f]{64}")


class TokenError(RuntimeError):
    """The token file cannot be used, or a validity period is not acceptable."""


class OldTokenError(TokenError):
    """The file was written by a version whose tokens had no dates."""


@dataclass(frozen=True)
class Token:
    """What is stored about the current token."""

    digest: str
    created: datetime
    expires: datetime

    def refusal(self, now: datetime | None = None) -> str | None:
        """Why the token is not valid at ``now``; ``None`` when it is."""
        now = now or datetime.now(UTC)
        if now >= self.expires:
            return "expired"
        if now < self.created - CLOCK_TOLERANCE:
            return "not valid yet, check the clock"
        return None


def token_path() -> Path:
    return config_path().parent / FILE_NAME


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _moment(value: object) -> datetime:
    """An ISO date and time that says its time zone."""
    moment = datetime.fromisoformat(str(value))
    if moment.tzinfo is None:
        raise ValueError("no time zone")
    return moment


def stored() -> Token | None:
    """The stored token; ``None`` only when there is no file."""
    path = token_path()
    try:
        content = path.read_text(encoding="ascii")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise TokenError(f"cannot read {path}: {exc}") from exc
    if _DIGEST.fullmatch(content.strip()):
        # A bare digest: tokens had no dates then.
        raise OldTokenError(f"{path} is from an older version: run `cli mcp token`")
    try:
        data = json.loads(content)
        token = Token(
            str(data["sha256"]), _moment(data["created"]), _moment(data["expires"])
        )
        if not _DIGEST.fullmatch(token.digest) or token.expires <= token.created:
            raise ValueError("inconsistent")
    except (ValueError, KeyError, TypeError) as exc:
        raise TokenError(f"{path} is damaged: run `cli mcp token`") from exc
    return token


def matches(token: str, current: Token) -> bool:
    """Whether ``token`` is the stored one, whatever its dates."""
    return hmac.compare_digest(_digest(token), current.digest)


def verify(token: str, now: datetime | None = None) -> bool:
    """Whether ``token`` is the stored one and valid at ``now``."""
    current = stored()
    return (
        current is not None and matches(token, current) and current.refusal(now) is None
    )


def create(days: int = DEFAULT_DAYS, now: datetime | None = None) -> str:
    """Replace the token and return the new one, which is not kept anywhere."""
    if not 1 <= days <= MAX_DAYS:
        raise TokenError(f"a token can be valid for 1 to {MAX_DAYS} days")
    token = secrets.token_urlsafe(32)
    created = (now or datetime.now(UTC)).replace(microsecond=0)
    record = {
        "sha256": _digest(token),
        "created": created.isoformat(),
        "expires": (created + timedelta(days=days)).isoformat(),
    }
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates the file 0600; the rename never leaves a half written one.
    handle, temporary = tempfile.mkstemp(prefix=".mcp-", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="ascii") as stream:
            stream.write(json.dumps(record) + "\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return token


def remove() -> bool:
    """Delete the token; ``False`` when there was none."""
    try:
        token_path().unlink()
    except FileNotFoundError:
        return False
    return True
