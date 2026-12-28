"""The token MCP clients send. Only its SHA-256 digest is stored.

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
import os
import re
import secrets
import tempfile
from pathlib import Path

from yap.core.config import config_path

FILE_NAME = "mcp.token"
_DIGEST = re.compile(r"[0-9a-f]{64}")


class TokenError(RuntimeError):
    """The token file exists but cannot be used."""


def token_path() -> Path:
    return config_path().parent / FILE_NAME


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def stored_digest() -> str | None:
    """The stored digest; ``None`` only when there is no file."""
    path = token_path()
    try:
        line = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise TokenError(f"cannot read {path}: {exc}") from exc
    if not _DIGEST.fullmatch(line):
        raise TokenError(f"{path} is damaged: run `cli mcp token`")
    return line


def verify(token: str) -> bool:
    """Whether ``token`` is the current one. ``False`` when none is stored."""
    stored = stored_digest()
    return stored is not None and hmac.compare_digest(_digest(token), stored)


def create() -> str:
    """Replace the token and return the new one, which is not kept anywhere."""
    token = secrets.token_urlsafe(32)
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates the file 0600; the rename never leaves a half written one.
    handle, temporary = tempfile.mkstemp(prefix=".mcp-", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="ascii") as stream:
            stream.write(_digest(token) + "\n")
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
