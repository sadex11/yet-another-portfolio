"""The app's own login: one secret, of which only a salted hash is stored.

``cli auth set`` writes ``auth`` next to the config file (mode 0600). The
secret is a password you choose or a token it generates; the file holds its
scrypt hash, never the secret. Without the file there is no login. A file that
exists but cannot be understood lets nobody in.

No Streamlit here: anything that serves the data can call :func:`verify`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from yap.core.config import config_path

FILE_NAME = "auth"
MIN_LENGTH = 12
#: Longer input is refused unhashed, so a huge paste cannot burn CPU.
MAX_LENGTH = 1024
#: Added after every wrong secret, while the lock is held.
FAILURE_DELAY_SECONDS = 1.0

# scrypt, about 32 MiB and well under a second on a Raspberry Pi 4.
_N, _R, _P = 2**15, 8, 1
_MAXMEM = 64 * 1024 * 1024
_SCHEME = "scrypt"

#: One check at a time, which bounds both memory and the guessing rate.
_lock = threading.Lock()


class AuthError(RuntimeError):
    """The login file cannot be used, or a new secret is not acceptable."""


def auth_path() -> Path:
    return config_path().parent / FILE_NAME


def _derive(secret: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        secret.encode(), salt=salt, n=n, r=r, p=p, maxmem=_MAXMEM, dklen=32
    )


def hash_secret(secret: str) -> str:
    salt = secrets.token_bytes(16)
    parts = (salt, _derive(secret, salt, _N, _R, _P))
    encoded = (base64.b64encode(part).decode() for part in parts)
    return "$".join((_SCHEME, str(_N), str(_R), str(_P), *encoded))


def stored_hash() -> str | None:
    """The line in the login file; ``None`` only when there is no file."""
    path = auth_path()
    try:
        return path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise AuthError(f"cannot read {path}: {exc}") from exc


def _parse(line: str) -> tuple[int, int, int, bytes, bytes]:
    try:
        scheme, n, r, p, salt, digest = line.split("$")
        if scheme != _SCHEME:
            raise ValueError(f"unknown scheme {scheme!r}")
        return (
            int(n),
            int(r),
            int(p),
            base64.b64decode(salt, validate=True),
            base64.b64decode(digest, validate=True),
        )
    except ValueError as exc:
        raise AuthError(f"{auth_path()} is damaged: run `cli auth set`") from exc


def check_usable() -> str | None:
    """:func:`stored_hash`, but a damaged file raises instead of being returned."""
    line = stored_hash()
    if line is not None:
        _parse(line)
    return line


def verify(secret: str, *, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Whether ``secret`` is the stored one. ``False`` when none is stored."""
    line = stored_hash()
    if line is None:
        return False
    n, r, p, salt, digest = _parse(line)
    if not 0 < len(secret) <= MAX_LENGTH:
        return False
    with _lock:
        try:
            found = _derive(secret, salt, n, r, p)
        except ValueError as exc:  # parameters scrypt rejects
            raise AuthError(f"{auth_path()} is damaged: run `cli auth set`") from exc
        matches = hmac.compare_digest(found, digest)
        if not matches:
            sleep(FAILURE_DELAY_SECONDS)
    return matches


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def store(secret: str) -> Path:
    """Replace the login with ``secret``, keeping only its hash."""
    if len(secret) < MIN_LENGTH:
        raise AuthError(f"use at least {MIN_LENGTH} characters")
    if len(secret) > MAX_LENGTH:
        raise AuthError(f"use at most {MAX_LENGTH} characters")
    path = auth_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates the file 0600; the rename never leaves a half written one.
    handle, temporary = tempfile.mkstemp(prefix=".auth-", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="ascii") as stream:
            stream.write(hash_secret(secret) + "\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def remove() -> bool:
    """Delete the login; ``False`` when there was none."""
    try:
        auth_path().unlink()
    except FileNotFoundError:
        return False
    return True
