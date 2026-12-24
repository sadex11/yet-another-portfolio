"""One config file for the CLI and the UI.

``~/.config/yap/config.toml`` (override with ``YAP_CONFIG``). Everything in it
is optional. The core reads ``[db]``, ``[sync]``, ``[aliases]`` and
``[connectors]``; every other table belongs to the connector that names it and
is handed over untouched by :meth:`Config.section`.
"""

from __future__ import annotations

import logging
import os
import stat
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from yap.core.models import DISPLAY_CURRENCIES

#: Re-exported from :mod:`yap.core.redact`, the single shared home for
#: "what must never be printed" -- kept importable from here too since every
#: config-holding dataclass in this module does ``__repr__ = redacted_repr``,
#: and brokers elsewhere in the repo import these names from here as well.
from yap.core.redact import (  # noqa: F401
    REDACTED,
    credential_forms,
    redacted_repr,
    scrub_secrets,
)

logger = logging.getLogger(__name__)

CONFIG_ENV_VAR = "YAP_CONFIG"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "yap" / "config.toml"
DEFAULT_LOG_DIR = Path.home() / ".config" / "yap" / "logs"

#: The orchestrator's per-job window when the file does not set one.
DEFAULT_JOB_TIMEOUT_SECONDS = 600.0


class ConfigError(RuntimeError):
    """The config file exists but cannot be read or understood."""


@dataclass(frozen=True, slots=True)
class SyncConfig:
    """Knobs for the scheduled sync."""

    display_currencies: tuple[str, ...] = DISPLAY_CURRENCIES
    price_history_floor: str | None = None
    #: A float: the orchestrator's per-job window, and a fraction of a second
    #: is a legal (if unusual outside tests) value for it. Ten minutes rather
    #: than five because a broker job is slow by design: the IBKR Flex client
    #: waits out a rate limit for up to three minutes before the statement even
    #: arrives, and the browser-driven brokers are slower still, so a shorter
    #: default would kill a healthy job mid-poll and report it as a timeout.
    job_timeout_seconds: float = DEFAULT_JOB_TIMEOUT_SECONDS
    log_dir: Path = DEFAULT_LOG_DIR


@dataclass(frozen=True, slots=True, repr=False)
class LoginConfig:
    """A plain user/password login, for connectors that sign in to a portal."""

    __repr__ = redacted_repr

    user: str | None = None
    password: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Config:
    """Everything the CLI and the UI need that is not in the database."""

    #: Every credential in the tree hangs off this object, so its ``repr`` is
    #: suppressed too: one ``%r`` anywhere would otherwise print all of them.
    __repr__ = redacted_repr

    path: Path | None
    db_path: Path | None = None
    sync: SyncConfig = field(default_factory=SyncConfig)
    #: Table name -> its contents, for connectors. Holds their credentials.
    sections: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    #: Source ticker -> the identifier the asset is stored under.
    aliases: Mapping[str, str] = field(default_factory=dict)

    def section(self, name: str) -> Mapping[str, Any]:
        """A connector's own table; ``{}`` when the file has none."""
        return _section(self.sections, name)

    def symbol_map(self, name: str) -> dict[str, str]:
        """``[aliases]`` with the connector's own ``symbol_map`` on top."""
        return {**self.aliases, **string_map(self.section(name), "symbol_map")}


def config_path() -> Path:
    """Return the config file location: ``YAP_CONFIG`` or the default."""
    from_env = os.environ.get(CONFIG_ENV_VAR)
    return Path(from_env).expanduser() if from_env else DEFAULT_CONFIG_PATH


def load_config(path: str | Path | None = None) -> Config:
    """Load the config; a missing file means defaults."""
    target = Path(path).expanduser() if path is not None else config_path()
    if target.is_file():
        _warn_on_loose_permissions(target)
        return _from_toml(target, _read_toml(target))
    logger.info("No config file at %s; using defaults", target)
    return Config(path=None)


def _read_toml(target: Path) -> dict[str, Any]:
    try:
        with target.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot read config {target}: {exc}") from exc


def _warn_on_loose_permissions(target: Path) -> None:
    mode = stat.S_IMODE(target.stat().st_mode)
    if mode & 0o077:
        logger.warning(
            "Config %s is mode %o and holds credentials; chmod 0600 it", target, mode
        )


def _from_toml(source: Path, data: Mapping[str, Any]) -> Config:
    sync_section = _section(data, "sync")
    return Config(
        path=source,
        db_path=_optional_path(_section(data, "db"), "path"),
        sync=SyncConfig(
            display_currencies=string_tuple(
                sync_section, "display_currencies", DISPLAY_CURRENCIES
            ),
            price_history_floor=_optional_date(sync_section, "price_history_floor"),
            job_timeout_seconds=_positive_number(
                sync_section, "job_timeout_seconds", DEFAULT_JOB_TIMEOUT_SECONDS
            ),
            log_dir=_optional_path(sync_section, "log_dir") or DEFAULT_LOG_DIR,
        ),
        sections={k: v for k, v in data.items() if isinstance(v, Mapping)},
        aliases=string_map(data, "aliases"),
    )


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"[{name}] must be a table, got {type(value).__name__}")
    return value


def login_config(section: Mapping[str, Any]) -> LoginConfig:
    return LoginConfig(
        user=optional_string(section, "user"),
        password=optional_string(section, "password"),
    )


def optional_string(section: Mapping[str, Any], key: str) -> str | None:
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ConfigError(f"{key} must be a string, got {type(value).__name__}")
    return str(value)


def _optional_path(section: Mapping[str, Any], key: str) -> Path | None:
    value = optional_string(section, key)
    return Path(value).expanduser() if value else None


def _optional_date(section: Mapping[str, Any], key: str) -> str | None:
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise ConfigError(f"{key} must be an ISO date: {exc}") from exc
    raise ConfigError(f"{key} must be a date, got {type(value).__name__}")


def _positive_number(section: Mapping[str, Any], key: str, default: float) -> float:
    """A number greater than zero, and never a bool: ``True`` is an ``int`` here.

    Zero and negatives are rejected rather than clamped: they are the one class
    of timeout that breaks silently and completely -- ``asyncio.timeout(0)``
    expires every job before it has done anything, so a stray ``0`` in the file
    would turn a nightly sync into four timed-out rows and no data.
    """
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key} must be a number, got {type(value).__name__}")
    if value <= 0:
        raise ConfigError(f"{key} must be greater than 0, got {value}")
    return float(value)


def string_tuple(
    section: Mapping[str, Any], key: str, default: tuple[str, ...]
) -> tuple[str, ...]:
    value = section.get(key)
    if value is None:
        return default
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{key} must be a list of strings")
    return tuple(value)


def string_map(section: Mapping[str, Any], key: str) -> dict[str, str]:
    value = section.get(key, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"{key} must be a table of strings")
    mapped: dict[str, str] = {}
    for name, target in value.items():
        if not isinstance(target, str):
            raise ConfigError(
                f"{key} must be a table of strings, but {name} is "
                f"{type(target).__name__}"
            )
        mapped[str(name)] = target
    return mapped
