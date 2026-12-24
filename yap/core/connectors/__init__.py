"""Connectors: every provider is a folder, and the core names none of them.

A connector is a folder holding ``connector.toml``; the folder name is the
connector's name. Folders are read, in this order, from ``connectors/`` in the
repository, from ``[connectors] paths`` in the config file and from the
``YAP_CONNECTORS`` environment variable (``os.pathsep`` separated).

See ``docs/connectors.md`` for the manifest and for what each Python file of a
connector provides. **A connector is ordinary Python run with the app's own
rights -- it can read your credentials. Only add folders you trust.**
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

#: ``yap/core/connectors/__init__.py`` -> repository root.
BUILTIN_DIR = Path(__file__).resolve().parents[3] / "connectors"
PATH_ENV = "YAP_CONNECTORS"
CONFIG_ENV = "YAP_CONFIG"
DEFAULT_CONFIG = Path.home() / ".config" / "yap" / "config.toml"
MANIFEST = "connector.toml"
#: Connector folders are importable as ``yap_ext.<name>.<file>``.
PACKAGE = "yap_ext"

#: Names become package names, file names and command line arguments.
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_OUTPUTS = ("file", "values")
_LOGINS = ("persisted", "each_time")
_DRIVERS = ("ai", "script")


class ConnectorError(RuntimeError):
    """A connector folder cannot be read or understood."""


@dataclass(frozen=True, slots=True)
class Download:
    """How one connector's browser download behaves."""

    site: str
    output: str = "file"
    files: int = 1
    budget_usd: str = "1.00"
    login: str = "persisted"
    #: ``ai`` follows ``browser.md``; ``script`` runs ``browser.py``.
    driver: str = "ai"


@dataclass(frozen=True, slots=True)
class Import:
    """How one connector's statement files are imported."""

    label: str
    platform: str
    source: str | None = None
    priority: int = 100
    hint: str = ""
    #: Pages that preselect this format in their uploader.
    asset_classes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Connector:
    name: str
    label: str
    path: Path
    order: int = 100
    download: Download | None = None
    statement_import: Import | None = None
    #: ``sync.py`` exists: the connector is a sync job.
    sync: bool = False
    #: ``prices.py`` exists; the asset classes whose ISINs it prices by default.
    prices: bool = False
    isin_classes: tuple[str, ...] = ()
    #: The config file section holding its settings, and the keys in it.
    section: str = ""
    required: tuple[str, ...] = ()
    #: Extra ``assets.extra["kind"]`` values it writes for funds.
    fund_kinds: tuple[str, ...] = field(default=())


def _config_paths() -> list[Path]:
    """``[connectors] paths`` of the config file; relative ones are next to it.

    Read here rather than through :mod:`yap.core.config`, which imports from
    this package. A file that does not parse is reported by that module.
    """
    raw = os.environ.get(CONFIG_ENV)
    target = Path(raw).expanduser() if raw else DEFAULT_CONFIG
    try:
        section = tomllib.loads(target.read_text(encoding="utf-8")).get("connectors")
    except (OSError, ValueError):
        return []
    if not isinstance(section, dict):
        return []
    paths = section.get("paths", [])
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        raise ConnectorError(f"{target}: [connectors] paths must be a list of strings")
    return [target.parent / Path(item).expanduser() for item in paths]


#: What makes a connector able to read a file.
IMPORT_FILES = ("importer.py", "mapping.toml")


def search_path() -> list[Path]:
    """Every directory connectors are read from, the built-in one first."""
    extra = os.environ.get(PATH_ENV, "")
    configured = _config_paths() + [
        Path(item).expanduser() for item in extra.split(os.pathsep) if item
    ]
    return list(dict.fromkeys([BUILTIN_DIR, *configured]))


def load() -> dict[str, Connector]:
    """All connectors by name, in sidebar order. Read afresh on every call."""
    found: dict[str, Connector] = {}
    for root in search_path():
        if not root.is_dir():
            # The built-in folder may be absent; a configured one that is
            # missing would silently hide the user's providers.
            if root != BUILTIN_DIR:
                raise ConnectorError(f"no such connector directory: {root}")
            continue
        for manifest in sorted(root.glob(f"*/{MANIFEST}")):
            connector = read(manifest.parent)
            if connector.name in found:
                raise ConnectorError(
                    f"connector {connector.name!r} is defined twice: "
                    f"{found[connector.name].path} and {connector.path}"
                )
            found[connector.name] = connector
    return {
        item.name: item
        for item in sorted(found.values(), key=lambda c: (c.order, c.name))
    }


def get(name: str) -> Connector:
    connector = load().get(name)
    if connector is None:
        raise ConnectorError(f"no connector named {name!r}")
    return connector


def downloads() -> dict[str, Connector]:
    """The connectors that have a browser download, in sidebar order."""
    return {name: item for name, item in load().items() if item.download}


def importers() -> dict[str, Connector]:
    """The connectors that import statement files, in sidebar order.

    One that declares ``[import]`` but has neither file yet (a fresh browser
    skeleton) is left out, so it cannot break the other formats.
    """
    return {
        name: item
        for name, item in load().items()
        if item.statement_import
        and any((item.path / file).is_file() for file in IMPORT_FILES)
    }


def syncs() -> dict[str, Connector]:
    """The connectors that are sync jobs, in run order."""
    return {name: item for name, item in load().items() if item.sync}


def download_settings(name: str) -> Download:
    settings = get(name).download
    if settings is None:
        raise ConnectorError(f"connector {name!r} has no browser download")
    return settings


def import_settings(name: str) -> Import:
    settings = get(name).statement_import
    if settings is None:
        raise ConnectorError(f"connector {name!r} imports no files")
    return settings


def fund_kinds() -> tuple[str, ...]:
    """Every fund kind the connectors declare, without repeats."""
    return tuple(dict.fromkeys(k for c in load().values() for k in c.fund_kinds))


def package(connector: Connector) -> str:
    """Make the folder importable and return its package name.

    A folder that moved (another checkout, a test's temporary directory) drops
    what was loaded from the old place first.
    """
    path = str(connector.path.resolve())
    name = f"{PACKAGE}.{connector.name}"
    loaded = sys.modules.get(name)
    if loaded is not None and list(loaded.__path__) == [path]:
        return name
    for stale in [m for m in sys.modules if m == name or m.startswith(f"{name}.")]:
        del sys.modules[stale]
    if PACKAGE not in sys.modules:
        root = ModuleType(PACKAGE)
        root.__path__ = []
        sys.modules[PACKAGE] = root
    module_ = ModuleType(name)
    module_.__path__ = [path]
    sys.modules[name] = module_
    setattr(sys.modules[PACKAGE], connector.name, module_)
    importlib.invalidate_caches()
    return name


def module(connector: Connector, stem: str) -> ModuleType:
    """The Python file ``stem``.py of a connector, loaded once per process."""
    path = connector.path / f"{stem}.py"
    if not path.is_file():
        raise ConnectorError(f"connector {connector.name!r} has no {path}")
    try:
        return importlib.import_module(f"{package(connector)}.{stem}")
    except Exception as exc:
        raise ConnectorError(f"cannot load {path}: {exc}") from exc


def read(folder: Path) -> Connector:
    """One connector folder's manifest, checked."""
    name = folder.name
    manifest = folder / MANIFEST
    if not _NAME.fullmatch(name):
        raise ConnectorError(f"{folder}: bad connector name {name!r}")
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConnectorError(f"cannot read {manifest}: {exc}") from exc
    label = data.get("label")
    if not isinstance(label, str) or not label:
        raise ConnectorError(f"{manifest}: 'label' is required")
    download = data.get("download")
    importing = data.get("import")
    config = _table(manifest, data, "config")
    portfolio = _table(manifest, data, "portfolio")
    prices = _table(manifest, data, "prices")
    return Connector(
        name=name,
        label=label,
        path=folder,
        order=_typed(manifest, data, "order", int, 100),
        download=None if download is None else _download(folder, label, download),
        statement_import=(
            None if importing is None else _import(manifest, label, importing)
        ),
        sync=(folder / "sync.py").is_file(),
        prices=(folder / "prices.py").is_file(),
        isin_classes=_strings(manifest, prices, "isin_classes"),
        section=_typed(manifest, config, "section", str, name),
        required=_strings(manifest, config, "required"),
        fund_kinds=_strings(manifest, portfolio, "fund_kinds"),
    )


def _table(manifest: Path, data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, Mapping):
        raise ConnectorError(f"{manifest}: [{key}] must be a table")
    return value


def _strings(manifest: Path, data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConnectorError(f"{manifest}: {key!r} must be a list of strings")
    return tuple(value)


def _download(folder: Path, label: str, section: Mapping[str, Any]) -> Download:
    manifest = folder / MANIFEST
    result = Download(
        site=_typed(manifest, section, "site", str, label),
        output=_typed(manifest, section, "output", str, "file"),
        files=_typed(manifest, section, "files", int, 1),
        budget_usd=_typed(manifest, section, "budget_usd", str, "1.00"),
        login=_typed(manifest, section, "login", str, "persisted"),
        driver=_typed(
            manifest,
            section,
            "driver",
            str,
            "script" if (folder / "browser.py").is_file() else "ai",
        ),
    )
    for key, value, allowed in (
        ("output", result.output, _OUTPUTS),
        ("login", result.login, _LOGINS),
        ("driver", result.driver, _DRIVERS),
    ):
        if value not in allowed:
            raise ConnectorError(f"{manifest}: {key} must be one of {allowed}")
    if result.files < 1:
        raise ConnectorError(f"{manifest}: files must be at least 1")
    return result


def _import(manifest: Path, label: str, section: Mapping[str, Any]) -> Import:
    shown = _typed(manifest, section, "label", str, label)
    return Import(
        label=shown,
        platform=_typed(manifest, section, "platform", str, shown),
        source=_typed(manifest, section, "source", str, "") or None,
        priority=_typed(manifest, section, "priority", int, 100),
        hint=_typed(manifest, section, "hint", str, ""),
        asset_classes=_strings(manifest, section, "asset_classes"),
    )


def _typed[T](
    manifest: Path, data: Mapping[str, Any], key: str, kind: type[T], default: T
) -> T:
    value = data.get(key, default)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ConnectorError(f"{manifest}: {key!r} must be {kind.__name__}")
    return value
