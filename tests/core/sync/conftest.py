"""Shared context construction for the sync-layer tests."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from yap.core.config import Config, load_config
from yap.core.sources.http import HostLimits
from yap.core.sync.context import SyncContext


@pytest.fixture
def config(sample_config: Path) -> Config:
    """The parsed sample config; ``sample_config`` already set the env var."""
    return load_config()


@pytest.fixture
def make_ctx(core_db: Path, config: Config) -> Callable[..., SyncContext]:
    """Build a ``SyncContext`` over the temporary database.

    ``config`` is frozen, so ``sync_overrides`` and ``config_overrides`` are
    applied with :func:`dataclasses.replace`; any other keyword goes straight
    to ``SyncContext`` (``since``, ``dry_run``, ``asset_filter``, ...).
    """

    def build(
        *,
        sync_overrides: Mapping[str, Any] | None = None,
        config_overrides: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> SyncContext:
        cfg = config
        if sync_overrides:
            cfg = replace(cfg, sync=replace(cfg.sync, **sync_overrides))
        if config_overrides:
            cfg = replace(cfg, **config_overrides)
        return SyncContext(
            config=cfg,
            db_path=core_db,
            session=None,
            limits=HostLimits(),
            today="2026-09-10",
            log=logging.getLogger("yap.test"),
            **kwargs,
        )

    return build
