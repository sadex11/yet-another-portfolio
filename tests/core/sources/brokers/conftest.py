"""The parsed sample config, for the importers that read credentials."""

from __future__ import annotations

from pathlib import Path

import pytest

from yap.core.config import Config, load_config


@pytest.fixture
def config(sample_config: Path) -> Config:
    """The parsed sample config; ``sample_config`` already set the env var."""
    return load_config()
