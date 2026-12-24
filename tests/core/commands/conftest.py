"""Shared fixtures for the command tests."""

from __future__ import annotations

import logging

import pytest


@pytest.fixture(autouse=True)
def _yap_logger_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let ``caplog`` see records the commands log under ``yap.*``.

    ``logging_setup.setup_logging`` sets ``propagate = False`` on the
    ``yap`` logger -- right in production, where the project's own
    handlers own the records, but it also hides them from pytest's root
    handler. Whether some earlier test called it is collection-order luck, so
    the flag is restored here for the duration of each command test.
    """
    monkeypatch.setattr(logging.getLogger("yap"), "propagate", True)
