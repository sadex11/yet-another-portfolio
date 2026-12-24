from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import pytest
import streamlit as st

from yap.ui import theme
from tests.ui.fakes import AS_OF, FakeReadApi


@pytest.fixture(autouse=True)
def install_theme() -> Iterator[None]:
    """Install the Plotly theme before each test."""
    theme.install()
    yield


@pytest.fixture(autouse=True)
def clear_streamlit_cache() -> Iterator[None]:
    """state.py memoises reads; a leftover entry would leak between tests."""
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def today() -> date:
    return AS_OF


@pytest.fixture
def fake_api() -> FakeReadApi:
    return FakeReadApi()


@pytest.fixture
def empty_api() -> FakeReadApi:
    return FakeReadApi(empty=True)


@pytest.fixture
def stale_api() -> FakeReadApi:
    return FakeReadApi(stale=True)


@pytest.fixture(autouse=True)
def restore_trigger() -> Iterator[None]:
    from yap.ui import sync_status

    original = sync_status._trigger  # noqa: SLF001
    yield
    sync_status._trigger = original  # noqa: SLF001
