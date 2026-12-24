"""Ticker aliases: one holding, one asset, whatever each source calls it.

The same ETF is often named differently by different sources (``ABC.FR`` in one
statement, ``ABC`` at the price provider). The aliases are the user's own data
and live in the config file, under ``[aliases]``; this module applies them.
"""

from __future__ import annotations

from collections.abc import Mapping


def translate(symbol: str, aliases: Mapping[str, str] | None = None) -> str:
    """Return the identifier ``symbol`` is stored under; itself when unnamed."""
    return (aliases or {}).get(symbol, symbol)
