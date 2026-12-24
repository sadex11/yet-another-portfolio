"""Ticker aliases come from the user's config; the core only applies them."""

from yap.core.symbols import translate


def test_translate_maps_a_known_alias_and_passes_anything_else_through() -> None:
    aliases = {"ABCD.FR": "ABCD"}

    assert translate("ABCD.FR", aliases) == "ABCD"
    assert translate("WRLD.DE", aliases) == "WRLD.DE"
    assert translate("ABCD.FR") == "ABCD.FR"
