from __future__ import annotations

import tomllib

import plotly.io as pio  # type: ignore[import-untyped]

from yap.ui import theme


def test_palette_matches_the_streamlit_config() -> None:
    with theme.CONFIG_PATH.open("rb") as handle:
        config = tomllib.load(handle)
    assert config["theme"]["chartCategoricalColors"] == list(theme.PALETTE)


def test_config_declares_the_v2_theme_keys() -> None:
    with theme.CONFIG_PATH.open("rb") as handle:
        config = tomllib.load(handle)
    section = config["theme"]
    assert section["base"] == "dark"
    for key in (
        "linkColor",
        "baseRadius",
        "buttonRadius",
        "dataframeBorderColor",
        "chartCategoricalColors",
    ):
        assert key in section, key
    assert "sidebar" in section


def test_install_registers_the_template_once() -> None:
    theme.install()
    theme.install()
    assert theme.TEMPLATE_NAME in pio.templates
    assert pio.templates.default == theme.FULL_TEMPLATE
    registered = pio.templates[theme.TEMPLATE_NAME]
    assert tuple(registered.layout.colorway) == theme.PALETTE
    assert registered.layout.paper_bgcolor == "rgba(0,0,0,0)"


def test_range_buttons_are_readable_on_the_dark_theme() -> None:
    selector = theme.template().layout.xaxis.rangeselector
    assert selector.bgcolor == theme.SURFACE
    assert selector.font.color == theme.TEXT


def test_positive_and_negative_are_distinct() -> None:
    assert theme.POS != theme.NEG
    assert theme.POS not in theme.PALETTE
    assert theme.NEG not in theme.PALETTE
