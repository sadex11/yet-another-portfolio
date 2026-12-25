"""The only place in the UI that names a colour.

Streamlit's own theme lives in .streamlit/config.toml at the repo root (the
per-project config is read from $CWD/.streamlit, and the app is started from
the repo root). PALETTE below must stay identical to its
chartCategoricalColors -- tests/ui/test_theme.py asserts it.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go  # type: ignore[import-untyped]
import plotly.io as pio  # type: ignore[import-untyped]

CONFIG_PATH = Path(__file__).resolve().parents[2] / ".streamlit" / "config.toml"

PALETTE: tuple[str, ...] = (
    "#615fff",
    "#38bdf8",
    "#f472b6",
    "#fbbf24",
    "#34d399",
    "#a78bfa",
    "#fb7185",
    "#22d3ee",
)

#: Profit / loss. The only green and the only red in the application.
POS = "#22c55e"
NEG = "#ef4444"

#: Translucent area fills for the value/P-L chart (no colour literals in charts.py).
INVESTED_FILL = "rgba(148, 163, 184, 0.18)"
POS_FILL = "rgba(34, 197, 94, 0.20)"
NEG_FILL = "rgba(239, 68, 68, 0.20)"
TRANSPARENT = "rgba(0,0,0,0)"

TEXT = "#e2e8f0"
MUTED = "#94a3b8"
GRID = "#314158"
SURFACE = "#0f172b"

TEMPLATE_NAME = "yap"
FULL_TEMPLATE = f"plotly_dark+{TEMPLATE_NAME}"


def template() -> go.layout.Template:
    """The Plotly template layered on top of plotly_dark."""
    return go.layout.Template(
        layout={
            "colorway": list(PALETTE),
            "paper_bgcolor": TRANSPARENT,
            "plot_bgcolor": TRANSPARENT,
            "font": {"color": TEXT, "family": "Space Grotesk, sans-serif", "size": 13},
            "hovermode": "x unified",
            "hoverlabel": {"bgcolor": SURFACE, "bordercolor": GRID},
            "margin": {"l": 48, "r": 24, "t": 48, "b": 40},
            "legend": {"orientation": "h", "y": -0.18, "x": 0},
            "xaxis": {
                "gridcolor": GRID,
                "zerolinecolor": GRID,
                "linecolor": GRID,
                # Plotly's default buttons are light, unreadable on this theme;
                # on the right they also stay clear of the chart title.
                "rangeselector": {
                    "bgcolor": SURFACE,
                    "activecolor": GRID,
                    "font": {"color": TEXT},
                    "x": 1,
                    "xanchor": "right",
                },
            },
            "yaxis": {"gridcolor": GRID, "zerolinecolor": GRID, "linecolor": GRID},
        }
    )


def install() -> None:
    """Register the template and make it the Plotly default. Safe to call on every rerun."""
    pio.templates[TEMPLATE_NAME] = template()
    pio.templates.default = FULL_TEMPLATE
