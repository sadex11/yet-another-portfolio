"""One row per asset-class page. Adding an asset class = adding a row here."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import pandas as pd

from yap.core import connectors
from yap.core.asset_kinds import (
    FUND_KIND_MUTUAL,
    FUND_KIND_QUALIFIED,
    FUND_KIND_SNAPSHOT,
)
from yap.ui import forms
from yap.ui.api import ReadApi
from yap.ui.intervals import Interval


@dataclass(frozen=True)
class AssetClassConfig:
    key: str
    slug: str
    label: str
    icon: str
    asset_class: str
    kind: str | tuple[str, ...] | None
    has_market_price: bool
    identifier_label: str
    value_label: str
    income_label: str | None
    headline_pl: str
    empty_hint: str
    extra_panels: tuple[Panel, ...] = ()
    holding_panels: tuple[HoldingPanel, ...] = ()
    add_record_form: FormFn | None = None
    #: What a *newly created* asset's ``extra["kind"]`` is set to, on this
    #: page's own add-record form. A page whose ``kind`` claims several
    #: values (the Funds page claims several) no
    #: longer has one obvious kind a hand-added asset should inherit. ``default_kind`` makes that choice
    #: explicit instead of leaving it to whichever kind happens to sort
    #: first. ``__post_init__`` enforces that every page claiming kinds
    #: declares one (and that it is itself among the kinds claimed), so a
    #: new page config that cannot answer the question fails immediately --
    #: at import, and again in ``tests/ui/test_classes.py`` -- instead of
    #: silently creating untagged, invisible assets at runtime.
    default_kind: str | None = None

    @property
    def import_platforms(self) -> tuple[str, ...]:
        """Formats preselected here: connectors whose manifest names this page."""
        return tuple(
            item.statement_import.label
            for item in connectors.importers().values()
            if item.statement_import and self.key in item.statement_import.asset_classes
        )

    def __post_init__(self) -> None:
        kinds = (
            ()
            if self.kind is None
            else (self.kind,) if isinstance(self.kind, str) else self.kind
        )
        if kinds:
            if self.default_kind is None:
                raise ValueError(
                    f"{self.key!r} claims kinds {kinds} but declares no "
                    "default_kind -- a new asset created through this "
                    "page's form would have no kind to inherit"
                )
            if self.default_kind not in kinds:
                raise ValueError(
                    f"{self.key!r}.default_kind {self.default_kind!r} is not "
                    f"one of the kinds it claims: {kinds}"
                )
        elif self.default_kind is not None:
            raise ValueError(
                f"{self.key!r} claims no kinds but declares "
                f"default_kind={self.default_kind!r}"
            )


@dataclass(frozen=True)
class PageContext:
    """Everything a page section needs; built once per render by the shell."""

    cfg: AssetClassConfig
    api: ReadApi
    ccy: str
    today: date
    interval: Interval
    positions: pd.DataFrame


Panel = Callable[[PageContext], None]
HoldingPanel = Callable[[PageContext, int], None]
FormFn = Callable[[PageContext], None]

# Import panels after dataclasses to avoid circular imports
from yap.ui.panels import bonds as bonds_panels  # noqa: E402
from yap.ui.panels import p2p as p2p_panels  # noqa: E402
from yap.ui.panels import stocks as stocks_panels  # noqa: E402

CONFIGS: tuple[AssetClassConfig, ...] = (
    AssetClassConfig(
        key="etf",
        slug="etf",
        label="ETFs",
        icon=":material/candlestick_chart:",
        asset_class="etf",
        kind=None,
        has_market_price=True,
        identifier_label="Ticker",
        value_label="Market value",
        income_label=None,
        headline_pl="pl",
        empty_hint="No ETFs yet. Add a trade or import a statement.",
        add_record_form=forms.trade_form,
    ),
    AssetClassConfig(
        key="stock",
        slug="stocks",
        label="Stocks",
        icon=":material/show_chart:",
        asset_class="stock",
        kind=None,
        has_market_price=True,
        identifier_label="Ticker",
        value_label="Market value",
        income_label="Dividends",
        headline_pl="pl_plus_income",
        empty_hint="No stocks yet. Add a trade or import a statement.",
        add_record_form=forms.stock_form,
        extra_panels=(stocks_panels.dividends_panel,),
        holding_panels=(stocks_panels.dividends_for_holding,),
    ),
    AssetClassConfig(
        key="crypto",
        slug="crypto",
        label="Crypto",
        icon=":material/currency_bitcoin:",
        asset_class="crypto",
        kind=None,
        has_market_price=True,
        identifier_label="Symbol",
        value_label="Market value",
        income_label=None,
        headline_pl="pl",
        empty_hint="No crypto yet. Add a trade, or set up an exchange sync.",
        add_record_form=forms.trade_form,
    ),
    AssetClassConfig(
        key="bond",
        slug="bonds",
        label="Bonds",
        icon=":material/account_balance:",
        asset_class="bond",
        kind=None,
        has_market_price=False,
        identifier_label="Bond",
        value_label="Invested value",
        income_label="Interest",
        headline_pl="income",
        empty_hint="No bonds yet. Add one below.",
        add_record_form=forms.bond_form,
        extra_panels=(bonds_panels.interest_panel, bonds_panels.schedule_panel),
        holding_panels=(bonds_panels.interest_history_panel,),
    ),
    AssetClassConfig(
        key="fund",
        slug="funds",
        label="Funds",
        icon=":material/savings:",
        asset_class="fund",
        # Every fund without a unit price of its own, the connectors' kinds
        # included; only "mutual" (priced by ISIN, below) has its own page.
        kind=(FUND_KIND_QUALIFIED, FUND_KIND_SNAPSHOT, *connectors.fund_kinds()),
        default_kind=FUND_KIND_QUALIFIED,
        has_market_price=False,
        identifier_label="Fund",
        value_label="Fund value",
        income_label=None,
        headline_pl="pl",
        empty_hint="No funds yet. Add a contribution and a value snapshot below.",
        add_record_form=forms.snapshot_form,
    ),
    AssetClassConfig(
        key="mutual_fund",
        slug="mutual_funds",
        label="Mutual Funds",
        icon=":material/pie_chart:",
        asset_class="fund",
        kind=("mutual",),
        default_kind=FUND_KIND_MUTUAL,
        has_market_price=True,
        identifier_label="ISIN",
        value_label="Market value",
        income_label=None,
        headline_pl="pl",
        empty_hint="No mutual funds yet. Add a purchase or import a statement.",
        add_record_form=forms.trade_form,
    ),
    AssetClassConfig(
        key="p2p",
        slug="p2p",
        label="P2P",
        icon=":material/handshake:",
        asset_class="p2p",
        kind=None,
        has_market_price=False,
        identifier_label="Platform",
        value_label="Outstanding principal",
        income_label="Earnings",
        headline_pl="income",
        empty_hint="No P2P transactions yet. Import a statement.",
        add_record_form=forms.p2p_form,
        extra_panels=(p2p_panels.overview_panel,),
    ),
)


def config_by_slug(slug: str) -> AssetClassConfig:
    for cfg in CONFIGS:
        if cfg.slug == slug:
            return cfg
    raise KeyError(slug)
