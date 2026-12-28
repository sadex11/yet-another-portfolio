"""Upload -> preview -> confirm -> report, plus manual entry for every class."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import date

import pandas as pd
import streamlit as st

from yap.core import connectors
from yap.core.metrics.fx_matrix import MissingFx
from yap.ui import format as fmt, state
from yap.ui.api import ImportPreview, ImportReport, ReadApi
from yap.ui.classes import CONFIGS, PageContext
from yap.ui.intervals import current_interval

AUTO = "Auto"


def format_names() -> dict[str, str]:
    """Label shown in the format list -> connector name, in sidebar order."""
    return {
        item.statement_import.label: name
        for name, item in connectors.importers().items()
        if item.statement_import
    }


def hint_for(choice: str) -> str | None:
    return None if choice == AUTO else format_names()[choice]


@st.cache_data(show_spinner=False)
def _preview_cached(
    _api: ReadApi, digest: str, filename: str, hint: str | None
) -> ImportPreview:
    return _api.preview_import(_DIGESTS[digest], filename, hint)


#: sha1 -> payload, so the cached function keys on the digest, not the bytes.
_DIGESTS: dict[str, bytes] = {}


def preview(api: ReadApi, data: bytes, filename: str, choice: str) -> ImportPreview:
    digest = hashlib.sha1(data, usedforsecurity=False).hexdigest()
    _DIGESTS[digest] = data
    return _preview_cached(api, digest, filename, hint_for(choice))


def run_import(api: ReadApi, data: bytes, filename: str, choice: str) -> ImportReport:
    report = api.import_file(data, filename, hint_for(choice))
    state.invalidate()
    return report


def render_report(report: ImportReport) -> None:
    from yap.ui.components import cards

    # core leaves detected_format None for an unrecognised upload.
    st.markdown(f":blue-badge[Detected: {report.detected_format or 'unknown'}]")
    cards.metric_row(
        [
            cards.Card("Parsed", f"{report.parsed}"),
            cards.Card("Inserted", f"{report.inserted}"),
            cards.Card("Skipped", f"{report.skipped}"),
        ]
    )
    with st.expander(f"Errors ({len(report.errors)})", expanded=bool(report.errors)):
        if report.errors:
            for message in report.errors:
                st.write(fmt.plain(message))
        else:
            st.write("No errors.")


def import_widget(
    api: ReadApi, *, platforms: Sequence[str] = (), key_prefix: str = "import"
) -> None:
    """Uploader -> preview -> confirm. Preselected to a class's platform when given."""
    from yap.ui.components import cards

    options = [AUTO, *format_names()]
    index = options.index(platforms[0]) if platforms and platforms[0] in options else 0

    upload = st.file_uploader(
        "Statement", type=["xlsx", "csv", "xls"], key=f"{key_prefix}_upload"
    )
    choice = str(
        st.selectbox("Format", options, index=index, key=f"{key_prefix}_format")
    )
    if upload is None:
        return

    payload = upload.getvalue()
    try:
        result = preview(api, payload, upload.name, choice)
    except ValueError as error:
        # core raises when an explicit platform_hint contradicts the file.
        st.error(fmt.plain(error))
        return
    if result.detected_format is None:
        st.error("Unrecognised file format. Pick the format explicitly and retry.")
        for message in result.errors:
            st.write(fmt.plain(message))
        return

    st.markdown(f":blue-badge[Detected: {result.detected_format}]")
    cards.metric_row(
        [
            cards.Card("Parsed", f"{result.parsed}"),
            cards.Card("New", f"{result.new}"),
            cards.Card("Duplicates", f"{result.duplicates}"),
        ]
    )
    st.dataframe(result.rows, hide_index=True, key=f"{key_prefix}_preview")
    with st.expander(f"Errors ({len(result.errors)})", expanded=bool(result.errors)):
        for message in result.errors or ["No errors."]:
            st.write(fmt.plain(message))

    if st.button("Import", type="primary", key=f"{key_prefix}_confirm"):
        report = run_import(api, payload, upload.name, choice)
        render_report(report)
        st.toast(f"Imported {report.inserted} rows")
        _link_to_dashboard()


def _link_to_dashboard() -> None:
    """After an import, offer a jump back to the dashboard (when pages exist)."""
    pages = st.session_state.get(state.PAGES_KEY)
    page = pages.get("dashboard") if isinstance(pages, dict) else None
    if page is not None:
        st.page_link(
            page, label="See the updated totals", icon=":material/arrow_forward:"
        )


def render_import_page(api: ReadApi, *, today: date | None = None) -> None:
    from yap.ui import theme

    theme.install()
    as_of = today or state.today()
    ccy = state.display_ccy()

    st.title("Import")
    import_widget(api, key_prefix="import")

    with st.expander("Supported formats"):
        for item in connectors.importers().values():
            if settings := item.statement_import:
                st.write(f"**{settings.label}** — {settings.hint}")

    st.subheader("Manual entry")
    interval = current_interval()
    for tab, cfg in zip(st.tabs([cfg.label for cfg in CONFIGS]), CONFIGS, strict=True):
        with tab:
            try:
                positions = state.positions(
                    api,
                    as_of=as_of,
                    ccy=ccy,
                    asset_class=cfg.asset_class,
                    kind=cfg.kind,
                )
            except MissingFx:
                # Entering records must work before the first rate sync; the
                # forms only lose their list of existing holdings.
                positions = pd.DataFrame()
            ctx = PageContext(
                cfg=cfg,
                api=api,
                ccy=ccy,
                today=as_of,
                interval=interval,
                positions=positions,
            )
            if cfg.add_record_form is not None:
                cfg.add_record_form(ctx)
