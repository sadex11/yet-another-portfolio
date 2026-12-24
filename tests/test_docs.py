"""The docs must not describe modules that no longer exist."""

from __future__ import annotations

from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
README = Path(__file__).resolve().parents[1] / "README.md"

STALE_PATHS = (
    "docs/modules/app.md",
    "docs/modules/base_page.md",
    "docs/modules/etf.md",
    "docs/modules/login.md",
    "docs/modules/ticker.md",
    "docs/modules/currency.md",
    "docs/modules/external_integrations.md",
    "docs/modules/database.md",
)

STALE_MENTIONS = (
    "structure/pages",
    "structure/utils",
    "login.py",
    "ticker_cache",
    "altair",
)


def markdown_files() -> list[Path]:
    return [path for path in DOCS.rglob("*.md") if "superpowers" not in path.parts] + [
        README
    ]


def test_stale_module_docs_are_deleted() -> None:
    root = Path(__file__).resolve().parents[1]
    assert [path for path in STALE_PATHS if (root / path).exists()] == []


def test_new_module_docs_exist() -> None:
    assert (DOCS / "modules" / "core.md").exists()
    assert (DOCS / "modules" / "ui.md").exists()


def test_no_document_still_describes_the_legacy_layer() -> None:
    offenders = []
    for path in markdown_files():
        if path.name == "v2-parity-checklist.md":
            continue  # it deliberately names the old modules it replaced
        text = path.read_text(encoding="utf-8")
        offenders += [
            f"{path.name}: {token}" for token in STALE_MENTIONS if token in text
        ]
    assert offenders == []


def test_readme_documents_the_new_commands() -> None:
    text = README.read_text(encoding="utf-8")
    assert "streamlit run yap/app.py" in text
    assert "python -m yap.core.cli sync" in text
    assert "yap/core" in text and "yap/ui" in text
