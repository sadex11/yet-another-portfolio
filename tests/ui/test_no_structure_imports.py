"""The UI layer may import yap.core and Streamlit -- nothing else heavy.

Every module under yap/ui is imported in a pristine interpreter and the
resulting sys.modules is checked: the legacy structure package, the scraping
and HTTP stack must never be pulled in.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "yap" / "ui"

FORBIDDEN_PREFIXES = (
    "yap.structure",
    "yfinance",
    "requests",
    "aiohttp",
    "bs4",
    "playwright",
    "altair",
)


def ui_module_names() -> list[str]:
    """Every importable module under yap/ui, dotted."""
    names = []
    for path in sorted(UI_ROOT.rglob("*.py")):
        relative = path.relative_to(REPO_ROOT).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return names


def test_ui_modules_exist() -> None:
    assert "yap.ui" in ui_module_names()


def test_ui_imports_no_legacy_or_network_modules(tmp_path: Path) -> None:
    modules = ui_module_names()
    snippet = "import sys; " + "; ".join(f"import {name}" for name in modules)
    snippet += "; print('\\n'.join(sorted(sys.modules)))"

    completed = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=REPO_ROOT,
        env={**os.environ, "YAP_DB": str(tmp_path / "x.db")},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    leaked = [
        name for name in completed.stdout.split() if name.startswith(FORBIDDEN_PREFIXES)
    ]
    assert leaked == []
