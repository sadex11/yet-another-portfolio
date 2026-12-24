"""The P2P modules must stay importable without the Streamlit UI layer."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

P2P_IMPORTS = (
    "import yap.core.parsers.p2p, " "yap.core.metrics.p2p, " "yap.core.repositories"
)
FORBIDDEN_PREFIXES = ("streamlit", "yap.structure.pages")


def run_python(snippet: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Import the P2P modules in a pristine interpreter and run ``snippet``."""
    return subprocess.run(
        [sys.executable, "-c", f"import sys; {P2P_IMPORTS}; {snippet}"],
        cwd=REPO_ROOT,
        env={**os.environ, "YAP_DB": str(tmp_path / "x.db")},
        capture_output=True,
        text=True,
        check=False,
    )


def test_p2p_modules_do_not_import_streamlit(tmp_path: Path) -> None:
    completed = run_python(
        "assert 'streamlit' not in sys.modules, 'streamlit leaked'", tmp_path
    )

    assert completed.returncode == 0, completed.stderr


def test_p2p_modules_do_not_import_the_ui_layer(tmp_path: Path) -> None:
    completed = run_python("print('\\n'.join(sorted(sys.modules)))", tmp_path)

    assert completed.returncode == 0, completed.stderr
    leaked = [
        name
        for name in completed.stdout.split()
        if name.startswith(FORBIDDEN_PREFIXES)
        or name in {"ticker", "currency"}
        or name.endswith((".ticker", ".currency"))
    ]
    assert leaked == []


CORE_FORBIDDEN = ("streamlit", "yap.structure", "yap.pages")

WALK_CORE = f"""
import importlib
import pkgutil
import sys

import yap.core

names = [
    name
    for _, name, _ in pkgutil.walk_packages(
        yap.core.__path__, prefix="yap.core."
    )
]
for name in sorted(names):
    importlib.import_module(name)

leaked = sorted(
    module
    for module in sys.modules
    if module.startswith({CORE_FORBIDDEN!r})
)
print("IMPORTED:" + ",".join(sorted(names)))
print("LEAKED:" + ",".join(leaked))
"""


def test_core_package_imports_without_the_ui_layer(tmp_path: Path) -> None:
    """Importing every ``yap.core`` module must not pull in Streamlit."""
    completed = subprocess.run(
        [sys.executable, "-c", WALK_CORE],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "YAP_DB": str(tmp_path / "core.db"),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr

    imported_line = next(
        line for line in completed.stdout.splitlines() if line.startswith("IMPORTED:")
    )
    leaked_line = next(
        line for line in completed.stdout.splitlines() if line.startswith("LEAKED:")
    )
    imported = [name for name in imported_line[len("IMPORTED:") :].split(",") if name]
    leaked = [name for name in leaked_line[len("LEAKED:") :].split(",") if name]

    assert "yap.core.models" in imported, imported
    # A nested module pins the walk as recursive: with ``iter_modules`` in place
    # of ``walk_packages`` nothing under ``yap.core.db`` would be imported.
    assert "yap.core.db.schema" in imported, imported
    assert leaked == [], f"forbidden imports reached from yap.core: {leaked}"


#: The sync layer, named module by module. The walk above already covers these
#: collectively; this list is the regression test for the ones that matter most
#: -- a cron run that paid a second of Streamlit import on every invocation --
#: and it names them, so a failure says which module pulled the UI in.
SYNC_MODULES = (
    "yap.core.sources.http",
    "yap.core.sources.base",
    "yap.core.sources.fx.frankfurter",
    "yap.core.sources.fx.cnb",
    "yap.core.sources.prices.justetf",
    "yap.core.sources.prices.yfinance_source",
    "yap.core.sources.prices.registry",
    "yap.core.sources.brokers.playwright_util",
    "yap.core.sync.context",
    "yap.core.sync.cursors",
    "yap.core.sync.orchestrator",
    "yap.core.sync.jobs",
    "yap.core.sync.jobs_fx",
    "yap.core.sync.jobs_prices",
    "yap.core.sync.jobs_brokers",
    "yap.core.sync.trigger",
    "yap.core.logging_setup",
    "yap.core.commands",
)


def run_snippet(snippet: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Run ``snippet`` in a pristine interpreter pointed at a throwaway database."""
    return subprocess.run(
        [sys.executable, "-c", f"import sys; {snippet}"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "YAP_DB": str(tmp_path / "x.db"),
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_sync_modules_do_not_import_streamlit(tmp_path: Path) -> None:
    imports = (
        "import " + ", ".join(SYNC_MODULES) + "; "
        "from yap.core import connectors; "
        "[connectors.module(c, 'sync') for c in connectors.syncs().values()]"
    )
    completed = run_snippet(
        f"{imports}; assert 'streamlit' not in sys.modules", tmp_path
    )

    assert completed.returncode == 0, completed.stderr


def test_sync_modules_do_not_import_yfinance_at_module_level(tmp_path: Path) -> None:
    """``fetch_history_sync`` imports yfinance inside the function on purpose.

    At module level it costs about a second of startup on every CLI invocation
    and pulls pandas in before anything needs it -- and the price registry is
    imported by every ``sync`` run, priced assets or not.
    """
    completed = run_snippet(
        "import yap.core.sources.prices.registry; "
        "assert 'yfinance' not in sys.modules",
        tmp_path,
    )

    assert completed.returncode == 0, completed.stderr


def test_the_guard_actually_walks_every_core_module() -> None:
    """A guard that silently imported nothing — or skipped a subpackage — would pass
    forever."""
    import pkgutil

    import yap.core

    on_disk = {
        name
        for _, name, _ in pkgutil.walk_packages(yap.core.__path__, prefix="yap.core.")
    }
    root = Path(yap.core.__path__[0])

    def dotted(path: Path) -> str:
        """``<root>/db/schema.py`` -> ``yap.core.db.schema``."""
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(("yap", "core", *parts))

    # The root ``__init__.py`` maps to the package itself, which the walk never yields.
    files = {dotted(path) for path in root.rglob("*.py")} - {"yap.core"}

    assert files <= on_disk, files - on_disk
    assert {"yap.core.models", "yap.core.db.schema"} <= files, files
