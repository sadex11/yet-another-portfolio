"""``cli setup``: create the config file and add your own providers.

With no action it walks through the steps. It never prints a stored secret.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

from yap.core import connectors, setup
from yap.core.cli import EXIT_CONFIG, EXIT_OK
from yap.core.config import ConfigError, config_path
from yap.core.models import AssetClass, TxType

NAME = "setup"
HELP = "create the config file, add your own connectors and logins"

ACTIONS = ("init", "list", "add", "secret", "add-repo", "update-repo")
DEFAULT_DB = "~/.local/share/yap/yap.db"
KINDS = ("file", "browser", "script", "api")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("action", nargs="?", choices=ACTIONS)
    parser.add_argument("target", nargs="?", help="connector name, repo URL or name")
    parser.add_argument("--kind", choices=KINDS, help="add: how the data arrives")
    parser.add_argument("--label", help="add: the name shown in the app")
    parser.add_argument("--sample", help="add --kind file: an example statement")
    parser.add_argument("--ref", help="add-repo, update-repo: commit, tag or branch")
    parser.add_argument("--db", dest="database", help="init: the database file")
    parser.add_argument("--currencies", help="init: e.g. EUR,USD")


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    return input(f"{prompt}{suffix}: ").strip() or default


def confirm(prompt: str) -> bool:
    return ask(f"{prompt} (y/N)").lower() in ("y", "yes")


def _init(args: argparse.Namespace) -> None:
    if config_path().exists():
        print(f"Config exists: {config_path()}")
        return
    database = args.database or ask("Database file", DEFAULT_DB)
    currencies = args.currencies or ask("Display currencies", "EUR,USD")
    codes = [item.strip().upper() for item in currencies.split(",") if item.strip()]
    print(f"Wrote {setup.init_config(database, codes)}")


def _list() -> None:
    for item in connectors.load().values():
        parts = [
            label
            for label, present in (
                ("file import", item.statement_import),
                ("browser download", item.download),
                ("API sync", item.sync),
                ("prices", item.prices),
            )
            if present
        ]
        print(f"{item.name:<20} {', '.join(parts):<40} {item.path}")


def _mapping_files(sample: Path) -> dict[str, str]:
    header, rows, delimiter = setup.read_table(sample)
    print("Columns in the file:", ", ".join(name for name in header if name))
    guessed = setup.guess_columns(header)
    columns: dict[str, str] = {}
    print("Which column holds each field? Enter accepts the guess, '-' means none.")
    for field in setup.SYNONYMS:
        answer = ask(f"  {field}", guessed.get(field, "-"))
        if answer != "-":
            if answer not in header:
                raise setup.SetupError(f"the file has no column {answer!r}")
            columns[field] = answer
    classes = ", ".join(item.value for item in AssetClass)
    asset_class = ask(f"Asset class ({classes})", "p2p")
    currency = ask("Currency when a row names none", "EUR")
    kinds = ", ".join(item.value for item in TxType)
    types: dict[str, str] = {}
    default_type = None
    if "type" in columns:
        at = header.index(columns["type"])
        words = sorted({row[at].strip() for row in rows if len(row) > at} - {""})
        print(f"What is each type? One of {kinds}.")
        for word in words[:40]:
            types[word] = ask(f"  {word}", "UNKNOWN").upper()
    else:
        default_type = ask(f"Every row is a ({kinds})", "INTEREST").upper()
    amounts: list[str] = []
    if "amount" in columns:
        at = header.index(columns["amount"])
        amounts = [row[at] for row in rows if len(row) > at]
    text = setup.mapping_toml(
        columns,
        asset_class,
        currency,
        types,
        delimiter=delimiter,
        decimal=setup.guess_decimal(amounts),
        default_type=default_type,
    )
    from yap.core import mapping

    mapping.parse_spec(__import__("tomllib").loads(text))
    manifest = f'\n[import]\nasset_classes = ["{asset_class}"]\n'
    return {connectors.MANIFEST: manifest, "mapping.toml": text}


def _add(args: argparse.Namespace) -> None:
    name = args.target or ask("Short name (a-z, digits, _)")
    label = args.label or ask("Name shown in the app", name.replace("_", " ").title())
    kind = args.kind or ask(f"How does the data arrive ({', '.join(KINDS)})", "file")
    if kind not in KINDS:
        raise setup.SetupError(f"unknown kind {kind!r}")
    if kind == "file":
        sample = args.sample or ask("Path of an example statement")
        files = _mapping_files(Path(sample).expanduser())
    elif kind == "api":
        files = setup.sync_files(name, label)
    else:
        driver = "script" if kind == "script" else "ai"
        files = setup.browser_files(label, driver)
    folder = setup.new_connector(name, label, files)
    print(f"Created {folder}")
    if kind != "file":
        print("Fill in the skeleton there; docs/connectors.md describes it.")
    if kind in ("browser", "script"):
        print("Add a mapping.toml or importer.py so the download can be imported.")


def _secret(args: argparse.Namespace) -> None:
    name = args.target or ask("Connector")
    connector = connectors.get(name)
    if not connector.required:
        raise setup.SetupError(f"{name} needs no login in the config file")
    values = {}
    for key in connector.required:
        value = getpass.getpass(f"[{connector.section}] {key} (empty keeps it): ")
        if value:
            values[key] = value
    if values:
        print(f"Saved to {setup.set_values(connector.section, values)}")


def _add_repo(args: argparse.Namespace) -> None:
    url = args.target or ask("Git URL of the connector repository")
    print("Its connectors run as code, with your logins. Add only what you trust.")
    target, commit = setup.add_repo(url, args.ref)
    print(f"Cloned to {target}, pinned at {commit[:12]}")


def _update_repo(args: argparse.Namespace) -> None:
    name = args.target or ask("Repository folder name")
    clone, commit, diff = setup.repo_changes(name, args.ref)
    if not diff:
        print("Nothing changed.")
        return
    print(diff)
    if confirm(f"Update to {commit[:12]}?"):
        setup.apply_update(clone, commit)
        print("Updated.")


def _wizard(args: argparse.Namespace) -> None:
    _init(args)
    while confirm("Add a provider of your own?"):
        args.target = args.label = args.kind = args.sample = None
        _add(args)
    for item in connectors.load().values():
        if item.required and confirm(f"Set the login for {item.label}?"):
            args.target = item.name
            _secret(args)
    print(
        "Done. Check with `cli config check`, start with `python -m streamlit run yap/app.py`."
    )


def run(args: argparse.Namespace) -> int:
    handlers = {
        "init": _init,
        "add": _add,
        "secret": _secret,
        "add-repo": _add_repo,
        "update-repo": _update_repo,
    }
    try:
        if args.action == "list":
            _list()
        else:
            handlers.get(args.action or "", _wizard)(args)
    except (setup.SetupError, ConfigError, ValueError, OSError) as exc:
        print(f"Setup: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.", file=sys.stderr)
        return EXIT_CONFIG
    return EXIT_OK
