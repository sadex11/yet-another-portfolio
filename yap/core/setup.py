"""What ``cli setup`` does: the config file, your own connectors, connector repos.

Everything it creates lives next to the config file, outside this repository, so
what you use (your providers, your logins) never ends up in a clone of it.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd

from yap.core import connectors
from yap.core.config import config_path

#: Folders under the config file's directory.
OWN_DIR = "connectors"
REPOS_DIR = "repos"
_NAME = re.compile(r"[a-z][a-z0-9_]*")


class SetupError(ValueError):
    """A setup step cannot be done; the message says why."""


def config_dir() -> Path:
    return config_path().parent


# ------------------------------------------------------------------ config file


def _toml(value: object) -> str:
    """A value as TOML. JSON strings, numbers and lists of them are valid TOML."""
    return json.dumps(value, ensure_ascii=False)


def _write(path: Path, text: str) -> None:
    """Replace the file, never leaving a readable or half written one."""
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SetupError(f"refusing to write a broken config: {exc}") from exc
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(text)
    temporary.replace(path)


def init_config(db: str, currencies: Sequence[str]) -> Path:
    """Create the config file; an existing one is left as it is."""
    path = config_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    database = Path(db).expanduser()
    database.parent.mkdir(parents=True, exist_ok=True)
    _write(
        path,
        "# Yet Another Portfolio. See docs/config.example.toml.\n\n"
        f"[db]\npath = {_toml(str(database))}\n\n"
        f"[sync]\ndisplay_currencies = {_toml(list(currencies))}\n",
    )
    return path


def set_values(section: str, values: Mapping[str, object]) -> Path:
    """Set keys of one ``[section]``, keeping everything else and the comments.

    Only single-line values are understood, which is all this writes.
    """
    path = config_path()
    if not path.exists():
        raise SetupError(f"no config file at {path}: run `setup init` first")
    lines = path.read_text(encoding="utf-8").splitlines()
    header = f"[{section}]"
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == header)
    except StopIteration:
        lines += ["", header]
        start = len(lines) - 1
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
        len(lines),
    )
    for key, value in values.items():
        line = f"{key} = {_toml(value)}"
        found = next(
            (
                i
                for i in range(start + 1, end)
                if re.match(rf"\s*{re.escape(key)}\s*=", lines[i])
            ),
            None,
        )
        if found is None:
            lines.insert(start + 1, line)
            end += 1
        else:
            lines[found] = line
    _write(path, "\n".join(lines) + "\n")
    return path


def add_search_path(directory: Path) -> None:
    """Make ``directory`` one of ``[connectors] paths``."""
    path = config_path()
    if not path.exists():
        raise SetupError(f"no config file at {path}: run `setup init` first")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    paths = list(data.get("connectors", {}).get("paths", []))
    entry = (
        str(directory.relative_to(path.parent))
        if directory.is_relative_to(path.parent)
        else str(directory)
    )
    if entry not in paths:
        set_values("connectors", {"paths": [*paths, entry]})


# ------------------------------------------------------------------ guessing

#: Lower-case header words per mapping field, most specific first.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "date": ("date", "datum", "time", "created"),
    "amount": ("amount", "turnover", "total", "částka", "objem", "value", "sum"),
    "type": ("type", "typ", "operation", "action"),
    "currency": ("currency", "měna", "ccy"),
    "id": ("transaction id", "reference", "id"),
    "symbol": ("symbol", "ticker", "instrument"),
    "isin": ("isin",),
    "name": ("name", "product", "název", "description"),
    "quantity": ("quantity", "shares", "units", "qty", "volume", "počet"),
    "price": ("price", "cena"),
}


def read_table(path: Path) -> tuple[list[str], list[list[str]], str]:
    """``(header, rows, delimiter)`` of a sample statement, csv or workbook.

    The header is the first of the leading rows with the most filled cells, so a
    title and account block above the table are passed over.
    """
    data = path.read_bytes()
    delimiter = ","
    if data[:2] == b"PK" or data[:4] == b"\xd0\xcf\x11\xe0":
        frame = pd.read_excel(BytesIO(data), header=None, dtype=object)
        rows = [
            ["" if pd.isna(cell) else str(cell) for cell in row]
            for row in frame.itertuples(index=False)
        ]
    else:
        text = data.decode("utf-8-sig", errors="replace")
        delimiter = max(",;\t", key=text.count)
        rows = list(csv.reader(StringIO(text), delimiter=delimiter))
    if not rows:
        raise SetupError(f"{path.name} is empty")

    def filled(index: int) -> int:
        return sum(1 for cell in rows[index] if cell.strip())

    start = max(range(min(len(rows), 40)), key=lambda i: (filled(i), -i))
    header = [cell.strip() for cell in rows[start]]
    return header, rows[start + 1 :], delimiter


def guess_columns(header: Sequence[str]) -> dict[str, str]:
    """``field -> header`` for the fields a header word gives away."""
    found: dict[str, str] = {}
    free = [name for name in header if name]
    for field, words in SYNONYMS.items():
        for word in words:
            match = next(
                (
                    name
                    for name in free
                    if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", name.lower())
                ),
                None,
            )
            if match:
                found[field] = match
                free.remove(match)
                break
    return found


def guess_decimal(values: Sequence[str]) -> str:
    comma = sum(1 for value in values if re.search(r",\d{1,2}\s*\D{0,3}$", value))
    point = sum(1 for value in values if re.search(r"\.\d{1,2}\s*\D{0,3}$", value))
    return "," if comma > point else "."


def mapping_toml(
    columns: Mapping[str, str],
    asset_class: str,
    currency: str,
    types: Mapping[str, str],
    *,
    delimiter: str = ",",
    decimal: str = ".",
    default_type: str | None = None,
) -> str:
    lines = ["[file]", f"delimiter = {_toml(delimiter)}", f"decimal = {_toml(decimal)}"]
    lines += ["", "[columns]"]
    lines += [f"{key} = {_toml(value)}" for key, value in columns.items()]
    lines += ["", "[defaults]", f"asset_class = {_toml(asset_class)}"]
    lines += [f"currency = {_toml(currency)}"]
    if default_type:
        lines += [f"type = {_toml(default_type)}"]
    if types:
        lines += ["", "[types]"]
        lines += [f"{_toml(word)} = {_toml(kind)}" for word, kind in types.items()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ connectors


def new_connector(name: str, label: str, files: Mapping[str, str]) -> Path:
    """Create ``<config dir>/connectors/<name>`` and register the folder."""
    if not _NAME.fullmatch(name):
        raise SetupError("a name is lower-case letters, digits and underscores")
    if name in connectors.load():
        raise SetupError(f"a connector called {name!r} exists already")
    folder = config_dir() / OWN_DIR / name
    if folder.exists():
        raise SetupError(f"{folder} exists already")
    folder.mkdir(parents=True)
    manifest = f"label = {_toml(label)}\n" + files.get(connectors.MANIFEST, "")
    (folder / connectors.MANIFEST).write_text(manifest, encoding="utf-8")
    for filename, text in files.items():
        if filename != connectors.MANIFEST:
            (folder / filename).write_text(text, encoding="utf-8")
    add_search_path(folder.parent)
    return folder


BROWSER_MD = """# {label}: download the statement

The shared rules apply. You get `date_from` and `date_to`.

1. Open <the site's statement or history page URL>.
2. If a login form shows, return `login_required`.
3. Set the date range to `date_from` .. `date_to`.
4. Click <the export button>. That is the download click.
"""

BROWSER_PY = '''"""{label}: the scripted download. See docs/connectors.md."""

from yap.core.downloads.script import LoginRequired


async def download(page, date_from, date_to, out_dir):
    await page.goto("https://example.com/statements")
    if await page.locator("input[type=password]").count():
        raise LoginRequired("log in first")
    async with page.expect_download() as download_info:
        await page.get_by_role("button", name="Export").click()
    item = await download_info.value
    target = out_dir / item.suggested_filename
    await item.save_as(target)
    return [target]
'''

SYNC_PY = '''"""{label}: transactions from the provider's API. See docs/connectors.md."""

from yap.core.config import ConfigError
from yap.core.models import AssetClass, LedgerRecord


class Importer:
    name = "{name}"
    asset_class = AssetClass.FUND
    cursor_classes = (AssetClass.FUND,)
    sources = ("{name}",)

    def __init__(self, token: str) -> None:
        self._token = token

    async def fetch(self, ctx, since: str | None) -> list[LedgerRecord]:
        raise NotImplementedError("return the transactions since `since`")


def build(ctx) -> Importer:
    token = ctx.config.section("{name}").get("token")
    if not token:
        raise ConfigError("config.toml has no [{name}] token")
    return Importer(token)
'''


def browser_files(label: str, driver: str) -> dict[str, str]:
    files = {connectors.MANIFEST: "\n[download]\n\n[import]\n"}
    if driver == "script":
        files["browser.py"] = BROWSER_PY.format(label=label)
    else:
        files["browser.md"] = BROWSER_MD.format(label=label)
    return files


def sync_files(name: str, label: str) -> dict[str, str]:
    return {
        connectors.MANIFEST: '\n[config]\nrequired = ["token"]\n',
        "sync.py": SYNC_PY.format(name=name, label=label),
    }


# ------------------------------------------------------------------ repositories


def _git(*argv: str, cwd: Path | None = None) -> str:
    if shutil.which("git") is None:
        raise SetupError("git is not installed")
    done = subprocess.run(
        ["git", *argv],
        cwd=cwd,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if done.returncode != 0:
        raise SetupError(f"git {argv[0]} failed: {done.stderr.strip()[-300:]}")
    return done.stdout.strip()


def repo_name(url: str) -> str:
    name = url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    name = re.sub(r"\.git$", "", name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise SetupError(f"cannot take a folder name from {url!r}")
    return name


def add_repo(url: str, ref: str | None = None) -> tuple[Path, str]:
    """Clone a connector repository and pin it to a commit.

    Its connectors are code that runs with your logins: read them first.
    """
    target = config_dir() / REPOS_DIR / repo_name(url)
    if target.exists():
        raise SetupError(f"{target} exists already: use `setup update-repo`")
    if url.startswith("-") or (ref or "").startswith("-"):
        raise SetupError("a URL or ref cannot start with '-'")
    target.parent.mkdir(parents=True, exist_ok=True)
    _git("clone", "--quiet", "--", url, str(target))
    _git("checkout", "--quiet", "--detach", ref or "HEAD", cwd=target)
    folder = target / "connectors"
    if not folder.is_dir():
        shutil.rmtree(target)
        raise SetupError("the repository has no connectors/ folder")
    add_search_path(folder)
    return target, _git("rev-parse", "HEAD", cwd=target)


def repo_changes(name: str, ref: str | None = None) -> tuple[Path, str, str]:
    """``(clone, new commit, diff)`` of what an update would bring."""
    target = config_dir() / REPOS_DIR / repo_name(name)
    if not target.is_dir():
        raise SetupError(f"no such repository: {name}")
    if (ref or "").startswith("-"):
        raise SetupError("a ref cannot start with '-'")
    _git("fetch", "--quiet", "origin", cwd=target)
    commit = _git("rev-parse", ref or "origin/HEAD", cwd=target)
    # The new commit's .gitattributes must not decide what is shown.
    diff = _git(
        "diff", "--no-ext-diff", "--no-textconv", "--text", "HEAD", commit, cwd=target
    )
    return target, commit, _printable(diff)


def _printable(text: str) -> str:
    """Escape codes and the like could hide lines from whoever reads the diff."""
    return "".join(c if c in "\n\t" or c.isprintable() else "?" for c in text)


def apply_update(clone: Path, commit: str) -> None:
    _git("checkout", "--quiet", "--detach", commit, cwd=clone)
