"""Point-in-time copies of the database, taken before a risky write.

The copy goes next to the database as ``<name>.bak-<YYYYMMDD>-<label>``, the
naming the hand-made backups in the repository already use. SQLite's online
backup API copies a consistent snapshot even while WAL readers are open, which
a plain file copy of a WAL database does not guarantee.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date
from pathlib import Path

from yap.core.db.connection import make_private

_LABEL = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def database_file(conn: sqlite3.Connection) -> Path:
    """The file behind ``conn``'s main database; an in-memory one raises."""
    for _, name, filename in conn.execute("PRAGMA database_list"):
        if name == "main":
            if not filename:
                raise ValueError("cannot back up an in-memory database")
            return Path(filename)
    raise ValueError("connection has no main database")


def backup_database(
    conn: sqlite3.Connection, label: str, *, today: date | None = None
) -> Path:
    """Copy the database behind ``conn`` and return the copy's path.

    A second backup with the same label on the same day gets a numeric suffix
    rather than overwriting the first: the first one is the state before the
    day's first import, which is the one worth keeping.
    """
    if not _LABEL.fullmatch(label):
        raise ValueError(f"not a backup label: {label!r}")
    source = database_file(conn)
    stamp = (today or date.today()).strftime("%Y%m%d")
    target = source.with_name(f"{source.name}.bak-{stamp}-{label}")
    counter = 2
    while target.exists():
        target = source.with_name(f"{source.name}.bak-{stamp}-{label}-{counter}")
        counter += 1
    make_private(target)
    with sqlite3.connect(target) as copy:
        conn.backup(copy)
    copy.close()
    return target
