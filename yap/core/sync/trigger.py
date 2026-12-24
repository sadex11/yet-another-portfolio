"""Spawns ``cli sync`` and ``cli download`` as detached children for the UI.

Streamlit must never run the sync itself: it would launch Playwright and an
event loop inside the render thread, which is exactly the coupling v2 removes.
The UI starts this child and polls ``Popen.poll()``.

``start_new_session=True`` puts the child in its own process group, so it
survives a Streamlit restart and is not killed by Ctrl-C in the terminal
running the server. Streams go to ``DEVNULL``: the child logs to the rotating
file, and an inherited pipe that nobody drains would eventually block it.

The child gets a copy of the caller's environment, so ``YAP_DB`` and
``YAP_CONFIG`` reach it: the sync must write the database the UI is
reading, not whatever the defaults resolve to. It is a copy, so a later change
in this process cannot retarget a sync that is already running.

This module imports nothing else from ``yap`` -- the UI pays only for
``subprocess`` when it imports it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Sequence

MODULE = "yap.core.cli"


def sync_argv(jobs: Sequence[str], *, python: str | None = None) -> list[str]:
    """The exact command line the child runs.

    Job names are joined into one ``--jobs`` value, so each has to be a plain
    identifier: nothing here is ever handed to a shell that could quote it.
    """
    names = [job.strip() for job in jobs if job.strip()] or ["all"]
    for name in names:
        if not name.isidentifier():
            raise ValueError(f"not a job name: {name!r}")
    return [python or sys.executable, "-m", MODULE, "sync", "--jobs", ",".join(names)]


def download_argv(source: str, *, python: str | None = None) -> list[str]:
    """The command line of a detached ``cli download <source>``."""
    if not source.isidentifier():
        raise ValueError(f"not a download source: {source!r}")
    return [python or sys.executable, "-m", MODULE, "download", source]


def _spawn(
    argv: list[str], popen: Callable[..., "subprocess.Popen[bytes]"]
) -> "subprocess.Popen[bytes]":
    return popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
        env=dict(os.environ),
    )


def trigger_download(
    source: str,
    *,
    python: str | None = None,
    popen: Callable[..., "subprocess.Popen[bytes]"] = subprocess.Popen,
) -> "subprocess.Popen[bytes]":
    """Start a detached statement download and hand back its process handle."""
    return _spawn(download_argv(source, python=python), popen)


def trigger_background(
    jobs: Sequence[str],
    *,
    python: str | None = None,
    popen: Callable[..., "subprocess.Popen[bytes]"] = subprocess.Popen,
) -> "subprocess.Popen[bytes]":
    """Start a detached sync and hand the caller its process handle."""
    return _spawn(sync_argv(jobs, python=python), popen)
