"""``cli agent``: the browser half of downloads for a server on another machine.

Run it on the machine with the browser, inside the desktop session. The token
comes from ``YAP_AGENT_TOKEN``. See :mod:`yap.core.downloads.remote` and
``deploy/``.
"""

from __future__ import annotations

import argparse
import os
import sys

from yap.core.cli import EXIT_CONFIG, EXIT_OK

NAME = "agent"
HELP = "run the browser agent for a server on another machine"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1", help="address to bind")
    parser.add_argument("--port", type=int, default=8765)


def run(args: argparse.Namespace) -> int:
    from yap.core.downloads import remote

    token = os.environ.get(remote.TOKEN_ENV, "")
    if len(token) < 16:
        print(f"Set {remote.TOKEN_ENV} to a secret of 16+ characters.", file=sys.stderr)
        return EXIT_CONFIG
    print(f"agent listening on {args.host}:{args.port}", flush=True)
    remote.serve(args.host, args.port, token)
    return EXIT_OK
