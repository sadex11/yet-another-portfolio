"""``cli mcp``: the token that turns the MCP endpoint on."""

from __future__ import annotations

import argparse
import sys

from yap.core import mcp_token
from yap.core.cli import EXIT_CONFIG, EXIT_OK

NAME = "mcp"
HELP = "set or remove the token MCP clients use"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("action", choices=("token", "status"))
    parser.add_argument(
        "--remove",
        action="store_true",
        help="token: delete it, which turns the endpoint off",
    )


def run(args: argparse.Namespace) -> int:
    try:
        if args.action == "status":
            if mcp_token.stored_digest() is None:
                print("MCP is off: no token is set.")
            else:
                print(f"MCP is on ({mcp_token.token_path()})")
        elif args.remove:
            removed = mcp_token.remove()
            print("Token removed; MCP is off." if removed else "No token was set.")
        else:
            token = mcp_token.create()
            print(f"Token (shown once; it replaces any earlier one): {token}")
    except (mcp_token.TokenError, OSError) as exc:
        print(f"MCP: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    return EXIT_OK
