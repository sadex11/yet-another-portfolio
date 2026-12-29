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
        "--days",
        type=int,
        default=mcp_token.DEFAULT_DAYS,
        help=f"token: how long it is valid, 1 to {mcp_token.MAX_DAYS} "
        "(default %(default)s)",
    )
    parser.add_argument(
        "--remove",
        action="store_true",
        help="token: delete it, which turns the endpoint off",
    )


def _expiry() -> str:
    current = mcp_token.stored()
    return "" if current is None else f"{current.expires:%Y-%m-%d %H:%M} UTC"


def _status() -> None:
    current = mcp_token.stored()
    if current is None:
        print("MCP is off: no token is set.")
        return
    refusal = current.refusal()
    if refusal is not None:
        print(f"MCP refuses every request: the token is {refusal}.")
    else:
        print(f"MCP is on ({mcp_token.token_path()})")
    print(f"Token made {current.created:%Y-%m-%d %H:%M} UTC, expires {_expiry()}.")


def run(args: argparse.Namespace) -> int:
    try:
        if args.action == "status":
            _status()
        elif args.remove:
            removed = mcp_token.remove()
            print("Token removed; MCP is off." if removed else "No token was set.")
        else:
            token = mcp_token.create(args.days)
            print(f"Valid until {_expiry()}.")
            print(f"Token (shown once; it replaces any earlier one): {token}")
    except (mcp_token.TokenError, OSError) as exc:
        print(f"MCP: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    return EXIT_OK
