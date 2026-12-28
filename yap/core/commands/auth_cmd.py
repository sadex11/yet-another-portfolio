"""``cli auth``: set, inspect or remove the web app's login.

A secret is never taken from the command line, where ``ps`` and the shell
history would keep it: it is prompted for, or read from a pipe.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from yap.core import auth
from yap.core.cli import EXIT_CONFIG, EXIT_OK

NAME = "auth"
HELP = "set or remove the password or token the web app asks for"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("action", choices=("set", "status", "remove"))
    parser.add_argument(
        "--generate",
        action="store_true",
        help="set: make a random token and print it once",
    )


def _read_secret() -> str:
    if not sys.stdin.isatty():
        return sys.stdin.readline().rstrip("\r\n")
    first = getpass.getpass("New password: ")
    if getpass.getpass("Again: ") != first:
        raise auth.AuthError("the two do not match")
    return first


def _set(generate: bool) -> None:
    secret = auth.generate_token() if generate else _read_secret()
    path = auth.store(secret)
    if generate:
        print(f"Token (shown once, keep it in a password manager): {secret}")
    print(f"Login set; its hash is in {path}")


def run(args: argparse.Namespace) -> int:
    try:
        if args.action == "set":
            _set(args.generate)
        elif args.action == "remove":
            print("Login removed." if auth.remove() else "No login was set.")
        elif auth.check_usable() is None:
            print("No login set: anyone who reaches the app sees everything.")
        else:
            print(f"Login set ({auth.auth_path()})")
    except (auth.AuthError, OSError) as exc:
        print(f"Auth: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.", file=sys.stderr)
        return EXIT_CONFIG
    return EXIT_OK
