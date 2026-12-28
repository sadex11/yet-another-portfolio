"""Subcommands added by the sync milestones (M5-M7).

Each module in :data:`COMMAND_MODULES` exposes ``NAME``, ``HELP``,
``add_arguments(parser)`` and ``run(args) -> int``, and resolves its database
through :func:`yap.core.cli.target_db` so the global ``--db`` flag means
the same thing for every verb. Importing this package registers all of them
with ``yap.core.cli``, whose ``build_parser`` reads
:data:`~yap.core.cli.SUBCOMMANDS` at call time -- so the only edit to
``cli.py`` is the import that makes this module load.
"""

from __future__ import annotations

from types import ModuleType

from yap.core.cli import SUBCOMMANDS, Subcommand, register
from yap.core.commands import (
    auth_cmd,
    config_cmd,
    download_cmd,
    import_cmd,
    mcp_cmd,
    setup_cmd,
    agent_cmd,
    split_cmd,
    sync_cmd,
)

COMMAND_MODULES: list[ModuleType] = [
    config_cmd,
    download_cmd,
    import_cmd,
    setup_cmd,
    agent_cmd,
    split_cmd,
    sync_cmd,
    auth_cmd,
    mcp_cmd,
]


def register_commands() -> None:
    """Register every command module, once.

    ``cli.register`` refuses to shadow a name that is already taken, which is
    what catches two modules claiming one verb. This function is nevertheless
    safe to call twice: a name already bound to *this* module's own handler is
    the registration it would have made, so it is skipped rather than replaced.
    A name bound to somebody else's handler still raises, as it should.
    """
    for module in COMMAND_MODULES:
        registered = SUBCOMMANDS.get(module.NAME)
        if registered is not None and registered.handler is module.run:
            continue
        register(
            Subcommand(
                name=module.NAME,
                help=module.HELP,
                add_arguments=module.add_arguments,
                handler=module.run,
            )
        )


register_commands()
