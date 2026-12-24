"""Name -> job factory. The orchestrator imports this lazily.

``orchestrator`` defines the ``Job`` protocol that every job module imports, so
it cannot import the job modules at module level; this is the indirection.

Every connector with a ``sync.py`` is a job named after the connector. Its
``build(ctx)`` returns a ``BrokerImporter``. Building one reads credentials, so
it can fail exactly like running it: ``run_sync`` guards the construction and
records the failure, and a factory raises
:class:`~yap.core.config.ConfigError` for a missing or half-filled config
section (exit code 2, "this could never have worked"). The messages name the
section and never a value.
"""

from __future__ import annotations

from collections.abc import Callable

from yap.core import connectors
from yap.core.sources.base import BrokerImporter
from yap.core.sync.context import SyncContext
from yap.core.sync.jobs_brokers import BrokerJob
from yap.core.sync.jobs_fx import FxJob
from yap.core.sync.jobs_prices import PricesJob
from yap.core.sync.orchestrator import Job, JobFactory

#: ``build(ctx)`` of a connector's ``sync.py``.
BuildImporter = Callable[[SyncContext], BrokerImporter]


def _broker(build: BuildImporter) -> JobFactory:
    """Wrap one importer factory as a job factory.

    ``BrokerJob`` takes its name from the importer, so there is exactly one
    definition of a broker job's name.
    """

    def factory(ctx: SyncContext) -> Job:
        return BrokerJob(importer=build(ctx))

    return factory


def _connector_factory(connector: connectors.Connector) -> JobFactory:
    def factory(ctx: SyncContext) -> Job:
        # Loaded on use: a broken connector fails its own job, not the run.
        return _broker(connectors.module(connector, "sync").build)(ctx)

    return factory


def job_factories() -> dict[str, JobFactory]:
    factories = {
        name: _connector_factory(item) for name, item in connectors.syncs().items()
    }
    factories["fx"] = lambda _ctx: FxJob()
    factories["prices"] = lambda _ctx: PricesJob()
    return factories
