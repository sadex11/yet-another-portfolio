"""A whole run: six job names, phases in order, and a row for every one."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from typing import Any

import pytest

from yap.core.config import REDACTED
from yap.core.models import AssetClass, JobResult, TxType
from yap.core.sync import jobs as jobs_module
from yap.core.sync.jobs import job_factories
from yap.core.sync.jobs_brokers import BrokerJob
from yap.core.sync.orchestrator import (
    all_jobs,
    broker_jobs,
    PHASE_2,
    exit_code,
    run_sync,
)
from tests.core.conftest import Seeder

#: Every credential section present but empty -- the "not configured" state.
NO_CREDENTIALS = {
    "ib": dict(),
    "coinmate": dict(),
    "fund_house": dict(),
    "bond_shop": dict(),
}

#: The same four sections filled in with values that are recognisable anywhere
#: they leak. Every one of them carries ``SECRET``, so one substring search over
#: the whole journal is the assertion -- see
#: :func:`test_no_credential_reaches_the_journal_on_a_whole_run`.
MARKER = "SECRET"
LEAKY_CREDENTIALS = {
    "ib": dict(token=f"token-{MARKER}-ib", query_id=f"query-{MARKER}-ib"),
    "coinmate": dict(
        client_id=f"client-{MARKER}-cm",
        public_key=f"public-{MARKER}-cm",
        private_key=f"private-{MARKER}-cm",
    ),
    "fund_house": dict(
        user=f"user-{MARKER}-fund_house", password=f"pass-{MARKER}-fund_house"
    ),
    "bond_shop": dict(user=f"user-{MARKER}-dluho", password=f"pass-{MARKER}-dluho"),
}

#: Every secret value above, as the journal would have to not contain them.
SECRETS: tuple[str, ...] = (
    "token-SECRET-ib",
    "query-SECRET-ib",
    "client-SECRET-cm",
    "public-SECRET-cm",
    "private-SECRET-cm",
    "user-SECRET-fund_house",
    "pass-SECRET-fund_house",
    "user-SECRET-dluho",
    "pass-SECRET-dluho",
)

#: A URL with a credential in both places one hides: the userinfo and the query
#: string. Every faked seam below raises with this attached, which is how a real
#: HTTP client and a real browser quote the address that failed.
LEAKY_URL = (
    f"https://user-{MARKER}-fund_house:pass-{MARKER}-fund_house@broker.invalid/v3/Send"
    "?" + "&".join(f"p{index}={secret}" for index, secret in enumerate(SECRETS))
)


def test_every_job_name_has_a_factory() -> None:
    assert set(job_factories()) == set(all_jobs())


def test_no_registered_factory_is_a_placeholder(make_ctx: Callable[..., Any]) -> None:
    """Every name in the registry builds the real job, not a stand-in that skips.

    The four brokers were registered as a ``PlaceholderJob`` until their
    importers existed, and a placeholder left behind would keep a broker
    ``skipped`` -- green, silent and never importing anything -- forever. Two
    things pin that down: no job class may be defined in the registry module
    itself, which is where a stand-in would live, and the brokers must be real
    :class:`BrokerJob`\\ s over their own importers.
    """
    ctx = make_ctx()

    for name, factory in job_factories().items():
        job = factory(ctx)
        assert job.name == name
        assert type(job).__module__ != jobs_module.__name__, name
        assert "placeholder" not in type(job).__name__.lower(), name
        if name in broker_jobs():
            assert isinstance(job, BrokerJob), name
            assert job.importer.name == name

    assert not hasattr(jobs_module, "PlaceholderJob")


def test_a_missing_config_section_is_a_recorded_config_failure(
    make_ctx: Callable[..., Any], conn: sqlite3.Connection
) -> None:
    ctx = make_ctx(config_overrides={"sections": NO_CREDENTIALS})

    results = asyncio.run(run_sync(["ibkr"], ctx))

    assert [r.status for r in results] == ["failed"]
    assert results[0].details["error_kind"] == "config"
    assert exit_code(results) == 2
    rows = conn.execute("SELECT job, status FROM sync_runs").fetchall()
    assert [(r["job"], r["status"]) for r in rows] == [("ibkr", "failed")]


@pytest.mark.parametrize("job_name", broker_jobs())
def test_every_broker_records_a_config_failure_when_its_section_is_empty(
    make_ctx: Callable[..., Any], conn: sqlite3.Connection, job_name: str
) -> None:
    """One at a time, because each broker reads a different section.

    The factory raises ``ConfigError``; ``run_sync`` guards the construction,
    so it becomes a recorded ``failed`` run rather than an exception that
    aborts the sync -- and the message names the section without quoting a
    value.
    """
    ctx = make_ctx(config_overrides={"sections": NO_CREDENTIALS})

    results = asyncio.run(run_sync([job_name], ctx))

    assert [r.status for r in results] == ["failed"]
    assert results[0].details["error_kind"] == "config"
    assert "config.toml" in str(results[0].details["error"])
    assert exit_code(results) == 2
    rows = conn.execute("SELECT job, status FROM sync_runs").fetchall()
    assert [(r["job"], r["status"]) for r in rows] == [(job_name, "failed")]


def test_a_full_run_writes_one_sync_runs_row_per_job(
    make_ctx: Callable[..., Any], conn: sqlite3.Connection
) -> None:
    class QuietJob:
        def __init__(self, name: str) -> None:
            self.name = name

        async def run(self, ctx: Any) -> JobResult:
            return JobResult(job=self.name, status="skipped")

    factories = {name: (lambda ctx, n=name: QuietJob(n)) for name in all_jobs()}

    results = asyncio.run(run_sync(["all"], make_ctx(), factories=factories))

    assert {r.job for r in results} == set(all_jobs())
    assert exit_code(results) == 0
    jobs = [r["job"] for r in conn.execute("SELECT job FROM sync_runs ORDER BY id")]
    assert set(jobs) == set(all_jobs())
    # Every phase-2 row opens after every phase-1 row, not merely after ``ibkr``:
    # a phase order that held for one pair and not the rest would still let
    # prices run against a ledger a broker had not written to yet.
    assert min(jobs.index(name) for name in PHASE_2) > max(
        jobs.index(name) for name in broker_jobs()
    ), "every broker starts before phase 2"


def test_fx_and_prices_run_against_a_seeded_database(
    make_ctx: Callable[..., Any], conn: sqlite3.Connection, seed: Seeder
) -> None:
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=100.0, currency="CZK"
    )

    class DeadJob:
        def __init__(self, name: str) -> None:
            self.name = name

        async def run(self, ctx: Any) -> JobResult:
            raise RuntimeError("network is patched out")

    results = asyncio.run(
        run_sync(
            ["fx", "prices"],
            make_ctx(),
            factories={
                "fx": lambda ctx: DeadJob("fx"),
                "prices": lambda ctx: DeadJob("prices"),
            },
        )
    )

    assert [r.status for r in results] == ["failed", "failed"]
    assert exit_code(results) == 3
    assert (
        conn.execute("SELECT COUNT(*) FROM sync_runs WHERE status='failed'").fetchone()[
            0
        ]
        == 2
    )


async def _leaky_fetch(*args: Any, **kwargs: Any) -> str:
    """Fail the way an HTTP client does: by quoting the URL it just called."""
    raise RuntimeError(f"502 Bad Gateway for {LEAKY_URL}")


def test_no_credential_reaches_the_journal_on_a_whole_run(
    make_ctx: Callable[..., Any],
    conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    seed: Seeder,
) -> None:
    """The real registry, every seam faked, and not one secret in ``sync_runs``.

    This is the end-to-end half of a rule enforced piecewise all over the sync
    layer: four separate leaks were found in this area, and the last one was
    reaching the database. Every network-touching seam is injected -- the HTTP
    call for IBKR, Coinmate, FX and prices, and ``launch`` for the two
    Playwright brokers -- so nothing here opens a socket or a browser; each
    one fails while quoting a fully credentialled URL, which is exactly how the
    real ones fail.
    """
    etf = seed.asset(asset_class=AssetClass.ETF, identifier="IJKL", currency="EUR")
    seed.tx(
        asset_id=etf, date="2026-09-01", type=TxType.BUY, amount=100.0, currency="CZK"
    )
    ctx = make_ctx(config_overrides={"sections": LEAKY_CREDENTIALS}, fetch=_leaky_fetch)

    results = asyncio.run(run_sync(["all"], ctx))

    assert {r.job for r in results} == set(all_jobs())
    assert {r.status for r in results if r.job in broker_jobs()} == {"failed"}
    rows = conn.execute("SELECT job, status, details FROM sync_runs").fetchall()
    assert {r["job"] for r in rows} == set(all_jobs())
    journal = json.dumps([dict(row) for row in rows])

    # Absence on its own would prove nothing: a seam that stopped being reached,
    # or a job that recorded no details at all, would satisfy every assertion
    # below while testing nothing. Five credential leaks in this package hid
    # behind exactly that shape, so the redaction marker has to be *present*, in
    # every broker's own row, before its absence means anything.
    redacted = {row["job"] for row in rows if REDACTED in (row["details"] or "")}
    assert set(broker_jobs()) <= redacted, redacted

    for secret in SECRETS:
        assert secret not in journal, secret
    assert MARKER not in journal
    assert MARKER not in json.dumps([r.details for r in results], default=str)
