"""Signed access to the Coinmate private API, and the importer built on it.

Two halves, like ``ibkr``: the client below talks to the API, and
:class:`CoinmateImporter` turns what it returns into ledger records (BUYs,
SELLs and their fees) plus the CZK balance snapshot. See the importer's
docstring for the cursor, which is the delicate part.

Every request carries ``clientId``, ``publicKey``, a millisecond ``nonce`` and

    signature = HMAC-SHA256(f"{nonce}{clientId}{publicKey}", privateKey).hexdigest().upper()

as POST form fields. The private key is used to sign and is never sent.

All three credentials are secrets, and so is the signature made from them: none
of them is ever logged, quoted in an exception, or shown by a ``repr`` -- which
is why this dataclass prints as ``CoinmateClient(<redacted>)``. Coinmate echoes
request parameters back inside ``errorMessage``, so every string that comes from
the wire is passed through :func:`_scrub` before it reaches a message: the known
secrets are replaced, anything shaped like a signature is replaced, and the
result is flattened to one truncated line so an error text cannot forge a second
log record. That includes the failures the transport raises: ``HttpError``
formats itself as ``HTTP {status} for {url}: {body}``, and a gateway that echoes
the form fields back would hand the credentials straight to whoever logged it,
so every exception out of ``fetch`` is replaced by a scrubbed
:class:`CoinmateError` and not merely chained to one.

Failure never looks like success. The API answers **HTTP 200 with
``{"error": true, ...}``**, so the status line says nothing and the envelope is
what decides; an error is a :class:`CoinmateError`, never an empty result. The
paging loop is equally suspicious of its own cursor: a page that repeats rows,
one longer than the page that was asked for, or a ``lastId`` that stops
advancing is a fault, and running out of :data:`MAX_PAGES` raises rather than
returning a truncated history that would read as a complete one.

Fixed relative to ``structure/utils/ext/coinmate.py``: an API error used to
become ``None``, the paging loop ``break``ed on it, and the import was still
logged as SUCCESS with whatever partial data had arrived (``coinmate.py:68-76``,
``95-97``); the loop had no guard against ``lastId`` failing to advance, so a
repeating page span it forever; and TLS verification was off (``ssl=False``,
line 132) -- sessions now come from ``http.make_session``, which verifies.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from yap.core.asset_kinds import CRYPTO_KIND_EXCHANGE_CASH
from yap.core.config import (
    REDACTED,
    optional_string,
    ConfigError,
    redacted_repr,
    string_tuple,
    scrub_secrets,
)
from yap.core.models import (
    AssetClass,
    LedgerRecord,
    NewAsset,
    PricePoint,
    TxType,
    normalize_amount,
    normalize_quantity,
)
from yap.core.models import PriceSource as PriceSourceKind
from .parser import (
    FIAT_ASSET_TEMPLATE,
    parse_balances,
    parse_trade_history,
)
from yap.core.repositories import assets as assets_repo
from yap.core.repositories import transactions as transactions_repo
from yap.core.sources.base import Fetch, SourceCtx
from yap.core.sources.http import HostLimits

API_BASE = "https://coinmate.io/api"
#: Key into :class:`HostLimits`.
HOST_KEY = "coinmate"
PAGE_SIZE = 1000
#: A hard stop so a server-side quirk cannot turn into an endless loop.
MAX_PAGES = 50
#: Characters of a scrubbed body kept for a message or a debug log.
SNIPPET_LIMIT = 200

#: A hex run as long as a SHA-256 signature, whoever's nonce made it.
_SIGNATURE_SHAPED = re.compile(r"\b[0-9a-fA-F]{64}\b")
#: The project's one redaction marker; see ``config.REDACTED``.
_REDACTED = REDACTED


class CoinmateError(RuntimeError):
    """The API answered with ``error: true``, or paging went wrong."""


def sign(nonce: int, client_id: str, public_key: str, private_key: str) -> str:
    message = f"{nonce}{client_id}{public_key}".encode()
    return hmac.new(private_key.encode(), message, hashlib.sha256).hexdigest().upper()


_nonce_lock = threading.Lock()
_last_nonce = 0


def _millis() -> int:
    """A millisecond clock that never repeats itself within one process.

    Coinmate refuses a nonce that is not greater than the last one it saw, and
    two calls inside the same millisecond would otherwise sign with the same
    value, so the counter is nudged forward instead of standing still.
    """
    global _last_nonce
    with _nonce_lock:
        nonce = max(int(time.time() * 1000), _last_nonce + 1)
        _last_nonce = nonce
        return nonce


def _scrub(text: str, secrets: Sequence[str]) -> str:
    """``text`` with every secret removed, on one line, truncated.

    The value match is :func:`~yap.core.config.scrub_secrets`, shared
    with the IBKR client: case-insensitive, and aware of every encoding a
    credential comes home in. The credentials travel as a form-encoded POST
    body, so that is the shape a gateway quoting the request back sends them
    in, and a private key holding a ``+``, ``/`` or ``=`` is unrecognisable to
    a literal match.

    Replacement happens before truncation, so half of a credential cannot
    survive at the cut -- which is also why this must be handed the whole body
    and not one somebody else has already cut. Flattening happens last, so a
    response carrying a newline cannot forge a log record around what is left.
    """
    text = _SIGNATURE_SHAPED.sub(_REDACTED, scrub_secrets(text, secrets))
    return " ".join(text.split())[:SNIPPET_LIMIT]


DEFAULT_PAIRS: tuple[str, ...] = ("BTC_CZK", "ETH_CZK")


@dataclass(frozen=True, slots=True, repr=False)
class CoinmateConfig:
    """Coinmate API credentials and the pairs to import."""

    __repr__ = redacted_repr

    client_id: str | None = None
    public_key: str | None = None
    private_key: str | None = None
    pairs: tuple[str, ...] = DEFAULT_PAIRS


@dataclass(repr=False)
class CoinmateClient:
    """Credentials plus one signed POST. ``nonce_fn`` is injectable for tests.

    ``repr`` is suppressed for the whole dataclass rather than field by field:
    the client id and the public key identify the account as surely as the
    private key signs for it, and a default ``repr`` would put all three into
    any log line, traceback frame or ``sync_runs.details`` blob that ever
    formatted a client.
    """

    client_id: str
    public_key: str
    private_key: str
    nonce_fn: Callable[[], int] = field(default=_millis)

    __repr__ = redacted_repr

    def _secrets(self, signature: str = "") -> tuple[str, ...]:
        return (self.private_key, self.public_key, self.client_id, signature)

    def _failure(
        self, exc: BaseException, endpoint: str, secrets: Sequence[str]
    ) -> str:
        """What to say about a request that never came back with a body.

        ``HttpError`` formats itself as ``HTTP {status} for {url}: {body}``, and
        that body is whatever the gateway chose to echo -- the form fields
        included. So the status is taken, the body is scrubbed, and the original
        message is never reused. ``HttpError.body`` is deliberately the *whole*
        body: :func:`_scrub` does its own truncating, after matching, and a
        credential lying across someone else's cut could not be matched at all.
        """
        status = getattr(exc, "status", None)
        detail = _scrub(str(getattr(exc, "body", "") or exc), secrets)
        where = f"HTTP {status}" if status is not None else type(exc).__name__
        return f"coinmate {endpoint} request failed ({where}): {detail or 'no detail'}"

    async def post(
        self,
        fetch: Fetch,
        session: Any,
        endpoint: str,
        params: Mapping[str, Any],
        limits: HostLimits,
        *,
        log: logging.Logger | None = None,
    ) -> dict[str, Any]:
        """POST ``endpoint`` signed, and return the envelope it answered with.

        Raises:
            CoinmateError: the request failed at the HTTP or transport level,
                the envelope says ``error: true``, or the body is not an
                envelope at all. A 200 is not evidence of success here, and no
                other exception type escapes: ``HttpError`` carries the raw
                body, which is a place credentials can be echoed back.
        """
        logger = log or logging.getLogger("yap.coinmate")
        nonce = self.nonce_fn()
        signature = sign(nonce, self.client_id, self.public_key, self.private_key)
        data: dict[str, Any] = {
            **params,
            "clientId": self.client_id,
            "publicKey": self.public_key,
            "nonce": nonce,
            "signature": signature,
        }
        secrets = self._secrets(signature)
        failure: str | None = None
        body = ""
        async with limits.sem(HOST_KEY):
            try:
                body = await fetch(session, "POST", f"{API_BASE}/{endpoint}", data=data)
            except Exception as exc:
                failure = self._failure(exc, endpoint, secrets)
        if failure is not None:
            # Raised after the ``except`` block has been left, not inside it
            # with ``from None``: suppressing the context still leaves the
            # original hanging off ``__context__``, and that object holds the
            # unscrubbed body. Out here there is no exception being handled, so
            # nothing is attached to this one at all.
            raise CoinmateError(failure)

        try:
            payload = json.loads(body)
        except ValueError:
            # Logged, never raised: an unreadable body has to stay diagnosable,
            # and a scrubbed debug line is the one place it may be shown.
            logger.debug(
                "coinmate %s body could not be parsed: %s",
                endpoint,
                _scrub(body, secrets),
            )
            raise CoinmateError(
                f"coinmate {endpoint} returned a body that is not JSON"
            ) from None
        if not isinstance(payload, dict):
            raise CoinmateError(
                f"coinmate {endpoint} returned {type(payload).__name__}, not an envelope"
            )
        if payload.get("error"):
            message = _scrub(str(payload.get("errorMessage") or ""), secrets)
            raise CoinmateError(
                f"coinmate {endpoint} failed: {message or 'unknown error'}"
            )
        return payload


def _transaction_id(row: Any, pair: str) -> int:
    """The row's id, or a :class:`CoinmateError` naming neither row nor reply."""
    if not isinstance(row, Mapping) or "transactionId" not in row:
        raise CoinmateError(
            f"coinmate tradeHistory for {pair} returned a row without a transactionId"
        )
    try:
        return int(row["transactionId"])
    except (TypeError, ValueError):
        raise CoinmateError(
            f"coinmate tradeHistory for {pair} returned a non-numeric transactionId"
        ) from None


async def fetch_trade_history(
    client: CoinmateClient,
    fetch: Fetch,
    session: Any,
    *,
    pair: str,
    limits: HostLimits,
    timestamp_from: int | None = None,
    page_size: int = PAGE_SIZE,
    max_pages: int = MAX_PAGES,
    log: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Every trade for ``pair`` from ``timestamp_from`` (epoch ms), oldest first.

    Raises:
        CoinmateError: any API failure, and any sign that paging is not making
            honest progress -- a page longer than ``page_size``, one repeating
            ids already taken, a ``lastId`` that does not advance, or a history
            that does not end within ``max_pages``. The last one matters as much
            as the rest: silently returning the first ``max_pages`` pages would
            hand the importer a truncated history that looks complete. A
            ``max_pages`` below one says so in those words rather than claiming
            a budget was exceeded by a request that was never sent.
    """
    if max_pages < 1:
        raise CoinmateError(
            f"coinmate tradeHistory for {pair} was allowed no pages at all "
            f"(max_pages={max_pages}); nothing was fetched"
        )

    trades: list[dict[str, Any]] = []
    seen: set[int] = set()
    last_id: int | None = None

    for _ in range(max_pages):
        params: dict[str, Any] = {
            "currencyPair": pair,
            "sort": "ASC",
            "limit": page_size,
        }
        if timestamp_from is not None:
            params["timestampFrom"] = timestamp_from
        if last_id is not None:
            params["lastId"] = last_id

        envelope = await client.post(
            fetch, session, "tradeHistory", params, limits, log=log
        )
        page = envelope.get("data")
        if page is None:
            page = []
        if not isinstance(page, list):
            raise CoinmateError(
                f"coinmate tradeHistory for {pair} returned "
                f"{type(page).__name__}, not a list of trades"
            )
        if not page:
            return trades
        if len(page) > page_size:
            raise CoinmateError(
                f"coinmate tradeHistory for {pair} returned more rows than asked "
                f"for ({len(page)} > limit {page_size})"
            )

        ids = [_transaction_id(row, pair) for row in page]
        next_id = ids[-1]
        if last_id is not None and next_id <= last_id:
            raise CoinmateError(
                f"coinmate tradeHistory cursor did not advance for {pair} "
                f"(lastId={last_id})"
            )
        repeated = seen.intersection(ids)
        if repeated:
            raise CoinmateError(
                f"coinmate tradeHistory for {pair} repeated "
                f"{len(repeated)} transaction id(s) already read"
            )

        trades.extend(page)
        seen.update(ids)
        last_id = next_id
        if len(page) < page_size:
            return trades

    raise CoinmateError(
        f"coinmate tradeHistory for {pair} exceeded max_pages={max_pages}; "
        f"the history is truncated at {len(trades)} trades and was not imported"
    )


async def fetch_balances(
    client: CoinmateClient,
    fetch: Fetch,
    session: Any,
    *,
    limits: HostLimits,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """The raw ``data`` block: ``{"CZK": {"balance", "reserved", "available"}, …}``.

    Raises:
        CoinmateError: the call failed, or succeeded without a balances block --
            which is a malformed answer, not an account holding nothing.
    """
    envelope = await client.post(fetch, session, "balances", {}, limits, log=log)
    balances = envelope.get("data")
    if not isinstance(balances, dict):
        raise CoinmateError(
            f"coinmate balances returned no balances "
            f"({type(balances).__name__}, not an object)"
        )
    return dict(balances)


#: The fiat wallet asset. Idle exchange cash flows through the same valuation
#: path as everything else, so it is an asset with a ``snapshot`` price source
#: whose ``close`` is the *total* balance rather than a unit price.
SNAPSHOT_CURRENCY = "CZK"
SNAPSHOT_IDENTIFIER = FIAT_ASSET_TEMPLATE.format(currency=SNAPSHOT_CURRENCY)
#: ``transactions.source`` written by ``migrate_legacy`` for everything it
#: carries over, crypto included. Spelled out rather than imported: a source
#: adapter has no business depending on the one-shot migration module, and
#: other importers names its own legacy source the same way. It
#: carries the same ``extra.ts`` cursor, which is the whole reason this
#: importer claims a second source.
#:
#: This used to read ``"legacy:crypto"`` -- the *external_id* prefix
#: ``migrate_legacy`` gives a crypto row (``legacy:crypto:<n>``), not the
#: ``source`` column it actually writes (always ``"legacy"``, whichever legacy
#: table a row came from). Every query below filters on ``t.source``, so that
#: value never matched a single migrated row: the cursor stayed ``None``
#: forever and a live sync re-fetched -- and re-imported under a fresh
#: ``trade:``/``fee:`` id -- every trade the migration had already carried
#: over. Fixed here; :data:`ALREADY_IN_LEDGER` below is the second, independent
#: guard against the rows this bug already let through.
LEGACY_SOURCE = "legacy"

#: ``details`` key: the millisecond cursor this run asked the API to start at.
TIMESTAMP_FROM = "timestamp_from"
#: ``details`` key: the run fell back to a date cursor; see :meth:`fetch`.
CURSOR_FALLBACK = "cursor_fallback"
#: ``details`` key: configured pairs the API answered with no readable trade.
NO_RECORDS = "no_records"
#: ``details`` key: trades that were fetched and could not be read.
SKIPPED_ROWS = "skipped_rows"
#: ``details`` key: the balances payload named no fiat wallet at all.
NO_BALANCE = "no_balance"
#: ``details`` key: the fiat wallet is empty, which is said rather than hidden.
ZERO_BALANCE = "zero_balance"
#: ``details`` key: BUY/SELL trades the ledger already holds under the legacy
#: migration (or an earlier run of this importer), suppressed here because
#: ``(source, external_id)`` cannot see that they are the same trade. Named for
#: what it counts rather than for the migration that motivated it, exactly as
#: the same attribute on other importers is.
ALREADY_IN_LEDGER = "already_in_ledger"

#: Only a BUY or SELL is ever matched. The legacy migration never wrote a
#: crypto FEE row, so a Coinmate fee cannot collide with one and must always
#: survive this -- which matters, because the fee rows are exactly what the
#: migration never captured and must still be imported.
_MATCHED_TYPES = frozenset({TxType.BUY, TxType.SELL})
#: Money is compared in whole cents: two floats that print alike can still
#: differ in their last bit.
_CENTS = 100
#: One stored trade reduced to what a Coinmate id and a legacy id can still be
#: compared on: which asset, which day, which side, how many units, how much.
TradeKey = tuple[int, str, str, int, int]

# The cursor lives in transactions.extra, which no repository function exposes;
# COUNT(*) comes back with it so that "no rows at all" and "rows, but none
# carrying a cursor" can be told apart without asking twice.
#
# ``extra.ts`` comes in two shapes and is read by ``typeof``, never by a blanket
# CAST. This importer writes epoch milliseconds, but the migration wrote
# ``str(crypto.date)`` -- a datetime string such as "2025-09-25 10:49:45.128000"
# -- and ``CAST('2025-09-25 …' AS INTEGER)`` is 2025, a cursor pointing at 1970
# that looks perfectly valid. So a number is milliseconds, text is converted
# with ``strftime`` (UTC, because the legacy importer built it with
# ``pd.to_datetime(createdTimestamp, unit="ms")``, which is epoch-based and
# tz-naive), and anything else is NULL -- no cursor, which is what makes the
# fallback warning fire instead of a silent 1970.
_CURSOR_SQL = """
    WITH stored AS (
        SELECT json_extract(t.extra, '$.ts') AS ts
          FROM transactions t
          JOIN assets a ON a.id = t.asset_id
         WHERE a.asset_class IN ({classes})
           AND t.source IN ({sources})
    )
    SELECT MAX(
               CASE typeof(ts)
                   WHEN 'integer' THEN ts
                   WHEN 'real' THEN CAST(ts AS INTEGER)
                   WHEN 'text' THEN CAST(strftime('%s', ts) AS INTEGER) * 1000
                       + CAST(strftime('%f', ts) * 1000 AS INTEGER) % 1000
               END
           ),
           COUNT(*)
      FROM stored
"""


def _cents(amount: Any) -> int:
    """``amount`` in whole cents, so two trades compare by money not by bits."""
    return int(round(float(amount) * _CENTS))


def _trades_in_ledger(
    conn: sqlite3.Connection, watermark: str | None
) -> Counter[TradeKey]:
    """Every crypto BUY/SELL the ledger holds up to and including ``watermark``.

    Modeled on the other importers' ledger check: a
    :class:`~collections.Counter`, not a set, so two genuinely different trades
    that happen to agree on every one of these fields -- the same coin bought
    twice on the same day at the same price -- cannot make each other
    disappear. Read across every source, not only :data:`LEGACY_SOURCE`: a
    trade this importer wrote on an earlier run sits in the overlap window
    too, and re-suppressing it would be reported as a row the ledger silently
    dropped a second time.
    """
    if watermark is None:
        return Counter()
    frame = transactions_repo.fetch(
        conn, AssetClass.CRYPTO, types=list(_MATCHED_TYPES), until=watermark
    )
    return Counter(
        (
            int(asset_id),
            str(day),
            str(kind),
            _cents(quantity if quantity is not None else 0.0),
            _cents(amount),
        )
        for asset_id, day, kind, quantity, amount in zip(
            frame["asset_id"].tolist(),
            frame["date"].tolist(),
            frame["type"].tolist(),
            frame["quantity"].tolist(),
            frame["amount"].tolist(),
            strict=True,
        )
    )


def _drop_trades_in_ledger(
    records: list[LedgerRecord],
    *,
    known_assets: Mapping[str, int],
    watermark: str | None,
    in_ledger: Counter[TradeKey],
) -> tuple[list[LedgerRecord], int]:
    """Drop the BUY/SELL rows the ledger already holds, as many times as it holds them.

    Only a BUY or SELL dated at or before ``watermark`` is ever compared, and
    only on an exact ``(asset_id, date, type, quantity, amount)`` match -- the
    economics of the trade, which is all a Coinmate id and a legacy id can ever
    be compared on. A FEE row is never in :data:`_MATCHED_TYPES`, so it always
    survives this untouched, which is the whole point: Coinmate's fee rows are
    exactly what the legacy migration never captured.

    ``record.quantity``/``record.amount`` are normalised to the sign
    convention the ledger stores before comparing: at this point in
    :meth:`CoinmateImporter.fetch` a record has not yet been through
    ``ledger.upsert_records``, which is what applies that convention on the
    way in, while the rows read out of ``transactions`` already carry it.

    ``in_ledger`` is consumed, so this runs once per :meth:`CoinmateImporter.fetch`
    on a freshly read counter.
    """
    if watermark is None or not in_ledger:
        return records, 0
    kept: list[LedgerRecord] = []
    suppressed = 0
    for record in records:
        asset_id = known_assets.get(record.asset.identifier)
        key = (
            None
            if asset_id is None
            else (
                asset_id,
                record.date,
                str(record.type),
                _cents(normalize_quantity(record.type, record.quantity) or 0.0),
                _cents(normalize_amount(record.type, record.amount)),
            )
        )
        if (
            record.type in _MATCHED_TYPES
            and record.date <= watermark
            and key is not None
            and in_ledger[key] > 0
        ):
            in_ledger[key] -= 1
            suppressed += 1
            continue
        kept.append(record)
    return kept, suppressed


def snapshot_asset() -> NewAsset:
    """The CZK wallet as an asset, created on first use and then reused."""
    return NewAsset(
        asset_class=AssetClass.CRYPTO,
        identifier=SNAPSHOT_IDENTIFIER,
        name=f"Coinmate {SNAPSHOT_CURRENCY} balance",
        currency=SNAPSHOT_CURRENCY,
        price_source=PriceSourceKind.SNAPSHOT,
        extra={"kind": CRYPTO_KIND_EXCHANGE_CASH},
    )


def _scan(
    conn: sqlite3.Connection,
    sources: Sequence[str],
    asset_classes: Sequence[AssetClass],
) -> tuple[int | None, int]:
    """``(newest extra.ts, rows considered)`` for ``sources``/``asset_classes``."""
    if not sources or not asset_classes:
        # ``IN ()`` is not valid SQL, and an importer that owns no source has
        # no history to resume from anyway.
        return None, 0
    query = _CURSOR_SQL.format(
        classes=",".join("?" for _ in asset_classes),
        sources=",".join("?" for _ in sources),
    )
    params = (*(str(cls) for cls in asset_classes), *sources)
    row = conn.execute(query, params).fetchone()
    if row is None:
        return None, 0
    return (None if row[0] is None else int(row[0])), int(row[1])


def cursor_timestamp(
    conn: sqlite3.Connection,
    sources: Sequence[str],
    *,
    asset_classes: Sequence[AssetClass] = (AssetClass.CRYPTO,),
) -> int | None:
    """One millisecond past the newest imported trade, or ``None``.

    Both shapes of ``extra.ts`` are read: the epoch milliseconds this importer
    writes and the datetime string the legacy migration wrote (see
    :data:`_CURSOR_SQL`). ``+ 1`` so the boundary trade is not fetched again.

    ``None`` when no stored row carries a *readable* cursor, which covers
    "nothing imported yet", "imported by something that did not keep
    ``extra.ts``" and "``ts`` is there but is neither a number nor a
    timestamp". The last one is deliberately not salvaged: a number read out of
    unusable text would be a cursor near 1970 that the run would then report as
    if it meant something.
    """
    newest, _rows = _scan(conn, sources, asset_classes)
    return None if newest is None else newest + 1


def _midnight_millis(day: str) -> int:
    """``YYYY-MM-DD`` as the epoch milliseconds of its UTC midnight."""
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)


def _connect(ctx: Any) -> sqlite3.Connection:
    """The sync context's connection.

    ``ctx`` is typed loosely here and nowhere else: ``SourceCtx`` deliberately
    does not declare ``connect``, and narrowing the parameter of :meth:`fetch`
    instead would break the ``BrokerImporter`` protocol it has to satisfy.
    """
    connection: sqlite3.Connection = ctx.connect()
    return connection


@dataclass(repr=False)
class CoinmateImporter:
    """Trades (BUY, SELL and their fees) plus the CZK balance snapshot.

    **The cursor.** Coinmate pages by ``timestampFrom`` in milliseconds, and the
    ledger keeps every trade's ``createdTimestamp`` in ``extra.ts`` -- the
    legacy migration preserved it for exactly this. So a run resumes from
    ``max(extra.ts) + 1`` across *both* sources this importer owns: its own rows
    and the migrated ``legacy`` ones. Reading only its own would re-fetch
    years of history on the first real sync, and reading the date ``since``
    instead would start at a midnight and re-read whatever that day held.
    ``since`` is the fallback for a ledger with no cursor in it, converted to
    UTC midnight.

    The two sources do not write ``extra.ts`` the same way -- this importer
    writes milliseconds, the migration wrote the datetime string legacy
    ``crypto.date`` held -- so :data:`_CURSOR_SQL` reads both and treats
    anything it cannot read as no cursor at all. Getting that wrong is not a
    small error: a blanket ``CAST`` turns "2025-09-25 10:49:45.128000" into
    2025, which is a valid-looking cursor in January 1970.

    Two an ISIN sourceuences are deliberate and worth knowing. A pair added to the
    config *after* the first sync starts at the shared cursor, so its older
    trades are never asked for; and an explicit ``--since`` cannot reach further
    back than the cursor, because the stored ``extra.ts`` wins. Both want a
    re-import rather than a sync, and :data:`TIMESTAMP_FROM` in ``details``
    records the millisecond each run actually asked from, so a run that skipped
    history can be seen afterwards.

    **The migration overlap.** The cursor fix above is not sufficient on its
    own -- a fresh ``timestamp_from`` only stops a *future* run from re-asking
    for history it already has, and it is derived from ``extra.ts``, which the
    watermark used below (the newest ``date`` under :data:`LEGACY_SOURCE`) is
    not exactly the same thing as. So :data:`ALREADY_IN_LEDGER` is a second,
    independent guard, modeled on the other importers': any BUY/SELL
    Coinmate returns for a day the migration already reached is matched
    against what the ledger holds by ``(asset, date, quantity, amount)`` --
    the economics of the trade -- rather than by id, and dropped once per
    stored match. A FEE row is never matched, because the legacy database
    never recorded one; those rows are exactly what this bridge exists to let
    through.

    :attr:`details` follows the IBKR convention -- ``BrokerJob`` merges it into
    ``sync_runs.details``, which is how an import that quietly halved itself
    becomes visible. Each phase clears only its own keys: :meth:`fetch` rebinds
    the dict, :meth:`snapshots` drops :data:`NO_BALANCE` and
    :data:`ZERO_BALANCE` before it decides them again. Clearing everything in
    the snapshot phase would throw away what the fetch phase found in the same
    run; leaving the keys standing would let a wallet that was empty last
    Monday be reported empty on a healthy Tuesday, because one importer serves
    many runs. The dict is mutable state, which is why this dataclass is not
    frozen.
    """

    #: The credentials hang off ``config``; nothing here is worth printing
    #: at the cost of printing those.
    __repr__ = redacted_repr

    config: CoinmateConfig
    #: Injectable for tests; built from ``config`` on first use otherwise.
    client: CoinmateClient | None = None
    name: str = "coinmate"
    asset_class: AssetClass = AssetClass.CRYPTO
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.CRYPTO,)
    sources: tuple[str, ...] = ("coinmate", LEGACY_SOURCE)
    #: What the last :meth:`fetch` found worth reporting; see the class docstring.
    details: dict[str, Any] = field(default_factory=dict)

    def _client(self) -> CoinmateClient:
        """The signed client, built once.

        Raises:
            ValueError: a credential is missing. The message names the config
                section and never what it found, half a key included.
        """
        if self.client is None:
            client_id = self.config.client_id
            public_key = self.config.public_key
            private_key = self.config.private_key
            if not (client_id and public_key and private_key):
                raise ValueError(
                    "config.toml has no complete [coinmate] credentials; "
                    "cannot talk to the API"
                )
            self.client = CoinmateClient(
                client_id=client_id,
                public_key=public_key,
                private_key=private_key,
            )
        return self.client

    async def fetch(self, ctx: SourceCtx, since: str | None) -> list[LedgerRecord]:
        """Every trade after the stored cursor, for every configured pair.

        The records come back as the API gave them: they are not filtered
        against ``since``, because the millisecond cursor is the finer of the
        two limits and dropping rows the API deliberately returned would lose
        data only a re-import could bring back. Re-reading a boundary trade is
        free instead -- ``external_id`` is ``trade:``/``fee:`` prefixed, so a
        second run over the same history inserts nothing.
        """
        self.details = {}
        with closing(_connect(ctx)) as conn:
            newest, rows = _scan(conn, self.sources, self.cursor_classes)
            # Read before the API is asked for anything: what the ledger
            # already knows, so a trade the legacy migration carried over
            # under its own id can be recognised by its economics rather than
            # re-imported a second time under this importer's.
            known_assets = {
                asset.identifier: asset.id
                for asset in assets_repo.list_assets(conn, AssetClass.CRYPTO)
            }
            watermark = transactions_repo.last_date(
                conn, AssetClass.CRYPTO, (LEGACY_SOURCE,)
            )
            in_ledger = _trades_in_ledger(conn, watermark)

        timestamp_from = None if newest is None else newest + 1
        if timestamp_from is None and since is not None:
            timestamp_from = _midnight_millis(since)
            if rows:
                # Rows exist and not one of them carries the cursor, so this run
                # has silently dropped from a millisecond cursor to a date one
                # and will re-read that whole day until a cursor is written.
                self.details[CURSOR_FALLBACK] = since
                ctx.log.warning(
                    "coinmate found %d stored row(s) but no extra.ts to resume "
                    "from; falling back to %s",
                    rows,
                    since,
                )
        self.details[TIMESTAMP_FROM] = timestamp_from

        records: list[LedgerRecord] = []
        skipped: list[str] = []
        empty: list[str] = []
        for pair in self.config.pairs:
            items = await fetch_trade_history(
                self._client(),
                ctx.fetch,
                ctx.session,
                pair=pair,
                limits=ctx.limits,
                timestamp_from=timestamp_from,
                log=ctx.log,
            )
            parsed = parse_trade_history(items, pair)
            records.extend(parsed.records)
            skipped.extend(
                f"{pair}[{index}]: {reason}" for index, reason in parsed.skipped_rows
            )
            if not parsed.records:
                empty.append(pair)

        records, already_in_ledger = _drop_trades_in_ledger(
            records, known_assets=known_assets, watermark=watermark, in_ledger=in_ledger
        )

        self._report(
            ctx,
            empty=empty,
            skipped=skipped,
            already_in_ledger=already_in_ledger,
            watermark=watermark,
        )
        return records

    def _report(
        self,
        ctx: SourceCtx,
        *,
        empty: list[str],
        skipped: list[str],
        already_in_ledger: int,
        watermark: str | None,
    ) -> None:
        """Record the gaps in :attr:`details`, and say them in the log as well."""
        if already_in_ledger:
            self.details[ALREADY_IN_LEDGER] = already_in_ledger
            # No claim about *what* wrote those rows: the window is read
            # across every source, so some of them may be this importer's own
            # from an earlier run, and naming the migration here would be
            # wrong as often as it was right.
            ctx.log.info(
                "coinmate: %d trade(s) dated on or before %s are already in "
                "the ledger under a different id and were not imported a "
                "second time",
                already_in_ledger,
                watermark,
            )
        if empty:
            self.details[NO_RECORDS] = empty
            ctx.log.warning("coinmate returned no trades for: %s", ", ".join(empty))
        if skipped:
            self.details[SKIPPED_ROWS] = skipped
            ctx.log.warning(
                "coinmate dropped %d unreadable trade(s): %s",
                len(skipped),
                "; ".join(skipped),
            )

    async def snapshots(self, ctx: SourceCtx) -> list[PricePoint]:
        """The CZK wallet as one :class:`PricePoint` on the snapshot asset.

        A balance of zero is recorded, because an emptied wallet is a fact; a
        balance the payload does not mention at all is not one, so it writes
        nothing -- a 0.0 there would read as "emptied" from that day on. Both
        are said in the log.

        The two keys this phase owns are dropped first, so that what a previous
        run found cannot be reported as this run's finding.
        """
        self.details.pop(NO_BALANCE, None)
        self.details.pop(ZERO_BALANCE, None)
        balances = await fetch_balances(
            self._client(), ctx.fetch, ctx.session, limits=ctx.limits, log=ctx.log
        )
        balance = parse_balances(balances).get(SNAPSHOT_CURRENCY)
        if balance is None:
            self.details[NO_BALANCE] = SNAPSHOT_CURRENCY
            ctx.log.warning(
                "coinmate balances named no %s wallet; nothing was recorded, "
                "because a zero would read as an emptied account",
                SNAPSHOT_CURRENCY,
            )
            return []
        if balance == 0.0:
            self.details[ZERO_BALANCE] = SNAPSHOT_CURRENCY
            ctx.log.warning(
                "coinmate reports an empty %s wallet; recording it as 0.0",
                SNAPSHOT_CURRENCY,
            )

        asset_id = self._snapshot_asset_id(ctx)
        if asset_id is None:
            return []
        return [
            PricePoint(
                asset_id=asset_id,
                date=ctx.today,
                close=balance,
                currency=SNAPSHOT_CURRENCY,
                source=self.name,
            )
        ]

    def _snapshot_asset_id(self, ctx: SourceCtx) -> int | None:
        """The wallet asset's id, created on demand unless this is a dry run.

        A dry run writes nothing at all, so it only looks the asset up; before
        the first real run there is none, and nothing to hang a price on.
        """
        dry_run = bool(getattr(ctx, "dry_run", False))
        with closing(_connect(ctx)) as conn:
            if not dry_run:
                return assets_repo.get_or_create(conn, snapshot_asset())
            existing = next(
                (
                    asset
                    for asset in assets_repo.list_assets(conn, AssetClass.CRYPTO)
                    if asset.identifier == SNAPSHOT_IDENTIFIER
                ),
                None,
            )
        if existing is None:
            ctx.log.info(
                "coinmate dry run: %s does not exist yet and was not created",
                SNAPSHOT_IDENTIFIER,
            )
            return None
        return existing.id


def build(ctx: Any) -> CoinmateImporter:
    """The importer for this run, from the ``[coinmate]`` section of the config.

    Raises :class:`~yap.core.config.ConfigError` when the section is absent or
    half filled in.
    """
    config = getattr(ctx, "config", None)
    section = config.section("coinmate") if config is not None else {}
    settings = CoinmateConfig(
        client_id=optional_string(section, "client_id"),
        public_key=optional_string(section, "public_key"),
        private_key=optional_string(section, "private_key"),
        pairs=string_tuple(section, "pairs", DEFAULT_PAIRS),
    )
    if not (settings.client_id and settings.public_key and settings.private_key):
        raise ConfigError(
            "config.toml has no [coinmate] client_id/public_key/private_key; "
            "cannot run the coinmate job"
        )
    return CoinmateImporter(settings)
