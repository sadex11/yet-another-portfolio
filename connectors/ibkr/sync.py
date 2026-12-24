"""Interactive Brokers Flex Web Service: the statement handshake and importer.

Two halves. :func:`fetch_statement` runs the two-step handshake below;
:class:`IbkrImporter` hands the body it returns to the pure CSV parsers and
answers the ``BrokerImporter`` protocol with the resulting ledger records.

``SendRequest`` returns a reference code; ``GetStatement`` returns the report
for that code -- or, while the report is still being generated, an error
envelope with code 1019. Both endpoints answer **HTTP 200 even when they
fail** (verified 2026-09-10 against an invalid token), so success has to be
read out of the XML body, never out of the status line.

Rate limits are one request per second and ten per minute, so the ``ibkr``
host budget is a single slot and there is a deliberate pause before the first
``GetStatement``. The two transient codes are not the same event and are not
handled the same way: 1019 means the statement is still being generated, so
the next backoff step is spent on it; 1018 means the request was refused
outright, so the run waits out the rate-limit window and retries *without*
spending any of the generation budget. A run may afford
:data:`MAX_RATE_LIMIT_RETRIES` such pauses in total, not in a row.

Nothing that is not a statement is ever returned as one: a 200 carrying an
empty body or a gateway error page raises, because an import of zero rows is
indistinguishable from an account with no activity.

The token is a credential and travels in the query string of every call, so no
message, log line or exception here ever quotes a URL, a query string or the
token itself -- an operation name and the (digits-only, hence unforgeable)
reference code are enough to say what failed. A body that cannot be parsed is
logged once, at debug, as a single scrubbed 200-character line, so a malformed
response stays diagnosable without becoming a leak.

Fixed here relative to ``structure/utils/ext/ib.py``: the retry loop never
broke on success, the connector was closed after the first attempt, TLS
verification was off, ``resp.text[:200]`` sliced a coroutine, and 1019 was not
handled at all.
"""

from __future__ import annotations

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from yap.core.config import ConfigError, optional_string, redacted_repr, scrub_secrets
from yap.core.models import (
    AssetClass,
    LedgerRecord,
    TxType,
    normalize_amount,
    normalize_quantity,
)
from yap.core.parsers.common import ParseResult
from .parser import (
    CASH_COLUMNS,
    TRADE_COLUMNS,
    parse_flex_cash_transactions,
    parse_flex_trades,
    section_present,
)
from yap.core.repositories import assets as assets_repo
from yap.core.repositories import transactions as transactions_repo
from yap.core.sources.base import Fetch, SourceCtx
from yap.core.sources.http import HostLimits

FLEX_BASE = "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService"
SEND_REQUEST_URL = f"{FLEX_BASE}/SendRequest"
GET_STATEMENT_URL = f"{FLEX_BASE}/GetStatement"

#: Flex protocol version. v3 takes the reporting period from the saved query.
API_VERSION = "3"
#: Key into :class:`HostLimits`; the IBKR budget is a single slot.
HOST_KEY = "ibkr"

#: Too many requests for this token (1/s, 10/min). The request never ran.
ERROR_RATE_LIMITED = "1018"
#: The statement is still being generated; poll again.
ERROR_IN_PROGRESS = "1019"

#: Seconds to wait before each retry of ``GetStatement``.
POLL_BACKOFF: tuple[float, ...] = (1, 2, 4, 8, 16, 30)
#: The API allows one request per second.
FIRST_POLL_DELAY = 1.0
#: Half the rate-limit window. Two pauses on the longest poll is the worst case
#: this client can cost (182s with the defaults), comfortably inside the job
#: timeout: a rate-limited run must fail loudly, not be killed by the timeout.
RATE_LIMIT_PAUSE = 30.0
#: How many 1018s in a run may push the poll schedule back before giving up.
MAX_RATE_LIMIT_RETRIES = 2
#: Characters of an unreadable body kept for the debug log.
SNIPPET_LIMIT = 200
#: What is recorded in place of an ``ErrorCode`` that is not a number.
UNREADABLE_CODE = "unreadable"

_ENVELOPE_TAG = "FlexStatementResponse"
#: A reference code is digits. It reaches every log line and error message, so
#: anything else is refused rather than quoted: a value carrying a newline would
#: otherwise forge log records.
_REFERENCE_CODE = re.compile(r"\d{1,32}")
#: The token as it appears in a query string echoed back by an error page.
_TOKEN_PARAM = re.compile(r"\bt=[^&\s\"'<>]*", re.IGNORECASE)


class FlexError(RuntimeError):
    """A Flex failure. ``code`` is the numeric ``ErrorCode`` when there was one."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        self.code = code
        super().__init__(message)


def _safe_code(raw: str | None) -> str | None:
    """The numeric ``ErrorCode``, :data:`UNREADABLE_CODE`, or ``None``.

    The code is interpolated into messages and stored in the run journal, so it
    is guarded exactly as the reference code is: it is free text the service
    chose, and one carrying a newline forges a second log record while one
    carrying the token persists it. ``'1\\n2026-01-01 INFO forged t=…'`` is not
    a hypothetical shape -- it is what a header-injection attempt looks like.
    """
    code = (raw or "").strip()
    if not code:
        return None
    return code if _REFERENCE_CODE.fullmatch(code) else UNREADABLE_CODE


def _root(text: str) -> ET.Element | None:
    """The response envelope, or ``None`` when ``text`` is not one."""
    stripped = text.lstrip()
    if not stripped.startswith("<"):
        return None
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError:
        return None
    return root if root.tag == _ENVELOPE_TAG else None


def parse_send_request(xml_text: str, *, token: str) -> str:
    """Return the reference code, or raise :class:`FlexError` with the code.

    ``token`` is required rather than defaulted. This function interpolates the
    service's own ``ErrorMessage``, and for the single most likely failure --
    a bad or expired token, which arrives as ``HTTP 200`` with ``Status=Fail``
    because both endpoints answer 200 -- that message quotes the token back.
    From here it travels ``FlexError`` -> ``IbkrImporter.fetch`` -> the broker
    job's warning -> the orchestrator's failure record -> a ``sync_runs.details``
    row on disk. There is no caller for whom the scrubbing is optional, so
    there is no default to forget.
    """
    root = _root(xml_text)
    if root is None:
        raise FlexError("SendRequest returned a body that is not a Flex envelope")
    status = (root.findtext("Status") or "").strip()
    if status != "Success":
        code = _safe_code(root.findtext("ErrorCode"))
        message = _snippet(root.findtext("ErrorMessage") or "", token)
        raise FlexError(
            # Every one of these three is free text the service chose, so every
            # one is scrubbed or validated before it is quoted.
            f"SendRequest failed (Status={_snippet(status, token) or 'missing'}, "
            f"ErrorCode={code or 'unknown'}): {message or 'no ErrorMessage'}",
            code=code,
        )
    reference = (root.findtext("ReferenceCode") or "").strip()
    if not reference:
        raise FlexError("SendRequest succeeded but returned no ReferenceCode")
    if not _REFERENCE_CODE.fullmatch(reference):
        # Deliberately not echoed: the value is what is being distrusted.
        raise FlexError("SendRequest returned a ReferenceCode that is not a number")
    return reference


def parse_statement_error(text: str) -> str | None:
    """``None`` when ``text`` is the statement itself; the error code otherwise."""
    root = _root(text)
    if root is None:
        return None
    if (root.findtext("Status") or "").strip() == "Success":
        return None
    return _safe_code(root.findtext("ErrorCode")) or "unknown"


def _is_statement(text: str) -> bool:
    """Whether ``text`` can plausibly be a Flex statement.

    A statement is CSV: never blank, always comma-separated, and never markup.
    Returning an empty body or a gateway error page as "the statement" would
    import zero rows and read as an account with no activity -- exactly the
    silent failure this client exists to prevent.
    """
    stripped = text.strip()
    return bool(stripped) and "," in stripped and not stripped.startswith("<")


def _snippet(text: str, token: str) -> str:
    """One redacted line of ``text``, for a debug log or a failure message.

    The value match is :func:`~yap.core.config.scrub_secrets`, the same
    one the Coinmate client uses: case-insensitive and aware of the encodings a
    credential comes home in. Flex tokens are numeric today, so the difference
    is not a live leak here -- but a scrubber per broker is how the shapes came
    to disagree, and that disagreement is what the earlier leaks were made of.

    The scrubbing runs on the whole text and the cut comes last. Cutting first
    would leave the near half of a token lying across it, and no value match
    can fire on a prefix -- half a token is still half a token.
    """
    flat = scrub_secrets(" ".join(text.split()), (token,))
    return _TOKEN_PARAM.sub("t=<redacted>", flat)[:SNIPPET_LIMIT]


def _request_failed(operation: str, exc: BaseException, token: str) -> str:
    """What to say about a call that never came back with a body.

    ``HttpError`` redacts its own message by *shape* -- a query string, a
    ``//user:password@`` -- and a body is free to echo the token in neither
    shape: ``{"error":"bad token …"}`` has no ``?`` in front of it. Only a
    match on the value catches that, and this client is the one place that
    knows the value, so it re-says the failure in its own words rather than
    letting the original out.
    """
    status = getattr(exc, "status", None)
    detail = _snippet(str(getattr(exc, "body", "") or exc), token)
    where = f"HTTP {status}" if status is not None else type(exc).__name__
    return f"flex {operation} failed ({where}): {detail or 'no detail'}"


def _compact(day: str) -> str:
    """``YYYY-MM-DD`` as the ``YYYYMMDD`` the Flex service wants."""
    return day.replace("-", "")


async def fetch_statement(
    fetch: Fetch,
    session: Any,
    *,
    token: str,
    query_id: str,
    limits: HostLimits,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    poll_backoff: Sequence[float] = POLL_BACKOFF,
    log: logging.Logger | None = None,
    date_range: tuple[str, str] | None = None,
) -> str:
    """Run the handshake and return the statement body.

    ``date_range`` is only for a saved query with a *custom* period; a query
    with a fixed period (the documented setup, "Last 365 Calendar Days")
    rejects ``fd``/``td``, so it is off by default.

    Raises :class:`FlexError` on any Flex-level failure, the exhaustion of
    ``poll_backoff`` included -- an unavailable statement is never returned as
    an empty one.
    """
    logger = log or logging.getLogger("yap.ibkr")
    params: dict[str, str] = {"t": token, "q": query_id, "v": API_VERSION}
    if date_range is not None:
        params["fd"] = _compact(date_range[0])
        params["td"] = _compact(date_range[1])

    async with limits.sem(HOST_KEY):
        failure: str | None = None
        sent = ""
        try:
            sent = await fetch(session, "GET", SEND_REQUEST_URL, params=params)
        except Exception as exc:
            failure = _request_failed("SendRequest", exc, token)
        if failure is not None:
            # Raised after the ``except`` block has been left, not inside it
            # with ``from None``: suppressing the context still leaves the
            # original hanging off ``__context__``, and that object holds the
            # body unscrubbed. Out here nothing is attached to this one at all.
            raise FlexError(failure)

        if _root(sent) is None:
            # Logged, never raised: a malformed body has to stay diagnosable,
            # and a debug line is the one place it can be shown scrubbed.
            logger.debug(
                "flex SendRequest body could not be parsed: %s", _snippet(sent, token)
            )
        reference = parse_send_request(sent, token=token)
        logger.debug("flex reference code %s obtained", reference)

        schedule = deque([FIRST_POLL_DELAY, *poll_backoff])
        rate_limited = 0
        attempts = 0
        last_code = ERROR_IN_PROGRESS

        while schedule:
            delay = schedule.popleft()
            await sleep(delay)
            attempts += 1
            body = ""
            try:
                body = await fetch(
                    session,
                    "GET",
                    GET_STATEMENT_URL,
                    params={"t": token, "q": reference, "v": API_VERSION},
                )
            except Exception as exc:
                failure = _request_failed("GetStatement", exc, token)
            if failure is not None:
                raise FlexError(failure)

            code = parse_statement_error(body)
            if code is None:
                if not _is_statement(body):
                    logger.debug(
                        "flex GetStatement body could not be parsed: %s",
                        _snippet(body, token),
                    )
                    raise FlexError(
                        "GetStatement returned a body that is not a statement"
                    )
                return body

            last_code = code
            if code == ERROR_IN_PROGRESS:
                logger.info(
                    "flex statement %s not ready (ErrorCode %s); polling again",
                    reference,
                    code,
                )
                continue
            if code == ERROR_RATE_LIMITED:
                rate_limited += 1
                if rate_limited > MAX_RATE_LIMIT_RETRIES:
                    raise FlexError(
                        f"flex rate limit (ErrorCode {code}) did not clear for "
                        f"statement {reference} after {MAX_RATE_LIMIT_RETRIES} pauses",
                        code=code,
                    )
                logger.warning(
                    "flex rate limited (ErrorCode %s); pausing %.0fs before retrying "
                    "statement %s",
                    code,
                    RATE_LIMIT_PAUSE,
                    reference,
                )
                # The request was refused, not answered: give its slot back so a
                # rate limit cannot eat the statement-generation budget, and put
                # the pause in front of it.
                schedule.appendleft(delay)
                schedule.appendleft(RATE_LIMIT_PAUSE)
                continue
            raise FlexError(
                f"GetStatement for {reference} failed with ErrorCode {code}", code=code
            )

    raise FlexError(
        f"flex statement {reference} still unavailable after "
        f"{attempts} attempts (last ErrorCode {last_code})",
        code=last_code,
    )


#: ``(fetch, session, **kwargs) -> statement body``; :func:`fetch_statement`.
StatementFn = Callable[..., Awaitable[str]]

#: ``details`` key: sections the saved query does carry but which held no row.
NO_RECORDS = "no_records"
#: ``details`` key: sections the saved query does not carry at all.
MISSING_SECTIONS = "missing_sections"
#: ``details`` key: columns a present section does not carry.
MISSING_COLUMNS = "missing_columns"
#: ``details`` key: rows that were trades or tracked cash and could not be read.
SKIPPED_ROWS = "skipped_rows"
#: ``details`` key: BUY/SELL trades the ledger already holds under the legacy
#: migration (or an earlier run of this importer), suppressed here because
#: ``(source, external_id)`` cannot see that they are the same fill. Named for
#: what it counts rather than for the migration that motivated it, exactly as
#: the same attribute on other importers and ``CoinmateImporter``'s are.
ALREADY_IN_LEDGER = "already_in_ledger"

#: ``transactions.source`` written by ``migrate_legacy`` for everything it
#: carries over, the ``etf``/``stocks`` holdings included. Spelled out rather
#: than imported: a source adapter has no business depending on the one-shot
#: migration module. Naming it in :attr:`IbkrImporter.sources` is what lets
#: the incremental cursor (``BrokerJob.cursor``) see the migrated fills as this
#: importer's own history, on a freshly migrated database, rather than falling
#: back to 365 days of full re-import.
LEGACY_SOURCE = "legacy"

#: IBKR's own row ids, per section. Neither is in the parser's required columns
#: -- a statement reads without them -- but each is the only stable
#: ``external_id`` its section has, so they are checked for separately.
TRADE_ID_COLUMN = "TradeID"
TRANSACTION_ID_COLUMN = "TransactionID"

_SECTION_TRADES = "trades"
_SECTION_CASH = "cash_transactions"

#: Only a BUY or SELL is ever matched against the legacy migration: it never
#: wrote a dividend or a fee for ``etf``/``stocks``, only the fills themselves
#: (``_holdings`` in ``migrate_legacy``), so a Cash Transactions row can never
#: collide with one and always survives this untouched.
_MATCHED_TYPES = frozenset({TxType.BUY, TxType.SELL})
#: Money is compared in whole cents: two floats that print alike can still
#: differ in their last bit.
_CENTS = 100
#: One stored trade reduced to what an IBKR id and a legacy id can still be
#: compared on: which asset, which day, which side, how many units, how much.
TradeKey = tuple[int, str, str, int, int]


def _cents(amount: Any) -> int:
    """``amount`` in whole cents, so two trades compare by money not by bits."""
    return int(round(float(amount) * _CENTS))


def _trades_in_ledger(
    conn: Any, asset_class: AssetClass, watermark: str | None
) -> Counter[TradeKey]:
    """Every BUY/SELL the ledger holds for ``asset_class`` up to ``watermark``.

    Modeled on the other importers' ledger check and
    ``CoinmateImporter._trades_in_ledger``: a :class:`~collections.Counter`,
    not a set, so two genuinely different fills that happen to agree on every
    one of these fields cannot make each other disappear. Read across every
    source, not only :data:`LEGACY_SOURCE`, so a fill this importer wrote on an
    earlier run sits in the overlap window too and is not re-suppressed as if
    the ledger silently dropped it a second time.
    """
    if watermark is None:
        return Counter()
    frame = transactions_repo.fetch(
        conn, asset_class, types=list(_MATCHED_TYPES), until=watermark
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
    economics of the fill, which is all an IBKR ``TradeID`` and a legacy id can
    ever be compared on. A dividend or a fee is never in :data:`_MATCHED_TYPES`,
    so it always survives this untouched.

    ``record.quantity``/``record.amount`` are normalised to the sign
    convention the ledger stores before comparing: at this point in
    :meth:`IbkrImporter.fetch` a record has not yet been through
    ``ledger.upsert_records``, which is what applies that convention on the
    way in, while the rows read out of ``transactions`` already carry it.

    ``in_ledger`` is consumed, so this runs once per :meth:`IbkrImporter.fetch`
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


def _connect(ctx: Any) -> Any:
    """``ctx.connect()``, or a clear error when the context has no database.

    ``ctx`` is typed loosely here, as it is in ``CoinmateImporter._connect``:
    ``SourceCtx`` deliberately does not declare ``connect``, and narrowing the
    parameter of :meth:`IbkrImporter.fetch` instead would break the
    ``BrokerImporter`` protocol it has to satisfy.
    """
    connect = getattr(ctx, "connect", None)
    if not callable(connect):
        raise ValueError(
            "the ibkr importer needs a context with a database connection; "
            "none was provided"
        )
    return connect()


@dataclass(frozen=True, slots=True, repr=False)
class IbConfig:
    """Interactive Brokers Flex Web Service credentials."""

    __repr__ = redacted_repr

    token: str | None = None
    query_id: str | None = None
    symbol_map: Mapping[str, str] = field(default_factory=dict)


@dataclass(repr=False)
class IbkrImporter:
    """Trades and cash transactions from one Flex statement.

    ``cursor_classes`` lists both ETF and stock because a single Flex query
    covers both, so the incremental cursor has to consider the later of the
    two.

    :attr:`details` is rewritten by every :meth:`fetch` and holds what the run
    should say out loud but must not raise over: sections the query does not
    carry, a section carrying no id column of its own, sections that came back
    empty, and rows the parsers had to drop. ``BrokerJob`` merges it into
    ``sync_runs.details``, in the spirit of the price job's ``no_points`` and
    the FX job's ``no_rates`` -- an empty or halved import that nobody can see
    is indistinguishable from an account with no activity. The dict is mutable
    state on the importer, which is why this dataclass is not frozen
    (``BrokerImporter`` declares mutable members too).

    ``asset_class`` is what the records actually get, not a label beside them:
    an asset's identity is ``(class, identifier)``, so a declared class that
    disagreed with the one the parsers write would register a second asset for
    the same holding. It defaults to ETF because that is what this account
    holds and what the parsers already defaulted to; ``cursor_classes`` still
    covers stock as well, so a stock row cannot fall outside the cursor.

    **The migration overlap.** ``migrate_legacy`` carried the old ``etf`` and
    ``stocks`` tables over as ``source = "legacy"``; this importer writes
    ``source = "ibkr"``. Naming :data:`LEGACY_SOURCE` in :attr:`sources` lets
    ``BrokerJob``'s incremental cursor see the migrated fills as this
    importer's own history rather than falling back to 365 days of full
    re-import, but that alone is not sufficient: it only stops a *future* run
    from re-asking the Flex query for a *day* it already has, and IBKR's saved
    query answers with a fixed period regardless. So :data:`ALREADY_IN_LEDGER`
    is a second, independent guard, modeled on the other importers' and
    ``CoinmateImporter``'s: any BUY/SELL dated at or before the newest migrated
    fill is matched against what the ledger holds by ``(asset, date, quantity,
    amount)`` -- the economics of the fill -- rather than by id, and dropped
    once per stored match. A dividend or a fee is never matched, because the
    migration never wrote one for these two tables.
    """

    #: The credentials hang off ``config``; nothing here is worth printing
    #: at the cost of printing those.
    __repr__ = redacted_repr

    config: IbConfig
    name: str = "ibkr"
    asset_class: AssetClass = AssetClass.ETF
    cursor_classes: tuple[AssetClass, ...] = (AssetClass.ETF, AssetClass.STOCK)
    #: ``LEGACY_SOURCE`` is here on purpose; see its own docstring above.
    sources: tuple[str, ...] = ("ibkr", LEGACY_SOURCE)
    #: Only for a saved query with a custom period; see :func:`fetch_statement`.
    date_range: bool = False
    statement_fn: StatementFn = field(default=fetch_statement)
    #: What the last :meth:`fetch` found worth reporting; see the class docstring.
    details: dict[str, Any] = field(default_factory=dict)

    async def fetch(self, ctx: SourceCtx, since: str | None) -> list[LedgerRecord]:
        """Return every record in the statement dated ``since`` or later.

        Raises:
            FlexError: the statement carries no trades section at all. That is
                a saved query missing a section, not a quiet period, and
                returning nothing would read as "no activity" and stop tracking
                a live account. The message names the section and nothing else:
                the token must never reach a log line or ``sync_runs.details``.
        """
        self.details = {}
        # Read before the statement is fetched, so a context with no database
        # fails before a request goes out: what the ledger already knows for
        # this one asset class, so a fill the legacy migration carried over
        # under its own id can be recognised by its economics rather than
        # re-imported a second time under an IBKR ``TradeID``.
        conn = _connect(ctx)
        try:
            known_assets = {
                asset.identifier: asset.id
                for asset in assets_repo.list_assets(conn, self.asset_class)
            }
            watermark = transactions_repo.last_date(
                conn, self.asset_class, (LEGACY_SOURCE,)
            )
            in_ledger = _trades_in_ledger(conn, self.asset_class, watermark)
        finally:
            conn.close()

        window = (since, ctx.today) if (self.date_range and since) else None
        body = await self.statement_fn(
            ctx.fetch,
            ctx.session,
            token=self.config.token,
            query_id=self.config.query_id,
            limits=ctx.limits,
            log=ctx.log,
            date_range=window,
        )

        if not section_present(body, TRADE_COLUMNS):
            raise FlexError(
                "the Flex statement has no Trades section; add it to the saved "
                "query (with TradeID, ISIN and AssetClass) and re-run"
            )

        symbol_map = self.config.symbol_map
        trades = parse_flex_trades(body, symbol_map, asset_class=self.asset_class)
        has_cash = section_present(body, CASH_COLUMNS)
        cash = (
            parse_flex_cash_transactions(
                body, symbol_map=symbol_map, asset_class=self.asset_class
            )
            if has_cash
            else ParseResult[LedgerRecord](records=[])
        )
        # LedgerRecord carries no source; ledger.upsert_records stamps every
        # row with ``self.name`` once, which is what ``sources`` then matches.
        records = [*trades.records, *cash.records]
        records, already_in_ledger = _drop_trades_in_ledger(
            records, known_assets=known_assets, watermark=watermark, in_ledger=in_ledger
        )

        self._report(
            ctx,
            trades=trades,
            cash=cash,
            has_cash=has_cash,
            # The id columns, not the sections: a header without one still
            # parses. A section the query does not carry at all is reported as
            # a missing section, so its columns are not named a second time.
            missing_columns=[
                column
                for column, columns, present in (
                    (TRADE_ID_COLUMN, TRADE_COLUMNS, True),
                    (TRANSACTION_ID_COLUMN, CASH_COLUMNS, has_cash),
                )
                if present and not section_present(body, (*columns, column))
            ],
            already_in_ledger=already_in_ledger,
            watermark=watermark,
        )

        if since:
            records = [record for record in records if record.date >= since]
        return records

    def _report(
        self,
        ctx: SourceCtx,
        *,
        trades: ParseResult[LedgerRecord],
        cash: ParseResult[LedgerRecord],
        has_cash: bool,
        missing_columns: list[str],
        already_in_ledger: int,
        watermark: str | None,
    ) -> None:
        """Fill :attr:`details` with the gaps, and say them in the log as well."""
        if already_in_ledger:
            self.details[ALREADY_IN_LEDGER] = already_in_ledger
            # No claim about *what* wrote those rows: the window is read
            # across every source, so some of them may be this importer's own
            # from an earlier run, and naming the migration here would be
            # wrong as often as it was right.
            ctx.log.info(
                "ibkr: %d fill(s) dated on or before %s are already in the "
                "ledger under a different id and were not imported a second "
                "time",
                already_in_ledger,
                watermark,
            )
        if missing_columns:
            # Without its id column a row is keyed by a fingerprint of its own
            # values, and two rows that agree on every value fingerprint alike:
            # two partial fills of one order, or a withholding tax charged
            # twice in a day. The second is then dropped as a duplicate and the
            # data is gone with nothing recorded. Reported rather than raised --
            # the fallback is a deliberate bridge until the saved query is
            # edited, and failing here would import nothing at all.
            self.details[MISSING_COLUMNS] = missing_columns
            ctx.log.warning(
                "ibkr statement carries no %s column; add it to the saved Flex "
                "query. Until then those rows are keyed by a fingerprint of "
                "their values, and two rows alike in every value collapse into "
                "one",
                " or ".join(missing_columns),
            )

        if not has_cash:
            self.details[MISSING_SECTIONS] = [_SECTION_CASH]
            ctx.log.warning(
                "ibkr statement has no Cash Transactions section; dividends and "
                "withholding tax are not being imported"
            )

        empty = [
            section
            for section, result, present in (
                (_SECTION_TRADES, trades, True),
                (_SECTION_CASH, cash, has_cash),
            )
            if present and not result.records
        ]
        if empty:
            self.details[NO_RECORDS] = empty
            ctx.log.warning("ibkr statement had no rows in: %s", ", ".join(empty))

        skipped = [
            f"{section}[{index}]: {reason}"
            for section, result in ((_SECTION_TRADES, trades), (_SECTION_CASH, cash))
            for index, reason in result.skipped_rows
        ]
        if skipped:
            self.details[SKIPPED_ROWS] = skipped
            ctx.log.warning(
                "ibkr dropped %d unreadable row(s): %s",
                len(skipped),
                "; ".join(skipped),
            )


def build(ctx: Any) -> IbkrImporter:
    """The importer for this run, from the ``[ib]`` section of the config.

    Raises :class:`~yap.core.config.ConfigError` when the section is absent or
    half filled in.
    """
    config = getattr(ctx, "config", None)
    section = config.section("ib") if config is not None else {}
    settings = IbConfig(
        token=optional_string(section, "token"),
        query_id=optional_string(section, "query_id"),
        symbol_map=config.symbol_map("ib") if config is not None else {},
    )
    if not settings.token or not settings.query_id:
        raise ConfigError(
            "config.toml has no [ib] token/query_id; cannot run the ibkr job"
        )
    return IbkrImporter(settings)
