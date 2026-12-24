"""Flex handshake: detect failure in the body, poll 1019, break on success."""

from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
import traceback
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from yap.core.config import Config
from yap_ext.ibkr.sync import (
    IbConfig,
    IbkrImporter,
    FIRST_POLL_DELAY,
    GET_STATEMENT_URL,
    MAX_RATE_LIMIT_RETRIES,
    POLL_BACKOFF,
    RATE_LIMIT_PAUSE,
    SEND_REQUEST_URL,
    SNIPPET_LIMIT,
    FlexError,
    fetch_statement,
    parse_send_request,
    parse_statement_error,
)
from yap.core.sources.http import HostLimits, HttpError
from yap.core.sync.context import SyncContext
from yap.core.sync.jobs_brokers import BrokerJob
from yap.core.sync.orchestrator import run_sync
from tests.core.fakes import FakeFetch, http_fixture, records_sleep

FATAL_BODY = (
    "<FlexStatementResponse><Status>Fail</Status><ErrorCode>1020</ErrorCode>"
    "<ErrorMessage>Invalid request.</ErrorMessage></FlexStatementResponse>"
)

#: Well-formed enough for the XML parser, a comma and all -- and still not a
#: statement. Anything Task 21 imported from this would be zero rows.
GATEWAY_HTML = (
    "<html><head><title>502 Bad Gateway</title></head>\n"
    "<body><h1>502 Bad Gateway</h1>\n"
    "<p>The upstream server, sorry, is unavailable.</p></body></html>"
)
#: The same page with a query-string fragment, as a proxy error page may carry.
UNPARSABLE_BODY = f"{GATEWAY_HTML}\n<!-- ?t=SUPERSECRETTOKEN&q=1234567890&v=3 -->"

#: A reference code that would forge a second log line if it were interpolated.
FORGED_REFERENCE = "1\nFAKE LOG LINE http://evil?t=x"

#: ``sync.job_timeout_seconds``; the whole handshake has to fit inside it.
JOB_TIMEOUT_SECONDS = 600
#: Every backoff step spent, plus each rate-limit pause and the step it repeats.
WORST_CASE_SECONDS = (
    FIRST_POLL_DELAY
    + sum(POLL_BACKOFF)
    + (MAX_RATE_LIMIT_RETRIES * (RATE_LIMIT_PAUSE + max(POLL_BACKOFF)))
)

#: A ``t=`` that was not scrubbed, i.e. a live token in a log line.
_UNREDACTED_TOKEN_PARAM = re.compile(r"\bt=(?!<redacted>)")


def test_parse_send_request_returns_the_reference_code() -> None:
    assert (
        parse_send_request(http_fixture("ibkr_send_request_success.xml"), token="")
        == "1234567890"
    )


def test_parse_send_request_raises_on_a_failure_body_despite_http_200() -> None:
    with pytest.raises(FlexError) as excinfo:
        parse_send_request(http_fixture("ibkr_send_request_fail_1018.xml"), token="")

    assert excinfo.value.code == "1018"
    assert "Too many requests" in str(excinfo.value)


def test_parse_send_request_raises_when_the_reference_code_is_missing() -> None:
    xml = "<FlexStatementResponse><Status>Success</Status></FlexStatementResponse>"

    with pytest.raises(FlexError, match="ReferenceCode"):
        parse_send_request(xml, token="")


def test_parse_statement_error_detects_the_in_progress_envelope() -> None:
    assert parse_statement_error(http_fixture("ibkr_get_statement_1019.xml")) == "1019"


def test_parse_statement_error_returns_none_for_the_actual_statement() -> None:
    assert parse_statement_error(http_fixture("ibkr_flex_statement.csv")) is None
    assert parse_statement_error("") is None


def test_fetch_statement_handshakes_and_returns_the_csv() -> None:
    statement = http_fixture("ibkr_flex_statement.csv")
    fetch = FakeFetch([http_fixture("ibkr_send_request_success.xml"), statement])
    sleep, slept = records_sleep()

    result = asyncio.run(
        fetch_statement(
            fetch, None, token="TKN", query_id="Q1", limits=HostLimits(), sleep=sleep
        )
    )

    assert result == statement
    assert fetch.calls[0][1] == SEND_REQUEST_URL
    assert fetch.calls[0][2]["params"] == {"t": "TKN", "q": "Q1", "v": "3"}
    assert fetch.calls[1][1] == GET_STATEMENT_URL
    assert fetch.calls[1][2]["params"] == {"t": "TKN", "q": "1234567890", "v": "3"}
    assert slept == [
        1
    ], "one second between SendRequest and GetStatement (1 req/s limit)"


def test_fetch_statement_polls_while_the_statement_is_generating() -> None:
    statement = http_fixture("ibkr_flex_statement.csv")
    fetch = FakeFetch(
        [
            http_fixture("ibkr_send_request_success.xml"),
            http_fixture("ibkr_get_statement_1019.xml"),
            http_fixture("ibkr_get_statement_1019.xml"),
            statement,
        ]
    )
    sleep, slept = records_sleep()

    result = asyncio.run(
        fetch_statement(
            fetch,
            None,
            token="TKN",
            query_id="Q1",
            limits=HostLimits(),
            sleep=sleep,
            poll_backoff=(2, 4, 8),
        )
    )

    assert result == statement
    assert slept == [1, 2, 4]
    assert len(fetch.calls) == 4, "must stop polling as soon as the statement arrives"


def test_fetch_statement_gives_up_after_the_backoff_is_exhausted() -> None:
    fetch = FakeFetch(
        [http_fixture("ibkr_send_request_success.xml")]
        + [http_fixture("ibkr_get_statement_1019.xml")] * 3
    )
    sleep, _ = records_sleep()

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
                poll_backoff=(1, 2),
            )
        )

    assert excinfo.value.code == "1019"


def test_fetch_statement_raises_immediately_on_a_non_transient_code() -> None:
    fetch = FakeFetch([http_fixture("ibkr_send_request_success.xml"), FATAL_BODY])
    sleep, _ = records_sleep()

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
            )
        )

    assert excinfo.value.code == "1020"


def test_a_rate_limited_poll_pauses_and_keeps_the_whole_polling_budget() -> None:
    """1018 is not 1019: the request never ran, so its backoff slot survives."""
    statement = http_fixture("ibkr_flex_statement.csv")
    fetch = FakeFetch(
        [
            http_fixture("ibkr_send_request_success.xml"),
            http_fixture("ibkr_send_request_fail_1018.xml"),
            http_fixture("ibkr_get_statement_1019.xml"),
            http_fixture("ibkr_get_statement_1019.xml"),
            http_fixture("ibkr_get_statement_1019.xml"),
            statement,
        ]
    )
    sleep, slept = records_sleep()

    result = asyncio.run(
        fetch_statement(
            fetch,
            None,
            token="TKN",
            query_id="Q1",
            limits=HostLimits(),
            sleep=sleep,
            poll_backoff=(2, 4),
        )
    )

    assert result == statement
    assert slept == [
        1,
        RATE_LIMIT_PAUSE,
        1,
        2,
        4,
    ], "the rate-limit pause is extra; the three 1019 polls still get 1, 2 and 4"


def test_fetch_statement_gives_up_when_the_rate_limit_never_clears() -> None:
    fetch = FakeFetch(
        [http_fixture("ibkr_send_request_success.xml")]
        + [http_fixture("ibkr_send_request_fail_1018.xml")]
        * (MAX_RATE_LIMIT_RETRIES + 1)
    )
    sleep, _ = records_sleep()

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
                poll_backoff=(2, 4),
            )
        )

    assert excinfo.value.code == "1018"


def test_a_date_range_is_sent_as_compact_fd_and_td_when_requested() -> None:
    fetch = FakeFetch(
        [
            http_fixture("ibkr_send_request_success.xml"),
            http_fixture("ibkr_flex_statement.csv"),
        ]
    )
    sleep, _ = records_sleep()

    asyncio.run(
        fetch_statement(
            fetch,
            None,
            token="TKN",
            query_id="Q1",
            limits=HostLimits(),
            sleep=sleep,
            date_range=("2025-09-11", "2026-09-10"),
        )
    )

    assert fetch.calls[0][2]["params"] == {
        "t": "TKN",
        "q": "Q1",
        "v": "3",
        "fd": "20250911",
        "td": "20260910",
    }
    assert fetch.calls[1][2]["params"] == {
        "t": "TKN",
        "q": "1234567890",
        "v": "3",
    }, "GetStatement addresses the reference code; the period was fixed by SendRequest"


def test_the_token_never_appears_in_an_error_message() -> None:
    fetch = FakeFetch([http_fixture("ibkr_send_request_fail_1018.xml")])
    sleep, _ = records_sleep()

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="SUPERSECRET",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
            )
        )

    assert "SUPERSECRET" not in str(excinfo.value)


@pytest.mark.parametrize(
    "bodies",
    [
        pytest.param(["ibkr_send_request_fail_1018.xml"], id="send-request-failed"),
        pytest.param(
            ["ibkr_send_request_success.xml"] + ["ibkr_get_statement_1019.xml"] * 3,
            id="never-ready",
        ),
        pytest.param(
            ["ibkr_send_request_success.xml"]
            + ["ibkr_send_request_fail_1018.xml"] * (MAX_RATE_LIMIT_RETRIES + 1),
            id="rate-limited",
        ),
        pytest.param(["ibkr_send_request_success.xml", FATAL_BODY], id="fatal-code"),
    ],
)
def test_the_token_leaks_into_neither_an_exception_nor_a_log_record(
    bodies: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """The token rides in every query string, so no message may quote one."""
    token = "SUPERSECRETTOKEN"  # noqa: S105 -- not a credential, a canary
    log = logging.getLogger("yap.test.ibkr")
    fetch = FakeFetch(
        [body if body.startswith("<") else http_fixture(body) for body in bodies]
    )
    sleep, _ = records_sleep()

    with caplog.at_level(logging.DEBUG, logger=log.name), pytest.raises(FlexError) as e:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token=token,
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
                poll_backoff=(1, 2),
                log=log,
            )
        )

    assert token not in str(e.value)
    assert token not in repr(e.value)
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert token not in logged
    assert not _UNREDACTED_TOKEN_PARAM.search(logged), "a live t= would carry the token"
    assert "http" not in logged, "URLs are never logged: the token is in the query"


#: Ways a gateway echoes the token back with no ``?`` in front of it, so that
#: ``HttpError``'s shape-based redaction cannot see any of them. Only a value
#: match can, which is why this client scrubs rather than trusting the shape.
ECHO_SHAPES: tuple[Callable[[str], str], ...] = (
    lambda token: f'{{"error":"bad token {token}"}}',
    lambda token: f"Invalid token t={token} rejected",
    lambda token: f"t={token}&q=1",
    lambda token: f"https://{token}@host/flex",
)


@pytest.mark.parametrize(
    "echo",
    ECHO_SHAPES,
    ids=["json-message", "bare-t-param", "query-fragment", "userinfo"],
)
@pytest.mark.parametrize(
    ("url", "queued_before"),
    [
        pytest.param(SEND_REQUEST_URL, [], id="send-request-502"),
        pytest.param(
            GET_STATEMENT_URL,
            ["ibkr_send_request_success.xml"],
            id="get-statement-502",
        ),
    ],
)
def test_an_http_failure_quotes_neither_the_token_nor_an_echo_of_it(
    url: str,
    queued_before: list[str],
    echo: Callable[[str], str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The leak matrix above covers the error-XML paths; a non-2xx has none.

    Three surfaces of one gateway failure are loaded: the query string of the
    URL, as a caller that inlined its params would hand it over; the request
    line echoed back inside the page, which is what a proxy does and what
    :data:`UNPARSABLE_BODY` already models on the 200 path; and an echo of the
    token in a shape no redaction can recognise by looking at it.
    """
    token = "SUPERSECRETTOKEN"  # noqa: S105 -- not a credential, a canary
    query = f"?t={token}&q=1234567890&v=3"
    failure = HttpError(
        f"{url}{query}", 502, f"{GATEWAY_HTML}\n<!-- GET {query} -->\n{echo(token)}"
    )
    log = logging.getLogger("yap.test.ibkr")
    fetch = FakeFetch([*(http_fixture(name) for name in queued_before), failure])
    sleep, _ = records_sleep()

    with caplog.at_level(logging.DEBUG, logger=log.name), pytest.raises(FlexError) as e:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token=token,
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
                log=log,
            )
        )

    rendered = "".join(traceback.format_exception(e.value))
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert token not in str(e.value)
    assert token not in repr(e.value)
    assert token not in rendered, "nor in the traceback, which is what gets logged"
    assert token not in logged
    assert not _UNREDACTED_TOKEN_PARAM.search(rendered)
    assert "502" in str(e.value), "the status is still worth saying"
    assert e.value.__cause__ is None
    assert e.value.__context__ is None, (
        "the HttpError holds the unscrubbed body; it must not be attached to "
        "the traceback at all, not merely suppressed"
    )


def test_a_token_straddling_the_snippet_cut_is_scrubbed_before_it_is_cut(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``_snippet`` cut first and replaced after, which halves a token.

    The same ordering bug the Coinmate scrubber had: a value match cannot fire
    on a prefix, so the near half of a token lying across the cut survived into
    both the debug line and, now that failures are re-said here, the exception.
    """
    token = "SUPERSECRETTOKEN"  # noqa: S105 -- not a credential, a canary
    half = token[: len(token) // 2]
    body = "x" * (SNIPPET_LIMIT - len(token) // 2) + token + " trailing"
    assert body.index(token) < SNIPPET_LIMIT < body.index(token) + len(token)
    log = logging.getLogger("yap.test.ibkr")
    fetch = FakeFetch([HttpError(SEND_REQUEST_URL, 502, body)])
    sleep, _ = records_sleep()

    with caplog.at_level(logging.DEBUG, logger=log.name), pytest.raises(FlexError) as e:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token=token,
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
                log=log,
            )
        )

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert half not in str(e.value), "half a token is still half a token"
    assert half not in logged


#: The live failure for a bad or expired token: HTTP 200, ``Status=Fail``, and
#: the token quoted back in ``ErrorMessage``. Both Flex endpoints answer 200, so
#: this -- not a non-2xx -- is the path a wrong credential actually takes.
FAIL_ENVELOPE_QUOTING_THE_TOKEN = (
    "<FlexStatementResponse><Status>Fail</Status><ErrorCode>1015</ErrorCode>"
    "<ErrorMessage>Token SUPERSECRETTOKEN is invalid or expired"
    "</ErrorMessage></FlexStatementResponse>"
)
#: An ``ErrorCode`` that is not a code at all: free text carrying a newline, so
#: that quoting it into a log line forges a second record, and a token with it.
FORGED_ERROR_CODE = "1\n2026-01-01 INFO forged t=SUPERSECRETTOKEN"


def test_a_failure_envelope_does_not_quote_the_token_it_was_given() -> None:
    """``parse_send_request`` is the one that echoes ``ErrorMessage``."""
    token = "SUPERSECRETTOKEN"  # noqa: S105 -- not a credential, a canary

    with pytest.raises(FlexError) as excinfo:
        parse_send_request(FAIL_ENVELOPE_QUOTING_THE_TOKEN, token=token)

    assert token not in str(excinfo.value)
    assert "invalid or expired" in str(excinfo.value), "the reason still survives"
    assert excinfo.value.code == "1015"


@pytest.mark.parametrize(
    "raw_code",
    [
        pytest.param(FORGED_ERROR_CODE, id="forged-log-line"),
        pytest.param("SUPERSECRETTOKEN", id="the-token-itself"),
        pytest.param("1015; DROP TABLE sync_runs", id="not-a-number"),
    ],
)
def test_an_error_code_that_is_not_a_number_is_refused_not_echoed(
    raw_code: str,
) -> None:
    """``code`` reaches the message and the run journal, exactly as the
    reference code does, and is guarded the same way."""
    token = "SUPERSECRETTOKEN"  # noqa: S105 -- not a credential, a canary
    envelope = (
        "<FlexStatementResponse><Status>Fail</Status>"
        f"<ErrorCode>{raw_code}</ErrorCode>"
        "<ErrorMessage>refused</ErrorMessage></FlexStatementResponse>"
    )

    with pytest.raises(FlexError) as excinfo:
        parse_send_request(envelope, token=token)

    assert token not in str(excinfo.value)
    assert "forged" not in str(excinfo.value)
    assert "DROP TABLE" not in str(excinfo.value)
    assert "\n" not in str(excinfo.value), "a newline would forge a log record"
    assert excinfo.value.code != raw_code, "an unusable code is not carried either"
    assert parse_statement_error(envelope) != raw_code


@pytest.mark.parametrize(
    "echo",
    [
        pytest.param("supersecret/token", id="lower-cased"),
        pytest.param("SUPERSECRET%2FTOKEN", id="percent-encoded"),
    ],
)
def test_the_snippet_scrubs_the_token_the_way_coinmate_does(echo: str) -> None:
    """Case-insensitive and percent-aware, not literal-only.

    Flex tokens are numeric today, so this is asymmetry rather than a live
    leak -- and that asymmetry is what produced the earlier ones.
    """
    token = "SUPERSECRET/TOKEN"  # noqa: S105 -- not a credential, a canary
    fetch = FakeFetch([HttpError(SEND_REQUEST_URL, 502, f"rejected {echo}")])
    sleep, _ = records_sleep()

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token=token,
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
            )
        )

    assert echo.lower() not in str(excinfo.value).lower()


def test_a_failure_envelope_keeps_the_token_out_of_the_sync_runs_row(
    core_db: Path, conn: sqlite3.Connection, config: Config
) -> None:
    """The whole path, to the row on disk where the token actually landed.

    ``FlexError`` -> ``IbkrImporter.fetch`` -> ``BrokerJob`` -> the
    orchestrator's failure record -> ``sync_runs.details``. Asserting on the
    exception alone would have missed that the message is persisted verbatim.
    """
    token = "SUPERSECRETTOKEN"  # noqa: S105 -- not a credential, a canary
    ctx = SyncContext(
        config=replace(config, sections={"ib": {"token": token, "query_id": "Q1"}}),
        db_path=core_db,
        session=None,
        limits=HostLimits(),
        today="2026-09-10",
        log=logging.getLogger("yap.test.ibkr"),
    )
    ctx.fetch = FakeFetch([FAIL_ENVELOPE_QUOTING_THE_TOKEN])
    job = BrokerJob(importer=IbkrImporter(config=IbConfig(token=token, query_id="Q1")))

    results = asyncio.run(run_sync(["ibkr"], ctx, factories={"ibkr": lambda _c: job}))

    assert [r.status for r in results] == ["failed"], "it failed loudly, as it must"
    status, details = conn.execute(
        "SELECT status, details FROM sync_runs WHERE job = 'ibkr'"
    ).fetchone()
    assert status == "failed"
    assert token not in details, "the token reached a row on disk"
    assert "invalid or expired" in details, "and the reason is still recorded"


def test_a_body_that_is_not_a_statement_is_an_error_not_a_statement() -> None:
    """An empty 200 must not be imported as a statement with no rows."""
    fetch = FakeFetch([http_fixture("ibkr_send_request_success.xml"), ""])
    sleep, _ = records_sleep()

    with pytest.raises(FlexError, match="not a statement"):
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
            )
        )


def test_an_html_error_page_is_not_a_statement() -> None:
    """A gateway error page carries commas too; it is still not a statement."""
    fetch = FakeFetch([http_fixture("ibkr_send_request_success.xml"), GATEWAY_HTML])
    sleep, _ = records_sleep()

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
            )
        )

    assert "not a statement" in str(excinfo.value)
    assert excinfo.value.code is None


def test_a_blank_statement_body_is_an_error() -> None:
    fetch = FakeFetch([http_fixture("ibkr_send_request_success.xml"), "  \n\t "])
    sleep, _ = records_sleep()

    with pytest.raises(FlexError, match="not a statement"):
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
            )
        )


def test_parse_send_request_refuses_a_reference_code_that_forges_log_lines() -> None:
    """The reference code reaches every log line, so it must be digits only."""
    xml = (
        "<FlexStatementResponse><Status>Success</Status>"
        f"<ReferenceCode>{FORGED_REFERENCE}</ReferenceCode></FlexStatementResponse>"
    )

    with pytest.raises(FlexError) as excinfo:
        parse_send_request(xml, token="")

    assert "FAKE LOG LINE" not in str(excinfo.value), "the forgery must not be echoed"
    assert "ReferenceCode" in str(excinfo.value)


def test_a_forged_reference_code_is_refused_before_anything_is_polled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log = logging.getLogger("yap.test.ibkr")
    xml = (
        "<FlexStatementResponse><Status>Success</Status>"
        f"<ReferenceCode>{FORGED_REFERENCE}</ReferenceCode></FlexStatementResponse>"
    )
    fetch = FakeFetch([xml])
    sleep, slept = records_sleep()

    with caplog.at_level(logging.DEBUG, logger=log.name), pytest.raises(FlexError):
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
                log=log,
            )
        )

    assert len(fetch.calls) == 1, "GetStatement is never reached"
    assert slept == []
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "FAKE LOG LINE" not in logged


def test_the_worst_case_run_stays_well_inside_the_job_timeout() -> None:
    """Both rate-limit pauses land on the longest poll, the priciest run there is."""
    fetch = FakeFetch(
        [http_fixture("ibkr_send_request_success.xml")]
        # Spend every backoff step but the last on 1019...
        + [http_fixture("ibkr_get_statement_1019.xml")] * 6
        # ...then be rate limited at the 30s step, twice, each time paying the
        # pause and the step again, and still never get the statement.
        + [http_fixture("ibkr_send_request_fail_1018.xml")]
        + [http_fixture("ibkr_get_statement_1019.xml")]
        + [http_fixture("ibkr_send_request_fail_1018.xml")]
        + [http_fixture("ibkr_get_statement_1019.xml")] * 2
    )
    sleep, slept = records_sleep()

    with pytest.raises(FlexError) as excinfo:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token="TKN",
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
            )
        )

    assert excinfo.value.code == "1019"
    assert sum(slept) == WORST_CASE_SECONDS == 182
    assert (
        WORST_CASE_SECONDS < JOB_TIMEOUT_SECONDS
    ), "an ibkr run that is rate limited must fail loudly, not hit the job timeout"


@pytest.mark.parametrize(
    "bodies",
    [
        pytest.param([UNPARSABLE_BODY], id="send-request"),
        pytest.param(
            ["ibkr_send_request_success.xml", UNPARSABLE_BODY], id="get-statement"
        ),
    ],
)
def test_an_unparsable_body_is_logged_once_scrubbed_and_never_raised(
    bodies: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """A malformed response stays diagnosable without leaking the query string."""
    token = "SUPERSECRETTOKEN"  # noqa: S105 -- not a credential, a canary
    log = logging.getLogger("yap.test.ibkr")
    fetch = FakeFetch(
        [body if body.startswith("<") else http_fixture(body) for body in bodies]
    )
    sleep, _ = records_sleep()

    with caplog.at_level(logging.DEBUG, logger=log.name), pytest.raises(FlexError) as e:
        asyncio.run(
            fetch_statement(
                fetch,
                None,
                token=token,
                query_id="Q1",
                limits=HostLimits(),
                sleep=sleep,
                log=log,
            )
        )

    snippets = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and "could not be parsed" in record.getMessage()
    ]
    assert len(snippets) == 1
    snippet = snippets[0]
    assert "Bad Gateway" in snippet, "the body is what makes this diagnosable"
    assert token not in snippet and token not in str(e.value)
    assert not _UNREDACTED_TOKEN_PARAM.search(snippet)
    assert "\n" not in snippet, "one line, so it cannot forge a second log record"
    assert len(snippet.split(": ", 1)[1]) <= SNIPPET_LIMIT
