"""Retry policy, per-host throttling and TLS-on session construction."""

import asyncio

import aiohttp
import pytest

from yap.core.sources.http import (
    DEFAULT_UA,
    MESSAGE_BODY_LIMIT,
    HostLimits,
    HttpError,
    fetch_with_retry,
    make_session,
    redact_url,
)
from yap.core.sync.orchestrator import safe_reason
from tests.core.fakes import FakeResponse, FakeSession, records_sleep


def test_returns_body_on_first_success() -> None:
    session = FakeSession([FakeResponse(200, "ok")])
    sleep, slept = records_sleep()

    body = asyncio.run(
        fetch_with_retry(
            session, "GET", "https://x.test/a", params={"q": "1"}, sleep=sleep
        )
    )

    assert body == "ok"
    assert slept == []
    assert session.calls == [("GET", "https://x.test/a", {"params": {"q": "1"}})]


def test_retries_retryable_status_then_succeeds_and_stops() -> None:
    session = FakeSession(
        [FakeResponse(503, "down"), FakeResponse(200, "ok"), FakeResponse(200, "never")]
    )
    sleep, slept = records_sleep()

    body = asyncio.run(
        fetch_with_retry(session, "GET", "https://x.test/a", sleep=sleep)
    )

    assert body == "ok"
    assert slept == [1]
    assert len(session.calls) == 2, "must break out of the retry loop on success"


def test_gives_up_after_retries_and_bounds_the_message_not_the_body() -> None:
    session = FakeSession([FakeResponse(500, "e" * 500) for _ in range(3)])
    sleep, slept = records_sleep()

    with pytest.raises(HttpError) as excinfo:
        asyncio.run(fetch_with_retry(session, "GET", "https://x.test/a", sleep=sleep))

    assert excinfo.value.status == 500
    assert excinfo.value.body == "e" * 500, "whole, so a caller can still scrub it"
    assert len(str(excinfo.value)) < 500, "the message is what stays bounded"
    assert MESSAGE_BODY_LIMIT * "e" in str(excinfo.value)
    assert slept == [1, 2]


def test_a_secret_straddling_the_message_cut_survives_whole_on_the_body() -> None:
    """Truncating ``body`` first would hand callers half a credential.

    Value matching cannot fire on half a string, so a scrubber downstream would
    let the surviving half through. The cut belongs to the message alone.
    """
    secret = "S" * 20
    start = MESSAGE_BODY_LIMIT - len(secret) // 2
    session = FakeSession([FakeResponse(404, "x" * start + secret + "y" * 50)])
    sleep, _ = records_sleep()

    with pytest.raises(HttpError) as excinfo:
        asyncio.run(fetch_with_retry(session, "GET", "https://x.test/a", sleep=sleep))

    assert excinfo.value.body[start : start + len(secret)] == secret
    assert secret in excinfo.value.body


#: A token as it rides in a query string. Long and distinctive, not a secret.
TOKEN = "SUPERSECRETTOKEN"


def test_the_message_quotes_no_query_string_while_the_url_keeps_one() -> None:
    """A credential in a URL is in its query string; IBKR's token rides there."""
    url = f"https://x.test/Flex/SendRequest?t={TOKEN}&q=1234567890&v=3"

    error = HttpError(url, 502, "")

    assert TOKEN not in str(error)
    assert TOKEN not in repr(error)
    assert "https://x.test/Flex/SendRequest" in str(error), "the path still shows"
    assert error.url == url, "whole on the attribute, the way the body is"


@pytest.mark.parametrize(
    "userinfo",
    [
        pytest.param(f"operator:{TOKEN}", id="user-and-password"),
        # A token on its own is valid userinfo and is how a bearer-style
        # credential appears in a URL. Requiring the colon let it through.
        pytest.param(TOKEN, id="no-password"),
        pytest.param(f"{TOKEN}:", id="empty-password"),
    ],
)
def test_the_message_quotes_no_userinfo(userinfo: str) -> None:
    """The other place a credential hides in a URL."""
    error = HttpError(f"https://{userinfo}@x.test/a", 500, "")

    assert TOKEN not in str(error)
    assert "x.test/a" in str(error)


def test_a_query_string_the_body_echoes_is_redacted_before_the_cut() -> None:
    """A gateway page quotes the request line back, credentials and all.

    The redaction has to run on the whole body and the truncation after it: a
    query string straddling the cut would otherwise be half-quoted, and half a
    token is still half a token.
    """
    echo = f"<!-- GET /Flex/SendRequest?t={TOKEN}&q=1 -->"
    # Laid out so the token itself lies across the cut, not merely the echo:
    # half of it either side, which is what a redaction applied afterwards
    # would leave behind.
    pad = MESSAGE_BODY_LIMIT - echo.index(TOKEN) - len(TOKEN) // 2
    body = "x" * pad + echo
    assert body.index(TOKEN) < MESSAGE_BODY_LIMIT < body.index(TOKEN) + len(TOKEN)

    error = HttpError("https://x.test/a", 502, body)

    assert TOKEN not in str(error)
    assert TOKEN[: len(TOKEN) // 2] not in str(error), "half a token is still half"
    assert TOKEN not in repr(error)
    assert echo in error.body, "whole on the attribute, for a caller that scrubs"


def test_userinfo_straddling_the_cut_is_redacted_before_it_is_cut() -> None:
    """The order is load-bearing for this rule, unlike the query-string one.

    ``//user:password@`` is recognised by its trailing ``@``. A cut landing
    inside the password takes that ``@`` away, and the pattern can no longer see
    what is left -- so the redaction has to run on the whole body first. (The
    query-string pattern runs to the end of the string, so it survives a cut
    either way; this one does not.)
    """
    echo = f"retrying https://operator:{TOKEN}@x.test/a"
    pad = MESSAGE_BODY_LIMIT - echo.index(TOKEN) - len(TOKEN) // 2
    body = "x" * pad + echo
    assert body.index(TOKEN) < MESSAGE_BODY_LIMIT < body.index(TOKEN) + len(TOKEN)

    error = HttpError("https://x.test/a", 502, body)

    assert TOKEN not in str(error)
    assert TOKEN[: len(TOKEN) // 2] not in str(error), "half a password is still half"


def test_the_url_redaction_agrees_with_the_orchestrators_safe_reason() -> None:
    """One rule, used by both -- this pins the observable behavior in step.

    ``redact_url`` and ``safe_reason`` used to be two separately maintained
    copies of the same two regexes; see
    ``test_redact_url_is_the_single_shared_implementation`` for the stronger,
    by-construction guarantee that replaced the duplication itself.
    """
    for url in (
        f"https://operator:{TOKEN}@x.test/a?t={TOKEN}&q=1",
        f"https://{TOKEN}@x.test/a",
    ):
        assert redact_url(url) in safe_reason(RuntimeError(url))
        assert TOKEN not in safe_reason(RuntimeError(url))


def test_redact_url_is_the_single_shared_implementation() -> None:
    """``http``, ``orchestrator`` and ``redact`` all point at one function.

    Not equal-by-value: literally the same object, imported rather than
    redefined, so the two former call sites cannot drift apart again.
    """
    from yap.core import redact as redact_module
    from yap.core.sources import http as http_module
    from yap.core.sync import orchestrator as orchestrator_module

    assert http_module.redact_url is redact_module.redact_url
    assert orchestrator_module.redact_url is redact_module.redact_url


def test_does_not_retry_a_client_error() -> None:
    session = FakeSession([FakeResponse(404, "nope"), FakeResponse(200, "ok")])
    sleep, slept = records_sleep()

    with pytest.raises(HttpError) as excinfo:
        asyncio.run(fetch_with_retry(session, "GET", "https://x.test/a", sleep=sleep))

    assert excinfo.value.status == 404
    assert slept == []
    assert len(session.calls) == 1


def test_retries_transport_errors() -> None:
    session = FakeSession(
        [aiohttp.ClientConnectionError("reset"), FakeResponse(200, "ok")]
    )
    sleep, slept = records_sleep()

    assert (
        asyncio.run(fetch_with_retry(session, "GET", "https://x.test/a", sleep=sleep))
        == "ok"
    )
    assert slept == [1]


def test_host_limits_return_a_stable_semaphore_per_key() -> None:
    limits = HostLimits({"justetf": 2})

    assert limits.sem("justetf") is limits.sem("justetf")
    assert limits.sem("justetf")._value == 2
    assert limits.sem("unknown-host")._value == 2, "unknown hosts fall back to 2"


def test_default_limits_match_the_spec() -> None:
    limits = HostLimits()

    assert limits.sem("justetf")._value == 2
    assert limits.sem("fund_shop")._value == 2
    assert limits.sem("frankfurter")._value == 4
    assert limits.sem("yfinance")._value == 4
    assert limits.sem("playwright")._value == 1
    assert limits.sem("ibkr")._value == 1


def test_make_session_verifies_tls_and_sends_a_user_agent() -> None:
    async def scenario() -> tuple[str, object]:
        session = make_session()
        try:
            connector = session.connector
            assert isinstance(connector, aiohttp.TCPConnector)
            return session.headers["User-Agent"], connector._ssl
        finally:
            await session.close()

    user_agent, ssl_setting = asyncio.run(scenario())

    assert user_agent == DEFAULT_UA
    assert ssl_setting is not False, "TLS verification must never be disabled"
