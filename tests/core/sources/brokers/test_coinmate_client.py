"""HMAC signing, paging, and errors that raise instead of returning None."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from collections.abc import Callable, Coroutine, Sequence
from typing import Any
from urllib.parse import quote, quote_plus

import pytest

from yap.core.config import credential_forms
from yap_ext.coinmate.sync import (
    API_BASE,
    CoinmateClient,
    CoinmateError,
    _millis,
    fetch_balances,
    fetch_trade_history,
    sign,
)
from yap.core.sources.http import MESSAGE_BODY_LIMIT, HostLimits, HttpError
from tests.core.fakes import FakeFetch, http_fixture

#: Canaries, not credentials: long and distinctive so a leak cannot hide in a
#: message, and so a scrubbed message is obviously scrubbed.
CANARY_CLIENT_ID = "CANARYCLIENTID9001"
CANARY_PUBLIC_KEY = "CANARYPUBLICKEY9002"
#: Deliberately carries ``+``, ``/`` and ``=``. The credentials travel in a
#: form-encoded body, so a gateway that echoes that body echoes them
#: percent-encoded, and a canary drawn from ``[A-Z0-9]`` alone encodes to
#: itself -- a suite made only of those cannot see the difference.
CANARY_PRIVATE_KEY = "CANARY+PRIVATE/KEY=9003"
CANARY_NONCE = 1700000000000
CANARY_SIGNATURE = sign(
    CANARY_NONCE, CANARY_CLIENT_ID, CANARY_PUBLIC_KEY, CANARY_PRIVATE_KEY
)


def client() -> CoinmateClient:
    return CoinmateClient(
        client_id="12345",
        public_key="PUB",
        private_key="PRIV",
        nonce_fn=lambda: 1700000000000,
    )


def canary_client() -> CoinmateClient:
    return CoinmateClient(
        client_id=CANARY_CLIENT_ID,
        public_key=CANARY_PUBLIC_KEY,
        private_key=CANARY_PRIVATE_KEY,
        nonce_fn=lambda: CANARY_NONCE,
    )


def page(*ids: int) -> str:
    """A ``tradeHistory`` body carrying one row per transaction id."""
    return json.dumps(
        {
            "error": False,
            "errorMessage": None,
            "data": [
                {
                    "transactionId": transaction_id,
                    "createdTimestamp": 1758758461000 + transaction_id,
                    "currencyPair": "BTC_CZK",
                    "type": "BUY",
                    "price": 2280000.0,
                    "amount": 0.001,
                    "fee": 5.0,
                    "feeType": "MAKER",
                    "orderId": 91000000 + transaction_id,
                }
                for transaction_id in ids
            ],
        }
    )


#: An error envelope that quotes the request back, credentials and all. Coinmate
#: does echo parameters into ``errorMessage``, and the newline would forge a
#: second log line if the message were ever passed through unflattened.
ERROR_ECHOING_THE_REQUEST = json.dumps(
    {
        "error": True,
        "errorMessage": (
            f"Invalid nonce in request\nclientId={CANARY_CLIENT_ID}&"
            f"publicKey={CANARY_PUBLIC_KEY}&privateKey={CANARY_PRIVATE_KEY}&"
            f"signature={CANARY_SIGNATURE}"
        ),
        "data": None,
    }
)
#: A proxy error page, not JSON, with the form body echoed into it.
NOT_JSON = (
    "<html><head><title>502 Bad Gateway</title></head><body>\n"
    f"POST /api/balances clientId={CANARY_CLIENT_ID} "
    f"publicKey={CANARY_PUBLIC_KEY} privateKey={CANARY_PRIVATE_KEY} "
    f"signature={CANARY_SIGNATURE}\n</body></html>"
)
#: The same gateway page, served with a status that makes ``fetch_with_retry``
#: raise :class:`HttpError` instead of returning a body. ``HttpError`` quotes
#: the body it was given in its own message, so nothing may let it out as it is.
HTTP_ERROR_BODY = (
    f"502 proxy error for clientId={CANARY_CLIENT_ID} "
    f"publicKey={CANARY_PUBLIC_KEY} privateKey={CANARY_PRIVATE_KEY} "
    f"signature={CANARY_SIGNATURE}"
)
#: The same page, with the private key laid deliberately across the point at
#: which ``HttpError`` truncates its message. Value matching cannot fire on half
#: a string, so if the cut happened before the scrubber saw the body, the half
#: on the near side would survive into the message. This is the case the earlier
#: "keep the body under 200 characters" assumption quietly avoided.
_STRADDLE_AT = MESSAGE_BODY_LIMIT - len(CANARY_PRIVATE_KEY) // 2
STRADDLING_BODY = (
    "502 proxy error ".ljust(_STRADDLE_AT, "-")
    + CANARY_PRIVATE_KEY
    + f" for clientId={CANARY_CLIENT_ID}"
)
assert (
    STRADDLING_BODY.index(CANARY_PRIVATE_KEY)
    < MESSAGE_BODY_LIMIT
    < STRADDLING_BODY.index(CANARY_PRIVATE_KEY) + len(CANARY_PRIVATE_KEY)
), "the canary has to sit across the cut for this to test anything"
#: The near half: what a body truncated before scrubbing would leave behind.
LEADING_HALF = CANARY_PRIVATE_KEY[: len(CANARY_PRIVATE_KEY) // 2]


def http_error(
    endpoint: str = "balances", status: int = 502, body: str = HTTP_ERROR_BODY
) -> HttpError:
    return HttpError(f"{API_BASE}/{endpoint}", status, body)


#: A signature this client did not make -- one from the next nonce, as an error
#: about a replayed nonce would quote. It is no less secret for being unknown to
#: the scrubber by value, so the signature-shaped sweep has to catch it.
OTHER_SIGNATURE = sign(
    CANARY_NONCE + 1, CANARY_CLIENT_ID, CANARY_PUBLIC_KEY, CANARY_PRIVATE_KEY
)
#: The same echo with the credentials case-altered, as a service that upper- or
#: lower-cases what it quotes would send them back. A credential is no less
#: itself for being echoed in another case, and unlike the signature the other
#: three have no shape rule standing behind their value match.
ERROR_ECHOING_IN_LOWER_CASE = json.dumps(
    {
        "error": True,
        "errorMessage": (
            f"unknown clientid={CANARY_CLIENT_ID.lower()} "
            f"(privatekey={CANARY_PRIVATE_KEY.lower()})"
        ),
        "data": None,
    }
)
#: The form body as a gateway hands it back: percent-encoded, which is the one
#: form the credentials actually travel in. A literal value match cannot see it.
ERROR_ECHOING_THE_ENCODED_FORM = json.dumps(
    {
        "error": True,
        "errorMessage": (
            "rejected body "
            f"clientId={quote(CANARY_CLIENT_ID, safe='')}&"
            f"publicKey={quote(CANARY_PUBLIC_KEY, safe='')}&"
            f"privateKey={quote(CANARY_PRIVATE_KEY, safe='')}"
        ),
        "data": None,
    }
)
#: The two encodings a literal match and ``quote`` between them still miss: the
#: ``+``-for-space form a form encoder writes, and the ``\/`` a JSON writer may
#: escape a slash into on the way back out.
ERROR_ECHOING_OTHER_ENCODINGS = json.dumps(
    {
        "error": True,
        "errorMessage": (
            f"rejected {quote_plus(CANARY_PRIVATE_KEY)} "
            f"and {CANARY_PRIVATE_KEY.replace('/', chr(92) + '/')}"
        ),
        "data": None,
    }
)
#: Valid JSON, but not an envelope -- ``payload.get`` would explode on it.
NOT_AN_OBJECT = json.dumps([CANARY_PRIVATE_KEY, CANARY_SIGNATURE])
#: ``error: false`` and a ``data`` that is not the list of trades it claims.
DATA_IS_NOT_A_LIST = json.dumps(
    {"error": False, "errorMessage": None, "data": {"oops": CANARY_PRIVATE_KEY}}
)


def test_signature_matches_the_documented_scheme() -> None:
    expected = hmac.new(b"PRIV", b"170000000000012345PUB", hashlib.sha256)

    assert sign(1700000000000, "12345", "PUB", "PRIV") == expected.hexdigest().upper()
    assert sign(1700000000000, "12345", "PUB", "PRIV").isupper()


def test_post_sends_the_credentials_as_form_fields() -> None:
    fetch = FakeFetch([http_fixture("coinmate_balances.json")])

    payload = asyncio.run(client().post(fetch, None, "balances", {}, HostLimits()))

    method, url, kwargs = fetch.calls[0]
    assert (method, url) == ("POST", f"{API_BASE}/balances")
    assert kwargs["data"]["clientId"] == "12345"
    assert kwargs["data"]["publicKey"] == "PUB"
    assert kwargs["data"]["nonce"] == 1700000000000
    assert kwargs["data"]["signature"] == sign(1700000000000, "12345", "PUB", "PRIV")
    assert "privateKey" not in kwargs["data"]
    assert "ssl" not in kwargs, "TLS verification is never disabled"
    assert payload["data"]["CZK"]["balance"] == 1234.56


def test_an_api_error_raises_instead_of_returning_none() -> None:
    fetch = FakeFetch([http_fixture("coinmate_error.json")])

    with pytest.raises(CoinmateError, match="Invalid API key"):
        asyncio.run(client().post(fetch, None, "balances", {}, HostLimits()))


def test_the_private_key_never_reaches_the_error_message() -> None:
    fetch = FakeFetch([http_fixture("coinmate_error.json")])

    with pytest.raises(CoinmateError) as excinfo:
        asyncio.run(client().post(fetch, None, "balances", {}, HostLimits()))

    assert "PRIV" not in str(excinfo.value)


#: ``(client, fetch, log) -> awaitable``; one way of reaching a failure.
Scenario = Callable[
    [CoinmateClient, FakeFetch, logging.Logger], Coroutine[Any, Any, Any]
]


async def _post(c: CoinmateClient, fetch: FakeFetch, log: logging.Logger) -> Any:
    return await c.post(fetch, None, "balances", {}, HostLimits(), log=log)


async def _balances(c: CoinmateClient, fetch: FakeFetch, log: logging.Logger) -> Any:
    return await fetch_balances(c, fetch, None, limits=HostLimits(), log=log)


async def _history(c: CoinmateClient, fetch: FakeFetch, log: logging.Logger) -> Any:
    return await fetch_trade_history(
        c,
        fetch,
        None,
        pair="BTC_CZK",
        limits=HostLimits(),
        page_size=1,
        max_pages=2,
        log=log,
    )


@pytest.mark.parametrize(
    ("bodies", "scenario"),
    [
        pytest.param([ERROR_ECHOING_THE_REQUEST], _post, id="error-echoes-the-request"),
        pytest.param([NOT_JSON], _post, id="body-is-not-json"),
        pytest.param([NOT_AN_OBJECT], _post, id="body-is-not-an-envelope"),
        pytest.param([ERROR_ECHOING_THE_REQUEST], _balances, id="balances-error"),
        pytest.param([NOT_JSON], _balances, id="balances-body-is-not-json"),
        pytest.param([DATA_IS_NOT_A_LIST], _history, id="trades-are-not-a-list"),
        pytest.param([ERROR_ECHOING_THE_REQUEST], _history, id="history-error"),
        pytest.param([page(7), page(7)], _history, id="cursor-did-not-advance"),
        pytest.param([page(7), page(8), page(9)], _history, id="max-pages"),
        pytest.param([http_error()], _post, id="http-502"),
        pytest.param([http_error()], _balances, id="balances-http-502"),
        pytest.param([http_error("tradeHistory")], _history, id="history-http-502"),
        pytest.param([TimeoutError(HTTP_ERROR_BODY)], _post, id="transport-failure"),
        pytest.param(
            [http_error(body=STRADDLING_BODY)], _post, id="http-502-straddling-the-cut"
        ),
        pytest.param(
            [ERROR_ECHOING_IN_LOWER_CASE], _post, id="error-echo-in-lower-case"
        ),
        pytest.param(
            [ERROR_ECHOING_THE_ENCODED_FORM], _post, id="error-echo-percent-encoded"
        ),
        pytest.param(
            [ERROR_ECHOING_OTHER_ENCODINGS], _post, id="error-echo-plus-and-json"
        ),
        pytest.param(
            [http_error(body=ERROR_ECHOING_THE_ENCODED_FORM)],
            _balances,
            id="http-502-percent-encoded",
        ),
    ],
)
def test_no_credential_leaks_into_an_exception_or_a_log_record(
    bodies: Sequence[str | Exception],
    scenario: Scenario,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every error path. The signature is as secret as the key that made it."""
    log = logging.getLogger("yap.test.coinmate")
    fetch = FakeFetch(list(bodies))

    with caplog.at_level(logging.DEBUG, logger=log.name):
        with pytest.raises(CoinmateError) as excinfo:
            asyncio.run(scenario(canary_client(), fetch, log))

    logged = "\n".join(record.getMessage() for record in caplog.records)
    surfaces = (str(excinfo.value).lower(), repr(excinfo.value).lower(), logged.lower())
    for secret in (
        CANARY_CLIENT_ID,
        CANARY_PUBLIC_KEY,
        CANARY_PRIVATE_KEY,
        CANARY_SIGNATURE,
        # Half a key is still half a key: the near side of a body that some
        # layer truncated before the scrubber could match on the whole value.
        LEADING_HALF,
    ):
        # Every encoding the wire can carry it in, not only the literal value.
        for form in credential_forms(secret):
            for surface in surfaces:
                assert form.lower() not in surface
    assert "\n" not in str(excinfo.value), "a newline would forge a second log line"


def test_an_http_failure_becomes_a_coinmate_error_and_drops_the_original() -> None:
    """A non-2xx reaches ``post`` as ``HttpError``, whose message is the body."""
    raw = http_error()
    assert CANARY_PRIVATE_KEY in str(raw), "the error really does carry the key"
    fetch = FakeFetch([raw])
    log = logging.getLogger("yap.test.coinmate")

    with pytest.raises(CoinmateError) as excinfo:
        asyncio.run(_post(canary_client(), fetch, log))

    assert "502" in str(excinfo.value), "the status is still worth saying"
    assert "balances" in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None, (
        "the HttpError holds the URL and the raw body; it must not be attached "
        "to the traceback at all, not merely suppressed"
    )


def test_a_signature_from_another_nonce_is_redacted_by_its_shape() -> None:
    """The scrubber knows one signature by value; it knows the rest by shape."""
    body = json.dumps(
        {
            "error": True,
            "errorMessage": f"nonce already used by signature {OTHER_SIGNATURE}",
            "data": None,
        }
    )
    fetch = FakeFetch([body])
    log = logging.getLogger("yap.test.coinmate")

    with pytest.raises(CoinmateError) as excinfo:
        asyncio.run(_post(canary_client(), fetch, log))

    assert OTHER_SIGNATURE not in str(excinfo.value)
    assert "<redacted>" in str(excinfo.value)
    assert "nonce already used" in str(excinfo.value), "the reason still survives"


def test_the_repr_never_shows_a_credential() -> None:
    c = canary_client()

    for secret in (CANARY_CLIENT_ID, CANARY_PUBLIC_KEY, CANARY_PRIVATE_KEY):
        assert secret not in repr(c)
        assert secret not in str(c)
        assert secret not in f"{c}"
    assert c.private_key == CANARY_PRIVATE_KEY, "still usable, merely unprintable"


def test_trade_history_pages_until_a_short_page() -> None:
    fetch = FakeFetch(
        [
            http_fixture("coinmate_trade_history.json"),
            http_fixture("coinmate_trade_history_page2.json"),
        ]
    )

    trades = asyncio.run(
        fetch_trade_history(
            client(),
            fetch,
            None,
            pair="BTC_CZK",
            limits=HostLimits(),
            timestamp_from=1758758400000,
            page_size=3,
        )
    )

    assert [t["transactionId"] for t in trades] == [
        18320011,
        18320042,
        18320117,
        18320233,
    ]
    assert fetch.calls[0][2]["data"]["currencyPair"] == "BTC_CZK"
    assert fetch.calls[0][2]["data"]["sort"] == "ASC"
    assert fetch.calls[0][2]["data"]["limit"] == 3
    assert fetch.calls[0][2]["data"]["timestampFrom"] == 1758758400000
    assert "lastId" not in fetch.calls[0][2]["data"]
    assert fetch.calls[1][2]["data"]["lastId"] == 18320117


def test_trade_history_stops_on_an_empty_page() -> None:
    fetch = FakeFetch(['{"error":false,"data":[]}'])

    assert (
        asyncio.run(
            fetch_trade_history(
                client(), fetch, None, pair="BTC_CZK", limits=HostLimits()
            )
        )
        == []
    )


def test_trade_history_refuses_to_spin_when_the_cursor_does_not_advance() -> None:
    body = http_fixture("coinmate_trade_history_page2.json")
    fetch = FakeFetch([body, body, body])

    with pytest.raises(CoinmateError, match="cursor did not advance"):
        asyncio.run(
            fetch_trade_history(
                client(), fetch, None, pair="BTC_CZK", limits=HostLimits(), page_size=1
            )
        )


def test_trade_history_refuses_a_page_that_repeats_earlier_ids() -> None:
    """The cursor advanced, yet the page is a re-run of rows already taken."""
    fetch = FakeFetch([page(1, 2, 3), page(2, 3, 4)])

    with pytest.raises(CoinmateError, match="repeated"):
        asyncio.run(
            fetch_trade_history(
                client(), fetch, None, pair="BTC_CZK", limits=HostLimits(), page_size=3
            )
        )


def test_trade_history_refuses_a_page_longer_than_it_asked_for() -> None:
    fetch = FakeFetch([page(1, 2, 3, 4)])

    with pytest.raises(CoinmateError, match="more rows"):
        asyncio.run(
            fetch_trade_history(
                client(), fetch, None, pair="BTC_CZK", limits=HostLimits(), page_size=3
            )
        )


def test_trade_history_says_so_loudly_when_it_hits_max_pages() -> None:
    """Truncation raises: a half-imported history must never look complete."""
    fetch = FakeFetch([page(1, 2, 3), page(4, 5, 6), page(7, 8, 9)])

    with pytest.raises(CoinmateError, match="max_pages"):
        asyncio.run(
            fetch_trade_history(
                client(),
                fetch,
                None,
                pair="BTC_CZK",
                limits=HostLimits(),
                page_size=3,
                max_pages=2,
            )
        )

    assert len(fetch.calls) == 2, "it stopped at the budget rather than reading on"


def test_trade_history_says_it_was_allowed_no_pages_rather_than_exceeding_none() -> (
    None
):
    fetch = FakeFetch([])

    with pytest.raises(CoinmateError, match="no pages at all"):
        asyncio.run(
            fetch_trade_history(
                client(),
                fetch,
                None,
                pair="BTC_CZK",
                limits=HostLimits(),
                max_pages=0,
            )
        )

    assert fetch.calls == [], "nothing was fetched, so nothing was exceeded"


def test_trade_history_refuses_trades_that_are_not_a_list() -> None:
    fetch = FakeFetch([DATA_IS_NOT_A_LIST])

    with pytest.raises(CoinmateError, match="tradeHistory"):
        asyncio.run(
            fetch_trade_history(
                client(), fetch, None, pair="BTC_CZK", limits=HostLimits()
            )
        )


def test_fetch_balances_returns_the_data_block() -> None:
    fetch = FakeFetch([http_fixture("coinmate_balances.json")])

    balances = asyncio.run(fetch_balances(client(), fetch, None, limits=HostLimits()))

    assert balances["CZK"]["available"] == 1234.56


def test_fetch_balances_refuses_an_envelope_without_balances() -> None:
    """``error: false`` and no data is a malformed answer, not an empty wallet."""
    fetch = FakeFetch(['{"error":false,"errorMessage":null,"data":null}'])

    with pytest.raises(CoinmateError, match="balances"):
        asyncio.run(fetch_balances(client(), fetch, None, limits=HostLimits()))


def test_each_call_gets_a_fresh_nonce() -> None:
    nonces = iter([1, 2])
    c = CoinmateClient(
        client_id="1", public_key="P", private_key="K", nonce_fn=lambda: next(nonces)
    )
    fetch = FakeFetch([http_fixture("coinmate_balances.json")] * 2)

    async def scenario() -> None:
        await c.post(fetch, None, "balances", {}, HostLimits())
        await c.post(fetch, None, "balances", {}, HostLimits())

    asyncio.run(scenario())

    assert [call[2]["data"]["nonce"] for call in fetch.calls] == [1, 2]
    signatures = [call[2]["data"]["signature"] for call in fetch.calls]
    assert signatures[0] != signatures[1], "a reused nonce would reuse the signature"


def test_the_default_nonce_strictly_increases_even_inside_one_millisecond() -> None:
    """``time.time()`` repeats within a millisecond; Coinmate rejects a repeat."""
    before = int(time.time() * 1000)
    nonces = [_millis() for _ in range(2000)]

    assert all(b > a for a, b in zip(nonces, nonces[1:], strict=False))
    assert len(set(nonces)) == len(nonces)
    assert before <= nonces[0] <= before + 60_000, "still a millisecond clock"
