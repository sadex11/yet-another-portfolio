"""Single source of truth for what must never be printed.

Two different techniques, both living here because both answer the same
question ("what must never be printed") and because keeping them apart is how
the project ended up with three copies of one of them:

* An **explicit secret list** -- a credential a config holder knows it has,
  scrubbed in every encoded form it could come back in (:func:`scrub_secrets`,
  :func:`credential_forms`, :func:`redacted_repr`).
* A **pattern** -- the two places a credential hides in a URL, regardless of
  what the credential is (:func:`redact_url`).

This module has no dependency on anything else in ``yap.core``, on
purpose: ``yap/core/config.py``, ``yap/core/sources/http.py``
and ``yap/core/sync/orchestrator.py`` all need this logic, and
``sync/context.py`` importing ``config`` and ``http`` means ``http`` cannot
import ``orchestrator`` (or vice versa) without a cycle. A leaf module every
one of them can import, that imports none of them back, is what breaks that
without duplicating the regexes or the secret-scrubbing logic three times.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from urllib.parse import quote, quote_plus

#: What a class holding credentials prints instead of printing them.
REDACTED = "<redacted>"


def redacted_repr(self: object) -> str:
    """``__repr__`` for any class holding a credential.

    A dataclass prints every field by default, so one ``%r`` in a log call or a
    traceback frame is all it takes. Assigned rather than written out in each
    class so that suppressing a new one is a single line.
    """
    return f"{type(self).__name__}({REDACTED})"


def credential_forms(secret: str) -> tuple[str, ...]:
    """Every shape ``secret`` can come home in, longest first.

    A service that quotes the request back does not quote it verbatim: the
    credential went out form-encoded, so it returns percent-encoded, or
    ``+``-for-space encoded, or with its slashes escaped by a JSON writer. A
    literal value match sees none of those, and a credential unmatched is a
    credential logged.
    """
    forms = {
        secret,
        quote(secret, safe=""),
        quote_plus(secret),
        secret.replace("/", "\\/"),
    }
    return tuple(sorted((form for form in forms if form), key=len, reverse=True))


def scrub_secrets(text: str, secrets: Sequence[str]) -> str:
    """``text`` with every form of every secret replaced by :data:`REDACTED`.

    Case-insensitive, and longest form first so one secret that contains
    another cannot be left half-replaced. Neither flattening nor truncation
    happens here: each caller has its own limit and its own reason.
    """
    forms = [form for secret in secrets if secret for form in credential_forms(secret)]
    if not forms:
        return text
    pattern = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
    return re.sub(pattern, REDACTED, text, flags=re.IGNORECASE)


#: Everything from a ``?`` to the next space: a credential in a URL is in its
#: query string (IBKR's Flex token rides there as ``t=``).
_QUERY_STRING = re.compile(r"\?\S*")
#: The other place a credential hides in a URL: ``https://user:password@host``,
#: and ``https://token@host``, which is one too -- the password half is optional
#: in the grammar and a bare token is exactly how a credential appears there.
_USERINFO = re.compile(r"//[^/\s@]+(?::[^/\s@]*)?@")


def redact_url(text: str) -> str:
    """``text`` with both places a credential hides in a URL removed.

    The userinfo substitution runs first and the query-string one second: a
    cut landing inside ``//user:password@`` (see ``http.HttpError``, which
    truncates *after* redacting) takes away the trailing ``@`` the userinfo
    pattern is anchored on, so it has to run on the whole string first. The
    query-string pattern runs to the end of the string and would survive a cut
    either way, so its position relative to the other does not matter for it.
    """
    return _QUERY_STRING.sub("?<redacted>", _USERINFO.sub("//<redacted>@", text))
