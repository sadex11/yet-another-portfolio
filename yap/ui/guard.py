"""What the login cannot cover from inside the script: Streamlit's own endpoints.

Uploading a file is a plain HTTP request that only needs a session id, and any
visitor has one. With a login set, only sessions that have logged in may upload.
The metrics endpoint is not used by the app and is never served.
"""

from __future__ import annotations

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from yap.core import auth

UPLOAD_PATH = "/_stcore/upload_file/"
METRICS_PATHS = ("/_stcore/metrics", "/st-metrics")

#: Session id -> the stored hash it logged in against.
_sessions: dict[str, str] = {}


def allow(session_id: str, login: str) -> None:
    _sessions[session_id] = login


def forget(session_id: str) -> None:
    _sessions.pop(session_id, None)


def may_upload(session_id: str) -> bool:
    try:
        current = auth.check_usable()
    except auth.AuthError:
        return False
    return current is None or _sessions.get(session_id) == current


class RequestGuard:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope["path"].rstrip("/")
            refusal = None
            if path.endswith(METRICS_PATHS):
                refusal = PlainTextResponse("Not found", status_code=404)
            elif UPLOAD_PATH in path and scope["method"] != "OPTIONS":
                session_id = path.split(UPLOAD_PATH, 1)[1].split("/", 1)[0]
                if not may_upload(session_id):
                    refusal = PlainTextResponse("Log in first", status_code=403)
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)
