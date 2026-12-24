"""Passwords, a limit on questions, and safe headers."""

import hmac
import threading
import time
from collections import defaultdict, deque
from typing import Literal

from pydantic import SecretStr
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings

Role = Literal["admin", "reader"]


def role_of(authorization: str | None, settings: Settings) -> Role | None:
    scheme, _, given = (authorization or "").partition(" ")
    if scheme.lower() != "bearer":
        return None

    def matches(secret: SecretStr) -> bool:
        return hmac.compare_digest(given.encode(), secret.get_secret_value().encode())

    if matches(settings.admin_password):
        return "admin"
    return "reader" if matches(settings.reader_password) else None


class Limiter:
    """At most `limit` calls a minute for each key. Kept in memory."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._calls: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._calls) > 10_000:  # Forget people who left.
                for old in [k for k, v in self._calls.items() if not v or v[-1] <= now - 60]:
                    del self._calls[old]
            calls = self._calls[key]
            while calls and calls[0] <= now - 60:
                calls.popleft()
            if len(calls) >= self._limit:
                return False
            calls.append(now)
            return True


class TooLarge(Exception):
    """The request is larger than allowed."""


class Guard:
    """Stops large requests while they arrive, and adds safe headers to every answer."""

    HEADERS = (
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"no-referrer"),
        (b"cache-control", b"no-store"),
        (
            b"content-security-policy",
            b"default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        ),
    )

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self._app = app
        self._max = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        size = 0
        too_large = started = False

        async def limited() -> Message:
            nonlocal size, too_large
            message = await receive()
            size += len(message.get("body", b""))
            if size > self._max:
                too_large = True
                raise TooLarge
            return message

        async def guarded(message: Message) -> None:
            nonlocal started
            if too_large and not started:
                return  # The framework calls this a "bad request". Say what is wrong instead.
            if message["type"] == "http.response.start":
                started = True
                message["headers"] = [*message.get("headers", []), *self.HEADERS]
            await send(message)

        try:
            await self._app(scope, limited, guarded)
        except TooLarge:
            pass
        if too_large and not started:
            headers = [
                (b"content-type", b"application/json"),
                (b"connection", b"close"),
                *self.HEADERS,
            ]
            await send({"type": "http.response.start", "status": 413, "headers": headers})
            await send({"type": "http.response.body", "body": b'{"detail":"This is too large."}'})
