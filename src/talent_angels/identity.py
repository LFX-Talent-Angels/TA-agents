"""Who is calling: one small function decides, so another way to tell can be added later.

`TA_AUTH_MODE`:
- ``none`` (default): no identity. One shared memory home, exactly as before.
- ``local``: the caller names a profile in the ``X-TA-User`` header (a slug made by
  ``POST /v1/profiles``). It is believed only from a client on this machine and not behind a
  forwarding proxy, the same trust the settings endpoints use. It picks a folder; it is not a
  login, and anyone on this machine can name any profile.
"""

from __future__ import annotations

import os
import re
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

from starlette.responses import JSONResponse

from talent_angels.memory.paths import bind_user

MODES = ("none", "local")
PROFILE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
LOOPBACK = frozenset({"127.0.0.1", "::1"})
USER_HEADER = "x-ta-user"

#: Reachable without a profile in `local` mode: status, the manifest, and choosing a profile.
OPEN_PATHS = ("/v1/health", "/v1/capabilities", "/v1/profiles", "/docs", "/redoc", "/openapi.json")

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]


def auth_mode() -> str:
    mode = os.environ.get("TA_AUTH_MODE", "none").strip().lower() or "none"
    if mode not in MODES:
        raise ValueError(f"TA_AUTH_MODE must be one of {', '.join(MODES)}; got {mode!r}")
    return mode


@dataclass(frozen=True)
class Identity:
    """`profile` is the folder owner (None: the shared home). `error` is a refusal to send."""

    profile: str | None = None
    error: tuple[int, str] | None = None


def resolve_user(headers: Mapping[str, str], client_host: str | None) -> Identity:
    """The one place identity is decided. Callers use the `Identity`, never the headers."""
    if auth_mode() == "none":
        return Identity()
    asked = headers.get(USER_HEADER, "").strip()
    if not asked:
        return Identity()
    forwarded = "x-forwarded-for" in headers or "forwarded" in headers
    if client_host not in LOOPBACK or forwarded:
        return Identity(error=(403, "X-TA-User is only accepted from this machine."))
    if not PROFILE_ID.fullmatch(asked):
        return Identity(error=(400, "X-TA-User must be a profile id: a-z, 0-9 and -, up to 40."))
    return Identity(profile=asked)


class IdentityMiddleware:
    """ASGI middleware: binds the profile for the request, so everything it runs (and the threads
    it copies its context into) reads and writes that profile's home."""

    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        client = scope.get("client")
        who = resolve_user(headers, client[0] if client else None)
        refusal = who.error
        if refusal is None and auth_mode() == "local" and who.profile is None:
            open_path = str(scope["path"]).startswith(OPEN_PATHS) or scope["method"] == "OPTIONS"
            if not open_path:
                refusal = (401, "Choose a profile first: send X-TA-User.")
        if refusal is not None:
            await JSONResponse({"detail": refusal[1]}, status_code=refusal[0])(scope, receive, send)
            return
        bind_user(who.profile)
        try:
            await self.app(scope, receive, send)
        finally:
            bind_user(None)
