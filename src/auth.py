"""
The router's own API keys (P2.8-3): who may call which route

A keys file (config.ApiKeys, [router] api_keys_file) holds named keys, each
with a scope, by their SHA-256 only. With no file every route is open, as
before P2.8-3. With one, every route but the open ones (health and the web
UIs' static pages, which carry no data) wants a key, sent as
`Authorization: Bearer <key>` or `X-Api-Key: <key>`, and the admin routes want
an admin key. The web UIs are API clients too: they are reached through a
reverse proxy that authenticates the person and adds the key itself.

The check is a pure-ASGI middleware, so a streamed reply and the disconnect
watcher pass through untouched. It hands the key's name on in the request's
state (`request.state.api_key_name`), which history rows, load rows and leases
record.

It also refuses a browser's cross-site request to any route that is not open,
with or without a keys file (cross_site). The proxy adds an admin key to
whatever a logged-in browser sends, and a router on localhost with no keys
answers any page the browser visits, so without this a page elsewhere could
stop the router or reload it. The router serves no CORS headers, so no
legitimate browser client calls it cross-origin; non-browser clients send
neither Sec-Fetch-Site nor Origin and are unaffected.

Only HTTP is checked: the router serves no WebSocket route. Adding one means
adding the "websocket" scope here first (refuse the handshake the same way),
or it is reachable without a key.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from config import ApiKeys

OPEN = "open"
CLIENT = "client"
ADMIN = "admin"
RouteAuth = Literal["open", "client", "admin"]

STATE_KEY_NAME = "api_key_name"


def presented_key(headers: list[tuple[bytes, bytes]] | tuple[tuple[bytes, bytes], ...]) -> str | None:
    """The key a request presents: a Bearer Authorization, else X-Api-Key; None for neither."""
    api_key = None
    for name, value in headers:
        if name == b"authorization":
            scheme, _, token = value.decode("latin-1").strip().partition(" ")
            if scheme.lower() == "bearer" and token.strip():
                return token.strip()
        elif name == b"x-api-key" and value.strip():
            api_key = value.decode("latin-1").strip()
    return api_key


def _authority(host: str, scheme: str) -> str:
    """host[:port] lowercased, the scheme's default port dropped, so an Origin and a Host compare as one."""
    host = host.strip().lower()
    default = {"http": ":80", "https": ":443"}.get(scheme)
    return host[:-len(default)] if default and host.endswith(default) else host


def cross_site(headers: list[tuple[bytes, bytes]] | tuple[tuple[bytes, bytes], ...]) -> str | None:
    """
    Why a request is a browser's cross-site one, or None

    Sec-Fetch-Site (every current browser sends it) other than same-origin or
    none (typed, bookmarked) is cross-site; without it, an Origin whose host
    and port differ from the request's Host, or an opaque "null" Origin, is.
    """
    fetch_site = origin = host = None
    for name, value in headers:
        if name == b"sec-fetch-site":
            fetch_site = value.decode("latin-1").strip().lower()
        elif name == b"origin":
            origin = value.decode("latin-1").strip()
        elif name == b"host":
            host = value.decode("latin-1")
    if fetch_site is not None:
        return None if fetch_site in ("same-origin", "none") else f"Sec-Fetch-Site: {fetch_site}"
    if origin is None:
        return None
    o_scheme, sep, o_host = origin.partition("://")
    if origin == "null" or not sep:
        return f"Origin: {origin}"
    if host is None or _authority(o_host, o_scheme.lower()) != _authority(host, o_scheme.lower()):
        return f"Origin: {origin}, Host: {host}"
    return None


def _error_body(message: str, code: str) -> bytes:
    """OpenAI's error shape, the one every router error answers with."""
    return json.dumps({"error": {"message": message, "type": "invalid_request_error", "param": None,
                                 "code": code}}).encode()


async def _deny(send: Callable[[dict[str, Any]], Awaitable[None]], status: int, message: str, code: str) -> None:
    body = _error_body(message, code)
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    if status == 401:
        headers.append((b"www-authenticate", b'Bearer realm="llama-server-router"'))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class ApiKeyAuth:
    """
    Refuses a request whose route wants a key it did not present (401) or a scope it lacks (403)

    keys() is read per request (a reload swaps the config, and with it the
    keys); classify(scope) names the route's need. A request that passes
    carries its key's name in scope["state"].
    """

    def __init__(self, app: Any, keys: Callable[[], ApiKeys | None], classify: Callable[[dict[str, Any]], RouteAuth]):
        self.app = app
        self.keys = keys
        self.classify = classify

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        # HTTP only: no WebSocket route exists. Before adding one, check "websocket" scopes here too.
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        need = self.classify(scope)
        if need == OPEN:
            await self.app(scope, receive, send)
            return
        why = cross_site(scope.get("headers", ()))
        if why is not None:
            await _deny(send, 403, f"Cross-site browser requests are refused ({why}); call the router from "
                                   f"its own pages or from a client that is not a browser.", "cross_site_request")
            return
        keys = self.keys()
        if keys is None:
            await self.app(scope, receive, send)
            return
        presented = presented_key(scope.get("headers", ()))
        if presented is None:
            await _deny(send, 401, "You didn't provide an API key. Send it as 'Authorization: Bearer <key>' "
                                   "or 'X-Api-Key: <key>'.", "invalid_api_key")
            return
        found = keys.lookup(presented)
        if found is None:
            await _deny(send, 401, "Incorrect API key provided.", "invalid_api_key")
            return
        name, scope_of_key = found
        if need == ADMIN and scope_of_key != ADMIN:
            await _deny(send, 403, f"The key '{name}' has the {scope_of_key} scope; "
                                   f"{scope['method']} {scope['path']} needs an admin key.", "insufficient_scope")
            return
        scope.setdefault("state", {})[STATE_KEY_NAME] = name
        await self.app(scope, receive, send)
