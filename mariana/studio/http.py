"""Transport-neutral request, response and routing primitives.

Handlers are plain functions ``handler(app, request)`` that return

* a ``dict`` or ``list``           -> ``200`` JSON,
* a :class:`Response`              -> anything else (status, text, bytes),
* an :class:`EventStream`          -> server-sent events.

They never touch sockets, so they can be called directly from tests.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from urllib.parse import parse_qs, unquote, urlparse

from .errors import (
    BadRequestError, MethodNotAllowedError, NotFoundError, StudioError, TooLargeError,
)

MAX_BODY_BYTES = 1_000_000          # default limit for a JSON request body
HARD_BODY_LIMIT = 16_000_000        # the transport never reads more than this
JSON_TYPE = "application/json; charset=utf-8"


class Request:
    """One parsed HTTP request."""

    def __init__(self, method: str, target: str, headers=None, body: bytes | None = None,
                 params: dict | None = None):
        url = urlparse(target)
        self.method = method.upper()
        self.path = url.path or "/"
        self.query = parse_qs(url.query, keep_blank_values=True)
        self.headers = headers or {}
        self.params: dict[str, str] = params or {}
        self._body = body or b""
        self._json = None

    # -- query -----------------------------------------------------------
    def arg(self, name: str, default: str = "") -> str:
        values = self.query.get(name)
        return values[0] if values else default

    def flag(self, name: str) -> bool:
        return self.arg(name).lower() in {"1", "true", "yes", "on"}

    def int_arg(self, name: str, default: int, minimum: int, maximum: int) -> int:
        try:
            value = int(self.arg(name, str(default)))
        except ValueError:
            return default
        return max(minimum, min(maximum, value))

    # -- body ------------------------------------------------------------
    @property
    def json(self) -> dict:
        """The JSON object sent in the body (``{}`` when the body is empty)."""
        return self.large_json(MAX_BODY_BYTES)

    def large_json(self, limit: int) -> dict:
        """Like :attr:`json`, for the few routes that accept bodies above 1 MB."""
        if self._json is None:
            if len(self._body) > limit:
                raise TooLargeError("Request is too large")
            try:
                value = json.loads(self._body or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                raise BadRequestError("Invalid JSON") from None
            if not isinstance(value, dict):
                raise BadRequestError("Request body must be a JSON object")
            self._json = value
        return self._json

    def header(self, name: str, default: str = "") -> str:
        """A request header, matched case-insensitively."""
        getter = getattr(self.headers, "get", None)
        if getter is None:
            return default
        value = getter(name)
        if value is None and isinstance(self.headers, dict):  # plain dicts are case-sensitive
            wanted = name.lower()
            value = next((item for key, item in self.headers.items() if key.lower() == wanted), None)
        return default if value is None else str(value)


class Response:
    """An explicit HTTP response."""

    def __init__(self, body: bytes = b"", status: int = 200, content_type: str = JSON_TYPE,
                 headers: dict | None = None):
        self.body = body
        self.status = status
        self.content_type = content_type
        self.headers = headers or {}

    @classmethod
    def json(cls, value, status: int = 200, headers: dict | None = None) -> "Response":
        payload = json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")
        return cls(payload, status, JSON_TYPE, headers)

    @classmethod
    def text(cls, value: str, content_type: str = "text/plain; charset=utf-8",
             status: int = 200, headers: dict | None = None) -> "Response":
        return cls(value.encode("utf-8"), status, content_type, headers)


class EventStream:
    """Server-sent events produced by an iterator of JSON-serialisable objects.

    The iterator is closed when the client disconnects, so producers release
    resources in a ``finally`` block.  ``heartbeat`` is the number of idle
    seconds after which the iterator is expected to yield ``None`` so the
    transport can emit a keep-alive comment and notice a dead connection.
    """

    def __init__(self, events: Iterable, heartbeat: float = 15.0):
        self.events = events
        self.heartbeat = heartbeat


def guarded_stream(events: Iterable, cancelled, code: str = "server_error") -> EventStream:
    """Wrap a producer so a failure after the headers is reported in-band.

    Once an SSE response has started there is no status line left to change, so
    a service error becomes one final ``error`` event.  The producer's
    ``finally`` still runs through ``cancelled``.
    """
    def emit():
        try:
            yield from events
        except StudioError as error:
            yield {"type": "error", **error.payload()}
        except Exception as error:  # noqa: BLE001 - the stream has already started
            yield {"type": "error", "error": str(error) or type(error).__name__,
                   "code": code}
        finally:
            cancelled.set()

    return EventStream(emit())


def created(value) -> Response:
    """``201 Created`` with a JSON body."""
    return Response.json(value, 201)


def accepted(value) -> Response:
    """``202 Accepted`` with a JSON body, used when a job was started."""
    return Response.json(value, 202)


_PARAMETER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


def _split_path(path: str) -> list[str] | None:
    """Split an origin-form path into segments, or ``None`` when it cannot match.

    A route pattern never contains an empty segment, so ``//`` is invalid for
    every route.  One trailing slash is accepted, matching the old ``/?``
    regex suffix.
    """
    if not path.startswith("/"):
        return None
    if path == "/":
        return []
    value = path[1:]
    if value.endswith("/"):
        value = value[:-1]
    if not value:
        return []
    segments = value.split("/")
    return None if any(segment == "" for segment in segments) else segments


class _Node:
    """One segment position in the route trie."""

    __slots__ = ("literals", "parameter", "routes")

    def __init__(self):
        self.literals: dict[str, "_Node"] = {}
        self.parameter: "_Node | None" = None
        self.routes: list["Route"] = []


class Route:
    def __init__(self, method: str, pattern: str, handler: Callable):
        self.method = method
        self.pattern = pattern
        self.handler = handler
        self.index = 0
        segments = [segment for segment in pattern.strip("/").split("/") if segment]
        self.segments = segments
        self.size = len(segments)
        self.literals = sum(1 for segment in segments if not _PARAMETER.fullmatch(segment))
        expression = "".join(
            "/" + (f"(?P<{match.group(1)}>[^/]+)" if (match := _PARAMETER.fullmatch(segment))
                   else re.escape(segment))
            for segment in segments
        ) or "/"
        self.regex = re.compile(expression + "/?")

    def match(self, path: str) -> dict | None:
        found = self.regex.fullmatch(path)
        if not found:
            return None
        return {key: unquote(value) for key, value in found.groupdict().items()}


class Router:
    """Method + path pattern dispatch.  ``{name}`` matches one path segment."""

    def __init__(self):
        self.routes: list[Route] = []
        self._root: _Node | None = None
        self._sequence = 0

    def add(self, method: str, pattern: str, handler: Callable) -> Callable:
        route = Route(method.upper(), pattern, handler)
        route.index = self._sequence
        self._sequence += 1
        self.routes.append(route)
        self._root = None
        return handler

    def _decorator(self, method: str, pattern: str):
        return lambda handler: self.add(method, pattern, handler)

    def get(self, pattern: str):
        return self._decorator("GET", pattern)

    def post(self, pattern: str):
        return self._decorator("POST", pattern)

    def put(self, pattern: str):
        return self._decorator("PUT", pattern)

    def patch(self, pattern: str):
        return self._decorator("PATCH", pattern)

    def delete(self, pattern: str):
        return self._decorator("DELETE", pattern)

    def include(self, other: "Router") -> None:
        """Merge another router, keeping this router's registration order."""
        for route in other.routes:
            merged = Route(route.method, route.pattern, route.handler)
            merged.index = self._sequence
            self._sequence += 1
            self.routes.append(merged)
        self._root = None

    def _index(self) -> _Node:
        """Build the segment trie once per mutation; requests then walk it."""
        if self._root is not None:
            return self._root
        root = _Node()
        for route in self.routes:
            node = root
            for segment in route.segments:
                if _PARAMETER.fullmatch(segment):
                    if node.parameter is None:
                        node.parameter = _Node()
                    node = node.parameter
                else:
                    node = node.literals.setdefault(segment, _Node())
            node.routes.append(route)
        self._root = root
        return root

    def resolve(self, method: str, path: str) -> tuple[Callable, dict]:
        """Return ``(handler, params)``; literal segments beat ``{parameters}``."""
        segments = _split_path(path)
        if segments is None:
            raise NotFoundError("Not found")
        candidates: list[Route] = []

        def walk(node: _Node, position: int) -> None:
            if position == len(segments):
                candidates.extend(node.routes)
                return
            literal = node.literals.get(segments[position])
            if literal is not None:
                walk(literal, position + 1)
            if node.parameter is not None:
                walk(node.parameter, position + 1)

        walk(self._index(), 0)
        if not candidates:
            raise NotFoundError("Not found")
        wanted = method.upper()
        allowed: set[str] = set()
        best: Route | None = None
        for route in candidates:
            allowed.add(route.method)
            if route.method != wanted:
                continue
            if (best is None or route.literals > best.literals
                    or (route.literals == best.literals and route.index < best.index)):
                best = route
        if best is not None:
            params = best.match(path)
            if params is not None:
                return best.handler, params
        if allowed:
            raise MethodNotAllowedError(
                f"{wanted} is not supported here; use {', '.join(sorted(allowed))}"
            )
        raise NotFoundError("Not found")

    def describe(self) -> list[dict]:
        """Every registered route, for discovery and documentation tests."""
        return [
            {"method": route.method, "path": route.pattern,
             "summary": (route.handler.__doc__ or "").strip().split("\n")[0]}
            for route in sorted(self.routes, key=lambda item: (item.pattern, item.method))
        ]
