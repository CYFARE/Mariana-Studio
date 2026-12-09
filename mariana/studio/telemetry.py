"""In-process observability for the local Studio server.

The server is a single local process, so a database or an external metrics
stack would be disproportionate.  :class:`Telemetry` keeps bounded, lock-guarded
counters instead: request volume and status classes, fixed-bucket latency,
active/server-sent-event streams, and per-handler totals.  The HTTP layer feeds
it at the transport boundary and ``/api/metrics`` exposes the snapshot.

No query string, request body, header or error text is recorded.  Route labels
come from the handler's module and function name, so the endpoint costs a fixed
amount of memory even after a long session.  Streams are counted separately:
an SSE connection can live for hours and must not distort request latency.
"""

from __future__ import annotations

import threading
import time

MAX_ROUTES = 96
LATENCY_BUCKETS = (0.005, 0.025, 0.1, 0.5, 2.0, 10.0)
LATENCY_LABELS = ("5ms", "25ms", "100ms", "500ms", "2s", "10s", "over_10s")


def _route_label(route: str) -> str:
    """A short, stable, non-user-controlled label."""
    value = str(route or "").strip()
    return value[:80] or "unknown"


def _latency_index(seconds: float) -> int:
    for index, limit in enumerate(LATENCY_BUCKETS):
        if seconds <= limit:
            return index
    return len(LATENCY_BUCKETS)


class Telemetry:
    """Bounded request and stream counters for one Studio process."""

    def __init__(self):
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._requests = 0
        self._active_requests = 0
        self._server_errors = 0
        self._client_errors = 0
        self._statuses: dict[int, int] = {}
        self._latency = [0] * (len(LATENCY_BUCKETS) + 1)
        self._latency_total = 0.0
        self._latency_max = 0.0
        self._routes: dict[str, dict] = {}
        self._streams_opened = 0
        self._active_streams = 0

    # -- request lifecycle ----------------------------------------------
    def request_started(self) -> None:
        with self._lock:
            self._active_requests += 1

    def request_finished(self, route: str, method: str, status: int,
                         seconds: float, *, streamed: bool = False) -> None:
        """Record one completed request; ``streamed`` skips connection lifetime."""
        label = _route_label(route)
        duration = max(0.0, float(seconds or 0.0))
        try:
            status = int(status)
        except (TypeError, ValueError):
            status = 500
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            self._requests += 1
            self._statuses[status] = self._statuses.get(status, 0) + 1
            if status >= 500:
                self._server_errors += 1
            elif status >= 400:
                self._client_errors += 1
            if len(self._routes) >= MAX_ROUTES and label not in self._routes:
                label = "other"
            entry = self._routes.setdefault(label, {
                "route": label, "requests": 0, "errors": 0,
                "total_seconds": 0.0, "max_seconds": 0.0,
            })
            entry["requests"] += 1
            if status >= 500:
                entry["errors"] += 1
            if not streamed:
                self._latency[_latency_index(duration)] += 1
                self._latency_total += duration
                self._latency_max = max(self._latency_max, duration)
                entry["total_seconds"] += duration
                entry["max_seconds"] = max(entry["max_seconds"], duration)
            entry["method"] = str(method or "GET").upper()[:8]

    # -- streams ---------------------------------------------------------
    def stream_started(self) -> None:
        with self._lock:
            self._streams_opened += 1
            self._active_streams += 1

    def stream_finished(self) -> None:
        with self._lock:
            self._active_streams = max(0, self._active_streams - 1)

    def active_streams(self) -> int:
        """The number of live SSE connections, for admission control."""
        with self._lock:
            return self._active_streams

    # -- snapshot --------------------------------------------------------
    def snapshot(self) -> dict:
        """A JSON-safe copy; cheap enough for a health checker to poll."""
        with self._lock:
            uptime = max(0.0, time.monotonic() - self._started)
            routed = []
            for entry in self._routes.values():
                requests = entry["requests"]
                routed.append({
                    "method": entry.get("method", "GET"),
                    "route": entry["route"],
                    "requests": requests,
                    "errors": entry["errors"],
                    "average_seconds": round(entry["total_seconds"] / requests, 4)
                    if requests and entry["total_seconds"] else 0.0,
                    "max_seconds": round(entry["max_seconds"], 4),
                })
            routed.sort(key=lambda item: item["requests"], reverse=True)
            timed = sum(self._latency)
            return {
                "uptime_seconds": round(uptime, 3),
                "requests": self._requests,
                "active_requests": self._active_requests,
                "client_errors": self._client_errors,
                "server_errors": self._server_errors,
                "statuses": {str(code): count for code, count
                             in sorted(self._statuses.items())},
                "latency_seconds": {
                    "buckets": {label: count for label, count
                                in zip(LATENCY_LABELS, self._latency)},
                    "timed_requests": timed,
                    "average": round(self._latency_total / timed, 4) if timed else 0.0,
                    "max": round(self._latency_max, 4),
                },
                "streams": {"opened": self._streams_opened,
                            "active": self._active_streams},
                "routes": routed[:MAX_ROUTES],
            }


__all__ = ["LATENCY_BUCKETS", "LATENCY_LABELS", "MAX_ROUTES", "Telemetry"]
