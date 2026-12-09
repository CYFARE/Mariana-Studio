"""The in-process telemetry counters exposed by /api/health and /api/metrics."""

from __future__ import annotations

import pytest

from mariana.studio.telemetry import MAX_ROUTES, Telemetry


def test_requests_latency_errors_and_streams_are_counted():
    telemetry = Telemetry()
    for seconds in (0.001, 0.04, 1.5):
        telemetry.request_started()
        telemetry.request_finished("chat.stream_chat", "POST", 200, seconds)
    telemetry.request_finished("system.read_state", "GET", 404, 0.002)
    telemetry.request_finished("system.read_health", "GET", 503, 0.003)
    telemetry.stream_started()
    telemetry.stream_started()
    telemetry.stream_finished()

    snapshot = telemetry.snapshot()
    assert snapshot["requests"] == 5
    assert snapshot["active_requests"] == 0
    assert snapshot["client_errors"] == 1 and snapshot["server_errors"] == 1
    assert snapshot["statuses"] == {"200": 3, "404": 1, "503": 1}
    assert snapshot["latency_seconds"]["timed_requests"] == 5
    assert snapshot["latency_seconds"]["buckets"]["5ms"] == 3
    assert snapshot["latency_seconds"]["buckets"]["100ms"] == 1
    assert snapshot["latency_seconds"]["buckets"]["2s"] == 1
    assert snapshot["latency_seconds"]["max"] == 1.5
    assert snapshot["streams"] == {"opened": 2, "active": 1}
    routes = {item["route"]: item for item in snapshot["routes"]}
    assert routes["chat.stream_chat"]["requests"] == 3
    assert routes["chat.stream_chat"]["average_seconds"] == pytest.approx(0.5137, abs=0.0001)


def test_a_stream_lifetime_does_not_enter_request_latency():
    telemetry = Telemetry()
    telemetry.request_started()
    telemetry.request_finished("events.stream", "GET", 200, 3600.0, streamed=True)
    snapshot = telemetry.snapshot()
    assert snapshot["latency_seconds"]["timed_requests"] == 0
    assert snapshot["latency_seconds"]["max"] == 0.0
    assert snapshot["statuses"] == {"200": 1}


def test_route_cardinality_is_bounded():
    telemetry = Telemetry()
    for index in range(MAX_ROUTES + 20):
        telemetry.request_finished(f"route-{index}", "GET", 200, 0.001)
    snapshot = telemetry.snapshot()
    assert len(snapshot["routes"]) <= MAX_ROUTES
    assert any(item["route"] == "other" for item in snapshot["routes"])
    assert snapshot["requests"] == MAX_ROUTES + 20
