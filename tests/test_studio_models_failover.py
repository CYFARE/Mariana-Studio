"""Provider failover chains and the persisted circuit breaker."""

from __future__ import annotations

import pytest

from mariana.studio.models.failover import (
    FailoverRegistry, classify_failure, error_message,
)


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


def test_classify_failure_categories():
    assert classify_failure("HTTP 402: insufficient quota") == "deterministic"
    assert classify_failure("invalid api key") == "deterministic"
    assert classify_failure("model not found") == "deterministic"
    assert classify_failure("HTTP 429: rate limit exceeded") == "transient"
    assert classify_failure("connection reset by peer") == "transient"
    assert classify_failure("HTTP 503 service unavailable") == "transient"
    assert classify_failure("HTTP 503: Service Unavailable") == "transient"
    assert classify_failure("context length exceeded") == "invalid"
    assert classify_failure(ValueError("messages must be a list")) == "invalid"


def test_error_message_redacts_secrets():
    message = error_message("Authorization: Bearer sk-secret-1234567890 failed")
    assert "sk-secret" not in message


def test_chain_deduplicates_and_respects_settings(tmp_path):
    registry = FailoverRegistry(tmp_path, settings=lambda: {"model_failover": {
        "models": ["second", "third", "second"]}})
    try:
        assert registry.chain("first") == ["first", "second", "third"]
        assert registry.chain("first", ["fallback", "first"]) == [
            "first", "fallback", "second", "third"]
        disabled = FailoverRegistry(
            tmp_path, settings=lambda: {"model_failover": {"enabled": False}})
        assert disabled.chain("first", ["second"]) == ["first"]
        assert registry.chain("") == []
    finally:
        registry.close()


def test_deterministic_failure_trips_immediately_transient_after_soft_trip(tmp_path):
    clock = Clock()
    registry = FailoverRegistry(tmp_path, settings=lambda: {"model_failover": {
        "soft_trip": 3}}, clock=clock)
    try:
        registry.mark_failure("paid", "insufficient quota")
        assert registry.available("paid") is False
        state = registry.state("paid")
        assert state["trips"] == 1
        # 60s backoff first, then 5m on the second trip.
        clock.now += 61
        assert registry.available("paid") is True
        registry.mark_failure("paid", "insufficient quota")
        assert registry.available("paid") is False
        assert registry.state("paid")["trips"] == 2
        clock.now += 301
        assert registry.available("paid") is True

        for _ in range(2):
            registry.mark_failure("flaky", "rate limit")
            assert registry.available("flaky") is True
        registry.mark_failure("flaky", "rate limit")
        assert registry.available("flaky") is False

        registry.mark_success("flaky")
        assert registry.state("flaky")["fails"] == 0
        assert registry.available("flaky") is True
    finally:
        registry.close()


def test_cooldown_override_health_reset_and_persistence(tmp_path):
    clock = Clock()
    settings = {"model_failover": {"cooldown_seconds": 120}}
    registry = FailoverRegistry(tmp_path, settings=lambda: settings, clock=clock)
    try:
        registry.mark_failure("down", "HTTP 402 insufficient quota")
        health = registry.health()
        assert health["models"][0]["model"] == "down"
        assert health["models"][0]["open"] is True
        assert health["models"][0]["open_for_seconds"] == 120.0
    finally:
        registry.close()

    reopened = FailoverRegistry(tmp_path, settings=lambda: settings, clock=clock)
    try:
        assert reopened.state("down")["last_error"]
        assert reopened.available("down") is False
        reopened.reset("down")
        assert reopened.available("down") is True
        assert reopened.health()["models"] == []
    finally:
        reopened.close()


def test_gateway_stream_walks_failover_and_records_telemetry(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from mariana.studio.models import gateway as gateway_module
    from mariana.studio.models.gateway import ModelGateway
    from mariana.studio.models.telemetry import ModelTelemetry

    gateway = ModelGateway(tmp_path, settings=lambda: {"model_failover": {
        "models": ["fallback"]}})
    telemetry = ModelTelemetry(tmp_path)
    gateway.telemetry = telemetry

    def prepare(config, cancelled=None):
        model = str(config.get("model") or "")
        entry = {"id": model, "name": model.title(), "path": model,
                 "kind_label": "Fake", "kind": "openai", "runtime": "fake",
                 "available": True, "detail": {}}
        request = SimpleNamespace(
            messages=config.get("messages") or [], max_tokens=16, temperature=0.2,
            top_p=0.95, top_k=0, device="cpu", cancelled=cancelled or threading.Event())
        return entry, request

    def backend(_gateway, entry, _request):
        if entry["id"] == "primary":
            raise RuntimeError("HTTP 402 insufficient quota")
        yield {"type": "delta", "text": "fallback reply"}
        yield {"type": "done", "reply": "fallback reply",
               "usage": {"prompt_tokens": 3, "completion_tokens": 2}, "elapsed": 0.01}

    monkeypatch.setattr(gateway, "prepare", prepare)
    monkeypatch.setitem(gateway_module.BACKENDS, "fake", backend)
    try:
        events = list(gateway.stream({
            "model": "primary", "messages": [{"role": "user", "content": "hi"}],
            "telemetry_lane": "ide"}))
        assert events[-1]["type"] == "done"
        assert events[-1]["served_by"] == "fallback"
        assert any(event.get("type") == "status"
                   and "trying fallback" in str(event.get("message")) for event in events)
        assert gateway.failover.available("primary") is False
        assert telemetry.flush(timeout=3.0) is True
        summary = telemetry.summary(days=1)
        assert summary["totals"]["calls"] == 2
        calls = telemetry.calls()
        assert {item["status"] for item in calls["calls"]} == {"ok", "error"}
    finally:
        telemetry.close()
        gateway.failover.close()
        gateway.close()


def test_gateway_single_model_failure_trips_breaker_and_fallback_drops_checkpoint(
        tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from mariana.studio.models import gateway as gateway_module
    from mariana.studio.models.gateway import ModelGateway

    gateway = ModelGateway(tmp_path, settings=lambda: {"model_failover": {
        "models": ["fallback"]}})
    seen = []

    def prepare(config, cancelled=None):
        seen.append(dict(config))
        model = str(config.get("model") or config.get("checkpoint") or "")
        entry = {"id": model, "name": model.title(), "path": model,
                 "kind_label": "Fake", "kind": "openai", "runtime": "fake",
                 "available": True, "detail": {}}
        request = SimpleNamespace(
            messages=config.get("messages") or [], max_tokens=16, temperature=0.2,
            top_p=0.95, top_k=0, device="cpu",
            cancelled=cancelled or threading.Event())
        return entry, request

    def backend(_gateway, entry, _request):
        if entry["id"] != "fallback":
            raise RuntimeError("HTTP 402 insufficient quota")
        yield {"type": "delta", "text": "fallback reply"}
        yield {"type": "done", "reply": "fallback reply"}

    monkeypatch.setattr(gateway, "prepare", prepare)
    monkeypatch.setitem(gateway_module.BACKENDS, "fake", backend)
    solo = ModelGateway(tmp_path / "solo", settings=lambda: {"model_failover": {
        "models": []}})
    try:
        events = list(gateway.stream({
            "checkpoint": "local.pt", "messages": [{"role": "user", "content": "hi"}]}))
        assert events[-1]["served_by"] == "fallback"
        assert seen[0].get("checkpoint") == "local.pt"
        assert "checkpoint" not in seen[1]
        assert gateway.failover.available("local.pt") is False

        monkeypatch.setattr(solo, "prepare", prepare)
        with pytest.raises(RuntimeError, match="insufficient quota"):
            list(solo.stream({"model": "only",
                              "messages": [{"role": "user", "content": "hi"}]}))
        assert solo.failover.available("only") is False
    finally:
        solo.failover.close()
        solo.close()
        gateway.failover.close()
        gateway.close()


def test_health_reports_closed_models_after_expiry(tmp_path):
    clock = Clock()
    registry = FailoverRegistry(tmp_path, clock=clock)
    try:
        registry.mark_failure("temp", "connection timed out")
        registry.mark_failure("temp", "connection timed out")
        registry.mark_failure("temp", "connection timed out")
        assert registry.available("temp") is False
        clock.now += 61
        health = registry.health()
        assert health["models"][0]["open"] is False
    finally:
        registry.close()
