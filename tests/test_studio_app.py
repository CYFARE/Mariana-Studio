"""The Studio service container: shutdown releases models exactly once."""

from __future__ import annotations

import pytest

from mariana.studio.app import Studio


def test_close_stops_the_monitor_and_gateway_once(tmp_path, monkeypatch):
    app = Studio(tmp_path)
    calls = []

    monitor_close, gateway_close = app.monitor.close, app.gateway.close

    def close_monitor():
        calls.append("monitor")
        monitor_close()

    def close_gateway():
        calls.append("gateway")
        gateway_close()

    monkeypatch.setattr(app.monitor, "close", close_monitor)
    monkeypatch.setattr(app.gateway, "close", close_gateway)
    app.close()
    app.close()
    assert calls == ["monitor", "gateway"]


def test_services_register_once_and_close_through_the_registry(tmp_path, monkeypatch):
    app = Studio(tmp_path)
    names = app.service_names()
    assert names[0] == "telemetry"
    assert {"monitor", "gateway", "ide", "browser", "lessons"} <= set(names)
    assert len(names) == len(set(names))
    closed = []
    monkeypatch.setattr(app.lessons, "close", lambda: closed.append("lessons"))
    with pytest.raises(RuntimeError, match="already defined"):
        app._service("monitor", object())
    app.close()
    assert closed == ["lessons"]
