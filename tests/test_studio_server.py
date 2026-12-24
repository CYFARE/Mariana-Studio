"""The HTTP transport: request security, the error contract, headers and event streams."""

from __future__ import annotations

import http.client
import json
import types
import urllib.error
import urllib.request

import pytest

from mariana.studio import server as studio_server
from mariana.studio.server import (
    _hostname,
    _is_loopback_host,
    _open_studio_window,
    _require_bind_permission,
    make_server,
    run,
)
from tests.helpers import read_events, request, request_error, studio


@pytest.fixture()
def server(tmp_path):
    with studio(tmp_path) as (instance, base):
        yield instance, base


def raw(base, method, path, body=None, headers=None):
    """Send a request with exact headers; returns ``(status, headers, body bytes)``."""
    host, port = base.rsplit("//", 1)[1].split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=15)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_the_transport_disables_nagle_and_buffers_writes(server):
    instance, _ = server
    handler = instance.RequestHandlerClass
    assert handler.disable_nagle_algorithm is True
    assert handler.wbufsize >= 8192
    assert instance.request_queue_size >= 64


def test_keep_alive_serialises_buffered_responses(server):
    _, base = server
    host, port = base.rsplit("//", 1)[1].split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=15)
    try:
        for _ in range(4):
            connection.request("GET", "/api/state")
            response = connection.getresponse()
            assert response.status == 200
            assert json.loads(response.read())["name"] == "Mariana Studio"
        connection.request("HEAD", "/api/state")
        response = connection.getresponse()
        assert response.status == 200 and response.read() == b""
    finally:
        connection.close()


def test_other_web_pages_cannot_drive_studio(server):
    _, base = server
    json_headers = {"Content-Type": "application/json"}
    forbidden = [
        ("POST", "/api/jobs/clear", b"{}", {**json_headers, "Origin": "http://evil.example"}),
        ("GET", "/api/state", None, {"Origin": "http://evil.example"}),
        ("POST", "/api/jobs/clear", b"{}", {**json_headers, "Origin": "null"}),
        ("POST", "/api/jobs/clear", b"{}", {**json_headers, "Sec-Fetch-Site": "cross-site"}),
        ("GET", "/api/state", None, {"Host": "attacker.example"}),       # DNS rebinding
        ("GET", "/api/state", None, {"Host": "attacker.example:8765"}),
        ("OPTIONS", "/api/train", None, {"Origin": "http://evil.example",
                                         "Access-Control-Request-Method": "POST"}),
    ]
    for method, path, body, headers in forbidden:
        status, response_headers, payload = raw(base, method, path, body, headers)
        assert status == 403, (method, path, headers)
        assert json.loads(payload)["code"] == "forbidden"
        assert "Access-Control-Allow-Origin" not in response_headers
    status, _, payload = raw(base, "POST", "/api/jobs/clear", b"{}", {"Content-Type": "text/plain"})
    assert status == 400 and "application/json" in json.loads(payload)["error"]
    status, _, payload = raw(base, "POST", "/api/jobs/clear", b"x=1",
                             {"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 400  # an HTML form cannot post here either

    allowed = [
        ("POST", "/api/jobs/clear", b"{}", {**json_headers, "Origin": base}),
        ("POST", "/api/jobs/clear", b"{}", {**json_headers, "Sec-Fetch-Site": "same-origin"}),
        ("POST", "/api/jobs/clear", None, {"Content-Length": "0"}),
        ("GET", "/api/state", None, {"Host": f"localhost:{base.rsplit(':', 1)[1]}"}),
    ]
    for method, path, body, headers in allowed:
        assert raw(base, method, path, body, headers)[0] == 200, headers
    assert _hostname("[::1]:8765") == "::1" and _hostname("LOCALHOST:80") == "localhost"
    assert _hostname("127.0.0.1") == "127.0.0.1"


def test_errors_share_one_shape_and_never_leak_tracebacks(server, monkeypatch, capsys):
    instance, base = server
    assert request_error(base + "/api/unknown") == (404, {"error": "Not found", "code": "not_found"})
    status, body = request_error(base + "/api/train")
    assert status == 405 and body["code"] == "method_not_allowed" and "use POST" in body["error"]
    status, _, payload = raw(base, "POST", "/api/models/endpoints", b"{broken", {"Content-Type": "application/json"})
    assert status == 400 and json.loads(payload) == {"error": "Invalid JSON", "code": "bad_request"}
    status, _, payload = raw(base, "POST", "/api/models/endpoints", None,
                             {"Content-Type": "application/json", "Content-Length": "99999999"})
    assert status == 413 and json.loads(payload)["code"] == "too_large"
    status, body = request_error(base + "/api/corpus/inspect", {"path": "/definitely/not/here"})
    assert status == 400 and "does not exist" in body["error"]  # a service ValueError

    def explode():
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(instance.app.training, "state", explode)
    status, body = request_error(base + "/api/job")
    assert status == 500 and body["code"] == "server_error"
    assert "secret internal detail" not in json.dumps(body)
    assert "Retry the request" in body["error"]
    assert len(body["detail"]["request_id"]) == 16
    assert "Traceback" not in json.dumps(body)
    assert "Traceback" in capsys.readouterr().err  # the operator still gets it on stderr


def test_responses_carry_security_headers(server):
    _, base = server
    status, headers, body = raw(base, "GET", "/api/state")
    assert status == 200 and headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert "microphone=(self)" in headers["Permissions-Policy"]
    assert "camera=(self)" in headers["Permissions-Policy"]
    assert "display-capture=(self)" in headers["Permissions-Policy"]
    assert len(headers["X-Request-ID"]) == 16
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    status, headers, body = raw(base, "HEAD", "/api/state")
    assert status == 200 and body == b"" and int(headers["Content-Length"]) > 0
    status, headers, _ = raw(base, "GET", "/api/agents/spec/aml")
    assert headers["Content-Type"].startswith("text/markdown")
    assert headers["Content-Security-Policy"] == "default-src 'none'"
    assert "Server" not in headers or "Python" not in headers["Server"]


def test_health_and_metrics_expose_runtime_state_without_input_data(server):
    _, base = server
    request(base + "/api/state")
    health = request(base + "/api/health")
    assert health["status"] == "ok" and health["version"]
    assert health["requests"] >= 1 and health["active_streams"] >= 0
    metrics = request(base + "/api/metrics")
    assert metrics["requests"] >= 2
    assert metrics["statuses"]["200"] >= 2
    assert any(item["route"] == "system.read_state" for item in metrics["routes"])
    encoded = json.dumps(metrics)
    assert "/api/" not in encoded and "Authorization" not in encoded

    _, headers, _ = raw(base, "GET", "/api/health",
                        headers={"X-Request-ID": "operator-check-1"})
    assert headers["X-Request-ID"] == "operator-check-1"


def test_a_non_loopback_bind_requires_an_explicit_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_ALLOW_REMOTE", raising=False)
    for host in ("", "0.0.0.0", "::", "192.168.1.5"):
        with pytest.raises(SystemExit, match="allow-remote"):
            _require_bind_permission(host, False)
        with pytest.raises(SystemExit, match="allow-remote"):
            make_server(host, 0, tmp_path)
    with pytest.raises(SystemExit, match="allow-remote"):
        run("0.0.0.0", 0, open_browser=False)
    _require_bind_permission("0.0.0.0", True)
    _require_bind_permission("127.0.0.42", False)
    _require_bind_permission("::1", False)
    assert _is_loopback_host("127.0.0.42") and _is_loopback_host("::1")
    assert _is_loopback_host("localhost") and not _is_loopback_host("192.168.1.5")
    assert not _is_loopback_host("") and not _is_loopback_host("0.0.0.0")
    monkeypatch.setenv("MARIANA_ALLOW_REMOTE", "1")
    _require_bind_permission("0.0.0.0", False)


def test_run_passes_an_explicit_data_root_to_make_server(monkeypatch, tmp_path):
    captured = {}

    class FakeApp:
        def __init__(self):
            self.updates = types.SimpleNamespace(start=lambda: None)

    class FakeServer:
        def __init__(self):
            self.app = FakeApp()
            self.server_address = ("127.0.0.1", 0)

        def serve_forever(self, poll_interval=0.05):
            raise KeyboardInterrupt

        def shutdown(self):
            pass

        def server_close(self):
            pass

    def fake_make_server(host, port, root=None, allow_remote=False):
        captured.update(host=host, port=port, root=root, allow_remote=allow_remote)
        return FakeServer()

    monkeypatch.setattr(studio_server, "make_server", fake_make_server)
    monkeypatch.setattr(studio_server, "_warm_start", lambda app: None)
    monkeypatch.setattr(studio_server, "_check_dependencies", lambda app: None)
    monkeypatch.setattr(studio_server, "_resume_interrupted", lambda app: None)
    run("127.0.0.1", 0, open_browser=False, root=tmp_path)
    assert captured == {"host": "127.0.0.1", "port": 0, "root": tmp_path,
                        "allow_remote": False}


def test_studio_opens_in_an_app_window_when_chromium_is_available(monkeypatch):
    calls = []
    monkeypatch.setattr(studio_server, "system_chromium", lambda: "/opt/chrome")
    monkeypatch.setattr(
        studio_server.subprocess, "Popen",
        lambda command, **options: calls.append((command, options)) or object(),
    )
    opened = []
    monkeypatch.setattr(studio_server.webbrowser, "open", opened.append)
    _open_studio_window("http://127.0.0.1:8765")
    assert calls[0][0] == ["/opt/chrome", "--app=http://127.0.0.1:8765"]
    assert calls[0][1]["stdin"] is studio_server.subprocess.DEVNULL
    assert opened == []


def test_studio_falls_back_to_a_browser_tab_without_chromium(monkeypatch):
    monkeypatch.setattr(studio_server, "system_chromium", lambda: "")
    opened = []
    monkeypatch.setattr(studio_server.webbrowser, "open", opened.append)
    _open_studio_window("http://127.0.0.1:8765")
    assert opened == ["http://127.0.0.1:8765"]


def test_studio_falls_back_when_the_app_window_cannot_launch(monkeypatch):
    monkeypatch.setattr(studio_server, "system_chromium", lambda: "/opt/chrome")

    def fail(*_args, **_kwargs):
        raise OSError("browser is missing")

    monkeypatch.setattr(studio_server.subprocess, "Popen", fail)
    opened = []
    monkeypatch.setattr(studio_server.webbrowser, "open", opened.append)
    _open_studio_window("http://127.0.0.1:8765")
    assert opened == ["http://127.0.0.1:8765"]


def test_studio_cli_exposes_the_remote_bind_opt_in():
    from mariana.cli import parse_args

    assert parse_args(["studio", "--allow-remote"]).allow_remote is True
    assert parse_args(["studio"]).allow_remote is False


def test_event_streams_send_the_current_state_first(server):
    instance, base = server
    (first,) = read_events(base + "/api/events", limit=1)
    assert first["job"] is None and isinstance(first["version"], int)
    (jobs,) = read_events(base + "/api/jobs/events", limit=1)
    assert jobs["jobs"] == []
    job = instance.app.jobs.create("download", "Visible")
    assert read_events(base + "/api/jobs/events", limit=1)[0]["jobs"][0]["id"] == job.id


def test_the_server_owns_and_closes_its_services(tmp_path):
    with studio(tmp_path) as (instance, base):
        assert instance.manager is instance.app.training and instance.gateway is instance.app.gateway
        assert instance.agents is instance.app.agents and instance.app.port == instance.server_address[1]
        assert request(base + "/api/state")["root"] == str(tmp_path)
    assert instance.app.jobs._closed is True
    assert instance.app.agents._stop.is_set()
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(base + "/api/state", timeout=2)
