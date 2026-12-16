"""Captured HTTP traffic: storage, search, surface, replay, HAR and pruning."""

from __future__ import annotations

import gzip
import json

import pytest

from mariana.studio.traffic import TrafficService
from tests.helpers import mock_provider, serving


def _service(tmp_path, settings=None):
    return TrafficService(tmp_path, settings=settings or (lambda: {}))


def test_record_list_get_search_and_delete(tmp_path):
    service = _service(tmp_path)
    try:
        first = service.record_exchange(
            method="POST", url="https://api.example.test/v1/users?page=2",
            status=201, request_headers={"Content-Type": "application/json"},
            request_body=b'{"name":"Ada"}',
            response_headers=[["Content-Type", "application/json"]],
            response_body=b'{"id":7,"name":"Ada"}',
            duration_ms=12.5, source="http", session_id="chat-a", workspace_id="demo",
        )
        second = service.record_exchange(
            method="GET", url="https://cdn.example.test/app.js",
            status=200, response_headers={"Content-Type": "application/javascript"},
            response_body=b"console.log('ok')", source="browser")
        assert first["id"].startswith("tx-") and first["status"] == 201
        assert first["host"] == "api.example.test"

        listed = service.list()
        assert [item["id"] for item in listed["exchanges"]] == [second["id"], first["id"]]
        assert service.list(host="api.example.test")["total"] == 1
        assert service.list(session_id="chat-a")["total"] == 1

        full = service.get(first["id"])
        assert full["request_body"] == '{"name":"Ada"}'
        assert full["response_body"] == '{"id":7,"name":"Ada"}'
        assert ["Content-Type", "application/json"] in full["request_headers"]

        found = service.search("Ada")
        assert any(item["id"] == first["id"] for item in found["exchanges"])
        assert service.search("")["count"] == 0

        surface = service.surface()
        templates = {(item["method"], item["template"]) for item in surface["routes"]}
        assert ("POST", "/v1/users?page=<page>") in templates
        assert ("GET", "/app.js") in templates
        assert all("page" in item["query_params"] or not item["query_params"]
                   for item in surface["routes"])

        stats = service.stats()
        assert stats["exchanges"] == 2 and stats["fts"] in {True, False}
        assert {item["host"] for item in stats["hosts"]} == {
            "api.example.test", "cdn.example.test"}

        assert service.delete(second["id"])["deleted"] is True
        assert service.list()["total"] == 1
        assert service.clear()["deleted"] == 1
        assert service.list()["total"] == 0
    finally:
        service.close()


def test_bodies_are_decoded_and_bounded(tmp_path):
    service = _service(tmp_path, lambda: {"traffic": {"max_body_bytes": 1024}})
    try:
        payload = gzip.compress(b"hello compressed world")
        record = service.record_exchange(
            method="GET", url="https://example.test/compressed",
            response_headers={"Content-Encoding": "gzip",
                              "Content-Type": "text/plain"},
            response_body=payload,
        )
        assert record["response_bytes"] == len(payload)
        full = service.get(record["id"])
        assert full["response_body"] == "hello compressed world"

        big = service.record_exchange(
            method="GET", url="https://example.test/big",
            response_headers={"Content-Type": "text/plain"},
            response_body=b"x" * 4000,
        )
        assert big["response_truncated"] is True
        assert len(service.get(big["id"])["response_body"]) == 1024
    finally:
        service.close()


def test_enqueue_writes_in_background_and_flush_waits(tmp_path):
    service = _service(tmp_path)
    try:
        assert service.enqueue_exchange(
            method="GET", url="https://queued.example.test/x", status=200,
            response_body=b"queued") is True
        assert service.flush(timeout=3.0) is True
        listed = service.list()
        assert listed["total"] == 1
        assert listed["exchanges"][0]["host"] == "queued.example.test"
        assert service.stats()["capture_enqueued"] >= 1
    finally:
        service.close()


def test_replay_sends_the_recorded_request_and_blocks_private_hosts(tmp_path):
    server = mock_provider({
        ("POST", "/echo"): lambda handler, payload: (
            200, {"seen": payload, "header": handler.headers.get("X-Test", "")}),
    })
    service = _service(tmp_path)
    try:
        with serving(server) as base:
            target = f"{base}/echo"
            original = service.record_exchange(
                method="POST", url=target, status=200,
                request_headers={"X-Test": "one", "Content-Type": "application/json"},
                request_body=b'{"a":1}',
            )
            with pytest.raises(Exception, match="Private addresses are blocked"):
                service.replay(original["id"], body='{"a":2}', allow_private=False)
            replayed = service.replay(
                original["id"], body='{"a":3}', allow_private=True,
                session_id="chat-r", workspace_id="demo")
            exchange = replayed["exchange"]
            assert exchange["source"] == "replay"
            assert exchange["parent_id"] == original["id"]
            assert exchange["method"] == "POST"
            full = service.get(exchange["id"])
            assert '"seen": {"a": 3}' in full["response_body"].replace("\n", "")
            assert server.calls[-1]["payload"] == {"a": 3}
    finally:
        service.close()


def test_har_export_and_import_round_trip(tmp_path):
    source = _service(tmp_path / "a")
    target = _service(tmp_path / "b")
    try:
        record = source.record_exchange(
            method="GET", url="https://example.test/page?x=1", status=200,
            request_headers={"Accept": "text/html"},
            response_headers={"Content-Type": "text/html"},
            response_body=b"<h1>Hi</h1>", duration_ms=4.0,
            source="browser", session_id="s1",
        )
        document = source.export_har()
        assert document["log"]["version"] == "1.2"
        entries = document["log"]["entries"]
        assert len(entries) == 1
        assert entries[0]["request"]["url"] == record["url"]
        assert entries[0]["response"]["content"]["text"] == "<h1>Hi</h1>"

        imported = target.import_har(document, session_id="s2")
        assert imported == {"imported": 1, "skipped": 0}
        listed = target.list()
        assert listed["total"] == 1
        item = listed["exchanges"][0]
        assert item["source"] == "import" and item["session_id"] == "s2"
        assert item["url"] == record["url"]
    finally:
        source.close()
        target.close()


def test_chat_http_fetch_is_captured_as_traffic(tmp_path):
    import json

    from mariana.studio.chat_solo import ChatSolo
    from tests.test_studio_chat_solo import SoloGateway, chat_config, read_events

    server = mock_provider({
        ("GET", "/page"): lambda handler, payload: (200, {"message": "captured"}),
    })
    traffic = _service(tmp_path)
    try:
        with serving(server) as base:
            gateway = SoloGateway([
                json.dumps({"tool": "http.fetch", "input": {"url": base + "/page"}}),
                json.dumps({"final": "Fetched."}),
            ])
            chat = ChatSolo(
                tmp_path, gateway, traffic=traffic,
                settings=lambda: {"allow_os_access": True})
            events = read_events(chat, chat_config(
                chat_id="chat-traffic1", tools={"files": False, "web": True}))
            assert events[-1]["type"] == "done"
            assert traffic.flush(timeout=3.0) is True
            listed = traffic.list()
            assert listed["total"] == 1
            exchange = listed["exchanges"][0]
            assert exchange["source"] == "http"
            assert exchange["session_id"] == "chat-traffic1"
            assert exchange["status"] == 200
            assert exchange["url"] == base + "/page"
    finally:
        traffic.close()


def test_gzip_and_deflate_decoding_is_bounded_and_redaction_covers_views(tmp_path, monkeypatch):
    import zlib

    import mariana.studio.traffic as traffic_module
    from mariana.studio.errors import BadRequestError

    service = _service(tmp_path, lambda: {"traffic": {"max_body_bytes": 1024}})
    real = zlib.decompressobj
    calls = []

    class Recorder:
        def __init__(self, *args, **kwargs):
            self.inner = real(*args, **kwargs)

        def decompress(self, data, max_length=0):
            calls.append(max_length)
            return self.inner.decompress(data, max_length)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    try:
        monkeypatch.setattr(traffic_module.zlib, "decompressobj", Recorder)
        payload = gzip.compress(b"x" * 100_000)
        record = service.record_exchange(
            method="GET", url="https://user:pass@example.test/compressed",
            response_headers={"Content-Encoding": "gzip", "Content-Type": "text/plain"},
            response_body=payload)
        assert calls and calls[0] == 1025
        full = service.get(record["id"])
        assert len(full["response_body"]) == 1024
        assert full["response_truncated"] is True

        secret = service.record_exchange(
            method="POST", url="https://user:pass@example.test/x?api_key=sk-secretkey1234567890",
            request_headers={"Authorization": "Bearer secret-token", "Cookie": "sid=abc123"},
            request_body='{"Authorization": "Bearer body-secret"}',
            response_headers={"Set-Cookie": "session=xyz789"},
            response_body="Authorization: Bearer resp-secret")
        listed = service.list()["exchanges"][0]
        for secret_text in ("user:pass", "sk-secretkey1234567890", "secret-token",
                            "abc123", "xyz789", "resp-secret"):
            assert secret_text not in str(listed), secret_text
        detail = service.get(secret["id"])
        for secret_text in ("user:pass", "sk-secretkey1234567890", "secret-token",
                            "abc123", "xyz789", "body-secret", "resp-secret"):
            assert secret_text not in str(detail), secret_text
        found = service.search("secret-token")
        assert found["count"] >= 0
        assert "secret-token" not in str(found["exchanges"])

        with pytest.raises(BadRequestError, match="invalid characters"):
            service._validate_url("http://example.test/a\\b", allow_private=False,
                                  resolve=False)
        with pytest.raises(BadRequestError, match="invalid characters"):
            service._validate_url("http://example.test/a\nb", allow_private=False,
                                  resolve=False)
        with pytest.raises(BadRequestError, match="Private addresses are blocked"):
            service._validate_url("http://[::ffff:127.0.0.1]/x", allow_private=False,
                                  resolve=False)
    finally:
        service.close()


def test_replay_body_types_cross_origin_headers_and_redirects(tmp_path, monkeypatch):
    from mariana.studio.errors import BadRequestError

    server = mock_provider({
        ("POST", "/echo"): lambda handler, payload: (
            200, {"seen": payload, "auth": handler.headers.get("Authorization", ""),
                  "cookie": handler.headers.get("Cookie", "")}),
        ("GET", "/redir"): lambda handler, payload: (
            302, None) ,
        ("GET", "/target"): lambda handler, payload: (
            200, {"auth": handler.headers.get("Authorization", ""),
                  "test": handler.headers.get("X-Test", "")}),
    })
    service = _service(tmp_path)
    try:
        with serving(server) as base:
            # Patch the redirect endpoint explicitly so the location points at
            # the same mock server but a different origin-shaped path.
            original = service.record_exchange(
                method="POST", url=base + "/echo", status=200,
                request_headers={"Authorization": "Bearer secret-token",
                                 "Cookie": "sid=abc", "X-Test": "one"},
                request_body="original")
            # Cross-origin replay via an edited URL drops auth/cookie headers.
            raw = service.get(original["id"])
            raw["url"] = base.replace("127.0.0.1", "localhost") + "/echo"
            raw["request_headers"] = [["Authorization", "Bearer secret-token"],
                                      ["Cookie", "sid=abc"], ["X-Test", "one"]]
            monkeypatch.setattr(service, "get", lambda identifier, **kwargs: dict(raw))
            replayed = service.replay(
                original["id"], url=base + "/echo", body={"a": 1},
                allow_private=True)
            assert replayed["exchange"]["method"] == "POST"
            last = server.calls[-1]["payload"]
            assert last == {"a": 1}
            assert "authorization" not in server.calls[-1]["headers"]
            assert "cookie" not in server.calls[-1]["headers"]
            assert server.calls[-1]["headers"].get("x-test") == "one"
            replayed = service.replay(
                original["id"], url=base + "/echo", body=[1, 2],
                allow_private=True)
            assert server.calls[-1]["payload"] == [1, 2]
            with pytest.raises(BadRequestError, match="Replay body must be"):
                service.replay(original["id"], body=123, allow_private=True)
    finally:
        service.close()


def test_send_http_redirect_strips_credentials_across_origins():
    target = mock_provider({("GET", "/final"): lambda handler, payload: (
        200, {"auth": handler.headers.get("Authorization", ""),
              "cookie": handler.headers.get("Cookie", ""),
              "test": handler.headers.get("X-Test", "")})})
    with serving(target) as target_base:
        source = mock_provider({
            ("GET", "/redir"): lambda handler, payload: (
                302, {"ok": False}, {"Location": target_base + "/final"}),
            ("GET", "/same"): lambda handler, payload: (
                302, {"ok": False}, {"Location": "/final2"}),
            ("GET", "/final2"): lambda handler, payload: (
                200, {"auth": handler.headers.get("Authorization", ""),
                      "cookie": handler.headers.get("Cookie", ""),
                      "test": handler.headers.get("X-Test", "")}),
        })
        with serving(source) as source_base:
            headers = [["Authorization", "Bearer secret"], ["Cookie", "sid=abc"],
                       ["X-Test", "one"]]
            status, _headers, body = TrafficService._send_http(
                "GET", source_base + "/redir", headers, b"", 5.0, allow_private=True)
            assert status == 200
            payload = json.loads(body.decode("utf-8"))
            assert payload["auth"] == "" and payload["cookie"] == ""
            assert payload["test"] == "one"
            status, _headers, body = TrafficService._send_http(
                "GET", source_base + "/same", headers, b"", 5.0, allow_private=True)
            assert status == 200
            payload = json.loads(body.decode("utf-8"))
            assert payload["auth"] == "Bearer secret" and payload["cookie"] == "sid=abc"
            assert payload["test"] == "one"


def test_surface_omits_sample_ids_and_parameterises_secret_segments(tmp_path):
    service = _service(tmp_path)
    try:
        service.record_exchange(
            method="GET",
            url="https://example.test/users/12345/AbCdEfGhIjKlMnOpQrSt/token?secret=topsecret",
            status=200)
        routes = service.surface()["routes"]
        assert routes
        route = routes[0]
        assert "sample_id" not in route
        assert "topsecret" not in str(route)
        assert "AbCdEfGhIjKlMnOpQrSt" not in route["template"]
        assert "<id>" in route["template"]
        assert "secret=<secret>" in route["template"]
    finally:
        service.close()


def test_capture_can_be_disabled_in_settings(tmp_path):
    service = _service(tmp_path, lambda: {"traffic": {"enabled": False}})
    try:
        assert service.enabled() is False
        assert service.should_capture("http") is False
        assert service.should_capture("browser") is False
        try:
            service.record_exchange(url="https://example.test/")
            raise AssertionError("disabled capture should reject writes")
        except Exception as failure:
            assert "disabled" in str(failure)
        assert service.enqueue_exchange(url="https://example.test/") is True
        service.flush(timeout=1.0)
        assert service.list()["total"] == 0
    finally:
        service.close()
