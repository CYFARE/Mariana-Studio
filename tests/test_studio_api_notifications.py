"""HTTP routes for notification status, test delivery and bridge commands."""

from __future__ import annotations

from tests.helpers import mock_provider, request, request_error, serving, studio


def test_notification_routes_status_test_and_bridge(tmp_path):
    hook = mock_provider({("POST", "/hook"): lambda handler, payload: (200, {"ok": True})})
    with serving(hook) as hook_url:
        with studio(tmp_path) as (server, base):
            server.app.notifications._settings = lambda: {"notifications": {
                "enabled": True, "send_excerpts": True, "channels": [
                    {"id": "hook", "name": "Hook", "kind": "webhook", "enabled": True,
                     "events": ["run_finished"],
                     "config": {"url": hook_url + "/hook"}}],
                "telegram_bridge": {"enabled": True, "token": "123:abc",
                                    "allowed_chats": ["c1"], "allowed_users": ["u1"]}}}
            status = request(base + "/api/notifications")
            assert status["enabled"] is True
            assert status["channels"][0]["id"] == "hook"
            assert status["bridge_enabled"] is True

            tested = request(base + "/api/notifications/test", {"channel_id": "hook"})
            assert tested["delivered"] is True
            assert hook.calls[-1]["path"] == "/hook"

            status, error = request_error(
                base + "/api/notifications/test", {"channel_id": "missing"})
            assert status == 404

            bridge = request(base + "/api/notifications/bridge", {
                "text": "/help", "chat_id": "c1", "user_id": "u1"})
            assert bridge["ok"] is True and "/approvals" in bridge["reply"]
            blocked = request(base + "/api/notifications/bridge", {
                "text": "/approvals", "chat_id": "other", "user_id": "u1"})
            assert blocked["ok"] is False
