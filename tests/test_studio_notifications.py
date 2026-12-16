"""Notification channels: dispatch, filters, redaction, test and bridge commands."""

from __future__ import annotations

import pytest

from mariana.studio.approvals import ApprovalRegistry
from mariana.studio.errors import NotFoundError
from mariana.studio.notifications import NotificationService
from tests.helpers import mock_provider, serving


def _service(tmp_path, channels, **extra):
    settings = {"notifications": {
        "enabled": True, "channels": channels, "send_excerpts": True,
        "link_back_url": "https://studio.test", **extra}}
    return NotificationService(tmp_path, settings=lambda: settings)


def test_webhook_delivery_filters_and_redaction(tmp_path):
    server = mock_provider({
        ("POST", "/hook"): lambda handler, payload: (200, {"ok": True}),
        ("POST", "/other"): lambda handler, payload: (200, {"ok": True}),
    })
    service = _service(tmp_path, [
        {"id": "all", "name": "All", "kind": "webhook", "enabled": True,
         "events": ["run_finished", "run_failed"], "min_severity": "info",
         "config": {"webhook_url": None, "headers": {"X-Token": "abc"}}},
        {"id": "high", "name": "High", "kind": "webhook", "enabled": True,
         "events": ["run_failed"], "min_severity": "high",
         "config": {"url": None}},
        {"id": "disabled", "kind": "webhook", "enabled": False,
         "events": ["run_finished"], "config": {"url": None}},
    ])
    try:
        with serving(server) as base:
            # Point the channel configs at the ephemeral mock server.
            server.app = None
            service._settings = lambda: {"notifications": {
                "enabled": True, "send_excerpts": True,
                "link_back_url": "https://studio.test", "channels": [
                    {"id": "all", "name": "All", "kind": "webhook", "enabled": True,
                     "events": ["run_finished", "run_failed"], "min_severity": "info",
                     "config": {"url": base + "/hook", "headers": {"X-Token": "abc"}}},
                    {"id": "high", "kind": "webhook", "enabled": True,
                     "events": ["run_failed"], "min_severity": "high",
                     "config": {"url": base + "/other"}},
                    {"id": "disabled", "kind": "webhook", "enabled": False,
                     "events": ["run_finished"], "config": {"url": base + "/hook"}},
                ]}}
            assert service.matching_channels("run_finished", "info")[0]["id"] == "all"
            queued = service.notify(
                "run_finished", title="Task done",
                text="Done with token sk-secret-1234567890", meta={"run_id": "r1"})
            assert queued["queued"] == 1 and queued["channels"] == ["all"]
            assert service.notify("job_finished", title="ignored")["queued"] == 0
            assert service.flush(timeout=3.0) is True

            first = server.calls[0]
            assert first["path"] == "/hook"
            assert first["headers"]["x-token"] == "abc"
            payload = first["payload"]
            assert payload["event"] == "run_finished" and payload["title"] == "Task done"
            assert "sk-secret" not in payload["text"]
            assert payload["url"] == "https://studio.test"

            # A high severity event matches both enabled channels.
            assert service.notify("run_failed", severity="high", title="Failed")["queued"] == 2
            assert service.flush(timeout=3.0) is True
            paths = [call["path"] for call in server.calls]
            assert paths.count("/hook") == 2 and paths.count("/other") == 1
            status = service.status()
            assert status["queue"]["delivered"] == 3 and status["queue"]["failed"] == 0
            assert service.test_channel("all")["delivered"] is True
            with pytest.raises(NotFoundError):
                service.test_channel("missing")
    finally:
        service.close()


def test_no_excerpts_omits_body_and_failure_is_recorded(tmp_path):
    settings = {"notifications": {
        "enabled": True, "send_excerpts": False, "channels": [
            {"id": "bad", "kind": "webhook", "enabled": True,
             "events": ["run_finished"], "config": {"url": "http://127.0.0.1:1/hook"}}]}}
    service = NotificationService(tmp_path, settings=lambda: settings)
    try:
        service.notify("run_finished", title="Done", text="private excerpt")
        assert service.flush(timeout=3.0) is True
        status = service.status()
        assert status["queue"]["failed"] == 1
        record = status["recent"][-1]
        assert record["ok"] is False and record["error"]
        assert service.notify("run_failed", title="ignored")["queued"] == 0
    finally:
        service.close()


def test_disabled_service_queues_nothing(tmp_path):
    settings = {"notifications": {"enabled": False}}
    service = NotificationService(tmp_path, settings=lambda: settings)
    try:
        assert service.notify("run_finished", title="Done") == {
            "enabled": False, "queued": 0, "channels": []}
        with pytest.raises(NotFoundError, match="not configured"):
            service.test_channel("any")
    finally:
        service.close()


def test_notification_title_url_teams_link_and_telegram_empty_allowlists(tmp_path, monkeypatch):
    settings = {"notifications": {
        "enabled": True, "send_excerpts": True, "link_back_url": "https://studio.test/run",
        "channels": [{"id": "teams", "kind": "teams", "enabled": True,
                      "events": ["run_finished"], "config": {"url": None}}]}}
    server = mock_provider({
        ("POST", "/teams"): lambda handler, payload: (200, {"ok": True}),
    })
    service = NotificationService(tmp_path, settings=lambda: settings)
    try:
        with serving(server) as base:
            service._settings = lambda: {"notifications": {
                **settings["notifications"],
                "channels": [{"id": "teams", "kind": "teams", "enabled": True,
                              "events": ["run_finished"],
                              "config": {"url": base + "/teams"}}]}}
            assert service.notify(
                "run_finished", title="Done token=sk-secret1234567890",
                text="Finished")["queued"] == 1
            assert service.notify(
                "run_finished", title="Second", text="Finished",
                url="https://user:pass@example.test/x?api_key=sk-secretkey123456")["queued"] == 1
            assert service.flush(timeout=3.0) is True
            first = server.calls[0]["payload"]
            assert "sk-secret" not in first["summary"]
            first_text = first["sections"][0]["text"]
            assert "https://studio.test/run" in first_text
            second_text = server.calls[1]["payload"]["sections"][0]["text"]
            assert "user:pass" not in second_text and "sk-secretkey" not in second_text

        settings["notifications"]["telegram_bridge"] = {
            "enabled": True, "token": "123:abc", "allowed_chats": [],
            "allowed_users": []}
        service._settings = lambda: settings
        denied = service.handle_bridge_command("/approvals", chat_id="chat-1",
                                               user_id="user-1")
        assert denied["ok"] is False and "not allowed" in denied["reply"]
        settings["notifications"]["telegram_bridge"].update(
            {"allowed_chats": ["chat-1"], "allowed_users": []})
        denied_user = service.handle_bridge_command("/approvals", chat_id="chat-1",
                                                    user_id="user-1")
        assert denied_user["ok"] is False and "user is not allowed" in denied_user["reply"]
    finally:
        service.close()


def test_email_uses_a_verified_tls_context(tmp_path, monkeypatch):
    import smtplib
    import ssl

    instances = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            self.host, self.port = host, port
            self.starttls_context = None
            instances.append(self)

        def starttls(self, context=None):
            self.starttls_context = context

        def login(self, username, password):
            self.login_args = (username, password)

        def send_message(self, message):
            self.message = message

        def quit(self):
            pass

    class FakeSMTPSSL(FakeSMTP):
        def __init__(self, host, port, timeout=None, context=None):
            super().__init__(host, port, timeout)
            self.context = context

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTPSSL)

    from mariana.studio.notifications import _deliver_email

    _deliver_email({"host": "smtp.example.test", "port": 587,
                    "from": "a@example.test", "to": ["b@example.test"],
                    "username": "u", "password": "p"}, "Subject", "Body")
    client = instances[-1]
    assert isinstance(client, FakeSMTP)
    assert client.starttls_context is not None
    assert client.starttls_context.verify_mode == ssl.CERT_REQUIRED
    assert client.starttls_context.check_hostname is True

    _deliver_email({"host": "smtp.example.test", "port": 465, "use_ssl": True,
                    "from": "a@example.test", "to": ["b@example.test"]},
                   "Subject", "Body")
    secure = instances[-1]
    assert isinstance(secure, FakeSMTPSSL)
    assert secure.context is not None and secure.context.verify_mode == ssl.CERT_REQUIRED


def test_telegram_bridge_allowlist_and_approval_token_commands(tmp_path):
    approvals = ApprovalRegistry(tmp_path)
    pending = approvals.register({"kind": "permission", "tool": "shell.exec"})
    token = approvals.issue_token(pending["id"])
    settings = {"notifications": {"enabled": True, "telegram_bridge": {
        "enabled": True, "token": "123:abc", "allowed_chats": ["chat-9"],
        "allowed_users": ["user-1"]}}}
    service = NotificationService(tmp_path, settings=lambda: settings, approvals=approvals)
    try:
        denied = service.handle_bridge_command("/approvals", chat_id="other", user_id="user-1")
        assert denied["ok"] is False and "not allowed" in denied["reply"]
        help_reply = service.handle_bridge_command("/help", chat_id="chat-9", user_id="user-1")
        assert help_reply["ok"] is True and "/allow" in help_reply["reply"]
        listed = service.handle_bridge_command("/approvals", chat_id="chat-9", user_id="user-1")
        assert listed["ok"] is True and pending["id"] in listed["reply"]
        allowed = service.handle_bridge_command(
            f"/allow {token['token']}", chat_id="chat-9", user_id="user-1")
        assert allowed["ok"] is True and "allow" in allowed["reply"]
        assert approvals.pending() == []
        repeat = service.handle_bridge_command(
            f"/deny {token['token']}", chat_id="chat-9", user_id="user-1")
        assert repeat["ok"] is False
    finally:
        service.close()
        approvals.close()
