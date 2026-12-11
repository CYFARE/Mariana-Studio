"""Terminal HTTP routes: session lifecycle and streamed command output."""

from __future__ import annotations

import shlex
import sys

from tests.helpers import read_events, request, request_error, studio


def test_terminal_routes_run_and_clear_a_command(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    with studio(tmp_path) as (_, base):
        status = request(base + "/api/terminal")
        assert status["enabled"] is True and status["sessions"] == []
        session = request(base + "/api/terminal/sessions", {"title": "Demo"})["session"]
        code = "print('api-terminal-ok')"
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
        events = read_events(
            base + f"/api/terminal/sessions/{session['id']}/run",
            {"command": command}, limit=20)
        text = "".join(event.get("text", "") for event in events
                       if isinstance(event, dict) and event.get("type") == "output")
        assert "api-terminal-ok" in text
        assert [event for event in events if isinstance(event, dict)
                and event.get("type") == "done"][-1]["ok"] is True
        cleared = request(base + f"/api/terminal/sessions/{session['id']}/clear", {})
        assert cleared["session"]["output"] == ""
        assert request(base + f"/api/terminal/sessions/{session['id']}",
                       method="DELETE")["closed"] is True
        status, body = request_error(base + f"/api/terminal/sessions/{session['id']}/clear", {})
        assert status == 404 and "no longer exists" in body["error"]


def test_terminal_is_disabled_without_os_access(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    with studio(tmp_path) as (_, base):
        assert request(base + "/api/terminal")["enabled"] is False
        status, body = request_error(base + "/api/terminal/sessions", {})
        assert status == 503 and "Allow OS access" in body["error"]
