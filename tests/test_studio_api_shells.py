"""HTTP routes for persistent interactive shell sessions."""

from __future__ import annotations

import os

import pytest

from tests.helpers import request, request_error, studio, wait_for


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_shell_routes_open_read_send_list_and_close(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_OS", "1")
    with studio(tmp_path) as (server, base):
        workspace = request(base + "/api/ide/workspaces", {
            "name": "Shell demo", "template": "empty"})["workspace"]
        opened = request(base + "/api/shells", {
            "owner": "panel", "workspace_id": workspace["id"],
            "command": "printf 'api-ready\\n'", "label": "demo"})
        session_id = opened["session"]["session_id"]

        wait_for(lambda: "api-ready" in request(
            base + f"/api/shells/{session_id}/read?owner=panel&wait=1")["output"],
            timeout=5)

        sent = request(base + f"/api/shells/{session_id}/send", {
            "owner": "panel", "text": "printf 'hello-api\\n'"})
        assert sent["sent"] is True
        wait_for(lambda: "hello-api" in request(
            base + f"/api/shells/{session_id}/read?owner=panel&wait=1")["output"],
            timeout=5)

        listed = request(base + "/api/shells?owner=panel")
        assert listed["count"] == 1
        assert request(base + "/api/shells?owner=other")["count"] == 0

        status, error = request_error(
            base + f"/api/shells/{session_id}/read?owner=other")
        assert status == 404

        closed = request(base + f"/api/shells/{session_id}?owner=panel",
                         method="DELETE")
        assert closed["closed"] is True


def test_shell_routes_require_server_consent(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    with studio(tmp_path) as (server, base):
        workspace = request(base + "/api/ide/workspaces", {
            "name": "No shell", "template": "empty"})["workspace"]
        status, error = request_error(base + "/api/shells", {
            "owner": "panel", "workspace_id": workspace["id"]})
        assert status == 503
        assert "disabled" in error["error"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_shell_send_keys_default_without_enter(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_OS", "1")
    with studio(tmp_path) as (server, base):
        workspace = request(base + "/api/ide/workspaces", {
            "name": "Keys demo", "template": "empty"})["workspace"]
        opened = request(base + "/api/shells", {
            "owner": "panel", "workspace_id": workspace["id"]})
        session_id = opened["session"]["session_id"]
        request(base + f"/api/shells/{session_id}/send", {
            "owner": "panel", "text": "printf 'no-enter-yet\\n'",
            "keys": ["right"]})
        first = request(base + f"/api/shells/{session_id}/read?owner=panel&wait=0.3")
        assert "no-enter-yet" not in first["output"]
        request(base + f"/api/shells/{session_id}/send", {
            "owner": "panel", "text": "", "keys": ["enter"]})
        wait_for(lambda: "no-enter-yet" in request(
            base + f"/api/shells/{session_id}/read?owner=panel&cursor={first['next_cursor']}&wait=1")["output"],
            timeout=5)
        request(base + f"/api/shells/{session_id}?owner=panel", method="DELETE")
