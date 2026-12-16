"""Persistent interactive shell sessions: ownership, I/O, limits and cleanup."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mariana.studio.errors import BadRequestError, ConflictError, NotFoundError
from mariana.studio.shells import ShellSessionService
from tests.helpers import wait_for


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_open_send_read_list_and_close(tmp_path):
    workspace = _workspace(tmp_path)
    service = ShellSessionService(tmp_path)
    try:
        opened = service.open("chat-1", workspace=workspace,
                              command="printf 'ready\\n'", label="demo")
        session_id = opened["session_id"]
        assert opened["owner"] == "chat-1" and opened["label"] == "demo"

        first = service.read("chat-1", session_id, wait=2.0)
        assert "ready" in first["output"]
        cursor = first["next_cursor"]

        service.send("chat-1", session_id, "printf 'hello-%s\\n' world")
        wait_for(lambda: "hello-world" in service.read(
            "chat-1", session_id, cursor=cursor, wait=1.0)["output"], timeout=5)
        after = service.read("chat-1", session_id, cursor=cursor, wait=1.0)
        assert "hello-world" in after["output"]

        listed = service.list("chat-1")
        assert listed["count"] == 1
        assert service.list("other-owner")["count"] == 0

        with pytest.raises(NotFoundError, match="another workspace"):
            service.read("other-owner", session_id)
        with pytest.raises(BadRequestError, match="valid shell session_id"):
            service.read("chat-1", "bad id")

        closed = service.close_session("chat-1", session_id)
        assert closed["closed"] is True
        with pytest.raises(ConflictError, match="has ended"):
            service.send("chat-1", session_id, "echo again")
    finally:
        service.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_special_keys_and_cwd_stay_inside_the_workspace(tmp_path):
    workspace = _workspace(tmp_path)
    (workspace / "sub").mkdir()
    service = ShellSessionService(tmp_path)
    try:
        with pytest.raises(BadRequestError, match="inside the workspace"):
            service.open("owner-a", workspace=workspace, cwd="../outside")
        opened = service.open("owner-a", workspace=workspace, cwd="sub")
        assert Path(opened["cwd"]) == (workspace / "sub").resolve()
        # Named keys are mapped to their control sequence; Enter executes a line.
        service.send("owner-a", opened["session_id"], "printf 'after-key\\n'",
                     enter=False, keys=["enter"])
        wait_for(lambda: "after-key" in service.read(
            "owner-a", opened["session_id"], wait=1.0)["output"], timeout=5)
        service.close_session("owner-a", opened["session_id"])
    finally:
        service.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_environment_is_sanitized(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    monkeypatch.setenv("MARIANA_TOKEN", "mariana-secret")
    service = ShellSessionService(tmp_path, settings=lambda: {
        "sandbox": {"env_allow": ["MARIANA_VISIBLE"]}})
    monkeypatch.setenv("MARIANA_VISIBLE", "visible-value")
    try:
        opened = service.open(
            "owner-b", workspace=workspace,
            command="printf 'k=%s t=%s v=%s\\n' \"$OPENAI_API_KEY\" \"$MARIANA_TOKEN\" "
                    "\"$MARIANA_VISIBLE\"")
        output = service.read("owner-b", opened["session_id"], wait=2.0)["output"]
        wait_for(lambda: "v=visible-value" in service.read(
            "owner-b", opened["session_id"], wait=1.0)["output"], timeout=5)
        output = service.read("owner-b", opened["session_id"], wait=1.0)["output"]
        assert "visible-value" in output
        assert "sk-secret-value" not in output
        assert "mariana-secret" not in output
    finally:
        service.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_chat_can_open_and_list_a_persistent_shell(tmp_path):
    import json

    from mariana.studio.chat_solo import ChatSolo
    from tests.test_studio_chat_solo import SoloGateway, chat_config, read_events

    service = ShellSessionService(tmp_path)
    try:
        gateway = SoloGateway([
            json.dumps({"tool": "shell.open", "input": {
                "command": "printf 'from-chat\\n'", "label": "chat"}}),
            json.dumps({"tool": "shell.list", "input": {}}),
            json.dumps({"final": "Shell opened."}),
        ])
        chat = ChatSolo(tmp_path, gateway, shells=service,
                        settings=lambda: {"allow_os_access": True})
        events = read_events(chat, chat_config(
            chat_id="chat-shell01", tools={"files": True}))
        assert events[-1]["type"] == "done"
        ends = [event for event in events if event["type"] == "tool_end"]
        assert [event["tool"] for event in ends] == ["shell.open", "shell.list"]
        assert all(event["ok"] for event in ends)
        sessions = service.list("chat-shell01")
        assert sessions["count"] == 1
        session_id = sessions["sessions"][0]["session_id"]
        service.close_session("chat-shell01", session_id)
    finally:
        service.close()


def test_close_reaps_sessions_and_rejects_new_work(tmp_path):
    workspace = _workspace(tmp_path)
    service = ShellSessionService(tmp_path)
    opened = service.open("owner-c", workspace=workspace)
    service.close()
    with pytest.raises(ConflictError, match="shutting down"):
        service.open("owner-c", workspace=workspace)
    assert opened["session_id"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_send_with_keys_defaults_enter_off_and_caps_input(tmp_path):
    workspace = _workspace(tmp_path)
    service = ShellSessionService(tmp_path)
    try:
        opened = service.open("owner-d", workspace=workspace)
        session_id = opened["session_id"]
        # With keys present and enter omitted, the text is not executed yet.
        service.send("owner-d", session_id, "printf 'keyed\\n'", keys=["right"])
        first = service.read("owner-d", session_id, wait=0.3)
        assert "keyed" not in first["output"]
        sent = service.send("owner-d", session_id, "", keys=["enter"])
        assert sent["sent"] is True
        wait_for(lambda: "keyed" in service.read(
            "owner-d", session_id, cursor=first["next_cursor"], wait=1.0)["output"],
            timeout=5)
        with pytest.raises(BadRequestError, match="At most 64"):
            service.send("owner-d", session_id, "", keys=["enter"] * 65)
        with pytest.raises(BadRequestError, match="limited"):
            service.send("owner-d", session_id, "x" * 20_000, keys=["enter"])
    finally:
        service.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_close_signals_the_process_group_after_the_leader_exited(tmp_path):
    workspace = _workspace(tmp_path)
    service = ShellSessionService(tmp_path)
    try:
        opened = service.open(
            "owner-e", workspace=workspace,
            command="sleep 30 & echo $! > bg.pid; exit 0")
        session_id = opened["session_id"]
        pid_file = workspace / "bg.pid"
        wait_for(lambda: pid_file.is_file() and pid_file.read_text().strip(), timeout=5)
        child_pid = int(pid_file.read_text().strip())
        # The leader has exited while the background child keeps the group alive.
        wait_for(lambda: not service.read("owner-e", session_id)["running"], timeout=5)
        os.kill(child_pid, 0)  # background child in the group is still alive
        service.close_session("owner-e", session_id)
        wait_for(lambda: _process_gone(child_pid), timeout=5)
    finally:
        service.close()


def _process_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_close_owner_closes_only_that_owners_sessions(tmp_path):
    workspace = _workspace(tmp_path)
    service = ShellSessionService(tmp_path)
    try:
        first = service.open("owner-f", workspace=workspace)
        second = service.open("owner-g", workspace=workspace)
        assert service.close_owner("owner-f") == 1
        assert service.list("owner-f")["count"] == 0
        assert service.list("owner-g")["count"] == 1
        assert service.list("owner-g")["sessions"][0]["session_id"] == second["session_id"]
        assert first["session_id"] != second["session_id"]
    finally:
        service.close()
