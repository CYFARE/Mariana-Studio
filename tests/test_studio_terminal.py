"""Studio-wide terminal sessions: policy, cwd, streaming output and suggestions."""

from __future__ import annotations

import shlex
import sys
import threading

import pytest

from mariana.studio.errors import BadRequestError, ConflictError, UnavailableError
from mariana.studio.settings import SettingsStore
from mariana.studio.terminal import TerminalService
from tests.helpers import wait_for


def service(tmp_path, monkeypatch, **settings):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    store = SettingsStore(tmp_path)
    if settings:
        store.update(settings)
    terminal = TerminalService(tmp_path, settings=store.get)
    (tmp_path / "sub").mkdir(exist_ok=True)
    return terminal


def collect(events):
    return list(events)


def test_commands_stream_output_and_keep_a_history(tmp_path, monkeypatch):
    terminal = service(tmp_path, monkeypatch)
    try:
        session = terminal.create(title="Work")
        code = "print('terminal-test-ok')"
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
        events = collect(terminal.run(session["id"], command))
        assert events[0]["type"] == "start"
        assert any(event["type"] == "output" and "terminal-test-ok" in event["text"]
                   for event in events)
        assert events[-1] == {**events[-1], "type": "done", "ok": True, "returncode": 0}
        assert terminal.get(session["id"]).history == [command]
    finally:
        terminal.close()


def test_cd_changes_the_session_without_starting_a_process(tmp_path, monkeypatch):
    terminal = service(tmp_path, monkeypatch)
    try:
        session = terminal.create()
        events = collect(terminal.run(session["id"], "cd sub"))
        assert events[-1]["ok"] is True
        assert events[-1]["cwd"] == str((tmp_path / "sub").resolve())
        with pytest.raises(BadRequestError, match="No such folder"):
            collect(terminal.run(session["id"], "cd missing-folder"))
    finally:
        terminal.close()


def test_folders_outside_the_project_are_rejected(tmp_path, monkeypatch):
    terminal = service(tmp_path, monkeypatch)
    try:
        with pytest.raises(BadRequestError, match="inside the Studio project"):
            terminal.create(cwd=tmp_path.parent)
    finally:
        terminal.close()


def test_terminal_requires_os_access(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    store = SettingsStore(tmp_path)
    terminal = TerminalService(tmp_path, settings=store.get)
    with pytest.raises(UnavailableError, match="Allow OS access"):
        terminal.create()
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    assert terminal.create()["cwd"] == str(tmp_path.resolve())


def test_a_second_command_is_refused_while_one_is_running(tmp_path, monkeypatch):
    terminal = service(tmp_path, monkeypatch)
    try:
        session = terminal.create()
        code = "import time; time.sleep(5)"
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"

        def consume():
            for _event in terminal.run(session["id"], command):
                pass

        worker = threading.Thread(target=consume, daemon=True)
        worker.start()
        try:
            wait_for(lambda: terminal.get(session["id"]).process is not None)
            with pytest.raises(ConflictError, match="already running"):
                list(terminal.run(session["id"], "echo two"))
        finally:
            terminal.stop(session["id"])
            worker.join(timeout=10)
        assert not worker.is_alive()
        assert terminal.get(session["id"]).process is None
    finally:
        terminal.close()


def test_session_limit_and_close(tmp_path, monkeypatch):
    terminal = service(tmp_path, monkeypatch)
    try:
        ids = [terminal.create()["id"] for _ in range(8)]
        with pytest.raises(BadRequestError, match="At most 8"):
            terminal.create()
        assert terminal.close_session(ids[0]) == {"closed": True, "id": ids[0]}
        assert len(terminal.list()) == 7
        with pytest.raises(Exception, match="no longer exists"):
            terminal.close_session(ids[0])
    finally:
        terminal.close()


class FakeGateway:
    def __init__(self, reply):
        self.reply = reply
        self.config = None

    def chat(self, config):
        self.config = config
        return {"reply": self.reply}


def test_suggest_returns_a_reviewable_command(tmp_path, monkeypatch):
    terminal = service(tmp_path, monkeypatch)
    gateway = FakeGateway('{"command": "git status", "explanation": "Shows pending changes"}')
    try:
        result = terminal.suggest(gateway, "show what changed")
        assert result == {"command": "git status", "explanation": "Shows pending changes"}
        assert "developer's terminal" in gateway.config["messages"][0]["content"]
        with pytest.raises(BadRequestError, match="Describe the command"):
            terminal.suggest(gateway, " ")
    finally:
        terminal.close()
