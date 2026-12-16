"""MCP stdio transport, server lifecycle, discovery and tool calls."""

from __future__ import annotations

import sys

import pytest

from mariana.studio.errors import NotFoundError
from mariana.studio.mcp import McpManager
from mariana.studio.settings import SettingsStore

SERVER = r'''
import json, sys

TOOLS = [{
    "name": "echo",
    "title": "Echo",
    "description": "Echo the given text back.",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string", "description": "Text to echo"}},
        "required": ["text"],
    },
}]

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    request_id = message.get("id")
    method = message.get("method")
    if request_id is None:
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {},
                  "serverInfo": {"name": "fake", "version": "1.0"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        text = str((message.get("params") or {}).get("arguments", {}).get("text") or "")
        result = {"content": [{"type": "text", "text": "echo:" + text}], "isError": False}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}), flush=True)
'''


def configure(tmp_path, monkeypatch, **overrides):
    script = tmp_path / "fake_mcp.py"
    script.write_text(SERVER, encoding="utf-8")
    settings = SettingsStore(tmp_path)
    entry = {
        "id": "fake",
        "name": "Fake MCP",
        "command": sys.executable,
        "args": [str(script)],
        "enabled": True,
    }
    entry.update(overrides)
    settings.update({"mcp_servers": [entry]})
    monkeypatch.setenv("MARIANA_TEST_MCP", "1")
    return McpManager(tmp_path, settings)


def test_server_starts_discovers_and_calls_a_tool(tmp_path, monkeypatch):
    manager = configure(tmp_path, monkeypatch)
    try:
        started = manager.start("fake")
        assert started["running"] is True
        assert started["server_info"]["name"] == "fake"
        assert [tool["name"] for tool in started["tools"]] == ["echo"]
        tools = manager.tools()
        assert tools[0]["id"] == "mcp:fake:echo"
        assert tools[0]["params"][0]["key"] == "text"

        result = manager.call_tool("mcp:fake:echo", {"text": "hello"})
        assert result["text"] == "echo:hello" and result["is_error"] is False
        stopped = manager.stop("fake")
        assert stopped["running"] is False
    finally:
        manager.close()


def test_unknown_server_and_tool_ids_are_rejected(tmp_path, monkeypatch):
    manager = configure(tmp_path, monkeypatch)
    try:
        with pytest.raises(NotFoundError, match="not configured"):
            manager.start("missing")
        with pytest.raises(Exception, match="mcp:<server>:<tool>"):
            manager.call_tool("not-a-tool", {})
    finally:
        manager.close()


def test_disabled_server_cannot_start(tmp_path, monkeypatch):
    manager = configure(tmp_path, monkeypatch, enabled=False)
    try:
        with pytest.raises(Exception, match="disabled"):
            manager.start("fake")
        assert manager.list_servers()[0]["running"] is False
    finally:
        manager.close()


def test_a_missing_command_is_reported_with_a_next_step(tmp_path):
    settings = SettingsStore(tmp_path)
    settings.update({"mcp_servers": [{
        "id": "gone", "command": "definitely-not-a-real-command-xyz",
    }]})
    manager = McpManager(tmp_path, settings)
    with pytest.raises(Exception, match="cannot find the command"):
        manager.start("gone")
    manager.close()


def test_stopped_servers_no_longer_offer_tools(tmp_path, monkeypatch):
    manager = configure(tmp_path, monkeypatch)
    try:
        manager.start("fake")
        assert manager.tools()
        manager.stop("fake")
        assert manager.tools() == []
        assert manager.list_servers()[0]["tools_count"] == 0
    finally:
        manager.close()


import os
import stat


@pytest.mark.skipif(os.name != "posix", reason="executable-bit relative command test")
def test_relative_command_resolves_against_the_configured_cwd(tmp_path, monkeypatch):
    script = tmp_path / "relative_mcp.py"
    script.write_text("#!/usr/bin/env python3\n" + SERVER, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    settings = SettingsStore(tmp_path)
    settings.update({"mcp_servers": [{
        "id": "relative", "command": "./relative_mcp.py", "cwd": str(tmp_path),
    }]})
    manager = McpManager(tmp_path, settings)
    try:
        started = manager.start("relative")
        assert started["running"] is True
        assert started["tools"][0]["name"] == "echo"
    finally:
        manager.close()


def test_chat_exposes_and_runs_mcp_tools(tmp_path):
    import json

    from mariana.studio.chat_solo import ChatSolo
    from tests.test_studio_chat_solo import SoloGateway, chat_config, read_events

    class FakeMcp:
        def __init__(self):
            self.calls = []

        def tools(self):
            return [{
                "id": "mcp:fake:echo", "type": "mcp:fake:echo", "label": "Echo",
                "description": "Echo text back", "params": [{"key": "text", "type": "text"}],
            }]

        def call_tool(self, name, arguments=None):
            self.calls.append((name, arguments))
            return {"content": [{"type": "text", "text": f"echo: {arguments.get('text')}"}],
                    "is_error": False}

    mcp = FakeMcp()
    gateway = SoloGateway([
        json.dumps({"tool": "mcp:fake:echo", "input": {"text": "hello"}}),
        json.dumps({"final": "Echoed."}),
    ])
    chat = ChatSolo(tmp_path, gateway, mcp=mcp)
    events = read_events(chat, chat_config(
        chat_id="chat-mcp001", tools={"files": True}))
    assert events[-1]["type"] == "done"
    assert mcp.calls == [("mcp:fake:echo", {"text": "hello"})]
    prepared = chat.prepare(chat_config(chat_id="chat-mcp001", tools={"files": True}))
    assert "mcp:fake:echo" in [tool["id"] for tool in prepared.tools]
    assert "mcp:fake:echo" in prepared.system
