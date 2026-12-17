"""MCP stdio transport, server lifecycle, discovery and tool calls."""

from __future__ import annotations

import json
import sys

import pytest

from mariana.studio.errors import NotFoundError
from mariana.studio.mcp import McpError, McpManager, StdioPeer
from mariana.studio.settings import SettingsStore
from tests.helpers import wait_for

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


def configure(tmp_path, monkeypatch, script_text=SERVER, sampler=None, **overrides):
    script = tmp_path / "fake_mcp.py"
    script.write_text(script_text, encoding="utf-8")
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
    return McpManager(tmp_path, settings, sampler=sampler)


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


CATALOG_SERVER = r'''
import json, sys

TOOLS = [{
    "name": "echo",
    "title": "Echo",
    "description": "Echo the given text back.",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
    "outputSchema": {
        "type": "object",
        "properties": {"echo": {"type": "string"}},
    },
}]

def send(message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    request_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    if request_id is None:
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18",
                  "capabilities": {"resources": {}, "prompts": {}},
                  "serverInfo": {"name": "catalog", "version": "1.0"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "resources/list":
        result = {"resources": [{"uri": "file:///note.txt", "name": "note"}]}
    elif method == "resources/templates/list":
        result = {"resourceTemplates": [{"uriTemplate": "file:///{path}",
                                         "name": "file"}]}
    elif method == "prompts/list":
        result = {"prompts": [{"name": "greet", "description": "Greet someone"}]}
    elif method == "tools/call":
        args = params.get("arguments") or {}
        if params.get("name") == "echo" and args.get("text") == "add-tool":
            if not any(tool["name"] == "echo2" for tool in TOOLS):
                TOOLS.append({"name": "echo2", "description": "Second tool",
                              "inputSchema": {"type": "object", "properties": {}}})
                send({"jsonrpc": "2.0",
                      "method": "notifications/tools/list_changed", "params": {}})
        result = {"content": [{"type": "text",
                               "text": "echo:" + str(args.get("text", ""))}],
                  "structuredContent": {"echo": args.get("text", "")},
                  "isError": False}
    elif method == "ping":
        result = {}
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": request_id, "result": result})
'''


def test_catalog_templates_structured_results_refresh_and_ping(tmp_path, monkeypatch):
    manager = configure(tmp_path, monkeypatch, script_text=CATALOG_SERVER)
    try:
        started = manager.start("fake")
        assert started["protocol_version"] == "2025-06-18"
        assert started["resources"][0]["uri"] == "file:///note.txt"
        assert started["resource_templates"][0]["uriTemplate"] == "file:///{path}"
        assert started["prompts"][0]["name"] == "greet"
        assert started["updated_at"] is not None
        tools = manager.tools()
        assert tools[0]["output_schema"]["properties"]["echo"]["type"] == "string"
        result = manager.call_tool("mcp:fake:echo", {"text": "hello"})
        assert result["text"] == "echo:hello"
        assert result["structured"] == {"echo": "hello"}
        manager.call_tool("mcp:fake:echo", {"text": "add-tool"})
        assert wait_for(lambda: any(tool["name"] == "echo2"
                                    for tool in manager.status("fake")["tools"]))
        assert {"mcp:fake:echo", "mcp:fake:echo2"} <= {
            tool["id"] for tool in manager.tools()}
        assert manager.ping("fake")["ok"] is True
        refreshed = manager.refresh("fake")
        assert refreshed["running"] is True and refreshed["updated_at"]
        notifications = manager.notifications("fake")
        assert notifications["seq"] >= 1
    finally:
        manager.close()


ENQUIRY_SERVER = r'''
import json, sys

caps = []

def send(message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    request_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    if request_id is None:
        continue
    if method == "initialize":
        caps = list((params.get("capabilities") or {}).keys())
        result = {"protocolVersion": "2025-06-18", "capabilities": {},
                  "serverInfo": {"name": "enquiry", "version": "1.0"}}
    elif method == "tools/list":
        result = {"tools": [
            {"name": "caps", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "roots", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "sample", "inputSchema": {"type": "object", "properties": {}}},
        ]}
    elif method == "tools/call":
        name = params.get("name")
        if name == "roots":
            send({"jsonrpc": "2.0", "id": "server-roots", "method": "roots/list",
                  "params": {}})
            answer = json.loads(sys.stdin.readline())
            text = json.dumps(answer.get("result") or answer.get("error"))
        elif name == "sample":
            send({"jsonrpc": "2.0", "id": "server-sample",
                  "method": "sampling/createMessage",
                  "params": {"messages": [{"role": "user",
                                            "content": {"type": "text", "text": "Hi"}}],
                             "systemPrompt": "Be brief", "maxTokens": 20}})
            answer = json.loads(sys.stdin.readline())
            text = json.dumps(answer.get("result") or answer.get("error"))
        else:
            text = json.dumps(caps)
        result = {"content": [{"type": "text", "text": text}]}
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": request_id, "result": result})
'''


def test_server_requests_are_answered_for_roots_and_sampling(tmp_path, monkeypatch):
    seen = []

    def sampler(messages, system_prompt, max_tokens):
        seen.append((messages, system_prompt, max_tokens))
        return {"text": "sampled answer", "model": "test-model"}

    manager = configure(tmp_path, monkeypatch, script_text=ENQUIRY_SERVER, sampler=sampler)
    try:
        manager.start("fake")
        caps = json.loads(manager.call_tool("mcp:fake:caps", {})["text"])
        assert "roots" in caps and "sampling" in caps
        roots = json.loads(manager.call_tool("mcp:fake:roots", {})["text"])
        assert roots["roots"][0]["uri"] == tmp_path.resolve().as_uri()
        sampled = json.loads(manager.call_tool("mcp:fake:sample", {})["text"])
        assert sampled["role"] == "assistant"
        assert sampled["content"]["text"] == "sampled answer"
        assert sampled["model"] == "test-model"
        assert seen == [([{"role": "user", "content": "Hi"}], "Be brief", 20)]
    finally:
        manager.close()

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    plain = configure(plain_dir, monkeypatch, script_text=ENQUIRY_SERVER)
    try:
        plain.start("fake")
        caps = json.loads(plain.call_tool("mcp:fake:caps", {})["text"])
        assert "roots" in caps and "sampling" not in caps
    finally:
        plain.close()


SLOW_SERVER = r'''
import json, sys, threading, time

log_path = sys.argv[1] if len(sys.argv) > 1 else ""

def send(message):
    print(json.dumps(message), flush=True)

def later(request_id):
    time.sleep(3)
    send({"jsonrpc": "2.0", "id": request_id, "result": {}})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    request_id = message.get("id")
    method = message.get("method")
    if method == "notifications/cancelled":
        if log_path:
            with open(log_path, "w", encoding="utf-8") as handle:
                handle.write(str((message.get("params") or {}).get("requestId") or ""))
        continue
    if request_id is None:
        continue
    if method == "slow":
        threading.Thread(target=later, args=(request_id,), daemon=True).start()
        continue
    send({"jsonrpc": "2.0", "id": request_id, "result": {}})
'''


def test_request_timeout_sends_a_cancellation_notification(tmp_path):
    script = tmp_path / "slow_mcp.py"
    script.write_text(SLOW_SERVER, encoding="utf-8")
    log = tmp_path / "cancelled.txt"
    peer = StdioPeer(sys.executable, [str(script), str(log)], name="slow")
    try:
        with pytest.raises(McpError, match="did not answer"):
            peer.request("slow", {}, timeout=0.2)
        assert wait_for(log.exists)
        assert log.read_text(encoding="utf-8") == "1"
    finally:
        peer.close()
