"""MCP HTTP routes: discovery, lifecycle, tool calls and resources."""

from __future__ import annotations

import json
import sys
from urllib.parse import quote

from tests.helpers import request, request_error, studio

SERVER = r'''
import json, sys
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
        result = {"protocolVersion": "2025-06-18", "capabilities": {"resources": {}},
                  "serverInfo": {"name": "fake", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "Echo text",
                             "inputSchema": {"type": "object", "properties": {
                                 "text": {"type": "string"}}, "required": ["text"]}}]}
    elif method == "resources/list":
        result = {"resources": [{"uri": "file:///note.txt", "name": "note"}]}
    elif method == "resources/read":
        result = {"contents": [{"uri": "file:///note.txt", "text": "hello resource"}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text",
                               "text": "echo:" + str((message.get("params") or {}).get(
                                   "arguments", {}).get("text", ""))}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}), flush=True)
'''


def write_settings(tmp_path, extra=None):
    script = tmp_path / "fake_mcp.py"
    script.write_text(SERVER, encoding="utf-8")
    settings = {"mcp_servers": [{
        "id": "fake", "name": "Fake", "command": sys.executable,
        "args": [str(script)], "enabled": True,
    }]}
    settings.update(extra or {})
    folder = tmp_path / "agent-workspace"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(settings), encoding="utf-8")


def test_mcp_routes_start_list_and_call_a_server(tmp_path):
    write_settings(tmp_path)
    with studio(tmp_path) as (_, base):
        listing = request(base + "/api/mcp")
        assert listing["servers"][0]["running"] is False
        started = request(base + "/api/mcp/servers/fake/start", {})
        assert started["server"]["running"] is True
        assert started["server"]["tools"][0]["name"] == "echo"
        tools = request(base + "/api/mcp")["tools"]
        assert tools[0]["id"] == "mcp:fake:echo"
        called = request(base + f"/api/mcp/tools/{quote('mcp:fake:echo', safe='')}/call",
                         {"arguments": {"text": "hi"}})
        assert called["result"]["text"] == "echo:hi"
        resource = request(base + "/api/mcp/servers/fake/resources/read",
                           {"uri": "file:///note.txt"})
        assert resource["resource"]["contents"][0]["text"] == "hello resource"
        stopped = request(base + "/api/mcp/servers/fake/stop", {})
        assert stopped["server"]["running"] is False


def test_mcp_unknown_server_is_a_clear_404(tmp_path):
    write_settings(tmp_path)
    with studio(tmp_path) as (_, base):
        status, body = request_error(base + "/api/mcp/servers/missing/start", {})
        assert status == 404 and "not configured" in body["error"]
        status, body = request_error(
            base + f"/api/mcp/tools/{quote('bad', safe='')}/call", {"arguments": {}})
        assert status == 400 and "mcp:<server>:<tool>" in body["error"]


def test_mcp_routes_ping_refresh_and_notifications(tmp_path):
    write_settings(tmp_path)
    with studio(tmp_path) as (_, base):
        started = request(base + "/api/mcp/servers/fake/start", {})
        assert started["server"]["protocol_version"] == "2025-06-18"
        pinged = request(base + "/api/mcp/servers/fake/ping", {})
        assert pinged["ping"]["ok"] is True
        assert pinged["ping"]["latency_ms"] >= 0
        refreshed = request(base + "/api/mcp/servers/fake/refresh", {})
        assert refreshed["server"]["running"] is True
        assert refreshed["server"]["tools"][0]["name"] == "echo"
        notifications = request(base + "/api/mcp/servers/fake/notifications")
        assert notifications["server"] == "fake" and notifications["notifications"] == []
        status, body = request_error(
            base + "/api/mcp/servers/fake/notifications?since=abc")
        assert status == 400 and "non-negative" in body["error"]
