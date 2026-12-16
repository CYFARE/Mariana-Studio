"""Standalone Studio MCP stdio server: handshake, read-only tools and actions."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from tests.helpers import ROOT, studio


def run_server(base: str, messages: list[dict], *args: str) -> list[dict]:
    env = {**os.environ, "MARIANA_STUDIO_URL": base, "MARIANA_STUDIO_TOKEN": ""}
    payload = "".join(json.dumps(message) + "\n" for message in messages)
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "mcp_server.py"), *args],
        input=payload, capture_output=True, text=True, timeout=30,
        env=env, cwd=str(ROOT), check=False)
    assert completed.returncode == 0, completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_mcp_server_handshake_lists_and_calls_read_only_tools(tmp_path):
    with studio(tmp_path) as (server, base):
        server.app.traffic.record_exchange(
            method="GET", url="https://example.test/page?needle=1",
            status=200, response_body=b"hello needle", source="http")
        responses = run_server(base, [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "studio_health", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
             "params": {"name": "studio_traffic_search",
                        "arguments": {"query": "needle"}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
             "params": {"name": "studio_approval_decide",
                        "arguments": {"request_id": "apr-x", "decision": "allow"}}},
            {"jsonrpc": "2.0", "id": 6, "method": "nope"},
            {"jsonrpc": "2.0", "id": 7, "method": "ping"},
        ])
        by_id = {item.get("id"): item for item in responses if item.get("id") is not None}
        handshake = by_id[1]["result"]
        assert handshake["protocolVersion"] and handshake["serverInfo"]["name"]
        names = {tool["name"] for tool in by_id[2]["result"]["tools"]}
        assert {"studio_health", "studio_workspaces", "studio_traffic_stats",
                "studio_traffic_search", "studio_approvals_pending",
                "studio_telemetry_summary"} <= names
        assert "studio_approval_decide" not in names
        health = by_id[3]["result"]
        assert health["isError"] is False
        assert json.loads(health["content"][0]["text"])["status"] == "ok"
        search = by_id[4]["result"]
        assert search["isError"] is False
        found = json.loads(search["content"][0]["text"])
        assert found["count"] == 1
        denied = by_id[5]["result"]
        assert denied["isError"] is True
        assert "Unknown tool" in denied["content"][0]["text"]
        assert by_id[6]["error"]["code"] == -32601
        assert by_id[7]["result"] == {}


def test_mcp_server_bounded_action_requires_the_flag(tmp_path):
    with studio(tmp_path) as (server, base):
        pending = server.app.approvals.register({
            "kind": "permission", "tool": "shell.exec"})
        responses = run_server(base, [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "studio_approval_decide",
                        "arguments": {"request_id": pending["id"],
                                      "decision": "deny"}}},
        ], "--allow-actions")
        by_id = {item["id"]: item for item in responses}
        assert "studio_approval_decide" in {
            tool["name"] for tool in by_id[1]["result"]["tools"]}
        result = by_id[2]["result"]
        assert result["isError"] is False
        assert json.loads(result["content"][0]["text"])["decision"] == "deny"
        assert server.app.approvals.pending() == []
