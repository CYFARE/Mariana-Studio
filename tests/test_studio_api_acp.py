"""ACP HTTP routes: agent lifecycle and prompt streaming."""

from __future__ import annotations

import json
import sys

from tests.helpers import read_events, request, request_error, studio

AGENT = r'''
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
        result = {"protocolVersion": 1}
    elif method == "session/new":
        result = {"sessionId": "s1"}
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "s1",
            "update": {"sessionUpdate": "agent_message_chunk",
                       "content": {"type": "text", "text": "done!"}},
        }}), flush=True)
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}), flush=True)
'''


def write_settings(tmp_path):
    script = tmp_path / "fake_acp.py"
    script.write_text(AGENT, encoding="utf-8")
    folder = tmp_path / "agent-workspace"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps({"acp_agents": [{
        "id": "fake", "name": "Fake", "command": sys.executable,
        "args": [str(script)], "enabled": True,
    }]}), encoding="utf-8")


def test_acp_routes_start_and_prompt(tmp_path):
    write_settings(tmp_path)
    with studio(tmp_path) as (_, base):
        assert request(base + "/api/acp")["agents"][0]["running"] is False
        started = request(base + "/api/acp/agents/fake/start", {})
        assert started["agent"]["running"] is True
        reply = request(base + "/api/acp/agents/fake/prompt", {"task": "hello"})
        assert reply["prompt"]["reply"] == "done!"
        assert reply["prompt"]["stop_reason"] == "end_turn"
        stopped = request(base + "/api/acp/agents/fake/stop", {})
        assert stopped["agent"]["running"] is False


def test_acp_prompt_streams_deltas_then_done(tmp_path):
    write_settings(tmp_path)
    with studio(tmp_path) as (_, base):
        events = read_events(base + "/api/acp/agents/fake/stream", {"task": "hello"}, limit=10)
        kinds = [event["type"] for event in events if isinstance(event, dict)]
        assert kinds[0] == "start" and "done" in kinds
        assert [event["text"] for event in events
                if isinstance(event, dict) and event["type"] == "delta"] == ["done!"]


def test_acp_empty_task_is_rejected(tmp_path):
    write_settings(tmp_path)
    with studio(tmp_path) as (_, base):
        status, body = request_error(base + "/api/acp/agents/fake/prompt", {"task": " "})
        assert status == 400 and "task" in body["error"]


def test_acp_cancel_route_reports_whether_the_agent_is_running(tmp_path):
    write_settings(tmp_path)
    with studio(tmp_path) as (_, base):
        stopped = request(base + "/api/acp/agents/fake/cancel", {})
        assert stopped["cancel"] == {"agent": "fake", "cancelled": False}
        request(base + "/api/acp/agents/fake/start", {})
        cancelled = request(base + "/api/acp/agents/fake/cancel", {})
        assert cancelled["cancel"] == {"agent": "fake", "cancelled": True}
        status, body = request_error(base + "/api/acp/agents/missing/cancel", {})
        assert status == 404 and "not configured" in body["error"]
