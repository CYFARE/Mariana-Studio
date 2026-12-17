"""ACP client sessions, reply collection and the Mariana ACP agent server."""

from __future__ import annotations

import io
import json
import sys
import time

import pytest

from mariana.studio.acp import AcpManager, AcpServer
from mariana.studio.settings import SettingsStore
from tests.helpers import wait_for

AGENT = r'''
import json, sys

session = "session-1"

def send(message):
    print(json.dumps(message), flush=True)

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
        result = {"protocolVersion": 1, "agentCapabilities": {"promptCapabilities": {}}}
    elif method == "session/new":
        result = {"sessionId": session}
    elif method == "session/prompt":
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": session,
            "update": {"sessionUpdate": "agent_message_chunk",
                       "content": {"type": "text", "text": "Hello "}},
        }})
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": session,
            "update": {"sessionUpdate": "agent_message_chunk",
                       "content": {"type": "text", "text": "world"}},
        }})
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": request_id, "result": result})
'''


def configure(tmp_path):
    script = tmp_path / "fake_acp.py"
    script.write_text(AGENT, encoding="utf-8")
    settings = SettingsStore(tmp_path)
    settings.update({"acp_agents": [{
        "id": "fake", "name": "Fake ACP", "command": sys.executable,
        "args": [str(script)], "enabled": True,
    }]})
    return AcpManager(tmp_path, settings)


def test_prompt_collects_streamed_session_updates(tmp_path):
    manager = configure(tmp_path)
    try:
        started = manager.start("fake")
        assert started["running"] is True and started["session"] == "session-1"
        seen = []
        result = manager.prompt("fake", "say hello", on_update=seen.append)
        assert result["reply"] == "Hello world"
        assert result["stop_reason"] == "end_turn"
        assert [item["text"] for item in seen] == ["Hello ", "world"]
        manager.stop("fake")
        assert manager.list_agents()[0]["running"] is False
    finally:
        manager.close()


def test_stream_emits_status_deltas_and_done(tmp_path):
    manager = configure(tmp_path)
    try:
        events = list(manager.stream("fake", "say hello", __import__("threading").Event()))
        kinds = [event["type"] for event in events if event]
        assert kinds[0] == "start" and kinds[-1] == "done"
        assert [event["text"] for event in events if event and event["type"] == "delta"] == [
            "Hello ", "world"]
        done = [event for event in events if event and event["type"] == "done"][0]
        assert done["reply"] == "Hello world"
    finally:
        manager.close()


def test_an_empty_prompt_is_rejected(tmp_path):
    manager = configure(tmp_path)
    try:
        with pytest.raises(Exception, match="Give the ACP agent a task"):
            manager.prompt("fake", "   ")
    finally:
        manager.close()


class FakeGateway:
    def stream(self, config, cancelled=None):
        yield {"type": "start", "model": "fake"}
        yield {"type": "delta", "text": "Mariana "}
        yield {"type": "delta", "text": "answers"}
        yield {"type": "done", "reply": "Mariana answers"}

    def chat(self, config):
        return {"reply": "Mariana answers"}


def test_mariana_agent_server_answers_acp_methods(tmp_path):
    server = AcpServer(FakeGateway(), tmp_path)
    initialized = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert initialized["result"]["agentCapabilities"]["promptCapabilities"]
    created = server.handle({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {}})
    session_id = created["result"]["sessionId"]
    output = io.StringIO()
    server._stdout = output
    answered = server.handle({"jsonrpc": "2.0", "id": 3, "method": "session/prompt",
                              "params": {"sessionId": session_id,
                                         "prompt": [{"type": "text", "text": "hello"}]}})
    assert answered["result"]["stopReason"] == "end_turn"
    assert answered["result"]["content"] == "Mariana answers"
    lines = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
    updates = [line for line in lines if line.get("method") == "session/update"]
    assert "".join(item["params"]["update"]["content"]["text"] for item in updates) \
        == "Mariana answers"


def test_server_rejects_unknown_sessions_and_methods(tmp_path):
    server = AcpServer(FakeGateway(), tmp_path)
    missing = server.handle({"jsonrpc": "2.0", "id": 1, "method": "session/prompt",
                             "params": {"sessionId": "nope",
                                        "prompt": [{"type": "text", "text": "hi"}]}})
    assert "Unknown session" in missing["error"]["message"]
    unknown = server.handle({"jsonrpc": "2.0", "id": 2, "method": "nope"})
    assert unknown["error"]["code"] == -32601


PERMISSION_AGENT = r'''
import json, sys

def send(message):
    print(json.dumps(message), flush=True)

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
        send({"jsonrpc": "2.0", "id": "perm", "method": "session/request_permission",
              "params": {"options": [
                  {"optionId": "allow-always", "kind": "allow_always"},
                  {"optionId": "allow-once", "kind": "allow_once"},
                  {"optionId": "reject-once", "kind": "reject_once"},
              ]}})
        answer = json.loads(sys.stdin.readline())
        outcome = ((answer.get("result") or {}).get("outcome") or {}).get("outcome", "?")
        selected = ((answer.get("result") or {}).get("outcome") or {}).get("optionId", "")
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "s1",
            "update": {"sessionUpdate": "agent_message_chunk",
                       "content": {"type": "text", "text": f"{outcome}:{selected}"}},
        }})
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": request_id, "result": result})
'''


def permission_manager(tmp_path, auto_approve):
    script = tmp_path / "permission_acp.py"
    script.write_text(PERMISSION_AGENT, encoding="utf-8")
    settings = SettingsStore(tmp_path)
    settings.update({"acp_agents": [{
        "id": "fake", "command": sys.executable, "args": [str(script)],
        "enabled": True, "auto_approve": auto_approve,
    }]})
    return AcpManager(tmp_path, settings)


def test_permission_requests_are_denied_by_default(tmp_path):
    manager = permission_manager(tmp_path, False)
    try:
        result = manager.prompt("fake", "do something")
        assert result["reply"] == "cancelled:"
    finally:
        manager.close()


def test_auto_approve_selects_an_allow_option(tmp_path):
    manager = permission_manager(tmp_path, True)
    try:
        result = manager.prompt("fake", "do something")
        assert result["reply"] == "selected:allow-once"
    finally:
        manager.close()


LONG_AGENT = r'''
import json, sys

def send(message):
    print(json.dumps(message), flush=True)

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
        for index in range(600):
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": "s1",
                "update": {"sessionUpdate": "agent_message_chunk",
                           "content": {"type": "text", "text": f"{index % 10}"}},
            }})
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": request_id, "result": result})
'''


def test_long_streamed_replies_are_not_truncated_by_the_notification_buffer(tmp_path):
    script = tmp_path / "long_acp.py"
    script.write_text(LONG_AGENT, encoding="utf-8")
    settings = SettingsStore(tmp_path)
    settings.update({"acp_agents": [{
        "id": "long", "command": sys.executable, "args": [str(script)], "enabled": True,
    }]})
    manager = AcpManager(tmp_path, settings)
    try:
        result = manager.prompt("long", "count")
        assert len(result["reply"]) == 600
        assert result["reply"][:12] == "012345678901"
    finally:
        manager.close()


def test_result_content_is_not_duplicated_after_streamed_chunks(tmp_path):
    script = tmp_path / "dual_acp.py"
    script.write_text(r'''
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
                       "content": {"type": "text", "text": "hello"}},
        }}), flush=True)
        result = {"stopReason": "end_turn",
                  "content": [{"type": "text", "text": "hello"}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}), flush=True)
''', encoding="utf-8")
    settings = SettingsStore(tmp_path)
    settings.update({"acp_agents": [{
        "id": "dual", "command": sys.executable, "args": [str(script)], "enabled": True,
    }]})
    manager = AcpManager(tmp_path, settings)
    try:
        assert manager.prompt("dual", "say hello")["reply"] == "hello"
    finally:
        manager.close()


class SlowGateway:
    def stream(self, config, cancelled=None):
        yield {"type": "start"}
        for _ in range(200):
            if cancelled is not None and cancelled.is_set():
                yield {"type": "done", "reply": "stopped"}
                return
            time.sleep(0.005)
            yield {"type": "delta", "text": "x"}
        yield {"type": "done", "reply": "x" * 200}


def test_acp_server_cancel_notification_interrupts_a_running_prompt(tmp_path):
    server = AcpServer(SlowGateway(), tmp_path)
    session_id = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {},
    })["result"]["sessionId"]
    payload = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/prompt",
                    "params": {"sessionId": session_id,
                               "prompt": [{"type": "text", "text": "go"}]}}),
        json.dumps({"jsonrpc": "2.0", "method": "session/cancel",
                    "params": {"sessionId": session_id}}),
    ])
    output = io.StringIO()
    server.serve(io.StringIO(payload), output)
    responses = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
    prompt = [item for item in responses if item.get("id") == 2]
    assert prompt and prompt[-1]["result"]["stopReason"] == "cancelled"


SLOW_CANCEL_AGENT = r'''
import json, sys, threading, time

log_path = sys.argv[1] if len(sys.argv) > 1 else ""

def send(message):
    print(json.dumps(message), flush=True)

def later(request_id):
    time.sleep(3)
    send({"jsonrpc": "2.0", "id": request_id,
          "result": {"stopReason": "end_turn"}})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    request_id = message.get("id")
    method = message.get("method")
    if method == "session/cancel":
        if log_path:
            with open(log_path, "w", encoding="utf-8") as handle:
                handle.write(str((message.get("params") or {}).get("sessionId") or ""))
        continue
    if request_id is None:
        continue
    if method == "initialize":
        result = {"protocolVersion": 1}
    elif method == "session/new":
        result = {"sessionId": "s1"}
    elif method == "session/prompt":
        threading.Thread(target=later, args=(request_id,), daemon=True).start()
        continue
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": request_id, "result": result})
'''


def test_prompt_timeout_cancels_the_agent_turn(tmp_path):
    script = tmp_path / "slow_cancel_acp.py"
    script.write_text(SLOW_CANCEL_AGENT, encoding="utf-8")
    log = tmp_path / "cancel.txt"
    settings = SettingsStore(tmp_path)
    settings.update({"acp_agents": [{
        "id": "slow", "command": sys.executable,
        "args": [str(script), str(log)], "enabled": True,
    }]})
    manager = AcpManager(tmp_path, settings)
    try:
        with pytest.raises(Exception, match="did not answer"):
            manager.prompt("slow", "hi", timeout=0.2)
        assert wait_for(log.exists)
        assert log.read_text(encoding="utf-8") == "s1"
    finally:
        manager.close()


class ReasoningGateway:
    def __init__(self):
        self.configs = []

    def stream(self, config, cancelled=None):
        self.configs.append(config)
        yield {"type": "reasoning", "text": "thinking "}
        yield {"type": "delta", "text": "answer"}
        yield {"type": "done", "reply": "answer", "reasoning": "ignored"}


def test_mariana_agent_server_streams_thoughts_and_pins_model(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    gateway = ReasoningGateway()
    server = AcpServer(gateway, tmp_path, model="tiny-model")
    session_id = server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "session/new",
        "params": {"cwd": str(project)},
    })["result"]["sessionId"]
    output = io.StringIO()
    server._stdout = output
    answered = server.handle({
        "jsonrpc": "2.0", "id": 2, "method": "session/prompt",
        "params": {"sessionId": session_id,
                   "prompt": [{"type": "text", "text": "hello"}]},
    })
    assert answered["result"]["content"] == "answer"
    assert gateway.configs[0]["model"] == "tiny-model"
    assert f"Working directory: {project}" in gateway.configs[0]["messages"][0]["content"]
    lines = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
    thoughts = [line["params"]["update"]["content"]["text"] for line in lines
                if line.get("method") == "session/update"
                and line["params"]["update"]["sessionUpdate"] == "agent_thought_chunk"]
    assert thoughts == ["thinking "]
