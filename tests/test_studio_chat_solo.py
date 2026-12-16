"""Chat Solo tool loop: validation, tool calls, writes, failures and limits."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from pathlib import Path

import pytest

from mariana.studio.chat_solo import ChatSolo, _AnswerStream
from mariana.studio.errors import BadRequestError
from mariana.studio.chat_tools import READ_TOOLS, WEB_TOOLS, WRITE_TOOLS
from mariana.studio.skills import SkillStore

CHAT_JS = (Path(__file__).resolve().parents[1] / "mariana" / "studio" / "web"
           / "js" / "views" / "chat.js")


def chatjs_function(name: str) -> str:
    """One async function body from the Chat view source."""
    source = CHAT_JS.read_text(encoding="utf-8")
    start = source.index(f"async function {name}(")
    end = source.find("\n  async function ", start + 1)
    return source[start:end if end >= 0 else len(source)]


class SoloGateway:
    """A scripted gateway: each stream call returns the next reply."""

    def __init__(self, replies: list[str] | None = None):
        self.replies = list(replies or [])
        self.requests: list[dict] = []
        self.chat_requests: list[dict] = []

    def prepare(self, config, cancelled=None):
        model = str(config.get("model") or "")
        if model != "fake":
            raise BadRequestError("Model not found; choose an available chat model")
        return {
            "id": "fake", "name": "Fake", "kind": "fake", "kind_label": "Fake",
            "path": "", "available": True, "capabilities": {"chat": True},
        }, None

    def stream(self, config, cancelled=None):
        self.requests.append(copy.deepcopy(config))
        yield {"type": "start", "model_id": "fake", "name": "Fake", "kind": "Fake"}
        reply = self.replies.pop(0) if self.replies else json.dumps({"final": "done"})
        yield {
            "type": "done", "reply": reply,
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }

    def chat(self, config):
        self.chat_requests.append(copy.deepcopy(config))
        return {"reply": "plain", "usage": {"completion_tokens": 1}}


class StreamingGateway(SoloGateway):
    """A gateway that streams each reply in small delta events."""

    def stream(self, config, cancelled=None):
        self.requests.append(copy.deepcopy(config))
        yield {"type": "start", "model_id": "fake", "name": "Fake", "kind": "Fake"}
        reply = self.replies.pop(0) if self.replies else json.dumps({"final": "done"})
        for index in range(0, len(reply), 7):
            yield {"type": "delta", "text": reply[index:index + 7]}
        yield {
            "type": "done", "reply": reply,
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }


class ReasoningSoloGateway(StreamingGateway):
    """Stream a DSML block in reasoning, then a plain final answer."""

    def stream(self, config, cancelled=None):
        self.requests.append(copy.deepcopy(config))
        yield {"type": "start", "model_id": "fake", "name": "Fake", "kind": "Fake"}
        yield {"type": "reasoning", "text": (
            "I should read the notes.\n"
            '<｜｜DSML｜｜ invoke name="file.read">'
            '<｜｜DSML｜｜ parameter name="path" string="true">notes.txt</｜｜DSML｜｜ parameter>'
            '</｜｜DSML｜｜ invoke>\n'
            "The notes are clear."
        )}
        reply = json.dumps({"final": "The notes say hello."})
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply,
               "usage": {"prompt_tokens": 5, "completion_tokens": 2}}


def chat_config(**overrides) -> dict:
    config = {
        "model": "fake",
        "messages": [
            {"role": "user", "content": "My name is Ada."},
            {"role": "assistant", "content": "Hello Ada."},
            {"role": "user", "content": "What is in the notes?"},
        ],
        "system_prompt": "Be concise.",
    }
    return {**config, **overrides}


def read_events(service, config, cancelled=None) -> list[dict]:
    return [event for event in service.stream(config, cancelled) if event is not None]


def test_answer_stream_extracts_only_visible_text():
    final = _AnswerStream()
    assert final.feed('{"fi') == ""
    assert final.feed('nal": "Hel') == "Hel"
    assert final.feed("lo ") == "lo "
    assert final.feed("world") == "world"
    assert final.feed('"}') == ""
    assert final.feed("ignored") == ""

    tool = _AnswerStream()
    assert tool.feed('{"tool": "file.read", "input": {"path": "x"}}') == ""

    array = _AnswerStream()
    assert array.feed('[{"tool": "file.read"}]') == ""

    markup = _AnswerStream()
    assert markup.feed('<｜｜DSML｜｜invoke name="file.read">') == ""

    prose = _AnswerStream()
    assert prose.feed("Hello ") == "Hello "
    assert prose.feed("world") == "world"

    escaped = _AnswerStream()
    assert escaped.feed('{"final": "line\\n') == "line\n"
    assert escaped.feed('next \\"quoted\\""}') == 'next "quoted"'

    unicode_text = _AnswerStream()
    assert unicode_text.feed('{"final": "\\u00e9') == "é"
    assert unicode_text.feed(' \\ud83d') == " "
    assert unicode_text.feed('\\ude00"}') == "😀"


def test_solo_reasoning_done_event_hides_tool_markup(tmp_path):
    gateway = ReasoningSoloGateway()
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-reasoning"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")
    request = service.prepare(chat_config(
        chat_id="chat-reasoning", tools={"files": True}))

    events = read_events(service, request)
    done = events[-1]
    assert done["type"] == "done"
    assert "read the notes" in done["reasoning"]
    assert "notes are clear" in done["reasoning"]
    assert "DSML" not in done["reasoning"] and "invoke" not in done["reasoning"]
    assert "notes.txt" not in done["reasoning"]


def test_a_tool_loop_replays_reasoning_content_to_the_next_request(tmp_path):
    class ReasoningToolGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            yield {"type": "start", "model_id": "fake", "name": "Fake", "kind": "Fake"}
            yield {"type": "reasoning", "text": "Checked the plan."}
            reply = self.replies.pop(0) if self.replies else json.dumps({"final": "done"})
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "reasoning": "Checked the plan.",
                   "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

    gateway = ReasoningToolGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "The notes say hello."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-replay01"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")
    messages = [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer",
         "reasoning_content": "Earlier thought."},
        {"role": "user", "content": "Read notes.txt"},
    ]
    events = read_events(service, chat_config(
        chat_id="chat-replay01", tools={"files": True}, messages=messages))
    assert events[-1]["reply"] == "The notes say hello."
    first = gateway.requests[0]["messages"]
    earlier = next(item for item in first if item.get("role") == "assistant")
    assert earlier["reasoning_content"] == "Earlier thought."
    second = gateway.requests[1]["messages"]
    tool_turn = [item for item in second if item.get("role") == "assistant"][-1]
    assert "file.read" in tool_turn["content"]
    assert tool_turn["reasoning_content"] == "Checked the plan."


def test_a_solo_turn_streams_the_final_answer_but_not_the_tool_json(tmp_path):
    gateway = StreamingGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "The notes say hello."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool16"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")

    events = read_events(service, chat_config(
        chat_id="chat-tool16", tools={"files": True}))
    deltas = "".join(event["text"] for event in events if event["type"] == "delta")
    assert deltas == "The notes say hello."
    assert "file.read" not in deltas and '"tool"' not in deltas
    assert events[-1]["type"] == "done"
    assert events[-1]["reply"] == "The notes say hello."


def test_a_plain_prose_answer_streams_too(tmp_path):
    gateway = StreamingGateway(["A direct answer without JSON."])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool17"
    workspace.mkdir(parents=True)
    events = read_events(service, chat_config(
        chat_id="chat-tool17", tools={"files": True}))
    assert "".join(event["text"] for event in events if event["type"] == "delta") == (
        "A direct answer without JSON.")
    assert events[-1]["reply"] == "A direct answer without JSON."


def test_identical_reads_are_reused_within_a_turn(tmp_path, monkeypatch):
    executed = []

    def fake_executor(root, workspace, tools, cancelled, os_access=False, *, run_id="chat", permissions=None):
        def execute(member, tool_id, arguments):
            executed.append((tool_id, arguments))
            return {"path": arguments["path"], "content": "cached body"}, True
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "Read twice."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool18"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-tool18", tools={"files": True}))
    assert len(executed) == 1
    ends = [event for event in events if event["type"] == "tool_end"]
    assert len(ends) == 2 and all(event["ok"] for event in ends)
    assert ends[1].get("cached") is True
    second = json.dumps(gateway.requests[1]["messages"], ensure_ascii=False)
    assert second.count("cached body") >= 1


def test_a_transient_read_failure_is_retried_once(tmp_path, monkeypatch):
    attempts = []

    def fake_executor(root, workspace, tools, cancelled, os_access=False, *, run_id="chat", permissions=None):
        def execute(member, tool_id, arguments):
            attempts.append(tool_id)
            if len(attempts) == 1:
                return {"error": "connection reset by peer"}, False
            return {"path": arguments["path"], "content": "second try"}, True
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "Recovered."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool19"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-tool19", tools={"files": True}))
    tool_end = next(event for event in events if event["type"] == "tool_end")
    assert tool_end["ok"] is True and tool_end["attempts"] == 2
    assert attempts == ["file.read", "file.read"]
    assert "second try" in json.dumps(tool_end["output"], ensure_ascii=False)


def test_a_write_clears_reused_reads(tmp_path, monkeypatch):
    executed = []
    content = {"value": "old"}

    def fake_executor(root, workspace, tools, cancelled, os_access=False, *, run_id="chat", permissions=None):
        def execute(member, tool_id, arguments):
            executed.append(tool_id)
            if tool_id == "file.write":
                content["value"] = arguments["content"]
                return {"path": arguments["path"], "written": True}, True
            return {"path": arguments["path"], "content": content["value"]}, True
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"tool": "file.write",
                    "input": {"path": "notes.txt", "content": "new"}}),
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "Updated."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool20"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-tool20", tools={"files": True, "write": True, "web": False}))
    assert executed == ["file.read", "file.write", "file.read"]
    last = [event for event in events if event["type"] == "tool_end"][-1]
    assert "new" in json.dumps(last["output"], ensure_ascii=False)
    assert events[-1]["tools"]["changed_files"] == ["notes.txt"]


def test_a_failed_shell_that_changes_files_clears_reused_reads(tmp_path, monkeypatch):
    content = {"value": "original"}

    def fake_executor(root, workspace, tools, cancelled, os_access=False, *, run_id="chat", permissions=None):
        def execute(member, tool_id, arguments):
            if tool_id == "shell.exec":
                content["value"] = "changed"
                return {"ok": False, "returncode": 7}, False
            return {"path": arguments["path"], "content": content["value"]}, True
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"tool": "shell.exec", "input": {"command": "write then fail"}}),
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "Read the changed file."}),
    ])
    service = ChatSolo(tmp_path, gateway, settings={"allow_os_access": True})
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool21"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-tool21", tools={"files": True}))
    reads = [event for event in events
             if event["type"] == "tool_end" and event["tool"] == "file.read"]
    assert len(reads) == 2
    assert reads[1].get("cached") is not True
    assert "changed" in json.dumps(reads[1]["output"], ensure_ascii=False)


def test_independent_reads_run_in_parallel(tmp_path, monkeypatch):
    barrier = threading.Barrier(2)

    def fake_executor(root, workspace, tools, cancelled, os_access=False, *, run_id="chat", permissions=None):
        def execute(member, tool_id, arguments):
            barrier.wait(timeout=2)
            return {"path": arguments["path"], "content": arguments["path"]}, True
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)
    gateway = SoloGateway([
        json.dumps({"calls": [
            {"tool": "file.read", "input": {"path": "a.txt"}},
            {"tool": "file.read", "input": {"path": "b.txt"}},
        ]}),
        json.dumps({"final": "Both read."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool21"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-tool21", tools={"files": True}))
    ends = [event for event in events if event["type"] == "tool_end"]
    assert len(ends) == 2 and all(event["ok"] for event in ends)


def test_prepare_builds_the_solo_protocol_and_workspace(tmp_path):
    service = ChatSolo(tmp_path, SoloGateway())
    request = service.prepare(chat_config(chat_id="chat-tool01", tools={"files": True}))

    assert request.model == "fake" and request.model_name == "Fake"
    assert [tool["id"] for tool in request.tools] == [*READ_TOOLS, *WEB_TOOLS]
    assert request.workspace == tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool01"
    assert request.workspace.is_dir()
    assert "Solo tool protocol" in request.system
    assert "file.read" in request.system and '{"final"' in request.system
    assert "Input keys:" in request.system and "path (required)" in request.system
    assert "never wrap them in another input or arguments object" in request.system
    assert "agent-workspace/files/chats/chat-tool01" in request.system
    assert request.max_steps == 8 and request.max_seconds == 180.0

    legacy = service.prepare(chat_config())
    assert legacy.tools == [] and legacy.workspace is None

    writable = service.prepare(chat_config(
        chat_id="chat-tool02", tools={"files": False, "write": True, "web": False}))
    ids = [tool["id"] for tool in writable.tools]
    assert all(tool_id in ids for tool_id in READ_TOOLS)
    assert all(tool_id in ids for tool_id in WRITE_TOOLS)
    assert not any(tool_id in ids for tool_id in WEB_TOOLS)

    os_access = ChatSolo(tmp_path, SoloGateway(), settings=lambda: {"allow_os_access": True})
    elevated = os_access.prepare(chat_config(chat_id="chat-tool03", tools={"files": True}))
    assert {"shell.exec", "browser.fetch", "browser.act", "browser.screenshot",
            "vision.analyze", "env.create", "env.run", "code.verify", "file.write"} <= {
        tool["id"] for tool in elevated.tools}


def test_prepare_requires_a_saved_conversation_for_tools(tmp_path):
    service = ChatSolo(tmp_path, SoloGateway())
    for patch, message in (
        ({"model": ""}, "Choose a model"),
        ({"messages": []}, "Enter a message first"),
        ({"messages": [{"role": "assistant", "content": "hi"}]},
         "last message must be from you"),
        ({"messages": "nope"}, "messages must be a list"),
        ({"tools": {"files": True}}, "Save the conversation"),
        ({"chat_id": "../../outside", "tools": {"files": True}},
         "conversation id is not valid"),
        ({"chat_id": "chat-tool04", "tools": ["file.read"]}, "tools must be an object"),
        ({"chat_id": "chat-tool04", "tools": {"files": True}, "max_steps": 0},
         "max_steps must be between"),
        ({"chat_id": "chat-tool04", "tools": {"files": True}, "max_steps": 25},
         "max_steps must be between"),
    ):
        with pytest.raises(BadRequestError, match=message):
            service.prepare({**chat_config(), **patch})
    with pytest.raises(BadRequestError, match="JSON object"):
        service.prepare(["not", "a", "dict"])


def test_autonomous_solo_prepare_lifts_caps_and_sets_the_instruction(tmp_path):
    service = ChatSolo(tmp_path, SoloGateway())
    request = service.prepare(chat_config(
        chat_id="chat-tool22", tools={"files": True}, autonomous=True,
        max_steps=50, max_seconds=20_000,
    ))
    assert request.autonomous is True
    assert request.max_steps == 50 and request.max_seconds == 20_000.0
    assert "Autonomous mode" in request.system


def test_autonomous_solo_extends_steps_and_retries_the_output_budget(tmp_path):
    class BudgetGateway(SoloGateway):
        def __init__(self):
            super().__init__([])
            self.requests = []

        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            yield {"type": "start", "model_id": "fake", "name": "Fake", "kind": "Fake"}
            if len(self.requests) == 1:
                yield {"type": "done", "reply": "", "finish_reason": "length",
                       "usage": {"completion_tokens": config.get("max_tokens", 1024)}}
                return
            if len(self.requests) == 2:
                reply = json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}})
            else:
                reply = json.dumps({"final": "Finished autonomously."})
            yield {"type": "done", "reply": reply,
                   "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

    gateway = BudgetGateway()
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool23"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")
    events = read_events(service, chat_config(
        chat_id="chat-tool23", tools={"files": True}, max_steps=1,
        max_seconds=180, max_tokens=1024, effort="max", autonomous=True,
    ))
    done = events[-1]
    assert done["type"] == "done" and done["reply"] == "Finished autonomously."
    statuses = [event.get("message", "") for event in events if event["type"] == "status"]
    assert any("output budget" in message for message in statuses)
    assert any("Extended the step budget" in message for message in statuses)
    assert gateway.requests[0]["max_tokens"] == 1024
    assert gateway.requests[1]["max_tokens"] == 16_384
    assert all(request.get("effort") == "max" for request in gateway.requests)
    assert done["tools"]["limit"] >= done["tools"]["rounds"]
    assert done["tools"]["limit"] > 1


def test_autonomous_approval_confirmer_approves_and_audits(tmp_path):
    from mariana.studio.approvals import ApprovalRegistry
    from mariana.studio.chat_tools import approval_confirmer

    approvals = ApprovalRegistry(tmp_path)
    confirm = approval_confirmer(
        approvals, threading.Event(), parent_id="chat-auto", run_id="chat-solo",
        autonomous=True,
    )
    assert confirm("shell.exec", {"command": "ls"}, "needs approval") is True
    history = approvals.history()["decisions"]
    assert history and history[0]["decided_by"] == "autonomous"
    assert history[0]["tool"] == "shell.exec"


def test_a_solo_turn_reads_a_file_and_returns_the_final_answer(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "The notes say hello."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool06"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")

    events = read_events(service, chat_config(
        chat_id="chat-tool06", tools={"files": True}))
    kinds = [event["type"] for event in events]
    assert kinds[0] == "start"
    assert "tool_start" in kinds and "tool_end" in kinds
    assert kinds[-1] == "done"

    tool_end = next(event for event in events if event["type"] == "tool_end")
    assert tool_end["tool"] == "file.read" and tool_end["ok"] is True
    assert "hello" in json.dumps(tool_end["output"], ensure_ascii=False)

    second = gateway.requests[1]["messages"]
    assert any("Tool result for file.read" in message["content"] for message in second)
    assert any("hello" in message["content"] for message in second)

    done = events[-1]
    assert done["reply"] == "The notes say hello."
    assert done["usage"]["completion_tokens"] == 4
    assert done["tools"]["calls"][0]["tool"] == "file.read"
    assert done["tools"]["calls"][0]["ok"] is True
    assert "file.read" not in done["reply"]


def test_a_solo_turn_can_write_and_reports_changed_files(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "file.write", "input": {"path": "out.txt", "content": "hi"}}),
        json.dumps({"final": "Saved out.txt."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool07"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-tool07", tools={"files": True, "write": True, "web": False}))
    done = events[-1]
    assert (workspace / "out.txt").read_text(encoding="utf-8") == "hi"
    assert done["reply"] == "Saved out.txt."
    assert done["tools"]["changed_files"] == ["out.txt"]
    assert "Files changed: out.txt" in done["notice"]


def test_a_provider_notice_and_serving_model_survive_the_tool_loop(tmp_path):
    class NoticeGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            reply = self.replies.pop(0) if self.replies else json.dumps({"final": "done"})
            yield {
                "type": "done", "reply": reply,
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                "notice": "The provider fell back to the backup endpoint",
                "served_by": "backup-model",
            }

    service = ChatSolo(tmp_path, NoticeGateway([json.dumps({"final": "Answered."})]))
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-notice01"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-notice01", tools={"files": True}))
    done = events[-1]
    assert done["type"] == "done" and done["reply"] == "Answered."
    assert done["notice"] == "The provider fell back to the backup endpoint"
    assert done["served_by"] == "backup-model"


def test_a_provider_notice_is_combined_with_the_files_changed_notice(tmp_path):
    class NoticeGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            reply = self.replies.pop(0) if self.replies else json.dumps({"final": "done"})
            yield {
                "type": "done", "reply": reply,
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                "notice": "The provider retried with another model",
            }

    gateway = NoticeGateway([
        json.dumps({"tool": "file.write", "input": {"path": "out.txt", "content": "hi"}}),
        json.dumps({"final": "Saved out.txt."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-notice02"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-notice02", tools={"files": True, "write": True, "web": False}))
    done = events[-1]
    assert done["notice"] == ("The provider retried with another model · "
                              "Files changed: out.txt")


def test_a_successful_download_is_reported_as_a_changed_file(tmp_path, monkeypatch):
    def fake_executor(root, workspace, tools, cancelled, os_access=False, *, run_id="chat",
                      permissions=None):
        def execute(member, tool_id, arguments):
            assert tool_id == "download.fetch"
            return {"path": "downloads/report.csv", "written": True, "bytes": 12}, True
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)
    gateway = SoloGateway([
        json.dumps({"tool": "download.fetch", "input": {
            "url": "https://example.test/report.csv",
            "path": "downloads/report.csv",
        }}),
        json.dumps({"final": "Downloaded the report."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-download1"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-download1", tools={"files": True, "write": True, "web": False}))
    done = events[-1]
    assert done["tools"]["changed_files"] == ["downloads/report.csv"]
    assert "Files changed: downloads/report.csv" in done["notice"]


def test_web_only_tools_do_not_advertise_a_file_workspace(tmp_path):
    service = ChatSolo(tmp_path, SoloGateway())
    request = service.prepare(chat_config(
        chat_id="chat-webonly1", tools={"files": False, "web": True}))

    assert request.workspace is None
    assert [tool["id"] for tool in request.tools] == list(WEB_TOOLS)
    assert "File paths are relative to the conversation workspace" not in request.system
    assert "Conversation workspace:" not in request.system
    assert "agent-workspace/files/chats/chat-webonly1" not in request.system
    assert "Public web access is enabled" in request.system
    assert "web.search" in request.system and "news.headlines" in request.system
    assert not (tmp_path / "agent-workspace" / "files" / "chats"
                / "chat-webonly1").exists()


def test_the_solo_finalizer_rechecks_the_open_chat_after_saving():
    body = chatjs_function("generateReply")
    save = body.rfind("await saveChat(target);")
    guard = body.find("if (!ownsUi()) return;", save)
    changed = body.find("const changed =", save)
    assert save >= 0
    assert guard > save, "the finalizer must recheck ownsUi() after saving"
    assert guard < changed, "no preview or voice work may run for another chat"


def test_a_completed_solo_reply_is_not_cancelled_by_a_late_stream_error():
    body = chatjs_function("generateReply")
    catch = body.find("} catch (error) {")
    guard = body.find("if (!completed) {", catch)
    cancel = body.find("cancelAssistant();", catch)
    assert catch >= 0
    assert guard > catch, "a late abort or transport error must be ignored after done"
    assert guard < cancel, "a completed answer must never be cancelled"


def test_a_configured_deny_policy_blocks_a_solo_tool(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "I could not read it."}),
    ])
    service = ChatSolo(tmp_path, gateway, settings={
        "tool_permissions": {"default": "deny", "tools": {}},
    })
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-policy01"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("secret", encoding="utf-8")

    events = read_events(service, chat_config(
        chat_id="chat-policy01", tools={"files": True}))
    tool_end = next(event for event in events if event["type"] == "tool_end")
    assert tool_end["ok"] is False
    assert tool_end["output"]["permission"] == "deny"
    assert "denied" in tool_end["error"].lower()
    assert "secret" not in json.dumps(gateway.requests[1]["messages"])


def test_an_unavailable_tool_is_reported_back_to_the_model(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "shell.exec", "input": {"command": "id"}}),
        json.dumps({"final": "I cannot run commands."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool08"
    workspace.mkdir(parents=True)

    events = read_events(service, chat_config(
        chat_id="chat-tool08", tools={"files": True}))
    tool_end = next(event for event in events if event["type"] == "tool_end")
    assert tool_end["ok"] is False and "not available" in tool_end["error"]
    second = json.dumps(gateway.requests[1]["messages"], ensure_ascii=False)
    assert "not available" in second

    missing = SoloGateway([
        json.dumps({"tool": "file.read", "input": {}}),
        json.dumps({"final": "I need a path."}),
    ])
    events = read_events(ChatSolo(tmp_path, missing), chat_config(
        chat_id="chat-tool08", tools={"files": True}))
    tool_end = next(event for event in events if event["type"] == "tool_end")
    assert tool_end["ok"] is False and "missing path" in tool_end["error"]


def test_a_solo_turn_unwraps_a_nested_input_wrapper(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "file.read",
                    "input": {"input": {"path": "massextract/gui.py"}}}),
        json.dumps({"final": "Read it."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool22"
    workspace.mkdir(parents=True)
    (workspace / "massextract").mkdir()
    (workspace / "massextract" / "gui.py").write_text("value = 1\n", encoding="utf-8")

    events = read_events(service, chat_config(
        chat_id="chat-tool22", tools={"files": True}))
    end = next(event for event in events if event["type"] == "tool_end")
    assert end["ok"] is True, end.get("error")
    assert "value = 1" in json.dumps(end["output"])
    assert events[-1]["reply"] == "Read it."


def test_a_solo_turn_can_batch_several_tool_calls(tmp_path):
    gateway = SoloGateway([
        json.dumps({"calls": [
            {"tool": "file.read", "input": {"path": "a.txt"}},
            {"tool": "file.read", "input": {"path": "b.txt"}},
        ]}),
        json.dumps({"final": "Both files were read."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool15"
    workspace.mkdir(parents=True)
    (workspace / "a.txt").write_text("alpha", encoding="utf-8")
    (workspace / "b.txt").write_text("beta", encoding="utf-8")

    events = read_events(service, chat_config(
        chat_id="chat-tool15", tools={"files": True}))
    ends = [event for event in events if event["type"] == "tool_end"]
    assert len(ends) == 2 and all(event["ok"] for event in ends)
    assert events[-1]["reply"] == "Both files were read."
    second = json.dumps(gateway.requests[1]["messages"], ensure_ascii=False)
    assert "Tool results" in second and "alpha" in second and "beta" in second


def test_an_exhausted_output_budget_reports_an_actionable_error(tmp_path):
    class BudgetGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            yield {"type": "done", "reply": "", "finish_reason": "length",
                   "usage": {"completion_tokens": 8}}

    service = ChatSolo(tmp_path, BudgetGateway())
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool13"
    workspace.mkdir(parents=True)
    events = read_events(service, chat_config(
        chat_id="chat-tool13", tools={"files": True}))
    done = events[-1]
    assert done["type"] == "done" and done["finish_reason"] == "length"
    assert "output budget" in done["reply"] and "Maximum output tokens" in done["reply"]


def test_the_gateway_empty_reply_sentinel_still_reports_the_output_budget(tmp_path):
    from mariana.studio.models.backends import EMPTY_REPLY

    class SentinelGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            yield {"type": "done", "reply": EMPTY_REPLY, "empty": True,
                   "finish_reason": "length", "usage": {"completion_tokens": 8}}

    service = ChatSolo(tmp_path, SentinelGateway())
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool16"
    workspace.mkdir(parents=True)
    events = read_events(service, chat_config(
        chat_id="chat-tool16", tools={"files": True}))
    done = events[-1]
    assert done["type"] == "done" and done["finish_reason"] == "length"
    assert "output budget" in done["reply"]
    assert len(service.gateway.requests) == 1


def test_a_max_tokens_finish_reason_still_reports_the_output_budget(tmp_path):
    class MaxTokensGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            yield {"type": "done", "reply": "", "finish_reason": "max_tokens",
                   "usage": {"completion_tokens": 8}}

    service = ChatSolo(tmp_path, MaxTokensGateway())
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool18"
    workspace.mkdir(parents=True)
    events = read_events(service, chat_config(
        chat_id="chat-tool18", tools={"files": True}))
    done = events[-1]
    assert done["type"] == "done" and done["finish_reason"] == "length"
    assert "output budget" in done["reply"]


def test_a_tool_call_cut_off_by_the_token_limit_is_not_returned_as_prose(tmp_path):
    truncated = '{"tool": "file.read", "input": {"path": "notes.txt"'

    class TruncatedGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            self.requests.append(copy.deepcopy(config))
            yield {"type": "done", "reply": truncated, "finish_reason": "length",
                   "usage": {"completion_tokens": 20}}

    service = ChatSolo(tmp_path, TruncatedGateway())
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool17"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")
    events = read_events(service, chat_config(
        chat_id="chat-tool17", tools={"files": True}))
    done = events[-1]
    assert done["type"] == "done" and done["finish_reason"] == "length"
    assert "ran out of output while writing a tool call" in done["reply"]
    assert not any(event["type"] == "tool_start" for event in events)


def test_a_large_tool_batch_shares_the_observation_budget():
    from mariana.studio.chat_solo import _observation_prompt, MAX_OBSERVATION_TOTAL_CHARS

    observations = [
        {"tool": "file.read", "ok": True,
         "result": {"path": f"file{index}.py", "content": "x" * 5_000}}
        for index in range(8)
    ]
    message = _observation_prompt(observations)
    assert len(message) <= MAX_OBSERVATION_TOTAL_CHARS + 1_000
    assert all(f"file{index}.py" in message for index in range(8))
    assert message.count("file.read") == 8


def test_the_tool_round_limit_ends_with_a_readable_report(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": f"{index}.txt"}})
        for index in range(3)
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool09"
    workspace.mkdir(parents=True)
    for index in range(3):
        (workspace / f"{index}.txt").write_text(str(index), encoding="utf-8")

    events = read_events(service, chat_config(
        chat_id="chat-tool09", tools={"files": True}, max_steps=2))
    done = events[-1]
    assert done["type"] == "done" and done["finish_reason"] == "tool_limit"
    assert "all 2 tool rounds" in done["reply"]
    assert len(gateway.requests) == 2
    assert len(done["tools"]["calls"]) == 2


def test_cancellation_ends_the_solo_stream_with_an_error(tmp_path):
    service = ChatSolo(tmp_path, SoloGateway())
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool10"
    workspace.mkdir(parents=True)
    request = service.prepare(chat_config(
        chat_id="chat-tool10", tools={"files": True}))
    cancelled = threading.Event()
    iterator = service.stream(request, cancelled)
    assert next(iterator)["type"] == "start"
    cancelled.set()
    rest = [event for event in iterator if event is not None]
    assert rest[-1]["type"] == "error"
    assert rest[-1]["code"] == "cancelled"


def test_stop_while_a_tool_is_blocking_returns_without_waiting_for_it(tmp_path, monkeypatch):
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "never reached"}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-slowtool1"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")
    entered = threading.Event()

    def slow_executor(root, workspace, tools, cancelled, os_access=False, **kwargs):
        def execute(member, tool_id, arguments):
            entered.set()
            cancelled.wait(5)
            return {"error": "stopped"}, False
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", slow_executor)
    request = service.prepare(chat_config(
        chat_id="chat-slowtool1", tools={"files": True}))
    cancelled = threading.Event()
    iterator = service.stream(request, cancelled)
    assert next(iterator)["type"] == "start"
    tool_start = next(iterator)
    while tool_start is not None and tool_start.get("type") != "tool_start":
        tool_start = next(iterator)
    # Advance the generator into the worker; it yields a keep-alive while the
    # tool blocks, so one next() is enough to start it.
    assert next(iterator) is None
    assert entered.wait(5)
    cancelled.set()
    started = time.monotonic()
    rest = [event for event in iterator if event is not None]
    assert time.monotonic() - started < 2.0
    assert rest[-1]["type"] == "error" and rest[-1]["code"] == "cancelled"


def test_close_cancels_a_running_solo_loop(tmp_path):
    service = ChatSolo(tmp_path, SoloGateway())
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool14"
    workspace.mkdir(parents=True)
    request = service.prepare(chat_config(chat_id="chat-tool14", tools={"files": True}))
    token = threading.Event()
    iterator = service.stream(request, token)
    assert next(iterator)["type"] == "start"
    service.close()
    assert token.is_set()
    iterator.close()


def test_chat_runs_the_loop_to_completion(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "file.read", "input": {"path": "notes.txt"}}),
        json.dumps({"final": "Read it."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool11"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")

    result = service.chat(chat_config(chat_id="chat-tool11", tools={"files": True}))
    assert result["reply"] == "Read it."
    assert result["tools"]["calls"][0]["tool"] == "file.read"
    assert result["messages"][-1]["role"] == "user"

    plain = service.chat(chat_config())
    assert plain == {"reply": "plain", "usage": {"completion_tokens": 1}}
    assert gateway.chat_requests[-1]["model"] == "fake"


def write_installed_skill(store, skill_id, name, description, body, *, tags=()):
    folder = store.directory / skill_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(body, encoding="utf-8")
    (folder / "skill.json").write_text(json.dumps({
        "id": skill_id, "name": name, "description": description,
        "tags": list(tags), "enabled": True, "version": "1.0.0",
    }), encoding="utf-8")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    reviews = {}
    if store.reviews_path.is_file():
        reviews = json.loads(store.reviews_path.read_text(encoding="utf-8"))
    reviews[skill_id] = {
        digest: {"digest": digest, "verdict": "safe", "summary": "ok", "flags": []}
    }
    store.reviews_path.write_text(json.dumps(reviews), encoding="utf-8")


def test_skill_search_and_read_load_only_the_chosen_skill(tmp_path):
    gateway = SoloGateway([
        json.dumps({"tool": "skill.search", "input": {"query": "release automation"}}),
        json.dumps({"tool": "skill.read", "input": {"name": "release-06"}}),
        json.dumps({"final": "Used the release skill."}),
    ])
    store = SkillStore(tmp_path, gateway)
    for index in range(60):
        topic = ("release automation" if index % 6 == 0
                 else "spreadsheet summary" if index % 3 == 0 else "code review")
        write_installed_skill(
            store, f"skill-{index:02d}", f"Skill {index}", f"Handles {topic}",
            f"BODY-{index}: follow these instructions for {topic}.",
            tags=[f"group-{index % 4}"],
        )
    write_installed_skill(
        store, "release-06", "Release six", "Ship release candidates",
        "RELEASE-BODY: tag, verify, publish and report.", tags=["release"])

    service = ChatSolo(tmp_path, gateway, skills=store)
    events = read_events(service, chat_config(
        chat_id="chat-skill01", tools={"files": True}))

    assert events[-1]["type"] == "done" and events[-1]["reply"] == "Used the release skill."
    ends = [event for event in events if event["type"] == "tool_end"]
    assert [event["tool"] for event in ends] == ["skill.search", "skill.read"]
    assert all(event["ok"] for event in ends)

    # The first prompt carries the graph index, never the skill bodies.
    first = gateway.requests[0]["system_prompt"]
    assert "skill.search" in first and "skill.read" in first
    assert "BODY-" not in first and "RELEASE-BODY" not in first
    # The search result named the release skill and the read loaded only its body.
    assert "release-06" in json.dumps(gateway.requests[1]["messages"])
    assert "RELEASE-BODY" in json.dumps(gateway.requests[2]["messages"])
    assert "BODY-0" not in json.dumps(gateway.requests[2]["messages"])


def test_plain_chat_and_stream_use_the_system_with_untrusted_rules(tmp_path):
    from mariana.agents.untrusted import RULE_MARKER, UNTRUSTED_RULES

    gateway = SoloGateway()
    service = ChatSolo(tmp_path, gateway)
    prepared = service.prepare(chat_config())
    assert prepared.system.rstrip().endswith(UNTRUSTED_RULES)

    result = service.chat(chat_config())
    assert result["reply"] == "plain"
    sent = gateway.chat_requests[-1]["system_prompt"]
    assert sent.startswith("Be concise.")
    assert sent.rstrip().endswith(UNTRUSTED_RULES) and RULE_MARKER in sent

    read_events(service, chat_config())
    streamed = gateway.requests[-1]["system_prompt"]
    assert streamed.rstrip().endswith(UNTRUSTED_RULES)


def test_lessons_injected_with_complete_frame_and_rules_last(tmp_path, monkeypatch):
    import mariana.studio.chat_solo as solo_module
    from mariana.agents.untrusted import RULE_MARKER, UNTRUSTED_RULES
    from mariana.studio.lessons import LessonStore

    monkeypatch.setattr(solo_module, "MAX_SOLO_SYSTEM_CHARS", 5_000)
    store = LessonStore(tmp_path / "lessons", settings=lambda: {"lessons": {"mode": "inject"}})
    store.add("Always run the mapped test before the full suite.", workspace_id="chat-less01")
    service = ChatSolo(tmp_path, SoloGateway(), lessons=store)
    prepared = service.prepare(chat_config(
        chat_id="chat-less01", tools={"files": True},
        system_prompt="Follow these rules carefully. " + "x" * 4_500))
    assert prepared.system.rstrip().endswith(UNTRUSTED_RULES)
    assert "[[MARIANA_DATA nonce=" in prepared.system
    assert "[[END_MARIANA_DATA nonce=" in prepared.system
    assert "mapped test" in prepared.system
    assert prepared.system.index("[[END_MARIANA_DATA nonce=") < \
        prepared.system.index(RULE_MARKER)


def test_oversized_tool_result_keeps_spill_handle_within_budget(tmp_path):
    from mariana.agents.spill import SpillStore

    gateway = SoloGateway([
        json.dumps({"tool": "file.search", "input": {"query": "line", "path": "."}}),
        json.dumps({"final": "Done."}),
    ])
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-spill03"
    workspace.mkdir(parents=True)
    (workspace / "big.txt").write_text("line of text\n" * 20_000, encoding="utf-8")
    service = ChatSolo(tmp_path, gateway)
    events = read_events(service, chat_config(
        chat_id="chat-spill03", tools={"files": True}))
    assert events[-1]["type"] == "done" and events[-1]["reply"] == "Done."
    content = gateway.requests[1]["messages"][-1]["content"]
    assert "spill_id" in content and "spill.read" in content
    assert len(content) <= 6_400
    store = SpillStore(tmp_path, "chat/chat-spill03")
    listed = store.list()
    assert listed and listed[0]["spill_id"] in content
    assert '"query": "line"' in store.read(listed[0]["spill_id"], limit=10_000)["text"]


def test_tool_guidance_keeps_the_tail_of_a_long_system_prompt(tmp_path):
    from mariana.agents.untrusted import UNTRUSTED_RULES

    service = ChatSolo(tmp_path, SoloGateway())
    prompt = "BEGIN-RULES " + "S" * 3_000 + " END-MARKER"
    prepared = service.prepare(chat_config(
        chat_id="chat-sys001", tools={"files": True}, system_prompt=prompt))
    assert "BEGIN-RULES" in prepared.system and "END-MARKER" in prepared.system
    assert prepared.system.rstrip().endswith(UNTRUSTED_RULES)


def test_solo_puts_skills_before_the_untrusted_boundary_rules(tmp_path):
    from mariana.agents.untrusted import RULE_MARKER, UNTRUSTED_RULES

    class FakeSkills:
        def index(self):
            return "Skills: release-notes and code-review"

    gateway = SoloGateway()
    service = ChatSolo(tmp_path, gateway, skills=FakeSkills())
    prepared = service.prepare(chat_config(
        chat_id="chat-skill21", tools={"files": True}))
    assert "Skills: release-notes" in prepared.system
    assert prepared.system.rstrip().endswith(UNTRUSTED_RULES)
    assert prepared.system.index("Skills: release-notes") < \
        prepared.system.index(RULE_MARKER)
    read_events(service, chat_config(chat_id="chat-skill21", tools={"files": True}))
    sent = gateway.requests[0]["system_prompt"]
    assert sent.rstrip().endswith(UNTRUSTED_RULES)
    assert sent.index("Skills: release-notes") < sent.index(RULE_MARKER)


def test_lessons_keep_the_solo_protocol_and_tool_catalogue_intact(tmp_path):
    from mariana.agents.untrusted import RULE_MARKER, UNTRUSTED_RULES, new_envelope

    class FakeLessons:
        def inject(self, workspace_id="", query=""):
            return new_envelope().wrap("lessons", "lesson body " * 500)

        def record_run(self, workspace_id, **kwargs):
            return {}

    service = ChatSolo(tmp_path, SoloGateway(), lessons=FakeLessons())
    prepared = service.prepare(chat_config(
        chat_id="chat-less99", tools={"files": True},
        system_prompt="Follow these rules. " + "x" * 3_000))
    system = prepared.system
    assert "[[MARIANA_DATA nonce=" in system and "[[END_MARIANA_DATA nonce=" in system
    assert system.rstrip().endswith(UNTRUSTED_RULES)
    assert "lesson body" in system
    assert system.index("[[END_MARIANA_DATA nonce=") < system.index(RULE_MARKER)
    assert "Answer with a final object whenever you already know enough" in system
    for tool in prepared.tools:
        assert f"- {tool['id']}:" in system, tool["id"]


def test_provider_error_after_a_write_keeps_tool_activity(tmp_path, monkeypatch):
    def fake_executor(root, workspace, tools, cancelled, os_access=False, *,
                      run_id="chat", permissions=None, **kwargs):
        def execute(member, tool_id, arguments):
            return {"path": arguments["path"], "written": True}, True
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)

    class FailingGateway(SoloGateway):
        def stream(self, config, cancelled=None):
            if self.requests:
                raise RuntimeError("provider died")
            yield from super().stream(config, cancelled)

    gateway = FailingGateway([
        json.dumps({"tool": "file.write",
                    "input": {"path": "out.txt", "content": "hi"}}),
    ])
    service = ChatSolo(tmp_path, gateway)
    events = read_events(service, chat_config(
        chat_id="chat-err001", tools={"files": True, "write": True}))
    error = events[-1]
    assert error["type"] == "error" and "provider died" in error["error"]
    assert error["tools"]["changed_files"] == ["out.txt"]
    assert error["tools"]["calls"][0]["tool"] == "file.write"


def test_non_idempotent_tool_failures_are_not_retried(tmp_path, monkeypatch):
    attempts = []

    def fake_executor(root, workspace, tools, cancelled, os_access=False, *,
                      run_id="chat", permissions=None, **kwargs):
        def execute(member, tool_id, arguments):
            attempts.append((tool_id, arguments.get("method")))
            return {"error": "request timed out"}, False
        return execute

    monkeypatch.setattr("mariana.studio.chat_solo.tool_executor", fake_executor)
    gateway = SoloGateway([
        json.dumps({"tool": "http.fetch",
                    "input": {"url": "https://example.test/", "method": "POST"}}),
        json.dumps({"final": "Failed."}),
    ])
    service = ChatSolo(tmp_path, gateway)
    events = read_events(service, chat_config(
        chat_id="chat-retry1", tools={"files": False, "web": True}))
    tool_end = next(event for event in events if event["type"] == "tool_end")
    assert tool_end["ok"] is False
    assert attempts == [("http.fetch", "POST")]
    assert "attempts" not in tool_end


def test_prepare_passes_sampling_options_to_gateway_validation(tmp_path):
    class StrictGateway(SoloGateway):
        def prepare(self, config, cancelled=None):
            if config.get("temperature") == "hot":
                raise BadRequestError("temperature must be a number")
            return super().prepare(config, cancelled)

    service = ChatSolo(tmp_path, StrictGateway())
    with pytest.raises(BadRequestError, match="temperature"):
        service.prepare(chat_config(chat_id="chat-val001", tools={"files": True},
                                    temperature="hot"))


def test_side_question_snapshot_and_lessons_are_recorded_on_a_solo_run(tmp_path):
    from mariana.agents.untrusted import UNTRUSTED_RULES
    from mariana.studio.lessons import LessonStore

    class Capture:
        def __init__(self):
            self.captured = {}

        def capture(self, parent_id, snapshot):
            self.captured[parent_id] = snapshot
            return {"available": True}

    capture = Capture()
    service = ChatSolo(tmp_path, SoloGateway(), side_questions=capture)
    read_events(service, chat_config(chat_id="chat-side03"))
    snapshot = capture.captured["chat-side03"]
    assert snapshot["model"] == "fake"
    assert any(item["content"] == "My name is Ada." for item in snapshot["messages"])
    assert snapshot["system_prompt"].rstrip().endswith(UNTRUSTED_RULES)

    lessons = LessonStore(tmp_path / "lessons2", settings=lambda: {"lessons": {"mode": "shadow"}})
    gateway = SoloGateway([
        json.dumps({"final": "Lesson: Always rerun the mapped test after a change."}),
    ])
    runner = ChatSolo(tmp_path, gateway, lessons=lessons)
    events = read_events(runner, chat_config(
        chat_id="chat-less02", tools={"files": True}))
    assert events[-1]["type"] == "done"
    stored = lessons.list(workspace_id="chat-less02")
    assert stored["count"] >= 1
    assert any("mapped test" in item["text"] for item in stored["lessons"])


class ContextGateway(SoloGateway):
    """A Solo gateway that reports a context window and output limit."""

    def context_window(self, model_id=None, force=False):
        return {"id": "fake", "name": "Fake", "kind": "fake", "found": True,
                "context_window": 262_144, "source": "catalog", "unit": "tokens"}

    def output_limit(self, model_id=None):
        return 4_096


def test_default_solo_budget_scales_with_the_model_context_window(tmp_path):
    service = ChatSolo(tmp_path, ContextGateway())
    config = chat_config(chat_id="chat-budget01", tools={"files": True})
    request = service.prepare(config)
    assert request.max_steps > 8 and request.max_seconds > 180.0
    assert request.max_steps <= 24 and request.max_seconds <= 1_800.0
    explicit = service.prepare({**config, "max_steps": 2, "max_seconds": 30})
    assert explicit.max_steps == 2 and explicit.max_seconds == 30.0


def test_solo_budget_stays_at_defaults_without_a_reported_window(tmp_path):
    service = ChatSolo(tmp_path, SoloGateway())
    request = service.prepare(chat_config(chat_id="chat-budget02", tools={"files": True}))
    assert request.max_steps == 8 and request.max_seconds == 180.0
