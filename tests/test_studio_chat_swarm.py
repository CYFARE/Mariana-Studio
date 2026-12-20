"""Chat swarm mode: validation, tools, streaming, failure and cancellation."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from pathlib import Path

import pytest

from mariana.studio.chat_swarm import (
    ChatSwarm,
    _digest,
    _done,
    _reply_text,
    _summary,
)
from mariana.studio.chat_tools import (
    READ_TOOLS,
    WEB_TOOLS,
    WRITE_TOOLS,
    event_value,
    tool_definitions,
    tool_executor,
)
from mariana.studio.errors import BadRequestError, ConflictError, NotFoundError
from mariana.studio.skills import SkillStore
from mariana.workspace import chat_files_path
from tests.test_agents_swarm import SwarmGateway

CHAT_JS = (Path(__file__).resolve().parents[1] / "mariana" / "studio" / "web"
           / "js" / "views" / "chat.js")


def chatjs_function(name: str) -> str:
    """One async function body from the Chat view source."""
    source = CHAT_JS.read_text(encoding="utf-8")
    start = source.index(f"async function {name}(")
    end = source.find("\n  async function ", start + 1)
    return source[start:end if end >= 0 else len(source)]


class ChatGateway(SwarmGateway):
    """A scripted model gateway that answers Chat swarm prompts directly."""

    def __init__(self):
        super().__init__()
        self.member_calls: list[dict] = []

    def prepare(self, config, cancelled=None):
        model = str(config.get("model") or "")
        if model not in {"fake", "leader"}:
            raise BadRequestError("Model not found; choose an available chat model")
        return {"id": model, "name": model.title(), "available": True,
                "capabilities": {"chat": True}}, None

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "You are one member of the swarm" in system:
            self.member_calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({"final": "member finding"}),
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        return super().chat(config)


def chat_config(**overrides) -> dict:
    config = {
        "model": "fake",
        "messages": [
            {"role": "user", "content": "My name is Ada."},
            {"role": "assistant", "content": "Hello Ada."},
            {"role": "user", "content": "What is my name?"},
        ],
        "system_prompt": "Be concise.",
    }
    return {**config, **overrides}


def assembled_result() -> dict:
    """A timed-out swarm whose leader never synthesised; members wrote raw hand-offs."""
    return {
        "ok": True,
        "assembled": True,
        "timed_out": True,
        "final": "> The time budget ended before the leader could synthesise this run.\n\n"
                 "## Feed Collector\n\n" + "raw hand-off " * 500,
        "agents": [
            {"id": "feeds", "label": "Feed Collector", "status": "done",
             "output": ("RETRIEVAL RESULT — India headlines, 22 Nov 2026 (IST).\n\n"
                        "TOP CANDIDATES (ranked by significance):\n\n"
                        "    Hyderabad on high alert after an email warns of attacks\n"
                        "        Hindustan Times — https://example.test/a\n")},
            {"id": "web", "label": "Web Collector", "status": "done",
             "output": ("PATHS USED\n\nTOP 5 (ranked by significance)\n\n"
                        "    1. Rahul Gandhi calls RSS-BJP 'greedy, casteist male "
                        "chauvinists'; BJP says 'Don't need lectures' — Times Now, "
                        "22 Nov 2026 22:50 IST.\n")},
            {"id": "verify", "label": "Verifier & Ranker", "status": "failed",
             "output": "", "error": "Work budget exhausted before completion"},
        ],
    }


def test_an_assembled_swarm_reply_is_a_readable_report(tmp_path):
    result = assembled_result()
    summary = _summary(result)
    request = ChatSwarm(tmp_path, ChatGateway()).prepare(chat_config())
    payload = _done(request, result, summary)
    reply = payload["reply"]

    assert summary["assembled"] is True
    assert reply.startswith("**Time limit reached.** 2 of 3 agents delivered findings "
                            "before the deadline; the leader ran out of time")
    assert "**Delivered**" in reply
    assert "**Feed Collector** — Hyderabad on high alert after an email warns of attacks" in reply
    assert "**Web Collector** — Rahul Gandhi calls RSS-BJP" in reply
    assert "Times Now" not in reply
    assert "**Not delivered**" in reply
    assert "**Verifier & Ranker** — Work budget exhausted before completion" in reply
    assert "agent card below" in reply and "Research depth" in reply
    assert len(reply) < 1_500
    assert "notice" not in payload


def test_a_synthesised_reply_is_used_unchanged():
    assert _reply_text({"final": "merged answer", "assembled": False}) == "merged answer"
    assert _reply_text({"final": "", "assembled": False}) == "The swarm produced no output."


def test_the_handoff_digest_prefers_a_headline():
    assert _digest("") == ""
    assert _digest("A short finding.\n\nMore detail.") == "A short finding."
    assert _digest("## Findings\n\n- The first result\n- A second result") == "The first result"
    assert _digest("TOP 3\n\n1. A headline long enough to be useful — Source, 22 Nov") == (
        "A headline long enough to be useful")


def test_conversation_workspace_files_can_be_previewed(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    workspace = chat_files_path(tmp_path, "chat-abcdef", create=True)
    (workspace / "index.html").write_text(
        "<!DOCTYPE html><title>Home</title><style>body{color:#111}</style>", encoding="utf-8")
    (workspace / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 16)
    (workspace / "data.bin").write_bytes(b"\x00\x01\x02")
    (workspace / "long.txt").write_text("x" * 250_000, encoding="utf-8")
    (workspace / "huge.txt").write_text("y" * 1_200_000, encoding="utf-8")

    page = service.read_file("chat-abcdef", "index.html")
    assert page["name"] == "index.html" and page["kind"] == "text"
    assert page["language"] == "html" and page["mime"] == "text/html"
    assert page["content"].startswith("<!DOCTYPE html>") and page["truncated"] is False
    assert isinstance(page["version"], int) and page["version"] > 0

    image = service.read_file("chat-abcdef", "photo.png")
    assert image["kind"] == "image"
    assert image["data_url"].startswith("data:image/png;base64,")

    long_file = service.read_file("chat-abcdef", "long.txt")
    assert len(long_file["content"]) == 200_000 and long_file["truncated"] is True

    huge_file = service.read_file("chat-abcdef", "huge.txt")
    assert len(huge_file["content"]) == 200_000 and huge_file["truncated"] is True
    assert huge_file["bytes"] == 1_200_000

    with pytest.raises(BadRequestError, match="binary"):
        service.read_file("chat-abcdef", "data.bin")
    with pytest.raises(BadRequestError, match="outside the conversation workspace"):
        service.read_file("chat-abcdef", "../secret.txt")
    with pytest.raises(BadRequestError, match="Invalid conversation id"):
        service.read_file("../etc", "passwd")
    with pytest.raises(NotFoundError, match="no workspace files"):
        service.read_file("chat-zzzzzz", "index.html")
    with pytest.raises(NotFoundError, match="File not found"):
        service.read_file("chat-abcdef", "missing.html")


def test_a_synthesised_run_keeps_one_short_note(tmp_path):
    request = ChatSwarm(tmp_path, ChatGateway()).prepare(chat_config())
    summary = {"warnings": ["first warning", "second warning"],
               "changed_files": ["a.py"]}
    payload = _done(request, {"final": "answer", "assembled": False}, summary)
    assert payload["notice"] == "first warning (+1 more in the agent card) · Files changed: a.py"

    assembled = _done(request, {"final": "raw", "assembled": True, "timed_out": True},
                      {"warnings": ["late"], "changed_files": []})
    assert "notice" not in assembled


def test_summary_keeps_mission_views_and_bounds_the_report():
    summary = _summary({
        "ok": True, "swarm": "s1",
        "todos": {"steps": [{"id": "t1", "text": "X"}]},
        "graph": {"nodes": []}, "trace": {"entries": 1},
        "timeline": {"entries": [{"kind": "todo", "text": "claimed"}]},
        "trace_agents": [{"member": "a1", "entries": 1}],
        "criteria": [{"id": "g2", "label": "criterion", "status": "done"}],
        "progress": {"total": 1, "done": 1, "percent": 100},
        "mission": {"report": "r" * 7_000},
    })
    assert summary["timeline"]["entries"][0]["text"] == "claimed"
    assert summary["trace_agents"][0]["member"] == "a1"
    assert summary["criteria"][0]["status"] == "done"
    assert summary["progress"]["percent"] == 100
    assert len(summary["mission"]["report"]) == 6_000
    assert _summary({"ok": True, "mission": "not a dict"})["mission"]["report"] == ""


def test_summary_supplies_the_card_detail_fields():
    summary = _summary({
        "ok": True,
        "final": "**Merged answer**",
        "agents": [{
            "id": "a1", "context_granted": 1_200, "tool_retries": 2,
            "plan": [{"text": "Read the notes", "status": "done"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }],
    })

    agent = summary["agents"][0]
    assert agent["context_granted"] == 1_200 and agent["tool_retries"] == 2
    assert agent["plan"] == [{"text": "Read the notes", "status": "done"}]
    assert agent["usage"] == {"prompt_tokens": 3, "completion_tokens": 2}
    assert summary["final"] == "**Merged answer**"


def test_sse_payloads_are_finite_and_bounded():
    nested = 1
    for _ in range(20):
        nested = [nested]
    event = event_value({
        "type": "done", "nan": float("nan"), "inf": [float("inf"), 1.5],
        "text": "x" * 100_000, "deep": nested, "items": list(range(300)),
    })
    assert event["nan"] is None and event["inf"] == [None, 1.5]
    assert len(event["text"]) == 20_000
    assert event["items"] == list(range(200))
    encoded = json.dumps(event, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert json.loads(encoded) == event


def test_prepare_refuses_when_too_many_swarms_are_running(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    service._jobs.update(object() for _ in range(3))
    with pytest.raises(ConflictError, match="At most 3"):
        service.prepare(chat_config())


def test_stream_enforces_the_cap_even_if_prepare_raced(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    request = service.prepare(chat_config())
    service._jobs.update(object() for _ in range(3))
    with pytest.raises(ConflictError, match="At most 3"):
        next(service.stream(request))


def test_prepare_validates_and_bounds_a_chat_swarm(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    request = service.prepare(chat_config())
    assert request.model == "fake" and request.model_name == "Fake"
    assert request.strategy == "auto" and request.rounds == 1
    assert request.limits.max_rounds == request.rounds == 1
    assert request.limits.max_agents == 16 and request.limits.max_steps == 12
    assert request.limits.max_model_concurrency == 16
    assert request.limits.max_tool_concurrency == 32
    assert request.limits.max_reviews == 32
    assert request.limits.max_seconds == 300.0
    assert request.goal == "What is my name?"
    assert "Conversation system prompt:\nBe concise." in request.briefing
    assert "User: My name is Ada." in request.briefing
    assert "What is my name?" not in request.briefing

    for patch, message in (
        ({"model": ""}, "Choose a model"),
        ({"messages": []}, "Enter a message first"),
        ({"messages": [{"role": "assistant", "content": "hi"}]},
         "last message must be from you"),
        ({"messages": "nope"}, "messages must be a list"),
        ({"strategy": "magic"}, "strategy must be one of"),
        ({"max_agents": 999}, "max_agents must be between 1 and 64"),
        ({"max_steps": 0}, "max_steps must be between 1 and 24"),
        ({"rounds": 3}, "rounds must be between 0 and 2"),
        ({"max_seconds": 5}, "max_seconds must be between"),
        ({"leader_model": "missing"}, "Model not found"),
    ):
        with pytest.raises(BadRequestError, match=message):
            service.prepare({**chat_config(), **patch})
    with pytest.raises(BadRequestError, match="JSON object"):
        service.prepare(["not", "a", "dict"])

    leader = service.prepare(chat_config(leader_model="leader"))
    assert leader.leader_model == "leader"

    extended = service.prepare(chat_config(max_seconds=1800, max_steps=24))
    assert extended.limits.max_seconds == 1800.0 and extended.limits.max_steps == 24
    zero = service.prepare(chat_config(rounds=0))
    assert zero.rounds == 0 and zero.limits.max_rounds == 0
    two = service.prepare(chat_config(rounds=2))
    assert two.rounds == 2 and two.limits.max_rounds == 2
    for patch, message in (
        ({"max_seconds": 1801}, "max_seconds must be between"),
        ({"max_steps": 25}, "max_steps must be between"),
    ):
        with pytest.raises(BadRequestError, match=message):
            service.prepare({**chat_config(), **patch})

    autonomous = service.prepare(chat_config(autonomous=True))
    assert autonomous.autonomous is True and autonomous.limits.autonomous is True
    assert autonomous.limits.max_seconds == 3600.0
    assert autonomous.limits.max_steps == 64
    assert "Autonomous mode" in autonomous.system
    long_run = service.prepare(chat_config(
        autonomous=True, max_seconds=20_000, max_steps=100,
    ))
    assert long_run.limits.max_seconds == 20_000.0 and long_run.limits.max_steps == 100


def test_stream_runs_a_tool_less_swarm_and_ends_with_the_synthesis(tmp_path):
    gateway = ChatGateway()
    service = ChatSwarm(tmp_path, gateway)
    events = [event for event in service.stream(chat_config()) if event is not None]
    kinds = [event["type"] for event in events]
    assert kinds[0] == "swarm_start"
    assert "swarm_plan" in kinds
    assert kinds.count("swarm_agent_end") >= 2
    assert kinds[-1] == "done"

    done = events[-1]
    assert done["reply"] == "merged answer"
    assert done["kind"] == "Swarm"
    assert done["swarm"]["status"] == "completed"
    assert len(done["swarm"]["agents"]) == 2
    assert done["swarm"]["reviews"]
    assert done["usage"]["completion_tokens"] > 0
    assert done["tokens_per_second"] > 0
    assert any("snapshot" in event for event in events)

    member = gateway.member_calls[0]
    system = member["messages"][0]["content"]
    assert "Available tools:\n- none" in system
    assert "User: My name is Ada." in system
    assert "no project workspace and no tools" in system
    assert "What is my name?" in member["messages"][-1]["content"]


def test_stream_reports_a_failed_swarm_in_band(tmp_path):
    class FailingGateway(ChatGateway):
        def chat(self, config):
            if "You are one member of the swarm" in config["messages"][0]["content"]:
                raise RuntimeError("model down")
            return super().chat(config)

    service = ChatSwarm(tmp_path, FailingGateway())
    events = [event for event in service.stream(chat_config()) if event is not None]
    final = events[-1]
    assert final["type"] == "error"
    assert "Every swarm member failed" in final["error"]
    assert final["swarm"]["status"] == "failed"
    assert all(agent["ok"] is False for agent in final["swarm"]["agents"])


def test_cancellation_ends_the_stream_with_an_error_event(tmp_path):
    class BlockingGateway(ChatGateway):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def chat(self, config):
            if "Plan a focused team" in config["messages"][0]["content"]:
                self.started.set()
                self.release.wait(5)
            return super().chat(config)

    gateway = BlockingGateway()
    service = ChatSwarm(tmp_path, gateway)
    cancelled = threading.Event()
    iterator = service.stream(chat_config(), cancelled)
    assert next(iterator)["type"] == "swarm_start"
    assert gateway.started.wait(2)
    cancelled.set()
    gateway.release.set()
    rest = [event for event in iterator if event is not None]
    assert rest[-1]["type"] == "error"
    assert "cancelled" in rest[-1]["error"].lower()


def test_close_cancels_running_swarms(tmp_path):
    class BlockingGateway(ChatGateway):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def chat(self, config):
            if "Plan a focused team" in config["messages"][0]["content"]:
                self.started.set()
                self.release.wait(5)
            return {"reply": json.dumps({"final": "too late"}), "usage": {}}

    gateway = BlockingGateway()
    service = ChatSwarm(tmp_path, gateway)
    iterator = service.stream(chat_config())
    assert next(iterator)["type"] == "swarm_start"
    assert gateway.started.wait(2)
    service.close()
    gateway.release.set()
    rest = [event for event in iterator if event is not None]
    assert rest and rest[-1]["type"] == "error"


def test_prepare_enables_read_tools_with_a_conversation_workspace(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    request = service.prepare(chat_config(chat_id="chat-tool01", tools={"files": True}))
    assert [tool["id"] for tool in request.tools] == [*READ_TOOLS, *WEB_TOOLS]
    assert request.workspace == tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool01"
    assert request.workspace.is_dir()
    assert request.allow_write is False and request.web is True
    assert "no tools" not in request.system
    assert "file.read" in request.system and "Public web access is enabled" in request.system
    assert "agent-workspace/files/chats/chat-tool01" in request.briefing
    assert "no project workspace" not in request.briefing


def test_web_only_swarm_tools_have_no_file_workspace(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    request = service.prepare(chat_config(
        chat_id="chat-webonly1", tools={"files": False, "web": True}))

    assert request.workspace is None
    assert [tool["id"] for tool in request.tools] == list(WEB_TOOLS)
    assert "File paths are relative to the conversation workspace" not in request.system
    assert "agent-workspace/files/chats/chat-webonly1" not in request.briefing
    assert "Public web access is enabled" in request.system
    assert not (tmp_path / "agent-workspace" / "files" / "chats"
                / "chat-webonly1").exists()


def test_the_swarm_finalizer_rechecks_the_open_chat_after_saving():
    body = chatjs_function("generateSwarm")
    save = body.rfind("await saveChat(target);")
    guard = body.find("if (!ownsUi()) return;", save)
    changed = body.find("const changed =", save)
    assert save >= 0
    assert guard > save, "the finalizer must recheck ownsUi() after saving"
    assert guard < changed, "no preview or voice work may run for another chat"


def test_a_completed_swarm_reply_is_not_cancelled_by_a_late_stream_error():
    body = chatjs_function("generateSwarm")
    catch = body.find("} catch (error) {")
    guard = body.find("if (!completed) {", catch)
    cancel = body.find("cancelAssistant();", catch)
    assert catch >= 0
    assert guard > catch, "a late abort or transport error must be ignored after done"
    assert guard < cancel, "a completed answer must never be cancelled"


def test_prepare_carries_the_server_tool_policy(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway(), settings={
        "tool_permissions": {"default": "deny", "tools": {}},
    })
    request = service.prepare(chat_config(chat_id="chat-policy01", tools={"files": True}))
    assert request.permissions == {"default": "deny", "tools": {}}


def test_write_and_web_flags_extend_the_tool_set(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    request = service.prepare(chat_config(
        chat_id="chat-tool02", tools={"files": False, "write": True, "web": True},
    ))
    ids = [tool["id"] for tool in request.tools]
    assert all(tool_id in ids for tool_id in READ_TOOLS)  # writes imply reading
    assert all(tool_id in ids for tool_id in WRITE_TOOLS)
    assert all(tool_id in ids for tool_id in WEB_TOOLS)
    assert request.allow_write is True and request.web is True
    web = next(tool for tool in request.tools if tool["id"] == "http.fetch")
    assert web["config"]["allow_private"] is False
    assert any(tool["id"] == "news.headlines" for tool in request.tools)
    assert "Public web access is enabled" in request.system


def test_tools_need_a_valid_saved_conversation(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    with pytest.raises(BadRequestError, match="Save the conversation"):
        service.prepare(chat_config(tools={"files": True}))
    with pytest.raises(BadRequestError, match="conversation id is not valid"):
        service.prepare(chat_config(chat_id="../../outside", tools={"files": True}))
    with pytest.raises(BadRequestError, match="tools must be an object"):
        service.prepare(chat_config(chat_id="chat-tool03", tools=["file.read"]))
    # No tools key means the older tool-less behaviour, even without an id.
    legacy = service.prepare(chat_config())
    assert legacy.tools == [] and legacy.workspace is None


def test_the_executor_reads_the_workspace_and_blocks_escapes(tmp_path):
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool04"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello from the workspace", encoding="utf-8")
    execute = tool_executor(tmp_path, workspace, tool_definitions(True, False, False),
                            threading.Event())

    observation, ok = execute({"id": "a1"}, "file.read", {"path": "notes.txt"})
    assert ok is True and observation["content"] == "hello from the workspace"

    observation, ok = execute({"id": "a1"}, "file.read", {"path": "../outside.txt"})
    assert ok is False and "inside the file sandbox" in observation["error"]

    denied = tool_executor(
        tmp_path, workspace, tool_definitions(True, False, False), threading.Event(),
        permissions={"default": "deny", "tools": {}})
    observation, ok = denied({"id": "a1"}, "file.read", {"path": "notes.txt"})
    assert ok is False and observation["permission"] == "deny"

    observation, ok = execute({"id": "a1"}, "shell.exec", {"command": "id"})
    assert ok is False and "not available" in observation["error"]


def test_web_fetch_stays_public_only(tmp_path):
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool05"
    workspace.mkdir(parents=True)
    execute = tool_executor(tmp_path, workspace, tool_definitions(False, False, True),
                            threading.Event())
    observation, ok = execute({"id": "a1"}, "http.fetch", {"url": "http://127.0.0.1:1/"})
    assert ok is False and "Private addresses are blocked" in observation["error"]


def test_web_tools_include_news_and_os_access_adds_shell(tmp_path):
    tools = {tool["id"]: tool for tool in tool_definitions(True, False, True)}
    assert {"web.search", "http.fetch", "news.headlines"} <= set(tools)
    assert tools["web.search"]["config"]["region"] == "IN"
    assert tools["web.search"]["config"]["include_summary"] is True
    assert "shell.exec" not in tools

    os_tools = {tool["id"]: tool for tool in tool_definitions(True, False, True, True)}
    assert {"shell.exec", "browser.fetch", "browser.act", "browser.screenshot",
            "vision.analyze", "env.create", "env.run", "code.verify"} <= set(os_tools)
    assert {"file.inspect", "image.inspect", "env.inspect", "code.outline"} <= set(os_tools)
    assert "file.write" in os_tools  # OS access includes workspace writes
    assert os_tools["http.fetch"]["config"]["allow_private"] is True
    assert os_tools["web.search"]["config"]["allow_private"] is True
    assert os_tools["news.headlines"]["config"]["region"] == "IN"


def test_os_access_is_a_server_setting(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway(),
                        settings=lambda: {"allow_os_access": True})
    request = service.prepare(chat_config(chat_id="chat-tool08", tools={"files": True}))
    ids = {tool["id"] for tool in request.tools}
    assert {"shell.exec", "browser.fetch", "file.write", "http.fetch", "web.search", "news.headlines"} <= ids
    assert request.os_access is True and request.allow_write is True
    assert "OS access is enabled" in request.system


def test_writes_require_the_write_flag(tmp_path):
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool07"
    workspace.mkdir(parents=True)
    read_only = tool_executor(tmp_path, workspace, tool_definitions(True, False, False),
                              threading.Event())
    observation, ok = read_only({"id": "a1"}, "file.write",
                                {"path": "out.txt", "content": "hi"})
    assert ok is False and "not available" in observation["error"]
    assert not (workspace / "out.txt").exists()

    writable = tool_executor(tmp_path, workspace, tool_definitions(True, True, False),
                             threading.Event())
    observation, ok = writable({"id": "a1"}, "file.write",
                               {"path": "out.txt", "content": "hi"})
    assert ok is True and (workspace / "out.txt").read_text(encoding="utf-8") == "hi"


def test_a_swarm_member_can_read_a_workspace_file(tmp_path):
    class ToolGateway(ChatGateway):
        def __init__(self):
            super().__init__()
            self.member_steps = 0

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "read the notes"}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                self.member_calls.append(copy.deepcopy(config))
                self.member_steps += 1
                if self.member_steps == 1:
                    return {"reply": json.dumps({
                        "tool": "file.read", "input": {"path": "notes.txt"},
                    }), "usage": {}}
                return {"reply": json.dumps({"final": "the notes say hello"}), "usage": {}}
            return super().chat(config)

    gateway = ToolGateway()
    service = ChatSwarm(tmp_path, gateway)
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool06"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello", encoding="utf-8")
    events = [event for event in service.stream(chat_config(
        chat_id="chat-tool06", tools={"files": True},
    )) if event is not None]

    tool_events = [event for event in events if event["type"] == "swarm_agent_tool"]
    assert any(event.get("ok") is True and event.get("tool") == "file.read"
               for event in tool_events)
    assert any("hello" in json.dumps(event.get("output"), ensure_ascii=False)
               for event in tool_events)
    assert any(tool["id"] == "file.read" for tool in gateway.member_calls[0]["tools"])
    done = events[-1]
    assert done["type"] == "done"
    assert "file.read" in done["swarm"]["tools"]


def install_swarm_skill(store, skill_id, name, description, body):
    folder = store.directory / skill_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(body, encoding="utf-8")
    (folder / "skill.json").write_text(json.dumps({
        "id": skill_id, "name": name, "description": description,
        "tags": [], "enabled": True, "version": "1.0.0",
    }), encoding="utf-8")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    reviews = {}
    if store.reviews_path.is_file():
        reviews = json.loads(store.reviews_path.read_text(encoding="utf-8"))
    reviews[skill_id] = {
        digest: {"digest": digest, "verdict": "safe", "summary": "ok", "flags": []}
    }
    store.reviews_path.write_text(json.dumps(reviews), encoding="utf-8")


def test_prepare_adds_skill_graph_tools_without_loading_bodies(tmp_path):
    store = SkillStore(tmp_path, ChatGateway())
    for index in range(30):
        install_swarm_skill(
            store, f"skill-{index:02d}", f"Skill {index}",
            f"Handles workflow {index}", f"BODY-{index}: private instructions.")
    service = ChatSwarm(tmp_path, ChatGateway(), skills=store)
    request = service.prepare(chat_config(chat_id="chat-tool09", tools={"files": True}))

    ids = [tool["id"] for tool in request.tools]
    assert ids[-2:] == ["skill.search", "skill.read"]
    assert "skill.search" in request.system and "skill.read" in request.system
    assert "skill.search" in request.skills
    assert "BODY-" not in request.system and "BODY-" not in request.skills


def test_prepare_applies_lessons_and_side_questions_capture_the_goal(tmp_path):
    from mariana.agents.untrusted import RULE_MARKER, UNTRUSTED_RULES
    from mariana.studio.lessons import LessonStore

    class Capture:
        def __init__(self):
            self.captured = {}

        def capture(self, parent_id, snapshot):
            self.captured[parent_id] = snapshot
            return {"available": True}

    store = LessonStore(tmp_path / "lessons", settings=lambda: {"lessons": {"mode": "inject"}})
    store.add("Always run the mapped test before the full suite.", workspace_id="chat-swarm01")
    capture = Capture()
    service = ChatSwarm(tmp_path, ChatGateway(), lessons=store, side_questions=capture)
    request = service.prepare(chat_config(chat_id="chat-swarm01"))
    assert request.system.rstrip().endswith(UNTRUSTED_RULES)
    assert "[[END_MARIANA_DATA nonce=" in request.system
    assert request.system.index("[[END_MARIANA_DATA nonce=") < \
        request.system.index(RULE_MARKER)
    events = [event for event in service.stream(chat_config(chat_id="chat-swarm01"))
              if event is not None]
    assert events[-1]["type"] == "done"
    assert capture.captured["chat-swarm01"]["model"] == "fake"
    captured_messages = capture.captured["chat-swarm01"]["messages"]
    assert captured_messages[-1]["content"] == "What is my name?"
    assert any(item["content"] == "My name is Ada." for item in captured_messages)


def test_swarm_keeps_long_system_prompt_and_lessons_whole(tmp_path):
    from mariana.agents.swarm import SwarmCoordinator
    from mariana.agents.untrusted import RULE_MARKER, UNTRUSTED_RULES, new_envelope

    class FakeSkills:
        def index(self):
            return "Skills: " + "; ".join(f"skill-{index:02d}" for index in range(120))

    class FakeLessons:
        def inject(self, workspace_id="", query=""):
            return new_envelope().wrap("lessons", "lesson detail " * 400)

    service = ChatSwarm(tmp_path, ChatGateway(), skills=FakeSkills(), lessons=FakeLessons())
    request = service.prepare(chat_config(
        chat_id="chat-longsys1", tools={"files": True}, system_prompt="S" * 3_000))
    assert request.system.rstrip().endswith(UNTRUSTED_RULES)
    assert "[[END_MARIANA_DATA nonce=" in request.system
    assert "lesson detail" in request.system and RULE_MARKER in request.system
    coordinator = SwarmCoordinator(
        gateway=ChatGateway(), swarm_id="swarm-long-system", goal=request.goal,
        model=request.model, system=request.system, tools=request.tools,
        limits=request.limits,
    )
    assert "[[END_MARIANA_DATA nonce=" in coordinator.system
    assert "lesson detail" in coordinator.system
    assert coordinator.system.rstrip().endswith(UNTRUSTED_RULES)


def test_swarm_briefing_keeps_the_newest_turns_under_budget(tmp_path):
    from mariana.agents.swarm import SwarmCoordinator, SwarmLimits, SwarmMember
    from mariana.studio.chat_swarm import MAX_BRIEFING_CHARS

    service = ChatSwarm(tmp_path, ChatGateway())
    history = []
    for index in range(8):
        history.append({"role": "user", "content": f"OLD-USER-{index} " + "u" * 4_000})
        history.append({"role": "assistant", "content": f"OLD-BOT-{index} " + "a" * 4_000})
    history.append({"role": "user", "content": "LATEST-PRIOR-CONTEXT-NEEDLE " + "z" * 3_000})
    history.append({"role": "assistant", "content": "Acknowledged."})
    history.append({"role": "user", "content": "Current question"})
    request = service.prepare(chat_config(
        messages=history, chat_id="chat-brief01", tools={"files": True}))
    assert len(request.briefing) <= MAX_BRIEFING_CHARS
    assert "LATEST-PRIOR-CONTEXT-NEEDLE" in request.briefing
    assert "OLD-USER-0" not in request.briefing
    coordinator = SwarmCoordinator(
        gateway=ChatGateway(), swarm_id="swarm-brief", goal=request.goal,
        model=request.model, briefing=request.briefing, tools=request.tools,
        limits=SwarmLimits(max_agents=2),
    )
    member = SwarmMember(id="a1", label="A", role="reader", task="answer")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}
    prompt = "\n".join(str(item.get("content") or "")
                       for item in coordinator._member_messages(member, "work", []))
    assert "LATEST-PRIOR-CONTEXT-NEEDLE" in prompt


def test_a_long_swarm_reply_is_not_cut_at_the_event_string_cap(tmp_path, monkeypatch):
    import mariana.studio.chat_swarm as swarm_module

    long_answer = "A" * 25_000

    class FakeCoordinator:
        def __init__(self, **kwargs):
            self.id = "swarm-fake-long"

        def run(self, **kwargs):
            return {"ok": True, "assembled": False, "final": long_answer,
                    "agents": [], "elapsed": 0.1, "usage": {}, "swarm": self.id}

        def export_state(self):
            return {}

    monkeypatch.setattr(swarm_module, "SwarmCoordinator", FakeCoordinator)
    service = ChatSwarm(tmp_path, ChatGateway())
    events = [event for event in service.stream(chat_config(chat_id="chat-longr1"))
              if event is not None]
    done = next(event for event in events if event["type"] == "done")
    assert len(done["reply"]) == 25_000


def test_swarm_lessons_fall_back_to_mission_criteria(tmp_path, monkeypatch):
    import mariana.studio.chat_swarm as swarm_module

    recorded = {}

    class FakeLessons:
        def inject(self, workspace_id="", query=""):
            return ""

        def record_run(self, workspace_id, **kwargs):
            recorded.update({"workspace_id": workspace_id, **kwargs})
            return {"added": [], "skipped": 0}

    class FakeCoordinator:
        def __init__(self, **kwargs):
            self.id = "chat-swarm-criteria"
            self.options = kwargs

        def export_state(self):
            return {"version": 1}

        def run(self, **kwargs):
            return {
                "ok": True, "final": "Done with findings.", "agents": [],
                "mission": {"criteria": [
                    {"label": "Tests pass", "text": "Run the full suite"},
                    {"label": "Docs updated", "text": "Update the runbook"}]},
            }

    monkeypatch.setattr(swarm_module, "SwarmCoordinator", FakeCoordinator)
    service = ChatSwarm(tmp_path, ChatGateway(), lessons=FakeLessons())
    events = [event for event in service.stream(chat_config(chat_id="chat-less04"))
              if event is not None]
    assert events[-1]["type"] == "done"
    assert recorded["workspace_id"] == "chat-less04"
    assert recorded["status"] == "completed"
    assert recorded["findings"] == [
        {"label": "Tests pass", "text": "Run the full suite"},
        {"label": "Docs updated", "text": "Update the runbook"}]


def test_skill_tools_respect_the_chat_tool_policy(tmp_path):
    store = SkillStore(tmp_path, ChatGateway())
    install_swarm_skill(store, "release", "Release", "Ship the package", "Body.")
    workspace = tmp_path / "agent-workspace" / "files" / "chats" / "chat-tool10"
    workspace.mkdir(parents=True)
    tools = tool_definitions(True, False, False, skills=True)

    denied = tool_executor(
        tmp_path, workspace, tools, threading.Event(), skills=store,
        permissions={"default": "allow", "tools": {"skill.search": {
            "always_deny": [{"pattern": "release"}],
        }}},
    )
    observation, ok = denied({"id": "a1"}, "skill.search", {"query": "release"})
    assert ok is False and observation["permission"] == "deny"
    assert "deny rule" in observation["error"]

    allowed = tool_executor(
        tmp_path, workspace, tools, threading.Event(), skills=store,
        permissions={"default": "allow", "tools": {}},
    )
    observation, ok = allowed({"id": "a1"}, "skill.search", {"query": "release"})
    assert ok is True and observation["skills"][0]["id"] == "release"
    observation, ok = allowed({"id": "a1"}, "skill.read", {"name": "release"})
    assert ok is True and observation["content"] == "Body."


def test_workspace_file_versions_are_javascript_safe_and_round_trip(tmp_path):
    service = ChatSwarm(tmp_path, ChatGateway())
    workspace = chat_files_path(tmp_path, "chat-abcdef", create=True)
    path = workspace / "notes.md"
    path.write_text("hello", encoding="utf-8")

    page = service.read_file("chat-abcdef", "notes.md")
    source = service.document_source("chat-abcdef", "notes.md")
    assert isinstance(page["version"], int) and page["version"] > 0
    assert page["version"] <= (2 ** 53) - 1
    assert source["version"] == page["version"]
    # A browser JSON round-trip must keep the exact version for optimistic saves.
    browser_version = json.loads(json.dumps(page["version"]))
    assert browser_version == page["version"]

    import time as _time
    _time.sleep(0.005)
    saved = service.save_file("chat-abcdef", {
        "path": "notes.md", "content": "changed",
        "expected_version": browser_version,
    })
    assert saved["file"]["content"] == "changed"
    assert saved["file"]["version"] != page["version"]
    with pytest.raises(ConflictError, match="changed in the workspace"):
        service.save_file("chat-abcdef", {
            "path": "notes.md", "content": "stale",
            "expected_version": browser_version,
        })
    assert path.read_text(encoding="utf-8") == "changed"
