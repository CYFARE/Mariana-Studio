"""Frozen-snapshot side questions: lifecycle, streaming, history and limits."""

from __future__ import annotations

import time

import pytest

from mariana.studio.errors import BadRequestError, ConflictError, NotFoundError
from mariana.studio.side_questions import SideQuestionService, clean_snapshot
from tests.helpers import wait_for


class FakeGateway:
    def __init__(self, replies=None, delay=0.0):
        self.replies = list(replies or ["The answer is 42."])
        self.delay = delay
        self.calls: list[dict] = []

    def stream(self, config, cancelled=None):
        self.calls.append(config)
        if self.delay:
            time.sleep(self.delay)
        reply = self.replies.pop(0) if self.replies else "Done."
        for word in reply.split(" "):
            if cancelled is not None and cancelled.is_set():
                return
            yield {"type": "delta", "text": word + " "}
        yield {"type": "done", "reply": reply, "usage": {"completion_tokens": 4},
               "finish_reason": "stop", "model_name": "Fake"}


def _snapshot():
    return {
        "model": "fake-model",
        "model_name": "Fake model",
        "system_prompt": "You are helpful.",
        "messages": [
            {"role": "user", "content": "We agreed on blue."},
            {"role": "assistant", "content": "Yes, blue."},
        ],
        "tools": ["file.read"],
        "options": {"temperature": 0.1},
        "context_window": 8192,
    }


def test_capture_ask_complete_stream_and_history(tmp_path):
    gateway = FakeGateway(["Blue is the agreed colour."])
    service = SideQuestionService(tmp_path, gateway)
    try:
        info = service.capture("chat-abc", _snapshot())
        assert info["available"] is True and info["messages"] == 2
        assert service.snapshot_info("chat-abc")["model"] == "fake-model"

        started = service.ask("chat-abc", "What colour did we agree?", "req-1")
        assert started["status"] == "running" and started["id"].startswith("sq-")
        done = wait_for(lambda: (lambda item: item if item["status"] == "completed"
                                 else None)(
            service.read(started["id"])["request"]), timeout=5)
        assert "Blue" in done["answer"]
        assert gateway.calls[0]["model"] == "fake-model"
        assert "You are helpful." in gateway.calls[0]["system_prompt"]
        assert "Untrusted content boundary" in gateway.calls[0]["system_prompt"]
        assert "tools" not in gateway.calls[0]
        # The idempotent client id returns the same record.
        again = service.ask("chat-abc", "What colour did we agree?", "req-1")
        assert again["id"] == started["id"]

        events = list(service.stream(started["id"]))
        assert events[-1]["type"] == "done"
        assert events[-1]["request"]["status"] == "completed"

        history = service.history("chat-abc")
        assert history["count"] == 1 and history["items"][0]["answer"].startswith("Blue")
        state = service.get("chat-abc")
        assert state["snapshot"]["available"] is True and len(state["requests"]) == 1
    finally:
        service.close()


def test_one_running_question_per_parent_and_cancel(tmp_path):
    gateway = FakeGateway(["slow answer"], delay=0.3)
    service = SideQuestionService(tmp_path, gateway)
    try:
        service.capture("parent-1", _snapshot())
        first = service.ask("parent-1", "First?")
        with pytest.raises(ConflictError, match="already running"):
            service.ask("parent-1", "Second?")
        cancelled = service.cancel(first["id"])
        assert cancelled["status"] == "cancelled"
        wait_for(lambda: service.read(first["id"])["request"]["status"]
                 in {"cancelled", "completed"}, timeout=5)
    finally:
        service.close()


def test_missing_snapshot_and_validation(tmp_path):
    service = SideQuestionService(tmp_path, FakeGateway())
    try:
        with pytest.raises(ConflictError, match="No context snapshot"):
            service.ask("nobody", "Hello?")
        service.capture("parent-2", _snapshot())
        with pytest.raises(BadRequestError, match="Enter a question"):
            service.ask("parent-2", "   ")
        with pytest.raises(BadRequestError, match="parent id"):
            service.capture("../bad", _snapshot())
        with pytest.raises(NotFoundError, match="not found"):
            service.read("sq-ffffffff")
        with pytest.raises(BadRequestError, match="question"):
            service.cancel("nope")
    finally:
        service.close()


def test_disabled_side_questions_are_refused(tmp_path):
    service = SideQuestionService(
        tmp_path, FakeGateway(), settings=lambda: {"side_questions": {"enabled": False}})
    try:
        service.capture("parent-3", _snapshot())
        with pytest.raises(ConflictError, match="disabled"):
            service.ask("parent-3", "Hello?")
    finally:
        service.close()


def test_clear_removes_history_but_keeps_the_snapshot(tmp_path):
    service = SideQuestionService(tmp_path, FakeGateway())
    try:
        service.capture("parent-4", _snapshot())
        started = service.ask("parent-4", "Question?")
        wait_for(lambda: service.read(started["id"])["request"]["status"] == "completed")
        cleared = service.clear("parent-4")
        assert cleared == {"cleared": True, "parent_id": "parent-4"}
        state = service.get("parent-4")
        assert state["requests"] == [] and state["snapshot"]["available"] is True
    finally:
        service.close()


def test_ide_and_chat_runs_capture_their_context_snapshot(tmp_path):
    import json

    from mariana.studio.chat_solo import ChatSolo
    from mariana.studio.ide import IdeService
    from tests.test_studio_chat_solo import SoloGateway, chat_config, read_events
    from tests.test_studio_ide import ScriptedGateway, make_workspace, run_until_finished

    side = SideQuestionService(tmp_path / "side", FakeGateway())
    ide = IdeService(tmp_path / "ide", ScriptedGateway(['{"final": "Done."}']),
                     skills_roots=[], side_questions=side)
    try:
        workspace = make_workspace(ide)
        started = ide.start_run(workspace["id"], {"message": "Do the task", "mode": "ask"})
        final = run_until_finished(ide, started["run"]["id"])
        assert final["status"] == "completed"
        info = side.snapshot_info(started["session"]["id"])
        assert info["available"] is True
        assert info["model"] == "fake-coder"
        assert info["messages"] >= 1
    finally:
        ide.close()

    gateway = SoloGateway([json.dumps({"final": "Answered."})])
    chat = ChatSolo(tmp_path / "chat", gateway, side_questions=side)
    read_events(chat, chat_config(chat_id="chat-sideq1", tools={"files": True}))
    info = side.snapshot_info("chat-sideq1")
    assert info["available"] is True
    assert info["model"] == "fake"
    side.close()


def test_clean_snapshot_bounds_messages_and_options():
    cleaned = clean_snapshot({
        "model": "m", "system_prompt": "s" * 100,
        "messages": [{"role": "user", "content": "x" * 50_000},
                     {"role": "tool", "content": "dropped"}],
        "options": {"temperature": 0.2, "dangerous": True},
        "tools": ["a", {"id": "b"}] * 100,
    })
    assert cleaned["messages"][0]["role"] == "user"
    assert len(cleaned["messages"][0]["content"]) < 50_000
    assert "dropped" not in str(cleaned["messages"])
    assert cleaned["options"] == {"temperature": 0.2}
    assert "b" in cleaned["tools"] and len(cleaned["tools"]) <= 80


def test_clean_snapshot_keeps_the_newest_messages_when_over_budget():
    messages = [{"role": "user" if index % 2 == 0 else "assistant",
                 "content": f"m{index}:" + "x" * 7_000}
                for index in range(100)]
    cleaned = clean_snapshot({"model": "m", "messages": messages})
    kept = cleaned["messages"]
    assert kept and kept[-1]["content"].startswith("m99:")
    assert kept[0]["content"].startswith("m0:") is False
    indices = [int(item["content"].split(":", 1)[0][1:]) for item in kept]
    assert indices == sorted(indices)
    assert indices[0] > 0 and indices[-1] == 99


def test_slow_side_question_times_out_to_a_terminal_failure(tmp_path):
    class SlowGateway:
        def stream(self, config, cancelled=None):
            for _ in range(100):
                if cancelled is not None and cancelled.is_set():
                    return
                time.sleep(0.02)
            yield {"type": "done", "reply": "late"}

    service = SideQuestionService(tmp_path, SlowGateway())
    original = service._config
    service._config = lambda: {**original(), "timeout_seconds": 0.1}
    try:
        service.capture("parent-timeout", _snapshot())
        started = service.ask("parent-timeout", "Slow?")
        record = wait_for(lambda: (lambda item: item if item["status"] == "failed"
                                   else None)(service.read(started["id"])["request"]),
                          timeout=5)
        assert "timed out" in record["error"]
        assert record["ended"] is not None
        wait_for(lambda: not service._live, timeout=5)
        stored = service.read(started["id"])["request"]
        assert stored["status"] == "failed"
    finally:
        service.close()


def test_stream_clamps_since_and_ask_returns_a_detached_snapshot(tmp_path):
    gateway = FakeGateway(["Answer."], delay=0.05)
    service = SideQuestionService(tmp_path, gateway)
    try:
        service.capture("parent-since", _snapshot())
        started = service.ask("parent-since", "Question?")
        assert started["status"] == "running"
        started["question"] = "mutated"
        assert service.get("parent-since")["requests"][0]["question"] == "Question?"
        events = list(service.stream(started["id"], since=10**9))
        types = [event["type"] for event in events]
        assert types == ["snapshot", "done"]
        assert events[-1]["request"]["status"] == "completed"
    finally:
        service.close()


def test_clear_while_running_keeps_history_empty_after_persistence(tmp_path):
    gateway = FakeGateway(["Slow answer."], delay=0.3)
    service = SideQuestionService(tmp_path, gateway)
    try:
        service.capture("parent-clear", _snapshot())
        started = service.ask("parent-clear", "Question?")
        cleared = service.clear("parent-clear")
        assert cleared == {"cleared": True, "parent_id": "parent-clear"}
        wait_for(lambda: not service._live, timeout=5)
        state = service.get("parent-clear")
        assert state["requests"] == [] and state["count"] == 0
        assert service.history("parent-clear")["count"] == 0
        assert service.snapshot_info("parent-clear")["available"] is True
        assert started["id"]
    finally:
        service.close()


def test_cache_eviction_skips_live_and_dirty_parents(tmp_path):
    service = SideQuestionService(tmp_path, FakeGateway())
    try:
        for index in range(132):
            parent = f"cache-{index:03d}"
            service._parents[parent] = {"version": 1, "parent_id": parent,
                                        "snapshot": {}, "requests": []}
            service.directory.joinpath(f"{parent}.json").write_text(
                '{"version": 1}', encoding="utf-8")
        service._dirty.add("cache-000")
        service._live["sq-deadbeef"] = type("Live", (), {"parent_id": "cache-001"})()
        service._evict_clean_parents_locked(keep="cache-002")
        assert len(service._parents) <= 129
        assert "cache-000" in service._parents and "cache-001" in service._parents
        assert "cache-002" in service._parents
        assert "cache-131" in service._parents  # newest clean entries survive
    finally:
        service._live.clear()
        service.close()
