"""Tests for the bounded hierarchical agent memory."""

from __future__ import annotations

import time

from mariana.agents.memory import AgentMemory, terms


def test_relevant_anchored_items_win_recall():
    memory = AgentMemory()
    memory.remember(
        "The retry timeout happens inside backoff and the task is cancelled.",
        layer="episodic", key="finding.timeout", importance=0.6,
        anchors=["src/backoff.py:42"], source="agent-a",
    )
    memory.remember(
        "The README uses British spelling in its examples.",
        layer="semantic", key="finding.docs", importance=0.9, source="agent-b",
    )
    rows = memory.recall("why does the retry timeout in backoff happen?", limit=2)
    assert rows[0]["key"] == "finding.timeout"
    assert rows[0]["score"] > rows[1]["score"]
    assert "src/backoff.py:42" in rows[0]["anchors"]


def test_a_repeated_key_updates_instead_of_duplicating():
    memory = AgentMemory()
    memory.remember("auth uses bearer tokens", key="auth", layer="episodic",
                    importance=0.4, source="one")
    memory.remember("auth uses bearer tokens and a refresh window", key="auth",
                    layer="episodic", importance=0.9, source="two")
    assert len(memory) == 1
    item = memory.snapshot()[0]
    assert item["importance"] == 0.9
    assert item["accesses"] == 1
    assert "refresh window" in item["text"]


def test_consolidation_merges_loaded_episodes_into_semantic_memory():
    memory = AgentMemory()
    memory.load([
        {"id": "mem-a", "text": "auth uses bearer tokens",
         "key": "auth", "layer": "episodic", "importance": 0.7,
         "created": time.time() - 100, "source": "agent-a",
         "anchors": ["src/auth.py"]},
        {"id": "mem-b", "text": "auth uses bearer tokens and refresh",
         "key": "auth", "layer": "episodic", "importance": 0.8,
         "created": time.time() - 50, "source": "agent-b",
         "anchors": ["src/session.py"]},
    ])
    result = memory.consolidate()
    assert result["groups"] == 1
    items = memory.snapshot()
    assert len(items) == 1
    item = items[0]
    assert item["layer"] == "semantic"
    assert "src/auth.py" in item["anchors"] and "src/session.py" in item["anchors"]
    assert item["importance"] >= 0.8
    assert item["sources"] == ["agent-a", "agent-b"]


def test_important_items_are_promoted_to_semantic_memory():
    memory = AgentMemory()
    memory.remember("Never run destructive shell commands without approval.",
                    layer="episodic", importance=0.95)
    result = memory.consolidate()
    assert result["created"] >= 1
    assert memory.snapshot()[0]["layer"] == "semantic"


def test_memory_is_bounded_and_keeps_semantic_items_first():
    memory = AgentMemory(max_items=3)
    memory.remember("durable workspace rule", layer="semantic", importance=0.9)
    for index in range(8):
        memory.remember(f"temporary observation number {index}", layer="working",
                        importance=0.1 + index / 100)
    assert len(memory) == 3
    assert any(item["layer"] == "semantic" for item in memory.snapshot())


def test_snapshot_round_trips_through_load():
    memory = AgentMemory()
    memory.remember("The build uses the repository virtualenv.",
                    layer="semantic", key="workspace.build", importance=0.8,
                    anchors=["pyproject.toml"], source="session-1")
    snapshot = memory.snapshot()
    restored = AgentMemory()
    restored.load(snapshot)
    assert restored.snapshot() == snapshot
    rows = restored.recall("which virtualenv does the build use?", limit=1)
    assert rows and rows[0]["key"] == "workspace.build"


def test_terms_are_normalised_and_bounded():
    values = terms("The src/backoff.py file, the FILE and retry_timeout!")
    assert "src/backoff.py" in values
    assert "retry_timeout" in values
    assert values.count("file") <= 1
    assert len(values) <= 96


def test_key_and_text_indexes_recover_after_forget_and_consolidation():
    memory = AgentMemory()
    first = memory.remember("auth uses bearer tokens", key="auth", layer="episodic")
    assert memory.remember("  AUTH   uses bearer tokens ", layer="working")["id"] == first["id"]
    assert memory.forget(first["id"])
    again = memory.remember("auth uses bearer tokens", key="auth", layer="episodic")
    assert again["id"] != first["id"]
    assert memory.remember("auth uses bearer tokens", key="auth")["id"] == again["id"]
    assert len(memory) == 1

    memory.load([
        {"id": "mem-a", "text": "retry bound is five", "key": "bound",
         "layer": "episodic", "importance": 0.7, "source": "a"},
        {"id": "mem-b", "text": "retry bound is five and tested", "key": "bound",
         "layer": "episodic", "importance": 0.8, "source": "b"},
    ])
    assert memory.consolidate()["groups"] == 1
    merged = memory.snapshot()[0]
    updated = memory.remember("a newer retry note", key="bound")
    assert updated["id"] == merged["id"]
    assert len(memory) == 1


def test_load_skips_malformed_entries_and_coerces_bad_fields():
    memory = AgentMemory()
    memory.load([
        {"id": "mem-ok", "text": "keep this", "layer": "episodic",
         "created": "not-a-number", "accessed": None, "accesses": "many",
         "anchors": "not-a-list"},
        {"id": "mem-ok2", "text": "also keep", "layer": "semantic",
         "created": 1234.0, "accesses": 2, "anchors": ["src/a.py"]},
        "junk",
        7,
    ])
    rows = {item["id"]: item for item in memory.snapshot()}
    assert set(rows) == {"mem-ok", "mem-ok2"}
    assert rows["mem-ok"]["accesses"] == 0 and rows["mem-ok"]["anchors"] == []
    assert isinstance(rows["mem-ok"]["created"], float)
    assert rows["mem-ok2"]["created"] == 1234.0
    # A non-list container must not crash with a slice TypeError.
    memory.load({"text": "not a list"})
    assert memory.snapshot() == []
