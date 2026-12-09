"""Agent and run metadata caching: unchanged files are parsed once."""

from __future__ import annotations

import json
from unittest.mock import patch

from mariana.agents.store import AgentStore


def test_unchanged_agents_and_runs_are_parsed_once(tmp_path):
    store = AgentStore(tmp_path)
    store.save_agent({"id": "planner", "name": "Planner", "updated": "2026-01-01"})
    store.save_run({"id": "run-1", "agent_id": "planner", "status": "completed",
                    "created": 1})

    with patch("mariana.agents.store.json.loads", wraps=json.loads) as loads:
        first_agents = store.list_agents()
        second_agents = store.list_agents()
        first_runs = store.list_runs()
        second_runs = store.list_runs()
    assert first_agents == second_agents and first_agents[0]["id"] == "planner"
    assert first_runs == second_runs and first_runs[0]["id"] == "run-1"
    assert loads.call_count == 2  # one agent file, one run file

    first_agents[0]["name"] = "mutated by a caller"
    assert store.list_agents()[0]["name"] == "Planner"

    store.save_agent({"id": "planner", "name": "Renamed", "updated": "2026-01-02"})
    store.save_run({"id": "run-1", "agent_id": "planner", "status": "failed",
                    "created": 2})
    with patch("mariana.agents.store.json.loads", wraps=json.loads) as loads:
        assert store.list_agents()[0]["name"] == "Renamed"
        assert store.list_runs()[0]["status"] == "failed"
        assert loads.call_count == 2


def test_corrupt_entries_are_skipped_and_repaired_files_are_seen(tmp_path):
    store = AgentStore(tmp_path)
    broken = store.agents_dir / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert store.list_agents() == []
    broken.write_text(json.dumps({"id": "broken", "name": "Fixed"}), encoding="utf-8")
    assert [agent["id"] for agent in store.list_agents()] == ["broken"]

    run = store.runs_dir / "run-broken.json"
    run.write_text("[]", encoding="utf-8")
    assert store.list_runs() == []
    run.write_text(json.dumps({"id": "run-broken", "created": 4}), encoding="utf-8")
    assert [item["id"] for item in store.list_runs()] == ["run-broken"]
