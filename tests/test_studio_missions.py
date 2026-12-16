"""Durable mission archives: save, list, search, expand cold nodes and restore."""

from __future__ import annotations

import pytest

from mariana.agents.mission import SwarmGraph, SwarmTimeline, SwarmTodos
from mariana.studio.errors import BadRequestError, NotFoundError
from mariana.studio.missions import MissionStore
from tests.helpers import request, request_error, studio


def _mission_state():
    graph = SwarmGraph(max_nodes=4, max_edges=8)
    for index in range(8):
        graph.add_node("finding", f"Finding {index}", f"detail about topic {index}",
                       author="leader")
    todos = SwarmTodos(limit=8)
    todos.add([{"text": "Check tests", "owner": "leader"}])
    timeline = SwarmTimeline(limit=8)
    timeline.record("plan", "Mission planned", actor="leader")
    return {
        "version": 1, "goal": "Audit the API",
        "graph": graph.export_state(), "todos": todos.export_state(),
        "timeline": timeline.export_state(),
    }


def test_save_list_load_search_expand_restore_and_remove(tmp_path):
    store = MissionStore(tmp_path)
    state = _mission_state()
    assert state["graph"]["cold"], "fixture should have archived cold nodes"
    saved = store.save("chat-swarm-abc", state, meta={"chat_id": "chat-abc"})
    assert saved["id"] == "chat-swarm-abc" and saved["nodes"] > 0
    assert saved["cold"] == len(state["graph"]["cold"])

    listed = store.list()
    assert listed["count"] == 1 and listed["missions"][0]["goal"] == "Audit the API"
    loaded = store.load("chat-swarm-abc")
    assert loaded["state"]["graph"]["nodes"]
    assert store.latest()["id"] == "chat-swarm-abc"

    found = store.search("chat-swarm-abc", "topic 1", limit=5)
    assert found["count"] >= 1
    assert any(item.get("cold") for item in found["results"]) or found["results"]

    expanded = store.expand("cold-1", mission_id="chat-swarm-abc")
    assert expanded["mission_id"] == "chat-swarm-abc"
    assert expanded["expansion"]["id"] == "cold-1"
    assert expanded["expansion"]["nodes"]

    cold_node = state["graph"]["cold"][0]["node"]["id"]
    restored = store.restore(cold_node, mission_id="chat-swarm-abc")
    assert restored["restored"]["id"] == cold_node
    assert not restored["restored"].get("cold")
    after = store.load("chat-swarm-abc")
    assert cold_node in [node["id"] for node in after["state"]["graph"]["nodes"]]

    with pytest.raises(NotFoundError, match="not in the archive"):
        store.expand("cold-999", mission_id="chat-swarm-abc")
    with pytest.raises(NotFoundError, match="not found"):
        store.load("missing")
    with pytest.raises(BadRequestError, match="mission id"):
        store.save("../escape", state)
    assert store.remove("chat-swarm-abc")["deleted"] is True
    assert store.list()["count"] == 0


def test_ide_mission_tools_read_and_expand_archives(tmp_path):
    from mariana.studio.ide import IdeService
    from tests.test_studio_ide import ScriptedGateway, make_workspace, run_until_finished

    store = MissionStore(tmp_path)
    store.save("mission-1", _mission_state())
    gateway = ScriptedGateway([
        '{"tool": "mission.list", "input": {}}',
        '{"tool": "mission.expand", "input": {"target": "cold-1", "mission_id": "mission-1"}}',
        '{"final": "Read the archive."}',
    ])
    service = IdeService(tmp_path, gateway, skills_roots=[], missions=store)
    try:
        workspace = make_workspace(service)
        started = service.start_run(workspace["id"], {
            "message": "Inspect the archived mission", "mode": "edit"})
        final = run_until_finished(service, started["run"]["id"])
        assert final["status"] == "completed", final.get("error")
        results = [event for event in final["events"] if event["type"] == "tool_result"]
        assert [event["tool"] for event in results] == ["mission.list", "mission.expand"]
        assert all(event["ok"] for event in results)
        assert results[1]["output"]["expansion"]["id"] == "cold-1"
    finally:
        service.close()


def test_mission_api_routes(tmp_path):
    with studio(tmp_path) as (server, base):
        server.app.missions.save("api-mission", _mission_state())
        listed = request(base + "/api/missions")
        assert listed["count"] == 1
        loaded = request(base + "/api/missions/api-mission")
        assert loaded["mission"]["state"]["goal"] == "Audit the API"
        found = request(base + "/api/missions/api-mission/search?q=topic")
        assert found["count"] >= 1
        expanded = request(base + "/api/missions/api-mission/expand?target=cold-1")
        assert expanded["expansion"]["id"] == "cold-1"
        restored = request(base + "/api/missions/api-mission/restore", {
            "node_id": expanded["expansion"]["nodes"][0]["id"]})
        assert restored["restored"]["id"]
        assert request(base + "/api/missions/api-mission", method="DELETE") == {
            "deleted": True, "id": "api-mission"}
        status, error = request_error(base + "/api/missions/api-mission")
        assert status == 404
