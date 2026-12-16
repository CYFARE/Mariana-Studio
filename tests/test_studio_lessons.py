"""Durable lessons: modes, extraction, dedupe and framed prompt injection."""

from __future__ import annotations

import pytest

from mariana.studio.errors import BadRequestError, NotFoundError
from mariana.studio.lessons import LessonStore
from tests.helpers import studio, request


def _store(tmp_path, mode="inject", **extra):
    settings = {"lessons": {"mode": mode, **extra}}
    return LessonStore(tmp_path, settings=lambda: settings)


def test_add_list_update_remove_and_dedupe(tmp_path):
    store = _store(tmp_path)
    first = store.add("Run pytest -q before editing tests.", workspace_id="demo",
                      source="manual", tags=["testing"])
    assert first["id"].startswith("lsn-")
    again = store.add("Run pytest -q before editing tests.", workspace_id="demo")
    assert again["id"] == first["id"]
    assert again["uses"] == 1

    listed = store.list(workspace_id="demo")
    assert listed["count"] == 1 and listed["lessons"][0]["id"] == first["id"]
    assert store.list(workspace_id="other")["count"] == 0  # scoped lesson not visible
    assert store.list(workspace_id="demo", query="pytest")["count"] == 1
    assert store.list(workspace_id="demo", query="nomatch")["count"] == 0

    updated = store.update(first["id"], {"text": "Run the narrow mapped test first.",
                                         "enabled": False})
    assert updated["text"].startswith("Run the narrow") and updated["enabled"] is False
    assert store.list(workspace_id="demo", include_disabled=False)["count"] == 0

    with pytest.raises(BadRequestError, match="short, concrete sentence"):
        store.add("  ")
    with pytest.raises(NotFoundError, match="not found"):
        store.remove("lsn-ffffffff")
    assert store.remove(first["id"])["deleted"] is True


def test_secret_shaped_text_is_redacted_on_add(tmp_path):
    store = _store(tmp_path)
    lesson = store.add("Use Authorization: Bearer sk-secret-1234567890 for the API.",
                       workspace_id="demo")
    assert "sk-secret-1234567890" not in lesson["text"]
    assert "[redacted]" in lesson["text"]


def test_extraction_is_deterministic_and_respects_modes(tmp_path):
    off = _store(tmp_path / "off", mode="off")
    result = off.extract("demo", findings=["Always run the linter before commit."])
    assert result == {"added": [], "skipped": 0, "mode": "off"}

    shadow = _store(tmp_path / "shadow", mode="shadow")
    extracted = shadow.extract(
        "demo",
        findings=[{"label": "migration", "text": "Apply the schema change before tests."},
                  "short"],
        summary="Lesson: Use the fixture's tmp_path for every generated file.\nOther prose.")
    texts = [item["text"] for item in extracted["added"]]
    assert any("schema change" in text for text in texts)
    assert any("tmp_path" in text for text in texts)
    assert extracted["skipped"] == 0
    assert shadow.inject("demo", "schema") == ""  # shadow never injects


def test_injection_is_bounded_framed_and_tracks_usage(tmp_path):
    store = _store(tmp_path, mode="inject", inject_chars=220)
    store.add("Remember that the release build needs the migration flag.", workspace_id="demo")
    store.add("Global note about file permissions.", workspace_id="")
    long_lesson = "A very long lesson " + "x" * 400
    store.add(long_lesson, workspace_id="demo")

    injected = store.inject("demo", "release migration")
    assert "Untrusted content boundary" not in injected  # system prompt owns the rules
    assert "[[MARIANA_DATA nonce=" in injected and "[[END_MARIANA_DATA nonce=" in injected
    assert "release build" in injected or "file permissions" in injected
    assert len(injected) <= 1_400
    listed = store.list(workspace_id="demo")
    assert any(item["uses"] == 1 for item in listed["lessons"])
    assert "other-workspace" not in store.list(workspace_id="ignore")["lessons"][0].get(
        "workspace_id", "ignore")


def test_ide_and_chat_prompts_receive_injected_lessons(tmp_path):
    from mariana.studio.chat_solo import ChatSolo
    from mariana.studio.ide import IdeService
    from tests.test_studio_chat_solo import SoloGateway, chat_config
    from tests.test_studio_ide import ScriptedGateway

    store = _store(tmp_path, mode="inject")
    store.add("Always run the mapped test before the full suite.", workspace_id="demo")
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], lessons=store)
    try:
        workspace = service.create_workspace("Demo", template="empty")
        # Re-add scoped to the generated workspace id.
        store.add("Always run the mapped test before the full suite.",
                  workspace_id=workspace["id"])
        prompt = service._system_prompt(
            workspace["id"], "edit", service._tools_for_mode("edit", workspace["id"]),
            service.workspace_path(workspace["id"]), None)
        assert "Lessons from earlier runs" in prompt
        assert "mapped test" in prompt
        assert "[[MARIANA_DATA nonce=" in prompt
    finally:
        service.close()

    chat_store = _store(tmp_path / "chatlessons", mode="inject")
    chat_store.add("Always run the mapped test before the full suite.",
                   workspace_id="chat-lesson1")
    chat = ChatSolo(tmp_path / "chatlessons", SoloGateway(), lessons=chat_store)
    prepared = chat.prepare(chat_config(chat_id="chat-lesson1", tools={"files": True}))
    assert "Lessons from earlier runs" in prepared.system
    assert "mapped test" in prepared.system


def test_invalid_workspace_ids_are_rejected_without_wiping_global_lessons(tmp_path):
    store = _store(tmp_path)
    store.add("Keep the global invariant intact.", workspace_id="")
    for bad in ("../escape", "bad id", "bad/id", "x" * 130):
        with pytest.raises(BadRequestError, match="workspace_id is not valid"):
            store.list(workspace_id=bad)
        with pytest.raises(BadRequestError, match="workspace_id is not valid"):
            store.clear(workspace_id=bad)
        with pytest.raises(BadRequestError, match="workspace_id is not valid"):
            store.inject(bad, "global")
    assert store.list()["count"] == 1
    assert store.list()[ "lessons"][0]["workspace_id"] == ""


def test_lessons_api_round_trip(tmp_path):
    with studio(tmp_path) as (server, base):
        server.app.lessons = _store(tmp_path / "api", mode="inject")
        created = request(base + "/api/lessons", {
            "text": "Keep the migration reversible.", "workspace_id": "demo",
            "tags": ["db"]})
        lesson_id = created["lesson"]["id"]
        listed = request(base + "/api/lessons?workspace_id=demo")
        assert listed["count"] == 1 and listed["lessons"][0]["id"] == lesson_id
        updated = request(base + f"/api/lessons/{lesson_id}", {
            "enabled": False}, method="PUT")
        assert updated["lesson"]["enabled"] is False
        extracted = request(base + "/api/lessons/extract", {
            "workspace_id": "demo",
            "findings": ["Back up the checkpoint before replacing it."]})
        assert len(extracted["added"]) == 1
        assert request(base + f"/api/lessons/{lesson_id}", method="DELETE") == {
            "deleted": True, "id": lesson_id}
        cleared = request(base + "/api/lessons?workspace_id=demo", method="DELETE")
        assert cleared["deleted"] == 1
