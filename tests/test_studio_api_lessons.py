"""HTTP routes for lessons and custom tools."""

from __future__ import annotations

from tests.helpers import request, request_error, studio


def test_lessons_routes(tmp_path):
    with studio(tmp_path) as (server, base):
        created = request(base + "/api/lessons", {
            "text": "Use tmp_path in every test.", "workspace_id": "demo",
            "tags": ["testing"]})
        lesson_id = created["lesson"]["id"]
        listed = request(base + "/api/lessons?workspace_id=demo")
        assert listed["count"] == 1 and listed["lessons"][0]["id"] == lesson_id

        updated = request(base + f"/api/lessons/{lesson_id}", {
            "text": "Always use tmp_path in tests."}, method="PUT")
        assert updated["lesson"]["text"].startswith("Always use")

        request(base + "/api/settings", {"lessons": {"mode": "shadow"}}, method="PUT")
        extracted = request(base + "/api/lessons/extract", {
            "workspace_id": "demo",
            "summary": "Lesson: Check the mapped test before the full suite."})
        assert len(extracted["added"]) == 1

        assert request(base + f"/api/lessons/{lesson_id}", method="DELETE") == {
            "deleted": True, "id": lesson_id}
        status, error = request_error(
            base + f"/api/lessons/{lesson_id}", method="DELETE")
        assert status == 404
        cleared = request(base + "/api/lessons?workspace_id=demo", method="DELETE")
        assert cleared["deleted"] == 1
