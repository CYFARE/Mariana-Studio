"""Lesson routes: list, add, update, extract, clear and delete durable lessons."""

from __future__ import annotations

from ..http import Router, created
from ..validation import number, text

router = Router()


@router.get("/api/lessons")
def list_lessons(app, request):
    """Lessons for one workspace (plus global ones), optionally filtered by text."""
    return app.lessons.list(
        workspace_id=request.arg("workspace_id"),
        query=request.arg("q") or request.arg("query"),
        limit=request.int_arg("limit", 100, 1, 500),
    )


@router.post("/api/lessons")
def add_lesson(app, request):
    """Store one explicit lesson."""
    body = request.json
    lesson = app.lessons.add(
        body.get("text") or "",
        workspace_id=text(body, "workspace_id", "", 120),
        source=text(body, "source", "manual", 80) or "manual",
        tags=body.get("tags") if isinstance(body.get("tags"), list) else None,
        score=number(body, "score", 0.0, -100.0, 100.0, float)
        if "score" in body else None,
    )
    return created({"lesson": lesson})


@router.put("/api/lessons/{id}")
def update_lesson(app, request):
    """Edit a lesson's text, tags or enabled state."""
    body = request.json
    allowed = {key: body[key] for key in ("text", "enabled", "tags") if key in body}
    return {"lesson": app.lessons.update(request.params["id"], allowed)}


@router.delete("/api/lessons/{id}")
def delete_lesson(app, request):
    """Delete one lesson."""
    return app.lessons.remove(request.params["id"])


@router.delete("/api/lessons")
def clear_lessons(app, request):
    """Delete every lesson, or those scoped to one workspace."""
    return app.lessons.clear(workspace_id=request.arg("workspace_id"))


@router.post("/api/lessons/extract")
def extract_lessons(app, request):
    """Deterministically extract lessons from supplied findings or summary text."""
    body = request.json
    return app.lessons.extract(
        text(body, "workspace_id", "", 120),
        findings=body.get("findings") if isinstance(body.get("findings"), list) else None,
        summary=str(body.get("summary") or ""),
        source=text(body, "source", "manual", 40) or "manual",
        session_id=text(body, "session_id", "", 60),
    )
