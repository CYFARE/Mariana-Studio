"""Skill marketplace routes: list, review, load, evaluate, improve and merge."""

from __future__ import annotations

from ..errors import BadRequestError
from ..http import HARD_BODY_LIMIT, Router, created

router = Router()


@router.get("/api/skills")
def list_skills(app, request):
    """Installed skills, the marketplace catalog and discovered system skills."""
    return app.skills.list()


@router.post("/api/skills/{id}/review")
def review_skill(app, request):
    """Ask the model for a security review of this skill's exact text."""
    body = request.large_json(HARD_BODY_LIMIT)
    content = body.get("content")
    return {"review": app.skills.review(
        request.params["id"], content if isinstance(content, str) else None)}


@router.post("/api/skills/{id}/install")
def install_skill(app, request):
    """Load a skill after a matching review has approved its text."""
    body = request.large_json(HARD_BODY_LIMIT)
    content = body.get("content")
    return created({"skill": app.skills.install(
        request.params["id"], content if isinstance(content, str) else None,
        name=str(body.get("name") or "") or None,
        description=str(body.get("description") or "") or None,
    )})


@router.delete("/api/skills/{id}")
def uninstall_skill(app, request):
    """Remove a managed skill from the user's skills folder."""
    return app.skills.uninstall(request.params["id"])


@router.post("/api/skills/{id}/enabled")
def enable_skill(app, request):
    """Load or unload an installed skill for Chat and the coding agent."""
    enabled = request.json.get("enabled")
    if not isinstance(enabled, bool):
        raise BadRequestError("enabled must be true or false")
    return {"skill": app.skills.set_enabled(request.params["id"], enabled)}


@router.post("/api/skills/{id}/evaluate")
def evaluate_skill(app, request):
    """Score a skill for clarity, safety and usefulness."""
    return {"evaluation": app.skills.evaluate(request.params["id"])}


@router.post("/api/skills/{id}/improve")
def improve_skill(app, request):
    """Return a model-written improvement, optionally guided by instructions."""
    body = request.json
    instructions = body.get("instructions", "")
    if instructions is None:
        instructions = ""
    if not isinstance(instructions, str):
        raise BadRequestError("instructions must be text")
    return {"proposal": app.skills.improve(request.params["id"], instructions)}


@router.post("/api/skills/draft")
def draft_skill(app, request):
    """Draft a new skill from a browser page or prompt text, for review before install."""
    body = request.large_json(HARD_BODY_LIMIT)
    instructions = body.get("instructions", "")
    if instructions is None:
        instructions = ""
    if not isinstance(instructions, str):
        raise BadRequestError("instructions must be text")
    page_fields = any(body.get(key) for key in ("title", "url", "text"))
    if body.get("capture") or page_fields:
        if body.get("capture"):
            page = app.workbench.capture()
            title, url, content = page["title"], page["url"], page["text"]
        else:
            title = str(body.get("title") or "")
            url = str(body.get("url") or "")
            content = str(body.get("text") or "")
        return {"proposal": app.skills.draft_from_page(title, url, content, instructions)}
    return {"proposal": app.skills.draft_from_prompt(
        instructions,
        str(body.get("name") or ""),
        str(body.get("description") or ""),
    )}


@router.post("/api/skills/merge")
def merge_skills(app, request):
    """Return one merged skill proposal from two or more skills."""
    ids = request.json.get("ids")
    if not isinstance(ids, list):
        raise BadRequestError("ids must be a list of skill ids")
    return {"proposal": app.skills.merge(ids)}
