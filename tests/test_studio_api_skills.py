"""HTTP routes for the skills marketplace."""

from __future__ import annotations

import json
from pathlib import Path

from mariana.studio.skills import SkillStore
from tests.helpers import request, request_error, studio


class FakeGateway:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, config):
        self.calls.append(config)
        return {"reply": self.replies.pop(0), "name": "Review model"}

    def catalog(self, force=False):
        return [{"id": "review-model", "name": "Review model", "available": True,
                 "capabilities": {"chat": True}}]


REVIEW = json.dumps({
    "verdict": "caution",
    "summary": "Usable instructions; one command should be reviewed by the user.",
    "flags": [{"kind": "destructive", "value": "git reset --hard", "why": "Discards work"}],
    "recommendation": "Load only if you understand the reset.",
})


def test_skills_review_install_enable_evaluate_improve_merge_and_delete(tmp_path):
    with studio(tmp_path) as (server, base):
        server.app.skills.gateway = FakeGateway([
            REVIEW,
            json.dumps({"score": 3, "summary": "Okay.", "strengths": ["Short"],
                        "gaps": ["Risky command"], "suggestions": ["Remove it"]}),
            "---\nname: code-review\ndescription: Better review\n---\n\n1. Read.\n",
            json.dumps({"name": "Merged", "description": "Two skills",
                        "content": "---\nname: merged\n---\n\n1. Review.\n2. Test.\n"}),
        ])
        listing = request(base + "/api/skills")
        assert any(item["id"] == "code-review" for item in listing["marketplace"])

        status, error = request_error(base + "/api/skills/code-review/install", {})
        assert status == 400 and "Review this skill" in error["error"]

        review = request(base + "/api/skills/code-review/review", {})["review"]
        assert review["verdict"] == "caution"
        assert review["flags"][0]["kind"] == "destructive"

        installed = request(base + "/api/skills/code-review/install", {
            "content": review["content"]})["skill"]
        assert installed["enabled"] is True
        assert request(base + "/api/skills")["installed"][0]["id"] == "code-review"

        unloaded = request(base + "/api/skills/code-review/enabled", {"enabled": False})["skill"]
        assert unloaded["enabled"] is False

        evaluation = request(base + "/api/skills/code-review/evaluate", {})["evaluation"]
        assert evaluation["score"] == 3 and evaluation["gaps"] == ["Risky command"]

        proposal = request(base + "/api/skills/code-review/improve", {})["proposal"]
        assert proposal["content"].startswith("---\nname: code-review")

        merged = request(base + "/api/skills/merge", {
            "ids": ["code-review", "test-writer"]})["proposal"]
        assert merged["name"] == "Merged" and "\n2. Test." in merged["content"]

        status, error = request_error(base + "/api/skills/merge", {"ids": ["code-review"]})
        assert status == 400 and "at least two" in error["error"]
        status, error = request_error(base + "/api/skills/code-review/enabled",
                                      {"enabled": "yes"})
        assert status == 400 and "true or false" in error["error"]

        request(base + "/api/skills/code-review", method="DELETE")
        assert request(base + "/api/skills")["installed"] == []


def write_system_skill(root, skill_id, name, description):
    folder = root / skill_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\ntags: [system, test]\n---\n\n"
        f"# {name}\n\n1. Follow the system skill.\n", encoding="utf-8")
    return folder


def test_skills_list_discovers_system_skills_and_improves_them(tmp_path):
    system_root = tmp_path / "system-skills"
    folder = write_system_skill(
        system_root, "voice-notes", "Voice notes",
        "Turn dictated notes into action items")
    gateway = FakeGateway([
        "---\nname: Voice notes\ndescription: Better notes\n---\n\n"
        "1. Turn dictated notes into action items.\n",
    ])
    with studio(tmp_path) as (server, base):
        server.app.skills = SkillStore(
            tmp_path, gateway, discover_roots=[system_root])
        listing = request(base + "/api/skills")
        assert set(listing) >= {"installed", "marketplace", "discovered"}
        assert listing["installed"] == []
        assert any(item["id"] == "code-review" for item in listing["marketplace"])
        discovered = {item["id"]: item for item in listing["discovered"]}
        assert set(discovered) == {"voice-notes"}
        item = discovered["voice-notes"]
        assert item["name"] == "Voice notes"
        assert item["description"] == "Turn dictated notes into action items"
        assert item["origin"] == "system" and item["source"] == "system"
        assert item["installed"] is True and item["enabled"] is True
        assert item["readonly"] is True
        assert Path(item["path"]) == folder
        assert Path(item["root"]) == system_root
        assert [row["id"] for row in request(base + "/api/skills")["discovered"]] == [
            "voice-notes"]

        proposal = request(base + "/api/skills/voice-notes/improve", {
            "instructions": "Add a summary step"})["proposal"]
        assert proposal["id"] == "voice-notes"
        assert "Better notes" in proposal["content"]
        assert "Add a summary step" in gateway.calls[-1]["messages"][0]["content"]


def test_draft_prompt_and_guided_improve_over_http(tmp_path):
    gateway = FakeGateway([
        json.dumps({"name": "Meeting actions", "description": "Extract action items",
                    "tags": ["meetings", "notes"],
                    "content": "# Meeting actions\n\n1. Extract owners."}),
        json.dumps({"name": "Docs skill", "description": "From a page",
                    "tags": ["docs"],
                    "content": "---\nname: docs\n---\n\n1. Summarise."}),
        "---\nname: code-review\ndescription: Sharper\n---\n\n1. Focus on security.\n",
        "---\nname: code-review\ndescription: Plain\n---\n\n1. Read the diff.\n",
    ])
    with studio(tmp_path) as (server, base):
        server.app.skills = SkillStore(tmp_path, gateway)
        proposal = request(base + "/api/skills/draft", {
            "instructions": "Turn meeting notes into action items",
            "name": "Meeting actions",
            "description": "Extract owners and dates",
        })["proposal"]
        assert proposal["id"] == "meeting-actions"
        assert proposal["name"] == "Meeting actions"
        assert proposal["description"] == "Extract action items"
        assert proposal["tags"] == ["meetings", "notes"]
        assert proposal["content"].startswith("---\nname: Meeting actions")
        assert proposal["model"] == "Review model"
        assert "Turn meeting notes into action items" in gateway.calls[-1]["messages"][0]["content"]

        page = request(base + "/api/skills/draft", {
            "title": "Docs", "url": "https://example.test/doc",
            "text": "Step one.",
        })["proposal"]
        assert page["id"] == "docs-skill"
        assert page["source_url"] == "https://example.test/doc"
        assert "Source: https://example.test/doc" in page["content"]

        improved = request(base + "/api/skills/code-review/improve", {
            "instructions": "Focus on security"})["proposal"]
        assert improved["id"] == "code-review"
        assert "Focus on security" in improved["content"]
        assert "Focus on security" in gateway.calls[-1]["messages"][0]["content"]

        plain = request(base + "/api/skills/code-review/improve", {})["proposal"]
        assert plain["content"].startswith("---\nname: code-review")
        assert "Requested changes" not in gateway.calls[-1]["messages"][0]["content"]

        status, error = request_error(base + "/api/skills/draft", {})
        assert status == 400 and "Describe the skill" in error["error"]
        status, error = request_error(base + "/api/skills/draft", {"instructions": 12})
        assert status == 400 and "instructions must be text" in error["error"]
        status, error = request_error(base + "/api/skills/code-review/improve",
                                      {"instructions": ["x"]})
        assert status == 400 and "instructions must be text" in error["error"]
