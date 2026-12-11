"""HTTP routes for the skills marketplace."""

from __future__ import annotations

import json

from tests.helpers import request, request_error, studio


class FakeGateway:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, config):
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
