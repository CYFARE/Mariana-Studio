"""HTTP routes for approvals: pending, history, decisions, tokens and remote links."""

from __future__ import annotations

from tests.helpers import request, request_error, studio


def test_approval_routes_decide_history_and_tokens(tmp_path):
    with studio(tmp_path) as (server, base):
        app = server.app
        resolved = []
        pending = app.approvals.register(
            {"kind": "elicitation", "tool": "ask_user", "question": "Which branch?",
             "options": ["main", "dev"], "workspace_id": "demo", "run_id": "r1",
             "parent_id": "ide-1"},
            lambda decision, actor, source, answer=None: resolved.append(
                (decision, answer)),
        )
        listed = request(base + "/api/approvals/pending?workspace_id=demo")
        assert listed["pending"][0]["id"] == pending["id"]

        decided = request(base + f"/api/approvals/{pending['id']}/decide", {
            "decision": "allow", "answer": "main", "actor": "tester"})
        assert decided["decision"] == "allow" and resolved == [("allow", "main")]

        history = request(base + "/api/approvals/history?limit=10")
        assert history["count"] == 1
        entry = history["decisions"][0]
        assert entry["tool"] == "ask_user" and entry["decided_by"] == "human"

        status, error = request_error(
            base + f"/api/approvals/{pending['id']}/decide", {"decision": "allow"})
        assert status == 404

        second = app.approvals.register({"kind": "permission", "tool": "shell.exec"})
        token = request(base + f"/api/approvals/{second['id']}/token",
                        {"base_url": "https://studio.example"})
        assert token["url"].endswith(token["path"])

        # Remote links are public even when access control is enabled; the
        # single-use token is the credential.
        assert app.auth.is_public(token["path"], "GET") is True
        assert app.auth.is_public(token["path"], "POST") is True
        assert app.auth.is_public(token["path"], "DELETE") is False

        info = request(base + token["path"])
        assert info["request"]["id"] == second["id"]
        consumed = request(base + token["path"], {"decision": "deny"})
        assert consumed["decision"] == "deny"
        status, error = request_error(base + token["path"], {"decision": "allow"})
        assert status == 409

        third = app.approvals.register({"kind": "permission", "tool": "file.write"})
        revoked = request(base + f"/api/approvals/{third['id']}/token",
                          {"base_url": ""})
        assert revoked["token"].startswith("apr-")
        app.approvals.revoke_tokens(third["id"])
        assert request(base + f"/api/approvals/{third['id']}/token",
                       {"base_url": ""})["request_id"] == third["id"]
        batch = request(base + "/api/approvals/batch", {
            "request_ids": [third["id"]], "decision": "allow_thread"})
        assert batch["count"] == 1


def test_http_decide_cannot_claim_a_non_human_decider(tmp_path):
    with studio(tmp_path) as (server, base):
        app = server.app
        pending = app.approvals.register({"kind": "permission", "tool": "shell.exec"})
        decided = request(base + f"/api/approvals/{pending['id']}/decide", {
            "decision": "allow", "decided_by": "turbo", "source": "model"})
        assert decided["decided_by"] == "human"
        history = request(base + "/api/approvals/history?limit=5")
        assert history["decisions"][0]["decided_by"] == "human"
        assert history["decisions"][0]["decision"] == "allow"
