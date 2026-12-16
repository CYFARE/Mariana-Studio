"""Unified approval registry: pending requests, audit, tokens and answers."""

from __future__ import annotations

import time

import pytest

from mariana.studio.approvals import ApprovalRegistry
from mariana.studio.errors import BadRequestError, ConflictError, NotFoundError


def test_register_decide_audit_and_answer_callback(tmp_path):
    registry = ApprovalRegistry(tmp_path, settings=lambda: {"approvals": {
        "audit_limit": 10}})
    try:
        resolved = []

        def callback(decision, actor, source, answer):
            resolved.append((decision, actor, source, answer))

        pending = registry.register({
            "kind": "elicitation", "tool": "ask_user", "question": "Which branch?",
            "options": ["main", "dev"], "allow_free_text": False,
            "workspace_id": "demo", "run_id": "run-1", "parent_id": "ide-1",
        }, callback, timeout=60)
        assert registry.pending(workspace_id="demo")[0]["id"] == pending["id"]
        assert registry.get_pending(pending["id"])["question"] == "Which branch?"

        result = registry.decide(pending["id"], "allow", actor="tester",
                                 source="ui", answer="main")
        assert result["decision"] == "allow" and result["decided_by"] == "human"
        assert resolved == [("allow", "tester", "ui", "main")]
        assert registry.pending() == []
        history = registry.history()
        assert history["count"] == 1
        assert history["decisions"][0]["request_id"] == pending["id"]

        with pytest.raises(NotFoundError, match="no longer waiting"):
            registry.decide(pending["id"], "deny")
        with pytest.raises(BadRequestError, match="allow, deny or allow_thread"):
            registry.decide("missing", "maybe")
    finally:
        registry.close()


def test_three_argument_callback_still_works(tmp_path):
    registry = ApprovalRegistry(tmp_path)
    try:
        seen = []
        pending = registry.register(
            {"kind": "permission", "tool": "shell.exec"},
            lambda decision, actor, source: seen.append((decision, actor, source)))
        registry.decide(pending["id"], "deny", actor="u", source="ide")
        assert seen == [("deny", "u", "ide")]
    finally:
        registry.close()


def test_batch_decide_reports_missing_ids(tmp_path):
    registry = ApprovalRegistry(tmp_path)
    try:
        first = registry.register({"kind": "permission", "tool": "file.write"})
        second = registry.register({"kind": "permission", "tool": "shell.exec"})
        result = registry.batch_decide(
            [first["id"], second["id"], "apr-missing"], "allow_thread")
        assert result["count"] == 2
        assert len(result["failed"]) == 1 and result["failed"][0]["request_id"] == "apr-missing"
        assert registry.history()["total"] == 2
    finally:
        registry.close()


def test_remote_token_is_single_use_and_resolves_the_request(tmp_path):
    registry = ApprovalRegistry(tmp_path, settings=lambda: {"approvals": {
        "remote_expiry_seconds": 120}})
    try:
        resolved = []
        pending = registry.register(
            {"kind": "permission", "tool": "shell.exec", "reason": "run tests",
             "arguments": {"command": "pytest", "password": "hunter2"}},
            lambda decision, actor, source, answer=None: resolved.append(decision))
        token = registry.issue_token(pending["id"], base_url="https://studio.test/")
        assert token["url"].startswith("https://studio.test/api/approvals/remote/")
        raw = token["token"]
        info = registry.token_info(raw)
        assert info["request"]["id"] == pending["id"]
        assert info["request"]["arguments"]["password"] == "[redacted]"

        consumed = registry.consume_token(raw, "allow", actor="phone")
        assert consumed["decision"] == "allow" and resolved == ["allow"]
        assert registry.pending() == []
        with pytest.raises(ConflictError, match="already used"):
            registry.consume_token(raw, "deny")
        with pytest.raises(ConflictError, match="already used"):
            registry.token_info(raw)
    finally:
        registry.close()


def test_withdraw_removes_pending_and_invalidates_tokens(tmp_path):
    registry = ApprovalRegistry(tmp_path)
    try:
        pending = registry.register({"kind": "permission", "tool": "file.delete"})
        token = registry.issue_token(pending["id"])
        assert registry.withdraw(pending["id"], reason="cancelled") is True
        assert registry.withdraw(pending["id"]) is False
        assert registry.pending() == []
        with pytest.raises(NotFoundError, match="invalid or was already used"):
            registry.token_info(token["token"])
        assert registry.history()["decisions"][0]["decision"] == "withdrawn"
    finally:
        registry.close()


def test_ide_run_requests_resolve_through_remote_tokens(tmp_path):
    import threading

    from mariana.studio.ide import IdeRun
    from tests.helpers import wait_for

    registry = ApprovalRegistry(tmp_path)
    try:
        run = IdeRun("ide-run-abc123", "ide-abc123", "demo", "Fix tests")
        run.approvals = registry

        outcome = {}

        def ask_permission():
            outcome["permission"] = run.request_permission(
                "shell.exec", {"command": "pytest -q"}, "run the tests", timeout=10)

        thread = threading.Thread(target=ask_permission, daemon=True)
        thread.start()
        pending = wait_for(lambda: registry.pending(run_id=run.id), timeout=5)[0]
        token = registry.issue_token(pending["id"])["token"]
        registry.consume_token(token, "allow_thread", actor="phone")
        thread.join(timeout=5)
        assert outcome["permission"] == "allow_thread"
        assert "shell.exec" in run.allowed_tools

        answer = {}

        def ask_question():
            answer["value"] = run.request_elicitation(
                "Which branch?", ["main", "dev"], False, timeout=10)

        thread = threading.Thread(target=ask_question, daemon=True)
        thread.start()
        request = wait_for(lambda: registry.pending(parent_id=run.session_id), timeout=5)[0]
        registry.decide(request["id"], "allow", actor="phone", answer="dev")
        thread.join(timeout=5)
        assert answer["value"] == "dev"
        assert registry.pending() == []
    finally:
        registry.close()


def test_audit_survives_restart_and_redacts_secrets(tmp_path):
    registry = ApprovalRegistry(tmp_path)
    pending = registry.register(
        {"kind": "permission", "tool": "http.fetch",
         "arguments": {"headers": {"Authorization": "Bearer secret-token"}}},
        None)
    registry.decide(pending["id"], "deny", actor="u", source="ui")
    registry.close()

    reopened = ApprovalRegistry(tmp_path)
    try:
        history = reopened.history()
        assert history["count"] == 1
        entry = history["decisions"][0]
        assert entry["decision"] == "deny"
        assert "secret-token" not in str(entry)
    finally:
        reopened.close()


def test_duplicate_pending_ids_are_rejected(tmp_path):
    registry = ApprovalRegistry(tmp_path)
    try:
        registry.register({"tool": "shell.exec"}, request_id="apr-dup1")
        with pytest.raises(ConflictError, match="already waiting"):
            registry.register({"tool": "file.write"}, request_id="apr-dup1")
    finally:
        registry.close()


def test_tokens_are_invalidated_on_decision_expiry_and_reuse(tmp_path):
    registry = ApprovalRegistry(tmp_path)
    try:
        first = registry.register({"tool": "shell.exec"})
        token = registry.issue_token(first["id"])
        registry.decide(first["id"], "allow")
        with pytest.raises(NotFoundError, match="invalid or was already used"):
            registry.token_info(token["token"])

        second = registry.register({"tool": "shell.exec"})
        expired = registry.issue_token(second["id"])
        digest = __import__("hashlib").sha256(expired["token"].encode()).hexdigest()
        registry._tokens[digest]["expires"] = time.time() - 1
        with pytest.raises(NotFoundError, match="expired"):
            registry.token_info(expired["token"])

        third = registry.register({"tool": "shell.exec"})
        fresh = registry.issue_token(third["id"])
        assert registry.consume_token(fresh["token"], "allow")["decision"] == "allow"
        with pytest.raises(ConflictError, match="already used"):
            registry.consume_token(fresh["token"], "allow")

        fourth = registry.register({"tool": "shell.exec"})
        one = registry.issue_token(fourth["id"])
        sibling = registry.issue_token(fourth["id"])
        assert registry.consume_token(one["token"], "deny")["decision"] == "deny"
        with pytest.raises(NotFoundError, match="invalid or was already used"):
            registry.consume_token(sibling["token"], "allow")
    finally:
        registry.close()


def test_elicitation_answers_must_match_offered_options(tmp_path):
    registry = ApprovalRegistry(tmp_path)
    try:
        pending = registry.register({
            "kind": "elicitation", "tool": "ask_user", "question": "Which?",
            "options": ["main", "dev"], "allow_free_text": False})
        with pytest.raises(BadRequestError, match="Choose one of the offered options"):
            registry.decide(pending["id"], "allow", answer="other")
        approved = registry.decide(pending["id"], "", answer="dev")
        assert approved["decision"] == "allow"

        free = registry.register({
            "kind": "elicitation", "tool": "ask_user", "question": "Name?",
            "options": ["a"], "allow_free_text": True})
        assert registry.decide(free["id"], "allow", answer="custom")["decision"] == "allow"
    finally:
        registry.close()


def test_token_eviction_removes_expired_and_used_entries_first(tmp_path, monkeypatch):
    import mariana.studio.approvals as approvals_module

    monkeypatch.setattr(approvals_module, "MAX_TOKENS", 3)
    registry = ApprovalRegistry(tmp_path)
    try:
        pending = registry.register({"tool": "shell.exec"})
        first = registry.issue_token(pending["id"])
        second = registry.issue_token(pending["id"])
        third = registry.issue_token(pending["id"])
        first_digest = __import__("hashlib").sha256(first["token"].encode()).hexdigest()
        second_digest = __import__("hashlib").sha256(second["token"].encode()).hexdigest()
        registry._tokens[first_digest]["used"] = True
        registry._tokens[second_digest]["expires"] = time.time() - 1
        fourth = registry.issue_token(pending["id"])
        assert len(registry._tokens) == 3
        # The expired entry was evicted rather than a live one.
        with pytest.raises(NotFoundError, match="invalid or was already used"):
            registry.token_info(second["token"])
        assert registry.token_info(third["token"])["request"]["id"] == pending["id"]
        assert registry.token_info(fourth["token"])["request"]["id"] == pending["id"]
        # The used entry is still kept for its clearer "already used" reply...
        with pytest.raises(ConflictError, match="already used"):
            registry.token_info(first["token"])
        # ...and is the next entry evicted before any live token.
        fifth = registry.issue_token(pending["id"])
        assert len(registry._tokens) == 3
        with pytest.raises(NotFoundError, match="invalid or was already used"):
            registry.token_info(first["token"])
        for token in (third, fourth, fifth):
            assert registry.token_info(token["token"])["request"]["id"] == pending["id"]
    finally:
        registry.close()
