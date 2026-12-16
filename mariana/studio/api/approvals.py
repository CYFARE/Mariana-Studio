"""Approval routes: pending questions, audit history, decisions and remote links."""

from __future__ import annotations

from ..http import Router

router = Router()


@router.get("/api/approvals/pending")
def list_pending_approvals(app, request):
    """Every approval or elicitation request waiting for a decision."""
    return {"pending": app.approvals.pending(
        workspace_id=request.arg("workspace_id"),
        run_id=request.arg("run_id"),
        parent_id=request.arg("parent_id"),
    )}


@router.get("/api/approvals/history")
def approval_history(app, request):
    """The bounded decision audit trail, newest first."""
    return app.approvals.history(
        limit=request.int_arg("limit", 100, 1, 500),
        workspace_id=request.arg("workspace_id"),
        tool=request.arg("tool"),
        decided_by=request.arg("decided_by"),
    )


@router.post("/api/approvals/{id}/decide")
def decide_approval(app, request):
    """Resolve one waiting approval or answer one elicitation question."""
    body = request.json
    answer = body.get("answer")
    # The registry validates the decision and the elicitation answer.  The HTTP
    # route cannot claim a non-human decision source (turbo/model/system).
    return app.approvals.decide(
        request.params["id"], str(body.get("decision") or ""),
        actor=str(body.get("actor") or "human"),
        source=str(body.get("source") or "ui"),
        decided_by="human",
        answer=str(answer) if answer is not None else None,
    )


@router.post("/api/approvals/batch")
def batch_decide_approvals(app, request):
    """Resolve several waiting approvals with the same decision."""
    body = request.json
    return app.approvals.batch_decide(
        body.get("request_ids") or [],
        str(body.get("decision") or "deny"),
        actor=str(body.get("actor") or "human"),
        source=str(body.get("source") or "ui"),
    )


@router.post("/api/approvals/{id}/token")
def issue_approval_token(app, request):
    """Mint a single-use remote approval link for one waiting request."""
    body = request.json
    return app.approvals.issue_token(
        request.params["id"],
        base_url=str(body.get("base_url") or ""),
        expiry_seconds=body.get("expiry_seconds"),
    )


@router.delete("/api/approvals/{id}/token")
def revoke_approval_tokens(app, request):
    """Revoke every unused remote link for one request."""
    return {"revoked": app.approvals.revoke_tokens(request.params["id"])}


@router.get("/api/approvals/remote/{token}")
def read_remote_approval(app, request):
    """Public single-use link view: the pending request behind a token."""
    return app.approvals.token_info(request.params["token"])


@router.post("/api/approvals/remote/{token}")
def decide_remote_approval(app, request):
    """Public single-use link action: consume the token and record the decision."""
    body = request.json
    answer = body.get("answer")
    return app.approvals.consume_token(
        request.params["token"], str(body.get("decision") or ""),
        actor=str(body.get("actor") or "remote"),
        source="link",
        answer=str(answer) if answer is not None else None,
    )
