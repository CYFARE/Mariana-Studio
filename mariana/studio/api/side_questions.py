"""Side-question (`/btw`) routes: snapshot state, history, asks and SSE streams."""

from __future__ import annotations

from ..http import EventStream, Router, created

router = Router()


@router.get("/api/side-questions/{parent}")
def side_question_state(app, request):
    """Snapshot availability and recent side-question records for one parent."""
    answer = app.side_questions.get(
        request.params["parent"], limit=request.int_arg("limit", 20, 1, 200))
    return {
        "parent_id": answer["parent_id"],
        "snapshot": answer["snapshot"],
        "requests": answer["requests"],
        "count": answer["count"],
    }


@router.get("/api/side-questions/{parent}/snapshot")
def side_question_snapshot(app, request):
    """The bounded metadata of the stored context snapshot."""
    return app.side_questions.snapshot_info(request.params["parent"])


@router.get("/api/side-questions/{parent}/history")
def side_question_history(app, request):
    """Paginated side-question history for one parent."""
    return app.side_questions.history(
        request.params["parent"],
        limit=request.int_arg("limit", 20, 1, 200),
        offset=request.int_arg("offset", 0, 0, 100_000),
    )


@router.post("/api/side-questions/{parent}")
def ask_side_question(app, request):
    """Start one side question against the frozen context snapshot."""
    body = request.json
    record = app.side_questions.ask(
        request.params["parent"],
        str(body.get("question") or ""),
        client_request_id=str(body.get("client_request_id") or ""),
    )
    return created({"request": record})


@router.delete("/api/side-questions/{parent}")
def clear_side_questions(app, request):
    """Cancel running side questions and clear one parent's side history."""
    return app.side_questions.clear(request.params["parent"])


@router.get("/api/side-questions/requests/{id}")
def read_side_question(app, request):
    """Return the live or stored state of one side-question request."""
    return app.side_questions.read(request.params["id"])


@router.get("/api/side-questions/requests/{id}/stream")
def stream_side_question(app, request):
    """Server-sent events: snapshots while running, then ``done`` or an error."""
    since = request.int_arg("since", 0, 0, 100_000)
    # Validate the id and existence before the SSE status line is committed.
    app.side_questions.read(request.params["id"])
    return EventStream(app.side_questions.stream(request.params["id"], since=since),
                       heartbeat=1.0)


@router.post("/api/side-questions/requests/{id}/cancel")
def cancel_side_question(app, request):
    """Stop one running side question."""
    return {"request": app.side_questions.cancel(request.params["id"])}
