"""Studio-wide terminal routes: sessions, command streams and AI suggestions."""

from __future__ import annotations

import threading

from ..errors import BadRequestError
from ..http import Router, created, guarded_stream
from ..validation import text

router = Router()


@router.get("/api/terminal")
def read_terminal(app, request):
    """Terminal availability, shell and every open session."""
    return {
        "enabled": app.terminal.enabled(),
        "shell": app.terminal.shell(),
        "sessions": app.terminal.list(),
    }


@router.post("/api/terminal/sessions")
def create_session(app, request):
    """Open a terminal session in a folder inside the Studio project."""
    body = request.json
    return created({"session": app.terminal.create(
        cwd=text(body, "cwd", "", 2000) or None,
        title=text(body, "title", "", 80))})


@router.post("/api/terminal/sessions/{session_id}/run")
def run_command(app, request):
    """Server-sent events: ``start``, ``output`` and ``done`` for one command."""
    body = request.json
    command = text(body, "command", "", 4000)
    if not command:
        raise BadRequestError("Type a command to run")
    cancelled = threading.Event()
    session_id = request.params["session_id"]
    app.terminal.get(session_id)  # fail with 404 before the stream opens
    events = app.terminal.run(session_id, command, cancelled)
    return guarded_stream(events, cancelled)


@router.post("/api/terminal/sessions/{session_id}/stop")
def stop_command(app, request):
    """Stop the command running in one terminal session."""
    return {"session": app.terminal.stop(request.params["session_id"])}


@router.post("/api/terminal/sessions/{session_id}/clear")
def clear_session(app, request):
    """Clear one terminal's scrollback."""
    return {"session": app.terminal.clear(request.params["session_id"])}


@router.delete("/api/terminal/sessions/{session_id}")
def close_session(app, request):
    """Close a terminal session and stop its command."""
    return app.terminal.close_session(request.params["session_id"])


@router.post("/api/terminal/suggest")
def suggest_command(app, request):
    """Ask the model for one command; the user reviews it before running."""
    body = request.json
    session_id = text(body, "session", "", 64)
    cwd = ""
    context = text(body, "context", "", 12_000)
    if session_id:
        session = app.terminal.get(session_id)
        cwd = str(session.cwd)
        context = context or "".join(session.output)[-4000:]
    return {"suggestion": app.terminal.suggest(
        app.gateway, text(body, "prompt", "", 4000), cwd, context)}
