"""Workbench routes: shared context status, page capture and the assistant."""

from __future__ import annotations

import threading

from ..http import Router, guarded_stream
from ..validation import text

router = Router()


@router.get("/api/workbench")
def read_workbench(app, request):
    """Browser, terminal and assistant state for the Studio-wide dock."""
    return {"workbench": app.workbench.status()}


@router.get("/api/workbench/browser")
def capture_browser(app, request):
    """The visible text of the shared browser page, for a skill or the assistant."""
    return {"capture": app.workbench.capture(include_links=request.flag("links"))}


@router.post("/api/workbench/assistant")
def ask_assistant(app, request):
    """Run the workbench assistant to completion."""
    body = request.json
    return {"reply": app.workbench.chat(
        text(body, "prompt", "", 20_000),
        include_browser=bool(body.get("include_browser")),
        include_terminal=bool(body.get("include_terminal")),
        terminal_session=text(body, "terminal_session", "", 64),
        view=text(body, "view", "", 64),
    )}


@router.post("/api/workbench/assistant/stream")
def stream_assistant(app, request):
    """Server-sent events: ``start``, ``delta`` and ``done`` for the assistant."""
    body = request.json
    prompt = text(body, "prompt", "", 20_000)
    cancelled = threading.Event()
    options = {
        "include_browser": bool(body.get("include_browser")),
        "include_terminal": bool(body.get("include_terminal")),
        "terminal_session": text(body, "terminal_session", "", 64),
        "view": text(body, "view", "", 64),
    }
    events = app.workbench.stream(prompt, cancelled, **options)
    return guarded_stream(events, cancelled)
