"""ACP routes: external agent lifecycle and streamed prompt replies."""

from __future__ import annotations

import threading

from ..errors import BadRequestError
from ..http import Router, guarded_stream
from ..validation import number, text

router = Router()


def _task(body: dict) -> str:
    return text(body, "task", "", 60_000)


@router.get("/api/acp")
def read_acp(app, request):
    """Configured ACP agents and their live session state."""
    return {"agents": app.acp.list_agents()}


@router.post("/api/acp/agents/{agent_id}/start")
def start_agent(app, request):
    """Start one ACP agent and open its session."""
    return {"agent": app.acp.start(request.params["agent_id"])}


@router.post("/api/acp/agents/{agent_id}/stop")
def stop_agent(app, request):
    """Stop one ACP agent and release its child process."""
    return {"agent": app.acp.stop(request.params["agent_id"])}


@router.post("/api/acp/agents/{agent_id}/restart")
def restart_agent(app, request):
    """Restart one ACP agent and open a fresh session."""
    return {"agent": app.acp.restart(request.params["agent_id"])}


@router.post("/api/acp/agents/{agent_id}/cancel")
def cancel_agent(app, request):
    """Ask one ACP agent to cancel its current prompt."""
    return {"cancel": app.acp.cancel(request.params["agent_id"])}


@router.post("/api/acp/agents/{agent_id}/prompt")
def prompt_agent(app, request):
    """Send one prompt to an ACP agent and wait for the reply."""
    body = request.json
    task = _task(body)
    if not task:
        raise BadRequestError("Give the ACP agent a task")
    timeout = number(body, "timeout", 120, 1, 900)
    return {"prompt": app.acp.prompt(request.params["agent_id"], task, timeout)}


@router.post("/api/acp/agents/{agent_id}/stream")
def stream_agent(app, request):
    """Server-sent events: ``start``, ``delta`` and ``done`` for one ACP prompt."""
    body = request.json
    task = _task(body)
    if not task:
        raise BadRequestError("Give the ACP agent a task")
    cancelled = threading.Event()
    events = app.acp.stream(request.params["agent_id"], task, cancelled)
    return guarded_stream(events, cancelled)
