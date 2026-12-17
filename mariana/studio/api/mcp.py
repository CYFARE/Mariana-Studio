"""MCP routes: server lifecycle, tool catalog and direct tool/resource calls."""

from __future__ import annotations

from ..errors import BadRequestError
from ..http import Router
from ..validation import number, text

router = Router()


@router.get("/api/mcp")
def read_mcp(app, request):
    """Configured MCP servers, their state and every tool available right now."""
    return {"servers": app.mcp.list_servers(), "tools": app.mcp.tools()}


@router.post("/api/mcp/servers/{server_id}/start")
def start_server(app, request):
    """Start one MCP server and complete its initialize handshake."""
    return {"server": app.mcp.start(request.params["server_id"])}


@router.post("/api/mcp/servers/{server_id}/stop")
def stop_server(app, request):
    """Stop one MCP server, releasing its child process."""
    return {"server": app.mcp.stop(request.params["server_id"])}


@router.post("/api/mcp/servers/{server_id}/restart")
def restart_server(app, request):
    """Restart one MCP server and rediscover its tools."""
    return {"server": app.mcp.restart(request.params["server_id"])}


@router.post("/api/mcp/servers/{server_id}/refresh")
def refresh_server(app, request):
    """Rediscover one MCP server's tools, resources, prompts and templates."""
    return {"server": app.mcp.refresh(request.params["server_id"])}


@router.post("/api/mcp/servers/{server_id}/ping")
def ping_server(app, request):
    """Check that one MCP server answers the protocol ping request."""
    timeout = number(request.json, "timeout", 5, 0.5, 30)
    return {"ping": app.mcp.ping(request.params["server_id"], timeout)}


@router.get("/api/mcp/servers/{server_id}/notifications")
def read_notifications(app, request):
    """Recent MCP notifications for one server, paged with ``?since=<seq>``."""
    raw = request.arg("since", "0")
    try:
        since = max(0, int(raw))
    except (TypeError, ValueError):
        raise BadRequestError("since must be a non-negative integer") from None
    return app.mcp.notifications(request.params["server_id"], since)


@router.post("/api/mcp/servers/{server_id}/resources/read")
def read_resource(app, request):
    """Read one MCP resource by URI."""
    uri = text(request.json, "uri", "", 2000)
    if not uri:
        raise BadRequestError("A resource uri is required")
    return {"resource": app.mcp.read_resource(request.params["server_id"], uri)}


@router.post("/api/mcp/servers/{server_id}/prompts/get")
def get_prompt(app, request):
    """Load one MCP prompt with its arguments."""
    body = request.json
    name = text(body, "name", "", 500)
    if not name:
        raise BadRequestError("A prompt name is required")
    return {"prompt": app.mcp.get_prompt(
        request.params["server_id"], name, body.get("arguments") or {})}


@router.post("/api/mcp/tools/{tool}/call")
def call_tool(app, request):
    """Call one qualified MCP tool (``mcp:<server>:<tool>``)."""
    body = request.json
    arguments = body.get("arguments") if isinstance(body.get("arguments"), dict) else {}
    timeout = number(body, "timeout", 120, 1, 600)
    return {"result": app.mcp.call_tool(request.params["tool"], arguments, timeout)}
