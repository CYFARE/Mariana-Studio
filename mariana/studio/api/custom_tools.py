"""Custom tool routes: CRUD, catalog preview and dry-run/local test."""

from __future__ import annotations

from ..http import Router, created
from ..sandbox import permission_policy, sandbox_policy

router = Router()


@router.get("/api/custom-tools")
def list_custom_tools(app, request):
    """Every configured custom tool with secrets reduced to presence flags."""
    return app.custom_tools.list()


@router.get("/api/custom-tools/catalog")
def custom_tool_catalog(app, request):
    """Custom tools in the agent tool-definition shape."""
    tools = app.custom_tools.catalog()
    return {"tools": tools, "count": len(tools)}


@router.post("/api/custom-tools")
def create_custom_tool(app, request):
    """Create one custom command, HTTP or script tool."""
    return created({"tool": app.custom_tools.create(request.json)})


@router.get("/api/custom-tools/{id}")
def read_custom_tool(app, request):
    """One custom tool with its redacted configuration."""
    return {"tool": app.custom_tools.describe(request.params["id"])}


@router.put("/api/custom-tools/{id}")
def update_custom_tool(app, request):
    """Replace the supplied fields of one custom tool."""
    return {"tool": app.custom_tools.update(request.params["id"], request.json)}


@router.delete("/api/custom-tools/{id}")
def delete_custom_tool(app, request):
    """Delete one custom tool."""
    return app.custom_tools.delete(request.params["id"])


@router.post("/api/custom-tools/{id}/test")
def test_custom_tool(app, request):
    """Preview the rendered command/request, or execute it when run is true."""
    body = request.json
    arguments = body.get("arguments") if isinstance(body.get("arguments"), dict) else {}
    if body.get("run") is True:
        observation, ok = app.custom_tools.execute(
            request.params["id"], arguments,
            permissions=permission_policy(app.settings.get),
            os_access=bool(app.ide.os_access), cancelled=None,
            sandbox=sandbox_policy(app.settings.get))
        return {"result": observation, "ok": ok}
    return {"preview": app.custom_tools.preview(request.params["id"], arguments)}
