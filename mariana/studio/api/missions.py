"""Mission archive routes: list, load, search, expand cold nodes and restore."""

from __future__ import annotations

from ..http import Router

router = Router()


@router.get("/api/missions")
def list_missions(app, request):
    """Recently archived swarm missions, newest first."""
    return app.missions.list(limit=request.int_arg("limit", 50, 1, 200))


@router.get("/api/missions/{id}")
def read_mission(app, request):
    """One stored mission ledger and its summary."""
    return {"mission": app.missions.load(request.params["id"])}


@router.get("/api/missions/{id}/search")
def search_mission(app, request):
    """Search a mission graph, including archived cold nodes."""
    return app.missions.search(
        request.params["id"], request.arg("q") or request.arg("query"),
        limit=request.int_arg("limit", 20, 1, 100))


@router.get("/api/missions/{id}/expand")
def expand_mission(app, request):
    """Expand one cold digest id or archived node in a mission."""
    mission_id = request.arg("mission_id") or request.params["id"]
    if mission_id == "latest":
        mission_id = ""
    return app.missions.expand(request.arg("target"), mission_id=mission_id)


@router.post("/api/missions/{id}/restore")
def restore_mission_node(app, request):
    """Restore one archived node into a mission's active graph."""
    body = request.json
    mission_id = request.params["id"]
    return app.missions.restore(
        str(body.get("node_id") or body.get("target") or ""),
        mission_id="" if mission_id == "latest" else mission_id)


@router.delete("/api/missions/{id}")
def delete_mission(app, request):
    """Delete one mission archive."""
    return app.missions.remove(request.params["id"])
