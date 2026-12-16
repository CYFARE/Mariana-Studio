"""Traffic capture routes: list, search, inspect, surface, replay and HAR."""

from __future__ import annotations

from ..http import Response, Router
from ..validation import number

router = Router()


def _max_body(request) -> int:
    return request.int_arg("max_body_chars", 200_000, 100, 1_000_000)


@router.get("/api/traffic")
def list_traffic(app, request):
    """List recent captured exchanges, newest first."""
    return app.traffic.list(
        limit=request.int_arg("limit", 50, 1, 200),
        offset=request.int_arg("offset", 0, 0, 100_000),
        host=request.arg("host"),
        session_id=request.arg("session_id"),
        source=request.arg("source"),
        workspace_id=request.arg("workspace_id"),
        method=request.arg("method"),
    )


@router.get("/api/traffic/stats")
def traffic_stats(app, request):
    """Totals, hosts, sources and capture queue health."""
    return app.traffic.stats()


@router.get("/api/traffic/search")
def search_traffic(app, request):
    """Full-text search across URL, headers and bodies."""
    return app.traffic.search(
        request.arg("q") or request.arg("query"),
        limit=request.int_arg("limit", 50, 1, 200),
        host=request.arg("host"),
        session_id=request.arg("session_id"),
    )


@router.get("/api/traffic/surface")
def traffic_surface(app, request):
    """Deduplicated route inventory that never returns concrete ids or values."""
    return app.traffic.surface(
        host=request.arg("host"),
        limit=request.int_arg("limit", 100, 1, 500),
    )


@router.post("/api/traffic/prune")
def prune_traffic(app, request):
    """Prune exchanges past the retention limit or age."""
    return {"deleted": app.traffic.prune()}


@router.get("/api/traffic/har")
def export_traffic_har(app, request):
    """Download recorded exchanges as a HAR 1.2 document."""
    document = app.traffic.export_har(
        host=request.arg("host"),
        session_id=request.arg("session_id"),
        limit=request.int_arg("limit", 1000, 1, 5000),
    )
    return Response.json(document, headers={
        "Content-Disposition": 'attachment; filename="mariana-traffic.har"',
    })


@router.post("/api/traffic/har")
def import_traffic_har(app, request):
    """Import a HAR 1.2 document posted as the request body."""
    body = request.large_json(16_000_000)
    document = body.get("har") if isinstance(body.get("har"), dict) else body
    return app.traffic.import_har(
        document,
        session_id=str(body.get("session_id") or "")[:120],
        workspace_id=str(body.get("workspace_id") or "")[:64],
    )


@router.get("/api/traffic/{id}")
def read_traffic(app, request):
    """Return one exchange with parsed headers and bounded bodies."""
    return {"exchange": app.traffic.get(
        request.params["id"], max_body_chars=_max_body(request))}


@router.delete("/api/traffic/{id}")
def delete_traffic(app, request):
    """Delete one recorded exchange."""
    return app.traffic.delete(request.params["id"])


@router.post("/api/traffic/{id}/replay")
def replay_traffic(app, request):
    """Replay one recorded request, optionally with an edited method/url/body."""
    body = request.json
    headers = body.get("headers") if isinstance(body.get("headers"), (dict, list)) else None
    result = app.traffic.replay(
        request.params["id"],
        method=str(body.get("method") or "") or None,
        url=str(body.get("url") or "") or None,
        headers=headers,
        body=body.get("body"),
        timeout=number(body, "timeout", 20.0, 1.0, 120.0, float),
        # Private-network replay is a server-level OS opt-in, never a request flag.
        allow_private=bool(app.ide.os_access),
        session_id=str(body.get("session_id") or "")[:120],
        workspace_id=str(body.get("workspace_id") or "")[:64],
    )
    return result


@router.delete("/api/traffic")
def clear_traffic(app, request):
    """Delete all exchanges, or those matching host/session filters."""
    return app.traffic.clear(host=request.arg("host"),
                             session_id=request.arg("session_id"))
