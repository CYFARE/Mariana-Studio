"""Remote server connections, files, commands and remote-folder workspaces."""

from __future__ import annotations

from ..errors import BadRequestError
from ..http import Router, accepted, created
from ..validation import text

router = Router()


def _connection_id(app, request) -> str:
    identifier = str(request.params.get("id") or "").strip()
    if not identifier:
        raise BadRequestError("A remote connection id is required")
    return identifier


@router.get("/api/remote")
def read_remote(app, request):
    """Remote access overview: connections, remote workspaces, protocols and binaries."""
    return app.remote.overview()


@router.get("/api/remote/connections")
def list_connections(app, request):
    """Every saved remote connection; passwords and passphrases are never returned."""
    return {"connections": app.remote.list_connections()}


@router.post("/api/remote/connections")
def create_connection(app, request):
    """Save one SSH, SFTP, SCP, FTP or FTPS connection with encrypted credentials."""
    return created({"connection": app.remote.create_connection(request.json)})


@router.get("/api/remote/connections/{id}")
def read_connection(app, request):
    """One saved connection without secrets, plus credential presence flags."""
    return {"connection": app.remote.describe_connection(_connection_id(app, request))}


@router.put("/api/remote/connections/{id}")
def update_connection(app, request):
    """Change one connection; blank password or passphrase fields keep stored values."""
    return {"connection": app.remote.update_connection(
        _connection_id(app, request), request.json)}


@router.delete("/api/remote/connections/{id}")
def delete_connection(app, request):
    """Delete a connection; linked remote workspaces require force=true."""
    return app.remote.delete_connection(
        _connection_id(app, request), force=request.flag("force"))


@router.post("/api/remote/connections/{id}/test")
def test_connection(app, request):
    """Connect to the server and verify authentication and the base folder."""
    return app.remote.test_connection(_connection_id(app, request))


@router.get("/api/remote/connections/{id}/ls")
def list_remote_dir(app, request):
    """List one remote folder relative to the connection's base folder."""
    return app.remote.list_dir(
        _connection_id(app, request), request.arg("path"))


@router.get("/api/remote/connections/{id}/tree")
def read_remote_tree(app, request):
    """A bounded flat listing of a remote folder tree."""
    limit = request.int_arg("limit", 0, 0, 100_000) or None
    depth = request.int_arg("depth", 0, 0, 64) or None
    return app.remote.tree(
        _connection_id(app, request), request.arg("path"),
        limit=limit, max_depth=depth)


@router.get("/api/remote/connections/{id}/stat")
def stat_remote_path(app, request):
    """Metadata for one remote file or folder."""
    return app.remote.stat(_connection_id(app, request), request.arg("path"))


@router.get("/api/remote/connections/{id}/file")
def read_remote_file(app, request):
    """Read a bounded remote file as UTF-8 text or base64 for binary content."""
    max_bytes = request.int_arg("max_bytes", 0, 0, 1024 * 1024 * 1024) or None
    return app.remote.read_file(
        _connection_id(app, request), request.arg("path"), max_bytes=max_bytes)


@router.put("/api/remote/connections/{id}/file")
def write_remote_file(app, request):
    """Create or replace a remote file from text or base64 content atomically."""
    body = request.json
    path = text(body, "path", "", 4096).strip()
    if not path:
        raise BadRequestError("A remote path is required")
    return {"file": app.remote.write_file(
        _connection_id(app, request), path,
        content=body.get("content") if "content" in body else None,
        content_base64=body.get("content_base64") if "content_base64" in body else None)}


@router.delete("/api/remote/connections/{id}/file")
def delete_remote_path(app, request):
    """Delete a remote file or, with recursive=true, a folder tree."""
    body = request.json
    path = text(body, "path", "", 4096).strip() or request.arg("path").strip()
    if not path:
        raise BadRequestError("A remote path is required")
    recursive = bool(body.get("recursive")) or request.flag("recursive")
    return app.remote.delete_path(
        _connection_id(app, request), path, recursive=recursive)


@router.post("/api/remote/connections/{id}/folder")
def create_remote_folder(app, request):
    """Create a remote folder and any missing parent folders."""
    body = request.json
    path = text(body, "path", "", 4096).strip()
    if not path:
        raise BadRequestError("A remote folder path is required")
    return created(app.remote.create_folder(_connection_id(app, request), path))


@router.post("/api/remote/connections/{id}/move")
def move_remote_path(app, request):
    """Rename or move a remote file or folder."""
    body = request.json
    source = text(body, "source", "", 4096).strip()
    destination = text(body, "destination", "", 4096).strip()
    if not source or not destination:
        raise BadRequestError("Give both source and destination remote paths")
    return app.remote.move_path(
        _connection_id(app, request), source, destination)


@router.post("/api/remote/connections/{id}/search")
def search_remote(app, request):
    """Search remote file names and text inside a bounded folder tree."""
    body = request.json
    return app.remote.search(
        _connection_id(app, request), str(body.get("query") or ""),
        path=text(body, "path", "", 4096),
        regex=bool(body.get("regex", False)),
        case_sensitive=bool(body.get("case_sensitive", False)),
        limit=int(body.get("limit") or 50),
        max_files=int(body.get("max_files") or 500),
    )


@router.post("/api/remote/connections/{id}/exec")
def exec_remote(app, request):
    """Run one bounded command on an SSH server; requires OS access."""
    body = request.json
    return {"result": app.remote.exec_command(
        _connection_id(app, request), str(body.get("command") or ""),
        cwd=text(body, "cwd", "", 4096),
        timeout=body.get("timeout") if body.get("timeout") not in (None, "") else None,
    )}


@router.get("/api/remote/workspaces")
def list_remote_workspaces(app, request):
    """IDE workspaces mirrored from remote folders with sync status."""
    return {"workspaces": app.remote.list_remote_workspaces()}


@router.post("/api/remote/workspaces")
def open_remote_workspace(app, request):
    """Open a remote folder as an IDE workspace backed by a local mirror."""
    body = request.json
    connection_id = text(body, "connection_id", "", 64).strip()
    if not connection_id:
        raise BadRequestError("Choose a remote connection to open a folder from")
    exclude = body.get("exclude") if isinstance(body.get("exclude"), list) else None
    auto_sync = body.get("auto_sync") if "auto_sync" in body else None
    workspace = app.remote.open_workspace(
        connection_id, path=text(body, "path", "", 4096),
        name=text(body, "name", "", 80) or None,
        auto_sync=bool(auto_sync) if auto_sync is not None else None,
        exclude=exclude,
    )
    response = {"workspace": workspace}
    if bool(body.get("sync", True)):
        response["sync"] = app.remote.start_sync(
            workspace["id"], direction="pull", dry_run=False)
    return created(response)


@router.get("/api/remote/workspaces/{id}")
def read_remote_workspace(app, request):
    """One remote workspace's link, sync timestamps, conflicts and connection state."""
    return app.remote.workspace_status(str(request.params.get("id") or ""))


@router.put("/api/remote/workspaces/{id}")
def update_remote_workspace(app, request):
    """Change a remote workspace's auto-sync flag, extra excludes or display name."""
    return {"workspace": app.remote.update_workspace(
        str(request.params.get("id") or ""), request.json)}


@router.post("/api/remote/workspaces/{id}/sync")
def sync_remote_workspace(app, request):
    """Start a pull, push or two-way sync job for one remote workspace."""
    body = request.json
    direction = text(body, "direction", "both", 16).strip() or "both"
    conflict = text(body, "conflict", "", 16).strip() or None
    return accepted(app.remote.start_sync(
        str(request.params.get("id") or ""), direction=direction, conflict=conflict,
        prune=bool(body.get("prune", False)), dry_run=bool(body.get("dry_run", False))))


@router.post("/api/remote/workspaces/{id}/detach")
def detach_remote_workspace(app, request):
    """Disconnect a local mirror from its remote server while keeping the files."""
    return {"workspace": app.remote.detach_workspace(
        str(request.params.get("id") or ""))}
