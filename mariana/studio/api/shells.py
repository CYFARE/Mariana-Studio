"""Persistent interactive shell routes for the IDE/Studio panels."""

from __future__ import annotations

from ..errors import BadRequestError, UnavailableError
from ..http import Router, created
from ..validation import number, text

router = Router()


def _require_shell(app) -> None:
    if not app.ide.shell_enabled or not app.ide.os_access:
        raise UnavailableError(
            "Persistent shells are disabled. Enable OS/shell access on the server "
            "(MARIANA_AGENT_ALLOW_SHELL=1 or allow_os_access) before opening one"
        )


def _owner(request, body: dict | None = None) -> str:
    value = (body or {}).get("owner") if isinstance(body, dict) else None
    owner = str(value or request.arg("owner") or "").strip()
    if not owner:
        raise BadRequestError("An owner (workspace or chat id) is required")
    return owner


@router.get("/api/shells")
def list_shells(app, request):
    """List bounded live shell sessions, optionally for one owner."""
    return app.shells.list(request.arg("owner") or None)


@router.post("/api/shells")
def open_shell(app, request):
    """Open one interactive shell rooted at a Studio workspace."""
    _require_shell(app)
    body = request.json
    owner = _owner(request, body)
    workspace_id = text(body, "workspace_id", "", 64).strip()
    if not workspace_id:
        raise BadRequestError("workspace_id is required to open a shell")
    workspace = app.ide.workspace_path(workspace_id)
    summary = app.shells.open(
        owner,
        workspace=workspace,
        command=str(body.get("command") or "")[:4_000],
        label=str(body.get("label") or "")[:120],
        cwd=str(body.get("cwd") or "") or None,
        extra_env=body.get("env") if isinstance(body.get("env"), dict) else None,
        shell=str(body.get("shell") or "") or None,
    )
    return created({"session": summary})


@router.post("/api/shells/{id}/send")
def send_shell(app, request):
    """Write text or special keys to one live shell session."""
    _require_shell(app)
    body = request.json
    owner = _owner(request, body)
    keys = body.get("keys") if isinstance(body.get("keys"), list) else None
    if "enter" not in body or body.get("enter") is None:
        enter = None
    elif isinstance(body.get("enter"), bool):
        enter = body.get("enter")
    else:
        enter = str(body.get("enter")).strip().lower() in {"1", "true", "yes", "on"}
    return app.shells.send(
        owner, request.params["id"], str(body.get("text") or ""),
        enter=enter, keys=keys,
    )


@router.get("/api/shells/{id}/read")
def read_shell(app, request):
    """Read output from a live shell session, optionally waiting for new output."""
    owner = _owner(request)
    wait = number({"wait": request.arg("wait", "0")}, "wait", 0.0, 0.0, 30.0, float)
    cursor = request.arg("cursor")
    return app.shells.read(
        owner,
        request.params["id"],
        cursor=int(cursor) if cursor not in (None, "") and cursor.lstrip("-").isdigit()
        else None,
        limit=request.int_arg("limit", 20_000, 1, 100_000),
        wait=wait,
    )


@router.delete("/api/shells/{id}")
def close_shell(app, request):
    """Terminate one shell session and its process group."""
    owner = _owner(request)
    return app.shells.close_session(owner, request.params["id"])
