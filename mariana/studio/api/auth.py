"""Authentication routes: status, sign-in, sign-out and account management."""

from __future__ import annotations

from ..auth import AuthService
from ..errors import BadRequestError, ForbiddenError
from ..http import Response, Router, created
from ..validation import text

router = Router()


def _service(app) -> AuthService:
    return app.auth


def _token(request) -> str:
    return AuthService.token_from(request.headers)


def _body_user(body: dict) -> tuple[str, str, str]:
    return (
        text(body, "username", "", 64),
        str(body.get("password") or ""),
        text(body, "display_name", "", 120),
    )


def _require_admin(app, request) -> dict | None:
    """An administrator, or the local owner while access control is off."""
    service = _service(app)
    if not service.enabled:
        return None
    user, denial = service.inspect(_token(request), "/api/auth/users", request.method)
    if denial or not user or user.get("role") != "admin":
        raise ForbiddenError(
            "Only an administrator can manage accounts. Sign in with an administrator account.",
            code="admin_required")
    return user


def _cookie_security(request) -> dict:
    """Mark a session cookie Secure when a TLS reverse proxy forwarded the request."""
    proto = request.header("X-Forwarded-Proto").split(",", 1)[0].strip().lower()
    if not proto:
        forwarded = request.header("Forwarded").lower()
        if "proto=https" in forwarded:
            proto = "https"
    return {"secure": proto == "https"}


def _signed_in(request, app):
    service = _service(app)
    token = _token(request)
    user = service.verify(token)
    if service.enabled and user is None:
        raise ForbiddenError("Sign in before changing this account", code="unauthorized")
    return token, user


@router.get("/api/auth/status")
def read_status(app, request):
    """Whether access control is on, whether accounts exist and who is signed in."""
    service = _service(app)
    status = service.status(_token(request))
    status["has_users"] = bool(service.users())
    return {"auth": status}


@router.post("/api/auth/login")
def login(app, request):
    """Sign in with a local account; the session travels in an HttpOnly cookie."""
    body = request.json
    username, password, _ = _body_user(body)
    service = _service(app)
    if not service.enabled:
        raise BadRequestError(
            "Access control is off; enable it in Settings before signing in")
    token, user = service.authenticate(username, password)
    return Response.json(
        {"auth": service.status(token), "user": user},
        headers={"Set-Cookie": service.cookie(token, **_cookie_security(request)),
                 "Cache-Control": "no-store"})


@router.post("/api/auth/logout")
def logout(app, request):
    """End the current session and clear its cookie."""
    _service(app).logout(_token(request))
    return Response.json(
        {"signed_out": True},
        headers={"Set-Cookie": AuthService.clear_cookie(), "Cache-Control": "no-store"})


@router.post("/api/auth/lock")
def lock(app, request):
    """Lock this session without stopping runs, jobs or streams."""
    return Response.json(
        {"auth": _service(app).lock(_token(request))},
        headers={"Cache-Control": "no-store"})


@router.post("/api/auth/unlock")
def unlock(app, request):
    """Verify the account password and remove the session lock."""
    body = request.json
    return Response.json(
        {"auth": _service(app).unlock(_token(request), str(body.get("password") or ""))},
        headers={"Cache-Control": "no-store"})


@router.get("/api/auth/users")
def list_users(app, request):
    """Every local account, without hashes or salts."""
    _require_admin(app, request)
    return {"users": _service(app).users()}


@router.post("/api/auth/users")
def create_user(app, request):
    """Add a local account with a role."""
    _require_admin(app, request)
    body = request.json
    username, password, display_name = _body_user(body)
    user = _service(app).create_user(
        username, password, text(body, "role", "operator", 20) or "operator", display_name)
    return created({"user": user})


@router.patch("/api/auth/users/{user_id}")
def update_user(app, request):
    """Change an account's display name, role, password or disabled flag."""
    _require_admin(app, request)
    return {"user": _service(app).update_user(request.params["user_id"], request.json)}


@router.delete("/api/auth/users/{user_id}")
def delete_user(app, request):
    """Remove an account, keeping at least one administrator."""
    _require_admin(app, request)
    return _service(app).delete_user(request.params["user_id"])


@router.post("/api/auth/password")
def change_password(app, request):
    """Change the signed-in account's own password."""
    service = _service(app)
    token, user = _signed_in(request, app)
    if not user:
        raise BadRequestError(
            "Enable access control and sign in before changing an account password")
    body = request.json
    if not service.check_password(user["id"], str(body.get("current_password") or "")):
        raise ForbiddenError("The current password is incorrect")
    updated = service.update_user(user["id"], {"password": str(body.get("password") or "")})
    service.logout(token)
    return Response.json(
        {"user": updated},
        headers={"Set-Cookie": AuthService.clear_cookie(), "Cache-Control": "no-store"})
