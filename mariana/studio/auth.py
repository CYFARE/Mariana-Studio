"""User access control for Studio: a local sign-in gate and account management.

Studio is a local application, so authentication is opt-in.  When the unified
settings document enables ``access_control`` the HTTP layer requires a session
for every route except the handful a login screen needs.  An enabled
``admin``/``admin`` account is created whenever no administrator exists, so an
exposed server is never left without a way in.

Only account management and Studio settings are restricted to administrators;
every signed-in account can use the rest of Studio.  Passwords are hashed with
PBKDF2-HMAC-SHA256 and a per-user salt; sessions are random tokens whose
SHA-256 digest is the only thing kept on disk.  The API never returns a hash,
a salt or a password.

Sessions never expire on their own.  Studio is an R&D workstation, so a long
debugging or training session must not be interrupted by a timeout.  The user
locks the screen explicitly instead; a locked session keeps its running jobs
and streams alive while the HTTP layer refuses every request that could interact
with Studio until the account password unlocks it.  Only an explicit logout,
a disabled account or a password change ends a session.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from pathlib import Path

from ..workspace import ensure_workspace, read_json, write_json
from .errors import BadRequestError, ConflictError, ForbiddenError, NotFoundError
from .validation import token_digest as _token_key

PBKDF2_ITERATIONS = 210_000
MIN_PASSWORD = 1
MAX_PASSWORD = 1_000
MAX_USERS = 50
ROLES = ("admin", "operator", "viewer")
DEFAULT_USERNAME = "admin"
DEFAULT_PASSWORD = "admin"
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,31}")
SESSION_COOKIE = "mariana_session"
# The cookie keeps the session across browser restarts.  There is no server-side
# expiry; the Max-Age is only the browser's storage horizon (ten years).
SESSION_MAX_AGE = 315_360_000
UNLOCK_MAX_FAILURES = 5
UNLOCK_COOLDOWN = 15.0
_DUMMY_SALT = b"mariana-auth-dummy"
# These routes stay reachable while a session is locked: status paints the lock
# screen, unlock verifies the password, logout deliberately ends the session.
LOCK_PATHS = frozenset({
    "/api/auth/status", "/api/auth/unlock", "/api/auth/logout",
})
# The sign-in handshake is the only API surface that is public while access
# control is enabled.  Every other auth route still passes through the gate.
PUBLIC_PATHS = frozenset({
    "/api/health", "/api/auth/status", "/api/auth/login",
    "/api/auth/logout", "/api/auth/unlock",
})
READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Routes whose effect is administrative rather than operational.  These stay
# admin-only so a non-administrator cannot change accounts or turn the sign-in
# gate off; all workspace features remain available to every signed-in user.
ADMIN_PREFIXES = (
    "/api/auth/users",
    "/api/settings",
)


def _normalise_username(value) -> str:
    name = str(value or "").strip().lower()
    if not USERNAME.fullmatch(name):
        raise BadRequestError(
            "Usernames use lowercase letters, digits, dots, dashes and underscores, "
            "up to 32 characters")
    return name


def _check_password(value) -> str:
    password = str(value or "")
    if len(password) < MIN_PASSWORD:
        raise BadRequestError("Passwords cannot be empty")
    if len(password) > MAX_PASSWORD:
        raise BadRequestError(f"Passwords are limited to {MAX_PASSWORD} characters")
    return password


def _hash_password(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


class AuthService:
    """Accounts, sessions and the optional request gate for one Studio process."""

    def __init__(self, root: Path, settings=None, clock=time.time):
        self.root = Path(root).resolve()
        self.path = ensure_workspace(self.root) / "auth" / "users.json"
        self.sessions_path = self.path.parent / "sessions.json"
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: dict[str, dict] = {}
        self._load_sessions()
        if self.enabled:
            self.ensure_default()

    # -- configuration ----------------------------------------------------
    def policy(self) -> dict:
        try:
            value = self._settings().get("access_control") or {}
        except Exception:  # noqa: BLE001 - a broken settings read keeps the safe default
            value = {}
        return {"enabled": bool(value.get("enabled"))}

    @property
    def enabled(self) -> bool:
        return self.policy()["enabled"]

    def _load(self) -> list[dict]:
        stored = read_json(self.path, {})
        users = stored.get("users") if isinstance(stored, dict) else None
        if not isinstance(users, list):
            return []
        clean = []
        for user in users:
            if not isinstance(user, dict):
                continue
            name = str(user.get("username") or "")
            if not name or not user.get("password_hash") or not user.get("salt"):
                continue
            clean.append(user)
        return clean

    def _save(self, users: list[dict]) -> None:
        write_json(self.path, {"version": 1, "users": users})
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _load_sessions(self) -> None:
        """Restore session digests saved by an earlier Studio process.

        Only the SHA-256 digest of a token is stored, so the file cannot be used
        to impersonate a browser.  Entries whose account vanished or was
        disabled are dropped on load.
        """
        if not self.enabled:
            return
        stored = read_json(self.sessions_path, {})
        entries = stored.get("sessions") if isinstance(stored, dict) else None
        if not isinstance(entries, list):
            return
        users = self._load()
        live = {str(user.get("id")): user for user in users
                if not user.get("disabled")}
        sessions = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            key = str(entry.get("key") or "")
            user_id = str(entry.get("user_id") or "")
            if len(key) != 64 or user_id not in live:
                continue
            sessions[key] = {
                "user": dict(live[user_id]),
                "created": float(entry.get("created") or self._clock()),
                "locked": bool(entry.get("locked")),
                "unlock_failures": 0,
                "unlock_after": 0.0,
            }
        with self._lock:
            self._sessions = sessions

    def _save_sessions(self) -> None:
        with self._lock:
            entries = [{
                "key": key, "user_id": session.get("user", {}).get("id"),
                "created": session.get("created"),
                "locked": bool(session.get("locked")),
            } for key, session in self._sessions.items()]
        write_json(self.sessions_path, {"version": 1, "sessions": entries})
        try:
            os.chmod(self.sessions_path, 0o600)
        except OSError:
            pass

    def configured(self) -> bool:
        with self._lock:
            return bool(self._load())

    def _public(self, user: dict) -> dict:
        return {
            "id": user.get("id"),
            "username": user.get("username"),
            "display_name": user.get("display_name") or user.get("username"),
            "role": user.get("role") if user.get("role") in ROLES else "viewer",
            "disabled": bool(user.get("disabled")),
            "created_at": user.get("created_at"),
            "last_login": user.get("last_login"),
        }

    def users(self) -> list[dict]:
        with self._lock:
            return [self._public(user) for user in self._load()]

    def _find(self, users: list[dict], username: str) -> dict | None:
        wanted = str(username or "").strip().lower()
        return next((user for user in users if user.get("username") == wanted), None)

    # -- accounts ---------------------------------------------------------
    def ensure_default(self) -> dict | None:
        """Make sure an enabled administrator account exists.

        Called when sign-in is enabled and whenever the account list is read
        without an administrator, so a locked-out or freshly enabled Studio
        always has a way in.  An existing account named ``admin`` is promoted
        and re-enabled rather than duplicated; otherwise the default
        ``admin``/``admin`` account is created.
        """
        if not self.enabled:
            return None
        with self._lock:
            users = self._load()
            if any(item.get("role") == "admin" and not item.get("disabled")
                   for item in users):
                return None
            existing = self._find(users, DEFAULT_USERNAME)
            if existing is not None:
                existing["role"] = "admin"
                existing["disabled"] = False
                self._save(users)
                return self._public(existing)
            salt = os.urandom(16)
            user = {
                "id": secrets.token_hex(8),
                "username": DEFAULT_USERNAME,
                "display_name": "Administrator",
                "role": "admin",
                "salt": base64.b64encode(salt).decode("ascii"),
                "password_hash": base64.b64encode(
                    _hash_password(DEFAULT_PASSWORD, salt, PBKDF2_ITERATIONS)).decode("ascii"),
                "iterations": PBKDF2_ITERATIONS,
                "created_at": time.time(),
                "last_login": None,
                "disabled": False,
            }
            users.append(user)
            self._save(users)
            return self._public(user)

    def create_user(self, username, password, role: str = "operator",
                    display_name: str = "") -> dict:
        name = _normalise_username(username)
        secret = _check_password(password)
        role = str(role or "operator").strip().lower()
        if role not in ROLES:
            raise BadRequestError("role must be admin, operator or viewer")
        with self._lock:
            users = self._load()
            if len(users) >= MAX_USERS:
                raise BadRequestError(f"Studio supports at most {MAX_USERS} accounts")
            if self._find(users, name):
                raise ConflictError("That username already exists; choose another one")
            salt = os.urandom(16)
            user = {
                "id": secrets.token_hex(8),
                "username": name,
                "display_name": str(display_name or "").strip()[:120] or name,
                "role": role,
                "salt": base64.b64encode(salt).decode("ascii"),
                "password_hash": base64.b64encode(
                    _hash_password(secret, salt, PBKDF2_ITERATIONS)).decode("ascii"),
                "iterations": PBKDF2_ITERATIONS,
                "created_at": time.time(),
                "last_login": None,
                "disabled": False,
            }
            users.append(user)
            self._save(users)
            return self._public(user)

    def update_user(self, user_id: str, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise BadRequestError("User changes must be an object")
        unknown = set(patch) - {"display_name", "role", "disabled", "password"}
        if unknown:
            raise BadRequestError(
                "User changes have unknown keys: " + ", ".join(sorted(unknown)))
        with self._lock:
            users = self._load()
            user = next((item for item in users if item.get("id") == user_id), None)
            if user is None:
                raise NotFoundError("That account no longer exists; refresh the list")
            if "role" in patch:
                role = str(patch.get("role") or "").strip().lower()
                if role not in ROLES:
                    raise BadRequestError("role must be admin, operator or viewer")
                user["role"] = role
            if "disabled" in patch:
                user["disabled"] = bool(patch.get("disabled"))
            if "display_name" in patch:
                user["display_name"] = (str(patch.get("display_name") or "").strip()[:120]
                                        or user.get("username"))
            if patch.get("password"):
                secret = _check_password(patch["password"])
                salt = os.urandom(16)
                user["salt"] = base64.b64encode(salt).decode("ascii")
                user["password_hash"] = base64.b64encode(
                    _hash_password(secret, salt, PBKDF2_ITERATIONS)).decode("ascii")
                user["iterations"] = PBKDF2_ITERATIONS
                self._drop_user_sessions(user["id"])
            self._save(users)
            return self._public(user)

    def delete_user(self, user_id: str) -> dict:
        with self._lock:
            users = self._load()
            user = next((item for item in users if item.get("id") == user_id), None)
            if user is None:
                raise NotFoundError("That account no longer exists; refresh the list")
            users = [item for item in users if item.get("id") != user_id]
            self._save(users)
            self._drop_user_sessions(user_id)
            return {"deleted": True, "id": user_id}

    def _drop_user_sessions(self, user_id: str) -> None:
        expired = [key for key, session in self._sessions.items()
                   if session.get("user", {}).get("id") == user_id]
        for key in expired:
            self._sessions.pop(key, None)
        if expired:
            # Persist the removal: a password change or disabled account must not
            # come back as a live session after the next Studio restart.
            self._save_sessions()

    # -- login and sessions ----------------------------------------------
    def authenticate(self, username, password) -> tuple[str, dict]:
        """Check a password and return ``(token, public user)`` or raise."""
        name = str(username or "").strip().lower()
        secret = str(password or "")
        with self._lock:
            if self.enabled:
                self.ensure_default()
            users = self._load()
            user = self._find(users, name)
            salt = expected = b""
            iterations = PBKDF2_ITERATIONS
            if user is not None and not user.get("disabled"):
                try:
                    salt = base64.b64decode(user.get("salt") or "")
                    expected = base64.b64decode(user.get("password_hash") or "")
                    iterations = int(user.get("iterations") or PBKDF2_ITERATIONS)
                except (ValueError, TypeError):
                    salt = expected = b""
                    iterations = PBKDF2_ITERATIONS
            ok = False
            if salt and expected and iterations > 0:
                actual = _hash_password(secret, salt, iterations)
                ok = hmac.compare_digest(actual, expected)
            else:
                # Equalise the cost of unknown, disabled and malformed accounts so
                # response timing does not reveal whether a username exists.
                _hash_password(secret, _DUMMY_SALT, PBKDF2_ITERATIONS)
            if not ok:
                # The message is deliberately identical for an unknown account,
                # a disabled account and a wrong password.
                raise ForbiddenError("The username or password is incorrect")
            user["last_login"] = time.time()
            self._save(users)
            token = secrets.token_urlsafe(32)
            self._sessions[_token_key(token)] = {
                "user": dict(user),
                "created": self._clock(),
                "locked": False,
                "unlock_failures": 0,
                "unlock_after": 0.0,
            }
            self._save_sessions()
            return token, self._public(user)

    def verify(self, token: str | None) -> dict | None:
        """The public user for a live session token, or ``None``.

        There is deliberately no time-based expiry: only logout, a disabled
        account, a password change or deletion ends a session.
        """
        if not token:
            return None
        key = _token_key(token)
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                return None
            user = session.get("user") or {}
            disabled = bool(user.get("disabled"))
            if disabled:
                self._sessions.pop(key, None)
        if disabled:
            self._save_sessions()
            return None
        # A role or display-name change applies to live sessions too.  The users
        # file is read outside the lock; only the session removal takes it.
        current = next((item for item in self._load()
                        if item.get("id") == user.get("id")), None)
        if current is None or current.get("disabled"):
            with self._lock:
                self._sessions.pop(key, None)
            self._save_sessions()
            return None
        return self._public(current)

    def check_password(self, user_id: str, password: str) -> bool:
        """Verify one account's password without creating a session."""
        with self._lock:
            user = next((item for item in self._load() if item.get("id") == user_id), None)
            if user is None or user.get("disabled"):
                return False
            try:
                salt = base64.b64decode(user.get("salt") or "")
                expected = base64.b64decode(user.get("password_hash") or "")
                iterations = int(user.get("iterations") or PBKDF2_ITERATIONS)
            except (ValueError, TypeError):
                return False
            if not salt or not expected:
                return False
            actual = _hash_password(str(password or ""), salt, iterations)
            return hmac.compare_digest(actual, expected)

    def logout(self, token: str | None) -> None:
        if token:
            with self._lock:
                removed = self._sessions.pop(_token_key(token), None)
            if removed is not None:
                self._save_sessions()

    def lock(self, token: str | None) -> dict:
        """Lock one live session without disturbing its runs or streams."""
        if not self.enabled:
            raise ForbiddenError(
                "Enable access control in Settings → Access before locking Studio")
        if not token:
            raise ForbiddenError("Sign in before locking Studio")
        key = _token_key(token)
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                raise ForbiddenError("This session has ended; sign in again")
            session["locked"] = True
            session["unlock_failures"] = 0
            session["unlock_after"] = 0.0
        self._save_sessions()
        return self.status(token)

    def unlock(self, token: str | None, password: str) -> dict:
        """Verify the signed-in account's password and clear the session lock."""
        if not token:
            raise ForbiddenError("Sign in before unlocking Studio")
        key = _token_key(token)
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                raise ForbiddenError("This session has ended; sign in again")
            if not session.get("locked"):
                return self.status(token)
            now = self._clock()
            if float(session.get("unlock_after") or 0) > now:
                wait = max(1, int(float(session["unlock_after"]) - now))
                raise ForbiddenError(
                    f"Too many unlock attempts. Wait {wait} second(s) and try again.")
            user = session.get("user") or {}
            user_id = str(user.get("id") or "")
        if not self.check_password(user_id, password):
            with self._lock:
                session = self._sessions.get(key)
                if session is not None:
                    failures = int(session.get("unlock_failures") or 0) + 1
                    session["unlock_failures"] = failures
                    if failures >= UNLOCK_MAX_FAILURES:
                        session["unlock_after"] = self._clock() + UNLOCK_COOLDOWN
                        session["unlock_failures"] = 0
            self._save_sessions()
            raise ForbiddenError("The password is incorrect")
        with self._lock:
            session = self._sessions.get(key)
            if session is not None:
                session["locked"] = False
                session["unlock_failures"] = 0
                session["unlock_after"] = 0.0
        self._save_sessions()
        return self.status(token)

    def locked(self, token: str | None) -> bool:
        if not token:
            return False
        with self._lock:
            session = self._sessions.get(_token_key(token))
            return bool(session and session.get("locked"))

    def status(self, token: str | None) -> dict:
        if self.enabled:
            self.ensure_default()
        configured = self.configured()
        policy = self.policy()
        user = self.verify(token) if configured else None
        role = (user or {}).get("role") or ""
        locked = self.locked(token) if user else False
        return {
            "enabled": policy["enabled"],
            "configured": configured,
            "authenticated": bool(user) or not policy["enabled"],
            "locked": locked,
            "user": user,
            "role": role,
            "can_write": ((not policy["enabled"]) or bool(user)) and not locked,
            "can_admin": ((not policy["enabled"]) or role == "admin") and not locked,
        }

    # -- request policy ---------------------------------------------------
    def is_public(self, path: str, method: str) -> bool:
        """Routes the sign-in, lock screen, health probe and remote approval links need."""
        if path in PUBLIC_PATHS:
            return True
        # A remote approval link carries its own random, single-use token; the
        # link is useless without it and must work from a phone with no session.
        return (path.startswith("/api/approvals/remote/")
                and method in {"GET", "POST"})

    def inspect(self, token: str | None, path: str, method: str) -> tuple[dict | None, str]:
        """Classify a request as ``(user, denial)``.

        ``denial`` is ``""`` when allowed, otherwise ``login`` (no session) or
        ``admin`` (a non-administrator tried to change accounts or settings).
        Every signed-in account may use the workspaces.
        """
        policy = self.policy()
        if not policy["enabled"]:
            return None, ""
        user = self.verify(token)
        if user is None:
            return None, "login"
        if self.locked(token) and path not in LOCK_PATHS:
            return user, "locked"
        role = user.get("role") or "viewer"
        if any(path.startswith(prefix) for prefix in ADMIN_PREFIXES) \
                and method not in READ_METHODS and role != "admin":
            return user, "admin"
        if path.startswith("/api/auth/users") and role != "admin":
            return user, "admin"
        return user, ""

    def cookie(self, token: str, secure: bool = False) -> str:
        parts = [
            f"{SESSION_COOKIE}={token}", "Path=/", "HttpOnly", "SameSite=Strict",
            f"Max-Age={SESSION_MAX_AGE}",
        ]
        if secure:
            parts.append("Secure")
        return "; ".join(parts)

    @staticmethod
    def clear_cookie() -> str:
        return f"{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"

    @staticmethod
    def token_from(headers, query_token: str = "") -> str:
        """Read the session token from the cookie or an Authorization header."""
        if query_token:
            return query_token
        header = ""
        getter = getattr(headers, "get", None)
        if getter is not None:
            header = getter("Cookie") or ""
            if not header and isinstance(headers, dict):
                header = next((value for key, value in headers.items()
                               if key.lower() == "cookie"), "") or ""
        for part in str(header).split(";"):
            name, _, value = part.strip().partition("=")
            if name == SESSION_COOKIE and value:
                return value.strip()
        authorization = ""
        if getter is not None:
            authorization = getter("Authorization") or ""
            if not authorization and isinstance(headers, dict):
                authorization = next((value for key, value in headers.items()
                                      if key.lower() == "authorization"), "") or ""
        if authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return ""

    def close(self) -> None:
        with self._lock:
            self._sessions.clear()
