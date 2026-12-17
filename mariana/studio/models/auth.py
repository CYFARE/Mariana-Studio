"""Direct sign-in for providers that sell monthly plans instead of API keys.

A provider is either an OAuth code flow (Claude, Google) or an RFC 8628 device
flow (Kimi).  Login sessions live in memory; resulting access and refresh
tokens live in ``agent-workspace/provider-auth.json`` with mode 0600.  Tokens
never leave this module through a public method: callers ask for an access
token and the API only reports ``signed_in``, the account label and expiry.

The flows are the same ones the official CLI tools use. Public client ids and
endpoints are embedded where the provider publishes them; the Google OAuth
client is supplied by the operator through ``MARIANA_GEMINI_CLIENT_ID`` and
``MARIANA_GEMINI_CLIENT_SECRET`` so no credential is committed. Refresh tokens
are treated as credentials and are the only values that must never be logged
or returned.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import platform
import secrets
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from ... import __version__ as MARIANA_VERSION
from ...workspace import provider_auth_path, read_json, write_json
from ..errors import BadRequestError, NotFoundError, UnavailableError, UpstreamError
from ..vault import SecretVault

REFRESH_MARGIN = 120.0       # refresh this long before the access token expires
SESSION_TTL = 15 * 60.0      # a login attempt older than this is abandoned
HTTP_TIMEOUT = 30.0
MAX_RESPONSE_BYTES = 200_000

# `endpoint_kind` is what the saved endpoint must use so the gateway routes
# requests through the right backend.  `base_url` is the API host, not the
# login host.
AUTH_PROVIDERS: dict[str, dict] = {
    "anthropic": {
        "id": "anthropic",
        "name": "Claude",
        "method": "Claude Pro or Max subscription",
        "flow": "oauth_code",
        "kind": "anthropic",
        "endpoint_kind": "anthropic",
        "base_url": "",
        "default_model": "claude-opus-5-5",
        "models": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
                   "claude-fable-5-2"],
        "authorize_url": "https://claude.ai/oauth/authorize",
        "token_url": "https://console.anthropic.com/v1/oauth/token",
        "client_id": "9d1c250a-e61b-44d9-88ed-5944d1962f5e",
        "redirect_uri": "https://console.anthropic.com/oauth/code/callback",
        "scope": "org:create_api_key user:profile user:inference",
        "token_encoding": "json",
        "extra_authorize": {"code": "true"},
        "note": "Sign in with the same account you use for Claude Code; no API key needed.",
    },
    "kimi": {
        "id": "kimi",
        "name": "Kimi",
        "method": "Kimi Code subscription",
        "flow": "device_code",
        "kind": "openai",
        "endpoint_kind": "openai",
        "base_url": "https://api.kimi.com/coding/v1",
        "default_model": "k3.1-pro",
        "models": ["k3.1-pro", "k3.1-pro-highspeed",
                   "kimi-for-coding", "kimi-for-coding-highspeed"],
        "device_url": "https://auth.kimi.com/api/oauth/device_authorization",
        "token_url": "https://auth.kimi.com/api/oauth/token",
        "client_id": "17e5f671-d194-4dfb-9706-5516cb48c098",
        "token_encoding": "form",
        "note": "Uses a device code; open the verification page and approve the login.",
    },
    "gemini": {
        "id": "gemini",
        "name": "Google Gemini",
        "method": "Gemini CLI / Google account",
        "flow": "oauth_code",
        "kind": "gemini",
        "endpoint_kind": "gemini",
        "base_url": "https://cloudcode-pa.googleapis.com",
        "default_model": "gemini-4-hydrogen",
        "models": ["gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen",
                   "gemini-3.8-flash"],
        "authorize_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token",
        "client_id_env": "MARIANA_GEMINI_CLIENT_ID",
        "client_secret_env": "MARIANA_GEMINI_CLIENT_SECRET",
        "redirect_uri": "https://codeassist.google.com/authcode",
        "scope": ("https://www.googleapis.com/auth/cloud-platform "
                  "https://www.googleapis.com/auth/userinfo.email "
                  "https://www.googleapis.com/auth/userinfo.profile"),
        "token_encoding": "form",
        "extra_authorize": {"access_type": "offline", "prompt": "consent"},
        "userinfo_url": "https://www.googleapis.com/oauth2/v2/userinfo",
        "note": ("Uses the Gemini CLI login when the operator sets "
                 "MARIANA_GEMINI_CLIENT_ID and MARIANA_GEMINI_CLIENT_SECRET."),
    },
}


def _clean(value, limit: int = 600) -> str:
    return str(value or "").replace("\n", " ").strip()[:limit]


def _timestamp(value) -> float:
    """A stored expiry timestamp, tolerant of a hand-edited credential file."""
    try:
        number = float(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _account(payload: dict) -> str:
    """A human label from a token response; never the token itself."""
    account = payload.get("account")
    if isinstance(account, dict):
        for key in ("email_address", "email", "name"):
            if account.get(key):
                return _clean(account[key], 200)
    if isinstance(account, str) and account.strip():
        return _clean(account, 200)
    organization = payload.get("organization")
    if isinstance(organization, dict) and organization.get("name"):
        return _clean(organization["name"], 200)
    return ""


def _error_message(status: int, payload: dict) -> str:
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        message = error.get("message") or error.get("error_description") or error.get("type")
    elif isinstance(error, str):
        message = payload.get("error_description") or error
    else:
        message = (payload or {}).get("message") if isinstance(payload, dict) else ""
    if not message:
        message = (payload or {}).get("error_description") if isinstance(payload, dict) else ""
    return _clean(message or f"HTTP {status}")


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)[:96]
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _credential_hint(spec: dict) -> str:
    """An actionable message when a provider's OAuth client is not configured."""
    names = [str(spec[key]) for key in ("client_id_env", "client_secret_env")
             if spec.get(key)]
    if names:
        return (f"{spec['name']} sign-in needs an OAuth client. Set "
                + " and ".join(names) + " before starting Studio, or use an API key "
                "endpoint instead.")
    return (f"{spec['name']} sign-in is not configured; use an API key endpoint "
            "instead.")


class ProviderAuth:
    """Owns login sessions and provider credentials; safe to share across threads."""

    def __init__(self, root: Path, providers: dict | None = None):
        self.root = Path(root).resolve()
        self.path = provider_auth_path(self.root)
        self.vault = SecretVault(self.root)
        self.providers = dict(providers or AUTH_PROVIDERS)
        self._lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._refresh_locks: dict[str, threading.Lock] = {}
        self._sessions: dict[str, dict] = {}

    # -- storage ---------------------------------------------------------
    def _document(self) -> dict:
        value = read_json(self.path, {})
        if isinstance(value, dict) and value:
            value = self.vault.unprotect(value)
        if not isinstance(value, dict):
            value = {}
        saved = value.get("providers")
        providers = {key: dict(item) for key, item in saved.items()
                     if isinstance(item, dict)} if isinstance(saved, dict) else {}
        return {"device_id": str(value.get("device_id") or ""), "providers": providers}

    def _write(self, document: dict) -> None:
        write_json(self.path, self.vault.protect(document))
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _credentials(self, provider_id: str) -> dict:
        with self._lock:
            return dict(self._document()["providers"].get(provider_id) or {})

    def _save_credentials(self, provider_id: str, credentials: dict) -> None:
        with self._lock:
            document = self._document()
            document["providers"][provider_id] = credentials
            self._write(document)

    def _drop_credentials(self, provider_id: str) -> None:
        with self._lock:
            document = self._document()
            if document["providers"].pop(provider_id, None) is not None:
                self._write(document)

    def _device_id(self) -> str:
        with self._lock:
            document = self._document()
            device_id = document["device_id"].strip()
            if not device_id:
                device_id = uuid.uuid4().hex
                document["device_id"] = device_id
                self._write(document)
            return device_id

    # -- public status ---------------------------------------------------
    def _spec(self, provider_id: str) -> dict:
        spec = self.providers.get(provider_id)
        if spec is None:
            raise NotFoundError(
                f"{provider_id or 'This provider'} does not support direct sign-in; "
                "save an endpoint with an API key instead."
            )
        resolved = dict(spec)
        for key in ("client_id", "client_secret"):
            env_name = str(resolved.get(f"{key}_env") or "").strip()
            if env_name:
                value = os.environ.get(env_name, "").strip()
                if value:
                    resolved[key] = value
        return resolved

    def _require_credentials(self, spec: dict) -> None:
        """Refuse a login when the operator has not supplied its OAuth client."""
        if not spec.get("client_id"):
            raise UnavailableError(_credential_hint(spec))
        if spec.get("client_secret_env") and not spec.get("client_secret"):
            raise UnavailableError(_credential_hint(spec))

    def status(self, provider_id: str) -> dict:
        spec = self._spec(provider_id)
        credentials = self._credentials(provider_id)
        expires_at = _timestamp(credentials.get("expires_at"))
        expired = bool(expires_at and expires_at <= time.time()
                       and not credentials.get("refresh_token"))
        configured = bool(spec.get("client_id")) and not (
            spec.get("client_secret_env") and not spec.get("client_secret"))
        return {
            "id": spec["id"],
            "name": spec["name"],
            "method": spec["method"],
            "flow": spec["flow"],
            "supported": True,
            "configured": configured,
            "reason": "" if configured else _credential_hint(spec),
            "signed_in": bool(credentials.get("access_token")) and not expired,
            "expired": expired,
            "account": _clean(credentials.get("account"), 200),
            "expires_at": expires_at,
            "kind": spec["kind"],
            "endpoint_kind": spec.get("endpoint_kind", spec["kind"]),
            "base_url": credentials.get("base_url") or spec.get("base_url", ""),
            "default_model": spec.get("default_model", ""),
            "models": list(spec.get("models") or []),
            "note": spec.get("note", ""),
        }

    def public(self) -> list[dict]:
        return [self.status(provider_id) for provider_id in self.providers]

    def signed_in(self, provider_id: str) -> bool:
        return bool(self.status(provider_id).get("signed_in"))

    # -- login sessions --------------------------------------------------
    def _clean_sessions(self) -> None:
        now = time.time()
        with self._session_lock:
            for session_id, session in list(self._sessions.items()):
                if session["expires_at"] <= now:
                    self._sessions.pop(session_id, None)

    def _session(self, provider_id: str, session_id: str) -> dict:
        self._clean_sessions()
        with self._session_lock:
            session = self._sessions.get(str(session_id or ""))
        if session is None or session["provider"] != provider_id:
            raise BadRequestError("This sign-in attempt expired; start sign-in again.")
        if session["expires_at"] <= time.time():
            with self._session_lock:
                self._sessions.pop(session["id"], None)
            raise BadRequestError("This sign-in attempt expired; start sign-in again.")
        return session

    def _store_session(self, provider_id: str, **fields) -> dict:
        session_id = secrets.token_urlsafe(24)
        session = {
            "id": session_id,
            "provider": provider_id,
            "created_at": time.time(),
            "expires_at": time.time() + SESSION_TTL,
            **fields,
        }
        with self._session_lock:
            for existing in list(self._sessions.values()):
                if existing["provider"] == provider_id:
                    self._sessions.pop(existing["id"], None)
            self._sessions[session_id] = session
        return session

    def _session_public(self, session: dict) -> dict:
        spec = self.providers[session["provider"]]
        if session["flow"] == "oauth_code":
            instructions = (
                f"Open the {spec['name']} sign-in page, approve access, then paste the "
                "authorization code shown by the provider."
            )
        else:
            instructions = (
                f"Open the verification page and enter the code below to approve the "
                f"{spec['name']} sign-in."
            )
        return {
            "session_id": session["id"],
            "provider": spec["id"],
            "provider_name": spec["name"],
            "flow": session["flow"],
            "auth_url": session.get("auth_url", ""),
            "user_code": session.get("user_code", ""),
            "verification_url": session.get("verification_url", ""),
            "instructions": instructions,
            "interval": session.get("interval", 0),
            "expires_in": max(0, int(session["expires_at"] - time.time())),
        }

    def start(self, provider_id: str) -> dict:
        spec = self._spec(provider_id)
        self._require_credentials(spec)
        self._clean_sessions()
        if spec["flow"] == "device_code":
            return self._start_device(spec)
        return self._start_code(spec)

    def _start_code(self, spec: dict) -> dict:
        verifier, challenge = _pkce()
        state = secrets.token_urlsafe(32)
        params = {
            "client_id": spec["client_id"],
            "response_type": "code",
            "redirect_uri": spec["redirect_uri"],
            "scope": spec["scope"],
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            **{key: str(value) for key, value in (spec.get("extra_authorize") or {}).items()},
        }
        auth_url = spec["authorize_url"] + "?" + urllib.parse.urlencode(params)
        session = self._store_session(
            spec["id"], flow="oauth_code", verifier=verifier, state=state,
            auth_url=auth_url,
        )
        return self._session_public(session)

    def _device_headers(self) -> dict:
        def ascii_value(value: str) -> str:
            return _clean(value.encode("ascii", errors="ignore").decode("ascii") or "unknown", 200)

        return {
            "X-Msh-Platform": "kimi_cli",
            "X-Msh-Version": MARIANA_VERSION,
            "X-Msh-Device-Name": ascii_value(platform.node() or socket.gethostname()),
            "X-Msh-Device-Model": ascii_value(platform.platform()),
            "X-Msh-Os-Version": ascii_value(platform.version()),
            "X-Msh-Device-Id": self._device_id(),
        }

    def _start_device(self, spec: dict) -> dict:
        status, payload = self._request(
            provider_id=spec["id"], method="POST", url=spec["device_url"],
            payload={"client_id": spec["client_id"]}, headers=self._device_headers(),
            form=True,
        )
        if status != 200:
            raise UpstreamError(
                f"{spec['name']} refused to start a device login: "
                f"{_error_message(status, payload)}")
        device_code = str(payload.get("device_code") or "")
        user_code = str(payload.get("user_code") or "")
        verification = str(payload.get("verification_uri_complete")
                           or payload.get("verification_uri") or "")
        if not device_code or not user_code or not verification:
            raise UpstreamError(
                f"{spec['name']} returned an incomplete device-login response; try again.")
        try:
            interval = max(1, int(payload.get("interval") or 5))
        except (TypeError, ValueError):
            interval = 5
        try:
            expires_in = max(60, int(payload.get("expires_in") or SESSION_TTL))
        except (TypeError, ValueError):
            expires_in = int(SESSION_TTL)
        session = self._store_session(
            spec["id"], flow="device_code", device_code=device_code,
            user_code=user_code, verification_url=verification,
            interval=interval, next_poll=time.time() + interval,
            expires_at=time.time() + min(expires_in, int(SESSION_TTL)),
        )
        return self._session_public(session)

    def complete(self, provider_id: str, session_id: str, code: str) -> dict:
        spec = self._spec(provider_id)
        self._require_credentials(spec)
        session = self._session(provider_id, session_id)
        if session["flow"] != "oauth_code":
            raise BadRequestError("This sign-in is waiting for approval; poll it instead.")
        raw = str(code or "").strip()
        returned_state = ""
        if "#" in raw:
            raw, returned_state = raw.split("#", 1)
        raw = raw.strip()
        if not raw:
            raise BadRequestError("Paste the authorization code from the sign-in page.")
        if returned_state and returned_state != session["state"]:
            raise BadRequestError(
                "The authorization code does not belong to this sign-in attempt; start again.")
        payload = {
            "grant_type": "authorization_code",
            "code": raw,
            "client_id": spec["client_id"],
            "redirect_uri": spec["redirect_uri"],
            "code_verifier": session["verifier"],
        }
        if spec["token_encoding"] == "form":
            if spec.get("client_secret"):
                payload["client_secret"] = spec["client_secret"]
        else:
            payload["state"] = session["state"]
        status, response = self._request(
            provider_id=spec["id"], method="POST", url=spec["token_url"],
            payload=payload, form=spec["token_encoding"] == "form",
        )
        if status != 200:
            if status in {400, 401, 403}:
                raise BadRequestError(
                    f"{spec['name']} did not accept the code: "
                    f"{_error_message(status, response)}")
            raise UpstreamError(
                f"{spec['name']} sign-in failed: {_error_message(status, response)}")
        credentials = self._tokens(spec, response)
        account = self._account_for(spec, credentials["access_token"])
        if account:
            credentials["account"] = account
        self._save_credentials(spec["id"], credentials)
        with self._session_lock:
            self._sessions.pop(session["id"], None)
        return self.status(spec["id"])

    def poll(self, provider_id: str, session_id: str) -> dict:
        spec = self._spec(provider_id)
        session = self._session(provider_id, session_id)
        if session["flow"] != "device_code":
            raise BadRequestError("This sign-in is waiting for a code; complete it instead.")
        now = time.time()
        if now < float(session.get("next_poll") or 0):
            return {
                "status": "pending",
                "message": f"Waiting for approval in {spec['name']}…",
                "retry_after": max(1, round(float(session["next_poll"]) - now)),
            }
        status, response = self._request(
            provider_id=spec["id"], method="POST", url=spec["token_url"],
            payload={
                "client_id": spec["client_id"],
                "device_code": session["device_code"],
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            headers=self._device_headers(), form=True,
        )
        error = str(response.get("error") or "")
        if status == 200 and response.get("access_token"):
            credentials = self._tokens(spec, response)
            account = self._account_for(spec, credentials["access_token"])
            if account:
                credentials["account"] = account
            self._save_credentials(spec["id"], credentials)
            with self._session_lock:
                self._sessions.pop(session["id"], None)
            return {"status": "complete", "provider": self.status(spec["id"])}
        if status in {400, 428, 429} and error in {"authorization_pending", "slow_down"}:
            interval = max(1, int(session.get("interval") or 5))
            if error == "slow_down":
                interval += 5
            session["interval"] = interval
            session["next_poll"] = time.time() + interval
            return {
                "status": "pending",
                "message": (f"{spec['name']} is still waiting for approval…"
                            if error == "authorization_pending" else "Waiting a little longer…"),
                "retry_after": interval,
            }
        if status == 200 and not response.get("access_token"):
            interval = max(1, int(session.get("interval") or 5))
            session["next_poll"] = time.time() + interval
            return {"status": "pending", "message": "Waiting for approval…",
                    "retry_after": interval}
        if error == "expired_token":
            with self._session_lock:
                self._sessions.pop(session["id"], None)
            raise BadRequestError("The device code expired; start sign-in again.")
        if error in {"access_denied", "authorization_denied"}:
            with self._session_lock:
                self._sessions.pop(session["id"], None)
            raise BadRequestError("The sign-in was denied on the provider's page.")
        raise UpstreamError(
            f"{spec['name']} sign-in failed: {_error_message(status, response)}")

    def logout(self, provider_id: str) -> dict:
        spec = self._spec(provider_id)
        self._drop_credentials(spec["id"])
        with self._session_lock:
            for session_id, session in list(self._sessions.items()):
                if session["provider"] == spec["id"]:
                    self._sessions.pop(session_id, None)
        return self.status(spec["id"])

    # -- tokens ----------------------------------------------------------
    def _tokens(self, spec: dict, payload: dict, previous: dict | None = None) -> dict:
        access = str(payload.get("access_token") or "")
        if not access:
            raise UpstreamError(f"{spec['name']} returned no access token; try signing in again.")
        previous = previous or {}
        try:
            expires_in = float(payload.get("expires_in") or 0)
        except (TypeError, ValueError):
            expires_in = 0.0
        credentials = {
            "provider": spec["id"],
            "access_token": access,
            "refresh_token": str(payload.get("refresh_token")
                                 or previous.get("refresh_token") or ""),
            "token_type": str(payload.get("token_type") or "Bearer"),
            "scope": str(payload.get("scope") or previous.get("scope") or spec.get("scope", "")),
            "expires_at": (time.time() + expires_in) if expires_in else 0.0,
            "expires_in": expires_in,
            "obtained_at": time.time(),
            "account": _account(payload) or str(previous.get("account") or ""),
            "base_url": spec.get("base_url", ""),
        }
        for key in ("project", "tier"):
            if previous.get(key):
                credentials[key] = previous[key]
        return credentials

    def _account_for(self, spec: dict, access_token: str) -> str:
        url = spec.get("userinfo_url")
        if not url:
            return ""
        status, payload = self._request(
            provider_id=spec["id"], method="GET", url=url,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if status == 200:
            return _clean(payload.get("email") or payload.get("name"), 200)
        return ""

    def access_token(self, provider_id: str, force: bool = False) -> str:
        spec = self._spec(provider_id)
        credentials = self._credentials(provider_id)
        if not credentials.get("access_token"):
            raise UnavailableError(
                f"Sign in to {spec['name']} in Models → Add provider, or save an endpoint "
                "with an API key.")
        expires_at = _timestamp(credentials.get("expires_at"))
        if not force and (not expires_at or expires_at - time.time() > REFRESH_MARGIN):
            return credentials["access_token"]
        if not credentials.get("refresh_token"):
            if expires_at and time.time() < expires_at:
                return credentials["access_token"]
            raise UnavailableError(
                f"The {spec['name']} sign-in expired; sign in again in Models → Add provider.")
        with self._lock:
            refresh_lock = self._refresh_locks.setdefault(provider_id, threading.Lock())
        with refresh_lock:
            credentials = self._credentials(provider_id)
            expires_at = _timestamp(credentials.get("expires_at"))
            if not force and (not expires_at or expires_at - time.time() > REFRESH_MARGIN):
                return credentials["access_token"]
            if not credentials.get("refresh_token"):
                if expires_at and time.time() < expires_at:
                    return credentials["access_token"]
                raise UnavailableError(
                    f"The {spec['name']} sign-in expired; sign in again in Models → Add provider.")
            refreshed = self._refresh(spec, credentials)
            merged = {**credentials, **refreshed, "provider": spec["id"]}
            self._save_credentials(spec["id"], merged)
            return merged["access_token"]

    def _refresh(self, spec: dict, credentials: dict) -> dict:
        self._require_credentials(spec)
        if spec["token_encoding"] == "form":
            payload = {
                "grant_type": "refresh_token",
                "refresh_token": credentials["refresh_token"],
                "client_id": spec["client_id"],
            }
            if spec.get("client_secret"):
                payload["client_secret"] = spec["client_secret"]
        else:
            payload = {
                "grant_type": "refresh_token",
                "refresh_token": credentials["refresh_token"],
                "client_id": spec["client_id"],
                "scope": credentials.get("scope") or spec.get("scope", ""),
            }
        status, response = self._request(
            provider_id=spec["id"], method="POST", url=spec["token_url"],
            payload=payload, form=spec["token_encoding"] == "form",
            headers=self._device_headers() if spec["flow"] == "device_code" else None,
        )
        if status == 200:
            return self._tokens(spec, response, credentials)
        if status in {400, 401, 403}:
            self._drop_credentials(spec["id"])
            raise UnavailableError(
                f"The {spec['name']} sign-in was revoked or expired; sign in again in "
                "Models → Add provider.")
        raise UpstreamError(
            f"Could not refresh the {spec['name']} sign-in: "
            f"{_error_message(status, response)}")

    def metadata(self, provider_id: str, key: str, default=None):
        return self._credentials(provider_id).get(key, default) if key else default

    def set_metadata(self, provider_id: str, **values) -> None:
        credentials = self._credentials(provider_id)
        if not credentials.get("access_token"):
            return
        for key, value in values.items():
            if value not in (None, ""):
                credentials[key] = value
        self._save_credentials(provider_id, credentials)

    # -- HTTP ------------------------------------------------------------
    def _request(self, provider_id: str, method: str, url: str, payload: dict | None = None,
                 headers: dict | None = None, form: bool = False) -> tuple[int, dict]:
        body = None
        request_headers = {
            "Accept": "application/json",
            "User-Agent": f"Mariana-Studio/{MARIANA_VERSION}",
            **(headers or {}),
        }
        if payload is not None:
            if form:
                body = urllib.parse.urlencode(payload).encode("utf-8")
                request_headers.setdefault(
                    "Content-Type", "application/x-www-form-urlencoded")
            else:
                body = json.dumps(payload).encode("utf-8")
                request_headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(
            url, data=body, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                status = int(response.status)
                raw = response.read(MAX_RESPONSE_BYTES)
        except urllib.error.HTTPError as error:
            status = int(error.code)
            try:
                raw = error.read(MAX_RESPONSE_BYTES)
            except OSError:
                raw = b""
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            name = self.providers.get(provider_id, {}).get("name", "The provider")
            raise UnavailableError(
                f"Cannot reach {name} sign-in; check the network connection.") from error
        try:
            value = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            value = {"error_description": raw.decode("utf-8", errors="replace")[:600]}
        if not isinstance(value, dict):
            value = {"value": value}
        return status, value

    def close(self) -> None:
        with self._session_lock:
            self._sessions.clear()
