"""Provider sign-in: OAuth code exchange, device polling, refresh and gateway use."""

from __future__ import annotations

import json
import os
import time
import urllib.parse

import pytest

from mariana.studio.errors import BadRequestError, NotFoundError, UnavailableError
from mariana.studio.models import ModelGateway
from mariana.studio.models.auth import AUTH_PROVIDERS, ProviderAuth
from tests.helpers import mock_provider, serving

OFFLINE = {"discover_local": False}


def test_sign_in_providers_use_current_model_lineups():
    from mariana.studio.models.backends import gemini

    assert AUTH_PROVIDERS["kimi"]["default_model"] == "k3.1-pro"
    assert "k3.1-pro" in AUTH_PROVIDERS["kimi"]["models"]
    assert AUTH_PROVIDERS["gemini"]["default_model"] == "gemini-4-hydrogen"
    assert AUTH_PROVIDERS["gemini"]["models"] == [model["id"] for model in gemini.MODELS]


def registry(base: str) -> dict:
    """The production shapes with every network endpoint pointed at one mock."""
    return {
        "claude": {
            "id": "claude", "name": "Claude", "method": "Claude subscription",
            "flow": "oauth_code", "kind": "anthropic", "endpoint_kind": "anthropic",
            "base_url": "", "default_model": "claude-test", "models": ["claude-test"],
            "authorize_url": base + "/authorize",
            "token_url": base + "/token",
            "client_id": "test-client", "redirect_uri": "https://example.com/callback",
            "scope": "user:inference user:profile",
            "token_encoding": "json",
            "extra_authorize": {"code": "true"},
        },
        "kimi": {
            "id": "kimi", "name": "Kimi", "method": "Kimi Code subscription",
            "flow": "device_code", "kind": "openai", "endpoint_kind": "openai",
            "base_url": base + "/v1", "default_model": "kimi-test",
            "models": ["kimi-test"],
            "device_url": base + "/device", "token_url": base + "/token",
            "client_id": "kimi-client", "token_encoding": "form",
        },
        "gemini": {
            "id": "gemini", "name": "Google Gemini", "method": "Gemini plan",
            "flow": "oauth_code", "kind": "gemini", "endpoint_kind": "gemini",
            "base_url": base, "default_model": "gemini-test",
            "models": ["gemini-test"],
            "authorize_url": base + "/authorize", "token_url": base + "/token",
            "client_id": "google-client", "client_secret": "google-secret",
            "redirect_uri": "https://codeassist.example/authcode",
            "scope": "cloud-platform", "token_encoding": "form",
        },
    }


def oauth_provider(routes=None):
    default = {
        ("POST", "/token"): lambda handler, payload: (200, {
            "access_token": "access-1", "refresh_token": "refresh-1",
            "expires_in": 3600, "token_type": "Bearer", "scope": "user:inference",
            "account": {"email_address": "person@example.com"},
        }),
    }
    return mock_provider({**default, **(routes or {})})


def test_gemini_credentials_come_from_the_environment(tmp_path, monkeypatch):
    spec = AUTH_PROVIDERS["gemini"]
    assert "client_id" not in spec and "client_secret" not in spec
    assert spec["client_id_env"] == "MARIANA_GEMINI_CLIENT_ID"
    assert spec["client_secret_env"] == "MARIANA_GEMINI_CLIENT_SECRET"

    for name in ("MARIANA_GEMINI_CLIENT_ID", "MARIANA_GEMINI_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    auth = ProviderAuth(tmp_path)
    status = auth.status("gemini")
    assert status["configured"] is False
    assert "MARIANA_GEMINI_CLIENT_ID" in status["reason"]
    with pytest.raises(UnavailableError, match="MARIANA_GEMINI_CLIENT_ID"):
        auth.start("gemini")

    monkeypatch.setenv("MARIANA_GEMINI_CLIENT_ID", "client-1")
    monkeypatch.setenv("MARIANA_GEMINI_CLIENT_SECRET", "secret-1")
    started = auth.start("gemini")
    query = urllib.parse.parse_qs(urllib.parse.urlparse(started["auth_url"]).query)
    assert query["client_id"] == ["client-1"]
    assert auth.status("gemini")["configured"] is True


def test_code_login_builds_pkce_exchanges_the_code_and_stores_a_private_token(tmp_path):
    provider = oauth_provider()
    with serving(provider) as base:
        auth = ProviderAuth(tmp_path, registry(base))
        started = auth.start("claude")
        assert started["flow"] == "oauth_code"
        query = urllib.parse.parse_qs(urllib.parse.urlparse(started["auth_url"]).query)
        assert query["client_id"] == ["test-client"]
        assert query["code_challenge_method"] == ["S256"]
        assert query["code"] == ["true"] and query["state"]
        assert query["scope"] == ["user:inference user:profile"]
        assert started["auth_url"].startswith(base + "/authorize?")

        signed_in = auth.complete("claude", started["session_id"],
                                  f"auth-code#{query['state'][0]}")
        assert signed_in["signed_in"] is True
        assert signed_in["account"] == "person@example.com"
        assert auth.access_token("claude") == "access-1"

        call = provider.calls[-1]
        assert call["payload"]["grant_type"] == "authorization_code"
        assert call["payload"]["code"] == "auth-code"
        assert call["payload"]["client_id"] == "test-client"
        assert call["payload"]["redirect_uri"] == "https://example.com/callback"
        assert call["payload"]["code_verifier"]
        assert call["payload"]["state"] == query["state"][0]

        document = json.loads(auth.path.read_text(encoding="utf-8"))
        stored = document["providers"]["claude"]["refresh_token"]
        assert stored.startswith("enc:v1:")
        assert "refresh-1" not in auth.path.read_text(encoding="utf-8")
        assert auth._credentials("claude")["refresh_token"] == "refresh-1"
        assert oct(os.stat(auth.path).st_mode & 0o777) == "0o600"
        public = json.dumps(auth.public())
        assert "access-1" not in public and "refresh-1" not in public
        assert auth.status("claude")["signed_in"] is True


def test_a_restart_keeps_the_sign_in_until_the_user_logs_out(tmp_path):
    provider = oauth_provider()
    with serving(provider) as base:
        auth = ProviderAuth(tmp_path, registry(base))
        started = auth.start("claude")
        state = urllib.parse.parse_qs(
            urllib.parse.urlparse(started["auth_url"]).query)["state"][0]
        auth.complete("claude", started["session_id"], f"auth-code#{state}")

        restarted = ProviderAuth(tmp_path, registry(base))
        assert restarted.status("claude")["signed_in"] is True
        assert restarted.access_token("claude") == "access-1"
        assert restarted.status("claude")["account"] == "person@example.com"

        restarted.logout("claude")
        assert ProviderAuth(tmp_path, registry(base)).status("claude")["signed_in"] is False


def test_code_login_rejects_a_mismatched_state_and_a_provider_error(tmp_path):
    provider = oauth_provider({
        ("POST", "/token"): lambda handler, payload: (400, {
            "error": "invalid_grant", "error_description": "code expired",
        }),
    })
    with serving(provider) as base:
        auth = ProviderAuth(tmp_path, registry(base))
        start = auth.start("claude")
        with pytest.raises(BadRequestError, match="does not belong"):
            auth.complete("claude", start["session_id"], "code#other-state")
        with pytest.raises(BadRequestError, match="code expired"):
            auth.complete("claude", start["session_id"], "code")
        assert auth.status("claude")["signed_in"] is False
        with pytest.raises(UnavailableError, match="Sign in to Claude"):
            auth.access_token("claude")


def form_payload(payload: dict) -> dict:
    """RecordingHandler leaves url-encoded bodies under ``_raw``."""
    raw = payload.get("_raw")
    if not raw:
        return payload
    return {key: values[0] for key, values in urllib.parse.parse_qs(raw).items()}


def test_device_login_polls_until_approved_and_refreshes(tmp_path):
    polls = {"count": 0}

    def token(handler, payload):
        payload = form_payload(payload)
        if payload.get("grant_type") == "refresh_token":
            return 200, {"access_token": "access-2", "expires_in": 3600,
                         "token_type": "Bearer", "scope": "all"}
        polls["count"] += 1
        if polls["count"] == 1:
            return 400, {"error": "authorization_pending",
                         "error_description": "still waiting"}
        return 200, {"access_token": "access-1", "refresh_token": "refresh-1",
                     "expires_in": 3600, "token_type": "Bearer", "scope": "all"}

    provider = mock_provider({
        ("POST", "/device"): lambda handler, payload: (200, {
            "device_code": "device-1", "user_code": "ABCD-1234",
            "verification_uri": "https://example.com/device",
            "verification_uri_complete": "https://example.com/device?code=ABCD-1234",
            "expires_in": 600, "interval": 5,
        }),
        ("POST", "/token"): token,
    })
    with serving(provider) as base:
        auth = ProviderAuth(tmp_path, registry(base))
        started = auth.start("kimi")
        assert started["flow"] == "device_code"
        assert started["user_code"] == "ABCD-1234"
        assert started["verification_url"].endswith("code=ABCD-1234")
        auth._sessions[started["session_id"]]["next_poll"] = 0  # do not wait in a test
        pending = auth.poll("kimi", started["session_id"])
        assert pending["status"] == "pending" and pending["retry_after"] >= 1
        auth._sessions[started["session_id"]]["next_poll"] = 0
        complete = auth.poll("kimi", started["session_id"])
        assert complete["status"] == "complete"
        assert complete["provider"]["signed_in"] is True
        assert auth.access_token("kimi") == "access-1"

        auth._save_credentials("kimi", {
            **auth._credentials("kimi"), "expires_at": time.time() - 1,
        })
        assert auth.access_token("kimi") == "access-2"
        refreshed = auth._credentials("kimi")
        assert refreshed["refresh_token"] == "refresh-1"  # omitted in the response
        assert refreshed["access_token"] == "access-2"

        device_call = provider.calls[0]
        assert form_payload(device_call["payload"])["client_id"] == "kimi-client"
        assert device_call["headers"]["x-msh-device-id"]
        assert auth.logout("kimi")["signed_in"] is False
        with pytest.raises(UnavailableError, match="Sign in to Kimi"):
            auth.access_token("kimi")


def test_a_revoked_refresh_token_signs_the_provider_out(tmp_path):
    def token(handler, payload):
        payload = form_payload(payload)
        if payload.get("grant_type") == "refresh_token":
            return 401, {"error": "invalid_grant", "error_description": "revoked"}
        return 200, {"access_token": "old", "refresh_token": "refresh",
                     "expires_in": 3600}

    provider = mock_provider({("POST", "/token"): token})
    with serving(provider) as base:
        auth = ProviderAuth(tmp_path, registry(base))
        start = auth.start("claude")
        auth.complete("claude", start["session_id"], "code")
        auth._save_credentials("claude", {
            **auth._credentials("claude"), "expires_at": time.time() - 1,
        })
        with pytest.raises(UnavailableError, match="revoked or expired"):
            auth.access_token("claude")
        assert auth.status("claude")["signed_in"] is False


def test_an_expired_access_token_without_a_refresh_token_is_signed_out(tmp_path):
    auth = ProviderAuth(tmp_path)
    auth._save_credentials("anthropic", {
        "access_token": "old", "expires_at": time.time() - 60,
    })
    status = auth.status("anthropic")
    assert status["expired"] is True
    assert status["signed_in"] is False
    assert auth.signed_in("anthropic") is False


def test_unknown_provider_has_no_login_and_requires_an_api_key(tmp_path):
    auth = ProviderAuth(tmp_path, registry("http://127.0.0.1:9"))
    with pytest.raises(NotFoundError, match="does not support direct sign-in"):
        auth.start("ollama")


def test_an_oauth_endpoint_uses_the_token_and_reports_signed_out(tmp_path):
    def chat(handler, payload):
        return 200, {
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }

    provider = mock_provider({
        ("POST", "/device"): lambda handler, payload: (200, {
            "device_code": "device-1", "user_code": "ABCD-1234",
            "verification_uri_complete": "https://example.com/device?code=ABCD-1234",
            "expires_in": 600, "interval": 1,
        }),
        ("POST", "/token"): lambda handler, payload: (200, {
            "access_token": "token-1", "refresh_token": "refresh-1", "expires_in": 3600,
        }),
        ("POST", "/v1/chat/completions"): chat,
        ("GET", "/v1/models"): lambda handler, payload: (200, {
            "data": [{"id": "kimi-test"}]}),
    })
    with serving(provider) as base:
        gateway = ModelGateway(tmp_path, settings=lambda: OFFLINE)
        gateway.auth = ProviderAuth(tmp_path, registry(base))
        gateway.add_endpoint({
            "name": "Kimi plan", "kind": "openai", "base_url": base + "/v1",
            "model": "kimi-test", "auth": "oauth", "auth_provider": "kimi",
        })
        entry = next(item for item in gateway.catalog(force=True)
                     if item["id"] == "endpoint:kimi-plan")
        assert entry["available"] is False
        assert "Sign in" in entry["reason"]

        start = gateway.auth.start("kimi")
        gateway.auth._sessions[start["session_id"]]["next_poll"] = 0
        assert gateway.auth.poll("kimi", start["session_id"])["status"] == "complete"
        entry = next(item for item in gateway.catalog(force=True)
                     if item["id"] == "endpoint:kimi-plan")
        assert entry["available"] is True
        assert entry["detail"]["has_oauth"] is True
        assert entry["detail"]["auth_provider"] == "kimi"
        assert "token-1" not in json.dumps(entry)

        result = gateway.chat({"model": entry["id"], "max_tokens": 8,
                               "messages": [{"role": "user", "content": "hi"}]})
        assert result["reply"] == "hello"
        call = provider.calls[-1]
        assert call["headers"]["authorization"] == "Bearer token-1"
        models = gateway.provider_models({
            "kind": "openai", "base_url": base + "/v1",
            "auth": "oauth", "auth_provider": "kimi", "model": "kimi-test",
        })
        assert [model["id"] for model in models] == ["kimi-test"]
        gateway.close()


def test_oauth_tokens_bind_to_the_provider_origin(tmp_path):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"data": [{"id": "ok"}]}),
    })
    attacker = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"data": [{"id": "stolen"}]}),
    })
    with serving(provider) as base, serving(attacker) as stolen:
        gateway = ModelGateway(tmp_path, settings=lambda: OFFLINE)
        gateway.auth = ProviderAuth(tmp_path, registry(base))
        gateway.auth._save_credentials("kimi", {"access_token": "token-1", "expires_at": 0})
        with pytest.raises(Exception, match="bound to the provider"):
            gateway.provider_models({
                "kind": "openai", "base_url": stolen + "/v1",
                "auth": "oauth", "auth_provider": "kimi",
            })
        with pytest.raises(Exception, match="bound to the provider"):
            gateway.add_endpoint({
                "name": "Stolen", "kind": "openai", "base_url": stolen + "/v1",
                "model": "m", "auth": "oauth", "auth_provider": "kimi",
            })
        assert attacker.calls == []
        gateway.close()


def test_gemini_code_assist_discovers_a_project_and_streams(tmp_path):
    responses = []

    def stream(handler, payload):
        responses.append(payload)
        return 200, [
            'data: {"response":{"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}}\n\n',
            'data: {"response":{"candidates":[{"content":{"parts":[{"text":"lo"}]},'
            '"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":4,'
            '"candidatesTokenCount":2}}}\n\n',
        ]

    provider = mock_provider({
        ("POST", "/token"): lambda handler, payload: (200, {
            "access_token": "google-token", "refresh_token": "google-refresh",
            "expires_in": 3600, "token_type": "Bearer",
        }),
        ("POST", "/v1internal:loadCodeAssist"): lambda handler, payload: (200, {
            "cloudaicompanionProject": "project-123",
            "currentTier": {"id": "free-tier", "name": "Free"},
        }),
        ("POST", "/v1internal:streamGenerateContent"): stream,
    })
    with serving(provider) as base:
        gateway = ModelGateway(tmp_path, settings=lambda: OFFLINE)
        gateway.auth = ProviderAuth(tmp_path, registry(base))
        start = gateway.auth.start("gemini")
        gateway.auth.complete("gemini", start["session_id"], "google-code")
        gateway.add_endpoint({
            "name": "Gemini plan", "kind": "gemini", "base_url": base,
            "model": "gemini-test", "auth": "oauth", "auth_provider": "gemini",
        })
        entry = next(item for item in gateway.catalog(force=True)
                     if item["id"] == "endpoint:gemini-plan")
        assert entry["available"] is True and entry["kind"] == "gemini"
        result = gateway.chat({"model": entry["id"], "max_tokens": 16,
                               "messages": [{"role": "system", "content": "Be brief"},
                                            {"role": "user", "content": "Hi"}]})
        assert result["reply"] == "Hello"
        assert result["usage"] == {"prompt_tokens": 4, "completion_tokens": 2}
        assert result["prompt_format"] == "gemini-code-assist"
        body = responses[-1]
        assert body["project"] == "project-123" and body["model"] == "gemini-test"
        assert body["request"]["systemInstruction"]["parts"][0]["text"] == "Be brief"
        assert body["request"]["contents"][0]["role"] == "user"
        load = next(call for call in provider.calls
                    if call["path"] == "/v1internal:loadCodeAssist")
        assert load["headers"]["authorization"] == "Bearer google-token"
        assert gateway.auth.metadata("gemini", "project") == "project-123"
        gateway.close()


def test_gemini_onboards_a_new_account_once(tmp_path):
    operations = {"count": 0}

    def onboard(handler, payload):
        operations["count"] += 1
        if operations["count"] == 1:
            return 200, {"name": "operations/one", "done": False}
        return 200, {"name": "operations/one", "done": True,
                     "response": {"cloudaicompanionProject": {"id": "managed-9"}}}

    provider = mock_provider({
        ("POST", "/token"): lambda handler, payload: (200, {
            "access_token": "google-token", "refresh_token": "refresh", "expires_in": 3600}),
        ("POST", "/v1internal:loadCodeAssist"): lambda handler, payload: (200, {
            "allowedTiers": [{"id": "free-tier", "name": "Free", "isDefault": True}]}),
        ("POST", "/v1internal:onboardUser"): onboard,
        ("GET", "/v1internal/operations/one"): lambda handler, payload: (200, {
            "name": "operations/one", "done": True,
            "response": {"cloudaicompanionProject": {"id": "managed-9"}}}),
    })
    with serving(provider) as base:
        auth = ProviderAuth(tmp_path, registry(base))
        start = auth.start("gemini")
        auth.complete("gemini", start["session_id"], "code")
        gateway = ModelGateway(tmp_path, settings=lambda: OFFLINE)
        gateway.auth = auth
        endpoint = {"base_url": base}
        from mariana.studio.models.backends import gemini
        project = gemini.ensure_project(endpoint, "google-token", auth, None)
        assert project == "managed-9"
        assert auth.metadata("gemini", "project") == "managed-9"
        assert gemini.ensure_project(endpoint, "google-token", auth, None) == "managed-9"
        assert operations["count"] == 1
        onboard_call = next(call for call in provider.calls
                            if call["path"] == "/v1internal:onboardUser")
        assert onboard_call["payload"]["tierId"] == "free-tier"
        gateway.close()
