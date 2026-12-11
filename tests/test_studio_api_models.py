"""HTTP routes for model providers and direct sign-in."""

from __future__ import annotations

from mariana.studio.models.auth import ProviderAuth
from tests.helpers import mock_provider, request, request_error, serving, studio


def test_provider_auth_routes_expose_status_and_validate_provider(tmp_path):
    with studio(tmp_path) as (server, base):
        providers = request(base + "/api/models/providers")["providers"]
        by_id = {item["id"]: item for item in providers}
        assert by_id["kimi"]["login"]["supported"] is True
        assert by_id["kimi"]["login"]["signed_in"] is False
        assert by_id["anthropic"]["login"]["flow"] == "oauth_code"

        auth = request(base + "/api/models/auth")["providers"]
        assert {item["id"] for item in auth} == {"anthropic", "kimi", "gemini"}

        status, error = request_error(base + "/api/models/auth/ollama/start", {})
        assert status == 404 and "does not support direct sign-in" in error["error"]
        status, error = request_error(base + "/api/models/endpoints", {
            "name": "No account", "kind": "openai", "base_url": "https://example.com/v1",
            "model": "m", "auth": "oauth",
        })
        assert status == 400 and "provider account" in error["error"]


def test_signed_in_provider_lists_live_models_and_keeps_a_curated_fallback(tmp_path):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {
            "data": [{"id": "kimi-latest"}, {"id": "kimi-latest-mini"}],
        }),
    })
    with serving(provider) as upstream, studio(tmp_path) as (server, base):
        server.app.gateway.auth = ProviderAuth(tmp_path, {
            "kimi": {
                "id": "kimi", "name": "Kimi", "method": "Kimi Code subscription",
                "flow": "device_code", "kind": "openai", "endpoint_kind": "openai",
                "base_url": upstream + "/v1", "default_model": "kimi-latest",
                "models": ["kimi-fallback"], "device_url": upstream + "/device",
                "token_url": upstream + "/token", "client_id": "client",
                "token_encoding": "form",
            },
        })
        server.app.gateway.auth._save_credentials("kimi", {
            "access_token": "access-1", "expires_at": 0,
        })
        models = request(base + "/api/models/auth/kimi/models")["models"]
        assert [item["id"] for item in models] == [
            "kimi-latest", "kimi-latest-mini", "kimi-fallback"]
        calls = sum(1 for call in provider.calls if call["path"] == "/v1/models")
        assert calls == 1
        request(base + "/api/models/auth/kimi/models")
        assert sum(1 for call in provider.calls if call["path"] == "/v1/models") == 1


def test_a_device_login_runs_through_the_http_routes(tmp_path):
    provider = mock_provider({
        ("POST", "/device"): lambda handler, payload: (200, {
            "device_code": "device-1", "user_code": "ABCD-1234",
            "verification_uri_complete": "https://example.com/device?code=ABCD-1234",
            "expires_in": 600, "interval": 1,
        }),
        ("POST", "/token"): lambda handler, payload: (200, {
            "access_token": "access-1", "refresh_token": "refresh-1",
            "expires_in": 3600, "token_type": "Bearer",
        }),
    })
    with serving(provider) as upstream, studio(tmp_path) as (server, base):
        server.app.gateway.auth = ProviderAuth(tmp_path, {
            "kimi": {
                "id": "kimi", "name": "Kimi", "method": "Kimi Code subscription",
                "flow": "device_code", "kind": "openai", "endpoint_kind": "openai",
                "base_url": upstream + "/v1", "default_model": "kimi-test",
                "models": [], "device_url": upstream + "/device",
                "token_url": upstream + "/token", "client_id": "client",
                "token_encoding": "form",
            },
        })
        started = request(base + "/api/models/auth/kimi/start", {})["session"]
        assert started["user_code"] == "ABCD-1234"
        assert started["flow"] == "device_code"
        server.app.gateway.auth._sessions[started["session_id"]]["next_poll"] = 0
        result = request(base + "/api/models/auth/kimi/poll", {
            "session_id": started["session_id"]})
        assert result["status"] == "complete"
        assert result["provider"]["signed_in"] is True

        endpoints = request(base + "/api/models/endpoints", {
            "name": "Kimi plan", "kind": "openai", "base_url": upstream + "/v1",
            "model": "kimi-test", "auth": "oauth", "auth_provider": "kimi",
        })["endpoints"]
        saved = next(item for item in endpoints if item["id"] == "endpoint:kimi-plan")
        assert saved["auth"] == "oauth" and saved["auth_provider"] == "kimi"
        status = request(base + "/api/models/auth/kimi/logout", {})
        assert status["provider"]["signed_in"] is False
