"""At-rest ChaCha20-Poly1305 secret vault and key rotation."""

from __future__ import annotations

import json
import os

import pytest

from mariana.studio.vault import (
    PREFIX, SecretVault, VaultError, chacha20_poly1305_decrypt,
    chacha20_poly1305_encrypt,
)


def test_rfc_8439_chacha20_poly1305_test_vector():
    key = bytes.fromhex(
        "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
    nonce = bytes.fromhex("070000004041424344454647")
    aad = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
    plaintext = (b"Ladies and Gentlemen of the class of '99: If I could offer you only "
                 b"one tip for the future, sunscreen would be it.")
    ciphertext, tag = chacha20_poly1305_encrypt(key, nonce, plaintext, aad)
    assert ciphertext.hex().startswith("d31a8d34648e60db7b86afbc53ef7ec2")
    assert tag.hex() == "1ae10b594f09e26a7e902ecbd0600691"
    assert chacha20_poly1305_decrypt(key, nonce, ciphertext, tag, aad) == plaintext
    with pytest.raises(VaultError, match="failed authentication"):
        chacha20_poly1305_decrypt(key, nonce, ciphertext, bytes(16), aad)


def test_vault_encrypts_round_trips_and_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_SECRET_KEY", raising=False)
    vault = SecretVault(tmp_path)
    token = vault.encrypt("sk-super-secret")
    assert token.startswith(PREFIX) and "sk-super-secret" not in token
    assert vault.encrypt(token) == token
    assert vault.decrypt(token) == "sk-super-secret"
    assert vault.decrypt("plain-value") == "plain-value"
    assert oct(os.stat(vault.key_path).st_mode & 0o777) == "0o600"
    status = vault.status()
    assert status["ready"] and status["key_source"] == "file"
    broken = token[:-4] + "AAAA"
    with pytest.raises(VaultError, match="authentication"):
        vault.decrypt(broken)


def test_vault_protects_secret_fields_and_migrates_plaintext(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_SECRET_KEY", raising=False)
    vault = SecretVault(tmp_path)
    document = {
        "name": "Example", "base_url": "https://example.com",
        "api_key": "secret-value", "api_key_env": "EXAMPLE_KEY",
        "headers": {"Authorization": "Bearer token"},
        "mcp_servers": [{"id": "docs", "env": {"DOC_TOKEN": "env-secret"}}],
        "notifications": {"telegram_bridge": {"token": "bot-secret"}},
    }
    protected = vault.protect(document)
    raw = json.dumps(protected)
    for secret in ("secret-value", "Bearer token", "env-secret", "bot-secret"):
        assert secret not in raw
    assert protected["base_url"] == "https://example.com"
    assert protected["api_key_env"] == "EXAMPLE_KEY"
    restored = vault.unprotect(protected)
    assert restored == document
    assert vault.unprotect({"api_key": "plain-old-key"}) == {"api_key": "plain-old-key"}


def test_vault_key_rotation_reencrypts_known_documents(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_SECRET_KEY", raising=False)
    vault = SecretVault(tmp_path)
    workspace = tmp_path / "agent-workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    endpoints = workspace / "endpoints.json"
    original = [{"id": "endpoint:one", "api_key": vault.encrypt("secret-one")}]
    endpoints.write_text(json.dumps(original), encoding="utf-8")
    old_key = vault.key()
    result = vault.rotate_key()
    assert result["rotated"] is True and result["files"] == 1
    stored = json.loads(endpoints.read_text(encoding="utf-8"))
    assert stored[0]["api_key"].startswith(PREFIX)
    assert stored[0]["api_key"] != original[0]["api_key"]
    assert vault.decrypt(stored[0]["api_key"]) == "secret-one"
    assert vault.key() != old_key


def test_vault_encrypts_url_fields_and_rotates_remote_connections(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_SECRET_KEY", raising=False)
    vault = SecretVault(tmp_path)
    document = {"url": "https://example.test/api?token=top-secret",
                "base_url": "https://example.test/public",
                "nested": {"webhook_url": "https://hooks.example.test/secret-path"}}
    protected = vault.protect(document)
    raw = json.dumps(protected)
    assert "top-secret" not in raw and "secret-path" not in raw
    assert "https://example.test/public" in raw  # base_url is not a secret field
    assert vault.unprotect(protected) == document

    workspace = tmp_path / "agent-workspace" / "remote"
    workspace.mkdir(parents=True, exist_ok=True)
    connections = workspace / "connections.json"
    original = {"connections": [{"id": "srv", "password": vault.encrypt("remote-password")}]}
    connections.write_text(json.dumps(original), encoding="utf-8")
    old_key = vault.key()
    result = vault.rotate_key()
    assert result["rotated"] is True and result["files"] == 1
    stored = json.loads(connections.read_text(encoding="utf-8"))
    assert stored["connections"][0]["password"] != original["connections"][0]["password"]
    assert vault.decrypt(stored["connections"][0]["password"]) == "remote-password"
    assert vault.key() != old_key


def test_environment_key_source_is_validated(tmp_path, monkeypatch):
    good = "11" * 32
    monkeypatch.setenv("MARIANA_SECRET_KEY", good)
    vault = SecretVault(tmp_path)
    assert vault.decrypt(vault.encrypt("value")) == "value"
    assert vault.status()["key_source"] == "env"
    assert not vault.key_path.exists()
    monkeypatch.setenv("MARIANA_SECRET_KEY", "too-short")
    with pytest.raises(VaultError, match="MARIANA_SECRET_KEY"):
        SecretVault(tmp_path).key()
    with pytest.raises(VaultError, match="MARIANA_SECRET_KEY"):
        vault.rotate_key()
