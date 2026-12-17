"""Child-process environment scrubbing and secret redaction."""

from __future__ import annotations

from mariana.agents.envguard import is_secret_name, redact_text, redact_value, sanitize_environment


def test_secret_environment_names_are_scrubbed_and_safe_names_kept(monkeypatch):
    base = {
        "PATH": "/usr/bin", "HOME": "/home/person", "LANG": "C.UTF-8",
        "OPENAI_API_KEY": "sk-secret", "GITHUB_TOKEN": "ghp_secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret", "MY_PASSWORD": "pw",
        "MARIANA_SECRET": "x", "MARIANA_AGENT_TOKEN": "y", "MARIANA_AGENT_ALLOW_SHELL": "1",
        "PROJECT_FLAG": "ok",
    }
    monkeypatch.delenv("MARIANA_AGENT_ENV_ALLOW", raising=False)
    clean = sanitize_environment(base)
    assert clean["PATH"] == "/usr/bin" and clean["HOME"] == "/home/person"
    assert clean["PROJECT_FLAG"] == "ok"
    for name in ("OPENAI_API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY",
                 "MY_PASSWORD", "MARIANA_SECRET", "MARIANA_AGENT_TOKEN"):
        assert name not in clean
    assert "MARIANA_AGENT_ALLOW_SHELL" not in clean


def test_explicit_keep_and_extra_are_preserved(monkeypatch):
    base = {"PATH": "/bin", "OPENAI_API_KEY": "key", "CUSTOM_TOKEN": "tok"}
    monkeypatch.delenv("MARIANA_AGENT_ENV_ALLOW", raising=False)
    kept = sanitize_environment(base, keep=["CUSTOM_TOKEN"],
                                extra={"MCP_TOKEN": "configured", "DEBUG": "1"})
    assert kept["CUSTOM_TOKEN"] == "tok"
    assert kept["MCP_TOKEN"] == "configured" and kept["DEBUG"] == "1"
    assert "OPENAI_API_KEY" not in kept
    monkeypatch.setenv("MARIANA_AGENT_ENV_ALLOW", "CUSTOM_TOKEN")
    assert sanitize_environment(base)["CUSTOM_TOKEN"] == "tok"


def test_secret_name_detection():
    assert is_secret_name("ANTHROPIC_API_KEY")
    assert is_secret_name("DB_PASSWORD")
    assert is_secret_name("tokens") is False
    assert is_secret_name("TOKENIZERS_PARALLELISM") is False
    assert is_secret_name("PATH") is False


def test_redaction_hides_common_credentials_and_bounds_text():
    text = (
        "Authorization: Bearer abc123\n"
        "Cookie: session=abcdef\n"
        "https://user:pass@example.com/x\n"
        "password=hunter2 api_key=sk-123456789012345678901234\n"
        "jwt eyJabcdefghij.abcdefghijklmnop.abcdefghijklmnop\n"
    )
    cleaned = redact_text(text, limit=2000)
    for secret in ("abc123", "abcdef", "user:pass", "hunter2", "sk-1234567890",
                   "eyJabcdefghij"):
        assert secret not in cleaned
    assert "[redacted]" in cleaned
    assert len(redact_text("x" * 500, limit=50)) < 100
    nested = redact_value({"api_key": "secret", "headers": {"Authorization": "Bearer x"},
                           "safe": "hello", "list": ["sk-123456789012345678901234"]})
    assert nested["api_key"] == "[redacted]"
    assert "x" not in nested["headers"]["Authorization"] or "redacted" in \
        nested["headers"]["Authorization"]
    assert nested["safe"] == "hello"
    assert "sk-123456789012345678901234" not in str(nested)


def test_expanded_secret_names_are_scrubbed_but_working_dirs_are_kept(monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ENV_ALLOW", raising=False)
    base = {
        "PATH": "/usr/bin", "PWD": "/work", "OLDPWD": "/home",
        "SSH_PASSPHRASE": "phrase", "DB_PWD": "dbpw", "GITHUB_PAT": "ghp_x",
        "REDIS_DSN": "redis://secret", "DATABASE_URL": "postgres://u:p@h/db",
        "STRIPE_SIGNING_KEY": "sk_sig", "APP_ENCRYPTION_KEY": "enc",
        "AUTH": "token", "BUILD_FLAG": "ok",
    }
    for name in ("SSH_PASSPHRASE", "DB_PWD", "GITHUB_PAT", "REDIS_DSN",
                 "DATABASE_URL", "STRIPE_SIGNING_KEY", "APP_ENCRYPTION_KEY", "AUTH"):
        assert is_secret_name(name), name
        assert name not in sanitize_environment(base), name
    clean = sanitize_environment(base)
    assert clean["PWD"] == "/work" and clean["OLDPWD"] == "/home"
    assert clean["BUILD_FLAG"] == "ok"


def test_redaction_covers_json_quoted_values_cookies_and_telegram_tokens():
    text = (
        '{"password": "hunter2", "api_key": \\"sk-abcdefghijklmno\\", '
        '"Cookie": "session=abc123"}\n'
        "Set-Cookie: sid=xyz789; Path=/\n"
        "bot https://api.telegram.org/bot123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef/send\n"
    )
    cleaned = redact_text(text, limit=4000)
    for secret in ("hunter2", "sk-abcdefghijklmno", "session=abc123", "xyz789",
                   "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"):
        assert secret not in cleaned, secret
    assert "[redacted]" in cleaned


def test_empty_json_cookie_values_are_left_intact():
    text = '{"auth": "", "cookie": "", "test": "one"}'
    assert redact_text(text) == text
    assert redact_text('{"cookie": "session=secret"}') == '{"cookie": "[redacted]"}'


def test_redaction_guards_keep_plain_logs_untouched_and_catch_pem_keys():
    plain = ("2026-01-01 INFO request path=/api/x status=200 user=alice " * 400)
    assert redact_text(plain, limit=0) == plain
    pem = ("before\n-----BEGIN PRIVATE KEY-----\nSECRETDATA\n"
           "-----END PRIVATE KEY-----\nafter\n")
    cleaned = redact_text(pem)
    assert "SECRETDATA" not in cleaned and "[redacted-private-key]" in cleaned
    assert cleaned.startswith("before\n") and cleaned.endswith("after\n")
