"""Child-process environment hygiene and secret redaction.

Agent shells, MCP/ACP servers, browser drivers and custom tools must not inherit
the server's provider keys, Studio tokens, cloud credentials or other secret
environment variables.  :func:`sanitize_environment` copies an environment while
dropping those names; explicitly configured ``extra`` variables are merged after
the scrub so an integration can still receive the credentials its operator chose.

:func:`redact_text` and :func:`redact_value` are the matching output helpers for
notifications, lessons, telemetry and error surfaces.  They are deterministic,
bounded and never raise on malformed input.
"""

from __future__ import annotations

import os
import re

# Variable names that look like secrets wherever they appear.  PATH, HOME, LANG,
# PYTHON*, TERM and project build variables do not match these patterns.
_SECRET_NAME = re.compile(
    r"(?:^|_)(?:API_?KEY|SECRET(?:_KEY)?|TOKEN|PASSWORD|PASSWD|PWD|PASSPHRASE|"
    r"CREDENTIALS?|PRIVATE_?KEY|ACCESS_?KEY|SESSION_?KEY|SIGNING_?KEY|"
    r"ENCRYPTION_?KEY|AUTH(?:ORIZATION|_?TOKEN)?|BEARER|COOKIE|PAT|DSN)(?:_|$)"
    r"|(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|CREDENTIALS?|"
    r"PRIVATE_?KEY|ACCESS_?KEY|SESSION_?KEY|SIGNING_?KEY|ENCRYPTION_?KEY|AUTHTOKEN)$"
    r"|(?:^|_)(?:DATABASE_?URL|CONNECTION_?STRING|SENTRY_?DSN)(?:_|$)",
    re.IGNORECASE,
)
_STRIP_PREFIXES = ("MARIANA_", "ARTEX_", "OPENAI_", "ANTHROPIC_", "GEMINI_",
                   "GOOGLE_", "AWS_", "AZURE_", "GCP_", "HF_", "HUGGINGFACE_")
_SAFE_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "TMPDIR", "TEMP",
    "TMP", "SYSTEMROOT", "COMSPEC", "PATHEXT", "USERPROFILE", "HOMEDRIVE",
    "HOMEPATH", "XDG_RUNTIME_DIR", "VIRTUAL_ENV", "PYTHONUNBUFFERED", "PWD",
    "OLDPWD",
})
_SAFE_PREFIXES = ("LC_", "PYTHON", "NODE_", "NPM_", "GIT_", "XDG_", "COLORTERM",
                  "TERM_", "MESSAGES_", "K_SESSION")

_PEM = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.S)
_AUTH_HEADER = re.compile(
    r"""(?i)(\\?["']?authorization\\?["']?\s*[:=]\s*)(\\?["']?)"""
    r"""(?:(bearer|basic)\s+)?([^\s,;"'}&]+)""")
_COOKIE_HEADER = re.compile(r"(?im)^(\s*(?:set-)?cookie\s*:\s*).+$")
_COOKIE_JSON = re.compile(
    r"""(?i)(\\?["']?(?:set-)?cookie\\?["']?\s*[:=]\s*)(\\?["']?)"""
    r"""([^"'}\s\n][^"'}\n]*)""")
_URL_CREDENTIAL = re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_COMMON_KEY = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})\b")
_TELEGRAM_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])(?:bot)?\d{6,12}:[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")
_PAIR = re.compile(
    r"""(?i)(\\?["']?\b(?:password|passwd|secret|token|api[_-]?key|access[_-]?token|"""
    r"""client[_-]?secret|credential|private[_-]?key)\b\\?["']?\s*[:=]\s*)(\\?["']?)"""
    r"""([^"'\s,}&]+)""")
_REDACTED = "[redacted]"
_TELEGRAM_PREFIX = re.compile(r"\d{6,12}:")
_SENSITIVE_CONTAINERS = frozenset({
    "headers", "env", "authorization", "cookie", "set-cookie",
    "proxy-authorization", "x-api-key",
})
_COMMON_KEY_PREFIXES = (
    "sk-", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "xox", "AKIA", "AIza",
)


def is_secret_name(name: str) -> bool:
    """Whether an environment variable name carries a credential."""
    key = str(name or "").strip()
    if not key:
        return False
    upper = key.upper()
    if upper in _SAFE_EXACT:
        return False
    if _SECRET_NAME.search(upper):
        return True
    if upper.startswith(_STRIP_PREFIXES):
        # Provider/server prefixes are stripped wholesale even when the suffix is
        # not a conventional secret word (for example MARIANA_AGENT_TOKEN).
        return not upper.startswith(_SAFE_PREFIXES)
    return False


def _allowed_names(keep) -> set[str]:
    names = {str(item).strip().upper() for item in (keep or ()) if str(item).strip()}
    configured = os.environ.get("MARIANA_AGENT_ENV_ALLOW", "")
    for item in configured.split(","):
        name = item.strip().upper()
        if name:
            names.add(name)
    return names


def sanitize_environment(base=None, *, keep=(), extra=None) -> dict[str, str]:
    """Return a child-safe environment copy with server secrets removed.

    ``base`` defaults to ``os.environ``.  ``keep`` and the comma-separated
    ``MARIANA_AGENT_ENV_ALLOW`` variable name individual exceptions; ``extra``
    entries are merged after the scrub because they were explicitly configured
    for that integration.
    """
    source = dict(os.environ if base is None else base)
    allowed = _allowed_names(keep)
    clean: dict[str, str] = {}
    for key, value in source.items():
        if not isinstance(key, str) or value is None:
            continue
        upper = key.upper()
        if upper in allowed:
            clean[key] = str(value)
            continue
        if is_secret_name(key):
            continue
        # Drop Studio/agent control flags from child processes as well.
        if upper.startswith(("MARIANA_AGENT_ALLOW_", "MARIANA_TEST_", "ARTEX_")):
            continue
        clean[key] = str(value)
    if isinstance(extra, dict):
        for key, value in extra.items():
            name = str(key or "").strip()
            if name and value is not None:
                clean[name] = str(value)
    return clean


def _redact_auth(match) -> str:
    scheme = f"{match.group(3)} " if match.group(3) else ""
    return f"{match.group(1)}{match.group(2)}{scheme}{_REDACTED}"


def redact_text(value, limit: int = 4_000) -> str:
    """Remove common credential shapes from free text and bound its size."""
    text = str(value if value is not None else "")
    if not text:
        return ""
    lowered = text.lower()
    if "PRIVATE KEY-----" in text and "-----BEGIN " in text:
        text = _PEM.sub("[redacted-private-key]", text)
    if "authorization" in lowered:
        text = _AUTH_HEADER.sub(_redact_auth, text)
    if "cookie" in lowered:
        text = _COOKIE_HEADER.sub(lambda match: f"{match.group(1)}{_REDACTED}", text)
        text = _COOKIE_JSON.sub(
            lambda match: f"{match.group(1)}{match.group(2)}{_REDACTED}", text)
    if "://" in text and "@" in text:
        text = _URL_CREDENTIAL.sub(lambda match: f"{match.group(1)}{_REDACTED}@", text)
    if "eyJ" in text:
        text = _JWT.sub("[redacted-jwt]", text)
    if any(prefix in text for prefix in _COMMON_KEY_PREFIXES):
        text = _COMMON_KEY.sub(_REDACTED, text)
    if ":" in text and _TELEGRAM_PREFIX.search(text):
        text = _TELEGRAM_TOKEN.sub(_REDACTED, text)
    if ("password" in lowered or "passwd" in lowered or "secret" in lowered
            or "token" in lowered or "credential" in lowered
            or ("api" in lowered and "key" in lowered)
            or ("private" in lowered and "key" in lowered)):
        text = _PAIR.sub(
            lambda match: f"{match.group(1)}{match.group(2)}{_REDACTED}", text)
    if limit and len(text) > limit:
        text = text[:max(0, int(limit))] + "\n… (truncated)"
    return text


def redact_value(value, *, limit: int = 4_000, depth: int = 4, sensitive: bool = False):
    """Recursively redact strings/secrets in a JSON-like value; bounded."""
    if depth < 0:
        return "[bounded]"
    if isinstance(value, str):
        return _REDACTED if sensitive and value else redact_text(value, limit=limit)
    if isinstance(value, dict):
        out = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 64:
                out["…"] = "bounded"
                break
            name = str(key)
            nested_sensitive = sensitive or name.lower() in _SENSITIVE_CONTAINERS
            if is_secret_name(name) and not isinstance(item, bool):
                out[name[:80]] = _REDACTED if item not in (None, "") else item
            else:
                out[name[:80]] = redact_value(
                    item, limit=limit, depth=depth - 1, sensitive=nested_sensitive)
        return out
    if isinstance(value, (list, tuple)):
        items = list(value)[:64]
        result = [redact_value(item, limit=limit, depth=depth - 1, sensitive=sensitive)
                  for item in items]
        if len(value) > 64:
            result.append("… (more)")
        return result
    return value


__all__ = [
    "is_secret_name", "redact_text", "redact_value", "sanitize_environment",
]
