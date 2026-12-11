"""Saved remote endpoints and the provider presets that pre-fill them.

An endpoint is one model on one server.  API keys are write-only: they are
stored in ``agent-workspace/endpoints.json`` (mode 0600, git-ignored) or read
from an environment variable, and are never returned by any API.
"""

from __future__ import annotations

import os
import re
import threading
import urllib.parse
from pathlib import Path

from ...workspace import endpoints_path, read_json, write_json
from .catalog import KIND_LABELS, ModelError, has_module

ENDPOINT_KINDS = ("openai", "ollama", "anthropic", "gemini")
ENDPOINT_AUTH = ("api_key", "oauth")
ANTHROPIC_HINT = "pip install anthropic"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_ID_PATTERN = re.compile(r"endpoint:[a-z0-9][a-z0-9-]{0,80}")

# ``local`` presets need no key.  Cloud presets name the conventional environment
# variable so a key that is already exported works without being stored.  Model
# lists are fetched live from the provider ("Fetch models"); only Anthropic
# ships suggestions because its catalogue is small and stable.
PROVIDERS = [
    {"id": "ollama", "name": "Ollama", "kind": "ollama", "local": True,
     "base_url": DEFAULT_OLLAMA_URL, "key_env": "",
     "note": "Models you pulled with `ollama pull` are also found automatically."},
    {"id": "llama-cpp", "name": "llama.cpp server", "kind": "openai", "local": True,
     "base_url": "http://127.0.0.1:8080/v1", "key_env": "",
     "note": "Start it with `llama-server -m model.gguf`."},
    {"id": "lm-studio", "name": "LM Studio", "kind": "openai", "local": True,
     "base_url": "http://127.0.0.1:1234/v1", "key_env": "",
     "note": "Enable the local server in LM Studio's Developer tab."},
    {"id": "vllm", "name": "vLLM", "kind": "openai", "local": True,
     "base_url": "http://127.0.0.1:8000/v1", "key_env": ""},
    {"id": "jan", "name": "Jan", "kind": "openai", "local": True,
     "base_url": "http://127.0.0.1:1337/v1", "key_env": ""},
    {"id": "koboldcpp", "name": "KoboldCpp", "kind": "openai", "local": True,
     "base_url": "http://127.0.0.1:5001/v1", "key_env": ""},
    {"id": "text-generation-webui", "name": "text-generation-webui", "kind": "openai",
     "local": True, "base_url": "http://127.0.0.1:5000/v1", "key_env": ""},
    {"id": "anthropic", "name": "Anthropic", "kind": "anthropic", "local": False,
     "base_url": "", "key_env": "ANTHROPIC_API_KEY", "default_model": "claude-opus-5-5",
     "models": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"],
     "note": "Uses the official SDK. Sampling controls do not apply; set effort instead."},
    {"id": "kimi", "name": "Kimi", "kind": "openai", "local": False,
     "base_url": "https://api.kimi.com/coding/v1", "key_env": "KIMI_API_KEY",
     "default_model": "kimi-k2-turbo-preview",
     "note": "Kimi Code plans work with either an API key or the Kimi sign-in."},
    {"id": "openai", "name": "OpenAI", "kind": "openai", "local": False,
     "base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    {"id": "gemini", "name": "Google Gemini", "kind": "openai", "local": False,
     "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
     "key_env": "GEMINI_API_KEY"},
    {"id": "mistral", "name": "Mistral", "kind": "openai", "local": False,
     "base_url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY"},
    {"id": "groq", "name": "Groq", "kind": "openai", "local": False,
     "base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    {"id": "openrouter", "name": "OpenRouter", "kind": "openai", "local": False,
     "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    {"id": "together", "name": "Together AI", "kind": "openai", "local": False,
     "base_url": "https://api.together.xyz/v1", "key_env": "TOGETHER_API_KEY"},
    {"id": "fireworks", "name": "Fireworks AI", "kind": "openai", "local": False,
     "base_url": "https://api.fireworks.ai/inference/v1", "key_env": "FIREWORKS_API_KEY"},
    {"id": "deepseek", "name": "DeepSeek", "kind": "openai", "local": False,
     "base_url": "https://api.deepseek.com/v1", "key_env": "DEEPSEEK_API_KEY"},
    {"id": "xai", "name": "xAI", "kind": "openai", "local": False,
     "base_url": "https://api.x.ai/v1", "key_env": "XAI_API_KEY"},
    {"id": "cerebras", "name": "Cerebras", "kind": "openai", "local": False,
     "base_url": "https://api.cerebras.ai/v1", "key_env": "CEREBRAS_API_KEY"},
    {"id": "huggingface", "name": "Hugging Face Inference", "kind": "openai", "local": False,
     "base_url": "https://router.huggingface.co/v1", "key_env": "HF_TOKEN"},
    {"id": "custom", "name": "Custom OpenAI-compatible", "kind": "openai", "local": False,
     "base_url": "", "key_env": ""},
]


def endpoint_id(name: str) -> str:
    """A stable id for an endpoint name; existing ``endpoint:…`` ids pass through."""
    value = str(name or "").strip()
    if _ID_PATTERN.fullmatch(value):
        return value
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80] or "endpoint"
    return f"endpoint:{slug}"


def providers(auth=None) -> list[dict]:
    """Provider presets annotated with key availability and direct sign-in status."""
    result = []
    for preset in PROVIDERS:
        item = dict(preset)
        item["kind_label"] = KIND_LABELS[preset["kind"]]
        item["key_present"] = bool(preset.get("key_env") and os.environ.get(preset["key_env"]))
        if preset["kind"] == "anthropic":
            item["installed"] = has_module("anthropic")
            item["install_hint"] = ANTHROPIC_HINT
        if auth is not None and preset["id"] in auth.providers:
            item["login"] = auth.status(preset["id"])
        result.append(item)
    return result


def normalize_base_url(kind: str, value: str) -> str:
    base_url = str(value or "").strip().rstrip("/")
    if kind == "ollama" and not base_url:
        base_url = DEFAULT_OLLAMA_URL
    if kind == "anthropic" and not base_url:
        return ""  # the SDK's default API host
    if kind == "gemini" and not base_url:
        base_url = "https://cloudcode-pa.googleapis.com"
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ModelError("Base URL must be a full http(s) URL, for example https://api.example.com/v1")
    return base_url


def resolve_key(endpoint: dict) -> str:
    """The API key for an endpoint: stored key first, then its environment variable."""
    key = endpoint.get("api_key")
    if not key and endpoint.get("api_key_env"):
        key = os.environ.get(endpoint["api_key_env"], "")
    return key or ""


class EndpointStore:
    """Small JSON store for remote model endpoints."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = endpoints_path(self.root)
        self._lock = threading.Lock()
        self._cache: tuple[tuple[int, int], list[dict]] | None = None

    def load(self) -> list[dict]:
        try:
            stat = self.path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            signature = None
        with self._lock:
            cached = self._cache
        if signature is not None and cached is not None and cached[0] == signature:
            return [dict(entry) for entry in cached[1]]
        data = read_json(self.path, [])
        entries = ([entry for entry in data if isinstance(entry, dict)]
                   if isinstance(data, list) else [])
        if signature is not None:
            with self._lock:
                self._cache = (signature, entries)
        return [dict(entry) for entry in entries]

    def save(self, entries: list[dict]) -> None:
        write_json(self.path, entries)
        with self._lock:
            self._cache = None
        try:
            os.chmod(self.path, 0o600)  # the file may hold API keys
        except OSError:
            pass

    def get(self, entry_id: str) -> dict:
        for endpoint in self.load():
            if endpoint.get("id") == entry_id:
                return endpoint
        raise ModelError("Endpoint not found; it may have been removed")

    def upsert(self, config: dict) -> dict:
        name = str(config.get("name") or config.get("model") or "").strip()[:120]
        if not name:
            raise ModelError("Give the endpoint a name")
        kind = config.get("kind", "openai")
        if kind not in ENDPOINT_KINDS:
            raise ModelError("Endpoint kind must be openai, ollama, anthropic, or gemini")
        auth_mode = str(config.get("auth") or "api_key").strip().lower()
        if auth_mode not in ENDPOINT_AUTH:
            raise ModelError("Endpoint authentication must be api_key or oauth")
        base_url = normalize_base_url(kind, config.get("base_url"))
        model = str(config.get("model") or "").strip()
        if not model:
            raise ModelError("Model name is required")
        auth_provider = str(
            config.get("auth_provider") or config.get("provider") or "").strip()[:40]
        if auth_mode == "oauth" and not auth_provider:
            raise ModelError("Choose the provider account this endpoint signs in with")
        headers = config.get("headers") if isinstance(config.get("headers"), dict) else {}
        entry = {
            "id": endpoint_id(config.get("id") or name),
            "kind": kind,
            "name": name,
            "provider": str(config.get("provider") or "").strip()[:40],
            "auth": auth_mode,
            "base_url": base_url,
            "model": model,
            "api_path": str(config.get("api_path") or "").strip(),
            "api_key_env": str(config.get("api_key_env") or "").strip(),
            "headers": {str(key): str(value) for key, value in headers.items()},
        }
        if auth_mode == "oauth":
            entry["auth_provider"] = auth_provider
        for key in ("context_length", "max_output_tokens"):
            try:
                value = int(config.get(key) or 0)
            except (TypeError, ValueError):
                value = 0
            if value > 0:
                entry[key] = value
        if kind == "anthropic":
            entry["refusal_fallback"] = config.get("refusal_fallback", True) is not False
        existing = self.load()
        previous = next((item for item in existing if item.get("id") == entry["id"]), None)
        key = str(config.get("api_key") or "").strip()
        if key:
            entry["api_key"] = key
        elif previous and previous.get("api_key") and not config.get("clear_api_key"):
            entry["api_key"] = previous["api_key"]
        entries = [item for item in existing if item.get("id") != entry["id"]]
        entries.append(entry)
        self.save(entries)
        return entry

    def delete(self, entry_id: str) -> bool:
        entries = self.load()
        kept = [entry for entry in entries if entry.get("id") != entry_id]
        if len(kept) == len(entries):
            return False
        self.save(kept)
        return True

    def public(self) -> list[dict]:
        result = []
        for entry in self.load():
            clean = {key: value for key, value in entry.items() if key != "api_key"}
            clean["has_api_key"] = bool(entry.get("api_key"))
            result.append(clean)
        return result


def endpoint_entry(endpoint: dict, login: dict | None = None) -> dict:
    """The catalog entry for a saved endpoint.

    ``login`` is the public status of the provider account when the endpoint
    uses direct sign-in; ``None`` means the caller did not ask (or the endpoint
    uses an API key).
    """
    kind = endpoint["kind"]
    key_env = endpoint.get("api_key_env")
    has_key = bool(endpoint.get("api_key") or (key_env and os.environ.get(key_env)))
    oauth = endpoint.get("auth") == "oauth"
    auth_provider = endpoint.get("auth_provider") or endpoint.get("provider") or ""
    provider_label = (login or {}).get("name") or auth_provider or "provider"
    available, reason = True, ""
    if oauth:
        if login is not None and not login.get("signed_in"):
            available = False
            reason = (f"Not signed in to {provider_label}; open Models → Add provider and "
                      "use Sign in, or store an API key instead.")
    elif kind == "openai" and key_env and not has_key:
        available = False
        reason = f"API key not found; set {key_env} or store a key on this endpoint."
    if kind == "anthropic" and not has_module("anthropic"):
        available = False
        reason = f"The Anthropic SDK is not installed; {ANTHROPIC_HINT}"
    base_url = endpoint.get("base_url", "")
    host = urllib.parse.urlparse(base_url).hostname or ""
    local = host in {"127.0.0.1", "localhost", "::1"} or host.endswith(".local")
    detail = {
        "architecture": endpoint.get("model"), "model": endpoint.get("model"),
        "base_url": base_url or ("https://api.anthropic.com" if kind == "anthropic" else ""),
        "remote": not local, "has_api_key": has_key,
        "has_oauth": bool(oauth and (login is None or login.get("signed_in"))),
        "auth": "oauth" if oauth else "api_key", "auth_provider": auth_provider,
        "provider": endpoint.get("provider") or "", "ctx_unit": "tokens",
    }
    if login and login.get("account"):
        detail["account"] = login["account"]
    if login and login.get("method"):
        detail["login_method"] = login["method"]
    if kind == "gemini":
        from .backends import gemini as gemini_backend
        known = next((item for item in gemini_backend.MODELS
                      if item["id"] == endpoint.get("model")), None)
        if known:
            detail.setdefault("ctx_len", known["context_length"])
            detail.setdefault("max_output_tokens", known["max_output_tokens"])
    if endpoint.get("context_length"):
        detail["ctx_len"] = endpoint["context_length"]
    if endpoint.get("max_output_tokens"):
        detail["max_output_tokens"] = endpoint["max_output_tokens"]
    capabilities = {"chat": True, "finetune": False, "remote": not local, "stream": True}
    if kind == "anthropic":
        # Current Claude models reject temperature/top_p/top_k; depth is set with effort.
        capabilities.update({"sampling": False, "effort": True, "reasoning": True})
        detail["refusal_fallback"] = endpoint.get("refusal_fallback", True)
    if oauth:
        capabilities["login"] = True
    return {
        "id": endpoint["id"], "name": endpoint["name"], "kind": kind,
        "kind_label": KIND_LABELS[kind], "source": "endpoint",
        "source_label": "Saved endpoint", "runtime": kind,
        "path": base_url or "api.anthropic.com", "absolute_path": "", "bytes": 0, "modified": 0,
        "available": available, "reason": reason, "detail": detail,
        "capabilities": capabilities,
        "finetune_reason": (
            "This model runs on a remote server, so its weights are not available locally. "
            "Use the provider's own fine-tuning service, or pick a downloadable model."
        ),
    }
