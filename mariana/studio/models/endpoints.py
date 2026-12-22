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

from ...agents.envguard import is_secret_name
from ...workspace import endpoints_path, read_json, write_json
from ..vault import SecretVault
from .catalog import KIND_LABELS, ModelError, has_module
from .context import model_context, model_output_tokens, positive_int

ENDPOINT_KINDS = ("openai", "ollama", "anthropic", "gemini")
ENDPOINT_AUTH = ("api_key", "oauth")
OUTPUT_TOKEN_FIELDS = ("max_tokens", "max_output_tokens", "max_completion_tokens")
CAPABILITY_KEYS = ("tools", "images", "parallel_tool_calls", "prompt_cache_key",
                   "chat_completions", "interleaved_reasoning", "max_tokens_parameter",
                   "transcription", "audio_input")
CAPABILITY_DEFAULTS = {
    "tools": True, "images": True, "parallel_tool_calls": False,
    "prompt_cache_key": True, "chat_completions": True,
    "interleaved_reasoning": False, "max_tokens_parameter": True,
    "transcription": False, "audio_input": False,
}
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
REASONING_OUTPUT_TOKENS = 65_536
MAX_ENDPOINT_OUTPUT_TOKENS = 393_216
DEEPSEEK_CONTEXT_TOKENS = 1_048_576
ANTHROPIC_HINT = "pip install anthropic"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_ID_PATTERN = re.compile(r"endpoint:[a-z0-9][a-z0-9-]{0,80}")

# ``local`` presets need no key.  Cloud presets name the conventional environment
# variable so a key that is already exported works without being stored.  Model
# lists are fetched live from the provider ("Fetch models"); Anthropic, Kimi
# and DeepSeek also ship suggestions for their current line-ups.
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
     "default_model": "k3.1-pro",
     "models": ["k3.1-pro", "k3.1-pro-highspeed",
                "kimi-for-coding", "kimi-for-coding-highspeed"],
     "note": "Kimi Code plans accept an API key or the Kimi sign-in; overseas "
             "accounts use https://api.kimi.ai/coding/v1."},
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
     "base_url": "https://api.together.ai/v1", "key_env": "TOGETHER_API_KEY"},
    {"id": "fireworks", "name": "Fireworks AI", "kind": "openai", "local": False,
     "base_url": "https://api.fireworks.ai/inference/v1", "key_env": "FIREWORKS_API_KEY"},
    {"id": "deepseek", "name": "DeepSeek", "kind": "openai", "local": False,
     "base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY",
     "default_model": "deepseek-flash",
     "models": ["deepseek-flash", "deepseek-v4-pro"],
     "note": "Thinking is on by default (high); native tools, vision on deepseek-flash and automatic context caching."},
    {"id": "xai", "name": "xAI", "kind": "openai", "local": False,
     "base_url": "https://api.x.ai/v1", "key_env": "XAI_API_KEY"},
    {"id": "cerebras", "name": "Cerebras", "kind": "openai", "local": False,
     "base_url": "https://api.cerebras.ai/v1", "key_env": "CEREBRAS_API_KEY"},
    {"id": "huggingface", "name": "Hugging Face Inference", "kind": "openai", "local": False,
     "base_url": "https://router.huggingface.co/v1", "key_env": "HF_TOKEN"},
    {"id": "custom", "name": "Custom OpenAI-compatible", "kind": "openai", "local": False,
     "base_url": "", "key_env": ""},
]
_SECRET_ENDPOINT_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key",
    "api-key", "x-auth-token", "x-goog-api-key",
})
DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://cloudcode-pa.googleapis.com",
    "ollama": DEFAULT_OLLAMA_URL,
}


def endpoint_origin(kind: str, base_url: str) -> tuple[str, str, int] | None:
    """The scheme/host/port an endpoint talks to, resolving provider defaults."""
    value = str(base_url or "").strip() or DEFAULT_BASE_URLS.get(str(kind or ""), "")
    try:
        parsed = urllib.parse.urlparse(value)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return (parsed.scheme.lower(), parsed.hostname.lower().rstrip("."), port)


def same_endpoint_origin(old_kind: str, old_url: str, new_kind: str, new_url: str) -> bool:
    old = endpoint_origin(old_kind, old_url)
    return old is not None and old == endpoint_origin(new_kind, new_url)


def _secret_endpoint_header(name: str) -> bool:
    key = str(name or "").strip().lower()
    return key in _SECRET_ENDPOINT_HEADERS or is_secret_name(key)


def _provider_key_origins() -> dict[str, set[tuple[str, str, int]]]:
    origins: dict[str, set[tuple[str, str, int]]] = {}
    for preset in PROVIDERS:
        name = str(preset.get("key_env") or "")
        if not name:
            continue
        origin = endpoint_origin(str(preset.get("kind") or ""),
                                 str(preset.get("base_url") or ""))
        if origin is not None:
            origins.setdefault(name, set()).add(origin)
    return origins


_PROVIDER_KEY_ORIGINS = _provider_key_origins()


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return bool(default)


def normalize_reasoning_effort(value, *, strict: bool = False) -> str:
    """Validate the reasoning depth saved on an endpoint."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if text in REASONING_EFFORTS:
        return text
    if strict:
        raise ModelError(
            "reasoning_effort must be one of: " + ", ".join(REASONING_EFFORTS) +
            " (or blank for the provider default)")
    return ""


KIMI_CONTEXT_TOKENS = 1_048_576
KIMI_SHORT_CONTEXT_TOKENS = 262_144


def _is_kimi_model(model: str, provider: str = "") -> bool:
    """Kimi platform ids (kimi-k3…, kimi-k2.6) and Kimi Code ids (k3.1-pro…)."""
    lower = str(model or "").strip().lower()
    return (
        str(provider or "").strip().lower() == "kimi"
        or lower.startswith(("kimi-", "moonshot-"))
        or lower == "k3" or lower.startswith(("k3.", "k3-"))
    )


def _kimi_context(model: str) -> int:
    lower = str(model or "").strip().lower()
    short = (
        "256k" in lower
        or ("for-coding" in lower and "highspeed" in lower)
        or "k2.6" in lower or "k2.7" in lower
    )
    return KIMI_SHORT_CONTEXT_TOKENS if short else KIMI_CONTEXT_TOKENS


def _family_profile(model: str, kind: str, provider: str
                    ) -> tuple[int, str, dict[str, bool]]:
    """Known model-family defaults for output room and capabilities."""
    lower = str(model or "").lower()
    provider_lower = str(provider or "").lower()
    if "deepseek" in lower or provider_lower == "deepseek":
        # DeepSeek's Chat Completions API uses max_tokens, enables thinking at
        # high effort by default, exposes automatic prefix caching without a
        # prompt-cache key, and only serves vision on the Flash model.
        pro = "v4-pro" in lower or lower.endswith("-pro")
        return REASONING_OUTPUT_TOKENS, "high", {
            "tools": True, "images": not pro, "parallel_tool_calls": False,
            "prompt_cache_key": False, "chat_completions": True,
            "interleaved_reasoning": True, "max_tokens_parameter": True,
        }
    if _is_kimi_model(lower, provider_lower):
        # Kimi K3/K3.1 and Kimi Code models always think with top-level
        # reasoning_effort (low/high/max), prefer max_completion_tokens over the
        # deprecated max_tokens, and reject custom sampling values.
        return 131_072, "high", {
            "tools": True, "images": True, "parallel_tool_calls": False,
            "prompt_cache_key": True, "chat_completions": True,
            "interleaved_reasoning": True, "max_tokens_parameter": False,
        }
    if (lower.startswith(("o1", "o3", "o4")) or "gpt-5" in lower
            or "gpt5" in lower or "gpt-6" in lower or "gpt6" in lower):
        return 100_000, "high", {
            "parallel_tool_calls": True, "prompt_cache_key": True,
            "interleaved_reasoning": True,
        }
    if lower.startswith("gemini-"):
        return 0, "", {"interleaved_reasoning": True}
    if "reasoner" in lower or "thinking" in lower or lower.endswith("-r1"):
        return REASONING_OUTPUT_TOKENS, "high", {
            "parallel_tool_calls": True, "interleaved_reasoning": True,
        }
    return 0, "", {}


def _metadata_capabilities(metadata: dict) -> dict[str, bool]:
    raw = metadata.get("capabilities") if isinstance(metadata.get("capabilities"), dict) else {}
    found: dict[str, bool] = {}
    for key in CAPABILITY_KEYS:
        if key in raw:
            found[key] = _as_bool(raw[key], CAPABILITY_DEFAULTS[key])
        elif isinstance(metadata.get(key), bool):
            found[key] = bool(metadata[key])
    supported = metadata.get("supported_parameters")
    if isinstance(supported, list):
        names = {str(item).strip().lower() for item in supported if str(item).strip()}
        if names & {"tools", "function_calling", "functions"}:
            found.setdefault("tools", True)
        if "parallel_tool_calls" in names:
            found.setdefault("parallel_tool_calls", True)
        if names & {"reasoning", "include_reasoning", "reasoning_effort"}:
            found.setdefault("interleaved_reasoning", True)
    reasoning = metadata.get("reasoning")
    if isinstance(reasoning, dict) and reasoning:
        found.setdefault("interleaved_reasoning", True)
    architecture = metadata.get("architecture") if isinstance(metadata.get("architecture"), dict) else {}
    for source in (architecture, metadata):
        for key in ("input_modalities", "modalities"):
            values = source.get(key)
            if isinstance(values, list):
                names = {str(item).strip().lower() for item in values}
                if names:
                    found.setdefault("images", bool(names & {"image", "images", "vision"}))
                    if names & {"audio", "speech"}:
                        found.setdefault("audio_input", True)
    for key in ("supported_endpoints", "endpoints"):
        values = metadata.get(key)
        if isinstance(values, list):
            names = {str(item).strip().lower() for item in values}
            if names & {"audio/transcriptions", "/audio/transcriptions"}:
                found.setdefault("transcription", True)
    return found


def _audio_capabilities(model: str) -> dict[str, bool]:
    lower = str(model or "").strip().lower()
    if not lower:
        return {}
    found: dict[str, bool] = {}
    if any(marker in lower for marker in (
            "whisper", "transcribe", "speech-to-text", "speech_to_text",
            "voxtral-mini", "stt-")):
        found["transcription"] = True
    elif any(marker in lower for marker in (
            "gpt-4o-audio", "gpt-4o-mini-audio", "audio-preview", "qwen2-audio",
            "qwen2.5-audio", "qwen3-audio", "qwen-omni", "qwen2.5-omni",
            "qwen3-omni", "phi-4-multimodal", "voxtral-small")):
        found["audio_input"] = True
    return found


def _capability_defaults(model: str, kind: str, provider: str) -> dict[str, bool]:
    _, _, family = _family_profile(model, kind, provider)
    defaults = {**CAPABILITY_DEFAULTS, **_audio_capabilities(model), **family}
    if "prompt_cache_key" not in family and str(provider or "").strip().lower() != "openai":
        # Other compatible providers cache prefixes automatically; keep the
        # OpenAI-only routing field off unless the profile or user enables it.
        defaults["prompt_cache_key"] = False
    return defaults


def clean_capabilities(value, *, model: str = "", kind: str = "openai",
                       provider: str = "") -> dict[str, bool]:
    """Merge explicit capability flags over the model-family defaults."""
    capabilities = _capability_defaults(model, kind, provider)
    raw = value if isinstance(value, dict) else {}
    for key in CAPABILITY_KEYS:
        if key in raw:
            capabilities[key] = _as_bool(raw[key], capabilities[key])
    return capabilities


def suggest_model_settings(model_id: str, *, kind: str = "openai", provider: str = "",
                           metadata: dict | None = None) -> dict:
    """Best-known endpoint settings for one model selected in the UI."""
    meta = metadata if isinstance(metadata, dict) else {}
    lower = str(model_id or meta.get("id") or meta.get("name") or "").strip()
    provider_lower = str(provider or "").strip().lower()
    family_output, family_effort, family_caps = _family_profile(
        lower, kind, provider_lower)
    suggestion: dict = {}
    context = model_context(meta)
    if not context and ("deepseek" in lower or provider_lower == "deepseek"):
        context = DEEPSEEK_CONTEXT_TOKENS
    elif not context and _is_kimi_model(lower, provider_lower):
        context = _kimi_context(lower)
    if context:
        suggestion["context_length"] = context
    limits = {key: positive_int(meta.get(key)) for key in OUTPUT_TOKEN_FIELDS}
    best_output = max([model_output_tokens(meta), family_output, *limits.values()])
    if best_output > 0:
        suggestion["max_output_tokens"] = min(best_output, MAX_ENDPOINT_OUTPUT_TOKENS)
        for key in ("max_tokens", "max_completion_tokens"):
            if limits[key] > 0:
                suggestion[key] = min(limits[key], MAX_ENDPOINT_OUTPUT_TOKENS)
    effort_meta = meta.get("effort") if isinstance(meta.get("effort"), dict) else {}
    reasoning_meta = meta.get("reasoning") if isinstance(meta.get("reasoning"), dict) else {}
    effort = normalize_reasoning_effort(
        meta.get("reasoning_effort") or meta.get("default_reasoning_effort")
        or effort_meta.get("default_level") or reasoning_meta.get("default_effort")
        or family_effort)
    if effort:
        suggestion["reasoning_effort"] = effort
    explicit_caps = _metadata_capabilities(meta)
    if family_caps or explicit_caps or _audio_capabilities(lower):
        suggestion["capabilities"] = {
            **_capability_defaults(lower, kind, provider_lower), **explicit_caps}
    return suggestion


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


def _env_key_allowed(name: str, endpoint: dict) -> bool:
    """Only send an environment key to the host it belongs to.

    Provider presets bind their conventional environment variable to their own
    origin.  Other secret-shaped variable names are never forwarded to a
    caller-supplied endpoint URL, so configuring a base URL cannot exfiltrate
    ``OPENAI_API_KEY``, ``AWS_SECRET_ACCESS_KEY`` and similar values.
    """
    origin = endpoint_origin(str(endpoint.get("kind") or ""),
                             str(endpoint.get("base_url") or ""))
    bound = _PROVIDER_KEY_ORIGINS.get(name)
    if bound is not None:
        return origin in bound
    return not is_secret_name(name)


def resolve_key(endpoint: dict) -> str:
    """The API key for an endpoint: stored key first, then its environment variable."""
    key = endpoint.get("api_key")
    if not key and endpoint.get("api_key_env"):
        name = str(endpoint["api_key_env"])
        if _env_key_allowed(name, endpoint):
            key = os.environ.get(name, "")
    return key or ""


def _clean_api_path(value) -> str:
    """A chat-completions path relative to the configured endpoint origin."""
    path = str(value or "").strip()
    if not path:
        return ""
    if (len(path) > 1_000 or "\\" in path
            or any(ord(char) < 0x20 or ord(char) == 0x7f for char in path)):
        raise ModelError("api_path must be a relative path on the endpoint server")
    parsed = urllib.parse.urlparse(path)
    if parsed.scheme or parsed.netloc or path.startswith("//"):
        raise ModelError("api_path must be a relative path, not a full URL")
    return path


class EndpointStore:
    """Small JSON store for remote model endpoints."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = endpoints_path(self.root)
        self.vault = SecretVault(self.root)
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
        if isinstance(data, list) and data:
            data = self.vault.unprotect(data)
        entries = ([entry for entry in data if isinstance(entry, dict)]
                   if isinstance(data, list) else [])
        if signature is not None:
            with self._lock:
                self._cache = (signature, entries)
        return [dict(entry) for entry in entries]

    def save(self, entries: list[dict]) -> None:
        write_json(self.path, self.vault.protect(entries))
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
        existing = self.load()
        identifier = endpoint_id(config.get("id") or name)
        previous = next((item for item in existing if item.get("id") == identifier), None)
        keeps_origin = bool(previous and same_endpoint_origin(
            str(previous.get("kind") or ""), str(previous.get("base_url") or ""),
            kind, base_url))
        same_model = bool(previous and previous.get("model") == model)
        provider = str(config.get("provider") or config.get("auth_provider") or "").strip()[:40]
        host = urllib.parse.urlparse(base_url).hostname or ""
        if not provider and (host == "api.deepseek.com"
                             or host.endswith(".deepseek.com")):
            provider = "deepseek"
        suggestion = suggest_model_settings(model, kind=kind, provider=provider)
        entry = {
            "id": identifier,
            "kind": kind,
            "name": name,
            "provider": provider,
            "auth": auth_mode,
            "base_url": base_url,
            "model": model,
            "api_path": _clean_api_path(config.get("api_path")),
            "api_key_env": str(config.get("api_key_env") or "").strip(),
            "headers": {str(key): str(value) for key, value in headers.items()},
        }
        if keeps_origin and isinstance(previous.get("headers"), dict):
            # Secret headers are write-only to the browser: an update that omits
            # them (or sends a blank value) keeps the stored credential only for
            # the endpoint's original origin.
            for header_name, header_value in previous["headers"].items():
                if _secret_endpoint_header(header_name) \
                        and not str(entry["headers"].get(header_name) or "").strip():
                    entry["headers"][header_name] = str(header_value)
        if auth_mode == "oauth":
            entry["auth_provider"] = auth_provider
        context_value = positive_int(config.get("context_length"))
        if not context_value and same_model:
            context_value = positive_int(previous.get("context_length"))
        if not context_value:
            context_value = positive_int(suggestion.get("context_length"))
        if context_value:
            entry["context_length"] = context_value
        limits: dict[str, int] = {}
        for key in OUTPUT_TOKEN_FIELDS:
            raw = config.get(key) if key in config else (
                previous.get(key) if same_model else None)
            value = positive_int(raw)
            if value:
                limits[key] = min(value, MAX_ENDPOINT_OUTPUT_TOKENS)
        effective_output = max(limits.values(), default=0) or min(
            positive_int(suggestion.get("max_output_tokens")), MAX_ENDPOINT_OUTPUT_TOKENS)
        for key, value in limits.items():
            entry[key] = value
        if effective_output:
            entry["max_output_tokens"] = effective_output
        if "reasoning_effort" in config:
            effort = normalize_reasoning_effort(config.get("reasoning_effort"), strict=True)
            if not effort:  # blank means automatic: use the model profile
                effort = normalize_reasoning_effort(suggestion.get("reasoning_effort"))
        elif same_model:
            effort = normalize_reasoning_effort(previous.get("reasoning_effort"))
            if not effort:
                effort = normalize_reasoning_effort(suggestion.get("reasoning_effort"))
        else:
            effort = normalize_reasoning_effort(suggestion.get("reasoning_effort"))
        if effort:
            entry["reasoning_effort"] = effort
        if "capabilities" in config:
            if not isinstance(config.get("capabilities"), dict):
                raise ModelError("capabilities must be an object of boolean flags")
            capabilities = clean_capabilities(
                config.get("capabilities"), model=model, kind=kind, provider=provider)
        elif same_model:
            capabilities = clean_capabilities(
                previous.get("capabilities"), model=model, kind=kind, provider=provider)
        else:
            capabilities = clean_capabilities(
                suggestion.get("capabilities"), model=model, kind=kind, provider=provider)
        entry["capabilities"] = capabilities
        if kind == "anthropic":
            entry["refusal_fallback"] = config.get("refusal_fallback", True) is not False
        key = str(config.get("api_key") or "").strip()
        if key:
            entry["api_key"] = key
        elif previous and previous.get("api_key") and not config.get("clear_api_key") \
                and keeps_origin:
            # A stored key is bound to its origin: changing the base URL to a
            # different host must not forward the old credential there.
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
            clean = {key: value for key, value in entry.items()
                     if key not in {"api_key", "headers"}}
            headers = entry.get("headers")
            clean["headers"] = {}
            clean["has_secret_headers"] = False
            if isinstance(headers, dict):
                visible = {}
                hidden = False
                for name, value in headers.items():
                    if _secret_endpoint_header(name):
                        hidden = True
                    else:
                        visible[str(name)] = value
                clean["headers"] = visible
                clean["has_secret_headers"] = hidden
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
    has_key = bool(resolve_key(endpoint))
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
    suggestion = suggest_model_settings(
        endpoint.get("model"), kind=kind, provider=endpoint.get("provider") or "")
    if endpoint.get("context_length"):
        detail["ctx_len"] = endpoint["context_length"]
    elif positive_int(suggestion.get("context_length")):
        detail["ctx_len"] = positive_int(suggestion["context_length"])
    limits = [positive_int(endpoint.get(key)) for key in OUTPUT_TOKEN_FIELDS]
    effective_output = max([*limits, positive_int(endpoint.get("max_output_tokens")),
                            positive_int(suggestion.get("max_output_tokens"))])
    if effective_output:
        detail["max_output_tokens"] = min(effective_output, MAX_ENDPOINT_OUTPUT_TOKENS)
    for key in ("max_tokens", "max_completion_tokens"):
        if positive_int(endpoint.get(key)):
            detail[key] = positive_int(endpoint.get(key))
    effort = normalize_reasoning_effort(
        endpoint.get("reasoning_effort") or suggestion.get("reasoning_effort"))
    if effort:
        detail["reasoning_effort"] = effort
    endpoint_caps = clean_capabilities(
        endpoint.get("capabilities") or suggestion.get("capabilities"),
        model=endpoint.get("model") or "", kind=kind,
        provider=endpoint.get("provider") or "")
    detail["capabilities"] = endpoint_caps
    capabilities = {
        "chat": bool(endpoint_caps.get("chat_completions", True)),
        "finetune": False, "remote": not local, "stream": True,
        **{key: endpoint_caps[key] for key in CAPABILITY_KEYS},
    }
    if effort or endpoint_caps.get("interleaved_reasoning"):
        capabilities.update({"effort": True, "reasoning": True})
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
