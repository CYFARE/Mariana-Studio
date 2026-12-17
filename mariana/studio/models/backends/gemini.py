"""Gemini chat through Google's Code Assist API (the Gemini CLI transport).

The Gemini subscription plans are not served by the public OpenAI-compatible
endpoint: Gemini CLI exchanges its Google login for a Code Assist project and
then streams ``generateContent`` payloads from ``cloudcode-pa.googleapis.com``.
This backend implements that transport, including the one-time project lookup
and onboarding, and leaves tools on Studio's prompted JSON path because the
canonical tool-call bridge is provider specific.

``Authorization: Bearer`` carries the OAuth access token from
:class:`mariana.studio.models.auth.ProviderAuth`.  Requests are plain JSON over
HTTPS; nothing here depends on the vendor SDK.
"""

from __future__ import annotations

import json
import os
import platform
import time
import urllib.error
import urllib.parse
import urllib.request

from ...errors import UnavailableError, UpstreamError
from ..catalog import ModelError
from . import delta, done, reasoning

DEFAULT_BASE = "https://cloudcode-pa.googleapis.com"
API_VERSION = "v1internal"
DEFAULT_MODEL = "gemini-4-hydrogen"
REQUEST_TIMEOUT = 300
PROJECT_TIMEOUT = 30
CLIENT_METADATA = {
    "ideType": "IDE_UNSPECIFIED",
    "platform": "PLATFORM_UNSPECIFIED",
    "pluginType": "GEMINI",
}
MODELS = [
    {"id": "gemini-4-carbon", "name": "Gemini 4 Carbon",
     "context_length": 1_048_576, "max_output_tokens": 65_536},
    {"id": "gemini-4-neon", "name": "Gemini 4 Neon",
     "context_length": 1_048_576, "max_output_tokens": 65_536},
    {"id": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen",
     "context_length": 1_048_576, "max_output_tokens": 65_536},
    {"id": "gemini-3.8-flash", "name": "Gemini 3.8 Flash",
     "context_length": 1_048_576, "max_output_tokens": 65_536},
]


def list_models() -> list[dict]:
    """The Gemini models Studio offers for a signed-in account."""
    return [dict(model) for model in MODELS]


def _base_url(endpoint: dict) -> str:
    return str(endpoint.get("base_url") or DEFAULT_BASE).rstrip("/")


def _headers(token: str, accept: str = "application/json") -> dict:
    user_agent = (f"GeminiCLI/{_version()} ({platform.system() or 'unknown'}; "
                  f"{platform.machine() or 'unknown'}; studio)")
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": accept,
        "User-Agent": user_agent,
    }


def _version() -> str:
    try:
        from .... import __version__
        return __version__
    except Exception:  # noqa: BLE001 - identity metadata is not worth failing a request
        return "0.0.0"


def _error_text(body: bytes) -> str:
    text = body.decode("utf-8", errors="replace")
    try:
        value = json.loads(text)
    except ValueError:
        return text[:600].strip() or "no details"
    error = value.get("error") if isinstance(value, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)[:600]
    if isinstance(error, str):
        return error[:600]
    return text[:600].strip() or "no details"


def _call(url: str, payload: dict | None, token: str, method: str = "POST",
          timeout: int = PROJECT_TIMEOUT, accept: str = "application/json") -> tuple[int, dict]:
    """One JSON call; returns the status and body instead of raising on 4xx."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, method=method if data is not None else "GET",
        headers=_headers(token, accept))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status_code = int(response.status)
            raw = response.read(4_000_000)
    except urllib.error.HTTPError as error:
        status_code = int(error.code)
        try:
            raw = error.read(2_000_000)
        except OSError:
            raw = b""
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise UnavailableError("Cannot reach Google Gemini; check the network connection.") from error
    try:
        value = json.loads(raw.decode("utf-8")) if raw else {}
    except (ValueError, UnicodeDecodeError):
        value = {"_raw": _error_text(raw)}
    return status_code, value if isinstance(value, dict) else {"value": value}


def _project_id(value) -> str:
    """A project id from the several shapes Code Assist returns."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("id", "name", "projectId", "cloudaicompanionProject"):
            found = _project_id(value.get(key))
            if found:
                return found
    return ""


def _tier_label(payload: dict) -> str:
    reasons = []
    for tier in payload.get("ineligibleTiers") or []:
        if isinstance(tier, dict) and tier.get("reasonMessage"):
            reasons.append(str(tier["reasonMessage"]))
    return "; ".join(reasons)[:400]


def _default_tier(payload: dict) -> dict:
    for tier in payload.get("allowedTiers") or []:
        if isinstance(tier, dict) and tier.get("isDefault"):
            return tier
    return {"id": "legacy-tier", "name": "legacy", "userDefinedCloudaicompanionProject": True}


def ensure_project(endpoint: dict, token: str, auth, cancelled) -> str:
    """The Code Assist project for this account, onboarding once if necessary.

    Google sometimes returns a managed project immediately.  New accounts must
    be onboarded first; that is a long-running operation which is polled here.
    The resolved project is cached in the credential metadata so later chats do
    not repeat the lookup.
    """
    cached = auth.metadata("gemini", "project") if auth is not None else ""
    if cached:
        return str(cached)
    environment = (os.environ.get("GOOGLE_CLOUD_PROJECT")
                   or os.environ.get("GOOGLE_CLOUD_PROJECT_ID") or "")
    base = _base_url(endpoint) + f"/{API_VERSION}"
    load_request = {"metadata": CLIENT_METADATA}
    if environment:
        load_request["cloudaicompanionProject"] = environment
    status_code, payload = _call(base + ":loadCodeAssist", load_request, token)
    if status_code in {401, 403}:
        raise UnavailableError(
            "Google rejected the Gemini sign-in; sign in again in Models → Add provider.")
    if status_code != 200:
        raise UpstreamError(
            f"Gemini could not read your plan (HTTP {status_code}): "
            f"{payload.get('_raw') or _error_text(json.dumps(payload).encode())}")
    project = _project_id(payload.get("cloudaicompanionProject"))
    if project:
        if auth is not None:
            auth.set_metadata("gemini", project=project)
        return project
    if payload.get("currentTier"):
        if environment:
            if auth is not None:
                auth.set_metadata("gemini", project=environment)
            return environment
        reasons = _tier_label(payload)
        detail = f" {reasons}" if reasons else ""
        raise UnavailableError(
            "Google did not return a Gemini project for this account. Set "
            "GOOGLE_CLOUD_PROJECT to a Google Cloud project id (string id, not a "
            f"project number) and try again.{detail}")
    tier = _default_tier(payload)
    tier_id = str(tier.get("id") or "legacy-tier")
    onboarding: dict = {"tierId": tier_id, "metadata": CLIENT_METADATA}
    if tier_id != "free-tier" and environment:
        onboarding["cloudaicompanionProject"] = environment
    status_code, operation = _call(base + ":onboardUser", onboarding, token)
    if status_code != 200:
        raise UpstreamError(
            f"Gemini could not finish account setup (HTTP {status_code}): "
            f"{operation.get('_raw') or _error_text(json.dumps(operation).encode())}")
    deadline = time.time() + 40
    while operation.get("name") and not operation.get("done") and time.time() < deadline:
        if cancelled is not None and cancelled.wait(2.0):
            raise ModelError("Gemini setup was cancelled")
        operation_url = f"{base}/{str(operation['name']).lstrip('/')}"
        status_code, operation = _call(operation_url, None, token, method="GET")
        if status_code != 200:
            raise UpstreamError(
                f"Gemini account setup failed (HTTP {status_code}): "
                f"{operation.get('_raw') or 'try again'}")
    response = operation.get("response") if isinstance(operation.get("response"), dict) else {}
    project = _project_id(response.get("cloudaicompanionProject")) or environment
    if not project:
        reasons = _tier_label(payload)
        detail = f" {reasons}" if reasons else ""
        raise UnavailableError(
            "Gemini did not return a managed project. Set GOOGLE_CLOUD_PROJECT to a "
            f"Google Cloud project id and try again.{detail}")
    if auth is not None:
        auth.set_metadata("gemini", project=project, tier=tier_id)
    return project


def _image_part(url: str) -> dict | None:
    if not url.startswith("data:image/") or "," not in url:
        return None
    header, data = url.split(",", 1)
    mime = header[5:].split(";", 1)[0] or "image/png"
    return {"inlineData": {"mimeType": mime, "data": data}}


def _parts(content) -> list[dict]:
    if not isinstance(content, list):
        text = "" if content is None else str(content)
        return [{"text": text}] if text else []
    parts: list[dict] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "image_url":
            url = str((item.get("image_url") or {}).get("url") or "")
            image = _image_part(url)
            if image:
                parts.append(image)
            continue
        text = str(item.get("text") or "")
        if text:
            parts.append({"text": text})
    return parts


def contents_for(messages: list[dict]) -> tuple[str, list[dict]]:
    """Split a chat request into a system instruction and Gemini contents."""
    system: list[str] = []
    contents: list[dict] = []

    def append(role: str, parts: list[dict]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for message in messages:
        role = message.get("role")
        if role == "system":
            text = "".join(part.get("text", "") for part in _parts(message.get("content")))
            if text:
                system.append(text)
            continue
        if role == "tool":
            text = "".join(part.get("text", "") for part in _parts(message.get("content")))
            if text:
                append("user", [{"text": "Tool result:\n" + text}])
            continue
        parts = _parts(message.get("content"))
        if role == "assistant" and message.get("tool_calls") and not parts:
            calls = [call.get("function", {}) for call in message["tool_calls"]
                     if isinstance(call, dict)]
            text = json.dumps({"calls": calls}, ensure_ascii=False, default=str)
            if text:
                parts = [{"text": text}]
        append("model" if role == "assistant" else "user", parts)
    while contents and contents[0]["role"] == "model":
        contents.pop(0)
    return "\n\n".join(system).strip(), contents


GEMINI_THINKING_LEVELS = {
    "minimal": "low", "low": "low", "medium": "medium",
    "high": "high", "xhigh": "high", "max": "high", "ultra": "high",
}


def _generation_config(request, model: str = "") -> dict:
    config = {
        "temperature": max(0.0, min(2.0, float(request.temperature))),
        "topP": max(0.0, min(1.0, float(request.top_p))),
        "maxOutputTokens": int(request.max_tokens),
    }
    if request.top_k:
        config["topK"] = int(request.top_k)
    thinking: dict = {}
    if request.options.get("show_reasoning"):
        thinking["includeThoughts"] = True
    effort = str(request.options.get("reasoning_effort")
                 or request.options.get("effort") or "").strip().lower()
    if str(model or "").lower().startswith("gemini-2.5"):
        if effort == "none":
            thinking["thinkingBudget"] = 0
    elif effort in GEMINI_THINKING_LEVELS:
        thinking["thinkingLevel"] = GEMINI_THINKING_LEVELS[effort]
    if thinking:
        config["thinkingConfig"] = thinking
    return config


def _usage(metadata: dict) -> dict:
    prompt = int(metadata.get("promptTokenCount") or 0)
    output = int(metadata.get("candidatesTokenCount") or 0)
    thoughts = int(metadata.get("thoughtsTokenCount") or 0)
    cached = int(metadata.get("cachedContentTokenCount") or 0)
    counts = {"prompt_tokens": prompt, "completion_tokens": output + thoughts}
    if cached:
        counts["cached_tokens"] = cached
    return counts


def _finish_reason(reason: str) -> str:
    return {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "stop",
        "RECITATION": "stop",
        "BLOCKLIST": "stop",
        "PROHIBITED_CONTENT": "stop",
        "SPII": "stop",
        "OTHER": "stop",
    }.get(str(reason or "").upper(), str(reason or "stop").lower())


def stream(gateway, entry, request):
    endpoint = gateway.endpoints.get(entry["id"])
    provider = endpoint.get("auth_provider") or endpoint.get("provider") or "gemini"
    resolver = getattr(gateway, "_oauth_token", None)
    token = resolver(endpoint) if callable(resolver) else gateway.auth.access_token(provider)
    project = ensure_project(endpoint, token, gateway.auth, request.cancelled)
    model = endpoint.get("model") or DEFAULT_MODEL
    system, contents = contents_for(request.messages)
    if not contents:
        raise ModelError("Enter a message first")
    body: dict = {
        "project": project,
        "model": model,
        "request": {
            "contents": contents,
            "generationConfig": _generation_config(request, model),
        },
    }
    if system:
        body["request"]["systemInstruction"] = {"parts": [{"text": system}]}
    url = _base_url(endpoint) + f"/{API_VERSION}:streamGenerateContent?alt=sse"
    data = json.dumps(body).encode("utf-8")
    http_request = urllib.request.Request(
        url, data=data, method="POST", headers=_headers(token, "text/event-stream"))
    response = None
    try:
        response = urllib.request.urlopen(http_request, timeout=REQUEST_TIMEOUT)
    except urllib.error.HTTPError as error:
        detail = _error_text(error.read(2_000_000))
        if error.code in {401, 403}:
            raise UnavailableError(
                "Google rejected the Gemini sign-in or this project; sign in again in "
                "Models → Add provider, or check GOOGLE_CLOUD_PROJECT.") from error
        raise UpstreamError(
            f"Gemini returned HTTP {error.code}: {detail}",
            detail={"status": error.code, "body": detail}) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise UnavailableError("Cannot reach Google Gemini; check the network connection.") from error

    usage_metadata: dict = {}
    finish = None
    notice = ""
    try:
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" not in content_type:
            raw = response.read(4_000_000)
            try:
                single = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as error:
                raise UpstreamError("Gemini returned non-JSON data") from error
            for event in _events(single, request):
                if event.get("_usage"):
                    usage_metadata = event["_usage"]
                    continue
                if event.get("_finish"):
                    finish = event["_finish"]
                    continue
                if event.get("_notice"):
                    notice = event["_notice"]
                    continue
                yield event
        else:
            for raw in response:
                if request.cancelled.is_set():
                    finish = "CANCELLED"
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                text = line[5:].strip()
                if not text or text == "[DONE]":
                    continue
                try:
                    chunk = json.loads(text)
                except ValueError:
                    continue
                for event in _events(chunk, request):
                    if event.get("_usage"):
                        usage_metadata = event["_usage"]
                        continue
                    if event.get("_finish"):
                        finish = event["_finish"]
                        continue
                    if event.get("_notice"):
                        notice = event["_notice"]
                        continue
                    yield event
    finally:
        try:
            response.close()
        except OSError:
            pass
    if finish == "CANCELLED":
        yield done(usage=_usage(usage_metadata), prompt_format="gemini-code-assist",
                   finish_reason="cancelled")
        return
    result = {
        "usage": _usage(usage_metadata),
        "prompt_format": "gemini-code-assist",
        "finish_reason": _finish_reason(finish),
    }
    if notice:
        result["notice"] = notice
    yield done(**result)


def _events(chunk: dict, request):
    """Studio events from one Code Assist SSE payload."""
    payload = chunk.get("response") if isinstance(chunk.get("response"), dict) else chunk
    metadata = payload.get("usageMetadata") if isinstance(payload, dict) else None
    if isinstance(metadata, dict):
        yield {"_usage": metadata}
    feedback = payload.get("promptFeedback") if isinstance(payload, dict) else None
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        yield {"_notice": (
            "Gemini blocked the prompt before answering "
            f"({str(feedback.get('blockReason')).replace('_', ' ').lower()}).")}
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(candidates, list):
        return
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        for part in parts if isinstance(parts, list) else []:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if text:
                if part.get("thought"):
                    yield reasoning(str(text))
                else:
                    yield delta(str(text))
        reason = candidate.get("finishReason")
        if reason:
            yield {"_finish": str(reason)}
            if str(reason).upper() in {"SAFETY", "RECITATION", "BLOCKLIST",
                                       "PROHIBITED_CONTENT", "SPII"}:
                yield {"_notice": (
                    "Gemini stopped the response for a safety reason "
                    f"({str(reason).replace('_', ' ').lower()}).")}
