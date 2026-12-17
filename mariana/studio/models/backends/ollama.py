"""Ollama's native chat API (``/api/chat``), streamed as newline-delimited JSON."""

from __future__ import annotations

import json

from ...errors import UnavailableError, UpstreamError
from ..context import model_context, positive_int
from . import (
    canonical_calls,
    content_text,
    delta,
    done,
    native_tools,
    reasoning,
    tool_calls_text,
)
from .openai import open_json, read_json

TIMEOUT = 600


def _messages(messages: list[dict]) -> list[dict]:
    """Ollama wants a text content string plus an ``images`` base64 list."""
    converted = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            converted.append({"role": message["role"], "content": content})
            continue
        images = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            url = str((part.get("image_url") or {}).get("url") or "")
            if url.startswith("data:image/") and "," in url:
                images.append(url.split(",", 1)[1])
        entry = {"role": message["role"], "content": content_text(content)}
        if images:
            entry["images"] = images
        converted.append(entry)
    return converted


def api_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    for suffix in ("/api/chat", "/api"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    return f"{base}/api/{path}"


def connection(gateway, entry: dict) -> tuple[str, str, dict]:
    detail = entry.get("detail") or {}
    if entry["id"].startswith("endpoint:"):
        endpoint = gateway.endpoints.get(entry["id"])
        return endpoint["base_url"], endpoint["model"], dict(endpoint.get("headers") or {})
    return detail["base_url"], detail.get("model") or entry["name"], {}


def stream(gateway, entry, request):
    base_url, model, headers = connection(gateway, entry)
    options = {
        "temperature": request.temperature, "top_p": request.top_p,
        "num_predict": request.max_tokens,
    }
    if request.top_k:
        options["top_k"] = request.top_k
    if request.options.get("n_ctx"):
        try:
            options["num_ctx"] = int(request.options["n_ctx"])
        except (TypeError, ValueError):
            pass
    if request.options.get("seed") not in (None, ""):
        try:
            options["seed"] = int(request.options["seed"])
        except (TypeError, ValueError):
            pass
    payload = {"model": model, "messages": _messages(request.messages),
               "stream": True, "options": options}
    effort = str(request.options.get("reasoning_effort")
                 or request.options.get("effort") or "").strip().lower()
    if effort == "none":
        payload["think"] = False
    elif effort or request.options.get("show_reasoning"):
        payload["think"] = True
    response_format = request.options.get("response_format")
    if isinstance(response_format, str):
        response_format = {"type": response_format}
    if isinstance(response_format, dict):
        if response_format.get("type") == "json_object":
            payload["format"] = "json"
        elif response_format.get("type") == "json_schema":
            schema = response_format.get("json_schema")
            if isinstance(schema, dict):
                payload["format"] = schema.get("schema") or schema
    elif request.options.get("json_mode"):
        payload["format"] = "json"
    tools, aliases = native_tools(request.options.get("tools"))
    if tools:
        payload["tools"] = tools
    try:
        response = open_json(api_url(base_url, "chat"), payload, headers, timeout=TIMEOUT)
    except UpstreamError as error:
        message = str(error).lower()
        if "think" in message and "think" in payload:
            payload.pop("think", None)  # older Ollama servers do not know `think`
            response = open_json(api_url(base_url, "chat"), payload, headers, timeout=TIMEOUT)
        elif tools and "tool" in message:
            payload.pop("tools", None)  # older Ollama: keep the prompted JSON path
            response = open_json(api_url(base_url, "chat"), payload, headers, timeout=TIMEOUT)
        else:
            raise
    final: dict = {}
    finish = None
    slots = []
    seen = set()
    try:
        for raw in response:
            if request.cancelled.is_set():
                finish = "cancelled"
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except ValueError:
                continue
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                raise UpstreamError(f"Ollama error: {chunk['error']}")
            message = chunk.get("message") or {}
            if message.get("thinking"):
                yield reasoning(str(message["thinking"]))
            if message.get("content"):
                yield delta(str(message["content"]))
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                signature = json.dumps({"name": function.get("name"),
                                        "arguments": function.get("arguments")},
                                       sort_keys=True, default=str)
                if signature in seen:
                    continue
                seen.add(signature)
                slots.append({"name": function.get("name"),
                              "arguments": function.get("arguments")})
            if chunk.get("done") or "eval_count" in chunk:
                final = chunk
    finally:
        response.close()
    reason = final.get("done_reason")
    calls = canonical_calls(slots, aliases)
    if calls and finish != "cancelled":
        yield delta(tool_calls_text(calls))
        finish = "tool_calls"
    usage = {"prompt_tokens": int(final.get("prompt_eval_count") or 0),
             "completion_tokens": int(final.get("eval_count") or 0)}
    cached = int(final.get("prompt_eval_cached_count") or 0)
    if cached:
        usage["cached_tokens"] = cached
    yield done(
        usage=usage,
        prompt_format="ollama-chat",
        finish_reason=finish or ("length" if reason == "length" else "stop"),
    )


def list_models(base_url: str, headers: dict | None = None, timeout: float = 10) -> list[dict]:
    with open_json(api_url(base_url, "tags"), None, headers or {}, timeout=timeout) as response:
        body = read_json(response)
    models = body.get("models") if isinstance(body, dict) else None
    if not isinstance(models, list):
        raise UpstreamError("Ollama did not return a model list")
    return sorted(
        ({"id": str(item.get("name") or item.get("model")), "context_length": None}
         for item in models if isinstance(item, dict) and (item.get("name") or item.get("model"))),
        key=lambda model: model["id"].lower(),
    )


def context_length(base_url: str, model: str, headers: dict | None = None,
                   timeout: float = 2.5) -> int:
    """The architecture maximum from Ollama's ``/api/show``, when it reports one."""
    payload = {"model": str(model or "")}
    if not payload["model"]:
        return 0
    try:
        with open_json(api_url(base_url, "show"), payload, headers or {}, timeout=timeout) as response:
            body = read_json(response)
    except (UnavailableError, UpstreamError, OSError, ValueError):
        return 0
    if not isinstance(body, dict):
        return 0
    values = [positive_int(body.get("context_length")), model_context(body) or 0]
    return max(values)
