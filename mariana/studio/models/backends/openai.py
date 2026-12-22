"""OpenAI-compatible HTTP servers: cloud providers and local runtimes alike.

Streams ``/chat/completions`` with server-sent events and degrades gracefully:
servers that ignore ``stream`` and answer with one JSON document still work,
and parameters a provider rejects are dropped or renamed and the call retried.
"""

from __future__ import annotations

import http.client
import json
import select
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from ...errors import UnavailableError, UpstreamError
from ..context import model_context, model_output_tokens, positive_int
from ..endpoints import resolve_key
from . import (
    canonical_calls,
    content_text,
    delta,
    done,
    native_tools,
    reasoning,
    tool_calls_text,
)

TIMEOUT = 300
MAX_PARAMETER_RETRIES = 3
# Keep-alive pool for OpenAI-compatible providers.  A swarm of dozens of
# members otherwise performs a fresh TCP + TLS handshake for every model turn;
# reusing an idle HTTP/1.1 connection removes that cost from the critical path.
_MAX_IDLE_CONNECTIONS = 32
_IDLE_SECONDS = 90.0
_POOL_LOCK = threading.Lock()
_CONNECTIONS: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
_SSL_LOCK = threading.Lock()
_SSL_CONTEXT: ssl.SSLContext | None = None
_ORIGINAL_URLOPEN = urllib.request.urlopen
DEEPSEEK_EFFORT_MAP = {
    "minimal": "low", "low": "low", "medium": "high", "high": "high",
    "xhigh": "high", "max": "max", "ultra": "max",
}
KIMI_EFFORT_MAP = {
    "minimal": "low", "low": "low", "medium": "high", "high": "high",
    "xhigh": "max", "max": "max", "ultra": "max",
}


def is_deepseek(model: str, options: dict | None = None) -> bool:
    """Whether a request targets DeepSeek's Chat Completions API."""
    options = options if isinstance(options, dict) else {}
    provider = str(options.get("provider") or "").strip().lower()
    return provider == "deepseek" or str(model or "").strip().lower().startswith("deepseek-")


def is_kimi(model: str, options: dict | None = None) -> bool:
    """Whether a request targets a Kimi platform or Kimi Code model."""
    options = options if isinstance(options, dict) else {}
    provider = str(options.get("provider") or "").strip().lower()
    lower = str(model or "").strip().lower()
    return (provider == "kimi" or lower.startswith(("kimi-", "moonshot-"))
            or lower == "k3" or lower.startswith(("k3.", "k3-")))


def _kimi_name(model: str) -> str:
    lower = str(model or "").strip().lower()
    return lower[5:] if lower.startswith("kimi-") else lower


def _kimi_reasoning_options(model: str, options: dict, payload: dict) -> None:
    """Kimi K3/K3.1/K2.8 use reasoning_effort; K2.6/K2.7 use thinking."""
    effort = str(options.get("reasoning_effort") or options.get("effort") or "").strip().lower()
    name = _kimi_name(model)
    if name.startswith("k2.6"):
        if effort == "none":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["thinking"] = {"type": "enabled", "keep": "all"}
        return
    if name.startswith("k2.7") or "for-coding-highspeed" in name:
        # K2.7 always thinks and accepts no effort or disabled toggle.
        return
    mapped = KIMI_EFFORT_MAP.get(effort)
    if mapped:
        payload["reasoning_effort"] = mapped


def _kimi_messages(model: str, messages: list[dict], options: dict) -> list[dict]:
    """Replay reasoning_content on assistant turns; K2.6 drops it when thinking is off."""
    effort = str(options.get("reasoning_effort") or options.get("effort") or "").strip().lower()
    keep = not (_kimi_name(model).startswith("k2.6") and effort == "none")
    prepared = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        item = dict(message)
        if item.get("role") != "assistant" or not keep:
            item.pop("reasoning_content", None)
        prepared.append(item)
    return prepared


def _openai_uses_developer_role(model: str) -> bool:
    """OpenAI's reasoning families prefer the developer role over system."""
    lower = str(model or "").strip().lower()
    return (lower.startswith(("o1", "o3", "o4")) or "gpt-5" in lower
            or "gpt5" in lower or "gpt-6" in lower or "gpt6" in lower)


def _deepseek_reasoning_options(options: dict, payload: dict) -> None:
    """Apply DeepSeek's thinking toggle and mapped reasoning_effort values."""
    thinking = options.get("thinking")
    explicit = ""
    if isinstance(thinking, dict):
        explicit = str(thinking.get("type") or "").strip().lower()
    elif isinstance(thinking, bool):
        explicit = "enabled" if thinking else "disabled"
    elif isinstance(thinking, str):
        explicit = thinking.strip().lower()
    if explicit not in {"enabled", "disabled"}:
        explicit = ""
    effort = str(options.get("reasoning_effort") or options.get("effort") or "").strip().lower()
    if explicit == "disabled" or (not explicit and effort == "none"):
        payload["thinking"] = {"type": "disabled"}
        return
    if explicit == "enabled":
        payload["thinking"] = {"type": "enabled"}
    mapped = DEEPSEEK_EFFORT_MAP.get(effort)
    if mapped and not (explicit == "enabled" and effort == "none"):
        payload["reasoning_effort"] = mapped


def _deepseek_messages(messages: list[dict], with_tools: bool) -> list[dict]:
    """Replay reasoning_content on every assistant turn when tools are sent.

    DeepSeek returns 400 if a tool-carrying request omits reasoning_content on
    an earlier assistant message.  Without tools the field is ignored, so it is
    dropped to keep that context lean.
    """
    prepared = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        item = dict(message)
        if item.get("role") == "assistant":
            reasoning_text = item.get("reasoning_content")
            if with_tools:
                item["reasoning_content"] = (reasoning_text
                                             if isinstance(reasoning_text, str) else "")
            else:
                item.pop("reasoning_content", None)
        else:
            item.pop("reasoning_content", None)
        prepared.append(item)
    return prepared


def _without_reasoning(messages: list[dict]) -> list[dict]:
    """Keep reasoning_content out of requests to providers that do not define it."""
    return [
        ({key: value for key, value in message.items() if key != "reasoning_content"}
         if isinstance(message, dict) and "reasoning_content" in message else message)
        for message in messages
    ]


def chat_url(base_url: str, api_path: str = "") -> str:
    base = base_url.rstrip("/")
    path = api_path or "/chat/completions"
    parsed = urllib.parse.urlparse(path)
    if (parsed.scheme or parsed.netloc or path.startswith("//") or "\\" in path
            or any(ord(char) < 0x20 or ord(char) == 0x7f for char in path)):
        raise ValueError("Endpoint api_path must be a relative path on the endpoint server")
    if base.endswith("/chat/completions"):
        return base
    return base + ("" if path.startswith("/") else "/") + path


def close_idle_connections() -> None:
    """Close every idle pooled provider connection (shutdown and tests)."""
    with _POOL_LOCK:
        connections = [connection
                       for idle in _CONNECTIONS.values()
                       for connection, _stamp in idle]
        _CONNECTIONS.clear()
    for connection in connections:
        _discard(connection)


def _tls_context() -> ssl.SSLContext:
    global _SSL_CONTEXT
    context = _SSL_CONTEXT
    if context is None:
        with _SSL_LOCK:
            context = _SSL_CONTEXT
            if context is None:
                context = ssl.create_default_context()
                _SSL_CONTEXT = context
    return context


def _pooled_url(url: str):
    """Parsed URL when it is safe to use the keep-alive transport, else ``None``."""
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return None
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password):
        return None
    try:
        proxies = urllib.request.getproxies()
        proxy = proxies.get(parsed.scheme)
        if proxy and not urllib.request.proxy_bypass(parsed.hostname):
            return None
    except Exception:  # noqa: BLE001 - ambiguous proxy config keeps urllib's path
        return None
    return parsed


def _connection_key(parsed) -> tuple[str, str, int]:
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, str(parsed.hostname or ""), port


def _new_connection(parsed, timeout: float) -> http.client.HTTPConnection:
    key = _connection_key(parsed)
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(
            key[1], key[2], timeout=timeout, context=_tls_context())
    return http.client.HTTPConnection(key[1], key[2], timeout=timeout)


def _discard(connection: http.client.HTTPConnection) -> None:
    try:
        connection.close()
    except Exception:  # noqa: BLE001 - closing a dead socket must not fail a call
        pass


def _checkout(key, parsed, timeout: float):
    """Return ``(connection, reused)`` using an idle healthy connection if any."""
    now = time.monotonic()
    with _POOL_LOCK:
        idle = _CONNECTIONS.get(key)
        while idle:
            connection, stamp = idle.pop()
            if now - stamp > _IDLE_SECONDS or connection.sock is None:
                _discard(connection)
                continue
            try:
                readable, _, _ = select.select([connection.sock], [], [], 0)
            except (OSError, ValueError):
                readable = [True]
            if readable:  # server closed the idle socket or sent unsolicited bytes
                _discard(connection)
                continue
            try:
                connection.sock.settimeout(timeout)
                connection.timeout = timeout
            except OSError:
                _discard(connection)
                continue
            return connection, True
    return _new_connection(parsed, timeout), False


def _checkin(key, connection: http.client.HTTPConnection, reusable: bool) -> None:
    if not reusable:
        _discard(connection)
        return
    with _POOL_LOCK:
        idle = _CONNECTIONS.setdefault(key, [])
        if len(idle) >= _MAX_IDLE_CONNECTIONS:
            _discard(connection)
            return
        idle.append((connection, time.monotonic()))


class _PooledResponse:
    """urllib-compatible response proxy that returns keep-alive connections."""

    __slots__ = ("_response", "_key", "_connection", "_complete", "_closed",
                 "status", "headers")

    def __init__(self, response: http.client.HTTPResponse, key, connection):
        self._response = response
        self._key = key
        self._connection = connection
        self._complete = False
        self._closed = False
        self.status = response.status
        self.headers = response.headers

    def read(self, amt: int | None = None) -> bytes:
        data = self._response.read(amt)
        if self._response.isclosed():
            self._complete = True
        return data

    def readline(self, limit: int = -1) -> bytes:
        data = self._response.readline(limit)
        if self._response.isclosed():
            self._complete = True
        return data

    def __iter__(self):
        for line in self._response:
            yield line
        self._complete = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._response.close()
        finally:
            reusable = (self._complete and not self._response.will_close
                        and self._connection.sock is not None)
            _checkin(self._key, self._connection, reusable)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def getcode(self):
        return self._response.status

    def getheader(self, name, default=None):
        return self._response.getheader(name, default)

    def info(self):
        return self._response.headers


def _pooled_open_json(url: str, body: bytes | None, method: str,
                      headers: dict, timeout: float):
    parsed = _pooled_url(url)
    if parsed is None:
        return None
    key = _connection_key(parsed)
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    for attempt in range(2):
        connection, reused = _checkout(key, parsed, timeout)
        try:
            connection.request(method, path, body=body, headers=headers)
            raw = connection.getresponse()
        except (http.client.RemoteDisconnected, http.client.BadStatusLine,
                http.client.CannotSendRequest, http.client.ResponseNotReady,
                BrokenPipeError, ConnectionResetError) as error:
            _discard(connection)
            if reused and attempt == 0:
                continue
            raise UnavailableError(f"Cannot reach endpoint: {error}") from error
        except (TimeoutError, socket.timeout) as error:
            _discard(connection)
            raise UpstreamError("Endpoint timed out") from error
        except OSError as error:
            _discard(connection)
            raise UnavailableError(f"Cannot reach endpoint: {error}") from error
        response = _PooledResponse(raw, key, connection)
        if 300 <= response.status < 400:
            # Rare endpoint redirect: let urllib handle Location exactly as before.
            response.close()
            return None
        if response.status >= 400:
            try:
                detail = response.read().decode("utf-8", errors="replace")[:600]
            except OSError:
                detail = ""
            finally:
                response.close()
            raise UpstreamError(
                f"Endpoint returned HTTP {response.status}: {error_text(detail)}",
                detail={"status": response.status, "body": detail},
            )
        return response
    raise UnavailableError("Cannot reach endpoint: connection could not be established")


def _urllib_open_json(url: str, body: bytes | None, method: str,
                      headers: dict, timeout: float):
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:600]
        raise UpstreamError(
            f"Endpoint returned HTTP {error.code}: {error_text(detail)}",
            detail={"status": error.code, "body": detail},
        ) from error
    except urllib.error.URLError as error:
        raise UnavailableError(f"Cannot reach endpoint: {error.reason}") from error
    except (TimeoutError, socket.timeout) as error:
        raise UpstreamError("Endpoint timed out") from error


def open_json(url: str, payload: dict | None, headers: dict, timeout: float = TIMEOUT,
              method: str | None = None):
    """Open a JSON request and return the live response, mapping failures to Studio errors."""
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    verb = method or ("POST" if body is not None else "GET")
    request_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    request_headers.update(headers or {})
    request_headers.setdefault("User-Agent", f"Python-urllib/{sys.version_info.major}.{sys.version_info.minor}")
    if urllib.request.urlopen is _ORIGINAL_URLOPEN:
        pooled = _pooled_open_json(url, body, verb, request_headers, timeout)
        if pooled is not None:
            return pooled
    return _urllib_open_json(url, body, verb, request_headers, timeout)


def error_text(body: str) -> str:
    """The human message inside a provider error body, or the body itself."""
    try:
        value = json.loads(body)
    except ValueError:
        return body.strip() or "no details"
    error = value.get("error") if isinstance(value, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    if isinstance(error, str):
        return error
    if isinstance(value, dict) and value.get("message"):
        return str(value["message"])
    return body.strip() or "no details"


def read_json(response) -> dict:
    try:
        return json.loads(response.read().decode("utf-8"))
    except ValueError as error:
        raise UpstreamError("Endpoint returned non-JSON data") from error


def _text(content) -> str:
    """Message content as text: a string, or a list of ``{"text": ...}`` parts."""
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


def adapt_payload(payload: dict, error: UpstreamError) -> dict | None:
    """Return a payload without the parameter a provider just rejected, or ``None``."""
    if error.detail.get("status") not in {400, 422}:
        return None
    text = str(error.detail.get("body", "")).lower()
    adapted = dict(payload)
    if "stream_options" in text and "stream_options" in adapted:
        adapted.pop("stream_options")
    elif "max_completion_tokens" in text and "max_tokens" in adapted:
        adapted["max_completion_tokens"] = adapted.pop("max_tokens")
    elif "max_tokens" in text and "max_completion_tokens" in adapted:
        adapted["max_tokens"] = adapted.pop("max_completion_tokens")
    elif "max_completion_tokens" in text and "max_completion_tokens" in adapted:
        adapted["max_tokens"] = adapted.pop("max_completion_tokens")
    elif "top_k" in text and "top_k" in adapted:
        adapted.pop("top_k")
    elif "top_p" in text and "top_p" in adapted:
        adapted.pop("top_p")
    elif "temperature" in text and "temperature" in adapted:
        adapted.pop("temperature")
    elif "seed" in text and "seed" in adapted:
        adapted.pop("seed")
    elif "reasoning_effort" in text and "reasoning_effort" in adapted:
        adapted.pop("reasoning_effort")
    elif "thinking" in text and "thinking" in adapted:
        adapted.pop("thinking")
    elif "google" in text and "google" in adapted:
        adapted.pop("google")
    elif "prompt_cache_key" in text and "prompt_cache_key" in adapted:
        adapted.pop("prompt_cache_key")
    elif "cache_prompt" in text and "cache_prompt" in adapted:
        adapted.pop("cache_prompt")
    elif "parallel_tool_calls" in text and "parallel_tool_calls" in adapted:
        adapted.pop("parallel_tool_calls")
    elif ("reasoning_content" in text or "reasoning content" in text) and "tools" in adapted:
        # DeepSeek requires prior thinking to be sent back with native tools; the
        # prompted path is the safe fallback when that history is not available.
        adapted.pop("tools", None)
        adapted.pop("tool_choice", None)
    elif ("image" in text or "audio" in text) and any(
            isinstance(item.get("content"), list)
            for item in adapted.get("messages") or []):
        adapted["messages"] = [
            {**item, "content": content_text(item.get("content"))}
            for item in adapted["messages"]
        ]
    elif "tool" in text and ("tools" in adapted or "tool_choice" in adapted):
        # An endpoint that cannot call functions still gets the prompted JSON path.
        adapted.pop("tools", None)
        adapted.pop("tool_choice", None)
    else:
        return None
    return adapted


def build_payload(model: str, request, local: bool) -> dict:
    options = request.options
    capabilities = options.get("endpoint_capabilities")
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    provider = str(options.get("provider") or "").strip().lower()
    deepseek = is_deepseek(model, options)
    kimi = is_kimi(model, options)
    tools, _ = native_tools(options.get("tools"))
    use_tools = bool(tools and capabilities.get("tools", True))
    # DeepSeek's Chat Completions API documents max_tokens only (keep it even
    # for endpoints saved before the profile existed); Kimi deprecates
    # max_tokens in favour of max_completion_tokens.
    if deepseek:
        token_field = "max_tokens"
    elif kimi or not capabilities.get("max_tokens_parameter", True):
        token_field = "max_completion_tokens"
    else:
        token_field = "max_tokens"
    if deepseek:
        messages = _deepseek_messages(request.messages, use_tools)
    elif kimi:
        messages = _kimi_messages(model, request.messages, options)
    else:
        messages = _without_reasoning(request.messages)
    if provider == "openai" and _openai_uses_developer_role(model):
        messages = [
            {**message, "role": "developer"}
            if isinstance(message, dict) and message.get("role") == "system" else message
            for message in messages
        ]
    payload = {
        "model": model, "messages": messages, token_field: request.max_tokens,
        "stream": True, "stream_options": {"include_usage": True},
    }
    if not kimi:
        # Kimi fixes sampling values (K3: temperature 1.0, top_p 0.95) and
        # rejects any other value.
        payload["temperature"] = request.temperature
        payload["top_p"] = request.top_p
    if local and request.top_k:
        payload["top_k"] = request.top_k  # not part of the OpenAI API; local servers accept it
    if not deepseek and not kimi and options.get("seed") not in (None, ""):
        try:
            payload["seed"] = int(options["seed"])
        except (TypeError, ValueError):
            pass
    stops = options.get("stop")
    if isinstance(stops, list) and stops:
        payload["stop"] = [str(item) for item in stops[:4]]
    response_format = options.get("response_format")
    if isinstance(response_format, str):
        response_format = {"type": response_format}
    if isinstance(response_format, dict) and response_format.get("type") in {"text", "json_object"}:
        payload["response_format"] = {"type": response_format["type"]}
    elif options.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    if deepseek:
        _deepseek_reasoning_options(options, payload)
    elif kimi:
        _kimi_reasoning_options(model, options, payload)
    else:
        effort = str(options.get("reasoning_effort") or options.get("effort") or "").strip().lower()
        if effort in {"minimal", "low", "medium", "high", "xhigh", "max"}:
            # Reasoning endpoints honour this; adapt_payload drops it when rejected.
            payload["reasoning_effort"] = effort
        elif effort == "none" and provider == "openrouter":
            payload["reasoning_effort"] = "none"
    if (provider == "gemini" or str(model or "").strip().lower().startswith("gemini-")) \
            and options.get("show_reasoning"):
        # Gemini's OpenAI-compatible endpoint only returns thought summaries when
        # include_thoughts is set under its google extension field.
        payload["google"] = {"thinking_config": {"include_thoughts": True}}
    if options.get("prompt_cache") and not deepseek:
        cache_key_allowed = capabilities.get("prompt_cache_key", provider == "openai")
        if local:
            # llama.cpp keeps the longest matching prefix hot across requests.
            payload["cache_prompt"] = True
        if cache_key_allowed and not local:
            key = str(options.get("prompt_cache_key") or "").strip()
            if key:
                payload["prompt_cache_key"] = key[:64]
        # DeepSeek caches prefixes automatically; no cache key field is sent.
    if use_tools:
        payload["tools"] = tools
        if not deepseek and capabilities.get("parallel_tool_calls") is True:
            payload["parallel_tool_calls"] = True
    return payload


def _count(value) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def usage_counts(raw: dict) -> dict:
    """Normalise the cache fields providers put around prompt usage."""
    details = raw.get("prompt_tokens_details") if isinstance(raw, dict) else None
    details = details if isinstance(details, dict) else {}
    raw = raw if isinstance(raw, dict) else {}
    cached = (raw.get("prompt_cache_hit_tokens") or details.get("cached_tokens")
              or raw.get("cached_tokens"))
    written = (details.get("cache_creation_tokens") or details.get("cache_write_tokens")
               or raw.get("cache_creation_input_tokens"))
    counts = {
        "prompt_tokens": _count(raw.get("prompt_tokens")),
        "completion_tokens": _count(raw.get("completion_tokens")),
    }
    if _count(cached):
        counts["cached_tokens"] = _count(cached)
    if _count(written):
        counts["cache_write_tokens"] = _count(written)
    return counts


def _complete_arguments(value) -> bool:
    """Whether a streamed argument value is already one complete JSON value."""
    if isinstance(value, (dict, list)):
        return True
    text = str(value or "").strip()
    if not text or text[:1] not in "{[":
        return False
    try:
        json.loads(text)
    except (TypeError, ValueError):
        return False
    return True


def _tool_slot(slots: dict[int, dict], id_slots: dict[str, int], call: dict) -> dict:
    """The stream slot for one tool-call fragment.

    Providers usually send an integer ``index``.  Some send only a call ``id``,
    and some send neither.  An index-less fragment that names a different
    function starts a new call instead of merging two calls into one.
    Two complete JSON argument objects for the same function also start a new
    call; partial argument chunks keep appending to the current one.
    """
    index = call.get("index")
    call_id = str(call.get("id") or "").strip()
    if isinstance(index, int):
        slot = slots.setdefault(index, {"name": "", "arguments": ""})
        if call_id:
            id_slots.setdefault(call_id, index)
        return slot
    if call_id and call_id in id_slots:
        return slots[id_slots[call_id]]
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = str(function.get("name") or "").strip()
    arguments = function.get("arguments")
    if call_id:
        key = max(slots) + 1 if slots else 0
        id_slots[call_id] = key
    elif not slots:
        key = 0
    else:
        key = max(slots)
        current = slots[key]
        current_name = str(current.get("name") or "")
        if name and current_name not in {"", name}:
            key += 1
        elif (name and current_name == name
              and _complete_arguments(current.get("arguments"))
              and _complete_arguments(arguments)):
            key += 1
    return slots.setdefault(key, {"name": "", "arguments": ""})


def stream_chat(url: str, payload: dict, headers: dict, request, prompt_format: str = "openai-chat"):
    """Yield chat events from one OpenAI-compatible completion call."""
    response = None
    for _ in range(MAX_PARAMETER_RETRIES + 1):
        try:
            response = open_json(url, payload, headers)
            break
        except UpstreamError as error:
            adapted = adapt_payload(payload, error)
            if adapted is None:
                raise
            payload = adapted
    if response is None:
        raise UpstreamError("Endpoint rejected every parameter combination Studio tried")
    usage: dict = {}
    finish = None
    refusal = ""
    slots: dict[int, dict] = {}
    id_slots: dict[str, int] = {}
    _, aliases = native_tools(request.options.get("tools"))
    try:
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" not in content_type:
            body = read_json(response)
            if isinstance(body.get("error"), (dict, str)):
                raise UpstreamError(f"Endpoint error: {error_text(json.dumps(body))}")
            try:
                choice = body["choices"][0]
                message = choice["message"]
            except (KeyError, IndexError, TypeError) as error:
                raise UpstreamError(
                    "Endpoint response did not contain choices[0].message.content"
                ) from error
            thinking = _text(message.get("reasoning_content") or message.get("reasoning"))
            if thinking:
                yield reasoning(thinking)
            text = _text(message.get("content"))
            refusal = _text(message.get("refusal"))
            if text:
                yield delta(text)
            for index, call in enumerate(message.get("tool_calls") or []):
                if isinstance(call, dict):
                    function = (call.get("function")
                                if isinstance(call.get("function"), dict) else {})
                    slots[index] = {"name": function.get("name"),
                                    "arguments": function.get("arguments")}
            legacy = message.get("function_call")
            if isinstance(legacy, dict) and legacy.get("name"):
                slots[len(slots)] = {"name": legacy.get("name"),
                                     "arguments": legacy.get("arguments")}
            usage, finish = body.get("usage") or {}, choice.get("finish_reason")
        else:
            for raw in response:
                if request.cancelled.is_set():
                    finish = "cancelled"
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error"):
                    raise UpstreamError(f"Endpoint error: {error_text(json.dumps(chunk))}")
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    part = choice.get("delta") or {}
                    thinking = _text(part.get("reasoning_content") or part.get("reasoning"))
                    if thinking:
                        yield reasoning(thinking)
                    text = _text(part.get("content"))
                    if text:
                        yield delta(text)
                    refusal_text = _text(part.get("refusal"))
                    if refusal_text:
                        refusal += refusal_text
                    for call in part.get("tool_calls") or []:
                        if not isinstance(call, dict):
                            continue
                        slot = _tool_slot(slots, id_slots, call)
                        function = (call.get("function")
                                    if isinstance(call.get("function"), dict) else {})
                        name = function.get("name")
                        if name:
                            if not slot["name"]:
                                slot["name"] = str(name)
                            elif slot["name"] != str(name):
                                slot["name"] += str(name)
                        arguments = function.get("arguments")
                        if isinstance(arguments, dict):
                            slot["arguments"] = arguments
                        elif arguments:
                            current = slot.get("arguments")
                            if not isinstance(current, dict):
                                slot["arguments"] = f"{current or ''}{arguments}"
                    legacy = part.get("function_call")
                    if isinstance(legacy, dict):
                        slot = slots.setdefault(0, {"name": "", "arguments": ""})
                        if legacy.get("name") and not slot["name"]:
                            slot["name"] = str(legacy["name"])
                        arguments = legacy.get("arguments")
                        if isinstance(arguments, dict):
                            slot["arguments"] = arguments
                        elif arguments:
                            current = slot.get("arguments")
                            if not isinstance(current, dict):
                                slot["arguments"] = f"{current or ''}{arguments}"
                    finish = choice.get("finish_reason") or finish
    finally:
        response.close()
    truncated = finish in {"length", "max_tokens"}
    blocked = finish in {"content_filter", "refusal"} or bool(refusal.strip())
    calls = canonical_calls([slots[index] for index in sorted(slots)], aliases)
    if calls and finish not in {"cancelled", "content_filter", "refusal"} and not truncated:
        # The loops already understand this canonical JSON; the prompted JSON path
        # remains available when an endpoint ignores or rejects native tools.
        yield delta(tool_calls_text(calls))
        finish = "tool_calls"
    final: dict = {
        "usage": usage_counts(usage),
        "prompt_format": prompt_format, "finish_reason": finish or "stop",
    }
    if blocked:
        detail = refusal.strip()
        notice = "The model declined this request (content filter)."
        if detail and detail not in notice:
            notice = f"{notice} {detail}"[:400]
        final["notice"] = notice
    yield done(**final)


def connection(gateway, entry: dict) -> tuple[str, str, dict, bool]:
    """Return ``(url, model, headers, is_local)`` for a saved endpoint or a discovered server."""
    detail = entry.get("detail") or {}
    if entry["id"].startswith("endpoint:"):
        endpoint = gateway.endpoints.get(entry["id"])
        headers = dict(endpoint.get("headers") or {})
        if endpoint.get("auth") == "oauth":
            provider = endpoint.get("auth_provider") or endpoint.get("provider") or ""
            auth = getattr(gateway, "auth", None)
            if auth is None:
                raise UnavailableError(
                    "This endpoint uses a provider sign-in, but Studio has no sign-in service")
            resolver = getattr(gateway, "_oauth_token", None)
            token = resolver(endpoint) if callable(resolver) else auth.access_token(provider)
            headers.setdefault("Authorization", f"Bearer {token}")
        else:
            key = resolve_key(endpoint)
            if key:
                headers.setdefault("Authorization", f"Bearer {key}")
        return (chat_url(endpoint["base_url"], endpoint.get("api_path", "")), endpoint["model"],
                headers, not detail.get("remote", True))
    return chat_url(detail["base_url"]), detail.get("model") or entry["name"], {}, True


def stream(gateway, entry, request):
    url, model, headers, local = connection(gateway, entry)
    yield from stream_chat(url, build_payload(model, request, local), headers, request)


def _model_metadata(item: dict) -> dict:
    """Keep the provider fields endpoint suggestions understand."""
    fields: dict = {}
    output = model_output_tokens(item)
    if output:
        fields["max_output_tokens"] = output
    if isinstance(item.get("name"), str) and item["name"].strip():
        fields["name"] = item["name"].strip()
    for key in ("max_tokens", "max_completion_tokens"):
        value = positive_int(item.get(key))
        if value:
            fields[key] = value
    for key in ("reasoning_effort", "default_reasoning_effort"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            fields["reasoning_effort"] = value.strip().lower()
            break
    effort_meta = item.get("effort")
    if "reasoning_effort" not in fields and isinstance(effort_meta, dict):
        value = effort_meta.get("default_level")
        if isinstance(value, str) and value.strip():
            fields["reasoning_effort"] = value.strip().lower()
    if isinstance(item.get("capabilities"), dict):
        fields["capabilities"] = item["capabilities"]
    for key in ("supported_parameters", "architecture", "input_modalities", "modalities",
                "reasoning"):
        if isinstance(item.get(key), (list, dict)):
            fields[key] = item[key]
    return fields


def list_models(base_url: str, headers: dict, timeout: float = 15) -> list[dict]:
    """Models offered by an OpenAI-compatible server (``GET /models``)."""
    with open_json(base_url.rstrip("/") + "/models", None, headers, timeout=timeout) as response:
        body = read_json(response)
    items = body.get("data") if isinstance(body, dict) else body
    if not isinstance(items, list):
        raise UpstreamError("Endpoint did not return a model list")
    models = []
    for item in items:
        model_id = item.get("id") if isinstance(item, dict) else item
        if not model_id:
            continue
        model = {
            "id": str(model_id),
            "context_length": model_context(item) if isinstance(item, dict) else None,
        }
        if isinstance(item, dict):
            model.update(_model_metadata(item))
        models.append(model)
    return sorted(models, key=lambda model: model["id"].lower())


def _local_host(base_url: str) -> bool:
    host = urllib.parse.urlparse(base_url).hostname or ""
    return host in {"127.0.0.1", "localhost", "::1"} or host.endswith(".local")


def context_length(base_url: str, model: str, headers: dict | None = None,
                   timeout: float = 2.5) -> int:
    """Ask an OpenAI-compatible server for a model's context window.

    The ``/models`` payload is the first source (vLLM, LM Studio and llama.cpp
    expose different field names there).  Local llama.cpp servers also answer
    ``/props`` with the configured ``n_ctx`` when their model list is silent.
    """
    try:
        for item in list_models(base_url, headers or {}, timeout=timeout):
            if item["id"] == model:
                value = positive_int(item.get("context_length"))
                if value:
                    return value
    except (UnavailableError, UpstreamError, OSError, ValueError):
        pass
    if not _local_host(base_url):
        return 0
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with open_json(root + "/props", None, headers or {}, timeout=timeout) as response:
            body = read_json(response)
    except (UnavailableError, UpstreamError, OSError, ValueError):
        return 0
    if not isinstance(body, dict):
        return 0
    values = [positive_int(body.get("n_ctx"))]
    settings = body.get("default_generation_settings")
    if isinstance(settings, dict):
        values.append(positive_int(settings.get("n_ctx")))
        values.append(model_context(settings) or 0)
    return max(values)
