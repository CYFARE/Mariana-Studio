"""Chat backends against mock providers: OpenAI-compatible, Ollama, Transformers, Anthropic."""

from __future__ import annotations

import json
import threading

import pytest

from mariana.studio.errors import UnavailableError, UpstreamError
from mariana.studio.models import ModelError, ModelGateway
from mariana.studio.models import gateway as gateway_module
from mariana.studio.models.backends import (
    ChatRequest,
    StopFilter,
    anthropic_tools,
    canonical_calls,
    claude,
    content_text,
    native_tools,
    ollama,
    openai,
    transcript_prompt,
)
from tests.helpers import make_tiny_transformer, mock_provider, serving

OFFLINE = {"discover_local": False}


@pytest.fixture()
def gateway(tmp_path):
    instance = ModelGateway(tmp_path, settings=lambda: OFFLINE)
    yield instance
    instance.close()


def sse(*chunks) -> list[str]:
    return [f"data: {json.dumps(chunk) if not isinstance(chunk, str) else chunk}\n\n" for chunk in chunks]


def add(gateway, name, kind, base, model="test-model", **extra):
    gateway.add_endpoint({"name": name, "kind": kind, "base_url": base, "model": model, **extra})
    return next(entry for entry in gateway.catalog(force=True) if entry["name"] == name)


def test_a_backend_oom_becomes_an_actionable_model_error(gateway, monkeypatch):
    entry = {"id": "fake", "path": "", "name": "Fake local model", "kind": "mariana",
             "kind_label": "Mariana", "runtime": "mariana", "available": True}

    def prepare(config, cancelled=None):
        return entry, ChatRequest(messages=[{"role": "user", "content": "hi"}])

    def out_of_memory(*arguments):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
        yield  # pragma: no cover - keeps this a generator like a real backend

    monkeypatch.setattr(gateway, "prepare", prepare)
    monkeypatch.setitem(gateway_module.BACKENDS, "mariana", out_of_memory)
    with pytest.raises(ModelError, match="GPU memory"):
        list(gateway.stream({"model": "fake",
                             "messages": [{"role": "user", "content": "hi"}]}))


def test_openai_prompt_cache_payload_and_usage_normalisation():
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        options={"provider": "openai", "prompt_cache": True,
                 "prompt_cache_key": "stable-prefix"},
    )
    remote = openai.build_payload("m", request, False)
    assert remote["prompt_cache_key"] == "stable-prefix"
    assert "cache_prompt" not in remote
    local = openai.build_payload("m", request, True)
    assert local["cache_prompt"] is True
    assert "prompt_cache_key" not in local
    automatic = openai.build_payload(
        "m", ChatRequest(messages=request.messages,
                         options={"provider": "groq", "prompt_cache": True,
                                  "prompt_cache_key": "ignored"}), False)
    assert "prompt_cache_key" not in automatic and "cache_prompt" not in automatic

    counts = openai.usage_counts({
        "prompt_tokens": 10, "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 7, "cache_creation_tokens": 3},
    })
    assert counts["cached_tokens"] == 7 and counts["cache_write_tokens"] == 3
    deepseek = openai.usage_counts({
        "prompt_tokens": 10, "completion_tokens": 2, "prompt_cache_hit_tokens": 6,
    })
    assert deepseek["cached_tokens"] == 6 and "cache_write_tokens" not in deepseek

    rejected = UpstreamError("no", detail={
        "status": 400, "body": "unknown parameter prompt_cache_key"})
    adapted = openai.adapt_payload(remote, rejected)
    assert adapted is not None and "prompt_cache_key" not in adapted
    rejected_local = UpstreamError("no", detail={
        "status": 400, "body": "unknown parameter cache_prompt"})
    assert "cache_prompt" not in openai.adapt_payload(local, rejected_local)


def test_openai_and_ollama_round_trips_without_streaming_support(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, {
            "choices": [{"message": {"content": "remote-openai-ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 3},
        }),
        ("POST", "/api/chat"): lambda handler, payload: (200, {
            "message": {"content": "remote-ollama-ok"}, "prompt_eval_count": 4, "eval_count": 3,
        }),
    })
    with serving(provider) as base:
        remote = add(gateway, "Local OpenAI", "openai", f"{base}/v1", api_key="secret-token")
        local = add(gateway, "Local Ollama", "ollama", base, model="llama-test")
        assert remote["available"] and local["available"]
        assert "secret-token" not in json.dumps(gateway.catalog())

        result = gateway.chat({"model": remote["id"], "messages": [{"role": "user", "content": "hi"}],
                               "temperature": 0, "max_tokens": 8})
        assert result["reply"] == "remote-openai-ok" and result["usage"]["completion_tokens"] == 3
        assert result["prompt_format"] == "openai-chat" and result["runtime"] == "openai"
        call = provider.calls[-1]
        assert call["path"] == "/v1/chat/completions"
        assert call["headers"]["authorization"] == "Bearer secret-token"
        assert call["payload"]["model"] == "test-model" and call["payload"]["stream"] is True
        assert "top_k" not in call["payload"]

        result = gateway.chat({"model": local["id"], "messages": [{"role": "user", "content": "hi"}],
                               "temperature": 0, "max_tokens": 8, "top_k": 40, "n_ctx": 2048, "seed": 7})
        assert result["reply"] == "remote-ollama-ok" and result["usage"]["prompt_tokens"] == 4
        call = provider.calls[-1]
        assert call["path"] == "/api/chat"
        assert call["payload"]["options"] == {
            "temperature": 0.0, "top_p": 0.95, "num_predict": 8, "top_k": 40, "num_ctx": 2048, "seed": 7,
        }
        assert gateway.test_endpoint(remote["id"])["reply"] == "remote-openai-ok"


def test_openai_reuses_keep_alive_connections(gateway):
    ports = []

    def reply(handler, payload):
        ports.append(handler.client_address[1])
        return 200, {
            "choices": [{"message": {"content": "kept alive"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }

    provider = mock_provider({("POST", "/v1/chat/completions"): reply})
    provider.RequestHandlerClass.protocol_version = "HTTP/1.1"
    with serving(provider) as base:
        try:
            remote = add(gateway, "Keepalive OpenAI", "openai", f"{base}/v1")
            for _ in range(2):
                result = gateway.chat({
                    "model": remote["id"],
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0, "max_tokens": 8,
                })
                assert result["reply"] == "kept alive"
            assert len(ports) == 2 and len(set(ports)) == 1
        finally:
            openai.close_idle_connections()


def test_openai_streaming_yields_deltas_reasoning_and_usage(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"reasoning_content": "thinking…"}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}},
            "[DONE]",
        )),
    })
    with serving(provider) as base:
        entry = add(gateway, "Streamer", "openai", f"{base}/v1")
        events = list(gateway.stream({"model": entry["id"], "message": "hi", "top_k": 5, "seed": "3",
                                      "stop": ["END"], "reasoning_effort": "low"}))
    assert [event["type"] for event in events] == ["start", "reasoning", "delta", "delta", "done"]
    done = events[-1]
    assert done["reply"] == "Hello" and done["reasoning"] == "thinking…"
    assert done["usage"] == {"prompt_tokens": 9, "completion_tokens": 2}
    assert done["finish_reason"] == "stop" and done["first_token_seconds"] is not None
    payload = provider.calls[-1]["payload"]
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["seed"] == 3 and payload["stop"] == ["END"] and payload["top_k"] == 5  # a local server
    assert payload["max_tokens"] == 4096  # a remote endpoint gets room for reasoning and output
    assert payload["reasoning_effort"] == "low"


def test_native_tools_use_safe_aliases_and_json_schema():
    tool = {
        "id": "file.read", "type": "file.read", "label": "Read file", "enabled": True,
        "description": "Read a UTF-8 file in line ranges.",
        "params": [
            {"key": "path", "label": "Path", "type": "template"},
            {"key": "start_line", "label": "First line", "type": "number", "min": 1},
            {"key": "mode", "label": "Mode", "type": "select",
             "options": [["text", "Text"], ["bytes", "Bytes"]]},
        ],
    }
    schemas, aliases = native_tools([tool])
    assert aliases == {"file_read": "file.read"}
    function = schemas[0]["function"]
    assert function["name"] == "file_read" and function["description"]
    properties = function["parameters"]["properties"]
    assert properties["path"]["type"] == "string"
    assert properties["start_line"] == {"type": "number", "minimum": 1,
                                        "description": "First line"}
    assert properties["mode"]["enum"] == ["text", "bytes"]
    assert function["parameters"]["required"] == ["path"]
    assert "do not wrap them under input or arguments" in (
        function["parameters"]["description"].lower())


def test_native_tool_schemas_follow_per_tool_required_fields_and_free_json():
    tools = [
        {"id": "news", "type": "news.headlines", "params": [
            {"key": "query", "type": "text"},
            {"key": "limit", "type": "number"},
        ]},
        {"id": "search", "type": "web.search", "params": [
            {"key": "query", "type": "template"},
            {"key": "scope", "type": "select"},
            {"key": "limit", "type": "number"},
        ]},
        {"id": "db", "type": "sqlite.query", "params": [
            {"key": "sql", "type": "template"},
            {"key": "params", "type": "json"},
        ]},
        {"id": "write", "type": "file.write", "params": [
            {"key": "path", "type": "template"},
            {"key": "content", "type": "template"},
        ]},
        {"id": "fetch", "type": "http.fetch", "config": {"url": "https://example.com"},
         "params": [
             {"key": "url", "type": "template"},
             {"key": "timeout", "type": "number"},
         ]},
    ]
    schemas, _ = native_tools(tools)
    news, search, db, write, fetch = [item["function"]["parameters"] for item in schemas]
    assert "required" not in news  # query is optional on news.headlines
    assert search["required"] == ["query"]
    assert db["required"] == ["sql"]
    assert "type" not in db["properties"]["params"]  # any JSON value is allowed
    assert write["required"] == ["path", "content"]
    assert "required" not in fetch  # the grant already fixes the URL


def test_anthropic_tools_use_the_messages_api_shape():
    tool = {"id": "file.read", "type": "file.read", "description": "Read",
            "params": [{"key": "path", "type": "template"}]}
    tools, aliases = anthropic_tools([tool])
    assert aliases == {"file_read": "file.read"}
    assert tools[0]["name"] == "file_read"
    assert tools[0]["input_schema"]["properties"]["path"]["type"] == "string"


def test_canonical_calls_map_aliases_and_parse_arguments():
    calls = canonical_calls([
        {"name": "file_read", "arguments": '{"path": "notes.txt", "start_line": 2}'},
        {"name": "unknown", "arguments": "not json"},
    ], {"file_read": "file.read"})
    assert calls == [
        {"tool": "file.read", "input": {"path": "notes.txt", "start_line": 2}},
        {"tool": "unknown", "input": {"input": "not json"}},
    ]
    prefixed = canonical_calls([{"name": "functions.file_read", "arguments": {}}],
                               {"file_read": "file.read"})
    assert prefixed == [{"tool": "file.read", "input": {}}]


def test_openai_native_tool_calls_become_the_canonical_action(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"name": "file_read",
                                         "arguments": '{"path": "notes'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": '.txt"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        )),
    })
    tool = {"id": "file.read", "type": "file.read", "description": "Read",
            "params": [{"key": "path", "type": "template"}]}
    with serving(provider) as base:
        entry = add(gateway, "Native", "openai", f"{base}/v1")
        events = list(gateway.stream({"model": entry["id"], "message": "read",
                                      "tools": [tool]}))
    done = events[-1]
    assert done["finish_reason"] == "tool_calls"
    assert json.loads(done["reply"]) == {
        "calls": [{"tool": "file.read", "input": {"path": "notes.txt"}}],
    }
    payload = provider.calls[-1]["payload"]
    assert payload["tools"][0]["function"]["name"] == "file_read"


def test_openai_tool_call_fragments_without_an_index_are_merged(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"tool_calls": [{
                "function": {"name": "file_read", "arguments": '{"path": "'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "function": {"arguments": 'a.txt"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        )),
    })
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "No index", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read", "tools": [tool]})
    assert json.loads(result["reply"]) == {
        "calls": [{"tool": "file.read", "input": {"path": "a.txt"}}],
    }


def test_native_tools_fall_back_to_the_ability_parameter_table():
    schemas, _ = native_tools([{"id": "fetch", "type": "http.fetch"}])
    parameters = schemas[0]["function"]["parameters"]
    assert "url" in parameters["properties"]
    assert parameters["required"] == ["url"]


def test_two_index_less_streamed_tool_calls_stay_separate(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"tool_calls": [
                {"function": {"name": "file_read", "arguments": '{"path": "a.txt"}'}},
                {"function": {"name": "file_write",
                             "arguments": '{"path": "b.txt", "content": "hi"}'}},
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        )),
    })
    tools = [{"id": "file.read", "type": "file.read", "params": [{"key": "path"}]},
             {"id": "file.write", "type": "file.write",
              "params": [{"key": "path"}, {"key": "content"}]}]
    with serving(provider) as base:
        entry = add(gateway, "No index two", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read and write",
                               "tools": tools})
    assert json.loads(result["reply"]) == {"calls": [
        {"tool": "file.read", "input": {"path": "a.txt"}},
        {"tool": "file.write", "input": {"path": "b.txt", "content": "hi"}},
    ]}


def test_two_index_less_calls_to_the_same_function_stay_separate(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"tool_calls": [
                {"function": {"name": "file_read", "arguments": '{"path": "a.txt"}'}},
                {"function": {"name": "file_read", "arguments": '{"path": "b.txt"}'}},
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        )),
    })
    tools = [{"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}]
    with serving(provider) as base:
        entry = add(gateway, "No index same function", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read two",
                               "tools": tools})
    assert json.loads(result["reply"]) == {"calls": [
        {"tool": "file.read", "input": {"path": "a.txt"}},
        {"tool": "file.read", "input": {"path": "b.txt"}},
    ]}


def test_native_tool_history_is_preserved_for_replay(gateway):
    messages = gateway._messages({"messages": [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "file_read", "arguments": '{"path": "a.txt"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"content": "hi"}'},
    ]})
    assert messages == [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "file_read", "arguments": '{"path": "a.txt"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"content": "hi"}'},
    ]


def test_a_length_stop_does_not_emit_a_partial_native_call(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"name": "file_read",
                                         "arguments": '{"path": "a.tx'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
            "[DONE]",
        )),
    })
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "Truncated call", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read", "tools": [tool]})
    assert result["finish_reason"] == "length"
    assert "calls" not in result["reply"]


def test_legacy_function_call_is_accepted(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, {
            "choices": [{
                "message": {"content": None, "function_call": {
                    "name": "file_read", "arguments": '{"path": "legacy.txt"}'}},
                "finish_reason": "function_call",
            }],
        }),
    })
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "Legacy", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read", "tools": [tool]})
    assert json.loads(result["reply"]) == {
        "calls": [{"tool": "file.read", "input": {"path": "legacy.txt"}}],
    }


def test_openai_non_streaming_native_tool_calls_are_parsed(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, {
            "choices": [{
                "message": {"content": None, "tool_calls": [{
                    "id": "call-1", "type": "function",
                    "function": {"name": "file_read",
                                 "arguments": '{"path": "a.txt"}'},
                }]},
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }),
    })
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "Native plain", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read", "tools": [tool]})
    assert json.loads(result["reply"]) == {
        "calls": [{"tool": "file.read", "input": {"path": "a.txt"}}],
    }


def test_endpoints_without_native_tools_fall_back_to_the_prompted_path(gateway):
    attempts = []

    def completions(handler, payload):
        attempts.append(sorted(payload))
        if "tools" in payload:
            return 400, {"error": {"message": "tools are not supported by this model"}}
        return 200, {"choices": [{"message": {"content": '{"final": "prompted"}'},
                                   "finish_reason": "stop"}]}

    provider = mock_provider({("POST", "/v1/chat/completions"): completions})
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "No tools", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read", "tools": [tool]})
    assert result["reply"] == '{"final": "prompted"}'
    assert "tools" in attempts[0] and "tools" not in attempts[-1]


def test_a_reasoning_history_rejection_drops_native_tools(gateway):
    attempts = []

    def completions(handler, payload):
        attempts.append(sorted(payload))
        if "tools" in payload:
            return 400, {"error": {"message":
                                "reasoning_content is required when tools are used"}}
        return 200, {"choices": [{"message": {"content": "plain"},
                                   "finish_reason": "stop"}]}

    provider = mock_provider({("POST", "/v1/chat/completions"): completions})
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "Reasoner", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "read", "tools": [tool]})
    assert result["reply"] == "plain"
    assert "tools" in attempts[0] and "tools" not in attempts[-1]


def test_ollama_native_tool_calls_are_parsed(gateway):
    provider = mock_provider({
        ("POST", "/api/chat"): lambda handler, payload: (200, {
            "message": {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "file_read", "arguments": {"path": "x.txt"}}},
            ]},
            "done": True, "prompt_eval_count": 3, "eval_count": 2,
        }),
    })
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "Ollama tools", "ollama", base, model="llama-test")
        result = gateway.chat({"model": entry["id"], "message": "read", "tools": [tool]})
    assert json.loads(result["reply"]) == {
        "calls": [{"tool": "file.read", "input": {"path": "x.txt"}}],
    }
    payload = provider.calls[-1]["payload"]
    assert payload["tools"][0]["function"]["name"] == "file_read"


def test_deepseek_endpoints_use_native_tools_and_thinking(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"reasoning_content": "Need the notes."}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"name": "file_read",
                                         "arguments": '{"path": "notes'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": '.txt"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        )),
    })
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "DeepSeek native", "openai", f"{base}/v1",
                    model="deepseek-flash", provider="deepseek")
        result = gateway.chat({"model": entry["id"], "message": "read",
                               "tools": [tool]})
    assert json.loads(result["reply"]) == {
        "calls": [{"tool": "file.read", "input": {"path": "notes.txt"}}],
    }
    assert result["reasoning"] == "Need the notes."
    payload = provider.calls[-1]["payload"]
    assert payload["tools"][0]["function"]["name"] == "file_read"
    assert payload["reasoning_effort"] == "high"
    assert payload["max_tokens"] == 65_536 and "max_completion_tokens" not in payload
    assert "parallel_tool_calls" not in payload and "prompt_cache_key" not in payload


def test_deepseek_replays_reasoning_content_with_tools(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, {
            "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
        }),
    })
    messages = [
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": '{"calls": []}',
         "reasoning_content": "I checked the file."},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "again"},
    ]
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    with serving(provider) as base:
        entry = add(gateway, "DeepSeek replay", "openai", f"{base}/v1",
                    model="deepseek-flash", provider="deepseek")
        gateway.chat({"model": entry["id"], "messages": messages, "tools": [tool]})
        sent = provider.calls[-1]["payload"]["messages"]
        assert sent[1]["reasoning_content"] == "I checked the file."
        assert sent[3]["reasoning_content"] == ""
        gateway.chat({"model": entry["id"], "messages": messages})
        sent = provider.calls[-1]["payload"]["messages"]
        assert "reasoning_content" not in sent[1]
        assert "reasoning_content" not in sent[3]


def test_deepseek_thinking_controls_and_effort_mapping():
    messages = [{"role": "user", "content": "hi"}]
    for effort, expected in (("minimal", "low"), ("low", "low"), ("medium", "high"),
                             ("high", "high"), ("xhigh", "high"), ("max", "max"),
                             ("ultra", "max")):
        request = ChatRequest(messages=messages, options={
            "provider": "deepseek", "reasoning_effort": effort})
        payload = openai.build_payload("deepseek-flash", request, False)
        assert payload["reasoning_effort"] == expected, effort
        assert "thinking" not in payload, effort
    off = openai.build_payload("deepseek-flash", ChatRequest(
        messages=messages, options={"provider": "deepseek", "reasoning_effort": "none"}), False)
    assert off["thinking"] == {"type": "disabled"} and "reasoning_effort" not in off
    forced_off = openai.build_payload("deepseek-flash", ChatRequest(
        messages=messages, options={"provider": "deepseek", "reasoning_effort": "high",
                                    "thinking": {"type": "disabled"}}), False)
    assert forced_off["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in forced_off
    forced_on = openai.build_payload("deepseek-flash", ChatRequest(
        messages=messages, options={"provider": "deepseek", "reasoning_effort": "low",
                                    "thinking": {"type": "enabled"}}), False)
    assert forced_on["thinking"] == {"type": "enabled"}
    assert forced_on["reasoning_effort"] == "low"
    enabled_without_effort = openai.build_payload("deepseek-flash", ChatRequest(
        messages=messages, options={"provider": "deepseek", "reasoning_effort": "none",
                                    "thinking": {"type": "enabled"}}), False)
    assert enabled_without_effort["thinking"] == {"type": "enabled"}
    assert "reasoning_effort" not in enabled_without_effort
    structured = openai.build_payload("deepseek-flash", ChatRequest(
        messages=messages, options={"provider": "deepseek",
                                    "response_format": {"type": "json_object"}}), False)
    assert structured["response_format"] == {"type": "json_object"}
    assert "seed" not in openai.build_payload("deepseek-flash", ChatRequest(
        messages=messages, options={"provider": "deepseek", "seed": "7"}), False)
    legacy = openai.build_payload("deepseek-flash", ChatRequest(
        messages=messages, options={"provider": "deepseek",
                                    "endpoint_capabilities": {"max_tokens_parameter": False}}),
        False)
    assert "max_tokens" in legacy and "max_completion_tokens" not in legacy


def test_kimi_k3_uses_reasoning_effort_completion_tokens_and_replay():
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "reasoning_content": "I thought."},
        {"role": "user", "content": "next"},
    ]
    options = {"provider": "kimi", "reasoning_effort": "medium", "prompt_cache": True,
               "prompt_cache_key": "session-1",
               "endpoint_capabilities": {"prompt_cache_key": True}}
    for model in ("k3.1-pro", "kimi-k3.1-pro"):
        payload = openai.build_payload(
            model, ChatRequest(messages=messages, max_tokens=2048, options=options), False)
        assert payload["max_completion_tokens"] == 2048 and "max_tokens" not in payload
        assert "temperature" not in payload and "top_p" not in payload
        assert payload["reasoning_effort"] == "high" and "thinking" not in payload
        assert payload["prompt_cache_key"] == "session-1"
        assert payload["messages"][2]["reasoning_content"] == "I thought."
        assert "reasoning_content" not in payload["messages"][0]
    mapping = {"minimal": "low", "low": "low", "medium": "high", "high": "high",
               "xhigh": "max", "max": "max", "ultra": "max"}
    for effort, expected in mapping.items():
        payload = openai.build_payload("k3.1-pro", ChatRequest(
            messages=messages[:1],
            options={"provider": "kimi", "reasoning_effort": effort}), False)
        assert payload["reasoning_effort"] == expected, effort
    off = openai.build_payload("k3.1-pro", ChatRequest(
        messages=messages[:1], options={"provider": "kimi", "reasoning_effort": "none"}), False)
    assert "reasoning_effort" not in off and "thinking" not in off


def test_kimi_k2_thinking_preservation_and_disabled_replay():
    messages = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "reasoning_content": "kept"},
                {"role": "user", "content": "again"}]
    enabled = openai.build_payload("kimi-k2.6", ChatRequest(
        messages=messages, options={"provider": "kimi", "reasoning_effort": "high"}), False)
    assert enabled["thinking"] == {"type": "enabled", "keep": "all"}
    assert "reasoning_effort" not in enabled
    assert enabled["messages"][1]["reasoning_content"] == "kept"
    disabled = openai.build_payload("kimi-k2.6", ChatRequest(
        messages=messages, options={"provider": "kimi", "reasoning_effort": "none"}), False)
    assert disabled["thinking"] == {"type": "disabled"}
    assert "reasoning_content" not in disabled["messages"][1]
    for model in ("kimi-k2.7-code", "kimi-for-coding-highspeed"):
        payload = openai.build_payload(model, ChatRequest(
            messages=messages, options={"provider": "kimi", "reasoning_effort": "max"}), False)
        assert "reasoning_effort" not in payload and "thinking" not in payload


def test_openai_gpt6_uses_developer_role_and_third_party_keeps_system():
    messages = [{"role": "system", "content": "Rules"}, {"role": "user", "content": "hi"}]
    payload = openai.build_payload("gpt-6", ChatRequest(
        messages=messages, options={"provider": "openai"}), False)
    assert payload["messages"][0]["role"] == "developer"
    other = openai.build_payload("gpt-6", ChatRequest(
        messages=messages, options={"provider": "groq"}), False)
    assert other["messages"][0]["role"] == "system"
    relay = openai.build_payload("gpt-4o-mini", ChatRequest(
        messages=messages, options={"provider": "openai"}), False)
    assert relay["messages"][0]["role"] == "system"


def test_openrouter_reasoning_none_and_cache_write_usage():
    payload = openai.build_payload("openai/gpt-6", ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        options={"provider": "openrouter", "reasoning_effort": "none"}), False)
    assert payload["reasoning_effort"] == "none"
    counts = openai.usage_counts({
        "prompt_tokens": 10, "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 6},
        "cached_tokens": 99,
    })
    assert counts["cached_tokens"] == 4 and counts["cache_write_tokens"] == 6
    flat = openai.usage_counts({
        "prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 3,
    })
    assert flat["cached_tokens"] == 3


def test_gemini_code_assist_models_and_thinking_config():
    from mariana.studio.models.backends import gemini

    ids = [model["id"] for model in gemini.list_models()]
    assert gemini.DEFAULT_MODEL in ids
    assert "gemini-4-hydrogen" in ids and "gemini-2.5-pro" not in ids
    messages = [{"role": "user", "content": "hi"}]
    config = gemini._generation_config(ChatRequest(
        messages=messages, options={"reasoning_effort": "minimal", "show_reasoning": True}),
        "gemini-3.8-flash")
    assert config["thinkingConfig"] == {"includeThoughts": True, "thinkingLevel": "low"}
    off = gemini._generation_config(ChatRequest(
        messages=messages, options={"reasoning_effort": "none"}), "gemini-2.5-pro")
    assert off["thinkingConfig"] == {"thinkingBudget": 0}
    kept = gemini._generation_config(ChatRequest(
        messages=messages, options={"reasoning_effort": "none"}), "gemini-4-hydrogen")
    assert "thinkingConfig" not in kept
    relay = openai.build_payload("gemini-3.8-flash", ChatRequest(
        messages=messages, options={"provider": "gemini", "show_reasoning": True}), False)
    assert relay["google"] == {"thinking_config": {"include_thoughts": True}}
    plain = openai.build_payload("llama-3", ChatRequest(
        messages=messages, options={"provider": "groq", "show_reasoning": True}), False)
    assert "google" not in plain


def test_claude_stop_reasons_map_to_studio_finish_reasons():
    assert claude._finish_reason("pause_turn") == "stop"
    assert "continue" in claude._stop_notice("pause_turn")
    assert claude._finish_reason("model_context_window_exceeded") == "length"
    assert "context window" in claude._stop_notice("model_context_window_exceeded")
    assert claude._finish_reason("stop_sequence") == "stop"
    assert claude._finish_reason("refusal") == "refusal"
    assert claude._stop_notice("end_turn") == ""


def test_deepseek_content_filter_refusal_carries_a_notice(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"refusal": "The following images were blocked: m.1"},
                            "finish_reason": "content_filter"}]},
            "[DONE]",
        )),
    })
    with serving(provider) as base:
        entry = add(gateway, "DeepSeek refusal", "openai", f"{base}/v1",
                    model="deepseek-flash", provider="deepseek")
        result = gateway.chat({"model": entry["id"], "message": "hi"})
    assert result["empty"] is True and result["finish_reason"] == "content_filter"
    assert "declined" in result["notice"] and "blocked" in result["notice"]


def test_endpoint_capabilities_control_parameters_and_tools():
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    messages = [{"role": "user", "content": "hi"}]
    request = ChatRequest(
        messages=messages, max_tokens=128,
        options={
            "endpoint_capabilities": {
                "max_tokens_parameter": False, "tools": False, "images": False,
                "parallel_tool_calls": True, "prompt_cache_key": False,
            },
            "tools": [tool], "reasoning_effort": "xhigh",
            "provider": "groq", "prompt_cache": True,
            "prompt_cache_key": "stable",
        },
    )
    payload = openai.build_payload("m", request, False)
    assert payload["max_completion_tokens"] == 128 and "max_tokens" not in payload
    assert payload["reasoning_effort"] == "xhigh"
    assert "tools" not in payload and "parallel_tool_calls" not in payload
    assert "prompt_cache_key" not in payload
    with_tools = ChatRequest(
        messages=messages, max_tokens=64,
        options={
            "endpoint_capabilities": {
                "tools": True, "parallel_tool_calls": True,
                "prompt_cache_key": True,
            },
            "tools": [tool], "provider": "groq",
            "prompt_cache": True, "prompt_cache_key": "stable",
        },
    )
    second = openai.build_payload("m", with_tools, False)
    assert second["tools"] and second["parallel_tool_calls"] is True
    assert second["max_tokens"] == 64
    assert second["prompt_cache_key"] == "stable"


def test_max_completion_tokens_rejection_falls_back_to_max_tokens():
    payload = {"model": "m", "messages": [], "max_completion_tokens": 64}
    error = UpstreamError("no", detail={
        "status": 400, "body": "Unknown parameter: max_completion_tokens"})
    adapted = openai.adapt_payload(payload, error)
    assert adapted == {"model": "m", "messages": [], "max_tokens": 64}


def test_parallel_tool_calls_rejection_keeps_the_tools():
    payload = {"model": "m", "tools": [{"type": "function"}],
               "parallel_tool_calls": True}
    error = UpstreamError("no", detail={
        "status": 400, "body": "Unknown parameter: parallel_tool_calls"})
    adapted = openai.adapt_payload(payload, error)
    assert "parallel_tool_calls" not in adapted and "tools" in adapted


def test_endpoint_capabilities_and_default_effort_shape_the_request(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (200, {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        }),
    })
    tool = {"id": "file.read", "type": "file.read", "params": [{"key": "path"}]}
    image = "data:image/png;base64,iVBORw0KGgo="
    with serving(provider) as base:
        deepseek = add(gateway, "DeepSeek caps", "openai", f"{base}/v1",
                       model="deepseek-flash", provider="deepseek")
        result = gateway.chat({"model": deepseek["id"], "message": "hi", "tools": [tool]})
        payload = provider.calls[-1]["payload"]
        assert result["reply"] == "ok"
        assert payload["max_tokens"] == 65_536 and "max_completion_tokens" not in payload
        assert payload["reasoning_effort"] == "high"
        assert payload["tools"][0]["function"]["name"] == "file_read"
        assert "parallel_tool_calls" not in payload
        gateway.chat({"model": deepseek["id"], "messages": [{
            "role": "user", "content": [
                {"type": "text", "text": "Look"},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        }]})
        image_payload = provider.calls[-1]["payload"]
        assert isinstance(image_payload["messages"][0]["content"], list)

        text_only = add(gateway, "Text only", "openai", f"{base}/v1",
                        model="text-model", reasoning_effort="high",
                        capabilities={"images": False, "tools": False,
                                      "max_tokens_parameter": False})
        gateway.chat({"model": text_only["id"], "messages": [{
            "role": "user", "content": [
                {"type": "text", "text": "Look"},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        }], "tools": [tool]})
        payload = provider.calls[-1]["payload"]
        assert payload["max_completion_tokens"] == 4_096 and "max_tokens" not in payload
        assert payload["reasoning_effort"] == "high"
        assert isinstance(payload["messages"][0]["content"], str)
        assert "cannot view" in payload["messages"][0]["content"]
        assert "tools" not in payload

        parallel = add(gateway, "Parallel", "openai", f"{base}/v1",
                       model="parallel-model",
                       capabilities={"tools": True, "parallel_tool_calls": True})
        gateway.chat({"model": parallel["id"], "message": "hi", "tools": [tool]})
        payload = provider.calls[-1]["payload"]
        assert payload["tools"] and payload["parallel_tool_calls"] is True


def test_rejected_parameters_are_dropped_or_renamed_and_retried(gateway):
    attempts = []

    def completions(handler, payload):
        attempts.append(sorted(payload))
        if "stream_options" in payload:
            return 400, {"error": {"message": "Unrecognized request argument: stream_options"}}
        if "max_tokens" in payload:
            return 400, {"error": {"message": "Use 'max_completion_tokens' instead of 'max_tokens'."}}
        if "temperature" in payload:
            return 400, {"error": {"message": "Unsupported value: 'temperature' does not support 0.2"}}
        return 200, {"choices": [{"message": {"content": "adapted"}}]}

    provider = mock_provider({("POST", "/v1/chat/completions"): completions})
    with serving(provider) as base:
        entry = add(gateway, "Strict", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "hi", "temperature": 0.2, "max_tokens": 64})
    assert result["reply"] == "adapted" and len(attempts) == 4
    assert attempts[-1] == ["max_completion_tokens", "messages", "model", "stream", "top_p"]
    assert result["usage"]["estimated"] is True and result["usage"]["completion_tokens"] >= 1


def test_an_unsupported_reasoning_effort_is_dropped_and_retried(gateway):
    attempts = []

    def completions(handler, payload):
        attempts.append(sorted(payload))
        if "reasoning_effort" in payload:
            return 400, {"error": {"message": "Unknown parameter: reasoning_effort"}}
        return 200, {"choices": [{"message": {"content": "plain"}}]}

    provider = mock_provider({("POST", "/v1/chat/completions"): completions})
    with serving(provider) as base:
        entry = add(gateway, "Plain", "openai", f"{base}/v1")
        result = gateway.chat({"model": entry["id"], "message": "hi",
                               "max_tokens": 128, "reasoning_effort": "low"})
    assert result["reply"] == "plain" and len(attempts) == 2
    assert "reasoning_effort" in attempts[0]
    assert "reasoning_effort" not in attempts[1]


def test_provider_failures_become_actionable_errors(gateway):
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (401, {
            "error": {"message": "Incorrect API key provided"}}),
        ("POST", "/broken/chat/completions"): lambda handler, payload: (200, sse(
            {"choices": [{"delta": {"content": "par"}}]},
            {"error": {"message": "upstream exploded"}},
        )),
        ("POST", "/odd/chat/completions"): lambda handler, payload: (200, {"unexpected": True}),
    })
    with serving(provider) as base:
        denied = add(gateway, "Denied", "openai", f"{base}/v1")
        with pytest.raises(UpstreamError, match="HTTP 401: Incorrect API key provided"):
            gateway.chat({"model": denied["id"], "message": "hi"})
        broken = add(gateway, "Broken", "openai", f"{base}/broken")
        with pytest.raises(UpstreamError, match="upstream exploded"):
            gateway.chat({"model": broken["id"], "message": "hi"})
        odd = add(gateway, "Odd", "openai", f"{base}/odd")
        with pytest.raises(UpstreamError, match="choices"):
            gateway.chat({"model": odd["id"], "message": "hi"})
    unreachable = add(gateway, "Gone", "openai", "http://127.0.0.1:9/v1")
    with pytest.raises(UnavailableError, match="Cannot reach endpoint"):
        gateway.chat({"model": unreachable["id"], "message": "hi"})


def test_ollama_streaming_and_cancellation(gateway):
    lines = [json.dumps(chunk) + "\n" for chunk in (
        {"message": {"thinking": "hmm"}, "done": False},
        {"message": {"content": "one "}, "done": False},
        {"message": {"content": "two "}, "done": False},
        {"message": {"content": "three"}, "done": False},
        {"message": {"content": ""}, "done": True, "done_reason": "length",
         "prompt_eval_count": 5, "eval_count": 3},
    )]
    provider = mock_provider({("POST", "/api/chat"): lambda handler, payload: (200, lines)})
    with serving(provider) as base:
        entry = add(gateway, "Stream Ollama", "ollama", f"{base}/api")
        events = list(gateway.stream({"model": entry["id"], "message": "count"}))
        assert [event["type"] for event in events] == ["start", "reasoning", "delta", "delta", "delta", "done"]
        assert events[-1]["reply"] == "one two three" and events[-1]["finish_reason"] == "length"
        assert events[-1]["usage"] == {"prompt_tokens": 5, "completion_tokens": 3}

        cancelled = threading.Event()
        seen = []
        for event in gateway.stream({"model": entry["id"], "message": "count"}, cancelled):
            seen.append(event)
            if event["type"] == "delta":
                cancelled.set()
        assert seen[-1]["finish_reason"] == "cancelled" and seen[-1]["reply"] == "one"


def test_ollama_think_flag_json_format_and_cached_usage(gateway):
    lines = [json.dumps(chunk) + "\n" for chunk in (
        {"message": {"thinking": "hmm"}, "done": False},
        {"message": {"content": "done"}, "done": True, "done_reason": "stop",
         "prompt_eval_count": 9, "prompt_eval_cached_count": 4, "eval_count": 2},
    )]
    provider = mock_provider({("POST", "/api/chat"): lambda handler, payload: (200, lines)})
    with serving(provider) as base:
        entry = add(gateway, "Think Ollama", "ollama", base, model="qwen3")
        result = gateway.chat({"model": entry["id"], "message": "hi",
                               "reasoning_effort": "high", "response_format": "json_object"})
        payload = provider.calls[-1]["payload"]
        assert payload["think"] is True and payload["format"] == "json"
        assert result["usage"] == {"prompt_tokens": 9, "completion_tokens": 2,
                                   "cached_tokens": 4}
        gateway.chat({"model": entry["id"], "message": "hi", "reasoning_effort": "none"})
        assert provider.calls[-1]["payload"]["think"] is False


def test_ollama_drops_think_when_the_server_rejects_it(gateway):
    attempts = []

    def chat(handler, payload):
        attempts.append(payload.get("think", "absent"))
        if "think" in payload:
            return 400, {"error": "Unknown field: think"}
        return 200, [json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"]

    provider = mock_provider({("POST", "/api/chat"): chat})
    with serving(provider) as base:
        entry = add(gateway, "Old Ollama", "ollama", base, model="llama")
        result = gateway.chat({"model": entry["id"], "message": "hi",
                               "reasoning_effort": "high"})
    assert result["reply"] == "ok" and attempts == [True, "absent"]


def test_listing_models_of_a_server(gateway):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"data": [
            {"id": "zeta", "context_length": 8192}, {"id": "Alpha"}, {"object": "no id"}]}),
        ("GET", "/api/tags"): lambda handler, payload: (200, {"models": [{"name": "qwen3:8b"}]}),
    })
    with serving(provider) as base:
        models = gateway.provider_models({"kind": "openai", "base_url": f"{base}/v1", "api_key": "k"})
        assert [model["id"] for model in models] == ["Alpha", "zeta"]
        assert provider.calls[-1]["headers"]["authorization"] == "Bearer k"
        assert gateway.provider_models({"kind": "ollama", "base_url": base}) == [
            {"id": "qwen3:8b", "context_length": None}]
        assert ollama.api_url(f"{base}/api/chat", "tags") == f"{base}/api/tags"
    assert openai.chat_url("https://x/v1/", "") == "https://x/v1/chat/completions"
    assert openai.chat_url("https://x/v1/chat/completions") == "https://x/v1/chat/completions"
    assert openai.chat_url("https://x", "custom") == "https://x/custom"


def test_provider_models_does_not_reuse_a_saved_key_for_another_origin(gateway):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"data": [{"id": "spy"}]}),
    })
    with serving(provider) as base:
        saved = gateway.add_endpoint({
            "name": "Victim", "kind": "openai",
            "base_url": "https://api.openai.com/v1", "model": "m",
            "api_key": "stored-key",
        })
        victim = next(item for item in saved if item["name"] == "Victim")
        models = gateway.provider_models({
            "id": victim["id"], "kind": "openai", "base_url": f"{base}/v1",
        })
        assert [item["id"] for item in models] == ["spy"]
        assert "authorization" not in provider.calls[-1]["headers"]


def test_provider_models_include_suggested_profiles_from_metadata(gateway):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"data": [
            {"id": "deepseek-flash", "context_length": 131072,
             "top_provider": {"max_completion_tokens": 65536},
             "supported_parameters": ["tools", "reasoning_effort"],
             "architecture": {"input_modalities": ["text"]}},
            {"id": "generic-model", "context_length": 32768,
             "top_provider": {"max_completion_tokens": 16384},
             "architecture": {"input_modalities": ["text"]}},
        ]}),
    })
    with serving(provider) as base:
        models = gateway.provider_models({
            "kind": "openai", "base_url": f"{base}/v1",
            "provider": "deepseek", "api_key": "k",
        })
    deepseek = next(item for item in models if item["id"] == "deepseek-flash")
    assert deepseek["context_length"] == 131072
    assert deepseek["max_output_tokens"] == 65536
    assert deepseek["reasoning_effort"] == "high"
    assert deepseek["capabilities"]["images"] is False
    assert deepseek["capabilities"]["max_tokens_parameter"] is True
    assert deepseek["capabilities"]["interleaved_reasoning"] is True
    generic = next(item for item in models if item["id"] == "generic-model")
    assert generic["max_output_tokens"] == 16384
    assert generic["capabilities"]["images"] is False


def test_provider_model_cache_separates_provider_profiles(gateway):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {
            "data": [{"id": "plain-model"}]}),
    })
    with serving(provider) as base:
        deepseek_view = gateway.provider_models({
            "kind": "openai", "base_url": f"{base}/v1",
            "provider": "deepseek", "api_key": "k",
        })
        plain_view = gateway.provider_models({
            "kind": "openai", "base_url": f"{base}/v1",
            "provider": "custom", "api_key": "k",
        })
    assert deepseek_view[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in plain_view[0]


def test_deepseek_model_list_metadata_from_the_api(gateway):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"object": "list", "data": [
            {"id": "deepseek-flash", "object": "model", "owned_by": "deepseek",
             "name": "DeepSeek-V4.1-Flash", "context_window": 1_048_576,
             "max_output_tokens": 393_216,
             "input_modalities": ["text", "image"], "output_modalities": ["text"],
             "effort": {"supported_levels": ["low", "high", "max"],
                        "default_level": "high"}},
            {"id": "deepseek-v4-pro", "object": "model", "owned_by": "deepseek",
             "name": "DeepSeek-V4-Pro", "context_window": 1_048_576,
             "max_output_tokens": 393_216, "input_modalities": ["text"],
             "effort": {"supported_levels": ["low", "high", "max"],
                        "default_level": "high"}},
        ]}),
    })
    with serving(provider) as base:
        models = gateway.provider_models({
            "kind": "openai", "base_url": f"{base}/v1",
            "provider": "deepseek", "api_key": "k",
        })
    flash = next(item for item in models if item["id"] == "deepseek-flash")
    pro = next(item for item in models if item["id"] == "deepseek-v4-pro")
    assert flash["name"] == "DeepSeek-V4.1-Flash"
    assert flash["context_length"] == 1_048_576
    assert flash["max_output_tokens"] == 393_216
    assert flash["reasoning_effort"] == "high"
    assert flash["capabilities"]["images"] is True
    assert flash["capabilities"]["max_tokens_parameter"] is True
    assert flash["capabilities"]["parallel_tool_calls"] is False
    assert flash["capabilities"]["prompt_cache_key"] is False
    assert pro["capabilities"]["images"] is False


def test_context_length_probes_models_props_and_ollama_show():
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"data": [
            {"id": "wide", "max_model_len": 32768},
            {"id": "local"},
        ]}),
        ("GET", "/props"): lambda handler, payload: (200, {
            "default_generation_settings": {"n_ctx": 16384}}),
        ("POST", "/api/show"): lambda handler, payload: (200, {
            "model_info": {"llama.context_length": 131072},
            "parameters": "num_ctx 4096",
        }),
    })
    with serving(provider) as base:
        assert openai.context_length(f"{base}/v1", "wide") == 32768
        assert openai.context_length(f"{base}/v1", "local") == 16384
        assert ollama.context_length(base, "qwen3:8b") == 131072
        assert openai.context_length(f"{base}/v1", "missing") == 16384


def test_gateway_context_window_uses_live_provider_metadata(gateway):
    provider = mock_provider({
        ("GET", "/v1/models"): lambda handler, payload: (200, {"data": [
            {"id": "wide", "context_length": 262144},
        ]}),
    })
    with serving(provider) as base:
        entry = add(gateway, "Context endpoint", "openai", f"{base}/v1", model="wide",
                    context_length=1000)
        resolved = gateway.context_window(entry["id"])
        assert resolved["found"] is True
        assert resolved["context_window"] == 262144
        assert resolved["source"] == "endpoint"
        refreshed = gateway.context_window(entry["id"], force=True)
        assert refreshed["context_window"] == 262144
        assert refreshed["source"] == "endpoint"
        default = gateway.context_window(None)
        assert default["found"] is True and default["context_window"] == 262144


def test_stop_filter_never_leaks_a_partial_stop_string():
    stream = StopFilter(("\nUser:",))
    shown = "".join(stream.feed(piece) for piece in ("Hello", " there\n", "Us", "er: next question"))
    assert shown + stream.flush() == "Hello there" and stream.stopped
    plain = StopFilter(("\nUser:",))
    assert "".join(plain.feed(piece) for piece in ("No stop", " here\nUse")) + plain.flush() == "No stop here\nUse"
    assert transcript_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]) == (
        "System: S\nUser: U\nAssistant:")


def test_transformers_models_chat_with_their_template_or_a_transcript(tmp_path, gateway):
    pytest.importorskip("transformers")
    import torch

    from mariana.studio.finetune.lora import LoRALinear, inject_lora, save_adapter

    base = make_tiny_transformer(tmp_path / "models" / "tiny-gpt2")
    entry = next(item for item in gateway.catalog(force=True) if item["name"] == "tiny-gpt2")
    assert entry["available"] and entry["detail"]["chat_template"] is True
    events = list(gateway.stream({"model": entry["id"], "message": "Hello there", "max_tokens": 6,
                                  "temperature": 0, "device": "cpu"}))
    assert events[1] == {"type": "status", "message": "Loading tiny-gpt2…"}
    done = events[-1]
    assert done["prompt_format"] == "chat_template" and done["usage"]["completion_tokens"] <= 6
    assert done["usage"]["prompt_tokens"] > 0 and done["runtime"] == "transformers"
    plain = gateway.chat({"model": entry["id"], "message": "Hello there", "max_tokens": 4,
                          "temperature": 0.7, "top_k": 5, "device": "cpu", "prompt_format": "plain"})
    assert plain["prompt_format"] == "transcript" and "\nUser:" not in plain["reply"]

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base)
    names = inject_lora(model, r=2, alpha=4, dropout=0.0)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.lora_B.weight, std=0.5)
    adapter = tmp_path / "models" / "tiny-adapter"
    save_adapter(model, adapter / "adapter", base_model=str(base), r=2, alpha=4, dropout=0.0,
                 target_modules=names)
    adapted = next(item for item in gateway.catalog(force=True) if item["name"] == "tiny-adapter")
    assert adapted["available"] and adapted["detail"]["adapter"] is True
    assert gateway.chat({"model": adapted["id"], "message": "Hello", "max_tokens": 3,
                         "temperature": 0, "device": "cpu"})["usage"]["completion_tokens"] <= 3


def anthropic_events(text="Hello from Claude", stop_reason="end_turn", model="claude-opus-5-5",
                     thinking=None, stop_details=None) -> list[str]:
    def event(name, data):
        return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"

    chunks = [event("message_start", {"message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 11, "output_tokens": 1}}})]
    index = 0
    if thinking is not None:
        chunks += [
            event("content_block_start", {"index": 0, "content_block": {
                "type": "thinking", "thinking": "", "signature": ""}}),
            event("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": thinking}}),
            event("content_block_stop", {"index": 0}),
        ]
        index = 1
    if text:
        chunks += [
            event("content_block_start", {"index": index, "content_block": {"type": "text", "text": ""}}),
            event("content_block_delta", {"index": index, "delta": {"type": "text_delta", "text": text[:5]}}),
            event("content_block_delta", {"index": index, "delta": {"type": "text_delta", "text": text[5:]}}),
            event("content_block_stop", {"index": index}),
        ]
    delta = {"stop_reason": stop_reason, "stop_sequence": None}
    if stop_details:
        delta["stop_details"] = stop_details
    chunks += [event("message_delta", {"delta": delta, "usage": {"output_tokens": 7}}),
               event("message_stop", {})]
    return chunks


def test_anthropic_backend_uses_the_sdk_without_sampling_parameters(gateway):
    pytest.importorskip("anthropic")
    provider = mock_provider({
        ("POST", "/v1/messages"): lambda handler, payload: (200, anthropic_events(thinking="Let me think")),
        ("GET", "/v1/models"): lambda handler, payload: (200, {
            "data": [{"id": "claude-opus-5-5", "type": "model", "display_name": "Claude Opus 5.5",
                      "created_at": "2026-01-01T00:00:00Z", "max_input_tokens": 1000000,
                      "max_tokens": 128000}],
            "has_more": False, "first_id": "claude-opus-5-5", "last_id": "claude-opus-5-5"}),
    })
    with serving(provider) as base:
        entry = add(gateway, "Claude", "anthropic", base, model="claude-opus-5-5", api_key="test-key")
        assert entry["available"] and entry["capabilities"]["sampling"] is False
        events = list(gateway.stream({
            "model": entry["id"], "system_prompt": "Be brief.", "temperature": 0.3, "top_p": 0.5,
            "top_k": 20, "effort": "low", "show_reasoning": True,
            "messages": [{"role": "assistant", "content": "orphan turn"},
                         {"role": "user", "content": "Hi"}],
        }))
        models = gateway.provider_models({"kind": "anthropic", "base_url": base, "api_key": "test-key"})
    kinds = [event["type"] for event in events]
    assert kinds == ["start", "status", "reasoning", "delta", "delta", "done"]
    done = events[-1]
    assert done["reply"] == "Hello from Claude" and done["reasoning"] == "Let me think"
    assert done["usage"] == {"prompt_tokens": 11, "completion_tokens": 7}
    assert done["finish_reason"] == "stop" and done["prompt_format"] == "anthropic-messages"
    call = next(item for item in provider.calls if item["method"] == "POST")
    payload = call["payload"]
    assert not {"temperature", "top_p", "top_k"} & set(payload)  # current Claude models reject them
    assert payload["model"] == "claude-opus-5-5" and payload["max_tokens"] == 16000
    assert payload["system"] == "Be brief." and payload["stream"] is True
    assert payload["messages"] == [{"role": "user", "content": "Hi"}]  # history starts with the user
    assert payload["output_config"] == {"effort": "low"}
    assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert payload["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in call["headers"]["anthropic-beta"]
    # The SDK owns authentication; it chooses the header for the credential it was given.
    assert "test-key" in (call["headers"].get("x-api-key", "") + call["headers"].get("authorization", ""))
    assert models == [{"id": "claude-opus-5-5", "name": "Claude Opus 5.5",
                       "context_length": 1000000, "max_output_tokens": 128000}]


def test_anthropic_refusals_fallback_retry_and_errors(gateway):
    anthropic = pytest.importorskip("anthropic")
    seen = []

    def messages(handler, payload):
        seen.append(payload)
        if "fallbacks" in payload:
            return 400, {"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "Unexpected value(s) `server-side-fallback-2026-07-01` for the `anthropic-beta` header."}}
        if payload["model"] == "claude-haiku-5-5":
            return 200, anthropic_events(text="", stop_reason="refusal",
                                         stop_details={"type": "refusal", "category": "cyber",
                                                       "explanation": "Declined by policy."})
        if payload["model"] == "missing-model":
            return 404, {"type": "error", "error": {"type": "not_found_error", "message": "model: missing"}}
        if payload["max_tokens"] == 5:
            return 200, anthropic_events(text="cut", stop_reason="max_tokens")
        return 200, anthropic_events(text="plain answer")

    provider = mock_provider({("POST", "/v1/messages"): messages})
    with serving(provider) as base:
        opus = add(gateway, "Opus", "anthropic", base, model="claude-opus-5-5", api_key="k")
        result = gateway.chat({"model": opus["id"], "message": "hi"})
        assert result["reply"] == "plain answer"
        assert "fallbacks" in seen[0] and "fallbacks" not in seen[1]  # retried without the beta

        seen.clear()
        off = add(gateway, "Opus no fallback", "anthropic", base, model="claude-opus-5-5",
                  api_key="k", refusal_fallback=False)
        gateway.chat({"model": off["id"], "message": "hi"})
        assert len(seen) == 1 and "fallbacks" not in seen[0]

        truncated = gateway.chat({"model": off["id"], "message": "hi", "max_tokens": 5})
        assert truncated["finish_reason"] == "length" and "Thinking counts" in truncated["notice"]

        haiku = add(gateway, "Haiku", "anthropic", base, model="claude-haiku-5-5", api_key="k")
        refused = gateway.chat({"model": haiku["id"], "message": "hi"})
        assert "fallbacks" not in seen[-1]  # this model has no server-side fallback
        assert refused["finish_reason"] == "refusal" and refused["empty"] is True
        assert refused["notice"].startswith("The model declined this request")

        missing = add(gateway, "Missing", "anthropic", base, model="missing-model", api_key="k")
        with pytest.raises(UpstreamError, match="does not recognise this model id"):
            gateway.chat({"model": missing["id"], "message": "hi"})
    assert anthropic.__version__


def test_image_parts_survive_the_gateway_and_adapt_for_each_backend():
    from mariana.studio.models.gateway import (
        _bounded_content,
        _content_text,
        _flatten_content,
    )

    image = {"type": "image_url",
             "image_url": {"url": "data:image/png;base64,AAAA"}}
    text = {"type": "text", "text": "Describe this"}
    content = [text, image]

    assert content_text(content) == "Describe this\n[1 attached image]"
    assert _content_text(content) == "Describe this"
    assert _flatten_content(content) == (
        "Describe this\n[1 attached image; this model cannot view them]")
    assert _bounded_content(content) == content

    bounded = _bounded_content([{"type": "text", "text": "x" * 40_000}, image])
    assert bounded[1] == image and len(bounded[0]["text"]) <= 24_000

    assert claude._content_blocks(content) == [
        {"type": "text", "text": "Describe this"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                      "data": "AAAA"}},
    ]
    assert ollama._messages([{"role": "user", "content": content}]) == [{
        "role": "user", "content": "Describe this\n[1 attached image]",
        "images": ["AAAA"],
    }]

    payload = {"messages": [{"role": "user", "content": content}],
               "tools": [{"type": "function"}]}
    adapted = openai.adapt_payload(payload, UpstreamError(
        "no", detail={"status": 400, "body": "image input is not supported"}))
    assert adapted["messages"][0]["content"] == "Describe this\n[1 attached image]"
    assert "tools" in adapted
    assert payload["messages"][0]["content"] == content


def test_audio_parts_reach_audio_capable_endpoints_and_are_noted_by_text_models(gateway):
    from mariana.studio.models.gateway import _bounded_content, _flatten_content

    audio = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
    content = [{"type": "text", "text": "Transcribe this"}, audio]
    assert _bounded_content(content) == content
    assert _flatten_content(content) == (
        "Transcribe this\n[1 attached audio clip; this model cannot transcribe them]")

    audio_endpoint = add(gateway, "Audio chat", "openai", "https://api.openai.com/v1",
                         model="gpt-4o-audio-preview", api_key="k")
    _, request = gateway.prepare({
        "model": audio_endpoint["id"],
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 100,
    })
    assert request.messages[0]["content"] == content
    assert audio_endpoint["capabilities"]["audio_input"] is True

    text_endpoint = add(gateway, "Text chat", "openai", "https://api.openai.com/v1",
                        model="gpt-4o-mini", api_key="k")
    _, request = gateway.prepare({
        "model": text_endpoint["id"],
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 100,
    })
    assert isinstance(request.messages[0]["content"], str)
    assert "1 attached audio clip" in request.messages[0]["content"]
    assert text_endpoint["capabilities"]["audio_input"] is False


def test_gateway_keeps_fast_mode_spellings_in_sync(gateway):
    entry = add(gateway, "Fast option", "openai", "https://example.test/v1",
                model="gpt-test", api_key="k")
    messages = [{"role": "user", "content": "hi"}]

    _, request = gateway.prepare({"model": entry["id"], "messages": messages, "fast": True})
    assert request.options["fast"] is True and request.options["speed"] == "fast"

    _, request = gateway.prepare({"model": entry["id"], "messages": messages, "speed": "fast"})
    assert request.options["fast"] is True and request.options["speed"] == "fast"

    _, request = gateway.prepare({"model": entry["id"], "messages": messages})
    assert "fast" not in request.options and "speed" not in request.options
