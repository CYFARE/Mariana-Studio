"""LLM call telemetry: measured context composition, usage and bounded records."""

from __future__ import annotations

from types import SimpleNamespace

from mariana.studio.models.telemetry import ModelTelemetry, measure_request


def _request(messages, max_tokens=256):
    return SimpleNamespace(messages=messages, max_tokens=max_tokens,
                           temperature=0.2, top_p=0.95, top_k=0)


def test_measure_request_breaks_down_roles_tools_and_tool_results():
    config = {
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "Tool results:\n" + "x" * 200},
        ],
        "tools": [{"id": "file.read", "description": "read"}],
    }
    measured = measure_request(config, None)
    assert measured["system_static_bytes"] > 0
    assert measured["messages_user_bytes"] > 0
    assert measured["messages_assistant_bytes"] > 0
    assert measured["tools_bytes"] > 0
    assert measured["tool_result_bytes"] > 100
    assert measured["message_count"] == 4 and measured["tool_count"] == 1


def test_record_success_failure_summary_calls_and_clear(tmp_path):
    service = ModelTelemetry(tmp_path)
    try:
        messages = [{"role": "system", "content": "rules"},
                    {"role": "user", "content": "hello"}]
        config = {"messages": messages, "tools": [], "telemetry_lane": "ide"}
        request = _request(messages)
        service.record_success("model-a", config, request, {
            "elapsed": 1.2, "reply": "answer",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                      "cached_tokens": 40},
        })
        service.record_success("model-a", config, request, {
            "elapsed": 0.8, "reply": "answer",
            "usage": {"prompt_tokens": 200, "completion_tokens": 30},
        })
        service.record_failure("model-a", config, "rate limit", elapsed=0.1)
        assert service.flush(timeout=3.0) is True

        summary = service.summary(days=1)
        assert summary["totals"]["calls"] == 3
        assert summary["totals"]["input_tokens"] == 300
        assert summary["totals"]["output_tokens"] == 50
        assert summary["totals"]["cache_read"] == 40
        model = summary["by_model"][0]
        assert model["model"] == "model-a" and model["lanes"] == ["ide"]
        assert 0 < model["shares"]["system"] < 1
        assert model["input_p90"] >= 100

        calls = service.calls(lane="ide", status="error")
        assert calls["total"] == 1
        assert calls["calls"][0]["error"] == "rate limit"
        ok_calls = service.calls(status="ok")
        assert ok_calls["total"] == 2

        first_id = ok_calls["calls"][-1]["id"]
        record = service.get_call(first_id)
        assert record["model"] == "model-a"
        try:
            service.get_call(999_999)
            raise AssertionError("missing call should fail")
        except LookupError:
            pass

        assert service.prune()["deleted"] == 0
        assert service.clear()["deleted"] == 3
        assert service.summary()["totals"]["calls"] == 0
    finally:
        service.close()


def test_opt_in_bodies_are_redacted_and_bounded(tmp_path):
    service = ModelTelemetry(tmp_path, settings=lambda: {"llm_telemetry": {
        "record_bodies": True, "body_chars": 2000}})
    try:
        messages = [{"role": "user", "content": "Authorization: Bearer sk-secret-123456"}]
        config = {"messages": messages, "system_prompt": "Be safe."}
        service.record_success("model-b", config, _request(messages), {
            "elapsed": 0.2, "reply": "token sk-secret-123456",
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })
        service.flush(timeout=3.0)
        record = service.calls()["calls"][0]
        assert record["request_json"]
        assert "sk-secret-123456" not in record["request_json"]
        assert "sk-secret-123456" not in record["response_text"]
    finally:
        service.close()


def test_disabled_context_telemetry_skips_writes(tmp_path):
    service = ModelTelemetry(tmp_path, settings=lambda: {"llm_telemetry": {
        "context_enabled": False, "record_bodies": False}})
    try:
        messages = [{"role": "user", "content": "hello"}]
        service.record_success("m", {"messages": messages}, _request(messages), {
            "elapsed": 0.1, "usage": {"prompt_tokens": 5}})
        service.flush(timeout=2.0)
        assert service.calls()["total"] == 0
        assert service.summary()["enabled"] is False
    finally:
        service.close()
