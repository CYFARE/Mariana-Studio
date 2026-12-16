"""HTTP routes for LLM telemetry and model failover health."""

from __future__ import annotations

from types import SimpleNamespace

from tests.helpers import request, request_error, studio


def test_llm_telemetry_routes(tmp_path):
    with studio(tmp_path) as (server, base):
        app = server.app
        messages = [{"role": "user", "content": "hello"}]
        app.llm_telemetry.record_success(
            "model-x", {"messages": messages, "telemetry_lane": "ide"},
            SimpleNamespace(messages=messages, max_tokens=64),
            {"elapsed": 0.4, "reply": "hi",
             "usage": {"prompt_tokens": 12, "completion_tokens": 3}})
        assert app.llm_telemetry.flush(timeout=3.0) is True

        summary = request(base + "/api/llm/telemetry?days=1")
        assert summary["totals"]["calls"] == 1
        assert summary["totals"]["input_tokens"] == 12
        assert summary["by_model"][0]["model"] == "model-x"

        calls = request(base + "/api/llm/telemetry/calls?lane=ide")
        assert calls["total"] == 1
        call_id = calls["calls"][0]["id"]
        record = request(base + f"/api/llm/telemetry/calls/{call_id}")
        assert record["call"]["model"] == "model-x"

        status, error = request_error(
            base + "/api/llm/telemetry/calls/999999")
        assert status == 404
        status, error = request_error(base + "/api/llm/telemetry/calls/not-a-number")
        assert status == 400

        assert request(base + "/api/llm/telemetry/prune", {})["deleted"] == 0
        assert request(base + "/api/llm/telemetry", method="DELETE")["deleted"] == 1
        assert request(base + "/api/llm/telemetry")["totals"]["calls"] == 0


def test_model_health_routes(tmp_path):
    with studio(tmp_path) as (server, base):
        app = server.app
        app.gateway.failover.mark_failure("paid", "insufficient quota")
        health = request(base + "/api/models/health")
        assert health["models"][0]["model"] == "paid"
        assert health["models"][0]["open"] is True

        reset = request(base + "/api/models/health/reset", {"model": "paid"})
        assert reset["models"] == []
        assert app.gateway.failover.available("paid") is True
