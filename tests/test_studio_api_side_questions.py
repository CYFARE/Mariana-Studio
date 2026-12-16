"""HTTP routes for side questions: snapshot, ask, stream, history, cancel and clear."""

from __future__ import annotations

import time

from tests.helpers import read_events, request, request_error, studio, wait_for


class FakeGateway:
    def stream(self, config, cancelled=None):
        time.sleep(0.01)
        yield {"type": "delta", "text": "Blue. "}
        yield {"type": "delta", "text": "We agreed."}
        yield {"type": "done", "reply": "Blue. We agreed.",
               "usage": {"completion_tokens": 3}, "finish_reason": "stop"}


def test_side_question_routes_round_trip(tmp_path):
    with studio(tmp_path) as (server, base):
        app = server.app
        app.side_questions.gateway = FakeGateway()
        captured = app.side_questions.capture("chat-abc", {
            "model": "fake-model", "model_name": "Fake",
            "system_prompt": "You are helpful.",
            "messages": [{"role": "user", "content": "We agreed on blue."}],
        })
        assert captured["available"] is True

        snapshot = request(base + "/api/side-questions/chat-abc/snapshot")
        assert snapshot["available"] is True and snapshot["model"] == "fake-model"

        started = request(base + "/api/side-questions/chat-abc", {
            "question": "Which colour?", "client_request_id": "c1"})
        request_id = started["request"]["id"]
        assert started["request"]["status"] == "running"

        done = wait_for(lambda: (
            lambda record: record if record["status"] == "completed" else None)(
            request(base + f"/api/side-questions/requests/{request_id}")["request"]),
            timeout=5)
        assert done["answer"] == "Blue. We agreed."

        events = read_events(
            base + f"/api/side-questions/requests/{request_id}/stream?since=0")
        assert events[-1]["type"] == "done"
        assert events[-1]["request"]["status"] == "completed"

        state = request(base + "/api/side-questions/chat-abc")
        assert state["count"] == 1 and state["requests"][0]["id"] == request_id

        history = request(base + "/api/side-questions/chat-abc/history?limit=5")
        assert history["count"] == 1 and history["items"][0]["answer"].startswith("Blue")

        cleared = request(base + "/api/side-questions/chat-abc", method="DELETE")
        assert cleared["cleared"] is True
        assert request(base + "/api/side-questions/chat-abc")["requests"] == []

        status, error = request_error(
            base + "/api/side-questions/requests/sq-ffffffff")
        assert status == 404 and "not found" in error["error"]


def test_missing_snapshot_returns_conflict(tmp_path):
    with studio(tmp_path) as (server, base):
        status, error = request_error(
            base + "/api/side-questions/nobody", {"question": "Hello?"})
        assert status == 409
        assert "snapshot" in error["error"]


def test_stream_route_validates_before_committing_sse(tmp_path):
    with studio(tmp_path) as (server, base):
        status, error = request_error(
            base + "/api/side-questions/requests/sq-ffffffff/stream")
        assert status == 404
        assert "not found" in error["error"]
