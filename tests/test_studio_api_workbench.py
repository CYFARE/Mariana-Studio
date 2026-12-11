"""Workbench HTTP routes: status and a clear capture error without a browser."""

from __future__ import annotations

from tests.helpers import request, request_error, studio


def test_workbench_status_reports_shared_services(tmp_path):
    with studio(tmp_path) as (_, base):
        status = request(base + "/api/workbench")["workbench"]
        assert set(status) == {"browser", "terminal", "assistant"}
        assert "enabled" in status["terminal"]
        assert "model" in status["assistant"]


def test_capture_without_an_open_browser_is_a_conflict(tmp_path):
    with studio(tmp_path) as (_, base):
        status, body = request_error(base + "/api/workbench/browser")
        assert status == 409
        assert "Open the browser panel first" in body["error"]


def test_empty_assistant_prompt_is_rejected(tmp_path):
    with studio(tmp_path) as (_, base):
        status, body = request_error(base + "/api/workbench/assistant", {"prompt": " "})
        assert status == 400 and "Ask the assistant" in body["error"]
