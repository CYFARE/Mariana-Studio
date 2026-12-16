"""Shared sandbox policy normalization and Chat executor wiring."""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

from mariana.studio.chat_tools import tool_definitions, tool_executor
from mariana.studio.sandbox import permission_policy, sandbox_policy


def test_sandbox_policy_normalises_settings():
    policy = sandbox_policy(lambda: {"sandbox": {
        "mode": "required", "env_allow": ["FOO", " FOO ", "", 42],
        "network_allow": ["*.example.com"], "network_deny": ["bad.example.com"],
        "memory_mb": 512, "cpu_seconds": 30}})
    assert policy == {
        "mode": "required", "env_allow": ["FOO", "42"],
        "network_allow": ["*.example.com"], "network_deny": ["bad.example.com"],
        "memory_mb": 512, "cpu_seconds": 30,
    }
    assert sandbox_policy(lambda: {}) == {
        "mode": "off", "env_allow": [], "network_allow": [], "network_deny": [],
        "memory_mb": 0, "cpu_seconds": 0,
    }
    assert permission_policy(lambda: {"tool_permissions": {"default": "deny"}}) == {
        "default": "deny", "tools": {}}


def test_chat_executor_passes_the_sandbox_policy_to_abilities(tmp_path, monkeypatch):
    captured = {}

    def fake_execute(ability, values, context, root, **kwargs):
        captured.update(kwargs)
        captured["ability"] = ability
        return {"ok": True, "status": 200, "url": values["url"]}

    monkeypatch.setattr("mariana.studio.chat_tools.execute_ability", fake_execute)
    tools = tool_definitions(True, False, True)
    execute = tool_executor(
        tmp_path, None, tools, threading.Event(),
        sandbox={"env_allow": ["KEEP"], "network_allow": ["*.example.com"],
                 "network_deny": ["blocked.example.com"]})
    observation, ok = execute({"id": "a1"}, "http.fetch",
                              {"url": "https://example.com/data"})
    assert ok is True and observation["status"] == 200
    assert captured["env_allow"] == ["KEEP"]
    assert captured["network_allow"] == ["*.example.com"]
    assert captured["network_deny"] == ["blocked.example.com"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX resource limits")
def test_cpu_limit_terminates_a_runaway_command(tmp_path):
    from mariana.agents.tools import execute_ability

    started = time.monotonic()
    result = execute_ability(
        {"id": "shell.exec", "type": "shell.exec", "config": {}},
        {"command": f"{sys.executable} -c 'while True: pass'", "timeout": 8},
        {}, tmp_path, os_access=True, cpu_seconds=1)
    elapsed = time.monotonic() - started
    assert result["ok"] is False
    assert elapsed < 7.0
