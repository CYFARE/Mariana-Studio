"""Shared sandbox policy normalization and executor limits."""

from __future__ import annotations

import os
import sys
import time

import pytest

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
