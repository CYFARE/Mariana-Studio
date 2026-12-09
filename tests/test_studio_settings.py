"""Tests for validated Studio settings, profiles and compaction controls."""

from __future__ import annotations

import pytest

from mariana.studio.errors import BadRequestError
from mariana.studio.settings import SettingsStore


def test_defaults_include_permissions_profiles_and_compaction(tmp_path):
    store = SettingsStore(tmp_path)
    settings = store.get()
    assert settings["tool_permissions"] == {"default": "allow", "tools": {}}
    assert settings["agent_profiles"] == {}
    assert settings["compaction_percent"] == 80
    assert settings["use_global_instructions"] is True


def test_permission_rules_are_normalized_and_bounded(tmp_path):
    store = SettingsStore(tmp_path)
    updated = store.update({"tool_permissions": {
        "default": "allow",
        "tools": {
            "shell.exec": {
                "default": "confirm",
                "always_allow": [{"pattern": "^git status", "case_sensitive": True}],
                "always_deny": ["rm\\s+-rf"],
            },
            "file.write": "confirm",
        },
    }})
    policy = updated["tool_permissions"]
    assert policy["tools"]["shell.exec"]["default"] == "confirm"
    assert policy["tools"]["shell.exec"]["always_allow"][0] == {
        "pattern": "^git status", "case_sensitive": True}
    assert policy["tools"]["file.write"]["default"] == "confirm"
    assert store.get()["tool_permissions"] == policy


def test_invalid_permission_rules_are_rejected(tmp_path):
    store = SettingsStore(tmp_path)
    with pytest.raises(BadRequestError, match="not a valid regular expression"):
        store.update({"tool_permissions": {
            "tools": {"shell.exec": {"always_deny": ["("]}}}
        })
    with pytest.raises(BadRequestError, match="must be allow, confirm or deny"):
        store.update({"tool_permissions": {"default": "sometimes"}})
    with pytest.raises(BadRequestError, match="must be an object"):
        store.update({"tool_permissions": ["allow"]})
    with pytest.raises(BadRequestError, match="unknown keys"):
        store.update({"tool_permissions": {"tools": {"shell.exec": {"always_denied": []}}}})


def test_profiles_are_validated_and_kept(tmp_path):
    store = SettingsStore(tmp_path)
    updated = store.update({"agent_profiles": {
        "review": {
            "description": "Read-only review",
            "tools": ["file.read", "file.search"],
            "model": "local-review",
            "effort": "high",
            "fast": False,
            "permission_default": "deny",
        },
    }})
    profile = updated["agent_profiles"]["review"]
    assert profile["tools"] == ["file.read", "file.search"]
    assert profile["permission_default"] == "deny"
    with pytest.raises(BadRequestError, match="unknown keys"):
        store.update({"agent_profiles": {"review": {"capabilities": []}}})
    with pytest.raises(BadRequestError, match="lowercase letters"):
        store.update({"agent_profiles": {"Not A Name": {}}})
    with pytest.raises(BadRequestError, match="permission_default"):
        store.update({"agent_profiles": {"review": {"permission_default": "maybe"}}})


def test_compaction_and_instruction_settings_are_clamped_at_the_boundary(tmp_path):
    store = SettingsStore(tmp_path)
    assert store.update({"compaction_percent": 60})["compaction_percent"] == 60
    assert store.update({"use_global_instructions": False})["use_global_instructions"] is False
    with pytest.raises(BadRequestError, match="between 50 and 95"):
        store.update({"compaction_percent": 20})
