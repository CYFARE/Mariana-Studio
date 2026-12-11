"""Tests for validated Studio settings, profiles and compaction controls."""

from __future__ import annotations

import json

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


def test_unified_sections_are_validated(tmp_path):
    store = SettingsStore(tmp_path)
    settings = store.get()
    assert settings["appearance"]["theme"] == "system"
    assert settings["workbench"]["terminal_font_size"] == 13
    assert settings["mcp_servers"] == [] and settings["acp_agents"] == []
    assert settings["team"]["enabled"] is False
    assert settings["team"]["default_transport"] == "auto"
    assert settings["team"]["enabled_transports"] == []
    assert settings["access_control"] == {"enabled": False}

    updated = store.update({
        "appearance": {"theme": "midnight", "density": "compact", "font_scale": 110},
        "workbench": {"terminal_shell": "/bin/bash", "browser_home": "https://example.com"},
        "mcp_servers": [{
            "id": "docs", "name": "Docs", "command": "server", "args": ["--stdio"],
            "env": {"TOKEN": "x"}, "enabled": True,
        }],
        "acp_agents": [{
            "id": "reviewer", "command": "agent", "auto_approve": True,
        }],
        "team": {"enabled": True, "stun_urls": ["stun:stun.example.org:3478"],
                 "default_transport": "lan", "enabled_transports": ["lan", "voip"]},
        "access_control": {"enabled": True, "session_minutes": 60},
    })
    assert updated["appearance"]["theme"] == "midnight"
    assert updated["appearance"]["density"] == "compact"
    assert updated["mcp_servers"][0]["args"] == ["--stdio"]
    assert updated["acp_agents"][0]["auto_approve"] is True
    assert updated["team"]["stun_urls"] == ["stun:stun.example.org:3478"]
    assert updated["team"]["default_transport"] == "lan"
    assert updated["team"]["enabled_transports"] == ["lan", "voip"]
    # The legacy key is accepted but not stored: sessions do not expire.
    assert updated["access_control"] == {"enabled": True}

    with pytest.raises(BadRequestError, match="appearance.theme"):
        store.update({"appearance": {"theme": "neon"}})
    with pytest.raises(BadRequestError, match="command is required"):
        store.update({"mcp_servers": [{"id": "bad"}]})
    with pytest.raises(BadRequestError, match="unique"):
        store.update({"mcp_servers": [
            {"id": "same", "command": "a"}, {"id": "same", "command": "b"}]})
    with pytest.raises(BadRequestError, match="stun"):
        store.update({"team": {"stun_urls": ["http://not-a-stun-server"]}})
    with pytest.raises(BadRequestError, match="font_scale"):
        store.update({"appearance": {"font_scale": 500}})
    with pytest.raises(BadRequestError, match="default_transport"):
        store.update({"team": {"default_transport": "telepathy"}})
    with pytest.raises(BadRequestError, match="unknown methods"):
        store.update({"team": {"enabled_transports": ["telepathy"]}})


def test_turn_credentials_are_write_only_and_survive_a_blank_save(tmp_path):
    from mariana.studio.settings import redact

    store = SettingsStore(tmp_path)
    store.update({"team": {"turn_url": "turn:turn.example.org:3478",
                           "turn_username": "mariana",
                           "turn_credential": "secret-value"}})
    public = redact(store.get())
    assert "turn_credential" not in public["team"]
    assert public["team"]["has_turn_credential"] is True
    store.update({"team": {"enabled": True}})
    assert store.get()["team"]["turn_credential"] == "secret-value"


def test_partial_section_saves_keep_other_fields(tmp_path):
    store = SettingsStore(tmp_path)
    store.update({"appearance": {"theme": "forest", "density": "compact"}})
    store.update({"appearance": {"font_scale": 120}})
    appearance = store.get()["appearance"]
    assert appearance["theme"] == "forest" and appearance["density"] == "compact"
    assert appearance["font_scale"] == 120

    store.update({"access_control": {"enabled": True, "session_minutes": 60}})
    store.update({"access_control": {"session_minutes": 120}})
    access = store.get()["access_control"]
    assert access == {"enabled": True}


def test_removed_access_control_keys_are_dropped_on_save(tmp_path):
    path = tmp_path / "agent-workspace" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"access_control": {
        "enabled": True, "session_minutes": 60,
        "max_attempts": 3, "lockout_seconds": 30, "allow_viewers": False,
    }}), encoding="utf-8")
    store = SettingsStore(tmp_path)
    updated = store.update({"access_control": {"session_minutes": 90}})
    assert updated["access_control"] == {"enabled": True}


def test_command_environments_are_write_only_and_survive_edits(tmp_path):
    from mariana.studio.settings import redact

    store = SettingsStore(tmp_path)
    store.update({"mcp_servers": [{
        "id": "docs", "command": "server", "env": {"TOKEN": "secret"},
    }]})
    public = redact(store.get())
    assert "env" not in public["mcp_servers"][0]
    assert public["mcp_servers"][0]["has_env"] is True
    # An edit from the settings UI omits env; the stored secret must survive.
    store.update({"mcp_servers": [{
        "id": "docs", "command": "server", "name": "Docs",
    }]})
    entry = store.get()["mcp_servers"][0]
    assert entry["env"] == {"TOKEN": "secret"} and entry["name"] == "Docs"
    # New values merge over the old map rather than replacing it wholesale.
    store.update({"mcp_servers": [{
        "id": "docs", "command": "server", "env": {"OTHER": "two"},
    }]})
    assert store.get()["mcp_servers"][0]["env"] == {"TOKEN": "secret", "OTHER": "two"}
