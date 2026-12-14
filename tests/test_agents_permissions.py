"""Tool permission rules and the hardcoded shell denylist."""

from __future__ import annotations

import pytest

from mariana.agents.permissions import (
    ALLOW, CONFIRM, DENY, check_permission, dangerous_shell_command,
    has_shell_substitution, shell_segments,
)
from mariana.agents.tools import execute_ability


@pytest.mark.parametrize("command", [
    "rm -rf /",
    "rm -rf /*",
    "rm -fr /",
    "rm -r -f /",
    "rm --recursive --force /",
    "rm -rf ~",
    "rm -rf ~/",
    "rm -rf $HOME",
    "rm -rf ${HOME}/*",
    "rm -rf .",
    "rm -rf ./",
    "rm -rf ..",
    "rm -rf ../*",
    "cd /tmp && rm -rf /",
    "bash -c 'rm -rf /'",
    "echo $(rm -rf /)",
    "echo `rm -rf /`",
    "eval \"$(rm -rf /)\"",
    "echo $(echo $(rm -rf /))",
    "rm -rf /$(printf '')",
    "rm -rf $DIR",
    "rm -rf $PWD",
    "rm -rf $((0))",
    "rm -rf ~root",
    "rm -rf \"${DIR}\"/*",
    "rm -rf /$SUBDIR",
    "sudo -u user rm -rf /",
    "sudo -u user bash -c 'rm -rf /'",
    "nice -n 10 rm -rf /",
    "xargs rm -rf /",
    "su -c 'rm -rf /'",
    "runuser -c 'rm -rf /'",
    "chroot / rm -rf /",
    "setsid rm -rf /",
    "nohup rm -rf /",
    "timeout 5 rm -rf /",
    "busybox rm -rf /",
])
def test_catastrophic_recursive_deletes_are_blocked(command):
    assert dangerous_shell_command(command), command


@pytest.mark.parametrize("command", [
    "rm -rf build",
    "rm -rf /tmp/build",
    "rm -rf ~/projects/demo/build",
    "echo 'rm -rf / is dangerous'",
    "echo '$(rm -rf /)'",
    "rm -rf \"$HOME/build\"",
    "sudo -u user rm -rf build",
    "xargs rm -rf build",
    "su -c 'echo hello'",
    "chroot / ls",
    "timeout 5 sleep 1",
    "git status",
])
def test_ordinary_commands_are_not_blocked(command):
    assert not dangerous_shell_command(command), command


def test_shell_segments_split_chained_commands():
    assert shell_segments("ls && rm -rf /; echo ok") == ["ls", "rm -rf /", "echo ok"]
    assert shell_segments("git status | grep main") == ["git status", "grep main"]


def test_shell_substitutions_are_detected():
    assert has_shell_substitution("echo $(whoami)")
    assert has_shell_substitution("echo `whoami`")
    assert has_shell_substitution("echo ${HOME}")
    assert not has_shell_substitution("echo hello")


def test_policy_precedence_and_defaults():
    policy = {
        "default": ALLOW,
        "tools": {
            "shell.exec": {
                "default": CONFIRM,
                "always_allow": [{"pattern": "^git status"}],
                "always_deny": [{"pattern": r"\brm\b"}],
                "always_confirm": [{"pattern": "^sudo\b"}],
            },
        },
    }
    assert check_permission("shell.exec", {"command": "git status"}, policy)[0] == ALLOW
    assert check_permission("shell.exec", {"command": "sudo ls"}, policy)[0] == CONFIRM
    assert check_permission("shell.exec", {"command": "rm notes.txt"}, policy)[0] == DENY
    assert check_permission("shell.exec", {"command": "make test"}, policy)[0] == CONFIRM
    assert check_permission("file.read", {"path": "notes.txt"}, policy)[0] == ALLOW


def test_env_run_uses_the_same_dangerous_command_and_allow_rules():
    assert check_permission("env.run", {"command": "rm -rf /"})[0] == DENY
    policy = {
        "default": ALLOW,
        "tools": {"env.run": {
            "default": CONFIRM,
            "always_allow": [{"pattern": "^python -m pytest"}],
        }},
    }
    assert check_permission("env.run", {"command": "python -m pytest -q"}, policy)[0] == ALLOW
    # With a shell, an appended command is a second segment and the allow rule
    # no longer covers the whole line.
    assert check_permission("env.run", {
        "command": "python -m pytest -q; rm -rf build", "shell": True,
    }, policy)[0] == CONFIRM


def test_code_verify_commands_use_the_dangerous_command_and_allow_rules():
    assert check_permission("code.verify", {"commands": ["rm -rf /"]})[0] == DENY
    assert check_permission("code.verify", {
        "commands": [["rm", "-rf", "/"]],
    })[0] == DENY
    assert check_permission("code.verify", {
        "commands": [{"command": ["rm", "-rf", "/"]}],
    })[0] == DENY
    # The executor parses a JSON-list string; the permission check must too.
    assert check_permission("code.verify", {
        "commands": '["echo ok", "rm -rf /"]',
    })[0] == DENY
    policy = {
        "default": ALLOW,
        "tools": {"code.verify": {
            "default": CONFIRM,
            "always_allow": [{"pattern": "^python -m pytest"}],
        }},
    }
    assert check_permission("code.verify", {
        "commands": ["python -m pytest -q"],
    }, policy)[0] == ALLOW
    # Every check must be covered by an allow rule; one unexpected command
    # returns the tool default instead of inheriting the first check's rule.
    assert check_permission("code.verify", {
        "commands": ["python -m pytest -q", "npm test"],
    }, policy)[0] == CONFIRM


def test_browser_actions_are_visible_to_permission_rules():
    policy = {
        "default": ALLOW,
        "tools": {"browser.act": {
            "default": ALLOW,
            "always_deny": [{"pattern": "evil\\.example"}],
        }},
    }
    assert check_permission("browser.act", {
        "url": "https://good.example/",
        "actions": [{"type": "goto", "url": "https://evil.example/"}],
    }, policy)[0] == DENY
    assert check_permission("browser.act", {
        "url": "https://good.example/",
        "actions": [{"type": "click", "selector": "#go"}],
    }, policy)[0] == ALLOW


def test_new_browser_control_values_are_visible_to_permission_rules():
    dom_policy = {
        "default": ALLOW,
        "tools": {"browser.dom": {
            "default": ALLOW,
            "always_deny": [{"pattern": "#delete-account"}],
        }},
    }
    assert check_permission("browser.dom", {
        "action": "click", "selector": "#delete-account",
    }, dom_policy)[0] == DENY
    assert check_permission("browser.dom", {
        "action": "click", "selector": "#search",
    }, dom_policy)[0] == ALLOW

    session_policy = {
        "default": ALLOW,
        "tools": {"browser.session": {
            "default": ALLOW,
            "always_deny": [{"pattern": "evil\\.example"}],
        }},
    }
    assert check_permission("browser.session", {
        "action": "set_cookie", "name": "session", "value": "secret",
        "url": "https://evil.example/",
    }, session_policy)[0] == DENY
    assert check_permission("browser.session", {
        "action": "info",
    }, session_policy)[0] == ALLOW


def test_hardcoded_deny_wins_over_an_allow_policy(tmp_path):
    policy = {"default": ALLOW, "tools": {"shell.exec": {"default": ALLOW}}}
    result = execute_ability(
        {"id": "probe", "type": "shell.exec", "config": {}},
        {"command": "rm -rf /"},
        {"agent": {"id": "test"}}, tmp_path, os_access=True, permissions=policy,
    )
    assert result["ok"] is False
    assert result["permission"] == DENY
    assert "built-in safety" in result["error"]


def test_command_substitution_cannot_bypass_the_hard_deny():
    policy = {"default": ALLOW, "tools": {}}
    decision, reason = check_permission(
        "shell.exec", {"command": "echo $(rm -rf /)"}, policy)
    assert decision == DENY
    assert "built-in safety" in reason


def test_unclosed_substitution_target_is_not_a_hard_deny_bypass():
    assert dangerous_shell_command("rm -rf $(echo /)")
    assert dangerous_shell_command("rm -rf `echo /`")
    decision, reason = check_permission(
        "shell.exec", {"command": "rm -rf $(echo /)"}, {"default": ALLOW})
    assert decision == DENY
    assert "built-in safety" in reason


def test_allow_rule_covers_every_shell_segment():
    policy = {
        "default": CONFIRM,
        "tools": {"shell.exec": {
            "default": CONFIRM,
            "always_allow": [{"pattern": "^git status"}],
        }},
    }
    assert check_permission("shell.exec", {"command": "git status"}, policy)[0] == ALLOW
    assert check_permission(
        "shell.exec", {"command": "git status; rm -rf build"}, policy)[0] == CONFIRM
    assert check_permission(
        "shell.exec", {"command": "git status && git diff"}, policy)[0] == CONFIRM


def test_allow_rule_cannot_cover_a_shell_substitution():
    policy = {
        "default": CONFIRM,
        "tools": {"shell.exec": {
            "default": CONFIRM,
            "always_allow": [{"pattern": "^echo"}],
        }},
    }
    assert check_permission("shell.exec", {"command": "echo hello"}, policy)[0] == ALLOW
    decision, reason = check_permission(
        "shell.exec", {"command": "echo x:$(id -u)"}, policy)
    assert decision == DENY
    assert "substitution" in reason

    env_policy = {
        "default": CONFIRM,
        "tools": {"env.run": {
            "default": CONFIRM,
            "always_allow": [{"pattern": "^echo"}],
        }},
    }
    assert check_permission("env.run", {
        "command": "echo x:$(id -u)", "shell": True,
    }, env_policy)[0] == DENY
    # Without a shell the command is split with shlex and never expanded, so the
    # allow rule stands.
    assert check_permission("env.run", {
        "command": "echo x:$(id -u)", "shell": False,
    }, env_policy)[0] == ALLOW

    # An unrestricted default still allows the command; nothing needs checking.
    unrestricted = {"default": ALLOW, "tools": {}}
    assert check_permission(
        "shell.exec", {"command": "echo x:$(id -u)"}, unrestricted)[0] == ALLOW


def test_deny_path_rule_sees_the_normalised_path():
    policy = {
        "default": ALLOW,
        "tools": {"file.read": {"always_deny": [{"pattern": "^secrets/"}]}},
    }
    for path in ("secrets/key.txt", "./secrets/key.txt", "notes/../secrets/key.txt",
                 "secrets\\key.txt"):
        assert check_permission("file.read", {"path": path}, policy)[0] == DENY, path
    assert check_permission("file.read", {"path": "notes/key.txt"}, policy)[0] == ALLOW


def test_confirm_requires_a_callback_and_can_be_approved(tmp_path):
    policy = {"default": ALLOW, "tools": {"shell.exec": {"default": CONFIRM}}}
    ability = {"id": "probe", "type": "shell.exec", "config": {}}
    denied = execute_ability(
        ability, {"command": "printf confirm"}, {"agent": {"id": "test"}}, tmp_path,
        os_access=True, permissions=policy,
    )
    assert denied["ok"] is False and denied["permission"] == CONFIRM
    assert "cannot ask for permission" in denied["error"]

    seen = []

    def approve(tool_type, arguments, reason):
        seen.append((tool_type, arguments.get("command"), reason))
        return True

    approved = execute_ability(
        ability, {"command": "printf confirmed"}, {"agent": {"id": "test"}}, tmp_path,
        os_access=True, permissions=policy, confirm=approve,
    )
    assert approved["ok"] is True and approved["stdout"] == "confirmed"
    assert seen and seen[0][0] == "shell.exec"
