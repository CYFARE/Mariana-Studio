"""Chat tool catalogue, executor safety checks, traffic redaction and options."""

from __future__ import annotations

import threading

from mariana.studio.chat_tools import (
    accepted_executor_options, redact_har, redact_traffic_listing,
    tool_definitions, tool_executor,
)


def _tools(extra=None):
    tools = tool_definitions(files=True, write=True, web=True, os_access=True)
    if extra:
        tools.extend(extra)
    return tools


def test_chat_catalogue_exposes_the_data_archive_and_patch_tools():
    read_only = {tool["id"] for tool in tool_definitions(files=True, write=False, web=False)}
    assert {"json.query", "json.validate", "text.diff", "code.symbols", "archive.list",
            "time.calc"} <= read_only
    assert "file.patch" not in read_only and "archive.extract" not in read_only
    writes = {tool["id"] for tool in tool_definitions(files=True, write=True, web=False)}
    assert {"file.patch", "file.move", "file.copy", "csv.write", "archive.extract",
            "archive.create"} <= writes
    assert "archive.extract" not in tool_definitions(files=False, write=False, web=False)


def test_accepted_executor_options_filters_fixed_signature_doubles():
    def fixed(root, workspace, tools, cancelled, os_access=False, run_id="chat",
              permissions=None, skills=None):
        return None

    options = {"skills": "S", "traffic": "T", "shells": "H", "owner": "O"}
    assert accepted_executor_options(fixed, options) == {"skills": "S"}

    def flexible(**kwargs):
        return None

    assert accepted_executor_options(flexible, options) == options


def test_traffic_tool_results_are_redacted_and_scoped_to_the_chat(tmp_path):
    class FakeTraffic:
        def __init__(self):
            self.calls = []

        def search(self, query, **kwargs):
            self.calls.append(("search", query, kwargs))
            return {"exchanges": [{
                "id": "tx-1", "url": "https://user:pass@example.test/x?token=sk-abcdefghijklmno",
                "request_headers": [["Authorization", "Bearer secret123"]],
                "request_body": "password=hunter2",
                "response_body": '{"api_key": "sk-secretvalue1234567"}',
                "response_preview": "Authorization: Bearer preview-secret-token",
            }]}

        def get(self, identifier, **kwargs):
            self.calls.append(("get", identifier, kwargs))
            return {
                "id": identifier,
                "url": "https://user:pass@example.test/x",
                "request_headers": {"Authorization": "Bearer secret123",
                                    "Cookie": "sid=abc123"},
                "response_headers": [["Set-Cookie", "session=xyz"]],
                "response_body": "Authorization: Bearer body-secret",
                "response_preview": "api_key=sk-abcdefghijklmno",
            }

        def export_har(self, **kwargs):
            self.calls.append(("har", kwargs))
            return {"log": {"entries": [{
                "request": {
                    "url": "https://user:pass@example.test/x",
                    "headers": [{"name": "Authorization", "value": "Bearer secret123"}],
                    "cookies": [{"name": "sid", "value": "abc123"}],
                    "postData": {"text": '{"password": "hunter2"}'},
                },
                "response": {
                    "headers": {"Set-Cookie": "session=xyz"},
                    "cookies": [{"name": "sess", "value": "xyz789"}],
                    "content": {"text": "api_key=sk-abcdefghijklmno"},
                },
            }]}}

        def replay(self, identifier, **kwargs):
            self.calls.append(("replay", identifier, kwargs))
            return {"exchange": {
                "id": "tx-2",
                "url": "https://user:pass@example.test/x",
                "request_headers": [["Authorization", "Bearer secret123"]],
                "response_body": "Authorization: Bearer replay-secret",
            }}

    traffic = FakeTraffic()
    execute = tool_executor(
        tmp_path, tmp_path, _tools(), threading.Event(), traffic=traffic,
        chat_id="chat-red01", workspace_id="ws-1")
    observation, ok = execute(
        {"id": "a1"}, "traffic.search", {"query": "token", "limit": 5})
    assert ok is True and traffic.calls[-1][2]["session_id"] == "chat-red01"
    row = observation["exchanges"][0]
    for secret in ("user:pass", "sk-abcdefghijklmno", "secret123", "hunter2",
                   "sk-secretvalue1234567", "preview-secret-token"):
        assert secret not in str(row), secret

    observation, ok = execute({"id": "a1"}, "traffic.get", {"id": "tx-1"})
    assert ok is True
    for secret in ("user:pass", "secret123", "abc123", "xyz", "body-secret",
                   "sk-abcdefghijklmno"):
        assert secret not in str(observation), secret

    observation, ok = execute({"id": "a1"}, "traffic.har", {"limit": 2})
    assert ok is True and traffic.calls[-1][1]["session_id"] == "chat-red01"
    for secret in ("user:pass", "secret123", "abc123", "hunter2", "xyz", "xyz789",
                   "sk-abcdefghijklmno"):
        assert secret not in str(observation), secret

    observation, ok = execute({"id": "a1"}, "traffic.replay", {"id": "tx-1"})
    assert ok is True
    assert traffic.calls[-1][2]["session_id"] == "chat-red01"
    assert traffic.calls[-1][2]["workspace_id"] == "ws-1"
    assert "secret123" not in str(observation) and "replay-secret" not in str(observation)


def test_redaction_helpers_cover_listings_and_har_cookies():
    listing = redact_traffic_listing({"exchanges": [{
        "url": "https://u:p@example.test/", "request_headers": {"Cookie": "a=b"}}]})
    assert "u:p" not in str(listing) and "a=b" not in str(listing)
    har = redact_har({"log": {"entries": [{"request": {
        "cookies": [{"name": "sid", "value": "secret"}],
        "headers": [{"name": "X-Api-Key", "value": "k"}],
        "url": "https://x.test/?api_key=abc",
        "queryString": [
            {"name": "api_key", "value": "abc"},
            {"name": "page", "value": "2"},
            {"name": "q", "value": "token=sk-abcdefghijklmno"},
        ],
    }, "response": {"cookies": [{"name": "r", "value": "v"}], "content": {"text": "x"}}}]}})
    assert "secret" not in str(har) and "api_key=abc" not in str(har)
    assert "k" not in str(har["log"]["entries"][0]["request"]["headers"])
    assert har["log"]["entries"][0]["response"]["cookies"][0]["value"] == "[redacted]"
    query = har["log"]["entries"][0]["request"]["queryString"]
    assert query[0]["value"] == "[redacted]"
    assert query[1]["value"] == "2"
    assert "sk-abcdefghijklmno" not in query[2]["value"]


def test_allow_thread_approval_is_remembered_without_prompting_again():
    from mariana.studio.chat_tools import approval_confirmer

    class FakeApprovals:
        def __init__(self):
            self.registered = []
            self.withdrawn = []

        def register(self, entry, resolve, timeout=None, request_id=None):
            self.registered.append(entry)
            resolve("allow_thread" if entry["tool"] == "file.write" else "deny")
            return {"id": f"req-{len(self.registered)}"}

        def withdraw(self, request_id, reason=""):
            self.withdrawn.append((request_id, reason))

    approvals = FakeApprovals()
    confirm = approval_confirmer(approvals, threading.Event(), parent_id="chat-allow1")
    assert confirm("file.write", {"path": "a.txt"}, "write") is True
    assert confirm("file.write", {"path": "b.txt"}, "write") is True
    assert len(approvals.registered) == 1
    assert confirm("shell.exec", {"command": "ls"}, "run") is False
    assert len(approvals.registered) == 2


def test_shell_tools_inherit_shell_exec_permissions_and_denylist(tmp_path):
    class FakeShells:
        def __init__(self):
            self.opened = 0
            self.sent = []

        def list(self, owner):
            return {"sessions": [], "count": 0}

        def open(self, owner, **kwargs):
            self.opened += 1
            return {"session_id": "sh-0123456789abcdef"}

        def send(self, owner, session_id, text, *, enter=None, keys=None):
            self.sent.append({"text": text, "enter": enter, "keys": keys})
            return {"sent": True}

    shells = FakeShells()
    policy = {"default": "allow", "tools": {"shell.exec": {
        "always_deny": [{"argv": ["rm", "-rf"]}],
    }}}
    execute = tool_executor(
        tmp_path, tmp_path, _tools(), threading.Event(), os_access=True,
        shells=shells, permissions=policy, owner="chat-shell99")
    observation, ok = execute({"id": "a1"}, "shell.open", {"command": "rm -rf build"})
    assert ok is False and observation["permission"] == "deny"
    assert shells.opened == 0
    observation, ok = execute({"id": "a1"}, "shell.open", {"command": "rm -rf /"})
    assert ok is False and observation["permission"] == "deny"
    assert shells.opened == 0
    observation, ok = execute({"id": "a1"}, "shell.open", {"command": "echo hi"})
    assert ok is True and shells.opened == 1
    observation, ok = execute({"id": "a1"}, "shell.send", {
        "session_id": "sh-0123456789abcdef", "text": "rm -rf build"})
    assert ok is False and observation["permission"] == "deny"
    # String "false" for enter is not coerced to Enter; keys keep the default enter off.
    observation, ok = execute({"id": "a1"}, "shell.send", {
        "session_id": "sh-0123456789abcdef", "text": "abc", "enter": "false",
        "keys": ["right"]})
    assert ok is True and shells.sent[-1]["enter"] is None
    assert shells.sent[-1]["keys"] == ["right"]


def test_remote_tools_require_os_access(tmp_path):
    class FakeRemote:
        def list_connections(self):
            return []

    execute = tool_executor(
        tmp_path, tmp_path, _tools(), threading.Event(), os_access=False,
        remote=FakeRemote())
    observation, ok = execute({"id": "a1"}, "remote.list", {})
    assert ok is False and "OS access" in observation["error"]

    execute = tool_executor(
        tmp_path, tmp_path, _tools(), threading.Event(), os_access=True,
        remote=FakeRemote())
    observation, ok = execute({"id": "a1"}, "remote.list", {})
    assert ok is True and observation["connections"] == []


def test_custom_tools_receive_the_sandbox_policy(tmp_path):
    seen = {}

    class FakeCustomTools:
        def catalog(self):
            return []

        def execute(self, name, values, **kwargs):
            seen.update(kwargs)
            return {"ok": True}, True

    tools = _tools([{"id": "custom:echo", "type": "custom:echo", "label": "Echo",
                     "params": []}])
    sandbox = {"env_allow": ["SAFE_FLAG"], "network_allow": ["example.test"],
               "memory_mb": 256}
    execute = tool_executor(
        tmp_path, tmp_path, tools, threading.Event(), os_access=True,
        custom_tools=FakeCustomTools(), sandbox=sandbox)
    observation, ok = execute({"id": "a1"}, "custom:echo", {"text": "hi"})
    assert ok is True and seen["sandbox"] == sandbox
