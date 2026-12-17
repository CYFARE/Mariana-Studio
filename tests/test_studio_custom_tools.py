"""Custom command, HTTP and script tools: CRUD, secrets, execution and policy."""

from __future__ import annotations

import json
import os
import sys

import pytest

from mariana.studio.custom_tools import CustomToolStore
from mariana.studio.errors import BadRequestError, ConflictError, NotFoundError
from mariana.studio.vault import SecretVault
from tests.helpers import mock_provider, serving


def test_crud_validation_and_redacted_views(tmp_path):
    store = CustomToolStore(tmp_path)
    created = store.create({
        "id": "echo-tool", "name": "Echo", "description": "Say a word",
        "kind": "command",
        "params": [{"key": "word", "type": "string", "required": True}],
        "config": {"command": ["printf", "{{word}}"],
                   "env": {"API_TOKEN": "secret-value"}},
    })
    assert created["id"] == "custom-echo-tool"
    assert created["has_env"] is True
    assert "secret-value" not in json.dumps(created)
    assert store.get("custom-echo-tool")["config"]["env"]["API_TOKEN"] == "secret-value"
    listed = store.list()
    assert listed["count"] == 1 and listed["tools"][0]["id"] == "custom-echo-tool"

    with pytest.raises(ConflictError, match="already exists"):
        store.create({"id": "echo-tool", "name": "Again", "kind": "command",
                      "config": {"command": ["true"]}})
    with pytest.raises(BadRequestError, match="kind"):
        store.create({"name": "Bad", "kind": "magic"})
    with pytest.raises(BadRequestError, match="command"):
        store.create({"name": "Bad", "kind": "command", "config": {}})
    with pytest.raises(NotFoundError):
        store.delete("custom-missing")

    updated = store.update("custom-echo-tool", {
        "description": "Updated", "config": {"command": ["printf", "x"]}})
    assert updated["description"] == "Updated"
    assert updated["has_env"] is True  # existing env survived a partial config update
    assert store.delete("custom-echo-tool")["deleted"] is True


def test_secrets_are_encrypted_at_rest(tmp_path):
    vault = SecretVault(tmp_path)
    store = CustomToolStore(tmp_path, vault=vault)
    store.create({
        "id": "secret-http", "name": "Secret", "kind": "http",
        "config": {"url": "https://example.test/api",
                   "headers": {"Authorization": "Bearer super-secret-token"}},
    })
    raw = (tmp_path / "agent-workspace" / "custom-tools.json").read_text(encoding="utf-8")
    assert "super-secret-token" not in raw
    assert "enc:v1:" in raw
    reopened = CustomToolStore(tmp_path, vault=SecretVault(tmp_path))
    tool = reopened.get("custom-secret-http")
    assert tool["config"]["headers"]["Authorization"] == "Bearer super-secret-token"


def test_command_execution_renders_params_and_requires_os_access(tmp_path):
    store = CustomToolStore(tmp_path)
    store.create({
        "id": "greet", "name": "Greet", "kind": "command",
        "params": [{"key": "name", "type": "string", "required": True}],
        "config": {"command": [sys.executable, "-c",
                               "import sys; print('hi', sys.argv[1])", "{{name}}"]},
    })
    blocked, ok = store.execute("custom:greet", {"name": "Ada"}, os_access=False)
    assert ok is False and "require OS access" in blocked["error"]
    missing, ok = store.execute("custom:greet", {}, os_access=True)
    assert ok is False and "required" in missing["error"]

    result, ok = store.execute("custom:greet", {"name": "Ada"}, os_access=True)
    assert ok is True and result["returncode"] == 0
    assert "hi Ada" in result["stdout"]

    denied, ok = store.execute("custom:greet", {"name": "Ada"}, os_access=True,
                               permissions={"default": "deny", "tools": {}})
    assert ok is False and denied["permission"] == "deny"

    confirmed = []
    result, ok = store.execute(
        "custom:greet", {"name": "Ada"}, os_access=True,
        permissions={"default": "confirm", "tools": {}},
        confirm=lambda tool, params, reason: confirmed.append(tool) or True)
    assert ok is True and confirmed == ["custom:greet"]


def test_http_tool_calls_mock_server_and_blocks_private_without_os(tmp_path):
    server = mock_provider({
        ("GET", "/items"): lambda handler, payload: (200, {"items": [1, 2]}),
        ("POST", "/echo"): lambda handler, payload: (200, {"seen": payload}),
    })
    store = CustomToolStore(tmp_path)
    with serving(server) as base:
        store.create({
            "id": "items", "name": "Items", "kind": "http",
            "params": [{"key": "id", "type": "string", "required": True}],
            "config": {"url": base + "/items", "method": "GET"},
        })
        store.create({
            "id": "post", "name": "Post", "kind": "http",
            "params": [{"key": "value", "type": "number"}],
            "config": {"url": base + "/echo", "method": "POST"},
        })
        blocked, ok = store.execute("custom:items", {"id": "7"}, os_access=False)
        assert ok is False and "Private addresses are blocked" in blocked["error"]
        result, ok = store.execute("custom:items", {"id": "7"}, os_access=True)
        assert ok is True and result["json"] == {"items": [1, 2]}
        assert "id=7" in result["url"]
        posted, ok = store.execute("custom:post", {"value": 3}, os_access=True)
        assert ok is True and posted["json"]["seen"] == {"value": 3}
        preview = store.preview("custom:items", {"id": "9"})
        assert preview["method"] == "GET" and base + "/items" in preview["url"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX script paths")
def test_script_tool_writes_and_executes(tmp_path):
    store = CustomToolStore(tmp_path)
    code = ("import json, os\n"
            "args = json.loads(os.environ.get('MARIANA_TOOL_ARGS', '{}'))\n"
            "print('script', args.get('value', ''))\n")
    store.create({
        "id": "script-one", "name": "Script", "kind": "script", "code": code,
        "params": [{"key": "value", "type": "string"}],
    })
    assert (tmp_path / "agent-workspace" / "custom-tools" / "scripts"
            / "custom-script-one.py").is_file()
    result, ok = store.execute("custom:script-one", {"value": "ok"}, os_access=True)
    assert ok is True and "script ok" in result["stdout"]
    preview = store.preview("custom:script-one", {"value": "x"})
    assert preview["script"] == "custom-script-one.py"


def test_catalog_and_chat_prepare_include_custom_tools(tmp_path):
    store = CustomToolStore(tmp_path)
    store.create({"id": "hello", "name": "Hello", "description": "Say hello",
                  "kind": "command", "config": {"command": ["true"]}})
    catalog = store.catalog()
    assert catalog[0]["id"] == "custom:hello" and catalog[0]["label"] == "Hello"

    from mariana.studio.chat_solo import ChatSolo
    from tests.test_studio_chat_solo import SoloGateway, chat_config

    service = ChatSolo(tmp_path, SoloGateway(), custom_tools=store)
    prepared = service.prepare(chat_config(chat_id="chat-custom1", tools={"files": True}))
    assert "custom:hello" in [tool["id"] for tool in prepared.tools]
    assert "custom:hello" in prepared.system


def test_private_host_fails_closed_when_dns_cannot_resolve(monkeypatch):
    import socket

    from mariana.studio.custom_tools import _private_host

    def fail(*args, **kwargs):
        raise socket.gaierror("no dns")

    monkeypatch.setattr("mariana.studio.custom_tools.socket.getaddrinfo", fail)
    assert _private_host("http://public.example.test/x") is True


def test_http_tool_rechecks_the_connected_peer_for_dns_rebinding(tmp_path, monkeypatch):
    server = mock_provider({
        ("GET", "/x"): lambda handler, payload: (200, {"ok": True}),
    })
    store = CustomToolStore(tmp_path)
    with serving(server) as base:
        store.create({
            "id": "rebind", "name": "Rebind", "kind": "http",
            "config": {"url": base + "/x", "method": "GET"},
        })
        # Simulate DNS answering with a public address for the pre-check and a
        # loopback address for the connection itself.
        monkeypatch.setattr("mariana.studio.custom_tools._private_host", lambda url: False)
        result, ok = store.execute("custom:rebind", {}, os_access=False)
        assert ok is False and "Private addresses are blocked" in result["error"]
        assert server.calls == []


def test_http_redirect_revalidates_target_strips_credentials_and_enforces_policy(tmp_path):
    target = mock_provider({("GET", "/final"): lambda handler, payload: (
        200, {"auth": handler.headers.get("Authorization", ""),
              "cookie": handler.headers.get("Cookie", ""),
              "test": handler.headers.get("X-Test", "")})})
    with serving(target) as target_base:
        source = mock_provider({("GET", "/start"): lambda handler, payload: (
            302, {"ok": False}, {"Location": target_base + "/final"})})
        with serving(source) as source_base:
            store = CustomToolStore(tmp_path)
            store.create({
                "id": "redir", "name": "Redirect", "kind": "http",
                "config": {"url": source_base + "/start", "headers": {
                    "Authorization": "Bearer secret", "Cookie": "sid=abc",
                    "X-Test": "one"}},
            })
            result, ok = store.execute("custom:redir", {}, os_access=True)
            assert ok is True and result["status"] == 200
            payload = result["json"]
            assert payload["auth"] == "" and payload["cookie"] == ""
            assert payload["test"] == "one"

            target_port = target_base.rsplit(":", 1)[1]
            source_port = source_base.rsplit(":", 1)[1]
            denied, ok = store.execute(
                "custom:redir", {}, os_access=True,
                sandbox={"network_deny": ["127.0.0.1:" + target_port]})
            assert ok is False and "Network policy blocks" in denied["error"]
            not_allowed, ok = store.execute(
                "custom:redir", {}, os_access=True,
                sandbox={"network_allow": ["example.com"]})
            assert ok is False and "Network policy allows only" in not_allowed["error"]
            hop_denied, ok = store.execute(
                "custom:redir", {}, os_access=True,
                sandbox={"network_allow": ["127.0.0.1:" + source_port]})
            assert ok is False and "Network policy allows only" in hop_denied["error"]


def test_command_tool_uses_sandbox_env_allow(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOWED_FLAG", "visible-value")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    store = CustomToolStore(tmp_path)
    store.create({
        "id": "env-check", "name": "Env", "kind": "command",
        "config": {"command": [
            sys.executable, "-c",
            "import os; print(os.environ.get('ALLOWED_FLAG',''), "
            "os.environ.get('OPENAI_API_KEY',''))"]},
    })
    result, ok = store.execute(
        "custom:env-check", {}, os_access=True,
        sandbox={"env_allow": ["ALLOWED_FLAG"]})
    assert ok is True
    assert "visible-value" in result["stdout"]
    assert "sk-secret-value" not in result["stdout"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX resource limits")
def test_command_tool_applies_cpu_and_memory_limits(tmp_path):
    store = CustomToolStore(tmp_path)
    store.create({
        "id": "cpu-burn", "name": "CPU", "kind": "command",
        "config": {"command": [sys.executable, "-c", "while True: pass"],
                   "timeout": 20},
    })
    result, ok = store.execute(
        "custom:cpu-burn", {}, os_access=True, sandbox={"cpu_seconds": 1})
    assert ok is False and result["returncode"] != 0

    store.create({
        "id": "mem-burn", "name": "Mem", "kind": "command",
        "config": {"command": [
            sys.executable, "-c",
            "x = bytearray(1024*1024*1024); print('allocated')"],
            "timeout": 20},
    })
    result, ok = store.execute(
        "custom:mem-burn", {}, os_access=True, sandbox={"memory_mb": 256})
    assert ok is False and "allocated" not in result.get("stdout", "")
