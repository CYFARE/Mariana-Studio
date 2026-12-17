"""Tests for validated Studio settings, profiles and compaction controls."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import threading
from pathlib import Path

import pytest

from mariana.studio.errors import BadRequestError
from mariana.studio.settings import SettingsStore

WEB = Path(__file__).resolve().parent.parent / "mariana" / "studio" / "web"
SETTINGS_VIEW = WEB / "js" / "views" / "settings.js"


def test_defaults_include_permissions_profiles_and_compaction(tmp_path):
    store = SettingsStore(tmp_path)
    settings = store.get()
    assert settings["tool_permissions"] == {"default": "allow", "tools": {}}
    assert settings["agent_profiles"] == {}
    assert settings["compaction_percent"] == 80
    assert settings["use_global_instructions"] is True


def test_the_update_interval_is_stored_and_bounded(tmp_path):
    store = SettingsStore(tmp_path)
    assert store.get()["update_check_hours"] == 6.0
    assert store.update({"update_check_hours": 12})["update_check_hours"] == 12.0
    for bad in (0, 169, "soon"):
        with pytest.raises(BadRequestError, match="update_check_hours"):
            store.update({"update_check_hours": bad})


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
    autonomous = store.update({"agent_profiles": {
        "unattended": {"autonomous": True, "effort": "max"},
    }})
    assert autonomous["agent_profiles"]["unattended"]["autonomous"] is True
    quiet = store.update({"agent_profiles": {"quiet": {"effort": "none"}}})
    assert quiet["agent_profiles"]["quiet"]["effort"] == "none"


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


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_settings_file_is_private_on_the_first_save_and_an_overwrite(tmp_path):
    store = SettingsStore(tmp_path)
    path = tmp_path / "agent-workspace" / "settings.json"
    store.update({"team": {"turn_credential": "secret-value"}})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    store.update({"team": {"enabled": True}})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_concurrent_updates_keep_both_patches(tmp_path, monkeypatch):
    """Two simultaneous saves must both survive the read-merge-write cycle."""
    store = SettingsStore(tmp_path)
    store.get()
    real_get = store.get
    first_read = threading.Event()
    second_read = threading.Event()
    release_first = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def controlled_get():
        nonlocal calls
        value = real_get()
        with calls_lock:
            calls += 1
            order = calls
        if order == 1:
            first_read.set()
            release_first.wait(timeout=10)
        elif order == 2:
            second_read.set()
        return value

    monkeypatch.setattr(store, "get", controlled_get)
    failures = []

    def apply(patch):
        try:
            store.update(patch)
        except BaseException as error:  # pragma: no cover - reported below
            failures.append(error)

    first = threading.Thread(target=apply, args=({"idle_unload_minutes": 5},), daemon=True)
    first.start()
    assert first_read.wait(timeout=5)
    second = threading.Thread(target=apply, args=({"compaction_percent": 60},), daemon=True)
    second.start()
    # The first save pauses after reading.  Before the fix the second save also
    # reads the same snapshot immediately and both patches race; with the
    # transaction lock it cannot read until the first one commits, so this wait
    # only bounds the pause and the final state is decided by the lock.
    second_read.wait(timeout=0.2)
    release_first.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert not failures
    assert not first.is_alive() and not second.is_alive()
    settings = store.get()
    assert settings["idle_unload_minutes"] == 5
    assert settings["compaction_percent"] == 60


SETTINGS_VIEW_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

class FakeNode {
  constructor(tag, attrs) {
    this.tagName = tag;
    this.attrs = attrs || {};
    this.children = [];
    this.parent = null;
    this.listeners = {};
    this.textContent = this.attrs.text !== undefined ? String(this.attrs.text) : "";
    this.className = this.attrs["class"] || "";
    this.checked = Boolean(this.attrs.checked);
    this.disabled = Boolean(this.attrs.disabled);
    this.selected = Boolean(this.attrs.selected);
    this.dataset = {};
    this.classList = { add() {}, remove() {}, toggle() {} };
    this._value = this.attrs.value !== undefined ? String(this.attrs.value) : "";
  }
  get value() { return this._value; }
  set value(next) { this._value = next === undefined || next === null ? "" : String(next); }
  append(...items) {
    for (const item of items.flat(Infinity)) {
      if (item === undefined || item === null || item === false) continue;
      const child = typeof item === "string"
        ? { textContent: item, children: [], attrs: {} }
        : item;
      child.parent = this;
      this.children.push(child);
    }
  }
  prepend(...items) {
    const kids = items.flat(Infinity)
      .filter(item => item !== undefined && item !== null && item !== false)
      .map(item => typeof item === "string"
        ? { textContent: item, children: [], attrs: {} }
        : item);
    for (const kid of kids) kid.parent = this;
    this.children.unshift(...kids);
  }
  replaceChildren(...items) {
    this.children = [];
    this.append(...items);
  }
  addEventListener(type, handler) {
    (this.listeners[type] = this.listeners[type] || []).push(handler);
  }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter(item => item !== this);
    this.parent = null;
  }
  querySelector(selector) {
    const match = /\[data-field="([^"]+)"\]/.exec(selector || "");
    if (!match) return null;
    return search(this, node => node.attrs && node.attrs["data-field"] === match[1]);
  }
  closest() { return null; }
}

class FakeSelect extends FakeNode {
  get value() {
    const option = this.children.find(child => child.tagName === "option" && child.selected);
    return option ? String(option.value) : "";
  }
  set value(next) {
    const text = next === undefined || next === null ? "" : String(next);
    const match = this.children.find(
      child => child.tagName === "option" && String(child.value) === text);
    for (const child of this.children) {
      if (child.tagName === "option") child.selected = child === match;
    }
  }
}

function search(root, predicate) {
  if (predicate(root)) return root;
  for (const child of root.children || []) {
    if (!child.children) continue;
    const found = search(child, predicate);
    if (found) return found;
  }
  return null;
}

function h(tag, attrs, ...children) {
  const node = tag === "select" ? new FakeSelect(tag, attrs) : new FakeNode(tag, attrs);
  node.append(...children);
  return node;
}

function defaultSettings(overrides) {
  return Object.assign({
    appearance: { theme: "system", accent: "", density: "comfortable",
      font_scale: 100, reduce_motion: false },
    workbench: { terminal_shell: "", terminal_font_size: 13, browser_home: "",
      assistant_model: "", assistant_instructions: "", keep_terminals: true },
    mcp_servers: [], acp_agents: [],
    team: { enabled: false, display_name: "", stun_urls: [], turn_url: "",
      turn_username: "", default_transport: "auto", enabled_transports: [],
      max_rooms: 8, max_members: 16 },
    access_control: { enabled: false },
    model_dirs: [], discover_local: true, ollama_url: "", gguf_runtime: "auto",
    idle_unload_minutes: 10, compaction_percent: 80, check_for_updates: true,
    auto_install_dependencies: true, use_global_instructions: true, allow_os_access: false,
  }, overrides || {});
}

function boot(options) {
  const nodes = new Map();
  const select = h("select", {});
  select.append(h("option", { value: "", text: "Default chat model", selected: true }));
  nodes.set("settings-assistant-model", select);
  for (const kind of ["mcp", "acp"]) {
    nodes.set(`settings-${kind}-list`, h("div", { class: "settings-command-list" }));
  }
  const get = id => {
    if (!nodes.has(id)) nodes.set(id, h("div", { id }));
    return nodes.get(id);
  };
  const all = (selector, root) => selector === ".settings-command"
    ? (root ? root.children : []).filter(node => node.tagName
      && String(node.className).split(/\s+/).includes("settings-command"))
    : [];

  const stored = defaultSettings(options.settings);
  const calls = [];
  const tabsCallbacks = [];
  let definition = null;
  const api = (path, request) => {
    const method = (request && request.method) || "GET";
    const body = request && request.body;
    calls.push({ path, method, body });
    if (method === "PUT" && path === "/api/settings") {
      const merged = JSON.parse(JSON.stringify(stored));
      Object.assign(merged, JSON.parse(JSON.stringify(body)));
      return Promise.resolve({ settings: merged });
    }
    if (path === "/api/settings") {
      return Promise.resolve({ settings: JSON.parse(JSON.stringify(stored)) });
    }
    if (path === "/api/models") return Promise.resolve({ models: options.models || [] });
    if (path === "/api/mcp") return Promise.resolve({ servers: options.mcp || [] });
    if (path === "/api/acp") return Promise.resolve({ agents: options.acp || [] });
    if (path === "/api/auth/status") {
      return Promise.resolve({ enabled: false, can_admin: true, user: null });
    }
    if (path === "/api/auth/users") return Promise.resolve({ users: [] });
    if (path === "/api/workbench") return Promise.resolve({ workbench: {} });
    if (path === "/api/team") return Promise.resolve({});
    if (path === "/api/team/transports") return Promise.resolve({ transports: [] });
    if (path === "/api/team/remote") return Promise.resolve({});
    return Promise.resolve({});
  };
  const Studio = {
    $: get,
    $$: all,
    h,
    api,
    icon: () => h("span"),
    clear: node => node.replaceChildren(),
    store: { get: (key, fallback) => fallback },
    theme: { set() {} },
    toast() {},
    confirm: async () => true,
    prompt: async () => null,
    auth: { refresh: async () => ({ enabled: false, can_admin: true }) },
    views: {
      register(name, view) { definition = view; },
      go() {},
    },
    updates: { open() {} },
    state: {},
    append(root, items) { root.append(...items); },
    ui: {
      tabs(node, callback) { tabsCallbacks.push(callback); return { select() {} }; },
      render(root, ...children) { root.replaceChildren(...children); },
      empty() { return h("div", { class: "empty" }); },
      selectOptions(target, values, current) {
        target.replaceChildren(...(values || []).map(([value, label]) => h("option", {
          value: String(value), text: label, selected: String(value) === String(current),
        })));
        return target;
      },
    },
  };
  const sandbox = {
    window: { Studio, location: { hash: "" } },
    document: { documentElement: { dataset: {}, style: { setProperty() {} } } },
    history: { replaceState() {} },
    URLSearchParams,
    console,
  };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
  definition.init();
  definition.activate();

  async function flush() {
    for (let round = 0; round < 4; round += 1) {
      await new Promise(resolve => setImmediate(resolve));
    }
  }

  function commandRows(kind) {
    return get(`settings-${kind}-list`).children.filter(node => node.tagName
      && String(node.className).split(/\s+/).includes("settings-command"));
  }

  function fieldValue(row, name) {
    const node = row.querySelector(`[data-field="${name}"]`);
    return node ? node.value : null;
  }

  function findButton(root, text) {
    return search(root, node => node.tagName === "button" && node.textContent === text);
  }

  function click(node) {
    for (const handler of node.listeners.click || []) handler();
  }

  return { calls, get, flush, commandRows, fieldValue, findButton, click, tabs: tabsCallbacks };
}
"""


def _run_node(source: str, *paths: Path) -> dict:
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    result = subprocess.run(
        ["node", "-e", source, *map(str, paths)],
        capture_output=True, text=True, timeout=20, check=True,
    )
    return json.loads(result.stdout)


def _run_settings_view(scenario: str) -> dict:
    return _run_node(SETTINGS_VIEW_HARNESS + scenario, SETTINGS_VIEW)


def test_settings_view_saves_a_stored_model_that_is_not_in_the_catalog():
    result = _run_settings_view(r"""
(async () => {
  const app = boot({
    settings: defaultSettings({ workbench: {
      terminal_shell: "", terminal_font_size: 13, browser_home: "",
      assistant_model: "missing-model", assistant_instructions: "", keep_terminals: true,
    } }),
    models: [{ id: "other-model", name: "Other model", available: true }],
  });
  await app.flush();
  const select = app.get("settings-assistant-model");
  const selected = select.value;
  const options = select.children.map(option => option.value);
  app.click(app.get("settings-save"));
  await app.flush();
  const put = app.calls.filter(call => call.method === "PUT" && call.path === "/api/settings").pop();
  console.log(JSON.stringify({
    selected, options, saved: put.body.workbench.assistant_model,
  }));
})();
""")
    assert result["selected"] == "missing-model"
    assert "missing-model" in result["options"]
    assert result["saved"] == "missing-model"


def test_settings_view_resyncs_command_rows_from_the_saved_document():
    result = _run_settings_view(r"""
(async () => {
  const app = boot({ settings: defaultSettings({ mcp_servers: [{
    id: "docs", name: "Docs", command: "old-server", args: [], cwd: "",
    enabled: true, auto_approve: false, has_env: false,
  }] }) });
  await app.flush();
  let row = app.commandRows("mcp")[0];
  row.querySelector('[data-field="command"]').value = "new-server";
  app.click(app.get("settings-save"));
  await app.flush();
  row = app.commandRows("mcp")[0];
  console.log(JSON.stringify({
    rendered: app.fieldValue(row, "command"),
    rows: app.commandRows("mcp").length,
  }));
})();
""")
    assert result == {"rendered": "new-server", "rows": 1}


def test_settings_view_adding_a_command_keeps_unsaved_edits():
    result = _run_settings_view(r"""
(async () => {
  const app = boot({ settings: defaultSettings({ mcp_servers: [{
    id: "docs", name: "Docs", command: "old-server", args: [], cwd: "",
    enabled: true, auto_approve: false, has_env: false,
  }] }) });
  await app.flush();
  app.commandRows("mcp")[0].querySelector('[data-field="command"]').value = "edited-server";
  app.click(app.get("settings-mcp-add"));
  await app.flush();
  const rows = app.commandRows("mcp");
  console.log(JSON.stringify({
    rows: rows.length,
    first: app.fieldValue(rows[0], "command"),
    second: app.fieldValue(rows[1], "id"),
  }));
})();
""")
    assert result == {"rows": 2, "first": "edited-server", "second": ""}


def test_settings_view_removing_a_new_command_row_drops_it_from_state():
    result = _run_settings_view(r"""
(async () => {
  const app = boot({ settings: defaultSettings() });
  await app.flush();
  app.click(app.get("settings-mcp-add"));
  await app.flush();
  const rows = app.commandRows("mcp");
  app.click(app.findButton(rows[rows.length - 1], "Remove"));
  // A tab switch or runtime refresh renders the rows from state again.
  app.tabs[0]("integrations");
  await app.flush();
  console.log(JSON.stringify({
    rows: app.commandRows("mcp").length,
    ids: app.commandRows("mcp").map(row => app.fieldValue(row, "id")),
  }));
})();
""")
    assert result == {"rows": 0, "ids": []}


def test_argv_permission_rules_are_validated_and_preserved(tmp_path):
    store = SettingsStore(tmp_path)
    updated = store.update({"tool_permissions": {
        "default": "confirm",
        "tools": {"shell.exec": {
            "default": "confirm",
            "always_allow": [{"argv": ["git", "push"]}, ["npm", "test"]],
            "always_deny": [{"argv": ["rm", "-rf"], "case_sensitive": True}],
        }},
    }})
    rules = updated["tool_permissions"]["tools"]["shell.exec"]
    assert rules["always_allow"][0] == {"argv": ["git", "push"], "case_sensitive": False}
    assert rules["always_allow"][1]["argv"] == ["npm", "test"]
    assert rules["always_deny"][0]["case_sensitive"] is True
    with pytest.raises(BadRequestError, match="cannot be always allowed"):
        store.update({"tool_permissions": {"tools": {"shell.exec": {
            "always_allow": [{"argv": ["bash"]}]}}}})
    with pytest.raises(BadRequestError, match="whitespace"):
        store.update({"tool_permissions": {"tools": {"shell.exec": {
            "always_deny": [{"argv": ["git push"]}]}}}})
    with pytest.raises(BadRequestError, match="unknown keys"):
        store.update({"tool_permissions": {"tools": {"shell.exec": {
            "always_deny": [{"argv": ["git"], "extra": 1}]}}}})


def test_new_control_sections_are_validated_and_bounded(tmp_path):
    store = SettingsStore(tmp_path)
    settings = store.get()
    for key in ("tool_rag", "approvals", "model_failover", "notifications",
                "traffic", "side_questions", "lessons", "llm_telemetry",
                "sandbox", "secrets", "browser"):
        assert isinstance(settings[key], dict), key
    updated = store.update({
        "tool_rag": {"enabled": True, "top_k": 8, "min_catalog": 12},
        "approvals": {"judge_enabled": True, "judge_model": "tiny", "turbo": False,
                      "remote_expiry_seconds": 600},
        "model_failover": {"enabled": True, "models": ["a", "b"], "soft_trip": 2},
        "traffic": {"max_exchanges": 1000, "max_body_bytes": 4096},
        "side_questions": {"max_concurrent": 2, "timeout_seconds": 30},
        "lessons": {"mode": "shadow", "max_items": 50},
        "llm_telemetry": {"record_bodies": True, "retention_days": 7},
        "sandbox": {"mode": "auto", "env_allow": ["custom_key"],
                    "network_allow": ["*.example.com"], "network_deny": ["bad.test"],
                    "memory_mb": 1024},
        "browser": {"profile_scope": "workspace", "takeover_seconds": 120},
    })
    assert updated["tool_rag"]["top_k"] == 8
    assert updated["approvals"]["judge_model"] == "tiny"
    assert updated["model_failover"]["models"] == ["a", "b"]
    assert updated["traffic"]["max_exchanges"] == 1000
    assert updated["lessons"]["mode"] == "shadow"
    assert updated["sandbox"]["env_allow"] == ["CUSTOM_KEY"]
    assert updated["browser"]["profile_scope"] == "workspace"
    for bad in ({"tool_rag": {"top_k": 0}}, {"lessons": {"mode": "always"}},
                {"sandbox": {"mode": "docker"}},
                {"browser": {"profile_scope": "global"}}):
        with pytest.raises(BadRequestError):
            store.update(bad)
    with pytest.raises(BadRequestError, match="unknown keys"):
        store.update({"traffic": {"unknown": 1}})


def test_notification_secrets_are_redacted_and_kept_on_update(tmp_path):
    from mariana.studio.settings import redact

    store = SettingsStore(tmp_path)
    store.update({"notifications": {
        "enabled": True,
        "channels": [{
            "id": "ops", "name": "Ops", "kind": "slack", "enabled": True,
            "events": ["run_finished", "approval_requested"],
            "config": {"webhook_url": "https://hooks.example/secret",
                       "access_token": "access-secret",
                       "channel": "#builds"},
        }],
        "telegram_bridge": {"enabled": True, "token": "bot-token-123",
                            "allowed_chats": ["123"], "poll_seconds": 5},
    }})
    visible = redact(store.get())
    channel = visible["notifications"]["channels"][0]
    assert "webhook_url" not in channel["config"]
    assert channel["has_webhook_url"] is True
    assert channel["config"]["channel"] == "#builds"
    assert "access_token" not in channel["config"]
    assert channel["has_access_token"] is True
    assert visible["notifications"]["telegram_bridge"]["has_token"] is True
    assert "token" not in visible["notifications"]["telegram_bridge"]
    assert "bot-token-123" not in json.dumps(visible)
    assert "access-secret" not in json.dumps(visible)
    # Echoing the redacted document back keeps the stored secrets.
    echoed = visible["notifications"]
    echoed["channels"][0]["config"]["channel"] = "#renamed"
    updated = store.update({"notifications": echoed})
    assert updated["notifications"]["channels"][0]["config"]["webhook_url"] == \
        "https://hooks.example/secret"
    assert updated["notifications"]["channels"][0]["config"]["access_token"] == \
        "access-secret"
    assert updated["notifications"]["telegram_bridge"]["token"] == "bot-token-123"


def test_settings_secrets_are_encrypted_at_rest_and_decrypted_on_load(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_SECRET_KEY", raising=False)
    store = SettingsStore(tmp_path)
    store.update({"team": {"turn_credential": "turn-secret"},
                  "mcp_servers": [{"id": "docs", "command": "server",
                                    "env": {"API_TOKEN": "mcp-secret"}}]})
    raw = (tmp_path / "agent-workspace" / "settings.json").read_text(encoding="utf-8")
    assert "turn-secret" not in raw and "mcp-secret" not in raw
    assert raw.count("enc:v1:") >= 2
    loaded = SettingsStore(tmp_path)
    assert loaded.get()["team"]["turn_credential"] == "turn-secret"
    assert loaded.get()["mcp_servers"][0]["env"]["API_TOKEN"] == "mcp-secret"


def test_profiles_accept_dynamic_budget_overrides(tmp_path):
    store = SettingsStore(tmp_path)
    updated = store.update({"agent_profiles": {
        "careful": {"model": "wide-model", "max_steps": 64, "max_seconds": 1800},
    }})
    profile = updated["agent_profiles"]["careful"]
    assert profile["max_steps"] == 64 and profile["max_seconds"] == 1800
    with pytest.raises(BadRequestError, match="max_steps must be between"):
        store.update({"agent_profiles": {"careful": {"max_steps": 0}}})
    with pytest.raises(BadRequestError, match="max_seconds must be between"):
        store.update({"agent_profiles": {"careful": {"max_seconds": 5}}})
    with pytest.raises(BadRequestError, match="max_steps must be a number"):
        store.update({"agent_profiles": {"careful": {"max_steps": "many"}}})
