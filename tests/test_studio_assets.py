"""Studio's assembled frontend, safe Markdown, charts and static asset security."""

from __future__ import annotations

import atexit
import gzip
import json
import queue
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

from mariana.studio.assets import (
    CONTENT_SECURITY_POLICY, WEB, clear_asset_cache, read_asset, read_asset_entry, render_index,
)
from tests.helpers import studio


VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "param", "source", "track", "wbr",
}


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.assets = []
        self.forbidden = []
        self.stack = []
        self.stray_text = []

    def handle_starttag(self, tag, attrs):
        if tag not in VOID_TAGS:
            self.stack.append(tag)
        for key, value in attrs:
            if key == "id":
                self.ids.append(value)
            if key in {"style"} or key.startswith("on") or (tag == "script" and key is None):
                self.forbidden.append((tag, key, value))
            if key == "src" and tag == "script":
                self.assets.append(value)
            if key == "href" and tag == "link":
                self.assets.append(value)

    def handle_endtag(self, tag):
        if tag not in self.stack:
            return
        while self.stack:
            if self.stack.pop() == tag:
                break

    def handle_data(self, data):
        if data.strip() and self.stack == ["html", "body"]:
            self.stray_text.append(data.strip())


def parse_page() -> PageParser:
    parser = PageParser()
    parser.feed(render_index())
    return parser


NODE_WORKER = r'''
const vm = require("vm");
const readline = require("readline");
const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
const scriptProcess = new Proxy(process, {
  get(target, property) {
    if (property === "exit") {
      return (code) => { throw new Error(`process.exit(${code})`); };
    }
    if (property === "argv") return target.argv;
    const value = Reflect.get(target, property, target);
    return typeof value === "function" ? value.bind(target) : value;
  },
  set(target, property, value) {
    return Reflect.set(target, property, value, target);
  },
});
async function handle(line) {
  let request;
  try {
    request = JSON.parse(line);
  } catch (error) {
    process.stdout.write(JSON.stringify({ ok: false, error: String(error) }) + "\n");
    return;
  }
  const previous = process.argv;
  process.argv = ["node", ...request.paths];
  const lines = [];
  const capture = (...args) => lines.push(args.map(
    (value) => typeof value === "string" ? value : JSON.stringify(value)).join(" "));
  const sandbox = Object.create(globalThis);
  sandbox.require = require;
  sandbox.process = scriptProcess;
  sandbox.console = { log: capture, info: capture, warn: capture, error: capture, debug: capture };
  try {
    const result = vm.runInNewContext(request.source, sandbox, { filename: "harness.js" });
    if (result && typeof result.then === "function") await result;
    process.stdout.write(JSON.stringify({ ok: true, stdout: lines.join("\n") }) + "\n");
  } catch (error) {
    process.stdout.write(JSON.stringify({ ok: false, error: String((error && error.stack) || error) }) + "\n");
  } finally {
    process.argv = previous;
  }
}
let chain = Promise.resolve();
input.on("line", (line) => {
  chain = chain.then(() => handle(line));
});
'''

_node_lock = threading.Lock()
_node_worker: dict = {}


def _node_process() -> dict:
    process = _node_worker.get("process")
    if process is not None and process.poll() is None:
        return _node_worker
    process = subprocess.Popen(
        ["node", "-e", NODE_WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    replies: queue.Queue = queue.Queue()

    def read_replies() -> None:
        for line in process.stdout:
            replies.put(line)
        replies.put(None)

    threading.Thread(target=read_replies, name="node-worker-reader", daemon=True).start()
    _node_worker.clear()
    _node_worker.update({"process": process, "replies": replies})
    return _node_worker


def _stop_node_worker() -> None:
    process = _node_worker.pop("process", None)
    if process is not None and process.poll() is None:
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


atexit.register(_stop_node_worker)


def node_script(source: str, *paths: Path) -> dict:
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    request = json.dumps({"source": source, "paths": [str(path) for path in paths]}) + "\n"
    with _node_lock:
        worker = _node_process()
        try:
            worker["process"].stdin.write(request)
            worker["process"].stdin.flush()
            reply = worker["replies"].get(timeout=20)
        except (BrokenPipeError, OSError, queue.Empty):
            reply = None
        if reply is None:
            _node_worker.clear()
            raise AssertionError("Node worker stopped before answering")
        response = json.loads(reply)
        if not response.get("ok"):
            raise AssertionError(response.get("error") or "Node script failed")
        return json.loads(response["stdout"])


def test_every_view_and_asset_is_assembled_without_inline_content():
    page = render_index()
    parser = parse_page()
    assert len(parser.ids) == len(set(parser.ids)), "DOM ids must be unique"
    assert "<!-- include views/" not in page and "<!-- missing" not in page
    assert not any(tag == "script" and content.strip() for tag, content in re.findall(r"<(script)[^>]*>(.*?)</script>", page, re.S))
    assert not [item for item in parser.forbidden if item[1] is not None]
    assert not parser.stray_text, f"Visible text outside the page shell: {parser.stray_text}"
    for name in ("home", "models", "train", "finetune", "agents", "skills", "ide", "deploy"):
        assert f"{name}-view" in parser.ids
    assert "chat-view" not in parser.ids
    for asset in parser.assets:
        assert asset.startswith("/") and not asset.startswith("//")
        assert read_asset(asset) is not None, asset


def test_frontend_modules_load_in_dependency_order():
    scripts = re.findall(r'<script src="([^"]+)"', render_index())
    order = {path: index for index, path in enumerate(scripts)}
    assert "/js/core.js" not in order
    assert order["/js/dom.js"] < order["/js/feedback.js"] < order["/js/router.js"]
    assert order["/js/ui.js"] < order["/js/overlay.js"] < order["/js/components.js"]
    assert order["/js/components.js"] < order["/js/views/home.js"] < order["/js/boot.js"]
    assert order["/js/ui.js"] < order["/js/split.js"] < order["/js/views/ide.js"] < order["/js/boot.js"]
    assert order["/js/util.js"] < order["/js/agent-graph.js"] < order["/js/views/ide.js"]
    assert order["/js/util.js"] < order["/js/training-viz.js"]
    assert order["/js/highlight.js"] < order["/js/editor.js"] < order["/js/views/ide.js"] < order["/js/boot.js"]
    assert order["/js/highlight.js"] < order["/js/agent-output.js"] < order["/js/views/ide.js"]
    assert order["/js/symbols.js"] < order["/js/views/ide.js"]
    assert order["/js/tokens.js"] < order["/js/views/ide.js"]
    assert order["/js/accelerate.js"] < order["/js/training-viz.js"]
    assert order["/js/voice.js"] < order["/js/views/ide.js"]
    assert "/js/artifacts.js" not in order and "/js/views/chat.js" not in order


def test_ide_3d_agents_toggle_and_graph_panel_are_wired():
    page = render_index()
    for dom_id in ("ide-3d-toggle", "ide-3d-graph", "ide-3d-canvas", "ide-3d-inspector",
                   "ide-3d-status", "ide-3d-reset", "ide-3d-pause", "ide-3d-close",
                   "ide-3d-activity", "ide-3d-zoom-level", "ide-3d-zoom-in",
                   "ide-3d-zoom-out", "ide-3d-view", "ide-3d-orbit", "ide-3d-follow",
                   "ide-3d-search", "ide-3d-search-count", "ide-3d-filters"):
        assert f'id="{dom_id}"' in page, dom_id
    assert 'aria-label="Interactive 3D graph of the agent run"' in page
    assert "pinch to zoom" in page and "click a node or link" in page
    for group in ("run", "agent", "thought", "tool", "file", "verify", "synergy"):
        assert f'data-filter="{group}"' in page, group
    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert scripts.index("/js/agent-graph.js") < scripts.index("/js/views/ide.js")
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for token in ("function toggleGraphMode", "Studio.agentGraph.mount",
                  '"ide-3d-agents"', "graphView.push(event)", "3D Agents graph",
                  "const isCurrent = Boolean(current && current.id === project.id);",
                  "function updateGraphControls", "view.toggleFilter",
                  "view.setQuery", "view.searchNext", "orbitButton", "followButton",
                  "viewButton", "zoomInButton", "zoomOutButton"):
        assert token in source, token
    graph = (WEB / "js/agent-graph.js").read_text(encoding="utf-8")
    for token in ("function hitTestEdge", "function selectEdge", "function cycleNode",
                  "function selectActive", "function sampleAt", "function flowBudget",
                  "function advanceCamera", "function edgeReveal", "state.edgePaths",
                  "state.dust", "pointerId", "function traceShape", "function drawGlyph",
                  "function drawClusters", "function drawEdgeLabel", "function drawMinimap",
                  "function drawCompass", "function focusNode", "function setQuery",
                  "function toggleFilter", "function cycleView", "function setFollowLive"):
        assert token in graph, token
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert "@container ide-graph" in css
    assert "clip-path: inset(50%);" in css
    assert '.ide-3d-phase[data-phase="cancelled"]' in css
    for selector in (".ide-3d-stage", ".ide-3d-hud-row", ".ide-3d-search",
                     ".ide-3d-filter-count", ".ide-3d-inspector-actions",
                     ".ide-3d-link-row", ".ide-3d-status-pill.status-running"):
        assert selector in css, selector


def test_lock_screen_and_floating_panels_are_wired():
    page = render_index()
    for dom_id in ("lock-screen", "lock-form", "lock-password", "lock-submit",
                   "lock-signout", "lock-error", "lock-account", "shell-lock"):
        assert f'id="{dom_id}"' in page, dom_id
    assert '<dialog id="lock-screen" class="lock-dialog"' in page
    assert 'aria-label="Lock Studio"' in page
    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert "/js/panel.js" in scripts
    assert scripts.index("/js/panel.js") < scripts.index("/js/browser-panel.js")
    assert scripts.index("/js/panel.js") < scripts.index("/js/workbench.js")
    assert scripts.index("/js/panel.js") < scripts.index("/js/views/ide.js")

    auth = (WEB / "js/auth.js").read_text(encoding="utf-8")
    for marker in ("function guardKey", "stopImmediatePropagation",
                   'dialog.addEventListener("cancel"', "/api/auth/lock",
                   "/api/auth/unlock", "Studio.overlay.closeAll", "studio:locked",
                   "function setLocked", "body.classList.add(\"studio-locked\")"):
        assert marker in auth, marker
    panel = (WEB / "js/panel.js").read_text(encoding="utf-8")
    for marker in ("Studio.panels", "function float(", "function dock(",
                   "studio-resize-handle", "panel-collapsed", "mutation",
                   "EDGES", "toggleCollapsed", "onFloat", "onDock"):
        assert marker.lower() in panel.lower(), marker
    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "function setupPanels" in ide and "Studio.panels.attach" in ide
    workbench = (WEB / "js/workbench.js").read_text(encoding="utf-8")
    assert 'Studio.panels.attach($("studio-dock")' in workbench
    browser = (WEB / "js/browser-panel.js").read_text(encoding="utf-8")
    assert "Studio.panels.get(\"ide-browser\")" in browser
    css = (WEB / "css/workbench.css").read_text(encoding="utf-8")
    for marker in (".studio-float {", ".studio-resize-handle[data-edge=\"se\"]",
                   ".studio-float.collapsed", ".lock-dialog {",
                   ".lock-dialog::backdrop", ".ide-body.sidebar-floating"):
        assert marker in css, marker


def test_ide_browser_panel_is_wired_to_the_shared_session():
    page = render_index()
    for dom_id in ("ide-browser-toggle", "ide-browser", "ide-browser-grip",
                   "ide-browser-back", "ide-browser-forward", "ide-browser-reload",
                   "ide-browser-form", "ide-browser-url", "ide-browser-go",
                   "ide-browser-agent", "ide-browser-menu", "ide-browser-close",
                   "ide-browser-status", "ide-browser-note", "ide-browser-stage",
                   "ide-browser-viewport", "ide-browser-frame", "ide-browser-help",
                   "ide-browser-empty", "ide-browser-empty-title",
                   "ide-browser-empty-text", "ide-browser-start"):
        assert f'id="{dom_id}"' in page, dom_id
    assert 'id="ide-browser-empty" class="empty compact ide-browser-empty"' in page
    assert 'id="ide-browser" class="ide-browser hidden"' in page
    assert 'aria-controls="ide-browser"' in page
    assert page.index('id="ide-editor-host"') < page.index('id="ide-browser"')
    assert page.index('id="ide-browser"') < page.index('id="ide-terminal"')

    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert scripts.index("/js/browser-panel.js") < scripts.index("/js/views/ide.js")
    source = (WEB / "js/browser-panel.js").read_text(encoding="utf-8")
    for marker in ("Studio.browserPanel", "function paintStatus", "function frameTick",
                   "/api/ide/browser/frame", "navigator.clipboard.readText", "sendInput",
                   "ensureRunning", "ide-browser-height", "image.onerror",
                   "FRAME_VISIBLE_MS", "FRAME_IDLE_MS", "frameBoostUntil", "openTabsMenu",
                   "saveSession", "restoreSession", "clearSiteData",
                   "/api/ide/browser/context", "/api/ide/browser/session",
                   "function flushClick", "frameToken",
                   "const anchor = event.currentTarget;", "event.deltaMode",
                   "state.navigating", "function normalizeUrl", "input.focus()",
                   "state.urlDirty"):
        assert marker in source, marker
    # The overlay menu items run after the toolbar click handler returns, when
    # event.currentTarget is already null; the element itself must be captured.
    assert "openTabsMenu(event.currentTarget)" not in source
    assert "restoreSession(event.currentTarget)" not in source
    # Clicks are sent immediately; the second click of a double click carries
    # click_count 2, and hover moves must not queue behind the click path.
    assert "CLICK_DELAY_MS" not in source
    assert "setTimeout(flushClick" not in source
    assert "click_count: 2" in source
    assert "function sendMove" in source
    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "Studio.browserPanel.mount()" in ide
    assert "Studio.browserPanel.activate()" in ide
    assert "Studio.browserPanel.deactivate()" in ide
    assert 'Studio.shortcut("mod+shift+g"' in ide
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-browser {", ".ide-browser-grip", ".ide-browser-viewport",
                   ".ide-browser-empty", ".ide-browser-agent.on"):
        assert marker in css, marker
    dependencies = (WEB / "js/dependencies.js").read_text(encoding="utf-8")
    assert "runtime_missing" in dependencies
    assert "group.runtime" in dependencies


def test_ide_terminal_panel_is_collapsed_by_default_and_streams_commands():
    page = render_index()
    for dom_id in ("ide-terminal-toggle", "ide-terminal", "ide-terminal-cwd",
                   "ide-terminal-clear", "ide-terminal-close", "ide-terminal-output",
                   "ide-terminal-form", "ide-terminal-input", "ide-terminal-run",
                   "ide-terminal-stop", "ide-terminal-ai"):
        assert f'id="{dom_id}"' in page, dom_id
    assert 'id="ide-terminal" class="ide-terminal hidden"' in page
    assert 'id="ide-terminal-toggle" class="icon-button small"' in page
    assert 'aria-controls="ide-terminal"' in page
    assert page.index('id="ide-editor-host"') < page.index('id="ide-terminal"')
    assert page.index('id="ide-terminal"') < page.index('class="ide-statusbar"')
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "terminalOpen: false", "function terminalAvailable", "function renderTerminal",
        "function appendTerminal", "function toggleTerminal", "function runTerminal",
        "function stopTerminal", "function terminalEvent", "function terminalHistoryKey",
        "terminalUrl", "Studio.stream", "terminalHistory", "terminalController",
        'Studio.shortcut("mod+`"', "SHELL_DISABLED_TEXT", "suggestTerminalCommand",
        "terminal/suggest", "terminalSuggesting", "togglePaneSides", "terminal-right",
        "addAttachmentFiles", "ide-attachment file", "terminalDraft",
        "setTerminalInput", "terminalFollow", "terminalScrollTop", "paintTerminalGrip",
        "event.isComposing", "loadOverview({ restore: false })",
        "model: project.model || state.model || \"\"",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-terminal {", ".ide-terminal.hidden", ".ide-terminal-head",
                   ".ide-terminal-output", ".ide-terminal-form"):
        assert marker in css, marker


def test_ide_agent_panel_has_clean_composer_and_empty_state_affordances():
    page = render_index()
    assert 'id="ide-session-title">New conversation' in page
    assert 'id="ide-queue" class="ide-queue hidden" role="list"' in page
    assert 'id="ide-context-chips" class="ide-context-chips" role="group" aria-label="Pinned context"' in page
    assert 'id="ide-attachments" class="ide-attachments hidden" role="group" aria-label="Attached files"' in page
    assert 'id="ide-budget-open"' in page
    assert 'aria-describedby="ide-budget-text"' in page
    assert 'id="ide-budget-track" class="ide-budget-track" aria-hidden="true"' in page
    assert 'id="ide-budget-track" class="ide-budget-track" role="meter"' not in page
    assert 'id="ide-run-badge" class="badge running hidden"' in page
    assert 'class="dot" aria-hidden="true"' in page
    assert 'id="ide-send" class="button primary" type="button" disabled' in page
    assert 'placeholder="Message the agent..." disabled' in page
    assert 'class="ide-composer-box"' in page
    assert 'id="ide-agent-toggle"' in page and 'aria-controls="ide-agent"' in page
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert "@container ide-agent (max-width: 360px)" in css
    assert "#ide-run-badge .dot" in css and "@keyframes ide-run-pulse" in css
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for token in ("function updateSendButton", "function clearAgentPanel",
                  "send.disabled = !project || !project.id || sending || !draft",
                  "role: \"listitem\"", "project.sending", "updateSendButton(null);"):
        assert token in source, token


def test_ide_agent_defaults_are_auto_max_fast_and_autonomous():
    page = render_index()
    assert re.search(r'<button type="button" data-value="auto" aria-pressed="true"', page)
    assert re.search(r'<button type="button" data-value="edit" aria-pressed="false"', page)
    assert '<option value="max" selected>Max</option>' in page
    assert re.search(r'<button id="ide-fast"[^>]*aria-pressed="true"', page)
    assert re.search(r'<button id="ide-autonomous"[^>]*aria-pressed="true"', page)
    assert '<span id="ide-status-mode" class="badge running">Auto</span>' in page

    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
function fakeElement() {
  return { classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    dataset: {}, style: {}, children: [], childElementCount: 0,
    append() {}, replaceChildren() {}, prepend() {}, remove() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, hasAttribute() { return false; },
    focus() {}, blur() {}, click() {}, contains() { return false; }, closest() { return null; },
    getAttribute() { return ""; }, scrollIntoView() {}, value: "", textContent: "", title: "",
    hidden: false, disabled: false, scrollTop: 0, scrollHeight: 0, clientHeight: 0 };
}
const Studio = {
  store: { get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; }, remove(key) { delete stored[key]; }, removePrefix() {} },
  ui: { render() {}, selectOptions() {}, fillModels() {}, empty() { return fakeElement(); },
    loading() { return fakeElement(); }, button() { return fakeElement(); }, badge() { return fakeElement(); } },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return fakeElement(); }, $(id) { return fakeElement(); },
  api() { return Promise.resolve({}); }, format: {}, icon() { return fakeElement(); }, toast() {},
  confirm() { return Promise.resolve(true); }, subscribe() { return { close() {} }; },
  markdown: {}, models: { ensure() { return Promise.resolve(); } },
};
const window = { Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { fn(); return 1; } };
const document = { body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {}, hidden: true,
  contains() { return false; }, activeElement: null };
const sandbox = { window, document, console, Studio, performance: { now: () => 0 }, Map, Set, Proxy,
  Promise, setTimeout, clearTimeout, clearInterval, requestAnimationFrame: window.requestAnimationFrame,
  cancelAnimationFrame() {}, navigator: {} };
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { agentTabDefaults, modeFor };
})();`);
vm.runInContext(injected, sandbox);
const ide = window.__ide;
const base = { id: "ws", loaded: true, settings: {} };
const descriptor = { id: "ws", sessionId: "" };
const defaults = ide.agentTabDefaults(base, descriptor);
const fallback = ide.modeFor({ mode: "" });
stored["ide-mode-ws"] = "edit";
stored["ide-effort-ws"] = "";
stored["ide-fast-ws"] = false;
stored["ide-autonomous-ws"] = false;
const saved = ide.agentTabDefaults(base, descriptor);
console.log(JSON.stringify({
  defaults: { mode: ide.modeFor(defaults), effort: defaults.effort,
    fast: defaults.fast, autonomous: defaults.autonomous },
  fallback,
  saved: { mode: ide.modeFor(saved), effort: saved.effort,
    fast: saved.fast, autonomous: saved.autonomous },
}));
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "defaults": {"mode": "auto", "effort": "max", "fast": True, "autonomous": True},
        "fallback": "auto",
        "saved": {"mode": "edit", "effort": "", "fast": False, "autonomous": False},
    }


def test_ide_every_panel_has_movable_animated_layout_controls():
    page = render_index()
    for dom_id in ("ide-sidebar-layout", "ide-sidebar-hide", "ide-editor-layout",
                   "ide-editor-focus", "ide-agent-layout", "ide-browser-layout",
                   "ide-terminal-layout"):
        assert f'id="{dom_id}"' in page, dom_id
    assert 'id="ide-browser-grip" class="ide-panel-splitter ide-browser-grip"' in page
    assert 'id="ide-terminal-grip" class="ide-panel-splitter ide-terminal-grip"' in page

    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in ("function openPanelControls", "function withLayoutAnimation",
                   "document.startViewTransition", "function setPaneSides",
                   "function setLayoutMode", "function setTerminalDock",
                   "function setBrowserDock", "function resetPanelSizes",
                   "function setTerminalPanelSize", "function setBrowserPanelSize"):
        assert marker in source, marker

    browser = (WEB / "js/browser-panel.js").read_text(encoding="utf-8")
    for marker in ("function browserSide", "function applySide",
                   "--ide-right-dock-width", '"layout": "layout"',
                   "column.classList.toggle(\"browser-right\"", "SNAP_MARGIN",
                   "closeFromSplitter", "function create(prefix"):
        assert marker in browser, marker

    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-panel-tools", ".ide-sidebar-tools", ".ide-editor-head",
                   ".ide-panel-splitter", "--ide-right-dock-width",
                   "--ide-sidebar-size .26s", ".ide-editor-column.browser-right",
                   "view-transition-name: ide-editor", "prefers-reduced-motion"):
        assert marker in css, marker


def test_browser_panel_normalises_addresses_without_mangling_blank_pages():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: { $: () => null, api: async () => ({}) } }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const normalize = sandbox.window.Studio.browserPanel.normalizeUrl;
console.log(JSON.stringify({
  blank: normalize("about:blank"),
  blankSpaced: normalize("  about:blank  "),
  blankUpper: normalize("ABOUT:BLANK"),
  full: normalize("https://example.com/a"),
  host: normalize("example.com/path"),
  port: normalize("example.com:8080/x"),
  local: normalize("localhost:8765"),
  loopback: normalize("127.0.0.1:8765/x"),
  mailto: normalize("mailto:user@example.com"),
}));
"""
    result = node_script(script, WEB / "js/browser-panel.js")
    assert result == {
        "blank": "about:blank",
        "blankSpaced": "about:blank",
        "blankUpper": "about:blank",
        "full": "https://example.com/a",
        "host": "https://example.com/path",
        "port": "https://example.com:8080/x",
        "local": "http://localhost:8765",
        "loopback": "http://127.0.0.1:8765/x",
        "mailto": "mailto:user@example.com",
    }


def test_agent_graph_model_visualises_parallel_swarm_thoughts_and_synergy():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.setContext({ name: "Demo" });
model.push({ type: "run_started", model: "test-model", mode: "edit" });
model.push({ type: "user_message", message: "Add authentication" });
model.push({ type: "swarm_start", swarm: "s1", strategy: "peer_review", leader: "lead",
  agents: [{ id: "a", label: "API" }, { id: "b", label: "Tests" }] });
model.push({ type: "swarm_plan", swarm: "s1", agents: [
  { id: "a", label: "API", task: "Add routes", depends_on: [] },
  { id: "b", label: "Tests", task: "Test routes", depends_on: ["a"] },
]});
model.push({ type: "swarm_agent_delta", swarm: "s1", agent: "a", text: "I will add a router." });
model.push({ type: "swarm_agent_delta", swarm: "s1", agent: "b", text: "I will test it." });
model.push({ type: "swarm_agent_tool", swarm: "s1", agent: "a", tool: "file.edit",
  iteration: 1, input: { path: "app.py" } });
model.push({ type: "swarm_agent_tool", swarm: "s1", agent: "a", tool: "file.edit",
  iteration: 1, ok: true, output: { changed_files: ["app.py"] } });
model.push({ type: "swarm_agent_tool", swarm: "s1", agent: "b", tool: "file.edit",
  iteration: 1, input: { path: "app.py" } });
model.push({ type: "swarm_agent_tool", swarm: "s1", agent: "b", tool: "file.edit",
  iteration: 1, ok: true, output: { changed_files: ["app.py"] } });
model.push({ type: "swarm_review", swarm: "s1", reviewer: "b", target: "a", score: 4.5 });
model.push({ type: "swarm_verify", swarm: "s1", command: "pytest -q", ok: true });
model.push({ type: "swarm_agent_end", swarm: "s1", agent: "a", ok: true, status: "done" });
model.push({ type: "swarm_agent_end", swarm: "s1", agent: "b", ok: true, status: "done" });
model.push({ type: "swarm_end", swarm: "s1", ok: true, output: "Done",
  changed_files: ["app.py"] });
const snap = model.snapshot();
const byKind = kind => snap.nodes.filter(node => node.kind === kind);
const edges = new Set(snap.edges.map(edge => edge.kind));
const synergy = snap.edges.find(edge => edge.kind === "synergy");
console.log(JSON.stringify({
  kinds: [...new Set(snap.nodes.map(node => node.kind))].sort(),
  tasks: byKind("task").length,
  agents: byKind("agent").map(node => node.label).sort(),
  agentStatuses: byKind("agent").map(node => node.status).sort(),
  thoughts: byKind("thought").length,
  tools: byKind("tool").length,
  files: byKind("file").map(node => node.label).sort(),
  dependency: edges.has("depends"),
  review: edges.has("review"),
  synergy: Boolean(synergy) && synergy.source !== synergy.target,
  verify: byKind("verify").map(node => node.status),
  result: byKind("result").length,
  phase: snap.phase,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "kinds": ["agent", "file", "leader", "result", "root", "task",
                  "thought", "tool", "verify"],
        "tasks": 1,
        "agents": ["API", "Tests"],
        "agentStatuses": ["done", "done"],
        "thoughts": 2,
        "tools": 2,
        "files": ["app.py"],
        "dependency": True,
        "review": True,
        "synergy": True,
        "verify": ["done"],
        "result": 1,
        "phase": "synthesis",
    }


def test_agent_graph_keeps_work_and_review_tool_calls_separate():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Review the parser" });
model.push({ type: "swarm_start", swarm: "s", agents: [{ id: "a", label: "A" }] });
model.push({ type: "swarm_plan", swarm: "s", agents: [
  { id: "a", label: "A", task: "Inspect parser", depends_on: [] },
]});
for (const phase of ["work", "review"]) {
  model.push({ type: "swarm_agent_tool", swarm: "s", agent: "a",
    tool: "file.read", iteration: 1, round: 1, phase, input: { path: "a.py" } });
  model.push({ type: "swarm_agent_tool", swarm: "s", agent: "a",
    tool: "file.read", iteration: 1, round: 1, phase, ok: true });
}
const tools = model.snapshot().nodes.filter(node => node.kind === "tool");
console.log(JSON.stringify({
  tools: tools.length,
  distinctIds: new Set(tools.map(node => node.id)).size,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {"tools": 2, "distinctIds": 2}


def test_agent_graph_replays_a_session_and_bounds_a_long_run():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.seed({
  name: "Replay", running: false,
  plan: [{ text: "Read files", status: "done" }],
  entries: [
    { role: "user", text: "Fix the parser" },
    { role: "thinking", text: "Need to inspect parser.py" },
    { role: "tool", tool: "file.edit", input: { path: "parser.py" },
      change: { path: "parser.py" },
      swarmAgents: [{ id: "w", label: "Worker", status: "done" }],
      swarmMeta: { leader: "Lead", strategy: "map_reduce", finished: true, final: "Fixed" },
      swarmChanged: ["parser.py"] },
  ],
});
const seeded = model.snapshot();
for (let index = 0; index < 320; index += 1) {
  model.push({ type: "tool_call", call: `call-${index}`, tool: "file.read",
    input: { path: `file-${index}.py` } });
}
const bounded = model.snapshot();
console.log(JSON.stringify({
  tasks: seeded.nodes.filter(node => node.kind === "task").length,
  thoughts: seeded.nodes.filter(node => node.kind === "thought").length,
  tools: seeded.nodes.filter(node => node.kind === "tool").length,
  agents: seeded.nodes.filter(node => node.kind === "agent").map(node => node.label),
  results: seeded.nodes.filter(node => node.kind === "result").length,
  leader: seeded.nodes.find(node => node.kind === "leader").status,
  files: seeded.nodes.filter(node => node.kind === "file").map(node => node.label),
  phase: seeded.phase,
  limit: api.MAX_NODES,
  bounded: bounded.nodes.length <= api.MAX_NODES,
  retainedRoot: bounded.nodes.some(node => node.kind === "root"),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "tasks": 1,
        "thoughts": 1,
        "tools": 1,
        "agents": ["Worker"],
        "results": 1,
        "leader": "done",
        "files": ["parser.py"],
        "phase": "complete",
        "limit": 180,
        "bounded": True,
        "retainedRoot": True,
    }


def test_agent_graph_recreates_a_pruned_file_when_it_changes_again():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Touch files" });
model.push({ type: "file_changed", path: "keep.py" });
for (let index = 0; index < 220; index += 1) {
  model.push({ type: "file_changed", path: `f${index}.py` });
}
const pruned = !model.nodes.has("file:keep.py");
model.push({ type: "file_changed", path: "keep.py" });
const node = model.nodes.get("file:keep.py");
console.log(JSON.stringify({
  pruned,
  recreated: Boolean(node),
  status: node ? node.status : "",
  filesBounded: model.files.size <= model.nodes.size,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "pruned": True,
        "recreated": True,
        "status": "done",
        "filesBounded": True,
    }


def test_agent_graph_deletions_are_successful_changes():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Delete and edit" });
model.push({ type: "file_changed", path: "gone.py", deleted: true });
model.push({ type: "tool_call", call: "1", tool: "file.edit", input: { path: "edited.py" } });
model.push({ type: "tool_result", call: "1", tool: "file.edit", ok: true,
  change: { path: "edited.py", deleted: true } });
const direct = model.nodes.get("file:gone.py");
const viaTool = model.nodes.get("file:edited.py");
console.log(JSON.stringify({
  directStatus: direct ? direct.status : "missing",
  directDeleted: Boolean(direct && direct.detail.includes("deleted")),
  toolStatus: viaTool ? viaTool.status : "missing",
  toolDeleted: Boolean(viaTool && viaTool.detail.includes("deleted")),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "directStatus": "done",
        "directDeleted": True,
        "toolStatus": "done",
        "toolDeleted": True,
    }


def test_agent_graph_terminal_events_finish_running_work():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
function build() {
  const model = new api.GraphModel();
  model.push({ type: "run_started", model: "m", mode: "edit" });
  model.push({ type: "user_message", message: "Work" });
  model.push({ type: "tool_call", call: "c1", tool: "file.edit", input: { path: "a.py" } });
  model.push({ type: "permission_request", request_id: "p1", tool: "file.edit", reason: "write" });
  model.push({ type: "plan", plan: [{ text: "one", status: "active" }] });
  return model;
}
function running(model) {
  return [...model.nodes.values()].filter(node => node.status === "running").length;
}
const completed = build();
completed.push({ type: "run_completed" });
const failed = build();
failed.push({ type: "run_failed" });
const cancelled = build();
cancelled.push({ type: "run_cancelled" });
console.log(JSON.stringify({
  completedRunning: running(completed),
  completedTask: completed.nodes.get("task:1").status,
  completedGate: completed.nodes.get("gate:p1").status,
  failedRunning: running(failed),
  failedTask: failed.nodes.get("task:1").status,
  failedPhase: failed.phase,
  cancelledRunning: running(cancelled),
  cancelledPhase: cancelled.phase,
  cancelledRoot: cancelled.nodes.get("run").status,
  cancelledLabel: api.PHASES.cancelled,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "completedRunning": 0,
        "completedTask": "done",
        "completedGate": "queued",
        "failedRunning": 0,
        "failedTask": "failed",
        "failedPhase": "failed",
        "cancelledRunning": 0,
        "cancelledPhase": "cancelled",
        "cancelledRoot": "queued",
        "cancelledLabel": "Cancelled",
    }


def test_agent_graph_settles_a_permission_gate_when_the_request_resolves():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
function resolved(decision) {
  const model = new api.GraphModel();
  model.push({ type: "run_started", model: "m", mode: "edit" });
  model.push({ type: "user_message", message: "Touch a file" });
  model.push({ type: "permission_request", request_id: "p1", tool: "shell.exec",
    reason: "Run a command" });
  const waiting = model.nodes.get("gate:p1").status;
  model.push({ type: "permission_resolved", request_id: "p1", decision });
  const node = model.nodes.get("gate:p1");
  return { waiting, status: node.status, detail: node.detail };
}
console.log(JSON.stringify({
  allowed: resolved("allow"),
  threaded: resolved("allow_thread").status,
  denied: resolved("deny"),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "allowed": {"waiting": "waiting", "status": "done", "detail": "Approved once"},
        "threaded": "done",
        "denied": {"waiting": "waiting", "status": "failed", "detail": "Not approved"},
    }


def test_agent_graph_releases_completed_tools_and_relinks_a_recovered_result():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Run tools" });
model.push({ type: "tool_call", call: "live", tool: "file.read", input: { path: "a.py" } });
const pending = model.tools.size === 1;
model.push({ type: "tool_result", call: "live", tool: "file.read", ok: true,
  output: { text: "ok" } });
const released = model.tools.size === 0;
model.push({ type: "tool_call", call: "old", tool: "file.edit", input: { path: "b.py" } });
for (let index = 0; index < 220; index += 1) {
  model.push({ type: "file_changed", path: `f${index}.py` });
}
const pruned = !model.nodes.has("tool:old");
model.push({ type: "tool_result", call: "old", tool: "file.edit", ok: true,
  change: { path: "b.py" } });
const tools = [...model.nodes.values()].filter(node => node.kind === "tool"
  && node.label === "file.edit" && node.status === "done");
const recovered = tools[tools.length - 1];
const linked = Boolean(recovered) && model.snapshot().edges.some(edge =>
  edge.kind === "tool" && edge.target === recovered.id);
console.log(JSON.stringify({
  pending,
  released,
  pruned,
  recovered: Boolean(recovered),
  linked,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "pending": True,
        "released": True,
        "pruned": True,
        "recovered": True,
        "linked": True,
    }


def test_agent_graph_removes_steps_dropped_by_a_plan_revision():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Plan" });
model.push({ type: "plan", plan: [{ text: "a" }, { text: "b" }, { text: "c" }, { text: "d" }] });
model.push({ type: "plan", plan: [{ text: "a" }, { text: "b" }] });
model.push({ type: "swarm_start", swarm: "s", agents: [{ id: "a", label: "A" }] });
model.push({ type: "swarm_plan", swarm: "s", agents: [
  { id: "a", label: "A", plan: ["1", "2", "3", "4"] },
] });
model.push({ type: "swarm_agent_plan", swarm: "s", agent: "a", plan: ["1", "2"] });
const stale = ["step:2", "step:3", "step:s:agent:s:a:2", "step:s:agent:s:a:3"]
  .some(id => model.nodes.has(id));
const steps = [...model.nodes.values()].filter(node => node.kind === "step").length;
console.log(JSON.stringify({ stale, steps }));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {"stale": False, "steps": 4}


def test_agent_graph_new_turn_files_do_not_attach_to_the_previous_tool():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "First" });
model.push({ type: "tool_call", call: "c1", tool: "file.read", input: { path: "a.py" } });
model.push({ type: "tool_result", call: "c1", tool: "file.read", ok: true });
model.push({ type: "user_message", message: "Second" });
model.push({ type: "file_changed", path: "new.py" });
const edge = model.snapshot().edges.find(item =>
  item.kind === "file" && item.target === "file:new.py");
console.log(JSON.stringify({
  source: edge ? edge.source : "missing",
  newTask: Boolean(model.nodes.get("task:2")),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {"source": "task:2", "newTask": True}


def test_agent_graph_completed_seed_has_no_running_nodes():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
function payload(running) {
  return {
    name: "Replay", running,
    plan: [{ text: "one", status: "active" }],
    entries: [
      { role: "user", text: "Fix it" },
      { role: "tool", tool: "file.read", pending: true, input: { path: "a.py" } },
    ],
  };
}
function running(model) {
  return [...model.nodes.values()].filter(node => node.status === "running").length;
}
const completed = new api.GraphModel();
completed.seed(payload(false));
const live = new api.GraphModel();
live.seed(payload(true));
console.log(JSON.stringify({
  completedRunning: running(completed),
  completedRoot: completed.nodes.get("run").status,
  completedTask: completed.nodes.get("task:seed:1").status,
  completedPhase: completed.phase,
  liveRunning: running(live),
  livePhase: live.phase,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "completedRunning": 0,
        "completedRoot": "done",
        "completedTask": "done",
        "completedPhase": "complete",
        "liveRunning": 5,
        "livePhase": "live",
    }


def test_agent_graph_tool_results_without_call_ids_update_the_active_tool():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Read a file" });
model.push({ type: "tool_call", tool: "file.read", input: { path: "a.py" } });
model.push({ type: "tool_result", tool: "file.read", ok: true, output: { text: "ok" } });
const tools = [...model.nodes.values()].filter(node => node.kind === "tool");
console.log(JSON.stringify({
  tools: tools.length,
  status: tools.length ? tools[0].status : "missing",
  output: Boolean(tools.length && tools[0].detail.includes("ok")),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {"tools": 1, "status": "done", "output": True}


def test_agent_graph_bounds_completed_swarm_groups():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Run many swarms" });
for (let index = 0; index < 80; index += 1) {
  const swarm = `s${index}`;
  model.push({ type: "swarm_start", swarm, leader: "lead",
    agents: [{ id: "a", label: "A" }] });
  model.push({ type: "swarm_agent_end", swarm, agent: "a", ok: true });
  model.push({ type: "swarm_end", swarm, ok: true, output: "ok" });
}
console.log(JSON.stringify({
  nodes: model.nodes.size,
  bounded: model.nodes.size <= api.MAX_NODES,
  root: model.nodes.has("run"),
  task: model.nodes.has("task:1"),
  latest: model.nodes.has("swarm:s79"),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    nodes = result.pop("nodes")
    assert result == {
        "bounded": True,
        "root": True,
        "task": True,
        "latest": True,
    }
    assert 0 < nodes <= 180


def test_agent_graph_cancelled_member_is_not_a_failure():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.push({ type: "run_started", model: "m", mode: "edit" });
model.push({ type: "user_message", message: "Run a swarm" });
model.push({ type: "swarm_start", swarm: "s", agents: [{ id: "a", label: "A" }] });
model.push({ type: "swarm_agent_end", swarm: "s", agent: "a", status: "cancelled" });
console.log(JSON.stringify({
  status: model.nodes.get("agent:s:a").status,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {"status": "queued"}


def test_agent_graph_renderer_draws_and_handles_interaction_without_a_browser():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {},
    setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const arcs = [];
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc(x, y, radius) { arcs.push(radius); },
  save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  createRadialGradient: gradient, fillStyle: "", strokeStyle: "", lineWidth: 1,
  globalAlpha: 1, font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
const timers = [];
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 640, clientHeight: 360,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 640, height: 360, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {},
  parentElement: null,
};
let time = 0;
let frame = null;
const sandbox = {
  window: {
    Studio: {},
    devicePixelRatio: 1,
    matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {},
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  setTimeout: callback => { timers.push(callback); return timers.length; },
  clearTimeout() {},
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const inspector = element();
const view = api.mount(canvas, { inspector, count: element(), phase: element(), status: element() });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Fix it" });
view.push({ type: "tool_call", call: "1", tool: "file.read", input: { path: "a.py" } });
view.setVisible(true);
for (let index = 1; index <= 3; index += 1) { time = index * 16; const callback = frame; frame = null; callback(time); }
listeners.pointerdown({ button: 0, clientX: 120, clientY: 120, pointerId: 1 });
listeners.pointermove({ clientX: 160, clientY: 140, pointerId: 1 });
listeners.pointerup({ clientX: 160, clientY: 140, pointerId: 1 });
listeners.wheel({ deltaY: -120, preventDefault() {} });
listeners.keydown({ key: "ArrowLeft", preventDefault() {} });
view.select("run");
view.setPaused(true);
time += 32;
const callback = frame;
if (callback) callback(time);
const zoomBeforeCtrl = view.layout().zoom;
let ctrlKeyPrevented = false;
listeners.keydown({ key: "r", ctrlKey: true, preventDefault() { ctrlKeyPrevented = true; } });
let ctrlWheelPrevented = false;
listeners.wheel({ deltaY: -120, ctrlKey: true, preventDefault() { ctrlWheelPrevented = true; } });
const zoomStable = Math.abs(view.layout().zoom - zoomBeforeCtrl) < 1e-9;
const beforeBudget = view.snapshot().nodes.length;
view.push({ type: "budget", used_tokens: 99 });
const budgetIgnored = view.snapshot().nodes.length === beforeBudget;
const deltaThoughtsBefore = view.snapshot().nodes.filter(node => node.kind === "thought").length;
for (let index = 0; index < 30; index += 1) {
  view.push({ type: "reasoning_delta", text: "x" });
}
const deltaThoughtsQueued = view.snapshot().nodes.filter(node => node.kind === "thought").length;
while (timers.length) timers.shift()();
const deltaThoughtsAfter = view.snapshot().nodes.filter(node => node.kind === "thought").length;
const deltaNode = view.snapshot().nodes.find(node => node.kind === "thought");
console.log(JSON.stringify({
  nodes: view.snapshot().nodes.length - 1,
  inspectorChildren: inspector.children.length,
  drawn: canvas.width > 0 && canvas.height > 0,
  kinds: view.snapshot().nodes.filter(node => node.kind !== "thought")
    .map(node => node.kind).sort(),
  maxArc: Math.max(0, ...arcs),
  ctrlKeyPrevented,
  ctrlWheelPrevented,
  zoomStable,
  budgetIgnored,
  deltaThoughtsBefore,
  deltaThoughtsQueued,
  deltaThoughtsAfter,
  deltaChars: deltaNode ? deltaNode.detail.length : 0,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    max_arc = result.pop("maxArc")
    assert result == {
        "nodes": 3,
        "inspectorChildren": 2,
        "drawn": True,
        "kinds": ["root", "task", "tool"],
        "ctrlKeyPrevented": False,
        "ctrlWheelPrevented": False,
        "zoomStable": True,
        "budgetIgnored": True,
        "deltaThoughtsBefore": 0,
        "deltaThoughtsQueued": 0,
        "deltaThoughtsAfter": 1,
        "deltaChars": 30,
    }
    assert max_arc < 100


def test_agent_graph_keyboard_navigation_selects_and_announces_nodes():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {}, setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
  font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  shadowColor: "", shadowBlur: 0,
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
let frame = null;
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 640, clientHeight: 360,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 640, height: 360, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => 0 }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const inspector = element();
const status = element();
const view = api.mount(canvas, { inspector, count: element(), phase: element(), status });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Fix it" });
view.push({ type: "swarm_start", swarm: "s", leader: "lead", strategy: "peer_review",
  agents: [{ id: "a", label: "Worker A" }, { id: "b", label: "Worker B" }] });
view.push({ type: "swarm_agent_start", swarm: "s", agent: "a", task: "Edit the parser" });
view.setVisible(true);
function key(value) { listeners.keydown({ key: value, preventDefault() {} }); }
key("]");
const first = view.selection();
const firstInspector = inspector.children.length;
const firstAnnouncement = status.textContent;
key("a");
const active = view.selection();
const activeAnnouncement = status.textContent;
key("[");
const previous = view.selection();
key("Escape");
const cleared = view.selection();
const clearedAnnouncement = status.textContent;
console.log(JSON.stringify({
  firstType: first.type,
  firstInspector,
  firstAnnouncement: firstAnnouncement.includes("Project run"),
  activeType: active.type,
  activeIsAgent: active.id.includes("agent:"),
  activeAnnouncement: activeAnnouncement.includes("Worker A"),
  previousDiffers: previous.id !== active.id,
  clearedType: cleared.type,
  clearedAnnouncement,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "firstType": "node",
        "firstInspector": 2,
        "firstAnnouncement": True,
        "activeType": "node",
        "activeIsAgent": True,
        "activeAnnouncement": True,
        "previousDiffers": True,
        "clearedType": "",
        "clearedAnnouncement": "Selection cleared.",
    }


def test_agent_graph_selects_links_and_pinches_to_zoom():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {}, setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
  font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  shadowColor: "", shadowBlur: 0,
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
let time = 0;
let frame = null;
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 640, clientHeight: 360,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 640, height: 360, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const inspector = element();
const status = element();
const view = api.mount(canvas, { inspector, count: element(), phase: element(), status });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Fix it" });
view.push({ type: "swarm_start", swarm: "s", leader: "lead", strategy: "peer_review",
  agents: [{ id: "a", label: "Worker A" }, { id: "b", label: "Worker B" }] });
view.push({ type: "swarm_agent_start", swarm: "s", agent: "a", task: "Edit the parser" });
view.setVisible(true);
for (let index = 1; index <= 120; index += 1) {
  time = index * 16;
  const callback = frame;
  frame = null;
  callback(time);
}
const layout = view.layout();
const edge = layout.edges.find(item => item.kind === "member");
const depths = layout.edges.map(item => item.depth);
const depthSorted = depths.every((value, index) => index === 0 || depths[index - 1] >= value);
const cachedSamples = layout.edges.every(item => item.samples.length === 3
  && item.samples.every(sample => Number.isFinite(sample.x) && Number.isFinite(sample.y)));
let point = edge.samples[1];
for (const sample of edge.samples) {
  const clear = layout.nodes.every(node =>
    Math.hypot(node.x - sample.x, node.y - sample.y) > node.radius + 16);
  if (clear) { point = sample; break; }
}
listeners.pointerdown({ button: 0, clientX: point.x, clientY: point.y, pointerId: 3 });
listeners.pointerup({ clientX: point.x, clientY: point.y, pointerId: 3 });
const selected = view.selection();
const edgeInspector = inspector.children.length;
const edgeAnnouncement = status.textContent.includes("→");
const zoomBefore = view.layout().zoom;
listeners.pointerdown({ button: 0, clientX: 100, clientY: 100, pointerId: 11 });
listeners.pointerdown({ button: 0, clientX: 200, clientY: 100, pointerId: 12 });
listeners.pointermove({ clientX: 300, clientY: 100, pointerId: 12 });
const zoomAfter = view.layout().zoom;
listeners.pointerup({ clientX: 300, clientY: 100, pointerId: 12 });
listeners.pointerup({ clientX: 100, clientY: 100, pointerId: 11 });
const afterPinch = view.selection();
const nodePoint = layout.nodes[0];
listeners.pointerdown({ button: 0, clientX: nodePoint.x, clientY: nodePoint.y, pointerId: 31 });
listeners.pointercancel({ pointerId: 31 });
const afterCancel = view.selection();
function runFrames(count) {
  for (let index = 0; index < count; index += 1) {
    time += 16;
    const callback = frame;
    frame = null;
    callback(time);
  }
}
let wheelPrevented = false;
listeners.wheel({ deltaY: -240, preventDefault() { wheelPrevented = true; } });
const zoomKicked = view.layout();
runFrames(40);
const zoomEased = view.layout();
view.setPaused(true);
view.resetCamera();
runFrames(50);
const cameraReset = view.layout();
listeners.pointerdown({ button: 0, clientX: 100, clientY: 100, pointerId: 20 });
listeners.pointermove({ clientX: 180, clientY: 140, pointerId: 20 });
listeners.pointerup({ clientX: 180, clientY: 140, pointerId: 20 });
view.resetCamera();
listeners.pointerdown({ button: 0, clientX: 0, clientY: 0, pointerId: 21 });
listeners.pointerup({ clientX: 0, clientY: 0, pointerId: 21 });
runFrames(50);
const clickReset = view.layout();
view.reset();
const afterReset = view.selection();
console.log(JSON.stringify({
  edgeSelected: selected.type === "edge" && selected.id === edge.id,
  edgeInspector,
  edgeAnnouncement,
  zoomGrew: zoomAfter > zoomBefore + 0.01,
  selectionKept: afterPinch.type === "edge" && afterPinch.id === edge.id,
  cancelKeptSelection: afterCancel.type === afterPinch.type
    && afterCancel.id === afterPinch.id,
  resetCleared: afterReset.type === "",
  depthSorted,
  cachedSamples,
  wheelPrevented,
  wheelTargetRaised: zoomKicked.zoomTarget > zoomKicked.zoom + 0.01,
  wheelEased: zoomEased.zoom > zoomKicked.zoom + 0.01
    && Math.abs(zoomEased.zoom - zoomEased.zoomTarget) < 0.03,
  resetSettled: Math.abs(cameraReset.camera.yaw + 0.55) < 0.002
    && Math.abs(cameraReset.camera.pitch - 0.36) < 0.002
    && Math.abs(cameraReset.zoom - cameraReset.zoomTarget) < 0.002,
  clickResetSettled: Math.abs(clickReset.camera.yaw + 0.55) < 0.002
    && Math.abs(clickReset.camera.pitch - 0.36) < 0.002
    && Math.abs(clickReset.zoom - clickReset.zoomTarget) < 0.002,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "edgeSelected": True,
        "edgeInspector": 3,
        "edgeAnnouncement": True,
        "zoomGrew": True,
        "selectionKept": True,
        "cancelKeptSelection": True,
        "resetCleared": True,
        "depthSorted": True,
        "cachedSamples": True,
        "wheelPrevented": True,
        "wheelTargetRaised": True,
        "wheelEased": True,
        "resetSettled": True,
        "clickResetSettled": True,
    }


def test_agent_graph_reduced_motion_freezes_flow_and_skips_camera_tweens():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {}, setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
  font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  shadowColor: "", shadowBlur: 0, lineCap: "butt",
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
let time = 0;
let frame = null;
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 640, clientHeight: 360,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 640, height: 360, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: true }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const view = api.mount(canvas, { inspector: element(), count: element(), phase: element(), status: element() });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Fix it" });
view.push({ type: "tool_call", call: "1", tool: "file.edit", input: { path: "a.py" } });
view.setVisible(true);
for (let index = 1; index <= 20; index += 1) {
  time = index * 16;
  const callback = frame;
  frame = null;
  callback(time);
}
const settled = view.layout();
listeners.wheel({ deltaY: -160, preventDefault() {} });
const zoomed = view.layout();
view.resetCamera();
const reset = view.layout();
console.log(JSON.stringify({
  flows: settled.flowCount,
  zoomInstant: Math.abs(zoomed.zoom - zoomed.zoomTarget) < 1e-9,
  resetYaw: Math.abs(reset.camera.yaw + 0.55) < 1e-9,
  resetPitch: Math.abs(reset.camera.pitch - 0.36) < 1e-9,
  resetZoom: Math.abs(reset.zoom - reset.zoomTarget) < 1e-9,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "flows": 0,
        "zoomInstant": True,
        "resetYaw": True,
        "resetPitch": True,
        "resetZoom": True,
    }


def test_agent_graph_metrics_adapt_to_screen_and_node_count():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const metrics = sandbox.window.Studio.agentGraph.viewMetrics;
console.log(JSON.stringify({
  small: metrics(400, 600, 20),
  large: metrics(1600, 900, 20),
  dense: metrics(400, 600, 160),
  tiny: metrics(320, 460, 180),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    small, large = result["small"], result["large"]
    dense, tiny = result["dense"], result["tiny"]
    assert small["spacing"] < large["spacing"]
    assert small["nodeScale"] < large["nodeScale"]
    assert small["maxRadius"] < large["maxRadius"]
    assert dense["spacing"] <= small["spacing"]
    assert dense["nodeScale"] < small["nodeScale"]
    assert dense["maxNodeRadius"] < small["maxNodeRadius"]
    assert tiny["spacing"] <= small["spacing"]
    for metrics in (small, large, dense, tiny):
        assert metrics["labelSize"] >= 12
        assert metrics["bounds"]["left"] + metrics["bounds"]["right"] < metrics["width"]
        assert metrics["bounds"]["top"] + metrics["bounds"]["bottom"] < metrics["height"]


def test_agent_graph_keeps_nodes_inside_and_animates_active_pipelines():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {}, setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
  font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  shadowColor: "", shadowBlur: 0,
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 520, clientHeight: 620,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 520, height: 620, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
let time = 0;
let frame = null;
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const view = api.mount(canvas, { inspector: element(), count: element(), phase: element(), status: element() });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Read every module" });
for (let index = 0; index < 12; index += 1) {
  view.push({ type: "tool_call", call: `c${index}`, tool: "file.read",
    input: { path: `file-${index}.py` } });
}
view.setVisible(true);
for (let index = 1; index <= 180; index += 1) {
  time = index * 16;
  const callback = frame;
  frame = null;
  callback(time);
}
const layout = view.layout();
const bounds = layout.metrics.bounds;
const nodes = layout.nodes;
let inside = true;
let minGap = Infinity;
for (let left = 0; left < nodes.length; left += 1) {
  const a = nodes[left];
  if (a.x - a.radius < bounds.left - 2) inside = false;
  if (a.x + a.radius > layout.width - bounds.right + 2) inside = false;
  if (a.y - a.radius < bounds.top - 2) inside = false;
  if (a.y + a.radius > layout.height - bounds.bottom + 2) inside = false;
  for (let right = left + 1; right < nodes.length; right += 1) {
    const b = nodes[right];
    minGap = Math.min(minGap, Math.hypot(a.x - b.x, a.y - b.y) - a.radius - b.radius);
  }
}
console.log(JSON.stringify({
  count: nodes.length,
  inside,
  minGap: Math.round(minGap * 10) / 10,
  settled: layout.settled,
  flowCount: layout.flowCount,
  width: layout.width,
  height: layout.height,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result["count"] == 14
    assert result["inside"] is True
    assert result["minGap"] > -3
    assert result["settled"] is True
    budget = max(6, min(28, (result["width"] * result["height"]) // 26000))
    assert 0 < result["flowCount"] <= budget
    assert result["width"] == 520 and result["height"] == 620


def test_agent_graph_dense_run_draws_cached_arcs_within_flow_budget():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {}, setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
  font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  shadowColor: "", shadowBlur: 0, lineCap: "butt",
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
let time = 0;
let frame = null;
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 520, clientHeight: 620,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 520, height: 620, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const view = api.mount(canvas, { inspector: element(), count: element(), phase: element(), status: element() });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Edit every module" });
for (let index = 0; index < 160; index += 1) {
  view.push({ type: "tool_call", call: `c${index}`, tool: "file.edit",
    input: { path: `file-${index}.py` } });
  view.push({ type: "tool_result", call: `c${index}`, tool: "file.edit", ok: true,
    change: { path: `file-${index}.py` },
    output: { changed_files: [`file-${index}.py`] } });
}
view.setVisible(true);
for (let index = 1; index <= 40; index += 1) {
  time = index * 16;
  const callback = frame;
  frame = null;
  callback(time);
}
const snapshot = view.snapshot();
const layout = view.layout();
const depths = layout.edges.map(edge => edge.depth);
const depthSorted = depths.every((value, index) => index === 0 || depths[index - 1] >= value);
const budget = Math.max(6, Math.min(28,
  Math.floor(canvas.clientWidth * canvas.clientHeight / 26000)));
console.log(JSON.stringify({
  nodes: snapshot.nodes.length,
  edges: snapshot.edges.length,
  bounded: snapshot.nodes.length <= api.MAX_NODES && snapshot.edges.length <= 520,
  drawn: canvas.width > 0 && canvas.height > 0,
  depthSorted,
  flowWithinBudget: layout.flowCount > 0 && layout.flowCount <= budget,
  pathSamples: layout.edges.every(edge => edge.samples.every(
    sample => Number.isFinite(sample.x) && Number.isFinite(sample.y))),
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    edges = result.pop("edges")
    assert result == {
        "nodes": 180,
        "bounded": True,
        "drawn": True,
        "depthSorted": True,
        "flowWithinBudget": True,
        "pathSamples": True,
    }
    assert edges > 100


def test_agent_graph_hud_filters_search_focus_views_and_dragging():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    attrs: {}, listeners: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener(type, handler) { this.listeners[type] = handler; },
    setAttribute(name, value) { this.attrs[name] = String(value); },
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1, font: "",
  textAlign: "", textBaseline: "", lineDashOffset: 0, lineCap: "butt",
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
let time = 0;
let frame = null;
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 640, clientHeight: 360,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 640, height: 360, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const inspector = element();
const status = element();
const count = element();
const phase = element();
const activity = element();
const zoomLevel = element();
const searchCount = element();
const searchInput = element();
const orbitButton = element();
const followButton = element();
const viewButton = element();
const zoomInButton = element();
const zoomOutButton = element();
const statsEvents = [];
const view = api.mount(canvas, { inspector, status, count, phase, activity, zoomLevel,
  searchCount, searchInput, orbitButton, followButton, viewButton, zoomInButton, zoomOutButton,
  onStats: stats => statsEvents.push(stats) });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Fix the parser" });
view.push({ type: "tool_call", call: "c1", tool: "file.read", input: { path: "a.py" } });
view.push({ type: "swarm_start", swarm: "s", leader: "lead", strategy: "peer_review",
  agents: [{ id: "a", label: "Worker A" }, { id: "b", label: "Worker B" }] });
view.push({ type: "swarm_agent_start", swarm: "s", agent: "a", task: "Edit parser" });
view.setVisible(true);
function runFrames(total) {
  for (let index = 0; index < total; index += 1) {
    time += 16;
    const callback = frame;
    frame = null;
    if (callback) callback(time);
  }
}
runFrames(120);
const initial = view.stats();
const statsCached = view.stats() === initial;
const statsSeen = statsEvents.length > 0
  && statsEvents[statsEvents.length - 1].nodes === initial.nodes;
const minimap = view.layout().minimap;
const toolHidden = view.toggleFilter("tool");
const afterHide = view.stats();
const filterInvalidated = afterHide !== initial && view.stats() === afterHide;
view.toggleFilter("tool");
const afterShow = view.stats();
const restoreInvalidated = afterShow !== afterHide && view.stats() === afterShow;
const matches = view.setQuery("worker");
const searchStart = searchCount.textContent;
view.searchNext(1);
const firstMatch = view.selection();
const firstCount = searchCount.textContent;
view.searchNext(1);
const secondMatch = view.selection();
view.setQuery("");
view.setPaused(true);
orbitButton.listeners.click();
const orbitPressed = orbitButton.attrs["aria-pressed"];
const orbitYaw = view.layout().camera.yaw;
runFrames(20);
const orbitStable = Math.abs(view.layout().camera.yaw - orbitYaw) < 1e-6;
viewButton.listeners.click();
runFrames(50);
const topCamera = view.layout().camera;
const viewTitle = viewButton.title;
const zoomBefore = view.layout().zoom;
zoomInButton.listeners.click();
runFrames(45);
const zoomGrew = view.layout().zoom > zoomBefore + 0.05;
view.resetCamera();
runFrames(50);
view.select("run");
view.setFollowLive(true);
const followPressed = followButton.attrs["aria-pressed"];
view.push({ type: "swarm_agent_status", swarm: "s", agent: "b", status: "running" });
runFrames(12);
const followSelection = view.selection();
view.setFollowLive(false);
view.resetCamera();
runFrames(50);
view.select("agent:s:a");
const beforeFocus = view.layout().camera;
view.focusSelected();
runFrames(40);
const focusedLayout = view.layout();
const focusedPoint = focusedLayout.nodes.find(node => node.id === "agent:s:a");
const focusedCenter = Boolean(focusedPoint)
  && Math.abs(focusedPoint.x - 320) < 18 && Math.abs(focusedPoint.y - 174) < 18;
const focusedPan = Math.abs(focusedLayout.camera.panX - beforeFocus.panX)
  + Math.abs(focusedLayout.camera.panY - beforeFocus.panY) > 2;
view.resetCamera();
runFrames(50);
const resetCam = view.layout().camera;
const resetPan = Math.abs(resetCam.panX) < 0.01 && Math.abs(resetCam.panY) < 0.01;
const dragLayout = view.layout();
const dragNode = dragLayout.nodes.find(node => node.id === "agent:s:a");
const dragX = dragNode.x > 320 ? -42 : 42;
const dragY = dragNode.y > 180 ? -20 : 20;
listeners.pointerdown({ button: 0, clientX: dragNode.x, clientY: dragNode.y, pointerId: 71 });
listeners.pointermove({ clientX: dragNode.x + dragX, clientY: dragNode.y + dragY, pointerId: 71 });
listeners.pointerup({ clientX: dragNode.x + dragX, clientY: dragNode.y + dragY, pointerId: 71 });
runFrames(12);
const draggedLayout = view.layout();
const dragged = draggedLayout.nodes.find(node => node.id === "agent:s:a");
const pinned = draggedLayout.pinned.includes("agent:s:a");
const moved = Math.hypot(dragged.x - dragNode.x, dragged.y - dragNode.y) > 12;
view.select("agent:s:a");
const nodeInspector = inspector.children.length;
const nodeBody = inspector.children[1];
const edge = draggedLayout.edges[0];
view.selectEdge(edge.id);
const edgeInspector = inspector.children.length;
view.resetCamera();
const pinsCleared = view.layout().pinned.length === 0;
const beforeEvent = view.stats();
view.push({ type: "user_message", message: "Another turn" });
const afterEvent = view.stats();
const eventInvalidated = afterEvent !== beforeEvent;
console.log(JSON.stringify({
  nodes: initial.nodes,
  statsCached,
  statsSeen,
  filterInvalidated,
  restoreInvalidated,
  eventInvalidated,
  minimapVisible: minimap.visible,
  toolHidden,
  toolFilterOff: afterHide.filters.tool === false,
  fewerVisible: afterHide.visible === initial.visible - 1,
  restored: afterShow.filters.tool === true && afterShow.visible === initial.visible,
  matches,
  searchStart,
  searchFirst: firstCount,
  firstAgent: firstMatch.id.includes("agent:"),
  secondDiffers: secondMatch.id !== firstMatch.id,
  orbitPressed,
  orbitStable,
  topPitch: Math.round(topCamera.pitch * 100) / 100,
  viewTitle,
  zoomGrew,
  followPressed,
  followAgentB: followSelection.id.includes("agent:s:b"),
  focusedCenter,
  focusedPan,
  resetPan,
  pinned,
  moved,
  nodeInspector,
  nodeBodyRich: nodeBody && nodeBody.children.length >= 2,
  edgeInspector,
  pinsCleared,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "nodes": 6,
        "statsCached": True,
        "statsSeen": True,
        "filterInvalidated": True,
        "restoreInvalidated": True,
        "eventInvalidated": True,
        "minimapVisible": True,
        "toolHidden": False,
        "toolFilterOff": True,
        "fewerVisible": True,
        "restored": True,
        "matches": 2,
        "searchStart": "0/2",
        "searchFirst": "1/2",
        "firstAgent": True,
        "secondDiffers": True,
        "orbitPressed": "false",
        "orbitStable": True,
        "topPitch": 1.16,
        "viewTitle": "Camera view: Top (V cycles)",
        "zoomGrew": True,
        "followPressed": "true",
        "followAgentB": True,
        "focusedCenter": True,
        "focusedPan": True,
        "resetPan": True,
        "pinned": True,
        "moved": True,
        "nodeInspector": 2,
        "nodeBodyRich": True,
        "edgeInspector": 3,
        "pinsCleared": True,
    }


def test_theme_defaults_to_the_system_and_restores_a_stored_choice():
    script = r"""
const fs = require("fs"), vm = require("vm");
function themeFor(dark, stored) {
  const sandbox = {
    window: {
      matchMedia: () => ({ matches: dark }),
      localStorage: { getItem: () => stored },
    },
    document: { documentElement: { dataset: {} } },
  };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
  const data = sandbox.document.documentElement.dataset;
  return [data.theme, data.themeMode];
}
console.log(JSON.stringify({
  systemDark: themeFor(true, null),
  systemLight: themeFor(false, null),
  systemStored: themeFor(true, JSON.stringify("system")),
  storedLight: themeFor(true, JSON.stringify("light")),
  storedDark: themeFor(false, JSON.stringify("dark")),
  legacyDark: themeFor(false, "dark"),
}));
"""
    result = node_script(script, WEB / "js/theme.js")
    assert result == {
        "systemDark": ["dark", "system"], "systemLight": ["light", "system"],
        "systemStored": ["dark", "system"],
        "storedLight": ["light", "light"], "storedDark": ["dark", "dark"],
        "legacyDark": ["dark", "dark"],
    }
    boot = (WEB / "js/boot.js").read_text(encoding="utf-8")
    for marker in ("System", "Light", "Dark", "Paper", "Midnight", "Forest", "Rose",
                   '"monitor"', '"moon"', '"book"', "themeMode"):
        assert marker in boot, marker


def test_home_leads_with_one_primary_action_and_recent_work():
    source = (WEB / "js/views/home.js").read_text(encoding="utf-8")
    for marker in ("home-welcome", "home-stats", "home-actions", "home-grid",
                   "Open IDE", "Recent jobs",
                   "No chat-ready model yet", "gpu_available", "gpu_reason"):
        assert marker in source, marker
    assert "/api/chats" not in source and "#/chat" not in source
    assert "hero(" not in source and "actionCard(" not in source
    css = (WEB / "css/views.css").read_text(encoding="utf-8")
    for marker in (".home-welcome", ".home-stat", ".home-action", ".home-grid"):
        assert marker in css, marker


def test_studio_kiss_layout_uses_compact_surfaces_and_icon_controls():
    tokens = (WEB / "css/tokens.css").read_text(encoding="utf-8")
    for marker in ("--radius-sm: 4px;", "--radius: 6px;", "--topbar-height: 52px;"):
        assert marker in tokens, marker
    components = (WEB / "css/components.css").read_text(encoding="utf-8")
    for selector in (".card", ".result-card"):
        match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", components, re.S)
        assert match, selector
        assert "box-shadow" not in match.group(1), selector
    assert ".skills-grid > .empty { grid-column: 1 / -1; }" in (WEB / "css/views.css").read_text(encoding="utf-8")
    page = render_index()
    controls = {
        "models-refresh": "Refresh models", "settings-refresh": "Refresh settings",
        "skills-refresh": "Refresh skills", "deploy-refresh": "Refresh exported artifacts",
    }
    for dom_id, label in controls.items():
        match = re.search(rf'<button id="{dom_id}"[^>]*>', page)
        assert match, dom_id
        tag = match.group(0)
        assert f'aria-label="{label}"' in tag, dom_id
        assert f'title="{label}' in tag, dom_id
    skills = (WEB / "views/skills.html").read_text(encoding="utf-8")
    for dom_id in ("skills-browser", "skills-download-page", "skills-from-browser", "skills-refresh"):
        assert f'<button id="{dom_id}" class="icon-button"' in skills, dom_id


def test_mobile_navigation_is_a_disclosure_with_escape_and_focus_return():
    page = render_index()
    assert 'id="shell-menu"' in page
    assert 'aria-expanded="false"' in page and 'aria-controls="sidebar"' in page
    boot = (WEB / "js/boot.js").read_text(encoding="utf-8")
    for marker in ("setMenu", 'aria-expanded', '"Escape"',
                   "Open navigation", "Close navigation"):
        assert marker in boot, marker



def test_workspace_tabs_remember_the_last_section():
    models = (WEB / "js/views/models.js").read_text(encoding="utf-8")
    assert 'let lastTab = "library"' in models
    assert "parameters.tab || lastTab" in models
    assert "Clear filters" in models
    finetune = (WEB / "js/views/finetune.js").read_text(encoding="utf-8")
    assert "state.lastTab = name" in finetune
    assert "state.lastTab || \"setup\"" in finetune


def test_training_actions_stay_reachable_while_scrolling():
    for name in ("train", "finetune"):
        page = (WEB / "views" / f"{name}.html").read_text(encoding="utf-8")
        assert "sticky-actions" in page, name
    css = (WEB / "css/views.css").read_text(encoding="utf-8")
    assert ".sticky-actions" in css and "position: sticky" in css


def test_every_model_picker_uses_the_shared_provider_flow():
    for name in ("agents", "ide", "models"):
        source = (WEB / "js" / "views" / f"{name}.js").read_text(encoding="utf-8")
        assert "Studio.providers" in source, name
    providers = (WEB / "js" / "providers.js").read_text(encoding="utf-8")
    assert "addEndpointDialog" in providers and "Studio.providers =" in providers


def test_endpoint_dialog_exposes_model_settings_and_capabilities():
    source = (WEB / "js/providers.js").read_text(encoding="utf-8")
    for field in ("max_tokens", "max_output_tokens", "max_completion_tokens",
                  "reasoning_effort", "parallel_tool_calls", "prompt_cache_key",
                  "chat_completions", "interleaved_reasoning",
                  "max_tokens_parameter", "transcription", "audio_input",
                  "applyModelProfile"):
        assert field in source, field
    assert '"ultra"' in source  # matches REASONING_EFFORTS in endpoints.py
    assert "fillFromModel({ overwrite: true })" in source


def test_provider_login_opens_the_verification_url_for_device_sign_ins():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: { api: async () => ({}) } }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const loginUrl = sandbox.window.Studio.providers.loginUrl;
console.log(JSON.stringify({
  device: loginUrl({ flow: "device_code", auth_url: "",
    verification_url: "https://example.com/device?code=ABCD-1234" }),
  code: loginUrl({ flow: "oauth_code", auth_url: "https://example.com/authorize?state=1",
    verification_url: "" }),
  empty: loginUrl({ flow: "device_code", auth_url: "", verification_url: "" }),
  missing: loginUrl(null),
}));
"""
    result = node_script(script, WEB / "js/providers.js")
    assert result == {
        "device": "https://example.com/device?code=ABCD-1234",
        "code": "https://example.com/authorize?state=1",
        "empty": "",
        "missing": "",
    }
    source = (WEB / "js/providers.js").read_text(encoding="utf-8")
    assert "href: authUrl" in source and "Studio.copy(authUrl" in source


def test_ide_modules_register_with_the_shared_studio_namespace():
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    script = r"""
const fs = require("fs"), vm = require("vm");
const Studio = {
  store: { get(key, fallback) { return fallback; }, set() {} },
  debounce: task => task,
  views: { register(name, definition) { this.name = name; this.definition = definition; } },
};
const sandbox = { window: { Studio }, console, setTimeout, clearTimeout };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
console.log(JSON.stringify({
  view: Studio.views.name,
  title: Studio.views.definition && Studio.views.definition.title,
  editor: typeof Studio.editor.create,
}));
"""
    result = subprocess.run(
        ["node", "-e", script, str(WEB / "js/editor.js"), str(WEB / "js/views/ide.js")],
        capture_output=True, text=True, timeout=20, check=True,
    )
    assert json.loads(result.stdout) == {"view": "ide", "title": "IDE", "editor": "function"}


def test_view_registry_validates_names_duplicates_sections_and_navigation():
    script = r'''
const fs = require("fs"), vm = require("vm");
const links = [{ dataset: { view: "home" } }];
const Studio = {
  $: () => null,
  $$: selector => selector === ".nav-item[data-view]" ? links : [],
  query: () => "",
  toast: () => {},
  emit: () => {},
};
const sandbox = {
  window: { Studio },
  document: { getElementById: id => (id === "home-view" ? {} : null) },
  console,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const views = Studio.views;
views.register("home", { title: "Home" });
const errors = {};
for (const [key, fn] of Object.entries({
  duplicate: () => views.register("home", { title: "Again" }),
  name: () => views.register("Bad Name", { title: "Bad" }),
  title: () => views.register("other", {}),
})) {
  try { fn(); } catch (error) { errors[key] = String(error.message); }
}
const valid = views.validate();
links.push({ dataset: { view: "missing" } });
const unknownLink = views.validate();
links.length = 0;
sandbox.document.getElementById = () => null;
const missingSection = views.validate();
console.log(JSON.stringify({ valid, unknownLink, missingSection, errors,
  count: views.registry.size }));
'''
    result = node_script(script, WEB / "js/router.js")
    assert result["valid"] == []
    assert result["unknownLink"] == ['Navigation points to unregistered view "missing"']
    assert result["missingSection"] == ['View "home" has no #home-view section']
    assert "more than once" in result["errors"]["duplicate"]
    assert "kebab-case" in result["errors"]["name"]
    assert "needs a definition with a title" in result["errors"]["title"]
    assert result["count"] == 1


def test_ide_layout_dividers_are_keyboard_accessible():
    page = render_index()
    assert 'id="ide-agent"' in page and 'id="ide-editor-column"' in page
    for splitter, controls in (
        ("ide-split-sidebar", "ide-sidebar ide-editor-column"),
        ("ide-split-agent", "ide-agent ide-editor-column"),
    ):
        match = re.search(rf'<div id="{splitter}"[^>]*>', page)
        assert match, splitter
        tag = match.group(0)
        assert 'role="separator"' in tag
        assert 'tabindex="0"' in tag
        assert 'aria-orientation="vertical"' in tag
        assert f'aria-controls="{controls}"' in tag


def test_agent_layout_dividers_are_keyboard_accessible():
    page = render_index()
    assert 'id="agents-designer"' in page
    for splitter, orientation, controls in (
        ("agents-split-palette", "vertical", "agents-palette agents-canvas-column"),
        ("agents-split-inspector", "vertical", "agents-inspector agents-canvas-column"),
        ("agents-split-dock", "horizontal", "agents-bottom"),
    ):
        match = re.search(rf'<div id="{splitter}"[^>]*>', page)
        assert match, splitter
        tag = match.group(0)
        assert 'role="separator"' in tag
        assert 'tabindex="0"' in tag
        assert f'aria-orientation="{orientation}"' in tag
        assert f'aria-controls="{controls}"' in tag


def test_split_supports_custom_labels_variables_and_a_stacked_details_pane():
    script = r"""
const fs = require("fs"), vm = require("vm");
class ClassList {
  constructor() { this.values = new Set(); }
  toggle(name, force) {
    const on = force === undefined ? !this.values.has(name) : Boolean(force);
    if (on) this.values.add(name); else this.values.delete(name);
    return on;
  }
  add(...names) { for (const name of names) this.values.add(name); }
  remove(...names) { for (const name of names) this.values.delete(name); }
  contains(name) { return this.values.has(name); }
}
class Element {
  constructor() {
    this.classList = new ClassList();
    this.attrs = {};
    this.listeners = {};
    this.style = { values: {}, setProperty(name, value) { this.values[name] = value; } };
    this.title = "";
    this.tabIndex = 0;
  }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  removeEventListener(type, handler) { this.listeners[type] = (this.listeners[type] || []).filter(item => item !== handler); }
}
const document = { body: new Element(), addEventListener() {}, removeEventListener() {} };
const window = {
  Studio: { store: { values: {}, get(key, fallback) { return key in this.values ? this.values[key] : fallback; }, set(key, value) { this.values[key] = value; } } },
  ResizeObserver: class { observe() {} disconnect() {} },
};
const sandbox = { window, document, console, requestAnimationFrame: task => { task(); return 1; },
  cancelAnimationFrame() {} };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const root = new Element();
root.clientWidth = 900; root.clientHeight = 700;
const splitter = new Element();
const layout = sandbox.window.Studio.split.create({
  root, key: "details-test", storage: sandbox.window.Studio.store, mode: "stacked", gap: 6,
  centerMinHeight: 220, sidebar: { enabled: false },
  agent: { splitter, minHeight: 120, maxHeight: 560, defaultHeight: 240,
    label: "Details panel", heightVariable: "--details-height" },
});
const view = layout.read();
layout.reset();
const reset = layout.read();
console.log(JSON.stringify({
  stacked: view.stacked, sidebar: view.sidebar.visible, size: view.agent.size,
  height: root.style.values["--details-height"],
  orientation: splitter.getAttribute("aria-orientation"),
  text: splitter.getAttribute("aria-valuetext"), title: splitter.title,
  noSidebar: root.classList.contains("no-sidebar"),
  reset: { stacked: reset.stacked, size: reset.agent.size,
    orientation: splitter.getAttribute("aria-orientation") },
}));
"""
    result = node_script(script, WEB / "js/split.js")
    assert result["stacked"] is True
    assert result["sidebar"] is False
    assert result["size"] == 240
    assert result["height"] == "240px"
    assert result["orientation"] == "horizontal"
    assert result["text"] == "Details panel 240 pixels"
    assert "Details panel" in result["title"]
    assert result["noSidebar"] is True
    assert result["reset"] == {"stacked": True, "size": 240, "orientation": "horizontal"}


def test_split_fit_shrinks_then_folds_panes():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const fit = sandbox.window.Studio.split.fit;
const pane = (size, min, max) => ({ size, min, max, collapsed: false });
const shape = result => [result.first.size, result.second.size, result.first.visible, result.second.visible];
console.log(JSON.stringify({
  wide: shape(fit(1600, 6, pane(252, 190, 420), pane(380, 300, 680), 320)),
  tight: shape(fit(900, 6, pane(420, 190, 420), pane(680, 300, 680), 320)),
  tiny: shape(fit(600, 6, pane(420, 190, 420), pane(680, 300, 680), 320)),
  folded: shape(fit(900, 6, { size: 252, min: 190, max: 420, collapsed: true },
    pane(380, 300, 680), 320)),
}));
"""
    result = node_script(script, WEB / "js/split.js")
    assert result == {
        "wide": [252, 380, True, True],
        "tight": [268, 300, True, True],
        "tiny": [190, 0, True, False],
        "folded": [0, 380, False, True],
    }


def test_split_panes_drag_snap_expand_and_stack():
    script = r"""
const fs = require("fs"), vm = require("vm");
class ClassList {
  constructor() { this.values = new Set(); }
  toggle(name, force) {
    const on = force === undefined ? !this.values.has(name) : Boolean(force);
    if (on) this.values.add(name); else this.values.delete(name);
    return on;
  }
  add(...names) { for (const name of names) this.values.add(name); }
  remove(...names) { for (const name of names) this.values.delete(name); }
  contains(name) { return this.values.has(name); }
}
class Element {
  constructor() {
    this.classList = new ClassList();
    this.attrs = {};
    this.listeners = {};
    this.style = { values: {}, setProperty(name, value) { this.values[name] = value; } };
    this.title = "";
    this.tabIndex = 0;
  }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  removeEventListener(type, handler) { this.listeners[type] = (this.listeners[type] || []).filter(item => item !== handler); }
  dispatch(type, event) {
    for (const handler of this.listeners[type] || []) {
      handler({ ...event, currentTarget: this, target: this, preventDefault() {}, stopPropagation() {} });
    }
  }
}
const documentElement = new Element();
const document = {
  body: new Element(),
  addEventListener: (type, handler) => documentElement.addEventListener(type, handler),
  removeEventListener: (type, handler) => documentElement.removeEventListener(type, handler),
};
const window = {
  Studio: { store: { values: {}, get(key, fallback) { return key in this.values ? this.values[key] : fallback; }, set(key, value) { this.values[key] = value; } } },
  ResizeObserver: class { observe() {} disconnect() {} },
  addEventListener() {},
  removeEventListener() {},
};
const sandbox = { window, document, console, requestAnimationFrame: task => { task(); return 1; },
  cancelAnimationFrame() {} };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const Studio = window.Studio;
const root = new Element();
root.clientWidth = 1200; root.clientHeight = 700;
const sidebarSplitter = new Element();
const agentSplitter = new Element();
const layout = Studio.split.create({
  root, key: "test-layout", storage: Studio.store, gap: 6,
  centerMin: 320, centerMinHeight: 240, stackAt: 900,
  sidebar: { splitter: sidebarSplitter, min: 190, max: 420, defaultSize: 252 },
  agent: { splitter: agentSplitter, min: 300, max: 680, defaultSize: 380,
    minHeight: 220, maxHeight: 720, defaultHeight: 340 },
});
const pointer = (x, y) => ({ button: 0, clientX: x, clientY: y, preventDefault() {} });
const view = () => {
  const item = layout.read();
  return { stacked: item.stacked, sidebar: item.sidebar.visible, agent: item.agent.visible,
    sidebarSize: item.sidebar.size, agentSize: item.agent.size,
    sidebarCss: root.style.values["--ide-sidebar-size"], agentCss: root.style.values["--ide-agent-size"],
    agentHeight: root.style.values["--ide-agent-height"],
    collapsedClass: root.classList.contains("no-sidebar"),
    orientation: agentSplitter.getAttribute("aria-orientation") };
};
const initial = view();
sidebarSplitter.dispatch("pointerdown", pointer(100, 100));
documentElement.dispatch("pointermove", pointer(180, 100));
documentElement.dispatch("pointerup", pointer(180, 100));
const dragged = view();
sidebarSplitter.dispatch("pointerdown", pointer(100, 100));
documentElement.dispatch("pointermove", pointer(-200, 100));
documentElement.dispatch("pointerup", pointer(-200, 100));
const snapped = view();
sidebarSplitter.dispatch("pointerdown", pointer(100, 100));
documentElement.dispatch("pointermove", pointer(90, 100));
documentElement.dispatch("pointerup", pointer(90, 100));
const wrongWay = view();
sidebarSplitter.dispatch("keydown", { key: "Enter", shiftKey: false, preventDefault() {} });
const restored = view();
layout.setMode("stacked");
const stacked = view();
root.clientHeight = 400;
layout.apply();
const short = view();
console.log(JSON.stringify({ initial, dragged, snapped, wrongWay, restored, stacked, short,
  stored: Studio.store.values["test-layout"] }));
"""
    result = node_script(script, WEB / "js/split.js")
    assert result["initial"] == {
        "stacked": False, "sidebar": True, "agent": True, "sidebarSize": 252, "agentSize": 380,
        "sidebarCss": "252px", "agentCss": "380px", "agentHeight": "340px",
        "collapsedClass": False, "orientation": "vertical",
    }
    assert result["dragged"]["sidebarSize"] == 332
    assert result["dragged"]["sidebarCss"] == "332px"
    assert result["snapped"]["sidebar"] is False
    assert result["snapped"]["collapsedClass"] is True
    assert result["wrongWay"]["sidebar"] is False
    assert result["restored"]["sidebar"] is True
    assert result["stacked"]["stacked"] is True
    assert result["stacked"]["orientation"] == "horizontal"
    assert result["short"]["agent"] is False
    assert result["stored"]["sidebarCollapsed"] is False


def test_ide_voice_and_token_meter_have_accessible_controls():
    page = render_index()
    for dom_id in ("ide-voice", "ide-voice-auto", "ide-budget-track", "ide-budget-fill",
                   "ide-budget-open", "ide-budget-text", "ide-status-tokens"):
        assert f'id="{dom_id}"' in page, dom_id
    assert 'id="ide-budget-track" class="ide-budget-track" aria-hidden="true"' in page
    assert 'aria-describedby="ide-budget-text"' in page
    assert 'aria-label="Open context and token analysis"' in page
    assert 'id="ide-budget-track" class="ide-budget-track" role="meter"' not in page


def test_ide_secondary_toolbar_actions_live_in_one_menu():
    page = render_index()
    assert 'id="ide-more"' in page
    assert 'aria-haspopup="menu"' in page
    assert 'id="ide-quick-open" class="icon-button small"' in page
    for dom_id in ("ide-layout-menu", "ide-provider-menu", "ide-refresh",
                   "ide-revert", "ide-check"):
        assert f'id="{dom_id}"' not in page, dom_id
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for label in ("Refresh files", "Check project", "Revert session edits…",
                  "Layout options…", "Model providers…", "Close project",
                  "Keyboard shortcuts"):
        assert f'label: "{label}"' in source, label


def test_ide_composer_uses_a_single_action_row():
    page = render_index()
    assert 'class="ide-compose-actions"' in page
    assert 'id="ide-use-selection" class="icon-button small"' in page
    assert 'id="ide-context-add" class="icon-button small"' in page
    assert 'id="ide-context-manage"' not in page
    assert 'id="ide-send"' in page and 'id="ide-stop"' in page


def test_ide_compact_chrome_keeps_project_and_agent_controls_apart():
    page = render_index()
    toolbar = re.search(r'<header class="ide-toolbar"[^>]*>(.*?)</header>', page, re.S)
    assert toolbar, "IDE toolbar missing"
    toolbar = toolbar.group(1)
    for dom_id in ("ide-workspace", "ide-new-workspace", "ide-open-folder",
                   "ide-quick-open", "ide-terminal-toggle", "ide-agent-toggle",
                   "ide-save", "ide-more"):
        assert f'id="{dom_id}"' in toolbar, dom_id
    for dom_id in ("ide-model", "ide-mode"):
        assert f'id="{dom_id}"' not in toolbar, dom_id
    agent = re.search(r'<header class="ide-agent-head">(.*?)</header>', page, re.S)
    assert agent, "agent header missing"
    for dom_id in ("ide-session-menu", "ide-agent-threads"):
        assert f'id="{dom_id}"' in agent.group(1), dom_id
    composer = re.search(r'<div class="ide-compose">(.*?)</aside>', page, re.S)
    assert composer, "agent composer missing"
    for dom_id in ("ide-model", "ide-mode", "ide-message", "ide-send"):
        assert f'id="{dom_id}"' in composer.group(1), dom_id
    assert 'id="ide-file-bar"' in page
    assert page.index('id="ide-breadcrumbs"') < page.index('id="ide-view-bar"')
    assert page.count('class="ide-compose-actions"') == 1


def test_ide_tree_rows_and_virtualiser_use_the_same_compact_height():
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "const ROW_HEIGHT = 24;" in source
    row = re.search(r'\.ide-tree-row \{[^}]*height: 24px;', css, re.S)
    assert row, "explorer row height must match ROW_HEIGHT"


def test_ide_hides_the_project_tab_row_until_a_second_project_is_open():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "const showTabs = state.projects.length > 1;" in source
    assert 'root.classList.toggle("hidden", !showTabs);' in source
    assert "Open a folder, or create a blank project." in source


def test_ide_empty_transcript_offers_starter_prompts():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "function applyPrompt(text, promptMode)" in source
    for label in ("Explain this project", "Review my changes", "Add a feature"):
        assert f'"{label}"' in source, label
    assert "input.value = text;" in source


def test_ide_follows_agent_edits_at_the_changed_line():
    page = render_index()
    assert 'id="ide-follow-agent"' in page
    assert 'aria-label="Follow agent edits"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "function toggleFollowAgent()" in source
    assert 'Studio.store.set("ide-follow-agent"' in source
    assert "void applyAgentFileChange(project, event);" in source
    assert "openFile(path, Number(event.line) || 0, project)" in source
    assert "focused.focus({ preventScroll: true })" in source


def test_ide_polls_for_external_workspace_changes():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "const WATCH_POLL_MS = 2000;" in source
    assert "function startWorkspaceWatch(project)" in source
    assert "function applyWorkspaceChanges(project, data)" in source
    assert "`/api/ide/workspaces/${encodeURIComponent(projectId)}/changes`" in source
    assert "your unsaved copy was kept" in source
    assert "stopWorkspaceWatch();" in source
    assert 'document.addEventListener("visibilitychange"' in source
    assert "if (document.hidden)" in source


def test_ide_reports_file_diagnostics_in_the_status_bar():
    page = render_index()
    assert 'id="ide-status-problems"' in page
    assert 'aria-label="Problems in the active file"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "function refreshFileDiagnostics(project, path, options = {})" in source
    assert "function openFileProblems(project)" in source
    assert "function updateProblemsBadge(project, tab)" in source
    assert "diagnosticsStale" in source
    assert "body: { path }" in source
    assert "refreshFileDiagnostics(project, tab.path, { force: true })" in source


def test_ide_diagnostics_modal_never_reports_a_zero_file_pass():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert 'name.endsWith(".pyw")' in source
    assert "result.ok && result.files_checked > 0" in source
    assert "result.files_checked === 0" in source
    assert "No supported files were checked" in source
    assert "No supported files checked" in source  # tool call summary


def test_ide_navigates_symbols_definitions_and_references():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert 'function openProjectCodePicker(kind = "symbols", initial = "")' in source
    assert "function goToDefinition()" in source
    assert "function findReferences()" in source
    assert "function declarationFor(match, query, exact)" in source
    assert "wordAtCursor()" in source
    assert 'Studio.shortcut("mod+t"' in source
    assert 'Studio.shortcut("f12"' in source
    assert "Go to symbol in project" in source


def test_tokens_module_matches_the_server_estimate():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console, TextEncoder };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const tokens = sandbox.window.Studio.tokens;
const mixed = "a😀b";
const parts = tokens.measure(mixed);
console.log(JSON.stringify({
  empty: tokens.estimate(""),
  ascii: tokens.estimate("hello world"),
  wide: tokens.estimate("你好世界"),
  mixed: tokens.estimate(mixed),
  bytes: tokens.bytes("hé"),
  bytesAscii: tokens.bytes("hello"),
  asciiParts: tokens.measure("hello world"),
  mixedParts: parts,
  combined: tokens.combine(parts.ascii, parts.wide),
}));
"""
    result = node_script(script, WEB / "js/tokens.js")
    assert result == {
        "empty": 0, "ascii": 3, "wide": 3, "mixed": 2, "bytes": 3, "bytesAscii": 5,
        "asciiParts": {"ascii": 11, "wide": 0},
        "mixedParts": {"ascii": 2, "wide": 1}, "combined": 2,
    }


def test_tokens_byte_fallback_counts_utf8_without_encoder():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const tokens = sandbox.window.Studio.tokens;
console.log(JSON.stringify({
  ascii: tokens.bytes("hello"),
  accented: tokens.bytes("h\u00e9"),
  wide: tokens.bytes("\u4f60\u597d"),
  pair: tokens.bytes("a\ud83d\ude00b"),
  loneHigh: tokens.bytes("\ud83d"),
  loneLow: tokens.bytes("\ude00"),
  mixedLone: tokens.bytes("\ud83da\ude00"),
}));
"""
    result = node_script(script, WEB / "js/tokens.js")
    assert result == {
        "ascii": 5,
        "accented": 3,
        "wide": 6,
        "pair": 6,
        "loneHigh": 3,
        "loneLow": 3,
        "mixedLone": 7,
    }


def test_tokens_advance_matches_estimate_across_edits():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console, TextEncoder };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const tokens = sandbox.window.Studio.tokens;
const first = tokens.advance(null, "hello", "tokens");
const appended = tokens.advance(first, "hello world", "tokens");
const removed = tokens.advance(appended, "hello", "tokens");
const mid = tokens.advance(removed, "hallo", "tokens");
const bytes = tokens.advance(null, "h\u00e9", "bytes");
const bytesAppended = tokens.advance(bytes, "h\u00e9llo", "bytes");
const bytesRemoved = tokens.advance(bytesAppended, "h\u00e9", "bytes");
const emoji = tokens.advance(null, "a\ud83d\ude00", "tokens");
const emojiAppended = tokens.advance(emoji, "a\ud83d\ude00b", "tokens");
const emojiRemoved = tokens.advance(emojiAppended, "a", "tokens");
const cleared = tokens.advance(first, "", "tokens");
const same = tokens.advance(first, "hello", "tokens");
const unitSwitch = tokens.advance(first, "hello", "bytes");
console.log(JSON.stringify({
  appendOk: appended.count === tokens.estimate("hello world", "tokens"),
  removeOk: removed.count === tokens.estimate("hello", "tokens"),
  midOk: mid.count === tokens.estimate("hallo", "tokens"),
  bytesAppendOk: bytesAppended.count === tokens.estimate("h\u00e9llo", "bytes"),
  bytesRemoveOk: bytesRemoved.count === tokens.estimate("h\u00e9", "bytes"),
  emojiAppendOk: emojiAppended.count === tokens.estimate("a\ud83d\ude00b", "tokens"),
  emojiRemoveOk: emojiRemoved.count === tokens.estimate("a", "tokens"),
  cleared: cleared.count,
  same: same === first,
  unitSwitch: unitSwitch.count === 5 && unitSwitch.unit === "bytes",
  fields: [appended.ascii, appended.wide, bytesAppended.bytes],
}));
"""
    result = node_script(script, WEB / "js/tokens.js")
    assert result == {
        "appendOk": True, "removeOk": True, "midOk": True,
        "bytesAppendOk": True, "bytesRemoveOk": True,
        "emojiAppendOk": True, "emojiRemoveOk": True,
        "cleared": 0, "same": True, "unitSwitch": True,
        "fields": [11, 0, 6],
    }


def test_document_selection_repaints_in_place_and_batches_rows():
    source = (WEB / "js/documents.js").read_text(encoding="utf-8")
    for name in ("selectBlock", "selectCells", "clearSelectionState"):
        body = re.search(rf"function {name}\(.*?\n    \}}\n", source, re.S)
        assert body, f"{name} not found"
        assert "applySelectionHighlight();" in body.group(0), name
        assert "paintStage();" not in body.group(0), name
    highlight = re.search(r"function applySelectionHighlight\(\) \{(.*?)\n    \}\n", source, re.S)
    assert highlight, "applySelectionHighlight not found"
    assert "selected-whole" in highlight.group(1)
    for marker in ("function appendRows(parent, rows)", "function tableWidth(rows",
                   "appendRows(body, bodyRows);"):
        assert marker in source, marker
    plain = re.search(r"function plainText\(model, limit = 60_000\) \{(.*?)\n  \}\n", source, re.S)
    assert plain, "plainText not found"
    assert "pieces.reduce" not in plain.group(1)
    assert "total += piece.length" in plain.group(1)


def test_agents_designer_caches_find_status_and_scales_the_minimap():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    for marker in ("const nodeSearchCache = new WeakMap();", "function nodeIndexOf(doc)",
                   "statusKey = signature;", "selectionToolbarKey = key;",
                   "Studio.canvasScale(width, height, wanted)"):
        assert marker in source, marker
    assert "canvas.width = width * ratio" not in source
    assert "nodesById.map = new Map(list.map(node => [node.id, node]))" in source
    assert "cached.version === state.docVersion" in source


def test_agent_graph_paused_idle_frames_skip_layout_and_camera_work():
    source = (WEB / "js/agent-graph.js").read_text(encoding="utf-8")
    tick = re.search(r"function tick\(now\) \{(.*?)\n    \}\n", source, re.S)
    assert tick, "tick not found"
    body = tick.group(1)
    for marker in (
        "if (state.paused && !state.dirty && !state.dragging && !state.cameraTween",
        "&& state.zoom === state.zoomGoal",
        "&& state.panX === state.panGoalX && state.panY === state.panGoalY) {",
    ):
        assert marker in body, marker
    paused_at = body.index("if (state.paused")
    assert body.index("state.last = now;", paused_at) < body.index("return;", paused_at)


def test_ide_transcript_search_and_terminal_batch_layout_work():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "let threadSearchFrame = 0;", "function lowerNodeText(node)",
        "searchLowerCache.get(node)", "function setClassFlag(element, className, on)",
        "updateJumpButton(project, metrics);", "const hits = new Set();",
        "function scheduleTerminalLayout(project, view, output)",
        "view.terminalLayoutFrame === true", "last.appendData(text)",
    ):
        assert marker in source, marker
    handle = re.search(r"function handleTranscriptScroll\(project\) \{(.*?)\n  \}\n", source, re.S)
    assert handle, "handleTranscriptScroll not found"
    assert "root.scrollHeight" in handle.group(1) and "updateJumpButton(project, metrics);" in handle.group(1)


def test_workbench_streams_output_without_replacing_the_whole_body():
    source = (WEB / "js/workbench.js").read_text(encoding="utf-8")
    for marker in (
        "let replyText = typeof document.createTextNode", "replyText.appendData(tail)",
        "const appendOutput = chunk =>", "outputNode.appendData(chunk)",
        "requestAnimationFrame(scrollToBottom)",
    ):
        assert marker in source, marker
    assert "reply.turn.scrollIntoView" not in source


def test_markdown_escapes_lines_without_join_split_copies():
    source = (WEB / "js/markdown.js").read_text(encoding="utf-8")
    assert "function escapeLines(lines)" in source
    assert "renderBlocks(escapeLines(body)" in source
    assert 'escapeHtml(body.join("\\n")).split("\\n")' not in source


def test_shared_primitives_skip_identical_paints_and_precompute_drag_centres():
    ui = (WEB / "js/ui.js").read_text(encoding="utf-8")
    assert "if (element.textContent !== value) element.textContent = value;" in ui
    split = (WEB / "js/split.js").read_text(encoding="utf-8")
    assert "let paintedSize = null;" in split
    sortable = (WEB / "js/sortable.js").read_text(encoding="utf-8")
    assert "const position = nearest.index > state.index ? nearest.index - 1 : nearest.index;" in sortable
    assert "const others = [];" in sortable


def test_voice_module_strips_markdown_for_narration():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console,
  navigator: { language: "en-US" },
  document: { documentElement: { lang: "en-US" } } };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const voice = sandbox.window.Studio.voice;
console.log(JSON.stringify({
  text: voice.plain("## Hi **there** `code` [link](https://example.test)"),
  browser: voice.browserSupported(),
  speech: voice.synthesisSupported(),
  send: voice.wakeCommand("Mariana, send it!"),
  stop: voice.wakeCommand("stop the run"),
}));
"""
    result = node_script(script, WEB / "js/voice.js")
    assert result == {"text": "Hi there code link", "browser": False, "speech": False,
                      "send": "send it", "stop": ""}


def test_dependency_panel_renders_completed_and_missing_file_states():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element(id) {
  const classes = new Set();
  return {
    id, children: [], textContent: "", style: {}, attrs: {},
    classList: {
      add(name) { classes.add(name); },
      remove(...names) { names.forEach(name => classes.delete(name)); },
      contains(name) { return classes.has(name); },
    },
    setAttribute(name, value) { this.attrs[name] = String(value); },
    append(...nodes) { this.children.push(...nodes); },
    addEventListener() {},
  };
}
const elements = {};
function $(id) { return elements[id] || (elements[id] = element(id)); }
function group(id, title, missing) {
  return { id, title, description: "", file: `requirements-${id}.txt`,
    required: id === "core", packages: [], missing, error: "" };
}
const base = {
  python: "/repo/.venv/bin/python", auto_install: false, pip: true, busy: false,
  missing_packages: [], installed: false, errors: [],
};
const statuses = [
  { ...base,
    groups: [group("core", "Core runtime", []), group("finetune", "Fine-tuning", []),
      group("export", "Export toolchain", []),
      group("data", "Dataset tooling", ["datasets", "pyarrow"])],
    missing: ["data"],
    job: { id: "dep-1", status: "completed", active: false, error: null,
      meta: { groups: ["data"] }, progress: { percent: 100 } } },
  { ...base, groups: [group("core", "Core runtime", []),
      group("finetune", "Fine-tuning", []), group("export", "Export toolchain", []),
      group("data", "Dataset tooling", [])],
    missing: [], errors: ["export"], job: null },
];
const Studio = {
  $, h: (...args) => ({ args }), toast() {}, on() {}, confirm: async () => true,
  api: async () => statuses.shift(),
  store: { get(key, fallback) { return fallback; }, set() {} },
  ui: {
    render(container) { container.children = []; return container; },
    button(label, options) { return { label, options }; },
  },
  models: { load: async () => {} },
};
const sandbox = { window: { Studio }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
(async () => {
  const results = [];
  for (let index = 0; index < 2; index += 1) {
    await Studio.dependencies.open();
    results.push({
      title: $("dependencies-title").textContent,
      subtitle: $("dependencies-subtitle").textContent,
      actions: $("dependencies-actions").children.map(button => button.label),
    });
  }
  console.log(JSON.stringify(results));
})().catch(error => { console.error(error.stack || error); process.exit(1); });
"""
    result = node_script(script, WEB / "js/dependencies.js")
    assert result == [
        {
            "title": "Some dependencies are still unavailable",
            "subtitle": "Retry, or open the job centre to inspect the pip output.",
            "actions": ["Retry", "Dismiss"],
        },
        {
            "title": "Requirement files are missing",
            "subtitle": "Restore the missing requirements file, then check again.",
            "actions": ["Dismiss"],
        },
    ]


def test_every_static_dom_lookup_has_exactly_one_target():
    parser = parse_page()
    ids = set(parser.ids)
    lookup = re.compile(
        r"(?:\$|value|setValue|checked|setChecked)\([\"']([a-z][a-z0-9-]+)[\"']\)")
    for source in WEB.glob("js/**/*.js"):
        text = source.read_text(encoding="utf-8")
        for dom_id in lookup.findall(text):
            assert dom_id in ids, f"{source.relative_to(WEB)} references missing #{dom_id}"


@pytest.mark.parametrize("source", sorted(WEB.glob("js/**/*.js"), key=lambda path: str(path)))
def test_javascript_parses(source):
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    subprocess.run(["node", "--check", str(source)], capture_output=True, text=True, timeout=20, check=True)


def test_shortcuts_keep_every_view_handler_for_the_same_combo():
    script = r"""
const fs = require("fs"), vm = require("vm");
const document = { addEventListener(type, handler) { this.handler = handler; }, hidden: false };
const sandbox = { window: { Studio: {} }, document, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const Studio = sandbox.window.Studio;
let first = 0, second = 0, prevented = 0;
Studio.shortcut("mod+s", () => { first += 1; return false; });
Studio.shortcut("mod+s", () => { second += 1; });
let f12 = 0, shifted = false;
Studio.shortcut("f12", event => { f12 += 1; if (event.shiftKey) shifted = true; });
function press(key, extra = {}) {
  const event = { key, ctrlKey: true, metaKey: false, altKey: false, shiftKey: false,
    target: {}, preventDefault() { prevented += 1; }, ...extra };
  document.handler(event);
}
press("s");
const afterSave = { first, second, prevented };
Studio.shortcut("mod+x", () => false);
press("x");
const afterOptOut = prevented;
const typing = { closest: () => ({ tag: "textarea" }) };
press("F12", { ctrlKey: false, target: typing });
press("F12", { ctrlKey: false, shiftKey: true, target: typing });
console.log(JSON.stringify({ afterSave, afterOptOut, f12, shifted }));
"""
    result = node_script(script, WEB / "js/events.js")
    assert result == {
        "afterSave": {"first": 1, "second": 1, "prevented": 1},
        "afterOptOut": 1,
        "f12": 2,
        "shifted": True,
    }


def test_shortcuts_allow_alt_combos_outside_text_fields():
    script = r"""
const fs = require("fs"), vm = require("vm");
const document = { addEventListener(type, handler) { this.handler = handler; }, hidden: false };
const sandbox = { window: { Studio: {} }, document, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const Studio = sandbox.window.Studio;
let count = 0, prevented = 0;
Studio.shortcut("alt+up", () => { count += 1; });
function press(target) {
  document.handler({ key: "ArrowUp", ctrlKey: false, metaKey: false, altKey: true,
    shiftKey: false, target, preventDefault() { prevented += 1; } });
}
press({});
const afterPanel = { count, prevented };
const typing = { closest: () => ({ tag: "textarea" }) };
press(typing);
const afterTyping = { count, prevented };
console.log(JSON.stringify({ afterPanel, afterTyping }));
"""
    result = node_script(script, WEB / "js/events.js")
    assert result == {
        "afterPanel": {"count": 1, "prevented": 1},
        "afterTyping": {"count": 1, "prevented": 1},
    }


def test_modal_reuses_the_open_panel_and_removes_it_on_close():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.parent = null; this.open = false;
    this.dataset = {}; this.listeners = {}; this.className = ""; this.returnValue = "";
  }
  append(...nodes) {
    for (const node of nodes) {
      if (node === null || node === undefined) continue;
      node.parent = this; this.children.push(node);
    }
  }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  removeEventListener() {}
  showModal() { this.open = true; }
  close(value) {
    if (!this.open) return;
    this.open = false; this.returnValue = value || "";
    for (const handler of this.listeners.close || []) handler();
  }
  remove() {
    if (!this.parent) return;
    const index = this.parent.children.indexOf(this);
    if (index >= 0) this.parent.children.splice(index, 1);
    this.parent = null;
  }
  focus() { this.focused = true; }
}
const body = new Element("body");
const document = { readyState: "loading", body, addEventListener() {}, activeElement: null };
function h(tag, attributes, ...children) { const element = new Element(tag); Object.assign(element, attributes || {}); element.append(...children); return element; }
const Studio = { $: () => null, $$: () => [], h, icon: () => new Element("svg"), format: {},
  ui: { empty: () => new Element("div") }, api: async () => ({}), query: () => "", state: {}, toast() {} };
const sandbox = { window: { Studio }, document, console, setTimeout, clearTimeout, requestAnimationFrame: fn => fn() };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const first = Studio.overlay.modal({ key: "details:1", title: "Details" });
const second = Studio.overlay.modal({ key: "details:1", title: "Details" });
const other = Studio.overlay.modal({ key: "details:2", title: "Other" });
const afterOther = body.children.length;
first.close(); second.close(); other.close();
Studio.overlay.modal({ key: "details:3", title: "Third" });
Studio.overlay.closeModal();
console.log(JSON.stringify({ same: first.dialog === second.dialog, reused: second.reused,
  afterOther, remaining: body.children.length, focused: first.dialog.focused }));
"""
    result = node_script(script, WEB / "js/overlay.js")
    assert result == {"same": True, "reused": True, "afterOther": 1, "remaining": 0, "focused": True}


def test_markdown_escapes_markup_and_only_allows_safe_links():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: { copy() {} } }, document: { addEventListener() {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const render = sandbox.window.Studio.markdown.render;
const hostile = '<script>alert(1)</script> <img src=x onerror=alert(1)> [bad](javascript:alert(1))';
const formatted = render('# Title\n\n**bold** and *italic* and `code`\n\n- one\n- two\n\n```js\n<x>\n```');
console.log(JSON.stringify({ hostile: render(hostile), formatted, link: render('[ok](https://example.com?a=1&b=2)') }));
"""
    result = node_script(script, WEB / "js/markdown.js")
    assert "<script>" not in result["hostile"] and "<img" not in result["hostile"]
    assert 'href="javascript:' not in result["hostile"] and "&lt;script&gt;" in result["hostile"]
    assert "<h1>Title</h1>" in result["formatted"] and "<strong>bold</strong>" in result["formatted"]
    assert "<ul><li>one</li><li>two</li></ul>" in result["formatted"]
    assert "&lt;x&gt;" in result["formatted"] and '<a href="https://example.com?a=1&amp;b=2"' in result["link"]


def test_markdown_renders_extended_blocks_and_safe_images():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: { copy() {} } }, document: { addEventListener() {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const md = sandbox.window.Studio.markdown;
console.log(JSON.stringify({
  setext: md.render("Title\n====="),
  h6: md.render("###### Six"),
  tasks: md.render("- [ ] one\n- [x] two"),
  table: md.render("| A | B |\n|:--|--:|\n| 1 | 2 |"),
  tilde: md.render("~~~js\nlet a = 1;\n~~~"),
  nestedFence: md.render("````md\n```js\nlet a = 1;\n```\n````"),
  image: md.render("![alt](data:image/png;base64,AAAA)"),
  unsafe: md.render("![alt](javascript:alert(1))"),
}));
"""
    result = node_script(script, WEB / "js/markdown.js")
    assert result["setext"] == "<h1>Title</h1>"
    assert result["h6"] == "<h6>Six</h6>"
    assert 'class="task-list"' in result["tasks"]
    assert 'type="checkbox" disabled checked' in result["tasks"]
    assert 'class="align-left"' in result["table"] and 'class="align-right"' in result["table"]
    assert '<span class="code-lang">js</span>' in result["tilde"]
    assert "```js\nlet a = 1;\n```" in result["nestedFence"]
    assert '<img src="data:image/png;base64,AAAA" alt="alt"' in result["image"]
    assert "<img" not in result["unsafe"] and 'href="javascript:' not in result["unsafe"]


def test_markdown_blocks_preserve_streaming_prefixes():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: { copy() {} } }, document: { addEventListener() {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const md = sandbox.window.Studio.markdown;
const early = md.blocks("first paragraph\n\nsecond");
const later = md.blocks("first paragraph\n\nsecond more\n\nthird");
const fenced = md.blocks("```js\nlet a = 1;\n```\n\n- x\n- y");
console.log(JSON.stringify({
  join: later.join("") === md.render("first paragraph\n\nsecond more\n\nthird"),
  stable: early[0] === later[0],
  extendsTail: early[1] !== later[1],
  fence: fenced[0].includes("code-block") && fenced.join("") === md.render("```js\nlet a = 1;\n```\n\n- x\n- y"),
  stream: typeof md.stream,
}));
"""
    result = node_script(script, WEB / "js/markdown.js")
    assert result == {"join": True, "stable": True, "extendsTail": True, "fence": True, "stream": "function"}


def test_markdown_highlighting_tracks_setext_tasks_tables_and_comments():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const h = sandbox.window.Studio.highlight;
const types = (text, state) => h.scanLine(text, state || null, "markdown").tokens.map(token => token.type);
const paragraph = h.scanLine("Title", null, "markdown");
const blank = h.scanLine("", paragraph.state, "markdown");
const fence = h.scanLine("```js", null, "markdown");
const fenceBlank = h.scanLine("", fence.state, "markdown");
const comment = h.scanLine("<!-- open", null, "markdown");
console.log(JSON.stringify({
  setext: types("=====", paragraph.state),
  blank: blank.state,
  ruleAfterBlank: types("---", blank.state),
  fenceBlank: fenceBlank.state.kind,
  task: types("- [x] done"),
  divider: types("|:--|--:|"),
  commentOpen: comment.state,
  commentBody: types("close -->", comment.state),
  reference: types("[label][id]"),
  url: types("See https://example.com now"),
  strike: types("~~old~~"),
}));
"""
    result = node_script(script, WEB / "js/highlight.js")
    assert result["setext"] == ["heading"]
    assert result["blank"] is None
    assert result["ruleAfterBlank"] == ["meta"]
    assert result["fenceBlank"] == "fence"
    assert result["task"] == ["meta", "constant"]
    assert "punctuation" in result["divider"] and "meta" in result["divider"]
    assert result["commentOpen"] == {"kind": "comment"}
    assert result["commentBody"] == ["comment"]
    assert result["reference"] == ["punctuation", "link", "string"]
    assert result["url"] == ["link"]
    assert result["strike"] == ["strikethrough"]


def test_markdown_stream_assembly_matches_full_render():
    script = r"""
const fs = require("fs"), vm = require("vm");
function makeElement() {
  const children = [];
  return {
    classList: { add() {} },
    children,
    replaceChildren() { for (const node of children) node.parent = null; children.length = 0; },
    append(node) { node.parent = this; children.push(node); },
  };
}
function makeTemplate() {
  let html = "";
  return {
    set innerHTML(value) { html = value; },
    get content() {
      if (!html) return { firstElementChild: null };
      const node = {
        html, parent: null,
        remove() {
          if (!this.parent) return;
          const index = this.parent.children.indexOf(this);
          if (index >= 0) this.parent.children.splice(index, 1);
          this.parent = null;
        },
      };
      return { firstElementChild: node };
    },
  };
}
const sandbox = {
  window: { Studio: { copy() {} } },
  document: { addEventListener() {}, createElement() { return makeTemplate(); } },
  console,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const md = sandbox.window.Studio.markdown;
const element = makeElement();
const steps = [
  "",
  "# Title",
  "# Title\n\nA paragraph",
  "# Title\n\nA paragraph\n\n- one",
  "# Title\n\nA paragraph\n\n- one\n- two\n\nTail",
  "# Title\n\nA paragraph\n\n- one\n- two\n\nTail\n\n```js\nlet a = 1;",
  "# Title\n\nA paragraph\n\n- one\n- two\n\nTail\n\n```js\nlet a = 1;\n```\n\nAfter",
];
let mismatches = 0;
for (const text of steps) {
  md.stream(element, text);
  const joined = element.children.map(node => node.html).join("");
  if (joined !== md.render(text)) { mismatches += 1; console.log("MISMATCH", JSON.stringify(text)); }
}
md.stream(element, "# Short");
if (element.children.map(node => node.html).join("") !== md.render("# Short")) mismatches += 1;
console.log(JSON.stringify({ steps: steps.length + 1, mismatches, blocks: element.children.length }));
"""
    result = node_script(script, WEB / "js/markdown.js")
    assert result == {"steps": 8, "mismatches": 0, "blocks": 1}



def test_meter_updates_in_place_for_live_statistics():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.className = ""; this.style = {}; this.textContent = ""; }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  append(...nodes) { this.children.push(...nodes.filter(node => node !== null && node !== undefined)); }
}
function h(tag, attributes, ...children) {
  const element = new Element(tag);
  for (const [key, value] of Object.entries(attributes || {})) {
    if (key === "class") element.className = value;
    else if (key === "text") element.textContent = value;
    else element[key] = value;
  }
  element.append(...children);
  return element;
}
const Studio = { h, $$: () => [], icon: () => new Element("svg") };
const sandbox = { window: { Studio }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const meter = Studio.ui.meter({ label: "GPU", value: 1, total: 10, text: "1 / 10" });
const track = meter.children[1], fill = track.children[0], head = meter.children[0];
const before = { className: meter.className, width: fill.style.width };
meter.update({ value: 9, total: 10, text: "9 / 10" });
console.log(JSON.stringify({ before, after: { className: meter.className, width: fill.style.width,
  text: head.children[1].textContent, now: track.attrs["aria-valuenow"] }, same: meter.children.length === 2 }));
"""
    result = node_script(script, WEB / "js/ui.js")
    assert result == {
        "before": {"className": "meter", "width": "10%"},
        "after": {"className": "meter warning", "width": "90%", "text": "9 / 10", "now": "90"},
        "same": True,
    }


def test_agent_canvas_reuses_node_elements_between_renders():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    for name in ("buildNodeElement", "paintNodeElement", "sameNodeView"):
        assert f"function {name}" in source, f"{name} not found"
    assert "nodesRenderedDoc" in source and "nodesRenderedMeta" in source
    body = re.search(r"function renderNodes\(\) \{(.*?)\n  \}\n", source, re.S)
    assert body, "renderNodes not found"
    assert "buildNodeElement" in body.group(1) and "paintNodeElement" in body.group(1)
    assert "state.nodeElements.clear();" in body.group(1)
    assert "function mergeRunEvents" in source


def test_long_panels_reuse_rows_and_defer_expensive_paint():
    agents = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    assert "host.prepend(element)" in agents
    assert "function scheduleMinimap" in agents
    assert "function paintInspectorPosition" in agents
    assert "function summariesForNodes" in agents
    markdown = (WEB / "js/markdown.js").read_text(encoding="utf-8")
    assert "function queueHighlight" in markdown and "requestIdleCallback" in markdown


def test_agent_inspector_exposes_the_run_input_contract():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    assert 'label: "Run input schema (JSON)"' in source
    assert "state.doc.input_schema" in source
    assert "input_schema: {}" in source


def test_agent_run_panel_follows_the_amp_event_stream():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    assert "Studio.subscribe" in source
    assert "/events?since=" in source
    assert "pollRun" not in source
    assert "stopWatching" in source


def test_agent_dragging_updates_in_place_once_per_frame():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    move = re.search(r"function onPointerMove\(event\) \{(.*?)\n  \}\n", source, re.S)
    assert move, "onPointerMove not found"
    assert 'frame("drag", paintNodeDrag)' in move.group(1)
    assert 'frame("selection", paintSelection)' in move.group(1)
    assert "renderNodes(); renderEdges();" not in move.group(1)
    paint = re.search(r"function paintNodeDrag\(\) \{(.*?)\n  \}\n", source, re.S)
    assert paint, "paintNodeDrag not found"
    assert "updateEdgesTouching" in paint.group(1)
    assert "scheduleMinimap" in paint.group(1)
    assert "function scheduleMinimap" in source
    assert "translate(${node.x}px, ${node.y}px)" in source


def test_agent_selection_and_nudging_update_without_rebuilding_the_canvas():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    for name in ("selectNode", "selectAllNodes", "nudgeSelection"):
        body = re.search(rf"function {name}\(.*?\n  \}}\n", source, re.S)
        assert body, f"{name} not found"
        assert "renderAll()" not in body.group(0), f"{name} still rebuilds the whole designer"
    move = re.search(r"function onPointerMove\(event\) \{(.*?)\n  \}\n", source, re.S)
    assert move, "onPointerMove not found"
    assert "/ 20) * 20" not in move.group(1), "dragging should follow the pointer, not a 20px grid"


def test_agent_run_snapshots_update_the_panel_in_place():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    accept = re.search(r"function acceptRun\(snapshot\) \{(.*?)\n  \}\n", source, re.S)
    assert accept, "acceptRun not found"
    assert 'frame("run-nodes", paintRunNodes)' in accept.group(1)
    assert 'frame("run-nodes", renderNodes)' not in accept.group(1), \
        "run snapshots must repaint node state, not rebuild every node"
    for name in ("buildRunView", "syncRunView", "paintRunNodes"):
        assert f"function {name}" in source, f"{name} not found"
    assert "runEventsCache" in source, "event rows should be cached between snapshots"
    assert "detailsBody.textContent = detailsText" in source, \
        "event details should be serialized only when opened"
    assert "ontoggle: () =>" in source



def test_run_live_blocks_follow_model_and_swarm_deltas():
    script = r"""
const fs = require("fs"), vm = require("vm");
const Studio = { views: { register() {} } };
const sandbox = { window: { Studio }, document: {}, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const events = [
  { type: "node_started", node: "solve", label: "Solve", seq: 1 },
  { type: "assistant_delta", node: "solve", iteration: 1, text: "Hel", seq: 2 },
  { type: "assistant_delta", node: "solve", iteration: 1, text: "lo", seq: 3 },
  { type: "reasoning_delta", node: "solve", iteration: 1, text: "Plan", seq: 4 },
  { type: "tool_call", node: "solve", iteration: 1, ability: "file.read", seq: 5 },
  { type: "tool_result", node: "solve", iteration: 1, ability: "file.read", ok: true, seq: 6 },
  { type: "assistant_delta", node: "solve", iteration: 2, text: "Second", seq: 7 },
  { type: "swarm_agent_start", node: "team", agent: "a1", label: "Reader", seq: 8 },
  { type: "swarm_agent_delta", node: "team", agent: "a1", text: "file A", seq: 9 },
  { type: "swarm_agent_delta", node: "team", agent: "a2", text: "file B", seq: 10 },
  { type: "swarm_agent_end", node: "team", agent: "a1", ok: true, seq: 11 }
];
const blocks = Studio.agents.runLiveBlocks({ events });
const previews = Object.fromEntries([...Studio.agents.nodeLivePreviews({ events })].map(([key, value]) => [key, {
  label: value.label, text: value.text, live: value.live, group: value.group
}]));
console.log(JSON.stringify({
  blocks: blocks.map(block => ({
    label: block.label, text: block.text, reasoning: block.reasoning,
    live: block.live, note: block.note
  })),
  previews,
}));
"""
    result = node_script(script, WEB / "js/views/agents.js")
    assert result["blocks"][0] == {"label": "Reader", "text": "file A", "reasoning": "",
                                   "live": False, "note": "finished"}
    assert result["blocks"][1] == {"label": "a2", "text": "file B", "reasoning": "",
                                   "live": True, "note": "writing"}
    assert result["blocks"][2] == {"label": "Solve", "text": "Second", "reasoning": "",
                                   "live": True, "note": "writing"}
    assert result["previews"]["solve"] == {"label": "Solve", "text": "Second",
                                          "live": True, "group": False}
    assert result["previews"]["team"] == {"label": "2 agents · a2", "text": "file B",
                                         "live": True, "group": True}


def test_live_blocks_count_past_the_preview_window():
    script = r"""
const fs = require("fs"), vm = require("vm");
const Studio = { views: { register() {} } };
const sandbox = { window: { Studio }, document: {}, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const long = "x".repeat(6500);
const blocks = Studio.agents.runLiveBlocks({ events: [
  { type: "node_started", node: "big", label: "Big" },
  { type: "assistant_delta", node: "big", iteration: 1, text: long },
  { type: "reasoning_delta", node: "big", iteration: 1, text: "r".repeat(4500) }
]});
console.log(JSON.stringify({
  chars: blocks[0].chars,
  preview: blocks[0].text.length,
  reasoning: blocks[0].reasoningChars,
  reasoningPreview: blocks[0].reasoning.length
}));
"""
    result = node_script(script, WEB / "js/views/agents.js")
    assert result == {"chars": 6500, "preview": 6000,
                      "reasoning": 4500, "reasoningPreview": 4000}



def test_agent_run_panel_streams_live_output_and_filters_deltas():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    for marker in ("function runLiveBlocks", "function renderRunLive", "function eventSummary",
                   "function nodeLivePreviews", "agent-node-live", "run-live-metrics",
                   "cleanReasoning",
                   "Copy live output", "Hide token deltas", "DELTA_EVENTS", "run-live-indicator",
                   "run-live hidden"):
        assert marker in source, marker
    style = (WEB / "css/agents.css").read_text(encoding="utf-8")
    for marker in (".run-live {", ".run-live-body", ".run-live-text", ".run-live-metrics",
                   ".agent-node-live", ".run-event-summary", ".run-live-indicator"):
        assert marker in style, marker


def test_agent_connections_have_a_wide_target_and_cancel_cleanly():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    style = (WEB / "css/agents.css").read_text(encoding="utf-8")
    assert 'class: "agent-edge-hit"' in source
    assert ".agent-edge-hit {" in style and "pointer-events: stroke" in style
    assert ".agent-edge-hit:hover + .agent-edge" in style
    assert "function connectionTarget" in source and 'node.type !== "start"' in source
    assert "function cancelConnection" in source
    assert source.count("cancelConnection()") >= 3, "Escape, blur and view changes must clear a half-drawn connection"


def test_agent_designer_never_shadows_the_browser_document():
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    assert not re.search(r"\b(?:const|let|var|function)\s+document\b", source), \
        "A local named 'document' shadows the DOM and breaks querySelector calls"
    assert 'document.querySelector(".agent-node-rename")' in source


def test_plain_text_run_input_becomes_a_message_for_agent_templates():
    script = r"""
const fs = require("fs"), vm = require("vm");
const Studio = { views: { register() {} } };
const sandbox = { window: { Studio }, document: {}, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const parse = Studio.agents.parseRunInput;
console.log(JSON.stringify({
  plain: parse("top 5 world news"),
  quoted: parse('"hello"'),
  object: parse('{"message":"hi","count":2}'),
  number: parse("42"),
  list: parse("[1,2]")
}));
"""
    result = node_script(script, WEB / "js/views/agents.js")
    assert result == {
        "plain": {"message": "top 5 world news"},
        "quoted": {"message": "hello"},
        "object": {"message": "hi", "count": 2},
        "number": 42,
        "list": [1, 2],
    }


def test_agent_designer_exposes_quick_add_find_and_selection_tooling():
    page = render_index()
    for dom_id in (
        "agents-add-node", "agents-find-toggle", "agents-pan-mode", "agents-guides",
        "agents-find", "agents-selection-toolbar", "agents-status", "agents-run-menu",
    ):
        assert f'id="{dom_id}"' in page, dom_id
    for removed in ("agents-library", "agents-author", "agents-test", "agents-debug"):
        assert f'id="{removed}"' not in page, removed
    source = (WEB / "js/views/agents.js").read_text(encoding="utf-8")
    for marker in (
        "openQuickAdd", "findNodes", "alignPositions", "distributePositions", "nearestEdge",
        "startInlineRename", "showShortcuts", "agent-selection-toolbar", "state.follow",
        "newAgentDialog", "openRunMenu", "PRIMARY_FIELDS", "nodeSummary", "fieldVisible",
        "simpleChain", "conditionDialog",
    ):
        assert marker in source, marker


def test_agent_zoom_keeps_the_point_under_the_cursor():
    script = r"""
const fs = require("fs"), vm = require("vm");
const Studio = { views: { register() {} } };
const sandbox = { window: { Studio }, document: {}, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const agents = Studio.agents;
const origin = { left: 50, top: 20 };
const point = { x: 300, y: 250 };
const before = agents.worldPoint(point, { x: 100, y: 50 }, 2, origin);
const pan = agents.zoomedPan({ x: 100, y: 50 }, 2, 1.5, point, origin);
const after = agents.worldPoint(point, pan, 1.5, origin);
console.log(JSON.stringify({ before, pan, after }));
"""
    result = node_script(script, WEB / "js/views/agents.js")
    assert result["before"] == {"x": 75.0, "y": 90.0}
    assert result["after"] == result["before"]
    assert result["pan"] == {"x": 137.5, "y": 95.0}


def test_agent_geometry_search_and_layout_helpers_are_correct():
    script = r"""
const fs = require("fs"), vm = require("vm");
const Studio = { views: { register() {} } };
const sandbox = { window: { Studio }, document: {}, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const agents = Studio.agents;
const nodes = [
  { id: "a", type: "start", label: "Start", x: 0, y: 0, data: {} },
  { id: "b", type: "llm", label: "Model call", x: 220, y: 120, data: { prompt: "summarize this" } },
  { id: "c", type: "end", label: "End", x: 500, y: 300, data: {} }
];
const doc = { nodes, edges: [{ from: "a", to: "b", when: "always" }] };
const middle = agents.edgeMidpoint(doc, 0);
const types = {
  llm: { label: "LLM", description: "Call a model", category: "intelligence" },
  note: { label: "Note", description: "Annotation only", category: "annotation" },
  agent: { label: "AI agent", description: "Uses tools", category: "intelligence" }
};
console.log(JSON.stringify({
  left: agents.alignPositions(nodes, "left").map(item => item.x),
  center: agents.alignPositions(nodes, "hcenter").map(item => item.x),
  distributed: agents.distributePositions(nodes, "x").map(item => item.x),
  foundType: agents.findNodes(nodes, "llm"),
  foundData: agents.findNodes(nodes, "summarize"),
  middle,
  nearEdge: agents.nearestEdge(doc, middle, 4),
  farEdge: agents.nearestEdge(doc, { x: 900, y: 900 }, 4),
  order: agents.rankNodeTypes(types, "").map(entry => entry.type),
  query: agents.rankNodeTypes(types, "model").map(entry => entry.type)
}));
"""
    result = node_script(script, WEB / "js/views/agents.js")
    assert result["left"] == [0, 0, 0]
    assert result["center"] == [250, 250, 250]
    assert result["distributed"] == [0, 250, 500]
    assert result["foundType"] == ["b"] and result["foundData"] == ["b"]
    assert result["middle"] == {"x": 205, "y": 101}
    assert result["nearEdge"] == 0 and result["farEdge"] == -1
    assert result["order"] == ["llm", "note", "agent"]
    assert result["query"] == ["llm"]


def test_chart_decimation_runs_in_javascript_and_wasm():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const accel = sandbox.window.Studio.accelerate;
const points = [[0, 0], [1, 1], [2, 9], [3, 2], [4, 3], [5, 4], [6, 5], [7, 6], [8, 7], [9, 8]];
const js = accel.test.decimateJs(points, 0, 9, 3);
const vertices = Array.from(accel.test.buildVertices([
  {points: [[0, 0], [10, 0]], color: "#ff0000", width: 2},
]));
const wasm = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(process.argv[2])), {}).exports;
const s = new Float64Array(wasm.memory.buffer, wasm.steps_in(), points.length);
const v = new Float64Array(wasm.memory.buffer, wasm.values_in(), points.length);
points.forEach((point, index) => { s[index] = point[0]; v[index] = point[1]; });
const count = wasm.decimate(points.length, 0, 9, 3);
const os = new Float64Array(wasm.memory.buffer, wasm.steps_out(), count);
const ov = new Float64Array(wasm.memory.buffer, wasm.values_out(), count);
const native = Array.from({length: count}, (_, index) => [os[index], ov[index]]);
console.log(JSON.stringify({
  js, native, vertices,
  color: accel.test.parseColor("rgb(255, 0, 0)"),
  magic: Array.from(fs.readFileSync(process.argv[2]).subarray(0, 4)),
}));
"""
    result = node_script(script, WEB / "js/accelerate.js", WEB / "wasm/chart.wasm")
    expected = [[0, 0], [2, 9], [3, 2], [5, 4], [6, 5], [9, 8]]
    assert result["js"] == expected
    assert result["native"] == expected
    assert result["color"] == [1, 0, 0, 1]
    assert result["magic"] == [0, 97, 115, 109]
    assert len(result["vertices"]) == 36
    assert result["vertices"][0:6] == [-1, 1, 1, 0, 0, 1]


def test_static_assets_are_cached_compressed_and_revalidated(tmp_path):
    clear_asset_cache()
    try:
        first = read_asset_entry("/js/editor.js")
        second = read_asset_entry("/js/editor.js")
        assert first is second
        assert first.etag.startswith('W/"') and first.gzip
        page = read_asset_entry("/")
        assert page and page.gzip and page.etag
        wasm = read_asset_entry("/wasm/chart.wasm")
        assert wasm and wasm.content_type == "application/wasm"
        assert wasm.gzip and wasm.etag.startswith('W/"')
        assert gzip.decompress(wasm.gzip) == wasm.body
        with studio(tmp_path) as (_, base):
            request = urllib.request.Request(base + "/js/editor.js",
                                             headers={"Accept-Encoding": "gzip"})
            with urllib.request.urlopen(request, timeout=15) as response:
                body = response.read()
                assert response.headers["Content-Encoding"] == "gzip"
                assert response.headers["Vary"] == "Accept-Encoding"
                assert gzip.decompress(body) == first.body
            with urllib.request.urlopen(base + "/", timeout=15) as response:
                assert "wasm-unsafe-eval" in response.headers["Content-Security-Policy"]
                page_etag = response.headers["ETag"]
            request = urllib.request.Request(base + "/wasm/chart.wasm",
                                             headers={"Accept-Encoding": "gzip"})
            with urllib.request.urlopen(request, timeout=15) as response:
                assert response.headers["Content-Type"] == "application/wasm"
                assert response.headers["Content-Encoding"] == "gzip"
                assert gzip.decompress(response.read()) == wasm.body
            request = urllib.request.Request(base + "/", headers={"If-None-Match": page_etag})
            with pytest.raises(urllib.error.HTTPError) as revalidated:
                urllib.request.urlopen(request, timeout=15)
            assert revalidated.value.code == 304
            assert revalidated.value.headers["ETag"] == page_etag
    finally:
        clear_asset_cache()


def test_chart_log_parser_and_axis_helpers_behave_on_real_metrics():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const viz = sandbox.window.Studio.trainingViz;
const parsed = viz.parseTrainingMetrics([
  "Tokenizer parameters: 10",
  "step 1/4 | total 3.5 | lr 0.001 | tok/s 120",
  "step 2/4 | total 2.5 | lr 0.001 | tok/s 130",
  "Generator trainable parameters: 20",
  "step 1/4 | total 1.75 | pos/s 90",
  "step 1/4 | total 1.75 | pos/s 90"
]);
console.log(JSON.stringify({ parsed, ticks: viz.niceTicks(0, 10), summary: viz.summarize({ latest: { metrics: { total: 1.75, lr: 0.001 }, throughput: 90, throughput_unit: "pos/s" }, best: 1.75 }) }));
"""
    result = node_script(script, WEB / "js/training-viz.js")
    assert result["parsed"]["points"] == [
        {"step": 1, "loss": 3.5, "stage": "tokenizer"}, {"step": 2, "loss": 2.5, "stage": "tokenizer"},
        {"step": 1, "loss": 1.75, "stage": "generator"},
    ]
    assert result["parsed"]["bestLoss"] == 1.75 and result["parsed"]["throughput"] == 90
    assert result["ticks"][0] == 0 and result["ticks"][-1] == 10
    assert result["summary"]["loss"] == "1.750" and result["summary"]["learningRate"] == "1.00e-3"


def test_editor_indent_keeps_the_document_intact():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.listeners = {};
    this.classList = { toggle() {} }; this.style = {}; this.textContent = "";
    this.value = ""; this.selectionStart = 0; this.selectionEnd = 0;
    this.scrollTop = 0; this.scrollLeft = 0; this.clientHeight = 0; this.readOnly = false;
  }
  append(...nodes) { this.children.push(...nodes.filter(node => node !== null && node !== undefined)); }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  setRangeText(text, start, end, mode) {
    this.value = this.value.slice(0, start) + text + this.value.slice(end);
    const caret = start + text.length;
    this.selectionStart = mode === "select" ? start : caret;
    this.selectionEnd = caret;
  }
  focus() {}
}
function h(tag, attributes, ...children) {
  const element = new Element(tag);
  Object.assign(element, attributes || {});
  element.append(...children);
  return element;
}
const Studio = { h };
const sandbox = { window: { Studio }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const host = new Element("div");
const editor = Studio.editor.create(host, { value: "one\ntwo\nthree" });
const input = editor.input;
function press(key, shiftKey) {
  for (const handler of input.listeners.keydown || []) {
    handler({ key, shiftKey, isComposing: false, ctrlKey: false, metaKey: false, preventDefault() {} });
  }
}
input.selectionStart = 0;
input.selectionEnd = 4;  // ends at the start of the second line
press("Tab", false);
const indented = editor.value;
press("Tab", true);
input.selectionStart = input.selectionEnd = "one\ntwo".length;
const word = editor.wordAtCursor();
input.selectionStart = 0;
input.selectionEnd = 4;
const selected = editor.wordAtCursor();
console.log(JSON.stringify({ indented, restored: editor.value, word, selected }));
"""
    result = node_script(script, WEB / "js/editor.js")
    assert result == {"indented": "    one\ntwo\nthree", "restored": "one\ntwo\nthree",
                      "word": "two", "selected": "one"}


def test_editor_line_index_stays_correct_across_incremental_edits():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.listeners = {};
    this.classList = { toggle() {} }; this.style = {}; this.textContent = "";
    this.value = ""; this.selectionStart = 0; this.selectionEnd = 0;
    this.scrollTop = 0; this.scrollLeft = 0; this.clientHeight = 0; this.readOnly = false;
  }
  append(...nodes) { this.children.push(...nodes.filter(node => node !== null && node !== undefined)); }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  setRangeText(text, start, end, mode) {
    this.value = this.value.slice(0, start) + text + this.value.slice(end);
    const caret = start + text.length;
    this.selectionStart = mode === "select" ? start : caret;
    this.selectionEnd = caret;
  }
  focus() {}
}
function h(tag, attributes, ...children) {
  const element = new Element(tag);
  Object.assign(element, attributes || {});
  element.append(...children);
  return element;
}
const Studio = { h };
const sandbox = { window: { Studio }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const editor = Studio.editor.create(new Element("div"), { value: "one\ntwo\nthree\nfour" });
const input = editor.input;
function edit(value) {
  input.value = value;
  for (const handler of input.listeners.input || []) handler({});
}
function lineOffset(line) {
  editor.gotoLine(line);
  return [input.selectionStart, editor.cursorLine()];
}
const results = {};
edit("one\ntwo!\nthree\nfour");
results.inline = lineOffset(4);
edit("one\ntwo!\nthr\nthree\nfour");
results.newline = lineOffset(5);
edit("one\ntwo!\nthree\nfour");
results.removeLine = lineOffset(4);
console.log(JSON.stringify(results));
"""
    result = node_script(script, WEB / "js/editor.js")
    assert result == {
        "inline": [15, 4],
        "newline": [19, 5],
        "removeLine": [15, 4],
    }


def test_editor_incremental_index_uses_beforeinput_and_falls_back_safely():
    script = r"""
const fs = require("fs"), vm = require("vm");
class TextNode { constructor(value) { this.textContent = value; this.isText = true; } }
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.listeners = {};
    this.classList = { toggle() {} }; this.style = {}; this.textContent = "";
    this.value = ""; this.selectionStart = 0; this.selectionEnd = 0;
    this.scrollTop = 0; this.scrollLeft = 0; this.clientHeight = 0; this.readOnly = false;
  }
  append(...nodes) { for (const node of nodes) { if (!node) continue; if (node.isFragment) this.append(...node.children); else this.children.push(node); } }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  setRangeText(text, start, end, mode) {
    this.value = this.value.slice(0, start) + text + this.value.slice(end);
    const caret = start + text.length;
    this.selectionStart = mode === "select" ? start : caret;
    this.selectionEnd = caret;
  }
  setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; }
  setAttribute() {}
  focus() {}
}
const document = { createElement: tag => new Element(tag), createTextNode: value => new TextNode(value),
  createDocumentFragment: () => { const fragment = new Element("#fragment"); fragment.isFragment = true; return fragment; } };
function h(tag, attributes, ...children) {
  const element = new Element(tag);
  Object.assign(element, attributes || {});
  element.append(...children);
  return element;
}
const Studio = { h };
const sandbox = { window: { Studio }, document, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const editor = Studio.editor.create(new Element("div"), {
  value: "alpha\nbeta\ngamma\ndelta", language: "Python",
});
const input = editor.input;
const fire = (name, event) => { for (const fn of input.listeners[name] || []) fn(event || {}); };
function verify() {
  const lines = editor.value.split("\n");
  const problems = [];
  let expected = 0;
  for (let line = 1; line <= lines.length; line += 1) {
    editor.gotoLine(line);
    if (input.selectionStart !== expected || editor.cursorLine() !== line) {
      problems.push([line, expected, input.selectionStart, editor.cursorLine()]);
    }
    expected += lines[line - 1].length + 1;
  }
  return problems;
}
function insertAt(index, text, type) {
  input.selectionStart = index;
  input.selectionEnd = index;
  fire("beforeinput", { inputType: type || "insertText" });
  input.setRangeText(text, index, index, "end");
  fire("input", { inputType: type || "insertText", data: text });
}
function replaceRange(start, end, text) {
  input.selectionStart = start;
  input.selectionEnd = end;
  fire("beforeinput", { inputType: "insertText" });
  input.setRangeText(text, start, end, "end");
  fire("input", { inputType: "insertText", data: text });
}
function backspace(caret) {
  input.selectionStart = caret;
  input.selectionEnd = caret;
  fire("beforeinput", { inputType: "deleteContentBackward" });
  input.setRangeText("", caret - 1, caret, "end");
  fire("input", { inputType: "deleteContentBackward" });
}
function forwardDelete(caret) {
  input.selectionStart = caret;
  input.selectionEnd = caret;
  fire("beforeinput", { inputType: "deleteContentForward" });
  input.setRangeText("", caret, caret + 1, "end");
  input.selectionStart = caret;
  input.selectionEnd = caret;
  fire("input", { inputType: "deleteContentForward" });
}
const results = {};
let text = editor.value;
insertAt(text.length, "!");
results.append = verify();
results.appendText = editor.value;
text = editor.value;
insertAt(text.indexOf("\n") + 1, "\n", "insertLineBreak");
results.newline = verify();
text = editor.value;
insertAt(text.indexOf("gamma") + 2, "X");
results.middle = verify();
const betaStart = editor.value.indexOf("beta");
replaceRange(betaStart, betaStart + 4, "BETA\nB");
results.replace = verify();
text = editor.value;
backspace(text.indexOf("gamma"));
results.backspace = verify();
text = editor.value;
forwardDelete(text.indexOf("delta"));
results.forward = verify();
// A stale beforeinput hint after a programmatic replacement must fall back.
const staleInput = editor.value;
input.selectionStart = 2;
input.selectionEnd = 2;
fire("beforeinput", { inputType: "insertText" });
input.value = "z".repeat(staleInput.length);
fire("input", { inputType: "insertText", data: "z" });
results.stale = verify();
// A plain input event with no hint (tests and scripts) uses the diff fallback.
editor.setValue("one\ntwo\nthree");
input.value = "one\ntwo!\nthr\nthree";
fire("input", {});
results.fallback = verify();
results.finalValue = editor.value;
console.log(JSON.stringify(results));
"""
    result = node_script(script, WEB / "js/editor.js")
    assert result == {
        "append": [],
        "appendText": "alpha\nbeta\ngamma\ndelta!",
        "newline": [],
        "middle": [],
        "replace": [],
        "backspace": [],
        "forward": [],
        "stale": [],
        "fallback": [],
        "finalValue": "one\ntwo!\nthr\nthree",
    }


def test_editor_bracket_matching_matches_reference_for_sparse_and_dense_text():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
const code = fs.readFileSync(process.argv[1], "utf8")
  .replace(/\}\)\(\);\s*$/, "  window.__matchBracket = matchBracket;\n})();");
vm.runInContext(code, sandbox);
const match = sandbox.window.__matchBracket;
const OPEN = { "(": ")", "[": "]", "{": "}" };
const CLOSE = { ")": "(", "]": "[", "}": "{" };
function reference(value, index, limit, forward, openChar, targetChar) {
  const openCode = openChar.charCodeAt(0);
  const targetCode = targetChar.charCodeAt(0);
  if (forward) {
    let depth = 0;
    for (let cursor = index; cursor <= limit; cursor += 1) {
      const code = value.charCodeAt(cursor);
      if (code === openCode) depth += 1;
      else if (code === targetCode) { depth -= 1; if (depth === 0) return cursor; }
    }
    return -1;
  }
  let depth = 0;
  for (let cursor = index; cursor >= limit; cursor -= 1) {
    const code = value.charCodeAt(cursor);
    if (code === openCode) depth += 1;
    else if (code === targetCode) { depth -= 1; if (depth === 0) return cursor; }
  }
  return -1;
}
function check(value) {
  for (let index = 0; index < value.length; index += 1) {
    const char = value[index];
    const limit = value.length - 1;
    if (OPEN[char]) {
      const got = match(value, index, limit, true, char, OPEN[char]);
      if (got !== reference(value, index, limit, true, char, OPEN[char])) return false;
    }
    if (CLOSE[char]) {
      const got = match(value, index, 0, false, char, CLOSE[char]);
      if (got !== reference(value, index, 0, false, char, CLOSE[char])) return false;
    }
  }
  return true;
}
let seed = 7;
function random() { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; }
let randomOk = true;
const alphabet = "()[]{}x ";
for (let round = 0; round < 300; round += 1) {
  let value = "";
  const length = 20 + Math.floor(random() * 60);
  for (let index = 0; index < length; index += 1) {
    if (random() < 0.12) value += "x".repeat(100 + Math.floor(random() * 250));
    value += alphabet[Math.floor(random() * alphabet.length)];
  }
  if (!check(value)) { randomOk = false; break; }
}
const sparse = "(" + "x".repeat(5000) + ")";
const nestedSparse = "(" + "x".repeat(300) + "(" + "x".repeat(300) + ")" + "x".repeat(300) + ")";
const dense = "(".repeat(300) + ")".repeat(300);
console.log(JSON.stringify({
  randomOk,
  nested: check("((a)(b))[{(x)}]" ),
  nestedSparse: check(nestedSparse),
  sparseForward: match(sparse, 0, sparse.length - 1, true, "(", ")"),
  sparseBackward: match(sparse, sparse.length - 1, 0, false, ")", "("),
  sparseLimit: match(sparse, 0, 100, true, "(", ")"),
  denseForward: match(dense, 0, dense.length - 1, true, "(", ")"),
  denseBackward: match(dense, dense.length - 1, 0, false, ")", "("),
  unmatched: match("(x", 0, 1, true, "(", ")"),
}));
"""
    result = node_script(script, WEB / "js/editor.js")
    assert result == {
        "randomOk": True,
        "nested": True,
        "nestedSparse": True,
        "sparseForward": 5001,
        "sparseBackward": 0,
        "sparseLimit": -1,
        "denseForward": 599,
        "denseBackward": 0,
        "unmatched": -1,
    }


def test_unlabelled_code_fences_are_classified_for_highlighting():
    source = (WEB / "js/markdown.js").read_text(encoding="utf-8")
    assert "Studio.agentOutput.guessLanguage(source)" in source
    assert 'classList.add("code-diff")' in source


def test_agent_output_detects_diffs_json_and_languages():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const out = sandbox.window.Studio.agentOutput;
const diff = "--- a/src/app.py\n+++ b/src/app.py\n@@ -1,2 +1,2 @@\n-def run():\n+def go():\n     pass\n";
const tricky = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n--- old\n+++ new\n keep\n";
const multi = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n--- old\n+++ new\n keep\n--- a/y\n+++ b/y\n@@ -1 +1 @@\n-old\n+new\n";
const classified = out.classify(diff, { path: "src/app.py" });
console.log(JSON.stringify({
  diff: out.isDiff(diff),
  stats: out.diffStats(diff),
  trickyStats: out.diffStats(tricky),
  multiStats: out.diffStats(multi),
  classified: [classified.kind, classified.language],
  jsonPath: out.classify('{"ok": true}', { path: "src/app.py" }).language,
  pythonPath: out.languageFor("src/app.py", "", "def go():\n    pass"),
  json: out.languageFor("", "", '{"ok": true}'),
  shell: out.languageFor("", "", "#!/usr/bin/env bash\necho hi"),
  prose: out.languageFor("", "", "A plain result without code."),
}));
"""
    result = node_script(script, WEB / "js/highlight.js", WEB / "js/agent-output.js")
    assert result == {
        "diff": True,
        "stats": {"added": 1, "removed": 1},
        "trickyStats": {"added": 1, "removed": 1},
        "multiStats": {"added": 2, "removed": 2},
        "classified": ["diff", "diff"],
        "jsonPath": "json",
        "pythonPath": "python",
        "json": "json",
        "shell": "shell",
        "prose": "text",
    }


def test_agent_output_removes_marked_and_partial_dsml():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const out = sandbox.window.Studio.agentOutput;
const single = 'Plan.\n<|DSML|function_calls><|DSML|invoke name="file.read">'
  + '<|DSML|parameter name="path">a.py</|DSML|parameter>'
  + '</|DSML|invoke></|DSML|function_calls>\nDone.';
const custom = 'Plan.\n<｜｜DSML｜｜ custom_thing>secret</｜｜DSML｜｜ custom_thing>\nDone.';
console.log(JSON.stringify({
  single: out.reasoningText(single),
  custom: out.reasoningText(custom),
  unclosed: out.reasoningText('Plan.\n<|DSML|tool_calls>\n{"tool":"file.read"}'),
  partial: out.reasoningText("Working <|DSML|inv"),
  closer: out.reasoningText("Plan.</｜｜DSML｜｜>\nDone."),
  math: out.reasoningText("If a < b and c > d, keep this."),
  html: out.reasoningText('<div class="x">hello</div>'),
}));
"""
    result = node_script(script, WEB / "js/agent-output.js")
    assert "DSML" not in result["single"] and "file.read" not in result["single"]
    assert "Plan." in result["single"] and "Done." in result["single"]
    assert "secret" not in result["custom"] and "DSML" not in result["custom"]
    assert result["unclosed"] == "Plan."
    assert result["partial"] == "Working"
    assert result["closer"] == "Plan.\nDone."
    assert result["math"] == "If a < b and c > d, keep this."
    assert result["html"] == '<div class="x">hello</div>'


def test_agent_output_keeps_adjacent_context_rows_in_diffs():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const out = sandbox.window.Studio.agentOutput;
const rows = out.diffRows("--- a/x\n+++ b/x\n@@ -10,3 +10,3 @@\n keep before\n-old\n+new\n keep after\n");
console.log(JSON.stringify({
  kinds: rows.map(row => row.kind),
  context: rows.filter(row => row.kind === "context").map(row => [row.old, row.new, row.text]),
  removed: rows.find(row => row.kind === "del"),
  added: rows.find(row => row.kind === "add"),
}));
"""
    result = node_script(script, WEB / "js/highlight.js", WEB / "js/agent-output.js")
    assert result["kinds"] == ["meta", "meta", "hunk", "context", "del", "add", "context"]
    assert result["context"] == [[10, 10, "keep before"], [12, 12, "keep after"]]
    assert result["removed"]["old"] == 11 and result["removed"]["text"] == "old"
    assert result["added"]["new"] == 11 and result["added"]["text"] == "new"


def test_agent_output_hides_tool_markup_from_reasoning():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const out = sandbox.window.Studio.agentOutput;
const block = '<｜｜DSML｜｜ invoke name="file.read">'
  + '<｜｜DSML｜｜ parameter name="path" string="true">a.py</｜｜DSML｜｜ parameter>'
  + '</｜｜DSML｜｜ invoke>';
const v31 = '<｜tool\u2581calls\u2581begin｜><｜tool\u2581call\u2581begin｜>'
  + 'file.read<｜tool\u2581sep｜>{"path":"a.py"}'
  + '<｜tool\u2581call\u2581end｜><｜tool\u2581calls\u2581end｜>';
console.log(JSON.stringify({
  prose: out.reasoningText("Plan first.\n" + block + "\nThen act."),
  only: out.reasoningText(block),
  marker: out.reasoningText("Check ｜｜DSML｜｜ the parser."),
  ordinary: out.reasoningText('<div class="x">hello</div>'),
  tokens: out.reasoningText("<|im_start|>user<|im_end|><|endoftext|>"),
  v31: out.reasoningText("Think.\n" + v31 + "\nDone."),
  partial: out.reasoningText("Working <｜｜DSML"),
  fenced: out.reasoningText("Plan.\n```xml\n" + block + "\n```\n"
    + "Inline `<invoke name=\"file.read\">` is still a tag.\n"
    + "```python\nprint('hello')\nif a < b: calls.append(a)\n```\n"
    + "<thinking>Check the parser.</thinking>\n" + block + "\nDone."),
}));
"""
    result = node_script(script, WEB / "js/agent-output.js")
    assert "Plan first." in result["prose"] and "Then act." in result["prose"]
    assert "DSML" not in result["prose"] and "invoke" not in result["prose"]
    assert result["only"] == ""
    assert result["marker"] == "Check the parser."
    assert result["ordinary"] == '<div class="x">hello</div>'
    assert result["tokens"] == "<|im_start|>user<|im_end|><|endoftext|>"
    assert "Think." in result["v31"] and "Done." in result["v31"]
    assert "calls" not in result["v31"] and "file.read" not in result["v31"]
    assert result["partial"] == "Working"
    assert "DSML" not in result["fenced"] and "invoke" not in result["fenced"]
    assert "<thinking>Check the parser.</thinking>" in result["fenced"]
    assert "print('hello')" in result["fenced"]
    assert "if a < b: calls.append(a)" in result["fenced"]


def test_highlight_tokenizer_covers_popular_languages_and_keeps_state():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const h = sandbox.window.Studio.highlight;
const kinds = (text, language, state) => h.scanLine(text, state || null, language).tokens
  .map(token => text.slice(token.start, token.end) + ":" + token.type);
const inside = h.scanLine("still a comment", h.scanLine("/* open", null, "javascript").state, "javascript");
const openedFence = h.scanLine("```js", null, "markdown");
const fenced = h.scanLine("const x = 1;", openedFence.state, "markdown");
console.log(JSON.stringify({
  js: kinds("const answer = 42; // yes", "javascript"),
  py: kinds("def run(value):", "python"),
  html: kinds('<a href="/x">link</a>', "markup"),
  heading: h.scanLine("## Title", null, "markdown").tokens.map(token => token.type),
  css: kinds(".card { color: #fff; }", "css"),
  sql: kinds("SELECT * FROM users", "sql"),
  toml: kinds('name = "mariana"', "toml"),
  fence: { kind: openedFence.state.kind, marker: openedFence.state.marker, language: openedFence.state.language },
  fenceBody: fenced.tokens.map(token => "const x = 1;".slice(token.start, token.end) + ":" + token.type),
  comment: inside.tokens.map(token => token.type),
  resolve: [
    h.resolve("Python"), h.resolve("C++"), h.resolve("Unknown", "src/main.rs"),
    h.resolve("", "Dockerfile"), h.resolve("Plain text", "src/main.py"),
    h.resolve("JSON with Comments"), h.resolve("TypeScript", "x.tsx"),
    h.resolve("SystemVerilog"), h.resolve("CUDA"), h.resolve("GLSL")
  ]
}));
"""
    result = node_script(script, WEB / "js/highlight.js")
    assert "const:keyword" in result["js"] and "42:number" in result["js"] and "// yes:comment" in result["js"]
    assert "def:keyword" in result["py"] and "run:function" in result["py"]
    assert "a:tag" in result["html"] and "href:attr" in result["html"] and '"/x":string' in result["html"]
    assert result["heading"] == ["heading"]
    assert "color:property" in result["css"] and "#fff:constant" in result["css"]
    assert "SELECT:keyword" in result["sql"] and "FROM:keyword" in result["sql"]
    assert "name:property" in result["toml"] and '"mariana":string' in result["toml"]
    assert result["fence"] == {"kind": "fence", "marker": "```", "language": "javascript"}
    assert "const:keyword" in result["fenceBody"] and "1:number" in result["fenceBody"]
    assert result["comment"] == ["comment"]
    assert result["resolve"] == [
        "python", "cpp", "rust", "dockerfile", "text", "jsonc", "typescript", "verilog", "cpp", "glsl",
    ]


def test_highlight_resolves_geospatial_and_mermaid_languages():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const h = sandbox.window.Studio.highlight;
console.log(JSON.stringify([
  h.resolve("KML", "map.kml"), h.resolve("", "route.gpx"),
  h.resolve("GeoJSON", "places.geojson"), h.resolve("", "data.jsonl"),
  h.resolve("Mermaid", "flow.mmd"), h.resolve("", "chart.mermaid")
]));
"""
    result = node_script(script, WEB / "js/highlight.js")
    assert result == ["markup", "markup", "json", "json", "mermaid", "mermaid"]


def test_diagrams_parse_and_lay_out_flowcharts_sequences_and_pies():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) { this.tagName = tag; this.attrs = {}; this.children = []; this.textContent = ""; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  append(...children) { this.children.push(...children); }
}
const sandbox = {
  window: { Studio: {} },
  document: { createElementNS(namespace, tag) { return new Element(tag); } },
  console,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const diagrams = sandbox.window.Studio.diagrams;
const flow = diagrams.parse("flowchart LR\n  A[Start] --> B{Ready?}\n  B -->|yes| C[Done]\n  B -.-> D[Retry]");
const flowLayout = diagrams.layoutFlowchart(flow);
const sequence = diagrams.parse("sequenceDiagram\n  participant A as Alice\n  participant B as Bob\n  A->>B: Hello\n  B-->>A: Hi\n  Note over A,B: Sync");
const sequenceLayout = diagrams.layoutSequence(sequence);
const pie = diagrams.parse("pie title Traffic\n  \"Direct\" : 60\n  \"Search\" : 40");
const pieLayout = diagrams.layoutPie(pie);
console.log(JSON.stringify({
  nodes: [...flow.nodes.keys()],
  labels: [...flow.nodes.values()].map(node => node.label),
  edges: flow.edges.map(edge => [edge.from, edge.to, edge.label]),
  ranks: flowLayout.nodes.map(node => [node.id, node.rank]),
  horizontal: !flowLayout.vertical && flowLayout.nodes[0].x < flowLayout.nodes[1].x,
  participants: sequence.participants.map(item => item.label),
  messages: sequenceLayout.messages.map(item => [item.from, item.to, item.text]),
  notes: sequenceLayout.notes.map(item => item.text),
  pieTitle: pieLayout.title,
  pieTotal: pieLayout.total,
  rendered: [
    diagrams.render("flowchart TD\n A-->B").tagName,
    diagrams.render("sequenceDiagram\n A->>B: Hi").tagName,
    diagrams.render("pie title X\n \"A\" : 1").tagName,
  ],
  unsupported: diagrams.parse("notADiagram\n  A --> B"),
  classDiagram: diagrams.parse("classDiagram\n  A <|-- B")
}));
"""
    result = node_script(script, WEB / "js/diagrams.js")
    assert result["nodes"] == ["A", "B", "C", "D"]
    assert result["labels"] == ["Start", "Ready?", "Done", "Retry"]
    assert result["edges"] == [["A", "B", ""], ["B", "C", "yes"], ["B", "D", ""]]
    assert result["ranks"] == [["A", 0], ["B", 1], ["C", 2], ["D", 2]]
    assert result["horizontal"] is True
    assert result["participants"] == ["Alice", "Bob"]
    assert result["messages"] == [["A", "B", "Hello"], ["B", "A", "Hi"]]
    assert result["notes"] == ["Sync"]
    assert result["pieTitle"] == "Traffic" and result["pieTotal"] == 100
    assert result["rendered"] == ["svg", "svg", "svg"]
    assert result["unsupported"] is None
    assert result["classDiagram"]["type"] == "class"
    relation = result["classDiagram"]["relationships"][0]
    assert (relation["from"], relation["to"], relation["arrow"]) == ("A", "B", "<|--")
    assert relation["line"] == 2


def test_diagrams_support_common_types_with_source_mapping():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) { this.tagName = tag; this.attrs = {}; this.children = []; this.textContent = ""; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  append(...children) { this.children.push(...children); }
}
const sandbox = {
  window: { Studio: {} },
  document: { createElementNS(namespace, tag) { return new Element(tag); } },
  console,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const diagrams = sandbox.window.Studio.diagrams;
const samples = {
  classDiagram: "classDiagram\n class Animal {\n  +String name\n  +eat()\n }\n Animal <|-- Dog : inherits\n Dog : +bark()",
  stateDiagram: "stateDiagram-v2\n [*] --> Idle\n Idle --> Running : start\n Running --> [*]",
  erDiagram: "erDiagram\n CUSTOMER {\n  string name PK\n }\n ORDER {\n  int id PK\n }\n CUSTOMER ||--o{ ORDER : places",
  gantt: "gantt\n title Plan\n section Build\n Task A :a1, 2024-01-01, 5d\n Task B :after a1, 3d",
  journey: "journey\n title Path\n section Sign in\n Log in: 4: User",
  mindmap: "mindmap\n root((App))\n  Branch A\n   Leaf 1",
  timeline: "timeline\n title History\n 2020 : Alpha : Beta",
  gitGraph: "gitGraph\n commit id:\"a\"\n branch dev\n commit id:\"b\"\n checkout main\n merge dev",
  quadrantChart: "quadrantChart\n title Reach\n x-axis Low --> High\n y-axis Low --> High\n Quadrant: [0.8, 0.7]",
  xychart: "xychart-beta\n title Sales\n x-axis [Jan, Feb, Mar]\n y-axis \"Revenue\" 0 --> 100\n bar [30, 60, 90]\n line [20, 50, 80]",
};
function attrsOf(element, out) {
  if (element && element.attrs && element.attrs["data-diagram-line"]) out.push(element.attrs);
  for (const child of (element && element.children) || []) attrsOf(child, out);
  return out;
}
const result = {};
for (const [name, source] of Object.entries(samples)) {
  const model = diagrams.parse(source);
  const rendered = diagrams.render(source);
  const mapped = attrsOf(rendered, []);
  result[name] = {
    type: model && model.type,
    tag: rendered && rendered.tagName,
    lines: mapped.length,
    kinds: [...new Set(mapped.map(item => item["data-diagram-kind"]))],
    classes: model && model.classes ? [...model.classes.keys()] : [],
    entities: model && model.entities ? [...model.entities.keys()] : [],
    commits: model && model.commits ? model.commits.length : 0,
    tasks: model && model.tasks ? model.tasks.length : 0,
    points: model && model.points ? model.points.length : 0,
    series: model && model.series ? model.series.length : 0,
  };
}
const flow = diagrams.parse("flowchart LR\n A[Start] --> B[End]");
const sequence = diagrams.parse("sequenceDiagram\n A->>B: Hi\n loop Retry\n B-->>A: Ok\n end");
console.log(JSON.stringify({ result, flowLines: [...flow.nodes.values()].map(node => node.line),
  edgeLine: flow.edges[0].line, blocks: sequence.blocks.length }));
"""
    result = node_script(script, WEB / "js/diagrams.js")
    types = {name: item["type"] for name, item in result["result"].items()}
    assert types == {
        "classDiagram": "class", "stateDiagram": "state", "erDiagram": "er",
        "gantt": "gantt", "journey": "journey", "mindmap": "mindmap",
        "timeline": "timeline", "gitGraph": "gitGraph",
        "quadrantChart": "quadrant", "xychart": "xy",
    }
    for name, item in result["result"].items():
        assert item["tag"] == "svg", name
        assert item["lines"] > 0, name
    assert "class" in result["result"]["classDiagram"]["kinds"]
    assert "relationship" in result["result"]["classDiagram"]["kinds"]
    assert result["result"]["classDiagram"]["classes"] == ["Animal", "Dog"]
    assert result["result"]["erDiagram"]["entities"] == ["CUSTOMER", "ORDER"]
    assert result["result"]["gantt"]["tasks"] == 2
    assert result["result"]["gitGraph"]["commits"] == 3
    assert result["result"]["quadrantChart"]["points"] == 1
    assert result["result"]["xychart"]["series"] == 2
    assert result["flowLines"] == [2, 2] and result["edgeLine"] == 2
    assert result["blocks"] == 1


def test_document_frontend_helpers_patch_selections_and_format_text():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const docs = sandbox.window.Studio.documents;
const model = {
  format: "docx", kind: "document", editable: true, blocks: [
    { id: "b0", type: "heading", level: 1, text: "Title" },
    { id: "b1", type: "paragraph", text: "Hello world" },
    { id: "b2", type: "list_item", level: 1, text: "Item" },
    { id: "b3", type: "table", rows: [["A", "B"], ["C", "D"]], header_row: true },
    { id: "b4", type: "sheet", name: "Sheet1", rows: [["1", "2"]] },
  ],
};
const patchedText = docs.patchDocument(model, { kind: "text", block_id: "b1", start: 6, end: 11 }, "there");
const patchedCells = docs.patchDocument(model, { kind: "cells", block_id: "b3", range: { row_start: 1, row_end: 1, col_start: 0, col_end: 1 } }, "X\tY");
console.log(JSON.stringify({
  plain: docs.plainText(model),
  text: patchedText.blocks[1].text,
  cells: patchedCells.blocks[3].rows[1],
  original: model.blocks[1].text,
  cleanText: docs.cleanSelection({ kind: "text", block_id: "b1", text: "Hello", start: 0, end: 5, block: { big: true } }),
  cleanCells: docs.cleanSelection({ kind: "cells", block_id: "b3", range: { row_start: 0, row_end: 0, col_start: 0, col_end: 1 } }),
  cleanMermaid: docs.cleanSelection({ kind: "mermaid", whole: false, line_start: 2, line_end: 2, label: "B", element_kind: "node", element_id: "B" }),
  summary: docs.selectionSummary({ kind: "cells", range: { row_start: 0, row_end: 1, col_start: 0, col_end: 1 } }),
  format: docs.formatLabel("pdf"), column: docs.columnName(27),
}));
"""
    result = node_script(script, WEB / "js/documents.js")
    assert "# Title" in result["plain"] and "- Item" in result["plain"]
    assert "A\tB" in result["plain"]
    assert result["text"] == "Hello there" and result["original"] == "Hello world"
    assert result["cells"] == ["X", "Y"]
    assert result["cleanText"] == {"kind": "text", "block_id": "b1", "text": "Hello", "start": 0, "end": 5}
    assert result["cleanCells"]["range"]["col_end"] == 1
    assert result["cleanMermaid"]["line_start"] == 2 and result["cleanMermaid"]["whole"] is False
    assert result["summary"] == "Cells A1:B2"
    assert result["format"] == "PDF" and result["column"] == "AB"


def test_document_and_mermaid_viewers_are_wired_into_ide():
    page = render_index()
    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert scripts.index("/js/diagrams.js") < scripts.index("/js/documents.js")
    assert scripts.index("/js/documents.js") < scripts.index("/js/views/ide.js")
    assert '<link rel="stylesheet" href="/css/documents.css">' in page
    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "Studio.documents.create", "documentViewerFor", "mermaidViewerFor",
        "/api/documents/edit", "/api/ide/workspaces/${encodeURIComponent(project.id)}/document",
        "Mark an area to edit with AI", "defaultView", 'tab.render === "document"',
    ):
        assert marker in ide, marker
    css = (WEB / "css/documents.css").read_text(encoding="utf-8")
    for marker in (".doc-viewer", ".doc-page", ".doc-slide", ".doc-sheet", ".doc-edit-bar",
                   ".doc-mermaid-diagram", ".diagram-selected", ".doc-cell.selected-cell"):
        assert marker in css, marker


def test_editor_autopairs_toggles_comments_and_opens_context_menu():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.listeners = {};
    this.classList = { toggle() {} }; this.style = {}; this.textContent = "";
    this.value = ""; this.selectionStart = 0; this.selectionEnd = 0;
    this.scrollTop = 0; this.scrollLeft = 0; this.clientHeight = 0; this.clientWidth = 0;
    this.readOnly = false;
  }
  append(...nodes) { this.children.push(...nodes.filter(node => node !== null && node !== undefined)); }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  setRangeText(text, start, end, mode) {
    this.value = this.value.slice(0, start) + text + this.value.slice(end);
    const caret = start + text.length;
    this.selectionStart = mode === "select" ? start : caret;
    this.selectionEnd = mode === "select" ? start + text.length : caret;
  }
  setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; }
  setAttribute(name, value) { this[name] = value; }
  focus() {}
}
function h(tag, attributes, ...children) {
  const element = new Element(tag);
  Object.assign(element, attributes || {});
  element.append(...children);
  return element;
}
const Studio = { h };
const sandbox = { window: { Studio }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const host = new Element("div");
const editor = Studio.editor.create(host, { value: "", language: "Python" });
const input = editor.input;
function press(key, extra) {
  for (const handler of input.listeners.keydown || []) {
    handler({ key, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false,
      isComposing: false, preventDefault() {}, stopPropagation() {}, ...(extra || {}) });
  }
}
press("(");
const paired = [editor.value, input.selectionStart];
press(")");
const skipped = [editor.value, input.selectionStart];
input.selectionStart = 1;
input.selectionEnd = 1;
press("Backspace");
const removed = editor.value;
editor.setValue("word");
input.selectionStart = 0;
input.selectionEnd = 4;
press("(");
const wrapped = [editor.value, input.selectionStart, input.selectionEnd];
editor.setValue("x = 1");
input.selectionStart = 0;
input.selectionEnd = 5;
press("/", { ctrlKey: true });
const commented = editor.value;
press("/", { ctrlKey: true });
const uncommented = editor.value;
let labels = [];
Studio.overlay = { menu(anchor, items) { labels = items.filter(item => item && item.label).map(item => item.label); } };
for (const handler of input.listeners.contextmenu || []) handler({ clientX: 10, clientY: 20, preventDefault() {} });
console.log(JSON.stringify({
  paired, skipped, removed, wrapped, commented, uncommented, labels,
  matches: Studio.editor.findMatches("Alpha beta ALPHA", "alpha", {}).matches.length,
  sensitive: Studio.editor.findMatches("Alpha beta ALPHA", "Alpha", { caseSensitive: true }).matches.length,
  insensitive: Studio.editor.findMatches("Alpha beta ALPHA", "Alpha", {}).matches.length,
  regex: Studio.editor.findMatches("a1 b2", "a\\d", { regex: true }).matches.map(match => match.text),
  detect: [Studio.editor.detectIndent("  a\n  b"), Studio.editor.detectIndent("\ta\n\tb")],
}));
"""
    result = node_script(script, WEB / "js/highlight.js", WEB / "js/editor.js")
    assert result["paired"] == ["()", 1]
    assert result["skipped"] == ["()", 2]
    assert result["removed"] == ""
    assert result["wrapped"] == ["(word)", 1, 5]
    assert result["commented"] == "# x = 1"
    assert result["uncommented"] == "x = 1"
    assert {"Find", "Replace", "Go to line", "Toggle comment", "Change language mode"} <= set(result["labels"])
    assert result["matches"] == 2
    assert result["sensitive"] == 1
    assert result["insensitive"] == 2
    assert result["regex"] == ["a1"]
    assert result["detect"] == [
        {"mode": "spaces", "size": 2}, {"mode": "tab", "size": 4},
    ]


def test_editor_paints_syntax_and_bracket_decorations():
    script = r"""
const fs = require("fs"), vm = require("vm");
class TextNode { constructor(value) { this.textContent = value; this.isText = true; } }
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.listeners = {};
    this.classList = { toggle() {} }; this.style = {}; this.textContent = "";
    this.value = ""; this.selectionStart = 0; this.selectionEnd = 0;
    this.scrollTop = 0; this.scrollLeft = 0; this.clientHeight = 400; this.clientWidth = 800;
    this.readOnly = false; this.className = "";
  }
  append(...nodes) {
    for (const node of nodes) {
      if (node === null || node === undefined) continue;
      if (node.isFragment) this.append(...node.children);
      else this.children.push(node);
    }
  }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  setRangeText(text, start, end, mode) {
    this.value = this.value.slice(0, start) + text + this.value.slice(end);
    const caret = start + text.length;
    this.selectionStart = mode === "select" ? start : caret;
    this.selectionEnd = caret;
  }
  setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; }
  setAttribute(name, value) { this[name] = value; }
  focus() {}
}
const document = {
  createElement: tag => new Element(tag),
  createTextNode: value => new TextNode(value),
  createDocumentFragment: () => { const fragment = new Element("#fragment"); fragment.isFragment = true; return fragment; },
};
function h(tag, attributes, ...children) {
  const element = new Element(tag);
  Object.assign(element, attributes || {});
  element.append(...children);
  return element;
}
const Studio = { h };
const sandbox = { window: { Studio }, document, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const host = new Element("div");
const editor = Studio.editor.create(host, { value: "def run(value):\n    return [1]\n", language: "Python" });
const input = editor.input;
input.selectionStart = input.selectionEnd = "def run(value):\n    return [".length;
for (const handler of input.listeners.keyup || []) handler({ key: "ArrowRight" });
function classes(node, found) {
  if (node.isText) return found;
  if (node.className) for (const name of node.className.split(/\s+/)) if (name) found.push(name);
  for (const child of node.children || []) classes(child, found);
  return found;
}
const found = classes(host, []);
console.log(JSON.stringify({
  keyword: found.includes("tok-keyword"),
  function: found.includes("tok-function"),
  number: found.includes("tok-number"),
  brackets: found.filter(name => name === "bracket-match").length,
}));
"""
    result = node_script(script, WEB / "js/highlight.js", WEB / "js/editor.js")
    assert result == {"keyword": True, "function": True, "number": True, "brackets": 2}


def test_editor_paints_inline_review_rows_and_word_spans():
    script = r"""
const fs = require("fs"), vm = require("vm");
class TextNode { constructor(value) { this.textContent = value; this.isText = true; } }
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.listeners = {};
    this.classList = { toggle() {} }; this.style = {}; this.textContent = "";
    this.value = ""; this.selectionStart = 0; this.selectionEnd = 0;
    this.scrollTop = 0; this.scrollLeft = 0; this.clientHeight = 400; this.clientWidth = 800;
    this.readOnly = false; this.className = "";
  }
  append(...nodes) {
    for (const node of nodes) {
      if (node === null || node === undefined) continue;
      if (node.isFragment) this.append(...node.children);
      else this.children.push(node);
    }
  }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
  setAttribute(name, value) { this[name] = value; }
  focus() {}
}
const document = {
  createElement: tag => new Element(tag),
  createTextNode: value => new TextNode(value),
  createDocumentFragment: () => { const fragment = new Element("#fragment"); fragment.isFragment = true; return fragment; },
};
function h(tag, attributes, ...children) {
  const element = new Element(tag);
  Object.assign(element, attributes || {});
  element.append(...children);
  return element;
}
const Studio = { h };
const sandbox = { window: { Studio }, document, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const host = new Element("div");
const editor = Studio.editor.create(host, { value: "alpha\nbeta\ngamma\ndelta\n", language: "Plain text" });
editor.setReview([2, 4], [3], { word_spans: [{ line: 2, start: 0, end: 4 }] });
function classes(node, found) {
  if (node.isText) return found;
  for (const name of String(node.className || node.class || "").split(/\s+/)) {
    if (name) found.push(name);
  }
  for (const child of node.children || []) classes(child, found);
  return found;
}
function rows(node, found) {
  if (node.isText) return found;
  const names = String(node.className || node.class || "").split(/\s+/);
  if (names.includes("code-review-row")) found.push(names);
  for (const child of node.children || []) rows(child, found);
  return found;
}
const painted = classes(host, []);
const rowList = rows(host, []);
editor.clearReview();
const cleared = classes(host, []);
editor.setReview([1], []);
const legacy = classes(host, []);
console.log(JSON.stringify({
  addRows: rowList.filter(names => names.includes("review-add")).length,
  delRows: rowList.filter(names => names.includes("review-del")).length,
  word: painted.includes("review-word-add"),
  layers: painted.includes("code-review") && painted.includes("code-gutter-review"),
  cleared: !cleared.some(name => name.startsWith("review-")),
  legacy: legacy.includes("review-add"),
}));
"""
    result = node_script(script, WEB / "js/editor.js")
    assert result == {
        "addRows": 2, "delRows": 1, "word": True, "layers": True,
        "cleared": True, "legacy": True,
    }


def test_ide_inline_review_uses_row_and_word_backgrounds_without_diff_markers():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "word_spans: file.word_spans" in source
    assert "diff-marker" not in source
    editor = (WEB / "js/editor.js").read_text(encoding="utf-8")
    for marker in ("code-review-row", "code-gutter-review-row", "review-word-add",
                   "review-mod", "function renderReview"):
        assert marker in editor, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".code-review-row.review-add", ".code-review-row.review-del",
                   ".code-gutter-review-row", ".review-word-add",
                   ".diff-line.add", ".diff-line.del"):
        assert marker in css, marker
    assert ".diff-marker" not in css
    tokens = (WEB / "css/tokens.css").read_text(encoding="utf-8")
    for marker in ("--editor-diff-added:", "--editor-diff-deleted:"):
        assert marker in tokens, marker


def test_editor_round_trips_crlf_line_endings():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const editor = sandbox.window.Studio.editor;
console.log(JSON.stringify({
  crlf: editor.detectEol("a\r\nb\r\n"),
  lf: editor.detectEol("a\nb\n"),
  mixed: editor.detectEol("a\r\nb\n"),
  encoded: editor.encodeEol("a\nb\n", "\r\n"),
  encodedLf: editor.encodeEol("a\nb\n", "\n")
}));
"""
    result = node_script(script, WEB / "js/editor.js")
    assert result == {
        "crlf": "\r\n", "lf": "\n", "mixed": "\n",
        "encoded": "a\r\nb\r\n", "encodedLf": "a\nb\n",
    }


def test_form_values_are_typed_for_shared_controls():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const form = sandbox.window.Studio.form;
console.log(JSON.stringify({
  number: form.value({ type: "number", value: "12.5" }),
  blank: form.value({ type: "number", value: "" }),
  checked: form.value({ type: "checkbox", checked: true }),
  text: form.value({ type: "text", value: "hello" })
}));
"""
    result = node_script(script, WEB / "js/form.js")
    assert result == {"number": 12.5, "blank": 0, "checked": True, "text": "hello"}


def test_ide_can_hide_recent_projects_without_deleting_them():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "ide-hidden-workspaces" in source
    assert "Manage recent projects" in source
    assert "function openProjectManager" in source
    assert "hiddenProjects" in source


def test_symbol_outline_indexes_declarations_by_language():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const symbols = sandbox.window.Studio.symbols;
const strip = items => items.map(item => [item.name, item.kind, item.line, item.depth]);
console.log(JSON.stringify({
  python: strip(symbols.extract("import os\n\nclass Widget:\n    def render(self):\n        pass\n\ndef main():\n    pass\n", "Python", "a.py")),
  pythonAsync: strip(symbols.extract("async def fetch():\n    pass\n", "Python", "a.py")),
  pythonTab: strip(symbols.extract("def\twork():\n    pass\n", "Python", "a.py")),
  javascript: strip(symbols.extract("export function load() {}\nconst save = (value) => value;\nclass Store {}\n", "JavaScript", "a.js")),
  markdown: strip(symbols.extract("# Title\n\n```\n# not a heading\n```\n## Part\n", "Markdown", "a.md")),
  markup: strip(symbols.extract("<h1>Hello</h1>\n<section id=\"main\">\n</section>\n", "HTML", "a.html")),
  unknown: strip(symbols.extract("value = 1\n", "Text", "a.txt")),
  families: [symbols.familyFor("", "README.md"), symbols.familyFor("TypeScript", "a.ts"), symbols.familyFor("Rust", "a.rs")]
}));
"""
    result = node_script(script, WEB / "js/symbols.js")
    assert result["python"] == [
        ["Widget", "class", 3, 0], ["render", "function", 4, 1], ["main", "function", 7, 0],
    ]
    assert result["pythonAsync"] == [["fetch", "function", 1, 0]]
    assert result["pythonTab"] == [["work", "function", 1, 0]]
    assert result["javascript"] == [
        ["load", "function", 1, 0], ["save", "function", 2, 0], ["Store", "class", 3, 0],
    ]
    assert result["markdown"] == [["Title", "heading", 1, 0], ["Part", "heading", 6, 1]]
    assert result["markup"] == [["Hello", "heading", 1, 0], ["section#main", "tag", 2, 0]]
    assert result["unknown"] == []
    assert result["families"] == ["markdown", "javascript", "rust"]


def test_ide_navigation_affordances_are_wired():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for name in ("renderBreadcrumbs", "openTabsMenu", "reopenClosedTab", "recentPaths",
                 "registerPaletteCommands", "applyEditorFont", "insertEditorSelection", "showIdeShortcuts",
                 "renderOutline", "openSymbolPicker", "gotoSymbol"):
        assert f"function {name}" in source, f"{name} not found"
    assert "Studio.palette.add" in source
    page = (WEB / "views/ide.html").read_text(encoding="utf-8")
    for dom_id in ("ide-breadcrumbs", "ide-status-position", "ide-use-selection",
                   "ide-outline-panel", "ide-outline", "ide-outline-filter"):
        assert f'id="{dom_id}"' in page, f"{dom_id} missing"
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert ".ide-breadcrumbs" in css and "--code-font-size" in css and ".ide-shortcut-row" in css
    assert ".ide-outline-row" in css and ".ide-outline-kind" in css
    editor = (WEB / "js/editor.js").read_text(encoding="utf-8")
    assert "refreshMetrics" in editor


def test_ide_exposes_source_render_hex_and_metadata_views():
    page = render_index()
    assert 'id="ide-view-bar"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "previewUrl", "defaultView", "mountPreview", "renderPreview", "syntaxPre",
        "openFileInfo", "ide-preview", "ide-hex", "ide-csv",
    ):
        assert marker in source, marker
    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert scripts.index("/js/markdown.js") < scripts.index("/js/diagrams.js") < scripts.index("/js/views/ide.js")


def test_ide_context_ring_skills_editor_and_swarm_cards():
    page = render_index()
    assert page.count('id="ide-budget-track"') == 1
    assert 'id="ide-budget-track" class="ide-budget-track" aria-hidden="true"' in page
    assert 'aria-describedby="ide-budget-text"' in page
    assert 'class="ide-budget-ring"' in page and '<circle id="ide-budget-fill"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "BUDGET_RING", "stroke-dashoffset", "openSkillEditor", "removeSkill",
        "context_consolidated", "Consolidate now", "renderSwarmEntry",
        "swarm_agent_start", "swarm_agent_end",
    ):
        assert marker in source, marker
    assert "function useSkill" not in source
    assert 'button("Use"' not in source
    assert "available to the agent automatically" in source
    # A reused skills modal reloads its list instead of showing stale entries.
    assert "if (typeof view.reload === \"function\") view.reload();" in source
    assert "view.reload = reload;" in source
    # Selecting a profile applies its model/effort/fast/autonomous defaults.
    assert "profile.autonomous !== undefined" in source
    assert "project.fast = Boolean(profile.fast);" in source
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert ".ide-budget-ring" in css and ".ide-swarm-agent" in css


def test_ide_context_picker_is_a_minimal_browse_first_picker():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert source.count("function openContextDialog") == 1
    for marker in (
        "Add context…", "Active file · ", "ide-context-details",
        'role: "status"', 'setAttribute("role", "list")',
        "Enter pins the first match", "first 120 shown; narrow the filter",
        "open: Boolean((project.context.items || []).length)",
        "return new Promise(resolve", "resolve(loadContextPreview",
    ):
        assert marker in source, marker
    # The results container is a list only while it holds list items; loading,
    # empty and error states stay outside list semantics.
    assert 'results.removeAttribute("role")' in source
    assert 'results.append(h("p"' not in source
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert ".ide-context-results" in css and ".ide-context-details" in css


def test_ide_collapses_reasoning_and_follows_new_output():
    page = render_index()
    assert page.count('id="ide-scroll-latest"') == 1
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "thinkingBlock", "ide-thinking-panel", "scheduleThinkingPreview",
        "reasoning_delta", 'entry.role === "thinking"',
        "cleanReasoning", "paintBody", "ide-thinking-body markdown",
        "Studio.markdown.stream(body", "Studio.markdown.into(body",
        "followOutput", "ide-scroll-latest", "expandedEntries", "last_event_seq",
        "function finishThinking", "paintSyntax", "diffLines",
        "diffRows", "diffSpanSegments", "diffCodeCell",
        "requestIdleCallback", "agentOutput",
    ):
        assert marker in source, marker
    assert "diff-num" not in source
    assert "/js/agent-output.js" in page
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-thinking-toggle", ".ide-thinking-panel", ".ide-thinking-body",
                   ".ide-thinking-toggle > .ide-chevron", ".diff-stat.add", ".diff-line.add",
                   ".diff-line.del", ".diff-code",
                   ".ide-entry.tool > summary", ".ide-scroll-latest"):
        assert marker in css, marker
    assert "diff-num" not in css
    components = (WEB / "css/components.css").read_text(encoding="utf-8")
    assert ".code-block.code-diff .tok-added" in components
    assert ".code-block.code-diff .tok-removed" in components


def test_ide_plan_pills_live_in_header_and_changes_stay_inline():
    page = render_index()
    header = re.search(r'<header class="ide-agent-head">(.*?)</header>', page, re.S)
    assert header, "agent header missing"
    assert 'id="ide-plan"' in header.group(1)
    assert page.index('id="ide-plan"') < page.index('id="ide-change-review"')
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "planCollapsed" not in source
    for marker in (
        "function planDurationSeconds", "function planDurationText", "planPopoverContent",
        "function closePlanPopover", "function togglePlanPopover",
        "ide-plan-pill", "ide-plan-steps", "ide-plan-duration", "ide-plan-duration-text",
        "ide-plan-clipboard", "ide-plan-popover",
        "THINKING_LIVE_CHARS", "thinking-live", "syncLayout",
        "if (!userSet) setOpen(false);", "Studio.markdown.enhance(body",
        "diagrams: false", "const hasDiff", "has-change",
        "openByDefault", "Boolean(pending || ok === false)", "ide-tool-label", "ide-tool-meta",
        'row.kind !== "add"',
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-plan-pill", ".ide-plan-steps", ".ide-plan-popover",
        ".ide-entry.live .ide-live-preview", ".diff-line.add",
        ".diff-line.del", ".diff-line.context",
    ):
        assert marker in css, marker


def test_ide_live_thinking_streams_in_flow_and_auto_collapses_like_zed():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "if (!userSet) setOpen(false);" in source
    assert "thinking-full" not in source
    for stale in ("THINKING_TAIL_CHARS", "thinkingTailText", "ide-thinking-tail",
                  "ide-thinking-more", "paintTail("):
        assert stale not in source, stale
    for marker in (
        "if (live && !expanded && !userSet) setOpen(true);",
        'thinkingBlock(entry.text || "", { seconds: entry.seconds })',
        'class: "ide-entry thinking live thinking-live"',
        "scrollTranscript(project);",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for stale in (
        ".ide-entry.thinking-full", ".ide-thinking.live.expanded",
        ".ide-thinking-tail", ".ide-thinking-more",
        ".ide-entry.live.thinking-live { min-height: 100%; }",
    ):
        assert stale not in css, stale
    assert ".ide-thinking-body { max-height: none" in css
    assert "margin-left: 6px; padding: 0 0 4px 14px" in css


def test_ide_streaming_blocks_use_zed_flow_without_fixed_height_windows():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "requestAnimationFrame(paint)", "live.thinkingFrame", "live.streamFrame",
        "function scheduleThinkingPreview", "function scheduleLivePreview",
    ):
        assert marker in source, marker
    assert "thinkingTimer = setTimeout" not in source
    assert "scrollLive(project)" not in source
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")

    def bodies(selector):
        return re.findall(
            r"(?:^|\n|,)\s*" + re.escape(selector) + r"\s*\{([^}]*)\}", css, re.S)

    natural = (
        ".ide-tool-live-pre",
        ".ide-tool-io pre",
        ".ide-tool-code",
        ".ide-tool-markdown",
        ".ide-diff",
        ".ide-thinking-body",
        ".ide-live-preview",
        ".ide-entry.live .ide-live-preview",
        ".ide-live-output",
        ".ide-parallel-reasoning",
        ".ide-swarm-preview, .ide-swarm-output, .ide-swarm-final",
        ".ide-agent .ide-tool-live-pre",
        ".ide-agent .ide-tool-io pre, .ide-agent .ide-tool-code",
        ".ide-agent .ide-tool-markdown",
        ".ide-agent .ide-thinking-body",
        ".ide-agent .ide-diff",
    )
    for selector in natural:
        matches = bodies(selector)
        assert matches, selector
        # Every definition of an agent stream block must either omit a height
        # bound or explicitly remove it; none may keep a nested vertical scroller.
        for body in matches:
            if "max-height" in body:
                assert "max-height: none" in body, (selector, body)
            assert "overflow: auto" not in body, (selector, body)
            assert "overflow-y: auto" not in body, (selector, body)
    assert ".ide-agent .ide-tool-image { max-height: 24rem; }" in css
    assert ".ide-agent .ide-entry.tool.pending" in css
    assert "content-visibility: visible" in css


def test_ide_thinking_streams_full_height_then_auto_collapses_like_zed():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
function makeNode(tag) {
  const classes = new Set();
  return {
    nodeType: 1, tagName: String(tag || "div").toUpperCase(),
    children: [], attrs: {}, dataset: {}, style: {}, listeners: {}, _text: "",
    classList: {
      add(...names) { names.forEach(name => classes.add(name)); },
      remove(...names) { names.forEach(name => classes.delete(name)); },
      toggle(name, on) { if (on === undefined ? !classes.has(name) : on) classes.add(name); else classes.delete(name); },
      contains(name) { return classes.has(name); },
    },
    setAttribute(name, value) { this.attrs[name] = String(value); },
    getAttribute(name) { return this.attrs[name] || ""; },
    addEventListener(type, fn) { this.listeners[type] = fn; },
    click() { if (this.listeners.click) this.listeners.click({ preventDefault() {} }); },
    append(...items) {
      for (const item of items) {
        if (item === null || item === undefined || item === false) continue;
        if (Array.isArray(item)) this.append(...item);
        else this.children.push(item);
      }
    },
    replaceChildren(...items) { this.children = []; this.append(...items); },
    querySelector(selector) {
      const sel = String(selector || "");
      const wantClass = sel.startsWith(".") ? sel.slice(1) : "";
      const wantTag = wantClass ? "" : sel.toUpperCase();
      const visit = item => {
        if (!item || typeof item !== "object") return null;
        if (wantClass && item.classList && item.classList.contains(wantClass)) return item;
        if (wantTag && item.tagName === wantTag) return item;
        for (const child of item.children || []) {
          const found = visit(child);
          if (found) return found;
        }
        return null;
      };
      return visit(this);
    },
    querySelectorAll() { return []; },
    remove() {}, contains() { return false; }, closest() { return null; },
    focus() {}, blur() {}, scrollIntoView() {}, scrollTo() {},
    value: "", title: "", hidden: false, disabled: false, open: false,
    scrollTop: 0, scrollHeight: 0, clientHeight: 0, offsetWidth: 0, offsetHeight: 0,
    get textContent() { return this._text; },
    set textContent(value) { this._text = String(value); },
  };
}
function applyProps(node, attributes) {
  if (!attributes) return;
  for (const key of Object.keys(attributes)) {
    const value = attributes[key];
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") String(value).split(/\s+/).filter(Boolean).forEach(name => node.classList.add(name));
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "onclick") node.addEventListener("click", value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
}
function h(tag, attributes, ...children) {
  const node = makeNode(tag);
  applyProps(node, attributes);
  node.append(...children);
  return node;
}
function icon() {
  const svg = makeNode("svg");
  svg.classList.add("icon");
  svg.append(makeNode("use"));
  return svg;
}
const markdownCalls = { reset: 0, stream: [], into: [], enhance: 0 };
const Studio = {
  $() { return null; },
  h, icon,
  store: { get(key, fallback) { return fallback; }, set() {}, remove() {}, removePrefix() {} },
  ui: { render() {}, selectOptions() {}, fillModels() {}, empty() { return makeNode("div"); },
    loading() { return makeNode("div"); }, button() { return makeNode("button"); },
    badge() { return makeNode("span"); } },
  views: { register(name, object) { Studio.__view = object; } },
  api() { return Promise.resolve({}); },
  format: {}, toast() {}, confirm() { return Promise.resolve(true); },
  subscribe() { return { close() {} }; },
  markdown: {
    reset() { markdownCalls.reset += 1; },
    stream(element, text) { markdownCalls.stream.push(String(text)); },
    into(element, text) { markdownCalls.into.push(String(text)); },
    enhance() { markdownCalls.enhance += 1; },
  },
  models: { ensure() { return Promise.resolve(); } },
  agentOutput: { reasoningText(value) { return String(value || ""); } },
};
const window = { Studio, addEventListener() {}, requestAnimationFrame(fn) { fn(); return 1; } };
const document = {
  body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {},
};
const sandbox = { window, document, console, Studio, Map, Set, WeakMap, Proxy, Promise,
  setTimeout, clearTimeout, setInterval, clearInterval, requestAnimationFrame: window.requestAnimationFrame,
  cancelAnimationFrame() {}, performance: { now() { return 0; } }, navigator: {} };
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { thinkingBlock };
})();`);
vm.runInContext(injected, sandbox);
const { thinkingBlock } = window.__ide;
const live = thinkingBlock("step one", { live: true });
const afterUpdate = {
  hidden: live.element.classList.contains("hidden"),
  expanded: live.element.classList.contains("expanded"),
  live: live.element.classList.contains("live"),
  panelHidden: live.element.querySelector(".ide-thinking-panel").classList.contains("hidden"),
  summary: live.summary.textContent,
};
live.update("step one step two");
const streamed = markdownCalls.stream.includes("step one step two");
const finished = live.finish(3.2);
const afterFinish = {
  finished,
  expanded: live.element.classList.contains("expanded"),
  done: live.element.classList.contains("done"),
  panelHidden: live.element.querySelector(".ide-thinking-panel").classList.contains("hidden"),
  summary: live.summary.textContent,
  finalBody: markdownCalls.into.includes("step one step two"),
};
live.toggle.click();
const afterUserOpen = {
  expanded: live.element.classList.contains("expanded"),
  panelHidden: live.element.querySelector(".ide-thinking-panel").classList.contains("hidden"),
};
live.toggle.click();
const afterUserClose = {
  expanded: live.element.classList.contains("expanded"),
  panelHidden: live.element.querySelector(".ide-thinking-panel").classList.contains("hidden"),
};
const pinned = thinkingBlock("pin me", { live: true });
pinned.toggle.click();
pinned.toggle.click();
pinned.update("more");
pinned.finish(1.0);
const userPinnedOpen = {
  expanded: pinned.element.classList.contains("expanded"),
  panelHidden: pinned.element.querySelector(".ide-thinking-panel").classList.contains("hidden"),
};
const stored = thinkingBlock("stored thought", { seconds: 2.5 });
const storedCollapsed = {
  hidden: stored.element.classList.contains("hidden"),
  expanded: stored.element.classList.contains("expanded"),
  panelHidden: stored.element.querySelector(".ide-thinking-panel").classList.contains("hidden"),
  summary: stored.summary.textContent,
};
console.log(JSON.stringify({ afterUpdate, streamed, afterFinish, afterUserOpen,
  afterUserClose, userPinnedOpen, storedCollapsed, enhance: markdownCalls.enhance > 0 }));
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "afterUpdate": {"hidden": False, "expanded": True, "live": True,
                        "panelHidden": False, "summary": "Thinking"},
        "streamed": True,
        "afterFinish": {"finished": True, "expanded": False, "done": True,
                        "panelHidden": True, "summary": "Thought for 3.2s",
                        "finalBody": True},
        "afterUserOpen": {"expanded": True, "panelHidden": False},
        "afterUserClose": {"expanded": False, "panelHidden": True},
        "userPinnedOpen": {"expanded": True, "panelHidden": False},
        "storedCollapsed": {"hidden": False, "expanded": False,
                            "panelHidden": True, "summary": "Thought for 2.5s"},
        "enhance": True,
    }


def test_ide_queue_threads_review_and_agent_settings_are_wired():
    page = render_index()
    for dom_id in ("ide-queue", "ide-attachments", "ide-change-review",
                   "ide-effort", "ide-fast", "ide-image", "ide-autonomous"):
        assert page.count(f'id="{dom_id}"') == 1, dom_id
    assert 'id="ide-review-bar"' not in page
    assert 'id="ide-change-summary"' not in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function sendMessage", "project.queue.push", "function drainQueue", "steerQueued",
        "editQueued", "function editMessage", "rewind_to", "function openThreads",
        "function regenerateTitle", "maybeAutoTitle", "function continueSession",
        "archiveSession", "toggleDoneNotifications", "toggleDoneSound", "toggleKeepAwake",
        "Delegate one subtask", "function renderQueue", "function renderAttachments",
        "function renderChangeReview", "function refreshEditorReview", "function syncChangePaths",
        "function focusChangeReview", "changePaths", "changedDirs", "changeReviewHunk",
        "reviewHunkBlock", "setReview", "alt+up", "alt+down", "mod+alt+j", "jumpMessage",
        "Copy message as Markdown", "Copy reply as Markdown",
        "ide-autonomous", "autonomous: Boolean(project.autonomous)",
        "function diffLoadingBars", "function editedFileRow", "function openReviewDialog",
        "function refreshReviewDialog", "function reviewSignature", "REVIEW_LOAD_TIMEOUT",
        "editsExpanded: false", "Wait until file edits are complete.", "Review Changes",
        "Reject All", "Keep All", "showRejectToast", "ide-diff-loading",
    ):
        assert marker in source, marker
    # Edits live in Zed's bottom activity bar; the full hunk review opens on demand.
    for stale in ("function openReview(", "renderChangeSummary", "refreshInlineReview",
                  "scheduleInlineReview", "ide-review-bar", "ide-change-summary",
                  "Loading diff…"):
        assert stale not in source, stale
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-queue-item", ".ide-attachment", ".ide-change-review",
                   ".ide-change-head", ".ide-change-toggle", ".ide-change-row",
                   ".ide-change-hunk", ".ide-edited-actions", ".ide-review-dialog",
                   ".ide-diff-loading", ".ide-diff-loading-bar",
                   ".ide-tree-row.file.added", ".ide-tree-row.file.modified",
                   ".ide-tree-row.file.deleted", ".ide-tree-row.dir.has-changes",
                   ".review-add", ".review-del"):
        assert marker in css, marker
    assert ".ide-review-bar" not in css and ".ide-change-summary" not in css
    editor = (WEB / "js/editor.js").read_text(encoding="utf-8")
    for marker in ("setReview", "clearReview", "review-add", "review-del"):
        assert marker in editor, marker


def test_ide_agent_panel_matches_zed_queue_composer_and_transcript_flow():
    page = render_index()
    for dom_id in ("ide-session-title-edit", "ide-scroll-top", "ide-compose-expand"):
        assert page.count(f'id="{dom_id}"') == 1, dom_id
    assert 'id="ide-transcript" class="ide-transcript" aria-live="polite" tabindex="0"' in page
    assert 'id="ide-compose-expand" class="icon-button small"' in page
    assert 'aria-label="Expand Message Editor" aria-pressed="false"' in page
    assert 'title="Scroll to the top of the conversation"' in page
    assert 'placeholder="Message the agent..." disabled' in page
    assert 'class="ide-composer-box"' in page
    assert 'class="ide-compose-config"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "Queued Message", "Clear All", "Send Now", "function clearQueue",
        "function sendQueuedNow", "function restoreLastQueued", "function firstQueueIndex",
        "function removeFirstQueued", "function editFirstQueued", "function steerFirstQueued",
        "function sendNextQueued", "function editQueued", "function updateComposerExpand",
        "function toggleComposerExpand", "Expand Message Editor", "Minimize Message Editor",
        "Shift+Alt+Escape", "function handleComposerCommand", "/compact",
        "Context Compacted", "function messageMenu", "Copy This Agent Response",
        "Scroll to User Message", "Scroll to Top", "Scroll to Bottom",
        "Open Thread as Markdown", "function openThreadMarkdown", "function scrollTranscriptBy",
        "function scrollTranscriptTo", "function startTitleEdit", "ide-title-input",
        "function selectedTextWithin", 'event.key === "PageDown"', 'event.key === "Home"',
        'Studio.shortcut("mod+alt+shift+enter"', 'Studio.shortcut("mod+shift+backspace"',
        'Studio.shortcut("mod+alt+e"', 'Studio.shortcut("mod+alt+s"',
        'Studio.shortcut("mod+alt+backspace"', "sendMessage({ immediate: true })",
        "project.queue.unshift(immediate)", "function stopRun",
        "if (!project.immediate) maybeAutoTitle(project, status);",
        "project.sending || project.immediate", "function cancelTitleEdit",
        "input.__cancelled", "The run could not be stopped; your message will send when it finishes.",
        "Wait for the current message to start before compacting",
        'if (command === "/compact")',
        "if (project && !isActive(project)) return;",
        "(project.queue || []).some(item => !item.steering)",
        "A message is already waiting to send as soon as the run stops.",
        "if (project.running && options.immediate && !project.immediate)",
        "Steer is available while a run is active.",
        "Scroll to the top to load the earlier user message, then try again.",
        'const button = isActive(project) ? $("ide-stop") : null;',
        "if (!project.session || project.session.id === session.id) title.textContent = previous;",
        "if (existing) {",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-queue-head", ".ide-queue-toggle", ".ide-queue-item.next",
        ".ide-queue-actions", ".ide-queue-steer", ".ide-compose.expanded",
        ".ide-turn-controls", ".ide-scroll-controls", ".ide-title-edit",
        ".ide-title-input", ".ide-notice-summary", ".ide-thread-markdown",
    ):
        assert marker in css, marker


def test_ide_agent_panel_uses_zed_header_composer_and_compact_tool_rows():
    page = render_index()
    header = re.search(r'<header class="ide-agent-head">(.*?)</header>', page, re.S)
    assert header, "agent header missing"
    for dom_id in ("ide-agent-threads", "ide-follow-agent", "ide-agent-layout",
                   "ide-agent-collapse", "ide-session-menu"):
        assert f'id="{dom_id}"' in header.group(1), dom_id
    for dom_id in ("ide-model", "ide-mode", "ide-effort", "ide-fast", "ide-autonomous"):
        assert f'id="{dom_id}"' not in header.group(1), dom_id
    tabs = re.search(r'<div class="ide-agent-tabs-bar">(.*?)</div>\s*<header', page, re.S)
    assert tabs, "agent tab bar missing"
    for dom_id in ("ide-agent-assign", "ide-voice-auto", "ide-3d-toggle",
                   "ide-agent-new-tab"):
        assert f'id="{dom_id}"' in tabs.group(1), dom_id
    composer = re.search(r'<div class="ide-compose">(.*?)</aside>', page, re.S)
    assert composer, "agent composer missing"
    for dom_id in ("ide-composer-box", "ide-message", "ide-model", "ide-mode",
                   "ide-effort", "ide-fast", "ide-autonomous", "ide-send", "ide-stop"):
        assert dom_id in composer.group(1), dom_id
    assert '<use href="#i-arrow-up"></use>' in composer.group(1)
    assert '<use href="#i-stop"></use>' in composer.group(1)
    assert 'placeholder="Message the agent..."' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const TOOL_CARD_LABELS", '"Edited file"', '"Ran command"', "function toolCardLabel",
        "function toolSummaryView", "ide-tool-target file ide-tool-link", "openFile(path, line)",
        "function openAgentThreads", 'showExplorer("sessions")', "openAgentThreads(event.currentTarget, project)",
        "Message the agent...", "Boolean(pending || ok === false)", "ide-tool-link",
        "heading.title = heading.textContent",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-agent .ide-agent-tabs-actions", ".ide-agent .ide-composer-box",
        ".ide-agent .ide-compose-config .ide-model", ".ide-agent .ide-tool-target.file",
        ".ide-agent .ide-tool-stats", ".ide-agent .ide-entry.user, .ide-agent .ide-entry.assistant",
        ".ide-agent .ide-bubble .code-lang { display: none; }",
    ):
        assert marker in css, marker


def test_ide_agent_cards_and_diffs_copy_zed_one_theme_colors():
    tokens = (WEB / "css/tokens.css").read_text(encoding="utf-8")
    for marker in (
        "--zed-editor-bg: #fafafa;", "--zed-editor-bg: #282c33;",
        "--zed-editor-fg: #acb2be;", "--zed-editor-line-number: #4e5a5f;",
        "--zed-editor-active-line-number: #d0d4da;",
        "--zed-card-header-bg: #313741;", "--zed-card-border: #464b57cc;",
        "--zed-terminal-card-border: #464b5799;",
        "--zed-version-control-added: #27a657;",
        "--zed-version-control-deleted: #e06c76;",
        "--zed-version-control-modified: #d3b020;",
        "--zed-diff-added-bg: #2e9e481f;", "--zed-diff-deleted-bg: #78081a1f;",
        "--zed-diff-added-bg: #2e9e4829;", "--zed-diff-deleted-bg: #78081a29;",
        "--zed-word-added-bg: #2ea04859;", "--zed-word-deleted-bg: #78081bcc;",
        "--zed-word-deleted-bg: #f85149cc;",
        "--zed-card-header-bg: #e6e6e7;", "--zed-card-border: #c9c9cacc;",
        "--zed-terminal-card-border: #c9c9ca99;",
    ):
        assert marker in tokens, marker
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const TERMINAL_CARD_TOOLS", "function toolUsesCard", "function toolIsTerminal",
        'card ? " card"', 'terminalCard ? " terminal"', "function diffWordMarks",
        "function diffTokenRanges", "function diffCodeCell", "function diffSpanSegments",
        "diff-word ${row.kind}", "wordRanges", "options.bare",
        'h("div", { class: "ide-diff-block" }, lines)',
        'icon("chevron-down", "small")',
        "command-pill", "function toolIoButtons", "function changeToolEntry",
        "ide-change-total", "ide-change-card", "ide-diff-actions", "ide-io-button",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-agent .ide-entry.tool.card {",
        ".ide-agent .ide-entry.tool.card > summary {",
        ".ide-agent .ide-entry.tool.card > .ide-entry-body {",
        ".ide-agent .ide-entry.tool.card > .ide-entry-body > .ide-diff-block {",
        ".ide-agent .ide-entry.tool:not(.card) .ide-entry-body {",
        ".ide-agent .ide-change-head {", ".ide-agent .ide-change-row + .ide-change-row {",
        ".ide-agent .ide-diff .diff-line.add {", ".ide-agent .ide-diff .diff-line.del {",
        ".ide-agent .ide-diff .diff-line.hunk {",
        ".ide-agent .ide-diff .diff-word.add {", ".ide-agent .ide-diff .diff-word.del {",
        "background: var(--zed-diff-added-bg);",
        "background: var(--zed-diff-deleted-bg);",
        "background: var(--zed-word-deleted-bg);",
        ".ide-agent .ide-change-card {", ".ide-agent .ide-diff-actions {",
        ".ide-agent .ide-diff-foot {", ".ide-agent .ide-io-button {",
        ".ide-io-popover {",
    ):
        assert marker in css, marker
    assert "box-shadow: inset 4px 0 0" not in css
    assert "diff-num" not in css


def test_ide_kiss_agent_panel_cards_command_pill_and_utility_row():
    page = render_index()
    scroll_top = re.search(r'<button id="ide-scroll-top"[^>]*>(.*?)</button>', page, re.S)
    assert scroll_top, "scroll-to-top button missing"
    assert '<use href="#i-arrow-up"></use>' in scroll_top.group(1)
    assert ">Scroll to top<" not in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const openByDefault", "function toolActionButton", "function toolIoButtons",
        "function openIoPopover", "function changeToolEntry", "function copyDiffText",
        "ide-command-pill-head", "ide-command-pill-command", "ide-command-pill-time",
        "ide-diff-card-head", "ide-diff-file-path", "ide-diff-actions",
        "ide-diff-foot", "ide-io-button", "ide-turn-scroll", "ide-turn-actions",
        "function updateModelPickerTitle", "ide-agent-options-toggle",
        "highlighter.scanLine(value, null, grammar)",
        'row.kind !== "add"',
    ):
        assert marker in source, marker
    assert "Expand plan" not in source and "Collapse plan" not in source
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-agent .ide-entry.tool.card.diff-card > summary.ide-diff-card-head {",
        ".ide-agent .ide-diff-file-path {",
        ".ide-agent .ide-diff-foot {",
        ".ide-agent .ide-io-button {",
        ".ide-io-popover {",
        ".ide-agent .ide-entry.tool.card.command-pill > summary.ide-command-pill-head {",
        ".ide-agent .ide-entry.tool.card.command-pill.failed > summary.ide-command-pill-head {",
        ".ide-agent .ide-entry.assistant .ide-turn-controls {",
        ".ide-agent .ide-bubble .code-block pre { padding: 9px 38px 9px 10px;",
        ".ide-agent .ide-scroll-controls .button {",
        "grid-template-columns: 1fr auto 1fr;",
    ):
        assert marker in css, marker


def test_ide_condensed_composer_header_modes_model_options_and_context():
    page = render_index()
    head_match = re.search(r'<div class="ide-composer-box">(.*?)<textarea id="ide-message"', page, re.S)
    assert head_match, "condensed composer header missing"
    head = head_match.group(1)
    for marker in (
        'id="ide-active-file"', 'id="ide-active-file-name"', 'id="ide-mode"',
        'data-value="ask"', 'data-value="edit"', 'data-value="auto"',
        'aria-label="Ask"', 'aria-label="Edit"', 'aria-label="Auto"',
        'id="ide-model-picker"', 'class="ide-model"',
        'id="ide-agent-options-toggle"', 'id="ide-agent-options"',
        'id="ide-effort"', 'id="ide-fast"', 'id="ide-autonomous"',
        'id="ide-budget-open"', 'id="ide-budget-percent"', 'id="ide-budget-track"',
        'id="ide-budget-text"', 'class="ide-budget"',
    ):
        assert marker in head, marker
    assert head.index('id="ide-active-file"') < head.index('id="ide-mode"')
    assert head.index('id="ide-model"') < head.index('id="ide-budget-open"')
    assert '<use href="#i-chat"></use>' in head
    assert '<use href="#i-edit"></use>' in head
    assert '<use href="#i-bolt"></use>' in head
    toolbar_start = page.index('class="ide-compose-actions"')
    toolbar = page[toolbar_start:page.index("</aside>", toolbar_start)]
    for dom_id in ("ide-image", "ide-use-selection", "ide-context-add", "ide-prompt-menu",
                   "ide-compose-expand", "ide-voice", "ide-stop", "ide-send"):
        assert f'id="{dom_id}"' in toolbar, dom_id
    assert toolbar.index('id="ide-image"') < toolbar.index('id="ide-voice"')
    assert toolbar.index('id="ide-compose-expand"') < toolbar.index('id="ide-send"')
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function updateModelPickerTitle", "ide-active-file-name", "ide-budget-percent",
        "pinnedLabel", "optionsToggle.addEventListener", "ide-agent-options",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-agent .ide-compose-head-left {", ".ide-agent .ide-compose-head-right {",
        ".ide-agent .ide-active-file {", ".ide-agent .ide-model-picker {",
        ".ide-agent-options {", ".ide-agent .ide-budget-percent {",
    ):
        assert marker in css, marker


def test_ide_agent_tool_cards_and_word_diff_ranges():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
function fakeElement() {
  return { classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    dataset: {}, style: {}, children: [], childElementCount: 0,
    append() {}, replaceChildren() {}, prepend() {}, remove() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, hasAttribute() { return false; },
    focus() {}, blur() {}, click() {}, contains() { return false; }, closest() { return null; },
    getAttribute() { return ""; }, scrollIntoView() {}, value: "", textContent: "", title: "",
    hidden: false, disabled: false, scrollTop: 0, scrollHeight: 0, clientHeight: 0 };
}
const Studio = {
  store: { get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; }, remove(key) { delete stored[key]; }, removePrefix() {} },
  ui: { render() {}, selectOptions() {}, fillModels() {}, empty() { return fakeElement(); },
    loading() { return fakeElement(); }, button() { return fakeElement(); }, badge() { return fakeElement(); } },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return fakeElement(); }, $(id) { return fakeElement(); },
  api() { return Promise.resolve({}); }, format: {}, icon() { return fakeElement(); }, toast() {},
  confirm() { return Promise.resolve(true); }, subscribe() { return { close() {} }; },
  markdown: {}, models: { ensure() { return Promise.resolve(); } },
};
const window = { Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { fn(); return 1; } };
const document = { body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {}, hidden: true,
  contains() { return false; }, activeElement: null };
const sandbox = { window, document, console, Studio, performance: { now: () => 0 }, Map, Set, Proxy,
  Promise, setTimeout, clearTimeout, clearInterval, requestAnimationFrame: window.requestAnimationFrame,
  cancelAnimationFrame() {}, navigator: {} };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { diffRows, diffWordMarks, toolUsesCard, toolIsTerminal };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
const rows = api.diffWordMarks(api.diffRows("@@ -1,2 +1,2 @@\n let value = 0;\n-let value = 1;\n+let value = 2;\n"));
console.log(JSON.stringify({
  cards: {
    edit: api.toolUsesCard("file.edit"), shell: api.toolUsesCard("shell.exec"),
    delegate: api.toolUsesCard("agent.delegate"), read: api.toolUsesCard("file.read"),
    session: api.toolUsesCard("shell.read"), terminal: api.toolIsTerminal("shell.exec"),
    nonTerminal: api.toolIsTerminal("file.edit"),
  },
  del: rows.find(row => row.kind === "del").wordRanges,
  add: rows.find(row => row.kind === "add").wordRanges,
  context: rows.find(row => row.kind === "context").wordRanges || null,
}));
"""
    result = node_script(script, WEB / "js/views/ide.js", WEB / "js/agent-output.js")
    assert result == {
        "cards": {"edit": True, "shell": True, "delegate": True, "read": False,
                  "session": True, "terminal": True, "nonTerminal": False},
        "del": [[12, 13]],
        "add": [[12, 13]],
        "context": None,
    }


def test_ide_agent_panel_render_paths_are_cached_and_avoid_quadratic_scans():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function hasEarlierUser", "hasPreviousUser: seenUser",
        "queueProject === project && queueKey === key",
        "attachmentsProject === project && attachmentsKey === key",
        "__composerSizedValue", "__composerExpandedSized",
        "updateComposerExpand(project, false)",
    ):
        assert marker in source, marker
    assert "transcript.slice(0, position)" not in source


def test_ide_closes_permission_and_elicitation_dialogs_when_they_resolve():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "agentDialogs: new Map()", "function resolveAgentDialog",
        "function closeAgentDialogs", 'case "permission_resolved"',
        'case "elicitation_resolved"', "closeAgentDialogs(project)",
        "if (!project.running || project.runId !== runId) return;",
    ):
        assert marker in source, marker
    # A queued row that already steers the live run cannot be edited or removed
    # locally: the backend has accepted the message and will deliver it.
    assert source.count("disabled: Boolean(item.steering)") >= 3
    strings = (WEB / "views/ide.html").read_text(encoding="utf-8")
    assert "Reasoning effort" in strings and "Attach images" in strings


def test_ide_explorer_supports_multi_selection_and_bulk_actions():
    page = render_index()
    assert page.count('id="ide-selection-bar"') == 1
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "selection: new Set()", "selectionAnchor", "function selectionNodes",
        "function topLevelSelection", "function setTreeSelection",
        "function toggleTreeSelection", "function selectTreeRange",
        "function renderSelectionBar", "function openTreeSelection",
        "function copyTreeSelection", "function pinTreeSelection",
        "function setTreeSelectionHidden", "function deleteTreeSelection",
        "function selectChangedFiles", "function expandChangedFolders",
        "function collapseAllFolders", "Select changed files",
        "event.metaKey", "event.shiftKey", "selectAllVisible",
        "aria-pressed", "ide-selection-bar",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-selection-bar", ".ide-tree-row.selected"):
        assert marker in css, marker


def test_running_tool_calls_show_a_live_elapsed_clock():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "started: Date.now()", "Studio.ui.liveClock(entry.started)",
        "entry.elapsed", "event.elapsed !== undefined", "delete target.started",
    ):
        assert marker in source, marker
    ui = (WEB / "js/ui.js").read_text(encoding="utf-8")
    for marker in ("function liveClock", "data-live-clock", "setInterval(paintClocks",
                   "format.duration", "liveClock,"):
        assert marker in ui, marker
    css = (WEB / "css/components.css").read_text(encoding="utf-8")
    assert ".live-clock" in css


def test_ide_focus_mode_expands_the_ide_without_hiding_panels():
    page = render_index()
    assert page.count('id="ide-focus-toggle"') == 1
    assert re.search(r'<button id="ide-focus-toggle"[^>]*aria-pressed="false"[^>]*>', page)
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        'focusMode: Boolean(Studio.store.get("ide-focus-mode", false))',
        "function focusMode", "function applyFocusMode", "function setFocusMode",
        "function toggleFocusMode", "function togglePane",
        'Studio.store.set("ide-focus-mode"', "layout.toggle(name);",
        'togglePane("sidebar")',
    ):
        assert marker in source, marker
    for removed in ("deferHiddenRender", "renderHiddenPanes", "hiddenDirty",
                    "editor only", "if (focusMode())",
                    "if (state.focusMode) setFocusMode(false"):
        assert removed not in source, removed
    assert "const focused = view.sidebar.collapsed" not in source
    ide_css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert "body.ide-focus" not in ide_css
    shell_css = (WEB / "css/shell.css").read_text(encoding="utf-8")
    for marker in (
        "body.ide-focus .sidebar, body.ide-focus .topbar { display: none; }",
        "body.ide-focus .app { grid-template-columns: minmax(0, 1fr); }",
        "body.ide-focus .view.fill { height: 100vh; height: 100dvh; }",
    ):
        assert marker in shell_css, marker


def test_ide_batches_high_frequency_dom_work():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function scheduleChangeViews", "changeViewFrame", "requestAnimationFrame(run)",
        "function cancelScheduledChangeViews",
        "refreshDirectory(project, parent, { render: false })",
        "querySelectorAll(\".ide-tree-row\")",
        "sessionsProject === project && sessionsKey === key",
        "scheduleChangeViews(project, { editor: false })",
        "detailOptions",
        "if (project.swarmTimers.has(swarm)) return;",
    ):
        assert marker in source, marker
    # Selection is an attribute update, not a rebuild of the virtualised window.
    assert "function paintSelection(project) {\n    if (!project || !isActive(project)) return;\n    paintTreeWindow" not in source
    # A watcher batch renders the tree after its last folder, not per folder.
    assert "for (const parent of parents) await refreshDirectory(project, parent);" not in source


def test_ide_streams_live_output_and_bounds_long_transcripts():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const MAX_RENDERED_ENTRIES = 160", "renderLimit: MAX_RENDERED_ENTRIES",
        "function transcriptNote", "function revealOlderEntries",
        "function trimTranscriptDom", "function appendEntryDom",
        "Showing the last ${shown} of ${total} entries.",
        "function transcriptCompatible", "function refreshFinalAnswer",
        "paintToolLiveOutput", "ide-tool-live-pre", "entry.liveOutput",
        'case "swarm_agent_reasoning"', "parallelThinkingBlock", "Expand all",
        "setParallel = next", "syncParallelThinking",
        "renderLiveSwarm", "liveSwarmAgent", "Studio.swarm.teamGroups",
        "ide-live-thinking-text", "ide-live-team-members", "live: \"swarm\"",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-entry { display: flex", "content-visibility: auto",
        ".ide-transcript-note", ".ide-tool-live", ".ide-tool-live-pre",
        ".ide-parallel-thinking", ".ide-parallel-agent", ".ide-parallel-reasoning",
        ".ide-entry.thinking { width: 100%", ".ide-entry.swarm.live",
        ".ide-live-agent", ".ide-live-thinking-text", ".ide-live-agent-body",
        ".ide-swarm-team-members",
    ):
        assert marker in css, marker
    assert ".ide-tool-live-pre { max-height: none;" in css


def test_ide_explorer_keyboard_drag_voice_and_refresh_are_wired():
    page = render_index()
    assert page.count('id="ide-tree-refresh"') == 1
    assert 'title="Refresh files (F5)"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        'event.key === "F5"', 'event.key === "F2"',
        'event.key === "Delete" || event.key === "Backspace"',
        "function wireTreeDrag", "async function moveEntry",
        "cannot be moved into itself", "remapOpenTabs",
        "function runVoiceCommand", "function readLastReply", "onProgress(job)",
        'add("Dictate a task"', '"Read the last reply aloud"',
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-tree-row.dragging", ".ide-tree-row.drop-target"):
        assert marker in css, marker


def test_a_slow_update_check_times_out_instead_of_claiming_up_to_date():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element(id) {
  const classes = new Set();
  return {
    id, children: [], textContent: "", style: {}, attrs: {},
    classList: {
      add(name) { classes.add(name); },
      remove(...names) { names.forEach(name => classes.delete(name)); },
      toggle(name, on) { on ? classes.add(name) : classes.delete(name); },
      contains(name) { return classes.has(name); },
    },
    setAttribute(name, value) { this.attrs[name] = String(value); },
    append(...nodes) { this.children.push(...nodes); },
    addEventListener() {},
  };
}
const elements = {};
function $(id) { return elements[id] || (elements[id] = element(id)); }
const timers = [];
const status = {
  local_version: "2.3.0", running_version: "2.3.0", latest_version: null,
  update_available: false, release: null, preflight: null, checked_at: 0,
  error: null, retry_in: 0, checking: true, auto_check: true,
  restart_required: false, releases_url: "https://example.test", job: null,
  git: { available: true, checkout: true },
};
const Studio = {
  $, h: (...args) => ({ args }), toast() {}, on() {}, confirm: async () => true,
  api: async () => ({ ...status }),
  store: { get(key, fallback) { return fallback; }, set() {} },
  ui: {
    render(container) { container.children = []; return container; },
    button(label, options) { return { label, options }; },
  },
};
const sandbox = { window: { Studio }, console,
  setTimeout: callback => { timers.push(callback); return timers.length; },
  clearTimeout() {} };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
(async () => {
  await Studio.updates.open();
  let drained = 0;
  while (timers.length && drained < 40) {
    timers.shift()();
    await new Promise(resolve => setImmediate(resolve));
    drained += 1;
  }
  console.log(JSON.stringify({
    drained,
    title: $("update-title").textContent,
    subtitle: $("update-subtitle").textContent,
    actions: $("update-actions").children.map(button => button.label),
  }));
})().catch(error => { console.error(error.stack || error); process.exit(1); });
"""
    result = node_script(script, WEB / "js/updates.js")
    assert result["drained"] == 24
    assert result["title"] == "Update check failed"
    assert "taking longer than usual" in result["subtitle"]
    assert result["actions"] == ["Try again", "Dismiss"]


def test_updater_surfaces_preflight_backoff_and_periodic_checks():
    page = render_index()
    assert page.count('id="update-preflight"') == 1
    source = (WEB / "js/updates.js").read_text(encoding="utf-8")
    for marker in (
        "status.preflight", 'update-preflight', "reasons", "Restart Studio",
        'Checked ${checked}', '"Check again"', "retry_in", "notes.slice(0, 4000)",
        "status.install", "installInfo", "auto_restart", "Update now",
    ):
        assert marker in source, marker


def test_updater_offers_in_place_update_for_packaged_builds():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element(id) {
  const classes = new Set();
  return {
    id, children: [], textContent: "", style: {}, attrs: {},
    classList: {
      add(name) { classes.add(name); },
      remove(...names) { names.forEach(name => classes.delete(name)); },
      toggle(name, on) { on ? classes.add(name) : classes.delete(name); },
      contains(name) { return classes.has(name); },
    },
    setAttribute(name, value) { this.attrs[name] = String(value); },
    append(...nodes) { this.children.push(...nodes); },
    addEventListener() {},
  };
}
const elements = {};
function $(id) { return elements[id] || (elements[id] = element(id)); }
const status = {
  local_version: "2.4.4", running_version: "2.4.4", latest_version: "9.9.9",
  update_available: true,
  release: {tag: "v9.9.9", version: "9.9.9", name: "v9.9.9",
    url: "https://github.com/CYFARE/Mariana-Studio/releases/tag/v9.9.9", notes: "Notes"},
  preflight: {checkout: false, ok: true, format: "appimage", reasons: []},
  checked_at: 0, error: null, retry_in: 0, checking: false, auto_check: true,
  restart_required: false, restart_command: "/opt/mstudio.AppImage studio",
  releases_url: "https://github.com/CYFARE/Mariana-Studio/releases", job: null,
  git: {available: false, checkout: false},
  install: {format: "appimage", can_self_update: true, reasons: [],
    target: "/opt/mstudio.AppImage", launcher: ["/opt/mstudio.AppImage", "studio"]},
};
const Studio = {
  $, h: (...args) => ({ args }), toast() {}, on() {}, confirm: async () => true,
  api: async () => ({ ...status }),
  store: { get(key, fallback) { return fallback; }, set() {} },
  ui: {
    render(container) { container.children = []; return container; },
    button(label, options) { return { label, options }; },
  },
};
const sandbox = { window: { Studio }, console,
  setTimeout: () => 1, clearTimeout() {} };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
(async () => {
  await Studio.updates.open();
  console.log(JSON.stringify({
    title: $("update-title").textContent,
    subtitle: $("update-subtitle").textContent,
    labels: $("update-actions").children.filter(item => item && item.label).map(item => item.label),
    hidden: $("update-preflight").classList.contains("hidden"),
  }));
})().catch(error => { console.error(error.stack || error); process.exit(1); });
"""
    result = node_script(script, WEB / "js/updates.js")
    assert result["title"] == "Mariana 9.9.9 is available"
    assert "appimage build in place" in result["subtitle"]
    assert "Update now" in result["labels"]
    assert "Open release page" not in result["labels"]
    assert result["hidden"] is True


def test_stylesheets_avoid_paint_heavy_effects_and_contain_scroll_surfaces():
    styles = {source.name: source.read_text(encoding="utf-8")
              for source in WEB.glob("css/*.css")}
    for name, css in styles.items():
        assert not re.search(r"transition:[^;{}]*box-shadow", css), name
        assert ":has(" not in css, name
    assert "body.menu-open { overflow: hidden; }" in styles["shell.css"]
    assert ".view:not(.hidden):not(.fill)" in styles["shell.css"]
    boot = (WEB / "js/boot.js").read_text(encoding="utf-8")
    router = (WEB / "js/router.js").read_text(encoding="utf-8")
    assert 'document.body.classList.toggle("menu-open", open);' in boot
    assert 'document.body.classList.remove("menu-open");' in router
    assert "translateX(-100%)" in styles["components.css"]
    assert "margin-left: -35%" not in styles["components.css"]

    def rule(name, selector):
        match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", styles[name], re.S)
        assert match, f"{selector} missing from {name}"
        return match.group(1)

    for name, selector in (
        ("ide.css", ".ide-transcript"),
        ("ide.css", ".ide-change-review"),
        ("ide.css", ".code-scroll"),
        ("agents.css", ".agent-canvas"),
        ("components.css", ".tool-card"),
    ):
        assert "contain: layout paint" in rule(name, selector), selector
    assert ".install-panel.completed::before" in styles["views.css"]
    assert ".install-panel.completed .install-progress-fill::after" in styles["views.css"]


def test_ide_context_ring_sits_in_the_composer_header_and_session_can_be_cleaned():
    page = render_index()
    assert "Ctrl+Enter sends · Ctrl+P quick open" not in page
    assert page.count('class="ide-budget"') == 1
    assert page.count('id="ide-budget-track"') == 1
    assert page.count('id="ide-open-folder"') == 1
    assert 'id="ide-import-workspace"' not in page
    # The compact context meter now leads the composer header row.
    assert page.index('id="ide-budget-track"') < page.index('<textarea id="ide-message"')
    assert 'class="ide-context-line"' not in page
    assert 'id="ide-active-file"' in page
    assert 'id="ide-budget-percent"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in ("cleanSession", "Clean session…", "Clean IDE session…",
                   "ide-hidden-workspaces", "removePrefix", "Open in this session",
                   "All projects on disk", "openFolder", "removeWorkspace",
                   "/api/ide/workspaces/open", "Import a copy…", "Delete copy",
                   "function updateModelPickerTitle", "ide-active-file-name",
                   "ide-budget-percent", "pinnedLabel"):
        assert marker in source, marker
    storage = (WEB / "js/storage.js").read_text(encoding="utf-8")
    assert "remove(key)" in storage and "removePrefix(prefix)" in storage
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert ".ide-context-heading" in css and ".ide-context-details" in css
    assert ".ide-model-picker" in css and ".ide-budget-percent" in css



def test_web_search_ui_renders_merged_results_in_ide():
    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in ('"web.search": "search"', 'case "web.search"',
                   "ide-search-link", "ide-search-snippet", "providers_used"):
        assert marker in ide, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    assert ".ide-search-link" in css and ".ide-search-snippet" in css


def test_canvas_scale_caps_the_backing_store_pixel_budget():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const scale = sandbox.window.Studio.canvasScale;
const normal = scale(800, 600, 3);
const huge = scale(3840, 2160, 3);
console.log(JSON.stringify({
  normal: [normal.width, normal.height, normal.ratio, normal.capped],
  huge: [huge.width, huge.height, huge.ratio, huge.capped],
}));
"""
    result = node_script(script, WEB / "js/util.js")
    assert result["normal"][2] == 3 and result["normal"][3] is False
    assert result["huge"][0] * result["huge"][1] <= 8_100_000
    assert result["huge"][2] < 2 and result["huge"][3] is True


def test_swarm_team_groups_place_subagents_under_their_team_lead():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const groups = sandbox.window.Studio.swarm.teamGroups([
  { id: "lead", label: "Lead" },
  { id: "a", label: "A", lead: "lead" },
  { id: "b", label: "B", lead: "lead" },
  { id: "solo", label: "Solo", lead: "missing" },
]);
console.log(JSON.stringify(groups.map(group => ({
  lead: group.leadId,
  agents: group.agents.map(agent => agent.id),
}))));
"""
    result = node_script(script, WEB / "js/swarm.js")
    assert result == [
        {"lead": "lead", "agents": ["a", "b"]},
        {"lead": "", "agents": ["solo"]},
    ]


def test_swarm_team_groups_render_nested_leads_once_and_break_cycles():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const groups = sandbox.window.Studio.swarm.teamGroups([
  { id: "r", label: "Root" },
  { id: "m", label: "Mid", lead: "r" },
  { id: "l", label: "Leaf", lead: "m" },
  { id: "x", label: "X", lead: "y" },
  { id: "y", label: "Y", lead: "x" },
  { id: "l", label: "Leaf duplicate", lead: "r" },
]);
console.log(JSON.stringify(groups.map(group => ({
  lead: group.leadId,
  agents: group.agents.map(agent => agent.id),
}))));
"""
    result = node_script(script, WEB / "js/swarm.js")
    assert result == [
        {"lead": "r", "agents": []},
        {"lead": "m", "agents": ["l"]},
        {"lead": "", "agents": ["x", "y"]},
    ]


def test_swarm_module_tracks_agents_and_survives_snapshots():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const swarmModule = sandbox.window.Studio.swarm;
const swarm = swarmModule.create();
swarm.meta.model = "fake";
swarmModule.applyEvent(swarm, {
  type: "swarm_plan", strategy: "peer_review", rounds: 1, notes: "split",
  success_criteria: ["both files read"],
  agents: [{id: "a1", label: "Reader", task: "read", status: "queued"}],
});
swarmModule.applyEvent(swarm, {
  type: "swarm_agent_start", agent: "a1", label: "Reader", role: "researcher",
  task: "read", phase: "work", version: 1,
});
swarmModule.applyEvent(swarm, {type: "swarm_agent_delta", agent: "a1", phase: "work", text: "hel"});
swarmModule.applyEvent(swarm, {type: "swarm_agent_delta", agent: "a1", phase: "work", text: "lo"});
const streamCheck = swarmModule.create();
swarmModule.applyEvent(streamCheck, {type: "swarm_agent_start", agent: "a1", label: "A", phase: "work"});
swarmModule.applyEvent(streamCheck, {type: "swarm_agent_delta", agent: "a1", phase: "work", text: "hel"});
swarmModule.applyEvent(streamCheck, {type: "swarm_agent_delta", agent: "a1", phase: "work", text: "lo"});
const streamed = streamCheck.agents[0].text;
swarmModule.applyEvent(streamCheck, {type: "swarm_agent_start", agent: "a1", label: "A", phase: "review"});
const reset = streamCheck.agents[0].text === "";
swarmModule.applyEvent(swarm, {
  type: "swarm_agent_plan", agent: "a1",
  plan: [{text: "read", status: "done"}, {text: "write", status: "active"}], version: 1,
});
swarmModule.applyEvent(swarm, {
  type: "swarm_agent_end", agent: "a1", status: "done", output: "result",
  score: 4.5, steps: 2, version: 2,
});
swarmModule.applyEvent(swarm, {
  type: "swarm_review", reviewer: "a1", target: "a1", score: 4, issues: ["more proof"],
});
swarmModule.applyEvent(swarm, {
  type: "swarm_message", from: "a1", to: "all", text: "done", message_kind: "status",
});
swarmModule.applySnapshot(swarm, {
  id: "s1", status: "running", strategy: "peer_review", round: 0, requested_rounds: 1,
  phase: "work", leader_model: "fake", model: "fake", reviews: [], messages: [], blackboard: [],
  agents: [{id: "a1", label: "Reader", task: "read", status: "running", output: ""}],
});
swarmModule.finish(swarm, {
  ok: true, status: "completed", messages: 3, memory_count: 1,
  timed_out: true, assembled: true, warnings: ["one run note"],
  tools: ["file.read", "file.list"],
  agents: [{agent: "a1", label: "Reader", status: "done", output: "result"}],
  reviews: [{reviewer: "a1", target: "a1", score: 4}],
});
let malformed = false;
try {
  const broken = swarmModule.create();
  swarmModule.applyEvent(broken, null);
  swarmModule.applyEvent(broken, {type: "swarm_plan", agents: "not a list"});
  swarmModule.applySnapshot(broken, {
    agents: "bad", reviews: "x", messages: 5, blackboard: "y",
  });
  swarmModule.finish(broken, {agents: "bad", reviews: "x", memory: 2});
  malformed = broken.agents.length === 0 && broken.reviews.length === 0
    && broken.messages.length === 0 && swarmModule.agentState(null) === "queued";
} catch (error) {
  malformed = false;
}
console.log(JSON.stringify({
  agents: swarm.agents.length,
  text: swarm.agents[0].text,
  output: swarm.agents[0].output,
  score: swarm.agents[0].score,
  status: swarm.agents[0].status,
  finished: swarm.meta.finished,
  strategy: swarm.meta.strategy,
  messageCount: swarm.meta.messageCount,
  reviewCount: swarm.meta.reviewCount,
  memoryCount: swarm.meta.memoryCount,
  tools: swarm.meta.tools,
  criteria: swarm.meta.criteria,
  planDone: swarm.agents[0].plan.filter(step => step.status === "done").length,
  timedOut: swarm.meta.timedOut,
  assembled: swarm.meta.assembled,
  warnings: swarm.meta.warnings,
  streamed, reset, malformed,
}));
"""
    result = node_script(script, WEB / "js/swarm.js")
    assert result == {
        "agents": 1, "text": "hello", "output": "result", "score": 4.5,
        "status": "done", "finished": True, "strategy": "peer_review",
        "messageCount": 3, "reviewCount": 1, "memoryCount": 1,
        "tools": ["file.read", "file.list"], "malformed": True,
        "criteria": ["both files read"], "planDone": 1,
        "timedOut": True, "assembled": True, "warnings": ["one run note"],
        "streamed": "hello", "reset": True,
    }


def test_swarm_outcome_distinguishes_run_failure_and_cancellation():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const outcome = sandbox.window.Studio.swarm.outcome;
const done = [{status: "done"}, {status: "done"}];
console.log(JSON.stringify({
  completed: outcome({finished: true, status: "completed", ok: true}, true, done),
  failed: outcome({finished: true, status: "failed", ok: false}, true, done),
  failedTool: outcome({finished: true, status: "completed"}, false, done),
  cancelled: outcome({finished: true, status: "cancelled"}, false, done),
  partial: outcome({finished: true, status: "completed", ok: true}, true,
                   [{status: "done"}, {status: "failed"}]),
  running: outcome({status: "running"}, true, [{status: "running"}]),
  timed: outcome({finished: true, status: "completed", ok: true, timedOut: true,
                  assembled: true}, true, done),
}));
"""
    result = node_script(script, WEB / "js/swarm.js")
    assert result["completed"]["failed"] is False
    assert result["completed"]["finished"] is True
    assert result["failed"]["failed"] is True
    assert result["failedTool"]["failed"] is True
    assert result["cancelled"]["cancelled"] is True
    assert result["partial"]["agentFailed"] == 1
    assert result["partial"]["failed"] is False
    assert result["running"]["finished"] is False
    assert result["timed"]["timedOut"] is True
    assert result["timed"]["assembled"] is True

    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "Studio.swarm.outcome(meta, entry.ok, agents)" in ide


def test_dom_helpers_batch_appends_and_preserve_child_semantics():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Node {}
class TextNode extends Node {
  constructor(text) { super(); this.text = text; }
}
class Element extends Node {
  constructor(tag) {
    super(); this.tag = tag; this.children = []; this.appendCalls = 0;
    this.dataset = {}; this.attributes = {}; this.listeners = {};
    this.style = { setProperty(name, value) { this[name] = value; } };
  }
  append(...children) {
    this.appendCalls++;
    for (const child of children) {
      this.children.push(typeof child === "string" ? new TextNode(child) : child);
    }
  }
  addEventListener(type, listener) { this.listeners[type] = listener; }
  setAttribute(name, value) { this.attributes[name] = value; }
}
const document = {
  createElement: tag => new Element(tag),
  createTextNode: text => new TextNode(text),
};
const sandbox = { window: { Studio: {} }, document, Node, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const { h, append, setStyle } = sandbox.window.Studio;
const listener = () => {};
const button = h("button", {
  class: "button", disabled: true, hidden: false, value: 0,
  dataset: { row: "7" }, style: { width: "12px", "--tone": "quiet" },
  onclick: listener, "aria-label": "Save", "data-empty": true,
}, "Save");
const nested = h("span", { class: "nested", text: "child" });
const parent = new Element("div");
const returned = append(parent, "before", 0,
  [nested, null, false, "", ["two", 3]], undefined, "after");
const describe = node => node instanceof TextNode ? node.text : {
  tag: node.tag, children: node.children.map(describe),
};
const many = new Element("div");
append(many, Array.from({ length: 300 }, (_, index) => index % 2 ? `text${index}` : index));
const empty = new Element("div");
append(empty, null, [], false, "", undefined);
setStyle(button, null);
console.log(JSON.stringify({
  button: {
    className: button.className, disabled: button.disabled, hidden: button.hidden,
    value: button.value, dataset: button.dataset, width: button.style.width,
    tone: button.style["--tone"], click: button.listeners.click === listener,
    attributes: button.attributes, children: button.children.map(describe),
  },
  nested: describe(nested), returned: returned === parent,
  children: parent.children.map(describe), appendCalls: parent.appendCalls,
  manyCalls: many.appendCalls, manyChildren: many.children.map(node => node.text),
  emptyCalls: empty.appendCalls,
}));
"""
    result = node_script(script, WEB / "js/dom.js")
    assert result["button"] == {
        "className": "button", "disabled": True, "value": 0,
        "dataset": {"row": "7"}, "width": "12px", "tone": "quiet",
        "click": True, "attributes": {"aria-label": "Save", "data-empty": ""},
        "children": ["Save"],
    }
    assert result["nested"] == {"tag": "span", "children": []}
    assert result["returned"] is True
    assert result["children"] == [
        "before", "0", {"tag": "span", "children": []}, "two", "3", "after",
    ]
    assert result["appendCalls"] == 1
    assert result["manyCalls"] <= 3
    assert result["manyChildren"] == [
        f"text{index}" if index % 2 else str(index) for index in range(300)
    ]
    assert result["emptyCalls"] == 0


def test_native_dom_append_never_receives_an_array_as_one_argument():
    direct_map = re.compile(r"\.append\(\s*(?!\.\.\.)[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*\.map\(")
    for source in WEB.glob("js/**/*.js"):
        text = source.read_text(encoding="utf-8")
        assert not direct_map.search(text), f"Spread mapped children in {source.relative_to(WEB)}"
        assert not re.search(r"\.append\(\s*\(", text), f"Spread grouped array children in {source.relative_to(WEB)}"


def test_css_uses_tokens_and_web_assets_use_standard_names():
    for source in WEB.glob("css/*.css"):
        if source.name == "tokens.css":
            continue
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b", source.read_text(encoding="utf-8")), source.name
    for source in WEB.glob("**/*"):
        if source.is_file():
            assert source.suffix in {".js", ".css", ".html", ".svg", ".png", ".wasm",
                                    ".webmanifest", ".c"}
            assert re.fullmatch(r"[a-z0-9.-]+", source.name), source.name


def test_studio_ships_an_installable_app_shell(tmp_path):
    page = render_index()
    assert '<link rel="manifest" href="/manifest.webmanifest">' in page
    assert 'id="app-theme-color" name="theme-color"' in page
    assert 'name="apple-mobile-web-app-capable" content="yes"' in page
    assert '<link rel="apple-touch-icon" href="/img/icon-180.png">' in page
    manifest_record = read_asset("/manifest.webmanifest")
    assert manifest_record and manifest_record[1] == "application/manifest+json; charset=utf-8"
    manifest = json.loads(manifest_record[0])
    assert manifest["name"] == "Mariana Studio"
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/"
    sizes = set()
    for icon in manifest["icons"]:
        record = read_asset(icon["src"])
        assert record and record[1] == "image/png", icon["src"]
        body = record[0]
        assert body.startswith(b"\x89PNG\r\n\x1a\n")
        width = int.from_bytes(body[16:20], "big")
        height = int.from_bytes(body[20:24], "big")
        assert f"{width}x{height}" == icon["sizes"]
        sizes.add(icon["sizes"])
    assert {"192x192", "512x512"} <= sizes
    worker, content_type = read_asset("/sw.js")
    assert content_type.startswith("text/javascript")
    assert b"skipWaiting" in worker and b"fetch" in worker
    boot = (WEB / "js/boot.js").read_text(encoding="utf-8")
    assert 'navigator.serviceWorker.register("/sw.js")' in boot
    with studio(tmp_path) as (_, base):
        with urllib.request.urlopen(base + "/manifest.webmanifest", timeout=15) as response:
            assert response.headers["Content-Type"].startswith("application/manifest+json")
        with urllib.request.urlopen(base + "/sw.js", timeout=15) as response:
            assert response.status == 200 and response.read()


def test_static_assets_are_served_with_csp_and_cannot_escape(tmp_path):
    assert read_asset("/views/home.html") is None
    assert read_asset("/../pyproject.toml") is None
    assert read_asset("/js/../views/home.html") is None
    assert not (WEB / "views/chat.html").exists()
    assert not (WEB / "js/views/chat.js").exists()
    assert not (WEB / "js/artifacts.js").exists()
    assert read_asset("/js/dom.js")[1].startswith("text/javascript")
    with studio(tmp_path) as (_, base):
        with urllib.request.urlopen(base + "/", timeout=15) as response:
            page = response.read().decode()
            assert response.headers["Content-Security-Policy"] == CONTENT_SECURITY_POLICY
            assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert "Mariana Studio" in page and 'id="ide-view"' in page
        for asset in ("/js/views/agents.js", "/js/views/ide.js", "/js/editor.js", "/js/highlight.js",
                      "/css/views.css", "/css/ide.css", "/img/favicon.svg"):
            with urllib.request.urlopen(base + asset, timeout=15) as response:
                assert response.status == 200 and response.read()


def test_swarm_normalizes_a_stored_mission_and_watch_snapshots_keep_changed_files():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const swarm = sandbox.window.Studio.swarm;
const stored = swarm.applySnapshot({
  todos: {
    steps: [{id: "t1", text: "Read", status: "done"},
            {id: "t2", text: "Verify", status: "active"}],
    total: 3, done: 1, counts: {active: 1, pending: 1},
  },
  meta: {changedFiles: ["out.md"]},
}, {});
const snapshot = swarm.applySnapshot(swarm.create(), {
  changed_files: ["report.md", "notes.md"],
});
console.log(JSON.stringify({
  todos: stored.todos.map(step => step.id),
  total: stored.progress.total,
  done: stored.progress.done,
  active: stored.progress.counts.active,
  storedFiles: stored.meta.changedFiles,
  snapshotFiles: snapshot.meta.changedFiles,
}));
"""
    result = node_script(script, WEB / "js/swarm.js")
    assert result == {
        "todos": ["t1", "t2"], "total": 3, "done": 1, "active": 1,
        "storedFiles": ["out.md"], "snapshotFiles": ["report.md", "notes.md"],
    }


def test_the_event_stream_reports_a_truncated_reply():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = {
  window: { Studio: {} }, console, TextDecoder, TextEncoder, fetch: null,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const Studio = sandbox.window.Studio;
function response(chunks) {
  const encoder = new TextEncoder();
  let index = 0;
  return {
    ok: true,
    headers: { get: () => "text/event-stream" },
    body: {
      getReader() {
        return {
          async read() {
            if (index >= chunks.length) return { done: true };
            return { done: false, value: encoder.encode(chunks[index++]) };
          },
        };
      },
    },
  };
}
async function run(chunks) {
  sandbox.fetch = async () => response(chunks);
  const seen = [];
  const outcome = await Studio.stream("/api/ide/workspaces/ws/runs/run/events", {}, {
    onEvent: event => seen.push(event.type),
  });
  return { terminal: outcome.terminal, seen };
}
(async () => {
  const truncated = await run(['data: {"type":"delta","text":"hi"}\n']);
  const complete = await run(['data: {"type":"done","reply":"ok"}\n\n']);
  const trailing = await run(['data: {"type":"done","reply":"ok"}\n']);
  console.log(JSON.stringify({ truncated, complete, trailing }));
})().catch(error => { console.error(error); process.exit(1); });
"""
    result = node_script(script, WEB / "js/api.js")
    assert result["truncated"] == {"terminal": False, "seen": ["delta"]}
    assert result["complete"] == {"terminal": True, "seen": ["done"]}
    assert result["trailing"] == {"terminal": True, "seen": ["done"]}

def test_skills_marketplace_is_assembled_with_a_review_gate():
    page = render_index()
    for dom_id in ("skills-view", "skills-tabs", "skills-installed",
                   "skills-marketplace", "skills-installed-grid",
                   "skills-marketplace-grid", "skills-merge-bar"):
        assert f'id="{dom_id}"' in page, dom_id
    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert scripts.index("/js/views/agents.js") < scripts.index("/js/views/skills.js")
    assert scripts.index("/js/views/skills.js") < scripts.index("/js/boot.js")
    source = (WEB / "js/views/skills.js").read_text(encoding="utf-8")
    for marker in ("/api/skills", "Review & load", "verdict", "Security:",
                   "improve", "evaluate", "/merge", "skills-flag"):
        assert marker in source, marker
    css = (WEB / "css/views.css").read_text(encoding="utf-8")
    for marker in (".skills-grid", ".skills-card", ".skills-flag", ".skills-preview"):
        assert marker in css, marker
    assert "<!-- include views/skills.html -->" not in page


def test_ide_saves_watch_reloads_and_background_runs_are_state_safe():
    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const sent = Studio.editor.encodeEol(tab.content",
        "if (current === sent)",
        "if (!startedDirty && tab.dirty)",
        "const data = tab.kind === \"text\" && !tab.partial",
        "const view = activeWorkspaceView(project);",
        "async function openFile(path, line, target)",
        "openFile(path, 0, project)",
        "openFile(result.path, 0, project)",
        "project.sessionToken !== sessionToken",
        "++project.searchToken",
        "function detachLive(project)",
        "const hadLive = Boolean(project.live);",
        "\"ide-recent-\"",
        "if (project && !isActive(project)) return;",
    ):
        assert marker in ide, marker


def test_highlight_nests_embedded_languages():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const H = sandbox.window.Studio.highlight;
function lines(values, language) {
  let state = null;
  return values.map(line => {
    const result = H.scanLine(line, state, language);
    state = result.state;
    return result.tokens.map(token => [line.slice(token.start, token.end), token.type]);
  });
}
const json = lines(["<script type=\"application/json\">", "{\"a\": true}", "</script>"], "markup");
const style = lines(["<div style=\"color: red\" onclick=\"go(1)\">x</div>"], "markup")[0];
const template = lines(["const page = html`<div class=\"a\">", "  ${name}", "</div>`;"], "javascript");
const jsx = lines(["const item = <Card title=\"x\">", "  {value}", "</Card>;"], "jsx");
const markdown = lines(["```html", "<script>", "const x = 1;", "</script>", "```"], "markdown");
console.log(JSON.stringify({
  jsonTypes: json[1].map(item => item[1]),
  jsonProperty: json[1].some(item => item[0] === "\"a\"" && item[1] === "property"),
  styleHasCss: style.some(item => item[0] === "color" && item[1] === "type"),
  onclickHasJs: style.some(item => item[0] === "go" && item[1] === "function"),
  templateTag: template[0].some(item => item[0] === "div" && item[1] === "tag"),
  templateExpression: template[1].some(item => item[0] === "${" && item[1] === "operator")
    && template[1].some(item => item[0] === "name" && item[1] === null),
  jsxTag: jsx[0].some(item => item[0] === "Card" && item[1] === "tag"),
  jsxAttr: jsx[0].some(item => item[0] === "title" && item[1] === "attr"),
  jsxExpression: jsx[1].some(item => item[0] === "value" && item[1] === null),
  markdownScript: markdown[2].some(item => item[0] === "const" && item[1] === "keyword"),
}));
"""
    result = node_script(script, WEB / "js/highlight.js")
    assert result == {
        "jsonTypes": ["property", "operator", "constant"],
        "jsonProperty": True,
        "styleHasCss": True,
        "onclickHasJs": True,
        "templateTag": True,
        "templateExpression": True,
        "jsxTag": True,
        "jsxAttr": True,
        "jsxExpression": True,
        "markdownScript": True,
    }


def test_panel_collapse_button_switches_icon_and_label():
    script = r"""
const fs = require("fs"), vm = require("vm");
class ClassList {
  constructor() { this.values = new Set(); }
  toggle(name, force) {
    const on = force === undefined ? !this.values.has(name) : Boolean(force);
    if (on) this.values.add(name); else this.values.delete(name);
    return on;
  }
  add(...names) { for (const name of names) this.values.add(name); }
  remove(...names) { for (const name of names) this.values.delete(name); }
  contains(name) { return this.values.has(name); }
}
class Element {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.attrs = {};
    this.dataset = {};
    this.listeners = {};
    this.classList = new ClassList();
    this.style = {};
    this.title = "";
    this.textContent = "";
    this.parentNode = null;
    this.nextSibling = null;
  }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  append(...nodes) {
    for (const node of nodes) {
      if (!node) continue;
      node.parentNode = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  addEventListener(type, handler) {
    (this.listeners[type] = this.listeners[type] || []).push(handler);
  }
  removeEventListener() {}
  querySelector(selector) {
    if (selector === ".ide-browser-head") return this.header || null;
    return null;
  }
  querySelectorAll() { return []; }
  dispatch(type, event = {}) {
    for (const handler of this.listeners[type] || []) {
      handler({ currentTarget: this, target: this, preventDefault() {},
        stopPropagation() {}, ...event });
    }
  }
}
const store = {
  values: {},
  get(key, fallback) { return key in this.values ? this.values[key] : fallback; },
  set(key, value) { this.values[key] = value; },
};
const document = {
  body: new Element("body"),
  querySelector() { return null; },
  addEventListener() {},
  removeEventListener() {},
};
const window = {
  innerWidth: 1200,
  innerHeight: 800,
  Studio: {
    store,
    h(tag, attrs = {}, ...children) {
      const node = new Element(tag);
      for (const [key, value] of Object.entries(attrs || {})) {
        if (key === "class") String(value).split(/\s+/).filter(Boolean).forEach(name => node.classList.add(name));
        else if (key === "dataset") Object.assign(node.dataset, value);
        else if (key === "text") node.textContent = value;
        else if (key === "title") node.title = value;
        else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
        else if (value !== undefined && value !== null && value !== false) node.setAttribute(key, value);
      }
      node.append(...children);
      return node;
    },
    icon(name) {
      const node = new Element("svg");
      node.iconName = name;
      return node;
    },
  },
  addEventListener() {},
  removeEventListener() {},
};
const sandbox = { window, document, console, requestAnimationFrame: task => { task(); return 1; },
  cancelAnimationFrame() {}, setTimeout, clearTimeout };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const panel = new Element("section");
panel.id = "ide-browser";
const header = new Element("header");
panel.header = header;
sandbox.window.Studio.panels.attach(panel, {
  id: "ide-browser", title: "Browser", controls: ".ide-browser-head",
  minWidth: 240, minHeight: 160,
});
const button = header.children.find(child => child.getAttribute("aria-label") === "Collapse Browser");
const capture = () => ({
  icon: button.children[0] && button.children[0].iconName,
  label: button.getAttribute("aria-label"),
  expanded: button.getAttribute("aria-expanded"),
  collapsed: panel.classList.contains("panel-collapsed"),
});
const before = capture();
button.dispatch("click");
const after = capture();
button.dispatch("click");
const restored = capture();
console.log(JSON.stringify({ before, after, restored }));
"""
    result = node_script(script, WEB / "js/panel.js")
    assert result["before"] == {
        "icon": "chevron-down", "label": "Collapse Browser",
        "expanded": "true", "collapsed": False,
    }
    assert result["after"] == {
        "icon": "chevron-right", "label": "Expand Browser",
        "expanded": "false", "collapsed": True,
    }
    assert result["restored"] == {
        "icon": "chevron-down", "label": "Collapse Browser",
        "expanded": "true", "collapsed": False,
    }


def test_ide_transcript_loads_older_history_without_jumping_to_the_bottom():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const SCROLL_TOP_LOAD = 48;",
        "const MAX_TRANSCRIPT_DOM = 1000;",
        "function revealOlderEntries",
        "renderTranscript(project, { preserveScroll: metrics });",
        "const delta = root.scrollHeight - preserve.height;",
        "root.scrollTop = Math.max(0, preserve.top + delta);",
        "if (root.scrollTop <= SCROLL_TOP_LOAD)",
        "Load ${more} older",
    ):
        assert marker in source, marker


def test_ide_transcript_stays_pinned_when_layout_grows_but_pauses_on_reader_scroll():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
function fakeElement() {
  const classes = new Set();
  return {
    classList: { add(name) { classes.add(name); }, remove(name) { classes.delete(name); },
      toggle(name, on) { if (on === undefined ? !classes.has(name) : on) classes.add(name); else classes.delete(name); },
      contains(name) { return classes.has(name); } },
    dataset: {}, style: {}, children: [], childElementCount: 0,
    append(...items) { this.children.push(...items); }, appendChild(item) { this.children.push(item); },
    replaceChildren(...items) { this.children = [...items]; }, prepend() {}, remove() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, removeAttribute() {},
    hasAttribute() { return false; }, focus() {}, select() {}, blur() {}, click() {},
    contains() { return false; }, closest() { return null; }, getAttribute() { return ""; },
    scrollIntoView() {}, scrollTo() {}, value: "", textContent: "", title: "",
    hidden: false, disabled: false, scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    offsetWidth: 0, offsetHeight: 0, open: false,
  };
}
const root = fakeElement();
const latest = fakeElement();
const top = fakeElement();
const user = fakeElement();
const elements = { "ide-transcript": root, "ide-scroll-latest": latest,
  "ide-scroll-top": top, "ide-scroll-user": user };
const Studio = {
  store: { get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; }, remove(key) { delete stored[key]; }, removePrefix() {} },
  ui: { render() {}, selectOptions() {}, fillModels() {},
    empty() { return fakeElement(); }, loading() { return fakeElement(); },
    button() { return fakeElement(); }, badge() { return fakeElement(); } },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return fakeElement(); },
  $(id) { return elements[id] || fakeElement(); },
  api() { return Promise.resolve({}); },
  format: {}, icon() { return fakeElement(); }, toast() {},
  confirm() { return Promise.resolve(true); }, subscribe() { return { close() {} }; },
  markdown: {}, models: { ensure() { return Promise.resolve(); } },
};
const clock = { now: 1000 };
const performance = { now: () => clock.now };
const window = { Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { fn(); return 1; } };
const document = { body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {}, hidden: true,
  contains() { return false; }, activeElement: null };
const sandbox = { window, document, console, Studio, performance, Map, Set, Proxy, Promise,
  setTimeout, clearTimeout, clearInterval,
  requestAnimationFrame: window.requestAnimationFrame, cancelAnimationFrame() {}, navigator: {} };
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { state, ensureWorkspace, addAgentTab, handleTranscriptScroll,
    noteTranscriptScrollInput, toolSummary };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
api.state.info = { workspaces: [{ id: "ws-a", name: "A" }] };
const base = api.ensureWorkspace("ws-a");
base.loaded = true;
const view = api.addAgentTab("ws-a");
api.state.projects = ["ws-a"];
api.state.active = view.viewId;
view.session = { id: "s", transcript: [], changes: {} };

clock.now = 5000;
view.followOutput = true;
root.scrollHeight = 1000; root.scrollTop = 400; root.clientHeight = 400;
api.handleTranscriptScroll(view);
const layoutGrowth = { follows: view.followOutput === true, pinned: root.scrollTop === 1000 };

clock.now = 7000;
root.scrollHeight = 1000; root.scrollTop = 300; root.clientHeight = 400;
api.noteTranscriptScrollInput(view);
api.handleTranscriptScroll(view);
const readerPaused = { paused: view.followOutput === false, stayed: root.scrollTop === 300 };

clock.now = 8000;
root.scrollHeight = 1000; root.scrollTop = 600; root.clientHeight = 400;
api.handleTranscriptScroll(view);
const backAtBottom = { follows: view.followOutput === true };
const past = api.toolSummary({ tool: "file.read", input: { path: "notes.md" },
  output: { path: "notes.md", start_line: 620, end_line: 448, total_lines: 448, content: "" } });
const empty = api.toolSummary({ tool: "file.read", input: { path: "notes.md" },
  output: { path: "notes.md", start_line: 1, end_line: 0, total_lines: 0, content: "" } });
const normal = api.toolSummary({ tool: "file.read", input: { path: "notes.md" },
  output: { path: "notes.md", start_line: 1, end_line: 20, total_lines: 200, content: "x" } });

console.log(JSON.stringify({ layoutGrowth, readerPaused, backAtBottom,
  summaries: { past, empty, normal } }));
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "layoutGrowth": {"follows": True, "pinned": True},
        "readerPaused": {"paused": True, "stayed": True},
        "backAtBottom": {"follows": True},
        "summaries": {
            "past": "notes.md · past line 448",
            "empty": "notes.md · empty file",
            "normal": "notes.md · lines 1–20",
        },
    }
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function handleTranscriptScroll", "function watchTranscriptLayout",
        "new ResizeObserver", "new MutationObserver", "watchTranscriptLayout();",
        'transcriptRoot.addEventListener("wheel"', "scrollInputAt",
    ):
        assert marker in source, marker


def test_shortcuts_include_shift_with_alt_combos():
    script = r"""
const fs = require("fs"), vm = require("vm");
const document = { addEventListener(type, handler) { this.handler = handler; }, hidden: false };
const sandbox = { window: { Studio: {} }, document, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const Studio = sandbox.window.Studio;
let count = 0, prevented = 0;
Studio.shortcut("alt+shift+a", () => { count += 1; });
document.handler({ key: "A", ctrlKey: false, metaKey: false, altKey: true,
  shiftKey: true, target: {}, preventDefault() { prevented += 1; } });
console.log(JSON.stringify({ count, prevented }));
"""
    result = node_script(script, WEB / "js/events.js")
    assert result == {"count": 1, "prevented": 1}


def test_ide_thread_search_slash_commands_and_compact_banner_are_wired():
    page = render_index()
    for dom_id in ("ide-thread-search", "ide-thread-search-input",
                   "ide-thread-search-count", "ide-thread-search-prev",
                   "ide-thread-search-next", "ide-thread-search-close",
                   "ide-compact-banner", "ide-slash-menu", "ide-scroll-user"):
        assert f'id="{dom_id}"' in page, dom_id
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function openThreadSearch", "function closeThreadSearch",
        "function runThreadSearch", "function stepThreadSearch",
        "function threadSearchRanges", "CSS.highlights", "ide-search-hit",
        "function scrollToRecentPrompt", 'Studio.shortcut("mod+f"',
        'Studio.shortcut("f3"', "clearThreadSearchHighlights",
        "SLASH_COMMANDS", '"/compact"', '"/new"', '"/summary"', '"/help"',
        "function showSlashMenu", "function hideSlashMenu",
        "function renderSlashMenu", "function moveSlashSelection",
        "function chooseSlashCommand", "ide-slash-option-",
        "function compactProject", "function compactBannerInfo",
        "function renderCompactBanner", "ide-compact-banner",
        "auto_consolidate_percent", "compactDismissed", "New from summary",
        "Compact now",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        "::highlight(ide-thread-search)", ".ide-entry.ide-search-hit.active",
        ".ide-compact-banner", ".ide-slash-menu", ".ide-slash-item",
        ".ide-slash-code", ".ide-slash-hint",
    ):
        assert marker in css, marker


def test_ide_edits_activity_bar_keeps_one_thread_scroll_and_zed_parity():
    page = render_index()
    transcript = page.index('id="ide-transcript"')
    wrap = page.index('class="ide-transcript-wrap"')
    edits = page.index('id="ide-change-review"')
    compose = page.index('<div class="ide-compose">')
    assert wrap < transcript < edits < compose
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "editsExpanded: false", "REVIEW_LOAD_TIMEOUT = 8000",
        "function diffLoadingBars", "function reviewErrorNotice",
        "function editedFileRow", "function openReviewDialog",
        "function refreshReviewDialog", "function resetReviewState",
        'text: "Edits"', '"Review Changes"',
        'text: "Reject All"', 'text: "Keep All"',
        "Wait until file edits are complete.", "No changes to review",
        "Continue Iterating", "Agent changes rejected",
        "diffLoadingBars(\"Preparing changes\")",
    ):
        assert marker in source, marker
    assert "Loading diff…" not in source
    assert "Studio.ui.loading(project.reviewLoading" not in source
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    review_rules = re.findall(r"\.ide-change-review\s*\{([^}]*)\}", css, re.S)
    assert review_rules
    for body in review_rules:
        assert "max-height: 44%" not in body and "max-height: 42%" not in body
        assert "max-height: 36%" not in body and "overflow: auto" not in body
    assert any("contain: layout paint" in body for body in review_rules)
    list_rule = re.search(r"\.ide-agent \.ide-change-list[^{]*\{([^}]*)\}", css, re.S)
    assert list_rule and "max-height: 10rem" in list_rule.group(1)
    assert "overflow-y: auto" in list_rule.group(1)
    diff_rules = re.findall(r"\.ide-agent \.ide-diff\s*,[^{]*\{([^}]*)\}", css, re.S)
    assert diff_rules and any("max-height: none" in body and "overflow-y: hidden" in body
                              for body in diff_rules)
    assert "max-height: 340px" not in css and "max-height: 190px" not in css


def test_ide_review_loader_is_bounded_and_edits_bar_matches_zed_actions():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
const elements = new Map();
let apiHandler = () => Promise.resolve({});
let activeElement = null;
const timers = new Map();
let timerSeq = 1;
function setTimeoutStub(fn, ms) { const id = timerSeq++; timers.set(id, { fn, ms: Number(ms) || 0 }); return id; }
function clearTimeoutStub(id) { timers.delete(id); }
function runTimers(max) {
  for (const [id, item] of Array.from(timers.entries())) {
    if (item.ms <= max) { timers.delete(id); item.fn(); }
  }
}
function flatten(value, out) {
  if (value === null || value === undefined || value === false || value === "") return out;
  if (Array.isArray(value)) { value.forEach(item => flatten(item, out)); return out; }
  if (value && value.nodeType === 11) { value.children.forEach(item => flatten(item, out)); return out; }
  out.push(value);
  return out;
}
function matches(node, selector) {
  if (!node || node.nodeType !== 1) return false;
  if (selector.startsWith(".")) return node.classList.contains(selector.slice(1));
  if (selector.startsWith("#")) return node.id === selector.slice(1);
  const match = /^([a-zA-Z0-9-]+)?(\.[\w-]+)?$/.exec(selector);
  return Boolean(match) && (!match[1] || node.tag === match[1])
    && (!match[2] || node.classList.contains(match[2].slice(1)));
}
function walk(node, out) {
  for (const child of node.children || []) {
    if (child && child.nodeType === 1) { out.push(child); walk(child, out); }
  }
  return out;
}
function select(root, selector) {
  let current = [root];
  for (const part of selector.trim().split(/\s+/)) {
    const next = [];
    for (const base of current) {
      for (const node of walk(base, [])) {
        if (matches(node, part) && !next.includes(node)) next.push(node);
      }
    }
    current = next;
  }
  return current;
}
function makeNode(tag, attrs, ...children) {
  const classes = new Set();
  if (attrs && attrs.class) String(attrs.class).split(/\s+/).filter(Boolean).forEach(name => classes.add(name));
  const node = {
    tag, nodeType: 1, attrs: { ...(attrs || {}) }, children: [], parentNode: null,
    textContent: attrs && attrs.text !== undefined ? String(attrs.text) : "",
    id: attrs && attrs.id !== undefined ? String(attrs.id) : "",
    title: attrs && attrs.title !== undefined ? String(attrs.title) : "",
    disabled: Boolean(attrs && attrs.disabled),
    hidden: Boolean(attrs && attrs.hidden),
    open: Boolean(attrs && attrs.open),
    dataset: { ...(attrs && attrs.dataset || {}) },
    onclick: attrs && typeof attrs.onclick === "function" ? attrs.onclick : null,
    focused: false,
    classList: {
      contains(name) { return classes.has(name); },
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
      toggle(name, force) {
        const on = force === undefined ? !classes.has(name) : Boolean(force);
        if (on) classes.add(name); else classes.delete(name);
        return on;
      },
    },
    get className() { return Array.from(classes).join(" "); },
    get lastChild() { return this.children.length ? this.children[this.children.length - 1] : null; },
    append(...items) {
      for (const item of flatten(items, [])) {
        if (item && typeof item === "object") item.parentNode = node;
        node.children.push(item);
      }
      return node;
    },
    prepend(...items) { node.children.unshift(...flatten(items, [])); },
    replaceChildren(...items) {
      node.children = flatten(items, []);
      for (const item of node.children) if (item && typeof item === "object") item.parentNode = node;
    },
    insertBefore(item, reference) {
      const index = node.children.indexOf(reference);
      if (index >= 0) node.children.splice(index, 0, item); else node.children.push(item);
    },
    remove() { if (node.parentNode) node.parentNode.children = node.parentNode.children.filter(item => item !== node); },
    setAttribute(name, value) { node.attrs[name] = String(value); if (name === "id") node.id = String(value); },
    getAttribute(name) { return name in node.attrs ? String(node.attrs[name]) : ""; },
    querySelector(selector) { return select(node, selector)[0] || null; },
    querySelectorAll(selector) { return select(node, selector); },
    closest(selector) {
      let current = node;
      while (current) { if (matches(current, selector)) return current; current = current.parentNode; }
      return null;
    },
    contains(other) {
      if (other === node) return true;
      return node.children.some(child => child && typeof child.contains === "function" && child.contains(other));
    },
    focus() { activeElement = node; node.focused = true; },
    blur() { if (activeElement === node) activeElement = null; },
    addEventListener(type, fn) { if (type === "click") node.onclick = fn; },
    removeEventListener() {}, click() { if (node.onclick) node.onclick({}); },
    scrollIntoView() {}, scrollTo() {}, select() {},
    style: {}, scrollTop: 0, scrollHeight: 0, clientHeight: 0,
  };
  node.append(...children);
  return node;
}
function flattenValue(value) { return Array.isArray(value) ? flatten(value, []) : [value]; }
function textOf(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  let text = value.textContent || "";
  for (const child of value.children || []) {
    if (child && typeof child === "object") text += " " + textOf(child);
  }
  return text;
}
function buttonWith(root, label) {
  return select(root, "button").find(item => textOf(item).replace(/\s+/g, " ").trim() === label) || null;
}
const document = {
  body: makeNode("body"), hidden: false, activeElement: null,
  createElement(tag) { return makeNode(tag); },
  createElementNS(ns, tag) { return makeNode(tag); },
  createTextNode(text) { return { nodeType: 3, textContent: String(text), children: [] }; },
  createDocumentFragment() { return { nodeType: 11, children: [], append(...items) { this.children.push(...flatten(items, [])); } }; },
  querySelector() { return null; }, querySelectorAll() { return []; },
  getElementById(id) { return elements.get(id) || null; },
  addEventListener() {}, removeEventListener() {},
  contains() { return false; },
};
Object.defineProperty(document, "activeElement", { get() { return activeElement; } });
const element = id => {
  if (!elements.has(id)) elements.set(id, makeNode("div", { id }));
  return elements.get(id);
};
const Studio = {
  store: {
    get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; },
    remove(key) { delete stored[key]; }, removePrefix() {},
  },
  ui: {
    render(root, ...children) { if (root) root.replaceChildren(...children); return root; },
    empty(options) {
      return makeNode("div", { class: "empty" }, makeNode("h3", { text: options && options.title || "" }),
        makeNode("p", { text: options && options.text || "" }), ...(options && options.actions || []));
    },
    button(label, options = {}) {
      const node = makeNode("button", { class: "button", text: label, ...options });
      return node;
    },
    badge(text, tone) { return makeNode("span", { class: `badge ${tone || ""}`, text }); },
    loading(text) { return makeNode("div", { class: "loading", text }); },
    liveClock() { return makeNode("span", { class: "live-clock", text: "0:00" }); },
    selectOptions() {}, fillModels() {},
  },
  views: { register(name, view) { Studio.__view = view; } },
  h(tag, attrs, ...children) { return makeNode(tag, attrs, ...children); },
  $: element,
  api(...args) { return apiHandler(...args); },
  format: {
    ago() { return "now"; }, seconds(value) { return `${value}s`; },
    compact(value) { return String(value); }, number(value) { return String(value); },
    duration(value) { return `${value || 0}s`; }, title(value) { return String(value); },
  },
  icon(name, cls) { return makeNode("svg", { class: cls || "", "data-icon": name }); },
  toast(message, kind) {
    const item = makeNode("div", { class: `toast ${kind || "info"}`, text: message });
    item.append(makeNode("span", { class: "toast-text", text: message }),
      makeNode("button", { class: "icon-button small" }));
    return item;
  },
  confirm() { return Promise.resolve(true); },
  subscribe() { return { close() {} }; },
  query() { return ""; }, markdown: {}, models: { ensure() { return Promise.resolve(); } },
  agentOutput: {
    diffStats(text) {
      const lines = String(text || "").split("\n");
      return { added: lines.filter(line => line.startsWith("+")).length,
        removed: lines.filter(line => line.startsWith("-")).length };
    },
    diffRows(text, limit) {
      return String(text || "").split("\n").slice(0, limit || 500).map(line => ({
        kind: line.startsWith("+") ? "add" : line.startsWith("-") ? "del"
          : line.startsWith("@@") ? "hunk" : "context",
        text: line.replace(/^[+-]/, ""),
      }));
    },
    reasoningText(value) { return String(value || ""); },
    guessLanguage() { return "text"; },
  },
  highlight: { resolve() { return "text"; }, hasGrammar() { return false; } },
  overlay: {
    modal(options) {
      const handle = {
        dialog: { open: true, close() { handle.dialog.open = false; } },
        body: makeNode("div", { class: "dialog-body" }),
        footer: makeNode("div", { class: "dialog-footer" }),
        close() { handle.dialog.open = false; if (options.onClose) options.onClose(); },
      };
      return handle;
    },
  },
};
const window = {
  Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { fn(); return 1; },
};
const sandbox = {
  window, document, console, Studio, Map, Set, Proxy, Promise,
  setTimeout: setTimeoutStub, clearTimeout: clearTimeoutStub, clearInterval: clearTimeoutStub,
  requestAnimationFrame: window.requestAnimationFrame, cancelAnimationFrame() {},
  navigator: {}, performance: { now: () => 0 }, AbortController: undefined,
};
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { state, ensureWorkspace, addAgentTab, renderChangeReview,
    loadChangeReview, resetReviewState, reviewSignature, pendingChanges,
    openReviewDialog, renderReviewDialogBody, diffLoadingBars, reviewRequest,
    editedFileRow, changeReviewRow, activeProject, closeReviewDialog };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
const flush = async () => { for (let i = 0; i < 8; i += 1) await Promise.resolve(); };
(async () => {
  api.state.info = { workspaces: [{ id: "ws", name: "WS" }] };
  api.state.projects = ["ws"];
  const base = api.ensureWorkspace("ws");
  base.loaded = true;
  const view = api.addAgentTab("ws");
  api.state.active = view.viewId;
  view.followOutput = false;
  const change = { path: "src/app.py", added: 2, removed: 1, diff: "-old\n+new\n",
    existed: true, line: 1, tracked: true, deleted: false, truncated: false };
  view.session = { id: "s1", transcript: [], changes: { "src/app.py": { ...change } } };
  api.renderChangeReview(view);
  const root = element("ide-change-review");
  const summary = textOf(root).replace(/\s+/g, " ");
  const collapsed = {
    hidden: root.classList.contains("hidden"),
    edits: summary.includes("Edits"),
    count: summary.includes("1 file"),
    stats: summary.includes("+2") && summary.includes("−1"),
    noList: !root.querySelector(".ide-change-list"),
    rejectAll: Boolean(buttonWith(root, "Reject All")),
    keepAll: Boolean(buttonWith(root, "Keep All")),
    review: select(root, "button").some(item => item.getAttribute("aria-label") === "Review Changes"),
  };
  root.querySelector(".ide-change-toggle").onclick();
  const expanded = {
    flag: view.editsExpanded === true,
    row: Boolean(root.querySelector(".ide-change-row")),
    actions: ["Review", "Reject", "Keep"].every(label => Boolean(buttonWith(root, label))),
  };
  let deferred = {};
  deferred.promise = new Promise((resolve, reject) => { deferred.resolve = resolve; deferred.reject = reject; });
  apiHandler = () => deferred.promise;
  runTimers(200);
  const loading = view.reviewLoading === true;
  runTimers(8000);
  await flush();
  const timedOut = {
    cleared: view.reviewLoading === false,
    error: String(view.reviewError).includes("took too long"),
    keyed: view.reviewErrorKey === api.reviewSignature(view),
  };
  api.openReviewDialog(view);
  const dialogBody = view.reviewDialog.body;
  const fallback = {
    diff: Boolean(dialogBody.querySelector(".ide-diff")),
    retry: Boolean(buttonWith(dialogBody, "Retry")),
    noLoaderText: !textOf(dialogBody).includes("Loading diff…"),
  };
  deferred.resolve({ files: [{ path: "src/app.py" }] });
  await flush();
  const lateIgnored = view.reviewData === null;
  api.closeReviewDialog(view);
  api.resetReviewState(view);
  let staleDeferred = {};
  staleDeferred.promise = new Promise((resolve, reject) => { staleDeferred.resolve = resolve; staleDeferred.reject = reject; });
  apiHandler = () => staleDeferred.promise;
  const staleRequest = api.loadChangeReview(view, { force: true });
  await flush();
  const staleLoading = view.reviewLoading === true;
  view.session = { id: "s2", transcript: [], changes: {} };
  api.resetReviewState(view);
  staleDeferred.resolve({ files: [{ path: "old.py" }] });
  await staleRequest;
  await flush();
  const stale = { loading: staleLoading, cleared: view.reviewLoading === false,
    discarded: view.reviewData === null && view.reviewKey === "" };
  view.session = { id: "s3", transcript: [], changes: { "src/app.py": { ...change } } };
  view.editsExpanded = true;
  const reviewFile = { path: "src/app.py", hunks: [{ index: 0, header: "@@ -1 +1 @@",
    lines: ["-old\n", "+new\n"], new_start: 1, added: 1, removed: 1 }],
    accepted_hunks: [], added: 1, removed: 1, deleted: false, tracked: true, truncated: false };
  apiHandler = (path, options) => {
    const url = String(path || "");
    if (url.endsWith("/review")) return Promise.resolve({ files: [reviewFile] });
    if (url.includes("/changes/keep")) return Promise.resolve({ files: [] });
    return Promise.resolve({ session: { id: "s3", transcript: [], changes: {}, plan: [] } });
  };
  await api.loadChangeReview(view, { force: true });
  await flush();
  const reviewLoaded = Boolean(view.reviewData && view.reviewData.files.length === 1);
  api.renderChangeReview(view);
  const keepButton = buttonWith(root.querySelector(".ide-change-row"), "Keep");
  keepButton.onclick({ stopPropagation() {} });
  await flush();
  await flush();
  const kept = { hidden: root.classList.contains("hidden"), pending: api.pendingChanges(view).length === 0,
    changes: Object.keys(view.session.changes || {}).length === 0 };
  const bars = api.diffLoadingBars("Preparing changes");
  const skeleton = { bars: bars.children.length === 5, label: bars.getAttribute("aria-label") };
  view.session = { id: "s4", transcript: [], changes: { "empty.py": { path: "empty.py", added: 0,
    removed: 0, diff: "", existed: true, line: 0, tracked: false, deleted: false } } };
  api.resetReviewState(view);
  view.reviewLoading = true;
  api.openReviewDialog(view);
  const skeletonRow = view.reviewDialog.body;
  const loadingSkeleton = Boolean(skeletonRow.querySelector(".ide-diff-loading"))
    && skeletonRow.querySelectorAll(".ide-diff-loading-bar").length === 5;
  console.log(JSON.stringify({ collapsed, expanded, loading, timedOut, fallback,
    lateIgnored, stale, reviewLoaded, kept, skeleton, loadingSkeleton }));
})().catch(error => { console.error(error && error.stack || error); throw error; });
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "collapsed": {"hidden": False, "edits": True, "count": True, "stats": True,
                      "noList": True, "rejectAll": True, "keepAll": True, "review": True},
        "expanded": {"flag": True, "row": True, "actions": True},
        "loading": True,
        "timedOut": {"cleared": True, "error": True, "keyed": True},
        "fallback": {"diff": True, "retry": True, "noLoaderText": True},
        "lateIgnored": True,
        "stale": {"loading": True, "cleared": True, "discarded": True},
        "reviewLoaded": True,
        "kept": {"hidden": True, "pending": True, "changes": True},
        "skeleton": {"bars": True, "label": "Preparing changes"},
        "loadingSkeleton": True,
    }


def test_ide_inline_edit_retry_and_review_shortcuts_are_wired():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function editMessage(project, entry, article)", "ide-inline-edit",
        "Enter resends", "rewindTo: index", "ide-inline-edit-actions",
        "ide-inline-edit-hint", "function retryEntry", "userEntryBefore",
        "Retry Generation", "Regenerate Response",
        "function keepFocusedChange", "function rejectFocusedChange",
        "function keepAllChanges", "function rejectAllChanges",
        "function undoLastReject", "changes/undo-reject", "Undo reject",
        "function pendingChangeTarget", "dataset: { path, hunk: String(hunk.index) }",
        'Studio.shortcut("alt+y"', 'Studio.shortcut("mod+alt+y"',
        'Studio.shortcut("mod+alt+x"', 'Studio.shortcut("alt+shift+y"',
        'Studio.shortcut("alt+shift+z"', 'Studio.shortcut("alt+shift+u"',
        'Studio.shortcut("alt+shift+a"', 'Studio.shortcut("alt+shift+q"',
        'Studio.shortcut("alt+shift+x"', "answerActivePermission",
        "function activePermissionDialog", "Allow once (Shift+Alt+A)",
    ):
        assert marker in source, marker
    assert "pendingChanges(activeProject()).length" in source
    assert "Ctrl+Alt+Z" in source and "Reject in a focused review panel" in source


def test_ide_worktrees_thread_switching_navigation_and_polish_are_wired():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function otherSessions", "function cycleRecentThread",
        'Studio.shortcut("mod+alt+["', 'Studio.shortcut("mod+alt+]"',
        "function openWorktreePicker", "/api/ide/worktrees?workspace=",
        "New worktree", "New thread", "Create worktree",
        "function handleAgentNavigationKey", "Ctrl+Alt+PageUp / PageDown",
        "Ctrl+Alt+Shift+PageUp / PageDown", "Ctrl+Alt+Home / End",
        "Ctrl+Alt+Up / Down", "function scrollToRecentPrompt",
        "ide-scroll-user", "Copy Link", "Copy Code",
        "function setThreadEmptyState", "empty-thread", "thread-empty",
        "function cycleAgentMode", "function cycleAgentModel",
        "function cycleAgentEffort", "function toggleFastMode",
        'Studio.shortcut("mod+alt+m"', 'Studio.shortcut("mod+alt+l"',
        'Studio.shortcut("mod+alt+r"', 'Studio.shortcut("mod+alt+f"',
        "Search this conversation", "Keep focused change",
        "Reject focused change", "Undo last rejected change",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-agent.empty-thread .ide-transcript",
        ".ide-compose.thread-empty",
        ".ide-thinking-toggle:hover .icon, .ide-thinking-toggle:focus-visible .icon",
        ".ide-thinking-toggle .icon { flex: none; opacity: .55;",
    ):
        assert marker in css, marker


def test_ide_tool_cards_render_zed_style_status_results_and_subagents():
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const STREAMING_TOOLS = new Set", "TOOL_ELAPSED_MIN_SECONDS",
        "function toolElapsedText", "function toolTruncationText",
        "function toolOutputNotes", "function markdownOutput",
        "function openSubagentSession",
        "const streaming = STREAMING_TOOLS.has(entry.tool) || Boolean(entry.liveOutput);",
        "ide-tool-pending", "ide-tool-location", "ide-tool-warning-icon",
        "Copy command", "Open subagent",
        "Retried after a temporary failure",
        "Result shortened for the model",
        "entry.tool === \"code.verify\" || Array.isArray(output.checks)",
        "entry.tool === \"agent.delegate\"",
        "entry.tool === \"go_to_definition\"",
        "entry.tool === \"get_code_actions\" && Array.isArray(output.actions)",
        "entry.tool === \"skill.search\" && Array.isArray(output.skills)",
        "entry.tool === \"ask_user\"",
        "entry.tool === \"git.inspect\"",
        "startsWith(\"mcp:\")",
        "startsWith(\"browser.\")",
        "ide-tool-shell-meta", "exit ${code}", "timeout clamped to ${output.timeout}s",
        "output.stdout_truncated", "output.stderr_truncated", "output.next_start_line",
        "target.attempts = Math.max(1, Number(event.attempts) || 1)",
        "if (!entry.change) parts.append(outputDetails(\"Diff\"",
        "No definition found for",
        "Changed files · ${changed.length}",
        "Working tree clean.",
        "MCP ·", "openSubagentSession(subagent)",
        "function rawDetails(label, text, language = \"json\", options = {}) {\n    return h(\"details\", { class: \"ide-tool-io\", open: Boolean(options.open) },",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-tool-location.icon-button.small",
        ".ide-tool-warning-icon",
        ".ide-tool-pending",
        ".ide-tool-markdown",
        ".ide-tool-check > summary",
        ".ide-tool-skill, .ide-tool-commit",
        ".ide-tool-shell-meta",
    ):
        assert marker in css, marker


def test_ide_zed_parity_live_edit_stop_follow_reads_and_explorer_actions():
    page = render_index()
    assert 'id="i-crosshair"' in page
    assert "Track the agent&#x27;s location as it reads and edits files" in page or "Track the agent's location as it reads and edits files" in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const EDIT_TOOLS = new Set",
        'case "tool_preview": {',
        'case "tool_stop": {',
        'ide-tool-stop',
        "Stop this command and keep its output",
        "Stopped by the user; the command and its children were stopped.",
        'Studio.ui.badge("Interrupted edit", "warning")',
        "tools/${encodeURIComponent(entry.call)}/stop",
        "async function stopTool(project, entry)",
        "function toolFollowTarget(entry)",
        "async function followAgentToolResult(project, entry, event)",
        'entry.tool === "file.read"',
        'entry.tool === "go_to_definition" && output.found',
        "void followAgentToolResult(project, target, event);",
        "function revealActiveInExplorer(project, path)",
        "revealActiveInExplorer(project, path);",
        "function openTerminalAt(project, path)",
        'label: "Open in terminal"',
        'label: "Open folder in terminal"',
        '"ide-follow-agent": "crosshair"',
        'add("Toggle follow agent edits", "Action", "crosshair"',
        "tool_preview",
        "entry.stopping",
    ):
        assert marker in source, marker
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-entry.tool.interrupted",
        ".ide-entry.tool.stopped",
        ".ide-tool-stop.button.small",
    ):
        assert marker in css, marker


def test_ide_agent_tabs_assign_projects_and_keep_per_tab_state():
    page = render_index()
    for dom_id in ("ide-agent-tabs", "ide-agent-new-tab", "ide-agent-assign"):
        assert f'id="{dom_id}"' in page, dom_id
    assert 'aria-label="Agent tabs"' in page
    assert 'aria-label="Assign project to this agent tab"' in page
    source = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "const AGENT_FIELDS = new Set",
        "views: new Map(),",
        "workspaces: new Map(),",
        "agentTabs: [],",
        "new Proxy(base, {",
        "function ensureWorkspace(id)",
        "function createAgentView(base, descriptor)",
        "function addAgentTab(workspaceId, options = {})",
        "function assignViewToWorkspace(viewId, workspaceId)",
        "function renderAgentTabs()",
        "function cycleAgentTab(direction = 1)",
        "async function newAgentTab(workspaceId)",
        "async function closeAgentTab(viewId)",
        "async function activateView(viewId)",
        "function disposeWorkspace(workspaceId)",
        "function preferredWorkspaceView(workspaceId)",
        "function rememberAgentTabs()",
        'Studio.store.set("ide-agent-tabs"',
        'Studio.store.set("ide-active-agent-tab"',
        "projectDragWorkspace",
        "New agent tab for this project",
        "Assign active agent tab to this project",
        "Assign project to agent tab",
        "Open and assign",
        "agentTabMenu(event, tab)",
        "ide-project-count",
        "application/x-ide-workspace",
        "\"ide-agent-new-tab\": \"plus\"",
        "\"ide-agent-assign\": \"folder\"",
        "new Map()",
    ):
        assert marker in source, marker
    assert "state.data" not in source
    css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-agent-tabs-bar",
        ".ide-agent-tabs ",
        ".ide-agent-tab ",
        ".ide-agent-tab.drop-target",
        ".ide-agent-tab-project",
        ".ide-project-tab.dragging",
        ".ide-project-count",
    ):
        assert marker in css, marker


def test_ide_agent_view_state_isolates_conversations_and_shares_workspace_files():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
const Studio = {
  store: {
    get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; },
    remove(key) { delete stored[key]; },
    removePrefix() {},
  },
  ui: { render() {} },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return {}; }, $() { return null; }, api() { return Promise.resolve({}); },
  format: {}, icon() { return {}; },
};
const window = { Studio, addEventListener() {}, requestAnimationFrame(fn) { fn(); return 1; } };
const document = {
  body: { classList: { add() {}, remove() {}, toggle() {} } },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {},
};
const sandbox = { window, document, console, Studio, Map, Set, Proxy, Promise,
  setTimeout, clearTimeout, requestAnimationFrame: window.requestAnimationFrame };
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { state, ensureWorkspace, addAgentTab, createAgentView,
    viewsForWorkspace, preferredWorkspaceView, rememberAgentTabs, viewAlive };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
api.state.info = { workspaces: [{ id: "ws-a", name: "A" }] };
const base = api.ensureWorkspace("ws-a");
base.loaded = true;
const first = api.addAgentTab("ws-a", { sessionId: "s1" });
const second = api.addAgentTab("ws-a");
second.activePath = "shared.py";
first.draft = "part one";
second.draft = "part two";
first.sessionId = "s1";
second.sessionId = "";
base.activeViewId = second.viewId;
const preferred = api.preferredWorkspaceView("ws-a") === second;
api.state.active = first.viewId;
const activePreferred = api.preferredWorkspaceView("ws-a") === first;
api.state.projects = ["ws-a"];
api.rememberAgentTabs();
const tabs = stored["ide-agent-tabs"];
console.log(JSON.stringify({
  distinct: Boolean(first && second && first.viewId !== second.viewId),
  views: api.viewsForWorkspace("ws-a").length,
  sharedOpen: first.open === second.open && second.open === base.open,
  sharedActivePath: first.activePath === "shared.py",
  drafts: [first.draft, second.draft],
  sessions: [first.sessionId, second.sessionId],
  noWorkspaceDraft: !("draft" in base),
  preferred,
  activePreferred,
  alive: api.viewAlive(first),
  storedTabs: Array.isArray(tabs) ? tabs.length : 0,
  storedSession: tabs && tabs[0].session,
}));
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "distinct": True,
        "views": 2,
        "sharedOpen": True,
        "sharedActivePath": True,
        "drafts": ["part one", "part two"],
        "sessions": ["s1", ""],
        "noWorkspaceDraft": True,
        "preferred": True,
        "activePreferred": True,
        "alive": True,
        "storedTabs": 2,
        "storedSession": "s1",
    }


def test_ide_agent_tabs_guard_reassign_cleanup_and_cross_tab_state():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
const confirmations = [];
const toasts = [];
const subscriptions = [];
const apiCalls = [];
let confirmResult = true;
let apiHandler = () => Promise.resolve({});

function fakeElement() {
  const el = {
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    dataset: {}, style: {}, children: [], childElementCount: 0,
    append(...items) { el.children.push(...items); el.childElementCount = el.children.length; },
    appendChild(item) { el.append(item); },
    replaceChildren(...items) { el.children = [...items]; el.childElementCount = items.length; },
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, removeAttribute() {},
    hasAttribute() { return false; }, focus() {}, select() {}, blur() {}, click() {},
    contains() { return false; }, closest() { return null; }, getAttribute() { return ""; },
    remove() {}, scrollIntoView() {}, value: "", textContent: "", title: "",
    hidden: false, disabled: false, scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    offsetWidth: 0, offsetHeight: 0,
  };
  return el;
}

const Studio = {
  store: {
    get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; },
    remove(key) { delete stored[key]; },
    removePrefix() {},
  },
  ui: {
    render() {}, selectOptions() {}, fillModels() {},
    empty() { return fakeElement(); }, loading() { return fakeElement(); },
    button() { return fakeElement(); }, badge() { return fakeElement(); },
  },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return fakeElement(); },
  $() { return fakeElement(); },
  api(...args) { return apiHandler(...args); },
  format: { ago() { return ""; }, bytes() { return ""; } },
  icon() { return fakeElement(); },
  toast(message) { toasts.push(String(message)); },
  confirm(options) { confirmations.push(options); return Promise.resolve(confirmResult); },
  subscribe(url) {
    subscriptions.push(typeof url === "function" ? url() : url);
    return { close() {} };
  },
  markdown: {},
  models: { ensure() { return Promise.resolve(); } },
};
const window = {
  Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { fn(); return 1; },
};
const document = {
  body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {}, hidden: true,
  contains() { return false; }, activeElement: null,
};
const sandbox = {
  window, document, console, Studio, Map, Set, Proxy, Promise,
  setTimeout, clearTimeout, clearInterval,
  requestAnimationFrame: window.requestAnimationFrame,
  cancelAnimationFrame() {}, navigator: {},
};
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { state, ensureWorkspace, addAgentTab, createAgentView,
    viewsForWorkspace, preferredWorkspaceView, rememberAgentTabs, viewAlive, isActive,
    assignViewToWorkspace, regenerateTitle, deleteSession, disposeWorkspace,
    resumeRunningFeeds, loadSession };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;

(async () => {
  api.state.info = { workspaces: [{ id: "ws-a", name: "A" }, { id: "ws-b", name: "B" }] };
  api.state.projects = ["ws-a", "ws-b"];
  const baseA = api.ensureWorkspace("ws-a");
  const baseB = api.ensureWorkspace("ws-b");
  baseA.loaded = true;
  baseB.loaded = true;

  // Moving the last tab out of A creates a fresh tab for A and detaches the old proxy.
  const first = api.addAgentTab("ws-a");
  const firstId = first.viewId;
  api.state.active = "";
  const moved = await api.assignViewToWorkspace(firstId, "ws-b");
  const movedView = api.state.views.get(firstId);
  const replacement = api.viewsForWorkspace("ws-a")[0];
  const movedTab = api.state.agentTabs.find(tab => tab.id === firstId);
  api.state.active = firstId;
  const identity = {
    moved,
    noConfirm: confirmations.length === 0,
    newProxy: movedView !== first && Boolean(movedView),
    oldDead: api.viewAlive(first) === false && api.isActive(first) === false,
    newLive: api.viewAlive(movedView) === true && api.isActive(movedView) === true,
    oldWorkspaceKeepsTab: Boolean(replacement) && replacement.id === "ws-a",
    assigned: movedTab.workspace === "ws-b",
    targetHasTab: baseB.views.includes(firstId) && !baseA.views.includes(firstId),
  };
  api.state.active = "";

  // A tab with work asks before discarding it; cancelling keeps everything.
  const second = api.addAgentTab("ws-a");
  second.draft = "finish the parser";
  confirmResult = false;
  const kept = await api.assignViewToWorkspace(second.viewId, "ws-b");
  const cancelled = {
    result: kept === false,
    asked: confirmations.length === 1,
    mentionsBoth: /A/.test(confirmations[0].message) && /B/.test(confirmations[0].message),
    stillHome: api.state.views.get(second.viewId) === second
      && api.state.agentTabs.find(tab => tab.id === second.viewId).workspace === "ws-a",
    draftKept: second.draft === "finish the parser",
  };
  confirmResult = true;
  const movedSecond = await api.assignViewToWorkspace(second.viewId, "ws-b");
  const confirmed = {
    result: movedSecond === true,
    askedAgain: confirmations.length === 2,
    fresh: api.state.views.get(second.viewId).draft === "",
    assigned: api.state.agentTabs.find(tab => tab.id === second.viewId).workspace === "ws-b",
  };

  // The 16-tab cap blocks a move that would add a replacement tab.
  const extra = [];
  for (let index = 0; index < 13; index += 1) extra.push(api.addAgentTab("ws-b"));
  const soleA = api.viewsForWorkspace("ws-a")[0];
  soleA.draft = "keep me";
  const confirmCount = confirmations.length;
  const capped = await api.assignViewToWorkspace(soleA.viewId, "ws-b");
  const cap = {
    total: api.state.agentTabs.length,
    refused: capped === false,
    noDialog: confirmations.length === confirmCount,
    stayed: api.state.agentTabs.find(tab => tab.id === soleA.viewId).workspace === "ws-a",
    draftKept: soleA.draft === "keep me",
    toastMentionsCap: toasts.some(message => message.includes("16 agent tabs")),
  };

  // A late auto-title updates the tab strip data and persisted tab title.
  soleA.session = { id: "s-title", title: "Old title", transcript: [], changes: {} };
  soleA.sessionId = "s-title";
  baseA.sessions = [{ id: "s-title", title: "Old title" }];
  apiHandler = () => Promise.resolve({ session: {
    id: "s-title", title: "Fresh title", titled: true, updated: 2, transcript: [], changes: {},
  } });
  await api.regenerateTitle(soleA, "s-title", { quiet: true });
  const storedAfterTitle = stored["ide-agent-tabs"] || [];
  const title = {
    session: soleA.session.title,
    tabTitle: (storedAfterTitle.find(tab => tab.id === soleA.viewId) || {}).title,
  };

  // Deleting a conversation clears every tab that had it open and refuses while one is busy.
  const movedOther = api.state.views.get(second.viewId);
  const shared = () => ({ id: "s-del", title: "Shared", transcript: [], changes: {} });
  movedView.session = shared();
  movedView.sessionId = "s-del";
  movedOther.session = shared();
  movedOther.sessionId = "s-del";
  extra[0].sessionId = "s-del";
  extra[0].session = null;
  baseB.sessions = [{ id: "s-del", title: "Shared" }];
  apiHandler = (url, options) => {
    apiCalls.push({ url, method: (options && options.method) || "GET" });
    return Promise.resolve({});
  };
  movedOther.running = true;
  const beforeConfirm = confirmations.length;
  await api.deleteSession(movedView, "s-del");
  const busy = {
    refused: confirmations.length === beforeConfirm && apiCalls.length === 0,
    kept: Boolean(movedView.session) && Boolean(movedOther.session),
    toast: toasts.some(message => message.includes("Stop the active run")),
  };
  movedOther.running = false;
  confirmResult = true;
  await api.deleteSession(movedView, "s-del");
  const deleted = {
    called: apiCalls.some(call => call.method === "DELETE" && call.url.endsWith("/s-del")),
    sessionsGone: baseB.sessions.length === 0,
    firstCleared: movedView.session === null && movedView.sessionId === "",
    secondCleared: movedOther.session === null && movedOther.sessionId === "",
    thirdCleared: extra[0].sessionId === "",
  };

  // A saved conversation that no longer exists clears the tab's stale id.
  movedView.sessionId = "missing-session";
  apiHandler = () => Promise.reject({ status: 404, message: "Conversation not found" });
  await api.loadSession(movedView, "missing-session");
  const missing = { cleared: movedView.sessionId === "" };

  // Re-entering the IDE resumes every running tab's feed, once each.
  movedView.running = true;
  movedView.runId = "run-1";
  movedView.lastSeq = 4;
  movedOther.running = true;
  movedOther.runId = "run-2";
  movedOther.lastSeq = 7;
  api.resumeRunningFeeds();
  api.resumeRunningFeeds();
  const feeds = {
    count: subscriptions.length,
    hasFirst: subscriptions.some(url => url.includes("run-1") && url.includes("since=4")),
    hasSecond: subscriptions.some(url => url.includes("run-2") && url.includes("since=7")),
    bothLive: Boolean(movedView.feed) && Boolean(movedOther.feed),
  };

  // Disposing a workspace releases the tab's wake lock.
  let released = 0;
  soleA.wakeLock = { release() { released += 1; return Promise.resolve(); } };
  const activeClosed = api.disposeWorkspace("ws-a");
  const disposed = {
    notActive: activeClosed === false,
    released,
    removed: !api.state.views.has(soleA.viewId)
      && !api.state.workspaces.has("ws-a")
      && !api.state.projects.includes("ws-a"),
  };

  console.log(JSON.stringify({ identity, cancelled, confirmed, cap, title, busy, deleted, missing, feeds, disposed }));
})().catch(error => { console.error(error); process.exit(1); });
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "identity": {
            "moved": True,
            "noConfirm": True,
            "newProxy": True,
            "oldDead": True,
            "newLive": True,
            "oldWorkspaceKeepsTab": True,
            "assigned": True,
            "targetHasTab": True,
        },
        "cancelled": {
            "result": True,
            "asked": True,
            "mentionsBoth": True,
            "stillHome": True,
            "draftKept": True,
        },
        "confirmed": {
            "result": True,
            "askedAgain": True,
            "fresh": True,
            "assigned": True,
        },
        "cap": {
            "total": 16,
            "refused": True,
            "noDialog": True,
            "stayed": True,
            "draftKept": True,
            "toastMentionsCap": True,
        },
        "title": {"session": "Fresh title", "tabTitle": "Fresh title"},
        "busy": {"refused": True, "kept": True, "toast": True},
        "deleted": {
            "called": True,
            "sessionsGone": True,
            "firstCleared": True,
            "secondCleared": True,
            "thirdCleared": True,
        },
        "missing": {"cleared": True},
        "feeds": {"count": 2, "hasFirst": True, "hasSecond": True, "bothLive": True},
        "disposed": {"notActive": True, "released": 1, "removed": True},
    }


def test_ide_shared_workspace_ui_follows_the_active_agent_tab():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
const elements = new Map();
let apiHandler = () => Promise.resolve({});

function makeElement() {
  const classes = new Set();
  const el = {
    classList: {
      add(...names) { names.forEach(name => classes.add(name)); },
      remove(...names) { names.forEach(name => classes.delete(name)); },
      toggle(name, force) {
        const on = force === undefined ? !classes.has(name) : Boolean(force);
        if (on) classes.add(name); else classes.delete(name);
        return on;
      },
      contains(name) { return classes.has(name); },
    },
    dataset: {}, style: {}, children: [], childElementCount: 0,
    textContent: "", value: "", title: "", hidden: false, disabled: false,
    scrollTop: 0, scrollHeight: 0, clientHeight: 0, offsetWidth: 0, offsetHeight: 0,
    append(...items) {
      for (const item of items) el.children.push(item);
      el.childElementCount = el.children.length;
    },
    appendChild(item) { el.append(item); return item; },
    replaceChildren(...items) { el.children = [...items]; el.childElementCount = items.length; },
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, removeAttribute() {},
    hasAttribute() { return false; }, focus() {}, select() {}, blur() {}, click() {},
    contains() { return false; }, closest() { return null; }, getAttribute() { return ""; },
    remove() {}, scrollIntoView() {},
  };
  return el;
}
const element = id => {
  if (!elements.has(id)) elements.set(id, makeElement());
  return elements.get(id);
};
const Studio = {
  store: {
    get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; },
    remove(key) { delete stored[key]; },
    removePrefix() {},
  },
  ui: {
    render(target, ...items) {
      if (target && target.replaceChildren) target.replaceChildren(...items);
      return target || makeElement();
    },
    selectOptions() {}, fillModels() {},
    empty() { const el = makeElement(); el.classList.add("empty"); return el; },
    loading() { const el = makeElement(); el.classList.add("loading"); return el; },
    button() { return makeElement(); },
    badge() { return makeElement(); },
  },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return makeElement(); },
  $: element,
  api(...args) { return apiHandler(...args); },
  format: {
    ago() { return "now"; }, bytes() { return "0 B"; },
    compact(value) { return String(value); }, number(value) { return String(value); },
  },
  icon() { return makeElement(); },
  toast() {}, subscribe() { return { close() {} }; },
  query(params) {
    const pairs = Object.entries(params || {}).map(([key, value]) =>
      `${encodeURIComponent(key)}=${encodeURIComponent(String(value ?? ""))}`);
    return pairs.length ? `?${pairs.join("&")}` : "";
  },
  markdown: {}, models: { ensure() { return Promise.resolve(); } },
};
const window = {
  Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { fn(); return 1; },
};
const document = {
  body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {}, hidden: true,
  contains() { return false; }, activeElement: null,
  createTextNode(text) { return { nodeType: 3, textContent: String(text) }; },
};
const sandbox = {
  window, document, console, Studio, Map, Set, Proxy, Promise,
  setTimeout, clearTimeout, clearInterval,
  requestAnimationFrame: window.requestAnimationFrame,
  cancelAnimationFrame() {}, navigator: {},
};
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { state, ensureWorkspace, addAgentTab, activeWorkspaceView,
    appendTerminal, loadSessions, refreshTree, updateDiagnosticsBadge,
    activePermissionDialog };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;

(async () => {
  api.state.info = { shell_enabled: true, workspaces: [
    { id: "ws-a", name: "A" }, { id: "ws-b", name: "B" },
  ] };
  api.state.projects = ["ws-a", "ws-b"];
  const baseA = api.ensureWorkspace("ws-a");
  api.ensureWorkspace("ws-b");
  const first = api.addAgentTab("ws-a");
  const second = api.addAgentTab("ws-a");
  const other = api.addAgentTab("ws-b");
  api.state.active = second.viewId;
  const identity = {
    background: api.activeWorkspaceView(first) === second,
    active: api.activeWorkspaceView(second) === second,
    otherWorkspace: api.activeWorkspaceView(other) === null,
  };

  // A background tab's terminal output still updates the visible sibling tab.
  api.appendTerminal(first, "hello\n");
  const output = element("ide-terminal-output");
  const shown = () => output.children.map(item => item.textContent || "").join("");
  const terminalVisible = shown().includes("hello");
  api.state.active = other.viewId;
  api.appendTerminal(first, "background\n");
  const terminalHidden = !shown().includes("background")
    && String(baseA.terminalOutput).includes("background");
  api.state.active = second.viewId;

  // The shared session list and diagnostics badge refresh on the active sibling.
  apiHandler = url => Promise.resolve(url.endsWith("/sessions") ? { sessions: [
    { id: "s1", title: "Shared", updated: 10, turns: 2, active: false, pinned: false },
  ] } : {});
  await api.loadSessions(first);
  const sidebar = element("ide-sessions");
  const sessionsVisible = sidebar.childElementCount === 1;
  baseA.open = [{
    path: "a.py", kind: "text", diagnosticsStale: false,
    diagnostics: { issues: [{ severity: "error", message: "boom" }], errors: 1, warnings: 0 },
  }];
  baseA.activePath = "a.py";
  api.updateDiagnosticsBadge(first);
  const problems = element("ide-status-problems");
  const diagnosticsVisible = String(problems.textContent).includes("error")
    && !problems.classList.contains("hidden");

  // A tree refresh from the background tab paints the visible sibling's tree.
  apiHandler = url => Promise.resolve(url.includes("/tree") ? { children: [] } : {});
  const tree = element("ide-tree");
  tree.replaceChildren({ textContent: "old" });
  await api.refreshTree(first);
  const treeVisible = tree.childElementCount === 1
    && Boolean(tree.children[0] && tree.children[0].classList.contains("empty"));

  // A permission dialog opened by a background tab is still the active one.
  api.state.active = second.viewId;
  const request = { resolved: false, kind: "permission", view: { dialog: { open: true } } };
  other.agentDialogs.set("req-1", request);
  const permissionVisible = api.activePermissionDialog() === request;
  other.agentDialogs.delete("req-1");

  console.log(JSON.stringify({
    identity,
    terminalVisible,
    terminalHidden,
    sessionsVisible,
    diagnosticsVisible,
    treeVisible,
    permissionVisible,
  }));
})().catch(error => { console.error(error); process.exit(1); });
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "identity": {"background": True, "active": True, "otherWorkspace": True},
        "terminalVisible": True,
        "terminalHidden": True,
        "sessionsVisible": True,
        "diagnosticsVisible": True,
        "treeVisible": True,
        "permissionVisible": True,
    }


def test_ide_tree_index_syntax_cache_and_live_output_updates():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const Studio = {
  store: {
    get(key, fallback) { return fallback; }, set() {}, remove() {}, removePrefix() {},
  },
  ui: { render() {} },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return {}; }, $() { return null; }, api() { return Promise.resolve({}); },
  format: {}, icon() { return {}; },
  highlight: {
    calls: [],
    scanLine(line, state, grammar) {
      Studio.highlight.calls.push(grammar);
      return { state: null, tokens: [{ start: 0, end: line.length, type: grammar }] };
    },
  },
  markdown: { into() {}, stream() {}, reset() {}, enhance() {} },
};
const window = {
  Studio, addEventListener() {}, requestAnimationFrame(fn) { fn(); return 1; },
};
const document = {
  body: { classList: { add() {}, remove() {}, toggle() {} } },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {},
};
const sandbox = {
  window, document, console, Studio, Map, Set, Proxy, Promise, WeakMap,
  setTimeout, clearTimeout, requestAnimationFrame: window.requestAnimationFrame,
  performance: { now() { return 0; } },
};
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { ensureWorkspace, findNode, inheritChildren, replaceChildren, clearChildren,
    reindexTree, treeIndex, syntaxLines,
    syntaxStats: () => ({ entries: syntaxCacheEntries, chars: syntaxCacheChars,
      sources: syntaxCache.size }),
    paintToolLiveOutput };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
const base = api.ensureWorkspace("ws");
base.loaded = true;
base.treeRoot = [
  { path: "src", name: "src", type: "dir", children: [], loaded: false },
  { path: "main.py", name: "main.py", type: "file" },
];
base.treeIndex = null;
const src = api.findNode(base, "src");
const found = api.findNode(base, "main.py") === base.treeRoot[1];
api.inheritChildren(base, src, [
  { path: "src/a.py", name: "a.py", type: "file" },
  { path: "src/sub", name: "sub", type: "dir", children: [], loaded: false },
]);
const child = api.findNode(base, "src/a.py");
const firstChild = src.children[0];
api.replaceChildren(base, src, [{ path: "src/b.py", name: "b.py", type: "file" }]);
const replaced = api.findNode(base, "src/a.py") === null
  && Boolean(api.findNode(base, "src/b.py"));
api.clearChildren(base, src);
const cleared = api.findNode(base, "src/b.py") === null
  && Boolean(api.findNode(base, "src"));
base.treeRoot = [{ path: "fresh.py", name: "fresh.py", type: "file" }];
base.treeIndex = null;
const reindexed = Boolean(api.findNode(base, "fresh.py"))
  && api.findNode(base, "src") === null;

const first = api.syntaxLines("x = 1", "python");
const second = api.syntaxLines("x = 1", "python");
const pythonCalls = Studio.highlight.calls.length;
const other = api.syntaxLines("x = 1", "javascript");
const otherCalls = Studio.highlight.calls.length;
const cached = first === second && first[0].tokens[0].type === "python"
  && other[0].tokens[0].type === "javascript" && pythonCalls === 1
  && otherCalls === 2;
for (let index = 0; index < 80; index += 1) {
  api.syntaxLines("const value = " + index + ";", "javascript");
}
const stats = api.syntaxStats();
const bounded = stats.entries <= 24 && stats.chars <= 320000 && stats.entries > 0;

let firstNode = null;
const pre = {
  _text: "", sets: 0,
  get textContent() { return this._text; },
  set textContent(value) {
    this.sets += 1;
    this._text = String(value);
    firstNode = { nodeType: 3, appendData(text) { pre._text += text; } };
  },
  get firstChild() { return firstNode; },
  classList: { toggle() {} },
  scrollTop: 0, scrollHeight: 10,
};
const card = {
  open: false,
  querySelector(selector) { return selector === ".ide-tool-live-pre" ? pre : null; },
};
const entry = { liveOutput: "line 1\n" };
api.paintToolLiveOutput(card, entry);
const firstPaint = pre.textContent === "line 1\n" && pre.sets === 1;
entry.liveOutput = "line 1\nline 2\n";
api.paintToolLiveOutput(card, entry);
const appended = pre.textContent === "line 1\nline 2\n" && pre.sets === 1;
entry.liveOutput = "restart\n";
api.paintToolLiveOutput(card, entry);
const replacedText = pre.textContent === "restart\n" && pre.sets === 2;

console.log(JSON.stringify({
  found, childOk: child === firstChild, replaced, cleared, reindexed,
  cached, bounded, firstPaint, appended, replacedText,
}));
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "found": True,
        "childOk": True,
        "replaced": True,
        "cleared": True,
        "reindexed": True,
        "cached": True,
        "bounded": True,
        "firstPaint": True,
        "appended": True,
        "replacedText": True,
    }


def test_ide_streaming_scroll_and_tree_paths_avoid_redundant_work():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
function fakeElement() {
  const classes = new Set();
  return {
    classList: { add(name) { classes.add(name); }, remove(name) { classes.delete(name); },
      toggle(name, on) { if (on === undefined ? !classes.has(name) : on) classes.add(name); else classes.delete(name); },
      contains(name) { return classes.has(name); } },
    dataset: {}, style: {}, children: [], childElementCount: 0,
    append(...items) { this.children.push(...items); }, appendChild(item) { this.children.push(item); },
    replaceChildren(...items) { this.children = [...items]; }, prepend() {}, remove() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, removeAttribute() {},
    hasAttribute() { return false; }, focus() {}, select() {}, blur() {}, click() {},
    contains() { return false; }, closest() { return null; }, getAttribute() { return ""; },
    scrollIntoView() {}, scrollTo() {}, value: "", textContent: "", title: "",
    hidden: false, disabled: false, scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    offsetWidth: 0, offsetHeight: 0, open: false, draggable: false,
  };
}
const elements = {};
const Studio = {
  store: { get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; }, remove(key) { delete stored[key]; }, removePrefix() {} },
  ui: { render() {}, selectOptions() {}, fillModels() {},
    empty() { return fakeElement(); }, loading() { return fakeElement(); },
    button() { return fakeElement(); }, badge() { return fakeElement(); } },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return fakeElement(); },
  $(id) { return elements[id] || (elements[id] = fakeElement()); },
  api() { return Promise.resolve({}); },
  format: { bytes() { return "12 B"; } }, icon() { return fakeElement(); }, toast() {}, setStyle() {},
  confirm() { return Promise.resolve(true); }, subscribe() { return { close() {} }; },
  markdown: { into() {}, stream() {}, reset() {}, enhance() {} },
  models: { ensure() { return Promise.resolve(); } },
};
const frames = [];
const window = { Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { frames.push(fn); return frames.length; } };
const document = { body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {}, hidden: true,
  contains() { return false; }, activeElement: null };
const sandbox = { window, document, console, Studio, Map, Set, Proxy, Promise,
  setTimeout, clearTimeout, clearInterval, performance,
  requestAnimationFrame: window.requestAnimationFrame, cancelAnimationFrame() {}, navigator: {} };
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { state, ensureWorkspace, addAgentTab, scheduleLivePreview, scrollTranscript,
    updateJumpButton, treeWindowRow, mentionAt, appendTail };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
function flush() { while (frames.length) { const list = frames.splice(0); for (const fn of list) fn(); } }
const oldMention = (value, caret) => {
  const match = /(^|\s)@([^\s@]*)$/.exec(value.slice(0, caret));
  return match ? { start: caret - match[2].length - 1, query: match[2] } : null;
};
let mentionMismatch = 0;
const samples = ["hello @fo", "a @b c", "@", "x@y", "line\n@file.py", "a @b@c", " ", "", "unicode\u00a0@x", "a\u0001@x", "\u0000@file", "@\u0000a", "\t@\u0001"];
for (const value of samples) {
  for (let caret = 0; caret <= value.length; caret += 1) {
    const ours = api.mentionAt(value, caret);
    const legacy = oldMention(value, caret);
    if (JSON.stringify(ours) !== JSON.stringify(legacy)) mentionMismatch += 1;
  }
}
api.state.info = { workspaces: [{ id: "ws-a", name: "A" }] };
const base = api.ensureWorkspace("ws-a");
base.loaded = true;
base.treeLoaded = true;
const view = api.addAgentTab("ws-a");
api.state.projects = ["ws-a"];
api.state.active = view.viewId;
view.session = { id: "s", transcript: [], changes: {} };
flush();
let finishCalls = 0;
const preview = fakeElement();
let previewText = "";
let previewWrites = 0;
Object.defineProperty(preview, "textContent", {
  get() { return previewText; },
  set(value) { previewWrites += 1; previewText = String(value); },
});
const output = fakeElement();
const thinking = { element: fakeElement(), summary: fakeElement(), finish() { finishCalls += 1; } };
view.live = { kind: "thinking", node: fakeElement(), preview, output, thinking,
  status: thinking.summary, timer: null, thinkingTimer: null, thinkingStarted: 0,
  hasText: false, thinkingFinished: false, mode: "", jsonFinal: false, jsonPlan: false,
  jsonScanned: 0, previewText: "" };
const chunks = ['{', '"tool"', ':', ' "file.read"', ',', ' "input"', ': {', '"path"', ':', '"/x"', '}', ',',
  ' "plan"', ':', ' []', ',', ' "final"', ':', ' "done"', '}'];
const kinds = [];
view.liveText = "";
for (const chunk of chunks) {
  view.liveText = api.appendTail(view.liveText, chunk, 40000);
  if (!view.live.hasText && /\S/.test(chunk)) view.live.hasText = true;
  api.scheduleLivePreview(view);
  if (!kinds.length || kinds[kinds.length - 1] !== previewText) kinds.push(previewText);
}
const splitPreview = fakeElement();
const splitLive = { kind: "thinking", node: fakeElement(), preview: splitPreview, output: fakeElement(),
  thinking: { element: fakeElement(), summary: fakeElement(), finish() {} }, status: fakeElement(),
  timer: null, thinkingTimer: null, thinkingStarted: 0,
  hasText: true, thinkingFinished: true, mode: "", jsonFinal: false, jsonPlan: false,
  jsonScanned: 0, previewText: "" };
view.live = splitLive;
view.liveText = "";
for (const chunk of ['{', '"tool":', ' "file.read",', ' "final"', '                ', ':', ' "done"}']) {
  view.liveText = api.appendTail(view.liveText, chunk, 40000);
  api.scheduleLivePreview(view);
}
const splitPreviewText = splitPreview.textContent;
const fencePreview = fakeElement();
const fenceLive = { ...splitLive, preview: fencePreview, previewText: "", mode: "",
  jsonFinal: false, jsonPlan: false, jsonScanned: 0, timer: null };
view.live = fenceLive;
view.liveText = "";
for (const chunk of ['`', '``', 'json', '{"tool": "x"}']) {
  view.liveText = api.appendTail(view.liveText, chunk, 40000);
  api.scheduleLivePreview(view);
}
const fencePreviewText = fencePreview.textContent;
const root = Studio.$("ide-transcript");
let layoutReads = 0;
let rootHeight = 1000;
Object.defineProperty(root, "scrollHeight", {
  get() { layoutReads += 1; return rootHeight; },
  set(value) { rootHeight = value; },
});
root.clientHeight = 400;
root.scrollTop = 0;
const user = Studio.$("ide-scroll-user");
flush();
layoutReads = 0;
view.followOutput = true;
view.scrollFrame = 0;
for (let index = 0; index < 50; index += 1) api.scrollTranscript(view);
const pendingFrames = frames.length;
const readsBeforeFlush = layoutReads;
const topBeforeFlush = root.scrollTop;
flush();
const framesAfter = frames.length;
const topAfterFlush = root.scrollTop;
root.__hasUser = true;
let userQueries = 0;
root.querySelector = function (selector) {
  if (selector === ".ide-entry.user") userQueries += 1;
  return null;
};
view.followOutput = false;
root.scrollTop = 300;
api.updateJumpButton(view);
const userShown = !user.classList.contains("hidden");
view.followOutput = true;
api.updateJumpButton(view);
const userHiddenWhenFollowing = user.classList.contains("hidden");
const cache = new Map();
const project = { open: [], activePath: "", selection: new Set(), expanded: new Set(),
  loadingDirs: new Set(), changedDirs: new Set(), changePaths: new Map() };
const row = { node: { path: "src/a.py", name: "a.py", type: "file", bytes: 12 }, depth: 0, flat: false };
const firstNode = api.treeWindowRow(project, row, cache);
const secondNode = api.treeWindowRow(project, row, cache);
project.selection.add("src/a.py");
const selectedNode = api.treeWindowRow(project, row, cache);
console.log(JSON.stringify({
  mentionMismatch, kinds, previewWrites, finishCalls, splitPreviewText, fencePreviewText,
  pendingFrames, readsBeforeFlush, topBeforeFlush, framesAfter, topAfterFlush,
  userQueries, userShown, userHiddenWhenFollowing,
  reuse: firstNode === secondNode, selectionRebuild: selectedNode !== firstNode, cacheSize: cache.size,
}));
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "mentionMismatch": 0,
        "kinds": ["Preparing a tool call…", "Updating the plan…", "Writing the answer…"],
        "previewWrites": 3,
        "splitPreviewText": "Writing the answer…",
        "fencePreviewText": "Preparing a tool call…",
        "finishCalls": 1,
        "pendingFrames": 1,
        "readsBeforeFlush": 1,
        "topBeforeFlush": 1000,
        "framesAfter": 0,
        "topAfterFlush": 1000,
        "userQueries": 0,
        "userShown": True,
        "userHiddenWhenFollowing": True,
        "reuse": True,
        "selectionRebuild": True,
        "cacheSize": 1,
    }


def test_ide_remote_panel_is_wired_to_remote_routes():
    source = (WEB / "js" / "views" / "ide.js").read_text(encoding="utf-8")
    for marker in (
        "openRemotePanel", "Remote servers and folders…", "remoteConnectionForm",
        "/api/remote", "/api/remote/workspaces", "/api/remote/connections",
        "waitForRemoteJob", "/api/settings",
    ):
        assert marker in source, marker


def test_ide_run_strip_and_long_run_controls_are_present():
    html = (WEB / "views" / "ide.html").read_text(encoding="utf-8")
    for marker in (
        'id="ide-run-strip"', 'id="ide-run-steps"', 'id="ide-run-auto"',
        'id="ide-run-tool"', 'id="ide-run-context"', 'id="ide-run-elapsed"',
        'id="ide-run-stop-step"',
    ):
        assert marker in html, marker
    source = (WEB / "js" / "views" / "ide.js").read_text(encoding="utf-8")
    for marker in (
        'case "step_budget":', "stop-after-step", "/autonomous", "stopAfterStep(",
        "switchRunAutonomous(", "continueAfterBudget(", "ide-run-strip",
        "ide-vision-note", "ide-tool-image-button", "ide-recap-text",
        "Working-set recap", "Full log", "Continue the task from where you stopped",
    ):
        assert marker in source, marker
    css = (WEB / "css" / "ide.css").read_text(encoding="utf-8")
    for marker in (
        ".ide-run-strip", ".ide-tool-image", ".ide-vision-note", ".ide-recap-text",
        ".ide-notice-actions",
    ):
        assert marker in css, marker


def test_ide_session_markdown_is_concise_by_default_and_full_on_request():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const start = source.indexOf("const EXPLORATION_TOOLS = new Set([");
const end = source.indexOf("async function copySession", start);
if (start < 0 || end < 0) throw new Error("sessionMarkdown block not found");
const block = source.slice(start, end);
const sandbox = {
  projectName: () => "Demo",
  modeFor: () => "edit",
  pretty: value => JSON.stringify(value, null, 2),
  oneLine: (value, limit = 90) => {
    const text = String(value ?? "").replace(/\s+/g, " ").trim();
    return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
  },
  format: { seconds: value => `${Number(value).toFixed(1)}s` },
  cleanReasoning: text => text,
  toolSummary: entry => {
    const input = entry.input || {};
    const output = entry.output || {};
    if (entry.tool === "file.read") return [input.path || output.path, output.start_line ? `lines ${output.start_line}–${output.end_line}` : ""].filter(Boolean).join(" · ");
    return input.path || input.query || input.command || "";
  },
  changeDiff: entry => entry.change || null,
  console,
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(block + `
  const project = { id: "demo" };
  const session = {
    title: "Modernise", model: "fake", mode: "edit",
    transcript: [
      { role: "user", text: "Make it modern" },
      { role: "thinking", text: "SECRET-THOUGHT" },
      { role: "tool", tool: "file.read", ok: true, input: { path: "app.py" }, output: { path: "app.py", start_line: 1, end_line: 20 }, elapsed: 0.2 },
      { role: "tool", tool: "file.search", ok: true, input: { query: "App(" }, output: { matches: [] }, elapsed: 0.1 },
      { role: "tool", tool: "file.edit", ok: true, input: { path: "app.py" }, output: { path: "app.py" }, change: { path: "app.py", diff: "-old\\n+new\\n" }, elapsed: 0.3 },
      { role: "tool", tool: "code.verify", ok: true, input: { commands: ["pytest"] }, output: { checks: [{ command: "pytest -q", ok: true }] }, elapsed: 1.2 },
      { role: "tool", tool: "screen.capture", ok: true, input: {}, output: { path: ".mariana/screenshots/shot.png", mime: "image/png" }, preview: { data_url: "data:image/png;base64,AAAA", path: ".mariana/screenshots/shot.png" }, elapsed: 0.4 },
      { role: "notice", kind: "budget", text: "The step budget (40) ran out at step 40." },
      { role: "assistant", text: "Done." },
    ],
  };
  globalThis.result = {
    concise: sessionMarkdown(project, session),
    full: sessionMarkdown(project, session, { full: true }),
  };
`, sandbox);
console.log(JSON.stringify(sandbox.result));
"""
    result = node_script(script, WEB / "js" / "views" / "ide.js")
    concise = result["concise"]
    full = result["full"]
    assert "### Exploration" in concise
    assert "- [ok] `file.read` app.py · lines 1–20 · 0.2s" in concise
    assert "`file.search` App(" in concise
    assert "SECRET-THOUGHT" not in concise
    assert "```diff" in concise and "-old" in concise and "+new" in concise
    assert "pytest -q`: passed" in concise
    assert "![screen.capture .mariana/screenshots/shot.png](.mariana/screenshots/shot.png)" in concise
    assert "> The step budget (40) ran out at step 40." in concise
    assert '"path": "app.py"' not in concise and "```json" not in concise
    assert "### file.read" in full and '"path": "app.py"' in full and "```json" in full
    assert "<details><summary>Thinking</summary>" in full and "SECRET-THOUGHT" in full
    assert concise.index("### Exploration") < concise.index("`file.search`") < concise.index("`file.edit`")


def test_dependency_panel_explains_managed_python_and_platform_blocked_groups():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element(id) {
  const classes = new Set();
  return {
    id, children: [], textContent: "", style: {}, attrs: {},
    classList: {
      add(name) { classes.add(name); },
      remove(...names) { names.forEach(name => classes.delete(name)); },
      contains(name) { return classes.has(name); },
    },
    setAttribute(name, value) { this.attrs[name] = String(value); },
    append(...nodes) { this.children.push(...nodes); },
    addEventListener() {},
  };
}
const elements = {};
function $(id) { return elements[id] || (elements[id] = element(id)); }
const base = {
  python: "/usr/bin/python3", auto_install: true, pip: true, busy: false,
  missing_packages: [], installed: false, errors: [], job: null,
};
const managed = {
  ...base,
  can_install: false,
  environment: { externally_managed: true, can_install: false, pip: true,
    hint: "Run python mariana.py setup to create .venv." },
  groups: [{ id: "finetune", title: "Fine-tuning", description: "", file: "requirements-finetune.txt",
    required: false, packages: [], missing: ["transformers"], skipped: [], error: "", blocked: false, runtime: null, runtime_missing: false }],
  missing: ["finetune"], blocked: [], blocked_packages: {},
};
const blocked = {
  ...base,
  can_install: true,
  environment: { externally_managed: false, can_install: true, pip: true, hint: "" },
  groups: [{ id: "finetune", title: "Fine-tuning", description: "", file: "requirements-finetune.txt",
    required: false, packages: [], missing: [],
    skipped: [{ name: "transformers", reason: "no compatible wheel" }], error: "", blocked: true, runtime: null, runtime_missing: false }],
  missing: [], blocked: ["finetune"],
  blocked_packages: { transformers: "no compatible wheel" },
};
const statuses = [managed, blocked];
const calls = [];
const Studio = {
  $, h: (...args) => ({ args }), toast() {}, on() {}, confirm: async () => true,
  api: async (url) => { calls.push(url); if (url.includes("/install")) throw new Error("must not install"); return statuses.shift(); },
  store: { get(key, fallback) { return fallback; }, set() {} },
  ui: {
    render(container) { container.children = []; return container; },
    button(label, options) { return { label, options }; },
  },
  models: { load: async () => {} },
};
const sandbox = { window: { Studio }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
(async () => {
  Studio.dependencies.start();
  await new Promise(resolve => setTimeout(resolve, 0));
  const first = {
    title: $("dependencies-title").textContent,
    subtitle: $("dependencies-subtitle").textContent,
    actions: $("dependencies-actions").children.map(button => button.label),
  };
  await Studio.dependencies.open();
  const second = {
    title: $("dependencies-title").textContent,
    subtitle: $("dependencies-subtitle").textContent,
    actions: $("dependencies-actions").children.map(button => button.label),
  };
  console.log(JSON.stringify({ calls, first, second }));
})().catch(error => { console.error(error.stack || error); process.exit(1); });
"""
    result = node_script(script, WEB / "js/dependencies.js")
    assert result["calls"] == ["/api/dependencies", "/api/dependencies"]
    assert result["first"] == {
        "title": "Python is managed by the system",
        "subtitle": "Run python mariana.py setup to create .venv.",
        "actions": ["Dismiss"],
    }
    assert result["second"] == {
        "title": "Some optional features are unavailable on this platform",
        "subtitle": "Unavailable: transformers. Studio will not retry them automatically.",
        "actions": ["Retry anyway", "Dismiss"],
    }


def test_agent_graph_uses_the_run_prompt_and_settles_swarm_verification():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
const before = model.updated;
model.push({ type: "run_started", model: "m", mode: "edit", prompt: "Fix the parser" });
const tasks = () => [...model.nodes.values()].filter(node => node.kind === "task");
const firstTask = tasks()[0];
const taskActive = Boolean(firstTask) && model.active === firstTask.id;
model.push({ type: "swarm_start", swarm: "s", leader: "lead", strategy: "peer_review",
  agents: [{ id: "a", label: "A" }] });
model.push({ type: "swarm_leader", swarm: "s", text: "planning", phase: "work" });
model.push({ type: "swarm_memory", swarm: "s", action: "set", key: "fact" });
model.push({ type: "swarm_agent_start", swarm: "s", agent: "a", label: "A", phase: "work" });
model.push({ type: "swarm_verify", swarm: "s", command: "pytest -q", check_kind: "test",
  ok: true, output: "1 passed", phase: "work", round: 0 });
model.push({ type: "swarm_end", swarm: "s", ok: true, status: "completed",
  output: "Done", verification: [{ command: "pytest -q", kind: "test", phase: "work",
    ok: true, output: "1 passed" }] });
const snap = model.snapshot();
const verify = snap.nodes.filter(node => node.kind === "verify");
const running = snap.nodes.filter(node => node.status === "running").map(node => node.id);
const leader = snap.nodes.find(node => node.id === "leader:s");
const memory = snap.nodes.find(node => node.id === "memory:s");
const agent = snap.nodes.find(node => node.id === "agent:s:a");
console.log(JSON.stringify({
  taskLabel: firstTask ? firstTask.label : "",
  taskActive,
  updatedChanged: model.updated > before,
  verifyNodes: verify.length,
  verifyStatus: verify[0] ? verify[0].status : "",
  verifyEdges: snap.edges.filter(edge => edge.kind === "verify").length,
  leaderStatus: leader ? leader.status : "missing",
  memoryStatus: memory ? memory.status : "missing",
  agentStatus: agent ? agent.status : "missing",
  running,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "taskLabel": "Fix the parser",
        "taskActive": True,
        "updatedChanged": True,
        "verifyNodes": 1,
        "verifyStatus": "done",
        "verifyEdges": 1,
        "leaderStatus": "done",
        "memoryStatus": "done",
        "agentStatus": "done",
        "running": ["run", "task:1"],
    }


def test_agent_graph_seed_recreates_verification_and_synergy_links():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const model = new api.GraphModel();
model.seed({ name: "Replay", running: false, entries: [
  { role: "user", text: "Work" },
  { role: "tool", tool: "agent.swarm", input: {}, output: {},
    swarmAgents: [
      { id: "a", label: "A", status: "done", writes: ["shared.py"] },
      { id: "b", label: "B", status: "done", writes: ["shared.py"] },
    ],
    swarmMeta: { leader: "Lead", strategy: "map_reduce", finished: true, ok: true, final: "Done" },
    swarmChanged: ["shared.py"],
    swarmVerification: [{ command: "pytest -q", kind: "test", ok: true, output: "1 passed" }],
  },
] });
const snap = model.snapshot();
const synergy = snap.edges.filter(edge => edge.kind === "synergy");
const verify = snap.nodes.filter(node => node.kind === "verify");
console.log(JSON.stringify({
  tasks: snap.nodes.filter(node => node.kind === "task").length,
  verify: verify.length,
  verifyStatus: verify[0] ? verify[0].status : "",
  synergy: synergy.length,
  synergyBetweenAgents: synergy.every(edge => edge.source.startsWith("agent:")
    && edge.target.startsWith("agent:")),
  agents: snap.nodes.filter(node => node.kind === "agent").map(node => node.status).sort(),
  files: snap.nodes.filter(node => node.kind === "file").map(node => node.label),
  leader: snap.nodes.find(node => node.kind === "leader").status,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "tasks": 1,
        "verify": 1,
        "verifyStatus": "done",
        "synergy": 1,
        "synergyBetweenAgents": True,
        "agents": ["done", "done"],
        "files": ["shared.py"],
        "leader": "done",
    }


def test_agent_graph_keyboard_zoom_and_drag_threshold_are_consistent():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {}, setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
  font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  shadowColor: "", shadowBlur: 0, lineCap: "butt",
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 640, clientHeight: 360,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 640, height: 360, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
let time = 0;
let frame = null;
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const view = api.mount(canvas, { inspector: element(), count: element(), phase: element(),
  status: element() });
view.push({ type: "run_started", model: "m", mode: "edit" });
view.push({ type: "user_message", message: "Fix it" });
view.push({ type: "tool_call", call: "1", tool: "file.read", input: { path: "a.py" } });
view.setVisible(true);
function frames(total) {
  for (let index = 0; index < total; index += 1) {
    time += 16;
    const callback = frame;
    frame = null;
    if (callback) callback(time);
  }
}
frames(90);
const before = view.layout().zoom;
listeners.keydown({ key: "+", preventDefault() {} });
frames(60);
const zoomed = view.layout().zoom;
listeners.keydown({ key: "-", preventDefault() {} });
frames(60);
const shrunk = view.layout().zoom;
const target = view.layout().nodes.find(node => node.id === "task:1");
listeners.pointerdown({ button: 0, clientX: target.x, clientY: target.y, pointerId: 5 });
listeners.pointermove({ clientX: target.x + 3, clientY: target.y, pointerId: 5 });
listeners.pointerup({ clientX: target.x + 3, clientY: target.y, pointerId: 5 });
console.log(JSON.stringify({
  zoomed: zoomed > before + 0.02,
  shrunk: shrunk < zoomed - 0.02,
  selection: view.selection().id,
  pinned: view.pinned().length,
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "zoomed": True,
        "shrunk": True,
        "selection": "task:1",
        "pinned": 0,
    }


def test_swarm_mark_stopped_settles_agents_and_updates_labels():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const swarmModule = sandbox.window.Studio.swarm;
const swarm = swarmModule.create();
swarmModule.applyEvent(swarm, { type: "swarm_plan", agents: [
  { id: "a", label: "A", status: "running" },
  { id: "b", label: "B", status: "done" },
] });
swarmModule.markStopped(swarm);
const outcome = swarmModule.outcome(swarm.meta, true, swarm.agents);
console.log(JSON.stringify({
  status: swarm.meta.status,
  finished: swarm.meta.finished,
  agents: swarm.agents.map(agent => agent.status),
  labels: swarm.agents.map(agent => swarmModule.statusLabel(agent.status)),
  finishedCount: outcome.finishedCount,
  cancelled: outcome.cancelled,
}));
"""
    result = node_script(script, WEB / "js/swarm.js")
    assert result == {
        "status": "cancelled",
        "finished": True,
        "agents": ["cancelled", "done"],
        "labels": ["Stopped", "Done"],
        "finishedCount": 2,
        "cancelled": True,
    }


def test_diagrams_separate_state_markers_and_label_selection_metadata():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) { this.tagName = tag; this.attrs = {}; this.children = []; this.textContent = ""; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  append(...children) { this.children.push(...children); }
}
const sandbox = {
  window: { Studio: {} },
  document: { createElementNS(namespace, tag) { return new Element(tag); } },
  console,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const diagrams = sandbox.window.Studio.diagrams;
function mapped(element, out = []) {
  if (element && element.attrs && element.attrs["data-diagram-kind"]) out.push(element.attrs);
  for (const child of (element && element.children) || []) mapped(child, out);
  return out;
}
const state = diagrams.parse("stateDiagram-v2\n [*] --> Idle\n Idle --> Running : start\n Running --> [*]");
const stateAttrs = mapped(diagrams.render("stateDiagram-v2\n [*] --> Idle\n Idle --> Running : start\n Running --> [*]"));
const classAttrs = mapped(diagrams.render("classDiagram\n Animal <|-- Dog : inherits"));
const erAttrs = mapped(diagrams.render("erDiagram\n CUSTOMER ||--o{ ORDER : places"));
const seqAttrs = mapped(diagrams.render("sequenceDiagram\n A->>A: self"));
const labels = (attrs, label) => attrs.filter(item => item["data-diagram-label"] === label).length;
console.log(JSON.stringify({
  states: [...state.states.keys()].sort(),
  stateIds: stateAttrs.filter(item => item["data-diagram-kind"] === "state")
    .map(item => item["data-diagram-id"]).sort(),
  transitions: stateAttrs.filter(item => item["data-diagram-kind"] === "transition").length,
  startLabel: labels(stateAttrs, "start"),
  classInherits: labels(classAttrs, "inherits"),
  erPlaces: labels(erAttrs, "places"),
  sequenceSelf: labels(seqAttrs, "self"),
}));
"""
    result = node_script(script, WEB / "js/diagrams.js")
    assert result == {
        "states": ["Idle", "Running", "__end__", "__start__"],
        "stateIds": ["Idle", "Running", "__end__", "__start__"],
        "transitions": 4,
        "startLabel": 2,
        "classInherits": 2,
        "erPlaces": 2,
        "sequenceSelf": 2,
    }


def test_ide_records_swarm_verification():
    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    assert "target.swarmVerification = event.output.verification" in ide


def test_agent_graph_reseed_and_new_run_invalidate_cached_nodes_and_pins():
    script = r"""
const fs = require("fs"), vm = require("vm");
function element() {
  return {
    className: "", textContent: "", type: "", children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    addEventListener() {}, setAttribute() {},
  };
}
function gradient() { return { addColorStop() {} }; }
const context = {
  fillRect() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
  clip() {}, rect() {}, setTransform() {}, setLineDash() {}, fillText() {},
  drawImage() {}, createRadialGradient: gradient,
  fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1,
  font: "", textAlign: "", textBaseline: "", lineDashOffset: 0,
  shadowColor: "", shadowBlur: 0, lineCap: "butt",
  measureText: text => ({ width: String(text).length * 7 }),
};
const listeners = {};
const canvas = {
  width: 0, height: 0, style: {}, clientWidth: 640, clientHeight: 360,
  getContext: () => context,
  getBoundingClientRect: () => ({ width: 640, height: 360, left: 0, top: 0 }),
  addEventListener: (type, handler) => { listeners[type] = handler; },
  setPointerCapture() {}, releasePointerCapture() {}, focus() {}, parentElement: null,
};
let time = 0;
let frame = null;
const sandbox = {
  window: {
    Studio: {}, devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
    requestAnimationFrame: callback => { frame = callback; return 1; },
    cancelAnimationFrame() {}, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  },
  document: { documentElement: {}, createElement: element },
  console, performance: { now: () => time }, AbortController,
  ResizeObserver: class { observe() {} disconnect() {} },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const api = sandbox.window.Studio.agentGraph;
const inspector = element();
const view = api.mount(canvas, { inspector, count: element(), phase: element(), status: element() });
function frames(total) {
  for (let index = 0; index < total; index += 1) {
    time += 16;
    const callback = frame;
    frame = null;
    if (callback) callback(time);
  }
}
view.setVisible(true);
view.seed({ name: "One", running: false, entries: [{ role: "user", text: "First" }] });
frames(20);
const firstIds = view.layout().nodes.map(node => node.id).sort();
view.seed({ name: "Two", running: false, entries: [{ role: "assistant", text: "Second" }] });
frames(20);
const secondIds = view.layout().nodes.map(node => node.id).sort();
view.push({ type: "run_started", model: "m", mode: "edit", prompt: "New task" });
view.push({ type: "tool_call", call: "1", tool: "file.read", input: { path: "a.py" } });
frames(40);
const target = view.layout().nodes.find(node => node.id === "task:1");
listeners.pointerdown({ button: 0, clientX: target.x, clientY: target.y, pointerId: 7 });
listeners.pointermove({ clientX: target.x + 42, clientY: target.y + 20, pointerId: 7 });
listeners.pointerup({ clientX: target.x + 42, clientY: target.y + 20, pointerId: 7 });
frames(5);
view.select("task:1");
const pinnedBefore = view.pinned().length;
const selectedBefore = view.selection().id;
view.push({ type: "run_started", model: "m2", mode: "edit", prompt: "Next task" });
frames(10);
console.log(JSON.stringify({
  firstIds,
  secondIds,
  pinnedBefore,
  selectedBefore,
  pinnedAfter: view.pinned().length,
  selectionAfter: view.selection().id,
  inspectorChildren: inspector.children.length,
  taskLabel: (view.snapshot().nodes.find(node => node.kind === "task") || {}).label || "",
}));
"""
    result = node_script(script, WEB / "js/agent-graph.js")
    assert result == {
        "firstIds": ["run", "task:seed:1"],
        "secondIds": ["answer:seed:1", "run"],
        "pinnedBefore": 1,
        "selectedBefore": "task:1",
        "pinnedAfter": 0,
        "selectionAfter": "",
        "inspectorChildren": 0,
        "taskLabel": "Next task",
    }


TAB_DOM_STUB = r'''
const fs = require("fs"), vm = require("vm");
class ClassList {
  constructor() { this.values = new Set(); }
  add(...names) { for (const name of names) this.values.add(name); }
  remove(...names) { for (const name of names) this.values.delete(name); }
  toggle(name, force) {
    const on = force === undefined ? !this.values.has(name) : Boolean(force);
    if (on) this.values.add(name); else this.values.delete(name);
    return on;
  }
  contains(name) { return this.values.has(name); }
}
function matchesPart(element, part) {
  const attribute = /\[([a-zA-Z0-9_-]+)(?:="([^"]*)")?\]/.exec(part);
  const rest = part.replace(/\[[^\]]*\]/g, "");
  const classes = [...rest.matchAll(/\.([a-zA-Z0-9_-]+)/g)].map(match => match[1]);
  const tag = rest.replace(/\.[^.\s]*/g, "").trim().toLowerCase();
  if (tag && tag !== "*" && element.tagName !== tag) return false;
  for (const name of classes) if (!element.classList.contains(name)) return false;
  if (attribute) {
    const value = element.getAttribute(attribute[1]);
    if (attribute[2] === undefined) { if (value === null) return false; }
    else if (value !== attribute[2]) return false;
  }
  return true;
}
function matches(element, selector) {
  return String(selector).split(",").some(part => matchesPart(element, part.trim()));
}
class Element {
  constructor(tag) {
    this.tagName = String(tag || "div").toLowerCase();
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.attrs = {};
    this.style = { values: {}, setProperty(name, value) { this.values[name] = value; } };
    this.classList = new ClassList();
    this.listeners = {};
    this.textContent = "";
    this.scrollLeft = 0;
    this.id = "";
  }
  setAttribute(name, value) {
    this.attrs[name] = String(value);
    if (name === "id") { this.id = String(value); if (typeof document !== "undefined") document._ids[this.id] = this; }
    if (name.startsWith("data-")) {
      const key = name.slice(5).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase());
      this.dataset[key] = String(value);
    }
  }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  append(...items) {
    for (const item of items) {
      if (item && item.__fragment) { this.append(...item.children); continue; }
      if (item === null || item === undefined) continue;
      const node = typeof item === "string" ? Object.assign(new Element("#text"), { textContent: item }) : item;
      if (node.parentNode) node.parentNode.removeChild(node);
      node.parentNode = this;
      this.children.push(node);
    }
  }
  appendChild(item) { this.append(item); return item; }
  removeChild(node) {
    const index = this.children.indexOf(node);
    if (index >= 0) this.children.splice(index, 1);
    node.parentNode = null;
    return node;
  }
  insertBefore(node, reference) {
    if (node.__fragment) { for (const child of node.children.slice()) this.insertBefore(child, reference); return node; }
    if (node.parentNode) node.parentNode.removeChild(node);
    const index = reference ? this.children.indexOf(reference) : -1;
    node.parentNode = this;
    if (index < 0) this.children.push(node);
    else this.children.splice(index, 0, node);
    return node;
  }
  contains(node) {
    for (let current = node; current; current = current.parentNode) if (current === this) return true;
    return false;
  }
  closest(selector) {
    for (let current = this; current; current = current.parentNode) {
      if (matches(current, selector)) return current;
    }
    return null;
  }
  querySelectorAll(selector) {
    const found = [];
    const visit = node => {
      for (const child of node.children) {
        if (matches(child, selector)) found.push(child);
        visit(child);
      }
    };
    visit(this);
    return found;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  addEventListener(type, handler, options) {
    const capture = options === true || Boolean(options && options.capture);
    (this.listeners[type] = this.listeners[type] || []).push({ handler, capture });
  }
  removeEventListener(type, handler, options) {
    const capture = options === true || Boolean(options && options.capture);
    this.listeners[type] = (this.listeners[type] || []).filter(item => !(item.handler === handler && item.capture === capture));
  }
  dispatch(type, event) {
    const detail = event || {};
    if (!detail.target) detail.target = this;
    if (!detail.preventDefault) detail.preventDefault = () => { detail.defaultPrevented = true; };
    if (!detail.stopPropagation) detail.stopPropagation = () => {};
    const handlers = (this.listeners[type] || []).slice();
    for (const item of handlers.filter(entry => entry.capture)) item.handler(detail);
    if (!detail.__stopped) for (const item of handlers.filter(entry => !entry.capture)) item.handler(detail);
    return detail;
  }
  getBoundingClientRect() {
    const siblings = this.parentNode ? this.parentNode.children : [];
    const index = Math.max(0, siblings.indexOf(this));
    const width = this._width || 100;
    const gap = this.parentNode && this.parentNode._gap !== undefined ? this.parentNode._gap : 2;
    const left = index * (width + gap);
    return { left, top: 0, width, height: 30, right: left + width, bottom: 30 };
  }
  setPointerCapture() {}
  releasePointerCapture() {}
  focus() { if (typeof document !== "undefined") document.activeElement = this; }
}
const document = {
  _ids: {},
  activeElement: null,
  createElement(tag) { return new Element(tag); },
  createComment(text) { return Object.assign(new Element("#comment"), { textContent: text }); },
  getElementById(id) { return this._ids[id] || null; },
};
document.body = new Element("body");
const windowListeners = {};
const frames = [];
const window = {
  Studio: { store: { values: {}, get(key, fallback) { return key in this.values ? this.values[key] : fallback; }, set(key, value) { this.values[key] = value; } } },
  addEventListener(type, handler, options) {
    const capture = options === true || Boolean(options && options.capture);
    (windowListeners[type] = windowListeners[type] || []).push({ handler, capture });
  },
  removeEventListener(type, handler, options) {
    const capture = options === true || Boolean(options && options.capture);
    windowListeners[type] = (windowListeners[type] || []).filter(item => !(item.handler === handler && item.capture === capture));
  },
  requestAnimationFrame(callback) { frames.push(callback); return frames.length; },
  cancelAnimationFrame() {},
};
function fireWindow(type, event) {
  const detail = event || {};
  if (!detail.preventDefault) detail.preventDefault = () => { detail.defaultPrevented = true; };
  if (!detail.stopPropagation) detail.stopPropagation = () => {};
  for (const item of (windowListeners[type] || []).slice()) item.handler(detail);
}
function flushFrames() {
  let guard = 0;
  while (frames.length && guard < 20) {
    const callback = frames.shift();
    guard += 1;
    callback(16);
  }
}
const sandbox = {
  window, document, console,
  setTimeout: callback => { callback(); return 1; }, clearTimeout() {},
  requestAnimationFrame: window.requestAnimationFrame,
};
vm.createContext(sandbox);
'''


def test_sortable_tabs_restore_reorder_cancel_and_external_drop():
    script = TAB_DOM_STUB + r'''
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const Studio = window.Studio;
const store = Studio.store;
function makeTabs(keys) {
  const container = new Element("div");
  container.setAttribute("role", "tablist");
  const tabs = {};
  for (const key of keys) {
    const tab = new Element("button");
    tab.setAttribute("role", "tab");
    tab.setAttribute("data-tab", key);
    tab.textContent = key;
    container.append(tab);
    tabs[key] = tab;
  }
  return { container, tabs };
}
const keysOf = container => container.children.map(child => child.dataset.tab || child.textContent);
store.values["tab-order:demo"] = ["c", "a", "b"];
const demo = makeTabs(["a", "b", "c"]);
const moves = [];
const control = Studio.sortable.attach(demo.container, {
  persist: "tab-order:demo",
  onReorder: items => moves.push(items.map(item => item.dataset.tab)),
});
const restored = keysOf(demo.container);
control.move(0, 2, { announce: true });
const afterMove = keysOf(demo.container);
const storedAfterMove = store.values["tab-order:demo"];
const live = document.body.children.filter(node => node.className === "sr-only").map(node => node.textContent);
demo.container.dispatch("keydown", { key: "ArrowLeft", altKey: true, target: demo.tabs.b, preventDefault() {}, stopPropagation() {} });
const afterKeyboard = keysOf(demo.container);
const movesAfterKeyboard = moves.map(entry => entry.join(""));

const drag = makeTabs(["one", "two", "three"]);
const reorders = [];
Studio.sortable.attach(drag.container, {
  persist: "tab-order:drag",
  onReorder: items => reorders.push(items.map(item => item.dataset.tab).join("-")),
});
drag.container.dispatch("pointerdown", { pointerId: 1, pointerType: "mouse", button: 0, clientX: 10, clientY: 10, target: drag.tabs.one });
const pendingActive = drag.container.classList.contains("tab-sortable-active");
fireWindow("pointermove", { pointerId: 1, pointerType: "mouse", clientX: 260, clientY: 10, cancelable: true });
flushFrames();
const activeDuring = drag.container.classList.contains("tab-sortable-active");
const draggingClass = drag.tabs.one.classList.contains("tab-dragging");
const draggedTransform = drag.tabs.one.style.transform;
const siblingShift = drag.tabs.three.style.transform;
fireWindow("pointerup", { pointerId: 1, pointerType: "mouse", clientX: 260, clientY: 10 });
flushFrames();
const afterDrop = keysOf(drag.container);
const storedAfterDrop = store.values["tab-order:drag"];
const activeAfter = drag.container.classList.contains("tab-sortable-active");
const dragClassAfter = drag.tabs.one.classList.contains("tab-dragging");
const transformAfter = drag.tabs.one.style.transform;

const beforeCancel = keysOf(drag.container);
reorders.length = 0;
drag.container.dispatch("pointerdown", { pointerId: 2, pointerType: "mouse", button: 0, clientX: 10, clientY: 10, target: drag.tabs.two });
fireWindow("pointermove", { pointerId: 2, pointerType: "mouse", clientX: 270, clientY: 10, cancelable: true });
flushFrames();
const activeBeforeEscape = drag.container.classList.contains("tab-sortable-active");
fireWindow("keydown", { key: "Escape", preventDefault() {}, stopPropagation() {} });
const afterEscape = keysOf(drag.container);
const activeAfterEscape = drag.container.classList.contains("tab-sortable-active");
const reordersAfterEscape = reorders.length;

const beforeThreshold = keysOf(drag.container);
drag.container.dispatch("pointerdown", { pointerId: 3, pointerType: "mouse", button: 0, clientX: 10, clientY: 10, target: drag.tabs.two });
fireWindow("pointermove", { pointerId: 3, pointerType: "mouse", clientX: 13, clientY: 10 });
flushFrames();
const activeThreshold = drag.container.classList.contains("tab-sortable-active");
fireWindow("pointerup", { pointerId: 3, pointerType: "mouse", clientX: 13, clientY: 10 });
const afterThreshold = keysOf(drag.container);

const external = makeTabs(["x", "y"]);
let externalDropCalled = 0;
const endEvents = [];
Studio.sortable.attach(external.container, {
  externalDrop(state) { externalDropCalled += 1; return state.lastX > 500; },
  onDragEnd(state, cancelled, wasExternal) { endEvents.push(wasExternal); },
});
external.container.dispatch("pointerdown", { pointerId: 4, pointerType: "mouse", button: 0, clientX: 10, clientY: 10, target: external.tabs.x });
fireWindow("pointermove", { pointerId: 4, pointerType: "mouse", clientX: 620, clientY: 10, cancelable: true });
flushFrames();
fireWindow("pointerup", { pointerId: 4, pointerType: "mouse", clientX: 620, clientY: 10 });
flushFrames();
console.log(JSON.stringify({
  restored, afterMove, storedAfterMove, live, afterKeyboard, movesAfterKeyboard,
  pendingActive, activeDuring, draggingClass, draggedTransform, siblingShift,
  afterDrop, storedAfterDrop, activeAfter, dragClassAfter, transformAfter,
  beforeCancel, activeBeforeEscape, afterEscape, activeAfterEscape, reordersAfterEscape,
  beforeThreshold, activeThreshold, afterThreshold,
  externalOrder: keysOf(external.container), externalDropCalled, endEvents,
}));
'''
    result = node_script(script, WEB / "js/sortable.js")
    assert result["restored"] == ["c", "a", "b"]
    assert result["afterMove"] == ["a", "b", "c"]
    assert result["storedAfterMove"] == ["a", "b", "c"]
    assert any("Moved c to position 3 of 3." in entry for entry in result["live"])
    assert result["afterKeyboard"] == ["b", "a", "c"]
    assert result["movesAfterKeyboard"][0] == "abc"
    assert result["movesAfterKeyboard"][1] == "bac"
    assert result["pendingActive"] is False
    assert result["activeDuring"] is True
    assert result["draggingClass"] is True
    assert "translate3d(250px" in result["draggedTransform"]
    assert "-102px" in result["siblingShift"]
    assert result["afterDrop"] == ["two", "three", "one"]
    assert result["storedAfterDrop"] == ["two", "three", "one"]
    assert result["activeAfter"] is False
    assert result["dragClassAfter"] is False
    assert result["transformAfter"] == ""
    assert result["beforeCancel"] == result["afterEscape"] == ["two", "three", "one"]
    assert result["activeBeforeEscape"] is True
    assert result["activeAfterEscape"] is False
    assert result["reordersAfterEscape"] == 0
    assert result["activeThreshold"] is False
    assert result["afterThreshold"] == result["beforeThreshold"]
    assert result["externalOrder"] == ["x", "y"]
    assert result["externalDropCalled"] == 1
    assert result["endEvents"] == [True]


def test_ui_tabs_keep_panels_and_keyboard_order_after_reordering():
    script = TAB_DOM_STUB + r'''
const Studio = window.Studio;
Studio.$$ = (selector, root) => (root || document).querySelectorAll(selector);
Studio.h = tag => document.createElement(tag);
Studio.icon = () => document.createElement("svg");
Studio.format = { title: value => String(value) };
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
function buildTabs(prefix, id) {
  const list = new Element("div");
  list.id = id;
  list.setAttribute("aria-label", "Demo tabs");
  const buttons = {};
  for (const key of ["a", "b", "c"]) {
    const button = new Element("button");
    button.setAttribute("role", "tab");
    button.setAttribute("data-tab", key);
    button.setAttribute("aria-controls", `${prefix}-${key}`);
    button.setAttribute("aria-selected", key === "a" ? "true" : "false");
    button.textContent = key;
    list.append(button);
    buttons[key] = button;
  }
  const panels = {};
  for (const key of ["a", "b", "c"]) {
    const panel = new Element("div");
    panel.setAttribute("id", `${prefix}-${key}`);
    if (key !== "a") panel.classList.add("hidden");
    panels[key] = panel;
  }
  return { list, buttons, panels };
}
const first = buildTabs("p", "demo-tabs");
const selected = [];
Studio.ui.tabs(first.list, value => selected.push(value));
first.list.dispatch("click", { target: first.buttons.b });
const afterClick = { selected: selected.slice(), bShown: !first.panels.b.classList.contains("hidden"), aHidden: first.panels.a.classList.contains("hidden") };
document.activeElement = first.buttons.b;
first.list.dispatch("keydown", { key: "ArrowRight", altKey: false, ctrlKey: false, metaKey: false, target: first.buttons.b });
const afterArrow = { selected: selected.slice(), focused: document.activeElement.dataset.tab, cShown: !first.panels.c.classList.contains("hidden") };
document.activeElement = first.buttons.c;
first.list.dispatch("keydown", { key: "ArrowLeft", altKey: true, ctrlKey: false, metaKey: false, target: first.buttons.c });
const afterAltMove = {
  order: first.list.children.map(node => node.dataset.tab),
  stored: Studio.store.values["tab-order:demo-tabs"],
  selected: selected.slice(),
  cShown: !first.panels.c.classList.contains("hidden"),
};
document.activeElement = first.buttons.c;
first.list.dispatch("keydown", { key: "ArrowRight", altKey: false, ctrlKey: false, metaKey: false, target: first.buttons.c });
const afterReorderArrow = { selected: selected.slice(), focused: document.activeElement.dataset.tab };
const second = buildTabs("q", "demo-tabs");
const selectedSecond = [];
const restoredControl = Studio.ui.tabs(second.list, value => selectedSecond.push(value));
const restoredOrder = second.list.children.map(node => node.dataset.tab);
restoredControl.select("b");
const restoredPanels = {
  bShown: !second.panels.b.classList.contains("hidden"),
  aHidden: second.panels.a.classList.contains("hidden"),
};
console.log(JSON.stringify({ afterClick, afterArrow, afterAltMove, afterReorderArrow,
  restoredOrder, restoredPanels }));
'''
    result = node_script(script, WEB / "js/sortable.js", WEB / "js/ui.js")
    assert result["afterClick"] == {
        "selected": ["b"], "bShown": True, "aHidden": True,
    }
    assert result["afterArrow"] == {
        "selected": ["b", "c"], "focused": "c", "cShown": True,
    }
    assert result["afterAltMove"]["order"] == ["a", "c", "b"]
    assert result["afterAltMove"]["stored"] == ["a", "c", "b"]
    assert result["afterAltMove"]["selected"] == ["b", "c"]
    assert result["afterAltMove"]["cShown"] is True
    assert result["afterReorderArrow"] == {"selected": ["b", "c", "b"], "focused": "b"}
    assert result["restoredOrder"] == ["a", "c", "b"]
    assert result["restoredPanels"] == {"bShown": True, "aHidden": True}


def test_ide_tab_reorders_mutate_shared_arrays_without_rebuilding_views():
    script = r'''
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
const Studio = {
  store: {
    get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; },
    remove(key) { delete stored[key]; },
    removePrefix() {},
  },
  ui: { render() {} },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return {}; }, $() { return null; }, api() { return Promise.resolve({}); },
  format: {}, icon() { return {}; },
};
const window = { Studio, addEventListener() {}, requestAnimationFrame(fn) { fn(); return 1; } };
const document = {
  body: { classList: { add() {}, remove() {}, toggle() {} } },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {},
};
const sandbox = { window, document, console, Studio, Map, Set, Proxy, Promise,
  setTimeout, clearTimeout, requestAnimationFrame: window.requestAnimationFrame };
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { state, ensureWorkspace, addAgentTab, reorderOpenTabs, reorderAgentTabList };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
api.state.info = { workspaces: [{ id: "ws-a", name: "A" }, { id: "ws-b", name: "B" }] };
const baseA = api.ensureWorkspace("ws-a");
baseA.loaded = true;
const baseB = api.ensureWorkspace("ws-b");
baseB.loaded = true;
const first = api.addAgentTab("ws-a");
const second = api.addAgentTab("ws-a");
const hidden = api.addAgentTab("ws-b");
api.state.projects = ["ws-a"];
const beforeIds = api.state.agentTabs.map(tab => tab.id);
const reordered = api.reorderAgentTabList([second.viewId, first.viewId]);
const afterIds = api.state.agentTabs.map(tab => tab.id);
const storedTabs = (stored["ide-agent-tabs"] || []).map(tab => tab.id);
const unchanged = api.reorderAgentTabList([second.viewId, first.viewId]);
const project = { open: [{ path: "a.py" }, { path: "b.py" }, { path: "c.py" }] };
const openRef = project.open;
const openChanged = api.reorderOpenTabs(project, ["c.py", "a.py"]);
const openPaths = project.open.map(tab => tab.path);
const sameOpen = project.open === openRef;
const openAgain = api.reorderOpenTabs(project, ["c.py", "a.py"]);
console.log(JSON.stringify({
  beforeIds, afterIds, storedTabs, reordered, unchanged, hiddenId: hidden.viewId,
  firstId: first.viewId, secondId: second.viewId,
  openChanged, openAgain, openPaths, sameOpen,
}));
'''
    result = node_script(script, WEB / "js/views/ide.js")
    assert result["reordered"] is True
    assert result["unchanged"] is False
    assert result["afterIds"][0] == result["secondId"]
    assert result["afterIds"][1] == result["firstId"]
    assert result["afterIds"][2] == result["hiddenId"]
    assert result["beforeIds"][:2] == [result["firstId"], result["secondId"]]
    assert result["storedTabs"] == [result["secondId"], result["firstId"]]
    assert result["openChanged"] is True and result["openAgain"] is False
    assert result["openPaths"] == ["c.py", "a.py", "b.py"]
    assert result["sameOpen"] is True


def test_tab_reordering_is_wired_across_every_tab_system():
    page = render_index()
    scripts = re.findall(r'<script src="([^"]+)"', page)
    assert "/js/sortable.js" in scripts
    assert scripts.index("/js/sortable.js") < scripts.index("/js/ui.js")
    assert scripts.index("/js/ui.js") < scripts.index("/js/views/ide.js")
    sortable = (WEB / "js/sortable.js").read_text(encoding="utf-8")
    for marker in ("THRESHOLD", "requestFrame", "tab-sortable-active", "tab-dragging",
                   "externalDrop", "onDragStart", "onDragMove", "onDragEnd", "announce",
                   "persistOrder", "reordered", "getBoundingClientRect"):
        assert marker in sortable, marker
    ui = (WEB / "js/ui.js").read_text(encoding="utf-8")
    for marker in ("Studio.sortable.attach(list", "tab-order:", "event.altKey", "ordered()"):
        assert marker in ui, marker
    ide = (WEB / "js/views/ide.js").read_text(encoding="utf-8")
    for marker in (
        "function wireTabSorting()", "Studio.sortable.attach(fileRoot",
        "Studio.sortable.attach(projectRoot", "Studio.sortable.attach(agentRoot",
        "dataset: { path: tab.path }", "open.splice(0, open.length, ...next)",
        "state.projects.splice(0, state.projects.length, ...next)",
        "persistAgentTabs()", "externalDrop(state)", "agentTabAtPoint",
        "clearProjectDragState", "projectDragWorkspace", "application/x-ide-workspace",
        "if (event.altKey) return;", "wireTabSorting();",
    ):
        assert marker in ide, marker
    source = (WEB / "js/documents.js").read_text(encoding="utf-8")
    for marker in (
        "options.sheetOrder", "orderedSheets", "Studio.sortable.attach(tablist",
        "state.sheetOrder = newItems", "state.sheetOrder = []",
    ):
        assert marker in source, marker
    components = (WEB / "css/components.css").read_text(encoding="utf-8")
    for marker in (".tab-sortable-active", "[role=\"tab\"].tab-dragging", "touch-action: pan-y"):
        assert marker in components, marker
    ide_css = (WEB / "css/ide.css").read_text(encoding="utf-8")
    for marker in (".ide-project-tab.tab-dragging", ".ide-file-tab.tab-dragging",
                   ".ide-agent-tab.tab-dragging", ".ide-project-tab.dragging"):
        assert marker in ide_css, marker


def test_skills_ui_creates_improves_with_voice_and_lists_discovered():
    page = render_index()
    for dom_id in ("skills-new", "skills-discovered"):
        assert f'id="{dom_id}"' in page, dom_id
    source = (WEB / "js/views/skills.js").read_text(encoding="utf-8")
    for marker in (
        "Studio.voice.dictate", "onInterim", "onProgress", "/api/skills/draft",
        "instructions", "Draft skill", "Propose improvements", "What should change?",
        "createDictation", "skills-dictate", "discovered", "origin", "readonly",
        "Discovered on this system", "Review & load", "/improve", "/api/skills",
        "/merge", "evaluate", "Security:", "verdict", "skills-flag",
    ):
        assert marker in source, marker
    css = (WEB / "css/views.css").read_text(encoding="utf-8")
    for marker in (".skills-section", ".skills-dictate", ".skills-origin",
                   ".skills-card.system", ".skills-grid > .empty { grid-column: 1 / -1; }"):
        assert marker in css, marker
    skills_css = css[css.index("/* -- skills"):]
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", skills_css.split("@media (hover: none)")[0]), (
        "skills CSS must use colour tokens")
    assert "@media (prefers-reduced-motion: reduce)" in skills_css.split("@media (hover: none)")[0]


def test_document_render_sheet_order_keeps_active_sheet():
    script = r'''
const fs = require("fs"), vm = require("vm");
function node(tag, attrs, children) {
  return {
    tag, attrs: attrs || {}, children: [],
    append(...items) { this.children.push(...items.filter(item => item !== null && item !== undefined)); },
  };
}
const Studio = {
  h(tag, attrs, ...children) {
    const element = node(tag, attrs);
    element.append(...children);
    return element;
  },
  icon() { return null; },
};
const sandbox = { window: { Studio }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const docs = Studio.documents;
const model = {
  kind: "spreadsheet", format: "xlsx", blocks: [
    { id: "s1", type: "sheet", name: "One", rows: [["a"]] },
    { id: "s2", type: "sheet", name: "Two", rows: [["b"]] },
    { id: "s3", type: "sheet", name: "Three", rows: [["c"]] },
  ],
};
const tabIds = root => root.children[0].children.map(tab => tab.attrs["data-sheet-id"]);
const selected = root => root.children[0].children.filter(tab => tab.attrs["aria-selected"] === "true")
  .map(tab => tab.attrs["data-sheet-id"]);
const plain = docs.render(model, { editable: false, activeSheet: "s2" });
const ordered = docs.render(model, { editable: false, activeSheet: "s2", sheetOrder: ["s3", "s1"] });
const empty = docs.render({ kind: "spreadsheet", blocks: [
  { id: "p1", type: "paragraph", text: "Nothing here" },
] }, { editable: false });
console.log(JSON.stringify({
  plain: tabIds(plain), plainSelected: selected(plain),
  ordered: tabIds(ordered), orderedSelected: selected(ordered),
  empty: empty.children[0].children[0].attrs.text,
}));
'''
    result = node_script(script, WEB / "js/documents.js")
    assert result == {
        "plain": ["s1", "s2", "s3"], "plainSelected": ["s2"],
        "ordered": ["s3", "s1", "s2"], "orderedSelected": ["s2"],
        "empty": "This spreadsheet has no sheets.",
    }


def test_voice_module_records_without_media_recorder_and_encodes_wav():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const states = [], texts = [], errors = [], calls = [];
let idleResolve = null;
let capturedContext = null;
let stoppedTracks = 0;
function FakeContext() {
  capturedContext = this;
  this.sampleRate = 48000;
  this.state = "running";
  this.destination = {};
  this.source = { connect() {}, disconnect() {} };
  this.processor = { onaudioprocess: null, connect() {}, disconnect() {} };
}
FakeContext.prototype.createMediaStreamSource = function () { return this.source; };
FakeContext.prototype.createScriptProcessor = function () { return this.processor; };
FakeContext.prototype.createGain = function () {
  return { gain: { value: 1 }, connect() {}, disconnect() {} };
};
FakeContext.prototype.close = function () { return Promise.resolve(); };
FakeContext.prototype.resume = function () { return Promise.resolve(); };
const Studio = {
  api: async (url, options) => {
    calls.push({ url, body: options && options.body });
    if (url === "/api/ide/voice") {
      return { available: true, backend: "faster-whisper", label: "faster-whisper (CPU)",
        machine_local: true, remote: false, prefer_wav: true, default_model: "base" };
    }
    if (url === "/api/ide/voice/transcribe") return { job: { id: "job1" } };
    if (url.startsWith("/api/jobs/job1")) {
      return { job: { status: "completed", result: { text: "hello wav" } } };
    }
    throw new Error("unexpected " + url);
  },
  emit() {},
};
const sandbox = {
  window: { Studio, AudioContext: FakeContext },
  navigator: { language: "en-US", mediaDevices: {
    getUserMedia: async () => ({ getTracks() { return [{ stop() { stoppedTracks += 1; } }]; } }),
  } },
  document: { documentElement: { lang: "en-US" } },
  console, setTimeout, clearTimeout, Blob, Buffer,
  btoa: value => Buffer.from(value, "binary").toString("base64"),
};
sandbox.window.btoa = sandbox.btoa;
vm.createContext(sandbox);
vm.runInContext(source, sandbox);
(async () => {
  const voice = sandbox.window.Studio.voice;
  const idle = new Promise(resolve => { idleResolve = resolve; });
  const handle = await voice.dictate({
    language: "en-US",
    onState(state) { states.push(state); if (state === "idle") idleResolve(); },
    onText(text) { texts.push(text); },
    onError(error) { errors.push(error.message); },
  });
  const samples = new Float32Array(4800);
  samples.fill(0.25);
  capturedContext.processor.onaudioprocess({
    inputBuffer: { getChannelData: () => samples },
  });
  handle.stop();
  await Promise.race([idle, new Promise(resolve => setTimeout(resolve, 2000))]);
  const transcribe = calls.find(call => call.url === "/api/ide/voice/transcribe");
  const audio = transcribe ? Buffer.from(transcribe.body.audio, "base64") : Buffer.alloc(0);
  const wav = voice.encodeWav(new Float32Array(4800).fill(0.5), 48000, 16000);
  const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
  console.log(JSON.stringify({
    mode: handle.mode,
    states, texts, errors,
    format: transcribe && transcribe.body.format,
    language: transcribe && transcribe.body.language,
    header: audio.toString("ascii", 0, 4),
    wave: audio.toString("ascii", 8, 12),
    audioBytes: audio.length,
    encoded: {
      riff: String.fromCharCode(...wav.slice(0, 4)),
      wave: String.fromCharCode(...wav.slice(8, 12)),
      channels: view.getUint16(22, true),
      rate: view.getUint32(24, true),
      bits: view.getUint16(34, true),
      length: wav.length,
      data: view.getUint32(40, true),
    },
    stoppedTracks,
  }));
})();
"""
    result = node_script(script, WEB / "js/voice.js")
    assert result["mode"] == "local"
    assert result["texts"] == ["hello wav"] and result["errors"] == []
    assert result["format"] == "wav" and result["language"] == "en-US"
    assert result["header"] == "RIFF" and result["wave"] == "WAVE"
    assert result["audioBytes"] > 44
    assert result["encoded"] == {
        "riff": "RIFF", "wave": "WAVE", "channels": 1, "rate": 16000,
        "bits": 16, "length": 44 + 3200, "data": 3200,
    }
    assert "recording" in result["states"] and "transcribing" in result["states"]


def test_voice_module_chooses_server_then_browser_and_installs_backend():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
function load(statusValue, options = {}) {
  const Studio = {
    api: async url => {
      if (url === "/api/ide/voice") return statusValue;
      throw new Error("unexpected " + url);
    },
    emit() {},
  };
  const sandbox = {
    window: { Studio, ...(options.window || {}) },
    navigator: options.navigator || { language: "en-US" },
    document: { documentElement: { lang: "en-US" } },
    console, setTimeout, clearTimeout,
  };
  vm.createContext(sandbox);
  vm.runInContext(source, sandbox);
  return sandbox.window.Studio.voice;
}
async function modeOf(voice) {
  try { return await voice.chooseMode(); }
  catch (error) { return "error: " + error.message; }
}
(async () => {
  const recorder = { AudioContext: function AudioContext() {} };
  const mic = { mediaDevices: { getUserMedia: async () => ({}) } };
  const serverVoice = load({
    available: true, backend: "endpoint", label: "Remote transcription",
    machine_local: false, remote: true, prefer_wav: false,
  }, { window: recorder, navigator: mic, });
  const browserVoice = load({
    available: false, reason: "No backend.", install: "pip install faster-whisper",
  }, { window: { SpeechRecognition: function SpeechRecognition() {} } });
  const unreachable = load({
    available: false, reason: "No backend.", install: "pip install faster-whisper",
  }, { window: recorder, navigator: mic });
  let installed = false;
  const installCalls = [];
  const installStudio = {
    api: async (url, options) => {
      installCalls.push({ url, body: options && options.body });
      if (url === "/api/ide/voice/install") {
        return { started: true, job: { id: "install1", active: true } };
      }
      if (url.startsWith("/api/jobs/install1")) {
        installed = true;
        return { job: { status: "completed", result: {} } };
      }
      if (url === "/api/ide/voice") {
        return installed
          ? { available: true, backend: "faster-whisper", label: "faster-whisper (CPU)" }
          : { available: false, backend: "", install: "pip install faster-whisper" };
      }
      throw new Error("unexpected " + url);
    },
    emit() {},
  };
  const installSandbox = { window: { Studio: installStudio }, navigator: { language: "en-US" },
    document: { documentElement: { lang: "en-US" } }, console, setTimeout, clearTimeout };
  vm.createContext(installSandbox);
  vm.runInContext(source, installSandbox);
  const installedStatus = await installSandbox.window.Studio.voice.install();
  console.log(JSON.stringify({
    server: await modeOf(serverVoice),
    browser: await modeOf(browserVoice),
    unreachable: await modeOf(unreachable),
    installedAvailable: installedStatus.available,
    installCalls,
  }));
})();
"""
    result = node_script(script, WEB / "js/voice.js")
    assert result["server"] == "local"
    assert result["browser"] == "browser"
    assert result["unreachable"].startswith("error: No backend.")
    assert "pip install faster-whisper" in result["unreachable"]
    assert result["installedAvailable"] is True
    assert result["installCalls"][0] == {"url": "/api/ide/voice/install", "body": {}}
    assert result["installCalls"][1]["url"].startswith("/api/jobs/install1")
    assert result["installCalls"][-1]["url"] == "/api/ide/voice"


def test_agent_output_diff_fast_paths_preserve_rows_stats_and_limits():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const out = sandbox.window.Studio.agentOutput;
const diff = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n@@ -10,2 +10,3 @@\n keep\n+one\n+two\n";
const crlf = "--- a/x\r\n+++ b/x\r\n@@ -1 +1 @@\r\n-old\r\n+new\r\n";
console.log(JSON.stringify({
  isHunk: out.isDiff("@@ -1 +1 @@\n-old\n+new"),
  isFiles: out.isDiff("--- a/x\n+++ b/x\n"),
  isPlain: out.isDiff("just text\nmore text"),
  stats: out.diffStats(diff),
  crlf: out.diffStats(crlf),
  rows: out.diffRows(diff),
  limited: out.diffRows(diff, 4),
  trailing: out.diffRows("one\n"),
  empty: out.diffRows(""),
  zero: out.diffRows(diff, 0),
}));
"""
    result = node_script(script, WEB / "js/agent-output.js")
    assert result["isHunk"] is True
    assert result["isFiles"] is True
    assert result["isPlain"] is False
    assert result["stats"] == {"added": 3, "removed": 1}
    assert result["crlf"] == {"added": 1, "removed": 1}
    assert result["rows"] == [
        {"kind": "meta", "text": "--- a/x"},
        {"kind": "meta", "text": "+++ b/x"},
        {"kind": "hunk", "text": "@@ -1 +1 @@"},
        {"kind": "del", "old": 1, "text": "old"},
        {"kind": "add", "new": 1, "text": "new"},
        {"kind": "hunk", "text": "@@ -10,2 +10,3 @@"},
        {"kind": "context", "old": 10, "new": 10, "text": "keep"},
        {"kind": "add", "new": 11, "text": "one"},
        {"kind": "add", "new": 12, "text": "two"},
    ]
    assert result["limited"] == result["rows"][:4]
    assert result["trailing"] == [{"kind": "", "text": "one"}]
    assert result["empty"] == [{"kind": "", "text": ""}]
    assert result["zero"] == []


def test_ide_word_diff_marks_only_changed_tokens_on_long_lines():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const stored = {};
function fakeElement() {
  return { classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    dataset: {}, style: {}, children: [], childElementCount: 0,
    append() {}, replaceChildren() {}, prepend() {}, remove() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, hasAttribute() { return false; },
    focus() {}, blur() {}, click() {}, contains() { return false; }, closest() { return null; },
    getAttribute() { return ""; }, scrollIntoView() {}, value: "", textContent: "", title: "",
    hidden: false, disabled: false, scrollTop: 0, scrollHeight: 0, clientHeight: 0 };
}
const Studio = {
  store: { get(key, fallback) { return key in stored ? stored[key] : fallback; },
    set(key, value) { stored[key] = value; }, remove(key) { delete stored[key]; }, removePrefix() {} },
  ui: { render() {}, selectOptions() {}, fillModels() {}, empty() { return fakeElement(); },
    loading() { return fakeElement(); }, button() { return fakeElement(); }, badge() { return fakeElement(); } },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return fakeElement(); }, $(id) { return fakeElement(); },
  api() { return Promise.resolve({}); }, format: {}, icon() { return fakeElement(); }, toast() {},
  confirm() { return Promise.resolve(true); }, subscribe() { return { close() {} }; },
  markdown: {}, models: { ensure() { return Promise.resolve(); } },
};
const window = { Studio, addEventListener() {}, innerWidth: 1200, innerHeight: 800,
  requestAnimationFrame(fn) { fn(); return 1; } };
const document = { body: { classList: { add() {}, remove() {}, toggle() {} }, append() {} },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {}, hidden: true,
  contains() { return false; }, activeElement: null };
const sandbox = { window, document, console, Studio, performance: { now: () => 0 }, Map, Set, Proxy,
  Promise, setTimeout, clearTimeout, clearInterval, requestAnimationFrame: window.requestAnimationFrame,
  cancelAnimationFrame() {}, navigator: {} };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { diffRows, diffWordMarks };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
const words = (prefix, count) => Array.from({ length: count }, (_, index) => prefix + index).join(" ");
const before = words("p", 220);
const after = words("s", 220);
const rows = api.diffWordMarks(api.diffRows(`@@ -1 +1 @@\n-${before} old ${after}\n+${before} new ${after}\n`));
const del = rows.find(row => row.kind === "del");
const add = rows.find(row => row.kind === "add");
const slices = row => (row.wordRanges || []).map(([start, end]) => row.text.slice(start, end));
const identical = api.diffWordMarks(api.diffRows("@@ -1 +1 @@\n-same line here\n+same line here\n"));
console.log(JSON.stringify({
  del: slices(del), add: slices(add),
  delCount: (del.wordRanges || []).length, addCount: (add.wordRanges || []).length,
  sameDel: identical.find(row => row.kind === "del").wordRanges,
  sameAdd: identical.find(row => row.kind === "add").wordRanges,
}));
"""
    result = node_script(script, WEB / "js/views/ide.js", WEB / "js/agent-output.js")
    assert result == {
        "del": ["old"],
        "add": ["new"],
        "delCount": 1,
        "addCount": 1,
        "sameDel": [],
        "sameAdd": [],
    }


def test_ide_tree_index_unindexes_nested_subtrees_and_prunes_selection():
    script = r"""
const fs = require("fs"), vm = require("vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const Studio = {
  store: {
    get(key, fallback) { return fallback; }, set() {}, remove() {}, removePrefix() {},
  },
  ui: { render() {} },
  views: { register(name, object) { Studio.__view = object; } },
  h() { return {}; }, $() { return null; }, api() { return Promise.resolve({}); },
  format: {}, icon() { return {}; },
  highlight: { scanLine(line) { return { state: null, tokens: [] }; } },
  markdown: { into() {}, stream() {}, reset() {}, enhance() {} },
};
const window = {
  Studio, addEventListener() {}, requestAnimationFrame(fn) { fn(); return 1; },
};
const document = {
  body: { classList: { add() {}, remove() {}, toggle() {} } },
  querySelectorAll() { return []; }, querySelector() { return null; },
  getElementById() { return null; }, addEventListener() {},
};
const sandbox = {
  window, document, console, Studio, Map, Set, Proxy, Promise, WeakMap,
  setTimeout, clearTimeout, requestAnimationFrame: window.requestAnimationFrame,
  performance: { now() { return 0; } },
};
vm.createContext(sandbox);
const injected = source.replace(/\}\)\(\);\s*$/, `
  window.__ide = { ensureWorkspace, findNode, replaceChildren, reindexTree,
    selectionNodes, pruneTreeSelection };
})();`);
vm.runInContext(injected, sandbox);
const api = window.__ide;
const base = api.ensureWorkspace("ws");
base.loaded = true;
base.treeRoot = [
  { path: "src", name: "src", type: "dir", loaded: false, children: [
    { path: "src/sub", name: "sub", type: "dir", loaded: false, children: [
      { path: "src/sub/deep.py", name: "deep.py", type: "file" },
    ] },
    { path: "src/keep.py", name: "keep.py", type: "file" },
  ] },
  { path: "main.py", name: "main.py", type: "file" },
];
base.treeIndex = null;
api.reindexTree(base);
const indexed = ["src/sub/deep.py", "src/keep.py", "main.py"]
  .every(path => Boolean(api.findNode(base, path)));
const src = api.findNode(base, "src");
api.replaceChildren(base, src, [
  { path: "src/sub", name: "sub", type: "dir", loaded: false, children: [
    { path: "src/sub/new.py", name: "new.py", type: "file" },
  ] },
  { path: "src/keep.py", name: "keep.py", type: "file" },
]);
const refreshed = api.findNode(base, "src/sub/deep.py") === null
  && Boolean(api.findNode(base, "src/sub/new.py"))
  && Boolean(api.findNode(base, "src/keep.py") && api.findNode(base, "main.py"));
api.replaceChildren(base, src, [{ path: "src/only.py", name: "only.py", type: "file" }]);
const removed = api.findNode(base, "src/sub") === null
  && api.findNode(base, "src/sub/new.py") === null
  && Boolean(api.findNode(base, "src/only.py"));
base.selection = new Set(["main.py", "src/sub/new.py", "src/only.py"]);
base.selectionAnchor = "src/sub/new.py";
api.pruneTreeSelection(base);
const pruned = [...base.selection].sort().join(",") === "main.py,src/only.py"
  && base.selectionAnchor === "";
base.filterRows = [{ path: "ghost.py", name: "ghost.py", type: "file" }];
base.selection = new Set(["ghost.py"]);
const selected = api.selectionNodes(base);
const filtered = selected.length === 1 && selected[0].path === "ghost.py";
console.log(JSON.stringify({ indexed, refreshed, removed, pruned, filtered }));
"""
    result = node_script(script, WEB / "js/views/ide.js")
    assert result == {
        "indexed": True,
        "refreshed": True,
        "removed": True,
        "pruned": True,
        "filtered": True,
    }


def test_editor_find_literal_and_indent_fast_paths():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: {} }, document: {}, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const editor = sandbox.window.Studio.editor;
const literal = editor.findMatches("aaaa", "aa", { caseSensitive: true });
const limited = editor.findMatches("a a a", "a", { caseSensitive: true, limit: 2 });
const exact = editor.findMatches("a a", "a", { caseSensitive: true, limit: 2 });
const meta = editor.findMatches("a.b [x] $1", "a.b", { caseSensitive: true });
const insensitive = editor.findMatches("Alpha alpha", "ALPHA", {});
const regex = editor.findMatches("a1 b2", "a\\d", { regex: true, caseSensitive: true });
console.log(JSON.stringify({
  literal: literal.matches.map(match => [match.start, match.end, match.text]),
  limited: limited.matches.map(match => match.start), limitedTruncated: limited.truncated,
  exact: exact.matches.map(match => match.start), exactTruncated: exact.truncated,
  meta: meta.matches.map(match => [match.start, match.end, match.text]),
  insensitive: insensitive.matches.map(match => [match.start, match.end]),
  regex: regex.matches.map(match => match.text),
  indentSpaces: editor.detectIndent("  a\n\n    b\n  c"),
  indentTab: editor.detectIndent("\ta\n\tb"),
  indentNone: editor.detectIndent("a\nb"),
  empty: editor.findMatches("abc", "", { caseSensitive: true }),
}));
"""
    result = node_script(script, WEB / "js/editor.js")
    assert result == {
        "literal": [[0, 2, "aa"], [2, 4, "aa"]],
        "limited": [0, 2],
        "limitedTruncated": True,
        "exact": [0, 2],
        "exactTruncated": False,
        "meta": [[0, 3, "a.b"]],
        "insensitive": [[0, 5], [6, 11]],
        "regex": ["a1"],
        "indentSpaces": {"mode": "spaces", "size": 2},
        "indentTab": {"mode": "tab", "size": 4},
        "indentNone": None,
        "empty": {"matches": [], "invalid": False, "truncated": False},
    }


def test_markdown_fast_block_classification_keeps_edge_cases():
    script = r"""
const fs = require("fs"), vm = require("vm");
const sandbox = { window: { Studio: { copy() {} } }, document: { addEventListener() {} }, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const render = sandbox.window.Studio.markdown.render;
console.log(JSON.stringify({
  setextSpace: render("Title\n  ==="),
  setextDash: render("a\n---"),
  listSpace: render("  - one\n  - two"),
  nbsp: render("\u00a0- item"),
  plus: render("+ one\n+ two"),
  ordered: render("123456789. item"),
  starEm: render("*em*"),
  rule: render("---") + render("* * *"),
  tableish: render("| A | B |\n| x | y |"),
  quote: render("> hi"),
}));
"""
    result = node_script(script, WEB / "js/markdown.js")
    assert result == {
        "setextSpace": "<h1>Title</h1>",
        "setextDash": "<h2>a</h2>",
        "listSpace": "<ul><li>one</li><li>two</li></ul>",
        "nbsp": "<ul><li>item</li></ul>",
        "plus": "<ul><li>one</li><li>two</li></ul>",
        "ordered": '<ol start="123456789"><li>item</li></ol>',
        "starEm": "<p><em>em</em></p>",
        "rule": "<hr><hr>",
        "tableish": "<p>| A | B |<br>| x | y |</p>",
        "quote": "<blockquote><p>hi</p></blockquote>",
    }


def test_flowchart_subgraphs_keep_deduped_members_and_rendered_bounds():
    script = r"""
const fs = require("fs"), vm = require("vm");
class Element {
  constructor(tag) { this.tagName = tag; this.attrs = {}; this.children = []; this.textContent = ""; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  append(...children) { this.children.push(...children); }
}
const sandbox = {
  window: { Studio: {} },
  document: { createElementNS(namespace, tag) { return new Element(tag); } },
  console,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const diagrams = sandbox.window.Studio.diagrams;
const source = [
  "flowchart TD",
  "  subgraph outer[Outer]",
  "    A --> B",
  "    A --> B",
  "    subgraph inner[Inner]",
  "      C --> D",
  "    end",
  "  end",
  "  E --> A",
].join("\n");
const model = diagrams.parse(source);
const layout = diagrams.layoutFlowchart(model);
const rendered = diagrams.render(source);
const boxes = [];
function visit(element) {
  if (element && element.attrs && element.attrs["data-diagram-kind"] === "subgraph") boxes.push(element);
  for (const child of (element && element.children) || []) visit(child);
}
visit(rendered);
const members = Object.fromEntries(model.subgraphs.map(group => [group.id, group.nodeIds]));
const bounds = Object.fromEntries(boxes.map(box => {
  const rect = box.children[0].attrs;
  const x = Number(rect.x), y = Number(rect.y);
  return [box.attrs["data-diagram-id"],
    [x, y, x + Number(rect.width), y + Number(rect.height)]];
}));
function expected(group) {
  const nodes = group.nodeIds.map(id => layout.byId.get(id));
  return [Math.min(...nodes.map(node => node.x)) - 16,
    Math.min(...nodes.map(node => node.y)) - 24,
    Math.max(...nodes.map(node => node.x + node.width)) + 16,
    Math.max(...nodes.map(node => node.y + node.height)) + 16];
}
console.log(JSON.stringify({
  subgraphs: model.subgraphs.map(group => [group.id, group.label, group.nodeIds]),
  nodeGroups: [...model.nodes.values()].map(node => [node.id, node.subgraph]),
  boxes: boxes.map(box => box.attrs["data-diagram-id"]),
  boundsMatch: model.subgraphs.every(group =>
    JSON.stringify(bounds[group.id]) === JSON.stringify(expected(group))),
}));
"""
    result = node_script(script, WEB / "js/diagrams.js")
    assert result["subgraphs"] == [
        ["outer", "Outer", ["A", "B"]],
        ["inner", "Inner", ["C", "D"]],
    ]
    assert result["nodeGroups"] == [
        ["A", "outer"], ["B", "outer"], ["C", "inner"], ["D", "inner"], ["E", ""],
    ]
    assert result["boxes"] == ["outer", "inner"]
    assert result["boundsMatch"] is True
