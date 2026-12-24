"use strict";

/* Studio.browserPanel: the authenticated browser dock in the IDE.

   The server owns a real persistent browser session.  This module shows its
   viewport as JPEG frames and forwards the user's mouse, wheel and keyboard to
   the same page, so signing in here also signs in the agent's browser tools.
   It never receives cookies; it only sees the rendered page. */
(function () {
  const Studio = window.Studio;
  const api = Studio.api;

  // Frames are pulled with a plain <img> load: no fetch, no Blob and no object
  // URL churn.  The server pushes frames from Chromium's CDP screencast while
  // the panel is viewing, so a fast poll serves the newest frame cheaply and
  // falls back to an idle cadence when nothing is changing.
  const FRAME_VISIBLE_MS = 50;
  const FRAME_IDLE_MS = 300;
  const FRAME_HIDDEN_MS = 1200;
  const FRAME_BOOST_MS = 2500;
  const STATUS_MS = 4000;
  const TEXT_FLUSH_MS = 16;
  const SCROLL_FLUSH_MS = 30;
  const MOVE_INTERVAL_MS = 60;
  const RESIZE_MIN = 220;
  const RESIZE_MAX = 760;
  const WIDTH_MIN = 220;
  const WIDTH_MAX = 900;
  const SNAP_MARGIN = 48;

  function create(prefix, options = {}) {
    const $ = Studio.$;
    const el = suffix => document.getElementById(suffix ? `${prefix}-${suffix}` : prefix);
    const store = options.storage || Studio.store;
    const key = options.key || prefix;
    const docked = options.dock !== false;
    const toggleId = options.toggleId || "";
    const toggleNode = () => (toggleId && document.getElementById(toggleId)) || el("toggle");
    const widthKey = options.widthKey || (key === "ide-browser" ? "ide-right-dock-width" : `${key}-width`);

  const state = {
    built: false,
    open: false,
    viewActive: false,
    status: null,
    busy: false,
    frameBusy: false,
    hasFrame: false,
    frameBoostUntil: 0,
    frameTimer: 0,
    frameToken: 0,
    navigating: false,
    urlDirty: false,
    statusTimer: 0,
    inputQueue: Promise.resolve(),
    inputPending: 0,
    textBuffer: "",
    textTimer: 0,
    scrollDx: 0,
    scrollDy: 0,
    scrollTimer: 0,
    clickPoint: null,
    moveTimer: 0,
    moveBusy: false,
    pendingMove: null,
    scrollPoint: null,
    scrollClient: null,
    error: "",
    errorToastAt: 0,
    destroyed: false,
  };

  function panel() {
    return el("");
  }

  function normalizeUrl(value) {
    let text = String(value || "").trim();
    if (!text) return "";
    // Internal pages are already complete. Prefixing about:blank produces
    // https://about:blank, which is not a valid host and fails in Playwright.
    if (/^about:blank$/i.test(text)) return "about:blank";
    if (/^[a-z][a-z0-9+.-]*:\/\//i.test(text)) return text;
    // Keep an explicit non-web scheme so the server can reject it with a clear
    // message instead of a mangled host. Host:port inputs (example.com:8080)
    // are not in this list and still receive https://.
    if (/^(?:about|mailto|data|file|javascript|blob|chrome|edge|view-source):/i.test(text)) {
      return text;
    }
    const local = /^(localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:[/?#]|$)/i;
    text = `${local.test(text) ? "http" : "https"}://${text}`;
    return text;
  }

  function toastError(message) {
    const now = Date.now();
    if (now - state.errorToastAt < 2500) return;
    state.errorToastAt = now;
    Studio.toast(String(message || "The browser request failed."), "error");
  }

  function setStatusLine(text) {
    const node = el("status");
    if (node && node.textContent !== text) node.textContent = text;
  }

  function setEmpty(kind, title, text, actionLabel, action) {
    const stage = el("stage");
    const empty = el("empty");
    if (!stage || !empty) return;
    const image = el("frame");
    if (image && kind !== "live") {
      image.classList.add("hidden");
      image.removeAttribute("src");
      state.hasFrame = false;
    }
    stage.classList.toggle("live", kind === "live");
    empty.classList.toggle("hidden", kind === "live");
    if (kind === "live") return;
    el("empty-title").textContent = title;
    el("empty-text").textContent = text;
    const button = el("start");
    button.textContent = actionLabel;
    button.disabled = state.busy;
    button.onclick = action;
    button.classList.toggle("hidden", !actionLabel);
  }

  function paintStatus(status) {
    if (!status) return;
    state.status = status;
    const running = Boolean(status.running);
    const available = Boolean(status.available);
    const toggle = toggleNode();
    if (toggle) toggle.setAttribute("aria-pressed", String(state.open));
    const badge = el("agent");
    if (badge) {
      const on = Boolean(status.agent_control);
      badge.textContent = on ? "Agent control" : "Agent off";
      badge.classList.toggle("on", on);
      badge.title = on
        ? "The coding agent can read and drive this page while OS access is enabled."
        : "Enable OS access in Settings → Workbench to let the coding agent use this page.";
    }
    const input = el("url");
    if (input && !state.navigating && !state.urlDirty
        && document.activeElement !== input && status.url) {
      // A fresh page is about:blank; leave the field empty with its https://
      // placeholder instead of inviting a submit of an internal URL.
      input.value = status.url === "about:blank" ? "" : status.url;
    }
    const disabled = !running || state.busy;
    for (const id of ["back", "forward", "reload", "go"]) {
      const button = el(id);
      if (button) button.disabled = disabled;
    }
    const note = el("note");
    if (note) {
      note.textContent = status.agent_control
        ? "This is the agent's real browser session. Sign in here; cookies stay in the local profile."
        : "Sign in here; cookies stay in the local profile. Enable OS access to let the agent use this page.";
    }
    if (running) {
      const engine = status.headless ? "headless" : "windowed";
      const title = status.title || status.url || "about:blank";
      const dialog = status.dialog ? ` · dialog dismissed: ${status.dialog}` : "";
      setStatusLine(`${title} · ${engine} · persistent profile${dialog}`);
      setEmpty("live", "", "", "", null);
      if (state.open) startFrames();
    } else if (available) {
      const problem = state.error || status.last_error || "";
      setStatusLine(problem
        || "Not open. The browser uses a saved profile, so sign-ins survive restarts.");
      setEmpty("empty", problem ? "The browser did not open" : "Open the authenticated browser",
        problem || "Sign in once in the panel; the coding agent shares this session. "
          + "Cookies are stored only in agent-workspace/browser/profile.",
        state.busy ? "Starting…" : "Open browser", () => ensureRunning(true));
    } else {
      setStatusLine("The embedded browser is unavailable on this server.");
      setEmpty("empty", "Browser needs one optional package",
        status.install_hint || status.reason || "Install Playwright to enable the browser panel.",
        "Check again", () => refreshStatus(true));
    }
    const panelNode = panel();
    if (panelNode) panelNode.setAttribute("aria-busy", String(state.busy));
  }

  async function refreshStatus(force) {
    if (state.destroyed) return state.status;
    try {
      const data = await api("/api/ide/browser");
      state.error = "";
      paintStatus(data.browser);
    } catch (error) {
      if (!force) state.error = error.message;
      setStatusLine(error.message);
      if (!state.status) {
        setEmpty("empty", "Cannot reach the browser panel", error.message,
          "Try again", () => refreshStatus(true));
      }
      if (state.open) toastError(error.message);
    }
    return state.status;
  }

  function boostFrames() {
    state.frameBoostUntil = Date.now() + FRAME_BOOST_MS;
    if (state.destroyed || !state.open || !state.viewActive || document.hidden
        || state.frameBusy) return;
    if (state.frameTimer) {
      clearTimeout(state.frameTimer);
      state.frameTimer = 0;
    }
    startFrames();
  }

  async function ensureRunning(autoStart) {
    if (state.busy) return Boolean(state.status && state.status.running);
    if (state.status && state.status.running) return true;
    if (!state.status) await refreshStatus();
    if (!state.status) {
      toastError(state.error || "Cannot reach the browser panel.");
      return false;
    }
    const status = state.status;
    if (!status.available) {
      if (!autoStart) Studio.toast(status.install_hint || status.reason
        || "Install Playwright to enable the browser panel.", "info");
      return false;
    }
    state.busy = true;
    state.error = "";
    setStatusLine("Starting the persistent browser…");
    const startButton = el("start");
    if (startButton) {
      startButton.disabled = true;
      startButton.textContent = "Starting…";
    }
    if (panel()) panel().setAttribute("aria-busy", "true");
    try {
      const data = await api("/api/ide/browser/start", { body: {} });
      paintStatus(data.browser);
      if (data.browser && data.browser.running) boostFrames();
      return Boolean(data.browser && data.browser.running);
    } catch (error) {
      state.error = error.message;
      toastError(error.message);
      await refreshStatus(true);
      return false;
    } finally {
      state.busy = false;
      if (panel()) panel().setAttribute("aria-busy", "false");
      // The success paint happened while busy was still true, so controls were
      // disabled; repaint now that starting has finished.
      paintStatus(state.status);
    }
  }

  async function openUrl(value) {
    if (state.navigating) return;
    const url = normalizeUrl(value);
    if (!url) {
      Studio.toast("Enter a URL to open.", "info");
      return;
    }
    if (!(await ensureRunning(false))) return;
    // ensureRunning can yield while the browser starts; a second submit during
    // that time must not send a duplicate navigation.
    if (state.navigating) return;
    state.urlDirty = false;
    state.navigating = true;
    state.busy = true;
    paintStatus(state.status);
    try {
      const data = await api("/api/ide/browser/open", { body: { url } });
      paintStatus(data.browser);
      boostFrames();
      focusViewport();
    } catch (error) {
      toastError(error.message);
      // Keep the attempted address editable instead of letting the next status
      // poll replace it with the old page and lure the user into another try.
      const input = el("url");
      if (input) {
        input.value = url;
        input.focus();
        input.select();
      }
    } finally {
      state.navigating = false;
      state.busy = false;
      paintStatus(state.status);
    }
  }

  async function runAction(action) {
    if (!state.status || !state.status.running || state.busy) {
      if (!state.status || !state.status.running) {
        Studio.toast("Open the browser first.", "info");
      }
      return;
    }
    state.busy = true;
    paintStatus(state.status);
    try {
      const data = await api("/api/ide/browser/action", { body: { action } });
      paintStatus(data.browser);
      boostFrames();
    } catch (error) {
      toastError(error.message);
    } finally {
      state.busy = false;
      paintStatus(state.status);
    }
  }

  function focusViewport() {
    const viewport = el("viewport");
    if (viewport) viewport.focus({ preventScroll: true });
  }

  /* -- tabs and sessions --------------------------------------------------- */
  async function contextCall(body) {
    if (!state.status || !state.status.running) {
      Studio.toast("Open the browser first.", "info");
      return null;
    }
    try {
      const data = await api("/api/ide/browser/context", { body });
      return data.context;
    } catch (error) {
      toastError(error.message);
      return null;
    }
  }

  async function sessionCall(body) {
    if (!state.status || !state.status.running) {
      Studio.toast("Open the browser first.", "info");
      return null;
    }
    try {
      const data = await api("/api/ide/browser/session", { body });
      return data.session;
    } catch (error) {
      toastError(error.message);
      return null;
    }
  }

  async function afterBrowserChange() {
    await refreshStatus();
    if (state.status && state.status.running) boostFrames();
  }

  async function openNewTab() {
    const result = await contextCall({ action: "open" });
    if (!result) return;
    await afterBrowserChange();
    focusViewport();
  }

  async function switchTab(index) {
    const result = await contextCall({ action: "switch", index });
    if (!result) return;
    await afterBrowserChange();
    focusViewport();
  }

  async function closeActiveTab() {
    const info = await contextCall({ action: "info" });
    if (!info || info.active < 0) return;
    if ((info.pages || []).length <= 1) {
      const ok = await Studio.confirm({
        title: "Close the last tab?",
        message: "The panel will open a blank tab so the browser stays usable.",
        confirmLabel: "Close tab",
      });
      if (!ok) return;
    }
    const result = await contextCall({ action: "close", index: info.active });
    if (!result) return;
    await afterBrowserChange();
  }

  async function openTabsMenu(anchor) {
    const info = await contextCall({ action: "info" });
    if (!info) return;
    const items = (info.pages || []).map(page => ({
      label: `${page.index + 1}. ${page.title || page.url || "New tab"}`,
      icon: page.active ? "check" : "file",
      disabled: page.active,
      onSelect: () => { void switchTab(page.index); },
    }));
    items.push("separator",
      { label: "New tab", icon: "plus", onSelect: () => { void openNewTab(); } },
      { label: "Close current tab", icon: "x", danger: true,
        onSelect: () => { void closeActiveTab(); } });
    Studio.overlay.menu(anchor, items, { label: "Browser tabs", align: "end" });
  }

  async function clearSiteData() {
    const ok = await Studio.confirm({
      title: "Clear cookies and site storage?",
      message: "This signs out of sites in the panel. Saved session snapshots are kept.",
      confirmLabel: "Clear site data",
      danger: true,
    });
    if (!ok) return;
    const result = await sessionCall({ action: "clear" });
    if (!result) return;
    Studio.toast("Cookies and current-site storage cleared.", "success");
    await afterBrowserChange();
  }

  async function saveSession() {
    const name = await Studio.prompt({
      title: "Save a browser session",
      label: "Snapshot name",
      placeholder: "work-login",
      confirmLabel: "Save",
    });
    if (!name) return;
    const result = await sessionCall({
      action: "save", snapshot: String(name).trim().toLowerCase(),
    });
    if (!result) return;
    Studio.toast(`Saved session ${result.name} (${result.cookies} cookies, `
      + `${result.origins} origins).`, "success");
  }

  async function restoreSession(anchor) {
    const listing = await sessionCall({ action: "list" });
    if (!listing) return;
    const snapshots = listing.snapshots || [];
    if (!snapshots.length) {
      Studio.toast("No saved browser sessions yet.", "info");
      return;
    }
    Studio.overlay.menu(anchor, snapshots.map(item => ({
      label: item.name,
      icon: "undo",
      onSelect: async () => {
        const ok = await Studio.confirm({
          title: `Restore ${item.name}?`,
          message: "Cookies are replaced and the snapshot's local storage is applied. "
            + "The current page stays open.",
          confirmLabel: "Restore session",
          danger: true,
        });
        if (!ok) return;
        const result = await sessionCall({ action: "restore", snapshot: item.name });
        if (!result) return;
        const warnings = result.warnings && result.warnings.length;
        Studio.toast(`Restored ${result.name}`
          + (warnings ? ` with ${warnings} origin warning${warnings === 1 ? "" : "s"}` : "")
          + ".", warnings ? "info" : "success");
        await afterBrowserChange();
      },
    })), { label: "Restore a saved session", align: "end" });
  }

  /* -- input forwarding ---------------------------------------------------- */
  function applyStatus(status) {
    const previous = state.status || {};
    if (!previous.running || status.running !== previous.running
        || status.url !== previous.url || status.title !== previous.title
        || status.dialog !== previous.dialog
        || status.agent_control !== previous.agent_control) {
      paintStatus(status);
      return;
    }
    state.status = status;
  }

  function sendMove(point) {
    if (state.destroyed || !state.status || !state.status.running) return;
    // Hover movement is coalesced and fire-and-forget: it must never sit in
    // front of a click or keystroke in inputQueue.
    if (state.inputPending || state.moveBusy) return;
    state.frameBoostUntil = Date.now() + FRAME_BOOST_MS;
    state.moveBusy = true;
    api("/api/ide/browser/input", { body: { kind: "move", ...point } })
      .catch(() => {})
      .finally(() => { state.moveBusy = false; });
  }

  function sendInput(event) {
    if (state.destroyed || !state.status || !state.status.running) return;
    if (event.kind === "text" || event.kind === "key" || event.kind === "scroll") {
      flushClick();
    }
    state.frameBoostUntil = Date.now() + FRAME_BOOST_MS;
    state.inputPending += 1;
    state.inputQueue = state.inputQueue
      .then(() => api("/api/ide/browser/input", { body: event }))
      .then(data => {
        if (data && data.browser) applyStatus(data.browser);
      })
      .catch(error => {
        toastError(error.message);
      })
      .finally(() => {
        state.inputPending = Math.max(0, state.inputPending - 1);
        if (!state.inputPending) boostFrames();
      });
  }

  function flushClick() {
    const point = state.clickPoint;
    state.clickPoint = null;
    if (point) sendInput({ kind: "click", ...point });
  }

  function flushText() {
    if (state.textTimer) clearTimeout(state.textTimer);
    state.textTimer = 0;
    const text = state.textBuffer;
    state.textBuffer = "";
    if (text) sendInput({ kind: "text", text });
  }

  function typeText(text) {
    if (!text) return;
    state.textBuffer += text;
    if (state.textBuffer.length >= 400) {
      flushText();
      return;
    }
    if (!state.textTimer) state.textTimer = setTimeout(flushText, TEXT_FLUSH_MS);
  }

  function flushScroll() {
    state.scrollTimer = 0;
    const dx = state.scrollDx;
    const dy = state.scrollDy;
    const client = state.scrollClient;
    state.scrollDx = 0;
    state.scrollDy = 0;
    state.scrollPoint = null;
    state.scrollClient = null;
    const point = client ? pointFromEvent(client) : null;
    if (dx || dy) sendInput({ kind: "scroll", dx, dy, ...(point || {}) });
  }

  function pointFromEvent(event) {
    const image = el("frame");
    if (!image) return null;
    const rect = image.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const width = image.naturalWidth || 1280;
    const height = image.naturalHeight || 800;
    const x = (event.clientX - rect.left) * width / rect.width;
    const y = (event.clientY - rect.top) * height / rect.height;
    return {
      x: Math.max(0, Math.min(width - 1, x)),
      y: Math.max(0, Math.min(height - 1, y)),
    };
  }

  function wireInput() {
    const viewport = el("viewport");
    if (!viewport) return;
    viewport.addEventListener("pointerdown", () => {
      // Focus on pointerdown so the click still arrives with the page focused.
      viewport.focus({ preventScroll: true });
    });
    viewport.addEventListener("click", event => {
      if (event.button !== 0 || event.target !== el("frame")) return;
      event.preventDefault();
      // The second click of a double click is sent by the dblclick handler
      // with clickCount 2; clicking a single time goes out immediately.
      if (event.detail > 1) return;
      const point = pointFromEvent(event);
      if (!point) return;
      state.clickPoint = point;
      flushClick();
    });
    viewport.addEventListener("dblclick", event => {
      if (event.button !== 0 || event.target !== el("frame")) return;
      const point = pointFromEvent(event);
      if (!point) return;
      event.preventDefault();
      state.clickPoint = null;
      sendInput({ kind: "click", click_count: 2, ...point });
    });
    viewport.addEventListener("pointermove", event => {
      if (event.buttons || event.target !== el("frame")) return;
      // Mapping the event needs a layout read; coalesce it with the send so a
      // fast pointer never forces a reflow on every raw move event.
      state.pendingMove = { clientX: event.clientX, clientY: event.clientY };
      if (!state.moveTimer) {
        state.moveTimer = window.setTimeout(() => {
          state.moveTimer = 0;
          const next = state.pendingMove;
          state.pendingMove = null;
          const point = next ? pointFromEvent(next) : null;
          if (point) sendMove(point);
        }, MOVE_INTERVAL_MS);
      }
    });
    viewport.addEventListener("wheel", event => {
      event.preventDefault();
      event.stopPropagation();
      // deltaMode 1 is lines and 2 is pages; Playwright's wheel takes pixels.
      const scale = event.deltaMode === 1 ? 40
        : event.deltaMode === 2 ? (window.innerHeight || 800) : 1;
      state.scrollDx += (event.deltaX || 0) * scale;
      state.scrollDy += (event.deltaY || 0) * scale;
      state.scrollClient = { clientX: event.clientX, clientY: event.clientY };
      if (!state.scrollTimer) state.scrollTimer = setTimeout(flushScroll, SCROLL_FLUSH_MS);
    }, { passive: false });
    viewport.addEventListener("paste", event => {
      const text = event.clipboardData && event.clipboardData.getData("text");
      if (!text) return;
      event.preventDefault();
      flushText();
      typeText(text);
      flushText();
    });
    viewport.addEventListener("keydown", event => {
      if (event.key === "Tab") return;  // let keyboard users leave the page
      if (event.key === "Shift" || event.key === "Control" || event.key === "Alt"
          || event.key === "Meta") {
        return;
      }
      const combo = event.ctrlKey || event.altKey || event.metaKey;
      // AltGr arrives as Ctrl+Alt on many layouts; its key is text, not a chord.
      const altGraph = typeof event.getModifierState === "function"
        && event.getModifierState("AltGraph");
      const paste = combo && event.key.toLowerCase() === "v";
      if (paste && navigator.clipboard && navigator.clipboard.readText) {
        event.preventDefault();
        event.stopPropagation();
        flushText();
        navigator.clipboard.readText().then(text => {
          if (text) {
            typeText(text);
            flushText();
          }
        }).catch(() => {
          sendInput({ kind: "key", key: `${event.metaKey ? "Meta" : "Control"}+V` });
        });
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      if ((!combo || altGraph) && event.key.length === 1) {
        typeText(event.key);
        return;
      }
      const parts = [];
      if (event.ctrlKey) parts.push("Control");
      if (event.altKey) parts.push("Alt");
      if (event.shiftKey) parts.push("Shift");
      if (event.metaKey) parts.push("Meta");
      let key = event.key === " " || event.key === "Spacebar" ? "Space" : event.key;
      if (key === "Esc") key = "Escape";
      if (!key) return;
      flushText();
      sendInput({ kind: "key", key: [...parts, key].join("+") });
    });
  }

  /* -- live frames --------------------------------------------------------- */
  function frameTick() {
    if (state.destroyed || !state.open || !state.viewActive || document.hidden
        || (Studio.auth && Studio.auth.locked)) {
      state.frameTimer = 0;
      return;
    }
    const status = state.status;
    if (!status || !status.running) {
      state.frameTimer = window.setTimeout(frameTick, FRAME_HIDDEN_MS);
      return;
    }
    if (state.frameBusy) {
      state.frameTimer = window.setTimeout(frameTick, FRAME_VISIBLE_MS);
      return;
    }
    const image = el("frame");
    if (!image) {
      state.frameTimer = 0;
      return;
    }
    const token = state.frameToken;
    state.frameBusy = true;
    const finish = ok => {
      if (state.frameToken !== token) return;
      state.frameBusy = false;
      if (state.destroyed || !state.open || !state.viewActive || document.hidden) {
        state.frameTimer = 0;
        return;
      }
      // Recompute boost after the frame arrives: input that happened while this
      // frame was loading must make the next poll immediate, not idle-speed.
      const fast = Date.now() < state.frameBoostUntil;
      state.frameTimer = window.setTimeout(
        frameTick, ok ? (fast ? FRAME_VISIBLE_MS : FRAME_IDLE_MS) : FRAME_HIDDEN_MS);
    };
    image.onload = () => {
      if (state.frameToken !== token) return;
      state.hasFrame = true;
      image.classList.remove("hidden");
      finish(true);
    };
    image.onerror = () => {
      if (state.frameToken !== token) return;
      if (!state.hasFrame) image.classList.add("hidden");
      setStatusLine("Waiting for the next browser frame…");
      void refreshStatus();
      finish(false);
    };
    image.decoding = "async";
    image.src = `/api/ide/browser/frame?seq=${Date.now()}`;
  }

  function startFrames() {
    if (!state.open || !state.viewActive || document.hidden) return;
    if (state.frameTimer || state.frameBusy) return;
    state.frameTimer = window.setTimeout(frameTick, 0);
  }

  function stopFrames() {
    state.frameToken += 1;
    if (state.frameTimer) clearTimeout(state.frameTimer);
    state.frameTimer = 0;
    const image = el("frame");
    if (image) {
      image.onload = null;
      image.onerror = null;
    }
    state.frameBusy = false;
  }

  function startStatusTimer() {
    if (state.statusTimer) return;
    state.statusTimer = window.setInterval(() => {
      if (state.open && state.viewActive && !document.hidden) void refreshStatus();
    }, STATUS_MS);
  }

  function stopStatusTimer() {
    if (state.statusTimer) clearInterval(state.statusTimer);
    state.statusTimer = 0;
  }

  /* -- dock resize --------------------------------------------------------- */
  function browserSide() {
    return store.get(`${key}-side`, "bottom") === "right" ? "right" : "bottom";
  }

  function storedSize(side) {
    const right = side === "right";
    const fallback = right ? 420 : 360;
    const value = Number(store.get(
      right ? widthKey : `${key}-height`, fallback));
    return clampSize(side, Number.isFinite(value) ? value : fallback);
  }

  function clampSize(side, value) {
    const wanted = Number.isFinite(Number(value))
      ? Number(value) : (side === "right" ? 420 : 360);
    if (side === "right") {
      const column = $("ide-editor-column");
      const width = column ? column.clientWidth : 0;
      const room = width > 320 ? width - 260 : WIDTH_MAX;
      return Math.max(WIDTH_MIN, Math.min(WIDTH_MAX, room, wanted));
    }
    const max = Math.min(RESIZE_MAX, Math.max(RESIZE_MIN, window.innerHeight * 0.72));
    return Math.max(RESIZE_MIN, Math.min(max, wanted));
  }

  function paintSize(side, value) {
    const column = $("ide-editor-column");
    if (column) {
      column.style.setProperty(
        side === "right" ? "--ide-right-dock-width" : "--ide-browser-height",
        `${value}px`);
    }
  }

  function paintGrip(side, value) {
    const grip = el("grip");
    if (!grip) return;
    const right = side === "right";
    const size = Math.round(value);
    grip.setAttribute("aria-orientation", right ? "vertical" : "horizontal");
    grip.setAttribute("aria-valuemin", String(right ? WIDTH_MIN : RESIZE_MIN));
    grip.setAttribute("aria-valuemax", String(right ? WIDTH_MAX : RESIZE_MAX));
    grip.setAttribute("aria-valuenow", String(size));
    grip.setAttribute("aria-valuetext", `Browser ${right ? "width" : "height"} ${size} pixels`);
    grip.title = `Browser: drag to resize · double-click or Enter to hide`;
  }

  function applySide() {
    if (!docked) return;
    const column = $("ide-editor-column");
    if (!column) return;
    const side = browserSide();
    const detached = Studio.panels && Studio.panels.get("ide-browser")
      && Studio.panels.get("ide-browser").floating;
    column.classList.toggle("browser-right", !detached && side === "right" && state.open);
    const size = storedSize(side);
    paintSize(side, size);
    paintGrip(side, size);
  }

  function setSize(side, value) {
    const next = side === "right" ? "right" : "bottom";
    const size = clampSize(next, Number(value));
    Studio.store.set(next === "right" ? widthKey : `${key}-height`, size);
    paintSize(next, size);
    paintGrip(next, size);
  }

  function wireResize() {
    if (!docked) return;
    const grip = el("grip");
    if (!grip) return;
    let drag = null;
    const column = () => $("ide-editor-column");
    grip.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      const side = browserSide();
      const size = storedSize(side);
      drag = {
        side, start: side === "right" ? event.clientX : event.clientY,
        size, last: size, snap: false,
      };
      grip.setPointerCapture(event.pointerId);
      grip.classList.add("dragging");
      grip.classList.remove("snap");
      document.body.classList.add(side === "right" ? "pane-resizing-x" : "pane-resizing-y");
      if (column()) column().classList.add("resizing");
      event.preventDefault();
    });
    grip.addEventListener("pointermove", event => {
      if (!drag) return;
      const delta = drag.side === "right"
        ? drag.start - event.clientX : drag.start - event.clientY;
      const minimum = drag.side === "right" ? WIDTH_MIN : RESIZE_MIN;
      const wanted = drag.size + delta;
      drag.snap = wanted < minimum - SNAP_MARGIN;
      grip.classList.toggle("snap", drag.snap);
      drag.last = clampSize(drag.side, wanted);
      paintSize(drag.side, drag.last);
      paintGrip(drag.side, drag.last);
    });
    const finish = (event, cancelled) => {
      if (!drag) return;
      const snap = drag.snap;
      const side = drag.side;
      const last = drag.last;
      drag = null;
      grip.classList.remove("dragging", "snap");
      document.body.classList.remove("pane-resizing-x", "pane-resizing-y");
      if (column()) column().classList.remove("resizing");
      if (event && grip.hasPointerCapture(event.pointerId)) {
        grip.releasePointerCapture(event.pointerId);
      }
      if (cancelled) {
        applySide();
      } else if (snap) {
        closeFromSplitter();
      } else {
        setSize(side, last);
      }
    };
    grip.addEventListener("pointerup", event => finish(event, false));
    grip.addEventListener("pointercancel", event => finish(event, true));
    grip.addEventListener("dblclick", event => {
      event.preventDefault();
      closeFromSplitter();
    });
    grip.addEventListener("keydown", event => {
      const side = browserSide();
      const right = side === "right";
      const step = event.shiftKey ? 48 : 16;
      const grow = right ? "ArrowLeft" : "ArrowUp";
      const shrink = right ? "ArrowRight" : "ArrowDown";
      if (event.key === "Enter" || event.key === " " || event.key === "Home") {
        event.preventDefault();
        closeFromSplitter();
        return;
      }
      if (event.key === "End") {
        event.preventDefault();
        setSize(side, right ? WIDTH_MAX : RESIZE_MAX);
        return;
      }
      if (![grow, shrink].includes(event.key)) return;
      event.preventDefault();
      const size = storedSize(side);
      setSize(side, size + (event.key === grow ? step : -step));
    });
    applySide();
  }

  function closeFromSplitter() {
    controller.hide();
    const toggle = toggleNode();
    if (toggle) toggle.focus({ preventScroll: true });
  }

  /* -- controller ---------------------------------------------------------- */
  function build() {
    if (state.built) return controller;
    state.built = true;
    for (const [id, name] of Object.entries({
      "toggle": "globe", "back": "chevron-left", "forward": "chevron-right",
      "reload": "refresh", "close": "x", "menu": "more", "layout": "layout",
    })) {
      const button = el(id);
      if (button && !button.children.length) button.append(Studio.icon(name, "small"));
    }
    const toggle = toggleNode();
    if (toggle) toggle.addEventListener("click", () => controller.toggle());
    const close = el("close");
    if (close) close.addEventListener("click", () => controller.hide());
    el("back").addEventListener("click", () => runAction("back"));
    el("forward").addEventListener("click", () => runAction("forward"));
    el("reload").addEventListener("click", () => runAction("reload"));
    el("form").addEventListener("submit", event => {
      event.preventDefault();
      void openUrl(el("url").value);
    });
    const addressInput = el("url");
    if (addressInput) {
      // The status timer must not wipe an address the user is drafting, even
      // after they click away from the field. Submit or Escape releases it.
      addressInput.addEventListener("input", () => { state.urlDirty = true; });
      addressInput.addEventListener("keydown", event => {
        if (event.key === "Escape") {
          state.urlDirty = false;
          addressInput.blur();
        }
      });
    }
    el("menu").addEventListener("click", event => {
      // currentTarget is null once this click handler returns; the menu items
      // run later, so keep the anchor element itself.
      const anchor = event.currentTarget;
      const status = state.status || {};
      Studio.overlay.menu(anchor, [
        { label: "Reload page", icon: "refresh", disabled: !status.running,
          onSelect: () => runAction("reload") },
        { label: "New tab", icon: "plus", disabled: !status.running,
          onSelect: () => { void openNewTab(); } },
        { label: "Tabs…", icon: "layout", disabled: !status.running,
          onSelect: () => { void openTabsMenu(anchor); } },
        "separator",
        { label: "Save session…", icon: "download", disabled: !status.running,
          onSelect: () => { void saveSession(); } },
        { label: "Restore session…", icon: "undo", disabled: !status.running,
          onSelect: () => { void restoreSession(anchor); } },
        { label: "Clear cookies and storage…", icon: "trash", danger: true,
          disabled: !status.running, onSelect: () => { void clearSiteData(); } },
        "separator",
        { label: Studio.panels && Studio.panels.get("ide-browser")
            && Studio.panels.get("ide-browser").floating
            ? "Dock browser panel" : "Float browser panel", icon: "external",
          onSelect: () => { if (Studio.panels) Studio.panels.toggle("ide-browser"); } },
        { label: "Stop browser", icon: "x", danger: true, disabled: !status.running,
          onSelect: async () => {
            try {
              const data = await api("/api/ide/browser", { method: "DELETE" });
              paintStatus(data.browser);
            } catch (error) { toastError(error.message); }
          } },
        { label: "Check availability", icon: "refresh",
          onSelect: () => refreshStatus(true) },
      ], { label: "Browser actions", align: "end" });
    });
    wireInput();
    wireResize();
    if (typeof options.onMount === "function") options.onMount(controller);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        stopFrames();
        return;
      }
      if (!state.open || !state.viewActive) return;
      void refreshStatus().then(() => {
        if (state.status && state.status.running) startFrames();
      });
    });
    startStatusTimer();
    void refreshStatus();
    return controller;
  }

  const controller = {
    normalizeUrl,
    mount() {
      return build();
    },
    toggle(force) {
      const next = force === undefined ? !state.open : Boolean(force);
      if (next === state.open) return;
      state.open = next;
      const node = panel();
      if (node) node.classList.toggle("hidden", !state.open);
      const toggle = toggleNode();
      if (toggle) toggle.setAttribute("aria-pressed", String(state.open));
      if (typeof options.onToggle === "function") options.onToggle(state.open);
      applySide();
      if (state.open) {
        state.viewActive = state.viewActive || document.visibilityState !== "hidden";
        startStatusTimer();
        void refreshStatus().then(() => {
          if (state.status && state.status.running) startFrames();
          else if (state.status && state.status.available) void ensureRunning(true);
        });
      } else {
        stopFrames();
      }
    },
    show() {
      controller.toggle(true);
    },
    open(url) {
      return openUrl(url);
    },
    refreshStatus() {
      return refreshStatus(true);
    },
    hide() {
      controller.toggle(false);
    },
    activate() {
      state.viewActive = true;
      if (state.open) {
        startStatusTimer();
        void refreshStatus().then(() => {
          if (state.status && state.status.running) startFrames();
        });
      }
    },
    deactivate() {
      state.viewActive = false;
      stopFrames();
      stopStatusTimer();
    },
    refresh() {
      return refreshStatus(true);
    },
    get status() {
      return state.status;
    },
    side: browserSide,
    applySide,
    setSide(side) {
      store.set(`${key}-side`, side === "right" ? "right" : "bottom");
      applySide();
    },
    setSize,
    resetSize() {
      store.remove(widthKey);
      store.remove(`${key}-height`);
      store.remove(`${key}-width`);
      applySide();
    },
    destroy() {
      state.destroyed = true;
      stopFrames();
      stopStatusTimer();
      for (const timer of [state.textTimer, state.scrollTimer, state.moveTimer]) {
        if (timer) clearTimeout(timer);
      }
      state.textTimer = state.scrollTimer = state.moveTimer = 0;
      state.textBuffer = "";
      state.scrollDx = state.scrollDy = 0;
      state.pendingMove = state.clickPoint = state.scrollPoint = state.scrollClient = null;
      state.hasFrame = false;
    },
  };

  return controller;
  }

  const ide = create("ide-browser", { key: "ide-browser", toggleId: "ide-browser-toggle" });
  Studio.browserPanel = Object.assign(ide, { create });
})();
