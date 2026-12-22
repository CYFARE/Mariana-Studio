"use strict";

/* Studio IDE: several loaded projects, a virtualised explorer, a cached editor
   per tab and a streaming coding agent per conversation.  Agent runs keep going
   when the person switches project, so long tasks never block reading code. */
(function () {
  const Studio = window.Studio;
  const { $, h, api, format, icon } = Studio;

  const ROW_HEIGHT = 24;
  const TREE_ROW_CACHE_LIMIT = 240;
  const COMPOSER_MIN = 44;
  const COMPOSER_MAX = 180;
  const SCROLL_LINE = 48;
  const PREVIEW_LINES = 4000;
  const TERMINAL_OUTPUT_CHARS = 200_000;
  const TERMINAL_OMITTED = "[… earlier output omitted; the panel keeps the newest output …]\n";
  const TERMINAL_HISTORY = 100;
  const SHELL_DISABLED_TEXT = ("Shell is disabled on this server. Enable OS access in "
    + "Settings → Workbench or start Studio with MARIANA_AGENT_ALLOW_SHELL=1.\n");
  const MAX_SAFE_EDIT_BYTES = 1_500_000;
  const MAX_RENDERED_ENTRIES = 160;
  const THINKING_LIVE_CHARS = 120_000;
  const THINKING_TAIL_CHARS = 2_400;
  const SWARM_LIVE_CHARS = 6_000;
  const TOOL_GLYPHS = {
    "file.read": "search", "file.search": "search", "file.tree": "file",
    "file.list": "file", "file.inspect": "file", "code.outline": "code",
    "file.write": "edit", "file.edit": "edit", "file.delete": "trash",
    "apply_code_action": "edit", "shell.exec": "terminal", "env.run": "terminal",
    "env.create": "terminal", "env.inspect": "terminal", "web.search": "search",
    "http.fetch": "globe", "news.headlines": "globe", "browser.fetch": "globe", "browser.act": "globe",
    "browser.dom": "globe", "browser.eval": "globe", "browser.context": "globe",
    "browser.session": "globe", "browser.screenshot": "eye",
    "download.fetch": "download", "code.verify": "check",
    "code.diagnostics": "check", "git.inspect": "graph", "sqlite.query": "table",
    "csv.read": "table", "image.inspect": "eye", "vision.analyze": "eye",
    "skill.search": "search", "skill.read": "book", "agent.swarm": "agents",
    "agent.delegate": "agents", "ask_user": "chat", "math.eval": "code",
    "memory": "book",
  };
  /* Tool cards read in the past tense after they finish, matching Zed's
     Agent Panel. Pending calls keep the schema label. */
  const TOOL_CARD_LABELS = {
    "file.read": "Read file", "file.write": "Wrote file", "file.edit": "Edited file",
    "file.delete": "Deleted file", "file.search": "Searched files",
    "file.tree": "Listed files", "file.list": "Listed files",
    "file.inspect": "Inspected file", "code.outline": "Outlined code",
    "code.diagnostics": "Checked diagnostics", "code.verify": "Verified project",
    "shell.exec": "Ran command", "env.run": "Ran command",
    "env.create": "Created environment", "go_to_definition": "Found definition",
    "find_references": "Found references", "get_code_actions": "Listed code actions",
    "apply_code_action": "Applied code action", "agent.delegate": "Delegated task",
    "agent.swarm": "Ran swarm", "ask_user": "Asked user",
    "skill.search": "Searched skills", "skill.read": "Read skill",
    "git.inspect": "Inspected Git", "web.search": "Searched web",
    "http.fetch": "Fetched URL", "browser.fetch": "Fetched page",
    "browser.act": "Acted in browser", "browser.screenshot": "Took screenshot",
    "image.inspect": "Inspected image", "vision.analyze": "Analyzed image",
    "sqlite.query": "Queried database", "csv.read": "Read CSV",
    "math.eval": "Evaluated expression", "memory": "Used memory",
    "acp.prompt": "Called agent", "download.fetch": "Downloaded file",
  };
  const STREAMING_TOOLS = new Set(["shell.exec", "env.run", "env.create", "code.verify"]);
  const EDIT_TOOLS = new Set(["file.write", "file.edit", "file.delete", "apply_code_action"]);
  /* Zed draws edit, terminal and subagent calls as rounded cards; read/search
     calls stay flat rows with an indented output rail. */
  const TERMINAL_CARD_TOOLS = new Set([
    "shell.exec", "env.run", "env.create", "code.verify", "script.run",
  ]);
  function toolUsesCard(tool) {
    const id = String(tool || "");
    return EDIT_TOOLS.has(id) || TERMINAL_CARD_TOOLS.has(id)
      || id === "agent.delegate" || id === "ask_user" || id.startsWith("shell.");
  }
  function toolIsTerminal(tool) {
    const id = String(tool || "");
    return TERMINAL_CARD_TOOLS.has(id) || id.startsWith("shell.");
  }
  const TOOL_ELAPSED_MIN_SECONDS = 1;
  const SYNTAX_CACHE_ENTRIES = 24;
  const SYNTAX_CACHE_CHARS = 320_000;
  const SCROLL_SLACK = 48;
  const SCROLL_TOP_LOAD = 48;
  const MAX_TRANSCRIPT_DOM = 1000;
  const REVIEW_LOAD_TIMEOUT = 8000;
  /* Re-rendering a transcript (session switch, run finish) used to tokenize
     the same tool output again.  Keep a small LRU of token ranges so only new
     output pays for scanning.  Sources are keyed directly (no large combined
     key string) and carry one token bucket per grammar. */
  const syntaxCache = new Map();
  let syntaxCacheEntries = 0;
  let syntaxCacheChars = 0;
  const WATCH_POLL_MS = 2000;
  const WATCH_BOOT_MS = 400;
  const WATCH_MAX_FAILURES = 4;
  const FOLLOW_FRESH_MS = 10000;
  const MAX_INSERTED_SELECTION = 40000;
  let treeDragPath = "";
  const BUDGET_RING = 2 * Math.PI * 9;
  const MODE_LABELS = { ask: "Ask", edit: "Edit", auto: "Auto" };
  const MODES = ["ask", "edit", "auto"];
  const DEFAULT_MODE = "auto";
  const DEFAULT_EFFORT = "max";
  const DEFAULT_FAST = true;
  const DEFAULT_AUTONOMOUS = true;
  const MAX_AGENT_TABS = 16;
  /* Agent-tab state lives on the view while files, explorer and terminal state
     stay shared by every tab assigned to the same workspace. */
  const AGENT_FIELDS = new Set([
    "session", "sessionId", "sessionToken", "sessionSearch", "plan", "planOpen", "planPopup",
    "running", "runId", "sending", "lastSeq", "feed", "pendingTools", "agentDialogs",
    "swarmTimers", "live", "liveText", "liveReasoning", "followOutput", "lastPrompt",
    "draft", "messageCursor", "mention", "searchOpen", "searchQuery", "searchIndex",
    "searchMatches", "searchSavedFollow", "searchOpenPrevFocus", "queue", "queueCollapsed",
    "immediate", "composerExpanded", "attachments", "effort", "fast", "titleAttempted",
    "review", "reviewData", "reviewKey", "reviewError", "reviewErrorKey", "reviewLoading",
    "reviewToken", "reviewLoadToken", "reviewTimer", "reviewTimeout", "reviewAbort", "reviewPromise",
    "reviewDialog", "editsExpanded", "slashItems", "slashIndex", "slashQuery", "slashKey",
    "compactDismissed", "compactBannerKey", "changePaths", "changedDirs",
    "changeViewFrame", "changeViewOptions", "wakeLock", "statusText", "model", "profile",
    "mode",
    "context", "preview", "previewToken", "previewTimer", "contextTimer", "voice",
    "voiceState", "voiceToken", "budgetLocked", "usage", "spokenText", "renderLimit",
    "runBudget", "runTool", "runElapsed", "runElapsedAt", "runTimer",
    "scrollInputAt",
  ]);
  const PROMPTS = [
    ["Explain the open file", "Explain what this file does, its main entry points and any risks. Do not change anything.", "ask"],
    ["Find and fix a bug", "Find the most likely bug in the open file, fix it with the smallest edit, and verify with diagnostics.", "edit"],
    ["Write tests", "Add focused tests for the open file, run them when shell access is available, and report the result.", "edit"],
    ["Review the changes", "Review the current diff for correctness and regressions. Do not change files unless asked.", "ask"],
    ["Run an agent swarm", "Use agent.swarm with strategy peer_review, one feedback round and max_agents 32 to split this task across independent teams and subagents, let team leads review their members, and implement the agreed result:\n\n", "edit"],
    ["Delegate one subtask", "Use agent.swarm with a single task to delegate this focused subtask to one worker, then use its answer:\n\n", "edit"],
    ["Add a feature", "Implement the feature described below, keeping the existing style and adding tests.\n\n", "edit"],
  ];

  let layout = null;
  let layoutAnimating = false;
  const expandedEntries = new WeakMap();
  const MAX_RECENT_FILES = 20;
  const DEFAULT_EDITOR_FONT = 13;
  const OUTLINE_DEBOUNCE = 250;
  const OUTLINE_KINDS = { function: "def", class: "class", type: "type", impl: "impl", tag: "tag" };
  let sidebarTabs = null;
  let modeControl = null;
  let watchTimer = null;
  let watchProjectId = "";
  let commandsRegistered = false;
  let outlineSignature = "";
  let outlineTab = null;
  let outlineElements = [];
  let outlineActive = null;
  let outlineKey = "";
  let outlineTimer = null;
  let visibilityWired = false;
  let transcriptObserver = null;
  let transcriptResizeObserver = null;
  let transcriptLayoutFrame = 0;
  let threadSearchFrame = 0;
  const searchLowerCache = new WeakMap();
  const transcriptObservedEntries = new Set();
  let graphView = null;
  let graphProjectId = "";
  let inlineEditorClose = null;

  const state = {
    info: null,
    loaded: false,
    mode: Studio.store.get("ide-mode", DEFAULT_MODE),
    model: Studio.store.get("ide-model", ""),
    sidebarOpen: Studio.store.get("ide-sidebar", true),
    voiceAuto: Boolean(Studio.store.get("ide-voice-auto", false)),
    followAgent: Boolean(Studio.store.get("ide-follow-agent", false)),
    voiceStatus: null,
    focusMode: Boolean(Studio.store.get("ide-focus-mode", false)),
    projects: [],
    hiddenProjects: new Set(),
    active: "",
    views: new Map(),
    workspaces: new Map(),
    agentTabs: [],
    viewActive: false,
    overviewToken: 0,
    treeFrame: null,
  };

  /* -- project and agent-view state ---------------------------------------- */
  function ensureWorkspace(id) {
    if (!id) return null;
    let base = state.workspaces.get(id);
    if (base) return base;
    const info = (state.info && state.info.workspaces || []).find(item => item.id === id);
    base = {
      id,
      name: (info && info.name) || id.replace(/-/g, " "),
      views: [],
      activeViewId: "",
      tree: null,
      treeRoot: null,
      treeIndex: null,
      treeLoaded: false,
      treeToken: 0,
      expanded: new Set(Studio.store.get(`ide-expanded-${id}`, []) || []),
      selection: new Set(),
      selectionAnchor: "",
      loadingDirs: new Set(),
      rows: [],
      treeDom: null,
      paintStart: -1,
      paintEnd: -1,
      scrollTop: 0,
      filter: "",
      filterRows: null,
      filterLoading: false,
      filterTimer: null,
      filterToken: 0,
      searchToken: 0,
      open: [],
      activePath: "",
      closed: [],
      sessions: [],
      sessionsLoaded: false,
      settings: { excluded: [], context: { include: [], exclude: [] } },
      loaded: false,
      loading: false,
      treeTimer: null,
      treePaths: new Set(),
      watchRevision: 0,
      watchToken: 0,
      watchPolling: false,
      watchFailures: 0,
      graph3d: graphModeIds().has(id),
      terminalOpen: false,
      terminalCwd: "",
      terminalOutput: "",
      terminalDraft: "",
      terminalFollow: true,
      terminalScrollTop: 0,
      terminalHistory: [],
      terminalHistoryIndex: -1,
      terminalBusy: false,
      terminalSuggesting: false,
      terminalController: null,
      teamOpen: false,
    };
    state.workspaces.set(id, base);
    return base;
  }

  function workspaceBase(project) {
    return project && project.workspace ? project.workspace : project;
  }

  let agentTabSeq = 0;

  function nextAgentTabId(workspaceId, extraTaken = null) {
    const taken = id => state.views.has(id) || state.agentTabs.some(tab => tab.id === id)
      || (typeof extraTaken === "function" && extraTaken(id));
    if (!taken(workspaceId)) return workspaceId;
    let id = "";
    do {
      agentTabSeq += 1;
      id = `${workspaceId}::~${agentTabSeq.toString(36)}${Date.now().toString(36).slice(-3)}`;
    } while (taken(id));
    return id;
  }

  function agentTabDefaults(base, descriptor) {
    const storedContext = base.settings && base.settings.context
      ? base.settings.context.include : null;
    return {
      session: null,
      sessionId: descriptor.sessionId || "",
      sessionToken: 0,
      sessionSearch: "",
      plan: [],
      planOpen: false,
      planPopup: null,
      running: false,
      runId: "",
      sending: false,
      lastSeq: 0,
      feed: null,
      pendingTools: new Map(),
      agentDialogs: new Map(),
      swarmTimers: new Map(),
      live: null,
      liveText: "",
      liveReasoning: "",
      followOutput: true,
      scrollInputAt: 0,
      lastPrompt: "",
      draft: "",
      messageCursor: 0,
      mention: null,
      searchOpen: false,
      searchQuery: "",
      searchIndex: 0,
      searchMatches: [],
      searchSavedFollow: true,
      searchOpenPrevFocus: null,
      queue: [],
      queueCollapsed: false,
      immediate: null,
      composerExpanded: false,
      attachments: [],
      effort: Studio.store.get(`ide-effort-${base.id}`, DEFAULT_EFFORT) || "",
      fast: Boolean(Studio.store.get(`ide-fast-${base.id}`, DEFAULT_FAST)),
      autonomous: Boolean(Studio.store.get(`ide-autonomous-${base.id}`, DEFAULT_AUTONOMOUS)),
      titleAttempted: new Set(),
      review: null,
      reviewData: null,
      reviewKey: "",
      reviewError: "",
      reviewErrorKey: "",
      reviewLoading: false,
      reviewToken: 0,
      reviewLoadToken: 0,
      reviewTimer: null,
      reviewTimeout: null,
      reviewAbort: null,
      reviewPromise: null,
      reviewDialog: null,
      editsExpanded: false,
      slashItems: [],
      slashIndex: 0,
      slashQuery: "",
      slashKey: "",
      compactDismissed: null,
      compactBannerKey: "",
      changePaths: new Map(),
      changedDirs: new Set(),
      changeViewFrame: null,
      changeViewOptions: null,
      wakeLock: null,
      statusText: "",
      model: Studio.store.get(`ide-model-${base.id}`, "") || "",
      mode: Studio.store.get(`ide-mode-${descriptor.id}`, DEFAULT_MODE) || DEFAULT_MODE,
      profile: "",
      context: {
        include: base.loaded && Array.isArray(storedContext) ? [...storedContext] : [],
        exclude: [],
        items: [],
      },
      preview: null,
      previewToken: 0,
      previewTimer: null,
      contextTimer: null,
      voice: null,
      voiceState: "idle",
      voiceToken: 0,
      budgetLocked: false,
      usage: null,
      spokenText: "",
      renderLimit: MAX_RENDERED_ENTRIES,
      runBudget: null,
      runTool: null,
      runElapsed: 0,
      runElapsedAt: 0,
      runTimer: null,
    };
  }

  function createAgentView(base, descriptor) {
    const overlay = agentTabDefaults(base, descriptor);
    const view = new Proxy(base, {
      get(target, prop) {
        if (prop === "viewId") return descriptor.id;
        if (prop === "workspace" || prop === "base") return target;
        if (prop === "agentTab") return descriptor;
        if (prop === "workspaceId") return target.id;
        if (AGENT_FIELDS.has(prop)) return overlay[prop];
        return target[prop];
      },
      set(target, prop, value) {
        if (AGENT_FIELDS.has(prop)) {
          overlay[prop] = value;
          return true;
        }
        target[prop] = value;
        return true;
      },
      has(target, prop) {
        return AGENT_FIELDS.has(prop) || prop in target;
      },
    });
    return view;
  }

  function findAgentTab(viewId) {
    return state.agentTabs.find(tab => tab.id === viewId) || null;
  }

  function addAgentTab(workspaceId, options = {}) {
    const base = ensureWorkspace(workspaceId);
    if (!base) return null;
    const descriptor = options.descriptor || {
      id: options.id || nextAgentTabId(workspaceId),
      workspace: workspaceId,
      sessionId: options.sessionId || "",
      title: options.title || "",
    };
    if (state.views.has(descriptor.id)) return null;
    if (options.insertAt !== undefined) state.agentTabs.splice(options.insertAt, 0, descriptor);
    else state.agentTabs.push(descriptor);
    const view = createAgentView(base, descriptor);
    state.views.set(descriptor.id, view);
    if (!base.views.includes(descriptor.id)) base.views.push(descriptor.id);
    return view;
  }

  function viewsForWorkspace(workspaceId) {
    const base = state.workspaces.get(workspaceId);
    if (!base) return [];
    return (base.views || []).map(viewId => state.views.get(viewId)).filter(Boolean);
  }

  function preferredWorkspaceView(workspaceId) {
    const base = state.workspaces.get(workspaceId);
    if (!base) return null;
    const active = activeProject();
    if (active && active.id === workspaceId) return active;
    const preferred = base.activeViewId ? state.views.get(base.activeViewId) : null;
    if (preferred && preferred.id === workspaceId) return preferred;
    return viewsForWorkspace(workspaceId)[0] || null;
  }

  function ensureWorkspaceHasView(workspaceId) {
    const existing = preferredWorkspaceView(workspaceId);
    if (existing) return existing;
    const stored = Studio.store.get(`ide-session-${workspaceId}`, "");
    return addAgentTab(workspaceId, { sessionId: typeof stored === "string" ? stored : "" });
  }

  function viewForWorkspace(workspaceId) {
    return preferredWorkspaceView(workspaceId) || ensureWorkspaceHasView(workspaceId);
  }

  function activeWorkspaceId() {
    const active = activeProject();
    return active ? active.id : "";
  }

  function activeProject() {
    return state.views.get(state.active) || null;
  }

  function pref(key, fallback = false) {
    const value = Studio.store.get(key, fallback);
    return value === undefined || value === null ? fallback : Boolean(value);
  }

  function setPref(key, value) {
    Studio.store.set(key, Boolean(value));
  }

  function notificationSupported() {
    return typeof window !== "undefined" && "Notification" in window;
  }

  async function requestNotificationPermission() {
    if (!notificationSupported()) return false;
    if (Notification.permission === "granted") return true;
    if (Notification.permission === "denied") return false;
    try {
      return (await Notification.requestPermission()) === "granted";
    } catch (error) {
      return false;
    }
  }

  function playDoneSound() {
    try {
      const Audio = window.AudioContext || window.webkitAudioContext;
      if (!Audio) return;
      const context = new Audio();
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      oscillator.frequency.value = 660;
      gain.gain.setValueAtTime(0.001, context.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.08, context.currentTime + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, context.currentTime + 0.22);
      oscillator.connect(gain).connect(context.destination);
      oscillator.start();
      oscillator.stop(context.currentTime + 0.24);
      oscillator.addEventListener("ended", () => context.close().catch(() => {}));
    } catch (error) {
      /* sound is optional */
    }
  }

  function notifyRunDone(project, status) {
    const failed = status === "failed";
    const title = failed ? "Mariana agent failed" : "Mariana agent finished";
    const body = project.session && project.session.title
      ? project.session.title
      : (status === "cancelled" ? "Run cancelled" : "The coding task is ready to review.");
    if (pref("ide-sound-done", false)) playDoneSound();
    const focused = !document.hidden
      && (typeof document.hasFocus !== "function" || document.hasFocus());
    if (focused) return;
    if (pref("ide-notify-done", true) && notificationSupported()
      && Notification.permission === "granted") {
      try {
        const notice = new Notification(title, { body, tag: `ide-${project.id}` });
        notice.addEventListener("click", () => {
          window.focus();
          if (project.viewId && state.views.has(project.viewId)) activateView(project.viewId);
          else activateProject(project.id);
          notice.close();
        });
      } catch (error) {
        /* the platform may reject notifications */
      }
    }
  }

  async function acquireWakeLock(project) {
    if (!project || !project.running || document.hidden) return;
    if (!pref("ide-keep-awake", true)) return;
    if (!navigator.wakeLock || project.wakeLock) return;
    try {
      project.wakeLock = await navigator.wakeLock.request("screen");
      project.wakeLock.addEventListener("release", () => { project.wakeLock = null; });
    } catch (error) {
      project.wakeLock = null;
    }
  }

  function releaseWakeLock(project) {
    const lock = project && project.wakeLock;
    project && (project.wakeLock = null);
    if (lock && typeof lock.release === "function") lock.release().catch(() => {});
  }

  async function toggleDoneNotifications() {
    const granted = notificationSupported() && Notification.permission === "granted";
    if (pref("ide-notify-done", true) && granted) {
      setPref("ide-notify-done", false);
      Studio.toast("Desktop notifications are off.", "info");
      return;
    }
    if (!notificationSupported()) {
      Studio.toast("This browser cannot show desktop notifications.", "info");
      return;
    }
    const allowed = await requestNotificationPermission();
    setPref("ide-notify-done", allowed);
    Studio.toast(allowed
      ? "Notifications are on while this tab is in the background."
      : "Notifications are blocked; allow them in the browser's site settings.",
    allowed ? "success" : "info");
  }

  function toggleDoneSound() {
    const next = !pref("ide-sound-done", false);
    setPref("ide-sound-done", next);
    if (next) playDoneSound();
    Studio.toast(next ? "A sound plays when a run finishes." : "The done sound is off.", "info");
  }

  function toggleKeepAwake() {
    const next = !pref("ide-keep-awake", true);
    setPref("ide-keep-awake", next);
    for (const project of state.views.values()) {
      if (!project.running) continue;
      if (next) void acquireWakeLock(project);
      else releaseWakeLock(project);
    }
    Studio.toast(next
      ? "The screen stays awake while a run is active."
      : "The screen may sleep while a run is active.", "info");
  }

  function isActive(project) {
    if (!project) return false;
    if (project.viewId) {
      /* A reassigned tab reuses its id for a new view; only the live proxy owns it. */
      return state.views.get(project.viewId) === project && state.active === project.viewId;
    }
    return project.id === state.active;
  }

  function projectName(id) {
    const info = (state.info && state.info.workspaces || []).find(item => item.id === id);
    return (info && info.name) || id.replace(/-/g, " ");
  }

  function editorFontSize() {
    const value = Number(Studio.store.get("ide-editor-font", DEFAULT_EDITOR_FONT));
    return Math.max(12, Math.min(22, Math.round(value) || DEFAULT_EDITOR_FONT));
  }

  function applyEditorFont(editor) {
    if (!editor) return;
    const size = editorFontSize();
    if (editor.__codeFontSize === size) return;
    editor.__codeFontSize = size;
    Studio.setStyle(editor.element, { "--code-font-size": `${size}px` });
    if (typeof editor.refreshMetrics === "function") editor.refreshMetrics();
  }

  function setEditorFontSize(value) {
    const next = Math.max(12, Math.min(22, Math.round(Number(value) || DEFAULT_EDITOR_FONT)));
    Studio.store.set("ide-editor-font", next);
    const tab = activeTab(activeProject());
    if (tab && tab.editor) applyEditorFont(tab.editor);
    Studio.toast(`Editor font: ${next}px`, "info");
  }

  function recentPaths(project) {
    if (!project) return [];
    const stored = Studio.store.get(`ide-recent-${project.id}`, []);
    return Array.isArray(stored) ? stored.filter(path => typeof path === "string" && path) : [];
  }

  function rememberRecent(project, path) {
    if (!project || !path) return;
    const next = [path, ...recentPaths(project).filter(item => item !== path)].slice(0, MAX_RECENT_FILES);
    Studio.store.set(`ide-recent-${project.id}`, next);
  }

  function showExplorer(panel = "files") {
    if (layout) {
      const view = layout.read();
      if (view && view.sidebar.collapsed) {
        layout.setCollapsed("sidebar", false, false);
        layout.apply();
      }
    }
    if (sidebarTabs) sidebarTabs.select(panel);
  }

  function focusMode() {
    return Boolean(state.focusMode && state.viewActive);
  }

  function applyFocusMode() {
    document.body.classList.toggle("ide-focus", focusMode());
    const button = $("ide-focus-toggle");
    if (!button) return;
    button.setAttribute("aria-pressed", String(Boolean(state.focusMode)));
    button.title = state.focusMode
      ? "Exit focus mode (Ctrl+Alt+Z)" : "Focus mode (Ctrl+Alt+Z)";
    button.setAttribute("aria-label", button.title);
  }

  function setFocusMode(on, options = {}) {
    state.focusMode = Boolean(on);
    Studio.store.set("ide-focus-mode", state.focusMode);
    withLayoutAnimation(() => {
      applyFocusMode();
      if (layout) layout.apply();
    });
    if (!options.silent) {
      Studio.toast(state.focusMode
        ? "Focus mode: IDE expanded to the full window. Panels stay visible."
        : "Focus mode off: sidebar and top bar restored.", "info");
    }
  }

  function toggleFocusMode() {
    setFocusMode(!state.focusMode);
  }

  /* Focus mode only hides the global Studio chrome; the IDE's own pane buttons
     keep toggling their panels normally. */
  function togglePane(name) {
    if (!layout) return;
    layout.toggle(name);
  }

  function rememberProjects() {
    Studio.store.set("ide-open-projects", state.projects);
    Studio.store.set("ide-active-project", activeWorkspaceId());
  }

  function viewAlive(project) {
    if (!project || !state.workspaces.has(project.id)) return false;
    if (project.viewId) return state.views.get(project.viewId) === project;
    return true;
  }

  /* The view whose UI owns a shared workspace right now, even when the caller
     is a background agent tab assigned to that same workspace. */
  function activeWorkspaceView(project) {
    if (!project || state.workspaces.get(project.id) !== workspaceBase(project)) return null;
    if (isActive(project)) return project;
    const active = activeProject();
    return active && active.id === project.id ? active : null;
  }

  function persistAgentTabs() {
    const tabs = [];
    for (const tab of state.agentTabs) {
      const view = state.views.get(tab.id);
      if (!view || !state.projects.includes(tab.workspace)) continue;
      const sessionId = view.session && view.session.id
        ? view.session.id
        : (typeof view.sessionId === "string" ? view.sessionId : (tab.sessionId || ""));
      const title = view.session && view.session.title
        ? view.session.title
        : (sessionId ? (tab.title || "") : "");
      tab.sessionId = sessionId;
      tab.title = title;
      tabs.push({ id: tab.id, workspace: tab.workspace, session: sessionId, title });
    }
    Studio.store.set("ide-agent-tabs", tabs.slice(0, MAX_AGENT_TABS));
    Studio.store.set("ide-active-agent-tab", state.active || "");
  }

  function rememberAgentTabs() {
    persistAgentTabs();
    renderAgentTabs();
  }

  function rememberProject(project) {
    if (!viewAlive(project)) return;  // detached by Clean session
    Studio.store.set(`ide-tabs-${project.id}`, project.open.map(tab => tab.path).slice(0, 40));
    Studio.store.set(`ide-active-tab-${project.id}`, project.activePath || "");
    Studio.store.set(`ide-session-${project.id}`, (project.session && project.session.id) || "");
    Studio.store.set(`ide-expanded-${project.id}`, Array.from(project.expanded).slice(0, 400));
    rememberProjects();
    rememberAgentTabs();
  }

  function fileUrl(id, path, query) {
    return `/api/ide/workspaces/${encodeURIComponent(id)}/file${Studio.query({ path, ...(query || {}) })}`;
  }

  function previewUrl(id, path, query) {
    return `/api/ide/workspaces/${encodeURIComponent(id)}/preview${Studio.query({ path, ...(query || {}) })}`;
  }

  function editModelFor(project) {
    if (!project) return "";
    return project.model || state.model
      || (isActive(project) && $("ide-model") ? $("ide-model").value : "") || "";
  }

  function treeUrl(id, path, depth) {
    return `/api/ide/workspaces/${encodeURIComponent(id)}/tree${Studio.query({ path, depth })}`;
  }

  function sessionUrl(id) {
    return `/api/ide/sessions/${encodeURIComponent(id)}`;
  }

  function terminalUrl(id) {
    return `/api/ide/workspaces/${encodeURIComponent(id)}/terminal`;
  }

  /* -- status and chrome ---------------------------------------------------- */
  function updateModeBadge() {
    const current = modeFor(activeProject());
    $("ide-status-mode").textContent = MODE_LABELS[current] || "Auto";
    $("ide-status-mode").className = `badge${current === "auto" ? " running" : current === "ask" ? " paused" : ""}`;
    const hint = {
      ask: "Ask mode reads and diagnoses only. Switch to Edit to let the agent change files.",
      edit: "Edit mode snapshots every change; undo it from More → Revert session edits.",
      auto: state.info && state.info.shell_enabled
        ? "Auto mode can edit, delete and run shell commands. Every change is snapshotted."
        : "Auto mode can edit and delete. Shell stays off until MARIANA_AGENT_ALLOW_SHELL=1.",
    }[current];
    /* Keep the keyboard hint in the empty composer. The mode explanation is
       still one hover away and the status bar names the current mode. */
    const input = $("ide-message");
    input.placeholder = "Message the agent...";
    input.title = hint;
  }

  function updateFollowControl() {
    const button = $("ide-follow-agent");
    const on = Boolean(state.followAgent);
    button.setAttribute("aria-pressed", String(on));
    button.title = on
      ? "Following the agent — click to stop"
      : "Track the agent's location as it reads and edits files";
    button.setAttribute("aria-label", on ? "Stop following agent edits" : "Follow agent edits");
  }

  function toggleFollowAgent() {
    state.followAgent = !state.followAgent;
    Studio.store.set("ide-follow-agent", state.followAgent);
    updateFollowControl();
    Studio.toast(state.followAgent
      ? "Following the agent: the files it reads and edits open at their location."
      : "Stopped following the agent.", "info");
  }

  function updateSendButton(project) {
    if (project && !isActive(project)) return;
    const send = $("ide-send");
    const input = $("ide-message");
    const draft = input ? input.value.trim() : "";
    const sending = Boolean(project && project.sending);
    const running = Boolean(project && project.running);
    send.disabled = !project || !project.id || sending || !draft;
    const label = sending ? "Sending task" : running ? "Queue message" : "Send message";
    const short = sending ? "Sending…" : running ? "Queue" : "Send";
    if (send.dataset.label !== short) send.dataset.label = short;
    const title = !project ? "Open a project to start a task."
      : sending ? "Sending the task…"
        : !draft ? "Type a task first (Enter)"
          : running ? "Queue this message for after the current run (Enter)"
            : "Send the task (Enter). Ctrl+Enter also follows the agent's reads and edits; Ctrl+Shift+Enter interrupts and sends now.";
    if (send.title !== title) send.title = title;
    if (send.__ariaLabel !== label) {
      send.__ariaLabel = label;
      send.setAttribute("aria-label", label);
    }
  }

  function runClock(seconds) {
    const total = Math.max(0, Math.floor(seconds || 0));
    const minutes = Math.floor(total / 60);
    const rest = total % 60;
    if (minutes >= 60) {
      return `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
    }
    return `${minutes}:${String(rest).padStart(2, "0")}`;
  }

  function runElapsedSeconds(project) {
    const base = Number(project.runElapsed) || 0;
    if (!project.running || !project.runElapsedAt) return base;
    return base + Math.max(0, (performance.now() - project.runElapsedAt) / 1000);
  }

  function paintRunStrip(project) {
    if (!project || !isActive(project)) return;
    const strip = $("ide-run-strip");
    if (!strip) return;
    const visible = Boolean(project.running && project.runBudget);
    strip.classList.toggle("hidden", !visible);
    if (!visible) return;
    const budget = project.runBudget;
    const limit = Number(budget.limit) || 0;
    const iteration = Number(budget.iteration) || 0;
    $("ide-run-steps").textContent = limit ? `${iteration} / ${limit}` : String(iteration);
    const parts = [];
    if (Number(budget.autoContinues) > 0) parts.push(`${budget.autoContinues}× auto-continue`);
    if (budget.autonomous) parts.push("autonomous");
    $("ide-run-auto").textContent = parts.join(" · ");
    const tool = project.runTool;
    if (tool) {
      $("ide-run-tool").textContent = `${tool.label} · ${runClock((Date.now() - tool.started) / 1000)}`;
      $("ide-run-tool").title = tool.detail || tool.label;
    } else {
      $("ide-run-tool").textContent = "Thinking…";
      $("ide-run-tool").title = "";
    }
    const percent = project.preview && project.preview.budget
      ? Number(project.preview.budget.percent) : NaN;
    $("ide-run-context").textContent = Number.isFinite(percent)
      ? `Context ${Math.round(percent)}%` : "";
    $("ide-run-elapsed").textContent = runClock(runElapsedSeconds(project));
    const planDuration = typeof document.getElementById === "function"
      ? document.getElementById("ide-plan-duration-text") : null;
    if (planDuration) planDuration.textContent = planDurationText(runElapsedSeconds(project));
    const stopButton = $("ide-run-stop-step");
    if (stopButton) {
      const stopped = Boolean(budget.stopRequested);
      stopButton.disabled = stopped;
      stopButton.textContent = stopped ? "Stopping after step…" : "Stop after step";
    }
  }

  function stopRunStripTimer(project) {
    if (project.runTimer) {
      clearInterval(project.runTimer);
      project.runTimer = null;
    }
  }

  function renderRunStrip(project) {
    if (!project || !isActive(project)) return;
    if (project.running && project.runBudget) {
      if (!project.runTimer) {
        project.runTimer = setInterval(() => {
          if (!project.running) { stopRunStripTimer(project); renderRunStrip(project); return; }
          paintRunStrip(project);
        }, 500);
      }
    } else {
      stopRunStripTimer(project);
    }
    paintRunStrip(project);
  }

  function updateBusy(project) {
    renderAgentTabs();
    if (!isActive(project)) return;
    updateSendButton(project);
    $("ide-stop").classList.toggle("hidden", !project || !project.running);
    $("ide-run-badge").classList.toggle("hidden", !project || !project.running);
    const status = project && project.statusText
      ? project.statusText
      : project && project.running ? "Working…" : "";
    $("ide-agent-status").textContent = status;
    $("ide-agent-status").title = status;
    const heading = $("ide-session-title");
    if (heading) heading.title = heading.textContent || "";
    renderRunStrip(project);
  }

  function updateWorkspaceState() {
    const project = activeProject();
    const tab = project ? project.open.find(item => item.path === project.activePath) : null;
    const hasProject = Boolean(project && project.id);
    updateSendButton(project);
    const activeFile = $("ide-active-file");
    const activeFileName = $("ide-active-file-name");
    const activePath = project && project.activePath ? project.activePath : "";
    if (activeFileName) activeFileName.textContent = activePath || (hasProject ? "No active file" : "No file open");
    if (activeFile) {
      activeFile.classList.toggle("muted", !activePath);
      activeFile.title = activePath ? `Active file: ${activePath}` : "No active file";
    }
    $("ide-message").disabled = !hasProject;
    $("ide-message").placeholder = hasProject
      ? "Message the agent..."
      : "Open a project to start a task.";
    $("ide-compose-expand").disabled = !hasProject;
    $("ide-model").disabled = !hasProject;
    for (const button of $("ide-mode").querySelectorAll("button")) button.disabled = !hasProject;
    $("ide-effort").disabled = !hasProject;
    $("ide-fast").disabled = !hasProject;
    $("ide-autonomous").disabled = !hasProject;
    $("ide-session-menu").disabled = !hasProject;
    $("ide-3d-toggle").disabled = !hasProject;
    if ($("ide-agent-threads")) $("ide-agent-threads").disabled = !hasProject;
    for (const id of ["ide-image", "ide-use-selection", "ide-context-add", "ide-prompt-menu"]) {
      $(id).disabled = !hasProject;
    }
    $("ide-save").disabled = !tab || tab.kind !== "text" || tab.readonly || tab.partial;
    $("ide-quick-open").disabled = !project;
    $("ide-status-file").textContent = tab
      ? (tab.kind === "binary" ? `${tab.path} · ${tab.mime || "binary"}` : tab.path)
      : "No file open";
    const position = tab && tab.editor ? tab.editor.position : null;
    $("ide-status-position").textContent = position
      ? `Ln ${position.index + 1}, Col ${position.column}` : "";
    $("ide-voice").disabled = !hasProject;
    $("ide-budget-open").disabled = !hasProject;
    if ($("ide-agent-options-toggle")) $("ide-agent-options-toggle").disabled = !hasProject;
    updateModelPickerTitle();
    updateProblemsBadge(project, tab);
    updateUsageBadge(project);
    updateBudgetMeter(project);
    updateVoiceControls(project);
  }

  /* -- terminal ------------------------------------------------------------ */
  function terminalAvailable() {
    return Boolean(state.info && state.info.shell_enabled);
  }

  function updateTerminalHeader(project) {
    const cwd = $("ide-terminal-cwd");
    if (!cwd) return;
    cwd.textContent = project ? (project.terminalCwd || ".") : ".";
    cwd.title = project && project.terminalCwd ? project.terminalCwd : "Workspace root";
    $("ide-terminal-toggle").setAttribute(
      "aria-pressed", String(Boolean(project && project.terminalOpen)));
    $("ide-terminal").classList.toggle(
      "hidden", !(project && project.terminalOpen));
    const available = terminalAvailable();
    const busy = Boolean(project && project.terminalBusy);
    const suggesting = Boolean(project && project.terminalSuggesting);
    const input = $("ide-terminal-input");
    input.disabled = !project || !available || busy;
    input.placeholder = !available ? "Shell is disabled on this server"
      : busy ? "A command is running…" : "Type a command, or ask with ? (e.g. ? find the largest files)";
    $("ide-terminal-run").disabled = input.disabled;
    const ask = $("ide-terminal-ai");
    ask.disabled = !project || !available || busy || suggesting;
    ask.setAttribute("aria-busy", String(suggesting));
    $("ide-terminal-stop").classList.toggle("hidden", !busy);
  }

  function applyTerminalSide(project) {
    const column = $("ide-editor-column");
    if (!column) return;
    const detached = Studio.panels && Studio.panels.get("ide-terminal")
      && Studio.panels.get("ide-terminal").floating;
    const right = Studio.store.get("ide-terminal-side", "bottom") === "right";
    column.classList.toggle("terminal-right",
      !detached && right && Boolean(project && project.terminalOpen));
    const grip = $("ide-terminal-grip");
    if (grip) grip.setAttribute("aria-orientation", right ? "vertical" : "horizontal");
    applyTerminalSize();
    paintTerminalGrip(right, terminalSize(right));
  }

  function terminalSize(right) {
    const key = right ? "ide-right-dock-width" : "ide-terminal-height";
    const fallback = right ? 420 : 240;
    const stored = Number(Studio.store.get(key, fallback));
    return clampTerminalSize(right, Number.isFinite(stored) ? stored : fallback);
  }

  function clampTerminalSize(right, value) {
    if (!right) return Math.max(120, Math.min(600, value));
    const column = $("ide-editor-column");
    const width = column ? column.clientWidth : 0;
    // Leave room for the editor; a hidden column keeps the stored preference.
    const room = width > 260 ? width - 260 : 900;
    return Math.max(220, Math.min(900, room, value));
  }

  function paintTerminalSize(right, value) {
    const column = $("ide-editor-column");
    if (!column) return;
    column.style.setProperty(right ? "--ide-right-dock-width" : "--ide-terminal-height",
      `${value}px`);
  }

  function paintTerminalGrip(right, value) {
    const grip = $("ide-terminal-grip");
    if (!grip) return;
    const minimum = right ? 220 : 120;
    const maximum = right ? 900 : 600;
    const size = Math.round(value);
    grip.setAttribute("aria-orientation", right ? "vertical" : "horizontal");
    grip.setAttribute("aria-valuemin", String(minimum));
    grip.setAttribute("aria-valuemax", String(maximum));
    grip.setAttribute("aria-valuenow", String(size));
    grip.setAttribute("aria-valuetext", `Terminal ${right ? "width" : "height"} ${size} pixels`);
    grip.title = "Terminal: drag to resize · double-click or Enter to hide";
  }

  function applyTerminalSize() {
    paintTerminalSize(true, terminalSize(true));
    paintTerminalSize(false, terminalSize(false));
  }

  function wireTerminalResize() {
    const grip = $("ide-terminal-grip");
    if (!grip) return;
    let drag = null;
    const current = () => $("ide-editor-column").classList.contains("terminal-right");
    const commit = (right, value) => {
      const size = clampTerminalSize(right, value);
      paintTerminalSize(right, size);
      paintTerminalGrip(right, size);
      return size;
    };
    const close = () => toggleTerminal(activeProject(), false);
    grip.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      const right = current();
      const size = terminalSize(right);
      drag = { right, start: right ? event.clientX : event.clientY, size, last: size, snap: false };
      grip.setPointerCapture(event.pointerId);
      grip.classList.add("dragging");
      grip.classList.remove("snap");
      document.body.classList.add(right ? "pane-resizing-x" : "pane-resizing-y");
      const column = $("ide-editor-column");
      if (column) column.classList.add("resizing");
      event.preventDefault();
    });
    grip.addEventListener("pointermove", event => {
      if (!drag) return;
      const delta = drag.right ? drag.start - event.clientX : drag.start - event.clientY;
      const minimum = drag.right ? 220 : 120;
      const wanted = drag.size + delta;
      drag.snap = wanted < minimum - 48;
      grip.classList.toggle("snap", drag.snap);
      drag.last = commit(drag.right, wanted);
    });
    const finish = (event, cancelled) => {
      if (!drag) return;
      const snap = drag.snap;
      const right = drag.right;
      const last = drag.last;
      drag = null;
      grip.classList.remove("dragging", "snap");
      document.body.classList.remove("pane-resizing-x", "pane-resizing-y");
      const column = $("ide-editor-column");
      if (column) column.classList.remove("resizing");
      if (event && grip.hasPointerCapture(event.pointerId)) {
        grip.releasePointerCapture(event.pointerId);
      }
      if (cancelled) {
        applyTerminalSide(activeProject());
      } else if (snap) {
        close();
      } else {
        Studio.store.set(right ? "ide-right-dock-width" : "ide-terminal-height", last);
      }
    };
    grip.addEventListener("pointerup", event => finish(event, false));
    grip.addEventListener("pointercancel", event => finish(event, true));
    grip.addEventListener("dblclick", event => {
      event.preventDefault();
      close();
    });
    grip.addEventListener("keydown", event => {
      const right = current();
      const step = event.shiftKey ? 48 : 16;
      const grow = right ? "ArrowLeft" : "ArrowUp";
      const shrink = right ? "ArrowRight" : "ArrowDown";
      if (event.key === "Enter" || event.key === " " || event.key === "Home") {
        event.preventDefault();
        close();
        return;
      }
      if (event.key === "End") {
        event.preventDefault();
        const value = commit(right, right ? 900 : 600);
        Studio.store.set(right ? "ide-right-dock-width" : "ide-terminal-height", value);
        return;
      }
      if (![grow, shrink].includes(event.key)) return;
      event.preventDefault();
      const size = terminalSize(right);
      const value = commit(right, size + (event.key === grow ? step : -step));
      Studio.store.set(right ? "ide-right-dock-width" : "ide-terminal-height", value);
    });
  }

  /* -- team panel ---------------------------------------------------------- */
  function teamSide() {
    return Studio.store.get("ide-team-side", "bottom") === "right" ? "right" : "bottom";
  }

  function teamSize(right) {
    const key = right ? "ide-team-width" : "ide-team-height";
    const fallback = right ? 380 : 320;
    const stored = Number(Studio.store.get(key, fallback));
    const value = Number.isFinite(stored) ? stored : fallback;
    return right ? Math.max(220, Math.min(760, value)) : Math.max(180, Math.min(600, value));
  }

  function paintTeamSize(right, value) {
    const column = $("ide-editor-column");
    if (!column) return;
    column.style.setProperty(right ? "--ide-team-width" : "--ide-team-height", `${value}px`);
  }

  function paintTeamGrip(right, value) {
    const grip = $("ide-team-grip");
    if (!grip) return;
    const size = Math.round(value);
    grip.setAttribute("aria-orientation", right ? "vertical" : "horizontal");
    grip.setAttribute("aria-valuemin", String(right ? 220 : 180));
    grip.setAttribute("aria-valuemax", String(right ? 760 : 600));
    grip.setAttribute("aria-valuenow", String(size));
    grip.setAttribute("aria-valuetext", `Team panel ${right ? "width" : "height"} ${size} pixels`);
  }

  function applyTeamSide(project) {
    const column = $("ide-editor-column");
    if (!column) return;
    const detached = Studio.panels && Studio.panels.get("ide-team")
      && Studio.panels.get("ide-team").floating;
    const open = Boolean(project && project.teamOpen);
    const right = !detached && open && teamSide() === "right";
    column.classList.toggle("team-right", right);
    const grip = $("ide-team-grip");
    if (grip) grip.setAttribute("aria-orientation", right ? "vertical" : "horizontal");
    paintTeamSize(false, teamSize(false));
    paintTeamSize(true, teamSize(true));
    paintTeamGrip(right, teamSize(right));
    const toggle = $("ide-team-toggle");
    if (toggle) toggle.setAttribute("aria-pressed", String(open));
    const panel = $("ide-team");
    if (panel) panel.classList.toggle("hidden", !open);
  }

  function setTeamDock(side, options = {}) {
    const next = side === "right" ? "right" : "bottom";
    if (next === teamSide()) return;
    if (next === "right") {
      // The editor column has one right-hand column; the team panel joins it.
      Studio.store.set("ide-terminal-side", "bottom");
      Studio.store.set("ide-browser-side", "bottom");
      applyTerminalSide(activeProject());
      if (Studio.browserPanel) Studio.browserPanel.applySide();
    }
    Studio.store.set("ide-team-side", next);
    withLayoutAnimation(() => applyTeamSide(activeProject()));
    if (!options.silent) Studio.toast(`Team panel docked at the ${next}.`, "success");
  }

  function setTeamPanelSize(value) {
    const right = teamSide() === "right";
    const wanted = Number(value);
    const size = right ? Math.max(220, Math.min(760, wanted)) : Math.max(180, Math.min(600, wanted));
    Studio.store.set(right ? "ide-team-width" : "ide-team-height", size);
    paintTeamSize(right, size);
    paintTeamGrip(right, size);
  }

  function toggleTeam(project, next) {
    if (!project || !project.id) {
      Studio.toast("Open a project first.", "info");
      return;
    }
    project.teamOpen = next === undefined ? !project.teamOpen : Boolean(next);
    if (project.teamOpen && teamSide() === "right" && terminalDock() === "right") {
      Studio.store.set("ide-terminal-side", "bottom");
      applyTerminalSide(project);
    }
    applyTeamSide(project);
    if (Studio.teamPanel) {
      if (project.teamOpen) Studio.teamPanel.activate();
      else Studio.teamPanel.deactivate();
    }
    if (!project.teamOpen) {
      const active = document.activeElement;
      if (active && active.closest && active.closest("#ide-team")) {
        $("ide-team-toggle").focus({ preventScroll: true });
      }
      if (Studio.teamPanel && Studio.teamPanel.room) {
        Studio.toast("The team call continues in the background; open Team and choose "
          + "Leave to hang up.", "info");
      }
    }
  }

  function wireTeamResize() {
    const grip = $("ide-team-grip");
    if (!grip) return;
    let drag = null;
    const current = () => $("ide-editor-column").classList.contains("team-right");
    const commit = (right, wanted) => {
      const size = right ? Math.max(220, Math.min(760, wanted)) : Math.max(180, Math.min(600, wanted));
      paintTeamSize(right, size);
      paintTeamGrip(right, size);
      return size;
    };
    const close = () => toggleTeam(activeProject(), false);
    grip.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      const right = current();
      drag = { right, start: right ? event.clientX : event.clientY, size: teamSize(right), last: 0 };
      grip.setPointerCapture(event.pointerId);
      grip.classList.add("dragging");
      document.body.classList.add(right ? "pane-resizing-x" : "pane-resizing-y");
      event.preventDefault();
    });
    grip.addEventListener("pointermove", event => {
      if (!drag) return;
      const delta = drag.right ? drag.start - event.clientX : drag.start - event.clientY;
      drag.last = commit(drag.right, drag.size + delta);
    });
    const finish = (event, cancelled) => {
      if (!drag) return;
      const right = drag.right;
      const last = drag.last;
      drag = null;
      grip.classList.remove("dragging");
      document.body.classList.remove("pane-resizing-x", "pane-resizing-y");
      if (event && grip.hasPointerCapture(event.pointerId)) {
        grip.releasePointerCapture(event.pointerId);
      }
      if (cancelled) applyTeamSide(activeProject());
      else if (last) Studio.store.set(right ? "ide-team-width" : "ide-team-height", last);
    };
    grip.addEventListener("pointerup", event => finish(event, false));
    grip.addEventListener("pointercancel", event => finish(event, true));
    grip.addEventListener("dblclick", event => {
      event.preventDefault();
      close();
    });
    grip.addEventListener("keydown", event => {
      const right = current();
      const step = event.shiftKey ? 48 : 16;
      const grow = right ? "ArrowLeft" : "ArrowUp";
      const shrink = right ? "ArrowRight" : "ArrowDown";
      if (event.key === "Enter" || event.key === " " || event.key === "Home") {
        event.preventDefault();
        close();
        return;
      }
      if (event.key === "End") {
        event.preventDefault();
        const size = commit(right, right ? 760 : 600);
        Studio.store.set(right ? "ide-team-width" : "ide-team-height", size);
        return;
      }
      if (![grow, shrink].includes(event.key)) return;
      event.preventDefault();
      const size = commit(right, teamSize(right) + (event.key === grow ? step : -step));
      Studio.store.set(right ? "ide-team-width" : "ide-team-height", size);
    });
  }

  function setTerminalInput(project, value) {
    const input = $("ide-terminal-input");
    const next = String(value ?? "");
    if (input && input.value !== next) input.value = next;
    if (project) project.terminalDraft = next;
  }

  function renderTerminal(project) {
    updateTerminalHeader(project);
    applyTerminalSide(project);
    applyTeamSide(project);
    const output = $("ide-terminal-output");
    if (!project) {
      output.textContent = "";
      setTerminalInput(null, "");
      return;
    }
    output.textContent = !terminalAvailable() && !project.terminalOutput
      ? SHELL_DISABLED_TEXT : project.terminalOutput;
    output.scrollTop = project.terminalFollow === false
      ? Math.min(project.terminalScrollTop || 0, output.scrollHeight)
      : output.scrollHeight;
  }

  /* Measure and auto-scroll at most once per frame; a command can produce
     dozens of output chunks before the browser paints. */
  function scheduleTerminalLayout(project, view, output) {
    if (view.terminalLayoutFrame) return;
    const run = () => {
      view.terminalLayoutFrame = 0;
      if (activeWorkspaceView(project) !== view) return;
      // While the view or panel is hidden, scrollHeight/clientHeight are zero;
      // keep the last known follow state so returning does not jump to the top.
      const measurable = output.clientHeight > 0;
      if (measurable) {
        view.terminalFollow = output.scrollHeight - output.scrollTop - output.clientHeight < 24;
        view.terminalScrollTop = output.scrollTop;
      }
      if (measurable && view.terminalFollow) output.scrollTop = output.scrollHeight;
    };
    view.terminalLayoutFrame = true;
    const frame = typeof requestAnimationFrame === "function"
      ? requestAnimationFrame(run) : setTimeout(run, 16);
    if (view.terminalLayoutFrame === true) view.terminalLayoutFrame = frame;
  }

  function appendTerminal(project, text) {
    if (!project || !text) return;
    let next = `${project.terminalOutput}${text}`;
    const trimmed = next.length > TERMINAL_OUTPUT_CHARS;
    if (trimmed) {
      // Keep a visible marker so a bounded buffer never looks like a complete log.
      next = TERMINAL_OMITTED + next.slice(-(TERMINAL_OUTPUT_CHARS - TERMINAL_OMITTED.length));
    }
    project.terminalOutput = next;
    const view = activeWorkspaceView(project);
    if (!view) return;
    const output = $("ide-terminal-output");
    if (!output) return;
    if (trimmed) {
      output.textContent = project.terminalOutput;
    } else {
      const last = output.lastChild;
      if (last && last.nodeType === 3 && typeof last.appendData === "function") last.appendData(text);
      else output.append(document.createTextNode(text));
    }
    scheduleTerminalLayout(project, view, output);
  }

  function focusTerminalInput() {
    const input = $("ide-terminal-input");
    const active = document.activeElement;
    const inside = active && active.closest && active.closest("#ide-terminal");
    if (inside || active === document.body) {
      input.focus({ preventScroll: true });
    }
  }

  function setTerminalBusy(project, busy) {
    if (!project) return;
    project.terminalBusy = Boolean(busy);
    if (!project.terminalBusy) project.terminalController = null;
    const view = activeWorkspaceView(project);
    if (!view) return;
    updateTerminalHeader(view);
    if (!project.terminalBusy && project.terminalOpen && terminalAvailable()) {
      focusTerminalInput();
    }
  }

  function toggleTerminal(project, next) {
    if (!project || !project.id) {
      Studio.toast("Open a project first.", "info");
      return;
    }
    project.terminalOpen = next === undefined ? !project.terminalOpen : Boolean(next);
    renderTerminal(project);
    if (!project.terminalOpen) {
      const active = document.activeElement;
      if (active && active.closest && active.closest("#ide-terminal")) {
        $("ide-terminal-toggle").focus({ preventScroll: true });
      }
      return;
    }
    if (!terminalAvailable()) {
      Studio.toast("Shell is disabled on this server. Enable OS access in Settings → Workbench.",
        "info");
      return;
    }
    requestAnimationFrame(() => $("ide-terminal-input").focus({ preventScroll: true }));
  }

  function openTerminalAt(project, path) {
    if (!project || !project.id) return;
    project.terminalCwd = String(path || "");
    rememberProject(project);
    if (project.terminalOpen) renderTerminal(project);
    else toggleTerminal(project, true);
    if (isActive(project) && project.terminalOpen && terminalAvailable()) {
      requestAnimationFrame(() => focusTerminalInput());
    }
  }

  function clearTerminal(project) {
    if (!project) return;
    project.terminalOutput = "";
    project.terminalFollow = true;
    project.terminalScrollTop = 0;
    renderTerminal(project);
    if (project.terminalOpen && terminalAvailable()) {
      $("ide-terminal-input").focus({ preventScroll: true });
    }
  }

  async function suggestTerminalCommand(project, prompt) {
    const request = String(prompt || "").trim();
    if (!project || !project.id || !request || project.terminalSuggesting) return;
    project.terminalSuggesting = true;
    const startView = activeWorkspaceView(project);
    if (startView) updateTerminalHeader(startView);
    appendTerminal(project, `? ${request}\n`);
    try {
      const tail = String(project.terminalOutput || "").slice(-4000);
      const result = await api(
        `/api/ide/workspaces/${encodeURIComponent(project.id)}/terminal/suggest`,
        { body: { prompt: request, cwd: project.terminalCwd || "", history: tail,
          model: project.model || state.model || "" } });
      const command = String(result.command || "").trim();
      if (!command) throw new Error("The model returned no command. Rephrase the request.");
      const view = activeWorkspaceView(project);
      if (!view) {
        appendTerminal(project, `Suggested command: ${command}\n`);
        return;
      }
      const input = $("ide-terminal-input");
      if (project.terminalBusy) {
        appendTerminal(project,
          `Suggested command (not inserted while a command runs): ${command}\n`);
        return;
      }
      if (input.value.trim()) {
        appendTerminal(project, `Suggested command (not inserted because you typed): ${command}\n`);
        return;
      }
      setTerminalInput(view, command);
      input.focus({ preventScroll: true });
      input.select();
      appendTerminal(project, "Suggested command — review it, then press Enter:\n"
        + `  ${command}\n`);
    } catch (error) {
      appendTerminal(project, `${error.message || "Could not write a command."}\n`);
      Studio.toast(error.message || "Could not write a command.", "error");
    } finally {
      project.terminalSuggesting = false;
      const view = activeWorkspaceView(project);
      if (view) updateTerminalHeader(view);
    }
  }

  function stopTerminal(project) {
    if (project && project.terminalController) project.terminalController.abort();
  }

  function terminalEvent(project, event) {
    if (!project || !event || typeof event !== "object") return;
    if (event.type === "start") {
      project.terminalCwd = String(event.cwd || "");
      const view = activeWorkspaceView(project);
      if (view) updateTerminalHeader(view);
      return;
    }
    if (event.type === "output") {
      appendTerminal(project, String(event.text || ""));
      return;
    }
    if (event.type === "done") {
      project.terminalCwd = event.cwd ?? project.terminalCwd;
      if (project.terminalOutput && !project.terminalOutput.endsWith("\n")) {
        appendTerminal(project, "\n");
      }
      let note = "";
      if (event.error) note = `${event.error}\n`;
      else if (event.warning) note = `${event.warning}\n`;
      else if (event.timed_out) note = `Timed out after ${Math.round(Number(event.elapsed) || 0)} s.\n`;
      else if (!event.ok) {
        note = event.returncode !== null && event.returncode !== undefined
          ? `Exited with code ${event.returncode}.\n` : "The command did not finish.\n";
      }
      if (event.truncated) note += "[Output was truncated; rerun a narrower command to see the rest.]\n";
      if (note) appendTerminal(project, note);
      setTerminalBusy(project, false);
      return;
    }
    if (event.type === "error") {
      appendTerminal(project, `${String(event.error || "The terminal failed.")}\n`);
      setTerminalBusy(project, false);
    }
  }

  async function runTerminal(project) {
    if (!project || !project.id || project.terminalBusy) return;
    if (!terminalAvailable()) {
      Studio.toast("Shell is disabled on this server.", "info");
      return;
    }
    const input = $("ide-terminal-input");
    const command = String(input.value || "").trim();
    if (!command) return;
    const wantsAi = command.startsWith("?") || /^ai(?:\s|$)/i.test(command);
    const natural = wantsAi
      ? command.replace(/^\?/, "").replace(/^ai(?:\s+|$)/i, "").trim() : "";
    if (wantsAi && !natural) {
      Studio.toast("Describe the command you want after ? or ai.", "info");
      return;
    }
    if (natural) {
      if (project.terminalSuggesting) {
        Studio.toast("Wait for the current command suggestion to finish.", "info");
        return;
      }
      setTerminalInput(project, "");
      await suggestTerminalCommand(project, natural);
      return;
    }
    if (command === "clear" || command === "cls") {
      setTerminalInput(project, "");
      clearTerminal(project);
      return;
    }
    project.terminalHistory.push(command);
    if (project.terminalHistory.length > TERMINAL_HISTORY) project.terminalHistory.shift();
    project.terminalHistoryIndex = project.terminalHistory.length;
    setTerminalInput(project, "");
    setTerminalBusy(project, true);
    appendTerminal(project, `${project.terminalCwd || "."} $ ${command}\n`);
    const controller = new AbortController();
    project.terminalController = controller;
    try {
      const result = await Studio.stream(terminalUrl(project.id), {
        command, cwd: project.terminalCwd || "",
      }, { signal: controller.signal, onEvent: event => terminalEvent(project, event) });
      if (result && !result.terminal && !controller.signal.aborted) {
        appendTerminal(project, "\nThe terminal stream ended unexpectedly.\n");
      }
    } catch (error) {
      if (controller.signal.aborted) appendTerminal(project, "[stopped]\n");
      else appendTerminal(project, `${error.message || "The terminal failed."}\n`);
    } finally {
      if (project.terminalController === controller) {
        setTerminalBusy(project, false);
      }
    }
  }

  function terminalHistoryKey(project, event) {
    if (!project || !project.terminalHistory.length) return;
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    if (event.isComposing || event.altKey || event.ctrlKey || event.metaKey
        || event.shiftKey) return;
    event.preventDefault();
    const history = project.terminalHistory;
    let index = Number.isInteger(project.terminalHistoryIndex)
      ? project.terminalHistoryIndex : history.length;
    if (event.key === "ArrowUp") index = Math.max(0, index - 1);
    else index = Math.min(history.length, index + 1);
    project.terminalHistoryIndex = index;
    const input = $("ide-terminal-input");
    setTerminalInput(project, index >= history.length ? "" : history[index]);
    requestAnimationFrame(() => {
      input.selectionStart = input.selectionEnd = input.value.length;
    });
  }

  function updateUsageBadge(project) {
    if (project && !isActive(project)) return;
    const badge = $("ide-status-tokens");
    const usage = project && project.usage;
    const prompt = Number(usage && usage.prompt_tokens) || 0;
    const completion = Number(usage && usage.completion_tokens) || 0;
    const total = prompt + completion;
    badge.classList.toggle("hidden", !total);
    if (!total) return;
    badge.textContent = `${format.compact(total)} tokens`;
    badge.title = `${format.number(prompt)} prompt + ${format.number(completion)} completion tokens (last run)`;
  }

  /* Re-estimate the draft locally so typing updates the meter without a request. */
  function liveBudget(project, draft) {
    const budget = project && project.preview && project.preview.budget;
    if (!budget) return null;
    const unit = budget.unit === "bytes" ? "bytes" : "tokens";
    if (project.budgetLocked) {
      const window = Number(budget.context_window) || 0;
      const used = Number(budget.used_tokens) || 0;
      return { budget, unit, used, window, percent: window ? used * 100 / window : 0 };
    }
    const value = String(draft === undefined ? ($("ide-message").value || "") : draft);
    const draftBase = budget.draft && Number(budget.draft.tokens) || 0;
    const cached = project && project.budgetDraftCache;
    const tokens = Studio.tokens || {};
    const measured = typeof tokens.advance === "function"
      ? tokens.advance(cached && cached.unit === unit ? cached : null, value, unit)
      : { count: typeof tokens.estimate === "function" ? tokens.estimate(value, unit) : 0 };
    const liveDraft = measured.count + 4;
    if (project) project.budgetDraftCache = measured;
    const used = Math.max(0, (Number(budget.used_tokens) || 0) - draftBase + liveDraft);
    const window = Number(budget.context_window) || 0;
    return {
      budget, unit, used, window,
      percent: window ? used * 100 / window : 0,
    };
  }

  function updateModelPickerTitle() {
    const select = $("ide-model");
    const picker = $("ide-model-picker");
    if (!select) return;
    const option = select.options ? select.options[select.selectedIndex] : null;
    const name = option && option.value ? option.textContent : "Default model";
    const title = `Coding model: ${name}`;
    if (picker) picker.title = title;
    select.title = title;
  }

  function updateBudgetMeter(project, draft) {
    if (project && !isActive(project)) return;
    const track = $("ide-budget-track");
    const fill = $("ide-budget-fill");
    const button = $("ide-budget-open");
    const text = $("ide-budget-text");
    const percentText = $("ide-budget-percent");
    const row = track ? track.closest(".ide-budget") : null;
    const live = project ? liveBudget(project, draft) : null;
    if (fill && fill.__dashArray !== String(BUDGET_RING)) {
      fill.__dashArray = String(BUDGET_RING);
      fill.setAttribute("stroke-dasharray", String(BUDGET_RING));
    }
    const dashOffset = live ? String(BUDGET_RING * (1 - Math.min(100, Math.max(0, live.percent)) / 100))
      : String(BUDGET_RING);
    if (fill && fill.__dashOffset !== dashOffset) {
      fill.__dashOffset = dashOffset;
      fill.setAttribute("stroke-dashoffset", dashOffset);
    }
    if (!live) {
      if (row) row.classList.remove("warning", "danger");
      if (percentText) percentText.textContent = "—";
      if (text) text.textContent = project ? "Context estimate unavailable." : "No project open.";
      if (button) {
        button.setAttribute("aria-label", "Open context and token analysis");
        button.title = project ? "Context estimate unavailable." : "Open a project to inspect context.";
      }
      if (project) renderCompactBanner(project, draft, null);
      return;
    }
    const percent = Math.max(0, live.percent);
    if (row) {
      row.classList.toggle("warning", percent >= 80 && percent <= 100);
      row.classList.toggle("danger", percent > 100);
    }
    if (fill && fill.__dashOffset !== dashOffset) {
      fill.__dashOffset = dashOffset;
      fill.setAttribute("stroke-dashoffset", dashOffset);
    }
    const shownPercent = format.percent(percent);
    if (percentText && percentText.textContent !== shownPercent) percentText.textContent = shownPercent;
    const modelName = live.budget.model && (live.budget.model.name || live.budget.model.id);
    const warnings = live.budget.warnings || [];
    let warning = null;
    for (const item of warnings) if (item && item.tone === "danger") { warning = item; break; }
    if (!warning) for (const item of warnings) if (item && item.tone === "warning") { warning = item; break; }
    const pinned = live.budget.pinned || null;
    const pinnedSelected = pinned ? Number(pinned.selected) || 0
      : Number(project && project.preview && project.preview.selected) || 0;
    const pinnedTotal = pinned ? Number(pinned.file_count) || 0 : pinnedSelected;
    const pinnedLabel = pinnedTotal
      ? `${pinnedSelected} of ${pinnedTotal} pinned file(s) included` : "No pinned files";
    if (text) {
      const nextText = `${format.number(Math.round(live.used))} of ${format.number(live.window)}`
        + ` ${live.unit} used (${shownPercent})${modelName ? ` for ${modelName}` : ""} · ${pinnedLabel}.`
        + (warning ? ` ${warning.text}` : "");
      if (text.textContent !== nextText) text.textContent = nextText;
    }
    if (button) {
      if (button.getAttribute("aria-label") !== "Open context and token analysis") {
        button.setAttribute("aria-label", "Open context and token analysis");
      }
      const nextTitle = `${pinnedLabel} · ${format.number(Math.round(live.used))} / `
        + `${format.number(live.window)} ${live.unit} used (${shownPercent})`
        + `${modelName ? ` · ${modelName}` : ""}${warning ? ` · ${warning.text}` : ""}`;
      if (button.title !== nextTitle) button.title = nextTitle;
    }
    if (project) renderCompactBanner(project, draft, live);
  }

  function voiceIdleTitle() {
    const voiceStatus = state.voiceStatus;
    const actions = " Voice actions: “Mariana send”, “Mariana stop”, “Mariana new conversation”, “Mariana read that” or “Mariana check project”.";
    if (!voiceStatus) return `Dictate a task.${actions}`;
    if (voiceStatus.available) {
      if (voiceStatus.machine_local) {
        return `Dictate with local speech recognition (${voiceStatus.label}); audio stays on this machine.${actions}`;
      }
      return `Dictate with ${voiceStatus.label}; audio is sent to the configured endpoint.${actions}`;
    }
    if (Studio.voice && Studio.voice.browserSupported()) {
      return `Dictate with browser speech recognition; your browser may use a remote service.${actions}`;
    }
    const install = voiceStatus && voiceStatus.install ? ` ${voiceStatus.install}` : "";
    const recording = Studio.voice && Studio.voice.recordingSupported
      && Studio.voice.recordingSupported();
    return recording
      ? `Voice input can record, but needs a transcription backend.${install}`
      : `Voice input needs a transcription backend or browser support.${install}`;
  }

  function updateVoiceButton(project, voiceState) {
    const button = $("ide-voice");
    if (!button) return;
    const active = ["recording", "listening", "transcribing"].includes(voiceState);
    button.classList.toggle("recording", voiceState === "recording" || voiceState === "listening");
    button.classList.toggle("transcribing", voiceState === "transcribing");
    button.setAttribute("aria-pressed", String(active));
    button.title = voiceState === "transcribing" ? "Transcribing voice input…"
      : active ? "Stop dictation" : voiceIdleTitle();
    button.setAttribute("aria-label", button.title);
  }

  function updateVoiceControls(project) {
    const auto = $("ide-voice-auto");
    auto.disabled = !project;
    if (!project || !isActive(project)) {
      if (!project) updateVoiceButton(null, "idle");
      return;
    }
    updateVoiceButton(project, project.voiceState || "idle");
    auto.setAttribute("aria-pressed", String(state.voiceAuto));
    auto.title = state.voiceAuto ? "Stop reading replies aloud automatically"
      : "Read replies aloud automatically";
    auto.setAttribute("aria-label", auto.title);
  }

  function lastAssistantText(project) {
    const transcript = (project && project.session && project.session.transcript) || [];
    for (let index = transcript.length - 1; index >= 0; index -= 1) {
      const entry = transcript[index];
      if (entry && entry.role === "assistant" && String(entry.text || "").trim()) {
        return String(entry.text);
      }
    }
    return "";
  }

  function readLastReply(project) {
    if (!Studio.voice || !Studio.voice.synthesisSupported()) {
      Studio.toast("This browser cannot read replies aloud.", "info");
      return;
    }
    const text = lastAssistantText(project);
    if (!text) {
      Studio.toast("There is no reply to read yet.", "info");
      return;
    }
    Studio.voice.speak(text, { onError: error => toastFor(project, error.message, "error") });
  }

  function runVoiceCommand(project, raw) {
    const command = Studio.voice && Studio.voice.wakeCommand
      ? Studio.voice.wakeCommand(raw) : "";
    if (!command) return false;
    const run = [
      [/^(send|send it|submit)( now)?$/, () => { if (isActive(project)) void sendMessage(); }],
      [/^(stop|stop the run|cancel)( the run)?$/, () => stopRun(project)],
      [/^(new conversation|new chat)$/, () => newSession(project)],
      [/^(save|save the file)$/, () => saveActive()],
      [/^(check project|run checks|check the project)$/, () => checkProject()],
      [/^(read that|read it|read the last reply|read aloud)$/, () => readLastReply(project)],
      [/^(stop reading|silence|stop speaking)$/, () => Studio.voice.stopSpeaking()],
      [/^(refresh files|refresh the explorer|refresh)$/, () =>
        refreshTree(project, { deep: true })],
    ].find(([pattern]) => pattern.test(command));
    if (!run) return false;
    run[1]();
    setStatus(project, `Voice action: ${command}.`);
    return true;
  }

  function stopDictation(project, cancel = false) {
    const handle = project && project.voice;
    if (!handle) return;
    if (cancel) {
      project.voiceToken += 1;
      project.voice = null;
      project.voiceState = "idle";
      try { handle.cancel(); } catch (error) { /* already stopped */ }
      if (isActive(project)) {
        updateVoiceButton(project, "idle");
        updateVoiceControls(project);
      }
      return;
    }
    try { handle.stop(); } catch (error) { /* already stopped */ }
  }

  async function toggleDictation(project) {
    if (!project) {
      Studio.toast("Open a project first.", "info");
      return;
    }
    if (!Studio.voice) {
      Studio.toast("Voice support did not load; reload Studio and try again.", "error");
      return;
    }
    if (project.voice) {
      if (project.voiceState === "transcribing") stopDictation(project, true);
      else stopDictation(project, false);
      return;
    }
    if (project.voiceState === "starting") {
      project.voiceToken += 1;
      project.voiceState = "idle";
      if (isActive(project)) updateVoiceControls(project);
      return;
    }
    const token = ++project.voiceToken;
    project.voiceState = "starting";
    if (isActive(project)) updateVoiceControls(project);
    let failed = false;
    const input = $("ide-message");
    const insert = text => {
      if (token !== project.voiceToken || !isActive(project)) return;
      const caret = Number.isFinite(input.selectionStart) ? input.selectionStart : input.value.length;
      const before = input.value.slice(0, caret);
      const space = before && !/\s$/.test(before) ? " " : "";
      input.setRangeText(`${space}${text}`, caret, caret, "end");
      input.focus();
      project.draft = input.value;
      onComposerInput();
      updateBudgetMeter(project, input.value);
    };
    let active = null;
    try {
      active = await Studio.voice.dictate({
        language: document.documentElement.lang || navigator.language || "en-US",
        onState(voiceState) {
          if (token !== project.voiceToken) return;
          project.voiceState = voiceState;
          if (isActive(project)) updateVoiceButton(project, voiceState);
          if (voiceState === "transcribing") setStatus(project, "Transcribing voice input…");
          if (voiceState === "idle") {
            project.voice = null;
            project.voiceState = "idle";
            if (isActive(project)) {
              updateVoiceControls(project);
              updateBudgetMeter(project);
            }
            if (!failed) setStatus(project, "Voice input ready. Review the text, then send.");
          }
        },
        onText: text => {
          if (runVoiceCommand(project, text)) return;
          insert(text);
        },
        onProgress(job) {
          if (token !== project.voiceToken || !isActive(project)) return;
          const progress = job && job.progress || {};
          const percent = Math.round(Number(progress.percent) || 0);
          const stage = (job && job.stage) || "Transcribing";
          setStatus(project, `${stage}${percent ? ` · ${percent}%` : ""}…`);
        },
        onInterim(text) {
          if (token === project.voiceToken && isActive(project)) {
            setStatus(project, text ? `Hearing: ${text}` : "Listening…");
          }
        },
        onError(error) {
          if (token !== project.voiceToken) return;
          failed = true;
          project.voice = null;
          project.voiceState = "idle";
          if (isActive(project)) updateVoiceControls(project);
          toastFor(project, error.message, "error");
        },
      });
      if (token !== project.voiceToken) {
        active.cancel();
        return;
      }
      project.voice = active;
      if (isActive(project)) updateVoiceControls(project);
      setStatus(project, active.mode === "local"
        ? "Recording. Click the microphone again to stop and transcribe."
        : "Listening with browser speech recognition. Click the microphone again to stop.");
    } catch (error) {
      project.voice = null;
      project.voiceState = "idle";
      if (isActive(project)) updateVoiceControls(project);
      toastFor(project, error.message, "error");
    }
  }

  function hasRevertableChanges(project) {
    const changes = project && project.session && project.session.changes;
    return Boolean(changes) && Object.values(changes).some(change => !change.reverted && change.tracked !== false);
  }

  function setStatus(project, text) {
    if (!project) return;
    if (text) project.statusText = text;
    if (isActive(project) && text) {
      $("ide-agent-status").textContent = text;
      $("ide-agent-status").title = text;
    }
  }

  function toastFor(project, message, kind) {
    const prefix = isActive(project) ? "" : `${projectName(project.id)}: `;
    Studio.toast(`${prefix}${message}`, kind);
  }

  function modeFor(project) {
    const value = project && project.mode;
    return MODES.includes(value) ? value : DEFAULT_MODE;
  }

  function rememberTabMode(project, mode) {
    if (!project || !MODES.includes(mode)) return;
    project.mode = mode;
    Studio.store.set(`ide-mode-${project.viewId || project.id}`, mode);
  }

  function setAgentMode(mode) {
    if (!MODES.includes(mode)) return;
    state.mode = mode;
    Studio.store.set("ide-mode", mode);
    const project = activeProject();
    if (project) rememberTabMode(project, mode);
    if (modeControl) modeControl.select(mode, false);
    updateModeBadge();
    if (project) refreshContextPreview(project);
  }

  function cycleAgentMode(direction = 1) {
    if (Studio.views.current !== "ide" || dialogOpen()) return false;
    const current = modeFor(activeProject());
    const next = MODES[((MODES.indexOf(current) + (direction < 0 ? -1 : 1))
      + MODES.length) % MODES.length];
    setAgentMode(next);
    Studio.toast(`Mode: ${MODE_LABELS[next] || next}`, "info");
    return true;
  }

  function cycleAgentModel(direction = 1) {
    if (Studio.views.current !== "ide" || dialogOpen()) return false;
    const select = $("ide-model");
    if (!select) return false;
    const options = Array.from(select.options || []).filter(option => option.value);
    if (!options.length) {
      Studio.toast("No chat models are configured; open Model providers to add one.", "info");
      return false;
    }
    const currentIndex = options.findIndex(option => option.value === select.value);
    const base = currentIndex >= 0 ? currentIndex : (direction > 0 ? -1 : 0);
    const next = options[((base + (direction < 0 ? -1 : 1)) % options.length
      + options.length) % options.length];
    select.value = next.value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
    Studio.toast(`Model: ${next.textContent || next.value}`, "info");
    return true;
  }

  function cycleAgentEffort(direction = 1) {
    if (Studio.views.current !== "ide" || dialogOpen()) return false;
    const project = activeProject();
    const select = $("ide-effort");
    if (!project || !select) return false;
    const values = Array.from(select.options || []).map(option => option.value);
    if (!values.length) return false;
    const current = values.includes(project.effort || "") ? project.effort || "" : "";
    const base = values.indexOf(current);
    const next = values[((base + (direction < 0 ? -1 : 1)) % values.length
      + values.length) % values.length];
    project.effort = next;
    Studio.store.set(`ide-effort-${project.id}`, next);
    select.value = next;
    Studio.toast(`Reasoning effort: ${next || "auto"}`, "info");
    return true;
  }

  function toggleFastMode(project = activeProject()) {
    if (Studio.views.current !== "ide" || dialogOpen()) return false;
    if (!project) return false;
    project.fast = !project.fast;
    Studio.store.set(`ide-fast-${project.id}`, project.fast);
    renderCompose(project);
    Studio.toast(`Fast mode ${project.fast ? "on" : "off"}.`, "info");
    return true;
  }

  /* -- models and providers ------------------------------------------------- */
  function fillModelSelect() {
    const select = $("ide-model");
    if (!select) return;
    Studio.models.ensure().then(() => {
      Studio.ui.fillModels(select, {
        placeholder: "Default model",
        filter: entry => entry.capabilities && entry.capabilities.chat
          && entry.kind !== "mariana-ncm-tokenizer",
        value: state.model,
      });
      state.model = select.value;
      updateModelPickerTitle();
      const project = activeProject();
      if (project) {
        project.model = select.value;
        Studio.store.set(`ide-model-${project.id}`, select.value);
        if (isActive(project)) renderAttachments(project);
      }
    }).catch(() => {
      Studio.ui.render(select, h("option", { value: "", text: "No model catalog available" }));
    });
  }

  /* -- overview, project tabs and lifecycle -------------------------------- */
  async function loadOverview(options = {}) {
    const token = ++state.overviewToken;
    const data = await api("/api/ide");
    if (token !== state.overviewToken) return;
    state.info = data;
    state.loaded = true;
    $("ide-status-shell").textContent = data.shell_enabled ? "Shell on" : "Shell off";
    $("ide-status-shell").className = `badge${data.shell_enabled ? " running" : ""}`;
    updateModeBadge();
    fillModelSelect();
    const current = activeProject();
    if (current) renderTerminal(current);
    if (options.restore === false) {
      // Refresh the workspace list without reopening a project.
      renderProjects();
      renderAgentTabs();
      return data;
    }
    const available = new Set(data.workspaces
      .filter(item => !item.missing)
      .map(item => item.id));
    const stored = Studio.store.get("ide-open-projects", []);
    const wanted = (Array.isArray(stored) ? stored : []).filter(id => available.has(id));
    if (!wanted.length) {
      const saved = Studio.store.get("ide-workspace", "");
      const first = available.has(saved)
        ? saved
        : (data.workspaces.find(item => !item.missing) || {}).id;
      if (first) wanted.push(first);
    }
    state.projects = wanted;
    if (!state.views.size) {
      const storedTabs = Studio.store.get("ide-agent-tabs", []);
      const tabs = [];
      const taken = new Set();
      if (Array.isArray(storedTabs)) {
        for (const item of storedTabs.slice(0, MAX_AGENT_TABS)) {
          if (!item || typeof item !== "object") continue;
          const workspaceId = String(item.workspace || "");
          if (!wanted.includes(workspaceId)) continue;
          const id = String(item.id || "");
          if (!id || taken.has(id)) continue;
          taken.add(id);
          tabs.push({ id, workspace: workspaceId,
            sessionId: String(item.session || ""), title: String(item.title || "") });
          ensureWorkspace(workspaceId);
        }
      }
      for (const workspaceId of wanted) {
        ensureWorkspace(workspaceId);
        if (tabs.some(tab => tab.workspace === workspaceId)) continue;
        const storedSession = Studio.store.get(`ide-session-${workspaceId}`, "");
        const id = nextAgentTabId(workspaceId, value => taken.has(value));
        taken.add(id);
        tabs.push({ id, workspace: workspaceId,
          sessionId: typeof storedSession === "string" ? storedSession : "", title: "" });
      }
      for (const tab of tabs) addAgentTab(tab.workspace, { descriptor: tab });
    }
    const previous = Studio.store.get("ide-active-project", "");
    const savedView = Studio.store.get("ide-active-agent-tab", "");
    let targetView = state.views.get(String(savedView || ""));
    if (!targetView || !wanted.includes(targetView.id)) {
      const previousView = wanted.includes(previous)
        ? (preferredWorkspaceView(previous) || ensureWorkspaceHasView(previous)) : null;
      targetView = previousView
        || state.agentTabs.map(tab => state.views.get(tab.id)).find(Boolean) || null;
    }
    if (targetView) await activateView(targetView.viewId);
    else {
      state.active = "";
      renderProjects();
      renderAgentTabs();
      renderAll();
    }
  }

  function visibleWorkspaces() {
    return ((state.info && state.info.workspaces) || [])
      .filter(item => !state.hiddenProjects.has(item.id) && !item.missing);
  }

  let workspaceSelectKey = "";

  function selectOptions() {
    const select = $("ide-workspace");
    const previous = activeWorkspaceId();
    const values = [["", "Open project…"], ...visibleWorkspaces().map(item => [item.id, item.name])];
    if ((state.info && state.info.workspaces || []).length) values.push(["__manage__", "Manage recent projects…"]);
    const key = JSON.stringify([previous, values]);
    if (key !== workspaceSelectKey) {
      workspaceSelectKey = key;
      Studio.ui.selectOptions(select, values, previous);
    }
    select.value = previous || "";
  }

  function saveHiddenProjects() {
    Studio.store.set("ide-hidden-workspaces", Array.from(state.hiddenProjects));
  }

  /* The manager is the recent-session view: open projects and hidden entries
     come first, while the full on-disk workspace list stays collapsed. */
  function openProjectManager() {
    const view = Studio.overlay.modal({
      key: "ide-projects",
      title: "Recent projects",
      subtitle: "Projects open in this session, plus hidden entries. Files and chats stay on disk.",
      wide: true,
    });
    if (view.reused) return;
    const list = h("div", { class: "ide-context-list" });
    let diskOpen = false;

    const itemRow = (item, mode) => {
      const id = item.id;
      const hidden = state.hiddenProjects.has(id);
      const open = state.projects.includes(id);
      const missing = Boolean(item.missing);
      const toggle = hidden || mode === "disk"
        ? Studio.ui.button(hidden ? "Show" : "Hide", { small: true, onclick: () => {
          if (hidden) state.hiddenProjects.delete(id);
          else state.hiddenProjects.add(id);
          saveHiddenProjects();
          selectOptions();
          paint();
        } })
        : null;
      return h("div", { class: `ide-context-row${hidden ? " muted" : ""}` },
        h("div", { class: "grow" },
          h("div", { class: "row between" },
            h("strong", { text: item.name || projectName(id) }),
            h("div", { class: "row" },
              item.external ? Studio.ui.badge("in place", "accent") : null,
              missing ? Studio.ui.badge("missing", "warning") : null,
              hidden ? Studio.ui.badge("hidden", "warning") : null,
              open && !hidden ? Studio.ui.badge("open", "success") : null)),
          h("div", { class: "muted tiny", text: [
            `${item.files || 0} file${item.files === 1 ? "" : "s"}`,
            item.bytes ? format.bytes(item.bytes) : "",
            item.updated ? `updated ${format.ago(item.updated)}` : "",
          ].filter(Boolean).join(" · ") }),
          item.external
            ? h("div", { class: "muted tiny truncate", title: item.root || "",
              text: missing ? "Folder is missing; remove it and open it again" : (item.root || "") })
            : null),
        h("div", { class: "row" },
          Studio.ui.button("Open", { small: true, kind: "primary", disabled: missing, onclick: () => {
            view.close();
            if (open) activateProject(id);
            else {
              state.hiddenProjects.delete(id);
              saveHiddenProjects();
              openProject(id);
            }
          } }),
          toggle,
          item.external
            ? Studio.ui.button("Remove", { small: true, kind: "danger",
              onclick: () => Studio.run(async () => {
                if (await removeWorkspace(id, true)) paint();
              }) })
            : Studio.ui.button("Delete…", { small: true, kind: "danger",
              onclick: () => Studio.run(async () => {
                if (await removeWorkspace(id, false)) paint();
              }) })));
    };

    const paint = () => {
      Studio.ui.render(list);
      const workspaces = (state.info && state.info.workspaces) || [];
      if (!workspaces.length) {
        list.append(h("p", { class: "help", text: "No projects yet. Create one or import a folder." }));
        return;
      }
      const byId = new Map(workspaces.map(item => [item.id, item]));
      const openItems = state.projects.map(id => byId.get(id)).filter(Boolean);
      const hiddenItems = Array.from(state.hiddenProjects)
        .filter(id => !state.projects.includes(id))
        .map(id => byId.get(id)).filter(Boolean);
      list.append(h("h3", { class: "ide-context-heading", text: "Open in this session" }));
      if (openItems.length) {
        for (const item of openItems) list.append(itemRow(item, "open"));
      } else {
        list.append(h("p", { class: "help", text: "No projects are open in this session." }));
      }
      if (hiddenItems.length) {
        list.append(h("h3", { class: "ide-context-heading", text: "Hidden from the menu" }));
        for (const item of hiddenItems) list.append(itemRow(item, "hidden"));
      }
      const rest = workspaces.filter(item => !state.projects.includes(item.id)
        && !state.hiddenProjects.has(item.id));
      if (rest.length) {
        const details = h("details", { class: "ide-context-details", open: diskOpen },
          h("summary", { class: "muted tiny", text: `All projects on disk (${rest.length})` }));
        details.addEventListener("toggle", () => { diskOpen = details.open; });
        for (const item of rest) details.append(itemRow(item, "disk"));
        list.append(details);
      }
    };

    paint();
    view.body.append(list, h("p", { class: "help", text: "Hidden projects still open from a session or when you create them again. Cleaning removes every project from this session; files and chats stay on disk." }));
    if (state.hiddenProjects.size) {
      view.footer.append(Studio.ui.button("Show all", { small: true, onclick: () => {
        state.hiddenProjects.clear();
        saveHiddenProjects();
        selectOptions();
        paint();
      } }));
    }
    view.footer.append(
      Studio.ui.button("Import a copy…", { small: true, onclick: () => {
        view.close();
        Studio.run(importWorkspace);
      } }),
      Studio.ui.button("Refresh", { small: true, onclick: () => Studio.run(async () => {
        await loadOverview({ restore: false });
        paint();
      }) }),
      Studio.ui.button("Clean session…", { small: true, kind: "danger", onclick: () => Studio.run(async () => {
        if (await cleanSession()) view.close();
      }) }));
  }

  /* Release every stream, timer and wake lock owned by one agent tab.  Touches
     only tab-owned state, so it is safe for background tabs as well. */
  function detachAgentView(view) {
    if (!view) return;
    try {
      releaseWakeLock(view);
      closeFeed(view);
      stopDictation(view, true);
      closeAgentDialogs(view);
      closeMention(view);
      cancelScheduledChangeViews(view);
      if (view.previewTimer) clearTimeout(view.previewTimer);
      if (view.contextTimer) clearTimeout(view.contextTimer);
      clearReviewTimers(view);
      closeReviewDialog(view);
    } catch (error) {
      console.error("Could not detach an agent tab", error);
    }
  }

  /* Close the shared composer and transcript overlays owned by the active tab
     before it is removed or switched to another view. */
  function closeAgentViewChrome(view) {
    if (!view) return;
    if (typeof inlineEditorClose === "function") inlineEditorClose();
    if (view.searchOpen) closeThreadSearch(view, { keepFocus: true });
    hideSlashMenu(view);
    closeMention(view);
  }

  function disposeWorkspace(workspaceId) {
    const base = state.workspaces.get(workspaceId);
    if (!base) return false;
    const views = viewsForWorkspace(workspaceId);
    const active = activeProject();
    const activeClosed = Boolean(active && active.id === workspaceId);
    if (activeClosed) {
      stopWorkspaceWatch();
      closeAgentViewChrome(active);
    }
    for (const view of views) {
      detachAgentView(view);
      state.views.delete(view.viewId);
    }
    try {
      stopTerminal(views[0] || base);
    } catch (error) {
      console.error("Could not stop the workspace terminal", error);
    }
    for (const tab of base.open) destroyEditor(tab);
    base.open = [];
    base.views = [];
    state.agentTabs = state.agentTabs.filter(tab => tab.workspace !== workspaceId);
    state.workspaces.delete(workspaceId);
    state.projects = state.projects.filter(id => id !== workspaceId);
    return activeClosed;
  }

  async function restoreAfterWorkspaceClose(activeClosed) {
    if (activeClosed) state.active = "";
    rememberProjects();
    rememberAgentTabs();
    if (activeClosed) {
      const next = state.agentTabs.map(tab => state.views.get(tab.id)).find(Boolean);
      if (next) await activateView(next.viewId);
      else if (state.projects.length) await activateProject(state.projects[0]);
      else {
        renderProjects();
        renderAgentTabs();
        renderAll();
      }
    } else {
      renderProjects();
      renderAgentTabs();
    }
  }

  /* Remove an in-place folder (unregister) or delete a managed copy. */
  async function removeWorkspace(workspaceId, external) {
    const project = state.workspaces.get(workspaceId);
    const running = viewsForWorkspace(workspaceId).some(view => view.running || view.sending);
    if (project && running) {
      Studio.toast("Stop the active agent run before removing this workspace.", "info");
      return false;
    }
    const confirmed = await Studio.confirm({
      title: external ? "Remove this folder from the IDE?" : "Delete this copied workspace?",
      message: external
        ? "Its IDE conversations, runs, snapshots and unsaved drafts are removed from Studio. The folder and its files stay on disk."
        : "The copy inside agent-workspace is deleted, along with its IDE conversations, runs, snapshots and unsaved drafts. The project it came from is not touched.",
      confirmLabel: external ? "Remove folder" : "Delete copy", danger: true,
    });
    if (!confirmed) return false;
    if (project) stopTerminal(viewsForWorkspace(workspaceId)[0] || project);
    let lastError = null;
    for (let attempt = 0; attempt < 5; attempt += 1) {
      try {
        await api(`/api/ide/workspaces/${encodeURIComponent(workspaceId)}`,
          { method: "DELETE" });
        lastError = null;
        break;
      } catch (error) {
        if (!project || error.status !== 409 || !/terminal/i.test(error.message || "")) {
          throw error;
        }
        // The server notices the aborted SSE reader on its next keepalive, so
        // give the run time to leave the workspace before retrying the delete.
        lastError = error;
        await new Promise(resolve => setTimeout(resolve, 300 + attempt * 400));
      }
    }
    if (lastError) throw lastError;
    if (project) {
      const activeClosed = disposeWorkspace(workspaceId);
      await restoreAfterWorkspaceClose(activeClosed);
    }
    state.hiddenProjects.delete(workspaceId);
    saveHiddenProjects();
    for (const key of ["ide-tabs-", "ide-active-tab-", "ide-session-",
      "ide-expanded-", "ide-model-", "ide-mode-", "ide-recent-", "ide-autonomous-"]) {
      Studio.store.remove(`${key}${workspaceId}`);
    }
    rememberAgentTabs();
    await loadOverview({ restore: false });
    Studio.toast(external
      ? "Folder removed from the IDE. Its files stay on disk."
      : "Copied workspace deleted.", "success");
    return true;
  }

  /* Clear the local IDE session: recents, open tabs, drafts, hidden entries and
     per-project preferences.  Files, conversations and run history stay on disk. */
  async function cleanSession() {
    if (Array.from(state.views.values()).some(project => project.running || project.sending)) {
      Studio.toast("Stop the active agent run before cleaning the session.", "info");
      return false;
    }
    const confirmed = await Studio.confirm({
      title: "Clean this IDE session?",
      message: "Every project leaves the recent list, with its open tabs, unsaved drafts, pinned context and per-project preferences. Files, conversations and run history stay on disk.",
      confirmLabel: "Clean session", danger: true,
    });
    if (!confirmed) return false;
    for (const workspaceId of [...state.projects]) {
      try {
        disposeWorkspace(workspaceId);
      } catch (error) {
        console.error("Could not fully detach a project while cleaning", error);
      }
    }
    state.views.clear();
    state.workspaces.clear();
    state.agentTabs = [];
    state.projects = [];
    state.active = "";
    state.hiddenProjects.clear();
    for (const key of ["ide-open-projects", "ide-active-project", "ide-workspace",
      "ide-hidden-workspaces", "ide-agent-tabs", "ide-active-agent-tab"]) {
      Studio.store.remove(key);
    }
    for (const prefix of ["ide-tabs-", "ide-active-tab-", "ide-session-",
      "ide-expanded-", "ide-model-", "ide-mode-", "ide-recent-", "ide-autonomous-"]) {
      Studio.store.removePrefix(prefix);
    }
    // Update the visible session before refreshing the list: a slow or failed
    // request must not leave stale project tabs or menus on screen.
    renderAll();
    try {
      await loadOverview({ restore: false });
    } catch (error) {
      console.error("Refreshing the workspace list failed", error);
    }
    Studio.toast("IDE session cleaned. Files and conversations stay on disk.", "success");
    return true;
  }

  let projectsTabKey = "";
  let agentTabsKey = "";
  let projectDragWorkspace = "";
  let projectDropTarget = null;
  let tabSortingWired = false;
  let tabsRenderPending = false;
  let projectsRenderPending = false;
  let agentTabsRenderPending = false;
  /* js/sortable.js settles a dropped tab for ~190ms; wait past it before a
     deferred render reconciles a change that arrived mid-drag. */
  const TAB_SETTLE_WAIT = 240;

  /* -- tab reordering ------------------------------------------------------- */
  /* File, project and agent tabs share Studio.sortable.  A reorder mutates the
     owning state in place and never re-renders synchronously, so the drop
     animation and focused tab survive; the next normal render reconciles. */
  function tabBarDragging(root) {
    return Boolean(root && root.classList
      && typeof root.classList.contains === "function"
      && root.classList.contains("tab-sortable-active"));
  }

  function agentTabAtPoint(x, y) {
    if (typeof document === "undefined" || typeof document.elementFromPoint !== "function") return null;
    const node = document.elementFromPoint(x, y);
    if (!node || typeof node.closest !== "function") return null;
    return node.closest(".ide-agent-tab");
  }

  function markAgentDropTarget(next) {
    if (projectDropTarget === next) return;
    if (projectDropTarget) projectDropTarget.classList.remove("drop-target");
    projectDropTarget = next || null;
    if (projectDropTarget) projectDropTarget.classList.add("drop-target");
  }

  function clearAgentDropTargets() {
    if (projectDropTarget) projectDropTarget.classList.remove("drop-target");
    projectDropTarget = null;
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
    for (const node of document.querySelectorAll(".ide-agent-tab.drop-target")) {
      node.classList.remove("drop-target");
    }
  }

  function clearProjectDragState() {
    projectDragWorkspace = "";
    if (typeof document !== "undefined" && typeof document.querySelectorAll === "function") {
      for (const node of document.querySelectorAll(".ide-project-tab.dragging")) {
        node.classList.remove("dragging");
      }
    }
    clearAgentDropTargets();
  }

  function reorderOpenTabs(project, paths) {
    const open = project && project.open;
    if (!Array.isArray(open) || open.length < 2 || !Array.isArray(paths) || paths.length < 2) return false;
    const byPath = new Map(open.map(tab => [tab.path, tab]));
    const next = [];
    const seen = new Set();
    for (const path of paths) {
      const tab = byPath.get(path);
      if (!tab || seen.has(path)) continue;
      seen.add(path);
      next.push(tab);
    }
    for (const tab of open) if (!seen.has(tab.path)) next.push(tab);
    if (next.length !== open.length) return false;
    if (next.every((tab, index) => open[index] === tab)) return false;
    open.splice(0, open.length, ...next);
    return true;
  }

  function reorderProjectList(workspaces) {
    if (!Array.isArray(workspaces) || workspaces.length < 2 || state.projects.length < 2) return false;
    const known = new Set(state.projects);
    const next = [];
    const seen = new Set();
    for (const id of workspaces) {
      if (!known.has(id) || seen.has(id)) continue;
      seen.add(id);
      next.push(id);
    }
    for (const id of state.projects) if (!seen.has(id)) next.push(id);
    if (next.length !== state.projects.length) return false;
    if (next.every((id, index) => state.projects[index] === id)) return false;
    state.projects.splice(0, state.projects.length, ...next);
    rememberProjects();
    return true;
  }

  function reorderAgentTabList(viewIds) {
    if (!Array.isArray(viewIds) || viewIds.length < 2) return false;
    const visible = state.agentTabs.filter(tab => state.views.has(tab.id)
      && state.projects.includes(tab.workspace));
    if (visible.length !== viewIds.length) return false;
    const byId = new Map(visible.map(tab => [tab.id, tab]));
    const ordered = [];
    const seen = new Set();
    for (const id of viewIds) {
      const tab = byId.get(id);
      if (!tab || seen.has(id)) continue;
      seen.add(id);
      ordered.push(tab);
    }
    if (ordered.length !== visible.length) return false;
    if (ordered.every((tab, index) => visible[index] === tab)) return false;
    const visibleSet = new Set(visible);
    let cursor = 0;
    for (let index = 0; index < state.agentTabs.length; index += 1) {
      if (!visibleSet.has(state.agentTabs[index])) continue;
      state.agentTabs[index] = ordered[cursor];
      cursor += 1;
    }
    persistAgentTabs();
    return true;
  }

  function wireTabSorting() {
    if (tabSortingWired || !Studio.sortable || typeof Studio.sortable.attach !== "function") return;
    const fileRoot = $("ide-file-tabs");
    const projectRoot = $("ide-project-tabs");
    const agentRoot = $("ide-agent-tabs");
    if (!fileRoot || !projectRoot || !agentRoot) return;
    tabSortingWired = true;

    Studio.sortable.attach(fileRoot, {
      key: item => item.dataset.path,
      onReorder(newItems) {
        const paths = newItems.map(item => item.dataset.path).filter(Boolean);
        const project = activeProject() || tabsProject;
        if (!project || !viewAlive(project)) return;
        if (reorderOpenTabs(project, paths)) rememberProject(project);
      },
      onDragEnd() {
        if (!tabsRenderPending) return;
        tabsRenderPending = false;
        setTimeout(() => {
          if (tabBarDragging(fileRoot)) {
            tabsRenderPending = true;
            return;
          }
          const project = activeProject() || tabsProject;
          if (project && viewAlive(project)) renderTabs(project);
          else renderTabs(null);
        }, TAB_SETTLE_WAIT);
      },
    });

    Studio.sortable.attach(projectRoot, {
      key: item => item.dataset.workspace,
      onDragStart(state) {
        clearProjectDragState();
        projectDragWorkspace = state.item.dataset.workspace || "";
        state.item.classList.add("dragging");
        markAgentDropTarget(agentTabAtPoint(state.lastX, state.lastY));
      },
      onDragMove(state) {
        markAgentDropTarget(agentTabAtPoint(state.lastX, state.lastY));
      },
      externalDrop(state) {
        const target = agentTabAtPoint(state.lastX, state.lastY);
        if (!target) return false;
        const viewId = target.dataset ? target.dataset.view : "";
        const workspaceId = (state.item.dataset && state.item.dataset.workspace)
          || projectDragWorkspace || "";
        markAgentDropTarget(null);
        if (!viewId || !workspaceId) return false;
        projectDragWorkspace = "";
        void assignViewToWorkspace(viewId, workspaceId);
        return true;
      },
      onDragEnd() {
        clearProjectDragState();
        if (!projectsRenderPending) return;
        projectsRenderPending = false;
        setTimeout(() => {
          if (tabBarDragging(projectRoot)) {
            projectsRenderPending = true;
            return;
          }
          renderProjects();
        }, TAB_SETTLE_WAIT);
      },
      onReorder(newItems) {
        reorderProjectList(newItems.map(item => item.dataset.workspace).filter(Boolean));
      },
    });

    Studio.sortable.attach(agentRoot, {
      key: item => item.dataset.view,
      onReorder(newItems) {
        reorderAgentTabList(newItems.map(item => item.dataset.view).filter(Boolean));
      },
      onDragEnd() {
        if (!agentTabsRenderPending) return;
        agentTabsRenderPending = false;
        setTimeout(() => {
          if (tabBarDragging(agentRoot)) {
            agentTabsRenderPending = true;
            return;
          }
          renderAgentTabs();
        }, TAB_SETTLE_WAIT);
      },
    });
  }

  function agentTabTitle(view, tab) {
    if (view && view.session && view.session.title) return view.session.title;
    if (view && view.running) return "Working…";
    if (view && view.draft && view.draft.trim()) return oneLine(view.draft, 36);
    return (tab && tab.title) || "New conversation";
  }

  function renderAgentTabs() {
    const root = $("ide-agent-tabs");
    if (!root) return;
    const tabs = state.agentTabs.filter(tab => state.views.has(tab.id)
      && state.projects.includes(tab.workspace));
    const key = JSON.stringify([state.active, tabs.map(tab => {
      const view = state.views.get(tab.id);
      return [tab.id, tab.workspace, projectName(tab.workspace), agentTabTitle(view, tab),
        Boolean(view && view.running), Boolean(view && view.session && view.session.id)];
    })]);
    if (key === agentTabsKey && root.childElementCount) return;
    if (tabBarDragging(root)) {
      agentTabsRenderPending = true;
      return;
    }
    agentTabsKey = key;
    Studio.ui.render(root);
    for (const tab of tabs) {
      const view = state.views.get(tab.id);
      const active = tab.id === state.active;
      const title = agentTabTitle(view, tab);
      const project = projectName(tab.workspace);
      const element = h("div", {
        class: `ide-agent-tab${active ? " active" : ""}`,
        role: "tab", tabIndex: active ? 0 : -1,
        "aria-selected": String(active),
        title: `${title} · ${project}`,
        dataset: { view: tab.id, workspace: tab.workspace },
        onclick: () => { void activateView(tab.id); },
        onkeydown: event => {
          if (event.target !== element) return;
          if (event.altKey) return;
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            void activateView(tab.id);
          } else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
            event.preventDefault();
            const index = tabs.findIndex(item => item.id === tab.id);
            if (index < 0 || tabs.length < 2) return;
            const next = tabs[(index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
            void activateView(next.id).then(() => requestAnimationFrame(() => {
              const focused = $("ide-agent-tabs").querySelector(".ide-agent-tab.active");
              if (focused) focused.focus();
            }));
          }
        },
        oncontextmenu: event => agentTabMenu(event, tab),
        ondragover: event => {
          if (!projectDragWorkspace) return;
          event.preventDefault();
          element.classList.add("drop-target");
        },
        ondragleave: () => element.classList.remove("drop-target"),
        ondrop: event => {
          event.preventDefault();
          element.classList.remove("drop-target");
          let workspaceId = projectDragWorkspace || "";
          if (!workspaceId && event.dataTransfer) {
            workspaceId = event.dataTransfer.getData("application/x-ide-workspace")
              || event.dataTransfer.getData("text/plain") || "";
          }
          projectDragWorkspace = "";
          if (workspaceId) void assignViewToWorkspace(tab.id, workspaceId);
        },
      },
      icon("chat", "small"),
      h("span", { class: "ide-agent-tab-title truncate", text: title }),
      h("span", { class: "ide-agent-tab-project truncate", text: project }),
      view && view.running
        ? h("span", { class: "ide-project-running", title: "Agent running", "aria-label": "Agent running" })
        : null,
      h("button", {
        class: "icon-button small ide-tab-close", type: "button",
        "aria-label": `Close agent tab ${title}`,
        title: "Close agent tab",
        onclick: event => { event.stopPropagation(); void closeAgentTab(tab.id); },
      }, icon("x", "small")));
      root.append(element);
    }
  }

  function cycleAgentTab(direction = 1) {
    const tabs = state.agentTabs.filter(tab => state.views.has(tab.id));
    if (!tabs.length) return false;
    let index = tabs.findIndex(tab => tab.id === state.active);
    if (index < 0) index = direction > 0 ? -1 : 0;
    const next = tabs[((index + (direction < 0 ? -1 : 1)) + tabs.length) % tabs.length];
    if (next) void activateView(next.id);
    return Boolean(next);
  }

  function openAssignProjectMenu(position, viewId) {
    const tab = findAgentTab(viewId);
    if (!tab) return;
    const items = [{ heading: "Assign to project tab" }];
    for (const id of state.projects) {
      items.push({
        label: projectName(id),
        icon: id === tab.workspace ? "check" : "folder",
        hint: id === tab.workspace ? "assigned" : "",
        onSelect: () => { void assignViewToWorkspace(viewId, id); },
      });
    }
    const others = visibleWorkspaces().filter(item => !state.projects.includes(item.id));
    if (others.length) {
      items.push("separator", { heading: "Open and assign" });
      for (const item of others.slice(0, 20)) {
        items.push({
          label: item.name,
          icon: "folder",
          onSelect: () => { void assignViewToWorkspace(viewId, item.id); },
        });
      }
    }
    Studio.overlay.menu(position, items, { label: "Assign project to agent tab" });
  }

  function agentTabMenu(event, tab) {
    event.preventDefault();
    event.stopPropagation();
    const view = state.views.get(tab.id);
    Studio.overlay.menu({ x: event.clientX, y: event.clientY }, [
      { heading: agentTabTitle(view, tab) },
      { label: "New agent tab for this project", icon: "plus",
        onSelect: () => { void newAgentTab(tab.workspace); } },
      { label: "Assign project…", icon: "folder",
        onSelect: () => openAssignProjectMenu({ x: event.clientX, y: event.clientY }, tab.id) },
      "separator",
      { label: "New conversation in this tab", icon: "chat",
        disabled: Boolean(view && (view.running || view.sending)),
        onSelect: async () => { await activateView(tab.id); if (view) newSession(view); } },
      { label: "Close agent tab", icon: "x", onSelect: () => { void closeAgentTab(tab.id); } },
      "separator",
      { label: "Close project", icon: "x", onSelect: () => { void closeProject(tab.workspace); } },
    ], { label: "Agent tab actions" });
  }

  async function newAgentTab(workspaceId) {
    const id = workspaceId || activeWorkspaceId();
    if (!id) {
      Studio.toast("Open a project first.", "info");
      return null;
    }
    if (state.agentTabs.length >= MAX_AGENT_TABS) {
      Studio.toast(`Close an agent tab first; Studio keeps up to ${MAX_AGENT_TABS} open.`, "info");
      return null;
    }
    if (!state.projects.includes(id)) state.projects.push(id);
    ensureWorkspace(id);
    const view = addAgentTab(id);
    if (!view) return null;
    rememberProjects();
    rememberAgentTabs();
    await activateView(view.viewId);
    if (isActive(view) && $("ide-message")) $("ide-message").focus();
    return view;
  }

  async function assignViewToWorkspace(viewId, workspaceId) {
    const tab = findAgentTab(viewId);
    const view = state.views.get(viewId);
    if (!tab || !view || !workspaceId) return false;
    if (tab.workspace === workspaceId) {
      Studio.toast("This agent tab is already assigned to that project.", "info");
      return false;
    }
    if (view.running || view.sending) {
      Studio.toast("Stop the active run before reassigning this agent tab.", "info");
      return false;
    }
    const known = state.projects.includes(workspaceId)
      || ((state.info && state.info.workspaces) || []).some(item => item.id === workspaceId && !item.missing);
    if (!known) {
      Studio.toast("That project is not available.", "info");
      return false;
    }
    const oldWorkspace = tab.workspace;
    const oldViews = viewsForWorkspace(oldWorkspace);
    const needsReplacement = oldViews.length <= 1 && state.projects.includes(oldWorkspace);
    if (needsReplacement && state.agentTabs.length >= MAX_AGENT_TABS) {
      Studio.toast(
        `Studio keeps up to ${MAX_AGENT_TABS} agent tabs open; close one before moving the last tab for this project.`,
        "info",
      );
      return false;
    }
    const hasWork = Boolean(
      (view.session && view.session.id) || view.sessionId
      || (typeof view.draft === "string" && view.draft.trim())
      || (Array.isArray(view.queue) && view.queue.length)
      || (Array.isArray(view.attachments) && view.attachments.length)
    );
    if (hasWork) {
      const move = await Studio.confirm({
        title: "Move this agent tab to another project?",
        message: `This tab's conversation, draft or queued messages belong to ${projectName(oldWorkspace)}. `
          + `Moving it starts a fresh conversation in ${projectName(workspaceId)}; `
          + `the old conversation stays saved in ${projectName(oldWorkspace)}.`,
        confirmLabel: "Move agent tab", cancelLabel: "Keep here", danger: true,
      });
      if (!move) return false;
    }
    const currentTab = findAgentTab(viewId);
    const currentView = state.views.get(viewId);
    if (currentTab !== tab || currentView !== view || tab.workspace !== oldWorkspace
        || view.running || view.sending) return false;
    const needsReplacementNow = viewsForWorkspace(oldWorkspace).length <= 1
      && state.projects.includes(oldWorkspace);
    if (needsReplacementNow && state.agentTabs.length >= MAX_AGENT_TABS) {
      Studio.toast(
        `Studio keeps up to ${MAX_AGENT_TABS} agent tabs open; close one before moving the last tab for this project.`,
        "info",
      );
      return false;
    }
    const index = state.agentTabs.indexOf(tab);
    if (index < 0) return false;
    const wasActive = state.active === viewId;
    if (wasActive) closeAgentViewChrome(view);
    detachAgentView(view);
    const oldBase = state.workspaces.get(oldWorkspace);
    if (oldBase) oldBase.views = oldBase.views.filter(id => id !== viewId);
    state.views.delete(viewId);
    if (!state.projects.includes(workspaceId)) state.projects.push(workspaceId);
    const targetBase = ensureWorkspace(workspaceId);
    const descriptor = {
      id: viewId, workspace: workspaceId, sessionId: "", title: "",
    };
    state.agentTabs[index] = descriptor;
    const nextView = createAgentView(targetBase, descriptor);
    state.views.set(viewId, nextView);
    if (!targetBase.views.includes(viewId)) targetBase.views.push(viewId);
    targetBase.activeViewId = wasActive ? viewId : targetBase.activeViewId;
    if (oldBase) {
      if (oldBase.activeViewId === viewId) oldBase.activeViewId = "";
      if (!oldBase.views.length && state.projects.includes(oldWorkspace)) {
        addAgentTab(oldWorkspace, { sessionId: "" });
      }
    }
    rememberProjects();
    rememberAgentTabs();
    if (wasActive) {
      state.active = "";
      void activateView(viewId);
    } else {
      renderProjects();
      renderAgentTabs();
    }
    Studio.toast(`Agent tab assigned to ${projectName(workspaceId)}.`, "success");
    return true;
  }

  async function closeAgentTab(viewId) {
    const view = state.views.get(viewId);
    const tab = findAgentTab(viewId);
    if (!view || !tab) return;
    const workspaceId = tab.workspace;
    const siblings = viewsForWorkspace(workspaceId).filter(item => item.viewId !== viewId);
    if (!siblings.length) {
      await closeProject(workspaceId);
      return;
    }
    if (view.running || view.sending) {
      const close = await Studio.confirm({
        title: "Close a running agent tab?",
        message: "The run keeps going on the server and its conversation is kept, but its stream and diff feed stop updating here until you open the conversation again.",
        confirmLabel: "Close agent tab", cancelLabel: "Keep open", danger: true,
      });
      if (!close) return;
    }
    const wasActive = state.active === viewId;
    if (wasActive) closeAgentViewChrome(view);
    detachAgentView(view);
    const base = state.workspaces.get(workspaceId);
    if (base) {
      base.views = base.views.filter(id => id !== viewId);
      if (base.activeViewId === viewId) base.activeViewId = "";
    }
    state.views.delete(viewId);
    state.agentTabs = state.agentTabs.filter(item => item.id !== viewId);
    rememberProjects();
    rememberAgentTabs();
    if (!wasActive) {
      renderProjects();
      renderAgentTabs();
      return;
    }
    state.active = "";
    const next = viewsForWorkspace(workspaceId)[0]
      || state.agentTabs.map(item => state.views.get(item.id)).find(Boolean) || null;
    if (next) await activateView(next.viewId);
    else {
      renderProjects();
      renderAgentTabs();
      renderAll();
    }
  }

  async function activateView(viewId) {
    const view = state.views.get(viewId);
    if (!view) return;
    const workspaceId = view.id;
    const previous = activeProject();
    const workspaceChanged = !previous || previous.id !== workspaceId;
    if (previous && previous !== view) {
      stopDictation(previous, true);
      closeAgentViewChrome(previous);
    }
    state.active = viewId;
    const base = workspaceBase(view);
    base.activeViewId = viewId;
    setTerminalInput(view, view.terminalDraft || "");
    state.model = view.model || state.model;
    state.mode = modeFor(view);
    if (modeControl) modeControl.select(modeFor(view), false);
    updateModeBadge();
    Studio.store.set("ide-workspace", workspaceId);
    rememberProjects();
    rememberAgentTabs();
    renderProjects();
    renderAgentTabs();
    renderAll(view);
    updateBusy(view);
    fillModelSelect();
    if (!base.loaded) {
      if (base.loading && base.loadPromise) await base.loadPromise;
      else if (!base.loading) await loadProject(view);
    }
    if (!isActive(view)) return;
    if (!view.session && !view.running && !view.sending && view.sessionId) {
      await loadSession(view, view.sessionId, { quiet: true });
      if (!isActive(view)) return;
    } else if (!view.session && !view.context.include.length
        && base.settings.context && base.settings.context.include) {
      view.context.include = [...base.settings.context.include];
      renderContext(view);
      refreshContextPreview(view);
    }
    if (view.running && !view.feed && state.viewActive) {
      followRun(view, view.runId, view.lastSeq);
    }
    updateWorkspaceState();
    if (workspaceChanged || watchProjectId !== workspaceId) startWorkspaceWatch(view);
  }

  function renderProjects() {
    selectOptions();
    const root = $("ide-project-tabs");
    const showTabs = state.projects.length > 1;
    root.classList.toggle("hidden", !showTabs);
    const activeWorkspace = activeWorkspaceId();
    const key = JSON.stringify([showTabs, activeWorkspace, state.projects.map(id => {
      const base = ensureWorkspace(id);
      const views = viewsForWorkspace(id);
      return [id, projectName(id), base.open.some(tab => tab.dirty),
        views.some(view => view.running), views.length];
    })]);
    if (key === projectsTabKey && (root.childElementCount || !showTabs)) return;
    if (tabBarDragging(root)) {
      projectsRenderPending = true;
      return;
    }
    projectsTabKey = key;
    Studio.ui.render(root);
    if (!showTabs) return;
    for (const id of state.projects) {
      const base = ensureWorkspace(id);
      const views = viewsForWorkspace(id);
      const dirty = base.open.some(tab => tab.dirty);
      const running = views.some(view => view.running);
      const active = id === activeWorkspace;
      const tab = h("div", {
        class: `ide-project-tab${active ? " active" : ""}`,
        role: "tab", tabIndex: active ? 0 : -1,
        "aria-selected": String(active),
        title: `${projectName(id)}${views.length > 1 ? ` · ${views.length} agent tabs` : ""}`,
        "aria-controls": "ide-body",
        dataset: { workspace: id },
        onclick: () => activateProject(id),
        onkeydown: event => {
          if (event.target !== tab) return;
          if (event.altKey) return;
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            activateProject(id);
          } else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
            event.preventDefault();
            const index = state.projects.indexOf(id);
            if (index < 0 || state.projects.length < 2) return;
            const nextId = state.projects[(index + (event.key === "ArrowRight" ? 1 : -1) + state.projects.length) % state.projects.length];
            activateProject(nextId).then(() => requestAnimationFrame(() => {
              const activeTab = $("ide-project-tabs").querySelector(".ide-project-tab.active");
              if (activeTab) activeTab.focus();
            }));
          }
        },
        oncontextmenu: event => projectMenu(event, id),
      },
      h("span", { class: "truncate", text: projectName(id) }),
      views.length > 1
        ? h("span", { class: "ide-project-count badge", title: `${views.length} agent tabs`,
          text: String(views.length) })
        : null,
      dirty ? h("span", { class: "ide-tab-dot", title: "Unsaved files", "aria-label": "Unsaved files" }) : null,
      running ? h("span", { class: "ide-project-running", title: "Agent running", "aria-label": "Agent running" }) : null,
      h("button", {
        class: "icon-button small ide-tab-close", type: "button",
        "aria-label": `Close ${projectName(id)}`, title: "Close project (files stay on disk)",
        onclick: event => { event.stopPropagation(); void closeProject(id); },
      }, icon("x", "small")));
      root.append(tab);
    }
  }

  function projectMenu(event, workspaceId) {
    event.preventDefault();
    const base = ensureWorkspace(workspaceId);
    const project = preferredWorkspaceView(workspaceId) || ensureWorkspaceHasView(workspaceId) || base;
    const active = activeProject();
    Studio.overlay.menu({ x: event.clientX, y: event.clientY }, [
      { label: "New agent tab for this project", icon: "plus",
        onSelect: () => { void newAgentTab(workspaceId); } },
      { label: "Assign active agent tab to this project", icon: "folder",
        disabled: !active || active.id === workspaceId || active.running || active.sending,
        onSelect: () => { if (active) void assignViewToWorkspace(active.viewId, workspaceId); } },
      "separator",
      { label: "Close project", icon: "x", onSelect: () => closeProject(workspaceId) },
      { label: "Close other projects", icon: "x", onSelect: async () => {
        for (const id of [...state.projects]) if (id !== workspaceId) await closeProject(id);
      } },
      "separator",
      { label: "Reopen closed tab", icon: "undo", disabled: !(base.closed || []).length, onSelect: () => reopenClosedTab(project) },
      { label: "Save all changed files", icon: "check", disabled: !base.open.some(tab => tab.dirty),
        onSelect: () => saveAllDirty(project) },
      { label: "3D Agents graph", icon: "graph", hint: graphModeOn(project) ? "On" : "Off",
        onSelect: () => toggleGraphMode(project) },
      { label: "New file here", icon: "plus", onSelect: () => newFile(project, "") },
      { label: "Worktrees…", icon: "folder", onSelect: () => { void openWorktreePicker(project); } },
      { label: "Add provider…", icon: "globe",
        onSelect: () => Studio.providers.addEndpointDialog({ onSaved: fillModelSelect }) },
    ], { label: `Project actions for ${projectName(workspaceId)}` });
  }

  async function openProject(id) {
    if (!id) return;
    if (!state.projects.includes(id)) {
      state.projects.push(id);
      ensureWorkspace(id);
      ensureWorkspaceHasView(id);
      rememberProjects();
      rememberAgentTabs();
    }
    await activateProject(id);
  }

  async function activateProject(id) {
    if (!id) return null;
    if (!state.projects.includes(id)) {
      state.projects.push(id);
      rememberProjects();
    }
    const base = ensureWorkspace(id);
    let view = preferredWorkspaceView(id);
    if (!view) view = ensureWorkspaceHasView(id);
    if (!view) return null;
    await activateView(view.viewId);
    return base ? view : null;
  }

  async function closeProject(id) {
    const base = state.workspaces.get(id);
    if (!base) return;
    if (base.open.some(tab => tab.dirty)) {
      const discard = await Studio.confirm({
        title: `Close ${projectName(id)}?`,
        message: "Its open tabs include unsaved edits. The files stay on disk, but those edits are dropped.",
        confirmLabel: "Close project", danger: true,
      });
      if (!discard) return;
    }
    if (viewsForWorkspace(id).some(view => view.running || view.sending)) {
      const close = await Studio.confirm({
        title: "Close a project with a running agent?",
        message: "Its runs keep going on the server and their conversations are kept, but their streams and diff feeds stop updating here until you reopen the project.",
        confirmLabel: "Close project", cancelLabel: "Keep open", danger: true,
      });
      if (!close) return;
    }
    const activeClosed = disposeWorkspace(id);
    await restoreAfterWorkspaceClose(activeClosed);
  }

  async function loadProject(project) {
    const base = workspaceBase(project);
    if (base.loadPromise) return base.loadPromise;
    const task = (async () => {
      project.loading = true;
      const token = ++project.treeToken;
      try {
        const [tree, sessions, settings] = await Promise.all([
          api(treeUrl(project.id, "", 1)),
          api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/sessions`),
          api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/settings`),
        ]);
        if (token !== project.treeToken
            || state.workspaces.get(project.id) !== base) return;
        project.tree = tree;
        project.treeRoot = tree.children || [];
        project.treeIndex = null;
        project.treeLoaded = true;
        project.sessions = sessions.sessions || [];
        project.sessionsLoaded = true;
        project.settings = settings || project.settings;
        project.loaded = true;
        const active = activeProject();
        const target = active && active.id === project.id ? active : project;
        if (!target.session && !target.context.include.length
            && project.settings.context && project.settings.context.include) {
          target.context.include = [...project.settings.context.include];
        }
        await restoreExpanded(target);
        if (isActive(target)) {
          renderTree(target);
          renderSessions(target);
          renderContext(target);
        }
        await restoreTabs(target);
        if (target.running && target.runId && isActive(target) && state.viewActive) {
          followRun(target, target.runId, target.lastSeq);
        }
      } catch (error) {
        if (token !== project.treeToken
            || state.workspaces.get(project.id) !== base) return;
        const view = activeWorkspaceView(project);
        if (view) {
          Studio.ui.render($("ide-tree"), Studio.ui.empty({
            compact: true, icon: "alert", title: "Could not load the project", text: error.message,
            actions: [Studio.ui.button("Try again", { small: true, onclick: () => loadProject(view) })],
          }));
        }
        Studio.toast(error.message, "error");
      } finally {
        project.loading = false;
      }
    })();
    base.loadPromise = task;
    try {
      await task;
    } finally {
      if (base.loadPromise === task) base.loadPromise = null;
    }
  }

  async function restoreExpanded(project) {
    const expanded = Array.from(project.expanded).slice(0, 80);
    const byDepth = new Map();
    for (const path of expanded) {
      const depth = path.split("/").length;
      if (!byDepth.has(depth)) byDepth.set(depth, []);
      byDepth.get(depth).push(path);
    }
    for (const depth of [...byDepth.keys()].sort((left, right) => left - right)) {
      await Promise.all(byDepth.get(depth).map(async path => {
        const node = findNode(project, path);
        if (!node || node.type !== "dir") {
          project.expanded.delete(path);
          return;
        }
        if (node.loaded) return;
        try {
          const data = await api(treeUrl(project.id, path, 1));
          const current = findNode(project, path) || node;
          inheritChildren(project, current, data.children || []);
          current.loaded = true;
          current.has_children = Boolean(current.children.length);
        } catch (error) {
          project.expanded.delete(path);
        }
      }));
    }
  }

  async function restoreTabs(project) {
    const paths = Studio.store.get(`ide-tabs-${project.id}`, []);
    const active = Studio.store.get(`ide-active-tab-${project.id}`, "");
    if (!Array.isArray(paths) || !paths.length) return;
    await Promise.all(paths.slice(0, 20).map(async path => {
      if (project.open.some(tab => tab.path === path)) return;
      try {
        const data = await api(previewUrl(project.id, path, { start: 0, limit: PREVIEW_LINES }));
        if (project.open.some(tab => tab.path === path)) return;
        project.open.push(makeTab(data));
      } catch (error) {
        /* a tab removed on disk simply is not restored */
      }
    }));
    if (active && project.open.some(tab => tab.path === active)) project.activePath = active;
    else if (project.open.length) project.activePath = project.open[0].path;
    if (isActive(project)) {
      renderTabs(project);
      mountEditor(project);
      updateWorkspaceState();
    }
  }

  async function newWorkspace() {
    const name = await Studio.prompt({
      title: "New IDE workspace", label: "Workspace name", placeholder: "my-project",
      confirmLabel: "Create",
    });
    if (!name) return;
    const result = await Studio.run(() => api("/api/ide/workspaces", { body: { name, template: "python" } }));
    if (!result) return;
    Studio.toast(`Created ${result.workspace.name}.`, "success");
    state.loaded = false;
    await loadOverview();
    await openProject(result.workspace.id);
  }

  async function openFolder() {
    const source = await Studio.overlay.pickPath({
      title: "Open a project folder in place",
      hint: "The agent edits this folder where it lives; nothing is copied into agent-workspace.",
      start: (Studio.state && Studio.state.root) || "",
    });
    if (!source) return;
    const result = await Studio.run(
      () => api("/api/ide/workspaces/open", { body: { source } }));
    if (!result) return;
    Studio.toast(`Opened ${result.workspace.name} in place.`, "success");
    state.loaded = false;
    await loadOverview();
    await openProject(result.workspace.id);
  }

  async function importWorkspace() {
    const source = await Studio.overlay.pickPath({
      title: "Copy a project folder into the IDE",
      hint: "The copy lives in agent-workspace/ide/workspaces; the original is not modified.",
      start: (Studio.state && Studio.state.root) || "",
    });
    if (!source) return;
    const fallback = source.split(/[\\/]/).filter(Boolean).pop() || "imported-project";
    const name = await Studio.prompt({
      title: "Import project", label: "Workspace name", value: fallback,
      confirmLabel: "Import",
    });
    if (!name) return;
    const result = await Studio.run(() => api("/api/ide/workspaces", { body: { name, source } }));
    if (!result) return;
    Studio.toast(`Imported ${result.workspace.files} files.`, "success");
    state.loaded = false;
    await loadOverview();
    await openProject(result.workspace.id);
  }

  /* -- explorer: lazy folders, virtual rows --------------------------------- */
  /* Explorer lookups (expanded restore, folder refresh, @-mention reveal, drag
     and drop) used to walk the whole tree every call.  The path -> node map is
     shared by every tab of the workspace and kept in sync by the helpers below. */
  function indexNodesInto(map, nodes) {
    if (!Array.isArray(nodes)) return;
    for (const node of nodes) {
      if (!node || !node.path) continue;
      map.set(node.path, node);
      if (node.type === "dir" && Array.isArray(node.children) && node.children.length) {
        indexNodesInto(map, node.children);
      }
    }
  }

  function unindexChildren(map, node) {
    if (!map || !node || !Array.isArray(node.children) || !node.children.length) return;
    const stack = [];
    for (let index = 0; index < node.children.length; index += 1) {
      const child = node.children[index];
      if (child) stack.push(child);
    }
    while (stack.length) {
      const current = stack.pop();
      if (current.path) map.delete(current.path);
      const children = current.children;
      if (!Array.isArray(children)) continue;
      for (let index = 0; index < children.length; index += 1) {
        if (children[index]) stack.push(children[index]);
      }
    }
  }

  function reindexTree(project) {
    const map = new Map();
    indexNodesInto(map, project.treeRoot || []);
    project.treeIndex = map;
    return map;
  }

  function treeIndex(project) {
    return project.treeIndex || reindexTree(project);
  }

  function findNode(project, path) {
    if (!project || !path) return null;
    return treeIndex(project).get(path) || null;
  }

  function inheritChildren(project, node, children) {
    const map = project.treeIndex;
    if (map) unindexChildren(map, node);
    node.children = Array.isArray(children) ? children : [];
    if (!map) return;
    map.set(node.path, node);
    indexNodesInto(map, node.children);
  }

  function replaceChildren(project, node, children) {
    const map = project.treeIndex;
    if (map) unindexChildren(map, node);
    node.children = Array.isArray(children) ? children : [];
    if (!map) return;
    map.set(node.path, node);
    indexNodesInto(map, node.children);
  }

  function clearChildren(project, node) {
    const map = project.treeIndex;
    if (map) unindexChildren(map, node);
    node.children = [];
    if (!map) return;
    map.set(node.path, node);
  }

  async function loadChildren(project, node) {
    if (!node || node.type !== "dir" || node.loaded || project.loadingDirs.has(node.path)) return;
    project.loadingDirs.add(node.path);
    paintTreeWindow(project, true);
    try {
      const data = await api(treeUrl(project.id, node.path, 1));
      const current = findNode(project, node.path);
      if (current) {
        inheritChildren(project, current, data.children || []);
        current.loaded = true;
        current.has_children = Boolean(current.children.length);
      }
    } catch (error) {
      toastFor(project, `Could not open ${node.path}: ${error.message}`, "error");
      project.expanded.delete(node.path);
    } finally {
      project.loadingDirs.delete(node.path);
      const view = activeWorkspaceView(project);
      if (view) {
        renderTreeRows(view);
        paintTreeWindow(view, true);
      }
    }
  }

  async function toggleFolder(project, node) {
    if (project.expanded.has(node.path)) project.expanded.delete(node.path);
    else {
      project.expanded.add(node.path);
      if (!node.loaded) await loadChildren(project, node);
    }
    rememberProject(project);
    const view = activeWorkspaceView(project);
    if (view) {
      renderTreeRows(view);
      paintTreeWindow(view, true);
    }
  }

  async function unloadFolder(project, node) {
    const hadChildren = node.has_children !== false;
    project.expanded.delete(node.path);
    clearChildren(project, node);
    node.loaded = false;
    node.has_children = hadChildren;
    rememberProject(project);
    const view = activeWorkspaceView(project);
    if (view) {
      renderTreeRows(view);
      paintTreeWindow(view, true);
    }
    toastFor(project, `Unloaded ${node.path} from memory.`, "success");
  }

  function computeRows(project) {
    const rows = [];
    if (project.filter.trim() && project.filterRows) {
      for (const node of project.filterRows) rows.push({ node, depth: 0, flat: true });
      return rows;
    }
    const walk = (nodes, depth) => {
      for (const node of nodes || []) {
        rows.push({ node, depth });
        if (node.type === "dir" && project.expanded.has(node.path)
            && Array.isArray(node.children) && node.children.length) {
          walk(node.children, depth + 1);
        }
      }
    };
    walk(project.treeRoot, 0);
    return rows;
  }

  function renderTreeRows(project) {
    project.rows = computeRows(project);
    project.paintStart = -1;
    project.paintEnd = -1;
  }

  const treeNodeIds = new WeakMap();
  let treeNodeSeq = 0;

  function treeNodeId(node) {
    let id = treeNodeIds.get(node);
    if (!id) {
      treeNodeSeq += 1;
      id = treeNodeSeq;
      treeNodeIds.set(node, id);
    }
    return id;
  }

  /* Everything treeRow() reads to build the row, so an unchanged row can reuse
     its element instead of recreating buttons, icons and drag listeners on
     every scroll frame. */
  function treeRowKey(project, row) {
    const node = row.node;
    const selected = Boolean(project.selection && project.selection.has(node.path));
    const parts = [treeNodeId(node), node.type, row.depth, row.flat ? 1 : 0,
      selected ? 1 : 0];
    if (node.type === "dir") {
      parts.push(!row.flat && project.expanded.has(node.path) ? 1 : 0,
        project.loadingDirs.has(node.path) ? 1 : 0,
        project.changedDirs && project.changedDirs.has(node.path) ? 1 : 0,
        node.loaded ? 1 : 0, node.loaded ? (node.children || []).length : -1);
    } else {
      const tab = project.open.find(item => item.path === node.path);
      const change = project.changePaths && project.changePaths.get(node.path);
      parts.push(project.activePath === node.path ? 1 : 0,
        tab && tab.dirty ? 1 : 0, change || "",
        node.bytes === undefined ? "" : node.bytes);
    }
    return parts.join("\u0000");
  }

  function treeWindowRow(project, row, cache) {
    const key = treeRowKey(project, row);
    const path = row.node.path;
    const cached = cache.get(path);
    if (cached && cached.key === key) {
      cache.delete(path);
      cache.set(path, cached);
      return cached.element;
    }
    const element = treeRow(project, row);
    cache.set(path, { key, element });
    while (cache.size > TREE_ROW_CACHE_LIMIT) {
      cache.delete(cache.keys().next().value);
    }
    return element;
  }

  function renderTree(project) {
    const root = $("ide-tree");
    if (!project) {
      const bar = $("ide-selection-bar");
      if (bar) {
        bar.classList.add("hidden");
        Studio.ui.render(bar);
      }
      Studio.ui.render(root, Studio.ui.empty({
        compact: true, icon: "folder", title: "No project open",
        text: "Open a project from the toolbar, or ask the agent to create one.",
        actions: [Studio.ui.button("New workspace", { small: true, kind: "primary", onclick: newWorkspace })],
      }));
      return;
    }
    if (!project.treeLoaded) {
      Studio.ui.render(root, Studio.ui.loading("Loading files…"));
      return;
    }
    if (project.filter.trim() && project.filterLoading) {
      Studio.ui.render(root, Studio.ui.loading("Finding files…"));
      return;
    }
    renderTreeRows(project);
    pruneTreeSelection(project);
    renderSelectionBar(project);
    if (!project.rows.length) {
      Studio.ui.render(root, Studio.ui.empty({
        compact: true, icon: project.filter.trim() ? "search" : "file",
        title: project.filter.trim() ? "No file matches" : "This project is empty",
        text: project.filter.trim() ? "Try a shorter filter." : "Use New file, or ask the agent to create one.",
      }));
      project.treeDom = null;
      return;
    }
    root.replaceChildren();
    const spacerTop = h("div", { class: "ide-tree-spacer" });
    const windowElement = h("div", { class: "ide-tree-window" });
    const spacerBottom = h("div", { class: "ide-tree-spacer" });
    root.append(spacerTop, windowElement, spacerBottom);
    if (project.tree && project.tree.truncated) {
      root.append(h("div", { class: "ide-tree-note muted tiny", text: "The tree is truncated; use Search or the filter to find a file." }));
    }
    project.treeDom = { spacerTop, windowElement, spacerBottom };
    const restore = project.scrollTop || 0;
    paintTreeWindow(project, true);
    root.scrollTop = restore;
    project.scrollTop = root.scrollTop;
    paintTreeWindow(project);
  }

  function paintTreeWindow(project, force = false) {
    if (!project || !isActive(project) || !project.treeDom) return;
    const root = $("ide-tree");
    const total = project.rows.length;
    const scrollTop = Number(root.scrollTop) || 0;
    project.scrollTop = scrollTop;
    const viewport = Number(root.clientHeight) || 600;
    const overscan = 8;
    const start = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - overscan);
    const end = Math.min(total, Math.ceil((scrollTop + viewport) / ROW_HEIGHT) + overscan);
    if (!force && start === project.paintStart && end === project.paintEnd) return;
    project.paintStart = start;
    project.paintEnd = end;
    const { spacerTop, windowElement, spacerBottom } = project.treeDom;
    spacerTop.style.height = `${start * ROW_HEIGHT}px`;
    spacerBottom.style.height = `${Math.max(0, total - end) * ROW_HEIGHT}px`;
    const cache = project.treeRowCache || (project.treeRowCache = new Map());
    const nodes = [];
    for (let index = start; index < end; index += 1) {
      const row = project.rows[index];
      if (row) nodes.push(treeWindowRow(project, row, cache));
    }
    Studio.ui.render(windowElement, nodes);
  }

  function selectionNodes(project) {
    if (!project || !project.selection || !project.selection.size) return [];
    let filterByPath = null;
    if (project.filterRows && project.filterRows.length) {
      filterByPath = new Map();
      for (const item of project.filterRows) {
        if (item && item.path) filterByPath.set(item.path, item);
      }
    }
    const nodes = [];
    for (const path of project.selection) {
      const node = (filterByPath && filterByPath.get(path)) || findNode(project, path);
      if (node) nodes.push({ ...node, path: node.path || path });
    }
    return nodes;
  }

  function topLevelSelection(nodes) {
    const result = [];
    for (const node of [...nodes].sort((left, right) => left.path.length - right.path.length)) {
      if (result.some(parent => node.path === parent.path
        || node.path.startsWith(`${parent.path}/`))) continue;
      result.push(node);
    }
    return result;
  }

  function pathIsHidden(project, path) {
    return Boolean(project && (project.settings.excluded || []).some(
      item => path === item || path.startsWith(`${item}/`)));
  }

  function paintSelection(project) {
    if (!project || !isActive(project)) return;
    /* Selection changes only toggle attributes on the visible rows. Rebuilding
       the virtualised window here made ctrl-click and shift-range O(visible
       rows) of DOM churn for a one-bit change. */
    const root = $("ide-tree");
    if (root) {
      for (const element of root.querySelectorAll(".ide-tree-row")) {
        const selected = Boolean(project.selection && project.selection.has(element.dataset.path));
        element.classList.toggle("selected", selected);
        if (selected) element.setAttribute("aria-pressed", "true");
        else element.removeAttribute("aria-pressed");
      }
    }
    renderSelectionBar(project);
  }

  function setTreeSelection(project, paths, anchor = "") {
    if (!project) return;
    const chosen = [...new Set(paths.filter(Boolean))];
    project.selection = new Set(chosen);
    project.selectionAnchor = anchor || chosen[0] || "";
    paintSelection(project);
  }

  function toggleTreeSelection(project, path) {
    if (!project || !path) return;
    const next = new Set(project.selection || []);
    if (next.has(path)) next.delete(path);
    else next.add(path);
    project.selection = next;
    project.selectionAnchor = path;
    paintSelection(project);
  }

  function selectTreeRange(project, path) {
    const rows = (project && project.rows) || [];
    const anchor = (project && project.selectionAnchor) || path;
    const from = rows.findIndex(row => row.node.path === anchor);
    const to = rows.findIndex(row => row.node.path === path);
    if (from < 0 || to < 0) {
      setTreeSelection(project, [path], path);
      return;
    }
    const start = Math.min(from, to);
    const end = Math.max(from, to);
    project.selection = new Set(rows.slice(start, end + 1).map(row => row.node.path));
    project.selectionAnchor = anchor;
    paintSelection(project);
  }

  function clearTreeSelection(project) {
    if (!project) return;
    project.selection = new Set();
    project.selectionAnchor = "";
    paintSelection(project);
  }

  function selectAllVisible(project) {
    if (!project) return;
    const rows = project.rows || [];
    project.selection = new Set(rows.map(row => row.node.path));
    project.selectionAnchor = rows.length ? rows[0].node.path : "";
    paintSelection(project);
  }

  async function expandChangedFolders(project) {
    if (!project) return false;
    const parts = new Set();
    for (const dir of [...(project.changedDirs || [])].slice(0, 200)) {
      const segments = String(dir).split("/");
      let prefix = "";
      for (const segment of segments) {
        prefix = prefix ? `${prefix}/${segment}` : segment;
        parts.add(prefix);
      }
    }
    if (!parts.size) return false;
    for (const dir of parts) {
      project.expanded.add(dir);
      const node = findNode(project, dir);
      if (node && node.type === "dir" && !node.loaded) await loadChildren(project, node);
    }
    rememberProject(project);
    renderTreeRows(project);
    renderTree(project);
    return true;
  }

  async function selectChangedFiles(project) {
    if (!project) return;
    const changes = project.changePaths || new Map();
    const paths = [...changes.keys()].filter(path => changes.get(path) !== "deleted");
    if (!paths.length) {
      Studio.toast("This conversation has no changed files to select.", "info");
      return;
    }
    await expandChangedFolders(project);
    const visible = new Set((project.rows || []).map(row => row.node.path));
    const chosen = paths.filter(path => visible.has(path));
    if (!chosen.length) {
      Studio.toast("The changed files are not in the loaded tree; refresh the explorer.", "info");
      return;
    }
    setTreeSelection(project, chosen, chosen[0]);
    scrollToPath(project, chosen[0]);
  }

  function collapseAllFolders(project) {
    if (!project) return;
    project.expanded.clear();
    project.selectionAnchor = "";
    rememberProject(project);
    renderTreeRows(project);
    renderTree(project);
    paintSelection(project);
  }

  function renderSelectionBar(project) {
    if (!isActive(project)) return;
    const bar = $("ide-selection-bar");
    if (!bar) return;
    const nodes = selectionNodes(project);
    const show = nodes.length > 1;
    bar.classList.toggle("hidden", !show);
    Studio.ui.render(bar);
    if (!show) return;
    const files = nodes.filter(node => node.type !== "dir");
    const folders = nodes.length - files.length;
    const label = `${nodes.length} selected`
      + (files.length ? ` · ${files.length} file${files.length === 1 ? "" : "s"}` : "")
      + (folders ? ` · ${folders} folder${folders === 1 ? "" : "s"}` : "");
    bar.append(
      h("div", { class: "ide-selection-info" },
        icon("check", "small"),
        h("span", { class: "grow truncate", text: label,
          title: nodes.map(node => node.path).join("\n") }),
        Studio.ui.iconButton("x", "Clear selection", () => clearTreeSelection(project), { small: true })),
      h("div", { class: "ide-selection-actions" },
        Studio.ui.button("Open", { small: true, disabled: !files.length,
          title: "Open the selected files", onclick: () => openTreeSelection(project) }),
        Studio.ui.button("Copy", { small: true, title: "Copy selected paths",
          onclick: () => copyTreeSelection(project) }),
        Studio.ui.button("Pin", { small: true, title: "Pin the selection to the agent context",
          onclick: () => pinTreeSelection(project) }),
        Studio.ui.button("Delete", { small: true, danger: true,
          title: "Delete the selected items", onclick: () => deleteTreeSelection(project) })));
  }

  async function openTreeSelection(project) {
    const files = selectionNodes(project).filter(node => node.type !== "dir");
    if (!files.length) return;
    const limit = 12;
    for (const node of files.slice(0, limit)) await openFile(node.path, 0, project);
    if (files.length > limit) {
      Studio.toast(`Opened the first ${limit} selected files.`, "info");
    }
  }

  function copyTreeSelection(project) {
    const paths = selectionNodes(project).map(node => node.path);
    if (!paths.length) return;
    Studio.copy(paths.join("\n"), `${paths.length} path${paths.length === 1 ? "" : "s"} copied`);
  }

  function pinTreeSelection(project) {
    const nodes = topLevelSelection(selectionNodes(project));
    let added = 0;
    for (const node of nodes) {
      if (project.context.include.includes(node.path)) continue;
      project.context.include.push(node.path);
      added += 1;
    }
    if (!added) {
      Studio.toast("The selection is already pinned to the agent context.", "info");
      return;
    }
    renderContext(project);
    persistSessionContext(project);
    if (project.session) project.session.context = sessionContext(project);
    toastFor(project, `${added} path${added === 1 ? "" : "s"} pinned to the agent context.`, "success");
  }

  async function setTreeSelectionHidden(project, hidden) {
    const nodes = topLevelSelection(selectionNodes(project));
    if (!nodes.length) return;
    let excluded = [...(project.settings.excluded || [])];
    for (const node of nodes) {
      const path = node.path;
      if (hidden) {
        if (!excluded.some(item => path === item || path.startsWith(`${item}/`))) {
          excluded.push(path);
        }
      } else {
        excluded = excluded.filter(item => !(item === path || item.startsWith(`${path}/`)
          || path.startsWith(`${item}/`)));
      }
    }
    try {
      const settings = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/settings`, {
        method: "PUT", body: { excluded },
      });
      project.settings = settings;
      if (hidden) {
        project.context.include = project.context.include.filter(item => !nodes.some(node =>
          item === node.path || item.startsWith(`${node.path}/`)));
        persistSessionContext(project);
        for (const tab of [...project.open]) {
          if (nodes.some(node => tab.path === node.path
              || tab.path.startsWith(`${node.path}/`))) {
            if (tab.dirty) tab.stale = true;
            else await closeTab(project, tab.path, { force: true });
          }
        }
      } else {
        for (const node of nodes) project.expanded.add(node.path);
      }
      await refreshTree(project, { deep: true });
      renderContext(project);
      toastFor(project, hidden
        ? `${nodes.length} item${nodes.length === 1 ? "" : "s"} hidden from the agent.`
        : `${nodes.length} item${nodes.length === 1 ? "" : "s"} visible to the agent again.`,
      "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function deleteTreeSelection(project) {
    const nodes = topLevelSelection(selectionNodes(project));
    if (!nodes.length) return;
    const files = nodes.filter(node => node.type !== "dir").length;
    const folders = nodes.length - files;
    const confirmed = await Studio.confirm({
      title: `Delete ${nodes.length} selected item${nodes.length === 1 ? "" : "s"}?`,
      message: `${folders ? `${folders} folder${folders === 1 ? "" : "s"} and everything inside them, plus ` : ""}`
        + `${files} file${files === 1 ? "" : "s"} will be deleted. This is not snapshotted; `
        + "use agent revert for agent-made changes.",
      confirmLabel: "Delete selected", danger: true,
    });
    if (!confirmed) return;
    const failures = [];
    for (const node of nodes) {
      try {
        if (node.type === "dir") {
          await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/folder`
            + Studio.query({ path: node.path }), { method: "DELETE" });
        } else {
          await api(fileUrl(project.id, node.path), { method: "DELETE" });
        }
        for (const tab of [...project.open]) {
          if (tab.path === node.path
              || (node.type === "dir" && tab.path.startsWith(`${node.path}/`))) {
            await closeTab(project, tab.path, { force: true });
          }
        }
      } catch (error) {
        failures.push({ path: node.path, error: error.message });
      }
    }
    await refreshTree(project, { deep: true });
    if (failures.length) {
      project.selection = new Set(failures.map(item => item.path));
      project.selectionAnchor = failures[0].path;
      Studio.toast(`Deleted ${nodes.length - failures.length} item(s); `
        + `${failures.length} failed: ${failures[0].error}`, "error");
    } else {
      clearTreeSelection(project);
      Studio.toast(`Deleted ${nodes.length} item${nodes.length === 1 ? "" : "s"}.`, "success");
    }
    paintSelection(project);
  }

  function pruneTreeSelection(project) {
    if (!project || !project.selection || !project.selection.size) return;
    let filterPaths = null;
    if (project.filterRows && project.filterRows.length) {
      filterPaths = new Set();
      for (const item of project.filterRows) {
        if (item && item.path) filterPaths.add(item.path);
      }
    }
    const next = new Set();
    for (const path of project.selection) {
      if ((filterPaths && filterPaths.has(path)) || findNode(project, path)) next.add(path);
    }
    if (next.size !== project.selection.size) {
      project.selection = next;
      if (!next.has(project.selectionAnchor)) project.selectionAnchor = "";
    }
  }

  function treeRow(project, row) {
    const { node, depth, flat } = row;
    const selected = Boolean(project.selection && project.selection.has(node.path));
    if (node.type === "dir") {
      const expanded = !flat && project.expanded.has(node.path);
      const loading = project.loadingDirs.has(node.path);
      const changed = Boolean(project.changedDirs && project.changedDirs.has(node.path));
      const element = h("button", {
        class: `ide-tree-row dir${expanded ? " expanded" : ""}${changed ? " has-changes" : ""}${selected ? " selected" : ""}`,
        type: "button", "aria-expanded": String(expanded), "aria-pressed": selected ? "true" : null,
        title: node.path,
        dataset: { path: node.path },
        onclick: event => {
          if (event.metaKey || event.ctrlKey) {
            event.preventDefault();
            toggleTreeSelection(project, node.path);
            return;
          }
          if (event.shiftKey) {
            event.preventDefault();
            selectTreeRange(project, node.path);
            return;
          }
          setTreeSelection(project, [node.path], node.path);
          if (flat) {
            project.filter = "";
            $("ide-file-filter").value = "";
            project.filterRows = null;
            revealPath(project, node.path);
          } else toggleFolder(project, node);
        },
        oncontextmenu: event => treeMenu(event, project, node),
      },
      icon(loading ? "refresh" : expanded ? "chevron-down" : "chevron-right", "small"),
      icon("folder", "small"),
      h("span", { class: "truncate", text: node.name }),
      h("span", { class: "ide-tree-size", text: node.loaded ? String((node.children || []).length) : "" }));
      Studio.setStyle(element, { "padding-left": `calc(var(--space-2) + ${depth * 14}px)` });
      wireTreeDrag(project, element, node);
      return element;
    }
    const tab = project.open.find(item => item.path === node.path);
    const change = project.changePaths && project.changePaths.get(node.path);
    const element = h("button", {
      class: `ide-tree-row file${project.activePath === node.path ? " active" : ""}${tab && tab.dirty ? " dirty" : ""}${change ? ` changed ${change}` : ""}${selected ? " selected" : ""}`,
      type: "button", "aria-pressed": selected ? "true" : null,
      title: change ? `${node.path} — ${CHANGE_LABELS[change] || "changed"}` : node.path,
      dataset: { path: node.path },
      onclick: event => {
        if (event.metaKey || event.ctrlKey) {
          event.preventDefault();
          toggleTreeSelection(project, node.path);
          return;
        }
        if (event.shiftKey) {
          event.preventDefault();
          selectTreeRange(project, node.path);
          return;
        }
        setTreeSelection(project, [node.path], node.path);
        openFile(node.path);
      },
      oncontextmenu: event => treeMenu(event, project, node),
    },
    icon("file", "small"),
    h("span", { class: "truncate", text: flat ? node.path : node.name }),
    node.bytes !== undefined ? h("span", { class: "ide-tree-size", text: format.bytes(node.bytes) }) : null);
    Studio.setStyle(element, { "padding-left": `calc(var(--space-2) + ${depth * 14}px)` });
    wireTreeDrag(project, element, node);
    return element;
  }

  function wireTreeDrag(project, element, node) {
    element.draggable = "true";
    element.addEventListener("dragstart", event => {
      treeDragPath = node.path;
      if (event.dataTransfer) {
        event.dataTransfer.effectAllowed = "move";
        event.dataTransfer.setData("text/plain", node.path);
      }
      element.classList.add("dragging");
    });
    element.addEventListener("dragend", () => {
      treeDragPath = "";
      element.classList.remove("dragging");
      $("ide-tree").querySelectorAll(".drop-target")
        .forEach(target => target.classList.remove("drop-target"));
    });
    if (node.type !== "dir") return;
    element.addEventListener("dragover", event => {
      if (!treeDragPath || treeDragPath === node.path) return;
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "move";
      element.classList.add("drop-target");
    });
    element.addEventListener("dragleave", event => {
      if (!element.contains(event.relatedTarget)) element.classList.remove("drop-target");
    });
    element.addEventListener("drop", event => {
      event.preventDefault();
      element.classList.remove("drop-target");
      const source = findNode(project, treeDragPath);
      treeDragPath = "";
      if (source) void moveEntry(project, source, node);
    });
  }

  async function moveEntry(project, source, target) {
    if (!project || !source || !target || target.type !== "dir") return;
    if (target.path === source.path || target.path.startsWith(`${source.path}/`)) {
      toastFor(project, "A folder cannot be moved into itself.", "error");
      return;
    }
    const name = source.path.split("/").pop();
    const destination = target.path ? `${target.path}/${name}` : name;
    if (destination === source.path) return;
    try {
      const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/move`, {
        body: { from: source.path, to: destination },
      });
      remapOpenTabs(project, result.from, result.to);
      project.selection.clear();
      project.selectionAnchor = "";
      await refreshTree(project, { deep: true });
      if (isActive(project)) {
        renderTabs(project);
        mountEditor(project);
        updateWorkspaceState();
      }
      toastFor(project, `Moved ${result.from} to ${result.to}.`, "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function treeMenu(event, project, node) {
    event.preventDefault();
    event.stopPropagation();
    if (!project.selection.has(node.path)) setTreeSelection(project, [node.path], node.path);
    const nodes = selectionNodes(project);
    if (nodes.length > 1) {
      selectionMenu(event, project, nodes);
      return;
    }
    const items = [];
    const hidden = pathIsHidden(project, node.path);
    if (node.type === "dir") {
      items.push(
        { heading: node.name },
        { label: "New file here…", icon: "plus", onSelect: () => newFile(project, node.path) },
        { label: "New folder here…", icon: "folder", onSelect: () => newFolder(project, node.path) },
        "separator",
        { label: "Pin to agent context", icon: "pin", onSelect: () => addContextPath(project, node.path) },
        { label: hidden ? "Show to agent" : "Hide from agent", icon: "eye",
          onSelect: () => toggleHidden(project, node.path) },
        { label: "Open in terminal", icon: "terminal", onSelect: () => openTerminalAt(project, node.path) },
        { label: "Unload folder", icon: "refresh", onSelect: () => unloadFolder(project, node) },
        "separator",
        { label: "Rename…", icon: "edit", onSelect: () => renameEntry(project, node) },
        { label: "Delete folder…", icon: "trash", danger: true, onSelect: () => deleteEntry(project, node) },
        { label: "Copy path", icon: "copy", onSelect: () => Studio.copy(node.path) },
      );
    } else {
      const tab = project.open.find(item => item.path === node.path);
      items.push(
        { heading: node.name },
        { label: "Open", icon: "file", onSelect: () => openFile(node.path) },
        { label: "Pin to agent context", icon: "pin", onSelect: () => addContextPath(project, node.path) },
        { label: hidden ? "Show to agent" : "Hide from agent", icon: "eye",
          onSelect: () => toggleHidden(project, node.path) },
        "separator",
        { label: "Rename…", icon: "edit", onSelect: () => renameEntry(project, node) },
        { label: "Copy path", icon: "copy", onSelect: () => Studio.copy(node.path) },
        { label: "Open folder in terminal", icon: "terminal",
          onSelect: () => openTerminalAt(project, node.path.split("/").slice(0, -1).join("/")) },
        { label: "Download", icon: "download", onSelect: () => downloadFile(project, node.path) },
        { label: "Delete…", icon: "trash", danger: true, onSelect: () => deleteEntry(project, node) },
      );
      if (tab) items.push("separator", { label: "Close tab", icon: "x", onSelect: () => closeTab(project, node.path) });
    }
    if (project.changePaths && project.changePaths.size) {
      items.push("separator", { label: "Select changed files", icon: "file",
        onSelect: () => selectChangedFiles(project) });
    }
    Studio.overlay.menu({ x: event.clientX, y: event.clientY }, items, { label: `Actions for ${node.name}` });
  }

  function selectionMenu(event, project, nodes) {
    const files = nodes.filter(node => node.type !== "dir");
    const hidden = nodes.every(node => pathIsHidden(project, node.path));
    const items = [
      { heading: `${nodes.length} items selected` },
      { label: files.length === 1 ? "Open file" : `Open ${files.length} files`,
        icon: "file", disabled: !files.length, onSelect: () => openTreeSelection(project) },
      { label: "Copy paths", icon: "copy", onSelect: () => copyTreeSelection(project) },
      { label: "Pin all to agent context", icon: "pin", onSelect: () => pinTreeSelection(project) },
      { label: hidden ? "Show all to agent" : "Hide all from agent", icon: "eye",
        onSelect: () => setTreeSelectionHidden(project, !hidden) },
      "separator",
      { label: `Delete ${nodes.length} items…`, icon: "trash", danger: true,
        onSelect: () => deleteTreeSelection(project) },
    ];
    Studio.overlay.menu({ x: event.clientX, y: event.clientY }, items,
      { label: `${nodes.length} selected items` });
  }

  function onFilterInput() {
    const project = activeProject();
    if (!project) return;
    project.filter = $("ide-file-filter").value;
    clearTimeout(project.filterTimer);
    const token = ++project.filterToken;
    if (!project.filter.trim()) {
      project.filterRows = null;
      project.filterLoading = false;
      renderTree(project);
      return;
    }
    project.filterLoading = true;
    renderTree(project);
    project.filterTimer = setTimeout(async () => {
      try {
        const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/files`
          + Studio.query({ query: project.filter, limit: 300 }));
        if (token !== project.filterToken) return;
        if (state.workspaces.get(project.id) !== workspaceBase(project)) return;
        project.filterRows = [
          ...(data.folders || []).map(item => ({ ...item, type: "dir", children: [], loaded: false })),
          ...(data.files || []).map(item => ({ ...item, type: "file" })),
        ];
      } catch (error) {
        if (token !== project.filterToken) return;
        project.filterRows = [];
        Studio.toast(error.message, "error");
      } finally {
        if (token === project.filterToken) {
          project.filterLoading = false;
          const view = activeWorkspaceView(project);
          if (view) renderTree(view);
        }
      }
    }, 220);
  }

  function revealActiveInExplorer(project, path) {
    if (!project || !path || !isActive(project) || project.filter.trim()) return;
    const panel = $("ide-files-panel");
    if (!panel || panel.classList.contains("hidden")) return;
    const index = (project.rows || []).findIndex(row => row.node.path === path);
    if (index >= 0) {
      const root = $("ide-tree");
      if (!root) return;
      const top = index * ROW_HEIGHT;
      if (top < root.scrollTop || top + ROW_HEIGHT > root.scrollTop + root.clientHeight) {
        scrollToPath(project, path);
      }
      return;
    }
    void revealPath(project, path);
  }

  async function revealPath(project, path) {
    if (!project) return;
    const parts = path.split("/");
    let prefix = "";
    const ancestors = parts.slice(0, -1);
    if (parts.length && findNode(project, path) && findNode(project, path).type === "dir") ancestors.push(parts[parts.length - 1]);
    for (const part of ancestors) {
      prefix = prefix ? `${prefix}/${part}` : part;
      project.expanded.add(prefix);
      const node = findNode(project, prefix);
      if (node && node.type === "dir" && !node.loaded) await loadChildren(project, node);
    }
    rememberProject(project);
    const view = activeWorkspaceView(project);
    if (!view) return;
    renderTreeRows(view);
    renderTree(view);
    scrollToPath(view, path);
  }

  function scrollToPath(project, path) {
    const index = project.rows.findIndex(row => row.node.path === path);
    if (index < 0 || !isActive(project)) return;
    const root = $("ide-tree");
    root.scrollTop = Math.max(0, index * ROW_HEIGHT - root.clientHeight / 2 + ROW_HEIGHT);
    paintTreeWindow(project, true);
  }

  function focusTreeIndex(project, index) {
    if (!project || index < 0 || index >= project.rows.length) return;
    const root = $("ide-tree");
    const top = index * ROW_HEIGHT;
    if (top < root.scrollTop) root.scrollTop = top;
    else if (top + ROW_HEIGHT > root.scrollTop + root.clientHeight) {
      root.scrollTop = top + ROW_HEIGHT - root.clientHeight;
    }
    paintTreeWindow(project, true);
    const row = project.rows[index];
    const element = Array.from(root.querySelectorAll(".ide-tree-row"))
      .find(item => item.dataset.path === row.node.path);
    if (element) element.focus();
  }

  async function refreshTree(project, options = {}) {
    if (!project) return;
    try {
      const data = await api(treeUrl(project.id, "", 1));
      if (state.workspaces.get(project.id) !== workspaceBase(project)) return;
      const loaded = new Map();
      const collect = nodes => {
        for (const node of nodes || []) {
          if (node.type === "dir" && node.loaded) loaded.set(node.path, node.children || []);
          if (node.type === "dir" && Array.isArray(node.children)) collect(node.children);
        }
      };
      if (!options.deep) collect(project.treeRoot);
      project.tree = data;
      project.treeRoot = data.children || [];
      project.treeIndex = null;
      project.treeLoaded = true;
      if (!options.deep) {
        const map = treeIndex(project);
        for (const [path, children] of loaded) {
          const node = map.get(path);
          if (node && node.type === "dir") {
            node.children = children;
            node.loaded = true;
            node.has_children = Boolean(children.length);
            indexNodesInto(map, children);
          }
        }
      }
      if (options.deep) await restoreExpanded(project);
      const view = activeWorkspaceView(project);
      if (view && options.render !== false) {
        renderTree(view);
        updateWorkspaceState();
      }
    } catch (error) {
      console.error("Tree refresh failed", error);
    }
  }

  async function refreshParentDirectory(project, path) {
    if (!project) return;
    const parts = String(path || "").split("/");
    parts.pop();
    await refreshDirectory(project, parts.join("/"));
  }

  async function refreshDirectory(project, parent, options = {}) {
    if (!project) return;
    if (!parent) {
      await refreshTree(project, options);
      return;
    }
    const node = findNode(project, parent);
    if (!node || !node.loaded) return;
    try {
      const data = await api(treeUrl(project.id, parent, 1));
      const current = findNode(project, parent);
      if (!current) return;
      if (state.workspaces.get(project.id) !== workspaceBase(project)) return;
      replaceChildren(project, current, data.children || []);
      current.has_children = Boolean(current.children.length);
      const view = activeWorkspaceView(project);
      if (view && options.render !== false) {
        renderTreeRows(view);
        renderTree(view);
      }
    } catch (error) {
      console.error("Folder refresh failed", error);
    }
  }

  function refreshTreeSoon(project, path) {
    if (!project) return;
    project.treePaths.add(path || "");
    clearTimeout(project.treeTimer);
    project.treeTimer = setTimeout(() => {
      if (state.workspaces.get(project.id) !== workspaceBase(project)) return;
      const paths = [...project.treePaths];
      project.treePaths.clear();
      const parents = new Set();
      for (const item of paths) {
        const parts = String(item || "").split("/");
        parts.pop();
        parents.add(parts.join("/"));
      }
      void (async () => {
        // A batch often touches several folders; refresh them all, then rebuild
        // the virtualised rows and DOM once instead of once per folder.
        for (const parent of parents) {
          await refreshDirectory(project, parent, { render: false });
        }
        const view = activeWorkspaceView(project);
        if (view) {
          renderTreeRows(view);
          renderTree(view);
          updateWorkspaceState();
        }
      })();
    }, 350);
  }

  /* -- live workspace watch -------------------------------------------------- */
  function stopWorkspaceWatch() {
    if (watchTimer !== null) clearTimeout(watchTimer);
    watchTimer = null;
    const base = state.workspaces.get(watchProjectId);
    if (base) base.watchToken += 1;
    watchProjectId = "";
  }

  function startWorkspaceWatch(project) {
    if (!state.viewActive || !project || !project.id) return;
    const base = workspaceBase(project);
    if (watchProjectId === base.id && (watchTimer !== null || base.watchPolling)) return;
    stopWorkspaceWatch();
    watchProjectId = base.id;
    base.watchToken += 1;
    base.watchFailures = 0;
    const token = base.watchToken;
    watchTimer = setTimeout(() => {
      watchTimer = null;
      void pollWorkspaceChanges(base.id, token);
    }, 0);
  }

  async function pollWorkspaceChanges(projectId, token) {
    const base = state.workspaces.get(projectId);
    if (!base || !state.viewActive || watchProjectId !== projectId
        || base.watchToken !== token) return;
    base.watchPolling = true;
    let data;
    try {
      data = await api(`/api/ide/workspaces/${encodeURIComponent(projectId)}/changes`
        + `?since=${encodeURIComponent(base.watchRevision || 0)}`);
    } catch (error) {
      if (base.watchToken === token) base.watchPolling = false;
      if (base.watchToken !== token || watchProjectId !== projectId || !state.viewActive) return;
      if (error.status === 404) {
        stopWorkspaceWatch();
        return;
      }
      base.watchFailures += 1;
      if (base.watchFailures > WATCH_MAX_FAILURES) {
        const active = activeProject();
        if (active && active.id === projectId) {
          setStatus(active, "Live folder updates paused; use Refresh files to reconnect.");
        }
        return;
      }
      const delay = Math.min(15000, WATCH_POLL_MS * (2 ** base.watchFailures));
      watchTimer = setTimeout(() => {
        watchTimer = null;
        void pollWorkspaceChanges(projectId, token);
      }, delay);
      return;
    }
    if (base.watchToken !== token || watchProjectId !== projectId || !state.viewActive) {
      base.watchPolling = false;
      return;
    }
    base.watchPolling = false;
    base.watchFailures = 0;
    const view = preferredWorkspaceView(projectId);
    if (view && data && data.ready !== false) await applyWorkspaceChanges(view, data);
    if (base.watchToken !== token || watchProjectId !== projectId || !state.viewActive) return;
    const delay = data && data.ready === false ? WATCH_BOOT_MS : WATCH_POLL_MS;
    watchTimer = setTimeout(() => {
      watchTimer = null;
      void pollWorkspaceChanges(projectId, token);
    }, delay);
  }

  async function applyWorkspaceChanges(project, data) {
    const revision = Number(data.revision) || 0;
    if (data.reset) {
      if (!activeWorkspaceView(project)) return;
      // A reset means the cursor fell behind: rebuild the tree and re-read the
      // clean tabs. Dirty tabs are left alone so a watcher restart never claims
      // an unsaved buffer changed when it did not.
      await refreshTree(project, { deep: true });
      if (!activeWorkspaceView(project)) return;
      for (const tab of [...project.open]) {
        if (!tab.dirty) await reloadOpenFile(project, tab.path);
      }
      project.watchRevision = revision;
      return;
    }
    const seen = new Set();
    for (const item of Array.isArray(data.changes) ? data.changes : []) {
      const path = String(item && item.path || "");
      const kind = String(item && item.kind || "changed");
      if (!path || seen.has(`${kind}:${path}`)) continue;
      seen.add(`${kind}:${path}`);
      refreshTreeSoon(project, path);
      const tab = project.open.find(open => open.path === path);
      if (kind === "deleted") {
        const affected = project.open.filter(open => open.path === path
          || open.path.startsWith(`${path}/`));
        if (affected.length) {
          setStatus(project, `${path} was deleted on disk.`);
          for (const open of affected) {
            if (open.dirty) {
              open.stale = true;
            } else {
              closeTab(project, open.path, { force: true });
            }
          }
          const ui = activeWorkspaceView(project);
          if (ui) {
            renderTabs(ui);
            renderNotice(ui);
            if (affected.some(open => open.dirty)) {
              Studio.toast(`${path} was deleted on disk; your unsaved copy was kept.`, "info");
            }
          }
        }
        continue;
      }
      if (!tab) continue;
      if (tab.dirty) {
        if (!tab.stale) {
          tab.stale = true;
          const ui = activeWorkspaceView(project);
          if (ui) {
            renderTabs(ui);
            renderNotice(ui);
            Studio.toast(`${path} changed on disk; your unsaved copy was kept.`, "info");
          }
        }
      } else {
        await reloadOpenFile(project, path);
      }
    }
    project.watchRevision = revision;
  }

  /* -- tabs and editor ------------------------------------------------------ */
  function defaultView(data) {
    if (data.render === "document" || ["markdown", "mermaid", "svg"].includes(data.render)) return "render";
    if (data.kind === "binary") return data.render === "image" || data.render === "svg" ? "render" : "hex";
    return "code";
  }

  function makeTab(data) {
    const text = data.kind !== "binary";
    return {
      path: data.path,
      content: text ? Studio.editor.encodeEol(data.content || "", "\n") : "",
      version: data.version || "",
      language: data.language,
      eol: text ? Studio.editor.detectEol(data.content || "") : "\n",
      bytes: data.bytes || 0,
      mime: data.mime || "",
      modified: data.modified || "",
      kind: text ? "text" : "binary",
      render: data.render || null,
      preview: data.data_url || data.dimensions
        ? { data_url: data.data_url || "", dimensions: data.dimensions || null } : null,
      hex: data.hex || "",
      hexBytes: data.hex_bytes || 0,
      dimensions: data.dimensions || null,
      document: data.document || null,
      documentViewer: null,
      documentViewerModel: null,
      documentViewerVersion: "",
      documentViewerEditable: null,
      mermaidViewer: null,
      mermaidViewerSource: null,
      mermaidViewerEditable: null,
      dirty: false,
      readonly: !text || Boolean(data.truncated) || data.editable === false,
      partial: text && Boolean(data.truncated),
      tooLarge: text && data.editable === false,
      stale: false,
      totalLines: data.total_lines || 0,
      loadedLines: data.end_line || 0,
      view: defaultView(data),
      editor: null,
      diagnostics: null,
      diagnosticsToken: 0,
      diagnosticsPending: false,
      diagnosticsStale: false,
    };
  }

  function activeTab(project) {
    return project ? project.open.find(tab => tab.path === project.activePath) || null : null;
  }

  let tabsKey = "";
  let tabsProject = null;
  let sessionsKey = "";
  let sessionsProject = null;
  let queueKey = "";
  let queueProject = null;
  let attachmentsKey = "";
  let attachmentsProject = null;

  function renderTabs(project) {
    const root = $("ide-file-tabs");
    if (!root) return;
    if (!project) {
      if (tabBarDragging(root)) {
        tabsRenderPending = true;
        return;
      }
      tabsProject = null;
      tabsKey = "";
      Studio.ui.render(root);
      return;
    }
    const key = JSON.stringify([project.id, project.activePath,
      project.open.map(tab => [tab.path, Boolean(tab.dirty), Boolean(tab.stale), Boolean(tab.partial)])]);
    if (tabsProject === project && key === tabsKey && root.childElementCount) return;
    if (tabBarDragging(root)) {
      tabsRenderPending = true;
      return;
    }
    tabsProject = project;
    tabsKey = key;
    const scrollLeft = root.scrollLeft;
    Studio.ui.render(root);
    if (!project.open.length) {
      root.append(h("span", { class: "ide-tabs-empty muted tiny", text: "No files open" }));
      return;
    }
    for (const tab of project.open) {
      const wrapper = h("div", {
        class: `ide-file-tab${tab.path === project.activePath ? " active" : ""}${tab.dirty ? " dirty" : ""}${tab.stale ? " stale" : ""}`,
        role: "tab", tabIndex: tab.path === project.activePath ? 0 : -1,
        "aria-selected": String(tab.path === project.activePath),
        title: `${tab.path}${tab.partial ? " (large file preview)" : ""}${tab.stale ? " (changed on disk)" : ""}`,
        "aria-controls": "ide-editor-host",
        dataset: { path: tab.path },
        onclick: () => activateTab(project, tab.path),
        onauxclick: event => {
          if (event.button === 1) {
            event.preventDefault();
            closeTab(project, tab.path);
          }
        },
        oncontextmenu: event => tabMenu(event, project, tab),
        onkeydown: event => {
          if (event.target !== wrapper) return;
          if (event.altKey) return;
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            activateTab(project, tab.path);
          } else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
            event.preventDefault();
            stepTab(project, event.key === "ArrowRight" ? 1 : -1);
            requestAnimationFrame(() => {
              const active = root.querySelector(".ide-file-tab.active");
              if (active) active.focus();
            });
          } else if (event.key === "Home" || event.key === "End") {
            event.preventDefault();
            const target = event.key === "Home" ? project.open[0] : project.open[project.open.length - 1];
            if (!target) return;
            activateTab(project, target.path);
            requestAnimationFrame(() => {
              const active = root.querySelector(".ide-file-tab.active");
              if (active) active.focus();
            });
          }
        },
      },
      h("span", { class: "truncate", text: tab.path.split("/").pop() }),
      tab.dirty ? h("span", { class: "ide-tab-dot", title: "Unsaved changes", "aria-label": "Unsaved changes" }) : null,
      h("button", {
        class: "icon-button small ide-tab-close", type: "button",
        "aria-label": `Close ${tab.path}`,
        onclick: event => { event.stopPropagation(); closeTab(project, tab.path); },
      }, icon("x", "small")));
      root.append(wrapper);
    }
    root.scrollLeft = scrollLeft;
    const active = root.querySelector(".ide-file-tab.active");
    if (active && typeof active.scrollIntoView === "function") {
      requestAnimationFrame(() => active.scrollIntoView({ block: "nearest", inline: "nearest" }));
    }
  }

  function tabMenu(event, project, tab) {
    event.preventDefault();
    const views = viewIds(tab).filter(id => id !== tab.view).map(id => ({
      label: `Show ${viewLabel(tab, id).toLowerCase()}`, icon: id === "hex" ? "terminal" : "eye",
      onSelect: () => setTabView(project, tab, id),
    }));
    Studio.overlay.menu({ x: event.clientX, y: event.clientY }, [
      ...views,
      { label: "File details…", icon: "info", onSelect: () => openFileInfo(project, tab) },
      { label: "Reveal in explorer", icon: "folder", onSelect: () => openBreadcrumbPath(project, tab.path) },
      "separator",
      { label: "Find in file", icon: "search", disabled: !tab.editor, onSelect: () => tab.editor && tab.editor.openFind() },
      { label: "Go to line", icon: "file", disabled: !tab.editor, onSelect: () => tab.editor && tab.editor.goToLineDialog() },
      "separator",
      { label: "Reopen closed tab", icon: "undo", disabled: !(project.closed || []).length, onSelect: () => reopenClosedTab(project) },
      { label: "Close", icon: "x", onSelect: () => closeTab(project, tab.path) },
      { label: "Close others", icon: "x", onSelect: () => closeOtherTabs(project, tab.path) },
      { label: "Close all", icon: "x", onSelect: () => closeAllTabs(project) },
      "separator",
      { label: "Copy path", icon: "copy", onSelect: () => Studio.copy(tab.path) },
      { label: "Pin to agent context", icon: "pin", onSelect: () => addContextPath(project, tab.path) },
      { label: "Add selection to context", icon: "edit", disabled: !tab.editor,
        onSelect: () => addSelectionContext(project, tab) },
      { label: "Add symbol at cursor", icon: "search", disabled: !tab.editor,
        onSelect: () => addSymbolContext(project, tab) },
      { label: "Add problems in this file", icon: "alert",
        onSelect: () => addContextItem(project, { type: "diagnostics", path: tab.path }) },
      { label: "Add this file's diff", icon: "edit",
        onSelect: () => addContextItem(project, { type: "diff", path: tab.path }) },
      { label: "Reload from disk", icon: "refresh", disabled: tab.dirty, onSelect: () => reloadOpenFile(project, tab.path) },
    ], { label: `Actions for ${tab.path}` });
  }

  const VIEW_LABELS = { render: "Rendered" };

  function viewLabel(tab, id) {
    if (id === "code") return "Code";
    if (id === "hex") return "Hex";
    if (id === "render" && tab.render === "document") {
      const format = tab.document && tab.document.format;
      return format ? String(format).toUpperCase() : "Document";
    }
    return {
      image: "Image", svg: "Preview", markdown: "Rendered", mermaid: "Diagram", table: "Table",
    }[tab.render] || VIEW_LABELS.render;
  }

  function viewIds(tab) {
    const ids = tab.kind === "text" ? ["code"] : [];
    if (tab.render && (tab.kind === "text" || tab.render === "image"
        || tab.render === "svg" || tab.render === "document")) ids.push("render");
    ids.push("hex");
    return ids;
  }

  function openBreadcrumbPath(project, path) {
    if (!project) return;
    showExplorer("files");
    if (!path) {
      renderTree(project);
      const root = $("ide-tree");
      if (root) root.scrollTop = 0;
      paintTreeWindow(project, true);
      return;
    }
    revealPath(project, path);
  }

  function renderBreadcrumbs(project, tab) {
    const root = $("ide-breadcrumbs");
    if (!root) return;
    if (!project || !tab) {
      root.classList.add("hidden");
      root.dataset.signature = "";
      Studio.clear(root);
      return;
    }
    root.classList.remove("hidden");
    const workspace = projectName(project.id);
    const signature = `${project.id}\u0000${workspace}\u0000${tab.path}`;
    if (root.dataset.signature === signature) return;
    root.dataset.signature = signature;
    Studio.ui.render(root);
    root.append(h("button", {
      class: "ide-crumb ide-crumb-root", type: "button",
      title: `Reveal ${workspace} in the explorer`,
      onclick: () => openBreadcrumbPath(project, ""),
    }, icon("folder", "small"), h("span", { class: "truncate", text: workspace })));
    const parts = String(tab.path || "").split("/").filter(Boolean);
    let prefix = "";
    parts.forEach((part, index) => {
      prefix = prefix ? `${prefix}/${part}` : part;
      root.append(h("span", { class: "ide-crumb-sep", "aria-hidden": "true", text: "/" }));
      if (index === parts.length - 1) {
        root.append(h("span", { class: "ide-crumb current", title: tab.path },
          icon("file", "small"), h("span", { class: "truncate", text: part })));
      } else {
        root.append(h("button", {
          class: "ide-crumb", type: "button", title: `Reveal ${prefix} in the explorer`,
          onclick: () => openBreadcrumbPath(project, prefix),
        }, h("span", { class: "truncate", text: part })));
      }
    });
    root.append(h("span", { class: "grow" }), h("div", { class: "ide-breadcrumb-actions" },
      Studio.ui.iconButton("copy", "Copy file path", () => Studio.copy(tab.path), { small: true }),
      Studio.ui.iconButton("more", "File actions", event => {
        const box = event.currentTarget.getBoundingClientRect();
        tabMenu({ preventDefault() {}, clientX: box.left, clientY: box.bottom + 4 }, project, tab);
      }, { small: true })));
  }

  function openTabsMenu(anchor, project) {
    if (!project) return;
    const items = [];
    if (project.open.length) {
      items.push({ heading: `${project.open.length} open file${project.open.length === 1 ? "" : "s"}` });
      for (const tab of project.open) {
        const active = tab.path === project.activePath;
        items.push({
          label: `${active ? "● " : ""}${tab.path.split("/").pop()}${tab.dirty ? " •" : ""}`,
          icon: tab.kind === "text" ? "file" : "eye",
          hint: active ? "Active" : tab.path,
          onSelect: () => activateTab(project, tab.path),
        });
      }
    } else items.push({ heading: "No open files" });
    items.push("separator", {
      label: "Reopen closed tab", icon: "undo", hint: "Ctrl+Shift+T",
      disabled: !(project.closed || []).length, onSelect: () => reopenClosedTab(project),
    }, {
      label: "Save all changed files", icon: "check",
      disabled: !project.open.some(tab => tab.dirty), onSelect: () => saveAllDirty(project),
    }, {
      label: "Close active tab", icon: "x", hint: "Ctrl+W",
      disabled: !activeTab(project), onSelect: () => { const tab = activeTab(project); if (tab) closeTab(project, tab.path); },
    });
    Studio.overlay.menu(anchor, items, { label: "Open files", align: "end" });
  }

  function renderViewBar(project) {
    const root = $("ide-view-bar");
    const bar = $("ide-file-bar");
    const tab = activeTab(project);
    renderBreadcrumbs(project, tab);
    if (!tab) {
      if (bar) bar.classList.add("hidden");
      root.classList.add("hidden");
      Studio.clear(root);
      return;
    }
    if (bar) bar.classList.remove("hidden");
    root.classList.remove("hidden");
    Studio.ui.render(root);
    const group = h("div", { class: "ide-view-tabs", role: "group", "aria-label": "File view" });
    for (const id of viewIds(tab)) {
      group.append(h("button", {
        class: `ide-view-button${tab.view === id ? " active" : ""}`,
        type: "button", "aria-pressed": String(tab.view === id),
        onclick: () => setTabView(project, tab, id),
      }, viewLabel(tab, id)));
    }
    const details = [tab.mime || tab.language || "file", format.bytes(tab.bytes)];
    if (tab.dimensions) details.push(`${tab.dimensions.width}×${tab.dimensions.height}`);
    else if (tab.kind === "text" && tab.totalLines) details.push(`${tab.totalLines} lines`);
    root.append(group, h("span", { class: "spacer" }),
      h("button", {
        class: "ide-view-meta", type: "button", title: "File details and metadata",
        onclick: () => openFileInfo(project, tab),
      }, icon("info", "small"), h("span", { class: "truncate", text: details.filter(Boolean).join(" · ") })),
      Studio.ui.iconButton("menu", `Open files (${project.open.length})`, event => openTabsMenu(event.currentTarget, project), { small: true }));
  }

  function setTabView(project, tab, view) {
    if (!tab || tab.view === view) return;
    tab.view = view;
    renderViewBar(project);
    mountEditor(project);
  }

  function parseDelimited(text, delimiter) {
    const rows = [];
    let row = [];
    let field = "";
    let quoted = false;
    const source = String(text || "");
    for (let index = 0; index < source.length; index += 1) {
      const character = source[index];
      if (quoted) {
        if (character === '"' && source[index + 1] === '"') { field += '"'; index += 1; }
        else if (character === '"') quoted = false;
        else field += character;
      } else if (character === '"') quoted = true;
      else if (character === delimiter) { row.push(field); field = ""; }
      else if (character === "\n") { row.push(field); rows.push(row); row = []; field = ""; if (rows.length >= 200) break; }
      else if (character !== "\r") field += character;
    }
    if (field || row.length) { row.push(field); rows.push(row); }
    return rows;
  }

  function tablePreview(project, tab) {
    const rows = parseDelimited(tab.content, tab.path.endsWith(".tsv") ? "\t" : ",");
    if (!rows.length) return h("p", { class: "help", text: "This table is empty." });
    const width = Math.min(40, Math.max(...rows.map(row => row.length)));
    const table = h("table", { class: "ide-csv" });
    table.append(h("thead", {}, h("tr", {}, rows[0].slice(0, width).map(cell => h("th", { text: cell })))));
    const body = h("tbody", {});
    for (const row of rows.slice(1, 201)) {
      body.append(h("tr", {}, row.slice(0, width).map(cell => h("td", { text: cell }))));
    }
    table.append(body);
    return h("div", { class: "ide-table-wrap" }, table,
      rows.length > 201 ? h("p", { class: "help", text: `Showing the first 200 rows of ${rows.length}.` }) : null);
  }

  function previewMeta(tab) {
    const rows = [
      ["Type", tab.mime || tab.language || "unknown"],
      ["Size", format.bytes(tab.bytes)],
      ["Modified", tab.modified || "unknown"],
    ];
    if (tab.dimensions) rows.push(["Dimensions", `${tab.dimensions.width} × ${tab.dimensions.height}`]);
    if (tab.kind === "text" && tab.totalLines) rows.push(["Lines", String(tab.totalLines)]);
    if (tab.kind === "text") rows.push(["Encoding", "UTF-8"]);
    if (tab.render === "document" && tab.document) {
      rows.push(["Format", Studio.documents
        ? Studio.documents.formatLabel(tab.document.format) : String(tab.document.format || "Document").toUpperCase()]);
      if (tab.document.pages) rows.push(["Pages", String(tab.document.pages)]);
      if (tab.document.slide_count) rows.push(["Slides", String(tab.document.slide_count)]);
      if (tab.document.kind === "spreadsheet") {
        const count = (tab.document.blocks || []).filter(block => block.type === "sheet").length;
        rows.push(["Sheets", String(count)]);
      }
      rows.push(["Document editing", tab.document.editable
        ? "Mark an area to edit with AI" : "Read-only preview"]);
    }
    if (tab.render) rows.push(["Viewer", viewLabel(tab, "render")]);
    return Studio.ui.kv(rows);
  }

  function mermaidEditRequest(project, tab, selection, instruction) {
    const model = editModelFor(project);
    if (!model) throw new Error("Choose a model in the toolbar before editing a diagram.");
    return {
      url: "/api/documents/edit",
      body: {
        kind: "mermaid", model, name: tab.path, instruction,
        selection: Studio.documents.cleanSelection(selection),
        source: { name: tab.path, text: tab.content || "" },
      },
    };
  }

  async function applyTabMermaid(project, tab, draft) {
    const content = Studio.editor.encodeEol(draft.source || "", "\n");
    const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/file`, {
      method: "PUT",
      body: { path: tab.path, content, version: tab.version },
    });
    tab.content = content;
    tab.version = result.version;
    tab.bytes = result.bytes || tab.bytes;
    tab.modified = result.modified || tab.modified;
    tab.dirty = false;
    tab.stale = false;
    tab.partial = false;
    tab.readonly = false;
    tab.mermaidViewerSource = content;
    if (tab.editor) {
      tab.editor.setValue(content, { keepScroll: true });
      tab.editor.setReadOnly(false);
    }
    const view = activeWorkspaceView(project);
    if (view) {
      renderTabs(view);
      renderViewBar(view);
      renderNotice(view);
      updateWorkspaceState();
    }
    if (draft.changed !== false) Studio.toast(`Saved ${tab.path}`, "success");
  }

  function mermaidViewerFor(project, tab) {
    if (!Studio.documents) return null;
    const source = tab.content || "";
    const editable = !tab.readonly && !tab.partial && !tab.tooLarge;
    if (!tab.mermaidViewer) {
      tab.mermaidViewer = Studio.documents.create({
        kind: "mermaid", source, name: tab.path, editable,
        request: (selection, instruction) => mermaidEditRequest(project, tab, selection, instruction),
        onApply: draft => applyTabMermaid(project, tab, draft),
      });
      tab.mermaidViewerSource = source;
      tab.mermaidViewerEditable = editable;
      return tab.mermaidViewer.element;
    }
    if (tab.mermaidViewerSource !== source || tab.mermaidViewerEditable !== editable) {
      tab.mermaidViewer.update({ kind: "mermaid", source, name: tab.path, editable });
      tab.mermaidViewerSource = source;
      tab.mermaidViewerEditable = editable;
    }
    return tab.mermaidViewer.element;
  }

  function documentEditRequest(project, tab, selection, instruction) {
    const model = editModelFor(project);
    if (!model) throw new Error("Choose a model in the toolbar before editing a document.");
    return {
      url: "/api/documents/edit",
      body: {
        kind: "document", model, name: tab.path, instruction,
        selection: Studio.documents.cleanSelection(selection),
        source: { workspace_id: project.id, path: tab.path },
      },
    };
  }

  async function applyTabDocument(project, tab, draft) {
    const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/document`, {
      method: "PUT",
      body: { path: tab.path, data_url: draft.data_url, expected_version: tab.version },
    });
    const preview = result && result.preview ? result.preview : {};
    tab.document = preview.document || draft.document;
    tab.version = preview.version || "";
    tab.bytes = preview.bytes || tab.bytes;
    tab.modified = preview.modified || tab.modified;
    tab.mime = preview.mime || tab.mime;
    tab.documentViewerModel = tab.document;
    tab.documentViewerVersion = tab.version;
    tab.partial = Boolean(preview.truncated);
    tab.tooLarge = false;
    tab.dirty = false;
    tab.stale = false;
    const view = activeWorkspaceView(project);
    if (view) {
      renderTabs(view);
      renderViewBar(view);
      renderNotice(view);
      updateWorkspaceState();
    }
    if (draft.changed !== false) Studio.toast(`Saved ${tab.path}`, "success");
  }

  function documentViewerFor(project, tab) {
    if (!Studio.documents || !tab.document) return null;
    const name = tab.path;
    const editable = Boolean(tab.document.editable) && !tab.partial && !tab.tooLarge;
    if (!tab.documentViewer) {
      tab.documentViewer = Studio.documents.create({
        kind: "document", model: tab.document, name, editable,
        request: (selection, instruction) => documentEditRequest(project, tab, selection, instruction),
        onApply: draft => applyTabDocument(project, tab, draft),
      });
      tab.documentViewerModel = tab.document;
      tab.documentViewerVersion = tab.version;
      tab.documentViewerEditable = editable;
      return tab.documentViewer.element;
    }
    if (tab.documentViewerModel !== tab.document || tab.documentViewerVersion !== tab.version
        || tab.documentViewerEditable !== editable) {
      tab.documentViewer.update({ kind: "document", model: tab.document, name, editable });
      tab.documentViewerModel = tab.document;
      tab.documentViewerVersion = tab.version;
      tab.documentViewerEditable = editable;
    }
    return tab.documentViewer.element;
  }

  function renderPreview(project, tab) {
    const body = h("div", { class: "ide-preview-body" });
    if (tab.render === "image") {
      const dataUrl = tab.preview && tab.preview.data_url;
      body.append(dataUrl
        ? h("div", { class: "ide-image-frame" }, h("img", { src: dataUrl, alt: tab.path, loading: "lazy" }))
        : h("p", { class: "help", text: "This image is too large to preview inline. Use Hex to inspect its header." }));
    } else if (tab.render === "svg") {
      const source = !tab.partial && !tab.tooLarge && tab.content
        ? `data:image/svg+xml;charset=utf-8,${encodeURIComponent(tab.content)}`
        : tab.preview && tab.preview.data_url;
      body.append(source
        ? h("div", { class: "ide-image-frame" }, h("img", { src: source, alt: tab.path }))
        : h("p", { class: "help", text: "No SVG source available." }));
    } else if (tab.render === "markdown") {
      const rendered = h("div", { class: "markdown ide-rendered" });
      Studio.markdown.into(rendered, tab.content);
      body.append(rendered);
    } else if (tab.render === "mermaid") {
      const viewer = mermaidViewerFor(project, tab);
      if (viewer) {
        body.append(viewer);
      } else {
        const holder = h("div", { class: "ide-rendered" });
        const svg = Studio.diagrams ? Studio.diagrams.render(tab.content) : null;
        if (svg) holder.append(h("div", { class: "diagram" }, svg));
        else holder.append(h("p", { class: "help", text: "This diagram could not be rendered. Use Code to fix the Mermaid syntax." }),
          syntaxPre(tab.content, "mermaid"));
        body.append(holder);
      }
    } else if (tab.render === "document") {
      const viewer = documentViewerFor(project, tab);
      body.append(viewer || h("p", { class: "help",
        text: tab.document ? "The document viewer is not available." : "No document preview is available for this file." }));
    } else if (tab.render === "table") {
      body.append(tablePreview(project, tab));
    } else {
      body.append(h("p", { class: "help", text: "No rendered view for this file; switch to Code." }));
    }
    return body;
  }

  function mountPreview(project, tab, host) {
    if (tab.view !== "hex" && tab.render === "document" && Studio.documents && tab.document) {
      const viewer = documentViewerFor(project, tab);
      if (viewer) {
        host.replaceChildren(viewer);
        return;
      }
    }
    if (tab.view === "render" && tab.render === "mermaid" && Studio.documents) {
      const viewer = mermaidViewerFor(project, tab);
      if (viewer) {
        host.replaceChildren(viewer);
        return;
      }
    }
    const preview = h("div", { class: "ide-preview" });
    if (tab.view === "hex") {
      const note = tab.hexBytes && tab.bytes > tab.hexBytes
        ? `First ${format.bytes(tab.hexBytes)} of ${format.bytes(tab.bytes)}.` : "";
      preview.append(h("pre", { class: "ide-hex", text: tab.hex || "No bytes available." }),
        note ? h("p", { class: "help", text: note }) : null,
        previewMeta(tab));
    } else {
      preview.append(renderPreview(project, tab), previewMeta(tab));
    }
    host.replaceChildren(preview);
  }

  function openFileInfo(project, tab) {
    const view = Studio.overlay.modal({ key: `ide-file-info:${tab.path}`, title: tab.path, subtitle: "File metadata", wide: false });
    if (view.reused) return;
    const rows = [
      ["Path", tab.path], ["Kind", tab.kind], ["Type", tab.mime || "unknown"],
      ["Language", tab.language || "unknown"], ["Size", format.bytes(tab.bytes)],
      ["Modified", tab.modified || "unknown"],
    ];
    if (tab.dimensions) rows.push(["Dimensions", `${tab.dimensions.width} × ${tab.dimensions.height}`]);
    if (tab.kind === "text") rows.push(["Lines", String(tab.totalLines || "unknown")]);
    if (tab.render) rows.push(["Rendered as", viewLabel(tab, "render")]);
    if (tab.render === "document" && tab.document) {
      rows.push(["Format", Studio.documents
        ? Studio.documents.formatLabel(tab.document.format) : String(tab.document.format || "document")]);
      rows.push(["Document editing", tab.document.editable ? "Yes (mark an area and describe changes)" : "No (read-only)"]);
      if (tab.document.pages) rows.push(["Pages", String(tab.document.pages)]);
      if (tab.document.slide_count) rows.push(["Slides", String(tab.document.slide_count)]);
    }
    rows.push(["Editable", tab.readonly ? "No (read-only preview)" : "Yes"]);
    view.body.append(Studio.ui.kv(rows));
    view.footer.append(Studio.ui.button("Copy path", { small: true, onclick: () => Studio.copy(tab.path) }));
  }

  function mountEditor(project) {
    if (!isActive(project)) return;
    const host = $("ide-editor-host");
    const tab = activeTab(project);
    renderViewBar(project);
    renderOutline(project);
    if (!tab) {
      editorHostTab = null;
      Studio.ui.render(host, Studio.ui.empty({
        compact: true, icon: "file", title: "Open a file",
        text: "Pick a file from the explorer, press Ctrl+P, or ask the agent to create one.",
        actions: [
          Studio.ui.button("Quick open", { small: true, kind: "primary", onclick: openQuickOpen }),
          Studio.ui.button("New file", { small: true, onclick: () => newFile(project, "") }),
          Studio.ui.button("New conversation", { small: true, onclick: () => newSession(project) }),
        ],
      }));
      renderNotice(project);
      updateWorkspaceState();
      void refreshEditorReview(project);
      return;
    }
    if (tab.kind !== "text" || tab.view !== "code") {
      mountPreview(project, tab, host);
      editorHostTab = null;
      renderNotice(project);
      updateWorkspaceState();
      void refreshEditorReview(project);
      return;
    }
    if (tab.editor) {
      tab.editor.attach(host);
      applyEditorFont(tab.editor);
    } else {
      const created = Studio.editor.create(host, {
        value: tab.content,
        language: tab.language || "",
        path: tab.path,
        eol: tab.eol,
        readOnly: tab.readonly,
        label: tab.path,
        onLanguage(value) { tab.language = value; },
        onChange(value) {
          tab.content = value;
          const view = activeWorkspaceView(project);
          if (tab.diagnostics && !tab.diagnosticsStale) {
            tab.diagnosticsStale = true;
            updateDiagnosticsBadge(project);
          }
          if (!tab.dirty) {
            tab.dirty = true;
            renderTabs(view || project);
            renderProjects();
            updateWorkspaceState();
          }
          scheduleOutline(view || project);
        },
        onSave: saveActive,
        onCursor(line, column) {
          const view = activeWorkspaceView(project);
          if (view && activeTab(view) === tab) {
            const status = $("ide-status-position");
            const next = `Ln ${line}, Col ${column}`;
            if (status.textContent !== next) status.textContent = next;
            markOutlineLine(line);
          }
        },
      });
      tab.editor = created;
      applyEditorFont(created);
      if (tab.partial) created.setReadOnly(true);
    }
    editorHostTab = tab;
    markOutlineCursor(tab);
    renderNotice(project);
    updateWorkspaceState();
    void refreshEditorReview(project);
    if ((!tab.diagnostics || tab.diagnosticsStale) && !tab.dirty) {
      void refreshFileDiagnostics(project, tab.path);
    }
  }

  let editorHostTab = null;

  function renderNotice(project) {
    const notice = $("ide-file-notice");
    const tab = activeTab(project);
    if (!tab || (!tab.partial && !tab.stale)) {
      notice.classList.add("hidden");
      Studio.clear(notice);
      return;
    }
    notice.classList.remove("hidden");
    Studio.ui.render(notice);
    if (tab.partial) {
      notice.append(
        icon("info", "small"),
        h("span", { class: "grow", text: tab.tooLarge
          ? "This file is larger than the editor limit; showing its first bytes read-only. Use Hex for the raw content."
          : `Large file: lines ${tab.loadedLines} of ${tab.totalLines || "?"}. Opened read-only to keep the editor responsive.` }),
        tab.tooLarge ? null : Studio.ui.button("Load full file", { small: true, onclick: () => loadFullFile(project, tab) }));
    }
    if (tab.stale) {
      notice.append(
        icon("alert", "small"),
        h("span", { class: "grow", text: "This file changed on disk or was edited by the agent; your buffer was kept." }),
        Studio.ui.button("Reload", { small: true, onclick: () => reloadOpenFile(project, tab.path) }));
    }
  }

  async function loadFullFile(project, tab) {
    if (tab.kind !== "text") return;
    if (tab.tooLarge) {
      Studio.toast("This file is larger than the editor limit; keep using the preview or open it outside Studio.", "info");
      return;
    }
    if (tab.bytes > MAX_SAFE_EDIT_BYTES) {
      const load = await Studio.confirm({
        title: "Open a very large file for editing?",
        message: `${tab.path} is ${format.bytes(tab.bytes)}. Editing files this large can make the browser sluggish; a preview is usually better.`,
        confirmLabel: "Load and edit", cancelLabel: "Keep preview",
      });
      if (!load) return;
    }
    try {
      const token = (tab.loadToken || 0) + 1;
      tab.loadToken = token;
      const data = await api(fileUrl(project.id, tab.path));
      if (tab.loadToken !== token || !project.open.includes(tab)) return;
      tab.content = Studio.editor.encodeEol(data.content, "\n");
      tab.version = data.version;
      tab.language = data.language;
      tab.modified = data.modified || tab.modified;
      tab.eol = Studio.editor.detectEol(data.content);
      tab.partial = false;
      tab.readonly = false;
      tab.totalLines = data.total_lines;
      tab.loadedLines = data.end_line;
      if (tab.editor) {
        tab.editor.setReadOnly(false);
        tab.editor.setValue(tab.content);
        tab.editor.setLanguage(tab.language);
        tab.editor.setEol(tab.eol);
      }
      if (isActive(project)) {
        if (tab.view !== "code") mountEditor(project);
        renderNotice(project);
        updateWorkspaceState();
        renderOutline(project);
      }
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function openFile(path, line, target) {
    const project = target || activeProject();
    if (!project || !project.id) return;
    const existing = project.open.find(tab => tab.path === path);
    if (existing) {
      rememberRecent(project, path);
      const switched = Boolean(line && existing.kind === "text" && existing.view !== "code");
      if (switched) existing.view = "code";
      const view = activeWorkspaceView(project);
      if (view) {
        activateTab(view, path);
        if (switched) { renderViewBar(view); mountEditor(view); }
        if (line && existing.editor) existing.editor.gotoLine(line);
      } else {
        project.activePath = path;
        rememberProject(project);
      }
      void refreshFileDiagnostics(project, path);
      return;
    }
    try {
      const data = await api(previewUrl(project.id, path, { start: 0, limit: PREVIEW_LINES }));
      if (!viewAlive(project)) return;
      // A second click may have opened the file while this request was in
      // flight; reuse that tab instead of creating a duplicate.
      const view = activeWorkspaceView(project);
      if (project.open.some(tab => tab.path === data.path)) {
        if (view) activateTab(view, data.path);
        return;
      }
      const tab = makeTab(data);
      if (line && tab.kind === "text" && tab.view !== "code") tab.view = "code";
      project.open.push(tab);
      project.activePath = tab.path;
      rememberRecent(project, tab.path);
      rememberProject(project);
      if (!view) return;
      renderTabs(view);
      revealPath(view, tab.path);
      mountEditor(view);
      if (line && tab.editor) tab.editor.gotoLine(line);
      updateWorkspaceState();
      renderProjects();
      void refreshFileDiagnostics(project, tab.path);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function activateTab(project, path) {
    if (!project || project.activePath === path || !isActive(project)) return;
    project.activePath = path;
    rememberRecent(project, path);
    rememberProject(project);
    renderTabs(project);
    paintTreeWindow(project, true);
    revealActiveInExplorer(project, path);
    mountEditor(project);
    updateWorkspaceState();
    refreshContextPreview(project);
    const tab = activeTab(project);
    if (tab && (!tab.diagnostics || tab.diagnosticsStale) && !tab.dirty) {
      void refreshFileDiagnostics(project, tab.path);
    }
  }

  function destroyEditor(tab) {
    if (tab.editor) {
      tab.editor.destroy();
      tab.editor = null;
    }
    if (editorHostTab === tab) editorHostTab = null;
  }

  async function closeTab(project, path, options = {}) {
    const tab = project.open.find(item => item.path === path);
    if (!tab) return;
    if (tab.dirty && !options.force) {
      const discard = await Studio.confirm({
        title: "Discard unsaved changes?",
        message: `${path} has unsaved edits. Closing the tab drops them.`,
        confirmLabel: "Discard", danger: true,
      });
      if (!discard) return;
    }
    if (!options.force) {
      project.closed = [path, ...(project.closed || []).filter(item => item !== path)].slice(0, 20);
    }
    destroyEditor(tab);
    project.open = project.open.filter(item => item.path !== path);
    if (project.activePath === path) {
      project.activePath = project.open.length ? project.open[project.open.length - 1].path : "";
    }
    rememberProject(project);
    const view = activeWorkspaceView(project);
    if (view) {
      renderTabs(view);
      paintTreeWindow(view, true);
      mountEditor(view);
      updateWorkspaceState();
    }
    renderProjects();
  }

  async function closeOtherTabs(project, keep) {
    for (const tab of [...project.open]) if (tab.path !== keep) await closeTab(project, tab.path);
  }

  function reopenClosedTab(project) {
    const path = project && project.closed && project.closed.length ? project.closed.shift() : "";
    if (!path) {
      Studio.toast("No closed tab to reopen.", "info");
      return;
    }
    openFile(path, 0, project);
  }

  function stepTab(project, delta) {
    if (!project || project.open.length < 2) return;
    const index = project.open.findIndex(tab => tab.path === project.activePath);
    if (index < 0) return;
    activateTab(project, project.open[(index + delta + project.open.length) % project.open.length].path);
  }

  async function closeAllTabs(project) {
    for (const tab of [...project.open]) await closeTab(project, tab.path);
  }

  async function reloadOpenFile(project, path, options = {}) {
    const tab = project.open.find(item => item.path === path);
    if (!tab) return;
    if (tab.dirty && !options.confirmed) {
      const discard = await Studio.confirm({
        title: "Discard unsaved changes?",
        message: `${path} changed on disk. Reloading replaces your unsaved edits.`,
        confirmLabel: "Discard and reload", danger: true,
      });
      if (!discard) return;
    }
    // Edits during a run can emit several file_changed events; only the newest
    // reload may write the buffer and the version back into the tab.
    const token = (tab.loadToken || 0) + 1;
    tab.loadToken = token;
    const startedDirty = Boolean(tab.dirty);
    try {
      const data = tab.kind === "text" && !tab.partial && tab.view !== "hex"
        ? await api(fileUrl(project.id, path))
        : await api(previewUrl(project.id, path, { start: 0, limit: PREVIEW_LINES }));
      if (tab.loadToken !== token || !project.open.includes(tab)) return;
      const ui = activeWorkspaceView(project);
      if (!startedDirty && tab.dirty) {
        // The reader typed while this background reload was in flight; keep the
        // newer buffer and tell them the file changed under it.
        tab.stale = true;
        if (ui) {
          renderTabs(ui);
          renderNotice(ui);
          Studio.toast(`${path} changed on disk; your unsaved copy was kept.`, "info");
        }
        return;
      }
      tab.bytes = data.bytes || 0;
      tab.mime = data.mime || tab.mime;
      tab.modified = data.modified || tab.modified;
      tab.hex = data.hex || "";
      tab.hexBytes = data.hex_bytes || 0;
      tab.dimensions = data.dimensions || null;
      tab.preview = data.data_url || data.dimensions
        ? { data_url: data.data_url || "", dimensions: data.dimensions || null } : null;
      tab.language = data.language || tab.language;
      tab.render = data.render || tab.render;
      if (data.document) tab.document = data.document;
      if (data.version && tab.kind !== "text") tab.version = data.version;
      if (tab.kind === "text") {
        tab.content = Studio.editor.encodeEol(data.content || "", "\n");
        tab.version = data.version || "";
        tab.eol = Studio.editor.detectEol(data.content || "");
        tab.partial = Boolean(data.truncated);
        tab.readonly = Boolean(data.truncated) || data.editable === false;
        tab.tooLarge = data.editable === false;
        tab.totalLines = data.total_lines || 0;
        tab.loadedLines = data.end_line || 0;
        if (tab.editor) {
          tab.editor.setReadOnly(tab.readonly);
          tab.editor.setValue(tab.content, { keepScroll: true });
          tab.editor.setLanguage(tab.language);
          tab.editor.setEol(tab.eol);
        }
      }
      tab.dirty = false;
      tab.stale = false;
      if (ui) {
        if (tab.kind !== "text" || tab.view !== "code" || !tab.editor) mountEditor(ui);
        renderTabs(ui);
        renderViewBar(ui);
        renderNotice(ui);
        renderOutline(ui);
        updateWorkspaceState();
        if (path === ui.activePath) {
          refreshContextPreview(ui);
          void refreshEditorReview(project);
        }
      }
      void refreshFileDiagnostics(project, path, { force: true });
    } catch (error) {
      if (error.status === 404) {
        closeTab(project, path, { force: true });
        return;
      }
      Studio.toast(error.message, "error");
    }
  }

  async function applyAgentFileChange(project, event) {
    const path = String(event.path || "");
    if (!path) return;
    if (project.session) {
      const previous = project.session.changes && project.session.changes[path]
        ? project.session.changes[path] : {};
      project.session.changes = project.session.changes || {};
      project.session.changes[path] = {
        ...previous,
        path,
        added: Number(event.added) || 0,
        removed: Number(event.removed) || 0,
        diff: typeof event.diff === "string" ? event.diff : "",
        truncated: Boolean(event.truncated),
        tracked: event.tracked !== false,
        line: Number(event.line) || 0,
        deleted: Boolean(event.deleted),
        existed: event.existed === undefined ? previous.existed !== false : Boolean(event.existed),
        reverted: false,
        accepted: false,
        accepted_hunks: [],
      };
      resetReviewState(project, { keepExpanded: true });
    }
    if (isActive(project)) {
      scheduleChangeViews(project, { editor: false });
    }
    const tab = project.open.find(item => item.path === path);
    if (tab) {
      if (!tab.dirty) {
        await reloadOpenFile(project, path);
      } else if (!tab.stale) {
        tab.stale = true;
        if (tab.editor && tab.editor.clearReview) tab.editor.clearReview();
        const ui = activeWorkspaceView(project);
        if (ui) {
          renderTabs(ui);
          renderNotice(ui);
          Studio.toast(`${path} changed by the agent; your unsaved copy was kept.`, "info");
        }
      }
    }
    if (!state.followAgent || !state.viewActive || !isActive(project) || event.deleted) return;
    // A reconnecting feed replays old events; following those would open a pile
    // of files the agent touched minutes ago.  Only live changes move the editor.
    const epoch = Number(event.at_epoch);
    const at = Number.isFinite(epoch) && epoch > 0 ? epoch * 1000 : Date.parse(event.at || "");
    if (Number.isFinite(at) && Date.now() - at > FOLLOW_FRESH_MS) return;
    const current = project.open.find(item => item.path === path);
    if (current && current.dirty) return;
    const focused = typeof document !== "undefined" ? document.activeElement : null;
    await openFile(path, Number(event.line) || 0, project);
    if (isActive(project)) await revealPath(project, path);
    if (focused && focused !== document.body && focused.isConnected
        && typeof focused.focus === "function") {
      focused.focus({ preventScroll: true });
    }
    if (isActive(project)) setStatus(project, `Following the agent in ${path}.`);
  }

  function toolFollowTarget(entry) {
    if (!entry || entry.ok === false) return null;
    const input = entry.input && typeof entry.input === "object" ? entry.input : {};
    const output = entry.output && typeof entry.output === "object" ? entry.output : {};
    if (entry.tool === "file.read") {
      const path = String(output.path || input.path || "");
      if (!path) return null;
      return { path, line: Number(output.start_line) || Number(input.start_line) || 0 };
    }
    if (entry.tool === "go_to_definition" && output.found) {
      const path = String(output.path || input.path || "");
      if (!path) return null;
      return { path, line: Number(output.line) || 0 };
    }
    return null;
  }

  async function followAgentToolResult(project, entry, event) {
    if (!state.followAgent || !state.viewActive || !isActive(project)) return;
    const target = toolFollowTarget(entry);
    if (!target) return;
    const epoch = Number(event && event.at_epoch);
    const at = Number.isFinite(epoch) && epoch > 0 ? epoch * 1000
      : Date.parse((event && event.at) || "");
    if (Number.isFinite(at) && Date.now() - at > FOLLOW_FRESH_MS) return;
    const tab = project.open.find(item => item.path === target.path);
    if (tab && tab.dirty) return;
    const focused = typeof document !== "undefined" ? document.activeElement : null;
    await openFile(target.path, target.line, project);
    if (isActive(project)) await revealPath(project, target.path);
    if (focused && focused !== document.body && focused.isConnected
        && typeof focused.focus === "function") {
      focused.focus({ preventScroll: true });
    }
    if (isActive(project)) setStatus(project, `Following the agent in ${target.path}.`);
  }

  async function saveTab(project, tab) {
    if (!project.id || tab.kind !== "text" || tab.readonly || tab.partial) return null;
    if (tab.saving) return null;
    tab.saving = true;
    const sent = Studio.editor.encodeEol(tab.content, tab.eol || "\n");
    try {
      const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/file`, {
        method: "PUT",
        body: { path: tab.path, content: sent, version: tab.version },
      });
      tab.version = result.version;
      tab.bytes = result.bytes;
      tab.modified = result.modified || tab.modified;
      // Keystrokes typed while the request was in flight are newer than the
      // saved bytes and must keep the tab dirty.
      const current = Studio.editor.encodeEol(tab.content, tab.eol || "\n");
      if (current === sent) {
        tab.dirty = false;
        tab.stale = false;
      }
      const view = activeWorkspaceView(project);
      if (view && view.activePath === tab.path) {
        renderViewBar(view);
        refreshContextPreview(view);
      }
      void refreshFileDiagnostics(project, tab.path, { force: true });
      return result;
    } finally {
      tab.saving = false;
    }
  }

  async function saveAllDirty(project) {
    const dirty = project.open.filter(tab => tab.dirty && !tab.saving && !tab.readonly && !tab.partial);
    for (const tab of dirty) await saveTab(project, tab);
    const view = activeWorkspaceView(project);
    if (view) {
      renderTabs(view);
      renderProjects();
      updateWorkspaceState();
    }
    return dirty.length;
  }

  async function saveActive() {
    const project = activeProject();
    const tab = project && activeTab(project);
    if (!project || !tab || tab.readonly || tab.partial || $("ide-save").disabled) return;
    $("ide-save").disabled = true;
    try {
      await saveTab(project, tab);
      renderProjects();
      await refreshParentDirectory(project, tab.path);
      const view = activeWorkspaceView(project);
      if (view) {
        renderTabs(view);
        Studio.toast(`Saved ${tab.path}`, "success");
      }
    } catch (error) {
      if (error.status === 409) {
        const reload = await Studio.confirm({
          title: "File changed on disk", message: error.message,
          confirmLabel: "Reload from disk", cancelLabel: "Keep editing",
        });
        if (reload) await reloadOpenFile(project, tab.path, { confirmed: true });
      } else {
        Studio.toast(error.message, "error");
      }
    } finally {
      updateWorkspaceState();
    }
  }

  async function newFile(project, parent) {
    if (!project || !project.id) return;
    const prefix = parent ? `${parent}/` : "";
    const path = await Studio.prompt({
      title: parent ? `New file in ${parent}` : "New file", label: "File path",
      placeholder: `${prefix}src/module.py`, value: prefix, confirmLabel: "Create",
    });
    if (!path) return;
    try {
      const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/file`, {
        method: "PUT", body: { path, content: "", version: "" },
      });
      await refreshParentDirectory(project, result.path);
      await openFile(result.path, 0, project);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function newFolder(project, parent) {
    if (!project || !project.id) return;
    const path = await Studio.prompt({
      title: parent ? `New folder in ${parent}` : "New folder", label: "Folder path",
      placeholder: parent ? `${parent}/components` : "src/components", confirmLabel: "Create",
    });
    if (!path) return;
    try {
      await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/folder`, { body: { path } });
      await refreshTree(project, { deep: true });
      toastFor(project, `Created folder ${path}.`, "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function renameEntry(project, node) {
    const destination = await Studio.prompt({
      title: "Rename", label: "New path", value: node.path, confirmLabel: "Rename",
    });
    if (!destination || destination === node.path) return;
    try {
      const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/move`, {
        body: { from: node.path, to: destination },
      });
      remapOpenTabs(project, result.from, result.to);
      await refreshTree(project, { deep: true });
      if (isActive(project)) {
        renderTabs(project);
        mountEditor(project);
        updateWorkspaceState();
      }
      toastFor(project, `Renamed to ${result.to}.`, "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function deleteEntry(project, node) {
    const folder = node.type === "dir";
    const confirmed = await Studio.confirm({
      title: folder ? `Delete ${node.path}?` : `Delete ${node.path}?`,
      message: folder
        ? "The folder and every file inside it are deleted. This is not snapshotted."
        : "The file is deleted. This is not snapshotted; use agent revert for agent-made changes.",
      confirmLabel: folder ? "Delete folder" : "Delete file", danger: true,
    });
    if (!confirmed) return;
    try {
      if (folder) {
        await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/folder`
          + Studio.query({ path: node.path }), { method: "DELETE" });
      } else {
        await api(fileUrl(project.id, node.path), { method: "DELETE" });
      }
      for (const tab of [...project.open]) {
        if (tab.path === node.path || (folder && tab.path.startsWith(`${node.path}/`))) {
          await closeTab(project, tab.path, { force: true });
        }
      }
      await refreshTree(project, { deep: true });
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function remapOpenTabs(project, from, to) {
    let active = project.activePath;
    for (const tab of project.open) {
      if (tab.path === from) tab.path = to;
      else if (tab.path.startsWith(`${from}/`)) tab.path = `${to}${tab.path.slice(from.length)}`;
      if (active === tab.path || active === from) active = tab.path;
    }
    if (project.activePath === from || project.activePath.startsWith(`${from}/`)) {
      project.activePath = `${to}${project.activePath.slice(from.length)}`;
    } else project.activePath = active;
    rememberProject(project);
  }

  function downloadFile(project, path) {
    api(previewUrl(project.id, path)).then(data => {
      const name = path.split("/").pop();
      if (data.kind === "binary" || data.editable === false) {
        if (!data.data_url) {
          Studio.toast("This file is too large to download through the preview.", "info");
          return;
        }
        const link = h("a", { href: data.data_url, download: name });
        document.body.append(link);
        link.click();
        link.remove();
        return;
      }
      Studio.download(name, data.content || "", data.mime || "text/plain");
    }).catch(error => Studio.toast(error.message, "error"));
  }

  /* -- search and diagnostics ----------------------------------------------- */
  function diagnosableFile(path) {
    const name = String(path || "").toLowerCase();
    return name.endsWith(".py") || name.endsWith(".pyw") || name.endsWith(".json");
  }

  function problemParts(result) {
    const issues = result && Array.isArray(result.issues) ? result.issues : [];
    const errors = issues.filter(issue => issue.severity === "error").length;
    return { issues, errors, warnings: issues.length - errors };
  }

  function updateProblemsBadge(project, tab) {
    const button = $("ide-status-problems");
    const result = tab && tab.diagnostics;
    const { issues, errors, warnings } = problemParts(result);
    const show = Boolean(tab && issues.length);
    button.classList.toggle("hidden", !show);
    button.classList.toggle("danger", show && errors > 0);
    if (!show) {
      button.textContent = "";
      button.title = "Problems in the active file";
      button.setAttribute("aria-label", "Problems in the active file");
      return;
    }
    const parts = [];
    if (errors) parts.push(`${errors} error${errors === 1 ? "" : "s"}`);
    if (warnings) parts.push(`${warnings} warning${warnings === 1 ? "" : "s"}`);
    button.textContent = parts.join(" · ");
    const state = tab.diagnosticsStale ? " (stale; save to re-check)" : "";
    button.title = `${parts.join(", ")} in ${tab.path}${state}`;
    button.setAttribute("aria-label", `${parts.join(", ")} in ${tab.path}${state}. Open problems.`);
  }

  function updateDiagnosticsBadge(project) {
    const view = activeWorkspaceView(project);
    if (view) updateProblemsBadge(view, activeTab(view));
  }

  async function refreshFileDiagnostics(project, path, options = {}) {
    const tab = project && project.open.find(item => item.path === path);
    if (!tab || !diagnosableFile(path) || tab.kind !== "text" || tab.readonly || tab.partial
        || tab.dirty) {
      updateDiagnosticsBadge(project);
      return;
    }
    if (tab.diagnosticsPending) {
      if (!options.force) return;
      // A newer saved version supersedes any request still in flight.
      tab.diagnosticsToken += 1;
      tab.diagnosticsPending = false;
    }
    tab.diagnosticsPending = true;
    if (tab.diagnostics) {
      tab.diagnosticsStale = true;
      updateDiagnosticsBadge(project);
    }
    const token = ++tab.diagnosticsToken;
    try {
      const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/diagnostics`, {
        body: { path },
      });
      if (tab.diagnosticsToken !== token || !project.open.includes(tab)) return;
      tab.diagnostics = result;
      tab.diagnosticsStale = Boolean(tab.dirty);
    } catch (error) {
      if (tab.diagnosticsToken !== token) return;
      tab.diagnostics = { ok: false, issues: [], error: error.message };
      tab.diagnosticsStale = false;
    } finally {
      if (tab.diagnosticsToken === token) tab.diagnosticsPending = false;
      updateDiagnosticsBadge(project);
    }
  }

  function openFileProblems(project) {
    const tab = activeTab(project);
    if (!project || !tab) {
      Studio.toast("Open a file first.", "info");
      return;
    }
    const handle = Studio.overlay.modal({
      key: `ide-file-problems:${project.id}:${tab.path}`, title: "Problems",
      subtitle: tab.path, narrow: false,
    });
    if (handle.reused) return;
    const body = Studio.ui.render(handle.body);
    const check = () => {
      if (tab.dirty) {
        Studio.toast("Save the file first to re-check it.", "info");
        return;
      }
      handle.close();
      void refreshFileDiagnostics(project, tab.path, { force: true }).then(() => {
        if (isActive(project) && project.activePath === tab.path) openFileProblems(project);
      });
    };
    const result = tab.diagnostics;
    if (!result) {
      body.append(Studio.ui.callout("info",
        h("span", { text: "Diagnostics have not run for this file yet." })),
      h("div", { class: "row wrap" },
        Studio.ui.button("Check now", { small: true, kind: "primary", onclick: check })));
      return;
    }
    if (result.error) {
      body.append(Studio.ui.callout("danger", h("span", { text: result.error })),
        h("div", { class: "row wrap" },
          Studio.ui.button("Retry", { small: true, onclick: check })));
      return;
    }
    const { issues, errors, warnings } = problemParts(result);
    if (!issues.length) {
      if (result.files_checked === 0) {
        body.append(Studio.ui.callout("warning", h("span", {
          text: result.note || "No supported files were checked for this file.",
        })));
        return;
      }
      body.append(Studio.ui.callout("success", h("span", {
        text: tab.diagnosticsStale
          ? "No problems in the saved file; save to check the current edits."
          : "No problems found in this file.",
      })));
      return;
    }
    body.append(h("p", { class: "muted small",
      text: `${errors} error(s), ${warnings} warning(s).` }));
    if (tab.diagnosticsStale) {
      body.append(h("p", { class: "muted small", text: "The file is edited; save it to re-check." }));
    }
    body.append(h("div", { class: "row wrap" },
      Studio.ui.button("Re-check", { small: true, onclick: check })));
    const list = h("div", { class: "ide-problems" });
    for (const issue of issues.slice(0, 200)) {
      list.append(h("button", {
        class: `ide-problem ${issue.severity === "error" ? "error" : ""}`, type: "button",
        onclick: () => { handle.close(); openFile(issue.path || tab.path, issue.line); },
      }, Studio.ui.badge(issue.severity === "error" ? "Error" : "Warning",
        issue.severity === "error" ? "failed" : "paused"),
      h("span", { class: "grow wrap-anywhere", text: issue.message }),
      h("span", { class: "muted tiny numeric", text: `${issue.path || tab.path}:${issue.line}` })));
    }
    body.append(list);
  }

  async function runSearch() {
    const project = activeProject();
    const query = $("ide-search-query").value.trim();
    const root = $("ide-search-results");
    if (!project) return;
    if (!query) {
      Studio.ui.render(root, Studio.ui.empty({ compact: true, text: "Type a search query." }));
      return;
    }
    const token = ++project.searchToken;
    Studio.ui.render(root, Studio.ui.loading("Searching…"));
    try {
      const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/search`, {
        body: { query, max_results: 200 },
      });
      if (!isActive(project) || token !== project.searchToken) return;
      Studio.ui.render(root);
      if (!data.matches.length) {
        root.append(Studio.ui.empty({
          compact: true, text: `No matches in ${data.files_scanned} searched files.`,
        }));
        return;
      }
      for (const match of data.matches) {
        root.append(h("button", {
          class: "ide-search-hit", type: "button", title: `${match.path}:${match.line}`,
          onclick: () => openFile(match.path, match.line),
        },
        h("span", { class: "ide-search-path", text: `${match.path}:${match.line}` }),
        h("span", { class: "ide-search-line mono", text: match.text || "" })));
      }
      if (data.truncated) root.append(h("div", { class: "muted tiny", text: "More matches were truncated; narrow the query." }));
    } catch (error) {
      if (isActive(project) && token === project.searchToken) {
        Studio.ui.render(root, Studio.ui.empty({ compact: true, icon: "alert", text: error.message }));
      }
    }
  }

  async function checkProject() {
    const project = activeProject();
    if (!project) return;
    const handle = Studio.overlay.modal({
      key: "ide-diagnostics", title: "Project diagnostics",
      subtitle: "Checks files on disk; save the open file first if it has unsaved edits.",
      content: Studio.ui.loading("Checking the project…"),
    });
    if (handle.reused) return;
    try {
      const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/diagnostics`, { body: {} });
      const body = Studio.ui.render(handle.body);
      if (result.ok && result.files_checked > 0) {
        body.append(Studio.ui.callout("success",
          h("strong", { text: `No problems found in ${result.files_checked} files.` })));
        return;
      }
      if (!result.issues.length) {
        body.append(Studio.ui.callout("warning",
          h("strong", { text: result.note || "No supported files were checked." })));
        body.append(h("p", { class: "muted small", text: "Diagnostics cover Python (.py, .pyw) and JSON (.json); use the project's own linter for other languages." }));
        return;
      }
      body.append(h("p", { class: "muted small", text: `${result.issues.length} issue(s) across ${result.files_checked} checked files.` }));
      if (result.truncated) {
        body.append(h("p", { class: "muted small", text: "Results were truncated; check a specific folder next." }));
      }
      const list = h("div", { class: "ide-problems" });
      for (const issue of result.issues.slice(0, 200)) {
        list.append(h("button", {
          class: `ide-problem ${issue.severity === "error" ? "error" : ""}`, type: "button",
          onclick: () => { handle.close(); openFile(issue.path, issue.line); },
        },
        Studio.ui.badge(issue.severity === "error" ? "Error" : "Warning", issue.severity === "error" ? "failed" : "paused"),
        h("span", { class: "grow wrap-anywhere", text: issue.message }),
        h("span", { class: "muted tiny numeric", text: `${issue.path}:${issue.line}` })));
      }
      body.append(list);
    } catch (error) {
      Studio.ui.render(handle.body, Studio.ui.callout("danger", h("span", { text: error.message })));
    }
  }

  /* -- sessions and transcript --------------------------------------------- */
  function summaryFor(project, id) {
    return project.sessions.find(item => item.id === id) || null;
  }

  /* The same conversation can be open in two agent tabs; a title change from
     one tab (or a background auto-title) belongs to every copy. */
  function syncSessionTitle(workspaceId, sessionId, title) {
    if (!sessionId || !title) return;
    for (const view of viewsForWorkspace(workspaceId)) {
      if (!view.session || view.session.id !== sessionId) continue;
      view.session.title = title;
      if (isActive(view)) {
        const heading = $("ide-session-title");
        if (heading) heading.textContent = title;
      }
    }
  }

  function updateSessionSummary(project, summary) {
    if (!summary) return;
    const index = project.sessions.findIndex(item => item.id === summary.id);
    if (index >= 0) project.sessions[index] = { ...project.sessions[index], ...summary };
    else project.sessions.unshift(summary);
    project.sessions.sort((left, right) => (Number(Boolean(right.pinned)) - Number(Boolean(left.pinned)))
      || ((right.updated || 0) - (left.updated || 0)));
  }

  let sessionsSearchTimer = 0;

  function renderSessionsFor(project) {
    const view = activeWorkspaceView(project);
    if (view) renderSessions(view);
  }

  function renderSessions(project) {
    if (!isActive(project)) return;
    const root = $("ide-sessions");
    if (!project) {
      Studio.ui.render(root);
      return;
    }
    const query = project.sessionSearch.trim().toLowerCase();
    const key = JSON.stringify([project.id, query,
      project.session && project.session.id,
      project.sessions.map(session => [session.id, session.title, session.updated,
        session.turns, Boolean(session.active), Boolean(session.pinned)])]);
    if (sessionsProject === project && sessionsKey === key && root.childElementCount) return;
    sessionsProject = project;
    sessionsKey = key;
    const sessions = project.sessions.filter(session => !query
      || (session.title || "").toLowerCase().includes(query)
      || (session.preview || "").toLowerCase().includes(query));
    Studio.ui.render(root);
    if (!sessions.length) {
      root.append(Studio.ui.empty({
        compact: true,
        text: project.sessions.length ? "No conversation matches this search." : "This project has no conversations yet.",
      }));
      return;
    }
    for (const session of sessions) {
      const active = project.session && project.session.id === session.id;
      const row = h("div", {
        class: `list-row ide-session-row${active ? " active" : ""}`,
        role: "button", tabIndex: 0,
        onclick: () => loadSession(project, session.id),
        onkeydown: event => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            loadSession(project, session.id);
          }
        },
        oncontextmenu: event => sessionMenu(event, project, session, null),
      },
      h("span", { class: "ide-session-mark" }, icon(session.pinned ? "pin" : "chat", "small")),
      h("div", { class: "list-row-copy" },
        h("strong", { class: "list-row-title", text: session.title || "Untitled conversation" }),
        h("span", { class: "list-row-subtitle", text: `${format.ago(session.updated)} · ${session.turns} turn(s)${session.active ? " · running" : ""}` })),
      h("button", {
        class: "icon-button small", type: "button", "aria-label": `Actions for ${session.title || "conversation"}`,
        onclick: event => { event.stopPropagation(); sessionMenu(event, project, session, event.currentTarget); },
      }, icon("more", "small")));
      root.append(row);
    }
  }

  /* Zed-style thread history: the header button opens recent conversations for
     this project and mirrors the Chats tab inside the explorer. */
  function openAgentThreads(anchor, project) {
    if (!project) return;
    const sessions = (project.sessions || []).slice().sort((left, right) =>
      (Number(Boolean(right.pinned)) - Number(Boolean(left.pinned)))
      || ((right.updated || 0) - (left.updated || 0)));
    const items = [{ heading: projectName(project.id) || "Threads" }];
    if (!sessions.length) {
      items.push({ label: "No conversations yet", icon: "chat", disabled: true });
    }
    for (const session of sessions.slice(0, 12)) {
      const active = Boolean(project.session && project.session.id === session.id);
      items.push({
        label: session.title || "Untitled conversation",
        icon: active ? "check" : (session.pinned ? "pin" : "chat"),
        hint: session.active ? "running" : format.ago(session.updated),
        disabled: active || (Boolean(project.running) && !active),
        onSelect: () => { void loadSession(project, session.id); },
      });
    }
    items.push("separator",
      { label: "New thread", icon: "plus", onSelect: () => newSession(project) },
      { label: "Search threads…", icon: "search", onSelect: () => {
        showExplorer("sessions");
        const input = $("ide-session-search");
        if (input) input.focus();
      } },
      { label: "All conversations", icon: "menu", onSelect: () => showExplorer("sessions") });
    Studio.overlay.menu(anchor, items, { label: "Thread history", align: "end" });
  }

  function sessionMenu(event, project, session, anchor) {
    event.preventDefault();
    event.stopPropagation();
    const position = anchor ? anchor : { x: event.clientX, y: event.clientY };
    Studio.overlay.menu(position, [
      { heading: session.title || "Conversation" },
      { label: "Open", icon: "chat", disabled: project.running && (!project.session || project.session.id !== session.id),
        onSelect: () => loadSession(project, session.id) },
      { label: "Rename…", icon: "edit", onSelect: () => renameSession(project, session) },
      { label: session.pinned ? "Unpin" : "Pin to top", icon: "pin", onSelect: () => pinSession(project, session, !session.pinned) },
      { label: "Duplicate", icon: "copy", disabled: project.running, onSelect: () => duplicateSession(project, session.id) },
      { label: "New from summary", icon: "sparkle", disabled: project.running,
        onSelect: () => continueSession(project, session.id) },
      { label: "Regenerate title", icon: "refresh", disabled: project.running,
        onSelect: () => regenerateTitle(project, session.id) },
      { label: session.archived ? "Restore from history" : "Archive", icon: "clock",
        onSelect: () => archiveSession(project, session.id, !session.archived) },
      { label: "Copy conversation", icon: "copy", onSelect: () => copySession(project, session.id) },
      { label: "Export as Markdown", icon: "download", onSelect: () => exportSession(project, session.id) },
      "separator",
      { label: "Delete conversation…", icon: "trash", danger: true, onSelect: () => deleteSession(project, session.id) },
    ], { label: "Conversation actions" });
  }

  async function loadSessions(project) {
    if (!project || !project.id) return;
    try {
      const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/sessions`);
      project.sessions = data.sessions || [];
      project.sessionsLoaded = true;
      renderSessionsFor(project);
    } catch (error) {
      console.error("Session list failed", error);
    }
  }

  async function regenerateTitle(project, id, options = {}) {
    try {
      const data = await api(`${sessionUrl(id)}/title`, {
        body: { model: project.model || state.model || "" },
      });
      const summary = data.session;
      if (project.session && project.session.id === id) {
        project.session.title = summary.title;
        project.session.titled = Boolean(summary.titled);
        if (isActive(project)) {
          cancelTitleEdit();
          $("ide-session-title").textContent = summary.title;
        }
      }
      syncSessionTitle(project.id, id, summary.title);
      updateSessionSummary(project, summary);
      renderSessionsFor(project);
      rememberAgentTabs();
      if (!options.quiet) Studio.toast("Thread title regenerated.", "success");
    } catch (error) {
      if (!options.quiet) Studio.toast(error.message, "error");
    }
  }

  /* The first completed turn gets a model-written title instead of the raw task
     line. Only one automatic attempt is made per thread; regenerate from the
     conversation menu when the result needs another pass. */
  function maybeAutoTitle(project, status) {
    const session = project && project.session;
    if (status !== "completed" || !session || !session.id || session.titled) return;
    if ((project.queue || []).length) return;
    if (!(project.titleAttempted instanceof Set)) project.titleAttempted = new Set();
    if (project.titleAttempted.has(session.id)) return;
    project.titleAttempted.add(session.id);
    void regenerateTitle(project, session.id, { quiet: true });
  }

  async function continueSession(project, id) {
    try {
      const data = await api(`${sessionUrl(id)}/continue`, { body: {} });
      await loadSessions(project);
      await loadSession(project, data.session.id);
      Studio.toast("New thread started from the conversation summary.", "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function archiveSession(project, id, archived) {
    try {
      const data = await api(sessionUrl(id), { method: "PATCH", body: { archived } });
      updateSessionSummary(project, data.session);
      await loadSessions(project);
      if (archived && project.session && project.session.id === id) {
        newSession(project);
      }
      Studio.toast(archived ? "Conversation moved to history." : "Conversation restored.", "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function otherSessions(project) {
    return ((project && project.sessions) || []).filter(session => session && session.id
      && (!project.session || session.id !== project.session.id));
  }

  async function cycleRecentThread(project, direction = 1) {
    if (!project || Studio.views.current !== "ide") return false;
    if (project.running) {
      Studio.toast("Stop the active run before switching conversations.", "info");
      return false;
    }
    if (project.sending) {
      Studio.toast("Wait for the current message to finish before switching conversations.", "info");
      return false;
    }
    if (!project.sessionsLoaded) await loadSessions(project);
    const sessions = project.sessions || [];
    if (!sessions.length) {
      Studio.toast("This project has no conversations yet.", "info");
      return false;
    }
    const activeId = project.session && project.session.id;
    let index = sessions.findIndex(session => session.id === activeId);
    if (index < 0) index = direction < 0 ? 0 : -1;
    const stepDir = direction < 0 ? -1 : 1;
    for (let step = 1; step <= sessions.length; step += 1) {
      const candidate = sessions[((index + stepDir * step) % sessions.length
        + sessions.length) % sessions.length];
      if (candidate && candidate.id && candidate.id !== activeId) {
        await loadSession(project, candidate.id);
        return true;
      }
    }
    Studio.toast("There is no other conversation in this project yet.", "info");
    return false;
  }

  async function openWorktreePicker(project = activeProject()) {
    if (!project) {
      Studio.toast("Open a project first.", "info");
      return;
    }
    const handle = Studio.overlay.modal({
      key: `ide-worktrees:${project.id}`, title: "Worktrees", wide: true,
      subtitle: "Detached Git worktrees let a thread edit in isolation without touching this checkout.",
    });
    if (handle.reused) return;
    const list = h("div", { class: "stack" }, Studio.ui.loading("Loading worktrees…"));
    const create = Studio.ui.button("New worktree", {
      small: true, kind: "primary", title: "Create a detached Git worktree",
    });
    async function reload() {
      Studio.ui.render(list, Studio.ui.loading("Loading worktrees…"));
      try {
        const data = await api(`/api/ide/worktrees?workspace=${encodeURIComponent(project.id)}`);
        const worktrees = data.worktrees || [];
        Studio.ui.render(list);
        if (!worktrees.length) {
          list.append(Studio.ui.empty({
            compact: true, icon: "folder", title: "No worktrees yet",
            text: "Create one to give a thread an isolated checkout of a committed Git repository.",
          }));
          return;
        }
        for (const worktree of worktrees) {
          const label = worktree.label || `Worktree ${String(worktree.id || "").slice(-6)}`;
          list.append(h("div", { class: "ide-context-row" },
            h("div", { class: "grow" },
              h("div", { class: "row" },
                h("strong", { text: label }),
                worktree.exists
                  ? Studio.ui.badge("Ready", "accent")
                  : Studio.ui.badge("Missing", "danger")),
              h("p", { class: "muted tiny", text: worktree.path || worktree.id || "" })),
            h("div", { class: "row wrap" },
              Studio.ui.button("Open", {
                small: true, disabled: !worktree.exists,
                title: "Open this worktree as a project",
                onclick: async () => {
                  handle.close();
                  await loadOverview({ restore: false });
                  await openProject(worktree.workspace_id);
                },
              }),
              Studio.ui.button("New thread", {
                small: true, disabled: !worktree.exists || project.running,
                title: "Open the worktree and start a fresh conversation there",
                onclick: async () => {
                  handle.close();
                  await loadOverview({ restore: false });
                  await openProject(worktree.workspace_id);
                  const target = activeProject();
                  if (target && target.id === worktree.workspace_id) newSession(target);
                },
              }),
              Studio.ui.button("Remove", {
                small: true, danger: true, title: "Remove this worktree from disk",
                onclick: async event => {
                  const button = event.currentTarget;
                  const confirmed = await Studio.confirm({
                    title: `Remove ${label}?`,
                    message: "Its checkout is removed. Uncommitted changes in the worktree may be discarded.",
                    confirmLabel: "Remove worktree", danger: true,
                  });
                  if (!confirmed) return;
                  button.disabled = true;
                  try {
                    await api(`/api/ide/worktrees/${encodeURIComponent(worktree.id)}`,
                      { method: "DELETE" });
                    if (state.workspaces.has(worktree.workspace_id)) {
                      await closeProject(worktree.workspace_id);
                    }
                    Studio.toast("Worktree removed.", "success");
                    await reload();
                  } catch (error) {
                    if (/uncommitted|force/i.test(error.message || "")) {
                      const force = await Studio.confirm({
                        title: `Delete uncommitted work in ${label}?`,
                        message: error.message, confirmLabel: "Discard and remove", danger: true,
                      });
                      if (force) {
                        try {
                          await api(`/api/ide/worktrees/${encodeURIComponent(worktree.id)}?force=1`,
                            { method: "DELETE" });
                          if (state.workspaces.has(worktree.workspace_id)) {
                            await closeProject(worktree.workspace_id);
                          }
                          Studio.toast("Worktree removed.", "success");
                          await reload();
                        } catch (forceError) {
                          Studio.toast(forceError.message, "error");
                        }
                      }
                    } else {
                      Studio.toast(error.message, "error");
                    }
                  } finally {
                    button.disabled = false;
                  }
                },
              }))));
        }
      } catch (error) {
        Studio.ui.render(list, Studio.ui.callout("danger", h("span", { text: error.message })));
      }
    }
    create.addEventListener("click", async () => {
      const label = await Studio.prompt({
        title: "New worktree", label: "Label", confirmLabel: "Create worktree",
      });
      if (label === null) return;
      create.disabled = true;
      try {
        const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/worktrees`, {
          body: { label: String(label || "") },
        });
        const workspaceId = (data.workspace && data.workspace.id)
          || (data.worktree && data.worktree.id);
        handle.close();
        await loadOverview({ restore: false });
        if (workspaceId) await openProject(workspaceId);
        Studio.toast("Worktree created.", "success");
      } catch (error) {
        Studio.toast(error.message, "error");
      } finally {
        create.disabled = false;
      }
    });
    Studio.ui.render(handle.body, h("div", { class: "stack" },
      h("div", { class: "row between wrap" },
        h("span", { class: "muted tiny",
          text: "Worktrees are created from HEAD of a committed Git repository." }),
        create),
      list));
    handle.footer.append(Studio.ui.button("Done", { kind: "primary", onclick: handle.close }));
    void reload();
  }

  function openThreads() {
    const handle = Studio.overlay.modal({
      key: "ide-threads", title: "Threads", wide: true,
      subtitle: "Every coding conversation across projects. Archive one to move it to history; restore it at any time.",
    });
    if (handle.reused) return;
    const search = h("input", { type: "search", placeholder: "Search threads…", "aria-label": "Search threads" });
    const history = Studio.ui.button("History", { small: true });
    const list = h("div", { class: "stack" }, Studio.ui.loading("Loading threads…"));
    let archived = false;
    let timer = 0;
    let token = 0;

    async function load() {
      const current = ++token;
      try {
        const data = await api(`/api/ide/threads?archived=${archived ? 1 : 0}`
          + `&query=${encodeURIComponent(search.value.trim())}`);
        if (current !== token) return;
        Studio.ui.render(list);
        history.textContent = archived ? "Active threads" : "History";
        const groups = new Map();
        for (const thread of data.threads || []) {
          const name = thread.workspace_name || thread.workspace_id || "Project";
          if (!groups.has(name)) groups.set(name, []);
          groups.get(name).push(thread);
        }
        if (!groups.size) {
          list.append(Studio.ui.empty({ compact: true, icon: "chat",
            title: archived ? "No archived threads" : "No threads found",
            text: archived ? "Archived conversations appear here." : "Start a conversation in a project first." }));
          return;
        }
        for (const [name, threads] of groups) {
          const group = h("section", { class: "ide-thread-group" }, h("h3", { text: name }));
          for (const thread of threads) {
            group.append(h("div", { class: "row" },
              h("button", {
                class: `ide-thread-row${thread.active ? " active" : ""}`, type: "button",
                onclick: async () => {
                  handle.close();
                  await openProject(thread.workspace_id);
                  const target = activeProject();
                  if (target && target.id === thread.workspace_id) await loadSession(target, thread.id);
                },
              }, h("span", { class: "grow" },
                h("span", { class: "truncate", text: thread.title || "Untitled conversation" }),
                h("small", { class: "truncate",
                  text: `${format.ago(thread.updated)} · ${thread.turns} turn(s)` })),
                thread.pinned ? Studio.ui.badge("Pinned", "accent") : null,
                thread.active ? Studio.ui.badge("Running", "running") : null),
              Studio.ui.button(archived ? "Restore" : "Archive", {
                small: true, onclick: async () => {
                  try {
                    const data = await api(sessionUrl(thread.id), {
                      method: "PATCH", body: { archived: !archived },
                    });
                    // Keep an already-open project's sidebar in step; it is not
                    // reloaded when the user switches back to it.
                    const target = state.workspaces.has(thread.workspace_id)
                      ? (preferredWorkspaceView(thread.workspace_id)
                        || state.workspaces.get(thread.workspace_id)) : null;
                    if (target) {
                      const summary = data.session || null;
                      if (archived && summary) {
                        if (!(target.sessions || []).some(item => item.id === thread.id)) {
                          target.sessions = [summary, ...(target.sessions || [])];
                        }
                      } else if (!archived) {
                        target.sessions = (target.sessions || [])
                          .filter(item => item.id !== thread.id);
                      }
                      if (isActive(target)) renderSessions(target);
                    }
                  } catch (error) {
                    Studio.toast(error.message, "error");
                  }
                  load();
                },
              })));
          }
          list.append(group);
        }
      } catch (error) {
        Studio.ui.render(list, Studio.ui.callout("danger", h("span", { text: error.message })));
      }
    }

    history.addEventListener("click", () => { archived = !archived; load(); });
    search.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(load, 160);
    });
    Studio.ui.render(handle.body, h("div", { class: "stack" },
      h("div", { class: "row" }, search, history), list));
    handle.footer.append(Studio.ui.button("Done", { kind: "primary", onclick: handle.close }));
    load();
  }

  async function loadSession(project, id, options = {}) {
    if (!project || !id) return;
    if (project.running && project.session && project.session.id !== id) {
      Studio.toast("Stop the active run in this project before opening another conversation.", "info");
      return;
    }
    const token = ++project.sessionToken;
    cancelScheduledChangeViews(project);
    try {
      const data = await api(sessionUrl(id));
      if (token !== project.sessionToken || !viewAlive(project)) return;
      const session = data.session;
      if (session.workspace_id !== project.id) {
        // A deep link or the global session list can name a conversation in
        // another project: open that project, then load the requested session
        // there instead of landing on whatever conversation it had open.
        await openProject(session.workspace_id);
        const target = activeProject();
        if (target && target.id === session.workspace_id) await loadSession(target, id);
        return;
      }
      if (typeof inlineEditorClose === "function") inlineEditorClose();
      if (project.searchOpen) closeThreadSearch(project, { keepFocus: true });
      hideSlashMenu(project);
      project.session = session;
      project.renderLimit = MAX_RENDERED_ENTRIES;
      project.sessionId = session.id;
      resetReviewState(project, { keepExpanded: false });
      closeReviewDialog(project);
      project.plan = session.plan || [];
      project.spokenText = "";
      project.usage = session.usage && typeof session.usage === "object" ? session.usage : null;
      if (session.model) project.model = session.model;
      if (MODES.includes(session.mode)) rememberTabMode(project, session.mode);
      project.profile = session.profile || "";
      project.effort = session.effort || "";
      project.fast = Boolean(session.fast);
      project.autonomous = Boolean(session.autonomous);
      const storedContext = session.context && typeof session.context === "object" ? session.context : {};
      project.context = {
        include: Array.isArray(storedContext.include)
          ? [...storedContext.include]
          : [...(project.settings.context && project.settings.context.include || [])],
        exclude: Array.isArray(storedContext.exclude) ? [...storedContext.exclude] : [],
        items: Array.isArray(storedContext.items) ? storedContext.items.filter(item => item && item.type) : [],
      };
      project.runId = session.active_run_id || "";
      project.running = Boolean(project.runId);
      project.lastSeq = Number(session.last_event_seq) || 0;
      stopRunStripTimer(project);
      project.runBudget = null;
      project.runTool = null;
      project.runElapsed = 0;
      project.runElapsedAt = 0;
      project.pendingTools.clear();
      project.live = null;
      project.liveText = "";
      project.changePaths = new Map();
      project.changedDirs = new Set();
      project.statusText = project.runId ? "Resuming the live run…" : "";
      rememberProject(project);
      closeFeed(project);
      if (isActive(project)) {
        cancelTitleEdit();
        $("ide-session-title").textContent = session.title || "Conversation";
        if (session.model) {
          const modelSelect = $("ide-model");
          if (Array.from(modelSelect.options).some(option => option.value === session.model)) {
            modelSelect.value = session.model;
          }
        }
        if (modeControl) modeControl.select(modeFor(project), false);
        updateModeBadge();
        renderTranscript(project);
        renderPlan(project);
        renderSessions(project);
        renderContext(project);
        renderCompose(project);
        refreshChangeViews(project);
        syncGraphPanel(project, { rebuild: true });
        updateWorkspaceState();
        updateBusy(project);
        if (project.runId) {
          setStatus(project, "Resuming the live run…");
          if (state.viewActive) followRun(project, project.runId, project.lastSeq);
        }
      }
      if (!options.quiet) {
        const index = project.sessions.findIndex(item => item.id === session.id);
        const summary = summaryFor(project, session.id);
        if (index < 0 && summary === null) {
          project.sessions.unshift({
            id: session.id, title: session.title, updated: session.updated,
            turns: 0, changes: 0, active: Boolean(project.runId), pinned: Boolean(session.pinned),
            preview: "", context: project.context,
          });
          renderSessions(project);
        }
      }
    } catch (error) {
      if (token !== project.sessionToken) return;
      if (error && error.status === 404 && project.sessionId === id) {
        project.sessionId = "";
        rememberProject(project);
      }
      Studio.toast(error.message, "error");
    }
  }

  function newSession(project) {
    if (!project) return;
    if (project.sending) {
      Studio.toast("Wait for the current message to start before opening a new conversation.", "info");
      return;
    }
    if (project.running) {
      Studio.toast("Stop the active run before starting a new conversation.", "info");
      return;
    }
    stopDictation(project, true);
    project.usage = null;
    project.budgetLocked = false;
    project.spokenText = "";
    project.sessionToken += 1;
    closeFeed(project);
    if (isActive(project)) {
      if (typeof inlineEditorClose === "function") inlineEditorClose();
      if (project.searchOpen) closeThreadSearch(project, { keepFocus: true });
      hideSlashMenu(project);
    } else if (project.searchOpen) {
      project.searchOpen = false;
      project.searchQuery = "";
      project.searchMatches = [];
      project.searchIndex = 0;
    }
    project.session = null;
    project.renderLimit = MAX_RENDERED_ENTRIES;
    project.sessionId = "";
    project.profile = "";
    resetReviewState(project, { keepExpanded: false });
    closeReviewDialog(project);
    project.changePaths = new Map();
    project.changedDirs = new Set();
    cancelScheduledChangeViews(project);
    project.plan = [];
    project.runId = "";
    project.lastSeq = 0;
    project.running = false;
    project.pendingTools.clear();
    project.live = null;
    project.liveText = "";
    project.statusText = "";
    project.queue = [];
    project.immediate = null;
    project.queueCollapsed = false;
    project.composerExpanded = false;
    project.context = {
      include: [...(project.settings.context && project.settings.context.include || [])],
      exclude: [],
      items: [],
    };
    rememberProject(project);
    if (isActive(project)) {
      cancelTitleEdit();
      $("ide-session-title").textContent = "New conversation";
      renderTranscript(project);
      renderPlan(project);
      renderSessions(project);
      renderContext(project);
      renderCompose(project);
      refreshChangeViews(project);
      syncGraphPanel(project, { rebuild: true });
      updateBusy(project);
      updateWorkspaceState();
      $("ide-message").focus();
    }
  }

  function cancelTitleEdit() {
    const title = $("ide-session-title");
    if (!title) return;
    const parent = title.parentElement;
    const input = parent && parent.querySelector(".ide-title-input");
    if (input) {
      input.__cancelled = true;
      input.remove();
    }
    title.hidden = false;
  }

  function startTitleEdit(project) {
    if (!isActive(project)) return;
    const session = project.session;
    if (!session || !session.id) {
      Studio.toast("Send a message first; the conversation gets its title after the first turn.", "info");
      return;
    }
    const title = $("ide-session-title");
    const parent = title && title.parentElement;
    const existing = parent && parent.querySelector(".ide-title-input");
    if (existing) {
      existing.focus();
      if (typeof existing.select === "function") existing.select();
      return;
    }
    if (!title || title.hidden) return;
    const previous = session.title || title.textContent || "Conversation";
    const input = h("input", {
      class: "ide-title-input", type: "text", value: previous,
      "aria-label": "Conversation title", maxlength: "120", spellcheck: "false",
    });
    let done = false;
    const restore = () => {
      title.hidden = false;
      input.remove();
    };
    const commit = async () => {
      if (done || input.__cancelled) return;
      const next = input.value.trim();
      done = true;
      if (!next || next === previous) {
        restore();
        if (!next) title.textContent = previous;
        return;
      }
      title.textContent = next;
      restore();
      try {
        const data = await api(sessionUrl(session.id), { method: "PATCH", body: { title: next } });
        const saved = data.session;
        if (project.session && project.session.id === session.id) {
          project.session.title = saved.title;
          project.session.titled = Boolean(saved.titled);
          if (isActive(project)) $("ide-session-title").textContent = saved.title;
        }
        syncSessionTitle(project.id, session.id, saved.title);
        updateSessionSummary(project, saved);
        renderSessionsFor(project);
        rememberProject(project);
      } catch (error) {
        if (!project.session || project.session.id === session.id) title.textContent = previous;
        Studio.toast(error.message, "error");
      }
    };
    const cancel = () => {
      if (done) return;
      done = true;
      restore();
    };
    input.addEventListener("keydown", event => {
      if (event.key === "Enter") { event.preventDefault(); void commit(); }
      else if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); cancel(); }
    });
    input.addEventListener("blur", () => { void commit(); });
    title.hidden = true;
    parent.insertBefore(input, title.nextSibling);
    input.focus();
    input.select();
  }

  async function renameSession(project, session) {
    const title = await Studio.prompt({
      title: "Rename conversation", label: "Title", value: session.title || "", confirmLabel: "Rename",
    });
    if (!title) return;
    try {
      const data = await api(sessionUrl(session.id), { method: "PATCH", body: { title } });
      updateSessionSummary(project, data.session);
      if (project.session && project.session.id === session.id) {
        project.session.title = data.session.title;
        if (isActive(project)) {
          cancelTitleEdit();
          $("ide-session-title").textContent = data.session.title;
        }
      }
      syncSessionTitle(project.id, session.id, data.session.title);
      renderSessionsFor(project);
      rememberProject(project);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function pinSession(project, session, pinned) {
    try {
      const data = await api(sessionUrl(session.id), { method: "PATCH", body: { pinned } });
      updateSessionSummary(project, data.session);
      for (const view of viewsForWorkspace(project.id)) {
        if (view.session && view.session.id === session.id) view.session.pinned = pinned;
      }
      renderSessionsFor(project);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function duplicateSession(project, id) {
    try {
      const data = await api(`${sessionUrl(id)}/duplicate`, { body: {} });
      updateSessionSummary(project, data.session);
      renderSessionsFor(project);
      await loadSession(project, data.session.id);
      toastFor(project, "Conversation duplicated.", "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function deleteSession(project, id) {
    const shows = view => Boolean(
      (view.session && view.session.id === id) || (!view.session && view.sessionId === id),
    );
    const openViews = viewsForWorkspace(project.id).filter(shows);
    if (openViews.some(view => view.running || view.sending)) {
      Studio.toast("Stop the active run before deleting this conversation.", "info");
      return;
    }
    const confirmed = await Studio.confirm({
      title: "Delete this conversation?",
      message: "Its transcript, run history and snapshots are removed. Files already changed on disk stay as they are.",
      confirmLabel: "Delete conversation", danger: true,
    });
    if (!confirmed) return;
    try {
      await api(sessionUrl(id), { method: "DELETE" });
      project.sessions = project.sessions.filter(item => item.id !== id);
      const affected = viewsForWorkspace(project.id).filter(shows);
      for (const view of affected) {
        if (view.running || view.sending) continue;
        newSession(view);
      }
      renderSessionsFor(project);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function exportSession(project, id) {
    const session = project.session && project.session.id === id ? project.session : null;
    if (!session) {
      api(sessionUrl(id)).then(data => exportDocument(project, data.session))
        .catch(error => Studio.toast(error.message, "error"));
      return;
    }
    exportDocument(project, session);
  }

  function exportDocument(project, session) {
    const name = (session.title || "mariana-session").replace(/[^\w.-]+/g, "-").slice(0, 60);
    Studio.download(`${name}.md`, sessionMarkdown(project, session), "text/markdown");
  }

  const EXPLORATION_TOOLS = new Set([
    "file.read", "file.inspect", "file.list", "file.tree", "file.search",
    "code.outline", "code.diagnostics", "git.inspect", "csv.read", "sqlite.query",
    "env.inspect", "image.inspect", "skill.search", "skill.read", "spill.read",
    "go_to_definition", "find_references", "get_code_actions", "web.search",
    "http.fetch", "news.headlines", "traffic.search", "traffic.get", "traffic.surface",
  ]);

  function toolMarkdownLine(entry) {
    const status = entry.pending ? "running" : entry.ok === false ? "FAILED" : "ok";
    const summary = toolSummary(entry);
    const elapsed = Number(entry.elapsed);
    const timing = Number.isFinite(elapsed) && elapsed >= 0.05
      ? ` · ${format.seconds(elapsed)}` : "";
    return `- [${status}] \`${entry.tool}\`${summary ? ` ${summary}` : ""}${timing}`;
  }

  function appendToolMarkdownDetails(entry, lines) {
    const output = entry.output && typeof entry.output === "object" ? entry.output : {};
    if (entry.ok === false) {
      const error = typeof entry.output === "string" ? entry.output
        : String(output.error || output.hint || "");
      if (error) lines.push(`  - Error: ${oneLine(error, 240)}`);
    }
    const change = changeDiff(entry) || entry.change;
    if (change && change.diff) {
      lines.push("", "```diff", String(change.diff).slice(0, 4000), "```", "");
    }
    if (Array.isArray(output.checks) && output.checks.length) {
      for (const check of output.checks.slice(0, 10)) {
        const state = check.unavailable ? "unavailable" : check.skipped ? "skipped"
          : check.ok === true ? "passed" : "failed";
        lines.push(`  - \`${oneLine(check.command || "check", 90)}\`: ${state}`);
      }
    }
    if (output.diagnostics && output.diagnostics.ok === false) {
      const count = (output.diagnostics.issues || []).length;
      if (count) lines.push(`  - Diagnostics: ${count} issue(s)`);
    }
    const preview = entry.preview && entry.preview.data_url ? entry.preview : null;
    const imagePath = (preview && preview.path) || output.path || "";
    const isImage = Boolean(preview) || entry.tool === "screen.capture"
      || String(output.mime || "").startsWith("image/");
    if (imagePath && isImage) {
      lines.push(`  - Image: ![${entry.tool} ${imagePath}](${imagePath})`);
    }
  }

  function sessionMarkdown(project, session, options = {}) {
    const lines = [`# ${session.title || "Conversation"}`, "",
      `- Project: ${projectName(project.id)}`,
      `- Model: ${session.model || "default"}`,
      `- Mode: ${session.mode || modeFor(project)}`,
      ""];
    if (options.full) {
      for (const entry of session.transcript || []) {
        if (entry.role === "user") lines.push("## You", "", entry.text || "", "");
        else if (entry.role === "assistant") lines.push("## Mariana", "", entry.text || "", "");
        else if (entry.role === "thinking") {
          const thinking = cleanReasoning(entry.text || "");
          if (thinking) {
            lines.push("<details><summary>Thinking</summary>", "", thinking, "", "</details>", "");
          }
        } else if (entry.role === "plan") {
          lines.push("## Plan", "");
          for (const todo of entry.todos || []) {
            lines.push(`- [${todo.status === "done" ? "x" : " "}] ${todo.text}${todo.unverified ? " _(unverified)_" : ""}`);
          }
          lines.push("");
        } else if (entry.role === "tool") {
          lines.push(`### ${entry.tool}`, "", "```json", JSON.stringify(entry.input || {}, null, 2), "```", "");
          if (entry.output !== undefined) {
            lines.push("```json", pretty(entry.output, 20000), "```", "");
          }
        } else if (entry.role === "error") {
          lines.push("## Error", "", entry.text || "The run failed.", "");
        } else if (entry.text) {
          lines.push(entry.text, "");
        }
      }
      return lines.join("\n");
    }
    let exploration = [];
    const flushExploration = () => {
      if (!exploration.length) return;
      lines.push("### Exploration", "");
      for (const entry of exploration) {
        lines.push(toolMarkdownLine(entry));
        appendToolMarkdownDetails(entry, lines);
      }
      lines.push("");
      exploration = [];
    };
    for (const entry of session.transcript || []) {
      if (entry.role === "tool" && entry.ok !== false && entry.tool !== "agent.swarm"
          && EXPLORATION_TOOLS.has(entry.tool)) {
        exploration.push(entry);
        continue;
      }
      flushExploration();
      if (entry.role === "user") lines.push("## You", "", entry.text || "", "");
      else if (entry.role === "assistant") lines.push("## Mariana", "", entry.text || "", "");
      else if (entry.role === "thinking") continue;
      else if (entry.role === "plan") {
        lines.push("## Plan", "");
        for (const todo of entry.todos || []) {
          lines.push(`- [${todo.status === "done" ? "x" : " "}] ${todo.text}${todo.unverified ? " _(unverified)_" : ""}`);
        }
        lines.push("");
      } else if (entry.role === "tool") {
        lines.push(toolMarkdownLine(entry));
        appendToolMarkdownDetails(entry, lines);
        lines.push("");
      } else if (entry.role === "error") {
        lines.push("## Error", "", entry.text || "The run failed.", "");
      } else if (entry.role === "notice" && ["consolidation", "budget"].includes(entry.kind)) {
        lines.push(`> ${entry.text || ""}`, "");
      } else if (entry.text) {
        lines.push(entry.text, "");
      }
    }
    flushExploration();
    return lines.join("\n");
  }

  async function copySession(project, id) {
    try {
      let session = project.session && project.session.id === id ? project.session : null;
      if (!session) session = (await api(sessionUrl(id))).session;
      if (!session) throw new Error("Open the conversation before copying it.");
      await Studio.copy(sessionMarkdown(project, session), "Conversation copied as Markdown");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function setClassFlag(element, className, on) {
    if (!element) return;
    if (element.classList.contains(className) !== on) element.classList.toggle(className, on);
  }

  function updateJumpButton(project, metrics) {
    if (!isActive(project)) return;
    const root = $("ide-transcript");
    const button = $("ide-scroll-latest");
    const scrollHeight = metrics && metrics.scrollHeight !== undefined
      ? metrics.scrollHeight : root.scrollHeight;
    const clientHeight = metrics && metrics.clientHeight !== undefined
      ? metrics.clientHeight : root.clientHeight;
    const scrollTop = metrics && metrics.scrollTop !== undefined ? metrics.scrollTop : root.scrollTop;
    const distance = Math.max(0, scrollHeight - clientHeight);
    const show = !project.followOutput && distance > 8;
    setClassFlag(button, "hidden", !show);
    const top = $("ide-scroll-top");
    setClassFlag(top, "hidden", scrollTop <= SCROLL_SLACK);
    const wrap = root.closest ? root.closest(".ide-transcript-wrap") : null;
    setClassFlag(wrap, "show-top-control", scrollTop > SCROLL_SLACK);
    const user = $("ide-scroll-user");
    if (user) {
      const hasUser = root.__hasUser !== undefined
        ? Boolean(root.__hasUser) : Boolean(root.querySelector(".ide-entry.user"));
      setClassFlag(user, "hidden", !(hasUser && show));
    }
  }

  function jumpMessage(project, direction) {
    if (!isActive(project)) return;
    const nodes = Array.from($("ide-transcript").querySelectorAll(".ide-entry.user"));
    if (!nodes.length) return;
    const current = Number.isInteger(project.messageCursor) ? project.messageCursor : -1;
    const next = Math.max(0, Math.min(nodes.length - 1, current + direction));
    project.messageCursor = next;
    project.followOutput = false;
    nodes[next].scrollIntoView({ block: "center", behavior: "smooth" });
    updateJumpButton(project);
  }

  function scrollTranscriptBy(project, delta) {
    if (!isActive(project)) return;
    const root = $("ide-transcript");
    project.followOutput = false;
    root.scrollTop = Math.max(0, root.scrollTop + delta);
    updateJumpButton(project);
  }

  function transcriptNow() {
    return typeof performance !== "undefined" && performance && typeof performance.now === "function"
      ? performance.now() : Date.now();
  }

  function noteTranscriptScrollInput(project) {
    if (project) project.scrollInputAt = transcriptNow();
  }

  /* Content growth (streaming output, images, content-visibility sizing, a
     panel resize) can move the bottom while the reader never touched the
     scrollbar.  Only a recent reader scroll gesture may leave follow mode;
     otherwise keep the transcript pinned to the newest output. */
  function handleTranscriptScroll(project) {
    if (!project || !isActive(project)) return;
    const root = $("ide-transcript");
    const scrollHeight = root.scrollHeight;
    const clientHeight = root.clientHeight;
    const scrollTop = root.scrollTop;
    const distance = scrollHeight - scrollTop - clientHeight;
    const atBottom = distance < SCROLL_SLACK;
    const readerScrolled = transcriptNow() - (Number(project.scrollInputAt) || 0) < 600;
    let metrics = { scrollHeight, clientHeight, scrollTop };
    if (atBottom) {
      project.followOutput = true;
    } else if (readerScrolled) {
      project.followOutput = false;
      project.scrollInputAt = 0;
    } else if (project.followOutput) {
      scrollTranscript(project);
      metrics.scrollTop = root.scrollTop;
    }
    updateJumpButton(project, metrics);
    if (root.scrollTop <= SCROLL_TOP_LOAD) {
      const total = ((project.session && project.session.transcript) || []).length;
      const shown = root.querySelectorAll(":scope > .ide-entry:not(.live)").length;
      if (shown < total) revealOlderEntries(project);
    }
  }

  /* Coalesce layout observations into one pin request per frame. */
  function scheduleTranscriptFollow() {
    const project = activeProject();
    if (!project || !project.followOutput || !isActive(project) || transcriptLayoutFrame) return;
    const schedule = typeof requestAnimationFrame === "function"
      ? requestAnimationFrame : callback => setTimeout(callback, 16);
    transcriptLayoutFrame = schedule(() => {
      transcriptLayoutFrame = 0;
      const current = activeProject();
      if (!current || !current.followOutput || !isActive(current)) return;
      scrollTranscript(current);
    });
  }

  function observeTranscriptEntry(node) {
    if (!transcriptResizeObserver || !node || node.nodeType !== 1) return;
    if (!node.classList || !node.classList.contains("ide-entry")) return;
    if (transcriptObservedEntries.has(node)) return;
    transcriptObservedEntries.add(node);
    transcriptResizeObserver.observe(node);
  }

  /* The transcript is a scrolling flex column: entries can change height after
     they were appended (tool cards replace live cards, Markdown and images
     settle, content-visibility measures offscreen rows, the panel resizes).
     Watch content mutations and observed entry sizes so follow mode re-pins
     instead of stopping at an old position. */
  function watchTranscriptLayout() {
    const root = $("ide-transcript");
    if (!root || transcriptObserver) return;
    if (typeof ResizeObserver === "function") {
      transcriptResizeObserver = new ResizeObserver(() => scheduleTranscriptFollow());
      transcriptResizeObserver.observe(root);
      for (const entry of root.querySelectorAll(".ide-entry")) observeTranscriptEntry(entry);
    }
    if (typeof MutationObserver === "function") {
      transcriptObserver = new MutationObserver(records => {
        let changed = false;
        for (const record of records) {
          if (record.type === "characterData") {
            changed = true;
            continue;
          }
          if (record.type !== "childList") continue;
          if ((record.addedNodes && record.addedNodes.length)
            || (record.removedNodes && record.removedNodes.length)) changed = true;
          for (const node of record.addedNodes || []) {
            if (!node || node.nodeType !== 1) continue;
            observeTranscriptEntry(node);
            if (node.querySelectorAll) {
              for (const entry of node.querySelectorAll(".ide-entry")) observeTranscriptEntry(entry);
            }
          }
          for (const node of record.removedNodes || []) {
            if (!node || node.nodeType !== 1) continue;
            if (transcriptResizeObserver && transcriptObservedEntries.has(node)) {
              transcriptResizeObserver.unobserve(node);
              transcriptObservedEntries.delete(node);
            }
          }
        }
        if (changed) scheduleTranscriptFollow();
      });
      transcriptObserver.observe(root, { childList: true, subtree: true, characterData: true });
    }
  }

  function scrollTranscriptTo(project, position) {
    if (!isActive(project)) return;
    const root = $("ide-transcript");
    if (position === "bottom") {
      scrollTranscript(project, true);
      return;
    }
    project.followOutput = false;
    if (typeof root.scrollTo === "function") root.scrollTo({ top: 0, behavior: "smooth" });
    else root.scrollTop = 0;
    updateJumpButton(project);
  }

  function previousUserEntry(node) {
    let current = node ? node.previousElementSibling : null;
    while (current) {
      if (current.classList && current.classList.contains("ide-entry") && current.classList.contains("user")) return current;
      current = current.previousElementSibling;
    }
    return null;
  }

  function scrollToUserMessageBefore(project, node) {
    if (!isActive(project)) return;
    const target = previousUserEntry(node);
    if (!target) {
      Studio.toast("Scroll to the top to load the earlier user message, then try again.", "info");
      return;
    }
    project.followOutput = false;
    target.scrollIntoView({ block: "start", behavior: "smooth" });
    updateJumpButton(project);
  }

  function scrollToRecentPrompt(project) {
    if (!isActive(project)) return;
    const nodes = Array.from($("ide-transcript").querySelectorAll(".ide-entry.user"));
    const target = nodes[nodes.length - 1];
    if (!target) return;
    project.followOutput = false;
    target.scrollIntoView({ block: "start", behavior: "smooth" });
    updateJumpButton(project);
  }

  function handleAgentNavigationKey(event, project) {
    if (!project || !isActive(project)) return false;
    if (event.isComposing) return false;
    const mod = event.ctrlKey || event.metaKey;
    if (!mod || !event.altKey) return false;
    const key = String(event.key || "").toLowerCase();
    let handled = true;
    if (key === "pageup" || key === "pagedown") {
      if (event.shiftKey) jumpMessage(project, key === "pageup" ? -1 : 1);
      else scrollTranscriptBy(project,
        (key === "pagedown" ? 1 : -1) * ($("ide-transcript").clientHeight * 0.9));
    } else if (key === "home") {
      scrollTranscriptTo(project, "top");
    } else if (key === "end") {
      scrollTranscriptTo(project, "bottom");
    } else if (key === "arrowup" || key === "arrowdown") {
      scrollTranscriptBy(project, key === "arrowdown" ? SCROLL_LINE : -SCROLL_LINE);
    } else {
      handled = false;
    }
    if (handled) event.preventDefault();
    return handled;
  }

  /* -- in-thread search ----------------------------------------------------- */
  function clearThreadSearchHighlights(project) {
    const root = $("ide-transcript");
    if (root) {
      for (const node of Array.from(root.querySelectorAll(".ide-entry.ide-search-hit"))) {
        node.classList.remove("ide-search-hit", "active");
      }
    }
    if (typeof CSS !== "undefined" && CSS.highlights) {
      CSS.highlights.delete("ide-thread-search");
      CSS.highlights.delete("ide-thread-search-current");
    }
    if (project) {
      project.searchMatches = [];
      project.searchIndex = 0;
    }
  }

  /* Lowercasing a long transcript text node again for every query keystroke
     is pure waste: reuse the folded string while nodeValue is unchanged. */
  function lowerNodeText(node) {
    const raw = node.nodeValue || "";
    const cached = searchLowerCache.get(node);
    if (cached && cached.raw === raw) return cached.lower;
    const lower = raw.toLowerCase();
    searchLowerCache.set(node, { raw, lower });
    return lower;
  }

  function threadSearchRanges(query) {
    const root = $("ide-transcript");
    const needle = String(query || "").toLowerCase();
    if (!root || !needle) return [];
    const matches = [];
    const limit = 4000;
    const articles = root.querySelectorAll(".ide-entry");
    for (const article of articles) {
      if (matches.length >= limit) break;
      if (!article || typeof document.createTreeWalker !== "function") continue;
      const walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT, {
        acceptNode(node) {
          if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
          const parent = node.parentElement;
          if (parent && parent.closest(".hidden")) return NodeFilter.FILTER_REJECT;
          return NodeFilter.FILTER_ACCEPT;
        },
      });
      let node = walker.nextNode();
      while (node && matches.length < limit) {
        const text = lowerNodeText(node);
        let from = 0;
        while (matches.length < limit) {
          const at = text.indexOf(needle, from);
          if (at < 0) break;
          const range = document.createRange();
          range.setStart(node, at);
          range.setEnd(node, at + needle.length);
          matches.push({ range, article });
          from = at + needle.length;
        }
        node = walker.nextNode();
      }
    }
    return matches;
  }

  function applyThreadSearchHighlights(matches, index) {
    const root = $("ide-transcript");
    if (root) {
      for (const node of root.querySelectorAll(".ide-entry.ide-search-hit")) {
        node.classList.remove("ide-search-hit", "active");
      }
      const hits = new Set();
      for (const match of matches) {
        if (match && match.article) hits.add(match.article);
      }
      for (const article of hits) article.classList.add("ide-search-hit");
      const currentArticle = matches[index] && matches[index].article;
      if (currentArticle) currentArticle.classList.add("active");
    }
    if (typeof CSS !== "undefined" && CSS.highlights) {
      CSS.highlights.delete("ide-thread-search");
      CSS.highlights.delete("ide-thread-search-current");
      if (typeof window !== "undefined" && typeof window.Highlight === "function") {
        if (matches.length) {
          CSS.highlights.set("ide-thread-search",
            new window.Highlight(...matches.map(item => item.range)));
        }
        if (matches[index]) {
          CSS.highlights.set("ide-thread-search-current",
            new window.Highlight(matches[index].range));
        }
      }
    }
  }

  function updateThreadSearchCount(project, matches, index) {
    const count = $("ide-thread-search-count");
    if (count) count.textContent = matches.length ? `${index + 1} / ${matches.length}` : "0 / 0";
    const prev = $("ide-thread-search-prev");
    const next = $("ide-thread-search-next");
    if (prev) prev.disabled = !matches.length;
    if (next) next.disabled = !matches.length;
  }

  function focusThreadSearchMatch(project, index, options = {}) {
    const matches = project.searchMatches || [];
    if (!matches.length) {
      applyThreadSearchHighlights(matches, 0);
      updateThreadSearchCount(project, matches, 0);
      return;
    }
    const next = ((index % matches.length) + matches.length) % matches.length;
    project.searchIndex = next;
    applyThreadSearchHighlights(matches, next);
    updateThreadSearchCount(project, matches, next);
    const match = matches[next];
    if (!match || options.scroll === false) return;
    project.followOutput = false;
    const article = match.article;
    if (article && article.classList && article.classList.contains("thinking")) {
      const toggle = article.querySelector('.ide-thinking-toggle[aria-expanded="false"]');
      if (toggle) toggle.click();
    }
    const target = match.range && match.range.startContainer
      && match.range.startContainer.parentElement;
    if (target && typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ block: "center", behavior: "smooth" });
    } else if (article && typeof article.scrollIntoView === "function") {
      article.scrollIntoView({ block: "center", behavior: "smooth" });
    }
    updateJumpButton(project);
  }

  function runThreadSearch(project, options = {}) {
    if (!project || !isActive(project)) return [];
    const input = $("ide-thread-search-input");
    const query = options.query !== undefined
      ? String(options.query) : (input ? input.value : "");
    const previousQuery = project.searchQuery || "";
    const index = options.index !== undefined
      ? options.index : (previousQuery === query ? (project.searchIndex || 0) : 0);
    project.searchQuery = query;
    clearThreadSearchHighlights(project);
    const matches = threadSearchRanges(query);
    project.searchMatches = matches;
    project.searchIndex = 0;
    if (!matches.length) {
      updateThreadSearchCount(project, matches, 0);
      return matches;
    }
    focusThreadSearchMatch(project, index, { scroll: options.scroll !== false });
    return matches;
  }

  function stepThreadSearch(project, direction) {
    if (!project) return;
    const matches = project.searchMatches || [];
    if (!matches.length) {
      if (project.searchQuery) runThreadSearch(project);
      return;
    }
    focusThreadSearchMatch(project, (project.searchIndex || 0) + direction);
  }

  function openThreadSearch(project = activeProject(), options = {}) {
    if (!project || !isActive(project)) return;
    const root = $("ide-thread-search");
    const input = $("ide-thread-search-input");
    if (!root || !input) return;
    if (!project.searchOpen) {
      project.searchOpen = true;
      project.searchSavedFollow = Boolean(project.followOutput);
      project.followOutput = false;
      project.searchQuery = "";
      project.searchMatches = [];
      project.searchIndex = 0;
      project.searchOpenPrevFocus = document.activeElement;
    }
    root.classList.remove("hidden");
    if (options.query !== undefined) input.value = String(options.query);
    if (input.value) runThreadSearch(project, { query: input.value, index: project.searchIndex || 0 });
    else updateThreadSearchCount(project, [], 0);
    updateJumpButton(project);
    input.focus();
    if (typeof input.select === "function") input.select();
  }

  function syncThreadSearchBar(project) {
    const root = $("ide-thread-search");
    const input = $("ide-thread-search-input");
    if (!root || !input) return;
    const open = Boolean(project && project.searchOpen && isActive(project));
    root.classList.toggle("hidden", !open);
    if (open) {
      const query = project.searchQuery || "";
      if (input.value !== query) input.value = query;
    } else if (input.value) {
      input.value = "";
    }
    if (!open && typeof CSS !== "undefined" && CSS.highlights) {
      CSS.highlights.delete("ide-thread-search");
      CSS.highlights.delete("ide-thread-search-current");
    }
  }

  function closeThreadSearch(project = activeProject(), options = {}) {
    if (!project) {
      const root = $("ide-thread-search");
      if (root) root.classList.add("hidden");
      if (typeof CSS !== "undefined" && CSS.highlights) {
        CSS.highlights.delete("ide-thread-search");
        CSS.highlights.delete("ide-thread-search-current");
      }
      return;
    }
    const root = $("ide-thread-search");
    const input = $("ide-thread-search-input");
    clearThreadSearchHighlights(project);
    if (root) root.classList.add("hidden");
    if (input) input.value = "";
    project.searchOpen = false;
    project.searchQuery = "";
    project.searchMatches = [];
    project.searchIndex = 0;
    if (project.searchSavedFollow) {
      project.followOutput = true;
      scrollTranscript(project, true);
    } else {
      project.followOutput = false;
      updateJumpButton(project);
    }
    const previous = project.searchOpenPrevFocus;
    project.searchOpenPrevFocus = null;
    if (!options.keepFocus && previous && typeof previous.focus === "function"
        && document.contains(previous)) {
      previous.focus({ preventScroll: true });
    }
  }

  function selectedTextWithin(node) {
    try {
      const selection = window.getSelection && window.getSelection();
      if (!selection || selection.isCollapsed || !selection.rangeCount) return "";
      const text = selection.toString();
      if (!text.trim()) return "";
      const anchor = selection.anchorNode;
      const focus = selection.focusNode;
      const resolve = value => value && (value.nodeType === 1 ? value : value.parentElement);
      const anchorElement = resolve(anchor);
      const focusElement = resolve(focus);
      if (node.contains(anchorElement) || node.contains(focusElement)) return text;
      return "";
    } catch (error) {
      return "";
    }
  }

  function openThreadMarkdown(project) {
    if (!project || !project.session) {
      Studio.toast("Open a conversation first.", "info");
      return;
    }
    const handle = Studio.overlay.modal({
      key: "ide-thread-markdown", title: "Open Thread as Markdown", wide: true,
      subtitle: "A concise transcript ready to copy or save; switch to the full log for raw tool JSON.",
    });
    if (handle.reused) return;
    let full = false;
    const pre = h("pre", { class: "ide-thread-markdown",
      text: sessionMarkdown(project, project.session) });
    const toggle = Studio.ui.button("Full log", {
      small: true, title: "Switch between the concise transcript and the full raw log",
      onclick: () => {
        full = !full;
        pre.textContent = sessionMarkdown(project, project.session, { full });
        toggle.textContent = full ? "Concise view" : "Full log";
      },
    });
    handle.body.append(pre);
    handle.footer.append(
      toggle,
      Studio.ui.button("Copy Markdown", {
        icon: "copy",
        onclick: () => Studio.copy(sessionMarkdown(project, project.session, { full }), "Thread copied as Markdown"),
      }),
      Studio.ui.button("Download .md", {
        icon: "download", onclick: () => {
          const name = (project.session.title || "mariana-session")
            .replace(/[^\w.-]+/g, "-").slice(0, 60);
          Studio.download(`${name}.md`, sessionMarkdown(project, project.session, { full }), "text/markdown");
        },
      }),
      Studio.ui.button("Done", { kind: "primary", onclick: handle.close }));
  }

  function messageMenu(event, project, entry, article, role) {
    event.preventDefault();
    if (!project) return;
    const items = [];
    const selected = selectedTextWithin(article);
    if (selected) {
      items.push({ label: "Copy", icon: "copy",
        onSelect: () => Studio.copy(selected, "Copied") });
      items.push({ label: "Copy as Markdown", icon: "copy",
        onSelect: () => Studio.copy(selected, "Copied as Markdown") });
      items.push("separator");
    }
    const target = event.target && event.target.closest ? event.target : null;
    const link = target ? target.closest("a[href]") : null;
    const code = target ? target.closest("pre, code") : null;
    if (link) {
      const href = link.href || link.getAttribute("href") || "";
      if (href) {
        items.push({ label: "Copy Link", icon: "copy",
          onSelect: () => Studio.copy(href, "Link copied") });
      }
    }
    if (code) {
      items.push({ label: "Copy Code", icon: "copy",
        onSelect: () => Studio.copy(code.textContent || "", "Code copied") });
    }
    if (link || code) items.push("separator");
    if (role === "assistant") {
      items.push({ label: "Copy This Agent Response", icon: "copy",
        onSelect: () => Studio.copy(entry.text || "", "Reply copied as Markdown") });
      items.push({ label: "Regenerate Response", icon: "refresh", disabled: Boolean(project.running),
        onSelect: () => { void retryEntry(project, entry); } });
    } else {
      items.push({ label: "Copy Message", icon: "copy",
        onSelect: () => Studio.copy(entry.text || "", "Message copied as Markdown") });
      items.push({ label: "Edit and Resend", icon: "edit", disabled: Boolean(project.running),
        onSelect: () => editMessage(project, entry, article) });
    }
    if (previousUserEntry(article)) {
      items.push({ label: "Scroll to User Message", icon: "arrow-up",
        onSelect: () => scrollToUserMessageBefore(project, article) });
    }
    const root = $("ide-transcript");
    if (root.scrollTop > 1) {
      items.push({ label: "Scroll to Top", icon: "arrow-up",
        onSelect: () => scrollTranscriptTo(project, "top") });
    }
    if (root.scrollHeight - root.scrollTop - root.clientHeight > 1) {
      items.push({ label: "Scroll to Bottom", icon: "arrow-down",
        onSelect: () => scrollTranscriptTo(project, "bottom") });
    }
    items.push("separator");
    items.push({ label: "Open Thread as Markdown", icon: "file",
      onSelect: () => openThreadMarkdown(project) });
    Studio.overlay.menu({ x: event.clientX, y: event.clientY }, items,
      { label: "Message actions" });
  }

  /* Follow new output only while the reader is at the bottom.  Checking the
     distance after a large tool card is inserted is too late, so the scroll
     listener records the intent before the transcript grows.  A burst of
     stream events shares one animation frame instead of reading layout and
     scheduling a callback per event. */
  function scrollTranscript(project, force = false) {
    if (!isActive(project)) return;
    if (force) project.followOutput = true;
    if (!project.followOutput) {
      updateJumpButton(project);
      return;
    }
    const root = $("ide-transcript");
    if (project.scrollFrame) return;
    const stick = () => {
      project.scrollFrame = 0;
      if (!isActive(project) || !project.followOutput) return;
      root.scrollTop = root.scrollHeight;
      updateJumpButton(project);
    };
    root.scrollTop = root.scrollHeight;
    if (typeof requestAnimationFrame !== "function") {
      stick();
      return;
    }
    project.scrollFrame = true;
    const frame = requestAnimationFrame(stick);
    if (project.scrollFrame === true) project.scrollFrame = frame;
  }

  /* Thinking is an inline transcript block, not a full-panel takeover: while a
     turn streams the block auto-expands inside the normal scroll flow and the
     transcript follows the newest output.  When the answer starts the thought
     stays expanded instead of collapsing to the summary; the header toggle is
     the only thing that collapses it to the pinned tail. */
  function cleanReasoning(value) {
    return Studio.agentOutput && Studio.agentOutput.reasoningText
      ? Studio.agentOutput.reasoningText(value) : String(value || "");
  }

  function thinkingTailText(text) {
    const source = String(text || "");
    return source.length > THINKING_TAIL_CHARS ? `…${source.slice(-THINKING_TAIL_CHARS)}` : source;
  }

  function thinkingBlock(text, options = {}) {
    let followBody = true;
    let live = Boolean(options.live);
    let parallel = Boolean(options.parallel);
    let expanded = Boolean(options.open);
    let userSet = Boolean(options.open);
    let lastSource = null;
    let lastRaw = null;
    let lastTail = null;
    let renderedSource = "";
    let scrollFrame = 0;
    let label = live ? "Thinking" : "Thought";
    if (!live && Number.isFinite(options.seconds) && options.seconds >= 0.5) {
      label = `Thought for ${options.seconds < 10 ? options.seconds.toFixed(1) : Math.round(options.seconds)}s`;
    }

    const body = h("div", { class: "ide-thinking-body markdown" });
    body.addEventListener("scroll", () => {
      followBody = body.scrollHeight - body.scrollTop - body.clientHeight < 24;
    }, { passive: true });
    const tail = h("div", { class: "ide-thinking-tail", text: "" });
    const more = h("span", { class: "ide-thinking-more", text: "Show more" });
    const chevron = icon("chevron-right", "small");
    const summary = h("span", { class: "grow truncate", text: label });
    const panel = h("div", { class: "ide-thinking-panel hidden" }, body);
    const toggle = h("button", {
      class: "ide-thinking-toggle", type: "button", "aria-expanded": "false",
      title: "Show the full reasoning",
    }, h("span", { class: "ide-thinking-glyph", "aria-hidden": "true" }, icon("sparkle", "small")),
      summary, more, chevron);
    const element = h("div", { class: "ide-thinking hidden" }, toggle, panel, tail);

    function scrollToEnd() {
      if (scrollFrame) return;
      scrollFrame = requestAnimationFrame(() => {
        scrollFrame = 0;
        if (!panel.classList.contains("hidden")) {
          if (followBody) body.scrollTop = body.scrollHeight;
        } else {
          tail.scrollTop = tail.scrollHeight;
        }
      });
    }

    function syncLayout() {
      element.classList.toggle("live", live);
      element.classList.toggle("expanded", expanded);
      element.classList.toggle("done", !live);
      element.classList.toggle("parallel", parallel);
    }

    function setOpen(next, fromUser = false) {
      if (fromUser) userSet = true;
      expanded = Boolean(next);
      toggle.setAttribute("aria-expanded", String(expanded));
      toggle.title = expanded ? "Hide the reasoning" : "Show the full reasoning";
      const use = chevron.querySelector("use");
      if (use) use.setAttribute("href", expanded ? "#i-chevron-down" : "#i-chevron-right");
      panel.classList.toggle("hidden", !expanded);
      tail.classList.toggle("hidden", expanded || !live);
      more.textContent = expanded ? "Show less" : "Show more";
      syncLayout();
      if (!expanded && lastSource) paintTail(lastSource);
      if (expanded) {
        followBody = true;
        scrollToEnd();
      }
    }

    function paintBody(source, final = false) {
      /* While a turn is thinking the full transcript is the panel.  The live
         source is bounded by the event handler, not by this renderer, so no
         reasoning is silently dropped behind a sliding character window. */
      const visible = source;
      /* Sanitising can remove a call envelope from the middle of the text, and
         the visible window can slide while a run is active; both break the
         append-only cache in markdown.stream, so start that element fresh. */
      if (!visible.startsWith(renderedSource)) {
        Studio.markdown.reset(body);
      }
      if (final) Studio.markdown.into(body, visible);
      else {
        Studio.markdown.stream(body, visible);
        /* Code fences appear while the thought is still streaming.  Highlight
           their completed blocks now instead of waiting for the final into(). */
        Studio.markdown.enhance(body, { lazy: false, diagrams: false });
      }
      /* into() is authoritative; drop any incremental state so a late delta
         cannot append a second copy. */
      if (final) Studio.markdown.reset(body);
      renderedSource = visible;
    }

    function paintTail(source) {
      if (!live || expanded) return;
      const value = thinkingTailText(source);
      if (value === lastTail) return;
      lastTail = value;
      Studio.markdown.into(tail, value, { diagrams: false });
    }

    function update(next, flags = {}) {
      if (flags.live !== undefined) live = Boolean(flags.live);
      const raw = String(next || "");
      const source = raw === lastRaw ? (lastSource || "") : cleanReasoning(raw);
      lastRaw = raw;
      element.classList.toggle("hidden", !source.trim() && !live);
      if (source !== lastSource) {
        lastSource = source;
        paintBody(source, !live);
        paintTail(source);
      }
      summary.textContent = live ? "Thinking" : label;
      if (live && !expanded && !userSet) setOpen(true);
      syncLayout();
      scrollToEnd();
    }

    function finish(seconds) {
      if (!live) return false;
      live = false;
      element.classList.add("done");
      if (Number.isFinite(seconds) && seconds >= 0.5) {
        label = `Thought for ${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)}s`;
      } else {
        label = "Thought";
      }
      summary.textContent = label;
      element.classList.toggle("hidden", !(lastSource || "").trim());
      paintBody(lastSource || "", true);
      paintTail(lastSource || "");
      syncLayout();
      scrollToEnd();
      return true;
    }

    toggle.addEventListener("click", () => setOpen(!expanded, true));
    element.update = update;
    element.finish = finish;
    element.setParallel = next => { parallel = Boolean(next); syncLayout(); };
    setOpen(expanded);
    update(text);
    return { element, update, finish, toggle, summary };
  }

  function finishThinking(project) {
    if (!project.live || !project.live.thinking) return;
    const seconds = project.live.thinkingStarted
      ? (performance.now() - project.live.thinkingStarted) / 1000 : 0;
    project.live.thinking.finish(seconds);
  }

  function scheduleThinkingPreview(project) {
    if (!isActive(project) || !project.live || !project.live.thinking) return;
    clearTimeout(project.live.thinkingTimer);
    project.live.thinkingTimer = setTimeout(() => {
      if (!project.live || !isActive(project)) return;
      project.live.thinking.update(project.liveReasoning);
      scrollTranscript(project);
    }, 100);
  }

  const CHANGE_LABELS = { added: "Added", modified: "Modified", deleted: "Deleted" };

  function changeStatus(change) {
    if (!change) return "";
    if (change.deleted) return "deleted";
    if (change.existed === false) return "added";
    return "modified";
  }

  function pendingChanges(project) {
    const changes = project && project.session && project.session.changes;
    if (!changes || typeof changes !== "object") return [];
    return Object.entries(changes)
      .filter(([, change]) => change && !change.reverted && !change.accepted)
      .map(([path, change]) => ({ path, change, status: changeStatus(change) }))
      .sort((left, right) => left.path.localeCompare(right.path));
  }

  /* Every live change plus the folders that contain it, for the explorer's
     status colours.  Kept in sync with ``session.changes`` because the Studio
     watcher suppresses writes the agent itself makes. */
  function syncChangePaths(project) {
    if (!project) return;
    const statuses = new Map();
    const dirs = new Set();
    const changes = project.session && project.session.changes;
    if (changes && typeof changes === "object") {
      for (const [path, change] of Object.entries(changes)) {
        if (!change || change.reverted) continue;
        statuses.set(path, changeStatus(change));
        const parts = path.split("/");
        parts.pop();
        let prefix = "";
        for (const part of parts) {
          prefix = prefix ? `${prefix}/${part}` : part;
          dirs.add(prefix);
        }
      }
    }
    project.changePaths = statuses;
    project.changedDirs = dirs;
    return statuses;
  }

  function reviewUrl(project) {
    return `${sessionUrl(project.session.id)}/review`;
  }

  function reviewSignature(project) {
    const entries = pendingChanges(project);
    const sessionId = project && project.session ? project.session.id || "" : "";
    return `${sessionId}|${entries.map(({ path, change }) => {
      const diff = typeof change.diff === "string" ? change.diff : "";
      return [path, Number(change.added) || 0, Number(change.removed) || 0, diff.length,
        change.truncated ? 1 : 0, change.deleted ? 1 : 0,
        change.existed === false ? 1 : 0, change.tracked === false ? 1 : 0].join(":");
    }).join(",")}`;
  }

  function clearReviewTimers(project) {
    if (!project) return;
    if (project.reviewTimer) clearTimeout(project.reviewTimer);
    project.reviewTimer = null;
    if (project.reviewTimeout) clearTimeout(project.reviewTimeout);
    project.reviewTimeout = null;
    if (project.reviewAbort && typeof project.reviewAbort.abort === "function") {
      try { project.reviewAbort.abort(); } catch (error) { /* already settled */ }
    }
    project.reviewAbort = null;
    project.reviewPromise = null;
  }

  /* A session switch or a new edit invalidates every in-flight review response;
     otherwise a slow reply can attach one conversation's diff to another. */
  function resetReviewState(project, options = {}) {
    if (!project) return;
    clearReviewTimers(project);
    project.reviewToken = (Number(project.reviewToken) || 0) + 1;
    project.reviewLoadToken = (Number(project.reviewLoadToken) || 0) + 1;
    project.reviewData = null;
    project.reviewKey = "";
    project.reviewError = "";
    project.reviewErrorKey = "";
    project.reviewLoading = false;
    if (!options.keepExpanded) project.editsExpanded = false;
  }

  /* A review reply is only a convenience: the per-edit diffs already live in
     the transcript and session.changes.  The request is therefore bounded and
     token-checked so a hanging or stale reply can never pin the UI on a loader. */
  function loadChangeReview(project, options = {}) {
    if (!project || !project.session || !project.session.id) return Promise.resolve(null);
    const sessionId = project.session.id;
    const key = reviewSignature(project);
    if (!options.force && project.reviewData && project.reviewKey === key) {
      return Promise.resolve(project.reviewData);
    }
    if (!options.force && project.reviewPromise && project.reviewPromise.key === key
        && project.reviewPromise.sessionId === sessionId) {
      return project.reviewPromise.promise;
    }
    clearReviewTimers(project);
    const token = ++project.reviewLoadToken;
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    project.reviewAbort = controller;
    project.reviewLoading = true;
    project.reviewError = "";
    let timedOut = false;
    let timeoutId = null;
    const request = Promise.resolve().then(() => api(reviewUrl(project),
      controller ? { signal: controller.signal } : undefined));
    request.catch(() => { /* handled by the race below */ });
    const timeout = new Promise((resolve, reject) => {
      timeoutId = setTimeout(() => {
        timedOut = true;
        if (controller && typeof controller.abort === "function") {
          try { controller.abort(); } catch (error) { /* already settled */ }
        }
        reject(new Error("The diff took too long to load. Select Retry to try again."));
      }, REVIEW_LOAD_TIMEOUT);
    });
    const promise = Promise.race([request, timeout]).then(data => {
      if (token !== project.reviewLoadToken || !project.session
          || project.session.id !== sessionId) return project.reviewData;
      project.reviewData = data && typeof data === "object" ? data : { files: [] };
      project.reviewKey = key;
      project.reviewError = "";
      project.reviewErrorKey = "";
      return project.reviewData;
    }).catch(error => {
      if (token === project.reviewLoadToken && project.session
          && project.session.id === sessionId) {
        const detail = error && error.message ? error.message : String(error || "");
        project.reviewError = timedOut
          ? "The diff took too long to load. Select Retry to try again."
          : (detail || "The diff could not be loaded. Select Retry to try again.");
        project.reviewErrorKey = key;
        if (options.announce) Studio.toast(project.reviewError, "error");
      }
      return null;
    }).finally(() => {
      if (timeoutId) clearTimeout(timeoutId);
      if (token !== project.reviewLoadToken) return;
      if (project.reviewTimeout === timeoutId) project.reviewTimeout = null;
      project.reviewAbort = null;
      project.reviewPromise = null;
      project.reviewLoading = false;
      if (isActive(project) && project.session && project.session.id === sessionId) {
        renderChangeReview(project);
        void refreshEditorReview(project);
      }
    });
    project.reviewTimeout = timeoutId;
    project.reviewPromise = { key, sessionId, promise };
    return promise;
  }

  async function ensureReviewData(project, force = false) {
    if (!project || !project.session || !project.session.id) return null;
    const key = reviewSignature(project);
    if (!force && project.reviewData && project.reviewKey === key) return project.reviewData;
    if (!force && project.reviewError && project.reviewErrorKey === key) return null;
    await loadChangeReview(project, { force, silent: true });
    return project.reviewData;
  }

  function scheduleChangeReview(project) {
    if (!project || !isActive(project)) return;
    clearTimeout(project.reviewTimer);
    project.reviewTimer = setTimeout(() => {
      project.reviewTimer = null;
      if (!isActive(project) || !project.session || !project.session.id) return;
      const key = reviewSignature(project);
      if (project.reviewData && project.reviewKey === key) return;
      if (project.reviewLoading) return;
      if (project.reviewError && project.reviewErrorKey === key) return;
      void loadChangeReview(project);
    }, 180);
  }

  async function refreshSessionChanges(project, options = {}) {
    if (!project || !project.session || !project.session.id) return;
    try {
      const data = await api(sessionUrl(project.session.id));
      project.session = data.session;
      project.sessionId = data.session.id;
      project.plan = data.session.plan || project.plan;
      resetReviewState(project, { keepExpanded: true });
      if (options.review) {
        project.reviewData = options.review;
        project.reviewKey = reviewSignature(project);
      }
      cancelScheduledChangeViews(project);
      refreshChangeViews(project);
      if (isActive(project)) renderPlan(project);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function attachUndoAction(item, project) {
    if (!item || typeof item.append !== "function") return;
    const undo = h("button", {
      class: "link-button toast-action", type: "button", text: "Undo",
      title: "Undo reject (Shift+Alt+U)",
      onclick: () => {
        if (typeof item.remove === "function") item.remove();
        void undoLastReject(project);
      },
    });
    if (item.lastChild && typeof item.insertBefore === "function") {
      item.insertBefore(undo, item.lastChild);
    } else item.append(undo);
  }

  function showRejectToast(project) {
    attachUndoAction(Studio.toast("Agent changes rejected", "info"), project);
  }

  async function reviewRequest(project, path, action, hunks = []) {
    if (!project || !project.session || !project.session.id) return null;
    try {
      let result;
      if (action === "keep" || action === "revert") {
        const suffix = action === "keep" ? "keep" : "revert";
        result = await api(`${sessionUrl(project.session.id)}/changes/${suffix}`, {
          body: { path },
        });
      } else {
        result = await api(`${sessionUrl(project.session.id)}/changes/hunks`, {
          body: { path, action: action === "keep-hunk" ? "keep" : "revert", hunks },
        });
      }
      const review = result && result.review
        ? result.review : (result && Array.isArray(result.files) ? result : null);
      if (action === "revert" || action === "revert-hunk") {
        const tab = project.open.find(item => item.path === path);
        if (tab && !tab.dirty) await reloadOpenFile(project, path);
        else if (tab) tab.stale = true;
      }
      await refreshSessionChanges(project, { review });
      if (action === "revert" || action === "revert-hunk") showRejectToast(project);
      if (isActive(project)) {
        renderChangeReview(project);
        refreshReviewDialog(project);
      }
      return project.reviewData;
    } catch (error) {
      Studio.toast(error.message, "error");
      return null;
    }
  }

  function reviewHunkBlock(hunk, path = "") {
    // ``hunk.lines`` holds body lines only; a removed line whose text starts
    // with "--" appears as "--- ..." here and is still a removed line.
    const lines = (hunk.lines || []).slice(0, 200);
    return diffLines(`${hunk.header || ""}\n${lines.join("")}`, lines.length + 1, { path });
  }

  function changeReviewAction(project, name, label, onclick, options = {}) {
    const running = Boolean(project.running);
    return h("button", {
      class: "icon-button small ide-change-action", type: "button",
      title: running ? `${label} — stop the run first` : (options.title || label),
      "aria-label": label, disabled: running || Boolean(options.disabled),
      onclick,
    }, icon(name, "small"));
  }

  function changeToolEntry(project, path) {
    const transcript = (project && project.session && project.session.transcript) || [];
    for (let index = transcript.length - 1; index >= 0; index -= 1) {
      const entry = transcript[index];
      if (!entry || entry.role !== "tool") continue;
      const target = (entry.change && entry.change.path)
        || (entry.input && typeof entry.input === "object" ? entry.input.path : "")
        || (entry.output && typeof entry.output === "object" ? entry.output.path : "");
      if (target === path && EDIT_TOOLS.has(entry.tool)) return entry;
    }
    return null;
  }

  function copyDiffText(change, file) {
    if (change && typeof change.diff === "string" && change.diff) return change.diff;
    const hunks = (file && file.hunks) || [];
    return hunks.map(hunk => `${hunk.header || ""}\n${(hunk.lines || []).join("")}`).join("\n");
  }

  function openIoPopover(anchor, kind, entry) {
    const isInput = kind === "input";
    const value = isInput ? entry.input : entry.output;
    const text = typeof value === "string" ? value : pretty(value, 30000);
    const language = isInput ? "json" : (typeof value === "string" && Studio.agentOutput
      && typeof Studio.agentOutput.guessLanguage === "function"
      ? Studio.agentOutput.guessLanguage(text) : "json");
    const panel = h("div", { class: "popover ide-io-popover", role: "dialog",
      "aria-label": isInput ? "Tool input" : "Tool result" },
    h("div", { class: "ide-io-popover-head" },
      h("strong", { text: isInput ? "Input" : "Result" }),
      h("button", {
        class: "icon-button small", type: "button",
        "aria-label": `Copy ${isInput ? "input" : "result"}`,
        title: `Copy ${isInput ? "input" : "result"}`,
        onclick: () => { void Studio.copy(text, isInput ? "Tool input copied" : "Tool result copied"); },
      }, icon("copy", "small"))),
    syntaxPre(text, language));
    document.body.append(panel);
    if (Studio.overlay && typeof Studio.overlay.float === "function") {
      Studio.overlay.float(panel, anchor, { align: "start", remove: true, toggle: anchor });
    } else panel.classList.remove("hidden");
  }

  function toolIoButtons(entry) {
    if (!entry) return null;
    const input = entry.input && typeof entry.input === "object" ? entry.input : null;
    const hasOutput = entry.output !== undefined && entry.output !== null;
    if (!input && !hasOutput) return null;
    const button = (kind, iconName, label) => h("button", {
      class: "ide-io-button", type: "button",
      title: `Show ${label}`, "aria-label": `Show tool ${label}`,
      "aria-haspopup": "dialog",
      onclick: event => {
        event.preventDefault();
        event.stopPropagation();
        openIoPopover(event.currentTarget, kind, entry);
      },
    }, icon(iconName, "small"), icon("chevron-down", "small"));
    return h("div", { class: "ide-diff-foot" },
      input ? button("input", "arrow-down", "input") : null,
      hasOutput ? button("output", "arrow-up", "result") : null);
  }

  function reviewFileMap(project) {
    const files = new Map();
    for (const file of (project && project.reviewData && project.reviewData.files) || []) {
      if (file && file.path) files.set(file.path, file);
    }
    return files;
  }

  function fileCountLabel(count) {
    return `${count} file${count === 1 ? "" : "s"}`;
  }

  /* Zed's edit card and diff editor show animated placeholder bars while the
     edit is still being prepared.  It is purely decorative: the real diff is
     rendered immediately when the tool or session already carries one. */
  function diffLoadingBars(label = "Loading diff") {
    const widths = ["w-4-5", "w-1-4", "w-2-4", "w-3-5", "w-2-5"];
    return h("div", { class: "ide-diff-loading", role: "status", "aria-label": label },
      widths.map(width => h("span", { class: `ide-diff-loading-bar ${width}` })));
  }

  function reviewErrorNotice(project) {
    return h("div", { class: "ide-review-error", role: "alert" },
      h("span", { class: "grow", text: project.reviewError
        || "The diff could not be loaded. Select Retry to try again." }),
      h("button", {
        class: "button small ghost", type: "button", text: "Retry",
        title: "Load the review data again",
        onclick: () => {
          project.reviewError = "";
          project.reviewErrorKey = "";
          void loadChangeReview(project, { force: true });
        },
      }));
  }

  function changeReviewHunk(project, path, file, hunk, index) {
    const accepted = (file.accepted_hunks || []).includes(hunk.index);
    const blocked = Boolean(project.running || file.truncated || file.tracked === false);
    const deleted = Boolean(file.deleted);
    const total = (file.hunks || []).length;
    const revert = async () => {
      if (await reviewRequest(project, path, "revert-hunk", [hunk.index])) {
        renderChangeReview(project);
        refreshReviewDialog(project);
      }
    };
    const keep = async () => {
      if (await reviewRequest(project, path, "keep-hunk", [hunk.index])) {
        renderChangeReview(project);
        refreshReviewDialog(project);
      }
    };
    return h("div", { class: "ide-change-hunk",
      dataset: { path, hunk: String(hunk.index) } },
    h("div", { class: "ide-change-hunk-head" },
      h("button", {
        class: "icon-button small ide-change-hunk-label", type: "button",
        title: deleted ? "Deleted by this conversation" : `Open ${path} at line ${hunk.new_start}`,
        "aria-label": `Open hunk ${index + 1} of ${total} at line ${hunk.new_start}`,
        disabled: deleted,
        onclick: () => openFile(path, Number(hunk.new_start) || 0),
      }, icon("external", "small")),
      h("span", { class: "grow" }),
      accepted ? h("span", { class: "sr-only", text: "kept" }) : null,
      h("button", {
        class: "button small ghost ide-hunk-action", type: "button", text: "Reject",
        title: blocked ? "Wait until file edits are complete." : "Revert this hunk",
        "aria-label": `Revert hunk ${index + 1} of ${path}`,
        disabled: blocked, onclick: () => { void revert(); },
      }),
      h("button", {
        class: "button small ghost ide-hunk-action", type: "button", text: "Keep",
        title: accepted ? "Hunk already kept" : (blocked ? "Wait until file edits are complete." : "Keep this hunk"),
        "aria-label": `Keep hunk ${index + 1} of ${path}`,
        disabled: accepted || blocked, onclick: () => { void keep(); },
      })),
    reviewHunkBlock(hunk, path));
  }

  /* A review-dialog card for one changed file: keep/revert hunks individually
     or the file as a whole.  The activity bar itself never renders a second
     scrolling diff pane; this card appears only in the on-demand review view. */
  function changeReviewRow(project, entry, files) {
    const { path, change, status } = entry;
    const file = files ? files.get(path) : null;
    const hunks = (file && file.hunks) || [];
    const deleted = status === "deleted";
    const blocked = Boolean(project.running);
    const diffText = copyDiffText(change, file);
    const toolEntry = changeToolEntry(project, path) || { input: { path }, output: change };
    const openLine = Number((hunks[0] && hunks[0].new_start) || change.line) || 0;
    const row = h("div", { class: "ide-change-row ide-change-card",
      dataset: { path } },
    h("div", { class: "ide-change-row-head" },
      h("button", {
        class: "ide-change-file", type: "button",
        title: deleted ? `${path} — deleted by this conversation` : `Go to File\n${path}`,
        "aria-label": `${CHANGE_LABELS[status] || "Changed"} file ${path}${deleted ? "" : "; open"}`,
        disabled: deleted,
        onclick: () => openFile(path, openLine),
      }, icon("file", "small"), h("span", { class: "truncate", text: path })),
      h("span", { class: "ide-change-pill", title: "Lines added and removed" },
        h("span", { class: "diff-stat add", text: `+${Number(change.added) || 0}` }),
        h("span", { class: "diff-stat del", text: `−${Number(change.removed) || 0}` })),
      h("span", { class: "grow" }),
      h("div", { class: "ide-diff-actions" },
        h("button", {
          class: "icon-button small", type: "button",
          title: `Open ${path}`, "aria-label": `Open ${path}`, disabled: deleted,
          onclick: event => { event.stopPropagation(); openFile(path, openLine); },
        }, icon("external", "small")),
        h("button", {
          class: "icon-button small", type: "button",
          title: `Copy diff for ${path}`, "aria-label": `Copy diff for ${path}`,
          onclick: event => {
            event.stopPropagation();
            if (!diffText) {
              Studio.toast("This change has no textual diff to copy.", "info");
              return;
            }
            void Studio.copy(diffText, "Diff copied");
          },
        }, icon("copy", "small")),
        h("button", {
          class: "button small ghost ide-edited-action", type: "button", text: "Reject",
          title: blocked ? "Wait until file edits are complete." : `Revert ${path}`,
          "aria-label": `Revert file ${path}`, disabled: blocked,
          onclick: event => {
            event.stopPropagation();
            void reviewRequest(project, path, "revert");
          },
        }),
        h("button", {
          class: "button small ghost ide-edited-action", type: "button", text: "Keep",
          title: blocked ? "Wait until file edits are complete." : `Keep ${path}`,
          "aria-label": `Keep file ${path}`, disabled: blocked,
          onclick: event => {
            event.stopPropagation();
            void reviewRequest(project, path, "keep");
          },
        }))));
    const body = h("div", { class: "ide-change-body" });
    if (hunks.length) {
      hunks.forEach((hunk, index) => body.append(changeReviewHunk(project, path, file, hunk, index)));
    } else if (diffText) {
      body.append(diffLines(diffText, 500, { path }));
      if (file) {
        body.append(h("p", { class: "help", text: change.deleted
          ? "This file was deleted by the conversation."
          : "No textual hunks; keep or revert the whole file." }));
      } else if (project.reviewLoading) {
        body.append(diffLoadingBars("Loading hunk controls"));
      } else if (project.reviewError) {
        body.append(reviewErrorNotice(project));
      }
    } else if (project.reviewLoading) {
      body.append(diffLoadingBars("Loading diff"));
    } else if (project.reviewError) {
      body.append(reviewErrorNotice(project));
    } else {
      body.append(h("p", { class: "help", text: change.tracked === false
        ? "Binary, large or ignored file; review it as a whole."
        : change.deleted
          ? "This file was deleted by the conversation."
          : "No textual hunks; keep or revert the whole file." }));
    }
    if (file && file.truncated) {
      body.append(h("p", { class: "help", text: "The diff is too large for hunk review; keep or revert the whole file." }));
    }
    if (file && file.tracked === false) {
      body.append(h("p", { class: "help", text: "Binary, large or ignored file; review it as a whole." }));
    }
    const io = toolIoButtons(toolEntry);
    if (io) body.append(io);
    row.append(body);
    return row;
  }

  /* One compact row in Zed's "Edits" activity bar: file name, parent folder,
     diff stat and hover/focus Review / Reject / Keep actions. */
  function editedFileRow(project, entry) {
    const { path, change, status } = entry;
    const deleted = status === "deleted";
    const blocked = Boolean(project.running);
    const slash = path.lastIndexOf("/");
    const name = slash >= 0 ? path.slice(slash + 1) : path;
    const dir = slash > 0 ? path.slice(0, slash + 1) : "";
    const line = Number(change.line) || 0;
    const open = () => { if (!deleted) openFile(path, line); };
    const disabledTitle = "Wait until file edits are complete.";
    return h("div", { class: "ide-change-row ide-edited-row", dataset: { path }, role: "listitem" },
    h("button", {
      class: "ide-change-file", type: "button",
      title: deleted ? `${path} — deleted by this conversation` : `Go to File\n${path}`,
      "aria-label": `${CHANGE_LABELS[status] || "Changed"} file ${path}${deleted ? "" : "; open"}`,
      disabled: deleted, onclick: open,
    }, icon("file", "small"),
    h("span", { class: "ide-edited-name", text: name }),
    dir ? h("span", { class: "ide-edited-dir", text: dir }) : null),
    h("span", { class: "grow" }),
    h("span", { class: "ide-change-pill", title: "Lines added and removed" },
      h("span", { class: "diff-stat add", text: `+${Number(change.added) || 0}` }),
      h("span", { class: "diff-stat del", text: `−${Number(change.removed) || 0}` })),
    h("div", { class: "ide-diff-actions ide-edited-actions" },
      h("button", {
        class: "button small ghost ide-edited-action", type: "button", text: "Review",
        title: deleted ? "Deleted by this conversation" : `Review ${path}`,
        disabled: deleted,
        onclick: event => { event.stopPropagation(); open(); },
      }),
      h("button", {
        class: "button small ghost ide-edited-action", type: "button", text: "Reject",
        title: blocked ? disabledTitle : `Reject ${path}`,
        "aria-label": `Revert file ${path}`, disabled: blocked,
        onclick: event => { event.stopPropagation(); void reviewRequest(project, path, "revert"); },
      }),
      h("button", {
        class: "button small ghost ide-edited-action", type: "button", text: "Keep",
        title: blocked ? disabledTitle : `Keep ${path}`,
        "aria-label": `Keep file ${path}`, disabled: blocked,
        onclick: event => { event.stopPropagation(); void reviewRequest(project, path, "keep"); },
      })));
  }

  function renderReviewDialogBody(project) {
    const dialog = project && project.reviewDialog;
    if (!dialog || !dialog.dialog || !dialog.dialog.open) return;
    const footer = dialog.footer || dialog.handle.footer;
    Studio.ui.render(dialog.body);
    Studio.ui.render(footer);
    const entries = pendingChanges(project);
    const blocked = Boolean(project.running);
    if (!entries.length) {
      Studio.ui.render(dialog.body, Studio.ui.empty({
        compact: true, icon: "check", title: "No changes to review",
        text: "Every edit from this conversation has been kept or rejected.",
        actions: [Studio.ui.button("Continue Iterating", {
          kind: "primary", small: true, onclick: () => {
            if (dialog.handle && typeof dialog.handle.close === "function") dialog.handle.close();
          },
        })],
      }));
      footer.append(Studio.ui.button("Done", {
        small: true, kind: "primary", onclick: () => {
          if (dialog.handle && typeof dialog.handle.close === "function") dialog.handle.close();
        },
      }));
      return;
    }
    const files = reviewFileMap(project);
    const added = entries.reduce((sum, entry) => sum + (Number(entry.change.added) || 0), 0);
    const removed = entries.reduce((sum, entry) => sum + (Number(entry.change.removed) || 0), 0);
    const summary = h("div", { class: "ide-review-summary" },
      h("span", { class: "ide-change-total" },
        h("span", { class: "ide-change-label", text: "Edits" }),
        h("span", { class: "ide-change-dot", "aria-hidden": "true", text: "•" }),
        h("span", { class: "ide-change-count", text: fileCountLabel(entries.length) }),
        h("span", { class: "ide-change-dot", "aria-hidden": "true", text: "•" }),
        h("span", { class: "diff-stat add", text: `+${added}` }),
        h("span", { class: "diff-stat del", text: `−${removed}` })));
    const list = h("div", { class: "ide-review-list" });
    for (const entry of entries) list.append(changeReviewRow(project, entry, files));
    Studio.ui.render(dialog.body, summary, list);
    footer.append(
      Studio.ui.button("Reject All", {
        small: true, disabled: blocked,
        title: blocked ? "Wait until file edits are complete." : "Reject All (Alt+Shift+Z)",
        onclick: () => { void rejectAllChanges(project); },
      }),
      Studio.ui.button("Keep All", {
        small: true, disabled: blocked,
        title: blocked ? "Wait until file edits are complete." : "Keep All (Alt+Shift+Y)",
        onclick: () => { void keepAllChanges(project); },
      }),
      Studio.ui.button("Done", {
        small: true, kind: "primary", onclick: () => {
          if (dialog.handle && typeof dialog.handle.close === "function") dialog.handle.close();
        },
      }));
    const key = reviewSignature(project);
    if (project.reviewKey !== key && !project.reviewLoading
        && project.reviewErrorKey !== key) scheduleChangeReview(project);
  }

  function refreshReviewDialog(project) {
    if (!project || !project.reviewDialog) return;
    const dialog = project.reviewDialog;
    if (!dialog.dialog || !dialog.dialog.open) {
      project.reviewDialog = null;
      return;
    }
    renderReviewDialogBody(project);
  }

  function closeReviewDialog(project) {
    const dialog = project && project.reviewDialog;
    if (project) project.reviewDialog = null;
    if (dialog && dialog.handle && typeof dialog.handle.close === "function") dialog.handle.close();
  }

  function openReviewDialog(project) {
    if (!project || !project.session) return false;
    if (!Studio.overlay || typeof Studio.overlay.modal !== "function") {
      project.editsExpanded = true;
      renderChangeReview(project);
      return false;
    }
    if (project.reviewDialog && project.reviewDialog.dialog && project.reviewDialog.dialog.open) {
      refreshReviewDialog(project);
      return true;
    }
    const body = h("div", { class: "ide-agent ide-review-dialog" });
    const key = `ide-review-changes:${project.viewId || project.id || "ide"}`;
    const handle = Studio.overlay.modal({
      key, title: "Review Changes", wide: true,
      subtitle: "Pending edits from this conversation", content: [body],
      onClose: () => {
        if (project.reviewDialog && project.reviewDialog.handle === handle) {
          project.reviewDialog = null;
        }
      },
    });
    project.reviewDialog = { handle, dialog: handle.dialog, body,
      footer: handle.footer, sessionId: project.session.id };
    renderReviewDialogBody(project);
    const first = body.querySelector(".ide-change-file");
    if (first && typeof first.focus === "function") first.focus({ preventScroll: true });
    return true;
  }

  /* The conversation's pending edits live in Zed's bottom "Edits" activity
     bar, collapsed by default; per-edit diffs are inline in the transcript and
     the full hunk review opens on demand. */
  function renderChangeReview(project) {
    if (!isActive(project)) return;
    const root = $("ide-change-review");
    if (!root) return;
    syncChangePaths(project);
    const entries = pendingChanges(project);
    root.classList.toggle("hidden", !entries.length);
    if (!entries.length) {
      Studio.ui.render(root);
      refreshReviewDialog(project);
      if (project.followOutput) scrollTranscript(project);
      return;
    }
    const key = reviewSignature(project);
    const added = entries.reduce((sum, entry) => sum + (Number(entry.change.added) || 0), 0);
    const removed = entries.reduce((sum, entry) => sum + (Number(entry.change.removed) || 0), 0);
    const expanded = Boolean(project.editsExpanded);
    const blocked = Boolean(project.running);
    const disabledTitle = "Wait until file edits are complete.";
    const head = h("div", { class: "ide-change-head" },
      h("button", {
        class: "ide-change-toggle", type: "button",
        "aria-expanded": String(expanded), "aria-controls": "ide-change-list",
        title: expanded ? "Collapse edited files" : "Expand edited files",
        onclick: () => {
          project.editsExpanded = !project.editsExpanded;
          renderChangeReview(project);
        },
      },
      h("span", { class: "ide-chevron" }, icon(expanded ? "chevron-down" : "chevron-right", "small")),
      h("span", { class: "ide-change-total" },
        h("span", { class: "ide-change-label", text: "Edits" }),
        h("span", { class: "ide-change-dot", "aria-hidden": "true", text: "•" }),
        h("span", { class: "ide-change-count", text: fileCountLabel(entries.length) }),
        h("span", { class: "ide-change-dot", "aria-hidden": "true", text: "•" }),
        h("span", { class: "diff-stat add", text: `+${added}` }),
        h("span", { class: "diff-stat del", text: `−${removed}` }))),
      h("span", { class: "grow" }),
      h("div", { class: "ide-change-head-actions" },
        h("button", {
          class: "icon-button small ide-change-action", type: "button",
          "aria-label": "Review Changes", title: "Review Changes",
          onclick: () => focusChangeReview(project),
        }, icon("list", "small")),
        h("span", { class: "ide-action-sep", "aria-hidden": "true" }),
        h("button", {
          class: "button small ghost ide-change-action", type: "button", text: "Reject All",
          title: blocked ? disabledTitle : "Reject All (Alt+Shift+Z)",
          disabled: blocked, onclick: () => { void rejectAllChanges(project); },
        }),
        h("button", {
          class: "button small ghost ide-change-action", type: "button", text: "Keep All",
          title: blocked ? disabledTitle : "Keep All (Alt+Shift+Y)",
          disabled: blocked, onclick: () => { void keepAllChanges(project); },
        })));
    const children = [head];
    if (expanded) {
      const list = h("div", { id: "ide-change-list", class: "ide-change-list", role: "list" });
      for (const entry of entries) list.append(editedFileRow(project, entry));
      children.push(list);
    }
    Studio.ui.render(root, ...children);
    if (project.reviewKey !== key && !project.reviewLoading
        && project.reviewErrorKey !== key) scheduleChangeReview(project);
    refreshReviewDialog(project);
    if (project.followOutput) scrollTranscript(project);
  }

  function focusChangeReview(project) {
    if (!project || !project.session) {
      Studio.toast("Open a conversation with changes first.", "info");
      return;
    }
    if (!pendingChanges(project).length) {
      Studio.toast("This conversation has no pending changes.", "info");
      return;
    }
    if (!openReviewDialog(project)) {
      renderChangeReview(project);
      const root = $("ide-change-review");
      if (!root) return;
      root.scrollIntoView({ block: "nearest" });
      const first = root.querySelector(".ide-change-file");
      if (first) first.focus({ preventScroll: true });
      return;
    }
    const body = project.reviewDialog && project.reviewDialog.body;
    const first = body && typeof body.querySelector === "function"
      ? body.querySelector(".ide-change-file") : null;
    if (first && typeof first.focus === "function") first.focus({ preventScroll: true });
  }

  function inReviewSurface(project, element) {
    if (!element) return false;
    const bar = $("ide-change-review");
    if (bar && typeof bar.contains === "function" && bar.contains(element)) return true;
    const dialog = project && project.reviewDialog;
    return Boolean(dialog && dialog.body && typeof dialog.body.contains === "function"
      && dialog.body.contains(element));
  }

  function pendingChangeTarget(project) {
    const active = document.activeElement;
    const roots = [];
    if (project && project.reviewDialog && project.reviewDialog.body) {
      roots.push(project.reviewDialog.body);
    }
    const review = $("ide-change-review");
    if (review) roots.push(review);
    for (const root of roots) {
      if (!active || !root || typeof root.contains !== "function" || !root.contains(active)) continue;
      const hunk = active.closest(".ide-change-hunk");
      if (hunk && hunk.dataset.path) {
        const index = Number(hunk.dataset.hunk);
        if (Number.isInteger(index)) {
          return { kind: "hunk", path: hunk.dataset.path, hunk: index };
        }
      }
      const row = active.closest(".ide-change-row");
      if (row && row.dataset.path) return { kind: "file", path: row.dataset.path };
    }
    const entries = pendingChanges(project);
    if (!entries.length) return null;
    return { kind: "file", path: entries[0].path };
  }

  async function keepFocusedChange(project) {
    if (!project || !project.session || !project.session.id) {
      Studio.toast("Open a conversation with changes first.", "info");
      return false;
    }
    if (project.running) {
      Studio.toast("Stop the active run before reviewing its changes.", "info");
      return false;
    }
    const target = pendingChangeTarget(project);
    if (!target) {
      Studio.toast("This conversation has no pending changes.", "info");
      return false;
    }
    if (target.kind === "hunk") {
      const result = await reviewRequest(project, target.path, "keep-hunk", [target.hunk]);
      if (result && isActive(project)) renderChangeReview(project);
      return Boolean(result);
    }
    const result = await reviewRequest(project, target.path, "keep");
    if (result && isActive(project)) renderChangeReview(project);
    return Boolean(result);
  }

  async function rejectFocusedChange(project) {
    if (!project || !project.session || !project.session.id) {
      Studio.toast("Open a conversation with changes first.", "info");
      return false;
    }
    if (project.running) {
      Studio.toast("Stop the active run before reviewing its changes.", "info");
      return false;
    }
    const target = pendingChangeTarget(project);
    if (!target) {
      Studio.toast("This conversation has no pending changes.", "info");
      return false;
    }
    if (target.kind === "hunk") {
      const result = await reviewRequest(project, target.path, "revert-hunk", [target.hunk]);
      if (result && isActive(project)) renderChangeReview(project);
      return Boolean(result);
    }
    const result = await reviewRequest(project, target.path, "revert");
    if (result && isActive(project)) renderChangeReview(project);
    return Boolean(result);
  }

  async function keepAllChanges(project) {
    if (!project || !project.session || !project.session.id) {
      Studio.toast("Open a conversation with changes first.", "info");
      return false;
    }
    if (project.running) {
      Studio.toast("Stop the active run before reviewing its changes.", "info");
      return false;
    }
    const entries = pendingChanges(project);
    if (!entries.length) {
      Studio.toast("This conversation has no pending changes.", "info");
      return false;
    }
    let kept = 0;
    for (const entry of entries) {
      const result = await reviewRequest(project, entry.path, "keep");
      if (!result) break;
      kept += 1;
    }
    if (isActive(project)) {
      renderChangeReview(project);
      refreshReviewDialog(project);
    }
    if (kept) Studio.toast(`Kept ${kept} file${kept === 1 ? "" : "s"}.`, "success");
    return kept > 0;
  }

  async function rejectAllChanges(project) {
    if (!project || !project.session || !project.session.id) {
      Studio.toast("Open a conversation with changes first.", "info");
      return false;
    }
    if (project.running) {
      Studio.toast("Stop the active run before reverting its changes.", "info");
      return false;
    }
    if (!pendingChanges(project).length) {
      Studio.toast("This conversation has no pending changes.", "info");
      return false;
    }
    if (activeProject() !== project) return false;
    await revertSession();
    return true;
  }

  async function undoLastReject(project) {
    if (!project || !project.session || !project.session.id) {
      Studio.toast("Open a conversation with a rejected change first.", "info");
      return false;
    }
    if (project.running) {
      Studio.toast("Stop the active run before undoing a rejected change.", "info");
      return false;
    }
    try {
      const result = await api(
        `${sessionUrl(project.session.id)}/changes/undo-reject`, { body: {} });
      const paths = Array.isArray(result.paths) ? result.paths : [];
      for (const path of paths) {
        const tab = project.open.find(item => item.path === path);
        if (tab && !tab.dirty) await reloadOpenFile(project, path);
        else if (tab) tab.stale = true;
      }
      const review = result.review
        || (Array.isArray(result.files) ? result : null);
      await refreshSessionChanges(project, { review });
      if (isActive(project)) {
        renderChangeReview(project);
        refreshReviewDialog(project);
        renderPlan(project);
        void refreshTree(project, { deep: true });
      }
      Studio.toast("Restored the last rejected change.", "success");
      return true;
    } catch (error) {
      Studio.toast(error.message, "error");
      return false;
    }
  }

  async function refreshEditorReview(project) {
    if (!isActive(project)) return;
    const token = ++project.reviewToken;
    const tab = activeTab(project);
    const change = tab && project.session && project.session.changes
      ? project.session.changes[tab.path] : null;
    if (!tab || !tab.editor || !change || change.reverted || change.accepted) {
      if (tab && tab.editor && tab.editor.clearReview) tab.editor.clearReview();
      return;
    }
    let data;
    try {
      data = await ensureReviewData(project);
    } catch (error) {
      return;
    }
    if (token !== project.reviewToken || !isActive(project)) return;
    const file = ((data && data.files) || []).find(item => item.path === tab.path);
    if (!file || file.accepted) {
      if (tab.editor.clearReview) tab.editor.clearReview();
      return;
    }
    if (tab.editor.setReview) {
      tab.editor.setReview(file.added_lines, file.removed_anchors, {
        word_spans: file.word_spans,
      });
    }
  }

  function refreshChangeViews(project, options = {}) {
    if (!project) return;
    syncChangePaths(project);
    renderChangeReview(project);
    if (!isActive(project)) return;
    paintTreeWindow(project, true);
    if (options.editor !== false) void refreshEditorReview(project);
  }

  function cancelScheduledChangeViews(project) {
    if (!project || project.changeViewFrame === null) return;
    if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(project.changeViewFrame);
    else clearTimeout(project.changeViewFrame);
    project.changeViewFrame = null;
    project.changeViewOptions = null;
  }

  /* A multi-file agent run emits one change event per write. Coalesce the visual
     refresh to one animation frame so the card, tree and review decorations are
     rebuilt once per batch instead of once per file. */
  function scheduleChangeViews(project, options = {}) {
    if (!project) return;
    const pending = project.changeViewOptions || (project.changeViewOptions = {});
    if (options.editor !== undefined) pending.editor = Boolean(options.editor);
    if (options.review !== undefined) pending.review = Boolean(options.review);
    if (project.changeViewFrame !== null) return;
    const run = () => {
      project.changeViewFrame = null;
      const merged = project.changeViewOptions || {};
      project.changeViewOptions = null;
      if (isActive(project)) refreshChangeViews(project, merged);
    };
    project.changeViewFrame = typeof requestAnimationFrame === "function"
      ? requestAnimationFrame(run) : setTimeout(run, 16);
  }


  function renderQueue(project) {
    if (!isActive(project)) return;
    const root = $("ide-queue");
    const queue = project.queue || [];
    let key = `${project.id}\u0000${project.running ? 1 : 0}\u0000${project.queueCollapsed ? 1 : 0}\u0000`;
    for (const item of queue) key += `\u0001${item.steering ? 1 : 0}:${item.message}`;
    const domReady = queue.length ? root.childElementCount > 0 : root.childElementCount === 0;
    if (queueProject === project && queueKey === key && domReady
      && root.classList.contains("hidden") === !queue.length) return;
    queueProject = project;
    queueKey = key;
    root.classList.toggle("hidden", !queue.length);
    Studio.ui.render(root);
    if (!queue.length) return;
    const collapsed = Boolean(project.queueCollapsed);
    const clearable = queue.filter(item => !item.steering).length;
    root.append(h("div", { class: "ide-queue-head", role: "presentation" },
      h("button", {
        class: "ide-queue-toggle", type: "button", "aria-expanded": String(!collapsed),
        title: collapsed ? "Show queued messages" : "Hide queued messages",
        onclick: () => { project.queueCollapsed = !collapsed; renderQueue(project); },
      }, icon(collapsed ? "chevron-right" : "chevron-down", "small"),
      h("strong", { text: `${queue.length} Queued Message${queue.length === 1 ? "" : "s"}` })),
      h("span", { class: "spacer" }),
      h("button", {
        class: "link-button ide-queue-clear", type: "button", disabled: !clearable,
        title: "Clear all queued messages", onclick: () => clearQueue(project),
      }, h("span", { text: "Clear All" }))));
    if (collapsed) return;
    queue.forEach((item, index) => {
      const locked = Boolean(item.steering);
      const steerTitle = locked
        ? "This message is already steering the run"
        : project.running
          ? "Steer: interrupt the agent at its next step to send this message. When off, queued messages wait for the agent to finish."
          : "Steer is available while a run is active";
      const row = h("div", {
        class: `ide-queue-item${index === 0 ? " next" : ""}${locked ? " steered" : ""}`,
        role: "listitem",
      },
      h("span", { class: "ide-queue-index", title: index === 0 ? "Next message" : `Position ${index + 1}` },
        index === 0 ? icon("step", "small") : h("span", { text: String(index + 1) })),
      h("span", { class: "ide-queue-text", text: item.message, title: item.message }),
      h("div", { class: "ide-queue-actions row" },
        h("button", {
          class: `icon-button small ide-queue-steer${locked ? " active" : ""}`, type: "button",
          "aria-label": locked ? "Steering the current run" : "Steer the current run",
          "aria-pressed": String(locked),
          disabled: Boolean(item.steering) || !project.running,
          title: steerTitle, onclick: () => steerQueued(project, index),
        }, icon("bolt", "small")),
        h("button", {
          class: "icon-button small", type: "button", "aria-label": "Edit queued message",
          disabled: Boolean(item.steering),
          title: locked ? "This message is already steering the run" : "Edit this queued message",
          onclick: () => editQueued(project, index),
        }, icon("edit", "small")),
        h("button", {
          class: "icon-button small", type: "button", "aria-label": "Remove queued message",
          disabled: Boolean(item.steering),
          title: locked ? "This message is already steering the run" : "Remove this queued message",
          onclick: () => { project.queue.splice(index, 1); renderQueue(project); },
        }, icon("trash", "small")),
        Studio.ui.button("Send Now", {
          small: true, disabled: Boolean(item.steering),
          title: locked ? "This message is already steering the run"
            : "Stop the current run and send this message now",
          onclick: () => sendQueuedNow(project, index),
        })));
      root.append(row);
    });
  }

  function firstQueueIndex(project) {
    return (project && project.queue || []).findIndex(item => !item.steering);
  }

  function clearQueue(project) {
    if (!project || !(project.queue || []).length) return false;
    const kept = project.queue.filter(item => item.steering);
    const removed = project.queue.length - kept.length;
    if (!removed) {
      Studio.toast("Only messages already steering the run remain.", "info");
      return false;
    }
    project.queue = kept;
    renderQueue(project);
    Studio.toast(`Cleared ${removed} queued message${removed === 1 ? "" : "s"}.`, "info");
    return true;
  }

  function removeFirstQueued(project) {
    const index = firstQueueIndex(project);
    if (index < 0) return false;
    project.queue.splice(index, 1);
    renderQueue(project);
    return true;
  }

  function editFirstQueued(project) {
    const index = firstQueueIndex(project);
    if (index < 0) return false;
    editQueued(project, index);
    return true;
  }

  function steerFirstQueued(project) {
    if (!project || !project.running || !project.runId) return false;
    const index = firstQueueIndex(project);
    if (index < 0) return false;
    void steerQueued(project, index);
    return true;
  }

  function sendNextQueued(project) {
    const index = firstQueueIndex(project);
    if (index < 0) return false;
    void sendQueuedNow(project, index);
    return true;
  }

  function restoreLastQueued(project) {
    if (!project || !(project.queue || []).length) return false;
    let index = project.queue.length - 1;
    while (index >= 0 && project.queue[index].steering) index -= 1;
    if (index < 0) return false;
    const item = project.queue.splice(index, 1)[0];
    const input = $("ide-message");
    const existing = input.value;
    const next = existing.trim()
      ? `${existing.replace(/\s+$/, "")}\n\n${item.message}` : item.message;
    input.value = next;
    project.draft = next;
    if (Array.isArray(item.attachments) && item.attachments.length) {
      project.attachments = [...(project.attachments || []), ...item.attachments];
      renderAttachments(project);
    }
    renderQueue(project);
    onComposerInput();
    input.focus();
    if (typeof input.setSelectionRange === "function") input.setSelectionRange(next.length, next.length);
    return true;
  }

  async function sendQueuedNow(project, index) {
    const item = project.queue ? project.queue[index] : null;
    if (!item || item.steering) return;
    if (project.immediate) {
      Studio.toast("A message is already waiting to send as soon as the run stops.", "info");
      return;
    }
    project.queue.splice(index, 1);
    renderQueue(project);
    if (!project.running) {
      const sent = await sendMessage({ project, message: item.message,
        attachments: item.attachments, force: true, queued: true });
      if (!sent) {
        project.queue.unshift(item);
        renderQueue(project);
      }
      return;
    }
    project.immediate = item;
    setStatus(project, "Stopping the current run to send your message now…");
    renderCompose(project);
    const stopped = await stopRun(project, { quiet: true });
    if (!stopped && project.running && project.immediate === item) {
      setStatus(project, "The run could not be stopped; your message will send when it finishes.");
    }
    if (!project.running && project.immediate === item) {
      project.immediate = null;
      const sent = await sendMessage({ project, message: item.message,
        attachments: item.attachments, force: true, queued: true });
      if (!sent) {
        project.queue.unshift(item);
        renderQueue(project);
      }
    }
  }

  function visionNoticeText(project) {
    const items = project.attachments || [];
    if (!items.some(item => item && item.kind === "image")) return "";
    const id = project.model || state.model || (isActive(project) ? $("ide-model").value : "");
    if (!id || !Studio.models || typeof Studio.models.get !== "function") return "";
    const entry = Studio.models.get(id);
    const capabilities = entry && entry.capabilities ? entry.capabilities : null;
    if (!capabilities || capabilities.images) return "";
    const visual = state.info && state.info.visual && state.info.visual.vision;
    if (visual && visual.configured) {
      return "The selected model cannot view images directly. The agent can still inspect the image with image.inspect or vision.analyze.";
    }
    return "The selected model cannot view images. Configure a vision endpoint in Settings, or the agent can still inspect the file with image.inspect.";
  }

  function renderAttachments(project) {
    if (!isActive(project)) return;
    const root = $("ide-attachments");
    const items = project.attachments || [];
    const visionNote = visionNoticeText(project);
    let key = `${project.id}\u0000${visionNote}\u0000`;
    for (const item of items) {
      key += `\u0001${item.id || ""}:${item.name || ""}:${item.kind || ""}:${item.mime || ""}:${item.size || 0}`;
    }
    const expected = items.length + (visionNote ? 1 : 0);
    if (attachmentsProject === project && attachmentsKey === key
      && root.childElementCount === expected
      && root.classList.contains("hidden") === !items.length) return;
    attachmentsProject = project;
    attachmentsKey = key;
    root.classList.toggle("hidden", !items.length);
    Studio.ui.render(root);
    items.forEach((item, index) => {
      const chip = h("div", { class: `ide-attachment ${item.kind === "image" ? "image" : "file"}`, title: item.name },
        item.kind === "image"
          ? h("img", { src: item.data_url, alt: item.name || "Attached image" })
          : h("span", { class: "ide-attachment-file" },
              icon("file", "small"), h("span", { class: "truncate", text: item.name || "file" })),
        h("button", {
          class: "icon-button small", type: "button",
          "aria-label": `Remove ${item.name || "attachment"}`,
          onclick: () => { project.attachments.splice(index, 1); renderAttachments(project); },
        }, icon("x", "small")));
      root.append(chip);
    });
    if (visionNote) {
      root.append(h("p", { class: "ide-vision-note", role: "status", text: visionNote }));
    }
  }

  function editQueued(project, index) {
    const item = project.queue[index];
    if (!item || item.steering) return;
    project.queue.splice(index, 1);
    const input = $("ide-message");
    const existing = input.value;
    const next = existing.trim() ? `${existing.replace(/\s+$/, "")}\n\n${item.message}` : item.message;
    input.value = next;
    project.draft = next;
    if (Array.isArray(item.attachments) && item.attachments.length) {
      project.attachments = [...(project.attachments || []), ...item.attachments];
      renderAttachments(project);
    }
    renderQueue(project);
    onComposerInput();
    input.focus();
    if (typeof input.setSelectionRange === "function") input.setSelectionRange(next.length, next.length);
  }

  async function steerQueued(project, index) {
    const item = project.queue[index];
    if (!item || item.steering || !project.runId) return;
    item.steering = true;
    renderQueue(project);
    try {
      await api(`/api/ide/runs/${encodeURIComponent(project.runId)}/steer`, {
        body: { message: item.message },
      });
      Studio.toast("Steering message queued for the next step.", "info");
    } catch (error) {
      item.steering = false;
      renderQueue(project);
      Studio.toast(error.message, "error");
    }
  }

  function resizeComposerHeight(project, force = true, deferred = false) {
    const input = $("ide-message");
    if (!input) return;
    const apply = () => {
      if (project && project.composerExpanded) {
        if (input.style.height) input.style.height = "";
        input.__composerExpandedSized = true;
        input.__composerSizedValue = input.value;
        return;
      }
      if (!force && !input.__composerExpandedSized
        && input.__composerSizedValue === input.value && input.style.height) return;
      input.style.height = "auto";
      input.style.height = `${Math.min(COMPOSER_MAX, Math.max(COMPOSER_MIN, input.scrollHeight || COMPOSER_MIN))}px`;
      input.__composerExpandedSized = false;
      input.__composerSizedValue = input.value;
    };
    if (!deferred) {
      const pending = input.__composerHeightFrame;
      if (pending && pending !== true && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(pending);
      }
      input.__composerHeightFrame = 0;
      apply();
      return;
    }
    // Typing only needs the textarea re-measured once per frame; each measure
    // writes the height and forces a synchronous layout.
    if (input.__composerHeightFrame) return;
    if (typeof requestAnimationFrame !== "function") {
      apply();
      return;
    }
    input.__composerHeightFrame = true;
    const frame = requestAnimationFrame(() => {
      input.__composerHeightFrame = 0;
      apply();
    });
    if (input.__composerHeightFrame === true) input.__composerHeightFrame = frame;
  }

  function updateComposerExpand(project, force = true) {
    if (project && !isActive(project)) return;
    const input = $("ide-message");
    const compose = input && input.closest(".ide-compose");
    const button = $("ide-compose-expand");
    const expanded = Boolean(project && project.composerExpanded);
    const changed = compose ? compose.classList.contains("expanded") !== expanded : true;
    if (compose) compose.classList.toggle("expanded", expanded);
    if (button) {
      button.setAttribute("aria-pressed", String(expanded));
      const label = expanded ? "Minimize Message Editor" : "Expand Message Editor";
      button.title = `${label} (Shift+Alt+Escape)`;
      button.setAttribute("aria-label", label);
      const use = button.querySelector("use");
      if (use) use.setAttribute("href", expanded ? "#i-minimize" : "#i-fit");
    }
    resizeComposerHeight(project, force || changed);
  }

  function toggleComposerExpand(project = activeProject()) {
    if (!project) return;
    project.composerExpanded = !project.composerExpanded;
    updateComposerExpand(project);
    if (isActive(project)) {
      const input = $("ide-message");
      input.focus();
      scrollTranscript(project);
    }
  }

  function renderCompose(project) {
    if (!isActive(project)) return;
    renderQueue(project);
    renderAttachments(project);
    $("ide-effort").value = project.effort || "";
    updateModelPickerTitle();
    const fast = $("ide-fast");
    fast.setAttribute("aria-pressed", String(Boolean(project.fast)));
    fast.classList.toggle("active", Boolean(project.fast));
    const autonomous = $("ide-autonomous");
    if (autonomous) {
      autonomous.setAttribute("aria-pressed", String(Boolean(project.autonomous)));
      autonomous.classList.toggle("active", Boolean(project.autonomous));
    }
    updateComposerExpand(project, false);
    updateSendButton(project);
    renderCompactBanner(project);
  }

  function setThreadEmptyState(empty) {
    const agent = $("ide-agent");
    if (!agent) return;
    agent.classList.toggle("empty-thread", Boolean(empty));
    const compose = agent.querySelector(".ide-compose");
    if (compose) compose.classList.toggle("thread-empty", Boolean(empty));
  }

  function transcriptEmpty(project) {
    if (!isActive(project)) return;
    const hidden = (project.settings.excluded || []).length;
    setThreadEmptyState(true);
    const root = $("ide-transcript");
    Studio.ui.render(root, Studio.ui.empty({
      compact: true, icon: "sparkle", title: "Tell the agent what to build",
      text: hidden
        ? `It reads the project, makes snapshotted edits and checks diagnostics. ${hidden} hidden path(s) stay out of its context.`
        : "It reads the project, makes snapshotted edits and checks diagnostics.",
      actions: [
        Studio.ui.button("Explain this project", { small: true, kind: "primary",
          onclick: () => applyPrompt("Explain this project: its purpose, main folders and entry points. Do not change anything.", "ask") }),
        Studio.ui.button("Review my changes", { small: true,
          onclick: () => applyPrompt("Review the current changes for correctness and regressions. Do not change files unless asked.", "ask") }),
        Studio.ui.button("Add a feature", { small: true,
          onclick: () => applyPrompt("Implement the feature described below, keeping the existing style and adding tests.\n\n", "edit") }),
      ],
    }));
    root.__entryCount = 0;
    root.__hasUser = false;
    project.followOutput = true;
    updateJumpButton(project);
  }

  function shownEntries(root) {
    if (typeof root.__entryCount === "number") return root.__entryCount;
    return root.querySelectorAll(":scope > .ide-entry:not(.live)").length;
  }

  function transcriptNote(project) {
    if (!isActive(project)) return;
    const root = $("ide-transcript");
    const total = ((project.session && project.session.transcript) || []).length;
    const shown = shownEntries(root);
    let note = root.querySelector(":scope > .ide-transcript-note");
    if (!total || shown >= total) {
      if (note) note.remove();
      return;
    }
    if (!note) {
      note = h("div", { class: "muted tiny ide-transcript-note row wrap between" });
      root.prepend(note);
    }
    const more = Math.min(MAX_RENDERED_ENTRIES, total - shown);
    Studio.ui.render(note,
      h("span", { text: `Showing the last ${shown} of ${total} entries.` }),
      h("button", { class: "link-button", type: "button",
        onclick: () => revealOlderEntries(project) },
        h("span", { text: `Load ${more} older` })));
  }

  function revealOlderEntries(project) {
    if (!isActive(project)) return false;
    const root = $("ide-transcript");
    const total = ((project.session && project.session.transcript) || []).length;
    const shown = shownEntries(root);
    if (shown >= total) return false;
    const metrics = {
      top: root.scrollTop,
      height: root.scrollHeight,
      following: Boolean(project.followOutput),
    };
    project.renderLimit = Math.min(total,
      Math.max(Number(project.renderLimit) || MAX_RENDERED_ENTRIES, shown)
        + MAX_RENDERED_ENTRIES);
    renderTranscript(project, { preserveScroll: metrics });
    return true;
  }

  function trimTranscriptDom(project) {
    if (!isActive(project)) return;
    const root = $("ide-transcript");
    const limit = Math.max(MAX_TRANSCRIPT_DOM,
      Number(project.renderLimit) || MAX_RENDERED_ENTRIES);
    const count = shownEntries(root);
    if (count <= limit) return;
    const nodes = Array.from(root.querySelectorAll(":scope > .ide-entry:not(.live)"));
    const excess = Math.min(count - limit, nodes.length);
    if (excess <= 0) return;
    const nearBottom = root.scrollHeight - root.scrollTop - root.clientHeight < SCROLL_SLACK * 2;
    const before = root.scrollHeight;
    let removedUser = false;
    for (const node of nodes.slice(0, excess)) {
      if (node.__entry && node.__entry.role === "user") removedUser = true;
      node.remove();
    }
    root.__entryCount = Math.max(0, nodes.length - excess);
    if (removedUser) {
      root.__hasUser = typeof root.querySelector === "function"
        ? Boolean(root.querySelector(".ide-entry.user")) : false;
    }
    if (!nearBottom) root.scrollTop = Math.max(0, root.scrollTop - (before - root.scrollHeight));
    transcriptNote(project);
  }

  function renderTranscript(project, options = {}) {
    if (!isActive(project)) return;
    const entries = (project.session && project.session.transcript) || [];
    const hadLive = Boolean(project.live);
    const preserve = options.preserveScroll || null;
    const following = preserve ? Boolean(project.followOutput) : true;
    if (hadLive) {
      // The transcript is rebuilt below; keep the accumulated live text so it
      // can be reattached instead of showing a detached node and losing output.
      detachLive(project);
    }
    if (!entries.length) {
      transcriptEmpty(project);
      if (project.searchOpen) {
        clearThreadSearchHighlights(project);
        updateThreadSearchCount(project, [], 0);
      }
      if (hadLive) showLive(project);
      return;
    }
    setThreadEmptyState(false);
    const root = Studio.ui.render($("ide-transcript"));
    const limit = Math.max(MAX_RENDERED_ENTRIES,
      Number(project.renderLimit) || MAX_RENDERED_ENTRIES);
    const visible = entries.slice(-limit);
    const eagerFrom = Math.max(0, visible.length - 2);
    const visibleStart = entries.length - visible.length;
    let seenUser = false;
    for (let i = 0; i < visibleStart; i += 1) {
      if (entries[i] && entries[i].role === "user") { seenUser = true; break; }
    }
    const nodes = [];
    let hasUser = false;
    for (let index = 0; index < visible.length; index += 1) {
      const entry = visible[index];
      const node = renderEntry(project, entry, { lazy: index < eagerFrom, hasPreviousUser: seenUser });
      node.__entry = entry;
      nodes.push(node);
      if (entry && entry.role === "user") { seenUser = true; hasUser = true; }
      if (entry && entry.role === "tool" && entry.pending) {
        const pending = project.pendingTools.get(entry.call);
        if (pending) pending.card = node;
      }
    }
    for (let start = 0; start < nodes.length; start += 128) {
      root.append(...nodes.slice(start, start + 128));
    }
    root.__entryCount = nodes.length;
    root.__hasUser = hasUser;
    project.followOutput = following;
    transcriptNote(project);
    if (hadLive) showLive(project);
    if (preserve) {
      // Keep the reader anchored on the same entry while older history is
      // prepended, instead of jumping to the bottom after a rebuild.
      const delta = root.scrollHeight - preserve.height;
      root.scrollTop = Math.max(0, preserve.top + delta);
      project.followOutput = following;
      if (project.searchOpen && project.searchQuery) {
        runThreadSearch(project, { query: project.searchQuery, scroll: false });
        project.followOutput = false;
      }
      updateJumpButton(project);
      return;
    }
    project.followOutput = true;
    scrollTranscript(project, true);
    if (project.searchOpen && project.searchQuery) {
      runThreadSearch(project, { query: project.searchQuery, scroll: false });
      project.followOutput = false;
      updateJumpButton(project);
    }
  }

  function appendEntryDom(project, entry) {
    if (!isActive(project)) return null;
    const root = $("ide-transcript");
    const empty = root.querySelector(".empty");
    if (empty) { root.replaceChildren(); root.__entryCount = 0; root.__hasUser = false; }
    const node = renderEntry(project, entry);
    if (node) node.__entry = entry;
    setThreadEmptyState(false);
    if (entry && entry.role === "user") root.__hasUser = true;
    if (project.live && project.live.node && project.live.node.parentNode === root) {
      root.insertBefore(node, project.live.node);
    } else root.append(node);
    if (node) {
      if (typeof root.__entryCount === "number") root.__entryCount += 1;
      else root.__entryCount = shownEntries(root);
    }
    trimTranscriptDom(project);
    transcriptNote(project);
    return node;
  }

  function appendEntry(project, entry) {
    if (!project.session) project.session = { id: "", title: "", transcript: [], changes: {} };
    if (!project.session.transcript) project.session.transcript = [];
    entry.at = entry.at || new Date().toISOString();
    project.session.transcript.push(entry);
    appendEntryDom(project, entry);
    if (isActive(project)) scrollTranscript(project);
  }

  function toolLabel(tool) {
    const schemas = (state.info && state.info.tool_schemas) || {};
    const label = schemas[tool] && schemas[tool].label;
    if (label) return label;
    const id = String(tool || "");
    if (id.startsWith("mcp:")) {
      const tail = id.slice(4).split(".").pop() || id.slice(4);
      return `MCP · ${tail.replace(/[_-]+/g, " ")}`;
    }
    return id
      ? id.replace(/[._]+/g, " ").replace(/\b[a-z]/g, match => match.toUpperCase())
      : "Tool";
  }

  function toolCardLabel(tool, pending = false) {
    if (pending) return toolLabel(tool);
    return TOOL_CARD_LABELS[tool] || toolLabel(tool);
  }

  function toolGlyph(tool) {
    return TOOL_GLYPHS[tool] || "bolt";
  }

  function pretty(value, limit = 12000) {
    if (value === undefined || value === null) return "";
    const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
    return text.length > limit ? `${text.slice(0, limit)}\n… truncated` : text;
  }

  function diffRows(text, limit = 500) {
    return Studio.agentOutput.diffRows(text, limit);
  }

  function diffTokens(line) {
    return String(line || "").match(/[A-Za-z0-9_$]+|\s+|[^\sA-Za-z0-9_$]+/g) || [];
  }

  function isWhitespaceAt(text, index) {
    const code = text.charCodeAt(index);
    if (code === 32 || (code >= 9 && code <= 13)) return true;
    return code > 127 && /\s/.test(text.charAt(index));
  }

  function tokenIsWhitespace(token) {
    return isWhitespaceAt(token, 0);
  }

  function diffTokenRanges(tokens, keep) {
    const ranges = [];
    let offset = 0;
    let start = -1;
    for (let index = 0; index < tokens.length; index += 1) {
      const token = tokens[index];
      const changed = !keep[index] && !tokenIsWhitespace(token);
      if (changed) {
        if (start < 0) start = offset;
      } else if (start >= 0) {
        ranges.push([start, offset]);
        start = -1;
      }
      offset += token.length;
    }
    if (start >= 0) ranges.push([start, offset]);
    return ranges;
  }

  /* Mark the identical token prefix and suffix before running the bounded
     LCS table, so a small edit inside a long line does not pay for the whole
     line squared. */
  function markCommonTokens(left, right, keepLeft, keepRight) {
    const limit = Math.min(left.length, right.length);
    let prefix = 0;
    while (prefix < limit && left[prefix] === right[prefix]) {
      keepLeft[prefix] = 1;
      keepRight[prefix] = 1;
      prefix += 1;
    }
    let suffix = 0;
    const maximum = limit - prefix;
    while (suffix < maximum && left[left.length - 1 - suffix] === right[right.length - 1 - suffix]) {
      keepLeft[left.length - 1 - suffix] = 1;
      keepRight[right.length - 1 - suffix] = 1;
      suffix += 1;
    }
    return { leftStart: prefix, leftEnd: left.length - suffix,
      rightStart: prefix, rightEnd: right.length - suffix };
  }

  /* Pair adjacent -/+ lines and mark differing tokens.  Zed paints those
     ranges with version_control.word_added / word_deleted. */
  function diffWordMarks(rows) {
    let index = 0;
    while (index < rows.length) {
      if (rows[index].kind !== "del") { index += 1; continue; }
      const removed = [];
      while (index < rows.length && rows[index].kind === "del") removed.push(rows[index++]);
      const added = [];
      while (index < rows.length && rows[index].kind === "add") added.push(rows[index++]);
      const pairs = Math.min(removed.length, added.length);
      for (let pair = 0; pair < pairs; pair += 1) {
        const left = diffTokens(removed[pair].text);
        const right = diffTokens(added[pair].text);
        if (!left.length || !right.length) continue;
        const keepLeft = new Uint8Array(left.length);
        const keepRight = new Uint8Array(right.length);
        const span = markCommonTokens(left, right, keepLeft, keepRight);
        const leftSize = span.leftEnd - span.leftStart;
        const rightSize = span.rightEnd - span.rightStart;
        if (leftSize && rightSize && leftSize * rightSize <= 50000) {
          const width = rightSize + 1;
          const dp = new Uint16Array((leftSize + 1) * width);
          for (let a = leftSize - 1; a >= 0; a -= 1) {
            const token = left[span.leftStart + a];
            const row = a * width;
            const nextRow = row + width;
            for (let b = rightSize - 1; b >= 0; b -= 1) {
              dp[row + b] = token === right[span.rightStart + b]
                ? dp[nextRow + b + 1] + 1
                : Math.max(dp[nextRow + b], dp[row + b + 1]);
            }
          }
          let a = 0;
          let b = 0;
          while (a < leftSize && b < rightSize) {
            const x = span.leftStart + a;
            const y = span.rightStart + b;
            if (left[x] === right[y]) {
              keepLeft[x] = 1;
              keepRight[y] = 1;
              a += 1;
              b += 1;
            } else if (dp[(a + 1) * width + b] >= dp[a * width + b + 1]) a += 1;
            else b += 1;
          }
        }
        removed[pair].wordRanges = diffTokenRanges(left, keepLeft);
        added[pair].wordRanges = diffTokenRanges(right, keepRight);
      }
    }
    return rows;
  }

  function diffSpanSegments(cell, value, tokensInput, rangesInput, kind) {
    const tokens = tokensInput || [];
    const ranges = rangesInput || [];
    const length = value.length;
    const boundaries = [0, length];
    for (let index = 0; index < tokens.length; index += 1) {
      const token = tokens[index];
      boundaries.push(Math.max(0, Math.min(length, token.start)));
      boundaries.push(Math.max(0, Math.min(length, token.end)));
    }
    for (let index = 0; index < ranges.length; index += 1) {
      const range = ranges[index];
      boundaries.push(Math.max(0, Math.min(length, range[0])));
      boundaries.push(Math.max(0, Math.min(length, range[1])));
    }
    boundaries.sort((left, right) => left - right);
    let tokenIndex = 0;
    let rangeIndex = 0;
    for (let index = 0; index < boundaries.length - 1; index += 1) {
      const start = boundaries[index];
      const end = boundaries[index + 1];
      if (end <= start) continue;
      while (tokenIndex < tokens.length && tokens[tokenIndex].end <= start) tokenIndex += 1;
      const token = tokenIndex < tokens.length && tokens[tokenIndex].start <= start
        && tokens[tokenIndex].end >= end ? tokens[tokenIndex] : null;
      while (rangeIndex < ranges.length && ranges[rangeIndex][1] <= start) rangeIndex += 1;
      let word = false;
      for (let cursor = rangeIndex; cursor < ranges.length && ranges[cursor][0] <= start; cursor += 1) {
        if (ranges[cursor][1] >= end) { word = true; break; }
      }
      let className = "";
      if (token && token.type) className = `tok-${token.type}`;
      if (word) className = className ? `${className} diff-word ${kind}` : `diff-word ${kind}`;
      if (className) cell.append(h("span", { class: className, text: value.slice(start, end) }));
      else if (typeof document.createTextNode === "function") {
        cell.append(document.createTextNode(value.slice(start, end)));
      } else cell.append(h("span", { text: value.slice(start, end) }));
    }
  }

  function diffCodeCell(row, highlighter, grammar) {
    const cell = h("span", { class: "diff-code" });
    const value = row.text || "";
    const ranges = Array.isArray(row.wordRanges) ? row.wordRanges : [];
    let tokens = null;
    if (highlighter && grammar && value && value.length <= 4000
        && typeof highlighter.hasGrammar === "function" && highlighter.hasGrammar(grammar)) {
      try {
        const result = highlighter.scanLine(value, null, grammar);
        if (result && Array.isArray(result.tokens) && result.tokens.length) tokens = result.tokens;
      } catch (error) {
        tokens = null;
      }
    }
    if (!tokens && !ranges.length) {
      cell.textContent = value || " ";
      return cell;
    }
    if (tokens) {
      diffSpanSegments(cell, value, tokens, ranges, row.kind);
      return cell;
    }
    if (typeof document.createTextNode !== "function") {
      cell.textContent = value || " ";
      return cell;
    }
    let cursor = 0;
    for (const [start, end] of ranges) {
      if (start > cursor) cell.append(document.createTextNode(value.slice(cursor, start)));
      cell.append(h("span", { class: `diff-word ${row.kind}`, text: value.slice(start, end) }));
      cursor = end;
    }
    if (cursor < value.length) cell.append(document.createTextNode(value.slice(cursor)));
    return cell;
  }

  function diffLines(text, limit = 500, options = {}) {
    const pre = h("pre", { class: "ide-diff", role: "group", "aria-label": "Code changes" });
    const fragment = document.createDocumentFragment();
    const rows = diffWordMarks(diffRows(text, limit));
    const highlighter = Studio.highlight;
    let grammar = "";
    if (highlighter && typeof highlighter.resolve === "function") {
      const resolved = highlighter.resolve(options.language || "", options.path || "");
      if (resolved && resolved !== "text" && typeof highlighter.hasGrammar === "function"
          && highlighter.hasGrammar(resolved)) grammar = resolved;
    }
    for (const row of rows) {
      if (row.kind !== "add" && row.kind !== "del" && row.kind !== "context") continue;
      fragment.append(h("span", { class: `diff-line ${row.kind}` },
        diffCodeCell(row, highlighter, grammar)));
    }
    pre.append(fragment);
    return pre;
  }

  function changeDiff(entry) {
    const change = entry && entry.change && typeof entry.change === "object" ? entry.change : {};
    const output = entry && entry.output && typeof entry.output === "object" ? entry.output : {};
    const diff = typeof change.diff === "string" && change.diff ? change.diff
      : typeof output.diff === "string" ? output.diff : "";
    if (!diff) return null;
    const stats = Studio.agentOutput.diffStats(diff);
    return { ...change, diff,
      added: change.added !== undefined ? change.added : stats.added,
      removed: change.removed !== undefined ? change.removed : stats.removed };
  }

  function diffBlock(change, options = {}) {
    if (!change) return null;
    if (!change.diff) {
      return change.tracked === false
        ? h("p", { class: "muted tiny", text: "This file was too large to snapshot." }) : null;
    }
    const lines = diffLines(change.diff, options.limit || 500, {
      path: change.path || options.path || "",
    });
    if (options.bare) return h("div", { class: "ide-diff-block" }, lines);
    const summary = h("summary", { class: "row between" },
      h("span", { class: "grow", text: change.path ? `Changes in ${change.path}` : "Code changes" }),
      h("span", { class: "diff-stat add", text: `+${change.added || 0}` }),
      h("span", { class: "diff-stat del", text: `−${change.removed || 0}` }),
      change.truncated ? h("span", { class: "muted tiny", text: "truncated" }) : null);
    return h("details", { class: "ide-diff-block", open: options.open !== false },
      summary, lines);
  }

  function oneLine(value, limit = 90) {
    const text = String(value === undefined || value === null ? "" : value).replace(/\s+/g, " ").trim();
    return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
  }

  function fileReadRange(output) {
    const start = Number(output.start_line) || 0;
    const end = Number(output.end_line) || 0;
    if (!start) return "";
    if (Number(output.total_lines) === 0) return "empty file";
    if (end < start) {
      return Number(output.total_lines) ? `past line ${output.total_lines}` : `from line ${start}`;
    }
    return `lines ${start}–${end}`;
  }

  function toolSummary(entry) {
    const input = entry.input && typeof entry.input === "object" ? entry.input : {};
    const output = entry.output && typeof entry.output === "object" ? entry.output : {};
    const change = { ...output,
      ...(entry.change && typeof entry.change === "object" ? entry.change : {}) };
    switch (entry.tool) {
      case "file.read": return [input.path || output.path, fileReadRange(output)].filter(Boolean).join(" · ");
      case "file.write":
      case "file.edit": return [input.path, change.added !== undefined ? `+${change.added || 0} −${change.removed || 0}` : ""].filter(Boolean).join(" · ");
      case "file.delete": return input.path || "";
      case "file.inspect": return input.path || output.path || "";
      case "file.search": return [input.query, output.matches ? `${output.matches.length} match${output.matches.length === 1 ? "" : "es"}` : ""].filter(Boolean).join(" · ");
      case "file.tree": return input.path || "workspace";
      case "file.list": return input.path || "workspace";
      case "code.outline": return input.path || output.path || "";
      case "code.diagnostics":
        if (entry.ok === undefined) return "";
        if (!output.files_checked) return "No supported files checked";
        return output.ok === false ? `${(output.issues || []).length} issue(s)` : "No issues";
      case "code.verify": {
        const checks = Array.isArray(output.checks) ? output.checks : [];
        if (!checks.length && entry.ok === undefined) {
          return oneLine(Array.isArray(input.commands) && input.commands.length
            ? `${input.commands.length} check(s)` : (input.path || "project checks"), 80);
        }
        const parts = [];
        if (Number.isFinite(Number(output.passed))) parts.push(`${Number(output.passed)} passed`);
        if (Number(output.failed)) parts.push(`${Number(output.failed)} failed`);
        if (Number(output.unavailable)) parts.push(`${Number(output.unavailable)} unavailable`);
        if (Number(output.skipped)) parts.push(`${Number(output.skipped)} skipped`);
        if (parts.length) return parts.join(" · ");
        return output.verified ? "Checks passed" : (checks.length ? `${checks.length} check(s)` : "No checks run");
      }
      case "skill.search": return [input.query || output.query, output.count !== undefined ? `${output.count} skill(s)` : ""].filter(Boolean).join(" · ");
      case "skill.read": return output.id || input.name || "";
      case "agent.swarm":
        return [
          output.agents ? `${output.agents.length} agent(s)` : "agent swarm",
          output.strategy ? String(output.strategy).replace("_", " ") : "",
        ].filter(Boolean).join(" · ");
      case "agent.delegate": {
        const sub = output.subagent && typeof output.subagent === "object" ? output.subagent : {};
        const task = sub.title || input.label || input.task || "";
        return [oneLine(task, 80), sub.status || "", sub.isolated ? "worktree" : ""]
          .filter(Boolean).join(" · ");
      }
      case "go_to_definition": return [input.symbol || output.symbol,
        output.found && output.path ? `${output.path}:${output.line || ""}`
          : output.found === false ? "not found" : ""].filter(Boolean).join(" · ");
      case "find_references": {
        if (output.count === undefined && entry.ok === undefined) {
          return oneLine(input.symbol, 80);
        }
        const count = output.count !== undefined ? output.count
          : (Array.isArray(output.matches) ? output.matches.length : 0);
        return [input.symbol || output.symbol,
          `${count} reference${Number(count) === 1 ? "" : "s"}`].filter(Boolean).join(" · ");
      }
      case "get_code_actions": return [input.path || output.path,
        output.count !== undefined ? `${output.count} action${Number(output.count) === 1 ? "" : "s"}` : ""]
        .filter(Boolean).join(" · ");
      case "apply_code_action": return [input.path || output.path, input.action || output.action || ""]
        .filter(Boolean).join(" · ");
      case "shell.exec":
      case "env.run":
      case "env.create": {
        return oneLine(output.command || input.command, 100);
      }
      case "http.fetch": return [
        input.method && String(input.method).toUpperCase() !== "GET" ? String(input.method).toUpperCase() : "",
        oneLine(input.url || output.url, 80), output.status ? `HTTP ${output.status}` : "",
      ].filter(Boolean).join(" · ");
      case "web.search": return [
        oneLine(input.query || output.query || "", 60),
        Number.isFinite(Number(output.count)) && output.count !== undefined
          ? `${output.count} result${Number(output.count) === 1 ? "" : "s"}` : "",
        Array.isArray(output.providers_used) ? output.providers_used.join("+") : "",
      ].filter(Boolean).join(" · ");
      case "browser.fetch": return [oneLine(output.title || input.url || output.url, 70),
        output.status ? `HTTP ${output.status}` : ""].filter(Boolean).join(" · ");
      case "browser.act": return [oneLine(input.url || output.url, 60),
        Array.isArray(input.actions) ? `${input.actions.length} action(s)` : ""]
        .filter(Boolean).join(" · ");
      case "browser.dom": return [oneLine(input.action || "", 30),
        oneLine(input.selector || "", 60)].filter(Boolean).join(" · ");
      case "browser.eval": return oneLine(input.expression, 90);
      case "browser.session": return oneLine(input.action || input.kind || "", 80);
      case "browser.context": return oneLine(input.action || "", 80);
      case "browser.screenshot": return oneLine(output.path || input.path || "screenshot", 80);
      case "news.headlines": return [oneLine(input.query || input.category || "headlines", 60),
        Array.isArray(output.items) ? `${output.items.length} item(s)`
          : Array.isArray(output.headlines) ? `${output.headlines.length} headline(s)` : ""]
        .filter(Boolean).join(" · ");
      case "download.fetch": return oneLine(input.url || output.path || "", 80);
      case "image.inspect":
      case "vision.analyze": return oneLine(input.path || output.path || input.prompt || "", 80);
      case "sqlite.query": return oneLine(input.sql || input.path, 100);
      case "csv.read": return input.path || output.path || "";
      case "git.inspect": {
        const action = input.action || output.action || "repository";
        if (action === "status" && output.branch) return `${action} · ${output.branch}`;
        if (action === "status" && Array.isArray(output.files)) return `${action} · ${output.files.length} file(s)`;
        if (action === "log" && Array.isArray(output.commits)) return `${action} · ${output.commits.length} commit(s)`;
        return action;
      }
      case "ask_user": return oneLine(output.question || input.question || output.selected || "", 90);
      case "acp.prompt": return [input.agent || output.agent || "", oneLine(input.task, 80)]
        .filter(Boolean).join(" · ");
      case "math.eval": return oneLine(input.expression, 80);
      case "memory": return [input.action || "", input.key || ""].filter(Boolean).join(" · ");
      default: return oneLine(input.path || input.query || input.url || input.name || input.command || "", 80);
    }
  }

  function toolElapsedText(entry) {
    const elapsed = Number(entry && entry.elapsed);
    if (!Number.isFinite(elapsed) || elapsed < TOOL_ELAPSED_MIN_SECONDS) return "";
    return format.seconds(elapsed).replace(/\s+/g, "");
  }

  /* Zed-style inline summary: paths/commands sit in mono next to the verb and
     edit counts keep their add/remove colours. File paths open the editor. */
  function toolSummaryView(entry, summary = "") {
    const input = entry.input && typeof entry.input === "object" ? entry.input : {};
    const output = entry.output && typeof entry.output === "object" ? entry.output : {};
    const change = { ...output,
      ...(entry.change && typeof entry.change === "object" ? entry.change : {}) };
    const fileTarget = (path, line = 0) => path ? h("button", {
      class: "ide-tool-target file ide-tool-link", type: "button",
      title: `Open ${path}${line ? ` at line ${line}` : ""}`,
      "aria-label": `Open ${path}${line ? ` at line ${line}` : ""}`,
      onclick: event => {
        event.preventDefault();
        event.stopPropagation();
        openFile(path, line);
      },
    }, h("span", { text: path })) : null;
    if (entry.tool === "file.edit" || entry.tool === "file.write") {
      const path = input.path || change.path || output.path || "";
      const hasStats = change.added !== undefined || change.removed !== undefined;
      if (path || hasStats) {
        return h("span", { class: "ide-tool-summary truncate" },
          fileTarget(path),
          hasStats ? h("span", { class: "ide-tool-stats" },
            h("span", { class: "diff-stat add", text: `+${Number(change.added) || 0}` }),
            h("span", { class: "diff-stat del", text: `−${Number(change.removed) || 0}` })) : null);
      }
    }
    if (entry.tool === "file.delete") {
      const path = input.path || output.path || "";
      if (path) return h("span", { class: "ide-tool-summary truncate" },
        h("span", { class: "ide-tool-target file", text: path }));
    }
    if (entry.tool === "file.read") {
      const path = input.path || output.path || "";
      const line = Number(output.start_line) || 0;
      if (path) return h("span", { class: "ide-tool-summary truncate" },
        fileTarget(path, line),
        fileReadRange(output) ? h("span", { class: "ide-tool-range", text: fileReadRange(output) }) : null);
    }
    if (entry.tool === "shell.exec" || entry.tool === "env.run" || entry.tool === "env.create") {
      const command = output.command || input.command || "";
      if (command) return h("span", { class: "ide-tool-summary truncate" },
        h("span", { class: "ide-tool-target", text: oneLine(command, 100) }));
    }
    return summary ? h("span", { class: "ide-tool-summary truncate", text: summary }) : null;
  }

  function toolTruncationText(entry) {
    const output = entry && entry.output;
    if (!output || typeof output !== "object") return "";
    const parts = [];
    if (output.stdout_truncated) parts.push("stdout");
    if (output.stderr_truncated) parts.push("stderr");
    if (output.hex_truncated) parts.push("hex preview");
    if (Array.isArray(output.truncated_fields) && output.truncated_fields.length) {
      parts.push(output.truncated_fields.slice(0, 4).join(", ")
        + (output.truncated_fields.length > 4 ? "…" : ""));
    }
    if (output.content_cut_midline) parts.push("a mid-line read cut");
    if (parts.length) return `Result shortened for the model (${parts.join(", ")}).`;
    if (output.truncated === true && entry.tool !== "file.read") {
      if (entry.tool === "file.search" || entry.tool === "find_references") {
        return "More results exist than were sent to the model; narrow the query to see them.";
      }
      if (entry.tool === "git.inspect") return "The Git output was truncated for the model.";
      if (entry.tool === "web.search") {
        return "More results are available than were sent to the model; narrow the query or lower the limit.";
      }
      if (entry.tool === "http.fetch" || entry.tool === "browser.fetch" || entry.tool === "news.headlines") {
        return "The page content was truncated for the model.";
      }
      return "The tool result was truncated for the model.";
    }
    return "";
  }

  function toolOutputNotes(entry, includeHint = true) {
    const output = entry && entry.output;
    if (!output || typeof output !== "object") return [];
    const notes = [];
    if (output.warning) notes.push({ tone: "warning", text: String(output.warning) });
    if (output.context_note) notes.push({ tone: "muted", text: String(output.context_note) });
    if (includeHint && output.hint) {
      notes.push({ tone: entry.ok === false ? "warning" : "muted", text: String(output.hint) });
    }
    if (output.note) notes.push({ tone: "muted", text: String(output.note) });
    return notes;
  }

  function markdownOutput(text) {
    const box = h("div", { class: "ide-tool-markdown markdown" });
    Studio.markdown.into(box, String(text || ""));
    return box;
  }

  async function openSubagentSession(subagent) {
    if (!subagent || !subagent.session_id) return;
    const current = activeProject();
    if (!current) return;
    try {
      if (subagent.workspace_id && subagent.workspace_id !== current.id) {
        await loadOverview({ restore: false });
        await openProject(subagent.workspace_id);
        const target = activeProject();
        if (target && target.id === subagent.workspace_id) {
          await loadSession(target, subagent.session_id);
        }
      } else {
        await loadSession(current, subagent.session_id);
      }
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function syntaxLines(source, grammar) {
    let bucket = syntaxCache.get(source);
    if (bucket) {
      const cached = bucket.get(grammar);
      if (cached) {
        syntaxCache.delete(source);
        syntaxCache.set(source, bucket);
        return cached.lines;
      }
    }
    let state = null;
    const lines = source.split("\n").map(line => {
      const result = Studio.highlight.scanLine(line, state, grammar);
      state = result.state;
      return { line, tokens: result.tokens };
    });
    if (!bucket) {
      bucket = new Map();
      syntaxCache.set(source, bucket);
    } else {
      syntaxCache.delete(source);
      syntaxCache.set(source, bucket);
    }
    const existing = bucket.get(grammar);
    if (existing) {
      syntaxCacheChars -= existing.chars;
      syntaxCacheEntries -= 1;
    }
    bucket.set(grammar, { lines, chars: source.length });
    syntaxCacheEntries += 1;
    syntaxCacheChars += source.length;
    while (syntaxCacheEntries > SYNTAX_CACHE_ENTRIES || syntaxCacheChars > SYNTAX_CACHE_CHARS) {
      const oldestKey = syntaxCache.keys().next().value;
      const oldest = syntaxCache.get(oldestKey);
      syntaxCache.delete(oldestKey);
      if (!oldest) continue;
      for (const value of oldest.values()) {
        syntaxCacheChars -= value.chars;
        syntaxCacheEntries -= 1;
      }
    }
    return lines;
  }

  function paintSyntax(pre, source, grammar) {
    const lines = syntaxLines(source, grammar);
    const fragment = document.createDocumentFragment();
    lines.forEach(({ line, tokens }, index) => {
      let cursor = 0;
      for (const token of tokens) {
        if (token.start > cursor) fragment.append(document.createTextNode(line.slice(cursor, token.start)));
        fragment.append(h("span", { class: `tok-${token.type}`, text: line.slice(token.start, token.end) }));
        cursor = token.end;
      }
      if (cursor < line.length) fragment.append(document.createTextNode(line.slice(cursor)));
      if (index < lines.length - 1) fragment.append(document.createTextNode("\n"));
    });
    pre.replaceChildren(fragment);
  }

  function syntaxPre(source, language, options = {}) {
    const pre = h("pre", { class: "ide-tool-code" });
    const highlighter = Studio.highlight;
    const text = String(source === null || source === undefined ? "" : source);
    const grammar = highlighter
      ? highlighter.resolve(language || "", options.path || "") || language || "text"
      : "text";
    if (!highlighter || !highlighter.hasGrammar(grammar) || text.length > 60000) {
      pre.textContent = text;
      return pre;
    }
    if (options.lazy && typeof requestIdleCallback === "function") {
      /* Offscreen history keeps readable text now and pays for colour later. */
      pre.textContent = text;
      requestIdleCallback(() => {
        if (pre.isConnected) paintSyntax(pre, text, grammar);
      }, { timeout: 1200 });
      return pre;
    }
    paintSyntax(pre, text, grammar);
    return pre;
  }

  function rawDetails(label, text, language = "json", options = {}) {
    return h("details", { class: "ide-tool-io", open: Boolean(options.open) },
      h("summary", { text: label }), syntaxPre(text, language, options));
  }

  function outputDetails(label, text, language, options = {}) {
    const classified = Studio.agentOutput.classify(text);
    if (classified.kind === "diff") {
      return h("details", { class: "ide-diff-block", open: true },
        h("summary", { class: "row between" },
          h("span", { class: "grow", text: `${label} · diff` }),
          h("span", { class: "diff-stat add", text: `+${classified.stats.added}` }),
          h("span", { class: "diff-stat del", text: `−${classified.stats.removed}` })),
        diffLines(classified.text, options.limit || 500, { path: options.path || "" }));
    }
    return rawDetails(label, classified.text,
      classified.language === "json" ? "json" : language, options);
  }

  function issueRows(issues, fallback) {
    const rows = h("div", { class: "stack tight" });
    for (const issue of issues.slice(0, 20)) {
      const path = issue.path || fallback || "";
      rows.append(h("button", {
        class: "ide-tool-row", type: "button",
        onclick: () => { if (path) openFile(path, issue.line); },
      }, Studio.ui.badge(`${path || "issue"}${issue.line ? `:${issue.line}` : ""}`, "danger"),
        h("span", { class: "grow truncate", text: issue.message || issue.text || "Problem" })));
    }
    if (issues.length > 20) rows.append(h("p", { class: "help", text: `${issues.length - 20} more issue(s) not shown.` }));
    return rows;
  }

  function pathRows(items, fallback) {
    const rows = h("div", { class: "stack tight" });
    for (const item of items.slice(0, 40)) {
      const path = typeof item === "string" ? item : item.path || item.name || "";
      const isFile = typeof item === "string" ? true : item.type !== "dir";
      rows.append(h("button", {
        class: "ide-tool-row", type: "button", disabled: !path || !isFile,
        onclick: () => { if (path && isFile) openFile(path); },
      }, icon(isFile ? "file" : "folder", "small"), h("span", { class: "grow truncate", text: path || fallback || "" })));
    }
    if (items.length > 40) rows.append(h("p", { class: "help", text: `${items.length - 40} more not shown.` }));
    return rows;
  }

  function renderToolResult(entry, options = {}) {
    const output = entry.output;
    if (output === undefined || output === null) return null;
    const input = entry.input && typeof entry.input === "object" ? entry.input : {};
    const object = output && typeof output === "object" ? output : {};
    const path = object.path || input.path || (entry.change && entry.change.path) || "";
    if (typeof output !== "object") {
      const hint = entry.tool === "shell.exec" ? "shell" : "";
      const classified = Studio.agentOutput.classify(output, { path, language: hint });
      if (classified.kind === "diff") {
        return diffBlock({ path, diff: classified.text, ...classified.stats }, options);
      }
      return rawDetails("Result", classified.text, classified.language, { ...options, path });
    }
    const parts = h("div", { class: "stack tight" });
    const diagnostics = output.diagnostics;
    let structured = false;
    if (diagnostics && typeof diagnostics === "object") {
      structured = true;
      if (diagnostics.ok === false) {
        parts.append(h("p", { class: "ide-tool-note warning",
          text: `Diagnostics: ${(diagnostics.issues || []).length} issue(s)${diagnostics.more ? ` (+${diagnostics.more} more)` : ""}.` }));
        if (diagnostics.issues && diagnostics.issues.length) parts.append(issueRows(diagnostics.issues, entry.change && entry.change.path));
      }
    }
    if ((entry.tool === "file.read" || entry.tool === "skill.read") && typeof output.content === "string") {
      structured = true;
      const language = entry.tool === "skill.read" ? "markdown"
        : Studio.agentOutput.languageFor(path, output.language, output.content);
      const range = fileReadRange(output);
      const summary = `Contents${range ? ` · ${range}` : ""}`
        + `${output.next_start_line ? ` · more from line ${output.next_start_line}` : ""}`;
      parts.append(h("details", { class: "ide-tool-io", open: output.content.length < 2000 },
        h("summary", { text: summary }),
        syntaxPre(output.content, language, { ...options, path })));
    } else if (entry.tool === "file.inspect") {
      structured = true;
      const rows = [
        ["Kind", output.kind || "unknown"], ["Type", output.mime || "unknown"],
        ["Size", format.bytes(output.bytes || 0)], ["Modified", output.modified || "unknown"],
      ];
      if (output.dimensions) rows.push(["Dimensions", `${output.dimensions.width} × ${output.dimensions.height}`]);
      if (output.total_lines) rows.push(["Lines", String(output.total_lines)]);
      parts.append(Studio.ui.kv(rows));
      if (typeof output.hex === "string" && output.hex) parts.append(rawDetails("Hex", output.hex, "text", options));
      if (typeof output.content === "string" && output.content) {
        const language = Studio.agentOutput.languageFor(path, output.language, output.content);
        parts.append(h("details", { class: "ide-tool-io" },
          h("summary", { text: "Text preview" }), syntaxPre(output.content, language, { ...options, path })));
      }
    } else if (entry.tool === "code.verify" || Array.isArray(output.checks)) {
      structured = true;
      const checks = Array.isArray(output.checks) ? output.checks : [];
      if (!checks.length || output.verified === false) {
        parts.append(h("p", { class: "ide-tool-note warning",
          text: checks.length ? "No verification command was executed." : "No checks were run." }));
      }
      const rows = h("div", { class: "stack tight" });
      for (const check of checks.slice(0, 20)) {
        const unavailable = Boolean(check.unavailable);
        const skipped = Boolean(check.skipped);
        const passed = check.ok === true && !unavailable && !skipped;
        const failed = !passed && !unavailable && !skipped;
        const statusText = unavailable ? "Unavailable" : skipped ? "Skipped" : passed ? "Passed"
          : `Failed${check.returncode !== undefined && check.returncode !== null ? ` (exit ${check.returncode})` : ""}`;
        const tone = unavailable || failed ? "failed" : skipped ? "muted" : "completed";
        const detail = h("div", { class: "stack tight" });
        if (check.reason) detail.append(h("p", { class: "muted tiny", text: String(check.reason) }));
        if (check.install) detail.append(h("code", { class: "tiny", text: String(check.install) }));
        if (check.error) detail.append(Studio.ui.callout("danger", h("span", { text: String(check.error) })));
        if (typeof check.output === "string" && check.output) {
          detail.append(outputDetails("Output", check.output, "shell", options));
        }
        if (Array.isArray(check.failures) && check.failures.length) {
          detail.append(outputDetails("Failures", check.failures.slice(0, 8).join("\n"), "text", options));
        }
        rows.append(h("details", { class: "ide-tool-check", open: Boolean(failed || check.error || unavailable) },
          h("summary", { class: "row between wrap" },
            h("span", { class: "grow truncate mono", text: String(check.command || "check") }),
            check.seconds !== undefined
              ? h("span", { class: "muted tiny", text: format.seconds(Number(check.seconds)) }) : null,
            Studio.ui.badge(statusText, tone)),
          detail));
      }
      if (checks.length > 20) rows.append(h("p", { class: "help", text: `${checks.length - 20} more check(s) not shown.` }));
      parts.append(rows);
    } else if (entry.tool === "agent.delegate" && output.subagent && typeof output.subagent === "object") {
      structured = true;
      const sub = output.subagent;
      const badges = h("div", { class: "row wrap" },
        Studio.ui.badge(sub.status || "completed",
          sub.status === "completed" ? "completed" : "failed"));
      if (sub.model) badges.append(Studio.ui.badge(String(sub.model), "muted"));
      if (sub.isolated) badges.append(Studio.ui.badge("Isolated worktree", "accent"));
      if (output.elapsed !== undefined && output.elapsed !== null
          && Number.isFinite(Number(output.elapsed))) {
        badges.append(Studio.ui.badge(format.seconds(Number(output.elapsed)), "muted"));
      }
      if (output.exhausted) badges.append(Studio.ui.badge("Step budget reached", "warning"));
      if (sub.session_id) badges.append(h("span", { class: "mono tiny muted", text: String(sub.session_id) }));
      parts.append(badges);
      if (sub.title) parts.append(h("p", { class: "muted tiny", text: String(sub.title) }));
      if (output.error && entry.ok !== false) {
        parts.append(Studio.ui.callout("danger", h("span", { text: String(output.error) })));
      }
      if (typeof output.output === "string" && output.output.trim()) {
        parts.append(markdownOutput(output.output));
      }
      const changed = Array.isArray(output.changed_files) ? output.changed_files : [];
      if (changed.length) {
        const rows = h("div", { class: "stack tight" });
        for (const item of changed.slice(0, 20)) {
          if (sub.isolated) {
            rows.append(h("div", { class: "ide-tool-row", role: "listitem" },
              icon("file", "small"), h("span", { class: "grow truncate", text: String(item) })));
          } else {
            rows.append(h("button", { class: "ide-tool-row", type: "button",
              onclick: () => openFile(String(item)) },
              icon("file", "small"), h("span", { class: "grow truncate", text: String(item) })));
          }
        }
        parts.append(h("details", { class: "ide-tool-io", open: changed.length <= 6 },
          h("summary", { text: `Changed files · ${changed.length}` }), rows));
      }
      if (output.worktree && output.worktree.label) {
        parts.append(h("p", { class: "muted tiny", text: `Worktree: ${output.worktree.label}` }));
      }
    } else if (entry.tool === "go_to_definition") {
      structured = true;
      if (output.found) {
        const line = Number(output.line) || 0;
        const target = output.path || path;
        parts.append(h("button", { class: "ide-tool-row", type: "button",
          onclick: () => { if (target) openFile(target, line); } },
          Studio.ui.badge(`${target || "?"}:${line}`, "accent"),
          h("span", { class: "grow truncate",
            text: `${output.symbol || input.symbol || ""}${output.kind ? ` · ${output.kind}` : ""}` })));
        if (typeof output.snippet === "string" && output.snippet) {
          const language = Studio.agentOutput.languageFor(target, "", output.snippet);
          parts.append(h("details", { class: "ide-tool-io", open: true },
            h("summary", { text: "Definition" }),
            syntaxPre(output.snippet, language, { ...options, path: target })));
        }
      } else {
        parts.append(h("p", { class: "help",
          text: `No definition found for ${output.symbol || input.symbol || "the symbol"}.` }));
      }
    } else if (entry.tool === "get_code_actions" && Array.isArray(output.actions)) {
      structured = true;
      if (!output.actions.length) parts.append(h("p", { class: "help", text: "No safe quick fixes were found." }));
      const rows = h("div", { class: "stack tight" });
      for (const action of output.actions.slice(0, 20)) {
        rows.append(h("details", { class: "ide-tool-io" },
          h("summary", { class: "row between wrap" },
            h("span", { class: "grow truncate", text: action.title || action.kind || "Action" }),
            h("span", { class: "muted tiny", text: `line ${action.line || "?"}` }),
            Studio.ui.badge(action.kind || "fix", "muted")),
          h("button", { class: "ide-tool-row", type: "button",
            onclick: () => openFile(output.path || path, action.line) },
            h("code", { class: "tiny", text: String(action.id || "") })),
          action.preview
            ? h("pre", { class: "ide-tool-code",
              text: `- ${action.preview.old || ""}\n+ ${action.preview.new || ""}` }) : null));
      }
      if (output.actions.length > 20) {
        rows.append(h("p", { class: "help", text: `${output.actions.length - 20} more action(s) not shown.` }));
      }
      parts.append(rows);
    } else if (entry.tool === "skill.search" && Array.isArray(output.skills)) {
      structured = true;
      if (!output.skills.length) parts.append(h("p", { class: "help", text: "No skill matched this wording." }));
      const rows = h("div", { class: "stack tight" });
      for (const skill of output.skills.slice(0, 20)) {
        rows.append(h("div", { class: "ide-tool-skill" },
          Studio.ui.badge(skill.scope || "skill", skill.scope === "workspace" ? "accent" : "muted"),
          h("div", { class: "grow stack tight" },
            h("strong", { class: "truncate", text: skill.name || skill.id || "Skill" }),
            skill.description ? h("span", { class: "muted tiny", text: String(skill.description) }) : null,
            h("code", { class: "tiny", text: String(skill.id || "") }))));
      }
      parts.append(rows);
    } else if (entry.tool === "ask_user") {
      structured = true;
      if (output.question) parts.append(h("p", { class: "muted tiny", text: String(output.question) }));
      if (output.selected !== undefined && output.selected !== null) {
        parts.append(markdownOutput(String(output.selected)));
      }
    } else if (entry.tool === "git.inspect"
        || (typeof output.action === "string" && output.repository !== undefined
          && ["status", "diff", "log"].includes(output.action))) {
      structured = true;
      if (output.repository === false) {
        parts.append(h("p", { class: "help", text: "No Git repository in this folder." }));
      } else if (output.action === "status") {
        if (output.branch) parts.append(h("p", { class: "muted tiny mono", text: String(output.branch) }));
        const files = Array.isArray(output.files) ? output.files : [];
        if (!files.length) parts.append(h("p", { class: "help", text: "Working tree clean." }));
        else {
          const rows = h("div", { class: "stack tight" });
          for (const file of files.slice(0, 50)) {
            const filePath = typeof file === "string" ? file : file.path || "";
            rows.append(h("button", { class: "ide-tool-row", type: "button",
              onclick: () => { if (filePath) openFile(filePath); } },
              file && file.status ? Studio.ui.badge(String(file.status), "muted") : null,
              h("span", { class: "grow truncate mono", text: filePath })));
          }
          if (files.length > 50) rows.append(h("p", { class: "help", text: `${files.length - 50} more file(s) not shown.` }));
          parts.append(rows);
        }
      } else if (output.action === "diff") {
        if (output.diff) parts.append(outputDetails("Diff", String(output.diff), "diff", options));
        else parts.append(h("p", { class: "help", text: "No changes in this diff." }));
      } else if (output.action === "log") {
        const commits = Array.isArray(output.commits) ? output.commits : [];
        if (!commits.length) parts.append(h("p", { class: "help", text: "No commits yet." }));
        else {
          const rows = h("div", { class: "stack tight" });
          for (const commit of commits.slice(0, 50)) {
            rows.append(h("div", { class: "ide-tool-commit" },
              Studio.ui.badge(String(commit.hash || "").slice(0, 9), "muted"),
              h("span", { class: "muted tiny", text: String(commit.date || "") }),
              h("span", { class: "grow truncate", text: String(commit.subject || "") })));
          }
          if (commits.length > 50) rows.append(h("p", { class: "help", text: `${commits.length - 50} more commit(s) not shown.` }));
          parts.append(rows);
        }
      }
    } else if ((entry.tool || "").startsWith("mcp:") || entry.tool === "acp.prompt") {
      structured = true;
      if (entry.tool === "acp.prompt" && (output.agent || output.stop_reason)) {
        parts.append(h("p", { class: "muted tiny",
          text: `Agent: ${output.agent || "agent"}${output.stop_reason ? ` · ${output.stop_reason}` : ""}` }));
      }
      const reply = typeof output.reply === "string" ? output.reply
        : typeof output.text === "string" ? output.text
          : typeof output.content === "string" ? output.content : "";
      if (reply.trim()) parts.append(markdownOutput(reply));
      else if (output.content !== undefined) parts.append(rawDetails("Content", pretty(output.content), "json", options));
    } else if (entry.tool === "web.search" || entry.tool === "http.fetch"
        || entry.tool === "news.headlines" || (entry.tool || "").startsWith("browser.")) {
      structured = true;
      const meta = h("div", { class: "row wrap" });
      if (output.status !== undefined) {
        meta.append(Studio.ui.badge(`HTTP ${output.status}`,
          output.ok === false ? "failed" : "completed"));
      }
      if (output.engine) meta.append(Studio.ui.badge(String(output.engine), "muted"));
      if (output.truncated) meta.append(Studio.ui.badge("Truncated", "warning"));
      if (Array.isArray(output.providers_used) && output.providers_used.length) {
        meta.append(Studio.ui.badge(String(output.providers_used.join(", ")), "muted"));
      } else if (output.source_used) {
        meta.append(Studio.ui.badge(String(output.source_used), "muted"));
      }
      if (output.count !== undefined && output.count !== null) {
        const count = Number(output.count) || 0;
        meta.append(Studio.ui.badge(`${count} result${count === 1 ? "" : "s"}`, "muted"));
      }
      if (meta.childElementCount) parts.append(meta);
      if (output.url) parts.append(h("div", { class: "ide-tool-path mono tiny muted", text: String(output.url) }));
      if (output.title) parts.append(h("strong", { class: "truncate", text: String(output.title) }));
      if (output.dialog) parts.append(Studio.ui.callout("warning", h("span", { text: String(output.dialog) })));
      if (typeof output.text === "string" && output.text) {
        parts.append(h("details", { class: "ide-tool-io", open: output.text.length < 4000 },
          h("summary", { text: `Text${output.chars ? ` · ${format.number(output.chars)} chars` : ""}` }),
          h("pre", { class: "ide-tool-code", text: output.text })));
      }
      if (typeof output.body === "string" && output.body) {
        parts.append(outputDetails("Body", output.body, "text", options));
      }
      if (output.result !== undefined) {
        parts.append(rawDetails("Result", pretty(output.result), "json", { ...options, open: true }));
      }
      const listed = Array.isArray(output.results) ? output.results
        : Array.isArray(output.items) ? output.items
          : Array.isArray(output.headlines) ? output.headlines : [];
      if (listed.length) {
        const rows = h("div", { class: "stack tight", role: "list" });
        for (const item of listed.slice(0, 20)) {
          const record = item && typeof item === "object" ? item : { title: String(item || "") };
          const title = String(record.title || record.headline || record.url || record.link || "Result");
          const url = String(record.url || record.link || "");
          const source = [record.source, record.date || record.published, record.kind]
            .filter(Boolean).map(String).join(" · ");
          const row = h("div", { class: "ide-tool-row ide-search-result", role: "listitem" });
          if (/^https?:\/\//i.test(url)) {
            row.append(h("a", {
              class: "grow truncate ide-search-link", href: url, target: "_blank",
              rel: "noopener noreferrer", text: title,
            }));
          } else {
            row.append(h("span", { class: "grow truncate", text: title }));
          }
          if (source) row.append(h("span", { class: "muted tiny truncate", text: source }));
          rows.append(row);
          const snippet = record.snippet || record.summary || "";
          if (snippet) rows.append(h("p", { class: "help ide-search-snippet", text: String(snippet) }));
        }
        if (listed.length > 20) {
          rows.append(h("p", { class: "help", text: `${listed.length - 20} more result(s) not shown.` }));
        }
        parts.append(rows);
      }
      if (Array.isArray(output.links) && output.links.length) {
        parts.append(rawDetails(`Links · ${output.links.length}`, pretty(output.links.slice(0, 20)), "json", options));
      }
      if (Array.isArray(output.forms) && output.forms.length) {
        parts.append(rawDetails(`Forms · ${output.forms.length}`, pretty(output.forms.slice(0, 20)), "json", options));
      }
    } else if (typeof output.content === "string" && output.content) {
      structured = true;
      const language = Studio.agentOutput.languageFor(path, output.language, output.content);
      parts.append(h("details", { class: "ide-tool-io", open: output.content.length < 2000 },
        h("summary", { text: "Contents" }), syntaxPre(output.content, language, { ...options, path })));
    } else if (Array.isArray(output.issues) && output.issues.length) {
      structured = true;
      parts.append(issueRows(output.issues, input.path));
    } else if (Array.isArray(output.matches)) {
      structured = true;
      if (!output.matches.length) parts.append(h("p", { class: "help", text: "No matches." }));
      const rows = h("div", { class: "stack tight" });
      for (const match of output.matches.slice(0, 40)) {
        rows.append(h("button", {
          class: "ide-tool-row", type: "button",
          onclick: () => { if (match.path) openFile(match.path, match.line); },
        }, Studio.ui.badge(`${match.path || "?"}:${match.line || ""}`, "accent"),
          h("span", { class: "grow truncate", text: match.text || "" })));
      }
      if (output.matches.length > 40) rows.append(h("p", { class: "help", text: `${output.matches.length - 40} more match(es) not shown.` }));
      parts.append(rows);
    } else if (Array.isArray(output.entries) || Array.isArray(output.files)) {
      structured = true;
      parts.append(pathRows(output.entries || output.files, input.path));
    } else if (typeof output.command === "string" || typeof output.stdout === "string") {
      structured = true;
      const meta = h("div", { class: "row wrap ide-tool-shell-meta" });
      if (output.cwd) meta.append(h("span", { class: "mono tiny muted", text: `cwd ${output.cwd}` }));
      if (output.returncode !== undefined && output.returncode !== null) {
        const code = Number(output.returncode);
        meta.append(Studio.ui.badge(`exit ${code}`, code === 0 ? "completed" : "failed",
          { title: output.timed_out ? "The command timed out" : `Exited with code ${code}` }));
      }
      if (output.stopped) meta.append(Studio.ui.badge("Stopped", "warning"));
      if (output.timed_out) meta.append(Studio.ui.badge("Timed out", "warning"));
      if (output.shell !== undefined) meta.append(Studio.ui.badge(output.shell ? "shell" : "argv", "muted"));
      if (output.venv) meta.append(h("span", { class: "muted tiny", text: `venv ${output.venv}` }));
      if (output.timeout_clamped) {
        meta.append(h("span", { class: "muted tiny", text: `timeout clamped to ${output.timeout}s` }));
      }
      if (meta.childElementCount) parts.append(meta);
      if (output.command) parts.append(h("div", { class: "ide-tool-path mono tiny", text: `$ ${output.command}` }));
      if (typeof output.stdout === "string" && output.stdout) {
        parts.append(outputDetails("Output", output.stdout, "shell", options));
      }
      if (typeof output.stderr === "string" && output.stderr) {
        parts.append(outputDetails("Errors", output.stderr, "shell", options));
      }
      if (!output.stdout && !output.stderr) parts.append(h("p", { class: "help", text: "No output." }));
    } else if (typeof output.diff === "string" && output.diff) {
      structured = true;
      if (!entry.change) parts.append(outputDetails("Diff", output.diff, "diff", options));
    } else if (typeof output.text === "string" && output.text) {
      structured = true;
      parts.append(outputDetails("Text", output.text, "text", options));
    } else if (typeof output.markdown === "string" && output.markdown) {
      structured = true;
      parts.append(markdownOutput(output.markdown));
    } else if (typeof output.reply === "string" && output.reply) {
      structured = true;
      parts.append(markdownOutput(output.reply));
    } else if (typeof output.answer === "string" && output.answer) {
      structured = true;
      parts.append(markdownOutput(output.answer));
    }
    if (!structured) parts.append(rawDetails("Result", pretty(output), "json", options));
    else parts.append(rawDetails("Raw JSON", pretty(output), "json", options));
    return parts;
  }

  function swarmState(agent) {
    if (agent.status) return agent.status;
    if (agent.ok === false) return "failed";
    if (agent.ok) return "done";
    return "queued";
  }

  function swarmPhaseLabel(phase) {
    return {
      planning: "Planning", work: "Working", review: "Reviewing",
      revise: "Revising", synthesis: "Synthesizing", stop: "Stopping",
    }[phase] || "Working";
  }

  function swarmAgentStatusLabel(state) {
    if (state === "done") return "Done";
    if (state === "failed") return "Failed";
    if (state === "reviewing") return "Reviewing";
    if (state === "revising") return "Revising";
    if (["running", "thinking", "writing", "tool"].includes(state)) return "Working";
    return "Queued";
  }

  function agentIsThinking(agent) {
    return ["running", "thinking", "writing", "tool", "reviewing", "revising"]
      .includes(swarmState(agent));
  }

  function liveSwarmAgents(project) {
    const transcript = (project.session && project.session.transcript) || [];
    for (let index = transcript.length - 1; index >= 0; index -= 1) {
      const entry = transcript[index];
      if (entry && entry.role === "tool" && entry.tool === "agent.swarm" && entry.pending) {
        return (entry.swarmAgents || []).filter(agentIsThinking);
      }
    }
    return [];
  }

  function syncParallelThinking(project) {
    if (!project || !project.live || !project.live.thinking) return;
    const block = project.live.thinking.element || project.live.thinking;
    if (block && typeof block.setParallel === "function") {
      block.setParallel(liveSwarmAgents(project).length > 1);
    }
  }

  function parallelThinkingBlock(entry, agents) {
    const open = entry.swarmThinkingOpen !== undefined
      ? Boolean(entry.swarmThinkingOpen) : agents.length === 1;
    const items = [];
    const box = h("div", { class: `ide-parallel-thinking${agents.length === 1 ? " single" : ""}` });
    for (const agent of agents) {
      const label = agent.label || agent.agent || "Agent";
      const reasoning = String(agent.reasoning || agent.text || "");
      const item = h("details", { class: "ide-parallel-agent", open },
        h("summary", {},
          h("span", { class: "thinking-pulse", "aria-hidden": "true" }),
          h("strong", { class: "grow truncate", text: label }),
          Studio.ui.badge(swarmAgentStatusLabel(swarmState(agent)), "running")),
        h("pre", {
          class: "ide-parallel-reasoning", "data-agent-reasoning": agent.agent || "",
          text: reasoning ? reasoning.slice(-6000) : "Waiting for the model…",
        }));
      items.push(item);
    }
    const toggle = h("button", { class: "button small ghost", type: "button" },
      open ? "Collapse all" : "Expand all");
    toggle.addEventListener("click", () => {
      const next = !items.every(item => item.open);
      for (const item of items) item.open = next;
      entry.swarmThinkingOpen = next;
      toggle.textContent = next ? "Collapse all" : "Expand all";
    });
    const title = agents.length === 1
      ? `${agents[0].label || agents[0].agent || "Agent"} is thinking`
      : `${agents.length} agents thinking`;
    box.append(h("div", { class: "ide-parallel-head" },
      h("span", { class: "thinking-pulse", "aria-hidden": "true" }),
      h("strong", { class: "grow", text: title }), toggle));
    const grid = h("div", { class: "ide-parallel-grid" });
    for (const item of items) grid.append(item);
    box.append(grid);
    return box;
  }

  function applySwarmMission(entry, event) {
    if (!entry || !event || typeof event !== "object") return;
    if (event.todos && Array.isArray(event.todos.steps)) {
      entry.swarmTodos = event.todos.steps;
      if (event.todos.progress) entry.swarmProgress = event.todos.progress;
    }
    if (event.progress && typeof event.progress === "object") {
      entry.swarmProgress = event.progress;
    }
    if (event.graph && typeof event.graph === "object") {
      entry.swarmGraph = event.graph;
      if (Array.isArray(event.graph.criteria)) entry.swarmCriteria = event.graph.criteria;
    }
    if (Array.isArray(event.criteria)) entry.swarmCriteria = event.criteria;
    if (event.timeline !== undefined) {
      entry.swarmTimeline = Studio.swarm.timelineEntries(event.timeline);
    }
    if (Array.isArray(event.trace_agents)) entry.swarmTraceAgents = event.trace_agents;
    if (event.trace && typeof event.trace === "object") entry.swarmTrace = event.trace;
    if (event.mission && typeof event.mission === "object" && event.mission.report) {
      entry.swarmMissionReport = String(event.mission.report).slice(0, 6000);
    }
  }

  function liveSwarmAgent(agent, isLead) {
    const state = swarmState(agent);
    const working = agentIsThinking(agent);
    const label = agent.label || agent.agent || agent.id || "Agent";
    const task = oneLine(agent.task || "", 120);
    const reasoning = cleanReasoning(agent.reasoning || agent.text || "");
    const visible = reasoning.length > SWARM_LIVE_CHARS
      ? `…${reasoning.slice(-SWARM_LIVE_CHARS)}` : reasoning;
    const note = visible || (agent.lastTool
      ? `Using ${toolLabel(agent.lastTool)}…` : "Waiting for the model…");
    const glyph = working
      ? h("span", { class: "spinner" })
      : h("span", { class: "ide-entry-glyph" },
        icon(state === "failed" ? "alert" : "check", "small"));
    const facts = [];
    if (agent.role && !isLead) facts.push(agent.role);
    if (agent.lastTool) facts.push(toolLabel(agent.lastTool));
    const subtitle = working || state === "failed" ? task : "";
    const factsText = working || state === "failed" ? facts.join(" · ") : "";
    const statusText = state === "done"
      ? (agent.elapsed ? `${agent.elapsed}s` : "")
      : swarmAgentStatusLabel(state);
    const header = h("summary", { class: "ide-live-agent-head" },
      glyph,
      h("div", { class: "grow ide-live-agent-title" },
        h("strong", { class: "truncate", text: label }),
        subtitle ? h("span", { class: "muted tiny truncate", text: subtitle }) : null),
      isLead ? Studio.ui.badge("Team lead", "accent") : null,
      factsText ? h("span", { class: "muted tiny truncate ide-live-agent-facts",
        text: factsText }) : null,
      working && agent.started ? Studio.ui.liveClock(agent.started) : null,
      statusText ? h("span", { class: "muted tiny", text: statusText }) : null);
    const body = working ? h("div", { class: "ide-live-agent-body" },
      h("div", { class: `ide-live-thinking-text${visible ? "" : " empty"}`,
        "data-agent-reasoning": agent.agent || agent.id || "", text: note }),
      agent.error ? Studio.ui.callout("danger", h("span", { text: agent.error })) : null
    ) : (agent.error || agent.output) ? h("div", { class: "ide-live-agent-body" },
      agent.error ? Studio.ui.callout("danger", h("span", { text: agent.error })) : null)
      : null;
    const expanded = agent.open !== undefined
      ? Boolean(agent.open) : working || state === "failed";
    const outputText = String(agent.output || "").slice(-4000);
    const appendOutput = () => {
      if (!body || !outputText || body.querySelector(".ide-live-output")) return;
      body.append(h("pre", { class: "ide-live-output", text: outputText }));
    };
    if (expanded) appendOutput();
    const card = h("details", {
      class: `ide-live-agent ${state}${isLead ? " lead" : ""}`,
      open: expanded,
      dataset: { agent: agent.agent || agent.id || "" },
    }, header, body);
    card.addEventListener("toggle", () => {
      agent.open = card.open;
      if (card.open) appendOutput();
    });
    return card;
  }

  function liveSwarmTeams(agents) {
    const box = h("div", { class: "ide-live-teams" });
    for (const group of Studio.swarm.teamGroups(agents)) {
      const section = h("section", {
        class: `ide-live-team${group.lead ? " has-lead" : ""}`,
      });
      if (group.lead) {
        section.append(liveSwarmAgent(group.lead, true));
        if (group.agents.length) {
          const members = h("div", { class: "ide-live-team-members" });
          for (const agent of group.agents) members.append(liveSwarmAgent(agent, false));
          section.append(members);
        }
      } else {
        for (const agent of group.agents) section.append(liveSwarmAgent(agent, false));
      }
      box.append(section);
    }
    return box;
  }

  /* While a swarm runs, the pending card is the panel: a full-width board of
     full-width agent thought rows, newest at the bottom, completed rows collapsed
     to one line.  The finished card replaces it in the transcript. */
  function renderLiveSwarm(entry) {
    const agents = entry.swarmAgents
      || (entry.output && Array.isArray(entry.output.agents) ? entry.output.agents : []);
    const meta = entry.swarmMeta || {};
    const working = agents.filter(agentIsThinking).length;
    const done = agents.filter(agent => swarmState(agent) === "done").length;
    const failed = agents.filter(agent => swarmState(agent) === "failed").length;
    const todoValue = entry.swarmTodos || (entry.output && entry.output.todos) || [];
    const todos = Array.isArray(todoValue) ? todoValue
      : (todoValue && Array.isArray(todoValue.steps) ? todoValue.steps : []);
    const progress = entry.swarmProgress || (todoValue && todoValue.progress) || {};
    const head = h("div", { class: "ide-live-head" },
      h("span", { class: "spinner" }),
      h("strong", { class: "grow truncate",
        text: meta.strategy ? `Swarm · ${String(meta.strategy).replace(/_/g, " ")}` : "Swarm" }),
      meta.round ? h("span", { class: "muted tiny",
        text: `Round ${meta.round}${meta.rounds ? `/${meta.rounds}` : ""}` }) : null,
      h("span", { class: "muted tiny",
        text: `${working} working · ${done} done${failed ? ` · ${failed} failed` : ""}` }));
    const node = h("article", {
      class: "ide-entry swarm live",
      dataset: { swarm: entry.call || "", live: "swarm" },
    }, head);
    if (todos.length) {
      const progressNode = Studio.swarm.missionProgress(todos, progress);
      if (progressNode) node.append(progressNode);
    }
    if (!agents.length) {
      node.append(h("p", { class: "muted tiny", text: "The leader is planning the team…" }));
    } else {
      node.append(liveSwarmTeams(agents));
    }
    return node;
  }

  function renderSwarmEntry(entry, pending) {
    if (pending) return renderLiveSwarm(entry);
    return renderSwarmHistory(entry, false);
  }

  function renderSwarmHistory(entry, pending) {
    const agents = entry.swarmAgents
      || (entry.output && Array.isArray(entry.output.agents) ? entry.output.agents : []);
    const meta = entry.swarmMeta || {};
    const reviews = entry.swarmReviews || [];
    const messages = entry.swarmMessages || [];
    const memory = entry.swarmMemory || [];
    const changed = entry.swarmChanged || (entry.output && entry.output.changed_files) || [];
    const edits = entry.swarmEditPlan || (entry.output && entry.output.edit_plan) || [];
    const todoValue = entry.swarmTodos || (entry.output && entry.output.todos) || [];
    const todos = Array.isArray(todoValue) ? todoValue
      : (todoValue && Array.isArray(todoValue.steps) ? todoValue.steps : []);
    const progress = entry.swarmProgress
      || (todoValue && todoValue.progress)
      || (entry.output && entry.output.progress) || {};
    const mission = Studio.swarm.missionStats(todos, progress);
    const todoDone = mission.done;
    const graph = entry.swarmGraph || (entry.output && entry.output.graph) || {};
    const graphNodes = Array.isArray(graph.nodes) ? graph.nodes : [];
    const graphCounts = graph.counts || graph;
    const outputCriteria = entry.output && Array.isArray(entry.output.criteria)
      ? entry.output.criteria : [];
    const graphCriteria = Array.isArray(graph.criteria) ? graph.criteria : [];
    const criteria = (Array.isArray(entry.swarmCriteria) && entry.swarmCriteria.length)
      ? entry.swarmCriteria
      : (outputCriteria.length ? outputCriteria : graphCriteria);
    const criteriaMet = criteria.filter(node => node.status === "done").length;
    const criteriaCount = criteria.length
      || (Array.isArray(meta.criteria) ? meta.criteria.length : 0);
    const timeline = Studio.swarm.timelineEntries(
      entry.swarmTimeline || (entry.output && entry.output.timeline) || []);
    const traceStats = entry.swarmTrace || (entry.output && entry.output.trace) || {};
    const traceEntries = Math.max(0, Number(traceStats.entries) || 0);
    const messageCount = Math.max(messages.length, Number(meta.messageCount) || 0);
    const reviewCount = Math.max(reviews.length, Number(meta.reviewCount) || 0);
    const memoryCount = Math.max(memory.length, Number(meta.memoryCount) || 0);
    const run = Studio.swarm.outcome(meta, entry.ok, agents);
    const finished = run.finishedCount;
    const failed = run.agentFailed;
    const active = pending && !run.finished;
    const role = meta.strategy ? String(meta.strategy).replace(/_/g, " ") : "leader-planned";
    const body = h("div", { class: "stack tight ide-entry-body" });

    body.append(h("div", { class: "ide-swarm-meta" },
      Studio.ui.badge(role, "accent"),
      meta.round ? Studio.ui.badge(`Round ${meta.round}${meta.rounds ? `/${meta.rounds}` : ""}`, "muted") : null,
      meta.phase ? Studio.ui.badge(swarmPhaseLabel(meta.phase), pending ? "running" : "muted") : null,
      run.timedOut ? Studio.ui.badge("Time limit", "warning",
        { title: "The work budget ended; the answer uses the work that was already collected." }) : null,
      run.assembled && !run.timedOut
        ? Studio.ui.badge("Assembled", "warning",
          { title: "The leader did not synthesise; this card holds each agent's hand-off." })
        : null,
      reviews.length ? Studio.ui.badge(`${reviewCount} review${reviewCount === 1 ? "" : "s"}`, "completed") : null,
      messageCount ? Studio.ui.badge(`${messageCount} message${messageCount === 1 ? "" : "s"}`, "muted") : null,
      memoryCount ? Studio.ui.badge(`${memoryCount} shared key${memoryCount === 1 ? "" : "s"}`, "muted") : null,
      todos.length ? Studio.ui.badge(`Mission ${mission.done}/${mission.total} · ${mission.percent}%`,
        mission.percent === 100 ? "completed" : "running") : null,
      criteriaCount ? Studio.ui.badge(`Criteria ${criteriaMet}/${criteriaCount}`,
        criteriaCount && criteriaMet === criteriaCount ? "completed" : "muted") : null,
      mission.blocked ? Studio.ui.badge(`${mission.blocked} blocked`, "failed") : null,
      Number(graphCounts.nodes) ? Studio.ui.badge(
        `${graphCounts.nodes} graph node${graphCounts.nodes === 1 ? "" : "s"}`, "muted") : null,
      traceEntries ? Studio.ui.badge(`${traceEntries} trace${traceEntries === 1 ? "" : "s"}`, "muted") : null,
      edits.length ? Studio.ui.badge(`${edits.length} planned edit${edits.length === 1 ? "" : "s"}`, "accent") : null,
      changed.length ? Studio.ui.badge(`${changed.length} file${changed.length === 1 ? "" : "s"} changed`, "accent") : null));

    if (meta.leaderNote) {
      body.append(h("p", { class: "muted tiny ide-swarm-leader", text: meta.leaderNote }));
    }
    const thinkingAgents = active ? agents.filter(agentIsThinking) : [];
    if (thinkingAgents.length) {
      body.append(parallelThinkingBlock(entry, thinkingAgents));
    }
    if (meta.error) {
      body.append(Studio.ui.callout("danger", h("span", { text: String(meta.error) })));
    }
    if (criteriaCount) {
      const criteriaView = Studio.swarm.criteriaRows(criteria, meta.criteria);
      if (criteriaView) {
        body.append(h("details", { class: "ide-swarm-section", open: false },
          h("summary", { text: `Success criteria · ${criteriaMet}/${criteriaCount} met` }),
          criteriaView));
      }
    }
    if (todos.length) {
      body.append(h("details", { class: "ide-swarm-section", open: !meta.finished },
        h("summary", { text: `Mission todolist · ${mission.done}/${mission.total}` }),
        Studio.swarm.missionProgress(todos, progress),
        Studio.swarm.missionRows(todos, progress)));
    }
    if (edits.length) {
      const rows = h("div", { class: "stack tight" });
      for (const edit of edits.slice(0, 16)) {
        rows.append(h("div", { class: "row between wrap" },
          h("span", { class: "mono tiny", text: edit.path || "file" }),
          h("span", { class: "muted tiny", text: edit.agent || "editor" })));
      }
      body.append(h("details", { class: "ide-swarm-section", open: !meta.finished },
        h("summary", { text: `Leader edit plan · ${edits.length} file${edits.length === 1 ? "" : "s"}` }),
        rows));
    }
    const activity = Studio.swarm.timelineRows(timeline, 10);
    if (activity) {
      body.append(h("details", { class: "ide-swarm-section", open: false },
        h("summary", { text: `Mission activity · ${timeline.length}` }), activity));
    }
    if (graphNodes.length) {
      body.append(h("details", { class: "ide-swarm-section", open: false },
        h("summary", { text: `Exploration graph · ${graphNodes.length} node${graphNodes.length === 1 ? "" : "s"}` }),
        Studio.swarm.graphRows(graphNodes)));
    }
    const openGaps = [...(meta.gaps || []), ...(meta.unmetCriteria || [])];
    if (openGaps.length) {
      body.append(Studio.ui.callout("warning",
        h("span", { text: `Open gaps: ${openGaps.slice(0, 6).join("; ")}` })));
    }
    if (!agents.length) {
      body.append(h("p", { class: "muted tiny",
        text: pending ? "The leader is planning the team…" : "No agents reported." }));
    }

    const list = h("div", { class: "ide-swarm-agents" });
    const renderAgent = (agent, isLead) => {
      const state = swarmState(agent);
      const running = ["running", "thinking", "writing", "tool", "reviewing", "revising", "queued"].includes(state);
      const glyph = running && active
        ? h("span", { class: "spinner" })
        : h("span", { class: "ide-entry-glyph" },
          icon(state === "failed" ? "alert" : state === "done" ? "check" : "sparkle", "small"));
      const label = agent.label || agent.agent || agent.id || "Agent";
      const detail = h("div", { class: "ide-swarm-body" });
      const plan = Array.isArray(agent.plan) ? agent.plan : [];
      const planDone = plan.filter(step => step.status === "done").length;
      const facts = [];
      if (agent.role) facts.push(agent.role);
      if (isLead) facts.push("team lead");
      if (plan.length) facts.push(`plan ${planDone}/${plan.length}`);
      if (agent.score !== undefined && agent.score !== null) facts.push(`${agent.score}/5`);
      if (agent.version && agent.version > 1) facts.push(`v${agent.version}`);
      if (agent.steps) facts.push(`${agent.steps} step${agent.steps === 1 ? "" : "s"}`);
      const retried = agent.tool_retries ?? agent.toolRetries ?? 0;
      if (retried) facts.push(`${retried} tool retr${retried === 1 ? "y" : "ies"}`);
      if (agent.elapsed) facts.push(`${agent.elapsed}s`);
      if (facts.length) detail.append(h("p", { class: "muted tiny ide-swarm-facts", text: facts.join(" · ") }));
      if (agent.task) detail.append(h("p", { class: "muted tiny", text: agent.task }));
      if (plan.length) {
        const steps = h("ol", { class: "swarm-plan" });
        for (const step of plan) {
          steps.append(h("li", {
            class: `swarm-plan-step ${step.status || "pending"}`,
            text: step.text || "",
          }));
        }
        detail.append(steps);
      }
      if (agent.lastTool) detail.append(h("p", { class: "muted tiny", text: `Last tool: ${agent.lastTool}` }));
      if (agent.note && !agent.output) detail.append(h("p", { class: "muted tiny", text: agent.note }));
      if (agent.error) {
        detail.append(Studio.ui.callout("danger", h("span", { text: agent.error })));
      } else if (agent.output) {
        const output = h("div", { class: "ide-swarm-output" });
        Studio.markdown.into(output, agent.output);
        detail.append(output);
      } else if (agent.text) {
        detail.append(h("pre", { class: "ide-swarm-preview", text: agent.text.slice(-4000) }));
      }
      return h("details", {
        class: `ide-swarm-agent ${state}${isLead ? " team-lead" : ""}`,
        open: running || state === "failed",
      },
        h("summary", {},
          glyph,
          h("span", { class: "grow" },
            h("strong", { text: label }),
            agent.task ? h("span", { class: "ide-swarm-task", text: agent.task }) : null),
          Studio.ui.badge(swarmAgentStatusLabel(state),
            state === "done" ? "completed" : state === "failed" ? "failed"
              : state === "queued" ? "muted" : "running")),
        detail);
    };
    for (const group of Studio.swarm.teamGroups(agents)) {
      if (group.lead) {
        const team = h("div", { class: "ide-swarm-team" });
        team.append(renderAgent(group.lead, true));
        if (group.agents.length) {
          const members = h("div", { class: "ide-swarm-team-members" });
          for (const agent of group.agents) members.append(renderAgent(agent, false));
          team.append(members);
        }
        list.append(team);
      } else {
        for (const agent of group.agents) list.append(renderAgent(agent, false));
      }
    }
    body.append(list);

    if (reviews.length) {
      const rows = h("div", { class: "stack tight" });
      for (const review of reviews.slice(-8)) {
        const reviewer = agents.find(agent => (agent.agent || agent.id) === review.reviewer);
        const target = agents.find(agent => (agent.agent || agent.id) === review.target);
        rows.append(h("div", { class: "ide-swarm-review" },
          Studio.ui.badge(`${review.score ?? "?"}/5`, review.score >= 4 ? "completed" : "warning"),
          h("span", { class: "grow tiny",
            text: `${reviewer ? reviewer.label : review.reviewer} → ${target ? target.label : review.target}` }),
          h("span", { class: "muted tiny truncate",
            text: oneLine((review.issues || []).join("; ") || review.summary || "reviewed", 110) })));
      }
      body.append(h("details", { class: "ide-swarm-section", open: reviews.length <= 3 },
        h("summary", { text: `Peer review · ${reviews.length} review${reviews.length === 1 ? "" : "s"}` }), rows));
    }

    if (messages.length) {
      const rows = h("div", { class: "stack tight" });
      for (const message of messages.slice(-12)) {
        rows.append(h("div", { class: "ide-swarm-message" },
          h("span", { class: "mono tiny muted", text: `${message.from} → ${message.to}` }),
          h("span", { class: "grow tiny", text: oneLine(message.text, 220) })));
      }
      body.append(h("details", { class: "ide-swarm-section" },
        h("summary", { text: `Agent messages · ${messages.length}` }), rows));
    }

    if (memory.length) {
      const rows = h("div", { class: "row wrap" });
      for (const item of memory.slice(-16)) rows.append(Studio.ui.badge(item.key || item, "muted"));
      body.append(h("details", { class: "ide-swarm-section" },
        h("summary", { text: `Shared memory · ${memory.length} key${memory.length === 1 ? "" : "s"}` }), rows));
    }

    if (changed.length) {
      const rows = h("div", { class: "stack tight" });
      for (const path of changed.slice(0, 20)) {
        rows.append(h("button", { class: "ide-tool-row", type: "button",
          onclick: () => openFile(path) },
          icon("file", "small"), h("span", { class: "grow truncate", text: path })));
      }
      body.append(h("details", { class: "ide-swarm-section" },
        h("summary", { text: `Files changed · ${changed.length}` }), rows));
    }

    if (meta.final && !active) {
      const summary = h("div", { class: "ide-swarm-final" });
      Studio.markdown.into(summary, meta.final);
      body.append(h("details", { class: "ide-swarm-section", open: false },
        h("summary", { text: "Synthesised result" }), summary));
    }

    const missionReport = entry.swarmMissionReport
      || (entry.output && entry.output.mission && entry.output.mission.report) || "";
    if (missionReport) {
      const report = h("div", { class: "ide-swarm-final" });
      Studio.markdown.into(report, missionReport);
      body.append(h("details", { class: "ide-swarm-section", open: false },
        h("summary", { text: "Mission report" }), report));
    }

    return rememberDetails(entry, h("details", {
      class: `ide-entry tool card swarm${failed || run.failed ? " failed" : ""}`,
      open: expandedEntries.has(entry) ? expandedEntries.get(entry)
        : Boolean(active || failed || run.failed),
    },
      h("summary", { class: "ide-entry-head" },
        h("span", { class: "ide-entry-glyph" }, icon("agents", "small")),
        h("strong", { class: "ide-tool-label grow", text: "Agent swarm" }),
        h("span", { class: "muted tiny", text: `${finished}/${agents.length} finished` }),
        active ? Studio.ui.badge("Running", "running")
          : run.cancelled ? Studio.ui.badge("Stopped", "muted")
            : run.failed ? Studio.ui.badge(failed ? "Finished with failures" : "Failed", "failed")
              : failed ? Studio.ui.badge("Finished with failures", "failed")
                : Studio.ui.badge("Done", "completed"),
        h("span", { class: "ide-chevron" }, icon("chevron-down", "small"))),
      body));
  }

  function rememberDetails(entry, element) {
    const summary = element.querySelector("summary");
    if (summary) {
      summary.addEventListener("click", () => {
        setTimeout(() => expandedEntries.set(entry, element.open), 0);
      });
    }
    return element;
  }

  function paintToolLiveOutput(card, entry) {
    if (!card) return;
    const pre = card.querySelector(".ide-tool-live-pre");
    if (!pre) return;
    const text = entry.liveOutput || "";
    if (!text) {
      if (pre.textContent !== "Waiting for output…") pre.textContent = "Waiting for output…";
      pre.__liveText = "";
    } else {
      const previous = pre.__liveText || "";
      if (previous && text.startsWith(previous) && text.length > previous.length) {
        /* Streaming shell output grows at the end; append the delta to the
           existing text node instead of replacing up to 24 KB per chunk. */
        const delta = text.slice(previous.length);
        const first = pre.firstChild;
        if (first && first.nodeType === 3 && typeof first.appendData === "function") {
          first.appendData(delta);
        } else {
          pre.textContent = text;
        }
      } else if (text !== previous) {
        pre.textContent = text;
      }
      pre.__liveText = text;
    }
    pre.classList.toggle("empty", !text);
    if (card.open && !card.__liveScrollFrame) {
      /* Stream ticks arrive many times per second; pinning the output box once
         per frame avoids a synchronous layout read per chunk. */
      const pin = () => {
        card.__liveScrollFrame = 0;
        if (!card.open || pre.isConnected === false) return;
        pre.scrollTop = pre.scrollHeight;
      };
      if (typeof requestAnimationFrame !== "function") {
        pin();
      } else {
        card.__liveScrollFrame = true;
        const frame = requestAnimationFrame(pin);
        if (card.__liveScrollFrame === true) card.__liveScrollFrame = frame;
      }
    }
  }

  function toolActionButton(iconName, label, onclick, options = {}) {
    return h("button", {
      class: `icon-button small ide-tool-action${options.className ? ` ${options.className}` : ""}`,
      type: "button", "aria-label": label, title: options.title || label,
      disabled: Boolean(options.disabled),
      onclick: event => {
        if (options.stop) { event.preventDefault(); event.stopPropagation(); }
        onclick(event);
      },
    }, icon(iconName, "small"));
  }

  function renderToolEntry(entry, pending, options = {}) {
    if (entry.tool === "agent.swarm") return renderSwarmEntry(entry, pending);
    const detailOptions = options.lazy === undefined ? { ...options, lazy: true } : options;
    const project = options.project || activeProject();
    const ok = entry.ok;
    const stopped = !pending && Boolean(entry.stopped
      || (entry.output && typeof entry.output === "object" && entry.output.stopped));
    const interrupted = !pending && ok === false && EDIT_TOOLS.has(entry.tool);
    /* A successful call needs no badge: the check glyph and the row itself say
       it finished. Only live, stopped and failed calls need a status word. */
    const badge = pending ? Studio.ui.badge(entry.stopping ? "Stopping" : "Running", "running")
      : stopped ? Studio.ui.badge("Stopped", "warning")
        : interrupted ? Studio.ui.badge("Interrupted edit", "warning")
          : ok === false ? Studio.ui.badge("Failed", "failed") : null;
    const input = entry.input && typeof entry.input === "object" ? entry.input : {};
    const output = entry.output && typeof entry.output === "object" ? entry.output : {};
    const summary = toolSummary(entry);
    const summaryView = toolSummaryView(entry, summary);
    const path = (entry.change && entry.change.path) || input.path || (entry.output && entry.output.path) || "";
    const startLine = entry.output && typeof entry.output === "object" ? entry.output.start_line : 0;
    const failure = !pending && !stopped && ok === false && entry.output && typeof entry.output === "object"
      ? entry.output : null;
    const truncation = toolTruncationText(entry);
    const notes = toolOutputNotes(entry, ok !== false);
    const elapsedText = toolElapsedText(entry);
    const actions = [];
    if (path) {
      actions.push(toolActionButton("external", "Open file", () => openFile(path, startLine),
        { title: `Open ${path}` }));
    }
    if (!pending && entry.output !== undefined) {
      actions.push(toolActionButton("copy", "Copy result", () => {
        Studio.copy(pretty(entry.output, 30000), "Tool result copied")
          .catch(error => Studio.toast(error.message, "error"));
      }));
    }
    if (Object.keys(input).length) {
      actions.push(toolActionButton("download", "Copy input", () => {
        Studio.copy(JSON.stringify(input, null, 2), "Tool input copied")
          .catch(error => Studio.toast(error.message, "error"));
      }));
    }
    if (typeof input.command === "string" && input.command) {
      actions.push(toolActionButton("copy", "Copy command",
        () => { void Studio.copy(input.command, "Command copied"); }));
    }
    const subagent = entry.tool === "agent.delegate"
      && output.subagent && typeof output.subagent === "object" ? output.subagent : null;
    if (subagent && subagent.session_id) {
      actions.push(toolActionButton("agents", "Open subagent", () => { void openSubagentSession(subagent); },
        { title: subagent.title || `Open ${subagent.session_id}` }));
    }
    const change = changeDiff(entry) || entry.change;
    const hasDiff = Boolean(change && change.diff);
    const card = toolUsesCard(entry.tool);
    const terminalCard = toolIsTerminal(entry.tool);
    const diffCard = Boolean(card && hasDiff && EDIT_TOOLS.has(entry.tool));
    const commandPill = terminalCard && !diffCard;
    const diffNode = diffBlock(change, { ...detailOptions, open: true, bare: Boolean(card && hasDiff) });
    const preview = entry.preview && entry.preview.data_url && !pending ? entry.preview : null;
    const previewPath = preview ? (preview.path || path) : "";
    const previewNode = preview ? h("button", {
      class: "ide-tool-image-button", type: "button",
      title: previewPath ? `Open ${previewPath}` : "Open image",
      "aria-label": previewPath ? `Open image ${previewPath}` : "Open image",
      onclick: event => {
        event.preventDefault();
        event.stopPropagation();
        if (previewPath) openFile(previewPath);
      },
    }, h("img", { class: "ide-tool-image", src: preview.data_url,
      alt: `Preview of ${previewPath || "image"}`, loading: "lazy" })) : null;
    const streaming = STREAMING_TOOLS.has(entry.tool) || Boolean(entry.liveOutput);
    const pendingLabel = ["file.write", "file.edit", "file.delete", "apply_code_action"].includes(entry.tool)
      ? "Preparing changes…" : "Running tool…";
    const location = path ? h("button", {
      class: "icon-button small ide-tool-location", type: "button",
      "aria-label": `Open ${path}`,
      title: `Open ${path}${startLine ? ` at line ${startLine}` : ""}`,
      onclick: event => {
        event.preventDefault();
        event.stopPropagation();
        openFile(path, startLine);
      },
    }, icon("file", "small")) : null;
    const added = Number(change && change.added !== undefined ? change.added : output.added) || 0;
    const removed = Number(change && change.removed !== undefined ? change.removed : output.removed) || 0;
    const statsPill = h("span", { class: "ide-change-pill", title: "Lines added and removed" },
      h("span", { class: "diff-stat add", text: `+${added}` }),
      h("span", { class: "diff-stat del", text: `−${removed}` }));
    const statusTitle = pending ? (entry.stopping ? "Stopping" : "Running")
      : stopped ? "Stopped" : interrupted ? "Interrupted edit"
        : ok === false ? "Failed" : "Completed";
    let summaryNode;
    if (diffCard) {
      const pendingChange = Boolean(path)
        && pendingChanges(project).some(item => item.path === path);
      const copyText = change && change.diff ? change.diff : pretty(entry.output, 30000);
      const revertDiff = async () => {
        if (!project || !path) return;
        const result = await reviewRequest(project, path, "revert");
        if (result && isActive(project)) {
          renderChangeReview(project);
          renderTranscript(project);
        }
      };
      summaryNode = h("summary", { class: "ide-entry-head ide-diff-card-head", title: statusTitle },
        h("span", { class: "ide-entry-glyph ide-diff-file-icon" }, icon("file", "small")),
        h("button", {
          class: "ide-diff-file-path", type: "button",
          title: path ? `Open ${path}` : toolCardLabel(entry.tool, pending),
          "aria-label": path ? `Open ${path}` : toolCardLabel(entry.tool, pending),
          disabled: !path,
          onclick: event => {
            event.preventDefault();
            event.stopPropagation();
            if (path) openFile(path, startLine);
          },
        }, h("span", { class: "truncate", text: path || toolCardLabel(entry.tool, pending) })),
        statsPill,
        h("span", { class: "grow" }),
        pending && entry.started ? Studio.ui.liveClock(entry.started) : null,
        elapsedText ? h("span", { class: "muted tiny", text: elapsedText }) : null,
        badge,
        h("div", { class: "ide-diff-actions" },
          toolActionButton("external", "Open file", () => openFile(path, startLine), {
            title: path ? `Open ${path}` : "Open file", disabled: !path, stop: true,
          }),
          toolActionButton("copy", "Copy diff", () => { void Studio.copy(copyText, "Diff copied"); }, {
            title: "Copy diff", stop: true,
          }),
          toolActionButton("undo", "Revert file", () => { void revertDiff(); }, {
            title: path ? `Revert ${path}` : "Revert file",
            disabled: !path || Boolean(project && project.running) || !pendingChange,
            stop: true,
          })));
    } else if (commandPill) {
      const commandSource = output.command || input.command || summary || toolCardLabel(entry.tool, pending);
      const pillElapsed = elapsedText || (Number(entry.elapsed) > 0
        ? format.seconds(Number(entry.elapsed)).replace(/\s+/g, "") : "");
      summaryNode = h("summary", {
        class: "ide-entry-head ide-command-pill-head",
        title: pending ? statusTitle : `${toolCardLabel(entry.tool, false)}: ${oneLine(commandSource, 120)}`,
      },
      h("span", { class: "ide-entry-glyph" },
        pending ? h("span", { class: "spinner" }) : icon(ok === false ? "alert" : "check", "small")),
      h("span", { class: "ide-command-pill-command truncate", text: oneLine(commandSource, 100) }),
      pillElapsed ? h("span", { class: "ide-command-pill-time", text: `(${pillElapsed})` }) : null,
      badge);
    } else {
      summaryNode = h("summary", { class: "ide-entry-head", title: statusTitle },
        h("span", { class: "ide-chevron" }, icon("chevron-down", "small")),
        h("span", { class: "ide-entry-glyph" },
          icon(ok === false ? "alert" : toolGlyph(entry.tool), "small")),
        h("strong", { class: "ide-tool-label", text: toolCardLabel(entry.tool, pending) }),
        summaryView,
        h("span", { class: "grow" }),
        h("span", { class: "ide-tool-meta" },
          truncation ? h("span", { class: "ide-tool-warning-icon", title: truncation,
            "aria-label": "Output shortened" }, icon("info", "small")) : null,
          pending && entry.started ? Studio.ui.liveClock(entry.started) : null,
          elapsedText ? h("span", { class: "muted tiny", text: elapsedText }) : null,
          badge,
          location));
    }
    const body = h("div", { class: "ide-entry-body" },
      h("div", { class: "ide-tool-path mono tiny muted", text: entry.tool }));
    if (failure) {
      body.append(Studio.ui.callout("danger", h("div", { class: "stack tight" },
        h("span", { text: String(failure.error || "The tool failed.") }),
        failure.hint ? h("span", { class: "muted tiny", text: String(failure.hint) }) : null)));
    }
    if (stopped) {
      body.append(h("p", { class: "ide-tool-note warning",
        text: "Stopped by the user; the command and its children were stopped." }));
    }
    for (const note of notes) {
      body.append(note.tone === "warning"
        ? Studio.ui.callout("warning", h("span", { text: note.text }))
        : h("p", { class: "muted tiny ide-tool-note-line", text: note.text }));
    }
    if (Number(entry.attempts) > 1) {
      body.append(h("p", { class: "ide-tool-note warning",
        text: `Retried after a temporary failure (${entry.attempts} attempts).` }));
    }
    if (truncation) body.append(h("p", { class: "ide-tool-note warning", text: truncation }));
    if (previewNode) body.append(previewNode);
    if (pending) {
      if (EDIT_TOOLS.has(entry.tool)) {
        if (!hasDiff && !streaming) body.append(diffLoadingBars("Preparing changes"));
      } else {
        body.append(streaming
          ? h("div", { class: "ide-tool-live" },
            h("div", { class: "ide-tool-live-head" }, h("span", { class: "spinner" }),
              h("span", { class: "grow", text: "Live output" }),
              entry.stopping ? h("span", { class: "muted tiny", text: "Stopping…" })
                : h("button", {
                  class: "button small ghost ide-tool-stop", type: "button",
                  title: "Stop this command and keep its output",
                  "aria-label": "Stop this command",
                  onclick: event => {
                    event.preventDefault();
                    event.stopPropagation();
                    void stopTool(activeProject(), entry);
                  },
                }, icon("stop", "small"), h("span", { text: "Stop" }))),
            h("pre", { class: `ide-tool-live-pre${entry.liveOutput ? "" : " empty"}`,
              text: entry.liveOutput || "Waiting for output…" }))
          : h("div", { class: "ide-tool-pending" }, h("span", { class: "spinner" }),
            h("span", { text: pendingLabel })));
      }
    }
    if (diffCard) {
      body.append(diffNode);
      const io = toolIoButtons(entry);
      if (io) body.append(io);
    } else {
      if (card && hasDiff) body.append(diffNode);
      if (Object.keys(input).length) {
        body.append(rawDetails("Input", pretty(input), "json", detailOptions));
      }
      if (!pending) {
        const result = renderToolResult(entry,
          commandPill ? { ...detailOptions, open: true } : detailOptions);
        if (result) body.append(result);
      }
      if (!card && diffNode) body.append(diffNode);
      if (actions.length) body.append(h("div", { class: "row wrap ide-tool-actions" }, ...actions));
    }
    const openByDefault = options.open !== undefined ? Boolean(options.open)
      : Boolean(pending || ok === false);
    return rememberDetails(entry, h("details", {
      class: `ide-entry tool${card ? " card" : ""}${terminalCard ? " terminal" : ""}${commandPill ? " command-pill" : ""}${diffCard ? " diff-card" : ""}${pending ? " pending" : ""}${ok === false && !stopped ? " failed" : ""}${hasDiff ? " has-change" : ""}${interrupted ? " interrupted" : ""}${stopped ? " stopped" : ""}`,
      open: expandedEntries.has(entry) ? expandedEntries.get(entry)
        : openByDefault,
    }, summaryNode, body));
  }

  function userEntryBefore(project, entry) {
    const transcript = (project && project.session && project.session.transcript) || [];
    let index = transcript.indexOf(entry);
    if (index < 0) index = transcript.length;
    for (let i = index - 1; i >= 0; i -= 1) {
      const candidate = transcript[i];
      if (candidate && candidate.role === "user" && String(candidate.text || "").trim()) {
        return { entry: candidate, index: i };
      }
    }
    return null;
  }

  async function retryEntry(project, entry) {
    if (!project) return false;
    if (project.running) {
      Studio.toast("Stop the active run before retrying.", "info");
      return false;
    }
    if (project.sending) {
      Studio.toast("Wait for the current message to finish before retrying.", "info");
      return false;
    }
    const target = userEntryBefore(project, entry);
    let message = "";
    let rewindTo;
    let attachments = [];
    if (target) {
      message = String(target.entry.text || "").trim();
      rewindTo = target.index;
      attachments = Array.isArray(target.entry.attachments) ? target.entry.attachments : [];
    } else if (project.lastPrompt && String(project.lastPrompt).trim()) {
      message = String(project.lastPrompt).trim();
    } else {
      Studio.toast("There is no earlier message to retry.", "info");
      return false;
    }
    if (!message) {
      Studio.toast("That message is empty, so there is nothing to retry.", "info");
      return false;
    }
    return await sendMessage({ project, message, rewindTo, attachments, force: true });
  }

  function hasEarlierUser(project, entry) {
    const transcript = (project.session && project.session.transcript) || [];
    let index = transcript.length - 1;
    while (index >= 0 && transcript[index] !== entry) index -= 1;
    if (index < 0) {
      for (let i = transcript.length - 1; i >= 0; i -= 1) {
        if (transcript[i] && transcript[i].role === "user") return true;
      }
      return false;
    }
    for (let i = index - 1; i >= 0; i -= 1) {
      if (transcript[i] && transcript[i].role === "user") return true;
    }
    return false;
  }

  function renderEntry(project, entry, options = {}) {
    if (!entry || !entry.role) return h("div");
    if (entry.role === "user") {
      const bubble = h("div", { class: "ide-bubble user" });
      if (entry.text) bubble.append(h("div", { class: "ide-message-text", text: entry.text }));
      if (Array.isArray(entry.attachments) && entry.attachments.length) {
        const files = h("div", { class: "ide-attachments" });
        for (const attachment of entry.attachments) {
          if (attachment && attachment.data_url) {
            files.append(h("div", { class: "ide-attachment image", title: attachment.name || "Image" },
              h("img", { src: attachment.data_url, alt: attachment.name || "Attached image",
                loading: "lazy" })));
          } else if (attachment && attachment.name) {
            files.append(h("div", { class: "ide-attachment file", title: attachment.name },
              h("span", { class: "ide-attachment-file" }, icon("file", "small"),
                h("span", { class: "truncate", text: attachment.name }))));
          }
        }
        bubble.append(files);
      }
      const article = h("article", {
        class: `ide-entry user${entry.steering ? " steering" : ""}`,
        oncontextmenu: event => messageMenu(event, project, entry, article, "user"),
      },
      entry.steering ? h("div", { class: "ide-entry-meta" }, Studio.ui.badge("Steered", "accent")) : null,
      bubble,
      h("div", { class: "ide-turn-controls" },
        h("button", { class: "icon-button small", type: "button",
          "aria-label": "Edit and resend this message",
          title: project.running ? "Stop the run before editing a message" : "Edit and resend",
          disabled: Boolean(project.running),
          onclick: () => editMessage(project, entry, article) }, icon("edit", "small")),
        h("button", { class: "icon-button small", type: "button",
          "aria-label": "Copy message as Markdown", title: "Copy as Markdown",
          onclick: () => Studio.copy(entry.text || "", "Message copied as Markdown") },
        icon("copy", "small"))));
      return article;
    }
    if (entry.role === "assistant") {
      const bubble = h("div", { class: "ide-bubble assistant" });
      Studio.markdown.into(bubble, entry.text || "", options.lazy ? { lazy: true } : undefined);
      const hasPreviousUser = options.hasPreviousUser !== undefined
        ? Boolean(options.hasPreviousUser) : hasEarlierUser(project, entry);
      const article = h("article", {
        class: "ide-entry assistant",
        oncontextmenu: event => messageMenu(event, project, entry, article, "assistant"),
      },
      bubble,
      h("div", { class: "ide-turn-controls" },
        h("button", { class: "icon-button small ide-turn-scroll", type: "button",
          "aria-label": "Scroll to User Message", title: "Scroll to User Message",
          disabled: !hasPreviousUser,
          onclick: () => scrollToUserMessageBefore(project, article) },
        icon("arrow-up", "small")),
        h("div", { class: "ide-turn-actions" },
          h("button", { class: "icon-button small", type: "button",
            "aria-label": "Read this reply aloud",
            title: "Read this reply aloud; click any read button again to stop",
            onclick: () => {
              if (!Studio.voice || !Studio.voice.synthesisSupported()) {
                Studio.toast("This browser cannot read replies aloud.", "info");
                return;
              }
              if (Studio.voice.speaking()) {
                Studio.voice.stopSpeaking();
                return;
              }
              Studio.voice.speak(entry.text || "");
            } }, icon("volume", "small")),
          h("button", { class: "icon-button small", type: "button",
            "aria-label": "Copy This Agent Response", title: "Copy reply as Markdown",
            onclick: () => Studio.copy(entry.text || "", "Reply copied as Markdown") },
          icon("copy", "small")),
          h("button", { class: "icon-button small", type: "button",
            "aria-label": "Regenerate Response", title: "Regenerate Response",
            disabled: Boolean(project.running),
            onclick: () => { void retryEntry(project, entry); } },
          icon("refresh", "small")))));
      return article;
    }
    if (entry.role === "tool") return renderToolEntry(entry, Boolean(entry.pending), { ...options, project });
    if (entry.role === "thinking") {
      const block = thinkingBlock(entry.text || "", { seconds: entry.seconds });
      return h("article", { class: "ide-entry thinking" }, block.element);
    }
    if (entry.role === "plan") {
      const list = h("ol", { class: "ide-plan-list" });
      for (const todo of entry.todos || []) {
        list.append(h("li", { class: `plan-step ${todo.status || "pending"}` },
          h("span", { class: "plan-marker", text: todo.status === "done" ? "✓" : todo.status === "active" ? "▸" : "○" }),
          h("span", { text: todo.text })));
      }
      return h("article", { class: "ide-entry plan" },
        h("div", { class: "ide-entry-head" }, h("span", { class: "ide-entry-glyph" }, icon("layout", "small")), h("strong", { text: "Plan" })),
        list);
    }
    if (entry.role === "error") {
      const article = h("article", { class: "ide-entry error" },
        h("div", { class: "row ide-error-row" },
          Studio.ui.callout("danger", h("span", { class: "grow", text: entry.text || "The run failed." })),
          h("button", { class: "icon-button small ide-entry-action", type: "button",
            "aria-label": "Dismiss error", title: "Dismiss error",
            onclick: () => {
              const list = project.session && project.session.transcript;
              if (Array.isArray(list)) {
                const index = list.indexOf(entry);
                if (index >= 0) list.splice(index, 1);
              }
              article.remove();
              transcriptNote(project);
            } }, icon("x", "small"))),
        userEntryBefore(project, entry) || project.lastPrompt ? h("div", { class: "row" },
          Studio.ui.button("Retry Generation", {
            small: true,
            disabled: Boolean(project.running),
            title: project.running ? "Stop the active run before retrying"
              : "Resend the previous message from here",
            onclick: () => { void retryEntry(project, entry); },
          })) : null);
      return article;
    }
    if (entry.role === "notice" && entry.kind === "consolidation") {
      return h("details", { class: "ide-entry notice consolidation" },
        h("summary", { class: "ide-notice-summary" },
          h("span", { class: "ide-chevron" }, icon("chevron-right", "small")),
          h("strong", { text: "Context Compacted" }),
          entry.at ? h("span", { class: "muted tiny", text: format.ago(entry.at) }) : null),
        h("p", { class: "ide-notice-body", text: entry.text || "Older turns were consolidated into a recap." }),
        entry.recap ? h("details", { class: "ide-recap" },
          h("summary", { text: "Working-set recap" }),
          h("pre", { class: "ide-recap-text", text: entry.recap })) : null);
    }
    if (entry.role === "notice" && entry.kind === "auto_continue") {
      const running = Boolean(project.running && project.runId);
      return h("article", { class: "ide-entry notice auto-continue" },
        h("div", { class: "ide-notice-summary" },
          h("strong", { text: "Run continued" }),
          entry.at ? h("span", { class: "muted tiny", text: format.ago(entry.at) }) : null),
        h("p", { class: "ide-notice-body", text: entry.text || "" }),
        h("div", { class: "row wrap ide-notice-actions" },
          running ? Studio.ui.button("Stop after this step", {
            small: true, title: "Stop at the next step boundary",
            onclick: event => {
              event.currentTarget.disabled = true;
              void stopAfterStep(project);
            },
          }) : null,
          running && !project.autonomous ? Studio.ui.button("Switch to autonomous", {
            small: true, title: "Approve confirm-gated tools and roll budgets on progress",
            onclick: () => { void switchRunAutonomous(project); },
          }) : null));
    }
    if (entry.role === "notice" && entry.kind === "budget") {
      return h("article", { class: "ide-entry notice budget" },
        h("div", { class: "ide-notice-summary" },
          h("strong", { text: "Budget reached" }),
          entry.at ? h("span", { class: "muted tiny", text: format.ago(entry.at) }) : null),
        h("p", { class: "ide-notice-body", text: entry.text || "The run paused before finishing." }),
        h("div", { class: "row wrap ide-notice-actions" },
          Studio.ui.button("Continue", {
            small: true, kind: "primary", disabled: Boolean(project.running),
            title: "Continue the task from where it stopped",
            onclick: () => { void continueAfterBudget(project); },
          }),
          Studio.ui.button("Stop after this step", {
            small: true, disabled: !project.running || !project.runId,
            title: project.running ? "Stop at the next step boundary" : "The run is already stopped",
            onclick: event => {
              event.currentTarget.disabled = true;
              void stopAfterStep(project);
            },
          }),
          Studio.ui.button("Switch to autonomous", {
            small: true, disabled: Boolean(project.running),
            title: "Continue without stopping on step or time segments",
            onclick: () => { void continueAfterBudget(project, true); },
          })));
    }
    return h("article", { class: "ide-entry notice muted small", text: entry.text || "" });
  }

  function planDurationText(seconds) {
    if (!Number.isFinite(seconds) || seconds <= 0) return "";
    return format.seconds(seconds).replace(/\s+/g, "");
  }

  function planDurationSeconds(project) {
    if (!project) return 0;
    if (project.running) return runElapsedSeconds(project);
    if (Number(project.runElapsed) > 0) return Number(project.runElapsed);
    const transcript = (project.session && project.session.transcript) || [];
    let total = 0;
    for (const entry of transcript) {
      if (!entry) continue;
      const elapsed = Number(entry.elapsed);
      const seconds = Number(entry.seconds);
      if (Number.isFinite(elapsed) && elapsed > 0) total += elapsed;
      else if (Number.isFinite(seconds) && seconds > 0) total += seconds;
    }
    if (total > 0) return total;
    let first = 0;
    let last = 0;
    for (const entry of transcript) {
      const stamp = Date.parse(entry && entry.at);
      if (!Number.isFinite(stamp)) continue;
      if (!first || stamp < first) first = stamp;
      if (!last || stamp > last) last = stamp;
    }
    return first && last && last > first ? (last - first) / 1000 : 0;
  }

  function planStepList(todos) {
    return h("div", { class: "ide-plan-list" },
      ...todos.slice(0, 50).map(todo => h("div", { class: `plan-step ${todo.status || "pending"}` },
        h("span", { class: "plan-marker",
          text: todo.status === "done" ? "✓" : todo.status === "active" ? "▸" : "○" }),
        h("span", { class: "grow", text: todo.text }))));
  }

  function planPopoverContent(todos) {
    const done = todos.filter(todo => todo.status === "done").length;
    return [
      h("div", { class: "ide-plan-popover-head" },
        h("strong", { text: "Plan" }),
        h("span", { class: "ide-plan-pill ide-plan-steps", title: `${done} of ${todos.length} steps complete` },
          icon("check", "small"), h("span", { text: `${done}/${todos.length}` }))),
      planStepList(todos),
    ];
  }

  function closePlanPopover(project) {
    if (!project || !project.planPopup) return;
    const handle = project.planPopup;
    project.planPopup = null;
    project.planOpen = false;
    try { handle.close(false); } catch (error) { /* already closed */ }
  }

  function togglePlanPopover(project, anchor, todos) {
    if (!project) return;
    if (project.planOpen) {
      closePlanPopover(project);
      return;
    }
    if (!Studio.overlay || typeof Studio.overlay.float !== "function") return;
    const panel = h("div", { class: "popover ide-plan-popover", role: "dialog", "aria-label": "Plan" },
      ...planPopoverContent(todos));
    document.body.append(panel);
    project.planOpen = true;
    anchor.setAttribute("aria-expanded", "true");
    anchor.title = "Hide full plan";
    project.planPopup = Studio.overlay.float(panel, anchor, {
      align: "start", remove: true, toggle: anchor,
      onClose: () => {
        project.planOpen = false;
        project.planPopup = null;
        const button = typeof document.getElementById === "function"
          ? document.getElementById("ide-plan-toggle") : null;
        if (button) {
          button.setAttribute("aria-expanded", "false");
          button.title = "Show full plan";
        }
      },
    });
  }

  function renderPlan(project) {
    if (!isActive(project)) return;
    const root = $("ide-plan");
    if (!root) return;
    closePlanPopover(project);
    const todos = project.plan || [];
    const seconds = planDurationSeconds(project);
    if (!todos.length && !(seconds > 0)) {
      root.classList.add("hidden");
      Studio.clear(root);
      return;
    }
    const done = todos.filter(todo => todo.status === "done").length;
    root.classList.remove("hidden");
    const children = [];
    if (todos.length) {
      children.push(h("span", {
        class: "ide-plan-pill ide-plan-steps",
        title: `${done} of ${todos.length} plan steps complete`,
      }, icon("check", "small"), h("span", { text: `${done}/${todos.length}` })));
    }
    if (seconds > 0) {
      children.push(h("span", { class: "ide-plan-pill ide-plan-duration", title: "Run duration" },
        icon("clock", "small"), h("span", { id: "ide-plan-duration-text", text: planDurationText(seconds) })));
    }
    if (todos.length) {
      children.push(h("button", {
        id: "ide-plan-toggle", class: "icon-button small ide-plan-clipboard", type: "button",
        "aria-label": project.planOpen ? "Hide full plan" : "Show full plan",
        "aria-haspopup": "dialog", "aria-expanded": String(Boolean(project.planOpen)),
        title: project.planOpen ? "Hide full plan" : "Show full plan",
        onclick: event => {
          event.preventDefault();
          event.stopPropagation();
          togglePlanPopover(project, event.currentTarget, todos);
        },
      }, icon("copy", "small")));
    }
    Studio.ui.render(root, ...children);
  }

  /* -- live run feed -------------------------------------------------------- */
  function closeFeed(project) {
    if (project && project.feed) {
      project.feed.close();
      project.feed = null;
    }
    removeLive(project);
  }

  function followRun(project, runId, since) {
    closeFeed(project);
    project.runId = runId;
    project.lastSeq = since || 0;
    project.running = true;
    updateBusy(project);
    renderProjects();
    acquireWakeLock(project);
    project.feed = Studio.subscribe(
      () => `/api/ide/runs/${encodeURIComponent(runId)}/events?since=${project.lastSeq}`,
      event => {
        if (!event || event.seq === undefined || project.runId !== runId) return;
        if (event.seq <= project.lastSeq) return;
        project.lastSeq = event.seq;
        handleEvent(project, event);
      },
      connected => {
        if (!connected && project.running) setStatus(project, "Reconnecting to the run…");
      },
    );
  }

  /* Every running agent tab keeps streaming after the IDE view is left and
     re-entered, not just the tab that happens to be active. */
  function resumeRunningFeeds() {
    for (const view of state.views.values()) {
      if (view.running && view.runId && !view.feed) {
        followRun(view, view.runId, view.lastSeq);
      }
    }
  }

  /* -- 3D Agents ------------------------------------------------------------ */
  function graphModeIds() {
    const stored = Studio.store.get("ide-3d-agents", []);
    return new Set(Array.isArray(stored) ? stored.filter(Boolean) : []);
  }

  function graphModeOn(project) {
    return Boolean(project && project.graph3d);
  }

  function persistGraphMode(project, on) {
    const ids = graphModeIds();
    if (on) ids.add(project.id);
    else ids.delete(project.id);
    Studio.store.set("ide-3d-agents", Array.from(ids).slice(-32));
  }

  function graphFilterButtons() {
    const root = $("ide-3d-filters");
    return root && typeof root.querySelectorAll === "function"
      ? Array.from(root.querySelectorAll("[data-filter]")) : [];
  }

  function updateGraphControls(stats) {
    if (!stats) return;
    const counts = stats.counts || {};
    const edgeCounts = stats.edgeCounts || {};
    const filters = stats.filters || {};
    for (const button of graphFilterButtons()) {
      const group = button.dataset.filter || "";
      const pressed = filters[group] !== false;
      button.setAttribute("aria-pressed", String(pressed));
      const count = typeof button.querySelector === "function"
        ? button.querySelector(".ide-3d-filter-count") : null;
      if (count) {
        const value = group === "synergy" ? (edgeCounts.synergy || 0) : (counts[group] || 0);
        count.textContent = value ? String(value) : "";
      }
    }
  }

  function ensureGraph() {
    if (graphView) return graphView;
    if (!Studio.agentGraph) return null;
    const canvas = $("ide-3d-canvas");
    if (!canvas) return null;
    graphView = Studio.agentGraph.mount(canvas, {
      inspector: $("ide-3d-inspector"),
      status: $("ide-3d-status"),
      count: $("ide-3d-count"),
      phase: $("ide-3d-phase"),
      activity: $("ide-3d-activity"),
      zoomLevel: $("ide-3d-zoom-level"),
      searchInput: $("ide-3d-search"),
      searchCount: $("ide-3d-search-count"),
      resetButton: $("ide-3d-reset"),
      pauseButton: $("ide-3d-pause"),
      orbitButton: $("ide-3d-orbit"),
      followButton: $("ide-3d-follow"),
      viewButton: $("ide-3d-view"),
      zoomInButton: $("ide-3d-zoom-in"),
      zoomOutButton: $("ide-3d-zoom-out"),
      onStats: updateGraphControls,
      onOpen: node => {
        if (!node || !node.path) return;
        const project = activeProject();
        if (project) openFile(node.path, Number(node.line) || 0, project);
      },
    });
    return graphView;
  }

  function graphKey(project) {
    return project ? (project.viewId || project.id) : "";
  }

  function syncGraphPanel(project, options = {}) {
    const toggle = $("ide-3d-toggle");
    const panel = $("ide-3d-graph");
    const agent = $("ide-agent");
    if (!toggle || !panel || !agent) return;
    const active = Boolean(project && isActive(project));
    const on = active && graphModeOn(project);
    agent.classList.toggle("graph-mode", on);
    panel.classList.toggle("hidden", !on);
    toggle.setAttribute("aria-pressed", String(Boolean(project && graphModeOn(project))));
    const label = toggle.querySelector("span");
    if (label) label.textContent = project && graphModeOn(project) ? "3D on" : "3D";
    toggle.title = project && graphModeOn(project)
      ? "3D Agents is on; return to the transcript"
      : "3D Agents: visualize the run as an interactive 3D graph";
    const view = ensureGraph();
    if (!view) return;
    if (project && active) {
      view.setContext({ name: project.name, session: project.session && project.session.title });
      if (graphProjectId !== graphKey(project) || options.rebuild) {
        view.seed({
          name: project.name,
          title: project.session && project.session.title,
          entries: (project.session && project.session.transcript) || [],
          plan: project.plan || [],
          running: project.running,
        });
        graphProjectId = graphKey(project);
      }
    } else {
      graphProjectId = "";
    }
    view.setVisible(on);
  }

  function toggleGraphMode(project = activeProject()) {
    if (!project) {
      Studio.toast("Open a project first.", "info");
      return;
    }
    if (!Studio.agentGraph) {
      Studio.toast("The 3D graph module did not load; reload Studio and try again.", "error");
      return;
    }
    const on = !graphModeOn(project);
    const current = activeProject();
    const isCurrent = Boolean(current && current.id === project.id);
    project.graph3d = on;
    persistGraphMode(project, on);
    if (!isCurrent) {
      Studio.toast(on
        ? `3D Agents enabled for ${project.name || projectName(project.id)}; open it to watch the run.`
        : `3D Agents disabled for ${project.name || projectName(project.id)}.`, "info");
      return;
    }
    syncGraphPanel(project);
    if (on) {
      Studio.toast("3D Agents on: ask a question to watch the run as a live graph.", "info");
      setTimeout(() => {
        const canvas = $("ide-3d-canvas");
        if (canvas && project === activeProject()) canvas.focus({ preventScroll: true });
      }, 0);
    } else {
      Studio.toast("3D Agents off: the transcript is back.", "info");
      setTimeout(() => {
        const input = $("ide-message");
        if (input && project === activeProject()) input.focus();
      }, 0);
    }
  }

  function showLive(project) {
    if (!isActive(project)) return;
    const text = project.liveText || "";
    const reasoning = project.liveReasoning || "";
    detachLive(project);
    const thinking = thinkingBlock("", { live: true,
      parallel: liveSwarmAgents(project).length > 1 });
    const preview = h("div", { class: "muted small" });
    const output = h("div", { class: "ide-live-preview hidden" }, preview);
    /* The live thought is a normal inline transcript block: no author row and
       no full-height takeover, so the transcript scrolls naturally while the
       thought and answer stream in place. */
    const node = h("article", { class: "ide-entry thinking live thinking-live", dataset: { live: "thinking" } },
      thinking.element,
      output);
    project.live = { kind: "thinking", node, preview, output, thinking,
      status: thinking.summary, timer: null, thinkingTimer: null, thinkingStarted: 0,
      hasText: Boolean(text.trim()), thinkingFinished: false, mode: "",
      jsonFinal: false, jsonPlan: false, jsonScanned: 0, previewText: "" };
    const root = $("ide-transcript");
    const empty = root.querySelector(".empty");
    if (empty) { root.replaceChildren(); root.__entryCount = 0; root.__hasUser = false; }
    setThreadEmptyState(false);
    root.append(node);
    project.liveText = text;
    project.liveReasoning = reasoning;
    if (reasoning) {
      thinking.update(reasoning);
      thinking.summary.textContent = "Thinking";
    }
    if (text) {
      output.classList.remove("hidden");
      scheduleLivePreview(project);
    }
    scrollTranscript(project);
  }

  function detachLive(project) {
    if (project && project.live && project.live.timer) clearTimeout(project.live.timer);
    if (project && project.live && project.live.thinkingTimer) clearTimeout(project.live.thinkingTimer);
    if (project && project.live && project.live.node && typeof project.live.node.remove === "function") {
      project.live.node.remove();
    }
    if (project) project.live = null;
  }

  function removeLive(project) {
    detachLive(project);
    if (project) {
      project.liveText = "";
      project.liveReasoning = "";
    }
  }

  /* Streaming text arrives many times per second; render Markdown at most
     every 120 ms and keep the raw tail while the model is writing JSON. */
  function scrollLive(project) {
    const box = project.live && project.live.preview && project.live.preview.parentElement;
    if (box) box.scrollTop = box.scrollHeight;
  }

  function scheduleLivePreview(project) {
    const live = project.live;
    if (!isActive(project) || !live) return;
    live.output.classList.remove("hidden");
    if (live.hasText && !live.thinkingFinished) {
      live.thinkingFinished = true;
      finishThinking(project);
    }
    if (live.mode !== "json" && live.mode !== "markdown") {
      const trimmed = project.liveText.trimStart();
      if (trimmed.startsWith("{") || trimmed.startsWith("```json")) live.mode = "json";
      else if (trimmed && !"```json".startsWith(trimmed.slice(0, 7))) live.mode = "markdown";
    }
    if (live.mode === "json") {
      clearTimeout(live.timer);
      /* Tool-call JSON streams for seconds; remember which top-level key has
         appeared and scan only the new tail instead of running both regexes
         over the whole accumulated text on every delta. */
      if (!live.jsonFinal) {
        const text = project.liveText;
        const scanFrom = Math.max(0, live.jsonScanned - 16);
        const slice = text.slice(scanFrom);
        if (/"final"\s*:/.test(slice)) live.jsonFinal = true;
        if (/"plan"\s*:/.test(slice)) live.jsonPlan = true;
        let end = text.length;
        while (end > 0 && isWhitespaceAt(text, end - 1)) end -= 1;
        let pendingStart = -1;
        if (text.endsWith("\"final\"", end)) pendingStart = end - 7;
        else if (text.endsWith("\"plan\"", end)) pendingStart = end - 6;
        live.jsonScanned = pendingStart >= 0 ? pendingStart + 1 : text.length;
      }
      const kind = live.jsonFinal ? "writing the answer"
        : live.jsonPlan ? "updating the plan" : "preparing a tool call";
      if (live.previewText !== kind) {
        live.previewText = kind;
        Studio.markdown.reset(live.preview);
        live.preview.classList.remove("markdown");
        live.preview.textContent = kind === "writing the answer"
          ? "Writing the answer…"
          : kind === "updating the plan" ? "Updating the plan…" : "Preparing a tool call…";
        scrollLive(project);
      }
      return;
    }
    clearTimeout(live.timer);
    live.timer = setTimeout(() => {
      if (!project.live || !isActive(project)) return;
      const visible = project.liveText.slice(-20000);
      /* Past the preview window the prefix changes on every tick, so the
         append-only block cache no longer applies. */
      if (project.liveText.length > 20000) Studio.markdown.reset(project.live.preview);
      Studio.markdown.stream(project.live.preview, visible);
      scrollLive(project);
      scrollTranscript(project);
    }, 120);
  }

  function findPendingToolEntry(project, callId) {
    const transcript = (project.session && project.session.transcript) || [];
    for (let index = transcript.length - 1; index >= 0; index -= 1) {
      const item = transcript[index];
      if (item && item.role === "tool" && item.call === callId && item.pending) return item;
    }
    return null;
  }

  function swarmAgentState(project, event) {
    const pending = project.pendingTools.get(event.swarm);
    const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
    if (!entry) return null;
    if (!Array.isArray(entry.swarmAgents)) entry.swarmAgents = [];
    let agent = entry.swarmAgents.find(item => item.agent === event.agent);
    if (!agent) {
      agent = { agent: event.agent, label: event.label || event.agent, task: event.task || "",
        lead: event.lead || "" };
      entry.swarmAgents.push(agent);
    }
    if (event.lead) agent.lead = event.lead;
    return { entry, agent };
  }

  function refreshSwarmCard(project, swarm, immediate) {
    const pending = project.pendingTools.get(swarm);
    if (!pending || !pending.card || !isActive(project)) return;
    const paint = () => {
      if (!pending.card || !pending.card.isConnected) return;
      // Replacing the card would otherwise reset a member's expanded output to
      // the top and steal focus from its summary while the swarm is running.
      const focused = document.activeElement && pending.card.contains(document.activeElement)
        ? document.activeElement.closest("[data-agent]") : null;
      const focusedId = focused ? focused.dataset.agent : "";
      const scroll = new Map();
      for (const pre of pending.card.querySelectorAll(".ide-live-output")) {
        const owner = pre.closest("[data-agent]");
        if (owner && pre.scrollTop) scroll.set(owner.dataset.agent, pre.scrollTop);
      }
      const next = renderToolEntry(pending.entry, true);
      pending.card.replaceWith(next);
      pending.card = next;
      for (const card of next.querySelectorAll("[data-agent]")) {
        const top = scroll.get(card.dataset.agent);
        if (top) {
          const pre = card.querySelector(".ide-live-output");
          if (pre) pre.scrollTop = top;
        }
        if (focusedId && card.dataset.agent === focusedId) {
          const summary = card.querySelector("summary");
          if (summary) summary.focus({ preventScroll: true });
        }
      }
      scrollTranscript(project);
    };
    if (immediate) {
      clearTimeout(project.swarmTimers.get(swarm));
      project.swarmTimers.delete(swarm);
      paint();
      return;
    }
    if (project.swarmTimers.has(swarm)) return;
    project.swarmTimers.set(swarm, setTimeout(() => {
      project.swarmTimers.delete(swarm);
      paint();
    }, 100));
  }

  function appendTail(text, chunk, limit) {
    const addition = chunk === undefined || chunk === null ? "" : String(chunk);
    if (!addition) return text || "";
    const base = text || "";
    if (base.length + addition.length <= limit) return base + addition;
    return (base + addition).slice(-limit);
  }

  function handleEvent(project, event) {
    if (graphView && project && graphKey(project) === graphProjectId) graphView.push(event);
    switch (event.type) {
      case "run_started":
        project.running = true;
        for (const timer of project.swarmTimers.values()) clearTimeout(timer);
        project.swarmTimers.clear();
        project.usage = { prompt_tokens: 0, completion_tokens: 0 };
        project.runBudget = {
          iteration: 0, limit: Number(event.max_steps) || 0,
          extensions: 0, autoContinues: 0,
          autonomous: Boolean(event.autonomous),
          autoContinue: Boolean(event.auto_continue),
          stopRequested: false,
        };
        project.runTool = null;
        project.runElapsed = 0;
        project.runElapsedAt = performance.now();
        if (event.budget) {
          if (!project.preview) project.preview = {};
          project.preview.budget = event.budget;
          project.budgetLocked = true;
        }
        updateBusy(project);
        updateUsageBadge(project);
        updateBudgetMeter(project);
        renderProjects();
        setStatus(project, `Working with ${event.model || "the selected model"} (${event.mode || modeFor(project)}).`);
        break;
      case "user_message": {
        const text = String(event.message || "");
        if (!text) break;
        const index = project.queue.findIndex(item => item.steering && item.message === text);
        if (index >= 0) project.queue.splice(index, 1);
        appendEntry(project, { role: "user", text, steering: true });
        renderQueue(project);
        scrollTranscript(project);
        break;
      }
      case "assistant_start":
        project.liveText = "";
        project.liveReasoning = "";
        project.runTool = null;
        showLive(project);
        renderRunStrip(project);
        break;
      case "assistant_delta":
        if (isActive(project)) {
          if (!project.live) showLive(project);
          project.liveText = appendTail(project.liveText, event.text, 40000);
          if (project.live) {
            if (!project.live.hasText && /\S/.test(String(event.text || ""))) {
              project.live.hasText = true;
            }
            project.live.output.classList.remove("hidden");
            scheduleLivePreview(project);
          }
        } else {
          project.liveText = appendTail(project.liveText, event.text, 40000);
        }
        break;
      case "reasoning_delta":
        if (isActive(project)) {
          if (!project.live) showLive(project);
          project.liveReasoning = appendTail(project.liveReasoning, event.text, THINKING_LIVE_CHARS);
          if (project.live) {
            if (!project.live.thinkingStarted) project.live.thinkingStarted = performance.now();
            project.live.status.textContent = "Thinking";
            project.live.thinking.summary.textContent = "Thinking";
            scheduleThinkingPreview(project);
          }
        } else {
          project.liveReasoning = appendTail(project.liveReasoning, event.text, THINKING_LIVE_CHARS);
        }
        break;
      case "assistant_end": {
        if (event.usage) {
          const usage = project.usage || { prompt_tokens: 0, completion_tokens: 0 };
          usage.prompt_tokens = (Number(usage.prompt_tokens) || 0) + (Number(event.usage.prompt_tokens) || 0);
          usage.completion_tokens = (Number(usage.completion_tokens) || 0) + (Number(event.usage.completion_tokens) || 0);
          project.usage = usage;
          updateUsageBadge(project);
        }
        const liveReasoning = cleanReasoning(project.liveReasoning || "").trim();
        const eventReasoning = cleanReasoning(
          event.reasoning !== undefined ? event.reasoning : "").trim();
        /* The live stream is the complete transcript; the final event carries
           only the backend's bounded tail.  Keep the longer text so expanding
           the collapsed thought after the answer still shows everything. */
        const reasoning = liveReasoning.length > eventReasoning.length
          ? liveReasoning : eventReasoning;
        const thoughtSeconds = project.live && project.live.thinkingStarted
          ? Math.round(((performance.now() - project.live.thinkingStarted) / 1000) * 10) / 10 : 0;
        if (reasoning && !event.empty && !event.retrying) {
          appendEntry(project, { role: "thinking", text: reasoning.slice(-THINKING_LIVE_CHARS),
            seconds: thoughtSeconds });
        }
        removeLive(project);
        scrollTranscript(project);
        break;
      }
      case "tool_call": {
        const entry = { role: "tool", tool: event.tool, input: event.input, call: event.call,
          pending: true, started: Date.now(), at: new Date().toISOString() };
        if (event.tool === "agent.swarm") entry.swarmAgents = [];
        if (!project.session) project.session = { id: "", title: "", transcript: [], changes: {} };
        if (!project.session.transcript) project.session.transcript = [];
        project.session.transcript.push(entry);
        if (isActive(project)) {
          const card = renderToolEntry(entry, true);
          const root = $("ide-transcript");
          const empty = root.querySelector(".empty");
          if (empty) { root.replaceChildren(); root.__entryCount = 0; root.__hasUser = false; }
          root.append(card);
          if (typeof root.__entryCount === "number") root.__entryCount += 1;
          else root.__entryCount = shownEntries(root);
          scrollTranscript(project);
          project.pendingTools.set(event.call, { card, entry });
        }
        if (event.tool === "agent.swarm") syncParallelThinking(project);
        const detail = event.input && typeof event.input === "object"
          ? event.input.path || event.input.command || event.input.query || event.input.name || "" : "";
        project.runTool = { call: event.call, label: toolLabel(event.tool),
          detail, started: Date.now() };
        setStatus(project, `${toolLabel(event.tool)}${detail ? ` · ${oneLine(detail, 60)}` : ""}…`);
        renderRunStrip(project);
        break;
      }
      case "tool_output": {
        const pending = project.pendingTools.get(event.call);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.call);
        if (entry) {
          entry.liveOutput = appendTail(entry.liveOutput, event.text, 24000);
          if (pending && pending.card) paintToolLiveOutput(pending.card, entry);
        }
        if (isActive(project)) scrollTranscript(project);
        break;
      }
      case "tool_preview": {
        const pending = project.pendingTools.get(event.call);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.call);
        if (!entry) break;
        entry.change = {
          path: String(event.path || ""),
          existed: event.existed !== false,
          added: Number(event.added) || 0,
          removed: Number(event.removed) || 0,
          diff: typeof event.diff === "string" ? event.diff : "",
          truncated: Boolean(event.truncated),
          line: Number(event.line) || 0,
          deleted: false,
          tracked: true,
          preview: true,
        };
        if (pending && pending.card && isActive(project) && pending.card.isConnected) {
          const next = renderToolEntry(entry, true);
          pending.card.replaceWith(next);
          pending.card = next;
          scrollTranscript(project);
        }
        break;
      }
      case "tool_stop": {
        const pending = project.pendingTools.get(event.call);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.call);
        if (!entry) break;
        entry.stopping = true;
        if (pending && pending.card && isActive(project) && pending.card.isConnected) {
          const next = renderToolEntry(entry, true);
          pending.card.replaceWith(next);
          pending.card = next;
          scrollTranscript(project);
        }
        break;
      }
      case "tool_result": {
        const pending = project.pendingTools.get(event.call);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.call);
        const target = entry || { role: "tool", tool: event.tool, input: {} };
        target.output = event.output;
        target.ok = event.ok;
        if (event.change) target.change = event.change;
        else if (!target.change || !target.change.diff) target.change = event.change;
        if (event.preview) target.preview = event.preview;
        target.pending = false;
        target.stopped = Boolean(event.stopped
          || (event.output && typeof event.output === "object" && event.output.stopped));
        delete target.stopping;
        if (event.attempts !== undefined) {
          target.attempts = Math.max(1, Number(event.attempts) || 1);
        }
        if (event.elapsed !== undefined) {
          target.elapsed = Number(event.elapsed) || 0;
        } else if (target.started) {
          target.elapsed = (Date.now() - target.started) / 1000;
        }
        delete target.started;
        if (event.tool === "agent.swarm" && event.output
          && Array.isArray(event.output.agents)) {
          // The final card can be shorter than the live board (the server shrinks
          // the largest fields first).  Merge by id so a truncated final list
          // never drops agents the stream already showed.
          const merged = Array.isArray(target.swarmAgents) ? target.swarmAgents.slice() : [];
          for (const agent of event.output.agents) {
            const id = agent.id || agent.agent;
            const existing = merged.find(item => (item.agent || item.id) === id);
            const next = { ...agent, agent: id,
              status: agent.ok === false ? "failed" : "done", text: "" };
            if (existing) Object.assign(existing, next);
            else merged.push(next);
          }
          target.swarmAgents = merged;
          target.swarmMeta = {
            ...(target.swarmMeta || {}),
            strategy: event.output.strategy,
            rounds: event.output.rounds,
            round: event.output.round,
            phase: "synthesis", finished: true,
            final: event.output.output || event.output.text || "",
            summary: event.output.summary || "",
            messageCount: event.output.messages || 0,
            reviewCount: event.output.review_count
              ?? (Array.isArray(event.output.reviews) ? event.output.reviews.length : 0),
            memoryCount: event.output.blackboard || 0,
            criteria: event.output.success_criteria || [],
            gaps: event.output.gaps || [],
            unmetCriteria: event.output.unmet_criteria || [],
            ok: event.output.ok !== false,
            status: event.output.ok === false ? "failed" : "completed",
            timedOut: Boolean(event.output.timed_out)
              || Boolean((target.swarmMeta || {}).timedOut),
            assembled: Boolean(event.output.assembled),
            error: event.output.error || "",
          };
          if (Array.isArray(event.output.reviews)) target.swarmReviews = event.output.reviews;
          target.swarmChanged = event.output.changed_files || [];
          if (Array.isArray(event.output.verification)) {
            target.swarmVerification = event.output.verification;
          }
          target.swarmEditPlan = event.output.edit_plan || target.swarmEditPlan || [];
          applySwarmMission(target, event.output);
        }
        clearTimeout(project.swarmTimers.get(event.call));
        project.swarmTimers.delete(event.call);
        if (pending) {
          project.pendingTools.delete(event.call);
          if (isActive(project) && pending.card) {
            const wasOpen = typeof pending.card.open === "boolean" ? pending.card.open : undefined;
            const next = renderToolEntry(target, false,
              wasOpen === undefined ? {} : { open: wasOpen });
            pending.card.replaceWith(next);
            scrollTranscript(project);
          }
        } else if (!entry && isActive(project)) {
          appendEntry(project, { ...target, at: new Date().toISOString() });
        }
        if (entry) void followAgentToolResult(project, target, event);
        if (project.runTool && project.runTool.call === event.call) {
          project.runTool = null;
          renderRunStrip(project);
        }
        break;
      }
      case "step_budget":
        project.runBudget = {
          ...(project.runBudget || {}),
          iteration: Number(event.iteration) || 0,
          limit: Number(event.limit) || 0,
          extensions: Number(event.extensions) || 0,
          autoContinues: Number(event.auto_continues) || 0,
          autonomous: Boolean(event.autonomous),
          autoContinue: Boolean(event.auto_continue),
          exhausted: Boolean(event.exhausted),
        };
        if (event.elapsed !== undefined) {
          project.runElapsed = Number(event.elapsed) || 0;
          project.runElapsedAt = performance.now();
        }
        renderRunStrip(project);
        break;
      case "plan":
        project.plan = event.plan || [];
        if (project.session) project.session.plan = project.plan;
        renderPlan(project);
        break;
      case "context_consolidated":
        if (project.preview && project.preview.budget
          && event.after_tokens !== undefined) {
          const budget = project.preview.budget;
          budget.used_tokens = Math.max(0, Number(event.after_tokens) || 0);
          budget.percent = budget.context_window
            ? Math.round(budget.used_tokens * 1000 / budget.context_window) / 10 : 0;
          budget.remaining_tokens = Math.max(0, budget.context_window - budget.used_tokens);
          // The consolidation count covers the messages, not the composer draft;
          // typing must add the whole new draft, not subtract a stale one.
          budget.draft = { chars: 0, tokens: 0 };
          updateBudgetMeter(project);
        }
        setStatus(project, event.message || "Consolidated older turns to free context.");
        appendEntry(project, { role: "notice", kind: "consolidation",
          text: event.message || "Consolidated older turns to free context.",
          recap: typeof event.recap === "string" ? event.recap : "" });
        if (!project.running) refreshContextPreview(project);
        break;
      case "budget": {
        if (event.used_tokens === undefined) break;
        if (!project.preview) project.preview = {};
        const base = project.preview.budget || {};
        const used = Math.max(0, Number(event.used_tokens) || 0);
        const window = Number(event.context_window || base.context_window) || 0;
        project.preview.budget = {
          ...base, unit: event.unit || base.unit || "tokens",
          used_tokens: used, context_window: window,
          percent: event.percent !== undefined ? event.percent
            : (window ? Math.round(used * 1000 / window) / 10 : 0),
          remaining_tokens: event.remaining_tokens !== undefined
            ? Math.max(0, Number(event.remaining_tokens) || 0) : Math.max(0, window - used),
          // Measured from the request being sent, which does not contain the
          // composer draft; a later keystroke adds the whole live draft.
          draft: { chars: 0, tokens: 0 },
        };
        project.budgetLocked = true;
        updateBudgetMeter(project);
        updateContextSummary(project);
        renderRunStrip(project);
        break;
      }
      case "swarm_start": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          entry.swarmMeta = {
            strategy: event.strategy || "auto", leader: event.leader || "",
            rounds: event.requested_rounds || 0, round: 0, phase: "planning",
            leaderNote: "The leader is planning the team.",
          };
          if (Array.isArray(event.agents) && event.agents.length) {
            entry.swarmAgents = event.agents.map(agent => ({
              agent: agent.id || agent.agent, label: agent.label, role: agent.role,
              task: agent.task, status: "queued",
            }));
          } else if (!entry.swarmAgents) {
            entry.swarmAgents = [];
          }
        }
        refreshSwarmCard(project, event.swarm, true);
        setStatus(project, event.message || "The leader is planning a swarm.");
        break;
      }
      case "swarm_plan": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          entry.swarmAgents = (event.agents || []).map(agent => ({
            agent: agent.id || agent.agent, label: agent.label, role: agent.role,
            task: agent.task, tools: agent.tools, writes: agent.writes,
            lead: agent.lead || "",
            status: agent.status || "queued", score: agent.score, version: agent.version,
            plan: Array.isArray(agent.plan) ? agent.plan : [],
            depends_on: Array.isArray(agent.depends_on) ? agent.depends_on : [],
          }));
          entry.swarmMeta = {
            ...(entry.swarmMeta || {}),
            strategy: event.strategy, rounds: event.rounds || 0,
            leaderNote: event.notes || (entry.swarmMeta && entry.swarmMeta.leaderNote),
            criteria: Array.isArray(event.success_criteria) ? event.success_criteria : [],
            phase: "work",
          };
          entry.swarmEditPlan = Array.isArray(event.edit_plan) ? event.edit_plan : [];
          applySwarmMission(entry, event);
        }
        refreshSwarmCard(project, event.swarm, true);
        setStatus(project, event.message || "Swarm plan ready.");
        syncParallelThinking(project);
        break;
      }
      case "swarm_mission": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          applySwarmMission(entry, event);
        }
        refreshSwarmCard(project, event.swarm, false);
        break;
      }
      case "swarm_verify": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          if (!Array.isArray(entry.swarmVerification)) entry.swarmVerification = [];
          entry.swarmVerification.push({ command: event.command, kind: event.check_kind,
            ok: event.ok !== false, output: event.output || "" });
          if (entry.swarmVerification.length > 12) entry.swarmVerification.shift();
          entry.swarmMeta = { ...(entry.swarmMeta || {}), phase: "verify",
            leaderNote: event.message || (entry.swarmMeta || {}).leaderNote };
        }
        refreshSwarmCard(project, event.swarm, true);
        if (event.message) setStatus(project, event.message);
        break;
      }
      case "swarm_conflict": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          if (!Array.isArray(entry.swarmConflicts)) entry.swarmConflicts = [];
          entry.swarmConflicts.push({ path: event.path, first: event.first,
            second: event.second });
        }
        refreshSwarmCard(project, event.swarm, true);
        if (event.message) setStatus(project, event.message);
        break;
      }
      case "swarm_leader": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          entry.swarmMeta = {
            ...(entry.swarmMeta || {}), phase: event.phase || (entry.swarmMeta || {}).phase,
            leaderNote: event.text || event.message || (entry.swarmMeta || {}).leaderNote,
            gaps: Array.isArray(event.gaps) ? event.gaps : (entry.swarmMeta || {}).gaps,
          };
        }
        refreshSwarmCard(project, event.swarm, false);
        if (event.message) setStatus(project, event.message);
        break;
      }
      case "swarm_round": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          entry.swarmMeta = {
            ...(entry.swarmMeta || {}), round: event.round || 0,
            phase: event.phase || "work",
          };
        }
        refreshSwarmCard(project, event.swarm, true);
        if (event.message) setStatus(project, event.message);
        break;
      }
      case "swarm_agent_start": {
        const state = swarmAgentState(project, event);
        if (state) {
          state.agent.label = event.label || state.agent.label;
          state.agent.role = event.role || state.agent.role;
          state.agent.task = event.task || state.agent.task;
          state.agent.lead = event.lead || state.agent.lead;
          state.agent.version = event.version || state.agent.version;
          state.agent.started = state.agent.started || Date.now();
          state.agent.status = event.phase === "review" ? "reviewing"
            : event.phase === "revise" ? "revising" : "running";
          state.agent.note = event.message || "";
          if (event.phase) {
            state.entry.swarmMeta = { ...(state.entry.swarmMeta || {}), phase: event.phase, round: event.round || 0 };
          }
          refreshSwarmCard(project, event.swarm, false);
          setStatus(project, `${state.agent.label} is ${swarmAgentStatusLabel(state.agent.status).toLowerCase()}…`);
        }
        syncParallelThinking(project);
        break;
      }
      case "swarm_agent_step": {
        const state = swarmAgentState(project, event);
        if (state) {
          state.agent.status = event.phase === "review" ? "reviewing"
            : event.phase === "revise" ? "revising" : "thinking";
          state.agent.note = event.message || state.agent.note;
          refreshSwarmCard(project, event.swarm, false);
        }
        break;
      }
      case "swarm_agent_status": {
        const state = swarmAgentState(project, event);
        if (state) {
          state.agent.status = event.phase === "review" ? "reviewing"
            : event.phase === "revise" ? "revising" : "thinking";
          state.agent.note = event.message || "";
          refreshSwarmCard(project, event.swarm, false);
        }
        break;
      }
      case "swarm_agent_plan": {
        const state = swarmAgentState(project, event);
        if (state) {
          if (Array.isArray(event.plan)) state.agent.plan = event.plan;
          state.agent.planVersion = event.version;
          state.agent.note = event.message || state.agent.note;
          refreshSwarmCard(project, event.swarm, true);
          setStatus(project, event.message || "A member updated its plan.");
        }
        break;
      }
      case "swarm_agent_delta": {
        const state = swarmAgentState(project, event);
        if (state) {
          state.agent.status = event.phase === "review" ? "reviewing"
            : event.phase === "revise" ? "revising" : "writing";
          state.agent.text = `${state.agent.text || ""}${event.text || ""}`.slice(-8000);
          refreshSwarmCard(project, event.swarm, false);
        }
        break;
      }
      case "swarm_agent_reasoning": {
        const state = swarmAgentState(project, event);
        if (state) {
          state.agent.status = "thinking";
          state.agent.reasoning = appendTail(state.agent.reasoning, event.text, 24000);
          const pending = project.pendingTools.get(event.swarm);
          const target = pending && pending.card
            ? [...pending.card.querySelectorAll("[data-agent-reasoning]")]
              .find(element => element.dataset.agentReasoning === (event.agent || ""))
            : null;
          if (target) {
            const text = cleanReasoning(state.agent.reasoning);
            target.textContent = text.length > SWARM_LIVE_CHARS
              ? `…${text.slice(-SWARM_LIVE_CHARS)}` : text;
            target.classList.toggle("empty", !text);
            scrollTranscript(project);
          } else {
            refreshSwarmCard(project, event.swarm, true);
          }
          syncParallelThinking(project);
        }
        break;
      }
      case "swarm_agent_tool": {
        const state = swarmAgentState(project, event);
        if (state) {
          state.agent.status = event.phase === "review" ? "reviewing"
            : event.phase === "revise" ? "revising" : "tool";
          state.agent.lastTool = event.tool || "";
          state.agent.note = event.message || "";
          if (Number(event.attempts) > 1) {
            state.agent.toolRetries = (Number(state.agent.toolRetries) || 0) + 1;
          }
          refreshSwarmCard(project, event.swarm, false);
          setStatus(project, `${state.agent.label} is using ${toolLabel(event.tool)}…`);
        }
        break;
      }
      case "swarm_message": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          if (!Array.isArray(entry.swarmMessages)) entry.swarmMessages = [];
          entry.swarmMessages.push({
            from: event.from || "agent", to: event.to || "leader",
            kind: event.message_kind || "message", text: event.text || "",
          });
          if (entry.swarmMessages.length > 24) entry.swarmMessages.splice(0, entry.swarmMessages.length - 24);
        }
        refreshSwarmCard(project, event.swarm, true);
        setStatus(project, event.message || "Swarm agents exchanged a message.");
        break;
      }
      case "swarm_memory": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          if (!Array.isArray(entry.swarmMemory)) entry.swarmMemory = [];
          if (event.action === "delete") {
            entry.swarmMemory = entry.swarmMemory.filter(item => item.key !== event.key);
          } else if (event.key) {
            const known = entry.swarmMemory.find(item => item.key === event.key);
            if (known) {
              known.version = event.version;
              known.author = event.agent || known.author;
            } else {
              entry.swarmMemory.push({ key: event.key, author: event.agent, version: event.version });
            }
          }
          if (entry.swarmMemory.length > 30) entry.swarmMemory.splice(0, entry.swarmMemory.length - 30);
        }
        refreshSwarmCard(project, event.swarm, false);
        setStatus(project, event.message || "Swarm memory updated.");
        break;
      }
      case "swarm_review": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          if (!Array.isArray(entry.swarmReviews)) entry.swarmReviews = [];
          entry.swarmReviews.push({
            reviewer: event.reviewer, target: event.target, score: event.score,
            issues: event.issues || [], round: event.round,
          });
          if (entry.swarmReviews.length > 16) entry.swarmReviews.splice(0, entry.swarmReviews.length - 16);
        }
        refreshSwarmCard(project, event.swarm, false);
        setStatus(project, event.message || "A peer review was recorded.");
        break;
      }
      case "swarm_agent_end": {
        const state = swarmAgentState(project, event);
        if (state) {
          state.agent.status = event.status || (event.ok ? "done" : "failed");
          state.agent.lead = event.lead || state.agent.lead;
          if (event.output) state.agent.output = event.output;
          if (event.summary) state.agent.note = event.summary;
          state.agent.error = event.error || "";
          state.agent.elapsed = event.elapsed;
          state.agent.score = event.score !== undefined ? event.score : state.agent.score;
          state.agent.version = event.version || state.agent.version;
          state.agent.steps = event.steps || state.agent.steps;
          if (event.tool_calls !== undefined) state.agent.tool_calls = event.tool_calls;
          if (event.tool_failures !== undefined) state.agent.tool_failures = event.tool_failures;
          if (event.tool_retries !== undefined) state.agent.tool_retries = event.tool_retries;
          if (Array.isArray(event.plan)) state.agent.plan = event.plan;
          if (Array.isArray(event.depends_on)) state.agent.depends_on = event.depends_on;
          state.agent.text = "";
          if (event.phase) {
            state.entry.swarmMeta = { ...(state.entry.swarmMeta || {}), phase: event.phase, round: event.round || 0 };
          }
          refreshSwarmCard(project, event.swarm, false);
          setStatus(project, event.message || `${state.agent.label} finished.`);
        }
        syncParallelThinking(project);
        break;
      }
      case "swarm_end": {
        const pending = project.pendingTools.get(event.swarm);
        const entry = pending ? pending.entry : findPendingToolEntry(project, event.swarm);
        if (entry) {
          if (Array.isArray(event.agents) && event.agents.length) {
            entry.swarmAgents = event.agents.map(agent => ({
              ...agent, agent: agent.id || agent.agent, status: agent.status,
            }));
          }
          entry.swarmMeta = {
            ...(entry.swarmMeta || {}), finished: true, final: event.output || "",
            phase: "synthesis", summary: event.summary || "",
            ok: event.ok !== false,
            status: event.status || (event.ok === false ? "failed" : "completed"),
            timedOut: Boolean(event.timed_out) || Boolean((entry.swarmMeta || {}).timedOut),
            assembled: Boolean(event.assembled) || Boolean((entry.swarmMeta || {}).assembled),
            error: event.error || "",
            strategy: entry.swarmMeta && entry.swarmMeta.strategy,
            messageCount: event.messages ?? (entry.swarmMeta || {}).messageCount,
            reviewCount: event.reviews ?? (entry.swarmMeta || {}).reviewCount,
            memoryCount: event.blackboard ?? (entry.swarmMeta || {}).memoryCount,
            criteria: Array.isArray(event.success_criteria)
              ? event.success_criteria : (entry.swarmMeta || {}).criteria,
            unmetCriteria: Array.isArray(event.unmet_criteria)
              ? event.unmet_criteria : (entry.swarmMeta || {}).unmetCriteria,
          };
          if (Array.isArray(event.changed_files)) entry.swarmChanged = event.changed_files;
          if (Array.isArray(event.verification)) entry.swarmVerification = event.verification;
          if (Array.isArray(event.conflicts)) entry.swarmConflicts = event.conflicts;
          applySwarmMission(entry, event);
        }
        refreshSwarmCard(project, event.swarm, true);
        if (event.message) setStatus(project, event.message);
        syncParallelThinking(project);
        break;
      }
      case "file_changed":
        refreshTreeSoon(project, event.path || "");
        if (event.path === project.activePath) refreshContextPreview(project);
        void applyAgentFileChange(project, event);
        break;
      case "permission_request":
        openPermissionRequest(project, event);
        break;
      case "permission_resolved":
      case "elicitation_resolved":
        /* A replayed log can re-open a request that was already answered;
           the resolution event closes the matching dialog without a post. */
        resolveAgentDialog(project, event.request_id);
        break;
      case "elicitation_request":
        openElicitation(project, event);
        break;
      case "log":
        if (event.message) setStatus(project, event.message);
        break;
      case "run_completed":
      case "run_failed":
      case "run_cancelled":
        finishRun(project, event);
        break;
      default:
        break;
    }
  }

  function openPermissionRequest(project, event) {
    const runId = project.runId;
    if (!runId) return;
    const key = String(event.request_id || "");
    let entry = project.agentDialogs instanceof Map ? project.agentDialogs.get(key) : null;
    if (!entry) {
      entry = { resolved: false, view: null, kind: "permission" };
      if (!(project.agentDialogs instanceof Map)) project.agentDialogs = new Map();
      project.agentDialogs.set(key, entry);
    }
    entry.kind = "permission";
    const view = Studio.overlay.modal({
      key: `ide-permission:${event.request_id}`,
      title: "Tool permission",
      subtitle: event.reason || "The agent needs approval for this tool call.",
      content: [
        h("p", { class: "muted small", text: `Tool: ${event.tool || "tool"}` }),
        h("pre", { class: "code", text: JSON.stringify(event.input || {}, null, 2) }),
      ],
      onClose: value => {
        if (project.agentDialogs instanceof Map
          && project.agentDialogs.get(key) === entry) project.agentDialogs.delete(key);
        if (entry.resolved) return;
        // The run may have finished while the dialog was open; a late answer
        // would only produce a not-found toast.
        if (!project.running || project.runId !== runId) return;
        const decision = value === "allow" || value === "allow_thread" ? value : "deny";
        void api(`/api/ide/runs/${runId}/permission`, {
          method: "POST", body: { request_id: event.request_id, decision },
        }).catch(error => toastFor(project, error.message, "error"));
      },
    });
    entry.view = view;
    if (!view.reused) view.footer.append(
      Studio.ui.button("Deny", { kind: "danger", title: "Deny (Shift+Alt+X)",
        onclick: () => view.close("deny") }),
      Studio.ui.button("Allow for this thread", { title: "Allow for this thread (Shift+Alt+Q)",
        onclick: () => view.close("allow_thread") }),
      Studio.ui.button("Allow once", { kind: "primary", title: "Allow once (Shift+Alt+A)",
        onclick: () => view.close("allow") }),
    );
  }

  function activePermissionDialog(project = activeProject()) {
    const owners = [];
    if (project) owners.push(project);
    for (const view of state.views.values()) {
      if (view !== project) owners.push(view);
    }
    let fallback = null;
    for (const owner of owners) {
      const dialogs = owner && owner.agentDialogs;
      if (!(dialogs instanceof Map)) continue;
      for (const entry of dialogs.values()) {
        if (!entry || entry.resolved || entry.kind !== "permission" || !entry.view) continue;
        if (entry.view.dialog && entry.view.dialog.open) return entry;
        if (!fallback) fallback = entry;
      }
    }
    return fallback;
  }

  function answerActivePermission(decision) {
    if (Studio.views.current !== "ide") return false;
    const entry = activePermissionDialog();
    if (!entry || !entry.view) return false;
    entry.view.close(decision);
    return true;
  }

  function openElicitation(project, event) {
    const runId = project.runId;
    if (!runId) return;
    const key = String(event.request_id || "");
    let entry = project.agentDialogs instanceof Map ? project.agentDialogs.get(key) : null;
    if (!entry) {
      entry = { resolved: false, view: null, kind: "elicitation" };
      if (!(project.agentDialogs instanceof Map)) project.agentDialogs = new Map();
      project.agentDialogs.set(key, entry);
    }
    entry.kind = "elicitation";
    const answer = h("input", {
      type: "text", placeholder: "Type an answer…", "aria-label": "Answer the agent",
    });
    const body = h("div", { class: "stack" }, h("p", { class: "muted small", text: event.question || "" }));
    for (const option of Array.isArray(event.options) ? event.options : []) {
      body.append(Studio.ui.button(option, { onclick: () => view.close(option) }));
    }
    if (event.allow_free_text) {
      body.append(answer, Studio.ui.button("Send answer", {
        kind: "primary", onclick: () => view.close(answer.value.trim()),
      }));
    }
    const view = Studio.overlay.modal({
      key: `ide-elicitation:${event.request_id}`,
      title: "Agent question",
      subtitle: event.question || "The agent needs an answer.",
      content: [body],
      onClose: value => {
        if (project.agentDialogs instanceof Map
          && project.agentDialogs.get(key) === entry) project.agentDialogs.delete(key);
        if (entry.resolved) return;
        if (!project.running || project.runId !== runId) return;
        void api(`/api/ide/runs/${runId}/elicitation`, {
          method: "POST", body: { request_id: event.request_id, answer: String(value || "") },
        }).catch(error => toastFor(project, error.message, "error"));
      },
    });
    entry.view = view;
    if (!view.reused) view.footer.append(Studio.ui.button("Decline", {
      kind: "danger", onclick: () => view.close(""),
    }));
    if (event.allow_free_text) setTimeout(() => answer.focus(), 0);
  }

  /* One tracked dialog per permission or elicitation request.  Resolution
     events, a finished run or a replayed log all close it through this map. */
  function resolveAgentDialog(project, requestId) {
    const dialogs = project && project.agentDialogs;
    const entry = dialogs instanceof Map ? dialogs.get(String(requestId || "")) : null;
    if (!entry) return;
    entry.resolved = true;
    if (entry.view) entry.view.close("");
  }

  function closeAgentDialogs(project) {
    const dialogs = project && project.agentDialogs;
    if (!(dialogs instanceof Map)) return;
    for (const entry of [...dialogs.values()]) {
      entry.resolved = true;
      if (entry.view) entry.view.close("");
    }
  }

  function transcriptKey(entry) {
    return `${entry && entry.role || ""}|${entry && entry.tool || ""}|${entry && entry.call || ""}`;
  }

  function transcriptCompatible(current, incoming) {
    if (!Array.isArray(current) || !Array.isArray(incoming)) return false;
    if (current.length > incoming.length) return false;
    for (let index = 0; index < current.length; index += 1) {
      if (transcriptKey(current[index]) !== transcriptKey(incoming[index])) return false;
    }
    return true;
  }

  function refreshFinalAnswer(project, previous, incoming) {
    if (!previous.length || !incoming.length) return;
    const before = previous[previous.length - 1];
    const after = incoming[incoming.length - 1];
    if (!before || !after || before.role !== "assistant" || after.role !== "assistant"
      || before.text === after.text) return;
    const root = $("ide-transcript");
    const nodes = root.querySelectorAll(":scope > .ide-entry");
    const last = nodes[nodes.length - 1];
    if (!last || !last.classList.contains("assistant")) return;
    const bubble = last.querySelector(".ide-bubble");
    if (bubble) Studio.markdown.into(bubble, after.text || "");
    if (isActive(project)) scrollTranscript(project);
  }

  async function finishRun(project, event) {
    if (!project.runId) return;
    const status = event.type.replace("run_", "");
    const sessionId = event.session_id || (project.session && project.session.id);
    const sessionToken = project.sessionToken;
    project.running = false;
    project.budgetLocked = false;
    project.runId = "";
    stopRunStripTimer(project);
    project.runBudget = null;
    project.runTool = null;
    closeFeed(project);
    closeAgentDialogs(project);
    updateBusy(project);
    renderProjects();
    removeLive(project);
    for (const pending of project.pendingTools.values()) {
      if (pending.entry) {
        // finishRun normally reloads the canonical transcript, but if that fetch
        // fails the checkpointed entry must not keep saying "Running" forever.
        pending.entry.pending = false;
        if (pending.entry.ok === undefined) {
          pending.entry.ok = false;
          pending.entry.output = { error: "The run ended before this tool returned a result." };
        }
      }
      if (isActive(project) && typeof pending.card.remove === "function") pending.card.remove();
    }
    for (const timer of project.swarmTimers.values()) clearTimeout(timer);
    project.swarmTimers.clear();
    project.pendingTools.clear();
    if (event.usage) {
      project.usage = {
        prompt_tokens: Number(event.usage.prompt_tokens) || 0,
        completion_tokens: Number(event.usage.completion_tokens) || 0,
      };
      updateUsageBadge(project);
    }
    if (event.type === "run_failed" && event.error) {
      appendEntry(project, { role: "error", text: event.error });
      toastFor(project, event.error, "error");
      setStatus(project, "The run failed. Read the error below and try again.");
    } else if (status === "cancelled") {
      setStatus(project, "Run cancelled.");
    } else {
      setStatus(project, event.exhausted
        ? (event.timed_out
          ? "The time budget ran out. Ask for the next step to continue."
          : "The step budget ran out. Ask for the next step to continue.")
        : "Finished. Review the diff, then run Check project or your tests.");
    }
    if (event.type === "run_completed" && typeof event.output === "string"
      && event.output.trim()) {
      // Show the answer without waiting for the canonical session fetch, and
      // keep it if that fetch fails. The later renderTranscript replaces the
      // transcript with the canonical copy, so this cannot appear twice.
      const transcript = (project.session && project.session.transcript) || [];
      const last = [...transcript].reverse().find(item => item && item.role === "assistant");
      if (!last || last.text !== event.output) {
        appendEntry(project, { role: "assistant", text: event.output });
      }
    }
    await refreshParentDirectory(project, "");
    await loadSessions(project);
    if (sessionId) {
      try {
        const data = await api(sessionUrl(sessionId));
        if (project.running || project.sessionToken !== sessionToken
          || (project.session && project.session.id && project.session.id !== sessionId)) return;
        const previousSession = project.session;
        const previousEntries = (previousSession && previousSession.transcript) || [];
        const incomingEntries = data.session.transcript || [];
        const compatible = transcriptCompatible(previousEntries, incomingEntries);
        project.session = data.session;
        project.sessionId = sessionId;
        rememberAgentTabs();
        resetReviewState(project, { keepExpanded: true });
        project.plan = data.session.plan || [];
        if (data.session.usage && typeof data.session.usage === "object") {
          project.usage = data.session.usage;
        }
        updateSessionSummary(project, {
          ...(summaryFor(project, sessionId) || {}),
          id: sessionId, title: data.session.title, updated: data.session.updated,
          turns: (data.session.transcript || []).filter(item => item.role === "user").length,
          changes: Object.values(data.session.changes || {}).filter(change => !change.reverted).length,
          active: false, pinned: Boolean(data.session.pinned),
        });
        if (isActive(project)) {
          cancelTitleEdit();
          $("ide-session-title").textContent = data.session.title || "Conversation";
          if (!compatible) {
            renderTranscript(project);
          } else {
            if (previousEntries.length === incomingEntries.length) {
              refreshFinalAnswer(project, previousEntries, incomingEntries);
            } else {
              for (const entry of incomingEntries.slice(previousEntries.length)) {
                appendEntryDom(project, entry);
              }
              if (isActive(project)) scrollTranscript(project);
            }
            transcriptNote(project);
          }
          renderPlan(project);
          renderSessions(project);
          renderContext(project);
          updateWorkspaceState();
          refreshContextPreview(project);
        }
      } catch (error) {
        /* keep the live transcript when the canonical copy cannot be read */
      }
    }
    if (status === "completed" && state.voiceAuto && state.viewActive && isActive(project)
      && Studio.voice && Studio.voice.synthesisSupported()) {
      const transcript = (project.session && project.session.transcript) || [];
      const last = [...transcript].reverse().find(item => item && item.role === "assistant" && item.text);
      if (last && last.text !== project.spokenText) {
        project.spokenText = last.text;
        Studio.voice.speak(last.text, {
          onError: error => toastFor(project, error.message, "error"),
        });
      }
    }
    releaseWakeLock(project);
    notifyRunDone(project, status);
    if (!project.immediate) maybeAutoTitle(project, status);
    renderCompose(project);
    cancelScheduledChangeViews(project);
    refreshChangeViews(project);
    const immediate = project.immediate || null;
    project.immediate = null;
    if (immediate) {
      const sent = await sendMessage({ project, message: immediate.message,
        attachments: immediate.attachments, force: true, queued: true });
      if (!sent) {
        project.queue.unshift(immediate);
        renderQueue(project);
      }
      return;
    }
    await drainQueue(project);
  }

  /* -- context -------------------------------------------------------------- */
  function sessionContext(project) {
    const include = [...project.context.include];
    const exclude = [...project.context.exclude];
    const items = (project.context.items || [])
      .filter(item => item && typeof item === "object" && item.type)
      .map(item => ({ ...item }));
    return { include, exclude, items };
  }

  function addContextPath(project, path) {
    if (!path) return;
    if (!project.context.include.includes(path)) {
      project.context.include.push(path);
      renderContext(project);
      persistSessionContext(project);
      toastFor(project, `${path} pinned to the agent context.`, "success");
    }
    if (project.session) project.session.context = sessionContext(project);
  }

  function removeContextPath(project, path) {
    project.context.include = project.context.include.filter(item => item !== path);
    renderContext(project);
    persistSessionContext(project);
    if (project.session) project.session.context = sessionContext(project);
  }

  function persistSessionContext(project) {
    clearTimeout(project.contextTimer);
    project.contextTimer = setTimeout(async () => {
      // A live run merges the context into its in-memory session, so a pin made
      // while the agent is working survives the next checkpoint and reload.
      if (!project.session || !project.session.id) return;
      try {
        await api(sessionUrl(project.session.id), {
          method: "PATCH", body: { context: sessionContext(project) },
        });
      } catch (error) {
        console.error("Saving conversation context failed", error);
      }
    }, 400);
  }

  async function toggleHidden(project, path) {
    const hidden = (project.settings.excluded || []).some(item => path === item || path.startsWith(`${item}/`));
    const excluded = hidden
      ? (project.settings.excluded || []).filter(item => !(item === path || path.startsWith(`${item}/`)
        || item.startsWith(`${path}/`)))
      : [...(project.settings.excluded || []), path];
    try {
      const settings = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/settings`, {
        method: "PUT", body: { excluded },
      });
      project.settings = settings;
      if (hidden) {
        project.expanded.add(path);
      } else {
        project.context.include = project.context.include.filter(item => item !== path && !item.startsWith(`${path}/`));
        persistSessionContext(project);
        for (const tab of [...project.open]) {
          if (tab.path === path || tab.path.startsWith(`${path}/`)) {
            if (tab.dirty) tab.stale = true;
            else await closeTab(project, tab.path, { force: true });
          }
        }
      }
      await refreshTree(project, { deep: true });
      renderContext(project);
      toastFor(project, hidden ? `${path} is visible to the agent again.` : `${path} is hidden from the agent.`, "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function contextItemKey(item) {
    if (!item || !item.type) return "";
    if (item.type === "symbol") return `symbol:${item.path}:${item.name}`;
    if (item.type === "selection") {
      return `selection:${item.path}:${item.start_line}:${item.end_line}`;
    }
    if (item.type === "diagnostics") return `diagnostics:${item.path || ""}`;
    if (item.type === "diff") return `diff:${item.path || ""}:${item.staged ? 1 : 0}`;
    if (item.type === "thread") return `thread:${item.session_id || "current"}`;
    if (item.type === "url") return `url:${item.url}`;
    return `${item.type}:${item.path || ""}`;
  }

  function contextItemLabel(item) {
    if (!item || !item.type) return "context";
    if (item.type === "symbol") return `${item.name} · ${item.path}`;
    if (item.type === "selection") {
      return `${item.path}:${item.start_line}-${item.end_line}`;
    }
    if (item.type === "diagnostics") return item.path ? `problems · ${item.path}` : "problems · project";
    if (item.type === "diff") return item.path ? `diff · ${item.path}` : "working-tree diff";
    if (item.type === "thread") return item.session_id ? `thread · ${item.session_id}` : "current thread";
    if (item.type === "url") return item.url;
    return item.type;
  }

  function contextItemIcon(item) {
    if (!item) return "pin";
    if (item.type === "diagnostics") return "alert";
    if (item.type === "diff") return "edit";
    if (item.type === "thread") return "chat";
    if (item.type === "url") return "globe";
    if (item.type === "symbol") return "search";
    return "file";
  }

  function addContextItem(project, item, message) {
    if (!project || !item || !item.type) return;
    const key = contextItemKey(item);
    project.context.items = project.context.items || [];
    if (project.context.items.some(existing => contextItemKey(existing) === key)) return;
    project.context.items.push({ ...item });
    renderContext(project);
    persistSessionContext(project);
    toastFor(project, message || `${contextItemLabel(item)} added to context.`, "success");
    if (project.session) project.session.context = sessionContext(project);
  }

  function removeContextItem(project, item) {
    const key = contextItemKey(item);
    project.context.items = (project.context.items || [])
      .filter(existing => contextItemKey(existing) !== key);
    renderContext(project);
    persistSessionContext(project);
    if (project.session) project.session.context = sessionContext(project);
  }

  function addSelectionContext(project, tab) {
    if (!project || !tab || !tab.editor) return;
    const range = tab.editor.selectedRange();
    if (!range || range.empty) {
      toastFor(project, "Select a line range in the editor first.", "info");
      return;
    }
    addContextItem(project, {
      type: "selection", path: tab.path,
      start_line: range.start_line,
      end_line: Math.min(range.end_line, range.start_line + 199),
    }, `Attached ${tab.path}:${range.start_line}-${Math.min(range.end_line, range.start_line + 199)}.`);
  }

  function addSymbolContext(project, tab) {
    if (!project || !tab || !tab.editor) return;
    const word = String(tab.editor.wordAtCursor() || "").trim();
    if (!word) {
      toastFor(project, "Put the cursor on a symbol first.", "info");
      return;
    }
    addContextItem(project, { type: "symbol", path: tab.path, name: word },
      `Attached the definition of ${word}.`);
  }

  async function addUrlContext(project) {
    const url = await Studio.prompt({
      title: "Attach a URL", label: "Page URL", placeholder: "https://example.com/spec",
      confirmLabel: "Attach",
    });
    if (!url) return;
    if (!/^https?:\/\//i.test(String(url).trim())) {
      Studio.toast("Enter a full http(s) URL.", "error");
      return;
    }
    addContextItem(project, { type: "url", url: String(url).trim() });
  }

  function addThreadContext(project, sessionId, done) {
    addContextItem(project, { type: "thread", session_id: sessionId || project.sessionId || "" },
      "Attached the conversation as background.");
    if (typeof done === "function") done();
  }

  function openThreadContextMenu(project, anchor, done) {
    const sessions = (project.sessions || []).filter(item => !project.session || item.id !== project.session.id);
    const items = [
      { label: "Current conversation", icon: "chat",
        onSelect: () => addThreadContext(project, project.sessionId || "", done) },
    ];
    if (sessions.length) items.push("separator");
    for (const session of sessions.slice(0, 8)) {
      items.push({ label: session.title || session.id, icon: "chat",
        onSelect: () => addThreadContext(project, session.id, done) });
    }
    if (!sessions.length) {
      items.push({ label: "No earlier conversations yet", disabled: true });
    }
    Studio.overlay.menu(anchor, items, { label: "Attach a conversation" });
  }

  function renderContext(project) {
    if (!isActive(project)) return;
    const chipRoot = Studio.ui.render($("ide-context-chips"));
    for (const path of project.context.include) {
      chipRoot.append(h("span", { class: "ide-context-chip" },
        icon("pin", "small"),
        h("span", { class: "truncate", text: path }),
        h("button", {
          class: "icon-button small", type: "button", "aria-label": `Remove ${path} from context`,
          onclick: () => removeContextPath(project, path),
        }, icon("x", "small"))));
    }
    for (const item of project.context.items || []) {
      const label = contextItemLabel(item);
      chipRoot.append(h("span", { class: "ide-context-chip" },
        icon(contextItemIcon(item), "small"),
        h("span", { class: "truncate", text: label }),
        h("button", {
          class: "icon-button small", type: "button",
          "aria-label": `Remove ${label} from context`,
          onclick: () => removeContextItem(project, item),
        }, icon("x", "small"))));
    }
    refreshContextPreview(project);
  }

  function contextPreviewBody(project, draft, options = {}) {
    return {
      context: sessionContext(project),
      active_file: project.activePath || "",
      context_files: project.open
        .map(tab => tab.path)
        .filter(path => path && path !== project.activePath)
        .slice(0, 4),
      model: project.model || state.model || $("ide-model").value || "",
      mode: modeFor(project),
      profile: project.profile || "",
      session_id: project.sessionId || "",
      message: draft === undefined ? (project.draft || $("ide-message").value || "") : draft,
      refresh: Boolean(options.refresh),
    };
  }

  function updateContextSummary(project) {
    if (!isActive(project)) return;
    const data = project.preview;
    const budget = data && data.budget;
    if (!budget) {
      $("ide-context").textContent = "Estimating context…";
      return;
    }
    const pieces = [];
    if (data.selected) pieces.push(`${data.selected} file(s) pinned`);
    else pieces.push("No pinned files");
    pieces.push(`${format.compact(budget.used_tokens)} / ${format.compact(budget.context_window)} `
      + `${budget.unit} (${format.percent(budget.percent)})`);
    if (data.truncated) pieces.push("context truncated");
    const hidden = (project.settings.excluded || []).length + project.context.exclude.length;
    if (hidden) pieces.push(`${hidden} path(s) hidden`);
    if (project.activePath) pieces.push("active file included");
    $("ide-context").textContent = pieces.join(" · ");
    $("ide-context").title = $("ide-context").textContent;
  }

  async function loadContextPreview(project, draft, options = {}) {
    const token = ++project.previewToken;
    let data;
    try {
      data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/context`, {
        body: contextPreviewBody(project, draft, options),
      });
    } catch (error) {
      if (token === project.previewToken && isActive(project)) {
        $("ide-context").textContent = "Context estimate unavailable.";
      }
      throw error;
    }
    if (token !== project.previewToken) return null;
    const runBudget = project.budgetLocked && project.running
      && project.preview && project.preview.budget;
    if (runBudget) data.budget = project.preview.budget;
    project.preview = data;
    project.budgetLocked = Boolean(runBudget);
    if (isActive(project)) {
      updateBudgetMeter(project, draft);
      updateContextSummary(project);
    }
    return data;
  }

  function refreshContextPreview(project, draft, options = {}) {
    if (!project) return Promise.resolve(null);
    clearTimeout(project.previewTimer);
    return new Promise(resolve => {
      project.previewTimer = setTimeout(() => {
        // The summary line already carries a failure; resolve null so callers
        // that re-render after the estimate refresh never see a rejection.
        resolve(loadContextPreview(project, draft, options).catch(() => null));
      }, 320);
    });
  }

  function tokenRow(label, tokens, unit, total, options = {}) {
    const ratio = total ? Math.min(100, Math.max(0, tokens * 100 / total)) : 0;
    return h("div", { class: `ide-token-row${options.clipped ? " clipped" : ""}` },
      h("span", { class: "ide-token-label", text: label }),
      h("span", { class: "ide-token-value", text: `${format.compact(tokens)} ${unit}` }),
      h("div", { class: "ide-token-bar" },
        h("div", { class: "ide-token-fill", style: { width: `${ratio}%` } })));
  }

  function renderTokenAnalysis(body, project) {
    const budget = project.preview && project.preview.budget;
    if (!budget) {
      Studio.ui.render(body, Studio.ui.loading("Measuring the next request…"));
      return;
    }
    const unit = budget.unit;
    const used = Number(budget.used_tokens) || 0;
    const total = used || 1;
    const tone = budget.over || budget.percent > 100 ? "danger"
      : budget.percent >= 80 ? "warning" : "";
    const children = [
      h("div", { class: "ide-token-summary" },
        h("div", { class: "ide-token-total" },
          h("strong", { text: `~${format.compact(used)} ${unit}` }),
          h("span", { class: "muted",
            text: `of ${format.compact(budget.context_window)} · ${format.percent(budget.percent)}` }),
          Studio.ui.badge(budget.estimator === "bytes" ? "exact bytes" : "estimated", "")),
        h("div", { class: `ide-token-track ${tone}` },
          h("div", { class: "ide-token-track-fill",
            style: { width: `${Math.min(100, Math.max(0, budget.percent))}%` } })),
        h("p", { class: "ide-token-note",
          text: `${budget.model.name || budget.model.id || "No model selected"}`
            + `${budget.model.source ? ` · window from ${{ catalog: "catalog", endpoint: "provider", runtime: "runtime", default: "assumed default", unavailable: "unavailable source" }[budget.model.source] || budget.model.source}` : ""}`
            + ` · ${budget.history.messages} history message(s)` })),
      h("div", { class: "ide-token-list" },
        ...budget.sections.map(section => tokenRow(section.label, section.included_tokens,
          unit, total, { clipped: section.clipped })),
        budget.history.messages
          ? tokenRow(`Conversation (${budget.history.messages} messages)`, budget.history.tokens, unit, total)
          : null,
        tokenRow("Current draft (user message)", budget.draft.tokens, unit, total)),
    ];
    if (budget.warnings && budget.warnings.length) {
      children.push(h("div", { class: "stack" },
        ...budget.warnings.map(warning => Studio.ui.callout(
          warning.tone === "danger" ? "danger" : warning.tone === "warning" ? "warning" : "info",
          h("span", { text: warning.text })))));
    }
    const usage = project.running
      || (project.usage && (project.usage.prompt_tokens || project.usage.completion_tokens))
      ? project.usage : budget.last_usage;
    if (usage && (usage.prompt_tokens || usage.completion_tokens)) {
      children.push(h("p", { class: "ide-token-usage",
        text: `Last run: ${format.number(usage.prompt_tokens || 0)} prompt + `
          + `${format.number(usage.completion_tokens || 0)} completion tokens. `
          + "Provider counts are exact where the model reports them." }));
    }
    if (budget.consolidation && budget.consolidation.count) {
      children.push(h("p", { class: "ide-token-note",
        text: `History consolidated ${budget.consolidation.count} time(s); about `
          + `${format.compact(budget.consolidation.saved_tokens || 0)} ${unit} freed. `
          + `Older turns become a recap at ${budget.auto_consolidate_percent || 80}% context.` }));
    }
    children.push(h("p", { class: "ide-token-note",
      text: `System prompt ceiling ${format.number(budget.limits.prompt_chars)} characters · `
        + `pinned context ${format.number(budget.limits.context_chars)} characters · `
        + `up to ${budget.limits.messages} history messages.` }));
    children.push(h("div", { class: "row wrap" },
      Studio.ui.button("Refresh estimate", { small: true, onclick: async event => {
        const button = event.currentTarget;
        button.disabled = true;
        try {
          await loadContextPreview(project, undefined, { refresh: true });
          renderTokenAnalysis(body, project);
        } catch (error) {
          Studio.toast(error.message, "error");
        } finally {
          button.disabled = false;
        }
      } }),
      Studio.ui.button("Manage context", { small: true, onclick: () => openContextDialog(project) }),
      project.session && project.session.id
        && budget.percent >= (budget.auto_consolidate_percent || 80)
        ? Studio.ui.button("Consolidate now", { small: true, onclick: async event => {
          const button = event.currentTarget;
          button.disabled = true;
          try {
            await compactProject(project, { model: budget.model.id || state.model || "" });
            renderTokenAnalysis(body, project);
          } finally {
            button.disabled = false;
          }
        } }) : null,
      budget.pinned && budget.pinned.file_count
        ? h("span", { class: "muted tiny",
          text: `${budget.pinned.selected} of ${budget.pinned.file_count} pinned file(s) included` })
        : null));
    Studio.ui.render(body, h("div", { class: "stack" }, children));
  }

  function openTokenDialog(project) {
    if (!project) return;
    const handle = Studio.overlay.modal({
      key: `ide-tokens:${project.id}`, title: "Context and tokens", wide: true,
      subtitle: "The next request, estimated by prompt section. Typing updates the local "
        + "estimate; a run replaces it with provider usage.",
    });
    if (handle.reused) return;
    const body = h("div");
    Studio.ui.render(handle.body, body);
    if (!project.preview || !project.preview.budget) {
      Studio.ui.render(body, Studio.ui.loading("Measuring context…"));
      loadContextPreview(project).then(() => renderTokenAnalysis(body, project)).catch(error => {
        Studio.ui.render(body, Studio.ui.callout("danger", h("span", { text: error.message })));
      });
    } else {
      renderTokenAnalysis(body, project);
    }
  }

  async function openContextDialog(project) {
    if (!project) return;
    const handle = Studio.overlay.modal({
      key: `ide-context:${project.id}`, title: "Agent context", wide: true,
      subtitle: "Pinned paths are added to every prompt. Hidden paths never reach the project map, searches or tool listings.",
    });
    if (handle.reused) return;
    const filter = h("input", { type: "search", placeholder: "Filter files and folders…", "aria-label": "Filter context paths" });
    const results = h("div", { class: "ide-context-results", "aria-label": "Project files and folders" });
    const resultsMeta = h("p", { class: "muted tiny", role: "status" });
    const active = h("div");
    const typed = h("div", { class: "ide-context-list" });
    const pinned = h("div", { class: "ide-context-list" });
    const hidden = h("div", { class: "ide-context-list" });
    const summary = h("p", { class: "muted small" });
    const typedSummary = h("summary");
    const pinnedSummary = h("summary");
    const hiddenSummary = h("summary");
    const typedSection = h("details", { class: "ide-context-details",
      open: Boolean((project.context.items || []).length) }, typedSummary, typed);
    const pinnedSection = h("details", { class: "ide-context-details",
      open: Boolean(project.context.include.length) }, pinnedSummary, pinned);
    const hiddenSection = h("details", { class: "ide-context-details" }, hiddenSummary, hidden);

    function renderLists() {
      const fileUnit = project.preview && project.preview.budget
        && project.preview.budget.unit === "bytes" ? "B" : "t";
      Studio.ui.render(typed);
      typedSummary.textContent = `Attached this turn (${(project.context.items || []).length})`;
      if (!(project.context.items || []).length) {
        typed.append(h("p", { class: "muted tiny", text: "No typed context attached. Use Add context for a selection, symbol, problems, diff, thread or URL." }));
      }
      for (const item of project.context.items || []) {
        typed.append(h("div", { class: "ide-context-row" },
          icon(contextItemIcon(item), "small"),
          h("span", { class: "grow wrap-anywhere mono tiny", text: contextItemLabel(item) }),
          Studio.ui.button("Remove", { small: true,
            onclick: () => { removeContextItem(project, item); renderLists(); } })));
      }
      Studio.ui.render(pinned);
      pinnedSummary.textContent = `Pinned context (${project.context.include.length})`;
      if (!project.context.include.length) pinned.append(h("p", { class: "muted tiny", text: "Nothing pinned yet." }));
      for (const path of project.context.include) {
        const file = project.preview && (project.preview.files || [])
          .find(item => item.path === path);
        pinned.append(h("div", { class: "ide-context-row" },
          icon("pin", "small"),
          h("span", { class: "grow wrap-anywhere mono tiny", text: path }),
          file ? h("span", { class: "muted tiny", text: `~${format.compact(file.tokens)} ${fileUnit}` }) : null,
          Studio.ui.button("Remove", { small: true, onclick: () => { removeContextPath(project, path); renderLists(); } })));
      }
      Studio.ui.render(hidden);
      const excluded = project.settings.excluded || [];
      hiddenSummary.textContent = `Hidden from the agent (${excluded.length})`;
      if (!excluded.length) hidden.append(h("p", { class: "muted tiny", text: "Nothing is hidden." }));
      for (const path of excluded) {
        hidden.append(h("div", { class: "ide-context-row" },
          icon("eye", "small"),
          h("span", { class: "grow wrap-anywhere mono tiny", text: path }),
          Studio.ui.button("Show again", { small: true, onclick: () => { toggleHidden(project, path).then(renderLists); } })));
      }
      Studio.ui.render(active);
      active.classList.toggle("hidden", !project.activePath);
      if (project.activePath) {
        const pinnedNow = project.context.include.includes(project.activePath);
        active.append(h("div", { class: "ide-context-row" },
          icon("file", "small"),
          h("span", { class: "grow wrap-anywhere mono tiny", text: `Active file · ${project.activePath}` }),
          Studio.ui.button(pinnedNow ? "Pinned" : "Pin", { small: true, disabled: pinnedNow,
            onclick: () => { addContextPath(project, project.activePath); renderLists(); } })));
      }
      const budget = project.preview && project.preview.budget;
      summary.textContent = project.preview
        ? `${project.preview.selected} file(s) pinned · `
          + `${(project.context.items || []).length} typed item(s) · `
          + (budget
            ? `${format.compact(budget.used_tokens)} / ${format.compact(budget.context_window)} ${budget.unit} next request`
            : `about ${project.preview.tokens} tokens`)
          + ` · ${excluded.length} path(s) hidden`
        : "Estimating context…";
    }

    function resultRow(item) {
      const path = item.path;
      const isPinned = project.context.include.includes(path);
      const pinButton = Studio.ui.button(isPinned ? "Pinned" : "Pin", {
        small: true, disabled: isPinned,
        onclick: () => {
          addContextPath(project, path);
          markPinned(path);
          renderLists();
        },
      });
      rowPins.set(path, pinButton);
      const hideButton = Studio.ui.button("Hide", {
        small: true, kind: "ghost",
        onclick: async () => {
          await toggleHidden(project, path);
          if (!results.isConnected) return;
          renderLists();
          renderResults();
        },
      });
      return h("div", { class: "ide-context-row", role: "listitem" },
        icon(item.type === "dir" ? "folder" : "file", "small"),
        h("span", { class: "grow wrap-anywhere mono tiny", text: path }),
        pinButton, hideButton);
    }

    let resultsToken = 0;
    let currentRows = [];
    const rowPins = new Map();

    function markPinned(path) {
      const button = rowPins.get(path);
      if (!button) return;
      button.textContent = "Pinned";
      button.disabled = true;
    }

    async function renderResults() {
      const token = ++resultsToken;
      const query = filter.value.trim();
      currentRows = [];
      rowPins.clear();
      resultsMeta.textContent = query ? "Finding paths…" : "Type to browse the project; Enter pins the first match.";
      results.removeAttribute("role");
      Studio.ui.render(results, Studio.ui.loading("Finding paths…"));
      try {
        const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/files`
          + Studio.query({ query, limit: 120 }));
        if (!results.isConnected || token !== resultsToken) return;
        Studio.ui.render(results);
        const folders = data.folders || [];
        const files = data.files || [];
        const rows = [
          ...folders.map(item => ({ ...item, type: "dir" })),
          ...files.map(item => ({ ...item, type: "file" })),
        ];
        currentRows = rows;
        if (!rows.length) {
          resultsMeta.textContent = "No paths match this filter.";
          return;
        }
        resultsMeta.textContent = `${folders.length} folder${folders.length === 1 ? "" : "s"}`
          + ` · ${files.length} file${files.length === 1 ? "" : "s"}`
          + (data.truncated ? " · first 120 shown; narrow the filter" : "");
        results.setAttribute("role", "list");
        for (const item of rows.slice(0, 120)) results.append(resultRow(item));
      } catch (error) {
        if (!results.isConnected || token !== resultsToken) return;
        resultsMeta.textContent = "Could not load paths.";
        results.removeAttribute("role");
        Studio.ui.render(results, Studio.ui.callout("danger", h("span", { text: error.message })));
      }
    }

    let filterTimer = null;
    filter.addEventListener("input", () => {
      clearTimeout(filterTimer);
      filterTimer = setTimeout(renderResults, 220);
    });
    filter.addEventListener("keydown", event => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      const first = currentRows.find(item => !project.context.include.includes(item.path));
      if (first) {
        addContextPath(project, first.path);
        markPinned(first.path);
        renderLists();
      } else {
        addTyped();
      }
    });

    function addTyped() {
      const value = filter.value.trim();
      if (!value) return;
      addContextPath(project, value);
      renderLists();
    }

    const addButton = Studio.ui.button("Add context…", { small: true, onclick: event => {
      Studio.overlay.menu(event.currentTarget, [
        { label: "Pin typed path", icon: "pin", disabled: !filter.value.trim(), onSelect: addTyped },
        { label: "Add branch diff", icon: "file",
          onSelect: () => { addContextItem(project, { type: "diff" }); renderLists(); } },
        { label: "Add the active file's diff", icon: "file", disabled: !project.activePath,
          onSelect: () => { addContextItem(project, { type: "diff", path: project.activePath }); renderLists(); } },
        { label: "Add URL…", icon: "globe", onSelect: () => { addUrlContext(project).then(renderLists); } },
        { label: "Attach conversation…", icon: "chat",
          onSelect: () => openThreadContextMenu(project, addButton, renderLists) },
        "separator",
        { label: "Refresh estimate", icon: "refresh", onSelect: () => refreshContextPreview(project) },
      ], { label: "Add context", align: "end" });
    } });

    Studio.ui.render(handle.body,
      h("div", { class: "stack" },
        h("section", { class: "stack" },
          h("div", { class: "row" }, filter, addButton),
          resultsMeta,
          active,
          results),
        typedSection,
        pinnedSection,
        hiddenSection,
        summary));
    handle.footer.append(Studio.ui.button("Done", { kind: "primary", onclick: handle.close }));
    renderLists();
    renderResults();
    refreshContextPreview(project).then(() => {
      if (summary.isConnected) renderLists();
    });
  }


  /* -- skills --------------------------------------------------------------- */
  function skillsUrl(project, name) {
    const base = `/api/ide/workspaces/${encodeURIComponent(project.id)}/skills`;
    return name ? `${base}/${encodeURIComponent(name)}` : base;
  }

  function openSkillEditor(project, skill) {
    const isNew = !skill;
    const view = Studio.overlay.modal({
      key: `ide-skill-edit:${isNew ? "new" : skill.id}`,
      title: isNew ? "New coding skill" : `Edit ${skill.name}`,
      subtitle: "A skill is a SKILL.md instruction pack the agent loads automatically when the task matches it.",
      wide: true,
    });
    if (view.reused) return;
    const nameInput = Studio.form.control({
      type: "text", value: isNew ? "" : skill.name || "",
      placeholder: "Code review", required: true,
    });
    const idInput = Studio.form.control({
      type: "text", value: isNew ? "" : skill.id || "",
      placeholder: "code-review (generated from the name when empty)", spellcheck: false,
      disabled: !isNew, readOnly: !isNew,
    });
    const descriptionInput = Studio.form.control({
      type: "text", value: isNew ? "" : skill.description || "",
      placeholder: "What this skill helps with, in one line",
    });
    const scopeInput = isNew ? Studio.form.control({
      type: "select", value: "workspace",
      options: [["workspace", "This project (.agents/skills)"],
        ["user", "Every project (~/.agents/skills)"]],
    }) : null;
    const instructionsInput = Studio.form.control({
      type: "textarea", rows: 16, spellcheck: false,
      value: isNew ? "# When to use this skill\n\n- ...\n\n# Steps\n\n1. ..." : skill.instructions || "",
    });
    const error = h("p", { class: "muted tiny" });
    view.body.append(
      Studio.ui.field("Name", nameInput, "Shown in the skills list and in the agent prompt."),
      Studio.ui.field("Id", idInput, isNew
        ? "Lowercase letters, digits and hyphens. Generated from the name when empty."
        : "The id is fixed; create a new skill to rename a folder."),
      scopeInput ? Studio.ui.field("Scope", scopeInput,
        "Project skills travel with the workspace; user skills apply to every project.") : null,
      Studio.ui.field("Description", descriptionInput, "The agent sees this before loading the full skill."),
      Studio.ui.field("Instructions", instructionsInput, "Markdown. Keep it focused: the agent reads it as project guidance."),
      error,
    );
    const save = Studio.ui.button(isNew ? "Create skill" : "Save skill", {
      kind: "primary",
      onclick: async () => {
        const name = nameInput.value.trim();
        if (!name) {
          error.textContent = "Give the skill a name.";
          nameInput.focus();
          return;
        }
        save.disabled = true;
        error.textContent = "";
        try {
          const body = {
            name,
            description: descriptionInput.value.trim(),
            instructions: instructionsInput.value,
          };
          if (isNew) {
            body.id = idInput.value.trim();
            body.scope = scopeInput.value;
          }
          const result = await api(
            skillsUrl(project, isNew ? "" : skill.id),
            { body, method: isNew ? "POST" : "PUT" });
          Studio.toast(isNew ? `Created ${result.skill.name}.` : `Saved ${result.skill.name}.`, "success");
          openSkills(project);
        } catch (failure) {
          error.textContent = failure.message;
        } finally {
          save.disabled = false;
        }
      },
    });
    view.footer.append(save, Studio.ui.button("Cancel", { onclick: () => {
      view.close();
      openSkills(project);
    } }));
  }

  async function editSkill(project, id) {
    try {
      const data = await api(skillsUrl(project, id));
      openSkillEditor(project, data.skill);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function removeSkill(project, skill) {
    const confirmed = await Studio.confirm({
      title: `Delete the ${skill.name} skill?`,
      message: `Removes ${skill.scope === "workspace" ? ".agents/skills" : "the user skills folder"}/${skill.id}. Files are not affected.`,
      confirmLabel: "Delete skill", danger: true,
    });
    if (!confirmed) return;
    try {
      await api(skillsUrl(project, skill.id), { method: "DELETE" });
      Studio.toast(`Deleted ${skill.name}.`, "success");
      openSkills(project);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function openSkills(project) {
    if (!project || !project.id) { Studio.toast("Open a project first.", "info"); return; }
    const view = Studio.overlay.modal({
      key: "ide-skills",
      title: "Coding skills",
      subtitle: "All skills are available to the agent automatically; it loads the relevant ones when a task needs them.",
      wide: true,
    });
    if (view.reused) {
      if (typeof view.reload === "function") view.reload();
      return;
    }
    const body = h("div", { class: "stack tight" }, Studio.ui.loading("Loading skills…"));
    view.body.append(body);

    async function reload() {
      Studio.ui.render(body, Studio.ui.loading("Loading skills…"));
      try {
        const data = await api(skillsUrl(project));
        const skills = data.skills || [];
        Studio.ui.render(body,
          h("div", { class: "row between wrap" },
            h("span", { class: "muted tiny", text: "Workspace skills live in .agents/skills; user skills apply to every project." }),
            Studio.ui.button("New skill", { small: true, kind: "primary", onclick: () => openSkillEditor(project, null) })));
        if (!skills.length) {
          body.append(Studio.ui.empty({
            compact: true, icon: "sparkle", title: "No skills yet",
            text: "Create one here, or add .agents/skills/<name>/SKILL.md inside the project or ~/.agents/skills/<name>/SKILL.md for every project. The agent uses it automatically.",
          }));
          return;
        }
        for (const skill of skills) {
          body.append(h("div", { class: "ide-context-row" },
            h("div", { class: "grow" },
              h("div", { class: "row" }, h("strong", { text: skill.name }),
                Studio.ui.badge(skill.scope, skill.scope === "workspace" ? "accent" : "muted")),
              h("p", { class: "muted tiny", text: skill.description || "No description" }),
              h("code", { class: "tiny", text: skill.id })),
            h("div", { class: "row wrap" },
              Studio.ui.button("Edit", { small: true, onclick: () => editSkill(project, skill.id) }),
              Studio.ui.button("Delete", { small: true, kind: "ghost",
                onclick: () => removeSkill(project, skill) }))));
        }
      } catch (error) {
        Studio.ui.render(body, Studio.ui.callout("danger", h("span", { text: error.message })));
      }
    }
    view.reload = reload;
    view.footer.append(Studio.ui.button("Done", { kind: "primary", onclick: view.close }));
    reload();
  }

  /* -- quick open and @-mentions ------------------------------------------- */
  function openProjectSearch() {
    const project = activeProject();
    if (!project) return;
    showExplorer("search");
    const input = $("ide-search-query");
    input.focus();
    if (typeof input.select === "function") input.select();
  }

  function showIdeShortcuts() {
    const groups = [
      ["Files and tabs", [
        ["Ctrl+P", "Quick open a file"],
        ["Ctrl+T", "Go to a symbol in the project"],
        ["Ctrl+Shift+O", "Go to a symbol in the active file"],
        ["F12 / Shift+F12", "Go to definition / find references"],
        ["Ctrl+Shift+T", "Reopen the closed tab"],
        ["Ctrl+W", "Close the active tab"],
        ["Ctrl+PageUp / PageDown", "Previous or next tab"],
        ["Ctrl+S", "Save the active file"],
        ["Ctrl+Shift+F", "Search the project"],
        ["Ctrl+Shift+E", "Focus the file explorer"],
      ]],
      ["Editing", [
        ["Ctrl+F / Ctrl+H", "Find or replace in the file"],
        ["Ctrl+G", "Go to a line"],
        ["Ctrl+/", "Toggle a line comment"],
        ["Alt+Up / Down", "Move selected lines"],
        ["Ctrl+Shift+D", "Duplicate the line or selection"],
        ["Ctrl+M", "Tab moves focus"],
        ["Ctrl+Shift+M", "Problems in the active file"],
      ]],
      ["Panels and commands", [
        ["Ctrl+K or Ctrl+Shift+P", "Open the command palette"],
        ["Ctrl+B", "Toggle the explorer"],
        ["Ctrl+`", "Toggle the terminal"],
        ["Ctrl+Shift+B", "Toggle the agent panel"],
        ["Ctrl+Alt+J", "Browse every thread across projects"],
        ["Ctrl+Alt+Z", "Focus mode (full-window IDE)"],
        ["Ctrl+= / Ctrl+- / Ctrl+0", "Editor font larger, smaller, reset"],
        ["Ctrl+Shift+?", "Show these shortcuts"],
      ]],
      ["Agent", [
        ["Enter", "Send the task; while a run is active, queue it"],
        ["Ctrl+Enter", "Send the task and follow the agent's reads and edits"],
        ["Ctrl+Shift+Enter", "Interrupt the current run and send now"],
        ["Shift+Enter", "Insert a line break"],
        ["Shift+Alt+Escape", "Expand or minimize the message editor"],
        ["Alt+Up / Down", "Previous or next message"],
        ["PageUp / PageDown", "Scroll the transcript; Shift jumps between user messages"],
        ["Ctrl+Alt+PageUp / PageDown", "Scroll the transcript by a page"],
        ["Ctrl+Alt+Shift+PageUp / PageDown", "Previous or next user message"],
        ["Ctrl+Alt+Home / End", "Scroll to the top or bottom of the thread"],
        ["Ctrl+Alt+Up / Down", "Scroll the transcript by one line"],
        ["Ctrl+F", "Search this conversation from the agent panel"],
        ["F3 / Shift+F3", "Next or previous search match"],
        ["Ctrl+Alt+M / Ctrl+Alt+Shift+M", "Cycle the agent mode forward or backward"],
        ["Ctrl+Alt+L / Ctrl+Alt+Shift+L", "Next or previous model"],
        ["Ctrl+Alt+R / Ctrl+Alt+Shift+R", "Next or previous reasoning effort"],
        ["Ctrl+Alt+F", "Toggle fast mode"],
        ["Ctrl+Alt+[ / Ctrl+Alt+]", "Previous or next conversation"],
        ["Slash commands", "/compact, /new, /summary or /help in the composer"],
      ]],
      ["Review and permissions", [
        ["Alt+Y / Ctrl+Alt+Y", "Keep the focused hunk or changed file"],
        ["Ctrl+Alt+X", "Reject the focused hunk or changed file"],
        ["Ctrl+Alt+Z", "Reject in a focused review panel; otherwise toggle focus mode"],
        ["Alt+Shift+Y", "Keep every changed file"],
        ["Alt+Shift+Z", "Reject every changed file"],
        ["Alt+Shift+U", "Undo the last rejected change"],
        ["Shift+Alt+A / Q / X", "Permission dialog: allow once / allow for thread / deny"],
      ]],
      ["Queue", [
        ["Ctrl+Alt+Shift+Enter", "Send the next queued message now"],
        ["Ctrl+Shift+Backspace", "Remove the first queued message"],
        ["Ctrl+Alt+E", "Edit the first queued message"],
        ["Ctrl+Alt+S", "Steer the current run with the first queued message"],
        ["Ctrl+Alt+Backspace", "Clear all queued messages"],
      ]],
    ];
    const handle = Studio.overlay.modal({
      key: "ide-shortcuts", title: "IDE keyboard shortcuts",
      subtitle: "Every command in this list is also searchable in the command palette.",
      wide: true,
    });
    if (handle.reused) return;
    handle.body.append(h("div", { class: "grid-2" }, groups.map(([title, rows]) => h("section", { class: "stack tight" },
      h("h3", { text: title }),
      h("div", { class: "stack tight" }, rows.map(([keys, description]) => h("div", { class: "ide-shortcut-row" },
        h("span", { text: description }), h("kbd", { text: keys }))))))));
    handle.footer.append(Studio.ui.button("Done", { kind: "primary", onclick: handle.close }));
  }

  function registerPaletteCommands() {
    if (commandsRegistered || !Studio.palette) return;
    commandsRegistered = true;
    const ide = () => Studio.views.current === "ide";
    const project = () => ide() && Boolean(activeProject());
    const tab = () => ide() && Boolean(activeTab(activeProject()));
    const editor = () => {
      const current = activeTab(activeProject());
      return ide() && Boolean(current && current.editor);
    };
    const add = (label, hint, glyph, when, action, keywords = "") => Studio.palette.add({
      label, hint: `IDE · ${hint}`, glyph, when, action, keywords,
    });
    add("Quick open a file", "Ctrl+P", "search", project, openQuickOpen);
    add("Go to a symbol in the active file", "Ctrl+Shift+O", "search", tab, openSymbolPicker,
      "outline jump navigate");
    add("Go to a symbol in the project", "Ctrl+T", "search", project,
      () => openProjectCodePicker("symbols"), "navigate project symbols");
    add("Go to definition", "F12", "file", editor, goToDefinition, "navigate declaration");
    add("Find references", "Shift+F12", "search", editor, findReferences, "usages references");
    add("Show the file outline", "Action", "sidebar", tab, () => {
      showExplorer("outline");
      renderOutline(activeProject());
    }, "symbols structure");
    add("Search the project", "Ctrl+Shift+F", "search", project, openProjectSearch, "find grep");
    add("Focus the file explorer", "Ctrl+Shift+E", "sidebar", project, () => {
      showExplorer("files");
      $("ide-file-filter").focus();
    });
    add("Save the active file", "Ctrl+S", "check", tab, saveActive);
    add("Save all changed files", "Action", "check", project, () => {
      const current = activeProject();
      if (current) saveAllDirty(current);
    }, "write");
    add("Go to line", "Ctrl+G", "file", editor, () => {
      const current = activeTab(activeProject());
      if (current && current.editor) current.editor.goToLineDialog();
    });
    add("Find in the active file", "Ctrl+F", "search", editor, () => {
      const current = activeTab(activeProject());
      if (current && current.editor) current.editor.openFind(false);
    });
    add("Replace in the active file", "Ctrl+H", "edit", editor, () => {
      const current = activeTab(activeProject());
      if (current && current.editor) current.editor.openFind(true);
    });
    add("Insert the editor selection into the task", "Action", "edit", editor, insertEditorSelection, "snippet code");
    add("Reopen the closed tab", "Ctrl+Shift+T", "undo", project, () => reopenClosedTab(activeProject()), "restore");
    add("Close the active tab", "Ctrl+W", "x", tab, () => {
      const current = activeProject();
      const active = activeTab(current);
      if (current && active) closeTab(current, active.path);
    });
    add("Next open tab", "Ctrl+PageDown", "chevron-right", project, () => stepTab(activeProject(), 1));
    add("Previous open tab", "Ctrl+PageUp", "chevron-left", project, () => stepTab(activeProject(), -1));
    add("Toggle the explorer", "Ctrl+B", "sidebar", ide, () => togglePane("sidebar"));
    add("Toggle the agent panel", "Ctrl+Shift+B", "chat", ide, () => togglePane("agent"));
    add("Toggle focus mode", "Ctrl+Alt+Z · full window", "fit", ide, toggleFocusMode, "zen fullscreen");
    add("Toggle follow agent edits", "Action", "crosshair", ide, toggleFollowAgent, "follow changes");
    add("Increase the editor font", "Ctrl+=", "zoom-in", editor, () => setEditorFontSize(editorFontSize() + 1), "zoom text");
    add("Decrease the editor font", "Ctrl+-", "zoom-out", editor, () => setEditorFontSize(editorFontSize() - 1), "zoom text");
    add("Reset the editor font", "Ctrl+0", "refresh", editor, () => setEditorFontSize(DEFAULT_EDITOR_FONT), "zoom text");
    add("Reveal the active file in the explorer", "Action", "folder", tab, () => {
      const current = activeProject();
      const active = activeTab(current);
      if (current && active) openBreadcrumbPath(current, active.path);
    });
    add("Pin the active file to the agent context", "Action", "pin", tab, () => {
      const current = activeProject();
      const active = activeTab(current);
      if (current && active) addContextPath(current, active.path);
    }, "context");
    add("New file", "Action", "plus", project, () => newFile(activeProject(), ""), "create");
    add("New folder", "Action", "folder", project, () => newFolder(activeProject(), ""), "create");
    add("New conversation", "Action", "chat", project, () => newSession(activeProject()));
    add("New agent tab", "Action", "plus", project, () => { void newAgentTab(); },
      "parallel split agent tab project");
    add("Assign a project to this agent tab", "Action", "folder", project, () => {
      const button = $("ide-agent-assign");
      if (button) openAssignProjectMenu(button, state.active);
    }, "assign agent tab project workspace");
    add("Next agent tab", "Action", "chevron-right", project, () => cycleAgentTab(1),
      "switch parallel agent tab");
    add("Previous agent tab", "Action", "chevron-left", project, () => cycleAgentTab(-1),
      "switch parallel agent tab");
    add("Close this agent tab", "Action", "x", project, () => { void closeAgentTab(state.active); },
      "close parallel agent tab");
    add("Next conversation", "Ctrl+Alt+]", "chevron-right", project,
      () => { void cycleRecentThread(activeProject(), 1); }, "next thread switch recent");
    add("Previous conversation", "Ctrl+Alt+[", "chevron-left", project,
      () => { void cycleRecentThread(activeProject(), -1); }, "previous thread switch recent");
    add("Worktrees", "Action", "folder", project,
      () => { void openWorktreePicker(activeProject()); }, "git worktree isolate branch checkout");
    add("Search this conversation", "Ctrl+F", "search", project,
      () => openThreadSearch(activeProject()), "find in thread transcript");
    add("Compact context now", "Action", "sparkle", project,
      () => { void compactProject(activeProject()); }, "summarize tokens consolidate");
    add("New thread from summary", "Action", "chat", project,
      () => { const current = activeProject(); if (current && current.session && current.session.id) void continueSession(current, current.session.id); },
      "continue recap fork");
    add("Keep focused change", "Alt+Y", "check", project,
      () => { void keepFocusedChange(activeProject()); }, "review accept file hunk");
    add("Reject focused change", "Ctrl+Alt+X", "undo", project,
      () => { void rejectFocusedChange(activeProject()); }, "review revert file hunk");
    add("Keep all changes", "Alt+Shift+Y", "check", project,
      () => { void keepAllChanges(activeProject()); }, "review accept all files");
    add("Reject all changes", "Alt+Shift+Z", "undo", project,
      () => { void rejectAllChanges(activeProject()); }, "review revert all files");
    add("Undo last rejected change", "Alt+Shift+U", "undo", project,
      () => { void undoLastReject(activeProject()); }, "restore reject review");
    add("Cycle agent mode", "Ctrl+Alt+M", "refresh", ide, () => cycleAgentMode(1),
      "ask edit auto mode");
    add("Next model", "Ctrl+Alt+L", "sparkle", project, () => cycleAgentModel(1),
      "model provider switch");
    add("Previous model", "Ctrl+Alt+Shift+L", "sparkle", project, () => cycleAgentModel(-1),
      "model provider switch");
    add("Next reasoning effort", "Ctrl+Alt+R", "bolt", project, () => cycleAgentEffort(1),
      "effort reasoning level");
    add("Previous reasoning effort", "Ctrl+Alt+Shift+R", "bolt", project, () => cycleAgentEffort(-1),
      "effort reasoning level");
    add("Toggle fast mode", "Ctrl+Alt+F", "bolt", project, () => toggleFastMode(),
      "fast latency speed");
    add("Browse all threads", "Ctrl+Alt+J", "chat", ide, openThreads,
      "conversations sessions archive history");
    add("Show this conversation's changes", "Action", "check", project,
      () => focusChangeReview(activeProject()), "diff hunks accept revert review");
    add("Attach files to the task", "Action", "paperclip", project,
      () => chooseAttachments(activeProject()), "screenshot vision picture file text");
    add("Previous message", "Alt+Up", "chevron-left", project,
      () => jumpMessage(activeProject(), -1), "navigate conversation");
    add("Next message", "Alt+Down", "chevron-right", project,
      () => jumpMessage(activeProject(), 1), "navigate conversation");
    add("Check the project", "Action", "check", project, checkProject, "diagnostics");
    add("Dictate a task", "Action", "mic", project, () => toggleDictation(activeProject()),
      "voice speech microphone");
    add("Read the last reply aloud", "Action", "volume", project,
      () => readLastReply(activeProject()), "voice speak narration");
    add("Stop reading aloud", "Action", "stop", ide,
      () => Studio.voice && Studio.voice.stopSpeaking(), "voice silence");
    add("Show problems in the active file", "Ctrl+Shift+M", "alert", tab,
      () => openFileProblems(activeProject()), "diagnostics error warning");
    add("Refresh the explorer", "Action", "refresh", project, () => {
      const current = activeProject();
      if (current) Studio.run(() => refreshTree(current, { deep: true }));
    }, "reload");
    add("Revert this conversation's edits", "Action", "undo", project, revertSession, "restore");
    add("Show keyboard shortcuts", "Ctrl+Shift+?", "info", ide, showIdeShortcuts, "keys help");
  }

  function openQuickOpen() {
    const project = activeProject();
    if (!project) return;
    const handle = Studio.overlay.modal({
      key: `ide-quick-open:${project.id}`, title: "Quick open",
      subtitle: "Search every file; use the arrow keys to choose and Enter to open.",
      narrow: false,
    });
    if (handle.reused) return;
    const input = h("input", {
      type: "search", placeholder: "File name or path…", "aria-label": "Quick open file",
      role: "combobox", "aria-expanded": "true", "aria-controls": "ide-quick-results",
      autocomplete: "off", spellcheck: false,
    });
    const list = h("div", { class: "ide-quick-list", id: "ide-quick-results", role: "listbox", "aria-label": "Matching files" });
    let rows = [];
    let selected = 0;
    let shownQuery = "";
    let timer = null;
    let token = 0;

    function paint() {
      Studio.ui.render(list);
      if (!rows.length) {
        list.append(h("p", { class: "muted tiny", text: input.value.trim() ? "No file matches." : "Type to search every file in this project." }));
        input.removeAttribute("aria-activedescendant");
        return;
      }
      selected = Math.max(0, Math.min(selected, rows.length - 1));
      const tabs = new Map(project.open.map(tab => [tab.path, tab]));
      rows.forEach((item, index) => {
        const tab = tabs.get(item.path);
        const suffix = tab && tab.dirty ? "Edited" : tab ? "Open" : item.recent ? "Recent" : item.bytes ? format.bytes(item.bytes) : "";
        list.append(h("button", {
          id: `ide-quick-option-${index}`, class: `ide-quick-row${index === selected ? " active" : ""}`,
          type: "button", role: "option", "aria-selected": String(index === selected),
          onclick: () => choose(index),
        }, icon(tab && tab.kind !== "text" ? "eye" : "file", "small"),
        h("span", { class: "grow truncate", text: item.path }),
        suffix ? h("span", { class: "muted tiny", text: suffix }) : null));
      });
      input.setAttribute("aria-activedescendant", `ide-quick-option-${selected}`);
    }

    function choose(index) {
      if (input.value.trim() !== shownQuery) { search(); return; }
      const item = rows[index];
      if (!item) return;
      handle.close();
      openFile(item.path);
    }

    function setRows(next, query) {
      rows = next;
      shownQuery = query;
      selected = 0;
      paint();
    }

    async function search() {
      const query = input.value.trim();
      const request = ++token;
      if (!query) {
        const recent = recentPaths(project).map(path => ({ path, recent: true }));
        const seen = new Set(recent.map(item => item.path));
        const open = project.open.map(tab => ({ path: tab.path })).filter(item => !seen.has(item.path));
        if (recent.length || open.length) {
          setRows(recent.concat(open), query);
          return;
        }
      }
      try {
        const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/files`
          + Studio.query({ query, limit: 80 }));
        if (request !== token) return;
        setRows(data.files || [], query);
      } catch (error) {
        if (request !== token) return;
        Studio.ui.render(list, Studio.ui.callout("danger", h("span", { text: error.message })));
      }
    }

    input.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(search, 140);
    });
    input.addEventListener("keydown", event => {
      if (event.key === "ArrowDown") selected = Math.min(Math.max(0, rows.length - 1), selected + 1);
      else if (event.key === "ArrowUp") selected = Math.max(0, selected - 1);
      else if (event.key === "Home") selected = 0;
      else if (event.key === "End") selected = Math.max(0, rows.length - 1);
      else if (event.key === "Enter") { event.preventDefault(); choose(selected); return; }
      else return;
      event.preventDefault();
      paint();
      const active = list.children[selected];
      if (active && active.scrollIntoView) active.scrollIntoView({ block: "nearest" });
    });
    Studio.ui.render(handle.body, input, list);
    search();
    input.focus();
  }

  /* -- outline and symbols -------------------------------------------------- */
  /* The outline is heuristic and cached per tab until its text or language
     changes, so opening the panel or moving the cursor never re-scans the file. */
  function outlineFor(tab) {
    if (!tab || tab.kind !== "text" || !Studio.symbols) return [];
    if (tab.symbols && tab.symbolsSource === tab.content && tab.symbolsLanguage === tab.language) {
      return tab.symbols;
    }
    const symbols = Studio.symbols.extract(tab.content, tab.language, tab.path);
    tab.symbols = symbols;
    tab.symbolsSource = tab.content;
    tab.symbolsLanguage = tab.language;
    return symbols;
  }

  function outlineKind(symbol) {
    if (symbol.kind === "heading") return symbol.level ? `h${symbol.level}` : "h";
    return OUTLINE_KINDS[symbol.kind] || symbol.kind || "sym";
  }

  function outlineNote(text) {
    return h("p", { class: "muted tiny ide-outline-empty", text });
  }

  function scheduleOutline(project) {
    if (!project || $("ide-outline-panel").classList.contains("hidden")) return;
    clearTimeout(outlineTimer);
    outlineTimer = setTimeout(() => {
      outlineTimer = null;
      const view = activeWorkspaceView(project);
      if (view) renderOutline(view);
    }, OUTLINE_DEBOUNCE);
  }

  function markOutlineLine(line) {
    if (!outlineElements.length) return;
    let low = 0;
    let high = outlineElements.length - 1;
    let found = -1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      if (outlineElements[middle].line <= line) {
        found = middle;
        low = middle + 1;
      } else {
        high = middle - 1;
      }
    }
    const target = found >= 0 ? outlineElements[found].element : null;
    if (target === outlineActive) return;
    if (outlineActive) outlineActive.classList.remove("active");
    outlineActive = target;
    if (outlineActive) outlineActive.classList.add("active");
  }

  function markOutlineCursor(tab) {
    if (tab && tab.editor && editorHostTab === tab) markOutlineLine(tab.editor.position.index + 1);
  }

  function renderOutline(project) {
    if ($("ide-outline-panel").classList.contains("hidden")) return;
    const root = $("ide-outline");
    const filter = $("ide-outline-filter");
    const tab = project ? activeTab(project) : null;
    const key = project && tab ? `${project.id}\u0000${tab.path}` : "";
    if (key !== outlineKey) {
      outlineKey = key;
      filter.value = "";
    }
    const symbols = project ? outlineFor(tab) : [];
    const query = filter.value.trim().toLowerCase();
    const visible = query
      ? symbols.filter(item => item.name.toLowerCase().includes(query)) : symbols;
    const signature = JSON.stringify([
      project ? project.id : "", tab ? tab.path : "", tab ? tab.language : "", query,
      tab && tab.partial ? 1 : 0,
      visible.map(item => [item.name, item.kind, item.level || 0, item.line, item.depth || 0]),
    ]);
    if (signature === outlineSignature && outlineTab === tab && root.childElementCount) {
      markOutlineCursor(tab);
      return;
    }
    outlineSignature = signature;
    outlineTab = tab;
    outlineElements = [];
    outlineActive = null;
    Studio.ui.render(root);
    if (!project) {
      root.append(outlineNote("Open a project to see its outline."));
      return;
    }
    if (!tab) {
      root.append(outlineNote("Open a file to see its symbols."));
      return;
    }
    if (tab.kind !== "text") {
      root.append(outlineNote("Binary files have no outline."));
      return;
    }
    if (!symbols.length) {
      root.append(outlineNote("No symbols found in this file."));
      return;
    }
    if (!visible.length) {
      root.append(outlineNote("No symbol matches the filter."));
      return;
    }
    for (const symbol of visible) {
      const row = h("button", {
        class: "ide-outline-row", type: "button",
        "data-depth": String(Math.min(6, Math.max(0, symbol.depth || 0))),
        "data-line": String(symbol.line),
        title: `${symbol.name} — line ${symbol.line}`,
        onclick: () => gotoSymbol(project, tab, symbol),
      }, h("span", { class: "ide-outline-kind", text: outlineKind(symbol) }),
        h("span", { class: "grow truncate", text: symbol.name }),
        h("span", { class: "ide-outline-line", text: String(symbol.line) }));
      root.append(row);
      outlineElements.push({ line: symbol.line, element: row });
    }
    if (tab.partial) {
      root.append(outlineNote("Showing symbols in the loaded part of this large file."));
    }
    markOutlineCursor(tab);
  }

  function gotoSymbol(project, tab, symbol) {
    if (!project || !tab || !symbol || tab.kind !== "text") return;
    const view = activeWorkspaceView(project);
    if (!view) return;
    if (view.activePath !== tab.path) activateTab(view, tab.path);
    if (tab.view !== "code") {
      tab.view = "code";
      renderViewBar(view);
      mountEditor(view);
    }
    if (tab.editor) tab.editor.gotoLine(symbol.line);
    markOutlineLine(symbol.line);
  }

  function openSymbolPicker() {
    const project = activeProject();
    const tab = activeTab(project);
    if (!project || !tab || tab.kind !== "text") return;
    const symbols = outlineFor(tab);
    const handle = Studio.overlay.modal({
      key: `ide-symbols:${project.id}:${tab.path}`, title: "Go to symbol",
      subtitle: "Symbols in the active file. Arrow keys choose; Enter jumps to the line.",
      narrow: false,
    });
    if (handle.reused) return;
    const input = h("input", {
      type: "search", placeholder: "Symbol name…", "aria-label": "Go to symbol",
      role: "combobox", "aria-expanded": "true", "aria-controls": "ide-symbol-results",
      autocomplete: "off", spellcheck: false,
    });
    const list = h("div", {
      class: "ide-quick-list", id: "ide-symbol-results", role: "listbox", "aria-label": "Matching symbols",
    });
    let rows = [];
    let selected = 0;

    function paint() {
      Studio.ui.render(list);
      if (!rows.length) {
        list.append(h("p", {
          class: "muted tiny",
          text: symbols.length ? "No symbol matches." : "This file has no symbols to jump to.",
        }));
        input.removeAttribute("aria-activedescendant");
        return;
      }
      selected = Math.max(0, Math.min(selected, rows.length - 1));
      rows.forEach((symbol, index) => {
        list.append(h("button", {
          id: `ide-symbol-option-${index}`,
          class: `ide-quick-row${index === selected ? " active" : ""}`,
          type: "button", role: "option", "aria-selected": String(index === selected),
          onclick: () => choose(index),
        }, h("span", { class: "ide-outline-kind", text: outlineKind(symbol) }),
          h("span", { class: "grow truncate", text: symbol.name }),
          h("span", { class: "muted tiny", text: `Ln ${symbol.line}` })));
      });
      input.setAttribute("aria-activedescendant", `ide-symbol-option-${selected}`);
    }

    function choose(index) {
      const symbol = rows[index];
      if (!symbol) return;
      handle.close();
      gotoSymbol(project, tab, symbol);
    }

    function filter() {
      const query = input.value.trim().toLowerCase();
      rows = query ? symbols.filter(item => item.name.toLowerCase().includes(query)) : symbols.slice();
      selected = 0;
      paint();
    }

    input.addEventListener("input", filter);
    input.addEventListener("keydown", event => {
      if (event.key === "ArrowDown") selected = Math.min(Math.max(0, rows.length - 1), selected + 1);
      else if (event.key === "ArrowUp") selected = Math.max(0, selected - 1);
      else if (event.key === "Home") selected = 0;
      else if (event.key === "End") selected = Math.max(0, rows.length - 1);
      else if (event.key === "Enter") { event.preventDefault(); choose(selected); return; }
      else return;
      event.preventDefault();
      paint();
      const active = list.children[selected];
      if (active && active.scrollIntoView) active.scrollIntoView({ block: "nearest" });
    });
    Studio.ui.render(handle.body, input, list);
    filter();
    input.focus();
  }

  function escapeRegExp(value) {
    return String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function declarationFor(match, query, exact) {
    const symbols = Studio.symbols
      ? Studio.symbols.extract(match.text || "", "", match.path || "") : [];
    const needle = String(query || "").toLowerCase();
    if (exact) {
      return symbols.find(item => item.name === query
        || item.name.endsWith(`#${query}`)) || null;
    }
    return symbols.find(item => item.name.toLowerCase() === needle)
      || symbols.find(item => item.name.toLowerCase().includes(needle)) || null;
  }

  function caretWord() {
    const project = activeProject();
    const tab = activeTab(project);
    if (!project || !tab || tab.kind !== "text" || !tab.editor) {
      return { project, tab, word: "" };
    }
    return { project, tab, word: String(tab.editor.wordAtCursor() || "").trim() };
  }

  function dialogOpen() {
    return Boolean(typeof document !== "undefined" && document.querySelector
      && document.querySelector("dialog[open]"));
  }

  function goToDefinition() {
    const { project, tab, word } = caretWord();
    if (!project || !tab || !word) {
      Studio.toast("Put the caret on a symbol first.", "info");
      return;
    }
    const local = outlineFor(tab).find(symbol => symbol.name === word);
    if (local) {
      gotoSymbol(project, tab, local);
      return;
    }
    openProjectCodePicker("definition", word);
  }

  function findReferences() {
    const { project, tab, word } = caretWord();
    if (!project || !tab || !word) {
      Studio.toast("Put the caret on a symbol first.", "info");
      return;
    }
    openProjectCodePicker("references", word);
  }

  function openProjectCodePicker(kind = "symbols", initial = "") {
    const project = activeProject();
    if (!project) {
      Studio.toast("Open a project first.", "info");
      return;
    }
    const references = kind === "references";
    const definition = kind === "definition";
    const title = references ? "Find references" : definition
      ? "Go to definition" : "Go to symbol in project";
    const handle = Studio.overlay.modal({
      key: `ide-code-${kind}`, title,
      subtitle: "Searches saved files. Arrow keys choose; Enter opens.",
      narrow: false,
    });
    if (handle.reused) return;
    const input = h("input", {
      type: "search", value: initial,
      placeholder: references || definition ? "Symbol…" : "Symbol name…",
      "aria-label": title, role: "combobox", "aria-expanded": "true",
      "aria-controls": "ide-code-results", autocomplete: "off", spellcheck: false,
    });
    const list = h("div", {
      class: "ide-quick-list", id: "ide-code-results", role: "listbox",
      "aria-label": "Matching symbols",
    });
    let rows = [];
    let selected = 0;
    let token = 0;
    let timer = null;

    function paint(message) {
      Studio.ui.render(list);
      if (message) {
        list.append(h("p", { class: "muted tiny", text: message }));
        input.removeAttribute("aria-activedescendant");
        return;
      }
      if (!rows.length) {
        list.append(h("p", { class: "muted tiny", text: "No matches." }));
        input.removeAttribute("aria-activedescendant");
        return;
      }
      selected = Math.max(0, Math.min(selected, rows.length - 1));
      rows.forEach((row, index) => {
        list.append(h("button", {
          id: `ide-code-option-${index}`,
          class: `ide-quick-row${index === selected ? " active" : ""}`,
          type: "button", role: "option", "aria-selected": String(index === selected),
          onclick: () => choose(index),
        }, h("span", { class: "ide-outline-kind", text: row.kind }),
          h("span", { class: "grow truncate", text: row.label }),
          h("span", { class: "muted tiny truncate", text: row.where })));
      });
      input.setAttribute("aria-activedescendant", `ide-code-option-${selected}`);
    }

    function choose(index) {
      const row = rows[index];
      if (!row) return;
      handle.close();
      openFile(row.path, row.line);
    }

    async function search() {
      const query = input.value.trim();
      const minimum = references || definition ? 1 : 2;
      if (query.length < minimum) {
        rows = [];
        paint(`Type at least ${minimum} character${minimum === 1 ? "" : "s"}.`);
        return;
      }
      const current = ++token;
      paint("Searching…");
      try {
        const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/search`, {
          body: {
            query: references
              ? `(^|[^A-Za-z0-9_$])${escapeRegExp(query)}([^A-Za-z0-9_$]|$)`
              : query,
            regex: references,
            max_results: 300,
          },
        });
        if (current !== token) return;
        const entries = [];
        for (const match of data.matches || []) {
          if (!match || !match.path) continue;
          if (references) {
            entries.push({
              kind: "ref", label: oneLine(match.text || "", 110),
              where: `${match.path}:${match.line}`, path: match.path, line: match.line,
            });
            continue;
          }
          const symbol = declarationFor(match, query, definition);
          if (!symbol) continue;
          entries.push({
            kind: outlineKind(symbol), label: symbol.name,
            where: `${match.path}:${match.line}`, path: match.path, line: match.line,
          });
        }
        rows = entries;
        selected = 0;
        if (definition && rows.length === 1) {
          choose(0);
          return;
        }
        paint();
        if (!rows.length) {
          paint(definition ? `No definition found for “${query}”.`
            : `No symbol matches “${query}”.`);
        }
      } catch (error) {
        if (current !== token) return;
        rows = [];
        paint(error.message);
      }
    }

    input.addEventListener("input", () => {
      token += 1;
      clearTimeout(timer);
      timer = setTimeout(search, 180);
    });
    input.addEventListener("keydown", event => {
      if (event.key === "ArrowDown") selected = Math.min(Math.max(0, rows.length - 1), selected + 1);
      else if (event.key === "ArrowUp") selected = Math.max(0, selected - 1);
      else if (event.key === "Home") selected = 0;
      else if (event.key === "End") selected = Math.max(0, rows.length - 1);
      else if (event.key === "Enter") { event.preventDefault(); choose(selected); return; }
      else return;
      event.preventDefault();
      paint();
      const active = list.children[selected];
      if (active && active.scrollIntoView) active.scrollIntoView({ block: "nearest" });
    });
    Studio.ui.render(handle.body, input, list);
    if (initial) void search();
    else paint("Type a symbol name to search the whole project.");
    input.focus();
  }

  function closeMention(project) {
    if (!project || !project.mention) return;
    project.mention.handle.close();
    project.mention = null;
  }

  function openMention(project, start, query) {
    closeMention(project);
    const input = h("input", { type: "search", value: query || "", placeholder: "Search files to mention…", "aria-label": "Mention a file" });
    const list = h("div", { class: "ide-mention-list" });
    const panel = h("div", { class: "popover ide-mention", role: "dialog", "aria-label": "Mention a file" }, input, list);
    document.body.append(panel);
    let results = [];
    let timer = null;
    let token = 0;

    async function search() {
      const current = ++token;
      try {
        const data = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/files`
          + Studio.query({ query: input.value.trim(), limit: 16 }));
        if (current !== token) return;
        results = data.files || [];
        Studio.ui.render(list);
        if (!results.length) {
          list.append(h("p", { class: "muted tiny", text: "No file matches." }));
          return;
        }
        for (const row of results) {
          list.append(h("button", {
            class: "ide-quick-row", type: "button",
            onclick: () => choose(row.path),
          }, icon("file", "small"), h("span", { class: "grow truncate", text: row.path })));
        }
      } catch (error) {
        if (current !== token) return;
        Studio.ui.render(list, h("p", { class: "muted tiny", text: error.message }));
      }
    }

    function choose(path) {
      const message = $("ide-message");
      const value = message.value;
      const caret = Math.max(start, message.selectionStart ?? value.length);
      message.value = `${value.slice(0, start)}${path}${value.slice(caret)}`;
      message.selectionStart = start + path.length;
      message.selectionEnd = message.selectionStart;
      addContextPath(project, path);
      closeMention(project);
      message.focus();
      message.dispatchEvent(new Event("input", { bubbles: true }));
    }

    input.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(search, 160);
    });
    input.addEventListener("keydown", event => {
      if (event.key === "Enter") {
        event.preventDefault();
        if (results.length) choose(results[0].path);
      } else if (event.key === "Escape") {
        event.preventDefault();
        closeMention(project);
      }
    });
    const handle = Studio.overlay.float(panel, $("ide-message"), {
      remove: true, onClose: () => { if (project.mention) project.mention = null; },
    });
    project.mention = { handle };
    search();
    input.focus();
  }

  function codeFence(source) {
    const runs = String(source || "").match(/`+/g) || [];
    let size = 3;
    for (const run of runs) size = Math.max(size, run.length + 1);
    return "`".repeat(size);
  }

  function insertEditorSelection() {
    const project = activeProject();
    const tab = project && activeTab(project);
    if (!tab || !tab.editor) {
      Studio.toast("Open a code file in the editor first.", "info");
      return;
    }
    const start = tab.editor.input.selectionStart;
    const end = tab.editor.input.selectionEnd;
    if (start === end) {
      Studio.toast("Select the code to insert in the editor first.", "info");
      return;
    }
    const selected = tab.editor.value.slice(start, end);
    if (!selected.trim()) {
      Studio.toast("The selection is empty.", "info");
      return;
    }
    if (selected.length > MAX_INSERTED_SELECTION) {
      Studio.toast(`Insert at most ${format.compact(MAX_INSERTED_SELECTION)} characters; select a smaller block.`, "info");
      return;
    }
    const language = String(tab.language || "").replace(/[^\w+#.-]/g, "").slice(0, 40);
    const fence = codeFence(selected);
    const snippet = `From ${tab.path}:\n${fence}${language}\n${selected}\n${fence}`;
    const input = $("ide-message");
    const at = input.selectionStart === undefined ? input.value.length : input.selectionStart;
    const insertionEnd = input.selectionEnd === undefined ? at : input.selectionEnd;
    const before = input.value.slice(0, at);
    const prefix = before && !/\n\s*$/.test(before) ? "\n\n" : "";
    input.setRangeText(`${prefix}${snippet}\n`, at, insertionEnd, "end");
    onComposerInput();
    input.focus();
  }

  const MAX_ATTACHMENTS = 8;
  const MAX_ATTACHMENT_BYTES = 4_000_000;
  const MAX_ATTACHMENT_DATA_CHARS = 4_000_000;
  const MAX_ATTACHMENTS_TOTAL_DATA = 8_000_000;
  const MAX_ATTACHMENT_TEXT_BYTES = 512_000;
  const MAX_ATTACHMENT_TOTAL_TEXT_CHARS = 1_000_000;
  const IMAGE_MIMES = {
    png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg",
    webp: "image/webp", gif: "image/gif",
  };
  const TEXT_EXTENSIONS = new Set([
    "txt", "text", "md", "markdown", "csv", "tsv", "json", "jsonc", "yaml", "yml",
    "toml", "ini", "cfg", "conf", "env", "html", "htm", "css", "scss", "sass", "less",
    "js", "jsx", "mjs", "cjs", "ts", "tsx", "py", "rb", "php", "go", "rs", "java",
    "kt", "kts", "c", "h", "cpp", "cc", "hpp", "cs", "swift", "dart", "lua", "r",
    "sql", "sh", "bash", "zsh", "fish", "ps1", "bat", "xml", "svg", "vue", "svelte",
    "astro", "graphql", "gql", "proto", "tf", "hcl", "nix", "tex", "log", "diff", "patch",
  ]);

  function readDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error(`Could not read ${file.name || "the file"}.`));
      reader.readAsDataURL(file);
    });
  }

  function isTextAttachment(file) {
    const mime = String(file.type || "").toLowerCase();
    if (/^text\//.test(mime)) return true;
    if (["application/json", "application/xml", "application/javascript",
      "application/x-yaml", "application/toml"].includes(mime)) return true;
    const name = String(file.name || "").toLowerCase();
    const extension = name.includes(".") ? name.split(".").pop() : name;
    if (TEXT_EXTENSIONS.has(extension)) return true;
    return !mime && Number(file.size) <= MAX_ATTACHMENT_TEXT_BYTES;
  }

  function imageMimeFor(name, mime) {
    const declared = String(mime || "").toLowerCase();
    if (declared === "image/jpg") return "image/jpeg";
    if (Object.values(IMAGE_MIMES).includes(declared)) return declared;
    const extension = String(name || "").toLowerCase().split(".").pop();
    return IMAGE_MIMES[extension] || "";
  }

  function attachmentTotals(project) {
    let imageChars = 0;
    let textChars = 0;
    for (const item of project.attachments || []) {
      if (item.kind === "image") imageChars += String(item.data_url || "").length;
      else textChars += String(item.text || "").length;
    }
    return { imageChars, textChars };
  }

  async function addAttachmentFiles(project, files) {
    const list = Array.from(files || []);
    if (!project || !list.length) return;
    const room = Math.max(0, MAX_ATTACHMENTS - (project.attachments || []).length);
    if (!room) {
      Studio.toast(`A message can carry at most ${MAX_ATTACHMENTS} attachments.`, "info");
      return;
    }
    if (list.length > room) {
      Studio.toast(`Attaching ${room} of ${list.length} files; the limit is ${MAX_ATTACHMENTS}.`, "info");
    }
    for (const file of list.slice(0, room)) {
      const name = file.name || "attachment";
      const imageMime = imageMimeFor(name, file.type);
      if (imageMime) {
        if (!file.size) {
          Studio.toast(`${name} is empty, so there is nothing to preview.`, "error");
          continue;
        }
        if (file.size > MAX_ATTACHMENT_BYTES) {
          Studio.toast(`${name} is larger than 4 MB.`, "error");
          continue;
        }
        try {
          let dataUrl = await readDataUrl(file);
          const comma = dataUrl.indexOf(",");
          if (comma < 0) throw new Error(`Could not read ${name} as an image.`);
          if (!/^data:image\//i.test(dataUrl)) {
            dataUrl = `data:${imageMime};base64,${dataUrl.slice(comma + 1)}`;
          }
          const totals = attachmentTotals(project);
          if (dataUrl.length > MAX_ATTACHMENT_DATA_CHARS) {
            Studio.toast(`${name} is too large after encoding; use an image under 3 MB.`, "error");
            continue;
          }
          if (totals.imageChars + dataUrl.length > MAX_ATTACHMENTS_TOTAL_DATA) {
            Studio.toast("Attached images must total less than 8 MB.", "error");
            continue;
          }
          project.attachments.push({
            id: `image-${Date.now()}-${project.attachments.length}`,
            name, kind: "image", mime: imageMime, size: file.size, data_url: dataUrl,
          });
        } catch (error) {
          Studio.toast(error.message, "error");
        }
        continue;
      }
      if (!isTextAttachment(file)) {
        Studio.toast(`Skipped ${name}: attach images or text/code files.`, "info");
        continue;
      }
      if (file.size > MAX_ATTACHMENT_TEXT_BYTES) {
        Studio.toast(`${name} is too large to attach as text (limit 512 KB).`, "error");
        continue;
      }
      try {
        const text = await file.text();
        if (!text.trim()) {
          Studio.toast(`${name} is empty, so there is nothing to attach.`, "info");
          continue;
        }
        if (text.includes("\u0000")) {
          Studio.toast(`Skipped ${name}: it looks like a binary file.`, "info");
          continue;
        }
        if (attachmentTotals(project).textChars + text.length > MAX_ATTACHMENT_TOTAL_TEXT_CHARS) {
          Studio.toast("Attached text files must total less than 1,000,000 characters.", "error");
          continue;
        }
        project.attachments.push({
          id: `file-${Date.now()}-${project.attachments.length}`,
          name, kind: "text", mime: file.type || "text/plain", size: file.size,
          text: text.slice(0, 200_000),
        });
      } catch (error) {
        Studio.toast(`Could not read ${name}.`, "error");
      }
    }
    renderAttachments(project);
  }

  function chooseAttachments(project) {
    const input = h("input", { type: "file", multiple: true, class: "hidden" });
    input.addEventListener("change", () => {
      void addAttachmentFiles(project, input.files);
      input.remove();
    });
    document.body.append(input);
    input.click();
  }

  /* The composer's @-mention is the whitespace-delimited token ending at the
     caret. Scanning backwards over that token avoids copying the entire draft
     prefix on every keystroke (``value.slice(0, caret)`` was O(draft)). */
  function mentionAt(value, caret) {
    if (!value || caret <= 0) return null;
    let index = caret;
    while (index > 0 && !isWhitespaceAt(value, index - 1)) index -= 1;
    if (index >= caret) return null;
    if (value.charCodeAt(index) !== 64) return null;
    const at = value.indexOf("@", index + 1);
    if (at >= 0 && at < caret) return null;
    return { start: index, query: value.slice(index + 1, caret) };
  }

  function onComposerInput() {
    const project = activeProject();
    const input = $("ide-message");
    if (!project || !input) return;
    resizeComposerHeight(project, false, true);
    project.draft = input.value;
    project.budgetLocked = false;
    updateBudgetMeter(project, input.value);
    updateSendButton(project);
    const caret = input.selectionStart || 0;
    const mention = mentionAt(input.value, caret);
    if (mention && state.viewActive) {
      // Replace the trigger "@" and the query, not just the query, so choosing
      // a file inserts its path instead of leaving a stray "@" in the message.
      hideSlashMenu(project);
      if (!project.mention) openMention(project, mention.start, mention.query);
    } else if (project.mention) {
      closeMention(project);
    }
    const slash = /^\/([^\s\n]*)$/.exec(input.value);
    if (slash && state.viewActive) showSlashMenu(project, slash[1]);
    else hideSlashMenu(project);
  }

  /* Put a preset in the composer so the user can edit before sending. */
  function applyPrompt(text, promptMode) {
    const input = $("ide-message");
    input.value = text;
    if (promptMode && promptMode !== modeFor(activeProject())) {
      setAgentMode(promptMode);
    }
    onComposerInput();
    input.focus();
  }

  const SLASH_COMMANDS = [
    { name: "/compact", label: "Compact context",
      hint: "Consolidate older turns into a recap", keywords: "context tokens summary" },
    { name: "/new", label: "New conversation",
      hint: "Start a fresh thread in this project", keywords: "chat thread reset" },
    { name: "/summary", label: "New thread from summary",
      hint: "Continue this conversation from a recap", keywords: "recap fork continue" },
    { name: "/help", label: "Keyboard shortcuts",
      hint: "Show the IDE shortcut reference", keywords: "keys commands reference" },
  ];

  function slashMatches(query) {
    const needle = String(query || "").toLowerCase();
    if (!needle) return SLASH_COMMANDS.slice();
    return SLASH_COMMANDS.filter(command =>
      command.name.toLowerCase().includes(needle)
      || command.label.toLowerCase().includes(needle)
      || command.hint.toLowerCase().includes(needle)
      || (command.keywords || "").includes(needle));
  }

  function hideSlashMenu(project) {
    const root = $("ide-slash-menu");
    if (!root) return;
    if (!root.classList.contains("hidden")) root.classList.add("hidden");
    if (root.childElementCount) Studio.ui.render(root);
    const input = $("ide-message");
    if (input && input.hasAttribute && input.hasAttribute("aria-activedescendant")) {
      input.removeAttribute("aria-activedescendant");
    }
    if (project) {
      project.slashItems = [];
      project.slashIndex = 0;
      project.slashQuery = "";
      project.slashKey = "";
    }
  }

  function renderSlashMenu(project) {
    const root = $("ide-slash-menu");
    if (!root) return;
    const items = project.slashItems || [];
    if (!items.length) {
      hideSlashMenu(project);
      return;
    }
    const active = Math.max(0, Math.min(project.slashIndex || 0, items.length - 1));
    project.slashIndex = active;
    const key = `${project.id}\u0000${active}\u0000${items.map(item => item.name).join(",")}`;
    if (project.slashKey === key && root.childElementCount === items.length
        && !root.classList.contains("hidden")) return;
    project.slashKey = key;
    root.classList.remove("hidden");
    Studio.ui.render(root);
    items.forEach((item, index) => {
      root.append(h("button", {
        id: `ide-slash-option-${index}`,
        class: `ide-slash-item${index === active ? " active" : ""}`,
        type: "button", role: "option", "aria-selected": String(index === active),
        title: item.hint,
        onmousedown: event => event.preventDefault(),
        onclick: () => chooseSlashCommand(project, item),
      }, h("code", { class: "ide-slash-code", text: item.name }),
         h("span", { class: "ide-slash-hint", text: item.hint })));
    });
    const input = $("ide-message");
    if (input) input.setAttribute("aria-activedescendant", `ide-slash-option-${active}`);
  }

  function showSlashMenu(project, query) {
    const items = slashMatches(query);
    if (!items.length) {
      hideSlashMenu(project);
      return;
    }
    if (project.slashQuery !== query) {
      project.slashQuery = query;
      project.slashIndex = 0;
    }
    project.slashItems = items;
    if (!Number.isInteger(project.slashIndex) || project.slashIndex < 0
        || project.slashIndex >= items.length) project.slashIndex = 0;
    renderSlashMenu(project);
  }

  function moveSlashSelection(project, delta) {
    const items = project.slashItems || [];
    if (!items.length) return;
    const current = Number.isInteger(project.slashIndex) ? project.slashIndex : 0;
    project.slashIndex = ((current + delta) % items.length + items.length) % items.length;
    renderSlashMenu(project);
    const root = $("ide-slash-menu");
    const active = root && root.children[project.slashIndex];
    if (active && typeof active.scrollIntoView === "function") {
      active.scrollIntoView({ block: "nearest" });
    }
  }

  function chooseSlashCommand(project, item) {
    if (!item) return;
    hideSlashMenu(project);
    void handleComposerCommand(project, item.name, isActive(project) ? $("ide-message") : null);
  }

  function clearComposerAfterCommand(project, input, options = {}) {
    hideSlashMenu(project);
    if (!input || options.message !== undefined) return;
    input.value = "";
    project.draft = "";
    project.composerExpanded = false;
    updateComposerExpand(project);
    onComposerInput();
  }

  async function compactProject(project, options = {}) {
    if (!project || !project.session || !project.session.id) {
      Studio.toast("Send a message before compacting this conversation.", "info");
      return false;
    }
    if (project.running) {
      Studio.toast("Stop the active run before compacting this conversation.", "info");
      return false;
    }
    if (project.sending) {
      Studio.toast("Wait for the current message to start before compacting this conversation.", "info");
      return false;
    }
    const input = options.input || null;
    if (input && options.message === undefined) {
      input.value = "";
      project.draft = "";
      project.composerExpanded = false;
      hideSlashMenu(project);
      updateComposerExpand(project);
      onComposerInput();
    }
    const budget = project.preview && project.preview.budget;
    const model = options.model || (budget && budget.model && budget.model.id)
      || project.model || state.model || "";
    try {
      const result = await api(`/api/ide/sessions/${encodeURIComponent(project.session.id)}/consolidate`, {
        body: { model },
      });
      Studio.toast(result.message || (result.consolidated
        ? "Context compacted." : "Nothing to compact yet."),
      result.consolidated ? "success" : "info");
      if (result.consolidated) {
        await loadSession(project, project.session.id, { quiet: true });
        await loadContextPreview(project, undefined, { refresh: true }).catch(() => null);
        renderCompactBanner(project);
      }
      return Boolean(result.consolidated);
    } catch (error) {
      Studio.toast(error.message, "error");
      return false;
    }
  }

  function compactBannerInfo(project, draft, liveOverride) {
    if (!project || !project.session || !project.session.id) return null;
    const live = liveOverride !== undefined ? liveOverride : liveBudget(project, draft);
    const budget = live && live.budget ? live.budget : (project.preview && project.preview.budget);
    if (!budget) return null;
    const percent = Number(live ? live.percent : budget.percent) || 0;
    const threshold = Number(budget.auto_consolidate_percent) || 80;
    const warnings = Array.isArray(budget.warnings) ? budget.warnings : [];
    const urgent = warnings.some(item => item && (item.tone === "danger" || item.tone === "warning"));
    const near = percent >= Math.max(0, threshold - 5);
    if (percent < threshold && !urgent && !near) return null;
    const bracket = Math.floor(percent / 10);
    const dismissed = project.compactDismissed;
    if (dismissed && dismissed.sessionId === project.session.id
        && bracket <= dismissed.bracket) return null;
    return { percent, threshold, bracket, urgent: urgent || percent >= threshold };
  }

  function renderCompactBanner(project, draft, liveOverride) {
    if (!project || !isActive(project)) return;
    const root = $("ide-compact-banner");
    if (!root) return;
    const info = compactBannerInfo(project, draft, liveOverride);
    if (!info) {
      if (!root.classList.contains("hidden")) {
        root.classList.add("hidden");
        Studio.ui.render(root);
      }
      project.compactBannerKey = "";
      return;
    }
    const signature = `${project.id}\u0000${project.session.id}\u0000${Math.round(info.percent)}`
      + `\u0000${info.threshold}\u0000${project.running ? 1 : 0}\u0000${project.sending ? 1 : 0}`;
    if (project.compactBannerKey === signature && !root.classList.contains("hidden")
        && root.childElementCount) return;
    project.compactBannerKey = signature;
    root.classList.remove("hidden");
    Studio.ui.render(root,
      h("span", { class: "grow",
        text: `Context is ${format.percent(info.percent)} full; auto-compact starts at ${info.threshold}%.` }),
      Studio.ui.button("Compact now", {
        small: true, disabled: Boolean(project.running || project.sending),
        title: project.running ? "Stop the run before compacting" : "Consolidate older turns now",
        onclick: async () => {
          await compactProject(project);
          renderCompactBanner(project);
        },
      }),
      Studio.ui.button("New from summary", {
        small: true, disabled: Boolean(project.running || project.sending),
        title: "Start a new thread from this conversation's summary",
        onclick: () => { void continueSession(project, project.session.id); },
      }),
      h("button", {
        class: "icon-button small", type: "button",
        "aria-label": "Dismiss compact reminder",
        title: "Dismiss until the context grows further",
        onclick: () => {
          project.compactDismissed = {
            sessionId: project.session && project.session.id, bracket: info.bracket,
          };
          renderCompactBanner(project);
        },
      }, icon("x", "small")));
  }

  async function handleComposerCommand(project, content, input, options = {}) {
    if (!content.startsWith("/")) return null;
    const command = content.split(/\s+/, 1)[0].toLowerCase();
    if (!SLASH_COMMANDS.some(item => item.name === command)) return null;
    if (command === "/compact") {
      return await compactProject(project, { input, message: options.message });
    }
    if (command === "/new") {
      if (project.running) {
        Studio.toast("Stop the active run before starting a new conversation.", "info");
        return false;
      }
      if (project.sending) {
        Studio.toast("Wait for the current message to start before starting a new conversation.", "info");
        return false;
      }
      clearComposerAfterCommand(project, input, options);
      newSession(project);
      return true;
    }
    if (command === "/summary") {
      if (!project.session || !project.session.id) {
        Studio.toast("Send a message before continuing from a summary.", "info");
        return false;
      }
      if (project.running) {
        Studio.toast("Stop the active run before continuing from a summary.", "info");
        return false;
      }
      clearComposerAfterCommand(project, input, options);
      await continueSession(project, project.session.id);
      return true;
    }
    if (command === "/help") {
      clearComposerAfterCommand(project, input, options);
      showIdeShortcuts();
      return true;
    }
    return null;
  }

  /* -- sending, stopping and reverting ------------------------------------- */
  async function sendMessage(options = {}) {
    const project = options.project || activeProject();
    if (!project) return;
    const input = isActive(project) ? $("ide-message") : null;
    const content = String(options.message !== undefined
      ? options.message : (input ? input.value : "")).trim();
    if (!content) return false;
    if (isActive(project)) hideSlashMenu(project);
    if (content.startsWith("/")) {
      const outcome = await handleComposerCommand(project, content, input, options);
      if (outcome !== null) return outcome;
    }
    const attachments = Array.isArray(options.attachments)
      ? options.attachments : (project.attachments || []).slice();
    if (project.running && options.immediate && !project.immediate) {
      const item = { message: content, attachments: attachments.slice(), steering: false };
      if (input && options.message === undefined) {
        input.value = "";
        project.draft = "";
        project.composerExpanded = false;
        project.attachments = [];
        updateComposerExpand(project);
      }
      project.immediate = item;
      setStatus(project, "Stopping the current run to send your message now…");
      renderCompose(project);
      const stopped = await stopRun(project, { quiet: true });
      if (!stopped && project.running && project.immediate === item) {
        setStatus(project, "The run could not be stopped; your message will send when it finishes.");
      }
      if (!project.running && project.immediate === item) {
        project.immediate = null;
        const sent = await sendMessage({ project, message: item.message,
          attachments: item.attachments, force: true, queued: true });
        if (!sent) {
          project.queue.unshift(item);
          renderQueue(project);
        }
      }
      return true;
    }
    if (project.running && !options.force) {
      project.queue.push({ message: content, attachments, steering: false });
      if (input && options.message === undefined) {
        input.value = "";
        project.draft = "";
        project.composerExpanded = false;
        project.attachments = [];
        updateComposerExpand(project);
      }
      renderCompose(project);
      return true;
    }
    if (project.sending) return false;
    project.sending = true;
    if (isActive(project)) updateSendButton(project);
    try {
      if (project.voice) stopDictation(project, true);
      try {
        if (project.open.some(tab => tab.dirty && !tab.readonly && !tab.partial)) {
          setStatus(project, "Saving open files before the agent reads them…");
          await saveAllDirty(project);
        }
      } catch (error) {
        Studio.toast(`Open files could not be saved: ${error.message}`, "error");
        setStatus(project, "Save or reload the open files before asking the agent.");
        return false;
      }
      const body = {
        message: content,
        mode: modeFor(project),
        model: project.model || state.model
          || (isActive(project) ? $("ide-model").value : "") || "",
        profile: project.profile || "",
        active_file: project.activePath || "",
        context_files: project.open.map(tab => tab.path)
          .filter(path => path !== project.activePath).slice(0, 4),
        context: sessionContext(project),
        auto_continue: true,
        autonomous: Boolean(project.autonomous),
        effort: project.effort || "",
        fast: Boolean(project.fast),
        attachments,
      };
      if (options.rewindTo !== undefined && options.rewindTo !== null) {
        body.rewind_to = options.rewindTo;
      }
      if (project.session && project.session.id) body.session_id = project.session.id;
      project.lastPrompt = content;
      project.followOutput = true;
      try {
        const result = await api(`/api/ide/workspaces/${encodeURIComponent(project.id)}/runs`, { body });
        if (!viewAlive(project)) return;
        if (!project.session || !project.session.id) {
          project.session = { id: result.session.id, title: result.session.title, transcript: [], changes: {},
            mode: result.session.mode || body.mode };
          project.renderLimit = MAX_RENDERED_ENTRIES;
        }
        project.session.id = result.session.id;
        project.sessionId = result.session.id;
        project.session.mode = result.session.mode || body.mode;
        rememberTabMode(project, project.session.mode);
        updateSessionSummary(project, result.session);
        project.attachments = [];
        if (isActive(project)) {
          cancelTitleEdit();
          $("ide-session-title").textContent = result.session.title || "Conversation";
          const entry = { role: "user", text: content };
          if (attachments.length) entry.attachments = attachments;
          appendEntry(project, entry);
          if (input && input.value.trim() === content) {
            input.value = "";
            project.composerExpanded = false;
          }
          // Keep a draft the reader typed while the request was in flight.
          if (project.draft.trim() === content) project.draft = "";
          renderPlan(project);
          renderSessions(project);
          renderContext(project);
          renderCompose(project);
        } else if (project.session) {
          if (project.draft.trim() === content) project.draft = "";
          project.session.transcript.push({ role: "user", text: content, attachments });
        }
        rememberProject(project);
        followRun(project, result.run.id, 0);
        setStatus(project, "The agent is inspecting the project…");
        return true;
      } catch (error) {
        Studio.toast(error.message, "error");
        if (isActive(project)) updateWorkspaceState();
        return false;
      }
    } finally {
      project.sending = false;
      if (viewAlive(project) && isActive(project)) updateSendButton(project);
    }
  }

  async function drainQueue(project) {
    if (!project || project.running || project.sending || project.immediate
      || !(project.queue || []).length) return;
    const item = project.queue.shift();
    renderQueue(project);
    const sent = await sendMessage({ project, message: item.message,
      attachments: item.attachments, force: true, queued: true });
    if (!sent) {
      project.queue.unshift(item);
      renderQueue(project);
    }
  }

  async function stopTool(project, entry) {
    if (!project || !project.runId || !entry || !entry.call || entry.stopping) return;
    entry.stopping = true;
    const repaint = () => {
      const pending = project.pendingTools && project.pendingTools.get(entry.call);
      if (pending && pending.card && pending.card.isConnected && isActive(project)) {
        const next = renderToolEntry(entry, true);
        pending.card.replaceWith(next);
        pending.card = next;
      }
    };
    repaint();
    try {
      await api(`/api/ide/runs/${encodeURIComponent(project.runId)}/tools/${encodeURIComponent(entry.call)}/stop`, {
        body: {},
      });
      setStatus(project, "Stopping the command; output so far is kept.");
    } catch (error) {
      entry.stopping = false;
      Studio.toast(error.message, "error");
      repaint();
    }
  }

  async function stopRun(project, options = {}) {
    if (!project || !project.runId) return false;
    const button = isActive(project) ? $("ide-stop") : null;
    if (button) button.disabled = true;
    try {
      await api(`/api/ide/runs/${encodeURIComponent(project.runId)}/cancel`, { body: {} });
      setStatus(project, options.quiet
        ? "Stopping to send your message now…" : "Stopping after the current tool…");
      return true;
    } catch (error) {
      Studio.toast(error.message, "error");
      return false;
    } finally {
      if (button) button.disabled = false;
    }
  }

  async function stopAfterStep(project) {
    if (!project || !project.running || !project.runId) return false;
    try {
      await api(`/api/ide/runs/${encodeURIComponent(project.runId)}/stop-after-step`, { body: {} });
      if (project.runBudget) project.runBudget.stopRequested = true;
      setStatus(project, "Stopping after this step…");
      renderRunStrip(project);
      return true;
    } catch (error) {
      Studio.toast(error.message, "error");
      return false;
    }
  }

  async function switchRunAutonomous(project) {
    if (!project) return false;
    if (project.running && project.runId) {
      try {
        await api(`/api/ide/runs/${encodeURIComponent(project.runId)}/autonomous`, { body: {} });
      } catch (error) {
        Studio.toast(error.message, "error");
        return false;
      }
    }
    project.autonomous = true;
    Studio.store.set(`ide-autonomous-${project.id}`, true);
    if (project.runBudget) project.runBudget.autonomous = true;
    renderCompose(project);
    renderRunStrip(project);
    setStatus(project, "Autonomous mode on.");
    return true;
  }

  async function continueAfterBudget(project, autonomous = false) {
    if (!project || project.running) return false;
    if (autonomous) await switchRunAutonomous(project);
    const sent = await sendMessage({
      project,
      message: "Continue the task from where you stopped. Resume from the current plan and do not restart the survey.",
      attachments: [],
      force: true,
    });
    if (!sent) Studio.toast("Could not start the continuation.", "error");
    return sent;
  }

  async function editMessage(project, entry, article) {
    if (!project || !project.session || project.running) return;
    const transcript = project.session.transcript || [];
    const index = transcript.indexOf(entry);
    if (index < 0 || !isActive(project)) return;
    let host = article || null;
    if (!host) {
      host = Array.from($("ide-transcript").querySelectorAll(".ide-entry.user"))
        .find(node => node.__entry === entry) || null;
    }
    if (!host) return;
    if (typeof inlineEditorClose === "function") inlineEditorClose();
    const bubble = host.querySelector(".ide-bubble.user");
    if (!bubble) return;
    const originalText = entry.text || "";
    const textarea = h("textarea", {
      class: "ide-inline-edit-input", "aria-label": "Edit message",
      placeholder: "Edit your message…",
    });
    textarea.value = originalText;
    const resend = Studio.ui.button("Resend", {
      small: true, kind: "primary", title: "Resend from here (Enter)",
    });
    const cancel = Studio.ui.button("Cancel", {
      small: true, title: "Cancel (Escape)",
    });
    const editor = h("div", { class: "ide-inline-edit" },
      textarea,
      h("div", { class: "ide-inline-edit-actions" },
        h("span", { class: "ide-inline-edit-hint",
          text: "Enter resends · Shift+Enter adds a line · Esc cancels" }),
        cancel, resend));
    let closed = false;
    const close = () => {
      if (closed) return;
      closed = true;
      if (inlineEditorClose === close) inlineEditorClose = null;
      editor.remove();
      bubble.hidden = false;
      host.classList.remove("editing");
    };
    const resize = () => {
      textarea.style.height = "auto";
      textarea.style.height = `${Math.min(220, Math.max(52, textarea.scrollHeight || 52))}px`;
    };
    const submit = async () => {
      if (closed) return;
      const message = textarea.value.trim();
      if (!message) {
        Studio.toast("Write the message before resending.", "info");
        textarea.focus();
        return;
      }
      if (message === originalText.trim()) {
        close();
        return;
      }
      if (project.running) {
        Studio.toast("Stop the run before editing a message.", "info");
        return;
      }
      if (!project.session || project.session.transcript !== transcript
          || transcript[index] !== entry) {
        close();
        Studio.toast("This message changed while you were editing it; reopen the thread and try again.", "info");
        return;
      }
      close();
      const attachments = Array.isArray(entry.attachments) ? entry.attachments : [];
      await sendMessage({ project, message, rewindTo: index, attachments, force: true });
    };
    inlineEditorClose = close;
    bubble.hidden = true;
    host.classList.add("editing");
    host.append(editor);
    textarea.addEventListener("input", resize);
    resend.addEventListener("click", () => { void submit(); });
    cancel.addEventListener("click", close);
    textarea.addEventListener("keydown", event => {
      if (event.isComposing) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        close();
        return;
      }
      if (event.key === "Enter" && !event.shiftKey && !event.altKey
          && !event.ctrlKey && !event.metaKey) {
        event.preventDefault();
        void submit();
      }
    });
    resize();
    textarea.focus();
    if (typeof textarea.setSelectionRange === "function") {
      textarea.setSelectionRange(textarea.value.length, textarea.value.length);
    }
  }


  async function revertSession() {
    const project = activeProject();
    if (!project || !project.session || !project.session.id) return;
    const confirmed = await Studio.confirm({
      title: "Revert this conversation's edits?",
      message: "Every file the agent changed in this conversation is restored to its state before the first edit. Files it created are deleted.",
      confirmLabel: "Revert edits", danger: true,
    });
    if (!confirmed) return;
    const result = await Studio.run(() => api(
      `${sessionUrl(project.session.id)}/revert`, { body: {} },
    ));
    if (!result) return;
    const skipped = result.skipped
      ? ` ${result.skipped} file(s) changed after the agent and were left untouched.` : "";
    if (isActive(project)) {
      const item = Studio.toast(`Restored ${result.restored} file(s) and removed ${result.deleted} created file(s).${skipped}`,
        result.skipped ? "info" : "success");
      if (result.restored || result.deleted) attachUndoAction(item, project);
    }
    for (const tab of [...project.open]) {
      if (tab.dirty) {
        tab.stale = true;
        continue;
      }
      await reloadOpenFile(project, tab.path);
    }
    if (isActive(project)) renderTabs(project);
    await refreshTree(project, { deep: true });
    await loadSession(project, project.session.id, { quiet: true });
  }

  /* -- layout helpers ------------------------------------------------------- */
  function putIcon(id, name) {
    const element = $(id);
    if (element && !element.children.length) element.append(icon(name, "small"));
  }

  function updateLayoutControls(view) {
    if (!view) return;
    if (state.sidebarOpen !== view.sidebar.visible) {
      state.sidebarOpen = view.sidebar.visible;
      Studio.store.set("ide-sidebar", state.sidebarOpen);
    }
    const sidebarOpen = !view.sidebar.collapsed;
    const agentOpen = !view.agent.collapsed;
    const focused = Boolean(state.focusMode);
    $("ide-sidebar-toggle").setAttribute("aria-pressed", String(sidebarOpen));
    $("ide-agent-toggle").setAttribute("aria-pressed", String(agentOpen));
    $("ide-sidebar-toggle").title = view.sidebar.visible ? "Hide explorer (Ctrl+B)"
      : sidebarOpen ? "Explorer folded for space (Ctrl+B)" : "Show explorer (Ctrl+B)";
    $("ide-sidebar-toggle").setAttribute("aria-label", $("ide-sidebar-toggle").title);
    $("ide-agent-toggle").title = view.agent.visible ? "Hide agent panel (Ctrl+Shift+B)"
      : agentOpen ? "Agent panel folded for space (Ctrl+Shift+B)" : "Show agent panel (Ctrl+Shift+B)";
    $("ide-agent-toggle").setAttribute("aria-label", $("ide-agent-toggle").title);
    $("ide-agent-collapse").disabled = !agentOpen;
    const focusButton = $("ide-editor-focus");
    if (focusButton) {
      focusButton.setAttribute("aria-pressed", String(focused));
      focusButton.title = focused
        ? "Exit focus mode (Ctrl+Alt+Z)" : "Focus mode (Ctrl+Alt+Z)";
      focusButton.setAttribute("aria-label", focusButton.title);
    }
    $("ide-sidebar-layout").disabled = false;
    $("ide-agent-layout").disabled = false;
    const mode = view.mode === "auto"
      ? `Auto layout${view.stacked ? ", stacked" : ", side by side"}`
      : view.mode === "stacked" ? "Stacked layout" : "Side-by-side layout";
    $("ide-more").title = `More IDE actions — ${mode}`;
    $("ide-more").setAttribute("aria-label", `More IDE actions: ${mode}`);
  }

  function setupPanels() {
    if (!Studio.panels) return;
    const body = $("ide-body");
    Studio.panels.attach($("ide-sidebar"), {
      id: "ide-sidebar", title: "Explorer", owner: "#ide-view",
      controls: ".ide-sidebar-tools", minWidth: 220, minHeight: 200, collapse: false,
      onFloat() { body.classList.add("sidebar-floating"); },
      onDock() { body.classList.remove("sidebar-floating"); },
    });
    Studio.panels.attach($("ide-agent"), {
      id: "ide-agent", title: "Agent", owner: "#ide-view",
      controls: ".ide-agent-head-actions", minWidth: 300, minHeight: 260, collapse: false,
      onFloat() { body.classList.add("agent-floating"); },
      onDock() { body.classList.remove("agent-floating"); },
    });
    const refresh = () => {
      applyTerminalSide(activeProject());
      applyTeamSide(activeProject());
      if (Studio.browserPanel) Studio.browserPanel.applySide();
    };
    for (const [id, title, controls] of [
      ["ide-browser", "Browser", ".ide-browser-head"],
      ["ide-terminal", "Terminal", ".ide-terminal-head"],
      ["ide-team", "Team", ".ide-terminal-head"],
    ]) {
      Studio.panels.attach($(id), {
        id, title, owner: "#ide-view", controls, minWidth: 240, minHeight: 160,
        onFloat: refresh, onDock: refresh,
      });
    }
    window.addEventListener("resize", refresh, { passive: true });
  }

  function setupLayout() {
    const previous = Studio.store.get("ide-layout", null);
    layout = Studio.split.create({
      root: $("ide-body"),
      key: "ide-layout",
      gap: 6,
      // The panes may grow until the user collapses or resizes them; the
      // computed bound is the container itself, not an arbitrary maximum.
      centerMin: 0,
      centerMinHeight: 0,
      stackAt: 900,
      fallbackWidth: 1200,
      fallbackHeight: 700,
      sidebar: {
        splitter: $("ide-split-sidebar"),
        min: 180, max: Number.MAX_SAFE_INTEGER, defaultSize: 232,
      },
      agent: {
        splitter: $("ide-split-agent"),
        min: 300, max: Number.MAX_SAFE_INTEGER, defaultSize: 360,
        minHeight: 220, maxHeight: Number.MAX_SAFE_INTEGER, defaultHeight: 340,
      },
      onChange: updateLayoutControls,
      onBlocked(name) {
        Studio.toast(name === "sidebar"
          ? "The explorer needs more room: widen the window, reset the layout, or use the layout menu."
          : "The agent panel needs more room: widen the window, stack the panes, or reset the layout.", "info");
      },
    });
    // Keep the pre-layout-preference setting for people upgrading Studio.
    if (!previous) layout.setCollapsed("sidebar", !Studio.store.get("ide-sidebar", true), false);
  }

  function applyPaneSides() {
    const body = $("ide-body");
    if (!body) return;
    body.classList.toggle("panes-swapped", paneSidesSwapped());
    applyTerminalSide(activeProject());
  }

  function paneSidesSwapped() {
    return Boolean(Studio.store.get("ide-panes-swapped", false));
  }

  function terminalDock() {
    return Studio.store.get("ide-terminal-side", "bottom") === "right" ? "right" : "bottom";
  }

  function browserDock() {
    return Studio.store.get("ide-browser-side", "bottom") === "right" ? "right" : "bottom";
  }

  /* Layout moves use the browser's View Transition API when available: the
     panels keep their DOM (and scroll position) while their old and new boxes
     morph.  The registered length properties animate plain resize changes. */
  function withLayoutAnimation(mutate) {
    if (!mutate) return;
    const reduced = window.matchMedia
      && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced || typeof document.startViewTransition !== "function" || layoutAnimating) {
      mutate();
      return;
    }
    layoutAnimating = true;
    try {
      let settled = false;
      let mutated = false;
      let timer = 0;
      const applyNow = () => {
        if (mutated) return;
        mutated = true;
        mutate();
      };
      const done = () => {
        if (settled) return;
        settled = true;
        if (timer) window.clearTimeout(timer);
        // A skipped transition can drop its update callback; never lose the
        // layout change even when the browser declines to animate it.
        applyNow();
        layoutAnimating = false;
      };
      timer = window.setTimeout(done, 700);
      const transition = document.startViewTransition(() => {
        applyNow();
        void document.body.offsetWidth;
      });
      if (transition && transition.finished
          && typeof transition.finished.then === "function") {
        transition.finished.then(done, done);
      } else {
        done();
      }
    } catch (error) {
      layoutAnimating = false;
      mutate();
    }
  }

  function setPaneSides(swapped, options = {}) {
    const next = Boolean(swapped);
    if (next === paneSidesSwapped()) return;
    Studio.store.set("ide-panes-swapped", next);
    withLayoutAnimation(applyPaneSides);
    if (!options.silent) {
      Studio.toast(next ? "Explorer moved right and agent moved left."
        : "Panels restored to their default sides.", "success");
    }
  }

  function setLayoutMode(mode) {
    if (!layout) return;
    const view = layout.read();
    if (!view || view.mode === mode) return;
    withLayoutAnimation(() => layout.setMode(mode));
  }

  function setTerminalDock(side, options = {}) {
    const next = side === "right" ? "right" : "bottom";
    if (next === terminalDock()) return;
    if (next === "right" && teamSide() === "right" && activeProject()
        && activeProject().teamOpen) {
      Studio.store.set("ide-team-side", "bottom");
      applyTeamSide(activeProject());
    }
    Studio.store.set("ide-terminal-side", next);
    withLayoutAnimation(() => applyTerminalSide(activeProject()));
    if (!options.silent) Studio.toast(`Terminal docked at the ${next}.`, "success");
  }

  function setBrowserDock(side, options = {}) {
    const next = side === "right" ? "right" : "bottom";
    if (next === browserDock()) return;
    Studio.store.set("ide-browser-side", next);
    withLayoutAnimation(() => {
      if (Studio.browserPanel) Studio.browserPanel.applySide();
    });
    if (!options.silent) Studio.toast(`Browser docked at the ${next}.`, "success");
  }

  function resizePane(name, value) {
    if (!layout) return;
    layout.setSize(name, value);
  }

  function setTerminalPanelSize(value) {
    const side = terminalDock();
    const right = side === "right";
    const wanted = Number(value);
    const size = clampTerminalSize(right,
      Number.isFinite(wanted) ? wanted : (right ? 420 : 240));
    Studio.store.set(right ? "ide-right-dock-width" : "ide-terminal-height", size);
    paintTerminalSize(right, size);
    paintTerminalGrip(right, size);
  }

  function setBrowserPanelSize(value) {
    if (Studio.browserPanel) Studio.browserPanel.setSize(browserDock(), value);
  }

  function resetPanelSizes() {
    withLayoutAnimation(() => {
      if (layout) layout.reset();
      Studio.store.remove("ide-right-dock-width");
      Studio.store.remove("ide-terminal-height");
      Studio.store.remove("ide-terminal-width");
      Studio.store.remove("ide-browser-width");
      applyTerminalSize();
      if (Studio.browserPanel) Studio.browserPanel.resetSize();
    });
  }

  function togglePaneSides() {
    setPaneSides(!paneSidesSwapped());
  }

  function toggleTerminalDock() {
    setTerminalDock(terminalDock() === "right" ? "bottom" : "right");
  }

  function panelController(id) {
    return Studio.panels ? Studio.panels.get(id) : null;
  }

  function panelFloatItem(id, label) {
    const controller = panelController(id);
    if (!controller) return null;
    return {
      label: controller.floating ? `Dock ${label} back` : `Float ${label}`,
      icon: controller.floating ? "fit" : "external",
      onSelect: () => controller.toggleFloat(),
    };
  }

  function panelCollapseItem(id, label) {
    const controller = panelController(id);
    if (!controller) return null;
    return {
      label: controller.collapsed ? `Expand ${label}` : `Collapse ${label}`,
      icon: "chevron-down",
      onSelect: () => controller.toggleCollapsed(),
    };
  }

  function openPanelControls(anchor, panel) {
    if (!anchor) return;
    const view = layout && layout.read();
    const swapped = paneSidesSwapped();
    const items = [];
    let label = "Panel";
    if (panel === "sidebar") {
      label = "Explorer";
      items.push(
        { heading: "Explorer panel" },
        { label: swapped ? "Move explorer to the left" : "Move explorer to the right",
          icon: swapped ? "chevron-left" : "chevron-right",
          hint: view && view.stacked ? "Side by side only" : null,
          disabled: Boolean(view && view.stacked),
          onSelect: () => setPaneSides(!swapped) },
        "separator",
        { label: "Compact width", icon: "sidebar", hint: "180 px",
          onSelect: () => resizePane("sidebar", 180) },
        { label: "Comfortable width", icon: "sidebar", hint: "232 px",
          onSelect: () => resizePane("sidebar", 232) },
        { label: "Wide", icon: "sidebar", hint: "360 px",
          onSelect: () => resizePane("sidebar", 360) },
        "separator",
        panelFloatItem("ide-sidebar", "explorer"),
        { label: "More layout options…", icon: "layout",
          onSelect: () => openLayoutMenu(anchor) },
        { label: "Hide explorer", icon: "x", hint: "Ctrl+B",
          onSelect: () => togglePane("sidebar") },
      );
    } else if (panel === "agent") {
      label = "Agent";
      const stacked = Boolean(view && view.stacked);
      items.push(
        { heading: "Agent panel" },
        { label: swapped ? "Move agent to the left" : "Move agent to the right",
          icon: swapped ? "chevron-left" : "chevron-right",
          hint: view && view.stacked ? "Side by side only" : null,
          disabled: Boolean(view && view.stacked),
          onSelect: () => setPaneSides(!swapped) },
        { label: "Stack below editor", icon: "table",
          hint: stacked ? "On" : null, onSelect: () => setLayoutMode("stacked") },
        { label: "Show side by side", icon: "sidebar",
          hint: !stacked && view && view.mode === "columns" ? "On" : null,
          onSelect: () => setLayoutMode("columns") },
        "separator",
        { label: stacked ? "Compact height" : "Compact width", icon: "chat",
          hint: stacked ? "240 px" : "300 px",
          onSelect: () => resizePane("agent", stacked ? 240 : 300) },
        { label: stacked ? "Comfortable height" : "Comfortable width", icon: "chat",
          hint: stacked ? "340 px" : "380 px",
          onSelect: () => resizePane("agent", stacked ? 340 : 380) },
        { label: stacked ? "Tall" : "Wide", icon: "chat",
          hint: stacked ? "480 px" : "520 px",
          onSelect: () => resizePane("agent", stacked ? 480 : 520) },
        "separator",
        panelFloatItem("ide-agent", "agent panel"),
        { label: "Hide agent panel", icon: "x", hint: "Ctrl+Shift+B",
          onSelect: () => togglePane("agent") },
      );
    } else if (panel === "browser") {
      label = "Browser";
      const side = browserDock();
      const right = side === "right";
      items.push(
        { heading: "Browser panel" },
        { label: right ? "Dock browser below the editor" : "Dock browser to the right",
          icon: right ? "chevron-down" : "chevron-right",
          onSelect: () => setBrowserDock(right ? "bottom" : "right") },
        "separator",
        { label: right ? "Compact width" : "Compact height", icon: "globe",
          hint: right ? "280 px" : "240 px",
          onSelect: () => setBrowserPanelSize(right ? 280 : 240) },
        { label: right ? "Comfortable width" : "Comfortable height", icon: "globe",
          hint: right ? "420 px" : "360 px",
          onSelect: () => setBrowserPanelSize(right ? 420 : 360) },
        { label: right ? "Wide" : "Tall", icon: "globe",
          hint: right ? "560 px" : "520 px",
          onSelect: () => setBrowserPanelSize(right ? 560 : 520) },
        "separator",
        panelFloatItem("ide-browser", "browser"),
        panelCollapseItem("ide-browser", "browser"),
        { label: "Hide browser", icon: "x",
          onSelect: () => { if (Studio.browserPanel) Studio.browserPanel.hide(); } },
      );
    } else if (panel === "team") {
      label = "Team";
      const side = teamSide();
      const right = side === "right";
      items.push(
        { heading: "Team panel" },
        { label: right ? "Dock team below the editor" : "Dock team to the right",
          icon: right ? "chevron-down" : "chevron-right",
          onSelect: () => setTeamDock(right ? "bottom" : "right") },
        "separator",
        { label: right ? "Compact width" : "Compact height", icon: "phone",
          hint: right ? "280 px" : "180 px",
          onSelect: () => setTeamPanelSize(right ? 280 : 180) },
        { label: right ? "Comfortable width" : "Comfortable height", icon: "phone",
          hint: right ? "380 px" : "320 px",
          onSelect: () => setTeamPanelSize(right ? 380 : 320) },
        { label: right ? "Wide" : "Tall", icon: "phone",
          hint: right ? "560 px" : "460 px",
          onSelect: () => setTeamPanelSize(right ? 560 : 460) },
        "separator",
        panelFloatItem("ide-team", "team panel"),
        panelCollapseItem("ide-team", "team panel"),
        { label: "Hide team panel", icon: "x",
          onSelect: () => toggleTeam(activeProject(), false) },
      );
    } else if (panel === "terminal") {
      label = "Terminal";
      const side = terminalDock();
      const right = side === "right";
      items.push(
        { heading: "Terminal panel" },
        { label: right ? "Dock terminal below the editor" : "Dock terminal to the right",
          icon: right ? "chevron-down" : "chevron-right",
          onSelect: () => setTerminalDock(right ? "bottom" : "right") },
        "separator",
        { label: right ? "Compact width" : "Compact height", icon: "terminal",
          hint: right ? "280 px" : "160 px",
          onSelect: () => setTerminalPanelSize(right ? 280 : 160) },
        { label: right ? "Comfortable width" : "Comfortable height", icon: "terminal",
          hint: right ? "420 px" : "240 px",
          onSelect: () => setTerminalPanelSize(right ? 420 : 240) },
        { label: right ? "Wide" : "Tall", icon: "terminal",
          hint: right ? "560 px" : "380 px",
          onSelect: () => setTerminalPanelSize(right ? 560 : 380) },
        "separator",
        panelFloatItem("ide-terminal", "terminal"),
        panelCollapseItem("ide-terminal", "terminal"),
        { label: "Hide terminal", icon: "x",
          onSelect: () => toggleTerminal(activeProject(), false) },
      );
    } else {
      label = "Editor";
      const mode = view ? view.mode : "auto";
      items.push(
        { heading: "Editor layout" },
        { label: "Auto · stack when narrow", icon: "layout",
          hint: mode === "auto" ? "On" : null, onSelect: () => setLayoutMode("auto") },
        { label: "Side by side", icon: "sidebar",
          hint: mode === "columns" ? "On" : null, onSelect: () => setLayoutMode("columns") },
        { label: "Stacked · agent below", icon: "table",
          hint: mode === "stacked" ? "On" : null, onSelect: () => setLayoutMode("stacked") },
        "separator",
        { label: swapped ? "Restore explorer/agent sides" : "Swap explorer and agent sides",
          icon: "layout", hint: view && view.stacked ? "Side by side only" : null,
          disabled: Boolean(view && view.stacked),
          onSelect: () => setPaneSides(!swapped) },
        { label: terminalDock() === "right" ? "Dock terminal at the bottom"
            : "Dock terminal to the right",
          icon: "terminal", onSelect: toggleTerminalDock },
        { label: browserDock() === "right" ? "Dock browser at the bottom"
            : "Dock browser to the right",
          icon: "globe", onSelect: () => setBrowserDock(browserDock() === "right"
            ? "bottom" : "right") },
        { label: teamSide() === "right" ? "Dock team at the bottom"
            : "Dock team to the right",
          icon: "phone", onSelect: () => setTeamDock(teamSide() === "right"
            ? "bottom" : "right") },
        "separator",
        { label: state.focusMode ? "Exit focus mode" : "Focus mode", icon: "fit",
          hint: "Ctrl+Alt+Z", onSelect: toggleFocusMode },
        { label: "Reset panel layout", icon: "refresh", onSelect: resetPanelSizes },
      );
    }
    Studio.overlay.menu(anchor, items, { label: `${label} panel controls`, align: "end" });
  }

  function openLayoutMenu(anchor) {
    if (!layout) return;
    const view = layout.read();
    if (!view) return;
    const active = mode => (view.mode === mode ? "On" : null);
    const sidebarAuto = !view.sidebar.visible && !view.sidebar.collapsed;
    const agentAuto = !view.agent.visible && !view.agent.collapsed;
    Studio.overlay.menu(anchor, [
      { heading: "Pane layout" },
      { label: "Auto · stack when narrow", icon: "layout", hint: active("auto"),
        onSelect: () => setLayoutMode("auto") },
      { label: "Side by side", icon: "sidebar", hint: active("columns"),
        onSelect: () => setLayoutMode("columns") },
      { label: "Stacked · editor above agent", icon: "table", hint: active("stacked"),
        onSelect: () => setLayoutMode("stacked") },
      "separator",
      { label: Studio.store.get("ide-panes-swapped", false)
          ? "Restore panel sides" : "Swap panel sides",
        icon: "layout", hint: view.stacked ? "Side by side only" : "Explorer right · agent left",
        disabled: view.stacked,
        onSelect: togglePaneSides },
      { label: "Terminal dock", icon: "terminal",
        hint: terminalDock() === "right" ? "Right" : "Bottom",
        onSelect: toggleTerminalDock },
      { label: "Browser dock", icon: "globe",
        hint: browserDock() === "right" ? "Right" : "Bottom",
        onSelect: () => setBrowserDock(browserDock() === "right" ? "bottom" : "right") },
      { label: sidebarAuto ? "Explorer folded for space" : view.sidebar.collapsed ? "Show explorer" : "Hide explorer",
        icon: "sidebar", hint: sidebarAuto ? null : "Ctrl+B", disabled: sidebarAuto,
        title: sidebarAuto ? "Widen the window or reset the layout to make room" : null,
        onSelect: () => togglePane("sidebar") },
      { label: agentAuto ? "Agent panel folded for space" : view.agent.collapsed ? "Show agent panel" : "Hide agent panel",
        icon: "chat", hint: agentAuto ? null : "Ctrl+Shift+B", disabled: agentAuto,
        title: agentAuto ? "Widen the window, stack the panes or reset the layout to make room" : null,
        onSelect: () => togglePane("agent") },
      { label: state.focusMode ? "Exit focus mode" : "Focus mode",
        icon: "fit", hint: state.focusMode ? "On" : "Ctrl+Alt+Z",
        onSelect: toggleFocusMode },
      "separator",
      { label: "Reset panel layout", icon: "refresh", onSelect: resetPanelSizes },
    ], { label: "Layout options", align: "end" });
  }

  /* Secondary toolbar actions live here so the default bar stays short. */
  function chooseAgentProfile(anchor, project) {
    const profiles = (state.info && state.info.profiles) || [];
    const items = [{
      label: "No profile (use the mode defaults)", icon: "check",
      hint: project.profile ? null : "Current",
      onSelect: () => {
        project.profile = "";
        Studio.toast("Agent profile cleared.", "info");
      },
    }];
    if (profiles.length) items.push("separator");
    for (const profile of profiles) {
      items.push({
        label: profile.id, icon: "hand",
        hint: profile.description || (project.profile === profile.id ? "Current" : null),
        onSelect: () => {
          project.profile = profile.id;
          if (profile.model) {
            project.model = profile.model;
            Studio.store.set(`ide-model-${project.id}`, profile.model);
            if (isActive(project)) {
              const select = $("ide-model");
              if (select && Array.from(select.options || []).some(option => option.value === profile.model)) {
                select.value = profile.model;
                state.model = profile.model;
              }
            }
          }
          if (profile.effort !== undefined) {
            project.effort = profile.effort || "";
            Studio.store.set(`ide-effort-${project.id}`, project.effort);
          }
          if (profile.fast !== undefined) {
            project.fast = Boolean(profile.fast);
            Studio.store.set(`ide-fast-${project.id}`, project.fast);
          }
          if (profile.autonomous !== undefined) {
            project.autonomous = Boolean(profile.autonomous);
            Studio.store.set(`ide-autonomous-${project.id}`, project.autonomous);
          }
          renderCompose(project);
          refreshContextPreview(project);
          Studio.toast(`Agent profile: ${profile.id}`, "success");
        },
      });
    }
    if (!profiles.length) {
      items.push({ label: "Define profiles in Settings → agent_profiles", disabled: true });
    }
    Studio.overlay.menu(anchor, items, { label: "Agent profile", align: "end" });
  }

  /* -- remote servers and folders ------------------------------------------ */
  async function waitForRemoteJob(jobId, onUpdate) {
    for (let attempt = 0; attempt < 1440; attempt += 1) {
      const data = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
      const job = data.job;
      if (onUpdate) onUpdate(job);
      if (["completed", "failed", "cancelled"].includes(job.status)) return job;
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    return null;
  }

  function remoteConnectionForm(remote, initial) {
    const protocols = (remote.protocols || []).map(item => [item.id, item.label]);
    const authOptions = [["agent", "SSH agent"], ["key", "Private key file"],
      ["password", "Password"]];
    const name = Studio.form.control({
      type: "text", value: initial.name || "", placeholder: "Build server",
      ariaLabel: "Connection name",
    });
    const protocol = Studio.form.control({
      type: "select", value: initial.protocol || "ssh", options: protocols,
      ariaLabel: "Protocol",
    });
    const host = Studio.form.control({
      type: "text", value: initial.host || "", placeholder: "example.com or 192.0.2.5",
      ariaLabel: "Host", spellcheck: false,
    });
    const port = Studio.form.control({
      type: "number", value: initial.port || "", min: 1, max: 65535,
      placeholder: "default", ariaLabel: "Port",
    });
    const username = Studio.form.control({
      type: "text", value: initial.username || "", placeholder: "deploy",
      ariaLabel: "Username", spellcheck: false,
    });
    const auth = Studio.form.control({
      type: "select", value: initial.auth || "agent", options: authOptions,
      ariaLabel: "SSH authentication",
    });
    const keyPath = Studio.form.control({
      type: "text", value: initial.key_path || "",
      placeholder: "~/.ssh/id_ed25519", spellcheck: false, ariaLabel: "Private key path",
    });
    const password = Studio.form.control({
      type: "password", value: "", autocomplete: "new-password",
      placeholder: initial.has_password ? "Stored; leave blank to keep" : "Password (write-only)",
      ariaLabel: "Password",
    });
    const passphrase = Studio.form.control({
      type: "password", value: "", autocomplete: "new-password",
      placeholder: initial.has_passphrase ? "Stored; leave blank to keep" : "Passphrase (write-only)",
      ariaLabel: "Key passphrase",
    });
    const basePath = Studio.form.control({
      type: "text", value: initial.base_path || "",
      placeholder: ". (login folder) or /srv/app", spellcheck: false,
      ariaLabel: "Remote base folder",
    });
    const knownHosts = Studio.form.control({
      type: "text", value: initial.known_hosts || "",
      placeholder: "~/.ssh/known_hosts", spellcheck: false, ariaLabel: "Known hosts file",
    });
    const timeout = Studio.form.control({
      type: "number", value: initial.timeout || "", min: 1, max: 300,
      placeholder: "15", ariaLabel: "Connection timeout",
    });
    const strict = Studio.form.check({
      label: "Verify host key", key: "strict_host_key",
      value: initial.strict_host_key === undefined ? true : initial.strict_host_key,
    });
    const enabled = Studio.form.check({
      label: "Enabled", key: "enabled",
      value: initial.enabled === undefined ? true : initial.enabled,
    });
    const syncFtp = () => {
      const ftp = ["ftp", "ftps"].includes(protocol.value);
      if (ftp) auth.value = "password";
      auth.disabled = ftp;
    };
    protocol.addEventListener("change", syncFtp);
    syncFtp();
    const hostGrid = h("div", { class: "form-grid three" },
      Studio.ui.field("Protocol", protocol),
      Studio.ui.field("Host", host),
      Studio.ui.field("Port", port, "Defaults: 22 for SSH/SFTP/SCP, 21 for FTP/FTPS."));
    const authGrid = h("div", { class: "form-grid" },
      Studio.ui.field("Username", username),
      Studio.ui.field("Authentication", auth,
        "FTP always uses the password. Password/passphrase SSH needs paramiko; key and agent "
        + "authentication use OpenSSH."));
    const secretGrid = h("div", { class: "form-grid" },
      Studio.ui.field("Password", password), Studio.ui.field("Key passphrase", passphrase));
    const pathGrid = h("div", { class: "form-grid" },
      Studio.ui.field("Private key", keyPath, "Required for key authentication."),
      Studio.ui.field("Remote base folder", basePath,
        "All paths are relative to this folder; it must exist on the server."),
      Studio.ui.field("Known hosts file", knownHosts, "Optional; OpenSSH defaults apply when blank."),
      Studio.ui.field("Timeout (seconds)", timeout));
    const checks = h("div", { class: "row" }, strict, enabled);
    return {
      element: h("div", { class: "stack" },
        hostGrid, authGrid, secretGrid, pathGrid, checks),
      values() {
        const payload = {
          name: name.value.trim(), protocol: protocol.value, host: host.value.trim(),
          username: username.value.trim(), auth: auth.value,
          key_path: keyPath.value.trim(), base_path: basePath.value.trim(),
          known_hosts: knownHosts.value.trim(),
          strict_host_key: strict.querySelector("input").checked,
          enabled: enabled.querySelector("input").checked,
        };
        if (port.value) payload.port = Number(port.value);
        if (timeout.value) payload.timeout = Number(timeout.value);
        if (password.value) payload.password = password.value;
        if (passphrase.value) payload.passphrase = passphrase.value;
        return payload;
      },
    };
  }

  function openRemotePanel() {
    const view = Studio.overlay.modal({
      key: "ide-remote",
      title: "Remote servers and folders",
      subtitle: "SSH, SFTP, SCP, FTP and FTPS. Remote folders open as local-speed mirrored workspaces.",
      wide: true,
    });
    if (view.reused) return;
    const statusLine = h("p", { class: "muted small", role: "status", text: "Loading remote state…" });
    const notice = h("div", { class: "stack" });
    const connectionsHost = h("div", { class: "ide-context-list" });
    const formHost = h("div", { class: "stack" });
    const workspacesHost = h("div", { class: "ide-context-list" });
    const settingsHost = h("details", { class: "ide-context-details" },
      h("summary", { class: "muted tiny", text: "Remote limits and behaviour" }));
    view.body.append(
      notice, statusLine,
      h("h3", { class: "ide-context-heading", text: "Connections" }), connectionsHost,
      formHost,
      h("h3", { class: "ide-context-heading", text: "Remote workspaces" }), workspacesHost,
      settingsHost);
    let remote = null;
    let editing = null;
    let settingsBuilt = false;

    async function refresh() {
      remote = await api("/api/remote");
      paintNotice();
      paintConnections();
      paintWorkspaces();
    }

    function paintNotice() {
      Studio.ui.render(notice);
      if (!remote.enabled) {
        notice.append(h("p", { class: "help",
          text: "Remote access is disabled in Settings (remote.enabled). Connections stay saved but cannot connect." }));
      }
      if (!remote.binaries || !remote.binaries.sftp || !remote.binaries.ssh) {
        notice.append(h("p", { class: "help",
          text: "OpenSSH client tools (ssh/sftp/scp) were not found on PATH. Install OpenSSH or use FTP/FTPS." }));
      }
      if (!remote.binaries || !remote.binaries.paramiko) {
        notice.append(h("p", { class: "help",
          text: "Password or passphrase SSH needs the optional paramiko package (pip install paramiko). Key and ssh-agent connections work with OpenSSH alone." }));
      }
      if (!remote.os_access) {
        notice.append(h("p", { class: "help",
          text: "Remote commands and the agent's remote tools require OS access in Settings (allow_os_access)." }));
      }
    }

    function paintConnections() {
      Studio.ui.render(connectionsHost);
      const connections = remote.connections || [];
      if (!connections.length) {
        connectionsHost.append(h("p", { class: "help",
          text: "No connections yet. Add a server below to browse its files or open a remote folder." }));
      }
      for (const connection of connections) {
        const target = h("div", { class: "muted tiny truncate",
          text: `${connection.protocol}://${connection.username ? `${connection.username}@` : ""}${connection.host}:${connection.port}` });
        const base = h("div", { class: "muted tiny truncate",
          text: `Base: ${connection.base_path || "."}${connection.has_password ? " · password stored" : ""}${connection.has_passphrase ? " · passphrase stored" : ""}` });
        const openButton = Studio.ui.button("Open folder…", { small: true, kind: "primary",
          disabled: connection.enabled === false,
          onclick: event => Studio.run(async () => {
            const path = await Studio.prompt({
              title: `Open a folder on ${connection.name}`,
              label: "Remote folder (relative to base; blank opens the base folder)",
              value: "", placeholder: "project/app", confirmLabel: "Open",
            });
            if (path === null) return;
            statusLine.textContent = `Opening ${path || connection.base_path || "."}…`;
            const opened = await api("/api/remote/workspaces", {
              body: { connection_id: connection.id, path: path.trim(), sync: true },
            });
            if (opened.sync && opened.sync.job) {
              const job = await waitForRemoteJob(opened.sync.job.id, current => {
                const percent = current.progress ? Math.round(current.progress.percent || 0) : 0;
                statusLine.textContent = `${current.stage || "Syncing"} ${percent}%`;
              });
              if (!job) throw new Error("The initial sync did not finish in time.");
              if (job.status !== "completed") throw new Error(job.error || "The initial sync failed.");
            }
            await refresh();
            state.loaded = false;
            await loadOverview({ restore: false });
            await openProject(opened.workspace.id);
            view.close();
            Studio.toast(`Opened remote folder ${opened.workspace.name}.`, "success");
          }, event.currentTarget) });
        const testButton = Studio.ui.button("Test", { small: true,
          onclick: event => Studio.run(async () => {
            statusLine.textContent = `Testing ${connection.name}…`;
            const result = await api(
              `/api/remote/connections/${encodeURIComponent(connection.id)}/test`, { body: {} });
            statusLine.textContent = `${connection.name}: connected in ${Math.round(result.latency_ms)} ms · base ${result.base_path} · ${result.entries} entries`;
            Studio.toast(`${connection.name} is reachable.`, "success");
          }, event.currentTarget) });
        const editButton = Studio.ui.button("Edit", { small: true,
          onclick: () => { editing = connection; buildForm(connection); } });
        const deleteButton = Studio.ui.button("Delete", { small: true, kind: "danger",
          onclick: event => Studio.run(async () => {
            const url = `/api/remote/connections/${encodeURIComponent(connection.id)}`;
            let remove = await Studio.confirm({
              title: `Delete ${connection.name}?`, message: "The saved credentials are removed.",
              confirmLabel: "Delete connection", danger: true,
            });
            if (!remove) return;
            try {
              await api(url, { method: "DELETE" });
            } catch (error) {
              if (error.status !== 409) throw error;
              remove = await Studio.confirm({
                title: "Connection is used by a remote workspace",
                message: `${error.message} Delete it anyway? Mirrored workspaces stay local.`,
                confirmLabel: "Delete anyway", danger: true,
              });
              if (!remove) return;
              await api(url + "?force=1", { method: "DELETE" });
            }
            if (editing && editing.id === connection.id) { editing = null; buildForm(null); }
            await refresh();
            Studio.toast(`Deleted ${connection.name}.`, "success");
          }, event.currentTarget) });
        const badges = h("div", { class: "row" },
          connection.enabled === false ? Studio.ui.badge("disabled", "warning") : null,
          connection.protocol === "ftp" || connection.protocol === "ftps"
            ? Studio.ui.badge(connection.protocol, "accent") : null);
        connectionsHost.append(h("div", { class: "ide-context-row" },
          h("div", { class: "grow" },
            h("div", { class: "row between" }, h("strong", { text: connection.name }), badges),
            target, base),
          h("div", { class: "row" }, openButton, testButton, editButton, deleteButton)));
      }
    }

    function buildForm(connection) {
      editing = connection;
      Studio.ui.render(formHost);
      const form = remoteConnectionForm(remote || { protocols: [], auth_methods: [] }, connection || {});
      const saveButton = Studio.ui.button(connection ? "Save changes" : "Add connection", {
        small: true, kind: "primary",
        onclick: event => Studio.run(async () => {
          const payload = form.values();
          const result = connection
            ? await api(`/api/remote/connections/${encodeURIComponent(connection.id)}`, {
              method: "PUT", body: payload })
            : await api("/api/remote/connections", { body: payload });
          Studio.toast(`Saved ${result.connection.name}.`, "success");
          editing = null;
          await refresh();
          buildForm(null);
        }, event.currentTarget),
      });
      const buttons = [saveButton];
      if (connection) {
        buttons.push(Studio.ui.button("Cancel", { small: true,
          onclick: () => { editing = null; buildForm(null); } }));
      }
      formHost.append(h("div", { class: "card" },
        h("h3", { class: "ide-context-heading",
          text: connection ? `Edit ${connection.name}` : "Add a connection" }),
        form.element, h("div", { class: "row" }, buttons)));
    }

    function buildSettings() {
      const cfg = remote.settings || {};
      const enabled = Studio.form.check({
        label: "Enable remote connections", key: "enabled", value: cfg.enabled !== false });
      const strict = Studio.form.check({
        label: "Verify SSH host keys by default", key: "strict_host_key",
        value: cfg.strict_host_key !== false });
      const auto = Studio.form.check({
        label: "Auto-sync new remote workspaces", key: "auto_sync",
        value: cfg.auto_sync !== false });
      const connect = Studio.form.control({
        type: "number", value: cfg.connect_timeout || 15, min: 1, max: 300,
        ariaLabel: "Connect timeout seconds" });
      const command = Studio.form.control({
        type: "number", value: cfg.command_timeout || 120, min: 1, max: 600,
        ariaLabel: "Command timeout seconds" });
      const transfer = Studio.form.control({
        type: "number", value: cfg.max_transfer_bytes || 33554432, min: 1024,
        max: 1073741824, ariaLabel: "Maximum transfer bytes" });
      const entries = Studio.form.control({
        type: "number", value: cfg.max_tree_entries || 10000, min: 100, max: 100000,
        ariaLabel: "Maximum tree entries" });
      const save = Studio.ui.button("Save remote settings", {
        small: true, kind: "primary",
        onclick: event => Studio.run(async () => {
          const payload = {
            enabled: enabled.querySelector("input").checked,
            strict_host_key: strict.querySelector("input").checked,
            auto_sync: auto.querySelector("input").checked,
            connect_timeout: Number(connect.value),
            command_timeout: Number(command.value),
            max_transfer_bytes: Number(transfer.value),
            max_tree_entries: Number(entries.value),
          };
          await api("/api/settings", { method: "PUT", body: { remote: payload } });
          await refresh();
          Studio.toast("Remote settings saved.", "success");
        }, event.currentTarget),
      });
      settingsHost.append(h("div", { class: "stack" },
        h("div", { class: "row" }, enabled, strict, auto),
        h("div", { class: "form-grid" },
          Studio.ui.field("Connect timeout (s)", connect),
          Studio.ui.field("Command timeout (s)", command),
          Studio.ui.field("Max transfer bytes", transfer),
          Studio.ui.field("Max tree entries", entries)),
        h("div", { class: "row" }, save)));
      settingsBuilt = true;
    }

    function paintWorkspaces() {
      Studio.ui.render(workspacesHost);
      const workspaces = remote.workspaces || [];
      if (!workspaces.length) {
        workspacesHost.append(h("p", { class: "help",
          text: "No remote workspaces yet. Use Open folder on a connection to mirror one into the IDE." }));
      }
      for (const workspace of workspaces) {
        const info = workspace.remote || {};
        const status = workspace.remote_status || {};
        const conflicts = (status.pending_conflicts || []).length;
        const syncButton = (label, direction) => Studio.ui.button(label, {
          small: true,
          disabled: Boolean(status.connection_missing),
          onclick: event => Studio.run(async () => {
            statusLine.textContent = `${workspace.name}: starting ${label.toLowerCase()}…`;
            const accepted = await api(
              `/api/remote/workspaces/${encodeURIComponent(workspace.id)}/sync`,
              { body: { direction, conflict: "skip" } });
            let summary = accepted.result;
            if (accepted.job) {
              const job = await waitForRemoteJob(accepted.job.id, current => {
                const percent = current.progress ? Math.round(current.progress.percent || 0) : 0;
                statusLine.textContent = `${workspace.name}: ${current.stage || "Syncing"} ${percent}%`;
              });
              if (!job) throw new Error("The sync did not finish in time.");
              if (job.status !== "completed") throw new Error(job.error || "The sync failed.");
              summary = job.result || {};
            }
            const notes = [];
            if (summary.downloaded) notes.push(`${summary.downloaded} downloaded`);
            if (summary.uploaded) notes.push(`${summary.uploaded} uploaded`);
            if (summary.deleted_local || summary.deleted_remote) {
              notes.push(`${summary.deleted_local + summary.deleted_remote} deleted`);
            }
            const conflictCount = (summary.conflicts || []).length;
            const errorCount = (summary.errors || []).length;
            if (conflictCount) notes.push(`${conflictCount} conflicts`);
            if (errorCount) notes.push(`${errorCount} errors`);
            statusLine.textContent = `${workspace.name}: ${notes.join(", ") || "already in sync"}`;
            Studio.toast(statusLine.textContent,
              conflictCount || errorCount ? "info" : "success");
            const project = activeProject();
            if (project && project.id === workspace.id) {
              await refreshTree(project, { deep: true });
            }
            await refresh();
          }, event.currentTarget),
        });
        const autoButton = Studio.ui.button(
          info.auto_sync === false ? "Auto-sync off" : "Auto-sync on", {
            small: true,
            onclick: event => Studio.run(async () => {
              await api(`/api/remote/workspaces/${encodeURIComponent(workspace.id)}`, {
                method: "PUT", body: { auto_sync: info.auto_sync === false },
              });
              await refresh();
            }, event.currentTarget),
          });
        const detachButton = Studio.ui.button("Detach", { small: true, kind: "danger",
          onclick: event => Studio.run(async () => {
            const ok = await Studio.confirm({
              title: `Detach ${workspace.name}?`,
              message: "The local mirror stays as a normal project; remote syncing stops.",
              confirmLabel: "Detach", danger: true,
            });
            if (!ok) return;
            await api(`/api/remote/workspaces/${encodeURIComponent(workspace.id)}/detach`,
              { body: {} });
            state.loaded = false;
            await loadOverview({ restore: false });
            await refresh();
            Studio.toast(`${workspace.name} is now a local project.`, "success");
          }, event.currentTarget) });
        const details = [
          `${status.connection_name || info.connection_id || "connection"}${info.path ? ` · ${info.path}` : " · base folder"}`,
          `${status.files_tracked || 0} tracked`,
          status.synced_at ? `synced ${format.ago(status.synced_at)}` : "not synced yet",
        ];
        workspacesHost.append(h("div", { class: "ide-context-row" },
          h("div", { class: "grow" },
            h("div", { class: "row between" },
              h("strong", { text: workspace.name }),
              h("div", { class: "row" },
                conflicts ? Studio.ui.badge(`${conflicts} conflict${conflicts === 1 ? "" : "s"}`, "warning") : null,
                status.connection_missing ? Studio.ui.badge("connection missing", "warning") : null)),
            h("div", { class: "muted tiny truncate", text: details.filter(Boolean).join(" · ") }),
            status.last_auto_error
              ? h("div", { class: "muted tiny truncate", title: status.last_auto_error,
                text: `Auto-sync: ${status.last_auto_error}` }) : null),
          h("div", { class: "row" },
            Studio.ui.button("Open", { small: true, kind: "primary",
              onclick: () => { view.close(); openProject(workspace.id); } }),
            syncButton("Pull", "pull"), syncButton("Push", "push"), syncButton("Sync", "both"),
            autoButton, detachButton)));
      }
    }

    void Studio.run(async () => {
      await refresh();
      buildForm(null);
      if (!settingsBuilt) buildSettings();
      statusLine.textContent = remote.enabled
        ? `${(remote.connections || []).length} connection(s), ${(remote.workspaces || []).length} remote workspace(s).`
        : "Remote access is disabled in Settings.";
    });
  }

  function openIdeMenu(anchor) {
    const project = activeProject();
    const tab = activeTab(project);
    const running = Boolean(project && project.running);
    Studio.overlay.menu(anchor, [
      { heading: "Project" },
      { label: "Refresh files", icon: "refresh", disabled: !project,
        onSelect: () => {
          const current = activeProject();
          if (current) Studio.run(() => refreshTree(current, { deep: true }));
        } },
      { label: "Check project", icon: "check", disabled: !project, onSelect: checkProject },
      { label: "3D Agents graph", icon: "graph", disabled: !project,
        hint: project && graphModeOn(project) ? "On" : "Off",
        onSelect: () => toggleGraphMode(project) },
      { label: "New agent tab", icon: "plus", disabled: !project,
        onSelect: () => { void newAgentTab(); } },
      { label: "Assign project to this agent tab…", icon: "folder", disabled: !project,
        onSelect: () => {
          const button = $("ide-agent-assign");
          if (button) openAssignProjectMenu(button, state.active);
        } },
      { label: "Remote servers and folders…", icon: "server",
        onSelect: openRemotePanel },
      { label: "Revert session edits…", icon: "undo", danger: true,
        disabled: !project || running || !hasRevertableChanges(project),
        onSelect: revertSession },
      { label: "Close project", icon: "x", disabled: !project,
        onSelect: () => closeProject(project.id) },
      "separator",
      { heading: "View" },
      { label: "Layout options…", icon: "layout", onSelect: () => openLayoutMenu(anchor) },
      { label: "Terminal", icon: "terminal", hint: "Ctrl+`", disabled: !project,
        onSelect: () => toggleTerminal(project) },
      { label: "Team room", icon: "phone", hint: project && project.teamOpen ? "On" : "Ctrl+Alt+T",
        disabled: !project, onSelect: () => toggleTeam(project) },
      { label: "MCP & ACP integrations…", icon: "server",
        onSelect: () => Studio.views.go("settings", { tab: "integrations" }) },
      { label: state.focusMode ? "Exit focus mode" : "Focus mode", icon: "fit",
        hint: state.focusMode ? "On" : "Ctrl+Alt+Z", onSelect: toggleFocusMode },
      { label: "Problems in this file", icon: "alert", disabled: !tab,
        onSelect: () => openFileProblems(project) },
      { label: "Keyboard shortcuts", icon: "info", hint: "Ctrl+Shift+?", onSelect: showIdeShortcuts },
      "separator",
      { heading: "Navigate" },
      { label: "Go to symbol in project…", icon: "search", hint: "Ctrl+T", disabled: !project,
        onSelect: () => openProjectCodePicker("symbols") },
      { label: "Go to definition", icon: "file", hint: "F12", disabled: !tab,
        onSelect: goToDefinition },
      { label: "Find references", icon: "search", hint: "Shift+F12", disabled: !tab,
        onSelect: findReferences },
      "separator",
      { heading: "Notifications and focus" },
      { label: "Notify when a run finishes", icon: "monitor",
        hint: pref("ide-notify-done", true)
          ? (notificationSupported() && Notification.permission === "granted" ? "On" : "Allow")
          : null,
        onSelect: () => { void toggleDoneNotifications(); } },
      { label: "Play a sound when done", icon: "volume",
        hint: pref("ide-sound-done", false) ? "On" : null,
        onSelect: toggleDoneSound },
      { label: "Keep this computer awake", icon: "bolt",
        hint: pref("ide-keep-awake", true) ? "On" : null,
        onSelect: toggleKeepAwake },
      "separator",
      { heading: "Agent" },
      { label: "Profile", icon: "hand", disabled: !project,
        hint: (project && project.profile) || "default",
        onSelect: () => chooseAgentProfile(anchor, project) },
      "separator",
      { heading: "Models" },
      { label: "Model providers…", icon: "globe", onSelect: () => Studio.providers.menu(anchor) },
    ], { label: "More IDE actions", align: "end" });
  }


  function clearAgentPanel() {
    const status = "Open a project to give the agent a workspace.";
    $("ide-agent-status").textContent = status;
    $("ide-agent-status").title = status;
    $("ide-run-badge").classList.add("hidden");
    $("ide-stop").classList.add("hidden");
    $("ide-run-strip").classList.add("hidden");
    for (const id of ["ide-queue", "ide-attachments", "ide-plan", "ide-compact-banner",
      "ide-slash-menu"]) {
      const node = $(id);
      if (!node) continue;
      node.classList.add("hidden");
      Studio.ui.render(node);
    }
    if (typeof inlineEditorClose === "function") inlineEditorClose();
    clearThreadSearchHighlights(null);
    const search = $("ide-thread-search");
    if (search) search.classList.add("hidden");
    setThreadEmptyState(false);
    cancelTitleEdit();
    const transcript = $("ide-transcript");
    Studio.ui.render(transcript, Studio.ui.empty({
      compact: true, icon: "folder", title: "No project open",
      text: "Open a project to give the agent a workspace.",
    }));
    transcript.__entryCount = 0;
    $("ide-scroll-latest").classList.add("hidden");
    $("ide-scroll-top").classList.add("hidden");
    const user = $("ide-scroll-user");
    if (user) user.classList.add("hidden");
    updateSendButton(null);
  }

  function renderAll(project) {
    renderProjects();
    renderAgentTabs();
    renderTabs(project);
    Studio.ui.render($("ide-search-results"));
    $("ide-search-query").value = "";
    $("ide-file-filter").value = project ? project.filter : "";
    $("ide-session-search").value = project ? project.sessionSearch : "";
    $("ide-message").value = project ? project.draft : "";
    updateComposerExpand(project || null);
    if (project) {
      renderTree(project);
      renderSessions(project);
      renderTranscript(project);
      renderPlan(project);
      renderContext(project);
      renderCompose(project);
      syncThreadSearchBar(project);
      if (!project.preview) $("ide-context").textContent = "Estimating context…";
      mountEditor(project);
      refreshChangeViews(project);
      updateBusy(project);
      cancelTitleEdit();
      if (project.session) $("ide-session-title").textContent = project.session.title || "Conversation";
      else $("ide-session-title").textContent = project.id ? "New conversation" : "No project";
      $("ide-session-title").title = $("ide-session-title").textContent;
    } else {
      stopWorkspaceWatch();
      clearAgentPanel();
      Studio.ui.render($("ide-file-tabs"));
      renderViewBar(null);
      $("ide-file-notice").classList.add("hidden");
      Studio.clear($("ide-file-notice"));
      Studio.ui.render($("ide-tree"), Studio.ui.empty({
        compact: true, icon: "folder", title: "No project open",
        text: "Open a folder, or create a blank project.",
        actions: [
          Studio.ui.button("Open folder", { small: true, kind: "primary", onclick: openFolder }),
          Studio.ui.button("New project", { small: true, onclick: newWorkspace }),
        ],
      }));
      Studio.ui.render($("ide-sessions"));
      $("ide-scroll-latest").classList.add("hidden");
      $("ide-scroll-top").classList.add("hidden");
      const scrollUser = $("ide-scroll-user");
      if (scrollUser) scrollUser.classList.add("hidden");
      const threadSearch = $("ide-thread-search");
      if (threadSearch) threadSearch.classList.add("hidden");
      $("ide-change-review").classList.add("hidden");
      Studio.ui.render($("ide-change-review"));
      $("ide-selection-bar").classList.add("hidden");
      Studio.ui.render($("ide-selection-bar"));
      Studio.ui.render($("ide-context-chips"));
      $("ide-context").textContent = "Open a project to define agent context.";
      Studio.ui.render($("ide-editor-host"), Studio.ui.empty({
        compact: true, icon: "file", title: "No project open",
        text: "Open a folder to give the agent a workspace.",
        actions: [
          Studio.ui.button("Open folder", { small: true, kind: "primary", onclick: openFolder }),
          Studio.ui.button("New project", { small: true, onclick: newWorkspace }),
        ],
      }));
      $("ide-session-title").textContent = "No project";
    }
    renderOutline(project || null);
    renderTerminal(project || null);
    updateWorkspaceState();
    syncGraphPanel(project || null);
  }

  /* -- wiring --------------------------------------------------------------- */
  Studio.views.register("ide", {
    title: "IDE", subtitle: "Agentic coding across several projects at once",
    glyph: "ide", hint: "Plan, edit and verify code with a coding agent",
    init() {
      if (state.voiceAuto && Studio.voice && !Studio.voice.synthesisSupported()) {
        state.voiceAuto = false;
        Studio.store.set("ide-voice-auto", false);
      }
      for (const [id, name] of Object.entries({
        "ide-sidebar-toggle": "sidebar", "ide-agent-toggle": "chat",
        "ide-terminal-toggle": "terminal", "ide-terminal-close": "x",
        "ide-team-toggle": "phone", "ide-team-close": "x", "ide-team-layout": "layout",
        "ide-sidebar-layout": "layout", "ide-sidebar-hide": "x",
        "ide-editor-layout": "layout", "ide-editor-focus": "fit",
        "ide-agent-layout": "layout", "ide-terminal-layout": "layout",
        "ide-focus-toggle": "fit",
        "ide-agent-collapse": "chevron-right", "ide-voice": "mic", "ide-voice-auto": "volume",
        "ide-agent-new-tab": "plus", "ide-agent-assign": "folder",
        "ide-agent-threads": "clock",
        "ide-follow-agent": "crosshair", "ide-new-file": "plus", "ide-more": "more",
        "ide-new-workspace": "plus", "ide-open-folder": "folder",
        "ide-new-folder": "folder", "ide-tree-refresh": "refresh", "ide-quick-open": "search",
        "ide-session-menu": "more", "ide-session-title-edit": "edit",
        "ide-context-add": "pin",
        "ide-prompt-menu": "sparkle", "ide-delete-session": "trash", "ide-search-run": "search",
        "ide-use-selection": "edit", "ide-image": "paperclip", "ide-fast": "bolt",
        "ide-autonomous": "refresh",
        "ide-compose-expand": "fit",
        "ide-terminal-ai": "sparkle",
        "ide-3d-close": "x",
      })) putIcon(id, name);
      if (Studio.browserPanel) Studio.browserPanel.mount();
      const graphToggle = $("ide-3d-toggle");
      if (graphToggle && !graphToggle.children.length) {
        graphToggle.append(icon("graph", "small"), h("span", { text: "3D" }));
      }
      if (graphToggle) graphToggle.addEventListener("click", () => toggleGraphMode());
      const graphClose = $("ide-3d-close");
      if (graphClose) graphClose.addEventListener("click", () => toggleGraphMode());
      const graphSearch = $("ide-3d-search");
      if (graphSearch) {
        graphSearch.addEventListener("input", () => {
          const view = ensureGraph();
          if (view) view.setQuery(graphSearch.value);
        });
        graphSearch.addEventListener("keydown", event => {
          const view = ensureGraph();
          if (!view) return;
          if (event.key === "Enter") {
            event.preventDefault();
            view.searchNext(event.shiftKey ? -1 : 1);
          } else if (event.key === "Escape") {
            event.preventDefault();
            graphSearch.value = "";
            view.setQuery("");
            const canvas = $("ide-3d-canvas");
            if (canvas) canvas.focus({ preventScroll: true });
          }
        });
      }
      for (const button of graphFilterButtons()) {
        button.addEventListener("click", () => {
          const view = ensureGraph();
          if (view) view.toggleFilter(button.dataset.filter || "");
        });
      }

      sidebarTabs = Studio.ui.tabs($("ide-files-panel").parentElement.querySelector(".ide-sidebar-tabs"), name => {
        if (name === "outline") renderOutline(activeProject());
      });
      sidebarTabs.select("files", false);
      modeControl = Studio.ui.segmented($("ide-mode"), value => {
        setAgentMode(value);
      });
      if (!MODES.includes(state.mode)) state.mode = DEFAULT_MODE;
      modeControl.select(modeFor(activeProject()), false);
      updateModeBadge();
      updateFollowControl();

      const hidden = Studio.store.get("ide-hidden-workspaces", []);
      state.hiddenProjects = new Set(Array.isArray(hidden) ? hidden : []);
      $("ide-workspace").addEventListener("change", event => {
        const target = event.target.value;
        if (target === "__manage__") {
          event.target.value = activeWorkspaceId();
          openProjectManager();
          return;
        }
        if (target) openProject(target);
        else event.target.value = activeWorkspaceId();
      });
      $("ide-agent-new-tab").addEventListener("click", () => { void newAgentTab(); });
      $("ide-agent-assign").addEventListener("click", event => {
        if (!state.active) {
          Studio.toast("Open or create an agent tab first.", "info");
          return;
        }
        openAssignProjectMenu(event.currentTarget, state.active);
      });
      $("ide-model").addEventListener("change", event => {
        state.model = event.target.value;
        Studio.store.set("ide-model", state.model);
        const project = activeProject();
        if (project) {
          project.model = state.model;
          Studio.store.set(`ide-model-${project.id}`, state.model);
          refreshContextPreview(project);
          renderAttachments(project);
        }
      });
      $("ide-quick-open").addEventListener("click", openQuickOpen);
      $("ide-more").addEventListener("click", event => openIdeMenu(event.currentTarget));
      $("ide-outline-filter").addEventListener("input", () => renderOutline(activeProject()));
      $("ide-new-workspace").addEventListener("click", newWorkspace);
      $("ide-open-folder").addEventListener("click", openFolder);
      $("ide-sidebar-toggle").addEventListener("click", () => togglePane("sidebar"));
      $("ide-agent-toggle").addEventListener("click", () => togglePane("agent"));
      $("ide-agent-collapse").addEventListener("click", () => togglePane("agent"));
      $("ide-sidebar-layout").addEventListener("click", event =>
        openPanelControls(event.currentTarget, "sidebar"));
      $("ide-sidebar-hide").addEventListener("click", () => togglePane("sidebar"));
      $("ide-editor-layout").addEventListener("click", event =>
        openPanelControls(event.currentTarget, "editor"));
      $("ide-editor-focus").addEventListener("click", () => toggleFocusMode());
      $("ide-agent-layout").addEventListener("click", event =>
        openPanelControls(event.currentTarget, "agent"));
      $("ide-terminal-layout").addEventListener("click", event =>
        openPanelControls(event.currentTarget, "terminal"));
      const browserLayout = $("ide-browser-layout");
      if (browserLayout) {
        browserLayout.addEventListener("click", event =>
          openPanelControls(event.currentTarget, "browser"));
      }
      $("ide-terminal-toggle").addEventListener("click", () => toggleTerminal(activeProject()));
      $("ide-team-toggle").addEventListener("click", () => toggleTeam(activeProject()));
      $("ide-team-close").addEventListener("click", () => toggleTeam(activeProject(), false));
      $("ide-team-layout").addEventListener("click", event =>
        openPanelControls(event.currentTarget, "team"));
      wireTeamResize();
      Studio.shortcut("mod+alt+t", () => toggleTeam(activeProject()));
      $("ide-terminal-close").addEventListener("click", () => toggleTerminal(activeProject(), false));
      $("ide-terminal-clear").addEventListener("click", () => clearTerminal(activeProject()));
      $("ide-terminal-form").addEventListener("submit", event => {
        event.preventDefault();
        void runTerminal(activeProject());
      });
      $("ide-terminal-stop").addEventListener("click", () => stopTerminal(activeProject()));
      wireTerminalResize();
      $("ide-terminal-ai").addEventListener("click", () => {
        const project = activeProject();
        const request = $("ide-terminal-input").value
          .replace(/^\?\s*/, "").replace(/^ai(?:\s+|$)/i, "").trim();
        if (!project) return Studio.toast("Open a project first.", "info");
        if (!request) return Studio.toast("Describe the command you want.", "info");
        setTerminalInput(project, "");
        void suggestTerminalCommand(project, request);
      });
      $("ide-terminal-input").addEventListener("keydown", event => {
        terminalHistoryKey(activeProject(), event);
      });
      $("ide-terminal-input").addEventListener("input", () => {
        const project = activeProject();
        if (project) project.terminalDraft = $("ide-terminal-input").value;
      });
      $("ide-terminal-output").addEventListener("scroll", () => {
        const project = activeProject();
        const output = $("ide-terminal-output");
        if (!project || !output || !output.clientHeight) return;
        project.terminalScrollTop = output.scrollTop;
        project.terminalFollow = output.scrollHeight - output.scrollTop
          - output.clientHeight < 24;
      });
      $("ide-focus-toggle").addEventListener("click", toggleFocusMode);
      applyFocusMode();
      $("ide-file-tabs").addEventListener("wheel", event => {
        if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) return;
        event.preventDefault();
        event.currentTarget.scrollLeft += event.deltaY;
      }, { passive: false });
      wireTabSorting();
      $("ide-file-filter").addEventListener("input", onFilterInput);
      $("ide-new-file").addEventListener("click", () => newFile(activeProject(), ""));
      $("ide-new-folder").addEventListener("click", () => newFolder(activeProject(), ""));
      $("ide-tree-refresh").addEventListener("click", () => {
        const project = activeProject();
        if (project) void refreshTree(project, { deep: true });
      });
      $("ide-search-run").addEventListener("click", runSearch);
      $("ide-search-query").addEventListener("keydown", event => {
        if (event.key === "Enter") { event.preventDefault(); runSearch(); }
      });
      $("ide-session-search").addEventListener("input", event => {
        const project = activeProject();
        if (!project) return;
        project.sessionSearch = event.target.value;
        clearTimeout(sessionsSearchTimer);
        sessionsSearchTimer = setTimeout(() => {
          sessionsSearchTimer = 0;
          const current = activeProject();
          if (current) renderSessions(current);
        }, 120);
      });
      $("ide-new-session").addEventListener("click", () => newSession(activeProject()));
      $("ide-delete-session").addEventListener("click", () => {
        const project = activeProject();
        if (project && project.session) deleteSession(project, project.session.id);
        else Studio.toast("Open a conversation first.", "info");
      });
      $("ide-agent-threads").addEventListener("click", event => {
        const project = activeProject();
        if (!project) return;
        openAgentThreads(event.currentTarget, project);
      });
      $("ide-session-menu").addEventListener("click", event => {
        const project = activeProject();
        if (!project) return;
        const session = project.session || { id: "", title: "New conversation", pinned: false };
        Studio.overlay.menu(event.currentTarget, [
          { label: "New conversation", icon: "plus", onSelect: () => newSession(project) },
          { label: "Next conversation", icon: "chevron-right",
            disabled: Boolean(project.running) || !otherSessions(project).length,
            onSelect: () => { void cycleRecentThread(project, 1); } },
          { label: "Previous conversation", icon: "chevron-left",
            disabled: Boolean(project.running) || !otherSessions(project).length,
            onSelect: () => { void cycleRecentThread(project, -1); } },
          { label: "Worktrees…", icon: "folder",
            onSelect: () => { void openWorktreePicker(project); } },
          { label: "Rename", icon: "edit", disabled: !session.id, onSelect: () => startTitleEdit(project) },
          { label: session.pinned ? "Unpin" : "Pin to top", icon: "pin", disabled: !session.id,
            onSelect: () => pinSession(project, session, !session.pinned) },
          { label: "Duplicate", icon: "copy", disabled: !session.id || project.running, onSelect: () => duplicateSession(project, session.id) },
          { label: "Regenerate Thread Title", icon: "refresh", disabled: !session.id || project.running,
            onSelect: () => regenerateTitle(project, session.id) },
          { label: "Copy conversation", icon: "copy", disabled: !session.id, onSelect: () => copySession(project, session.id) },
          { label: "Open Thread as Markdown", icon: "file", disabled: !session.id,
            onSelect: () => openThreadMarkdown(project) },
          { label: "Export as Markdown", icon: "download", disabled: !session.id, onSelect: () => exportSession(project, session.id) },
          "separator",
          { label: "Delete conversation…", icon: "trash", danger: true, disabled: !session.id,
            onSelect: () => deleteSession(project, session.id) },
          { label: "Clean IDE session…", icon: "trash", danger: true,
            onSelect: () => Studio.run(cleanSession) },
        ], { label: "Conversation actions", align: "end" });
      });
      $("ide-context-add").addEventListener("click", () => {
        const project = activeProject();
        if (project) openContextDialog(project);
        else Studio.toast("Open a project first.", "info");
      });
      $("ide-use-selection").addEventListener("click", insertEditorSelection);
      $("ide-image").addEventListener("click", () => {
        const project = activeProject();
        if (project) chooseAttachments(project);
      });
      $("ide-effort").addEventListener("change", event => {
        const project = activeProject();
        if (!project) return;
        project.effort = event.target.value;
        Studio.store.set(`ide-effort-${project.id}`, project.effort);
      });
      $("ide-fast").addEventListener("click", () => {
        const project = activeProject();
        if (!project) return;
        project.fast = !project.fast;
        Studio.store.set(`ide-fast-${project.id}`, project.fast);
        renderCompose(project);
      });
      $("ide-autonomous").addEventListener("click", () => {
        const project = activeProject();
        if (!project) return;
        project.autonomous = !project.autonomous;
        Studio.store.set(`ide-autonomous-${project.id}`, project.autonomous);
        renderCompose(project);
        Studio.toast(`Autonomous mode ${project.autonomous ? "on" : "off"}.`, "info");
      });
      $("ide-message").addEventListener("paste", event => {
        const project = activeProject();
        const files = Array.from(event.clipboardData && event.clipboardData.files || []);
        if (!project || !files.length) return;
        event.preventDefault();
        void addAttachmentFiles(project, files);
      });
      const composer = $("ide-message").closest(".ide-compose");
      let dragDepth = 0;
      const hasFiles = event => Boolean(event.dataTransfer
        && Array.from(event.dataTransfer.types || []).includes("Files"));
      $("ide-agent").addEventListener("dragenter", event => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        dragDepth += 1;
        composer.classList.add("dragging");
      });
      $("ide-agent").addEventListener("dragover", event => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
      });
      $("ide-agent").addEventListener("dragleave", () => {
        dragDepth = Math.max(0, dragDepth - 1);
        if (!dragDepth) composer.classList.remove("dragging");
      });
      $("ide-agent").addEventListener("drop", event => {
        const project = activeProject();
        const files = Array.from(event.dataTransfer && event.dataTransfer.files || []);
        if (!project || !files.length) return;
        event.preventDefault();
        dragDepth = 0;
        composer.classList.remove("dragging");
        void addAttachmentFiles(project, files);
      });
      $("ide-voice").addEventListener("click", () => toggleDictation(activeProject()));
      $("ide-follow-agent").addEventListener("click", toggleFollowAgent);
      $("ide-voice-auto").addEventListener("click", () => {
        if (!Studio.voice || !Studio.voice.synthesisSupported()) {
          Studio.toast("This browser cannot read replies aloud.", "info");
          return;
        }
        state.voiceAuto = !state.voiceAuto;
        Studio.store.set("ide-voice-auto", state.voiceAuto);
        updateVoiceControls(activeProject());
        if (!state.voiceAuto) Studio.voice.stopSpeaking();
        else Studio.toast("Replies will be read aloud after each completed run.", "info");
      });
      $("ide-budget-open").addEventListener("click", () => openTokenDialog(activeProject()));
      $("ide-message").addEventListener("blur", () => {
        const project = activeProject();
        if (project) {
          hideSlashMenu(project);
          refreshContextPreview(project);
        }
      });
      $("ide-prompt-menu").addEventListener("click", event => {
        Studio.overlay.menu(event.currentTarget, [
          ...PROMPTS.map(([label, text, promptMode]) => ({
            label, icon: "sparkle",
            onSelect: () => applyPrompt(text, promptMode),
          })),
          "separator",
          { label: "Coding skills…", icon: "sparkle", onSelect: () => openSkills(activeProject()) },
        ], { label: "Prompt presets", align: "end" });
      });
      const optionsToggle = $("ide-agent-options-toggle");
      if (optionsToggle) {
        optionsToggle.addEventListener("click", event => {
          const panel = $("ide-agent-options");
          if (!panel) return;
          if (!panel.classList.contains("hidden")) {
            Studio.overlay.closeFloating();
            return;
          }
          if (panel.parentElement !== document.body) document.body.append(panel);
          Studio.overlay.float(panel, event.currentTarget, {
            align: "end", toggle: event.currentTarget,
          });
        });
      }
      $("ide-save").addEventListener("click", saveActive);
      $("ide-status-problems").addEventListener("click", () => openFileProblems(activeProject()));
      $("ide-send").addEventListener("click", sendMessage);
      $("ide-stop").addEventListener("click", () => stopRun(activeProject()));
      $("ide-run-stop-step").addEventListener("click", () => { void stopAfterStep(activeProject()); });
      $("ide-message").addEventListener("input", onComposerInput);
      $("ide-session-title-edit").addEventListener("click", () => startTitleEdit(activeProject()));
      $("ide-session-title").addEventListener("dblclick", () => startTitleEdit(activeProject()));
      $("ide-compose-expand").addEventListener("click", () => toggleComposerExpand(activeProject()));
      $("ide-message").addEventListener("keydown", event => {
        if (event.isComposing) return;
        const project = activeProject();
        if (!project) return;
        if (handleAgentNavigationKey(event, project)) return;
        const slashMenu = $("ide-slash-menu");
        const slashOpen = Boolean(slashMenu && !slashMenu.classList.contains("hidden")
          && (project.slashItems || []).length);
        if (slashOpen) {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            moveSlashSelection(project, event.key === "ArrowDown" ? 1 : -1);
            return;
          }
          if ((event.key === "Enter" || event.key === "Tab")
              && !event.shiftKey && !event.altKey && !event.ctrlKey && !event.metaKey) {
            event.preventDefault();
            chooseSlashCommand(project, project.slashItems[project.slashIndex || 0]);
            return;
          }
          if (event.key === "Escape") {
            event.preventDefault();
            hideSlashMenu(project);
            return;
          }
        }
        if (event.key === "F3" && project.searchOpen) {
          event.preventDefault();
          stepThreadSearch(project, event.shiftKey ? -1 : 1);
          return;
        }
        if (event.key === "ArrowUp" && !event.shiftKey && !event.altKey
          && !event.ctrlKey && !event.metaKey && !event.target.value
          && (project.queue || []).some(item => !item.steering)) {
          event.preventDefault();
          restoreLastQueued(project);
          return;
        }
        if ((event.ctrlKey || event.metaKey) && (event.key === "PageUp" || event.key === "PageDown")) {
          event.preventDefault();
          jumpMessage(project, event.key === "PageUp" ? -1 : 1);
          return;
        }
        if (event.key !== "Enter" || event.altKey) return;
        const mod = event.ctrlKey || event.metaKey;
        if (event.shiftKey && !mod) return;
        event.preventDefault();
        if (mod && event.shiftKey) {
          void sendMessage({ immediate: true });
          return;
        }
        if (mod && !state.followAgent && $("ide-message").value.trim()) {
          state.followAgent = true;
          Studio.store.set("ide-follow-agent", true);
          updateFollowControl();
        }
        void sendMessage();
      });
      $("ide-agent").addEventListener("keydown", event => {
        if (event.isComposing || event.defaultPrevented) return;
        const project = activeProject();
        if (project && handleAgentNavigationKey(event, project)) return;
        if (event.shiftKey && event.altKey && event.key === "Escape") {
          event.preventDefault();
          toggleComposerExpand(activeProject());
        }
      });
      $("ide-tree").addEventListener("scroll", () => {
        const project = activeProject();
        if (!project) return;
        project.scrollTop = $("ide-tree").scrollTop;
        if (state.treeFrame !== null) return;
        if (typeof requestAnimationFrame !== "function") {
          paintTreeWindow(project);
          return;
        }
        state.treeFrame = requestAnimationFrame(() => {
          state.treeFrame = null;
          paintTreeWindow(activeProject());
        });
      }, { passive: true });
      $("ide-tree").addEventListener("click", event => {
        if (event.target.closest(".ide-tree-row")) return;
        const project = activeProject();
        if (project) clearTreeSelection(project);
      });
      $("ide-tree").addEventListener("keydown", event => {
        const project = activeProject();
        if (!project) return;
        if (event.key === "Escape") {
          event.preventDefault();
          clearTreeSelection(project);
          return;
        }
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "a") {
          event.preventDefault();
          selectAllVisible(project);
          return;
        }
        const target = event.target.closest(".ide-tree-row");
        if (!target || !target.dataset.path) return;
        const index = project.rows.findIndex(row => row.node.path === target.dataset.path);
        if (index < 0) return;
        const row = project.rows[index];
        if (event.key === "Enter") {
          event.preventDefault();
          setTreeSelection(project, [row.node.path], row.node.path);
          if (row.node.type === "dir") {
            if (row.flat) {
              project.filter = "";
              $("ide-file-filter").value = "";
              project.filterRows = null;
              revealPath(project, row.node.path);
            } else toggleFolder(project, row.node);
          } else openFile(row.node.path);
          return;
        }
        if (event.key === "F5") {
          event.preventDefault();
          void refreshTree(project, { deep: true });
          return;
        }
        if (event.key === "F2") {
          event.preventDefault();
          renameEntry(project, row.node);
          return;
        }
        if (event.key === "Delete" || event.key === "Backspace") {
          event.preventDefault();
          deleteEntry(project, row.node);
          return;
        }
        if (event.key === " " || event.key === "Spacebar") {
          event.preventDefault();
          toggleTreeSelection(project, row.node.path);
          return;
        }
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          const next = Math.max(0, Math.min(project.rows.length - 1,
            index + (event.key === "ArrowDown" ? 1 : -1)));
          if (event.shiftKey) {
            if (!project.selectionAnchor) project.selectionAnchor = row.node.path;
            selectTreeRange(project, project.rows[next].node.path);
          }
          focusTreeIndex(project, next);
          return;
        }
        if (event.key === "Home") { event.preventDefault(); focusTreeIndex(project, 0); return; }
        if (event.key === "End") { event.preventDefault(); focusTreeIndex(project, project.rows.length - 1); return; }
        if (row.flat) return;
        if (event.key === "ArrowRight" && row.node.type === "dir") {
          event.preventDefault();
          if (!project.expanded.has(row.node.path)) {
            toggleFolder(project, row.node).then(() => focusTreeIndex(project, index));
          } else focusTreeIndex(project, index + 1);
        } else if (event.key === "ArrowLeft") {
          event.preventDefault();
          if (row.node.type === "dir" && project.expanded.has(row.node.path)) {
            toggleFolder(project, row.node).then(() => focusTreeIndex(project, index));
          } else {
            for (let parent = index - 1; parent >= 0; parent -= 1) {
              if (project.rows[parent].depth === row.depth - 1) {
                focusTreeIndex(project, parent);
                break;
              }
            }
          }
        }
      });
      $("ide-tree").addEventListener("contextmenu", event => {
        if (event.target.closest(".ide-tree-row")) return;
        const project = activeProject();
        if (!project) return;
        event.preventDefault();
        Studio.overlay.menu({ x: event.clientX, y: event.clientY }, [
          { label: "Select all visible", icon: "check", onSelect: () => selectAllVisible(project) },
          { label: "Select changed files", icon: "file",
            disabled: !(project.changePaths && project.changePaths.size),
            onSelect: () => selectChangedFiles(project) },
          { label: "Expand changed folders", icon: "chevron-down",
            disabled: !(project.changedDirs && project.changedDirs.size),
            onSelect: () => expandChangedFolders(project) },
          { label: "Collapse all folders", icon: "chevron-left",
            onSelect: () => collapseAllFolders(project) },
          "separator",
          { label: "New file…", icon: "plus", onSelect: () => newFile(project, "") },
          { label: "New folder…", icon: "folder", onSelect: () => newFolder(project, "") },
          "separator",
          { label: "Refresh explorer", icon: "refresh", onSelect: () => refreshTree(project, { deep: true }) },
          { label: "Quick open…", icon: "search", onSelect: openQuickOpen },
        ], { label: "Project actions" });
      });

      Studio.shortcut("mod+s", () => {
        if (Studio.views.current !== "ide") return false;
        saveActive();
      });
      Studio.shortcut("mod+p", () => {
        if (Studio.views.current !== "ide") return false;
        openQuickOpen();
      });
      Studio.shortcut("f5", () => {
        if (Studio.views.current !== "ide") return false;
        const project = activeProject();
        if (project) void refreshTree(project, { deep: true });
      });
      Studio.shortcut("mod+w", () => {
        if (Studio.views.current !== "ide") return false;
        const project = activeProject();
        const tab = project && activeTab(project);
        if (tab) closeTab(project, tab.path);
      });
      Studio.shortcut("mod+b", () => {
        if (Studio.views.current !== "ide" || !layout) return false;
        togglePane("sidebar");
      });
      Studio.shortcut("mod+shift+b", () => {
        if (Studio.views.current !== "ide" || !layout) return false;
        togglePane("agent");
      });
      Studio.shortcut("mod+shift+g", () => {
        if (Studio.views.current !== "ide" || dialogOpen()) return false;
        if (Studio.browserPanel) Studio.browserPanel.toggle();
      });
      Studio.shortcut("mod+`", () => {
        if (Studio.views.current !== "ide" || dialogOpen()) return false;
        toggleTerminal(activeProject());
      });
      Studio.shortcut("mod+alt+z", () => {
        if (Studio.views.current !== "ide") return false;
        const project = activeProject();
        const active = document.activeElement;
        if (project && inReviewSurface(project, active)
            && pendingChanges(activeProject()).length) {
          void rejectFocusedChange(project);
          return;
        }
        if (!dialogOpen()) toggleFocusMode();
      });
      Studio.shortcut("alt+up", event => {
        if (Studio.views.current !== "ide") return false;
        if (dialogOpen() || Studio.isTyping(event.target)) return false;
        jumpMessage(activeProject(), -1);
      });
      Studio.shortcut("alt+down", event => {
        if (Studio.views.current !== "ide") return false;
        if (dialogOpen() || Studio.isTyping(event.target)) return false;
        jumpMessage(activeProject(), 1);
      });
      Studio.shortcut("mod+alt+j", () => {
        if (Studio.views.current !== "ide") return false;
        openThreads();
      });
      const agentFocus = target => {
        const element = target && target.closest ? target : document.activeElement;
        if (!element || !element.closest) return false;
        return Boolean(element.closest("#ide-agent, #ide-transcript, #ide-thread-search"));
      };
      Studio.shortcut("mod+f", event => {
        if (Studio.views.current !== "ide" || dialogOpen()) return false;
        if (!agentFocus(event.target)) return false;
        const project = activeProject();
        if (!project) return false;
        if (project.searchOpen && event.target && event.target.closest
            && event.target.closest("#ide-thread-search")) {
          closeThreadSearch(project);
        } else {
          openThreadSearch(project);
        }
        return true;
      });
      Studio.shortcut("f3", event => {
        if (Studio.views.current !== "ide" || dialogOpen()) return false;
        const project = activeProject();
        if (!project || !project.searchOpen) return false;
        stepThreadSearch(project, event.shiftKey ? -1 : 1);
        return true;
      });
      const reviewShortcut = event => {
        if (Studio.views.current !== "ide") return false;
        const project = activeProject();
        if (!project) return false;
        const active = document.activeElement;
        const inReview = inReviewSurface(project, active);
        const dialog = project.reviewDialog;
        const dialogOpenHere = Boolean(dialog && dialog.dialog && dialog.dialog.open);
        if (dialogOpen() && !dialogOpenHere) return false;
        if (dialogOpenHere && !inReview) return false;
        if (!inReview && Studio.isTyping(event.target)) return false;
        return true;
      };
      Studio.shortcut("alt+y", event => {
        if (!reviewShortcut(event)) return false;
        void keepFocusedChange(activeProject());
        return true;
      });
      Studio.shortcut("mod+alt+y", event => {
        if (!reviewShortcut(event)) return false;
        void keepFocusedChange(activeProject());
        return true;
      });
      Studio.shortcut("mod+alt+x", event => {
        if (!reviewShortcut(event)) return false;
        void rejectFocusedChange(activeProject());
        return true;
      });
      Studio.shortcut("alt+shift+y", event => {
        if (!reviewShortcut(event)) return false;
        void keepAllChanges(activeProject());
        return true;
      });
      Studio.shortcut("alt+shift+z", event => {
        if (!reviewShortcut(event)) return false;
        void rejectAllChanges(activeProject());
        return true;
      });
      Studio.shortcut("alt+shift+u", event => {
        if (!reviewShortcut(event)) return false;
        void undoLastReject(activeProject());
        return true;
      });
      const permissionShortcut = decision => () => {
        if (Studio.views.current !== "ide") return false;
        return answerActivePermission(decision);
      };
      Studio.shortcut("alt+shift+a", permissionShortcut("allow"));
      Studio.shortcut("alt+shift+q", permissionShortcut("allow_thread"));
      Studio.shortcut("alt+shift+x", permissionShortcut("deny"));
      Studio.shortcut("mod+alt+[", () => {
        if (Studio.views.current !== "ide" || dialogOpen()) return false;
        const project = activeProject();
        if (!project) return false;
        void cycleRecentThread(project, -1);
        return true;
      });
      Studio.shortcut("mod+alt+]", () => {
        if (Studio.views.current !== "ide" || dialogOpen()) return false;
        const project = activeProject();
        if (!project) return false;
        void cycleRecentThread(project, 1);
        return true;
      });
      Studio.shortcut("mod+alt+m", () => cycleAgentMode(1));
      Studio.shortcut("mod+alt+shift+m", () => cycleAgentMode(-1));
      Studio.shortcut("mod+alt+l", () => cycleAgentModel(1));
      Studio.shortcut("mod+alt+shift+l", () => cycleAgentModel(-1));
      Studio.shortcut("mod+alt+r", () => cycleAgentEffort(1));
      Studio.shortcut("mod+alt+shift+r", () => cycleAgentEffort(-1));
      Studio.shortcut("mod+alt+f", () => toggleFastMode());
      const queueShortcut = (event, action) => {
        if (Studio.views.current !== "ide") return false;
        if (dialogOpen() || Studio.isTyping(event.target)) return false;
        const project = activeProject();
        if (!project) return false;
        action(project);
        return true;
      };
      Studio.shortcut("mod+alt+shift+enter", event => queueShortcut(event, project => {
        if (!(project.queue || []).length) return;
        if (!sendNextQueued(project)) {
          Studio.toast("Only messages already steering the run remain.", "info");
        }
      }));
      Studio.shortcut("mod+shift+backspace", event => queueShortcut(event, project => {
        if (!removeFirstQueued(project) && (project.queue || []).length) {
          Studio.toast("The first queued message is already steering the run.", "info");
        }
      }));
      Studio.shortcut("mod+alt+e", event => queueShortcut(event, project => {
        if (!editFirstQueued(project) && (project.queue || []).length) {
          Studio.toast("The first queued message is already steering the run.", "info");
        }
      }));
      Studio.shortcut("mod+alt+s", event => queueShortcut(event, project => {
        if (!(project.queue || []).length) return;
        if (!project.running) {
          Studio.toast("Steer is available while a run is active.", "info");
          return;
        }
        if (!steerFirstQueued(project)) {
          Studio.toast("The first queued message is already steering the run.", "info");
        }
      }));
      Studio.shortcut("mod+alt+backspace", event => queueShortcut(event, project => {
        clearQueue(project);
      }));
      Studio.shortcut("mod+shift+m", () => {
        if (Studio.views.current !== "ide") return false;
        openFileProblems(activeProject());
      });
      Studio.shortcut("mod+t", () => {
        if (Studio.views.current !== "ide") return false;
        if (dialogOpen()) return;
        openProjectCodePicker("symbols");
      });
      Studio.shortcut("f12", event => {
        if (Studio.views.current !== "ide") return false;
        if (dialogOpen()) return;
        if (event.shiftKey) findReferences();
        else goToDefinition();
      });
      Studio.shortcut("mod+shift+p", () => {
        if (Studio.views.current !== "ide" || !Studio.palette) return false;
        Studio.palette.open();
      });
      Studio.shortcut("mod+shift+o", () => {
        if (Studio.views.current !== "ide") return false;
        openSymbolPicker();
      });
      Studio.shortcut("mod+shift+t", () => {
        if (Studio.views.current !== "ide") return false;
        const project = activeProject();
        if (!project) return false;
        reopenClosedTab(project);
      });
      Studio.shortcut("mod+shift+f", () => {
        if (Studio.views.current !== "ide") return false;
        openProjectSearch();
      });
      Studio.shortcut("mod+shift+e", () => {
        if (Studio.views.current !== "ide") return false;
        showExplorer("files");
        $("ide-file-filter").focus();
      });
      Studio.shortcut("mod+pageup", () => {
        if (Studio.views.current !== "ide") return false;
        stepTab(activeProject(), -1);
      });
      Studio.shortcut("mod+pagedown", () => {
        if (Studio.views.current !== "ide") return false;
        stepTab(activeProject(), 1);
      });
      const increaseFont = () => {
        if (Studio.views.current !== "ide") return false;
        setEditorFontSize(editorFontSize() + 1);
      };
      Studio.shortcut("mod+=", increaseFont);
      Studio.shortcut("mod+shift+=", increaseFont);
      Studio.shortcut("mod++", increaseFont);
      Studio.shortcut("mod+shift++", increaseFont);
      Studio.shortcut("mod+-", () => {
        if (Studio.views.current !== "ide") return false;
        setEditorFontSize(editorFontSize() - 1);
      });
      Studio.shortcut("mod+shift+_", () => {
        if (Studio.views.current !== "ide") return false;
        setEditorFontSize(editorFontSize() - 1);
      });
      Studio.shortcut("mod+0", () => {
        if (Studio.views.current !== "ide") return false;
        setEditorFontSize(DEFAULT_EDITOR_FONT);
      });
      Studio.shortcut("mod+shift+?", () => {
        if (Studio.views.current !== "ide") return false;
        showIdeShortcuts();
      });
      registerPaletteCommands();
      window.addEventListener("beforeunload", event => {
        if (Array.from(state.workspaces.values()).some(base => base.open.some(tab => tab.dirty))) {
          event.preventDefault();
          event.returnValue = "";
        }
      });
      if (!visibilityWired) {
        visibilityWired = true;
        document.addEventListener("visibilitychange", () => {
          if (Studio.views.current !== "ide") return;
          if (document.hidden) {
            stopWorkspaceWatch();
            for (const item of state.views.values()) releaseWakeLock(item);
            return;
          }
          const project = activeProject();
          if (project) startWorkspaceWatch(project);
          for (const view of state.views.values()) {
            if (view.running) void acquireWakeLock(view);
          }
        });
      }
      const transcriptRoot = $("ide-transcript");
      transcriptRoot.addEventListener("scroll", () => {
        handleTranscriptScroll(activeProject());
      }, { passive: true });
      transcriptRoot.addEventListener("wheel", event => {
        const project = activeProject();
        if (!project || event.deltaY >= 0) return;
        noteTranscriptScrollInput(project);
        if (project.followOutput) {
          project.followOutput = false;
          updateJumpButton(project);
        }
      }, { passive: true });
      transcriptRoot.addEventListener("touchmove", () => {
        noteTranscriptScrollInput(activeProject());
      }, { passive: true });
      transcriptRoot.addEventListener("pointerdown", () => {
        noteTranscriptScrollInput(activeProject());
      });
      transcriptRoot.addEventListener("pointermove", event => {
        if (event.buttons) noteTranscriptScrollInput(activeProject());
      });
      watchTranscriptLayout();
      $("ide-scroll-latest").addEventListener("click", () => {
        const project = activeProject();
        if (project) scrollTranscript(project, true);
      });
      $("ide-scroll-top").addEventListener("click", () => {
        const project = activeProject();
        if (project) scrollTranscriptTo(project, "top");
      });
      $("ide-scroll-user").addEventListener("click", () => {
        const project = activeProject();
        if (project) scrollToRecentPrompt(project);
      });
      const searchInput = $("ide-thread-search-input");
      searchInput.addEventListener("input", () => {
        if (threadSearchFrame) return;
        const run = () => {
          threadSearchFrame = 0;
          const project = activeProject();
          if (project) runThreadSearch(project);
        };
        threadSearchFrame = typeof requestAnimationFrame === "function"
          ? requestAnimationFrame(run) : setTimeout(run, 16);
      });
      searchInput.addEventListener("keydown", event => {
        if (event.isComposing) return;
        const project = activeProject();
        if (!project) return;
        if (event.key === "Enter") {
          event.preventDefault();
          stepThreadSearch(project, event.shiftKey ? -1 : 1);
        } else if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          closeThreadSearch(project);
        } else if (event.key === "F3") {
          event.preventDefault();
          stepThreadSearch(project, event.shiftKey ? -1 : 1);
        }
      });
      $("ide-thread-search-prev").addEventListener("click", () => {
        const project = activeProject();
        if (project) stepThreadSearch(project, -1);
      });
      $("ide-thread-search-next").addEventListener("click", () => {
        const project = activeProject();
        if (project) stepThreadSearch(project, 1);
      });
      $("ide-thread-search-close").addEventListener("click", () => {
        closeThreadSearch(activeProject());
      });
      $("ide-transcript").addEventListener("keydown", event => {
        const project = activeProject();
        if (!project || dialogOpen()) return;
        if (handleAgentNavigationKey(event, project)) return;
        if (event.altKey || event.ctrlKey || event.metaKey) return;
        if (event.key === "PageDown") {
          event.preventDefault();
          if (event.shiftKey) jumpMessage(project, 1);
          else scrollTranscriptBy(project, $("ide-transcript").clientHeight * 0.9);
          return;
        }
        if (event.key === "PageUp") {
          event.preventDefault();
          if (event.shiftKey) jumpMessage(project, -1);
          else scrollTranscriptBy(project, -$("ide-transcript").clientHeight * 0.9);
          return;
        }
        if (event.shiftKey) return;
        if (event.key === "Home") {
          event.preventDefault();
          scrollTranscriptTo(project, "top");
        } else if (event.key === "End") {
          event.preventDefault();
          scrollTranscript(project, true);
        } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          scrollTranscriptBy(project, event.key === "ArrowDown" ? SCROLL_LINE : -SCROLL_LINE);
        }
      });
      setupLayout();
      setupPanels();
      applyPaneSides();
      if (Studio.voice) {
        Studio.voice.status().then(value => {
          state.voiceStatus = value;
          updateVoiceControls(activeProject());
        }).catch(() => { /* voice status is optional */ });
      }
      Studio.ui.render($("ide-editor-host"), Studio.ui.loading("Opening the IDE…"));
      Studio.on("voice:status", value => {
        state.voiceStatus = value;
        updateVoiceControls(activeProject());
      });
      Studio.on("models", () => {
        if (!state.loaded) return;
        fillModelSelect();
        // Saving settings can enable or disable shell access; refresh the badge,
        // terminal controls and output without reopening the project.
        void loadOverview({ restore: false }).catch(() => { /* keep the last view */ });
      });
    },

    async activate(parameters) {
      state.viewActive = true;
      applyFocusMode();
      if (layout) layout.apply();
      try {
        if (!state.loaded) await loadOverview();
      } catch (error) {
        Studio.ui.render($("ide-tree"), Studio.ui.empty({
          icon: "alert", title: "Could not open the IDE", text: error.message,
          actions: [Studio.ui.button("Try again", { kind: "primary", onclick: () => Studio.run(loadOverview) })],
        }));
        return;
      }
      const wanted = parameters.project || parameters.workspace;
      if (wanted) await openProject(wanted);
      else if (!activeProject() && state.projects.length) await activateProject(state.projects[0]);
      if (parameters.session) {
        const project = activeProject();
        if (project) await loadSession(project, parameters.session);
      }
      resumeRunningFeeds();
      const project = activeProject();
      if (project) startWorkspaceWatch(project);
      const terminalOutput = $("ide-terminal-output");
      if (project && terminalOutput) {
        // The view was hidden, so the live scroll position was never measurable.
        requestAnimationFrame(() => {
          terminalOutput.scrollTop = project.terminalFollow === false
            ? Math.min(project.terminalScrollTop || 0, terminalOutput.scrollHeight)
            : terminalOutput.scrollHeight;
        });
      }
      if (Studio.browserPanel) Studio.browserPanel.activate();
      const teamProject = activeProject();
      if (Studio.store.get("ide-open-team", false)) {
        Studio.store.remove("ide-open-team");
        if (teamProject) toggleTeam(teamProject, true);
      } else if (teamProject && teamProject.teamOpen && Studio.teamPanel) {
        Studio.teamPanel.activate();
      }
    },

    deactivate() {
      state.viewActive = false;
      if (Studio.browserPanel) Studio.browserPanel.deactivate();
      stopWorkspaceWatch();
      document.body.classList.remove("ide-focus");
      for (const project of state.views.values()) {
        closeFeed(project);
        closeMention(project);
        stopDictation(project, true);
        cancelScheduledChangeViews(project);
      }
      if (Studio.voice) Studio.voice.stopSpeaking();
    },
  });
})();
