"use strict";

/* Studio.workbench: the Studio-wide terminal, shared browser and assistant dock.
   It reuses the services behind the IDE panels, so a page opened here is the
   same authenticated session the coding agent sees and a command runs in the
   same project. */
(function () {
  const Studio = window.Studio;
  const { $, $$, h, api, icon } = Studio;

  const state = {
    mounted: false,
    open: false,
    tab: "assistant",
    terminal: null,
    terminalBusy: false,
    terminalAbort: null,
    browser: null,
    assistantAbort: null,
    assistantBusy: false,
    turns: [],
    historyIndex: -1,
    historyDraft: "",
  };

  function dock() {
    return $("studio-dock");
  }

  function setStatus(text) {
    const node = $("studio-dock-status");
    if (node) node.textContent = text || "";
  }

  function setPressed(open) {
    for (const id of ["workbench-terminal", "workbench-browser", "workbench-assistant"]) {
      const button = $(id);
      if (button) button.setAttribute("aria-pressed", String(Boolean(open)));
    }
  }

  function setTab(name) {
    const target = ["terminal", "browser", "assistant"].includes(name) ? name : "assistant";
    state.tab = target;
    const tabs = $("studio-dock-tabs");
    if (tabs) {
      for (const button of $$("[role='tab']", tabs)) {
        const active = button.dataset.tab === target;
        button.setAttribute("aria-selected", String(active));
        button.tabIndex = active ? 0 : -1;
      }
    }
    for (const id of ["terminal", "browser", "assistant"]) {
      const panel = $(`studio-dock-${id}`);
      if (panel) panel.classList.toggle("hidden", id !== target);
    }
    if (target === "terminal") void ensureTerminal();
    if (target === "browser") ensureBrowser();
    if (target === "browser" && state.browser) state.browser.activate();
    else if (state.browser) state.browser.deactivate();
    updateContextLabel();
    if (target === "assistant") {
      const input = $("studio-assistant-input");
      if (input) input.focus({ preventScroll: true });
    }
  }

  function open(tab) {
    if (Studio.auth && !Studio.auth.authenticated) return;
    mount();
    dock().classList.remove("hidden");
    state.open = true;
    setPressed(true);
    setTab(tab || state.tab);
    Studio.emit("workbench", { open: true, tab: state.tab });
  }

  function close() {
    if (!state.open) return;
    state.open = false;
    if (state.browser) state.browser.deactivate();
    dock().classList.add("hidden");
    setPressed(false);
    setStatus("");
    Studio.emit("workbench", { open: false, tab: state.tab });
  }

  function toggle(tab) {
    if (state.open && (!tab || tab === state.tab)) close();
    else open(tab || state.tab);
  }

  /* -- terminal ------------------------------------------------------------ */
  function terminalSession() {
    return state.terminal;
  }

  function paintTerminal() {
    const session = terminalSession();
    const output = $("studio-terminal-output");
    const input = $("studio-terminal-input");
    const run = $("studio-terminal-run");
    const cwd = $("studio-terminal-cwd");
    if (!output) return;
    if (!session) {
      output.textContent = "The terminal is not open yet.";
      if (input) input.disabled = true;
      if (run) run.disabled = true;
      return;
    }
    output.textContent = session.output || "";
    output.scrollTop = output.scrollHeight;
    if (cwd) cwd.textContent = session.cwd || ".";
    if (input) input.disabled = state.terminalBusy;
    if (run) run.disabled = state.terminalBusy;
    $("studio-terminal-stop").classList.toggle("hidden", !state.terminalBusy);
  }

  async function loadTerminal(forceNew) {
    try {
      if (forceNew && state.terminal) {
        try {
          await api(`/api/terminal/sessions/${state.terminal.id}`, { method: "DELETE" });
        } catch (error) {
          /* the old session may already be gone */
        }
        state.terminal = null;
      }
      const data = await api("/api/terminal");
      if (!data.enabled) {
        state.terminal = null;
        paintTerminal();
        const output = $("studio-terminal-output");
        output.textContent = "The terminal needs OS access.\nEnable Allow OS access in Settings → Workbench, then reopen this panel.";
        setStatus("Terminal off");
        return;
      }
      let session = !forceNew && data.sessions && data.sessions[0];
      if (!session) {
        const created = await api("/api/terminal/sessions", {
          body: { title: "Studio terminal" },
        });
        session = created.session;
      }
      state.terminal = session;
      setStatus(session.cwd || "");
      paintTerminal();
      updateContextLabel();
    } catch (error) {
      state.terminal = null;
      paintTerminal();
      const output = $("studio-terminal-output");
      if (output) output.textContent = error.message;
      setStatus("Terminal unavailable");
    }
  }

  async function ensureTerminal() {
    if (state.terminal) {
      paintTerminal();
      return;
    }
    await loadTerminal(false);
  }

  async function runCommand() {
    if (state.terminalBusy) return;
    if (!state.terminal) {
      await ensureTerminal();
      if (!state.terminal) return;
    }
    const input = $("studio-terminal-input");
    const command = input.value.trim();
    if (!command) return;
    const sessionId = state.terminal.id;
    input.value = "";
    state.historyIndex = -1;
    state.historyDraft = "";
    state.terminalBusy = true;
    state.terminalAbort = new AbortController();
    paintTerminal();
    const output = $("studio-terminal-output");
    let outputNode = typeof document.createTextNode === "function" && typeof output.append === "function"
      ? document.createTextNode(`${output.textContent || ""}$ ${command}\n`) : null;
    if (outputNode) {
      output.textContent = "";
      output.append(outputNode);
    } else output.textContent += `$ ${command}\n`;
    let scrollFrame = 0;
    const scrollToBottom = () => {
      scrollFrame = 0;
      output.scrollTop = output.scrollHeight;
    };
    const scheduleScroll = () => {
      if (scrollFrame) return;
      scrollFrame = true;
      const frame = typeof requestAnimationFrame === "function"
        ? requestAnimationFrame(scrollToBottom) : setTimeout(scrollToBottom, 16);
      if (scrollFrame === true) scrollFrame = frame;
    };
    const appendOutput = chunk => {
      if (!chunk) return;
      if (outputNode && outputNode.parentNode === output && typeof outputNode.appendData === "function") {
        outputNode.appendData(chunk);
      } else {
        output.textContent += chunk;
        outputNode = null;
      }
      scheduleScroll();
    };
    output.scrollTop = output.scrollHeight;
    try {
      await api.stream(`/api/terminal/sessions/${sessionId}/run`, { command }, {
        signal: state.terminalAbort.signal,
        onEvent(event) {
          if (!event) return;
          if (event.type === "output") {
            appendOutput(event.text);
          } else if (event.type === "start" && event.cwd) {
            $("studio-terminal-cwd").textContent = event.cwd;
          } else if (event.type === "done") {
            if (event.cwd) $("studio-terminal-cwd").textContent = event.cwd;
            setStatus(event.ok ? "Command finished" : `Exit code ${event.returncode}`);
          } else if (event.type === "error") {
            appendOutput(`\n${event.error}\n`);
          }
        },
      });
    } catch (error) {
      if (error.name !== "AbortError") {
        appendOutput(`\n${error.message}\n`);
        setStatus("Command failed");
      }
    } finally {
      state.terminalBusy = false;
      state.terminalAbort = null;
      paintTerminal();
      // The session's cwd or scrollback may have changed; refresh quietly.
      try {
        const data = await api("/api/terminal");
        const current = (data.sessions || []).find(item => item.id === sessionId);
        if (current) {
          current.output = output.textContent;
          state.terminal = current;
          $("studio-terminal-cwd").textContent = current.cwd;
        } else if (state.terminal && state.terminal.id === sessionId) {
          state.terminal = null;
          paintTerminal();
          setStatus("The terminal session closed");
        }
      } catch (error) {
        /* the visible output is still useful */
      }
    }
  }

  async function stopCommand() {
    if (!state.terminal) return;
    if (state.terminalAbort) state.terminalAbort.abort();
    try {
      await api(`/api/terminal/sessions/${state.terminal.id}/stop`, { body: {} });
      setStatus("Stopped");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function clearTerminal() {
    if (!state.terminal) return;
    try {
      const data = await api(`/api/terminal/sessions/${state.terminal.id}/clear`, { body: {} });
      state.terminal = data.session;
      paintTerminal();
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function suggestCommand() {
    const prompt = await Studio.prompt({
      title: "Write a command with AI",
      label: "What should the command do?",
      placeholder: "find the largest files changed this week",
      confirmLabel: "Draft command",
    });
    if (!prompt) return;
    const input = $("studio-terminal-input");
    const output = $("studio-terminal-output");
    try {
      const data = await api("/api/terminal/suggest", {
        body: {
          prompt,
          session: state.terminal ? state.terminal.id : "",
          context: output ? output.textContent.slice(-6000) : "",
        },
      });
      input.value = data.suggestion.command || "";
      input.focus();
      if (data.suggestion.explanation) {
        Studio.toast(data.suggestion.explanation, "info");
      }
      setStatus("Review the draft, then Run");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  /* -- browser ------------------------------------------------------------- */
  function ensureBrowser() {
    if (!state.browser) {
      state.browser = Studio.browserPanel.create("studio-browser", {
        key: "studio-browser",
        dock: false,
        onToggle(open) {
          if (!open) setStatus("");
        },
      });
      state.browser.mount();
    }
    state.browser.show();
    return state.browser;
  }

  function downloadText(name, text) {
    Studio.downloadBlob(name, new Blob([text], { type: "text/markdown;charset=utf-8" }));
  }

  async function capturePage() {
    ensureBrowser();
    let last = null;
    for (let attempt = 0; attempt < 40; attempt += 1) {
      const status = state.browser && state.browser.status;
      if (status && status.available === false) {
        Studio.toast(status.install_hint || status.reason
          || "The embedded browser is not installed.", "error");
        return null;
      }
      try {
        return await api("/api/workbench/browser");
      } catch (error) {
        last = error;
        if (!/Open the browser panel first|not running/i.test(error.message)) break;
        await new Promise(resolve => window.setTimeout(resolve, 300));
      }
    }
    Studio.toast(last ? last.message : "The browser is not ready.", "error");
    return null;
  }

  function pageMarkdown(capture) {
    const title = capture.title || "Captured page";
    return `# ${title}\n\nSource: ${capture.url || "(not recorded)"}\n\n${capture.text || ""}\n`;
  }

  async function downloadPage() {
    const data = await capturePage();
    if (!data) return;
    const capture = data.capture;
    const base = (capture.title || "page").toLowerCase()
      .replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60) || "page";
    downloadText(`${base}.md`, pageMarkdown(capture));
    Studio.toast(`Downloaded ${base}.md`, "success");
  }

  function proposalModal(proposal) {
    return new Promise(resolve => {
      const status = h("p", { class: "muted small", role: "status" });
      const preview = h("pre", {
        class: "studio-terminal-output",
        text: (proposal.content || "").slice(0, 6000),
      });
      const modal = Studio.overlay.modal({
        title: "Draft skill from the page",
        subtitle: "Review the generated skill before loading it for Chat and the IDE.",
        wide: true,
        content: h("div", { class: "stack" },
          h("p", { class: "small", text: proposal.description || "" }),
          h("p", { class: "muted tiny", text: `id: ${proposal.id} · ${(proposal.tags || []).join(", ")}` }),
          preview,
          status),
        onClose: () => resolve(false),
      });
      const load = h("button", { class: "button primary", type: "button", text: "Review & load" });
      load.addEventListener("click", async () => {
        load.disabled = true;
        status.textContent = "Running the security review…";
        try {
          const review = await api(`/api/skills/${encodeURIComponent(proposal.id)}/review`, {
            body: { content: proposal.content },
          });
          const verdict = review.review.verdict;
          status.textContent = `${verdict}: ${review.review.summary}`;
          if (verdict === "dangerous") {
            status.className = "auth-error";
            load.disabled = false;
            return;
          }
          if (verdict === "caution") {
            const ok = await Studio.confirm({
              title: "Load a skill the review marked caution?",
              message: review.review.summary || "Read the flags before loading.",
              confirmLabel: "Load anyway",
            });
            if (!ok) {
              load.disabled = false;
              return;
            }
          }
          await api(`/api/skills/${encodeURIComponent(proposal.id)}/install`, {
            body: {
              content: proposal.content,
              name: proposal.name,
              description: proposal.description,
            },
          });
          modal.close();
          Studio.toast(`Loaded ${proposal.name}.`, "success");
          Studio.views.go("skills");
          resolve(true);
        } catch (error) {
          status.className = "auth-error";
          status.textContent = error.message;
          load.disabled = false;
        }
      });
      const cancel = h("button", { class: "button", type: "button", text: "Cancel" });
      cancel.addEventListener("click", () => modal.close());
      modal.footer.append(cancel, load);
    });
  }

  async function createSkillFromPage() {
    const instructions = await Studio.prompt({
      title: "Create a skill from this page",
      label: "What should the skill help an agent do?",
      placeholder: "turn this page into a checklist for setting up the API",
      confirmLabel: "Draft skill",
    });
    if (instructions === null) return;
    const captured = await capturePage();
    if (!captured) return;
    const modal = Studio.overlay.modal({
      title: "Drafting a skill…",
      subtitle: "Reading the shared browser page and writing a reviewable SKILL.md.",
      content: h("p", { class: "muted small", text: "This uses the configured chat model." }),
    });
    try {
      const data = await api("/api/skills/draft", {
        body: {
          title: captured.capture.title,
          url: captured.capture.url,
          text: captured.capture.text,
          instructions,
        },
      });
      modal.close();
      await proposalModal(data.proposal);
    } catch (error) {
      modal.close();
      Studio.toast(error.message, "error");
    }
  }

  /* -- assistant ----------------------------------------------------------- */
  function contextLabel() {
    const parts = [];
    if ($("studio-assistant-browser") && $("studio-assistant-browser").checked) {
      parts.push("current page");
    }
    if ($("studio-assistant-terminal") && $("studio-assistant-terminal").checked) {
      parts.push(state.terminal ? "terminal" : "terminal (not open)");
    }
    return parts.length ? `Context: ${parts.join(", ")}` : "Context: none";
  }

  function updateContextLabel() {
    const node = $("studio-assistant-context-label");
    if (node) node.textContent = contextLabel();
  }

  function appendTurn(role, text) {
    const transcript = $("studio-assistant-transcript");
    const body = h("div", { class: role === "assistant" ? "markdown" : "text", text });
    const turn = h("div", { class: `studio-assistant-turn ${role}` }, body);
    transcript.append(turn);
    transcript.scrollTop = transcript.scrollHeight;
    return { turn, body };
  }

  async function sendAssistant() {
    if (state.assistantBusy) return;
    const input = $("studio-assistant-input");
    const prompt = input.value.trim();
    if (!prompt) return;
    input.value = "";
    state.assistantBusy = true;
    $("studio-assistant-send").disabled = true;
    $("studio-assistant-stop").classList.remove("hidden");
    appendTurn("user", prompt);
    const reply = appendTurn("assistant", "");
    const status = $("studio-assistant-status");
    status.textContent = "Thinking…";
    state.assistantAbort = new AbortController();
    let text = "";
    let paintedText = "";
    let paintFrame = 0;
    let settled = false;
    let completed = false;
    /* Stream deltas append to one text node instead of replacing the whole
       body string and scrolling the turn through every ancestor each frame. */
    let replyText = typeof document.createTextNode === "function" ? document.createTextNode("") : null;
    if (replyText && typeof reply.body.append === "function") reply.body.append(replyText);
    else replyText = null;
    const paint = () => {
      paintFrame = 0;
      if (settled) return;
      if (replyText && text.startsWith(paintedText)) {
        const tail = text.slice(paintedText.length);
        if (tail) {
          if (typeof replyText.appendData === "function") replyText.appendData(tail);
          else replyText.nodeValue = text;
        }
      } else {
        reply.body.textContent = text;
        replyText = null;
      }
      paintedText = text;
      const transcript = $("studio-assistant-transcript");
      if (transcript) transcript.scrollTop = transcript.scrollHeight;
    };
    const schedulePaint = () => {
      if (paintFrame || settled) return;
      paintFrame = typeof requestAnimationFrame === "function"
        ? requestAnimationFrame(paint) : setTimeout(paint, 16);
    };
    const cancelPaint = () => {
      if (!paintFrame) return;
      if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(paintFrame);
      else clearTimeout(paintFrame);
      paintFrame = 0;
    };
    try {
      await api.stream("/api/workbench/assistant/stream", {
        prompt,
        include_browser: Boolean($("studio-assistant-browser").checked),
        include_terminal: Boolean($("studio-assistant-terminal").checked),
        terminal_session: state.terminal ? state.terminal.id : "",
        view: Studio.views.current || "",
      }, {
        signal: state.assistantAbort.signal,
        onEvent(event) {
          if (!event) return;
          if (event.type === "delta" && event.text) {
            text += event.text;
            schedulePaint();
          } else if (event.type === "done") {
            settled = true;
            completed = true;
            cancelPaint();
            text = event.reply || text;
            reply.body.innerHTML = Studio.markdown.render(text);
            status.textContent = "";
          } else if (event.type === "error") {
            settled = true;
            completed = true;
            cancelPaint();
            reply.turn.classList.add("error");
            reply.body.textContent = event.error || "The assistant failed.";
            status.textContent = "";
          }
        },
      });
      settled = true;
      cancelPaint();
      if (!completed) {
        reply.body.textContent = text || "No reply.";
      }
    } catch (error) {
      if (error.name === "AbortError") {
        reply.body.textContent = `${text}\n(stopped)`;
      } else {
        reply.turn.classList.add("error");
        reply.body.textContent = error.message;
        status.textContent = "";
      }
    } finally {
      settled = true;
      cancelPaint();
      state.assistantBusy = false;
      state.assistantAbort = null;
      if (status.textContent === "Thinking…") status.textContent = "";
      $("studio-assistant-send").disabled = false;
      $("studio-assistant-stop").classList.add("hidden");
    }
  }

  function stopAssistant() {
    if (state.assistantAbort) state.assistantAbort.abort();
    setStatus("Stopped");
  }

  function clearAssistant() {
    state.turns = [];
    Studio.ui.render($("studio-assistant-transcript"));
    $("studio-assistant-status").textContent = "";
  }

  /* -- mount --------------------------------------------------------------- */
  function mount() {
    if (state.mounted) return;
    state.mounted = true;
    for (const [id, name] of Object.entries({
      "workbench-terminal": "terminal", "workbench-browser": "globe",
      "workbench-assistant": "sparkle", "shell-settings": "settings",
      "studio-dock-close": "x", "studio-browser-menu": "more",
    })) {
      const button = $(id);
      if (button && !button.children.length) button.append(icon(name, "small"));
    }
    $("workbench-terminal").addEventListener("click", () => toggle("terminal"));
    $("workbench-browser").addEventListener("click", () => toggle("browser"));
    $("workbench-assistant").addEventListener("click", () => toggle("assistant"));
    $("shell-settings").addEventListener("click", () => Studio.views.go("settings"));
    $("studio-dock-close").addEventListener("click", close);
    const tabs = $("studio-dock-tabs");
    Studio.ui.tabs(tabs, setTab);
    tabs.addEventListener("keydown", event => {
      if (event.key === "Escape") close();
    });
    // The browser panel has its own close button; closing it keeps the dock open
    // on the assistant so the user is never left looking at an empty tab.
    $("studio-browser-close").addEventListener("click", () => setTab("assistant"));

    $("studio-terminal-form").addEventListener("submit", event => {
      event.preventDefault();
      void runCommand();
    });
    $("studio-terminal-input").addEventListener("keydown", event => {
      const history = (state.terminal && state.terminal.history) || [];
      if (!history.length || !["ArrowUp", "ArrowDown"].includes(event.key)) return;
      event.preventDefault();
      if (state.historyIndex < 0) state.historyDraft = $("studio-terminal-input").value;
      if (event.key === "ArrowUp") {
        state.historyIndex = state.historyIndex < 0
          ? history.length - 1 : Math.max(0, state.historyIndex - 1);
      } else {
        state.historyIndex = state.historyIndex < 0
          ? -1 : Math.min(history.length - 1, state.historyIndex + 1);
      }
      $("studio-terminal-input").value = state.historyIndex < 0
        ? state.historyDraft : history[state.historyIndex];
    });
    $("studio-terminal-new").addEventListener("click", () => void loadTerminal(true));
    $("studio-terminal-clear").addEventListener("click", () => void clearTerminal());
    $("studio-terminal-stop").addEventListener("click", () => void stopCommand());
    $("studio-terminal-ai").addEventListener("click", () => void suggestCommand());

    $("studio-browser-capture").addEventListener("click", () => void createSkillFromPage());
    $("studio-browser-download").addEventListener("click", () => void downloadPage());

    $("studio-assistant-send").addEventListener("click", () => void sendAssistant());
    $("studio-assistant-stop").addEventListener("click", stopAssistant);
    $("studio-assistant-clear").addEventListener("click", clearAssistant);
    $("studio-assistant-input").addEventListener("keydown", event => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        void sendAssistant();
      }
    });
    $("studio-assistant-input").addEventListener("input", () => {
      $("studio-assistant-send").disabled = !$("studio-assistant-input").value.trim()
        || state.assistantBusy;
    });
    for (const id of ["studio-assistant-browser", "studio-assistant-terminal"]) {
      $(id).addEventListener("change", updateContextLabel);
    }
    $("studio-assistant-input").disabled = false;
    if (Studio.panels) {
      Studio.panels.attach($("studio-dock"), {
        id: "studio-dock", title: "Workbench", controls: ".studio-dock-head",
        width: 480, height: 520, minWidth: 300, minHeight: 220,
      });
    }

    Studio.shortcut("mod+alt+`", () => toggle("terminal"));
    Studio.shortcut("mod+alt+g", () => toggle("browser"));
    Studio.shortcut("mod+alt+a", () => toggle("assistant"));
    updateContextLabel();
  }

  Studio.workbench = {
    mount,
    start: mount,
    open,
    close,
    toggle,
    setTab,
    ensureTerminal,
    ensureBrowser,
    createSkillFromPage,
    downloadPage,
    get terminal() { return state.terminal; },
  };
})();
