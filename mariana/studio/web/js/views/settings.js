"use strict";

/* Studio Settings: one validated document for every Studio-wide option. */
(function () {
  const Studio = window.Studio;
  const { $, $$, h, api, icon } = Studio;

  const state = {
    data: null,
    auth: null,
    users: [],
    mcp: [],
    acp: [],
    team: null,
    transports: [],
    remote: null,
    workbench: null,
    loading: false,
    commands: { mcp: [], acp: [] },
  };

  const COMMAND_FIELDS = {
    mcp: { label: "MCP server", prefix: "mcp", auto: false },
    acp: { label: "ACP agent", prefix: "acp", auto: true },
  };

  function field(id) {
    return $(id);
  }

  function value(id) {
    const node = field(id);
    return node ? node.value : "";
  }

  function checked(id) {
    const node = field(id);
    return Boolean(node && node.checked);
  }

  function setValue(id, next) {
    const node = field(id);
    if (node) node.value = next === undefined || next === null ? "" : next;
  }

  function setChecked(id, next) {
    const node = field(id);
    if (node) node.checked = Boolean(next);
  }

  function message(text, tone) {
    const node = $("settings-message");
    if (!node) return;
    node.textContent = text || "";
    node.className = `muted small${tone ? ` ${tone}` : ""}`;
  }

  function statusNode(id, text, tone) {
    const node = $(id);
    if (!node) return;
    node.textContent = text || "";
    node.className = `settings-status${tone ? ` ${tone}` : ""}`;
  }

  function applyAppearance(appearance) {
    if (!appearance) return;
    // A quick theme choice in this browser wins over the stored value; other
    // browsers pick up the stored theme on their first visit.
    const local = Studio.store.get("theme", "");
    if (Studio.theme && Studio.theme.set) {
      Studio.theme.set(local || appearance.theme || "system");
    }
    document.documentElement.dataset.density = appearance.density || "comfortable";
    document.documentElement.dataset.reduceMotion = appearance.reduce_motion ? "true" : "false";
    document.documentElement.style.setProperty(
      "--ui-font-scale", String((Number(appearance.font_scale) || 100) / 100));
  }

  function commandRow(kind, entry, runtime) {
    const info = COMMAND_FIELDS[kind];
    const row = h("div", { class: "settings-command", "data-kind": kind });
    const id = h("input", {
      type: "text", value: entry.id || "", placeholder: "id", spellcheck: "false",
      "data-field": "id", "aria-label": `${info.label} id`,
    });
    const name = h("input", {
      type: "text", value: entry.name || "", placeholder: "Display name",
      "data-field": "name", "aria-label": `${info.label} name`,
    });
    const command = h("input", {
      type: "text", value: entry.command || "", placeholder: "Command (absolute path or on PATH)",
      spellcheck: "false", "data-field": "command", "aria-label": `${info.label} command`,
    });
    const args = h("textarea", {
      rows: 2, value: (entry.args || []).join("\n"), placeholder: "One argument per line",
      spellcheck: "false", "data-field": "args", "aria-label": `${info.label} arguments`,
    });
    const cwd = h("input", {
      type: "text", value: entry.cwd || "", placeholder: "Working folder (optional)",
      spellcheck: "false", "data-field": "cwd", "aria-label": `${info.label} working folder`,
    });
    const env = h("textarea", {
      rows: 2, value: "", spellcheck: "false", "data-field": "env",
      placeholder: entry.has_env
        ? "Environment is stored; leave blank to keep it, or enter KEY=value lines to merge into it"
        : "Environment: KEY=value, one per line (write-only)",
      "aria-label": `${info.label} environment`,
    });
    const enabled = h("label", { class: "check" },
      h("input", {
        type: "checkbox", checked: entry.enabled !== false, "data-field": "enabled",
      }), "Enabled");
    const rowActions = h("div", { class: "settings-command-actions" });
    const remove = h("button", {
      class: "button small ghost", type: "button", text: "Remove",
    });
    remove.addEventListener("click", () => {
      // A freshly added row has no id, so match its state object directly: an id
      // filter would leave it in state and the next render would bring it back.
      state.commands[kind] = (state.commands[kind] || []).filter(item => item !== entry);
      row.remove();
    });
    rowActions.append(remove);
    if (runtime) {
      rowActions.append(h("span", {
        class: `badge ${runtime.running ? "success" : runtime.error ? "failed" : ""}`,
        text: runtime.running
          ? (kind === "mcp"
            ? `${runtime.tools_count || 0} tool${runtime.tools_count === 1 ? "" : "s"}`
            : "Running")
          : runtime.error ? "Error" : "Stopped",
      }));
      const toggle = h("button", {
        class: "button small", type: "button",
        text: runtime.running ? "Stop" : "Start",
        disabled: !entry.id,
      });
      toggle.addEventListener("click", async () => {
        toggle.disabled = true;
        try {
          const verb = runtime.running ? "stop" : "start";
          const base = kind === "mcp"
            ? `/api/mcp/servers/${encodeURIComponent(entry.id)}`
            : `/api/acp/agents/${encodeURIComponent(entry.id)}`;
          await api(`${base}/${verb}`, { body: {} });
          await loadRuntimes();
          message(`${info.label} ${entry.id} ${verb === "start" ? "started" : "stopped"}.`, "success");
        } catch (error) {
          statusNode(`settings-${kind}-status`, error.message, "danger");
        } finally {
          toggle.disabled = false;
        }
      });
      rowActions.append(toggle);
      if (runtime.error) {
        rowActions.append(h("span", { class: "muted tiny", text: runtime.error }));
      }
    }
    if (info.auto) {
      row.append(h("label", { class: "check" },
        h("input", {
          type: "checkbox", checked: Boolean(entry.auto_approve), "data-field": "auto_approve",
        }), "Auto-approve permission requests"), h("span"));
    }
    row.prepend(
      h("div", { class: "settings-command-head" },
        h("span", { class: "badge", text: entry.id || "new" }),
        h("span", { class: "spacer" }),
        rowActions),
      h("div", { class: "settings-command-grid" }, id, name, command, cwd),
      args, env, enabled);
    return row;
  }

  function renderCommands(kind) {
    const list = $(`settings-${kind}-list`);
    if (!list) return;
    Studio.ui.render(list);
    const entries = state.commands[kind] || [];
    const runtime = kind === "mcp" ? state.mcp : state.acp;
    if (!entries.length) {
      list.append(Studio.ui.empty({
        icon: kind === "mcp" ? "server" : "agents",
        title: `No ${COMMAND_FIELDS[kind].label.toLowerCase()} configured`,
        text: kind === "mcp"
          ? "Add a local MCP server to expose its tools to the IDE agent."
          : "Add an ACP agent to delegate tasks from the IDE.",
      }));
      return;
    }
    for (const entry of entries) {
      const match = runtime.find(item => item.id === entry.id);
      list.append(commandRow(kind, entry, match));
    }
  }

  function collectCommands(kind) {
    const list = $(`settings-${kind}-list`);
    if (!list) return [];
    const commands = [];
    for (const row of $$(".settings-command", list)) {
      const read = name => {
        const node = row.querySelector(`[data-field="${name}"]`);
        return node ? node.value : "";
      };
      const flag = name => {
        const node = row.querySelector(`[data-field="${name}"]`);
        return Boolean(node && node.checked);
      };
      const environment = {};
      for (const line of read("env").split("\n")) {
        const match = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/.exec(line);
        if (match) environment[match[1]] = match[2];
      }
      const entry = {
        id: read("id").trim().toLowerCase(),
        name: read("name").trim(),
        command: read("command").trim(),
        args: read("args").split("\n").map(item => item.trim()).filter(Boolean),
        cwd: read("cwd").trim(),
        enabled: flag("enabled"),
        auto_approve: kind === "acp" ? flag("auto_approve") : false,
      };
      if (Object.keys(environment).length) entry.env = environment;
      if (!entry.id && !entry.command) continue;
      if (!entry.id && entry.name) {
        entry.id = entry.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
      }
      if (!entry.name) entry.name = entry.id;
      commands.push(entry);
    }
    return commands;
  }

  function renderUsers() {
    const host = $("settings-users");
    if (!host) return;
    Studio.ui.render(host);
    if (!state.users.length) {
      host.append(h("p", { class: "muted small", text: "No accounts yet. Sign-in creates the default admin account when enabled." }));
      return;
    }
    for (const user of state.users) {
      const role = h("select", { "aria-label": `Role for ${user.username}` });
      for (const name of ["admin", "operator", "viewer"]) {
        role.append(h("option", { value: name, text: name, selected: user.role === name }));
      }
      role.addEventListener("change", () => void updateUser(user, { role: role.value }));
      const disabled = h("input", { type: "checkbox", checked: Boolean(user.disabled) });
      disabled.addEventListener("change", () => void updateUser(user, { disabled: disabled.checked }));
      const reset = h("button", {
        class: "button small ghost", type: "button", text: "Password",
        title: `Reset the password for ${user.username}`,
      });
      reset.addEventListener("click", () => void resetPassword(user));
      const remove = h("button", {
        class: "button small ghost", type: "button", text: "Remove",
      });
      remove.addEventListener("click", () => void deleteUser(user));
      host.append(h("div", { class: "settings-user" },
        h("div", { class: "grow" },
          h("strong", { text: user.display_name || user.username }),
          h("span", { class: "muted tiny", text: ` · ${user.username}` })),
        h("label", { class: "check" }, disabled, "Disabled"),
        role,
        reset,
        remove));
    }
  }

  async function resetPassword(user) {
    const password = await Studio.prompt({
      title: `Reset password for ${user.username}`,
      label: "New password",
      type: "password",
      confirmLabel: "Reset password",
    });
    if (password === null) return;
    if (!password) {
      statusNode("settings-user-status", "Enter a password.", "danger");
      return;
    }
    await updateUser(user, { password });
  }

  async function refreshAuthState() {
    if (!Studio.auth) return;
    const status = await Studio.auth.refresh();
    if (status) {
      state.auth = { auth: status };
      renderAuth();
    }
  }

  async function updateUser(user, patch) {
    try {
      await api(`/api/auth/users/${encodeURIComponent(user.id)}`, { method: "PATCH", body: patch });
      await refreshAuthState();
      await loadUsers();
      statusNode("settings-user-status", "Account updated.", "success");
    } catch (error) {
      statusNode("settings-user-status", error.message, "danger");
      await refreshAuthState();
      await loadUsers();
    }
  }

  async function deleteUser(user) {
    const ok = await Studio.confirm({
      title: `Remove ${user.username}?`,
      message: "Their sessions end immediately. You can sign in as another account afterwards.",
      confirmLabel: "Remove account",
      danger: true,
    });
    if (!ok) return;
    try {
      await api(`/api/auth/users/${encodeURIComponent(user.id)}`, { method: "DELETE" });
      await refreshAuthState();
      await loadUsers();
      statusNode("settings-user-status", "Account removed.", "success");
    } catch (error) {
      statusNode("settings-user-status", error.message, "danger");
    }
  }

  async function loadUsers() {
    try {
      const data = await api("/api/auth/users");
      state.users = data.users || [];
    } catch (error) {
      state.users = [];
    }
    renderUsers();
  }

  async function loadRuntimes() {
    try {
      const [mcp, acp] = await Promise.all([api("/api/mcp"), api("/api/acp")]);
      state.mcp = mcp.servers || [];
      state.acp = acp.agents || [];
    } catch (error) {
      state.mcp = [];
      state.acp = [];
    }
    renderCommands("mcp");
    renderCommands("acp");
    statusNode("settings-mcp-status", state.mcp.length
      ? `${state.mcp.filter(item => item.running).length} of ${state.mcp.length} MCP server(s) running.`
      : "No MCP servers are configured.");
    statusNode("settings-acp-status", state.acp.length
      ? `${state.acp.filter(item => item.running).length} of ${state.acp.length} ACP agent(s) running.`
      : "No ACP agents are configured.");
  }

  function renderTeam() {
    const team = (state.data && state.data.team) || {};
    setChecked("settings-team-enabled", team.enabled);
    setValue("settings-team-name", team.display_name);
    setValue("settings-team-stun", (team.stun_urls || []).join("\n"));
    setValue("settings-team-turn-url", team.turn_url);
    setValue("settings-team-turn-user", team.turn_username);
    setValue("settings-team-turn-credential", "");
    setValue("settings-team-max-rooms", team.max_rooms || 8);
    setValue("settings-team-max-members", team.max_members || 16);
    setValue("settings-team-transports", (team.enabled_transports || []).join(", "));
    const select = $("settings-team-transport");
    if (select) {
      const current = team.default_transport || "auto";
      Studio.clear(select);
      const methods = state.transports.length
        ? state.transports
        : [{ id: "auto", label: "Automatic", available: true, reason: "" }];
      for (const item of methods) {
        const option = h("option", {
          value: item.id,
          text: `${item.label}${item.available ? "" : " · needs setup"}`,
        });
        option.disabled = item.enabled === false;
        select.append(option);
      }
      select.value = methods.some(item => item.id === current && item.enabled !== false)
        ? current : "auto";
    }
    if (state.transports.length) {
      const unavailable = state.transports.filter(item => !item.available
        && item.id !== "auto" && item.id !== "lan");
      statusNode("settings-team-methods",
        unavailable.length
          ? `Local setup missing for: ${unavailable.map(item => item.id).join(", ")}. `
            + "Each method still works when the room is reached through that network."
          : "Every connection method is available locally.",
        unavailable.length ? "warning" : "success");
    }
    const remote = state.remote || {};
    if (remote.platform) {
      const viewers = remote.viewers || {};
      statusNode("settings-remote-capabilities",
        `${remote.platform} · address ${remote.address || "unknown"} · VNC viewer ${viewers.vnc || "not installed"} · RDP viewer ${viewers.rdp || "not installed"} · screen share ready`,
        "success");
    }
  }

  function renderAuth() {
    const auth = (state.auth && state.auth.auth) || {};
    const access = (state.data && state.data.access_control) || {};
    setChecked("settings-auth-enabled", access.enabled);
    const admin = !auth.enabled || auth.can_admin;
    const badge = $("settings-role");
    badge.textContent = auth.enabled
      ? (auth.user ? `${auth.user.display_name || auth.user.username} · ${auth.user.role}` : "Signed out")
      : "Owner mode";
    badge.className = `badge ${auth.enabled && !admin ? "warning" : "success"}`;
    $("settings-save").disabled = !admin;
    $("settings-save-foot").disabled = !admin;
    $("settings-user-form").classList.toggle("hidden", !admin);
    const accountPanel = $("settings-users") && $("settings-users").closest(".settings-callout");
    if (accountPanel) accountPanel.classList.toggle("hidden", !admin);
    $("settings-password-form").classList.toggle("hidden", !auth.enabled || !auth.user);
    if (!admin) {
      message("Only an administrator can change settings.", "warning");
    }
  }

  function renderModels() {
    const settings = state.data || {};
    setChecked("settings-discover-local", settings.discover_local);
    setValue("settings-ollama-url", settings.ollama_url);
    setValue("settings-gguf-runtime", settings.gguf_runtime || "auto");
    setValue("settings-idle-unload", settings.idle_unload_minutes);
    setValue("settings-compaction", settings.compaction_percent);
    setChecked("settings-check-updates", settings.check_for_updates);
    setChecked("settings-auto-install", settings.auto_install_dependencies);
    setChecked("settings-global-instructions", settings.use_global_instructions);
    setValue("settings-model-dirs", (settings.model_dirs || []).join("\n"));
  }

  function renderWorkbench() {
    const settings = state.data || {};
    const workbench = settings.workbench || {};
    setValue("settings-terminal-shell", workbench.terminal_shell);
    setValue("settings-terminal-font-size", workbench.terminal_font_size || 13);
    setValue("settings-browser-home", workbench.browser_home);
    setValue("settings-assistant-instructions", workbench.assistant_instructions);
    setChecked("settings-keep-terminals", workbench.keep_terminals !== false);
    setChecked("settings-allow-os", settings.allow_os_access);
    const select = $("settings-assistant-model");
    select.value = workbench.assistant_model || "";
    const status = state.workbench || {};
    const browser = status.browser || {};
    const terminal = status.terminal || {};
    statusNode("settings-workbench-status",
      `Terminal ${terminal.enabled ? "ready" : "needs OS access"} · browser ${browser.running ? `showing ${browser.title || browser.url || "a page"}` : browser.available ? "ready" : "needs Playwright"}.`,
      terminal.enabled || browser.available ? "success" : "warning");
  }

  function renderAbout() {
    const host = $("settings-about-body");
    Studio.ui.render(host);
    const facts = [
      ["Version", (Studio.state && Studio.state.version) || "unknown"],
      ["Project folder", (Studio.state && Studio.state.root) || "unknown"],
      ["Device", (Studio.state && Studio.state.device) || "unknown"],
    ];
    host.append(h("dl", { class: "settings-facts" },
      ...facts.flatMap(([label, text]) => [
        h("dt", { text: label }), h("dd", { text: String(text) }),
      ])));
  }

  function render() {
    if (!state.data) return;
    const appearance = state.data.appearance || {};
    setValue("settings-theme",
      Studio.store.get("theme", "") || appearance.theme || "system");
    setValue("settings-density", appearance.density || "comfortable");
    setValue("settings-font-scale", appearance.font_scale || 100);
    setChecked("settings-reduce-motion", appearance.reduce_motion);
    renderWorkbench();
    renderModels();
    renderTeam();
    renderAuth();
    renderAbout();
    state.commands.mcp = (state.data.mcp_servers || []).map(item => ({ ...item }));
    state.commands.acp = (state.data.acp_agents || []).map(item => ({ ...item }));
    renderCommands("mcp");
    renderCommands("acp");
    applyAppearance(appearance);
  }

  async function load() {
    if (state.loading) return;
    state.loading = true;
    message("Loading…");
    try {
      const [settings, auth, workbench, team, transports, remote] = await Promise.all([
        api("/api/settings"),
        api("/api/auth/status").catch(() => null),
        api("/api/workbench").catch(() => null),
        api("/api/team").catch(() => null),
        api("/api/team/transports").catch(() => null),
        api("/api/team/remote").catch(() => null),
      ]);
      state.data = settings.settings;
      state.auth = auth;
      state.workbench = workbench && workbench.workbench;
      state.team = team;
      state.transports = (transports && transports.transports)
        || (team && team.transports) || [];
      state.remote = remote && remote.remote;
      await loadUsers();
      await loadRuntimes();
      // The model options must exist before renderWorkbench() assigns the stored
      // choice, otherwise the select drops the value and a save erases it.
      await loadModels(state.data.workbench && state.data.workbench.assistant_model);
      render();
      message("Loaded.", "success");
    } catch (error) {
      message(error.message, "danger");
    } finally {
      state.loading = false;
    }
  }

  async function loadModels(preferred) {
    const select = $("settings-assistant-model");
    const workbench = (state.data && state.data.workbench) || {};
    const stored = workbench.assistant_model || "";
    // On the first load the select still holds only its markup default, so the
    // fetched settings win; a later refresh keeps whatever is already chosen.
    const current = preferred !== undefined ? preferred : (select.value || stored);
    let models = [];
    try {
      const data = await api("/api/models");
      models = data.models || [];
    } catch (error) {
      /* the default option and a stored choice remain selectable */
    }
    const options = [
      ["", "Default chat model"],
      ...models
        .filter(model => model.available !== false)
        .map(model => [model.id, model.name || model.id]),
    ];
    // A saved model can be missing from the catalog (unplugged drive, removed
    // folder, offline endpoint). Keep it as an explicit option so rendering and
    // saving cannot silently replace it with the default.
    if (current && !options.some(([id]) => id === current)) {
      options.push([current, `${current} (unavailable)`]);
    }
    Studio.ui.selectOptions(select, options, current);
  }

  function collect() {
    const settings = state.data || {};
    const modelDirs = value("settings-model-dirs").split("\n")
      .map(item => item.trim()).filter(Boolean);
    const team = {
      enabled: checked("settings-team-enabled"),
      display_name: value("settings-team-name").trim(),
      stun_urls: value("settings-team-stun").split("\n").map(item => item.trim()).filter(Boolean),
      turn_url: value("settings-team-turn-url").trim(),
      turn_username: value("settings-team-turn-user").trim(),
      default_transport: value("settings-team-transport") || "auto",
      enabled_transports: value("settings-team-transports").split(",")
        .map(item => item.trim().toLowerCase()).filter(Boolean),
      max_rooms: Number(value("settings-team-max-rooms")),
      max_members: Number(value("settings-team-max-members")),
    };
    const credential = value("settings-team-turn-credential");
    if (credential) team.turn_credential = credential;
    const patch = {
      appearance: {
        theme: value("settings-theme"),
        accent: (state.data && state.data.appearance && state.data.appearance.accent) || "",
        density: value("settings-density"),
        font_scale: Number(value("settings-font-scale")),
        reduce_motion: checked("settings-reduce-motion"),
      },
      workbench: {
        terminal_shell: value("settings-terminal-shell").trim(),
        terminal_font_size: Number(value("settings-terminal-font-size")),
        browser_home: value("settings-browser-home").trim(),
        assistant_model: value("settings-assistant-model"),
        assistant_instructions: value("settings-assistant-instructions"),
        keep_terminals: checked("settings-keep-terminals"),
      },
      team,
      access_control: {
        enabled: checked("settings-auth-enabled"),
      },
      mcp_servers: collectCommands("mcp"),
      acp_agents: collectCommands("acp"),
      discover_local: checked("settings-discover-local"),
      ollama_url: value("settings-ollama-url").trim(),
      gguf_runtime: value("settings-gguf-runtime"),
      idle_unload_minutes: Number(value("settings-idle-unload")),
      compaction_percent: Number(value("settings-compaction")),
      check_for_updates: checked("settings-check-updates"),
      auto_install_dependencies: checked("settings-auto-install"),
      use_global_instructions: checked("settings-global-instructions"),
      allow_os_access: checked("settings-allow-os"),
      model_dirs: modelDirs,
    };
    return patch;
  }

  async function save() {
    if (state.loading) return;
    state.loading = true;
    message("Saving…");
    const wasEnabled = Boolean(state.data && state.data.access_control
      && state.data.access_control.enabled);
    try {
      const patch = collect();
      const data = await api("/api/settings", { method: "PUT", body: patch });
      state.data = data.settings;
      // The PUT response is canonical. Rebuild the rows from it so a later
      // runtime refresh cannot render the pre-save snapshot and drop an edit or
      // a newly added entry.
      state.commands.mcp = (state.data.mcp_servers || []).map(item => ({ ...item }));
      state.commands.acp = (state.data.acp_agents || []).map(item => ({ ...item }));
      applyAppearance(state.data.appearance);
      const nowEnabled = Boolean(state.data.access_control && state.data.access_control.enabled);
      message("Saved. Some changes take effect on the next request.", "success");
      if (nowEnabled && !wasEnabled) {
        Studio.toast("Sign-in is on. Default account: admin / admin. Sign in, then change the password.",
          "success");
        // The gate appears on the next handshake; skip other API calls until signed in.
        if (Studio.auth) await Studio.auth.refresh();
        return;
      }
      Studio.toast("Settings saved.", "success");
      await refreshAuthState();
      await loadRuntimes();
      renderAuth();
    } catch (error) {
      message(error.message, "danger");
      Studio.toast(error.message, "error");
    } finally {
      state.loading = false;
    }
  }

  function addCommand(kind) {
    // Snapshot the DOM first: edits in the other rows are not in state yet, and
    // re-rendering from state would discard them.
    state.commands[kind] = [...collectCommands(kind), {
      id: "", name: "", command: "", args: [], cwd: "", enabled: true,
      auto_approve: false,
    }];
    renderCommands(kind);
  }

  function wire() {
    Studio.ui.tabs($("settings-tabs"), tab => {
      if (tab === "about") renderAbout();
      if (tab === "integrations") void loadRuntimes();
      const hash = new URLSearchParams(window.location.hash.split("?")[1] || "");
      hash.set("tab", tab);
      history.replaceState(null, "", `#/settings?${hash.toString()}`);
    });
    $("settings-refresh").addEventListener("click", () => void load());
    $("settings-revert").addEventListener("click", () => void load());
    $("settings-save").addEventListener("click", () => void save());
    $("settings-save-foot").addEventListener("click", () => void save());
    $("settings-mcp-add").addEventListener("click", () => addCommand("mcp"));
    $("settings-acp-add").addEventListener("click", () => addCommand("acp"));
    $("settings-update-check").addEventListener("click", () => Studio.updates.open());
    $("settings-open-updates").addEventListener("click", () => Studio.updates.open());
    $("settings-open-models").addEventListener("click", () => Studio.views.go("models"));
    $("settings-open-ide-agent").addEventListener("click", () => Studio.views.go("ide"));
    $("settings-open-team").addEventListener("click", () => {
      Studio.store.set("ide-open-team", true);
      Studio.views.go("ide");
    });
    $("settings-team-save-hint").addEventListener("click", () => void save());
    $("settings-theme").addEventListener("change", () => {
      if (Studio.theme) Studio.theme.set(value("settings-theme"));
    });
    $("settings-density").addEventListener("change", () => {
      document.documentElement.dataset.density = value("settings-density");
    });
    $("settings-reduce-motion").addEventListener("change", () => {
      document.documentElement.dataset.reduceMotion = checked("settings-reduce-motion") ? "true" : "false";
    });
    $("settings-font-scale").addEventListener("change", () => {
      const scale = Math.max(80, Math.min(160, Number(value("settings-font-scale")) || 100));
      document.documentElement.style.setProperty("--ui-font-scale", String(scale / 100));
    });
    $("settings-user-form").addEventListener("submit", async event => {
      event.preventDefault();
      statusNode("settings-user-status", "Adding…");
      try {
        await api("/api/auth/users", {
          body: {
            username: value("settings-user-username").trim(),
            display_name: value("settings-user-display").trim(),
            password: value("settings-user-password"),
            role: value("settings-user-role"),
          },
        });
        $("settings-user-form").reset();
        statusNode("settings-user-status", "Account added.", "success");
        await loadUsers();
      } catch (error) {
        statusNode("settings-user-status", error.message, "danger");
      }
    });
    $("settings-password-form").addEventListener("submit", async event => {
      event.preventDefault();
      statusNode("settings-password-status", "Changing…");
      try {
        await api("/api/auth/password", {
          body: {
            current_password: value("settings-password-current"),
            password: value("settings-password-new"),
          },
        });
        $("settings-password-form").reset();
        statusNode("settings-password-status",
          "Password changed. Sign in again with the new password.", "success");
        if (Studio.auth) await Studio.auth.refresh();
      } catch (error) {
        statusNode("settings-password-status", error.message, "danger");
      }
    });
    for (const node of $$("#settings-view input, #settings-view textarea, #settings-view select")) {
      node.addEventListener("input", () => message("Unsaved changes."));
    }
  }

  Studio.views.register("settings", {
    title: "Settings",
    subtitle: "Unified Studio configuration",
    init: wire,
    activate(parameters) {
      void load().then(() => {
        if (parameters && parameters.tab) Studio.ui.tabs($("settings-tabs")).select(parameters.tab, false);
        applyAppearance(state.data && state.data.appearance);
      });
    },
  });
})();
