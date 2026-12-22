"use strict";

/* Studio.providers: one endpoint flow for every model picker.
   Chat, Agents, the IDE and the Models view all open the same dialog and the
   same provider menu, so an external API added anywhere appears everywhere.
   Providers whose plan is sold as a subscription (Claude, Kimi, Gemini) also
   offer their official sign-in here; tokens stay on the backend. */
(function () {
  const Studio = window.Studio;
  const { api, h } = Studio;

  let cached = null;
  let pending = null;

  /* Provider presets are small metadata; load them once and share the cache. */
  function ensure(force = false) {
    if (force) cached = null;
    if (cached) return Promise.resolve(cached);
    if (pending) return pending;
    const request = api("/api/models/providers").then(data => {
      cached = data.providers || [];
      return cached;
    }).finally(() => {
      if (pending === request) pending = null;
    });
    pending = request;
    return request;
  }

  async function refreshCatalog() {
    try {
      await Studio.models.load(true);
      Studio.toast("Model catalog refreshed.", "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  /* OAuth sessions carry the browser URL as auth_url; device sessions carry
     the verification page as verification_url.  Open whichever exists so the
     link and copy button never act on an empty href. */
  function loginUrl(session) {
    return (session && (session.auth_url || session.verification_url)) || "";
  }

  /* The single add/edit endpoint dialog used by every view. */
  async function addEndpointDialog(options = {}) {
    let providers;
    try {
      providers = await ensure();
    } catch (error) {
      Studio.toast(error.message, "error");
      return;
    }
    if (!providers.length) {
      Studio.toast("No provider presets are available; reopen Studio and try again.", "error");
      return;
    }
    const existing = options.existing || null;
    const current = existing || {};
    const savedProvider = current.provider || current.auth_provider || "";
    let preset = providers.find(item => item.id === savedProvider) || providers[0];
    let login = preset.login || null;
    let useLogin = Boolean(login && login.supported
      && (current.auth === "oauth" || (!existing && login.signed_in)));
    let session = null;
    let pollTimer = null;
    let waitText = null;
    let closed = false;
    const CAPABILITY_OPTIONS = [
      ["tools", "Tools / function calling"],
      ["images", "Image understanding"],
      ["parallel_tool_calls", "Parallel tool calls"],
      ["prompt_cache_key", "Prompt cache key"],
      ["chat_completions", "Chat completions"],
      ["interleaved_reasoning", "Interleaved reasoning"],
      ["max_tokens_parameter", "max_tokens parameter"],
      ["transcription", "Audio transcription (/audio/transcriptions)"],
      ["audio_input", "Audio input in chat"],
    ];
    const CAPABILITY_DEFAULTS = {
      tools: true, images: true, parallel_tool_calls: false,
      prompt_cache_key: true, chat_completions: true,
      interleaved_reasoning: false, max_tokens_parameter: true,
      transcription: false, audio_input: false,
    };

    const provider = h("select", { "aria-label": "Provider" },
      providers.map(item => h("option", { value: item.id, text: item.name, selected: item.id === preset.id })));
    const name = h("input", { value: current.name || "", required: true });
    const url = h("input", { value: current.base_url || preset.base_url || "", placeholder: "https://api.example.com/v1" });
    const model = h("input", {
      value: current.model || preset.default_model || "", required: true, list: "studio-endpoint-models",
    });
    const dataList = h("datalist", { id: "studio-endpoint-models" },
      (preset.models || []).map(value => h("option", { value })));
    const key = h("input", {
      type: "password", value: "", autocomplete: "off",
      placeholder: current.has_api_key ? "Leave blank to keep the stored key" : "API key (optional for local servers)",
    });
    const keyEnv = h("input", { value: current.api_key_env || preset.key_env || "", placeholder: "Environment variable" });
    const context = h("input", { type: "number", min: 0, value: current.context_length || "" });
    const maxTokens = h("input", { type: "number", min: 0, value: current.max_tokens || "" });
    const output = h("input", { type: "number", min: 0, value: current.max_output_tokens || "" });
    const maxCompletion = h("input", { type: "number", min: 0, value: current.max_completion_tokens || "" });
    const effort = h("select", { "aria-label": "Reasoning effort" },
      ["", "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"].map(value => h("option", {
        value,
        text: value === "none" ? "None (thinking off)"
          : value ? `${value[0].toUpperCase()}${value.slice(1)}` : "Automatic (model default)",
        selected: (current.reasoning_effort || "") === value,
      })));
    const capabilityInputs = {};
    const capabilityTouched = (existing && current.capabilities
      && typeof current.capabilities === "object") ? { ...current.capabilities } : {};
    for (const [key, label] of CAPABILITY_OPTIONS) {
      const input = h("input", {
        type: "checkbox",
        checked: key in capabilityTouched
          ? Boolean(capabilityTouched[key]) : Boolean(CAPABILITY_DEFAULTS[key]),
      });
      input.addEventListener("change", () => { capabilityTouched[key] = input.checked; });
      capabilityInputs[key] = input;
    }
    const headers = h("textarea", { rows: 2, value: JSON.stringify(current.headers || {}), spellcheck: false });
    const fallback = h("input", { type: "checkbox", checked: current.refusal_fallback !== false });
    const note = h("p", { class: "help", text: preset.note || "" });
    const useLoginInput = h("input", { type: "checkbox", checked: useLogin });
    const loginLabel = h("span", { text: login && login.supported ? `Use ${login.method} instead of an API key` : "" });
    const loginToggle = h("label", { class: "check" }, useLoginInput, loginLabel);
    const loginBox = h("div", { class: "provider-login" });
    const keyGrid = h("div", { class: "form-grid" },
      Studio.ui.field("API key", key, "Keys are write-only and stored with mode 0600."),
      Studio.ui.field("Key environment variable", keyEnv));

    const view = Studio.overlay.modal({
      key: `endpoint:${current.id || "new"}`,
      title: existing ? "Edit endpoint" : "Add model provider",
      subtitle: "Connect one model on a subscription account, an API key, or an Ollama and OpenAI-compatible server. It becomes available in Chat, Agents and the IDE.",
      wide: true,
      onClose: () => { closed = true; session = null; stopPolling(); },
    });
    if (view.reused) return;

    let fetchedModels = [];
    let lastProfileModel = model.value.trim();
    const autoValues = {};
    const autoCapabilities = {};
    const profileInputs = {
      context_length: context, max_tokens: maxTokens, max_output_tokens: output,
      max_completion_tokens: maxCompletion, reasoning_effort: effort,
    };

    function clearAutoProfile() {
      for (const [key, input] of Object.entries(profileInputs)) {
        if (input.value === autoValues[key]) {
          input.value = "";
          delete autoValues[key];
        }
      }
      for (const [key] of CAPABILITY_OPTIONS) {
        if (key in autoCapabilities && capabilityTouched[key] === autoCapabilities[key]) {
          delete capabilityTouched[key];
          capabilityInputs[key].checked = Boolean(CAPABILITY_DEFAULTS[key]);
        }
        delete autoCapabilities[key];
      }
    }

    function applyModelProfile(entry, overwrite) {
      if (!entry) return;
      for (const key of ["context_length", "max_tokens", "max_output_tokens",
        "max_completion_tokens"]) {
        const input = profileInputs[key];
        if (!overwrite && input.value) continue;
        input.value = Number(entry[key]) > 0 ? String(Number(entry[key])) : "";
        autoValues[key] = input.value;
      }
      if (overwrite || !effort.value) {
        const choices = Array.from(effort.options).map(option => option.value);
        const wanted = entry.reasoning_effort || "";
        effort.value = choices.includes(wanted) ? wanted : "";
        autoValues.reasoning_effort = effort.value;
      }
      if (overwrite && entry.capabilities && typeof entry.capabilities === "object") {
        for (const [key] of CAPABILITY_OPTIONS) {
          if (!(key in entry.capabilities)) continue;
          const checked = Boolean(entry.capabilities[key]);
          capabilityInputs[key].checked = checked;
          capabilityTouched[key] = checked;
          autoCapabilities[key] = checked;
        }
      }
    }

    const fillFromModel = ({ overwrite = false } = {}) => {
      const wanted = model.value.trim();
      const entry = fetchedModels.find(item => (item.id || item.name) === wanted);
      if (!entry) {
        if (overwrite && wanted !== lastProfileModel) clearAutoProfile();
        lastProfileModel = wanted;
        return;
      }
      applyModelProfile(entry, overwrite);
      lastProfileModel = wanted;
    };
    model.addEventListener("change", () => {
      fillFromModel({ overwrite: true });
    });
    model.addEventListener("blur", () => {
      fillFromModel();
    });
    const modelRow = h("div", { class: "input-action" }, model,
      Studio.ui.button("Fetch models", {
        onclick: async event => {
          const result = await Studio.run(
            () => api("/api/models/providers/models?refresh=1", { body: config(false) }),
            event.currentTarget,
          );
          if (!result) return;
          fetchedModels = result.models || [];
          Studio.ui.render(dataList, fetchedModels.map(item => h("option", { value: item.id || item.name || item })));
          renderFetchedModels();
          if (fetchedModels.length && !model.value) model.value = fetchedModels[0].id || fetchedModels[0].name || fetchedModels[0];
          fillFromModel({ overwrite: true });
          Studio.toast(`Found ${fetchedModels.length} model(s).`, "success");
        },
      }));
    const modelPick = h("select", {
      class: "provider-model-pick hidden",
      "aria-label": "Fetched models from this provider",
    });

    function renderFetchedModels() {
      Studio.ui.render(modelPick, [
        h("option", { value: "", text: `Choose from ${fetchedModels.length} live model(s)…` }),
        ...fetchedModels.slice(0, 300).map(item => h("option", {
          value: item.id || item.name || item,
          text: item.name && item.name !== item.id ? `${item.name} · ${item.id}` : (item.id || item.name || item),
        })),
      ]);
      modelPick.classList.toggle("hidden", !fetchedModels.length);
      modelPick.value = fetchedModels.some(item => (item.id || item.name) === model.value)
        ? model.value : "";
    }

    modelPick.addEventListener("change", () => {
      if (!modelPick.value) return;
      model.value = modelPick.value;
      fillFromModel({ overwrite: true });
      model.focus();
    });

    function stopPolling() {
      if (pollTimer) clearTimeout(pollTimer);
      pollTimer = null;
    }

    function setWaiting(message) {
      if (waitText) waitText.textContent = message || "Waiting for approval…";
    }

    async function reloadProviders() {
      cached = null;
      providers = await ensure(true);
      preset = providers.find(item => item.id === provider.value) || preset;
      login = preset.login || null;
      Studio.ui.render(dataList, (preset.models || []).map(value => h("option", { value })));
    }

    async function afterSignIn(providerStatus) {
      if (closed) return;
      if (providerStatus && providerStatus.id && providerStatus.id !== provider.value) return;
      stopPolling();
      session = null;
      useLogin = true;
      useLoginInput.checked = true;
      try {
        await reloadProviders();
      } catch (error) {
        Studio.toast(error.message, "error");
      }
      if (login && login.base_url) url.value = login.base_url;
      if (!model.value && login && login.default_model) model.value = login.default_model;
      let found = 0;
      try {
        const result = await api(`/api/models/auth/${encodeURIComponent(provider.value)}/models`);
        fetchedModels = result.models || [];
        Studio.ui.render(dataList, fetchedModels.map(item => h("option", { value: item.id || item.name || item })));
        renderFetchedModels();
        found = fetchedModels.length;
        if (!model.value && found) model.value = fetchedModels[0].id || fetchedModels[0].name || fetchedModels[0];
        fillFromModel();
      } catch (error) {
        Studio.toast(error.message, "error");
      }
      renderLogin();
      syncLogin();
      const account = providerStatus && providerStatus.account;
      Studio.toast(`${preset.name} signed in${account ? ` as ${account}` : ""}`
        + (found ? `; found ${found} model(s).` : ". Save the provider to use it."), "success");
    }

    async function pollNow() {
      if (!session || closed) return;
      stopPolling();
      try {
        const result = await api(`/api/models/auth/${encodeURIComponent(provider.value)}/poll`, {
          body: { session_id: session.session_id },
        });
        if (!session) return;
        if (result.status === "complete") {
          await afterSignIn(result.provider);
          return;
        }
        setWaiting(result.message);
        pollTimer = setTimeout(() => { pollTimer = null; pollNow(); },
          Math.max(1, Number(result.retry_after) || 2) * 1000);
      } catch (error) {
        session = null;
        stopPolling();
        Studio.toast(error.message, "error");
        renderLogin();
      }
    }

    async function startLogin(event) {
      stopPolling();
      session = null;
      const result = await Studio.run(
        () => api(`/api/models/auth/${encodeURIComponent(provider.value)}/start`, { body: {} }),
        event.currentTarget,
      );
      if (!result) return;
      session = result.session;
      useLogin = true;
      useLoginInput.checked = true;
      renderLogin();
      syncLogin();
      if (session.flow === "device_code") pollNow();
    }

    async function finishLogin() {
      if (!session) return;
      const field = loginBox.querySelector("input[data-auth-code]");
      const code = field ? field.value.trim() : "";
      if (!code) {
        Studio.toast("Paste the authorization code shown by the provider.", "error");
        if (field) field.focus();
        return;
      }
      const result = await Studio.run(
        () => api(`/api/models/auth/${encodeURIComponent(provider.value)}/complete`, {
          body: { session_id: session.session_id, code },
        }),
        loginBox.querySelector("[data-finish-login]"),
      );
      if (!result) return;
      await afterSignIn(result.provider);
    }

    async function logout() {
      if (!await Studio.confirm({
        title: `Sign out of ${preset.name}?`,
        message: `Studio will forget the stored ${login.method}. Endpoints that use this login stop working until you sign in again.`,
        confirmLabel: "Sign out",
        danger: true,
      })) return;
      const result = await Studio.run(
        () => api(`/api/models/auth/${encodeURIComponent(provider.value)}/logout`, { body: {} }),
        loginBox.querySelector("[data-logout]"),
      );
      if (!result) return;
      session = null;
      stopPolling();
      try {
        await reloadProviders();
      } catch (error) {
        Studio.toast(error.message, "error");
      }
      renderLogin();
      syncLogin();
      Studio.toast(`Signed out of ${preset.name}.`, "success");
    }

    function cancelLogin() {
      session = null;
      stopPolling();
      renderLogin();
    }

    function renderLogin() {
      if (!login || !login.supported) {
        loginBox.classList.add("hidden");
        return;
      }
      loginBox.classList.remove("hidden");
      Studio.ui.render(loginBox);
      const head = h("div", { class: "row wrap" },
        h("strong", { text: session ? "Signing in" : login.signed_in ? "Signed in" : "Not signed in" }),
        !session && login.signed_in && login.account ? h("span", { class: "muted", text: login.account }) : null,
        login.method ? h("span", { class: "badge", text: login.method }) : null);
      loginBox.append(head);
      if (!session && login.signed_in) {
        loginBox.append(
          h("p", { class: "help", text: "The token is stored locally in agent-workspace and is never shown again." }),
          h("div", { class: "row wrap" },
            Studio.ui.button("Use a different account", { small: true, onclick: startLogin }),
            Studio.ui.button("Sign out", { small: true, kind: "ghost", "data-logout": "", onclick: logout })),
        );
        return;
      }
      if (!session) {
        loginBox.append(
          h("p", { class: "help", text: login.note || "Uses the same account and plan as the official CLI." }),
          Studio.ui.button(`Sign in to ${preset.name}`, { kind: "primary", onclick: startLogin }));
        return;
      }
      const instructions = h("p", { class: "help", text: session.instructions });
      const authUrl = loginUrl(session);
      const link = authUrl ? h("a", {
        class: "button", href: authUrl, target: "_blank", rel: "noopener noreferrer",
      }, "Open sign-in page") : null;
      const copy = authUrl ? Studio.ui.button("Copy link", {
        small: true,
        onclick: () => Studio.copy(authUrl, "Sign-in link copied."),
      }) : null;
      if (session.flow === "oauth_code") {
        const code = h("input", { "data-auth-code": "", placeholder: "Paste the authorization code" });
        const finish = Studio.ui.button("Finish sign-in", {
          kind: "primary", "data-finish-login": "",
          onclick: finishLogin,
        });
        code.addEventListener("keydown", event => {
          if (event.key === "Enter") { event.preventDefault(); finish.click(); }
        });
        loginBox.append(
          instructions,
          h("div", { class: "row wrap" }, link, copy),
          Studio.ui.field("Authorization code", code),
          h("div", { class: "row wrap" }, finish,
            Studio.ui.button("Cancel", { small: true, onclick: cancelLogin })),
        );
        code.focus();
      } else {
        waitText = h("span", { role: "status", "aria-live": "polite",
          text: "Waiting for approval…" });
        loginBox.append(
          instructions,
          h("div", { class: "provider-login-code" },
            h("code", { text: session.user_code }),
            Studio.ui.button("Copy code", {
              small: true,
              onclick: () => Studio.copy(session.user_code, "Device code copied."),
            })),
          h("div", { class: "row wrap" }, link, copy),
          h("div", { class: "provider-login-wait" },
            h("span", { class: "spinner" }), waitText),
          h("div", { class: "row wrap" },
            Studio.ui.button("I approved it", { small: true, onclick: pollNow }),
            Studio.ui.button("Cancel", { small: true, onclick: cancelLogin })),
        );
      }
    }

    function syncLogin() {
      const supported = Boolean(login && login.supported);
      loginToggle.classList.toggle("hidden", !supported);
      useLoginInput.disabled = !supported;
      if (!supported) useLogin = false;
      useLoginInput.checked = useLogin;
      loginLabel.textContent = login && login.supported
        ? `Use ${login.method} instead of an API key` : "";
      keyGrid.classList.toggle("hidden", useLogin);
      loginBox.classList.toggle("hidden", !useLogin);
      if (useLogin) renderLogin();
      const holder = fallback.closest("label");
      if (holder) holder.classList.toggle("hidden", preset.kind !== "anthropic");
    }

    function applyPreset(initial = false) {
      preset = providers.find(item => item.id === provider.value) || providers[0];
      login = preset.login || null;
      if (!initial) clearAutoProfile();
      if (!initial || !existing) {
        fetchedModels = [];
        renderFetchedModels();
      }
      useLogin = Boolean(login && login.supported
        && (current.auth === "oauth" || (!existing && login.signed_in))
        && (!existing || provider.value === savedProvider));
      if (!initial || !existing) url.value = preset.base_url || "";
      keyEnv.value = preset.key_env || "";
      if ((!initial && !existing) || (useLogin && login)) {
        if (!model.value && login && login.default_model) model.value = login.default_model;
        else if (!model.value && preset.default_model) model.value = preset.default_model;
      }
      Studio.ui.render(dataList, (preset.models || []).map(value => h("option", { value })));
      note.textContent = preset.note || (preset.key_present ? `${preset.key_env} is available in the environment.` : "");
      syncLogin();
    }

    function config(includeHeaders = true) {
      let parsedHeaders = {};
      if (includeHeaders) {
        try {
          parsedHeaders = JSON.parse(headers.value || "{}");
        } catch (error) {
          throw new Error("Custom headers must be a JSON object");
        }
      }
      if (useLogin && (!login || !login.signed_in)) {
        throw new Error(`Sign in to ${preset.name} before saving this provider.`);
      }
      const config = {
        id: current.id || "", provider: provider.value,
        kind: useLogin && login && login.endpoint_kind ? login.endpoint_kind : preset.kind,
        name: name.value.trim(), base_url: url.value.trim(), model: model.value.trim(),
        api_key: key.value, api_key_env: keyEnv.value.trim(), headers: parsedHeaders,
        auth: useLogin ? "oauth" : "api_key",
        auth_provider: useLogin ? provider.value : "",
        clear_api_key: useLogin,
        context_length: Number(context.value) || 0,
        max_tokens: Number(maxTokens.value) || 0,
        max_output_tokens: Number(output.value) || 0,
        max_completion_tokens: Number(maxCompletion.value) || 0,
        reasoning_effort: effort.value,
        refusal_fallback: fallback.checked,
      };
      const capabilities = {};
      for (const [key] of CAPABILITY_OPTIONS) {
        if (key in capabilityTouched) capabilities[key] = Boolean(capabilityInputs[key].checked);
      }
      if (Object.keys(capabilities).length) config.capabilities = capabilities;
      return config;
    }

    provider.addEventListener("change", () => {
      session = null;
      stopPolling();
      applyPreset(false);
    });
    useLoginInput.addEventListener("change", () => {
      useLogin = useLoginInput.checked;
      if (useLogin && login) {
        if (login.base_url) url.value = login.base_url;
        if (login.default_model) model.value = login.default_model;
      }
      if (!useLogin) {
        session = null;
        stopPolling();
      }
      syncLogin();
    });
    view.body.append(
      Studio.ui.field("Provider", provider),
      Studio.ui.field("Display name", name),
      Studio.ui.field("Base URL", url),
      Studio.ui.field("Model", modelRow),
      modelPick,
      dataList,
      note,
      loginToggle,
      loginBox,
      keyGrid,
      h("div", { class: "form-grid" },
        Studio.ui.field("Context tokens (optional)", context),
        Studio.ui.field("Maximum output tokens (optional)", output)),
      h("div", { class: "form-grid" },
        Studio.ui.field("Maximum tokens (optional)", maxTokens,
          "Legacy max_tokens field; 0 selects the model default."),
        Studio.ui.field("Maximum completion tokens (optional)", maxCompletion,
          "Used when the endpoint rejects max_tokens."),
        Studio.ui.field("Reasoning effort", effort,
          "Automatic keeps the model's best setting when one is known.")),
      h("fieldset", { class: "provider-capabilities" },
        h("legend", { text: "Endpoint capabilities" }),
        h("div", { class: "form-grid" },
          ...CAPABILITY_OPTIONS.map(([key, label]) =>
            h("label", { class: "check" }, capabilityInputs[key], label)))),
      Studio.ui.field("Custom headers (JSON)", headers),
      h("label", { class: "check" }, fallback, "Enable Anthropic server-side refusal fallback for supported models"),
    );
    applyPreset(true);
    view.footer.append(
      Studio.ui.button("Cancel", { onclick: view.close }),
      Studio.ui.button("Save provider", {
        kind: "primary",
        onclick: async event => {
          try {
            if (!model.value.trim()) {
              try {
                const found = await api("/api/models/providers/models?refresh=1", {
                  body: config(false),
                });
                fetchedModels = found.models || [];
                Studio.ui.render(dataList, fetchedModels.map(item => h("option", { value: item.id || item.name || item })));
                renderFetchedModels();
                if (fetchedModels.length) {
                  model.value = fetchedModels[0].id || fetchedModels[0].name || fetchedModels[0];
                  fillFromModel({ overwrite: true });
                }
              } catch (error) {
                Studio.toast(`Could not fetch the model list: ${error.message}`, "info");
              }
            }
            const result = await Studio.run(
              () => api("/api/models/endpoints", { body: config() }),
              event.currentTarget,
            );
            if (!result) return;
            view.close();
            await Studio.models.load(true);
            if (options.onSaved) await options.onSaved(result.endpoints || Studio.models.endpoints);
            Studio.toast("Provider saved. It is available in every model picker.", "success");
          } catch (error) {
            Studio.toast(error.message, "error");
          }
        },
      }),
    );
  }

  /* The shared globe menu: add, manage, refresh. */
  function menu(anchor, options = {}) {
    Studio.overlay.menu(anchor, [
      { heading: "Model providers" },
      { label: "Add provider…", icon: "globe", onSelect: () => addEndpointDialog({ onSaved: options.onSaved }) },
      { label: "Manage endpoints", icon: "settings", onSelect: () => Studio.views.go("models", { tab: "endpoints" }) },
      { label: "Refresh catalog", icon: "refresh", onSelect: refreshCatalog },
    ], { label: "Model providers", align: options.align || "end" });
  }

  Studio.providers = { ensure, addEndpointDialog, menu, refreshCatalog, loginUrl };
})();
