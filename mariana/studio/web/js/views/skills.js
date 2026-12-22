"use strict";

/* Studio Skills: an open-source marketplace with a model-backed security
   review before load, plus draft, improve, evaluate and merge for skills.
   Skills discovered on the system are read-only here and can be reviewed and
   copied into managed storage. */
(function () {
  const Studio = window.Studio;
  const { $, h, api, icon } = Studio;

  const state = { data: null, tab: "installed", selected: new Set(), loading: false };

  function badge(text, tone, options) {
    return Studio.ui.badge(text, tone, options);
  }

  function verdictTone(verdict) {
    return verdict === "dangerous" ? "danger" : verdict === "caution" ? "warning" : "success";
  }

  function action(label, kind, onclick, options = {}) {
    return Studio.ui.button(label, { small: true, kind, onclick, ...options });
  }

  function skillCard(skill, context = "marketplace") {
    const discovered = context === "discovered";
    const installed = !discovered && Boolean(skill.installed);
    const readonly = discovered || Boolean(skill.readonly);
    const actions = h("div", { class: "skills-actions" });
    const meta = h("div", { class: "skills-meta" });
    const sourcePath = discovered ? (skill.path || skill.root || "") : "";
    if (discovered) {
      meta.append(badge("System", "accent", {
        title: sourcePath ? `System skill: ${sourcePath}` : "System skill",
      }));
      if (skill.license) meta.append(badge(skill.license, "default"));
      for (const tag of (skill.tags || []).slice(0, 3)) meta.append(badge(tag, "default"));
    } else {
      meta.append(badge(skill.license || "unknown", "default"));
      for (const tag of (skill.tags || []).slice(0, 3)) meta.append(badge(tag, "default"));
      if (installed) meta.append(badge(skill.enabled ? "Loaded" : "Unloaded",
        skill.enabled ? "success" : "warning"));
      else meta.append(badge("Open source", "default"));
    }

    if (discovered) {
      actions.append(
        action("Review & load", "primary", event => {
          void reviewSkill(skill, {}, event.currentTarget);
        }),
        action("Review", "ghost", event => reviewSkill(skill, {}, event.currentTarget)),
        action("Evaluate", "ghost", event => evaluateSkill(skill, event.currentTarget)),
        action("Improve", "ghost", () => improveSkill(skill)));
    } else if (!installed) {
      actions.append(action("Review & load", "primary", event => {
        void reviewSkill(skill, {}, event.currentTarget);
      }));
    } else {
      actions.append(action(skill.enabled ? "Unload" : "Load", skill.enabled ? "ghost" : "primary",
        event => toggleSkill(skill, !skill.enabled, event.currentTarget)));
      actions.append(action("Review", "ghost", event => reviewSkill(skill, {}, event.currentTarget)));
      actions.append(action("Evaluate", "ghost", event => evaluateSkill(skill, event.currentTarget)));
      actions.append(action("Improve", "ghost", () => improveSkill(skill)));
      actions.append(action("Remove", "ghost", event => removeSkill(skill, event.currentTarget)));
    }

    const select = installed && !readonly
      ? h("input", {
          type: "checkbox", class: "skills-select", checked: state.selected.has(skill.id),
          "aria-label": `Select ${skill.name} for merging`,
          onchange: event => {
            if (event.currentTarget.checked) state.selected.add(skill.id);
            else state.selected.delete(skill.id);
            renderMergeBar();
          },
        })
      : null;

    const origin = discovered
      ? h("p", {
          class: "skills-origin muted tiny truncate",
          title: sourcePath ? `Source: ${sourcePath}` : "Discovered on this system",
          text: sourcePath || "System skill",
        })
      : null;

    return h("article", {
      class: `skills-card${discovered ? " system" : ""}`,
      title: discovered && sourcePath ? `System skill: ${sourcePath}` : null,
    },
      h("div", { class: "skills-card-head" },
        select,
        h("div", { class: "grow" },
          h("h3", { text: skill.name }),
          h("p", { class: "muted small", text: skill.description || "" })),
        discovered ? icon("lock", "small") : installed ? icon("check", "small") : icon("download", "small")),
      meta,
      origin,
      actions);
  }

  function renderMergeBar() {
    const bar = $("skills-merge-bar");
    if (!bar) return;
    const count = state.selected.size;
    bar.classList.toggle("hidden", !count);
    Studio.ui.render(bar);
    if (!count) return;
    bar.append(
      h("span", { class: "small", text: `${count} selected for merging` }),
      h("span", { class: "spacer" }),
      action("Clear", "ghost", () => {
        state.selected.clear();
        render();
      }),
      action("Merge selected", "primary", event => {
        void mergeSkills(event.currentTarget);
      }, { disabled: count < 2, title: count < 2 ? "Select at least two skills" : "" }));
  }

  function render() {
    renderMergeBar();
    const installed = (state.data && state.data.installed) || [];
    const marketplace = (state.data && state.data.marketplace) || [];
    const discovered = (state.data && state.data.discovered) || [];
    const installedGrid = Studio.ui.render($("skills-installed-grid"));
    const marketGrid = Studio.ui.render($("skills-marketplace-grid"));
    if (!installed.length && !discovered.length) {
      installedGrid.append(Studio.ui.empty({
        icon: "book", title: "No skills loaded",
        text: "Open the Marketplace tab, review a skill, then load it for Chat and the IDE agent.",
      }));
    } else if (!installed.length) {
      installedGrid.append(Studio.ui.empty({
        compact: true, icon: "book", title: "No personal skills yet",
        text: "Review a system skill below or one from the Marketplace to load a managed copy.",
      }));
    } else {
      for (const skill of installed) installedGrid.append(skillCard(skill, "installed"));
    }
    const discoveredSection = $("skills-discovered");
    if (discovered.length) {
      const grid = h("div", { class: "skills-grid" });
      discoveredSection.classList.remove("hidden");
      Studio.ui.render(discoveredSection,
        h("div", { class: "skills-section-head" },
          h("h3", { text: "Discovered on this system" }),
          h("p", { class: "muted small", text: "Skills found in system skill locations. They are read-only here; review one to load a managed copy." })),
        grid);
      for (const skill of discovered) grid.append(skillCard(skill, "discovered"));
    } else {
      discoveredSection.classList.add("hidden");
      Studio.ui.render(discoveredSection);
    }
    for (const skill of marketplace) marketGrid.append(skillCard(skill, "marketplace"));
  }

  async function load() {
    if (state.loading) return;
    state.loading = true;
    try {
      state.data = await api("/api/skills");
      /* Only managed installed skills can be selected for merging; discovered
         system skills stay read-only. */
      const known = new Set((state.data.installed || []).map(item => item.id));
      for (const id of [...state.selected]) if (!known.has(id)) state.selected.delete(id);
      render();
    } catch (error) {
      Studio.toast(error.message, "error");
    } finally {
      state.loading = false;
    }
  }

  function toggleSkill(skill, enabled, anchor) {
    return Studio.run(async () => {
      await api(`/api/skills/${encodeURIComponent(skill.id)}/enabled`, {
        method: "POST", body: { enabled },
      });
      Studio.toast(`${skill.name} ${enabled ? "loaded" : "unloaded"}.`, "success");
      await load();
    }, anchor);
  }

  async function removeSkill(skill, anchor) {
    if (!await Studio.confirm({
      title: `Remove ${skill.name}?`,
      message: "The skill folder is deleted from your user skills directory. You can review and load it again from the Marketplace.",
      confirmLabel: "Remove skill", danger: true,
    })) return;
    await Studio.run(async () => {
      await api(`/api/skills/${encodeURIComponent(skill.id)}`, { method: "DELETE" });
      state.selected.delete(skill.id);
      Studio.toast(`${skill.name} removed.`, "success");
      await load();
    }, anchor);
  }

  function modal(title, subtitle, options = {}) {
    const view = Studio.overlay.modal({ title, subtitle, wide: true, ...options });
    return view.reused ? null : view;
  }

  /* -- status and dictation -------------------------------------------------- */
  function setStatusLine(element, text, tone) {
    if (!element) return;
    element.textContent = text || "";
    element.classList.toggle("error", tone === "error");
  }

  /* A microphone button bound to one textarea.  Final transcripts are inserted
     at the caret; interim text, progress and errors share the modal's status
     line.  The returned cancel() stops any active recording or job. */
  function createDictation(options) {
    const textarea = options.textarea;
    const statusLine = options.statusLine;
    const idleTitle = options.title || "Dictate with voice";
    const button = Studio.ui.iconButton("mic", idleTitle, () => {
      void toggle();
    }, { small: true });
    button.classList.add("skills-dictate");
    let handle = null;
    let state = "idle";
    let token = 0;
    let failed = false;

    function paint() {
      const active = state !== "idle";
      const recording = state === "recording" || state === "listening";
      button.classList.toggle("recording", recording);
      button.classList.toggle("transcribing", state === "transcribing");
      button.classList.toggle("starting", state === "starting");
      button.setAttribute("aria-pressed", String(active));
      const title = state === "starting" ? "Starting voice input…"
        : state === "recording" ? "Stop recording and transcribe"
          : state === "listening" ? "Stop listening"
            : state === "transcribing" ? "Stop transcription"
              : idleTitle;
      button.title = title;
      button.setAttribute("aria-label", title);
    }

    function insertAtCaret(text) {
      const value = textarea.value || "";
      const start = Number.isFinite(textarea.selectionStart) ? textarea.selectionStart : value.length;
      const end = Number.isFinite(textarea.selectionEnd) ? textarea.selectionEnd : start;
      const before = value.slice(0, start);
      const after = value.slice(end);
      const lead = before && !/\s$/.test(before) ? " " : "";
      const tail = after && !/^\s/.test(after) ? " " : "";
      const inserted = `${lead}${text}${tail}`;
      if (typeof textarea.setRangeText === "function") {
        textarea.setRangeText(inserted, start, end, "end");
      } else {
        textarea.value = `${before}${inserted}${after}`;
        const caret = before.length + inserted.length;
        if (typeof textarea.setSelectionRange === "function") textarea.setSelectionRange(caret, caret);
      }
      if (typeof textarea.focus === "function") textarea.focus();
      if (typeof Event === "function") textarea.dispatchEvent(new Event("input", { bubbles: true }));
    }

    function cancel() {
      token += 1;
      const active = handle;
      handle = null;
      state = "idle";
      failed = false;
      if (active) {
        try { active.cancel(); } catch (error) { /* already stopped */ }
      }
      paint();
      setStatusLine(statusLine, "");
    }

    function stop(force = false) {
      if (force) {
        cancel();
        return;
      }
      const active = handle;
      if (!active) {
        state = "idle";
        paint();
        return;
      }
      try {
        active.stop();
      } catch (error) {
        handle = null;
        state = "idle";
        paint();
      }
    }

    async function toggle() {
      if (!Studio.voice || typeof Studio.voice.dictate !== "function") {
        const message = "Voice input is unavailable because Studio.voice did not load. Reload Studio and try again, or type instead.";
        setStatusLine(statusLine, message, "error");
        Studio.toast(message, "error");
        return;
      }
      if (handle) {
        stop(state === "transcribing");
        return;
      }
      if (state === "starting") {
        token += 1;
        state = "idle";
        paint();
        setStatusLine(statusLine, "");
        return;
      }
      const current = ++token;
      state = "starting";
      failed = false;
      paint();
      setStatusLine(statusLine, "Starting voice input…");
      let active = null;
      try {
        active = await Studio.voice.dictate({
          language: document.documentElement.lang || navigator.language || "en-US",
          onState(next) {
            if (current !== token) return;
            state = next;
            paint();
            if (next === "starting") setStatusLine(statusLine, "Starting voice input…");
            else if (next === "recording") setStatusLine(statusLine, "Recording. Click the microphone again to stop and transcribe.")
            else if (next === "listening") setStatusLine(statusLine, "Listening with browser speech recognition. Click the microphone again to stop.");
            else if (next === "transcribing") setStatusLine(statusLine, "Transcribing voice input…");
            else if (next === "idle") {
              handle = null;
              state = "idle";
              paint();
              if (!failed) setStatusLine(statusLine, "Voice input added. Review the text, then continue.");
            }
          },
          onText(text) {
            if (current !== token || !text) return;
            insertAtCaret(text);
          },
          onInterim(text) {
            if (current !== token) return;
            if (text) setStatusLine(statusLine, `Hearing: ${text}`);
            else setStatusLine(statusLine, state === "recording" ? "Recording…" : "Listening…");
          },
          onProgress(job) {
            if (current !== token) return;
            const progress = job && job.progress || {};
            const percent = Math.round(Number(progress.percent) || 0);
            const stage = (job && job.stage) || "Transcribing";
            setStatusLine(statusLine, `${stage}${percent ? ` · ${percent}%` : ""}…`);
          },
          onError(error) {
            if (current !== token) return;
            failed = true;
            handle = null;
            state = "idle";
            paint();
            const message = error && error.message
              ? error.message : "Voice input failed. Try again or type instead.";
            setStatusLine(statusLine, message, "error");
            Studio.toast(message, "error");
          },
        });
        if (current !== token) {
          try { active.cancel(); } catch (error) { /* already stopped */ }
          return;
        }
        handle = active;
        state = active.mode === "local" ? "recording" : "listening";
        paint();
        setStatusLine(statusLine, active.mode === "local"
          ? "Recording. Click the microphone again to stop and transcribe."
          : "Listening with browser speech recognition. Click the microphone again to stop.");
      } catch (error) {
        if (current !== token) return;
        handle = null;
        state = "idle";
        paint();
        const message = error && error.message
          ? error.message : "Voice input failed. Try again or type instead.";
        setStatusLine(statusLine, message, "error");
        Studio.toast(message, "error");
      }
    }

    paint();
    return { button, cancel, stop: () => stop(false), toggle };
  }

  function promptField(label, textarea, button, help) {
    return h("div", { class: "field" },
      h("span", { text: label }),
      h("div", { class: "skills-prompt" },
        h("div", { class: "skills-prompt-field" }, textarea),
        button),
      h("span", { class: "help", text: help }));
  }

  /* -- create and improve ---------------------------------------------------- */
  function openNewSkill() {
    let dictation = null;
    const view = modal("New skill",
      "Describe the skill in your own words. The connected chat model drafts a SKILL.md you can review before loading.",
      { key: "skills-new", onClose: () => { if (dictation) dictation.cancel(); } });
    if (!view) return;
    const nameInput = Studio.form.control({
      type: "text", placeholder: "Code review checklist", spellcheck: true,
      ariaLabel: "Name (optional)",
    });
    const descriptionInput = Studio.form.control({
      type: "text", placeholder: "What the skill helps with, in one line", spellcheck: true,
      ariaLabel: "Description (optional)",
    });
    const promptInput = Studio.form.control({
      type: "textarea", rows: 9, spellcheck: true,
      placeholder: "Turn this workflow into a reusable checklist…",
      ariaLabel: "Describe the skill",
    });
    const status = h("p", {
      class: "muted tiny skills-dictate-status", role: "status", "aria-live": "polite",
    });
    dictation = createDictation({
      textarea: promptInput, statusLine: status,
      title: "Dictate a skill description",
    });
    view.body.append(
      Studio.ui.field("Name (optional)", nameInput,
        "Shown in the skills list and in the agent prompt. Generated from your description when empty."),
      Studio.ui.field("Description (optional)", descriptionInput,
        "A one-line summary shown next to the skill."),
      promptField("Describe the skill", promptInput, dictation.button,
        "Explain what the skill should do, when to use it and the steps to follow. Type here or dictate with the microphone."),
      status);
    const draft = Studio.ui.button("Draft skill", {
      kind: "primary",
      onclick: async () => {
        const instructions = promptInput.value.trim();
        if (!instructions) {
          const message = "Describe what the skill should do before drafting. Type it or use the microphone.";
          setStatusLine(status, message, "error");
          Studio.toast(message, "info");
          promptInput.focus();
          return;
        }
        dictation.cancel();
        draft.disabled = true;
        draft.classList.add("busy");
        setStatusLine(status, "Drafting the skill with the connected chat model…");
        try {
          const body = { instructions };
          const name = nameInput.value.trim();
          const description = descriptionInput.value.trim();
          if (name) body.name = name;
          if (description) body.description = description;
          const result = await api("/api/skills/draft", { method: "POST", body });
          const proposal = result && result.proposal;
          if (!proposal || !proposal.id) {
            throw new Error("The server did not return a skill proposal. Try again.");
          }
          view.close();
          showProposal(proposal, {
            title: "Review proposed skill",
            subtitle: "Review the drafted skill before loading it; the security review runs on the exact text.",
            reviewLabel: "Review & load",
            target: proposal,
          });
        } catch (error) {
          const message = error && error.message
            ? error.message : "The skill draft failed. Try again.";
          setStatusLine(status, message, "error");
          Studio.toast(message, "error");
        } finally {
          draft.disabled = false;
          draft.classList.remove("busy");
        }
      },
    });
    view.footer.append(
      Studio.ui.button("Cancel", { kind: "ghost", onclick: () => view.close() }),
      draft);
  }

  function showProposal(proposal, options = {}) {
    const view = modal(options.title || "Proposed skill",
      options.subtitle || "Review the proposed skill before loading it.", options.modal || {});
    if (!view) return;
    const target = options.target || proposal;
    const tags = Array.isArray(proposal.tags) ? proposal.tags : [];
    view.body.append(
      h("div", { class: "skills-proposal-head" },
        h("h3", { text: proposal.name || "Proposed skill" }),
        proposal.model ? h("span", { class: "muted tiny", text: `Drafted by ${proposal.model}` }) : null),
      h("p", { class: "muted small", text: proposal.description || "No description returned." }),
      tags.length ? h("div", { class: "skills-meta" }, ...tags.map(tag => badge(tag, "default"))) : null,
      h("p", { class: "muted small", text: options.note
        || "The draft is not loaded yet. The security review runs on the exact proposed text." }),
      h("pre", { class: "skills-preview", text: proposal.content || "" }));
    view.footer.append(
      action("Close", "ghost", () => view.close()),
      action(options.reviewLabel || "Review & load", "primary", async event => {
        const anchor = event.currentTarget;
        view.close();
        await reviewSkill(target, { content: proposal.content, proposal }, anchor);
      }));
  }

  function improveSkill(skill) {
    let dictation = null;
    const view = modal(`Improve ${skill.name}`,
      "Optionally describe what should change. The rewrite goes through the security review before loading.",
      { key: `skills-improve:${skill.id}`, onClose: () => { if (dictation) dictation.cancel(); } });
    if (!view) return;
    const instructionsInput = Studio.form.control({
      type: "textarea", rows: 5, spellcheck: true,
      placeholder: "Make it shorter, add a checklist, remove risky commands…",
      ariaLabel: "What should change? (optional)",
    });
    const status = h("p", {
      class: "muted tiny skills-dictate-status", role: "status", "aria-live": "polite",
    });
    dictation = createDictation({
      textarea: instructionsInput, statusLine: status,
      title: "Dictate what should change",
    });
    view.body.append(
      promptField("What should change? (optional)", instructionsInput, dictation.button,
        "Leave this empty for a general improvement. The proposed rewrite is reviewed before it is loaded."),
      status);
    const propose = Studio.ui.button("Propose improvements", {
      kind: "primary",
      onclick: async () => {
        dictation.cancel();
        propose.disabled = true;
        propose.classList.add("busy");
        setStatusLine(status, "Asking the model for an improved skill…");
        try {
          const result = await api(`/api/skills/${encodeURIComponent(skill.id)}/improve`, {
            method: "POST", body: { instructions: instructionsInput.value.trim() },
          });
          const proposal = result && result.proposal;
          if (!proposal || !proposal.id) {
            throw new Error("The server did not return an improved proposal. Try again.");
          }
          view.close();
          showProposal(proposal, {
            title: `Improve ${skill.name}`,
            subtitle: "Review the proposed rewrite before loading it.",
            reviewLabel: "Review improvement",
            target: skill,
            note: "The rewrite is not loaded yet. The security review runs on the exact proposed text.",
          });
        } catch (error) {
          const message = error && error.message
            ? error.message : "The improvement request failed. Try again.";
          setStatusLine(status, message, "error");
          Studio.toast(message, "error");
        } finally {
          propose.disabled = false;
          propose.classList.remove("busy");
        }
      },
    });
    view.footer.append(
      Studio.ui.button("Cancel", { kind: "ghost", onclick: () => view.close() }),
      propose);
  }

  function flagRow(flag) {
    return h("li", { class: "skills-flag" },
      badge(flag.kind || "other", "warning"),
      h("code", { text: flag.value || "" }),
      h("span", { class: "muted small", text: flag.why || "" }));
  }

  function showReview(skill, review, proposal, anchor) {
    const view = modal(`Review ${skill.name}`,
      "The model read the exact text below. A dangerous verdict cannot be loaded.");
    if (!view) return;
    const dangerous = review.verdict === "dangerous";
    const flags = Array.isArray(review.flags) ? review.flags : [];
    view.body.append(
      h("div", { class: "skills-review-head" },
        badge(`Security: ${review.verdict}`, verdictTone(review.verdict)),
        review.model ? h("span", { class: "muted tiny", text: `Reviewed by ${review.model}` }) : null),
      h("p", { class: "skills-review-summary", text: review.summary || "No summary returned." }),
      review.recommendation
        ? h("p", { class: "muted small", text: review.recommendation }) : null,
      h("h3", { text: `Flags (${flags.length})` }),
      flags.length
        ? h("ul", { class: "skills-flags" }, ...flags.map(flagRow))
        : h("p", { class: "muted small", text: "No security red flags were reported." }),
      h("details", { class: "disclosure" },
        h("summary", { text: "Skill text" }),
        h("pre", { class: "skills-preview", text: review.content || "" })));
    const install = action(dangerous ? "Blocked by review" : "Load skill", "primary", async event => {
      await Studio.run(async () => {
        await api(`/api/skills/${encodeURIComponent(skill.id)}/install`, {
          method: "POST",
          body: {
            content: review.content,
            name: proposal && proposal.name ? proposal.name : skill.name,
            description: proposal && proposal.description
              ? proposal.description : skill.description,
          },
        });
        view.close();
        Studio.toast(`${skill.name} loaded. It is available to Chat and the IDE agent.`, "success");
        await load();
      }, event.currentTarget);
    }, { disabled: dangerous, title: dangerous ? "Edit the skill text and review it again" : "" });
    view.footer.append(
      action("Close", "ghost", () => view.close()),
      install);
    if (dangerous) install.disabled = true;
  }

  async function reviewSkill(skill, options = {}, anchor) {
    const content = typeof options.content === "string" ? options.content : undefined;
    const result = await Studio.run(() => api(
      `/api/skills/${encodeURIComponent(skill.id)}/review`,
      { method: "POST", body: content === undefined ? {} : { content } }), anchor);
    if (!result) return;
    showReview(skill, result.review, options.proposal || null, anchor);
  }

  function showEvaluation(skill, evaluation) {
    const view = modal(`Evaluate ${skill.name}`, "Clarity, safety and reusability from the connected model.");
    if (!view) return;
    const score = Number(evaluation.score) || 0;
    const list = (title, values) => h("div", { class: "skills-eval" },
      h("h3", { text: title }),
      values && values.length
        ? h("ul", {}, ...values.map(value => h("li", { text: value })))
        : h("p", { class: "muted small", text: "None reported." }));
    view.body.append(
      h("div", { class: "skills-review-head" },
        badge(score ? `${score} / 5` : "Unscored",
          score >= 4 ? "success" : score >= 3 ? "warning" : score ? "danger" : "default"),
        h("span", { class: "muted small", text: evaluation.summary || "" })),
      h("div", { class: "skills-eval-grid" },
        list("Strengths", evaluation.strengths),
        list("Gaps", evaluation.gaps),
        list("Suggestions", evaluation.suggestions)));
    view.footer.append(action("Close", "ghost", () => view.close()));
  }

  async function evaluateSkill(skill, anchor) {
    const result = await Studio.run(() => api(
      `/api/skills/${encodeURIComponent(skill.id)}/evaluate`, { method: "POST", body: {} }), anchor);
    if (result) showEvaluation(skill, result.evaluation);
  }

  async function mergeSkills(anchor) {
    const ids = [...state.selected];
    if (ids.length < 2) return;
    const result = await Studio.run(() => api("/api/skills/merge", {
      method: "POST", body: { ids },
    }), anchor);
    if (!result) return;
    const proposal = result.proposal;
    const view = modal(`Merge ${ids.length} skills`, "Review the merged skill before loading it.");
    if (!view) return;
    view.body.append(
      h("h3", { text: proposal.name || "Merged skill" }),
      h("p", { class: "muted small", text: proposal.description || "" }),
      h("pre", { class: "skills-preview", text: proposal.content || "" }));
    view.footer.append(
      action("Close", "ghost", () => view.close()),
      action("Review & load merged skill", "primary", async event => {
        view.close();
        await reviewSkill(proposal, { content: proposal.content, proposal }, event.currentTarget);
      }));
  }

  Studio.views.register("skills", {
    title: "Skills", subtitle: "Open-source agent skills with a security review gate",
    glyph: "book", hint: "Review, load, evaluate, improve and merge agent skills",
    init() {
      Studio.ui.tabs($("skills-tabs"), name => {
        state.tab = name;
        render();
      });
      $("skills-new").addEventListener("click", () => openNewSkill());
      $("skills-refresh").addEventListener("click", () => load());
      $("skills-browser").addEventListener("click", () => {
        if (Studio.workbench) Studio.workbench.open("browser");
      });
      $("skills-download-page").addEventListener("click", () => {
        if (Studio.workbench) void Studio.workbench.downloadPage();
      });
      $("skills-from-browser").addEventListener("click", () => {
        if (!Studio.workbench) return;
        Studio.workbench.open("browser");
        void Studio.workbench.createSkillFromPage().then(load);
      });
    },
    async activate() {
      await load();
    },
  });
})();
