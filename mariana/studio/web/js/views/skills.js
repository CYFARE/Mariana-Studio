"use strict";

/* Studio Skills: an open-source marketplace with a model-backed security
   review before load, plus evaluate, improve and merge for installed skills. */
(function () {
  const Studio = window.Studio;
  const { $, h, api, icon } = Studio;

  const state = { data: null, tab: "installed", selected: new Set(), loading: false };

  function badge(text, tone) {
    return Studio.ui.badge(text, tone);
  }

  function verdictTone(verdict) {
    return verdict === "dangerous" ? "danger" : verdict === "caution" ? "warning" : "success";
  }

  function action(label, kind, onclick, options = {}) {
    return Studio.ui.button(label, { small: true, kind, onclick, ...options });
  }

  function skillCard(skill, marketplace) {
    const installed = Boolean(skill.installed);
    const actions = h("div", { class: "skills-actions" });
    const meta = h("div", { class: "skills-meta" });
    meta.append(badge(skill.license || "unknown", "default"));
    for (const tag of (skill.tags || []).slice(0, 3)) meta.append(badge(tag, "default"));
    if (installed) meta.append(badge(skill.enabled ? "Loaded" : "Unloaded",
      skill.enabled ? "success" : "warning"));
    else meta.append(badge("Open source", "default"));

    if (!installed) {
      actions.append(action("Review & load", "primary", event => {
        void reviewSkill(skill, {}, event.currentTarget);
      }));
    } else {
      actions.append(action(skill.enabled ? "Unload" : "Load", skill.enabled ? "ghost" : "primary",
        event => toggleSkill(skill, !skill.enabled, event.currentTarget)));
      actions.append(action("Review", "ghost", event => reviewSkill(skill, {}, event.currentTarget)));
      actions.append(action("Evaluate", "ghost", event => evaluateSkill(skill, event.currentTarget)));
      actions.append(action("Improve", "ghost", event => improveSkill(skill, event.currentTarget)));
      actions.append(action("Remove", "ghost", event => removeSkill(skill, event.currentTarget)));
    }

    const select = installed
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

    return h("article", { class: "skills-card" },
      h("div", { class: "skills-card-head" },
        select,
        h("div", { class: "grow" },
          h("h3", { text: skill.name }),
          h("p", { class: "muted small", text: skill.description || "" })),
        installed ? icon("check", "small") : icon("download", "small")),
      meta,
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
    const installedGrid = Studio.ui.render($("skills-installed-grid"));
    const marketGrid = Studio.ui.render($("skills-marketplace-grid"));
    if (!installed.length) {
      installedGrid.append(Studio.ui.empty({
        icon: "book", title: "No skills loaded",
        text: "Open the Marketplace tab, review a skill, then load it for Chat and the IDE agent.",
      }));
    } else {
      for (const skill of installed) installedGrid.append(skillCard(skill, false));
    }
    for (const skill of marketplace) marketGrid.append(skillCard(skill, true));
  }

  async function load() {
    if (state.loading) return;
    state.loading = true;
    try {
      state.data = await api("/api/skills");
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

  function modal(title, subtitle) {
    const view = Studio.overlay.modal({ title, subtitle, wide: true });
    return view.reused ? null : view;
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

  async function improveSkill(skill, anchor) {
    const result = await Studio.run(() => api(
      `/api/skills/${encodeURIComponent(skill.id)}/improve`, { method: "POST", body: {} }), anchor);
    if (!result) return;
    const proposal = result.proposal;
    const view = modal(`Improve ${skill.name}`, "Review the proposed rewrite before loading it.");
    if (!view) return;
    view.body.append(
      h("p", { class: "muted small", text: "The rewrite is not loaded yet. The security review runs on the exact proposed text." }),
      h("pre", { class: "skills-preview", text: proposal.content || "" }));
    view.footer.append(
      action("Close", "ghost", () => view.close()),
      action("Review improvement", "primary", async event => {
        view.close();
        await reviewSkill(skill, { content: proposal.content, proposal }, event.currentTarget);
      }));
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
