"use strict";

/* Studio.updates: compare the checkout with the newest GitHub release after
   boot, then fast-forward it with one background git job.  The panel is
   non-modal and only appears when a release, a restart or a manual check asks
   for attention. */
(function () {
  const Studio = window.Studio;
  const { $, h, api, store, toast } = Studio;
  const state = { status: null, job: null, started: false, hidden: true,
    applying: false, polls: 0, timer: null, dismissedJob: null, hiddenJob: null, ignoredJob: null,
    autoRestartJob: null };
  const TERMINAL = new Set(["failed", "cancelled", "completed"]);
  const DISMISSED = "updates-dismissed";
  const MAX_POLLS = 24;
  const POLL_MS = 1200;

  function releaseVersion(status) {
    return status && status.latest_version ? String(status.latest_version) : "";
  }

  function dismissed(status) {
    return Boolean(status) && store.get(DISMISSED, "") === releaseVersion(status);
  }

  function installInfo(status) {
    const install = status && status.install ? status.install : {};
    const git = status && status.git ? status.git : {};
    const format = install.format || "checkout";
    if (format !== "checkout") {
      return { packaged: true, format, can: Boolean(install.can_self_update),
        reasons: Array.isArray(install.reasons) ? install.reasons : [] };
    }
    return { packaged: false, format, can: Boolean(git.checkout && git.available), reasons: [] };
  }

  function show() {
    state.hidden = false;
    state.hiddenJob = null;
    $("update-panel").classList.remove("hidden");
  }

  function hide() {
    state.hidden = true;
    if (state.job && state.job.active) state.hiddenJob = state.job.id;
    $("update-panel").classList.add("hidden");
  }

  function dismiss() {
    if (state.status && state.status.update_available) store.set(DISMISSED, releaseVersion(state.status));
    if (state.job) state.dismissedJob = state.job.id;
    hide();
  }

  function stopPolling() {
    clearTimeout(state.timer);
    state.timer = null;
  }

  function schedule() {
    stopPolling();
    if (state.polls >= MAX_POLLS) {
      // Do not turn a slow check into a false "up to date": stop polling but
      // tell the user the check has not finished and offer another attempt.
      if (state.status && state.status.checking) {
        state.status = { ...state.status, checking: false,
          error: "The update check is taking longer than usual; check again." };
      }
      render();
      return;
    }
    state.polls += 1;
    state.timer = setTimeout(() => {
      refresh().catch(error => {
        if (state.status) state.status = { ...state.status, checking: false, error: error.message };
        render();
      });
    }, POLL_MS);
  }

  function maybeShow() {
    const status = state.status;
    const job = state.job;
    if (state.applying) { show(); return; }
    if (job && job.id !== state.dismissedJob
      && (job.active || job.status === "completed" || job.status === "failed")) {
      show();
      return;
    }
    if (job && job.id === state.dismissedJob) return;
    if (status && status.update_available && !dismissed(status)) show();
    else if (status && status.restart_required) show();
  }

  async function refresh() {
    const status = await api("/api/updates");
    state.status = status;
    if (status.job && status.job.id !== state.ignoredJob) state.job = status.job;
    if (status.checking) schedule();
    else stopPolling();
    maybeShow();
    render();
    return status;
  }

  async function open() {
    state.polls = 0;
    state.dismissedJob = null;
    if (state.job && !state.job.active) state.ignoredJob = state.job.id;
    state.job = null;
    show();
    render();
    try {
      state.status = await api("/api/updates/check", { body: {} });
      if (state.status.job && state.status.job.id !== state.ignoredJob) state.job = state.status.job;
      if (state.status.checking) schedule();
      render();
    } catch (error) {
      toast(error.message, "error");
      if (!state.status) hide();
    }
  }

  async function apply() {
    const status = state.status;
    if (!status) return;
    const info = installInfo(status);
    if (!info.packaged && status.git && !status.git.available) {
      toast("git is not installed, so Studio cannot update this checkout. Install git and try again.", "error");
      return;
    }
    if (!info.can) {
      if (info.packaged) {
        toast(info.reasons[0] || "This build cannot update automatically; download the release from GitHub.", "error");
      } else if (status.releases_url) {
        window.open(status.releases_url, "_blank", "noopener");
      }
      return;
    }
    const target = releaseVersion(status);
    const message = info.packaged
      ? `Studio will download and install the latest ${info.format} release in place, then restart automatically. `
        + "Running jobs stop during the restart."
      : "Studio will fetch the latest release and fast-forward this git checkout. "
        + "Uncommitted tracked changes are stashed automatically and restored afterwards. "
        + "Studio restarts automatically when the update finishes.";
    if (!await Studio.confirm({
      title: `Update Mariana Studio${target ? ` to ${target}` : ""}?`,
      message,
      confirmLabel: "Update now",
    })) return;
    state.applying = true;
    state.dismissedJob = null;
    show();
    render();
    try {
      const data = await api("/api/updates/apply", { body: {} });
      state.job = data.job || null;
      if (!data.started) toast("An update is already running.", "info");
      render();
    } catch (error) {
      state.applying = false;
      toast(error.message, "error");
      render();
    }
  }

  function updateJob(job) {
    if (!job || job.id === state.ignoredJob) return;
    if (state.job && state.job.id !== job.id && !job.active) return;
    state.job = job;
    if (job.active) {
      state.applying = true;
      if (job.id !== state.hiddenJob) show();
    } else if (TERMINAL.has(job.status)) {
      state.applying = false;
      state.hiddenJob = null;
      if (job.status === "completed") {
        const version = job.result && job.result.version ? ` ${job.result.version}` : "";
        const warning = job.result && job.result.warning ? String(job.result.warning) : "";
        if (warning) {
          toast(warning, "error", 15000);
          refresh().catch(() => render());
        } else if (job.result && job.result.auto_restart && !state.restarting
          && state.autoRestartJob !== job.id) {
          state.autoRestartJob = job.id;
          toast(`Mariana Studio${version} installed. Restarting Studio…`, "success", 6000);
          setTimeout(() => { restart(true); }, 1200);
        } else if (!job.result || !job.result.auto_restart) {
          toast(`Mariana Studio${version} installed. Restart Studio to use it.`, "success", 9000);
          refresh().catch(() => render());
        }
      } else if (job.status === "failed") {
        toast(job.error || "The update failed.", "error");
      }
      show();
    }
    render();
  }

  async function waitForRestart(target) {
    for (let attempt = 0; attempt < 60; attempt += 1) {
      // Give the server time to replace its process before the first probe;
      // otherwise a same-version restart can reload the page into the old one.
      await new Promise(resolve => setTimeout(resolve, attempt === 0 ? 1200 : 700));
      try {
        const response = await fetch("/api/health", { cache: "no-store" });
        if (!response.ok) continue;
        const data = await response.json();
        if (target && data.version && data.version !== target) continue;
        window.location.reload();
        return;
      } catch (error) {
        /* the process is still replacing itself */
      }
    }
    window.location.reload();
  }

  async function restart(automatic) {
    if (state.restarting) return;
    if (automatic !== true && !await Studio.confirm({
      title: "Restart Mariana Studio?",
      message: "The server restarts with the same host, port and flags. Running jobs and agent runs are stopped. This page reconnects automatically.",
      confirmLabel: "Restart now",
    })) return;
    state.restarting = true;
    try {
      await api("/api/system/restart", { body: {} });
      state.applying = false;
      const target = (state.job && state.job.result && state.job.result.version)
        || (state.status && (state.status.local_version || state.status.latest_version))
        || "";
      $("update-title").textContent = "Restarting Mariana Studio…";
      $("update-subtitle").textContent = "The page will reload when the new process is ready.";
      $("update-actions").replaceChildren();
      await waitForRestart(target);
    } catch (error) {
      state.restarting = false;
      toast(error.message, "error");
    }
  }

  function percentOf(job) {
    return job && job.progress ? Number(job.progress.percent) || 0 : 0;
  }

  function view() {
    const status = state.status;
    const job = state.job;
    if (job && job.active) {
      const packaged = Boolean(status && installInfo(status).packaged);
      return {
        title: "Updating Mariana Studio",
        subtitle: packaged
          ? "Downloading and installing the latest release in place. Studio restarts automatically when it finishes."
          : "The checkout is fast-forwarding to the latest release. Studio stays usable until it restarts.",
        tone: "running", percent: percentOf(job), stage: job.stage || "Updating",
      };
    }
    if (job && job.status === "completed" && job.result && job.result.updated === false) {
      return {
        title: "Mariana Studio is up to date",
        subtitle: "The checkout already contains the latest release.",
        tone: "completed", percent: 100, stage: "Up to date",
      };
    }
    if ((job && job.status === "completed") || (status && status.restart_required)) {
      const version = status && status.local_version ? status.local_version : "the new version";
      const warning = job && job.result && job.result.warning ? String(job.result.warning) : "";
      return {
        title: warning ? "Update installed — local changes kept" : "Update installed",
        subtitle: warning || `Restart Mariana Studio to run ${version}.`,
        tone: "completed", percent: 100, stage: "Restart required",
      };
    }
    if (status && status.checking) {
      return {
        title: "Checking for updates",
        subtitle: "Comparing this checkout with the latest GitHub release…",
        tone: "preparing", percent: 0, stage: "Checking",
      };
    }
    if (job && job.status === "failed") {
      const packaged = Boolean(status && installInfo(status).packaged);
      return {
        title: "Update failed",
        subtitle: job.error || (packaged
          ? "The update could not finish. Open the job centre for the full output."
          : "git could not finish. Open the job centre for the full output."),
        tone: "failed", percent: percentOf(job), stage: "Failed",
      };
    }
    if (job && job.status === "cancelled") {
      return {
        title: "Update cancelled",
        subtitle: "The checkout may be unchanged. Check again when you are ready.",
        tone: "failed", percent: percentOf(job), stage: "Cancelled",
      };
    }
    if (status && status.error) {
      const retry = Number(status.retry_in) || 0;
      const retryText = retry > 0
        ? ` Studio retries automatically in about ${Math.max(1, Math.ceil(retry / 60))} min.`
        : "";
      return {
        title: "Update check failed",
        subtitle: status.error + retryText,
        tone: "failed", percent: 0, stage: "Not checked",
      };
    }
    if (status && status.update_available) {
      const info = installInfo(status);
      const git = status.git || {};
      let hint;
      if (info.packaged) {
        hint = info.can
          ? `Update this ${info.format} build in place; Studio restarts automatically when it finishes.`
          : (info.reasons.length
            ? info.reasons.join("; ") + "."
            : "Download the release from GitHub and install it.");
      } else {
        hint = info.can
          ? "Update with git, then restart Studio."
            + (status.preflight && status.preflight.will_stash
              ? ` ${status.preflight.dirty_count || 1} local file(s) will be stashed and restored.` : "")
          : git.checkout
            ? "git is not installed; install it or download the release from GitHub."
            : "Download the release from GitHub, then restart the server.";
      }
      return {
        title: `Mariana ${releaseVersion(status)} is available`,
        subtitle: `You are running ${status.running_version || status.local_version}. ${hint}`,
        tone: "preparing", percent: 0, stage: "New release",
      };
    }
    if (status) {
      return {
        title: "Mariana Studio is up to date",
        subtitle: `Version ${status.local_version} is the latest release.`,
        tone: "completed", percent: 100, stage: "Up to date",
      };
    }
    return {
      title: "Checking for updates",
      subtitle: "Contacting GitHub for the latest release…",
      tone: "preparing", percent: 0, stage: "Checking",
    };
  }

  function render() {
    const data = view();
    if (!data) return;
    const status = state.status;
    const job = state.job;

    $("update-title").textContent = data.title;
    $("update-subtitle").textContent = data.subtitle;
    const panel = $("update-panel");
    panel.classList.remove("preparing", "running", "failed", "completed");
    if (data.tone) panel.classList.add(data.tone);
    panel.setAttribute("aria-busy", String(data.tone === "running" || data.tone === "preparing"));

    const current = status ? (status.running_version || status.local_version) : "unknown";
    const latest = releaseVersion(status);
    Studio.ui.render($("update-versions"), [
      h("span", { class: "update-version", text: `Running ${current}` }),
      latest ? h("span", { class: "update-arrow", text: "→" }) : null,
      latest ? h("span", {
        class: `update-version${status.update_available ? " next" : ""}`,
        text: `Latest ${latest}`,
      }) : null,
    ]);

    const notes = status && status.release && status.release.notes ? status.release.notes.trim() : "";
    $("update-notes").textContent = notes.slice(0, 4000);
    $("update-notes").classList.toggle(
      "hidden", !notes || data.tone === "completed" || data.tone === "failed");

    const preflight = status && status.preflight;
    const info = installInfo(status);
    const blockers = preflight && preflight.ok === false
      ? (Array.isArray(preflight.reasons)
        ? preflight.reasons
        : [info.packaged ? "this build cannot update in place" : "the checkout is not ready"])
      : [];
    const preflightBox = $("update-preflight");
    preflightBox.classList.toggle("hidden", !blockers.length);
    Studio.ui.render(preflightBox, blockers.length ? [
      h("strong", { text: "Resolve before updating" }),
      h("span", { text: blockers.join("; ") + "." }),
      h("span", { class: "muted tiny",
        text: info.packaged
          ? "Packaged builds update in place; read-only installs need the release downloaded from GitHub."
          : "Detached checkouts need a branch (git switch main). Local tracked changes are stashed and restored automatically." }),
    ] : []);

    const percent = Math.max(0, Math.min(100, Number(data.percent) || 0));
    $("update-bar").style.width = `${percent}%`;
    $("update-percent").textContent = `${Math.round(percent)}%`;
    $("update-progress").setAttribute("aria-valuenow", String(Math.round(percent)));
    const checked = status && status.checked_at
      ? new Date(Number(status.checked_at) * 1000).toLocaleString() : "";
    $("update-stage").textContent = [data.stage, checked ? `Checked ${checked}` : ""]
      .filter(Boolean).join(" · ");

    const actions = Studio.ui.render($("update-actions"));
    if (job && job.active) {
      actions.append(Studio.ui.button("Hide", { small: true, kind: "ghost", onclick: hide }));
      actions.append(Studio.ui.button("Job centre", {
        small: true, kind: "ghost", onclick: () => { hide(); $("jobs-button").click(); },
      }));
    } else if ((job && job.status === "completed"
      && !(job.result && job.result.updated === false)) || (status && status.restart_required)) {
      actions.append(Studio.ui.button("Restart Studio", { small: true, kind: "primary", onclick: restart }));
      actions.append(Studio.ui.button("Restart later", { small: true, kind: "ghost", onclick: dismiss }));
    } else if (status && status.checking) {
      actions.append(Studio.ui.button("Hide", { small: true, kind: "ghost", onclick: hide }));
    } else if (job && job.status === "failed") {
      actions.append(Studio.ui.button("Retry", { small: true, kind: "primary", onclick: apply }));
      actions.append(Studio.ui.button("Job centre", {
        small: true, kind: "ghost", onclick: () => { hide(); $("jobs-button").click(); },
      }));
      actions.append(Studio.ui.button("Dismiss", { small: true, kind: "ghost", onclick: dismiss }));
    } else if (job && job.status === "cancelled") {
      actions.append(Studio.ui.button("Try again", { small: true, kind: "primary", onclick: apply }));
      actions.append(Studio.ui.button("Dismiss", { small: true, kind: "ghost", onclick: dismiss }));
    } else if (status && status.update_available) {
      const blockInfo = installInfo(status);
      const blocked = Boolean(status.preflight && status.preflight.ok === false);
      if (blockInfo.can && !blocked) {
        actions.append(Studio.ui.button("Update now", { small: true, kind: "primary", onclick: apply }));
      } else if (blockInfo.packaged && status.releases_url) {
        actions.append(h("a", {
          class: "button small primary", href: status.releases_url,
          target: "_blank", rel: "noreferrer", text: "Open release page",
        }));
      } else if (blocked) {
        actions.append(Studio.ui.button("Check again", { small: true, kind: "primary", onclick: open }));
      } else if (status.releases_url) {
        actions.append(h("a", {
          class: "button small primary", href: status.releases_url,
          target: "_blank", rel: "noreferrer", text: "Open release page",
        }));
      }
      if (status.release && status.release.url) {
        actions.append(h("a", {
          class: "button small ghost", href: status.release.url,
          target: "_blank", rel: "noreferrer", text: "Release notes",
        }));
      }
      actions.append(Studio.ui.button("Not now", { small: true, kind: "ghost", onclick: dismiss }));
    } else if (status && status.error) {
      actions.append(Studio.ui.button("Try again", { small: true, kind: "primary", onclick: open }));
      actions.append(Studio.ui.button("Dismiss", { small: true, kind: "ghost", onclick: hide }));
    } else {
      actions.append(Studio.ui.button("Check again", { small: true, kind: "primary", onclick: open }));
      actions.append(Studio.ui.button("Close", { small: true, kind: "ghost", onclick: hide }));
    }
  }

  function start() {
    if (state.started) return;
    state.started = true;
    $("update-close").addEventListener("click", () => {
      if (state.applying || (state.job && state.job.active)) hide();
      else dismiss();
    });
    Studio.on("job:update", updateJob);
    refresh().catch(() => render());
  }

  Studio.updates = { start, open, refresh };
})();
