"use strict";

(function () {
  const Studio = window.Studio;
  const { $, icon } = Studio;

  function putIcon(id, name) {
    const element = $(id);
    if (element && !element.children.length) element.append(icon(name, "small"));
  }

  function theme() {
    const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    const modes = [
      { id: "system", label: "System", icon: "monitor" },
      { id: "light", label: "Light", icon: "sun" },
      { id: "dark", label: "Dark", icon: "moon" },
      { id: "paper", label: "Paper · warm neutral", icon: "book" },
      { id: "forest", label: "Forest · sage", icon: "book" },
      { id: "rose", label: "Rose · warm blush", icon: "sparkle" },
      { id: "midnight", label: "Midnight · deep navy", icon: "moon" },
    ];
    const currentMode = () => document.documentElement.dataset.themeMode || "system";
    const resolved = mode => mode === "system"
      ? (media && media.matches ? "dark" : "light") : mode;
    const byId = new Map(modes.map(item => [item.id, item]));
    const entry = mode => byId.get(mode) || modes[0];
    const apply = (mode, announce = true) => {
      const next = resolved(mode);
      document.documentElement.dataset.theme = next;
      document.documentElement.dataset.themeMode = mode;
      const meta = $("app-theme-color");
      const surface = getComputedStyle(document.documentElement)
        .getPropertyValue("--bg").trim();
      if (meta && surface) meta.setAttribute("content", surface);
      Studio.store.set("theme", mode);
      $("theme-icon").setAttribute("href", `#i-${entry(mode).icon}`);
      $("theme-toggle").setAttribute("aria-label", `Theme: ${entry(mode).label}. Choose theme`);
      $("theme-toggle").setAttribute("title", `Theme: ${entry(mode).label}`);
      if (announce) Studio.emit("theme", next);
    };
    const choose = anchor => Studio.overlay.menu(anchor, [
      { heading: "Theme" },
      ...modes.map(item => ({
        label: item.label, icon: item.icon,
        hint: currentMode() === item.id ? "Current" : "",
        onSelect: () => apply(item.id),
      })),
    ], { label: "Theme", align: "end" });
    apply(currentMode(), false);
    $("theme-toggle").addEventListener("click", event => choose(event.currentTarget));
    if (media && media.addEventListener) {
      media.addEventListener("change", () => {
        if (currentMode() === "system") apply("system");
      });
    }
    Studio.theme = { modes, set: mode => apply(mode), current: currentMode, resolved };
  }

  async function start() {
    for (const [id, name] of Object.entries({
      "chat-more": "more", "chat-settings": "settings", "chat-settings-close": "x",
      "chat-provider": "globe", "chat-conversations": "sidebar",
      "chat-list-close": "x",
      "agents-undo": "undo", "agents-redo": "redo", "agents-more": "more", "agents-add-ability": "plus",
      "agents-provider": "globe", "agents-pane-menu": "layout", "agents-toggle-details": "table",
      "agents-add-node": "plus", "agents-find-toggle": "search", "agents-pan-mode": "hand", "agents-run-menu": "chevron-down",
      "agents-zoom-out": "zoom-out", "agents-zoom-in": "zoom-in", "agents-fit": "fit", "agents-layout": "layout",
    })) putIcon(id, name);
    theme();
    if ("serviceWorker" in navigator && window.isSecureContext) {
      navigator.serviceWorker.register("/sw.js").catch(() => {
        /* Service workers are optional; Studio stays fully usable without one. */
      });
    }
    $("shell-command-key").textContent = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ K" : "Ctrl K";
    const collapsed = Studio.store.get("sidebar-collapsed", false);
    $("app").classList.toggle("collapsed", collapsed);
    $("shell-collapse").addEventListener("click", () => {
      const value = !$("app").classList.contains("collapsed");
      $("app").classList.toggle("collapsed", value);
      Studio.store.set("sidebar-collapsed", value);
      $("shell-collapse").setAttribute("aria-label", value ? "Expand sidebar" : "Collapse sidebar");
    });
    const menuOpen = () => $("app").classList.contains("menu-open");
    const setMenu = (open, moveFocus = false) => {
      $("app").classList.toggle("menu-open", open);
      document.body.classList.toggle("menu-open", open);
      $("shell-menu").setAttribute("aria-expanded", String(open));
      $("shell-menu").setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
      if (!moveFocus) return;
      requestAnimationFrame(() => {
        if (open) {
          const target = document.querySelector(".nav-item[aria-current='page']")
            || document.querySelector(".nav-item");
          if (target) target.focus();
        } else {
          $("shell-menu").focus();
        }
      });
    };
    $("shell-menu").addEventListener("click", () => setMenu(!menuOpen(), true));
    document.addEventListener("keydown", event => {
      if (event.key !== "Escape" || !menuOpen() || document.querySelector("dialog[open]")) return;
      setMenu(false, true);
    });
    window.addEventListener("resize", () => { if (window.innerWidth > 900 && menuOpen()) setMenu(false); });
    $("skip-to-main").addEventListener("click", event => {
      event.preventDefault();
      $("main").focus({ preventScroll: true });
    });
    $("app").addEventListener("click", event => {
      if (menuOpen() && !event.target.closest(".sidebar, #shell-menu")) setMenu(false);
    });
    Studio.palette.start();
    Studio.jobs.start();
    Studio.dependencies.start();
    Studio.updates.start();
    Studio.workbench.mount();
    // Access control must finish before any workspace starts making API calls;
    // a slow or unavailable server leaves the gate hidden and the shell usable.
    if (Studio.auth) await Studio.auth.ensure();
    // Paint the routed workspace immediately; hardware discovery must never
    // hold the whole UI behind a slow probe.
    Studio.views.start();
    try {
      const state = await Studio.api("/api/state");
      Studio.state = { ...Studio.state, ...state };
      const device = state.device || "CPU";
      $("shell-device").textContent = device;
      $("shell-device").title = device;
      Studio.emit("state", state);
    } catch (error) {
      $("shell-device").textContent = "Studio unavailable";
      $("shell-device").title = "Studio unavailable";
      Studio.toast(error.message, "error");
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
