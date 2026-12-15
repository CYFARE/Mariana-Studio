"use strict";

/* Studio.panels: dock, float, collapse and resize a panel.

   The panel keeps its own DOM and state; this module only moves it between its
   original dock slot and a fixed floating window.  A floating window has a drag
   header, a collapse control, a dock control and eight resize handles, so it
   can be resized from every side and corner.  Positions are remembered per
   panel and brought back inside the viewport when the window shrinks. */
(function () {
  const Studio = window.Studio;
  const { h, icon } = Studio;

  const MIN_WIDTH = 220;
  const MIN_HEIGHT = 80;
  const MARGIN = 8;
  const STEP = 16;
  const LARGE_STEP = 48;
  const EDGES = ["n", "s", "e", "w", "ne", "nw", "se", "sw"];
  const registry = new Map();
  let topZ = 70;

  function clamp(value, low, high) {
    if (high < low) high = low;
    return Math.max(low, Math.min(high, value));
  }

  function number(value, fallback) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function viewport() {
    return {
      width: Math.max(320, window.innerWidth || 1024),
      height: Math.max(240, window.innerHeight || 720),
    };
  }

  function limits(options) {
    const box = viewport();
    return {
      width: Math.min(number(options.minWidth, MIN_WIDTH), box.width - 2 * MARGIN),
      height: Math.min(number(options.minHeight, MIN_HEIGHT), box.height - 2 * MARGIN),
    };
  }

  function defaultRect(options) {
    const box = viewport();
    const width = Math.min(number(options.width, 560), box.width - 2 * MARGIN);
    const height = Math.min(number(options.height, 420), box.height - 2 * MARGIN);
    return {
      width,
      height,
      left: Math.max(MARGIN, Math.round((box.width - width) / 2)),
      top: Math.max(MARGIN + 32, Math.round((box.height - height) / 3)),
    };
  }

  function validRect(value, options) {
    if (!value || typeof value !== "object") return defaultRect(options);
    return {
      width: Math.max(1, number(value.width, defaultRect(options).width)),
      height: Math.max(1, number(value.height, defaultRect(options).height)),
      left: number(value.left, defaultRect(options).left),
      top: number(value.top, defaultRect(options).top),
    };
  }

  function clampRect(value, options) {
    const box = viewport();
    const size = limits(options);
    const width = clamp(value.width, size.width, box.width - 2 * MARGIN);
    const height = clamp(value.height, size.height, box.height - 2 * MARGIN);
    return {
      width,
      height,
      left: clamp(value.left, MARGIN, box.width - width - MARGIN),
      top: clamp(value.top, MARGIN, box.height - height - MARGIN),
    };
  }

  function attach(element, options = {}) {
    if (!element) return null;
    const id = options.id || element.id;
    if (!id) throw new Error("Studio.panels.attach needs a panel id");
    const existing = registry.get(id);
    if (existing) return existing;

    const title = options.title || element.getAttribute("aria-label") || id;
    const store = options.storage || Studio.store;
    const key = `panel-window-${id}`;
    let saved = {};
    try {
      saved = (store && store.get(key, {})) || {};
    } catch (error) {
      saved = {};
    }
    const state = {
      floating: Boolean(saved.floating),
      collapsed: Boolean(saved.collapsed),
      rect: validRect(saved.rect, options),
      parent: element.parentNode,
      next: element.nextSibling,
      shell: null,
      body: null,
      observer: null,
      collapseButtons: [],
      floatButton: null,
    };

    function save() {
      if (!store || typeof store.set !== "function") return;
      store.set(key, {
        floating: state.floating,
        collapsed: state.collapsed,
        rect: {
          left: Math.round(state.rect.left),
          top: Math.round(state.rect.top),
          width: Math.round(state.rect.width),
          height: Math.round(state.rect.height),
        },
      });
    }

    function applyRect() {
      if (!state.shell) return;
      const rect = clampRect(state.rect, options);
      state.rect = rect;
      state.shell.style.left = `${Math.round(rect.left)}px`;
      state.shell.style.top = `${Math.round(rect.top)}px`;
      state.shell.style.width = `${Math.round(rect.width)}px`;
      state.shell.style.height = `${Math.round(rect.height)}px`;
    }

    function ownerHidden() {
      if (!options.owner) return false;
      const owner = document.querySelector(options.owner);
      return Boolean(owner && owner.classList.contains("hidden"));
    }

    function syncVisibility() {
      if (!state.shell) return;
      const hidden = !state.floating || element.classList.contains("hidden") || ownerHidden();
      state.shell.classList.toggle("hidden", hidden);
    }

    function ensureShell() {
      if (state.shell) return state.shell;
      const dock = h("button", {
        class: "icon-button small", type: "button",
        "aria-label": `Dock ${title}`, title: `Dock ${title}`,
      }, icon("fit", "small"));
      const collapse = h("button", {
        class: "icon-button small", type: "button",
        "aria-label": `Collapse ${title}`, title: `Collapse ${title}`,
        "aria-expanded": String(!state.collapsed),
      }, icon("chevron-down", "small"));
      const head = h("div", { class: "studio-float-head" },
        h("span", { class: "studio-float-title", text: title }),
        h("span", { class: "spacer" }), collapse, dock);
      const body = h("div", { class: "studio-float-body" });
      const shell = h("div", {
        class: "studio-float hidden", role: "dialog", "aria-label": `${title} floating panel`,
      }, head, body);
      for (const edge of EDGES) {
        shell.append(h("div", {
          class: "studio-resize-handle", dataset: { edge }, tabIndex: 0, role: "separator",
          "aria-label": `Resize ${title} from the ${edge}`,
          "aria-orientation": edge === "n" || edge === "s" ? "horizontal" : "vertical",
        }));
      }
      document.body.append(shell);
      state.shell = shell;
      state.body = body;
      state.collapseButtons.push(collapse);
      dock.addEventListener("click", () => controller.dock());
      collapse.addEventListener("click", () => controller.toggleCollapsed());
      wireDrag(head);
      for (const handle of shell.querySelectorAll(".studio-resize-handle")) {
        wireResize(handle);
      }
      syncShell();
      return shell;
    }

    function paintCollapseButton(button) {
      if (!button) return;
      const label = state.collapsed ? `Expand ${title}` : `Collapse ${title}`;
      const chevron = state.collapsed ? "chevron-right" : "chevron-down";
      button.setAttribute("aria-expanded", String(!state.collapsed));
      button.title = label;
      button.setAttribute("aria-label", label);
      if (button.dataset.collapseIcon !== chevron) {
        button.replaceChildren(icon(chevron, "small"));
        button.dataset.collapseIcon = chevron;
      }
    }

    function syncShell() {
      if (state.shell) state.shell.classList.toggle("collapsed", state.collapsed);
      for (const button of state.collapseButtons) paintCollapseButton(button);
      if (!state.shell) return;
      if (state.floatButton) {
        state.floatButton.title = state.floating ? `Dock ${title}` : `Float ${title}`;
        state.floatButton.setAttribute(
          "aria-label", state.floating ? `Dock ${title}` : `Float ${title}`);
        state.floatButton.setAttribute("aria-pressed", String(state.floating));
      }
      syncVisibility();
    }

    function observe() {
      if (typeof MutationObserver !== "function") return;
      if (state.observer) state.observer.disconnect();
      state.observer = new MutationObserver(syncVisibility);
      state.observer.observe(element, { attributes: true, attributeFilter: ["class"] });
      if (options.owner) {
        const owner = document.querySelector(options.owner);
        if (owner) {
          state.observer.observe(owner, { attributes: true, attributeFilter: ["class"] });
        }
      }
    }

    function float() {
      if (state.floating) return;
      state.parent = element.parentNode;
      state.next = element.nextSibling;
      ensureShell();
      state.body.append(element);
      element.classList.add("studio-panel-floating");
      state.floating = true;
      state.rect = clampRect(state.rect, options);
      applyRect();
      if (options.onFloat) options.onFloat();
      syncShell();
      save();
    }

    function dock() {
      if (!state.floating) return;
      const parent = state.parent;
      const next = state.next;
      if (parent && next && next.parentNode === parent) parent.insertBefore(element, next);
      else if (parent) parent.append(element);
      element.classList.remove("studio-panel-floating");
      state.floating = false;
      if (state.shell) state.shell.classList.add("hidden");
      if (options.onDock) options.onDock();
      syncShell();
      save();
      const toggle = state.floatButton;
      if (toggle) toggle.focus({ preventScroll: true });
    }

    function toggleCollapsed(force) {
      const next = force === undefined ? !state.collapsed : Boolean(force);
      if (options.collapse === false) {
        if (options.onCollapse) options.onCollapse(next);
        return;
      }
      state.collapsed = next;
      element.classList.toggle("panel-collapsed", next);
      if (state.shell) state.shell.classList.toggle("collapsed", next);
      if (options.onCollapse) options.onCollapse(next);
      syncShell();
      save();
    }

    function raise() {
      topZ += 1;
      if (state.shell) state.shell.style.zIndex = String(topZ);
    }

    function wireDrag(head) {
      let drag = null;
      head.addEventListener("pointerdown", event => {
        if (event.button !== 0 || !state.floating) return;
        if (event.target.closest("button, input, select, textarea, a, [role='separator']")) return;
        raise();
        drag = {
          pointer: event.pointerId, x: event.clientX, y: event.clientY,
          left: state.rect.left, top: state.rect.top,
        };
        state.shell.classList.add("dragging");
        if (head.setPointerCapture) head.setPointerCapture(event.pointerId);
        event.preventDefault();
      });
      head.addEventListener("pointermove", event => {
        if (!drag || event.pointerId !== drag.pointer) return;
        state.rect.left = drag.left + (event.clientX - drag.x);
        state.rect.top = drag.top + (event.clientY - drag.y);
        applyRect();
      });
      const finish = event => {
        if (!drag || (event && event.pointerId !== drag.pointer)) return;
        drag = null;
        state.shell.classList.remove("dragging");
        applyRect();
        save();
      };
      head.addEventListener("pointerup", finish);
      head.addEventListener("pointercancel", finish);
      head.addEventListener("dblclick", event => {
        if (event.target.closest("button, input, select, textarea, a")) return;
        controller.toggleCollapsed();
      });
    }

    function adjustFromKeyboard(handle, edge, event) {
      const step = event.shiftKey ? LARGE_STEP : STEP;
      let dx = 0;
      let dy = 0;
      if (event.key === "ArrowLeft") dx = -step;
      else if (event.key === "ArrowRight") dx = step;
      else if (event.key === "ArrowUp") dy = -step;
      else if (event.key === "ArrowDown") dy = step;
      else return;
      event.preventDefault();
      const rect = { ...state.rect };
      if (edge.includes("e")) rect.width += dx;
      if (edge.includes("s")) rect.height += dy;
      if (edge.includes("w")) {
        rect.width -= dx;
        rect.left += dx;
      }
      if (edge.includes("n")) {
        rect.height -= dy;
        rect.top += dy;
      }
      const size = limits(options);
      if (rect.width < size.width) {
        if (edge.includes("w")) rect.left -= size.width - rect.width;
        rect.width = size.width;
      }
      if (rect.height < size.height) {
        if (edge.includes("n")) rect.top -= size.height - rect.height;
        rect.height = size.height;
      }
      state.rect = clampRect(rect, options);
      applyRect();
      save();
      handle.setAttribute("aria-valuenow",
        String(Math.round(edge.includes("e") || edge.includes("w") ? state.rect.width : state.rect.height)));
    }

    function wireResize(handle) {
      const edge = handle.dataset.edge || "se";
      let drag = null;
      handle.addEventListener("pointerdown", event => {
        if (event.button !== 0 || !state.floating) return;
        raise();
        drag = {
          pointer: event.pointerId, x: event.clientX, y: event.clientY, rect: { ...state.rect },
        };
        state.shell.classList.add("resizing");
        if (handle.setPointerCapture) handle.setPointerCapture(event.pointerId);
        event.preventDefault();
      });
      handle.addEventListener("pointermove", event => {
        if (!drag || event.pointerId !== drag.pointer) return;
        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;
        const rect = { ...drag.rect };
        if (edge.includes("e")) rect.width += dx;
        if (edge.includes("s")) rect.height += dy;
        if (edge.includes("w")) {
          rect.width -= dx;
          rect.left += dx;
        }
        if (edge.includes("n")) {
          rect.height -= dy;
          rect.top += dy;
        }
        const size = limits(options);
        if (rect.width < size.width) {
          if (edge.includes("w")) rect.left -= size.width - rect.width;
          rect.width = size.width;
        }
        if (rect.height < size.height) {
          if (edge.includes("n")) rect.top -= size.height - rect.height;
          rect.height = size.height;
        }
        state.rect = clampRect(rect, options);
        applyRect();
      });
      const finish = event => {
        if (!drag || (event && event.pointerId !== drag.pointer)) return;
        drag = null;
        state.shell.classList.remove("resizing");
        applyRect();
        save();
      };
      handle.addEventListener("pointerup", finish);
      handle.addEventListener("pointercancel", finish);
      handle.addEventListener("keydown", event => adjustFromKeyboard(handle, edge, event));
    }

    const controller = {
      id,
      title,
      element,
      float,
      dock,
      toggleFloat() { if (state.floating) dock(); else float(); },
      toggleCollapsed,
      get floating() { return state.floating; },
      get collapsed() { return state.collapsed; },
      get rect() { return { ...state.rect }; },
      reset() {
        state.rect = defaultRect(options);
        state.collapsed = false;
        element.classList.remove("panel-collapsed");
        applyRect();
        syncShell();
        save();
      },
      destroy() {
        if (state.observer) state.observer.disconnect();
        if (state.floating) dock();
        if (state.shell) state.shell.remove();
        state.shell = null;
        registry.delete(id);
      },
    };

    // Header controls: a float/dock button and (unless the panel owns its own
    // collapse behaviour) a chevron that folds it to its title bar.
    const controls = options.controls
      ? element.querySelector(options.controls) : element.querySelector("header");
    if (controls) {
      const floatButton = h("button", {
        class: "icon-button small studio-panel-float", type: "button",
        "aria-label": `Float ${title}`, title: `Float ${title}`, "aria-pressed": "false",
      }, icon("external", "small"));
      floatButton.addEventListener("click", () => controller.toggleFloat());
      state.floatButton = floatButton;
      controls.append(floatButton);
      if (options.collapse !== false) {
        const collapseButton = h("button", {
          class: "icon-button small", type: "button",
          "aria-label": `Collapse ${title}`, title: `Collapse ${title}`,
          "aria-expanded": "true",
        }, icon("chevron-down", "small"));
        collapseButton.addEventListener("click", () => controller.toggleCollapsed());
        state.collapseButtons.push(collapseButton);
        controls.append(collapseButton);
      }
    }

    if (state.collapsed && options.collapse !== false) {
      element.classList.add("panel-collapsed");
    }
    observe();
    registry.set(id, controller);
    if (state.floating) float();
    syncShell();

    if (typeof window !== "undefined" && window.addEventListener) {
      window.addEventListener("resize", () => {
        if (!state.floating) return;
        applyRect();
        save();
      });
    }
    return controller;
  }

  Studio.panels = {
    attach,
    get: id => registry.get(id) || null,
    toggle(id) {
      const panel = registry.get(id);
      if (panel) panel.toggleFloat();
    },
    dock(id) {
      const panel = registry.get(id);
      if (panel) panel.dock();
    },
    float(id) {
      const panel = registry.get(id);
      if (panel) panel.float();
    },
    toggleCollapsed(id) {
      const panel = registry.get(id);
      if (panel) panel.toggleCollapsed();
    },
  };
})();
