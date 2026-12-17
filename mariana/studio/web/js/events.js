"use strict";

/* Studio events: the in-page event bus and keyboard shortcut registry.
   Views subscribe with Studio.on and never reach into another view. */
(function () {
  const Studio = window.Studio;
  const listeners = new Map();
  const shortcuts = new Map();

  function on(name, handler) {
    if (!listeners.has(name)) listeners.set(name, new Set());
    listeners.get(name).add(handler);
    return () => listeners.get(name).delete(handler);
  }

  function emit(name, payload) {
    const handlers = listeners.get(name);
    if (!handlers || !handlers.size) return;
    /* The common one-listener case needs no snapshot allocation. */
    const candidates = handlers.size === 1 ? handlers : Array.from(handlers);
    for (const handler of candidates) {
      try {
        handler(payload);
      } catch (error) {
        console.error(`Listener for "${name}" failed`, error);
      }
    }
  }

  function shortcut(combo, handler) {
    const key = combo.toLowerCase();
    if (!shortcuts.has(key)) shortcuts.set(key, new Set());
    shortcuts.get(key).add(handler);
  }

  function isTyping(target) {
    return Boolean(target && target.closest && target.closest("input, textarea, select, [contenteditable='true']"));
  }

  const KEY_ALIASES = { arrowup: "up", arrowdown: "down", arrowleft: "left", arrowright: "right" };

  document.addEventListener("keydown", event => {
    const modifier = event.ctrlKey || event.metaKey;
    const raw = event.key.toLowerCase();
    const key = KEY_ALIASES[raw] || raw;
    // F12 is a navigation key, not text: it should reach the IDE even while the
    // code editor has focus.  Other function keys keep the typing guard.
    const navigationKey = key === "f12";
    if (!modifier && isTyping(event.target) && !navigationKey) return;
    const combo = `${modifier ? "mod+" : ""}${event.altKey ? "alt+" : ""}${event.shiftKey && (modifier || event.altKey) ? "shift+" : ""}${key}`;
    const handlers = shortcuts.get(combo);
    if (!handlers) return;
    let handled = false;
    const candidates = handlers.size === 1 ? handlers : Array.from(handlers);
    for (const handler of candidates) {
      try {
        if (handler(event) !== false) handled = true;
      } catch (error) {
        console.error(`Shortcut ${combo} failed`, error);
      }
    }
    if (handled) event.preventDefault();
  });

  Object.assign(Studio, { on, emit, shortcut, isTyping });
})();
