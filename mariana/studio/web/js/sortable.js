"use strict";

/* Studio.sortable: pointer and keyboard reordering for tab bars.

   During a drag the DOM is never rebuilt and no item is laid out: only
   transforms change, coalesced to one animation frame.  The elements move once
   on drop, where a FLIP transition settles the dragged tab into its slot.  The
   order can be persisted through Studio.store and every move is announced to
   assistive technology.  Custom tab bars pass their own items, key and
   onReorder; state-backed views keep their own persistence. */
(function () {
  const Studio = window.Studio;
  const THRESHOLD = 6;
  const SETTLE_MS = 190;
  const EASE = "cubic-bezier(.2,.8,.2,1)";
  const attached = new WeakMap();
  let liveRegion = null;

  function requestFrame(callback) {
    if (typeof window.requestAnimationFrame === "function") return window.requestAnimationFrame(callback);
    return setTimeout(callback, 16);
  }

  function announce(text) {
    if (!text || !document.body) return;
    if (!liveRegion) {
      liveRegion = document.createElement("div");
      liveRegion.className = "sr-only";
      liveRegion.setAttribute("role", "status");
      liveRegion.setAttribute("aria-live", "polite");
      document.body.append(liveRegion);
    }
    liveRegion.textContent = text;
  }

  function defaultKey(item, index) {
    const data = item.dataset || {};
    const key = data.tab || data.key || data.sortKey || data.path || data.view || data.workspace;
    return String(key || item.id || index);
  }

  function itemLabel(item) {
    const explicit = item.getAttribute && (item.getAttribute("aria-label") || item.getAttribute("title"));
    const text = explicit || item.textContent || "Tab";
    return String(text).replace(/\s+/g, " ").trim().slice(0, 80);
  }

  function place(parent, ordered) {
    if (!ordered.length) return;
    const marker = document.createComment ? document.createComment("sort") : null;
    if (marker) {
      parent.insertBefore(marker, ordered[0]);
      for (const item of ordered) parent.insertBefore(item, marker);
      parent.removeChild(marker);
      return;
    }
    for (let index = ordered.length - 1; index >= 0; index -= 1) {
      const next = ordered[index + 1] || null;
      parent.insertBefore(ordered[index], next);
    }
  }

  function reordered(items, from, to) {
    const next = items.slice();
    const moved = next.splice(from, 1)[0];
    next.splice(Math.max(0, Math.min(next.length, to)), 0, moved);
    return next;
  }

  function restore(container, items, keyOf, persist) {
    if (!persist || !Studio.store) return;
    const saved = Studio.store.get(persist, null);
    if (!Array.isArray(saved) || !saved.length) return;
    const byKey = new Map();
    for (let index = 0; index < items.length; index += 1) {
      byKey.set(keyOf(items[index], index), items[index]);
    }
    const ordered = [];
    for (const key of saved) {
      const item = byKey.get(String(key));
      if (item && !ordered.includes(item)) ordered.push(item);
    }
    for (const item of items) if (!ordered.includes(item)) ordered.push(item);
    if (ordered.length !== items.length) return;
    if (ordered.every((item, index) => item === items[index])) return;
    const parent = items[0].parentNode;
    if (parent) place(parent, ordered);
  }

  function attach(container, options = {}) {
    if (!container) return null;
    const existing = attached.get(container);
    if (existing) return existing;
    const opts = {
      persist: null, axis: "", key: null, items: null, onReorder: null, ignore: null,
      ...options,
    };
    const keyOf = (item, index) => (opts.key ? opts.key(item, index) : defaultKey(item, index));
    const rawItems = () => {
      if (typeof opts.items === "function") return Array.from(opts.items() || []);
      const children = Array.from(container.children || []);
      return children.filter(item => item && item.getAttribute
        && item.getAttribute("role") === "tab");
    };
    const currentItems = () => rawItems().filter(item => item && item.classList
      && !item.classList.contains("hidden"));

    restore(container, currentItems(), keyOf, opts.persist);

    let pending = null;
    let drag = null;
    let bound = false;

    function persistOrder(order) {
      if (!opts.persist || !Studio.store) return;
      Studio.store.set(opts.persist, order.map((item, index) => keyOf(item, index)));
    }

    function applyOrder(next, moveOptions = {}) {
      const moved = moveOptions.movedItem || null;
      const animate = moveOptions.animate !== false;
      const parent = next[0] && next[0].parentNode;
      if (!parent) return false;
      const fromRect = animate && moved && typeof moved.getBoundingClientRect === "function"
        ? moved.getBoundingClientRect() : null;
      place(parent, next);
      container.classList.remove("tab-sortable-active");
      for (const item of next) {
        if (item === moved) continue;
        if (item.style) {
          item.style.transform = "";
          item.style.transition = "";
        }
        item.classList.remove("tab-dragging");
      }
      if (moved) {
        moved.classList.remove("tab-dragging");
        if (moved.style) {
          moved.style.transition = "";
          moved.style.transform = "";
        }
        if (fromRect && typeof moved.getBoundingClientRect === "function") {
          const finalRect = moved.getBoundingClientRect();
          const dx = fromRect.left - finalRect.left;
          const dy = fromRect.top - finalRect.top;
          if ((Math.abs(dx) > 0.5 || Math.abs(dy) > 0.5) && moved.style) {
            moved.style.transition = "none";
            moved.style.transform = `translate3d(${dx}px, ${dy}px, 0)`;
            requestFrame(() => {
              moved.style.transition = `transform ${SETTLE_MS}ms ${EASE}`;
              moved.style.transform = "";
              setTimeout(() => {
                if (moved.style) moved.style.transition = "";
              }, SETTLE_MS + 40);
            });
          }
        }
      }
      persistOrder(next);
      if (opts.onReorder) {
        try {
          opts.onReorder(next.slice(), moved);
        } catch (error) {
          /* a view listener must never strand the primitive mid-reorder */
        }
      }
      if (moveOptions.announce && moved) {
        const index = next.indexOf(moved);
        announce(`Moved ${itemLabel(moved)} to position ${index + 1} of ${next.length}.`);
      }
      return true;
    }

    function move(from, to, moveOptions = {}) {
      const items = currentItems();
      if (items.length < 2) return false;
      const fromIndex = typeof from === "number" ? from : items.indexOf(from);
      if (fromIndex < 0 || fromIndex >= items.length) return false;
      const toIndex = Math.max(0, Math.min(items.length - 1, Number(to) || 0));
      if (fromIndex === toIndex) return false;
      const moved = items[fromIndex];
      const next = reordered(items, fromIndex, toIndex);
      return applyOrder(next, { movedItem: moved, ...moveOptions });
    }

    function settleBack(state) {
      const { items } = state;
      container.classList.remove("tab-sortable-active");
      for (const node of items) {
        if (!node.style) continue;
        node.style.transition = `transform ${SETTLE_MS}ms ${EASE}`;
        node.style.transform = "";
      }
      setTimeout(() => {
        for (const node of items) {
          if (node.style) node.style.transition = "";
          node.classList.remove("tab-dragging");
        }
      }, SETTLE_MS + 40);
    }

    function swallowNextClick() {
      let done = false;
      let timer = 0;
      const cleanup = () => {
        container.removeEventListener("click", swallow, true);
        clearTimeout(timer);
      };
      const swallow = event => {
        if (done) return;
        done = true;
        if (event.preventDefault) event.preventDefault();
        if (event.stopPropagation) event.stopPropagation();
        cleanup();
      };
      timer = setTimeout(cleanup, 300);
      container.addEventListener("click", swallow, true);
    }

    function bindWindow() {
      if (bound) return;
      bound = true;
      const target = window.addEventListener ? window : document;
      target.addEventListener("pointermove", onPointerMove, { passive: false });
      target.addEventListener("pointerup", onPointerUp);
      target.addEventListener("pointercancel", onPointerCancel);
      target.addEventListener("keydown", onEscape, true);
    }

    function unbindWindow() {
      if (!bound) return;
      bound = false;
      const target = window.removeEventListener ? window : document;
      target.removeEventListener("pointermove", onPointerMove);
      target.removeEventListener("pointerup", onPointerUp);
      target.removeEventListener("pointercancel", onPointerCancel);
      target.removeEventListener("keydown", onEscape, true);
    }

    function updateSiblingTransforms(state) {
      const shift = (state.horizontal ? state.rects[state.index].width : state.rects[state.index].height)
        + state.step;
      for (let index = 0; index < state.items.length; index += 1) {
        const node = state.items[index];
        if (node === state.item || !node.style) continue;
        let offset = 0;
        if (state.singleRow) {
          if (state.index < state.target && index > state.index && index <= state.target) offset = -shift;
          else if (state.index > state.target && index >= state.target && index < state.index) offset = shift;
        }
        if (state.horizontal) node.style.transform = offset ? `translate3d(${offset}px, 0, 0)` : "";
        else node.style.transform = offset ? `translate3d(0, ${offset}px, 0)` : "";
      }
    }

    function paintDrag() {
      const state = drag;
      if (!state) return;
      state.frame = 0;
      const dx = state.lastX - state.startX;
      const dy = state.lastY - state.startY;
      const others = state.others;
      if (others.length) {
        let nearest = others[0];
        let best = Infinity;
        for (const entry of others) {
          const offsetX = state.lastX - entry.cx;
          const offsetY = state.lastY - entry.cy;
          const distance = offsetX * offsetX + offsetY * offsetY;
          if (distance < best) {
            best = distance;
            nearest = entry;
          }
        }
        const rect = nearest.rect;
        const sameLine = Math.abs(state.lastY - nearest.cy) < Math.max(4, rect.height / 2);
        const after = state.axis === "x" && sameLine ? state.lastX > nearest.cx : state.lastY > nearest.cy;
        const position = nearest.index > state.index ? nearest.index - 1 : nearest.index;
        const target = Math.max(0, Math.min(state.items.length - 1, position + (after ? 1 : 0)));
        if (target !== state.target) {
          state.target = target;
          updateSiblingTransforms(state);
        }
      }
      if (state.item.style) {
        if (state.horizontal) {
          const lift = Math.max(-6, Math.min(6, dy));
          state.item.style.transform = `translate3d(${dx}px, ${lift}px, 0)`;
        } else {
          const lean = Math.max(-6, Math.min(6, dx));
          state.item.style.transform = `translate3d(${lean}px, ${dy}px, 0)`;
        }
      }
      if (opts.onDragMove) {
        try {
          opts.onDragMove(state);
        } catch (error) {
          /* drag feedback must not break the drag */
        }
      }
    }

    function schedulePaint() {
      if (!drag || drag.frame) return;
      drag.frame = requestFrame(paintDrag);
    }

    function beginDrag(event) {
      const start = pending;
      pending = null;
      if (!start) return;
      const items = start.items;
      const rects = items.map(item => (typeof item.getBoundingClientRect === "function"
        ? item.getBoundingClientRect() : { left: 0, top: 0, width: 0, height: 0 }));
      const first = rects[0];
      const sameRow = rects.every(rect => Math.abs(rect.top - first.top) < 4);
      const sameColumn = rects.every(rect => Math.abs(rect.left - first.left) < 4);
      const horizontal = sameRow || !sameColumn;
      let step = 0;
      if (items.length > 1 && (sameRow || sameColumn)) {
        step = horizontal ? rects[1].left - rects[0].right : rects[1].top - rects[0].bottom;
        if (!Number.isFinite(step) || step < 0) step = 0;
      }
      const index = items.indexOf(start.item);
      const others = [];
      for (let at = 0; at < rects.length; at += 1) {
        if (at === index) continue;
        const rect = rects[at];
        others.push({ index: at, rect, cx: rect.left + rect.width / 2, cy: rect.top + rect.height / 2 });
      }
      drag = {
        pointerId: start.pointerId,
        item: start.item,
        items,
        original: items.slice(),
        index,
        others,
        target: items.indexOf(start.item),
        rects,
        startX: start.startX,
        startY: start.startY,
        lastX: event.clientX,
        lastY: event.clientY,
        horizontal,
        singleRow: sameRow || sameColumn,
        axis: horizontal ? "x" : "y",
        step,
        frame: 0,
      };
      container.classList.add("tab-sortable-active");
      drag.item.classList.add("tab-dragging");
      if (typeof container.setPointerCapture === "function" && start.pointerId !== undefined) {
        try {
          container.setPointerCapture(start.pointerId);
        } catch (error) {
          /* pointer capture is an optional improvement */
        }
      }
      if (opts.onDragStart) {
        try {
          opts.onDragStart(drag);
        } catch (error) {
          /* drag feedback must not break the drag */
        }
      }
      schedulePaint();
    }

    function finishDrag(cancelled, event) {
      const state = drag;
      if (!state) return;
      drag = null;
      if (event && event.clientX !== undefined) {
        state.lastX = event.clientX;
        state.lastY = event.clientY;
      }
      if (state.frame) {
        if (typeof window.cancelAnimationFrame === "function") window.cancelAnimationFrame(state.frame);
        else clearTimeout(state.frame);
        state.frame = 0;
      }
      let external = false;
      if (!cancelled && typeof opts.externalDrop === "function") {
        try {
          external = Boolean(opts.externalDrop(state, event));
        } catch (error) {
          external = false;
        }
      }
      if (external) {
        settleBack(state);
      } else if (!cancelled && state.target !== state.index) {
        const next = reordered(state.original, state.index, state.target);
        applyOrder(next, { movedItem: state.item, animate: true });
      } else {
        settleBack(state);
      }
      swallowNextClick();
      if (typeof container.releasePointerCapture === "function" && state.pointerId !== undefined) {
        try {
          container.releasePointerCapture(state.pointerId);
        } catch (error) {
          /* already released */
        }
      }
      if (opts.onDragEnd) {
        try {
          opts.onDragEnd(state, cancelled, external);
        } catch (error) {
          /* drag cleanup must never throw */
        }
      }
    }

    function onPointerDown(event) {
      if (event.defaultPrevented || pending || drag) return;
      if (event.pointerType === "mouse" && event.button !== 0) return;
      if (event.button !== undefined && event.button !== 0 && event.pointerType !== "touch") return;
      const target = event.target;
      if (!target || typeof target.closest !== "function") return;
      const items = currentItems();
      if (items.length < 2) return;
      const item = target.closest('[role="tab"]');
      if (!item || items.indexOf(item) < 0) return;
      if (target !== item) {
        const interactive = target.closest("button, a, input, textarea, select, [data-no-drag]");
        if (interactive && interactive !== item) return;
      }
      if (opts.ignore && target.closest(opts.ignore)) return;
      pending = {
        pointerId: event.pointerId,
        item,
        items: items.slice(),
        startX: event.clientX,
        startY: event.clientY,
      };
      bindWindow();
    }

    function onPointerMove(event) {
      if (!pending && !drag) return;
      const state = drag || pending;
      if (event.pointerId !== undefined && state.pointerId !== undefined
          && event.pointerId !== state.pointerId) return;
      if (!drag) {
        const dx = event.clientX - pending.startX;
        const dy = event.clientY - pending.startY;
        if (dx * dx + dy * dy < THRESHOLD * THRESHOLD) return;
        beginDrag(event);
        return;
      }
      drag.lastX = event.clientX;
      drag.lastY = event.clientY;
      if (event.cancelable !== false && event.preventDefault) event.preventDefault();
      schedulePaint();
    }

    function onPointerUp(event) {
      if (!pending && !drag) return;
      const state = drag || pending;
      if (event.pointerId !== undefined && state.pointerId !== undefined
          && event.pointerId !== state.pointerId) return;
      if (drag) finishDrag(false, event);
      pending = null;
      unbindWindow();
    }

    function onPointerCancel(event) {
      if (!pending && !drag) return;
      const state = drag || pending;
      if (event.pointerId !== undefined && state.pointerId !== undefined
          && event.pointerId !== state.pointerId) return;
      if (drag) finishDrag(true, event);
      pending = null;
      unbindWindow();
    }

    function onEscape(event) {
      if (event.key !== "Escape") return;
      if (drag) {
        if (event.preventDefault) event.preventDefault();
        if (event.stopPropagation) event.stopPropagation();
        finishDrag(true);
      }
      pending = null;
      unbindWindow();
    }

    function onKeyDown(event) {
      if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
      const items = currentItems();
      if (items.length < 2) return;
      const target = event.target;
      const item = target && typeof target.closest === "function"
        ? target.closest('[role="tab"]') : null;
      const index = item ? items.indexOf(item) : -1;
      if (index < 0) return;
      if (event.preventDefault) event.preventDefault();
      if (event.stopPropagation) event.stopPropagation();
      const delta = event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 1;
      const next = Math.max(0, Math.min(items.length - 1, index + delta));
      if (next !== index) move(index, next, { announce: true });
    }

    container.addEventListener("pointerdown", onPointerDown);
    container.addEventListener("keydown", onKeyDown);

    const control = {
      container,
      keyOf,
      items: () => currentItems().slice(),
      order: () => currentItems().slice(),
      move,
      refresh: () => {
        restore(container, currentItems(), keyOf, opts.persist);
      },
      destroy() {
        container.removeEventListener("pointerdown", onPointerDown);
        container.removeEventListener("keydown", onKeyDown);
        unbindWindow();
        attached.delete(container);
      },
    };
    attached.set(container, control);
    return control;
  }

  Studio.sortable = { attach, announce };
})();
