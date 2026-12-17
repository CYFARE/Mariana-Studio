"use strict";

/* Studio DOM: element construction and the few selectors every module uses.
   No workspace, API or formatting knowledge lives here. */
(function () {
  const Studio = (window.Studio = {});
  const SVG_NS = "http://www.w3.org/2000/svg";
  const PROPERTIES = new Set([
    "value", "checked", "disabled", "selected", "hidden", "type", "href", "title", "id", "placeholder",
    "name", "min", "max", "step", "rows", "tabIndex", "htmlFor", "open", "readOnly", "required",
    "multiple", "src", "alt", "target", "rel", "draggable", "spellcheck", "autocomplete", "download",
    "indeterminate", "colSpan", "width", "height",
  ]);

  const APPEND_BATCH_SIZE = 128;
  const $ = id => document.getElementById(id);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  function flush(parent, children) {
    parent.append(...children);
    children.length = 0;
  }

  function collectChildren(parent, children, batch) {
    for (let index = 0; index < children.length; index++) {
      const child = children[index];
      if (child === null || child === undefined || child === false || child === "") continue;
      if (Array.isArray(child)) collectChildren(parent, child, batch);
      else {
        batch.push(typeof child === "string" ? child : child instanceof Node ? child : String(child));
        if (batch.length === APPEND_BATCH_SIZE) flush(parent, batch);
      }
    }
  }

  function append(parent, children) {
    if (children.length === 0) return parent;
    if (children.length === 1 && !Array.isArray(children[0])) {
      const child = children[0];
      if (child === null || child === undefined || child === false || child === "") return parent;
      parent.append(typeof child === "string" ? child : child instanceof Node ? child : String(child));
      return parent;
    }
    const batch = [];
    collectChildren(parent, children, batch);
    if (batch.length) flush(parent, batch);
    return parent;
  }

  function appendChildren(parent, ...children) {
    return append(parent, children);
  }

  /* Build an element: h("button", { class: "button", onclick: handler }, "Label"). */
  function h(tag, attributes, ...children) {
    const element = document.createElement(tag);
    if (attributes) {
      const keys = Object.keys(attributes);
      for (let index = 0; index < keys.length; index++) {
        const key = keys[index];
        const value = attributes[key];
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") element.className = value;
        else if (key === "text") element.textContent = value;
        else if (key === "dataset") Object.assign(element.dataset, value);
        else if (key === "style") setStyle(element, value);
        else if (typeof value === "function" && key.startsWith("on")) element.addEventListener(key.slice(2), value);
        else if (PROPERTIES.has(key)) element[key] = value;
        else element.setAttribute(key, value === true ? "" : String(value));
      }
    }
    return children.length ? append(element, children) : element;
  }

  /* Styles are set through the CSSOM: the page's CSP forbids style="" attributes. */
  function setStyle(element, styles) {
    if (!styles) return;
    const style = element.style;
    const names = Object.keys(styles);
    for (let index = 0; index < names.length; index++) {
      const name = names[index];
      if (name.startsWith("--")) style.setProperty(name, styles[name]);
      else style[name] = styles[name];
    }
  }

  const icons = new Map();

  function icon(name, className) {
    const key = `${name}\u0000${className || ""}`;
    const cached = icons.get(key);
    if (cached && typeof cached.cloneNode === "function") return cached.cloneNode(true);
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", className ? `icon ${className}` : "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(SVG_NS, "use");
    use.setAttribute("href", `#i-${name}`);
    svg.append(use);
    if (typeof svg.cloneNode === "function") {
      if (icons.size >= 128) icons.clear();
      icons.set(key, svg.cloneNode(true));
    }
    return svg;
  }

  function clear(element) {
    element.replaceChildren();
    return element;
  }

  Object.assign(Studio, { $, $$, h, append: appendChildren, icon, clear, setStyle });
})();
