"use strict";

/* Studio.documents: render common document blocks and interactive Mermaid
   diagrams, let a person mark an area (text, a block, table cells or a
   diagram element), describe a change and stream a live preview of the
   assistant's edit before accepting it.  The backend owns parsing and format
   writing; this module owns selection, preview and the accept/discard flow. */
(function () {
  const Studio = window.Studio;
  const h = Studio.h || (() => null);
  const icon = Studio.icon || (() => null);

  const EDITABLE_BLOCKS = new Set(["paragraph", "heading", "list_item", "quote", "code", "note"]);
  const FORMAT_LABELS = {
    pdf: "PDF", docx: "Word document", xlsx: "Excel workbook", pptx: "PowerPoint deck",
    odt: "OpenDocument text", ods: "OpenDocument spreadsheet", odp: "OpenDocument presentation",
    rtf: "RTF document", epub: "EPUB book", mermaid: "Mermaid diagram",
  };
  const KIND_LABELS = {
    paragraph: "Paragraph", heading: "Heading", list_item: "List item", quote: "Quote",
    code: "Code block", note: "Notes", table: "Table", sheet: "Sheet", image: "Image",
  };
  const ZOOMS = [0.8, 0.9, 1, 1.1, 1.25, 1.5];

  function text(value) {
    return String(value === undefined || value === null ? "" : value);
  }

  function formatLabel(format) {
    const key = text(format).toLowerCase();
    return FORMAT_LABELS[key] || (key ? key.toUpperCase() : "Document");
  }

  function columnName(index) {
    let value = Number(index) + 1;
    let letters = "";
    while (value > 0) {
      const remainder = (value - 1) % 26;
      letters = String.fromCharCode(65 + remainder) + letters;
      value = Math.floor((value - 1) / 26);
    }
    return letters;
  }

  function blockSnippet(block, limit = 70) {
    const value = String(block && block.text || "").replace(/\s+/g, " ").trim();
    if (!value) return "";
    return value.length > limit ? `${value.slice(0, limit - 1)}…` : value;
  }

  function plainText(model, limit = 60_000) {
    if (!model || !Array.isArray(model.blocks)) return "";
    const pieces = [];
    let total = 0;
    const add = piece => {
      pieces.push(piece);
      total += piece.length;
    };
    for (const block of model.blocks) {
      const value = text(block.text);
      if (block.type === "heading") {
        add(`${"#".repeat(Math.max(1, Math.min(6, Number(block.level) || 1)))} ${value}`);
      } else if (block.type === "list_item") {
        const indent = "  ".repeat(Math.max(1, Number(block.level) || 1) - 1);
        add(`${indent}${block.ordered ? "1." : "-"} ${value}`);
      } else if (block.type === "quote") {
        add(value.split("\n").map(line => `> ${line}`).join("\n"));
      } else if (block.type === "code") {
        add(`\`\`\`\n${value}\n\`\`\``);
      } else if (block.type === "table" || block.type === "sheet") {
        const rows = Array.isArray(block.rows) ? block.rows : [];
        const table = rows.map(row => row.map(cell => text(cell)).join("\t")).join("\n");
        if (block.type === "sheet") add(`Sheet: ${text(block.name)}\n${table}`);
        else if (table) add(table);
      } else if (block.type === "note") {
        add(`Notes: ${value}`);
      } else if (block.type === "image") {
        add(`[Image: ${text(block.alt) || "embedded image"}]`);
      } else if (value) {
        add(value);
      }
      if (total > limit * 2) break;
    }
    return pieces.join("\n\n").slice(0, limit);
  }

  function patchDocument(model, selection, replacement) {
    if (!model || !selection) return model;
    const blocks = (model.blocks || []).map(block => {
      if (block.id !== selection.block_id) return block;
      if (selection.kind === "cells") {
        const rows = (block.rows || []).map(row => row.slice());
        const range = selection.range || {};
        const startRow = Number(range.row_start) || 0;
        const startCol = Number(range.col_start) || 0;
        const lines = text(replacement).split("\n");
        lines.forEach((line, rowOffset) => {
          const rowIndex = startRow + rowOffset;
          while (rows.length <= rowIndex) rows.push([]);
          const cells = line.split("\t");
          cells.forEach((value, colOffset) => {
            const colIndex = startCol + colOffset;
            while (rows[rowIndex].length <= colIndex) rows[rowIndex].push("");
            rows[rowIndex][colIndex] = value;
          });
        });
        return { ...block, rows };
      }
      const current = text(block.text);
      let next = replacement;
      if (selection.kind === "text") {
        const start = Number(selection.start);
        const end = Number(selection.end);
        if (Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end <= current.length && start <= end) {
          next = current.slice(0, start) + replacement + current.slice(end);
        }
      }
      return { ...block, text: next, runs: null };
    });
    return { ...model, blocks };
  }

  function cleanSelection(selection) {
    if (!selection || typeof selection !== "object") return null;
    if (selection.kind === "mermaid") {
      const result = {
        kind: "mermaid", whole: Boolean(selection.whole),
        line_start: Number(selection.line_start) || 0,
        line_end: Number(selection.line_end) || 0,
        label: text(selection.label), element_kind: text(selection.element_kind),
        element_id: text(selection.element_id),
      };
      return result;
    }
    const result = { kind: selection.kind || "block", block_id: selection.block_id };
    if (selection.kind === "cells") {
      result.range = { ...(selection.range || {}) };
    } else if (selection.kind === "text") {
      result.text = text(selection.text);
      result.start = Number(selection.start) || 0;
      result.end = Number(selection.end) || 0;
    }
    return result;
  }

  function selectionSummary(selection) {
    if (!selection) return "Nothing marked";
    if (selection.kind === "mermaid") {
      if (selection.whole) return "Whole diagram";
      const label = text(selection.label).slice(0, 46);
      return `${selection.element_kind || "element"}${label ? ` · ${label}` : ""} · lines ${selection.line_start}-${selection.line_end}`;
    }
    if (selection.kind === "cells") {
      const range = selection.range || {};
      const start = `${columnName(range.col_start || 0)}${(Number(range.row_start) || 0) + 1}`;
      const end = `${columnName(range.col_end || 0)}${(Number(range.row_end) || 0) + 1}`;
      return `Cells ${start === end ? start : `${start}:${end}`}`;
    }
    const block = selection.block || {};
    const label = KIND_LABELS[block.type] || "Block";
    const snippet = selection.kind === "text"
      ? text(selection.text).replace(/\s+/g, " ").slice(0, 52)
      : blockSnippet(block);
    return `${label}${snippet ? ` · “${snippet}${snippet.length >= 52 ? "…" : ""}”` : ""}`;
  }

  function safeHref(value) {
    const href = text(value).trim();
    return /^(?:https?:\/\/|mailto:)/i.test(href) ? href : "";
  }

  function runsFragment(block) {
    const fragment = document.createDocumentFragment();
    const runs = Array.isArray(block.runs) && block.runs.length
      ? block.runs : [{ text: text(block.text) }];
    for (const run of runs) {
      if (!run || !run.text) continue;
      let node = document.createTextNode(text(run.text));
      if (run.code) {
        const code = document.createElement("code");
        code.append(node);
        node = code;
      }
      const href = safeHref(run.href);
      if (href) {
        const link = document.createElement("a");
        link.href = href;
        link.target = "_blank";
        link.rel = "noreferrer noopener";
        link.append(node);
        node = link;
      }
      if (run.strike) {
        const strike = document.createElement("s");
        strike.append(node);
        node = strike;
      }
      if (run.underline) {
        const underline = document.createElement("u");
        underline.append(node);
        node = underline;
      }
      if (run.italic) {
        const em = document.createElement("em");
        em.append(node);
        node = em;
      }
      if (run.bold) {
        const strong = document.createElement("strong");
        strong.append(node);
        node = strong;
      }
      fragment.append(node);
    }
    return fragment;
  }

  function blockContent(block) {
    const content = document.createElement("span");
    content.className = "doc-block-content";
    content.append(runsFragment(block));
    return content;
  }

  function blockAttributes(block, options) {
    const attrs = {
      class: "doc-block doc-block-body",
      "data-block-id": block.id,
      "data-block-type": block.type,
    };
    const editable = Boolean(options.editable) && EDITABLE_BLOCKS.has(block.type);
    if (editable) {
      attrs.tabIndex = 0;
      attrs.class += " doc-editable-block";
      attrs["aria-label"] = `Select ${KIND_LABELS[block.type] || "block"} to edit with AI`;
    }
    if (block.page) attrs["data-page"] = block.page;
    if (block.slide) attrs["data-slide"] = block.slide;
    return attrs;
  }

  /* Append row elements in bounded batches so a long table does not call
     append() hundreds of times while keeping the argument count safe. */
  function appendRows(parent, rows) {
    for (let index = 0; index < rows.length; index += 128) {
      parent.append(...rows.slice(index, index + 128));
    }
  }

  function tableWidth(rows, minimum = 0) {
    let widest = minimum;
    for (const row of rows) {
      const size = Array.isArray(row) ? row.length : (row && row.length) || 0;
      if (size > widest) widest = size;
    }
    return widest;
  }

  function renderTable(block, options) {
    const wrap = h("div", {
      class: "doc-table-wrap doc-selectable-table",
      "data-block-id": block.id,
      "data-block-type": block.type,
      tabIndex: options.editable ? 0 : null,
      "aria-label": options.editable ? "Table; select cells to edit with AI" : null,
    });
    const table = h("table", { class: "doc-table" });
    const rows = Array.isArray(block.rows) ? block.rows : [];
    if (!rows.length) {
      wrap.append(h("p", { class: "help", text: "This table is empty." }));
      return wrap;
    }
    const width = Math.min(50, tableWidth(rows));
    if (block.header_row) {
      const head = h("thead");
      const tr = h("tr");
      const cells = [];
      for (let col = 0; col < width; col += 1) {
        cells.push(h("th", {
          "data-row": "0", "data-col": String(col), class: options.editable ? "doc-cell" : null,
          text: text(rows[0][col]),
        }));
      }
      tr.append(...cells);
      head.append(tr);
      table.append(head);
    }
    const body = h("tbody");
    const start = block.header_row ? 1 : 0;
    const bodyRows = [];
    for (let row = start; row < rows.length; row += 1) {
      const tr = h("tr");
      const cells = [];
      for (let col = 0; col < width; col += 1) {
        cells.push(h("td", {
          "data-row": String(row), "data-col": String(col), class: options.editable ? "doc-cell" : null,
          text: text(rows[row][col]),
        }));
      }
      tr.append(...cells);
      bodyRows.push(tr);
    }
    appendRows(body, bodyRows);
    table.append(body);
    wrap.append(table);
    if (rows.length > 300) wrap.append(h("p", { class: "help", text: "Showing the first 300 rows." }));
    return wrap;
  }

  function renderSheet(block, options) {
    const rows = Array.isArray(block.rows) ? block.rows : [];
    const width = Math.min(50, tableWidth(rows, Math.max(Number(block.col_count) || 0, 1)));
    const wrap = h("div", {
      class: "doc-sheet-wrap",
      "data-block-id": block.id,
      "data-block-type": block.type,
      tabIndex: options.editable ? 0 : null,
      "aria-label": options.editable ? `Sheet ${block.name || ""}; select cells to edit with AI` : null,
    });
    const table = h("table", { class: "doc-sheet" });
    const head = h("thead");
    const header = h("tr");
    const columnHeaders = [h("th", { class: "doc-sheet-corner", text: "" })];
    for (let col = 0; col < width; col += 1) {
      columnHeaders.push(h("th", { class: "doc-sheet-col", text: columnName(col) }));
    }
    header.append(...columnHeaders);
    head.append(header);
    table.append(head);
    const body = h("tbody");
    const height = Math.max(rows.length, 1);
    const bodyRows = [];
    for (let row = 0; row < Math.min(height, 500); row += 1) {
      const tr = h("tr");
      const cells = [h("th", { class: "doc-sheet-row", text: String(row + 1) })];
      for (let col = 0; col < width; col += 1) {
        const value = rows[row] ? text(rows[row][col]) : "";
        cells.push(h("td", {
          "data-row": String(row), "data-col": String(col),
          class: options.editable ? "doc-cell doc-sheet-cell" : "doc-sheet-cell",
          text: value,
        }));
      }
      tr.append(...cells);
      bodyRows.push(tr);
    }
    appendRows(body, bodyRows);
    table.append(body);
    wrap.append(table);
    return wrap;
  }

  function renderBlock(block, options) {
    const type = block.type || "paragraph";
    if (type === "table") return renderTable(block, options);
    if (type === "sheet") return renderSheet(block, options);
    if (type === "image") {
      const attrs = blockAttributes(block, { editable: false });
      attrs.class = "doc-block doc-block-image";
      const figure = h("figure", attrs);
      if (block.src) {
        figure.append(h("img", { src: block.src, alt: text(block.alt) || "Embedded image", loading: "lazy" }));
      }
      if (block.alt) figure.append(h("figcaption", { text: block.alt }));
      return figure;
    }
    if (type === "heading") {
      const level = Math.max(1, Math.min(6, Number(block.level) || 1));
      const heading = h(`h${level}`, blockAttributes(block, options));
      heading.append(blockContent(block));
      return heading;
    }
    if (type === "quote") {
      const quote = h("blockquote", blockAttributes(block, options));
      quote.append(blockContent(block));
      return quote;
    }
    if (type === "list_item") {
      const item = h("div", blockAttributes(block, options));
      item.classList.add("doc-list-item");
      const level = Math.max(1, Math.min(9, Number(block.level) || 1));
      if (level > 1) item.classList.add(`doc-indent-${Math.min(level, 4)}`);
      item.append(h("span", { class: "doc-list-marker", text: block.ordered ? "1." : "•" }));
      item.append(blockContent(block));
      return item;
    }
    if (type === "code") {
      const wrapper = h("div", blockAttributes(block, options));
      wrapper.classList.add("doc-code-block");
      const pre = h("pre", { class: "doc-code" });
      pre.textContent = text(block.text);
      wrapper.append(pre);
      return wrapper;
    }
    if (type === "note") {
      const note = h("aside", blockAttributes(block, options));
      note.classList.add("doc-note");
      note.append(h("span", { class: "doc-note-label", text: "Speaker notes" }));
      note.append(blockContent(block));
      return note;
    }
    const paragraph = h("p", blockAttributes(block, options));
    paragraph.append(blockContent(block));
    return paragraph;
  }

  function orderedSheets(sheets, sheetOrder) {
    if (!Array.isArray(sheetOrder) || !sheetOrder.length) return sheets;
    const byId = new Map(sheets.map(sheet => [sheet.id, sheet]));
    const seen = new Set();
    const ordered = [];
    for (const id of sheetOrder) {
      const sheet = byId.get(id);
      if (sheet && !seen.has(sheet)) {
        seen.add(sheet);
        ordered.push(sheet);
      }
    }
    for (const sheet of sheets) {
      if (!seen.has(sheet)) ordered.push(sheet);
    }
    return ordered;
  }

  function renderDocument(model, options = {}) {
    const editable = options.editable !== undefined ? Boolean(options.editable) : Boolean(model && model.editable);
    const ctx = { editable };
    const root = h("article", { class: "doc-document" });
    const blocks = Array.isArray(model && model.blocks) ? model.blocks : [];
    const kind = model && model.kind;
    if (!blocks.length) {
      root.append(h("div", { class: "empty compact" },
        h("p", { class: "muted small", text: "This document has no previewable content." })));
      return root;
    }
    if (kind === "spreadsheet" || blocks.some(block => block.type === "sheet")) {
      const sheets = blocks.filter(block => block.type === "sheet");
      if (!sheets.length) {
        root.append(h("div", { class: "empty compact" },
          h("p", { class: "muted small", text: "This spreadsheet has no sheets." })));
        return root;
      }
      const displaySheets = orderedSheets(sheets, options.sheetOrder);
      const active = sheets.find(block => block.id === options.activeSheet) || sheets[0];
      const tabs = h("div", { class: "doc-sheet-tabs", role: "tablist", "aria-label": "Sheets" });
      for (const sheet of displaySheets) {
        tabs.append(h("button", {
          class: `doc-sheet-tab${sheet.id === active.id ? " active" : ""}`,
          type: "button", role: "tab", "aria-selected": String(sheet.id === active.id),
          "data-sheet-id": sheet.id, text: text(sheet.name) || "Sheet",
        }));
      }
      root.append(tabs, renderBlock(active, ctx));
      return root;
    }
    if (kind === "presentation" || blocks.some(block => block.slide)) {
      const groups = new Map();
      for (const block of blocks) {
        const slide = Number(block.slide) || 1;
        if (!groups.has(slide)) groups.set(slide, []);
        groups.get(slide).push(block);
      }
      const slides = [...groups.keys()].sort((a, b) => a - b);
      for (const slide of slides) {
        const section = h("section", { class: "doc-slide", "data-slide": String(slide) });
        section.append(h("div", { class: "doc-slide-number", text: `Slide ${slide}` }));
        for (const block of groups.get(slide)) section.append(renderBlock(block, ctx));
        root.append(section);
      }
      return root;
    }
    if (model.format === "pdf" || kind === "pdf" || blocks.some(block => block.page)) {
      const groups = new Map();
      for (const block of blocks) {
        const page = Number(block.page) || 1;
        if (!groups.has(page)) groups.set(page, []);
        groups.get(page).push(block);
      }
      const total = Math.max(Number(model.pages) || 0, ...groups.keys());
      for (let page = 1; page <= total; page += 1) {
        const section = h("section", { class: "doc-page", "data-page": String(page) });
        const pageBlocks = groups.get(page) || [];
        if (!pageBlocks.length) {
          section.append(h("p", { class: "doc-page-empty muted small",
            text: "This page has no extractable text." }));
        }
        for (const block of pageBlocks) section.append(renderBlock(block, ctx));
        section.append(h("div", { class: "doc-page-number", text: `Page ${page} of ${total}` }));
        root.append(section);
      }
      return root;
    }
    for (const block of blocks) root.append(renderBlock(block, ctx));
    return root;
  }

  function renderDiagram(source, options = {}) {
    const holder = h("div", { class: `diagram doc-mermaid-diagram${options.interactive ? " doc-mermaid-interactive" : ""}` });
    const svg = Studio.diagrams ? Studio.diagrams.render(source) : null;
    if (svg) {
      if (options.interactive && svg.querySelectorAll) {
        for (const element of svg.querySelectorAll("[data-diagram-kind]")) {
          element.setAttribute("tabindex", "0");
          element.setAttribute("role", "button");
          element.setAttribute("aria-label", `Select ${element.getAttribute("data-diagram-kind") || "diagram element"}: ${element.getAttribute("data-diagram-label") || ""}`);
        }
      }
      holder.append(svg);
      return holder;
    }
    const wrap = h("div", { class: "doc-mermaid-fallback" });
    wrap.append(h("p", { class: "help",
      text: source && source.trim()
        ? "The diagram has a syntax error or uses unsupported Mermaid syntax. The source is shown below so you can keep editing it."
        : "Start the diagram with a Mermaid declaration such as flowchart LR or sequenceDiagram." }));
    wrap.append(h("pre", { class: "doc-mermaid-source", text: text(source) }));
    return wrap;
  }

  function isCellElement(target) {
    return Boolean(target && target.closest && target.closest(".doc-cell"));
  }

  function cellFromTarget(target) {
    const cell = target && target.closest ? target.closest(".doc-cell") : null;
    if (!cell) return null;
    const block = cell.closest("[data-block-id]");
    const row = Number(cell.getAttribute("data-row"));
    const col = Number(cell.getAttribute("data-col"));
    if (!block || !Number.isFinite(row) || !Number.isFinite(col)) return null;
    return { blockId: block.getAttribute("data-block-id"), row, col, cell };
  }

  function selectionRangeText(model, selection) {
    const block = (model.blocks || []).find(item => item.id === selection.block_id);
    if (!block) return "";
    if (selection.kind === "cells") {
      const rows = block.rows || [];
      const range = selection.range || {};
      const lines = [];
      for (let row = range.row_start; row <= range.row_end; row += 1) {
        const cells = [];
        for (let col = range.col_start; col <= range.col_end; col += 1) {
          cells.push(rows[row] && rows[row][col] !== undefined ? rows[row][col] : "");
        }
        lines.push(cells.join("\t"));
      }
      return lines.join("\n");
    }
    return text(block.text);
  }

  function create(options) {
    const config = options || {};
    const state = {
      kind: config.kind || "document",
      model: config.model || null,
      source: text(config.source),
      name: text(config.name),
      editable: config.editable !== undefined
        ? Boolean(config.editable)
        : (stateEditable(config)),
      selection: null,
      instruction: "",
      phase: "idle",
      draft: null,
      liveText: "",
      error: "",
      status: "",
      activeSheet: "",
      sheetOrder: [],
      zoom: 1,
      outlineOpen: false,
      controller: null,
      token: 0,
      paintFrame: 0,
      dragCells: null,
    };

    function stateEditable(configValue) {
      if (configValue.kind === "mermaid") return true;
      return Boolean(configValue.model && configValue.model.editable);
    }

    const root = h("div", { class: `doc-viewer${config.compact ? " doc-viewer-compact" : ""}` });
    const toolbar = h("div", { class: "doc-toolbar" });
    const stage = h("div", { class: "doc-stage", tabIndex: -1 });
    const outlinePanel = h("nav", { class: "doc-outline hidden", "aria-label": "Document outline" });
    const editBar = h("div", { class: "doc-edit-bar hidden", role: "group", "aria-label": "Edit marked area with AI" });
    root.append(toolbar, outlinePanel, stage, editBar);

    const toolbarMeta = h("div", { class: "doc-toolbar-meta" });
    const toolbarActions = h("div", { class: "doc-toolbar-actions" });
    toolbar.append(toolbarMeta, toolbarActions);
    const zoomOut = Studio.ui ? Studio.ui.iconButton("zoom-out", "Zoom out", () => setZoom(-1), { small: true })
      : h("button", { type: "button", class: "icon-button small", onclick: () => setZoom(-1) }, icon("zoom-out", "small"));
    const zoomReset = h("button", {
      class: "doc-zoom-value", type: "button", title: "Reset zoom", "aria-label": "Reset zoom",
      onclick: () => setZoom(0),
    }, "100%");
    const zoomIn = Studio.ui ? Studio.ui.iconButton("zoom-in", "Zoom in", () => setZoom(1), { small: true })
      : h("button", { type: "button", class: "icon-button small", onclick: () => setZoom(1) }, icon("zoom-in", "small"));
    const outlineButton = Studio.ui ? Studio.ui.iconButton("list", "Document outline", toggleOutline, { small: true })
      : h("button", { type: "button", class: "icon-button small", onclick: toggleOutline }, icon("list", "small"));
    toolbarActions.append(zoomOut, zoomReset, zoomIn, outlineButton);

    const selectionChip = h("span", { class: "doc-selection-chip", text: "Nothing marked" });
    const clearSelection = Studio.ui ? Studio.ui.iconButton("x", "Clear selection", () => clearSelectionState(), { small: true })
      : h("button", { type: "button", class: "icon-button small", onclick: () => clearSelectionState() }, icon("x", "small"));
    const instructionInput = h("textarea", {
      class: "doc-instruction", rows: 2, "aria-label": "Describe the change to the marked area",
      placeholder: "Mark an area above, then describe the change…",
    });
    const wholeButton = h("button", { class: "button small ghost doc-edit-whole hidden", type: "button" }, "Whole diagram");
    const sendButton = h("button", { class: "button small primary doc-edit-send", type: "button" }, "Edit with AI");
    const stopButton = h("button", { class: "button small ghost doc-edit-stop hidden", type: "button" }, "Stop");
    const acceptButton = h("button", { class: "button small primary doc-edit-accept hidden", type: "button" }, "Accept");
    const discardButton = h("button", { class: "button small doc-edit-discard hidden", type: "button" }, "Discard");
    const statusLine = h("span", { class: "doc-edit-status muted small", role: "status", "aria-live": "polite" });
    const editControls = h("div", { class: "doc-edit-controls" },
      selectionChip, clearSelection,
      h("div", { class: "doc-edit-row" },
        instructionInput,
        h("div", { class: "doc-edit-buttons" }, wholeButton, sendButton, stopButton, acceptButton, discardButton)));
    editBar.append(editControls, statusLine);

    instructionInput.addEventListener("input", () => {
      state.instruction = instructionInput.value;
      updateControls();
    });
    instructionInput.addEventListener("keydown", event => {
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        startEdit();
      }
    });
    wholeButton.addEventListener("click", () => {
      if (state.kind !== "mermaid") return;
      state.selection = { kind: "mermaid", whole: true };
      state.error = "";
      applySelectionHighlight();
      updateControls();
      instructionInput.focus();
    });
    sendButton.addEventListener("click", startEdit);
    stopButton.addEventListener("click", stopEdit);
    acceptButton.addEventListener("click", acceptDraft);
    discardButton.addEventListener("click", discardDraft);
    clearSelection.addEventListener("click", clearSelectionState);
    stage.addEventListener("mouseup", onStageMouseUp);
    stage.addEventListener("mousedown", onStageMouseDown);
    stage.addEventListener("click", onStageClick);
    stage.addEventListener("keydown", onStageKeyDown);

    function setZoom(direction) {
      if (direction === 0) {
        state.zoom = 1;
      } else {
        let index = ZOOMS.findIndex(value => Math.abs(value - state.zoom) < 0.001);
        if (index < 0) index = ZOOMS.indexOf(1);
        index = Math.max(0, Math.min(ZOOMS.length - 1, index + direction));
        state.zoom = ZOOMS[index];
      }
      root.style.setProperty("--doc-zoom", String(state.zoom));
      zoomReset.textContent = `${Math.round(state.zoom * 100)}%`;
    }

    function toggleOutline() {
      state.outlineOpen = !state.outlineOpen;
      outlinePanel.classList.toggle("hidden", !state.outlineOpen);
      outlineButton.setAttribute("aria-pressed", String(state.outlineOpen));
    }

    function paintToolbar() {
      toolbarMeta.replaceChildren();
      const meta = state.kind === "mermaid"
        ? { format: "mermaid", label: "Mermaid", pages: 0, slides: 0, sheets: 0 }
        : (state.model || {});
      const format = state.kind === "mermaid" ? "mermaid" : text(meta.format);
      toolbarMeta.append(h("span", { class: "doc-format-badge", text: formatLabel(format) }));
      const name = state.name || text(meta.filename) || "Document";
      toolbarMeta.append(h("strong", { class: "doc-title truncate", text: name }));
      const details = [];
      if (state.model && state.model.kind === "spreadsheet") {
        const count = (state.model.blocks || []).filter(block => block.type === "sheet").length;
        details.push(`${count} sheet${count === 1 ? "" : "s"}`);
      } else if (state.model && state.model.kind === "presentation") {
        details.push(`${Number(state.model.slide_count) || 0} slides`);
      } else if (state.model && state.model.pages) {
        details.push(`${Number(state.model.pages)} pages`);
      }
      if (state.model && state.model.truncated) details.push("preview truncated");
      if (!state.editable) details.push("read-only");
      if (details.length) toolbarMeta.append(h("span", { class: "muted tiny", text: details.join(" · ") }));
      const hasOutline = state.model && Array.isArray(state.model.outline) && state.model.outline.length;
      outlineButton.classList.toggle("hidden", !hasOutline);
      if (!hasOutline) state.outlineOpen = false;
      outlinePanel.classList.toggle("hidden", !state.outlineOpen);
    }

    function paintOutline() {
      outlinePanel.replaceChildren();
      if (!state.model || !Array.isArray(state.model.outline)) return;
      outlinePanel.append(h("div", { class: "doc-outline-title", text: "Outline" }));
      for (const item of state.model.outline) {
        outlinePanel.append(h("button", {
          class: `doc-outline-item doc-outline-level-${Math.min(4, Number(item.level) || 1)}`,
          type: "button", text: text(item.text) || item.id,
          onclick: () => {
            const target = stage.querySelector(`[data-block-id="${item.id}"]`);
            if (target) {
              target.scrollIntoView({ block: "center", behavior: "smooth" });
              if (state.editable) selectBlock(item.id);
            }
          },
        }));
      }
    }

    function displayDocument() {
      if (state.kind !== "document") return null;
      if (state.draft && state.draft.document) return state.draft.document;
      if (state.phase === "streaming" && state.selection && state.liveText) {
        return patchDocument(state.model, state.selection, state.liveText);
      }
      return state.model;
    }

    function displaySource() {
      if (state.kind !== "mermaid") return "";
      if (state.draft && state.draft.source !== undefined) return text(state.draft.source);
      if (state.phase === "streaming" && state.liveText) return state.liveText;
      return state.source;
    }

    function liveTextFor() {
      if (state.phase === "streaming" && state.selection) {
        if (state.kind === "mermaid") return state.liveText;
        return state.liveText;
      }
      return "";
    }

    function applySelectionHighlight() {
      for (const element of stage.querySelectorAll(".doc-block.selected, .doc-cell.selected-cell, .diagram-selected, .doc-mermaid-diagram.selected-whole")) {
        element.classList.remove("selected", "selected-cell", "diagram-selected", "selected-whole");
      }
      const selection = state.selection;
      if (!selection || state.phase === "draft") return;
      if (state.kind === "mermaid") {
        const diagram = stage.querySelector(".doc-mermaid-diagram");
        if (!diagram) return;
        if (selection.whole) {
          diagram.classList.add("selected-whole");
          return;
        }
        for (const element of diagram.querySelectorAll("[data-diagram-kind]")) {
          const line = Number(element.getAttribute("data-diagram-line"));
          if (!line) continue;
          const end = Number(element.getAttribute("data-diagram-line-end")) || line;
          const id = element.getAttribute("data-diagram-id");
          if ((id && selection.element_id && id === selection.element_id)
              || (line >= selection.line_start && line <= selection.line_end)) {
            element.classList.add("diagram-selected");
          }
        }
        return;
      }
      if (selection.kind === "cells") {
        const block = stage.querySelector(`[data-block-id="${selection.block_id}"]`);
        if (!block) return;
        const range = selection.range || {};
        for (const cell of block.querySelectorAll(".doc-cell")) {
          const row = Number(cell.getAttribute("data-row"));
          const col = Number(cell.getAttribute("data-col"));
          if (row >= range.row_start && row <= range.row_end
              && col >= range.col_start && col <= range.col_end) {
            cell.classList.add("selected-cell");
          }
        }
        return;
      }
      const target = stage.querySelector(`[data-block-id="${selection.block_id}"]`);
      if (target) target.classList.add("selected");
    }

    function paintStage() {
      const scroll = stage.scrollTop;
      stage.replaceChildren();
      if (state.kind === "mermaid") {
        const source = displaySource();
        const status = h("div", { class: "doc-mermaid-status" });
        const diagram = renderDiagram(source, { interactive: state.editable && state.phase === "idle" });
        stage.append(diagram);
        if (state.kind === "mermaid" && (state.phase === "streaming" || state.phase === "draft")) {
          status.classList.add("visible");
          status.textContent = state.phase === "streaming"
            ? "Rendering live preview…" : "Preview ready — accept or discard the change.";
          stage.append(status);
        }
        if (state.phase === "streaming" && !Studio.diagrams.render(source)) {
          stage.append(h("pre", { class: "doc-mermaid-stream", text: source }));
        }
        applySelectionHighlight();
        stage.scrollTop = scroll;
        return;
      }
      const model = displayDocument();
      state.sheetOrder ||= [];
      const rendered = renderDocument(model, {
        editable: state.editable && state.phase === "idle",
        activeSheet: state.activeSheet,
        sheetOrder: state.sheetOrder,
      });
      stage.append(rendered);
      const tablist = stage.querySelector(".doc-sheet-tabs");
      if (tablist && Studio.sortable) {
        Studio.sortable.attach(tablist, {
          key: item => item.getAttribute("data-sheet-id") || "",
          onReorder(newItems) {
            state.sheetOrder = newItems
              .map(item => item.getAttribute("data-sheet-id") || "")
              .filter(Boolean);
          },
        });
      }
      applySelectionHighlight();
      stage.scrollTop = scroll;
      const tabs = stage.querySelectorAll(".doc-sheet-tab");
      for (const tab of tabs) {
        tab.addEventListener("click", () => {
          state.activeSheet = tab.getAttribute("data-sheet-id") || "";
          state.selection = null;
          state.error = "";
          paintStage();
          updateControls();
        });
      }
    }

    function selectionLabel() {
      return selectionSummary(state.selection);
    }

    function updateControls() {
      const editable = state.editable;
      editBar.classList.toggle("hidden", !editable);
      selectionChip.textContent = selectionLabel();
      clearSelection.disabled = !state.selection;
      const streaming = state.phase === "streaming";
      const draft = state.phase === "draft";
      const applying = state.phase === "applying";
      instructionInput.disabled = !editable || streaming || draft || applying;
      instructionInput.placeholder = state.selection
        ? `Describe the change to ${selectionLabel().toLowerCase()}…`
        : "Mark an area above, then describe the change…";
      sendButton.disabled = !editable || !state.selection || !state.instruction.trim() || streaming || draft || applying;
      sendButton.classList.toggle("hidden", streaming || draft || applying);
      wholeButton.classList.toggle("hidden", !(editable && state.kind === "mermaid"
        && state.phase === "idle" && !(state.selection && state.selection.whole)));
      stopButton.classList.toggle("hidden", !streaming);
      acceptButton.classList.toggle("hidden", !draft);
      discardButton.classList.toggle("hidden", !draft);
      acceptButton.disabled = applying;
      statusLine.textContent = applying ? "Saving…" : (state.error || state.status || "");
      statusLine.classList.toggle("error", Boolean(state.error));
      root.classList.toggle("doc-streaming", streaming);
    }

    function schedulePaint() {
      if (state.paintFrame) return;
      state.paintFrame = requestAnimationFrame(() => {
        state.paintFrame = 0;
        paintStage();
        updateControls();
      });
    }

    function paintAll() {
      toolbar.style.setProperty("--doc-zoom", String(state.zoom));
      paintToolbar();
      paintOutline();
      paintStage();
      updateControls();
    }

    function selectBlock(blockId) {
      const block = (state.model && state.model.blocks || []).find(item => item.id === blockId);
      if (!block || !EDITABLE_BLOCKS.has(block.type)) return;
      state.selection = { kind: "block", block_id: blockId, block };
      state.error = "";
      applySelectionHighlight();
      updateControls();
    }

    function selectCells(blockId, start, end) {
      const block = (state.model.blocks || []).find(item => item.id === blockId);
      if (!block) return;
      const range = {
        row_start: Math.min(start.row, end.row), row_end: Math.max(start.row, end.row),
        col_start: Math.min(start.col, end.col), col_end: Math.max(start.col, end.col),
      };
      state.selection = { kind: "cells", block_id: blockId, range, block };
      state.error = "";
      applySelectionHighlight();
      updateControls();
    }

    function clearSelectionState() {
      state.selection = null;
      state.error = "";
      state.status = "";
      applySelectionHighlight();
      updateControls();
    }

    function onStageMouseDown(event) {
      if (!state.editable || state.phase !== "idle" || state.kind !== "document") return;
      const info = cellFromTarget(event.target);
      if (info) {
        state.dragCells = info;
        event.preventDefault();
      }
    }

    function onStageMouseUp(event) {
      if (!state.editable || state.phase !== "idle") return;
      if (state.kind === "document") {
        const end = cellFromTarget(event.target);
        if (state.dragCells && end && end.blockId === state.dragCells.blockId) {
          const start = state.dragCells;
          state.dragCells = null;
          selectCells(start.blockId, start, end);
          const selection = window.getSelection ? window.getSelection() : null;
          if (selection && selection.removeAllRanges) selection.removeAllRanges();
          return;
        }
        state.dragCells = null;
      }
      const target = event.target;
      const blockElement = target && target.closest ? target.closest("[data-block-id]") : null;
      if (!blockElement) return;
      const blockId = blockElement.getAttribute("data-block-id");
      if (blockElement.hasAttribute("data-cell") || blockElement.classList.contains("doc-cell")) return;
      const block = (state.model && state.model.blocks || []).find(item => item.id === blockId);
      if (!block || !EDITABLE_BLOCKS.has(block.type)) return;
      const selection = window.getSelection ? window.getSelection() : null;
      if (selection && typeof selection.toString === "function" && selection.toString().trim()
          && selection.rangeCount) {
        const range = selection.getRangeAt(0);
        if (blockElement.contains(range.startContainer) && blockElement.contains(range.endContainer)) {
          const content = blockElement.querySelector(".doc-block-content") || blockElement;
          const preRange = document.createRange();
          preRange.selectNodeContents(content);
          preRange.setEnd(range.startContainer, range.startOffset);
          const startOffset = preRange.toString().length;
          const selected = selection.toString();
          state.selection = {
            kind: "text", block_id: blockId, block,
            text: selected, start: startOffset, end: startOffset + selected.length,
          };
          state.error = "";
          applySelectionHighlight();
          updateControls();
          return;
        }
      }
      selectBlock(blockId);
    }

    function selectMermaidElement(element) {
      if (!state.editable) return false;
      if (element) {
        const lineStart = Number(element.getAttribute("data-diagram-line"));
        const lineEnd = Number(element.getAttribute("data-diagram-line-end")) || lineStart;
        if (lineStart > 0) {
          const lines = displaySource().split("\n");
          state.selection = {
            kind: "mermaid", whole: false,
            line_start: lineStart, line_end: Math.max(lineStart, lineEnd),
            element_id: element.getAttribute("data-diagram-id") || "",
            element_kind: element.getAttribute("data-diagram-kind") || "element",
            label: element.getAttribute("data-diagram-label") || "",
            text: lines.slice(lineStart - 1, Math.max(lineStart, lineEnd)).join("\n").slice(0, 6000),
          };
          state.error = "";
          applySelectionHighlight();
          updateControls();
          return true;
        }
      }
      return false;
    }

    function onStageClick(event) {
      if (state.phase !== "idle") return;
      if (state.kind === "mermaid") {
        if (!state.editable) return;
        const target = event.target;
        const element = target && target.closest ? target.closest("[data-diagram-kind]") : null;
        if (selectMermaidElement(element)) return;
        state.selection = { kind: "mermaid", whole: true };
        state.error = "";
        applySelectionHighlight();
        updateControls();
      }
    }

    function moveCellSelection(deltaRow, deltaCol, extend) {
      if (!state.selection || state.selection.kind !== "cells") return false;
      const range = { ...state.selection.range };
      if (extend) {
        range.row_end = Math.max(0, range.row_end + deltaRow);
        range.col_end = Math.max(0, range.col_end + deltaCol);
      } else {
        const row = Math.max(0, range.row_start + deltaRow);
        const col = Math.max(0, range.col_start + deltaCol);
        range.row_start = range.row_end = row;
        range.col_start = range.col_end = col;
      }
      state.selection = { ...state.selection, range };
      applySelectionHighlight();
      updateControls();
      return true;
    }

    function onStageKeyDown(event) {
      if (event.key === "Escape" && state.selection) {
        event.preventDefault();
        clearSelectionState();
        return;
      }
      if (!state.editable || state.phase !== "idle") return;
      if (state.kind === "mermaid") {
        if ((event.key === "Enter" || event.key === " ") && event.target
            && event.target.closest) {
          const element = event.target.closest("[data-diagram-kind]");
          if (element && selectMermaidElement(element)) {
            event.preventDefault();
            return;
          }
        }
        return;
      }
      if (state.kind !== "document") return;
      const blockElement = event.target && event.target.closest
        ? event.target.closest("[data-block-id]") : null;
      const block = blockElement
        ? (state.model && state.model.blocks || []).find(item => item.id === blockElement.getAttribute("data-block-id"))
        : null;
      if (block && (block.type === "table" || block.type === "sheet")
          && ["Enter", " ", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) {
        event.preventDefault();
        if (!state.selection || state.selection.block_id !== block.id) {
          selectCells(block.id, { row: 0, col: 0 }, { row: 0, col: 0 });
        } else {
          const deltaRow = event.key === "ArrowUp" ? -1 : event.key === "ArrowDown" ? 1 : 0;
          const deltaCol = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
          moveCellSelection(deltaRow, deltaCol, event.shiftKey);
        }
        return;
      }
      if (state.selection && state.selection.kind === "cells"
          && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].indexOf(event.key) >= 0) {
        event.preventDefault();
        const deltaRow = event.key === "ArrowUp" ? -1 : event.key === "ArrowDown" ? 1 : 0;
        const deltaCol = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
        moveCellSelection(deltaRow, deltaCol, event.shiftKey);
        return;
      }
      if ((event.key === "Enter" || event.key === " ") && blockElement) {
        event.preventDefault();
        selectBlock(blockElement.getAttribute("data-block-id"));
      }
    }

    function requestFor(selection, instruction) {
      if (typeof config.request !== "function") {
        throw new Error("Editing is not connected for this viewer.");
      }
      const result = config.request(selection, instruction);
      if (!result || !result.url) throw new Error("Editing is not connected for this viewer.");
      return result;
    }

    async function startEdit() {
      if (!state.selection || !state.instruction.trim() || state.phase !== "idle") return;
      let request;
      try {
        request = requestFor(state.selection, state.instruction.trim());
      } catch (error) {
        state.error = error.message;
        updateControls();
        return;
      }
      const token = ++state.token;
      const controller = new AbortController();
      state.controller = controller;
      state.phase = "streaming";
      state.liveText = "";
      state.draft = null;
      state.error = "";
      state.status = "Starting the edit…";
      state.draftSelection = state.selection;
      updateControls();
      paintStage();
      let terminal = false;
      try {
        const outcome = await Studio.stream(request.url, request.body, {
          signal: controller.signal,
          onEvent: event => {
            if (token !== state.token || !event) return;
            if (event.type === "start") {
              state.status = `Editing with ${event.model_name || "the model"}…`;
            } else if (event.type === "delta") {
              state.liveText += text(event.text);
              state.status = "Updating live preview…";
              if (state.kind === "document" || state.kind === "mermaid") schedulePaint();
            } else if (event.type === "status") {
              state.status = text(event.message) || state.status;
            } else if (event.type === "done") {
              terminal = true;
              state.phase = "draft";
              state.draft = event;
              state.liveText = "";
              state.status = event.summary ? `${event.summary}. Accept or discard the change.`
                : "Preview ready — accept or discard the change.";
              paintStage();
              updateControls();
            } else if (event.type === "error") {
              terminal = true;
              state.phase = "idle";
              state.liveText = "";
              state.error = text(event.error) || "The edit failed.";
              state.status = "";
              paintStage();
              updateControls();
            }
          },
        });
        if (token !== state.token) return;
        if (!terminal && !controller.signal.aborted) {
          state.phase = "idle";
          state.liveText = "";
          state.error = "The edit stream ended before it finished. Try again or choose another model.";
          paintStage();
          updateControls();
        } else if (!terminal && controller.signal.aborted) {
          state.phase = "idle";
          state.liveText = "";
          state.status = "Edit cancelled.";
          paintStage();
          updateControls();
        } else if (outcome && outcome.terminal === false && !terminal) {
          state.phase = "idle";
          state.liveText = "";
          state.error = "The edit stream ended before it finished.";
          paintStage();
          updateControls();
        }
      } catch (error) {
        if (token !== state.token) return;
        if (error.name === "AbortError") {
          state.phase = "idle";
          state.liveText = "";
          state.status = "Edit cancelled.";
        } else {
          state.phase = "idle";
          state.liveText = "";
          state.error = error.message || "The edit failed.";
        }
        paintStage();
        updateControls();
      } finally {
        if (state.controller === controller) state.controller = null;
      }
    }

    function stopEdit() {
      state.token += 1;
      if (state.controller) state.controller.abort();
      state.controller = null;
      state.phase = "idle";
      state.liveText = "";
      state.status = "Edit cancelled.";
      paintStage();
      updateControls();
    }

    function discardDraft() {
      state.token += 1;
      state.phase = "idle";
      state.draft = null;
      state.liveText = "";
      state.error = "";
      state.status = "Change discarded.";
      paintStage();
      updateControls();
    }

    async function acceptDraft() {
      if (!state.draft || state.phase !== "draft") return;
      const draft = state.draft;
      state.phase = "applying";
      state.error = "";
      updateControls();
      try {
        if (typeof config.onApply === "function") await config.onApply(draft);
        if (state.kind === "mermaid") {
          state.source = draft.source !== undefined ? text(draft.source) : state.source;
        } else if (draft.document) {
          state.model = draft.document;
        }
        state.phase = "idle";
        state.draft = null;
        state.liveText = "";
        state.selection = null;
        state.instruction = "";
        instructionInput.value = "";
        state.status = "Change applied.";
        paintAll();
      } catch (error) {
        state.phase = "draft";
        state.error = error.message || "The change could not be applied.";
        updateControls();
      }
    }

    function update(next) {
      if (!next) return;
      state.token += 1;
      if (state.controller) state.controller.abort();
      state.controller = null;
      if (next.kind) state.kind = next.kind;
      if (next.model !== undefined) {
        if (next.model !== state.model) {
          state.activeSheet = "";
          state.sheetOrder = [];
        }
        state.model = next.model;
      }
      if (next.source !== undefined) { state.source = text(next.source); state.liveText = ""; }
      if (next.name !== undefined) state.name = text(next.name);
      if (next.editable !== undefined) state.editable = Boolean(next.editable);
      if (state.phase !== "idle") {
        state.phase = "idle";
        state.draft = null;
        state.liveText = "";
        state.selection = null;
      }
      state.error = "";
      state.status = "";
      paintAll();
    }

    paintAll();
    return { element: root, update };
  }

  Studio.documents = {
    create,
    render: renderDocument,
    renderDiagram,
    plainText,
    patchDocument,
    cleanSelection,
    selectionSummary,
    formatLabel,
    columnName,
  };
})();
