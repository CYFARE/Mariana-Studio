"use strict";

/* Studio.diagrams: a dependency-free preview for the common Mermaid diagram
   types.  Flowcharts, sequence diagrams and pie charts are parsed and drawn as
   SVG locally; unsupported syntax is left as a code block instead of failing.
   Parsing and layout are pure so they can be tested outside a browser. */
(function () {
  const Studio = window.Studio;
  const SVG_NS = "http://www.w3.org/2000/svg";
  let markerSeq = 0;

  function text(value) {
    return String(value === undefined || value === null ? "" : value);
  }

  function cleanLabel(value) {
    let label = text(value).trim();
    if ((label.startsWith('"') && label.endsWith('"')) || (label.startsWith("'") && label.endsWith("'"))) {
      label = label.slice(1, -1);
    }
    return label.replace(/<br\s*\/?>/gi, "\n").replace(/<[^>]*>/g, "").trim();
  }

  /* -- flowchart ------------------------------------------------------------ */

  const NODE_PATTERNS = [
    [/^\(\((.*)\)\)$/, "circle"],
    [/^\[\[(.*)\]\]$/, "rect"],
    [/^\[\((.*)\)\]$/, "rect"],
    [/^\((.*)\)$/, "round"],
    [/^\{(.*)\}$/, "diamond"],
    [/^>(.*)\]$/, "rect"],
    [/^\[(.*)\]$/, "rect"],
  ];

  function parseNodeToken(source, model, line = 0, subgraph = "") {
    const match = /^\s*([A-Za-z0-9_][\w-]*)\s*(.*)$/.exec(text(source));
    if (!match) return null;
    const id = match[1];
    let label = id;
    let shape = "rect";
    const rest = match[2].trim();
    if (rest) {
      for (const [pattern, kind] of NODE_PATTERNS) {
        const shapeMatch = pattern.exec(rest);
        if (shapeMatch) { label = cleanLabel(shapeMatch[1]); shape = kind; break; }
      }
    }
    if (!model.nodes.has(id)) {
      model.nodes.set(id, { id, label, shape, line, line_end: line,
        subgraph: subgraph || "" });
    } else if (label !== id) {
      const node = model.nodes.get(id);
      node.label = label;
      node.shape = shape;
      if (line) { node.line = node.line || line; node.line_end = line; }
    }
    if (subgraph && model.nodes.has(id)) {
      const node = model.nodes.get(id);
      if (!node.subgraph) node.subgraph = subgraph;
    }
    return id;
  }

  const EDGE_SPLIT = /\s*(-->|---|==>|===|-\.->|--x|--o|--\s*[^>|]+?\s*-->)\s*(?:\|([^|]*)\|)?\s*/g;

  function splitEdges(line) {
    const pieces = [];
    let last = 0;
    let match;
    EDGE_SPLIT.lastIndex = 0;
    while ((match = EDGE_SPLIT.exec(line))) {
      pieces.push({ text: line.slice(last, match.index), arrow: null, label: "" });
      let arrow = match[1];
      let label = match[2] || "";
      if (arrow.startsWith("--") && arrow.endsWith("-->") && arrow !== "-->") {
        label = label || arrow.slice(2, arrow.lastIndexOf("-->")).trim();
        arrow = "-->";
      }
      pieces.push({ text: "", arrow, label, target: line.slice(EDGE_SPLIT.lastIndex) });
      last = EDGE_SPLIT.lastIndex;
    }
    if (!pieces.length) return [{ text: line, arrow: null, label: "" }];
    const result = [{ text: pieces[0].text, arrow: null, label: "" }];
    for (let index = 1; index < pieces.length; index += 2) {
      const after = pieces[index];
      const next = pieces[index + 1] || { text: after.target || "" };
      const arrowIndex = next.text.indexOf("|");
      let target = next.text;
      let label = after.label;
      if (arrowIndex > 0) {
        const close = next.text.indexOf("|", arrowIndex + 1);
        if (close > arrowIndex) {
          label = label || next.text.slice(arrowIndex + 1, close);
          target = next.text.slice(close + 1);
        }
      }
      result.push({ text: target, arrow: after.arrow, label });
    }
    return result;
  }

  function parseFlowchart(source) {
    const rawLines = text(source).replace(/\r\n?/g, "\n").split("\n");
    let headerIndex = -1;
    let header = null;
    for (let index = 0; index < rawLines.length; index += 1) {
      const line = rawLines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      header = /^(?:graph|flowchart)\s+(TD|TB|BT|LR|RL)\b/i.exec(line);
      headerIndex = index;
      break;
    }
    if (headerIndex < 0) return null;
    const rawDirection = header ? header[1].toUpperCase() : "TD";
    const model = {
      type: "flowchart",
      direction: rawDirection === "TB" ? "TD" : rawDirection,
      nodes: new Map(),
      edges: [],
      subgraphs: [],
    };
    const stack = [];
    const groupMembers = new Map();
    for (let index = headerIndex + 1; index < rawLines.length; index += 1) {
      const lineNo = index + 1;
      const line = rawLines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      if (/^subgraph\b/i.test(line)) {
        const match = /^subgraph\s+([A-Za-z0-9_][\w-]*)?\s*(?:\[([^\]]*)\]|\(([^)]*)\))?\s*(.*)$/i.exec(line);
        const id = (match && (match[1] || match[2] || match[3] || match[4]))
          || `subgraph-${model.subgraphs.length + 1}`;
        const labelMatch = /^subgraph\s+(?:[A-Za-z0-9_][\w-]*\s*)?(?:\[([^\]]*)\]|\(([^)]*)\))?\s*(.*)$/i.exec(line);
        const label = cleanLabel((labelMatch && (labelMatch[1] || labelMatch[2] || labelMatch[3])) || id);
        const group = { id, label, line: lineNo, line_end: lineNo, nodeIds: [] };
        model.subgraphs.push(group);
        groupMembers.set(group, new Set());
        stack.push(group);
        continue;
      }
      if (/^end$/i.test(line)) {
        const group = stack.pop();
        if (group) group.line_end = lineNo;
        continue;
      }
      if (/^(?:classDef|class\b|style\b|linkStyle\b|click\b|direction\b)/i.test(line)) continue;
      const pieces = splitEdges(line);
      const current = stack.length ? stack[stack.length - 1] : null;
      const members = current ? groupMembers.get(current) : null;
      let previous = parseNodeToken(pieces[0].text, model, lineNo, current && current.id);
      if (previous && members && !members.has(previous)) {
        members.add(previous);
        current.nodeIds.push(previous);
      }
      for (let index2 = 1; index2 < pieces.length; index2 += 1) {
        const piece = pieces[index2];
        const next = parseNodeToken(piece.text, model, lineNo, current && current.id);
        if (next && members && !members.has(next)) {
          members.add(next);
          current.nodeIds.push(next);
        }
        if (previous && next) {
          model.edges.push({
            from: previous, to: next, label: cleanLabel(piece.label),
            arrow: piece.arrow || "-->", line: lineNo,
          });
        }
        previous = next;
      }
    }
    for (const group of stack) group.line_end = rawLines.length;
    return model.nodes.size ? model : null;
  }

  function labelLines(node) {
    return text(node.label || node.id).split("\n").filter((line, index, list) => line || list.length === 1);
  }

  function nodeSize(node) {
    const lines = labelLines(node);
    const longest = Math.max(...lines.map(line => line.length), node.id.length);
    return {
      width: node.fixedWidth || Math.max(64, Math.min(240, longest * 7.2 + 28)),
      height: node.fixedHeight || Math.max(36, 18 + lines.length * 16),
      lines,
    };
  }

  function layoutFlowchart(model) {
    const direction = model.direction || "TD";
    const vertical = direction === "TD" || direction === "BT";
    const nodes = [...model.nodes.values()].map(node => ({ ...node, ...nodeSize(node), rank: 0 }));
    const byId = new Map(nodes.map(node => [node.id, node]));
    const outgoing = new Map();
    const incoming = new Map();
    for (const edge of model.edges) {
      if (!outgoing.has(edge.from)) outgoing.set(edge.from, []);
      outgoing.get(edge.from).push(edge.to);
      incoming.set(edge.to, (incoming.get(edge.to) || 0) + 1);
    }
    const roots = nodes.filter(node => !incoming.get(node.id));
    const queue = (roots.length ? roots : nodes.slice(0, 1)).map(node => [node, 0]);
    const seen = new Set();
    let head = 0;
    while (head < queue.length) {
      const [node, level] = queue[head];
      head += 1;
      if (seen.has(node.id)) continue;
      seen.add(node.id);
      node.rank = level;
      for (const id of outgoing.get(node.id) || []) {
        const child = byId.get(id);
        if (child && !seen.has(id)) queue.push([child, level + 1]);
      }
    }
    /* Longest-path relaxation gives joins a stable rank; the guard keeps a
       cycle from looping forever. */
    let changed = true;
    let guard = 0;
    while (changed && guard < nodes.length * 2) {
      changed = false;
      guard += 1;
      for (const edge of model.edges) {
        const from = byId.get(edge.from);
        const to = byId.get(edge.to);
        if (!from || !to || from === to) continue;
        if (to.rank <= from.rank && to.rank < nodes.length) {
          to.rank = from.rank + 1;
          changed = true;
        }
      }
    }
    const ranks = new Map();
    for (const node of nodes) {
      if (!ranks.has(node.rank)) ranks.set(node.rank, []);
      ranks.get(node.rank).push(node);
    }
    const rankKeys = [...ranks.keys()].sort((left, right) => left - right);
    const margin = 24;
    const gapMain = vertical ? 62 : 78;
    const gapCross = vertical ? 54 : 46;
    let cursor = margin;
    let crossMax = 0;
    if (vertical) {
      for (const rank of rankKeys) {
        const row = ranks.get(rank);
        const rowHeight = Math.max(...row.map(node => node.height));
        const rowWidth = row.reduce((sum, node) => sum + node.width, 0) + gapCross * (row.length - 1);
        crossMax = Math.max(crossMax, rowWidth);
        for (const node of row) node.rankY = cursor + (rowHeight - node.height) / 2;
        cursor += rowHeight + gapMain;
      }
      for (const rank of rankKeys) {
        const row = ranks.get(rank);
        const rowWidth = row.reduce((sum, node) => sum + node.width, 0) + gapCross * (row.length - 1);
        let x = margin + (crossMax - rowWidth) / 2;
        for (const node of row) {
          node.x = x;
          node.y = direction === "BT" ? cursor - (node.rankY + node.height) : node.rankY;
          x += node.width + gapCross;
        }
      }
    } else {
      for (const rank of rankKeys) {
        const column = ranks.get(rank);
        const columnWidth = Math.max(...column.map(node => node.width));
        const columnHeight = column.reduce((sum, node) => sum + node.height, 0) + gapCross * (column.length - 1);
        crossMax = Math.max(crossMax, columnHeight);
        for (const node of column) node.rankX = cursor + (columnWidth - node.width) / 2;
        cursor += columnWidth + gapMain;
      }
      for (const rank of rankKeys) {
        const column = ranks.get(rank);
        const columnHeight = column.reduce((sum, node) => sum + node.height, 0) + gapCross * (column.length - 1);
        let y = margin + (crossMax - columnHeight) / 2;
        for (const node of column) {
          node.x = direction === "RL" ? cursor - (node.rankX + node.width) : node.rankX;
          node.y = y;
          y += node.height + gapCross;
        }
      }
    }
    const width = Math.max(...nodes.map(node => node.x + node.width)) + margin;
    const height = Math.max(...nodes.map(node => node.y + node.height)) + margin;
    return { ...model, nodes, byId, width, height, vertical, direction };
  }

  function edgeGeometry(layout, edge) {
    const from = layout.byId.get(edge.from);
    const to = layout.byId.get(edge.to);
    if (!from || !to) return null;
    if (from === to) {
      const x = from.x + from.width;
      const y = from.y + from.height / 2;
      return {
        d: `M ${x} ${y - 10} C ${x + 42} ${y - 34}, ${x + 42} ${y + 34}, ${x} ${y + 10}`,
        mx: x + 30, my: y,
      };
    }
    if (layout.vertical) {
      const down = layout.direction !== "BT";
      const sx = from.x + from.width / 2;
      const sy = down ? from.y + from.height : from.y;
      const tx = to.x + to.width / 2;
      const ty = down ? to.y : to.y + to.height;
      const bend = Math.max(20, Math.abs(ty - sy) * 0.45);
      return {
        d: `M ${sx} ${sy} C ${sx} ${sy + (down ? bend : -bend)}, ${tx} ${ty - (down ? bend : -bend)}, ${tx} ${ty}`,
        mx: (sx + tx) / 2, my: (sy + ty) / 2,
      };
    }
    const right = layout.direction !== "RL";
    const sx = right ? from.x + from.width : from.x;
    const sy = from.y + from.height / 2;
    const tx = right ? to.x : to.x + to.width;
    const ty = to.y + to.height / 2;
    const bend = Math.max(20, Math.abs(tx - sx) * 0.45);
    return {
      d: `M ${sx} ${sy} C ${sx + (right ? bend : -bend)} ${sy}, ${tx - (right ? bend : -bend)} ${ty}, ${tx} ${ty}`,
      mx: (sx + tx) / 2, my: (sy + ty) / 2,
    };
  }

  /* -- sequence ------------------------------------------------------------- */

  function parseSequence(source) {
    const rawLines = text(source).replace(/\r\n?/g, "\n").split("\n");
    let headerIndex = -1;
    for (let index = 0; index < rawLines.length; index += 1) {
      const line = rawLines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      headerIndex = index;
      break;
    }
    if (headerIndex < 0) return null;
    const model = { type: "sequence", participants: [], messages: [], notes: [], blocks: [] };
    const byName = new Map();
    const blocks = [];
    const add = (name, label, line = 0) => {
      if (!name) return null;
      if (byName.has(name)) {
        if (label) byName.get(name).label = cleanLabel(label);
        if (line && !byName.get(name).line) byName.get(name).line = line;
        return byName.get(name);
      }
      const participant = { id: name, label: cleanLabel(label) || name, line };
      byName.set(name, participant);
      model.participants.push(participant);
      return participant;
    };
    for (let index = headerIndex + 1; index < rawLines.length; index += 1) {
      const lineNo = index + 1;
      const line = rawLines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const participant = /^(?:participant|actor)\s+([A-Za-z0-9_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?)(?:\s+as\s+(.+))?$/i.exec(line);
      if (participant) { add(participant[1], participant[2], lineNo); continue; }
      const note = /^note\s+(over|left of|right of)\s+([^:]+):\s*(.+)$/i.exec(line);
      if (note) {
        const ids = note[2].split(",").map(item => add(item.trim(), "", lineNo)).filter(Boolean);
        model.notes.push({ placement: note[1].toLowerCase(), ids: ids.map(item => item.id),
          text: cleanLabel(note[3]), line: lineNo });
        continue;
      }
      const block = /^(loop|alt|else|opt|par|and|critical|break|rect)\b\s*(.*)$/i.exec(line);
      if (block) {
        if (block[1].toLowerCase() === "else" || block[1].toLowerCase() === "and") {
          if (blocks.length) blocks[blocks.length - 1].label = cleanLabel(block[2]);
          continue;
        }
        const item = { type: block[1].toLowerCase(), label: cleanLabel(block[2]), line: lineNo, line_end: lineNo };
        blocks.push(item);
        model.blocks.push(item);
        continue;
      }
      if (/^end$/i.test(line)) {
        if (blocks.length) blocks.pop().line_end = lineNo;
        continue;
      }
      if (/^(autonumber|activate|deactivate|title)\b/i.test(line)) continue;
      const message = /^([A-Za-z0-9_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?)\s*(-->>|->>|-->|->|--x|-x|--\)|-\))\s*([A-Za-z0-9_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?)\s*:\s*(.+)$/.exec(line);
      if (!message) continue;
      const from = add(message[1], "", lineNo);
      const to = add(message[3], "", lineNo);
      model.messages.push({
        from: from.id, to: to.id, arrow: message[2], text: cleanLabel(message[4]), line: lineNo,
      });
    }
    return model.participants.length ? model : null;
  }

  function layoutSequence(model) {
    const participants = model.participants;
    const boxWidth = 130;
    const gap = 64;
    const left = 28;
    const top = 26;
    const boxHeight = 38;
    const rowHeight = 44;
    const byId = new Map(participants.map(participant => [participant.id, participant]));
    participants.forEach((participant, index) => {
      participant.index = index;
      participant.x = left + index * (boxWidth + gap);
      participant.y = top;
      participant.width = boxWidth;
      participant.height = boxHeight;
    });
    const stream = [];
    for (const note of model.notes) stream.push({ kind: "note", item: note, line: note.line || 0 });
    for (const message of model.messages) stream.push({ kind: "message", item: message, line: message.line || 0 });
    stream.sort((leftItem, rightItem) => (leftItem.line - rightItem.line)
      || (leftItem.kind === "note" ? -1 : 1));
    let row = 0;
    const notes = [];
    const messages = [];
    const rows = new Map();
    for (const entry of stream) {
      const y = top + boxHeight + 22 + row * rowHeight;
      if (entry.kind === "note") {
        const note = entry.item;
        const ids = note.ids.map(id => byId.get(id)).filter(Boolean);
        if (!ids.length) continue;
        const x = Math.min(...ids.map(item => item.x));
        const right = Math.max(...ids.map(item => item.x + item.width));
        notes.push({ ...note, x, y, width: right - x, height: 30, row });
      } else {
        const message = entry.item;
        const from = byId.get(message.from);
        const to = byId.get(message.to);
        if (!from || !to) continue;
        messages.push({ ...message, y,
          fromX: from.x + from.width / 2, toX: to.x + to.width / 2, row });
      }
      if (entry.line) rows.set(entry.line, y);
      row += 1;
    }
    const blocks = (model.blocks || []).map(block => {
      const yValues = [];
      for (let line = block.line; line <= (block.line_end || block.line); line += 1) {
        if (rows.has(line)) yValues.push(rows.get(line));
      }
      const y = yValues.length ? Math.min(...yValues) - 22 : top + boxHeight + 22;
      const y2 = yValues.length ? Math.max(...yValues) + 12 : y + rowHeight;
      return { ...block, x: 14, y, height: Math.max(34, y2 - y), width: 0 };
    });
    const width = left * 2 + participants.length * boxWidth + (participants.length - 1) * gap;
    for (const block of blocks) block.width = width - 28;
    const height = top + boxHeight + 44 + Math.max(1, row) * rowHeight + 20;
    return { ...model, byId, messages, notes, blocks, width, height, top, boxHeight, lifeline: height - 24 };
  }

  /* -- pie ------------------------------------------------------------------ */

  function parsePie(source) {
    const rawLines = text(source).replace(/\r\n?/g, "\n").split("\n");
    let headerIndex = -1;
    let header = null;
    for (let index = 0; index < rawLines.length; index += 1) {
      const line = rawLines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      header = /^pie(?:\s+(?:showData\s+)?title\s+(.+))?/i.exec(line);
      headerIndex = index;
      break;
    }
    if (headerIndex < 0) return null;
    const model = { type: "pie", title: header && header[1] ? cleanLabel(header[1]) : "", slices: [] };
    for (let index = headerIndex + 1; index < rawLines.length; index += 1) {
      const line = rawLines[index].trim();
      if (!line || line.startsWith("%%") || /^(showData|title)\b/i.test(line)) continue;
      const match = /^(?:"(.+)"|(.+?))\s*:\s*([\d.]+)$/.exec(line);
      if (!match) continue;
      const value = Number(match[3]);
      if (!Number.isFinite(value) || value < 0) continue;
      model.slices.push({ label: cleanLabel(match[1] || match[2]), value, line: index + 1 });
    }
    return model.slices.length ? model : null;
  }

  function layoutPie(model) {
    const total = model.slices.reduce((sum, slice) => sum + slice.value, 0) || 1;
    const radius = 92;
    let angle = -Math.PI / 2;
    const slices = model.slices.map((slice, index) => {
      const sweep = (slice.value / total) * Math.PI * 2;
      const item = { ...slice, index, start: angle, end: angle + sweep };
      angle += sweep;
      return item;
    });
    const legend = Math.max(0, ...slices.map(slice => `${slice.label} · ${slice.value}`.length * 6.4));
    return {
      ...model, slices, total, radius, cx: 122, cy: 118,
      width: Math.max(390, 122 + radius + 32 + legend + 24),
      height: Math.max(250, 44 + slices.length * 22),
    };
  }

  /* -- SVG rendering -------------------------------------------------------- */

  function svg(tag, attrs) {
    const element = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value !== null && value !== undefined) element.setAttribute(key, String(value));
    }
    return element;
  }

  function makeMarker() {
    markerSeq += 1;
    const id = `diagram-arrow-${markerSeq}`;
    const marker = svg("marker", {
      id, viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7",
      orient: "auto-start-reverse",
    });
    marker.append(svg("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "diagram-arrow-head" }));
    return { id, element: marker };
  }

  function diagramAttrs(kind, id, label, line, lineEnd) {
    const attrs = { class: "diagram-selectable" };
    if (kind) attrs["data-diagram-kind"] = kind;
    if (id !== undefined && id !== null && id !== "") attrs["data-diagram-id"] = id;
    if (label !== undefined && label !== null && label !== "") {
      attrs["data-diagram-label"] = cleanLabel(label).replace(/\s+/g, " ").slice(0, 160);
    }
    if (Number(line) > 0) {
      attrs["data-diagram-line"] = Number(line);
      attrs["data-diagram-line-end"] = Number(lineEnd) > 0 ? Number(lineEnd) : Number(line);
    }
    return attrs;
  }

  function baseSvg(layout, label) {
    const element = svg("svg", {
      viewBox: `0 0 ${Math.ceil(layout.width)} ${Math.ceil(layout.height)}`,
      class: "diagram-svg", role: "img", "aria-label": label || "Diagram",
    });
    const title = svg("title");
    title.textContent = label || "Diagram";
    element.append(title);
    const marker = makeMarker();
    const defs = svg("defs");
    defs.append(marker.element);
    element.append(defs);
    return { element, marker: marker.id };
  }

  function renderFlowchart(layout) {
    const label = layout.nodes.map(node => node.label).join(", ").slice(0, 160);
    const { element, marker } = baseSvg(layout, `Flowchart: ${label}`);
    const byId = layout.byId || new Map(layout.nodes.map(node => [node.id, node]));
    const bySubgraph = new Map();
    for (const node of layout.nodes) {
      if (!node.subgraph) continue;
      let list = bySubgraph.get(node.subgraph);
      if (!list) {
        list = [];
        bySubgraph.set(node.subgraph, list);
      }
      list.push(node);
    }
    for (const group of layout.subgraphs || []) {
      const seen = new Set();
      const members = [];
      for (const id of group.nodeIds || []) {
        if (seen.has(id)) continue;
        const node = byId.get(id);
        if (node) {
          seen.add(id);
          members.push(node);
        }
      }
      for (const node of bySubgraph.get(group.id) || []) {
        if (seen.has(node.id)) continue;
        seen.add(node.id);
        members.push(node);
      }
      if (!members.length) continue;
      const x0 = Math.min(...members.map(node => node.x)) - 16;
      const y0 = Math.min(...members.map(node => node.y)) - 24;
      const x1 = Math.max(...members.map(node => node.x + node.width)) + 16;
      const y1 = Math.max(...members.map(node => node.y + node.height)) + 16;
      const wrapper = svg("g", diagramAttrs("subgraph", group.id, group.label, group.line, group.line_end));
      wrapper.append(svg("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0,
        rx: 10, class: "diagram-subgraph-box" }));
      const caption = svg("text", { x: x0 + 10, y: y0 + 15, class: "diagram-subgraph-label" });
      caption.textContent = group.label;
      wrapper.append(caption);
      element.append(wrapper);
    }
    for (const edge of layout.edges) {
      const geometry = edgeGeometry(layout, edge);
      if (!geometry) continue;
      const attrs = diagramAttrs("edge", `${edge.from}->${edge.to}`,
        edge.label || `${edge.from} → ${edge.to}`, edge.line, edge.line);
      const path = svg("path", {
        d: geometry.d, class: "diagram-edge",
        "marker-end": edge.arrow === "---" ? null : `url(#${marker})`,
      });
      path.setAttribute("data-diagram-kind", "edge");
      path.setAttribute("data-diagram-id", `${edge.from}->${edge.to}`);
      path.setAttribute("data-diagram-label", attrs["data-diagram-label"] || "");
      if (edge.line) {
        path.setAttribute("data-diagram-line", String(edge.line));
        path.setAttribute("data-diagram-line-end", String(edge.line));
      }
      element.append(path);
      if (edge.label) {
        const textNode = svg("text", {
          x: geometry.mx, y: geometry.my - 6, class: "diagram-edge-label", "text-anchor": "middle",
        });
        textNode.textContent = edge.label;
        if (edge.line) {
          textNode.setAttribute("data-diagram-kind", "edge");
          textNode.setAttribute("data-diagram-line", String(edge.line));
          textNode.setAttribute("data-diagram-label", edge.label);
        }
        element.append(textNode);
      }
    }
    for (const node of layout.nodes) {
      const group = svg("g", diagramAttrs("node", node.id, node.label, node.line, node.line_end));
      group.setAttribute("class", `diagram-node diagram-selectable`);
      let shape;
      if (node.shape === "diamond") {
        const points = [
          `${node.x + node.width / 2},${node.y}`,
          `${node.x + node.width},${node.y + node.height / 2}`,
          `${node.x + node.width / 2},${node.y + node.height}`,
          `${node.x},${node.y + node.height / 2}`,
        ].join(" ");
        shape = svg("polygon", { points, class: "diagram-shape" });
      } else {
        shape = svg("rect", {
          x: node.x, y: node.y, width: node.width, height: node.height,
          rx: node.shape === "round" || node.shape === "circle" ? node.height / 2 : 8,
          class: "diagram-shape",
        });
      }
      group.append(shape);
      const labelNode = svg("text", {
        x: node.x + node.width / 2,
        y: node.y + node.height / 2 - (node.lines.length - 1) * 8,
        class: "diagram-node-label", "text-anchor": "middle",
      });
      node.lines.forEach((line, index) => {
        const span = svg("tspan", { x: node.x + node.width / 2, dy: index === 0 ? 0 : 16 });
        span.textContent = line || " ";
        labelNode.append(span);
      });
      const title = svg("title");
      title.textContent = node.label;
      group.append(title, labelNode);
      element.append(group);
    }
    return element;
  }

  function renderSequence(layout) {
    const names = layout.participants.map(participant => participant.label).join(", ");
    const { element, marker } = baseSvg(layout, `Sequence: ${names.slice(0, 160)}`);
    for (const block of layout.blocks || []) {
      const group = svg("g", diagramAttrs("block", block.type, block.label || block.type,
        block.line, block.line_end));
      group.append(svg("rect", { x: block.x, y: block.y, width: block.width,
        height: block.height, rx: 5, class: "diagram-block-frame" }));
      const caption = svg("text", { x: block.x + 8, y: block.y + 14,
        class: "diagram-block-label" });
      caption.textContent = `${block.type}${block.label ? ` [${block.label}]` : ""}`;
      group.append(caption);
      element.append(group);
    }
    for (const participant of layout.participants) {
      element.append(svg("line", {
        x1: participant.x + participant.width / 2, y1: participant.y + participant.height,
        x2: participant.x + participant.width / 2, y2: layout.lifeline, class: "diagram-lifeline",
      }));
      const group = svg("g", diagramAttrs("participant", participant.id, participant.label,
        participant.line, participant.line));
      group.append(svg("rect", {
        x: participant.x, y: participant.y, width: participant.width, height: participant.height,
        rx: 7, class: "diagram-shape",
      }));
      const labelNode = svg("text", {
        x: participant.x + participant.width / 2, y: participant.y + participant.height / 2 + 5,
        class: "diagram-node-label", "text-anchor": "middle",
      });
      labelNode.textContent = participant.label;
      group.append(labelNode);
      element.append(group);
    }
    for (const message of layout.messages) {
      const attrs = diagramAttrs("message", `${message.from}->${message.to}`, message.text,
        message.line, message.line);
      if (message.from === message.to) {
        const path = svg("path", {
          d: `M ${message.fromX} ${message.y - 10} C ${message.fromX + 44} ${message.y - 26}, ${message.fromX + 44} ${message.y + 26}, ${message.fromX} ${message.y + 10}`,
          class: "diagram-edge", "marker-end": `url(#${marker})`,
        });
        for (const [key, value] of Object.entries(attrs)) {
          if (key !== "class") path.setAttribute(key, String(value));
        }
        element.append(path);
        const selfLabel = svg("text", {
          x: message.fromX + 28, y: message.y - 12, class: "diagram-edge-label", "text-anchor": "start",
        });
        selfLabel.textContent = message.text;
        for (const [key, value] of Object.entries(attrs)) {
          if (key !== "class") selfLabel.setAttribute(key, String(value));
        }
        element.append(selfLabel);
        continue;
      }
      const direction = message.toX >= message.fromX ? 1 : -1;
      const lineElement = svg("line", {
        x1: message.fromX, y1: message.y, x2: message.toX - direction * 5, y2: message.y,
        class: "diagram-edge", "marker-end": message.arrow.includes("x") ? null : `url(#${marker})`,
      });
      for (const [key, value] of Object.entries(attrs)) {
        if (key !== "class") lineElement.setAttribute(key, String(value));
      }
      element.append(lineElement);
      if (message.arrow.includes("x")) {
        element.append(svg("path", {
          d: `M ${message.toX} ${message.y - 5} L ${message.toX - 10} ${message.y + 5} M ${message.toX} ${message.y + 5} L ${message.toX - 10} ${message.y - 5}`,
          class: "diagram-edge",
        }));
      }
      const labelNode = svg("text", {
        x: (message.fromX + message.toX) / 2, y: message.y - 7,
        class: "diagram-edge-label", "text-anchor": "middle",
      });
      for (const [key, value] of Object.entries(attrs)) {
        if (key !== "class") labelNode.setAttribute(key, String(value));
      }
      labelNode.textContent = message.text;
      element.append(labelNode);
    }
    for (const note of layout.notes) {
      const group = svg("g", diagramAttrs("note", note.placement, note.text,
        note.line, note.line));
      group.append(svg("rect", {
        x: note.x, y: note.y, width: note.width, height: note.height,
        rx: 6, class: "diagram-note",
      }));
      const labelNode = svg("text", {
        x: note.x + note.width / 2, y: note.y + note.height / 2 + 5,
        class: "diagram-note-label", "text-anchor": "middle",
      });
      labelNode.textContent = note.text;
      group.append(labelNode);
      element.append(group);
    }
    return element;
  }

  function arcPath(cx, cy, radius, start, end) {
    const x1 = cx + radius * Math.cos(start);
    const y1 = cy + radius * Math.sin(start);
    const x2 = cx + radius * Math.cos(end);
    const y2 = cy + radius * Math.sin(end);
    const large = end - start > Math.PI ? 1 : 0;
    return `M ${cx} ${cy} L ${x1} ${y1} A ${radius} ${radius} 0 ${large} 1 ${x2} ${y2} Z`;
  }

  function renderPie(layout) {
    const { element } = baseSvg(layout, layout.title ? `Pie chart: ${layout.title}` : "Pie chart");
    for (const slice of layout.slices) {
      const sweep = slice.end - slice.start;
      const shape = Math.abs(sweep - Math.PI * 2) < 0.001
        ? svg("circle", { cx: layout.cx, cy: layout.cy, r: layout.radius, class: `diagram-slice slice-${slice.index % 6}` })
        : svg("path", {
          d: arcPath(layout.cx, layout.cy, layout.radius, slice.start, slice.end),
          class: `diagram-slice slice-${slice.index % 6}`,
        });
      const title = svg("title");
      title.textContent = `${slice.label}: ${slice.value}`;
      shape.append(title);
      if (slice.line) {
        shape.setAttribute("data-diagram-kind", "slice");
        shape.setAttribute("data-diagram-line", String(slice.line));
        shape.setAttribute("data-diagram-label", slice.label);
      }
      element.append(shape);
    }
    const legendX = layout.cx + layout.radius + 32;
    layout.slices.forEach((slice, index) => {
      const y = 34 + index * 22;
      element.append(svg("rect", {
        x: legendX, y: y - 11, width: 11, height: 11, rx: 2,
        class: `diagram-slice slice-${slice.index % 6}`,
      }));
      const labelNode = svg("text", { x: legendX + 18, y, class: "diagram-legend-label" });
      labelNode.textContent = `${slice.label} · ${slice.value}`;
      element.append(labelNode);
    });
    return element;
  }

  /* -- class diagrams ------------------------------------------------------ */

  function sourceLines(source) {
    return text(source).replace(/\r\n?/g, "\n").split("\n");
  }

  function headerLine(lines, pattern) {
    for (let index = 0; index < lines.length; index += 1) {
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      if (pattern.test(line)) return { index, line };
      return { index: -1, line: "" };
    }
    return { index: -1, line: "" };
  }

  function graphLayout(nodes, edges, direction) {
    const map = new Map();
    for (const node of nodes) map.set(node.id, node);
    const model = {
      type: "graph", direction: direction || "TD", nodes: map, edges: edges.map(edge => ({
        from: edge.from, to: edge.to, label: edge.label || "", arrow: edge.arrow || "-->",
        line: edge.line || 0,
      })), subgraphs: [],
    };
    return layoutFlowchart(model);
  }

  function parseClassDiagram(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^classDiagram\b/i);
    if (header.index < 0) return null;
    const model = { type: "class", direction: "TD", classes: new Map(), relationships: [] };
    let current = null;
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const direction = /^direction\s+(TD|TB|BT|LR|RL)\b/i.exec(line);
      if (direction) { model.direction = direction[1].toUpperCase() === "TB" ? "TD" : direction[1].toUpperCase(); continue; }
      if (/^(classDef|cssClass|style|click|note)\b/i.test(line)) continue;
      if (current) {
        if (line === "}" || line.startsWith("}")) { current.line_end = lineNo; current = null; continue; }
        const member = line.replace(/;\s*$/, "");
        if (member) { current.members.push(member); current.line_end = lineNo; }
        continue;
      }
      const relation = /^("[^"]+"|[A-Za-z0-9_~`.]+)\s+(?:"([^"]*)"\s+)?(<\|--|--\|>|<\|\.\.|\.\.\|>|\*--|--\*|o--|--o|-->|<--|\.\.>|<\.\.|--)\s+(?:"([^"]*)"\s+)?("[^"]+"|[A-Za-z0-9_~`.]+)(?:\s*:\s*(.+))?$/.exec(line);
      if (relation) {
        const from = cleanLabel(relation[1]);
        const to = cleanLabel(relation[5]);
        ensureClass(model, from, lineNo);
        ensureClass(model, to, lineNo);
        model.relationships.push({ from, to, arrow: relation[3],
          label: cleanLabel(relation[6] || relation[2] || relation[4] || ""), line: lineNo });
        continue;
      }
      const classMatch = /^class\s+("[^"]+"|[A-Za-z0-9_~`.]+)(?:\s*\[\s*"?([^\]"]*)"?\s*\])?\s*(\{)?\s*$/.exec(line);
      if (classMatch) {
        const cls = ensureClass(model, cleanLabel(classMatch[1]), lineNo);
        if (classMatch[2]) cls.display = cleanLabel(classMatch[2]);
        cls.line_end = lineNo;
        if (classMatch[3]) current = cls;
        continue;
      }
      const memberMatch = /^([A-Za-z0-9_~`.]+)\s*:\s*(.+)$/.exec(line);
      if (memberMatch) {
        const cls = ensureClass(model, cleanLabel(memberMatch[1]), lineNo);
        cls.members.push(memberMatch[2].trim());
        cls.line_end = lineNo;
      }
    }
    return model.classes.size ? model : null;
  }

  function ensureClass(model, name, line) {
    let cls = model.classes.get(name);
    if (!cls) {
      cls = { id: name, name, display: "", members: [], line, line_end: line };
      model.classes.set(name, cls);
    } else if (line) {
      cls.line = cls.line || line;
      cls.line_end = Math.max(cls.line_end || 0, line);
    }
    return cls;
  }

  function renderClassDiagram(model) {
    const nodes = [];
    for (const cls of model.classes.values()) {
      const longest = Math.max(cls.name.length, ...cls.members.map(member => member.length), 14);
      const width = Math.max(132, Math.min(300, longest * 6.8 + 26));
      const height = Math.max(48, 30 + Math.max(1, cls.members.length) * 15 + 8);
      nodes.push({ id: cls.id, label: cls.name, cls, fixedWidth: width,
        fixedHeight: height, line: cls.line, line_end: cls.line_end });
    }
    const layout = graphLayout(nodes, model.relationships, model.direction);
    const { element, marker } = baseSvg(layout, `Class diagram: ${[...model.classes.keys()].join(", ").slice(0, 160)}`);
    for (const edge of layout.edges) {
      const geometry = edgeGeometry(layout, edge);
      if (!geometry) continue;
      const path = svg("path", { d: geometry.d, class: "diagram-edge",
        "marker-end": `url(#${marker})` });
      if (edge.line) {
        path.setAttribute("data-diagram-kind", "relationship");
        path.setAttribute("data-diagram-id", `${edge.from}->${edge.to}`);
        path.setAttribute("data-diagram-line", String(edge.line));
        path.setAttribute("data-diagram-line-end", String(edge.line));
        path.setAttribute("data-diagram-label", edge.label || `${edge.from} → ${edge.to}`);
      }
      element.append(path);
      if (edge.label) {
        const labelNode = svg("text", { x: geometry.mx, y: geometry.my - 6,
          class: "diagram-edge-label", "text-anchor": "middle" });
        if (edge.line) {
          labelNode.setAttribute("data-diagram-kind", "relationship");
          labelNode.setAttribute("data-diagram-line", String(edge.line));
          labelNode.setAttribute("data-diagram-line-end", String(edge.line));
          labelNode.setAttribute("data-diagram-id", `${edge.from}->${edge.to}`);
          labelNode.setAttribute("data-diagram-label", edge.label);
        }
        labelNode.textContent = edge.label;
        element.append(labelNode);
      }
    }
    for (const node of layout.nodes) {
      const cls = node.cls;
      const group = svg("g", diagramAttrs("class", cls.id, cls.display || cls.name,
        cls.line, cls.line_end));
      group.setAttribute("class", "diagram-node diagram-selectable");
      group.append(svg("rect", { x: node.x, y: node.y, width: node.width, height: node.height,
        rx: 6, class: "diagram-shape diagram-class-box" }));
      group.append(svg("line", { x1: node.x, y1: node.y + 24, x2: node.x + node.width,
        y2: node.y + 24, class: "diagram-divider" }));
      const title = svg("text", { x: node.x + node.width / 2, y: node.y + 16,
        class: "diagram-node-label diagram-class-title", "text-anchor": "middle" });
      title.textContent = cls.display || cls.name;
      group.append(title);
      cls.members.forEach((member, index) => {
        const textNode = svg("text", { x: node.x + 8, y: node.y + 40 + index * 15,
          class: "diagram-class-member" });
        textNode.textContent = member.length > 42 ? `${member.slice(0, 41)}…` : member;
        group.append(textNode);
      });
      element.append(group);
    }
    return element;
  }

  /* -- state diagrams ------------------------------------------------------ */

  function parseStateDiagram(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^stateDiagram(?:-v2)?\b/i);
    if (header.index < 0) return null;
    const model = { type: "state", direction: "TD", states: new Map(), transitions: [] };
    const ensure = (id, line) => {
      let state = model.states.get(id);
      if (!state) {
        const marker = id === "__start__" || id === "__end__";
        state = { id, label: marker ? "" : id, descriptions: [], line,
          line_end: line, start: marker, marker };
        model.states.set(id, state);
      } else if (line) {
        state.line = state.line || line;
        state.line_end = Math.max(state.line_end || 0, line);
      }
      return state;
    };
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const direction = /^direction\s+(TD|TB|BT|LR|RL)\b/i.exec(line);
      if (direction) { model.direction = direction[1].toUpperCase() === "TB" ? "TD" : direction[1].toUpperCase(); continue; }
      if (/^(?:note|classDef|style|click)\b/i.test(line) || line === "}") continue;
      if (/^state\s+"[^"]*"\s+as\s+\S+/.test(line)) {
        const match = /^state\s+"([^"]*)"\s+as\s+(\S+)/.exec(line);
        const state = ensure(match[2], lineNo);
        state.label = cleanLabel(match[1]) || match[2];
        continue;
      }
      if (/^state\s+\S+\s*\{/.test(line)) {
        const name = /^state\s+(\S+)/.exec(line)[1];
        ensure(name, lineNo);
        continue;
      }
      if (/^state\s+\S+\s*:/.test(line)) {
        const match = /^state\s+(\S+)\s*:\s*(.+)/.exec(line);
        ensure(match[1], lineNo).descriptions.push(cleanLabel(match[2]));
        continue;
      }
      const transition = /^([A-Za-z0-9_.*-]+|\[\*\])\s*-->\s*([A-Za-z0-9_.*-]+|\[\*\])(?:\s*:\s*(.*))?$/.exec(line);
      if (transition) {
        const fromId = transition[1] === "[*]" ? "__start__" : transition[1];
        const toId = transition[2] === "[*]" ? "__end__" : transition[2];
        ensure(fromId, lineNo);
        ensure(toId, lineNo);
        model.transitions.push({ from: fromId, to: toId,
          label: cleanLabel(transition[3]), line: lineNo });
        continue;
      }
      const desc = /^([A-Za-z0-9_.-]+)\s*:\s*(.+)$/.exec(line);
      if (desc) ensure(desc[1], lineNo).descriptions.push(cleanLabel(desc[2]));
    }
    return model.states.size ? model : null;
  }

  function renderStateDiagram(model) {
    const nodes = [];
    for (const state of model.states.values()) {
      const startEnd = Boolean(state.marker || state.id === "[*]");
      const lines = startEnd ? [""] : [state.label, ...state.descriptions];
      const longest = Math.max(2, ...lines.map(item => item.length));
      nodes.push({ id: state.id, label: lines.join("\n"), state,
        fixedWidth: startEnd ? 20 : Math.max(90, Math.min(240, longest * 7 + 26)),
        fixedHeight: startEnd ? 20 : Math.max(36, 20 + lines.length * 15),
        line: state.line, line_end: state.line_end });
    }
    const layout = graphLayout(nodes, model.transitions, model.direction);
    const { element, marker } = baseSvg(layout, `State diagram: ${layout.nodes.length} states`);
    for (const edge of layout.edges) {
      const geometry = edgeGeometry(layout, edge);
      if (!geometry) continue;
      const path = svg("path", { d: geometry.d, class: "diagram-edge",
        "marker-end": `url(#${marker})` });
      if (edge.line) {
        path.setAttribute("data-diagram-kind", "transition");
        path.setAttribute("data-diagram-line", String(edge.line));
        path.setAttribute("data-diagram-id", `${edge.from}->${edge.to}`);
        path.setAttribute("data-diagram-label", edge.label || `${edge.from} → ${edge.to}`);
      }
      element.append(path);
      if (edge.label) {
        const labelNode = svg("text", { x: geometry.mx, y: geometry.my - 6,
          class: "diagram-edge-label", "text-anchor": "middle" });
        if (edge.line) {
          labelNode.setAttribute("data-diagram-kind", "transition");
          labelNode.setAttribute("data-diagram-line", String(edge.line));
          labelNode.setAttribute("data-diagram-id", `${edge.from}->${edge.to}`);
          labelNode.setAttribute("data-diagram-label", edge.label);
        }
        labelNode.textContent = edge.label;
        element.append(labelNode);
      }
    }
    for (const node of layout.nodes) {
      const state = node.state;
      const markerEnd = Boolean(state.marker || state.id === "[*]");
      const group = svg("g", diagramAttrs("state", state.id,
        state.label || (state.id === "__end__" ? "end" : "start/end"),
        state.line, state.line_end));
      group.setAttribute("class", "diagram-node diagram-selectable");
      if (markerEnd) {
        group.append(svg("circle", { cx: node.x + node.width / 2, cy: node.y + node.height / 2,
          r: node.width / 2, class: "diagram-state-end" }));
      } else {
        group.append(svg("rect", { x: node.x, y: node.y, width: node.width, height: node.height,
          rx: 14, class: "diagram-shape" }));
        const lines = [state.label, ...state.descriptions];
        const labelNode = svg("text", { x: node.x + node.width / 2,
          y: node.y + node.height / 2 - (lines.length - 1) * 7,
          class: "diagram-node-label", "text-anchor": "middle" });
        lines.forEach((line, index) => {
          const span = svg("tspan", { x: node.x + node.width / 2, dy: index === 0 ? 0 : 15 });
          if (index > 0) span.setAttribute("class", "diagram-state-description");
          span.textContent = line || " ";
          labelNode.append(span);
        });
        group.append(labelNode);
      }
      element.append(group);
    }
    return element;
  }

  /* -- entity relationship diagrams ---------------------------------------- */

  function parseErDiagram(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^erDiagram\b/i);
    if (header.index < 0) return null;
    const model = { type: "er", direction: "TD", entities: new Map(), relationships: [] };
    let current = null;
    const ensure = (name, line) => {
      if (!model.entities.has(name)) {
        model.entities.set(name, { id: name, name, attributes: [], line, line_end: line });
      }
      const entity = model.entities.get(name);
      if (line) { entity.line = entity.line || line; entity.line_end = Math.max(entity.line_end, line); }
      return entity;
    };
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      if (current) {
        if (line === "}" || line.startsWith("}")) { current.line_end = lineNo; current = null; continue; }
        const attribute = line.replace(/;\s*$/, "");
        if (attribute) { current.attributes.push(attribute); current.line_end = lineNo; }
        continue;
      }
      const entityStart = /^([A-Za-z0-9_-]+)\s*\{\s*$/.exec(line);
      if (entityStart) { current = ensure(entityStart[1], lineNo); continue; }
      const relation = /^([A-Za-z0-9_-]+)\s+([|o{}.-]+)\s+([A-Za-z0-9_-]+)\s*:\s*(.*)$/.exec(line);
      if (relation) {
        ensure(relation[1], lineNo);
        ensure(relation[3], lineNo);
        model.relationships.push({ from: relation[1], to: relation[3],
          cardinality: `${relation[2]}`, label: cleanLabel(relation[4]), line: lineNo });
      }
    }
    return model.entities.size ? model : null;
  }

  function renderErDiagram(model) {
    const nodes = [];
    for (const entity of model.entities.values()) {
      const lines = [entity.name, ...entity.attributes];
      const longest = Math.max(10, ...lines.map(item => item.length));
      nodes.push({ id: entity.id, label: entity.name, entity,
        fixedWidth: Math.max(132, Math.min(280, longest * 6.6 + 24)),
        fixedHeight: Math.max(50, 30 + Math.max(1, entity.attributes.length) * 15 + 8),
        line: entity.line, line_end: entity.line_end });
    }
    const layout = graphLayout(nodes, model.relationships, model.direction);
    const { element, marker } = baseSvg(layout, `ER diagram: ${[...model.entities.keys()].join(", ").slice(0, 160)}`);
    for (const edge of layout.edges) {
      const geometry = edgeGeometry(layout, edge);
      if (!geometry) continue;
      const path = svg("path", { d: geometry.d, class: "diagram-edge",
        "marker-end": `url(#${marker})` });
      if (edge.line) {
        path.setAttribute("data-diagram-kind", "relationship");
        path.setAttribute("data-diagram-line", String(edge.line));
        path.setAttribute("data-diagram-id", `${edge.from}->${edge.to}`);
        path.setAttribute("data-diagram-label", edge.label || `${edge.from} → ${edge.to}`);
      }
      element.append(path);
      if (edge.label) {
        const labelNode = svg("text", { x: geometry.mx, y: geometry.my - 6,
          class: "diagram-edge-label", "text-anchor": "middle" });
        if (edge.line) {
          labelNode.setAttribute("data-diagram-kind", "relationship");
          labelNode.setAttribute("data-diagram-line", String(edge.line));
          labelNode.setAttribute("data-diagram-id", `${edge.from}->${edge.to}`);
          labelNode.setAttribute("data-diagram-label", edge.label);
        }
        labelNode.textContent = edge.label;
        element.append(labelNode);
      }
    }
    for (const node of layout.nodes) {
      const entity = node.entity;
      const group = svg("g", diagramAttrs("entity", entity.id, entity.name,
        entity.line, entity.line_end));
      group.setAttribute("class", "diagram-node diagram-selectable");
      group.append(svg("rect", { x: node.x, y: node.y, width: node.width, height: node.height,
        rx: 6, class: "diagram-shape diagram-entity-box" }));
      group.append(svg("line", { x1: node.x, y1: node.y + 24, x2: node.x + node.width,
        y2: node.y + 24, class: "diagram-divider" }));
      const title = svg("text", { x: node.x + node.width / 2, y: node.y + 16,
        class: "diagram-node-label diagram-entity-title", "text-anchor": "middle" });
      title.textContent = entity.name;
      group.append(title);
      entity.attributes.forEach((attribute, index) => {
        const textNode = svg("text", { x: node.x + 8, y: node.y + 40 + index * 15,
          class: "diagram-class-member" });
        textNode.textContent = attribute.length > 40 ? `${attribute.slice(0, 39)}…` : attribute;
        group.append(textNode);
      });
      element.append(group);
    }
    return element;
  }

  /* -- gantt --------------------------------------------------------------- */

  function parseDurationDays(value) {
    const match = /^(\d+(?:\.\d+)?)\s*(d|day|days|w|week|weeks|h|hour|hours|m|min|mins|month|months)$/i.exec(value.trim());
    if (!match) return 0;
    const amount = Number(match[1]);
    const unit = match[2].toLowerCase();
    if (unit.startsWith("w")) return amount * 7;
    if (unit.startsWith("h")) return amount / 24;
    if (unit === "m" || unit.startsWith("min")) return amount / (24 * 60);
    if (unit.startsWith("month")) return amount * 30;
    return amount;
  }

  function parseDateDay(value) {
    const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value.trim());
    if (!match) return null;
    return Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])) / 86400000;
  }

  function parseGantt(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^gantt\b/i);
    if (header.index < 0) return null;
    const model = { type: "gantt", title: "", sections: [], tasks: [] };
    let section = "";
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const title = /^title\s+(.+)/i.exec(line);
      if (title) { model.title = cleanLabel(title[1]); continue; }
      if (/^(dateFormat|axisFormat|excludes|includes|todayMarker|tickInterval|weekday|\s*click)\b/i.test(line)) continue;
      const sectionMatch = /^section\s+(.+)/i.exec(line);
      if (sectionMatch) { section = cleanLabel(sectionMatch[1]); if (!model.sections.includes(section)) model.sections.push(section); continue; }
      const colon = line.indexOf(":");
      if (colon < 0) continue;
      const label = cleanLabel(line.slice(0, colon));
      const parts = line.slice(colon + 1).split(",").map(item => item.trim()).filter(Boolean);
      if (!label && !parts.length) continue;
      const task = { label: label || "Task", section, line: lineNo, id: "", tags: [],
        startDay: null, duration: 0, after: "", endDay: null };
      for (const part of parts) {
        const lowered = part.toLowerCase();
        if (["done", "active", "crit", "milestone"].includes(lowered)) { task.tags.push(lowered); continue; }
        const duration = parseDurationDays(part);
        if (duration) { task.duration = duration; continue; }
        const day = parseDateDay(part);
        if (day !== null) { task.startDay = day; continue; }
        const after = /^after\s+(\S+)/i.exec(part);
        if (after) { task.after = after[1]; continue; }
        if (!task.id && /^[A-Za-z][\w-]*$/.test(part)) task.id = part;
      }
      model.tasks.push(task);
    }
    if (!model.tasks.length) return null;
    const explicit = model.tasks.map(task => task.startDay).filter(value => value !== null);
    const base = explicit.length ? Math.min(...explicit) : 0;
    const byId = new Map();
    for (const task of model.tasks) {
      if (task.id) byId.set(task.id, task);
      if (task.startDay === null) {
        if (task.after && byId.has(task.after) && byId.get(task.after).endDay !== null) {
          task.startDay = byId.get(task.after).endDay;
        } else if (task.after) task.startDay = base;
        else {
          const previous = model.tasks[model.tasks.indexOf(task) - 1];
          task.startDay = previous && previous.endDay !== null ? previous.endDay : base;
        }
      }
      task.duration = task.duration || 1;
      task.endDay = task.startDay + task.duration;
    }
    for (const task of model.tasks) {
      task.startDay -= base;
      task.endDay -= base;
    }
    const total = Math.max(1, ...model.tasks.map(task => task.endDay));
    return { ...model, totalDays: total };
  }

  function renderGantt(model) {
    const left = 190;
    const rowHeight = 28;
    const top = 58;
    const chartWidth = Math.max(360, Math.min(960, model.totalDays * 18));
    const scale = chartWidth / Math.max(1, model.totalDays);
    const width = left + chartWidth + 30;
    const height = top + model.tasks.length * rowHeight + 26;
    const { element } = baseSvg({ width, height }, `Gantt chart: ${model.title || "schedule"}`);
    if (model.title) {
      const title = svg("text", { x: 18, y: 24, class: "diagram-title" });
      title.textContent = model.title;
      element.append(title);
    }
    const todayX = left + 0;
    element.append(svg("line", { x1: todayX, y1: top - 6, x2: todayX, y2: height - 18,
      class: "diagram-axis" }));
    const step = Math.max(1, Math.ceil(model.totalDays / 8));
    for (let day = 0; day <= model.totalDays; day += step) {
      const x = left + day * scale;
      element.append(svg("line", { x1: x, y1: top - 6, x2: x, y2: height - 18,
        class: "diagram-gridline" }));
      const tick = svg("text", { x, y: top - 12, class: "diagram-axis-label",
        "text-anchor": "middle" });
      tick.textContent = day === 0 ? "Day 1" : `${day + 1}`;
      element.append(tick);
    }
    model.tasks.forEach((task, index) => {
      const y = top + index * rowHeight;
      const group = svg("g", diagramAttrs("task", task.id || task.label, task.label,
        task.line, task.line));
      const labelNode = svg("text", { x: 12, y: y + 17, class: "diagram-gantt-label" });
      labelNode.textContent = task.label.length > 26 ? `${task.label.slice(0, 25)}…` : task.label;
      group.append(labelNode);
      const x = left + task.startDay * scale;
      const barWidth = Math.max(8, task.duration * scale);
      if (task.tags.includes("milestone")) {
        const mid = x + barWidth / 2;
        group.append(svg("polygon", { points: `${mid},${y + 8} ${mid + 8},${y + 17} ${mid},${y + 26} ${mid - 8},${y + 17}`,
          class: `diagram-gantt-bar section-${model.sections.indexOf(task.section) % 5}` }));
      } else {
        group.append(svg("rect", { x, y: y + 7, width: barWidth, height: 20, rx: 4,
          class: `diagram-gantt-bar${task.tags.includes("crit") ? " crit" : ""} section-${Math.max(0, model.sections.indexOf(task.section)) % 5}` }));
      }
      element.append(group);
    });
    return element;
  }

  /* -- journey, mindmap, timeline, gitGraph, quadrant and xy charts -------- */

  function parseJourney(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^journey\b/i);
    if (header.index < 0) return null;
    const model = { type: "journey", title: "", sections: [], tasks: [] };
    let section = "";
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const title = /^title\s+(.+)/i.exec(line);
      if (title) { model.title = cleanLabel(title[1]); continue; }
      const sectionMatch = /^section\s+(.+)/i.exec(line);
      if (sectionMatch) { section = cleanLabel(sectionMatch[1]); if (!model.sections.includes(section)) model.sections.push(section); continue; }
      const task = /^([^:]+):\s*(\d+)\s*(?::\s*(.*))?$/.exec(line);
      if (task) {
        model.tasks.push({ label: cleanLabel(task[1]), score: Math.max(1, Math.min(5, Number(task[2]) || 1)),
          actors: cleanLabel(task[3] || ""), section, line: lineNo });
      }
    }
    return model.tasks.length ? model : null;
  }

  function renderJourney(model) {
    const columns = Math.min(4, Math.max(1, model.tasks.length));
    const rows = Math.ceil(model.tasks.length / columns);
    const cardWidth = 190;
    const cardHeight = 96;
    const gap = 18;
    const width = Math.max(360, columns * (cardWidth + gap) + 30);
    const height = 64 + rows * (cardHeight + gap) + 24;
    const { element } = baseSvg({ width, height }, `User journey: ${model.title || "steps"}`);
    if (model.title) {
      const title = svg("text", { x: 20, y: 24, class: "diagram-title" });
      title.textContent = model.title;
      element.append(title);
    }
    let priorSection = null;
    model.tasks.forEach((task, index) => {
      const column = index % columns;
      const row = Math.floor(index / columns);
      const x = 20 + column * (cardWidth + gap);
      const y = 48 + row * (cardHeight + gap);
      if (priorSection !== task.section) {
        priorSection = task.section;
        const section = svg("text", { x, y: y - 6, class: "diagram-section-label" });
        section.textContent = task.section;
        element.append(section);
      }
      const group = svg("g", diagramAttrs("task", task.label, task.label, task.line, task.line));
      group.append(svg("rect", { x, y, width: cardWidth, height: cardHeight, rx: 9,
        class: "diagram-shape diagram-journey-card" }));
      const labelNode = svg("text", { x: x + 12, y: y + 24, class: "diagram-node-label" });
      labelNode.textContent = task.label.length > 24 ? `${task.label.slice(0, 23)}…` : task.label;
      group.append(labelNode);
      for (let score = 1; score <= 5; score += 1) {
        group.append(svg("circle", { cx: x + 18 + (score - 1) * 16, cy: y + 44, r: 5,
          class: `diagram-journey-dot${score <= task.score ? " active" : ""}` }));
      }
      const actors = svg("text", { x: x + 12, y: y + 72, class: "diagram-journey-actors" });
      actors.textContent = task.actors.length > 26 ? `${task.actors.slice(0, 25)}…` : task.actors;
      group.append(actors);
      element.append(group);
      if (column < columns - 1 && index < model.tasks.length - 1) {
        element.append(svg("path", { d: `M ${x + cardWidth + 2} ${y + cardHeight / 2} L ${x + cardWidth + gap - 2} ${y + cardHeight / 2}`,
          class: "diagram-edge", "marker-end": "" }));
      }
    });
    return element;
  }

  function parseMindmap(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^mindmap\b/i);
    if (header.index < 0) return null;
    const nodes = [];
    const stack = [];
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const raw = lines[index];
      if (!raw.trim() || raw.trim().startsWith("%%")) continue;
      const indent = raw.match(/^[\t ]*/)[0].replace(/\t/g, "  ").length;
      const label = cleanLabel(raw.trim()
        .replace(/^\(\((.*)\)\)$/, "$1")
        .replace(/^\(\(\[(.*)\]\)\)$/, "$1")
        .replace(/^\{\{(.*)\}\}$/, "$1")
        .replace(/^\[(.*)\]$/, "$1")
        .replace(/^\((.*)\)$/, "$1")
        .replace(/^\)\)(.*)\(\($/, "$1")
        .replace(/^\)(.*)\($/, "$1"));
      if (!label) continue;
      const node = { id: `n${nodes.length}`, label, line: index + 1, indent, children: [], parent: null };
      while (stack.length && stack[stack.length - 1].indent >= indent) stack.pop();
      if (stack.length) { node.parent = stack[stack.length - 1]; stack[stack.length - 1].children.push(node); }
      nodes.push(node);
      stack.push(node);
    }
    if (!nodes.length) return null;
    const roots = nodes.filter(node => !node.parent);
    return { type: "mindmap", nodes, roots, root: roots[0] };
  }

  function renderMindmap(model) {
    const maxDepth = Math.max(...model.nodes.map(node => {
      let depth = 0;
      let current = node;
      while (current.parent) { depth += 1; current = current.parent; }
      return depth;
    }));
    let leafRow = 0;
    const place = node => {
      node.depth = node.parent ? node.parent.depth + 1 : 0;
      node.children.forEach(place);
      if (!node.children.length) { node.row = leafRow; leafRow += 1; }
      else node.row = node.children.reduce((sum, child) => sum + child.row, 0) / node.children.length;
    };
    model.roots.forEach(place);
    const width = (maxDepth + 1) * 190 + 80;
    const height = Math.max(150, leafRow * 42 + 50);
    const { element } = baseSvg({ width, height }, `Mindmap: ${model.root.label}`);
    for (const node of model.nodes) {
      node.x = 30 + node.depth * 190;
      node.y = 30 + node.row * 42;
      node.width = Math.max(90, Math.min(170, node.label.length * 7 + 22));
      node.height = 30;
    }
    for (const node of model.nodes) {
      if (!node.parent) continue;
      const parent = node.parent;
      element.append(svg("path", {
        d: `M ${parent.x + parent.width} ${parent.y + parent.height / 2} C ${parent.x + parent.width + 34} ${parent.y + parent.height / 2}, ${node.x - 34} ${node.y + node.height / 2}, ${node.x} ${node.y + node.height / 2}`,
        class: "diagram-edge",
      }));
    }
    for (const node of model.nodes) {
      const group = svg("g", diagramAttrs("node", node.id, node.label, node.line, node.line));
      group.setAttribute("class", "diagram-node diagram-selectable");
      group.append(svg("rect", { x: node.x, y: node.y, width: node.width, height: node.height,
        rx: 14, class: `diagram-shape diagram-mindmap-node${node.depth === 0 ? " root" : ""}` }));
      const labelNode = svg("text", { x: node.x + node.width / 2, y: node.y + 19,
        class: "diagram-node-label", "text-anchor": "middle" });
      labelNode.textContent = node.label.length > 22 ? `${node.label.slice(0, 21)}…` : node.label;
      group.append(labelNode);
      element.append(group);
    }
    return element;
  }

  function parseTimeline(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^timeline\b/i);
    if (header.index < 0) return null;
    const model = { type: "timeline", title: "", entries: [] };
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const title = /^title\s+(.+)/i.exec(line);
      if (title) { model.title = cleanLabel(title[1]); continue; }
      if (/^section\b/i.test(line)) continue;
      const parts = line.split(":").map(item => cleanLabel(item)).filter(Boolean);
      if (!parts.length) continue;
      const period = parts[0];
      const events = parts.slice(1);
      if (!events.length) {
        if (!model.entries.length) model.entries.push({ period, events: [], line: lineNo });
        else if (model.entries.length) model.entries[model.entries.length - 1].events.push(period);
      } else model.entries.push({ period, events, line: lineNo });
    }
    return model.entries.length ? model : null;
  }

  function renderTimeline(model) {
    const columnWidth = 190;
    const maxEvents = Math.max(1, ...model.entries.map(entry => entry.events.length));
    const width = Math.max(360, model.entries.length * columnWidth + 40);
    const height = 120 + maxEvents * 34;
    const { element } = baseSvg({ width, height }, `Timeline: ${model.title || "events"}`);
    if (model.title) {
      const title = svg("text", { x: 20, y: 24, class: "diagram-title" });
      title.textContent = model.title;
      element.append(title);
    }
    const axisY = 72;
    element.append(svg("line", { x1: 20, y1: axisY, x2: width - 20, y2: axisY,
      class: "diagram-timeline-axis" }));
    model.entries.forEach((entry, index) => {
      const x = 24 + index * columnWidth;
      const group = svg("g", diagramAttrs("period", entry.period, entry.period, entry.line, entry.line));
      group.append(svg("rect", { x, y: 38, width: columnWidth - 18, height: 26, rx: 12,
        class: "diagram-shape diagram-timeline-period" }));
      const period = svg("text", { x: x + (columnWidth - 18) / 2, y: 55,
        class: "diagram-node-label", "text-anchor": "middle" });
      period.textContent = entry.period;
      group.append(period);
      group.append(svg("circle", { cx: x + (columnWidth - 18) / 2, cy: axisY, r: 5,
        class: "diagram-timeline-dot" }));
      entry.events.forEach((event, eventIndex) => {
        const y = axisY + 18 + eventIndex * 34;
        group.append(svg("rect", { x: x + 6, y, width: columnWidth - 30, height: 24, rx: 6,
          class: "diagram-shape diagram-timeline-event" }));
        const labelNode = svg("text", { x: x + 14, y: y + 16, class: "diagram-timeline-label" });
        labelNode.textContent = event.length > 22 ? `${event.slice(0, 21)}…` : event;
        group.append(labelNode);
      });
      element.append(group);
    });
    return element;
  }

  function parseGitGraph(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^gitGraph\b/i);
    if (header.index < 0) return null;
    const model = { type: "gitGraph", commits: [], branches: ["main"], current: "main" };
    const heads = new Map([["main", null]]);
    const byId = new Map();
    let counter = 0;
    const option = (textValue, key) => {
      const match = new RegExp(`${key}\\s*:\\s*"([^"]*)"`, "i").exec(textValue || "");
      return match ? cleanLabel(match[1]) : "";
    };
    const commit = (lineText, lineNo, branch, extraParents) => {
      counter += 1;
      const id = option(lineText, "id") || `c${counter}`;
      const message = option(lineText, "msg") || option(lineText, "tag") || "";
      const parents = [];
      if (heads.get(branch)) parents.push(heads.get(branch));
      for (const parent of extraParents || []) if (parent && !parents.includes(parent)) parents.push(parent);
      const item = { id, message, branch, parents, line: lineNo, order: counter - 1 };
      model.commits.push(item);
      byId.set(id, item);
      heads.set(branch, id);
      return item;
    };
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      if (/^commit\b/i.test(line)) { commit(line, lineNo, model.current); continue; }
      const branch = /^branch\s+("[^"]+"|[\w.-]+)/i.exec(line);
      if (branch) {
        const name = cleanLabel(branch[1]);
        if (!model.branches.includes(name)) model.branches.push(name);
        heads.set(name, heads.get(model.current) || null);
        model.current = name;
        continue;
      }
      const checkout = /^(?:checkout|switch)\s+("[^"]+"|[\w.-]+)/i.exec(line);
      if (checkout) {
        const name = cleanLabel(checkout[1]);
        if (!model.branches.includes(name)) model.branches.push(name);
        if (!heads.has(name)) heads.set(name, null);
        model.current = name;
        continue;
      }
      const merge = /^merge\s+("[^"]+"|[\w.-]+)/i.exec(line);
      if (merge) {
        const name = cleanLabel(merge[1]);
        commit(line, lineNo, model.current, [heads.get(name)]);
        continue;
      }
      const cherry = /^cherry-pick\s+(.+)/i.exec(line);
      if (cherry) {
        const picked = option(cherry[1], "id");
        const sourceCommit = byId.get(picked);
        const item = commit(line, lineNo, model.current);
        if (sourceCommit) item.message = sourceCommit.message;
        continue;
      }
      if (/^(options|accTitle|accDescr)\b/i.test(line)) continue;
    }
    return model.commits.length ? model : null;
  }

  function renderGitGraph(model) {
    const laneWidth = 74;
    const commitSpacing = 62;
    const width = Math.max(360, 80 + model.commits.length * commitSpacing);
    const height = Math.max(150, 60 + model.branches.length * laneWidth);
    const { element } = baseSvg({ width, height }, "Git graph");
    const lanes = new Map(model.branches.map((branch, index) => [branch, index]));
    const position = item => ({
      x: 50 + item.order * commitSpacing,
      y: 44 + (lanes.get(item.branch) || 0) * laneWidth,
    });
    for (const branch of model.branches) {
      const y = 44 + (lanes.get(branch) || 0) * laneWidth;
      element.append(svg("line", { x1: 30, y1: y, x2: width - 20, y2: y, class: "diagram-git-lane" }));
      const label = svg("text", { x: 8, y: y + 4, class: "diagram-git-branch" });
      label.textContent = branch;
      element.append(label);
    }
    const byId = new Map(model.commits.map(item => [item.id, item]));
    for (const item of model.commits) {
      const target = position(item);
      for (const parentId of item.parents) {
        const parent = byId.get(parentId);
        if (!parent) continue;
        const source = position(parent);
        element.append(svg("path", {
          d: source.y === target.y
            ? `M ${source.x} ${source.y} L ${target.x} ${target.y}`
            : `M ${source.x} ${source.y} C ${source.x + 28} ${source.y}, ${target.x - 28} ${target.y}, ${target.x} ${target.y}`,
          class: "diagram-edge",
        }));
      }
      const group = svg("g", diagramAttrs("commit", item.id, item.message || item.id,
        item.line, item.line));
      group.append(svg("circle", { cx: target.x, cy: target.y, r: 7,
        class: `diagram-git-commit${item.parents.length > 1 ? " merge" : ""}` }));
      const label = svg("text", { x: target.x, y: target.y + 22,
        class: "diagram-git-label", "text-anchor": "middle" });
      label.textContent = item.id;
      group.append(label);
      element.append(group);
    }
    return element;
  }

  function parseQuadrantChart(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^quadrantChart\b/i);
    if (header.index < 0) return null;
    const model = { type: "quadrant", title: "", xAxis: ["Low", "High"], yAxis: ["Low", "High"],
      quadrants: ["", "", "", ""], points: [] };
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const title = /^title\s+(.+)/i.exec(line);
      if (title) { model.title = cleanLabel(title[1]); continue; }
      const xaxis = /^x-axis\s+(.+?)\s*-->\s*(.+)$/i.exec(line);
      if (xaxis) { model.xAxis = [cleanLabel(xaxis[1]), cleanLabel(xaxis[2])]; continue; }
      const yaxis = /^y-axis\s+(.+?)\s*-->\s*(.+)$/i.exec(line);
      if (yaxis) { model.yAxis = [cleanLabel(yaxis[1]), cleanLabel(yaxis[2])]; continue; }
      const quadrant = /^quadrant-(\d)\s*(.*)$/i.exec(line);
      if (quadrant) { model.quadrants[Math.max(0, Math.min(3, Number(quadrant[1]) - 1))] = cleanLabel(quadrant[2]); continue; }
      const point = /^([^:]+):\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]\s*$/.exec(line);
      if (point) {
        model.points.push({ label: cleanLabel(point[1]), x: Math.max(0, Math.min(1, Number(point[2]) || 0)),
          y: Math.max(0, Math.min(1, Number(point[3]) || 0)), line: lineNo });
      }
    }
    return model;
  }

  function renderQuadrantChart(model) {
    const width = 520;
    const height = 440;
    const left = 70;
    const top = 50;
    const size = 320;
    const { element } = baseSvg({ width, height }, `Quadrant chart: ${model.title || "points"}`);
    if (model.title) {
      const title = svg("text", { x: 20, y: 24, class: "diagram-title" });
      title.textContent = model.title;
      element.append(title);
    }
    const x0 = left;
    const y0 = top;
    const midX = x0 + size / 2;
    const midY = y0 + size / 2;
    element.append(svg("rect", { x: x0, y: y0, width: size, height: size, rx: 6,
      class: "diagram-shape diagram-quadrant-box" }));
    element.append(svg("line", { x1: midX, y1: y0, x2: midX, y2: y0 + size, class: "diagram-gridline" }));
    element.append(svg("line", { x1: x0, y1: midY, x2: x0 + size, y2: midY, class: "diagram-gridline" }));
    const quadrantPosition = [[x0 + size * 0.75, y0 + size * 0.25], [x0 + size * 0.25, y0 + size * 0.25],
      [x0 + size * 0.25, y0 + size * 0.75], [x0 + size * 0.75, y0 + size * 0.75]];
    model.quadrants.forEach((label, index) => {
      if (!label) return;
      const textNode = svg("text", { x: quadrantPosition[index][0], y: quadrantPosition[index][1],
        class: "diagram-quadrant-label", "text-anchor": "middle" });
      textNode.textContent = label;
      element.append(textNode);
    });
    const xLabels = [svg("text", { x: x0, y: y0 + size + 22, class: "diagram-axis-label" }),
      svg("text", { x: x0 + size, y: y0 + size + 22, class: "diagram-axis-label", "text-anchor": "end" })];
    xLabels[0].textContent = model.xAxis[0]; xLabels[1].textContent = model.xAxis[1];
    const yLabels = [svg("text", { x: x0 - 12, y: y0 + size, class: "diagram-axis-label", "text-anchor": "end" }),
      svg("text", { x: x0 - 12, y: y0 + 10, class: "diagram-axis-label", "text-anchor": "end" })];
    yLabels[0].textContent = model.yAxis[0]; yLabels[1].textContent = model.yAxis[1];
    element.append(...xLabels, ...yLabels);
    for (const point of model.points) {
      const px = x0 + point.x * size;
      const py = y0 + (1 - point.y) * size;
      const group = svg("g", diagramAttrs("point", point.label, point.label, point.line, point.line));
      group.append(svg("circle", { cx: px, cy: py, r: 6, class: "diagram-quadrant-point" }));
      const label = svg("text", { x: px + 10, y: py - 6, class: "diagram-quadrant-point-label" });
      label.textContent = point.label;
      group.append(label);
      element.append(group);
    }
    return element;
  }

  function parseXyChart(source) {
    const lines = sourceLines(source);
    const header = headerLine(lines, /^xychart(?:-beta)?\b/i);
    if (header.index < 0) return null;
    const model = { type: "xy", title: "", xLabels: [], yTitle: "", yMin: 0, yMax: 0, series: [] };
    for (let index = header.index + 1; index < lines.length; index += 1) {
      const lineNo = index + 1;
      const line = lines[index].trim();
      if (!line || line.startsWith("%%")) continue;
      const title = /^title\s+(.+)/i.exec(line);
      if (title) { model.title = cleanLabel(title[1]); continue; }
      const xaxis = /^x-axis\s*\[([^\]]*)\]/i.exec(line);
      if (xaxis) { model.xLabels = xaxis[1].split(",").map(item => cleanLabel(item.replace(/^"|"$/g, ""))).filter(Boolean); continue; }
      const yaxis = /^y-axis\s*(?:"([^"]*)")?\s*(?:(-?\d+(?:\.\d+)?)\s*-->\s*(-?\d+(?:\.\d+)?))?/i.exec(line);
      if (yaxis) {
        if (yaxis[1]) model.yTitle = cleanLabel(yaxis[1]);
        if (yaxis[2] !== undefined) model.yMin = Number(yaxis[2]);
        if (yaxis[3] !== undefined) model.yMax = Number(yaxis[3]);
        continue;
      }
      const series = /^(bar|line)\s*(?:\[([^\]]*)\]|"([^"]*)"|([\d.,\s-]+))/i.exec(line);
      if (series) {
        const values = (series[2] || series[3] || series[4] || "").split(",").map(item => Number(item.trim())).filter(value => Number.isFinite(value));
        if (values.length) model.series.push({ kind: series[1].toLowerCase(), values, line: lineNo });
      }
    }
    return model.series.length ? model : null;
  }

  function renderXyChart(model) {
    const width = 560;
    const height = 360;
    const left = 56;
    const top = 48;
    const plotWidth = 470;
    const plotHeight = 240;
    const all = model.series.flatMap(series => series.values);
    const yMin = Math.min(model.yMin || 0, ...all);
    const yMax = Math.max(model.yMax || 0, ...all, yMin + 1);
    const count = Math.max(1, ...model.series.map(series => series.values.length));
    const { element } = baseSvg({ width, height }, `Chart: ${model.title || "series"}`);
    if (model.title) {
      const title = svg("text", { x: 20, y: 24, class: "diagram-title" });
      title.textContent = model.title;
      element.append(title);
    }
    element.append(svg("line", { x1: left, y1: top + plotHeight, x2: left + plotWidth, y2: top + plotHeight, class: "diagram-axis" }));
    element.append(svg("line", { x1: left, y1: top, x2: left, y2: top + plotHeight, class: "diagram-axis" }));
    if (model.yTitle) {
      const label = svg("text", { x: 16, y: top - 10, class: "diagram-axis-label" });
      label.textContent = model.yTitle;
      element.append(label);
    }
    const step = plotWidth / Math.max(1, count);
    model.xLabels.slice(0, count).forEach((labelText, index) => {
      const label = svg("text", { x: left + step * (index + 0.5), y: top + plotHeight + 20,
        class: "diagram-axis-label", "text-anchor": "middle" });
      label.textContent = labelText;
      element.append(label);
    });
    const scaleY = value => top + plotHeight - ((value - yMin) / (yMax - yMin)) * plotHeight;
    model.series.forEach((series, seriesIndex) => {
      if (series.kind === "bar") {
        series.values.forEach((value, index) => {
          const barWidth = Math.max(4, step * 0.55);
          const x = left + index * step + (step - barWidth) / 2;
          const y = scaleY(value);
          const group = svg("g", diagramAttrs("series", `bar-${seriesIndex}`, `${value}`, series.line, series.line));
          group.append(svg("rect", { x, y, width: barWidth, height: Math.max(1, top + plotHeight - y),
            rx: 2, class: `diagram-series-bar series-${seriesIndex % 6}` }));
          element.append(group);
        });
      } else {
        const points = series.values.map((value, index) => `${left + step * (index + 0.5)},${scaleY(value)}`).join(" ");
        const group = svg("g", diagramAttrs("series", `line-${seriesIndex}`, `line ${seriesIndex + 1}`,
          series.line, series.line));
        group.append(svg("polyline", { points, class: `diagram-series-line series-${seriesIndex % 6}` }));
        series.values.forEach((value, index) => {
          group.append(svg("circle", { cx: left + step * (index + 0.5), cy: scaleY(value), r: 4,
            class: `diagram-series-dot series-${seriesIndex % 6}` }));
        });
        element.append(group);
      }
    });
    return element;
  }

  function render(source) {
    const model = parse(source);
    if (!model) return null;
    try {
      if (model.type === "flowchart") return renderFlowchart(layoutFlowchart(model));
      if (model.type === "sequence") return renderSequence(layoutSequence(model));
      if (model.type === "pie") return renderPie(layoutPie(model));
      if (model.type === "class") return renderClassDiagram(model);
      if (model.type === "state") return renderStateDiagram(model);
      if (model.type === "er") return renderErDiagram(model);
      if (model.type === "gantt") return renderGantt(model);
      if (model.type === "journey") return renderJourney(model);
      if (model.type === "mindmap") return renderMindmap(model);
      if (model.type === "timeline") return renderTimeline(model);
      if (model.type === "gitGraph") return renderGitGraph(model);
      if (model.type === "quadrant") return renderQuadrantChart(model);
      if (model.type === "xy") return renderXyChart(model);
    } catch (error) {
      return null;
    }
    return null;
  }

  function parse(source) {
    const value = text(source).trim();
    if (!value) return null;
    if (/^(flowchart|graph)\b/i.test(value)) return parseFlowchart(value);
    if (/^sequenceDiagram\b/i.test(value)) return parseSequence(value);
    if (/^pie\b/i.test(value)) return parsePie(value);
    if (/^classDiagram\b/i.test(value)) return parseClassDiagram(value);
    if (/^stateDiagram(?:-v2)?\b/i.test(value)) return parseStateDiagram(value);
    if (/^erDiagram\b/i.test(value)) return parseErDiagram(value);
    if (/^gantt\b/i.test(value)) return parseGantt(value);
    if (/^journey\b/i.test(value)) return parseJourney(value);
    if (/^mindmap\b/i.test(value)) return parseMindmap(value);
    if (/^timeline\b/i.test(value)) return parseTimeline(value);
    if (/^gitGraph\b/i.test(value)) return parseGitGraph(value);
    if (/^quadrantChart\b/i.test(value)) return parseQuadrantChart(value);
    if (/^xychart(?:-beta)?\b/i.test(value)) return parseXyChart(value);
    return null;
  }

  /* Replace mermaid fences in rendered Markdown with a diagram and keep the
     source behind a disclosure, so copy and inspection still work. */
  function enhance(root) {
    if (!root || !root.querySelectorAll) return;
    for (const block of root.querySelectorAll(".code-block")) {
      if (block.dataset.enhanced) continue;
      const language = block.querySelector(".code-lang");
      const name = language ? language.textContent.trim().toLowerCase() : "";
      if (!["mermaid", "mmd", "mermaid.js"].includes(name)) continue;
      const code = block.querySelector("pre code");
      if (!code) continue;
      const element = render(code.textContent);
      if (!element) continue;
      block.dataset.enhanced = "true";
      const wrapper = document.createElement("div");
      wrapper.className = "diagram";
      wrapper.append(element);
      const details = document.createElement("details");
      details.className = "diagram-source";
      const summary = document.createElement("summary");
      summary.textContent = "Diagram source";
      const clone = block.cloneNode(true);
      clone.dataset.enhanced = "source";
      details.append(summary, clone);
      wrapper.append(details);
      block.replaceWith(wrapper);
    }
  }

  Studio.diagrams = {
    parse, render, enhance,
    layoutFlowchart, layoutSequence, layoutPie,
    edgeGeometry,
  };
})();
