"use strict";

/* Studio.agentOutput: classify tool output and clean reasoning for the agent
   panels.  Pure helpers over paths and text, so the IDE never has to guess
   twice and every lookup can be unit tested without a DOM. */
(function () {
  const Studio = window.Studio;
  const JSON_START = /^\s*[\[{]/;
  const HUNK_ROW = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/;

  const SHEBANGS = [
    [/^#!.*\b(?:python|python3)\b/, "python"],
    [/^#!.*\b(?:node|deno|bun)\b/, "javascript"],
    [/^#!.*\b(?:bash|dash|sh|zsh|fish|ksh)\b/, "shell"],
  ];

  /* Reasoning streams arrive in chunks, so sanitising each delta would miss a
     tag split across two events.  These patterns run on the accumulated text
     instead.  A closed call block is removed whole; an unclosed one is removed
     to the end because the model is still inside the envelope. */
  const REASONING_DSML = "[|｜]{1,2}\\s*DSML\\s*[|｜]{1,2}";
  const REASONING_MARKED = `(?:${REASONING_DSML}|DSML)`;
  const REASONING_MARK = `(?:${REASONING_DSML}\\s*)?`;
  const REASONING_NAMESPACE = "(?:[A-Za-z_][\\w.-]*:)?";
  const REASONING_KINDS = [
    "function_calls", "function_call", "tool_calls", "tool_call",
    "invoke", "parameter", "calls",
  ];
  const REASONING_BLOCKS = REASONING_KINDS.map(kind => new RegExp(
    `<\\s*${REASONING_MARK}${REASONING_NAMESPACE}${kind}\\b[^<>]*>`
    + `[\\s\\S]*?<\\s*\\/\\s*${REASONING_MARK}${REASONING_NAMESPACE}${kind}\\s*>`,
    "gi"));
  const REASONING_OPEN = REASONING_KINDS.map(kind => new RegExp(
    `<\\s*${REASONING_MARK}${REASONING_NAMESPACE}${kind}\\b[^<>]*>[\\s\\S]*$`, "i"));
  /* A marked envelope is protocol noise even when its element name is not one
     of the known call kinds.  Remove closed pairs first, then an unclosed
     opening tag to the end, then any orphan tag. */
  const REASONING_MARKED_BLOCK = new RegExp(
    `<\\s*${REASONING_MARKED}[^<>]*>[\\s\\S]*?<\\s*\\/\\s*${REASONING_MARKED}[^<>]*>`, "gi");
  const REASONING_MARKED_OPEN = new RegExp(
    `<\\s*${REASONING_MARKED}[^<>]*>[\\s\\S]*$`, "i");
  const REASONING_MARKED_TAG = new RegExp(
    `<\\s*\\/?\\s*${REASONING_MARKED}[^<>]*>`, "gi");
  const REASONING_TAG = new RegExp(
    `<\\s*\\/?\\s*${REASONING_MARK}${REASONING_NAMESPACE}`
    + "(?:function_calls|function_call|tool_calls|tool_call|invoke|parameter|calls)"
    + "\\b[^<>]*>", "gi");
  const REASONING_BARE_CLOSER = /<\s*\/\s*(?:[|｜]{2}\s*)?DSML(?:[|｜]{2})?\s*>/gi;
  const REASONING_MARKER = /[ \t]*[|｜]{1,2}[ \t]*DSML[ \t]*[|｜]{1,2}[ \t]*/gi;
  const REASONING_RESIDUE = /(?:\s*(?:<\s*\/?\s*)?[|｜]{2}\s*DSML\s*[|｜]{2}\s*(?:parameter\s*)?[<>/]*)+$/gim;
  const REASONING_TRUNCATED = /<[^<>]{0,80}(?:dsml|invoke|parameter|tool_call|function_call|calls)[^<>]{0,80}$/i;
  const REASONING_PARTIAL = new RegExp(
    `[ \\t]*<[^<>\\n]{0,160}(?:${REASONING_DSML}|\\b(?:function_calls?|tool_calls?|invoke|parameter|calls)\\b)[^<>\\n]*$`,
    "i");
  /* A code span may quote the model's own call envelope.  Detect that before
     protecting code, so the whole span is removed instead of letting an
     unclosed tag inside it swallow the prose that follows. */
  const REASONING_CALL_TEST = new RegExp(
    `<\\s*\\/?\\s*(?:${REASONING_DSML}\\s*)?${REASONING_NAMESPACE}`
    + "(?:function_calls|function_call|tool_calls|tool_call|invoke|parameter|calls)\\b"
    + `|${REASONING_DSML}`
    + "|<\\s*[^<>]{0,40}dsml"
    + "|<｜tool\\u2581", "i");
  const REASONING_CODE = /```[\s\S]*?```|`[^`\n]+`/g;
  const REASONING_CODE_TOKEN = "\u0000REASONING_CODE_%d\u0000";
  const V31_BLOCK = /<｜tool\u2581calls\u2581begin｜>[\s\S]*?(?:<｜tool\u2581calls\u2581end｜>|$)/gi;
  const V31_TOKEN = /<｜tool\u2581(?:calls|call|sep)\u2581(?:begin|end)｜>/gi;

  function sanitiseReasoning(value) {
    let text = String(value || "");
    if (!text) return "";
    if (!/dsml|invoke|parameter|tool_calls?|function_calls?|calls|｜tool/i.test(text)) {
      return text.trim();
    }
    // Call markup is noise in a thought row even when it is inside backticks;
    // ordinary code and prose are kept.
    text = text.replace(REASONING_CODE, block => {
      if (!REASONING_CALL_TEST.test(block)) return block;
      return block.startsWith("```") ? "" : " ";
    });
    const code = [];
    text = text.replace(REASONING_CODE, block => {
      code.push(block);
      return REASONING_CODE_TOKEN.replace("%d", String(code.length - 1));
    });
    text = text.replace(V31_BLOCK, "").replace(V31_TOKEN, "");
    for (let pass = 0; pass < 4; pass += 1) {
      const next = text.replace(REASONING_MARKED_BLOCK, "");
      if (next === text) break;
      text = next;
    }
    text = text.replace(REASONING_MARKED_OPEN, "");
    for (const pattern of REASONING_BLOCKS) text = text.replace(pattern, "");
    for (const pattern of REASONING_OPEN) text = text.replace(pattern, "");
    text = text.replace(REASONING_MARKED_TAG, "")
      .replace(REASONING_TAG, "")
      .replace(REASONING_BARE_CLOSER, "")
      .replace(REASONING_TRUNCATED, "")
      .replace(REASONING_PARTIAL, "")
      .replace(REASONING_RESIDUE, "")
      .replace(REASONING_MARKER, " ");
    code.forEach((block, index) => {
      text = text.replace(REASONING_CODE_TOKEN.replace("%d", String(index)), () => block);
    });
    return text.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  }

  /* A live reasoning row is sanitised on every paint while the raw text is
     unchanged between deltas.  Cache the last few exact inputs so re-rendering a
     finished thought row is a map lookup, never a stack of regex passes. */
  const REASONING_CACHE = new Map();
  const REASONING_CACHE_LIMIT = 32;
  const REASONING_CACHE_BYTES = 65536;

  function reasoningText(value) {
    const text = String(value || "");
    if (!text) return "";
    const cached = REASONING_CACHE.get(text);
    if (cached !== undefined) {
      REASONING_CACHE.delete(text);
      REASONING_CACHE.set(text, cached);
      return cached;
    }
    const result = sanitiseReasoning(text);
    if (text.length <= REASONING_CACHE_BYTES) {
      if (REASONING_CACHE.size >= REASONING_CACHE_LIMIT) {
        REASONING_CACHE.delete(REASONING_CACHE.keys().next().value);
      }
      REASONING_CACHE.set(text, result);
    }
    return result;
  }

  /* A unified diff is unambiguous: at least one hunk header, or both file
     headers.  Scanning a bounded prefix keeps a huge log from costing a full
     pass just to answer a yes/no question. */
  function isDiff(value) {
    const text = String(value || "");
    if (!text) return false;
    let fileHeaders = 0;
    let start = 0;
    let line = 0;
    while (line < 120) {
      const newline = text.indexOf("\n", start);
      const end = newline < 0 ? text.length : newline;
      if (end - start >= 3) {
        if (text.startsWith("@@ ", start)) return true;
        if (text.startsWith("--- ", start) || text.startsWith("+++ ", start)) {
          fileHeaders += 1;
          if (fileHeaders >= 2) return true;
        }
      }
      if (newline < 0) break;
      start = newline + 1;
      line += 1;
    }
    return fileHeaders >= 2;
  }

  function diffWalker() {
    /* A unified diff is only ambiguous between a file header and body text
       that begins "---" or "+++".  Hunk headers carry exact line counts, so
       consume the body by those counts and the next file's headers are
       recognisable again. */
    let inHunk = false;
    let oldLeft = 0;
    let newLeft = 0;
    return function kind(line) {
      const text = line === null || line === undefined ? "" : String(line);
      if (text.charCodeAt(0) === 64) {
        const header = HUNK_ROW.exec(text);
        if (header) {
          oldLeft = header[2] === undefined ? 1 : Number(header[2]);
          newLeft = header[4] === undefined ? 1 : Number(header[4]);
          inHunk = oldLeft > 0 || newLeft > 0;
          return "hunk";
        }
      }
      if (!inHunk) {
        return text.startsWith("--- ") || text.startsWith("+++ ") ? "meta" : "";
      }
      const first = text.charCodeAt(0);
      let result = "";
      if (first === 43) {
        result = "add";
        newLeft -= 1;
      } else if (first === 45) {
        result = "del";
        oldLeft -= 1;
      } else if (first === 32) {
        oldLeft -= 1;
        newLeft -= 1;
      } else if (first !== 92) {
        inHunk = false;
        return "";
      }
      if (oldLeft <= 0 && newLeft <= 0) inHunk = false;
      return result;
    };
  }

  function diffStats(value) {
    const text = String(value || "");
    let added = 0;
    let removed = 0;
    let oldLeft = 0;
    let newLeft = 0;
    let inHunk = false;
    let start = 0;
    const length = text.length;
    while (true) {
      const newline = text.indexOf("\n", start);
      const end = newline < 0 ? length : newline;
      if (end > start && text.charCodeAt(start) === 64) {
        const header = HUNK_ROW.exec(text.slice(start, end));
        if (header) {
          oldLeft = header[2] === undefined ? 1 : Number(header[2]);
          newLeft = header[4] === undefined ? 1 : Number(header[4]);
          inHunk = oldLeft > 0 || newLeft > 0;
          if (newline < 0) break;
          start = newline + 1;
          continue;
        }
      }
      if (inHunk) {
        const first = end > start ? text.charCodeAt(start) : -1;
        if (first === 43) {
          added += 1;
          newLeft -= 1;
        } else if (first === 45) {
          removed += 1;
          oldLeft -= 1;
        } else if (first === 32) {
          oldLeft -= 1;
          newLeft -= 1;
        } else if (first !== 92) {
          inHunk = false;
        }
        if (oldLeft <= 0 && newLeft <= 0) inHunk = false;
      }
      if (newline < 0) break;
      start = newline + 1;
    }
    return { added, removed };
  }

  /* Rows for the editor-style inline diff: header rows, then numbered context
     rows around each addition and deletion.  Keeping the parser here makes the
     line arithmetic testable without a DOM. */
  function diffRows(value, limit = 500) {
    const rows = [];
    const source = String(value || "");
    const maxRows = Math.max(0, Math.floor(Number(limit)));
    if (!maxRows) return rows;
    let end = source.length;
    if (end > 0 && source.charCodeAt(end - 1) === 10) end -= 1;
    let oldLine = 0;
    let newLine = 0;
    let oldLeft = 0;
    let newLeft = 0;
    let inHunk = false;
    let start = 0;
    let count = 0;
    while (count < maxRows) {
      const newline = source.indexOf("\n", start);
      const lineEnd = newline < 0 || newline > end ? end : newline;
      const line = source.slice(start, lineEnd);
      const first = lineEnd > start ? source.charCodeAt(start) : 0;
      count += 1;
      if (first === 64) {
        const header = HUNK_ROW.exec(line);
        if (header) {
          oldLine = Number(header[1]);
          newLine = Number(header[3]);
          oldLeft = header[2] === undefined ? 1 : Number(header[2]);
          newLeft = header[4] === undefined ? 1 : Number(header[4]);
          inHunk = oldLeft > 0 || newLeft > 0;
          rows.push({ kind: "hunk", text: line });
          if (lineEnd >= end) break;
          start = lineEnd + 1;
          continue;
        }
      }
      if (!inHunk) {
        const meta = line.startsWith("--- ") || line.startsWith("+++ ");
        rows.push({ kind: meta ? "meta" : "", text: line });
        if (lineEnd >= end) break;
        start = lineEnd + 1;
        continue;
      }
      if (first === 92) {
        rows.push({ kind: "meta", text: line });
        if (lineEnd >= end) break;
        start = lineEnd + 1;
        continue;
      }
      if (first === 43) {
        rows.push({ kind: "add", new: newLine, text: line.slice(1) });
        newLine += 1;
        newLeft -= 1;
      } else if (first === 45) {
        rows.push({ kind: "del", old: oldLine, text: line.slice(1) });
        oldLine += 1;
        oldLeft -= 1;
      } else if (first === 32 || lineEnd === start) {
        rows.push({ kind: "context", old: oldLine, new: newLine, text: line.slice(1) });
        oldLine += 1;
        newLine += 1;
        oldLeft -= 1;
        newLeft -= 1;
      } else {
        inHunk = false;
        rows.push({ kind: "", text: line });
        if (lineEnd >= end) break;
        start = lineEnd + 1;
        continue;
      }
      if (oldLeft <= 0 && newLeft <= 0) inHunk = false;
      if (lineEnd >= end) break;
      start = lineEnd + 1;
    }
    return rows;
  }

  function looksJson(text) {
    const trimmed = String(text || "").trim();
    if (!trimmed || trimmed.length > 200000) return false;
    if (!JSON_START.test(trimmed)) return false;
    if (!trimmed.endsWith("}") && !trimmed.endsWith("]")) return false;
    try {
      JSON.parse(trimmed);
      return true;
    } catch (error) {
      return false;
    }
  }

  /* Conservative content sniffing for output that carries no path.  A wrong
     guess only costs a colourless block, while a right one makes shell logs,
     JSON results and pasted snippets readable. */
  function guessLanguage(value) {
    const text = String(value || "");
    const trimmed = text.trimStart();
    if (!trimmed) return "text";
    if (isDiff(text)) return "diff";
    if (looksJson(text)) return "json";
    for (const [pattern, language] of SHEBANGS) {
      if (pattern.test(trimmed)) return language;
    }
    if (/^(?:<\?xml\b|<!doctype html\b|<html\b)/i.test(trimmed)) return "markup";
    if (/^(?:SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|WITH)\b/i.test(trimmed)) return "sql";
    if (/^def\s+\w+\s*\([^)]*\)\s*(?:->[^:]+)?:/m.test(trimmed)) return "python";
    if (/^(?:class\s+\w+.*:|from\s+\w+\s+import\s|import\s+\w+$)/m.test(trimmed)) return "python";
    if (/\b(?:const|let|var)\s+[\w$]+\s*=|=>|^\s*(?:async\s+)?function\s+\w+\s*\(/m.test(trimmed)) {
      return "javascript";
    }
    if (/^package\s+\w+$/m.test(trimmed) || /^func\s+\w+\s*\(/m.test(trimmed)) return "go";
    if (/\bfn\s+\w+\s*\(/.test(trimmed) && /\b(?:let\s+mut|impl|trait)\b/.test(trimmed)) return "rust";
    if (/^#include\s*[<"]/m.test(trimmed)) return "c";
    return "text";
  }

  /* Prefer an explicit grammar, then the file extension, then the content. */
  function languageFor(path, hint, value) {
    const highlighter = Studio.highlight;
    if (highlighter) {
      for (const label of [hint, ""]) {
        const grammar = highlighter.resolve(label || "", path || "");
        if (grammar && grammar !== "text" && highlighter.hasGrammar(grammar)) return grammar;
      }
    }
    return guessLanguage(value);
  }

  function classify(value, options = {}) {
    const text = typeof value === "string" ? value
      : value === null || value === undefined ? "" : JSON.stringify(value, null, 2);
    if (isDiff(text)) return { kind: "diff", language: "diff", text, stats: diffStats(text) };
    if (looksJson(text)) return { kind: "code", language: "json", text };
    const language = languageFor(options.path, options.language, text);
    return { kind: language === "text" ? "text" : "code", language, text };
  }

  Studio.agentOutput = {
    classify, diffRows, diffStats, diffWalker, guessLanguage, isDiff, languageFor, reasoningText,
  };
})();
