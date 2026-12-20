"use strict";

/* Studio.highlight: dependency-free, stateful syntax highlighting for the IDE.
   The tokenizer works one line at a time and returns the lexer state for the
   next line, so the editor can store checkpoints and only scan what is visible.
   It produces token ranges only; editor.js turns them into DOM nodes.  No
   grammar definitions contain code, and nothing here touches the network. */
(function () {
  const Studio = window.Studio = window.Studio || {};

  function words(text) {
    return new Set(String(text || "").split(/\s+/).filter(Boolean));
  }

  function sticky(source) {
    return new RegExp(source, "y");
  }

  const IDENTIFIER = sticky("[A-Za-z_$\\u00c0-\\uffff][\\w$\\u00c0-\\uffff]*");
  const NUMBER = sticky("(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\\d[\\d_]*(?:\\.[\\d_]+)?(?:[eE][+-]?\\d+)?)(?:[uUlLfFdDnN]|_?[A-Za-z]\\w*)?");
  const OPERATORS = "+-*/%=<>!&|^~?:@";
  const FUNCTION_DECLARATIONS = new Set(["def", "function", "fn", "func", "fun", "proc", "sub", "method"]);

  /* Character-class tables: the generic scanner runs once per character, so a
     typed-array lookup beats a regex test or a string allocation on every step. */
  const ASCII_SPACE = new Uint8Array(128);
  const ASCII_OPERATOR = new Uint8Array(128);
  const ASCII_WORD = new Uint8Array(128);
  const ASCII_IDENTIFIER_START = new Uint8Array(128);
  for (const code of [9, 10, 11, 12, 13, 32]) ASCII_SPACE[code] = 1;
  for (let index = 0; index < OPERATORS.length; index += 1) ASCII_OPERATOR[OPERATORS.charCodeAt(index)] = 1;
  for (const code of [36, 95]) ASCII_WORD[code] = 1;
  for (let code = 48; code <= 57; code += 1) ASCII_WORD[code] = 1;
  for (let code = 65; code <= 90; code += 1) { ASCII_WORD[code] = 1; ASCII_IDENTIFIER_START[code] = 1; }
  for (let code = 97; code <= 122; code += 1) { ASCII_WORD[code] = 1; ASCII_IDENTIFIER_START[code] = 1; }
  ASCII_IDENTIFIER_START[36] = 1;
  ASCII_IDENTIFIER_START[95] = 1;
  const NON_ASCII_SPACE = /\s/;

  function isSpaceAt(text, index) {
    const code = text.charCodeAt(index);
    return code < 128 ? ASCII_SPACE[code] === 1 : NON_ASCII_SPACE.test(text[index]);
  }

  function isWordCode(code) {
    return code < 128 && ASCII_WORD[code] === 1;
  }

  function isIdentifierStartCode(code) {
    return code < 128 ? ASCII_IDENTIFIER_START[code] === 1 : code >= 0xC0 && code <= 0xFFFF;
  }

  function isNameStartCode(code) {
    return code === 95 || (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
  }

  function isDigitCode(code) {
    return code >= 48 && code <= 57;
  }

  function isUpperCode(code) {
    return code >= 65 && code <= 90;
  }

  function isOperatorCode(code) {
    return code < 128 && ASCII_OPERATOR[code] === 1;
  }

  const STRINGS = [
    { open: '"', close: '"', escape: "\\", multiline: false },
    { open: "'", close: "'", escape: "\\", multiline: false },
  ];
  const QUOTE_SPECS = {
    '"': { close: '"', escape: "\\" },
    "'": { close: "'", escape: "\\" },
    "`": { close: "`", escape: "\\" },
  };
  const LIFETIME = /'[A-Za-z_]\w*/y;
  const SYMBOL = /:[A-Za-z_]\w*[?!=]?/y;
  const PREPROCESSOR = /#\s*[A-Za-z_]\w*/y;
  const PREPROCESSOR_HEADER = /\s*([<"][^>"\n]*[>"])/y;
  const ENTITY = /&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);/g;
  const TAG_NAME = /[A-Za-z][\w:.-]*/y;
  const TAG_VALUE = /[^\s>]+/y;
  const TAG_ATTRIBUTE = /[^\s=/>]+/y;
  const CSS_AT = /@[A-Za-z-]+/y;
  const CSS_VARIABLE = /\$[A-Za-z_][\w-]*/y;
  const CSS_IMPORTANT = /!important\b/iy;
  const CSS_ID = /#[A-Za-z_-][\w-]*/y;
  const CSS_IDENTIFIER = /[A-Za-z_-][\w-]*/y;
  const JSX_NAME = /[A-Za-z_$][\w$.:-]*/y;
  const JSX_ATTRIBUTE = /[A-Za-z_$@:][\w$@:.-]*/y;
  const YAML_TAG = /[&*!][\w.:-]*/y;
  const YAML_WORD = /[^\s,#\[\]{}]+/y;
  const YAML_KEY = /([^#\n][^:\n]*?):(?=\s|$)/y;
  const YAML_CONSTANT = /^(?:true|false|null|~|yes|no|on|off)$/i;
  const YAML_NUMBER = /^[+-]?(?:\d[\d_]*(?:\.\d+)?|\.\d+)$/;
  const INLINE_SPECIAL = /[\\`\[!<*_~hH]/g;

  function strings(list) {
    return (list || STRINGS).slice().sort((left, right) => right.open.length - left.open.length);
  }

  function makeGrammar(config) {
    const lower = values => config.caseInsensitive
      ? new Set([...values].map(value => value.toLowerCase()))
      : values;
    const stringSpecs = strings(config.strings);
    const lineComments = config.lineComments || [];
    const blockComments = config.blockComments || [];
    return {
      id: config.id,
      label: config.label || config.id,
      lineComments,
      lineComment: config.lineComment === undefined ? lineComments[0] || null : config.lineComment,
      blockComments,
      strings: stringSpecs,
      /* First code unit of every opener; most characters are rejected by one
         table lookup instead of walking every string/comment marker. */
      stringStarts: new Set(stringSpecs.map(spec => spec.open.charCodeAt(0))),
      lineCommentStarts: new Set(lineComments.map(marker => marker.charCodeAt(0))),
      blockCommentStarts: new Set(blockComments.map(pair => pair[0].charCodeAt(0))),
      keywords: lower(words(config.keywords)),
      types: lower(words(config.types)),
      constants: lower(words(config.constants)),
      builtins: lower(words(config.builtins)),
      identifier: config.identifier || IDENTIFIER,
      number: config.number || NUMBER,
      variable: config.variable ? sticky(config.variable) : null,
      annotation: config.annotation ? sticky(config.annotation) : null,
      symbols: Boolean(config.symbols),
      preprocessor: Boolean(config.preprocessor),
      attributes: Boolean(config.attributes),
      lifetimes: Boolean(config.lifetimes),
      propertyKeys: Boolean(config.propertyKeys),
      assignmentKeys: Boolean(config.assignmentKeys),
      functionCalls: config.functionCalls !== false,
      dottedProperties: config.dottedProperties !== false,
      hashNeedsSpace: Boolean(config.hashNeedsSpace),
      caseInsensitive: Boolean(config.caseInsensitive),
      capitalized: config.capitalized || null,
      scan: config.scan || null,
      template: Boolean(config.template),
      lineCommentWrap: config.lineCommentWrap || null,
    };
  }

  function findStringEnd(text, from, spec) {
    let index = from;
    const close = spec.close;
    /* Single-character delimiters cover nearly every string: compare code units
       instead of calling startsWith for every character. */
    const closeCode = close.length === 1 ? close.charCodeAt(0) : -1;
    const escapeCode = spec.escape && spec.escape.length === 1 ? spec.escape.charCodeAt(0) : -1;
    while (index < text.length) {
      const code = text.charCodeAt(index);
      if (spec.doubleClose && closeCode >= 0 && code === closeCode && text.charCodeAt(index + 1) === closeCode) {
        index += 2;
        continue;
      }
      if (escapeCode >= 0 && code === escapeCode) {
        index += 2;
        continue;
      }
      if (closeCode >= 0) {
        if (code === closeCode) return index + 1;
      } else if (text.startsWith(close, index)) {
        return index + close.length;
      }
      index += 1;
    }
    return -1;
  }

  function stringAt(text, index, grammar) {
    for (const spec of grammar.strings) {
      if (text.startsWith(spec.open, index)) return spec;
    }
    return null;
  }

  function blockAt(text, index, grammar) {
    for (const pair of grammar.blockComments) {
      if (text.startsWith(pair[0], index)) return { open: pair[0], close: pair[1] };
    }
    return null;
  }

  function lineCommentAt(text, index, grammar) {
    for (const marker of grammar.lineComments) {
      if (!text.startsWith(marker, index)) continue;
      if (marker === "#" && grammar.hashNeedsSpace && index > 0 && !isSpaceAt(text, index - 1)) continue;
      return marker;
    }
    return null;
  }

  function previousWord(text, index) {
    let cursor = index - 1;
    while (cursor >= 0 && isSpaceAt(text, cursor)) cursor -= 1;
    const end = cursor + 1;
    while (cursor >= 0 && isWordCode(text.charCodeAt(cursor))) cursor -= 1;
    return text.slice(cursor + 1, end);
  }

  const NEXT = { char: "", index: 0 };

  function nextSignificant(text, index) {
    let cursor = index;
    while (cursor < text.length && isSpaceAt(text, cursor)) cursor += 1;
    NEXT.char = text[cursor] || "";
    NEXT.index = cursor;
    return NEXT;
  }

  function pushToken(tokens, start, end, type) {
    if (end > start) tokens.push({ start, end, type });
  }

  /* The generic scanner covers every language whose grammar is comments,
     strings, numbers, identifiers and a keyword list. */
  function scanGeneric(text, state, grammar) {
    const tokens = [];
    let index = 0;
    const length = text.length;

    if (state && state.kind === "comment") {
      const end = text.indexOf(state.close);
      if (end < 0) {
        pushToken(tokens, 0, length, "comment");
        return { tokens, state };
      }
      pushToken(tokens, 0, end + state.close.length, "comment");
      index = end + state.close.length;
      state = null;
    } else if (state && state.kind === "string") {
      const end = findStringEnd(text, 0, state);
      if (end < 0) {
        pushToken(tokens, 0, length, "string");
        return { tokens, state };
      }
      pushToken(tokens, 0, end, "string");
      index = end;
      state = null;
    } else if (state && state.kind === "template") {
      const resumed = scanTemplate(text, 0, grammar, tokens, state);
      index = resumed.index;
      state = resumed.state;
      if (state) return { tokens, state };
    } else if (state) {
      state = null;
    }

    if (grammar.preprocessor) {
      while (index < length && isSpaceAt(text, index)) index += 1;
      if (text.charCodeAt(index) === 35) {
        PREPROCESSOR.lastIndex = index;
        const match = PREPROCESSOR.exec(text);
        if (match) {
          pushToken(tokens, index, index + match[0].length, "meta");
          index += match[0].length;
          PREPROCESSOR_HEADER.lastIndex = index;
          const header = PREPROCESSOR_HEADER.exec(text);
          if (header) {
            const start = index + header[0].indexOf(header[1]);
            pushToken(tokens, start, start + header[1].length, "string");
            index = start + header[1].length;
          }
        }
      }
    }

    while (index < length) {
      const code = text.charCodeAt(index);

      if (code < 128 ? ASCII_SPACE[code] === 1 : isSpaceAt(text, index)) {
        index += 1;
        continue;
      }

      if (grammar.attributes && code === 35 && (text[index + 1] === "[" || (text[index + 1] === "!" && text[index + 2] === "["))) {
        const end = text.indexOf("]", index);
        if (end < 0) {
          pushToken(tokens, index, length, "meta");
          return { tokens, state: null };
        }
        pushToken(tokens, index, end + 1, "meta");
        index = end + 1;
        continue;
      }

      if (grammar.blockCommentStarts.has(code)) {
        const block = blockAt(text, index, grammar);
        if (block) {
          const end = text.indexOf(block.close, index + block.open.length);
          if (end < 0) {
            pushToken(tokens, index, length, "comment");
            return { tokens, state: { kind: "comment", close: block.close } };
          }
          pushToken(tokens, index, end + block.close.length, "comment");
          index = end + block.close.length;
          continue;
        }
      }

      if (grammar.lineCommentStarts.has(code) && lineCommentAt(text, index, grammar)) {
        pushToken(tokens, index, length, "comment");
        break;
      }

      if (grammar.annotation) {
        grammar.annotation.lastIndex = index;
        const match = grammar.annotation.exec(text);
        if (match) {
          pushToken(tokens, index, index + match[0].length, "meta");
          index += match[0].length;
          continue;
        }
      }

      if (grammar.variable) {
        grammar.variable.lastIndex = index;
        const match = grammar.variable.exec(text);
        if (match) {
          pushToken(tokens, index, index + match[0].length, "variable");
          index += match[0].length;
          continue;
        }
      }

      if (grammar.lifetimes && code === 39 && isNameStartCode(text.charCodeAt(index + 1))) {
        LIFETIME.lastIndex = index;
        const lifetime = LIFETIME.exec(text);
        if (lifetime && text[lifetime.index + lifetime[0].length] !== "'") {
          pushToken(tokens, index, index + lifetime[0].length, "type");
          index += lifetime[0].length;
          continue;
        }
      }

      if (grammar.template && code === 96) {
        const template = scanTemplate(text, index, grammar, tokens, null);
        index = template.index;
        if (template.state) return { tokens, state: template.state };
        continue;
      }

      if (grammar.stringStarts.has(code)) {
        const spec = stringAt(text, index, grammar);
        if (spec) {
          const start = index;
          const end = findStringEnd(text, index + spec.open.length, spec);
          if (end < 0) {
            pushToken(tokens, start, length, "string");
            return {
              tokens,
              state: spec.multiline
                ? { kind: "string", close: spec.close, escape: spec.escape, doubleClose: spec.doubleClose }
                : null,
            };
          }
          const next = nextSignificant(text, end);
          const key = (grammar.propertyKeys && next.char === ":")
            || (grammar.assignmentKeys && next.char === "=" && text[next.index + 1] !== "=");
          pushToken(tokens, start, end, key ? "property" : "string");
          index = end;
          continue;
        }
      }

      if (grammar.symbols && code === 58 && isNameStartCode(text.charCodeAt(index + 1))
          && (index === 0 || (!isWordCode(text.charCodeAt(index - 1)) && text[index - 1] !== ":"))) {
        SYMBOL.lastIndex = index;
        const symbol = SYMBOL.exec(text);
        if (symbol) {
          pushToken(tokens, index, index + symbol[0].length, "constant");
          index += symbol[0].length;
          continue;
        }
      }

      if (isDigitCode(code) || (code === 46 && isDigitCode(text.charCodeAt(index + 1)))) {
        grammar.number.lastIndex = index;
        const number = grammar.number.exec(text);
        if (number) {
          pushToken(tokens, index, index + number[0].length, "number");
          index += number[0].length;
          continue;
        }
      }

      if (isIdentifierStartCode(code)) {
        /* The built-in identifier grammar is ASCII plus U+00C0-U+FFFF, so scan
           the tail directly instead of running a sticky regex per word. */
        let end = index + 1;
        while (end < length) {
          const next = text.charCodeAt(end);
          if (next < 128 ? ASCII_WORD[next] !== 1 : next < 0xC0) break;
          end += 1;
        }
        const word = text.slice(index, end);
        const key = grammar.caseInsensitive ? word.toLowerCase() : word;
        let type = null;
        if (grammar.keywords.has(key)) type = "keyword";
        else if (grammar.types.has(key)) type = "type";
        else if (grammar.constants.has(key)) type = "constant";
        else if (grammar.builtins.has(key)) type = "builtin";
        if (!type) {
          const next = nextSignificant(text, end);
          const previous = text.charCodeAt(index - 1);
          if (grammar.functionCalls && next.char === "(") type = "function";
          else if (grammar.dottedProperties && previous === 46) type = "property";
          else if ((grammar.propertyKeys && next.char === ":")
            || (grammar.assignmentKeys && next.char === "=" && text[next.index + 1] !== "=")) type = "property";
          else if (grammar.capitalized === "type" && isUpperCode(word.charCodeAt(0))) type = "type";
          else if (grammar.capitalized === "variable"
            && (isUpperCode(word.charCodeAt(0)) || word.charCodeAt(0) === 95)) type = "variable";
        }
        if (!type && grammar.functionCalls && index > 0 && isSpaceAt(text, index - 1)
            && FUNCTION_DECLARATIONS.has(previousWord(text, index))) {
          type = "function";
        }
        pushToken(tokens, index, end, type);
        index = end;
        continue;
      }

      if (isOperatorCode(code)) {
        let end = index + 1;
        while (end < length && isOperatorCode(text.charCodeAt(end))) end += 1;
        pushToken(tokens, index, end, "operator");
        index = end;
        continue;
      }

      index += 1;
    }

    return { tokens, state: null };
  }

  /* -- nested languages ----------------------------------------------------- */

  /* A nested scan runs the embedded grammar on a slice and shifts its token
     ranges back into the parent line.  State is threaded through so an HTML
     script, a Markdown fence or a tagged JS template can span lines. */
  function scanNested(text, from, to, grammar, state, tokens) {
    if (!grammar || to <= from) return state || null;
    const chunk = text.slice(from, to);
    const scan = grammar.scan || scanGeneric;
    const inner = scan(chunk, state || null, grammar);
    for (const token of inner.tokens) {
      const start = token.start + from;
      const end = Math.min(token.end + from, to);
      if (end <= start) continue;
      token.start = start;
      token.end = end;
      tokens.push(token);
    }
    return inner.state || null;
  }

  const EMBEDDED_TAGS = {
    html: "markup", htm: "markup", xml: "markup", svg: "markup", vue: "markup",
    css: "css", scss: "scss", sass: "scss", less: "scss",
    sql: "sql", json: "json", jsonc: "jsonc", graphql: "graphql", gql: "graphql",
    md: "markdown", markdown: "markdown", yaml: "yaml", yml: "yaml",
    sh: "shell", bash: "shell", zsh: "shell", python: "python", py: "python",
    go: "go", rust: "rust", java: "java", ruby: "ruby", php: "php",
  };

  function tagGrammar(tag) {
    const id = EMBEDDED_TAGS[String(tag || "").toLowerCase()];
    return id ? GRAMMARS[id] : null;
  }

  function nestedAttributeGrammar(name) {
    const lower = String(name || "").toLowerCase();
    if (lower === "style") return GRAMMARS.css;
    if (lower.startsWith("on") || lower.startsWith("@") || lower.startsWith("x-on:")
        || lower.startsWith("v-on:") || lower.startsWith("[on")) return GRAMMARS.javascript;
    return null;
  }

  /* The closing brace of a template interpolation or JSX expression.  Strings
     and nested braces are skipped; regex literals are deliberately treated as
     ordinary text so a slash can never strand the scan. */
  function findExpressionEnd(text, from) {
    let depth = 0;
    let index = from;
    while (index < text.length) {
      const char = text[index];
      if (char === "\\") {
        index += 2;
        continue;
      }
      if (char === '"' || char === "'" || char === "`") {
        const close = char;
        index += 1;
        while (index < text.length) {
          if (text[index] === "\\") {
            index += 2;
            continue;
          }
          if (text[index] === close) {
            index += 1;
            break;
          }
          index += 1;
        }
        continue;
      }
      if (char === "{") {
        depth += 1;
        index += 1;
        continue;
      }
      if (char === "}") {
        if (depth === 0) return index;
        depth -= 1;
        index += 1;
        continue;
      }
      index += 1;
    }
    return -1;
  }

  function scanExpression(text, from, to, grammar, tokens) {
    if (to <= from) return;
    const scan = (grammar && grammar.scan) || scanGeneric;
    const base = grammar || GRAMMARS.javascript;
    const inner = scan(text.slice(from, to), null, base);
    for (const token of inner.tokens) {
      token.start += from;
      token.end = Math.min(token.end + from, to);
      tokens.push(token);
    }
  }

  /* A JavaScript template literal.  Tagged templates (html`…`, css`…`, sql`…`)
     recursively highlight their content with that grammar; every template
     highlights ${…} as JavaScript and keeps its state across lines. */
  function scanTemplate(text, index, grammar, tokens, saved) {
    const tag = saved ? saved.tag : previousWord(text, index).toLowerCase();
    const nested = tagGrammar(tag);
    let inner = saved ? saved.inner || null : null;
    let phase = saved ? saved.phase || "content" : "content";
    const length = text.length;
    if (!saved) {
      pushToken(tokens, index, index + 1, "punctuation");
      index += 1;
    }
    const expressionGrammar = grammar.id === "jsx" ? GRAMMARS.javascript : grammar;
    while (index < length) {
      if (phase === "expr") {
        const end = findExpressionEnd(text, index);
        if (end < 0) {
          scanExpression(text, index, length, expressionGrammar, tokens);
          return { index: length,
            state: { kind: "template", tag, inner, phase: "expr" } };
        }
        scanExpression(text, index, end, expressionGrammar, tokens);
        pushToken(tokens, end, end + 1, "operator");
        index = end + 1;
        phase = "content";
        continue;
      }
      let cursor = index;
      while (cursor < length) {
        const char = text[cursor];
        if (char === "\\") {
          cursor += 2;
          continue;
        }
        if (char === "`" || (char === "$" && text[cursor + 1] === "{")) break;
        cursor += 1;
      }
      if (cursor > index) {
        if (nested) inner = scanNested(text, index, Math.min(cursor, length), nested, inner, tokens);
        else pushToken(tokens, index, Math.min(cursor, length), "string");
      }
      if (cursor >= length) {
        return { index: length,
          state: { kind: "template", tag, inner, phase: "content" } };
      }
      if (text[cursor] === "`") {
        pushToken(tokens, cursor, cursor + 1, "punctuation");
        return { index: cursor + 1, state: null };
      }
      pushToken(tokens, cursor, cursor + 2, "operator");
      index = cursor + 2;
      phase = "expr";
    }
    return { index: length, state: { kind: "template", tag, inner, phase } };
  }

  /* -- JSX ---------------------------------------------------------------- */

  function jsxBase(grammar) {
    return grammar && grammar.id === "tsx" ? GRAMMARS.typescript : GRAMMARS.javascript;
  }

  function scanJsChunk(text, from, to, base, tokens) {
    scanExpression(text, from, to, base, tokens);
  }

  function jsxTagStart(text, index) {
    if (text[index] !== "<") return false;
    const next = text[index + 1] || "";
    if (!(next === ">" || next === "/" || /[A-Za-z_$]/.test(next))) return false;
    if (text[index + 1] === "<" || text[index + 1] === "=") return false;
    let previous = index - 1;
    while (previous >= 0 && /\s/.test(text[previous])) previous -= 1;
    if (previous < 0) return true;
    const char = text[previous];
    if (/[\w$)\]'"`]/.test(char)) {
      const word = previousWord(text, index).toLowerCase();
      return new Set(["return", "yield", "case", "else", "default", "await", "in",
        "of", "throw"]).has(word);
    }
    return /[=([{,:;!&|?]/.test(char);
  }

  function parseJsxTag(text, index, tokens, base) {
    const length = text.length;
    let cursor = index;
    if (text[cursor] !== "<") return { index: cursor, closing: false, selfClosing: true };
    pushToken(tokens, cursor, cursor + 1, "punctuation");
    cursor += 1;
    let closing = false;
    if (text[cursor] === "/") {
      closing = true;
      pushToken(tokens, cursor, cursor + 1, "punctuation");
      cursor += 1;
    }
    if (text[cursor] === ">") {
      pushToken(tokens, cursor, cursor + 1, "punctuation");
      return { index: cursor + 1, closing, selfClosing: true };
    }
    JSX_NAME.lastIndex = cursor;
    const name = JSX_NAME.exec(text);
    if (name) {
      pushToken(tokens, cursor, cursor + name[0].length, "tag");
      cursor += name[0].length;
    }
    let selfClosing = closing;
    while (cursor < length) {
      const char = text[cursor];
      if (isSpaceAt(text, cursor)) {
        cursor += 1;
        continue;
      }
      if (char === ">") {
        pushToken(tokens, cursor, cursor + 1, "punctuation");
        return { index: cursor + 1, closing, selfClosing };
      }
      if (char === "/" && text[cursor + 1] === ">") {
        pushToken(tokens, cursor, cursor + 2, "punctuation");
        return { index: cursor + 2, closing, selfClosing: true };
      }
      if (char === "{") {
        const end = findExpressionEnd(text, cursor + 1);
        pushToken(tokens, cursor, cursor + 1, "operator");
        if (end < 0) {
          scanJsChunk(text, cursor + 1, length, base, tokens);
          return { index: length, closing, selfClosing };
        }
        scanJsChunk(text, cursor + 1, end, base, tokens);
        pushToken(tokens, end, end + 1, "operator");
        cursor = end + 1;
        continue;
      }
      if (char === '"' || char === "'") {
        const end = findStringEnd(text, cursor + 1, QUOTE_SPECS[char]);
        if (end < 0) {
          pushToken(tokens, cursor, length, "string");
          return { index: length, closing, selfClosing };
        }
        pushToken(tokens, cursor, end, "string");
        cursor = end;
        continue;
      }
      if (char === "=" || char === "/") {
        pushToken(tokens, cursor, cursor + 1, "operator");
        cursor += 1;
        continue;
      }
      JSX_ATTRIBUTE.lastIndex = cursor;
      const attribute = JSX_ATTRIBUTE.exec(text);
      if (attribute) {
        pushToken(tokens, cursor, cursor + attribute[0].length, "attr");
        cursor += attribute[0].length;
        continue;
      }
      cursor += 1;
    }
    return { index: length, closing, selfClosing };
  }

  function scanJsxLine(text, state, grammar) {
    const tokens = [];
    const base = jsxBase(grammar);
    const length = text.length;
    let depth = state && state.kind === "jsx" ? Math.max(0, state.depth || 0) : 0;
    let mode = depth > 0 ? "children" : "js";
    let index = 0;
    while (index < length) {
      if (mode === "children") {
        let cursor = index;
        while (cursor < length && text[cursor] !== "<" && text[cursor] !== "{") cursor += 1;
        if (cursor > index) pushToken(tokens, index, cursor, "string");
        if (cursor >= length) {
          index = cursor;
          break;
        }
        if (text[cursor] === "{") {
          const end = findExpressionEnd(text, cursor + 1);
          pushToken(tokens, cursor, cursor + 1, "operator");
          if (end < 0) {
            scanJsChunk(text, cursor + 1, length, base, tokens);
            index = length;
            break;
          }
          scanJsChunk(text, cursor + 1, end, base, tokens);
          pushToken(tokens, end, end + 1, "operator");
          index = end + 1;
          continue;
        }
        const parsed = parseJsxTag(text, cursor, tokens, base);
        index = parsed.index;
        if (parsed.closing) {
          depth = Math.max(0, depth - 1);
          if (depth === 0) mode = "js";
        } else if (!parsed.selfClosing) {
          depth += 1;
          mode = "children";
        }
        continue;
      }
      let found = -1;
      let cursor = index;
      while (cursor < length) {
        const at = text.indexOf("<", cursor);
        if (at < 0) break;
        if (jsxTagStart(text, at)) {
          found = at;
          break;
        }
        cursor = at + 1;
      }
      const end = found < 0 ? length : found;
      if (end > index) scanJsChunk(text, index, end, base, tokens);
      if (found < 0) {
        index = length;
        break;
      }
      const parsed = parseJsxTag(text, found, tokens, base);
      index = parsed.index;
      if (parsed.closing) {
        depth = Math.max(0, depth - 1);
        mode = depth > 0 ? "children" : "js";
      } else if (!parsed.selfClosing) {
        depth += 1;
        mode = "children";
      }
    }
    return { tokens, state: depth > 0 ? { kind: "jsx", depth } : null };
  }

  /* -- markup --------------------------------------------------------------- */

  const RAW_TAGS = new Set(["script", "style", "textarea", "title"]);

  function rawGrammar(tag, type) {
    const name = String(tag || "").toLowerCase();
    const kind = String(type || "").toLowerCase();
    if (name === "style") return kind.includes("scss") || kind.includes("sass")
      ? GRAMMARS.scss : GRAMMARS.css;
    if (name === "script") {
      if (kind.includes("json") || kind.includes("importmap")
          || kind.includes("speculationrules")) return GRAMMARS.json;
      if (kind.includes("typescript") || kind === "module-ts") return GRAMMARS.typescript;
      if (kind.includes("css")) return GRAMMARS.css;
      if (kind.includes("template") || kind.includes("html")) return GRAMMARS.markup;
      return GRAMMARS.javascript;
    }
    return null;
  }

  function scanTextEntities(text, from, to, tokens) {
    ENTITY.lastIndex = from;
    let match;
    while ((match = ENTITY.exec(text)) && match.index < to) {
      const end = match.index + match[0].length;
      if (end > to) break;
      pushToken(tokens, match.index, end, "constant");
    }
  }

  function parseTag(text, start, state, tokens) {
    let index = start;
    let name = state ? state.name || "" : "";
    let closing = state ? Boolean(state.closing) : false;
    let rawTag = state ? state.rawTag || "" : "";
    let rawType = state ? state.rawType || "" : "";
    let quote = state ? state.quote || "" : "";
    let expectValue = state ? Boolean(state.expectValue) : false;
    let attribute = state ? state.attribute || "" : "";
    const resuming = Boolean(state);
    const length = text.length;

    if (!resuming) {
      closing = text.startsWith("</", index);
      pushToken(tokens, index, index + (closing ? 2 : 1), "punctuation");
      index += closing ? 2 : 1;
      TAG_NAME.lastIndex = index;
      const nameMatch = TAG_NAME.exec(text);
      if (!nameMatch) return { index: index + 1, state: null, raw: null };
      name = nameMatch[0];
      pushToken(tokens, index, index + name.length, "tag");
      index += name.length;
      const lower = name.toLowerCase();
      rawTag = !closing && RAW_TAGS.has(lower) ? lower : "";
    }
    const lowerName = name.toLowerCase();

    while (index < length) {
      const char = text[index];
      if (quote) {
        const end = findStringEnd(text, index, QUOTE_SPECS[quote] || QUOTE_SPECS['"']);
        if (end < 0) {
          pushToken(tokens, index, length, "string");
          return { index: length,
            state: { kind: "tag", name, closing, rawTag, rawType, quote, expectValue, attribute } };
        }
        pushValueTokens(text, index, end, attribute, tokens);
        if (lowerName === "script" && attribute.toLowerCase() === "type") {
          rawType = text.slice(index + 1, end - 1);
        }
        index = end;
        quote = "";
        expectValue = false;
        continue;
      }
      if (char === ">") {
        pushToken(tokens, index, index + 1, "punctuation");
        return { index: index + 1, state: null, raw: rawTag || null, rawType };
      }
      if (char === "/" && text[index + 1] === ">") {
        pushToken(tokens, index, index + 2, "punctuation");
        return { index: index + 2, state: null, raw: null };
      }
      if (isSpaceAt(text, index)) {
        index += 1;
        continue;
      }
      if (char === '"' || char === "'") {
        const end = findStringEnd(text, index + 1, QUOTE_SPECS[char]);
        if (end < 0) {
          pushToken(tokens, index, length, "string");
          return { index: length,
            state: { kind: "tag", name, closing, rawTag, rawType, quote: char,
                     expectValue: false, attribute } };
        }
        pushValueTokens(text, index, end, attribute, tokens);
        if (lowerName === "script" && attribute.toLowerCase() === "type") {
          rawType = text.slice(index + 1, end - 1);
        }
        index = end;
        expectValue = false;
        continue;
      }
      if (char === "=") {
        pushToken(tokens, index, index + 1, "operator");
        expectValue = true;
        index += 1;
        continue;
      }
      if (expectValue) {
        TAG_VALUE.lastIndex = index;
        const value = TAG_VALUE.exec(text);
        if (value) {
          pushToken(tokens, index, index + value[0].length, "string");
          if (lowerName === "script" && attribute.toLowerCase() === "type") {
            rawType = value[0];
          }
          index += value[0].length;
          expectValue = false;
          continue;
        }
      }
      TAG_ATTRIBUTE.lastIndex = index;
      const match = TAG_ATTRIBUTE.exec(text);
      if (match) {
        attribute = match[0];
        pushToken(tokens, index, index + match[0].length, "attr");
        index += match[0].length;
        continue;
      }
      if (char === "/" || char === "?") {
        index += 1;
        continue;
      }
      index += 1;
    }

    return { index: length,
      state: { kind: "tag", name, closing, rawTag, rawType, quote, expectValue, attribute } };
  }

  function pushValueTokens(text, start, end, attribute, tokens) {
    const nested = nestedAttributeGrammar(attribute);
    if (!nested || end - start <= 2) {
      // Ordinary values stay one string token, quotes included, exactly as the
      // editor has always shown them.
      pushToken(tokens, start, end, "string");
      return;
    }
    pushToken(tokens, start, start + 1, "punctuation");
    scanNested(text, start + 1, end - 1, nested, null, tokens);
    pushToken(tokens, end - 1, end, "punctuation");
  }

  function scanMarkupLine(text, state, grammar) {
    const tokens = [];
    let index = 0;
    const length = text.length;
    state = state || null;

    let lowerText = null;
    while (index < length) {
      if (state && state.kind === "comment") {
        const close = state.close || "-->";
        const end = text.indexOf(close, index);
        if (end < 0) {
          pushToken(tokens, index, length, "comment");
          return { tokens, state };
        }
        pushToken(tokens, index, end + close.length, "comment");
        index = end + close.length;
        state = null;
        continue;
      }

      if (state && state.kind === "raw") {
        if (lowerText === null) lowerText = text.toLowerCase();
        const close = `</${state.tag}`;
        const at = lowerText.indexOf(close, index);
        const end = at < 0 ? length : at;
        if (end > index) {
          const chunk = text.slice(index, end);
          if (state.grammar) {
            const scan = state.grammar.scan || scanGeneric;
            const inner = scan(chunk, state.lex, state.grammar);
            for (const token of inner.tokens) {
              tokens.push({ start: token.start + index, end: token.end + index, type: token.type });
            }
            state = { ...state, lex: inner.state };
          }
        }
        if (at < 0) return { tokens, state };
        index = at;
        state = null;
        continue;
      }

      if (state && state.kind === "tag") {
        const parsed = parseTag(text, index, state, tokens);
        index = parsed.index;
        state = parsed.state;
        if (parsed.raw) {
          state = {
            kind: "raw",
            tag: parsed.raw,
            grammar: rawGrammar(parsed.raw, parsed.rawType),
            lex: null,
          };
        }
        continue;
      }

      const open = text.indexOf("<", index);
      if (open < 0) {
        scanTextEntities(text, index, length, tokens);
        break;
      }
      if (open > index) scanTextEntities(text, index, open, tokens);
      index = open;

      if (text.startsWith("<!--", index)) {
        const end = text.indexOf("-->", index + 4);
        if (end < 0) {
          pushToken(tokens, index, length, "comment");
          return { tokens, state: { kind: "comment" } };
        }
        pushToken(tokens, index, end + 3, "comment");
        index = end + 3;
        continue;
      }
      if (text.startsWith("<![CDATA[", index)) {
        const end = text.indexOf("]]>", index + 9);
        if (end < 0) {
          pushToken(tokens, index, length, "string");
          return { tokens, state: { kind: "comment", close: "]]>" } };
        }
        pushToken(tokens, index, end + 3, "string");
        index = end + 3;
        continue;
      }
      if (text.startsWith("<!", index) || text.startsWith("<?", index)) {
        const close = text.startsWith("<?", index) ? "?>" : ">";
        const end = text.indexOf(close, index + 2);
        if (end < 0) {
          pushToken(tokens, index, length, "meta");
          return { tokens, state: null };
        }
        pushToken(tokens, index, end + close.length, "meta");
        index = end + close.length;
        continue;
      }
      const nextCode = text.charCodeAt(index + 1);
      if ((nextCode >= 65 && nextCode <= 90) || (nextCode >= 97 && nextCode <= 122) || nextCode === 47) {
        const parsed = parseTag(text, index, null, tokens);
        index = parsed.index;
        state = parsed.state;
        if (parsed.raw) {
          state = {
            kind: "raw",
            tag: parsed.raw,
            grammar: rawGrammar(parsed.raw, parsed.rawType),
            lex: null,
          };
        }
        continue;
      }
      index += 1;
    }

    return { tokens, state };
  }

  /* -- CSS ------------------------------------------------------------------ */

  const CSS_AT_RULES = words("charset import namespace media supports document page font-face keyframes viewport");
  const CSS_HEX = /#[0-9a-fA-F]{3,8}\b/y;
  const CSS_UNIT = /(?:0[xX][0-9a-fA-F_]+|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?)(?:%|[a-zA-Z]{1,6})?/y;

  function scanCssLine(text, state, grammar) {
    const tokens = [];
    let index = 0;
    const length = text.length;
    let mode = state ? state.mode || "selector" : "selector";
    let depth = state ? state.depth || 0 : 0;

    if (state && state.kind === "comment") {
      const end = text.indexOf("*/");
      if (end < 0) {
        pushToken(tokens, 0, length, "comment");
        return { tokens, state };
      }
      pushToken(tokens, 0, end + 2, "comment");
      index = end + 2;
    }

    while (index < length) {
      const char = text[index];
      if (isSpaceAt(text, index)) {
        index += 1;
        continue;
      }
      if (char === "/" && text[index + 1] === "*") {
        const end = text.indexOf("*/", index + 2);
        if (end < 0) {
          pushToken(tokens, index, length, "comment");
          return { tokens, state: { kind: "comment", mode, depth } };
        }
        pushToken(tokens, index, end + 2, "comment");
        index = end + 2;
        continue;
      }
      if (grammar.lineComments.length && char === "/" && text[index + 1] === "/" && text[index - 1] !== ":") {
        pushToken(tokens, index, length, "comment");
        break;
      }
      if (char === '"' || char === "'") {
        const end = findStringEnd(text, index + 1, QUOTE_SPECS[char]);
        if (end < 0) {
          pushToken(tokens, index, length, "string");
          break;
        }
        pushToken(tokens, index, end, "string");
        index = end;
        continue;
      }
      const nextCode = text.charCodeAt(index + 1);
      if (char === "@" && ((nextCode >= 65 && nextCode <= 90)
          || (nextCode >= 97 && nextCode <= 122) || nextCode === 45)) {
        CSS_AT.lastIndex = index;
        const match = CSS_AT.exec(text);
        if (match) {
          const name = match[0].slice(1);
          const next = nextSignificant(text, index + match[0].length);
          const variable = grammar.id === "scss" && next.char === ":";
          pushToken(tokens, index, index + match[0].length, variable ? "variable" : "keyword");
          index += match[0].length;
          continue;
        }
      }
      if (char === "$" && ((nextCode >= 65 && nextCode <= 90)
          || (nextCode >= 97 && nextCode <= 122) || nextCode === 95)) {
        CSS_VARIABLE.lastIndex = index;
        const match = CSS_VARIABLE.exec(text);
        if (match) {
          pushToken(tokens, index, index + match[0].length, "variable");
          index += match[0].length;
          continue;
        }
      }
      if (char === "!") {
        CSS_IMPORTANT.lastIndex = index;
        if (CSS_IMPORTANT.test(text)) {
          pushToken(tokens, index, index + 10, "keyword");
          index += 10;
          continue;
        }
      }
      if (char === "#") {
        CSS_HEX.lastIndex = index;
        const hex = CSS_HEX.exec(text);
        if (hex) {
          pushToken(tokens, index, index + hex[0].length, "constant");
          index += hex[0].length;
          continue;
        }
        CSS_ID.lastIndex = index;
        const id = CSS_ID.exec(text);
        if (id) {
          pushToken(tokens, index, index + id[0].length, mode === "selector" ? "constant" : "property");
          index += id[0].length;
          continue;
        }
      }
      const code = char.charCodeAt(0);
      if ((code >= 48 && code <= 57)
          || (char === "." && nextCode >= 48 && nextCode <= 57)) {
        CSS_UNIT.lastIndex = index;
        const number = CSS_UNIT.exec(text);
        if (number) {
          pushToken(tokens, index, index + number[0].length, "number");
          index += number[0].length;
          continue;
        }
      }
      if (char === "{") {
        pushToken(tokens, index, index + 1, "punctuation");
        depth += 1;
        mode = "block";
        index += 1;
        continue;
      }
      if (char === "}") {
        pushToken(tokens, index, index + 1, "punctuation");
        depth = Math.max(0, depth - 1);
        if (depth === 0) mode = "selector";
        index += 1;
        continue;
      }
      if (char === ":" || char === ";" || char === ",") {
        index += 1;
        continue;
      }
      CSS_IDENTIFIER.lastIndex = index;
      const identifier = CSS_IDENTIFIER.exec(text);
      if (identifier) {
        const word = identifier[0];
        const end = index + word.length;
        const next = nextSignificant(text, end);
        let type = null;
        if (mode === "selector") {
          if (text[index - 1] === ".") type = "attr";
          else if (text[index - 1] === ":") type = "builtin";
          else if (next.char === "(") type = "function";
          else type = "type";
        } else if (next.char === "(") {
          type = "function";
        } else if (next.char === ":") {
          type = "property";
        } else if (word.startsWith("--")) {
          type = "property";
        } else if (CSS_AT_RULES.has(word.toLowerCase())) {
          type = "keyword";
        }
        pushToken(tokens, index, end, type);
        index = end;
        continue;
      }
      if (/[>+~=*]/.test(char)) {
        pushToken(tokens, index, index + 1, "operator");
      }
      index += 1;
    }

    return { tokens, state: mode === "block" || depth > 0 ? { mode, depth } : null };
  }

  /* -- Markdown ------------------------------------------------------------- */

  function scanInline(text, from, to, tokens) {
    let index = from;
    while (index < to) {
      INLINE_SPECIAL.lastIndex = index;
      const found = INLINE_SPECIAL.exec(text);
      if (!found || found.index >= to) break;
      index = found.index;
      const char = text[index];
      if (char === "\\") {
        index += 2;
        continue;
      }
      if (char === "<" && text.startsWith("<!--", index)) {
        const close = text.indexOf("-->", index + 4);
        const end = close >= 0 && close + 3 <= to ? close + 3 : to;
        pushToken(tokens, index, end, "comment");
        index = end;
        continue;
      }
      if (char === "`") {
        let run = 1;
        while (text[index + run] === "`") run += 1;
        const fence = text.slice(index, index + run);
        const close = text.indexOf(fence, index + run);
        if (close >= 0 && close + run <= to) {
          pushToken(tokens, index, close + run, "code");
          index = close + run;
          continue;
        }
        index += run;
        continue;
      }
      if (char === "[" || (char === "!" && text[index + 1] === "[")) {
        const open = char === "!" ? index + 1 : index;
        const labelEnd = text.indexOf("]", open + 1);
        if (labelEnd >= 0 && text[labelEnd + 1] === "(") {
          const urlEnd = text.indexOf(")", labelEnd + 2);
          if (urlEnd >= 0 && urlEnd < to) {
            pushToken(tokens, index, open + 1, "punctuation");
            pushToken(tokens, open + 1, labelEnd, "link");
            pushToken(tokens, labelEnd, urlEnd + 1, "string");
            index = urlEnd + 1;
            continue;
          }
        }
        if (labelEnd >= 0 && text[labelEnd + 1] === "[") {
          const referenceEnd = text.indexOf("]", labelEnd + 2);
          if (referenceEnd >= 0 && referenceEnd < to) {
            pushToken(tokens, index, open + 1, "punctuation");
            pushToken(tokens, open + 1, labelEnd, "link");
            pushToken(tokens, labelEnd, referenceEnd + 1, "string");
            index = referenceEnd + 1;
            continue;
          }
        }
        index += 1;
        continue;
      }
      if ((char === "h" || char === "H") && /^https?:\/\//i.test(text.slice(index, index + 8))) {
        const url = /^https?:\/\/[^\s<>"']+/i.exec(text.slice(index, to));
        if (url) {
          pushToken(tokens, index, index + url[0].length, "link");
          index += url[0].length;
          continue;
        }
      }
      if (char === "<") {
        const end = text.indexOf(">", index + 1);
        if (end >= 0 && end < to) {
          const body = text.slice(index + 1, end);
          pushToken(tokens, index, end + 1, /^(?:https?:|mailto:|www\.)/i.test(body) ? "link" : "tag");
          index = end + 1;
          continue;
        }
      }
      if (char === "*" || char === "_" || char === "~") {
        const run = text[index + 1] === char ? 2 : 1;
        const marker = text.slice(index, index + run);
        const start = index + run;
        const close = text.indexOf(marker, start);
        if (close >= 0 && close < to) {
          const type = run === 2 ? (char === "~" ? "strikethrough" : "strong") : "emphasis";
          pushToken(tokens, index, close + marker.length, type);
          index = close + marker.length;
          continue;
        }
      }
      index += 1;
    }
  }

  function scanMarkdownLine(text, state) {
    const tokens = [];
    if (state && state.kind === "html") {
      const inner = scanMarkupLine(text, state.html || null, GRAMMARS.markup);
      return { tokens: inner.tokens,
        state: inner.state ? { kind: "html", html: inner.state } : null };
    }
    if (state && state.kind === "comment") {
      const close = text.indexOf("-->");
      if (close < 0) {
        pushToken(tokens, 0, text.length, "comment");
        return { tokens, state };
      }
      pushToken(tokens, 0, close + 3, "comment");
      return { tokens, state: null };
    }
    if (state && state.kind === "fence") {
      const close = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(text);
      if (close && close[1][0] === state.marker[0] && close[1].length >= state.marker.length) {
        pushToken(tokens, 0, text.length, "meta");
        return { tokens, state: null };
      }
      const grammar = state.language && GRAMMARS[state.language];
      if (grammar && grammar.id !== "text") {
        const scan = grammar.scan || scanGeneric;
        const inner = scan(text, state.lex, grammar);
        return { tokens: inner.tokens, state: { ...state, lex: inner.state } };
      }
      pushToken(tokens, 0, text.length, "code");
      return { tokens, state };
    }
    if (!text.trim()) return { tokens, state: null };
    if (state && state.kind === "paragraph" && /^ {0,3}(?:=+|-+)[ \t]*$/.test(text)) {
      pushToken(tokens, 0, text.length, "heading");
      return { tokens, state: null };
    }

    const fence = /^ {0,3}(`{3,}|~{3,})[ \t]*(.*)$/.exec(text);
    if (fence) {
      pushToken(tokens, 0, text.length, "meta");
      const token = fence[2].trim().split(/\s+/)[0];
      const braced = /^\{\.?([A-Za-z0-9_+.#-]+)\}$/.exec(token);
      const language = braced ? braced[1] : token;
      const id = language ? resolve(language) : "text";
      return {
        tokens,
        state: { kind: "fence", marker: fence[1][0].repeat(Math.max(3, fence[1].length)), language: id, lex: null },
      };
    }
    if (/^\s{0,3}<!--/.test(text)) {
      const close = text.indexOf("-->");
      pushToken(tokens, 0, text.length, "comment");
      return { tokens, state: close < 0 ? { kind: "comment" } : null };
    }
    if (/^ {4}\S/.test(text) && !/^\s{0,3}[-*+]\s/.test(text)) {
      pushToken(tokens, 0, text.length, "code");
      return { tokens, state: null };
    }
    if (/^ {0,3}<[A-Za-z!/][^>]*>?/.test(text)
        && !/^ {0,3}<[A-Za-z][A-Za-z0-9+.-]*:/.test(text)) {
      const inner = scanMarkupLine(text, null, GRAMMARS.markup);
      return { tokens: inner.tokens,
        state: inner.state ? { kind: "html", html: inner.state } : null };
    }
    if (/^\s{0,3}#{1,6}\s/.test(text)) {
      pushToken(tokens, 0, text.length, "heading");
      return { tokens, state: null };
    }
    if (/^\s{0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$/.test(text)) {
      pushToken(tokens, 0, text.length, "meta");
      return { tokens, state: null };
    }
    const quote = /^(\s{0,3}>+\s?)(.*)$/.exec(text);
    if (quote) {
      pushToken(tokens, 0, quote[1].length, "meta");
      scanInline(text, quote[1].length, text.length, tokens);
      return { tokens, state: null };
    }
    const reference = /^( {0,3}\[)([^\]]+)(\]:\s*)(\S.*)$/.exec(text);
    if (reference) {
      pushToken(tokens, 0, reference[1].length, "punctuation");
      pushToken(tokens, reference[1].length, reference[1].length + reference[2].length, "link");
      pushToken(tokens, reference[1].length + reference[2].length,
        reference[1].length + reference[2].length + reference[3].length, "punctuation");
      scanInline(text, reference[1].length + reference[2].length + reference[3].length,
        text.length, tokens);
      return { tokens, state: null };
    }
    const task = /^(\s*)([-*+]|\d+[.)])(\s+)(\[[ xX]\])(\s+)/.exec(text);
    if (task) {
      const markerEnd = task[1].length + task[2].length + task[3].length;
      pushToken(tokens, 0, markerEnd, "meta");
      pushToken(tokens, markerEnd, markerEnd + task[4].length, "constant");
      scanInline(text, markerEnd + task[4].length + task[5].length, text.length, tokens);
      return { tokens, state: null };
    }
    const list = /^(\s*)([-*+]|\d+[.)])\s+/.exec(text);
    if (list) {
      pushToken(tokens, 0, list[0].length, "meta");
      scanInline(text, list[0].length, text.length, tokens);
      return { tokens, state: null };
    }
    const divider = /^\s*\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)*\|?\s*$/.test(text)
      && text.includes("-");
    if (divider) {
      for (let index = 0; index < text.length; index += 1) {
        const char = text[index];
        if (char === "|" || char === ":") pushToken(tokens, index, index + 1, "punctuation");
        else if (char === "-") pushToken(tokens, index, index + 1, "meta");
      }
      return { tokens, state: null };
    }
    if (text.includes("|")) {
      let start = 0;
      for (let index = 0; index < text.length; index += 1) {
        if (text[index] !== "|") continue;
        if (index > start) scanInline(text, start, index, tokens);
        pushToken(tokens, index, index + 1, "meta");
        start = index + 1;
      }
      if (start < text.length) scanInline(text, start, text.length, tokens);
      tokens.sort((left, right) => left.start - right.start);
      return { tokens, state: null };
    }
    scanInline(text, 0, text.length, tokens);
    return { tokens, state: { kind: "paragraph" } };
  }

  /* -- YAML and data formats ------------------------------------------------ */

  function scanQuotedValue(text, index, tokens, close, type = "string") {
    const end = findStringEnd(text, index + 1, QUOTE_SPECS[close] || QUOTE_SPECS['"']);
    if (end < 0) {
      pushToken(tokens, index, text.length, type);
      return text.length;
    }
    pushToken(tokens, index, end, type);
    return end;
  }

  function scanYamlValue(text, index, tokens) {
    while (index < text.length) {
      if (isSpaceAt(text, index)) {
        index += 1;
        continue;
      }
      const char = text[index];
      if (char === "#" && (index === 0 || isSpaceAt(text, index - 1))) {
        pushToken(tokens, index, text.length, "comment");
        return text.length;
      }
      if (char === '"' || char === "'") {
        index = scanQuotedValue(text, index, tokens, char);
        continue;
      }
      if (char === "&" || char === "*" || char === "!") {
        YAML_TAG.lastIndex = index;
        const match = YAML_TAG.exec(text);
        if (match) {
          pushToken(tokens, index, index + match[0].length, "meta");
          index += match[0].length;
          continue;
        }
      }
      if (char === "[" || char === "]" || char === "{" || char === "}") {
        pushToken(tokens, index, index + 1, "punctuation");
        index += 1;
        continue;
      }
      YAML_WORD.lastIndex = index;
      const word = YAML_WORD.exec(text);
      if (word) {
        const value = word[0];
        const first = value.charCodeAt(0);
        let type = null;
        if (first === 43 || first === 45 || first === 46 || (first >= 48 && first <= 57)) {
          if (YAML_NUMBER.test(value)) type = "number";
        } else if (first === 126 || (first >= 65 && first <= 90) || (first >= 97 && first <= 122)) {
          if (YAML_CONSTANT.test(value)) type = "constant";
        }
        pushToken(tokens, index, index + value.length, type);
        index += value.length;
        continue;
      }
      index += 1;
    }
    return index;
  }

  function scanYamlLine(text, state) {
    const tokens = [];
    if (state && state.kind === "block") {
      const indent = text.length - text.trimStart().length;
      if (!text.trim() || indent > state.indent) {
        pushToken(tokens, 0, text.length, "string");
        return { tokens, state };
      }
      state = null;
    }
    const trimmed = text.trimStart();
    const indent = text.length - trimmed.length;
    if (!trimmed) return { tokens, state: null };
    if (trimmed.startsWith("#")) {
      pushToken(tokens, indent, text.length, "comment");
      return { tokens, state: null };
    }
    if (/^(?:---|\.\.\.)\s*$/.test(trimmed)) {
      pushToken(tokens, indent, text.length, "meta");
      return { tokens, state: null };
    }
    let start = indent;
    const list = /^-\s+/.exec(trimmed);
    if (list) {
      pushToken(tokens, start, start + list[0].length, "meta");
      start += list[0].length;
    }
    YAML_KEY.lastIndex = start;
    const key = YAML_KEY.exec(text);
    if (key) {
      pushToken(tokens, start, start + key[1].length, "property");
      start += key[0].length;
      const block = /^\s*[|>][+-]?\s*(?:#.*)?$/.exec(text.slice(start));
      if (block) {
        pushToken(tokens, start, text.length, "meta");
        return { tokens, state: { kind: "block", indent } };
      }
    }
    scanYamlValue(text, start, tokens);
    return { tokens, state: null };
  }

  function scanIniLine(text, state, grammar) {
    const trimmed = text.trimStart();
    const indent = text.length - trimmed.length;
    const tokens = [];
    const section = /^\[[^\]\n]*\]/.exec(trimmed);
    if (section) {
      pushToken(tokens, indent, indent + section[0].length, "type");
      return { tokens, state };
    }
    return scanGeneric(text, state, grammar);
  }

  function scanTomlLine(text, state, grammar) {
    const trimmed = text.trimStart();
    const indent = text.length - trimmed.length;
    const tokens = [];
    const table = /^\[\[?[^\]\n]*\]\]?/.exec(trimmed);
    if (table) {
      pushToken(tokens, indent, indent + table[0].length, "type");
      return { tokens, state };
    }
    return scanGeneric(text, state, grammar);
  }

  function scanDiffLine(text) {
    const tokens = [];
    let type = null;
    if (/^(?:diff |index |new file|deleted file|similarity |rename )/.test(text)) type = "meta";
    else if (/^(?:---|\+\+\+)\s/.test(text)) type = "meta";
    else if (text.startsWith("@@")) type = "meta";
    else if (text.startsWith("+")) type = "added";
    else if (text.startsWith("-")) type = "removed";
    else if (text.startsWith("\\")) type = "meta";
    pushToken(tokens, 0, text.length, type);
    return { tokens, state: null };
  }

  function scanCobolLine(text, state, grammar) {
    const trimmed = text.trimStart();
    const indent = text.length - trimmed.length;
    const tokens = [];
    if (text[6] === "*" || text[6] === "/" || trimmed.startsWith("*>")) {
      pushToken(tokens, indent, text.length, "comment");
      return { tokens, state: null };
    }
    return scanGeneric(text, state, grammar);
  }

  function scanBatchLine(text, state, grammar) {
    const trimmed = text.trimStart();
    const indent = text.length - trimmed.length;
    const tokens = [];
    if (/^(?:@?rem\b|::)/i.test(trimmed)) {
      pushToken(tokens, indent, text.length, "comment");
      return { tokens, state: null };
    }
    const label = /^:[A-Za-z_][\w-]*/.exec(trimmed);
    if (label) {
      pushToken(tokens, indent, indent + label[0].length, "meta");
      return { tokens, state: null };
    }
    return scanGeneric(text, state, grammar);
  }

  /* -- grammar table -------------------------------------------------------- */

  const GRAMMARS = {};

  function define(config) {
    GRAMMARS[config.id] = makeGrammar(config);
  }

  const C_COMMENTS = { lineComments: ["//"], blockComments: [["/*", "*/"]] };

  define({
    id: "javascript", label: "JavaScript", ...C_COMMENTS,
    strings: [
      { open: "`", close: "`", escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "as async await break case catch class const continue debugger default delete do else export extends finally for from function get if implements import in instanceof interface let new of package private protected public return set static super switch this throw try typeof var void while with yield",
    types: "Array BigInt Boolean Date Error Function Map Number Object Promise Proxy RegExp Set String Symbol WeakMap WeakSet JSON Math",
    constants: "true false null undefined NaN Infinity",
    builtins: "console document window globalThis process require module exports",
    propertyKeys: true, capitalized: "type", template: true,
  });

  define({
    id: "typescript", label: "TypeScript", ...C_COMMENTS,
    strings: [
      { open: "`", close: "`", escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract as asserts async await break case catch class const continue declare default delete do else enum export extends finally for from function get if implements import in infer instanceof interface is keyof let namespace never new of override package private protected public readonly return satisfies set static super switch this throw try type typeof undefined unique unknown var void while with yield",
    types: "any bigint boolean Date Error Function Map Number Object Promise Record Set string symbol unknown void Array BigInt JSON Math",
    constants: "true false null undefined NaN Infinity",
    builtins: "console document window globalThis process require module exports",
    propertyKeys: true, capitalized: "type", template: true,
  });

  define({
    id: "json", label: "JSON",
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    constants: "true false null", propertyKeys: true, functionCalls: false, dottedProperties: false,
  });

  define({
    id: "jsonc", label: "JSON with Comments", ...C_COMMENTS,
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    constants: "true false null", propertyKeys: true, functionCalls: false, dottedProperties: false,
  });

  define({
    id: "python", label: "Python",
    lineComments: ["#"],
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: "'''", close: "'''", escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case",
    types: "bool bytearray bytes complex dict float frozenset int list object set str tuple",
    constants: "True False None Ellipsis NotImplemented",
    builtins: "abs all any ascii bin breakpoint callable chr classmethod compile dir divmod enumerate eval exec filter format getattr globals hasattr hash help hex id input isinstance issubclass iter len locals map max memoryview min next oct open ord pow print property range repr reversed round setattr slice sorted staticmethod sum super type vars zip __import__",
    annotation: "@[A-Za-z_][\\w.]*", propertyKeys: true, capitalized: "type",
  });

  define({
    id: "ruby", label: "Ruby",
    lineComments: ["#"],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "alias and begin break case class def defined? do else elsif end ensure for if in module next nil not or redo rescue retry return self super then true undef unless until when while yield",
    constants: "true false nil self",
    builtins: "puts print p require require_relative attr_accessor attr_reader attr_writer include extend",
    variable: "[@$][A-Za-z_][\\w]*", symbols: true, capitalized: "type",
  });

  define({
    id: "php", label: "PHP",
    lineComments: ["//", "#"],
    blockComments: [["/*", "*/"]],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract and array as break callable case catch class clone const continue declare default do echo else elseif empty enddeclare endfor endforeach endif endswitch endwhile eval exit extends final finally fn for foreach function global goto if implements include include_once instanceof insteadof interface isset list match namespace new or print private protected public readonly require require_once return static switch throw trait try unset use var while xor yield",
    types: "array bool int float string object mixed void never iterable",
    constants: "true false null TRUE FALSE NULL",
    variable: "\\$[A-Za-z_][\\w]*", capitalized: "type",
  });

  define({
    id: "shell", label: "Shell",
    lineComments: ["#"],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "", multiline: false },
      { open: "`", close: "`", escape: "\\", multiline: false },
    ],
    keywords: "if then else elif fi for while until do done case esac function in select time coproc",
    builtins: "echo printf read cd pwd export unset source alias set shift test true false exit return local declare typeset command exec eval trap wait",
    variable: "\\$(?:\\([^)]*\\)|\\{[^}]*\\}|[A-Za-z_][\\w]*|[0-9@*#?$!-])",
    hashNeedsSpace: true,
  });

  define({
    id: "powershell", label: "PowerShell",
    lineComments: ["#"], blockComments: [["<#", "#>"]],
    strings: [
      { open: '"', close: '"', escape: "`", multiline: false },
      { open: "'", close: "'", escape: "", doubleClose: true, multiline: false },
    ],
    keywords: "begin break catch class continue data define do dynamicparam else elseif end exit filter finally for foreach from function if in param process return switch throw trap try until using var while workflow",
    builtins: "Write-Host Write-Output Get-Item Get-ChildItem Set-Item Remove-Item Where-Object ForEach-Object Select-Object Import-Module",
    variable: "\\$(?:[A-Za-z_][\\w]*|\\{[^}]*\\})", caseInsensitive: true,
  });

  define({
    id: "batch", label: "Batch", scan: scanBatchLine,
    lineComments: ["::"],
    keywords: "echo set if else for in do call goto exit rem",
    variable: "%[^%\\s]+%",
  });

  define({
    id: "perl", label: "Perl",
    lineComments: ["#"],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "my our local sub if elsif else unless while for foreach continue last next redo return use require package BEGIN END and or not eq ne lt gt le ge cmp",
    builtins: "print printf say chomp chop split join push pop shift unshift keys values each sort map grep",
    variable: "[$@%](?:[A-Za-z_][\\w]*|[0-9!@#$?])", capitalized: "type",
  });

  define({
    id: "lua", label: "Lua",
    lineComments: ["--"], blockComments: [["--[[", "]]"]],
    strings: [
      { open: "[[", close: "]]", escape: "", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "and break do else elseif end false for function goto if in local nil not or repeat return then true until while",
    builtins: "print pairs ipairs require type tostring tonumber setmetatable getmetatable pcall error assert next rawget rawset select",
    constants: "true false nil",
  });

  define({
    id: "r", label: "R", lineComments: ["#"],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "if else repeat while function for in next break",
    constants: "TRUE FALSE NULL Inf NaN NA NA_integer_ NA_real_ NA_character_",
    builtins: "library require c list data.frame matrix vector mean median sum sd print cat",
  });

  define({
    id: "julia", label: "Julia",
    lineComments: ["#"], blockComments: [["#=", "=#"]],
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "function end if else elseif for while begin let local global const return break continue using import export module baremodule struct mutable primitive abstract type where do try catch finally quote macro",
    constants: "true false nothing missing",
    builtins: "println print push! pop! map filter reduce length size typeof",
  });

  define({
    id: "sql", label: "SQL",
    lineComments: ["--"], blockComments: [["/*", "*/"]],
    strings: [{ open: "'", close: "'", escape: "\\", doubleClose: true, multiline: false }],
    keywords: "SELECT FROM WHERE JOIN LEFT RIGHT INNER OUTER FULL ON GROUP BY ORDER HAVING LIMIT OFFSET INSERT INTO VALUES UPDATE SET DELETE CREATE TABLE ALTER DROP INDEX VIEW AS DISTINCT UNION ALL AND OR NOT NULL IS IN LIKE BETWEEN EXISTS CASE WHEN THEN ELSE END PRIMARY KEY FOREIGN REFERENCES DEFAULT UNIQUE CHECK CASCADE WITH RETURNING BEGIN COMMIT ROLLBACK TRANSACTION GRANT REVOKE TRUNCATE EXPLAIN",
    types: "INT INTEGER BIGINT SMALLINT TINYINT DECIMAL NUMERIC FLOAT REAL DOUBLE PRECISION VARCHAR CHAR TEXT DATE TIME TIMESTAMP BOOLEAN JSON UUID BLOB",
    constants: "TRUE FALSE NULL",
    caseInsensitive: true, capitalized: "type", functionCalls: false,
  });

  define({
    id: "c", label: "C", ...C_COMMENTS, preprocessor: true,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "auto break case const continue default do else enum extern for goto if inline register restrict return sizeof static struct switch typedef union volatile while _Bool _Atomic",
    types: "char double float int long short signed unsigned void size_t ssize_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t bool",
    constants: "NULL true false",
    capitalized: "type",
  });

  define({
    id: "cpp", label: "C++", ...C_COMMENTS, preprocessor: true,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "alignas alignof and asm auto bitand bitor bool break case catch char class compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype default delete do else enum explicit export extern false for friend goto if inline mutable namespace new noexcept not nullptr operator or private protected public register reinterpret_cast requires return sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union using virtual void volatile while xor",
    types: "int long short signed unsigned float double char size_t ssize_t string vector map set unique_ptr shared_ptr optional variant",
    constants: "nullptr true false NULL",
    capitalized: "type",
  });

  define({
    id: "objc", label: "Objective-C", ...C_COMMENTS, preprocessor: true,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "auto break case const continue default do else enum extern for goto if inline register restrict return sizeof static struct switch typedef union volatile while @interface @implementation @end @property @synthesize @protocol @class @selector @try @catch @finally @throw @autoreleasepool @synchronized",
    types: "char double float int long short signed unsigned void size_t id BOOL NSInteger NSString NSArray NSDictionary",
    constants: "nil Nil YES NO NULL",
    annotation: "@[A-Za-z_][\\w]*", capitalized: "type",
  });

  define({
    id: "csharp", label: "C#", ...C_COMMENTS,
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract as async await base break case catch checked class const continue default delegate do else enum event explicit extern finally fixed for foreach get goto if implicit in init interface internal is lock namespace new operator out override params partial private protected public readonly record ref return sealed set sizeof stackalloc static struct switch this throw try typeof unchecked unsafe using var virtual void volatile when where while yield",
    types: "bool byte char decimal double dynamic float int long object sbyte short string uint ulong ushort nint nuint void Task List Dictionary IEnumerable",
    constants: "true false null",
    annotation: "@[A-Za-z_][\\w.]*", capitalized: "type",
  });

  define({
    id: "java", label: "Java", ...C_COMMENTS,
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract assert break case catch class const continue default do else enum extends final finally for goto if implements import instanceof interface native new package private protected public return sealed static strictfp super switch synchronized this throw throws transient try var void volatile while yield",
    types: "boolean byte char double float int long short String Object List Map Set Optional",
    constants: "true false null",
    annotation: "@[A-Za-z_][\\w.]*", capitalized: "type",
  });

  define({
    id: "kotlin", label: "Kotlin", ...C_COMMENTS,
    strings: [
      { open: '"""', close: '"""', escape: "", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "as break class continue do else false for fun if in interface is null object package return super this throw true try typealias typeof val var when while by catch constructor delegate dynamic field file finally get import init param property receiver set setparam where actual abstract annotation companion const crossinline data enum expect external final infix inline inner internal lateinit noinline open operator out override private protected public reified sealed suspend tailrec vararg",
    types: "Any Boolean Byte Char Double Float Int Long Nothing Short String Unit List Map Set",
    constants: "true false null",
    annotation: "@[A-Za-z_][\\w.]*", capitalized: "type",
  });

  define({
    id: "scala", label: "Scala", ...C_COMMENTS,
    strings: [
      { open: '"""', close: '"""', escape: "", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract case catch class def do else extends false final finally for forSome if implicit import lazy match new null object override package private protected return sealed super this throw trait true try type val var while with yield given using enum export then",
    types: "Any AnyRef Boolean Byte Char Double Float Int Long Nothing Short String Unit List Map Set Option Either",
    constants: "true false null",
    annotation: "@[A-Za-z_][\\w.]*", capitalized: "type",
  });

  define({
    id: "groovy", label: "Groovy", ...C_COMMENTS,
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "as assert break case catch class const continue def default do else enum extends finally for goto if implements import in instanceof interface new package return static super switch this throw throws trait try while",
    types: "boolean byte char double float int long short String Object List Map Set",
    constants: "true false null",
    annotation: "@[A-Za-z_][\\w.]*", capitalized: "type",
  });

  define({
    id: "go", label: "Go", ...C_COMMENTS,
    strings: [
      { open: "`", close: "`", escape: "", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var",
    types: "bool byte complex64 complex128 error float32 float64 int int8 int16 int32 int64 rune string uint uint8 uint16 uint32 uint64 uintptr any",
    constants: "true false nil iota",
  });

  define({
    id: "rust", label: "Rust", ...C_COMMENTS, attributes: true, lifetimes: true,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while yield",
    types: "bool char f32 f64 i8 i16 i32 i64 i128 isize str u8 u16 u32 u64 u128 usize String Vec Option Result Box Rc Arc HashMap",
    constants: "true false None Some Ok Err",
    capitalized: "type",
  });

  define({
    id: "swift", label: "Swift", ...C_COMMENTS,
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
    ],
    keywords: "associatedtype class deinit enum extension fileprivate func import init inout internal let open operator private protocol public rethrows static struct subscript typealias var break case continue default defer do else fallthrough for guard if in repeat return switch where while as Any catch false is nil super self Self throw throws true try",
    types: "Bool Int Double Float String Array Dictionary Set Optional Result",
    constants: "true false nil",
    annotation: "@[A-Za-z_][\\w.]*", capitalized: "type",
  });

  define({
    id: "dart", label: "Dart", ...C_COMMENTS,
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: "'''", close: "'''", escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract as assert async await break case catch class const continue covariant default deferred do dynamic else enum export extends extension external factory false final finally for Function get hide if implements import in interface is late library mixin new null on operator part required rethrow return set show static super switch sync this throw true try typedef var void while with yield",
    types: "bool int double num String List Map Set Future Stream Object Iterable",
    constants: "true false null",
    annotation: "@[A-Za-z_][\\w.]*", capitalized: "type",
  });

  define({
    id: "zig", label: "Zig", ...C_COMMENTS,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "const var fn pub use test comptime inline export extern if else switch while for break continue return defer errdefer try catch orelse and or null undefined true false struct enum union error async await nosuspend suspend resume",
    types: "i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 usize isize f32 f64 bool void anyerror",
    constants: "null undefined true false",
    capitalized: "type",
  });

  define({
    id: "nim", label: "Nim",
    lineComments: ["#"], blockComments: [["#[", "]#"]],
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "proc func method iterator converter template macro type object enum tuple ref ptr var let const if elif else case of when for while block break continue return yield import from export as discard defer try except finally raise echo and or not xor is isnot in notin",
    types: "int int8 int16 int32 int64 uint uint8 uint16 uint32 uint64 float float32 float64 bool char string seq array",
    constants: "true false nil",
    capitalized: "type",
  });

  define({
    id: "d", label: "D", ...C_COMMENTS,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract alias align asm assert auto body break case cast catch class const continue debug default delegate delete deprecated do else enum export extern final finally for foreach foreach_reverse function goto if immutable import in inout interface invariant is lazy macro mixin module new nothrow null out override package pragma private protected public pure ref return scope shared static struct super switch synchronized template this throw try typeid typeof union unittest version while with",
    types: "bool byte char double float int long short string void size_t",
    constants: "true false null",
    capitalized: "type",
  });

  define({
    id: "haskell", label: "Haskell",
    lineComments: ["--"], blockComments: [["{-", "-}"]],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "case class data default deriving do else if in infix infixl infixr instance let module newtype of then type where",
    types: "Bool Char Double Either Float Int Integer Maybe IO List String",
    constants: "True False Nothing Just",
    capitalized: "type",
  });

  define({
    id: "elixir", label: "Elixir", lineComments: ["#"],
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
    ],
    keywords: "def defp defmodule defmacro defstruct defguard do end fn case cond if else unless for with when raise rescue try catch after receive import require use alias",
    constants: "true false nil",
    symbols: true, capitalized: "type",
  });

  define({
    id: "erlang", label: "Erlang", lineComments: ["%"],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "after begin case catch cond end fun if let of query receive try when",
    constants: "true false",
    capitalized: "variable",
  });

  define({
    id: "clojure", label: "Clojure", lineComments: [";"],
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    keywords: "def defn defmacro fn let if do loop recur ns require import try catch throw when cond and or not",
    builtins: "println print map filter reduce conj assoc dissoc get update range",
    constants: "true false nil",
  });

  define({
    id: "elm", label: "Elm", lineComments: ["--"], blockComments: [["{-", "-}"]],
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
    ],
    keywords: "alias as case else exposing if import in let module of port then type where",
    constants: "True False Nothing Just",
    capitalized: "type",
  });

  define({
    id: "ocaml", label: "OCaml", blockComments: [["(*", "*)"]],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "and as assert begin class constraint do done downto else end exception external false for fun function functor if in include inherit initializer lazy let match method module mutable new object of open or private rec sig struct then to true try type val virtual when while with",
    types: "bool char float int int32 int64 list option string unit array",
    constants: "true false None Some",
    capitalized: "type",
  });

  define({
    id: "fsharp", label: "F#", ...C_COMMENTS, blockComments: [["(*", "*)"], ["/*", "*/"]],
    strings: [
      { open: '"""', close: '"""', escape: "", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract and as assert base begin class default delegate do done downcast downto elif else end exception extern false finally for fun function global if in inherit inline interface internal lazy let match member module mutable namespace new not null of open or override private public rec return sig static struct then to true try type upcast use val void when while with yield",
    types: "bool byte char decimal double float int int64 list obj option string unit array Map Set",
    constants: "true false null None Some",
    capitalized: "type",
  });

  define({
    id: "protobuf", label: "Protocol Buffers", ...C_COMMENTS,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "syntax package import option message enum service rpc returns repeated optional required oneof map reserved extend extensions group",
    types: "double float int32 int64 uint32 uint64 sint32 sint64 fixed32 fixed64 sfixed32 sfixed64 bool string bytes",
    constants: "true false",
    capitalized: "type",
  });

  define({
    id: "graphql", label: "GraphQL", lineComments: ["#"],
    strings: [
      { open: '"""', close: '"""', escape: "", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
    ],
    keywords: "query mutation subscription fragment on type interface union enum input scalar schema extend directive implements repeatable",
    constants: "true false null",
    capitalized: "type",
  });

  define({
    id: "terraform", label: "Terraform", lineComments: ["#", "//"], blockComments: [["/*", "*/"]],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "<<EOF", close: "EOF", escape: "", multiline: true },
    ],
    keywords: "resource data variable output module provider terraform locals for_each count depends_on lifecycle dynamic",
    constants: "true false null",
    variable: "\\$\\{[^}]*\\}", capitalized: "type",
  });

  define({
    id: "cmake", label: "CMake", lineComments: ["#"],
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    keywords: "cmake_minimum_required project add_executable add_library target_link_libraries target_include_directories find_package include_directories set unset if elseif else endif foreach endforeach function endfunction macro endmacro message option install",
    constants: "ON OFF TRUE FALSE YES NO",
    variable: "\\$\\{[^}]*\\}", caseInsensitive: true,
  });

  define({
    id: "makefile", label: "Makefile", lineComments: ["#"],
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    keywords: "include -include sinclude ifeq ifneq ifdef ifndef else endif define endef override export unexport vpath",
    variable: "\\$(?:\\([^)]*\\)|\\{[^}]*\\})",
  });

  define({
    id: "dockerfile", label: "Dockerfile", lineComments: ["#"],
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    keywords: "FROM RUN CMD LABEL MAINTAINER EXPOSE ENV ADD COPY ENTRYPOINT VOLUME USER WORKDIR ARG ONBUILD STOPSIGNAL HEALTHCHECK SHELL AS",
    variable: "\\$(?:[A-Za-z_][\\w]*|\\{[^}]*\\})", caseInsensitive: true,
  });

  define({
    id: "markup", label: "HTML", scan: scanMarkupLine,
  });

  define({
    id: "css", label: "CSS", scan: scanCssLine, blockComments: [["/*", "*/"]],
  });

  define({
    id: "scss", label: "SCSS", scan: scanCssLine, lineComments: ["//"], blockComments: [["/*", "*/"]],
  });

  define({
    id: "mermaid", label: "Mermaid", lineComments: ["%%"],
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    keywords: "graph flowchart sequenceDiagram pie classDiagram stateDiagram stateDiagram-v2 erDiagram gantt journey mindmap timeline gitGraph quadrantChart xychart-beta participant actor note over of left right loop alt else opt par and rect end subgraph classDef class click style linkStyle direction autonumber activate deactivate section title commit branch checkout merge cherry-pick dateFormat axisFormat task", 
    constants: "TD TB BT LR RL true false",
    symbols: true, propertyKeys: false,
  });

  define({
    id: "markdown", label: "Markdown", scan: scanMarkdownLine,
  });

  define({
    id: "yaml", label: "YAML", scan: scanYamlLine, lineComments: ["#"], hashNeedsSpace: true,
  });

  define({
    id: "toml", label: "TOML", scan: scanTomlLine, lineComments: ["#"],
    strings: [
      { open: '"""', close: '"""', escape: "\\", multiline: true },
      { open: "'''", close: "'''", escape: "", multiline: true },
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "", multiline: false },
    ],
    constants: "true false inf nan", assignmentKeys: true, functionCalls: false,
  });

  define({
    id: "ini", label: "Config", scan: scanIniLine,
    lineComments: ["#", ";"],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    constants: "true false yes no on off null", assignmentKeys: true, functionCalls: false,
  });

  define({
    id: "diff", label: "Diff", scan: scanDiffLine,
  });

  define({
    id: "asm", label: "Assembly", lineComments: [";", "//"],
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "mov add sub mul div inc dec and or xor not shl shr jmp je jne jz jnz call ret push pop cmp test lea int syscall section global extern db dw dd dq equ times",
    constants: "eax ebx ecx edx esi edi esp ebp rax rbx rcx rdx rsi rdi rsp rbp r8 r9 r10 r11 r12 r13 r14 r15 ax bx cx dx ah al",
    caseInsensitive: true, capitalized: "type",
  });

  define({
    id: "fortran", label: "Fortran", lineComments: ["!"],
    strings: [{ open: '"', close: '"', escape: "", multiline: false }, { open: "'", close: "'", escape: "", multiline: false }],
    keywords: "program end module subroutine function if then else elseif endif do while for call return contains implicit none use only integer real complex logical character dimension allocatable pointer parameter intent in out inout public private interface type",
    constants: "true false", caseInsensitive: true, capitalized: "type",
  });

  define({
    id: "matlab", label: "MATLAB", lineComments: ["%"],
    strings: [{ open: '"', close: '"', escape: "", multiline: false }, { open: "'", close: "'", escape: "", multiline: false }],
    keywords: "break case catch classdef continue else elseif end for function global if otherwise parfor persistent return switch try while",
    constants: "true false NaN Inf pi", capitalized: "type",
  });

  define({
    id: "solidity", label: "Solidity", ...C_COMMENTS,
    strings: [
      { open: '"', close: '"', escape: "\\", multiline: false },
      { open: "'", close: "'", escape: "\\", multiline: false },
    ],
    keywords: "abstract address anonymous as assembly bool break calldata case catch constant constructor continue contract delete do else emit enum error event external fallback for function if immutable import indexed interface internal is library mapping memory modifier new override payable private public pure receive return returns revert storage struct super switch this throw try type unchecked unicode using view virtual while",
    types: "address bool bytes bytes32 int int8 int16 int32 int64 int128 int256 string uint uint8 uint16 uint32 uint64 uint128 uint256",
    constants: "true false", capitalized: "type",
  });

  define({
    id: "verilog", label: "Verilog", ...C_COMMENTS,
    strings: [{ open: '"', close: '"', escape: "\\", multiline: false }],
    keywords: "always and assign begin case default else end endcase endfunction endmodule for function if initial inout input integer module or output parameter posedge negedge reg repeat signed unsigned wire while",
    types: "bit logic int byte shortint longint real time reg wire",
    constants: "0 1 x z", capitalized: "type",
  });

  define({
    id: "vhdl", label: "VHDL", lineComments: ["--"],
    strings: [{ open: '"', close: '"', escape: "", multiline: false }, { open: "'", close: "'", escape: "", multiline: false }],
    keywords: "architecture begin case component downto else elsif end entity function generic if in inout is library loop map of out package port process record return signal then to type use variable when while with",
    constants: "true false", caseInsensitive: true, capitalized: "type",
  });

  define({
    id: "pascal", label: "Pascal",
    blockComments: [["{", "}"], ["(*", "*)"]], lineComments: ["//"],
    strings: [{ open: "'", close: "'", escape: "", doubleClose: true, multiline: false }],
    keywords: "and begin case const div do downto else end file for function goto if in label mod nil not of or packed procedure program record repeat set then to type until var while with",
    constants: "true false nil", caseInsensitive: true, capitalized: "type",
  });

  define({
    id: "ada", label: "Ada", lineComments: ["--"],
    strings: [{ open: '"', close: '"', escape: "", doubleClose: true, multiline: false }],
    keywords: "abort abs abstract accept access aliased all and array at begin body case constant declare delay delta digits do else elsif end entry exception exit for function generic goto if in interface is limited loop mod new not null of or others out overriding package pragma private procedure protected raise range record rem renames requeue return reverse select separate subtype synchronized tagged task terminates then type until use when while with xor",
    constants: "true false", caseInsensitive: true, capitalized: "type",
  });

  define({
    id: "cobol", label: "COBOL", scan: scanCobolLine, lineComments: ["*>"],
    strings: [{ open: '"', close: '"', escape: "", multiline: false }, { open: "'", close: "'", escape: "", multiline: false }],
    keywords: "accept add alter call cancel close compute continue copy display divide else end end-if end-perform end-read end-rewrite end-write evaluate exit file go goback if initialize inspect into move multiply open perform read rewrite search set sort start stop string subtract unstring write working-storage procedure division section paragraph pic picture value values",
    constants: "true false zero zeros spaces high-values low-values", caseInsensitive: true,
  });

  define({
    id: "nix", label: "Nix", lineComments: ["#"], blockComments: [["/*", "*/"]],
    strings: [{ open: "''", close: "''", escape: "", multiline: true }, { open: '"', close: '"', escape: "\\", multiline: false }],
    keywords: "assert else if in inherit let or rec then with",
    constants: "true false null",
  });

  define({
    id: "latex", label: "LaTeX", lineComments: ["%"],
    strings: [{ open: "$", close: "$", escape: "\\", multiline: false }, { open: "\\[", close: "\\]", escape: "", multiline: true }],
    annotation: "\\\\[A-Za-z@]+\\*?",
    keywords: "documentclass usepackage begin end section subsection subsubsection paragraph label ref cite bibliography includegraphics caption item frac sum int",
  });

  define({
    id: "glsl", label: "GLSL", ...C_COMMENTS, preprocessor: true,
    keywords: "attribute break case const continue default discard do else for if in inout layout out precision return struct switch uniform void while buffer shared coherent readonly writeonly restrict",
    types: "bool bvec2 bvec3 bvec4 float vec2 vec3 vec4 int ivec2 ivec3 ivec4 mat2 mat3 mat4 sampler2D samplerCube uint uvec2 uvec3 uvec4 double",
    constants: "true false",
  });

  define({id: "text", label: "Plain text", scan: () => ({ tokens: [], state: null })});

  /* JSX/TSX reuse the JavaScript grammar for expressions and add a small tag
     scanner, so a component file highlights tags, attributes, child text and
     embedded {"…"} expressions without a separate parser. */
  GRAMMARS.jsx = { ...GRAMMARS.javascript, id: "jsx", label: "JSX", scan: scanJsxLine };
  GRAMMARS.tsx = { ...GRAMMARS.typescript, id: "tsx", label: "TSX", scan: scanJsxLine };

  const ALIASES = {
    python: "python", python3: "python", py: "python", pyw: "python",
    javascript: "javascript", js: "javascript", jsx: "jsx", mjs: "javascript", cjs: "javascript", node: "javascript",
    javascriptreact: "jsx", typescriptreact: "tsx",
    typescript: "typescript", ts: "typescript", tsx: "tsx", mts: "typescript", cts: "typescript",
    json: "json", jsonc: "jsonc", "json with comments": "jsonc", json5: "jsonc",
    html: "markup", htm: "markup", xhtml: "markup", xml: "markup", svg: "markup", vue: "markup", svelte: "markup", astro: "markup",
    css: "css", scss: "scss", sass: "scss", less: "scss", stylus: "css", styl: "css",
    markdown: "markdown", md: "markdown", mdx: "markdown",
    mermaid: "mermaid", mmd: "mermaid",
    kml: "markup", gpx: "markup", geojson: "json", topojson: "json",
    jsonl: "json", ndjson: "json", ipynb: "json", drawio: "markup", dia: "markup",
    puml: "text", plantuml: "text",
    yaml: "yaml", yml: "yaml", toml: "toml", ini: "ini", config: "ini", cfg: "ini", conf: "ini", properties: "ini",
    shell: "shell", bash: "shell", sh: "shell", zsh: "shell", fish: "shell", ksh: "shell",
    console: "shell", terminal: "shell", "shell-session": "shell",
    powershell: "powershell", ps1: "powershell", psm1: "powershell",
    batch: "batch", bat: "batch", cmd: "batch",
    sql: "sql", c: "c", h: "c", "c++": "cpp", cpp: "cpp", cxx: "cpp", cc: "cpp", hpp: "cpp", hh: "cpp",
    "objective-c": "objc", objc: "objc", m: "objc", mm: "objc",
    "c#": "csharp", csharp: "csharp", cs: "csharp",
    java: "java", kotlin: "kotlin", kt: "kotlin", kts: "kotlin", scala: "scala", groovy: "groovy", gradle: "groovy",
    go: "go", golang: "go", rust: "rust", rs: "rust", swift: "swift", dart: "dart", zig: "zig", nim: "nim", d: "d",
    ruby: "ruby", rb: "ruby", rake: "ruby", php: "php", perl: "perl", pl: "perl", pm: "perl",
    lua: "lua", r: "r", julia: "julia", jl: "julia",
    haskell: "haskell", hs: "haskell", elixir: "elixir", ex: "elixir", exs: "elixir",
    erlang: "erlang", erl: "erlang", hrl: "erlang",
    clojure: "clojure", clj: "clojure", cljs: "clojure", cljc: "clojure", edn: "clojure",
    elm: "elm", ocaml: "ocaml", ml: "ocaml", mli: "ocaml",
    lisp: "clojure", scheme: "clojure", racket: "clojure", scm: "clojure", rkt: "clojure",
    cuda: "cpp", cu: "cpp", glsl: "glsl", vert: "glsl", frag: "glsl",
    systemverilog: "verilog", sv: "verilog", v: "verilog",
    csv: "text", tsv: "text",
    "f#": "fsharp", fsharp: "fsharp", fs: "fsharp",
    protobuf: "protobuf", proto: "protobuf", "protocol buffers": "protobuf",
    graphql: "graphql", gql: "graphql",
    assembly: "asm", asm: "asm", s: "asm",
    fortran: "fortran", f90: "fortran", f95: "fortran",
    matlab: "matlab", octave: "matlab",
    solidity: "solidity", sol: "solidity",
    verilog: "verilog", v: "verilog", sv: "verilog", systemverilog: "verilog",
    vhdl: "vhdl",
    pascal: "pascal", pas: "pascal",
    ada: "ada", adb: "ada", ads: "ada",
    cobol: "cobol", cob: "cobol", cbl: "cobol",
    nix: "nix",
    latex: "latex", tex: "latex",
    terraform: "terraform", hcl: "terraform", tf: "terraform", tfvars: "terraform",
    cmake: "cmake", makefile: "makefile", make: "makefile", mk: "makefile",
    dockerfile: "dockerfile", docker: "dockerfile",
    diff: "diff", patch: "diff",
    text: "text", txt: "text", plaintext: "text", plain: "text", "plain text": "text", log: "text",
  };

  const LANGUAGE_MENU = [
    "text", "python", "javascript", "jsx", "typescript", "tsx", "json", "jsonc", "markup", "css", "scss",
    "markdown", "mermaid", "yaml", "toml", "ini", "shell", "powershell", "batch", "sql", "go", "rust",
    "java", "kotlin", "scala", "groovy", "c", "cpp", "csharp", "objc", "swift", "dart", "ruby", "php",
    "lua", "r", "julia", "haskell", "elixir", "erlang", "clojure", "elm", "ocaml", "fsharp",
    "protobuf", "graphql", "terraform", "cmake", "makefile", "dockerfile", "diff", "zig", "nim", "d", "perl",
    "asm", "fortran", "matlab", "solidity", "verilog", "vhdl", "pascal", "ada", "cobol", "nix", "latex", "glsl",
  ];

  const SPECIAL_NAMES = {
    dockerfile: "dockerfile", makefile: "makefile", "gnumakefile": "makefile",
    "cmakelists.txt": "cmake", rakefile: "ruby", gemfile: "ruby",
    ".gitignore": "ini", ".dockerignore": "ini", ".env": "ini", ".editorconfig": "ini",
  };

  function normalize(value) {
    return String(value || "").trim().toLowerCase().replace(/\s+file$/, "");
  }

  function extensionOf(path) {
    const name = String(path || "").split("/").pop().toLowerCase();
    if (!name || name.startsWith(".")) return "";
    const dot = name.lastIndexOf(".");
    return dot > 0 ? name.slice(dot + 1) : "";
  }

  /* Resolve a backend language label, then a filename or extension to a grammar. */
  function resolve(label, path) {
    const text = normalize(label);
    if (ALIASES[text]) return ALIASES[text];
    const name = String(path || "").split("/").pop().toLowerCase();
    if (SPECIAL_NAMES[name]) return SPECIAL_NAMES[name];
    const extension = extensionOf(path);
    if (extension && ALIASES[extension]) return ALIASES[extension];
    if (text && ALIASES[text.split(".").pop()]) return ALIASES[text.split(".").pop()];
    return "text";
  }

  function scanLine(text, state, language) {
    const grammar = GRAMMARS[language];
    if (!grammar) return { tokens: [], state: null };
    const value = String(text === undefined || text === null ? "" : text);
    if (!value) {
      /* A blank Markdown line ends a paragraph, but a fence or an HTML comment
         continues across it, so let the Markdown scanner decide. */
      if (grammar.id === "markdown" && grammar.scan) return grammar.scan(value, state || null, grammar);
      return { tokens: [], state: state || null };
    }
    if (value.length > 20000) return { tokens: [], state: state || null };
    return grammar.scan ? grammar.scan(value, state || null, grammar) : scanGeneric(value, state || null, grammar);
  }

  function lineComment(language) {
    const grammar = GRAMMARS[language];
    return grammar ? grammar.lineComment : null;
  }

  function blockComment(language) {
    const grammar = GRAMMARS[language];
    if (!grammar) return null;
    if (grammar.id === "markup" || grammar.id === "markdown") return { open: "<!-- ", close: " -->" };
    if (grammar.blockComments.length) return { open: grammar.blockComments[0][0] + " ", close: " " + grammar.blockComments[0][1] };
    return null;
  }

  function hasGrammar(language) {
    return Boolean(GRAMMARS[language]) && language !== "text";
  }

  const languages = LANGUAGE_MENU.filter(id => GRAMMARS[id]).map(id => ({ id, label: GRAMMARS[id].label }));

  Studio.highlight = { resolve, scanLine, lineComment, blockComment, hasGrammar, languages, grammars: GRAMMARS };
})();
