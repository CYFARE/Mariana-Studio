"use strict";

/* Studio.tokens: the client half of the context meter.  It mirrors the server's
   estimate so typing updates the budget immediately; provider usage replaces the
   estimate once a request has run. */
(function () {
  const Studio = window.Studio;
  const encoder = typeof TextEncoder === "function" ? new TextEncoder() : null;
  const NON_ASCII_RUN = /[^\x00-\x7F]+/g;
  const ASCII_ONLY = /^[\x00-\x7F]*$/;

  /* UTF-8 byte count without TextEncoder.  Lone surrogates encode as U+FFFD,
     matching TextEncoder instead of making encodeURIComponent throw. */
  function utf8Bytes(value) {
    let total = 0;
    for (let index = 0; index < value.length; index += 1) {
      const code = value.charCodeAt(index);
      if (code < 0x80) total += 1;
      else if (code < 0x800) total += 2;
      else if (code >= 0xD800 && code <= 0xDBFF) {
        const next = index + 1 < value.length ? value.charCodeAt(index + 1) : 0;
        if (next >= 0xDC00 && next <= 0xDFFF) {
          total += 4;
          index += 1;
        } else total += 3;
      } else total += 3;
    }
    return total;
  }

  function bytes(text) {
    const value = String(text === undefined || text === null ? "" : text);
    /* ASCII is one byte per code unit; skip the encoder's buffer and scan. */
    if (ASCII_ONLY.test(value)) return value.length;
    if (encoder) return encoder.encode(value).length;
    return utf8Bytes(value);
  }

  /* Count ASCII code units and wide characters (a surrogate pair is one wide
     character, a lone surrogate is one) without allocating an iterator.  The
     regex only visits non-ASCII code units, so English prose stays close to a
     single native pass over the string. */
  function measure(text) {
    const value = String(text === undefined || text === null ? "" : text);
    if (!value) return { ascii: 0, wide: 0 };
    if (ASCII_ONLY.test(value)) return { ascii: value.length, wide: 0 };
    let wide = 0;
    let units = 0;
    NON_ASCII_RUN.lastIndex = 0;
    let match;
    while ((match = NON_ASCII_RUN.exec(value)) !== null) {
      const run = match[0];
      for (let offset = 0; offset < run.length; offset += 1) {
        const code = run.charCodeAt(offset);
        units += 1;
        if (code >= 0xD800 && code <= 0xDBFF && offset + 1 < run.length) {
          const next = run.charCodeAt(offset + 1);
          if (next >= 0xDC00 && next <= 0xDFFF) {
            wide += 1;
            units += 1;
            offset += 1;
            continue;
          }
        }
        wide += 1;
      }
    }
    return { ascii: value.length - units, wide };
  }

  function combine(ascii, wide) {
    return Math.max(1, Math.ceil((Number(ascii) || 0) / 4 + (Number(wide) || 0) / 1.6));
  }

  function estimate(text, unit = "tokens") {
    const value = String(text === undefined || text === null ? "" : text);
    if (!value) return 0;
    if (unit === "bytes") return bytes(value);
    const parts = measure(value);
    return combine(parts.ascii, parts.wide);
  }

  /* A surrogate pair split across an edit boundary cannot be counted from the
     two halves independently, so that single case falls back to a full scan. */
  function splitsPair(left, right) {
    if (!left || !right) return false;
    const before = left.charCodeAt(left.length - 1);
    const after = right.charCodeAt(0);
    return before >= 0xD800 && before <= 0xDBFF && after >= 0xDC00 && after <= 0xDFFF;
  }

  /* Update a previous measurement for append/backspace typing without scanning
     the whole draft.  A mid-string edit or unit change falls back to measure(). */
  function advance(cached, text, unit = "tokens") {
    const value = String(text === undefined || text === null ? "" : text);
    const kind = unit === "bytes" ? "bytes" : "tokens";
    if (cached && cached.unit === kind && typeof cached.value === "string") {
      if (cached.value === value && Number.isFinite(cached.count)) return cached;
      const previous = cached.value;
      if (value.startsWith(previous)) {
        const tail = value.slice(previous.length);
        if (!splitsPair(previous, tail)) {
          if (kind === "bytes" && Number.isFinite(cached.bytes)) {
            const count = cached.bytes + bytes(tail);
            return { value, unit: kind, bytes: count, count };
          }
          if (kind === "tokens" && Number.isFinite(cached.ascii) && Number.isFinite(cached.wide)) {
            const added = measure(tail);
            const ascii = cached.ascii + added.ascii;
            const wide = cached.wide + added.wide;
            return { value, unit: kind, ascii, wide,
              count: value ? combine(ascii, wide) : 0 };
          }
        }
      } else if (previous.startsWith(value)) {
        const removed = previous.slice(value.length);
        if (!splitsPair(value, removed)) {
          if (kind === "bytes" && Number.isFinite(cached.bytes)) {
            const count = Math.max(0, cached.bytes - bytes(removed));
            return { value, unit: kind, bytes: count, count };
          }
          if (kind === "tokens" && Number.isFinite(cached.ascii) && Number.isFinite(cached.wide)) {
            const gone = measure(removed);
            const ascii = Math.max(0, cached.ascii - gone.ascii);
            const wide = Math.max(0, cached.wide - gone.wide);
            return { value, unit: kind, ascii, wide,
              count: value ? combine(ascii, wide) : 0 };
          }
        }
      }
    }
    if (kind === "bytes") {
      const count = bytes(value);
      return { value, unit: kind, bytes: count, count };
    }
    const parts = measure(value);
    return {
      value, unit: kind, ascii: parts.ascii, wide: parts.wide,
      count: value ? combine(parts.ascii, parts.wide) : 0,
    };
  }

  Studio.tokens = { estimate, bytes, measure, combine, advance };
})();
