"use strict";

/* Studio.tokens: the client half of the context meter.  It mirrors the server's
   estimate so typing updates the budget immediately; provider usage replaces the
   estimate once a request has run. */
(function () {
  const Studio = window.Studio;
  const encoder = typeof TextEncoder === "function" ? new TextEncoder() : null;
  const NON_ASCII_RUN = /[^\x00-\x7F]+/g;
  const ASCII_ONLY = /^[\x00-\x7F]*$/;

  function bytes(text) {
    const value = String(text === undefined || text === null ? "" : text);
    /* ASCII is one byte per code unit; skip the encoder's buffer and scan. */
    if (ASCII_ONLY.test(value)) return value.length;
    if (encoder) return encoder.encode(value).length;
    return unescape(encodeURIComponent(value)).length;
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

  Studio.tokens = { estimate, bytes, measure, combine };
})();
