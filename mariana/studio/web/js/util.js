"use strict";

/* Studio utilities: URL query strings and debouncing. */
(function () {
  const Studio = window.Studio;

  function debounce(task, wait = 250) {
    let timer = null;
    const debounced = (...parameters) => {
      clearTimeout(timer);
      timer = setTimeout(() => task(...parameters), wait);
    };
    debounced.cancel = () => clearTimeout(timer);
    return debounced;
  }

  function query(parameters) {
    const search = new URLSearchParams();
    for (const [key, value] of Object.entries(parameters || {})) {
      if (value !== null && value !== undefined && value !== "") search.set(key, String(value));
    }
    const text = search.toString();
    return text ? `?${text}` : "";
  }

  /* Cap a canvas backing store so a high-DPI or very large window cannot
     allocate an unbounded surface.  CSS size is unchanged; the browser scales
     the smaller bitmap, trading resolution for a stable compositor budget. */
  function canvasScale(width, height, ratio = 1, maxPixels = 8_000_000) {
    const w = Math.max(1, Number(width) || 1);
    const h = Math.max(1, Number(height) || 1);
    const area = w * h;
    const wanted = Math.max(1, Number(ratio) || 1);
    const budget = Math.max(1, Number(maxPixels) || 8_000_000);
    const allowed = Math.sqrt(budget / area);
    const scale = Math.max(0.5, Math.min(wanted, allowed));
    return {
      width: Math.max(1, Math.round(w * scale)),
      height: Math.max(1, Math.round(h * scale)),
      ratio: scale,
      capped: scale < wanted,
    };
  }

  Object.assign(Studio, { debounce, query, canvasScale });
})();
