"use strict";

/* Applied before first paint so the page never flashes the wrong theme.
   System is the default; System, Light and Dark are all remembered. */
(function () {
  var media = window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
  var mode = "system";
  var supported = ["system", "light", "dark", "paper", "midnight", "forest", "rose"];
  try {
    var stored = window.localStorage.getItem("mariana-theme");
    try { stored = JSON.parse(stored); } catch (error) { /* legacy raw value */ }
    if (supported.indexOf(stored) >= 0) mode = stored;
  } catch (error) {
    /* storage can be blocked; the system theme still applies */
  }
  var theme = mode === "system" ? (media && media.matches ? "dark" : "light") : mode;
  document.documentElement.dataset.theme = theme;
  document.documentElement.dataset.themeMode = mode;
  var colors = {
    light: "#f3f4f6", dark: "#282c33", midnight: "#282c33",
    paper: "#f4f0e7", forest: "#edf2ec", rose: "#f7eff1"
  };
  var meta = document.getElementById ? document.getElementById("app-theme-color") : null;
  if (meta) meta.setAttribute("content", colors[theme] || colors.light);
})();
