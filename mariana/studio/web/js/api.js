"use strict";

/* Studio API client: JSON requests, server-sent event streams and live feeds.
   Every view uses these; none of them knows about a particular endpoint. */
(function () {
  const Studio = window.Studio;

  class ApiError extends Error {
    constructor(message, status, code, requestId) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.code = code || "";
      this.requestId = requestId || "";
    }
  }

  async function readError(response) {
    let message = `Request failed (${response.status})`;
    let code = "";
    let requestId = "";
    try {
      const data = await response.json();
      if (data && data.error) message = String(data.error);
      if (data && data.code) code = String(data.code);
      if (data && data.detail && data.detail.request_id) {
        requestId = String(data.detail.request_id);
        message = `${message} (request ${requestId})`;
      }
    } catch (error) {
      /* a non-JSON error body keeps the generic message */
    }
    return new ApiError(message, response.status, code, requestId);
  }

  function request(path, options) {
    const method = options.method || (options.body === undefined ? "GET" : "POST");
    const init = { method, headers: { Accept: options.accept || "application/json" }, signal: options.signal };
    if (method !== "GET") {
      // The server only accepts writes that carry a JSON content type.
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(options.body === undefined ? {} : options.body);
    }
    return fetch(path, init).catch(error => {
      if (error.name === "AbortError") throw error;
      throw new ApiError("Cannot reach Mariana Studio. Check that the server is still running.", 0, "offline");
    });
  }

  function noteAuth(response, error) {
    if (typeof window.dispatchEvent !== "function") return;
    if (response.status === 401) {
      window.dispatchEvent(new CustomEvent("studio:unauthorized"));
    } else if (response.status === 423 || (error && error.code === "locked")) {
      window.dispatchEvent(new CustomEvent("studio:locked"));
    }
  }

  /* JSON request.  Rejects with ApiError carrying .status and .code. */
  async function api(path, options = {}) {
    const response = await request(path, options);
    if (!response.ok) {
      const error = await readError(response);
      noteAuth(response, error);
      throw error;
    }
    const type = response.headers.get("Content-Type") || "";
    return type.includes("json") ? response.json() : response.text();
  }

  /* POST a body and read the server-sent events of the reply as they arrive.
     Returns ``{terminal}``: true when the stream carried a ``done`` or
     ``error`` event, so a dropped connection is not mistaken for success. */
  async function stream(path, body, options = {}) {
    const response = await request(path, { body, signal: options.signal, accept: "text/event-stream" });
    if (!response.ok) {
      const error = await readError(response);
      noteAuth(response, error);
      throw error;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let terminal = false;
    const consume = frame => {
      /* Frames usually contain one data line.  Walk newline offsets instead of
         splitting a new array for every event. */
      let start = 0;
      for (;;) {
        const newline = frame.indexOf("\n", start);
        const end = newline < 0 ? frame.length : newline;
        if (frame.startsWith("data:", start)) {
          const payload = frame.slice(start + 5, end).trim();
          if (payload && payload !== "[DONE]") {
            let event = null;
            let parsed = false;
            try {
              event = JSON.parse(payload);
              parsed = true;
            } catch (error) {
              parsed = false;
            }
            if (parsed) {
              if (event && (event.type === "done" || event.type === "error")) terminal = true;
              if (options.onEvent) options.onEvent(event);
            }
          }
        }
        if (newline < 0) break;
        start = newline + 1;
      }
    };
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let start = 0;
      let end;
      while ((end = buffer.indexOf("\n\n", start)) >= 0) {
        consume(buffer.slice(start, end));
        start = end + 2;
      }
      if (start) buffer = buffer.slice(start);
    }
    buffer += decoder.decode();
    if (buffer.trim()) consume(buffer);
    return { terminal };
  }

  /* Follow a server-sent event feed.  ``path`` may be a function so a consumer
     can advance a cursor when reconnecting.  The connection is dropped while
     the tab is hidden: browsers allow only a few connections per origin, and an
     idle tab holding them would stall every other Studio tab. */
  function subscribe(path, onMessage, onState) {
    let source = null;
    let closed = false;
    let delay = 1000;
    let timer = null;

    function disconnect() {
      clearTimeout(timer);
      timer = null;
      if (source) source.close();
      source = null;
    }

    function connect() {
      if (closed || source || document.hidden) return;
      source = new EventSource(typeof path === "function" ? path() : path);
      source.onopen = () => {
        delay = 1000;
        if (onState) onState(true);
      };
      source.onmessage = event => {
        let data = null;
        try {
          data = JSON.parse(event.data);
        } catch (error) {
          return;
        }
        try {
          onMessage(data);
        } catch (error) {
          console.error(`Feed handler for ${path} failed`, error);
        }
      };
      source.onerror = () => {
        disconnect();
        if (onState) onState(false);
        if (!closed) timer = setTimeout(connect, delay);
        delay = Math.min(delay * 2, 15000);
      };
    }

    function onVisibility() {
      if (document.hidden) disconnect();
      else connect();
    }

    document.addEventListener("visibilitychange", onVisibility);
    connect();
    return {
      close() {
        closed = true;
        document.removeEventListener("visibilitychange", onVisibility);
        disconnect();
      },
    };
  }

  Object.assign(Studio, { ApiError, api, stream, subscribe });
})();
