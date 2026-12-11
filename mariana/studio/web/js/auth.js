"use strict";

/* Studio.auth: the optional user access-control gate and the lock screen.
   The server answers the handshake and enforces the policy; this module renders
   sign-in and unlock, keeps the account chip current and prevents the page's
   own shortcuts from running while the screen is locked.  Locking never stops
   jobs, agents, terminals or streams: it only hides the workspace and makes the
   server refuse interaction until the account password is confirmed. */
(function () {
  const Studio = window.Studio;
  const { $, api } = Studio;

  const state = {
    status: null,
    waiters: [],
    wired: false,
    starting: null,
    unlocking: false,
  };

  function gate() {
    return $("auth-gate");
  }

  function lockScreen() {
    return $("lock-screen");
  }

  function settle(ok) {
    const waiters = state.waiters.splice(0);
    for (const resolve of waiters) resolve(ok);
  }

  function isLocked() {
    return Boolean(state.status && state.status.enabled
      && state.status.authenticated && state.status.locked);
  }

  function setLocked(locked) {
    const dialog = lockScreen();
    if (!dialog) return;
    const auth = state.status || {};
    if (locked) {
      if (Studio.overlay && Studio.overlay.closeAll) Studio.overlay.closeAll();
      if (!dialog.open) {
        try {
          dialog.showModal();
        } catch (error) {
          /* an already-open dialog keeps the same top-layer guarantee */
        }
      }
      $("lock-account").textContent = auth.user
        ? `Signed in as ${auth.user.display_name || auth.user.username}. `
          + "Confirm the password to unlock."
        : "Confirm your account password to unlock.";
      $("lock-error").textContent = "";
      document.body.classList.add("studio-locked");
      requestAnimationFrame(() => $("lock-password").focus());
      return;
    }
    if (dialog.open) dialog.close();
    document.body.classList.remove("studio-locked");
    $("lock-password").value = "";
    $("lock-error").textContent = "";
  }

  function paint(status) {
    state.status = status ? status.auth || status : null;
    const auth = state.status || {};
    const account = $("shell-account");
    if (account) {
      const user = auth.user;
      account.classList.toggle("hidden", !auth.enabled || !auth.authenticated || !user);
      if (user) {
        $("shell-account-name").textContent = user.display_name || user.username;
        account.title = `${user.display_name || user.username} · ${user.role}`;
      }
    }
    const lock = $("shell-lock");
    if (lock) {
      lock.classList.toggle("hidden", !auth.enabled || !auth.authenticated);
      lock.title = auth.locked ? "Studio is locked" : "Lock Studio";
    }
    if (!auth.enabled) {
      setLocked(false);
      gate().classList.add("hidden");
      settle(true);
      return;
    }
    if (auth.authenticated && auth.locked) {
      gate().classList.add("hidden");
      setLocked(true);
      return;
    }
    setLocked(false);
    if (auth.authenticated) {
      gate().classList.add("hidden");
      settle(true);
      return;
    }
    gate().classList.remove("hidden");
    $("auth-title").textContent = "Sign in to Mariana Studio";
    $("auth-message").textContent = "Access control is enabled on this Studio.";
    $("auth-submit").textContent = "Sign in";
    $("auth-password").autocomplete = "current-password";
    $("auth-error").textContent = "";
    requestAnimationFrame(() => $("auth-username").focus());
  }

  async function refresh() {
    try {
      const data = await api("/api/auth/status");
      paint(data);
      return data.auth;
    } catch (error) {
      // An unreachable server is reported by the shell; neither gate is shown
      // so the offline message is visible instead of a sign-in form.
      return null;
    }
  }

  function waitForSignIn() {
    if (state.status && (!state.status.enabled
        || (state.status.authenticated && !state.status.locked))) {
      return Promise.resolve(true);
    }
    return new Promise(resolve => state.waiters.push(resolve));
  }

  async function submit(event) {
    event.preventDefault();
    const button = $("auth-submit");
    const error = $("auth-error");
    const username = $("auth-username").value.trim();
    const password = $("auth-password").value;
    if (!username || !password) {
      error.textContent = "Enter a username and password.";
      return;
    }
    error.textContent = "";
    button.disabled = true;
    try {
      await api("/api/auth/login", { body: { username, password } });
      $("auth-password").value = "";
      const reload = Boolean(Studio.views.current);
      await refresh();
      if (reload) window.location.reload();
    } catch (failure) {
      error.textContent = failure.message;
    } finally {
      button.disabled = false;
    }
  }

  async function lock() {
    const auth = state.status || {};
    if (!auth.enabled) {
      Studio.toast("Enable access control in Settings → Access to lock Studio.", "info");
      return;
    }
    if (!auth.authenticated || state.unlocking) return;
    try {
      const data = await api("/api/auth/lock", { body: {} });
      paint(data);
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  async function unlock(event) {
    event.preventDefault();
    if (state.unlocking) return;
    const error = $("lock-error");
    const password = $("lock-password").value;
    if (!password) {
      error.textContent = "Enter your account password.";
      return;
    }
    error.textContent = "";
    state.unlocking = true;
    $("lock-submit").disabled = true;
    try {
      const data = await api("/api/auth/unlock", { body: { password } });
      $("lock-password").value = "";
      paint(data);
    } catch (failure) {
      error.textContent = failure.message;
      $("lock-password").select();
    } finally {
      state.unlocking = false;
      $("lock-submit").disabled = false;
    }
  }

  function signOut() {
    void (async () => {
      try {
        await api("/api/auth/logout", { body: {} });
      } catch (error) {
        /* the session is gone either way */
      }
      const auth = state.status || {};
      auth.authenticated = false;
      auth.locked = false;
      auth.user = null;
      paint({ auth });
    })();
  }

  function accountMenu(anchor) {
    const user = (state.status && state.status.user) || {};
    const items = [
      { heading: user.display_name || user.username || "Account" },
      { label: "Access settings", icon: "shield",
        onSelect: () => Studio.views.go("settings", { tab: "access" }) },
    ];
    if (state.status && state.status.enabled && state.status.authenticated) {
      items.push({ label: "Lock Studio", icon: "lock", onSelect: () => void lock() });
    }
    items.push(
      "separator",
      { label: "Sign out", icon: "external", danger: true, onSelect: signOut },
    );
    Studio.overlay.menu(anchor, items, { label: "Account", align: "start" });
  }

  /* The page's global shortcuts listen on window/doc bubble phases.  A capture
     listener here sees the event first and stops it while locked; only typing
     and navigation inside the unlock form are allowed through. */
  function guardKey(event) {
    if (!isLocked()) return;
    const dialog = lockScreen();
    const inside = Boolean(dialog && event.target && dialog.contains(event.target));
    const functionKey = /^F\d+$/.test(event.key || "");
    const shortcut = event.ctrlKey || event.metaKey || event.altKey;
    const paste = inside && event.ctrlKey && String(event.key).toLowerCase() === "v";
    if (inside && event.key !== "Escape" && !functionKey && (!shortcut || paste)) {
      // Typing and Tab reach the form, but no global shortcut handler sees them.
      event.stopImmediatePropagation();
      return;
    }
    event.preventDefault();
    event.stopImmediatePropagation();
  }

  function guardPointer(event) {
    if (!isLocked()) return;
    const dialog = lockScreen();
    if (dialog && event.target && dialog.contains(event.target)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
  }

  function mount() {
    if (state.wired) return;
    state.wired = true;
    $("auth-form").addEventListener("submit", event => {
      event.preventDefault();
      void submit(event);
    });
    $("lock-form").addEventListener("submit", event => { void unlock(event); });
    $("lock-signout").addEventListener("click", signOut);
    $("shell-lock").addEventListener("click", () => void lock());
    $("shell-account").addEventListener("click", event => accountMenu(event.currentTarget));
    const dialog = lockScreen();
    if (dialog) {
      dialog.addEventListener("cancel", event => {
        // Escape must not dismiss the lock.
        event.preventDefault();
      });
    }
    for (const type of ["keydown", "keypress", "keyup", "pointerdown", "click", "wheel"]) {
      window.addEventListener(type, type === "keydown" || type === "keypress" || type === "keyup"
        ? guardKey : guardPointer, true);
    }
    window.addEventListener("contextmenu", event => {
      if (!isLocked()) return;
      event.preventDefault();
      event.stopImmediatePropagation();
    }, true);
    window.addEventListener("dragstart", event => {
      if (isLocked()) event.preventDefault();
    }, true);
    window.addEventListener("studio:unauthorized", () => {
      if (!state.status || !state.status.enabled) return;
      state.status.authenticated = false;
      state.status.locked = false;
      state.status.user = null;
      paint({ auth: state.status });
    });
    window.addEventListener("studio:locked", () => {
      if (!state.status || !state.status.enabled || !state.status.authenticated) return;
      state.status.locked = true;
      paint({ auth: state.status });
    });
  }

  async function ensure() {
    if (state.starting) return state.starting;
    mount();
    state.starting = (async () => {
      const auth = await refresh();
      if (!auth) return false;
      return waitForSignIn();
    })();
    try {
      return await state.starting;
    } finally {
      state.starting = null;
    }
  }

  Studio.auth = {
    ensure,
    refresh,
    mount,
    lock,
    signOut,
    waitForSignIn,
    get status() { return state.status; },
    get authenticated() {
      return Boolean(state.status && (!state.status.enabled
        || (state.status.authenticated && !state.status.locked)));
    },
    get locked() { return isLocked(); },
    get canWrite() { return Boolean(state.status && state.status.can_write); },
    get canAdmin() { return Boolean(state.status && state.status.can_admin); },
  };
})();
