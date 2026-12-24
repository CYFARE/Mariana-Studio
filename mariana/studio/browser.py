"""A persistent browser panel shared by the IDE user and the coding agent.

The panel is a real Playwright browser with its own on-disk profile, not an
HTTP scraper.  It runs headless by default so the dock is the only browser
surface; set ``MARIANA_BROWSER_HEADLESS=0`` to open a headed window when a site
needs one.  Cookies and logins survive a restart because the profile is
persistent.  The Studio UI shows the live page as a JPEG frame and forwards
mouse and keyboard input, and the agent's browser abilities drive the same page
instead of starting a fresh throw-away context.

All Playwright work happens on one daemon thread.  Playwright's synchronous
objects are not safe to use from several request threads, and the panel and an
agent tool call must not interleave halfway through a navigation.  Public
methods therefore submit a command to a small queue and wait for its result.
"""

from __future__ import annotations

import base64
import fnmatch
import json
import math
import os
import queue
import re
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path

from .. import browser_runtime
from ..agents.envguard import sanitize_environment
from ..workspace import ensure_workspace, read_json, write_json
from .errors import BadRequestError, ConflictError, StudioError, UnavailableError
from .validation import bounded_int, flag

VIEWPORT = {"width": 1280, "height": 800}
FRAME_QUALITY = 62
MAX_URL_CHARS = 2_048
MAX_TEXT_CHARS = 200_000
MAX_INPUT_TEXT = 20_000
MAX_KEY_CHARS = 40
MAX_SCROLL = 10_000
MAX_DOM_MATCHES = 100
MAX_EVAL_CHARS = 200_000
MAX_COOKIES = 500
MAX_PAGES = 20
MAX_STORAGE_ITEMS = 500
MAX_SESSIONS = 50
MAX_NETWORK_ENTRIES = 300
MAX_CONSOLE_ENTRIES = 200
MAX_PAGE_ERRORS = 100
MAX_DIALOG_HISTORY = 50
MAX_DOWNLOADS = 50
MAX_ROUTE_RULES = 50
MAX_RULE_BODY = 200_000
MAX_LOG_TEXT = 2_000
MAX_FRAME_COUNT = 50
BROWSER_PERMISSIONS = frozenset({
    "accelerometer", "ambient-light-sensor", "background-sync", "camera",
    "clipboard-read", "clipboard-write", "geolocation", "gyroscope", "local-fonts",
    "magnetometer", "microphone", "midi", "midi-sysex", "notifications",
    "payment-handler", "persistent-storage", "publickey-credentials-get",
    "screen-wake-lock", "storage-access", "sync-xhr", "usb", "window-management",
    "xr-spatial-tracking",
})
_SENSITIVE_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key",
    "x-auth-token", "api-key", "x-access-token",
})
FRAME_MAX_AGE = 0.02
# Live frames come from Chromium's CDP Page.startScreencast while the panel is
# viewing.  The worker pumps Playwright's event loop between commands so pushed
# frames are delivered without a screenshot command blocking input, and stops
# the stream when no frame has been requested for this long.
SCREENCAST_IDLE_SECONDS = 12.0
SCREENCAST_FIRST_FRAME_WAIT = 0.6
SCREENCAST_POLL_SECONDS = 0.008
SCREENCAST_PUMP_MS = 8
# Interactive actions fail fast on a missing, hidden or inert control instead
# of burning the whole caller timeout; wait_for and navigation still use the
# requested timeout.
ACTION_WAIT_MS = 6_000
DOM_ACTIONS = frozenset({
    "query", "text", "html", "attribute", "value", "bbox", "set_text", "set_html",
    "insert_html", "set_attribute", "remove_attribute", "fill", "select", "check",
    "uncheck", "click", "dblclick", "rightclick", "hover", "press", "type", "clear",
    "focus", "blur", "scroll_into_view", "remove", "wait_for", "count", "exists",
    "visible", "enabled", "checked", "focused", "computed", "outer_html",
    "text_content", "accessible_name", "role",
})
CONTEXT_ACTIONS = frozenset({
    "info", "open", "switch", "close", "viewport", "headers", "offline", "media",
    "geolocation", "permissions", "timezone", "route", "unroute", "routes",
    "network", "console", "performance", "frames", "dialog", "clear_logs",
})
SESSION_ACTIONS = frozenset({
    "info", "cookies", "set_cookie", "remove_cookie", "clear_cookies", "storage",
    "set_storage", "remove_storage", "clear_storage", "save", "list", "restore",
    "delete", "clear",
})
_SESSION_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,48}\Z")


_SAFE_SCHEMES = frozenset({"http", "https"})
_STATE_KEYS = ("url", "title", "headless", "dialog", "viewport")


def _redact_headers(value) -> dict[str, str]:
    """Bound and mask request/response headers kept for inspection."""
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, str] = {}
    for index, (key, item) in enumerate(value.items()):
        if index >= 40:
            break
        name = str(key or "")[:100]
        text = str(item if item is not None else "")[:300]
        if name.lower() in _SENSITIVE_HEADERS:
            text = "[redacted]"
        cleaned[name] = text
    return cleaned


def _rule_matches(rule: dict, url: str) -> bool:
    pattern = str(rule.get("pattern") or "")
    if not pattern:
        return False
    if any(token in pattern for token in "*?["):
        return fnmatch.fnmatch(url, pattern)
    return url == pattern or pattern in url


def _status_matches(entry_status, wanted) -> bool:
    if wanted in (None, ""):
        return True
    if entry_status is None:
        return False
    text = str(wanted).strip().lower()
    try:
        code = int(entry_status)
    except (TypeError, ValueError):
        return False
    if text.endswith("xx") and text[:1].isdigit():
        return code // 100 == int(text[0])
    if text == "error":
        return code == 0 or code >= 400
    if text == "ok":
        return code < 400
    try:
        return code == int(text)
    except ValueError:
        return False

_LINKS_SCRIPT = r"""
() => {
  const out = [];
  const seen = new Set();
  const clean = value => String(value || '').replace(/\s+/g, ' ').trim();
  const quote = value => String(value).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  for (const anchor of document.querySelectorAll('a[href]')) {
    const href = String(anchor.getAttribute('href') || '').trim();
    if (!href || href.startsWith('javascript:') || href.startsWith('#') || seen.has(href)) continue;
    seen.add(href);
    const text = clean(anchor.innerText || anchor.textContent || '').slice(0, 160);
    const item = {text: text, href: href.slice(0, 1000)};
    const id = String(anchor.id || '').trim();
    const name = String(anchor.getAttribute('name') || '').trim();
    const aria = String(anchor.getAttribute('aria-label') || '').trim();
    let selector = '';
    if (/^[A-Za-z][A-Za-z0-9_-]{0,80}$/.test(id)) selector = '#' + id;
    else if (name) selector = '[name="' + quote(name.slice(0, 100)) + '"]';
    else if (aria) selector = '[aria-label="' + quote(aria.slice(0, 120)) + '"]';
    else if (text) selector = 'text="' + quote(text.slice(0, 100)) + '"';
    if (selector) item.selector = selector;
    out.push(item);
    if (out.length >= 50) break;
  }
  return out;
}
"""

_FORMS_SCRIPT = r"""
() => {
  const out = [];
  const clean = value => String(value || '').replace(/\s+/g, ' ').trim();
  const quote = value => String(value).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  for (const control of document.querySelectorAll('input, textarea, select, button')) {
    const style = window.getComputedStyle(control);
    const rect = control.getBoundingClientRect();
    if (!(rect.width > 0 && rect.height > 0) || style.visibility === 'hidden' || style.display === 'none') continue;
    const tag = String(control.tagName || '').toLowerCase();
    const type = String(control.getAttribute('type') || '').slice(0, 40);
    const name = String(control.getAttribute('name') || '').slice(0, 100);
    const placeholder = String(control.getAttribute('placeholder') || '').slice(0, 160);
    const rawAria = String(control.getAttribute('aria-label') || '').trim();
    let label = clean(rawAria).slice(0, 160);
    if (!label && tag === 'button') label = clean(control.innerText || control.textContent || '').slice(0, 160);
    const id = String(control.id || '').trim();
    let selector = '';
    if (/^[A-Za-z][A-Za-z0-9_-]{0,80}$/.test(id)) selector = '#' + id;
    else if (name) selector = '[name="' + quote(name) + '"]';
    else if (rawAria) selector = '[aria-label="' + quote(rawAria.slice(0, 120)) + '"]';
    else if (label) selector = 'text="' + quote(label.slice(0, 100)) + '"';
    const item = {tag: tag, type: type, name: name, placeholder: placeholder, label: label};
    if (control.disabled) item.disabled = true;
    if (control.inert === true || (control.hasAttribute && control.hasAttribute('inert'))
        || (control.closest && control.closest('[inert]'))) item.inert = true;
    if (selector) item.selector = selector;
    if (item.name || item.placeholder || item.label || selector) out.push(item);
    if (out.length >= 40) break;
  }
  return out;
}
"""

_PAGE_INFO_SCRIPT = r"""
() => {
  const clean = value => String(value || '').replace(/\s+/g, ' ').trim();
  const headings = [];
  for (const node of document.querySelectorAll('h1,h2,h3,h4,h5,h6')) {
    const text = clean(node.innerText || node.textContent).slice(0, 200);
    if (!text) continue;
    const item = {level: Number(String(node.tagName || 'h1').slice(1)) || 1, text: text};
    const id = String(node.id || '').trim();
    if (/^[A-Za-z][A-Za-z0-9_-]{0,80}$/.test(id)) item.selector = '#' + id;
    headings.push(item);
    if (headings.length >= 50) break;
  }
  const meta = {};
  for (const node of document.querySelectorAll('meta[name],meta[property]')) {
    const key = clean(node.getAttribute('name') || node.getAttribute('property')).slice(0, 80);
    const content = clean(node.getAttribute('content')).slice(0, 300);
    if (key && content && !(key in meta)) meta[key] = content;
  }
  const active = document.activeElement;
  let activeInfo = null;
  if (active && active !== document.body) {
    activeInfo = {tag: String(active.tagName || '').toLowerCase()};
    const id = String(active.id || '').trim();
    if (id) activeInfo.id = id.slice(0, 120);
    const name = clean(active.getAttribute('name') || active.getAttribute('aria-label') || '').slice(0, 120);
    if (name) activeInfo.name = name;
  }
  const selection = window.getSelection ? String(window.getSelection() || '').slice(0, 2000) : '';
  return {lang: document.documentElement.lang || '', headings: headings,
          meta: meta, active: activeInfo, selection: selection,
          scroll: {x: Math.round(window.scrollX || 0), y: Math.round(window.scrollY || 0),
                   width: Math.round(document.documentElement.scrollWidth || 0),
                   height: Math.round(document.documentElement.scrollHeight || 0)},
          viewport: {width: window.innerWidth || 0, height: window.innerHeight || 0}};
}
"""

_ELEMENT_STATE_SCRIPT = r"""
(els) => els.slice(0, 50).map((el, index) => {
  const style = window.getComputedStyle(el);
  const rect = el.getBoundingClientRect();
  return {
    index: index,
    tag: String(el.tagName || '').toLowerCase(),
    visible: rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none',
    enabled: !el.disabled,
    inert: el.inert === true || (el.hasAttribute && el.hasAttribute('inert'))
      || !!(el.closest && el.closest('[inert]')),
    readOnly: !!el.readOnly,
  };
})
"""


class _Box:
    """One queued command's result slot."""

    __slots__ = ("event", "value", "error", "cancelled")

    def __init__(self):
        self.event = threading.Event()
        self.value = None
        self.error = None
        self.cancelled = False


def playwright_available() -> bool:
    """Whether the optional Playwright package can be imported.

    ``invalidate_caches`` makes the panel's Check again action see a package
    installed by the dependency manager or pip while Studio is running.
    """
    return browser_runtime.playwright_available()


def browser_binary() -> str:
    """A system Chrome/Chromium binary, or the environment override."""
    return browser_runtime.system_chromium()


def _playwright_cache_roots() -> list[Path]:
    return browser_runtime.cache_roots()


def _playwright_expected_browsers() -> list[str]:
    """Cache folder names the installed Playwright package expects."""
    return browser_runtime.expected_browsers()


def playwright_browser_present() -> bool:
    """Whether Playwright's matching Chromium build is installed in a cache."""
    return browser_runtime.browser_present(_playwright_cache_roots(),
                                           _playwright_expected_browsers())


def browser_runtime_ready() -> bool:
    """Whether a usable Chrome/Chromium exists for the panel."""
    return bool(browser_binary()) or playwright_browser_present()


def _headless() -> bool:
    """The panel is headless unless a headed window was explicitly requested."""
    override = os.environ.get("MARIANA_BROWSER_HEADLESS")
    if override is not None:
        return override.strip().lower() not in {"0", "false", "no", "off"}
    return True


def _install_hint() -> str:
    """An actionable reason when the panel cannot start, or an empty string."""
    if not playwright_available():
        return (
            'The embedded browser needs Playwright. Open Dependencies in Studio and '
            'install **Embedded browser**, or run `pip install playwright` and then '
            '`python -m playwright install chromium` once. A system Chrome, Chromium '
            'or Edge can be used instead of the download.'
        )
    if not browser_runtime_ready():
        return (
            'Playwright is installed but no matching browser build was found. Open '
            'Dependencies in Studio and install **Embedded browser**, or run '
            '`python -m playwright install chromium` once.'
        )
    return ""


def _clean_url(value) -> str:
    """Validate one navigable URL; user navigation and agent calls use this."""
    url = str(value or "").strip()
    if not url:
        raise BadRequestError("Enter a URL to open in the browser")
    if len(url) > MAX_URL_CHARS:
        raise BadRequestError(f"Browser URLs are limited to {MAX_URL_CHARS} characters")
    if url.lower() == "about:blank":
        # The panel's empty page. Clients echo the current URL back and must not
        # turn it into https://about:blank, which has no valid host and port.
        return "about:blank"
    # Chrome normalizes a backslash to a path separator, so a URL such as
    # ``http://example.com\@127.0.0.1`` can pass a hostname check and then reach
    # localhost.  Reject the ambiguity instead of guessing how each engine parses it.
    if "\\" in url:
        raise BadRequestError("Browser URLs cannot contain backslashes; use / instead")
    if any(char.isspace() or ord(char) < 0x20 or ord(char) == 0x7f for char in url):
        raise BadRequestError("Browser URLs cannot contain spaces or control characters")
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = parsed.hostname
        # Accessing .port validates it: Playwright otherwise receives a URL such
        # as https://example.com:notaport and reports a raw protocol error.
        parsed.port
    except ValueError:
        raise BadRequestError(
            "The browser URL has an invalid host or port; use a numeric port such as "
            "https://example.com:8443") from None
    if parsed.scheme not in _SAFE_SCHEMES or not hostname:
        raise BadRequestError("Browser URLs must be full http:// or https:// addresses")
    if parsed.username or parsed.password:
        raise BadRequestError(
            "Browser URLs cannot contain a username or password; sign in on the page instead")
    return url


def _clean_text(value, limit: int = MAX_TEXT_CHARS) -> str:
    text = str(value or "")
    return text[:limit]


def _optional_url(value) -> str | None:
    text = str(value or "").strip()
    return _clean_url(text) if text else None


_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
# Chromium owns framing, connection and routing headers.  Letting a model set
# Host would bypass the URL guard through a reverse proxy's virtual host.
_MANAGED_HEADERS = frozenset({
    "host", "content-length", "transfer-encoding", "connection", "upgrade",
    "te", "trailer", "proxy-authorization", "proxy-authenticate",
})


def _clean_headers(value) -> dict:
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise BadRequestError("headers must be a JSON object")
    if len(value) > 50:
        raise BadRequestError("headers may contain at most 50 entries")
    cleaned = {}
    for key, item in value.items():
        name = str(key or "").strip()
        text = str(item if item is not None else "")
        if not name or len(name) > 100 or not _HEADER_NAME.fullmatch(name):
            raise BadRequestError(
                "Every custom header name must be a valid HTTP token under 100 characters")
        if name.lower() in _MANAGED_HEADERS:
            raise BadRequestError(
                f"The {name} header is managed by the browser and cannot be overridden")
        if len(text) > 4_000 or any(
                (ord(char) < 0x20 and char != "\t") or ord(char) == 0x7f
                for char in text):
            raise BadRequestError(
                "Custom header values cannot contain line breaks or control characters "
                "and must stay under 4,000 characters")
        cleaned[name] = text
    return cleaned


def _launch_attempts(headless: bool, executable: str) -> list[dict]:
    """Persistent-context launch shapes, headed first when requested.

    A real Chrome or Chromium install is tried before Playwright's bundled
    build, and the full Chromium build in the new headless mode is tried before
    the old headless shell.  The final attempt is always headless so a server
    without a display still opens the panel.
    """
    extra = browser_runtime.PANEL_ARGS
    if headless:
        return browser_runtime.headless_attempts(executable, extra_args=extra)
    attempts = [browser_runtime.launch_options(
        False, executable=executable, extra_args=extra)]
    for options in browser_runtime.headless_attempts(executable, extra_args=extra):
        if options not in attempts:
            attempts.append(options)
    return attempts


class PlaywrightEngine:
    """One persistent Playwright context.  Every method runs on the service thread."""

    running = False

    def __init__(self, config: dict):
        self.profile = Path(config["profile"])
        self.headless = bool(config.get("headless"))
        self.viewport = dict(config.get("viewport") or VIEWPORT)
        self.executable = str(config.get("executable") or "")
        self.home = str(config.get("home") or "").strip()
        self.sessions = Path(config.get("sessions") or (self.profile.parent / "sessions"))
        self._offline = False
        self._header_names: list[str] = []
        self._playwright = None
        self._context = None
        self._page = None
        self._guard = None
        self._allow_private = True
        self._dialog = ""
        self._last_url = ""
        self._last_title = ""
        self._user_agent = ""
        self._capture = config.get("capture")
        self._capture_session = str(config.get("capture_session") or "browser-panel")
        self._pending_requests: dict[int, dict] = {}
        self._pending_order: deque = deque()
        self._watched_pages: set[int] = set()
        self._cdp = None
        self._screencast_page = None
        self._screencast_active = False
        self._screencast_frame: bytes | None = None
        self._screencast_quality = FRAME_QUALITY
        self._screencast_activity = 0.0
        self._screencast_seq = 0
        self._network: deque = deque()
        self._network_by_request: dict[int, dict] = {}
        self._network_seq = 0
        self._console: deque = deque()
        self._page_errors: deque = deque()
        self._dialogs: deque = deque()
        self._downloads: deque = deque()
        self._dialog_policy = {"accept": False, "prompt_text": ""}
        self._rules: list[dict] = []
        self._rule_seq = 0
        self._permissions: list[str] = []
        self._permission_origin = ""
        self._timezone = ""
        self._timezone_sessions: dict[int, object] = {}
        self._geolocation = None

    # -- lifecycle --------------------------------------------------------
    def start(self) -> dict:
        from playwright.sync_api import sync_playwright

        self.profile.mkdir(parents=True, exist_ok=True)
        self._playwright = sync_playwright().start()
        binary = self.executable
        if not binary:
            try:
                binary = str(getattr(self._playwright.chromium, "executable_path", "") or "")
            except Exception:  # noqa: BLE001 - a driver without a resolved path
                binary = ""
        # Headless Chromium otherwise sends `HeadlessChrome/...`, which sites such
        # as x.com reject with HTTP 403 before the page can render.
        self._user_agent = browser_runtime.chrome_user_agent(
            browser_runtime.binary_version(binary))
        attempts = _launch_attempts(self.headless, self.executable)
        failures = []
        for options in attempts:
            attempt = {
                "user_data_dir": str(self.profile),
                "viewport": {"width": int(self.viewport["width"]),
                             "height": int(self.viewport["height"])},
                "locale": "en-US",
                "ignore_default_args": ["--enable-automation"],
                "env": sanitize_environment(os.environ),
                **options,
            }
            if options["headless"] and self._user_agent:
                attempt["user_agent"] = self._user_agent
            try:
                self._context = self._playwright.chromium.launch_persistent_context(**attempt)
                self.headless = bool(options["headless"])
                self.executable = str(options.get("executable_path") or "")
                break
            except Exception as failure:  # noqa: BLE001 - try the next launch shape
                failures.append(failure)
        if self._context is None:
            self._playwright.stop()
            self._playwright = None
            raise RuntimeError(browser_runtime.launch_failure(failures)) \
                from (failures[-1] if failures else None)
        self._context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});")
        try:
            self._context.route("**/*", self._route)
        except Exception:  # noqa: BLE001 - an older Playwright can still load the page
            pass
        self._context.on("page", self._adopt_page)
        self._context.on("close", self._context_closed)
        pages = [page for page in self._context.pages if not page.is_closed()]
        self._page = pages[-1] if pages else self._context.new_page()
        self._watch_page(self._page)
        if self.home:
            try:
                self._page.goto(self.home, wait_until="domcontentloaded", timeout=20_000)
            except Exception:  # noqa: BLE001 - a slow home page must not fail the launch
                pass
        try:
            self.sessions.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            pass
        self.running = True
        return self.state()

    def close(self) -> None:
        self.running = False
        self._stop_screencast()
        for closer in (getattr(self._context, "close", None),
                       getattr(self._playwright, "stop", None)):
            if closer is None:
                continue
            try:
                closer()
            except Exception:  # noqa: BLE001 - shutdown must finish
                pass
        self._context = None
        self._playwright = None
        self._page = None
        self._pending_requests.clear()
        self._pending_order.clear()
        self._watched_pages.clear()
        for session in self._timezone_sessions.values():
            try:
                session.detach()
            except Exception:  # noqa: BLE001
                pass
        self._timezone_sessions.clear()
        self._network.clear()
        self._network_by_request.clear()
        self._console.clear()
        self._page_errors.clear()
        self._dialogs.clear()
        self._downloads.clear()
        self._rules.clear()
        self._screencast_frame = None

    # -- pushed live frames -----------------------------------------------
    def _stop_screencast(self) -> None:
        cdp = self._cdp
        active = self._screencast_active
        self._cdp = None
        self._screencast_page = None
        self._screencast_active = False
        self._screencast_frame = None
        self._screencast_seq = 0
        if cdp is None:
            return
        if active:
            try:
                cdp.send("Page.stopScreencast")
            except Exception:  # noqa: BLE001 - a closing page drops the session
                pass
        detach = getattr(cdp, "detach", None)
        if detach is not None:
            try:
                detach()
            except Exception:  # noqa: BLE001
                pass

    def _on_screencast_frame(self, event) -> None:
        if not isinstance(event, dict):
            return
        cdp = self._cdp
        session_id = event.get("sessionId")
        if session_id is not None and cdp is not None:
            try:
                # Acknowledge every frame or Chromium stops sending new ones.
                cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
            except Exception:  # noqa: BLE001 - the session closed mid-frame
                pass
        data = event.get("data")
        if not isinstance(data, str) or not data:
            return
        try:
            self._screencast_frame = base64.b64decode(data)
        except Exception:  # noqa: BLE001 - ignore a damaged frame
            return
        self._screencast_activity = time.monotonic()
        self._screencast_seq += 1

    def _pump_events(self, milliseconds: int = SCREENCAST_PUMP_MS) -> bool:
        """Let Playwright dispatch CDP screencast events on the worker thread."""
        page = self._screencast_page
        if page is None or not self._screencast_active:
            return False
        try:
            page.wait_for_timeout(int(milliseconds))
            return True
        except Exception:  # noqa: BLE001 - the page or CDP session is gone
            self._stop_screencast()
            return False

    def needs_pump(self) -> bool:
        """Whether the worker should keep pumping frames while the queue is idle."""
        if not self._screencast_active or not self.running:
            return False
        page = self._screencast_page
        if page is None:
            return False
        try:
            if page.is_closed():
                self._stop_screencast()
                return False
        except Exception:  # noqa: BLE001
            self._stop_screencast()
            return False
        return True

    def pump(self) -> None:
        """Deliver queued screencast frames, stopping an idle stream."""
        if not self._screencast_active:
            return
        if time.monotonic() - self._screencast_activity > SCREENCAST_IDLE_SECONDS:
            self._stop_screencast()
            return
        self._pump_events()

    def _start_screencast(self, page, quality: int) -> bool:
        self._stop_screencast()
        context = self._context
        new_session = getattr(context, "new_cdp_session", None) if context is not None else None
        if not callable(new_session):
            return False
        try:
            cdp = new_session(page)
        except Exception:  # noqa: BLE001 - non-Chromium engines have no CDP session
            return False
        self._cdp = cdp
        self._screencast_page = page
        self._screencast_active = True
        self._screencast_quality = int(quality)
        self._screencast_frame = None
        self._screencast_seq = 0
        try:
            cdp.on("Page.screencastFrame", self._on_screencast_frame)
            cdp.send("Page.startScreencast", {
                "format": "jpeg",
                "quality": int(quality),
                "maxWidth": int(self.viewport["width"]),
                "maxHeight": int(self.viewport["height"]),
                "everyNthFrame": 1,
            })
        except Exception:  # noqa: BLE001 - fall back to one-off screenshots
            self._stop_screencast()
            return False
        return True

    def state(self) -> dict:
        self._last_url = self._safe_url()
        self._last_title = self._safe_title()
        return {
            "url": self._last_url,
            "title": self._last_title,
            "headless": self.headless,
            "dialog": self._dialog,
            "viewport": dict(self.viewport),
        }

    def _frame_state(self) -> dict:
        """Frame metadata without a second cross-process title lookup.

        ``page.title()`` is a round-trip to the browser; asking for it on every
        screenshot at several frames per second is measurable.  The title is
        refreshed by ``state()`` on navigation and actions, and lazily here when
        it is still empty.
        """
        self._last_url = self._safe_url()
        if not self._last_title:
            self._last_title = self._safe_title()
        return {
            "url": self._last_url,
            "title": self._last_title,
            "headless": self.headless,
            "dialog": self._dialog,
            "viewport": dict(self.viewport),
        }

    def _context_alive(self) -> bool:
        try:
            context = self._context
            browser = context.browser if context is not None else None
            return bool(browser is not None and browser.is_connected())
        except Exception:  # noqa: BLE001 - an inaccessible context is closed
            return False

    @property
    def page(self):
        if self._page is not None and not self._page.is_closed():
            return self._page
        pages = [page for page in (self._context.pages if self._context else [])
                 if not page.is_closed()]
        if pages:
            self._stop_screencast()
            self._page = pages[-1]
            self._watch_page(self._page)
            return self._page
        if self._context is not None and self.running:
            try:
                self._stop_screencast()
                self._page = self._context.new_page()
                self._watch_page(self._page)
                self._apply_timezone(self._page)
                return self._page
            except Exception:  # noqa: BLE001 - the context is closing
                return None
        return None

    def _adopt_page(self, page) -> None:
        self._stop_screencast()
        self._page = page
        self._watch_page(page)
        self._apply_timezone(page)
        try:
            page.bring_to_front()
        except Exception:  # noqa: BLE001 - a popup can be closed immediately
            pass

    def _context_closed(self, *args) -> None:
        self.running = False

    def _watch_page(self, page) -> None:
        """Follow popups, record inspection telemetry and capture traffic."""
        marker = id(page)
        if marker in self._watched_pages:
            return
        self._watched_pages.add(marker)
        for event, handler in (
            ("dialog", self._on_dialog),
            ("request", self._on_request),
            ("response", self._on_response),
            ("requestfailed", self._on_request_failed),
            ("console", self._on_console),
            ("pageerror", self._on_page_error),
            ("download", self._on_download),
        ):
            try:
                page.on(event, handler)
            except Exception:  # noqa: BLE001 - an older Playwright may lack an event
                pass

    def _append_network(self, entry: dict, key: int) -> None:
        entry["_request_key"] = key
        self._network.append(entry)
        self._network_by_request[key] = entry
        while len(self._network) > MAX_NETWORK_ENTRIES:
            oldest = self._network.popleft()
            oldest_key = oldest.get("_request_key")
            if (oldest_key is not None
                    and self._network_by_request.get(oldest_key) is oldest):
                self._network_by_request.pop(oldest_key, None)

    @staticmethod
    def _public_network(entry: dict) -> dict:
        item = {key: value for key, value in entry.items()
                if not str(key).startswith("_")}
        if item.get("duration_ms") is not None:
            item["duration_ms"] = round(float(item["duration_ms"]), 2)
        return item

    def _on_request(self, request) -> None:
        try:
            url = str(getattr(request, "url", "") or "")
            if not url.startswith(("http://", "https://")):
                return
            key = id(request)
            try:
                headers = dict(request.headers or {})
            except Exception:  # noqa: BLE001
                headers = {}
            capture = self._capture is not None
            body = b""
            if capture:
                try:
                    body = request.post_data_buffer or b""
                except Exception:  # noqa: BLE001
                    body = b""
                if len(self._pending_requests) >= 400 and self._pending_order:
                    oldest = self._pending_order.popleft()
                    self._pending_requests.pop(oldest, None)
                self._pending_requests[key] = {
                    "ts": time.monotonic(),
                    "method": str(getattr(request, "method", "GET")),
                    "url": url, "headers": headers, "body": body,
                }
                self._pending_order.append(key)
            page_url = ""
            try:
                frame = getattr(request, "frame", None)
                if frame is not None:
                    page_url = str(getattr(frame, "url", "") or "")[:2_000]
            except Exception:  # noqa: BLE001
                page_url = ""
            self._network_seq += 1
            self._append_network({
                "id": self._network_seq,
                "ts": time.time(),
                "_started": time.monotonic(),
                "method": str(getattr(request, "method", "GET")),
                "url": url[:2_000],
                "resource_type": str(getattr(request, "resource_type", "") or ""),
                "headers": _redact_headers(headers),
                "status": None,
                "ok": None,
                "failure": "",
                "response_headers": {},
                "content_type": "",
                "size": None,
                "duration_ms": None,
                "body_preview": "",
                "page": page_url,
            }, key)
        except Exception:  # noqa: BLE001 - capture must never break the page
            pass

    def _emit_capture(self, entry: dict) -> None:
        if self._capture is None:
            return
        try:
            entry.setdefault("session_id", self._capture_session)
            self._capture(entry)
        except Exception:  # noqa: BLE001 - capture must never break the page
            pass

    def _on_response(self, response) -> None:
        try:
            request = response.request
            url = str(getattr(request, "url", "") or "")
            if not url.startswith(("http://", "https://")):
                return
            key = id(request)
            entry = self._network_by_request.pop(key, None)
            pending = self._pending_requests.pop(key, None)
            headers = {}
            try:
                headers = dict(response.headers or {})
            except Exception:  # noqa: BLE001
                headers = {}
            status = int(getattr(response, "status", 0) or 0)
            content_type = ""
            for name, value in headers.items():
                if str(name).lower() == "content-type":
                    content_type = str(value)[:200]
                    break
            if entry is not None:
                entry["status"] = status
                entry["ok"] = status < 400
                entry["response_headers"] = _redact_headers(headers)
                entry["content_type"] = content_type
                entry["duration_ms"] = (
                    (time.monotonic() - entry.get("_started", time.monotonic())) * 1000.0)
                entry["url"] = str(getattr(response, "url", url) or url)[:2_000]
                try:
                    length = headers.get("content-length") or headers.get("Content-Length")
                    if length:
                        entry["size"] = int(length)
                except (TypeError, ValueError):
                    pass
            body = b""
            if self._capture is not None:
                try:
                    length = headers.get("content-length") or headers.get("Content-Length")
                    if not length or int(length) <= 4_000_000:
                        body = response.body() or b""
                except Exception:  # noqa: BLE001 - redirects/closed responses have no body
                    body = b""
                if entry is not None and body:
                    lowered = content_type.lower()
                    if any(token in lowered for token in
                           ("text/", "json", "javascript", "xml")):
                        entry["body_preview"] = body[:4_000].decode(
                            "utf-8", errors="replace")
            duration = 0.0
            if pending is not None:
                duration = (time.monotonic() - pending.get("ts", time.monotonic())) * 1000.0
            self._emit_capture({
                "method": (pending or {}).get("method")
                or str(getattr(request, "method", "GET")),
                "url": url,
                "status": status,
                "request_headers": (pending or {}).get("headers") or {},
                "request_body": (pending or {}).get("body") or b"",
                "response_headers": headers, "response_body": body,
                "content_type": headers.get("content-type", ""),
                "duration_ms": duration, "note": "browser",
            })
        except Exception:  # noqa: BLE001
            pass

    def _on_request_failed(self, request) -> None:
        try:
            url = str(getattr(request, "url", "") or "")
            if not url.startswith(("http://", "https://")):
                return
            key = id(request)
            entry = self._network_by_request.pop(key, None)
            if entry is not None:
                entry["failure"] = str(getattr(request, "failure", "") or "failed")[:300]
                entry["ok"] = False
                if entry.get("status") is None:
                    entry["status"] = 0
                entry["duration_ms"] = (
                    (time.monotonic() - entry.get("_started", time.monotonic())) * 1000.0)
            pending = self._pending_requests.pop(key, None) or {}
            duration = (time.monotonic() - pending.get("ts", time.monotonic())) * 1000.0
            self._emit_capture({
                "method": pending.get("method") or str(getattr(request, "method", "GET")),
                "url": url, "status": 0,
                "request_headers": pending.get("headers") or {},
                "request_body": pending.get("body") or b"",
                "response_headers": {}, "response_body": b"",
                "content_type": "", "duration_ms": duration,
                "note": "browser request failed",
            })
        except Exception:  # noqa: BLE001
            pass

    def _on_console(self, message) -> None:
        try:
            location = getattr(message, "location", None) or {}
            self._console.append({
                "type": str(getattr(message, "type", "log") or "log")[:40],
                "text": str(getattr(message, "text", "") or "")[:MAX_LOG_TEXT],
                "url": str(location.get("url", "") if isinstance(location, dict) else "")[:1_000],
                "line": int(location.get("lineNumber", 0) or 0)
                if isinstance(location, dict) else 0,
                "column": int(location.get("columnNumber", 0) or 0)
                if isinstance(location, dict) else 0,
                "ts": time.time(),
            })
            while len(self._console) > MAX_CONSOLE_ENTRIES:
                self._console.popleft()
        except Exception:  # noqa: BLE001
            pass

    def _on_page_error(self, error) -> None:
        try:
            self._page_errors.append({
                "message": str(error or "")[:MAX_LOG_TEXT],
                "name": type(error).__name__,
                "ts": time.time(),
            })
            while len(self._page_errors) > MAX_PAGE_ERRORS:
                self._page_errors.popleft()
        except Exception:  # noqa: BLE001
            pass

    def _on_download(self, download) -> None:
        try:
            self._downloads.append({
                "suggested_filename": str(
                    getattr(download, "suggested_filename", "") or "")[:200],
                "url": str(getattr(download, "url", "") or "")[:2_000],
                "ts": time.time(),
            })
            while len(self._downloads) > MAX_DOWNLOADS:
                self._downloads.popleft()
        except Exception:  # noqa: BLE001
            pass

    def _on_dialog(self, dialog) -> None:
        message = f"{dialog.type}: {dialog.message}"[:500]
        self._dialog = message
        self._dialogs.append({
            "type": str(getattr(dialog, "type", "") or "")[:40],
            "message": str(getattr(dialog, "message", "") or "")[:MAX_LOG_TEXT],
            "url": self._last_url[:1_000],
            "ts": time.time(),
        })
        while len(self._dialogs) > MAX_DIALOG_HISTORY:
            self._dialogs.popleft()
        policy = self._dialog_policy
        try:
            if policy.get("accept"):
                dialog.accept(str(policy.get("prompt_text") or "")[:1_000])
            else:
                dialog.dismiss()
        except Exception:  # noqa: BLE001
            pass

    # -- guards and request rules -----------------------------------------
    def _route(self, route) -> None:
        """Apply configured mock/block rules, then guard private subrequests."""
        url = str(getattr(route.request, "url", "") or "")
        if url.startswith(("http://", "https://")):
            for rule in list(self._rules):
                if not _rule_matches(rule, url):
                    continue
                try:
                    if rule.get("kind") == "block":
                        route.abort()
                        return
                    if rule.get("kind") == "mock":
                        delay = _bounded_int(rule.get("delay_ms"), 0, 0, 2_000)
                        if delay:
                            time.sleep(delay / 1_000.0)
                        headers = dict(rule.get("headers") or {})
                        content_type = str(rule.get("content_type") or "")
                        if content_type:
                            headers.setdefault("Content-Type", content_type)
                        route.fulfill(
                            status=_bounded_int(rule.get("status"), 200, 100, 599),
                            headers=headers,
                            body=str(rule.get("body") or ""),
                        )
                        return
                except Exception:  # noqa: BLE001 - fall through to normal routing
                    break
            if self._guard is not None and not self._allow_private:
                try:
                    self._guard(url)
                except Exception:  # noqa: BLE001 - a blocked request is the point
                    route.abort()
                    return
        route.continue_()

    def _with_guard(self, guard, allow_private: bool, action):
        if guard is None or allow_private:
            # A normal panel navigation is an explicit opt-in; it lifts any guard
            # left by an earlier agent call.  When private addresses are allowed
            # the route guard never blocks anything, so skip the settle wait too.
            self._guard = None
            self._allow_private = True
            return action()
        self._guard = guard
        self._allow_private = False
        try:
            return action()
        finally:
            # Wait briefly so background requests started by the page are seen.
            # The guard then stays installed until the next plain navigation:
            # releasing it here let a delayed timer fetch a private address after
            # the agent call returned, and the page (not the agent) received it.
            try:
                page = self.page
                if page is not None:
                    page.wait_for_timeout(250)
            except Exception:  # noqa: BLE001
                pass

    # -- navigation -------------------------------------------------------
    def _safe_url(self) -> str:
        try:
            page = self.page
            return str(page.url) if page is not None else ""
        except Exception:  # noqa: BLE001
            return ""

    def _safe_title(self) -> str:
        try:
            page = self.page
            return str(page.title()) if page is not None else ""
        except Exception:  # noqa: BLE001
            return ""

    def navigate(self, url: str, guard=None, allow_private: bool = True,
                 timeout_ms: int = 30_000) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed; open the browser panel again")
        settle = lambda: (
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms),
            self._settle(page, timeout_ms),
        )
        self._with_guard(guard, allow_private, settle)
        return self.state()

    @staticmethod
    def _settle(page, timeout_ms: int) -> None:
        # Real pages poll or stream forever, so network-idle is a short courtesy
        # wait rather than a multi-second stall before every navigation.
        try:
            page.wait_for_load_state("networkidle", timeout=min(900, timeout_ms))
        except Exception:  # noqa: BLE001 - many real pages never go network-idle
            pass
        try:
            page.wait_for_timeout(120)
        except Exception:  # noqa: BLE001
            pass

    def back(self, timeout_ms: int = 30_000) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        try:
            page.go_back(wait_until="domcontentloaded", timeout=timeout_ms)
        except Exception:  # noqa: BLE001 - no history entry is not a fatal error
            pass
        self._settle(page, timeout_ms)
        return self.state()

    def forward(self, timeout_ms: int = 30_000) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        try:
            page.go_forward(wait_until="domcontentloaded", timeout=timeout_ms)
        except Exception:  # noqa: BLE001
            pass
        self._settle(page, timeout_ms)
        return self.state()

    def reload(self, timeout_ms: int = 30_000) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        page.reload(wait_until="domcontentloaded", timeout=timeout_ms)
        self._settle(page, timeout_ms)
        return self.state()

    # -- reading and driving ---------------------------------------------
    def snapshot(self, params: dict | None = None) -> dict:
        """Title, visible text, links and form controls of the current page."""
        params = params or {}
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        try:
            max_chars = max(500, min(MAX_TEXT_CHARS, int(params.get("max_chars") or 20_000)))
        except (TypeError, ValueError, OverflowError):
            max_chars = 20_000
        try:
            text = str(page.inner_text("body") or "")
        except Exception:  # noqa: BLE001 - a page without a body is still a page
            text = ""
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        full_length = len(text)
        result = {
            "url": str(page.url or ""),
            "title": str(page.title() or ""),
            "text": text[:max_chars],
            "chars": full_length,
            "truncated": full_length > max_chars,
            "dialog": self._dialog,
        }
        if params.get("include_links", True):
            result["links"] = self._links(page)
        if params.get("include_forms", True):
            result["forms"] = self._forms(page)
        if params.get("include_aria", False):
            try:
                result["aria"] = str(page.locator("body").aria_snapshot() or "")[:40_000]
            except Exception:  # noqa: BLE001 - older Playwright has no ARIA snapshot
                pass
        if any(params.get(flag) for flag in
               ("include_headings", "include_meta", "include_selection")):
            try:
                info = page.evaluate(_PAGE_INFO_SCRIPT) or {}
            except Exception:  # noqa: BLE001 - a page without a document is still a page
                info = {}
            if isinstance(info, dict):
                if params.get("include_headings"):
                    result["headings"] = list(info.get("headings") or [])[:50]
                if params.get("include_meta"):
                    result["meta"] = dict(info.get("meta") or {})
                    result["lang"] = str(info.get("lang") or "")
                if params.get("include_selection"):
                    result["selection"] = str(info.get("selection") or "")
                    result["active"] = info.get("active")
                    result["scroll"] = info.get("scroll") or {}
                    result["viewport"] = info.get("viewport") or {}
        if params.get("include_frames"):
            frames = self.frames_info()
            result["frames"] = frames.get("frames") or []
            result["frame_count"] = frames.get("total", len(result["frames"]))
        if params.get("include_console") or params.get("include_errors"):
            logs = self.console_log({
                "limit": _bounded_int(params.get("console_limit"), 50, 1, MAX_CONSOLE_ENTRIES),
            })
            if params.get("include_console"):
                result["console"] = logs.get("messages") or []
                result["dialogs"] = logs.get("dialogs") or []
                result["downloads"] = logs.get("downloads") or []
            if params.get("include_errors"):
                result["page_errors"] = logs.get("errors") or []
        if params.get("include_network"):
            network = self.network_log({
                "limit": _bounded_int(params.get("network_limit"), 50, 1, MAX_NETWORK_ENTRIES),
                "url": params.get("network_url"),
                "method": params.get("network_method"),
                "status": params.get("network_status"),
                "type": params.get("network_type"),
            })
            result["network"] = network.get("entries") or []
            result["network_total"] = network.get("total", len(result["network"]))
        if self._dialog:
            result["note"] = f"The page raised a dialog: {self._dialog}"
            self._dialog = ""
        return result

    @staticmethod
    def _links(page) -> list[dict]:
        # One page-side pass instead of hundreds of protocol round-trips: reading
        # every attribute of 200 anchors cost several seconds on a busy page.
        try:
            value = page.evaluate(_LINKS_SCRIPT)
        except Exception:  # noqa: BLE001
            return []
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict)][:50]

    @staticmethod
    def _forms(page) -> list[dict]:
        try:
            value = page.evaluate(_FORMS_SCRIPT)
        except Exception:  # noqa: BLE001
            return []
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict)][:40]

    def fetch(self, url: str | None = None, guard=None, allow_private: bool = True,
              timeout_ms: int = 30_000, params: dict | None = None) -> dict:
        if url:
            self.navigate(url, guard=guard, allow_private=allow_private,
                          timeout_ms=timeout_ms)
        result = self.snapshot(params)
        result.update({"ok": True, "engine": "panel", "shared": True})
        return result

    @staticmethod
    def _element_states(page, selector: str) -> list[dict]:
        states = page.locator(selector).evaluate_all(_ELEMENT_STATE_SCRIPT)
        return [item for item in states if isinstance(item, dict)] \
            if isinstance(states, list) else []

    def _action_target(self, page, selector: str, kind: str, timeout_ms: int):
        """Pick the first actionable match, failing fast on hidden/inert fields.

        A selector that matches a hidden duplicate or an inert field used to
        wait out the whole caller timeout (60-90 s in real sessions).  Inspect
        all matches once, prefer a visible enabled control, and explain exactly
        why none can be used instead of returning Playwright's call log.
        """
        requires_visible = kind not in {"upload", "focus", "blur"}
        locator = page.locator(selector)
        try:
            total = int(locator.count())
        except Exception as failure:  # noqa: BLE001 - an invalid selector is reported
            raise RuntimeError(
                f"Invalid selector {selector!r}: {_short_error(failure)}") from None
        if total == 0:
            wait_ms = min(max(0, int(timeout_ms)), ACTION_WAIT_MS)
            try:
                locator.first.wait_for(state="attached", timeout=wait_ms)
                total = int(locator.count())
            except Exception:  # noqa: BLE001
                raise RuntimeError(
                    f"No element matches {selector!r} within {wait_ms / 1000:.1f}s; "
                    "check the selector or use wait_for") from None
        if total == 0:
            raise RuntimeError(f"No element matches {selector!r}")
        try:
            states = self._element_states(page, selector)
        except Exception as failure:  # noqa: BLE001
            raise RuntimeError(
                f"Invalid selector {selector!r}: {_short_error(failure)}") from None
        if not states:
            raise RuntimeError(f"No element matches {selector!r}")

        def problems(item: dict) -> list[str]:
            reasons = []
            if requires_visible and not item.get("visible"):
                reasons.append("hidden")
            if item.get("inert"):
                reasons.append("inert (not enabled yet)")
            if not item.get("enabled", True):
                reasons.append("disabled")
            if kind == "fill" and item.get("readOnly"):
                reasons.append("read-only")
            return reasons

        details = []
        for item in states:
            reasons = problems(item)
            if not reasons:
                index = int(item.get("index") or 0)
                return page.locator(selector).nth(index)
            details.append(f"#{item.get('index', len(details))} {'/'.join(reasons)}")
        summary = ", ".join(details[:4])
        if len(details) > 4:
            summary += f" (+{len(details) - 4} more)"
        matched = max(total, len(states))
        raise RuntimeError(
            f"Selector {selector!r} matched {matched} element(s), but none are usable "
            f"for {kind}: {summary}. Wait for the page to update or choose another selector.")

    def perform(self, actions: list[dict], timeout_ms: int = 15_000) -> list[dict]:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        action_timeout = min(int(timeout_ms), ACTION_WAIT_MS)
        results = []
        for index, action in enumerate(actions):
            kind = str(action.get("type") or "") if isinstance(action, dict) else ""
            outcome = {"index": index, "type": kind, "ok": True}
            try:
                if kind == "wait":
                    page.wait_for_timeout(int(action.get("ms") or 500))
                elif kind == "wait_for":
                    state = str(action.get("state") or "visible")
                    if state not in {"attached", "detached", "hidden", "visible"}:
                        state = "visible"
                    page.wait_for_selector(action["selector"], state=state, timeout=timeout_ms)
                elif kind == "wait_for_text":
                    page.get_by_text(
                        str(action.get("text") or action.get("value") or ""),
                        exact=bool(action.get("exact")),
                    ).first.wait_for(state="visible", timeout=timeout_ms)
                elif kind == "wait_for_url":
                    page.wait_for_url(str(action.get("pattern") or action.get("url") or ""),
                                      timeout=timeout_ms)
                elif kind == "wait_for_load_state":
                    state = str(action.get("state") or "load")
                    if state not in {"commit", "domcontentloaded", "load", "networkidle"}:
                        state = "load"
                    page.wait_for_load_state(state, timeout=timeout_ms)
                elif kind == "wait_for_function":
                    page.wait_for_function(action["expression"], timeout=timeout_ms)
                elif kind == "click":
                    self._action_target(page, action["selector"], kind, timeout_ms).click(
                        timeout=action_timeout)
                elif kind == "dblclick":
                    self._action_target(page, action["selector"], kind, timeout_ms).dblclick(
                        timeout=action_timeout)
                elif kind == "rightclick":
                    self._action_target(page, action["selector"], kind, timeout_ms).click(
                        button="right", timeout=action_timeout)
                elif kind == "fill":
                    self._action_target(page, action["selector"], kind, timeout_ms).fill(
                        action.get("value", ""), timeout=action_timeout)
                elif kind == "clear":
                    self._action_target(page, action["selector"], kind, timeout_ms).fill(
                        "", timeout=action_timeout)
                elif kind == "type":
                    self._action_target(page, action["selector"], kind, timeout_ms) \
                        .press_sequentially(action.get("value", ""), timeout=action_timeout)
                elif kind == "press":
                    if action.get("selector"):
                        self._action_target(
                            page, action["selector"], kind, timeout_ms).press(
                                action["key"], timeout=action_timeout)
                    else:
                        page.keyboard.press(action["key"])
                elif kind in {"key_down", "key_up"}:
                    key = str(action.get("key") or "")
                    if not key:
                        raise BadRequestError(f"{kind} needs a key")
                    if kind == "key_down":
                        page.keyboard.down(key)
                    else:
                        page.keyboard.up(key)
                elif kind == "select":
                    self._action_target(page, action["selector"], kind, timeout_ms).select_option(
                        action.get("value", ""), timeout=action_timeout)
                elif kind in {"check", "uncheck"}:
                    target = self._action_target(page, action["selector"], kind, timeout_ms)
                    getattr(target, kind)(timeout=action_timeout)
                elif kind == "hover":
                    self._action_target(page, action["selector"], kind, timeout_ms).hover(
                        timeout=action_timeout)
                elif kind == "focus":
                    self._action_target(page, action["selector"], kind, timeout_ms).focus(
                        timeout=action_timeout)
                elif kind == "blur":
                    self._action_target(page, action["selector"], kind, timeout_ms).blur(
                        timeout=action_timeout)
                elif kind == "drag":
                    source = self._action_target(page, action["selector"], kind, timeout_ms)
                    if action.get("target"):
                        target = self._action_target(page, action["target"], kind, timeout_ms)
                        source.drag_to(target, timeout=action_timeout)
                    else:
                        box = source.bounding_box(timeout=action_timeout)
                        if not box:
                            raise RuntimeError("Drag source has no bounding box")
                        start_x = box["x"] + box["width"] / 2.0
                        start_y = box["y"] + box["height"] / 2.0
                        end_x = float(action.get("to_x", start_x))
                        end_y = float(action.get("to_y", start_y))
                        steps = _bounded_int(action.get("steps"), 10, 1, 50)
                        page.mouse.move(start_x, start_y)
                        page.mouse.down()
                        page.mouse.move(end_x, end_y, steps=steps)
                        page.mouse.up()
                elif kind in {"mouse_move", "mouse_click", "mouse_down", "mouse_up"}:
                    width = int(self.viewport["width"])
                    height = int(self.viewport["height"])
                    x = _coordinate(action.get("x"), width)
                    y = _coordinate(action.get("y"), height)
                    button = str(action.get("button") or "left").lower()
                    if button not in {"left", "middle", "right"}:
                        button = "left"
                    if kind == "mouse_move":
                        page.mouse.move(x, y)
                    elif kind == "mouse_click":
                        page.mouse.click(x, y, button=button,
                                         click_count=_bounded_int(
                                             action.get("click_count"), 1, 1, 3))
                    elif kind == "mouse_down":
                        page.mouse.move(x, y)
                        page.mouse.down(button=button)
                    else:
                        page.mouse.move(x, y)
                        page.mouse.up(button=button)
                elif kind == "scroll":
                    page.mouse.wheel(int(action.get("dx") or 0), int(action.get("dy") or 600))
                elif kind == "goto":
                    page.goto(action["url"], wait_until="domcontentloaded",
                              timeout=timeout_ms)
                elif kind == "reload":
                    page.reload(wait_until="domcontentloaded", timeout=timeout_ms)
                elif kind == "back":
                    page.go_back(wait_until="domcontentloaded", timeout=timeout_ms)
                elif kind == "forward":
                    page.go_forward(wait_until="domcontentloaded", timeout=timeout_ms)
                elif kind == "upload":
                    self._action_target(page, action["selector"], kind, timeout_ms).set_input_files(
                        action["path"], timeout=action_timeout)
                elif kind == "download":
                    path = str(action.get("path") or "").strip()
                    if not path:
                        raise BadRequestError("download needs a target path")
                    target = self._action_target(page, action["selector"], kind, timeout_ms)
                    with page.expect_download(timeout=timeout_ms) as download_info:
                        target.click(timeout=action_timeout)
                    download = download_info.value
                    download.save_as(path)
                    outcome.update({
                        "path": path,
                        "suggested_filename": str(
                            getattr(download, "suggested_filename", "") or "")[:200],
                    })
                else:
                    raise BadRequestError(f"Unknown browser action {kind!r}")
            except Exception as failure:  # noqa: BLE001 - report the page's own error
                outcome.update({"ok": False, "error": _short_error(failure)})
                results.append(outcome)
                break
            results.append(outcome)
        return results

    def act(self, actions: list[dict], url: str | None = None, guard=None,
            allow_private: bool = True, timeout_ms: int = 15_000,
            params: dict | None = None, screenshot_path: str | None = None,
            full_page: bool = False) -> dict:
        params = params or {}

        def run():
            if url:
                page = self.page
                if page is None:
                    raise UnavailableError("The browser window was closed")
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                self._settle(page, timeout_ms)
            outcome = self.perform(actions, timeout_ms=timeout_ms)
            page = self.page
            if page is not None:
                # A short settle keeps pagination responsive on pages that
                # poll in the background and never reach network-idle.
                self._settle(page, min(1_000, timeout_ms))
            result = self.snapshot(params)
            result.update({"ok": True, "engine": "panel", "shared": True,
                           "actions": outcome})
            failed = next((item for item in outcome if not item.get("ok")), None)
            if failed:
                result["ok"] = False
                result["error"] = (
                    f"Action {failed['index'] + 1} ({failed['type']}) failed: "
                    f"{failed.get('error') or 'unknown error'}"
                )
            if screenshot_path:
                self.capture(screenshot_path, full_page=full_page)
                result["_screenshot_written"] = True
            return result

        return self._with_guard(guard, allow_private, run)

    def capture(self, path: str, full_page: bool = False) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        kind = "jpeg" if target.suffix.lower() in {".jpg", ".jpeg"} else "png"
        options = {"path": str(target), "type": kind, "full_page": bool(full_page)}
        if kind == "jpeg":
            options["quality"] = 85
        page.screenshot(**options)
        return {"path": str(target)}

    def shot(self, path: str, actions: list[dict] | None = None, url: str | None = None,
             guard=None, allow_private: bool = True, timeout_ms: int = 15_000,
             params: dict | None = None, full_page: bool = False) -> dict:
        def run():
            if url:
                page = self.page
                if page is None:
                    raise UnavailableError("The browser window was closed")
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                self._settle(page, timeout_ms)
            outcome = self.perform(actions or [], timeout_ms=timeout_ms)
            page = self.page
            if page is not None:
                self._settle(page, min(1_000, timeout_ms))
            self.capture(path, full_page=full_page)
            failed = next((item for item in outcome if not item.get("ok")), None)
            result = {"ok": failed is None, "engine": "panel", "shared": True,
                      "actions": outcome,
                      "url": self._safe_url(), "title": self._safe_title()}
            if failed:
                result["error"] = (
                    f"Action {failed['index'] + 1} ({failed['type']}) failed: "
                    f"{failed.get('error') or 'unknown error'}"
                )
            return result

        return self._with_guard(guard, allow_private, run)

    def frame(self, quality: int = FRAME_QUALITY) -> tuple[bytes, dict]:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        quality = max(20, min(90, int(quality)))
        self._screencast_activity = time.monotonic()
        if (not self._screencast_active or self._screencast_page is not page
                or self._screencast_quality != quality):
            self._start_screencast(page, quality)
        if self._screencast_frame is not None and self._screencast_page is page:
            # Chromium pushes frames as the page paints; serve the newest one
            # without a screenshot round-trip on the input worker.
            return self._screencast_frame, self._frame_state()
        if self._screencast_active:
            deadline = time.monotonic() + SCREENCAST_FIRST_FRAME_WAIT
            while (self._screencast_active and self._screencast_frame is None
                   and time.monotonic() < deadline):
                if not self._pump_events():
                    break
            if self._screencast_frame is not None and self._screencast_page is page:
                return self._screencast_frame, self._frame_state()
        # Fallback for engines without a CDP session (and for a frame that
        # never arrived): one bounded screenshot instead of an endless wait.
        options = {
            "type": "jpeg", "quality": quality,
            "caret": "hide", "scale": "css", "timeout": 5_000,
        }
        try:
            try:
                data = page.screenshot(**options)
            except TypeError:
                # Older Playwright versions do not know ``scale``; the frame
                # still works, it is just encoded at device resolution.
                options.pop("scale", None)
                data = page.screenshot(**options)
        except Exception:
            # The page/context can go away between the status poll and this
            # capture; mark the session lost so the panel offers Open browser
            # and does not retry a closed target.
            if not self._context_alive():
                self.running = False
            raise
        return data, self._frame_state()

    # -- direct user input -------------------------------------------------
    def input(self, event: dict) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        kind = event.get("kind")
        width = int(self.viewport["width"])
        height = int(self.viewport["height"])
        if kind in {"click", "dblclick", "move"}:
            x = _coordinate(event.get("x"), width)
            y = _coordinate(event.get("y"), height)
            if kind == "click":
                count = _bounded_int(event.get("click_count"), 1, 1, 3)
                if count > 1:
                    # The panel already sent the first click; this press carries
                    # clickCount 2 so the page sees a real double-click sequence.
                    page.mouse.move(x, y)
                    page.mouse.down(click_count=count)
                    page.mouse.up(click_count=count)
                else:
                    page.mouse.click(x, y)
            elif kind == "dblclick":
                page.mouse.dblclick(x, y)
            else:
                page.mouse.move(x, y)
        elif kind == "scroll":
            if event.get("x") is not None and event.get("y") is not None:
                page.mouse.move(_coordinate(event.get("x"), width),
                                _coordinate(event.get("y"), height))
            page.mouse.wheel(_bounded_int(event.get("dx"), 0, -MAX_SCROLL, MAX_SCROLL),
                             _bounded_int(event.get("dy"), 0, -MAX_SCROLL, MAX_SCROLL))
        elif kind == "text":
            text = _clean_text(event.get("text"), MAX_INPUT_TEXT)
            if text:
                # Small chunks behave like real typing (keydown/keypress/input);
                # a long paste is inserted as text so it cannot stall the page.
                if len(text) <= 300:
                    page.keyboard.type(text)
                else:
                    page.keyboard.insert_text(text)
        elif kind == "key":
            key = str(event.get("key") or "")[:MAX_KEY_CHARS]
            if not key:
                raise BadRequestError("A key name is required")
            page.keyboard.press(key)
        else:
            raise BadRequestError(
                "Unknown browser input; use click, dblclick, move, scroll, text or key")
        # Input does not change the document title; skip the extra protocol
        # round-trip that made every click and keystroke feel sluggish.
        return self._frame_state()

    # -- DOM, page JavaScript, tabs and sessions --------------------------
    def _pages(self) -> list:
        if self._context is None:
            return []
        try:
            return [page for page in self._context.pages if not page.is_closed()][:MAX_PAGES]
        except Exception:  # noqa: BLE001 - the context is closing
            return []

    def _select_page(self, index: int):
        pages = self._pages()
        if not pages:
            raise BadRequestError("There is no open tab")
        if not 0 <= index < len(pages):
            raise BadRequestError(f"Tab index must be between 0 and {len(pages) - 1}")
        return pages[index]

    def dom(self, action: str, selector: str, url: str | None = None, guard=None,
            allow_private: bool = True, value: str = "", attribute: str = "",
            all_matches: bool = False, html_position: str = "beforeend",
            max_chars: int = 20_000, timeout_ms: int = 15_000,
            state: str = "visible") -> dict:
        def run():
            if url:
                page = self.page
                if page is None:
                    raise UnavailableError("The browser window was closed")
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                self._settle(page, timeout_ms)
            page = self.page
            if page is None:
                raise UnavailableError("The browser window was closed")
            locator = page.locator(selector)
            if action == "wait_for":
                wait_state = state if state in {"attached", "detached", "hidden", "visible"} else "visible"
                locator.first.wait_for(state=wait_state, timeout=timeout_ms)
                return self._dom_result(page, action, selector, [], 1, False)
            try:
                locator.first.wait_for(state="attached", timeout=min(3_000, timeout_ms))
            except Exception:  # noqa: BLE001 - report an empty result below
                pass
            total = locator.count()
            reads = {"query", "text", "html", "attribute", "value", "bbox",
                     "computed", "outer_html", "text_content", "accessible_name",
                     "role", "visible", "enabled", "checked", "focused"}
            if action == "count":
                result = self._dom_result(page, action, selector, [], total, False)
                result.update({"value": total, "count": total})
                return result
            if action == "exists":
                result = self._dom_result(page, action, selector, [], total, False)
                result.update({"value": total > 0, "count": total})
                return result
            if total == 0:
                if action in reads:
                    return self._dom_result(page, action, selector, [], 0, False)
                raise BadRequestError(f"No element matches {selector!r}")
            limit = MAX_DOM_MATCHES if all_matches else 1
            handles = locator.all()[:limit]
            matches, spent, truncated, failed = [], 0, False, None
            for index, handle in enumerate(handles):
                item = {"index": index, "ok": True}
                try:
                    if action == "query":
                        item.update(self._dom_read(handle, timeout_ms))
                    elif action in reads:
                        item.update(self._dom_value(handle, action, attribute, timeout_ms,
                                                    value))
                    else:
                        self._dom_write(handle, action, value, attribute, html_position,
                                        timeout_ms)
                except Exception as failure:  # noqa: BLE001 - report the page's error
                    item.update({"ok": False, "error": str(failure)[:500]})
                    matches.append(item)
                    failed = item
                    break
                size = len(json.dumps(item, ensure_ascii=False, default=str))
                if matches and spent + size > max_chars:
                    truncated = True
                    break
                matches.append(item)
                spent += size
            if action not in reads:
                try:
                    page.wait_for_timeout(100)
                except Exception:  # noqa: BLE001
                    pass
            result = self._dom_result(page, action, selector, matches,
                                      total, truncated or total > len(matches))
            if failed is not None:
                result.update({"ok": False, "error": failed.get("error")})
            return result

        return self._with_guard(guard, allow_private, run)

    def _dom_result(self, page, action: str, selector: str, matches: list,
                    total: int, truncated: bool) -> dict:
        return {"ok": True, "engine": "panel", "shared": True, "action": action,
                "selector": selector, "count": len(matches), "total": total,
                "matches": matches, "truncated": truncated,
                "url": self._safe_url(), "title": self._safe_title()}

    @staticmethod
    def _dom_read(handle, timeout_ms: int) -> dict:
        """A bounded description of one element."""
        tag = str(handle.evaluate("el => el.tagName.toLowerCase()") or "")
        element_id = str(handle.get_attribute("id") or "")
        classes = str(handle.get_attribute("class") or "").split()[:20]
        attributes = handle.evaluate(
            "el => Array.from(el.attributes).slice(0, 20)"
            ".map(item => [item.name, String(item.value).slice(0, 200)])")
        try:
            text = str(handle.inner_text(timeout=timeout_ms) or "")[:2_000]
        except Exception:  # noqa: BLE001
            text = ""
        try:
            markup = str(handle.inner_html(timeout=timeout_ms) or "")[:2_000]
        except Exception:  # noqa: BLE001
            markup = ""
        try:
            box = handle.bounding_box(timeout=timeout_ms)
        except Exception:  # noqa: BLE001
            box = None
        return {"tag": tag, "id": element_id[:200], "classes": classes,
                "text": text, "html": markup,
                "attributes": dict(attributes or []), "bbox": box}

    @staticmethod
    def _dom_value(handle, action: str, attribute: str, timeout_ms: int,
                   value: str = "") -> dict:
        if action == "text":
            return {"text": str(handle.inner_text(timeout=timeout_ms) or "")[:20_000]}
        if action == "html":
            return {"html": str(handle.inner_html(timeout=timeout_ms) or "")[:20_000]}
        if action == "attribute":
            return {"attribute": attribute,
                    "value": handle.get_attribute(attribute, timeout=timeout_ms)}
        if action == "value":
            return {"value": str(handle.input_value(timeout=timeout_ms) or "")[:20_000]}
        if action == "outer_html":
            return {"html": str(handle.evaluate("el => el.outerHTML") or "")[:20_000]}
        if action == "text_content":
            return {"text": str(handle.evaluate("el => el.textContent || ''") or "")[:20_000]}
        if action == "role":
            return {"role": str(handle.evaluate(
                "el => el.getAttribute('role') || ({a:'link',button:'button',"
                "input: (el.type === 'checkbox' ? 'checkbox' : el.type === 'radio' ? 'radio' : 'textbox'),"
                "select:'combobox',textarea:'textbox',img:'img',h1:'heading',h2:'heading',"
                "h3:'heading',h4:'heading',h5:'heading',h6:'heading',nav:'navigation',"
                "main:'main',header:'banner',footer:'contentinfo',form:'form',"
                "table:'table',ul:'list',ol:'list',li:'listitem'}[String(el.tagName || '').toLowerCase()]"
                " || '') || ''") or "")[:80]}
        if action == "accessible_name":
            return {"name": str(handle.evaluate(
                "el => { const label = el.getAttribute('aria-label'); if (label) return label;"
                " const by = el.getAttribute('aria-labelledby'); if (by) { const node = document.getElementById(by);"
                " if (node) return (node.innerText || node.textContent || ''); }"
                " if (el.labels && el.labels.length) return (el.labels[0].innerText || '');"
                " return el.getAttribute('alt') || el.getAttribute('title') || el.getAttribute('placeholder')"
                " || el.innerText || el.textContent || ''; }") or "")[:500]}
        if action in {"visible", "enabled", "checked", "focused"}:
            script = {
                "visible": "el => { const s = getComputedStyle(el); const r = el.getBoundingClientRect();"
                           " return !!(r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'); }",
                "enabled": "el => !el.disabled && !(el.closest && el.closest('[inert]'))",
                "checked": "el => !!el.checked",
                "focused": "el => el === document.activeElement",
            }[action]
            return {"value": bool(handle.evaluate(script))}
        if action == "computed":
            wanted = [item.strip() for item in str(value or "").split(",") if item.strip()][:30]
            return {"styles": handle.evaluate(
                "(el, wanted) => { const style = getComputedStyle(el);"
                " const names = wanted.length ? wanted : ['display','visibility','opacity',"
                "'color','background-color','font-size','font-weight','position','z-index',"
                "'overflow','pointer-events','cursor','transform','border-radius','width','height'];"
                " const out = {}; for (const name of names) out[name] = style.getPropertyValue(name);"
                " return out; }", wanted) or {}}
        return {"bbox": handle.bounding_box(timeout=timeout_ms)}

    @staticmethod
    def _dom_write(handle, action: str, value: str, attribute: str,
                   html_position: str, timeout_ms: int) -> None:
        if action == "set_text":
            handle.evaluate("(el, value) => { el.textContent = value; }", value)
        elif action == "set_html":
            handle.evaluate("(el, value) => { el.innerHTML = value; }", value)
        elif action == "insert_html":
            handle.evaluate(
                "(el, [position, value]) => el.insertAdjacentHTML(position, value)",
                [html_position, value])
        elif action == "set_attribute":
            if not attribute:
                raise BadRequestError("set_attribute needs an attribute name")
            handle.evaluate("(el, [name, value]) => el.setAttribute(name, value)",
                            [attribute, value])
        elif action == "remove_attribute":
            if not attribute:
                raise BadRequestError("remove_attribute needs an attribute name")
            handle.evaluate("(el, name) => el.removeAttribute(name)", attribute)
        elif action == "fill":
            handle.fill(value, timeout=timeout_ms)
        elif action == "select":
            handle.select_option(value, timeout=timeout_ms)
        elif action in {"check", "uncheck"}:
            getattr(handle, action)(timeout=timeout_ms)
        elif action == "click":
            handle.click(timeout=timeout_ms)
        elif action == "dblclick":
            handle.dblclick(timeout=timeout_ms)
        elif action == "rightclick":
            handle.click(button="right", timeout=timeout_ms)
        elif action == "hover":
            handle.hover(timeout=timeout_ms)
        elif action == "press":
            if not value:
                raise BadRequestError("press needs a key in value")
            handle.press(value, timeout=timeout_ms)
        elif action == "type":
            handle.press_sequentially(value, timeout=timeout_ms)
        elif action == "clear":
            handle.fill("", timeout=timeout_ms)
        elif action == "focus":
            handle.focus(timeout=timeout_ms)
        elif action == "blur":
            handle.blur(timeout=timeout_ms)
        elif action == "scroll_into_view":
            handle.scroll_into_view_if_needed(timeout=timeout_ms)
        elif action == "remove":
            handle.evaluate("el => el.remove()")
        else:
            raise BadRequestError(f"Unknown DOM action {action!r}")

    def evaluate(self, expression: str, url: str | None = None, guard=None,
                 allow_private: bool = True, max_chars: int = 20_000,
                 timeout_ms: int = 30_000, arg=None) -> dict:
        def run():
            if url:
                page = self.page
                if page is None:
                    raise UnavailableError("The browser window was closed")
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                self._settle(page, timeout_ms)
            page = self.page
            if page is None:
                raise UnavailableError("The browser window was closed")
            try:
                value = (page.evaluate(expression, arg) if arg is not None
                         else page.evaluate(expression))
            except Exception as failure:  # noqa: BLE001 - a page error is actionable
                raise BadRequestError(f"JavaScript evaluation failed: {failure}") from None
            try:
                encoded = json.dumps(value, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                encoded = json.dumps(str(value), ensure_ascii=False)
            truncated = len(encoded) > max_chars
            result = encoded[:max_chars] if truncated else json.loads(encoded)
            return {"ok": True, "engine": "panel", "shared": True,
                    "result": result, "chars": len(encoded), "truncated": truncated,
                    "url": self._safe_url(), "title": self._safe_title()}

        return self._with_guard(guard, allow_private, run)

    # -- inspection -------------------------------------------------------
    def network_log(self, params: dict | None = None) -> dict:
        params = params or {}
        url_filter = str(params.get("url") or "").strip().lower()[:500]
        method = str(params.get("method") or "").strip().upper()[:16]
        kind = str(params.get("resource_type") or params.get("type") or "").strip().lower()[:40]
        wanted_status = params.get("status")
        limit = _bounded_int(params.get("limit"), 100, 1, MAX_NETWORK_ENTRIES)
        entries = []
        for entry in self._network:
            if url_filter and url_filter not in str(entry.get("url") or "").lower():
                continue
            if method and str(entry.get("method") or "").upper() != method:
                continue
            if kind and str(entry.get("resource_type") or "").lower() != kind:
                continue
            if not _status_matches(entry.get("status"), wanted_status):
                continue
            entries.append(entry)
        total = len(entries)
        selected = entries[-limit:]
        return {"ok": True, "engine": "panel", "shared": True,
                "entries": [self._public_network(item) for item in selected],
                "count": len(selected), "total": total,
                "truncated": total > limit,
                "url": self._safe_url(), "title": self._safe_title()}

    def console_log(self, params: dict | None = None) -> dict:
        params = params or {}
        kind = str(params.get("type") or "").strip().lower()[:40]
        query = str(params.get("query") or "").strip().lower()[:300]
        limit = _bounded_int(params.get("limit"), 100, 1, MAX_CONSOLE_ENTRIES)
        messages = [dict(item) for item in self._console
                    if (not kind or item.get("type") == kind)
                    and (not query or query in str(item.get("text") or "").lower())]
        total = len(messages)
        messages = messages[-limit:]
        errors = [dict(item) for item in self._page_errors
                  if not query or query in str(item.get("message") or "").lower()]
        errors_total = len(errors)
        errors = errors[-limit:]
        dialogs = [dict(item) for item in list(self._dialogs)[-limit:]]
        downloads = [dict(item) for item in list(self._downloads)[-limit:]]
        return {"ok": True, "engine": "panel", "shared": True,
                "messages": messages, "errors": errors,
                "dialogs": dialogs, "downloads": downloads,
                "count": len(messages), "total": total,
                "error_count": len(errors), "errors_total": errors_total,
                "truncated": total > limit or errors_total > limit,
                "url": self._safe_url(), "title": self._safe_title()}

    def performance(self) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        metrics: dict[str, float] = {}
        cdp = self._cdp if (self._cdp is not None
                            and self._screencast_page is page) else None
        detach = False
        if cdp is None and self._context is not None:
            try:
                cdp = self._context.new_cdp_session(page)
                detach = True
            except Exception:  # noqa: BLE001
                cdp = None
        if cdp is not None:
            try:
                cdp.send("Performance.enable")
                payload = cdp.send("Performance.getMetrics") or {}
                for item in payload.get("metrics") or []:
                    name = str(item.get("name") or "")
                    if not name:
                        continue
                    try:
                        metrics[name] = round(float(item.get("value") or 0.0), 3)
                    except (TypeError, ValueError):
                        continue
            except Exception:  # noqa: BLE001
                pass
            finally:
                if detach:
                    try:
                        cdp.detach()
                    except Exception:  # noqa: BLE001
                        pass
        timing = {}
        try:
            timing = page.evaluate(
                "() => { const nav = performance.getEntriesByType('navigation')[0];"
                " const out = {resources: performance.getEntriesByType('resource').length};"
                " if (nav) { out.navigation = {domContentLoaded: nav.domContentLoadedEventEnd,"
                " load: nav.loadEventEnd, responseEnd: nav.responseEnd,"
                " transferSize: nav.transferSize, encodedBodySize: nav.encodedBodySize,"
                " decodedBodySize: nav.decodedBodySize}; }"
                " for (const item of performance.getEntriesByType('paint')) {"
                " out[item.name] = item.startTime; } return out; }")
        except Exception:  # noqa: BLE001
            timing = {}
        return {"ok": True, "engine": "panel", "shared": True,
                "metrics": metrics, "timing": timing or {},
                "url": self._safe_url(), "title": self._safe_title()}

    def frames_info(self) -> dict:
        page = self.page
        if page is None:
            raise UnavailableError("The browser window was closed")
        frames = []
        try:
            all_frames = list(page.frames)
        except Exception:  # noqa: BLE001
            all_frames = []
        index_by_frame = {id(frame): index for index, frame in enumerate(all_frames)}
        for index, frame in enumerate(all_frames[:MAX_FRAME_COUNT]):
            parent = getattr(frame, "parent_frame", None)
            frames.append({
                "index": index,
                "url": str(getattr(frame, "url", "") or "")[:2_000],
                "name": str(getattr(frame, "name", "") or "")[:200],
                "is_main": frame == getattr(page, "main_frame", None),
                "parent": index_by_frame.get(id(parent), -1) if parent is not None else -1,
            })
        return {"ok": True, "engine": "panel", "shared": True,
                "frames": frames, "count": len(frames),
                "total": len(all_frames), "truncated": len(all_frames) > MAX_FRAME_COUNT,
                "url": self._safe_url(), "title": self._safe_title()}

    def _apply_timezone(self, page) -> None:
        if self._context is None or page is None:
            return
        key = id(page)
        existing = self._timezone_sessions.pop(key, None)
        if not self._timezone:
            if existing is not None:
                try:
                    existing.send("Emulation.setTimezoneOverride", {"timezoneId": ""})
                except Exception:  # noqa: BLE001
                    pass
                try:
                    existing.detach()
                except Exception:  # noqa: BLE001
                    pass
            return
        cdp = existing
        if cdp is None:
            try:
                cdp = self._context.new_cdp_session(page)
            except Exception:  # noqa: BLE001
                return
        try:
            # The override is scoped to an attached CDP session on some
            # Chromium builds, so keep the session until the override changes.
            cdp.send("Emulation.setTimezoneOverride", {"timezoneId": self._timezone})
            self._timezone_sessions[key] = cdp
        except Exception:  # noqa: BLE001
            try:
                cdp.detach()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _rule_view(rule: dict) -> dict:
        body = str(rule.get("body") or "")
        view = {key: value for key, value in rule.items() if key != "body"}
        view["body_length"] = len(body)
        view["body_preview"] = body[:500]
        return view

    def context_action(self, action: str, index: int = 0, url: str | None = None,
                       width: int | None = None, height: int | None = None,
                       headers: dict | None = None, offline: bool | None = None,
                       color_scheme: str | None = None,
                       reduced_motion: str | None = None, guard=None,
                       allow_private: bool = True, timeout_ms: int = 30_000,
                       params: dict | None = None) -> dict:
        params = params or {}

        def run():
            context = self._context
            if context is None:
                raise UnavailableError("The browser window was closed")
            pages = self._pages()
            if action == "info":
                return self._context_result()
            if action == "open":
                if len(pages) >= MAX_PAGES:
                    raise BadRequestError(f"At most {MAX_PAGES} tabs are allowed")
                page = context.new_page()
                self._stop_screencast()
                self._page = page
                self._watch_page(page)
                self._apply_timezone(page)
                if url:
                    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                    self._settle(page, timeout_ms)
                return self._context_result()
            if action == "switch":
                self._stop_screencast()
                self._page = self._select_page(index)
                try:
                    self._page.bring_to_front()
                except Exception:  # noqa: BLE001
                    pass
                return self._context_result()
            if action == "close":
                target = self._select_page(index)
                was_active = target is self.page
                if was_active:
                    self._stop_screencast()
                target.close()
                remaining = self._pages()
                if not remaining:
                    self._page = context.new_page()
                    self._watch_page(self._page)
                    self._apply_timezone(self._page)
                elif was_active:
                    self._page = remaining[-1]
                return self._context_result()
            if action == "viewport":
                self.viewport = {"width": int(width or self.viewport["width"]),
                                 "height": int(height or self.viewport["height"])}
                self._stop_screencast()
                for page in pages:
                    page.set_viewport_size(self.viewport)
                return self._context_result()
            if action == "headers":
                context.set_extra_http_headers(dict(headers or {}))
                self._header_names = sorted(dict(headers or {}))[:50]
                return self._context_result()
            if action == "offline":
                self._offline = bool(offline)
                context.set_offline(self._offline)
                return self._context_result()
            if action == "media":
                options = {}
                for key, value in (("color_scheme", params.get("color_scheme", color_scheme)),
                                   ("reduced_motion", params.get("reduced_motion", reduced_motion)),
                                   ("forced_colors", params.get("forced_colors")),
                                   ("contrast", params.get("contrast")),
                                   ("media", params.get("media"))):
                    if value not in (None, ""):
                        options[key] = value
                if options:
                    for page in pages:
                        page.emulate_media(**options)
                return self._context_result()
            if action == "geolocation":
                latitude = params.get("latitude")
                longitude = params.get("longitude")
                if latitude is None or longitude is None:
                    context.set_geolocation(None)
                    self._geolocation = None
                else:
                    self._geolocation = {
                        "latitude": max(-90.0, min(90.0, float(latitude))),
                        "longitude": max(-180.0, min(180.0, float(longitude))),
                        "accuracy": max(0.0, min(100_000.0,
                                              float(params.get("accuracy") or 0.0))),
                    }
                    context.set_geolocation(self._geolocation)
                return self._context_result()
            if action == "permissions":
                raw = params.get("permissions", params.get("permission"))
                items = raw if isinstance(raw, list) else ([raw] if raw else [])
                permissions = []
                for item in items[:20]:
                    name = str(item or "").strip()
                    if name not in BROWSER_PERMISSIONS:
                        raise BadRequestError(
                            f"Unknown browser permission {name!r}; use one of "
                            + ", ".join(sorted(BROWSER_PERMISSIONS)))
                    permissions.append(name)
                origin = str(params.get("origin") or "").strip()[:500]
                if permissions:
                    context.grant_permissions(permissions, origin=origin or None)
                    self._permissions = permissions
                    self._permission_origin = origin
                else:
                    context.clear_permissions()
                    self._permissions = []
                    self._permission_origin = ""
                return self._context_result()
            if action == "timezone":
                timezone = str(params.get("timezone") or "").strip()[:64]
                if timezone and not re.fullmatch(r"[A-Za-z0-9_+./-]+", timezone):
                    raise BadRequestError("timezone must be an IANA name such as Europe/London")
                self._timezone = timezone
                for page in pages:
                    self._apply_timezone(page)
                return self._context_result()
            if action == "route":
                kind = str(params.get("kind") or "block").strip().lower()
                if kind not in {"block", "mock"}:
                    raise BadRequestError("route kind must be block or mock")
                pattern = str(params.get("pattern") or params.get("url") or "").strip()[:500]
                if not pattern:
                    raise BadRequestError("route needs a pattern or url")
                if len(self._rules) >= MAX_ROUTE_RULES:
                    self._rules.pop(0)
                self._rule_seq += 1
                rule = {
                    "id": self._rule_seq, "kind": kind, "pattern": pattern,
                    "status": _bounded_int(params.get("status"), 200, 100, 599),
                    "headers": _clean_headers(params.get("headers")),
                    "content_type": str(params.get("content_type") or "")[:200],
                    "body": str(params.get("body") or "")[:MAX_RULE_BODY],
                    "delay_ms": _bounded_int(params.get("delay_ms"), 0, 0, 2_000),
                }
                self._rules.append(rule)
                result = self._context_result()
                result.update({"rule": self._rule_view(rule), "rules": len(self._rules)})
                return result
            if action == "routes":
                result = self._context_result()
                result.update({"rules": [self._rule_view(item) for item in self._rules],
                               "rule_count": len(self._rules)})
                return result
            if action == "unroute":
                rule_id = params.get("id")
                pattern = str(params.get("pattern") or "").strip()
                clear = bool(params.get("all")) or (rule_id in (None, "") and not pattern)
                before = len(self._rules)
                if clear:
                    self._rules.clear()
                else:
                    kept = []
                    for rule in self._rules:
                        match_id = rule_id not in (None, "") and str(rule.get("id")) == str(rule_id)
                        match_pattern = pattern and rule.get("pattern") == pattern
                        if not (match_id or match_pattern):
                            kept.append(rule)
                    self._rules = kept
                result = self._context_result()
                result.update({"removed": before - len(self._rules),
                               "rule_count": len(self._rules)})
                return result
            if action == "dialog":
                self._dialog_policy = {
                    "accept": bool(params.get("accept")),
                    "prompt_text": str(params.get("prompt_text") or "")[:1_000],
                }
                result = self._context_result()
                result.update({"dialog_policy": dict(self._dialog_policy)})
                return result
            if action == "clear_logs":
                cleared = {"network": len(self._network), "console": len(self._console),
                           "errors": len(self._page_errors), "dialogs": len(self._dialogs)}
                self._network.clear()
                self._network_by_request.clear()
                self._console.clear()
                self._page_errors.clear()
                self._dialogs.clear()
                result = self._context_result()
                result.update({"cleared": cleared})
                return result
            if action == "network":
                return self.network_log(params)
            if action == "console":
                return self.console_log(params)
            if action == "performance":
                return self.performance()
            if action == "frames":
                return self.frames_info()
            raise BadRequestError(f"Unknown context action {action!r}")

        return self._with_guard(guard, allow_private, run)

    def _context_result(self) -> dict:
        pages = self._pages()
        active_page = self.page
        active = next((index for index, page in enumerate(pages)
                       if page is active_page), -1)
        summaries = []
        for index, page in enumerate(pages):
            try:
                summary = {"index": index, "url": str(page.url or ""),
                           "title": str(page.title() or "")}
            except Exception:  # noqa: BLE001 - a closing page is not fatal
                summary = {"index": index, "url": "", "title": ""}
            summary["active"] = index == active
            summaries.append(summary)
        probe = {}
        if active_page is not None:
            try:
                probe = active_page.evaluate(
                    "() => ({user_agent: navigator.userAgent, locale: navigator.language,"
                    " timezone: Intl.DateTimeFormat().resolvedOptions().timeZone})")
            except Exception:  # noqa: BLE001
                probe = {}
        return {"ok": True, "engine": "panel", "shared": True,
                "context": {"headless": self.headless, "profile": str(self.profile),
                            "viewport": dict(self.viewport), "offline": self._offline,
                            "header_names": list(self._header_names),
                            "user_agent": str(probe.get("user_agent") or ""),
                            "locale": str(probe.get("locale") or ""),
                            "timezone": str(probe.get("timezone") or ""),
                            "timezone_override": self._timezone,
                            "permissions": list(self._permissions),
                            "permission_origin": self._permission_origin,
                            "dialog_policy": dict(self._dialog_policy),
                            "route_count": len(self._rules),
                            "network_entries": len(self._network),
                            "console_messages": len(self._console),
                            "page_errors": len(self._page_errors)},
                "pages": summaries, "active": active,
                "viewport": dict(self.viewport),
                "url": self._safe_url(), "title": self._safe_title()}

    @staticmethod
    def _redact_cookie(cookie: dict) -> dict:
        value = str(cookie.get("value") or "")
        result = {key: cookie.get(key) for key in
                  ("name", "domain", "path", "expires", "httpOnly", "secure", "sameSite")
                  if key in cookie}
        result.update({"has_value": bool(value), "value_length": len(value)})
        return result

    @staticmethod
    def _origin(url: str) -> str:
        try:
            parsed = urllib.parse.urlparse(str(url or ""))
            return f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else ""
        except ValueError:
            return ""

    def _session_path(self, name: str) -> Path:
        if not _SESSION_NAME.fullmatch(str(name or "")):
            raise BadRequestError(
                "Snapshot names use lowercase letters, digits and dashes, up to 49 characters")
        return self.sessions / f"{name}.json"

    def _session_list(self) -> list[dict]:
        entries = []
        try:
            paths = list(self.sessions.glob("*.json"))[:MAX_SESSIONS]
        except OSError:
            return entries
        for path in paths:
            if not _SESSION_NAME.fullmatch(path.stem):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            entries.append({"name": path.stem, "bytes": stat.st_size,
                            "modified": stat.st_mtime})
        return sorted(entries, key=lambda item: item["modified"], reverse=True)

    def _write_session(self, name: str) -> dict:
        path = self._session_path(name)
        state = self._context.storage_state() if self._context is not None else {}
        payload = {"version": 1, "saved_at": time.time(),
                   "cookies": state.get("cookies") or [],
                   "origins": state.get("origins") or []}
        self.sessions.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(path)
        return {"name": name, "cookies": len(payload["cookies"]),
                "origins": len(payload["origins"]), "bytes": path.stat().st_size}

    @staticmethod
    def _storage_items(page, kind: str) -> tuple[list[dict], int]:
        if page is None:
            return [], 0
        try:
            total = page.evaluate(
                "(kind) => (kind === 'session' ? sessionStorage : localStorage).length", kind)
            items = page.evaluate(
                "(kind) => { const store = kind === 'session' ? sessionStorage : localStorage;"
                " const out = []; for (let i = 0; i < Math.min(store.length, 500); i += 1) {"
                " const key = store.key(i); const value = store.getItem(key) || '';"
                " out.push({key: key, value_length: value.length}); } return out; }")
        except Exception:  # noqa: BLE001 - about:blank and opaque origins have no storage
            return [], 0
        return list(items or []), int(total or 0)

    def session_action(self, action: str, kind: str = "local", key: str = "",
                       value: str = "", name: str = "", url: str | None = None,
                       domain: str = "", path: str = "/", same_site: str = "Lax",
                       http_only: bool = False, secure: bool = False,
                       expires: int = -1, snapshot: str = "", guard=None,
                       allow_private: bool = True, timeout_ms: int = 30_000) -> dict:
        def run():
            context = self._context
            page = self.page
            if context is None:
                raise UnavailableError("The browser window was closed")
            if action == "info":
                cookies = context.cookies()
                items, total = self._storage_items(page, kind)
                return {"ok": True, "engine": "panel", "shared": True,
                        "cookies": len(cookies),
                        "origins": len({cookie.get("domain") for cookie in cookies}),
                        "storage": {"kind": kind, "count": total,
                                    "truncated": total > MAX_STORAGE_ITEMS},
                        "snapshots": len(self._session_list()),
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "cookies":
                cookies = context.cookies([url]) if url else context.cookies()
                redacted = [self._redact_cookie(cookie) for cookie in cookies[:MAX_COOKIES]]
                return {"ok": True, "engine": "panel", "shared": True,
                        "cookies": redacted, "count": len(cookies),
                        "truncated": len(cookies) > MAX_COOKIES,
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "set_cookie":
                if not name:
                    raise BadRequestError("set_cookie needs a cookie name")
                cookie = {"name": name[:200], "value": value[:20_000],
                          "sameSite": same_site}
                if url:
                    cookie["url"] = url
                elif domain:
                    cookie["domain"] = domain[:253]
                    cookie["path"] = (path or "/")[:500]
                else:
                    raise BadRequestError("set_cookie needs a url or domain")
                if int(expires) >= 0:
                    cookie["expires"] = int(expires)
                if http_only:
                    cookie["httpOnly"] = True
                if secure:
                    cookie["secure"] = True
                context.add_cookies([cookie])
                return {"ok": True, "engine": "panel", "shared": True,
                        "cookie": self._redact_cookie(cookie),
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "remove_cookie":
                if not name:
                    raise BadRequestError("remove_cookie needs a cookie name")
                cookies = context.cookies()
                keep = [cookie for cookie in cookies
                        if not (cookie.get("name") == name
                                and (not domain or cookie.get("domain") == domain))]
                context.clear_cookies()
                if keep:
                    context.add_cookies(keep)
                return {"ok": True, "engine": "panel", "shared": True,
                        "removed": len(cookies) - len(keep),
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "clear_cookies":
                context.clear_cookies()
                return {"ok": True, "engine": "panel", "shared": True,
                        "cleared": True, "url": self._safe_url(),
                        "title": self._safe_title()}
            if action == "storage":
                items, total = self._storage_items(page, kind)
                return {"ok": True, "engine": "panel", "shared": True,
                        "kind": kind, "items": items, "count": total,
                        "truncated": total > MAX_STORAGE_ITEMS,
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "set_storage":
                if not key:
                    raise BadRequestError("set_storage needs a key")
                if page is None:
                    raise UnavailableError("The browser window was closed")
                page.evaluate(
                    "([kind, key, value]) => (kind === 'session' ? sessionStorage"
                    " : localStorage).setItem(key, value)", [kind, key[:500], value[:20_000]])
                return {"ok": True, "engine": "panel", "shared": True,
                        "kind": kind, "key": key[:500],
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "remove_storage":
                if not key:
                    raise BadRequestError("remove_storage needs a key")
                if page is None:
                    raise UnavailableError("The browser window was closed")
                page.evaluate(
                    "([kind, key]) => (kind === 'session' ? sessionStorage"
                    " : localStorage).removeItem(key)", [kind, key[:500]])
                return {"ok": True, "engine": "panel", "shared": True,
                        "kind": kind, "key": key[:500],
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "clear_storage":
                if page is None:
                    raise UnavailableError("The browser window was closed")
                page.evaluate(
                    "(kind) => (kind === 'session' ? sessionStorage : localStorage).clear()",
                    kind)
                return {"ok": True, "engine": "panel", "shared": True,
                        "kind": kind, "cleared": True,
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "save":
                saved = self._write_session(snapshot)
                saved.update({"engine": "panel", "shared": True, "ok": True})
                return saved
            if action == "list":
                return {"ok": True, "engine": "panel", "shared": True,
                        "snapshots": self._session_list(),
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "delete":
                target = self._session_path(snapshot)
                try:
                    target.unlink()
                    deleted = True
                except FileNotFoundError:
                    deleted = False
                return {"ok": True, "engine": "panel", "shared": True,
                        "name": snapshot, "deleted": deleted}
            if action == "restore":
                target = self._session_path(snapshot)
                try:
                    if target.stat().st_size > 8_000_000:
                        raise BadRequestError("That session snapshot is too large to restore")
                    payload = json.loads(target.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    raise BadRequestError(f"No session snapshot named {snapshot!r}") from None
                except (OSError, ValueError) as failure:
                    raise BadRequestError(f"Cannot read the session snapshot: {failure}") from None
                if not isinstance(payload, dict):
                    raise BadRequestError("That file is not a browser session snapshot")
                cookies = [item for item in payload.get("cookies") or []
                           if isinstance(item, dict)][:MAX_COOKIES]
                origins = [item for item in payload.get("origins") or []
                           if isinstance(item, dict)][:10]
                context.clear_cookies()
                if cookies:
                    context.add_cookies(cookies)
                warnings = []
                active = self.page
                active_origin = self._origin(active.url) if active is not None else ""
                for entry in origins:
                    origin = str(entry.get("origin") or "")
                    items = [item for item in entry.get("localStorage") or []
                             if isinstance(item, dict) and item.get("name")][:MAX_STORAGE_ITEMS]
                    if not origin.startswith(("http://", "https://")) or not items:
                        continue
                    temporary = None
                    try:
                        if active is not None and active_origin == origin:
                            target_page = active
                        else:
                            temporary = context.new_page()
                            target_page = temporary
                            target_page.goto(origin, wait_until="domcontentloaded",
                                             timeout=timeout_ms)
                        target_page.evaluate(
                            "(items) => { for (const item of items) {"
                            " try { localStorage.setItem(String(item.name),"
                            " String(item.value ?? '')); } catch (error) {} } }", items)
                    except Exception as failure:  # noqa: BLE001
                        warnings.append(f"{origin}: {failure}"[:300])
                    finally:
                        if temporary is not None:
                            try:
                                temporary.close()
                            except Exception:  # noqa: BLE001
                                pass
                if active is not None:
                    try:
                        if not active.is_closed():
                            self._page = active
                            active.bring_to_front()
                    except Exception:  # noqa: BLE001 - the active tab can close during restore
                        pass
                return {"ok": True, "engine": "panel", "shared": True,
                        "name": snapshot, "cookies": len(cookies),
                        "origins": len(origins), "warnings": warnings,
                        "url": self._safe_url(), "title": self._safe_title()}
            if action == "clear":
                context.clear_cookies()
                if page is not None:
                    try:
                        page.evaluate(
                            "() => { localStorage.clear(); sessionStorage.clear(); }")
                    except Exception:  # noqa: BLE001 - no storage on an opaque origin
                        pass
                return {"ok": True, "engine": "panel", "shared": True,
                        "cleared": True, "url": self._safe_url(),
                        "title": self._safe_title()}
            raise BadRequestError(f"Unknown session action {action!r}")

        return self._with_guard(guard, allow_private, run)


def _control_selector(control, label: str) -> str:
    """A short, stable selector a model can use to act on this control."""
    try:
        element_id = str(control.get_attribute("id") or "").strip()
        if element_id and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,80}", element_id):
            return f"#{element_id}"
        name = str(control.get_attribute("name") or "").strip()
        if name:
            return '[name="' + name.replace('"', '\\"')[:100] + '"]'
        aria = str(control.get_attribute("aria-label") or "").strip()
        if aria:
            return '[aria-label="' + aria.replace('"', '\\"')[:120] + '"]'
        if label:
            text = " ".join(str(label).split())[:100]
            if text:
                escaped = text.replace("\\", "\\\\").replace('"', '\\"')
                return f'text="{escaped}"'
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _coordinate(value, limit: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if not math.isfinite(number):
        number = 0.0
    return max(0.0, min(limit - 1.0, number))


def _bounded_int(value, default: int, minimum: int, maximum: int) -> int:
    return bounded_int(value, default, minimum, maximum)


def _short_error(failure: Exception) -> str:
    """One concise line instead of a multiline Playwright call log."""
    text = str(failure or "").strip()
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    return (line or type(failure).__name__)[:400]


class BrowserService:
    """The IDE browser panel and the shared session agent abilities drive."""

    def __init__(self, root: Path, settings=None, engine_factory=None, traffic=None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.traffic = traffic
        self._profiles_dir = self.workspace / "browser" / "profiles"
        self._profile_state = self.workspace / "browser" / "profile.json"
        try:
            self._profiles_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            pass
        saved_profile = ""
        try:
            record = read_json(self._profile_state, {})
            if isinstance(record, dict):
                saved_profile = str(record.get("profile") or "")
        except Exception:  # noqa: BLE001 - a corrupt profile record falls back to shared
            saved_profile = ""
        self.profile = Path(
            os.environ.get("MARIANA_BROWSER_PROFILE", "").strip()
            or (self._profile_path(saved_profile) if saved_profile
                else (self.workspace / "browser" / "profile"))
        ).expanduser()
        self.sessions_dir = self.profile.parent / "sessions"
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            pass
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._factory = engine_factory or PlaywrightEngine
        self._custom_engine = engine_factory is not None
        self._lock = threading.RLock()
        # Frames are opportunistic; user input, navigation and agent calls are
        # not.  A priority queue keeps a screenshot from delaying the click
        # that caused it.
        self._queue: queue.PriorityQueue = queue.PriorityQueue(maxsize=16)
        self._sequence = 0
        self._thread: threading.Thread | None = None
        self._closed = False
        self._engine = None
        self._state = {
            "running": False, "url": "", "title": "", "headless": None,
            "dialog": "", "started_at": None, "last_error": "",
            "last_command": "", "last_command_at": None,
        }
        self._frame: bytes | None = None
        self._frame_meta: dict = {}
        self._frame_at = 0.0
        self._frame_busy = False
        self._working = False
        self._takeover = {"active": False, "until": 0.0, "reason": "",
                         "requested_at": 0.0}

    # -- availability and status -----------------------------------------
    def _install_hint(self) -> str:
        return "" if self._custom_engine else _install_hint()

    def _agent_control(self) -> bool:
        if (os.environ.get("MARIANA_AGENT_ALLOW_OS") == "1"
                or os.environ.get("MARIANA_AGENT_ALLOW_SHELL") == "1"):
            return True
        try:
            return bool(self._settings().get("allow_os_access"))
        except Exception:  # noqa: BLE001 - a settings failure keeps the safe default
            return False

    def status(self) -> dict:
        """Cached panel state; never blocks on the browser thread."""
        with self._lock:
            engine = self._engine
        if engine is not None and not getattr(engine, "running", True):
            # The user or the OS closed the window between polls. Reflect it
            # now so the dock offers Open browser instead of a stale page. The
            # worker owns the Playwright object and closes it on its next pass.
            with self._lock:
                if self._engine is engine:
                    self._engine = None
                    self._state.update({
                        "running": False, "url": "", "title": "",
                        "started_at": None,
                        "last_error": ("The browser session was closed; open the browser "
                                       "panel again."),
                    })
                    self._frame = None
                    self._frame_meta = {}
                    self._frame_at = 0.0
                    closed = self._closed
            if not closed:
                # The worker owns Playwright, so ask it to stop the dead driver
                # instead of leaving the process behind until the next Open.
                try:
                    self._put(0, "reap", {}, _Box(), timeout=0.5)
                except queue.Full:
                    pass
        with self._lock:
            state = dict(self._state)
            viewport = dict(state.get("viewport") or VIEWPORT)
            profile = self.profile
            running = bool(self._engine is not None or state.get("running"))
        # Probing for Playwright and a matching Chromium build touches the filesystem
        # and imports the driver; a running session is already available and does
        # not need that probe on every status or input response.
        hint = "" if running else self._install_hint()
        return {
            **state,
            "available": not hint,
            "install_hint": hint,
            "reason": hint,
            "engine": "playwright",
            "profile": self._relative(profile),
            "persistent": True,
            "agent_control": self._agent_control(),
            "viewport": viewport,
            "takeover": self.takeover_status(),
        }

    # -- operator takeover and isolated profiles --------------------------
    def _takeover_seconds(self, value=None) -> float:
        if value not in (None, ""):
            try:
                return max(30.0, min(3600.0, float(value)))
            except (TypeError, ValueError, OverflowError):
                pass
        try:
            configured = self._settings().get("browser", {}).get("takeover_seconds")
            return max(30.0, min(3600.0, float(configured or 300)))
        except Exception:  # noqa: BLE001
            return 300.0

    def _expire_takeover_locked(self) -> None:
        if self._takeover["active"] and time.time() >= self._takeover["until"]:
            self._takeover.update({"active": False, "until": 0.0, "reason": ""})

    def takeover_status(self, now: float | None = None) -> dict:
        moment = time.time() if now is None else float(now)
        with self._lock:
            self._expire_takeover_locked()
            active = bool(self._takeover["active"])
            until = self._takeover["until"] if active else 0.0
            return {
                "active": active, "until": until,
                "remaining_seconds": max(0.0, until - moment) if active else 0.0,
                "reason": self._takeover["reason"] if active else "",
                "requested_at": self._takeover["requested_at"] if active else 0.0,
            }

    def take_over(self, reason: str = "", seconds=None) -> dict:
        """Reserve the shared browser for the human (CAPTCHA, 2FA, login)."""
        with self._lock:
            self._takeover = {
                "active": True, "until": time.time() + self._takeover_seconds(seconds),
                "reason": str(reason or "")[:300], "requested_at": time.time(),
            }
        return self.takeover_status()

    def hand_back(self) -> dict:
        """Release a human takeover so the agent can continue in the same tab."""
        with self._lock:
            self._takeover = {"active": False, "until": 0.0, "reason": "",
                             "requested_at": 0.0}
        return self.takeover_status()

    def _assert_agent_control(self) -> None:
        with self._lock:
            self._expire_takeover_locked()
            active = bool(self._takeover["active"])
            reason = self._takeover["reason"]
            remaining = max(0, int(self._takeover["until"] - time.time()))
        if active:
            detail = f" ({reason})" if reason else ""
            raise ConflictError(
                f"The operator has taken over the browser{detail}; wait for Hand back or "
                f"about {remaining}s for the takeover to expire")

    def _profile_path(self, name: str = "") -> Path:
        clean = str(name or "").strip().lower()
        if not clean or clean in {"shared", "default"}:
            return self.workspace / "browser" / "profile"
        if not _SESSION_NAME.fullmatch(clean):
            raise BadRequestError(
                "Browser profile names use lowercase letters, digits and dashes, up to 49")
        return self._profiles_dir / clean

    def list_profiles(self) -> dict:
        profiles = [{"name": "shared", "label": "Shared", "active": False}]
        try:
            for path in sorted(self._profiles_dir.iterdir()):
                if path.is_dir() and _SESSION_NAME.fullmatch(path.name):
                    profiles.append({"name": path.name, "label": path.name, "active": False})
        except OSError:
            pass
        active = self._relative(self.profile)
        for entry in profiles:
            entry["active"] = self._relative(self._profile_path(entry["name"])) == active
        return {"profiles": profiles, "active": active}

    def switch_profile(self, name: str) -> dict:
        """Switch the persistent profile (personal/shared vs per-task profiles)."""
        target = self._profile_path(name)
        if target == self.profile:
            return self.list_profiles()
        try:
            with self._lock:
                running = bool(self._state.get("running")) or self._engine is not None
            if running:
                self.close_browser()
            target.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.profile = target
            self.sessions_dir = target.parent / "sessions"
            self.sessions_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            write_json(self._profile_state,
                       {"profile": str(name or "shared"), "updated": time.time()},
                       mode=0o600)
        except OSError as error:
            raise UnavailableError(f"Could not switch browser profile: {error}") from None
        return self.list_profiles()

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    # -- lifecycle --------------------------------------------------------
    def _ensure_thread(self) -> None:
        with self._lock:
            if self._closed:
                raise UnavailableError("The browser panel is shutting down")
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._loop, name="mariana-browser", daemon=True)
            self._thread.start()

    def _config(self) -> dict:
        try:
            home = str(self._settings().get("workbench", {}).get("browser_home") or "")
        except Exception:  # noqa: BLE001 - a settings failure keeps an empty home page
            home = ""
        capture = None
        if self.traffic is not None and self.traffic.should_capture("browser"):
            capture = self._capture_exchange
        return {
            "profile": str(self.profile),
            "headless": _headless(),
            "viewport": dict(VIEWPORT),
            "executable": browser_binary(),
            "sessions": str(self.sessions_dir),
            "home": home,
            "capture": capture,
            "capture_session": "browser-panel",
        }

    def _capture_exchange(self, entry: dict) -> None:
        if self.traffic is None or not self.traffic.should_capture("browser"):
            return
        payload = dict(entry)
        payload["source"] = "browser"
        payload.setdefault("session_id", "browser-panel")
        self.traffic.enqueue_exchange(**payload)

    def start(self) -> dict:
        """Start the persistent browser if it is not already running."""
        hint = self._install_hint()
        if hint:
            raise UnavailableError(hint)
        with self._lock:
            running = bool(self._state.get("running"))
        if running and self._engine is not None:
            return self.status()
        self._submit("start", timeout=75.0, config=self._config())
        return self.status()

    def ensure_started(self) -> None:
        with self._lock:
            running = bool(self._state.get("running"))
        if not running:
            self.start()

    def close_browser(self) -> dict:
        """Stop the browser but leave the service ready to start it again."""
        self._submit("close", timeout=20.0)
        return self.status()

    def close(self) -> None:
        """Stop the browser and the worker thread; called from ``Studio.close``."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        try:
            self._put(0, "shutdown", {}, _Box(), timeout=2.0)
        except queue.Full:
            pass
        if thread is not None:
            thread.join(timeout=12.0)
        with self._lock:
            self._engine = None
            self._state.update({"running": False, "url": "", "title": "",
                                "started_at": None})
        self._drop_frame()

    # -- worker -----------------------------------------------------------
    def _put(self, priority: int, command: str, kwargs: dict, box: _Box,
             timeout: float = 2.0) -> None:
        with self._lock:
            self._sequence += 1
            order = self._sequence
        self._queue.put((priority, order, command, kwargs, box), timeout=timeout)

    def _submit(self, command: str, timeout: float, priority: int = 0, **kwargs):
        box = _Box()
        self._ensure_thread()
        try:
            self._put(priority, command, kwargs, box)
        except queue.Full:
            raise UnavailableError(
                "The browser is busy with another operation; wait for the page to settle") from None
        if not box.event.wait(timeout):
            # Drop a command the caller already gave up on instead of running it
            # later (a stale click or a stack of old frame screenshots) and
            # delaying the next live request.
            box.cancelled = True
            raise UnavailableError(
                "The browser did not answer in time; wait for the page to load and try again")
        if box.error is not None:
            error = box.error
            if isinstance(error, StudioError):
                raise error
            raise UnavailableError(f"The browser operation failed: {error}") from error
        return box.value

    def _next_command(self, engine):
        """Wait for the next queued command, pumping pushed frames while idle."""
        pumpable = False
        if engine is not None:
            needs_pump = getattr(engine, "needs_pump", None)
            if callable(needs_pump):
                try:
                    pumpable = bool(needs_pump())
                except Exception:  # noqa: BLE001 - a broken pump must not block commands
                    pumpable = False
        if not pumpable:
            return self._queue.get()
        try:
            return self._queue.get(timeout=SCREENCAST_POLL_SECONDS)
        except queue.Empty:
            try:
                engine.pump()
            except Exception:  # noqa: BLE001 - a failed pump must not stop the worker
                pass
            return None

    def _loop(self) -> None:
        engine = None
        while True:
            item = self._next_command(engine)
            if item is None:
                continue
            _priority, _order, name, kwargs, box = item
            if name == "shutdown":
                if engine is not None:
                    try:
                        engine.close()
                    except Exception:  # noqa: BLE001
                        pass
                box.event.set()
                return
            if box.cancelled:
                box.event.set()
                continue
            with self._lock:
                self._working = True
            try:
                if name == "start":
                    if engine is not None and not getattr(engine, "running", False):
                        self._lost(engine)
                        engine = None
                    if engine is None:
                        engine = self._factory(kwargs["config"])
                        try:
                            engine.start()
                        except Exception:
                            try:
                                engine.close()
                            except Exception:  # noqa: BLE001
                                pass
                            engine = None
                            raise
                        with self._lock:
                            self._engine = engine
                            self._state["started_at"] = time.time()
                    result = self._engine_state(engine)
                elif name == "close":
                    if engine is not None:
                        engine.close()
                        engine = None
                    with self._lock:
                        self._engine = None
                        self._state.update({"running": False, "url": "", "title": "",
                                            "started_at": None, "last_error": ""})
                    self._drop_frame()
                    result = {"running": False}
                elif name == "reap":
                    if engine is not None and not getattr(engine, "running", True):
                        engine = self._lost(engine)
                    result = {"running": False}
                else:
                    if engine is None:
                        raise ConflictError(
                            "The browser is not open; open the browser panel first")
                    if not getattr(engine, "running", True):
                        engine = self._lost(engine)
                        raise UnavailableError(
                            "The browser session was closed; open the browser panel again")
                    try:
                        result = getattr(engine, name)(**kwargs)
                    except Exception:
                        if not getattr(engine, "running", True):
                            engine = self._lost(engine)
                            raise UnavailableError(
                                "The browser session was closed; open the browser panel again",
                            ) from None
                        raise
                box.value = result
                self._remember(name, engine, result)
            except Exception as error:  # noqa: BLE001 - reported to the caller
                box.error = error
                with self._lock:
                    self._state["last_error"] = str(error)[:600]
            finally:
                with self._lock:
                    self._working = False
                box.event.set()

    def _engine_state(self, engine) -> dict:
        try:
            value = engine.state()
        except Exception:  # noqa: BLE001
            value = {}
        with self._lock:
            self._state.update({key: value[key] for key in _STATE_KEYS if key in value})
            self._state["running"] = True
            self._state["last_error"] = ""
        return value

    def _lost(self, engine):
        try:
            engine.close()
        except Exception:  # noqa: BLE001
            pass
        with self._lock:
            self._engine = None
            self._state.update({
                "running": False, "url": "", "title": "", "started_at": None,
                "last_error": ("The browser session was closed; open the browser panel "
                               "again."),
            })
        self._drop_frame()
        return None

    def _remember(self, name: str, engine, result) -> None:
        with self._lock:
            if isinstance(result, dict):
                self._state.update({key: result[key] for key in _STATE_KEYS
                                    if key in result})
            self._state["last_command"] = name
            self._state["last_command_at"] = time.time()
            self._state["last_error"] = ""
            if name in {"navigate", "back", "forward", "reload", "act", "fetch", "shot",
                        "dom", "evaluate", "context_action", "session_action", "input"}:
                self._frame_at = 0.0  # the next frame must show the new page or click

    # -- navigation used by the panel ------------------------------------
    def navigate(self, url: str, timeout_ms: int = 30_000) -> dict:
        """Open a URL in the visible panel (a direct user action)."""
        url = _clean_url(url)
        self.ensure_started()
        self._submit("navigate", timeout=timeout_ms / 1000 + 5.0,
                     url=url, guard=None, allow_private=True, timeout_ms=timeout_ms)
        return self.status()

    def action(self, name: str) -> dict:
        if name not in {"back", "forward", "reload"}:
            raise BadRequestError("Browser action must be back, forward or reload")
        self.ensure_started()
        self._submit(name, timeout=40.0)
        return self.status()

    def input(self, event: dict) -> dict:
        self.ensure_started()
        self._submit("input", timeout=20.0, event=event)
        return self.status()

    def frame(self) -> tuple[bytes | None, dict]:
        """The newest JPEG viewport frame, or the last one while the page is busy."""
        with self._lock:
            if not self._state.get("running"):
                raise ConflictError(
                    "The browser is not running; open the browser panel first")
            cached = self._frame
            cached_meta = dict(self._frame_meta)
            if cached is not None and time.monotonic() - self._frame_at < FRAME_MAX_AGE:
                return cached, cached_meta
            if self._frame_busy:
                return cached, cached_meta
            if self._working and cached is not None:
                # A long agent call or navigation owns the worker; show the last
                # frame immediately instead of blocking an HTTP thread behind it.
                return cached, cached_meta
            self._frame_busy = True
        try:
            data, meta = self._submit("frame", timeout=2.5, priority=1)
        except UnavailableError:
            with self._lock:
                cached = self._frame
                cached_meta = dict(self._frame_meta)
            if cached is not None:
                return cached, cached_meta
            raise
        finally:
            with self._lock:
                self._frame_busy = False
        with self._lock:
            self._frame = data
            self._frame_meta = dict(meta)
            self._frame_at = time.monotonic()
            self._state.update({key: meta[key] for key in _STATE_KEYS if key in meta})
        return data, dict(meta)

    def _drop_frame(self) -> None:
        with self._lock:
            self._frame = None
            self._frame_meta = {}
            self._frame_at = 0.0
            self._frame_busy = False

    # -- shared session for agent abilities -------------------------------
    def fetch(self, url: str | None = None, guard=None, allow_private: bool = True,
              timeout_ms: int = 30_000, params: dict | None = None) -> dict:
        """Read the current page, or open ``url`` first and then read it."""
        self._assert_agent_control()
        if url:
            url = _clean_url(url)
        self.ensure_started()
        result = self._submit("fetch", timeout=timeout_ms / 1000 + 10.0,
                              url=url, guard=guard, allow_private=allow_private,
                              timeout_ms=timeout_ms, params=dict(params or {}))
        return dict(result)

    def act(self, actions: list[dict], url: str | None = None, guard=None,
            allow_private: bool = True, timeout_ms: int = 15_000,
            params: dict | None = None, screenshot_path: str | None = None,
            full_page: bool = False) -> dict:
        """Run bounded actions on the shared page and return its new state."""
        self._assert_agent_control()
        if url:
            url = _clean_url(url)
        self.ensure_started()
        return dict(self._submit(
            "act", timeout=max(30.0, timeout_ms / 1000 + 15.0),
            actions=list(actions), url=url, guard=guard, allow_private=allow_private,
            timeout_ms=timeout_ms, params=dict(params or {}),
            screenshot_path=screenshot_path, full_page=bool(full_page),
        ))

    def shot(self, path: str, actions: list[dict] | None = None, url: str | None = None,
             guard=None, allow_private: bool = True, timeout_ms: int = 15_000,
             full_page: bool = False) -> dict:
        """Capture the shared page (optionally after actions) to ``path``."""
        self._assert_agent_control()
        if url:
            url = _clean_url(url)
        self.ensure_started()
        return dict(self._submit(
            "shot", timeout=max(30.0, timeout_ms / 1000 + 15.0),
            path=path, actions=list(actions or []), url=url, guard=guard,
            allow_private=allow_private, timeout_ms=timeout_ms,
            full_page=bool(full_page),
        ))

    # -- DOM, JavaScript, context and sessions ---------------------------
    def dom(self, params: dict, guard=None, allow_private: bool = True) -> dict:
        """Read or change elements in the shared page."""
        self._assert_agent_control()
        action = str(params.get("action") or "query").strip().lower()
        if action not in DOM_ACTIONS:
            raise BadRequestError(
                "DOM action must be one of: " + ", ".join(sorted(DOM_ACTIONS)))
        selector = str(params.get("selector") or "").strip()[:1_000]
        if not selector:
            raise BadRequestError("browser.dom needs a selector")
        if action in {"attribute", "set_attribute", "remove_attribute"} \
                and not str(params.get("attribute") or "").strip():
            raise BadRequestError(f"{action} needs an attribute name")
        url = _optional_url(params.get("url"))
        position = str(params.get("html_position") or "beforeend").strip().lower()
        if position not in {"beforebegin", "afterbegin", "beforeend", "afterend"}:
            raise BadRequestError(
                "html_position must be beforebegin, afterbegin, beforeend or afterend")
        max_chars = _bounded_int(params.get("max_chars"), 20_000, 500, MAX_EVAL_CHARS)
        timeout_ms = _bounded_int(params.get("timeout"), 30, 5, 120) * 1_000
        state = str(params.get("state") or "visible").strip().lower()
        if state not in {"attached", "detached", "hidden", "visible"}:
            state = "visible"
        if action == "press" and not str(params.get("value") or "").strip():
            raise BadRequestError("press needs a key in value")
        self.ensure_started()
        return dict(self._submit(
            "dom", timeout=timeout_ms / 1000 + 20.0, action=action, selector=selector,
            url=url, guard=guard, allow_private=allow_private,
            value=_clean_text(params.get("value"), 20_000),
            attribute=str(params.get("attribute") or "")[:200],
            all_matches=flag(params, "all"), html_position=position,
            max_chars=max_chars, timeout_ms=timeout_ms, state=state,
        ))

    def evaluate(self, params: dict, guard=None, allow_private: bool = True) -> dict:
        """Evaluate one JavaScript expression in the shared page."""
        self._assert_agent_control()
        expression = str(params.get("expression") or "").strip()
        if not expression:
            raise BadRequestError("browser.eval needs an expression")
        expression = expression[:20_000]
        url = _optional_url(params.get("url"))
        max_chars = _bounded_int(params.get("max_chars"), 20_000, 500, MAX_EVAL_CHARS)
        timeout_ms = _bounded_int(params.get("timeout"), 30, 5, 120) * 1_000
        extra = {}
        if "arg" in params:
            extra["arg"] = params.get("arg")
        self.ensure_started()
        return dict(self._submit(
            "evaluate", timeout=timeout_ms / 1000 + 20.0, expression=expression,
            url=url, guard=guard, allow_private=allow_private, max_chars=max_chars,
            timeout_ms=timeout_ms, **extra,
        ))

    def context(self, params: dict, guard=None, allow_private: bool = True) -> dict:
        """Inspect or change tabs, viewport, headers and emulation."""
        self._assert_agent_control()
        action = str(params.get("action") or "info").strip().lower()
        if action not in CONTEXT_ACTIONS:
            raise BadRequestError(
                "Context action must be one of: " + ", ".join(sorted(CONTEXT_ACTIONS)))
        index = _bounded_int(params.get("index"), 0, 0, MAX_PAGES - 1)
        url = _optional_url(params.get("url")) if action == "open" else None
        width = _bounded_int(params.get("width"), VIEWPORT["width"], 320, 3840)
        height = _bounded_int(params.get("height"), VIEWPORT["height"], 200, 2160)
        headers = _clean_headers(params.get("headers"))
        color_scheme = str(params.get("color_scheme") or "no-preference").strip()
        if color_scheme not in {"no-preference", "light", "dark"}:
            raise BadRequestError("color_scheme must be no-preference, light or dark")
        reduced_motion = str(params.get("reduced_motion") or "no-preference").strip()
        if reduced_motion not in {"no-preference", "reduce"}:
            raise BadRequestError("reduced_motion must be no-preference or reduce")
        timeout_ms = _bounded_int(params.get("timeout"), 30, 5, 120) * 1_000
        extra: dict = {}
        if action == "geolocation":
            latitude = params.get("latitude")
            longitude = params.get("longitude")
            if latitude is not None or longitude is not None:
                if latitude is None or longitude is None:
                    raise BadRequestError("geolocation needs both latitude and longitude")
                try:
                    lat = max(-90.0, min(90.0, float(latitude)))
                    lon = max(-180.0, min(180.0, float(longitude)))
                    accuracy = max(0.0, min(100_000.0, float(params.get("accuracy") or 0.0)))
                except (TypeError, ValueError):
                    raise BadRequestError(
                        "latitude, longitude and accuracy must be numbers") from None
                extra = {"latitude": lat, "longitude": lon, "accuracy": accuracy}
        elif action == "permissions":
            raw = params.get("permissions", params.get("permission"))
            items = raw if isinstance(raw, list) else ([raw] if raw else [])
            names = []
            for item in items[:20]:
                name = str(item or "").strip()
                if name not in BROWSER_PERMISSIONS:
                    raise BadRequestError(
                        f"Unknown browser permission {name!r}; use one of "
                        + ", ".join(sorted(BROWSER_PERMISSIONS)))
                names.append(name)
            extra = {"permissions": names,
                     "origin": str(params.get("origin") or "").strip()[:500]}
        elif action == "timezone":
            timezone = str(params.get("timezone") or "").strip()[:64]
            if timezone and not re.fullmatch(r"[A-Za-z0-9_+./-]+", timezone):
                raise BadRequestError("timezone must be an IANA name such as Europe/London")
            extra = {"timezone": timezone}
        elif action == "route":
            kind = str(params.get("kind") or "block").strip().lower()
            if kind not in {"block", "mock"}:
                raise BadRequestError("route kind must be block or mock")
            pattern = str(params.get("pattern") or params.get("url") or "").strip()[:500]
            if not pattern:
                raise BadRequestError("route needs a pattern or url")
            extra = {
                "kind": kind, "pattern": pattern,
                "status": _bounded_int(params.get("status"), 200, 100, 599),
                "headers": _clean_headers(params.get("headers")),
                "content_type": str(params.get("content_type") or "")[:200],
                "body": str(params.get("body") or "")[:MAX_RULE_BODY],
                "delay_ms": _bounded_int(params.get("delay_ms"), 0, 0, 2_000),
            }
        elif action == "unroute":
            extra = {"id": params.get("id"),
                     "pattern": str(params.get("pattern") or "").strip()[:500],
                     "all": flag(params, "all")}
        elif action == "dialog":
            extra = {"accept": flag(params, "accept"),
                     "prompt_text": str(params.get("prompt_text") or "")[:1_000]}
        elif action in {"network", "console"}:
            extra = {
                "url": str(params.get("url") or "")[:500],
                "method": str(params.get("method") or "")[:16],
                "type": str(params.get("type") or params.get("resource_type") or "")[:40],
                "status": params.get("status"),
                "query": str(params.get("query") or "")[:300],
                "limit": _bounded_int(params.get("limit"), 100, 1,
                                      MAX_NETWORK_ENTRIES if action == "network"
                                      else MAX_CONSOLE_ENTRIES),
            }
        elif action == "media":
            forced = str(params.get("forced_colors") or "").strip()
            if forced and forced not in {"active", "none"}:
                raise BadRequestError("forced_colors must be active or none")
            contrast = str(params.get("contrast") or "").strip()
            if contrast and contrast not in {"more", "no-preference"}:
                raise BadRequestError("contrast must be more or no-preference")
            media_type = str(params.get("media") or "").strip()
            if media_type and media_type not in {"screen", "print"}:
                raise BadRequestError("media must be screen or print")
            extra = {key: value for key, value in
                     (("forced_colors", forced), ("contrast", contrast),
                      ("media", media_type)) if value}
        self.ensure_started()
        return dict(self._submit(
            "context_action", timeout=timeout_ms / 1000 + 20.0, action=action,
            index=index, url=url, width=width, height=height, headers=headers,
            offline=flag(params, "offline"), color_scheme=color_scheme,
            reduced_motion=reduced_motion, guard=guard,
            allow_private=allow_private, timeout_ms=timeout_ms, params=extra,
        ))

    def session(self, params: dict, guard=None, allow_private: bool = True) -> dict:
        """Inspect or change cookies, storage and named session snapshots."""
        self._assert_agent_control()
        action = str(params.get("action") or "info").strip().lower()
        if action not in SESSION_ACTIONS:
            raise BadRequestError(
                "Session action must be one of: " + ", ".join(sorted(SESSION_ACTIONS)))
        storage_actions = {"storage", "set_storage", "remove_storage", "clear_storage"}
        kind = str(params.get("kind") or "local").strip().lower()
        if kind not in {"local", "session"}:
            if action in storage_actions:
                raise BadRequestError("kind must be local or session")
            # Cookie actions ignore kind; a caller echoing "cookie" is harmless.
            kind = "local"
        snapshot = str(params.get("snapshot") or "").strip()
        if snapshot and not _SESSION_NAME.fullmatch(snapshot):
            raise BadRequestError(
                "Snapshot names use lowercase letters, digits and dashes, up to 49 characters")
        name = str(params.get("name") or "")[:200]
        if action in {"set_cookie", "remove_cookie"} and not name:
            raise BadRequestError(f"{action} needs a cookie name")
        url = _optional_url(params.get("url"))
        domain = str(params.get("domain") or "").strip()[:253]
        if action == "set_cookie" and not url and not domain:
            raise BadRequestError("set_cookie needs a url or domain")
        if domain and not re.fullmatch(r"\.?[A-Za-z0-9.-]+", domain):
            raise BadRequestError("Cookie domain must be a plain host name")
        raw_path = str(params.get("path") or "/")[:500]
        if action == "set_cookie" and not raw_path.startswith("/"):
            raise BadRequestError("Cookie path must start with /")
        path = raw_path if raw_path.startswith("/") else "/"
        site_key = str(params.get("same_site") or "Lax").strip().lower().replace("-", "_").replace(" ", "_")
        same_site = {"lax": "Lax", "strict": "Strict", "none": "None",
                     "no_restriction": "None", "norestriction": "None",
                     "unspecified": "Lax", "": "Lax"}.get(site_key, site_key.title())
        if same_site not in {"Lax", "Strict", "None"}:
            raise BadRequestError(
                "same_site must be Lax, Strict or None (no_restriction maps to None)")
        expires = _bounded_int(params.get("expires"), -1, -1, 10**10)
        timeout_ms = _bounded_int(params.get("timeout"), 30, 5, 120) * 1_000
        if action in {"save", "restore", "delete"} and not snapshot:
            raise BadRequestError(f"{action} needs a snapshot name")
        self.ensure_started()
        return dict(self._submit(
            "session_action", timeout=max(30.0, timeout_ms / 1000 + 20.0),
            action=action, kind=kind, key=str(params.get("key") or "")[:500],
            value=_clean_text(params.get("value"), 20_000), name=name,
            url=url, domain=domain, path=path, same_site=same_site,
            http_only=flag(params, "http_only"), secure=flag(params, "secure"),
            expires=expires, snapshot=snapshot, guard=guard,
            allow_private=allow_private, timeout_ms=timeout_ms,
        ))
