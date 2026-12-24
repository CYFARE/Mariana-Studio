"""The authenticated IDE browser panel and its shared agent session."""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from mariana.studio import browser as browser_module
from mariana.studio.browser import BrowserService
from mariana.studio.errors import BadRequestError, ConflictError, UnavailableError
from mariana.agents.tools import ToolError, execute_ability
from tests.helpers import wait_for

# A valid 1x1 red PNG, so screenshot analysis works without Pillow in the test.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLv"
    "AAAAAElFTkSuQmCC"
)


class FakeEngine:
    """A scriptable stand-in for Playwright's persistent context."""

    running = False

    def __init__(self, config: dict):
        self.config = config
        self.url = ""
        self.title = ""
        self.headless = bool(config.get("headless"))
        self.calls: list[tuple] = []

    def start(self) -> dict:
        self.running = True
        self.calls.append(("start",))
        return self.state()

    def close(self) -> None:
        self.running = False
        self.calls.append(("close",))

    def state(self) -> dict:
        return {"url": self.url, "title": self.title, "headless": self.headless,
                "dialog": "", "viewport": {"width": 1280, "height": 800}}

    def navigate(self, url, guard=None, allow_private=True, timeout_ms=30_000) -> dict:
        self.calls.append(("navigate", url, guard, allow_private))
        self.url = url
        self.title = "Example page"
        return self.state()

    def fetch(self, url=None, guard=None, allow_private=True, timeout_ms=30_000,
              params=None) -> dict:
        self.calls.append(("fetch", url, params))
        if url:
            self.navigate(url, guard=guard, allow_private=allow_private,
                          timeout_ms=timeout_ms)
        return {**self.state(), "ok": True, "engine": "panel", "shared": True,
                "text": "Visible page text", "chars": 17, "truncated": False,
                "links": [{"text": "Next", "href": "/next", "selector": "text=Next"}],
                "forms": []}

    def act(self, actions, url=None, guard=None, allow_private=True,
            timeout_ms=15_000, params=None, screenshot_path=None,
            full_page=False) -> dict:
        self.calls.append(("act", actions, url, screenshot_path))
        if url:
            self.navigate(url, guard=guard, allow_private=allow_private,
                          timeout_ms=timeout_ms)
        if screenshot_path:
            Path(screenshot_path).write_bytes(PNG)
        return {**self.state(), "ok": True, "engine": "panel", "shared": True,
                "text": "After actions", "chars": 13, "truncated": False,
                "links": [], "forms": [], "actions": [
                    {"index": 0, "type": "click", "ok": True}],
                "_screenshot_written": bool(screenshot_path)}

    def shot(self, path, actions=None, url=None, guard=None, allow_private=True,
             timeout_ms=15_000, full_page=False) -> dict:
        self.calls.append(("shot", path, actions, url))
        if url:
            self.navigate(url, guard=guard, allow_private=allow_private,
                          timeout_ms=timeout_ms)
        Path(path).write_bytes(PNG)
        return {"ok": True, "url": self.url, "title": self.title, "actions": []}

    def frame(self, quality=62):
        self.calls.append(("frame",))
        return PNG, self.state()

    def input(self, event) -> dict:
        self.calls.append(("input", dict(event)))
        return self.state()

    def back(self, timeout_ms=30_000) -> dict:
        return self.state()

    def forward(self, timeout_ms=30_000) -> dict:
        return self.state()

    def reload(self, timeout_ms=30_000) -> dict:
        return self.state()

    def dom(self, action, selector, **kwargs) -> dict:
        self.calls.append(("dom", action, selector, kwargs.get("value", "")))
        self.last_dom = kwargs
        return {"ok": True, "action": action, "selector": selector, "count": 1,
                "total": 1, "matches": [], "truncated": False,
                "url": self.url, "title": self.title}

    def evaluate(self, expression, **kwargs) -> dict:
        self.calls.append(("evaluate", expression))
        self.last_evaluate = kwargs
        return {"ok": True, "result": "Example page", "chars": 12,
                "truncated": False, "url": self.url, "title": self.title}

    def context_action(self, action, **kwargs) -> dict:
        self.calls.append(("context_action", action, kwargs))
        self.last_context = kwargs
        return {"ok": True, "action": action, "active": 0,
                "pages": [{"index": 0, "url": self.url, "title": self.title,
                           "active": True}],
                "context": {"viewport": {"width": 1280, "height": 800}},
                "url": self.url, "title": self.title}

    def session_action(self, action, **kwargs) -> dict:
        self.calls.append(("session_action", action, kwargs))
        self.last_session = kwargs
        return {"ok": True, "action": action, "url": self.url, "title": self.title}


@pytest.fixture
def service(tmp_path):
    instance = BrowserService(
        tmp_path, engine_factory=lambda config: FakeEngine(config))
    try:
        yield instance
    finally:
        instance.close()


def test_the_panel_runs_headless_by_default(monkeypatch):
    monkeypatch.delenv("MARIANA_BROWSER_HEADLESS", raising=False)
    assert browser_module._headless() is True
    monkeypatch.setenv("MARIANA_BROWSER_HEADLESS", "0")
    assert browser_module._headless() is False
    monkeypatch.setenv("MARIANA_BROWSER_HEADLESS", "true")
    assert browser_module._headless() is True


def test_a_closed_browser_is_reported_without_a_raw_screenshot_error(service):
    assert service.start()["running"] is True
    engine = service._engine
    engine.running = False

    status = service.status()
    assert status["running"] is False
    assert "session was closed" in status["last_error"]
    # The request thread must not touch Playwright; the worker closes it.
    assert ("close",) not in engine.calls

    restarted = service.start()
    assert restarted["running"] is True
    assert service._engine is not engine


def test_a_closed_frame_marks_the_session_lost(tmp_path):
    class ClosedFrameEngine(FakeEngine):
        def frame(self, quality=62):
            self.running = False
            raise RuntimeError("Target page, context or browser has been closed")

    service = BrowserService(
        tmp_path, engine_factory=lambda config: ClosedFrameEngine(config))
    try:
        assert service.start()["running"] is True
        with pytest.raises(UnavailableError, match="session was closed"):
            service.frame()
        status = service.status()
        assert status["running"] is False
        assert "session was closed" in status["last_error"]
    finally:
        service.close()


def test_runtime_detection_requires_the_matching_playwright_revision(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    (cache / "chromium-999" / "INSTALLATION_COMPLETE").parent.mkdir(parents=True)
    (cache / "chromium-999" / "INSTALLATION_COMPLETE").write_text("", encoding="utf-8")
    monkeypatch.setattr(browser_module, "_playwright_cache_roots", lambda: [cache])
    monkeypatch.setattr(browser_module, "_playwright_expected_browsers",
                        lambda: ["chromium-999"])
    assert browser_module.playwright_browser_present() is True
    monkeypatch.setattr(browser_module, "_playwright_expected_browsers",
                        lambda: ["chromium-1248"])
    assert browser_module.playwright_browser_present() is False


class _FakePage:
    url = "about:blank"

    def is_closed(self):
        return False

    def on(self, *args, **kwargs):
        return None

    def title(self):
        return ""

    def bring_to_front(self):
        return None


class _FakeContext:
    def __init__(self):
        self.pages = []

    def add_init_script(self, script):
        return None

    def route(self, pattern, handler):
        return None

    def on(self, event, handler):
        return None

    def new_page(self):
        page = _FakePage()
        self.pages.append(page)
        return page

    def close(self):
        return None


def _fake_playwright(monkeypatch, chromium):
    """Install a fake ``playwright.sync_api`` module and return its driver."""

    class Driver:
        def __init__(self):
            self.chromium = chromium
            self.stopped = False

        def stop(self):
            self.stopped = True

    driver = Driver()
    module = types.ModuleType("playwright.sync_api")
    module.sync_playwright = lambda: types.SimpleNamespace(start=lambda: driver)
    parent = types.ModuleType("playwright")
    parent.sync_api = module
    monkeypatch.setitem(sys.modules, "playwright", parent)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", module)
    return driver


def test_the_panel_prefers_full_chromium_headless_and_container_flags(tmp_path, monkeypatch):
    class Chromium:
        def __init__(self):
            self.calls = []

        def launch_persistent_context(self, **options):
            self.calls.append(options)
            if options.get("channel") != "chromium":
                raise RuntimeError("the headless shell is not installed")
            return _FakeContext()

    chromium = Chromium()
    _fake_playwright(monkeypatch, chromium)
    engine = browser_module.PlaywrightEngine({
        "profile": str(tmp_path / "profile"), "headless": True})
    try:
        state = engine.start()
        assert state["headless"] is True
        assert chromium.calls[0]["channel"] == "chromium"
        assert chromium.calls[0]["args"] == [
            "--disable-dev-shm-usage",
            "--disable-blink-features=AutomationControlled",
        ]
    finally:
        engine.close()


def test_a_headless_panel_sends_a_normal_chrome_user_agent(tmp_path, monkeypatch):
    class Chromium:
        executable_path = "/opt/chrome"

        def __init__(self):
            self.calls = []

        def launch_persistent_context(self, **options):
            self.calls.append(options)
            return _FakeContext()

    chromium = Chromium()
    _fake_playwright(monkeypatch, chromium)
    monkeypatch.setattr(
        browser_module.browser_runtime, "binary_version",
        lambda binary: "159.0.8154.6" if binary == "/opt/chrome" else "")
    engine = browser_module.PlaywrightEngine({
        "profile": str(tmp_path / "profile"), "headless": True})
    try:
        engine.start()
        user_agent = chromium.calls[0]["user_agent"]
        assert "Chrome/159.0.8154.6" in user_agent
        assert "HeadlessChrome" not in user_agent
    finally:
        engine.close()


def test_a_server_without_a_display_falls_back_to_headless(tmp_path, monkeypatch):
    class Chromium:
        def __init__(self):
            self.calls = []

        def launch_persistent_context(self, **options):
            self.calls.append(options)
            if not options["headless"]:
                raise RuntimeError("Missing X server or $DISPLAY")
            return _FakeContext()

    chromium = Chromium()
    _fake_playwright(monkeypatch, chromium)
    engine = browser_module.PlaywrightEngine({
        "profile": str(tmp_path / "profile"), "headless": False})
    try:
        state = engine.start()
        assert state["headless"] is True
        assert chromium.calls[0]["headless"] is False
        assert chromium.calls[1]["headless"] is True
    finally:
        engine.close()


def test_a_missing_playwright_build_reports_the_install_command(tmp_path, monkeypatch):
    class Chromium:
        def launch_persistent_context(self, **options):
            raise RuntimeError("Executable doesn't exist at /cache/chromium-1/chrome")

    driver = _fake_playwright(monkeypatch, Chromium())
    engine = browser_module.PlaywrightEngine({
        "profile": str(tmp_path / "profile"), "headless": True})
    with pytest.raises(RuntimeError, match="playwright install chromium"):
        engine.start()
    assert driver.stopped is True


def test_a_missing_build_wins_over_the_last_optional_channel(tmp_path, monkeypatch):
    class Chromium:
        def launch_persistent_context(self, **options):
            if options.get("channel") == "msedge":
                raise RuntimeError("Chromium distribution 'msedge' is not found")
            raise RuntimeError("Executable doesn't exist at /cache/chromium-1/chrome")

    _fake_playwright(monkeypatch, Chromium())
    engine = browser_module.PlaywrightEngine({
        "profile": str(tmp_path / "profile"), "headless": True})
    with pytest.raises(RuntimeError, match="playwright install chromium") as caught:
        engine.start()
    assert "msedge" not in str(caught.value)


def test_launch_attempts_try_a_configured_binary_before_the_bundle():
    attempts = browser_module._launch_attempts(True, "/opt/google-chrome")
    assert attempts[0]["executable_path"] == "/opt/google-chrome"
    assert attempts[1]["channel"] == "chromium"


def test_missing_playwright_reports_the_install_command(tmp_path, monkeypatch):
    monkeypatch.setattr(browser_module, "playwright_available", lambda: False)
    instance = BrowserService(tmp_path)
    try:
        status = instance.status()
        assert status["available"] is False
        assert status["running"] is False
        assert "pip install playwright" in status["reason"]
        with pytest.raises(UnavailableError, match="pip install playwright"):
            instance.start()
    finally:
        instance.close()


def test_the_panel_starts_navigates_and_streams_frames(service):
    assert service.status()["running"] is False
    started = service.start()
    assert started["running"] is True
    assert started["persistent"] is True
    assert started["profile"].endswith("agent-workspace/browser/profile")

    opened = service.navigate("https://example.com/inbox")
    assert opened["url"] == "https://example.com/inbox"
    assert opened["title"] == "Example page"

    data, meta = service.frame()
    assert data == PNG
    assert meta["url"] == "https://example.com/inbox"

    typed = service.input({"kind": "text", "text": "hello "})
    assert typed["running"] is True
    engine = service._engine
    assert ("input", {"kind": "text", "text": "hello "}) in engine.calls
    service.input({"kind": "scroll", "dx": 0, "dy": 240, "x": 12, "y": 34})
    assert ("input", {"kind": "scroll", "dx": 0, "dy": 240, "x": 12,
                      "y": 34}) in engine.calls


def test_the_input_handler_preserves_spaces_and_scroll_points():
    from mariana.studio.api.ide import forward_browser_input
    from mariana.studio.http import Request

    class Panel:
        def __init__(self):
            self.events = []

        def input(self, event):
            self.events.append(event)
            return {"running": True}

    class App:
        browser = Panel()

    app = App()
    typed = json.dumps({"kind": "text", "text": "New York "}).encode()
    forward_browser_input(app, Request("POST", "/api/ide/browser/input", body=typed))
    assert app.browser.events[-1] == {"kind": "text", "text": "New York "}
    scrolled = json.dumps({"kind": "scroll", "dx": 0, "dy": 120,
                           "x": 42.5, "y": 17}).encode()
    forward_browser_input(app, Request("POST", "/api/ide/browser/input", body=scrolled))
    assert app.browser.events[-1] == {"kind": "scroll", "dx": 0, "dy": 120,
                                     "x": 42.5, "y": 17}


def test_dom_eval_context_and_session_dispatch_and_validation(service):
    service.start()
    dom = service.dom({"action": "set_text", "selector": "#greeting",
                       "value": "hello"})
    assert dom["action"] == "set_text" and dom["selector"] == "#greeting"
    evaluated = service.evaluate({"expression": "document.title"})
    assert evaluated["result"] == "Example page"
    context = service.context({"action": "info"})
    assert context["action"] == "info"
    session = service.session({"action": "info"})
    assert session["action"] == "info"
    engine = service._engine
    assert ("dom", "set_text", "#greeting", "hello") in engine.calls
    assert ("evaluate", "document.title") in engine.calls
    assert engine.calls[-2][0] == "context_action" and engine.calls[-2][1] == "info"
    assert engine.calls[-1][0] == "session_action" and engine.calls[-1][1] == "info"

    with pytest.raises(BadRequestError, match="DOM action must be"):
        service.dom({"action": "evaluate", "selector": "#x"})
    with pytest.raises(BadRequestError, match="attribute name"):
        service.dom({"action": "set_attribute", "selector": "#x"})
    with pytest.raises(BadRequestError, match="selector"):
        service.dom({"action": "query"})
    with pytest.raises(BadRequestError, match="expression"):
        service.evaluate({"expression": ""})
    with pytest.raises(BadRequestError, match="Context action"):
        service.context({"action": "teleport"})
    with pytest.raises(BadRequestError, match="headers"):
        service.context({"action": "headers", "headers": ["x"]})
    with pytest.raises(BadRequestError, match="Snapshot names"):
        service.session({"action": "save", "snapshot": "Bad Name"})
    with pytest.raises(BadRequestError, match="cookie name"):
        service.session({"action": "set_cookie"})
    with pytest.raises(BadRequestError, match="url or domain"):
        service.session({"action": "set_cookie", "name": "session"})
    with pytest.raises(BadRequestError, match="snapshot"):
        service.session({"action": "restore"})


def test_panel_urls_reject_scripts_and_embedded_credentials(service):
    with pytest.raises(BadRequestError, match="http"):
        service.navigate("javascript:alert(1)")
    with pytest.raises(BadRequestError, match="username or password"):
        service.navigate("https://user:secret@example.com/")
    with pytest.raises(BadRequestError, match="Enter a URL"):
        service.navigate("")


def test_panel_urls_reject_backslashes_and_delete_characters(service):
    # Chrome treats a backslash as a path separator; an authority such as
    # ``example.com\@127.0.0.1`` would pass a naive host check and then reach
    # localhost.  Reject the ambiguity before Playwright sees it.
    with pytest.raises(BadRequestError, match="backslash"):
        service.navigate("https://example.com\\@127.0.0.1/")
    with pytest.raises(BadRequestError, match="control"):
        service.navigate("https://example.com/\x7f")


def test_custom_headers_reject_request_splitting_characters(service):
    with pytest.raises(BadRequestError, match="header"):
        service.context({"action": "headers",
                         "headers": {"X-Test": "ok\r\nInjected: 1"}})
    with pytest.raises(BadRequestError, match="header"):
        service.context({"action": "headers",
                         "headers": {"Bad\r\nName": "1"}})
    with pytest.raises(BadRequestError, match="managed"):
        service.context({"action": "headers", "headers": {"Host": "internal"}})
    assert browser_module._clean_headers({"X-Test": "ok"}) == {"X-Test": "ok"}


def test_a_private_request_guard_stays_active_after_the_agent_action(tmp_path):
    engine = browser_module.PlaywrightEngine(
        {"profile": str(tmp_path / "profile"), "headless": True})
    engine.running = True

    class Page:
        def is_closed(self):
            return False

        def wait_for_timeout(self, milliseconds):
            pass

    engine._page = Page()

    def private_address(url):
        raise RuntimeError("private address")

    engine._with_guard(private_address, False, lambda: {"ok": True})

    class Route:
        def __init__(self, url):
            self.request = types.SimpleNamespace(url=url)
            self.aborted = False
            self.continued = False

        def abort(self):
            self.aborted = True

        def continue_(self):
            self.continued = True

    late = Route("http://127.0.0.1/admin")
    engine._route(late)
    assert late.aborted is True and late.continued is False

    # A normal address-bar navigation is an explicit opt-in and clears the guard.
    engine._with_guard(None, True, lambda: None)
    allowed = Route("http://127.0.0.1/admin")
    engine._route(allowed)
    assert allowed.continued is True and allowed.aborted is False


def test_actions_and_screenshots_write_only_the_requested_file(service, tmp_path):
    service.start()
    shot = tmp_path / "shot.png"
    result = service.act(
        [{"type": "click", "selector": "#go"}],
        url="https://example.com/",
        screenshot_path=str(shot),
        params={"include_links": False, "include_forms": False},
    )
    assert result["ok"] is True
    assert result["url"] == "https://example.com/"
    assert result["_screenshot_written"] is True
    assert shot.read_bytes() == PNG
    assert result["actions"] == [{"index": 0, "type": "click", "ok": True}]

    capture = tmp_path / "capture.png"
    saved = service.shot(str(capture), actions=[], url="https://example.com/next")
    assert saved["ok"] is True and saved["url"] == "https://example.com/next"
    assert capture.read_bytes() == PNG


def test_browser_abilities_drive_the_shared_page_without_a_url(tmp_path):
    class Panel:
        def __init__(self):
            self.calls = []

        def fetch(self, **kwargs):
            self.calls.append(("fetch", kwargs))
            return {"ok": True, "url": "https://example.com/", "title": "Inbox",
                    "text": "City names", "chars": 10, "truncated": False,
                    "links": [], "forms": []}

        def act(self, actions, **kwargs):
            self.calls.append(("act", actions, kwargs))
            return {"ok": True, "url": "https://example.com/", "title": "Inbox",
                    "text": "More cities", "chars": 11, "truncated": False,
                    "actions": [{"index": 0, "type": "click", "ok": True}],
                    "_screenshot_written": False}

    panel = Panel()
    fetched = execute_ability(
        {"id": "browser", "type": "browser.fetch", "config": {}}, {},
        {"agent": {"id": "ide"}}, tmp_path, os_access=True, browser=panel)
    assert fetched["engine"] == "panel" and fetched["shared"] is True
    assert fetched["text"] == "City names"
    assert panel.calls[0][0] == "fetch"
    assert panel.calls[0][1]["url"] is None

    acted = execute_ability(
        {"id": "act", "type": "browser.act", "config": {}},
        {"actions": [{"type": "click", "selector": "text=Next"}]},
        {"agent": {"id": "ide"}}, tmp_path, os_access=True, browser=panel)
    assert acted["ok"] is True and acted["engine"] == "panel"
    assert panel.calls[1][0] == "act"
    assert panel.calls[1][1][0]["selector"] == "text=Next"

    with pytest.raises(ToolError, match="missing url"):
        execute_ability(
            {"id": "browser", "type": "browser.fetch", "config": {}}, {},
            {"agent": {"id": "ide"}}, tmp_path, os_access=True)


def test_a_closed_panel_engine_is_reaped_by_the_worker(tmp_path):
    instance = BrowserService(
        tmp_path, engine_factory=lambda config: FakeEngine(config))
    try:
        instance.start()
        engine = instance._engine
        engine.running = False
        assert instance.status()["running"] is False
        assert wait_for(lambda: ("close",) in engine.calls)
    finally:
        instance.close()


def test_close_stops_the_browser_and_the_service(tmp_path):
    instance = BrowserService(
        tmp_path, engine_factory=lambda config: FakeEngine(config))
    with pytest.raises(ConflictError, match="not running"):
        instance.frame()
    instance.start()
    assert instance.status()["running"] is True
    instance.close_browser()
    assert instance.status()["running"] is False
    with pytest.raises(ConflictError, match="not running"):
        instance.frame()
    instance.close()
    with pytest.raises(UnavailableError, match="shutting down"):
        instance.start()


def test_the_ide_does_not_require_a_url_for_panel_browser_tools(tmp_path):
    from mariana.studio.ide import IdeService

    class Gateway:
        def catalog(self, force=False):
            return []

    class Panel:
        def status(self):
            return {"available": True, "running": True, "url": "https://example.com/",
                    "title": "Inbox", "agent_control": True}

        def fetch(self, **kwargs):
            return {"ok": True, "url": "https://example.com/", "title": "Inbox",
                    "text": "City names", "chars": 10, "truncated": False,
                    "links": [], "forms": []}

    instance = IdeService(tmp_path, Gateway(), skills_roots=[],
                          settings=lambda: {"allow_os_access": True},
                          browser=Panel())
    try:
        workspace = instance.create_workspace("demo", template="python")
        tools = instance._tools_for_mode("auto", workspace["id"])
        definition = next(tool for tool in tools if tool["type"] == "browser.fetch")
        observation, ok, _, _ = instance._execute_defined_tool(
            type("Run", (), {"id": "ide-run", "cancelled": threading.Event()})(),
            workspace["id"], {"id": "ide-session", "changes": {}}, definition,
            "browser.fetch", {})
        assert ok is True
        assert observation["engine"] == "panel"
        assert observation["url"] == "https://example.com/"
        overview = instance.overview()
        assert overview["features"]["authenticated_browser"] is True
        assert overview["browser"]["running"] is True
        sections = instance._system_sections(
            workspace["id"], "auto", tools, instance.workspace_path(workspace["id"]),
            None)
        prompt = "\n".join(section["text"] for section in sections)
        assert "Shared browser panel" in prompt
        assert "https://example.com/" in prompt
        assert "set_cookie" in prompt and "cookie path" in prompt
    finally:
        instance.close()


def test_the_integer_bound_helper_defaults_then_clamps():
    assert browser_module._bounded_int(None, 7, 0, 10) == 7
    assert browser_module._bounded_int("bad", 7, 0, 10) == 7
    assert browser_module._bounded_int(-3, 7, 0, 10) == 0
    assert browser_module._bounded_int(99, 7, 0, 10) == 10
    assert browser_module._bounded_int(5, 7, 0, 10) == 5


def test_context_tabs_viewport_and_cookie_expiry_use_the_documented_bounds(service):
    service.start()
    engine = service._engine

    service.context({"action": "switch", "index": 3})
    assert engine.last_context["index"] == 3
    service.context({"action": "switch", "index": -4})
    assert engine.last_context["index"] == 0
    service.context({"action": "switch", "index": 999})
    assert engine.last_context["index"] == 19

    service.context({"action": "viewport", "width": 1024, "height": 600})
    assert engine.last_context["width"] == 1024
    assert engine.last_context["height"] == 600
    service.context({"action": "viewport", "width": 99_999, "height": 1})
    assert engine.last_context["width"] == 3840
    assert engine.last_context["height"] == 200
    service.context({"action": "viewport"})
    assert engine.last_context["width"] == 1280
    assert engine.last_context["height"] == 800

    service.session({"action": "set_cookie", "name": "sid", "value": "v",
                     "url": "https://example.com/"})
    assert engine.last_session["expires"] == -1
    service.session({"action": "set_cookie", "name": "sid", "value": "v",
                     "url": "https://example.com/", "expires": 1_700_000_000})
    assert engine.last_session["expires"] == 1_700_000_000


def test_boolean_parameters_accept_json_and_text_forms(service):
    service.start()
    engine = service._engine

    service.context({"action": "offline", "offline": "false"})
    assert engine.last_context["offline"] is False
    service.context({"action": "offline", "offline": "true"})
    assert engine.last_context["offline"] is True
    service.dom({"action": "query", "selector": "#x", "all": "false"})
    assert engine.last_dom["all_matches"] is False
    service.session({"action": "set_cookie", "name": "n", "value": "v",
                     "url": "https://example.com/", "http_only": "yes",
                     "secure": "off"})
    assert engine.last_session["http_only"] is True
    assert engine.last_session["secure"] is False


def test_dom_and_eval_limits_use_defaults_and_clamp_bad_values(service):
    service.start()
    engine = service._engine

    service.dom({"action": "query", "selector": "#x"})
    assert engine.last_dom["max_chars"] == 20_000
    assert engine.last_dom["timeout_ms"] == 30_000
    service.dom({"action": "query", "selector": "#x", "max_chars": 1, "timeout": 1})
    assert engine.last_dom["max_chars"] == 500
    assert engine.last_dom["timeout_ms"] == 5_000

    service.evaluate({"expression": "1"})
    assert engine.last_evaluate["max_chars"] == 20_000
    assert engine.last_evaluate["timeout_ms"] == 30_000
    service.evaluate({"expression": "1", "max_chars": 10**9, "timeout": 999})
    assert engine.last_evaluate["max_chars"] == 200_000
    assert engine.last_evaluate["timeout_ms"] == 120_000


def test_page_commands_invalidate_the_cached_frame(service):
    service.start()
    service.frame()
    assert service._frame_at > 0
    service.context({"action": "info"})
    assert service._frame_at == 0.0


def test_panel_urls_accept_blank_and_reject_bad_ports(service):
    assert service.navigate("about:blank")["url"] == "about:blank"
    assert service.navigate("ABOUT:BLANK")["url"] == "about:blank"
    assert service.navigate("http://[::1]:8765/health")["url"] == "http://[::1]:8765/health"
    with pytest.raises(BadRequestError, match="port"):
        service.navigate("https://about:blank")
    with pytest.raises(BadRequestError, match="port"):
        service.navigate("https://example.com:notaport/")
    with pytest.raises(BadRequestError, match="spaces"):
        service.navigate("https://example.com/a b")
    with pytest.raises(BadRequestError, match="http"):
        service.navigate("mailto:user@example.com")


def test_overlong_urls_are_rejected_instead_of_truncated(service):
    with pytest.raises(BadRequestError, match="2048"):
        service.navigate("https://example.com/" + "a" * 3_000)


def test_perform_reports_an_unknown_action(tmp_path):
    class Page:
        def is_closed(self):
            return False

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._page = Page()
    outcome = engine.perform([{"type": "teleport"}])
    assert outcome == [{"index": 0, "type": "teleport", "ok": False,
                        "error": "Unknown browser action 'teleport'"}]
    assert engine.perform([{}])[0]["ok"] is False


def test_dom_marks_matches_truncated_when_the_limit_is_reached(tmp_path):
    class Handle:
        def evaluate(self, expression, *args):
            return [] if "attributes" in expression else "div"

        def get_attribute(self, name):
            return ""

        def inner_text(self, timeout=None):
            return "text"

        def inner_html(self, timeout=None):
            return "<b>text</b>"

        def bounding_box(self, timeout=None):
            return {"x": 0, "y": 0, "width": 1, "height": 1}

    class Locator:
        def __init__(self):
            self.first = self

        def wait_for(self, **kwargs):
            return None

        def count(self):
            return 150

        def all(self):
            return [Handle() for _ in range(100)]

    class Page:
        url = "https://example.com/"

        def is_closed(self):
            return False

        def locator(self, selector):
            return Locator()

        def title(self):
            return "Example"

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._page = Page()
    result = engine.dom("query", "#item", all_matches=True)
    assert result["count"] == 100
    assert result["total"] == 150
    assert result["truncated"] is True


def test_clear_site_data_survives_an_opaque_origin(tmp_path):
    class Context:
        def __init__(self):
            self.cookies_cleared = False

        def cookies(self):
            return []

        def clear_cookies(self):
            self.cookies_cleared = True

    class Page:
        url = "about:blank"

        def is_closed(self):
            return False

        def evaluate(self, expression, *args):
            raise RuntimeError("Access is denied for this document.")

        def title(self):
            return ""

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._context = Context()
    engine._page = Page()
    info = engine.session_action("info")
    assert info["storage"] == {"kind": "local", "count": 0, "truncated": False}
    cleared = engine.session_action("clear")
    assert cleared["cleared"] is True
    assert engine._context.cookies_cleared is True


def test_restore_keeps_the_active_tab_when_applying_other_origins(tmp_path):
    pages = []

    class Page:
        def __init__(self, url):
            self.url = url
            self.closed = False
            self.front = False

        def is_closed(self):
            return self.closed

        def close(self):
            self.closed = True

        def goto(self, url, **kwargs):
            self.url = url

        def evaluate(self, expression, *args):
            return None

        def bring_to_front(self):
            self.front = True

        def title(self):
            return ""

    active = Page("https://active.test/")
    pages.append(active)
    holder = {}

    class Context:
        def cookies(self):
            return []

        def clear_cookies(self):
            return None

        def add_cookies(self, cookies):
            return None

        @property
        def pages(self):
            return list(pages)

        def new_page(self):
            page = Page("about:blank")
            pages.append(page)
            # The real context emits "page", so the engine adopts the new tab.
            holder["engine"]._page = page
            return page

    engine = browser_module.PlaywrightEngine({
        "profile": str(tmp_path / "profile"),
        "sessions": str(tmp_path / "sessions"),
    })
    engine.sessions.mkdir(parents=True, exist_ok=True)
    (engine.sessions / "work.json").write_text(json.dumps({
        "version": 1,
        "cookies": [],
        "origins": [{"origin": "https://other.test/",
                     "localStorage": [{"name": "token", "value": "x"}]}],
    }), encoding="utf-8")
    engine._context = Context()
    engine._page = active
    holder["engine"] = engine
    result = engine.session_action("restore", snapshot="work")
    assert result["warnings"] == []
    assert engine._page is active
    assert active.front is True


def test_cookie_actions_accept_browser_style_arguments(service):
    service.start()
    engine = service._engine
    service.session({"action": "cookies", "kind": "cookie", "url": "https://x.com"})
    assert engine.calls[-1][0] == "session_action"
    assert engine.calls[-1][1] == "cookies"
    service.session({"action": "set_cookie", "name": "auth_token", "value": "v",
                     "domain": ".x.com", "path": "/", "same_site": "no_restriction"})
    assert engine.last_session["same_site"] == "None"
    assert engine.last_session["path"] == "/"
    service.session({"action": "set_cookie", "name": "ct0", "value": "v",
                     "url": "https://x.com", "same_site": "lax"})
    assert engine.last_session["same_site"] == "Lax"
    with pytest.raises(BadRequestError, match="kind must be local or session"):
        service.session({"action": "set_storage", "kind": "cookie", "key": "k",
                         "value": "v"})


def test_actions_pick_visible_match_and_fail_fast_on_inert_fields(tmp_path):
    class Target:
        def __init__(self, page, index):
            self.page = page
            self.index = index

        def click(self, timeout=None):
            self.page.clicked.append((self.index, timeout))

        def fill(self, value, timeout=None):
            self.page.filled.append((self.index, value, timeout))

    class Locator:
        def __init__(self, page, selector):
            self.page = page
            self.selector = selector
            self.first = self

        def count(self):
            return len(self.page.states)

        def evaluate_all(self, script):
            return self.page.states

        def wait_for(self, **kwargs):
            self.page.waited.append(kwargs)
            raise RuntimeError("Timeout 90000ms exceeded\nCall log:\n  - waiting")

        def nth(self, index):
            return Target(self.page, index)

    class Page:
        url = "https://x.com/"

        def __init__(self):
            self.states = []
            self.clicked = []
            self.filled = []
            self.waited = []

        def is_closed(self):
            return False

        def locator(self, selector):
            return Locator(self, selector)

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    page = Page()
    engine._page = page
    page.states = [
        {"index": 0, "visible": False, "enabled": True, "inert": False, "readOnly": False},
        {"index": 1, "visible": True, "enabled": True, "inert": False, "readOnly": False},
    ]
    outcome = engine.perform([{"type": "click", "selector": "button[type=submit]"}],
                             timeout_ms=60_000)
    assert outcome == [{"index": 0, "type": "click", "ok": True}]
    assert page.clicked == [(1, 6000)]

    page.states = [{"index": 0, "visible": True, "enabled": True, "inert": True,
                    "readOnly": False}]
    outcome = engine.perform([{"type": "fill", "selector": "[name=password]",
                               "value": "secret"}], timeout_ms=90_000)
    assert outcome[0]["ok"] is False
    assert "inert" in outcome[0]["error"]
    assert "Call log" not in outcome[0]["error"]
    assert page.filled == []

    page.states = []
    outcome = engine.perform([{"type": "click", "selector": "button"}], timeout_ms=90_000)
    assert outcome[0]["ok"] is False
    assert "No element matches 'button' within 6.0s" in outcome[0]["error"]
    assert "Call log" not in outcome[0]["error"]
    assert page.waited == [{"state": "attached", "timeout": 6000}]


def test_snapshot_reads_links_and_forms_in_single_page_passes(tmp_path):
    calls = []

    class Page:
        url = "https://example.com/"

        def is_closed(self):
            return False

        def title(self):
            return "Example"

        def inner_text(self, selector):
            return "Hello\n\n  World "

        def evaluate(self, expression, *args):
            calls.append(expression)
            if "querySelectorAll('a[href]')" in expression:
                return [{"text": "Next", "href": "/next", "selector": 'text="Next"'}]
            if "querySelectorAll('input, textarea, select, button')" in expression:
                return [{"tag": "input", "type": "text", "name": "q",
                         "placeholder": "", "label": "", "selector": '[name="q"]'}]
            return None

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._page = Page()
    result = engine.snapshot({"include_links": True, "include_forms": True})
    assert result["text"] == "Hello\nWorld"
    assert result["links"] == [{"text": "Next", "href": "/next", "selector": 'text="Next"'}]
    assert result["forms"] == [{"tag": "input", "type": "text", "name": "q",
                                "placeholder": "", "label": "", "selector": '[name="q"]'}]
    assert len(calls) == 2


def test_a_timed_out_command_is_not_executed_and_busy_frames_use_cache(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    class SlowEngine(FakeEngine):
        def evaluate(self, expression, **kwargs):
            if expression == "block":
                entered.set()
                release.wait(5)
            return super().evaluate(expression, **kwargs)

    service = BrowserService(tmp_path, engine_factory=lambda config: SlowEngine(config))
    try:
        service.start()
        engine = service._engine
        data, _meta = service.frame()
        assert data == PNG
        with service._lock:
            service._frame_at = 0.0
        worker = threading.Thread(
            target=lambda: service._submit("evaluate", timeout=5, expression="block"))
        worker.start()
        assert entered.wait(2)
        started = time.monotonic()
        cached, meta = service.frame()
        assert cached == PNG and meta
        assert time.monotonic() - started < 0.5
        with pytest.raises(UnavailableError, match="did not answer in time"):
            service._submit("evaluate", timeout=0.05, expression="dropped")
        release.set()
        worker.join(5)
        service._submit("evaluate", timeout=5, expression="sentinel")
        assert ("evaluate", "sentinel") in engine.calls
        assert ("evaluate", "dropped") not in engine.calls
    finally:
        release.set()
        service.close()


def test_navigation_settle_never_stalls_on_network_idle():
    calls = []

    class Page:
        def wait_for_load_state(self, state, timeout=None):
            calls.append(("state", state, timeout))

        def wait_for_timeout(self, milliseconds):
            calls.append(("wait", milliseconds))

    browser_module.PlaywrightEngine._settle(Page(), 30_000)
    assert calls == [("state", "networkidle", 900), ("wait", 120)]


def test_control_selector_quotes_exact_button_labels():
    class Control:
        def get_attribute(self, name):
            return ""

    assert browser_module._control_selector(Control(), "Continue") == 'text="Continue"'


def test_user_input_invalidates_the_cached_frame(service):
    service.start()
    service.frame()
    assert service._frame_at > 0
    service.input({"kind": "click", "x": 10, "y": 20})
    assert service._frame_at == 0.0


def test_second_click_carries_click_count_to_the_engine(service):
    service.start()
    service.input({"kind": "click", "x": 10, "y": 20, "click_count": 2})
    engine = service._engine
    assert ("input", {"kind": "click", "x": 10, "y": 20,
                      "click_count": 2}) in engine.calls


def test_the_input_handler_accepts_a_second_click_count():
    from mariana.studio.api.ide import forward_browser_input
    from mariana.studio.http import Request

    class Panel:
        def __init__(self):
            self.events = []

        def input(self, event):
            self.events.append(event)
            return {"running": True}

    class App:
        browser = Panel()

    app = App()
    body = json.dumps({"kind": "click", "x": 1.5, "y": 2, "click_count": 2}).encode()
    forward_browser_input(app, Request("POST", "/api/ide/browser/input", body=body))
    assert app.browser.events[-1] == {"kind": "click", "x": 1.5, "y": 2,
                                     "click_count": 2}
    bad = json.dumps({"kind": "click", "x": 1, "y": 2, "click_count": 9}).encode()
    with pytest.raises(BadRequestError, match="click_count"):
        forward_browser_input(app, Request("POST", "/api/ide/browser/input", body=bad))


def test_a_second_click_uses_click_count_two(tmp_path):
    class Mouse:
        def __init__(self):
            self.calls = []

        def click(self, *args, **kwargs):
            self.calls.append(("click", args, kwargs))

        def move(self, *args, **kwargs):
            self.calls.append(("move", args, kwargs))

        def down(self, **kwargs):
            self.calls.append(("down", (), kwargs))

        def up(self, **kwargs):
            self.calls.append(("up", (), kwargs))

        def dblclick(self, *args, **kwargs):
            self.calls.append(("dblclick", args, kwargs))

    class Page:
        url = "https://example.com/"

        def __init__(self):
            self.mouse = Mouse()

        def is_closed(self):
            return False

        def title(self):
            return "Example"

    page = Page()
    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._page = page
    engine.input({"kind": "click", "x": 10, "y": 20, "click_count": 2})
    assert [call[0] for call in page.mouse.calls] == ["move", "down", "up"]
    assert page.mouse.calls[1][2]["click_count"] == 2
    assert page.mouse.calls[2][2]["click_count"] == 2


def test_live_frames_use_cdp_screencast_instead_of_screenshots(tmp_path):
    first = b"\xff\xd8first"
    second = b"\xff\xd8second"

    class CDP:
        def __init__(self):
            self.sent = []
            self.handlers = {}
            self.detached = False

        def on(self, event, handler):
            self.handlers[event] = handler

        def send(self, method, params=None):
            self.sent.append((method, params))

        def detach(self):
            self.detached = True

    class Context:
        def __init__(self, cdp):
            self.cdp = cdp

        def new_cdp_session(self, page):
            return self.cdp

    class Page:
        url = "https://example.com/"

        def __init__(self, cdp):
            self.cdp = cdp
            self.closed = False
            self.screenshots = 0
            self.waits = []

        def is_closed(self):
            return self.closed

        def title(self):
            return "Example"

        def screenshot(self, **options):
            self.screenshots += 1
            return b"shot"

        def wait_for_timeout(self, milliseconds):
            self.waits.append(milliseconds)
            handler = self.cdp.handlers.get("Page.screencastFrame")
            if handler is not None:
                handler({"data": base64.b64encode(first).decode(),
                         "sessionId": 1})

    cdp = CDP()
    page = Page(cdp)
    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._context = Context(cdp)
    engine._page = page
    engine.running = True
    try:
        data, meta = engine.frame()
        assert data == first
        assert meta["url"] == "https://example.com/"
        assert page.screenshots == 0
        assert page.waits == [browser_module.SCREENCAST_PUMP_MS]
        start = next(params for method, params in cdp.sent
                     if method == "Page.startScreencast")
        assert start["format"] == "jpeg" and start["quality"] == 62
        assert start["maxWidth"] == 1280 and start["maxHeight"] == 800
        assert ("Page.screencastFrameAck", {"sessionId": 1}) in cdp.sent

        handler = cdp.handlers["Page.screencastFrame"]
        handler({"data": base64.b64encode(second).decode(), "sessionId": 2})
        data, _meta = engine.frame()
        assert data == second
        assert page.screenshots == 0
        assert ("Page.screencastFrameAck", {"sessionId": 2}) in cdp.sent

        assert engine.needs_pump() is True
        engine.pump()
        assert page.waits == [browser_module.SCREENCAST_PUMP_MS] * 2
        engine._screencast_activity -= browser_module.SCREENCAST_IDLE_SECONDS + 1
        engine.pump()
        assert engine.needs_pump() is False
        assert cdp.detached is True
        assert ("Page.stopScreencast", None) in cdp.sent
    finally:
        engine.close()


def test_frames_fall_back_to_a_screenshot_without_cdp(tmp_path):
    class Context:
        pages = []

    class Page:
        url = "https://example.com/"

        def __init__(self):
            self.screenshots = []

        def is_closed(self):
            return False

        def title(self):
            return "Example"

        def screenshot(self, **options):
            self.screenshots.append(options)
            return b"fallback-jpeg"

    page = Page()
    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._context = Context()
    engine._page = page
    data, meta = engine.frame()
    assert data == b"fallback-jpeg"
    assert len(page.screenshots) == 1
    assert meta["url"] == "https://example.com/"


def test_network_and_console_logs_redact_headers_and_filter(tmp_path):
    class Request:
        def __init__(self, url, method="GET", headers=None, resource_type="document"):
            self.url = url
            self.method = method
            self.headers = headers or {}
            self.resource_type = resource_type

    class Response:
        def __init__(self, request, status=200, headers=None):
            self.request = request
            self.status = status
            self.headers = headers or {}
            self.url = request.url

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    request = Request("https://example.com/api", "POST",
                      {"Authorization": "Bearer secret", "Cookie": "sid=1",
                       "X-Test": "yes"}, "fetch")
    engine._on_request(request)
    engine._on_response(Response(request, 201, {
        "Content-Type": "application/json", "Set-Cookie": "sid=1", "X-Reply": "ok"}))
    failed = Request("https://example.com/pixel", "GET", {}, "image")
    engine._on_request(failed)
    engine._on_request_failed(failed)
    engine._on_console(types.SimpleNamespace(
        type="error", text="boom",
        location={"url": "https://example.com/", "lineNumber": 3, "columnNumber": 1}))
    engine._on_page_error(RuntimeError("broken"))

    network = engine.network_log({"limit": 10})
    assert [item["url"] for item in network["entries"]] == [
        "https://example.com/api", "https://example.com/pixel"]
    first = network["entries"][0]
    assert first["status"] == 201 and first["ok"] is True
    assert first["headers"]["Authorization"] == "[redacted]"
    assert first["headers"]["Cookie"] == "[redacted]"
    assert first["headers"]["X-Test"] == "yes"
    assert first["response_headers"]["Set-Cookie"] == "[redacted]"
    assert first["response_headers"]["X-Reply"] == "ok"
    assert first["content_type"] == "application/json"
    assert "started" not in first and first["ts"] > 0
    second = network["entries"][1]
    assert second["ok"] is False and second["failure"]
    assert engine.network_log({"status": "2xx"})["total"] == 1
    assert engine.network_log({"status": "error"})["total"] == 1
    assert engine.network_log({"method": "POST", "type": "fetch"})["total"] == 1

    console = engine.console_log({"type": "error"})
    assert console["messages"][0]["text"] == "boom"
    assert console["errors"][0]["message"] == "broken"
    assert engine.console_log({"query": "boom"})["count"] == 1
    engine.close()


def test_request_rules_mock_and_block_before_the_guard(tmp_path):
    class Route:
        def __init__(self, url):
            self.request = types.SimpleNamespace(url=url)
            self.calls = []

        def continue_(self):
            self.calls.append(("continue",))

        def abort(self):
            self.calls.append(("abort",))

        def fulfill(self, status=200, headers=None, body=None):
            self.calls.append(("fulfill", status, headers, body))

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._rules = [
        {"id": 1, "kind": "mock", "pattern": "*/api/*", "status": 201,
         "headers": {"X-A": "1"}, "content_type": "application/json",
         "body": '{"ok":true}', "delay_ms": 0},
        {"id": 2, "kind": "block", "pattern": "*telemetry*"},
    ]
    mocked = Route("https://example.com/api/data")
    engine._route(mocked)
    assert mocked.calls == [("fulfill", 201,
                             {"X-A": "1", "Content-Type": "application/json"},
                             '{"ok":true}')]
    blocked = Route("https://example.com/telemetry.js")
    engine._route(blocked)
    assert blocked.calls == [("abort",)]
    normal = Route("https://example.com/page")
    engine._route(normal)
    assert normal.calls == [("continue",)]

    engine._rules = []
    engine._guard = lambda url: (_ for _ in ()).throw(RuntimeError("private"))
    engine._allow_private = False
    guarded = Route("http://127.0.0.1/secret")
    engine._route(guarded)
    assert guarded.calls == [("abort",)]
    engine.close()


def test_extended_context_actions_validate_and_forward(service):
    service.start()
    engine = service._engine
    service.context({"action": "network", "url": "example", "status": "2xx",
                     "method": "GET", "type": "fetch", "limit": 5})
    assert engine.last_context["params"] == {
        "url": "example", "method": "GET", "type": "fetch",
        "status": "2xx", "query": "", "limit": 5}
    service.context({"action": "route", "kind": "mock", "pattern": "*/api/*",
                     "status": 201, "body": "ok", "content_type": "text/plain",
                     "headers": {"X-A": "1"}, "delay_ms": 10})
    params = engine.last_context["params"]
    assert params["kind"] == "mock" and params["pattern"] == "*/api/*"
    assert params["status"] == 201 and params["headers"] == {"X-A": "1"}
    assert params["delay_ms"] == 10
    service.context({"action": "geolocation", "latitude": 51.5,
                     "longitude": -0.12, "accuracy": 8})
    assert engine.last_context["params"] == {
        "latitude": 51.5, "longitude": -0.12, "accuracy": 8.0}
    service.context({"action": "permissions", "permission": "geolocation",
                     "origin": "https://example.com"})
    assert engine.last_context["params"] == {
        "permissions": ["geolocation"], "origin": "https://example.com"}
    service.context({"action": "timezone", "timezone": "Asia/Tokyo"})
    assert engine.last_context["params"] == {"timezone": "Asia/Tokyo"}
    service.context({"action": "dialog", "accept": "yes", "prompt_text": "ok"})
    assert engine.last_context["params"] == {"accept": True, "prompt_text": "ok"}
    with pytest.raises(BadRequestError, match="Unknown browser permission"):
        service.context({"action": "permissions", "permission": "teleport"})
    with pytest.raises(BadRequestError, match="both latitude and longitude"):
        service.context({"action": "geolocation", "latitude": 1})
    with pytest.raises(BadRequestError, match="IANA"):
        service.context({"action": "timezone", "timezone": "bad time"})
    with pytest.raises(BadRequestError, match="route kind"):
        service.context({"action": "route", "kind": "teleport", "pattern": "x"})
    with pytest.raises(BadRequestError, match="route needs"):
        service.context({"action": "route", "kind": "mock"})


def test_dom_and_eval_forward_extended_options(service):
    service.start()
    engine = service._engine
    service.dom({"action": "wait_for", "selector": "#x", "state": "hidden"})
    assert engine.last_dom["state"] == "hidden"
    service.dom({"action": "computed", "selector": "#x", "value": "color,width"})
    assert engine.last_dom["value"] == "color,width"
    service.evaluate({"expression": "(x) => x", "arg": {"a": 1}})
    assert engine.last_evaluate["arg"] == {"a": 1}
    with pytest.raises(BadRequestError, match="press needs a key"):
        service.dom({"action": "press", "selector": "#x"})


def test_snapshot_can_include_page_info_and_logs(tmp_path):
    class Page:
        url = "https://example.com/"

        def is_closed(self):
            return False

        def title(self):
            return "Example"

        def inner_text(self, selector):
            return "Hello"

        def evaluate(self, expression, *args):
            if "querySelectorAll('h1,h2" in expression:
                return {"lang": "en", "headings": [{"level": 1, "text": "Hello"}],
                        "meta": {"description": "d"}, "selection": "", "active": None,
                        "scroll": {"x": 0, "y": 0}, "viewport": {"width": 1280,
                                                                    "height": 800}}
            return []

    engine = browser_module.PlaywrightEngine({"profile": str(tmp_path / "profile")})
    engine._page = Page()
    engine._on_console(types.SimpleNamespace(
        type="log", text="ready", location={"url": "https://example.com/",
                                           "lineNumber": 1, "columnNumber": 1}))
    result = engine.snapshot({"include_links": False, "include_forms": False,
                              "include_headings": True, "include_meta": True,
                              "include_selection": True, "include_console": True,
                              "include_errors": True, "include_network": True})
    assert result["headings"] == [{"level": 1, "text": "Hello"}]
    assert result["meta"] == {"description": "d"} and result["lang"] == "en"
    assert result["viewport"]["width"] == 1280
    assert result["console"][0]["text"] == "ready"
    assert result["page_errors"] == []
    assert result["network"] == []
    engine.close()


def test_the_worker_pumps_screencast_frames_while_idle(tmp_path):
    class PumpingEngine(FakeEngine):
        def __init__(self, config):
            super().__init__(config)
            self.pumps = 0

        def needs_pump(self):
            return self.pumps < 2

        def pump(self):
            self.pumps += 1

    service = BrowserService(
        tmp_path, engine_factory=lambda config: PumpingEngine(config))
    try:
        service.start()
        assert wait_for(lambda: service._engine.pumps == 2, timeout=2)
        assert service.evaluate({"expression": "1"})["ok"] is True
    finally:
        service.close()
