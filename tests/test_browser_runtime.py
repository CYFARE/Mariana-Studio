"""Headless Chromium discovery and launch policy shared by the panel and abilities."""

from __future__ import annotations

import sys
import types

from mariana import browser_runtime


def test_a_system_browser_is_found_by_name_or_the_environment_override(monkeypatch):
    monkeypatch.delenv("MARIANA_BROWSER_BIN", raising=False)
    monkeypatch.setattr(browser_runtime.shutil, "which",
                        lambda name: "/opt/chromium" if name == "chromium" else None)
    assert browser_runtime.system_chromium() == "/opt/chromium"
    monkeypatch.setenv("MARIANA_BROWSER_BIN", "/custom/chrome")
    assert browser_runtime.system_chromium() == "/custom/chrome"


def test_platform_browser_paths_cover_windows_installs(monkeypatch, tmp_path):
    monkeypatch.delenv("MARIANA_BROWSER_BIN", raising=False)
    monkeypatch.setattr(browser_runtime.shutil, "which", lambda name: None)
    chrome = tmp_path / "Google" / "Chrome" / "Application" / "chrome.exe"
    chrome.parent.mkdir(parents=True)
    chrome.write_text("", encoding="utf-8")
    monkeypatch.setattr(browser_runtime, "_platform_chrome_paths", lambda: (str(chrome),))
    assert browser_runtime.system_chromium() == str(chrome)


def test_browser_present_requires_the_matching_installation_complete_marker(tmp_path):
    root = tmp_path / "cache"
    marker = root / "chromium-999" / "INSTALLATION_COMPLETE"
    marker.parent.mkdir(parents=True)
    marker.write_text("", encoding="utf-8")
    assert browser_runtime.browser_present([root], ["chromium-999"]) is True
    assert browser_runtime.browser_present([root], ["chromium-1000"]) is False


def test_cache_roots_include_the_configured_path_and_the_user_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "custom"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    roots = browser_runtime.cache_roots()
    assert roots[0] == tmp_path / "custom"
    assert tmp_path / "home" / ".cache" / "ms-playwright" in roots


def test_cache_roots_survive_a_container_without_a_home(monkeypatch):
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(browser_runtime, "_home_directory", lambda: None)
    assert browser_runtime.cache_roots() == []


def test_an_embedded_cache_layout_is_probed_instead_of_the_user_cache(monkeypatch, tmp_path):
    package = tmp_path / "playwright"
    package.mkdir()
    module = types.ModuleType("playwright")
    module.__file__ = str(package / "__init__.py")
    monkeypatch.setitem(sys.modules, "playwright", module)
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    roots = browser_runtime.cache_roots()
    assert roots[0] == package / "driver" / "package" / ".local-browsers"


def test_headless_attempts_prefer_the_full_build_then_the_shell_then_channels():
    attempts = browser_runtime.headless_attempts()
    assert attempts[0]["channel"] == "chromium"
    assert attempts[0]["headless"] is True
    assert "channel" not in attempts[1] and attempts[1]["headless"] is True
    channels = [item.get("channel") for item in attempts]
    assert channels[2:] == ["chrome", "msedge"]
    for item in attempts:
        assert "--disable-dev-shm-usage" in item["args"]


def test_a_resolved_system_binary_is_tried_before_bundled_builds():
    attempts = browser_runtime.headless_attempts("/usr/bin/google-chrome")
    assert attempts[0]["executable_path"] == "/usr/bin/google-chrome"
    assert "channel" not in attempts[0]
    assert attempts[1]["channel"] == "chromium"
    # Guesswork channels are unnecessary once the caller named a binary.
    assert all(item.get("channel") not in {"chrome", "msedge"} for item in attempts)


def test_launch_options_never_combine_an_executable_and_a_channel():
    options = browser_runtime.launch_options(
        True, executable="/chrome", channel="chromium", extra_args=("--x",))
    assert options == {"headless": True,
                       "args": ["--disable-dev-shm-usage", "--x"],
                       "executable_path": "/chrome"}
    options = browser_runtime.launch_options(False, channel="chromium")
    assert options == {"headless": False, "args": ["--disable-dev-shm-usage"],
                       "channel": "chromium"}


def test_launch_hint_names_the_install_command_for_a_missing_build():
    hint = browser_runtime.launch_hint(
        "BrowserType.launch: Executable doesn't exist at /home/me/.cache/chromium-1")
    assert "playwright install chromium" in hint


def test_launch_hint_names_install_deps_for_missing_system_libraries():
    hint = browser_runtime.launch_hint(
        "Host system is missing dependencies to run browsers. playwright install-deps")
    assert "install-deps chromium" in hint


def test_launch_hint_keeps_an_unknown_error_bounded():
    hint = browser_runtime.launch_hint("boom " + "x" * 5_000)
    assert hint.startswith("boom")
    assert len(hint) <= browser_runtime.MAX_DETAIL_CHARS


def test_launch_failure_prefers_the_missing_build_over_an_absent_channel():
    message = browser_runtime.launch_failure([
        RuntimeError("Executable doesn't exist at /cache/chromium-1/chrome"),
        RuntimeError("Chromium distribution 'chrome' is not found"),
        RuntimeError("Chromium distribution 'msedge' is not found"),
    ])
    assert "playwright install chromium" in message
    assert "msedge" not in message


def test_launch_failure_falls_back_to_the_first_candidate_and_an_empty_list():
    assert browser_runtime.launch_failure(
        [RuntimeError("first failure"), RuntimeError("last failure")]
    ) == "first failure"
    assert browser_runtime.launch_failure([]) == "Playwright launched no browser"


def test_a_chrome_user_agent_drops_the_headless_marker(monkeypatch):
    monkeypatch.setattr(browser_runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(browser_runtime.platform, "machine", lambda: "x86_64")
    ua = browser_runtime.chrome_user_agent("159.0.8154.6")
    assert ua == (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/159.0.8154.6 Safari/537.36")
    assert "HeadlessChrome" not in ua
    assert browser_runtime.chrome_user_agent("") == ""


def test_the_browser_version_is_read_from_the_binary_once(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(
            stdout="Google Chrome for Testing 159.0.8154.6\n", stderr="")

    monkeypatch.setattr(browser_runtime.subprocess, "run", fake_run)
    binary = str(tmp_path / "chrome")
    assert browser_runtime.binary_version(binary) == "159.0.8154.6"
    assert browser_runtime.binary_version(binary) == "159.0.8154.6"
    assert calls == [[binary, "--version"]]


def test_an_unreadable_binary_has_no_user_agent(tmp_path, monkeypatch):
    def unavailable(command, **kwargs):
        raise OSError("not executable")

    monkeypatch.setattr(browser_runtime.subprocess, "run", unavailable)
    assert browser_runtime.binary_version(str(tmp_path / "missing")) == ""
    assert browser_runtime.chrome_user_agent("") == ""
