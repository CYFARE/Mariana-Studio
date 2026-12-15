"""Headless Chromium launch policy shared by the IDE panel and agent abilities.

The browser panel keeps a persistent Playwright context and the browser
abilities use throwaway contexts, but both need the same answers: which system
browser exists, which cache folders prove a Playwright install is complete, how
to launch headless in a container, and how a failed launch should read.

Playwright is imported lazily so this module stays importable when the optional
dependency is missing.  Nothing here touches ``studio`` or ``agents``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

# Docker gives a container a 64 MB /dev/shm by default, which crashes Chromium
# during a large render.  The flag is safe on machines where the limit is high.
HEADLESS_ARGS = ("--disable-dev-shm-usage",)
# The panel also masks the one automation flag that every page can read.
PANEL_ARGS = ("--disable-blink-features=AutomationControlled",)
MAX_DETAIL_CHARS = 600
_VERSION_TIMEOUT = 5.0
_CHROME_VERSION = re.compile(r"(\d+\.\d+\.\d+\.\d+)")
# Probing a binary costs a process start, so remember one answer per path.
_VERSIONS: dict[str, str] = {}
_CHROME_NAMES = (
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
    "microsoft-edge", "microsoft-edge-stable", "chrome", "msedge",
)
_CHROME_PATHS = (
    "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium",
    "/usr/bin/chromium-browser", "/snap/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)


def _platform_chrome_paths() -> tuple[str, ...]:
    """The usual Chrome and Edge locations on Windows."""
    if os.name != "nt":
        return ()
    roots = [os.environ.get(name, "") for name in
             ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
    paths = []
    for root in roots:
        if not root:
            continue
        paths.extend((
            str(Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe"),
            str(Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
        ))
    return tuple(paths)


def system_chromium() -> str:
    """An installed Chrome/Chromium/Edge binary, or the environment override."""
    override = os.environ.get("MARIANA_BROWSER_BIN", "").strip()
    if override:
        return override
    for name in _CHROME_NAMES:
        found = shutil.which(name)
        if found:
            return found
    for candidate in (*_CHROME_PATHS, *_platform_chrome_paths()):
        if Path(candidate).is_file():
            return candidate
    return ""


def _home_directory() -> Path | None:
    """The user's home, or ``None`` for a container without a passwd entry."""
    try:
        return Path.home()
    except (RuntimeError, KeyError):
        return None


def cache_roots() -> list[Path]:
    """Every place a Playwright browser download may live."""
    roots = []
    configured = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if configured == "0":
        # An embedded install keeps browsers beside the driver instead of in the
        # user cache, and the usual cache probe would wrongly report it missing.
        try:
            import playwright  # noqa: PLC0415 - optional dependency
            package = getattr(playwright, "__file__", None)
            if package:
                roots.append(Path(package).resolve().parent
                             / "driver" / "package" / ".local-browsers")
        except ImportError:
            pass
    elif configured:
        roots.append(Path(configured).expanduser())
    home = _home_directory()
    if home is not None:
        roots.extend((home / ".cache" / "ms-playwright",
                      home / "Library" / "Caches" / "ms-playwright"))
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        roots.append(Path(local) / "ms-playwright")
    return roots


def expected_browsers() -> list[str]:
    """Cache folder names the installed Playwright package expects.

    Playwright pins revisions in the driver's ``browsers.json``.  Checking only
    for *any* ``chromium*`` folder could accept a stale build from an older
    package and then fail at launch, so the installer uses this to decide
    whether a download is needed.
    """
    try:
        import playwright  # noqa: PLC0415 - optional dependency
    except ImportError:
        return []
    package = getattr(playwright, "__file__", None)
    if not package:
        return []
    manifest = (Path(package).resolve().parent / "driver" / "package"
                / "browsers.json")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    folders = []
    for item in data.get("browsers") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        revision = str(item.get("revision") or "")
        if name in {"chromium", "chromium-headless-shell"} and revision:
            folders.append(f"{name.replace('-', '_')}-{revision}")
    return folders


def playwright_available() -> bool:
    """Whether the optional Playwright package can be imported."""
    # invalidate_caches makes a package installed while Studio is running visible
    # to the panel's Check again action.
    importlib.invalidate_caches()
    return importlib.util.find_spec("playwright") is not None


def browser_present(roots: Iterable[Path] | None = None,
                    expected: Iterable[str] | None = None) -> bool:
    """Whether a matching Playwright Chromium build is installed in a cache."""
    folders = list(expected) if expected is not None else expected_browsers()
    locations = list(roots) if roots is not None else cache_roots()
    for root in locations:
        try:
            if folders:
                if any((root / folder / "INSTALLATION_COMPLETE").is_file()
                       for folder in folders):
                    return True
            elif any(item.name.startswith("chromium")
                     and (item / "INSTALLATION_COMPLETE").is_file()
                     for item in root.iterdir()):
                return True
        except OSError:
            continue
    return False


def runtime_ready() -> bool:
    """Whether a usable Chrome/Chromium exists for the browser features."""
    return bool(system_chromium()) or browser_present()


def binary_version(binary: str) -> str:
    """The version reported by a Chrome/Chromium binary, or an empty string.

    ``--version`` is the only way to know the version before a context exists:
    Playwright expects the user agent at context creation, and exposes the
    browser version only after it has launched.
    """
    path = str(binary or "").strip()
    if not path:
        return ""
    if path in _VERSIONS:
        return _VERSIONS[path]
    try:
        completed = subprocess.run(
            [path, "--version"], capture_output=True, text=True,
            timeout=_VERSION_TIMEOUT, check=False)
    except (OSError, subprocess.SubprocessError):
        version = ""
    else:
        match = _CHROME_VERSION.search(
            f"{completed.stdout or ''}\n{completed.stderr or ''}")
        version = match.group(1) if match else ""
    _VERSIONS[path] = version
    return version


def _ua_platform() -> str:
    """The platform token Chrome puts in its desktop user agent."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Windows":
        return "Windows NT 10.0; Win64; x64"
    if system == "Darwin":
        return "Macintosh; Intel Mac OS X 10_15_7"
    if machine in {"aarch64", "arm64"}:
        return "X11; Linux aarch64"
    return "X11; Linux x86_64"


def chrome_user_agent(version: str) -> str:
    """A desktop Chrome user agent without Playwright's automation marker.

    Playwright's headless Chromium identifies as ``HeadlessChrome`` even in the
    new headless mode.  Public sites such as x.com answer that UA with HTTP 403,
    so the panel presents the same UA as the Chrome build it is actually
    running.  An unknown version yields an empty string and leaves the default.
    """
    text = str(version or "").strip()
    if not text:
        return ""
    return (f"Mozilla/5.0 ({_ua_platform()}) AppleWebKit/537.36 "
            f"(KHTML, like Gecko) Chrome/{text} Safari/537.36")


def launch_options(headless: bool = True, executable: str = "",
                   channel: str = "", extra_args: Iterable[str] = ()) -> dict:
    """One ``launch``/``launch_persistent_context`` option set.

    ``executable_path`` and ``channel`` are mutually exclusive in Playwright, so
    an explicit binary wins.
    """
    options = {"headless": bool(headless),
               "args": [*HEADLESS_ARGS, *extra_args]}
    if executable:
        options["executable_path"] = str(executable)
    elif channel:
        options["channel"] = str(channel)
    return options


def headless_attempts(executable: str = "",
                      extra_args: Iterable[str] = ()) -> list[dict]:
    """Launch option sets for a headless browser, most faithful first.

    Playwright's full Chromium in the new headless mode is preferred over the
    old headless shell: it supports the same features as a visible page, even
    though it still reports a ``HeadlessChrome`` user agent.  The panel
    overrides that UA with ``chrome_user_agent``; abilities set their own.  The
    shell is the compact fallback, and a Chrome or Edge installation is the last
    resort for machines that installed a browser outside Playwright.
    """
    attempts: list[dict] = []

    def add(options: dict) -> None:
        if options not in attempts:
            attempts.append(options)

    if executable:
        add(launch_options(True, executable=executable, extra_args=extra_args))
    add(launch_options(True, channel="chromium", extra_args=extra_args))
    add(launch_options(True, extra_args=extra_args))
    if not executable:
        add(launch_options(True, channel="chrome", extra_args=extra_args))
        add(launch_options(True, channel="msedge", extra_args=extra_args))
    return attempts


def launch_hint(error: object) -> str:
    """A launch failure with the command that fixes a missing browser.

    Unknown failures are returned unchanged (bounded), so the caller can show
    the browser's own diagnostic instead of inventing one.
    """
    detail = " ".join(str(error or "").split())[:MAX_DETAIL_CHARS]
    lowered = detail.lower()
    if "executable doesn't exist" in lowered or "executable not found" in lowered:
        return (f"{detail} The matching Playwright browser build is not installed; run "
                "`python -m playwright install chromium`, or install Chrome/Chromium "
                "and set MARIANA_BROWSER_BIN.")
    if "install-deps" in lowered or "missing dependencies" in lowered:
        return (f"{detail} Chromium is missing system libraries; run "
                "`python -m playwright install-deps chromium` on Linux, or install "
                "Chrome/Chromium and set MARIANA_BROWSER_BIN.")
    return detail


def launch_failure(errors: Iterable[object]) -> str:
    """The most useful message from several failed launch attempts.

    The last candidate is often an optional ``msedge`` channel, which would
    hide the real problem: the Playwright Chromium build is missing.  Prefer a
    missing-build or missing-library error, then the first attempt (the build
    the caller actually wanted).
    """
    failures = [error for error in errors if str(error or "").strip()]
    if not failures:
        return "Playwright launched no browser"
    for failure in failures:
        text = str(failure).lower()
        if ("executable doesn't exist" in text or "executable not found" in text
                or "install-deps" in text or "missing dependencies" in text):
            return launch_hint(failure)
    return launch_hint(failures[0])
