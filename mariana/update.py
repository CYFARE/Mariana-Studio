"""Check GitHub releases and update Mariana Studio in place.

The updater is format-aware: a git checkout is fast-forwarded with git, while a
packaged build (AppImage, Flatpak, standalone binary, macOS app bundle or
Windows zip) downloads the matching release asset and installs it atomically.
The module is deliberately torch-free: ``mstudio update`` has to work even when
the model runtime is missing or broken.  Studio reuses the same functions from
a background job, so nothing here prints unless a CLI asks it to.

The version on disk lives in ``VERSION.txt`` (the tag of the release); the
version a running process loaded is :data:`mariana.__version__`.  Comparing
both tells Studio whether a restart is still pending.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

REPOSITORY = "CYFARE/Mariana-Studio"
RELEASES_URL = f"https://github.com/{REPOSITORY}/releases"
LATEST_RELEASE_URL = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
RELEASE_DOWNLOAD_PREFIX = f"https://github.com/{REPOSITORY}/releases/download/"
VERSION_FILE = "VERSION.txt"
USER_AGENT = "Mariana-Studio-updater"
NETWORK_TIMEOUT = 10.0
MAX_DETAIL = 1200
MAX_ASSET_BYTES = 1024 * 1024 * 1024
MAX_CHECKSUM_BYTES = 256 * 1024
DOWNLOAD_CHUNK = 1024 * 1024
INSTALL_FORMAT_ENV = "MARIANA_INSTALL_FORMAT"
LAUNCHER_COMMAND_ENV = "MARIANA_LAUNCHER_COMMAND"
APPIMAGE_ENV = "APPIMAGE"
FLATPAK_ID_ENV = "FLATPAK_ID"
FLATPAK_APP_ID = "com.cyfare.MarianaStudio"
INSTALL_FORMATS = ("checkout", "appimage", "flatpak", "binary", "macos", "windows")
_DOWNLOAD_HOSTS = frozenset({
    "github.com", "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
})
# Git output decides whether a stash was created, so force English messages and
# never let git wait for an editor, pager or credential prompt.
GIT_ENVIRONMENT = {
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_MERGE_AUTOEDIT": "no",
    "GIT_PAGER": "cat",
    "LC_ALL": "C",
    "LANGUAGE": "C",
}
_VERSION = re.compile(r"\d+(?:\.\d+)*")
_FAST_FORWARD = re.compile(r"\bfast-forward\b", re.IGNORECASE)
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")

LineCallback = Callable[[str], None]
Runner = Callable[[list[str], LineCallback | None], tuple[int, str]]


class UpdateError(RuntimeError):
    """A check or update could not finish; the message says what to do next."""


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------
def repository_root() -> Path:
    """The checkout that contains this package."""
    return Path(__file__).resolve().parents[1]


def version_tuple(value: object) -> tuple[int, ...]:
    """The numeric parts of a version or tag (``v2.4.0`` -> ``(2, 4, 0)``)."""
    match = _VERSION.search(str(value or ""))
    if not match:
        return ()
    return tuple(int(part) for part in match.group(0).split("."))


def is_newer(latest: object, local: object) -> bool:
    """True when ``latest`` names a later version than ``local``."""
    left, right = version_tuple(latest), version_tuple(local)
    if not left or not right:
        return False
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)) > right + (0,) * (width - len(right))


def local_version(root: Path | str | None = None) -> str:
    """The release stored in ``VERSION.txt``, or the packaged version."""
    path = Path(root or repository_root()) / VERSION_FILE
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        text = ""
    for line in text.splitlines():
        value = line.strip()
        # A conflicted `git stash pop` leaves markers in the working tree; the
        # first real line is the new release.  Never report a marker as a version.
        if value and not value.startswith(("<<<<<<<", "=======", ">>>>>>>")):
            return value
    from . import __version__

    return str(__version__)


# ---------------------------------------------------------------------------
# GitHub releases
# ---------------------------------------------------------------------------
def fetch_latest_release(timeout: float = NETWORK_TIMEOUT) -> dict:
    """Read the newest published (non-draft, non-prerelease) GitHub release."""
    request = urllib.request.Request(
        LATEST_RELEASE_URL,
        headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read(2_000_000).decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise UpdateError(
                f"{REPOSITORY} has no published GitHub release yet; nothing to compare against."
            ) from None
        if error.code in {403, 429}:
            raise UpdateError(
                "GitHub rate-limited the update check; wait a few minutes and try again."
            ) from None
        raise UpdateError(
            f"GitHub returned HTTP {error.code} while checking the latest release; try again later."
        ) from None
    except urllib.error.URLError as error:
        raise UpdateError(
            f"Cannot reach GitHub to check for updates ({error.reason}); check your connection."
        ) from None
    except (TimeoutError, OSError) as error:
        raise UpdateError(
            f"Cannot reach GitHub to check for updates ({error}); check your connection."
        ) from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise UpdateError("GitHub returned an unreadable release description; try again.") from None

    if not isinstance(payload, dict):
        raise UpdateError("GitHub returned an unexpected release description.")
    tag = str(payload.get("tag_name") or "").strip()
    if not tag:
        raise UpdateError("The latest GitHub release has no tag, so its version cannot be compared.")
    version = ".".join(str(part) for part in version_tuple(tag))
    if not version:
        raise UpdateError(f"Release tag {tag!r} has no version number to compare.")
    url = str(payload.get("html_url") or "").strip()
    if not url.startswith(f"https://github.com/{REPOSITORY}/"):
        url = RELEASES_URL  # never hand the browser an unexpected origin
    return {
        "tag": tag,
        "version": version,
        "name": str(payload.get("name") or tag)[:200],
        "url": url,
        "notes": str(payload.get("body") or "")[:4000],
        "published_at": str(payload.get("published_at") or ""),
        "prerelease": bool(payload.get("prerelease", False)),
        "assets": _release_assets(payload.get("assets")),
    }


def _asset_url_ok(url: str, name: str = "") -> bool:
    """Only GitHub release download URLs for this repository are accepted."""
    if not isinstance(url, str) or not url.startswith(RELEASE_DOWNLOAD_PREFIX):
        return False
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "github.com":
        return False
    filename = parsed.path.rsplit("/", 1)[-1]
    return not name or filename == name


def _release_assets(payload: object) -> list[dict]:
    """Normalise the release asset list; unexpected URLs are dropped."""
    if not isinstance(payload, list):
        return []
    assets: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        url = str(item.get("browser_download_url") or "").strip()
        if not name or not _asset_url_ok(url, name):
            continue
        raw_size = item.get("size")
        size = raw_size if isinstance(raw_size, int) and raw_size >= 0 else None
        assets.append({"name": name, "url": url, "size": size})
    return assets


def check_for_update(root: Path | str | None = None, timeout: float = NETWORK_TIMEOUT,
                     fetch: Callable[..., dict] = fetch_latest_release) -> dict:
    """Compare the checkout's version with the newest GitHub release.

    Network failures are data, not exceptions: the result carries an ``error``
    message the caller can show, and the update never starts from a failed check.
    """
    current = local_version(root)
    checked = time.time()
    try:
        release = fetch(timeout=timeout)
    except UpdateError as error:
        return _result(current, None, None, checked, str(error))
    except Exception as error:  # noqa: BLE001 - an injected fetcher must not crash the caller
        return _result(current, None, None, checked, f"Could not check for updates: {error}")

    if not isinstance(release, dict):
        return _result(current, None, None, checked,
                       "GitHub returned an unexpected release description; try again.")
    latest = release.get("version") or release.get("tag")
    return _result(current, str(latest) if latest else None, release, checked, None)


def _result(current: str, latest: str | None, release: dict | None,
            checked: float, error: str | None) -> dict:
    return {
        "local_version": current,
        "latest_version": latest,
        "update_available": bool(latest and is_newer(latest, current)),
        "release": release,
        "checked_at": checked,
        "error": error,
        "ok": error is None,
    }


# ---------------------------------------------------------------------------
# Install formats and packaged self-update
# ---------------------------------------------------------------------------
def _packaging():
    from . import packaging

    return packaging


def _platform_name(value: str | None = None) -> str:
    return _packaging().platform_name(value)


def _architecture(value: str | None = None) -> str:
    return _packaging().architecture(value)


def _which(name: str, which=None) -> str | None:
    return (which or shutil.which)(name)


def _launcher_from_env(environ=None) -> list[str]:
    env = os.environ if environ is None else environ
    raw = env.get(LAUNCHER_COMMAND_ENV)
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list) or not value or len(value) > 64:
        return []
    if not all(isinstance(item, str) and item for item in value):
        return []
    return list(value)


def _host_flatpak_environment(environ=None) -> list[str]:
    env = os.environ if environ is None else environ
    home = str(env.get("HOME") or env.get("USERPROFILE") or "").strip()
    if not home:
        return []
    return [f"--env={key}={home}/{relative}" for key, relative in (
        ("XDG_DATA_HOME", ".local/share"),
        ("XDG_CONFIG_HOME", ".config"),
        ("XDG_CACHE_HOME", ".cache"),
        ("XDG_STATE_HOME", ".local/state"),
    )]


def flatpak_host_command(environ=None, which=None) -> list[str]:
    """Prefix for running host ``flatpak`` from inside a Flatpak sandbox.

    ``flatpak-spawn --host`` forwards the sandbox environment by default, which
    points ``XDG_DATA_HOME`` at ``~/.var/app/<id>/data``.  The host XDG defaults
    are restored explicitly so ``flatpak install --user`` and ``flatpak run``
    address the host's user installation.
    """
    if _which("flatpak-spawn", which):
        return ["flatpak-spawn", "--host", *_host_flatpak_environment(environ),
                "flatpak"]
    if _which("flatpak", which):
        return ["flatpak"]
    return []


def macos_bundle_path(executable: Path | str | None = None) -> Path | None:
    """The enclosing ``*.app`` bundle for an executable, if there is one."""
    path = Path(executable or sys.executable)
    try:
        path = path.resolve()
    except OSError:
        pass
    for parent in (path, *path.parents):
        if parent.name.endswith(".app"):
            return parent
    return None


def detect_install_format(*, environ=None, frozen: bool | None = None,
                          executable: Path | str | None = None,
                          platform: str | None = None) -> str:
    """How this copy of Mariana Studio is installed.

    The launcher records its outer artifact in ``MARIANA_INSTALL_FORMAT`` when it
    re-execs into the prepared runtime, so the active Studio process knows which
    artifact owns it.  AppImage and Flatpak markers plus ``sys.frozen`` cover a
    direct ``mstudio update`` invocation.
    """
    env = os.environ if environ is None else environ
    configured = str(env.get(INSTALL_FORMAT_ENV) or "").strip().lower()
    if configured in INSTALL_FORMATS and configured != "checkout":
        return configured
    if env.get(FLATPAK_ID_ENV):
        return "flatpak"
    if environ is None and Path("/.flatpak-info").exists():
        return "flatpak"
    app_root = str(env.get("MARIANA_APP_ROOT") or "")
    if app_root == "/app" or app_root.startswith("/app/"):
        return "flatpak"
    if str(env.get(APPIMAGE_ENV) or "").strip():
        return "appimage"
    if executable is not None and str(executable).lower().endswith(".appimage"):
        return "appimage"
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    system = _platform_name(platform)
    if is_frozen:
        if system == "windows":
            return "windows"
        if system == "macos":
            return "macos"
        return "binary"
    if _launcher_from_env(env):
        if system == "windows":
            return "windows"
        if system == "macos":
            return "macos"
        return "binary"
    return "checkout"


def install_details(*, install_format: str | None = None, environ=None,
                    frozen: bool | None = None, executable: Path | str | None = None,
                    platform: str | None = None, which=None,
                    launcher: list[str] | None = None) -> dict:
    """Describe the install target and whether this build can update in place."""
    env = os.environ if environ is None else environ
    fmt = (install_format if install_format in INSTALL_FORMATS
           else detect_install_format(environ=env, frozen=frozen,
                                      executable=executable, platform=platform))
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    exe = Path(executable or sys.executable)
    command = list(launcher) if launcher is not None else _launcher_from_env(env)
    reasons: list[str] = []
    target: Path | None = None
    if fmt == "checkout":
        return {"format": fmt, "can_self_update": False, "reasons": [],
                "target": "", "launcher": [], "restart_command": ""}
    if fmt == "appimage":
        raw = str(env.get(APPIMAGE_ENV) or "").strip()
        if not raw and command:
            raw = command[0]
        if not raw:
            reasons.append(
                "APPIMAGE is not set, so the AppImage path is unknown; run the "
                "AppImage itself to update it")
        else:
            target = Path(raw).expanduser()
            try:
                if target.exists():
                    target = target.resolve()
            except OSError:
                pass
            if not target.is_file():
                reasons.append(f"the AppImage {target} does not exist")
            elif not os.access(target.parent, os.W_OK):
                reasons.append(
                    f"{target.parent} is not writable; move the AppImage to a writable "
                    f"folder or download the new release from {RELEASES_URL}")
            if not command:
                command = [str(target), "studio"]
    elif fmt in {"binary", "windows"}:
        source = command[0] if command else (str(exe) if is_frozen else "")
        if not source:
            reasons.append(
                "the installed launcher could not be located; start mstudio again "
                "to update it")
        else:
            target = Path(source).expanduser()
            try:
                if target.exists():
                    target = target.resolve()
            except OSError:
                pass
            if not target.is_file():
                reasons.append(f"the installed launcher {target} does not exist")
            elif not os.access(target.parent, os.W_OK):
                reasons.append(
                    f"{target.parent} is not writable; reinstall mstudio or download "
                    f"the new release from {RELEASES_URL}")
            if not command:
                command = [str(target), "studio"]
    elif fmt == "macos":
        bundle = None
        for item in command[1:] if command else []:
            if not item.startswith("-") and item.endswith(".app"):
                bundle = Path(item)
                break
        if bundle is None:
            bundle = macos_bundle_path(exe)
        if bundle is None:
            reasons.append("mstudio is not running from an mstudio.app bundle")
        else:
            target = bundle
            if not target.is_dir():
                reasons.append(f"the app bundle {target} does not exist")
            elif not os.access(target.parent, os.W_OK):
                reasons.append(
                    f"{target.parent} is not writable; move mstudio.app to a writable "
                    f"folder or download the new release from {RELEASES_URL}")
            if not command:
                command = ["/usr/bin/open", "-n", str(target), "--args", "studio"]
    elif fmt == "flatpak":
        prefix = flatpak_host_command(env, which)
        if not prefix:
            reasons.append(
                "flatpak-spawn is not available in this sandbox; run `flatpak update` "
                f"on the host or install the release bundle from {RELEASES_URL}")
        if not command:
            command = [*prefix, "run", FLATPAK_APP_ID, "studio"] if prefix else []
    else:
        reasons.append(f"unknown install format {fmt!r}")
    can = fmt != "checkout" and not reasons
    return {
        "format": fmt,
        "can_self_update": can,
        "reasons": reasons,
        "target": str(target) if target is not None else "",
        "launcher": command,
        "restart_command": " ".join(command),
    }


def _release_version(release: dict | None) -> str:
    if not isinstance(release, dict):
        return ""
    version = str(release.get("version") or "").strip()
    if version:
        parts = version_tuple(version)
        return ".".join(str(part) for part in parts) if parts else version
    tag = str(release.get("tag") or "").strip()
    parts = version_tuple(tag)
    return ".".join(str(part) for part in parts) if parts else ""


def release_asset_name(version: str | None, install_format: str,
                       platform: str | None = None, arch: str | None = None) -> str | None:
    """The release asset file name for one install format, or ``None`` for git."""
    if install_format == "checkout":
        return None
    return _packaging().asset_name(version, install_format, platform, arch)


def find_release_asset(release: dict | None, name: str) -> dict | None:
    """Read one named asset from a release description, ignoring unsafe URLs."""
    assets = (release or {}).get("assets")
    if not isinstance(assets, list):
        return None
    for item in assets:
        if not isinstance(item, dict) or item.get("name") != name:
            continue
        url = str(item.get("url") or item.get("browser_download_url") or "").strip()
        if not _asset_url_ok(url, name):
            continue
        raw_size = item.get("size")
        size = raw_size if isinstance(raw_size, int) and raw_size >= 0 else None
        return {"name": name, "url": url, "size": size}
    return None


def packaged_preflight(release: dict | None = None, *, details: dict | None = None,
                       install_format: str | None = None, environ=None,
                       frozen: bool | None = None, executable=None,
                       platform: str | None = None, arch: str | None = None,
                       which=None, launcher: list[str] | None = None) -> dict:
    """Decide whether the cached release can update this packaged build."""
    info = details if details is not None else install_details(
        install_format=install_format, environ=environ, frozen=frozen,
        executable=executable, platform=platform, which=which, launcher=launcher)
    fmt = str(info.get("format") or "checkout")
    reasons = list(info.get("reasons") or [])
    asset = ""
    asset_url = ""
    asset_size = None
    version = ""
    if fmt != "checkout":
        version = _release_version(release)
        if version:
            expected = release_asset_name(version, fmt, platform, arch)
            if expected:
                asset = expected
                if release is not None:
                    found = find_release_asset(release, expected)
                    if found is None:
                        reasons.append(
                            f"the latest release has no {expected} asset; download the "
                            f"release from {RELEASES_URL}")
                    else:
                        asset_url = found["url"]
                        asset_size = found.get("size")
    ok = (fmt != "checkout" and bool(info.get("can_self_update"))
          and not reasons and bool(asset)
          and (release is None or bool(asset_url)))
    return {
        "checkout": fmt == "checkout",
        "ok": ok,
        "format": fmt,
        "reasons": reasons,
        "target": str(info.get("target") or ""),
        "launcher": list(info.get("launcher") or []),
        "restart_command": str(info.get("restart_command") or ""),
        "asset": asset,
        "asset_url": asset_url,
        "asset_size": asset_size,
        "version": version,
        "can_self_update": bool(info.get("can_self_update")),
    }


def _download_url_allowed(url: str) -> bool:
    parsed = urllib.parse.urlsplit(str(url))
    return parsed.scheme == "https" and parsed.hostname in _DOWNLOAD_HOSTS


def _content_length(response) -> int | None:
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("Content-Length") or headers.get("content-length")
    try:
        size = int(raw)
    except (TypeError, ValueError):
        return None
    return size if size >= 0 else None


def fetch_asset_text(url: str, *, timeout: float = NETWORK_TIMEOUT,
                     max_bytes: int = MAX_CHECKSUM_BYTES, opener=None) -> str:
    """Fetch a small text asset (the release checksum file) from GitHub."""
    if not _asset_url_ok(str(url)):
        raise UpdateError(
            "The release asset URL is not a GitHub download for this repository; refusing it.")
    request = urllib.request.Request(
        url, headers={"Accept": "text/plain", "User-Agent": USER_AGENT})
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(request, timeout=timeout) as response:
            final = str(getattr(response, "geturl", lambda: url)() or url)
            if not _download_url_allowed(final):
                raise UpdateError(
                    "GitHub redirected the download to an unexpected host; refusing to continue.")
            payload = response.read(max_bytes + 1)
    except UpdateError:
        raise
    except urllib.error.HTTPError as error:
        if error.code in {403, 429}:
            raise UpdateError(
                "GitHub rate-limited the update; wait a few minutes and try again.") from None
        raise UpdateError(
            f"GitHub returned HTTP {error.code} while reading the update checksum; try again later."
        ) from None
    except urllib.error.URLError as error:
        raise UpdateError(
            f"Cannot reach GitHub to read the update checksum ({error.reason}); check your connection."
        ) from None
    except (TimeoutError, OSError) as error:
        raise UpdateError(
            f"Cannot reach GitHub to read the update checksum ({error}); check your connection."
        ) from None
    if len(payload) > max_bytes:
        raise UpdateError("The release checksum file is unexpectedly large; refusing it.")
    return payload.decode("utf-8", errors="replace")


def download_release_asset(url: str, destination: Path | str, *,
                           timeout: float = NETWORK_TIMEOUT,
                           max_bytes: int = MAX_ASSET_BYTES,
                           on_line: LineCallback | None = None,
                           on_progress: Callable[[int, int | None], None] | None = None,
                           check_cancel: Callable[[], bool] | None = None,
                           opener=None) -> dict:
    """Stream one release asset to ``destination`` with a bounded size."""
    if not _asset_url_ok(str(url)):
        raise UpdateError(
            "The release asset URL is not a GitHub download for this repository; "
            "refusing to download it.")
    target = Path(destination)
    request = urllib.request.Request(
        url, headers={"Accept": "application/octet-stream", "User-Agent": USER_AGENT})
    open_url = opener or urllib.request.urlopen
    digest = hashlib.sha256()
    total = 0
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open_url(request, timeout=timeout) as response:
            final = str(getattr(response, "geturl", lambda: url)() or url)
            if not _download_url_allowed(final):
                raise UpdateError(
                    "GitHub redirected the download to an unexpected host; refusing to continue.")
            declared = _content_length(response)
            if declared is not None and declared > max_bytes:
                raise UpdateError(
                    f"The release asset is {declared} bytes, larger than the "
                    f"{max_bytes}-byte update limit; download it manually from {RELEASES_URL}")
            with target.open("wb") as handle:
                while True:
                    if check_cancel is not None and check_cancel():
                        raise UpdateError("The update was cancelled.")
                    chunk = response.read(DOWNLOAD_CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise UpdateError(
                            f"The release asset exceeded the {max_bytes}-byte update "
                            f"limit; download it manually from {RELEASES_URL}")
                    handle.write(chunk)
                    digest.update(chunk)
                    if on_progress is not None:
                        on_progress(total, declared)
        if declared is not None and total < declared:
            raise UpdateError(
                "The download ended before the whole release asset arrived; try again.")
        if on_line is not None:
            on_line(f"Downloaded {target.name} ({total} bytes)")
        return {"bytes": total, "sha256": digest.hexdigest()}
    except UpdateError:
        target.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as error:
        target.unlink(missing_ok=True)
        if error.code in {403, 429}:
            raise UpdateError(
                "GitHub rate-limited the update download; wait a few minutes and try again."
            ) from None
        raise UpdateError(
            f"GitHub returned HTTP {error.code} while downloading the update; try again later."
        ) from None
    except urllib.error.URLError as error:
        target.unlink(missing_ok=True)
        raise UpdateError(
            f"Cannot reach GitHub to download the update ({error.reason}); check your connection."
        ) from None
    except (TimeoutError, OSError) as error:
        target.unlink(missing_ok=True)
        raise UpdateError(
            f"Could not download the update ({error}); check the network and the data folder."
        ) from None


def _verify_checksum(downloaded: Path, digest: str, asset: str, version: str,
                     release: dict | None, *, timeout: float,
                     opener=None, on_line: LineCallback | None = None) -> str:
    checksum = find_release_asset(release, f"SHA256SUMS-{version}.txt")
    if checksum is None:
        return ""
    text = fetch_asset_text(checksum["url"], timeout=timeout, opener=opener)
    expected = None
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        if parts[-1].lstrip("*") == asset and _SHA256.fullmatch(parts[0]):
            expected = parts[0].lower()
            break
    if expected is None:
        raise UpdateError(
            f"{checksum['name']} has no SHA-256 entry for {asset}; refusing to install "
            "an unverified download.")
    if expected != digest.lower():
        raise UpdateError(
            f"The downloaded {asset} failed its SHA-256 checksum; delete it and try again.")
    if on_line is not None:
        on_line(f"Verified SHA-256 of {asset}")
    return expected


def _extract_zip(archive: Path, destination: Path) -> None:
    """Extract a release zip with traversal checks and POSIX permissions."""
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                name = info.filename.replace("\\", "/")
                parts = [part for part in name.split("/") if part]
                if (name.startswith("/") or ".." in parts
                        or (parts and ":" in parts[0])):
                    raise UpdateError(
                        f"The release archive contains an unsafe path {info.filename!r}; "
                        "refusing to extract it.")
                target = destination.joinpath(*parts)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, target.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    target.chmod(mode)
    except zipfile.BadZipFile:
        raise UpdateError(
            "The downloaded release archive is not a valid zip file; try again.") from None


def _replace_file_atomically(source: Path, target: Path, *, mode: int | None = None) -> None:
    if mode is not None:
        source.chmod(mode)
    try:
        os.replace(source, target)
    except OSError as error:
        raise UpdateError(
            f"Could not replace {target}: {error}. Check that the folder is writable and "
            f"try again, or download the new release from {RELEASES_URL}") from None


def _replace_windows_executable(source: Path, target: Path) -> None:
    for stale in target.parent.glob(target.name + ".old-*"):
        try:
            stale.unlink()
        except OSError:
            continue
    backup = target.with_name(f"{target.name}.old-{os.getpid()}")
    had_target = target.exists()
    if had_target:
        try:
            os.replace(target, backup)
        except OSError as error:
            raise UpdateError(
                f"Could not move the running {target.name} aside ({error}); close Mariana "
                "Studio and run mstudio update again.") from None
    try:
        os.replace(source, target)
    except OSError as error:
        if had_target and backup.exists() and not target.exists():
            try:
                os.replace(backup, target)
            except OSError:
                pass
        raise UpdateError(
            f"Could not install the new {target.name}: {error}. Download the new release "
            f"from {RELEASES_URL}") from None
    try:
        backup.unlink()
    except OSError:
        pass  # Windows keeps the running image mapped; the next update removes it.


def _replace_macos_bundle(new_bundle: Path, target: Path) -> None:
    backup = target.with_name(f"{target.name}.old-{os.getpid()}")
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    had_target = target.is_dir()
    if had_target:
        try:
            os.replace(target, backup)
        except OSError as error:
            raise UpdateError(
                f"Could not move {target} aside ({error}); move it to a writable folder or "
                f"download the new release from {RELEASES_URL}") from None
    try:
        os.replace(new_bundle, target)
    except OSError as error:
        if had_target and backup.exists() and not target.exists():
            try:
                os.replace(backup, target)
            except OSError:
                pass
        raise UpdateError(
            f"Could not install the new app bundle at {target}: {error}.") from None
    if had_target:
        shutil.rmtree(backup, ignore_errors=True)


def apply_packaged_update(root: Path | str | None = None, release: dict | None = None, *,
                          plan: dict | None = None,
                          install_format: str | None = None,
                          work_directory: Path | str | None = None,
                          environ=None, frozen: bool | None = None,
                          executable=None, platform: str | None = None,
                          arch: str | None = None, which=None,
                          timeout: float = NETWORK_TIMEOUT,
                          on_line: LineCallback | None = None,
                          on_step: Callable[[int, str], None] | None = None,
                          on_progress: Callable[[int, int | None], None] | None = None,
                          check_cancel: Callable[[], bool] | None = None,
                          runner: Runner | None = None,
                          opener=None) -> dict:
    """Download and install the matching release asset for this build."""
    report = on_line or (lambda line: None)
    step = on_step or (lambda index, label: None)
    root_path = Path(root or repository_root())
    previous = local_version(root_path)
    if plan is None:
        plan = packaged_preflight(
            release, install_format=install_format, environ=environ, frozen=frozen,
            executable=executable, platform=platform, arch=arch, which=which)
    if plan.get("format") == "checkout":
        raise UpdateError("This copy is a git checkout; use the git update instead.")
    if not plan.get("ok"):
        reasons = "; ".join(plan.get("reasons") or ["the update cannot be installed"])
        raise UpdateError(f"This build cannot update automatically: {reasons}.")
    version = str(plan.get("version") or _release_version(release))
    if not version:
        raise UpdateError(
            "The latest release does not name a version; cannot choose an update asset.")
    asset_name = str(plan.get("asset") or "")
    asset_url = str(plan.get("asset_url") or "")
    if not asset_name or not asset_url:
        raise UpdateError(
            f"The latest release has no usable {asset_name or 'update'} asset; download it "
            f"from {RELEASES_URL}.")
    fmt = str(plan["format"])
    target = Path(plan["target"]) if plan.get("target") else None
    launcher = [str(item) for item in (plan.get("launcher") or [])]
    work_root = Path(work_directory or root_path)
    is_windows = _platform_name(platform) == "windows"

    if fmt in {"appimage", "binary"}:
        if target is None:
            raise UpdateError(f"The {fmt} install target is unknown; run mstudio update from the installed app.")
        step(1, f"Downloading {asset_name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(
            prefix=f".{target.name}.update-", dir=str(target.parent))
        os.close(descriptor)
        temporary = Path(temp_name)
        try:
            result = download_release_asset(
                asset_url, temporary, timeout=timeout, on_line=report,
                on_progress=on_progress, check_cancel=check_cancel, opener=opener)
            step(2, "Verifying the download")
            _verify_checksum(temporary, result["sha256"], asset_name, version, release,
                             timeout=timeout, opener=opener, on_line=report)
            step(3, f"Installing the {fmt} update")
            if fmt == "binary" and is_windows:
                _replace_windows_executable(temporary, target)
            else:
                _replace_file_atomically(temporary, target, mode=0o755)
        finally:
            temporary.unlink(missing_ok=True)
    elif fmt == "flatpak":
        step(1, f"Downloading {asset_name}")
        updates = work_root / "updates"
        updates.mkdir(parents=True, exist_ok=True)
        downloaded = updates / asset_name
        temporary = updates / f".{asset_name}.{os.getpid()}.part"
        try:
            result = download_release_asset(
                asset_url, temporary, timeout=timeout, on_line=report,
                on_progress=on_progress, check_cancel=check_cancel, opener=opener)
            step(2, "Verifying the download")
            _verify_checksum(temporary, result["sha256"], asset_name, version, release,
                             timeout=timeout, opener=opener, on_line=report)
            step(3, "Installing the Flatpak update")
            prefix = flatpak_host_command(environ, which)
            if not prefix:
                raise UpdateError(
                    "flatpak-spawn is not available in this sandbox; run `flatpak update` "
                    "on the host.")
            os.replace(temporary, downloaded)
            command = [*prefix, "install", "--user", "--reinstall",
                       "--noninteractive", str(downloaded)]
            report("$ " + " ".join(command))
            code, output = (runner or run_command)(command, report)
            if code != 0:
                detail = _detail(output)
                message = f"Flatpak could not install the update (flatpak exited with {code})."
                raise UpdateError(f"{message}\n{detail}" if detail else message)
        finally:
            temporary.unlink(missing_ok=True)
            downloaded.unlink(missing_ok=True)
    elif fmt == "macos":
        if target is None:
            raise UpdateError("The macOS app bundle could not be located; move mstudio.app to a writable folder.")
        step(1, f"Downloading {asset_name}")
        updates = work_root / "updates"
        updates.mkdir(parents=True, exist_ok=True)
        archive = updates / f".{asset_name}.{os.getpid()}.zip"
        stage = None
        try:
            result = download_release_asset(
                asset_url, archive, timeout=timeout, on_line=report,
                on_progress=on_progress, check_cancel=check_cancel, opener=opener)
            step(2, "Verifying the download")
            _verify_checksum(archive, result["sha256"], asset_name, version, release,
                             timeout=timeout, opener=opener, on_line=report)
            step(3, "Installing the macOS app update")
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".mstudio-update-", dir=str(target.parent)))
            _extract_zip(archive, stage)
            candidates = [item for item in stage.iterdir()
                          if item.is_dir() and item.name.endswith(".app")]
            if not candidates:
                candidates = [item for item in stage.rglob("*.app") if item.is_dir()]
            if not candidates:
                raise UpdateError(
                    "The downloaded macOS archive does not contain an .app bundle; try again from GitHub.")
            new_bundle = candidates[0]
            executable_path = new_bundle / "Contents" / "MacOS" / "mstudio"
            if executable_path.is_file():
                executable_path.chmod(0o755)
            _replace_macos_bundle(new_bundle, target)
        finally:
            archive.unlink(missing_ok=True)
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
    elif fmt == "windows":
        if target is None:
            raise UpdateError("The Windows launcher could not be located; reinstall mstudio and try again.")
        step(1, f"Downloading {asset_name}")
        updates = work_root / "updates"
        updates.mkdir(parents=True, exist_ok=True)
        archive = updates / f".{asset_name}.{os.getpid()}.zip"
        stage = None
        try:
            result = download_release_asset(
                asset_url, archive, timeout=timeout, on_line=report,
                on_progress=on_progress, check_cancel=check_cancel, opener=opener)
            step(2, "Verifying the download")
            _verify_checksum(archive, result["sha256"], asset_name, version, release,
                             timeout=timeout, opener=opener, on_line=report)
            step(3, "Installing the Windows update")
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".mstudio-update-", dir=str(target.parent)))
            _extract_zip(archive, stage)
            candidates = [item for item in stage.rglob("*.exe") if item.is_file()]
            if not candidates:
                raise UpdateError(
                    "The downloaded Windows archive does not contain mstudio.exe; try again from GitHub.")
            new_exe = next(
                (item for item in candidates if item.name.lower() == target.name.lower()),
                candidates[0])
            _replace_windows_executable(new_exe, target)
        finally:
            archive.unlink(missing_ok=True)
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
    else:
        raise UpdateError(f"Unsupported install format {fmt!r} for a packaged update.")

    outcome = {
        "previous_version": previous,
        "version": version,
        "updated": True,
        "restart_required": True,
        "format": fmt,
        "asset": asset_name,
        "target": str(target) if target is not None else "",
        "launcher": launcher,
        "restart_command": " ".join(launcher),
    }
    report(f"Installed Mariana Studio {version} ({fmt})")
    return outcome


def relaunch_process(command: list[str], install_format: str, *,
                     platform: str | None = None,
                     execve: Callable[[str, list[str]], None] | None = None,
                     popen: Callable[..., object] | None = None,
                     exit_process: Callable[[int], None] | None = None) -> None:
    """Replace or spawn the newly installed build and exit the current process."""
    if not command:
        raise UpdateError("No launcher command is known; start mstudio again by hand.")
    system = _platform_name(platform)
    exec_fn = os.execv if execve is None else execve
    spawn = subprocess.Popen if popen is None else popen
    leave = os._exit if exit_process is None else exit_process
    if install_format in {"appimage", "binary"} and system != "windows":
        try:
            exec_fn(command[0], list(command))
        except OSError as error:
            raise UpdateError(
                f"Could not relaunch {command[0]} ({error}); start mstudio again by hand.") from None
        return
    try:
        spawn(list(command), stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as error:
        raise UpdateError(
            f"Could not relaunch Mariana Studio ({command[0]}): {error}. Start it again by hand.")
    leave(0)


# ---------------------------------------------------------------------------
# Git update
# ---------------------------------------------------------------------------
def is_git_checkout(root: Path | str | None = None) -> bool:
    """A clone or worktree carries a ``.git`` directory or file."""
    marker = Path(root or repository_root()) / ".git"
    return marker.is_dir() or marker.is_file()


def git_available() -> bool:
    """Whether the ``git`` executable is on ``PATH``."""
    return shutil.which("git") is not None


def _stop_process(process: subprocess.Popen) -> None:
    """Stop a child after its reader failed, without orphaning it."""
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass


def _run_stream(command: list[str], on_line: LineCallback | None = None,
                *, cwd: Path | str | None = None, env: dict | None = None,
                what: str = "git") -> tuple[int, str]:
    environment = {**os.environ, **(env or {})}
    try:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=environment,
        )
    except OSError as error:
        raise UpdateError(f"Could not run {what}: {error}") from None
    lines: list[str] = []
    completed = False
    try:
        for raw in process.stdout or ():
            line = raw.rstrip()
            lines.append(line)
            if on_line:
                on_line(line)
        code = process.wait()
        completed = True
        return code, "\n".join(lines)
    finally:
        # A callback failure (for example a closed pipe) must not leave the
        # child running in the background with nobody reading its output.
        if not completed:
            _stop_process(process)
        if process.stdout is not None:
            process.stdout.close()


def run_git(command: list[str], on_line: LineCallback | None = None,
            cwd: Path | str | None = None) -> tuple[int, str]:
    """Run one git command, streaming its combined output to ``on_line``."""
    return _run_stream(command, on_line, cwd=cwd, env=GIT_ENVIRONMENT, what="git")


def run_command(command: list[str], on_line: LineCallback | None = None) -> tuple[int, str]:
    """Run one installer command, streaming its combined output to ``on_line``."""
    return _run_stream(command, on_line, what=command[0] if command else "command")


def _detail(output: str) -> str:
    lines = [line.strip() for line in str(output or "").splitlines() if line.strip()]
    return "\n".join(lines[-8:])[-MAX_DETAIL:]


def _restore_stash(runner: Runner, report: LineCallback) -> tuple[int, str]:
    """Pop the update stash, turning a runner failure into an actionable result."""
    try:
        return runner(["git", "stash", "pop"], report)
    except Exception as error:  # noqa: BLE001 - the stash must still be reported
        return 1, f"could not run git stash pop: {error}"


def _step(command: list[str], runner: Runner, what: str,
          on_line: LineCallback | None = None) -> str:
    code, output = runner(command, on_line)
    if code != 0:
        message = f"{what} failed (git exited with {code})."
        detail = _detail(output)
        raise UpdateError(f"{message}\n{detail}" if detail else message)
    return output


def preflight_update(root: Path | str | None = None,
                     runner: Runner | None = None) -> dict:
    """Report what would block a fast-forward without changing the checkout.

    Uncommitted tracked files are safe now: ``apply_update`` stashes them and
    restores them after the fast-forward, so only a detached HEAD (or a copy
    that is not a git checkout) keeps the update disabled.  The call is local
    and does not contact the network.
    """
    root = Path(root or repository_root()).resolve()
    if not is_git_checkout(root):
        return {"checkout": False, "ok": False, "branch": "", "detached": False,
                "dirty": [], "dirty_count": 0, "will_stash": False,
                "reasons": ["this copy is not a git checkout"]}
    if runner is None:
        if not git_available():
            return {"checkout": True, "ok": False, "branch": "", "detached": False,
                    "dirty": [], "dirty_count": 0, "will_stash": False,
                    "reasons": ["git is not installed"]}

        def _runner(command: list[str], line_callback: LineCallback | None = None
                    ) -> tuple[int, str]:
            return run_git(command, line_callback, cwd=root)

        runner = _runner
    try:
        status = _step(["git", "status", "--porcelain", "--untracked-files=no"], runner,
                       "Reading the checkout")
        branch = _step(["git", "rev-parse", "--abbrev-ref", "HEAD"], runner,
                       "Reading the current branch").strip()
    except UpdateError as error:
        return {"checkout": True, "ok": False, "branch": "", "detached": False,
                "dirty": [], "dirty_count": 0, "will_stash": False,
                "reasons": [str(error)]}
    dirty = [line[3:].strip() for line in status.splitlines()
             if line.strip() and not line.startswith("??")]
    detached = branch == "HEAD"
    reasons = []
    if detached:
        reasons.append("detached HEAD")
    return {"checkout": True, "ok": not reasons, "branch": branch,
            "detached": detached, "dirty": dirty[:20], "dirty_count": len(dirty),
            "will_stash": bool(dirty), "reasons": reasons}


def apply_update(root: Path | str | None = None, runner: Runner | None = None,
                 on_line: LineCallback | None = None,
                 on_step: Callable[[int, str], None] | None = None) -> dict:
    """Fast-forward the checkout to the latest release, preserving local work.

    Tracked changes are stashed first and re-applied after the fast-forward, so
    a working tree with edits updates seamlessly.  If the restore conflicts
    with the new release the update still succeeds and the changes stay in
    ``git stash`` with an actionable warning.  Untracked files are left alone;
    git aborts rather than overwrite one.
    """
    root = Path(root or repository_root()).resolve()
    if not is_git_checkout(root):
        raise UpdateError(
            f"This copy is not a git checkout; download the new release from {RELEASES_URL}."
        )
    if runner is None:
        if not git_available():
            raise UpdateError(
                "git is not installed; install git and try again, or download the release."
            )

        def _runner(command: list[str], line_callback: LineCallback | None = None) -> tuple[int, str]:
            return run_git(command, line_callback, cwd=root)

        runner = _runner

    report = on_line or (lambda line: None)
    step = on_step or (lambda index, label: None)
    previous = local_version(root)

    step(1, "Checking the checkout")
    status = _step(["git", "status", "--porcelain", "--untracked-files=no"], runner,
                   "Checking the checkout", report)
    branch = _step(["git", "rev-parse", "--abbrev-ref", "HEAD"], runner,
                   "Reading the current branch", report).strip()
    if branch == "HEAD":
        raise UpdateError(
            "This checkout is on a detached HEAD. Switch to a branch "
            "(git switch main) and try again."
        )
    dirty = any(line.strip() for line in status.splitlines())
    stashed = False
    if dirty:
        step(1, "Saving local changes")
        stash_message = f"Mariana Studio autostash {time.strftime('%Y-%m-%d %H:%M:%S')}"
        output = _step(["git", "stash", "push", "-m", stash_message], runner,
                       "Saving local changes", report)
        # A race can make the tree clean between status and stash.  In that
        # case git exits 0 without creating a stash; popping then would restore
        # an unrelated older stash.
        stashed = "no local changes to save" not in output.lower()

    try:
        step(2, "Fetching the latest release")
        _step(["git", "fetch", "--tags", "--prune", "origin"], runner,
              "Fetching from GitHub", report)

        step(3, "Fast-forwarding to the latest release")
        merge_output = _step(["git", "merge", "--ff-only", f"origin/{branch}"], runner,
                             "Updating the checkout", report)
    except BaseException:
        # A failed or cancelled update (including Ctrl+C and a cancelled Studio
        # job) must not leave the user's work hidden in the stash.
        if stashed:
            step(3, "Restoring local changes")
            code, output = _restore_stash(runner, report)
            if code != 0:
                detail = _detail(output)
                raise UpdateError(
                    "The update failed and your local changes could not be restored "
                    "automatically. They are saved in git stash; run `git stash list` "
                    "and restore them by hand."
                    + (f"\n{detail}" if detail else "")
                ) from None
        raise

    restored = True
    warning = ""
    if stashed:
        step(3, "Restoring local changes")
        code, output = _restore_stash(runner, report)
        if code != 0:
            restored = False
            detail = _detail(output)
            warning = (
                "The new release is installed, but your local changes conflict with it "
                "and could not be re-applied. They are safe in git stash: run "
                "`git stash list` and restore them by hand."
                + (f"\n{detail}" if detail else "")
            )

    current = local_version(root)
    # A local edit to VERSION.txt is stashed and may be restored after the
    # fast-forward, leaving the on-disk version unchanged even though new code
    # is installed.  The merge output is the authoritative signal in that case.
    updated = current != previous or bool(_FAST_FORWARD.search(merge_output))
    outcome = {
        "previous_version": previous,
        "version": current,
        "branch": branch,
        "updated": updated,
        "restart_required": updated,
        "stashed": stashed,
        "restored": restored,
    }
    if warning:
        outcome["warning"] = warning
    return outcome


# ---------------------------------------------------------------------------
# CLI (reached before PyTorch is imported)
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """``mariana update [--check]``; returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="mariana update",
        description="Compare this checkout with the latest GitHub release and update it with git.",
    )
    parser.add_argument("--check", action="store_true",
                        help="only report whether a newer release exists")
    parser.add_argument("--timeout", type=float, default=NETWORK_TIMEOUT,
                        help="seconds to wait for GitHub (default: 10)")
    args = parser.parse_args(argv)

    root = repository_root()
    current = local_version(root)
    print(f"Mariana {current} (local)")
    print(f"Checking {RELEASES_URL}…")
    try:
        result = check_for_update(root, timeout=args.timeout)
    except KeyboardInterrupt:
        print("\nUpdate check cancelled.")
        return 130
    if result["error"]:
        print(f"Update check failed: {result['error']}")
        return 1

    release = result["release"] or {}
    if not result["update_available"]:
        latest = result.get("latest_version")
        if latest and is_newer(current, latest):
            print(f"{current} is newer than the latest published release ({latest}); "
                  "nothing to update.")
        else:
            print(f"Up to date: {current} is the latest release.")
        return 0

    print(f"New release: {release.get('version') or result['latest_version']} — {release.get('name', '')}".rstrip())
    if release.get("url"):
        print(release["url"])
    if args.check:
        print("Run `python mariana.py update` to install it.")
        return 0

    if not is_git_checkout(root):
        print("This copy is not a git checkout; download the release from the URL above.")
        return 1
    if not git_available():
        print("git is not installed; install git and try again, or download the release.")
        return 1

    print(f"Updating {root} with git…")
    try:
        outcome = apply_update(root, on_line=lambda line: print(f"  {line}"))
    except KeyboardInterrupt:
        print("\nUpdate cancelled.")
        return 130
    except UpdateError as error:
        print(f"Update failed: {error}")
        return 1

    print(f"Mariana is now {outcome['version']}.")
    warning = str(outcome.get("warning") or "").strip()
    if warning:
        print(f"Warning: {warning}")
    if not outcome.get("updated"):
        print("The checkout was already current; nothing to restart.")
        return 0
    print("Restart Mariana Studio (or any running Mariana process) to load the new code:")
    print("    python mariana.py studio")
    return 0


def packaged_main(argv: list[str] | None = None, *, app_source: Path | str,
                  work_directory: Path | str | None = None,
                  install_format: str | None = None,
                  environ=None, frozen: bool | None = None,
                  executable=None, fetch: Callable[..., dict] = fetch_latest_release,
                  runner: Runner | None = None) -> int:
    """``mstudio update`` for a packaged installation; returns an exit code."""
    parser = argparse.ArgumentParser(
        prog="mstudio update",
        description=("Compare this packaged build with the latest GitHub release "
                     "and update it in place."),
    )
    parser.add_argument("--check", action="store_true",
                        help="only report whether a newer release exists")
    parser.add_argument("--timeout", type=float, default=NETWORK_TIMEOUT,
                        help="seconds to wait for GitHub (default: 10)")
    args = parser.parse_args(argv)

    root = Path(app_source)
    current = local_version(root)
    print(f"Mariana {current} (local)")
    print(f"Checking {RELEASES_URL}…")
    try:
        result = check_for_update(root, timeout=args.timeout, fetch=fetch)
    except KeyboardInterrupt:
        print("\nUpdate check cancelled.")
        return 130
    if result["error"]:
        print(f"Update check failed: {result['error']}")
        return 1

    release = result["release"] or {}
    if not result["update_available"]:
        latest = result.get("latest_version")
        if latest and is_newer(current, latest):
            print(f"{current} is newer than the latest published release ({latest}); "
                  "nothing to update.")
        else:
            print(f"Up to date: {current} is the latest release.")
        return 0

    version = release.get("version") or result["latest_version"]
    print(f"New release: {version} — {release.get('name', '')}".rstrip())
    if release.get("url"):
        print(release["url"])
    details = install_details(install_format=install_format, environ=environ,
                              frozen=frozen, executable=executable)
    plan = packaged_preflight(release, details=details)
    if not plan.get("ok"):
        reasons = "; ".join(plan.get("reasons") or ["this build cannot update in place"])
        print(f"This {details['format']} build cannot update automatically: {reasons}.")
        return 1
    if args.check:
        print(f"Run `mstudio update` to install {plan.get('asset')}.")
        return 0

    print(f"Updating the {details['format']} build with {plan['asset']}…")
    try:
        outcome = apply_packaged_update(
            root, release, plan=plan, work_directory=work_directory,
            environ=environ, frozen=frozen, executable=executable,
            timeout=args.timeout,
            on_line=lambda line: print(f"  {line}"),
            on_step=lambda index, label: print(f"[{index}/3] {label}…"),
            runner=runner)
    except KeyboardInterrupt:
        print("\nUpdate cancelled.")
        return 130
    except UpdateError as error:
        print(f"Update failed: {error}")
        return 1

    print(f"Mariana is now {outcome['version']} ({outcome['format']}).")
    warning = str(outcome.get("warning") or "").strip()
    if warning:
        print(f"Warning: {warning}")
    if not outcome.get("updated"):
        print("The installation was already current; nothing to restart.")
        return 0
    print("Restart Mariana Studio to load the new version:")
    print("    flatpak run " + FLATPAK_APP_ID
          if outcome["format"] == "flatpak" else "    mstudio")
    return 0


if __name__ == "__main__":  # pragma: no cover - the wrapper calls main()
    sys.exit(main())
