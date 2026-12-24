"""Packaging helpers for the ``mstudio`` launcher: metadata, layouts and installs.

The functions here are pure standard library so they run in tests without
PyInstaller, Flatpak or a network connection.  ``packages/build.py`` orchestrates
the builds and ``packages/install.py`` performs per-user installs; both call
these helpers so the desktop entry, AppStream metadata, bundle layouts and
install locations stay identical across Linux, macOS and Windows.
"""

from __future__ import annotations

import json
import os
import platform
import shlex
import shutil
import struct
import time
import xml.sax.saxutils
from pathlib import Path

from .mstudio import (
    APP_ID,
    COMMAND,
    DISPLAY_NAME,
    default_data_root,
    home_directory,
    platform_name,
    read_version,
)

REPOSITORY_URL = "https://github.com/CYFARE/Mariana-Studio"
ISSUES_URL = f"{REPOSITORY_URL}/issues"
SUMMARY = "Local research and development studio for language models"
DESCRIPTION = (
    "Train, fine-tune, chat with, automate and deploy language models from one "
    "local workspace: a compact hybrid diffusion-autoregressive trainer, a coding "
    "IDE with sandboxed agents, skills, team rooms and GGUF/ONNX export."
)
DESKTOP_CATEGORIES = "Development;IDE;"
METADATA_LICENSE = "CC0-1.0"
PROJECT_LICENSE = "AGPL-3.0-only"
FLATPAK_RUNTIME_VERSION = "25.08"
APP_BUNDLE = "mstudio.app"
INSTALL_RECORD = ".mstudio-install.json"

_APP_ENTRIES = ("VERSION.txt", "LICENSE", "README.md")


class PackagingError(RuntimeError):
    """A package could not be staged or installed; the message says what to do."""


# ---------------------------------------------------------------------------
# Versions, identity and asset lookups
# ---------------------------------------------------------------------------
def repository_root() -> Path:
    """The checkout that contains this package."""
    return Path(__file__).resolve().parents[1]


def version(root: Path | str | None = None) -> str:
    """The release version from ``VERSION.txt`` or the package."""
    return read_version(root)


def architecture(machine: str | None = None) -> str:
    """Normalise a CPU architecture name to ``x86_64``, ``aarch64`` or ``x86``."""
    text = (platform.machine() if machine is None else machine).lower()
    mapping = {
        "x86_64": "x86_64", "amd64": "x86_64", "x64": "x86_64",
        "aarch64": "aarch64", "arm64": "aarch64",
        "i386": "x86", "i486": "x86", "i586": "x86", "i686": "x86", "x86": "x86",
    }
    return mapping.get(text, text or "unknown")


def bundle_name(version_text: str | None = None, platform: str | None = None,
                arch: str | None = None) -> str:
    """The release artifact base name, e.g. ``mstudio-2.4.3-linux-x86_64``."""
    return f"{COMMAND}-{version_text or version()}-{platform_name(platform)}-{architecture(arch)}"


ASSET_EXTENSIONS = {
    "appimage": ".AppImage",
    "flatpak": ".flatpak",
    "macos": ".zip",
    "windows": ".zip",
    "binary": "",
}


def asset_name(version_text: str | None = None, install_format: str = "binary",
               platform: str | None = None, arch: str | None = None) -> str:
    """The release asset file name for one install format.

    The names match what ``packages/build.py`` writes into ``packages/dist`` and
    what the format-aware updater downloads from a GitHub release.
    """
    fmt = str(install_format or "binary").strip().lower()
    if fmt not in ASSET_EXTENSIONS:
        raise PackagingError(
            f"unknown package format {install_format!r}; choose from "
            + ", ".join(sorted(ASSET_EXTENSIONS)))
    return bundle_name(version_text, platform, arch) + ASSET_EXTENSIONS[fmt]


def asset_paths(root: Path | str | None = None) -> dict[str, Path]:
    """The committed package assets (icon PNG and SVG)."""
    base = Path(root or repository_root())
    assets = base / "packages" / "assets"
    return {"png": assets / "mstudio.png", "svg": assets / "mstudio.svg"}


def icon_paths(root: Path | str | None = None) -> dict[str, Path]:
    """Icons to package, falling back to the Studio web icons if assets are absent."""
    base = Path(root or repository_root())
    assets = asset_paths(base)
    web = base / "mariana" / "studio" / "web" / "img"
    png = assets["png"] if assets["png"].is_file() else web / "icon-512.png"
    svg = assets["svg"] if assets["svg"].is_file() else web / "favicon.svg"
    small = web / "icon-192.png" if (web / "icon-192.png").is_file() else png
    tiny = web / "icon-180.png" if (web / "icon-180.png").is_file() else small
    return {"png": png, "svg": svg, "small": small, "tiny": tiny}


# ---------------------------------------------------------------------------
# App source staging
# ---------------------------------------------------------------------------
def app_files(root: Path | str | None = None) -> list[Path]:
    """Every repository file the packaged app needs, relative to ``root``."""
    base = Path(root or repository_root())
    files: list[Path] = []
    for name in _APP_ENTRIES:
        if (base / name).is_file():
            files.append(Path(name))
    files.extend(Path(path.name) for path in sorted(base.glob("requirements*.txt")))
    package = base / "mariana"
    if not package.is_dir():
        raise PackagingError(
            f"{package} is missing; run packaging from the Mariana Studio checkout.")
    for path in sorted(package.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(base)
        if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.name == ".DS_Store":
            continue
        files.append(relative)
    return files


def stage_app(root: Path | str | None = None, destination: Path | str = ".") -> Path:
    """Copy the runnable app source (package, requirements, guide files)."""
    base = Path(root or repository_root())
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    for relative in app_files(base):
        source = base / relative
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, output)
    return target


# ---------------------------------------------------------------------------
# Desktop, AppStream, macOS plist and launcher text
# ---------------------------------------------------------------------------
def _single_line(value: str) -> str:
    return " ".join(str(value).splitlines()).strip()


def _desktop_exec(path: str | None) -> str:
    if not path:
        return COMMAND
    text = str(path)
    if any(character.isspace() for character in text) or '"' in text:
        return '"' + text.replace('"', '\\"') + '"'
    return text


def render_desktop_entry(version_text: str | None = None, *,
                         exec_path: str | None = None) -> str:
    """The freedesktop ``.desktop`` entry shared by installers and AppImage."""
    ver = _single_line(version_text or version())
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        f"Name={DISPLAY_NAME}",
        "GenericName=AI Research Studio",
        f"Comment={SUMMARY}",
        f"Exec={_desktop_exec(exec_path)}",
        f"Icon={APP_ID}",
        "Terminal=false",
        f"Categories={DESKTOP_CATEGORIES}",
        "Keywords=AI;LLM;Language Models;Training;Fine-tuning;Agents;IDE;",
        "StartupNotify=true",
        f"X-AppImage-Version={ver}",
    ]
    return "\n".join(lines) + "\n"


def render_metainfo(version_text: str | None = None,
                    release_date: str | None = None) -> str:
    """The AppStream ``metainfo.xml`` document for software centers and Flatpak."""
    ver = _single_line(version_text or version())
    date = release_date or time.strftime("%Y-%m-%d", time.gmtime())
    escape = xml.sax.saxutils.escape
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<component type="desktop-application">\n'
        f"  <id>{APP_ID}</id>\n"
        f"  <name>{escape(DISPLAY_NAME)}</name>\n"
        f"  <summary>{escape(SUMMARY)}</summary>\n"
        f"  <metadata_license>{METADATA_LICENSE}</metadata_license>\n"
        f"  <project_license>{PROJECT_LICENSE}</project_license>\n"
        '  <developer id="com.cyfare">\n'
        "    <name>CYFARE</name>\n"
        "  </developer>\n"
        f'  <url type="homepage">{escape(REPOSITORY_URL)}</url>\n'
        f'  <url type="bugtracker">{escape(ISSUES_URL)}</url>\n'
        f'  <launchable type="desktop-id">{APP_ID}.desktop</launchable>\n'
        "  <provides>\n"
        f"    <binary>{COMMAND}</binary>\n"
        "  </provides>\n"
        "  <supports>\n"
        "    <control>pointing</control>\n"
        "    <control>keyboard</control>\n"
        "  </supports>\n"
        '  <content_rating type="oars-1.1"/>\n'
        "  <description>\n"
        f"    <p>{escape(DESCRIPTION)}</p>\n"
        "  </description>\n"
        "  <releases>\n"
        f'    <release version="{escape(ver)}" date="{escape(date)}"/>\n'
        "  </releases>\n"
        "</component>\n"
    )


def render_info_plist(version_text: str | None = None) -> str:
    """The macOS ``Info.plist`` for the ``mstudio.app`` bundle."""
    ver = _single_line(version_text or version())
    escape = xml.sax.saxutils.escape
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>CFBundleDevelopmentRegion</key><string>en</string>\n"
        f"  <key>CFBundleDisplayName</key><string>{escape(DISPLAY_NAME)}</string>\n"
        f"  <key>CFBundleExecutable</key><string>{COMMAND}</string>\n"
        "  <key>CFBundleIconFile</key><string>mstudio.icns</string>\n"
        f"  <key>CFBundleIdentifier</key><string>{APP_ID}</string>\n"
        "  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>\n"
        f"  <key>CFBundleName</key><string>{escape(DISPLAY_NAME)}</string>\n"
        "  <key>CFBundlePackageType</key><string>APPL</string>\n"
        f"  <key>CFBundleShortVersionString</key><string>{escape(ver)}</string>\n"
        f"  <key>CFBundleVersion</key><string>{escape(ver)}</string>\n"
        "  <key>LSApplicationCategoryType</key>"
        "<string>public.app-category.developer-tools</string>\n"
        "  <key>LSMinimumSystemVersion</key><string>11.0</string>\n"
        "  <key>NSHighResolutionCapable</key><true/>\n"
        "  <key>NSHumanReadableCopyright</key><string>AGPL-3.0 · CYFARE</string>\n"
        "</dict>\n"
        "</plist>\n"
    )


def render_appimage_apprun() -> str:
    """The AppImage ``AppRun``: point the launcher at the bundled app source."""
    return (
        "#!/bin/sh\n"
        "# AppImage entry point: point the launcher at the bundled app source.\n"
        'HERE="$(dirname "$(readlink -f "$0")")"\n'
        'export MARIANA_APP_ROOT="$HERE/usr/lib/mstudio/app"\n'
        'exec "$HERE/usr/bin/mstudio" "$@"\n'
    )


def render_flatpak_wrapper() -> str:
    """The Flatpak command wrapper; ``/app`` is read-only at runtime."""
    return (
        "#!/bin/sh\n"
        "# Flatpak /app is read-only; mstudio prepares its runtime under\n"
        "# $XDG_DATA_HOME/mstudio (inside ~/.var/app) on first launch.\n"
        "export MARIANA_APP_ROOT=/app/lib/mstudio/app\n"
        "export PYTHONPATH=/app/lib/mstudio/app\n"
        'exec /usr/bin/python3 -m mariana.mstudio "$@"\n'
    )


def render_flatpak_manifest(runtime_version: str = FLATPAK_RUNTIME_VERSION) -> str:
    """The Flatpak manifest for a staged ``files/`` directory."""
    return f"""app-id: {APP_ID}
runtime: org.freedesktop.Platform
runtime-version: '{runtime_version}'
sdk: org.freedesktop.Sdk
command: {COMMAND}
finish-args:
  - --share=ipc
  - --share=network
  - --socket=wayland
  - --socket=fallback-x11
  - --socket=pulseaudio
  - --device=dri
  - --filesystem=home
  # Self-update installs the newer .flatpak bundle for this user and relaunches
  # through the host flatpak command (flatpak-spawn --host).
  - --talk-name=org.freedesktop.Flatpak
  # Studio serves http://127.0.0.1:8765; sharing the network namespace keeps
  # that loopback URL reachable from the host browser and local model servers.
modules:
  - name: mariana-studio
    buildsystem: simple
    build-commands:
      - install -Dm755 mstudio-wrapper.sh /app/bin/{COMMAND}
      - mkdir -p /app/lib/mstudio/app
      - cp -r app/. /app/lib/mstudio/app/
      - install -Dm644 {APP_ID}.desktop /app/share/applications/{APP_ID}.desktop
      - install -Dm644 {APP_ID}.metainfo.xml /app/share/metainfo/{APP_ID}.metainfo.xml
      - install -Dm644 mstudio.png /app/share/icons/hicolor/512x512/apps/{APP_ID}.png
      - install -Dm644 mstudio.svg /app/share/icons/hicolor/scalable/apps/{APP_ID}.svg
    sources:
      - type: dir
        path: files
"""


def render_source_launcher(checkout: Path | str, *, platform: str | None = None) -> str:
    """A tiny launcher that runs this checkout's ``mstudio`` command."""
    root = Path(checkout).resolve()
    system = platform_name(platform)
    if system == "windows":
        return (
            "@echo off\r\n"
            "setlocal\r\n"
            f'set "PYTHONPATH={root};%PYTHONPATH%"\r\n'
            "where py >nul 2>nul || goto try_python\r\n"
            "py -3 -m mariana.mstudio %*\r\n"
            "exit /b %errorlevel%\r\n"
            ":try_python\r\n"
            "where python >nul 2>nul || goto missing\r\n"
            "python -m mariana.mstudio %*\r\n"
            "exit /b %errorlevel%\r\n"
            ":missing\r\n"
            "echo mstudio: Python 3.10+ is required. Install Python and retry. 1>&2\r\n"
            "exit /b 127\r\n"
        )
    quoted = shlex.quote(str(root))
    return (
        "#!/bin/sh\n"
        "# Generated by packages/install.py --source: run mstudio from this checkout.\n"
        f"ROOT={quoted}\n"
        'if [ -n "${PYTHONPATH:-}" ]; then\n'
        '  PYTHONPATH="$ROOT:$PYTHONPATH"\n'
        "else\n"
        '  PYTHONPATH="$ROOT"\n'
        "fi\n"
        "export PYTHONPATH\n"
        'if command -v python3 >/dev/null 2>&1; then\n'
        '  exec python3 -m mariana.mstudio "$@"\n'
        "fi\n"
        'if command -v python >/dev/null 2>&1; then\n'
        '  exec python -m mariana.mstudio "$@"\n'
        "fi\n"
        'echo "mstudio: Python 3.10+ is required. Install Python and retry." >&2\n'
        "exit 127\n"
    )


# ---------------------------------------------------------------------------
# Icons (PNG-in-ICO and PNG-in-ICNS containers, no external tools)
# ---------------------------------------------------------------------------
def _png_size(payload: bytes) -> tuple[int, int]:
    if len(payload) < 24 or payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise PackagingError("the icon source is not a PNG image")
    width, height = struct.unpack(">II", payload[16:24])
    if width <= 0 or height <= 0:
        raise PackagingError("the PNG icon has zero dimensions")
    return int(width), int(height)


def make_ico(png_payloads: list[bytes]) -> bytes:
    """Build a Windows ``.ico`` with PNG-compressed entries."""
    if not png_payloads:
        raise PackagingError("an ICO needs at least one PNG image")
    entries = []
    payloads = []
    offset = 6 + 16 * len(png_payloads)
    for payload in png_payloads:
        width, height = _png_size(payload)
        entry_width = 0 if width >= 256 else width
        entry_height = 0 if height >= 256 else height
        entries.append(struct.pack(
            "<BBBBHHII", entry_width, entry_height, 0, 0, 1, 32, len(payload), offset))
        payloads.append(payload)
        offset += len(payload)
    header = struct.pack("<HHH", 0, 1, len(png_payloads))
    return header + b"".join(entries) + b"".join(payloads)


def make_icns(png_payload: bytes, chunk_type: str = "ic09") -> bytes:
    """Build a modern PNG-based macOS ``.icns`` (``ic09`` is 512×512)."""
    _png_size(png_payload)
    chunk = chunk_type.encode("ascii") + struct.pack(">I", 8 + len(png_payload)) + png_payload
    return b"icns" + struct.pack(">I", 8 + len(chunk)) + chunk


# ---------------------------------------------------------------------------
# Bundle staging
# ---------------------------------------------------------------------------
def _copy(source: Path, target: Path, *, mode: int | None = None) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if mode is not None:
        target.chmod(mode)
    return target


def _write(path: Path, text: str, *, mode: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mode is not None:
        path.chmod(mode)
    return path


def _fresh_directory(path: Path) -> Path:
    if path.exists():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True, exist_ok=True)
    return path


def stage_appimage(root: Path | str | None = None, destination: Path | str = ".",
                   binary: Path | str = "", *, version_text: str | None = None) -> Path:
    """Stage an AppDir with AppRun, desktop file, icon, AppStream data and app."""
    base = Path(root or repository_root())
    binary_path = Path(binary)
    if not binary_path.is_file():
        raise PackagingError(f"the mstudio binary {binary_path} does not exist; build it first")
    ver = version_text or version(base)
    appdir = _fresh_directory(Path(destination))
    stage_app(base, appdir / "usr" / "lib" / "mstudio" / "app")
    _copy(binary_path, appdir / "usr" / "bin" / "mstudio", mode=0o755)
    _write(appdir / "AppRun", render_appimage_apprun(), mode=0o755)
    desktop = render_desktop_entry(ver)
    _write(appdir / f"{APP_ID}.desktop", desktop, mode=0o644)
    _write(appdir / "usr" / "share" / "applications" / f"{APP_ID}.desktop", desktop, mode=0o644)
    icons = icon_paths(base)
    _copy(icons["png"], appdir / f"{APP_ID}.png")
    _copy(icons["png"], appdir / ".DirIcon")
    _copy(icons["png"], appdir / "usr" / "share" / "icons" / "hicolor" / "512x512"
           / "apps" / f"{APP_ID}.png")
    _copy(icons["svg"], appdir / "usr" / "share" / "icons" / "hicolor" / "scalable"
           / "apps" / f"{APP_ID}.svg")
    _write(appdir / "usr" / "share" / "metainfo" / f"{APP_ID}.metainfo.xml",
           render_metainfo(ver), mode=0o644)
    return appdir


def stage_flatpak(root: Path | str | None = None, destination: Path | str = ".",
                  *, version_text: str | None = None) -> Path:
    """Stage a Flatpak manifest plus its ``files/`` build source tree.

    Flatpak apps run on the freedesktop runtime, which already ships Python, so
    the bundle carries the app source and a launcher script rather than a
    host-built executable (host glibc would not match the runtime).
    """
    base = Path(root or repository_root())
    ver = version_text or version(base)
    destination_path = _fresh_directory(Path(destination))
    files = destination_path / "files"
    files.mkdir(parents=True, exist_ok=True)
    stage_app(base, files / "app")
    _write(files / "mstudio-wrapper.sh", render_flatpak_wrapper(), mode=0o755)
    _write(files / f"{APP_ID}.desktop", render_desktop_entry(ver), mode=0o644)
    _write(files / f"{APP_ID}.metainfo.xml", render_metainfo(ver), mode=0o644)
    icons = icon_paths(base)
    _copy(icons["png"], files / "mstudio.png")
    _copy(icons["svg"], files / "mstudio.svg")
    _write(destination_path / f"{APP_ID}.yml", render_flatpak_manifest(), mode=0o644)
    return destination_path


def stage_macos_bundle(root: Path | str | None = None, destination: Path | str = ".",
                       binary: Path | str = "", *,
                       version_text: str | None = None) -> Path:
    """Stage an ``mstudio.app`` bundle around the launcher executable."""
    base = Path(root or repository_root())
    binary_path = Path(binary)
    if not binary_path.is_file():
        raise PackagingError(f"the mstudio binary {binary_path} does not exist; build it first")
    ver = version_text or version(base)
    bundle = _fresh_directory(Path(destination))
    contents = bundle / "Contents"
    (contents / "MacOS").mkdir(parents=True, exist_ok=True)
    (contents / "Resources").mkdir(parents=True, exist_ok=True)
    _copy(binary_path, contents / "MacOS" / "mstudio", mode=0o755)
    _write(contents / "Info.plist", render_info_plist(ver), mode=0o644)
    icons = icon_paths(base)
    (contents / "Resources" / "mstudio.icns").write_bytes(
        make_icns(icons["png"].read_bytes()))
    _copy(icons["png"], contents / "Resources" / "mstudio.png")
    return bundle


def stage_windows_bundle(root: Path | str | None = None, destination: Path | str = ".",
                         binary: Path | str = "", *,
                         version_text: str | None = None) -> Path:
    """Stage a portable Windows folder containing ``mstudio.exe``."""
    del root, version_text  # kept in the signature so every stage_* helper matches
    binary_path = Path(binary)
    if not binary_path.is_file():
        raise PackagingError(f"the mstudio binary {binary_path} does not exist; build it first")
    folder = _fresh_directory(Path(destination))
    _copy(binary_path, folder / "mstudio.exe", mode=0o755)
    return folder


# ---------------------------------------------------------------------------
# Per-user install locations and install/uninstall
# ---------------------------------------------------------------------------
def install_paths(platform: str | None = None,
                  environ=None) -> dict[str, Path | None]:
    """Per-user install destinations for the current platform."""
    env = os.environ if environ is None else environ
    system = platform_name(platform)
    home = home_directory(env)
    if system == "windows":
        local = env.get("LOCALAPPDATA")
        base = Path(local) if local else home / "AppData" / "Local"
        root = base / "Programs" / "mstudio"
        bin_dir = root / "bin"
        executable = bin_dir / "mstudio.exe"
        return {
            "root": root, "binary": executable, "bin": executable, "bin_dir": bin_dir,
            "launcher_cmd": bin_dir / "mstudio.cmd", "app_bundle": None,
            "desktop": None, "icon": None, "icon_scalable": None, "metainfo": None,
        }
    if system == "macos":
        bundle = home / "Applications" / APP_BUNDLE
        bin_dir = home / ".local" / "bin"
        return {
            "root": bundle, "binary": bundle / "Contents" / "MacOS" / "mstudio",
            "bin": bin_dir / "mstudio", "bin_dir": bin_dir, "launcher_cmd": None,
            "app_bundle": bundle, "desktop": None, "icon": None,
            "icon_scalable": None, "metainfo": None,
        }
    data = default_data_root(system, env)
    xdg_bin = env.get("XDG_BIN_HOME")
    if xdg_bin and Path(xdg_bin).is_absolute():
        bin_dir = Path(xdg_bin)
    else:
        bin_dir = home / ".local" / "bin"
    if env.get("XDG_DATA_HOME") and Path(env["XDG_DATA_HOME"]).is_absolute():
        xdg_data = Path(env["XDG_DATA_HOME"])
    else:
        xdg_data = home / ".local" / "share"
    return {
        "root": data, "binary": data / "bin" / "mstudio",
        "bin": bin_dir / "mstudio", "bin_dir": bin_dir, "launcher_cmd": None,
        "app_bundle": None,
        "desktop": xdg_data / "applications" / f"{APP_ID}.desktop",
        "icon": xdg_data / "icons" / "hicolor" / "512x512" / "apps" / f"{APP_ID}.png",
        "icon_scalable": xdg_data / "icons" / "hicolor" / "scalable" / "apps"
        / f"{APP_ID}.svg",
        "metainfo": xdg_data / "metainfo" / f"{APP_ID}.metainfo.xml",
    }


def _record_path(environ=None, platform: str | None = None) -> Path:
    return default_data_root(platform, environ) / INSTALL_RECORD


def _read_record(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}



def _windows_path_change(directory: Path, *, remove: bool, say, dry_run: bool) -> None:
    """Add or remove one directory from the user PATH on Windows."""
    action = "remove from" if remove else "add to"
    say(f"{action[0].upper()}{action[1:]} user PATH: {directory}")
    if dry_run:
        return
    if os.name != "nt":
        say("Skipping the Windows PATH update on this platform.")
        return
    try:
        import winreg

        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment", 0,
                             winreg.KEY_READ | winreg.KEY_SET_VALUE)
    except OSError as error:
        say(f"Warning: could not open the user Environment key ({error}); add "
            f"{directory} to PATH yourself.")
        return
    try:
        try:
            value, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            value, kind = "", winreg.REG_EXPAND_SZ
        parts = [item for item in str(value).split(";") if item.strip()]
        target = str(directory)
        present = any(Path(item).resolve() == Path(target).resolve() for item in parts)
        if remove:
            kept = [item for item in parts
                    if Path(item).resolve() != Path(target).resolve()]
            if len(kept) == len(parts):
                return
            parts = kept
        else:
            if present:
                return
            parts.append(target)
        winreg.SetValueEx(key, "Path", 0, kind or winreg.REG_EXPAND_SZ, ";".join(parts))
    except OSError as error:
        say(f"Warning: could not update the user PATH ({error}); add {directory} "
            "to PATH yourself.")
        return
    finally:
        winreg.CloseKey(key)
    try:
        import ctypes

        ctypes.windll.user32.SendMessageTimeoutW(
            0xFFFF, 0x001A, 0, "Environment", 0x0002, 5000, None)
    except Exception:  # noqa: BLE001 - notifying open shells is best effort
        pass


def _source_mode_file(paths: dict[str, Path | None], platform: str) -> Path | None:
    return paths["launcher_cmd"] if platform == "windows" else paths["bin"]


def install(binary: Path | str | None = None, *, checkout: Path | str | None = None,
            version_text: str | None = None, platform: str | None = None,
            environ=None, desktop: bool = True, dry_run: bool = False,
            log=None) -> dict:
    """Install ``mstudio`` for the current user.

    Supply ``binary`` for a standalone install or ``checkout`` for a thin
    launcher that runs the checkout directly.  With ``dry_run`` the planned
    actions are returned and nothing is written.
    """
    env = os.environ if environ is None else environ
    system = platform_name(platform)
    paths = install_paths(system, env)
    say = log if log is not None else print
    actions: list[str] = []
    ver = version_text or version(checkout)

    def note(message: str) -> None:
        actions.append(message)
        say(message)

    def ensure_parent(path: Path) -> None:
        if not dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write_text(path: Path, text: str, mode: int | None = None) -> None:
        note(f"write {path}")
        if dry_run:
            return
        ensure_parent(path)
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(text, encoding="utf-8", newline="")
        if mode is not None:
            temporary.chmod(mode)
        os.replace(temporary, path)

    def copy_file(source: Path, target: Path, mode: int | None = None) -> None:
        note(f"copy {source} -> {target}")
        if dry_run:
            return
        ensure_parent(target)
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        shutil.copy2(source, temporary)
        if mode is not None:
            temporary.chmod(mode)
        os.replace(temporary, target)

    def link(target: Path, link_path: Path) -> None:
        note(f"link {link_path} -> {target}")
        if dry_run:
            return
        ensure_parent(link_path)
        temporary = link_path.with_name(link_path.name + f".{os.getpid()}.tmp")
        try:
            if temporary.exists() or temporary.is_symlink():
                temporary.unlink()
            os.symlink(str(target), str(temporary))
            os.replace(temporary, link_path)
        except OSError:
            # Filesystems without symlinks: fall back to a tiny shell wrapper.
            temporary.write_text(
                f'#!/bin/sh\nexec {shlex.quote(str(target))} "$@"\n', encoding="utf-8")
            temporary.chmod(0o755)
            os.replace(temporary, link_path)

    files: list[str] = []
    mode = "source" if binary is None and checkout is not None else "binary"
    if binary is None and checkout is None:
        raise PackagingError("install needs a binary or a checkout directory")
    if binary is not None:
        source_binary = Path(binary).expanduser()
        if not source_binary.exists():
            raise PackagingError(
                f"the mstudio binary {source_binary} does not exist; build it with "
                "`python packages/build.py binary` or pass --source.")

    if mode == "source":
        checkout_path = Path(checkout).expanduser().resolve()
        launcher = render_source_launcher(checkout_path, platform=system)
        target = _source_mode_file(paths, system)
        if target is None:
            raise PackagingError("no launcher location is defined for this platform")
        write_text(target, launcher, 0o755)
        files.append(str(target))
        if system == "windows":
            _windows_path_change(paths["bin_dir"], remove=False, say=say, dry_run=dry_run)
        if desktop and system not in {"windows", "macos"}:
            _install_linux_desktop(paths, ver, str(target), copy_file, write_text, files)
    else:
        source_binary = Path(binary).expanduser()
        if system == "windows":
            copy_file(source_binary, paths["binary"], 0o755)
            files.append(str(paths["binary"]))
            _windows_path_change(paths["bin_dir"], remove=False, say=say, dry_run=dry_run)
        elif system == "macos":
            bundle = paths["app_bundle"]
            if source_binary.is_dir():
                note(f"copy {source_binary} -> {bundle}")
                if not dry_run:
                    if bundle.exists():
                        shutil.rmtree(bundle)
                    bundle.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(source_binary, bundle)
            else:
                note(f"stage {bundle} around {source_binary}")
                if not dry_run:
                    stage_macos_bundle(repository_root(), bundle, source_binary,
                                       version_text=ver)
            files.append(str(bundle))
            link(paths["binary"], paths["bin"])
            files.append(str(paths["bin"]))
        else:
            copy_file(source_binary, paths["binary"], 0o755)
            files.append(str(paths["binary"]))
            link(paths["binary"], paths["bin"])
            files.append(str(paths["bin"]))
            if desktop:
                _install_linux_desktop(paths, ver, str(paths["bin"]),
                                       copy_file, write_text, files)

    record = {
        "version": ver, "platform": system, "mode": mode,
        "installed_at": time.time(), "files": files,
    }
    write_text(_record_path(env, system), json.dumps(record, indent=2) + "\n", 0o644)
    if system == "windows" and not dry_run:
        note("Open a new terminal for the PATH change to take effect.")
    path_dir = paths["bin_dir"]
    if path_dir is not None and system != "windows":
        if str(path_dir) not in str(env.get("PATH", "")).split(os.pathsep):
            note(f"Add {path_dir} to PATH if it is not already there.")
    return {"platform": system, "mode": mode, "dry_run": dry_run,
            "actions": actions, "record": record,
            "paths": {key: str(value) for key, value in paths.items() if value is not None}}


def _install_linux_desktop(paths: dict[str, Path | None], version_text: str,
                           exec_path: str, copy_file, write_text,
                           files: list[str]) -> None:
    """Write the desktop entry, icon and AppStream metadata for a user install."""
    icons = icon_paths()
    desktop = paths.get("desktop")
    icon = paths.get("icon")
    scalable = paths.get("icon_scalable")
    metainfo = paths.get("metainfo")
    if desktop is not None:
        write_text(desktop, render_desktop_entry(version_text, exec_path=exec_path), 0o644)
        files.append(str(desktop))
    if icon is not None and icons["png"].is_file():
        copy_file(icons["png"], icon, 0o644)
        files.append(str(icon))
    if scalable is not None and icons["svg"].is_file():
        copy_file(icons["svg"], scalable, 0o644)
        files.append(str(scalable))
    if metainfo is not None:
        write_text(metainfo, render_metainfo(version_text), 0o644)
        files.append(str(metainfo))


def uninstall(*, platform: str | None = None, environ=None,
              dry_run: bool = False, log=None) -> dict:
    """Remove a per-user install, keeping user data and the prepared runtime."""
    env = os.environ if environ is None else environ
    system = platform_name(platform)
    paths = install_paths(system, env)
    say = log if log is not None else print
    record_path = _record_path(env, system)
    record = _read_record(record_path)
    recorded = record.get("files") if isinstance(record.get("files"), list) else []
    recorded_paths = {str(item) for item in recorded}
    removed: list[str] = []
    kept: list[str] = []

    def ours(path: Path) -> bool:
        if str(path) in recorded_paths:
            return True
        if path.is_symlink():
            try:
                target = Path(os.readlink(path))
            except OSError:
                return False
            return paths["binary"] is not None and target == paths["binary"]
        return False

    def remove_file(path: Path, *, only_if_ours: bool = False) -> None:
        exists = path.is_symlink() or path.exists()
        if not exists:
            return
        if only_if_ours and not ours(path):
            say(f"kept {path} (it was not installed by mstudio)")
            kept.append(str(path))
            return
        say(f"remove {path}")
        removed.append(str(path))
        if dry_run:
            return
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as error:
            say(f"Warning: could not remove {path}: {error}")

    for item in recorded:
        path = Path(str(item))
        if system == "windows":
            remove_file(path)
        elif path == paths.get("bin"):
            remove_file(path, only_if_ours=True)
        else:
            remove_file(path)

    # Remove any well-known destinations even when no record survived.
    for key in ("desktop", "icon", "icon_scalable", "metainfo"):
        path = paths.get(key)
        if path is not None:
            remove_file(path)
    if system == "windows":
        program = paths.get("root")
        if program is not None and program.exists():
            remove_file(program)
        _windows_path_change(paths["bin_dir"], remove=True, say=say, dry_run=dry_run)
    if system == "macos":
        bundle = paths.get("app_bundle")
        if bundle is not None:
            remove_file(bundle)
        remove_file(paths["bin"], only_if_ours=True)
    else:
        remove_file(paths["bin"], only_if_ours=True)
        remove_file(paths["binary"])
    if record_path.exists():
        say(f"remove {record_path}")
        removed.append(str(record_path))
        if not dry_run:
            try:
                record_path.unlink()
            except OSError:
                pass
    data_dir = default_data_root(system, env)
    if data_dir.exists():
        kept.append(str(data_dir))
        say(f"kept user data and runtime in {data_dir}")
    return {"platform": system, "dry_run": dry_run, "removed": removed, "kept": kept}


def install_status(*, platform: str | None = None, environ=None) -> dict:
    """Where ``mstudio`` is installed and which version the record names."""
    env = os.environ if environ is None else environ
    system = platform_name(platform)
    paths = install_paths(system, env)
    record = _read_record(_record_path(env, system))
    command = _source_mode_file(paths, system) if record.get("mode") == "source" \
        else paths.get("bin")
    installed = bool(command and Path(command).exists()) or bool(
        paths.get("binary") and Path(paths["binary"]).exists())
    return {
        "installed": installed,
        "platform": system,
        "version": record.get("version"),
        "mode": record.get("mode"),
        "command": str(command) if installed and command else "",
        "paths": {key: str(value) for key, value in paths.items() if value is not None},
    }


__all__ = [
    "APP_BUNDLE", "PackagingError", "app_files", "architecture",
    "asset_paths", "bundle_name", "install", "install_paths", "install_status",
    "icon_paths", "make_ico", "make_icns", "render_appimage_apprun", "render_desktop_entry",
    "render_flatpak_manifest", "render_flatpak_wrapper", "render_info_plist",
    "render_metainfo", "render_source_launcher", "repository_root", "stage_app",
    "stage_appimage", "stage_flatpak", "stage_macos_bundle", "stage_windows_bundle",
    "uninstall", "version",
]
