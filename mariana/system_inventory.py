"""Host inventory: operating system, hardware, display, PATH tools and Flatpaks.

One bounded, secret-free survey shared by Studio's system API, the coding
agent's prompt and the ``system.inspect`` ability.  Results are cached in memory
and persisted under ``agent-workspace/system-inventory.json`` so repeated turns,
budget previews and route calls do not rescan the filesystem or spawn package
tools.  This module is torch-free and never imports Studio or the agents.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from .workspace import ensure_workspace, read_json, write_json

INVENTORY_VERSION = 1
INVENTORY_FILE = "system-inventory.json"
MAX_PATH_DIRS = 96
MAX_PATH_ENTRIES = 40_000
MAX_TOOL_NAMES = 4_000
MAX_PATHS_PER_TOOL = 4
MAX_FLATPAK_APPS = 500
MAX_GPUS = 8
DEFAULT_TTL_SECONDS = 300.0
_MEMORY_TTL_SECONDS = 30.0
_COMMAND_TIMEOUT = 2.5
_FLATPAK_TIMEOUT = 4.0
_VENDOR_NAMES = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel", "0x13b5": "ARM",
                 "0x5143": "Qualcomm"}
_WINDOWS_SUFFIXES = (".exe", ".cmd", ".bat", ".com", ".ps1")
_NOTABLE_TOOLS = (
    "python3", "python", "pip3", "pip", "uv", "node", "npm", "pnpm", "yarn", "bun",
    "git", "gh", "docker", "podman", "make", "cmake", "gcc", "clang", "rustc", "cargo",
    "go", "java", "javac", "dotnet", "ruby", "php", "ffmpeg", "convert", "magick",
    "7z", "unzip", "tar", "curl", "wget", "ripgrep", "rg", "fd", "fzf", "jq", "tesseract",
    "flatpak", "snap", "brew", "winget", "pwsh", "powershell", "bash", "zsh", "fish",
    "vmrun", "taskkill",
)
_CACHE: dict = {"key": None, "at": 0.0, "value": None}
_CACHE_LOCK = threading.Lock()
_SECTIONS = ("overview", "system", "tools", "flatpaks", "all")


def _run(args: list[str], timeout: float = _COMMAND_TIMEOUT) -> str:
    """Run one bounded probe command; an absent or failing probe returns ``""``."""
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout if done.returncode == 0 else ""


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _os_release() -> dict:
    """Linux distribution facts from ``/etc/os-release``; other OSes get ``{}``."""
    path = Path("/etc/os-release")
    if not path.is_file():
        return {}
    facts: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" not in raw or raw.lstrip().startswith("#"):
                continue
            key, _sep, value = raw.partition("=")
            value = value.strip().strip('"').strip("'")
            if key.strip() in {"ID", "NAME", "VERSION", "VERSION_ID", "PRETTY_NAME"}:
                facts[key.strip().lower()] = value[:160]
    except OSError:
        return {}
    return facts


def _linux_cpuinfo() -> dict:
    """Model name and physical core count from ``/proc/cpuinfo`` when readable."""
    path = Path("/proc/cpuinfo")
    if not path.is_file():
        return {}
    model = ""
    cores: set[str] = set()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    for line in text.splitlines():
        key, _sep, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if key == "model name" and value and not model:
            model = value
        elif key == "hardware" and value and not model:
            model = value
        elif key == "processor" and value and not model:
            model = value
        elif key == "physical id" and value:
            cores.add(value)
    return {"model": model[:160], "physical_ids": len(cores)}


def _cpu_info() -> dict:
    logical = os.cpu_count() or 0
    model = ""
    physical = 0
    if sys.platform.startswith("linux"):
        facts = _linux_cpuinfo()
        model = str(facts.get("model") or "")
        try:
            # Count unique "core id" pairs per package as a cheap physical estimate.
            path = Path("/proc/cpuinfo")
            if path.is_file():
                cores: set[tuple[str, str]] = set()
                package = "0"
                core = ""
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    key, _sep, value = line.partition(":")
                    key = key.strip().lower()
                    value = value.strip()
                    if key == "physical id":
                        package = value
                    elif key == "core id":
                        core = value
                    elif not line.strip() and core:
                        cores.add((package, core))
                        core = ""
                if core:
                    cores.add((package, core))
                physical = len(cores)
        except OSError:
            physical = 0
    elif sys.platform == "darwin":
        sysctl = shutil.which("sysctl")
        if sysctl:
            model = _run([sysctl, "-n", "machdep.cpu.brand_string"], timeout=1.0).strip()
        try:
            physical = int(_run([sysctl, "-n", "hw.physicalcpu"], timeout=1.0).strip()) \
                if sysctl else 0
        except ValueError:
            physical = 0
    elif os.name == "nt":
        model = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "")
    return {
        "model": model.strip()[:160] or "unknown",
        "logical_cores": logical,
        "physical_cores": physical or logical,
    }


def _memory_info() -> dict:
    total = available = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            values: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                key, _sep, value = line.partition(":")
                parts = value.split()
                if parts and parts[0].isdigit():
                    values[key.strip()] = int(parts[0]) * 1024
            total = values.get("MemTotal", 0)
            available = values.get("MemAvailable", values.get("MemFree", 0))
        except OSError:
            total = available = 0
    if not total:
        try:
            page = os.sysconf("SC_PAGE_SIZE")
            pages = os.sysconf("SC_PHYS_PAGES")
            if page > 0 and pages > 0:
                total = int(page * pages)
            available = int(os.sysconf("SC_AVPHYS_PAGES") * page) if page > 0 else 0
        except (AttributeError, OSError, ValueError):
            total = available = 0
    return {"total_bytes": int(max(0, total)), "available_bytes": int(max(0, available))}


def _gpu_info() -> dict:
    """GPU names from ``nvidia-smi`` or Linux DRM metadata without loading a driver."""
    gpus: list[dict] = []
    source = "none"
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        output = _run([nvidia, "--query-gpu=name,memory.total,driver_version",
                       "--format=csv,noheader,nounits"])
        for line in output.splitlines():
            fields = [item.strip() for item in line.split(",")]
            if not fields or not fields[0]:
                continue
            memory = 0
            if len(fields) > 1:
                try:
                    memory = int(float(fields[1])) * 1024 * 1024
                except ValueError:
                    memory = 0
            gpus.append({
                "name": fields[0][:160], "vendor": "NVIDIA",
                "memory_bytes": memory,
                "driver": fields[2][:80] if len(fields) > 2 else "",
            })
        if gpus:
            source = "nvidia-smi"
    if not gpus and sys.platform.startswith("linux"):
        drm = Path("/sys/class/drm")
        try:
            cards = sorted(path for path in drm.glob("card[0-9]*") if "-" not in path.name)
        except OSError:
            cards = []
        for card in cards:
            device = card / "device"
            try:
                vendor_id = (device / "vendor").read_text(encoding="utf-8").strip().lower()
                device_id = (device / "device").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            vendor = _VENDOR_NAMES.get(vendor_id)
            if not vendor:
                continue
            gpus.append({
                "name": f"{vendor} GPU ({device_id or vendor_id})", "vendor": vendor,
                "memory_bytes": 0, "driver": "",
            })
            source = "sysfs"
    return {"gpus": gpus[:MAX_GPUS], "source": source}


def _display_info() -> dict:
    xdg = str(os.environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
    x11 = bool(os.environ.get("DISPLAY"))
    if sys.platform == "darwin":
        session = "macos"
    elif os.name == "nt":
        session = "windows"
    elif wayland or xdg == "wayland":
        session = "wayland"
    elif x11:
        session = "x11"
    else:
        session = "headless"
    return {
        "session": session, "x11": x11, "wayland": wayland,
        "xdg_session_type": xdg,
        "display_set": bool(x11 or wayland or session in {"macos", "windows"}),
    }


def _tool_key(name: str) -> str:
    """The command name a shell would resolve; Windows drops a known suffix."""
    if os.name == "nt":
        lower = name.lower()
        for suffix in _WINDOWS_SUFFIXES:
            if lower.endswith(suffix) and len(name) > len(suffix):
                return name[:-len(suffix)]
    return name


def _is_executable(path: Path, name: str) -> bool:
    try:
        if os.name == "nt":
            lower = name.lower()
            extensions = tuple(
                item.strip().lower()
                for item in (os.environ.get("PATHEXT") or ".EXE;.CMD;.BAT;.COM").split(";")
                if item.strip())
            return any(lower.endswith(extension) for extension in extensions)
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _path_directories(path_value: str | None = None) -> list[str]:
    raw = os.environ.get("PATH", "") if path_value is None else path_value
    directories: list[str] = []
    seen: set[str] = set()
    for entry in str(raw or "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if not entry:
            continue
        try:
            resolved = str(Path(entry).expanduser())
        except (OSError, RuntimeError):
            continue
        if resolved in seen or not os.path.isdir(resolved):
            continue
        seen.add(resolved)
        directories.append(resolved)
        if len(directories) >= MAX_PATH_DIRS:
            break
    return directories


def _flatpak_export_dirs() -> list[str]:
    """Directories where Flatpak exposes wrapped app binaries as commands."""
    directories = []
    for candidate in (
            Path.home() / ".local" / "share" / "flatpak" / "exports" / "bin",
            Path("/var/lib/flatpak/exports/bin")):
        try:
            if candidate.is_dir():
                directories.append(str(candidate))
        except OSError:
            continue
    return directories


def scan_path_tools(path_value: str | None = None,
                    include_flatpak_exports: bool = True) -> dict:
    """Map command names to executable paths from PATH and Flatpak exports.

    The first path is the one a shell resolves first.  Scanning is bounded in
    directories, entries and distinct names so a huge ``/usr/bin`` or PATH list
    stays cheap.
    """
    directories = _path_directories(path_value)
    extra_dirs = _flatpak_export_dirs() if include_flatpak_exports else []
    tools: dict[str, list[str]] = {}
    scanned = 0
    truncated = False

    def consider(directory: str) -> None:
        nonlocal scanned, truncated
        try:
            entries = sorted(os.scandir(directory), key=lambda item: item.name)
        except OSError:
            return
        for entry in entries:
            scanned += 1
            if scanned > MAX_PATH_ENTRIES:
                truncated = True
                return
            try:
                if not entry.is_file(follow_symlinks=True):
                    continue
            except OSError:
                continue
            name = entry.name
            if not _is_executable(Path(entry.path), name):
                continue
            key = _tool_key(name)
            existing = tools.get(key)
            if existing is None:
                if len(tools) >= MAX_TOOL_NAMES:
                    truncated = True
                    continue
                tools[key] = [entry.path]
            elif len(existing) < MAX_PATHS_PER_TOOL and entry.path not in existing:
                existing.append(entry.path)

    for directory in directories:
        consider(directory)
        if truncated:
            break
    if not truncated:
        for directory in extra_dirs:
            if directory in directories:
                continue
            consider(directory)
            if truncated:
                break

    ordered = {name: tools[name] for name in sorted(tools)}
    return {
        "tools": ordered,
        "count": len(ordered),
        "path_dirs": directories,
        "extra_dirs": extra_dirs,
        "scanned": scanned,
        "truncated": truncated,
    }


def scan_flatpaks() -> dict:
    """Installed Flatpak applications, or a clear note when Flatpak is absent."""
    binary = shutil.which("flatpak")
    if not binary:
        return {"available": False, "apps": [], "count": 0,
                "note": "flatpak is not installed on this host"}
    output = _run(
        [binary, "list", "--app",
         "--columns=application,name,version,branch,origin,installation"],
        timeout=_FLATPAK_TIMEOUT,
    )
    apps: list[dict] = []
    truncated = False
    for line in output.splitlines():
        if not line.strip():
            continue
        if len(apps) >= MAX_FLATPAK_APPS:
            truncated = True
            break
        if "\t" in line:
            fields = [item.strip() for item in line.rstrip("\n").split("\t")]
        else:
            fields = [item.strip() for item in re.split(r"\s{2,}", line.strip())]
        application = fields[0] if fields else ""
        if not application:
            continue
        record = {
            "id": application[:160],
            "name": fields[1] if len(fields) > 1 else application,
            "version": fields[2] if len(fields) > 2 else "",
            "branch": fields[3] if len(fields) > 3 else "",
            "origin": fields[4] if len(fields) > 4 else "",
            "installation": fields[5] if len(fields) > 5 else "",
        }
        apps.append(record)
    result = {
        "available": True, "apps": apps, "count": len(apps), "truncated": truncated,
        "note": "" if apps else "Flatpak is installed but no applications were reported",
    }
    if not output:
        result["note"] = "flatpak list returned no output; check the Flatpak installation"
    return result


def _system_info() -> dict:
    release = _os_release()
    python_info = {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "in_venv": sys.prefix != sys.base_prefix,
    }
    return {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version()[:160],
            "machine": platform.machine(),
            "id": release.get("id", ""),
            "name": release.get("name", ""),
            "distro_version": release.get("version_id", release.get("version", "")),
            "pretty": release.get("pretty_name", ""),
        },
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "python": python_info,
        "cpu": _cpu_info(),
        "memory": _memory_info(),
        "gpus": _gpu_info(),
    }


def _memory_ttl(ttl: float | None = None) -> float:
    return min(_MEMORY_TTL_SECONDS, float(ttl)) if ttl is not None else _MEMORY_TTL_SECONDS


def clear_cache() -> None:
    """Forget the in-process host probe (used by tests and explicit refreshes)."""
    with _CACHE_LOCK:
        _CACHE["key"] = None
        _CACHE["at"] = 0.0
        _CACHE["value"] = None


def _host_scan(include_flatpaks: bool = True, refresh: bool = False,
               ttl: float | None = None) -> dict:
    key = (
        os.environ.get("PATH", ""), os.environ.get("DISPLAY", ""),
        os.environ.get("WAYLAND_DISPLAY", ""), os.environ.get("XDG_SESSION_TYPE", ""),
        sys.platform, os.name, str(Path.home()), include_flatpaks,
    )
    now = time.monotonic()
    with _CACHE_LOCK:
        if (not refresh and _CACHE["value"] is not None and _CACHE["key"] == key
                and now - _CACHE["at"] < _memory_ttl(ttl)):
            # Callers build their own top-level dict and only read nested values;
            # deep-copying the large tool map on every prompt was a hot path.
            return dict(_CACHE["value"])
        value = {
            "system": _system_info(),
            "display": _display_info(),
            "tools": scan_path_tools(),
            "flatpaks": scan_flatpaks() if include_flatpaks else {
                "available": False, "apps": [], "count": 0,
                "note": "Flatpak discovery was skipped",
            },
        }
        _CACHE.update(key=key, at=now, value=value)
        return dict(value)


def inventory_path(root: Path | str) -> Path:
    """The persisted inventory location under Studio's runtime workspace."""
    return ensure_workspace(root) / INVENTORY_FILE


def load_inventory(root: Path | str, refresh: bool = False,
                   ttl: float = DEFAULT_TTL_SECONDS) -> dict:
    """Return the cached inventory, rescanning either in memory or to disk.

    ``refresh`` forces a new host probe and rewrites the persisted file.  A
    persisted file older than ``ttl`` seconds is rescanned; an unreadable or
    older-version file is ignored instead of failing the caller.
    """
    path = inventory_path(root)
    if not refresh:
        cached = read_json(path)
        if (isinstance(cached, dict) and cached.get("version") == INVENTORY_VERSION
                and time.time() - float(cached.get("generated_epoch") or 0) <= ttl):
            return cached
    value = _host_scan(refresh=refresh, ttl=ttl)
    now = time.time()
    result = {
        "version": INVENTORY_VERSION,
        "generated_at": _iso(now),
        "generated_epoch": now,
        "ttl_seconds": ttl,
        **value,
    }
    try:
        write_json(path, result)
    except OSError:
        pass
    return result


def _human_bytes(value) -> str:
    try:
        size = float(value or 0)
    except (TypeError, ValueError):
        return "0 B"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _os_label(system: dict) -> str:
    facts = system.get("os") if isinstance(system.get("os"), dict) else {}
    pretty = str(facts.get("pretty") or facts.get("name") or facts.get("system") or "unknown")
    return f"{pretty} ({facts.get('system') or 'unknown'} {facts.get('release') or ''})".strip()


def _matches_tool(name: str, paths: list, query: str) -> bool:
    needle = query.lower()
    if not needle:
        return True
    if needle in name.lower():
        return True
    return any(needle in str(path).lower() for path in paths)


def query_inventory(root: Path | str, section: str = "overview", query: str = "",
                    limit: int = 100, refresh: bool = False) -> dict:
    """A bounded slice of the inventory for the API and the agent ability."""
    section = str(section or "overview").strip().lower()
    if section not in _SECTIONS:
        raise ValueError(
            f"section must be one of {', '.join(_SECTIONS)}; got {section!r}")
    try:
        limit = max(1, min(500, int(limit)))
    except (TypeError, ValueError, OverflowError):
        limit = 100
    needle = str(query or "").strip()[:200]
    inventory = load_inventory(root, refresh=refresh)
    system = inventory.get("system") if isinstance(inventory.get("system"), dict) else {}
    display = inventory.get("display") if isinstance(inventory.get("display"), dict) else {}
    tools_block = inventory.get("tools") if isinstance(inventory.get("tools"), dict) else {}
    all_tools = tools_block.get("tools") if isinstance(tools_block.get("tools"), dict) else {}
    flatpak_block = inventory.get("flatpaks") if isinstance(inventory.get("flatpaks"), dict) else {}
    apps = [item for item in flatpak_block.get("apps") or [] if isinstance(item, dict)]
    if needle:
        apps = [item for item in apps
                if needle.lower() in " ".join(str(item.get(key) or "")
                                              for key in ("id", "name", "version", "origin")).lower()]

    result: dict = {
        "section": section,
        "generated_at": inventory.get("generated_at") or "",
        "inventory_version": inventory.get("version"),
    }
    if section in {"overview", "system", "all"}:
        result["system"] = system
        result["display"] = display
    if section in {"overview", "all"}:
        result["tools"] = {
            "count": int(tools_block.get("count") or len(all_tools)),
            "truncated": bool(tools_block.get("truncated")),
            "path_dirs": list(tools_block.get("path_dirs") or [])[:16],
            "flatpak_export_dirs": list(tools_block.get("extra_dirs") or [])[:8],
        }
        result["flatpak"] = {
            "available": bool(flatpak_block.get("available")),
            "count": len(apps) if needle else int(flatpak_block.get("count") or len(apps)),
            "apps": apps[:min(limit, 20)],
            "note": str(flatpak_block.get("note") or ""),
        }
        result["notable_tools"] = [
            name for name in _NOTABLE_TOOLS if name in all_tools][:40]
        result["hint"] = (
            "Call system.inspect with section='tools' and query='name' to list "
            "executables and paths, or section='flatpaks' for installed Flatpak apps.")
    if section in {"tools", "all"}:
        matches = []
        for name in sorted(all_tools):
            paths = all_tools.get(name)
            paths = list(paths) if isinstance(paths, (list, tuple)) else [str(paths)]
            if _matches_tool(name, paths, needle):
                matches.append({"name": name, "paths": paths[:MAX_PATHS_PER_TOOL]})
        if needle:
            exact = [item for item in matches if item["name"].lower() == needle.lower()]
            rest = [item for item in matches if item["name"].lower() != needle.lower()]
            matches = exact + rest
        result["tools"] = {
            "query": needle,
            "matches": matches[:limit],
            "matched": len(matches),
            "total": len(all_tools),
            "count": int(tools_block.get("count") or len(all_tools)),
            "truncated": bool(tools_block.get("truncated")) or len(matches) > limit,
            "path_dirs": list(tools_block.get("path_dirs") or [])[:24],
            "flatpak_export_dirs": list(tools_block.get("extra_dirs") or [])[:8],
        }
    if section in {"flatpaks", "all"}:
        result["flatpaks"] = {
            "available": bool(flatpak_block.get("available")),
            "apps": apps[:limit],
            "matched": len(apps),
            "count": int(flatpak_block.get("count") or len(apps)),
            "truncated": bool(flatpak_block.get("truncated")) or len(apps) > limit,
            "note": str(flatpak_block.get("note") or ""),
        }
    return result


def prompt_summary(root: Path | str, max_chars: int = 900) -> str:
    """A compact host briefing for the coding agent's system prompt."""
    try:
        inventory = load_inventory(root)
    except Exception:  # noqa: BLE001 - a host probe must never fail a prompt
        return ""
    system = inventory.get("system") if isinstance(inventory.get("system"), dict) else {}
    display = inventory.get("display") if isinstance(inventory.get("display"), dict) else {}
    tools_block = inventory.get("tools") if isinstance(inventory.get("tools"), dict) else {}
    all_tools = tools_block.get("tools") if isinstance(tools_block.get("tools"), dict) else {}
    flatpaks = inventory.get("flatpaks") if isinstance(inventory.get("flatpaks"), dict) else {}
    if not system and not all_tools:
        return ""
    cpu = system.get("cpu") if isinstance(system.get("cpu"), dict) else {}
    memory = system.get("memory") if isinstance(system.get("memory"), dict) else {}
    python_info = system.get("python") if isinstance(system.get("python"), dict) else {}
    lines = [
        "Host system and tool inventory for this machine. Use system.inspect to "
        "search executables (name or path) or list Flatpak apps before assuming a "
        "tool is missing.",
        f"System: {_os_label(system)}; {system.get('architecture') or 'unknown'} arch; "
        f"{cpu.get('logical_cores') or 0} logical CPU cores"
        + (f" ({cpu.get('model')})" if cpu.get("model") and cpu.get("model") != "unknown" else "")
        + f"; {_human_bytes(memory.get('total_bytes'))} RAM.",
    ]
    gpus = system.get("gpus") if isinstance(system.get("gpus"), dict) else {}
    names = [str(item.get("name")) for item in gpus.get("gpus") or []
             if isinstance(item, dict) and item.get("name")]
    if names:
        lines.append("GPUs: " + ", ".join(names[:4]) + ".")
    session = str(display.get("session") or "unknown")
    lines.append(
        "Display: " + session
        + (" (Wayland)" if display.get("wayland") else "")
        + (" (X11; Xwayland may also be present)" if display.get("x11") and session == "wayland" else ""))
    present = [name for name in _NOTABLE_TOOLS if name in all_tools]
    count = len(all_tools)
    if count:
        lines.append(
            f"Host tools: {count} commands discovered on PATH"
            + (f" including {', '.join(present[:24])}" if present else "")
            + (f" (+{max(0, count - 24)} more)" if count > 24 else "") + ".")
    else:
        lines.append("Host tools: no executables were discovered on PATH.")
    if python_info.get("executable"):
        lines.append(
            f"Studio Python: {python_info.get('version')} at {python_info.get('executable')}"
            + (" (virtual environment)" if python_info.get("in_venv") else "") + ".")
    apps = [item for item in flatpaks.get("apps") or [] if isinstance(item, dict)]
    if apps:
        labels = [f"{str(app.get('name') or app.get('id'))} [{str(app.get('id'))}]"
                  for app in apps[:12]]
        lines.append(f"Flatpak apps ({len(apps)}): " + ", ".join(labels)
                     + (f" (+{len(apps) - 12} more)" if len(apps) > 12 else "") + ".")
    elif flatpaks.get("available"):
        lines.append("Flatpak: installed, no applications reported.")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars - 1].rstrip() + "…"
    return text
