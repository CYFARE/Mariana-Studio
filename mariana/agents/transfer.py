"""High-throughput HTTP transfers for agents, without a required extra tool.

Two paths are offered:

* **Built-in** — one preallocated ``.part`` file is filled by parallel HTTP
  ``Range`` requests.  A small JSON manifest records completed ranges, so an
  interrupted transfer resumes without re-downloading them.  The final file is
  verified (size, and SHA-256 when supplied) and moved into place atomically.
  This path needs only the standard library and works on every platform.
* **Installed native tools** — Linux and Windows transfer tools are detected on
  PATH: aria2c, axel and lftp for multi-connection ranges; Windows BITS,
  PowerShell, bitsadmin and certutil; and curl or wget/wget2 for a resumable
  single stream.  Each tool's own help output is parsed first; a command is
  assembled only from options the tool reports it supports.  No shell is
  involved, no flag from a model is passed through, and a transfer with
  sensitive headers stays on the built-in path so a token never appears in a
  process list.

Both paths expose the same bounded progress/cancellation contract.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .envguard import sanitize_environment

CHUNK = 1 << 20
MIN_SEGMENT = 256 * 1024
MAX_CONNECTIONS = 16
HELP_TIMEOUT = 3.0
HELP_CACHE_TTL = 3600.0
MAX_HELP_CHARS = 200_000
MAX_TOOL_OUTPUT = 20_000
DEFAULT_FILENAME = "download.bin"
USER_AGENT = "Mariana-Transfer/1.0"
SENSITIVE_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key",
})
_CONTENT_DISPOSITION = re.compile(
    r"filename\*?=(?:UTF-8''|\")?([^\";\r\n]+)", re.IGNORECASE)
_LONG_FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]+", re.IGNORECASE)
_SHORT_FLAG = re.compile(r"(?<![\w-])-([A-Za-z])(?:[,\s=]|$)")
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._+ -]+")
_URL_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_CONTENT_SUFFIX = {
    "application/json": ".json", "application/pdf": ".pdf", "application/zip": ".zip",
    "application/gzip": ".gz", "application/x-tar": ".tar",
    "application/octet-stream": ".bin", "image/jpeg": ".jpg", "image/png": ".png",
    "image/webp": ".webp", "text/csv": ".csv", "text/html": ".html",
    "text/plain": ".txt",
}


class TransferError(ValueError):
    """A transfer could not be planned, started or completed."""


class TransferCancelled(TransferError):
    """The caller cancelled the transfer."""


def _check(cancelled) -> None:
    if cancelled is not None and cancelled.is_set():
        raise TransferCancelled("Transfer cancelled")


def clean_headers(headers) -> dict:
    """Copy caller headers, rejecting control characters that could split a request."""
    result: dict[str, str] = {}
    for key, value in dict(headers or {}).items():
        name = str(key or "").strip()
        text = str(value or "").strip()
        if not name or not text:
            continue
        if any(character in name for character in "\r\n:") \
                or "\r" in text or "\n" in text:
            raise TransferError("A header name or value contains an invalid character")
        result[name] = text
    return result


def validate_url(url) -> str:
    """A bounded http(s) URL without control characters (which lftp could split)."""
    text = str(url or "").strip()
    if not text:
        raise TransferError("A download URL is required")
    if _URL_CONTROL.search(text):
        raise TransferError("A download URL cannot contain control characters")
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise TransferError("A download URL must be a full http(s) URL")
    try:
        parsed.port
    except ValueError as error:
        raise TransferError(f"A download URL has an invalid port: {error}") from error
    return text


def _default_headers(headers=None) -> dict:
    result = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    result.update(clean_headers(headers))
    return result


def _has_sensitive_headers(headers) -> bool:
    return any(str(key).lower() in SENSITIVE_HEADERS for key in dict(headers or {}))


def _open(url: str, *, method: str = "GET", headers=None, timeout: float = 30.0,
          opener=None):
    request = urllib.request.Request(url, method=method,
                                     headers=_default_headers(headers))
    try:
        if opener is None:
            return urllib.request.urlopen(request, timeout=timeout)
        return opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        raise TransferError(f"The server returned HTTP {error.code} for {url}") from error
    except urllib.error.URLError as error:
        raise TransferError(f"Cannot reach {url}: {error.reason}") from error
    except (TimeoutError, OSError) as error:
        raise TransferError(f"The connection to {url} failed: {error}") from error


def safe_filename(value, default: str = DEFAULT_FILENAME) -> str:
    """One path segment derived from a server value, never a path traversal."""
    text = urllib.parse.unquote(str(value or "")).replace("\\", "/").strip()
    name = Path(text).name
    name = _UNSAFE_NAME.sub("_", name).strip(" ").rstrip(".")
    if not name or set(name) <= {"."}:
        return default
    return name[:160]


def suggest_filename(url: str, headers=None, content_type: str = "") -> str:
    """The best local name: Content-Disposition, then the URL path, then a suffix."""
    disposition = ""
    for key, value in dict(headers or {}).items():
        if str(key).lower() == "content-disposition":
            disposition = str(value)
            break
    if disposition:
        match = _CONTENT_DISPOSITION.search(disposition)
        if match:
            name = safe_filename(match.group(1), default="")
            if name:
                return name
    path = urllib.parse.urlparse(str(url or "")).path
    name = safe_filename(Path(path).name, default="")
    if name:
        return name
    suffix = _CONTENT_SUFFIX.get(str(content_type or "").split(";")[0].strip().lower(), "")
    return f"{DEFAULT_FILENAME[:-4]}{suffix}" if suffix else DEFAULT_FILENAME


def _content_range_total(value: str) -> int:
    match = re.search(r"/\s*(\d+)\s*$", str(value or ""))
    return int(match.group(1)) if match else 0


def _int_header(value, default: int = 0) -> int:
    """A non-negative Content-Length, or ``default`` for a malformed header."""
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return default


def probe(url: str, *, headers=None, timeout: float = 20.0, opener=None) -> dict:
    """Learn a URL's size, range support and suggested filename.

    A failed or unhelpful ``HEAD`` falls back to a one-byte ranged ``GET``, which
    is also the only reliable way to detect range support on several CDNs.
    """
    info = {
        "url": str(url), "total": 0, "ranges": False, "filename": "",
        "content_type": "", "headers": {}, "status": 0,
    }
    url = validate_url(url)
    info["url"] = url
    head_error = None
    try:
        with _open(url, method="HEAD", headers=headers, timeout=timeout,
                   opener=opener) as response:
            info["status"] = int(getattr(response, "status", 0) or 0)
            info["headers"] = {str(key): str(value)
                               for key, value in response.headers.items()}
            info["total"] = _int_header(response.headers.get("Content-Length"))
            info["ranges"] = "bytes" in str(
                response.headers.get("Accept-Ranges") or "").lower()
            info["content_type"] = str(response.headers.get("Content-Type") or "")
            info["filename"] = suggest_filename(url, response.headers, info["content_type"])
            if info["status"] == 200 and response.headers.get("Content-Length") == "0":
                return info  # a valid empty file: no ranged GET is needed
    except TransferError as error:
        head_error = error
    if info["total"] and info["ranges"]:
        return info
    # HEAD was rejected, chunked, or did not advertise ranges: ask for one byte.
    try:
        with _open(url, headers={**dict(headers or {}), "Range": "bytes=0-0"},
                   timeout=timeout, opener=opener) as response:
            status = int(getattr(response, "status", 0) or 0)
            content_range = str(response.headers.get("Content-Range") or "")
            total = _int_header(response.headers.get("Content-Length"))
            ranged_total = max(0, _content_range_total(content_range))
            if status == 206 or ranged_total:
                info["ranges"] = True
                info["total"] = ranged_total or (total if total > 1 else 0)
            elif status == 200 and not info["total"]:
                info["total"] = total
            info["status"] = status or info["status"]
            if not info["headers"]:
                info["headers"] = {str(key): str(value)
                                   for key, value in response.headers.items()}
            if not info["content_type"]:
                info["content_type"] = str(response.headers.get("Content-Type") or "")
            if not info["filename"]:
                info["filename"] = suggest_filename(url, response.headers,
                                                    info["content_type"])
    except TransferError:
        if head_error is not None:
            raise head_error
        raise
    if not info["filename"]:
        info["filename"] = suggest_filename(url, info["headers"], info["content_type"])
    return info


# -- native tool registry --------------------------------------------------
#
# Every entry is a transfer path the agent may choose.  ``platforms`` is empty
# for a cross-platform tool and restricted for an OS built-in.  ``parallel``
# means the tool opens several connections for one file; that is what ``auto``
# prefers.  Non-parallel native tools remain available by name for an operator
# who wants the system transfer manager, a proxy configuration or a legacy
# Windows utility.
NATIVE_TOOLS: dict[str, dict] = {
    "aria2c": {
        "executables": ("aria2c",), "platforms": (), "parallel": True,
        "resume": True, "native": False,
        "description": "aria2 multi-connection HTTP range download",
    },
    "axel": {
        "executables": ("axel",), "platforms": (), "parallel": True,
        "resume": False, "native": False,
        "description": "lightweight multi-connection HTTP range download",
    },
    "lftp": {
        "executables": ("lftp",), "platforms": (), "parallel": True,
        "resume": True, "native": False,
        "description": "lftp pget multi-connection download",
    },
    "bits": {
        "executables": ("powershell", "pwsh"), "platforms": ("win32",),
        "parallel": False, "resume": False, "native": True,
        "description": "Windows Background Intelligent Transfer Service",
    },
    "powershell": {
        "executables": ("powershell", "pwsh"), "platforms": (), "parallel": False,
        "resume": False, "native": True,
        "description": "PowerShell Invoke-WebRequest",
    },
    "curl": {
        "executables": ("curl",), "platforms": (), "parallel": False,
        "resume": True, "native": True,
        "description": "curl single-stream download with resume",
    },
    "wget": {
        "executables": ("wget", "wget2"), "platforms": (), "parallel": False,
        "resume": True, "native": False,
        "description": "GNU Wget or Wget2 resumable download",
    },
    "wget2": {
        "executables": ("wget2",), "platforms": (), "parallel": False,
        "resume": True, "native": False,
        "description": "GNU Wget2 resumable download",
    },
    "bitsadmin": {
        "executables": ("bitsadmin",), "platforms": ("win32",), "parallel": False,
        "resume": False, "native": True,
        "description": "legacy Windows BITS command line",
    },
    "certutil": {
        "executables": ("certutil",), "platforms": ("win32",), "parallel": False,
        "resume": False, "native": True,
        "description": "Windows certutil URL cache download",
    },
}
TOOL_ORDER = ("aria2c", "axel", "lftp", "bits", "powershell", "curl", "wget",
              "wget2", "bitsadmin", "certutil")
_HELP_LOCK = threading.Lock()
_HELP_CACHE: dict[tuple[str, str, int], tuple[float, dict]] = {}


def platform_key(value: str | None = None) -> str:
    """``win32``, ``darwin`` or ``linux`` (an explicit value wins for tests)."""
    if value:
        text = str(value).strip().lower()
        if text in {"windows", "win", "nt"}:
            return "win32"
        if text in {"macos", "osx", "darwin"}:
            return "darwin"
        return text
    if os.name == "nt":
        return "win32"
    return "darwin" if sys.platform == "darwin" else "linux"


def tool_names() -> tuple[str, ...]:
    """Every native tool an explicit ``tool=`` value may name."""
    return TOOL_ORDER


def _help_key(binary: Path, name: str) -> tuple[str, str, int] | None:
    try:
        info = os.stat(binary)
    except OSError:
        return None
    return (name, str(binary), info.st_mtime_ns)


def _help_output(binary, arguments: tuple[str, ...],
                 timeout: float = HELP_TIMEOUT) -> str:
    environment = sanitize_environment(os.environ,
                                       extra={"LC_ALL": "C", "LANG": "C"})
    try:
        result = subprocess.run(
            [str(binary), *arguments], stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
            check=False, env=environment,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return ((result.stdout or "") + "\n" + (result.stderr or ""))[:MAX_HELP_CHARS]


def tool_help(binary, timeout: float = HELP_TIMEOUT) -> str:
    """The binary's own help text; ``--help`` first, then ``-h``."""
    output = ""
    for arguments in (("--help",), ("-h",)):
        output = _help_output(binary, arguments, timeout)
        if output.strip():
            return output
    return output


def _powershell_help(binary, cmdlet: str, timeout: float = HELP_TIMEOUT) -> dict:
    """Parameter names that the installed PowerShell reports for a cmdlet."""
    module = "BitsTransfer" if cmdlet == "Start-BitsTransfer" else ""
    prefix = f"Import-Module {module} -ErrorAction SilentlyContinue; " if module else ""
    script = (prefix + f"Get-Command {cmdlet} -Syntax; "
              f"(Get-Command {cmdlet}).Parameters.Keys")
    text = _help_output(binary, ("-NoProfile", "-NonInteractive", "-Command", script),
                        timeout)
    parameters = sorted({match.group(1) for match in
                         re.finditer(r"(?<![\w-])-([A-Za-z][A-Za-z0-9]*)", text)})
    return {"parameters": parameters, "long": [], "short": [], "help": text[:4_000]}


def help_flags(binary, name: str = "", timeout: float = HELP_TIMEOUT) -> dict:
    """Parse the options a native tool documents, cached by binary mtime."""
    path = Path(binary)
    name = str(name or path.name).lower().removesuffix(".exe")
    key = _help_key(path, name)
    if key is None:
        raise TransferError(f"Cannot inspect {path}; the file is missing")
    now = time.monotonic()
    with _HELP_LOCK:
        cached = _HELP_CACHE.get(key)
        if cached is not None and cached[0] > now:
            return dict(cached[1])
    if name in {"bits", "powershell"}:
        info = _powershell_help(
            path, "Start-BitsTransfer" if name == "bits" else "Invoke-WebRequest",
            timeout)
    else:
        if name == "bitsadmin":
            text = _help_output(path, ("/?",), timeout)
        elif name == "certutil":
            text = _help_output(path, ("-?",), timeout)
        else:
            text = tool_help(path, timeout)
        if name == "lftp":
            text += "\n" + _help_output(path, ("-c", "help pget"), timeout)
        long_flags = {match.group(0).lower() for match in _LONG_FLAG.finditer(text)}
        short_flags = set(_SHORT_FLAG.findall(text))
        switches = {match.group(1).lower() for match in
                    re.finditer(r"(?<![\w/])/([A-Za-z][A-Za-z0-9-]*)", text)}
        switches |= {match.group(1).lower() for match in
                     re.finditer(r"(?<![\w-])-([A-Za-z][A-Za-z0-9-]+)", text)}
        info = {
            "binary": str(path), "long": sorted(long_flags),
            "short": sorted(short_flags), "switches": sorted(switches),
            "parameters": [], "help": text[:4_000],
        }
    with _HELP_LOCK:
        if len(_HELP_CACHE) > 32:
            _HELP_CACHE.clear()
        _HELP_CACHE[key] = (now + HELP_CACHE_TTL, info)
    return dict(info)


def _find_executable(name: str, path: str | None = None) -> str:
    for executable in NATIVE_TOOLS[name]["executables"]:
        found = shutil.which(executable, path=path)
        if found:
            return found
    return ""


def installed_tools(path: str | None = None,
                    platform_name: str | None = None) -> list[dict]:
    """Every installed native transfer tool for this platform, in preference order."""
    platform_name = platform_key(platform_name)
    found = []
    for name in TOOL_ORDER:
        spec = NATIVE_TOOLS[name]
        if spec["platforms"] and platform_name not in spec["platforms"]:
            continue
        binary = _find_executable(name, path=path)
        if not binary:
            continue
        found.append({
            "name": name, "path": binary, "executable": Path(binary).name,
            "platform": platform_name, "parallel": spec["parallel"],
            "resume": spec["resume"], "native": spec["native"],
            "description": spec["description"],
        })
    return found


def _aria2_command(binary: str, flags: dict, *, url: str, directory: Path,
                   filename: str, connections: int, headers=None) -> list[str] | None:
    long_flags = set(flags.get("long") or ())
    short_flags = set(flags.get("short") or ())
    if "--split" not in long_flags or "--max-connection-per-server" not in long_flags:
        return None
    if "--dir" not in long_flags and "d" not in short_flags:
        return None
    if "--out" not in long_flags and "o" not in short_flags:
        return None
    if headers and "--header" not in long_flags:
        return None
    command = [binary]
    if "--continue" in long_flags:
        command.append("--continue=true")
    if "--file-allocation" in long_flags:
        command.append("--file-allocation=none")
    command.append(f"--max-connection-per-server={connections}")
    command.append(f"--split={connections}")
    if "--min-split-size" in long_flags:
        command.append("--min-split-size=1M")
    if "--allow-overwrite" in long_flags:
        command.append("--allow-overwrite=true")
    if "--auto-file-renaming" in long_flags:
        command.append("--auto-file-renaming=false")
    if "--summary-interval" in long_flags:
        command.append("--summary-interval=0")
    if "--console-log-level" in long_flags:
        command.append("--console-log-level=warn")
    command.extend(["--dir", str(directory), "--out", filename])
    if headers and "--header" in long_flags:
        command.extend(f"--header={key}: {value}" for key, value in headers.items())
    command.append(url)
    return command


def _axel_command(binary: str, flags: dict, *, url: str, directory: Path,
                  filename: str, connections: int, headers=None) -> list[str] | None:
    long_flags = set(flags.get("long") or ())
    short_flags = set(flags.get("short") or ())
    if "n" not in short_flags and "--num-connections" not in long_flags:
        return None
    if "o" not in short_flags and "--output" not in long_flags:
        return None
    if headers and not ("H" in short_flags or "--header" in long_flags):
        return None
    command = [binary, "-n", str(connections), "-o", filename]
    if "q" in short_flags or "--quiet" in long_flags:
        command.append("-q")
    if headers and ("H" in short_flags or "--header" in long_flags):
        command.extend(f"-H{key}: {value}" for key, value in headers.items())
    command.append(url)
    return command


def _curl_command(binary: str, flags: dict, *, url: str, directory: Path,
                  filename: str, connections: int, headers=None,
                  resume: bool = True) -> list[str] | None:
    long_flags = set(flags.get("long") or ())
    short_flags = set(flags.get("short") or ())
    if "--output" not in long_flags and "o" not in short_flags:
        return None
    if headers and "--header" not in long_flags:
        return None
    command = [binary]
    if "--location" in long_flags:
        command.append("--location")
    if "--fail" in long_flags:
        command.append("--fail")
    if "--silent" in long_flags:
        command.append("--silent")
    if "--show-error" in long_flags:
        command.append("--show-error")
    if "--retry" in long_flags:
        command.extend(["--retry", "3"])
    if "--connect-timeout" in long_flags:
        command.extend(["--connect-timeout", "30"])
    if resume and "--continue-at" in long_flags:
        command.extend(["--continue-at", "-"])
    if headers and "--header" in long_flags:
        command.extend(f"--header={key}: {value}" for key, value in headers.items())
    if "--output" in long_flags:
        command.extend(["--output", filename])
    else:
        command.extend(["-o", filename])
    command.append(url)
    return command


def _wget_command(binary: str, flags: dict, *, url: str, directory: Path,
                  filename: str, connections: int, headers=None,
                  resume: bool = True) -> list[str] | None:
    long_flags = set(flags.get("long") or ())
    short_flags = set(flags.get("short") or ())
    if "--output-document" not in long_flags and "O" not in short_flags:
        return None
    if headers and "--header" not in long_flags:
        return None
    command = [binary]
    if resume and ("--continue" in long_flags or "c" in short_flags):
        command.append("--continue" if "--continue" in long_flags else "-c")
    if "--tries" in long_flags:
        command.extend(["--tries", "3"])
    if "--timeout" in long_flags:
        command.extend(["--timeout", "30"])
    if "--quiet" in long_flags or "q" in short_flags:
        command.append("--quiet" if "--quiet" in long_flags else "-q")
    if headers and "--header" in long_flags:
        command.extend(f"--header={key}: {value}" for key, value in headers.items())
    if "--output-document" in long_flags:
        command.extend(["--output-document", filename])
    else:
        command.extend(["-O", filename])
    command.append(url)
    return command


def _lftp_quote(value) -> str:
    """A conservative lftp command-language string (no shell is involved)."""
    text = str(value)
    if _URL_CONTROL.search(text):
        raise TransferError("lftp values cannot contain control characters")
    return '"' + (text.replace("\\", "\\\\").replace('"', '\\"')
                  .replace("$", "\\$").replace("`", "\\`")) + '"'


def _lftp_command(binary: str, flags: dict, *, url: str, directory: Path,
                  filename: str, connections: int, headers=None,
                  resume: bool = True) -> list[str] | None:
    short_flags = set(flags.get("short") or ())
    if "n" not in short_flags or "o" not in short_flags or headers:
        return None
    script = f"pget -n {max(1, int(connections))}"
    if resume and "c" in short_flags:
        script += " -c"
    script += f" -o {_lftp_quote(filename)} {_lftp_quote(url)}"
    return [binary, "-c", script]


def _powershell_prefix(binary: str, windows: bool) -> list[str]:
    command = [binary, "-NoProfile", "-NonInteractive"]
    if windows:
        command.extend(["-ExecutionPolicy", "Bypass"])
    command.append("-Command")
    return command


def _bits_command(binary: str, flags: dict, *, destination: Path,
                  platform_name: str = "win32") -> dict | None:
    parameters = set(flags.get("parameters") or ())
    if not {"Source", "Destination"} <= parameters:
        return None
    script = ("$ErrorActionPreference='Stop'; "
              "Start-BitsTransfer -Source $env:MARIANA_DL_SOURCE "
              "-Destination $env:MARIANA_DL_DEST")
    if "TransferType" in parameters:
        script += " -TransferType Download"
    if "Priority" in parameters:
        script += " -Priority Normal"
    return {
        "command": _powershell_prefix(binary, platform_name == "win32") + [script],
        "environment": {"MARIANA_DL_SOURCE": "", "MARIANA_DL_DEST": str(destination)},
    }


def _powershell_command(binary: str, flags: dict, *, destination: Path,
                        platform_name: str = "win32") -> dict | None:
    parameters = set(flags.get("parameters") or ())
    if not {"Uri", "OutFile"} <= parameters:
        return None
    script = ("$ErrorActionPreference='Stop'; "
              "Invoke-WebRequest -Uri $env:MARIANA_DL_SOURCE "
              "-OutFile $env:MARIANA_DL_DEST")
    if "UseBasicParsing" in parameters:
        script += " -UseBasicParsing"
    return {
        "command": _powershell_prefix(binary, platform_name == "win32") + [script],
        "environment": {"MARIANA_DL_SOURCE": "", "MARIANA_DL_DEST": str(destination)},
    }


def _bitsadmin_command(binary: str, flags: dict, *, url: str,
                       destination: Path) -> list[str] | None:
    switches = set(flags.get("switches") or ())
    if "transfer" not in switches or "download" not in switches:
        return None
    command = [binary, "/transfer", "MarianaTransfer", "/download"]
    if "priority" in switches:
        command.extend(["/priority", "normal"])
    command.extend([url, str(destination)])
    return command


def _certutil_command(binary: str, flags: dict, *, url: str,
                      destination: Path) -> list[str] | None:
    switches = set(flags.get("switches") or ())
    short_flags = set(flags.get("short") or ())
    if not {"urlcache", "split"} <= switches or "f" not in (switches | short_flags):
        return None
    return [binary, "-urlcache", "-split", "-f", url, str(destination)]


def build_command(tool: str, *, url: str, directory: Path, filename: str,
                  connections: int = 8, headers=None, binary: str = "",
                  resume: bool = True, platform_name: str | None = None) -> dict:
    """Assemble a native-tool command only from options that tool documents."""
    name = str(tool or "").lower()
    if name not in NATIVE_TOOLS:
        raise TransferError(
            f"Unknown transfer tool {tool!r}; use builtin or one of "
            + ", ".join(TOOL_ORDER))
    url = validate_url(url)
    platform_name = platform_key(platform_name)
    spec = NATIVE_TOOLS[name]
    if spec["platforms"] and platform_name not in spec["platforms"]:
        raise TransferError(
            f"{name} is available only on {', '.join(spec['platforms'])}, "
            f"not {platform_name}; use tool=builtin or another native tool")
    if headers and name in {"lftp", "bits", "powershell", "bitsadmin", "certutil"}:
        raise TransferError(
            f"{name} cannot pass custom headers; use tool=builtin or curl")
    path = binary or _find_executable(name)
    if not path:
        raise TransferError(
            f"{name} is not installed on this machine; use tool=builtin for the "
            "standard-library downloader")
    flags = help_flags(path, name=name)
    directory = Path(directory)
    destination = directory / filename
    environment: dict[str, str] = {}
    if name == "aria2c":
        command = _aria2_command(path, flags, url=url, directory=directory,
                                 filename=filename, connections=connections,
                                 headers=headers)
    elif name == "axel":
        command = _axel_command(path, flags, url=url, directory=directory,
                                filename=filename, connections=connections,
                                headers=headers)
    elif name == "lftp":
        command = _lftp_command(path, flags, url=url, directory=directory,
                                filename=filename, connections=connections,
                                headers=headers, resume=resume)
    elif name == "curl":
        command = _curl_command(path, flags, url=url, directory=directory,
                                filename=filename, connections=connections,
                                headers=headers, resume=resume)
    elif name == "wget":
        command = _wget_command(path, flags, url=url, directory=directory,
                                filename=filename, connections=connections,
                                headers=headers, resume=resume)
    elif name == "wget2":
        command = _wget_command(path, flags, url=url, directory=directory,
                                filename=filename, connections=connections,
                                headers=headers, resume=resume)
    elif name == "bits":
        plan = _bits_command(path, flags, destination=destination,
                             platform_name=platform_name)
        command = plan["command"] if plan else None
        environment = plan.get("environment", {}) if plan else {}
    elif name == "powershell":
        plan = _powershell_command(path, flags, destination=destination,
                                   platform_name=platform_name)
        command = plan["command"] if plan else None
        environment = plan.get("environment", {}) if plan else {}
    elif name == "bitsadmin":
        command = _bitsadmin_command(path, flags, url=url, destination=destination)
    else:
        command = _certutil_command(path, flags, url=url, destination=destination)
    if not command:
        raise TransferError(
            f"{name} did not document the options this transfer needs; "
            "use tool=builtin instead")
    if environment:
        environment["MARIANA_DL_SOURCE"] = url
    return {
        "tool": name, "binary": path, "command": command, "cwd": str(directory),
        "environment": environment, "platform": platform_name,
        "parallel": spec["parallel"], "resume": spec["resume"],
        "native": spec["native"],
        "flags": [item for item in command if isinstance(item, str)
                  and item.startswith(("-", "--", "/"))
                  and item not in {"-n", "-o", "-q", "-d", "--dir", "--out"}],
        "help": flags.get("help", "")[:2_000],
    }


def choose_tool(*, url: str, directory: Path, filename: str, connections: int,
                headers=None, tool: str = "auto", allow_external: bool = False,
                binary: str = "", resume: bool = True,
                platform_name: str | None = None) -> dict | None:
    """Pick the fastest available path; ``None`` means the built-in downloader.

    ``auto`` prefers a true multi-connection tool (aria2c, axel, lftp) and then
    falls back to the built-in parallel transfer.  A non-parallel native tool is
    used only when the caller names it explicitly.
    """
    requested = str(tool or "auto").lower()
    platform_name = platform_key(platform_name)
    if requested == "builtin":
        return None
    if requested != "auto" and requested not in NATIVE_TOOLS:
        raise TransferError(
            f"Unknown transfer tool {tool!r}; use builtin or one of "
            + ", ".join(TOOL_ORDER))
    if not allow_external:
        if requested == "auto":
            return None
        raise TransferError(
            f"{requested} needs OS access; enable it or use tool=builtin")
    if _has_sensitive_headers(headers):
        # An Authorization or Cookie value on a process command line is a leak;
        # the caller's request is served by the built-in path instead.
        return None
    if requested == "auto":
        for candidate in installed_tools(platform_name=platform_name):
            if not candidate["parallel"]:
                continue
            try:
                return build_command(
                    candidate["name"], url=url, directory=directory,
                    filename=filename, connections=connections, headers=headers,
                    binary=candidate["path"], resume=resume,
                    platform_name=platform_name)
            except TransferError:
                continue
        return None
    return build_command(requested, url=url, directory=directory, filename=filename,
                         connections=connections, headers=headers, binary=binary,
                         resume=resume, platform_name=platform_name)


# -- built-in transfer -----------------------------------------------------
def _write_manifest(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    if path.is_symlink() or temporary.is_symlink():
        raise TransferError("A resume manifest path is a symlink; remove it and retry")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"))
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)


def _read_manifest(path: Path, url: str, total: int) -> set[int]:
    if path.is_symlink():
        return set()
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return set()
    if not isinstance(payload, dict) or payload.get("url") != url:
        return set()
    try:
        stored_total = int(payload.get("total") or 0)
    except (TypeError, ValueError):
        return set()
    if stored_total != total:
        return set()
    completed = payload.get("completed")
    if not isinstance(completed, list):
        return set()
    return {int(item) for item in completed
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0}


def _ranges(total: int, connections: int) -> list[tuple[int, int]]:
    if total <= 0:
        return []
    count = max(1, min(connections, MAX_CONNECTIONS, total // MIN_SEGMENT))
    base, remainder = divmod(total, count)
    result = []
    start = 0
    for index in range(count):
        length = base + (1 if index < remainder else 0)
        end = start + length - 1
        result.append((start, end))
        start = end + 1
    return result


def _remove_download_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        raise TransferError(f"Cannot remove {path.name}: {error}") from error


def file_sha256(path, cancelled=None) -> str:
    """The SHA-256 of a file in bounded chunks; cancellation is checked per chunk."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            _check(cancelled)
            digest.update(chunk)
    return digest.hexdigest()


def _progress(callback, written: int, total: int, state: dict) -> None:
    if callback is None:
        return
    now = time.monotonic()
    if now - state.get("at", 0.0) < 0.2 and written < total:
        return
    state["at"] = now
    try:
        callback(written, total)
    except Exception:  # noqa: BLE001 - progress must never stop a transfer
        pass


def _stream_download(url: str, destination: Path, *, total: int, ranges: bool,
                     headers=None, timeout: float, resume: bool, cancelled=None,
                     progress=None, opener=None) -> dict:
    part = destination.with_name(destination.name + ".part")
    if part.is_symlink():
        raise TransferError(
            f"{part.name} is a symlink; remove it inside the sandbox and retry")
    offset = part.stat().st_size if resume and part.is_file() else 0
    if total and offset > total:
        part.unlink(missing_ok=True)
        offset = 0
    if offset and (not total or not ranges):
        part.unlink(missing_ok=True)
        offset = 0
    request_headers = dict(headers or {})
    if offset:
        request_headers["Range"] = f"bytes={offset}-"
    state = {"at": 0.0}
    try:
        with _open(url, headers=request_headers, timeout=timeout, opener=opener) as response:
            if offset and int(getattr(response, "status", 0) or 0) != 206:
                offset = 0
            with part.open("ab" if offset else "wb") as handle:
                written = offset
                while True:
                    _check(cancelled)
                    try:
                        chunk = response.read(CHUNK)
                    except (OSError, ValueError) as error:
                        raise TransferError(
                            f"The transfer of {destination.name} was interrupted at "
                            f"{written:,} bytes; start it again to resume."
                        ) from error
                    if not chunk:
                        break
                    handle.write(chunk)
                    written += len(chunk)
                    _progress(progress, written, total or written, state)
    except TransferCancelled:
        raise
    size = part.stat().st_size
    if total and size != total:
        raise TransferError(
            f"{destination.name} is incomplete ({size:,} of {total:,} bytes); "
            "start the transfer again to resume."
        )
    os.replace(part, destination)
    return {"tool": "builtin", "connections": 1, "ranges": 1, "resumed": bool(offset),
            "bytes": size}


def _parallel_download(url: str, destination: Path, *, total: int, headers=None,
                       timeout: float, connections: int, resume: bool,
                       cancelled=None, progress=None, opener=None) -> dict:
    part = destination.with_name(destination.name + ".part")
    manifest_path = destination.with_name(destination.name + ".part.json")
    if part.is_symlink() or manifest_path.is_symlink():
        raise TransferError(
            "A resume file is a symlink; remove it inside the sandbox and retry")
    segments = _ranges(total, connections)
    if len(segments) < 2:
        return _stream_download(
            url, destination, total=total, ranges=True, headers=headers,
            timeout=timeout, resume=resume, cancelled=cancelled, progress=progress,
            opener=opener)
    completed: set[int] = set()
    if resume and part.is_file() and part.stat().st_size == total:
        completed = _read_manifest(manifest_path, url, total)
    if not completed:
        try:
            with part.open("wb") as handle:
                handle.truncate(total)
        except OSError as error:
            raise TransferError(f"Cannot create {part.name}: {error}") from error
    manifest = {"url": url, "total": total, "segments": len(segments),
                "completed": sorted(completed)}
    _write_manifest(manifest_path, manifest)
    manifest_lock = threading.Lock()
    state = {"at": 0.0}
    written = {"value": sum(end - start + 1 for index, (start, end)
                            in enumerate(segments) if index in completed)}
    total_lock = threading.Lock()
    start_time = time.monotonic()

    def worker(index: int, start: int, end: int) -> int:
        _check(cancelled)
        request_headers = dict(headers or {})
        request_headers["Range"] = f"bytes={start}-{end}"
        response = _open(url, headers=request_headers,
                         timeout=max(10.0, min(60.0, timeout)), opener=opener)
        try:
            status = int(getattr(response, "status", 0) or 0)
            if status != 206:
                raise TransferError(
                    "The server ignored the Range request; use tool=builtin with "
                    "connections=1 for a single-stream download.")
            content_range = str(response.headers.get("Content-Range") or "")
            if content_range and not content_range.startswith(f"bytes {start}-"):
                raise TransferError(
                    f"The server returned an unexpected range ({content_range})")
            remaining = end - start + 1
            with part.open("r+b", buffering=0) as handle:
                handle.seek(start)
                while remaining > 0:
                    _check(cancelled)
                    chunk = response.read(min(CHUNK, remaining))
                    if not chunk:
                        raise TransferError(
                            f"A range transfer stopped early at segment {index}")
                    handle.write(chunk)
                    remaining -= len(chunk)
                    with total_lock:
                        written["value"] += len(chunk)
                        current = written["value"]
                    _progress(progress, current, total, state)
        finally:
            response.close()
        return index

    futures = {}
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=len(segments), thread_name_prefix="mariana-transfer")
    try:
        for index, (start, end) in enumerate(segments):
            if index in completed:
                continue
            futures[pool.submit(worker, index, start, end)] = index
        deadline = time.monotonic() + timeout
        while futures:
            _check(cancelled)
            if time.monotonic() >= deadline:
                raise TransferError(
                    f"The transfer did not finish within {timeout:.0f} s; "
                    "completed ranges are saved for the next attempt.")
            done, _pending = concurrent.futures.wait(
                list(futures), timeout=0.25,
                return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                index = futures.pop(future)
                error = future.exception()
                if error is not None:
                    raise error
                completed.add(index)
                with manifest_lock:
                    manifest["completed"] = sorted(completed)
                    _write_manifest(manifest_path, manifest)
    except TransferError:
        raise
    except Exception as error:  # noqa: BLE001 - normalise worker/thread failures
        raise TransferError(str(error) or type(error).__name__) from error
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if part.stat().st_size != total:
        raise TransferError(
            f"{destination.name} is incomplete ({part.stat().st_size:,} of "
            f"{total:,} bytes); start the transfer again to resume.")
    os.replace(part, destination)
    manifest_path.unlink(missing_ok=True)
    return {
        "tool": "builtin", "connections": len(segments), "ranges": len(segments),
        "resumed": bool(completed), "bytes": total,
        "seconds": round(time.monotonic() - start_time, 3),
    }


def _run_accelerator(plan: dict, destination: Path, *, timeout: float,
                     cancelled=None, progress=None, total: int = 0) -> dict:
    """Run the help-derived argv without a shell, bounded and cancellable."""
    started = time.monotonic()
    environment = sanitize_environment(
        os.environ,
        extra={str(key): str(value)
               for key, value in (plan.get("environment") or {}).items()},
    )
    try:
        process = subprocess.Popen(
            plan["command"], cwd=plan["cwd"], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", env=environment,
            start_new_session=os.name != "nt",
        )
    except OSError as error:
        raise TransferError(f"Cannot start {plan['tool']}: {error}") from error
    lines: list[str] = []

    def drain(stream) -> None:
        try:
            for line in stream:
                if len(lines) < 40:
                    lines.append(line.rstrip()[:400])
        except (OSError, ValueError):
            pass

    readers = [threading.Thread(target=drain, args=(stream,), daemon=True,
                                name=f"transfer-{plan['tool']}")
               for stream in (process.stdout, process.stderr)]
    for reader in readers:
        reader.start()
    state = {"at": 0.0}
    try:
        while True:
            _check(cancelled)
            if process.poll() is not None:
                break
            if time.monotonic() - started > timeout:
                raise TransferError(
                    f"{plan['tool']} did not finish within {timeout:.0f} s")
            try:
                if destination.is_file():
                    _progress(progress, destination.stat().st_size, total, state)
            except OSError:
                pass
            time.sleep(0.25)
    finally:
        if process.poll() is None:
            try:
                if os.name == "nt":
                    # PowerShell may own a BITS job or a child; /T ends the tree.
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, timeout=10, check=False)
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        for reader in readers:
            reader.join(timeout=2)
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except (AttributeError, OSError, ValueError):
                pass
    return {
        "tool": plan["tool"], "command": plan["command"], "returncode": process.returncode,
        "output": "\n".join(lines)[-MAX_TOOL_OUTPUT:], "seconds": round(time.monotonic() - started, 3),
    }


def download(url: str, destination, *, headers=None, timeout: float = 120.0,
             connections: int = 8, expected_bytes: int = 0, sha256: str = "",
             resume: bool = True, overwrite: bool = False, cancelled=None,
             progress=None, tool: str = "auto", allow_external: bool = False,
             opener=None, probe_only: bool = False,
             platform_name: str | None = None) -> dict:
    """Download one URL into ``destination`` and verify the result.

    The destination may be a full file path or a directory (a filename is then
    derived from the server response).  ``overwrite`` replaces a derived or
    explicit existing file.  The result reports the path, byte count, digest,
    chosen transport and the help-derived command when an accelerator ran.
    """
    headers = clean_headers(headers)
    platform_name = platform_key(platform_name)
    sensitive_headers = _has_sensitive_headers(headers)
    url = validate_url(url)
    raw_destination = str(destination)
    wants_directory = raw_destination.endswith(("/", "\\"))
    destination = Path(destination)
    info = probe(url, headers=headers, timeout=min(30.0, max(5.0, timeout / 4)),
                 opener=opener)
    total = max(0, int(info.get("total") or 0))
    try:
        expected_bytes = max(0, int(expected_bytes or 0))
    except (TypeError, ValueError, OverflowError) as error:
        raise TransferError("expected_bytes must be a non-negative integer") from error
    if expected_bytes and total and expected_bytes != total:
        raise TransferError(
            f"The server reports {total:,} bytes but expected_bytes is {expected_bytes:,}")
    if destination.is_dir() or wants_directory:
        if not probe_only:
            try:
                destination.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise TransferError(
                    f"Cannot create the download folder: {error}") from error
        destination = destination / (info.get("filename") or suggest_filename(url))
    if not probe_only:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise TransferError(
                f"Cannot create the download folder: {error}") from error
    filename = safe_filename(destination.name)
    if not filename:
        raise TransferError("The destination has no usable file name")
    destination = destination.with_name(filename)
    if not probe_only and destination.is_symlink():
        raise TransferError(
            "The download destination is a symlink; remove it inside the sandbox and retry")
    plan = choose_tool(
        url=url, directory=destination.parent, filename=destination.name,
        connections=max(1, min(MAX_CONNECTIONS, int(connections or 1))),
        headers=headers, tool=tool, allow_external=allow_external,
        resume=resume, platform_name=platform_name,
    )
    if probe_only:
        return {
            "url": url, "path": str(destination), "bytes": total, "ranges": info["ranges"],
            "tool": plan["tool"] if plan else "builtin",
            "command": plan["command"] if plan else [],
            "parallel": plan["parallel"] if plan else False,
            "native": plan["native"] if plan else False,
            "platform": platform_name,
            "environment": plan.get("environment", {}) if plan else {},
            "installed": installed_tools(platform_name=platform_name),
            "connections": (max(1, min(MAX_CONNECTIONS, int(connections or 1)))
                            if plan and plan.get("parallel") else 1),
            "content_type": info.get("content_type") or "",
            "note": "probe only; no bytes were written",
        }

    needed = total or expected_bytes
    if needed:
        try:
            free = shutil.disk_usage(destination.parent).free
        except OSError:
            free = 0
        if overwrite and destination.is_file():
            try:
                free += destination.stat().st_size
            except OSError:
                pass
        reserve = max(64 * 1024 * 1024, needed // 20)
        if free and free < needed + reserve:
            raise TransferError(
                f"Not enough free disk space for {destination.name}: "
                f"{needed / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
    if (not overwrite and destination.is_file() and total
            and destination.stat().st_size == total):
        existing_digest = file_sha256(destination, cancelled)
        if not sha256 or existing_digest.lower() == str(sha256).lower():
            return {
                "path": str(destination), "bytes": total, "sha256": existing_digest,
                "tool": "already-present", "connections": 0, "ranges": 0,
                "parallel": False, "native": False, "platform": platform_name,
                "resumed": False, "verified": bool(sha256), "url": url,
                "content_type": info.get("content_type") or "",
            }
        _remove_download_file(destination)
    if overwrite:
        _remove_download_file(destination)
        _remove_download_file(destination.with_name(destination.name + ".part"))
        _remove_download_file(destination.with_name(destination.name + ".part.json"))
    elif not resume and destination.is_file():
        _remove_download_file(destination)
    existing_partial = destination.is_file()
    started = time.monotonic()
    result = None
    warning = ""
    if plan is not None:
        try:
            ran = _run_accelerator(plan, destination, timeout=timeout,
                                   cancelled=cancelled, progress=progress, total=total)
            if ran["returncode"] != 0:
                raise TransferError(
                    f"{plan['tool']} exited {ran['returncode']}: "
                    f"{(ran.get('output') or '').strip()[:300] or 'no output'}")
            if not destination.is_file():
                raise TransferError(f"{plan['tool']} did not create {destination.name}")
            actual = destination.stat().st_size
            if total and actual != total:
                raise TransferError(
                    f"{plan['tool']} produced {actual:,} of {total:,} bytes")
            result = {
                "tool": plan["tool"],
                "connections": (max(1, min(MAX_CONNECTIONS, int(connections or 1)))
                                if plan.get("parallel") else 1),
                "ranges": 1,
                "resumed": bool(resume and existing_partial and plan.get("resume")),
                "bytes": actual,
                "parallel": bool(plan.get("parallel")),
                "native": bool(plan.get("native")), "platform": platform_name,
                "command": ran.get("command", plan["command"]),
                "environment": plan.get("environment", {}),
                "output": ran.get("output", ""), "seconds": ran.get("seconds", 0.0),
            }
        except TransferCancelled:
            raise
        except (TransferError, OSError) as error:
            warning = f"{plan['tool']} failed ({error}); used the built-in downloader"
            _remove_download_file(destination)
            plan = None
    if result is None:
        if info["ranges"] and total:
            result = _parallel_download(
                url, destination, total=total, headers=headers, timeout=timeout,
                connections=max(1, min(MAX_CONNECTIONS, int(connections or 1))),
                resume=resume, cancelled=cancelled, progress=progress, opener=opener)
        else:
            result = _stream_download(
                url, destination, total=total, ranges=bool(info["ranges"]),
                headers=headers, timeout=timeout, resume=resume,
                cancelled=cancelled, progress=progress, opener=opener)
    try:
        size = destination.stat().st_size
    except OSError as error:
        raise TransferError(
            f"The download did not produce {destination.name}: {error}") from error
    if expected_bytes and size != int(expected_bytes):
        _remove_download_file(destination)
        raise TransferError(
            f"{destination.name} is {size:,} bytes but expected_bytes is {expected_bytes:,}; "
            "the file was removed")
    digest = file_sha256(destination, cancelled)
    if sha256 and digest.lower() != str(sha256).strip().lower():
        _remove_download_file(destination)
        raise TransferError(
            f"{destination.name} failed its SHA-256 check and was removed; "
            "check the source and download it again")
    result.update({
        "path": str(destination), "url": url, "bytes": size, "sha256": digest,
        "verified": bool(sha256), "content_type": info.get("content_type") or "",
        "ranges_supported": bool(info["ranges"]),
        "platform": platform_name,
        "seconds": round(time.monotonic() - started, 3),
    })
    result.setdefault(
        "parallel",
        bool(result.get("ranges_supported") and int(result.get("connections") or 1) > 1))
    result.setdefault("native", result.get("tool") not in {"builtin", "already-present"})
    if warning:
        result["warning"] = warning
        result["fallback"] = True
    elif sensitive_headers and plan is None and str(tool).lower() not in {"auto", "builtin"}:
        result["warning"] = (
            "Sensitive headers kept this transfer on the built-in downloader so "
            "they never appeared in a process list.")
        result["fallback"] = True
    return result


__all__ = [
    "MAX_CONNECTIONS", "MIN_SEGMENT", "NATIVE_TOOLS", "TOOL_ORDER",
    "TransferCancelled", "TransferError", "build_command", "choose_tool",
    "clean_headers", "download", "file_sha256", "help_flags", "installed_tools",
    "platform_key", "probe", "safe_filename", "suggest_filename", "tool_help",
    "tool_names", "validate_url",
]
