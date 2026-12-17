"""Remote filesystem and shell transports for Studio's remote workspaces.

The service layer owns connections, path containment and sync policy; this
module only speaks protocols.  FTP/FTPS use the standard library.  SSH, SFTP
and SCP use the system OpenSSH client binaries with fixed argument lists, no
shell interpolation, sanitized environments, process-group cancellation and
bounded output.  Password/passphrase SSH authentication uses the optional
``paramiko`` package when it is installed; key and ssh-agent authentication
need no third-party package.

SFTP batch commands are grouped into one client process per call wherever
possible (one process per tree breadth level, one batch for many transfers),
which keeps folder browsing and synchronisation fast without a persistent
connection.  Listings are requested with ``pwd`` markers so several directory
listings share one process without ambiguous output.
"""

from __future__ import annotations

import base64
import calendar
import datetime
import io
import os
import posixpath
import re
import shutil
import signal
import stat as stat_module
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from ..agents.envguard import redact_text, sanitize_environment
from .errors import (
    BadRequestError, NotFoundError, StudioError, TooLargeError, UnavailableError,
    UpstreamError,
)

SSH_PROTOCOLS = frozenset({"ssh", "sftp", "scp"})
FTP_PROTOCOLS = frozenset({"ftp", "ftps"})
PROTOCOLS = ("ssh", "sftp", "scp", "ftp", "ftps")
AUTH_METHODS = ("agent", "key", "password")
DEFAULT_PORTS = {"ssh": 22, "sftp": 22, "scp": 22, "ftp": 21, "ftps": 21}
MAX_LIST_ENTRIES = 20_000
MAX_COMMAND_OUTPUT = 256_000
MAX_SFTP_BATCH_FILES = 80
MAX_SFTP_BATCH_DIRS = 48
_SSH_KEEP_ENV = ("SSH_AUTH_SOCK", "SSH_AGENT_PID")
_MONTHS = {name: index for index, name in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
_LS_LINE = re.compile(
    r"^([bcdlps-])([rwxstST-]{9})[+@.]?\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)\s+"
    r"([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d{2}:\d{2}|\d{4})\s+(.+)$"
)
_PWD_LINE = re.compile(r"^Remote working directory:\s*(.*)$")
_SYMLINK_NAME = " -> "
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BAD_HOST = re.compile(r"^\s*$|[\s\x00-\x1f]")
_BAD_USER = re.compile(r"^\s*$|[\s\x00-\x1f]")
_SCP_UNSAFE = re.compile(r"[\s\x00-\x1f'\"`$&|;<>()*?\[\]{}!\\]")
_PARAMIKO_HINT = (
    "Password or passphrase SSH authentication needs the optional paramiko package. "
    "Run `pip install paramiko` (or install requirements-remote.txt), or use an "
    "unencrypted key or ssh-agent instead"
)


def _bounded_text(value, limit: int = 2_000) -> str:
    return redact_text(value, limit=limit).strip()


def parse_unix_list_line(line: str) -> dict | None:
    """Parse one ``ls -l`` line as printed by OpenSSH sftp or FTP LIST."""
    text = str(line or "").rstrip("\r\n")
    match = _LS_LINE.match(text)
    if not match:
        return None
    mode_char, perms, _links, _owner, _group, size_text, month, day_text, stamp, name = \
        match.groups()
    if month not in _MONTHS:
        return None
    if mode_char == "d":
        kind = "dir"
    elif mode_char == "-":
        kind = "file"
    elif mode_char == "l":
        kind = "symlink"
    else:
        kind = "other"
    link = ""
    if kind == "symlink" and _SYMLINK_NAME in name:
        name, link = name.split(_SYMLINK_NAME, 1)
    if not name or name in {".", ".."}:
        return None
    try:
        size = int(size_text)
    except ValueError:
        size = 0
    try:
        day = int(day_text)
        month_number = _MONTHS[month]
        now = datetime.datetime.now(datetime.timezone.utc)
        if ":" in stamp:
            hour, minute = (int(item) for item in stamp.split(":", 1))
            year = now.year
            moment = datetime.datetime(year, month_number, day, hour, minute,
                                       tzinfo=datetime.timezone.utc)
            # A December file shown with a time is not from the future.
            if moment > now + datetime.timedelta(days=1):
                moment = moment.replace(year=year - 1)
        else:
            moment = datetime.datetime(int(stamp), month_number, day,
                                       tzinfo=datetime.timezone.utc)
        mtime = moment.timestamp()
    except (ValueError, OverflowError):
        mtime = 0.0
    mode = 0
    try:
        bits = 0
        for char in perms:
            bits = (bits << 1) | (1 if char in "rwxstST" else 0)
        mode = ({"d": stat_module.S_IFDIR, "l": stat_module.S_IFLNK,
                 "-": stat_module.S_IFREG}.get(mode_char, 0)) | bits
    except Exception:  # noqa: BLE001 - metadata is optional
        mode = 0
    return {"name": name, "kind": kind, "size": size, "mtime": mtime,
            "mode": mode or None, "link": link}


def sftp_quote(value: str) -> str:
    """Quote a path for an OpenSSH sftp batch command.

    Spaces and quotes are handled by the batch parser; glob characters are
    escaped with backslashes as the sftp manual requires.
    """
    text = str(value or "")
    if _CONTROL.search(text) or "\n" in text or "\r" in text:
        raise BadRequestError("Remote paths cannot contain control characters or newlines")
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    for char in "*?[]{}":
        escaped = escaped.replace(char, "\\" + char)
    return f'"{escaped}"'


def _run_process(args: list[str], *, timeout: float, max_output: int = MAX_COMMAND_OUTPUT,
                 extra_env: dict | None = None) -> dict:
    """Run a child process with bounded output, timed kill and no shell."""
    binary = args[0]
    if not shutil.which(binary):
        raise UnavailableError(
            f"{binary} was not found on PATH; install the OpenSSH client tools")
    environment = sanitize_environment(keep=_SSH_KEEP_ENV)
    environment.update({"LC_ALL": "C", "LANG": "C", "GIT_TERMINAL_PROMPT": "0"})
    if extra_env:
        environment.update(extra_env)
    kwargs: dict = {
        "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE, "env": environment,
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    started = time.monotonic()
    process = subprocess.Popen(args, **kwargs)
    captured: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = {"value": False}
    lock = threading.Lock()

    def pump(stream, key: str) -> None:
        try:
            while True:
                chunk = stream.read(16_384)
                if not chunk:
                    break
                with lock:
                    current = captured[key]
                    room = max_output - len(current)
                    if room > 0:
                        current.extend(chunk[:room])
                    if len(chunk) > room:
                        truncated["value"] = True
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    threads = [
        threading.Thread(target=pump, args=(process.stdout, "stdout"),
                         name="remote-stdout", daemon=True),
        threading.Thread(target=pump, args=(process.stderr, "stderr"),
                         name="remote-stderr", daemon=True),
    ]
    for thread in threads:
        thread.start()
    timed_out = False
    try:
        process.wait(timeout=max(0.1, float(timeout)))
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except OSError:
            try:
                process.kill()
            except OSError:
                pass
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    for thread in threads:
        thread.join(timeout=2.0)
    if process.poll() is None:
        try:
            process.kill()
            process.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
    stdout = bytes(captured["stdout"]).decode("utf-8", errors="replace")
    stderr = bytes(captured["stderr"]).decode("utf-8", errors="replace")
    if timed_out:
        raise UpstreamError(
            f"The remote command timed out after {timeout:g}s; check connectivity or "
            "raise the connection timeout")
    return {
        "code": process.returncode,
        "stdout": stdout, "stderr": stderr,
        "truncated": bool(truncated["value"]),
        "duration_ms": round((time.monotonic() - started) * 1000, 1),
    }


def _remote_error(message: str, fallback: str) -> StudioError:
    text = _bounded_text(message) or fallback
    lowered = text.lower()
    if "no such file" in lowered or "not found" in lowered or "does not exist" in lowered:
        return NotFoundError(f"Remote path not found: {text}")
    if "permission denied" in lowered or "access denied" in lowered:
        return UpstreamError(f"Remote permission denied: {text}")
    if ("connection refused" in lowered or "timed out" in lowered
            or "could not resolve" in lowered or "no route to host" in lowered
            or "connection reset" in lowered or "network is unreachable" in lowered):
        return UpstreamError(
            f"Could not reach the remote server: {text}. Check the host, port, network "
            "and server status")
    if "host key verification failed" in lowered or "remote host identification has changed" in lowered:
        return UpstreamError(
            f"SSH host key verification failed: {text}. Verify the server fingerprint or "
            "update the connection's known_hosts setting")
    if "permission denied (publickey" in lowered or "no supported authentication" in lowered:
        return UpstreamError(
            f"SSH authentication failed: {text}. Check the username, key and ssh-agent")
    return UpstreamError(f"Remote operation failed: {text}")


def _target(connection: dict) -> str:
    host = str(connection.get("host") or "").strip()
    username = str(connection.get("username") or "").strip()
    if not host or _BAD_HOST.search(host) or host.startswith("-"):
        raise BadRequestError("The connection needs a valid host name or address")
    if username and (_BAD_USER.search(username) or username.startswith("-")):
        raise BadRequestError("The connection username is not valid")
    target = f"{username}@{host}" if username else host
    if target.startswith("-"):
        raise BadRequestError("The connection target is not valid")
    return target


def _port(connection: dict) -> int:
    protocol = str(connection.get("protocol") or "ssh")
    default = DEFAULT_PORTS.get(protocol, 22)
    try:
        port = int(connection.get("port") or default)
    except (TypeError, ValueError):
        raise BadRequestError("The connection port must be a number") from None
    if not 1 <= port <= 65535:
        raise BadRequestError("The connection port must be between 1 and 65535")
    return port


def _ssh_common_options(connection: dict, *, connect_timeout: float,
                        port_flag: str) -> list[str]:
    options = [
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={max(1, int(float(connect_timeout)))}",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-o", "LogLevel=ERROR",
        port_flag, str(_port(connection)),
    ]
    strict = connection.get("strict_host_key", True)
    options += ["-o", f"StrictHostKeyChecking={'yes' if strict else 'accept-new'}"]
    known_hosts = str(connection.get("known_hosts") or "").strip()
    if known_hosts:
        if _CONTROL.search(known_hosts) or "\n" in known_hosts:
            raise BadRequestError("The known_hosts path contains invalid characters")
        options += ["-o", f"UserKnownHostsFile={Path(known_hosts).expanduser()}"]
    auth = str(connection.get("auth") or "agent")
    key_path = str(connection.get("key_path") or "").strip()
    if auth == "key":
        if not key_path:
            raise BadRequestError("Key authentication needs a private key file path")
        if _CONTROL.search(key_path) or "\n" in key_path:
            raise BadRequestError("The private key path contains invalid characters")
        expanded = Path(key_path).expanduser()
        if not expanded.is_file():
            raise BadRequestError(
                f"SSH private key file not found: {key_path}. Check key_path on the connection")
        options += ["-i", str(expanded), "-o", "IdentitiesOnly=yes"]
    return options


def _needs_paramiko(connection: dict) -> bool:
    auth = str(connection.get("auth") or "agent")
    if auth == "password":
        return True
    if auth == "key" and str(connection.get("passphrase") or ""):
        return True
    return False


def _load_paramiko():
    try:
        import paramiko  # type: ignore
    except Exception:  # noqa: BLE001 - optional dependency
        raise UnavailableError(_PARAMIKO_HINT) from None
    return paramiko


def _paramiko_error(error: Exception, fallback: str) -> StudioError:
    if isinstance(error, FileNotFoundError):
        return NotFoundError(f"Remote path not found: {error}")
    if isinstance(error, PermissionError):
        return UpstreamError(f"Remote permission denied: {error}")
    message = str(error) or type(error).__name__
    lowered = message.lower()
    if "auth" in lowered or "password" in lowered or "key" in lowered:
        return UpstreamError(
            f"SSH authentication failed: {_bounded_text(message)}. Check the username, "
            "password, key and passphrase")
    if "timed out" in lowered or "timeout" in lowered:
        return UpstreamError(
            f"Could not reach the remote server: {_bounded_text(message)}. Check the "
            "host, port and network")
    return _remote_error(message, fallback)


class Transport:
    """Common interface implemented by every protocol transport."""

    protocol = ""
    supports_exec = False

    def __init__(self, connection: dict, *, tmp_dir: Path,
                 connect_timeout: float = 15.0, io_timeout: float = 120.0):
        self.connection = dict(connection)
        self.tmp_dir = Path(tmp_dir)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.connect_timeout = max(1.0, float(connect_timeout))
        self.io_timeout = max(5.0, float(io_timeout))

    def close(self) -> None:
        """Release any persistent handles."""

    # -- metadata ---------------------------------------------------------
    def list_dir(self, path: str) -> list[dict]:
        raise NotImplementedError

    def list_dirs(self, paths: list[str]) -> dict[str, list[dict]]:
        result: dict[str, list[dict]] = {}
        for path in paths:
            try:
                result[path] = self.list_dir(path)
            except (NotFoundError, UpstreamError, OSError):
                result[path] = []
        return result

    def stat(self, path: str) -> dict:
        raise NotImplementedError

    def stat_many(self, paths: list[str]) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for path in paths:
            try:
                found[path] = self.stat(path)
            except (NotFoundError, UpstreamError, OSError):
                continue
        return found

    # -- mutations --------------------------------------------------------
    def ensure_dirs(self, paths: list[str]) -> None:
        for path in sorted(set(paths), key=lambda item: item.count("/")):
            self.mkdir(path)

    def mkdir(self, path: str) -> None:
        raise NotImplementedError

    def remove(self, path: str) -> None:
        raise NotImplementedError

    def rename(self, old: str, new: str) -> None:
        raise NotImplementedError

    # -- transfers --------------------------------------------------------
    def read_bytes(self, path: str, limit: int) -> bytes:
        with tempfile.TemporaryDirectory(dir=self.tmp_dir, prefix="read-") as folder:
            local = Path(folder) / "content"
            self.download(path, local)
            try:
                size = local.stat().st_size
            except OSError:
                raise NotFoundError(f"Remote path not found: {path}") from None
            if size > limit:
                raise TooLargeError(
                    f"Remote file is {size} bytes, above the {limit} byte limit; download it "
                    "or raise remote.max_transfer_bytes in Settings")
            return local.read_bytes()

    def write_bytes(self, path: str, data: bytes, *, limit: int) -> None:
        if len(data) > limit:
            raise TooLargeError(
                f"Content is {len(data)} bytes, above the {limit} byte limit; raise "
                "remote.max_transfer_bytes in Settings")
        parent = posixpath.dirname(path)
        if parent and parent not in {".", "/"}:
            self.ensure_dirs([parent])
        with tempfile.TemporaryDirectory(dir=self.tmp_dir, prefix="write-") as folder:
            local = Path(folder) / "content"
            local.write_bytes(data)
            remote_tmp = posixpath.join(
                posixpath.dirname(path) or ".", f".mariana-tmp-{uuid.uuid4().hex[:10]}")
            self.upload(local, remote_tmp)
            try:
                self.rename(remote_tmp, path)
            except Exception:
                try:
                    self.remove(remote_tmp)
                except Exception:  # noqa: BLE001
                    pass
                raise

    def download(self, remote: str, local: Path) -> None:
        raise NotImplementedError

    def upload(self, local: Path, remote: str) -> None:
        raise NotImplementedError

    def download_many(self, items: list[dict]) -> list[dict]:
        results = []
        for item in items:
            try:
                self.download(str(item["remote"]), Path(item["local"]))
            except (StudioError, OSError) as error:
                results.append({"remote": item["remote"], "local": item["local"],
                                "ok": False, "error": str(error)})
            else:
                results.append({"remote": item["remote"], "local": item["local"],
                                "ok": True, "error": ""})
        return results

    def upload_many(self, items: list[dict]) -> list[dict]:
        results = []
        for item in items:
            try:
                self.upload(Path(item["local"]), str(item["remote"]))
            except (StudioError, OSError) as error:
                results.append({"local": item["local"], "remote": item["remote"],
                                "ok": False, "error": str(error)})
            else:
                results.append({"local": item["local"], "remote": item["remote"],
                                "ok": True, "error": ""})
        return results

    def exec(self, command: str, *, timeout: float | None = None) -> dict:
        raise UnavailableError(
            "This connection type cannot run remote commands; use an SSH connection")


class SftpCliTransport(Transport):
    """SFTP operations through the system ``sftp`` batch client."""

    protocol = "sftp"

    def _batch(self, commands: list[str], *, timeout: float | None = None,
               check: bool = True) -> dict:
        payload = "\n".join(commands) + "\n"
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.tmp_dir, prefix="batch-",
            suffix=".sftp", delete=False)
        try:
            handle.write(payload)
            handle.close()
            args = [
                "sftp", "-q", "-b", handle.name,
                *_ssh_common_options(
                    self.connection, connect_timeout=self.connect_timeout, port_flag="-P"),
                _target(self.connection),
            ]
            result = _run_process(args, timeout=timeout or self.io_timeout,
                                  max_output=MAX_COMMAND_OUTPUT)
        finally:
            try:
                os.unlink(handle.name)
            except OSError:
                pass
        if check and result["code"] != 0:
            raise _remote_error(result["stderr"], "sftp failed")
        if result["code"] == 255 and not check:
            raise _remote_error(result["stderr"], "sftp connection failed")
        return result

    @staticmethod
    def _blocks(stdout: str) -> list[list[dict]]:
        """Split ``pwd``-delimited batch listings into parsed entry lists."""
        blocks: list[list[dict]] = []
        current: list[dict] | None = None
        for line in stdout.splitlines():
            marker = _PWD_LINE.match(line.strip())
            if marker:
                if current is not None:
                    blocks.append(current)
                current = []
                continue
            if current is None:
                continue
            entry = parse_unix_list_line(line)
            if entry is not None:
                current.append(entry)
        if current is not None:
            blocks.append(current)
        return blocks

    def _ls(self, paths: list[str], *, strict: bool = False) -> dict[str, list[dict]]:
        result: dict[str, list[dict]] = {path: [] for path in paths}
        if not paths:
            return result
        chunks = [paths[index:index + MAX_SFTP_BATCH_DIRS]
                  for index in range(0, len(paths), MAX_SFTP_BATCH_DIRS)]
        for chunk in chunks:
            commands: list[str] = []
            for path in chunk:
                commands.append("pwd")
                prefix = "" if strict else "-"
                commands.append(f"{prefix}ls -la {sftp_quote(path)}")
            run = self._batch(commands, timeout=self.io_timeout)
            blocks = self._blocks(run["stdout"])
            for index, path in enumerate(chunk):
                result[path] = blocks[index] if index < len(blocks) else []
        return result

    def list_dir(self, path: str) -> list[dict]:
        run_blocks = self._ls([path], strict=True)
        return run_blocks.get(path, [])

    def list_dirs(self, paths: list[str]) -> dict[str, list[dict]]:
        return self._ls(paths, strict=False)

    def stat(self, path: str) -> dict:
        normalized = posixpath.normpath(path)
        if normalized in {".", "/"}:
            return {"name": posixpath.basename(normalized) or "/", "kind": "dir",
                    "size": 0, "mtime": 0.0, "mode": None, "link": ""}
        parent = posixpath.dirname(normalized) or "."
        name = posixpath.basename(normalized)
        entries = self.list_dir(parent)
        for entry in entries:
            if entry["name"] == name:
                return entry
        raise NotFoundError(f"Remote path not found: {path}")

    def stat_many(self, paths: list[str]) -> dict[str, dict]:
        found: dict[str, dict] = {}
        parents: dict[str, list[str]] = {}
        wanted: dict[tuple[str, str], list[str]] = {}
        for path in paths:
            normalized = posixpath.normpath(path)
            if normalized in {".", "/"}:
                found[path] = {"name": posixpath.basename(normalized) or "/",
                               "kind": "dir", "size": 0, "mtime": 0.0,
                               "mode": None, "link": ""}
                continue
            parent = posixpath.dirname(normalized) or "."
            name = posixpath.basename(normalized)
            parents.setdefault(parent, []).append(path)
            wanted.setdefault((parent, name), []).append(path)
        listing = self._ls(list(parents), strict=False) if parents else {}
        for parent, group in parents.items():
            by_name = {entry["name"]: entry for entry in listing.get(parent, [])}
            for path in group:
                normalized = posixpath.normpath(path)
                entry = by_name.get(posixpath.basename(normalized))
                if entry is not None:
                    found[path] = entry
        return found

    def _dir_exists(self, path: str) -> bool:
        run = self._batch([f"ls -d {sftp_quote(path)}"], check=False)
        return run["code"] == 0 and bool(str(run.get("stdout") or "").strip())

    def mkdir(self, path: str) -> None:
        normalized = posixpath.normpath(path)
        if normalized in {".", "", "/"}:
            return
        if self._dir_exists(normalized):
            return
        run = self._batch([f"mkdir {sftp_quote(normalized)}"], check=False)
        if run["code"] != 0 and not self._dir_exists(normalized):
            raise _remote_error(run["stderr"], f"could not create {path}")

    def ensure_dirs(self, paths: list[str]) -> None:
        targets: set[str] = set()
        for path in paths:
            if not path:
                continue
            normalized = posixpath.normpath(path)
            while normalized not in {"", ".", "/"}:
                targets.add(normalized)
                normalized = posixpath.dirname(normalized)
        ordered = sorted(targets, key=lambda item: item.count("/"))
        # One sftp process creates every missing ancestor and one verifies them,
        # instead of spawning two processes per path segment.  ``-mkdir`` ignores
        # "already exists"; the ordered ``ls`` fails if a directory is still absent.
        for start in range(0, len(ordered), MAX_SFTP_BATCH_DIRS):
            chunk = ordered[start:start + MAX_SFTP_BATCH_DIRS]
            created = self._batch(
                [f"-mkdir {sftp_quote(path)}" for path in chunk], check=False)
            verified = self._batch(
                [f"ls -d {sftp_quote(path)}" for path in chunk], check=False)
            if verified["code"] != 0:
                detail = "\n".join(part for part in (
                    str(created.get("stderr") or "").strip(),
                    str(verified.get("stderr") or "").strip(),
                ) if part)
                raise _remote_error(detail, f"could not create {chunk[-1]}")

    def remove(self, path: str) -> None:
        for command in ("rm", "rmdir"):
            run = self._batch([f"{command} {sftp_quote(path)}"], check=False)
            if run["code"] == 0:
                return
        raise NotFoundError(f"Remote path not found or not removable: {path}")

    def rename(self, old: str, new: str) -> None:
        # Never delete the destination unless the source actually exists.
        self.stat(old)
        run = self._batch([f"rename {sftp_quote(old)} {sftp_quote(new)}"], check=False)
        if run["code"] == 0:
            return
        self.stat(old)
        run = self._batch([
            f"-rm {sftp_quote(new)}",
            f"rename {sftp_quote(old)} {sftp_quote(new)}",
        ], check=False)
        if run["code"] != 0:
            raise _remote_error(run["stderr"], f"could not move {old} to {new}")

    def download(self, remote: str, local: Path) -> None:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(f".mariana-{local.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            run = self._batch(
                [f"get -p {sftp_quote(remote)} {sftp_quote(str(temporary))}"],
                check=False)
            if run["code"] != 0 or not temporary.is_file():
                raise _remote_error(run["stderr"], f"could not download {remote}")
            os.replace(temporary, local)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def upload(self, local: Path, remote: str) -> None:
        local = Path(local)
        if not local.is_file():
            raise NotFoundError(f"Local file not found: {local}")
        remote_dir = posixpath.dirname(remote) or "."
        remote_tmp = posixpath.join(remote_dir, f".mariana-tmp-{uuid.uuid4().hex[:10]}")
        run = self._batch([
            f"put -p {sftp_quote(str(local))} {sftp_quote(remote_tmp)}",
            f"-rm {sftp_quote(remote)}",
            f"rename {sftp_quote(remote_tmp)} {sftp_quote(remote)}",
        ], check=False)
        if run["code"] != 0:
            try:
                self._batch([f"-rm {sftp_quote(remote_tmp)}"], check=False)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            raise _remote_error(run["stderr"], f"could not upload {remote}")

    def download_many(self, items: list[dict]) -> list[dict]:
        results: list[dict] = [
            {"remote": item["remote"], "local": item["local"], "ok": False, "error": ""}
            for item in items
        ]
        pending = list(range(len(items)))
        chunks = [pending[index:index + MAX_SFTP_BATCH_FILES]
                  for index in range(0, len(pending), MAX_SFTP_BATCH_FILES)]
        for chunk in chunks:
            prepared = []
            for index in chunk:
                item = items[index]
                remote = Path(str(item["local"]))
                remote.parent.mkdir(parents=True, exist_ok=True)
                temporary = remote.with_name(
                    f".mariana-{remote.name}.{uuid.uuid4().hex[:8]}.part")
                prepared.append((index, temporary))
            commands = [
                f"get -p {sftp_quote(str(items[index]['remote']))} "
                f"{sftp_quote(str(temporary))}"
                for index, temporary in prepared
            ]
            try:
                run = self._batch(commands, check=True)
            except StudioError:
                run = None
            if run is not None:
                for index, temporary in prepared:
                    local = Path(str(items[index]["local"]))
                    try:
                        if not temporary.is_file():
                            raise NotFoundError(
                                f"Remote path not found: {items[index]['remote']}")
                        os.replace(temporary, local)
                    except (OSError, StudioError) as error:
                        try:
                            temporary.unlink(missing_ok=True)
                        except OSError:
                            pass
                        results[index] = {"remote": items[index]["remote"],
                                          "local": items[index]["local"], "ok": False,
                                          "error": str(error)}
                    else:
                        results[index] = {"remote": items[index]["remote"],
                                          "local": items[index]["local"], "ok": True,
                                          "error": ""}
                continue
            # A failing batch falls back to per-file transfers so one bad path does
            # not block the rest of a large sync.
            for index, temporary in prepared:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                item = items[index]
                try:
                    self.download(str(item["remote"]), Path(str(item["local"])))
                except (StudioError, OSError) as error:
                    results[index] = {"remote": item["remote"], "local": item["local"],
                                      "ok": False, "error": str(error)}
                else:
                    results[index] = {"remote": item["remote"], "local": item["local"],
                                      "ok": True, "error": ""}
        return results

    def upload_many(self, items: list[dict]) -> list[dict]:
        results: list[dict] = [
            {"local": item["local"], "remote": item["remote"], "ok": False, "error": ""}
            for item in items
        ]
        pending = list(range(len(items)))
        chunks = [pending[index:index + MAX_SFTP_BATCH_FILES]
                  for index in range(0, len(pending), MAX_SFTP_BATCH_FILES)]
        for chunk in chunks:
            prepared = []
            commands: list[str] = []
            for index in chunk:
                item = items[index]
                local = Path(str(item["local"]))
                remote = str(item["remote"])
                remote_tmp = posixpath.join(
                    posixpath.dirname(remote) or ".",
                    f".mariana-tmp-{uuid.uuid4().hex[:10]}")
                prepared.append((index, remote_tmp))
                commands.append(
                    f"put -p {sftp_quote(str(local))} {sftp_quote(remote_tmp)}")
                commands.append(f"-rm {sftp_quote(remote)}")
                commands.append(
                    f"rename {sftp_quote(remote_tmp)} {sftp_quote(remote)}")
            try:
                run = self._batch(commands, check=True)
            except StudioError:
                run = None
            if run is not None:
                for index, _remote_tmp in prepared:
                    item = items[index]
                    results[index] = {"local": item["local"], "remote": item["remote"],
                                      "ok": True, "error": ""}
                continue
            for index, remote_tmp in prepared:
                try:
                    self._batch([f"-rm {sftp_quote(remote_tmp)}"], check=False)
                except Exception:  # noqa: BLE001
                    pass
                item = items[index]
                try:
                    self.upload(Path(str(item["local"])), str(item["remote"]))
                except (StudioError, OSError) as error:
                    results[index] = {"local": item["local"], "remote": item["remote"],
                                      "ok": False, "error": str(error)}
                else:
                    results[index] = {"local": item["local"], "remote": item["remote"],
                                      "ok": True, "error": ""}
        return results


class SshCliTransport(SftpCliTransport):
    """SSH connection: SFTP for files and ``ssh`` for commands."""

    protocol = "ssh"
    supports_exec = True

    def exec(self, command: str, *, timeout: float | None = None) -> dict:
        if not command or _CONTROL.search(command) or "\x00" in command:
            raise BadRequestError("Give the remote command to run")
        args = [
            "ssh", "-T",
            *_ssh_common_options(
                self.connection, connect_timeout=self.connect_timeout, port_flag="-p"),
            _target(self.connection), command,
        ]
        budget = max(1.0, float(timeout or self.io_timeout))
        result = _run_process(args, timeout=budget)
        if result["code"] == 255:
            raise _remote_error(result["stderr"], "ssh failed")
        return {
            "stdout": result["stdout"], "stderr": result["stderr"],
            "exit_code": result["code"], "truncated": result["truncated"],
            "duration_ms": result["duration_ms"],
        }


def _scp_safe(value: str) -> str:
    text = str(value or "")
    if _SCP_UNSAFE.search(text):
        raise BadRequestError(
            "SCP paths cannot contain whitespace or shell metacharacters; rename the path "
            "or use an SFTP connection for this transfer")
    return text


class ScpCliTransport(SftpCliTransport):
    """SCP transfers with SFTP listing and rename support."""

    protocol = "scp"

    def _prefix(self) -> list[str]:
        return [
            "scp", "-q", "-p",
            *_ssh_common_options(
                self.connection, connect_timeout=self.connect_timeout, port_flag="-P"),
        ]

    def _invoke(self, args: list[str]) -> None:
        result = _run_process(args, timeout=self.io_timeout)
        if result["code"] != 0:
            raise _remote_error(result["stderr"], "scp failed")

    def download(self, remote: str, local: Path) -> None:
        _scp_safe(remote)
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(f".mariana-{local.name}.{uuid.uuid4().hex[:8]}.part")
        target = f"{_target(self.connection)}:{_scp_safe(remote)}"
        try:
            self._invoke([*self._prefix(), target, str(temporary)])
            if not temporary.is_file():
                raise NotFoundError(f"Remote path not found: {remote}")
            os.replace(temporary, local)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def upload(self, local: Path, remote: str) -> None:
        _scp_safe(remote)
        local = Path(local)
        if not local.is_file():
            raise NotFoundError(f"Local file not found: {local}")
        remote_dir = posixpath.dirname(remote)
        remote_tmp = posixpath.join(remote_dir, f".mariana-tmp-{uuid.uuid4().hex[:10]}")
        if remote_dir and remote_dir not in {".", "/"}:
            self.ensure_dirs([remote_dir])
        target = f"{_target(self.connection)}:{_scp_safe(remote_tmp)}"
        self._invoke([*self._prefix(), str(local), target])
        try:
            self.rename(remote_tmp, remote)
        except Exception:
            try:
                self._batch([f"-rm {sftp_quote(remote_tmp)}"], check=False)
            except Exception:  # noqa: BLE001
                pass
            raise

    def mkdir(self, path: str) -> None:
        run = self._batch([f"-mkdir -p {sftp_quote(path)}"], check=False)
        if run["code"] != 0:
            raise _remote_error(run["stderr"], f"could not create {path}")

    def download_many(self, items: list[dict]) -> list[dict]:
        return Transport.download_many(self, items)

    def upload_many(self, items: list[dict]) -> list[dict]:
        return Transport.upload_many(self, items)


class FtpTransport(Transport):
    """FTP and explicit-TLS FTPS using the standard library."""

    protocol = "ftp"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._connection = None
        self._lock = threading.RLock()

    def _connect(self):
        if self._connection is not None:
            return self._connection
        import ftplib
        import ssl

        host = str(self.connection.get("host") or "").strip()
        if not host or _BAD_HOST.search(host) or host.startswith("-"):
            raise BadRequestError("The connection needs a valid host name or address")
        port = _port(self.connection)
        username = str(self.connection.get("username") or "").strip()
        password = str(self.connection.get("password") or "")
        timeout = self.connect_timeout
        try:
            if self.connection.get("protocol") == "ftps":
                context = ssl.create_default_context()
                if self.connection.get("verify_tls") is False:
                    context.check_hostname = False
                    context.verify_mode = ssl.CERT_NONE
                connection = ftplib.FTP_TLS(timeout=timeout, context=context)
                connection.connect(host, port)
                connection.login(username or "anonymous", password or "anonymous@")
                connection.prot_p()
            else:
                connection = ftplib.FTP(timeout=timeout)
                connection.connect(host, port)
                connection.login(username or "anonymous", password or "anonymous@")
            connection.encoding = "utf-8"
            try:
                connection.voidcmd("TYPE I")
            except Exception:  # noqa: BLE001 - some servers refuse before login only
                pass
        except ftplib.error_perm as error:
            message = str(error) or "login failed"
            if "530" in message or "login" in message.lower() or "auth" in message.lower():
                raise UpstreamError(
                    f"FTP authentication failed: {_bounded_text(message)}. Check the "
                    "username and password") from None
            raise UpstreamError(f"FTP error: {_bounded_text(message)}") from None
        except (ftplib.error_temp, ftplib.error_proto, OSError, EOFError) as error:
            raise _remote_error(str(error), "FTP connection failed") from None
        self._connection = connection
        return connection

    def close(self) -> None:
        with self._lock:
            connection, self._connection = self._connection, None
            if connection is not None:
                try:
                    connection.quit()
                except Exception:  # noqa: BLE001
                    try:
                        connection.close()
                    except Exception:  # noqa: BLE001
                        pass

    def _call(self, operation):
        import ftplib

        with self._lock:
            for attempt in range(2):
                connection = self._connect()
                try:
                    return operation(connection)
                except ftplib.error_perm as error:
                    code = str(getattr(error, "args", [""])[0])
                    if code.startswith("550") or code.startswith("553"):
                        raise NotFoundError(
                            f"Remote path not found or not permitted: {_bounded_text(error)}"
                        ) from None
                    if code.startswith("530"):
                        raise UpstreamError(
                            f"FTP authentication failed: {_bounded_text(error)}") from None
                    raise UpstreamError(f"FTP error: {_bounded_text(error)}") from None
                except (ftplib.error_temp, ftplib.error_proto, OSError, EOFError) as error:
                    try:
                        connection.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self._connection = None
                    if attempt == 1:
                        raise _remote_error(str(error), "FTP connection failed") from None
            raise UpstreamError("FTP operation failed")

    @staticmethod
    def _entry_from_facts(name: str, facts: dict) -> dict | None:
        if not name or name in {".", ".."}:
            return None
        raw_type = str(facts.get("type") or "").lower()
        if raw_type in {"cdir", "pdir"}:
            return None
        if raw_type == "dir":
            kind = "dir"
        elif raw_type == "file":
            kind = "file"
        elif "slink" in raw_type or "link" in raw_type:
            kind = "symlink"
        else:
            kind = "other"
        try:
            size = int(facts.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        mtime = 0.0
        modify = str(facts.get("modify") or "")
        if modify:
            digits = modify.split(".", 1)[0]
            try:
                mtime = float(calendar.timegm(time.strptime(digits[:14], "%Y%m%d%H%M%S")))
            except (ValueError, OverflowError):
                mtime = 0.0
        return {"name": name, "kind": kind, "size": size, "mtime": mtime,
                "mode": None, "link": ""}

    def _list_dir(self, connection, path: str) -> list[dict]:
        import ftplib

        try:
            entries = []
            for name, facts in connection.mlsd(path, facts=["type", "size", "modify"]):
                entry = self._entry_from_facts(name, dict(facts))
                if entry is not None:
                    entries.append(entry)
                    if len(entries) >= MAX_LIST_ENTRIES:
                        break
            return entries
        except (ftplib.error_perm, ftplib.error_proto) as error:
            code = str(getattr(error, "args", [""])[0])
            if code.startswith("550"):
                raise NotFoundError(f"Remote path not found: {path}") from None
            # Older servers may not implement MLSD; fall back to LIST parsing.
        lines: list[str] = []
        try:
            connection.retrlines(f"LIST {path}", lines.append)
        except ftplib.error_perm as error:
            code = str(getattr(error, "args", [""])[0])
            if code.startswith("550"):
                raise NotFoundError(f"Remote path not found: {path}") from None
            raise
        entries = []
        for line in lines:
            entry = parse_unix_list_line(line)
            if entry is not None:
                entries.append(entry)
                if len(entries) >= MAX_LIST_ENTRIES:
                    break
        return entries

    def list_dir(self, path: str) -> list[dict]:
        return self._call(lambda connection: self._list_dir(connection, path))

    def list_dirs(self, paths: list[str]) -> dict[str, list[dict]]:
        result: dict[str, list[dict]] = {}
        with self._lock:
            for path in paths:
                try:
                    result[path] = self.list_dir(path)
                except (StudioError, OSError):
                    result[path] = []
        return result

    def stat(self, path: str) -> dict:
        normalized = posixpath.normpath(path)
        if normalized in {".", "/"}:
            return {"name": posixpath.basename(normalized) or "/", "kind": "dir",
                    "size": 0, "mtime": 0.0, "mode": None, "link": ""}
        parent = posixpath.dirname(normalized) or "."
        name = posixpath.basename(normalized)
        for entry in self.list_dir(parent):
            if entry["name"] == name:
                return entry
        raise NotFoundError(f"Remote path not found: {path}")

    def mkdir(self, path: str) -> None:
        import ftplib

        normalized = posixpath.normpath(path)
        if normalized in {".", "/"}:
            return
        absolute = normalized.startswith("/")
        parts = [part for part in normalized.split("/") if part]
        prefix = "/" if absolute else ""
        target = prefix
        for part in parts:
            target = f"{target}{part}" if target in {"", "/"} else f"{target}/{part}"

            def create(connection, target=target):
                try:
                    connection.mkd(target)
                except ftplib.error_perm as error:
                    code = str(getattr(error, "args", [""])[0])
                    if not code.startswith("550"):
                        raise
                    try:
                        list(connection.mlsd(target))
                    except Exception:  # noqa: BLE001 - creation really failed
                        raise error from None
                return True

            self._call(create)

    def remove(self, path: str) -> None:
        import ftplib

        def delete(connection):
            try:
                connection.delete(path)
            except ftplib.error_perm:
                connection.rmd(path)
            return True

        self._call(delete)

    def rename(self, old: str, new: str) -> None:
        import ftplib

        def move(connection):
            try:
                connection.rename(old, new)
            except ftplib.error_perm as first:
                # Confirm the source exists before touching the destination.
                try:
                    connection.size(old)
                except ftplib.error_perm:
                    raise first from None
                try:
                    connection.delete(new)
                except ftplib.error_perm:
                    pass
                connection.rename(old, new)
            return True

        self._call(move)

    def _size(self, path: str) -> int | None:
        import ftplib

        def query(connection):
            try:
                return connection.size(path)
            except ftplib.error_perm as error:
                code = str(getattr(error, "args", [""])[0])
                if code.startswith("550"):
                    return None
                raise

        try:
            return self._call(query)
        except StudioError:
            return None

    def read_bytes(self, path: str, limit: int) -> bytes:
        import ftplib

        size = self._size(path)
        if size is not None and size > limit:
            raise TooLargeError(
                f"Remote file is {size} bytes, above the {limit} byte limit; download it "
                "or raise remote.max_transfer_bytes in Settings")
        buffer = io.BytesIO()

        def retrieve(connection):
            buffer.seek(0)
            buffer.truncate(0)

            def on_chunk(chunk: bytes) -> None:
                if buffer.tell() + len(chunk) > limit:
                    raise TooLargeError(
                        f"Remote file exceeds the {limit} byte read limit; raise "
                        "remote.max_transfer_bytes in Settings")
                buffer.write(chunk)

            connection.retrbinary(f"RETR {path}", on_chunk)
            return buffer.getvalue()

        try:
            return self._call(retrieve)
        except ftplib.error_perm as error:
            code = str(getattr(error, "args", [""])[0])
            if code.startswith("550"):
                raise NotFoundError(f"Remote path not found: {path}") from None
            raise UpstreamError(f"FTP error: {_bounded_text(error)}") from None

    def write_bytes(self, path: str, data: bytes, *, limit: int) -> None:
        if len(data) > limit:
            raise TooLargeError(
                f"Content is {len(data)} bytes, above the {limit} byte limit; raise "
                "remote.max_transfer_bytes in Settings")
        parent = posixpath.dirname(path)
        if parent and parent not in {".", "/"}:
            self.mkdir(parent)
        remote_tmp = posixpath.join(
            parent or ".", f".mariana-tmp-{uuid.uuid4().hex[:10]}")
        self._store(remote_tmp, data)
        try:
            self.rename(remote_tmp, path)
        except Exception:
            try:
                self.remove(remote_tmp)
            except Exception:  # noqa: BLE001
                pass
            raise

    def _store(self, path: str, data: bytes) -> None:
        def store(connection):
            connection.storbinary(f"STOR {path}", io.BytesIO(data))
            return True

        self._call(store)

    def download(self, remote: str, local: Path) -> None:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(f".mariana-{local.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            def retrieve(connection):
                with temporary.open("wb") as handle:
                    connection.retrbinary(f"RETR {remote}", handle.write)
                return True

            self._call(retrieve)
            os.replace(temporary, local)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def upload(self, local: Path, remote: str) -> None:
        local = Path(local)
        if not local.is_file():
            raise NotFoundError(f"Local file not found: {local}")
        parent = posixpath.dirname(remote)
        if parent and parent not in {".", "/"}:
            self.mkdir(parent)
        remote_tmp = posixpath.join(
            parent or ".", f".mariana-tmp-{uuid.uuid4().hex[:10]}")

        def store(connection):
            with local.open("rb") as handle:
                connection.storbinary(f"STOR {remote_tmp}", handle)
            return True

        self._call(store)
        try:
            self.rename(remote_tmp, remote)
        except Exception:
            try:
                self.remove(remote_tmp)
            except Exception:  # noqa: BLE001
                pass
            raise

    def download_many(self, items: list[dict]) -> list[dict]:
        results = []
        with self._lock:
            for item in items:
                try:
                    self.download(str(item["remote"]), Path(item["local"]))
                except (StudioError, OSError) as error:
                    results.append({"remote": item["remote"], "local": item["local"],
                                    "ok": False, "error": str(error)})
                else:
                    results.append({"remote": item["remote"], "local": item["local"],
                                    "ok": True, "error": ""})
        return results

    def upload_many(self, items: list[dict]) -> list[dict]:
        results = []
        with self._lock:
            for item in items:
                try:
                    self.upload(Path(item["local"]), str(item["remote"]))
                except (StudioError, OSError) as error:
                    results.append({"local": item["local"], "remote": item["remote"],
                                    "ok": False, "error": str(error)})
                else:
                    results.append({"local": item["local"], "remote": item["remote"],
                                    "ok": True, "error": ""})
        return results


class ParamikoTransport(Transport):
    """Optional paramiko-backed SSH/SFTP transport for password auth."""

    protocol = "sftp"
    supports_exec = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._paramiko = _load_paramiko()
        self._client = None
        self._sftp = None
        self._lock = threading.RLock()

    def _connect(self):
        if self._client is not None:
            return self._client, self._sftp
        client = self._paramiko.SSHClient()
        try:
            client.load_system_host_keys()
            known_hosts = str(self.connection.get("known_hosts") or "").strip()
            if known_hosts:
                client.load_host_keys(str(Path(known_hosts).expanduser()))
        except Exception:  # noqa: BLE001 - missing system files are fine
            pass
        strict = self.connection.get("strict_host_key", True)
        policy = (self._paramiko.RejectPolicy() if strict
                  else self._paramiko.AutoAddPolicy())
        client.set_missing_host_key_policy(policy)
        auth = str(self.connection.get("auth") or "agent")
        username = str(self.connection.get("username") or "").strip() or None
        kwargs = {
            "hostname": str(self.connection.get("host") or "").strip(),
            "port": _port(self.connection),
            "username": username,
            "timeout": self.connect_timeout,
            "banner_timeout": self.connect_timeout,
            "auth_timeout": self.connect_timeout,
        }
        if auth == "password":
            kwargs["password"] = str(self.connection.get("password") or "")
            kwargs["look_for_keys"] = False
            kwargs["allow_agent"] = False
        elif auth == "key":
            kwargs["key_filename"] = str(
                Path(str(self.connection.get("key_path") or "")).expanduser())
            passphrase = str(self.connection.get("passphrase") or "")
            if passphrase:
                kwargs["passphrase"] = passphrase
            kwargs["look_for_keys"] = False
            kwargs["allow_agent"] = False
        else:
            kwargs["look_for_keys"] = False
            kwargs["allow_agent"] = True
        try:
            client.connect(**kwargs)
        except Exception as error:  # noqa: BLE001 - map paramiko errors
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
            raise _paramiko_error(error, "SSH connection failed") from None
        self._client = client
        return client, self._sftp

    def _sftp_client(self):
        with self._lock:
            if self._sftp is not None:
                return self._sftp
            client, handle = self._connect()
            try:
                handle = client.open_sftp()
            except Exception as error:  # noqa: BLE001
                raise _paramiko_error(error, "could not open SFTP") from None
            self._sftp = handle
            return handle

    def close(self) -> None:
        with self._lock:
            sftp, self._sftp = self._sftp, None
            client, self._client = self._client, None
            if sftp is not None:
                try:
                    sftp.close()
                except Exception:  # noqa: BLE001
                    pass
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass

    def _stat_entry(self, name: str, attrs) -> dict:
        mode = int(getattr(attrs, "st_mode", 0) or 0)
        if stat_module.S_ISDIR(mode):
            kind = "dir"
        elif stat_module.S_ISLNK(mode):
            kind = "symlink"
        elif stat_module.S_ISREG(mode):
            kind = "file"
        else:
            kind = "other"
        return {
            "name": name, "kind": kind,
            "size": int(getattr(attrs, "st_size", 0) or 0),
            "mtime": float(getattr(attrs, "st_mtime", 0) or 0),
            "mode": mode or None, "link": "",
        }

    def list_dir(self, path: str) -> list[dict]:
        sftp = self._sftp_client()
        try:
            with self._lock:
                attributes = sftp.listdir_attr(path)
        except Exception as error:  # noqa: BLE001
            raise _paramiko_error(error, f"could not list {path}") from None
        entries = []
        for attrs in attributes:
            name = str(getattr(attrs, "filename", "") or "")
            if not name or name in {".", ".."} or attrs is None:
                continue
            entries.append(self._stat_entry(name, attrs))
            if len(entries) >= MAX_LIST_ENTRIES:
                break
        return entries

    def stat(self, path: str) -> dict:
        sftp = self._sftp_client()
        try:
            with self._lock:
                attrs = sftp.stat(path)
        except Exception as error:  # noqa: BLE001
            raise _paramiko_error(error, f"could not stat {path}") from None
        return self._stat_entry(posixpath.basename(posixpath.normpath(path)), attrs)

    def mkdir(self, path: str) -> None:
        sftp = self._sftp_client()
        normalized = posixpath.normpath(path)
        if normalized in {".", "/"}:
            return
        absolute = normalized.startswith("/")
        prefix = "/" if absolute else ""
        target = prefix
        for part in [item for item in normalized.split("/") if item]:
            target = f"{target}{part}" if target in {"", "/"} else f"{target}/{part}"
            try:
                with self._lock:
                    sftp.mkdir(target)
            except Exception:  # noqa: BLE001 - already exists or permission
                try:
                    with self._lock:
                        sftp.stat(target)
                except Exception as error:  # noqa: BLE001
                    raise _paramiko_error(error, f"could not create {target}") from None

    def write_bytes(self, path: str, data: bytes, *, limit: int) -> None:
        if len(data) > limit:
            raise TooLargeError(
                f"Content is {len(data)} bytes, above the {limit} byte limit; raise "
                "remote.max_transfer_bytes in Settings")
        parent = posixpath.dirname(path)
        if parent and parent not in {".", "/"}:
            self.mkdir(parent)
        sftp = self._sftp_client()
        remote_tmp = posixpath.join(
            parent or ".", f".mariana-tmp-{uuid.uuid4().hex[:10]}")
        try:
            with self._lock, sftp.open(remote_tmp, "wb") as handle:
                handle.write(data)
                handle.flush()
            try:
                with self._lock:
                    sftp.posix_rename(remote_tmp, path)
            except Exception:  # noqa: BLE001 - fall back to remove + rename
                try:
                    with self._lock:
                        sftp.remove(path)
                except Exception:  # noqa: BLE001
                    pass
                with self._lock:
                    sftp.rename(remote_tmp, path)
        except StudioError:
            raise
        except Exception as error:  # noqa: BLE001
            try:
                with self._lock:
                    sftp.remove(remote_tmp)
            except Exception:  # noqa: BLE001
                pass
            raise _paramiko_error(error, f"could not write {path}") from None

    def read_bytes(self, path: str, limit: int) -> bytes:
        sftp = self._sftp_client()
        try:
            with self._lock:
                attrs = sftp.stat(path)
            size = int(getattr(attrs, "st_size", 0) or 0)
            if size > limit:
                raise TooLargeError(
                    f"Remote file is {size} bytes, above the {limit} byte limit; download "
                    "it or raise remote.max_transfer_bytes in Settings")
            with self._lock, sftp.open(path, "rb") as handle:
                data = handle.read(limit + 1)
        except StudioError:
            raise
        except Exception as error:  # noqa: BLE001
            raise _paramiko_error(error, f"could not read {path}") from None
        if len(data) > limit:
            raise TooLargeError(
                f"Remote file exceeds the {limit} byte read limit; raise "
                "remote.max_transfer_bytes in Settings")
        return data

    def download(self, remote: str, local: Path) -> None:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(f".mariana-{local.name}.{uuid.uuid4().hex[:8]}.part")
        sftp = self._sftp_client()
        try:
            with self._lock:
                sftp.get(remote, str(temporary))
            os.replace(temporary, local)
        except Exception as error:  # noqa: BLE001
            raise _paramiko_error(error, f"could not download {remote}") from None
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def upload(self, local: Path, remote: str) -> None:
        local = Path(local)
        if not local.is_file():
            raise NotFoundError(f"Local file not found: {local}")
        parent = posixpath.dirname(remote)
        if parent and parent not in {".", "/"}:
            self.mkdir(parent)
        remote_tmp = posixpath.join(
            parent or ".", f".mariana-tmp-{uuid.uuid4().hex[:10]}")
        sftp = self._sftp_client()
        try:
            with self._lock:
                sftp.put(str(local), remote_tmp)
            try:
                with self._lock:
                    sftp.posix_rename(remote_tmp, remote)
            except Exception:  # noqa: BLE001
                try:
                    with self._lock:
                        sftp.remove(remote)
                except Exception:  # noqa: BLE001
                    pass
                with self._lock:
                    sftp.rename(remote_tmp, remote)
        except Exception as error:  # noqa: BLE001
            try:
                with self._lock:
                    sftp.remove(remote_tmp)
            except Exception:  # noqa: BLE001
                pass
            raise _paramiko_error(error, f"could not upload {remote}") from None

    def remove(self, path: str) -> None:
        sftp = self._sftp_client()
        try:
            with self._lock:
                try:
                    sftp.remove(path)
                except Exception:  # noqa: BLE001 - might be a directory
                    sftp.rmdir(path)
        except Exception as error:  # noqa: BLE001
            raise _paramiko_error(error, f"could not remove {path}") from None

    def rename(self, old: str, new: str) -> None:
        sftp = self._sftp_client()
        try:
            with self._lock:
                try:
                    sftp.posix_rename(old, new)
                except Exception as first:  # noqa: BLE001
                    try:
                        sftp.stat(old)
                    except Exception:
                        raise first from None
                    try:
                        sftp.remove(new)
                    except Exception:  # noqa: BLE001
                        pass
                    sftp.rename(old, new)
        except Exception as error:  # noqa: BLE001
            raise _paramiko_error(error, f"could not move {old} to {new}") from None

    def exec(self, command: str, *, timeout: float | None = None) -> dict:
        if not command or _CONTROL.search(command) or "\x00" in command:
            raise BadRequestError("Give the remote command to run")
        client, _ = self._connect()
        budget = max(1.0, float(timeout or self.io_timeout))
        started = time.monotonic()
        try:
            with self._lock:
                _stdin, stdout, stderr = client.exec_command(command, timeout=budget)
            channel = stdout.channel
            channel.settimeout(budget)
            out = bytearray()
            err = bytearray()
            truncated = False
            deadline = time.monotonic() + budget
            while True:
                if channel.recv_ready():
                    chunk = channel.recv(16_384)
                    if len(out) < MAX_COMMAND_OUTPUT:
                        out.extend(chunk[:max(0, MAX_COMMAND_OUTPUT - len(out))])
                    else:
                        truncated = True
                if channel.recv_stderr_ready():
                    chunk = channel.recv_stderr(16_384)
                    if len(err) < MAX_COMMAND_OUTPUT:
                        err.extend(chunk[:max(0, MAX_COMMAND_OUTPUT - len(err))])
                    else:
                        truncated = True
                if channel.exit_status_ready() and not channel.recv_ready() \
                        and not channel.recv_stderr_ready():
                    break
                if time.monotonic() > deadline:
                    channel.close()
                    raise UpstreamError(
                        f"The remote command timed out after {budget:g}s; raise the "
                        "command timeout or check the server")
                time.sleep(0.02)
            exit_code = channel.recv_exit_status()
        except StudioError:
            raise
        except Exception as error:  # noqa: BLE001
            raise _paramiko_error(error, "remote command failed") from None
        return {
            "stdout": out.decode("utf-8", errors="replace"),
            "stderr": err.decode("utf-8", errors="replace"),
            "exit_code": exit_code, "truncated": truncated,
            "duration_ms": round((time.monotonic() - started) * 1000, 1),
        }


def build_transport(connection: dict, *, tmp_dir: Path, connect_timeout: float = 15.0,
                    io_timeout: float = 120.0) -> Transport:
    """Build the transport for one validated connection record."""
    protocol = str(connection.get("protocol") or "ssh").strip().lower()
    if protocol not in PROTOCOLS:
        raise BadRequestError(
            "protocol must be one of: " + ", ".join(PROTOCOLS))
    kwargs = {"tmp_dir": tmp_dir, "connect_timeout": connect_timeout,
              "io_timeout": io_timeout}
    if protocol in SSH_PROTOCOLS and _needs_paramiko(connection):
        return ParamikoTransport(connection, **kwargs)
    if protocol in FTP_PROTOCOLS:
        return FtpTransport(connection, **kwargs)
    if protocol == "ssh":
        return SshCliTransport(connection, **kwargs)
    if protocol == "scp":
        return ScpCliTransport(connection, **kwargs)
    return SftpCliTransport(connection, **kwargs)


def binary_status() -> dict:
    """Which command-line clients are available for remote connections."""
    return {
        "ssh": bool(shutil.which("ssh")),
        "sftp": bool(shutil.which("sftp")),
        "scp": bool(shutil.which("scp")),
        "paramiko": _paramiko_available(),
    }


def _paramiko_available() -> bool:
    try:
        __import__("paramiko")
    except Exception:  # noqa: BLE001
        return False
    return True


def encode_base64(data: bytes) -> str:
    """Base64 text for binary remote file responses."""
    return base64.b64encode(data).decode("ascii")


__all__ = [
    "AUTH_METHODS", "DEFAULT_PORTS", "FTP_PROTOCOLS", "PROTOCOLS", "SSH_PROTOCOLS",
    "Transport", "FtpTransport", "SftpCliTransport", "SshCliTransport",
    "ScpCliTransport", "ParamikoTransport", "build_transport", "binary_status",
    "parse_unix_list_line", "sftp_quote", "encode_base64",
]
