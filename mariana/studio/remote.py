"""Remote servers and remote folders for Studio.

Connections (SSH, SFTP, SCP, FTP, FTPS) live encrypted at
``agent-workspace/remote/connections.json``.  A remote folder can be opened as
a normal IDE workspace backed by a local mirror; the IDE then works at local
speed while :meth:`RemoteService.sync_workspace` moves changes in either
direction and :meth:`RemoteService.note_local_change` pushes saves in the
background with conflict detection.  Direct file, search and command operations
are exposed for scripts and the remote panel.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from ..agents.aml import slugify
from ..agents.envguard import redact_text
from ..workspace import ensure_workspace, read_json, write_json
from .errors import (
    BadRequestError, ConflictError, NotFoundError, StudioError, TooLargeError,
    UnavailableError, UpstreamError,
)
from .ide import MANIFEST, WORKSPACE_ID
from .remote_protocols import (
    AUTH_METHODS, DEFAULT_PORTS, FTP_PROTOCOLS, PROTOCOLS, SSH_PROTOCOLS,
    binary_status, build_transport, encode_base64,
)
from .vault import SecretVault, VaultError

MAX_CONNECTIONS = 64
MAX_NAME = 80
MAX_PATH = 4096
MAX_BASE_PATH = 1024
MAX_PATTERNS = 64
MAX_PATTERN_CHARS = 200
MAX_SEARCH_QUERY = 500
MAX_SEARCH_FILE_BYTES = 2_000_000
MAX_SEARCH_TOTAL_BYTES = 16_000_000
MAX_SEARCH_MATCHES = 100
MAX_SYNC_ACTIONS = 200
DEFAULT_EXCLUDES = (
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".pytest_cache", ".mypy_cache", "*.pyc",
)
_INTERNAL_EXCLUDES = (MANIFEST, ".mariana-tmp-*", ".mariana-*.part")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SECRET_FIELDS = ("password", "passphrase")
_CONNECTION_FIELDS = frozenset({
    "name", "protocol", "host", "port", "username", "password", "passphrase",
    "key_path", "auth", "base_path", "known_hosts", "strict_host_key",
    "verify_tls", "timeout", "enabled",
})
_UPDATE_FLAGS = frozenset({"clear_password", "clear_passphrase"})
_SETTING_DEFAULTS = {
    "enabled": True,
    "strict_host_key": True,
    "connect_timeout": 15,
    "command_timeout": 120,
    "max_transfer_bytes": 32 * 1024 * 1024,
    "max_tree_entries": 10_000,
    "auto_sync": True,
}


def _text(value, field: str, limit: int, *, allow_empty: bool = True) -> str:
    text = str(value if value is not None else "").strip()
    if _CONTROL.search(text) or "\n" in text or "\r" in text:
        raise BadRequestError(f"{field} cannot contain control characters")
    if len(text) > limit:
        raise BadRequestError(f"{field} is limited to {limit} characters")
    if not text and not allow_empty:
        raise BadRequestError(f"{field} is required")
    return text


def _normalize_base_path(value) -> str:
    raw = _text(value, "base_path", MAX_BASE_PATH).replace("\\", "/")
    if not raw:
        return "."
    if raw.startswith("~"):
        raise BadRequestError(
            "base_path must be a POSIX path on the server, not a local ~ path; use a "
            "path relative to the login folder or an absolute path")
    normalized = posixpath.normpath(raw)
    if normalized == ".":
        return "."
    if normalized == ".." or normalized.startswith("../"):
        raise BadRequestError("base_path must stay within the server's login folder or root")
    return normalized


def _normalize_relative(value, *, allow_root: bool = True, field: str = "path") -> str:
    raw = _text(value, field, MAX_PATH)
    if not raw:
        if allow_root:
            return ""
        raise BadRequestError("A remote file path is required")
    if raw.startswith("/"):
        raise BadRequestError(
            f"{field} must be relative to the connection's base folder, not an absolute path")
    normalized = posixpath.normpath(raw)
    if normalized == ".":
        if allow_root:
            return ""
        raise BadRequestError("A remote file path is required")
    if normalized == ".." or normalized.startswith("../"):
        raise BadRequestError(f"{field} must stay inside the connection's base folder")
    if _CONTROL.search(normalized) or "\n" in normalized:
        raise BadRequestError(f"{field} cannot contain control characters")
    return normalized


def _clean_excludes(value) -> list[str]:
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise BadRequestError("exclude must be a list of path patterns")
    cleaned = []
    for item in value[:MAX_PATTERNS]:
        pattern = _text(item, "exclude pattern", MAX_PATTERN_CHARS)
        pattern = pattern.strip().strip("/")
        if not pattern or pattern in cleaned:
            continue
        if pattern.startswith("..") or "/../" in pattern:
            raise BadRequestError("exclude patterns must stay inside the workspace")
        cleaned.append(pattern)
    return cleaned


def _excluded(relative: str, patterns) -> bool:
    if not relative:
        return False
    parts = relative.split("/")
    for pattern in patterns:
        if not pattern:
            continue
        if "/" in pattern:
            if fnmatch.fnmatchcase(relative, pattern):
                return True
            prefix = pattern.rstrip("/")
            if relative.startswith(prefix + "/"):
                return True
        elif any(fnmatch.fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def _same_mtime(left: float, right: float) -> bool:
    return abs(float(left or 0.0) - float(right or 0.0)) < 0.01


def _join_rel(root: str, child: str) -> str:
    if not root:
        return child
    if not child:
        return root
    return f"{root}/{child}"


class RemoteService:
    """Encrypted connections, remote operations and remote IDE workspaces."""

    def __init__(self, root: Path, *, settings=None, vault: SecretVault | None = None,
                 ide=None, jobs=None):
        self.root = Path(root).resolve()
        self.ide = ide
        self.jobs = jobs
        self._server_settings = settings if callable(settings) else (lambda: settings or {})
        self.workspace = ensure_workspace(self.root)
        self.base = self.workspace / "remote"
        self.state_dir = self.base / "state"
        self.tmp_dir = self.base / "tmp"
        for folder in (self.base, self.state_dir, self.tmp_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self.connections_file = self.base / "connections.json"
        self.vault = vault or SecretVault(self.root)
        self._lock = threading.RLock()
        self._connections_cache: dict[str, dict] | None = None
        self._connections_signature = None
        self._transports: dict[str, tuple[str, object]] = {}
        self._sync_locks: dict[str, threading.RLock] = {}
        self._auto_cond = threading.Condition()
        self._auto_pending: dict[str, set[tuple[str, bool]]] = {}
        self._auto_thread: threading.Thread | None = None
        self._closed = False

    # -- settings and access ------------------------------------------------
    def _remote_settings(self) -> dict:
        try:
            supplied = self._server_settings().get("remote")
        except Exception:  # noqa: BLE001 - settings failures keep safe defaults
            supplied = None
        clean = dict(_SETTING_DEFAULTS)
        if isinstance(supplied, dict):
            for key, default in _SETTING_DEFAULTS.items():
                value = supplied.get(key, default)
                if isinstance(default, bool):
                    clean[key] = bool(value)
                else:
                    try:
                        clean[key] = max(1, int(value))
                    except (TypeError, ValueError, OverflowError):
                        clean[key] = default
        return clean

    def _require_enabled(self) -> dict:
        settings = self._remote_settings()
        if not settings["enabled"]:
            raise UnavailableError(
                "Remote access is disabled. Enable remote.enabled in Settings to use "
                "remote servers and folders")
        return settings

    def os_access(self) -> bool:
        if (os.environ.get("MARIANA_AGENT_ALLOW_OS") == "1"
                or os.environ.get("MARIANA_AGENT_ALLOW_SHELL") == "1"):
            return True
        try:
            return bool(self._server_settings().get("allow_os_access"))
        except Exception:  # noqa: BLE001
            return False

    # -- connection store ---------------------------------------------------
    def _load_connections(self) -> dict[str, dict]:
        path = self.connections_file
        try:
            info = path.stat()
            signature = (info.st_mtime_ns, info.st_size)
        except OSError:
            signature = None
        with self._lock:
            if (self._connections_cache is not None
                    and self._connections_signature == signature):
                return self._connections_cache
        entries: dict[str, dict] = {}
        if signature is not None:
            raw = read_json(path, {})
            if isinstance(raw, dict):
                document = raw.get("connections") if isinstance(raw.get("connections"), dict) else raw
                try:
                    document = self.vault.unprotect(document)
                except VaultError as error:
                    raise UpstreamError(
                        f"Could not decrypt remote connections: {error}. Check the secret "
                        "key or restore agent-workspace/secret.key") from None
                if isinstance(document, dict):
                    for key, value in document.items():
                        connection_id = str(key)
                        if (re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", connection_id)
                                and isinstance(value, dict)):
                            try:
                                record = self._restore_connection(connection_id, value)
                            except (TypeError, ValueError, OverflowError):
                                record = None
                            if record is not None:
                                entries[connection_id] = record
        with self._lock:
            self._connections_cache = entries
            self._connections_signature = signature
        return entries

    def _restore_connection(self, connection_id: str, value: dict) -> dict | None:
        protocol = str(value.get("protocol") or "ssh").lower()
        if protocol not in PROTOCOLS:
            return None
        host = str(value.get("host") or "").strip()
        if not host:
            return None
        record = {
            "id": connection_id,
            "name": str(value.get("name") or host)[:MAX_NAME],
            "protocol": protocol,
            "host": host,
            "port": int(value.get("port") or DEFAULT_PORTS.get(protocol, 22)),
            "username": str(value.get("username") or ""),
            "password": str(value.get("password") or ""),
            "passphrase": str(value.get("passphrase") or ""),
            "key_path": str(value.get("key_path") or ""),
            "auth": str(value.get("auth") or ("password" if protocol in FTP_PROTOCOLS else "agent")),
            "base_path": str(value.get("base_path") or "."),
            "known_hosts": str(value.get("known_hosts") or ""),
            "strict_host_key": bool(value.get("strict_host_key", True)),
            "verify_tls": bool(value.get("verify_tls", True)),
            "timeout": max(1, min(300, int(value.get("timeout") or 15))),
            "enabled": bool(value.get("enabled", True)),
            "created": float(value.get("created") or 0.0),
            "updated": float(value.get("updated") or 0.0),
        }
        return record

    def _save_connections(self, entries: dict[str, dict]) -> None:
        document = {"version": 1, "connections": entries}
        protected = self.vault.protect(document)
        write_json(self.connections_file, protected, mode=0o600)
        try:
            info = self.connections_file.stat()
            signature = (info.st_mtime_ns, info.st_size)
        except OSError:
            signature = None
        with self._lock:
            self._connections_cache = entries
            self._connections_signature = signature

    @staticmethod
    def _public_connection(connection: dict) -> dict:
        public = {key: value for key, value in connection.items() if key not in _SECRET_FIELDS}
        public["port"] = int(connection.get("port") or DEFAULT_PORTS.get(
            connection.get("protocol"), 22))
        public["has_password"] = bool(connection.get("password"))
        public["has_passphrase"] = bool(connection.get("passphrase"))
        return public

    def _connection_internal(self, connection_id: str) -> dict:
        connection = self._load_connections().get(str(connection_id or ""))
        if connection is None:
            raise NotFoundError(
                "Remote connection not found; refresh the connection list and try again")
        return connection

    def _clean_connection(self, payload: dict, existing: dict | None = None) -> dict:
        if not isinstance(payload, dict):
            raise BadRequestError("Connection data must be an object")
        unknown = set(payload) - _CONNECTION_FIELDS - _UPDATE_FLAGS
        if unknown:
            raise BadRequestError(
                "Connection has unknown fields: " + ", ".join(sorted(str(key) for key in unknown)))
        settings = self._remote_settings()
        old = existing or {}
        protocol = str(payload.get("protocol", old.get("protocol") or "ssh")).strip().lower()
        if protocol not in PROTOCOLS:
            raise BadRequestError("protocol must be one of: " + ", ".join(PROTOCOLS))
        host = _text(payload.get("host", old.get("host") or ""), "host", 255, allow_empty=False)
        if host.startswith("-") or "/" in host or any(ch.isspace() for ch in host):
            raise BadRequestError("host must be a plain host name or IP address")
        if "port" in payload and payload.get("port") not in (None, ""):
            try:
                port = int(payload["port"])
            except (TypeError, ValueError):
                raise BadRequestError("port must be a number") from None
            if not 1 <= port <= 65535:
                raise BadRequestError("port must be between 1 and 65535")
        else:
            old_port = old.get("port")
            if old_port and "protocol" not in payload:
                port = int(old_port)
            else:
                port = DEFAULT_PORTS.get(protocol, 22)
        name = _text(payload.get("name", old.get("name") or host), "name", MAX_NAME) or host
        username = _text(payload.get("username", old.get("username") or ""), "username", 128)
        if any(ch.isspace() for ch in username) or username.startswith("-"):
            raise BadRequestError("username must not contain spaces or start with a dash")
        base_path = _normalize_base_path(payload.get("base_path", old.get("base_path") or "."))
        auth = str(payload.get("auth", old.get("auth") or "agent")).strip().lower()
        if protocol in FTP_PROTOCOLS:
            auth = "password"
        elif auth not in AUTH_METHODS:
            raise BadRequestError("auth must be one of: " + ", ".join(AUTH_METHODS))
        key_path = _text(payload.get("key_path", old.get("key_path") or ""), "key_path", 1024)
        known_hosts = _text(
            payload.get("known_hosts", old.get("known_hosts") or ""), "known_hosts", 1024)
        strict = payload.get("strict_host_key", old.get(
            "strict_host_key", settings["strict_host_key"]))
        verify_tls = payload.get("verify_tls", old.get("verify_tls", True))
        enabled = payload.get("enabled", old.get("enabled", True))
        timeout_raw = payload.get("timeout", old.get("timeout", settings["connect_timeout"]))
        try:
            timeout = max(1, min(300, int(timeout_raw)))
        except (TypeError, ValueError, OverflowError):
            raise BadRequestError("timeout must be a number between 1 and 300") from None
        password = str(old.get("password") or "")
        if payload.get("clear_password"):
            password = ""
        elif "password" in payload:
            candidate = payload.get("password")
            if candidate is None:
                candidate = ""
            if not isinstance(candidate, str):
                raise BadRequestError("password must be text")
            if _CONTROL.search(candidate) or "\n" in candidate or "\r" in candidate:
                raise BadRequestError("password cannot contain control characters")
            if len(candidate) > 4096:
                raise BadRequestError("password is limited to 4096 characters")
            if candidate:
                password = candidate
        passphrase = str(old.get("passphrase") or "")
        if payload.get("clear_passphrase"):
            passphrase = ""
        elif "passphrase" in payload:
            candidate = payload.get("passphrase")
            if candidate is None:
                candidate = ""
            if not isinstance(candidate, str):
                raise BadRequestError("passphrase must be text")
            if _CONTROL.search(candidate) or "\n" in candidate or "\r" in candidate:
                raise BadRequestError("passphrase cannot contain control characters")
            if len(candidate) > 4096:
                raise BadRequestError("passphrase is limited to 4096 characters")
            if candidate:
                passphrase = candidate
        if protocol in SSH_PROTOCOLS:
            if auth == "key" and not key_path:
                raise BadRequestError(
                    "Key authentication needs key_path pointing to a private key file")
            if auth == "password" and not password:
                raise BadRequestError(
                    "Password authentication needs a password; set one or choose key/agent")
        if auth != "key":
            passphrase = ""
        now = time.time()
        return {
            "id": str(old.get("id") or f"rc-{uuid.uuid4().hex[:12]}"),
            "name": name, "protocol": protocol, "host": host, "port": port,
            "username": username, "password": password, "passphrase": passphrase,
            "key_path": key_path, "auth": auth, "base_path": base_path,
            "known_hosts": known_hosts, "strict_host_key": bool(strict),
            "verify_tls": bool(verify_tls), "timeout": timeout, "enabled": bool(enabled),
            "created": float(old.get("created") or now), "updated": now,
        }

    def list_connections(self) -> list[dict]:
        entries = self._load_connections()
        items = [self._public_connection(entry) for entry in entries.values()]
        items.sort(key=lambda item: (str(item.get("name") or "").lower(), item["id"]))
        return items

    def describe_connection(self, connection_id: str) -> dict:
        return self._public_connection(self._connection_internal(connection_id))

    def create_connection(self, payload: dict) -> dict:
        entries = self._load_connections()
        if len(entries) >= MAX_CONNECTIONS:
            raise ConflictError(
                f"Studio holds at most {MAX_CONNECTIONS} remote connections; delete an unused "
                "one first")
        record = self._clean_connection(payload)
        if record["id"] in entries:
            raise ConflictError("A connection with this id already exists")
        entries[record["id"]] = record
        self._save_connections(entries)
        return self._public_connection(record)

    def update_connection(self, connection_id: str, payload: dict) -> dict:
        entries = self._load_connections()
        existing = entries.get(str(connection_id or ""))
        if existing is None:
            raise NotFoundError("Remote connection not found")
        record = self._clean_connection(payload, existing)
        entries[record["id"]] = record
        self._save_connections(entries)
        self._drop_transport(record["id"])
        return self._public_connection(record)

    def delete_connection(self, connection_id: str, *, force: bool = False) -> dict:
        entries = self._load_connections()
        key = str(connection_id or "")
        if key not in entries:
            raise NotFoundError("Remote connection not found")
        linked = self._linked_workspaces(key)
        if linked and not force:
            names = ", ".join(item["name"] for item in linked[:5])
            raise ConflictError(
                f"This connection is used by remote workspace(s): {names}. Detach them or "
                "pass force=true to delete the connection anyway")
        del entries[key]
        self._save_connections(entries)
        self._drop_transport(key)
        return {"deleted": True, "id": key}

    def test_connection(self, connection_id: str) -> dict:
        self._require_enabled()
        connection = self._connection_internal(connection_id)
        if not connection.get("enabled", True):
            raise BadRequestError(
                "This remote connection is disabled; enable it before testing")
        transport = self._transport(connection)
        started = time.monotonic()
        try:
            full = self._full_path(connection, "")
            entry = transport.stat(full)
            if entry.get("kind") != "dir":
                raise BadRequestError(
                    f"The remote base path {connection.get('base_path') or '.'} is not a folder")
            listing = transport.list_dir(full)
        except StudioError:
            self._drop_transport(connection["id"])
            raise
        except OSError as error:
            self._drop_transport(connection["id"])
            raise UpstreamError(
                f"Remote connection test failed: {redact_text(str(error), 300)}") from None
        return {
            "ok": True, "connection_id": connection["id"],
            "protocol": connection["protocol"], "host": connection["host"],
            "port": int(connection["port"]),
            "username": connection.get("username") or "",
            "base_path": connection.get("base_path") or ".",
            "entries": len(listing), "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "binaries": binary_status(),
        }

    # -- transports and paths ----------------------------------------------
    def _transport(self, connection: dict):
        settings = self._remote_settings()
        signature = json.dumps(
            {key: value for key, value in connection.items()
             if key not in {"created", "updated"}}, sort_keys=True, default=str)
        with self._lock:
            cached = self._transports.get(connection["id"])
            if cached is not None and cached[0] == signature:
                return cached[1]
            if cached is not None:
                try:
                    cached[1].close()
                except Exception:  # noqa: BLE001
                    pass
                self._transports.pop(connection["id"], None)
        transport = build_transport(
            connection, tmp_dir=self.tmp_dir,
            connect_timeout=max(1, int(connection.get("timeout") or settings["connect_timeout"])),
            io_timeout=max(30, int(settings["command_timeout"])),
        )
        with self._lock:
            self._transports[connection["id"]] = (signature, transport)
        return transport

    def _drop_transport(self, connection_id: str) -> None:
        with self._lock:
            cached = self._transports.pop(str(connection_id), None)
        if cached is not None:
            try:
                cached[1].close()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
        with self._auto_cond:
            self._auto_cond.notify_all()
        thread = self._auto_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            transports = list(self._transports.values())
            self._transports.clear()
        for _signature, transport in transports:
            try:
                transport.close()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _full_path(connection: dict, relative: str) -> str:
        base = _normalize_base_path(connection.get("base_path") or ".")
        rel = _normalize_relative(relative)
        if base == ".":
            full = rel or "."
        elif rel:
            full = posixpath.join(base, rel)
        else:
            full = base
        full = posixpath.normpath(full)
        if full.startswith("./"):
            full = full[2:]
        if base.startswith("/"):
            root = "/" if base == "/" else base.rstrip("/")
            if root != "/" and full != root and not full.startswith(root + "/"):
                raise BadRequestError("Paths must stay inside the connection's base folder")
        return full or "."

    def _connection(self, connection_id: str, *, require_enabled: bool = True) -> dict:
        if require_enabled:
            self._require_enabled()
        connection = self._connection_internal(connection_id)
        if not connection.get("enabled", True):
            raise BadRequestError(
                "This remote connection is disabled; enable it in the remote panel first")
        return connection

    # -- direct file operations --------------------------------------------
    def list_dir(self, connection_id: str, path: str = "") -> dict:
        connection = self._connection(connection_id)
        rel = _normalize_relative(path)
        full = self._full_path(connection, rel)
        transport = self._transport(connection)
        entries = transport.list_dir(full)
        rows = []
        for entry in entries[:20_000]:
            name = str(entry.get("name") or "")
            if not name or name in {".", ".."}:
                continue
            rows.append({
                "name": name, "path": _join_rel(rel, name),
                "kind": entry.get("kind") or "other",
                "size": int(entry.get("size") or 0),
                "mtime": float(entry.get("mtime") or 0.0),
                "link": entry.get("link") or "",
            })
        rows.sort(key=lambda item: (0 if item["kind"] == "dir" else 1, item["name"].lower()))
        return {"connection_id": connection["id"], "path": rel,
                "entries": rows, "truncated": len(entries) >= 20_000}

    def stat(self, connection_id: str, path: str) -> dict:
        connection = self._connection(connection_id)
        rel = _normalize_relative(path, allow_root=False)
        transport = self._transport(connection)
        entry = transport.stat(self._full_path(connection, rel))
        return {
            "connection_id": connection["id"], "path": rel,
            "name": posixpath.basename(rel) or rel, "kind": entry.get("kind") or "other",
            "size": int(entry.get("size") or 0),
            "mtime": float(entry.get("mtime") or 0.0),
        }

    def tree(self, connection_id: str, path: str = "", *, limit: int | None = None,
             max_depth: int | None = None) -> dict:
        connection = self._connection(connection_id)
        settings = self._remote_settings()
        rel = _normalize_relative(path)
        transport = self._transport(connection)
        full = self._full_path(connection, rel)
        budget = max(1, min(int(limit or settings["max_tree_entries"]),
                            int(settings["max_tree_entries"])))
        entries, truncated = self._scan_tree(
            transport, full, excludes=_INTERNAL_EXCLUDES, max_entries=budget,
            max_depth=max_depth)
        rows = []
        for key, entry in entries.items():
            rows.append({
                "path": _join_rel(rel, key), "name": entry["name"],
                "kind": entry["kind"], "size": entry["size"], "mtime": entry["mtime"],
                "relative": key,
            })
        rows.sort(key=lambda item: item["path"])
        return {"connection_id": connection["id"], "path": rel,
                "entries": rows, "truncated": truncated}

    def read_file(self, connection_id: str, path: str, *,
                  max_bytes: int | None = None) -> dict:
        connection = self._connection(connection_id)
        settings = self._remote_settings()
        rel = _normalize_relative(path, allow_root=False)
        full = self._full_path(connection, rel)
        limit = int(settings["max_transfer_bytes"])
        if max_bytes is not None:
            try:
                limit = max(1, min(int(max_bytes), limit))
            except (TypeError, ValueError, OverflowError):
                raise BadRequestError("max_bytes must be a number") from None
        transport = self._transport(connection)
        entry = transport.stat(full)
        if entry.get("kind") == "dir":
            raise BadRequestError(f"{rel} is a folder, not a file")
        if int(entry.get("size") or 0) > limit:
            raise TooLargeError(
                f"Remote file {rel} is {entry.get('size')} bytes, above the {limit} byte "
                "limit; download it through a remote workspace or raise "
                "remote.max_transfer_bytes in Settings")
        data = transport.read_bytes(full, limit)
        binary = b"\x00" in data[:8192]
        content = ""
        encoding = "utf-8"
        if not binary:
            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError:
                binary = True
        if binary:
            encoding = "base64"
            content = encode_base64(data)
        return {
            "connection_id": connection["id"], "path": rel, "size": len(data),
            "content": content, "encoding": encoding, "binary": binary,
            "truncated": False, "sha256": hashlib.sha256(data).hexdigest(),
        }

    def write_file(self, connection_id: str, path: str, *, content=None,
                   content_base64=None) -> dict:
        connection = self._connection(connection_id)
        settings = self._remote_settings()
        rel = _normalize_relative(path, allow_root=False)
        full = self._full_path(connection, rel)
        if content is not None and content_base64 is not None:
            raise BadRequestError("Send either content or content_base64, not both")
        if content_base64 is not None:
            if not isinstance(content_base64, str):
                raise BadRequestError("content_base64 must be base64 text")
            try:
                import base64
                data = base64.b64decode(content_base64, validate=True)
            except Exception:  # noqa: BLE001
                raise BadRequestError("content_base64 is not valid base64") from None
        else:
            text = "" if content is None else str(content)
            data = text.encode("utf-8")
        limit = int(settings["max_transfer_bytes"])
        if len(data) > limit:
            raise TooLargeError(
                f"Content is {len(data)} bytes, above the {limit} byte limit; raise "
                "remote.max_transfer_bytes in Settings")
        transport = self._transport(connection)
        transport.write_bytes(full, data, limit=limit)
        return {
            "connection_id": connection["id"], "path": rel, "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "written": True,
        }

    def create_folder(self, connection_id: str, path: str) -> dict:
        connection = self._connection(connection_id)
        rel = _normalize_relative(path, allow_root=False)
        full = self._full_path(connection, rel)
        transport = self._transport(connection)
        transport.ensure_dirs([full])
        return {"connection_id": connection["id"], "path": rel, "created": True}

    def delete_path(self, connection_id: str, path: str, *,
                    recursive: bool = False) -> dict:
        connection = self._connection(connection_id)
        rel = _normalize_relative(path, allow_root=False)
        full = self._full_path(connection, rel)
        transport = self._transport(connection)
        entry = transport.stat(full)
        kind = entry.get("kind")
        removed = 0
        if kind == "dir":
            if recursive:
                children, truncated = self._scan_tree(
                    transport, full, excludes=(), max_entries=20_000)
                if truncated:
                    raise BadRequestError(
                        "Folder has too many entries to delete recursively; delete it in parts")
                files = [child for child, item in children.items()
                         if item["kind"] in {"file", "symlink", "other"}]
                dirs = [child for child, item in children.items() if item["kind"] == "dir"]
                for child in sorted(files, key=lambda item: item.count("/"), reverse=True):
                    transport.remove(posixpath.join(full, child))
                    removed += 1
                for child in sorted(dirs, key=lambda item: item.count("/"), reverse=True):
                    transport.remove(posixpath.join(full, child))
                    removed += 1
                transport.remove(full)
                removed += 1
            else:
                listing = transport.list_dir(full)
                if listing:
                    raise ConflictError(
                        f"Remote folder {rel} is not empty; pass recursive=true to delete it")
                transport.remove(full)
                removed = 1
        else:
            transport.remove(full)
            removed = 1
        return {"connection_id": connection["id"], "path": rel, "deleted": True,
                "removed": removed, "recursive": bool(recursive)}

    def move_path(self, connection_id: str, source: str, destination: str) -> dict:
        connection = self._connection(connection_id)
        source_rel = _normalize_relative(source, allow_root=False)
        destination_rel = _normalize_relative(destination, allow_root=False)
        transport = self._transport(connection)
        source_full = self._full_path(connection, source_rel)
        destination_full = self._full_path(connection, destination_rel)
        transport.stat(source_full)
        parent = posixpath.dirname(destination_full)
        if parent and parent not in {".", "/"}:
            transport.ensure_dirs([parent])
        transport.rename(source_full, destination_full)
        return {"connection_id": connection["id"], "source": source_rel,
                "destination": destination_rel, "moved": True}

    def search(self, connection_id: str, query: str, *, path: str = "",
               regex: bool = False, case_sensitive: bool = False,
               limit: int = 50, max_files: int = 500) -> dict:
        connection = self._connection(connection_id)
        settings = self._remote_settings()
        rel = _normalize_relative(path)
        query_text = _text(query, "query", MAX_SEARCH_QUERY, allow_empty=False)
        try:
            limit = max(1, min(MAX_SEARCH_MATCHES, int(limit)))
            max_files = max(1, min(2000, int(max_files)))
        except (TypeError, ValueError, OverflowError):
            raise BadRequestError("limit and max_files must be numbers") from None
        pattern = None
        if regex:
            try:
                flags = 0 if case_sensitive else re.IGNORECASE
                pattern = re.compile(query_text, flags)
            except re.error as error:
                raise BadRequestError(f"Invalid regular expression: {error}") from None
        needle = query_text if case_sensitive else query_text.lower()
        transport = self._transport(connection)
        full = self._full_path(connection, rel)
        entries, truncated = self._scan_tree(
            transport, full, excludes=_INTERNAL_EXCLUDES,
            max_entries=int(settings["max_tree_entries"]))
        root_entry = transport.stat(full)
        if root_entry.get("kind") != "dir":
            raise BadRequestError(f"{rel or '.'} is not a folder")
        candidates: list[tuple[str, dict]] = []
        for key, entry in entries.items():
            if entry["kind"] != "file":
                continue
            if entry["size"] > MAX_SEARCH_FILE_BYTES:
                continue
            candidates.append((key, entry))
            if len(candidates) >= max_files:
                truncated = True
                break
        matches: list[dict] = []
        with tempfile.TemporaryDirectory(dir=self.tmp_dir, prefix="search-") as folder:
            temp_root = Path(folder)
            items = []
            sources: list[tuple[str, dict]] = []
            total_bytes = 0
            for rel_file, entry in candidates:
                if total_bytes + entry["size"] > MAX_SEARCH_TOTAL_BYTES:
                    truncated = True
                    break
                total_bytes += entry["size"]
                local = temp_root / hashlib.sha1(rel_file.encode()).hexdigest()
                items.append({"remote": posixpath.join(full, rel_file),
                              "local": str(local)})
                sources.append((rel_file, entry))
            results = transport.download_many(items) if items else []
            for (rel_file, _entry), item, result in zip(sources, items, results):
                if not result.get("ok"):
                    continue
                local = Path(item["local"])
                try:
                    data = local.read_bytes()
                except OSError:
                    continue
                if b"\x00" in data[:8192]:
                    continue
                text = data.decode("utf-8", errors="replace")
                for number, line in enumerate(text.splitlines(), 1):
                    if pattern is not None:
                        matched = bool(pattern.search(line))
                    else:
                        checked = line if case_sensitive else line.lower()
                        matched = needle in checked
                    if matched:
                        matches.append({
                            "path": _join_rel(rel, rel_file),
                            "line": number, "text": line[:400],
                        })
                        if len(matches) >= limit:
                            break
                if len(matches) >= limit:
                    break
        return {"connection_id": connection["id"], "query": query_text,
                "path": rel, "matches": matches, "truncated": truncated,
                "files_scanned": len(candidates)}

    # -- remote commands ----------------------------------------------------
    def exec_command(self, connection_id: str, command: str, *, cwd: str = "",
                     timeout: float | None = None) -> dict:
        connection = self._connection(connection_id)
        if not self.os_access():
            raise UnavailableError(
                "Remote commands are disabled. Enable OS access in Settings "
                "(allow_os_access) or start Studio with MARIANA_AGENT_ALLOW_SHELL=1")
        if connection["protocol"] != "ssh":
            raise BadRequestError(
                "Remote commands need a connection with protocol ssh; SFTP, SCP and FTP "
                "connections support file operations only")
        command_text = str(command if command is not None else "").strip()
        if not command_text:
            raise BadRequestError("Give the remote command to run")
        if len(command_text) > 8000:
            raise BadRequestError("command is limited to 8000 characters")
        if "\x00" in command_text:
            raise BadRequestError("command cannot contain NUL characters")
        settings = self._remote_settings()
        budget = float(settings["command_timeout"])
        if timeout is not None:
            try:
                budget = max(1.0, min(budget, float(timeout)))
            except (TypeError, ValueError, OverflowError):
                raise BadRequestError("timeout must be a number") from None
        cwd_rel = _normalize_relative(cwd)
        full_cwd = self._full_path(connection, cwd_rel)
        remote_command = command_text
        if full_cwd not in {"", "."}:
            remote_command = f"cd -- {shlex.quote(full_cwd)} && {command_text}"
        transport = self._transport(connection)
        result = transport.exec(remote_command, timeout=budget)
        return {
            "connection_id": connection["id"], "cwd": cwd_rel,
            "command": command_text, "exit_code": result.get("exit_code", 0),
            "stdout": result.get("stdout", ""), "stderr": result.get("stderr", ""),
            "truncated": bool(result.get("truncated")),
            "duration_ms": result.get("duration_ms", 0.0),
        }

    # -- tree scanning ------------------------------------------------------
    def _scan_tree(self, transport, full_root: str, *, excludes, max_entries: int,
                   max_depth: int | None = None) -> tuple[dict[str, dict], bool]:
        entries: dict[str, dict] = {}
        truncated = False
        root = posixpath.normpath(full_root or ".")
        queue: list[tuple[str, str]] = [(root, "")]
        while queue and not truncated:
            chunk = queue[:48]
            del queue[:48]
            listing = transport.list_dirs([full for full, _rel in chunk])
            for full_dir, rel_dir in chunk:
                for entry in listing.get(full_dir, []):
                    name = str(entry.get("name") or "")
                    if (not name or name in {".", ".."} or "/" in name
                            or "\x00" in name or "\n" in name or "\r" in name
                            or "\\" in name or _CONTROL.search(name)):
                        continue
                    rel = _join_rel(rel_dir, name)
                    if _excluded(rel, excludes):
                        continue
                    if len(entries) >= max_entries:
                        truncated = True
                        break
                    kind = entry.get("kind") or "other"
                    entries[rel] = {
                        "path": rel, "name": name, "kind": kind,
                        "size": int(entry.get("size") or 0),
                        "mtime": float(entry.get("mtime") or 0.0),
                    }
                    if kind == "dir" and (max_depth is None
                                          or rel.count("/") + 1 < max_depth):
                        queue.append((posixpath.join(full_dir, name), rel))
                if truncated:
                    break
        return entries, truncated

    # -- remote workspaces --------------------------------------------------
    def _manifest_path(self, workspace_id: str) -> Path:
        if not WORKSPACE_ID.fullmatch(str(workspace_id or "")):
            raise NotFoundError("Workspace not found")
        path = self.ide.workspaces_dir / workspace_id / MANIFEST
        if not path.is_file():
            raise NotFoundError("Workspace not found or is not a managed Studio workspace")
        return path

    def _read_manifest(self, workspace_id: str) -> dict:
        data = read_json(self._manifest_path(workspace_id), {})
        return data if isinstance(data, dict) else {}

    def _write_manifest(self, workspace_id: str, manifest: dict) -> None:
        write_json(self._manifest_path(workspace_id), manifest)

    def _remote_link(self, workspace_id: str) -> tuple[dict, dict]:
        manifest = self._read_manifest(workspace_id)
        remote = manifest.get("remote")
        if not isinstance(remote, dict) or not remote.get("connection_id"):
            raise BadRequestError(
                "This workspace is not linked to a remote server; open a remote folder first")
        return manifest, remote

    def _state_path(self, workspace_id: str) -> Path:
        return self.state_dir / f"{workspace_id}.json"

    def _load_state(self, workspace_id: str) -> dict:
        raw = read_json(self._state_path(workspace_id), {})
        if not isinstance(raw, dict):
            raw = {}
        files = raw.get("files")
        return {
            "version": 1, "workspace_id": workspace_id,
            "connection_id": str(raw.get("connection_id") or ""),
            "remote_path": str(raw.get("remote_path") or ""),
            "files": files if isinstance(files, dict) else {},
            "synced_at": float(raw.get("synced_at") or 0.0),
            "pending_conflicts": [str(item) for item in raw.get("pending_conflicts") or []
                                  if isinstance(item, str)][:100],
            "last_auto_error": str(raw.get("last_auto_error") or "")[:500],
        }

    def _save_state(self, workspace_id: str, state: dict) -> None:
        write_json(self._state_path(workspace_id), state, mode=0o600)

    def _linked_workspaces(self, connection_id: str) -> list[dict]:
        linked = []
        if self.ide is None:
            return linked
        try:
            workspaces = self.ide.list_workspaces()
        except Exception:  # noqa: BLE001
            return linked
        for item in workspaces:
            remote = item.get("remote")
            if isinstance(remote, dict) and remote.get("connection_id") == connection_id:
                linked.append({"id": item["id"], "name": item.get("name") or item["id"]})
        return linked

    def open_workspace(self, connection_id: str, *, path: str = "", name: str | None = None,
                       auto_sync: bool | None = None,
                       exclude: list[str] | None = None) -> dict:
        connection = self._connection(connection_id)
        settings = self._remote_settings()
        if self.ide is None:
            raise UnavailableError("IDE workspaces are not available in this server")
        rel_root = _normalize_relative(path)
        full_root = self._full_path(connection, rel_root)
        transport = self._transport(connection)
        entry = transport.stat(full_root)
        if entry.get("kind") != "dir":
            raise BadRequestError(
                f"The remote path {rel_root or '.'} is not a folder; open a file with the "
                "remote file tools instead")
        entries = self.ide._external_entries()
        for existing_id in list(self.ide.workspaces_dir.iterdir()):
            if not existing_id.is_dir() or not WORKSPACE_ID.fullmatch(existing_id.name):
                continue
            manifest = read_json(existing_id / MANIFEST, {})
            remote = manifest.get("remote") if isinstance(manifest, dict) else None
            if (isinstance(remote, dict)
                    and remote.get("connection_id") == connection["id"]
                    and str(remote.get("path") or "") == rel_root):
                return self.ide.describe_workspace(existing_id.name)
        label = _text(name or "", "name", MAX_NAME)
        if not label:
            label = (posixpath.basename(rel_root)
                     or posixpath.basename(connection.get("base_path") or "")
                     or connection.get("name") or "remote")
        base_slug = slugify(label, "remote")[:56].strip("-") or "remote"
        workspace_id, counter = base_slug, 2
        while ((self.ide.workspaces_dir / workspace_id).exists()
               or workspace_id in entries):
            workspace_id = f"{base_slug}-{counter}"
            counter += 1
        destination = self.ide.workspaces_dir / workspace_id
        destination.mkdir(parents=True)
        now = time.time()
        extra_excludes = _clean_excludes(exclude)
        manifest = {
            "id": workspace_id, "name": label, "created": now, "updated": now,
            "remote": {
                "connection_id": connection["id"], "path": rel_root,
                "auto_sync": bool(settings["auto_sync"] if auto_sync is None else auto_sync),
                "exclude": extra_excludes, "last_sync": 0.0, "last_error": "",
            },
        }
        try:
            write_json(destination / MANIFEST, manifest)
            state = {
                "version": 1, "workspace_id": workspace_id,
                "connection_id": connection["id"], "remote_path": rel_root,
                "files": {}, "synced_at": 0.0, "pending_conflicts": [],
                "last_auto_error": "",
            }
            self._save_state(workspace_id, state)
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise
        self.ide._drop_workspace_caches(workspace_id)
        return self.ide.describe_workspace(workspace_id)

    def list_remote_workspaces(self) -> list[dict]:
        if self.ide is None:
            return []
        connections = self._load_connections()
        items = []
        try:
            workspaces = self.ide.list_workspaces()
        except Exception:  # noqa: BLE001
            return []
        for item in workspaces:
            remote = item.get("remote")
            if not isinstance(remote, dict) or not remote.get("connection_id"):
                continue
            connection = connections.get(str(remote.get("connection_id")))
            state = self._load_state(item["id"])
            enriched = dict(item)
            enriched["remote_status"] = {
                "files_tracked": len(state.get("files") or {}),
                "synced_at": state.get("synced_at") or 0.0,
                "pending_conflicts": state.get("pending_conflicts") or [],
                "last_auto_error": state.get("last_auto_error") or "",
                "connection_missing": connection is None,
                "connection_name": connection.get("name") if connection else "",
                "protocol": connection.get("protocol") if connection else "",
                "host": connection.get("host") if connection else "",
            }
            items.append(enriched)
        items.sort(key=lambda item: -(item.get("updated") or 0))
        return items

    def workspace_status(self, workspace_id: str) -> dict:
        manifest, remote = self._remote_link(workspace_id)
        state = self._load_state(workspace_id)
        connections = self._load_connections()
        connection = connections.get(str(remote.get("connection_id")))
        return {
            "workspace_id": workspace_id, "name": manifest.get("name") or workspace_id,
            "remote": remote,
            "files_tracked": len(state.get("files") or {}),
            "synced_at": state.get("synced_at") or 0.0,
            "pending_conflicts": state.get("pending_conflicts") or [],
            "last_auto_error": state.get("last_auto_error") or "",
            "connection": self._public_connection(connection) if connection else None,
        }

    def update_workspace(self, workspace_id: str, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise BadRequestError("Workspace update must be an object")
        unknown = set(payload) - {"auto_sync", "exclude", "name"}
        if unknown:
            raise BadRequestError(
                "Remote workspace has unknown fields: "
                + ", ".join(sorted(str(key) for key in unknown)))
        manifest, remote = self._remote_link(workspace_id)
        if "auto_sync" in payload:
            remote["auto_sync"] = bool(payload.get("auto_sync"))
        if "exclude" in payload:
            remote["exclude"] = _clean_excludes(payload.get("exclude"))
        if "name" in payload:
            name = _text(payload.get("name"), "name", MAX_NAME, allow_empty=False)
            manifest["name"] = name
        manifest["updated"] = time.time()
        manifest["remote"] = remote
        self._write_manifest(workspace_id, manifest)
        self.ide._drop_workspace_caches(workspace_id)
        return self.ide.describe_workspace(workspace_id)

    def detach_workspace(self, workspace_id: str) -> dict:
        manifest, _remote = self._remote_link(workspace_id)
        manifest.pop("remote", None)
        manifest["updated"] = time.time()
        self._write_manifest(workspace_id, manifest)
        self.forget_workspace(workspace_id)
        self.ide._drop_workspace_caches(workspace_id)
        return self.ide.describe_workspace(workspace_id)

    def forget_workspace(self, workspace_id: str) -> None:
        """Remove sync state for a deleted or detached workspace."""
        try:
            self._state_path(str(workspace_id or "")).unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        self._sync_locks.pop(str(workspace_id or ""), None)

    def sync_workspace(self, workspace_id: str, *, direction: str = "both",
                       conflict: str | None = None, prune: bool = False,
                       dry_run: bool = False, progress=None) -> dict:
        direction = str(direction or "both").strip().lower()
        if direction not in {"pull", "push", "both"}:
            raise BadRequestError("direction must be pull, push or both")
        conflict = str(conflict or "skip").strip().lower()
        if conflict not in {"skip", "local", "remote"}:
            raise BadRequestError("conflict must be skip, local or remote")
        settings = self._require_enabled()
        manifest, remote = self._remote_link(workspace_id)
        connection = self._connection(str(remote.get("connection_id")))
        lock = self._sync_locks.setdefault(workspace_id, threading.RLock())
        with lock:
            return self._sync_locked(
                workspace_id, manifest, remote, connection, direction=direction,
                conflict=conflict, prune=bool(prune), dry_run=bool(dry_run),
                settings=settings, progress=progress)

    def _sync_locked(self, workspace_id, manifest, remote, connection, *, direction,
                     conflict, prune, dry_run, settings, progress) -> dict:
        started = time.monotonic()
        workspace = self.ide.workspace_path(workspace_id)
        rel_root = _normalize_relative(remote.get("path") or "")
        full_root = self._full_path(connection, rel_root)
        transport = self._transport(connection)
        excludes = list(DEFAULT_EXCLUDES) + list(_INTERNAL_EXCLUDES) + _clean_excludes(
            remote.get("exclude"))
        max_entries = int(settings["max_tree_entries"])
        max_transfer = int(settings["max_transfer_bytes"])
        allow_pull = direction in {"pull", "both"}
        allow_push = direction in {"push", "both"}

        def report(stage: str, current: float, total: float, message: str = "") -> None:
            if progress is not None:
                try:
                    progress(stage, current, total, message)
                except Exception:  # noqa: BLE001 - progress must never fail a sync
                    pass

        report("Checking remote folder", 5, 100)
        root_entry = transport.stat(full_root)
        if root_entry.get("kind") != "dir":
            raise BadRequestError("The remote workspace path is not a folder")
        report("Listing remote files", 15, 100)
        remote_entries, truncated = self._scan_tree(
            transport, full_root, excludes=excludes, max_entries=max_entries)
        remote_files = {rel: item for rel, item in remote_entries.items()
                        if item["kind"] == "file"}
        remote_dirs = {rel for rel, item in remote_entries.items() if item["kind"] == "dir"}
        local_files, local_dirs, local_truncated = self._scan_local(
            workspace, excludes, max_entries)
        truncated = truncated or local_truncated
        state = self._load_state(workspace_id)
        state_files = {str(key): value for key, value in (state.get("files") or {}).items()
                       if isinstance(value, dict)}
        report("Comparing changes", 30, 100)

        downloads: list[dict] = []
        uploads: list[dict] = []
        local_deletes: list[str] = []
        remote_deletes: list[str] = []
        conflicts: list[dict] = []
        skipped: list[dict] = []
        errors: list[dict] = []
        state_only = [rel for rel in state_files
                      if rel not in remote_files and rel not in local_files]

        def add_download(rel: str, entry: dict) -> None:
            if entry["size"] > max_transfer:
                errors.append({
                    "path": rel,
                    "error": f"File is {entry['size']} bytes, above the {max_transfer} byte "
                             "transfer limit",
                })
                return
            downloads.append({"path": rel, "entry": entry})

        def add_upload(rel: str, entry: dict) -> None:
            if entry["size"] > max_transfer:
                errors.append({
                    "path": rel,
                    "error": f"File is {entry['size']} bytes, above the {max_transfer} byte "
                             "transfer limit",
                })
                return
            uploads.append({"path": rel, "entry": entry})

        all_paths = sorted(set(remote_files) | set(local_files))
        for rel in all_paths:
            remote_entry = remote_files.get(rel)
            local_entry = local_files.get(rel)
            saved = state_files.get(rel)
            remote_changed = bool(remote_entry) and (
                saved is None
                or int(saved.get("remote_size", -1)) != remote_entry["size"]
                or not _same_mtime(saved.get("remote_mtime", 0.0), remote_entry["mtime"]))
            local_changed = bool(local_entry) and (
                saved is None
                or int(saved.get("local_size", -1)) != local_entry["size"]
                or not _same_mtime(saved.get("local_mtime", 0.0), local_entry["mtime"]))
            if remote_entry is not None and local_entry is not None:
                if not remote_changed and not local_changed:
                    continue
                if remote_changed and local_changed:
                    if conflict == "remote" and allow_pull:
                        add_download(rel, remote_entry)
                    elif conflict == "local" and allow_push:
                        add_upload(rel, local_entry)
                    else:
                        conflicts.append({
                            "path": rel, "remote": True, "local": True,
                            "reason": "changed on both sides"})
                elif remote_changed:
                    if allow_pull:
                        add_download(rel, remote_entry)
                    else:
                        skipped.append({
                            "path": rel,
                            "reason": "changed on the server; use direction pull or both"})
                else:
                    if allow_push:
                        add_upload(rel, local_entry)
                    else:
                        skipped.append({
                            "path": rel,
                            "reason": "changed locally; use direction push or both"})
            elif remote_entry is not None:
                if saved is None:
                    if allow_pull:
                        add_download(rel, remote_entry)
                    else:
                        skipped.append({"path": rel, "reason": "exists only on the server"})
                elif direction == "pull":
                    add_download(rel, remote_entry)
                elif remote_changed:
                    if direction == "push":
                        if conflict == "local" and allow_push and prune:
                            remote_deletes.append(rel)
                        elif conflict == "remote" and allow_pull:
                            add_download(rel, remote_entry)
                        else:
                            conflicts.append({
                                "path": rel, "remote": True, "local": False,
                                "reason": "deleted locally but changed on the server"})
                    else:
                        if conflict == "remote" and allow_pull:
                            add_download(rel, remote_entry)
                        elif conflict == "local" and allow_push and prune:
                            remote_deletes.append(rel)
                        else:
                            conflicts.append({
                                "path": rel, "remote": True, "local": False,
                                "reason": "deleted locally but changed on the server"})
                elif prune and allow_push:
                    remote_deletes.append(rel)
                else:
                    skipped.append({
                        "path": rel,
                        "reason": "deleted locally; pass prune=true to delete it on the server"})
            elif local_entry is not None:
                if saved is None:
                    if allow_push:
                        add_upload(rel, local_entry)
                    else:
                        skipped.append({"path": rel, "reason": "exists only locally"})
                elif direction == "push":
                    add_upload(rel, local_entry)
                elif local_changed:
                    if direction == "pull":
                        if conflict == "local" and allow_push:
                            add_upload(rel, local_entry)
                        else:
                            conflicts.append({
                                "path": rel, "remote": False, "local": True,
                                "reason": "changed locally but deleted on the server"})
                    else:
                        if conflict == "local" and allow_push:
                            add_upload(rel, local_entry)
                        elif conflict == "remote" and allow_pull and prune:
                            local_deletes.append(rel)
                        else:
                            conflicts.append({
                                "path": rel, "remote": False, "local": True,
                                "reason": "changed locally but deleted on the server"})
                elif prune and allow_pull:
                    local_deletes.append(rel)
                else:
                    skipped.append({
                        "path": rel,
                        "reason": "deleted on the server; pass prune=true to delete it locally"})

        dirs_local = sorted(
            (rel for rel in remote_dirs if rel not in local_dirs), key=lambda item: item.count("/")
        ) if allow_pull else []
        dirs_remote = sorted(
            (rel for rel in local_dirs if rel not in remote_dirs), key=lambda item: item.count("/")
        ) if allow_push else []
        if truncated:
            # A partial tree scan cannot tell a deleted file from an unscanned
            # one; suppress every destructive or overwriting action.
            downloads.clear()
            uploads.clear()
            local_deletes.clear()
            remote_deletes.clear()
            dirs_local.clear()
            dirs_remote.clear()
            skipped.append({
                "path": "",
                "reason": ("tree scan reached remote.max_tree_entries; raise the limit "
                           "in Settings before syncing"),
            })

        summary_actions = (
            [{"path": item["path"], "action": "download", "bytes": item["entry"]["size"]}
             for item in downloads]
            + [{"path": item["path"], "action": "upload", "bytes": item["entry"]["size"]}
               for item in uploads]
            + [{"path": rel, "action": "delete_local", "bytes": 0} for rel in local_deletes]
            + [{"path": rel, "action": "delete_remote", "bytes": 0} for rel in remote_deletes]
        )
        result = {
            "workspace_id": workspace_id, "direction": direction, "conflict": conflict,
            "prune": bool(prune), "dry_run": bool(dry_run),
            "downloaded": 0, "uploaded": 0, "deleted_local": 0, "deleted_remote": 0,
            "bytes_in": 0, "bytes_out": 0, "truncated": bool(truncated),
            "conflicts": conflicts[:100], "skipped": skipped[:100],
            "errors": errors[:100],
            "planned": {
                "download": len(downloads), "upload": len(uploads),
                "delete_local": len(local_deletes), "delete_remote": len(remote_deletes),
            },
            "actions": summary_actions[:MAX_SYNC_ACTIONS],
            "duration_ms": round((time.monotonic() - started) * 1000, 1),
            "synced_at": state.get("synced_at") or 0.0,
            "files_tracked": len(state_files),
        }
        if dry_run:
            return result

        new_state = {rel: dict(value) for rel, value in state_files.items()}
        for rel in state_only:
            new_state.pop(rel, None)
        for rel in dirs_local:
            try:
                (workspace / rel).mkdir(parents=True, exist_ok=True)
            except OSError as error:
                errors.append({"path": rel, "error": str(error)})

        if downloads:
            report("Downloading files", 35, 100, f"Downloading {len(downloads)} file(s)")
            items = []
            for item in downloads:
                local_path = workspace / item["path"]
                local_path.parent.mkdir(parents=True, exist_ok=True)
                items.append({
                    "remote": posixpath.join(full_root, item["path"]),
                    "local": str(local_path),
                })
            outcomes = transport.download_many(items)
            for item, outcome in zip(downloads, outcomes):
                rel = item["path"]
                if not outcome.get("ok"):
                    errors.append({"path": rel, "error": outcome.get("error") or "download failed"})
                    continue
                local_path = workspace / rel
                result["downloaded"] += 1
                result["bytes_in"] += item["entry"]["size"]
                try:
                    info = local_path.stat()
                    new_state[rel] = {
                        "remote_size": item["entry"]["size"],
                        "remote_mtime": item["entry"]["mtime"],
                        "local_size": info.st_size, "local_mtime": info.st_mtime,
                    }
                except OSError as error:
                    errors.append({"path": rel, "error": str(error)})
            report("Downloaded files", 55, 100, f"Downloaded {result['downloaded']} file(s)")

        if uploads:
            report("Uploading files", 60, 100, f"Uploading {len(uploads)} file(s)")
            needed_dirs: set[str] = set()
            for rel in dirs_remote:
                needed_dirs.add(posixpath.join(full_root, rel))
            for item in uploads:
                parent_rel = posixpath.dirname(item["path"])
                while parent_rel:
                    needed_dirs.add(posixpath.join(full_root, parent_rel))
                    parent_rel = posixpath.dirname(parent_rel)
            if needed_dirs:
                transport.ensure_dirs(sorted(needed_dirs, key=lambda item: item.count("/")))
            items = [{
                "local": str(workspace / item["path"]),
                "remote": posixpath.join(full_root, item["path"]),
            } for item in uploads]
            outcomes = transport.upload_many(items)
            uploaded_paths = []
            uploaded_items = []
            for item, outcome in zip(uploads, outcomes):
                rel = item["path"]
                if not outcome.get("ok"):
                    errors.append({"path": rel, "error": outcome.get("error") or "upload failed"})
                    continue
                uploaded_paths.append(posixpath.join(full_root, rel))
                uploaded_items.append(item)
                result["uploaded"] += 1
                result["bytes_out"] += item["entry"]["size"]
            remote_stats = transport.stat_many(uploaded_paths) if uploaded_paths else {}
            for item, remote_path in zip(uploaded_items, uploaded_paths):
                rel = item["path"]
                remote_entry = remote_stats.get(remote_path)
                try:
                    info = (workspace / rel).stat()
                except OSError:
                    continue
                new_state[rel] = {
                    "remote_size": (remote_entry or {}).get("size", item["entry"]["size"]),
                    "remote_mtime": (remote_entry or {}).get("mtime", 0.0),
                    "local_size": info.st_size, "local_mtime": info.st_mtime,
                }
            report("Uploaded files", 80, 100, f"Uploaded {result['uploaded']} file(s)")

        if local_deletes:
            report("Deleting local files", 85, 100)
            for rel in local_deletes:
                try:
                    (workspace / rel).unlink()
                except FileNotFoundError:
                    pass
                except OSError as error:
                    errors.append({"path": rel, "error": str(error)})
                    continue
                new_state.pop(rel, None)
                result["deleted_local"] += 1

        if remote_deletes:
            report("Deleting remote files", 90, 100)
            for rel in remote_deletes:
                try:
                    transport.remove(posixpath.join(full_root, rel))
                except (StudioError, OSError) as error:
                    errors.append({"path": rel, "error": str(error)})
                    continue
                new_state.pop(rel, None)
                result["deleted_remote"] += 1

        now = time.time()
        state = {
            "version": 1, "workspace_id": workspace_id,
            "connection_id": connection["id"], "remote_path": rel_root,
            "files": new_state, "synced_at": now,
            "pending_conflicts": [item["path"] for item in conflicts[:100]],
            "last_auto_error": state.get("last_auto_error") or "",
        }
        self._save_state(workspace_id, state)
        manifest = dict(manifest)
        manifest["updated"] = now
        remote = dict(remote)
        remote["last_sync"] = now
        remote["last_error"] = (errors[0]["error"] if errors else "")
        manifest["remote"] = remote
        try:
            self._write_manifest(workspace_id, manifest)
        except OSError:
            pass
        self.ide._drop_workspace_caches(workspace_id)
        result["conflicts"] = conflicts[:100]
        result["skipped"] = skipped[:100]
        result["errors"] = errors[:100]
        result["synced_at"] = now
        result["files_tracked"] = len(new_state)
        result["duration_ms"] = round((time.monotonic() - started) * 1000, 1)
        report("Sync complete", 100, 100, f"Sync finished in {result['duration_ms']} ms")
        return result

    def _scan_local(self, workspace: Path, excludes, max_entries: int
                    ) -> tuple[dict[str, dict], set[str], bool]:
        files: dict[str, dict] = {}
        dirs: set[str] = set()
        truncated = False
        workspace = Path(workspace)
        for current, directory_names, file_names in os.walk(workspace, followlinks=False):
            current_path = Path(current)
            rel_dir = current_path.relative_to(workspace).as_posix()
            if rel_dir == ".":
                rel_dir = ""
            kept_dirs = []
            for name in sorted(directory_names):
                rel = _join_rel(rel_dir, name)
                if _excluded(rel, excludes):
                    continue
                full = current_path / name
                try:
                    if full.is_symlink() or not full.is_dir():
                        continue
                except OSError:
                    continue
                dirs.add(rel)
                kept_dirs.append(name)
                if len(dirs) + len(files) >= max_entries:
                    truncated = True
            directory_names[:] = kept_dirs
            for name in sorted(file_names):
                rel = _join_rel(rel_dir, name)
                if _excluded(rel, excludes):
                    continue
                full = current_path / name
                try:
                    if full.is_symlink() or not full.is_file():
                        continue
                    info = full.stat()
                except OSError:
                    continue
                if len(files) + len(dirs) >= max_entries:
                    truncated = True
                    break
                files[rel] = {"path": rel, "size": info.st_size, "mtime": info.st_mtime}
        return files, dirs, truncated

    def start_sync(self, workspace_id: str, *, direction: str = "both",
                   conflict: str | None = None, prune: bool = False,
                   dry_run: bool = False) -> dict:
        self._require_enabled()
        manifest, _remote = self._remote_link(workspace_id)
        if self.jobs is None:
            return {"job": None, "workspace_id": workspace_id,
                    "result": self.sync_workspace(
                        workspace_id, direction=direction, conflict=conflict,
                        prune=prune, dry_run=dry_run)}
        job = self.jobs.create(
            "remote-sync", f"Sync {manifest.get('name') or workspace_id}",
            meta={"workspace_id": workspace_id, "direction": direction,
                  "prune": bool(prune), "dry_run": bool(dry_run)},
        )

        def target(current):
            current.update(stage="Starting", total=100, unit="%")

            def progress(stage, done, total, message=""):
                if message:
                    current.log(message)
                current.update(stage=stage, current=float(done), total=float(total))

            result = self.sync_workspace(
                workspace_id, direction=direction, conflict=conflict, prune=prune,
                dry_run=dry_run, progress=progress)
            current.log(
                f"Downloaded {result['downloaded']}, uploaded {result['uploaded']}, "
                f"conflicts {len(result['conflicts'])}, errors {len(result['errors'])}")
            return result

        self.jobs.start(job, target)
        return {"job": job.snapshot(), "workspace_id": workspace_id}

    # -- background push on local saves ------------------------------------
    def note_local_change(self, workspace_id: str, relative: str, *,
                          deleted: bool = False) -> None:
        if self.ide is None or self._closed:
            return
        try:
            manifest = self._read_manifest(workspace_id)
        except (NotFoundError, OSError):
            return
        remote = manifest.get("remote")
        if not isinstance(remote, dict) or not remote.get("connection_id"):
            return
        if not remote.get("auto_sync", True):
            return
        rel = str(relative or "").replace("\\", "/").strip("/")
        if rel and _CONTROL.search(rel):
            return
        with self._auto_cond:
            self._auto_pending.setdefault(workspace_id, set()).add((rel, bool(deleted)))
            self._ensure_auto_thread_locked()
            self._auto_cond.notify_all()

    def _ensure_auto_thread_locked(self) -> None:
        if self._closed:
            return
        if self._auto_thread is not None and self._auto_thread.is_alive():
            return
        self._auto_thread = threading.Thread(
            target=self._auto_loop, name="remote-auto-sync", daemon=True)
        self._auto_thread.start()

    def _auto_loop(self) -> None:
        while True:
            with self._auto_cond:
                while not self._closed and not self._auto_pending:
                    self._auto_cond.wait(timeout=1.0)
                if self._closed:
                    return
                # Debounce bursts (agent edits, multi-file saves) into one push.
                self._auto_cond.wait(timeout=0.25)
                batch: dict[str, list[tuple[str, bool]]] = {}
                for workspace_id, pending in list(self._auto_pending.items()):
                    if pending:
                        batch[workspace_id] = list(pending)
                self._auto_pending = {
                    key: {item for item in values if item not in batch.get(key, [])}
                    for key, values in self._auto_pending.items()
                }
                self._auto_pending = {
                    key: values for key, values in self._auto_pending.items() if values
                }
            for workspace_id, changes in batch.items():
                try:
                    self._auto_push(workspace_id, changes)
                except Exception as error:  # noqa: BLE001 - background sync must not die
                    self._record_auto_error(workspace_id, str(error) or "Auto-sync failed")

    def _record_auto_error(self, workspace_id: str, message: str) -> None:
        try:
            state = self._load_state(workspace_id)
            state["last_auto_error"] = redact_text(message, 500)
            self._save_state(workspace_id, state)
        except Exception:  # noqa: BLE001
            pass

    def _auto_push(self, workspace_id: str, changes: list[tuple[str, bool]]) -> None:
        _manifest, remote = self._remote_link(workspace_id)
        connection = self._connection(str(remote.get("connection_id")))
        workspace = self.ide.workspace_path(workspace_id)
        rel_root = _normalize_relative(remote.get("path") or "")
        full_root = self._full_path(connection, rel_root)
        excludes = list(DEFAULT_EXCLUDES) + list(_INTERNAL_EXCLUDES) + _clean_excludes(
            remote.get("exclude"))
        settings = self._remote_settings()
        max_transfer = int(settings["max_transfer_bytes"])
        transport = self._transport(connection)
        lock = self._sync_locks.setdefault(workspace_id, threading.RLock())
        with lock:
            state = self._load_state(workspace_id)
            state_files = {str(key): value for key, value in (state.get("files") or {}).items()
                           if isinstance(value, dict)}
            pending_conflicts = set(state.get("pending_conflicts") or [])
            error_message = ""
            seen_uploads: set[str] = set()
            ordered = sorted(changes, key=lambda item: (0 if item[1] else 1, item[0]))
            for rel, deleted in ordered:
                rel = _normalize_relative(rel)
                if not rel or _excluded(rel, excludes):
                    continue
                local = workspace / rel
                try:
                    local_inside = local.resolve().relative_to(workspace.resolve())
                    if str(local_inside) in {"", "."}:
                        continue
                except (OSError, ValueError):
                    continue
                if deleted or not local.exists():
                    tracked = [key for key in state_files
                               if key == rel or key.startswith(rel + "/")]
                    remote_full = posixpath.join(full_root, rel)
                    if not tracked:
                        # Never delete remote data this workspace has not synced yet.
                        try:
                            transport.stat(remote_full)
                        except NotFoundError:
                            continue
                        except (StudioError, OSError) as error:
                            error_message = str(error)
                            continue
                        pending_conflicts.add(rel)
                        continue
                    for key in sorted(tracked, key=lambda item: item.count("/"), reverse=True):
                        try:
                            transport.remove(posixpath.join(full_root, key))
                        except NotFoundError:
                            pass
                        except (StudioError, OSError) as error:
                            error_message = str(error)
                            continue
                        state_files.pop(key, None)
                        pending_conflicts.discard(key)
                    try:
                        transport.remove(remote_full)
                    except (NotFoundError, UpstreamError, OSError):
                        pass
                    pending_conflicts.discard(rel)
                    pending_conflicts = {
                        item for item in pending_conflicts
                        if not item.startswith(rel + "/")}
                    continue
                uploads: list[tuple[str, Path]] = []
                if local.is_dir():
                    try:
                        transport.ensure_dirs([posixpath.join(full_root, rel)])
                    except (StudioError, OSError) as error:
                        error_message = str(error)
                    for current, dir_names, file_names in os.walk(local, followlinks=False):
                        current_path = Path(current)
                        rel_dir = (current_path.relative_to(workspace).as_posix()
                                   if current_path != workspace else "")
                        dir_names[:] = [name for name in sorted(dir_names)
                                        if not _excluded(_join_rel(rel_dir, name), excludes)]
                        for name in sorted(file_names):
                            child_rel = _join_rel(rel_dir, name)
                            if _excluded(child_rel, excludes):
                                continue
                            child_path = current_path / name
                            try:
                                if child_path.is_symlink() or not child_path.is_file():
                                    continue
                            except OSError:
                                continue
                            uploads.append((child_rel, child_path))
                elif local.is_file():
                    uploads.append((rel, local))
                for child_rel, child_path in uploads:
                    if child_rel in seen_uploads:
                        continue
                    seen_uploads.add(child_rel)
                    child_saved = state_files.get(child_rel)
                    try:
                        info = child_path.stat()
                    except OSError:
                        continue
                    if info.st_size > max_transfer:
                        error_message = (
                            f"{child_rel} is {info.st_size} bytes, above the transfer limit")
                        continue
                    remote_full = posixpath.join(full_root, child_rel)
                    remote_entry = None
                    try:
                        remote_entry = transport.stat(remote_full)
                    except NotFoundError:
                        remote_entry = None
                    except (StudioError, OSError) as error:
                        error_message = str(error)
                        continue
                    if remote_entry is not None:
                        unchanged_remote = bool(
                            child_saved is not None
                            and int(child_saved.get("remote_size", -1)) == int(
                                remote_entry.get("size") or 0)
                            and _same_mtime(child_saved.get("remote_mtime", 0.0),
                                            remote_entry.get("mtime", 0.0)))
                        unchanged_local = bool(
                            child_saved is not None
                            and int(child_saved.get("local_size", -1)) == info.st_size
                            and _same_mtime(child_saved.get("local_mtime", 0.0), info.st_mtime))
                        if unchanged_local:
                            continue
                        if not unchanged_remote:
                            pending_conflicts.add(child_rel)
                            continue
                    elif child_saved is not None:
                        pending_conflicts.add(child_rel)
                        continue
                    parent = posixpath.dirname(remote_full)
                    if parent and parent not in {".", "/"}:
                        transport.ensure_dirs([parent])
                    try:
                        transport.upload(child_path, remote_full)
                    except (StudioError, OSError) as error:
                        error_message = str(error)
                        continue
                    remote_after = transport.stat_many([remote_full]).get(remote_full)
                    state_files[child_rel] = {
                        "remote_size": (remote_after or {}).get("size", info.st_size),
                        "remote_mtime": (remote_after or {}).get("mtime", 0.0),
                        "local_size": info.st_size, "local_mtime": info.st_mtime,
                    }
                    pending_conflicts.discard(child_rel)
            now = time.time()
            state = {
                "version": 1, "workspace_id": workspace_id,
                "connection_id": connection["id"], "remote_path": rel_root,
                "files": state_files, "synced_at": now,
                "pending_conflicts": sorted(pending_conflicts)[:100],
                "last_auto_error": redact_text(error_message, 500),
            }
            self._save_state(workspace_id, state)

    # -- overview -----------------------------------------------------------
    def overview(self) -> dict:
        settings = self._remote_settings()
        return {
            "enabled": settings["enabled"],
            "settings": settings,
            "connections": self.list_connections(),
            "workspaces": self.list_remote_workspaces(),
            "protocols": [
                {"id": protocol, "label": {
                    "ssh": "SSH (SFTP files + commands)",
                    "sftp": "SFTP (files only)",
                    "scp": "SCP (transfers)",
                    "ftp": "FTP",
                    "ftps": "FTPS (TLS)",
                }.get(protocol, protocol),
                 "default_port": DEFAULT_PORTS.get(protocol, 22)}
                for protocol in PROTOCOLS
            ],
            "auth_methods": list(AUTH_METHODS),
            "binaries": binary_status(),
            "os_access": self.os_access(),
        }


__all__ = ["RemoteService", "DEFAULT_EXCLUDES"]
