"""Recorded HTTP traffic: capture, search, replay and HAR import/export.

A bounded SQLite store under ``agent-workspace/traffic`` is the single source of
truth for exchanges captured by the shared browser, agent HTTP tools and manual
replays.  WAL mode and thread-local connections keep recording cheap while a
browser is busy; FTS5 (when available) indexes URL, headers and text bodies, and
a LIKE fallback keeps search working on builds without FTS5.  Bodies are bounded
per side, gzip/deflate is decoded for inspection, and binary bodies are stored
as base64 with an explicit encoding.

Replay is deliberately conservative: URL shape/address validation runs before a
connection (including every redirect), private addresses stay blocked unless the
caller opted in, and the outgoing exchange is recorded as its own row linked to
the original by ``parent_id``.
"""

from __future__ import annotations

import base64
import copy
import http.client
import ipaddress
import json
import os
import queue
import re
import secrets
import socket
import sqlite3
import threading
import time
import urllib.parse
import zlib
from pathlib import Path

from ..agents.envguard import is_secret_name, redact_text
from ..workspace import ensure_workspace
from .errors import BadRequestError, ConflictError, NotFoundError, UnavailableError

MAX_HEADERS = 200
MAX_HEADER_CHARS = 8_000
MAX_BODY_BYTES = 2_000_000
DEFAULT_BODY_BYTES = 131_072
DEFAULT_EXCHANGES = 5_000
DEFAULT_AGE_DAYS = 14
MAX_QUERY_CHARS = 400
MAX_LIST = 200
MAX_REPLAY_RESPONSE = 2_000_000
MAX_HAR_EXCHANGES = 1_000
MAX_REPLAY_REDIRECTS = 5
_PRIVATE_METADATA = frozenset({
    "169.254.169.254", "metadata.google.internal", "fd00:ec2::254", "168.63.129.16",
    "100.100.100.200",
})
_TOKEN = re.compile(r"[A-Za-z0-9_./:@-]+")
_PATH_PARAM = re.compile(r"^[0-9]+$|^[0-9a-f]{8,}$", re.I)
_SECRET_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "set-cookie",
    "x-api-key", "api-key", "x-auth-token",
})


def _redact_header_rows(items) -> list:
    result = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            name, value = str(item[0]), str(item[1])
            result.append([
                name[:200],
                "[redacted]" if name.lower() in _SECRET_HEADERS
                else redact_text(value, limit=4_000)])
        elif isinstance(item, dict):
            name = str(item.get("name") or "")
            value = str(item.get("value") or "")
            result.append({
                **item, "name": name[:200],
                "value": "[redacted]" if name.lower() in _SECRET_HEADERS
                else redact_text(value, limit=4_000)})
        else:
            result.append(item)
    return result


def redact_traffic(data: dict) -> dict:
    """Redact credential headers and token-like text before a model reads traffic."""
    def headers(items):
        result = []
        for item in items if isinstance(items, list) else []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                name, value = str(item[0]), str(item[1])
                result.append([
                    name, "[redacted]" if name.lower() in _SECRET_HEADERS
                    else redact_text(value, limit=4_000)])
            elif isinstance(item, dict):
                name = str(item.get("name") or "")
                value = str(item.get("value") or "")
                result.append({
                    **item, "name": name[:200],
                    "value": "[redacted]" if name.lower() in _SECRET_HEADERS
                    else redact_text(value, limit=4_000)})
            else:
                result.append(item)
        return result

    bounded = dict(data)
    if isinstance(data.get("url"), str):
        bounded["url"] = redact_text(data["url"], limit=4_000)
    if isinstance(data.get("response_preview"), str):
        bounded["response_preview"] = redact_text(data["response_preview"], limit=1_000)
    for side in ("request", "response"):
        bounded[f"{side}_headers"] = headers(data.get(f"{side}_headers"))
        if isinstance(data.get(f"{side}_body"), str):
            bounded[f"{side}_body"] = redact_text(
                data[f"{side}_body"][:200_000], limit=60_000)
    return bounded


def redact_traffic_listing(data: dict) -> dict:
    """Redact every summary row returned by a traffic listing/search tool."""
    if not isinstance(data, dict):
        return data
    result = dict(data)
    exchanges = result.get("exchanges")
    if isinstance(exchanges, list):
        result["exchanges"] = [redact_traffic(item) if isinstance(item, dict) else item
                               for item in exchanges]
    return result


def redact_har(document: dict) -> dict:
    """Redact headers, cookies, URLs and bodies in an exported HAR document."""
    if not isinstance(document, dict):
        return document
    result = copy.deepcopy(document)
    log = result.get("log")
    if not isinstance(log, dict):
        return result
    for entry in log.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        request = entry.get("request")
        if isinstance(request, dict):
            request["headers"] = redact_traffic({
                "request_headers": request.get("headers")})["request_headers"]
            if isinstance(request.get("url"), str):
                request["url"] = redact_text(request["url"], limit=4_000)
            if isinstance(request.get("cookies"), list):
                request["cookies"] = [
                    {**cookie, "value": "[redacted]"}
                    if isinstance(cookie, dict) and cookie.get("value") is not None
                    else cookie for cookie in request["cookies"]]
            if isinstance(request.get("queryString"), list):
                cleaned_query = []
                for item in request["queryString"]:
                    if not isinstance(item, dict):
                        cleaned_query.append(item)
                        continue
                    name = str(item.get("name") or "")
                    value = str(item.get("value") or "")
                    cleaned_query.append({
                        **item, "name": name[:200],
                        "value": ("[redacted]" if is_secret_name(name)
                                  else redact_text(value, limit=4_000)),
                    })
                request["queryString"] = cleaned_query
            post = request.get("postData")
            if isinstance(post, dict) and isinstance(post.get("text"), str):
                post["text"] = redact_text(post["text"], limit=60_000)
        response = entry.get("response")
        if isinstance(response, dict):
            response["headers"] = redact_traffic({
                "response_headers": response.get("headers")})["response_headers"]
            if isinstance(response.get("cookies"), list):
                response["cookies"] = [
                    {**cookie, "value": "[redacted]"}
                    if isinstance(cookie, dict) and cookie.get("value") is not None
                    else cookie for cookie in response["cookies"]]
            content = response.get("content")
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                content["text"] = redact_text(content["text"], limit=60_000)
    return result


def _relative(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _clean_headers(value) -> list[list[str]]:
    if value in (None, ""):
        return []
    items = []
    if isinstance(value, dict):
        pairs = value.items()
    elif isinstance(value, (list, tuple)):
        pairs = []
        for entry in value:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                pairs.append((entry[0], entry[1]))
            elif isinstance(entry, dict):
                pairs.append((entry.get("name"), entry.get("value")))
    else:
        return []
    for name, item in list(pairs)[:MAX_HEADERS]:
        key = str(name or "").strip()
        text = str(item if item is not None else "")
        if not key or len(key) > 200:
            continue
        items.append([key[:200], text[:MAX_HEADER_CHARS]])
    return items


def _header_value(headers: list[list[str]], name: str) -> str:
    wanted = str(name or "").lower()
    for key, value in headers:
        if str(key).lower() == wanted:
            return str(value)
    return ""


def _media_type(value: str) -> str:
    return str(value or "").split(";", 1)[0].strip().lower()


def _decode_body(headers: list[list[str]], body, content_type: str,
                 limit: int) -> tuple[str, str, bool, int]:
    """Return ``(stored_text, encoding, truncated, original_bytes)``."""
    if body in (None, ""):
        return "", "utf-8", False, 0
    if isinstance(body, str):
        raw = body.encode("utf-8", errors="replace")
        encoding_header = ""
    else:
        raw = bytes(body)
        encoding_header = _header_value(headers, "content-encoding").lower().strip()
    original = len(raw)
    if encoding_header in {"gzip", "x-gzip", "deflate"}:
        data = raw[:max(1, limit * 4)]
        try:
            if "gzip" in encoding_header:
                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                raw = decompressor.decompress(data, limit + 1)
            else:
                try:
                    decompressor = zlib.decompressobj()
                    raw = decompressor.decompress(data, limit + 1)
                except zlib.error:
                    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                    raw = decompressor.decompress(data, limit + 1)
        except (OSError, zlib.error, EOFError):
            # Keep the original bytes when decoding fails; represent as base64.
            return (base64.b64encode(raw[:limit]).decode("ascii"), "base64",
                    original > limit, original)
    truncated = len(raw) > limit or original > limit
    raw = raw[:limit]
    media = _media_type(content_type or _header_value(headers, "content-type"))
    textual = (media.startswith("text/") or media in {
        "application/json", "application/xml", "application/javascript",
        "application/x-www-form-urlencoded", "application/graphql",
    } or media.endswith("+json") or media.endswith("+xml"))
    if not textual:
        try:
            decoded = raw.decode("utf-8")
            if "\x00" in decoded:
                raise UnicodeDecodeError("utf-8", raw, 0, 1, "NUL")
        except UnicodeDecodeError:
            return (base64.b64encode(raw).decode("ascii"), "base64", truncated, original)
        return decoded, "utf-8", truncated, original
    return raw.decode("utf-8", errors="replace"), "utf-8", truncated, original


def _sanitize_body_for_replay(headers: list[list[str]], body: str, encoding: str):
    if not body:
        return b""
    if encoding == "base64":
        try:
            return base64.b64decode(body, validate=False)
        except (ValueError, TypeError):
            return b""
    return body.encode("utf-8", errors="replace")


def _bounded_headers_without(headers: list[list[str]], removed) -> list[list[str]]:
    drop = {item.lower() for item in removed}
    return [[key, value] for key, value in headers if str(key).lower() not in drop]


def _private_address(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global


def _url_template(raw_url: str) -> tuple[str, str, list[str], list[str]]:
    """Split a URL into a parameter-template path and structural parameter names."""
    parsed = urllib.parse.urlparse(str(raw_url or ""))
    query_names = []
    query_parts = []
    for key, values in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        name = key[:120]
        if name and name not in query_names:
            query_names.append(name)
        query_parts.append(f"{name}=<{name}>")
    segments = []
    for segment in parsed.path.split("/"):
        if (segment.isdigit() or _PATH_PARAM.fullmatch(segment) or "@" in segment
                or len(segment) >= 16
                or (len(segment) >= 6 and any(char.isupper() for char in segment))):
            segments.append("<id>")
        else:
            segments.append(segment[:160])
    template = "/".join(segments) or "/"
    if query_parts:
        template += "?" + "&".join(query_parts)
    body_params = []
    return template, parsed.hostname or "", query_names, body_params


class TrafficService:
    """Bounded, thread-safe HTTP exchange store plus replay and HAR helpers."""

    def __init__(self, root: Path, settings=None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.directory = self.workspace / "traffic"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "traffic.db"
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._local = threading.local()
        self._lock = threading.RLock()
        self._connections: list[sqlite3.Connection] = []
        self._schema_ready = False
        self._fts = False
        self._writes = 0
        # Browser capture callbacks run on the single Playwright thread; a
        # bounded writer queue keeps SQLite I/O off that hot path.
        self._capture_queue: queue.Queue = queue.Queue(maxsize=2048)
        self._writer_thread: threading.Thread | None = None
        self._writer_lock = threading.Lock()
        self._capture_dropped = 0
        self._capture_enqueued = 0
        self._capture_processed = 0
        self._init_schema()

    # -- configuration ----------------------------------------------------
    def _config(self) -> dict:
        try:
            value = self._settings().get("traffic")
        except Exception:  # noqa: BLE001 - a settings failure keeps safe defaults
            value = None
        value = value if isinstance(value, dict) else {}
        return {
            "enabled": value.get("enabled", True) is not False,
            "capture_browser": value.get("capture_browser", True) is not False,
            "capture_http": value.get("capture_http", True) is not False,
            "max_exchanges": max(50, min(100_000, int(value.get("max_exchanges") or
                                                       DEFAULT_EXCHANGES))),
            "max_body_bytes": max(1024, min(MAX_BODY_BYTES,
                                            int(value.get("max_body_bytes") or
                                                DEFAULT_BODY_BYTES))),
            "max_age_days": max(1, min(365, int(value.get("max_age_days") or
                                                 DEFAULT_AGE_DAYS))),
        }

    def enabled(self) -> bool:
        return bool(self._config()["enabled"])

    def should_capture(self, source: str = "http") -> bool:
        config = self._config()
        if not config["enabled"]:
            return False
        if source == "browser":
            return bool(config["capture_browser"])
        return bool(config["capture_http"])

    # -- asynchronous capture queue --------------------------------------
    def _ensure_writer(self) -> None:
        if self._writer_thread is not None and self._writer_thread.is_alive():
            return
        with self._writer_lock:
            if self._writer_thread is not None and self._writer_thread.is_alive():
                return
            self._writer_thread = threading.Thread(
                target=self._writer_loop, name="traffic-writer", daemon=True)
            self._writer_thread.start()

    def _writer_loop(self) -> None:
        while True:
            item = self._capture_queue.get()
            try:
                if item is None:
                    return
                try:
                    self.record_exchange(**item)
                except Exception:  # noqa: BLE001 - a capture must never kill the writer
                    pass
                finally:
                    with self._lock:
                        self._capture_processed += 1
            finally:
                self._capture_queue.task_done()

    def enqueue_exchange(self, **fields) -> bool:
        """Queue one exchange for the background writer; false when full."""
        self._ensure_writer()
        try:
            self._capture_queue.put_nowait(fields)
        except queue.Full:
            with self._lock:
                self._capture_dropped += 1
            return False
        with self._lock:
            self._capture_enqueued += 1
        return True

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait for queued captures to be written (bounded, for tests/UI)."""
        deadline = time.monotonic() + max(0.0, float(timeout or 0.0))
        while self._capture_queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)
        return True

    # -- storage ----------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        existing = getattr(self._local, "connection", None)
        if existing is not None:
            return existing
        connection = sqlite3.connect(str(self.db_path), timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA temp_store=MEMORY")
        self._local.connection = connection
        with self._lock:
            self._connections.append(connection)
        return connection

    def _init_schema(self) -> None:
        with self._lock:
            if self._schema_ready:
                return
            connection = self._connect()
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS exchanges (
                    id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'capture',
                    session_id TEXT NOT NULL DEFAULT '',
                    workspace_id TEXT NOT NULL DEFAULT '',
                    method TEXT NOT NULL DEFAULT 'GET',
                    url TEXT NOT NULL DEFAULT '',
                    host TEXT NOT NULL DEFAULT '',
                    path TEXT NOT NULL DEFAULT '',
                    status INTEGER NOT NULL DEFAULT 0,
                    content_type TEXT NOT NULL DEFAULT '',
                    duration_ms REAL NOT NULL DEFAULT 0,
                    request_headers TEXT NOT NULL DEFAULT '[]',
                    request_body TEXT NOT NULL DEFAULT '',
                    request_encoding TEXT NOT NULL DEFAULT 'utf-8',
                    request_truncated INTEGER NOT NULL DEFAULT 0,
                    request_bytes INTEGER NOT NULL DEFAULT 0,
                    response_headers TEXT NOT NULL DEFAULT '[]',
                    response_body TEXT NOT NULL DEFAULT '',
                    response_encoding TEXT NOT NULL DEFAULT 'utf-8',
                    response_truncated INTEGER NOT NULL DEFAULT 0,
                    response_bytes INTEGER NOT NULL DEFAULT 0,
                    parent_id TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS exchanges_ts ON exchanges(ts DESC);
                CREATE INDEX IF NOT EXISTS exchanges_host ON exchanges(host, ts DESC);
                CREATE INDEX IF NOT EXISTS exchanges_session ON exchanges(session_id, ts DESC);
                CREATE INDEX IF NOT EXISTS exchanges_source ON exchanges(source, ts DESC);
                """
            )
            try:
                connection.executescript(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS exchanges_fts USING fts5(
                        method, url, host, request_headers, request_body,
                        response_headers, response_body,
                        content='exchanges', content_rowid='rowid'
                    );
                    CREATE TRIGGER IF NOT EXISTS exchanges_ai AFTER INSERT ON exchanges BEGIN
                        INSERT INTO exchanges_fts(rowid, method, url, host,
                            request_headers, request_body, response_headers, response_body)
                        VALUES (new.rowid, new.method, new.url, new.host,
                            new.request_headers, new.request_body,
                            new.response_headers, new.response_body);
                    END;
                    CREATE TRIGGER IF NOT EXISTS exchanges_ad AFTER DELETE ON exchanges BEGIN
                        INSERT INTO exchanges_fts(exchanges_fts, rowid, method, url, host,
                            request_headers, request_body, response_headers, response_body)
                        VALUES ('delete', old.rowid, old.method, old.url, old.host,
                            old.request_headers, old.request_body,
                            old.response_headers, old.response_body);
                    END;
                    CREATE TRIGGER IF NOT EXISTS exchanges_au AFTER UPDATE ON exchanges BEGIN
                        INSERT INTO exchanges_fts(exchanges_fts, rowid, method, url, host,
                            request_headers, request_body, response_headers, response_body)
                        VALUES ('delete', old.rowid, old.method, old.url, old.host,
                            old.request_headers, old.request_body,
                            old.response_headers, old.response_body);
                        INSERT INTO exchanges_fts(rowid, method, url, host,
                            request_headers, request_body, response_headers, response_body)
                        VALUES (new.rowid, new.method, new.url, new.host,
                            new.request_headers, new.request_body,
                            new.response_headers, new.response_body);
                    END;
                    """
                )
                self._fts = True
            except sqlite3.OperationalError:
                self._fts = False
            connection.commit()
            self._schema_ready = True

    def close(self) -> None:
        with self._writer_lock:
            thread = self._writer_thread
            self._writer_thread = None
        if thread is not None and thread.is_alive():
            try:
                self._capture_queue.put_nowait(None)
            except queue.Full:
                pass
            thread.join(timeout=2.0)
        with self._lock:
            connections = list(self._connections)
            self._connections.clear()
        for connection in connections:
            try:
                connection.close()
            except sqlite3.Error:
                pass
        try:
            self._local.connection = None
        except AttributeError:
            pass

    # -- recording --------------------------------------------------------
    def record_exchange(self, *, method: str = "GET", url: str = "", status: int = 0,
                        request_headers=None, request_body=b"",
                        response_headers=None, response_body=b"",
                        content_type: str = "", duration_ms: float = 0.0,
                        source: str = "capture", session_id: str = "",
                        workspace_id: str = "", parent_id: str = "",
                        note: str = "", ts: float | None = None) -> dict:
        """Store one bounded HTTP exchange and return its record."""
        config = self._config()
        if not config["enabled"]:
            raise ConflictError("Traffic capture is disabled in Settings")
        url = str(url or "").strip()[:4_000]
        if not url:
            raise BadRequestError("A recorded exchange needs a URL")
        method = (str(method or "GET").upper()[:16]) or "GET"
        req_headers = _clean_headers(request_headers)
        resp_headers = _clean_headers(response_headers)
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")[:255]
        path = (parsed.path or "/")[:4_000]
        media = (content_type or _header_value(resp_headers, "content-type"))[:200]
        limit = config["max_body_bytes"]
        req_text, req_enc, req_trunc, req_bytes = _decode_body(
            req_headers, request_body, _header_value(req_headers, "content-type"), limit)
        resp_text, resp_enc, resp_trunc, resp_bytes = _decode_body(
            resp_headers, response_body, media, limit)
        identifier = f"tx-{secrets.token_hex(8)}"
        timestamp = time.time() if ts is None else float(ts)
        try:
            status_value = int(status or 0)
        except (TypeError, ValueError):
            status_value = 0
        connection = self._connect()
        with self._lock:
            connection.execute(
                """INSERT INTO exchanges (
                    id, ts, source, session_id, workspace_id, method, url, host, path,
                    status, content_type, duration_ms, request_headers, request_body,
                    request_encoding, request_truncated, request_bytes, response_headers,
                    response_body, response_encoding, response_truncated, response_bytes,
                    parent_id, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    identifier, timestamp, source[:32], session_id[:120],
                    workspace_id[:64], method, url, host, path, status_value,
                    media, max(0.0, float(duration_ms or 0.0)),
                    json.dumps(req_headers, ensure_ascii=False), req_text, req_enc,
                    int(req_trunc), req_bytes,
                    json.dumps(resp_headers, ensure_ascii=False), resp_text, resp_enc,
                    int(resp_trunc), resp_bytes, parent_id[:64], str(note or "")[:1_000],
                ),
            )
            connection.commit()
            row = connection.execute("SELECT * FROM exchanges WHERE id = ?",
                                     (identifier,)).fetchone()
            self._writes += 1
            prune_now = self._writes % 32 == 0
        if prune_now:
            try:
                self.prune()
            except sqlite3.Error:
                pass
        return self._summary(row if row is not None else {
            "id": identifier, "ts": timestamp, "source": source[:32],
            "session_id": session_id[:120], "workspace_id": workspace_id[:64],
            "method": method, "url": url, "host": host, "path": path,
            "status": status_value, "content_type": media,
            "duration_ms": max(0.0, float(duration_ms or 0.0)),
            "request_bytes": req_bytes, "response_bytes": resp_bytes,
            "request_truncated": int(req_trunc), "response_truncated": int(resp_trunc),
            "parent_id": parent_id[:64], "note": str(note or "")[:1_000],
            "response_preview": resp_text[:200], "response_encoding": resp_enc,
        })

    @staticmethod
    def _summary(row) -> dict:
        if row is None:
            return {}
        url = str(row["url"] or "")
        preview = ((row["response_body"] or "")[:200]
                   if row["response_encoding"] == "utf-8" else "")
        return {
            "id": row["id"], "ts": row["ts"], "source": row["source"],
            "session_id": row["session_id"], "workspace_id": row["workspace_id"],
            "method": row["method"], "url": redact_text(url, limit=8_000),
            "host": row["host"], "path": redact_text(str(row["path"] or ""), limit=4_000),
            "status": row["status"],
            "content_type": row["content_type"], "duration_ms": row["duration_ms"],
            "request_bytes": row["request_bytes"], "response_bytes": row["response_bytes"],
            "request_truncated": bool(row["request_truncated"]),
            "response_truncated": bool(row["response_truncated"]),
            "parent_id": row["parent_id"], "note": row["note"],
            "response_preview": redact_text(preview, limit=1_000),
        }

    def get_record(self, exchange_id: str) -> dict:
        identifier = str(exchange_id or "").strip()
        if not identifier:
            raise BadRequestError("An exchange id is required")
        connection = self._connect()
        row = connection.execute("SELECT * FROM exchanges WHERE id = ?",
                                 (identifier,)).fetchone()
        if row is None:
            raise NotFoundError("That traffic exchange was not found")
        return dict(row)

    def get(self, exchange_id: str, *, max_body_chars: int = 200_000) -> dict:
        """Return one exchange with headers parsed and bodies bounded."""
        row = self.get_record(exchange_id)
        limit = max(100, min(1_000_000, int(max_body_chars or 200_000)))

        def parse_headers(raw):
            try:
                value = json.loads(raw or "[]")
                return value if isinstance(value, list) else []
            except json.JSONDecodeError:
                return []

        data = self._summary_from_row(row)
        data["request_headers"] = parse_headers(row["request_headers"])
        data["response_headers"] = parse_headers(row["response_headers"])
        for side in ("request", "response"):
            body = row[f"{side}_body"] or ""
            if len(body) > limit:
                body = body[:limit]
                data[f"{side}_truncated"] = True
            data[f"{side}_body"] = body
            data[f"{side}_encoding"] = row[f"{side}_encoding"]
        if isinstance(data.get("request_headers"), list):
            data["request_headers"] = _redact_header_rows(data["request_headers"])
        if isinstance(data.get("response_headers"), list):
            data["response_headers"] = _redact_header_rows(data["response_headers"])
        for side in ("request", "response"):
            if isinstance(data.get(f"{side}_body"), str):
                data[f"{side}_body"] = redact_text(data[f"{side}_body"], limit=200_000)
        if isinstance(data.get("url"), str):
            data["url"] = redact_text(data["url"], limit=8_000)
        return data

    def _summary_from_row(self, row) -> dict:
        data = self._summary(row)
        data.pop("response_preview", None)
        return data

    def list(self, *, limit: int = 50, offset: int = 0, host: str = "",
             session_id: str = "", source: str = "", workspace_id: str = "",
             method: str = "") -> dict:
        take = max(1, min(MAX_LIST, int(limit or 50)))
        skip = max(0, min(1_000_000, int(offset or 0)))
        clauses = []
        params: list = []
        if host:
            clauses.append("host = ?")
            params.append(str(host).lower().rstrip(".")[:255])
        if session_id:
            clauses.append("session_id = ?")
            params.append(str(session_id)[:120])
        if source:
            clauses.append("source = ?")
            params.append(str(source)[:32])
        if workspace_id:
            clauses.append("workspace_id = ?")
            params.append(str(workspace_id)[:64])
        if method:
            clauses.append("method = ?")
            params.append(str(method).upper()[:16])
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        connection = self._connect()
        rows = connection.execute(
            f"SELECT * FROM exchanges{where} ORDER BY ts DESC, rowid DESC LIMIT ? OFFSET ?",
            (*params, take + 1, skip),
        ).fetchall()
        more = len(rows) > take
        items = [self._summary(row) for row in rows[:take]]
        total = connection.execute(
            f"SELECT COUNT(*) FROM exchanges{where}", params).fetchone()[0]
        return {"exchanges": items, "total": int(total), "offset": skip,
                "limit": take, "more": more}

    def search(self, query: str, *, limit: int = 50, host: str = "",
               session_id: str = "") -> dict:
        """Full-text search across URL, headers and text bodies."""
        text = str(query or "").strip()[:MAX_QUERY_CHARS]
        if not text:
            return {"query": "", "exchanges": [], "count": 0}
        take = max(1, min(MAX_LIST, int(limit or 50)))
        tokens = _TOKEN.findall(text)[:12]
        clauses = []
        params: list = []
        if host:
            clauses.append("e.host = ?")
            params.append(str(host).lower().rstrip(".")[:255])
        if session_id:
            clauses.append("e.session_id = ?")
            params.append(str(session_id)[:120])
        extra = (" AND " + " AND ".join(clauses)) if clauses else ""
        connection = self._connect()
        rows = []
        if self._fts and tokens:
            match = " AND ".join(f'"{token}"*' for token in tokens)
            try:
                rows = connection.execute(
                    """SELECT e.* FROM exchanges_fts f JOIN exchanges e ON e.rowid = f.rowid
                       WHERE exchanges_fts MATCH ?""" + extra +
                    " ORDER BY e.ts DESC, e.rowid DESC LIMIT ?",
                    (match, *params, take),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        if not rows and tokens:
            like = f"%{text}%"
            rows = connection.execute(
                """SELECT e.* FROM exchanges e
                   WHERE (e.url LIKE ? OR e.request_headers LIKE ?
                          OR e.request_body LIKE ? OR e.response_headers LIKE ?
                          OR e.response_body LIKE ?)""" + extra +
                " ORDER BY e.ts DESC, e.rowid DESC LIMIT ?",
                (like, like, like, like, like, *params, take),
            ).fetchall()
        return {"query": text, "count": len(rows),
                "exchanges": [self._summary(row) for row in rows]}

    def delete(self, exchange_id: str) -> dict:
        identifier = str(exchange_id or "").strip()
        connection = self._connect()
        with self._lock:
            cursor = connection.execute("DELETE FROM exchanges WHERE id = ?", (identifier,))
            connection.commit()
        if not cursor.rowcount:
            raise NotFoundError("That traffic exchange was not found")
        return {"deleted": True, "id": identifier}

    def clear(self, *, host: str = "", session_id: str = "") -> dict:
        clauses = []
        params: list = []
        if host:
            clauses.append("host = ?")
            params.append(str(host).lower().rstrip(".")[:255])
        if session_id:
            clauses.append("session_id = ?")
            params.append(str(session_id)[:120])
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        connection = self._connect()
        with self._lock:
            cursor = connection.execute(f"DELETE FROM exchanges{where}", params)
            connection.commit()
        return {"deleted": int(cursor.rowcount or 0)}

    def prune(self) -> int:
        """Enforce the exchange count and age bounds; returns rows removed."""
        config = self._config()
        cutoff = time.time() - config["max_age_days"] * 86_400
        connection = self._connect()
        removed = 0
        with self._lock:
            old = connection.execute("SELECT id FROM exchanges WHERE ts < ?",
                                     (cutoff,)).fetchall()
            if old:
                connection.executemany("DELETE FROM exchanges WHERE id = ?",
                                       [(row["id"],) for row in old])
                removed += len(old)
            count = connection.execute("SELECT COUNT(*) FROM exchanges").fetchone()[0]
            excess = int(count) - config["max_exchanges"]
            if excess > 0:
                victims = connection.execute(
                    "SELECT id FROM exchanges ORDER BY ts ASC, rowid ASC LIMIT ?",
                    (excess,),
                ).fetchall()
                connection.executemany("DELETE FROM exchanges WHERE id = ?",
                                       [(row["id"],) for row in victims])
                removed += len(victims)
            connection.commit()
        return removed

    def stats(self) -> dict:
        connection = self._connect()
        total = connection.execute("SELECT COUNT(*) FROM exchanges").fetchone()[0]
        hosts = connection.execute(
            "SELECT host, COUNT(*) AS count FROM exchanges GROUP BY host "
            "ORDER BY count DESC LIMIT 20").fetchall()
        sources = connection.execute(
            "SELECT source, COUNT(*) AS count FROM exchanges GROUP BY source").fetchall()
        try:
            size = os.path.getsize(self.db_path)
        except OSError:
            size = 0
        return {
            "exchanges": int(total), "bytes": int(size), "fts": self._fts,
            "path": _relative(self.root, self.db_path),
            "hosts": [{"host": row["host"], "count": row["count"]} for row in hosts],
            "sources": {row["source"]: row["count"] for row in sources},
            "capture_queue": self._capture_queue.qsize(),
            "capture_enqueued": self._capture_enqueued,
            "capture_processed": self._capture_processed,
            "capture_dropped": self._capture_dropped,
        }

    # -- surface ----------------------------------------------------------
    def surface(self, *, host: str = "", limit: int = 100) -> dict:
        """Deduplicated route inventory from recorded exchanges (no values)."""
        take = max(1, min(MAX_LIST, int(limit or 100)))
        clauses = []
        params: list = []
        if host:
            clauses.append("host = ?")
            params.append(str(host).lower().rstrip(".")[:255])
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._connect().execute(
            f"SELECT id, method, url, status, content_type, request_headers, "
            f"response_headers, request_body FROM exchanges{where} "
            "ORDER BY ts DESC LIMIT 2000", params).fetchall()
        routes: dict[tuple[str, str], dict] = {}
        for row in rows:
            template, hostname, query_names, _ = _url_template(row["url"])
            key = (row["method"], template)
            entry = routes.get(key)
            if entry is None:
                entry = {
                    "method": row["method"], "template": template, "host": hostname,
                    "count": 0, "statuses": [], "content_types": [],
                    "query_params": query_names, "auth_headers": [],
                }
                routes[key] = entry
            entry["count"] += 1
            if row["status"] and row["status"] not in entry["statuses"]:
                entry["statuses"].append(int(row["status"]))
            media = _media_type(row["content_type"])
            if media and media not in entry["content_types"]:
                entry["content_types"].append(media)
            for side in ("request_headers", "response_headers"):
                try:
                    headers = json.loads(row[side] or "[]")
                except json.JSONDecodeError:
                    headers = []
                for name, _value in headers if isinstance(headers, list) else []:
                    if str(name).lower() in {"authorization", "cookie", "x-api-key"} \
                            and name not in entry["auth_headers"]:
                        entry["auth_headers"].append(str(name)[:80])
        ordered = sorted(routes.values(), key=lambda item: (-item["count"], item["template"]))
        return {"host": host, "route_count": len(ordered),
                "routes": ordered[:take], "scanned": len(rows)}

    # -- replay -----------------------------------------------------------
    @staticmethod
    def _validate_url(url: str, allow_private: bool, resolve: bool = True) -> None:
        if "\\" in url or any(ord(char) < 0x20 or ord(char) == 0x7f for char in url):
            raise BadRequestError("Replay URL contains invalid characters")
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise BadRequestError("Replay URL must be a full http(s) URL")
        host = parsed.hostname.lower().rstrip(".")
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        canonical_host = host
        if literal is not None:
            canonical = getattr(literal, "ipv4_mapped", None) or literal
            canonical_host = str(canonical)
        if host in _PRIVATE_METADATA or canonical_host in _PRIVATE_METADATA:
            raise BadRequestError("Cloud metadata addresses are blocked")
        if allow_private:
            return
        if host == "localhost" or host.endswith(".localhost"):
            raise BadRequestError("Private addresses are blocked; enable OS access to allow them")
        if literal is not None and _private_address(str(literal)):
            raise BadRequestError("Private addresses are blocked; enable OS access to allow them")
        if not resolve:
            return
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            addresses = {item[4][0] for item in socket.getaddrinfo(host, port)}
        except (socket.gaierror, ValueError) as error:
            raise BadRequestError(f"Cannot resolve replay host {host}: {error}") from None
        for address in addresses:
            if _private_address(address):
                raise BadRequestError(
                    "Private addresses are blocked; enable OS access to allow them")

    def replay(self, exchange_id: str, *, method: str | None = None,
               url: str | None = None, headers=None, body: str | bytes | None = None,
               timeout: float = 20.0, allow_private: bool = False,
               session_id: str = "", workspace_id: str = "") -> dict:
        """Send an edited copy of one recorded request through a real client."""
        original = self.get(exchange_id)
        target_method = str(method or original["method"] or "GET").upper()[:16]
        target_url = str(url if url not in (None, "") else original["url"]).strip()
        self._validate_url(target_url, allow_private, resolve=True)
        source_headers = headers if headers is not None else original["request_headers"]
        clean_headers = _clean_headers(source_headers)
        original_parsed = urllib.parse.urlparse(str(original.get("url") or ""))
        target_parsed = urllib.parse.urlparse(target_url)
        def _origin(parsed):
            return (parsed.scheme.lower(), (parsed.hostname or "").lower().rstrip("."),
                    parsed.port or (443 if parsed.scheme == "https" else 80))
        if headers is None and _origin(original_parsed) != _origin(target_parsed):
            clean_headers = _bounded_headers_without(
                clean_headers, ("authorization", "proxy-authorization", "cookie"))
        if body is None:
            if original["request_body"]:
                payload = _sanitize_body_for_replay(
                    clean_headers, original["request_body"], original["request_encoding"])
            else:
                payload = b""
        elif isinstance(body, str):
            payload = body.encode("utf-8", errors="replace")
        elif isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        elif isinstance(body, (dict, list)):
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        else:
            raise BadRequestError("Replay body must be a string, JSON object/array or bytes")
        if len(payload) > MAX_BODY_BYTES:
            raise BadRequestError("Replay body is too large")
        # If a stored body was decoded from gzip/deflate, remove the request's
        # content-encoding/content-length so the edited request is not double-decoded.
        sending_headers = _bounded_headers_without(
            clean_headers, ("content-length", "content-encoding"))
        if payload:
            sending_headers.append(["Content-Length", str(len(payload))])
        started = time.monotonic()
        status, response_headers, response_body = self._send_http(
            target_method, target_url, sending_headers, payload,
            max(1.0, min(120.0, float(timeout or 20.0))), allow_private)
        elapsed = (time.monotonic() - started) * 1000.0
        created = self.record_exchange(
            method=target_method, url=target_url, status=status,
            request_headers=sending_headers, request_body=payload,
            response_headers=response_headers, response_body=response_body,
            duration_ms=elapsed, source="replay", session_id=session_id,
            workspace_id=workspace_id, parent_id=original["id"],
            note=f"Replay of {original['id']}",
        )
        return {"exchange": created, "original_id": original["id"]}

    @staticmethod
    def _send_http(method: str, url: str, headers: list[list[str]], body: bytes,
                   timeout: float, allow_private: bool):
        current_url = url
        current_method = method
        current_body = body
        current_headers = headers
        initial = urllib.parse.urlparse(url)
        current_origin = (initial.scheme.lower(), (initial.hostname or "").lower().rstrip("."),
                          initial.port or (443 if initial.scheme == "https" else 80))
        for hop in range(MAX_REPLAY_REDIRECTS + 1):
            parsed = urllib.parse.urlparse(current_url)
            host = parsed.hostname or ""
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query
            connection_cls = (http.client.HTTPSConnection if parsed.scheme == "https"
                              else http.client.HTTPConnection)
            connection = connection_cls(host, port, timeout=timeout)
            try:
                connection.connect()
                if not allow_private:
                    try:
                        peer = connection.sock.getpeername()[0]
                    except (AttributeError, OSError):
                        peer = ""
                    if peer and _private_address(peer):
                        connection.close()
                        raise BadRequestError(
                            "Private addresses are blocked; enable OS access to allow them")
                connection.request(current_method, path, body=current_body or None,
                                   headers={key: value for key, value in current_headers
                                            if key.lower() != "host"})
                response = connection.getresponse()
                status = int(response.status)
                response_headers = [[key, value] for key, value in response.getheaders()]
                length = response.getheader("Content-Length")
                if length:
                    try:
                        expected = int(length)
                    except ValueError:
                        expected = MAX_REPLAY_RESPONSE
                    if expected > MAX_REPLAY_RESPONSE:
                        response.close()
                        raise BadRequestError(
                            f"Replay response is larger than {MAX_REPLAY_RESPONSE} bytes")
                response_body = response.read(MAX_REPLAY_RESPONSE + 1)
                if len(response_body) > MAX_REPLAY_RESPONSE:
                    connection.close()
                    raise BadRequestError(
                        f"Replay response is larger than {MAX_REPLAY_RESPONSE} bytes")
                location = _header_value(response_headers, "location")
                connection.close()
            except (OSError, http.client.HTTPException) as error:
                raise UnavailableError(f"Replay failed: {error}") from None
            if status in {301, 302, 303, 307, 308} and location \
                    and hop < MAX_REPLAY_REDIRECTS:
                current_url = urllib.parse.urljoin(current_url, location)
                TrafficService._validate_url(current_url, allow_private, resolve=True)
                next_parsed = urllib.parse.urlparse(current_url)
                next_origin = (next_parsed.scheme.lower(),
                               (next_parsed.hostname or "").lower().rstrip("."),
                               next_parsed.port or (
                                   443 if next_parsed.scheme == "https" else 80))
                if next_origin != current_origin:
                    current_headers = _bounded_headers_without(
                        current_headers, ("authorization", "proxy-authorization", "cookie"))
                current_origin = next_origin
                if status == 303 or (status in {301, 302} and current_method == "POST"):
                    current_method = "GET"
                    current_body = b""
                    current_headers = _bounded_headers_without(
                        current_headers, ("content-length", "content-type",
                                          "content-encoding"))
                continue
            return status, response_headers, response_body
        raise UnavailableError("Replay followed too many redirects")

    # -- HAR --------------------------------------------------------------
    def export_har(self, *, host: str = "", session_id: str = "",
                   limit: int = MAX_HAR_EXCHANGES) -> dict:
        """Export recorded exchanges as a HAR 1.2 document."""
        take = max(1, min(MAX_HAR_EXCHANGES, int(limit or MAX_HAR_EXCHANGES)))
        clauses = []
        params: list = []
        if host:
            clauses.append("host = ?")
            params.append(str(host).lower().rstrip(".")[:255])
        if session_id:
            clauses.append("session_id = ?")
            params.append(str(session_id)[:120])
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._connect().execute(
            f"SELECT * FROM exchanges{where} ORDER BY ts ASC LIMIT ?",
            (*params, take),
        ).fetchall()
        entries = []
        for row in rows:
            data = self.get(row["id"], max_body_chars=MAX_BODY_BYTES)

            def body_record(text, encoding, truncated):
                record = {"size": int(row["request_bytes" if text is None else
                                           "response_bytes"] or 0),
                          "mimeType": row["content_type"]}
                if encoding == "base64":
                    record["text"] = text
                    record["encoding"] = "base64"
                else:
                    record["text"] = text
                if truncated:
                    record["_truncated"] = True
                return record

            parsed = urllib.parse.urlparse(row["url"])
            request = {
                "method": row["method"], "url": row["url"],
                "httpVersion": "HTTP/1.1",
                "cookies": [],
                "headers": [{"name": key, "value": value}
                            for key, value in data["request_headers"]],
                "queryString": [{"name": key, "value": value}
                                for key, value in urllib.parse.parse_qsl(parsed.query)],
                "headersSize": -1, "bodySize": int(row["request_bytes"] or 0),
            }
            if data["request_body"]:
                request["postData"] = {
                    "mimeType": _header_value(data["request_headers"], "content-type"),
                    "text": data["request_body"],
                }
                if data["request_encoding"] == "base64":
                    request["postData"]["_encoding"] = "base64"
            response = {
                "status": int(row["status"] or 0), "statusText": "",
                "httpVersion": "HTTP/1.1",
                "cookies": [],
                "headers": [{"name": key, "value": value}
                            for key, value in data["response_headers"]],
                "content": body_record(data["response_body"], data["response_encoding"],
                                       data["response_truncated"]),
                "redirectURL": _header_value(data["response_headers"], "location"),
                "headersSize": -1,
                "bodySize": int(row["response_bytes"] or 0),
            }
            entries.append({
                "startedDateTime": time.strftime(
                    "%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(row["ts"])),
                "time": float(row["duration_ms"] or 0.0),
                "request": request, "response": response, "cache": {},
                "timings": {"send": 0, "wait": float(row["duration_ms"] or 0.0),
                            "receive": 0},
                "_artex": {"id": row["id"], "source": row["source"],
                           "session_id": row["session_id"]},
            })
        return {"log": {
            "version": "1.2",
            "creator": {"name": "Mariana Studio", "version": "1.0"},
            "pages": [],
            "entries": entries,
        }}

    def import_har(self, document, *, session_id: str = "",
                   workspace_id: str = "") -> dict:
        """Import a HAR 1.2 document; invalid entries are skipped, not fatal."""
        if not isinstance(document, dict) or not isinstance(document.get("log"), dict):
            raise BadRequestError("Import expects a HAR document with a log object")
        entries = document["log"].get("entries")
        if not isinstance(entries, list):
            raise BadRequestError("HAR log.entries must be a list")
        imported = 0
        skipped = 0
        for entry in entries[:MAX_HAR_EXCHANGES]:
            if not isinstance(entry, dict):
                skipped += 1
                continue
            request = entry.get("request") if isinstance(entry.get("request"), dict) else {}
            response = entry.get("response") if isinstance(entry.get("response"), dict) else {}
            url = str(request.get("url") or "").strip()
            if not url:
                skipped += 1
                continue
            method = str(request.get("method") or "GET").upper()
            status_raw = response.get("status") or 0
            try:
                status = int(status_raw)
            except (TypeError, ValueError):
                status = 0
            started = entry.get("startedDateTime")
            timestamp = None
            if isinstance(started, str):
                try:
                    from datetime import datetime
                    timestamp = datetime.fromisoformat(
                        started.replace("Z", "+00:00")).timestamp()
                except ValueError:
                    timestamp = None
            request_headers = [[item.get("name"), item.get("value")]
                               for item in request.get("headers", [])
                               if isinstance(item, dict)]
            response_headers = [[item.get("name"), item.get("value")]
                                for item in response.get("headers", [])
                                if isinstance(item, dict)]
            post = request.get("postData") if isinstance(request.get("postData"), dict) else {}
            request_text = str(post.get("text") or "")
            req_body: str | bytes = request_text
            if post.get("_encoding") == "base64" or post.get("encoding") == "base64":
                try:
                    req_body = base64.b64decode(request_text)
                except (ValueError, TypeError):
                    req_body = request_text
            content = response.get("content") if isinstance(response.get("content"), dict) else {}
            response_text = str(content.get("text") or "")
            resp_body: str | bytes = response_text
            if content.get("encoding") == "base64":
                try:
                    resp_body = base64.b64decode(response_text)
                except (ValueError, TypeError):
                    resp_body = response_text
            try:
                duration = float(entry.get("time") or 0.0)
            except (TypeError, ValueError):
                duration = 0.0
            try:
                self.record_exchange(
                    method=method, url=url, status=status,
                    request_headers=request_headers, request_body=req_body,
                    response_headers=response_headers, response_body=resp_body,
                    content_type=str(content.get("mimeType") or ""),
                    duration_ms=duration, source="import", session_id=session_id,
                    workspace_id=workspace_id, ts=timestamp,
                    note="Imported HAR",
                )
                imported += 1
            except (BadRequestError, ConflictError, ValueError):
                skipped += 1
        return {"imported": imported, "skipped": skipped}


__all__ = ["TrafficService", "MAX_HAR_EXCHANGES"]
