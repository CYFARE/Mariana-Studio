"""LLM call telemetry: context composition, usage and optional request records.

Every metered model call can record one compact row: token usage, cache hits,
latency, and the byte composition of the assembled request (system, tools,
message roles and tool-result subset).  The store is a bounded SQLite database
under ``agent-workspace/telemetry/llm.db`` written by a background daemon so a
model call never waits on disk.  Request/response bodies are opt-in, truncated
and redacted; size-only telemetry is the default.

The summary endpoint computes pro-rata token shares per model the same way the
reference pipeline did: each section's byte share of one call is weighted by
that call's real input tokens, then averaged across calls.
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from pathlib import Path

from ...agents.envguard import redact_text
from ...workspace import ensure_workspace
from .backends import content_text

MAX_RECORDS_DEFAULT = 20_000
MAX_DAYS_DEFAULT = 30
DEFAULT_BODY_CHARS = 20_000
MAX_BODY_CHARS = 100_000
MAX_QUEUE = 4096


def _json_bytes(value) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))
    except (TypeError, ValueError, RecursionError):
        return len(str(value).encode("utf-8", errors="replace"))


def measure_request(config: dict, request) -> dict:
    """Measure byte composition of one assembled request (pure, bounded)."""
    if request is not None:
        messages = request.messages
    else:
        source = config.get("messages") if isinstance(config.get("messages"), list) else []
        messages = source
    system_bytes = 0
    user_bytes = 0
    assistant_bytes = 0
    other_bytes = 0
    tool_result_bytes = 0
    last_message_bytes = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        size = _json_bytes(message)
        last_message_bytes = size
        role = str(message.get("role") or "")
        text = content_text(message.get("content"))
        is_tool_result = (role == "tool" or text.lstrip().startswith("Tool results:")
                          or text.lstrip().startswith("Tool result for "))
        if role == "system":
            system_bytes += size
        elif role == "user":
            user_bytes += size
        elif role == "assistant":
            assistant_bytes += size
        else:
            other_bytes += size
        if is_tool_result:
            tool_result_bytes += size
    tools = config.get("tools") if isinstance(config.get("tools"), list) else []
    tools_bytes = _json_bytes(tools) if tools else 0
    return {
        "system_static_bytes": system_bytes, "system_dynamic_bytes": 0,
        "tools_bytes": tools_bytes, "messages_user_bytes": user_bytes,
        "messages_assistant_bytes": assistant_bytes,
        "messages_other_bytes": other_bytes,
        "last_message_bytes": last_message_bytes,
        "tool_result_bytes": tool_result_bytes,
        "message_count": len(messages), "tool_count": len(tools),
    }


def _usage_value(usage: dict, *keys) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0, int(value))
    return 0


class ModelTelemetry:
    """Background SQLite writer and bounded queries for LLM telemetry."""

    def __init__(self, root: Path, settings=None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.directory = self.workspace / "telemetry"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "llm.db"
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._local = threading.local()
        self._lock = threading.RLock()
        self._connections: list[sqlite3.Connection] = []
        self._queue: queue.Queue = queue.Queue(maxsize=MAX_QUEUE)
        self._writer: threading.Thread | None = None
        self._writer_lock = threading.Lock()
        self._closed = False
        self._enqueued = 0
        self._written = 0
        self._dropped = 0
        self._writes = 0
        self._init_schema()

    def _config(self) -> dict:
        try:
            value = self._settings().get("llm_telemetry")
        except Exception:  # noqa: BLE001
            value = None
        value = value if isinstance(value, dict) else {}
        return {
            "context_enabled": value.get("context_enabled", True) is not False,
            "record_bodies": bool(value.get("record_bodies", False)),
            "retention_days": max(1, min(365, int(value.get("retention_days") or
                                                 MAX_DAYS_DEFAULT))),
            "max_records": max(100, min(200_000, int(value.get("max_records") or
                                                     MAX_RECORDS_DEFAULT))),
            "body_chars": max(1000, min(MAX_BODY_CHARS, int(value.get("body_chars") or
                                                            DEFAULT_BODY_CHARS))),
        }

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
        connection = self._connect()
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS llm_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                lane TEXT NOT NULL DEFAULT 'model',
                status TEXT NOT NULL DEFAULT 'ok',
                elapsed REAL NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cache_read INTEGER NOT NULL DEFAULT 0,
                cache_write INTEGER NOT NULL DEFAULT 0,
                context_window INTEGER NOT NULL DEFAULT 0,
                system_static_bytes INTEGER NOT NULL DEFAULT 0,
                system_dynamic_bytes INTEGER NOT NULL DEFAULT 0,
                tools_bytes INTEGER NOT NULL DEFAULT 0,
                messages_user_bytes INTEGER NOT NULL DEFAULT 0,
                messages_assistant_bytes INTEGER NOT NULL DEFAULT 0,
                messages_other_bytes INTEGER NOT NULL DEFAULT 0,
                last_message_bytes INTEGER NOT NULL DEFAULT 0,
                tool_result_bytes INTEGER NOT NULL DEFAULT 0,
                message_count INTEGER NOT NULL DEFAULT 0,
                tool_count INTEGER NOT NULL DEFAULT 0,
                request_json TEXT NOT NULL DEFAULT '',
                response_text TEXT NOT NULL DEFAULT '',
                error TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS llm_calls_ts ON llm_calls(ts DESC);
            CREATE INDEX IF NOT EXISTS llm_calls_model ON llm_calls(model, ts DESC);
            CREATE INDEX IF NOT EXISTS llm_calls_lane ON llm_calls(lane, ts DESC);
            """
        )
        connection.commit()

    # -- writer -----------------------------------------------------------
    def _ensure_writer(self) -> None:
        if self._writer is not None and self._writer.is_alive():
            return
        with self._writer_lock:
            if self._writer is not None and self._writer.is_alive():
                return
            self._writer = threading.Thread(
                target=self._writer_loop, name="llm-telemetry-writer", daemon=True)
            self._writer.start()

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                try:
                    self._write(item)
                except Exception:  # noqa: BLE001 - telemetry must never break a model call
                    pass
                finally:
                    with self._lock:
                        self._written += 1
            finally:
                self._queue.task_done()

    def _write(self, row: dict) -> None:
        connection = self._connect()
        columns = list(row.keys())
        placeholders = ", ".join("?" for _ in columns)
        with self._lock:
            connection.execute(
                f"INSERT INTO llm_calls ({', '.join(columns)}) VALUES ({placeholders})",
                [row[column] for column in columns],
            )
            connection.commit()
            self._writes += 1
            prune = self._writes % 64 == 0
        if prune:
            self._prune()

    def _enqueue(self, row: dict) -> None:
        if self._closed:
            return
        self._ensure_writer()
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            with self._lock:
                self._dropped += 1
            return
        with self._lock:
            self._enqueued += 1

    def flush(self, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout or 0.0))
        while self._queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)
        return True

    def close(self) -> None:
        self._closed = True
        if self._writer is not None and self._writer.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._writer.join(timeout=2.0)
        with self._lock:
            connections = list(self._connections)
            self._connections.clear()
        for connection in connections:
            try:
                connection.close()
            except sqlite3.Error:
                pass

    # -- recording --------------------------------------------------------
    def _base_row(self, model_id: str, config: dict, status: str,
                  elapsed: float) -> tuple[dict, dict]:
        config_values = self._config()
        lane = str(config.get("telemetry_lane") or "model")[:40]
        row = {
            "ts": time.time(), "model": str(model_id or "")[:200], "lane": lane,
            "status": status, "elapsed": max(0.0, float(elapsed or 0.0)),
            "input_tokens": 0, "output_tokens": 0, "cache_read": 0, "cache_write": 0,
            "context_window": 0, **{key: 0 for key in (
                "system_static_bytes", "system_dynamic_bytes", "tools_bytes",
                "messages_user_bytes", "messages_assistant_bytes", "messages_other_bytes",
                "last_message_bytes", "tool_result_bytes", "message_count", "tool_count")},
            "request_json": "", "response_text": "", "error": "",
        }
        return row, config_values

    def record_success(self, model_id: str, config: dict, request, result: dict) -> None:
        row, values = self._base_row(model_id, config, "ok", result.get("elapsed", 0.0))
        if not values["context_enabled"] and not values["record_bodies"]:
            return
        row.update(measure_request(config, request))
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        row["input_tokens"] = _usage_value(usage, "prompt_tokens", "input_tokens")
        row["output_tokens"] = _usage_value(usage, "completion_tokens", "output_tokens")
        row["cache_read"] = _usage_value(usage, "cached_tokens", "cache_read_tokens",
                                         "cache_read_input_tokens")
        row["cache_write"] = _usage_value(usage, "cache_creation_tokens",
                                          "cache_write_tokens")
        if values["record_bodies"]:
            limit = values["body_chars"]
            messages = getattr(request, "messages", None) if request is not None else None
            payload = {
                "system_prompt": config.get("system_prompt", ""),
                "messages": messages or [],
                "tools": [tool.get("id") or tool.get("name") for tool in
                          (config.get("tools") or []) if isinstance(tool, dict)],
                "max_tokens": getattr(request, "max_tokens", None) if request else None,
                "temperature": getattr(request, "temperature", None) if request else None,
            }
            encoded = json.dumps(payload, ensure_ascii=False, default=str)
            row["request_json"] = redact_text(encoded, limit=limit)
            reply = str(result.get("reply") or "")
            reasoning = str(result.get("reasoning") or "")
            response = reply + (("\n[reasoning]\n" + reasoning) if reasoning else "")
            row["response_text"] = redact_text(response, limit=limit)
        self._enqueue(row)

    def record_failure(self, model_id: str, config: dict, error, elapsed: float = 0.0) -> None:
        row, values = self._base_row(model_id, config, "error", elapsed)
        if not values["context_enabled"] and not values["record_bodies"]:
            return
        measurements = measure_request(config, None)
        row.update(measurements)
        row["error"] = redact_text(str(error) or type(error).__name__, limit=500)
        if values["record_bodies"]:
            payload = {
                "system_prompt": config.get("system_prompt", ""),
                "messages": config.get("messages") or [],
                "tools": [tool.get("id") or tool.get("name") for tool in
                          (config.get("tools") or []) if isinstance(tool, dict)],
            }
            row["request_json"] = redact_text(
                json.dumps(payload, ensure_ascii=False, default=str),
                limit=values["body_chars"])
        self._enqueue(row)

    # -- queries ----------------------------------------------------------
    def _prune(self) -> int:
        config = self._config()
        cutoff = time.time() - config["retention_days"] * 86_400
        connection = self._connect()
        removed = 0
        with self._lock:
            cursor = connection.execute("DELETE FROM llm_calls WHERE ts < ?", (cutoff,))
            removed += int(cursor.rowcount or 0)
            count = connection.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0]
            excess = int(count) - config["max_records"]
            if excess > 0:
                victims = connection.execute(
                    "SELECT id FROM llm_calls ORDER BY ts ASC, id ASC LIMIT ?",
                    (excess,),
                ).fetchall()
                connection.executemany("DELETE FROM llm_calls WHERE id = ?",
                                       [(row["id"],) for row in victims])
                removed += len(victims)
            connection.commit()
        return removed

    def prune(self) -> dict:
        return {"deleted": self._prune()}

    def summary(self, *, days: int = 7, limit: int = 20) -> dict:
        """Aggregate usage and context shares per model over recent calls."""
        days_value = max(1, min(365, int(days or 7)))
        take = max(1, min(100, int(limit or 20)))
        cutoff = time.time() - days_value * 86_400
        connection = self._connect()
        rows = connection.execute(
            """SELECT model, lane, input_tokens, output_tokens, cache_read, cache_write,
                      elapsed, system_static_bytes, system_dynamic_bytes, tools_bytes,
                      messages_user_bytes, messages_assistant_bytes, messages_other_bytes,
                      tool_result_bytes, last_message_bytes
               FROM llm_calls WHERE ts >= ? ORDER BY ts DESC LIMIT 50000""",
            (cutoff,),
        ).fetchall()
        groups: dict[str, dict] = {}
        for row in rows:
            key = str(row["model"] or "(unknown)")
            group = groups.get(key)
            if group is None:
                group = {
                    "model": key, "lanes": set(), "calls": 0, "input_tokens": 0,
                    "output_tokens": 0, "cache_read": 0, "cache_write": 0,
                    "elapsed": 0.0, "input_samples": [], "bytes": {
                        "system_static": 0, "system_dynamic": 0, "tools": 0,
                        "user": 0, "assistant": 0, "other": 0, "tool_result": 0,
                    },
                    "weighted": {"system": 0.0, "tools": 0.0, "user": 0.0,
                                 "assistant": 0.0, "other": 0.0, "tool_result": 0.0},
                    "weight_total": 0.0,
                }
                groups[key] = group
            group["calls"] += 1
            group["lanes"].add(str(row["lane"] or "model"))
            input_tokens = int(row["input_tokens"] or 0)
            group["input_tokens"] += input_tokens
            group["output_tokens"] += int(row["output_tokens"] or 0)
            group["cache_read"] += int(row["cache_read"] or 0)
            group["cache_write"] += int(row["cache_write"] or 0)
            group["elapsed"] += float(row["elapsed"] or 0.0)
            group["input_samples"].append(input_tokens)
            sections = {
                "system": int(row["system_static_bytes"] or 0)
                + int(row["system_dynamic_bytes"] or 0),
                "tools": int(row["tools_bytes"] or 0),
                "user": int(row["messages_user_bytes"] or 0),
                "assistant": int(row["messages_assistant_bytes"] or 0),
                "other": int(row["messages_other_bytes"] or 0),
            }
            total = sum(sections.values())
            for name, value in sections.items():
                if name == "system":
                    group["bytes"]["system_static"] += int(row["system_static_bytes"] or 0)
                    group["bytes"]["system_dynamic"] += int(
                        row["system_dynamic_bytes"] or 0)
                else:
                    group["bytes"][name] += value
            group["bytes"]["tool_result"] += int(row["tool_result_bytes"] or 0)
            if total > 0 and input_tokens > 0:
                weight = float(input_tokens)
                group["weight_total"] += weight
                for name, value in sections.items():
                    group["weighted"][name] += weight * (value / total)
                group["weighted"]["tool_result"] += weight * (
                    int(row["tool_result_bytes"] or 0) / total)
        results = []
        for group in groups.values():
            samples = sorted(group["input_samples"])
            def percentile(fraction: float) -> int:
                if not samples:
                    return 0
                index = min(len(samples) - 1, max(0, int(round(fraction * (len(samples) - 1)))))
                return samples[index]
            weight_total = group["weight_total"] or 1.0
            shares = {name: round(value / weight_total, 4)
                      for name, value in group["weighted"].items() if name != "tool_result"}
            shares["tool_result"] = round(group["weighted"]["tool_result"] / weight_total, 4)
            input_total = group["input_tokens"] or 1
            results.append({
                "model": group["model"], "lanes": sorted(group["lanes"]),
                "calls": group["calls"], "input_tokens": group["input_tokens"],
                "output_tokens": group["output_tokens"],
                "cache_read": group["cache_read"], "cache_write": group["cache_write"],
                "cache_read_ratio": round(group["cache_read"] / input_total, 4),
                "elapsed_seconds": round(group["elapsed"], 3),
                "input_p50": percentile(0.50), "input_p90": percentile(0.90),
                "input_p99": percentile(0.99), "input_max": max(samples or [0]),
                "shares": shares,
                "bytes": {key: group["bytes"][key] for key in (
                    "system_static", "system_dynamic", "tools", "user", "assistant",
                    "other", "tool_result")},
            })
        results.sort(key=lambda item: (-item["input_tokens"], item["model"]))
        totals = {
            "calls": sum(item["calls"] for item in results),
            "input_tokens": sum(item["input_tokens"] for item in results),
            "output_tokens": sum(item["output_tokens"] for item in results),
            "cache_read": sum(item["cache_read"] for item in results),
        }
        totals["cache_read_ratio"] = round(
            totals["cache_read"] / totals["input_tokens"], 4) if totals["input_tokens"] else 0.0
        return {
            "enabled": self._config()["context_enabled"] or self._config()["record_bodies"],
            "days": days_value, "totals": totals, "by_model": results[:take],
            "queue": {"enqueued": self._enqueued, "written": self._written,
                      "dropped": self._dropped, "pending": self._queue.qsize()},
        }

    def calls(self, *, limit: int = 50, offset: int = 0, model: str = "",
              lane: str = "", status: str = "") -> dict:
        take = max(1, min(200, int(limit or 50)))
        skip = max(0, min(1_000_000, int(offset or 0)))
        clauses = []
        params: list = []
        if model:
            clauses.append("model = ?")
            params.append(str(model)[:200])
        if lane:
            clauses.append("lane = ?")
            params.append(str(lane)[:40])
        if status:
            clauses.append("status = ?")
            params.append(str(status)[:20])
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._connect().execute(
            f"SELECT * FROM llm_calls{where} ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
            (*params, take + 1, skip),
        ).fetchall()
        more = len(rows) > take
        records = []
        for row in rows[:take]:
            item = dict(row)
            if len(item.get("request_json") or "") > 4000:
                item["request_preview"] = item["request_json"][:4000]
                item["request_json"] = ""
            records.append(item)
        total = self._connect().execute(
            f"SELECT COUNT(*) FROM llm_calls{where}", params).fetchone()[0]
        return {"calls": records, "total": int(total), "offset": skip,
                "limit": take, "more": more}

    def get_call(self, call_id: int) -> dict:
        try:
            identifier = int(call_id)
        except (TypeError, ValueError):
            raise ValueError("call id must be a number") from None
        row = self._connect().execute(
            "SELECT * FROM llm_calls WHERE id = ?", (identifier,)).fetchone()
        if row is None:
            raise LookupError("That LLM call record was not found")
        return dict(row)

    def clear(self) -> dict:
        with self._lock:
            connection = self._connect()
            cursor = connection.execute("DELETE FROM llm_calls")
            connection.commit()
            return {"deleted": int(cursor.rowcount or 0)}


__all__ = ["ModelTelemetry", "measure_request"]
