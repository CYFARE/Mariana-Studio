"""Model Context Protocol (MCP) support: local stdio servers as IDE tools.

An MCP server is a child process that speaks newline-delimited JSON-RPC 2.0 on
stdin/stdout.  :class:`StdioPeer` owns that transport (request routing, bounded
notifications and a drained stderr) and :class:`McpManager` owns the lifecycle:
start, handshake, tool/resource discovery, calls and shutdown.  Commands are
always executed as an argument vector, never through a shell.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from ..agents.envguard import sanitize_environment
from .errors import BadRequestError, ConflictError, NotFoundError, UnavailableError
from .settings import SettingsStore

CLIENT_NAME = "Mariana Studio"
CLIENT_VERSION = "1.0"
PROTOCOL_VERSION = "2025-06-18"
MAX_LINE = 4 * 1024 * 1024
MAX_RESULT_CHARS = 60_000
MAX_STDERR = 8_000
START_TIMEOUT = 20.0
CALL_TIMEOUT = 120.0
MAX_PAGES = 20


class McpError(RuntimeError):
    """A JSON-RPC or transport failure from an MCP server."""

    def __init__(self, message: str = "", code: int = -32603):
        super().__init__(message)
        self.code = int(code)


class _Waiter:
    __slots__ = ("event", "result", "error")

    def __init__(self):
        self.event = threading.Event()
        self.result = None
        self.error = None


def _capability(capabilities, name: str) -> bool:
    """A declared MCP capability is usually an empty object, which is falsy."""
    return (isinstance(capabilities, dict) and name in capabilities
            and capabilities[name] is not None and capabilities[name] is not False)


def _bounded(value, limit: int = MAX_RESULT_CHARS):
    """JSON-safe, size-bounded value for one tool result."""
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        text = str(value)
    if len(text) > limit:
        return text[:limit] + "\n… (truncated)"
    return value


def _sampling_text(container) -> str:
    """Join the text blocks an MCP sampling message can contain."""
    if isinstance(container, str):
        return container
    if isinstance(container, list):
        parts = []
        for item in container:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), (str, list)):
                    parts.append(_sampling_text(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    if isinstance(container, dict):
        return _sampling_text(container.get("content") or container.get("text") or "")
    return ""


class StdioPeer:
    """One newline-delimited JSON-RPC 2.0 peer over a child process's stdio."""

    def __init__(self, command: str, args=None, env=None, cwd: str | None = None,
                 name: str = "mcp", on_notification=None, on_request=None):
        self.name = name
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._pending: dict[int, _Waiter] = {}
        self._notifications: deque = deque(maxlen=500)
        self._notification_seq = 0
        self._counter = 0
        self._closed = False
        self._on_notification = on_notification
        self._on_request = on_request
        self.stderr = deque(maxlen=80)
        working = Path(cwd).expanduser() if cwd else None
        if working is not None and not working.is_dir():
            raise BadRequestError(f"MCP server {name!r} has a cwd that is not a folder: {cwd}")
        executable = command
        separators = {os.sep, os.altsep or os.sep}
        if not os.path.isabs(executable) and not any(sep in executable for sep in separators):
            executable = shutil.which(command) or ""
        elif not os.path.isabs(executable):
            # A relative path with a separator belongs to the configured cwd.
            candidate = (working / executable) if working is not None else Path(executable)
            executable = str(candidate.resolve()) if candidate.is_file() else ""
        if not executable or not os.path.exists(executable):
            raise UnavailableError(
                f"MCP server {name!r} cannot find the command {command!r}. Install it or "
                "correct the command in Settings → Integrations → MCP servers.")
        # Inherited Studio/provider secrets are removed; the operator-configured
        # env map is merged after the scrub because it was explicitly chosen.
        environment = sanitize_environment(os.environ, extra=env or {})
        try:
            self.process = subprocess.Popen(
                [executable, *[str(item) for item in (args or [])]],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=str(working) if working else None, env=environment,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                start_new_session=(os.name == "posix"),
            )
        except OSError as error:
            raise UnavailableError(
                f"MCP server {name!r} could not start: {error}. Check its command in Settings.") from None
        self._reader = threading.Thread(
            target=self._read_stdout, name=f"mcp-{name}-out", daemon=True)
        self._err = threading.Thread(
            target=self._read_stderr, name=f"mcp-{name}-err", daemon=True)
        self._reader.start()
        self._err.start()

    # -- transport --------------------------------------------------------
    @property
    def alive(self) -> bool:
        return not self._closed and self.process.poll() is None

    def _read_stdout(self) -> None:
        stream = self.process.stdout
        while stream is not None:
            try:
                line = stream.readline(MAX_LINE)
            except (ValueError, OSError):
                break
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self.stderr.append(line[:400])
                continue
            if not isinstance(message, dict):
                continue
            if "id" in message and ("result" in message or "error" in message):
                with self._lock:
                    waiter = self._pending.pop(message.get("id"), None)
                if waiter is not None:
                    waiter.result = message.get("result")
                    waiter.error = message.get("error")
                    waiter.event.set()
            elif "id" in message and message.get("method"):
                # A server-to-client request (ACP permission prompts, MCP sampling and
                # similar).  Answer off the reader thread so a slow handler cannot
                # stall responses for pending client requests.
                threading.Thread(
                    target=self._answer_request,
                    args=(message.get("id"), message.get("method"),
                          message.get("params") or {}),
                    name=f"{self.name}-request", daemon=True).start()
            elif message.get("method"):
                with self._lock:
                    self._notification_seq += 1
                    self._notifications.append({
                        "seq": self._notification_seq,
                        "method": message.get("method"),
                        "params": message.get("params") or {},
                    })
                if self._on_notification is not None:
                    try:
                        self._on_notification(message.get("method"),
                                              message.get("params") or {})
                    except Exception:  # noqa: BLE001 - a listener must not kill the reader
                        pass
        self._fail_pending("The MCP server closed its output")

    def _read_stderr(self) -> None:
        stream = self.process.stderr
        while stream is not None:
            try:
                line = stream.readline(MAX_LINE)
            except (ValueError, OSError):
                break
            if not line:
                break
            self.stderr.append(line.rstrip()[:400])

    def _answer_request(self, request_id, method: str, params: dict) -> None:
        result = None
        error = None
        if self._on_request is not None:
            try:
                result = self._on_request(method, params)
            except Exception as failure:  # noqa: BLE001 - answer with an error, keep reading
                error = {"code": int(getattr(failure, "code", -32603)),
                         "message": str(failure) or type(failure).__name__}
        else:
            error = {"code": -32601, "message": f"Unsupported request: {method}"}
        message = {"jsonrpc": "2.0", "id": request_id}
        if error is not None:
            message["error"] = error
        else:
            message["result"] = result if result is not None else {}
        try:
            self._write(message)
        except McpError:
            pass

    def _fail_pending(self, message: str) -> None:
        with self._lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for waiter in pending:
            waiter.error = {"code": -32000, "message": message}
            waiter.event.set()

    @property
    def stderr_text(self) -> str:
        return "\n".join(list(self.stderr)[-20:])[-MAX_STDERR:]

    def _write(self, message: dict) -> None:
        if not self.alive:
            raise McpError(
                "The MCP server is not running; restart it from Settings → Integrations.")
        payload = json.dumps(message, ensure_ascii=False, default=str) + "\n"
        with self._write_lock:
            try:
                self.process.stdin.write(payload)
                self.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                raise McpError("The MCP server stopped accepting input") from None

    def notify(self, method: str, params=None) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def request(self, method: str, params=None, timeout: float = CALL_TIMEOUT):
        waiter = _Waiter()
        with self._lock:
            self._counter += 1
            request_id = self._counter
            self._pending[request_id] = waiter
        self._write({"jsonrpc": "2.0", "id": request_id, "method": method,
                     "params": params or {}})
        if not waiter.event.wait(timeout):
            with self._lock:
                self._pending.pop(request_id, None)
            try:
                self._write({"jsonrpc": "2.0", "method": "notifications/cancelled",
                             "params": {"requestId": request_id, "reason": "timeout"}})
            except McpError:
                pass
            raise McpError(
                f"The MCP server did not answer {method!r} within {int(timeout)} seconds")
        if waiter.error:
            detail = waiter.error.get("message") if isinstance(waiter.error, dict) else str(waiter.error)
            raise McpError(str(detail or f"{method} failed"))
        return waiter.result

    def notifications(self, since: int = 0) -> list[dict]:
        with self._lock:
            return [dict(item) for item in self._notifications if item["seq"] > since]

    def notification_seq(self) -> int:
        with self._lock:
            return self._notification_seq

    def close(self, timeout: float = 3.0) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.process.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                    except OSError:
                        self.process.terminate()
                else:
                    self.process.terminate()
        except OSError:
            pass
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                else:
                    self.process.kill()
                self.process.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        self._fail_pending("The MCP server was stopped")


class McpManager:
    """Lifecycle and tool catalog for every configured MCP server."""

    def __init__(self, root: Path, settings: SettingsStore, sampler=None):
        self.root = Path(root).resolve()
        self.settings = settings
        self.sampler = sampler
        self._lock = threading.RLock()
        self._clients: dict[str, dict] = {}
        self._refreshing: set[str] = set()
        self._closed = False

    # -- configuration ----------------------------------------------------
    def server_configs(self) -> list[dict]:
        value = self.settings.get().get("mcp_servers") or []
        return [dict(item) for item in value if isinstance(item, dict)]

    def config(self, server_id: str) -> dict:
        for item in self.server_configs():
            if item.get("id") == server_id:
                return item
        raise NotFoundError(
            f"MCP server {server_id!r} is not configured; add it in Settings → Integrations")

    def _state(self, server_id: str) -> dict:
        with self._lock:
            entry = self._clients.get(server_id) or {}
            peer = entry.get("peer")
            if peer is not None and not peer.alive:
                entry["error"] = entry.get("error") or "The MCP server exited"
                entry["peer"] = None
                entry["tools"] = []
                entry["resources"] = []
                entry["resource_templates"] = []
                entry["prompts"] = []
            return {
                "running": peer is not None and peer.alive,
                "peer": peer,
                "tools": entry.get("tools") or [],
                "resources": entry.get("resources") or [],
                "resource_templates": entry.get("resource_templates") or [],
                "prompts": entry.get("prompts") or [],
                "server_info": entry.get("server_info") or {},
                "capabilities": entry.get("capabilities") or {},
                "protocol_version": entry.get("protocol_version") or "",
                "updated_at": entry.get("updated_at"),
                "error": entry.get("error") or "",
                "started_at": entry.get("started_at"),
            }

    def status(self, server_id: str) -> dict:
        config = self.config(server_id)
        state = self._state(server_id)
        peer = state.pop("peer")
        return {
            "id": config.get("id"), "name": config.get("name") or config.get("id"),
            "command": config.get("command"), "args": config.get("args") or [],
            "enabled": bool(config.get("enabled", True)),
            **state,
            "tools_count": len(state["tools"]),
            "stderr": peer.stderr_text if peer is not None else "",
            "notification_seq": peer.notification_seq() if peer is not None else 0,
        }

    def list_servers(self) -> list[dict]:
        return [self.status(config["id"]) for config in self.server_configs()]

    def tools(self) -> list[dict]:
        """Every qualified tool, ready to merge into an IDE tool list."""
        tools = []
        for config in self.server_configs():
            if not config.get("enabled", True):
                continue
            state = self._state(config["id"])
            if not state["running"]:
                continue
            for tool in state["tools"]:
                name = str(tool.get("name") or "").strip()
                if not name:
                    continue
                entry = {
                    "id": f"mcp:{config['id']}:{name}",
                    "type": f"mcp:{config['id']}:{name}",
                    "label": tool.get("title") or tool.get("name") or name,
                    "description": tool.get("description") or "",
                    "params": _schema_params(tool.get("inputSchema") or {}),
                    "input_schema": tool.get("inputSchema") or {},
                    "server": config["id"],
                    "name": name,
                    "enabled": True,
                    "config": {},
                }
                if isinstance(tool.get("outputSchema"), dict):
                    entry["output_schema"] = tool["outputSchema"]
                tools.append(entry)
        return tools

    # -- lifecycle --------------------------------------------------------
    def start(self, server_id: str) -> dict:
        config = self.config(server_id)
        if not config.get("enabled", True):
            raise ConflictError(
                f"MCP server {server_id!r} is disabled; enable it in Settings → Integrations")
        with self._lock:
            if self._closed:
                raise UnavailableError("Studio is shutting down")
            state = self._state(server_id)
            if state["peer"] is not None:
                return self.status(server_id)
            entry = self._clients.setdefault(server_id, {})
            entry["error"] = ""
            entry["tools"] = []
            entry["resources"] = []
            entry["resource_templates"] = []
            entry["prompts"] = []
            entry["server_info"] = {}
            entry["capabilities"] = {}
            entry["protocol_version"] = ""
            entry["updated_at"] = None

            def on_notification(method, params):
                self._handle_notification(server_id, method, params)

            def on_request(method, params):
                return self._handle_request(server_id, method, params)

            capabilities = {"roots": {"listChanged": True}}
            if self.sampler is not None:
                capabilities["sampling"] = {}
            try:
                peer = StdioPeer(
                    str(config.get("command") or ""), config.get("args") or [],
                    env=config.get("env") or {}, cwd=config.get("cwd") or None,
                    name=server_id, on_notification=on_notification,
                    on_request=on_request)
            except Exception as failure:
                entry["error"] = str(failure)
                raise
            entry["peer"] = peer
            entry["started_at"] = time.time()
        try:
            result = peer.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": capabilities,
                "clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
            }, timeout=START_TIMEOUT)
            peer.notify("notifications/initialized")
            entry["server_info"] = (result or {}).get("serverInfo") or {}
            entry["capabilities"] = (result or {}).get("capabilities") or {}
            entry["protocol_version"] = str((result or {}).get("protocolVersion") or "")
            self._discover(entry, peer)
            entry["updated_at"] = time.time()
            return self.status(server_id)
        except McpError as failure:
            entry["error"] = str(failure)
            entry["peer"] = None
            entry["tools"] = []
            entry["resources"] = []
            entry["resource_templates"] = []
            entry["prompts"] = []
            entry["updated_at"] = None
            peer.close()
            raise UnavailableError(
                f"MCP server {server_id!r} did not start: {failure}. Check its command and "
                "stderr in Settings → Integrations.") from None
        except Exception:
            entry["peer"] = None
            entry["tools"] = []
            entry["resources"] = []
            entry["resource_templates"] = []
            entry["prompts"] = []
            entry["updated_at"] = None
            peer.close()
            raise

    def _discover(self, entry: dict, peer: StdioPeer) -> None:
        """Fetch every catalog family declared by the server capabilities."""
        capabilities = entry.get("capabilities") or {}
        entry["tools"] = self._paginate(peer, "tools/list", "tools")
        entry["resources"] = []
        entry["resource_templates"] = []
        entry["prompts"] = []
        if _capability(capabilities, "resources"):
            try:
                entry["resources"] = self._paginate(peer, "resources/list", "resources")
            except McpError:
                pass
            try:
                entry["resource_templates"] = self._paginate(
                    peer, "resources/templates/list", "resourceTemplates")
            except McpError:
                pass
        if _capability(capabilities, "prompts"):
            try:
                entry["prompts"] = self._paginate(peer, "prompts/list", "prompts")
            except McpError:
                pass

    @staticmethod
    def _paginate(peer: StdioPeer, method: str, key: str) -> list[dict]:
        items: list[dict] = []
        cursor = None
        for _ in range(MAX_PAGES):
            params = {"cursor": cursor} if cursor else {}
            result = peer.request(method, params, timeout=START_TIMEOUT) or {}
            found = result.get(key) if isinstance(result, dict) else None
            if isinstance(found, list):
                items.extend(item for item in found if isinstance(item, dict))
            cursor = result.get("nextCursor") if isinstance(result, dict) else None
            if not cursor:
                break
        return items

    def _refresh_lists(self, server_id: str, peer: StdioPeer) -> dict:
        state = self._state(server_id)
        if state["peer"] is not peer or not peer.alive:
            return self.status(server_id)
        capabilities = state["capabilities"]
        tools = self._paginate(peer, "tools/list", "tools")
        resources = state["resources"]
        templates = state["resource_templates"]
        prompts = state["prompts"]
        if _capability(capabilities, "resources"):
            try:
                resources = self._paginate(peer, "resources/list", "resources")
            except McpError:
                pass
            try:
                templates = self._paginate(peer, "resources/templates/list", "resourceTemplates")
            except McpError:
                pass
        if _capability(capabilities, "prompts"):
            try:
                prompts = self._paginate(peer, "prompts/list", "prompts")
            except McpError:
                pass
        with self._lock:
            entry = self._clients.get(server_id)
            if entry is None or entry.get("peer") is not peer:
                return self.status(server_id)
            entry["tools"] = tools
            entry["resources"] = resources
            entry["resource_templates"] = templates
            entry["prompts"] = prompts
            entry["updated_at"] = time.time()
        return self.status(server_id)

    def refresh(self, server_id: str) -> dict:
        """Rediscover a server's tools, resources, templates and prompts."""
        self.config(server_id)
        peer = self._peer_for(server_id)
        try:
            return self._refresh_lists(server_id, peer)
        except McpError as failure:
            raise UnavailableError(
                f"MCP server {server_id!r} could not refresh its catalog: {failure}") from None

    def _schedule_refresh(self, server_id: str, peer: StdioPeer) -> None:
        with self._lock:
            if self._closed or server_id in self._refreshing:
                return
            self._refreshing.add(server_id)

        def work() -> None:
            try:
                if peer.alive:
                    self._refresh_lists(server_id, peer)
            except Exception:  # noqa: BLE001 - a background refresh must not crash
                pass
            finally:
                with self._lock:
                    self._refreshing.discard(server_id)

        threading.Thread(
            target=work, name=f"mcp-refresh-{server_id}", daemon=True).start()

    def _handle_notification(self, server_id: str, method: str, params: dict) -> None:
        if method not in {"notifications/tools/list_changed",
                          "notifications/resources/list_changed",
                          "notifications/prompts/list_changed"}:
            return
        with self._lock:
            entry = self._clients.get(server_id) or {}
            peer = entry.get("peer")
            if peer is None or not peer.alive:
                return
        self._schedule_refresh(server_id, peer)

    def _handle_request(self, server_id: str, method: str, params: dict):
        if method == "ping":
            return {}
        if method == "roots/list":
            return {"roots": [{"uri": self.root.as_uri(),
                               "name": self.root.name or "workspace"}]}
        if method == "sampling/createMessage":
            return self._sample(params)
        raise McpError(f"Unsupported MCP request: {method}", -32601)

    def _sample(self, params: dict) -> dict:
        if self.sampler is None:
            raise McpError(
                "MCP sampling is not enabled; configure a model sampler first", -32601)
        messages = []
        raw_messages = params.get("messages") if isinstance(params, dict) else []
        for item in raw_messages if isinstance(raw_messages, list) else []:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "user").lower()
            if role not in {"user", "assistant"}:
                role = "user"
            content = _sampling_text(item.get("content"))
            if content:
                messages.append({"role": role, "content": content})
        if not messages:
            raise McpError("MCP sampling request has no messages", -32602)
        system_prompt = _sampling_text(params.get("systemPrompt") or "")
        try:
            max_tokens = int(params.get("maxTokens") or params.get("max_tokens") or 512)
        except (TypeError, ValueError, OverflowError):
            max_tokens = 512
        max_tokens = max(1, min(4096, max_tokens))
        try:
            result = self.sampler(messages, system_prompt, max_tokens)
        except Exception as failure:  # noqa: BLE001 - report through JSON-RPC error
            raise McpError(f"MCP sampling failed: {failure}") from failure
        model = "mariana"
        if isinstance(result, dict):
            text = str(result.get("text") or result.get("reply") or "")
            model = str(result.get("model") or model)
        else:
            text = str(result or "")
        return {"role": "assistant", "model": model, "stopReason": "endTurn",
                "content": {"type": "text", "text": text[:MAX_RESULT_CHARS]}}

    def ping(self, server_id: str, timeout: float = 5.0) -> dict:
        """Check that a server answers the MCP ping request."""
        self.config(server_id)
        peer = self._peer_for(server_id)
        started = time.monotonic()
        try:
            peer.request("ping", {}, timeout=max(0.5, min(float(timeout), 30.0)))
        except (McpError, TypeError, ValueError) as failure:
            raise UnavailableError(
                f"MCP server {server_id!r} did not answer ping: {failure}") from None
        return {"server": server_id, "ok": True,
                "latency_ms": round((time.monotonic() - started) * 1000, 1)}

    def notifications(self, server_id: str, since: int = 0) -> dict:
        """Recent server notifications, paged by their monotonic sequence number."""
        self.config(server_id)
        state = self._state(server_id)
        peer = state["peer"]
        if peer is None:
            return {"server": server_id, "seq": 0, "notifications": []}
        return {"server": server_id, "seq": peer.notification_seq(),
                "notifications": peer.notifications(max(0, int(since or 0)))}

    def stop(self, server_id: str) -> dict:
        self.config(server_id)
        with self._lock:
            entry = self._clients.get(server_id) or {}
            peer = entry.pop("peer", None)
        if peer is not None:
            peer.close()
        with self._lock:
            entry = self._clients.get(server_id) or {}
            entry["tools"] = []
            entry["resources"] = []
            entry["resource_templates"] = []
            entry["prompts"] = []
            entry["updated_at"] = None
        return self.status(server_id)

    def restart(self, server_id: str) -> dict:
        self.stop(server_id)
        return self.start(server_id)

    # -- calls ------------------------------------------------------------
    def _peer_for(self, server_id: str) -> StdioPeer:
        state = self._state(server_id)
        if state["peer"] is None:
            self.start(server_id)
            state = self._state(server_id)
        peer = state["peer"]
        if peer is None:
            raise UnavailableError(
                f"MCP server {server_id!r} is not running; start it in Settings → Integrations")
        return peer

    def call_tool(self, qualified: str, arguments: dict | None = None,
                  timeout: float = CALL_TIMEOUT) -> dict:
        server_id, name = _qualified(qualified)
        self.config(server_id)
        peer = self._peer_for(server_id)
        try:
            result = peer.request("tools/call", {
                "name": name, "arguments": dict(arguments or {}),
            }, timeout=max(1.0, min(float(timeout), 600.0)))
        except McpError as failure:
            raise UnavailableError(f"MCP tool {qualified} failed: {failure}") from None
        return _tool_result(qualified, result)

    def read_resource(self, server_id: str, uri: str) -> dict:
        peer = self._peer_for(server_id)
        try:
            result = peer.request("resources/read", {"uri": str(uri)[:2000]},
                                  timeout=CALL_TIMEOUT)
        except McpError as failure:
            raise UnavailableError(f"MCP resource read failed: {failure}") from None
        return _bounded(result or {})

    def get_prompt(self, server_id: str, name: str, arguments: dict | None = None) -> dict:
        peer = self._peer_for(server_id)
        try:
            result = peer.request("prompts/get", {
                "name": str(name)[:500], "arguments": dict(arguments or {}),
            }, timeout=CALL_TIMEOUT)
        except McpError as failure:
            raise UnavailableError(f"MCP prompt lookup failed: {failure}") from None
        return _bounded(result or {})

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            peers = [entry.get("peer") for entry in self._clients.values()]
            self._clients.clear()
        for peer in peers:
            if peer is not None:
                try:
                    peer.close()
                except Exception:  # noqa: BLE001 - shutdown must reach every child
                    pass


def _qualified(value: str) -> tuple[str, str]:
    parts = str(value or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "mcp" or not parts[1] or not parts[2]:
        raise BadRequestError("Use an MCP tool id shaped mcp:<server>:<tool>")
    return parts[1], parts[2]


def _tool_result(qualified: str, result) -> dict:
    if not isinstance(result, dict):
        return {"tool": qualified, "content": _bounded(result), "text": str(result)[:MAX_RESULT_CHARS]}
    content = result.get("content")
    texts = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("text"), str):
                texts.append(item["text"])
            elif item.get("type") == "resource" and isinstance(item.get("resource"), dict):
                resource = item["resource"]
                texts.append(str(resource.get("text") or resource.get("uri") or ""))
            elif item.get("type") == "resource_link":
                texts.append(str(item.get("title") or item.get("name")
                                 or item.get("uri") or ""))
    text = "\n".join(texts)[:MAX_RESULT_CHARS]
    output = {
        "tool": qualified,
        "content": _bounded(content if content is not None else result),
        "text": text,
        "is_error": bool(result.get("isError")),
    }
    if "structuredContent" in result:
        output["structured"] = _bounded(result.get("structuredContent"))
    return output


def _schema_params(schema: dict) -> list[dict]:
    """Flatten a JSON-schema object into the IDE's form/description shape."""
    if not isinstance(schema, dict):
        return []
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return []
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    params = []
    for key, value in list(properties.items())[:40]:
        value = value if isinstance(value, dict) else {}
        kind = str(value.get("type") or "text")
        if kind not in {"string", "number", "integer", "boolean", "array", "object"}:
            kind = "string"
        mapping = {"string": "text", "number": "number", "integer": "number",
                   "boolean": "boolean", "array": "json", "object": "json"}
        param = {
            "key": str(key),
            "label": str(value.get("title") or key),
            "type": mapping[kind],
        }
        if value.get("description"):
            param["help"] = str(value["description"])[:500]
        if kind == "string" and isinstance(value.get("enum"), list):
            param["type"] = "select"
            param["options"] = [[str(item), str(item)] for item in value["enum"][:40]]
        if key in required:
            param["required"] = True
        params.append(param)
    return params
