"""Agent Client Protocol (ACP) support.

ACP is the editor-facing JSON-RPC protocol used by external coding agents.  This
module provides both directions:

* :class:`AcpManager` runs configured agent processes, opens a session and
  streams their prompt replies into the IDE.
* :class:`AcpServer` makes Mariana itself an ACP agent over stdin/stdout, so
  another editor can drive the configured Studio model.

Child processes are always launched with an argument vector and their output is
bounded; nothing here invokes a shell.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from .errors import BadRequestError, ConflictError, NotFoundError, UnavailableError
from .mcp import CALL_TIMEOUT, MAX_RESULT_CHARS, McpError, StdioPeer
from .settings import SettingsStore

PROTOCOL_VERSION = 1
CLIENT_NAME = "Mariana Studio"
MAX_TEXT = 60_000


def _text_of(container) -> str:
    """Join the text blocks ACP uses for message content."""
    if isinstance(container, str):
        return container
    if isinstance(container, list):
        parts = []
        for item in container:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), (str, list)):
                    parts.append(_text_of(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    if isinstance(container, dict):
        return _text_of(container.get("content") or container.get("text") or "")
    return ""


def _allow_option(options) -> str:
    """Pick the least-privilege allow option from a permission request."""
    allows = [option for option in options if isinstance(option, dict)
              and str(option.get("kind") or "").startswith("allow")]
    if not allows:
        return ""
    once = [option for option in allows if str(option.get("kind") or "") == "allow_once"]
    chosen = (once or allows)[0]
    return str(chosen.get("optionId") or "")


class AcpManager:
    """Run configured ACP agents and turn their sessions into IDE-reachable text."""

    def __init__(self, root: Path, settings: SettingsStore):
        self.root = Path(root).resolve()
        self.settings = settings
        self._lock = threading.RLock()
        self._agents: dict[str, dict] = {}
        self._closed = False

    # -- configuration ----------------------------------------------------
    def configs(self) -> list[dict]:
        value = self.settings.get().get("acp_agents") or []
        return [dict(item) for item in value if isinstance(item, dict)]

    def config(self, agent_id: str) -> dict:
        for item in self.configs():
            if item.get("id") == agent_id:
                return item
        raise NotFoundError(
            f"ACP agent {agent_id!r} is not configured; add it in Settings → Integrations")

    def _entry(self, agent_id: str, create: bool = False) -> dict:
        with self._lock:
            if create:
                return self._agents.setdefault(agent_id, {
                    "peer": None, "session": "", "started_at": None, "error": "",
                    "updates": deque(maxlen=200), "listener": None,
                })
            return self._agents.get(agent_id) or {}

    def _state(self, agent_id: str) -> dict:
        with self._lock:
            entry = self._agents.get(agent_id) or {}
            peer = entry.get("peer")
            if peer is not None and not peer.alive:
                entry["peer"] = None
                entry["error"] = entry.get("error") or "The ACP agent exited"
                entry["session"] = ""
            return {
                "running": peer is not None and peer.alive,
                "peer": peer,
                "session": entry.get("session") or "",
                "started_at": entry.get("started_at"),
                "error": entry.get("error") or "",
                "updates": list(entry.get("updates") or [])[-20:],
            }

    def list_agents(self) -> list[dict]:
        result = []
        for config in self.configs():
            state = self._state(config["id"])
            peer = state.pop("peer")
            result.append({
                "id": config.get("id"),
                "name": config.get("name") or config.get("id"),
                "command": config.get("command"),
                "args": config.get("args") or [],
                "cwd": config.get("cwd") or "",
                "enabled": bool(config.get("enabled", True)),
                "auto_approve": bool(config.get("auto_approve")),
                **state,
                "stderr": peer.stderr_text if peer is not None else "",
            })
        return result

    # -- lifecycle --------------------------------------------------------
    def start(self, agent_id: str) -> dict:
        config = self.config(agent_id)
        if not config.get("enabled", True):
            raise BadRequestError(
                f"ACP agent {agent_id!r} is disabled; enable it in Settings → Integrations")
        with self._lock:
            if self._closed:
                raise UnavailableError("Studio is shutting down")
            state = self._state(agent_id)
            if state["peer"] is not None:
                return self._public(agent_id)
            entry = self._entry(agent_id, create=True)
            entry["error"] = ""
            auto_approve = bool(config.get("auto_approve"))

            def record(method: str, params: dict) -> None:
                self._record(agent_id, method, params)

            def approve(method: str, params: dict):
                if method != "session/request_permission":
                    raise McpError(f"Unsupported ACP request: {method}", -32601)
                options = params.get("options") if isinstance(params.get("options"), list) else []
                option_id = _allow_option(options)
                if auto_approve and option_id:
                    return {"outcome": {"outcome": "selected", "optionId": option_id}}
                return {"outcome": {"outcome": "cancelled"}}

            try:
                peer = StdioPeer(
                    str(config.get("command") or ""), config.get("args") or [],
                    env=config.get("env") or {}, cwd=config.get("cwd") or None,
                    name=f"acp-{agent_id}", on_notification=record, on_request=approve)
            except Exception as failure:
                entry["error"] = str(failure)
                raise
            entry["peer"] = peer
            entry["started_at"] = time.time()
        try:
            peer.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
                "clientInfo": {"name": CLIENT_NAME, "version": "1.0"},
            }, timeout=20.0)
            cwd = str(config.get("cwd") or self.root)
            session = peer.request("session/new", {"cwd": cwd, "mcpServers": []},
                                   timeout=20.0) or {}
            entry["session"] = str(session.get("sessionId") or session.get("session_id") or "")
            if not entry["session"]:
                raise McpError("The ACP agent did not return a session id")
            return self._public(agent_id)
        except McpError as failure:
            entry["error"] = str(failure)
            entry["peer"] = None
            peer.close()
            raise UnavailableError(
                f"ACP agent {agent_id!r} did not start: {failure}. Check its command in "
                "Settings → Integrations.") from None

    def _public(self, agent_id: str) -> dict:
        for item in self.list_agents():
            if item["id"] == agent_id:
                return item
        raise NotFoundError("ACP agent not found")

    def _record(self, agent_id: str, method: str, params: dict) -> None:
        """Keep the newest updates and feed an in-flight prompt's collector."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is None:
                return
            update = {"method": method, "params": params or {}}
            entry.setdefault("updates", deque(maxlen=200)).append(update)
            listener = entry.get("listener")
        if listener is not None:
            try:
                listener(update)
            except Exception:  # noqa: BLE001 - a collector failure must not kill the reader
                pass

    def stop(self, agent_id: str) -> dict:
        self.config(agent_id)
        with self._lock:
            entry = self._agents.get(agent_id) or {}
            peer = entry.pop("peer", None)
            entry["session"] = ""
            entry["listener"] = None
        if peer is not None:
            peer.close()
        return self._public(agent_id)

    def restart(self, agent_id: str) -> dict:
        self.stop(agent_id)
        return self.start(agent_id)

    def _peer_for(self, agent_id: str) -> tuple[StdioPeer, str]:
        state = self._state(agent_id)
        if state["peer"] is None or not state["session"]:
            self.start(agent_id)
            state = self._state(agent_id)
        peer = state["peer"]
        session = state["session"]
        if peer is None or not session:
            raise UnavailableError(f"ACP agent {agent_id!r} is not running")
        return peer, session

    # -- prompt -----------------------------------------------------------
    def prompt(self, agent_id: str, text: str, timeout: float = CALL_TIMEOUT,
               on_update=None) -> dict:
        """Send one prompt and return the collected reply and session updates."""
        task = str(text or "").strip()
        if not task:
            raise BadRequestError("Give the ACP agent a task")
        if len(task) > MAX_TEXT:
            raise BadRequestError(f"ACP tasks are limited to {MAX_TEXT:,} characters")
        peer, session = self._peer_for(agent_id)
        entry = self._entry(agent_id, create=True)
        collected = {"updates": [], "chunks": []}

        def listener(update: dict) -> None:
            collected["updates"].append(update)
            if update.get("method") != "session/update":
                return
            params = update.get("params") or {}
            payload = params.get("update") if isinstance(params.get("update"), dict) else params
            kind = str((payload or {}).get("sessionUpdate") or "")
            if kind not in {"agent_message_chunk", "agent_thought_chunk",
                            "user_message_chunk"}:
                return
            piece = _text_of((payload or {}).get("content") or "")
            if kind == "agent_message_chunk" and piece:
                collected["chunks"].append(piece)
            if on_update is not None and piece:
                on_update({"kind": kind, "text": piece})

        with self._lock:
            if entry.get("listener") is not None:
                raise ConflictError(
                    f"ACP agent {agent_id!r} already has a prompt running; wait for it "
                    "or cancel it first")
            entry["listener"] = listener
        try:
            result = peer.request("session/prompt", {
                "sessionId": session,
                "prompt": [{"type": "text", "text": task}],
            }, timeout=max(1.0, min(float(timeout), 900.0))) or {}
        except McpError as failure:
            if "did not answer" in str(failure):
                try:
                    peer.notify("session/cancel", {"sessionId": session})
                except McpError:
                    pass
            raise UnavailableError(f"ACP agent {agent_id!r} failed: {failure}") from None
        finally:
            with self._lock:
                if entry.get("listener") is listener:
                    entry["listener"] = None
        updates = collected["updates"]
        chunks = collected["chunks"]
        if not chunks and isinstance(result, dict):
            # Some agents return the whole answer instead of streaming chunks.
            fallback = _text_of(result.get("content") or "")
            if fallback:
                chunks.append(fallback)
        reply = "".join(chunks).strip()
        return {
            "agent": agent_id,
            "session": session,
            "reply": reply[:MAX_RESULT_CHARS],
            "stop_reason": (result.get("stopReason") or result.get("stop_reason")
                            if isinstance(result, dict) else "") or "end_turn",
            "updates": updates[-50:],
            "usage": (result.get("usage") if isinstance(result, dict) else None),
        }

    def cancel(self, agent_id: str) -> dict:
        """Tell an agent to stop the current turn, if it is running."""
        self.config(agent_id)
        state = self._state(agent_id)
        peer = state["peer"]
        session = state["session"]
        if peer is None or not session:
            return {"agent": agent_id, "cancelled": False}
        try:
            peer.notify("session/cancel", {"sessionId": session})
        except McpError:
            return {"agent": agent_id, "cancelled": False}
        return {"agent": agent_id, "cancelled": True}

    def stream(self, agent_id: str, text: str, cancelled: threading.Event):
        """Server-sent-event objects for one prompt: status, deltas, done/error."""
        events: queue.Queue = queue.Queue()

        def on_update(update):
            events.put({"type": "delta", **update})

        def work():
            try:
                result = self.prompt(agent_id, text, on_update=on_update)
                events.put({"type": "done", **result})
            except Exception as failure:  # noqa: BLE001 - report in-band
                events.put({"type": "error", "error": str(failure) or type(failure).__name__})
            finally:
                events.put(None)

        thread = threading.Thread(target=work, name=f"acp-prompt-{agent_id}", daemon=True)
        thread.start()
        try:
            yield {"type": "start", "agent": agent_id}
            while True:
                if cancelled.is_set():
                    self.cancel(agent_id)
                    yield {"type": "cancelled", "agent": agent_id}
                    return
                try:
                    event = events.get(timeout=0.5)
                except queue.Empty:
                    yield None
                    continue
                if event is None:
                    return
                yield event
        finally:
            cancelled.set()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            peers = [entry.get("peer") for entry in self._agents.values()]
            self._agents.clear()
        for peer in peers:
            if peer is not None:
                try:
                    peer.close()
                except Exception:  # noqa: BLE001 - shutdown must reach every child
                    pass


AGENT_GUIDANCE = (
    "You are Mariana Studio's ACP agent. Work directly on the project in the current "
    "working directory. Answer with focused, actionable prose; the editor shows your "
    "reply as it streams. Respect the project's engineering standard and never invent "
    "commands or files."
)


class AcpServer:
    """Minimal, safe ACP agent endpoint over a pair of text streams.

    The server speaks the editor-side methods (``initialize``, ``session/new``,
    ``session/prompt``, ``session/cancel``) and streams ``session/update``
    notifications.  It is deliberately small: one session per id, one prompt at a
    time, no shell and no implicit filesystem access.
    """

    def __init__(self, gateway, root: Path, skills=None, model: str = ""):
        self.gateway = gateway
        self.root = Path(root).resolve()
        self.skills = skills
        self.model = str(model or "").strip()
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._sessions: dict[str, dict] = {}
        self._threads: set[threading.Thread] = set()
        self._stdout = None

    def _system(self, cwd=None) -> str:
        sections = [AGENT_GUIDANCE, f"Project root: {self.root}"]
        if cwd is not None and Path(cwd) != self.root:
            sections.append(f"Working directory: {cwd}")
        if self.skills is not None:
            try:
                prompt = self.skills.prompt()
                if prompt:
                    sections.append(prompt)
            except Exception:  # noqa: BLE001 - skills are optional context
                pass
        return "\n\n".join(sections)

    def handle(self, message: dict):
        """Handle one JSON-RPC object; return a response object or ``None``."""
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid request")
        method = str(message.get("method") or "")
        request_id = message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if request_id is None:
            if method == "session/cancel":
                with self._lock:
                    session = self._sessions.get(str(params.get("sessionId") or ""))
                if session:
                    session["cancel"].set()
            return None
        try:
            if method == "initialize":
                return _result(request_id, {
                    "protocolVersion": PROTOCOL_VERSION,
                    "agentCapabilities": {
                        "promptCapabilities": {"image": False, "audio": False,
                                               "embeddedContext": False},
                    },
                    "authMethods": [],
                    "agentInfo": {"name": CLIENT_NAME, "version": "1.0"},
                })
            if method == "session/new":
                session_id = uuid.uuid4().hex
                cwd = Path(str(params.get("cwd") or self.root)).expanduser()
                with self._lock:
                    if len(self._sessions) >= 100:
                        oldest = min(self._sessions, key=lambda key: self._sessions[key]["created"])
                        self._sessions.pop(oldest, None)
                    self._sessions[session_id] = {
                        "cwd": cwd if cwd.is_dir() else self.root,
                        "messages": [], "cancel": threading.Event(), "created": time.time(),
                        "busy": False,
                    }
                return _result(request_id, {"sessionId": session_id})
            if method == "session/prompt":
                session_id = str(params.get("sessionId") or "")
                with self._lock:
                    session = self._sessions.get(session_id)
                if session is None:
                    return _error(request_id, -32602, "Unknown session; create one first")
                prompt = _text_of(params.get("prompt") or "")
                if not prompt.strip():
                    return _error(request_id, -32602, "The prompt is empty")
                if len(prompt) > MAX_TEXT:
                    return _error(request_id, -32602,
                                  f"Prompts are limited to {MAX_TEXT:,} characters")
                claim, denial = self._claim_prompt(session_id)
                if denial:
                    return _error(request_id, -32602, denial)
                try:
                    reply = self._run_prompt(session_id, claim, prompt)
                finally:
                    self._release_prompt(claim)
                return _result(request_id, {"stopReason": "cancelled" if session["cancel"].is_set()
                                            else "end_turn", "content": reply})
            return _error(request_id, -32601, f"Unknown method: {method}")
        except Exception as failure:  # noqa: BLE001 - JSON-RPC must answer, not crash
            return _error(request_id, -32603, str(failure) or type(failure).__name__)

    def _claim_prompt(self, session_id: str) -> tuple[dict | None, str]:
        """Reserve one session for a prompt and clear its previous cancel flag."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None, "Unknown session; create one first"
            if session.get("busy"):
                return session, "This session already has a prompt running"
            session["busy"] = True
            session["cancel"].clear()
            return session, ""

    def _release_prompt(self, session: dict) -> None:
        with self._lock:
            session["busy"] = False

    def _write(self, response) -> None:
        if response is None or self._stdout is None:
            return
        text = json.dumps(response, ensure_ascii=False) + "\n"
        with self._write_lock:
            try:
                self._stdout.write(text)
                self._stdout.flush()
            except (OSError, ValueError):
                pass

    def _notify(self, session_id: str, kind: str, text: str) -> None:
        if self._stdout is None or not text:
            return
        self._write({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {"sessionUpdate": kind,
                           "content": {"type": "text", "text": text}},
            },
        })

    def _run_prompt(self, session_id: str, session: dict, prompt: str) -> str:
        messages = session["messages"]
        messages.append({"role": "user", "content": prompt})
        config = {
            "messages": [{"role": "system", "content": self._system(session.get("cwd"))},
                         *messages[-20:]],
            "max_tokens": 2048,
        }
        if self.model:
            config["model"] = self.model
        text = ""
        reasoning_seen = False
        try:
            stream = getattr(self.gateway, "stream", None)
            if callable(stream):
                for event in stream(config, session["cancel"]):
                    if session["cancel"].is_set():
                        break
                    if not isinstance(event, dict):
                        continue
                    if event.get("type") == "reasoning" and event.get("text"):
                        reasoning_seen = True
                        self._notify(session_id, "agent_thought_chunk", str(event["text"]))
                    elif event.get("type") == "delta" and event.get("text"):
                        text += str(event["text"])
                        self._notify(session_id, "agent_message_chunk", str(event["text"]))
                    elif event.get("type") == "done":
                        if not reasoning_seen and event.get("reasoning"):
                            reasoning_seen = True
                            self._notify(session_id, "agent_thought_chunk",
                                         str(event["reasoning"]))
                        if not text:
                            text = str(event.get("reply") or "")
                            self._notify(session_id, "agent_message_chunk", text)
            else:
                result = self.gateway.chat(config)
                text = str((result or {}).get("reply") or "")
                self._notify(session_id, "agent_message_chunk", text)
        except Exception as failure:  # noqa: BLE001 - report the provider failure in-band
            text = text or f"The model could not answer: {failure}"
            self._notify(session_id, "agent_message_chunk", text)
        messages.append({"role": "assistant", "content": text})
        session["messages"] = messages[-40:]
        return text

    def _start_prompt(self, message: dict) -> None:
        """Run a prompt in a worker so ``session/cancel`` can still be read."""
        request_id = message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        session_id = str(params.get("sessionId") or "")
        prompt = _text_of(params.get("prompt") or "")
        if not prompt.strip():
            self._write(_error(request_id, -32602, "The prompt is empty"))
            return
        if len(prompt) > MAX_TEXT:
            self._write(_error(request_id, -32602,
                               f"Prompts are limited to {MAX_TEXT:,} characters"))
            return
        session, denial = self._claim_prompt(session_id)
        if denial:
            self._write(_error(request_id, -32602, denial))
            return

        def work() -> None:
            try:
                reply = self._run_prompt(session_id, session, prompt)
                response = _result(request_id, {
                    "stopReason": "cancelled" if session["cancel"].is_set()
                    else "end_turn",
                    "content": reply,
                })
            except Exception as failure:  # noqa: BLE001 - JSON-RPC must answer
                response = _error(request_id, -32603,
                                  str(failure) or type(failure).__name__)
            finally:
                self._release_prompt(session)
                with self._lock:
                    self._threads.discard(threading.current_thread())
            self._write(response)

        thread = threading.Thread(target=work, name="acp-prompt", daemon=True)
        with self._lock:
            self._threads.add(thread)
        thread.start()

    def serve(self, stdin, stdout) -> None:
        """Read newline-delimited JSON until EOF; write one response per request."""
        self._stdout = stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self._write(_error(None, -32700, "Invalid JSON"))
                continue
            if (isinstance(message, dict) and message.get("method") == "session/prompt"
                    and message.get("id") is not None):
                self._start_prompt(message)
                continue
            self._write(self.handle(message))
        # The editor closed stdin: stop any in-flight generation cleanly.
        with self._lock:
            sessions = list(self._sessions.values())
            threads = list(self._threads)
        for session in sessions:
            session["cancel"].set()
        for thread in threads:
            thread.join(timeout=3.0)


def _result(request_id, value):
    return {"jsonrpc": "2.0", "id": request_id, "result": value}


def _error(request_id, code: int, message: str):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": code, "message": str(message)[:1000]}}
