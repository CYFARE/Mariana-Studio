"""Side questions (`/btw`) answered from a frozen agent context snapshot.

A side question is an independent model request that borrows the main
conversation's current system prompt, history and model choice without touching
the run in progress, creating a tool loop, or persisting into the main
transcript.  Snapshots are captured by the IDE/Chat/Swarm loops, kept hot in
memory with a debounced disk flush, and every question is streamed over SSE with
its own cancellation, timeout and persisted history.

Concurrency is bounded twice: one running request per parent session and a
configurable global cap.  Nothing here executes tools or filesystem actions.
"""

from __future__ import annotations

import copy
import json
import re
import secrets
import threading
import time
from pathlib import Path

from ..agents.untrusted import system_tail
from ..workspace import ensure_workspace, read_json, write_json
from .errors import BadRequestError, ConflictError, NotFoundError

PARENT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,119}\Z")
REQUEST_ID = re.compile(r"sq-[a-f0-9]{8,24}\Z")
MAX_SNAPSHOT_CHARS = 400_000
MAX_SNAPSHOT_MESSAGES = 60
MAX_MESSAGE_CHARS = 30_000
MAX_ANSWER_CHARS = 120_000
MAX_HISTORY_REQUESTS = 200
MAX_QUESTION_CHARS = 4_000
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_CONCURRENT = 4
DEFAULT_MAX_HISTORY = 40

SIDE_INSTRUCTIONS = (
    "You are answering a side question about the conversation above. Use the context "
    "already supplied and answer directly in plain text. Do not call tools, do not emit "
    "JSON action objects, do not modify files or settings, and do not continue the main "
    "task. If the context does not contain the answer, say so and explain what would be "
    "needed."
)


def _clean_identifier(value, pattern, what: str) -> str:
    text = str(value or "").strip()
    if not text or not pattern.fullmatch(text):
        raise BadRequestError(f"A valid {what} is required")
    return text


def _bound_value(value, *, depth: int = 3, string_limit: int = MAX_MESSAGE_CHARS):
    if depth < 0:
        return "[bounded]"
    if isinstance(value, str):
        if len(value) <= string_limit:
            return value
        return value[:string_limit] + "\n… (truncated)"
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, dict):
        result = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 48:
                break
            result[str(key)[:100]] = _bound_value(
                item, depth=depth - 1, string_limit=string_limit)
        return result
    if isinstance(value, (list, tuple)):
        items = list(value)[:80]
        result = [_bound_value(item, depth=depth - 1, string_limit=string_limit)
                  for item in items]
        if len(value) > 80:
            result.append("… (more)")
        return result
    return str(value)[:string_limit]


def clean_snapshot(value) -> dict:
    """Bound one snapshot payload so a long session cannot bloat the store."""
    source = value if isinstance(value, dict) else {}
    messages = source.get("messages") if isinstance(source.get("messages"), list) else []
    selected = []
    total = 0
    # Keep the newest turns when a long conversation exceeds the snapshot cap.
    for item in reversed(messages[-MAX_SNAPSHOT_MESSAGES:]):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        if role not in {"user", "assistant", "system"}:
            continue
        content = _bound_value(item.get("content"), depth=3,
                               string_limit=MAX_MESSAGE_CHARS)
        if not content and content != "":
            continue
        entry = {"role": role, "content": content}
        text_size = len(json.dumps(entry, ensure_ascii=False, default=str))
        if total + text_size > MAX_SNAPSHOT_CHARS:
            break
        total += text_size
        selected.append(entry)
    cleaned_messages = list(reversed(selected))
    system_prompt = str(source.get("system_prompt") or "")[:MAX_MESSAGE_CHARS * 2]
    tools = source.get("tools") if isinstance(source.get("tools"), list) else []
    options = source.get("options") if isinstance(source.get("options"), dict) else {}
    allowed_options = ("temperature", "top_p", "top_k", "max_tokens", "device",
                       "reasoning_effort", "effort", "fast", "speed", "prompt_format",
                       "thinking", "seed", "stop")
    clean_options = {key: _bound_value(options[key], depth=1, string_limit=1000)
                     for key in allowed_options if key in options}
    return {
        "model": str(source.get("model") or "")[:200],
        "model_name": str(source.get("model_name") or "")[:200],
        "system_prompt": system_prompt,
        "messages": cleaned_messages,
        "tools": [str(item if isinstance(item, str)
                      else (item.get("id") or item.get("name") or ""))[:120]
                  for item in tools[:80] if item],
        "options": clean_options,
        "context_window": int(source.get("context_window") or 0) or 0,
        "captured_at": float(source.get("captured_at") or time.time()),
    }


def snapshot_info(snapshot: dict | None) -> dict:
    if not isinstance(snapshot, dict) or not snapshot:
        return {"available": False}
    return {
        "available": True,
        "model": str(snapshot.get("model") or ""),
        "model_name": str(snapshot.get("model_name") or ""),
        "messages": len(snapshot.get("messages") or []),
        "tools": len(snapshot.get("tools") or []),
        "context_window": int(snapshot.get("context_window") or 0),
        "captured_at": float(snapshot.get("captured_at") or 0.0),
    }


class _SideRequest:
    """Live, thread-safe state for one streaming side question."""

    def __init__(self, request_id: str, parent_id: str, question: str, model: str,
                 client_request_id: str = ""):
        self.id = request_id
        self.parent_id = parent_id
        self.question = question
        self.model = model
        self.client_request_id = client_request_id
        self.status = "running"
        self.answer = ""
        self.reasoning = ""
        self.error = ""
        self.usage: dict = {}
        self.finish_reason = ""
        self.created = time.time()
        self.ended: float | None = None
        self.cancelled = threading.Event()
        self.condition = threading.Condition()
        self.seq = 0
        self.cleared = False
        self.timed_out = False
        self.thread: threading.Thread | None = None

    def update(self, **fields) -> None:
        with self.condition:
            for key, value in fields.items():
                if key == "answer" and isinstance(value, str):
                    value = value[:MAX_ANSWER_CHARS]
                elif key == "reasoning" and isinstance(value, str):
                    value = value[:MAX_ANSWER_CHARS]
                setattr(self, key, value)
            self.seq += 1
            self.condition.notify_all()

    def snapshot(self) -> dict:
        with self.condition:
            ended = self.ended or time.time()
            return {
                "id": self.id, "parent_id": self.parent_id,
                "question": self.question, "status": self.status,
                "answer": self.answer, "reasoning": self.reasoning,
                "error": self.error, "model": self.model,
                "client_request_id": self.client_request_id,
                "usage": dict(self.usage), "finish_reason": self.finish_reason,
                "seq": self.seq, "created": self.created, "ended": self.ended,
                "elapsed": max(0.0, ended - self.created),
            }

    def wait(self, since: int, timeout: float = 1.0) -> tuple[dict, bool]:
        with self.condition:
            if self.seq <= since and self.status == "running":
                self.condition.wait(timeout)
            snapshot = {
                "id": self.id, "parent_id": self.parent_id,
                "question": self.question, "status": self.status,
                "answer": self.answer, "reasoning": self.reasoning,
                "error": self.error, "model": self.model,
                "client_request_id": self.client_request_id,
                "usage": dict(self.usage), "finish_reason": self.finish_reason,
                "seq": self.seq, "created": self.created, "ended": self.ended,
                "elapsed": max(0.0, (self.ended or time.time()) - self.created),
            }
            return snapshot, self.status != "running"


class SideQuestionService:
    """Frozen snapshots, bounded side-answer streams and persisted history."""

    def __init__(self, root: Path, gateway, settings=None):
        self.root = Path(root).resolve()
        self.gateway = gateway
        self.workspace = ensure_workspace(self.root)
        self.directory = self.workspace / "side-questions"
        self.directory.mkdir(parents=True, exist_ok=True)
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._lock = threading.RLock()
        self._parents: dict[str, dict] = {}
        self._live: dict[str, _SideRequest] = {}
        self._dirty: set[str] = set()
        self._closed = False
        self._flush_event = threading.Event()
        self._flush_thread = threading.Thread(
            target=self._flush_loop, name="side-question-flush", daemon=True)
        self._flush_thread.start()

    def _config(self) -> dict:
        try:
            value = self._settings().get("side_questions")
        except Exception:  # noqa: BLE001
            value = None
        value = value if isinstance(value, dict) else {}
        return {
            "enabled": value.get("enabled", True) is not False,
            "max_concurrent": max(1, min(32, int(value.get("max_concurrent") or
                                                 DEFAULT_MAX_CONCURRENT))),
            "timeout_seconds": max(10.0, min(600.0, float(value.get("timeout_seconds") or
                                                          DEFAULT_TIMEOUT))),
            "max_history": max(4, min(200, int(value.get("max_history") or
                                                DEFAULT_MAX_HISTORY))),
            "max_question_chars": max(100, min(MAX_QUESTION_CHARS, int(
                value.get("max_question_chars") or MAX_QUESTION_CHARS))),
        }

    def _parent_file(self, parent_id: str) -> Path:
        return self.directory / f"{parent_id}.json"

    def _load_parent(self, parent_id: str) -> dict:
        with self._lock:
            cached = self._parents.get(parent_id)
            if cached is not None:
                return cached
        stored = read_json(self._parent_file(parent_id), {})
        if not isinstance(stored, dict):
            stored = {}
        requests = stored.get("requests")
        cleaned = []
        now = time.time()
        if isinstance(requests, list):
            for item in requests[-MAX_HISTORY_REQUESTS:]:
                if not isinstance(item, dict) or not REQUEST_ID.fullmatch(
                        str(item.get("id") or "")):
                    continue
                entry = dict(item)
                if entry.get("status") == "running":
                    entry["status"] = "interrupted"
                    entry["ended"] = entry.get("ended") or now
                    entry["error"] = entry.get("error") or "Interrupted by a Studio restart"
                cleaned.append(entry)
        state = {
            "version": 1,
            "parent_id": parent_id,
            "snapshot": stored.get("snapshot") if isinstance(stored.get("snapshot"), dict)
            else {},
            "requests": cleaned,
        }
        with self._lock:
            created = self._parents.setdefault(parent_id, state)
            self._evict_clean_parents_locked(keep=parent_id)
            return created

    def _flush_parent(self, parent_id: str) -> None:
        with self._lock:
            state = self._parents.get(parent_id)
            if state is None:
                return
            copy_state = copy.deepcopy(state)
        try:
            write_json(self._parent_file(parent_id), copy_state, mode=0o600)
        except OSError:
            pass

    def _mark_dirty(self, parent_id: str) -> None:
        with self._lock:
            self._dirty.add(parent_id)
        self._flush_event.set()

    def _flush_loop(self) -> None:
        while True:
            self._flush_event.wait(timeout=0.5)
            self._flush_event.clear()
            if self._closed:
                return
            with self._lock:
                pending = sorted(self._dirty)
                self._dirty.clear()
            for parent_id in pending:
                self._flush_parent(parent_id)
            time.sleep(0.05)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            live = list(self._live.values())
            pending = set(self._dirty)
        for request in live:
            request.cancelled.set()
        for request in live:
            if request.thread is not None and request.thread.is_alive():
                request.thread.join(timeout=1.0)
        self._flush_event.set()
        with self._lock:
            pending.update(self._parents.keys())
        for parent_id in pending:
            self._flush_parent(parent_id)
        self._flush_thread.join(timeout=1.0)

    # -- snapshots --------------------------------------------------------
    def capture(self, parent_id: str, snapshot: dict) -> dict:
        """Remember the newest context snapshot for one parent session."""
        parent_id = _clean_identifier(parent_id, PARENT, "side-question parent id")
        cleaned = clean_snapshot(snapshot)
        cleaned["captured_at"] = time.time()
        with self._lock:
            state = self._parents.get(parent_id)
            if state is None:
                state = {"version": 1, "parent_id": parent_id, "snapshot": {},
                         "requests": []}
                self._parents[parent_id] = state
            state["snapshot"] = cleaned
            self._evict_clean_parents_locked(keep=parent_id)
        self._mark_dirty(parent_id)
        return snapshot_info(cleaned)

    def _evict_clean_parents_locked(self, *, keep: str = "") -> None:
        """Bound the parent cache without dropping live or unsaved state."""
        if len(self._parents) <= 128:
            return
        live_parents = {request.parent_id for request in self._live.values()}
        candidates = [key for key in self._parents
                      if key != keep and key not in self._dirty
                      and key not in live_parents
                      and self._parent_file(key).is_file()]
        for key in candidates:
            if len(self._parents) <= 128:
                break
            self._parents.pop(key, None)

    def snapshot_info(self, parent_id: str) -> dict:
        parent_id = _clean_identifier(parent_id, PARENT, "side-question parent id")
        state = self._load_parent(parent_id)
        return {"parent_id": parent_id, **snapshot_info(state.get("snapshot"))}

    # -- question lifecycle ----------------------------------------------
    def ask(self, parent_id: str, question: str, client_request_id: str = "") -> dict:
        """Start one side question; returns its live record immediately."""
        config = self._config()
        if not config["enabled"]:
            raise ConflictError("Side questions are disabled in Settings")
        parent_id = _clean_identifier(parent_id, PARENT, "side-question parent id")
        text_value = " ".join(str(question or "").split())[:config["max_question_chars"]]
        if not text_value:
            raise BadRequestError("Enter a question for the side question")
        client_id = str(client_request_id or "").strip()[:80]
        state = self._load_parent(parent_id)
        with self._lock:
            if not state.get("snapshot"):
                raise ConflictError(
                    "No context snapshot exists for this conversation; run the main agent "
                    "once first, then ask a side question")
            for existing in state.get("requests") or []:
                if client_id and existing.get("client_request_id") == client_id:
                    if existing.get("question") == text_value:
                        live = self._live.get(existing.get("id"))
                        return live.snapshot() if live is not None else dict(existing)
                    raise ConflictError(
                        "That client_request_id was already used for a different question")
            if any(request.parent_id == parent_id and request.status == "running"
                   for request in self._live.values()):
                raise ConflictError(
                    "A side question is already running for this conversation; wait for it "
                    "or stop it first")
            if sum(1 for request in self._live.values()
                   if request.status == "running") >= config["max_concurrent"]:
                raise ConflictError(
                    f"At most {config['max_concurrent']} side questions run at once; wait "
                    "for one to finish")
            model = str(state["snapshot"].get("model") or "")
            if not model:
                raise ConflictError(
                    "The context snapshot has no model; run the main agent once first")
            request_id = f"sq-{secrets.token_hex(8)}"
            request = _SideRequest(request_id, parent_id, text_value, model, client_id)
            self._live[request_id] = request
            initial = request.snapshot()
            state.setdefault("requests", []).append(initial)
            if len(state["requests"]) > MAX_HISTORY_REQUESTS:
                del state["requests"][:len(state["requests"]) - MAX_HISTORY_REQUESTS]
            self._dirty.add(parent_id)
        self._flush_event.set()
        request.thread = threading.Thread(
            target=self._run_request, args=(request, config),
            name=f"side-question-{request_id}", daemon=True)
        request.thread.start()
        return dict(initial)

    def _build_messages(self, snapshot: dict, history: list[dict], question: str,
                        max_history: int) -> tuple[str, list[dict]]:
        system = str(snapshot.get("system_prompt") or "")
        system += "\n\n" + SIDE_INSTRUCTIONS
        system = system_tail(system)
        # The snapshot header is not sent as a message role; build the history
        # from the frozen turn window plus recent side Q&A pairs.
        base = []
        budget = max(20_000, min(180_000, int(snapshot.get("context_window") or 0) * 3))
        used = len(system)
        source_messages = list(snapshot.get("messages") or [])
        kept_base = []
        for item in reversed(source_messages):
            if item.get("role") == "system":
                continue
            content = item.get("content")
            size = len(json.dumps({"role": item.get("role"), "content": content},
                                  ensure_ascii=False, default=str))
            if used + size > budget and kept_base:
                break
            kept_base.append(item)
            used += size
        kept_base.reverse()
        if kept_base:
            base.extend(copy.deepcopy(kept_base))
        pairs = list(history)[-max_history:]
        side_messages = []
        for item in pairs:
            if item.get("status") != "completed":
                continue
            question_text = str(item.get("question") or "")[:4_000]
            answer_text = str(item.get("answer") or "")[:MAX_ANSWER_CHARS]
            if not question_text or not answer_text:
                continue
            side_messages.append({"role": "user", "content": question_text})
            side_messages.append({"role": "assistant", "content": answer_text})
        # Keep the newest side exchanges that fit the remaining budget.
        selected = []
        for index in range(len(side_messages) - 2, -1, -2):
            pair = side_messages[index:index + 2]
            size = sum(len(json.dumps(item, ensure_ascii=False)) for item in pair)
            if used + size > budget + 40_000:
                break
            selected = pair + selected
            used += size
        if source_messages and len(kept_base) < len([item for item in source_messages
                                                     if item.get("role") != "system"]):
            base.insert(0, {"role": "user", "content": (
                "[Earlier conversation omitted from this side-question snapshot to fit "
                "the context budget.]")})
            if base[0]["role"] == "assistant":
                base.insert(0, {"role": "user", "content": "[Earlier conversation omitted]"})
        messages = base + selected + [{"role": "user", "content": (
            "Side question (answer in plain text, do not use tools):\n" + question)}]
        return system, messages

    def _run_request(self, request: _SideRequest, config: dict) -> None:
        state = self._load_parent(request.parent_id)
        with self._lock:
            snapshot = copy.deepcopy(state.get("snapshot") or {})
            history = [item for item in state.get("requests") or []
                       if item.get("id") != request.id]
        timeout = config["timeout_seconds"]
        timer = threading.Timer(timeout, self._timeout_request, args=(request,))
        timer.daemon = True
        timer.start()
        parts: list[str] = []
        thoughts: list[str] = []
        final: dict = {}
        persisted_at = time.monotonic()
        try:
            if not snapshot:
                raise ConflictError("The context snapshot disappeared")
            system, messages = self._build_messages(
                snapshot, history, request.question, config["max_history"])
            gateway_config = {
                "model": snapshot.get("model") or request.model,
                "messages": messages,
                "system_prompt": system,
                "temperature": 0.2,
                "max_tokens": 1024,
            }
            for key in ("temperature", "top_p", "top_k", "max_tokens", "device",
                        "reasoning_effort", "effort", "fast", "speed", "thinking", "seed"):
                if key in (snapshot.get("options") or {}):
                    gateway_config[key] = snapshot["options"][key]
            # Plain text answers are more useful than a tool JSON envelope.
            gateway_config.pop("tools", None)
            stream = self.gateway.stream(gateway_config, request.cancelled)
            try:
                for event in stream:
                    if request.cancelled.is_set():
                        break
                    kind = event.get("type")
                    if kind == "delta" and event.get("text"):
                        parts.append(str(event["text"]))
                        request.update(answer="".join(parts))
                    elif kind == "reasoning" and event.get("text"):
                        thoughts.append(str(event["text"]))
                        request.update(reasoning="".join(thoughts))
                    elif kind == "done":
                        final = event
                    if time.monotonic() - persisted_at >= 0.5:
                        persisted_at = time.monotonic()
                        self._persist_live(request)
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()
            if request.timed_out:
                status = "failed"
            elif request.cancelled.is_set() and not final:
                status = "cancelled"
            else:
                answer = str(final.get("reply") or "".join(parts)).strip()
                if final.get("error"):
                    raise RuntimeError(str(final["error"]))
                request.update(
                    answer=answer, status="completed", ended=time.time(),
                    usage=dict(final.get("usage") or {}),
                    finish_reason=str(final.get("finish_reason") or "stop"),
                    model=str(final.get("model_name") or snapshot.get("model_name") or
                              request.model),
                )
                status = "completed"
            if status == "cancelled":
                request.update(status="cancelled", ended=time.time(),
                               answer="".join(parts)[:MAX_ANSWER_CHARS])
            elif status == "failed" and request.timed_out:
                request.update(status="failed", ended=request.ended or time.time(),
                               answer="".join(parts)[:MAX_ANSWER_CHARS])
        except Exception as failure:  # noqa: BLE001 - side failures stay in their panel
            if request.timed_out:
                status = "failed"
                error = request.error or "The side question timed out"
            else:
                status = "cancelled" if request.cancelled.is_set() else "failed"
                error = str(failure)[:2_000] or type(failure).__name__
            request.update(status=status, ended=time.time(), error=error,
                           answer="".join(parts)[:MAX_ANSWER_CHARS])
        finally:
            timer.cancel()
            self._persist_live(request)
            with self._lock:
                self._live.pop(request.id, None)

    @staticmethod
    def _timeout_request(request: _SideRequest) -> None:
        with request.condition:
            if request.status != "running":
                return
            request.timed_out = True
            request.status = "failed"
            request.ended = time.time()
            request.error = "The side question timed out"
            request.seq += 1
            request.condition.notify_all()
        request.cancelled.set()

    def _persist_live(self, request: _SideRequest) -> None:
        snapshot = request.snapshot()
        with self._lock:
            if request.cleared:
                return
            state = self._parents.get(request.parent_id)
            if state is None:
                return
            requests = state.setdefault("requests", [])
            for index in range(len(requests) - 1, -1, -1):
                if requests[index].get("id") == request.id:
                    requests[index] = snapshot
                    break
            else:
                requests.append(snapshot)
            self._dirty.add(request.parent_id)
        self._flush_event.set()

    def read(self, request_id: str) -> dict:
        """Return one live or stored side-question record by id."""
        request_id = _clean_identifier(request_id, REQUEST_ID, "side-question id")
        with self._lock:
            live = self._live.get(request_id)
        if live is not None:
            return {"request": live.snapshot()}
        parent_id, stored = self._find_stored_request(request_id)
        if stored is None:
            raise NotFoundError("That side question was not found")
        return {"request": stored, "parent_id": parent_id}

    def cancel(self, request_id: str) -> dict:
        request_id = _clean_identifier(request_id, REQUEST_ID, "side-question id")
        with self._lock:
            request = self._live.get(request_id)
        if request is not None:
            request.cancelled.set()
            request.update(status="cancelled", ended=time.time())
            self._persist_live(request)
            return request.snapshot()
        parent_id, stored = self._find_stored_request(request_id)
        if stored is None:
            raise NotFoundError("That side question was not found")
        if stored.get("status") == "running":
            stored = {**stored, "status": "cancelled", "ended": time.time()}
            self._replace_stored(parent_id, stored)
        return stored

    def _find_stored_request(self, request_id: str):
        with self._lock:
            parents = list(self._parents.items())
        for parent_id, state in parents:
            for item in state.get("requests") or []:
                if item.get("id") == request_id:
                    return parent_id, dict(item)
        # Fall back to files for parents not cached yet.
        try:
            files = list(self.directory.glob("*.json"))
        except OSError:
            files = []
        for path in files:
            stored = read_json(path, {})
            if not isinstance(stored, dict):
                continue
            for item in stored.get("requests") or []:
                if isinstance(item, dict) and item.get("id") == request_id:
                    parent_id = str(stored.get("parent_id") or path.stem)
                    self._load_parent(parent_id)
                    return parent_id, dict(item)
        return None, None

    def _replace_stored(self, parent_id: str, record: dict) -> None:
        state = self._load_parent(parent_id)
        with self._lock:
            requests = state.setdefault("requests", [])
            for index, item in enumerate(requests):
                if item.get("id") == record.get("id"):
                    requests[index] = record
                    break
            self._dirty.add(parent_id)
        self._flush_event.set()

    def get(self, parent_id: str, *, limit: int = 20) -> dict:
        parent_id = _clean_identifier(parent_id, PARENT, "side-question parent id")
        state = self._load_parent(parent_id)
        with self._lock:
            snapshot = state.get("snapshot") or {}
            items = list(state.get("requests") or [])[-max(1, min(200, int(limit or 20))):]
            result = []
            for item in reversed(items):
                live = self._live.get(item.get("id"))
                result.append(live.snapshot() if live is not None else dict(item))
        return {"parent_id": parent_id, "snapshot": snapshot_info(snapshot),
                "requests": result, "count": len(state.get("requests") or [])}

    def history(self, parent_id: str, *, limit: int = 20, offset: int = 0) -> dict:
        parent_id = _clean_identifier(parent_id, PARENT, "side-question parent id")
        state = self._load_parent(parent_id)
        with self._lock:
            requests = list(reversed(state.get("requests") or []))
            start = max(0, min(len(requests), int(offset or 0)))
            take = max(1, min(200, int(limit or 20)))
            page = requests[start:start + take]
            return {"items": [dict(item) for item in page], "count": len(requests),
                    "offset": start, "limit": take,
                    "next_offset": start + take if start + take < len(requests) else None}

    def stream(self, request_id: str, since: int = 0):
        """Yield snapshot events until a side question reaches a terminal state."""
        request_id = _clean_identifier(request_id, REQUEST_ID, "side-question id")
        with self._lock:
            request = self._live.get(request_id)
        if request is not None:
            current = int(request.snapshot().get("seq") or 0)
            last = max(0, min(int(since or 0), current))
            while True:
                snapshot, finished = request.wait(last, timeout=1.0)
                seq = int(snapshot.get("seq") or 0)
                if seq > last:
                    last = seq
                    yield {"type": "snapshot", "request": snapshot}
                if finished:
                    yield {"type": "done", "request": snapshot}
                    return
                if seq == last:
                    yield None
        parent_id, stored = self._find_stored_request(request_id)
        if stored is None:
            raise NotFoundError("That side question was not found")
        yield {"type": "snapshot", "request": stored}
        yield {"type": "done", "request": stored}

    def clear(self, parent_id: str) -> dict:
        """Cancel running questions and delete side history, keeping the snapshot."""
        parent_id = _clean_identifier(parent_id, PARENT, "side-question parent id")
        state = self._load_parent(parent_id)
        with self._lock:
            live = [request for request in self._live.values()
                    if request.parent_id == parent_id]
            for request in live:
                request.cleared = True
                request.cancelled.set()
            state["requests"] = []
            self._dirty.add(parent_id)
        for request in live:
            request.update(status="cancelled", ended=time.time(),
                           error="Cleared by the user")
        self._flush_parent(parent_id)
        return {"cleared": True, "parent_id": parent_id}


__all__ = ["SideQuestionService", "clean_snapshot", "snapshot_info"]
