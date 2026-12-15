"""Chat's Solo mode: one model that can use the conversation's tools.

A solo turn is a short agent loop rather than a raw completion.  The model
either answers directly or asks for one tool, Chat runs it in the conversation
workspace and returns the observation, and the next model call writes the
answer.  Every call is reported as a ``tool_start``/``tool_end`` pair so the
reply card can show what was read or changed, and the stream ends with the same
``done`` event plain Chat already understands.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import (
    FIRST_COMPLETED, ThreadPoolExecutor, TimeoutError as FutureTimeout, wait,
)
from dataclasses import dataclass, field
from pathlib import Path

from ..agents.permissions import normalize_policy
from ..agents.runtime import EMPTY_REPLIES, normalize_plan, parse_model_action
from ..agents.toolcalls import LENGTH_FINISH_REASONS, strip_reasoning_markup, usable_text
from ..agents.tools import (
    TOOL_ATTEMPTS, WRITE_ABILITY_TYPES, json_safe, missing_required_arguments,
    missing_required_message, normalise_tool_arguments, resolve_tool_id,
    retryable_tool_failure, tool_failure_hint,
)
from .chat_tools import (
    MAX_SYSTEM_CHARS,
    chat_messages,
    event_value,
    os_access_enabled,
    resolve_tool_access,
    tool_catalogue,
    tool_executor,
    tool_guidance,
    workspace_map,
)
from .errors import BadRequestError, UpstreamError
from .validation import number, text

DEFAULT_MAX_STEPS = 8
MAX_STEPS = 24
MAX_ACTION_REPAIRS = 2
DEFAULT_MAX_SECONDS = 180.0
MAX_SOLO_SECONDS = 1_800.0
OBSERVATION_CHARS = 6_000
MAX_SIGNATURE_INPUT = 4_000
MAX_ACTIVITY_CALLS = 32
MAX_SOLO_SYSTEM_CHARS = 16_000
MAX_OBSERVATION_TOTAL_CHARS = 18_000
PARALLEL_TOOLS = frozenset({
    "file.read", "file.inspect", "file.list", "file.tree", "file.search",
    "code.outline", "code.diagnostics", "csv.read", "image.inspect", "env.inspect",
    "web.search", "http.fetch", "news.headlines", "browser.fetch",
})
MAX_PARALLEL_TOOLS = 8
MAX_REPLY_CHARS = 400_000
CACHEABLE_TOOLS = frozenset({
    "file.read", "file.inspect", "file.list", "file.tree", "file.search",
    "code.outline", "code.diagnostics", "csv.read", "image.inspect", "env.inspect",
})
MAX_CACHE_ENTRIES = 128
MAX_CACHE_RESULT = 256_000
CHAT_WRITE_TOOLS = frozenset({"file.write", "file.edit", "file.delete"})
PASSTHROUGH = (
    "checkpoint", "temperature", "top_p", "top_k", "max_tokens", "device",
    "prompt_format", "n_ctx", "seed", "stop", "effort", "show_reasoning",
    "guidance", "guidance_mode", "early_exit", "refine_steps",
    "refine_threshold", "candidates",
)


@dataclass
class ChatSoloRequest:
    """A validated Solo request, ready for the tool loop."""

    model: str
    model_name: str
    kind_label: str
    model_path: str
    messages: list[dict]
    system_prompt: str
    system: str
    tools: list[dict]
    workspace: Path | None
    os_access: bool
    max_steps: int
    max_seconds: float
    options: dict = field(default_factory=dict)
    permissions: dict = field(default_factory=dict)
    skills: str = ""


class ChatSolo:
    """Validate and run Chat's single-model tool loop."""

    def __init__(self, root: Path, gateway, settings=None, skills=None):
        self.root = Path(root).resolve()
        self.gateway = gateway
        self.skills = skills
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._lock = threading.Lock()
        self._cancellations: set[threading.Event] = set()

    @property
    def os_access(self) -> bool:
        """Server-wide opt-in for shell commands and local-network fetches."""
        return os_access_enabled(self._settings)

    # -- validation ------------------------------------------------------
    def prepare(self, config: dict) -> ChatSoloRequest:
        """Return a normalised request or raise a boundary error."""
        if not isinstance(config, dict):
            raise BadRequestError("A chat request must be a JSON object with a model and messages")
        messages = chat_messages(
            config, purpose="Chat",
            last_error="The last message must be from you before Chat can answer")
        model = text(config, "model", "", 200)
        if not model:
            raise BadRequestError("Choose a model before using chat tools")
        entry, _ = self.gateway.prepare({"model": model, "messages": messages})
        try:
            loaded_skills = self.skills.index() if self.skills is not None else ""
        except Exception:  # noqa: BLE001 - a broken skill must not block chat
            loaded_skills = ""
        access = resolve_tool_access(config, self.root, os_access=self.os_access,
                                     skills=bool(loaded_skills))
        try:
            settings = self._settings()
        except Exception:  # noqa: BLE001 - a settings failure keeps the safe default
            settings = {}
        permissions = normalize_policy(
            settings.get("tool_permissions") if isinstance(settings, dict) else None)
        system_prompt = text(config, "system_prompt", "", MAX_SYSTEM_CHARS)
        system = _instructions(system_prompt, access)
        return ChatSoloRequest(
            model=str(entry.get("id") or model),
            model_name=str(entry.get("name") or model),
            kind_label=str(entry.get("kind_label") or entry.get("kind") or "Chat"),
            model_path=str(entry.get("path") or entry.get("name") or model),
            messages=messages,
            system_prompt=system_prompt,
            system=system,
            tools=access.tools,
            workspace=access.workspace,
            os_access=access.os_access,
            max_steps=number(config, "max_steps", DEFAULT_MAX_STEPS, 1, MAX_STEPS),
            max_seconds=number(config, "max_seconds", DEFAULT_MAX_SECONDS, 10.0,
                               MAX_SOLO_SECONDS, float),
            options={key: value for key, value in config.items()
                     if key in PASSTHROUGH},
            permissions=permissions,
            skills=loaded_skills,
        )

    # -- streaming -------------------------------------------------------
    def stream(self, config: dict | ChatSoloRequest,
               cancelled: threading.Event | None = None):
        """Yield tool and answer events; the last event is ``done`` or ``error``."""
        request = config if isinstance(config, ChatSoloRequest) else self.prepare(config)
        cancelled = cancelled or threading.Event()
        with self._lock:
            self._cancellations.add(cancelled)
        try:
            yield from self._stream(request, cancelled)
        finally:
            with self._lock:
                self._cancellations.discard(cancelled)

    def close(self) -> None:
        """Stop every running Solo loop; called from ``Studio.close()``."""
        with self._lock:
            events = list(self._cancellations)
            self._cancellations.clear()
        for event in events:
            event.set()

    def _stream(self, request: ChatSoloRequest, cancelled: threading.Event):
        if not request.tools:
            yield from self.gateway.stream(request.options | {
                "model": request.model,
                "messages": request.messages,
                "system_prompt": (request.system_prompt
                                  + ("\n\n" + request.skills if request.skills else "")),
            }, cancelled)
            return
        started = time.monotonic()
        yield event_value({
            "type": "start", "model_id": request.model, "model": request.model_path,
            "name": request.model_name, "kind": request.kind_label,
        })
        history = []
        history.extend({"role": message["role"], "content": message["content"]}
                       for message in request.messages if message["role"] != "system")
        allowed = {tool["id"]: tool for tool in request.tools}
        skill_options = {"skills": self.skills} if self.skills is not None else {}
        execute = tool_executor(self.root, request.workspace, request.tools, cancelled,
                                request.os_access, run_id="chat-solo",
                                permissions=request.permissions, **skill_options)
        activity: list[dict] = []
        changed_files: list[str] = []
        signatures: dict[str, int] = {}
        read_cache: dict[str, tuple[dict, bool]] = {}
        cache_lock = threading.Lock()
        revision = [0]
        thoughts: list[str] = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        repairs = 0
        last_reply = ""
        for step in range(1, request.max_steps + 1):
            if cancelled.is_set():
                yield _cancelled_event(activity, changed_files, request, step)
                return
            if time.monotonic() - started > request.max_seconds:
                yield self._finish(
                    request, _timeout_text(request, activity, changed_files), activity,
                    changed_files, thoughts, usage, started, finish_reason="timeout",
                    rounds=step)
                return
            yield {"type": "status",
                   "message": "Thinking…" if step == 1 else (
                       f"Round {step} of {request.max_steps} · reviewing the tool results…")}
            model_config = {
                **request.options, "model": request.model,
                "messages": [_trimmed(message) for message in history],
                "system_prompt": (request.system
                                  + ("\n\n" + request.skills if request.skills else ""))[:24_000],
            }
            final: dict = {}
            reasoning_seen = False
            cancelled_before = False
            answer_stream = _AnswerStream()
            stream = self.gateway.stream(model_config, _LinkedCancel(cancelled))
            try:
                for event in stream:
                    if cancelled.is_set():
                        cancelled_before = True
                        break
                    kind = event.get("type")
                    if kind == "reasoning" and event.get("text"):
                        reasoning_seen = True
                        thoughts.append(str(event["text"]))
                        yield {"type": "reasoning", "text": str(event["text"])}
                    elif kind == "delta" and event.get("text"):
                        visible = answer_stream.feed(str(event["text"]))
                        if visible:
                            yield {"type": "delta", "text": visible}
                    elif kind == "status" and event.get("message"):
                        yield {"type": "status", "message": str(event["message"])}
                    elif kind == "done":
                        final = event
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()
            if cancelled_before:
                yield _cancelled_event(activity, changed_files, request, step)
                return
            for key in usage:
                usage[key] += int((final.get("usage") or {}).get(key) or 0)
            reasoning = str(final.get("reasoning") or "")
            if reasoning and not reasoning_seen:
                thoughts.append(reasoning)
            reply = str(final.get("reply") or "")
            last_reply = reply
            final_reason = str(final.get("finish_reason") or "stop")
            final_notice = str(final.get("notice") or "")
            final_served_by = str(final.get("served_by") or "")
            reply_empty = (bool(final.get("empty")) or not reply.strip()
                           or reply.strip() in EMPTY_REPLIES)
            if reply_empty and final_reason in LENGTH_FINISH_REASONS:
                yield self._finish(
                    request,
                    "The model used its whole output budget before writing an answer; raise "
                    "Maximum output tokens in conversation settings or choose a model that "
                    "returns visible text.",
                    activity, changed_files, thoughts, usage, started, finish_reason="length",
                    rounds=step, notice=final_notice, served_by=final_served_by)
                return
            action, calls = parse_model_action(reply)
            if action is None:
                answer = "" if reply_empty else usable_text(reply)
                if answer and final_reason in LENGTH_FINISH_REASONS and _action_shaped(reply):
                    yield self._finish(
                        request,
                        "The model ran out of output while writing a tool call, so the call "
                        "was not run. Raise Maximum output tokens in conversation settings, "
                        "or ask it to continue in a follow-up.",
                        activity, changed_files, thoughts, usage, started,
                        finish_reason="length", rounds=step,
                        notice=final_notice, served_by=final_served_by)
                    return
                if answer:
                    yield self._finish(request, answer, activity, changed_files,
                                       thoughts, usage, started, finish_reason=final_reason,
                                       rounds=step, notice=final_notice,
                                       served_by=final_served_by)
                    return
                if repairs >= MAX_ACTION_REPAIRS:
                    yield self._finish(
                        request, _fallback_text(last_reply, activity), activity,
                        changed_files, thoughts, usage, started, finish_reason="stop",
                        rounds=step, notice=final_notice, served_by=final_served_by)
                    return
                repairs += 1
                history.append({"role": "assistant", "content": reply[:12_000]})
                history.append({"role": "user", "content": (
                    'Your reply was empty. Reply with {"final": "<answer>"} or call a tool.'
                )})
                continue
            plan = normalize_plan(action.get("plan")) if "plan" in action else None
            if plan:
                yield {"type": "plan", "plan": plan}
            if not calls:
                if "final" in action:
                    answer = usable_text(_text(action.get("final")))
                    if not answer and repairs < MAX_ACTION_REPAIRS:
                        repairs += 1
                        history.append({"role": "assistant", "content": reply[:12_000]})
                        history.append({"role": "user", "content": (
                            'Your final answer was empty. Reply with {"final": "<summary>"} '
                            "describing the result, or continue with a tool call."
                        )})
                        continue
                    yield self._finish(
                        request, answer or _fallback_text("", activity), activity,
                        changed_files, thoughts, usage, started,
                        finish_reason=final_reason, rounds=step,
                        notice=final_notice, served_by=final_served_by)
                    return
                if plan:
                    history.append({"role": "assistant", "content": reply})
                    history.append({"role": "user", "content": (
                        "Plan recorded. Continue with a tool call, update the plan, "
                        "or reply with the final answer."
                    )})
                    continue
                if repairs < MAX_ACTION_REPAIRS:
                    repairs += 1
                    history.append({"role": "assistant", "content": reply[:12_000]})
                    history.append({"role": "user", "content": (
                        'That JSON object did not contain a tool call, a plan, or a final '
                        'answer. Reply with {"tool": ...}, {"calls": [...]}, '
                        '{"plan": [...]} or {"final": "..."} only.'
                    )})
                    continue
                yield self._finish(request, _fallback_text(last_reply, activity), activity,
                                   changed_files, thoughts, usage, started, rounds=step,
                                   notice=final_notice, served_by=final_served_by)
                return
            observations = yield from self._run_tools(
                request, calls, step, allowed, execute, signatures, activity,
                changed_files, read_cache, cache_lock, revision, cancelled)
            history.append({"role": "assistant", "content": reply})
            history.append({"role": "user", "content": _observation_prompt(observations)})
        yield self._finish(
            request, _exhausted_text(request, activity, changed_files), activity,
            changed_files, thoughts, usage, started, finish_reason="tool_limit",
            rounds=request.max_steps)

    def chat(self, config: dict | ChatSoloRequest) -> dict:
        """Run a Solo turn to completion and return the final result."""
        request = config if isinstance(config, ChatSoloRequest) else self.prepare(config)
        if not request.tools:
            return self.gateway.chat({
                **request.options, "model": request.model,
                "messages": request.messages, "system_prompt": request.system_prompt,
            })
        result: dict = {}
        for event in self.stream(request):
            if event is None:
                continue
            if event["type"] == "error":
                raise UpstreamError(event.get("error") or "The Chat tool run failed")
            if event["type"] == "done":
                result = event
        if not result:
            raise UpstreamError("The Chat tool run ended without an answer")
        result = {key: value for key, value in result.items() if key != "type"}
        result["messages"] = request.messages
        return result

    # -- internals -------------------------------------------------------
    def _prepare_call(self, call: dict, step: int, index: int, allowed: dict,
                      signatures: dict[str, int]) -> dict:
        tool_id = str(call.get("tool") or "").strip()
        tool_input = call.get("input")
        resolved = resolve_tool_id(tool_id, allowed)
        if resolved:
            tool_id = resolved
        tool_input = normalise_tool_arguments(tool_id, tool_input)
        definition = allowed.get(tool_id) or {}
        label = str(definition.get("label") or tool_id or "tool")
        call_id = f"{step}-{index}"
        signature = json.dumps({"tool": tool_id, "input": json_safe(
            tool_input, MAX_SIGNATURE_INPUT)}, sort_keys=True, default=str)
        signatures[signature] = signatures.get(signature, 0) + 1
        missing = missing_required_arguments(tool_id, tool_input, definition.get("config"))
        return {
            "id": call_id, "tool": tool_id, "label": label, "input": tool_input,
            "signature": signature, "noted": signatures[signature] >= 3,
            "missing": missing,
            "parallel": tool_id in PARALLEL_TOOLS and not missing,
            "cacheable": tool_id in CACHEABLE_TOOLS and tool_id in allowed,
        }

    def _run_tools(self, request: ChatSoloRequest, calls: list[dict], step: int,
                   allowed: dict, execute, signatures: dict[str, int],
                   activity: list[dict], changed_files: list[str],
                   cache: dict[str, tuple[dict, bool]], cache_lock: threading.Lock,
                   revision: list[int], cancelled: threading.Event):
        """Run one action's calls; independent reads execute together."""
        prepared = [self._prepare_call(call, step, index, allowed, signatures)
                    for index, call in enumerate(calls)]
        for item in prepared:
            yield {
                "type": "tool_start", "id": item["id"], "tool": item["tool"],
                "label": item["label"],
                "input": json_safe(item["input"], MAX_SIGNATURE_INPUT),
                "message": f"Calling {item['label']}…",
            }
        outcomes: list[dict | None] = [None] * len(prepared)
        parallel = (len(prepared) > 1 and not cancelled.is_set()
                    and all(item["parallel"] for item in prepared))
        if parallel:
            pool = ThreadPoolExecutor(
                max_workers=min(MAX_PARALLEL_TOOLS, len(prepared)),
                thread_name_prefix="chat-solo-tool")
            futures = {
                pool.submit(self._execute_call, request, item, execute, cache,
                            cache_lock, revision, cancelled): index
                for index, item in enumerate(prepared)
            }
            pending = set(futures)
            try:
                while pending:
                    if cancelled.is_set():
                        for future in pending:
                            index = futures[future]
                            future.cancel()
                            outcomes[index] = self._failed_call(
                                prepared[index], "Stopped before this tool call finished.")
                            yield self._tool_end(outcomes[index])
                        pending.clear()
                        break
                    done, pending = wait(
                        pending, timeout=1.0, return_when=FIRST_COMPLETED)
                    if not done:
                        # Keep the SSE connection warm and let the server notice a
                        # disconnected Stop while a tool is still running.
                        yield None
                        continue
                    for future in done:
                        index = futures[future]
                        try:
                            outcomes[index] = future.result()
                        except Exception as failure:  # noqa: BLE001 - report like a tool failure
                            outcomes[index] = self._failed_call(prepared[index], failure)
                        yield self._tool_end(outcomes[index])
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            for outcome in outcomes:
                activity.append(outcome["record"])
                changed_files.extend(outcome["changed"])
                if outcome["may_write"]:
                    revision[0] += 1
                    with cache_lock:
                        cache.clear()
        else:
            for index, item in enumerate(prepared):
                if cancelled.is_set():
                    outcome = self._failed_call(
                        item, "Stopped before this tool call finished.")
                else:
                    pool = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="chat-solo-tool")
                    future = pool.submit(self._execute_call, request, item, execute,
                                         cache, cache_lock, revision, cancelled)
                    try:
                        while True:
                            if cancelled.is_set():
                                future.cancel()
                                outcome = self._failed_call(
                                    item, "Stopped before this tool call finished.")
                                break
                            try:
                                outcome = future.result(timeout=1.0)
                                break
                            except FutureTimeout:
                                # A single slow tool must not freeze the stream;
                                # None is an SSE keep-alive, ignored by chat().
                                yield None
                    except Exception as failure:  # noqa: BLE001
                        outcome = self._failed_call(item, failure)
                    finally:
                        pool.shutdown(wait=False, cancel_futures=True)
                if outcome["may_write"]:
                    revision[0] += 1
                    with cache_lock:
                        cache.clear()
                outcomes[index] = outcome
                activity.append(outcome["record"])
                changed_files.extend(outcome["changed"])
                yield self._tool_end(outcome)
        return [{"tool": outcome["record"]["tool"], "ok": outcome["record"]["ok"],
                 "result": outcome["observation"]} for outcome in outcomes]

    def _execute_call(self, request: ChatSoloRequest, item: dict, execute,
                      cache: dict[str, tuple[dict, bool]], cache_lock: threading.Lock,
                      revision: list[int], cancelled: threading.Event) -> dict:
        tool_id = item["tool"]
        tool_input = item["input"]
        started = time.monotonic()
        attempts = 0
        cached = False
        if item["missing"]:
            observation = {"error": missing_required_message(tool_id, item["missing"])}
            ok = False
        else:
            key = f"{revision[0]}:{item['signature']}"
            entry = None
            if item["cacheable"]:
                with cache_lock:
                    entry = cache.get(key)
            if entry is not None:
                observation, ok = entry
                cached = True
            else:
                while True:
                    attempts += 1
                    if cancelled.is_set():
                        observation, ok = {
                            "error": "Stopped before this tool call finished."}, False
                        break
                    observation, ok = execute(
                        {"id": "solo", "name": request.model_name}, tool_id, tool_input)
                    error = (observation.get("error") if isinstance(observation, dict)
                             else observation)
                    if (ok or tool_id in WRITE_ABILITY_TYPES
                            or attempts >= TOOL_ATTEMPTS
                            or not retryable_tool_failure(error)):
                        break
                if ok and item["cacheable"]:
                    with cache_lock:
                        _cache_put(cache, key, observation, ok)
        if item["noted"]:
            hint = ("You repeated the same tool call three times. Read the result, change "
                    "approach, or reply with the final answer.")
            observation = ({**observation, "hint": hint} if isinstance(observation, dict)
                           else {"result": observation, "hint": hint})
        error = ""
        if not ok:
            error = str((observation.get("error") if isinstance(observation, dict)
                         else observation) or "failed")
            hint = tool_failure_hint(tool_id, error) or _error_hint(tool_id, error)
            observation = ({**observation, "hint": hint}
                           if isinstance(observation, dict) else {"error": error})
        output = json_safe(observation, OBSERVATION_CHARS)
        elapsed = max(time.monotonic() - started, 0.0)
        changed: list[str] = []
        may_write = tool_id in WRITE_ABILITY_TYPES
        if ok and may_write and isinstance(observation, dict):
            marker = (observation.get("written") or observation.get("changed")
                      or observation.get("deleted"))
            path = observation.get("path")
            if marker and not (isinstance(path, str) and path):
                # file.write/file.edit report a change but not always a path; the
                # requested path stands in only when a change actually happened.
                path = (tool_input.get("path")
                        if tool_id in CHAT_WRITE_TOOLS and isinstance(tool_input, dict)
                        else "")
            if marker and isinstance(path, str) and path:
                changed.append(path)
            change = observation.get("change")
            if isinstance(change, dict) and isinstance(change.get("path"), str):
                if change["path"]:
                    changed.append(change["path"])
            if isinstance(observation.get("changed_files"), list):
                changed.extend(str(item) for item in observation["changed_files"] if item)
        if ok and isinstance(observation, dict):
            screenshot = observation.get("screenshot")
            if isinstance(screenshot, dict) and isinstance(screenshot.get("path"), str):
                if screenshot["path"] and screenshot["path"] not in changed:
                    changed.append(screenshot["path"])
        record = {
            "id": item["id"], "tool": tool_id, "label": item["label"],
            "ok": ok, "input": json_safe(tool_input, MAX_SIGNATURE_INPUT),
            "output": output, "error": error, "elapsed": elapsed,
        }
        if attempts > 1:
            record["attempts"] = attempts
        if cached:
            record["cached"] = True
        return {"record": record, "observation": observation,
                "changed": changed, "may_write": may_write}

    def _failed_call(self, item: dict, failure) -> dict:
        message = str(failure) or type(failure).__name__
        record = {
            "id": item["id"], "tool": item["tool"], "label": item["label"],
            "ok": False, "input": json_safe(item["input"], MAX_SIGNATURE_INPUT),
            "output": None, "error": message, "elapsed": 0.0,
        }
        return {"record": record, "observation": {"error": message},
                "changed": [], "may_write": item["tool"] in WRITE_ABILITY_TYPES}

    @staticmethod
    def _tool_end(outcome: dict) -> dict:
        record = outcome["record"]
        event = {
            "type": "tool_end", "id": record["id"], "tool": record["tool"],
            "label": record["label"], "ok": record["ok"], "input": record["input"],
            "output": record["output"], "error": record["error"],
            "elapsed": record["elapsed"],
            "message": f"{record['label']} {'finished' if record['ok'] else 'failed'}",
        }
        if "attempts" in record:
            event["attempts"] = record["attempts"]
        if record.get("cached"):
            event["cached"] = True
        return event

    def _finish(self, request: ChatSoloRequest, reply: str, activity: list[dict],
                changed_files: list[str], thoughts: list[str], usage: dict,
                started: float, *, finish_reason: str = "stop", rounds: int = 0,
                notice: str = "", served_by: str = "") -> dict:
        elapsed = max(time.monotonic() - started, 1e-6)
        completion = int(usage.get("completion_tokens") or 0)
        calls = activity[:MAX_ACTIVITY_CALLS]
        payload = {
            "type": "done",
            "reply": reply,
            "kind": request.kind_label,
            "model": request.model_path,
            "model_id": request.model,
            "model_name": request.model_name,
            "usage": dict(usage),
            "elapsed": elapsed,
            "finish_reason": finish_reason,
            "tools": {
                "calls": calls,
                "changed_files": changed_files,
                "rounds": rounds,
                "limit": request.max_steps,
            },
        }
        if completion:
            payload["tokens_per_second"] = completion / elapsed
        reasoning = strip_reasoning_markup("".join(thoughts))
        if reasoning:
            payload["reasoning"] = reasoning
        notices = []
        if notice:
            notices.append(str(notice))
        if changed_files:
            notices.append("Files changed: " + ", ".join(changed_files[:8]))
        if notices:
            payload["notice"] = " · ".join(notices)[:400]
        if served_by:
            payload["served_by"] = str(served_by)[:200]
        bounded = event_value(payload)
        if isinstance(bounded, dict):
            # The tool activity is bounded like every other event, but the answer
            # itself uses the same ceiling as a stored Chat message.
            bounded["reply"] = reply[:MAX_REPLY_CHARS]
            if "reasoning" in payload:
                bounded["reasoning"] = str(payload["reasoning"])[:MAX_REPLY_CHARS]
        return bounded


class _AnswerStream:
    """Extract the visible answer from a model reply as it streams.

    Tool actions are protocol JSON, not prose.  A reply that starts with a
    ``{"final": "..."}`` object streams its decoded string value; plain prose
    streams as-is; a tool, plan or code-fenced reply stays hidden until the
    final ``done`` event.  The done event remains authoritative, so a malformed
    extraction can never corrupt the saved answer.
    """

    def __init__(self):
        self.raw = ""
        self.mode = "undecided"
        self.text_start = 0
        self.cursor = 0

    def feed(self, text: str) -> str:
        """Add one delta and return the newly visible text, if any."""
        if not text:
            return ""
        self.raw += text
        if self.mode in {"hidden", "finished"}:
            return ""
        if self.mode == "undecided":
            self._decide()
            if self.mode == "text":
                visible = self.raw[self.text_start:]
                self.text_start = len(self.raw)
                return visible
            if self.mode != "final":
                return ""
        if self.mode == "text":
            visible = self.raw[self.text_start:]
            self.text_start = len(self.raw)
            return visible
        return self._decode_final()

    def _decide(self) -> None:
        stripped = len(self.raw) - len(self.raw.lstrip())
        body = self.raw[stripped:]
        if not body:
            return
        if body.startswith("```"):
            self.mode = "hidden"  # fenced JSON is not safe to stream as prose
            return
        if not body.startswith("{"):
            if body[0] in "[<":
                self.mode = "hidden"  # an array action or native tool markup
                return
            self.mode = "text"
            self.text_start = stripped
            return
        index = 1
        while index < len(body) and body[index].isspace():
            index += 1
        if index >= len(body):
            return
        if body[index] != '"':
            self.mode = "hidden"
            return
        close = _string_end(body, index)
        if close is None:
            return
        if body[index + 1:close] != "final":
            self.mode = "hidden"
            return
        index = close + 1
        while index < len(body) and body[index].isspace():
            index += 1
        if index >= len(body):
            return
        if body[index] != ":":
            self.mode = "hidden"
            return
        index += 1
        while index < len(body) and body[index].isspace():
            index += 1
        if index >= len(body):
            return
        if body[index] != '"':
            self.mode = "hidden"  # final is a nested JSON value, not a string
            return
        self.mode = "final"
        self.cursor = stripped + index + 1

    def _decode_final(self) -> str:
        raw = self.raw
        out: list[str] = []
        index = self.cursor
        while index < len(raw):
            character = raw[index]
            if character == '"':
                self.mode = "finished"
                index += 1
                break
            if character != "\\":
                out.append(character)
                index += 1
                continue
            if index + 1 >= len(raw):
                break  # an escape split across deltas: wait for the rest
            escape = raw[index + 1]
            decoded = _JSON_ESCAPES.get(escape)
            if decoded is not None:
                out.append(decoded)
                index += 2
                continue
            if escape != "u":
                out.append(escape)
                index += 2
                continue
            if index + 6 > len(raw):
                break
            try:
                code = int(raw[index + 2:index + 6], 16)
            except ValueError:
                out.append("\ufffd")
                index += 6
                continue
            if 0xD800 <= code <= 0xDBFF:
                if index + 12 > len(raw):
                    break  # wait for a possible low surrogate
                if raw[index + 6:index + 8] != "\\u":
                    out.append("\ufffd")
                    index += 6
                    continue
                try:
                    low = int(raw[index + 8:index + 12], 16)
                except ValueError:
                    out.append("\ufffd")
                    index += 6
                    continue
                if 0xDC00 <= low <= 0xDFFF:
                    out.append(chr(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)))
                    index += 12
                else:
                    out.append("\ufffd")
                    index += 6
                continue
            if 0xDC00 <= code <= 0xDFFF:
                out.append("\ufffd")
                index += 6
                continue
            out.append(chr(code))
            index += 6
        self.cursor = index
        return "".join(out)


_JSON_ESCAPES = {
    '"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f",
    "n": "\n", "r": "\r", "t": "\t",
}


def _string_end(text: str, start: int) -> int | None:
    """The closing quote index of a JSON string starting at ``start``."""
    index = start + 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == '"':
            return index
        index += 1
    return None


class _LinkedCancel:
    """A per-call cancel signal that never cancels the whole Solo run.

    ``ModelGateway.stream`` sets the event it is given when a call ends.  The
    loop hands every model call its own proxy so a finished call cannot stop
    the next tool round, while a user cancellation still reaches the backend.
    """

    def __init__(self, outer: threading.Event):
        self._outer = outer

    def is_set(self) -> bool:
        return self._outer.is_set()

    def set(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> bool:
        return self._outer.wait(timeout)


def _cache_put(cache: dict[str, tuple[dict, bool]], key: str,
               observation: dict, ok: bool) -> None:
    """Store one bounded successful read for later calls in this turn."""
    try:
        size = len(json.dumps(observation, ensure_ascii=False, default=str))
    except (TypeError, ValueError, RecursionError):
        return
    if size > MAX_CACHE_RESULT:
        return
    cache[key] = (observation, ok)
    while len(cache) > MAX_CACHE_ENTRIES:
        cache.pop(next(iter(cache)))


def _trimmed(message: dict) -> dict:
    """The gateway rewrites long messages; keep the tool protocol intact."""
    return {"role": message["role"], "content": str(message.get("content") or "")}


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return str(value)


def _instructions(system_prompt: str, access) -> str:
    """The conversation instructions plus the Solo tool protocol."""
    guidance = tool_guidance(system_prompt, access.tools, access.web, access.os_access,
                             audience="solo", files=access.files)
    if not access.tools:
        return guidance
    names = ", ".join(tool["id"] for tool in access.tools)
    sections = [
        guidance,
        "Solo tool protocol. Reply with ONLY one JSON object and no other text:",
        '{"tool": "<tool id>", "input": {<input keys>}}',
        '{"calls": [{"tool": "<tool id>", "input": {...}}, ...]}',
        '{"final": "<the complete answer for the user>"}',
        f"Available tools: {names}.",
        tool_catalogue(access.tools),
        ("Answer with a final object whenever you already know enough; call a tool only "
         "when its result is needed. Never claim a result you did not receive."),
    ]
    if access.workspace is not None:
        label = f"agent-workspace/files/chats/{access.workspace.name}"
        sections.append(
            f"Conversation workspace: {label}. File tool paths are relative to it.\n"
            f"Files:\n{workspace_map(access.workspace)}")
    return "\n\n".join(sections)[:MAX_SOLO_SYSTEM_CHARS]


def _action_shaped(value) -> bool:
    """Whether a non-JSON reply was probably meant as the tool protocol."""
    text = str(value or "").strip()
    if not text:
        return False
    if text.startswith("```"):
        text = text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    if text.startswith(("{", "[")):
        return True
    head = text[:240]
    return any(marker in head for marker in ('"tool"', '"calls"', '"plan"', '"final"'))


def _observation_json(value, limit: int) -> str:
    """A valid JSON observation no longer than ``limit`` characters."""
    rendered = json.dumps(json_safe(value, limit), ensure_ascii=False)
    if len(rendered) <= limit:
        return rendered
    return json.dumps({"truncated": True, "original_json_chars": len(rendered),
                       "preview": rendered[:max(0, limit - 160)]}, ensure_ascii=False)


def _observation_prompt(observations: list[dict]) -> str:
    if len(observations) == 1:
        item = observations[0]
        rendered = _observation_json(item["result"], OBSERVATION_CHARS)
        return (f"Tool result for {item['tool']}:\n{rendered}\n\n"
                "Use another tool, or reply with the final answer.")
    # One user message carries every result, so share the gateway's message
    # budget instead of letting the first calls crowd out the later ones.
    per_result = max(500, (MAX_OBSERVATION_TOTAL_CHARS - 300) // max(1, len(observations)))
    limit = min(OBSERVATION_CHARS, per_result)
    blocks = []
    for item in observations:
        rendered = _observation_json(item["result"], limit)
        status = "returned" if item["ok"] else "failed"
        blocks.append(f"{item['tool']} {status}:\n{rendered}")
    return ("Tool results:\n\n" + "\n\n".join(blocks) +
            "\n\nUse another tool, or reply with the final answer.")


def _error_hint(tool_id: str, error: str) -> str:
    """A next action for a failed tool call, without leaking internals."""
    if "not available" in error.lower():
        return "Use one of the available tools listed in the system instructions."
    if "inside the file sandbox" in error.lower() or "outside" in error.lower():
        return "Use a path relative to the conversation workspace."
    if "missing" in error.lower() or "required" in error.lower():
        return "Pass the required input keys for this tool."
    return f"{tool_id} failed; change the input or use another tool."


def _fallback_text(reply: str, activity: list[dict]) -> str:
    text = usable_text(reply).strip()
    if text and text not in EMPTY_REPLIES and not _action_shaped(text):
        return text
    if activity:
        last = activity[-1]
        return (f"I stopped after the last tool call ({last['label']}). "
                "The results are in the activity card; ask a follow-up to continue.")
    return _empty_answer_text()


def _empty_answer_text() -> str:
    return "The model returned no answer. Try again or choose another model."


def _exhausted_text(request: ChatSoloRequest, activity: list[dict],
                    changed_files: list[str]) -> str:
    lines = [
        f"I used all {request.max_steps} tool rounds without reaching a final answer.",
        "",
        "The tool activity is in the card below. Ask a narrower follow-up to continue.",
    ]
    if activity:
        lines.append(f"Last tool: {activity[-1].get('label') or activity[-1].get('tool')}.")
    if changed_files:
        lines.append("Files changed: " + ", ".join(changed_files[:8]))
    return "\n".join(lines)


def _timeout_text(request: ChatSoloRequest, activity: list[dict],
                  changed_files: list[str]) -> str:
    lines = [
        f"I stopped after {request.max_seconds:.0f} seconds without reaching a final answer.",
        "The tool activity is in the card below; ask a follow-up to continue.",
    ]
    if activity:
        lines.append(f"Last tool: {activity[-1].get('label') or activity[-1].get('tool')}.")
    if changed_files:
        lines.append("Files changed: " + ", ".join(changed_files[:8]))
    return "\n".join(lines)


def _cancelled_event(activity: list[dict], changed_files: list[str],
                     request: ChatSoloRequest, rounds: int = 0) -> dict:
    return event_value({
        "type": "error",
        "error": "Chat stopped before the answer was finished",
        "code": "cancelled",
        "tools": {"calls": activity[:MAX_ACTIVITY_CALLS],
                  "changed_files": changed_files,
                  "rounds": rounds, "limit": request.max_steps},
    })
