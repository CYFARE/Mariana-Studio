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
from ..agents.spill import SpillStore, bounded_json
from ..agents.toolcalls import (
    LENGTH_FINISH_REASONS, assistant_turn, strip_reasoning_markup, usable_text,
)
from ..agents.tools import (
    TOOL_ATTEMPTS, WRITE_ABILITY_TYPES, json_safe, missing_required_arguments,
    missing_required_message, normalise_tool_arguments, resolve_tool_id,
    retryable_tool_failure, tool_failure_hint,
)
from ..agents.untrusted import new_envelope, system_tail
from .chat_tools import (
    MAX_REPLY_CHARS,
    MAX_SYSTEM_CHARS,
    READ_TOOLS,
    accepted_executor_options,
    apply_tool_rag,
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
from .run_budget import dynamic_run_budget
from .sandbox import sandbox_policy
from .validation import flag, number, text

DEFAULT_MAX_STEPS = 8
MAX_STEPS = 24
MAX_ACTION_REPAIRS = 2
DEFAULT_MAX_SECONDS = 180.0
MAX_SOLO_SECONDS = 1_800.0
# Autonomous Solo turns roll the requested step/time budget forward while the
# model is still making progress, with hard backstops for multi-day runs.
AUTONOMOUS_MAX_STEPS = 100_000
AUTONOMOUS_MAX_SECONDS = 7 * 24 * 3600.0
AUTONOMOUS_STEP_SEGMENT = 24
AUTONOMOUS_MAX_OUTPUT_TOKENS = 131_072
AUTONOMOUS_OUTPUT_RETRIES = 3
OBSERVATION_CHARS = 6_000
MAX_SIGNATURE_INPUT = 4_000
MAX_ACTIVITY_CALLS = 32
MAX_SOLO_SYSTEM_CHARS = 16_000
MAX_OBSERVATION_TOTAL_CHARS = 18_000
PARALLEL_TOOLS = frozenset({
    "file.read", "file.inspect", "file.list", "file.tree", "file.search",
    "code.outline", "code.diagnostics", "csv.read", "image.inspect", "env.inspect",
    "system.inspect",
    "web.search", "http.fetch", "news.headlines", "browser.fetch",
})
MAX_PARALLEL_TOOLS = 8
CACHEABLE_TOOLS = frozenset({
    "file.read", "file.inspect", "file.list", "file.tree", "file.search",
    "code.outline", "code.diagnostics", "csv.read", "image.inspect", "env.inspect",
    "system.inspect",
})
MAX_CACHE_ENTRIES = 128
MAX_CACHE_RESULT = 256_000
CHAT_WRITE_TOOLS = frozenset({
    "file.write", "file.edit", "file.delete", "file.patch", "file.move",
    "file.copy", "csv.write", "archive.extract", "archive.create",
})
PASSTHROUGH = (
    "checkpoint", "temperature", "top_p", "top_k", "max_tokens", "device",
    "prompt_format", "n_ctx", "seed", "stop", "effort", "reasoning_effort",
    "thinking", "show_reasoning",
    "guidance", "guidance_mode", "early_exit", "refine_steps",
    "refine_threshold", "candidates",
)
RETRY_SAFE_TOOLS = frozenset({
    *READ_TOOLS, "web.search", "news.headlines", "traffic.search", "traffic.get",
    "traffic.surface", "traffic.har", "remote.list", "remote.read", "remote.search",
    "shell.list", "shell.read", "skill.search", "skill.read",
    "go_to_definition", "find_references", "get_code_actions",
})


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
    chat_id: str = ""
    autonomous: bool = False


class ChatSolo:
    """Validate and run Chat's single-model tool loop."""

    def __init__(self, root: Path, gateway, settings=None, skills=None,
                 traffic=None, approvals=None, shells=None, side_questions=None,
                 lessons=None, custom_tools=None, mcp=None, remote=None):
        self.root = Path(root).resolve()
        self.gateway = gateway
        self.skills = skills
        self.traffic = traffic
        self.approvals = approvals
        self.shells = shells
        self.side_questions = side_questions
        self.lessons = lessons
        self.custom_tools = custom_tools
        self.mcp = mcp
        self.remote = remote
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
        options = {key: value for key, value in config.items() if key in PASSTHROUGH}
        entry, _ = self.gateway.prepare({"model": model, "messages": messages, **options})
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
        query = next((str(message.get("content") or "") for message in reversed(messages)
                      if message.get("role") == "user"), "")
        chat_id = text(config, "chat_id", "", 64).strip()
        base_tools = list(access.tools)
        if self.custom_tools is not None and base_tools:
            try:
                base_tools.extend(self.custom_tools.catalog())
            except Exception:  # noqa: BLE001 - a broken custom tool must not block chat
                pass
        if self.mcp is not None and base_tools:
            try:
                base_tools.extend(self.mcp.tools())
            except Exception:  # noqa: BLE001 - a broken MCP server must not block chat
                pass
        tools = apply_tool_rag(base_tools, query, self._settings)
        permissions = normalize_policy(
            settings.get("tool_permissions") if isinstance(settings, dict) else None)
        system_prompt = text(config, "system_prompt", "", MAX_SYSTEM_CHARS)
        autonomous = flag(config, "autonomous", False)
        lesson_text = ""
        if self.lessons is not None:
            try:
                lesson_text = self.lessons.inject(chat_id, query) or ""
            except Exception:  # noqa: BLE001 - lessons must not block chat
                lesson_text = ""
        extra_parts = []
        if loaded_skills:
            extra_parts.append(loaded_skills)
        if lesson_text:
            extra_parts.append(lesson_text)
        if autonomous:
            extra_parts.append(
                "Autonomous mode: complete the task without asking the user. Make safe "
                "assumptions yourself, keep working through tool calls until the task is "
                "verified, and reply with the final answer only when the work is "
                "complete. Do not repeat identical calls or restart work already done.")
        # Budget the tool protocol and the extra blocks together so injected
        # lessons can never slice off the protocol or its closing instruction.
        tail = system_tail("")
        reserved = len(tail) + 2 + sum(len(part) + 2 for part in extra_parts)
        instructions_budget = max(1_000, MAX_SOLO_SYSTEM_CHARS - reserved)
        system = _instructions(system_prompt, access, tools=tools,
                               max_chars=instructions_budget)
        for part in extra_parts:
            system = (system.rstrip() + "\n\n" + part).strip()
        # The code-owned untrusted-data rules always come last, after editable
        # instructions, skills and injected lessons.
        system = system_tail(system)
        budget_basis = self._run_budget_basis(model, autonomous)
        return ChatSoloRequest(
            model=str(entry.get("id") or model),
            model_name=str(entry.get("name") or model),
            kind_label=str(entry.get("kind_label") or entry.get("kind") or "Chat"),
            model_path=str(entry.get("path") or entry.get("name") or model),
            messages=messages,
            system_prompt=system_prompt,
            system=system,
            tools=tools,
            workspace=access.workspace,
            os_access=access.os_access,
            max_steps=number(config, "max_steps", budget_basis["max_steps"], 1,
                             AUTONOMOUS_MAX_STEPS if autonomous else MAX_STEPS),
            max_seconds=number(config, "max_seconds", float(budget_basis["max_seconds"]), 10.0,
                               AUTONOMOUS_MAX_SECONDS if autonomous else MAX_SOLO_SECONDS,
                               float),
            options=options,
            permissions=permissions,
            skills=loaded_skills,
            chat_id=chat_id,
            autonomous=autonomous,
        )

    def _run_budget_basis(self, model_id: str, autonomous: bool = False) -> dict:
        """Scale default Solo limits from the model context window and output setting."""
        window, unit, output_limit = 0, "tokens", 0
        resolver = getattr(self.gateway, "context_window", None)
        if callable(resolver):
            try:
                resolved = resolver(model_id)
            except Exception:  # noqa: BLE001 - a probe must not block chat
                resolved = None
            if isinstance(resolved, dict):
                unit = str(resolved.get("unit") or "tokens")
                if str(resolved.get("source") or "") not in {
                        "default", "unavailable", "not-found", "unknown"}:
                    try:
                        window = int(resolved.get("context_window") or 0)
                    except (TypeError, ValueError, OverflowError):
                        window = 0
        limit_resolver = getattr(self.gateway, "output_limit", None)
        if callable(limit_resolver):
            try:
                output_limit = int(limit_resolver(model_id) or 0)
            except Exception:  # noqa: BLE001 - a missing limit keeps the default
                output_limit = 0
        return dynamic_run_budget(
            window, unit=unit, output_limit=output_limit,
            base_steps=DEFAULT_MAX_STEPS, base_seconds=int(DEFAULT_MAX_SECONDS),
            min_steps=4, max_steps=MAX_STEPS, min_seconds=10,
            max_seconds=int(MAX_SOLO_SECONDS),
            step_extension=AUTONOMOUS_STEP_SEGMENT,
            auto_continue_steps=AUTONOMOUS_STEP_SEGMENT,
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
            model_config = {**request.options, "model": request.model,
                            "messages": request.messages,
                            "system_prompt": request.system,
                            "telemetry_lane": "chat-solo"}
            self._capture_side_questions(request, model_config, request.messages)
            yield from self.gateway.stream(model_config, cancelled)
            return
        started = time.monotonic()
        yield event_value({
            "type": "start", "model_id": request.model, "model": request.model_path,
            "name": request.model_name, "kind": request.kind_label,
        })
        history = []
        history.extend(_trimmed(message) for message in request.messages
                       if message["role"] != "system")
        allowed = {tool["id"]: tool for tool in request.tools}
        skill_options = {"skills": self.skills} if self.skills is not None else {}
        spill = SpillStore(self.root, f"chat/{request.chat_id or 'solo'}")
        owner = request.chat_id or "chat-solo"
        executor_options = {
            **skill_options,
            "traffic": self.traffic, "approvals": self.approvals, "shells": self.shells,
            "spill": spill, "sandbox": sandbox_policy(self._settings), "owner": owner,
            "chat_id": request.chat_id, "custom_tools": self.custom_tools,
            "mcp": self.mcp, "remote": self.remote,
            "autonomous": request.autonomous,
        }
        execute = tool_executor(
            self.root, request.workspace, request.tools, cancelled,
            request.os_access, run_id="chat-solo",
            permissions=request.permissions,
            **accepted_executor_options(tool_executor, executor_options))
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
        limit = request.max_steps
        time_budget = float(request.max_seconds)
        time_segment = max(1.0, time_budget)
        step = 0
        output_retries = 0
        max_tokens_override = 0
        segment_activity: list[dict] = []
        segment_changed = False
        segment_plan = False
        while True:
            if cancelled.is_set():
                yield _cancelled_event(activity, changed_files, request, step, limit)
                return
            if step >= limit:
                if (request.autonomous and limit < AUTONOMOUS_MAX_STEPS
                        and _solo_progress(segment_activity, segment_changed,
                                           segment_plan)):
                    added = min(AUTONOMOUS_MAX_STEPS - limit, AUTONOMOUS_STEP_SEGMENT)
                    if added > 0:
                        limit += added
                        segment_activity.clear()
                        segment_changed = False
                        segment_plan = False
                        history.append({"role": "user", "content": (
                            "The step budget was extended automatically because this "
                            "autonomous run is still making progress. Continue the task "
                            "from the newest results; do not repeat work already done or "
                            'restart the survey. Reply with {"final": "..."} when finished.'
                        )})
                        yield {"type": "status",
                               "message": (f"Extended the step budget to {limit} rounds; "
                                           "continuing automatically…")}
                if step >= limit:
                    break
            if time.monotonic() - started > time_budget:
                if (request.autonomous and time_budget < AUTONOMOUS_MAX_SECONDS
                        and _solo_progress(segment_activity, segment_changed,
                                           segment_plan)):
                    added_time = min(time_segment, AUTONOMOUS_MAX_SECONDS - time_budget)
                    if added_time > 0:
                        time_budget += added_time
                        segment_activity.clear()
                        segment_changed = False
                        segment_plan = False
                        yield {"type": "status",
                               "message": (f"Extended the time budget to "
                                           f"{time_budget:.0f} seconds; continuing "
                                           "automatically…")}
                if time.monotonic() - started > time_budget:
                    yield self._finish(
                        request,
                        _timeout_text(request, activity, changed_files,
                                      seconds=time_budget), activity,
                        changed_files, thoughts, usage, started, finish_reason="timeout",
                        rounds=step, step_limit=limit)
                    return
            step += 1
            yield {"type": "status",
                   "message": "Thinking…" if step == 1 else (
                       f"Round {step} of {limit} · reviewing the tool results…")}
            round_thoughts: list[str] = []
            model_config = {
                **request.options, "model": request.model,
                "messages": [_trimmed(message) for message in history],
                "system_prompt": request.system,
                "telemetry_lane": "chat-solo",
            }
            if max_tokens_override:
                model_config["max_tokens"] = max_tokens_override
            self._capture_side_questions(request, model_config, history)
            final: dict = {}
            reasoning_seen = False
            cancelled_before = False
            answer_stream = _AnswerStream()
            stream = None
            failure = None
            try:
                stream = self.gateway.stream(model_config, _LinkedCancel(cancelled))
                for event in stream:
                    if cancelled.is_set():
                        cancelled_before = True
                        break
                    kind = event.get("type")
                    if kind == "reasoning" and event.get("text"):
                        reasoning_seen = True
                        reasoning_text = str(event["text"])
                        thoughts.append(reasoning_text)
                        round_thoughts.append(reasoning_text)
                        yield {"type": "reasoning", "text": reasoning_text}
                    elif kind == "delta" and event.get("text"):
                        visible = answer_stream.feed(str(event["text"]))
                        if visible:
                            yield {"type": "delta", "text": visible}
                    elif kind == "status" and event.get("message"):
                        yield {"type": "status", "message": str(event["message"])}
                    elif kind == "done":
                        final = event
            except Exception as error:  # noqa: BLE001 - report in-band with tool activity
                failure = error
            finally:
                close = getattr(stream, "close", None)
                if close:
                    try:
                        close()
                    except Exception:  # noqa: BLE001 - cleanup must not mask the error
                        pass
            if failure is not None:
                yield _error_event(activity, changed_files, request, step, limit, failure)
                return
            if cancelled_before:
                yield _cancelled_event(activity, changed_files, request, step, limit)
                return
            for key in usage:
                usage[key] += int((final.get("usage") or {}).get(key) or 0)
            reasoning = str(final.get("reasoning") or "")
            if reasoning and not reasoning_seen:
                thoughts.append(reasoning)
                round_thoughts.append(reasoning)
            round_reasoning = "".join(round_thoughts)
            reply = str(final.get("reply") or "")
            last_reply = reply
            final_reason = str(final.get("finish_reason") or "stop")
            final_notice = str(final.get("notice") or "")
            final_served_by = str(final.get("served_by") or "")
            reply_empty = (bool(final.get("empty")) or not reply.strip()
                           or reply.strip() in EMPTY_REPLIES)
            if reply_empty and final_reason in LENGTH_FINISH_REASONS:
                if request.autonomous and output_retries < AUTONOMOUS_OUTPUT_RETRIES:
                    output_retries += 1
                    current = int(model_config.get("max_tokens") or 0)
                    max_tokens_override = min(
                        AUTONOMOUS_MAX_OUTPUT_TOKENS,
                        max(16_384, current * 2 if current else 16_384))
                    yield {"type": "status", "message": (
                        f"The model used its output budget; retrying with "
                        f"{max_tokens_override:,} output tokens and the same reasoning "
                        "effort…")}
                    step -= 1
                    continue
                yield self._finish(
                    request,
                    "The model used its whole output budget before writing an answer; raise "
                    "Maximum output tokens in conversation settings or choose a model that "
                    "returns visible text.",
                    activity, changed_files, thoughts, usage, started, finish_reason="length",
                    rounds=step, step_limit=limit, notice=final_notice,
                    served_by=final_served_by)
                return
            action, calls = parse_model_action(reply)
            if action is not None:
                output_retries = 0
            if action is None:
                answer = "" if reply_empty else usable_text(reply)
                if answer and final_reason in LENGTH_FINISH_REASONS and _action_shaped(reply):
                    if request.autonomous and output_retries < AUTONOMOUS_OUTPUT_RETRIES:
                        output_retries += 1
                        current = int(model_config.get("max_tokens") or 0)
                        max_tokens_override = min(
                            AUTONOMOUS_MAX_OUTPUT_TOKENS,
                            max(16_384, current * 2 if current else 16_384))
                        yield {"type": "status", "message": (
                            f"The model ran out of output while writing a tool call; "
                            f"retrying with {max_tokens_override:,} output tokens and "
                            "the same reasoning effort…")}
                        step -= 1
                        continue
                    yield self._finish(
                        request,
                        "The model ran out of output while writing a tool call, so the call "
                        "was not run. Raise Maximum output tokens in conversation settings, "
                        "or ask it to continue in a follow-up.",
                        activity, changed_files, thoughts, usage, started,
                        finish_reason="length", rounds=step, step_limit=limit,
                        notice=final_notice, served_by=final_served_by)
                    return
                if answer:
                    yield self._finish(request, answer, activity, changed_files,
                                       thoughts, usage, started, finish_reason=final_reason,
                                       rounds=step, step_limit=limit, notice=final_notice,
                                       served_by=final_served_by)
                    return
                if repairs >= MAX_ACTION_REPAIRS:
                    yield self._finish(
                        request, _fallback_text(last_reply, activity), activity,
                        changed_files, thoughts, usage, started, finish_reason="stop",
                        rounds=step, step_limit=limit, notice=final_notice,
                        served_by=final_served_by)
                    return
                repairs += 1
                history.append(assistant_turn(reply, round_reasoning, 12_000))
                history.append({"role": "user", "content": (
                    'Your reply was empty. Reply with {"final": "<answer>"} or call a tool.'
                )})
                continue
            plan = normalize_plan(action.get("plan")) if "plan" in action else None
            if plan:
                segment_plan = True
                yield {"type": "plan", "plan": plan}
            if not calls:
                if "final" in action:
                    answer = usable_text(_text(action.get("final")))
                    if not answer and repairs < MAX_ACTION_REPAIRS:
                        repairs += 1
                        history.append(assistant_turn(reply, round_reasoning, 12_000))
                        history.append({"role": "user", "content": (
                            'Your final answer was empty. Reply with {"final": "<summary>"} '
                            "describing the result, or continue with a tool call."
                        )})
                        continue
                    yield self._finish(
                        request, answer or _fallback_text("", activity), activity,
                        changed_files, thoughts, usage, started,
                        finish_reason=final_reason, rounds=step, step_limit=limit,
                        notice=final_notice, served_by=final_served_by)
                    return
                if plan:
                    history.append(assistant_turn(reply, round_reasoning))
                    history.append({"role": "user", "content": (
                        "Plan recorded. Continue with a tool call, update the plan, "
                        "or reply with the final answer."
                    )})
                    continue
                if repairs < MAX_ACTION_REPAIRS:
                    repairs += 1
                    history.append(assistant_turn(reply, round_reasoning, 12_000))
                    history.append({"role": "user", "content": (
                        'That JSON object did not contain a tool call, a plan, or a final '
                        'answer. Reply with {"tool": ..., "input": {...}}, {"calls": [...]}, '
                        '{"plan": [...]} or {"final": "..."} only. Put input keys directly '
                        'inside input; never wrap them in another input or arguments object.'
                    )})
                    continue
                yield self._finish(request, _fallback_text(last_reply, activity), activity,
                                   changed_files, thoughts, usage, started, rounds=step,
                                   step_limit=limit, notice=final_notice,
                                   served_by=final_served_by)
                return
            before_changed = len(changed_files)
            before_activity = len(activity)
            observations = yield from self._run_tools(
                request, calls, step, allowed, execute, signatures, activity,
                changed_files, read_cache, cache_lock, revision, cancelled)
            if len(changed_files) > before_changed:
                segment_changed = True
            for record in activity[before_activity:]:
                segment_activity.append({
                    "tool": record.get("tool"), "input": record.get("input"),
                    "ok": record.get("ok"),
                })
            if any(record.get("ok") and record.get("tool") in CHAT_WRITE_TOOLS
                   for record in activity[before_activity:]):
                segment_changed = True
            history.append(assistant_turn(reply, round_reasoning))
            history.append({"role": "user", "content": _observation_prompt(
                observations, spill=spill)})
        yield self._finish(
            request, _exhausted_text(request, activity, changed_files, limit), activity,
            changed_files, thoughts, usage, started, finish_reason="tool_limit",
            rounds=limit, step_limit=limit)

    def chat(self, config: dict | ChatSoloRequest) -> dict:
        """Run a Solo turn to completion and return the final result."""
        request = config if isinstance(config, ChatSoloRequest) else self.prepare(config)
        if not request.tools:
            return self.gateway.chat({
                **request.options, "model": request.model,
                "messages": request.messages,
                "system_prompt": request.system,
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

    def _capture_side_questions(self, request: ChatSoloRequest,
                                model_config: dict, history: list[dict]) -> None:
        """Store the frozen turn context for `/btw` side questions."""
        if self.side_questions is None or not request.chat_id:
            return
        try:
            self.side_questions.capture(request.chat_id, {
                "model": request.model,
                "model_name": request.model_name,
                "system_prompt": str(model_config.get("system_prompt") or ""),
                "messages": [
                    {"role": item.get("role"), "content": item.get("content")}
                    for item in history if item.get("role") in {"user", "assistant"}
                ],
                "tools": [tool.get("id") for tool in request.tools],
                "options": request.options,
            })
        except Exception:  # noqa: BLE001 - side questions must not disturb a chat turn
            pass

    # -- internals -------------------------------------------------------
    def _prepare_call(self, call: dict, step: int, index: int, allowed: dict,
                      signatures: dict[str, int]) -> dict:
        tool_id = str(call.get("tool") or "").strip()
        tool_input = call.get("input")
        resolved = resolve_tool_id(tool_id, allowed)
        if resolved:
            tool_id = resolved
        definition = allowed.get(tool_id) or {}
        tool_input = normalise_tool_arguments(
            tool_id, tool_input, definition.get("params"))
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
                        pending, timeout=0.2, return_when=FIRST_COMPLETED)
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
                                outcome = future.result(timeout=0.2)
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
                definition = next(
                    (tool for tool in request.tools
                     if str(tool.get("id") or tool.get("type") or "") == tool_id), {})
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
                    if (ok or attempts >= TOOL_ATTEMPTS
                            or not _retry_safe_tool(tool_id, tool_input, definition)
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
                step_limit: int = 0, notice: str = "", served_by: str = "") -> dict:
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
                "limit": step_limit or request.max_steps,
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
        if self.lessons is not None and request.chat_id:
            try:
                self.lessons.record_run(
                    request.chat_id,
                    status="completed" if finish_reason in {"stop", "length"} else "failed",
                    summary=str(reply or "")[:4_000],
                    session_id=request.chat_id,
                )
            except Exception:  # noqa: BLE001 - lessons must not fail a chat turn
                pass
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
    entry = {"role": message["role"], "content": str(message.get("content") or "")}
    reasoning = message.get("reasoning_content")
    if message["role"] == "assistant" and isinstance(reasoning, str) and reasoning:
        entry["reasoning_content"] = reasoning
    return entry


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return str(value)


def _retry_safe_tool(tool_id: str, arguments, definition=None) -> bool:
    """Whether retrying a failed tool call is safe (read-only or method-safe)."""
    if tool_id in WRITE_ABILITY_TYPES or tool_id in CHAT_WRITE_TOOLS:
        return False
    definition = definition if isinstance(definition, dict) else {}
    tool_type = str(definition.get("type") or tool_id)
    if tool_type in WRITE_ABILITY_TYPES:
        return False
    values = arguments if isinstance(arguments, dict) else {}
    if tool_type == "http.fetch":
        config = definition.get("config") if isinstance(definition.get("config"), dict) else {}
        method = str(values.get("method") or config.get("method") or "GET").upper()
        return method in {"GET", "HEAD", "OPTIONS"}
    if tool_type == "sqlite.query":
        config = definition.get("config") if isinstance(definition.get("config"), dict) else {}
        write = config.get("write")
        return not (write is True or str(write or "").strip().lower()
                    in {"1", "true", "yes", "on"})
    return tool_id in RETRY_SAFE_TOOLS or tool_type in RETRY_SAFE_TOOLS


def _instructions(system_prompt: str, access, tools=None,
                  max_chars: int | None = None) -> str:
    """The conversation instructions plus the Solo tool protocol.

    The protocol and catalogue are code-owned and stay intact; only the
    user-supplied instructions and workspace listing are trimmed to fit the
    caller's budget.
    """
    available = list(tools) if tools is not None else list(access.tools)
    if not available:
        guidance = tool_guidance(system_prompt, available, access.web, access.os_access,
                                 audience="solo", files=access.files)
        limit = max_chars if max_chars is not None else MAX_SOLO_SYSTEM_CHARS
        return guidance[:max(0, limit)]
    names = ", ".join(tool["id"] for tool in available)
    sections = [
        "Solo tool protocol. Reply with ONLY one JSON object and no other text:",
        '{"tool": "<tool id>", "input": {<input keys>}}',
        '{"calls": [{"tool": "<tool id>", "input": {...}}, ...]}',
        '{"final": "<the complete answer for the user>"}',
        ("Put input keys directly inside input, for example "
         '{"tool": "file.read", "input": {"path": "src/main.py"}}. Never wrap them '
         "in another input or arguments object; native tool calls pass those keys "
         "directly as arguments. Required keys are marked (required)."),
        f"Available tools: {names}.",
        tool_catalogue(available),
        ("Answer with a final object whenever you already know enough; call a tool only "
         "when its result is needed. Never claim a result you did not receive."),
    ]
    protocol = "\n\n".join(sections)
    limit = max_chars if max_chars is not None else max(
        0, MAX_SOLO_SYSTEM_CHARS - len(system_tail("")))
    note_only = tool_guidance("", available, access.web, access.os_access,
                              audience="solo", files=access.files)
    workspace_block = ""
    if access.workspace is not None:
        label = f"agent-workspace/files/chats/{access.workspace.name}"
        workspace_block = (
            f"Conversation workspace: {label}. File tool paths are relative to it.\n"
            f"Files:\n{workspace_map(access.workspace)}")
    workspace_room = max(0, limit - len(protocol) - len(note_only) - 4)
    if workspace_block and workspace_room > 120:
        if len(workspace_block) > workspace_room:
            workspace_block = workspace_block[:workspace_room].rstrip() + "\n…"
    else:
        workspace_block = ""
    prompt_room = max(0, limit - len(protocol) - len(note_only)
                      - (len(workspace_block) + 2 if workspace_block else 0) - 4)
    guidance = tool_guidance(system_prompt[:prompt_room] if system_prompt else "",
                             available, access.web, access.os_access,
                             audience="solo", files=access.files)
    parts = [guidance, protocol]
    if workspace_block:
        parts.append(workspace_block)
    return "\n\n".join(parts)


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


def _observation_json(value, limit: int, spill=None, field: str = "tool_output") -> str:
    """A valid JSON observation no longer than ``limit`` characters."""
    limit = max(1, int(limit or 1))
    if spill is not None:
        bounded = bounded_json(value, max(1, limit - 64), spill, field=field, label="chat")
        rendered = json.dumps(bounded, ensure_ascii=False)
        if len(rendered) <= limit:
            return rendered
        if isinstance(bounded, dict) and bounded.get("spill_id"):
            # Keep the spill handle inside the budget by shrinking only the
            # preview text; never drop the id the model needs to read the rest.
            preview = str(bounded.get("preview") or "")
            candidate = {**bounded, "preview": ""}
            if len(json.dumps(candidate, ensure_ascii=False)) <= limit:
                low, high = 0, len(preview)
                while low < high:
                    middle = (low + high + 1) // 2
                    candidate["preview"] = preview[:middle]
                    if len(json.dumps(candidate, ensure_ascii=False)) <= limit:
                        low = middle
                    else:
                        high = middle - 1
                candidate["preview"] = preview[:low]
                return json.dumps(candidate, ensure_ascii=False)
    rendered = json.dumps(json_safe(value, limit), ensure_ascii=False)
    if len(rendered) <= limit:
        return rendered
    return json.dumps({"truncated": True, "original_json_chars": len(rendered),
                       "preview": rendered[:max(0, limit - 160)]}, ensure_ascii=False)


def _observation_prompt(observations: list[dict], spill=None) -> str:
    envelope = new_envelope()
    if len(observations) == 1:
        item = observations[0]
        rendered = _observation_json(
            item["result"], OBSERVATION_CHARS - 160, spill=spill,
            field=f"tool:{item.get('tool') or 'tool'}")
        framed = envelope.wrap(f"tool:{item.get('tool') or 'tool'}", rendered)
        return (f"Tool result for {item['tool']}:\n{framed}\n\n"
                "Use another tool, or reply with the final answer.")
    # One user message carries every result, so share the gateway's message
    # budget instead of letting the first calls crowd out the later ones.
    per_result = max(500, (MAX_OBSERVATION_TOTAL_CHARS - 700) // max(1, len(observations)))
    limit = min(OBSERVATION_CHARS, per_result)
    blocks = []
    for item in observations:
        rendered = _observation_json(
            item["result"], limit, spill=spill,
            field=f"tool:{item.get('tool') or 'tool'}")
        status = "returned" if item["ok"] else "failed"
        blocks.append(f"{item['tool']} {status}:\n{rendered}")
    framed = envelope.wrap("tool_results", "\n\n".join(blocks))
    return ("Tool results:\n\n" + framed +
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


def _solo_progress(activity: list[dict], changed: bool, plan: bool) -> bool:
    """Whether a Solo segment did real work and may roll its budget forward."""
    if changed or plan:
        return True
    successes: dict[str, int] = {}
    for record in activity:
        if not record.get("ok"):
            continue
        key = json.dumps({"tool": record.get("tool"), "input": record.get("input")},
                         sort_keys=True, default=str)
        successes[key] = successes.get(key, 0) + 1
    return any(count <= 2 for count in successes.values())


def _exhausted_text(request: ChatSoloRequest, activity: list[dict],
                    changed_files: list[str], limit: int | None = None) -> str:
    rounds = request.max_steps if limit is None else limit
    lines = [
        f"I used all {rounds} tool rounds without reaching a final answer.",
        "",
        "The tool activity is in the card below. Ask a narrower follow-up to continue.",
    ]
    if activity:
        lines.append(f"Last tool: {activity[-1].get('label') or activity[-1].get('tool')}.")
    if changed_files:
        lines.append("Files changed: " + ", ".join(changed_files[:8]))
    return "\n".join(lines)


def _timeout_text(request: ChatSoloRequest, activity: list[dict],
                  changed_files: list[str], seconds: float | None = None) -> str:
    budget = request.max_seconds if seconds is None else seconds
    lines = [
        f"I stopped after {budget:.0f} seconds without reaching a final answer.",
        "The tool activity is in the card below; ask a follow-up to continue.",
    ]
    if activity:
        lines.append(f"Last tool: {activity[-1].get('label') or activity[-1].get('tool')}.")
    if changed_files:
        lines.append("Files changed: " + ", ".join(changed_files[:8]))
    return "\n".join(lines)


def _cancelled_event(activity: list[dict], changed_files: list[str],
                     request: ChatSoloRequest, rounds: int = 0,
                     limit: int | None = None) -> dict:
    return event_value({
        "type": "error",
        "error": "Chat stopped before the answer was finished",
        "code": "cancelled",
        "tools": {"calls": activity[:MAX_ACTIVITY_CALLS],
                  "changed_files": changed_files,
                  "rounds": rounds, "limit": limit or request.max_steps},
    })


def _error_event(activity: list[dict], changed_files: list[str],
                 request: ChatSoloRequest, rounds: int, limit: int,
                 failure: Exception) -> dict:
    """Report a provider failure without losing the tool activity already done."""
    return event_value({
        "type": "error",
        "error": str(failure) or type(failure).__name__,
        "code": str(getattr(failure, "code", "") or "upstream_error"),
        "tools": {"calls": activity[:MAX_ACTIVITY_CALLS],
                  "changed_files": changed_files,
                  "rounds": rounds, "limit": limit or request.max_steps},
    })
