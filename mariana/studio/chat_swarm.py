"""Chat's swarm mode: one conversation turn answered by a leader-led team.

Each conversation owns a small tool workspace under
``agent-workspace/files/chats/<chat-id>``.  Members may inspect it with the
read-only file tools (and, when the user turns it on, edit files or fetch public
web pages).  The saved conversation is the briefing and the newest user message
is the goal; members reason in parallel, may exchange addressed messages and
share a blackboard, and the leader's synthesis becomes the assistant reply.
This module owns request validation, the streaming bridge between the swarm
coordinator and Chat's server-sent events, and the compact summary that is
stored with the reply so the agent card survives a reload.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..agents.aml import MAX_SWARM_AGENTS, SWARM_STRATEGIES
from ..agents.permissions import normalize_policy
from ..agents.spill import SpillStore
from ..agents.swarm import (
    AUTONOMOUS_MAX_SECONDS, AUTONOMOUS_MAX_STEPS, SwarmCoordinator, SwarmLimits,
    snapshot_due,
)
from ..agents.untrusted import system_tail
from ..workspace import chat_files_path
from . import documents as document_lib
from .chat_tools import (
    CHAT_ID_PATTERN,
    MAX_REPLY_CHARS,
    MAX_SYSTEM_CHARS,
    accepted_executor_options,
    apply_tool_rag,
    event_value as _event_value,
    chat_messages as _messages,
    os_access_enabled,
    resolve_tool_access,
    tool_definitions,
    tool_executor as _executor,
    tool_guidance as _guidance,
    workspace_map as _workspace_map,
)
from .errors import BadRequestError, ConflictError, NotFoundError
from .sandbox import sandbox_policy
from .validation import choice, flag, number, text

# Kept for callers that imported the helper before it moved to ``chat_tools``.
_tool_definitions = tool_definitions

DEFAULTS = SwarmLimits()
MAX_CONCURRENT_SWARMS = 3
# Long web research needs a bigger ceiling than the old five minutes.  These are
# the hard bounds; the UI exposes them as Standard, Deep research and Extended.
MAX_RESEARCH_SECONDS = 1_800.0
MAX_RESEARCH_STEPS = 24
MAX_GOAL_CHARS = 12_000
MAX_BRIEFING_CHARS = 12_000
MAX_BRIEFING_TURN_CHARS = 4_000
MAX_WARNINGS = 8
# The preview panel holds one file source at a time; keep the read bounded.
MAX_PREVIEW_BYTES = 1_000_000
MAX_PREVIEW_CHARS = 200_000
MAX_PREVIEW_IMAGE_BYTES = 2_000_000
MAX_DOCUMENT_PREVIEW_URL_BYTES = 4_000_000


def _workspace_version(info) -> int:
    """A JavaScript-safe file version derived from the nanosecond mtime.

    ``st_mtime_ns`` is about 1.7e18 today, above ``Number.MAX_SAFE_INTEGER``,
    so JSON parsing in the browser rounds it and an optimistic save can never
    match.  Microseconds stay exact for centuries and remain unique enough for
    the version-conflict check.
    """
    return max(1, int(info.st_mtime_ns) // 1_000)
_END = object()
_TOP_HEADING = re.compile(
    r"^(?:top|key|main|lead|headlines?|findings|results?)\b", re.IGNORECASE)
_DIGEST_PREFIX = re.compile(r"^[#>*_•\s-]+")
_DIGEST_MARKER = re.compile(r"^(?:[-*•]|\d+[.)])\s+")

@dataclass
class ChatSwarmRequest:
    """A validated Chat swarm request, ready for :class:`SwarmCoordinator`."""

    model: str
    model_name: str
    leader_model: str
    goal: str
    briefing: str
    system: str
    strategy: str
    rounds: int
    limits: SwarmLimits
    ipc: bool
    memory: bool
    tools: list[dict]
    workspace: Path | None
    allow_write: bool
    web: bool
    os_access: bool
    permissions: dict = field(default_factory=dict)
    skills: str = ""
    chat_id: str = ""
    autonomous: bool = False
    messages: list[dict] = field(default_factory=list)


class _SwarmJob:
    """One running swarm: its event queue, finish flag and cancellation flag."""

    def __init__(self, cancelled: threading.Event):
        self.cancelled = cancelled
        self.events: queue.Queue = queue.Queue()
        self.finished = threading.Event()


class ChatSwarm:
    """Validate and run Chat agent swarms, with per-conversation tools."""

    def __init__(self, root: Path, gateway, settings=None, skills=None,
                 traffic=None, approvals=None, shells=None, side_questions=None,
                 lessons=None, custom_tools=None, mcp=None, missions=None, remote=None):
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
        self.missions = missions
        self.remote = remote
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._lock = threading.Lock()
        self._jobs: set[_SwarmJob] = set()

    @property
    def os_access(self) -> bool:
        """Server-wide opt-in for shell commands and local-network fetches."""
        return os_access_enabled(self._settings)

    # -- validation ------------------------------------------------------
    def prepare(self, config: dict) -> ChatSwarmRequest:
        """Return a normalised request or raise a boundary error."""
        if not isinstance(config, dict):
            raise BadRequestError("A swarm request must be a JSON object")
        messages = _messages(
            config, purpose="a swarm",
            last_error="The last message must be from you before a swarm can run")
        model = text(config, "model", "", 200)
        if not model:
            raise BadRequestError("Choose a model before starting a swarm")
        entry, _ = self.gateway.prepare({"model": model, "messages": messages})
        leader_model = text(config, "leader_model", "", 200)
        if leader_model:
            leader_entry, _ = self.gateway.prepare(
                {"model": leader_model, "messages": messages})
            leader_model = str(leader_entry.get("id") or leader_model)
        system_prompt = text(config, "system_prompt", "", MAX_SYSTEM_CHARS)
        try:
            loaded_skills = self.skills.index() if self.skills is not None else ""
        except Exception:  # noqa: BLE001 - a broken skill must not block a swarm
            loaded_skills = ""
        os_access = self.os_access
        access = resolve_tool_access(config, self.root, os_access=os_access,
                                     skills=bool(loaded_skills))
        try:
            settings = self._settings()
        except Exception:  # noqa: BLE001 - a settings failure keeps the safe default
            settings = {}
        permissions = normalize_policy(
            settings.get("tool_permissions") if isinstance(settings, dict) else None)
        query = next((str(message.get("content") or "") for message in reversed(messages)
                      if message.get("role") == "user"), "")
        chat_id = text(config, "chat_id", "", 64).strip()
        base_tools = list(access.tools)
        if self.custom_tools is not None and base_tools:
            try:
                base_tools.extend(self.custom_tools.catalog())
            except Exception:  # noqa: BLE001 - a broken custom tool must not block a swarm
                pass
        if self.mcp is not None and base_tools:
            try:
                base_tools.extend(self.mcp.tools())
            except Exception:  # noqa: BLE001 - a broken MCP server must not block a swarm
                pass
        tools = apply_tool_rag(base_tools, query, self._settings)
        lessons_text = ""
        if self.lessons is not None:
            try:
                lessons_text = self.lessons.inject(chat_id, query)
            except Exception:  # noqa: BLE001 - lessons must not block a swarm
                lessons_text = ""
        workspace = access.workspace
        autonomous = flag(config, "autonomous", False)
        strategy = choice(config, "strategy", "auto", SWARM_STRATEGIES)
        max_agents = number(config, "max_agents", 16, 1, MAX_SWARM_AGENTS)
        max_steps = number(
            config, "max_steps", 64 if autonomous else 12, 1,
            AUTONOMOUS_MAX_STEPS if autonomous else MAX_RESEARCH_STEPS)
        rounds = number(config, "rounds", 1, 0, DEFAULTS.max_rounds)
        max_seconds = number(
            config, "max_seconds", 3600.0 if autonomous else 300.0, 20.0,
            AUTONOMOUS_MAX_SECONDS if autonomous else MAX_RESEARCH_SECONDS, float)
        limits = SwarmLimits(
            max_agents=max_agents,
            max_steps=max_steps,
            max_rounds=rounds,
            max_seconds=float(max_seconds),
            autonomous=autonomous,
            max_messages=min(1_000, max(160, max_agents * 8)),
            max_message_chars=2_000,
            max_memory_entries=min(1_000, max(60, max_agents * 6)),
            max_memory_chars=min(100_000, max(6_000, max_agents * 1_500)),
            max_observation_chars=8_000,
            max_prompt_chars=32_000,
            max_output_chars=6_000,
            max_context_chars=400_000,
            max_agent_context_chars=96_000,
            max_context_item_chars=32_000,
            max_model_concurrency=max(8, min(64, max_agents)),
            max_tool_concurrency=max(16, min(128, max_agents * 2)),
            max_reviews=min(40, max(4, max_agents * 2)),
        )
        with self._lock:
            if len(self._jobs) >= MAX_CONCURRENT_SWARMS:
                raise ConflictError(
                    f"At most {MAX_CONCURRENT_SWARMS} Chat swarms can run at once; "
                    "wait for one to finish or stop it before starting another"
                )
        return ChatSwarmRequest(
            model=str(entry.get("id") or model),
            model_name=str(entry.get("name") or model),
            leader_model=leader_model,
            goal=_goal(messages),
            briefing=_briefing(messages[:-1], system_prompt, workspace, tools),
            system=system_tail(
                _guidance(system_prompt, tools, access.web, os_access,
                          files=access.files)
                + ("\n\nAutonomous mode: finish the task without asking the user. "
                   "Make safe assumptions, keep making concrete progress with the "
                   "available tools, verify the result and only then synthesise the "
                   "final answer. Do not repeat identical calls or restart finished work."
                   if autonomous else "")
                + ("\n\n" + loaded_skills if loaded_skills else "")
                + ("\n\n" + lessons_text if lessons_text else "")),
            strategy=strategy,
            rounds=rounds,
            limits=limits,
            ipc=flag(config, "ipc", True),
            memory=flag(config, "memory", True),
            tools=tools,
            workspace=workspace,
            allow_write=access.allow_write,
            web=access.web,
            os_access=os_access,
            permissions=permissions,
            skills=loaded_skills,
            chat_id=chat_id,
            autonomous=autonomous,
            messages=messages,
        )

    def _workspace_file(self, chat_id: str, relative: str) -> tuple[Path, Path, str]:
        """Resolve one conversation workspace file without escaping its root."""
        chat_id = str(chat_id or "")
        if not CHAT_ID_PATTERN.fullmatch(chat_id):
            raise BadRequestError("Invalid conversation id; open the conversation again")
        root = chat_files_path(self.root, chat_id, create=False).resolve()
        if not root.is_dir():
            raise NotFoundError("This conversation has no workspace files yet")
        raw = str(relative or "").strip().replace("\\", "/")
        if not raw:
            raise BadRequestError("A file path is required")
        if "\x00" in raw:
            raise BadRequestError("That path contains an invalid character")
        path = (root / raw).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            raise BadRequestError(
                "That path is outside the conversation workspace; use a relative path") from None
        if not path.is_file():
            raise NotFoundError(f"File not found: {raw}")
        return root, path, raw

    def document_source(self, chat_id: str, relative: str) -> dict:
        """Load one conversation workspace file as bytes for document editing."""
        root, path, raw = self._workspace_file(chat_id, relative)
        try:
            info = path.stat()
        except OSError:
            raise NotFoundError(f"File not found: {raw}") from None
        if info.st_size > document_lib.MAX_DOCUMENT_EDIT_BYTES:
            raise BadRequestError(
                f"{path.name} is {info.st_size // 1_000_000} MB; document edits load up to "
                f"{document_lib.MAX_DOCUMENT_EDIT_BYTES // 1_000_000} MB")
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise BadRequestError(f"{path.name} could not be read: {error}") from None
        return {
            "path": path.relative_to(root).as_posix(),
            "name": path.name,
            "data": payload,
            "bytes": len(payload),
            "version": _workspace_version(info),
            "mime": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        }

    def save_file(self, chat_id: str, body: dict) -> dict:
        """Save an accepted document or Mermaid edit into the conversation workspace."""
        if not isinstance(body, dict):
            raise BadRequestError("A file save must be a JSON object")
        relative = str(body.get("path") or "").strip()
        if not relative:
            raise BadRequestError("A file path is required to save a workspace file")
        root, path, raw = self._workspace_file(chat_id, relative)
        try:
            info = path.stat()
        except OSError:
            raise NotFoundError(f"File not found: {raw}") from None
        expected = body.get("expected_version")
        if expected is not None and str(expected) != str(_workspace_version(info)):
            raise ConflictError(
                f"{path.name} changed in the workspace; discard this preview or reload before saving")
        if isinstance(body.get("data_url"), str):
            try:
                payload, mime = document_lib.decode_data_url(
                    body["data_url"], limit=document_lib.MAX_DOCUMENT_EDIT_BYTES)
            except document_lib.DocumentError as error:
                raise BadRequestError(str(error)) from None
            if not document_lib.is_document(path.name, mime, payload):
                raise BadRequestError(
                    "Only document files (PDF, DOCX, XLSX, PPTX, ODT, ODS, ODP, RTF or EPUB) "
                    "can be saved as binary workspace documents")
        elif isinstance(body.get("content"), str):
            payload = body["content"].encode("utf-8")
            if len(payload) > document_lib.MAX_DOCUMENT_EDIT_BYTES:
                raise BadRequestError("The saved file is too large for the conversation workspace")
        else:
            raise BadRequestError("Provide content or a document data URL to save")
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            temporary.write_bytes(payload)
            os.replace(temporary, path)
        except OSError as error:
            raise BadRequestError(f"{path.name} could not be saved: {error}") from None
        finally:
            temporary.unlink(missing_ok=True)
        return {"file": self.read_file(chat_id, path.relative_to(root).as_posix())}

    def read_file(self, chat_id: str, relative: str) -> dict:
        """Read one file from a conversation workspace for the Chat preview panel.

        The response is a bounded preview record: UTF-8 text or source, a data
        URL for a bitmap image, or the normalised block model for common
        documents (PDF, DOCX, XLSX, PPTX, ODT, ODS, ODP, RTF, EPUB).  The path
        is resolved inside the conversation workspace, so a request cannot
        escape it.
        """
        root, path, raw = self._workspace_file(chat_id, relative)
        try:
            stat = path.stat()
        except OSError:
            raise NotFoundError(f"File not found: {raw}") from None
        size = stat.st_size
        name = path.name
        suffix = path.suffix.lower().lstrip(".")
        mime = mimetypes.guess_type(name)[0] or "text/plain"
        bitmap = mime.startswith("image/") and mime != "image/svg+xml"
        record = {
            "path": path.relative_to(root).as_posix(),
            "name": name,
            "bytes": size,
            "version": _workspace_version(stat),
            "mime": mime,
            "language": suffix,
            "kind": "image" if bitmap else "text",
            "truncated": False,
        }
        if bitmap:
            if size > MAX_PREVIEW_IMAGE_BYTES:
                raise BadRequestError(
                    f"{name} is {size // 1_000_000} MB; image previews load up to "
                    f"{MAX_PREVIEW_IMAGE_BYTES // 1_000_000} MB")
            try:
                payload = path.read_bytes()
            except OSError:
                raise BadRequestError(f"{name} could not be read; try again") from None
            record["data_url"] = (f"data:{mime};base64,"
                                  + base64.b64encode(payload).decode("ascii"))
            return record
        if document_lib.is_document(name, mime):
            if size > document_lib.MAX_DOCUMENT_BYTES:
                raise BadRequestError(
                    f"{name} is {size // 1_000_000} MB; document previews load up to "
                    f"{document_lib.MAX_DOCUMENT_BYTES // 1_000_000} MB")
            try:
                payload = path.read_bytes()
            except OSError:
                raise BadRequestError(f"{name} could not be read; try again") from None
            detected = document_lib.document_mime(name, mime, payload)
            model = document_lib.parse_document(payload, name, detected)
            record.update({
                "kind": "document",
                "render": "document",
                "mime": detected,
                "language": model.get("format", suffix),
                "document": model,
            })
            if size <= MAX_DOCUMENT_PREVIEW_URL_BYTES:
                record["data_url"] = document_lib.encode_data_url(payload, detected)
            return record
        try:
            with path.open("rb") as handle:
                payload = handle.read(MAX_PREVIEW_BYTES)
        except OSError:
            raise BadRequestError(f"{name} could not be read; try again") from None
        if b"\x00" in payload[:4096]:
            raise BadRequestError(
                f"{name} is binary; the Chat preview shows text, code, images and documents")
        content = payload.decode("utf-8", errors="replace")
        record["content"] = content[:MAX_PREVIEW_CHARS]
        record["truncated"] = size > len(payload) or len(content) > MAX_PREVIEW_CHARS
        if path.suffix.lower() in {".mmd", ".mermaid"}:
            record["render"] = "mermaid"
        return record

    # -- streaming -------------------------------------------------------
    def stream(self, config: dict | ChatSwarmRequest,
               cancelled: threading.Event | None = None):
        """Yield swarm events; progress events may carry a ``snapshot``.

        The last event is ``done`` with the synthesised reply, or ``error`` when
        the swarm could not finish.  ``None`` is yielded while idle so the
        transport can keep the connection alive and notice a disconnect.
        """
        request = config if isinstance(config, ChatSwarmRequest) else self.prepare(config)
        cancelled = cancelled or threading.Event()
        job = _SwarmJob(cancelled)
        worker = threading.Thread(
            target=self._run, args=(job, request),
            name=f"chat-swarm-{uuid.uuid4().hex[:8]}", daemon=True,
        )
        with self._lock:
            if len(self._jobs) >= MAX_CONCURRENT_SWARMS:
                raise ConflictError(
                    f"At most {MAX_CONCURRENT_SWARMS} Chat swarms can run at once; "
                    "wait for one to finish or stop it before starting another"
                )
            self._jobs.add(job)
        try:
            worker.start()
            while True:
                try:
                    event = job.events.get(timeout=2.0)
                except queue.Empty:
                    if job.finished.is_set() and job.events.empty():
                        return
                    yield None
                    continue
                if event is _END:
                    return
                yield event
        finally:
            cancelled.set()
            with self._lock:
                self._jobs.discard(job)

    def close(self) -> None:
        """Cancel every running Chat swarm; called from ``Studio.close()``."""
        with self._lock:
            jobs = list(self._jobs)
            self._jobs.clear()
        for job in jobs:
            job.cancelled.set()

    # -- worker ----------------------------------------------------------
    def _run(self, job: _SwarmJob, request: ChatSwarmRequest) -> None:
        state = {"coordinator": None, "snapshot_at": 0.0}

        def on_event(kind: str, **fields) -> None:
            payload = {"type": kind, **fields}
            coordinator = state["coordinator"]
            now = time.monotonic()
            if (coordinator is not None and kind != "swarm_agent_delta"
                    and snapshot_due(kind, state["snapshot_at"], now)):
                try:
                    payload["snapshot"] = coordinator.snapshot()
                    state["snapshot_at"] = now
                except Exception:  # noqa: BLE001 - progress must not stop a swarm
                    pass
            job.events.put(_event_value(payload))

        try:
            skill_options = {"skills": self.skills} if self.skills is not None else {}
            spill = SpillStore(self.root, f"chat/{request.chat_id or 'swarm'}")
            executor_options = {
                **skill_options,
                "traffic": self.traffic, "approvals": self.approvals,
                "shells": self.shells, "spill": spill,
                "sandbox": sandbox_policy(self._settings),
                "owner": request.chat_id or "chat-swarm", "chat_id": request.chat_id,
                "custom_tools": self.custom_tools, "mcp": self.mcp,
                "remote": self.remote, "autonomous": request.autonomous,
            }
            if self.side_questions is not None and request.chat_id:
                try:
                    history = [
                        {"role": item.get("role"), "content": item.get("content")}
                        for item in request.messages
                        if item.get("role") in {"user", "assistant"}
                    ] or [{"role": "user", "content": request.goal}]
                    self.side_questions.capture(request.chat_id, {
                        "model": request.model, "model_name": request.model_name,
                        "system_prompt": request.system,
                        "messages": history,
                        "tools": [tool.get("id") for tool in request.tools],
                    })
                except Exception:  # noqa: BLE001 - side questions must not stop a swarm
                    pass
            coordinator = SwarmCoordinator(
                gateway=self.gateway,
                swarm_id=f"chat-swarm-{uuid.uuid4().hex[:10]}",
                goal=request.goal,
                model=request.model,
                leader_model=request.leader_model,
                system=request.system,
                tools=request.tools,
                executor=(_executor(self.root, request.workspace, request.tools,
                                    job.cancelled, request.os_access,
                                    run_id="chat-swarm",
                                    permissions=request.permissions,
                                    **accepted_executor_options(_executor, executor_options))
                          if request.tools else None),
                limits=request.limits,
                allow_write=request.allow_write,
                allow_os_access=request.os_access,
                allow_ipc=request.ipc,
                shared_memory=request.memory,
                dry_run=False,
                on_event=on_event,
                cancelled=job.cancelled.is_set,
                briefing=request.briefing,
                workspace=request.workspace,
            )
            state["coordinator"] = coordinator
            result = coordinator.run(
                agents=None, strategy=request.strategy, rounds=request.rounds)
            if self.missions is not None:
                try:
                    self.missions.save(
                        coordinator.id, coordinator.export_state(),
                        meta={"chat_id": request.chat_id,
                              "goal": request.goal[:200]})
                except Exception:  # noqa: BLE001 - archiving must not fail a swarm
                    pass
            if self.lessons is not None and request.chat_id:
                try:
                    findings = result.get("findings")
                    if not isinstance(findings, list):
                        mission_value = result.get("mission")
                        mission = mission_value if isinstance(mission_value, dict) else {}
                        criteria = mission.get("criteria")
                        findings = criteria if isinstance(criteria, list) else None
                    self.lessons.record_run(
                        request.chat_id,
                        status="completed" if result.get("ok") else "failed",
                        summary=str(result.get("final") or "")[:4000],
                        findings=findings if isinstance(findings, list) else None,
                        session_id=request.chat_id,
                        error=str(result.get("error") or "")[:600])
                except Exception:  # noqa: BLE001 - lessons must not fail a swarm
                    pass
            summary = _summary(result)
            summary["tools"] = [tool["id"] for tool in request.tools]
            if result.get("ok"):
                done = _done(request, result, summary)
                bounded = _event_value({"type": "done", **done})
                if isinstance(bounded, dict):
                    # Like Solo, the answer uses the stored-message ceiling rather
                    # than the generic per-field event cap.
                    bounded["reply"] = str(done.get("reply") or "")[:MAX_REPLY_CHARS]
                job.events.put(bounded)
            else:
                job.events.put(_event_value({
                    "type": "error",
                    "error": str(result.get("error") or "The swarm failed"),
                    "code": "swarm_failed",
                    "swarm": summary,
                }))
        except Exception as failure:  # noqa: BLE001 - the stream reports failures in band
            job.events.put(_event_value({
                "type": "error",
                "error": str(failure) or type(failure).__name__,
                "code": "swarm_error",
            }))
        finally:
            job.events.put(_END)
            job.finished.set()


def _goal(messages: list[dict]) -> str:
    return messages[-1]["content"].strip()[:MAX_GOAL_CHARS]


def _briefing(history: list[dict], system_prompt: str,
              workspace: Path | None, tools: list[dict]) -> str:
    """Turn earlier conversation turns and the workspace into the shared briefing.

    The newest turns are kept first when the briefing budget is tight; an older
    turn is dropped rather than silently cutting off the latest context.
    """
    fixed = []
    if system_prompt:
        fixed.append(f"Conversation system prompt:\n{system_prompt[:3_000]}")
    if tools and workspace is not None:
        label = f"agent-workspace/files/chats/{workspace.name}"
        listing = _workspace_map(workspace)[:2_500]
        fixed.append(
            f"Conversation workspace: {label}. File tool paths are relative to it.\n"
            f"Files:\n{listing}"
        )
        fixed.append(
            "Use file.list or file.tree to confirm what exists before reading. Never invent a "
            "path or claim a tool result you did not receive."
        )
    tail = []
    if not tools:
        tail.append(
            "This is a text-only Chat conversation. There is no project workspace and no tools: "
            "work from the conversation text alone, never emit a tool call, and never claim to "
            "read, run or change anything."
        )
    heading = "Conversation so far:\n"
    used = len("\n\n".join(fixed + [heading] + tail))
    kept: list[str] = []
    for message in reversed(history[-12:]):
        if message.get("role") not in {"user", "assistant"}:
            continue
        speaker = "User" if message["role"] == "user" else "Assistant"
        line = f"{speaker}: {str(message.get('content') or '')[:MAX_BRIEFING_TURN_CHARS]}"
        separator = 2 if kept else 0
        remaining = MAX_BRIEFING_CHARS - used - separator
        if remaining <= 40:
            break
        if len(line) > remaining:
            line = line[:max(1, remaining - 1)].rstrip() + "…"
        kept.append(line)
        used += len(line) + separator
        if len(line) < len(f"{speaker}: ") + 1:
            break
    sections = list(fixed)
    if kept:
        sections.append(heading + "\n\n".join(reversed(kept)))
    sections.extend(tail)
    return "\n\n".join(sections)[:MAX_BRIEFING_CHARS]


def _digest(value: str, limit: int = 240) -> str:
    """One-line gist of an agent hand-off: its headline, not its whole log."""
    lines = [line.strip() for line in str(value or "").splitlines() if line.strip()]
    if not lines:
        return ""
    start = 0
    for index, line in enumerate(lines):
        if _TOP_HEADING.match(_DIGEST_PREFIX.sub("", line)):
            start = index + 1
            break
    candidate = ""
    for line in lines[start:]:
        cleaned = _DIGEST_MARKER.sub("", _DIGEST_PREFIX.sub("", line)).strip()
        if not cleaned or set(cleaned) <= set("-=—_* "):
            continue
        candidate = cleaned
        break
    if not candidate:
        candidate = " ".join(lines)
    candidate = " ".join(candidate.split())
    headline, separator, _rest = candidate.partition(" — ")
    if separator and len(headline) >= 32:
        candidate = headline
    if len(candidate) > limit:
        cut = candidate[:limit]
        space = cut.rfind(" ")
        if space > limit // 2:
            cut = cut[:space]
        candidate = cut.rstrip(" ,;:.-") + "…"
    return candidate


def _reply_text(result: dict) -> str:
    """The assistant reply: a clean report when the leader could not synthesise."""
    final = str(result.get("final") or "").strip()
    if not result.get("assembled"):
        return final or "The swarm produced no output."
    agents = [item for item in result.get("agents") or [] if isinstance(item, dict)]
    delivered = [item for item in agents if str(item.get("output") or "").strip()]
    missing = [item for item in agents if not str(item.get("output") or "").strip()]
    timed_out = bool(result.get("timed_out"))
    outcome = ("**Time limit reached.**" if timed_out
               else "**The leader could not synthesise this run.**")
    if agents:
        noun = "agent" if len(agents) == 1 else "agents"
        count = f"{len(delivered)} of {len(agents)} {noun} delivered findings"
        lead = (f"{outcome} {count} before the deadline; the leader ran out of time "
                "to combine them." if timed_out else
                f"{outcome} {count}.")
    else:
        lead = outcome
    lines = [lead]
    if delivered:
        lines += ["", "**Delivered**"]
        for item in delivered:
            label = " ".join(str(item.get("label") or item.get("id") or "Agent").split())[:80]
            digest = _digest(str(item.get("output") or ""))
            lines.append(f"- **{label}** — {digest or 'delivered findings'}")
    if missing:
        lines += ["", "**Not delivered**"]
        for item in missing:
            label = " ".join(str(item.get("label") or item.get("id") or "Agent").split())[:80]
            reason = " ".join(str(item.get("error") or "").split())[:200]
            if not reason:
                reason = ("no output before the deadline" if timed_out
                          else "no findings were recorded")
            lines.append(f"- **{label}** — {reason}")
    lines += ["", "Each agent's hand-off and sources are in the agent card below."]
    lines.append(("Raise Research depth in Settings for a longer run, or ask a follow-up "
                  "to continue from this work."
                  if timed_out else
                  "Ask a follow-up to have these findings compiled."))
    return "\n".join(lines)


def _done(request: ChatSwarmRequest, result: dict, summary: dict) -> dict:
    """The terminal event Chat's reply path understands."""
    usage = dict(result.get("usage") or {})
    elapsed = float(result.get("elapsed") or 0.0)
    completion = int(usage.get("completion_tokens") or 0)
    payload = {
        "reply": _reply_text(result),
        "kind": "Swarm",
        "model": request.model,
        "model_name": request.model_name,
        "usage": usage,
        "elapsed": elapsed,
        "finish_reason": "stop",
        "swarm": summary,
    }
    if completion and elapsed > 0:
        payload["tokens_per_second"] = completion / elapsed
    warnings = [str(item).strip() for item in summary.get("warnings") or []
                if str(item).strip()]
    notes = []
    if warnings and not result.get("assembled"):
        first = warnings[0]
        note = first if len(first) <= 180 else first[:177].rstrip(" ,;:.") + "…"
        if len(warnings) > 1:
            note += f" (+{len(warnings) - 1} more in the agent card)"
        notes.append(note)
    changed = [str(item) for item in summary.get("changed_files") or [] if item]
    if changed:
        notes.append("Files changed: " + ", ".join(changed[:8]))
    if notes:
        payload["notice"] = " · ".join(notes)[:400]
    return payload


def _summary(result: dict) -> dict:
    """Keep the parts of a swarm result that the Chat card can render later."""
    agents = []
    for item in (result.get("agents") or [])[:MAX_SWARM_AGENTS]:
        if not isinstance(item, dict):
            continue
        started, ended = item.get("started"), item.get("ended")
        agents.append({
            "agent": item.get("id") or item.get("agent"),
            "label": str(item.get("label") or item.get("id") or "Agent")[:80],
            "role": str(item.get("role") or "")[:40],
            "lead": str(item.get("lead") or "")[:48],
            "task": str(item.get("task") or "")[:2_000],
            "status": str(item.get("status") or "queued")[:20],
            "ok": item.get("status") == "done",
            "output": str(item.get("output") or "")[:6_000],
            "summary": str(item.get("summary") or "")[:600],
            "error": str(item.get("error") or "")[:600],
            "score": item.get("score"),
            "version": item.get("version"),
            "steps": item.get("steps"),
            "plan": item.get("plan") if isinstance(item.get("plan"), list) else [],
            "depends_on": [str(value)[:48] for value in (item.get("depends_on") or [])[:12]
                           if value],
            "tool_retries": int(item.get("tool_retries") or 0),
            "context_granted": int(item.get("context_granted") or 0),
            "elapsed": (round(ended - started, 2)
                        if isinstance(started, (int, float)) and isinstance(ended, (int, float))
                        else None),
            "usage": dict(item.get("usage") or {}),
        })
    reviews = []
    for item in (result.get("reviews") or [])[-12:]:
        if not isinstance(item, dict):
            continue
        issues = item.get("issues") if isinstance(item.get("issues"), list) else []
        suggestions = (item.get("suggestions")
                       if isinstance(item.get("suggestions"), list) else [])
        reviews.append({
            "round": item.get("round"),
            "reviewer": item.get("reviewer"),
            "target": item.get("target"),
            "score": item.get("score"),
            "issues": [str(value)[:300] for value in issues[:4]],
            "suggestions": [str(value)[:300] for value in suggestions[:4]],
            "summary": str(item.get("summary") or "")[:400],
        })
    memory = []
    for item in (result.get("blackboard") or [])[-20:]:
        if not isinstance(item, dict):
            continue
        memory.append({
            "key": str(item.get("key") or "")[:80],
            "value": item.get("value"),
            "version": item.get("version"),
            "author": item.get("author"),
        })
    mission_value = result.get("mission")
    mission = mission_value if isinstance(mission_value, dict) else {}
    return {
        "id": result.get("swarm"),
        "status": "completed" if result.get("ok") else "failed",
        "ok": bool(result.get("ok")),
        "strategy": result.get("strategy"),
        "round": result.get("round"),
        "rounds": result.get("requested_rounds"),
        "leader": result.get("leader"),
        "model": result.get("model"),
        "summary": str(result.get("summary") or "")[:1_000],
        "final": str(result.get("final") or "")[:8_000],
        "assembled": bool(result.get("assembled")),
        "agents": agents,
        "reviews": reviews,
        "review_count": int(result.get("review_count") or len(result.get("reviews") or [])),
        "messages": int(result.get("messages") or 0),
        "memory": memory,
        "memory_count": int(result.get("blackboard_count") or len(memory)),
        "context": result.get("context") if isinstance(result.get("context"), dict) else {},
        "context_items": int(result.get("context_items") or 0),
        "usage": dict(result.get("usage") or {}),
        "cache": dict(result.get("cache") or {}),
        "elapsed": result.get("elapsed") or 0.0,
        "timed_out": bool(result.get("timed_out")),
        "warnings": [str(item)[:400] for item in (result.get("warnings") or [])[:MAX_WARNINGS]],
        "changed_files": [str(item)[:400]
                          for item in (result.get("changed_files") or [])[:20]],
        "verification": [
            {"command": str(item.get("command") or "")[:300],
             "kind": str(item.get("kind") or "test")[:40],
             "ok": item.get("ok") is not False,
             "output": str(item.get("output") or "")[:600]}
            for item in (result.get("verification") or [])[:6]
            if isinstance(item, dict)
        ],
        "verified": bool(result.get("verified")),
        "conflicts": [item for item in (result.get("conflicts") or [])[:6]
                      if isinstance(item, dict)],
        "coding": result.get("coding") if isinstance(result.get("coding"), dict) else {},
        "todos": result.get("todos") if isinstance(result.get("todos"), dict) else {},
        "graph": result.get("graph") if isinstance(result.get("graph"), dict) else {},
        "trace": result.get("trace") if isinstance(result.get("trace"), dict) else {},
        "timeline": result.get("timeline") if isinstance(result.get("timeline"), dict) else {},
        "trace_agents": result.get("trace_agents")
        if isinstance(result.get("trace_agents"), list) else [],
        "criteria": result.get("criteria") if isinstance(result.get("criteria"), list) else [],
        "progress": result.get("progress") if isinstance(result.get("progress"), dict) else {},
        "success_criteria": [str(item)[:400]
                             for item in (result.get("success_criteria") or [])[:8]],
        "unmet_criteria": [str(item)[:400]
                           for item in (result.get("unmet_criteria") or [])[:8]],
        "gaps": [str(item)[:400] for item in (result.get("gaps") or [])[:8]],
        "mission": {
            "progress": result.get("progress")
            if isinstance(result.get("progress"), dict) else {},
            "report": str(mission.get("report") or "")[:6_000],
        },
    }


__all__ = ["ChatSwarm", "ChatSwarmRequest"]
