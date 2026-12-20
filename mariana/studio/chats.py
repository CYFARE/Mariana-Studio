"""Conversation storage: one JSON file per chat under ``agent-workspace/chats/``.

Conversations live on the server, not in the browser, so they survive a
change of port or browser and can be searched and exported.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from ..agents.aml import MAX_SWARM_AGENTS
from ..workspace import chat_files_path, chats_path, read_json, write_json
from .errors import BadRequestError, NotFoundError, TooLargeError

MAX_MESSAGES = 2000
MAX_STORED_BYTES = 64_000_000
MAX_CONTENT_CHARS = 400_000
MAX_TITLE_CHARS = 120
MAX_ATTACHMENTS = 8
MAX_ATTACHMENT_NAME_CHARS = 200
MAX_ATTACHMENT_DATA_CHARS = 8_000_000
MAX_ATTACHMENT_TEXT_CHARS = 200_000
MAX_ATTACHMENTS_TOTAL_CHARS = 12_000_000
MAX_SWARM_CHARS = 200_000
MAX_SWARM_ITEMS = 20
MAX_SWARM_AGENT_OUTPUT = 8_000
MAX_SWARM_AGENT_TEXT = 4_000
MAX_SWARM_TEXT_CHARS = 2_000
MAX_SWARM_MEMORY_CHARS = 1_000
MAX_SWARM_TODO_STEPS = 24
MAX_SWARM_GRAPH_NODES = 48
MAX_SWARM_GRAPH_EDGES = 60
MAX_SWARM_GRAPH_TEXT = 600
MAX_TOOL_CALLS = 32
MAX_TOOL_ACTIVITY_CHARS = 120_000
MAX_TOOL_INPUT_CHARS = 4_000
MAX_TOOL_OUTPUT_CHARS = 8_000
ROLES = ("system", "user", "assistant")
ATTACHMENT_KINDS = ("image", "text", "file", "document")
MESSAGE_FIELDS = (
    "model", "model_name", "kind", "usage", "elapsed", "tokens_per_second",
    "first_token_seconds", "reasoning", "notice", "finish_reason", "served_by", "at", "error",
)
_ID = re.compile(r"chat-[a-z0-9]{6,32}")


def _clean_attachments(raw) -> list[dict]:
    """Keep the previewable parts of an attachment list, bounded and typed."""
    if not isinstance(raw, list):
        return []
    attachments = []
    total = 0
    for item in raw[:MAX_ATTACHMENTS]:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "file").lower()
        if kind not in ATTACHMENT_KINDS:
            kind = "file"
        try:
            size = max(0, int(item.get("size") or 0))
        except (TypeError, ValueError, OverflowError):
            size = 0
        entry = {
            "id": _bounded_text(item.get("id") or f"a{len(attachments)}", 64),
            "name": _bounded_text(item.get("name") or "attachment", MAX_ATTACHMENT_NAME_CHARS),
            "kind": kind,
            "mime": _bounded_text(item.get("mime"), 120),
            "size": size,
        }
        language = item.get("language")
        if isinstance(language, str) and language.strip():
            entry["language"] = language.strip()[:40]
        if kind == "image":
            data_url = item.get("data_url")
            if (not isinstance(data_url, str) or not data_url.startswith("data:image/")
                    or "," not in data_url or data_url.endswith(",")):
                continue
            if len(data_url) > MAX_ATTACHMENT_DATA_CHARS:
                continue
            total += len(data_url)
            if total > MAX_ATTACHMENTS_TOTAL_CHARS:
                break
            entry["data_url"] = data_url
        elif kind == "text":
            text = item.get("text")
            if not isinstance(text, str):
                continue
            text = text[:MAX_ATTACHMENT_TEXT_CHARS]
            total += len(text)
            if total > MAX_ATTACHMENTS_TOTAL_CHARS:
                break
            entry["text"] = text
        elif kind == "document":
            data_url = item.get("data_url")
            if (not isinstance(data_url, str) or not data_url.startswith("data:")
                    or "," not in data_url or data_url.endswith(",")):
                continue
            if len(data_url) > MAX_ATTACHMENT_DATA_CHARS:
                continue
            allowed = (
                entry["mime"].lower() == "application/pdf"
                or entry["mime"].lower().startswith(
                    ("application/vnd.openxmlformats-officedocument.",
                     "application/vnd.oasis.opendocument."))
                or entry["mime"].lower() in {
                    "application/rtf", "text/rtf", "application/epub+zip",
                    "application/octet-stream"}
            )
            if not allowed:
                continue
            total += len(data_url)
            if total > MAX_ATTACHMENTS_TOTAL_CHARS:
                break
            entry["data_url"] = data_url
            extracted = item.get("text")
            if isinstance(extracted, str) and extracted.strip():
                extracted = extracted[:MAX_ATTACHMENT_TEXT_CHARS]
                if total + len(extracted) > MAX_ATTACHMENTS_TOTAL_CHARS:
                    extracted = extracted[:max(0, MAX_ATTACHMENTS_TOTAL_CHARS - total)]
                total += len(extracted)
                entry["text"] = extracted
        attachments.append(entry)
    return attachments


def _title_from(messages: list[dict]) -> str:
    for message in messages:
        if message["role"] == "user":
            line = message["content"].strip().splitlines()[0] if message["content"].strip() else ""
            return (line[:60] + "…") if len(line) > 60 else (line or "New chat")
    return "New chat"


def _finite(value) -> bool:
    """Whether ``value`` is a JSON number that survives a browser parse."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _bounded_json(value, limit: int):
    """Return ``value`` when its finite JSON form fits, else a bounded preview."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return None
    if len(encoded) <= limit:
        try:
            return json.loads(encoded)
        except (TypeError, ValueError, RecursionError):
            return None
    return {"truncated": True, "preview": encoded[:limit]}


def _clean_usage(value) -> dict:
    """Usage counters and flags that are safe to send to the browser."""
    if not isinstance(value, dict):
        return {}
    usage = {}
    for key, item in list(value.items())[:32]:
        key = str(key)[:40]
        if isinstance(item, bool) or _finite(item):
            usage[key] = item
        elif isinstance(item, str):
            usage[key] = item[:200]
    return usage


def _clean_settings(value) -> dict:
    """Chat settings are scalars and short string lists; keep only those."""
    if not isinstance(value, dict):
        return {}
    settings = {}
    for key, item in list(value.items())[:64]:
        key = str(key)[:80]
        if isinstance(item, bool) or _finite(item):
            settings[key] = item
        elif isinstance(item, str):
            settings[key] = item[:20_000]
        elif isinstance(item, list):
            cleaned = []
            for entry in item[:64]:
                if isinstance(entry, str):
                    cleaned.append(entry[:200])
                elif isinstance(entry, bool) or _finite(entry):
                    cleaned.append(entry)
            settings[key] = cleaned
    return settings


def _bounded_text(value, limit: int) -> str:
    """Stringify untrusted data without letting deep nesting raise."""
    if value is None:
        return ""
    try:
        return str(value)[:limit]
    except (RecursionError, TypeError, ValueError):
        return ""


def _swarm_text(value, limit: int) -> str:
    return _bounded_text(value, limit)


def _clean_swarm_todos(raw) -> dict | None:
    """A bounded mission todolist; counts are derived from the kept steps."""
    steps_value = raw.get("steps") if isinstance(raw, dict) else raw
    if not isinstance(steps_value, list):
        return None
    steps = []
    for item in steps_value[:MAX_SWARM_TODO_STEPS]:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            continue
        text = _swarm_text(item.get("text") or item.get("title"), 320)
        if not text:
            continue
        status = _swarm_text(item.get("status"), 20).lower()
        if status not in {"pending", "active", "done", "blocked"}:
            status = "pending"
        depends_on = item.get("depends_on")
        if isinstance(depends_on, str):
            depends_on = [depends_on]
        step = {
            "id": _swarm_text(item.get("id"), 24),
            "text": text,
            "status": status,
            "owner": _swarm_text(item.get("owner"), 48),
            "depends_on": [_swarm_text(value, 24) for value in
                           (depends_on if isinstance(depends_on, list) else [])[:8]
                           if value],
        }
        if item.get("evidence"):
            step["evidence"] = _swarm_text(item["evidence"], 300)
        if item.get("blocked_reason"):
            step["blocked_reason"] = _swarm_text(item["blocked_reason"], 300)
        if isinstance(item.get("priority"), int):
            step["priority"] = max(0, min(9, item["priority"]))
        steps.append(step)
    if not steps:
        return None
    counts = {state: sum(1 for step in steps if step["status"] == state)
              for state in ("pending", "active", "done", "blocked")}
    return {"steps": steps, "total": len(steps), "done": counts["done"],
            "counts": counts}


def _clean_swarm_graph(raw) -> dict | None:
    """A bounded exploration graph; only edges between kept nodes survive."""
    if not isinstance(raw, dict):
        return None
    nodes = []
    for item in (raw.get("nodes") if isinstance(raw.get("nodes"), list) else [])[
            -MAX_SWARM_GRAPH_NODES:]:
        if not isinstance(item, dict):
            continue
        node = {
            "id": _swarm_text(item.get("id"), 24),
            "kind": _swarm_text(item.get("kind"), 20),
            "label": _swarm_text(item.get("label"), 160),
            "text": _swarm_text(item.get("text"), MAX_SWARM_GRAPH_TEXT),
            "status": _swarm_text(item.get("status"), 20),
            "author": _swarm_text(item.get("author"), 48),
        }
        anchors = item.get("anchors")
        if isinstance(anchors, list):
            node["anchors"] = [_swarm_text(value, 240) for value in anchors[:6] if value]
        if isinstance(item.get("round"), int):
            node["round"] = item["round"]
        if node["id"] and (node["label"] or node["text"]):
            nodes.append(node)
    known = {node["id"] for node in nodes}
    edges = []
    for item in (raw.get("edges") if isinstance(raw.get("edges"), list) else [])[
            -MAX_SWARM_GRAPH_EDGES:]:
        if not isinstance(item, dict):
            continue
        edge = {
            "source": _swarm_text(item.get("source"), 24),
            "target": _swarm_text(item.get("target"), 24),
            "kind": _swarm_text(item.get("kind"), 20),
        }
        if (edge["source"] in known and edge["target"] in known
                and edge["source"] != edge["target"]):
            if item.get("label"):
                edge["label"] = _swarm_text(item["label"], 160)
            edges.append(edge)
    counts = raw.get("counts") if isinstance(raw.get("counts"), dict) else {}
    clean_counts = {}
    for key in ("nodes", "edges", "anchors", "files", "tools", "intents",
                "facts", "findings", "hints", "open_intents", "blocked_intents",
                "blocked_hints", "criteria", "open_criteria", "met_criteria",
                "contributors"):
        if isinstance(counts.get(key), int):
            clean_counts[key] = counts[key]
    clean_counts.setdefault("nodes", len(nodes))
    clean_counts.setdefault("edges", len(edges))
    if not nodes and not clean_counts:
        return None
    return {"nodes": nodes, "edges": edges, "counts": clean_counts}


def _clean_swarm_trace(raw) -> dict | None:
    """Only aggregate trace counters are persisted for the card."""
    if not isinstance(raw, dict):
        return None
    trace = {}
    for key in ("entries", "terms", "members", "tools", "failures", "rounds",
                "capacity"):
        if isinstance(raw.get(key), int):
            trace[key] = raw[key]
    return trace or None


def _clean_swarm_timeline(raw) -> list | None:
    """The bounded mission activity log, newest entries kept."""
    entries = raw.get("entries") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return None
    rows = []
    for item in entries[-MAX_SWARM_ITEMS:]:
        if not isinstance(item, dict):
            continue
        text = _swarm_text(item.get("text"), 400)
        if not text:
            continue
        row = {
            "id": _swarm_text(item.get("id"), 24),
            "kind": _swarm_text(item.get("kind"), 20),
            "text": text,
            "actor": _swarm_text(item.get("actor"), 48),
            "ref": _swarm_text(item.get("ref"), 80),
        }
        if isinstance(item.get("round"), int):
            row["round"] = item["round"]
        if _finite(item.get("at")):
            row["at"] = item["at"]
        rows.append(row)
    return rows or None


def _clean_swarm_trace_agents(raw) -> list | None:
    """Per-member process counters, without the trace bodies."""
    if not isinstance(raw, list):
        return None
    rows = []
    for item in raw[:16]:
        if not isinstance(item, dict):
            continue
        row = {"member": _swarm_text(item.get("member"), 48)}
        for key in ("entries", "failed", "tools", "rounds"):
            if isinstance(item.get(key), int):
                row[key] = item[key]
        if _finite(item.get("last")):
            row["last"] = item["last"]
        if row["member"]:
            rows.append(row)
    return rows or None


def _clean_swarm_criteria(raw) -> list | None:
    """The seeded success criteria and their verified state."""
    if not isinstance(raw, list):
        return None
    rows = []
    for item in raw[:8]:
        if not isinstance(item, dict):
            continue
        row = {
            "id": _swarm_text(item.get("id"), 24),
            "label": _swarm_text(item.get("label"), 160),
            "text": _swarm_text(item.get("text"), MAX_SWARM_GRAPH_TEXT),
            "status": _swarm_text(item.get("status"), 20),
        }
        anchors = item.get("anchors")
        if isinstance(anchors, list):
            row["anchors"] = [_swarm_text(value, 240) for value in anchors[:6] if value]
        if row["id"] or row["label"]:
            rows.append(row)
    return rows or None


def _clean_swarm_context(raw) -> dict | None:
    """The bounded context-pool snapshot: counters plus each member's grant."""
    if not isinstance(raw, dict):
        return None
    context = {}
    for key in ("capacity", "per_agent", "used", "free", "items", "chars"):
        if _finite(raw.get(key)):
            context[key] = raw[key]
    grants = raw.get("agents")
    if isinstance(grants, dict):
        cleaned = {}
        for key, value in list(grants.items())[:MAX_SWARM_AGENTS]:
            if _finite(value):
                cleaned[_swarm_text(key, 48)] = value
        if cleaned:
            context["agents"] = cleaned
    return context or None


def _clean_swarm(raw) -> dict | None:
    """Keep the bounded, renderable parts of a Chat swarm card."""
    if not isinstance(raw, dict):
        return None
    agents = []
    raw_agents = raw.get("agents") if isinstance(raw.get("agents"), list) else []
    for item in raw_agents[:MAX_SWARM_AGENTS]:
        if not isinstance(item, dict):
            continue
        agent = {
            "agent": _swarm_text(item.get("agent") or item.get("id"), 48),
            "label": _swarm_text(item.get("label"), 80),
            "role": _swarm_text(item.get("role"), 40),
            "task": _swarm_text(item.get("task"), MAX_SWARM_TEXT_CHARS),
            "status": _swarm_text(item.get("status"), 20),
            "output": _swarm_text(item.get("output"), MAX_SWARM_AGENT_OUTPUT),
            "text": _swarm_text(item.get("text"), MAX_SWARM_AGENT_TEXT),
            "summary": _swarm_text(item.get("summary"), 600),
            "error": _swarm_text(item.get("error"), 600),
            "note": _swarm_text(item.get("note"), 600),
        }
        # Keep the cleaning idempotent: a second pass over a stored card (a
        # field-only save re-reads and re-cleans) must not add empty keys.
        for key in ("label", "role", "task", "output", "text", "summary",
                    "error", "note"):
            if not agent[key]:
                agent.pop(key)
        if item.get("lastTool"):
            agent["lastTool"] = _swarm_text(item["lastTool"], 80)
        if "ok" in item:
            agent["ok"] = bool(item["ok"])
        for key in ("score", "elapsed"):
            if _finite(item.get(key)):
                agent[key] = item[key]
        for key in ("version", "steps"):
            if isinstance(item.get(key), int):
                agent[key] = item[key]
        if item.get("lead"):
            agent["lead"] = _swarm_text(item["lead"], 48)
        plan = []
        if isinstance(item.get("plan"), list):
            for step in item["plan"][:40]:
                if isinstance(step, str):
                    step = {"text": step}
                if not isinstance(step, dict):
                    continue
                text = _swarm_text(step.get("text") or step.get("title"), 300)
                if not text:
                    continue
                status = _swarm_text(step.get("status"), 20).lower()
                plan.append({
                    "text": text,
                    "status": (status if status in {"pending", "active", "done"}
                               else "pending"),
                })
        if plan:
            agent["plan"] = plan
        if isinstance(item.get("tool_retries"), int):
            agent["tool_retries"] = max(0, item["tool_retries"])
        for key in ("context_granted", "contextGranted"):
            if isinstance(item.get(key), int):
                agent[key] = max(0, item[key])
        if isinstance(item.get("usage"), dict):
            agent["usage"] = _clean_usage(item["usage"])
        if agent.get("agent") or agent.get("label") or agent.get("output"):
            agents.append(agent)
    meta = {}
    raw_meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    for key, limit in (("id", 80), ("strategy", 40), ("leader", 200), ("model", 200),
                       ("phase", 20), ("status", 20), ("summary", 1_000),
                       ("reason", 600), ("leaderNote", 600),
                       ("missionReport", 6_000)):
        if raw_meta.get(key) is not None:
            meta[key] = _swarm_text(raw_meta[key], limit)
    for key in ("round", "rounds", "messageCount", "reviewCount", "memoryCount"):
        if isinstance(raw_meta.get(key), int):
            meta[key] = raw_meta[key]
    if isinstance(raw_meta.get("changedFiles"), list):
        meta["changedFiles"] = [_swarm_text(value, 400)
                              for value in raw_meta["changedFiles"][:20] if value]
    elif isinstance(raw.get("changed_files"), list):
        meta["changedFiles"] = [_swarm_text(value, 400)
                              for value in raw["changed_files"][:20] if value]
    for key, limit in (("criteria", 8), ("unmetCriteria", 8), ("gaps", 8)):
        if isinstance(raw_meta.get(key), list):
            meta[key] = [_swarm_text(value, 400)
                         for value in raw_meta[key][:limit] if value]
    if _finite(raw_meta.get("elapsed")):
        meta["elapsed"] = raw_meta["elapsed"]
    for key in ("finished", "ok", "timedOut", "assembled"):
        if key in raw_meta:
            meta[key] = bool(raw_meta[key])
    if raw_meta.get("error"):
        meta["error"] = _swarm_text(raw_meta["error"], 600)
    if isinstance(raw_meta.get("warnings"), list):
        meta["warnings"] = [_swarm_text(value, 400)
                            for value in raw_meta["warnings"][:8] if value]
    if isinstance(raw_meta.get("tools"), list):
        meta["tools"] = [_swarm_text(value, 80) for value in raw_meta["tools"][:12]
                        if value]
    if isinstance(raw_meta.get("cache"), dict):
        cache = _clean_usage(raw_meta["cache"])
        if cache:
            meta["cache"] = cache
    context = _clean_swarm_context(raw_meta.get("context"))
    if context:
        meta["context"] = context
    if isinstance(raw_meta.get("verification"), list):
        verification = []
        for item in raw_meta["verification"][:12]:
            if not isinstance(item, dict):
                continue
            verification.append({
                "command": _swarm_text(item.get("command"), 300),
                "kind": _swarm_text(item.get("kind") or "test", 40),
                "ok": item.get("ok") is not False,
                "output": _swarm_text(item.get("output"), 600),
            })
        if verification:
            meta["verification"] = verification
    if isinstance(raw_meta.get("conflicts"), list):
        conflicts = []
        for item in raw_meta["conflicts"][:6]:
            if not isinstance(item, dict):
                continue
            conflicts.append({
                "path": _swarm_text(item.get("path"), 400),
                "first": _swarm_text(item.get("first"), 48),
                "second": _swarm_text(item.get("second"), 48),
            })
        if conflicts:
            meta["conflicts"] = conflicts
    if raw_meta.get("final"):
        meta["final"] = _swarm_text(raw_meta["final"], MAX_SWARM_AGENT_OUTPUT)
    reviews = []
    raw_reviews = raw.get("reviews") if isinstance(raw.get("reviews"), list) else []
    for item in raw_reviews[-MAX_SWARM_ITEMS:]:
        if not isinstance(item, dict):
            continue
        review = {
            "reviewer": _swarm_text(item.get("reviewer"), 48),
            "target": _swarm_text(item.get("target"), 48),
            "summary": _swarm_text(item.get("summary"), 400),
            "issues": [_swarm_text(value, 300) for value in (item.get("issues") or [])[:4]
                       if value] if isinstance(item.get("issues"), list) else [],
            "suggestions": [_swarm_text(value, 300)
                            for value in (item.get("suggestions") or [])[:4]
                            if value] if isinstance(item.get("suggestions"), list) else [],
        }
        if isinstance(item.get("round"), int):
            review["round"] = item["round"]
        if _finite(item.get("score")):
            review["score"] = item["score"]
        reviews.append(review)
    messages = []
    raw_messages = raw.get("messages") if isinstance(raw.get("messages"), list) else []
    for item in raw_messages[-MAX_SWARM_ITEMS:]:
        if not isinstance(item, dict):
            continue
        messages.append({
            "from": _swarm_text(item.get("from"), 48),
            "to": _swarm_text(item.get("to"), 48),
            "kind": _swarm_text(item.get("kind") or item.get("message_kind"), 20),
            "text": _swarm_text(item.get("text"), 1_500),
            "round": item.get("round") if isinstance(item.get("round"), int) else 0,
        })
    memory = []
    raw_memory = raw.get("memory") if isinstance(raw.get("memory"), list) else []
    for item in raw_memory[-MAX_SWARM_ITEMS:]:
        if not isinstance(item, dict):
            continue
        entry = {"key": _swarm_text(item.get("key"), 80)}
        if "value" in item:
            entry["value"] = _bounded_json(item["value"], MAX_SWARM_MEMORY_CHARS)
        for key in ("version",):
            if isinstance(item.get(key), int):
                entry[key] = item[key]
        if item.get("author"):
            entry["author"] = _swarm_text(item["author"], 48)
        memory.append(entry)
    todos = _clean_swarm_todos(raw.get("todos"))
    graph = _clean_swarm_graph(raw.get("graph"))
    trace = _clean_swarm_trace(raw.get("trace"))
    timeline = _clean_swarm_timeline(raw.get("timeline"))
    trace_agents = _clean_swarm_trace_agents(
        raw.get("trace_agents") if raw.get("trace_agents") is not None
        else raw.get("traceAgents"))
    criteria = _clean_swarm_criteria(raw.get("criteria"))
    if not (agents or reviews or messages or memory or meta or todos or graph or trace
            or timeline or trace_agents or criteria):
        return None
    entry = {"agents": agents, "meta": meta, "reviews": reviews,
             "messages": messages, "memory": memory}
    if todos:
        entry["todos"] = todos
    if graph:
        entry["graph"] = graph
    if trace:
        entry["trace"] = trace
    if timeline:
        entry["timeline"] = timeline
    if trace_agents:
        entry["trace_agents"] = trace_agents
    if criteria:
        entry["criteria"] = criteria
    if len(json.dumps(entry, ensure_ascii=False, allow_nan=False, default=str)) > MAX_SWARM_CHARS:
        for agent in agents:
            agent.pop("text", None)
            if "output" in agent:
                agent["output"] = agent["output"][:2_000]
        entry["reviews"] = reviews[:6]
        entry["messages"] = messages[:10]
        entry["memory"] = memory[:10]
        if graph:
            for node in graph["nodes"]:
                node["text"] = node["text"][:200]
            graph["edges"] = graph["edges"][:20]
        if timeline:
            entry["timeline"] = timeline[-8:]
        if criteria:
            entry["criteria"] = criteria[:4]
        if isinstance(meta.get("missionReport"), str):
            meta["missionReport"] = meta["missionReport"][:2_000]
        if (len(json.dumps(entry, ensure_ascii=False, allow_nan=False, default=str))
                > MAX_SWARM_CHARS):
            entry.pop("graph", None)
        if (len(json.dumps(entry, ensure_ascii=False, allow_nan=False, default=str))
                > MAX_SWARM_CHARS):
            # A full 64-member team can still exceed the card budget after the
            # first trim.  Keep every member's identity and status rather than
            # throwing the whole card away.
            for agent in agents:
                if "output" in agent:
                    agent["output"] = agent["output"][:500]
                if "task" in agent:
                    agent["task"] = agent["task"][:300]
                if "summary" in agent:
                    agent["summary"] = agent["summary"][:200]
                if "error" in agent:
                    agent["error"] = agent["error"][:200]
                if "note" in agent:
                    agent["note"] = agent["note"][:200]
        if (len(json.dumps(entry, ensure_ascii=False, allow_nan=False, default=str))
                > MAX_SWARM_CHARS):
            for agent in agents:
                for key in ("output", "text", "summary", "error", "note"):
                    agent.pop(key, None)
                agent["task"] = agent["task"][:120]
        if (len(json.dumps(entry, ensure_ascii=False, allow_nan=False, default=str))
                > MAX_SWARM_CHARS):
            return None
    return entry


def _clean_tool_activity(raw) -> dict | None:
    """Keep a bounded, renderable record of one Solo turn's tool calls."""
    if not isinstance(raw, dict):
        return None
    calls = []
    for item in (raw.get("calls") if isinstance(raw.get("calls"), list) else [])[:MAX_TOOL_CALLS]:
        if not isinstance(item, dict):
            continue
        entry = {
            "id": _bounded_text(item.get("id"), 20),
            "tool": _bounded_text(item.get("tool"), 80),
            "label": _bounded_text(item.get("label"), 80),
            "error": _bounded_text(item.get("error"), 1_000),
        }
        if "ok" in item:
            entry["ok"] = bool(item["ok"])
        if "input" in item:
            value = _bounded_json(item["input"], MAX_TOOL_INPUT_CHARS)
            if value is not None:
                entry["input"] = value
        if "output" in item:
            value = _bounded_json(item["output"], MAX_TOOL_OUTPUT_CHARS)
            if value is not None:
                entry["output"] = value
        if _finite(item.get("elapsed")):
            entry["elapsed"] = item["elapsed"]
        if isinstance(item.get("attempts"), int):
            entry["attempts"] = max(1, min(10, item["attempts"]))
        if item.get("cached"):
            entry["cached"] = True
        if entry["tool"] or entry["label"]:
            calls.append(entry)
    changed = []
    for value in (raw.get("changed_files")
                  if isinstance(raw.get("changed_files"), list) else [])[:32]:
        path = _bounded_text(value, 300)
        if path and path not in changed:
            changed.append(path)
    if isinstance(raw.get("changedFiles"), list):
        for value in raw["changedFiles"][:32]:
            path = _bounded_text(value, 300)
            if path and path not in changed:
                changed.append(path)
    if not calls and not changed:
        return None
    activity = {"calls": calls, "changed_files": changed}
    for key in ("rounds", "limit"):
        if isinstance(raw.get(key), int):
            activity[key] = max(0, raw[key])
    encoded = json.dumps(activity, ensure_ascii=False, allow_nan=False, default=str)
    if len(encoded) > MAX_TOOL_ACTIVITY_CHARS:
        for call in calls:
            if "output" in call:
                call["output"] = _bounded_json(call["output"], 2_000)
            if "input" in call:
                call["input"] = _bounded_json(call["input"], 1_000)
        encoded = json.dumps(activity, ensure_ascii=False, allow_nan=False, default=str)
    while len(encoded) > MAX_TOOL_ACTIVITY_CHARS and len(calls) > 1:
        calls.pop(0)
        encoded = json.dumps(activity, ensure_ascii=False, allow_nan=False, default=str)
    if len(encoded) > MAX_TOOL_ACTIVITY_CHARS:
        for call in calls:
            call.pop("output", None)
            if "input" in call:
                call["input"] = _bounded_json(call["input"], 500)
        encoded = json.dumps(activity, ensure_ascii=False, allow_nan=False, default=str)
    return activity


def _clean_messages(raw) -> list[dict]:
    if not isinstance(raw, list):
        raise BadRequestError("messages must be a list")
    if len(raw) > MAX_MESSAGES:
        raise BadRequestError(
            f"A conversation holds at most {MAX_MESSAGES} messages; export it and start a new one"
        )
    messages = []
    for item in raw:
        if not isinstance(item, dict) or item.get("role") not in ROLES:
            continue
        content = item.get("content")
        if not isinstance(content, str):
            continue
        message = {"role": item["role"], "content": content[:MAX_CONTENT_CHARS]}
        for field in MESSAGE_FIELDS:
            value = item.get(field)
            if value is None:
                continue
            if field == "usage":
                usage = _clean_usage(value)
                if usage:
                    message[field] = usage
            elif field in {"elapsed", "tokens_per_second", "first_token_seconds"}:
                if _finite(value):
                    message[field] = value
            else:
                message[field] = _bounded_text(value, 20_000)
        attachments = _clean_attachments(item.get("attachments"))
        if attachments:
            message["attachments"] = attachments
        swarm = _clean_swarm(item.get("swarm"))
        if swarm:
            message["swarm"] = swarm
        tools = _clean_tool_activity(item.get("tools"))
        if tools:
            message["tools"] = tools
        messages.append(message)
    return messages


def _read_messages(raw) -> list[dict]:
    """Sanitise stored messages without rejecting the whole conversation."""
    if not isinstance(raw, list):
        return []
    try:
        return _clean_messages(raw[-MAX_MESSAGES:])
    except BadRequestError:
        return []


def _read_document(data: dict, chat_id: str) -> dict:
    """Return a stored conversation in the shape the API promises."""
    document = dict(data)
    document["id"] = chat_id  # the file name wins over a stale internal id
    document["messages"] = _read_messages(document.get("messages"))
    for key in ("model", "model_name", "system_prompt"):
        value = document.get(key)
        document[key] = _bounded_text(value, 20_000)
    if not isinstance(document.get("settings"), dict):
        document["settings"] = {}
    else:
        document["settings"] = _clean_settings(document["settings"])
    for key in ("created", "updated"):
        value = document.get(key)
        document[key] = value if _finite(value) else None
    title = document.get("title")
    if not isinstance(title, str) or not title.strip():
        document["title"] = _title_from(document["messages"])
    else:
        document["title"] = title[:MAX_TITLE_CHARS]
    if "titled" in document:
        document["titled"] = bool(document["titled"])
    else:
        # Infer a user-chosen title for documents saved before the flag existed.
        derived = _title_from(document["messages"])
        document["titled"] = (bool(document["title"]) and document["title"] != "New chat"
                              and document["title"] != derived)
    document["pinned"] = bool(document.get("pinned"))
    return document


class ChatStore:
    """Create, read, update and delete saved conversations."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.folder = chats_path(root)
        # Listing only needs the title, preview and timestamps.  Cache that
        # metadata by file state so image attachments are not parsed again on
        # every refresh.
        self._listing: dict[Path, tuple[tuple[int, int], dict | None]] = {}
        # Read-modify-write requests for the same conversation are serialised;
        # two saves, or a save racing a delete, must not lose a message.
        self._locks_guard = threading.Lock()
        self._save_locks: dict[str, threading.Lock] = {}

    def _lock_for(self, chat_id: str) -> threading.Lock:
        """One lock per conversation, created on first use."""
        with self._locks_guard:
            return self._save_locks.setdefault(chat_id, threading.Lock())

    def _path(self, chat_id: str) -> Path:
        if not _ID.fullmatch(str(chat_id or "")):
            raise NotFoundError("Conversation not found")
        return self.folder / f"{chat_id}.json"

    def _metadata(self, path: Path) -> dict | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        key = (stat.st_mtime_ns, stat.st_size)
        cached = self._listing.get(path)
        if cached and cached[0] == key:
            return cached[1]
        if stat.st_size > MAX_STORED_BYTES:
            self._listing[path] = (key, None)
            return None
        data = read_json(path)
        if not isinstance(data, dict):
            self._listing[path] = (key, None)
            return None
        chat_id = path.stem  # the file name is the conversation's identity
        if not _ID.fullmatch(chat_id):
            self._listing[path] = (key, None)
            return None
        messages = data.get("messages") or []
        if not isinstance(messages, list):
            messages = []
        last = next((m.get("content", "") for m in reversed(messages)
                     if isinstance(m, dict) and isinstance(m.get("content"), str)
                     and m.get("content", "").strip() and m.get("role") != "system"), "")
        updated = data.get("updated")
        if not _finite(updated):
            updated = 0
        created = data.get("created")
        if not _finite(created):
            created = None
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            title = "New chat"
        else:
            title = title[:MAX_TITLE_CHARS]
        metadata = {
            "id": chat_id, "title": title,
            "model": data.get("model") if isinstance(data.get("model"), str) else "",
            "model_name": data.get("model_name") if isinstance(data.get("model_name"), str) else "",
            "created": created, "updated": updated,
            "messages": min(len(messages), MAX_MESSAGES), "pinned": bool(data.get("pinned")),
            "preview": " ".join(str(last)[:2_000].split())[:140],
        }
        self._listing[path] = (key, metadata)
        return metadata

    def list(self) -> list[dict]:
        chats = []
        for path in self.folder.glob("chat-*.json"):
            metadata = self._metadata(path)
            if metadata:
                chats.append(dict(metadata))
        chats.sort(key=lambda item: (not item["pinned"], -(item["updated"] or 0)))
        return chats

    def _load_raw(self, chat_id: str) -> dict:
        """The stored document without the read-window truncation.

        A field-only save must preserve messages outside the 2,000-message read
        window; the window exists so a huge legacy file stays usable, not so a
        pin or rename silently deletes its oldest history.
        """
        path = self._path(chat_id)
        try:
            too_large = path.stat().st_size > MAX_STORED_BYTES
        except OSError:
            raise NotFoundError("Conversation not found") from None
        if too_large:
            raise TooLargeError(
                "This conversation is too large to open. Move or delete its file in "
                "agent-workspace/chats and refresh the list."
            )
        data = read_json(path)
        if not isinstance(data, dict):
            raise NotFoundError("Conversation not found")
        return data

    def get(self, chat_id: str) -> dict:
        return _read_document(self._load_raw(chat_id), chat_id)

    def save(self, document: dict, chat_id: str | None = None) -> dict:
        """Create a conversation, or replace the fields given for an existing one."""
        if not isinstance(document, dict):
            raise BadRequestError("A conversation must be a JSON object")
        now = time.time()
        new_id = f"chat-{uuid.uuid4().hex[:12]}"
        target_id = str(chat_id or new_id)
        if chat_id:
            self._path(target_id)  # validate the identifier before taking the lock
        with self._lock_for(target_id):
            if chat_id:
                current = self._load_raw(target_id)
                current["id"] = target_id
                if not isinstance(current.get("messages"), list):
                    current["messages"] = []
                if not isinstance(current.get("settings"), dict):
                    current["settings"] = {}
                else:
                    current["settings"] = _clean_settings(current["settings"])
                if "titled" not in current:
                    # Legacy documents omitted the flag.  A title that differs
                    # from the derived one was chosen by the user and must not
                    # be replaced by a field-only save.
                    derived = _title_from(_read_messages(current.get("messages")))
                    current["titled"] = bool(current.get("title")) and (
                        current.get("title") not in {"", "New chat"}
                        and current.get("title") != derived)
            else:
                current = {"id": target_id, "created": now, "messages": [],
                           "title": "", "titled": False, "pinned": False}
            if "messages" in document:
                current["messages"] = _clean_messages(document["messages"])
            for key in ("model", "model_name", "system_prompt"):
                if key in document:
                    current[key] = (None if document[key] is None
                                    else str(document[key])[:20_000])
            if isinstance(document.get("settings"), dict):
                current["settings"] = _clean_settings(document["settings"])
            if "pinned" in document:
                current["pinned"] = bool(document["pinned"])
            title = str(document.get("title") or "").strip()[:MAX_TITLE_CHARS]
            if title:
                current["title"] = title
                current["titled"] = True
            elif not current.get("titled"):
                current["title"] = _title_from(_read_messages(current.get("messages")))
            current["updated"] = now
            try:
                json.dumps(current, ensure_ascii=False, allow_nan=False, default=str)
            except (TypeError, ValueError, RecursionError):
                raise BadRequestError(
                    "The conversation contains a value JSON cannot store (NaN, infinity or "
                    "excessive nesting); remove it and save again"
                ) from None
            write_json(self._path(current["id"]), current, indent=None)
            self._listing.pop(self._path(current["id"]), None)
            # The disk keeps the full history; the API still returns the bounded
            # view every caller expects.
            return _read_document(current, current["id"])

    def _purge_runtime_data(self, chat_id: str) -> None:
        """Delete conversation-scoped tool workspaces, spills and side questions."""
        workspace = self.root / "agent-workspace"
        shutil.rmtree(chat_files_path(self.root, chat_id, create=False), ignore_errors=True)
        shutil.rmtree(workspace / "spill" / "chat" / chat_id, ignore_errors=True)
        try:
            (workspace / "side-questions" / f"{chat_id}.json").unlink(missing_ok=True)
        except OSError:
            pass

    def delete(self, chat_id: str) -> None:
        path = self._path(chat_id)
        with self._lock_for(str(chat_id)):
            if not path.exists():
                raise NotFoundError("Conversation not found")
            path.unlink()
            self._listing.pop(path, None)
        self._purge_runtime_data(str(chat_id))

    def clear(self) -> int:
        count = 0
        for path in self.folder.glob("chat-*.json"):
            with self._lock_for(path.stem):
                path.unlink(missing_ok=True)
            self._listing.pop(path, None)
            self._purge_runtime_data(path.stem)
            count += 1
        return count
