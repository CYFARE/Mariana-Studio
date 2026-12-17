"""AML flow interpreter with live events, breakpoints and test mode."""

from __future__ import annotations

import copy
import json
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from .aml import (ABILITY_TYPES, HUMAN_KINDS, MAX_SWARM_AGENTS, render_data,
                  render_template)
from .schema import schema_errors, validate_value
from .swarm import SwarmCoordinator, SwarmError, SwarmLimits, snapshot_due
from .toolcalls import (
    assistant_turn, clean_tool_id, clean_tool_text, clean_tool_value,
    extract_action_span, extract_tool_call_batch, has_tool_markup,
    json_action_outranks_markup, parse_dsml_action, usable_text,
)
from .tools import (
    TOOL_ATTEMPTS, WRITE_ABILITY_TYPES, execute_ability, format_tool_inputs, json_safe,
    missing_required_arguments, missing_required_message, nearest_tool_id,
    normalise_tool_arguments, resolve_tool_id, retryable_tool_failure, tool_failure_hint,
)
from .untrusted import new_envelope, system_tail
from ..workspace import ensure_workspace

MAX_AGENT_ITERATIONS = 40
MAX_ACTION_REPAIRS = 2
OBSERVATION_CHARS = 6000
# Keep one observation message below the gateway's 24,000-character cap, with
# room for the per-result labels and the continuation instruction.
OBSERVATION_MESSAGE_CHARS = 18_000
# A flow agent may take up to 40 tool rounds.  Keeping every observation would
# overflow a small model long before the loop ends, so older rounds are replaced
# by a compact ledger.  The newest rounds and the goal always stay verbatim.
AGENT_CONTEXT_CHARS = 24_000
# Autonomous AML agents extend their own iteration/step/time budgets while they
# are still producing successful work; these are the hard backstops.
AUTONOMOUS_MAX_AGENT_ITERATIONS = 100_000
AUTONOMOUS_MAX_SECONDS = 7 * 24 * 3600.0
COMPACTED_AGENT_PREFIX = "Earlier tool rounds were compacted to stay inside the context window."
EMPTY_REPLIES = frozenset({"", "(No readable text generated)"})
FINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
DELTA_EVENTS = frozenset({"assistant_delta", "reasoning_delta", "swarm_agent_delta"})
_APPROVE_WORDS = {"true": True, "yes": True, "approve": True, "approved": True, "y": True, "ok": True,
                  "false": False, "no": False, "reject": False, "rejected": False, "n": False}


class RunCancelled(Exception):
    pass


class RunPayloadError(ValueError):
    """A malformed run request, as opposed to a run-state conflict."""


class RunInputError(RunPayloadError):
    """A run input that violates the agent's declared input_schema."""

    def __init__(self, message: str, issues: list[dict]):
        super().__init__(message)
        self.issues = [dict(issue) for issue in issues]


class LiveRun:
    """Thread-safe live state for one agent execution."""

    def __init__(self, run_id: str, agent: dict, payload: dict, parent_run_id: str | None = None):
        self.id = run_id
        self.agent_id = agent["id"]
        self.agent_name = agent.get("name", agent["id"])
        self.parent_run_id = parent_run_id
        self.trigger = str(payload.get("trigger") or "manual")
        self.input = json_safe(payload.get("input", {}))
        self.debug = bool(payload.get("debug", False))
        self.dry_run = bool(payload.get("dry_run", False))
        permissions = payload.get("permissions")
        self.permissions = permissions if isinstance(permissions, dict) else None
        self.breakpoints = set(str(item) for item in payload.get("breakpoints") or [])
        self.status = "queued"
        self.output = None
        self.error = None
        self.current_node = None
        self.waiting_node = None
        self.events: list[dict] = []
        self.nodes = {node["id"]: "pending" for node in agent.get("nodes", [])}
        self.steps = 0
        self.created = time.time()
        self.started = None
        self.ended = None
        self.updated = self.created
        self.cancel_requested = False
        self.paused = False
        self.single_step = False
        self.condition = threading.Condition()
        self.paused_started = None
        self.paused_total = 0.0
        self.vars: dict = {}
        self.awaiting_input: dict | None = None
        self.swarm: dict | None = None
        self.swarm_coordinator = None
        self.swarm_snapshot_at = 0.0
        self._input_ready = False
        self._input_value = None
        self._seq = 0
        self._max_output = int(agent.get("settings", {}).get("max_output_chars", 60000))
        settings = agent.get("settings") or {}
        self.autonomous = settings.get("autonomous") is True
        try:
            self.timeout = max(1.0, float(settings.get("timeout", 120)))
        except (TypeError, ValueError):
            self.timeout = 120.0
        try:
            self.max_steps = max(1, int(settings.get("max_steps", 100)))
        except (TypeError, ValueError):
            self.max_steps = 100
        self.stop = threading.Event()

    # -- event & state ---------------------------------------------------
    def event(self, kind: str, **fields) -> None:
        with self.condition:
            if self.status in FINAL_STATUSES:
                return
            self._append(kind, fields)
            self.condition.notify_all()
        self._after_event()

    def _append(self, kind: str, fields: dict) -> None:
        """Append one event; the caller holds ``condition``."""
        self._seq += 1
        event = {
            "seq": self._seq,
            "at": datetime.now().isoformat(timespec="milliseconds"),
            "type": kind,
        }
        event.update({key: json_safe(value, self._max_output) for key, value in fields.items()})
        self.events.append(event)
        if len(self.events) > 800:
            self._trim_events()
        self.updated = time.time()
        if kind == "node_started":
            self.nodes[fields.get("node")] = "running"
            self.current_node = fields.get("node")
        elif kind == "node_finished":
            self.nodes[fields.get("node")] = str(fields.get("status") or "ok")
        elif kind == "node_failed":
            self.nodes[fields.get("node")] = "error"
        elif kind in {"breakpoint", "paused", "input_requested"}:
            self.nodes[fields.get("node")] = "paused"
            self.current_node = fields.get("node")
        elif kind in {"resumed", "stepped", "input_received", "input_timeout"}:
            self.nodes[fields.get("node")] = "running"

    def _after_event(self) -> None:
        callback = getattr(self, "on_event", None)
        if callback:
            try:
                callback(self)
            except Exception:  # noqa: BLE001 - a failed save must not fail the run
                pass

    def _trim_events(self) -> None:
        """Drop old streamed deltas before control events a reconnect needs."""
        excess = len(self.events) - 700
        if excess <= 0:
            return
        dropped = set()
        for event in self.events:
            if excess <= 0:
                break
            if event.get("type") in DELTA_EVENTS:
                dropped.add(event["seq"])
                excess -= 1
        if dropped:
            self.events = [event for event in self.events if event["seq"] not in dropped]
        else:
            del self.events[:200]

    def snapshot(self, since: int = 0, include_events: bool = True) -> dict:
        with self.condition:
            data = {
                "id": self.id,
                "agent_id": self.agent_id,
                "agent_name": self.agent_name,
                "parent_run_id": self.parent_run_id,
                "status": self.status,
                "trigger": self.trigger,
                "input": self.input,
                "output": self.output,
                "error": self.error,
                "current_node": self.current_node,
                "waiting_node": self.waiting_node,
                "paused": self.paused,
                "debug": self.debug,
                "dry_run": self.dry_run,
                "autonomous": self.autonomous,
                "breakpoints": sorted(self.breakpoints),
                "steps": self.steps,
                "nodes": dict(self.nodes),
                "vars": json_safe(self.vars, 20000),
                "awaiting_input": dict(self.awaiting_input) if self.awaiting_input else None,
                "swarm": json_safe(self.swarm, 160_000) if self.swarm else None,
                "created": self.created,
                "started": self.started,
                "ended": self.ended,
                "updated": self.updated,
                "elapsed": self.active_elapsed_locked(),
                "event_count": self._seq,
            }
            if include_events:
                data["events"] = [event for event in self.events if event["seq"] > since]
            return data

    def wait_events(self, since: int, timeout: float = 1.0) -> tuple[list[dict], bool]:
        """Wait for events after ``since``; returns ``(events, finished)``."""
        with self.condition:
            pending = [event for event in self.events if event["seq"] > since]
            finished = self.status in FINAL_STATUSES
            if not pending and not finished:
                self.condition.wait(timeout)
                pending = [event for event in self.events if event["seq"] > since]
                finished = self.status in FINAL_STATUSES
            return pending, finished

    def active_elapsed_locked(self) -> float:
        if self.started is None:
            return 0.0
        end = self.ended or time.time()
        paused = self.paused_total
        if self.paused_started:
            paused += max(0.0, time.time() - self.paused_started)
        return max(0.0, end - self.started - paused)

    def active_elapsed(self) -> float:
        with self.condition:
            return self.active_elapsed_locked()

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        with self.condition:
            if self.status in FINAL_STATUSES:
                return
            self.status = "running"
            self.started = time.time()
        self.event("run_started", message="Run started", dry_run=self.dry_run, debug=self.debug)

    def is_final(self) -> bool:
        with self.condition:
            return self.status in FINAL_STATUSES

    def finish(self, status: str, output=None, error: str | None = None) -> None:
        with self.condition:
            if self.status in FINAL_STATUSES:
                return
            self.output = json_safe(output, self._max_output)
            self.error = error
            self.ended = time.time()
            self.updated = self.ended
            self.stop.set()
            if self.paused_started:
                self.paused_total += max(0.0, self.ended - self.paused_started)
                self.paused_started = None
            self.paused = False
            self.single_step = False
            self.awaiting_input = None
            node = self.current_node
            if node and self.nodes.get(node) in {"running", "paused"}:
                # Close the in-flight step before the run ends; otherwise a
                # cancelled run keeps advertising a spinner forever.
                outcome = "error" if status == "failed" else "cancelled"
                self._append("node_finished", {
                    "node": node, "status": outcome,
                    "message": error or status.title(),
                })
            self.current_node = None
            self.waiting_node = None
            # Append the terminal event and flip the status under one lock: a
            # waiter that sees ``finished`` therefore also sees the event, and
            # no worker event can land after it.
            self._append(f"run_{status}", {
                "message": error or status.title(), "output": self.output,
            })
            self.status = status
            self.condition.notify_all()
        self._after_event()

    # -- debug controls --------------------------------------------------
    def before_node(self, node_id: str) -> None:
        if not self.debug:
            self._check_cancel()
            return
        paused_here = False
        while True:
            with self.condition:
                if self.cancel_requested:
                    raise RunCancelled()
                if not (node_id in self.breakpoints or self.single_step):
                    break
                paused_here = True
                self.paused = True
                self.status = "paused"
                self.waiting_node = node_id
                self.paused_started = time.time()
                self.condition.notify_all()
            self.event(
                "breakpoint", node=node_id,
                message=f"Paused before {node_id}",
                breakpoint=node_id in self.breakpoints,
                single_step=self.single_step,
            )
            with self.condition:
                self.condition.wait_for(lambda: not self.paused or self.cancel_requested)
                if self.paused_started:
                    self.paused_total += max(0.0, time.time() - self.paused_started)
                    self.paused_started = None
                self.paused = False
                self.waiting_node = None
                cancelled = self.cancel_requested
                if not cancelled:
                    self.status = "running"
                self.condition.notify_all()
            if cancelled:
                raise RunCancelled()
            break
        if paused_here:
            self.event("resumed", node=node_id, message=f"Continue at {node_id}",
                       single_step=self.single_step)

    def pause_at(self, node_id: str, reason: str) -> None:
        with self.condition:
            self.paused = True
            self.waiting_node = node_id
            self.paused_started = time.time()
            self.condition.notify_all()
        self.event("breakpoint", node=node_id, message=reason)

    def resume(self) -> None:
        with self.condition:
            self.single_step = False
            self.paused = False
            self.condition.notify_all()

    def step(self) -> None:
        with self.condition:
            self.single_step = True
            self.paused = False
            self.condition.notify_all()

    def cancel(self) -> None:
        with self.condition:
            if self.status in FINAL_STATUSES:
                return
            self.cancel_requested = True
            self.paused = False
            self.stop.set()
            self.condition.notify_all()

    def set_breakpoints(self, node_ids) -> None:
        """Replace the breakpoints of a live debug run."""
        wanted = {str(item) for item in node_ids or []}
        with self.condition:
            unknown = sorted(wanted - set(self.nodes))
            if unknown:
                raise RunPayloadError(f"Unknown breakpoint node(s): {', '.join(unknown)}")
            if len(wanted) > 200:
                raise RunPayloadError("At most 200 breakpoints are allowed")
            self.breakpoints = wanted
            self.updated = time.time()

    # -- human input -----------------------------------------------------
    def request_input(self, node_id: str, spec: dict, timeout: float):
        """Block until a person answers; returns ``(value, timed_out)``.

        The run reports ``paused`` with ``awaiting_input`` set.  The wait does not
        count toward the run timeout, and only :meth:`provide_input` or
        :meth:`cancel` end it — the debugger's resume and step do not.
        """
        with self.condition:
            self.awaiting_input = {"node": node_id, **spec}
            self._input_ready, self._input_value = False, None
            self.status = "paused"
            self.waiting_node = node_id
            self.paused_started = time.time()
            self.condition.notify_all()
        self.event("input_requested", node=node_id, message=spec.get("prompt", ""), request=spec)
        with self.condition:
            answered = self.condition.wait_for(
                lambda: self._input_ready or self.cancel_requested,
                timeout=timeout if timeout and timeout > 0 else None,
            )
            self.paused_total += max(0.0, time.time() - (self.paused_started or time.time()))
            self.paused_started = None
            self.awaiting_input = None
            self.waiting_node = None
            cancelled = self.cancel_requested
            value = self._input_value
            if not cancelled:
                self.status = "running"
            self.condition.notify_all()
        if cancelled:
            raise RunCancelled()
        if not answered:
            self.event("input_timeout", node=node_id, message="No answer arrived in time")
            return None, True
        self.event("input_received", node=node_id, value=value, message="Answer received")
        return value, False

    def provide_input(self, value) -> None:
        """Answer the ``human`` node this run is waiting on."""
        with self.condition:
            if self.awaiting_input is None or self._input_ready:
                raise ValueError("This run is not waiting for input")
            self._input_value = normalize_answer(self.awaiting_input, value)
            self._input_ready = True
            self.condition.notify_all()

    def _check_cancel(self) -> None:
        self.check_limits()

    def set_swarm(self, snapshot: dict | None) -> None:
        """Publish the latest swarm state on the run for snapshots and the protocol."""
        bounded = json_safe(snapshot, 160_000) if snapshot else None
        with self.condition:
            self.swarm = bounded
            self.updated = time.time()
            self.condition.notify_all()

    def check_limits(self, timeout: float | None = None) -> None:
        """Raise when the run was cancelled or its active time exceeded ``timeout``."""
        with self.condition:
            if self.cancel_requested:
                raise RunCancelled()
            if (timeout is not None and self.started is not None
                    and self.active_elapsed_locked() > timeout):
                raise ValueError(f"Run exceeded timeout={timeout:.0f}s")


def _string(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def normalize_answer(spec: dict, value):
    """Check a human answer against the kind of question that was asked."""
    kind = spec.get("kind", "approve")
    if kind == "approve":
        if isinstance(value, bool):
            return value
        answer = _APPROVE_WORDS.get(str(value).strip().lower())
        if answer is None:
            raise ValueError("Answer with true (approve) or false (reject)")
        return answer
    if kind == "choice":
        choices = [str(choice) for choice in spec.get("choices") or []]
        if str(value) not in choices:
            raise ValueError(f"Choose one of: {', '.join(choices)}")
        return str(value)
    return "" if value is None else str(value)


_JSON_WHITESPACE = " \t\r\n"


def _looks_like_json(text: str, start: int) -> bool:
    """Cheap pre-screen before parsing a candidate brace/bracket in prose."""
    position = start + 1
    length = len(text)
    while position < length and text[position] in _JSON_WHITESPACE:
        position += 1
    if position >= length:
        return False
    if text[start] == "{":
        return text[position] in '"}'
    return text[position] in '[]"{-0123456789tfn'


def extract_json_object(text: str) -> dict | None:
    """Return the first balanced JSON object in ``text`` (code fences are fine), or ``None``."""
    decoder = json.JSONDecoder()
    index = text.find("{")
    while index >= 0:
        if _looks_like_json(text, index):
            try:
                value, _ = decoder.raw_decode(text, index)
            except json.JSONDecodeError:
                index = text.find("{", index + 1)
                continue
            if isinstance(value, dict):
                return value
        index = text.find("{", index + 1)
    return None


def extract_json_value(text: str):
    """Return the first JSON object or array in text, or a bare JSON value."""
    decoder = json.JSONDecoder()
    index = 0
    while True:
        object_at = text.find("{", index)
        array_at = text.find("[", index)
        if object_at < 0 and array_at < 0:
            break
        if object_at < 0:
            start = array_at
        elif array_at < 0:
            start = object_at
        else:
            start = min(object_at, array_at)
        if _looks_like_json(text, start):
            try:
                value, _ = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                index = start + 1
                continue
            return value
        index = start + 1
    stripped = text.strip()
    if not stripped:
        return None
    offset = len(text) - len(text.lstrip())
    try:
        return decoder.raw_decode(text, offset)[0]
    except json.JSONDecodeError:
        return None


def _choose_next(node: dict, output, outgoing: dict, steps: int, run: LiveRun):
    edges = outgoing.get(node["id"], [])
    if not edges:
        return None
    if node["type"] == "condition":
        branch = "true" if bool(isinstance(output, dict) and output.get("result")) else "false"
        for edge in edges:
            if edge.get("when") == branch:
                return edge
        for edge in edges:
            if edge.get("when") == "always":
                return edge
        raise ValueError(
            f"Condition {node['id']} evaluated {branch} but has no matching branch"
        )
    return edges[0]


def execute_agent(run: LiveRun, agent: dict, gateway, root: Path,
                  invoke_child=None, depth: int = 0, os_access: bool = False) -> None:
    """Execute one AML flow until completion, failure, or cancellation.

    ``root`` is the Studio root; abilities are confined to ``<root>/agent-workspace``.
    """
    nodes = {node["id"]: node for node in agent.get("nodes", [])}
    outgoing: dict[str, list[dict]] = {}
    for edge in agent.get("edges", []):
        outgoing.setdefault(edge["from"], []).append(edge)
    starts = [node for node in agent.get("nodes", []) if node["type"] == "start"]
    if not starts:
        run.finish("failed", error="Agent has no start node")
        return
    start_id = starts[0]["id"]
    context = {
        "input": run.input if isinstance(run.input, dict) else {"value": run.input},
        "vars": copy.deepcopy(agent.get("vars") or {}),
        "last": None,
        "nodes": {},
        "agent": {"id": agent["id"], "name": agent.get("name"), "model": agent.get("model", "")},
        "run": {"id": run.id, "trigger": run.trigger, "dry_run": run.dry_run},
        "now": datetime.now().isoformat(timespec="seconds"),
    }
    abilities = {ability["id"]: ability for ability in agent.get("abilities", [])}
    settings = agent.get("settings", {})
    max_steps = run.max_steps
    timeout = run.timeout
    on_error = settings.get("on_error", "stop")
    run.vars = context["vars"]
    run.start()
    if run.is_final():
        return
    current_id = start_id
    try:
        while current_id:
            if run.steps >= max_steps:
                raise ValueError(f"Run exceeded max_steps={max_steps}")
            run.check_limits(timeout)
            node = nodes.get(current_id)
            if node is None:
                raise ValueError(f"Flow points at missing node {current_id}")
            run.before_node(node["id"])
            run.steps += 1
            run.event("node_started", node=node["id"], label=node.get("label"),
                      node_type=node["type"])
            data = node.get("data") or {}
            retries = max(0, min(5, int(data.get("retry", 0) or 0)))
            retry_delay = max(0.0, min(30.0, float(data.get("retry_delay", 1) or 1)))
            attempt = 0
            node_started = time.time()
            node_status = "ok"
            while True:
                try:
                    output = _run_node(
                        node, data, context, run, agent, gateway, root,
                        abilities, invoke_child, depth, os_access,
                    )
                    break
                except RunCancelled:
                    raise
                except Exception as error:  # noqa: BLE001 - node failures are data
                    if attempt < retries:
                        try:
                            run.check_limits(timeout)
                        except Exception:
                            # The deadline expired while the node was failing:
                            # publish the failure before the limit aborts the run.
                            run.event("node_failed", node=node["id"], error=str(error))
                            raise
                        attempt += 1
                        run.event(
                            "log", node=node["id"], level="warning",
                            message=f"Retry {attempt}/{retries} after {error}",
                        )
                        if retry_delay and not run.dry_run:
                            _sleep_cancelable(run, retry_delay)
                        continue
                    if on_error == "continue":
                        output = {"error": str(error), "node": node["id"]}
                        run.event("node_failed", node=node["id"], error=str(error),
                                  message="Continuing after error")
                        run.check_limits(timeout)
                        node_status = "error"
                        break
                    run.event("node_failed", node=node["id"], error=str(error))
                    run.check_limits(timeout)
                    raise
            context["nodes"][node["id"]] = output
            context["last"] = output
            run.event("node_finished", node=node["id"], label=node.get("label"),
                      status=node_status,
                      output=json_safe(output, 12000),
                      elapsed_ms=round((time.time() - node_started) * 1000))
            if node["type"] == "end":
                final = output
                if isinstance(output, dict) and "output" in output:
                    final = output["output"]
                run.finish("completed", output=final)
                return
            edge = _choose_next(node, output, outgoing, run.steps, run)
            if edge is None:
                if node["type"] != "end":
                    raise ValueError(f"Node {node['id']} has no outgoing edge")
                run.finish("completed", output=output)
                return
            current_id = edge["to"]
        run.finish("completed", output=context.get("last"))
    except RunCancelled:
        run.finish("cancelled", error="Run cancelled")
    except Exception as error:  # noqa: BLE001 - persisted as run failure
        if run.cancel_requested:
            run.finish("cancelled", error="Run cancelled")
            return
        detail = str(error)
        run.event("log", level="error", message=detail,
                  traceback=traceback.format_exc(limit=4))
        run.finish("failed", error=detail)


def _run_node(node, data, context, run, agent, gateway, root,
              abilities, invoke_child, depth, os_access: bool = False):
    node_type = node["type"]
    if node_type in {"start", "note"}:
        return context.get("last") if node_type == "note" and context.get("last") is not None else run.input
    if node_type == "end":
        template = data.get("output", "{{ last }}")
        return {"output": render_template(template, context)}
    if node_type == "condition":
        expression = str(data.get("expression") or "true")
        result = render_template("{{ " + expression + " }}", context)
        return {"result": bool(result), "value": result, "expression": expression}
    if node_type == "assert":
        expression = str(data.get("expression") or "true")
        value = render_template("{{ " + expression + " }}", context)
        if not bool(value):
            message_context = {**context, "value": value, "expression": expression}
            message = _string(render_template(str(data.get("message") or ""), message_context)).strip()
            raise ValueError(f"Assertion failed at {node['id']}: {message or expression}")
        return {"ok": True, "value": value, "expression": expression}
    if node_type == "validate":
        target = render_data(data.get("target", ""), context)
        if target in (None, "", {}):
            target = context.get("last")
        schema = data.get("schema")
        if not isinstance(schema, dict):
            raise ValueError(f"Validate node {node['id']} needs a JSON schema object")
        definition_errors = schema_errors(schema)
        if definition_errors:
            raise ValueError(f"Validate node {node['id']} has an invalid schema: "
                             + "; ".join(definition_errors[:3]))
        errors = validate_value(target, schema)
        mode = str(data.get("mode") or "fail").lower()
        run.event("validation", node=node["id"], ok=not errors, mode=mode,
                  error_count=len(errors), errors=json_safe(errors, 8000))
        if errors and mode != "warn":
            detail = "; ".join(f"{item['path']}: {item['message']}" for item in errors[:5])
            raise ValueError(f"Validate node {node['id']} rejected the value: {detail}")
        return {"valid": not errors, "errors": errors, "value": target, "mode": mode}
    if node_type == "llm":
        return _run_llm(node, data, context, run, agent, gateway)
    if node_type == "agent":
        return _run_agent(node, data, context, run, agent, gateway, root, abilities,
                          os_access)
    if node_type == "swarm":
        return _run_swarm_node(node, data, context, run, agent, gateway, root, abilities,
                               os_access)
    if node_type == "human":
        return _run_human(node, data, context, run)
    if node_type == "foreach":
        return _run_foreach(node, data, context, run, invoke_child, depth)
    if node_type == "tool":
        ability_id = str(data.get("ability") or "")
        ability = abilities.get(ability_id)
        if not ability:
            raise ValueError(f"Unknown ability: {ability_id}")
        if not ability.get("enabled", True):
            raise ValueError(f"Ability {ability_id} is disabled")
        raw_input = render_data(data.get("input"), context)
        if raw_input in (None, "", {}):
            raw_input = context.get("last")
        run.event("node_input", node=node["id"], input=json_safe(raw_input, 4000))
        run.check_limits(run.timeout)
        if getattr(run, "autonomous", False) and ability.get("type") == "ask_user":
            return _autonomous_ask_user(raw_input if isinstance(raw_input, dict) else {})
        result = execute_ability(ability, raw_input, context, root, run.dry_run,
                                 cancelled=run.stop, os_access=os_access,
                                 permissions=run.permissions,
                                 confirm=(_autonomous_confirm(run, node["id"])
                                          if getattr(run, "autonomous", False) else None))
        run.check_limits(run.timeout)
        if (isinstance(result, dict) and result.get("ok") is False
                and result.get("permission") in {"deny", "confirm"}):
            raise ValueError(str(result.get("error") or "The tool call was denied"))
        return result
    if node_type == "transform":
        rendered = None
        if str(data.get("template") or "").strip():
            rendered = render_data(data.get("template"), context)
            if str(data.get("format") or "text").lower() == "json" and isinstance(rendered, str):
                try:
                    rendered = json.loads(rendered)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Transform output is not valid JSON: {error}") from error
        assigned = {}
        assignments = data.get("assign")
        if isinstance(assignments, dict):
            for key, value in assignments.items():
                assigned[str(key)] = render_data(value, context)
            context["vars"].update(assigned)
        return {
            "value": rendered if rendered is not None else assigned if assigned else context.get("last"),
            "assigned": assigned,
        }
    if node_type == "delay":
        seconds = min(300.0, max(0.0, float(data.get("seconds", 1) or 0)))
        if not run.dry_run:
            _sleep_cancelable(run, seconds)
        return {"delayed": seconds, "dry_run": run.dry_run}
    if node_type == "memory":
        ability = {"id": "memory", "type": "memory", "config": {}, "enabled": True}
        params = {
            "action": data.get("action", "get"),
            "key": render_data(data.get("key", ""), context),
            "value": render_data(data.get("value", ""), context),
        }
        return execute_ability(ability, params, context, root, run.dry_run,
                               cancelled=run.stop, os_access=os_access,
                               permissions=run.permissions,
                               confirm=(_autonomous_confirm(run, node["id"])
                                        if getattr(run, "autonomous", False) else None))
    if node_type == "subagent":
        if invoke_child is None:
            raise ValueError("Child agents are unavailable in this runtime")
        if depth >= 3:
            raise ValueError("Agent nesting exceeds the maximum depth of 3")
        target = str(data.get("agent") or "")
        if not target:
            raise ValueError("Agent node needs a target agent id")
        child_input = render_data(data.get("input", "{{ last }}"), context)
        run.event("node_input", node=node["id"], input=json_safe(child_input, 4000))
        return invoke_child(target, child_input, run, depth + 1)
    raise ValueError(f"Unsupported node type: {node_type}")


def _resolve_model(data: dict, agent: dict, gateway) -> str:
    """The model for an ``llm`` or ``agent`` node: node, then agent, then the only one."""
    model = str(data.get("model") or agent.get("model") or "").strip()
    if model:
        return model
    candidates = [
        entry for entry in gateway.catalog()
        if entry.get("available") and entry.get("capabilities", {}).get("chat")
    ]
    if len(candidates) == 1:
        return candidates[0]["id"]
    if not candidates:
        raise ValueError("No chat model is available; select a model for this agent")
    raise ValueError("Choose a model in agent settings or on the node")


def _model_candidates(data: dict, agent: dict, gateway) -> list[str]:
    """The main model followed by an optional fallback, without duplicates."""
    primary = _resolve_model(data, agent, gateway)
    fallback = str(data.get("fallback_model") or "").strip()
    return [primary, fallback] if fallback and fallback != primary else [primary]


class _RunCancel:
    """Gateway cancellation whose own ``set()`` does not cancel the whole run.

    ``ModelGateway.stream`` sets the event in its ``finally`` block.  Exposing the
    run's event directly would therefore mark a normally completed call as
    cancelled; this proxy keeps the gateway's local stop separate.
    """

    def __init__(self, run: LiveRun):
        self.run = run
        self.requested = threading.Event()
        self.expired = False

    def is_set(self) -> bool:
        return self.requested.is_set() or self.run.stop.is_set()

    def set(self) -> None:
        self.requested.set()

    def expire(self) -> None:
        self.expired = True
        self.requested.set()


def _chat(gateway, agent: dict, model: str, messages: list[dict], data: dict,
          default_temperature: float, default_tokens: int,
          run: LiveRun | None = None, tools: list[dict] | None = None,
          node_id: str | None = None, iteration: int = 0) -> dict:
    settings = agent.get("model_settings") or {}
    temperature = data.get("temperature")
    prepared_messages = [
        ({**item, "content": system_tail(item.get("content"))}
         if item.get("role") == "system" else item)
        for item in messages
    ]
    config = {
        "model": model,
        "messages": prepared_messages,
        "temperature": float(default_temperature if temperature in (None, "") else temperature),
        "top_p": float(settings.get("top_p", 0.95)),
        "max_tokens": int(data.get("max_tokens") or default_tokens),
        "device": settings.get("device", "auto"),
        "telemetry_lane": "agent-flow",
    }
    if tools:
        # Native function calling where supported; the prompt and DSML parser stay
        # as the fallback for every other backend.
        config["tools"] = tools
    stream = getattr(gateway, "stream", None)
    if run is not None and callable(stream):
        scope = _RunCancel(run)
        remaining = run.timeout - run.active_elapsed()
        if remaining <= 0:
            run.check_limits(run.timeout)
        timer = threading.Timer(max(0.01, remaining), scope.expire)
        timer.daemon = True
        timer.start()
        final: dict = {}
        live = run is not None and bool(node_id)
        pending = ""
        pending_reasoning = ""
        last_emit = 0.0

        def emit(kind: str, text: str) -> None:
            """Publish every character, even when one burst exceeds the event cap."""
            while text:
                run.event(kind, node=node_id, iteration=iteration, text=text[:4000])
                text = text[4000:]

        try:
            for event in stream(config, scope):
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "delta" and live:
                    pending += str(event.get("text") or "")
                elif kind == "reasoning" and live:
                    pending_reasoning += str(event.get("text") or "")
                elif kind == "done":
                    final = event
                elif kind == "error":
                    raise ValueError(str(event.get("error") or "The model call failed"))
                if live and (pending or pending_reasoning):
                    now = time.time()
                    if now - last_emit >= 0.12:
                        if pending:
                            emit("assistant_delta", pending)
                            pending = ""
                        if pending_reasoning:
                            emit("reasoning_delta", pending_reasoning)
                            pending_reasoning = ""
                        last_emit = now
        finally:
            timer.cancel()
            if live:
                if pending:
                    emit("assistant_delta", pending)
                if pending_reasoning:
                    emit("reasoning_delta", pending_reasoning)
        run.check_limits(run.timeout)
        if scope.expired:
            raise ValueError(f"Run exceeded timeout={run.timeout:.0f}s")
        if not final:
            raise ValueError("The model returned no final response")
        return final
    result = gateway.chat(config)
    if run is not None:
        run.check_limits(run.timeout)
    return result


def _chat_with_fallback(node, models: list[str], gateway, agent: dict, messages: list[dict],
                        data: dict, default_temperature: float, default_tokens: int,
                        run: LiveRun, tools: list[dict] | None = None,
                        start_index: int = 0, node_id: str | None = None,
                        iteration: int = 0) -> tuple[dict, int, str]:
    """Call the primary model, then the fallback if the provider fails."""
    index = max(0, min(start_index, len(models) - 1))
    while True:
        model = models[index]
        try:
            result = _chat(gateway, agent, model, messages, data, default_temperature,
                           default_tokens, run, tools, node_id=node_id, iteration=iteration)
            return result, index, model
        except RunCancelled:
            raise
        except Exception as failure:  # noqa: BLE001 - the fallback is the recovery path
            run.check_limits(run.timeout)
            if index + 1 >= len(models):
                raise
            next_model = models[index + 1]
            run.event("log", node=node["id"], level="warning",
                      message=(f"Model {model} failed ({failure}); falling back to "
                               f"{next_model}"))
            index += 1


def _run_llm(node, data, context, run, agent, gateway):
    prompt = render_data(data.get("prompt", ""), context)
    if prompt in (None, "", {}):
        prompt = context.get("last")
    prompt_text = _string(prompt)
    system = _string(render_data(data.get("system", ""), context)).strip()
    response_format = str(data.get("format") or "text").lower()
    if response_format == "json":
        system = (system + "\n\n" if system else "") + (
            "Reply with one valid JSON value and no other text. "
            "Use an object when the result has named fields."
        )
    run.event("node_input", node=node["id"], input=prompt_text[:4000])
    if run.dry_run:
        result = {
            "text": f"[test mode] {prompt_text[:240]}",
            "model": str(data.get("model") or agent.get("model") or "") or "test-mode",
            "dry_run": True,
            "usage": {"completion_tokens": 0},
        }
        if response_format == "json":
            result["json"] = None
            result["format"] = "json"
        return result
    models = _model_candidates(data, agent, gateway)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt_text})
    run.check_limits(run.timeout)
    result, _model_index, model = _chat_with_fallback(
        node, models, gateway, agent, messages, data, 0.7, 512, run,
        node_id=node["id"],
    )
    run.check_limits(run.timeout)
    reply = str(result.get("reply") or "")
    output = {
        "text": reply,
        "model": model,
        "usage": result.get("usage", {}),
        "elapsed": result.get("elapsed", 0.0),
        "prompt_format": result.get("prompt_format", ""),
    }
    if response_format == "json":
        parsed = extract_json_value(reply)
        if parsed is None:
            raise ValueError(
                f"LLM node {node['id']} was asked for JSON but the model returned no JSON value; "
                "tell it to reply with a single JSON value, or change the node format to text"
            )
        output["json"] = parsed
        output["format"] = "json"
    return output


def _autonomous_ask_user(params: dict) -> dict:
    """A non-blocking answer shape for an ask_user ability in autonomous mode."""
    options = params.get("options") if isinstance(params, dict) else []
    offered = "; ".join(str(item) for item in (options or [])[:8]) \
        if isinstance(options, list) else ""
    return {
        "ok": True, "autonomous": True, "selected": "",
        "note": ("Autonomous mode is enabled and no user is available to answer. "
                 "Do not ask again; choose the safest reasonable option yourself, "
                 "record the assumption in your summary, and continue."
                 + (f" Options offered: {offered}." if offered else "")),
    }


def _autonomous_confirm(run: LiveRun, node_id: str = "", iteration: int = 0):
    """Approve a confirm-gated ability for an autonomous run and log the decision."""
    def confirm(tool_type: str, params: dict, reason: str = "") -> bool:
        run.event("log", node=node_id or None, iteration=iteration, level="info",
                  message=(f"Autonomous mode approved {tool_type}"
                           + (f" ({reason})" if reason else "")))
        return True
    return confirm


def _tool_instructions(system: str, tools: list[dict], autonomous: bool = False) -> str:
    """The system prompt that teaches any chat model the JSON tool protocol."""
    lines = [system] if system else []
    if tools:
        lines.append("You can use tools to complete the task. Available tools:")
        for tool in tools:
            meta = ABILITY_TYPES.get(tool["type"], {})
            keys = format_tool_inputs(tool["type"], tool.get("params") or meta.get("params", []))
            lines.append(
                f"- {tool['id']} ({tool['type']}): {meta.get('description', '')} "
                f"Input keys: {keys}."
            )
        lines.append(
            "Reply with ONLY one JSON object and nothing else, using one of these forms:\n"
            '{"tool": "<tool id>", "input": {<input keys>}}\n'
            '{"calls": [{"tool": "<tool id>", "input": {...}}, ...]}\n'
            '{"plan": [{"text": "<step>", "status": "pending|active|done"}]}\n'
            "Put the input keys directly inside input; never wrap them in another "
            "input or arguments object. Native tool calls pass the same keys directly "
            "as arguments. Required keys are marked (required).\n"
            'Example: {"tool": "file.read", "input": {"path": "src/main.py"}}\n'
            "You will receive the result of each tool and may then call another tool. "
            "Use a plan when the task has several steps, and keep it current."
        )
    else:
        lines.append("No tools are available for this task.")
    lines.append('When you have the answer, reply with ONLY:\n{"final": "<your complete answer>"}')
    if autonomous:
        lines.append(
            "Autonomous mode is ON: do not ask the user for input or wait for approval. "
            "Make safe assumptions, use the tools to keep making concrete progress, "
            "avoid repeating identical calls, and finish with the final answer only "
            "when the task is complete and verified.")
    return system_tail("\n\n".join(lines))


def normalize_plan(value) -> list[dict]:
    """Normalise a model's plan into ``[{text, status}]`` for the run event log."""
    if isinstance(value, dict):
        if any(key in value for key in ("text", "title")):
            value = [value]
        else:
            for key in ("todos", "steps", "plan", "items", "tasks", "list"):
                if key in value:
                    value = value[key]
                    break
            else:
                value = []
    if isinstance(value, (str, bytes)):
        text = str(value).strip()
        parsed = None
        if text[:1] in {"[", "{"}:
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError):
                parsed = None
        if isinstance(parsed, (list, dict)):
            return normalize_plan(parsed)
        value = [text] if text else []
    if not isinstance(value, (list, tuple)):
        return []
    items = []
    for entry in list(value)[:40]:
        if isinstance(entry, str):
            items.append({"text": entry[:300], "status": "pending"})
        elif isinstance(entry, dict):
            text = str(entry.get("text") or entry.get("title")
                       or entry.get("task") or entry.get("step") or "").strip()[:300]
            if not text:
                continue
            status = str(entry.get("status") or "pending").lower()
            items.append({"text": text, "status": status if status in
                          {"pending", "active", "done"} else "pending"})
    return items


def _action_tool_id(action: dict) -> str:
    """The tool a raw action names, in canonical or provider shape."""
    if not isinstance(action, dict):
        return ""
    function = action.get("function") if isinstance(action.get("function"), dict) else {}
    return clean_tool_id(function.get("name") or action.get("tool") or action.get("name")
                         or "")


def _normalise_call(call: dict) -> dict | None:
    """One call reduced to ``{"tool", "input"}``; ``None`` when it has no name."""
    tool_id = _action_tool_id(call)
    if not tool_id:
        return None
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    arguments = function.get("arguments")
    if arguments is None:
        arguments = call.get("input", call.get("arguments", call.get("args")))
    if arguments is None:
        # Protocol envelopes occasionally put their payload beside the tool
        # name, and some models flatten input keys beside the tool name
        # (``{"tool": "file.read", "path": "a.py"}``) instead of nesting
        # them under ``input``.  Keep them so the call does not arrive empty,
        # stripping only keys consumed by the envelope/id and provider wrapper.
        consumed = {"function"}
        if not function.get("name"):
            if call.get("tool"):
                consumed.add("tool")
            elif call.get("name"):
                consumed.add("name")
        arguments = {key: value for key, value in call.items()
                     if key not in consumed} or None
    if isinstance(arguments, str):
        text = clean_tool_text(arguments).strip()
        if text[:1] in {"{", "["}:
            try:
                arguments = json.loads(text)
            except (TypeError, ValueError):
                pass
    return {"tool": tool_id, "input": clean_tool_value(arguments)}


def _envelope_calls(action: dict, depth: int = 0) -> list[dict] | None:
    """The calls inside ``{"tool": "calls", ...}``, or ``None`` for a real tool.

    Envelope nesting varies: the batch can sit under ``input``, under another
    ``input``/``calls`` object, or beside the tool name.  Every layer is
    unwrapped so no literal tool named ``calls`` reaches the executor.
    """
    if not isinstance(action, dict) or depth > 5:
        return None
    tool_id = _action_tool_id(action).lower()
    if tool_id in _ENVELOPE_CALLS:
        payload = action.get("input", action.get("arguments", action.get("args")))
        if payload is None:
            payload = {key: action[key] for key in
                       ("calls", "tools", "tool_calls", "input") if key in action}
            payload = payload or None
    elif not tool_id:
        payload = action
    else:
        return None
    return _calls_from_envelope_payload(payload, depth)


def _calls_from_envelope_payload(payload, depth: int) -> list[dict] | None:
    """Expand a calls envelope payload of nested objects and lists into calls."""
    if depth > 6:
        return None
    for _ in range(6):
        if isinstance(payload, str):
            text = clean_tool_text(payload).strip()
            if text[:1] not in {"[", "{"}:
                return None
            try:
                payload = json.loads(text)
            except (TypeError, ValueError):
                return None
        if not isinstance(payload, dict) or _action_tool_id(payload):
            break
        nested = None
        for key in ("calls", "tools", "tool_calls", "input", "arguments", "args"):
            if key in payload:
                nested = payload[key]
                break
        if nested is None:
            break
        payload = nested
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, (list, tuple)):
        return None
    calls: list[dict] = []
    for item in list(payload)[:8]:
        if not isinstance(item, dict):
            continue
        item_name = _action_tool_id(item).lower()
        if item_name in _ENVELOPE_CALLS or not item_name:
            # A generic envelope that expands to nothing is not a real tool.
            nested_calls = _envelope_calls(item, depth + 1)
            if nested_calls:
                calls.extend(nested_calls)
                if len(calls) >= 8:
                    break
            continue
        call = _normalise_call(item)
        if call is not None:
            calls.append(call)
        if len(calls) >= 8:
            break
    return calls[:8] if calls else None


def _envelope_plan(action: dict) -> list | None:
    """A plan written as ``{"tool": "plan", "input": ...}``, or ``None``.

    Models usually wrap the step list in ``steps``/``todos``, but a single
    step written directly as ``{"text": ..., "status": ...}`` is the same
    update.  A bare string is one pending step as well.
    """
    if _action_tool_id(action).lower() not in _ENVELOPE_PLANS:
        return None
    value = action.get("input", action.get("arguments", action.get("args")))
    if value in (None, {}):
        value = action
    for _ in range(3):
        if isinstance(value, (list, tuple)):
            return list(value)[:40]
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text[:1] in {"[", "{"}:
                try:
                    value = json.loads(text)
                    continue
                except (TypeError, ValueError):
                    pass
            return [{"text": text, "status": "pending"}]
        if not isinstance(value, dict):
            return None
        for key in ("plan", "steps", "todos", "items", "tasks", "list", "input"):
            if key in value:
                value = value[key]
                break
        else:
            text = (value.get("text") or value.get("title") or value.get("step")
                    or value.get("task"))
            if not str(text or "").strip():
                return None
            step = {"text": text}
            if "status" in value:
                step["status"] = value["status"]
            return [step]
    return None


def _envelope_final(action: dict) -> str | None:
    """A final answer written as ``{"tool": "final", "input": ...}``, or ``None``."""
    if _action_tool_id(action).lower() != "final":
        return None
    value = action.get("input", action.get("arguments", action.get("args")))
    for _ in range(2):
        if not isinstance(value, dict):
            break
        for key in ("final", "text", "answer", "input"):
            if key in value:
                value = value[key]
                break
        else:
            return None
    return value if isinstance(value, str) and value.strip() else None


_ENVELOPE_CALLS = frozenset({"calls", "tools", "tool_calls"})
_ENVELOPE_PLANS = frozenset({"plan", "todos"})


def normalize_tool_calls(action: dict) -> list[dict]:
    """Accept the canonical calls list and the provider's native JSON shapes."""
    if _action_tool_id(action).lower() in _ENVELOPE_CALLS:
        return _envelope_calls(action) or []
    raw = action.get("calls", action.get("tools"))
    if raw is None:
        raw = action.get("tool_calls")
    if raw is None and isinstance(action.get("function_call"), dict):
        raw = [action["function_call"]]
    if isinstance(raw, list):
        calls = [item for item in raw[:8] if isinstance(item, dict)]
    elif isinstance(raw, dict):
        calls = [raw]
    elif "tool" in action or "function" in action:
        calls = [action]
    else:
        calls = []
    normalised = []
    for call in calls:
        item = _normalise_call(call)
        if item is not None:
            normalised.append(item)
    return normalised


def _input_wrapped_call(action: dict,
                       known_tools: set[str] | None = None) -> dict | None:
    """A call a model wrapped as ``{"input": {"tool": ...}}``.

    Some endpoints use ``input`` as the envelope key and also copy it into the
    tool slot.  The payload still names a real ability, so execute that ability
    instead of failing the round on an ability literally called ``input``.  The
    repair only applies when the named tool is granted (or is a dotted standard
    ability when no tool list is supplied), so a custom ability called
    ``input`` is not hijacked.
    """
    if _action_tool_id(action).lower() != "input":
        return None
    payload = action.get("input", action.get("arguments"))
    if not isinstance(payload, dict):
        return None
    tool_id = _action_tool_id(payload)
    if not tool_id:
        return None
    if known_tools is not None and tool_id not in known_tools:
        return None
    if known_tools is None and "." not in tool_id:
        return None
    arguments = {key: value for key, value in payload.items()
                 if key not in {"tool", "name", "function"}}
    arguments = {**{key: value for key, value in action.items()
                    if key not in {"tool", "input", "arguments", "name"}},
                 **arguments}
    return {"tool": tool_id, "input": arguments}


def _normalise_action(action: dict,
                      known_tools: set[str] | None = None) -> tuple[dict, list[dict]]:
    """Repair a protocol envelope that the model wrote as a tool call.

    ``calls``, ``plan`` and ``final`` describe the reply shape in the prompt,
    not abilities.  DeepSeek sometimes copies one of those keys into the tool
    name while keeping the payload it wraps: ``{"tool": "calls", "input":
    [...]}`` is the batch inside it and ``{"tool": "plan", "steps": [...]}``
    is a plan update.  Treating either as an unknown ability failed the turn.
    """
    wrapped = _input_wrapped_call(action, known_tools)
    if wrapped is not None:
        action = wrapped
    plan = _envelope_plan(action)
    if plan is not None:
        return {"plan": normalize_plan(plan)}, []
    final = _envelope_final(action)
    if final is not None:
        return {"final": final}, []
    calls = normalize_tool_calls(action)
    if _action_tool_id(action).lower() in _ENVELOPE_CALLS:
        action = {"calls": calls}
    repaired: list[dict] = []
    repaired_envelope = False
    plan = None
    for call in calls:
        name = str(call.get("tool") or "").lower()
        if name in _ENVELOPE_PLANS:
            nested_plan = _envelope_plan(call)
            if nested_plan is not None:
                plan = nested_plan
                repaired_envelope = True
                continue
        elif name == "final":
            nested_final = _envelope_final(call)
            if nested_final is not None:
                action = {**action, "final": nested_final}
                repaired_envelope = True
                continue
        elif name in _ENVELOPE_CALLS:
            nested_calls = _envelope_calls(call)
            if nested_calls:
                repaired.extend(nested_calls)
                repaired_envelope = True
            # A generic envelope that expanded to nothing is not a tool.
            continue
        repaired.append(call)
    if plan is not None:
        action = {**action, "plan": normalize_plan(plan)}
    # The repaired batch can come from any accepted spelling.  Write it back
    # under the envelope key the model used when an envelope was unwrapped;
    # otherwise the swarm's action normaliser re-reads the raw key and tries to
    # execute a literal tool named "calls".  A provider's native ``tool_calls``
    # with no envelope stays byte-for-byte as the provider wrote it.
    if "calls" in action:
        action = {**action, "calls": repaired}
    if repaired_envelope:
        for key in ("tools", "tool_calls"):
            if key in action:
                action = {**action, key: repaired}
    return action, repaired[:8]


def parse_model_action(text: str,
                       known_tools: set[str] | None = None) -> tuple[dict | None, list[dict]]:
    """An action and its tool calls from JSON or a model's native tool markup.

    DSML is preferred: its parameters contain JSON objects, and a plain JSON
    scan would mistake one of them for the whole action.  A JSON action that
    *encloses* the markup is the exception — the model wrote its answer first
    and quoted call syntax inside it, so the JSON is the contract.  ``known_tools``
    lets a zero-argument DSML invoke use a granted dotless custom ability id.
    """
    found = extract_action_span(text)
    if found and json_action_outranks_markup(text, found[1:]):
        return _normalise_action(found[0], known_tools)
    action, calls = parse_dsml_action(text, known_tools)
    if action or calls:
        if calls:
            action = {**(action or {}), "calls": calls}
        return _normalise_action(action, known_tools)
    batch = extract_tool_call_batch(text)
    if batch:
        return _normalise_action({"calls": batch}, known_tools)
    if found is None:
        return None, []
    return _normalise_action(found[0], known_tools)


def _looks_like_action(text: str) -> bool:
    """Whether a non-JSON reply was probably an attempted agent action."""
    stripped = str(text or "").strip()
    if not stripped:
        return False
    if has_tool_markup(stripped):
        return True
    if not (stripped.startswith("{") or "```" in stripped):
        return False
    return any(f'"{key}"' in stripped for key in ("tool", "calls", "plan", "final"))


def _observation_json(value, limit: int) -> str:
    """A valid JSON observation that fits ``limit`` characters.

    Slicing ``json.dumps`` output cuts strings mid-escape and produces invalid
    JSON, which the next model turn cannot parse.  Fall back to a structured
    wrapper with a bounded preview instead.
    """
    safe = json_safe(value, limit)
    rendered = json.dumps(safe, ensure_ascii=False)
    if len(rendered) <= limit:
        return rendered
    preview = rendered[:max(0, limit - 160)]
    return json.dumps({"truncated": True, "original_json_chars": len(rendered),
                       "preview": preview}, ensure_ascii=False)


def _idempotent_call(tool_id: str, arguments: dict,
                     ability: dict | None = None) -> bool:
    """Whether retrying this call is safe when a temporary failure occurs."""
    ability = ability if isinstance(ability, dict) else {}
    ability_type = str(ability.get("type") or tool_id)
    config = ability.get("config") if isinstance(ability.get("config"), dict) else {}
    if ability_type == "http.fetch":
        method = str((arguments or {}).get("method") or config.get("method") or "GET").upper()
        return method in {"GET", "HEAD", "OPTIONS"}
    if ability_type == "sqlite.query":
        # execute_ability forces the configured write bit; model input cannot
        # widen it.  A writing statement must not be retried after a timeout.
        write = config.get("write")
        return not (write is True or str(write or "").strip().lower()
                    in {"1", "true", "yes", "on"})
    return True


def _compact_agent_messages(messages: list[dict], budget: int | None = None) -> None:
    """Drop the oldest tool rounds when a flow agent's history grows too large.

    The system prompt, the goal and the newest turns stay verbatim.  Dropped
    rounds leave a ledger naming the tools already called, so the model does not
    repeat work whose result it can no longer see.
    """
    budget = AGENT_CONTEXT_CHARS if budget is None else max(500, int(budget))
    if len(messages) <= 6:
        return
    total = sum(len(str(item.get("content") or "")) for item in messages)
    if total <= budget:
        return
    ledger_at = (2 if len(messages) > 2
                 and str(messages[2].get("content") or "").startswith(COMPACTED_AGENT_PREFIX)
                 else -1)
    body = 3 if ledger_at == 2 else 2
    dropped: list[dict] = []
    while total > budget and len(messages) - body > 4:
        # Drop a whole turn (an assistant message and every observation it
        # produced), never a fixed pair.  An empty-reply repair inserts a
        # user-only message, so slicing [i, i + 1] can orphan a tool result
        # from the call it answers.
        if messages[body].get("role") == "assistant":
            end = next((index for index in range(body + 1, len(messages))
                        if messages[index].get("role") == "assistant"), len(messages))
        else:
            end = body + 1
        if len(messages) - (end - body) < body + 4:
            break
        removed = messages[body:end]
        del messages[body:end]
        dropped.extend(removed)
        total -= sum(len(str(item.get("content") or "")) for item in removed)
    if not dropped:
        return
    called: list[str] = []
    for item in dropped:
        if item.get("role") != "assistant":
            continue
        _action, calls = parse_model_action(str(item.get("content") or ""))
        for call in calls[:8]:
            tool_id = str(call.get("tool") or "")
            if tool_id and tool_id not in called:
                called.append(tool_id)
    ledger = (COMPACTED_AGENT_PREFIX + " The final answer must use the remaining "
              "observations and the newest turns."
              + (f" Tools called earlier: {', '.join(called[:12])}." if called else ""))
    entry = {"role": "user", "content": ledger}
    if ledger_at == 2:
        messages[2] = entry
    else:
        messages.insert(2, entry)


def _run_agent(node, data, context, run, agent, gateway, root, abilities,
               os_access: bool = False):
    """An LLM that chooses abilities itself: reason, call a tool, observe, repeat."""
    autonomous = bool(getattr(run, "autonomous", False))
    goal = render_data(data.get("goal", ""), context)
    if goal in (None, "", {}):
        goal = context.get("last")
    goal_text = _string(goal)
    system = _string(render_data(data.get("system", ""), context)).strip()
    chosen = [str(item) for item in data.get("abilities") or []] or list(abilities)
    tools = [abilities[item] for item in chosen
             if item in abilities and abilities[item].get("enabled", True)]
    allowed = {tool["id"]: tool for tool in tools}
    requested_iterations = max(1, int(data.get("max_iterations", 6) or 6))
    limit = max(1, min(AUTONOMOUS_MAX_AGENT_ITERATIONS if autonomous
                       else MAX_AGENT_ITERATIONS, requested_iterations))
    run.event("node_input", node=node["id"], input=goal_text[:4000])
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    if run.dry_run:
        return {"text": f"[test mode] {goal_text[:240]}", "dry_run": True, "iterations": 0,
                "steps": [], "model": str(data.get("model") or agent.get("model") or "") or "test-mode",
                "usage": usage, "exhausted": False}
    models = _model_candidates(data, agent, gateway)
    model_index = 0
    model = models[0]
    messages = [{"role": "system",
                 "content": _tool_instructions(system, tools, autonomous)},
                {"role": "user", "content": goal_text}]
    steps: list[dict] = []
    duplicate_counts: dict[str, int] = {}
    format_repairs = 0
    repairs_allowed = (MAX_ACTION_REPAIRS * 4 if autonomous
                       else MAX_ACTION_REPAIRS)
    reply = ""
    iteration = 0
    while True:
        if iteration >= limit:
            recent = steps[-12:]
            progressed = any(not item.get("error") for item in recent)
            repeated = bool(duplicate_counts) and max(duplicate_counts.values()) >= 3
            if (autonomous and progressed and not repeated
                    and limit < AUTONOMOUS_MAX_AGENT_ITERATIONS):
                added = min(AUTONOMOUS_MAX_AGENT_ITERATIONS - limit,
                            max(6, requested_iterations))
                limit += added
                messages.append({"role": "user", "content": (
                    "The iteration limit was extended automatically because this "
                    "autonomous run is still making progress. Continue from the newest "
                    "tool results; do not repeat completed work or restart the survey. "
                    'Reply with {"final": "..."} only when the task is complete.'
                )})
                run.event("log", node=node["id"], iteration=iteration, level="info",
                          message=(f"Extended autonomous agent limit to {limit} "
                                   "tool rounds; continuing automatically"))
            else:
                break
        iteration += 1
        _compact_agent_messages(messages)
        run.check_limits(run.timeout)
        result, model_index, model = _chat_with_fallback(
            node, models, gateway, agent, messages, data, 0.3, 1024, run, tools,
            start_index=model_index, node_id=node["id"], iteration=iteration,
        )
        run.check_limits(run.timeout)
        reply = str(result.get("reply") or "")
        for key in usage:
            usage[key] += int((result.get("usage") or {}).get(key) or 0)
        action, calls = parse_model_action(reply, set(allowed))
        if action is None:
            empty_reply = (not str(reply).strip()
                           or str(reply).strip() in EMPTY_REPLIES)
            if format_repairs < repairs_allowed and (empty_reply or _looks_like_action(reply)):
                format_repairs += 1
                if reply.strip():
                    messages.append(assistant_turn(reply, result.get("reasoning") or "", 12_000))
                messages.append({"role": "user", "content": (
                    'Your reply was empty. Reply with {"final": "<answer>"} or call a tool.'
                    if empty_reply else
                    "That reply was not a valid action. Reply with only one JSON object: "
                    '{"tool": ..., "input": {...}}, {"calls": [...]}, {"plan": [...]} '
                    'or {"final": "..."}. Put input keys directly inside input; never '
                    "wrap them in another input or arguments object."
                )})
                run.event("log", node=node["id"], level="warning", iteration=iteration,
                          message=("The model returned an empty reply; asking for an answer"
                                   if empty_reply else
                                   "The model's action was malformed; asking for a "
                                   "corrected JSON reply"))
                continue
            text = usable_text(reply)
            if str(reply).strip() in EMPTY_REPLIES:
                text = ""
            if _looks_like_action(reply):
                text = ("The model kept returning a malformed action instead of a final "
                        "answer. Try again with a smaller task or a model that follows "
                        "the JSON action format.")
            return {"text": text, "iterations": iteration, "steps": steps, "model": model,
                    "usage": usage, "exhausted": False}
        plan = normalize_plan(action.get("plan")) if "plan" in action else None
        if plan is not None:
            run.event("plan", node=node["id"], iteration=iteration, plan=plan,
                      message=f"Plan updated ({len(plan)} steps)")
        if not calls:
            if "final" in action:
                final = action.get("final")
                text = usable_text(_string(final))
                if str(final).strip() in EMPTY_REPLIES:
                    text = ""
                if not text and format_repairs < repairs_allowed:
                    format_repairs += 1
                    messages.append(assistant_turn(reply, result.get("reasoning") or "", 12_000))
                    messages.append({"role": "user", "content": (
                        'Your final answer was empty. Reply with {"final": "<summary>"} '
                        "describing the result, or continue with a tool call."
                    )})
                    run.event("log", node=node["id"], level="warning", iteration=iteration,
                              message="The model finished with an empty answer; asking for a summary")
                    continue
                return {"text": text, "iterations": iteration, "steps": steps, "model": model,
                        "usage": usage, "exhausted": False}
            if plan is not None:
                messages.append(assistant_turn(reply, result.get("reasoning") or ""))
                messages.append({"role": "user", "content": (
                    "Plan recorded. Continue with a tool call, update the plan, "
                    "or reply with the final answer."
                )})
                continue
            if format_repairs < repairs_allowed:
                format_repairs += 1
                messages.append(assistant_turn(reply, result.get("reasoning") or "", 12_000))
                messages.append({"role": "user", "content": (
                    "That JSON object did not contain a tool call, a plan, or a final "
                    'answer. Reply with {"tool": ..., "input": {...}}, {"calls": [...]}, '
                    '{"plan": [...]} or {"final": "..."} only. Put input keys directly '
                    "inside input; never wrap them in another input or arguments object."
                )})
                run.event("log", node=node["id"], level="warning", iteration=iteration,
                          message="The model's JSON action was empty; asking for a usable action")
                continue
            final = reply
            text = usable_text(final)
            if str(final).strip() in EMPTY_REPLIES:
                text = ""
            return {"text": text, "iterations": iteration, "steps": steps, "model": model,
                    "usage": usage, "exhausted": False}
        observations: list[dict] = []
        for index, call in enumerate(calls):
            tool_id = call["tool"]
            tool_input = call["input"]
            resolved = resolve_tool_id(tool_id, allowed)
            if resolved:
                tool_id = resolved
            tool_input = normalise_tool_arguments(
                tool_id, tool_input, (allowed.get(tool_id) or {}).get("params"))
            run.event("tool_call", node=node["id"], iteration=iteration, index=index,
                      ability=tool_id, input=json_safe(tool_input, 4000),
                      message=f"Calling {tool_id}")
            step = {"iteration": iteration, "ability": tool_id,
                    "input": json_safe(tool_input, 4000)}
            signature = json.dumps({"tool": tool_id, "input": json_safe(tool_input, 4000)},
                                   sort_keys=True, default=str)
            duplicate_counts[signature] = duplicate_counts.get(signature, 0) + 1
            attempts = 0
            while True:
                attempts += 1
                try:
                    run.check_limits(run.timeout)
                    if tool_id not in allowed:
                        suggestion = nearest_tool_id(tool_id, allowed)
                        hint = f" Did you mean {suggestion!r}?" if suggestion else ""
                        raise ValueError(
                            f"Unknown tool {tool_id!r}.{hint} Available tools: "
                            f"{', '.join(allowed) or 'none'}"
                        )
                    missing = missing_required_arguments(
                        tool_id, tool_input, allowed[tool_id].get("config"))
                    if missing:
                        raise ValueError(missing_required_message(tool_id, missing))
                    if autonomous and (
                            tool_id == "ask_user"
                            or (allowed.get(tool_id) or {}).get("type") == "ask_user"):
                        observation = _autonomous_ask_user(
                            tool_input if isinstance(tool_input, dict) else {})
                        succeeded = True
                        break
                    tool = allowed[tool_id]
                    observation = execute_ability(
                        tool, tool_input, context, root, run.dry_run,
                        cancelled=run.stop, os_access=os_access,
                        permissions=run.permissions,
                        confirm=(_autonomous_confirm(run, node["id"], iteration)
                                 if autonomous else None))
                    run.check_limits(run.timeout)
                    succeeded = not (isinstance(observation, dict) and (
                        observation.get("ok") is False
                        or bool(observation.get("error"))))
                    break
                except RunCancelled:
                    raise
                except Exception as error:  # noqa: BLE001 - the model sees the failure and can adapt
                    run.check_limits(run.timeout)
                    observation = {"error": str(error)}
                    succeeded = False
                    retryable = (tool_id in allowed
                                 and allowed[tool_id].get("type") not in WRITE_ABILITY_TYPES
                                 and _idempotent_call(tool_id, tool_input, allowed[tool_id])
                                 and attempts < TOOL_ATTEMPTS
                                 and retryable_tool_failure(error))
                    if not retryable:
                        break
                    run.event("log", node=node["id"], iteration=iteration, index=index,
                              ability=tool_id, attempt=attempts + 1,
                              message=f"Retrying {tool_id} after a temporary failure")
            if duplicate_counts[signature] >= 3:
                hint = (
                    "You repeated the same tool call three times. Read the result, change "
                    "approach, or reply with the final answer." if succeeded else
                    "You repeated the same failing tool call three times. Change the input or "
                    "use another tool instead of retrying it unchanged.")
                observation = ({**observation, "hint": hint}
                               if isinstance(observation, dict)
                               else {"result": observation, "hint": hint})
            if not succeeded:
                error = observation.get("error") if isinstance(observation, dict) else observation
                hint = tool_failure_hint(tool_id, error)
                if hint:
                    observation = ({**observation, "hint": hint}
                                   if isinstance(observation, dict)
                                   else {"error": str(observation or "failed"), "hint": hint})
            if attempts > 1:
                step["attempts"] = attempts
            step["output"] = json_safe(observation, OBSERVATION_CHARS)
            if not succeeded:
                error_value = (observation.get("error") if isinstance(observation, dict)
                               else observation)
                step["error"] = str(error_value or "failed")
            steps.append(step)
            observations.append({"tool": tool_id, "ok": succeeded, "result": observation,
                                 "attempts": attempts})
            run.event("tool_result", node=node["id"], iteration=iteration, index=index,
                      ability=tool_id, ok=succeeded, attempts=attempts,
                      output=json_safe(observation, 4000),
                      message=f"{tool_id} {'returned' if succeeded else 'failed'}")
        messages.append(assistant_turn(reply, result.get("reasoning") or ""))
        envelope = new_envelope()
        if len(observations) == 1:
            tool_id = observations[0]["tool"]
            rendered = _observation_json(observations[0]["result"],
                                         OBSERVATION_CHARS - 160)
            framed = envelope.wrap(f"tool:{tool_id}", rendered)
            content = (f"Tool result for {tool_id}:\n{framed}\n\n"
                       "Use another tool, or reply with the final answer.")
        else:
            per_result = max(600, (OBSERVATION_MESSAGE_CHARS - 700)
                             // max(1, len(observations)))
            blocks = []
            for item in observations:
                rendered = _observation_json(item["result"],
                                             min(OBSERVATION_CHARS, per_result))
                status = "returned" if item["ok"] else "failed"
                blocks.append(f"{item['tool']} {status}:\n{rendered}")
            framed = envelope.wrap("tool_results", "\n\n".join(blocks))
            content = ("Tool results:\n\n" + framed +
                       "\n\nUse another tool, or reply with the final answer.")
        messages.append({"role": "user", "content": content})
    summary = f"Stopped after {limit} tool rounds without a final answer."
    return {"text": summary, "iterations": limit, "steps": steps, "model": model,
            "usage": usage, "exhausted": True}


def _run_swarm_node(node, data, context, run, agent, gateway, root, abilities,
                    os_access: bool = False):
    """Run a leader-driven swarm as one flow node."""
    goal = render_data(data.get("goal", ""), context)
    if goal in (None, "", {}):
        goal = context.get("last")
    goal_text = _string(goal)
    if not goal_text.strip():
        raise ValueError(f"Swarm node {node['id']} needs a goal")
    system = _string(render_data(data.get("system", ""), context)).strip()
    criteria = _string(render_data(data.get("criteria", ""), context)).strip()
    effort = str(data.get("effort") or "").strip().lower()
    if effort not in {"low", "medium", "high"}:
        effort = ""
    reflection = data.get("reflection") is not False
    adaptive_effort = data.get("adaptive_effort") is not False
    policy = agent.get("swarm") or {}
    if not isinstance(policy, dict):
        policy = {}
    max_agents = min(int(data.get("max_agents", 16) or 16), int(policy.get("max_agents", 16)))
    max_steps = min(int(data.get("max_steps", 6) or 6), int(policy.get("max_steps", 8)))
    rounds = min(int(data.get("rounds", 1) or 0), int(policy.get("max_rounds", 2)))
    max_seconds = min(int(data.get("max_seconds", 240) or 240),
                      int(policy.get("max_seconds", 300)))
    max_seconds = max(1, min(max_seconds, int(max(1.0, run.timeout - run.active_elapsed()))))
    allow_write = bool(data.get("write")) and bool(policy.get("allow_write"))
    allow_ipc = data.get("ipc") is not False and policy.get("allow_ipc", True) is not False
    shared_memory = (data.get("memory") is not False
                     and policy.get("shared_memory", True) is not False)
    chosen = [str(item) for item in data.get("tools") or []]
    if "*" in chosen:
        chosen = [ability_id for ability_id, ability in abilities.items()
                  if ability.get("enabled", True)]
    elif not chosen:
        chosen = [ability_id for ability_id, ability in abilities.items()
                  if ability.get("enabled", True)]
    tools = [abilities[ability_id] for ability_id in chosen
             if ability_id in abilities and abilities[ability_id].get("enabled", True)]
    if not allow_write:
        tools = [tool for tool in tools
                 if tool.get("type") not in WRITE_ABILITY_TYPES]
    specs = _render_swarm_agents(data.get("agents"), context)
    requested_delegate = data.get("delegate")
    if requested_delegate in (None, ""):
        # One explicit member with the default strategy is a delegation, not a team.
        delegate = (bool(specs) and len(specs) == 1
                    and str(data.get("strategy") or "auto") == "auto")
    else:
        delegate = (requested_delegate is True
                    or str(requested_delegate).strip().lower() == "true")
    model = _resolve_model(data, agent, gateway)
    leader_model = str(data.get("leader_model") or "").strip() or model
    limits = SwarmLimits.from_mapping({
        **{key: policy.get(key) for key in policy},
        "autonomous": bool(getattr(run, "autonomous", False)),
        "max_agents": max_agents,
        "max_steps": max_steps,
        "max_rounds": int(policy.get("max_rounds", 2)),
        "max_seconds": max_seconds,
        "max_messages": int(policy.get("max_messages", 200)),
        "max_message_chars": int(policy.get("max_message_chars", 4000)),
        "max_memory_entries": int(policy.get("max_memory_entries", 120)),
        "max_memory_chars": int(policy.get("max_memory_chars", 8000)),
    })
    run.event("node_input", node=node["id"], input=goal_text[:4000])
    if run.dry_run:
        criteria_list = [line.strip(" -•*\t") for line in criteria.splitlines()
                         if line.strip(" -•*\t")][:8]
        strategy_label = "delegate" if delegate else str(data.get("strategy") or "auto")
        output = {
            "text": f"[test mode] {goal_text[:240]}",
            "summary": "Test mode swarm", "agents": [], "completed": 0, "failed": 0,
            "messages": 0, "reviews": [], "blackboard": [], "changed_files": [],
            "strategy": strategy_label, "usage": {},
            "elapsed": 0.0, "dry_run": True, "success_criteria": criteria_list,
        }
        run.set_swarm({
            "id": f"swarm-{node['id']}-test", "status": "completed",
            "goal": goal_text[:4000], "strategy": output["strategy"],
            "round": 0, "phase": "synthesis", "model": model,
            "leader_model": leader_model, "agents": [], "messages": [],
            "blackboard": [], "reviews": [], "changed_files": [],
            "success_criteria": criteria_list, "unmet_criteria": [], "gaps": [],
            "usage": {}, "warnings": ["dry run: no model was called"],
        })
        return output
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id=f"swarm-{node['id']}-{int(time.time() * 1000):x}",
        goal=goal_text, model=model, leader_model=leader_model, system=system,
        tools=tools, executor=lambda member, tool_id, arguments: _swarm_ability(
            abilities, member, tool_id, arguments, context, root, run, os_access),
        limits=limits, allow_write=allow_write, allow_ipc=allow_ipc,
        allow_os_access=os_access, criteria=criteria, effort=effort, reflection=reflection,
        adaptive_effort=adaptive_effort, shared_memory=shared_memory, dry_run=run.dry_run,
        member_model=model, member_effort=effort, delegate=delegate,
        workspace=(ensure_workspace(root) / "files") if root is not None else None,
        verify=data.get("checks") or [],
        on_event=lambda kind, **fields: _swarm_event(
            run, coordinator, kind, node=node["id"], **fields),
        cancelled=lambda: run.stop.is_set(), briefing="",
    )
    run.swarm_coordinator = coordinator
    try:
        result = coordinator.run(agents=specs, strategy=str(data.get("strategy") or "auto"),
                                 rounds=rounds)
    finally:
        run.swarm_coordinator = None
    run.check_limits(run.timeout)
    if run.stop.is_set():
        raise RunCancelled()
    if not result.get("ok"):
        raise SwarmError(result.get("error") or f"Swarm node {node['id']} failed")
    output = {**result, "text": result.get("final") or result.get("summary") or ""}
    return output


def _render_swarm_agents(value, context: dict) -> list[dict]:
    """Render the optional member templates against the flow context."""
    def member_list(raw, limit: int) -> list[str]:
        values = [raw] if isinstance(raw, str) else raw
        if not isinstance(values, (list, tuple)):
            return []
        return [str(item) for item in values if str(item).strip()][:limit]

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            rendered = render_data(value, context)
            if isinstance(rendered, str):
                try:
                    value = json.loads(rendered)
                except json.JSONDecodeError:
                    raise ValueError(
                        "Swarm agents must be a JSON list of member objects"
                    ) from None
            else:
                value = rendered
    if not isinstance(value, list):
        return []
    result = []
    for item in value[:MAX_SWARM_AGENTS]:
        if isinstance(item, str):
            result.append({"task": _string(render_data(item, context))})
        elif isinstance(item, dict):
            rendered = {}
            for key in ("id", "label", "role", "lead", "team_lead", "parent",
                        "read_only", "context_chars", "description", "model", "effort"):
                if key in item:
                    rendered[key] = (render_data(item[key], context)
                                     if isinstance(item[key], str) else item[key])
            if "fast" in item:
                # Keep templates and strings intact: the coordinator parses a
                # model/authored "true" string; coercing here would turn it off.
                rendered["fast"] = (render_data(item["fast"], context)
                                    if isinstance(item["fast"], str) else item["fast"])
            if item.get("deny_tools") or item.get("denied_tools"):
                rendered["deny_tools"] = member_list(
                    item.get("deny_tools") or item.get("denied_tools"), 24)
            rendered["task"] = _string(render_data(item.get("task") or item.get("goal") or "",
                                                  context))
            if item.get("instruction"):
                rendered["instruction"] = _string(render_data(item["instruction"], context))
            if item.get("tools"):
                rendered["tools"] = member_list(item["tools"], 24)
            if item.get("writes"):
                rendered["writes"] = member_list(item["writes"], 40)
            if item.get("depends_on"):
                rendered["depends_on"] = member_list(item["depends_on"], 12)
            if isinstance(item.get("plan"), dict):
                rendered["plan"] = item["plan"]
            elif item.get("plan"):
                rendered["plan"] = list(item["plan"])[:12]
            result.append(rendered)
    return result


def _swarm_ability(abilities: dict, member: dict, tool_id: str, arguments: dict,
                   context: dict, root: Path, run: LiveRun, os_access: bool = False):
    """Execute one swarm member tool through the same sandbox as flow abilities."""
    ability = abilities.get(tool_id)
    if ability is None:
        raise ValueError(f"Unknown ability: {tool_id}")
    if not ability.get("enabled", True):
        raise ValueError(f"Ability {tool_id} is disabled")
    run.check_limits(run.timeout)
    if getattr(run, "autonomous", False) and ability.get("type") == "ask_user":
        return _autonomous_ask_user(arguments if isinstance(arguments, dict) else {}), True
    observation = execute_ability(ability, arguments, context, root, run.dry_run,
                                  cancelled=run.stop, os_access=os_access,
                                  permissions=run.permissions,
                                  confirm=(_autonomous_confirm(run)
                                           if getattr(run, "autonomous", False)
                                           else None))
    run.check_limits(run.timeout)
    failed = isinstance(observation, dict) and (
        observation.get("ok") is False or bool(observation.get("error")))
    return observation, not failed


def _swarm_event(run: LiveRun, coordinator, kind: str, **fields) -> None:
    """Forward a coordinator event and keep the run's swarm snapshot current."""
    if kind != "swarm_agent_delta":
        now = time.monotonic()
        if snapshot_due(kind, run.swarm_snapshot_at, now):
            try:
                run.set_swarm(coordinator.snapshot())
                run.swarm_snapshot_at = now
            except Exception:  # noqa: BLE001 - a state snapshot must not stop a swarm
                pass
    run.event(kind, **fields)


def _run_human(node, data, context, run):
    """Ask a person to approve, choose or type something, and wait for the answer."""
    kind = data.get("kind", "approve")
    if kind not in HUMAN_KINDS:
        raise ValueError("Human node kind must be approve, text, or choice")
    choices = [str(choice) for choice in data.get("choices") or []] if kind == "choice" else []
    default = data.get("default")
    spec = {
        "prompt": _string(render_data(data.get("prompt", ""), context)).strip() or "Continue?",
        "kind": kind, "choices": choices, "default": default,
    }
    has_default = default not in (None, "")
    fallback = True if kind == "approve" else (choices[0] if choices else "")
    if run.dry_run:
        value, dry_run, timed_out = normalize_answer(spec, default if has_default else fallback), True, False
    elif getattr(run, "autonomous", False):
        dry_run, timed_out = False, False
        value = normalize_answer(spec, default if has_default else fallback)
        run.event("log", node=node["id"], level="info",
                  message=("Autonomous mode resolved the human node without waiting"))
    else:
        dry_run = False
        value, timed_out = run.request_input(node["id"], spec, float(data.get("timeout", 3600) or 0))
        if timed_out:
            if not has_default:
                raise ValueError(f"No answer arrived for {node['id']} and it has no default")
            value = normalize_answer(spec, default)
    output = {"value": value, "text": ("approved" if value else "rejected") if kind == "approve"
              else _string(value), "timed_out": timed_out}
    if kind == "approve":
        output["approved"] = bool(value)
    if dry_run:
        output["dry_run"] = True
    if getattr(run, "autonomous", False):
        output["autonomous"] = True
    return output


def _run_foreach(node, data, context, run, invoke_child, depth):
    """Run a sub-agent once per item of a list, in order."""
    if invoke_child is None:
        raise ValueError("Child agents are unavailable in this runtime")
    target = str(data.get("agent") or "")
    if not target:
        raise ValueError("For-each node needs a target agent id")
    items = render_data(data.get("items", "{{ last }}"), context)
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except json.JSONDecodeError:
            pass
    if not isinstance(items, (list, tuple)):
        raise ValueError(
            f"For-each node {node['id']} needs a list, but its items rendered to "
            f"{type(items).__name__}. Point it at a list such as {{{{ nodes.<id>.files }}}}"
        )
    limit = max(1, min(200, int(data.get("max_items", 20) or 20)))
    selected = list(items)[:limit]
    run.event("node_input", node=node["id"], input=json_safe(selected, 4000))
    outputs = []
    for index, item in enumerate(selected):
        run.check_limits(run.timeout)
        scope = {**context, "item": item, "index": index}
        child_input = render_data(data.get("input", "{{ item }}"), scope)
        run.event("log", node=node["id"], level="info",
                  message=f"Item {index + 1}/{len(selected)}")
        outputs.append(invoke_child(target, child_input, run, depth + 1))
        run.check_limits(run.timeout)
    return {"items": outputs, "count": len(outputs), "truncated": len(items) > len(selected)}


def _sleep_cancelable(run: LiveRun, seconds: float) -> None:
    deadline = time.time() + max(0.0, seconds)
    while time.time() < deadline:
        run.check_limits(run.timeout)
        time.sleep(min(0.1, max(0.0, deadline - time.time())))
