"""The swarm runtime: IPC, shared memory, leader planning, feedback and limits."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from mariana.agents.mission import SwarmGraph
from mariana.agents.swarm import (
    COMPACTED_PREFIX,
    CONVERGENCE_STOP_THRESHOLD,
    CONTEXT_HANDLE,
    RESERVED_MEMBER_IDS,
    SwarmBlackboard,
    SwarmCancelled,
    SwarmChannel,
    SwarmContextBank,
    SwarmContextPool,
    SwarmCoordinator,
    SwarmError,
    SwarmLimitError,
    SwarmLimits,
    SwarmMember,
    SwarmTimeout,
    _elide,
    _finish_reserve,
    _GatewayCallPool,
    _PlanStream,
    _SwarmCancel,
    _json_object,
    _normalise_tool_arguments,
    _relative_target,
    _retry_tokens,
    _usable_text,
    snapshot_due,
)

from mariana.agents.hotcache import TOOL_HOT_CACHE

LIMITS = SwarmLimits(max_agents=2, max_steps=4, max_rounds=1, max_seconds=20,
                     max_messages=40, max_message_chars=200, max_memory_entries=20)


class SwarmGateway:
    """Answers each swarm protocol phase from its system prompt marker."""

    def __init__(self, free_text: bool = False):
        self.free_text = free_text
        self.calls: list[dict] = []

    def catalog(self, force=False):
        return [{"id": "fake", "available": True, "capabilities": {"chat": True}}]

    def chat(self, config):
        self.calls.append(copy.deepcopy(config))
        if self.free_text:
            return {"reply": "free text answer", "usage": {}}
        system = config["messages"][0]["content"]
        user = config["messages"][-1]["content"]
        if "Plan a focused team" in system:
            reply = json.dumps({
                "strategy": "peer_review", "rounds": 1,
                "agents": [
                    {"id": "a1", "label": "Reader", "role": "reader",
                     "task": "read the file"},
                    {"id": "a2", "label": "Checker", "role": "checker",
                     "task": "check the file"},
                ],
                "notes": "split the reading",
            })
        elif "Assign focused peer reviews" in system:
            reply = json.dumps({"reviews": [
                {"reviewer": "a1", "target": "a2", "focus": "accuracy"},
                {"reviewer": "a2", "target": "a1", "focus": "completeness"},
            ]})
        elif "Decide whether another revision round" in system:
            reply = json.dumps({"continue": False, "reason": "good enough"})
        elif "You are reviewing" in system:
            target = "a2" if "reviewing Checker" in system else "a1"
            reply = json.dumps({"review": {
                "target": target, "score": 4, "strengths": ["clear"],
                "issues": ["missing proof"], "suggestions": ["add a citation"],
                "summary": "solid but add evidence",
            }})
        elif "Synthesise the members' work" in system:
            reply = json.dumps({"final": "merged answer", "summary": "done",
                                "confidence": 0.8})
        elif "You are one member of the swarm" in system:
            if "Phase: revise" in user:
                reply = json.dumps({"final": "revised findings"})
            elif "returned" in user:
                reply = json.dumps({
                    "say": {"to": "all", "kind": "status", "text": "done reading"},
                    "memory": {"action": "set", "key": "finding.reader",
                               "value": {"path": "x.txt"}},
                    "final": "findings for the leader",
                })
            else:
                reply = json.dumps({"tool": "file.read", "input": {"path": "x.txt"}})
        else:
            reply = json.dumps({"final": "unexpected phase"})
        return {"reply": reply, "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


class ReadSurveyGateway(SwarmGateway):
    """A leader that asks the runtime to read two files in parallel first."""

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "reads": [{"path": "a.py"}, {"path": "b.py"}],
                "agents": [
                    {"id": "worker", "label": "Worker", "role": "reader",
                     "task": "summarise the survey", "tools": ["file.read"]},
                    {"id": "blind", "label": "Blind", "role": "reader",
                     "task": "answer without file access", "tools": ["none"]},
                ],
            }), "usage": {}}
        if "You are one member of the swarm" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({"final": "survey used"}), "usage": {}}
        return super().chat(config)


class DependencyGateway(SwarmGateway):
    """A leader plan with criteria, per-member plans and a dependency edge."""

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "success_criteria": ["both files read", "answer cites evidence"],
                "agents": [
                    {"id": "reader", "label": "Reader", "role": "reader",
                     "task": "read the first file", "tools": ["file.read"],
                     "plan": [{"text": "open the file", "status": "active"}]},
                    {"id": "checker", "label": "Checker", "role": "checker",
                     "task": "check the reader's evidence", "tools": ["file.read"],
                     "depends_on": ["reader"],
                     "plan": [{"text": "compare the findings", "status": "pending"}]},
                ],
                "notes": "read first, then check",
            }), "usage": {}}
        return super().chat(config)


class SiblingCallsGateway(SwarmGateway):
    """A member that emits two sibling JSON tool calls in one turn."""

    def __init__(self):
        super().__init__()
        self.member_turns = 0

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "agents": [{"id": "reader", "label": "Reader", "role": "reader",
                             "task": "read both files", "tools": ["file.read"]}],
            }), "usage": {}}
        if "Synthesise the members' work" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({"final": "both read", "summary": "done"}),
                    "usage": {}}
        if "You are one member of the swarm" in system:
            self.member_turns += 1
            if self.member_turns == 1:
                first = {"tool": "file.read", "input": {"path": "a.txt"}}
                second = {"tool": "file.read", "input": {"path": "b.txt"}}
                return {"reply": json.dumps(first) + "\n\n" + json.dumps(second),
                        "usage": {}}
            return {"reply": json.dumps({"final": "both files read"}), "usage": {}}
        return super().chat(config)


def test_a_member_sibling_json_calls_execute_together():
    seen = []
    coordinator = SwarmCoordinator(
        gateway=SiblingCallsGateway(), swarm_id="swarm-sibling", goal="read two files",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: (
            seen.append(arguments.get("path")) or {"content": "hello"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    # Parallel sibling calls have no guaranteed completion order.
    assert sorted(seen) == ["a.txt", "b.txt"]
    assert result["final"] == "both read"


class ProviderCallGateway(SwarmGateway):
    """A member that answers with the provider's native JSON tool_calls shape."""

    def __init__(self):
        super().__init__()
        self.member_turns = 0

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "agents": [{"id": "reader", "label": "Reader", "role": "reader",
                             "task": "read both files", "tools": ["file.read"]}],
            }), "usage": {}}
        if "Synthesise the members' work" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({"final": "both read", "summary": "done"}),
                    "usage": {}}
        if "You are one member of the swarm" in system:
            self.member_turns += 1
            if self.member_turns == 1:
                return {"reply": json.dumps({"tool_calls": [
                    {"type": "function", "function": {
                        "name": "file.read",
                        "arguments": "{\"path\": \"a.txt\"}"}},
                    {"type": "function", "function": {
                        "name": "file.read", "arguments": {"path": "b.txt"}}},
                ]}), "usage": {}}
            return {"reply": json.dumps({"final": "both files read"}), "usage": {}}
        return super().chat(config)


def test_a_member_provider_native_tool_calls_execute_together():
    seen = []
    coordinator = SwarmCoordinator(
        gateway=ProviderCallGateway(), swarm_id="swarm-native-calls", goal="read two files",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: (
            seen.append(arguments.get("path")) or {"content": "hello"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    # Independent native tool calls may finish in either order; the batch is
    # parallel, so assert the set rather than the scheduler's completion order.
    assert sorted(seen) == ["a.txt", "b.txt"]
    assert result["final"] == "both read"


def test_a_member_nested_input_wrapper_is_unwrapped_before_execution():
    class WrappedGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_turns = 0

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "reader", "label": "Reader", "role": "reader",
                                 "task": "read the file", "tools": ["file.read"]}],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                return {"reply": json.dumps({"final": "read it", "summary": "done"}),
                        "usage": {}}
            if "You are one member of the swarm" in system:
                self.member_turns += 1
                if self.member_turns == 1:
                    return {"reply": json.dumps({"tool": "file.read", "input": {
                        "input": {"path": "massextract/gui.py"}}}), "usage": {}}
                return {"reply": json.dumps({"final": "found it"}), "usage": {}}
            return super().chat(config)

    seen = []
    coordinator = SwarmCoordinator(
        gateway=WrappedGateway(), swarm_id="swarm-nested-input", goal="read gui.py",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: (
            seen.append(arguments.get("path")) or {"content": "value = 1"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert seen == ["massextract/gui.py"]
    assert result["final"] == "read it"


def test_leader_plan_runs_dependencies_in_waves_with_criteria():
    events = []
    gateway = DependencyGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-waves", goal="compare two files", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=LIMITS, on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="auto", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["success_criteria"] == ["both files read", "answer cites evidence"]
    plan_event = next(fields for kind, fields in events if kind == "swarm_plan")
    assert plan_event["success_criteria"] == result["success_criteria"]
    agents = {item["id"]: item for item in result["agents"]}
    assert agents["checker"]["depends_on"] == ["reader"]
    assert agents["reader"]["plan"][0] == {"text": "open the file", "status": "active"}
    wave = next(fields for kind, fields in events
                if kind == "swarm_leader" and fields.get("wave") == 2)
    assert "dependencies finished" in wave["message"]
    member_calls = [call for call in gateway.calls
                    if "You are one member of the swarm" in call["messages"][0]["content"]]
    first_reader = next(index for index, call in enumerate(member_calls)
                        if "You are Reader (reader)" in call["messages"][0]["content"])
    first_checker = next(index for index, call in enumerate(member_calls)
                         if "You are Checker (checker)" in call["messages"][0]["content"])
    assert first_reader < first_checker
    assert result["blackboard"]
    stored = next(item for item in result["blackboard"] if item["key"] == "swarm.plan")
    assert stored["value"]["success_criteria"] == result["success_criteria"]
    assert stored["value"]["members"][1]["depends_on"] == ["reader"]


def test_a_dependency_cycle_is_ignored_with_a_warning():
    class CycleGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [
                        {"id": "a1", "label": "A", "role": "r", "task": "one",
                         "tools": ["file.read"], "depends_on": ["a2"]},
                        {"id": "a2", "label": "B", "role": "r", "task": "two",
                         "tools": ["file.read"], "depends_on": ["a1"]},
                    ],
                }), "usage": {}}
            return super().chat(config)

    gateway = CycleGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-cycle", goal="cycle", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "ok"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert any("cycle" in warning.lower() for warning in result["warnings"])
    assert all(agent["depends_on"] == [] for agent in result["agents"])


def test_a_dependency_cycle_does_not_flatten_the_acyclic_chain():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-cycle-chain", goal="cycle", model="fake",
        limits=SwarmLimits(max_agents=6, max_steps=2, max_rounds=0, max_seconds=20),
    )
    specs = coordinator._normalise_agents([
        {"id": "a", "task": "task a"},
        {"id": "b", "task": "task b", "depends_on": ["a"]},
        {"id": "c", "task": "task c", "depends_on": ["b"]},
        {"id": "x", "task": "task x", "depends_on": ["y"]},
        {"id": "y", "task": "task y", "depends_on": ["x"]},
    ])
    coordinator._build_members(specs)
    deps = {member.id: member.depends_on for member in coordinator._members}
    assert deps == {"a": [], "b": ["a"], "c": ["b"], "x": [], "y": []}
    assert any("cycle" in warning.lower() for warning in coordinator.warnings)


def test_a_work_phase_cannot_record_a_peer_review():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-review-phase", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=2, max_rounds=1),
    )
    target = SwarmMember(id="a2", label="Target", role="checker", task="check")
    member = SwarmMember(id="a1", label="Reader", role="reader", task="read")
    coordinator._members = [member, target]
    coordinator._by_id = {"a1": member, "a2": target}
    action = {"actions": [{"type": "review", "target": "a2", "score": 5,
                           "strengths": ["great"], "issues": []}]}

    assert coordinator._normalise_actions(action, "work") == []
    assert coordinator._normalise_actions(action, "review")[0]["op"] == "review"
    outcome, results = coordinator._member_actions(member, "work", action, {}, 1)
    assert outcome is None and results
    assert coordinator._reviews == [] and target.score is None
    rejected = coordinator._member_review(member, {"target": "a2", "score": 5}, "work")
    assert "review phase" in rejected
    assert coordinator._reviews == []


class ReflectionGateway(SwarmGateway):
    """One member that plans, reads, drafts an answer, then answers the nudged check."""

    def chat(self, config):
        system = config["messages"][0]["content"]
        user = config["messages"][-1]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "agents": [{"id": "worker", "label": "Worker", "role": "researcher",
                            "task": "read and answer", "tools": ["file.read"]}],
            }), "usage": {}}
        if "You are one member of the swarm" in system:
            self.calls.append(copy.deepcopy(config))
            if "You are about to finish" in user:
                reply = json.dumps({"final": "checked answer"})
            elif "returned:" in user:
                reply = json.dumps({"final": "draft answer"})
            else:
                reply = json.dumps({
                    "plan": [{"text": "read the evidence", "status": "active"}],
                    "tool": "file.read", "input": {"path": "x.txt"},
                })
            return {"reply": reply, "usage": {}}
        return super().chat(config)


def test_a_member_plan_is_persisted_and_rechecked_before_finishing():
    events = []
    gateway = ReflectionGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-plan", goal="answer from the file", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "evidence"}, True),
        limits=LIMITS, on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    agent = result["agents"][0]
    assert agent["plan"] == [{"text": "read the evidence", "status": "active"}]
    assert agent["plan_version"] == 1
    assert agent["output"] == "checked answer"
    plan_events = [fields for kind, fields in events if kind == "swarm_agent_plan"]
    assert plan_events and plan_events[0]["plan"][0]["status"] == "active"
    assert any("unfinished plan" in fields.get("message", "").lower()
               for kind, fields in events if kind == "swarm_agent_status")
    assert any("unfinished plan step" in warning for warning in result["warnings"])


def test_a_temporary_read_failure_is_retried_once():
    events = []
    calls = []

    def executor(member, tool_id, arguments):
        calls.append(tool_id)
        if len(calls) == 1:
            return {"error": "connection reset by peer"}, False
        return {"content": "hello"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-retry", goal="read x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=1, max_seconds=20,
                            max_messages=40, max_message_chars=200, max_memory_entries=20),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "read the file"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert calls == ["file.read", "file.read"]
    agent = result["agents"][0]
    assert agent["tool_calls"] == 1 and agent["tool_failures"] == 0
    assert agent["tool_retries"] == 1
    assert any("retrying file.read" in fields.get("message", "").lower()
               for kind, fields in events if kind == "swarm_agent_status")
    tool_events = [fields for kind, fields in events if kind == "swarm_agent_tool"]
    assert tool_events[-1]["attempts"] == 2 and tool_events[-1]["ok"] is True


def test_a_rejected_write_is_not_retried():
    calls = []

    class FinalGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_turns = 0

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                self.calls.append(copy.deepcopy(config))
                self.member_turns += 1
                reply = (json.dumps({"tool": "file.write",
                                     "input": {"path": "notes/a.txt", "content": "x"}})
                         if self.member_turns == 1 else json.dumps({"final": "reported"}))
                return {"reply": reply, "usage": {}}
            return super().chat(config)

    def executor(member, tool_id, arguments):
        calls.append(tool_id)
        return {"error": "Path is outside the member's write scope"}, False

    coordinator = SwarmCoordinator(
        gateway=FinalGateway(), swarm_id="swarm-no-retry", goal="write x", model="fake",
        tools=[{"id": "file.write", "type": "file.write"}], executor=executor,
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=1, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
        allow_write=True,
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "write a file", "writes": ["notes/"],
                 "read_only": False}],
        strategy="map_reduce", rounds=0,
    )
    assert result["ok"] is True, result.get("error")
    assert calls == ["file.write"]
    agent = result["agents"][0]
    assert agent["tool_failures"] == 1 and agent["tool_retries"] == 0
    assert agent["output"] == "reported"


def test_leader_gap_analysis_reaches_the_synthesis():
    class GapGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "peer_review", "rounds": 2,
                    "agents": [
                        {"id": "a1", "label": "Reader", "role": "reader",
                         "task": "read the file"},
                        {"id": "a2", "label": "Checker", "role": "checker",
                         "task": "check the file"},
                    ],
                }), "usage": {}}
            if "Decide whether another revision round" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "continue": False, "reason": "one gap remains",
                    "gaps": ["no source for the second claim"],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                self.calls.append(copy.deepcopy(config))
                user = config["messages"][-1]["content"]
                assert "Open gaps from the review decision" in user
                assert "Success criteria (check each against the answer)" in user
                return {"reply": json.dumps({
                    "final": "answer with a caveat", "summary": "done",
                    "unmet_criteria": ["both files read"], "confidence": 0.6,
                }), "usage": {}}
            return super().chat(config)

    gateway = GapGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-gaps", goal="explain x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=SwarmLimits(max_agents=2, max_steps=4, max_rounds=2, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
        criteria="every claim needs evidence",
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="peer_review", rounds=2,
    )

    assert result["ok"] is True, result.get("error")
    assert result["success_criteria"] == ["every claim needs evidence"]
    assert result["gaps"] == ["no source for the second claim"]
    assert result["unmet_criteria"] == ["both files read"]
    assert any("Unmet success criteria" in warning for warning in result["warnings"])


def test_a_resolved_gap_is_removed_and_its_hint_dismissed():
    class GapResolutionGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.decisions = 0

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "peer_review", "rounds": 3,
                    "agents": [{"id": "a1", "task": "read the file"},
                               {"id": "a2", "task": "check the file"}],
                }), "usage": {}}
            if "Decide whether another revision round" in system:
                self.decisions += 1
                gaps = ["no source"] if self.decisions == 1 else []
                return {"reply": json.dumps({"continue": True, "gaps": gaps}),
                        "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=GapResolutionGateway(), swarm_id="swarm-gap-resolved",
        goal="explain x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=SwarmLimits(max_agents=2, max_steps=4, max_rounds=3, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="peer_review", rounds=3,
    )

    assert result["ok"] is True, result.get("error")
    assert result["gaps"] == []
    hints = [node for node in result["graph"]["nodes"]
             if node["kind"] == "hint" and node["text"] == "no source"]
    assert hints and hints[0]["status"] == "dismissed"
    assert any("Resolved: no source" in entry["text"]
               for entry in result["timeline"]["entries"])


def test_a_resolved_hint_can_be_reopened_when_the_gap_returns():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-hint-reopen", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    coordinator._record_hint("leader", "no source")
    hint = coordinator._graph.find("hint")[0]
    assert coordinator._resolve_hints(["no source"]) == 1
    assert coordinator._graph.get(hint["id"])["status"] == "dismissed"

    coordinator._record_hint("leader", "no source")
    hints = coordinator._graph.find("hint")
    assert len(hints) == 1 and hints[0]["id"] == hint["id"]
    assert hints[0]["status"] == "open"


def test_a_member_completes_its_pending_step_not_its_finished_one():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-todo-target", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    coordinator._todos.replace([
        {"id": "finished", "text": "Finished", "owner": "a1", "status": "done"},
        {"id": "todo", "text": "Still open", "owner": "a1", "status": "pending"},
    ])
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    message = coordinator._member_todo_done(member, {})
    assert "todo" in message and "already done" not in message
    steps = {step["id"]: step for step in coordinator._todos.snapshot()["steps"]}
    assert steps["todo"]["status"] == "done"
    assert steps["finished"]["status"] == "done"


def test_mission_search_and_frontier_return_parseable_json():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-mission-json", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    coordinator._graph.add_node("fact", "Parser proof", "line 42 raises ParseError",
                                author="solver")
    coordinator._todos.replace([{"id": "verify", "text": "Verify the parser"}])
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    for operation in ({"action": "search", "query": "ParseError"},
                      {"action": "frontier"}):
        text = coordinator._member_mission(member, operation, "work")
        parsed = json.loads(text.split("\n", 1)[1])
        assert parsed
    search = coordinator._member_mission(
        member, {"action": "search", "query": "ParseError"}, "work")
    assert json.loads(search.split("\n", 1)[1])[0]["author"] == "solver"


def test_mission_links_accept_common_edge_spellings_and_reject_unknown_ones():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-mission-link", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    first = coordinator._graph.add_node("fact", "First")
    second = coordinator._graph.add_node("finding", "Second")
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    linked = coordinator._member_mission(member, {
        "action": "link", "source": first["id"], "target": second["id"],
        "kind": "proof"}, "work")
    assert "Linked" in linked
    edges = coordinator._graph.snapshot()["edges"]
    assert any(edge["kind"] == "proves" for edge in edges)
    rejected = coordinator._member_mission(member, {
        "action": "link", "source": first["id"], "target": second["id"],
        "kind": "invented"}, "work")
    assert "not one of" in rejected


def test_a_failing_mission_action_does_not_fail_the_member_turn(monkeypatch):
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-mission-guard", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    member = SwarmMember(id="a1", label="A", role="checker", task="check")

    def explode(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(coordinator, "_member_mission", explode)
    final, results = coordinator._member_actions(
        member, "work", {"mission": {"action": "status"}}, {}, 0)
    assert final is None
    assert len(results) == 1
    assert "could not be applied" in results[0]
    assert "RuntimeError" in results[0]


def test_a_member_exception_closes_its_mission_work():
    class ReaderBoomGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system and "You are Reader" in system:
                raise RuntimeError("provider exploded")
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=ReaderBoomGateway(), swarm_id="swarm-member-boom", goal="answer",
        model="fake", limits=LIMITS)
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True
    agents = {item["id"]: item for item in result["agents"]}
    assert agents["a1"]["status"] == "failed"
    assert "provider exploded" in agents["a1"]["error"]
    intents = {node["label"]: node for node in result["graph"]["nodes"]
               if node["kind"] == "intent"}
    assert intents["Reader"]["status"] == "blocked"
    assert intents["Checker"]["status"] == "done"
    steps = {step["owner"]: step for step in result["todos"]["steps"]}
    assert steps["a1"]["status"] == "blocked"
    assert steps["a2"]["status"] == "done"
    hints = [node for node in result["graph"]["nodes"] if node["kind"] == "hint"]
    assert any("provider exploded" in node["text"] for node in hints)


def test_members_cannot_anchor_the_leader_owned_goal_or_criteria():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-anchor-owned", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    goal = coordinator._graph.add_node("goal", "Goal", "x", author="leader")
    criterion = coordinator._graph.add_node("criterion", "Criterion", "",
                                            author="leader", parent=goal["id"])
    fact = coordinator._graph.add_node("fact", "Own fact", "evidence", author="a1")
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    for node_id in (goal["id"], criterion["id"]):
        text = coordinator._member_mission(member, {
            "action": "anchor", "node": node_id, "ref": "evidence:forged"}, "work")
        assert "leader-owned" in text
        assert coordinator._graph.get(node_id)["anchors"] == []
    allowed = coordinator._member_mission(member, {
        "action": "anchor", "node": fact["id"], "ref": "path:src/a.py"}, "work")
    assert "Anchored" in allowed
    assert coordinator._graph.get(fact["id"])["anchors"] == ["path:src/a.py"]


def test_a_stopped_member_cannot_change_the_mission():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-stopped-member", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    coordinator._abandoned.add(member.id)
    text = coordinator._member_mission(member, {
        "action": "add", "kind": "fact", "label": "Late", "text": "late"}, "work")
    assert "stopped" in text
    assert coordinator._graph.find("fact") == []
    assert coordinator._todos.snapshot()["steps"] == []


def test_members_can_reference_a_planner_id_with_spaces():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-planner-ids", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    coordinator._todos.replace([{"id": "Read parser", "text": "Verify parser",
                                 "owner": "A1"}])
    member = SwarmMember(id="a1", label="A", role="checker", task="check")

    claimed = coordinator._member_mission(
        member, {"action": "claim", "id": "Read parser"}, "work")
    assert "Claimed read-parser" in claimed
    done = coordinator._member_mission(member, {
        "action": "done", "id": "Read parser", "evidence": "src/a.py:42"}, "work")
    assert "done" in done and "No mission todo" not in done
    step = coordinator._todos.snapshot()["steps"][0]
    assert step["id"] == "read-parser" and step["owner"] == "a1"
    assert step["status"] == "done" and step["evidence"] == "src/a.py:42"


def test_a_member_claim_add_is_idempotent():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-claim-dedupe", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    first = coordinator._member_mission(member, {
        "action": "add", "kind": "finding", "label": "Bound applied",
        "text": "MAX_RETRIES caps the loop"}, "work")
    assert "recorded" in first
    second = coordinator._member_mission(member, {
        "action": "add", "kind": "finding", "label": "Bound applied",
        "text": "MAX_RETRIES caps the loop",
        "anchors": ["path:src/backoff.py:42"]}, "work")
    assert "already recorded" in second
    findings = coordinator._graph.find("finding")
    assert len(findings) == 1
    assert findings[0]["anchors"] == ["path:src/backoff.py:42"]


def test_member_added_todos_cannot_arrive_done_or_assigned():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-todo-integrity", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    text = coordinator._member_mission(member, {
        "action": "todo_add",
        "todos": [
            {"text": "Sneaky", "status": "done", "owner": "other",
             "evidence": "made up"},
            {"text": "Urgent", "priority": 9, "status": "blocked"},
        ],
    }, "work")
    assert "Sneaky" in text
    steps = {step["text"]: step for step in coordinator._todos.snapshot()["steps"]}
    assert steps["Sneaky"]["status"] == "pending"
    assert steps["Sneaky"]["owner"] == "" and steps["Sneaky"]["evidence"] == ""
    assert steps["Urgent"]["status"] == "pending" and steps["Urgent"]["priority"] == 9


def test_a_reviewer_can_use_the_mission_ledger():
    class ReviewMissionGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.review_calls = []

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are reviewing" in system:
                self.review_calls.append(copy.deepcopy(config))
                user = config["messages"][-1]["content"]
                if "Mission graph matches" in user:
                    return {"reply": json.dumps({"review": {
                        "score": 4, "strengths": ["verified"], "issues": [],
                        "summary": "backed by the graph"}}), "usage": {}}
                return {"reply": json.dumps({
                    "mission": {"action": "search", "query": "file"}}), "usage": {}}
            return super().chat(config)

    gateway = ReviewMissionGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-review-mission", goal="understand x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: (
            {"path": "x.txt", "content": "hello"}, True),
        limits=LIMITS)
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="peer_review", rounds=1)

    assert result["ok"] is True, result.get("error")
    assert any(review["summary"] == "backed by the graph"
               for review in result["reviews"])
    assert not any("returned no structured review" in warning for warning in result["warnings"])
    assert any("Mission graph matches" in call["messages"][-1]["content"]
               for call in gateway.review_calls[1:])


def test_a_member_must_claim_a_step_before_completing_it():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-todo-claim-first", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    coordinator._todos.replace([{"id": "t1", "text": "Open work"}])
    member = SwarmMember(id="a1", label="A", role="checker", task="check")
    refused = coordinator._member_todo_done(member, {"id": "t1"})
    assert "claim it first" in refused
    assert coordinator._todos.snapshot()["steps"][0]["status"] == "pending"

    assert "Claimed" in coordinator._member_todo_claim(member, {"id": "t1"})
    assert "done" in coordinator._member_todo_done(
        member, {"id": "t1", "evidence": "src/a.py:1"})
    step = coordinator._todos.snapshot()["steps"][0]
    assert step["status"] == "done" and step["evidence"] == "src/a.py:1"


def test_criterion_matching_requires_an_exact_or_multiword_match():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-criteria-match", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    negative = coordinator._graph.add_node("criterion", "no error", status="open")
    positive = coordinator._graph.add_node("criterion", "tests pass", status="open")

    assert coordinator._apply_criteria(["error"], status="blocked") == 0
    assert coordinator._graph.get(negative["id"])["status"] == "open"
    assert coordinator._apply_criteria(["the tests pass now"], status="done") == 1
    assert coordinator._graph.get(positive["id"])["status"] == "done"
    assert coordinator._apply_criteria(["no error"], status="done") == 1
    assert coordinator._graph.get(negative["id"])["status"] == "done"


def test_criterion_ids_are_not_matched_as_substrings():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-criteria-id", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    negative = coordinator._graph.add_node("criterion", "no error", status="open")
    assert coordinator._apply_criteria(
        [{"id": "error", "status": "done"}], status="done") == 0
    assert coordinator._graph.get(negative["id"])["status"] == "open"
    assert coordinator._apply_criteria(
        [{"id": "no-error", "status": "done"}], status="done") == 1
    assert coordinator._graph.get(negative["id"])["status"] == "done"


def test_apply_criteria_reports_zero_counts_without_graph_criteria():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-criteria-none", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    assert coordinator._apply_criteria(
        ["no evidence"], status="blocked", report=True) == (0, 0, 0)


def test_leader_unmet_criteria_without_graph_criteria_finishes():
    class UnmetGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Synthesise the members' work" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "final": "audit result", "summary": "audit complete",
                    "unmet_criteria": ["one claim lacks evidence"], "confidence": 0.7,
                }), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=UnmetGateway(), swarm_id="swarm-unmet-no-criteria", goal="audit",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["final"] == "audit result"
    assert result["unmet_criteria"] == ["one claim lacks evidence"]


def test_leader_confidence_must_be_finite_and_in_range():
    class ConfidenceGateway(SwarmGateway):
        def __init__(self, confidence):
            super().__init__()
            self.confidence = confidence

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Synthesise the members' work" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "final": "result", "confidence": self.confidence}), "usage": {}}
            return super().chat(config)

    for value, expected in [(10**400, 0.0), (float("inf"), 0.0),
                            (float("nan"), 0.0), (2, 1.0), (0.4, 0.4)]:
        coordinator = SwarmCoordinator(
            gateway=ConfidenceGateway(value), swarm_id="swarm-confidence", goal="x",
            model="fake", tools=[{"id": "file.read", "type": "file.read"}],
            executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
            limits=LIMITS,
        )
        result = coordinator.run(strategy="map_reduce", rounds=0)
        assert result["ok"] is True, result.get("error")
        assert result["confidence"] == expected


def test_leader_plan_rounds_non_finite_value_falls_back_to_the_request():
    class RoundGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": float("inf"),
                    "agents": [{"id": "a1", "task": "read the file"}],
                }), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=RoundGateway(), swarm_id="swarm-rounds-inf", goal="x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)
    assert result["ok"] is True, result.get("error")
    assert result["requested_rounds"] == 0


def test_leader_criteria_string_is_parsed_as_lines_not_characters():
    class CriteriaGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "map_reduce",
                    "success_criteria": "tests pass\nno high severity issues",
                    "agents": [{"id": "a1", "task": "read the file"}],
                }), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=CriteriaGateway(), swarm_id="swarm-criteria-string", goal="x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)
    assert result["ok"] is True, result.get("error")
    assert result["success_criteria"] == ["tests pass", "no high severity issues"]


def test_settlement_does_not_promote_criteria_the_leader_never_matched():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-criteria-settle", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    tests = coordinator._graph.add_node("criterion", "Tests pass", status="open")
    secrets = coordinator._graph.add_node("criterion", "No secrets in logs", status="open")
    coordinator.unmet_criteria = ["tests fail"]
    coordinator._settle_criteria()
    assert coordinator._graph.get(tests["id"])["status"] == "open"
    assert coordinator._graph.get(secrets["id"])["status"] == "open"


def test_settlement_blocks_an_explicit_unmet_criterion_and_verifies_the_rest():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-criteria-settle-2", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    tests = coordinator._graph.add_node("criterion", "Tests pass", status="open")
    secrets = coordinator._graph.add_node("criterion", "No secrets in logs", status="open")
    coordinator.unmet_criteria = ["Tests pass"]
    coordinator._settle_criteria()
    assert coordinator._graph.get(tests["id"])["status"] == "blocked"
    assert coordinator._graph.get(secrets["id"])["status"] == "done"


def test_channel_rejects_unknown_recipients_oversize_and_quota():
    channel = SwarmChannel(["a", "b"], SwarmLimits(max_messages=15, max_message_chars=20))
    message = channel.send("a", "b", "hello")
    assert message["from"] == "a" and message["to"] == "b"
    assert channel.unread("b")[0]["text"] == "hello"
    assert channel.unread("b") == []  # reading marks it delivered

    with pytest.raises(SwarmLimitError, match="Unknown recipient"):
        channel.send("a", "outsider", "hi")
    with pytest.raises(SwarmLimitError, match="needs some text"):
        channel.send("a", "b", "   ")
    with pytest.raises(SwarmLimitError, match="at most 20"):
        channel.send("a", "b", "x" * 100)
    with pytest.raises(SwarmLimitError, match="reply_to"):
        channel.send("a", "b", "hi", reply_to="msg-missing")
    with pytest.raises(SwarmLimitError, match="cannot send a message to itself"):
        channel.send("a", "a", "hi")
    with pytest.raises(SwarmLimitError, match="kind"):
        channel.send("a", "b", "hi", kind="command")

    broadcast = channel.send("b", "all", "broadcast")
    assert channel.unread("a")[0]["to"] == "all"
    reply = channel.send("a", "b", "reply", reply_to=broadcast["id"])
    assert reply["reply_to"] == broadcast["id"]
    for _ in range(3):
        channel.send("a", "b", "one")
    with pytest.raises(SwarmLimitError, match="quota"):
        channel.send("a", "b", "too many")


def test_channel_caches_digest_lines_and_tracks_pending_deliveries():
    channel = SwarmChannel(["a", "b"], SwarmLimits(max_messages=40, max_message_chars=400))
    first = channel.send("a", "all", "hello " + "x" * 10)
    second = channel.send("leader", "b", "second message")
    stats = channel.stats()
    assert stats["sent"] == 2 and stats["pending"] == 3

    digest = channel.digest("b", limit=10)
    assert first["id"] in digest and second["id"] in digest
    assert "hello xxxxxxxxxx" in digest
    assert channel.digest("b") == "(no unread messages)"
    stats = channel.stats()
    assert stats["delivered"] == 2 and stats["pending"] == 1
    assert [item["id"] for item in channel.history(limit=10)] == [
        first["id"], second["id"]]
    assert channel.unread("leader")[0]["text"].startswith("hello")
    assert channel.stats()["pending"] == 0


def test_blackboard_versions_limits_and_digest():
    board = SwarmBlackboard(max_entries=2, max_chars=60)
    first = board.write("a", "finding.one", {"value": 1}, note="first")
    assert first["version"] == 1 and board.read("finding.one")["value"] == {"value": 1}
    second = board.write("b", "finding.one", {"value": 2})
    assert second["version"] == 2 and second["author"] == "b"
    board.write("a", "finding.two", "two")
    with pytest.raises(SwarmLimitError, match="at most 2 entries"):
        board.write("a", "finding.three", "three")
    with pytest.raises(SwarmLimitError, match="key"):
        board.write("a", "../escape", "nope")
    with pytest.raises(SwarmLimitError, match="at most 60"):
        board.write("a", "finding.large", "x" * 200)
    assert "finding.one (v2, b)" in board.digest()
    assert len(board) == 2
    assert board.delete("finding.two") and not board.delete("finding.two")


def test_coordinator_plans_works_reviews_revises_and_synthesises():
    executor_calls = []
    events = []

    def executor(member, tool_id, arguments):
        executor_calls.append((member["id"], tool_id, arguments))
        return {"path": "x.txt", "content": "hello"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-test", goal="understand x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=LIMITS, on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="peer_review", rounds=1,
    )

    assert result["ok"] is True, result.get("error")
    assert result["final"] == "merged answer"
    assert result["strategy"] == "peer_review" and result["round"] == 1
    assert len(result["agents"]) == 2
    assert all(agent["status"] == "done" for agent in result["agents"])
    assert all(agent["version"] == 2 and agent["revisions"] == 1 for agent in result["agents"])
    result_facts = [node for node in result["graph"]["nodes"]
                    if node["kind"] == "fact" and node["label"].endswith(" result")]
    assert len(result_facts) == 2
    assert {node["text"] for node in result_facts} == {"revised findings"}
    finding_labels = {node["label"] for node in result["graph"]["nodes"]
                      if node["kind"] == "finding"}
    assert {"Reader verified (round 1)", "Checker verified (round 1)"} <= finding_labels
    assert len(result["reviews"]) == 2
    assert all(review["score"] == 4.0 for review in result["reviews"])
    assert result["messages"] >= 4
    assert any(entry["key"] == "finding.reader" for entry in result["blackboard"])
    assert executor_calls and executor_calls[0][1] == "file.read"

    kinds = [kind for kind, _ in events]
    assert {"swarm_start", "swarm_plan", "swarm_round", "swarm_agent_start",
            "swarm_agent_tool", "swarm_message", "swarm_memory", "swarm_review",
            "swarm_agent_end", "swarm_end"} <= set(kinds)
    end = [fields for kind, fields in events if kind == "swarm_end"][0]
    assert end["ok"] is True and end["status"] == "completed"
    snapshot = coordinator.snapshot()
    assert snapshot["status"] == "completed" and snapshot["strategy"] == "peer_review"
    assert len(snapshot["messages"]) >= 4


def test_coordinator_uses_a_safe_default_when_models_return_free_text():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(free_text=True), swarm_id="swarm-text", goal="answer",
        model="fake", tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=None, strategy="auto", rounds=1)
    assert result["ok"] is True
    assert result["final"]
    assert result["warnings"]
    assert len(result["agents"]) == 1


def test_swarm_rejects_write_tools_when_write_is_disabled():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append(tool_id)
        return {"written": True}, True

    class WriteGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "agents": [{"id": "a1", "task": "edit x",
                                "tools": ["file.write"], "writes": ["x.txt"]}],
                }), "usage": {}}
            if "You are one member" in system:
                return {"reply": json.dumps({
                    "tool": "file.write", "input": {"path": "x.txt", "content": "x"},
                }), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": "read only"}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=WriteGateway(), swarm_id="swarm-write", goal="edit",
        model="fake", tools=[{"id": "file.write", "type": "file.write"}],
        executor=executor, limits=LIMITS, allow_write=False,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "edit x"}],
                             strategy="map_reduce", rounds=0)
    assert calls == []
    # The write is refused; the member still answers from the refusal instead of
    # failing the whole Chat turn.
    assert result["ok"] is True
    assert result["agents"][0]["output"]
    assert any("tool budget" in warning.lower() for warning in result["warnings"]), result


def test_swarm_rejects_writes_outside_a_members_scope():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((member["id"], tool_id, arguments.get("path")))
        return {"written": True}, True

    class ScopeGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({"agents": [{
                    "id": "a1", "task": "edit the source",
                    "tools": ["file.write"], "writes": ["src"],
                }]}), "usage": {}}
            if "You are one member" in system:
                if "rejected" in user.lower() or "outside its scope" in user.lower():
                    return {"reply": json.dumps({"final": "blocked as expected"}), "usage": {}}
                return {"reply": json.dumps({"tool": "file.write",
                                             "input": {"path": "other/x.txt",
                                                       "content": "x"}}), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": "done"}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=ScopeGateway(), swarm_id="swarm-scope", goal="edit", model="fake",
        tools=[{"id": "file.write", "type": "file.write"}], executor=executor,
        limits=LIMITS, allow_write=True,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "edit the source"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert calls == []


def test_write_capability_requires_an_explicit_scope():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((member["id"], tool_id))
        return {"written": True}, True

    class NoScopeGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({"agents": [{
                    "id": "a1", "task": "edit without a scope",
                    "tools": ["file.write"],
                }]}), "usage": {}}
            if "You are one member" in system:
                return {"reply": json.dumps({"tool": "file.write",
                                             "input": {"path": "x.txt",
                                                       "content": "x"}}), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": "no write scope"}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=NoScopeGateway(), swarm_id="swarm-no-scope", goal="edit", model="fake",
        tools=[{"id": "file.write", "type": "file.write"}], executor=executor,
        limits=LIMITS, allow_write=True,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "edit without a scope"}],
                             strategy="map_reduce", rounds=0)
    assert calls == []
    # No write scope means no write tool, but the run explains that instead of
    # aborting the whole swarm.
    assert result["ok"] is True
    assert result["agents"][0]["output"]
    assert any("tool budget" in warning.lower() for warning in result["warnings"]), result


def test_shell_cannot_bypass_a_members_write_scope():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((tool_id, arguments))
        return {"ok": True}, True

    class ShellGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({"agents": [{
                    "id": "a1", "task": "run a command",
                    "tools": ["shell.exec"], "writes": ["src"],
                }]}), "usage": {}}
            if "You are one member" in system:
                if "write scope" in user.lower():
                    return {"reply": json.dumps({"final": "shell refused"}), "usage": {}}
                return {"reply": json.dumps({
                    "tool": "shell.exec",
                    "input": {"command": "src/x; rm -rf build"},
                }), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": "done"}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=ShellGateway(), swarm_id="swarm-shell-scope", goal="run", model="fake",
        tools=[{"id": "shell.exec", "type": "shell.exec"}], executor=executor,
        limits=LIMITS, allow_write=True,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "run a command"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert calls == []


def test_synthesis_without_a_final_answer_falls_back_to_member_results():
    class NoFinalGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({"agents": [{"id": "a1", "task": "answer"}],
                                             "rounds": 0}), "usage": {}}
            if "You are one member" in system:
                return {"reply": json.dumps({"final": "member finding"}), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"summary": "no final field"}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=NoFinalGateway(), swarm_id="swarm-no-final", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert "member finding" in result["final"]
    assert any("without a final" in warning for warning in result["warnings"])


def test_synthesis_accepts_a_non_string_final_value():
    class NumberFinalGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({"agents": [{"id": "a1", "task": "answer"}],
                                             "rounds": 0}), "usage": {}}
            if "You are one member" in system:
                return {"reply": json.dumps({"final": "finding"}), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": 42}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=NumberFinalGateway(), swarm_id="swarm-number-final", goal="answer",
        model="fake", tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True and result["final"] == "42"


def test_leader_cannot_raise_the_requested_feedback_rounds():
    class FinalGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({"rounds": 2, "agents": [
                    {"id": "a1", "task": "one"}, {"id": "a2", "task": "two"},
                ]}), "usage": {}}
            if "You are one member" in system:
                return {"reply": json.dumps({"final": "done"}), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": "merged"}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=FinalGateway(), swarm_id="swarm-round-cap", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "one"},
                                     {"id": "a2", "task": "two"}],
                             strategy="peer_review", rounds=0)
    assert result["ok"] is True
    assert result["round"] == 0
    assert result["reviews"] == []


def test_pipeline_strategy_hands_each_member_the_previous_work():
    class PipelineGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.saw_previous = False

        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "pipeline", "rounds": 0,
                    "agents": [{"id": "a1", "task": "first stage"},
                               {"id": "a2", "task": "second stage"}],
                }), "usage": {}}
            if "You are one member" in system:
                if "Previous stages to build on" in user:
                    self.saw_previous = True
                return {"reply": json.dumps({"final": "stage output"}), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": "pipeline result"}), "usage": {}}
            return {"reply": "free text", "usage": {}}

    gateway = PipelineGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-pipeline", goal="stage the work", model="fake",
        tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "first stage"},
                                     {"id": "a2", "task": "second stage"}],
                             strategy="auto", rounds=0)
    assert result["ok"] is True and result["final"] == "pipeline result"
    assert result["strategy"] == "pipeline"
    assert gateway.saw_previous
    assert any("pipeline has no dependencies" in warning
               for warning in result["warnings"])


def test_operator_message_is_refused_after_the_swarm_finishes():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-op", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    coordinator.run(agents=[{"id": "a1", "task": "answer"}], strategy="map_reduce", rounds=0)
    with pytest.raises(SwarmLimitError, match="finished"):
        coordinator.post_operator_message("please stop")


def test_a_failed_leader_degrades_to_member_results():
    class FailingLeaderGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system or "Synthesise" in system:
                raise RuntimeError("leader model unavailable")
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "member finding"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=FailingLeaderGateway(), swarm_id="swarm-leader-down", goal="answer",
        model="fake", tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert "member finding" in result["final"]
    assert any("synthesis failed" in warning.lower() for warning in result["warnings"])


def test_a_time_budget_ends_a_slow_swarm():
    class SlowGateway(SwarmGateway):
        def chat(self, config):
            raise SwarmTimeout("Swarm time budget exhausted")

    coordinator = SwarmCoordinator(
        gateway=SlowGateway(), swarm_id="swarm-slow", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_seconds=10, max_steps=1),
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is False
    assert "time budget" in result["error"].lower()


def test_abandoned_members_block_their_mission_work():
    class TimeoutMemberGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "answer", "tools": []}],
                    "todos": [{"id": "answer", "text": "Answer", "owner": "a1"}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                raise SwarmTimeout("Swarm time budget exhausted")
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=TimeoutMemberGateway(), swarm_id="swarm-abandoned",
        goal="answer", model="fake", tools=[],
        limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=10),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is False
    step = result["todos"]["steps"][0]
    assert step["id"] == "answer" and step["status"] == "blocked"
    intents = [node for node in result["graph"]["nodes"]
               if node["kind"] == "intent"]
    assert intents and intents[0]["status"] == "blocked"
    hints = [node for node in result["graph"]["nodes"]
             if node["kind"] == "hint" and node["status"] == "blocked"]
    assert hints and "budget" in hints[0]["text"].lower()


def test_an_abandoned_reviewer_does_not_duplicate_a_completed_fact():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-abandoned-review", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    goal = coordinator._graph.add_node("goal", "Goal")
    intent = coordinator._graph.add_node("intent", "Member", parent=goal["id"])
    member = SwarmMember(
        id="a1", label="A", role="reviewer", task="review", status="reviewing",
        phase="review", output="a completed result", summary="a completed result",
        intent_id=intent["id"], result_recorded=True,
    )
    coordinator._members = [member]
    coordinator._by_id = {member.id: member}

    coordinator._abandon_members("failed", "review timed out")

    assert member.status == "done"
    assert coordinator._graph.find("fact") == []
    assert coordinator._graph.get(intent["id"])["status"] == "done"


def test_json_parser_accepts_fences_and_plain_text():
    assert _json_object('```json\n{"tool": "file.read"}\n```') == {"tool": "file.read"}
    assert _json_object("no object") is None


def test_write_scope_targets_are_lexically_normalised():
    assert _relative_target("src/../etc/passwd") == "etc/passwd"
    assert _relative_target("./src/app.py") == "src/app.py"
    assert _relative_target("../escape") == "../"
    assert _relative_target("/absolute") == "../"


def test_blackboard_starts_with_goal_and_plan_and_shares_results():
    events = []
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-shared", goal="understand x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=LIMITS, on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="map_reduce", rounds=0,
    )

    assert result["ok"] is True, result.get("error")
    board = {entry["key"]: entry for entry in result["blackboard"]}
    assert board["swarm.goal"]["author"] == "leader"
    assert board["swarm.goal"]["value"] == "understand x"
    assert board["swarm.plan"]["author"] == "leader"
    assert [member["id"] for member in board["swarm.plan"]["value"]["members"]] == ["a1", "a2"]
    assert board["result.a1"]["author"] == "a1"
    assert board["result.a1"]["value"]["output"] == "findings for the leader"
    assert board["result.a2"]["author"] == "a2"
    automatic = [fields for kind, fields in events
                 if kind == "swarm_memory" and fields.get("automatic")]
    assert {fields["key"] for fields in automatic} == {"result.a1", "result.a2"}


def test_member_and_review_prompts_include_peer_results():
    limits = SwarmLimits(max_agents=3, max_steps=4, max_rounds=1, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-digest", goal="understand x",
        model="fake", tools=[], limits=limits,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read the file"},
        {"id": "a2", "task": "check the file"},
        {"id": "a3", "task": "check the logs"},
    ])
    coordinator._build_members(specs)
    first, second, third = coordinator._members
    first.output = "the file says hello"
    first.version = 2
    first.score = 4.5
    third.output = "the logs say goodbye"

    member_prompt = coordinator._member_messages(second, "work", [])
    member_text = "\n".join(item["content"] for item in member_prompt)
    assert "Peer results so far" in member_text
    assert "the file says hello" in member_text
    assert "(a1, researcher, v2, score 4.5)" in member_text
    assert "read the file" in member_text  # the team block names every member's task

    review_prompt = coordinator._review_messages(second, first, {"focus": "accuracy"}, 1)
    review_system, review_user = review_prompt[0]["content"], review_prompt[1]["content"]
    assert "Peer results (compare the target against them" in review_user
    assert "the logs say goodbye" in review_user
    assert "the file says hello" not in review_system  # the target is shown in full in the user turn
    assert "the file says hello" in review_user
    assert "read the file" in review_system


def test_a_large_swarm_prompt_keeps_the_tools_and_summarises_the_team():
    limits = SwarmLimits(max_agents=40, max_steps=2, max_rounds=1, max_seconds=20)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-large-team", goal="audit the package",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}], limits=limits,
    )
    specs = coordinator._normalise_agents([
        {"id": f"a{index}", "task": f"inspect module {index}",
         "lead": "" if index == 0 else "a1"}
        for index in range(40)
    ])
    coordinator._build_members(specs)
    assert len(coordinator._members) == 40
    member = coordinator._members[7]

    system, user = coordinator._member_messages(member, "work", [])
    system_text = system["content"]
    assert "Available tools:" in system_text
    assert "file.read" in system_text
    assert system_text.count("\n- …") == 1  # the rest of the team is a count, not 32 rows
    assert "more teammate(s)" in system_text
    assert member.task in user["content"]

    review_system = coordinator._review_messages(
        member, coordinator._members[0], {"focus": "accuracy"}, 1)[0]["content"]
    assert "Review focus: accuracy" in review_system
    assert "Available tools:" in review_system


def test_duplicate_plan_tasks_are_skipped_with_a_warning():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-duplicate", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read the file"},
        {"id": "a2", "task": "  Read   the FILE "},
    ])
    assert [spec["id"] for spec in specs] == ["a1"]
    assert any("duplicate" in warning for warning in coordinator.warnings)


def test_result_sharing_survives_a_full_blackboard():
    limits = SwarmLimits(max_agents=2, max_steps=4, max_rounds=0, max_seconds=20,
                         max_messages=40, max_message_chars=200,
                         max_memory_entries=1, max_memory_chars=200)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-full-board", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=limits,
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="map_reduce", rounds=0,
    )
    assert result["ok"] is True, result.get("error")
    assert result["blackboard_count"] <= 1


def test_prompt_trimming_keeps_the_newest_knowledge():
    assert _elide("short text", 80) == "short text"
    trimmed = _elide("HEAD " + "x" * 500 + " TAIL-MARKER", 120)
    assert trimmed.startswith("HEAD") and trimmed.endswith("TAIL-MARKER")
    assert "…" in trimmed and len(trimmed) <= 120

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-budget", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=1_000),
    )
    fitted = coordinator._fit_messages([
        {"role": "system", "content": "s" * 1_500},
        {"role": "user", "content": "newest request"},
    ])
    assert fitted[-1]["content"] == "newest request"
    assert len(fitted[0]["content"]) <= 1_000
    assert sum(len(item["content"]) for item in fitted) <= 1_000

    fitted = coordinator._fit_messages([
        {"role": "system", "content": "s" * 900},
        {"role": "user", "content": "START " + "y" * 3_000 + " LATEST-FINDING"},
    ])
    assert fitted[-1]["content"].startswith("START")
    assert fitted[-1]["content"].endswith("LATEST-FINDING")
    assert sum(len(item["content"]) for item in fitted) <= 1_000


def test_a_hung_model_call_cannot_outlive_the_time_budget():
    class HungGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.release = threading.Event()

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                self.release.wait(5)
                return {"reply": json.dumps({"final": "late"}), "usage": {}}
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "answer"}],
                }), "usage": {}}
            return super().chat(config)

    gateway = HungGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-hung", goal="answer", model="fake", tools=[],
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=0.25,
                           max_messages=20, max_message_chars=200),
    )
    started = time.monotonic()
    try:
        result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                                 strategy="map_reduce", rounds=0)
    finally:
        gateway.release.set()
    elapsed = time.monotonic() - started

    assert result["ok"] is False
    assert "time budget" in result["error"].lower()
    assert elapsed < 4
    assert [agent["status"] for agent in result["agents"]] == ["failed"]
    assert result["agents"][0]["ended"]


def test_a_timed_out_tool_loop_keeps_the_work_already_collected():
    events = []

    class BusyGateway(SwarmGateway):
        def chat(self, config):
            self.calls.append(copy.deepcopy(config))
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [
                        {"id": "a1", "label": "Prod", "role": "reader",
                         "task": "find the answer"},
                        {"id": "a2", "label": "Busy", "role": "reader",
                         "task": "keep looking", "tools": ["file.read"]},
                    ],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                final = ("merged: prod finding" if "prod finding" in user else "merged")
                return {"reply": json.dumps({"final": final, "summary": "done",
                                             "confidence": 0.5}), "usage": {}}
            if "You are Prod (a1)" in system:
                return {"reply": json.dumps({"final": "prod finding"}), "usage": {}}
            if "You are Busy (a2)" in system:
                if "Tool budget reached" in user:
                    return {"reply": json.dumps({"final": "busy partial"}), "usage": {}}
                return {"reply": json.dumps({
                    "tool": "file.read", "input": {"path": "x.txt"}}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=BusyGateway(), swarm_id="swarm-budget-partial", goal="answer",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        limits=SwarmLimits(max_agents=2, max_steps=10, max_rounds=0, max_seconds=10,
                           max_messages=40, max_message_chars=200),
        on_event=lambda kind, **fields: events.append(fields)
        if kind == "swarm_end" else None,
    )

    def executor(member, tool_id, arguments):
        if member.get("id") == "a2":
            # The next round is past the work deadline, but the finish reserve is intact.
            coordinator.work_deadline = time.monotonic() - 1
        return {"content": "observation"}, True

    coordinator.executor = executor
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True
    assert result["timed_out"] is True
    assert result["assembled"] is False
    assert "prod finding" in result["final"]
    assert any("work deadline" in warning for warning in result["warnings"])
    agents = {item["id"]: item for item in result["agents"]}
    assert agents["a1"]["status"] == "done"
    assert agents["a2"]["status"] == "done"
    assert agents["a2"]["output"] == "busy partial"
    assert events and events[-1]["timed_out"] is True and events[-1]["ok"] is True


def test_a_hung_member_does_not_discard_a_finished_members_work():
    class OneHungGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.release = threading.Event()

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [
                        {"id": "fast", "label": "Fast", "role": "reader",
                         "task": "answer quickly"},
                        {"id": "hung", "label": "Hung", "role": "reader",
                         "task": "answer slowly"},
                    ],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                return {"reply": json.dumps({"final": "synthesised"}), "usage": {}}
            if "You are Fast (fast)" in system:
                return {"reply": json.dumps({"final": "fast finding"}), "usage": {}}
            if "You are Hung (hung)" in system:
                self.release.wait(5)
                return {"reply": json.dumps({"final": "late"}), "usage": {}}
            return super().chat(config)

    gateway = OneHungGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-hung-partial", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=0.25,
                                     max_messages=20, max_message_chars=200),
        on_event=None,
    )
    started = time.monotonic()
    try:
        result = coordinator.run(strategy="map_reduce", rounds=0)
    finally:
        gateway.release.set()
    elapsed = time.monotonic() - started

    assert result["ok"] is True
    assert result["timed_out"] is True
    assert result["assembled"] is True
    assert result["final"].startswith("> The time budget ended before the leader")
    assert "fast finding" in result["final"]
    agents = {item["id"]: item for item in result["agents"]}
    assert agents["fast"]["status"] == "done"
    assert agents["hung"]["status"] == "failed"
    assert any("continues with the results it has" in warning
               for warning in result["warnings"])
    assert elapsed < 4


def test_member_tools_are_refused_once_the_work_budget_is_over():
    called = []
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-tool-deadline", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda *arguments: called.append(arguments) or ({"content": "x"}, True),
        limits=SwarmLimits(max_agents=1),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer",
                         tools=["file.read"])
    coordinator.work_deadline = time.monotonic() - 1

    reply = coordinator._member_tool(
        member, {"tool": "file.read", "input": {"path": "x.txt"}}, {}, 1)

    assert "work budget is over" in reply.lower()
    assert coordinator.timed_out is True
    assert called == []


def test_the_finish_reserve_is_bounded_for_short_and_long_runs():
    assert _finish_reserve(0) == 0
    assert _finish_reserve(2) == 1.0
    assert _finish_reserve(20) == 5.0
    assert _finish_reserve(300) == 45.0
    assert _finish_reserve(1000) == 120.0
    assert _finish_reserve(1800) == 120.0


def test_peer_reviews_are_skipped_once_the_work_budget_is_over():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-review-deadline", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1, max_reviews=2),
    )
    coordinator.work_deadline = time.monotonic() - 1

    assert coordinator._review_round(1) is False
    assert coordinator.timed_out is True
    assert any("reviews were skipped" in warning for warning in coordinator.warnings)


def test_a_synthesis_timeout_returns_the_members_work():
    class SynthesisTimeoutGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "label": "Reader", "role": "reader",
                                "task": "answer"}],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                raise SwarmTimeout("Swarm time budget exhausted")
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "member answer"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=SynthesisTimeoutGateway(), swarm_id="swarm-synthesis-timeout",
        goal="answer", model="fake", tools=[],
        limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=20),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True
    assert result["timed_out"] is True
    assert result["assembled"] is True
    assert "member answer" in result["final"]
    assert "## Reader" in result["final"]
    assert any("time budget ended before the leader" in warning
               for warning in result["warnings"])


def test_late_worker_events_are_ignored_after_the_run_ends():
    events = []
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-late", goal="answer", model="fake",
        tools=[], limits=LIMITS, on_event=lambda kind, **fields: events.append(kind),
    )
    coordinator.status = "completed"
    coordinator._emit("swarm_agent_step", agent="a1")
    coordinator._emit("swarm_end", ok=True)
    assert events == ["swarm_end"]


def test_a_false_string_stops_the_feedback_loop():
    class DecisionGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "peer_review", "rounds": 2,
                    "agents": [{"id": "a1", "task": "read the file"},
                               {"id": "a2", "task": "check the file"}],
                }), "usage": {}}
            if "Decide whether another revision round" in system:
                return {"reply": json.dumps({"continue": "false", "reason": "good enough"}),
                        "usage": {}}
            return super().chat(config)

    limits = SwarmLimits(max_agents=2, max_steps=4, max_rounds=2, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20)
    coordinator = SwarmCoordinator(
        gateway=DecisionGateway(), swarm_id="swarm-bool", goal="understand x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=limits,
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="peer_review", rounds=2,
    )
    assert result["ok"] is True
    assert result["round"] == 1
    assert len(result["reviews"]) == 2


def test_garbage_rounds_do_not_raise_before_the_run_starts():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-rounds", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "read the file"}],
                             strategy="map_reduce", rounds="lots")
    assert result["ok"] is True
    assert result["requested_rounds"] == 0


def test_a_mission_string_shorthand_is_accepted():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-shorthand", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    assert coordinator._normalise_actions({"mission": "status"}, "work") == [
        {"op": "mission", "action": "status"}]
    assert coordinator._normalise_actions(
        {"actions": [{"type": "mission", "action": "claim", "id": "t1"}]},
        "work") == [{"type": "mission", "action": "claim", "id": "t1",
                     "op": "mission"}]


def test_a_swarm_cannot_run_twice():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-once", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=LIMITS,
    )
    coordinator.run(agents=[{"id": "a1", "task": "read the file"}],
                    strategy="map_reduce", rounds=0)
    with pytest.raises(SwarmError, match="already run"):
        coordinator.run(agents=[{"id": "a1", "task": "read the file"}],
                        strategy="map_reduce", rounds=0)


def test_a_failed_review_keeps_the_members_completed_work():
    class ReviewFailureGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are reviewing" in system:
                raise RuntimeError("review model offline")
            return super().chat(config)

    limits = SwarmLimits(max_agents=2, max_steps=4, max_rounds=1, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20)
    coordinator = SwarmCoordinator(
        gateway=ReviewFailureGateway(), swarm_id="swarm-review-down", goal="understand x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=limits,
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="peer_review", rounds=1,
    )
    assert result["ok"] is True
    assert result["failed"] == 0
    assert all(agent["status"] == "done" for agent in result["agents"])
    assert all(agent["output"] for agent in result["agents"])
    assert any("review failed" in warning.lower() for warning in result["warnings"])


def test_a_review_with_a_wrong_target_is_corrected_to_the_assignment():
    class WrongTargetGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are reviewing" in system:
                return {"reply": json.dumps({"review": {
                    "target": "a2", "score": 5, "strengths": ["clear"],
                    "issues": [], "suggestions": [], "summary": "good",
                }}), "usage": {}}
            return super().chat(config)

    limits = SwarmLimits(max_agents=2, max_steps=4, max_rounds=1, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20)
    coordinator = SwarmCoordinator(
        gateway=WrongTargetGateway(), swarm_id="swarm-wrong-target", goal="understand x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=limits,
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read the file"},
                {"id": "a2", "task": "check the file"}],
        strategy="peer_review", rounds=1,
    )
    assert result["ok"] is True
    pairs = {(review["reviewer"], review["target"]) for review in result["reviews"]}
    assert pairs == {("a1", "a2"), ("a2", "a1")}


def test_an_empty_model_reply_is_retried_once():
    class EmptyOnceGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.empty = False

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                if not self.empty:
                    self.empty = True
                    return {"reply": "", "usage": {}}
                return {"reply": json.dumps({"final": "recovered answer"}), "usage": {}}
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "answer"}],
                }), "usage": {}}
            if "Synthesise" in system:
                return {"reply": json.dumps({"final": "final answer"}), "usage": {}}
            return super().chat(config)

    events = []
    coordinator = SwarmCoordinator(
        gateway=EmptyOnceGateway(), swarm_id="swarm-empty", goal="answer", model="fake",
        tools=[], limits=LIMITS,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert result["agents"][0]["output"] == "recovered answer"
    assert result["agents"][0]["steps"] == 1
    assert result["final"] == "final answer"
    assert any(kind == "swarm_agent_status" and "empty reply" in fields.get("message", "")
               for kind, fields in events)


def test_a_truncated_reasoning_reply_retries_with_a_larger_budget():
    class ReasonerGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_calls = []

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "answer"}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                self.member_calls.append((config["max_tokens"], config.get("reasoning_effort")))
                if len(self.member_calls) == 1:
                    # A reasoning model can spend the whole budget thinking and write
                    # nothing visible, or stop mid-sentence at the limit.
                    return {
                        "reply": "",
                        "finish_reason": "length",
                        "usage": {"completion_tokens": config["max_tokens"]},
                    }
                return {"reply": json.dumps({"final": "recovered answer"}), "usage": {}}
            return super().chat(config)

    gateway = ReasonerGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-reasoner", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert result["agents"][0]["output"] == "recovered answer"
    assert gateway.member_calls == [(2_500, None), (6_000, None)]


def test_a_member_recovers_when_the_output_budget_runs_out_twice():
    """An empty truncated turn must not fail a member that already has observations."""
    class EmptyReasonerGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_calls = []

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "read and answer",
                                "tools": ["file.read"]}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                self.member_calls.append(config["max_tokens"])
                if len(self.member_calls) == 1:
                    return {"reply": json.dumps({
                        "tool": "file.read", "input": {"path": "x.txt"}}), "usage": {}}
                if len(self.member_calls) in (2, 3):
                    # The initial call and its larger-budget retry both spend the
                    # whole budget reasoning and emit no visible text.
                    return {"reply": "", "finish_reason": "length",
                            "usage": {"completion_tokens": config["max_tokens"]}}
                return {"reply": json.dumps({"final": "recovered from observations"}),
                        "usage": {}}
            return super().chat(config)

    gateway = EmptyReasonerGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-empty-budget", goal="read and answer",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "evidence"}, True),
        limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "read and answer"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["agents"][0]["output"] == "recovered from observations"
    assert gateway.member_calls[:3] == [2_500, 2_500, 6_000]
    assert any("output limit" in warning for warning in result["warnings"])


def test_a_swarm_retry_keeps_the_configured_effort():
    class ReasonerGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_calls = []

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "answer"}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                self.member_calls.append(config.get("reasoning_effort"))
                if len(self.member_calls) == 1:
                    return {"reply": "", "finish_reason": "length",
                            "usage": {"completion_tokens": config["max_tokens"]}}
                return {"reply": json.dumps({"final": "recovered answer"}), "usage": {}}
            return super().chat(config)

    gateway = ReasonerGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-keep-effort", goal="answer", model="fake",
        tools=[], limits=LIMITS, effort="max",
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert gateway.member_calls == ["max", "max"]


def test_swarm_accepts_xhigh_and_max_effort_levels():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-effort-levels", goal="answer",
        model="fake", tools=[], limits=LIMITS, effort="xhigh", member_effort="max",
    )
    assert coordinator.effort == "xhigh"
    assert coordinator.member_effort == "max"


def test_an_empty_synthesis_retries_with_a_larger_budget():
    class EmptySynthesis(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.synthesis_calls = []

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "answer"}],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                self.synthesis_calls.append((config["max_tokens"], config.get("reasoning_effort")))
                if len(self.synthesis_calls) == 1:
                    return {"reply": "", "finish_reason": "length",
                            "usage": {"completion_tokens": config["max_tokens"]}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "member finding"}), "usage": {}}
            return super().chat(config)

    gateway = EmptySynthesis()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-empty-synthesis", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True and result["final"] == "merged answer"
    assert gateway.synthesis_calls == [(12_000, None), (24_000, None)]


def test_the_retry_budget_grows_without_shrinking_a_large_budget():
    assert _retry_tokens(300) == 6_000
    assert _retry_tokens(1_200) == 6_000
    assert _retry_tokens(4_000) == 8_000
    assert _retry_tokens(8_000) == 16_000
    assert _retry_tokens(20_000) == 40_000
    assert _retry_tokens(40_000) == 65_536
    assert _retry_tokens(70_000) == 70_000


PNG_DATA_URL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_goal_images_reach_planning_members_and_synthesis():
    class ImageGateway(SwarmGateway):
        def chat(self, config):
            self.calls.append(copy.deepcopy(config))
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "inspect"}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "looks like a logo"}),
                        "usage": {}}
            if "Synthesise the members' work" in system:
                return {"reply": json.dumps({"final": "it is a logo"}), "usage": {}}
            return super().chat(config)

    gateway = ImageGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-images", goal="inspect logo", model="fake",
        tools=[], limits=LIMITS, goal_images=[PNG_DATA_URL],
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "inspect"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True and result["final"] == "it is a logo"
    phases = []
    for call in gateway.calls:
        system = call["messages"][0]["content"]
        last = call["messages"][-1].get("content")
        if isinstance(last, list):
            assert any(part.get("type") == "image_url"
                       and part["image_url"]["url"] == PNG_DATA_URL
                       for part in last)
            phases.append(system)
    assert any("Plan a focused team" in system for system in phases)
    assert any("You are one member of the swarm" in system for system in phases)
    assert any("Synthesise the members' work" in system for system in phases)


def test_fit_messages_preserves_native_image_parts():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-fit-images", goal="inspect", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1),
    )
    image_part = {"type": "image_url", "image_url": {"url": PNG_DATA_URL}}
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": [
            {"type": "text", "text": "task " + "x" * 5_000},
            image_part,
        ]},
        {"role": "assistant", "content": "a" * 1_000},
        {"role": "user", "content": "u" * 1_000},
    ]
    fitted = coordinator._fit_messages(messages, budget=1_200)
    image_turns = [item for item in fitted if isinstance(item.get("content"), list)]
    assert len(image_turns) == 1
    assert image_part in image_turns[0]["content"]


def test_synthesis_uses_a_small_declared_output_limit():
    gateway = SwarmGateway()
    gateway.output_limit = lambda model_id=None: 2_000
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-synthesis-limit", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True and result["final"] == "merged answer"
    synthesis = [call for call in gateway.calls
                 if "Synthesise the members' work" in call["messages"][0]["content"]]
    assert synthesis and synthesis[0]["max_tokens"] == 2_000


def test_high_effort_synthesis_recovers_with_a_low_effort_fallback():
    class BudgetSynthesis(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.synthesis_calls = []

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "answer"}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "member finding"}), "usage": {}}
            if "Synthesise the members' work" in system:
                self.synthesis_calls.append(
                    (config["max_tokens"], config.get("reasoning_effort")))
                if len(self.synthesis_calls) <= 2:
                    return {"reply": "", "finish_reason": "length",
                            "usage": {"completion_tokens": config["max_tokens"]}}
                return {"reply": json.dumps({"final": "recovered synthesis"}), "usage": {}}
            return super().chat(config)

    gateway = BudgetSynthesis()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-budget-fallback", goal="answer", model="fake",
        tools=[], limits=LIMITS, effort="high",
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True and result["final"] == "recovered synthesis"
    assert gateway.synthesis_calls == [
        (12_000, "high"), (24_000, "high"), (12_000, "low"),
    ]


def test_an_exhausted_reasoning_budget_reports_an_actionable_error():
    class EmptyReasoner(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                return {"reply": "", "finish_reason": "length",
                        "usage": {"completion_tokens": config["max_tokens"]}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=EmptyReasoner(), swarm_id="swarm-empty-budget", goal="answer",
        model="fake", tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is False
    assert "output budget" in result["agents"][0]["error"]
    assert "Solo" in result["agents"][0]["error"]


def test_a_max_tokens_finish_reason_reports_an_actionable_error():
    class EmptyReasoner(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                return {"reply": "", "finish_reason": "max_tokens",
                        "usage": {"completion_tokens": config["max_tokens"]}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=EmptyReasoner(), swarm_id="swarm-empty-max-tokens", goal="answer",
        model="fake", tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is False
    assert "output budget" in result["agents"][0]["error"]


def test_a_reworded_duplicate_is_not_added_as_a_new_member():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-merge", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    explicit = coordinator._normalise_agents([{"id": "a1", "task": "read the file"}])
    planned = coordinator._normalise_agents([{"id": "a2", "task": "  READ   the FILE "}])
    merged = coordinator._merge_agents(explicit, planned)
    assert [item["id"] for item in merged] == ["a1"]


def test_disabled_tools_are_not_offered_to_members():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-disabled", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read", "enabled": "false"},
               {"id": "file.search", "type": "file.search", "enabled": True}],
        limits=LIMITS,
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read the file"}])
    coordinator._build_members(specs)
    assert coordinator._members[0].tools == ["file.search"]


def test_a_wildcard_tool_grant_offers_every_tool():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-wildcard", goal="research", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "http.fetch", "type": "http.fetch"}],
        limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "research broadly", "tools": ["*"]}])
    coordinator._build_members(specs)
    assert set(coordinator._members[0].tools) == {"file.read", "http.fetch"}


def test_a_single_web_tool_grant_extends_to_the_retrieval_family():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-web-family", goal="research", model="fake",
        tools=[{"id": "news.headlines", "type": "news.headlines"},
               {"id": "http.fetch", "type": "http.fetch"},
               {"id": "browser.fetch", "type": "browser.fetch"},
               {"id": "file.read", "type": "file.read"}],
        limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read the news", "tools": ["news.headlines"]}])
    coordinator._build_members(specs)
    assert set(coordinator._members[0].tools) == {
        "news.headlines", "http.fetch", "browser.fetch"}


def test_a_web_search_grant_extends_to_the_available_retrieval_family():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-web-search-family", goal="research",
        model="fake",
        tools=[{"id": "web.search", "type": "web.search"},
               {"id": "http.fetch", "type": "http.fetch"},
               {"id": "file.read", "type": "file.read"}],
        limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "research", "tools": ["web.search"]}])
    coordinator._build_members(specs)
    assert set(coordinator._members[0].tools) == {"web.search", "http.fetch"}


def test_the_web_family_skips_tools_that_are_disabled_or_absent():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-web-partial", goal="research", model="fake",
        tools=[{"id": "http.fetch", "type": "http.fetch"},
               {"id": "browser.fetch", "type": "browser.fetch", "enabled": False}],
        limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read the news", "tools": ["http.fetch"]}])
    coordinator._build_members(specs)
    assert coordinator._members[0].tools == ["http.fetch"]


def test_a_blackboard_task_gets_file_write_with_a_matching_scope():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-board-scope", goal="research", model="fake",
        tools=[{"id": "news.headlines", "type": "news.headlines"},
               {"id": "file.write", "type": "file.write"}],
        limits=LIMITS, allow_write=True, allow_os_access=False,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "write the best items to blackboard/final.md",
         "tools": ["news.headlines"], "writes": ["blackboard"]}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert "file.write" in member.tools
    assert member.read_only is False


def test_a_blackboard_task_gets_file_write_without_a_scope_under_os_access():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-board-os", goal="research", model="fake",
        tools=[{"id": "news.headlines", "type": "news.headlines"},
               {"id": "file.write", "type": "file.write"}],
        limits=LIMITS, allow_write=True, allow_os_access=True,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "record the findings on the blackboard",
         "tools": ["news.headlines"]}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert "file.write" in member.tools
    assert member.read_only is False


def test_a_blackboard_task_stays_read_only_without_a_scope_or_os_access():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-board-closed", goal="research", model="fake",
        tools=[{"id": "news.headlines", "type": "news.headlines"},
               {"id": "file.write", "type": "file.write"}],
        limits=LIMITS, allow_write=True, allow_os_access=False,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "write the best items to blackboard/final.md",
         "tools": ["news.headlines"]}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert "file.write" not in member.tools
    assert member.read_only is True


def test_a_member_can_be_planned_with_no_tools():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-no-tools", goal="reason", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "http.fetch", "type": "http.fetch"}],
        limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "reason about the goal", "tools": ["none"]}])
    coordinator._build_members(specs)
    assert coordinator._members[0].tools == []


def test_an_explicit_no_tools_grant_is_not_overridden_by_the_task_text():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-no-tools-write", goal="write", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "file.write", "type": "file.write"}],
        allow_write=True, limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "write the report", "tools": ["none"],
         "writes": ["reports"]},
    ])
    coordinator._build_members(specs)
    assert coordinator._members[0].tools == []


def test_os_access_lets_a_writer_use_the_workspace_without_a_scope():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-os-write", goal="save notes", model="fake",
        tools=[{"id": "file.write", "type": "file.write"}],
        limits=LIMITS, allow_write=True, allow_os_access=True,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "write the notes", "tools": ["*"]}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert "file.write" in member.tools and member.read_only is False


def test_long_member_ids_still_share_reviews_on_the_blackboard():
    first, second = "a" * 48, "b" * 48
    limits = SwarmLimits(max_agents=2, max_steps=4, max_rounds=1, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-long-ids", goal="understand x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=limits,
    )
    result = coordinator.run(
        agents=[{"id": first, "task": "read the file"},
                {"id": second, "task": "check the file"}],
        strategy="peer_review", rounds=1,
    )
    assert result["ok"] is True
    assert len(result["reviews"]) == 2
    review_keys = [entry["key"] for entry in result["blackboard"]
                   if entry["key"].startswith("review.")]
    assert len(review_keys) == 2
    assert all(len(key) <= 80 for key in review_keys)
    assert len(set(review_keys)) == 2


def test_blackboard_tracks_an_epoch_and_prioritises_recent_updates():
    board = SwarmBlackboard(max_entries=4, max_chars=200)
    assert board.epoch == 0
    board.write("a", "one", 1)
    board.write("b", "two", 2)
    board.write("a", "one", 3)
    assert board.epoch == 3
    assert [entry["key"] for entry in board.snapshot()] == ["two", "one"]
    assert board.delete("two") and board.epoch == 4
    assert not board.delete("missing") and board.epoch == 4


def test_blackboard_digest_can_skip_prefetched_results():
    board = SwarmBlackboard(max_entries=4, max_chars=200)
    board.write("a", "finding.x", "kept")
    board.write("a", "result.a1", "shown elsewhere")
    digest = board.digest(skip=("result.",))
    assert "finding.x" in digest and "result.a1" not in digest
    assert board.digest(skip=("finding.", "result.")) == "(no other shared notes)"


def test_blackboard_caches_invalidate_on_write_and_delete():
    board = SwarmBlackboard(max_entries=6, max_chars=2000)
    board.write("a1", "finding.retry", "retry helper in backoff.py", note="must verify")
    board.write("a2", "finding.docs", "docs mention setup")
    first = board.recall("trace the retry helper", limit=3, value_chars=200)
    assert first.splitlines()[0].startswith("- finding.retry")
    assert board.recall("trace the retry helper", limit=3, value_chars=200) == first
    digest = board.digest(limit=5, value_chars=200)
    assert "finding.retry" in digest

    board.write("a1", "finding.retry", "retry helper moved to timeout.py",
                note="must verify")
    updated = board.recall("trace the retry helper", limit=3, value_chars=200)
    assert "timeout.py" in updated and "backoff.py" not in updated
    assert "timeout.py" in board.digest(limit=5, value_chars=200)
    assert board.delete("finding.docs")
    assert "finding.docs" not in board.digest(limit=5, value_chars=200)


def test_a_message_backlog_drains_in_one_member_observation():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-ipc-backlog", goal="answer",
        model="fake", tools=[], limits=SwarmLimits(
            max_agents=2, max_steps=2, max_rounds=0, max_seconds=20,
            max_messages=60, max_message_chars=200),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "answer"},
        {"id": "a2", "task": "assist"},
    ])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    for index in range(10):
        coordinator._channel.send("a2", "a1", f"update {index}")

    observation = coordinator._member_observation(member, "work")
    assert all(f"update {index}" in observation for index in range(10))
    assert "New messages" in observation
    assert "update 0" not in coordinator._member_observation(member, "work")


def test_member_observation_repeats_the_blackboard_only_when_it_changes():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-incremental", goal="understand x",
        model="fake", tools=[], limits=LIMITS,
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read the file"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    coordinator._member_messages(member, "work", [])

    assert "Blackboard" not in coordinator._member_observation(member, "work")
    coordinator._blackboard.write("a1", "finding.new", {"ok": True})
    changed = coordinator._member_observation(member, "work")
    assert "finding.new" in changed and "Blackboard now" in changed
    assert "Blackboard" not in coordinator._member_observation(member, "work")


def test_member_prompt_does_not_repeat_shared_results_from_the_blackboard():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-no-repeat", goal="understand x",
        model="fake", tools=[], limits=LIMITS,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read the file"},
        {"id": "a2", "task": "check the file"},
    ])
    coordinator._build_members(specs)
    first, second = coordinator._members
    first.output = "unique peer output"
    coordinator._publish_result(first)

    prompt = coordinator._member_messages(second, "work", [])
    text = "\n".join(item["content"] for item in prompt)
    assert "unique peer output" in text  # the peer digest
    assert "result.a1" not in text  # the blackboard digest skips automatic results


def test_read_only_tool_results_are_reused_and_writes_invalidate():
    calls = []
    events = []

    def executor(member, tool_id, arguments):
        calls.append(tool_id)
        if tool_id == "file.write":
            return {"written": True, "path": "x.txt"}, True
        return {"path": "x.txt", "content": "hello"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-cache", goal="read x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "file.write", "type": "file.write"}],
        executor=executor, allow_write=True,
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    member = SwarmMember(id="a1", label="A1", role="reader", task="read",
                         tools=["file.read", "file.write"], writes=["x.txt"],
                         read_only=False, phase="work")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}

    read = {"tool": "file.read", "input": {"path": "x.txt"}}
    coordinator._member_tool(member, dict(read), {}, 1)
    coordinator._member_tool(member, dict(read), {}, 2)
    assert calls == ["file.read"]
    assert coordinator._cache_stats()["hits"] == 1
    assert any(fields.get("cached") for kind, fields in events
               if kind == "swarm_agent_tool")

    coordinator._member_tool(
        member, {"tool": "file.write", "input": {"path": "x.txt", "content": "new"}}, {}, 3)
    coordinator._member_tool(member, dict(read), {}, 4)
    assert calls == ["file.read", "file.write", "file.read"]


def test_a_file_write_keeps_unrelated_file_and_directory_caches():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((tool_id, arguments.get("path")))
        if tool_id == "file.write":
            return {"path": arguments.get("path"), "written": True}, True
        if tool_id == "file.list":
            return {"path": arguments.get("path"), "entries": []}, True
        return {"path": arguments.get("path"), "content": "content"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-scoped-cache", goal="edit b", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "file.write", "type": "file.write"},
               {"id": "file.list", "type": "file.list"}],
        executor=executor, allow_write=True,
        limits=SwarmLimits(max_agents=1, max_steps=8, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    member = SwarmMember(id="a1", label="A1", role="editor", task="edit",
                         tools=["file.read", "file.write", "file.list"],
                         writes=["*"], read_only=False, phase="work")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}

    def use(tool: str, step: int, **arguments):
        return coordinator._member_tool(
            member, {"tool": tool, "input": arguments}, {}, step)

    use("file.read", 1, path="a.txt")
    use("file.read", 2, path="a.txt")
    assert calls.count(("file.read", "a.txt")) == 1
    use("file.list", 3, path="one")
    use("file.list", 4, path="one")
    assert calls.count(("file.list", "one")) == 1
    use("file.list", 5, path="two")
    use("file.list", 6, path="two")
    assert calls.count(("file.list", "two")) == 1

    use("file.write", 7, path="one/b.txt", content="new")
    use("file.read", 8, path="a.txt")
    assert calls.count(("file.read", "a.txt")) == 1  # unrelated file stays cached
    use("file.list", 9, path="two")
    assert calls.count(("file.list", "two")) == 1  # unrelated directory stays cached
    use("file.list", 10, path="one")
    assert calls.count(("file.list", "one")) == 2  # ancestor directory refreshed

    use("file.read", 11, path="one/b.txt")
    use("file.read", 12, path="one/b.txt")
    assert calls.count(("file.read", "one/b.txt")) == 1
    use("file.write", 13, path="one/b.txt", content="newer")
    use("file.read", 14, path="one/b.txt")
    assert calls.count(("file.read", "one/b.txt")) == 2  # written file refreshed


def test_a_delete_without_exact_file_targets_clears_scoped_caches():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((tool_id, arguments.get("path")))
        if tool_id == "file.delete":
            return {"path": arguments.get("path"), "deleted": True}, True
        return {"path": arguments.get("path"), "content": "content"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-unknown-cache", goal="delete a", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "file.delete", "type": "file.delete"}],
        executor=executor, allow_write=True,
        limits=SwarmLimits(max_agents=1, max_steps=8, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    member = SwarmMember(id="a1", label="A1", role="editor", task="edit",
                         tools=["file.read", "file.delete"],
                         writes=["*"], read_only=False, phase="work")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}
    coordinator._member_tool(
        member, {"tool": "file.read", "input": {"path": "a.txt"}}, {}, 1)
    coordinator._member_tool(
        member, {"tool": "file.read", "input": {"path": "a.txt"}}, {}, 2)
    assert calls.count(("file.read", "a.txt")) == 1
    coordinator._member_tool(
        member, {"tool": "file.delete", "input": {"path": "a.txt"}}, {}, 3)
    coordinator._member_tool(
        member, {"tool": "file.read", "input": {"path": "a.txt"}}, {}, 4)
    # A delete can remove a directory tree; without an exact file list the
    # coordinator clears every scoped cache instead of trusting a path match.
    assert calls.count(("file.read", "a.txt")) == 2


def test_identical_concurrent_reads_run_once():
    calls = []
    entered = threading.Event()
    release = threading.Event()

    def executor(member, tool_id, arguments):
        calls.append(tool_id)
        entered.set()
        release.wait(2)
        return {"content": "hello"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-single-flight", goal="read", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    member = SwarmMember(id="a1", label="A1", role="reader", task="read",
                         tools=["file.read"], phase="work")
    errors = []

    def run():
        try:
            coordinator._member_tool(
                member, {"tool": "file.read", "input": {"path": "x.txt"}}, {}, 1)
        except Exception as failure:  # pragma: no cover - reported below
            errors.append(failure)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert entered.wait(1)
    release.set()
    for thread in threads:
        thread.join(2)
    assert not errors and all(not thread.is_alive() for thread in threads)
    assert calls == ["file.read"]


def test_leader_read_survey_runs_parallel_and_reaches_every_member():
    barrier = threading.Barrier(2, timeout=3)
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((member["id"], tool_id, arguments["path"]))
        if tool_id == "file.read":
            barrier.wait()
            return {"path": arguments["path"],
                    "content": f"CONTENT {arguments['path']}"}, True
        return {}, True

    gateway = ReadSurveyGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-survey", goal="read the files", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["reads"] == ["a.py", "b.py"]
    assert len(calls) == 2
    assert {(member, tool, path) for member, tool, path in calls} == {
        ("leader", "file.read", "a.py"), ("leader", "file.read", "b.py")}
    member_calls = [call for call in gateway.calls
                    if "You are one member" in call["messages"][0]["content"]]
    assert len(member_calls) == 2
    prompts = {call["messages"][0]["content"] for call in member_calls}
    reader = next(prompt for prompt in prompts if "You are Worker" in prompt)
    assert "CONTENT a.py" in reader and "CONTENT b.py" in reader
    blind = next(prompt for prompt in prompts if "You are Blind" in prompt)
    assert "CONTENT a.py" not in blind and "CONTENT b.py" not in blind


def test_batched_read_tools_run_in_parallel_and_keep_their_order():
    barrier = threading.Barrier(2, timeout=3)

    def executor(member, tool_id, arguments):
        barrier.wait()
        return {"path": arguments["path"], "content": arguments["path"]}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-parallel", goal="read", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    member = SwarmMember(id="a1", label="A1", role="reader", task="read",
                         tools=["file.read"], phase="work")
    final, results = coordinator._member_actions(member, "work", {"calls": [
        {"tool": "file.read", "input": {"path": "a.txt"}},
        {"tool": "file.read", "input": {"path": "b.txt"}},
    ]}, {}, 1)
    assert final is None
    assert len(results) == 2
    assert "a.txt" in results[0] and "b.txt" in results[1]


def test_member_system_prompt_is_stable_across_phases():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-stable", goal="understand x",
        model="fake", tools=[], limits=LIMITS,
    )
    member = SwarmMember(id="a1", label="A1", role="reader", task="read")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}

    first_system, first_user = coordinator._member_messages(member, "work", [])
    coordinator.round = 3
    member.plan = [{"text": "read x", "status": "active"}]
    coordinator._blackboard.write("a1", "finding.x", "value", note="note")
    second_system, second_user = coordinator._member_messages(member, "revise", [])

    assert first_system["content"] == second_system["content"]
    assert "Phase: work" in first_user["content"]
    assert "Phase: revise" in second_user["content"]
    assert "read x" in second_user["content"]


def test_prompt_cache_key_tracks_the_stable_system_prefix():
    gateway = SwarmGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-prefix", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    member = SwarmMember(id="a1", label="A1", role="reader", task="answer")
    base = [{"role": "system", "content": "stable instructions"},
            {"role": "user", "content": "one"}]
    coordinator._complete("fake", base, temperature=0, max_tokens=16, label="a1",
                          phase="work", member=member)
    coordinator._complete("fake", [base[0], {"role": "user", "content": "two"}],
                          temperature=0, max_tokens=16, label="a1", phase="work",
                          member=member)
    first, second = gateway.calls[-2], gateway.calls[-1]
    assert first["prompt_cache"] is True
    assert first["prompt_cache_key"] == second["prompt_cache_key"]
    coordinator._complete("fake", [{"role": "system", "content": "changed"},
                                    {"role": "user", "content": "one"}],
                          temperature=0, max_tokens=16, label="a1", phase="work",
                          member=member)
    assert gateway.calls[-1]["prompt_cache_key"] != first["prompt_cache_key"]


def test_complete_caller_supplied_agents_skip_the_leader_plan():
    def executor(member, tool_id, arguments):
        return {"content": "hello"}, True

    gateway = SwarmGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-fast-plan", goal="read x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
        criteria=["read the file"],
    )
    result = coordinator.run(
        agents=[{"id": "a1", "task": "read x", "tools": ["file.read"]}],
        strategy="map_reduce", rounds=0,
    )
    assert result["ok"] is True
    assert result["success_criteria"] == ["read the file"]
    assert not any("Plan a focused team" in call["messages"][0]["content"]
                   for call in gateway.calls)


def test_a_dropped_agent_cannot_leave_an_owned_todo():
    class TrimPlanGateway:
        def __init__(self):
            self.calls = []

        def chat(self, config):
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "agents": [
                    {"id": "a3", "label": "Third", "role": "r", "task": "third task",
                     "tools": []},
                ],
                "todos": [
                    {"id": "t1", "text": "First", "owner": "a1"},
                    {"id": "t2", "text": "Second", "owner": "a2"},
                    {"id": "t3", "text": "Third", "owner": "a3"},
                ],
            }), "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=TrimPlanGateway(), swarm_id="swarm-plan-trim", goal="g", model="fake",
        limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=20),
    )
    specs = coordinator._plan(
        [{"id": "a1", "task": "caller task one"},
         {"id": "a2", "task": "caller task two"}], "map_reduce", 0)

    assert [spec["id"] for spec in specs] == ["a1"]
    owners = {step["owner"] for step in coordinator._todos.snapshot()["steps"]}
    assert {owner for owner in owners if owner} == {"a1"}
    assert "" in owners  # the dropped owners were cleared, not kept


def test_a_malformed_tool_param_does_not_break_planning():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-bad-params", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read",
                "params": ["not a field", {"type": "string"}, {"key": "path"}]}],
        limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=20),
    )
    assert coordinator.tools[0]["params"] == [{"type": "string"}, {"key": "path"}]
    prompt = coordinator._leader_plan_prompt([], "auto", 0)
    rendered = "\n".join(message["content"] for message in prompt)
    assert "input keys: path" in rendered


def test_high_score_reviews_stop_without_a_leader_decision():
    gateway = SwarmGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-stop", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    coordinator._requested_rounds = 2
    coordinator._reviews = [{"round": 1, "reviewer": "a1", "target": "a2",
                             "score": 5, "issues": []}]
    assert coordinator._should_continue(1) is False
    assert gateway.calls == []
    assert any("deterministic" in warning for warning in coordinator.warnings)


def test_adaptive_effort_spends_reasoning_on_first_and_final_turns():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-effort", goal="answer", model="fake",
        tools=[], limits=LIMITS, effort="high",
    )
    assert coordinator._turn_effort("work", 1) == "high"
    assert coordinator._turn_effort("work", 2) == "low"
    assert coordinator._turn_effort("review", 1) == "low"
    coordinator.adaptive_effort = False
    assert coordinator._turn_effort("work", 2) == "high"
    coordinator.effort = ""
    assert coordinator._turn_effort("work", 2) is None


    assert snapshot_due("swarm_end", 0.0, now=1.0)
    assert snapshot_due("swarm_agent_end", 10.0, now=10.01)
    assert not snapshot_due("swarm_agent_step", 10.0, now=10.1)
    assert snapshot_due("swarm_agent_step", 10.0, now=10.3)


def test_synthesis_receives_the_callers_system_guidance():
    class FinalGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({"final": "member finding"}), "usage": {}}
            return super().chat(config)

    gateway = FinalGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-guidance", goal="answer", model="fake",
        system="Always answer in French.", tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    synthesis = [call for call in gateway.calls
                 if "Synthesise the members' work" in call["messages"][0]["content"]]
    assert synthesis
    assert "Always answer in French." in synthesis[0]["messages"][0]["content"]


def test_context_pool_grants_only_while_space_remains():
    pool = SwarmContextPool(capacity=100, per_agent=80)
    assert pool.grant("a", 70) == 70
    assert pool.grant("b", 70) == 30  # only the run-wide remainder is free
    assert pool.free() == 0
    assert pool.grant("a", 10) == 0  # the pool, not just the agent cap, is exhausted
    assert pool.grant("c", 10) == 0
    assert pool.release("a") == 70
    assert pool.free() == 70
    assert pool.snapshot()["agents"] == {"b": 30}
    assert pool.grant("b", 60) == 50  # b may grow to its per-agent ceiling
    assert pool.used() == 80 and pool.free() == 20


def test_context_grants_reject_non_finite_requests():
    pool = SwarmContextPool(capacity=100, per_agent=80)
    assert pool.grant("a", float("inf")) == 0
    assert pool.grant("a", float("nan")) == 0
    assert pool.free() == 100
    assert pool.used("a") == 0


def test_context_bank_ignores_a_non_finite_item_limit():
    bank = SwarmContextBank(max_chars=1_000, max_items=10)
    handle = bank.put("a", "tool", "result", "body", max_chars=float("inf"))
    assert handle and bank.get(handle)["text"] == "body"
    assert bank.snapshot()["chars"] == 4


def test_context_bank_evicts_to_stay_inside_its_capacity():
    bank = SwarmContextBank(max_chars=1_000, max_items=10)
    for index in range(20):
        bank.put("a", "tool", f"result {index}", "x" * 900, max_chars=5_000)
        assert bank.snapshot()["chars"] <= 1_000
    assert len(bank) <= 1
    handle = bank.put("a", "result", "small", "saved")
    assert bank.get(handle)["text"] == "saved"
    assert bank.handles(limit=1)[0]["handle"] == handle
    assert bank.search("saved")[0]["handle"] == handle


def test_agent_context_grants_are_capped_by_the_model_window():
    class WindowGateway(SwarmGateway):
        def context_window(self, model_id=None, force=False):
            return {"context_window": 8_000, "unit": "tokens", "found": True}

    limits = SwarmLimits(max_prompt_chars=10_000, max_context_chars=100_000,
                         max_agent_context_chars=50_000, max_context_item_chars=50_000)
    coordinator = SwarmCoordinator(
        gateway=WindowGateway(), swarm_id="swarm-window", goal="answer", model="fake",
        tools=[], limits=limits,
    )
    assert coordinator._context_window("fake") == 24_000
    assert coordinator._prompt_budget(None, "fake", 1_000) == 20_000  # room for output
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read", "context_chars": 20_000}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert coordinator._context_pool.used("a1") == 20_000
    assert coordinator._prompt_budget(member, "fake", 1_000) == 20_000  # window wins


def test_context_requests_are_refused_when_the_pool_is_disabled():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-off", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=1_000, max_context_chars=0,
                                     max_agent_context_chars=0),
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    coordinator._blackboard.write("a1", "finding.one", "short")
    answer = coordinator._member_context(
        member, {"action": "get", "key": "finding.one", "chars": 1_000})
    assert "disabled" in answer
    assert "Dynamic context is disabled" in coordinator._context_lines(member)


def test_a_member_reads_a_long_blackboard_value_through_the_pool():
    limits = SwarmLimits(max_prompt_chars=1_000, max_observation_chars=100,
                         max_memory_chars=50_000, max_context_chars=5_000,
                         max_agent_context_chars=5_000, max_context_item_chars=5_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-read", goal="understand x",
        model="fake", tools=[], limits=limits,
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read the file"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    value = "START " + "x" * 3_000 + " FINISH"
    coordinator._blackboard.write("a1", "finding.large", value)

    first = coordinator._member_context(
        member, {"action": "get", "key": "finding.large", "chars": 2_000})
    assert "START" in first and "FINISH" not in first
    assert "characters remain" in first and "offset 2000" in first
    assert coordinator._context_pool.used("a1") == 2_000

    tail = coordinator._member_context(
        member, {"action": "get", "key": "finding.large", "chars": 2_000, "offset": 2_000})
    assert "FINISH" in tail
    assert member.context_granted == len(value)  # only the remaining slice was reserved


def test_a_context_request_is_denied_with_an_actionable_report():
    limits = SwarmLimits(max_prompt_chars=1_000, max_context_chars=1_000,
                         max_agent_context_chars=1_000, max_context_item_chars=1_000,
                         max_memory_chars=10_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-deny", goal="answer", model="fake",
        tools=[], limits=limits,
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    coordinator._blackboard.write("a1", "finding.large", "y" * 4_000)

    granted = coordinator._member_context(
        member, {"action": "get", "key": "finding.large", "chars": 1_000})
    assert "granted 1,000" in granted
    denied = coordinator._member_context(
        member, {"action": "get", "key": "finding.large", "chars": 1_000})
    assert "not granted" in denied
    assert "1,000/1,000" in denied
    assert "release" in denied.lower()


def test_a_long_tool_result_becomes_a_shared_handle():
    limits = SwarmLimits(max_prompt_chars=1_000, max_observation_chars=200,
                         max_context_chars=20_000, max_agent_context_chars=20_000,
                         max_context_item_chars=8_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-handle", goal="read", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "A" * 4_000 + "TAIL"}, True),
        limits=limits,
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read the file"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]

    observation = coordinator._member_tool(member, {"tool": "file.read", "input": {}}, {}, 1)
    assert "shortened" in observation
    handles = CONTEXT_HANDLE.findall(observation)
    assert handles
    stored = coordinator._context_bank.get(handles[0])
    assert stored is not None and "TAIL" in stored["text"]

    expanded = coordinator._member_context(
        member, {"action": "get", "handle": handles[0], "chars": 5_000})
    assert "TAIL" in expanded and "end of this context" in expanded


def test_a_member_can_read_a_peers_full_result():
    limits = SwarmLimits(max_prompt_chars=1_000, max_context_chars=20_000,
                         max_agent_context_chars=20_000, max_context_item_chars=8_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-peer", goal="answer", model="fake",
        tools=[], limits=limits,
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "first"}, {"id": "a2", "task": "second"}])
    coordinator._build_members(specs)
    first, second = coordinator._members
    first.output = "PEER-START " + "z" * 4_000 + " PEER-END"
    first.result_handle = coordinator._context_bank.put(
        first.id, "result", "first result", first.output)

    text = coordinator._member_context(
        second, {"action": "get", "peer": "a1", "chars": 1_500})
    assert "PEER-START" in text and "PEER-END" not in text
    assert first.result_handle in text  # the label names the full-text handle

    text = coordinator._member_context(
        second, {"action": "get", "peer": "a1", "chars": 1_500, "offset": 4_000})
    assert "PEER-END" in text


def test_context_find_ranks_blackboard_and_peer_results():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-find", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=1_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "first"}, {"id": "a2", "task": "second"}])
    coordinator._build_members(specs)
    first, second = coordinator._members
    coordinator._blackboard.write("a1", "finding.retry", "the retry helper lives in backoff.py")
    first.output = "I traced the timeout to the retry helper in backoff.py."

    found = coordinator._member_context(
        second, {"action": "find", "query": "retry helper"})
    assert "finding.retry" in found and "peer a1" in found
    assert "context get" in found

    empty = coordinator._member_context(
        second, {"action": "find", "query": "nothing-matches-this"})
    assert "No shared context matches" in empty


def test_priority_ignores_non_finite_numbers():
    from mariana.agents.mission import SwarmTodos

    todos = SwarmTodos(limit=8)
    steps = todos.replace([
        {"text": "non-finite", "priority": float("inf")},
        {"text": "nan", "priority": float("nan")},
        {"text": "normal", "priority": 7},
    ])
    priorities = {step["text"]: step["priority"] for step in steps}
    assert priorities == {"non-finite": 5, "nan": 5, "normal": 7}


def test_compaction_keeps_a_retrievable_ledger():
    limits = SwarmLimits(max_prompt_chars=1_500, max_context_chars=30_000,
                         max_agent_context_chars=30_000, max_context_item_chars=10_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-compact", goal="answer", model="fake",
        tools=[], limits=limits,
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    messages = [{"role": "system", "content": "system prompt"},
                {"role": "user", "content": "do the long task"}]
    for index in range(8):
        messages.append({"role": "assistant",
                         "content": json.dumps({"tool": "file.read",
                                                "input": {"path": f"file-{index}.py"}})})
        messages.append({"role": "user",
                         "content": f"result {index} " + "z" * 400 + " ctx-abcdef12"})

    coordinator._compact_messages(messages, member, max_tokens=500)
    assert messages[0]["content"] == "system prompt"
    assert messages[1]["content"] == "do the long task"
    assert messages[2]["content"].startswith(COMPACTED_PREFIX)
    assert "Continue the current task" in messages[2]["content"]
    assert len(messages) < 18

    ledger = messages[2]["content"]
    handles = CONTEXT_HANDLE.findall(ledger)
    assert handles
    history = [coordinator._context_bank.get(handle) for handle in handles]
    history = [item for item in history if item and item["kind"] == "history"]
    assert history and "result 0" in history[0]["text"]


def test_a_context_grant_is_released_when_the_phase_finishes():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-release", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=1_000,
                                     max_context_chars=12_000,
                                     max_agent_context_chars=12_000,
                                     max_context_item_chars=8_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read", "context_chars": 5_000}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert coordinator._context_pool.used("a1") == 5_000

    coordinator._finish_member(member, "findings", "work", True)
    assert coordinator._context_pool.used("a1") == 0
    assert member.context_granted == 0
    assert member.result_handle
    assert coordinator._context_bank.get(member.result_handle)["text"] == "findings"


def test_planned_context_is_renewed_for_a_later_phase():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-renew", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=1_000,
                                     max_context_chars=12_000,
                                     max_agent_context_chars=12_000,
                                     max_context_item_chars=8_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "read", "context_chars": 5_000}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert coordinator._context_pool.used("a1") == 5_000

    coordinator._finish_member(member, "first findings", "work", True)
    assert coordinator._context_pool.used("a1") == 0

    coordinator._renew_context(member, "revise")
    assert coordinator._context_pool.used("a1") == 5_000
    assert member.context_granted == 5_000


def test_context_protocol_is_wired_into_member_actions():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-action", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=1_000),
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]

    operations = coordinator._normalise_actions({"context": {"action": "status"}}, "work")
    assert [operation["op"] for operation in operations] == ["context"]
    final, results = coordinator._member_actions(
        member, "work", {"context": {"action": "status"}}, {}, 1)
    assert final is None
    assert "granted_chars" in results[0]


def test_a_member_requests_context_mid_run_and_uses_it():
    class ContextGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "read the big finding"}],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                return {"reply": json.dumps({"final": "merged with long context"}),
                        "usage": {}}
            if "You are one member of the swarm" in system:
                if "Context from blackboard finding.big" in user:
                    return {"reply": json.dumps({"final": "used the long context"}),
                            "usage": {}}
                return {"reply": json.dumps({
                    "context": {"action": "get", "key": "finding.big", "chars": 2_000}
                }), "usage": {}}
            return super().chat(config)

    events = []
    limits = SwarmLimits(max_agents=1, max_steps=3, max_rounds=0, max_seconds=20,
                         max_messages=20, max_message_chars=200, max_memory_entries=10,
                         max_memory_chars=50_000, max_prompt_chars=2_000,
                         max_observation_chars=100, max_context_chars=20_000,
                         max_agent_context_chars=20_000, max_context_item_chars=10_000)
    coordinator = SwarmCoordinator(
        gateway=ContextGateway(), swarm_id="swarm-context-run", goal="read the finding",
        model="fake", tools=[], limits=limits,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    coordinator._blackboard.write("leader", "finding.big", "START " + "x" * 4_000 + " TAIL")
    result = coordinator.run(agents=[{"id": "a1", "task": "read the big finding"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["agents"][0]["output"] == "used the long context"
    granted = [fields for kind, fields in events
               if kind == "swarm_context" and fields.get("action") == "get"]
    assert granted and granted[0]["granted"] == 2_000
    assert granted[0]["total"] > 2_000


def test_a_step_budget_end_asks_for_a_final_answer_without_tools():
    class ToolLoopGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.wrap_calls = 0

        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "read the file"}],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                return {"reply": json.dumps({"final": "merged answer"}), "usage": {}}
            if "You are one member of the swarm" in system:
                if "Tool budget reached" in user:
                    self.wrap_calls += 1
                    return {"reply": json.dumps({"final": "answer from collected results"}),
                            "usage": {}}
                return {"reply": json.dumps({
                    "tool": "file.read", "input": {"path": "x.txt"}}), "usage": {}}
            return super().chat(config)

    gateway = ToolLoopGateway()
    limits = SwarmLimits(max_agents=1, max_steps=3, max_rounds=0, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20)
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-wrap", goal="read the file", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "FILE DATA"}, True),
        limits=limits,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "read the file"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert gateway.wrap_calls == 1
    assert result["agents"][0]["status"] == "done"
    assert result["agents"][0]["output"] == "answer from collected results"
    assert any("tool budget" in warning.lower() for warning in result["warnings"])


def test_a_working_member_gets_one_bounded_step_extension():
    class ResearchGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_calls = 0
            self.wrap_calls = 0

        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": "a1", "task": "research the topic"}],
                }), "usage": {}}
            if "Synthesise the members' work" in system:
                return {"reply": json.dumps({"final": "merged answer"}), "usage": {}}
            if "You are one member of the swarm" in system:
                if "Tool budget reached" in user:
                    self.wrap_calls += 1
                    return {"reply": json.dumps({"final": "wrapped too early"}), "usage": {}}
                self.member_calls += 1
                if self.member_calls >= 4:
                    return {"reply": json.dumps({"final": "finished after research"}),
                            "usage": {}}
                return {"reply": json.dumps({
                    "tool": "file.read", "input": {"path": "notes.md"}}), "usage": {}}
            return super().chat(config)

    gateway = ResearchGateway()
    limits = SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20)
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-extend", goal="research the topic", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "MORE DATA"}, True),
        limits=limits,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "research the topic"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert gateway.member_calls == 4 and gateway.wrap_calls == 0
    assert result["agents"][0]["output"] == "finished after research"
    assert result["agents"][0]["steps"] == 4
    assert any("raised to 4 rounds" in warning for warning in result["warnings"])


def test_the_leader_reads_files_written_by_the_swarm():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((member["id"], tool_id, arguments["path"]))
        return {"path": arguments["path"], "content": "TOP 3 CONTENT"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-files", goal="rank the news", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=LIMITS,
    )
    coordinator.changed_files = ["blackboard/final-top3.md"]
    text = coordinator._leader_file_sections()
    assert "TOP 3 CONTENT" in text and "blackboard/final-top3.md" in text
    assert calls == [("leader", "file.read", "blackboard/final-top3.md")]


def test_the_run_result_and_snapshot_report_context_usage():
    limits = SwarmLimits(max_agents=2, max_steps=4, max_rounds=0, max_seconds=20,
                         max_messages=40, max_message_chars=200, max_memory_entries=20,
                         max_context_chars=40_000, max_agent_context_chars=20_000,
                         max_context_item_chars=10_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-report", goal="understand x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "hello"}, True),
        limits=limits,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "read the file"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert result["context"]["capacity"] == 40_000
    assert result["context"]["per_agent"] == 20_000
    assert result["context_items"] >= 1
    snapshot = coordinator.snapshot()
    assert snapshot["context"]["capacity"] == 40_000
    assert snapshot["context_items"] >= 1


def test_peer_digest_cache_follows_replaced_outputs():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-peer-cache", goal="fix the bug",
        model="fake", tools=[], limits=SwarmLimits(max_prompt_chars=1_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "trace the retry backoff"},
        {"id": "a2", "task": "check docs"},
    ])
    coordinator._build_members(specs)
    viewer, other = coordinator._members
    other.output = "retry helper lives in backoff.py"
    first = coordinator._peer_digest(viewer, limit=2, chars=80)
    assert "backoff.py" in first
    assert coordinator._peer_digest(viewer, limit=2, chars=80) == first

    other.output = "retry helper moved to timeout.py"
    second = coordinator._peer_digest(viewer, limit=2, chars=80)
    assert "timeout.py" in second and "backoff.py" not in second


def test_evidence_lines_cache_refreshes_after_new_anchors():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-evidence-cache", goal="answer",
        model="fake", tools=[], limits=LIMITS,
    )
    assert coordinator._evidence_lines() == ""
    coordinator._remember_evidence(anchors=["path:src/a.py"])
    first = coordinator._evidence_lines()
    assert "src/a.py" in first
    assert coordinator._evidence_lines() == first
    coordinator._remember_evidence(anchors=["path:src/b.py"])
    second = coordinator._evidence_lines()
    assert "src/a.py" in second and "src/b.py" in second


def test_peer_digest_ranks_results_against_the_members_task():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-peer-rank", goal="fix the bug",
        model="fake", tools=[], limits=SwarmLimits(max_prompt_chars=1_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "trace the retry helper"},
        {"id": "a2", "task": "check styling"},
        {"id": "a3", "task": "check the retry backoff"},
        {"id": "a4", "task": "check docs"},
        {"id": "a5", "task": "check tests"},
    ])
    coordinator._build_members(specs)
    viewer = coordinator._members[0]
    coordinator._members[1].output = "CSS variables look consistent."
    retry = coordinator._members[2]
    retry.output = "Retry helper lives in backoff.py and retries forever."
    coordinator._members[3].output = "README describes setup."
    coordinator._members[4].output = "Suite covers parser."

    digest = coordinator._peer_digest(viewer, limit=2, chars=60)
    lines = digest.splitlines()
    assert len(lines) == 2
    assert "a3" in lines[0] and "retry" in lines[0].lower()

    coordinator._members[4].output = retry.output
    deduped = coordinator._peer_digest(viewer, limit=4, chars=80)
    assert deduped.count("Retry helper lives") == 1


def test_a_member_recovers_from_an_empty_final():
    class EmptyFinalGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.empty = False

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                if not self.empty:
                    self.empty = True
                    return {"reply": '{"final": ""}', "usage": {}}
                return {"reply": '{"final": "recovered findings"}', "usage": {}}
            return super().chat(config)

    events = []
    coordinator = SwarmCoordinator(
        gateway=EmptyFinalGateway(), swarm_id="swarm-empty-final", goal="answer",
        model="fake", tools=[], limits=LIMITS,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["agents"][0]["output"] == "recovered findings"
    assert any(kind == "swarm_agent_status" and "empty final" in fields.get("message", "")
               for kind, fields in events)


def test_a_member_recovers_from_an_empty_reply():
    class EmptyReplyGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.empty = False

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                self.calls.append(copy.deepcopy(config))
                if not self.empty:
                    self.empty = True
                    return {"reply": "", "usage": {}}
                return {"reply": '{"final": "recovered findings"}', "usage": {}}
            return super().chat(config)

    gateway = EmptyReplyGateway()
    events = []
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-empty-reply", goal="answer",
        model="fake", tools=[], limits=LIMITS,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["agents"][0]["output"] == "recovered findings"
    assert any(kind == "swarm_agent_status" and "empty reply" in fields.get("message", "")
               for kind, fields in events)
    # The correction turn must not send an empty assistant message: strict
    # backends reject it, which would turn one bad reply into a failed run.
    assert gateway.calls
    for call in gateway.calls:
        assert all(message["content"] for message in call["messages"]
                   if message["role"] == "assistant")


def test_a_retried_swarm_turn_keeps_native_tools():
    class RetryGateway:
        def __init__(self):
            self.calls = []

        def chat(self, config):
            self.calls.append(copy.deepcopy(config))
            if len(self.calls) == 1:
                return {"reply": "", "finish_reason": "length",
                        "usage": {"completion_tokens": 1}}
            return {"reply": '{"final": "ok"}', "usage": {}}

    gateway = RetryGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-tools-retry", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        limits=SwarmLimits(max_seconds=20),
    )
    reply, _usage = coordinator._complete(
        "fake", [{"role": "user", "content": "read x"}], temperature=0.2,
        max_tokens=100, label="a1", phase="work", with_tools=True,
    )
    assert reply == '{"final": "ok"}'
    assert len(gateway.calls) == 2
    assert gateway.calls[0]["tools"] == gateway.calls[1]["tools"]
    assert [tool["id"] for tool in gateway.calls[1]["tools"]] == ["file.read"]


def test_a_context_offset_past_the_end_is_reported_without_charging_the_pool():
    limits = SwarmLimits(max_prompt_chars=1_000, max_context_chars=5_000,
                         max_agent_context_chars=5_000, max_context_item_chars=1_000,
                         max_memory_chars=10_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-offset", goal="answer", model="fake",
        tools=[], limits=limits,
    )
    specs = coordinator._normalise_agents([{"id": "a1", "task": "read"}])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    coordinator._blackboard.write("a1", "finding.short", "abcdef")

    answer = coordinator._member_context(
        member, {"action": "get", "key": "finding.short", "offset": 999})
    assert "past the end" in answer and "6 characters" in answer
    assert coordinator._context_pool.used("a1") == 0


def test_review_prompt_shows_the_target_output_once():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-review-once", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=2_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "first"},
        {"id": "a2", "task": "second"},
        {"id": "a3", "task": "third"},
    ])
    coordinator._build_members(specs)
    target, reviewer = coordinator._members[0], coordinator._members[1]
    target.output = "UNIQUE TARGET OUTPUT"

    messages = coordinator._review_messages(
        reviewer, target, {"focus": "accuracy"}, 1)
    combined = "\n".join(str(item["content"]) for item in messages)
    assert combined.count("UNIQUE TARGET OUTPUT") == 1


def test_a_review_keeps_the_members_work_summary():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-review-summary", goal="answer",
        model="fake", tools=[], limits=SwarmLimits(max_prompt_chars=2_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "first"},
        {"id": "a2", "task": "second"},
    ])
    coordinator._build_members(specs)
    first, second = coordinator._members
    first.output = "the first result"
    second.output = "the second result"
    second.summary = "second work summary"

    coordinator._finish_member(second, "review text", "review", True)
    assert second.summary == "second work summary"

    coordinator._run_member_review_only(second, first, {"focus": "accuracy"}, 1)
    assert second.summary == "second work summary"


def test_pipeline_prompt_does_not_repeat_a_previous_stage():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-pipeline-once", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_prompt_chars=2_000),
    )
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "first stage"},
        {"id": "a2", "task": "second stage"},
    ])
    coordinator._build_members(specs)
    coordinator.strategy = "pipeline"
    first, second = coordinator._members
    first.output = "STAGE-ONE-OUTPUT"

    system, user = coordinator._member_messages(second, "work", [])
    assert "STAGE-ONE-OUTPUT" in user["content"]
    assert "STAGE-ONE-OUTPUT" not in system["content"]


def test_run_starts_a_fresh_time_budget_and_accepts_string_usage():
    class FinalGateway:
        def chat(self, config):
            return {"reply": '{"final": "ok"}',
                    "usage": {"prompt_tokens": "2", "completion_tokens": 1.0}}

    coordinator = SwarmCoordinator(
        gateway=FinalGateway(), swarm_id="swarm-deadline", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0,
                                     max_seconds=20, max_reviews=0),
        dry_run=True,
    )
    coordinator.deadline = time.monotonic() - 60  # created long before start
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True
    assert result["agents"][0]["output"] == "ok"
    assert result["agents"][0]["usage"]["prompt_tokens"] == 2


def test_swarm_tools_keep_grant_config_for_native_schemas():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-tool-config", goal="answer", model="fake",
        tools=[{"id": "fetch", "type": "http.fetch",
                "config": {"url": "https://example.com"}}],
        limits=SwarmLimits(max_agents=1, max_steps=1, max_rounds=0),
    )
    assert coordinator.tools[0]["config"] == {"url": "https://example.com"}


def test_native_tools_never_exceed_the_member_grant():
    class CaptureGateway:
        def __init__(self):
            self.calls = []

        def chat(self, config):
            self.calls.append(config)
            return {"reply": '{"final": "ok"}', "usage": {}}

    gateway = CaptureGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-tools", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "file.write", "type": "file.write"}],
        allow_write=True, limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer",
                         tools=["file.read"])
    messages = [{"role": "user", "content": "go"}]

    coordinator._complete("fake", messages, temperature=0, max_tokens=10, label="a1",
                          phase="work", member=member, with_tools=True)
    assert [tool["id"] for tool in gateway.calls[-1]["tools"]] == ["file.read"]

    member.tools = ["file.read", "file.write"]
    coordinator._complete("fake", messages, temperature=0, max_tokens=10, label="a1",
                          phase="review", member=member, with_tools=True)
    assert [tool["id"] for tool in gateway.calls[-1]["tools"]] == ["file.read"]

    member.tools = []
    coordinator._complete("fake", messages, temperature=0, max_tokens=10, label="a1",
                          phase="work", member=member, with_tools=True)
    assert "tools" not in gateway.calls[-1]


def test_a_large_streamed_burst_keeps_every_character():
    class BurstGateway:
        def stream(self, config, cancel):
            yield {"type": "delta", "text": "x" * 10_000}
            yield {"type": "done", "reply": '{"final": "ok"}', "usage": {}}

    events = []
    coordinator = SwarmCoordinator(
        gateway=BurstGateway(), swarm_id="swarm-burst", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1, max_steps=1, max_rounds=0),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer")
    coordinator._complete("fake", [{"role": "user", "content": "go"}],
                          temperature=0, max_tokens=20, label="a1", phase="work",
                          member=member)
    streamed = "".join(fields.get("text", "") for kind, fields in events
                       if kind == "swarm_agent_delta")
    assert streamed == "x" * 10_000


def test_absolute_or_escaping_write_scopes_are_rejected():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-scope", goal="answer", model="fake",
        allow_write=True, limits=SwarmLimits(max_agents=2),
    )
    assert coordinator._clean_scope("/etc/passwd") == ""
    assert coordinator._clean_scope("C:\\secret") == ""
    assert coordinator._clean_scope("src/../secret") == ""
    assert coordinator._clean_scope("./src/app.py") == "src/app.py"
    assert coordinator._clean_scope("*") == "*"
    specs = coordinator._normalise_agents([
        {"id": "a1", "task": "write a file", "writes": ["/etc/passwd"]},
    ])
    assert specs[0]["writes"] == []
    assert any("outside the workspace" in warning for warning in coordinator.warnings)


def test_compaction_keeps_earlier_context_handles():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-compact", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1, max_prompt_chars=600,
                           max_context_chars=20_000, max_agent_context_chars=5_000),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer")
    messages = [{"role": "system", "content": "system prompt"},
                {"role": "user", "content": "task"}]
    for _ in range(10):
        messages += [{"role": "assistant", "content": "a" * 120},
                     {"role": "user", "content": "u" * 120}]
    coordinator._compact_messages(messages, member, max_tokens=500)
    ledger = next(item for item in messages
                  if str(item["content"]).startswith(COMPACTED_PREFIX))
    first_handles = CONTEXT_HANDLE.findall(ledger["content"])
    assert first_handles

    for _ in range(10):
        messages += [{"role": "assistant", "content": "b" * 120},
                     {"role": "user", "content": "v" * 120}]
    coordinator._compact_messages(messages, member, max_tokens=500)
    ledger = next(item for item in messages
                  if str(item["content"]).startswith(COMPACTED_PREFIX))
    assert set(first_handles) <= set(CONTEXT_HANDLE.findall(ledger["content"]))


def test_repeated_empty_replies_recover_through_the_wrap_up():
    class EmptyGateway:
        def chat(self, config):
            if "Tool budget reached" in str(config["messages"][-1].get("content") or ""):
                return {"reply": '{"final": "recovered"}', "usage": {}}
            return {"reply": "", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=EmptyGateway(), swarm_id="swarm-empty-reply", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1, max_steps=3, max_rounds=0,
                                     max_seconds=20, max_reviews=0),
        dry_run=True,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)

    assert result["ok"] is True
    assert result["agents"][0]["status"] == "done"
    assert result["agents"][0]["output"] == "recovered"
    assert any("repeated empty replies" in warning for warning in result["warnings"])


def test_empty_replies_never_become_fake_findings():
    class AlwaysEmpty:
        def chat(self, config):
            return {"reply": "", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=AlwaysEmpty(), swarm_id="swarm-empty-fallback", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0,
                                     max_seconds=20, max_reviews=0),
        dry_run=True,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    agent = result["agents"][0]

    assert result["ok"] is False
    assert agent["status"] == "failed"
    assert "Your reply was empty" not in (agent["output"] or "")
    assert "Your final answer was empty" not in (agent["output"] or "")
    assert "No final answer" in (agent["output"] or "")


def test_member_ids_cannot_shadow_channel_participants():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-reserved", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=6),
    )
    specs = coordinator._normalise_agents([
        {"id": "leader", "task": "one"},
        {"id": "all", "task": "two"},
        {"id": "operator", "task": "three"},
    ])
    ids = [spec["id"] for spec in specs]
    assert len(ids) == 3 and len(set(ids)) == 3
    assert not set(ids) & RESERVED_MEMBER_IDS
    assert sum("reserved" in warning for warning in coordinator.warnings) == 3


def test_a_context_read_without_an_action_defaults_to_get():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-context-default", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer")
    handle = coordinator._context_bank.put(member.id, "tool", "stored result", "hello world")
    reply = coordinator._member_context(member, {"op": "context", "handle": handle})
    assert "hello world" in reply
    assert "not supported" not in reply


def test_malformed_tool_parameters_do_not_break_the_prompt():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-tool-params", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read",
                "params": ["not-a-field", {"key": "path"}]}],
        limits=SwarmLimits(max_agents=1),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer",
                         tools=["file.read"])
    assert "Input keys: path (required)" in coordinator._tool_lines(member)
    specs = coordinator._normalise_agents([
        {"id": "a2", "task": "read", "tools": [{"id": "file.read"}]},
    ])
    assert specs[0]["tools"] == ["file.read"]


def test_a_revision_prompt_includes_the_previous_answer():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-revise-prompt", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer",
                         output="OLD ANSWER", version=2)
    feedback = [{"reviewer": "a2", "score": 3, "issues": ["missing proof"],
                 "suggestions": ["cite the source"]}]
    _system, user = coordinator._member_messages(member, "revise", feedback)
    assert "OLD ANSWER" in user["content"]
    assert "missing proof" in user["content"]


def test_an_edit_that_changes_a_file_is_recorded_as_changed():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-changed-files", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1),
    )
    coordinator._observe_changes({"path": "index.html", "changed": True, "replacements": 2})
    coordinator._observe_changes({"path": "same.html", "changed": False, "replacements": 0})
    coordinator._observe_changes({"path": "old.html", "deleted": True})
    assert coordinator.changed_files == ["index.html", "old.html"]


def test_a_parallel_plan_gives_dependents_their_prerequisite_output():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-dependent-prior", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    first = SwarmMember(id="a1", label="A1", role="reader", task="collect",
                        output="PRIOR RESULT", status="done")
    dependent = SwarmMember(id="a2", label="A2", role="checker", task="check",
                            depends_on=["a1"])
    independent = SwarmMember(id="a3", label="A3", role="reader", task="other")
    coordinator._members = [first, dependent, independent]
    coordinator._by_id = {member.id: member for member in coordinator._members}
    coordinator.strategy = "map_reduce"

    _system, user = coordinator._member_messages(dependent, "work", [])
    assert "Previous stages to build on" in user["content"]
    assert "PRIOR RESULT" in user["content"]

    _system, user = coordinator._member_messages(independent, "work", [])
    assert "Previous stages to build on" not in user["content"]


def test_a_finish_after_cancellation_does_not_rewrite_the_member():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-late-finish", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer",
                         status="cancelled")
    coordinator.status = "cancelled"
    coordinator._finish_member(member, "late output", "work", True)
    assert member.status == "cancelled" and member.output == ""
    with pytest.raises(SwarmCancelled):
        coordinator._check_cancel()


def test_a_json_object_without_a_usable_action_gets_a_correction():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-empty-action", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer")
    final, results = coordinator._member_actions(member, "work", {"unexpected": 1}, {}, 1)
    assert final is None
    assert results and "no usable action" in results[0]


def test_a_truncated_reply_is_reported_in_warnings():
    class TruncatedGateway:
        def chat(self, config):
            return {"reply": '{"final": "partial"}', "finish_reason": "length",
                    "usage": {"completion_tokens": 20}}

    coordinator = SwarmCoordinator(
        gateway=TruncatedGateway(), swarm_id="swarm-truncated", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    reply, usage = coordinator._complete(
        "fake", [{"role": "user", "content": "go"}], temperature=0,
        max_tokens=20, label="leader", phase="work")

    assert reply == '{"final": "partial"}'
    assert usage["completion_tokens"] == 40  # both attempts are counted
    assert any("output limit" in warning for warning in coordinator.warnings)


def test_a_truncated_reply_survives_an_empty_retry():
    class EmptyRetry:
        def __init__(self):
            self.calls = 0

        def chat(self, config):
            self.calls += 1
            if self.calls == 1:
                return {"reply": "partial answer", "finish_reason": "length",
                        "usage": {"completion_tokens": 20}}
            return {"reply": "", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=EmptyRetry(), swarm_id="swarm-partial-retry", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    reply, usage = coordinator._complete(
        "fake", [{"role": "user", "content": "go"}], temperature=0,
        max_tokens=20, label="a1", phase="work", empty_ok=True)

    assert reply == "partial answer"
    assert usage["completion_tokens"] == 20
    assert any("partial reply" in warning for warning in coordinator.warnings)


def test_swarm_limits_allow_a_free_hand_with_a_safety_ceiling():
    assert SwarmLimits().max_agents == 16
    assert SwarmLimits.from_mapping({"max_agents": 64}).max_agents == 64
    assert SwarmLimits.from_mapping({"max_agents": 999}).max_agents == 64
    limits = SwarmLimits.from_mapping({"max_model_concurrency": 4,
                                       "max_tool_concurrency": 8})
    assert limits.max_model_concurrency == 4 and limits.max_tool_concurrency == 8
    direct = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-cap", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=999, max_model_concurrency=999,
                                     max_tool_concurrency=999))
    assert direct.limits.max_agents == 64
    assert direct.limits.max_model_concurrency == 64
    assert direct.limits.max_tool_concurrency == 128


def test_a_large_team_runs_in_one_parallel_wave():
    class ManyAgentGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [{"id": f"agent-{index}",
                                "task": f"inspect area {index}"} for index in range(12)],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "verified finding"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=ManyAgentGateway(), swarm_id="swarm-many", goal="audit everything",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=16, max_steps=2, max_rounds=0, max_seconds=20),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)
    assert result["ok"] is True, result.get("error")
    assert len(result["agents"]) == 12
    assert all(agent["status"] == "done" for agent in result["agents"])


def test_model_concurrency_is_capped_across_agents():
    class SlowGateway:
        def __init__(self):
            self.active = 0
            self.peak = 0
            self.lock = threading.Lock()

        def stream(self, config, cancel):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                time.sleep(0.03)
                yield {"type": "done", "reply": "done", "usage": {}}
            finally:
                with self.lock:
                    self.active -= 1

    gateway = SlowGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-slots", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=4, max_model_concurrency=2,
                                     max_seconds=10),
    )

    def call(_index):
        return coordinator._complete(
            "fake", [{"role": "user", "content": "go"}], temperature=0,
            max_tokens=16, label="a", phase="work")

    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(call, range(4)))
    assert all(reply == "done" for reply, _usage in replies)
    assert 1 < gateway.peak <= 2


def test_large_teams_are_condensed_into_group_summaries_before_synthesis():
    class GroupGateway:
        def __init__(self):
            self.calls = []

        def chat(self, config):
            system = config["messages"][0]["content"]
            self.calls.append("\n".join(
                str(message.get("content") or "") for message in config["messages"]))
            if "condense one group" in system.lower():
                return {"reply": json.dumps({"summary": "group digest"}), "usage": {}}
            if "Synthesise the members' work" in system:
                return {"reply": json.dumps({"final": "merged group result"}), "usage": {}}
            return {"reply": json.dumps({"final": "member result"}), "usage": {}}

    gateway = GroupGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-groups", goal="audit everything", model="fake",
        tools=[], limits=SwarmLimits(max_agents=20, max_model_concurrency=4,
                                     max_seconds=20),
    )
    coordinator._members = [
        SwarmMember(id=f"a{index}", label=f"Agent {index}", role="researcher",
                    task=f"area {index}", output=f"finding {index}")
        for index in range(20)
    ]
    result = coordinator._synthesize()
    assert result["final"] == "merged group result"
    assert sum("condense one group" in system.lower() for system in gateway.calls) == 3
    final_call = next(system for system in gateway.calls if "Synthesise" in system)
    assert "condensed into 3 group summaries" in final_call


def test_reasoning_chunks_emit_one_status_not_a_flood():
    class ReasoningGateway:
        def stream(self, config, cancel):
            for _ in range(20):
                yield {"type": "reasoning", "text": "thinking"}
            yield {"type": "done", "reply": '{"final": "ok"}', "usage": {}}

    events = []
    coordinator = SwarmCoordinator(
        gateway=ReasoningGateway(), swarm_id="swarm-reasoning", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer")
    coordinator._complete("fake", [{"role": "user", "content": "go"}],
                          temperature=0, max_tokens=20, label="a1", phase="work",
                          member=member)
    reasoning = [fields for kind, fields in events
                 if kind == "swarm_agent_status" and "reasoning" in fields.get("message", "")]
    assert len(reasoning) == 1
    chunks = [fields for kind, fields in events if kind == "swarm_agent_reasoning"]
    assert 1 <= len(chunks) <= 2
    assert "thinking" in "".join(str(fields.get("text") or "") for fields in chunks)


def test_member_observation_keeps_the_newest_evidence_under_pressure():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-craft", goal="find the bug",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=1, max_observation_chars=300,
                           max_prompt_chars=2_000),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="find the bug")
    results = [
        f"old result {index}: " + "x" * 500 + "\nOlder filler"
        for index in range(5)
    ]
    results.append("file.read returned:\n" + json.dumps({
        "path": "src/models/foo.cpp", "start_line": 40, "end_line": 42,
        "content": "NEWEST-MARKER: unchecked index\n" + "y" * 900,
        "error": "undefined value",
    }))
    rendered = coordinator._member_observation(member, "work", results, iteration=3, limit=4)
    assert "NEWEST-MARKER" in rendered
    assert "src/models/foo.cpp" in rendered
    assert len(rendered) <= 1_200
    assert coordinator._cache_stats()["compacted_raw_chars"] > 0


def test_compaction_ledger_keeps_tools_and_anchors():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-craft-ledger", goal="answer",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=1, max_prompt_chars=1_200,
                           max_context_chars=30_000, max_agent_context_chars=10_000),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer")
    messages = [{"role": "system", "content": "system"},
                {"role": "user", "content": "task"}]
    for index in range(10):
        messages += [
            {"role": "assistant", "content": json.dumps({
                "tool": "file.read", "input": {"path": f"src/file-{index}.cpp"}})},
            {"role": "user", "content": (
                f"src/file-{index}.cpp:12 returned: error: undefined value\n"
                + "z" * 300)},
        ]
    coordinator._compact_messages(messages, member, max_tokens=500)
    ledger = next(item["content"] for item in messages
                  if str(item["content"]).startswith(COMPACTED_PREFIX))
    assert "Tools: file.read" in ledger
    assert "src/file-" in ledger and "error" in ledger.lower()
    assert CONTEXT_HANDLE.search(ledger)
    assert coordinator._cache_stats()["context_episodes"] >= 1


def test_peer_digest_and_blackboard_keep_anchors_when_shortened():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-craft-digest", goal="fix the crash",
        model="fake", tools=[], limits=SwarmLimits(max_agents=2),
    )
    first = SwarmMember(id="a1", label="A", role="researcher", task="find the crash")
    second = SwarmMember(id="a2", label="B", role="checker", task="fix the crash")
    first.output = "x" * 800 + "\nCrash at src/models/foo.cpp:42 because value is undefined."
    coordinator._members = [first, second]
    coordinator._by_id = {"a1": first, "a2": second}
    digest = coordinator._peer_digest(second, chars=220)
    assert "src/models/foo.cpp:42" in digest
    coordinator._blackboard.write("a1", "finding.crash",
                                 {"path": "src/models/foo.cpp", "line": 42,
                                  "note": "n" * 500})
    board = coordinator._blackboard.digest(limit=4, value_chars=160)
    assert "src/models/foo.cpp" in board


def test_shared_evidence_anchors_reach_the_member_prompt():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-craft-evidence", goal="answer",
        model="fake", tools=[], limits=SwarmLimits(max_agents=1),
    )
    member = SwarmMember(id="a1", label="A", role="researcher", task="answer")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}
    coordinator._remember_evidence(json.dumps({
        "path": "src/models/foo.cpp", "line": 42, "error": "undefined value"}))
    prompt = coordinator._member_messages(member, "work", [])
    text = "\n".join(item["content"] for item in prompt)
    assert "Shared evidence anchors" in text
    assert "src/models/foo.cpp" in text
    handles = coordinator._context_bank.put(
        "a1", "tool", "long result",
        "src/models/foo.cpp:42 " + "payload " * 500)
    item = coordinator._context_bank.get(handles)
    assert item["anchors"] and len(item["summary"]) <= 260


def test_tool_arguments_accept_model_key_spellings():
    read = _normalise_tool_arguments("file.read", {
        "filePath": "'src/main.cpp'", "startLine": "12", "to": 40,
    })
    assert read == {"path": "src/main.cpp", "start_line": 12, "end_line": 40}

    write = _normalise_tool_arguments("file.write", {
        "file_path": "README.md", "text": "body",
    })
    assert write["path"] == "README.md" and write["content"] == "body"

    search = _normalise_tool_arguments("file.search", {
        "q": "needle", "glob": "*.py", "maxResults": "20",
    })
    assert search["query"] == "needle" and search["include"] == "*.py"
    assert search["max_results"] == 20

    command = _normalise_tool_arguments("shell.exec", {"cmd": "git status"})
    assert command["command"] == "git status"


def test_usable_text_rejects_tool_markup_but_keeps_prose():
    markup = ('<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="file.search">\n'
              '<｜｜DSML｜｜ parameter name="query" string="true">x</｜｜DSML｜｜ parameter>\n'
              '</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>')
    assert _usable_text(markup) == ""
    assert _usable_text("A real finding with enough words to be useful.") == (
        "A real finding with enough words to be useful.")


def test_synthesis_with_tool_markup_falls_back_to_member_results():
    class MarkupGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Synthesise the members' work" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": (
                    '<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="file.search">\n'
                    '<｜｜DSML｜｜ parameter name="query" string="true">x</｜｜DSML｜｜ parameter>\n'
                    '</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>'), "usage": {}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "member finding"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=MarkupGateway(), swarm_id="swarm-markup", goal="answer", model="fake",
        tools=[], limits=LIMITS,
    )
    result = coordinator.run(agents=[{"id": "a1", "task": "answer"}],
                             strategy="map_reduce", rounds=0)
    assert result["ok"] is True
    assert "member finding" in result["final"]
    assert "DSML" not in result["final"] and "invoke" not in result["final"]
    assert result["warnings"]


def test_leader_prompt_prefers_independent_workstreams_in_one_wave():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-parallel-prompt", goal="audit the project",
        model="fake", tools=[], limits=LIMITS,
    )
    system = coordinator._leader_plan_prompt([], "auto", 1)[0]["content"]
    assert "sized to" in system
    assert "as many agents as the work needs" in system
    assert "separate members" in system
    assert "same wave" in system
    assert "depends_on only when" in system


class MissionGateway(SwarmGateway):
    """A planner with a todolist and a member who searches a peer's trace."""

    def chat(self, config):
        system = config["messages"][0]["content"]
        user = config["messages"][-1]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "success_criteria": ["the parser error is confirmed"],
                "agents": [
                    {"id": "reader", "label": "Reader", "role": "reader",
                     "task": "read src/parser.py", "tools": ["file.read"]},
                    {"id": "checker", "label": "Checker", "role": "checker",
                     "task": "check the parser finding", "tools": [],
                     "depends_on": ["reader"]},
                ],
                "todos": [
                    {"id": "read", "text": "Read the parser", "owner": "reader"},
                    {"id": "check", "text": "Verify the parser error", "owner": "checker",
                     "depends_on": ["read"]},
                ],
            }), "usage": {}}
        if "You are one member of the swarm" in system:
            self.calls.append(copy.deepcopy(config))
            if "You are Checker" in system:
                if "Peer process traces" in user:
                    return {"reply": json.dumps({"final": "checker confirmed ParseError"}),
                            "usage": {}}
                return {"reply": json.dumps({
                    "trace": {"action": "search", "query": "ParseError"}}), "usage": {}}
            if "returned" in user:
                return {"reply": json.dumps({"final": "reader found ParseError"}),
                        "usage": {}}
            return {"reply": json.dumps({
                "tool": "file.read", "input": {"path": "src/parser.py"}}), "usage": {}}
        return super().chat(config)


def test_a_member_searches_a_peer_trace_and_the_mission_state_is_reported():
    gateway = MissionGateway()
    events = []
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-mission", goal="confirm the parser error",
        model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: (
            {"path": "src/parser.py", "content": "raise ParseError at line 42"}, True),
        limits=SwarmLimits(max_agents=2, max_steps=4, max_rounds=0, max_seconds=20,
                           max_messages=40, max_memory_entries=20),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="auto", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["trace"]["entries"] >= 1
    assert result["graph"]["counts"]["intents"] == 2
    assert result["graph"]["counts"]["facts"] >= 2
    assert result["graph"]["counts"]["files"] >= 1
    assert result["todos"]["total"] == 2
    assert result["todos"]["done"] == 2

    checker_calls = [call for call in gateway.calls
                     if "You are one member of the swarm" in call["messages"][0]["content"]
                     and "You are Checker" in call["messages"][0]["content"]]
    assert checker_calls
    assert any("Peer process traces" in call["messages"][-1]["content"]
               for call in checker_calls)

    snapshot = coordinator.snapshot()
    assert snapshot["todos"]["done"] == 2
    assert snapshot["graph"]["counts"]["intents"] == 2
    assert snapshot["trace"]["entries"] >= 1
    agents = {item["id"]: item for item in result["agents"]}
    assert agents["reader"]["trace_count"] >= 1
    assert agents["reader"]["intent_id"]

    missions = [fields for kind, fields in events if kind == "swarm_mission"]
    assert missions
    assert missions[-1]["todos"]["done"] == 2
    assert missions[-1]["graph"]["counts"]["intents"] == 2
    assert missions[-1]["trace"]["entries"] >= 1


class MissionControlGateway(SwarmGateway):
    """A member that records a finding, claims a todo and completes it."""

    def __init__(self):
        super().__init__()
        self.member_calls = 0

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "success_criteria": ["the parser error is confirmed"],
                "agents": [{"id": "solver", "label": "Solver", "role": "checker",
                            "task": "confirm the parser error", "tools": []}],
                "todos": [{"id": "verify", "text": "Verify the parser error",
                           "owner": "solver"}],
            }), "usage": {}}
        if "You are one member of the swarm" in system:
            self.calls.append(copy.deepcopy(config))
            self.member_calls += 1
            if self.member_calls == 1:
                return {"reply": json.dumps({"mission": {
                    "action": "add", "kind": "finding", "label": "Parser proof",
                    "text": "line 42 raises ParseError",
                    "anchors": ["path:src/parser.py"]}}), "usage": {}}
            if self.member_calls == 2:
                return {"reply": json.dumps({"mission": {
                    "action": "claim", "id": "verify"}}), "usage": {}}
            if self.member_calls == 3:
                return {"reply": json.dumps({"mission": {
                    "action": "done", "id": "verify",
                    "evidence": "src/parser.py:42"}}), "usage": {}}
            return {"reply": json.dumps({
                "final": "confirmed ParseError at line 42"}), "usage": {}}
        if "Synthesise the members' work" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "final": "The parser error is confirmed at src/parser.py:42.",
                "summary": "confirmed", "unmet_criteria": [], "confidence": 0.9,
            }), "usage": {}}
        return super().chat(config)


def test_a_member_controls_the_mission_and_the_result_reports_it():
    gateway = MissionControlGateway()
    events = []
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-mission-control",
        goal="confirm the parser error", model="fake",
        tools=[], limits=SwarmLimits(
            max_agents=1, max_steps=6, max_rounds=0, max_seconds=20,
            max_messages=20, max_memory_entries=10),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="auto", rounds=0)

    assert result["ok"] is True, result.get("error")
    steps = result["todos"]["steps"]
    assert result["todos"]["done"] == 1
    assert steps[0]["status"] == "done"
    assert steps[0]["owner"] == "solver"
    assert steps[0]["evidence"] == "src/parser.py:42"
    assert result["progress"]["percent"] == 100

    finding_nodes = [node for node in result["graph"]["nodes"]
                     if node["kind"] == "finding"]
    assert finding_nodes
    assert "path:src/parser.py" in finding_nodes[0]["anchors"]
    assert finding_nodes[0]["author"] == "solver"

    assert result["criteria"][0]["status"] == "done"
    assert result["timeline"]["entries"]
    texts = [entry["text"] for entry in result["timeline"]["entries"]]
    assert any("added finding" in text for text in texts)
    assert any("claimed verify" in text for text in texts)
    assert any("finished verify" in text for text in texts)
    assert any("src/parser.py:42" in text for text in texts)

    assert result["trace_agents"] == []
    assert result["mission"]["progress"]["percent"] == 100
    assert "Parser proof" in result["mission"]["report"]
    assert "Success criteria (1/1 met)" in result["mission"]["report"]

    member_calls = [call for call in gateway.calls
                    if "You are one member of the swarm" in call["messages"][0]["content"]]
    assert member_calls
    assert all('"mission"' in call["messages"][0]["content"] for call in member_calls)
    assert any("Shared mission todolist" in call["messages"][-1]["content"]
               for call in member_calls)

    missions = [fields for kind, fields in events if kind == "swarm_mission"]
    assert missions
    assert missions[-1]["timeline"]["entries"]
    assert missions[-1]["progress"]["percent"] == 100


def test_a_realistic_long_swarm_keeps_mission_traces_and_prompts_consistent():
    """A multi-wave audit with tools, mission writes, reviews and revisions.

    The scenario is deliberately long: eight members, dependency waves, two
    feedback rounds, a provider failure, a failed command, a member-reported
    blocker and reviewer mission searches.  It must still finish quickly while
    keeping every bound and every ledger invariant.
    """
    goal = ("Audit the retry policy in src/backoff.py, cap the retry count and "
            "prove the cap with a failing-then-passing test.")
    criteria = [
        "the retry bound is proven by a failing-then-passing test",
        "the timeout path still has coverage",
        "the change is recorded with file evidence",
    ]
    agents = [
        {"id": "scout", "label": "Scout", "role": "reader",
         "task": "Trace the retry policy in src/backoff.py.",
         "tools": ["file.read", "file.search"]},
        {"id": "hunter", "label": "Hunter", "role": "researcher",
         "task": "Search the tests and logs for retry evidence.",
         "tools": ["file.search", "file.read"]},
        {"id": "fixer", "label": "Fixer", "role": "coder",
         "task": "Patch the retry bound.", "tools": ["file.read", "file.write"],
         "writes": ["src"], "depends_on": ["scout"]},
        {"id": "tester", "label": "Tester", "role": "tester",
         "task": "Add and run a regression test.",
         "tools": ["file.read", "file.write", "shell.exec"],
         "writes": ["tests"], "depends_on": ["fixer"]},
        {"id": "verifier", "label": "Verifier", "role": "auditor",
         "task": "Verify the full test suite.",
         "tools": ["file.read", "shell.exec"], "depends_on": ["tester"]},
        {"id": "skeptic", "label": "Skeptic", "role": "reviewer",
         "task": "Cross-check the fix against the retry policy.",
         "tools": ["file.read", "file.search"]},
        {"id": "slow", "label": "Slow", "role": "analyst",
         "task": "Review historical retry failures.",
         "tools": ["file.search", "file.read"]},
        {"id": "flaky", "label": "Flaky", "role": "researcher",
         "task": "Confirm the timeout path.", "tools": ["file.read"]},
    ]
    todos = [
        {"id": "t1", "text": "Trace the retry policy", "owner": "scout", "priority": 9},
        {"id": "t2", "text": "Search tests and logs", "owner": "hunter", "priority": 8},
        {"id": "t3", "text": "Patch the retry bound", "owner": "fixer",
         "depends_on": ["t1"], "priority": 9},
        {"id": "t4", "text": "Add the regression test", "owner": "tester",
         "depends_on": ["t3"], "priority": 8},
        {"id": "t5", "text": "Run the test suite", "owner": "verifier",
         "depends_on": ["t4"], "priority": 9},
        {"id": "t6", "text": "Cross-check the fix", "owner": "skeptic", "priority": 6},
        {"id": "t7", "text": "Review historical failures", "owner": "slow",
         "priority": 5},
        {"id": "t8", "text": "Confirm the timeout path", "owner": "flaky",
         "priority": 4},
        {"id": "t9", "text": "Document the change", "priority": 3},
    ]
    bound_text = "MAX_RETRIES caps the loop at five"
    test_text = "test_retry_cap fails before the patch and passes after"
    scripts = {
        "scout": {"work": [
            {"mission": {"action": "search", "query": "retry"}},
            {"calls": [
                {"tool": "file.read", "input": {"path": "src/backoff.py"}},
                {"tool": "file.search", "input": {"query": "retry"}}]},
            {"mission": {"action": "add", "kind": "finding",
                         "label": "Unbounded retry",
                         "text": "backoff.py retries without a cap",
                         "anchors": ["path:src/backoff.py:42"]},
             "final": "Found the unbounded retry loop and recorded the evidence."},
        ]},
        "hunter": {
            "work": [
                {"calls": [
                    {"tool": "file.search", "input": {"query": "retry"}},
                    {"tool": "file.read", "input": {"path": "tests/test_backoff.py"}}]},
                {"mission": {"action": "add", "kind": "fact",
                             "label": "Only one retry test",
                             "text": "tests cover a single retry, not the bound"},
                 "final": "The suite checks one retry only."},
            ],
            "revise": [{"final": "The suite checks one retry only."}],
        },
        "fixer": {
            "work": [
                {"memory": {"action": "set", "key": "finding.retry-bound",
                            "value": {"path": "src/backoff.py", "line": 42}}},
                {"tool": "file.write", "input": {"path": "src/backoff.py",
                                                  "content": "MAX_RETRIES = 5\n"}},
                {"mission": {"action": "add", "kind": "finding",
                             "label": "Bound applied", "text": bound_text,
                             "anchors": ["path:src/backoff.py:42"]},
                 "final": "Patched the retry bound."},
            ],
            "revise": [
                {"mission": {"action": "add", "kind": "finding",
                             "label": "Bound applied", "text": bound_text},
                 "final": "Revised with the timeout gap covered."},
            ],
        },
        "tester": {
            "work": [
                {"mission": {"action": "add", "kind": "hint",
                             "label": "Coverage gap",
                             "text": "no test covers the timeout path"}},
                {"calls": [
                    {"tool": "file.write", "input": {
                        "path": "tests/test_backoff.py",
                        "content": "def test_retry_cap(): ..."}},
                    {"tool": "shell.exec", "input": {
                        "command": "pytest tests/test_backoff.py  # expected-fail"}}]},
                {"tool": "shell.exec", "input": {"command": "pytest -q"}},
                {"mission": {"action": "add", "kind": "finding",
                             "label": "Regression test", "text": test_text,
                             "anchors": ["path:tests/test_backoff.py"]},
                 "final": "Added the regression test."},
            ],
            "revise": [
                {"mission": {"action": "add", "kind": "finding",
                             "label": "Regression test", "text": test_text},
                 "final": "Added timeout coverage and reran the suite."},
            ],
        },
        "verifier": {"work": [
            {"calls": [
                {"tool": "shell.exec", "input": {"command": "pytest -q"}},
                {"tool": "file.read", "input": {"path": "src/backoff.py"}}]},
            {"mission": {"action": "add", "kind": "fact",
                         "label": "Suite green", "text": "pytest -q: 412 passed"},
             "final": "Full suite passes with the change."},
        ]},
        "skeptic": {"work": [
            {"mission": {"action": "search", "query": "retry"}},
            {"mission": {"action": "add", "kind": "finding",
                         "label": "Policy cross-check",
                         "text": "the cap is correct; timeout coverage is weak"},
             "final": "The cap is correct; timeout coverage is still weak."},
        ]},
        "slow": {"work": [
            {"mission": {"action": "block", "id": "t7",
                         "reason": "historical logs are inconclusive"},
             "final": "Historical failures are inconclusive; blocked the review step."},
        ]},
    }

    class LongRunGateway:
        def __init__(self):
            self.lock = threading.Lock()
            self.calls = 0
            self.peak = 0
            self.active = 0
            self.max_prompt = 0
            self.turns = {}
            self.systems = {}
            self.system_stable = True
            self.mission_search_seen = False

        def catalog(self, force=False):
            return [{"id": "fake", "available": True, "capabilities": {"chat": True}}]

        @staticmethod
        def member_id(system):
            match = re.search(r"You are .+? \(([a-z0-9-]+)\), role", system)
            return match.group(1) if match else ""

        def reply(self, payload):
            text = json.dumps(payload)
            yield {"type": "reasoning", "text": "checking the retry evidence"}
            yield {"type": "status", "message": "Thinking about the next step"}
            for offset in range(0, len(text), 180):
                time.sleep(0.001)
                yield {"type": "delta", "text": text[offset:offset + 180]}
            yield {"type": "done", "reply": text, "finish_reason": "stop",
                   "usage": {"prompt_tokens": 40, "completion_tokens": 30}}

        def stream(self, config, cancelled=None):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            member = self.member_id(system)
            if member and "You are one member of the swarm" in system:
                with self.lock:
                    if self.systems.setdefault(member, system) != system:
                        self.system_stable = False
            with self.lock:
                self.calls += 1
                self.active += 1
                self.peak = max(self.peak, self.active)
                self.max_prompt = max(self.max_prompt, sum(
                    len(str(item.get("content") or "")) for item in config["messages"]))
            try:
                if "Plan a focused team" in system:
                    payload = {
                        "strategy": "peer_review", "rounds": 2,
                        "success_criteria": criteria, "agents": agents, "todos": todos,
                        "notes": "Audit first, then patch and verify in waves.",
                    }
                elif "Assign focused peer reviews" in system:
                    payload = {"reviews": [
                        {"reviewer": "skeptic", "target": "fixer", "focus": "retry bound"},
                        {"reviewer": "verifier", "target": "tester", "focus": "coverage"},
                        {"reviewer": "scout", "target": "hunter", "focus": "evidence"},
                    ]}
                elif "Decide whether another revision round" in system:
                    payload = {
                        "continue": True, "reason": "one coverage gap remains",
                        "gaps": ["the timeout path has no regression test"],
                        "criteria": [{"text": criteria[2], "status": "done",
                                      "evidence": "src/backoff.py:42"}],
                        "todos": todos + [
                            {"id": "t10", "text": "Cover the timeout path",
                             "owner": "tester", "depends_on": ["t5"], "priority": 9}],
                    }
                elif "You are reviewing" in system:
                    if "Mission graph matches" not in user:
                        payload = {"mission": {"action": "search", "query": "retry"}}
                    else:
                        self.mission_search_seen = True
                        score = 4 if "Review round 2" in user else 3
                        target = ("fixer" if "reviewing Fixer" in system else
                                  "tester" if "reviewing Tester" in system else "hunter")
                        payload = {"review": {
                            "target": target, "score": score,
                            "strengths": ["clear evidence" if score == 3 else "coverage added"],
                            "issues": (["missing timeout coverage", "quote the failing input"]
                                       if score == 3 else []),
                            "suggestions": (["add a regression test"]
                                            if score == 3 else []),
                            "summary": ("solid direction, needs one more test"
                                        if score == 3 else "verified after revision"),
                        }}
                elif "Synthesise the members' work" in system:
                    payload = {
                        "final": ("# Retry audit\n\nThe retry bound is capped and covered "
                                  "by a regression test."),
                        "summary": "Retry policy capped and tested; timeout coverage weak.",
                        "warnings": ["timeout coverage was added late"],
                        "unmet_criteria": [criteria[1]], "confidence": 0.82,
                    }
                elif "You are one member of the swarm" in system:
                    if member == "flaky":
                        yield {"type": "reasoning", "text": "trying a provider call"}
                        yield {"type": "status", "message": "Contacting the provider"}
                        raise RuntimeError("provider connection reset")
                    phase = "revise" if "Phase: revise" in user else "work"
                    key = (member, phase)
                    with self.lock:
                        turn = self.turns.get(key, 0)
                        self.turns[key] = turn + 1
                    steps = scripts[member].get(phase) or scripts[member]["work"]
                    payload = steps[min(turn, len(steps) - 1)]
                    if member == "slow":
                        time.sleep(0.12)
                else:
                    payload = {"final": "done"}
                yield from self.reply(payload)
            finally:
                with self.lock:
                    self.active -= 1

    class Executor:
        def __init__(self):
            self.lock = threading.Lock()
            self.calls = []
            self.peak = 0
            self.active = 0

        def __call__(self, member, tool_id, arguments):
            with self.lock:
                self.calls.append((member["id"], tool_id, dict(arguments)))
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                time.sleep(0.005)
                if tool_id == "file.read":
                    path = arguments.get("path") or ""
                    if path == "src/backoff.py":
                        return {"path": path, "content": "def retry():\n    while True: ...",
                                "start_line": 1, "end_line": 42, "total_lines": 42,
                                "language": "python"}, True
                    if path == "tests/test_backoff.py":
                        return {"path": path, "content": "def test_retry_once(): ...\n",
                                "start_line": 1, "end_line": 3, "total_lines": 3,
                                "language": "python"}, True
                    return {"error": f"missing file {path}"}, False
                if tool_id == "file.search":
                    return {"matches": [
                        {"path": "src/backoff.py", "line": 42, "text": "while True: retry()"},
                        {"path": "tests/test_backoff.py", "line": 1,
                         "text": "def test_retry_once"}],
                        "query": arguments.get("query") or ""}, True
                if tool_id == "file.write":
                    return {"path": arguments.get("path"), "written": True,
                            "bytes": len(str(arguments.get("content") or ""))}, True
                if tool_id == "shell.exec":
                    command = arguments.get("command") or ""
                    if "expected-fail" in command:
                        return {"command": command, "exit_code": 1,
                                "stdout": "1 failed"}, False
                    return {"command": command, "exit_code": 0,
                            "stdout": "412 passed in 8.4s"}, True
                return {"error": f"unknown tool {tool_id}"}, False
            finally:
                with self.lock:
                    self.active -= 1

    gateway = LongRunGateway()
    executor = Executor()
    events = []
    limits = SwarmLimits(
        max_agents=8, max_steps=6, max_rounds=2, max_seconds=20,
        max_messages=80, max_memory_entries=40, max_reviews=8,
        max_model_concurrency=4, max_tool_concurrency=3, max_prompt_chars=20_000)
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-long-run", goal=goal, model="fake",
        system="Prefer the smallest safe change and cite the failing input.",
        tools=[{"id": tool, "type": tool} for tool in
               ("file.read", "file.search", "file.write", "shell.exec")],
        executor=executor, limits=limits, allow_write=True, allow_os_access=True,
        allow_ipc=True, shared_memory=True,
        briefing="Repository brief: src/backoff.py owns retries; tests/test_backoff.py covers them.",
        on_event=lambda kind, **fields: events.append((kind, fields)))
    started = time.monotonic()
    result = coordinator.run(strategy="peer_review", rounds=2)
    elapsed = time.monotonic() - started

    assert result["ok"] is True, result.get("error")
    assert result["strategy"] == "peer_review" and result["round"] == 2
    assert result["final"].startswith("# Retry audit")
    assert result["success_criteria"] == criteria
    assert result["unmet_criteria"] == [criteria[1]]
    assert elapsed < 10

    statuses = {agent["id"]: agent["status"] for agent in result["agents"]}
    assert statuses["flaky"] == "failed"
    assert all(status == "done" for member_id, status in statuses.items()
               if member_id != "flaky")
    intents = {node["label"]: node["status"] for node in result["graph"]["nodes"]
               if node["kind"] == "intent"}
    assert intents["Flaky"] == "blocked"
    assert all(status == "done" for label, status in intents.items()
               if label != "Flaky")

    criterion_status = {node["label"]: node["status"] for node in result["criteria"]}
    assert criterion_status == {criteria[0]: "done", criteria[1]: "blocked",
                                criteria[2]: "done"}

    steps = {step["id"]: step for step in result["todos"]["steps"]}
    assert set(steps) == {f"t{index}" for index in range(1, 11)}
    assert all(re.fullmatch(r"[a-z0-9-]+", step_id) for step_id in steps)
    assert {step["status"] for step in steps.values() if step["id"] in
            {"t1", "t2", "t3", "t4", "t5", "t6", "t10"}} == {"done"}
    assert steps["t7"]["status"] == "blocked"
    assert steps["t7"]["blocked_reason"] == "historical logs are inconclusive"
    assert steps["t8"]["status"] == "blocked"
    assert steps["t9"]["status"] == "pending"
    assert result["progress"]["done"] == 7
    assert result["progress"]["counts"]["blocked"] == 2
    assert result["progress"]["percent"] == 70

    result_facts = [node for node in result["graph"]["nodes"]
                    if node["kind"] == "fact" and node["label"].endswith(" result")]
    assert len(result_facts) == 7
    assert len({node["label"] for node in result_facts}) == 7
    fact_by_label = {node["label"]: node for node in result_facts}
    assert fact_by_label["Fixer result"]["text"] == "Revised with the timeout gap covered."
    assert fact_by_label["Tester result"]["text"] == (
        "Added timeout coverage and reran the suite.")

    finding_labels = [node["label"] for node in result["graph"]["nodes"]
                      if node["kind"] == "finding"]
    assert finding_labels.count("Bound applied") == 1
    assert finding_labels.count("Regression test") == 1
    assert sum(label.endswith("(round 1)") for label in finding_labels) == 3
    assert sum(label.endswith("(round 2)") for label in finding_labels) == 3

    hints = [node for node in result["graph"]["nodes"] if node["kind"] == "hint"]
    assert any("provider connection reset" in node["text"] and node["status"] == "blocked"
               for node in hints)
    timeline_kinds = set(result["timeline"]["stats"]["kinds"])
    assert {"plan", "todo", "node", "hint", "criterion", "member", "review"} <= timeline_kinds

    tool_events = [fields for kind, fields in events
                   if kind == "swarm_agent_tool" and "ok" in fields]
    assert result["trace"]["entries"] == len(tool_events)
    assert result["trace"]["failures"] >= 1
    assert sum(agent.get("trace_count", 0) for agent in result["agents"]) == (
        result["trace"]["entries"])
    assert result["trace_agents"]

    status_messages = [fields.get("message", "") for kind, fields in events
                       if kind == "swarm_agent_status"]
    assert any("reasoning" in message.lower() for message in status_messages)
    assert any("Thinking about the next step" in message for message in status_messages)
    deltas = [fields for kind, fields in events if kind == "swarm_agent_delta"]
    assert deltas and all(len(fields.get("text") or "") <= 4_000 for fields in deltas)

    missions = [fields for kind, fields in events if kind == "swarm_mission"]
    assert len(missions) >= 5
    for fields in missions:
        assert {"todos", "graph", "trace", "trace_agents", "timeline", "criteria",
                "progress"} <= set(fields)
    report = result["mission"]["report"]
    assert report.startswith("# Mission report") and len(report) <= 6_000
    assert "Blocked work" in report and "Todolist" in report
    assert "Success criteria (2/3 met)" in report

    assert gateway.mission_search_seen is True
    assert gateway.system_stable is True
    assert gateway.calls >= 30 and len(executor.calls) >= 8
    assert gateway.peak <= limits.max_model_concurrency
    assert executor.peak <= limits.max_tool_concurrency
    assert gateway.max_prompt <= limits.max_prompt_chars
    assert max(len(json.dumps(fields, default=str)) for _, fields in events) < 120_000
    assert len(events) >= 150


def test_cancel_proxy_enforces_its_deadline_without_a_timer_thread():
    cancel = _SwarmCancel(None)
    cancel.deadline = time.monotonic() + 0.02
    assert not cancel.expired and not cancel.is_set()
    time.sleep(0.03)
    assert cancel.expired and cancel.is_set()


def test_a_member_turn_accepts_sixteen_batched_tool_calls():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-batch-calls", goal="answer",
        model="fake", tools=[], limits=LIMITS,
    )
    actions = coordinator._normalise_actions({
        "calls": [{"tool": "file.read", "input": {"path": f"{index}.txt"}}
                  for index in range(20)],
    }, "work")
    assert len(actions) == 16
    assert actions[-1]["input"]["path"] == "15.txt"


def test_a_reflection_round_records_self_identified_gaps_as_hints():
    """Looped thinking: members critique their own work before peer review."""
    events = []

    class SelfReflectGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 2,
                    "agents": [{"id": "worker", "label": "Worker", "role": "researcher",
                                "task": "read and answer", "tools": ["file.read"]}],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                # Work phase: read then answer.
                if "Plan a focused team" not in user and "self-check" not in user.lower():
                    return {"reply": json.dumps({
                        "plan": [{"text": "read", "status": "active"}],
                        "tool": "file.read", "input": {"path": "x.txt"},
                    }), "usage": {}}
                # Wrap-up final answer.
                return {"reply": json.dumps({"final": "draft answer"}), "usage": {}}
            if "Critically review your own finished answer" in system:
                # Reflection self-check: report a gap with evidence.
                return {"reply": json.dumps({
                    "self_score": 3, "gap": "missing citation for claim",
                    "evidence": "path:src/claim.py",
                }), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=SelfReflectGateway(), swarm_id="swarm-reflect",
        goal="answer from the file", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "evidence"}, True),
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=2, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="map_reduce", rounds=2)

    assert result["ok"] is True, result.get("error")
    # Reflection ran and recorded a self-identified gap.
    assert result["reflection"]["members"] == 1
    assert result["reflection"]["rounds"] >= 1
    hints = result["graph"]["nodes"]
    assert any("missing citation" in (h.get("text") or "") for h in hints)
    assert any("src/claim.py" in str(h.get("anchors") or []) for h in hints)
    assert result["mission"]["convergence"] >= 0.0


def test_reflection_and_review_assignment_share_one_parallel_provider_batch():
    """Self-checks and review planning overlap in a single parallel batch."""
    barrier = threading.Barrier(3)
    lock = threading.Lock()
    state = {"participants": 0, "broken": False}

    def meet() -> None:
        with lock:
            state["participants"] += 1
        try:
            barrier.wait(timeout=2.0)
        except threading.BrokenBarrierError:
            with lock:
                state["broken"] = True

    class BatchedGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "peer_review", "rounds": 1,
                    "agents": [
                        {"id": "a1", "label": "Alpha", "role": "reader",
                         "task": "read first"},
                        {"id": "a2", "label": "Beta", "role": "checker",
                         "task": "check first"},
                    ],
                }), "usage": {}}
            if "Critically review your own finished answer" in system:
                meet()
                return {"reply": json.dumps({
                    "self_score": 4, "gap": "", "evidence": ""}), "usage": {}}
            if "Assign focused peer reviews" in system:
                meet()
                return {"reply": json.dumps({"reviews": [
                    {"reviewer": "a1", "target": "a2", "focus": "accuracy"},
                    {"reviewer": "a2", "target": "a1", "focus": "completeness"},
                ]}), "usage": {}}
            if "You are one member of the swarm" in system:
                if "Phase: revise" in user:
                    return {"reply": json.dumps({"final": "revised"}), "usage": {}}
                return {"reply": json.dumps({"final": "findings"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=BatchedGateway(), swarm_id="swarm-batched-reflect",
        goal="answer", model="fake", tools=[],
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=1,
                           max_seconds=20, max_reviews=2),
    )
    result = coordinator.run(strategy="peer_review", rounds=1)

    assert result["ok"] is True, result.get("error")
    assert state == {"participants": 3, "broken": False}
    assert result["cache"]["parallel_batches"] >= 2
    assert result["cache"]["largest_batch"] >= 3
    assert result["cache"]["model_peak_concurrency"] >= 3


def test_one_reviewer_handles_several_peer_reviews_in_parallel():
    """Multiple assignments for one reviewer run together without losing stats."""
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    state = {"reviews": 0, "broken": False}

    class FanoutGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 1,
                    "agents": [
                        {"id": "a1", "label": "Alpha", "role": "reader",
                         "task": "read first"},
                        {"id": "a2", "label": "Beta", "role": "reader",
                         "task": "read second"},
                        {"id": "a3", "label": "Gamma", "role": "checker",
                         "task": "check both"},
                    ],
                }), "usage": {}}
            if "Assign focused peer reviews" in system:
                return {"reply": json.dumps({"reviews": [
                    {"reviewer": "a1", "target": "a2", "focus": "accuracy"},
                    {"reviewer": "a1", "target": "a3", "focus": "coverage"},
                ]}), "usage": {}}
            if "Critically review your own finished answer" in system:
                return {"reply": json.dumps({
                    "self_score": 4, "gap": "", "evidence": ""}), "usage": {}}
            if "You are reviewing" in system:
                with lock:
                    state["reviews"] += 1
                try:
                    barrier.wait(timeout=2.0)
                except threading.BrokenBarrierError:
                    with lock:
                        state["broken"] = True
                target = "a3" if "reviewing Gamma" in system else "a2"
                return {"reply": json.dumps({"review": {
                    "target": target, "score": 4, "strengths": ["clear"],
                    "issues": [], "suggestions": [], "summary": "looks solid",
                }}), "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "findings"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=FanoutGateway(), swarm_id="swarm-review-fanout", goal="audit",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=3, max_steps=3, max_rounds=1,
                           max_seconds=20, max_reviews=2),
    )
    result = coordinator.run(strategy="map_reduce", rounds=1)

    assert result["ok"] is True, result.get("error")
    assert state == {"reviews": 2, "broken": False}
    agent = next(item for item in result["agents"] if item["id"] == "a1")
    assert agent["steps"] == 3
    assert agent["usage"]["prompt_tokens"] >= 6
    assert result["cache"]["model_peak_concurrency"] >= 2


def test_dependents_start_as_soon_as_their_own_dependencies_finish():
    """A slow unrelated member no longer delays a dependency chain."""
    checker_started = threading.Event()
    state = {"checker_during_slow": False, "slow_finished": False}
    events = []

    class DependencyOverlapGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [
                        {"id": "fast", "label": "Fast", "role": "reader",
                         "task": "answer quickly"},
                        {"id": "slow", "label": "Slow", "role": "reader",
                         "task": "answer slowly"},
                        {"id": "checker", "label": "Checker", "role": "checker",
                         "task": "check fast", "depends_on": ["fast"]},
                    ],
                }), "usage": {}}
            if "You are Slow (slow)" in system:
                state["checker_during_slow"] = checker_started.wait(timeout=2.0)
                state["slow_finished"] = True
                return {"reply": json.dumps({"final": "slow finding"}), "usage": {}}
            if "You are Checker (checker)" in system:
                checker_started.set()
                return {"reply": json.dumps({"final": "checked"}), "usage": {}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "fast finding"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=DependencyOverlapGateway(), swarm_id="swarm-dynamic-deps",
        goal="answer", model="fake", tools=[],
        limits=SwarmLimits(max_agents=3, max_steps=2, max_rounds=0,
                           max_seconds=10, max_reviews=0),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert state == {"checker_during_slow": True, "slow_finished": True}
    assert all(agent["status"] == "done" for agent in result["agents"])
    wave = next(fields for kind, fields in events
                if kind == "swarm_leader" and fields.get("wave") == 2)
    assert "dependencies finished" in wave["message"]


def test_convergence_stops_the_feedback_loop_when_the_graph_stabilises():
    """Adaptive stopping: repeated identical rounds raise convergence and stop early.

    Tool-free members keep the exploration graph stable after seeding, so
    convergence rises across review rounds and the feedback loop stops before
    the requested rounds are exhausted, even when the leader votes to continue.
    """
    events = []

    class ConvergentGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 5,
                    "agents": [
                        {"id": "reader", "label": "Reader", "role": "researcher",
                         "task": "read the file", "tools": []},
                        {"id": "checker", "label": "Checker", "role": "researcher",
                         "task": "verify the facts", "tools": []},
                    ],
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                return {"reply": json.dumps({"final": "answer"}), "usage": {}}
            if "review swarm" in system.lower():
                return {"reply": json.dumps({
                    "reviews": [{"reviewer": "checker", "target": "reader", "focus": "verify"}],
                    "reason": "verify",
                }), "usage": {}}
            if "You lead a review swarm" in system:
                # Always vote to continue; the convergence gate must stop it.
                return {"reply": json.dumps({"continue": True, "reason": "more rounds"}),
                        "usage": {}}
            if "Critically review your own finished answer" in system:
                # Report no gap so reflection adds no nodes and the graph stabilises.
                return {"reply": json.dumps({"self_score": 5, "gap": "", "evidence": ""}),
                        "usage": {}}
            if "You are reviewing" in system:
                # Score 3 (< the high-score threshold) with no positive text so the
                # deterministic rule does not stop the loop and revise adds no findings;
                # the exploration graph therefore stays identical across rounds and the
                # convergence gate is the one that stops it.
                review = {"review": {
                    "target": "reader", "score": 3, "strengths": [],
                    "issues": [], "suggestions": [],
                    "summary": "verified", "positive": "",
                }}
                return {"reply": json.dumps(review), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=ConvergentGateway(), swarm_id="swarm-conv",
        goal="answer from the file", model="fake", tools=[],
        executor=lambda member, tool_id, arguments: ({"content": "evidence"}, True),
        limits=SwarmLimits(max_agents=2, max_steps=4, max_rounds=5, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="map_reduce", rounds=5)

    assert result["ok"] is True, result.get("error")
    # The leader asked to continue every round, but convergence stopped it early.
    assert result["round"] < result["requested_rounds"]
    decision_events = [fields for kind, fields in events if kind == "swarm_leader"]
    assert any("converged" in fields.get("message", "").lower() for fields in decision_events)
    assert result["convergence"] >= CONVERGENCE_STOP_THRESHOLD


class DelegationGateway(SwarmGateway):
    """A worker-only gateway; any leader planning call is a test failure."""

    def chat(self, config):
        system = config["messages"][0]["content"]
        self.calls.append(copy.deepcopy(config))
        assert "Plan a focused team" not in system
        assert "Synthesise the members' work" not in system
        if "You are one member of the swarm" in system:
            return {"reply": json.dumps({"final": "worker answer"}), "usage": {}}
        return {"reply": json.dumps({"final": "unexpected phase"}), "usage": {}}


def test_one_member_delegation_skips_leader_planning_and_synthesis():
    events = []
    gateway = DelegationGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-delegate", goal="read the file",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        limits=LIMITS, delegate=True,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[{"id": "worker", "task": "read the file"}])

    assert result["ok"] is True, result.get("error")
    assert result["strategy"] == "delegate"
    assert result["final"] == "worker answer"
    assert result["requested_rounds"] == 0 and result["reviews"] == []
    assert len(result["agents"]) == 1
    assert result["agents"][0]["status"] == "done"
    start = [fields for kind, fields in events if kind == "swarm_start"][0]
    assert start["strategy"] == "delegate"
    assert start["requested_rounds"] == 0
    assert not any(kind == "swarm_review" for kind, _ in events)
    assert coordinator.snapshot()["strategy"] == "delegate"
    assert all("Plan a focused team" not in call["messages"][0]["content"]
               for call in gateway.calls)


def test_member_model_effort_and_fast_reach_the_member_call():
    gateway = DelegationGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-member-config", goal="answer",
        model="leader-model", tools=[], limits=LIMITS, delegate=True,
        member_model="default-member", member_effort="high",
    )
    result = coordinator.run(agents=[{"id": "worker", "task": "answer"}])
    assert result["ok"] is True, result.get("error")
    call = gateway.calls[0]
    assert call["model"] == "default-member"
    assert call["reasoning_effort"] == "high"
    assert "speed" not in call

    gateway = DelegationGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-member-config-2", goal="answer",
        model="leader-model", tools=[], limits=LIMITS, delegate=True,
    )
    result = coordinator.run(agents=[{
        "id": "worker", "task": "answer", "model": "special-member",
        "effort": "low", "fast": True,
    }])
    assert result["ok"] is True, result.get("error")
    call = gateway.calls[0]
    assert call["model"] == "special-member"
    assert call["reasoning_effort"] == "low"
    assert call["speed"] == "fast" and call["fast"] is True
    member = result["agents"][0]
    assert member["model"] == "special-member" and member["effort"] == "low"
    assert member["fast"] is True


def test_swarm_global_fast_mode_and_off_effort_reach_calls():
    gateway = DelegationGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-global-fast", goal="answer",
        model="fake", tools=[], limits=LIMITS, delegate=True,
        effort="none", member_effort="none", fast=True,
    )
    result = coordinator.run(agents=[{"id": "worker", "task": "answer"}])
    assert result["ok"] is True, result.get("error")
    call = gateway.calls[0]
    assert call["effort"] == "none" and call["reasoning_effort"] == "none"
    assert call["speed"] == "fast" and call["fast"] is True
    assert coordinator._turn_effort("work", 2) == "none"
    assert coordinator._planning_effort() == "none"


def test_deny_tools_removes_tools_from_a_member():
    tools = [{"id": "file.read", "type": "file.read"},
             {"id": "git.inspect", "type": "git.inspect"},
             {"id": "file.edit", "type": "file.edit"}]
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-deny", goal="read", model="fake",
        tools=tools, allow_write=True, limits=LIMITS,
    )
    specs = coordinator._normalise_agents([{
        "id": "worker", "task": "read the file",
        "deny_tools": ["file.read", "file.edit"],
    }])
    coordinator._build_members(specs)
    member = coordinator._members[0]
    assert member.tools == ["git.inspect"]
    assert member.to_dict()["deny_tools"] == ["file.read", "file.edit"]

    silent = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-deny-all", goal="reason", model="fake",
        tools=tools, limits=LIMITS,
    )
    specs = silent._normalise_agents([{"id": "worker", "task": "reason",
                                       "deny_tools": ["*"]}])
    silent._build_members(specs)
    assert silent._members[0].tools == []


def test_a_failed_delegated_worker_surfaces_its_error():
    class FailingGateway(SwarmGateway):
        def chat(self, config):
            raise RuntimeError("provider exploded")

    coordinator = SwarmCoordinator(
        gateway=FailingGateway(), swarm_id="swarm-delegate-fail", goal="answer",
        model="fake", tools=[], limits=LIMITS, delegate=True,
    )
    result = coordinator.run(agents=[{"id": "worker", "task": "answer"}])
    assert result["ok"] is False
    assert "Every swarm member failed" in result["error"]
    assert result["agents"][0]["status"] == "failed"
    assert "provider exploded" in result["agents"][0]["error"]
    assert result.get("final") is None


class WritingGateway(SwarmGateway):
    """Members write one file on their first turn, then finish."""

    def __init__(self, path: str = "same.py"):
        super().__init__()
        self.path = path
        self.turns: dict[str, int] = {}

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "You are one member of the swarm" in system:
            self.calls.append(copy.deepcopy(config))
            member = "a" if "You are A (" in system else "b"
            count = self.turns.get(member, 0)
            self.turns[member] = count + 1
            if count == 0:
                return {"reply": json.dumps({
                    "tool": "file.write",
                    "input": {"path": self.path, "content": "value = 1\n"},
                }), "usage": {}}
            return {"reply": json.dumps({"final": f"{member} edited {self.path}"}),
                    "usage": {}}
        return super().chat(config)


def test_verification_runs_after_a_write_and_is_reported(tmp_path):
    events = []
    checks = []

    def verifier(command):
        checks.append(command)
        return {"ok": True, "stdout": "1 passed"}

    coordinator = SwarmCoordinator(
        gateway=WritingGateway(), swarm_id="swarm-verify", goal="edit the file",
        model="fake",
        tools=[{"id": "file.write", "type": "file.write"}],
        executor=lambda member, tool_id, arguments: (
            {"path": arguments["path"], "written": True, "ok": True}, True),
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True, verify=["python -m pytest -q"], verifier=verifier,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[{
        "id": "a", "label": "A", "task": "edit same.py",
        "tools": ["file.write"], "writes": ["same.py"],
    }], strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert checks == ["python -m pytest -q"]
    assert result["verification"] == [{
        "command": "python -m pytest -q", "kind": "test", "phase": "work",
        "ok": True, "elapsed": result["verification"][0]["elapsed"],
        "output": "1 passed",
    }]
    assert result["verified"] is True
    verify_events = [fields for kind, fields in events if kind == "swarm_verify"]
    assert verify_events and verify_events[0]["ok"] is True


def test_verification_overlaps_reflection_and_finishes_before_review():
    barrier = threading.Barrier(3)
    lock = threading.Lock()
    state = {"broken": False}
    review_prompts = []

    def meet() -> None:
        try:
            barrier.wait(timeout=2.0)
        except threading.BrokenBarrierError:
            with lock:
                state["broken"] = True

    class OverlapGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Critically review your own finished answer" in system:
                meet()
                return {"reply": json.dumps({
                    "self_score": 4, "gap": "", "evidence": ""}), "usage": {}}
            if "Assign focused peer reviews" in system:
                return {"reply": json.dumps({"reviews": [
                    {"reviewer": "writer", "target": "checker", "focus": "accuracy"},
                    {"reviewer": "checker", "target": "writer", "focus": "coverage"},
                ]}), "usage": {}}
            if "You are reviewing" in system:
                with lock:
                    review_prompts.append(user)
                target = "checker" if "reviewing Checker" in system else "writer"
                return {"reply": json.dumps({"review": {
                    "target": target, "score": 4, "strengths": ["clear"],
                    "issues": [], "suggestions": [], "summary": "solid",
                }}), "usage": {}}
            if "You are one member of the swarm" in system:
                if "Phase: revise" in user:
                    return {"reply": json.dumps({"final": "revised"}), "usage": {}}
                if "You are Writer (writer)" in system:
                    if "returned" in user:
                        return {"reply": json.dumps({"final": "edited"}), "usage": {}}
                    return {"reply": json.dumps({
                        "tool": "file.write",
                        "input": {"path": "src/a.py", "content": "value = 1\n"},
                    }), "usage": {}}
                return {"reply": json.dumps({"final": "checked"}), "usage": {}}
            return super().chat(config)

    def verifier(command):
        meet()
        return {"returncode": 1, "stderr": "1 failed"}

    coordinator = SwarmCoordinator(
        gateway=OverlapGateway(), swarm_id="swarm-verify-overlap",
        goal="edit and verify", model="fake",
        tools=[{"id": "file.write", "type": "file.write"}],
        executor=lambda member, tool_id, arguments: (
            {"path": arguments["path"], "written": True, "ok": True}, True),
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=1, max_seconds=20),
        allow_write=True, verify=["python -m pytest -q"], verifier=verifier,
    )
    result = coordinator.run(agents=[
        {"id": "writer", "label": "Writer", "role": "coder",
         "task": "edit src/a.py", "tools": ["file.write"], "writes": ["src/a.py"]},
        {"id": "checker", "label": "Checker", "role": "reviewer",
         "task": "check the edit", "tools": []},
    ], strategy="peer_review", rounds=1)

    assert result["ok"] is True, result.get("error")
    assert state["broken"] is False
    assert result["verification"][0]["ok"] is False
    assert review_prompts
    assert any("Fix failing check: python -m pytest -q" in prompt
               for prompt in review_prompts)


def test_a_failed_check_becomes_a_gap_and_an_unmet_criterion(tmp_path):
    events = []
    coordinator = SwarmCoordinator(
        gateway=WritingGateway(), swarm_id="swarm-verify-fail", goal="edit the file",
        model="fake",
        tools=[{"id": "file.write", "type": "file.write"}],
        executor=lambda member, tool_id, arguments: (
            {"path": arguments["path"], "written": True, "ok": True}, True),
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True, verify=["python -m pytest -q"],
        verifier=lambda command: {"returncode": 1, "stderr": "1 failed"},
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[{
        "id": "a", "label": "A", "task": "edit same.py",
        "tools": ["file.write"], "writes": ["same.py"],
    }], strategy="map_reduce", rounds=0)

    assert result["verified"] is False
    assert any("Verification failed" in gap for gap in result["gaps"])
    assert any("Check failed" in item for item in result["unmet_criteria"])
    assert any(kind == "swarm_verify" and fields.get("ok") is False
               for kind, fields in events)


def test_verification_uses_a_granted_env_run_tool(tmp_path):
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((tool_id, dict(arguments)))
        if tool_id == "env.run":
            return {"ok": True, "stdout": "1 passed", "returncode": 0}, True
        return {"path": arguments["path"], "written": True, "ok": True}, True

    coordinator = SwarmCoordinator(
        gateway=WritingGateway(), swarm_id="swarm-env-verify", goal="edit and verify",
        model="fake",
        tools=[{"id": "file.write", "type": "file.write"},
               {"id": "env.run", "type": "env.run"}],
        executor=executor,
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True, allow_os_access=True,
        verify=["python -m pytest -q"], workspace=tmp_path,
    )
    result = coordinator.run(agents=[{
        "id": "a", "label": "A", "task": "edit same.py",
        "tools": ["file.write", "env.run"], "writes": ["same.py"],
    }], strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert [tool for tool, _arguments in calls if tool == "env.run"] == ["env.run"]
    assert result["verification"][0]["ok"] is True
    assert "1 passed" in result["verification"][0]["output"]


def test_verification_uses_a_custom_tool_id_for_the_granted_type(tmp_path):
    calls = []

    def executor(member, tool_id, arguments):
        calls.append(tool_id)
        if tool_id == "runner":
            return {"ok": True, "stdout": "1 passed", "returncode": 0}, True
        return {"path": arguments["path"], "written": True, "ok": True}, True

    coordinator = SwarmCoordinator(
        gateway=WritingGateway(), swarm_id="swarm-custom-verify", goal="edit and verify",
        model="fake",
        tools=[{"id": "file.write", "type": "file.write"},
               {"id": "runner", "type": "env.run"}],
        executor=executor,
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True, allow_os_access=True,
        verify=["python -m pytest -q"], workspace=tmp_path,
    )
    result = coordinator.run(agents=[{
        "id": "a", "label": "A", "task": "edit same.py",
        "tools": ["file.write", "runner"], "writes": ["same.py"],
    }], strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert "runner" in calls and "env.run" not in calls
    assert result["verification"][0]["ok"] is True


def test_verification_is_skipped_without_os_access():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append(tool_id)
        return {"path": arguments["path"], "written": True, "ok": True}, True

    coordinator = SwarmCoordinator(
        gateway=WritingGateway(), swarm_id="swarm-no-os", goal="edit without shell",
        model="fake",
        tools=[{"id": "file.write", "type": "file.write"},
               {"id": "env.run", "type": "env.run"}],
        executor=executor,
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True, allow_os_access=False,
        verify=["python -m pytest -q"], workspace=None,
    )
    result = coordinator.run(agents=[{
        "id": "a", "label": "A", "task": "edit same.py",
        "tools": ["file.write", "env.run"], "writes": ["same.py"],
    }], strategy="map_reduce", rounds=0)

    assert "env.run" not in calls
    assert any("Verification was skipped" in warning for warning in result["warnings"])


def test_swarm_limits_reject_infinite_numeric_values():
    limits = SwarmLimits.from_mapping({"max_agents": float("inf"),
                                       "max_seconds": float("inf")})
    defaults = SwarmLimits()
    assert limits.max_agents == defaults.max_agents
    assert limits.max_seconds == defaults.max_seconds


def test_autonomous_swarm_limits_and_deadline_roll_on_progress():
    limits = SwarmLimits.from_mapping({
        "autonomous": True, "max_steps": 200, "max_seconds": 10000,
    })
    assert limits.autonomous is True
    assert limits.max_steps == 200 and limits.max_seconds == 10000.0
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-auto", goal="go", model="fake",
        limits=SwarmLimits(max_agents=2, max_steps=2, max_seconds=20,
                           autonomous=True), tools=[],
    )
    member = SwarmMember(id="a", label="A", role="reader", task="work")
    member.steps = 1
    coordinator._members = [member]
    coordinator._started_monotonic = time.monotonic() - 25
    coordinator.deadline = time.monotonic() - 1
    coordinator.work_deadline = time.monotonic() - 2
    assert coordinator._roll_autonomous_deadline() is True
    assert coordinator.deadline > time.monotonic()
    assert coordinator._roll_autonomous_deadline() is False


def test_a_member_read_hash_guards_its_next_write():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-hash", goal="edit", model="fake",
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=20),
        allow_write=True,
    )
    member = SwarmMember(id="a", label="A", role="editor", task="edit")
    coordinator._remember_file_hash(
        member, "file.read", {"path": "src/a.py"}, {"sha256": "a" * 64})
    guarded = coordinator._apply_expected_hash(
        member, "file.edit", {"path": "./src/a.py", "old": "x", "new": "y"})
    assert guarded["expected_sha256"] == "a" * 64
    blank = coordinator._apply_expected_hash(
        member, "file.write",
        {"path": "src/a.py", "content": "x", "expected_sha256": "  "})
    assert blank["expected_sha256"] == "a" * 64

    explicit = coordinator._apply_expected_hash(
        member, "file.write",
        {"path": "src/a.py", "content": "x", "expected_sha256": "b" * 64})
    assert explicit["expected_sha256"] == "b" * 64
    other = coordinator._apply_expected_hash(
        member, "file.write", {"path": "src/b.py", "content": "x"})
    assert "expected_sha256" not in other

    coordinator._remember_file_hash(
        member, "file.edit", {"path": "src/a.py"}, {"sha256": "c" * 64})
    assert member.read_hashes["src/a.py"] == "c" * 64
    # A custom executor that reports no new version invalidates the old hash
    # rather than turning the next write into a false conflict.
    coordinator._remember_file_hash(member, "file.edit", {"path": "src/a.py"}, {})
    assert "src/a.py" not in member.read_hashes
    coordinator._remember_file_hash(member, "file.read", {"path": "src/a.py"},
                                    {"sha256": "d" * 64})
    coordinator._remember_file_hash(member, "file.delete", {"path": "src/a.py"}, {})
    assert "src/a.py" not in member.read_hashes


def test_a_screenshot_is_a_changed_artifact_but_not_a_source_verification_trigger():
    checks = []

    class ShotGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.turns = 0

        def chat(self, config):
            system = config["messages"][0]["content"]
            if "You are one member of the swarm" in system:
                self.calls.append(copy.deepcopy(config))
                self.turns += 1
                if self.turns == 1:
                    return {"reply": json.dumps({
                        "tool": "browser.screenshot",
                        "input": {"url": "https://example.com"},
                    }), "usage": {}}
                return {"reply": json.dumps({"final": "captured the page"}), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=ShotGateway(), swarm_id="swarm-shot", goal="capture a page",
        model="fake",
        tools=[{"id": "browser.screenshot", "type": "browser.screenshot"}],
        executor=lambda member, tool_id, arguments: (
            {"screenshot": {"path": "shots/page.png"}, "ok": True}, True),
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True, verify=["python -m pytest -q"],
        verifier=lambda command: checks.append(command) or {"ok": True},
    )
    result = coordinator.run(agents=[{
        "id": "a", "label": "A", "task": "capture the page",
        "tools": ["browser.screenshot"], "writes": [], "read_only": False,
    }], strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert checks == [] and result["verification"] == []
    assert "shots/page.png" in result["changed_files"]


def test_two_members_writing_one_file_are_reported_as_a_conflict():
    events = []
    coordinator = SwarmCoordinator(
        gateway=WritingGateway(), swarm_id="swarm-conflict", goal="edit together",
        model="fake",
        tools=[{"id": "file.write", "type": "file.write"}],
        executor=lambda member, tool_id, arguments: (
            {"path": arguments["path"], "written": True, "ok": True}, True),
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(agents=[
        {"id": "a", "label": "A", "task": "edit same.py",
         "tools": ["file.write"], "writes": ["same.py"]},
        {"id": "b", "label": "B", "task": "edit same.py too",
         "tools": ["file.write"], "writes": ["same.py"]},
    ], strategy="map_reduce", rounds=0)

    conflict = result["conflicts"][0]
    assert conflict["path"] == "same.py"
    assert {conflict["first"], conflict["second"]} == {"a", "b"}
    assert any(kind == "swarm_conflict" for kind, _fields in events)
    assert any("Concurrent writes" in gap for gap in result["gaps"])


def test_conflict_paths_preserve_a_leading_dot():
    coordinator = SwarmCoordinator(
        gateway=WritingGateway(".env"), swarm_id="swarm-dotfile", goal="edit dotfile",
        model="fake",
        tools=[{"id": "file.write", "type": "file.write"}],
        executor=lambda member, tool_id, arguments: (
            {"path": arguments["path"], "written": True, "ok": True}, True),
        limits=SwarmLimits(max_agents=2, max_steps=3, max_rounds=0, max_seconds=20),
        allow_write=True,
    )
    result = coordinator.run(agents=[
        {"id": "a", "label": "A", "task": "edit the dotfile",
         "tools": ["file.write"], "writes": [".env"]},
        {"id": "b", "label": "B", "task": "edit the dotfile too",
         "tools": ["file.write"], "writes": [".env"]},
    ], strategy="map_reduce", rounds=0)

    conflict = result["conflicts"][0]
    assert conflict["path"] == ".env"
    assert {conflict["first"], conflict["second"]} == {"a", "b"}


def test_a_large_edit_plan_is_batched_into_the_agent_budget(tmp_path):
    class ManyEditsGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [],
                    "edits": [{"path": f"src/file_{index}.py",
                               "change": f"change {index}"} for index in range(4)],
                }), "usage": {}}
            return super().chat(config)

    workspace = tmp_path / "project"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n', encoding="utf-8")
    for index in range(4):
        (workspace / "src" / f"file_{index}.py").write_text("value = 0\n",
                                                               encoding="utf-8")
        (workspace / "tests" / f"test_file_{index}.py").write_text(
            "def test_x(): pass\n", encoding="utf-8")
    coordinator = SwarmCoordinator(
        gateway=ManyEditsGateway(), swarm_id="swarm-batch", goal="edit four files",
        model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "file.write", "type": "file.write"}],
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=20),
        allow_write=True, workspace=workspace,
    )
    plan = coordinator._plan(None, "map_reduce", 0)
    assert len(plan) == 2
    assert sorted(path for spec in plan for path in spec["writes"]) == [
        f"src/file_{index}.py" for index in range(4)]
    assert all(spec["id"].startswith("edits-") for spec in plan)
    assert any(item["path"] == "tests/test_file_0.py"
               for item in coordinator.planned_reads)


def test_a_workspace_scan_reaches_the_swarm_result(tmp_path):
    workspace = tmp_path / "project"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["pytest"]\n', encoding="utf-8")
    (workspace / "tests" / "test_demo.py").write_text(
        "def test_x(): pass\n", encoding="utf-8")
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(free_text=True), swarm_id="swarm-code", goal="answer",
        model="fake", limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0,
                                          max_seconds=20),
        workspace=workspace,
    )
    result = coordinator.run(agents=[{
        "id": "a", "label": "A", "task": "report", "tools": ["none"],
    }], strategy="map_reduce", rounds=0)
    assert result["coding"]["languages"][0]["name"] == "Python"
    assert "pyproject.toml" in result["coding"]["manifests"]
    assert result["coding"]["summary"]


def test_a_leader_edit_plan_creates_one_parallel_editor_per_file():
    calls = []
    lock = threading.Lock()

    class EditGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "peer_review", "rounds": 1,
                    "edits": [
                        {"path": "a.py", "change": "rename value to total",
                         "old": "value = 1", "new": "total = 1",
                         "verify": "python -m py_compile a.py"},
                        {"path": "b.py", "change": "add a docstring",
                         "verify": "python -m py_compile b.py"},
                    ],
                    "notes": "one editor per file, then review",
                }), "usage": {}}
            if "You are one member of the swarm" in system:
                if "returned" in user:
                    reply = json.dumps({"final": "applied and verified"})
                else:
                    match = re.search(r"planned change to ([ab]\.py)", user)
                    path = match.group(1) if match else "a.py"
                    reply = json.dumps({
                        "tool": "file.write",
                        "input": {"path": path, "content": "total = 1\n"},
                    })
                return {"reply": reply, "usage": {}}
            return super().chat(config)

    def executor(member, tool_id, arguments):
        with lock:
            calls.append((member["id"], tool_id, dict(arguments)))
        return {"path": arguments.get("path"), "written": True, "ok": True}, True

    events = []
    coordinator = SwarmCoordinator(
        gateway=EditGateway(), swarm_id="swarm-edit-plan", goal="change two files",
        model="fake",
        tools=[{"id": tool, "type": tool} for tool in
               ("file.read", "file.write", "file.edit", "code.diagnostics")],
        executor=executor,
        limits=SwarmLimits(max_agents=4, max_steps=4, max_rounds=1, max_seconds=20),
        allow_write=True,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="auto", rounds=1)

    assert result["ok"] is True, result.get("error")
    plan = result["edit_plan"]
    assert [item["path"] for item in plan] == ["a.py", "b.py"]
    editors = {item["id"]: item for item in result["agents"]
               if item["role"] == "editor"}
    assert set(editors) == {"edit-a-py", "edit-b-py"}
    assert editors["edit-a-py"]["writes"] == ["a.py"]
    assert editors["edit-b-py"]["writes"] == ["b.py"]
    assert {"file.edit", "file.write"} <= set(editors["edit-a-py"]["tools"])
    assert all(not item["depends_on"] for item in editors.values())
    written = {arguments["path"] for _member, tool_id, arguments in calls
               if tool_id == "file.write"}
    assert written == {"a.py", "b.py"}
    assert result["round"] >= 1 and result["reviews"]


def test_disjoint_file_writes_use_separate_locks():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-locks", goal="locks", model="fake",
        tools=[{"id": "file.write", "type": "file.write"}],
        limits=SwarmLimits(max_agents=2),
    )
    first = coordinator._write_lock_for("file.write", {"path": "a.py"})
    same = coordinator._write_lock_for("file.edit", {"path": "a.py"})
    other = coordinator._write_lock_for("file.write", {"path": "b.py"})
    shell = coordinator._write_lock_for("shell.exec", {"command": "echo hi"})
    assert first is same
    assert first is not other
    assert shell is coordinator._write_lock


def test_blackboard_recall_prefers_notes_relevant_to_the_task():
    board = SwarmBlackboard(max_entries=20, max_chars=2_000)
    board.write("agent-a", "finding.backoff",
                "The retry timeout is raised in src/backoff.py.",
                note="root cause of the flaky test")
    board.write("agent-b", "finding.docs", "The README uses British spelling.")
    recalled = board.recall("why does the retry timeout fail?", limit=1)
    assert "finding.backoff" in recalled
    assert "finding.docs" not in recalled
    assert "src/backoff.py" in recalled


def test_a_custom_named_write_ability_respects_scope_and_review_phase():
    executed = []
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-custom-write", goal="edit src", model="fake",
        tools=[{"id": "save", "type": "file.write"},
               {"id": "read", "type": "file.read"}],
        executor=lambda *arguments: executed.append(arguments) or ({"ok": True}, True),
        allow_write=True, limits=SwarmLimits(max_agents=2, max_seconds=20),
    )
    specs = coordinator._normalise_agents([{
        "id": "editor", "task": "edit src", "tools": ["save", "read"],
        "writes": ["src"],
    }])
    coordinator._build_members(specs)
    member = coordinator._by_id["editor"]
    assert "save" in member.tools

    refused = coordinator._member_tool(
        member, {"tool": "save", "input": {"path": "etc/passwd", "content": "x"}}, {}, 1)
    assert "may only write" in refused
    assert executed == []

    member.phase = "review"
    refused = coordinator._member_tool(
        member, {"tool": "save", "input": {"path": "src/app.py", "content": "x"}}, {}, 1)
    assert "during a review" in refused
    assert executed == []


def test_a_read_only_swarm_strips_a_custom_named_write_ability():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-custom-readonly", goal="read src", model="fake",
        tools=[{"id": "save", "type": "file.write"},
               {"id": "read", "type": "file.read"}],
        allow_write=False, limits=SwarmLimits(max_agents=2),
    )
    specs = coordinator._normalise_agents([{
        "id": "reader", "task": "read src", "tools": ["save", "read"],
        "writes": ["src"],
    }])
    coordinator._build_members(specs)
    assert coordinator._by_id["reader"].tools == ["read"]


def test_a_failed_revision_keeps_the_completed_work():
    class EmptyRevisionGateway:
        def chat(self, config):
            return {"reply": "", "usage": {}}

    coordinator = SwarmCoordinator(
        gateway=EmptyRevisionGateway(), swarm_id="swarm-failed-revise", goal="answer",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=10),
    )
    member = SwarmMember(
        id="a1", label="Reader", role="reader", task="answer",
        status="done", output="good work", summary="good work", version=1)
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}

    coordinator._run_member(member, "revise", [])

    assert member.status == "done"
    assert member.output == "good work"
    assert member.version == 1
    assert "revision" in (member.error or "")


def test_a_timed_out_review_decision_stops_the_loop_without_failing_the_run():
    class ClockedOutGateway(SwarmGateway):
        def chat(self, config):
            if "Decide whether another revision round" in config["messages"][0]["content"]:
                raise SwarmTimeout("Swarm time budget exhausted")
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=ClockedOutGateway(), swarm_id="swarm-review-timeout", goal="answer",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=2, max_rounds=2, max_seconds=20),
    )
    coordinator._requested_rounds = 2
    coordinator._reviews = [{"round": 1, "reviewer": "a1", "target": "a2",
                             "score": 3, "issues": ["missing proof"]}]
    coordinator.work_deadline = time.monotonic() + 5

    assert coordinator._should_continue(1) is False
    assert coordinator.timed_out is True
    assert any("review decision" in warning for warning in coordinator.warnings)


def test_a_cycle_does_not_drop_a_dependent_tail():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-cycle-tail", goal="cycle", model="fake",
        limits=SwarmLimits(max_agents=4, max_seconds=20),
    )
    specs = coordinator._normalise_agents([
        {"id": "a", "task": "task a", "depends_on": ["b"]},
        {"id": "b", "task": "task b", "depends_on": ["a"]},
        {"id": "c", "task": "task c", "depends_on": ["a"]},
    ])
    coordinator._build_members(specs)

    dependencies = {member.id: member.depends_on for member in coordinator._members}
    assert dependencies == {"a": [], "b": [], "c": ["a"]}
    assert any("cycle" in warning for warning in coordinator.warnings)


def test_a_hung_leader_call_cannot_outlive_the_time_budget():
    class HungLeaderGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.release = threading.Event()

        def chat(self, config):
            if "Plan a focused team" in config["messages"][0]["content"]:
                self.release.wait(5)
                return {"reply": "{}", "usage": {}}
            return super().chat(config)

    gateway = HungLeaderGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-hung-leader", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1, max_steps=1, max_seconds=0.25),
    )
    started = time.monotonic()
    try:
        result = coordinator.run(strategy="map_reduce", rounds=0)
    finally:
        gateway.release.set()

    assert time.monotonic() - started < 3
    assert result["ok"] is False
    assert result["timed_out"] is True


def test_run_usage_includes_member_tokens():
    class UsageGateway:
        def __init__(self):
            self.calls = []

        def catalog(self, force=False):
            return [{"id": "fake", "available": True, "capabilities": {"chat": True}}]

        def chat(self, config):
            self.calls.append(copy.deepcopy(config))
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                reply = json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [
                        {"id": "a1", "label": "A", "role": "reader",
                         "task": "answer one"},
                        {"id": "a2", "label": "B", "role": "reader",
                         "task": "answer two"},
                    ],
                })
            elif "Synthesise the members' work" in system:
                reply = json.dumps({"final": "merged", "summary": "done"})
            else:
                reply = json.dumps({"final": "member answer"})
            return {"reply": reply,
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                              "cached_tokens": 1}}

    gateway = UsageGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-usage", goal="answer", model="fake", tools=[],
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=20),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["usage"]["prompt_tokens"] == len(gateway.calls) * 3
    assert result["usage"]["cached_tokens"] == len(gateway.calls)
    assert result["cache"]["prompt_cached_tokens"] == len(gateway.calls)


def test_channel_inboxes_deliver_only_to_recipients_and_report_stats():
    channel = SwarmChannel(["a", "b"], SwarmLimits(max_messages=30))
    channel.send("a", "all", "broadcast", kind="status")
    channel.send("a", "b", "direct", kind="request")
    assert channel.unread("a") == []
    assert [item["text"] for item in channel.unread("b", kinds=("request",))] == ["direct"]
    assert [item["text"] for item in channel.unread("b")] == ["broadcast"]
    assert [item["text"] for item in channel.unread("leader")] == ["broadcast"]
    stats = channel.stats()
    assert stats["sent"] == 2
    assert stats["delivered"] == 3
    assert stats["pending"] == 0
    assert channel.wait("b", timeout=0) is False
    channel.send("a", "b", "again")
    assert channel.wait("b", timeout=0.1) is True
    assert channel.unread("b")[0]["text"] == "again"


class HotReuseGateway(SwarmGateway):
    """A minimal plan that asks one member to read ``x.txt`` once."""

    def __init__(self):
        super().__init__()
        self.member_turns = 0

    def chat(self, config):
        system = config["messages"][0]["content"]
        if "Plan a focused team" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({
                "strategy": "map_reduce", "rounds": 0,
                "agents": [{"id": "reader", "label": "Reader", "role": "reader",
                            "task": "read x.txt", "tools": ["file.read"]}],
            }), "usage": {}}
        if "Synthesise the members' work" in system:
            self.calls.append(copy.deepcopy(config))
            return {"reply": json.dumps({"final": "read it", "summary": "done"}),
                    "usage": {}}
        if "You are one member of the swarm" in system:
            self.member_turns += 1
            if self.member_turns == 1:
                return {"reply": json.dumps({"tool": "file.read",
                                             "input": {"path": "x.txt"}}), "usage": {}}
            return {"reply": json.dumps({"final": "read it"}), "usage": {}}
        return super().chat(config)


def test_hot_cache_paths_are_canonical_and_invalidate_written_files(tmp_path):
    TOOL_HOT_CACHE.clear()
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-hot-path", goal="read x",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=20),
        workspace=tmp_path,
    )
    target = tmp_path / "x.txt"
    target.write_text("evidence", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    assert coordinator._hot_cache_path({"path": "sub/../x.txt"}) == "x.txt"
    assert coordinator._hot_cache_path({"path": str(target)}) == "x.txt"
    assert coordinator._hot_cache_path({"path": "../outside.txt"}) == ""
    assert coordinator._hot_cache_path({}) == ""

    coordinator._hot_scope = "test-hot-scope"
    canonical = coordinator._hot_cache_path({"path": "sub/../x.txt"})
    key = TOOL_HOT_CACHE.key(
        coordinator._hot_scope, "file.read", "sig", {"path": "sub/../x.txt"},
        digest="digest", path=canonical)
    assert key.startswith("test-hot-scope\x1fx.txt\x1f")
    other = TOOL_HOT_CACHE.key(
        coordinator._hot_scope, "file.read", "sig", {"path": "sub/other.txt"},
        digest="other", path="sub/other.txt")
    root = TOOL_HOT_CACHE.key(
        coordinator._hot_scope, "file.read", "sig", {}, digest="root", path="")
    assert TOOL_HOT_CACHE.put(key, '{"content":"old"}')
    assert TOOL_HOT_CACHE.put(other, '{"content":"keep"}')
    assert TOOL_HOT_CACHE.put(root, '{"content":"root"}')
    coordinator._invalidate_tool_cache(["x.txt"])
    assert TOOL_HOT_CACHE.get(key) is None
    assert TOOL_HOT_CACHE.get(root) is None
    assert TOOL_HOT_CACHE.get(other) == ('{"content":"keep"}', 0.0)
    TOOL_HOT_CACHE.clear()


def test_a_read_result_is_reused_by_the_next_swarm_run(tmp_path):
    (tmp_path / "x.txt").write_text("evidence", encoding="utf-8")
    TOOL_HOT_CACHE.clear()
    limits = SwarmLimits(max_agents=1, max_steps=3, max_rounds=0, max_seconds=20,
                         max_messages=20, max_message_chars=200)
    calls = []

    def executor(member, tool_id, arguments):
        calls.append(arguments.get("path"))
        return {"content": "evidence"}, True

    first = SwarmCoordinator(
        gateway=HotReuseGateway(), swarm_id="swarm-reuse-1", goal="read x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=limits, workspace=tmp_path,
    )
    result = first.run(strategy="map_reduce", rounds=0)
    assert result["ok"] is True, result.get("error")
    assert calls == ["x.txt"]
    assert result["cache"]["reuse_stores"] >= 1

    second_calls = []

    def second_executor(member, tool_id, arguments):
        second_calls.append(arguments.get("path"))
        return {"content": "stale"}, True

    second = SwarmCoordinator(
        gateway=HotReuseGateway(), swarm_id="swarm-reuse-2", goal="read x", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=second_executor,
        limits=limits, workspace=tmp_path,
    )
    second_result = second.run(strategy="map_reduce", rounds=0)
    assert second_result["ok"] is True, second_result.get("error")
    assert second_calls == []
    assert second_result["cache"]["reuse_hits"] >= 1


def test_a_changed_file_is_a_cross_run_cache_miss(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("evidence", encoding="utf-8")
    TOOL_HOT_CACHE.clear()
    limits = SwarmLimits(max_agents=1, max_steps=3, max_rounds=0, max_seconds=20,
                         max_messages=20, max_message_chars=200)
    calls = []

    def executor(member, tool_id, arguments):
        calls.append(arguments.get("path"))
        return {"content": path.read_text(encoding="utf-8")}, True

    first = SwarmCoordinator(
        gateway=HotReuseGateway(), swarm_id="swarm-reuse-change-1", goal="read x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=executor, limits=limits, workspace=tmp_path,
    )
    assert first.run(strategy="map_reduce", rounds=0)["ok"] is True
    assert calls == ["x.txt"]

    path.write_text("new evidence", encoding="utf-8")
    now = time.time() + 2
    os.utime(path, (now, now))

    second_calls = []

    def second_executor(member, tool_id, arguments):
        second_calls.append(arguments.get("path"))
        return {"content": path.read_text(encoding="utf-8")}, True

    second = SwarmCoordinator(
        gateway=HotReuseGateway(), swarm_id="swarm-reuse-change-2", goal="read x",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=second_executor, limits=limits, workspace=tmp_path,
    )
    assert second.run(strategy="map_reduce", rounds=0)["ok"] is True
    assert second_calls == ["x.txt"]


def test_pipeline_runs_members_in_dependency_order():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-pipeline-order", goal="build",
        model="fake", tools=[], limits=SwarmLimits(max_agents=4),
    )
    specs = coordinator._normalise_agents([
        {"id": "b", "task": "second stage", "depends_on": ["a"]},
        {"id": "a", "task": "first stage"},
        {"id": "c", "task": "third stage"},
    ])
    coordinator._build_members(specs)
    assert [member.id for member in coordinator._pipeline_order()] == ["a", "b", "c"]


def test_team_lead_reviews_keep_slots_when_the_leader_fills_the_cap():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-review-reserve", goal="audit",
        model="fake", tools=[], limits=SwarmLimits(max_agents=4, max_reviews=2),
    )
    specs = coordinator._normalise_agents([
        {"id": "lead", "task": "coordinate the audit"},
        {"id": "a", "task": "inspect one", "lead": "lead"},
        {"id": "b", "task": "inspect two", "lead": "lead"},
    ])
    coordinator._build_members(specs)
    merged = coordinator._merge_team_reviews([
        {"reviewer": "a", "target": "b", "focus": "cross-team"},
        {"reviewer": "b", "target": "a", "focus": "cross-team again"},
    ], coordinator._members)
    assert len(merged) == 2
    assert any(item["reviewer"] == "lead" for item in merged)
    assert any(item["reviewer"] in {"a", "b"} for item in merged)


def test_a_large_plan_seed_stays_inside_swarm_memory():
    limits = SwarmLimits(max_agents=40, max_memory_chars=4_000)
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-plan-seed", goal="audit the package",
        model="fake", tools=[], limits=limits,
    )
    specs = coordinator._normalise_agents([
        {"id": f"a{index}", "task": f"inspect module {index} " + "detail " * 30,
         "lead": "" if index == 0 else "a1"}
        for index in range(40)
    ])
    coordinator._build_members(specs)
    coordinator._seed_blackboard()
    entry = coordinator._blackboard.read("swarm.plan")
    assert entry is not None
    assert len(json.dumps(entry["value"], ensure_ascii=False)) <= 4_000
    assert any("compacted" in warning for warning in coordinator.warnings)


def test_reserved_member_id_rename_rewrites_lead_links():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-reserved", goal="audit", model="fake",
        tools=[], limits=SwarmLimits(max_agents=3),
    )
    specs = coordinator._normalise_agents([
        {"id": "leader", "task": "coordinate the audit"},
        {"id": "a1", "task": "read the file", "lead": "leader"},
    ])
    by_id = {spec["id"]: spec for spec in specs}
    assert "leader-member" in by_id
    assert by_id["a1"]["lead"] == "leader-member"


def test_reserved_member_id_rename_rewrites_dependencies():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-reserved-deps", goal="audit",
        model="fake", tools=[], limits=SwarmLimits(max_agents=3),
    )
    specs = coordinator._normalise_agents([
        {"id": "leader", "task": "coordinate the audit"},
        {"id": "a1", "task": "read the file", "depends_on": ["leader"]},
    ])
    by_id = {spec["id"]: spec for spec in specs}
    assert "leader-member" in by_id
    assert by_id["a1"]["depends_on"] == ["leader-member"]


def test_review_score_overflow_and_non_finite_values_use_the_default():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-review-score", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    reviewer = SwarmMember(id="a1", label="A", role="reviewer", task="review")
    target = SwarmMember(id="a2", label="B", role="worker", task="work")
    coordinator._members = [reviewer, target]
    coordinator._by_id = {"a1": reviewer, "a2": target}
    for value in (10**400, float("inf"), float("nan")):
        coordinator._member_review(reviewer, {"target": "a2", "score": value}, "review")
    assert [item["score"] for item in coordinator._reviews] == [3.0, 3.0, 3.0]


def test_member_trace_limit_rejects_a_non_finite_number_cleanly():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-trace-limit", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    member = SwarmMember(id="a1", label="A", role="worker", task="work")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}
    result = coordinator._member_actions(
        member, "work", {"trace": {"action": "list", "limit": float("inf")}}, {}, 1)
    assert result[0] is None
    assert any("No other member" in item for item in result[1])


def test_channel_rejects_a_non_string_reply_to_without_crashing():
    channel = SwarmChannel(["a", "b"], SwarmLimits(max_messages=20))
    with pytest.raises(SwarmLimitError, match="reply_to names no message"):
        channel.send("a", "b", "hi", reply_to=["msg-1"])


def test_compaction_drops_whole_turns_after_an_empty_reply_nudge():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-compact-turns", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2, max_prompt_chars=1_000),
    )
    member = SwarmMember(id="a1", label="A", role="worker", task="work")
    member.context_request = 0
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "user", "content": "Your final answer was empty. Reply again."},
        {"role": "assistant", "content": "call A"},
        {"role": "user", "content": "result A " + "x" * 500},
        {"role": "assistant", "content": "call B"},
        {"role": "user", "content": "result B " + "x" * 500},
        {"role": "assistant", "content": "call C"},
        {"role": "user", "content": "result C " + "x" * 500},
    ]
    coordinator._compact_messages(messages, member, max_tokens=300)
    assert messages[2]["content"].startswith(COMPACTED_PREFIX)
    kept = messages[3:]
    assert kept and kept[0]["role"] == "assistant"
    assert all(item["role"] == ("assistant" if index % 2 == 0 else "user")
               for index, item in enumerate(kept))


def test_extracting_an_archive_marks_verification_pending():
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-extract-verify", goal="x", model="fake",
        tools=[{"id": "archive.extract", "type": "archive.extract"}],
        executor=lambda member, tool_id, arguments: ({"extracted": 1}, True),
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=20),
        allow_write=True,
    )
    member = SwarmMember(id="a1", label="A", role="worker", task="work")
    member.phase = "work"
    member.read_only = False
    member.tools = ["archive.extract"]
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}
    coordinator._member_tool(
        member, {"tool": "archive.extract", "input": {"path": "bundle.zip"}}, {}, 1)
    assert coordinator._verification_pending is True


def test_swarm_plan_keeps_team_leads_and_reviews_their_team():
    class TeamGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                return {"reply": json.dumps({
                    "strategy": "peer_review", "rounds": 1,
                    "agents": [
                        {"id": "lead", "label": "Team Lead", "role": "lead",
                         "task": "coordinate the two readers", "tools": ["none"]},
                        {"id": "a1", "label": "Reader A", "role": "reader",
                         "lead": "lead", "task": "read file a", "tools": ["file.read"]},
                        {"id": "a2", "label": "Reader B", "role": "reader",
                         "lead": "lead", "task": "read file b", "tools": ["file.read"]},
                    ],
                }), "usage": {}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=TeamGateway(), swarm_id="swarm-teams", goal="read both files", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda member, tool_id, arguments: ({"content": "text"}, True),
        limits=SwarmLimits(max_agents=3, max_steps=3, max_rounds=1, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    result = coordinator.run(agents=None, strategy="peer_review", rounds=1)

    assert result["ok"] is True, result.get("error")
    agents = {agent["id"]: agent for agent in result["agents"]}
    assert agents["lead"]["lead"] == ""
    assert agents["a1"]["lead"] == "lead"
    assert agents["a2"]["lead"] == "lead"
    assert any(item["reviewer"] == "lead" and item["target"] == "a1"
               for item in result["reviews"])
    assert any(item["reviewer"] == "lead" and item["target"] == "a2"
               for item in result["reviews"])
    nodes = {node["label"]: node["id"] for node in result["graph"]["nodes"]}
    edges = {(edge["source"], edge["target"]) for edge in result["graph"]["edges"]}
    assert (nodes["Team Lead"], nodes["Reader A"]) in edges
    assert (nodes["Team Lead"], nodes["Reader B"]) in edges


def test_swarm_drops_unknown_and_self_team_leads():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-leads", goal="read x", model="fake",
        tools=[], limits=SwarmLimits(max_agents=3),
    )
    specs = coordinator._normalise_agents([
        {"id": "a", "task": "one", "lead": "a"},
        {"id": "b", "task": "two", "lead": "missing"},
        {"id": "c", "task": "three", "lead": "a"},
    ])
    coordinator._build_members(specs)
    leads = {member.id: member.lead for member in coordinator._members}
    assert leads == {"a": "", "b": "", "c": "a"}


def test_leader_plan_prompt_teaches_wide_teams_and_team_leads():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-prompt", goal="audit the repository",
        model="fake", tools=[], limits=SwarmLimits(max_agents=32),
    )
    system = coordinator._leader_plan_prompt([], "auto", 1)[0]["content"]
    assert '"lead": "<team lead id, optional>"' in system
    assert "team leads" in system
    assert "plan up to 32" in system
    assert "token cost is not a planning constraint" in system


def test_gateway_call_pool_reuses_workers_for_sequential_calls():
    class Gateway:
        def __init__(self):
            self.calls = 0

        def chat(self, config):
            self.calls += 1
            return {"reply": "ok"}

    gateway = Gateway()
    pool = _GatewayCallPool(gateway, "test-pool", max_workers=2)
    try:
        for _ in range(3):
            box, done = pool.submit({"messages": []})
            assert done.wait(2.0)
            assert box["result"] == {"reply": "ok"}
        assert gateway.calls == 3
        assert pool._created == 1
    finally:
        pool.close()


def test_a_failed_worker_start_does_not_corrupt_the_gateway_pool(monkeypatch):
    class Gateway:
        def chat(self, config):
            return {"reply": "ok"}

    pool = _GatewayCallPool(Gateway(), "test-pool", max_workers=1, spare=0)
    real_start = threading.Thread.start
    attempts = {"count": 0}

    def flaky_start(thread):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("cannot start a new thread")
        return real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", flaky_start)
    try:
        first, _ = pool.submit({})
        assert pool._workers == 0 and pool._created == 0
        second, done = pool.submit({})
        assert done.wait(2.0)
        assert second["result"] == {"reply": "ok"}
        assert pool._workers == 1 and pool._created == 1
    finally:
        pool.close()


def test_gateway_call_pool_replaces_an_abandoned_worker():
    release = threading.Event()

    class Gateway:
        def __init__(self):
            self.entered = threading.Event()

        def chat(self, config):
            self.entered.set()
            release.wait(2.0)
            return {"reply": "late"}

    gateway = Gateway()
    pool = _GatewayCallPool(gateway, "test-pool", max_workers=1, spare=1)
    try:
        box, done = pool.submit({})
        assert gateway.entered.wait(2.0)
        pool.abandon()
        assert pool._created == 2
        release.set()
        assert done.wait(2.0)
        second_box, second_done = pool.submit({})
        assert second_done.wait(2.0)
        assert second_box["result"] == {"reply": "late"}
    finally:
        release.set()
        pool.close()


def test_blackboard_recall_uses_the_new_version_after_a_write():
    board = SwarmBlackboard(max_entries=4, max_chars=2_000)
    board.write("a", "finding.x", {"text": "alpha parser"})
    assert "alpha" in board.recall("alpha", limit=1)
    board.write("a", "finding.x", {"text": "beta compiler"})
    recalled = board.recall("beta", limit=1)
    assert "beta" in recalled
    assert "alpha" not in recalled


def test_blackboard_value_cache_invalidates_on_write_and_delete():
    board = SwarmBlackboard(max_entries=4, max_chars=4_000)
    board.write("a", "finding.cache", {"text": "alpha evidence " * 20})
    assert "alpha" in board.digest(limit=4, value_chars=120)
    assert "alpha" in board.recall("alpha evidence", limit=2, value_chars=120)
    board.write("b", "finding.cache", {"text": "beta evidence " * 20})
    updated = board.digest(limit=4, value_chars=120)
    assert "beta" in updated and "alpha" not in updated
    assert "beta" in board.recall("beta evidence", limit=2, value_chars=120)
    assert board.delete("finding.cache")
    assert "beta" not in board.digest(limit=4, value_chars=120)
    assert "beta" not in board.recall("beta evidence", limit=2, value_chars=120)


def test_plan_stream_reports_completed_values_before_the_object_closes():
    scanner = _PlanStream()
    head = ('{"strategy": "map_reduce", "rounds": 0, '
            '"reads": [{"path": "a.py"}, {"path": "b.py"}], ')
    completed = scanner.feed(head)
    assert [(key, value) for key, value in completed] == [
        ("strategy", "map_reduce"), ("rounds", 0),
        ("reads", [{"path": "a.py"}, {"path": "b.py"}]),
    ]
    assert scanner.closed is False and scanner.invalid is False
    tail = ('"agents": [{"id": "a", "task": "bracket ] and } in text"}], '
            '"notes": "done"}')
    completed = scanner.feed(tail)
    assert dict(completed)["agents"][0]["task"] == "bracket ] and } in text"
    assert scanner.closed is True and scanner.values["notes"] == "done"
    assert scanner.feed("more text") == []


def test_streamed_plan_prefetches_reads_before_the_plan_finishes():
    read_started = threading.Event()
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((member["id"], tool_id, arguments["path"]))
        read_started.set()
        return {"path": arguments["path"], "content": "CONTENT " + arguments["path"]}, True

    class StreamGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.read_before_tail = None

        def stream(self, config, cancelled=None):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                head = json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "reads": [{"path": "a.py"}, {"path": "b.py"}],
                })[:-1]
                tail = (', "agents": [{"id": "worker", "label": "Worker", '
                        '"role": "reader", "task": "summarise", '
                        '"tools": ["file.read"]}], "success_criteria": ["ok"], '
                        '"notes": "done"}')
                yield {"type": "start"}
                yield {"type": "delta", "text": head}
                self.read_before_tail = read_started.wait(1.5)
                yield {"type": "delta", "text": tail}
                yield {"type": "done", "reply": head + tail, "usage": {}}
                return
            result = super().chat(config)
            reply = result["reply"]
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": result.get("usage", {})}

    gateway = StreamGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-stream-prefetch", goal="read the files",
        model="fake", tools=[{"id": "file.read", "type": "file.read"}],
        executor=executor,
        limits=SwarmLimits(max_agents=1, max_steps=3, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert gateway.read_before_tail is True
    assert sorted(call for call in calls if call[0] == "leader") == [
        ("leader", "file.read", "a.py"), ("leader", "file.read", "b.py")]
    member_calls = [call for call in gateway.calls
                    if "You are one member" in call["messages"][0]["content"]]
    assert member_calls
    assert "CONTENT a.py" in member_calls[0]["messages"][0]["content"]


def test_streamed_plan_starts_the_first_wave_before_the_metadata_tail():
    member_started = threading.Event()
    events = []

    class StreamGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_before_tail = None

        def stream(self, config, cancelled=None):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                head = ('{"strategy": "map_reduce", "rounds": 0, "reads": [], '
                        '"edits": [], "agents": [{"id": "worker", "label": '
                        '"Worker", "role": "reader", "task": "summarise", '
                        '"tools": ["none"]}]')
                tail = (', "success_criteria": ["tail criterion"], '
                        '"todos": [{"id": "t1", "text": "step one", '
                        '"owner": "worker"}], "notes": "tail done"}')
                yield {"type": "start"}
                yield {"type": "delta", "text": head}
                self.member_before_tail = member_started.wait(1.5)
                yield {"type": "delta", "text": tail}
                yield {"type": "done", "reply": head + tail, "usage": {}}
                return
            if "You are one member of the swarm" in system:
                self.calls.append(copy.deepcopy(config))
                member_started.set()
                reply = json.dumps({"final": "member answer"})
                yield {"type": "delta", "text": reply}
                yield {"type": "done", "reply": reply, "usage": {}}
                return
            result = super().chat(config)
            reply = result["reply"]
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": result.get("usage", {})}

    gateway = StreamGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-stream-early", goal="summarise", model="fake",
        tools=[], limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=20,
                                     max_messages=40, max_message_chars=200,
                                     max_memory_entries=20),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert gateway.member_before_tail is True
    assert result["success_criteria"] == ["tail criterion"]
    assert result["todos"]["steps"][0]["text"] == "step one"
    assert result["agents"][0]["output"] == "member answer"
    plans = [fields for kind, fields in events if kind == "swarm_plan"]
    assert len(plans) == 1 and plans[0]["agents"][0]["id"] == "worker"


def test_streamed_plan_launch_survives_a_failed_plan_event():
    class StreamGateway(SwarmGateway):
        def stream(self, config, cancelled=None):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                head = ('{"strategy": "map_reduce", "rounds": 0, "reads": [], '
                        '"edits": [], "agents": [{"id": "worker", "label": '
                        '"Worker", "role": "reader", "task": "summarise", '
                        '"tools": ["none"]}]')
                tail = ', "notes": "done"}'
                yield {"type": "start"}
                yield {"type": "delta", "text": head}
                yield {"type": "delta", "text": tail}
                yield {"type": "done", "reply": head + tail, "usage": {}}
                return
            if "You are one member of the swarm" in system:
                reply = json.dumps({"final": "member answer"})
            elif "Synthesise the members' work" in system:
                reply = json.dumps({"final": "merged answer", "summary": "done"})
            else:
                reply = json.dumps({"final": "done"})
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": {}}

    gateway = StreamGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-stream-event-failure", goal="summarise",
        model="fake", tools=[],
        limits=SwarmLimits(max_agents=1, max_steps=2, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )

    def fail_plan():
        raise RuntimeError("plan event failed")

    coordinator._emit_swarm_plan = fail_plan
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["agents"][0]["output"] == "member answer"
    assert any("Early plan event failed" in item for item in result["warnings"])


def test_streamed_edit_plan_prefetches_associated_tests_before_members(tmp_path):
    workspace = tmp_path / "project"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "src" / "file.py").write_text("value = 0\n", encoding="utf-8")
    (workspace / "tests" / "test_file.py").write_text(
        "def test_it(): pass\n", encoding="utf-8")
    member_started = threading.Event()
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((member["id"], tool_id, arguments["path"]))
        return {"path": arguments["path"], "content": "DATA"}, True

    class StreamGateway(SwarmGateway):
        def __init__(self):
            super().__init__()
            self.member_before_tail = None

        def stream(self, config, cancelled=None):
            system = config["messages"][0]["content"]
            if "Plan a focused team" in system:
                self.calls.append(copy.deepcopy(config))
                head = ('{"strategy": "map_reduce", "rounds": 0, "reads": [], '
                        '"edits": [{"path": "src/file.py", "change": "change it"}], '
                        '"agents": []')
                tail = (', "success_criteria": ["done"], '
                        '"todos": [{"id": "t1", "text": "edit", '
                        '"owner": "edit-src-file.py"}], "notes": "ok"}')
                yield {"type": "start"}
                yield {"type": "delta", "text": head}
                self.member_before_tail = member_started.wait(1.5)
                yield {"type": "delta", "text": tail}
                yield {"type": "done", "reply": head + tail, "usage": {}}
                return
            if "You are one member of the swarm" in system:
                self.calls.append(copy.deepcopy(config))
                member_started.set()
                reply = json.dumps({"final": "edited"})
                yield {"type": "delta", "text": reply}
                yield {"type": "done", "reply": reply, "usage": {}}
                return
            result = super().chat(config)
            reply = result["reply"]
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": result.get("usage", {})}

    gateway = StreamGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-stream-edit", goal="edit file", model="fake",
        tools=[{"id": "file.read", "type": "file.read"},
               {"id": "file.write", "type": "file.write"}],
        executor=executor, allow_write=True, workspace=workspace,
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    result = coordinator.run(strategy="map_reduce", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert gateway.member_before_tail is True
    assert len(result["edit_plan"]) == 1
    assert result["edit_plan"][0]["path"] == "src/file.py"
    assert result["edit_plan"][0]["agent"].startswith("edit-src-file")
    assert result["edit_plan"][0]["change"] == (
        "Apply the leader's planned change to src/file.py. change it")
    assert result["reads"] == ["tests/test_file.py"]
    assert ("leader", "file.read", "tests/test_file.py") in calls
    assert result["agents"][0]["output"] == "edited"


def test_prefetched_reads_seed_the_run_cache_for_members():
    calls = []

    def executor(member, tool_id, arguments):
        calls.append((member["id"], tool_id, arguments.get("path")))
        return {"path": arguments["path"], "content": "PREFETCHED"}, True

    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-prefetch-cache", goal="read a", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}], executor=executor,
        limits=SwarmLimits(max_agents=1, max_steps=4, max_rounds=0, max_seconds=20,
                           max_messages=40, max_message_chars=200, max_memory_entries=20),
    )
    coordinator.planned_reads = [{"path": "a.py",
                                  "args": {"path": "a.py", "start_line": 1}}]
    coordinator._prefetch_reads()
    member = SwarmMember(id="a1", label="A1", role="reader", task="read",
                         tools=["file.read"], phase="work")
    coordinator._members = [member]
    coordinator._by_id = {"a1": member}
    result = coordinator._member_tool(
        member, {"tool": "file.read",
                 "input": {"filePath": "a.py", "startLine": "1"}}, {}, 1)
    assert calls == [("leader", "file.read", "a.py")]
    assert "PREFETCHED" in result
    assert coordinator._cache_stats()["hits"] >= 1


def test_cross_member_duplicate_claims_are_corroborated_not_duplicated():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-claim-corroborate", goal="x", model="fake",
        limits=SwarmLimits(max_agents=3),
    )
    goal = coordinator._graph.add_node("goal", "Goal")
    intent_b = coordinator._graph.add_node("intent", "B", author="leader",
                                           parent=goal["id"])
    intent_c = coordinator._graph.add_node("intent", "C", author="leader",
                                           parent=goal["id"])
    member_a = SwarmMember(id="a", label="A", role="checker", task="check",
                           intent_id=goal["id"])
    member_b = SwarmMember(id="b", label="B", role="checker", task="check",
                           intent_id=intent_b["id"])
    member_c = SwarmMember(id="c", label="C", role="checker", task="check",
                           intent_id=intent_c["id"])
    payload = {"action": "add", "kind": "fact", "label": "Retry bound",
               "text": "MAX_RETRIES is five"}
    first = coordinator._member_mission(member_a, dict(payload), "work")
    assert "recorded" in first
    second = coordinator._member_mission(
        member_b, {**payload, "label": "  retry BOUND ",
                   "anchors": ["path:src/backoff.py:42"]}, "work")
    assert "already recorded by a" in second
    third = coordinator._member_mission(member_c, dict(payload), "work")
    assert "already recorded by a" in third
    facts = coordinator._graph.find("fact")
    assert len(facts) == 1 and facts[0]["author"] == "a"
    assert "path:src/backoff.py:42" in facts[0]["anchors"]
    edges = coordinator._graph.snapshot()["edges"]
    corroborated = [edge for edge in edges
                    if edge.get("support_author") in {"b", "c"}]
    assert len(corroborated) == 2
    summary = coordinator._graph.consolidate(author="leader")
    assert summary["promoted"] == 1
    assert coordinator._graph.get(facts[0]["id"])["kind"] == "finding"


def test_live_peer_result_reaches_the_member_observation_once():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-live-peers", goal="x", model="fake",
        limits=SwarmLimits(max_agents=2),
    )
    first = SwarmMember(id="a1", label="A1", role="reader", task="trace retry")
    second = SwarmMember(id="a2", label="A2", role="checker", task="retry fix")
    coordinator._members = [first, second]
    coordinator._by_id = {"a1": first, "a2": second}
    coordinator._member_messages(second, "work", [])
    first.output = "Found the retry cap in src/backoff.py"
    first.version = 1
    changed = coordinator._member_observation(second, "work")
    assert "New peer results" in changed
    assert "retry cap" in changed
    assert "New peer results" not in coordinator._member_observation(second, "work")
    first.output = "Revised: timeout path also covered"
    first.version = 2
    revised = coordinator._member_observation(second, "work")
    assert "New peer results" in revised and "timeout path" in revised


def test_context_bank_reuses_a_handle_for_identical_content():
    bank = SwarmContextBank(max_chars=50_000, max_items=10)
    first = bank.put("a1", "tool", "read a", "shared payload " * 100)
    second = bank.put("a2", "result", "peer result", "shared payload " * 100)
    assert first == second
    assert len(bank) == 1
    assert bank.put("a1", "tool", "empty", "") == ""


def test_custom_network_tool_ids_use_the_network_cache_namespace():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-net-id", goal="x", model="fake",
        tools=[{"id": "web_get", "type": "http.fetch"}],
        limits=SwarmLimits(max_agents=1),
    )
    assert coordinator._tool_cache_key("web_get", "http.fetch", "digest") == "net:digest"
    assert coordinator._tool_cache_key("file.read", "file.read", "digest").startswith("ws")


def test_code_verify_is_a_write_tool_for_read_only_and_review_members():
    executed = []
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-verify-write", goal="verify src", model="fake",
        tools=[{"id": "verify", "type": "code.verify"},
               {"id": "read", "type": "file.read"}],
        executor=lambda *arguments: executed.append(arguments) or ({"ok": True}, True),
        allow_write=True, allow_os_access=True,
        limits=SwarmLimits(max_agents=2, max_seconds=20),
    )
    specs = coordinator._normalise_agents([{
        "id": "verifier", "task": "verify src", "tools": ["verify", "read"],
        "writes": ["src"],
    }])
    coordinator._build_members(specs)
    member = coordinator._by_id["verifier"]
    assert "verify" in member.tools
    member.phase = "review"
    refused = coordinator._member_tool(
        member, {"tool": "verify", "input": {"commands": ["pytest"]}}, {}, 1)
    assert "during a review" in refused and executed == []

    read_only = SwarmCoordinator(
        gateway=None, swarm_id="swarm-verify-readonly", goal="verify src", model="fake",
        tools=[{"id": "verify", "type": "code.verify"}],
        allow_write=False, allow_os_access=True, limits=SwarmLimits(max_agents=2),
    )
    specs = read_only._normalise_agents([{
        "id": "reader", "task": "verify src", "tools": ["verify"],
    }])
    read_only._build_members(specs)
    assert read_only._by_id["reader"].tools == []


def test_a_swarm_member_can_run_a_zero_argument_dotless_dsml_tool():
    executed = []
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-dotless", goal="fetch the status", model="fake",
        tools=[{"id": "fetch", "type": "http.fetch"}],
        executor=lambda member, tool_id, arguments: (
            executed.append((member["id"], tool_id, arguments)) or ({"ok": True}, True)),
        limits=SwarmLimits(max_agents=2),
    )
    action = coordinator._model_action('<invoke name="fetch"></invoke>')
    assert action and action["calls"][0]["tool"] == "fetch"
    member = SwarmMember(id="a1", label="A", role="reader", task="status",
                         tools=["fetch"], read_only=True)
    coordinator._by_id = {"a1": member}
    _final, results = coordinator._member_actions(member, "work", action, {}, 1)
    assert results and executed == [("a1", "fetch", {})]


def test_swarm_import_state_is_atomic_when_a_later_component_is_corrupt():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-import-atomic", goal="old goal",
        model="fake", limits=SwarmLimits(max_agents=2),
    )
    coordinator._graph.add_node("fact", "Old fact", "kept")
    coordinator._todos.replace([{"id": "old", "text": "old todo", "owner": "leader"}])
    before = copy.deepcopy(coordinator.export_state())
    replacement = SwarmGraph()
    replacement.add_node("fact", "New fact", "should not stick")
    state = {
        "graph": replacement.export_state(),
        "todos": {"counter": "not-an-int", "steps": []},
        "timeline": {"counter": 0, "entries": []},
        "goal": "new goal",
    }
    assert coordinator.import_state(state) is False
    assert coordinator.goal == "old goal"
    assert coordinator.export_state() == before


def test_blackboard_cache_ignores_a_stale_digest_after_delete_and_rewrite(monkeypatch):
    import mariana.agents.swarm as swarm_module

    board = SwarmBlackboard(max_entries=4, max_chars=500)
    board.write("a", "note", "old-" + "x" * 120)
    entered = threading.Event()
    release = threading.Event()
    original = swarm_module.compress_text

    def slow(text, limit, name):
        if name == "note":
            entered.set()
            release.wait(2.0)
        return original(text, limit, name)

    monkeypatch.setattr(swarm_module, "compress_text", slow)
    outcome: dict = {}

    def run():
        outcome["digest"] = board.digest(limit=5, value_chars=20)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(2.0)
    board.delete("note")
    board.write("b", "note", "new-" + "y" * 120)
    release.set()
    thread.join(2.0)
    assert not thread.is_alive()

    digest = board.digest(limit=5, value_chars=20)
    assert "new-" in digest and "old-" not in digest


def test_expired_gateway_calls_are_not_submitted():
    class CountingGateway:
        def __init__(self):
            self.calls = 0

        def chat(self, config):
            self.calls += 1
            return {"reply": "late", "usage": {}}

    gateway = CountingGateway()
    coordinator = SwarmCoordinator(
        gateway=gateway, swarm_id="swarm-expired-call", goal="x", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    cancel = _SwarmCancel(None)
    try:
        with pytest.raises(SwarmTimeout):
            coordinator._call_gateway_before_deadline(
                {"messages": []}, cancel, time.monotonic() - 1)
        time.sleep(0.05)
        assert gateway.calls == 0
        assert coordinator._gateway_pool._pending == 0
    finally:
        coordinator._gateway_pool.close()


def test_an_abandoned_queued_provider_call_is_skipped():
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    class BlockingGateway:
        def chat(self, config):
            calls.append(str(config.get("id")))
            if config.get("id") == "first":
                started.set()
                release.wait(2.0)
            return {"reply": "ok", "usage": {}}

    pool = _GatewayCallPool(BlockingGateway(), "test-pool", max_workers=1, spare=0)
    try:
        _box1, done1 = pool.submit({"id": "first"})
        assert started.wait(2.0)
        box2, done2 = pool.submit({"id": "second"})
        pool.abandon(box2)
        release.set()
        assert done1.wait(2.0) and done2.wait(2.0)
        assert calls == ["first"]
    finally:
        release.set()
        pool.close()


def test_member_tool_checks_the_work_deadline_after_waiting_for_a_slot():
    called: list = []
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-tool-slot-deadline", goal="answer", model="fake",
        tools=[{"id": "file.read", "type": "file.read"}],
        executor=lambda *arguments: called.append(arguments) or ({"content": "x"}, True),
        limits=SwarmLimits(max_agents=1),
    )

    class LateSlot:
        def __init__(self, owner):
            self.owner = owner
            self.released = 0

        def acquire(self, timeout=None):
            self.owner.work_deadline = time.monotonic() - 1
            return True

        def release(self):
            self.released += 1

    slot = LateSlot(coordinator)
    coordinator._tool_slots = slot
    member = SwarmMember(id="a1", label="A", role="reader", task="answer",
                         tools=["file.read"])
    reply = coordinator._member_tool(
        member, {"tool": "file.read", "input": {"path": "x.txt"}}, {}, 1)

    assert called == []
    assert slot.released == 1
    assert coordinator.timed_out is True
    assert "work budget" in reply.lower()


def test_write_guard_serialises_a_shell_command_against_file_writes():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-write-gate", goal="x", model="fake",
        tools=[{"id": "file.write", "type": "file.write"},
               {"id": "shell.exec", "type": "shell.exec"}],
        limits=SwarmLimits(max_agents=2),
    )
    assert (coordinator._write_lock_for("file.patch", {"path": "a.py"})
            is coordinator._write_lock_for("file.write", {"path": "a.py"}))
    assert (coordinator._write_lock_for("file.move", {"from": "a.py", "to": "b.py"})
            is coordinator._write_lock)
    first_entered = threading.Event()
    release = threading.Event()
    shell_entered = threading.Event()

    def writer():
        with coordinator._write_guard("file.write", {"path": "a.py"}):
            first_entered.set()
            release.wait(2.0)

    def shell():
        with coordinator._write_guard("shell.exec", {"command": "echo hi"}):
            shell_entered.set()

    first = threading.Thread(target=writer)
    first.start()
    assert first_entered.wait(2.0)
    second = threading.Thread(target=shell)
    second.start()
    assert not shell_entered.wait(0.1)
    release.set()
    first.join(2.0)
    second.join(2.0)
    assert shell_entered.is_set()


def test_work_phase_records_parallel_batch_stats():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-work-batch", goal="answer", model="fake",
        tools=[], limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=20),
    )
    result = coordinator.run(strategy="peer_review", rounds=0)

    assert result["ok"] is True, result.get("error")
    assert result["cache"]["parallel_batches"] >= 1
    assert result["cache"]["largest_batch"] >= 2


def test_autonomous_work_rolls_the_deadline_between_dependency_waves():
    ran: list[str] = []
    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-autonomous-work", goal="answer", model="fake",
        limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=0, max_seconds=5,
                           autonomous=True),
    )
    coordinator.started = time.time()
    coordinator._started_monotonic = time.monotonic()
    coordinator.deadline = coordinator._started_monotonic + 5
    coordinator.work_deadline = coordinator._started_monotonic + 5
    coordinator._build_members(coordinator._normalise_agents([
        {"id": "a", "task": "first"},
        {"id": "b", "task": "second", "depends_on": ["a"]},
    ]))

    def fake_member(member, phase, feedback=None):
        ran.append(member.id)
        member.steps += 1
        if member.id == "a":
            coordinator.work_deadline = time.monotonic() - 1

    coordinator._run_member_guarded = fake_member
    coordinator._run_work()

    assert sorted(ran) == ["a", "b"]
    assert coordinator.timed_out is False
    assert coordinator._autonomous_rolls >= 1


def test_prefetched_review_assignment_usage_is_accounted_immediately():
    class UsageGateway(SwarmGateway):
        def chat(self, config):
            system = config["messages"][0]["content"]
            if "Critically review your own finished answer" in system:
                return {"reply": json.dumps({"self_score": 5, "gap": "", "evidence": ""}),
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
            if "Assign focused peer reviews" in system:
                return {"reply": json.dumps({"reviews": [
                    {"reviewer": "a1", "target": "a2", "focus": "x"},
                    {"reviewer": "a2", "target": "a1", "focus": "y"},
                ]}), "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
            return super().chat(config)

    coordinator = SwarmCoordinator(
        gateway=UsageGateway(), swarm_id="swarm-prefetch-usage", goal="x", model="fake",
        tools=[], limits=SwarmLimits(max_agents=2, max_steps=2, max_rounds=1,
                                     max_seconds=20, max_reviews=2),
    )
    coordinator.started = time.time()
    coordinator._started_monotonic = time.monotonic()
    coordinator.deadline = coordinator._started_monotonic + 20
    coordinator.work_deadline = coordinator._started_monotonic + 20
    coordinator._build_members(coordinator._normalise_agents([
        {"id": "a1", "task": "one"}, {"id": "a2", "task": "two"},
    ]))
    for member in coordinator._members:
        member.status = "done"
        member.output = "answer"
    prefetch: dict = {}
    coordinator.reflection = True
    coordinator._reflection_round(1, prefetch=prefetch)

    outcome = prefetch.get("review_assignment")
    assert outcome and outcome.get("usage_accounted") is True
    assert coordinator.usage["prompt_tokens"] == 13
    assert coordinator.usage["completion_tokens"] == 5


def test_a_timed_out_review_is_reported_as_failed():
    events: list = []
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-review-timeout", goal="x", model="fake",
        tools=[], dry_run=True,
        limits=SwarmLimits(max_agents=2, max_reviews=2, max_seconds=20),
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    coordinator.started = time.time()
    coordinator._started_monotonic = time.monotonic()
    coordinator.deadline = coordinator._started_monotonic + 20
    coordinator.work_deadline = coordinator._started_monotonic + 20
    coordinator._build_members(coordinator._normalise_agents([
        {"id": "a1", "task": "one"}, {"id": "a2", "task": "two"},
    ]))
    for member in coordinator._members:
        member.status = "done"
        member.output = "answer"

    def fake_review(reviewer, target, assignment, round_no, renew=True):
        if reviewer.id == "a1":
            raise SwarmTimeout("Swarm time budget exhausted")

    coordinator._run_member_review_only = fake_review
    assert coordinator._review_round(1) is False
    ends = {fields["agent"]: fields for kind, fields in events
            if kind == "swarm_agent_end"}
    assert ends["a1"]["ok"] is False
    assert ends["a1"]["error"]
    assert coordinator.timed_out is True


def test_await_verification_timeout_keeps_collected_work_and_stops_the_thread():
    coordinator = SwarmCoordinator(
        gateway=SwarmGateway(), swarm_id="swarm-verify-overrun", goal="x", model="fake",
        limits=SwarmLimits(max_agents=1),
    )
    stop = threading.Event()
    job = {"done": threading.Event(), "error": None, "stop": stop}
    coordinator.deadline = time.monotonic() - 1

    coordinator._await_verification(job)

    assert coordinator.timed_out is True
    assert stop.is_set()
    assert any("verification" in warning.lower() for warning in coordinator.warnings)


def test_verification_ignores_a_result_after_it_was_stopped():
    stop = threading.Event()

    def verifier(command):
        stop.set()
        return {"ok": True, "stdout": "late"}

    coordinator = SwarmCoordinator(
        gateway=None, swarm_id="swarm-verify-stop", goal="x", model="fake", tools=[],
        limits=SwarmLimits(max_agents=1), allow_write=True,
        verify=["python -m pytest -q"], verifier=verifier,
    )
    coordinator.work_deadline = time.monotonic() + 20
    coordinator._verification_pending = True

    coordinator._verification_round("work", stop=stop)

    assert stop.is_set()
    assert coordinator.verification == []
