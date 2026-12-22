"""The swarm mission ledger: exploration graph, worker traces and todolist."""

from __future__ import annotations

import pytest

from mariana.agents.mission import (
    MEMBER_NODE_KINDS, SwarmGraph, SwarmTimeline, SwarmTodos, SwarmTrace, mission_report,
    mission_snapshot,
)


def test_graph_claim_lookup_requires_an_exact_attributed_match():
    graph = SwarmGraph()
    first = graph.add_node("finding", "Bound applied", "MAX_RETRIES caps the loop",
                           author="fixer")
    match = graph.find_claim("finding", "Bound applied", "MAX_RETRIES caps the loop",
                             author="fixer")
    assert match and match["id"] == first["id"]
    assert graph.find_claim("finding", "Bound applied", "MAX_RETRIES caps the loop",
                            author="other") is None
    assert graph.find_claim("finding", "Bound applied", "a different claim",
                            author="fixer") is None
    assert graph.find_claim("fact", "Bound applied", "MAX_RETRIES caps the loop",
                            author="fixer") is None


def test_graph_records_lineage_anchors_and_coverage():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "ship the feature", status="active")
    intent = graph.add_node("intent", "Inspect", "read the parser", status="active",
                            parent=goal["id"], edge_kind="spawns",
                            anchors="path:src/parser.py")
    graph.anchor(intent["id"], "path:src/parser.py")
    graph.anchor(intent["id"], "tool:file.read")
    graph.anchor(intent["id"], "path:src/parser.py")
    fact = graph.add_node("fact", "Parser result", "the parser is recursive",
                          status="done", parent=intent["id"], edge_kind="yields")

    snapshot = graph.snapshot()
    assert snapshot["counts"]["intents"] == 1
    assert snapshot["counts"]["facts"] == 1
    assert snapshot["counts"]["anchors"] == 2
    assert snapshot["counts"]["files"] == 1
    assert snapshot["counts"]["tools"] == 1
    assert any(edge["kind"] == "spawns" for edge in snapshot["edges"])
    assert any(edge["kind"] == "yields" for edge in snapshot["edges"])
    assert graph.get(fact["id"])["anchors"] == []

    digest = graph.digest()
    assert "1 intents" in digest
    assert "src/parser.py" in digest


def test_graph_add_node_update_applies_anchors_and_lineage():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal")
    intent = graph.add_node("intent", "Inspect", parent=goal["id"])
    updated = graph.add_node("fact", "Updated label", status="active",
                             node_id=intent["id"], anchors=["path:src/a.py"],
                             parent=goal["id"], edge_kind="related")
    assert updated["id"] == intent["id"] and updated["status"] == "active"
    assert "path:src/a.py" in updated["anchors"]
    kinds = {edge["kind"] for edge in graph.snapshot()["edges"]
             if edge["source"] == goal["id"] and edge["target"] == intent["id"]}
    assert kinds == {"spawns", "related"}

    custom = graph.add_node("fact", "Custom", node_id="custom-id")
    assert custom["id"] == "custom-id"
    generated = graph.add_node("fact", "Generated")
    assert generated["id"] != "custom-id"
    assert len({node["id"] for node in graph.snapshot()["nodes"]}) == len(graph)


def test_graph_evicts_old_nodes_and_their_edges_without_losing_the_goal():
    graph = SwarmGraph(max_nodes=4, max_edges=8, max_anchors=8)
    goal = graph.add_node("goal", "Goal", "stay")
    first = graph.add_node("intent", "First", status="open", parent=goal["id"])
    graph.anchor(first["id"], "path:first.py")
    for index in range(6):
        graph.add_node("fact", f"Fact {index}", author="a1", parent=first["id"],
                       edge_kind="yields")
    assert len(graph) == 4
    snapshot = graph.snapshot()
    assert any(node["kind"] == "goal" for node in snapshot["nodes"])
    assert all(node["id"] != first["id"] for node in snapshot["nodes"])
    assert all(edge["source"] != first["id"] for edge in snapshot["edges"])
    assert "path:first.py" not in {anchor["ref"] for anchor in snapshot["anchors"]}


def test_only_the_first_goal_is_protected_from_eviction():
    graph = SwarmGraph(max_nodes=4)
    anchor = graph.add_node("goal", "Run goal")
    for index in range(10):
        graph.add_node("goal", f"Extra goal {index}")
    graph.add_node("fact", "Important fact")

    nodes = graph.snapshot()["nodes"]
    assert any(node["id"] == anchor["id"] for node in nodes)
    assert any(node["kind"] == "fact" for node in nodes)
    assert sum(1 for node in nodes if node["kind"] == "goal") <= 3


def test_graph_frontier_prioritises_open_hints_and_intents():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal")
    graph.add_node("intent", "Done intent", status="done", parent=goal["id"])
    graph.add_node("intent", "Open intent", status="open", parent=goal["id"])
    graph.add_node("intent", "Blocked intent", status="blocked", parent=goal["id"])
    graph.add_node("hint", "Open hint", "missing proof", status="open")
    graph.add_node("hint", "Blocked hint", "the reader failed", status="blocked")
    graph.add_node("hint", "Closed hint", "already handled", status="dismissed")
    labels = [node["label"] for node in graph.frontier(limit=5)]
    assert "Open hint" in labels
    assert "Open intent" in labels
    assert "Blocked hint" in labels
    assert "Done intent" not in labels
    assert "Blocked intent" not in labels
    assert "Closed hint" not in labels

    digest = graph.digest(limit=8)
    assert "Blocked hint" in digest and "Blocked intent" in digest
    counts = graph.coverage()
    assert counts["blocked_intents"] == 1 and counts["blocked_hints"] == 1


def test_trace_snippets_are_reused_across_search_and_list():
    trace = SwarmTrace(max_entries=8)
    trace.record("reader", "file.read", {"path": "src/a.py"},
                 "noise line\nparser.py line 42 raises ParseError", step=1)
    rows = trace.search("ParseError")
    listed = trace.list(limit=1)
    assert rows and rows[0]["snippet"] == listed[0]["snippet"]
    assert "ParseError" in rows[0]["snippet"]


def test_trace_search_is_bounded_and_never_returns_the_callers_own_steps():
    trace = SwarmTrace(max_entries=3, max_chars=200)
    trace.record("reader", "file.read", {"path": "src/parser.py"},
                 "parser.py line 42 raises ParseError", phase="work", step=1)
    trace.record("checker", "file.search", {"query": "ParseError"},
                 "src/parser.py:42: raise ParseError", phase="work", step=2)
    trace.record("reader", "file.read", {"path": "README.md"}, "usage notes", step=3)
    trace.record("writer", "file.write", {"path": "out.txt"}, "wrote out.txt", step=4)

    assert len(trace) == 3
    results = trace.search("ParseError", exclude_member="reader")
    assert [row["member"] for row in results] == ["checker"]
    assert "src/parser.py" in results[0]["snippet"]

    detail = trace.get(results[0]["id"])
    assert detail[0]["tool"] == "file.search"
    assert "ParseError" in detail[0]["result"]

    assert trace.search("ParseError", member="reader") == []
    assert trace.search("nothing-matches") == []


def test_todos_preserve_status_and_release_dependants_in_order():
    todos = SwarmTodos(limit=8)
    todos.replace([
        {"id": "inspect", "text": "Inspect the parser", "status": "active", "owner": "reader"},
        {"id": "fix", "text": "Fix the parser", "owner": "writer", "depends_on": ["inspect"]},
    ])
    assert todos.mark_owner("reader", "done", evidence="parser.py:42") is True
    snapshot = todos.snapshot()
    assert snapshot["done"] == 1
    assert snapshot["frontier"] == ["fix"]
    assert "parser.py:42" in todos.digest()

    todos.replace([
        {"id": "inspect", "text": "Inspect the parser", "status": "pending"},
        {"id": "fix", "text": "Fix the parser", "owner": "writer", "depends_on": ["inspect"]},
    ])
    assert todos.snapshot()["done"] == 0
    assert todos.frontier()[0]["id"] == "inspect"

    todos.set_status("inspect", "done")
    assert [step["id"] for step in todos.frontier()] == ["fix"]


def test_dropping_a_completed_prerequisite_releases_its_dependants():
    todos = SwarmTodos()
    todos.replace([
        {"id": "inspect", "text": "Inspect", "status": "done"},
        {"id": "fix", "text": "Fix", "depends_on": ["inspect"]},
    ])
    assert todos.frontier()[0]["id"] == "fix"

    todos.replace([{"id": "fix", "text": "Fix", "depends_on": ["inspect"]}])
    assert todos.snapshot()["steps"][0]["depends_on"] == []
    assert [step["id"] for step in todos.frontier()] == ["fix"]


def test_todos_drop_unknown_statuses_and_duplicate_ids():
    todos = SwarmTodos()
    steps = todos.replace([
        {"id": "a", "text": "First", "status": "invented"},
        {"id": "a", "text": "Duplicate"},
        "Third",
    ])
    assert [step["status"] for step in steps] == ["pending", "pending", "pending"]
    assert [step["text"] for step in steps] == ["First", "Duplicate", "Third"]
    assert len({step["id"] for step in steps}) == 3


def test_graph_searches_neighbourhoods_and_reports_contributors():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "ship it")
    criterion = graph.add_node("criterion", "Evidence is cited", status="open",
                                parent=goal["id"])
    intent = graph.add_node("intent", "Inspect", "read the parser", author="reader",
                            parent=goal["id"])
    fact = graph.add_node("fact", "Parser proof", "line 42 raises ParseError",
                          author="reader", status="done", parent=intent["id"],
                          edge_kind="yields", anchors=["path:src/parser.py"])

    found = graph.search("ParseError", kinds=["fact"])
    assert [node["id"] for node in found] == [fact["id"]]
    assert graph.search("ParseError", kinds="fact")[0]["id"] == fact["id"]
    assert graph.search("ParseError", kinds="FACT")[0]["id"] == fact["id"]
    assert graph.search("ParseError", kinds=7) == []
    assert graph.search("path:src/parser.py", kinds=["criterion"]) == []

    hood = graph.neighborhood(intent["id"], depth=1)
    assert {node["id"] for node in hood["nodes"]} >= {intent["id"], goal["id"], fact["id"]}
    assert any(edge["source"] == intent["id"] and edge["target"] == fact["id"]
               for edge in hood["edges"])

    contributors = {row["author"]: row for row in graph.contributors()}
    assert contributors["reader"]["facts"] == 1
    assert contributors["reader"]["intents"] == 1
    assert contributors["(unattributed)"]["criteria"] == 1
    assert contributors["(unattributed)"]["goals"] == 1

    counts = graph.coverage()
    assert counts["criteria"] == 1 and counts["open_criteria"] == 1
    assert counts["contributors"] == 1
    digest = graph.digest()
    assert "Criteria: 0/1 met" in digest
    assert criterion["id"] in digest and intent["id"] in digest
    graph.set_status(criterion["id"], "done")
    assert graph.coverage()["met_criteria"] == 1


def test_a_small_graph_snapshot_keeps_the_goal_and_criteria():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal")
    criterion = graph.add_node("criterion", "Criterion", parent=goal["id"])
    blocked = graph.add_node("intent", "Blocked intent", status="blocked")
    for index in range(8):
        graph.add_node("fact", f"Fact {index}")

    snapshot = graph.snapshot(node_limit=3)
    ids = {node["id"] for node in snapshot["nodes"]}
    assert goal["id"] in ids and criterion["id"] in ids
    assert snapshot["criteria"][0]["id"] == criterion["id"]

    exact = graph.snapshot(node_limit=2)
    assert len(exact["nodes"]) == 2  # goal + criterion already fill the room
    assert {node["id"] for node in exact["nodes"]} == {goal["id"], criterion["id"]}

    roomy = graph.snapshot(node_limit=4)
    assert blocked["id"] in {node["id"] for node in roomy["nodes"]}


def test_todos_claim_block_and_progress_rank_by_priority():
    todos = SwarmTodos(limit=8)
    todos.replace([
        {"id": "a", "text": "Design", "priority": 9},
        {"id": "b", "text": "Implement", "depends_on": ["a"], "priority": 1},
        {"id": "c", "text": "Verify", "priority": 7},
    ])
    progress = todos.progress()
    assert progress["frontier"] == ["a", "c"]
    assert progress["next"]["id"] == "a"
    assert progress["percent"] == 0

    claimed = todos.claim("c", "checker")
    assert claimed["status"] == "active" and claimed["owner"] == "checker"
    assert todos.claim("c", "writer") is None
    assert todos.claim("b", "writer") is None  # its prerequisite is still pending
    assert todos.block("c", "needs credentials") is True
    blocked = {step["id"]: step for step in todos.blocked()}
    assert blocked["c"]["blocked_reason"] == "needs credentials"
    assert blocked["b"]["waiting_on"] == ["a"]

    assert todos.complete("a", "design.md:1") is True
    assert todos.claim("b", "writer")["status"] == "active"
    progress = todos.progress()
    assert progress["done"] == 1
    assert progress["frontier"] == ["b"]
    assert progress["next"]["id"] == "b"
    owners = {row["owner"]: row for row in progress["owners"]}
    assert owners["checker"]["blocked"] == 1
    assert "design.md:1" in todos.digest()
    assert [step["id"] for step in todos.search("credentials")] == ["c"]


def test_claim_next_skips_another_members_active_step():
    todos = SwarmTodos(limit=8)
    todos.replace([
        {"id": "a", "text": "A", "status": "active", "owner": "reader"},
        {"id": "b", "text": "B", "priority": 8},
    ])
    claimed = todos.claim_next("writer")
    assert claimed["id"] == "b" and claimed["owner"] == "writer"
    assert todos.claim_next("writer")["id"] == "b"  # its own active step is reusable


def test_todos_break_cycles_and_add_only_appends():
    todos = SwarmTodos(limit=6)
    todos.replace([
        {"id": "a", "text": "A", "depends_on": ["b"]},
        {"id": "b", "text": "B", "depends_on": ["a"]},
    ])
    steps = {step["id"]: step for step in todos.snapshot()["steps"]}
    assert not ("b" in steps["a"]["depends_on"] and "a" in steps["b"]["depends_on"])
    assert todos.frontier()

    added = todos.add([{"id": "x", "text": "X"}, {"text": "Y"}])
    assert [step["id"] for step in added] == ["a", "b", "x", "t1"]
    assert len(todos.add(["X"])) == 4  # a duplicate text is not appended twice
    assert [step["text"] for step in todos.snapshot()["steps"]].count("X") == 1
    assert len(todos) == 4


def test_generated_todo_ids_never_collide_with_explicit_ids():
    todos = SwarmTodos(limit=6)
    steps = todos.replace([
        {"id": "t1", "text": "Explicit"},
        {"text": "Generated"},
        {"id": "t1", "text": "Duplicate id"},
    ])
    ids = [step["id"] for step in steps]
    assert len(ids) == len(set(ids)) == 3
    assert ids[0] == "t1" and ids[1] != "t1" and ids[2] != "t1"


def test_todo_ids_and_owners_are_canonical_so_references_match():
    todos = SwarmTodos(limit=8)
    todos.replace([
        {"id": "Step One", "text": "First", "owner": "Agent One"},
        {"id": "Step Two", "text": "Second", "depends_on": ["Step One"],
         "owner": "Agent One"},
    ])
    steps = todos.snapshot()["steps"]
    assert [step["id"] for step in steps] == ["step-one", "step-two"]
    assert steps[0]["owner"] == "agent-one"
    assert steps[1]["depends_on"] == ["step-one"]

    claimed = todos.claim("Step One", "Agent One")
    assert claimed and claimed["id"] == "step-one"
    assert claimed["owner"] == "agent-one"
    assert todos.complete("Step One", "src/a.py:1")
    assert todos.mark_owner("Agent One", "done")
    assert all(step["status"] == "done" for step in todos.snapshot()["steps"])
    assert todos.prune_owners(["Agent One"]) == 0


def test_appended_todos_do_not_inherit_state_from_a_same_text_step():
    todos = SwarmTodos(limit=8)
    todos.replace([{"id": "done-1", "text": "Verify parser", "status": "done",
                    "owner": "leader", "evidence": "src/parser.py:42",
                    "priority": 9}])

    steps = todos.add([{"id": "new-1", "text": "Verify parser"},
                       {"id": "done-1", "text": "Verify parser"}])
    by_id = {step["id"]: step for step in steps}
    assert by_id["done-1"]["status"] == "done"
    assert by_id["done-1"]["owner"] == "leader"
    assert by_id["done-1"]["priority"] == 9

    fresh = [step for step in steps if step["id"] != "done-1"]
    assert len(fresh) == 2
    for step in fresh:
        assert step["text"] == "Verify parser"
        assert step["status"] == "pending"
        assert step["owner"] == "" and step["evidence"] == ""
        assert step["priority"] == 5
    assert todos.progress()["done"] == 1


def test_graph_snapshot_clamps_an_impossible_edge_limit():
    graph = SwarmGraph(max_nodes=8, max_edges=32)
    nodes = [graph.add_node("fact", f"Fact {index}") for index in range(5)]
    for source in nodes:
        for target in nodes:
            if source["id"] != target["id"]:
                graph.add_edge(source["id"], target["id"])

    snapshot = graph.snapshot(node_limit=8, edge_limit=-2)
    assert len(snapshot["edges"]) == 1


def test_graph_consolidation_leaves_no_edge_to_a_merged_node():
    """A redirect whose target edge already exists must still drop the old key."""
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "confirm the parser")
    first = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                           author="reader-a", parent=goal["id"])
    second = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                            author="reader-b", parent=goal["id"])
    other = graph.add_node("finding", "Parser verified", "checked by hand",
                           author="reviewer", parent=goal["id"])
    graph.add_edge(first["id"], other["id"], "related")
    graph.add_edge(second["id"], other["id"], "related")

    assert graph.consolidate(author="leader")["merged"] == 1

    snapshot = graph.snapshot(edge_limit=200)
    live = {node["id"] for node in snapshot["nodes"]}
    assert all(edge["source"] in live and edge["target"] in live
               for edge in snapshot["edges"])
    # coverage counts stored edges, so it must match the live edges exactly.
    assert graph.coverage()["edges"] == len(snapshot["edges"])


def test_consolidation_keeps_redirected_edge_metadata():
    """Redirecting an edge off a merged duplicate preserves its label and support."""
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "confirm the parser")
    first = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                           author="reader-a", parent=goal["id"])
    second = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                            author="reader-b", parent=goal["id"])
    finding = graph.add_node("finding", "Parser confirmed", "verified",
                             author="reviewer", parent=goal["id"])
    other = graph.add_node("finding", "Related symptom", "seen too",
                           author="reviewer", parent=goal["id"])
    assert graph.corroborate(finding["id"], "reader-b", parent=second["id"],
                             edge_kind="proves")
    assert graph.add_edge(second["id"], other["id"], "related",
                          label="same root cause")

    assert graph.consolidate(author="leader")["merged"] == 1

    edges = {(edge["source"], edge["target"], edge["kind"]): edge
             for edge in graph.snapshot(edge_limit=200)["edges"]}
    support = edges[(first["id"], finding["id"], "proves")]
    assert support.get("support_author") == "reader-b"
    labelled = edges[(first["id"], other["id"], "related")]
    assert labelled["label"] == "same root cause"


def test_consolidation_keeps_corroboration_when_redirected_edges_collide():
    """An existing unsupported edge must gain the duplicate edge's support author."""
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "confirm the parser")
    first = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                           author="reader-a", parent=goal["id"])
    second = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                            author="reader-b", parent=goal["id"])
    finding = graph.add_node("finding", "Parser confirmed", "verified",
                             author="reviewer", parent=goal["id"])
    assert graph.add_edge(first["id"], finding["id"], "proves")
    assert graph.corroborate(finding["id"], "reader-b", parent=second["id"],
                             edge_kind="proves")

    assert graph.consolidate(author="leader")["merged"] == 1

    edges = {(edge["source"], edge["target"], edge["kind"]): edge
             for edge in graph.snapshot(edge_limit=200)["edges"]}
    assert edges[(first["id"], finding["id"], "proves")].get(
        "support_author") == "reader-b"


def test_non_numeric_round_and_step_values_do_not_crash_the_ledger():
    graph = SwarmGraph()
    node = graph.add_node("fact", "Claim", "evidence", round_no=float("inf"))
    assert node["round"] == 0
    assert graph.update(node["id"], round_no="not-a-number") is True
    graph.add_node("fact", "Dup", "same", author="a")
    graph.add_node("fact", "Dup", "same", author="b")
    assert graph.consolidate(round_no=float("inf"))["merged"] == 1

    trace = SwarmTrace()
    entry = trace.record("reader", "file.read", {}, "ok",
                         round_no=float("inf"), step="abc")
    assert entry["round"] == 0 and entry["step"] == 0
    timeline = SwarmTimeline()
    event = timeline.record("note", "something happened", round_no=float("inf"))
    assert event["round"] == 0


def test_frontier_lists_intents_first_and_keeps_them_when_truncated():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal")
    graph.add_node("intent", "Open intent", status="open", parent=goal["id"])
    for index in range(5):
        graph.add_node("hint", f"Hint {index}", f"issue {index}", status="open")

    labels = [node["label"] for node in graph.frontier(limit=3)]
    assert labels == ["Open intent", "Hint 3", "Hint 4"]
    assert [node["label"] for node in graph.frontier(limit=10)][0] == "Open intent"


def test_a_phase_imposed_block_is_cleared_by_a_later_successful_phase():
    """Only an explicit blocker (with a reason) outlives a member's next phase."""
    todos = SwarmTodos(limit=6)
    todos.replace([{"id": "work", "text": "Work", "owner": "reader"}])
    assert todos.mark_owner("reader", "active") is True
    assert todos.mark_owner("reader", "blocked") is True
    blocked = todos.snapshot()["steps"][0]
    assert blocked["status"] == "blocked" and blocked["blocked_reason"] == ""

    assert todos.mark_owner("reader", "done", evidence="src/a.py:1") is True
    step = todos.snapshot()["steps"][0]
    assert step["status"] == "done"
    assert step["evidence"] == "src/a.py:1"


def test_member_completion_keeps_an_explicit_blocker():
    todos = SwarmTodos(limit=6)
    todos.replace([{"id": "risky", "text": "Risky audit", "owner": "reader",
                    "status": "active"}])
    assert todos.block("risky", "historical logs are inconclusive") is True
    assert todos.mark_owner("reader", "done", evidence="made-up") is False
    assert todos.mark_owner("reader", "active") is False
    step = todos.snapshot()["steps"][0]
    assert step["status"] == "blocked"
    assert step["blocked_reason"] == "historical logs are inconclusive"
    assert step["evidence"] == ""


def test_a_done_todo_is_not_reopened_or_blocked_by_a_later_phase():
    todos = SwarmTodos(limit=6)
    todos.replace([{"id": "work", "text": "Work", "owner": "reader",
                    "status": "active"}])
    assert todos.mark_owner("reader", "done", evidence="src/a.py:1") is True
    assert todos.mark_owner("reader", "active") is False
    assert todos.mark_owner("reader", "blocked", evidence="revision failed") is False
    assert todos.mark_owner("reader", "pending") is False
    step = todos.snapshot()["steps"][0]
    assert step["status"] == "done"
    assert step["evidence"] == "src/a.py:1"
    assert step["blocked_reason"] == ""


def test_timeline_is_bounded_deduplicated_and_digested():
    timeline = SwarmTimeline(limit=8)
    assert timeline.record("todo", "claimed t1", actor="reader", round_no=1)
    assert timeline.record("todo", "claimed t1", actor="reader", round_no=2) is None
    for index in range(12):
        timeline.record("node", f"node {index}", actor="reader")

    assert len(timeline) == 8
    stats = timeline.stats()
    assert stats["recorded"] == 13 and stats["capacity"] == 8
    assert stats["kinds"]["node"] == 12
    assert "node 11" in timeline.digest()
    assert timeline.list(limit=2, kinds=["node"])[-1]["text"] == "node 11"
    assert timeline.list(kinds=7) == []
    assert len(timeline.snapshot(limit=2)["entries"]) == 2


def test_trace_reports_agent_and_tool_stats_and_filters():
    trace = SwarmTrace(max_entries=6, max_chars=300)
    trace.record("reader", "file.read", {"path": "src/parser.py"},
                 "line 42 raises ParseError", phase="work", round_no=1, step=1)
    trace.record("reader", "file.read", {"path": "missing.py"},
                 "no such file", ok=False, phase="work", round_no=1, step=2)
    trace.record("checker", "file.search", {"query": "ParseError"},
                 "src/parser.py:42: raise ParseError", phase="review",
                 round_no=2, step=3)

    agents = {row["member"]: row for row in trace.agents()}
    assert agents["reader"]["entries"] == 2 and agents["reader"]["failed"] == 1
    assert agents["checker"]["rounds"] == 1
    tools = {row["tool"]: row for row in trace.tools()}
    assert tools["file.read"]["calls"] == 2 and tools["file.read"]["failed"] == 1
    stats = trace.stats()
    assert stats["failures"] == 1 and stats["tools"] == 2 and stats["rounds"] == 2

    assert trace.search("ParseError", tool="file.read")[0]["member"] == "reader"
    assert {row["member"] for row in trace.search("ParseError", ok=True)} == {
        "reader", "checker"}
    assert trace.search("ParseError", phase="work", round_no=1)
    assert trace.search("ParseError", tool="file.search", exclude_member="checker") == []


def test_trace_term_index_trimming_is_bounded_and_safe():
    trace = SwarmTrace(max_entries=10, max_chars=2_000, max_terms=20)
    for index in range(5):
        result = " ".join(f"unique{index}word{part}" for part in range(20))
        trace.record("reader", "file.read", {"path": f"file{index}.py"}, result)
    stats = trace.stats()
    assert stats["entries"] == 5
    assert 0 < stats["terms"] <= 20
    assert trace.search("unique4word19")


def test_trace_get_ignores_malformed_ids():
    trace = SwarmTrace()
    entry = trace.record("reader", "file.read", {"path": "a.py"}, "line 1")
    assert trace.get(7) == []
    assert trace.get({"bad": "shape"}) == []
    found = trace.get([{"bad": "shape"}, entry["id"]], limit=5)
    assert [row["id"] for row in found] == [entry["id"]]


def test_prune_owners_releases_steps_assigned_to_unknown_members():
    todos = SwarmTodos(limit=6)
    todos.replace([
        {"id": "ghost", "text": "Ghost work", "owner": "nobody"},
        {"id": "real", "text": "Real work", "owner": "a1"},
    ])
    assert todos.prune_owners({"a1"}) == 1
    steps = {step["id"]: step for step in todos.snapshot()["steps"]}
    assert steps["ghost"]["owner"] == ""
    assert steps["real"]["owner"] == "a1"
    assert todos.prune_owners("a1") == 0
    assert todos.prune_owners(7) == 0


def test_priority_zero_sorts_below_the_default_priority():
    todos = SwarmTodos(limit=6)
    todos.replace([
        {"id": "low", "text": "Low", "priority": 0},
        {"id": "default", "text": "Default"},
        {"id": "high", "text": "High", "priority": 9},
    ])
    assert [step["id"] for step in todos.frontier()] == ["high", "default", "low"]
    assert todos.progress()["next"]["id"] == "high"


def test_todos_progress_next_is_none_when_only_unready_work_remains():
    todos = SwarmTodos(limit=6)
    todos.replace([
        {"id": "a", "text": "A"},
        {"id": "b", "text": "B", "status": "active", "depends_on": ["a"]},
    ])
    progress = todos.progress()
    assert progress["frontier"] == ["a"]
    assert progress["next"]["id"] == "a"

    todos.set_status("a", "blocked", reason="waiting")
    progress = todos.progress()
    assert progress["frontier"] == []
    assert progress["next"] is None
    assert {step["id"] for step in progress["blocked"]} == {"a", "b"}


def test_members_cannot_manufacture_success_criteria():
    assert "criterion" not in MEMBER_NODE_KINDS
    assert {"fact", "finding", "hint"} <= MEMBER_NODE_KINDS


def test_claiming_an_explicitly_blocked_step_is_refused():
    todos = SwarmTodos(limit=6)
    todos.replace([{"id": "risky", "text": "Risky audit", "owner": "reader",
                    "status": "active"}])
    assert todos.block("risky", "needs credentials") is True

    assert todos.claim("risky", "reader") is None
    step = todos.snapshot()["steps"][0]
    assert step["status"] == "blocked"
    assert step["blocked_reason"] == "needs credentials"
    assert step["owner"] == "reader"


def test_consolidation_does_not_merge_texts_that_differ_after_200_chars():
    graph = SwarmGraph()
    prefix = "stack trace: " + "x" * 300
    first = graph.add_node("fact", "Parser error", prefix + " A", author="reader-a")
    second = graph.add_node("fact", "Parser error", prefix + " B", author="reader-b")

    summary = graph.consolidate(author="leader")

    assert summary["merged"] == 0
    fact_ids = {node["id"] for node in graph.find("fact")}
    assert {first["id"], second["id"]} <= fact_ids


def test_graph_consolidation_merges_duplicates_and_links_edges():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "confirm the parser")
    fact1 = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                           author="reader-a", parent=goal["id"])
    graph.anchor(fact1["id"], "path:src/parser.py:42")
    fact2 = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                           author="reader-b", parent=goal["id"])
    graph.anchor(fact2["id"], "path:src/parser.py")
    graph.anchor(fact2["id"], "tool:file.read")

    summary = graph.consolidate(author="leader")
    assert summary["merged"] == 1
    remaining = [n for n in graph.snapshot()["nodes"] if n["kind"] == "fact"]
    assert len(remaining) == 1
    remaining_node = remaining[0]
    assert "path:src/parser.py:42" in remaining_node["anchors"]
    assert "tool:file.read" in remaining_node["anchors"]
    assert len(graph) == len(graph.snapshot()["nodes"])


def test_graph_consolidation_promotes_supported_facts_to_findings():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "confirm the parser")
    fact = graph.add_node("fact", "Parser error", "line 42 raises ParseError",
                          author="reader", parent=goal["id"])
    reviewer_a = graph.add_node("finding", "A confirms", "verified", author="reviewer-a",
                                parent=goal["id"])
    reviewer_b = graph.add_node("finding", "B confirms", "verified", author="reviewer-b",
                                parent=goal["id"])
    graph.add_edge(reviewer_a["id"], fact["id"], "proves")
    graph.add_edge(reviewer_b["id"], fact["id"], "derived_from")

    summary = graph.consolidate(author="leader")
    assert summary["promoted"] == 1
    node = graph.get(fact["id"])
    assert node["kind"] == "finding"
    assert node["status"] == "active"


def test_graph_consolidation_promotion_requires_distinct_authors():
    """Two findings from the same reviewer are not independent corroboration."""
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "confirm the parser")
    fact = graph.add_node("fact", "Claim", "evidence", author="reader", parent=goal["id"])
    same_author_1 = graph.add_node("finding", "By X", "x", author="reviewerX", parent=goal["id"])
    same_author_2 = graph.add_node("finding", "By X again", "x", author="reviewerX", parent=goal["id"])
    graph.add_edge(same_author_1["id"], fact["id"], "proves")
    graph.add_edge(same_author_2["id"], fact["id"], "proves")

    summary = graph.consolidate(author="leader")
    assert summary["promoted"] == 0
    assert graph.get(fact["id"])["kind"] == "fact"
    # An anonymous reviewer never counts as support.
    anon = graph.add_node("finding", "No author", "x", author="", parent=goal["id"])
    graph.add_edge(anon["id"], fact["id"], "proves")
    assert graph.consolidate(author="leader")["promoted"] == 0


def test_graph_convergence_tracks_stability_across_rounds():
    graph = SwarmGraph()
    graph.add_node("goal", "Goal", "confirm the parser")
    # No rounds recorded yet.
    assert graph.convergence() == 0.0
    graph.record_round()  # round 1
    graph.add_node("fact", "Fact 1", "e1", author="reader")
    assert graph.convergence() == 0.0  # only one round signature recorded
    graph.record_round()  # round 2 changed
    graph.add_node("fact", "Fact 2", "e2", author="reader")
    graph.record_round()  # round 3 changed
    assert graph.convergence() == 0.0  # every recorded round differed
    # Record two identical rounds; convergence climbs as transitions become stable.
    graph.record_round()  # round 4 same as round 3
    graph.record_round()  # round 5 same as round 4
    assert graph.convergence() >= 0.5
    # Adding a genuinely new fact breaks stability and lowers the next score.
    graph.add_node("fact", "Fact 3", "e3", author="reader")
    graph.record_round()  # round 6 changed
    assert graph.convergence() < 1.0


def test_graph_consolidation_records_a_dismissed_refinement_hint():
    graph = SwarmGraph()
    graph.add_node("goal", "Goal")
    graph.add_node("fact", "F1", "e1", author="a")
    graph.add_node("fact", "F1", "e1", author="b")  # duplicate to merge
    summary = graph.consolidate(author="leader", round_no=1)
    assert summary["merged"] == 1
    hints = graph.find("hint")
    assert any(h["label"] == "Graph refined" and h["status"] == "dismissed" for h in hints)


def test_mission_snapshot_and_report_include_all_views():
    graph = SwarmGraph()
    todos = SwarmTodos()
    trace = SwarmTrace()
    timeline = SwarmTimeline()
    goal = graph.add_node("goal", "Goal", "confirm the parser error")
    graph.add_node("criterion", "Parser error confirmed", parent=goal["id"], status="done")
    graph.add_node("fact", "Parser fact", "line 42 raises", author="reader",
                   parent=goal["id"], status="done")
    todos.replace([{"id": "verify", "text": "Verify parser", "status": "done",
                    "evidence": "src/parser.py:42"}])
    trace.record("reader", "file.read", {"path": "src/parser.py"}, "line 42 raises")
    timeline.record("todo", "reader finished verify", actor="reader")

    payload = mission_snapshot(graph, todos, trace, timeline, include_traces=True)
    assert payload["progress"]["percent"] == 100
    assert payload["criteria"][0]["status"] == "done"
    assert payload["trace_agents"][0]["member"] == "reader"
    assert payload["timeline"]["entries"][-1]["text"] == "reader finished verify"
    assert payload["traces"][0]["tool"] == "file.read"

    report = mission_report(graph, todos, trace, timeline, goal="confirm the parser error")
    assert "# Mission report" in report
    assert "Success criteria (1/1 met)" in report
    assert "src/parser.py:42" in report
    assert "Recent activity" in report

    graph.add_node("hint", "Blocked hint", "the reader failed", status="blocked")
    graph.add_node("intent", "Blocked intent", "the reader failed", status="blocked")
    blocked_report = mission_report(graph, todos, trace, timeline)
    assert "Blocked hint" in blocked_report
    assert "Blocked work" in blocked_report and "Blocked intent" in blocked_report


def test_graph_derived_views_refresh_after_a_mutation():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", status="active", author="leader")
    assert graph.coverage()["nodes"] == 1
    graph.add_node("criterion", "Criterion", parent=goal["id"])
    coverage = graph.coverage()
    assert coverage["nodes"] == 2 and coverage["criteria"] == 1
    graph.update(goal["id"], status="done")
    intent = graph.add_node("intent", "Work", status="active", author="leader")
    assert [node["id"] for node in graph.frontier()] == [intent["id"]]
    assert graph.contributors()[0]["nodes"] >= 2


def test_trace_derived_views_refresh_after_records():
    trace = SwarmTrace()
    assert trace.stats()["entries"] == 0
    trace.record("reader", "file.read", {"path": "a.py"}, "ok")
    assert trace.stats()["entries"] == 1
    assert trace.agents()[0]["member"] == "reader"
    trace.record("checker", "file.read", {"path": "b.py"}, "failed", ok=False)
    stats = trace.stats()
    assert stats["entries"] == 2 and stats["failures"] == 1 and stats["members"] == 2
    assert trace.tools()[0]["calls"] == 2


def test_trace_record_reuses_a_precomputed_input_json():
    trace = SwarmTrace()
    trace.record("reader", "file.read", {"path": "a.py"}, "ok",
                 inputs_json='{"path":"a.py"}')
    assert trace.get("tr-1")[0]["input"] == '{"path":"a.py"}'


def test_graph_noop_mutations_do_not_invalidate_derived_views():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal", "stay")
    fact = graph.add_node("fact", "Fact", "body", author="a")
    assert graph.anchor(fact["id"], "path:src/a.py")
    assert graph.add_edge(goal["id"], fact["id"], "yields")
    graph.coverage()
    graph.digest()
    revision = graph._revision
    assert not graph.anchor(fact["id"], "path:src/a.py")
    assert not graph.add_edge(goal["id"], fact["id"], "yields")
    assert graph.update(fact["id"], status="done")
    revision += 1
    assert graph._revision == revision
    assert graph.update(fact["id"], status="done")
    assert graph._revision == revision
    assert "Fact" in graph.digest()
    # A real mutation still refreshes the cached digest.
    graph.update(fact["id"], text="changed body")
    assert graph._revision == revision + 1
    assert "changed body" in graph.digest()


def test_graph_claim_and_similar_indexes_survive_updates_and_eviction():
    graph = SwarmGraph(max_nodes=3)
    goal = graph.add_node("goal", "Goal")
    first = graph.add_node("fact", "Parser error", "line 42 raises", author="a",
                           parent=goal["id"])
    assert graph.find_similar_claim("fact", " parser error ", "LINE 42 RAISES")["id"] == first["id"]
    assert graph.update(first["id"], text="line 43 raises")
    assert graph.find_claim("fact", "Parser error", "line 42 raises", author="a") is None
    assert graph.find_similar_claim("fact", "Parser error", "LINE 43 RAISES")["id"] == first["id"]
    graph.add_node("fact", "Second", "two", author="b", parent=goal["id"])
    graph.add_node("fact", "Third", "three", author="b", parent=goal["id"])
    assert graph.get(first["id"]) is None
    assert graph.find_similar_claim("fact", "Parser error", "line 43 raises") is None


def test_graph_corroboration_attributes_support_to_distinct_members():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal")
    fact = graph.add_node("fact", "Bound applied", "MAX_RETRIES caps the loop",
                          author="reader-a", parent=goal["id"])
    intent_b = graph.add_node("intent", "B", "confirm", author="leader",
                              parent=goal["id"])
    intent_c = graph.add_node("intent", "C", "confirm too", author="leader",
                              parent=goal["id"])
    assert graph.corroborate(fact["id"], "reader-b", parent=intent_b["id"],
                             edge_kind="proves", anchors=["path:src/a.py"])
    assert graph.corroborate(fact["id"], "reader-c", parent=intent_c["id"],
                             edge_kind="proves")
    assert graph.corroborate(fact["id"], "reader-b", parent=intent_b["id"],
                             edge_kind="proves") is False
    summary = graph.consolidate(author="leader")
    assert summary["promoted"] == 1
    promoted = graph.get(fact["id"])
    assert promoted["kind"] == "finding" and promoted["status"] == "active"


def test_todo_derived_views_refresh_after_each_mutation():
    todos = SwarmTodos(limit=8)
    todos.replace([
        {"id": "a", "text": "first", "owner": "reader", "priority": 9},
        {"id": "b", "text": "second", "owner": "reader", "depends_on": ["a"]},
    ])
    assert todos.progress()["percent"] == 0
    assert [step["id"] for step in todos.frontier()] == ["a"]
    assert todos.claim("a", "reader")["status"] == "active"
    assert [step["id"] for step in todos.frontier()] == ["a"]
    assert todos.complete("a", evidence="src/a.py:1")
    progress = todos.progress()
    assert progress["done"] == 1 and progress["percent"] == 50
    assert [step["id"] for step in todos.frontier()] == ["b"]
    assert todos.mark_owner("reader", "blocked") is True
    snapshot = todos.snapshot()
    assert snapshot["progress"]["counts"]["blocked"] == 1
    assert snapshot["done"] == 1


def test_evicted_nodes_move_to_a_searchable_cold_archive():
    graph = SwarmGraph(max_nodes=3)
    goal = graph.add_node("goal", "Goal")
    old = graph.add_node("fact", "Parser failure", "line 42 ParseError", author="a",
                          parent=goal["id"], anchors=["path:src/parser.py"])
    graph.add_node("fact", "Second", "two", author="b", parent=goal["id"])
    graph.add_node("fact", "Third", "three", author="b", parent=goal["id"])
    graph.add_node("fact", "Fourth", "four", author="b", parent=goal["id"])
    assert graph.get(old["id"]) is None
    assert graph.cold_count() >= 1
    found = graph.search("ParseError", include_cold=True)
    assert any(item["id"] == old["id"] and item.get("cold") for item in found)
    assert graph.search("ParseError", include_cold=False) == []
    digests = graph.cold_digests()
    assert digests and digests[0]["id"].startswith("cold-")
    expanded = graph.expand_cold(digests[0]["id"])
    assert expanded["nodes"] and any(node["id"] == old["id"] for node in expanded["nodes"])
    assert graph.expand_cold(old["id"])["id"] == old["id"]
    restored = graph.restore_node(old["id"])
    assert restored and restored["id"] == old["id"] and graph.get(old["id"]) is not None
    assert graph.cold_count() >= 0


def test_graph_and_todos_export_import_round_trip():
    graph = SwarmGraph(max_nodes=4)
    goal = graph.add_node("goal", "Goal")
    fact = graph.add_node("fact", "Bound", "MAX_RETRIES caps the loop", author="a",
                          parent=goal["id"], anchors=["path:src/a.py"])
    graph.add_node("fact", "Two", "two", parent=goal["id"])
    graph.add_node("fact", "Three", "three", parent=goal["id"])
    graph.add_node("fact", "Four", "four", parent=goal["id"])
    state = graph.export_state()
    restored = SwarmGraph.from_state(state, max_nodes=4)
    assert restored.get(goal["id"])["label"] == "Goal"
    assert restored.get(fact["id"]) is None or restored.get(fact["id"])["kind"] == "fact"
    assert restored.cold_count() == graph.cold_count()
    assert restored.search("MAX_RETRIES") == graph.search("MAX_RETRIES")

    todos = SwarmTodos(limit=8)
    todos.replace([
        {"id": "a", "text": "inspect", "priority": 8},
        {"id": "b", "text": "fix", "depends_on": ["a"]},
    ])
    todos.complete("a", evidence="src/a.py:1")
    todos.block("b", "needs a decision")
    todo_state = todos.export_state()
    loaded = SwarmTodos(limit=8).import_state(todo_state)
    snapshot = loaded.snapshot()
    steps = {step["id"]: step for step in snapshot["steps"]}
    assert steps["a"]["status"] == "done" and steps["a"]["evidence"] == "src/a.py:1"
    assert steps["b"]["status"] == "blocked"
    assert steps["b"]["blocked_reason"] == "needs a decision"
    timeline = SwarmTimeline()
    timeline.record("plan", "planned the work", actor="leader")
    restored_timeline = SwarmTimeline().import_state(timeline.export_state())
    assert restored_timeline.latest()["text"] == "planned the work"
    snapshot_view = mission_snapshot(graph, todos, SwarmTrace(), timeline)
    assert "cold" in snapshot_view and snapshot_view["cold"]["count"] >= 1


def test_graph_import_state_leaves_the_current_mission_intact_on_error():
    graph = SwarmGraph(max_nodes=4)
    goal = graph.add_node("goal", "Goal")
    fact = graph.add_node("fact", "Bound", "MAX_RETRIES caps", parent=goal["id"])
    with pytest.raises(ValueError):
        graph.import_state({"nodes": [
            {"id": "x", "kind": "fact", "label": "Bad", "round": "not-a-number"}]})
    assert graph.get(goal["id"])["label"] == "Goal"
    assert graph.get(fact["id"])["label"] == "Bound"
    assert graph.search("MAX_RETRIES")


def test_todos_and_timeline_import_state_are_atomic_and_preserve_created():
    todos = SwarmTodos(limit=6)
    todos.replace([{"id": "a", "text": "Inspect", "created": 123456.0}])
    with pytest.raises(ValueError):
        todos.import_state({"counter": "bad", "steps": [{"id": "b", "text": "B"}]})
    assert [step["id"] for step in todos.snapshot()["steps"]] == ["a"]
    # Numeric imported created timestamps survive replacement; invalid ones fall back.
    todos.replace([{"id": "c", "text": "Check", "created": 654321.0},
                   {"id": "d", "text": "Verify", "created": "yesterday"}])
    steps = {step["id"]: step for step in todos.snapshot()["steps"]}
    assert steps["c"]["created"] == 654321.0
    assert isinstance(steps["d"]["created"], float) and steps["d"]["created"] != "yesterday"

    timeline = SwarmTimeline()
    timeline.record("plan", "planned the work")
    with pytest.raises(ValueError):
        timeline.import_state({"entries": [
            {"kind": "plan", "text": "valid"},
            {"kind": "plan", "text": "invalid", "round": "bad"},
        ]})
    assert timeline.latest()["text"] == "planned the work"


def test_cold_archive_preserves_edges_across_staggered_evictions():
    graph = SwarmGraph(max_nodes=3)
    goal = graph.add_node("goal", "Goal")
    first = graph.add_node("fact", "First", "alpha detail", parent=goal["id"])
    second = graph.add_node("fact", "Second", "beta detail", parent=first["id"])
    graph.add_node("fact", "Third", "gamma", parent=goal["id"])
    graph.add_node("fact", "Fourth", "delta", parent=goal["id"])
    # Both endpoints were evicted in different passes; the edge survives in both.
    assert graph.cold_count() >= 2
    first_cold = graph.expand_cold(first["id"])
    second_cold = graph.expand_cold(second["id"])
    assert first_cold and second_cold
    wanted = (first["id"], second["id"])
    for entry in (first_cold, second_cold):
        assert any((edge.get("source"), edge.get("target")) == wanted
                   for edge in entry.get("edges") or []), entry


def test_adding_a_node_replaces_any_stale_cold_copy_of_the_same_id():
    graph = SwarmGraph(max_nodes=3)
    goal = graph.add_node("goal", "Goal")
    archived = graph.add_node("fact", "Old", "stale text", parent=goal["id"])
    graph.add_node("fact", "Two", "two", parent=goal["id"])
    graph.add_node("fact", "Three", "three", parent=goal["id"])
    assert graph.get(archived["id"]) is None and graph.expand_cold(archived["id"])
    graph.add_node("fact", "Fresh", "new text", node_id=archived["id"])
    assert graph.get(archived["id"])["label"] == "Fresh"
    assert graph.expand_cold(archived["id"]) is None
    assert all(item["label"] != "Old" for item in graph.cold_snapshot())


def test_refinement_hint_anchor_index_follows_a_replaced_hint():
    graph = SwarmGraph(max_nodes=20)
    graph.add_node("fact", "Same", "same detail", author="a")
    graph.add_node("fact", "Same", "same detail", author="b")
    assert graph.consolidate()["merged"] == 1
    hint = next(node for node in graph.find("hint") if node["label"] == "Graph refined")
    assert graph.anchor(hint["id"], "path:old.py") is True
    assert "path:old.py" in {row["ref"] for row in graph.snapshot()["anchors"]}

    graph.add_node("fact", "Other", "other detail", author="a")
    graph.add_node("fact", "Other", "other detail", author="b")
    assert graph.consolidate()["merged"] == 1
    hint = next(node for node in graph.find("hint") if node["label"] == "Graph refined")
    assert hint["anchors"] == []
    assert "path:old.py" not in {row["ref"] for row in graph.snapshot()["anchors"]}


def test_restored_node_survives_and_keeps_its_anchors():
    graph = SwarmGraph(max_nodes=2)
    goal = graph.add_node("goal", "Goal")
    first = graph.add_node("fact", "First", "alpha", parent=goal["id"],
                           anchors=["path:src/a.py"])
    graph.add_node("fact", "Second", "beta", parent=goal["id"])
    assert graph.get(first["id"]) is None
    restored = graph.restore_node(first["id"])
    assert restored and restored["id"] == first["id"]
    assert graph.get(first["id"]) is not None
    assert graph.search("alpha", include_cold=False)
    assert "path:src/a.py" in graph.get(first["id"])["anchors"]
    assert graph.expand_cold(first["id"]) is None


def test_todo_created_timestamp_survives_a_state_round_trip():
    todos = SwarmTodos(limit=6)
    todos.replace([{"id": "a", "text": "Inspect", "created": 4242.5}])
    loaded = SwarmTodos(limit=6).import_state(todos.export_state())
    step = loaded.snapshot()["steps"][0]
    assert step["created"] == 4242.5


def test_todo_first_evidence_and_explicit_blockers_are_preserved():
    todos = SwarmTodos(limit=6)
    todos.replace([{"id": "t1", "text": "Fix", "owner": "reader"}])
    assert todos.set_status("t1", "done", evidence="first proof") is True
    assert todos.set_status("t1", "pending") is True
    assert todos.set_status("t1", "done", evidence="second proof") is True
    step = todos.snapshot()["steps"][0]
    assert step["status"] == "done" and step["evidence"] == "first proof"

    todos.replace([{"id": "t2", "text": "Blocked", "owner": "reader"}])
    assert todos.block("t2", "needs credentials") is True
    assert todos.mark_owner("reader", "pending") is False
    step = next(item for item in todos.snapshot()["steps"] if item["id"] == "t2")
    assert step["status"] == "blocked"
    assert step["blocked_reason"] == "needs credentials"


def test_replacing_a_cold_node_invalidates_the_digest_cache():
    graph = SwarmGraph(max_nodes=2)
    goal = graph.add_node("goal", "Goal")
    old = graph.add_node("fact", "Old", "archived text", parent=goal["id"])
    graph.add_node("fact", "Two", "two", parent=goal["id"])
    graph.add_node("fact", "Three", "three", parent=goal["id"])
    digests = graph.cold_digests(chars=4_000)
    assert any(old["id"] in item["members"] for item in digests)
    graph.add_node("fact", "Fresh", "replacement", node_id=old["id"])
    refreshed = graph.cold_digests(chars=4_000)
    assert all(old["id"] not in item["members"] for item in refreshed)


def test_graph_search_cache_reflects_node_updates_anchors_and_restores():
    graph = SwarmGraph()
    goal = graph.add_node("goal", "Goal")
    node = graph.add_node("fact", "Alpha label", "alpha evidence", parent=goal["id"])
    assert graph.search("alpha")
    assert graph.search("alpha")
    graph.update(node["id"], label="Beta label", text="beta evidence")
    assert graph.search("beta")
    assert not graph.search("alpha")
    graph.anchor(node["id"], "path:src/feature.py")
    assert graph.search("feature.py")

    cold = SwarmGraph(max_nodes=2)
    cold_goal = cold.add_node("goal", "Goal")
    archived = cold.add_node("fact", "Archived", "coldneedle text",
                             parent=cold_goal["id"])
    cold.add_node("fact", "Two", "two", parent=cold_goal["id"])
    cold.add_node("fact", "Three", "three", parent=cold_goal["id"])
    assert cold.search("coldneedle")
    assert cold.search("coldneedle")
    cold.restore_node(archived["id"])
    assert cold.search("coldneedle", include_cold=False)


def test_restoring_a_cold_node_reindexes_its_anchors():
    graph = SwarmGraph(max_nodes=2)
    goal = graph.add_node("goal", "Goal")
    first = graph.add_node("fact", "First", "alpha evidence", parent=goal["id"],
                           anchors=["path:src/a.py"])
    graph.add_node("fact", "Second", "beta evidence", parent=goal["id"])
    assert graph.get(first["id"]) is None
    assert graph.coverage()["files"] == 0

    restored = graph.restore_node(first["id"])

    assert restored and "path:src/a.py" in graph.get(first["id"])["anchors"]
    assert graph.coverage()["files"] == 1
    assert graph.coverage()["anchors"] >= 1
    snapshot = graph.snapshot()
    assert any(item["ref"] == "path:src/a.py" for item in snapshot["anchors"])
