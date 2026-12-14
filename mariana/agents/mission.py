"""The shared mission ledger for one swarm: graph, traces, todolist, timeline.

The ledger records the swarm's planning and evidence loop without adding a
database or a second scheduler.  One coordinator owns four bounded, thread-safe
structures:

* :class:`SwarmGraph` records *what the team is trying to do* (an ``intent``),
  *what success means* (a ``criterion``), *what it learned* (a ``fact``), *what
  is still open* (a ``hint``) and *what it proved* (a ``finding``).  Lineage
  edges connect them and anchors tie a node to the files and tools it touched,
  so coverage and neighbourhoods are queryable.
* :class:`SwarmTrace` keeps the bounded process of each member (tool, input,
  result) and indexes it, so a later member can search another member's steps
  instead of repeating them.  It also reports per-member and per-tool stats.
* :class:`SwarmTodos` is the planner's dependency-aware todolist.  It survives
  across review rounds, supports claims, blockers, evidence, priorities and
  cycle breaking, and reports progress and the ready frontier.
* :class:`SwarmTimeline` is the bounded activity log: who changed what, when,
  so a planner or a person can see how the mission moved.

Nothing here calls a model, touches the filesystem or survives the run.  Every
collection is capped, and every public method is safe to call from worker
threads.  :func:`mission_snapshot` and :func:`mission_report` assemble the
bounded views used by events, results, prompts and the Studio cards.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict, deque

NODE_KINDS = frozenset({"goal", "criterion", "intent", "fact", "finding", "hint"})
NODE_STATUSES = frozenset({"open", "active", "done", "blocked", "dismissed"})
EDGE_KINDS = frozenset({"spawns", "yields", "derived_from", "proves", "related"})
#: Edges that count as independent support for a finding; a fact with enough
#: supporting provenance edges is promoted during graph consolidation.
SUPPORT_EDGE_KINDS = frozenset({"derived_from", "proves", "yields"})
TODO_STATUSES = frozenset({"pending", "active", "done", "blocked"})
TIMELINE_KINDS = frozenset({
    "plan", "todo", "node", "hint", "criterion", "member", "review", "note",
})
#: Kinds a member may add itself; goals and the leader's criteria stay leader-owned.
MEMBER_NODE_KINDS = frozenset({"intent", "fact", "finding", "hint"})

MAX_LABEL = 160
MAX_NODE_TEXT = 1_200
MAX_TODO_TEXT = 320
MAX_TODO_EVIDENCE = 300
MAX_TODO_REASON = 300
MAX_ANCHORS_PER_NODE = 16
MAX_GRAPH_NODES = 600
MAX_GRAPH_EDGES = 1_200
MAX_GRAPH_ANCHORS = 600
MAX_TRACE_ENTRIES = 600
MAX_TRACE_CHARS = 2_000
MAX_TRACE_TERMS = 24_000
MAX_TODOS = 24
MAX_TIMELINE_ENTRIES = 500
MAX_TIMELINE_TEXT = 400
MAX_TODO_PRIORITY = 9
#: Minimum number of distinct supporting edges before a fact is promoted to a
#: finding during consolidation; kept conservative so a single claim does not
#: become self-certifying.
MIN_FINDING_SUPPORT = 2
#: How many recent node states to remember for the convergence score.
CONVERGENCE_WINDOW = 4

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_./\\-]{1,63}")
_SPACE = re.compile(r"\s+")
_PART = re.compile(r"[_./\\-]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "then", "than",
    "are", "was", "were", "has", "have", "had", "not", "but", "you", "your",
    "its", "it's", "can", "could", "should", "would", "will", "shall", "may",
    "might", "must", "does", "did", "doing", "done", "use", "used", "using",
    "one", "two", "all", "any", "some", "each", "more", "most", "other",
    "also", "just", "only", "very", "when", "where", "which", "while", "who",
    "what", "why", "how", "there", "their", "them", "they", "been", "being",
    "about", "after", "before", "over", "under", "between", "through",
})


def _clean(value, limit: int) -> str:
    """One line of untrusted text, whitespace-collapsed and size-capped."""
    text = _SPACE.sub(" ", str(value or "")).strip()
    return text[:limit]


def _clip(value, limit: int) -> str:
    """Cap stored process text while keeping line breaks and indentation."""
    text = str(value or "").replace("\x00", "")
    return text[:max(0, int(limit or 0))]


def _now() -> float:
    return time.time()


def _priority(value) -> int:
    """A bounded work priority; 9 is most urgent."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 5
    return max(0, min(MAX_TODO_PRIORITY, number))


def _identifier(value, fallback: str = "", limit: int = 24) -> str:
    """Canonical todo id or owner, matching the coordinator's id cleaner."""
    candidate = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
    return (candidate or fallback)[:limit]


def _terms(text: str) -> list[str]:
    """Unique lowercase index terms, including path components."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN.finditer(str(text or "").lower()):
        token = match.group(0).strip("._-/\\")
        if len(token) < 2 or token in _STOPWORDS:
            continue
        if token not in seen:
            seen.add(token)
            found.append(token)
        for part in _PART.split(token):
            if len(part) >= 3 and part not in _STOPWORDS and part not in seen:
                seen.add(part)
                found.append(part)
        if len(found) >= 64:
            break
    return found


class SwarmGraph:
    """A bounded exploration graph with lineage edges and artifact anchors."""

    def __init__(self, max_nodes: int = MAX_GRAPH_NODES,
                 max_edges: int = MAX_GRAPH_EDGES,
                 max_anchors: int = MAX_GRAPH_ANCHORS):
        self.max_nodes = max(2, min(MAX_GRAPH_NODES, int(max_nodes or 0)))
        self.max_edges = max(2, min(MAX_GRAPH_EDGES, int(max_edges or 0)))
        self.max_anchors = max(2, min(MAX_GRAPH_ANCHORS, int(max_anchors or 0)))
        self._lock = threading.RLock()
        self._nodes: OrderedDict[str, dict] = OrderedDict()
        self._edges: OrderedDict[tuple[str, str, str], dict] = OrderedDict()
        self._by_anchor: OrderedDict[str, OrderedDict[str, None]] = OrderedDict()
        self._counter = 0
        #: Post-round node signatures, for the round-to-round convergence score.
        self._round_signatures: deque[str] = deque(maxlen=CONVERGENCE_WINDOW + 1)
        #: Derived views are cached between mutations.  A mission event asks for
        #: coverage, frontier and contributors together, and prompt builders ask
        #: again while no worker has written to the graph.
        self._revision = 0
        self._coverage_cache: tuple[int, dict] | None = None
        self._frontier_cache: tuple[int, list[dict], list[dict]] | None = None
        self._contributors_cache: tuple[int, list[dict]] | None = None

    # -- nodes -----------------------------------------------------------
    def add_node(self, kind: str, label, text="", *, author="", round_no=0,
                 status="open", anchors=None, parent="", edge_kind="spawns",
                 node_id="") -> dict:
        """Add or update one node; the returned dict is a detached view."""
        kind = kind if kind in NODE_KINDS else "fact"
        status = status if status in NODE_STATUSES else "open"
        label = _clean(label, MAX_LABEL) or kind
        text = _clean(text, MAX_NODE_TEXT)
        node_id = _clean(node_id, 24) if node_id else ""
        if isinstance(anchors, str):
            anchors = [anchors]
        elif not isinstance(anchors, (list, tuple)):
            anchors = []
        with self._lock:
            self._revision += 1
            if node_id and node_id in self._nodes:
                self._patch_locked(node_id, label=label, text=text, status=status,
                                   author=author, round_no=round_no)
                for ref in list(anchors or [])[:MAX_ANCHORS_PER_NODE]:
                    self._anchor_locked(node_id, ref)
                if parent:
                    self._add_edge_locked(parent, node_id, edge_kind)
                return self._view_locked(self._nodes[node_id])
            self._counter += 1
            identifier = _clean(node_id, 24) if node_id else ""
            if not identifier or identifier in self._nodes:
                while True:
                    identifier = f"g{self._counter}"
                    self._counter += 1
                    if identifier not in self._nodes:
                        break
            node = {
                "id": identifier, "kind": kind, "label": label, "text": text,
                "status": status, "author": _clean(author, 48), "round": int(round_no or 0),
                "at": _now(), "anchors": [],
            }
            self._nodes[identifier] = node
            self._evict_nodes_locked()
            for ref in list(anchors or [])[:MAX_ANCHORS_PER_NODE]:
                self._anchor_locked(identifier, ref)
            if parent:
                self._add_edge_locked(parent, identifier, edge_kind)
            return self._view_locked(node)

    def update(self, node_id: str, **fields) -> bool:
        """Patch a known node; unknown fields and invalid statuses are ignored."""
        with self._lock:
            if node_id not in self._nodes:
                return False
            self._revision += 1
            self._patch_locked(node_id, **fields)
            return True

    def anchor(self, node_id: str, ref) -> bool:
        """Tie a node to a file, tool or artifact; duplicates are free."""
        with self._lock:
            self._revision += 1
            return self._anchor_locked(node_id, ref)

    def add_edge(self, source: str, target: str, kind: str = "related",
                 label: str = "") -> bool:
        with self._lock:
            self._revision += 1
            return self._add_edge_locked(source, target, kind, label)

    def get(self, node_id: str) -> dict | None:
        with self._lock:
            node = self._nodes.get(node_id)
            return self._view_locked(node) if node else None

    def find(self, kind: str) -> list[dict]:
        with self._lock:
            return [self._view_locked(node) for node in self._nodes.values()
                    if node["kind"] == kind]

    def find_claim(self, kind: str, label, text="", *, author="") -> dict | None:
        """An existing claim with the same kind, label, text and author."""
        kind = kind if kind in NODE_KINDS else "fact"
        label = _clean(label, MAX_LABEL) or kind
        text = _clean(text, MAX_NODE_TEXT)
        author = _clean(author, 48)
        with self._lock:
            for node in self._nodes.values():
                if (node["kind"] == kind and node["label"] == label
                        and node["text"] == text and node["author"] == author):
                    return self._view_locked(node)
        return None

    def search(self, query, *, kinds=None, limit: int = 8) -> list[dict]:
        """Rank nodes whose label, text or anchors share query terms."""
        terms = _terms(str(query or ""))[:12]
        if not terms:
            return []
        if isinstance(kinds, str):
            kinds = [kinds]
        elif isinstance(kinds, dict):
            kinds = list(kinds)
        elif kinds not in (None, "", [], ()):
            if not isinstance(kinds, (list, tuple, set, frozenset)):
                return []
        allowed = ({str(kind).lower() for kind in kinds} & NODE_KINDS
                   if kinds else None)
        with self._lock:
            rows = []
            for node in self._nodes.values():
                if allowed is not None and node["kind"] not in allowed:
                    continue
                haystack = (f"{node['label']} {node['text']} "
                            + " ".join(node["anchors"])).lower()
                matched = sum(1 for term in terms if term in haystack)
                if matched:
                    rows.append((matched, node["at"], node["id"]))
            rows.sort(reverse=True)
            return [self._view_locked(self._nodes[identifier])
                    for _, _, identifier in
                    rows[:max(1, min(20, int(limit or 8)))]]

    def neighborhood(self, node_id: str, depth: int = 1, limit: int = 24) -> dict:
        """One node and the lineage around it, for a UI detail view."""
        limit = max(1, min(60, int(limit or 24)))
        depth = max(0, min(3, int(depth or 0)))
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return {"center": None, "nodes": [], "edges": []}
            selected = [node_id]
            seen = {node_id}
            frontier = {node_id}
            for _ in range(depth):
                following = set()
                for edge in self._edges.values():
                    source, target = edge["source"], edge["target"]
                    if source in frontier and target not in seen:
                        following.add(target)
                    elif target in frontier and source not in seen:
                        following.add(source)
                if not following:
                    break
                for identifier in following:
                    if len(selected) >= limit:
                        break
                    selected.append(identifier)
                    seen.add(identifier)
                frontier = following
                if len(selected) >= limit:
                    break
            known = set(selected)
            return {
                "center": self._view_locked(node),
                "nodes": [self._view_locked(self._nodes[identifier])
                          for identifier in selected if identifier in self._nodes],
                "edges": [dict(edge) for edge in self._edges.values()
                          if edge["source"] in known and edge["target"] in known],
            }

    def contributors(self, limit: int = 12) -> list[dict]:
        """Node counts per author, so the team sees who supplied what."""
        keys = {"goal": "goals", "criterion": "criteria", "intent": "intents",
                "fact": "facts", "finding": "findings", "hint": "hints"}
        limit = max(1, min(40, int(limit or 12)))
        with self._lock:
            cached = self._contributors_cache
            if cached is not None and cached[0] == self._revision:
                return [dict(row) for row in cached[1][:limit]]
            rows: dict[str, dict] = {}
            for node in self._nodes.values():
                author = node["author"] or "(unattributed)"
                row = rows.get(author)
                if row is None:
                    row = {"author": author, "nodes": 0,
                           **{value: 0 for value in keys.values()}}
                    rows[author] = row
                row["nodes"] += 1
                row[keys[node["kind"]]] += 1
            result = sorted(rows.values(),
                            key=lambda item: (-item["nodes"], item["author"]))
            self._contributors_cache = (self._revision, result)
            return [dict(row) for row in result[:limit]]

    def set_status(self, node_id: str, status: str) -> bool:
        """Change one node's status; invalid values are ignored."""
        if status not in NODE_STATUSES:
            return False
        return self.update(node_id, status=status)

    def open_intents(self, limit: int = 12) -> list[dict]:
        with self._lock:
            rows = [self._view_locked(node) for node in self._nodes.values()
                    if node["kind"] == "intent" and node["status"] in {"open", "active"}]
            return rows[-max(1, int(limit or 12)):]

    def frontier(self, limit: int = 12) -> list[dict]:
        """Open intents first, then unresolved hints; the planner's next work."""
        limit = max(1, int(limit or 12))
        with self._lock:
            cached = self._frontier_cache
            if cached is not None and cached[0] == self._revision:
                intents, hints = cached[1], cached[2]
            else:
                intents = [self._view_locked(node) for node in self._nodes.values()
                           if node["kind"] == "intent"
                           and node["status"] in {"open", "active"}]
                hints = [self._view_locked(node) for node in self._nodes.values()
                         if node["kind"] == "hint"
                         and node["status"] in {"open", "blocked"}]
                self._frontier_cache = (self._revision, intents, hints)
            # Intents are a member's own assigned work, so they lead the frontier
            # and are kept first when the view is truncated; the newest hints fill
            # whatever space remains.
            chosen = intents[-limit:]
            room = max(0, limit - len(chosen))
            return [dict(node) for node in chosen + (hints[-room:] if room else [])]

    # -- summaries -------------------------------------------------------
    def coverage(self) -> dict:
        with self._lock:
            cached = self._coverage_cache
            if cached is not None and cached[0] == self._revision:
                return dict(cached[1])
            counts = {kind: 0 for kind in NODE_KINDS}
            files = tools = 0
            contributors = set()
            for node in self._nodes.values():
                counts[node["kind"]] = counts.get(node["kind"], 0) + 1
                if node["author"]:
                    contributors.add(node["author"])
            for ref in self._by_anchor:
                if ref.startswith(("file:", "path:")):
                    files += 1
                elif ref.startswith("tool:"):
                    tools += 1
            criteria = [node for node in self._nodes.values()
                        if node["kind"] == "criterion"]
            result = {
                "nodes": len(self._nodes), "edges": len(self._edges),
                "anchors": len(self._by_anchor), "files": files, "tools": tools,
                "intents": counts["intent"], "facts": counts["fact"],
                "findings": counts["finding"], "hints": counts["hint"],
                "criteria": counts["criterion"],
                "open_criteria": sum(1 for node in criteria
                                     if node["status"] in {"open", "active"}),
                "met_criteria": sum(1 for node in criteria
                                    if node["status"] == "done"),
                "contributors": len(contributors),
                "blocked_intents": sum(1 for node in self._nodes.values()
                                       if node["kind"] == "intent"
                                       and node["status"] == "blocked"),
                "blocked_hints": sum(1 for node in self._nodes.values()
                                     if node["kind"] == "hint"
                                     and node["status"] == "blocked"),
                "open_intents": sum(1 for node in self._nodes.values()
                                    if node["kind"] == "intent"
                                    and node["status"] in {"open", "active"}),
            }
            self._coverage_cache = (self._revision, result)
            return dict(result)

    def digest(self, limit: int = 14, text_chars: int = 220) -> str:
        """A compact planner/member prompt view, never larger than ~3.5 KB."""
        with self._lock:
            coverage = self.coverage()
            lines = [
                (f"Mission graph: {coverage['intents']} intents, {coverage['facts']} facts, "
                 f"{coverage['findings']} findings, {coverage['hints']} hints, "
                 f"{coverage['anchors']} anchors ({coverage['files']} files, "
                 f"{coverage['tools']} tools).")
            ]
            criteria = [node for node in self._nodes.values()
                        if node["kind"] == "criterion"]
            if criteria:
                met = sum(1 for node in criteria if node["status"] == "done")
                open_labels = [f"{node['id']} {node['label']}" for node in criteria
                               if node["status"] != "done"][:6]
                lines.append(f"Criteria: {met}/{len(criteria)} met"
                             + ((": " + "; ".join(open_labels)) if open_labels else "."))
            chosen: list[dict] = []
            criteria_open = [node for node in self._nodes.values()
                             if node["kind"] == "criterion"
                             and node["status"] in {"open", "active", "blocked"}]
            others = [node for node in self._nodes.values()
                      if ((node["kind"] == "intent"
                           and node["status"] in {"open", "active", "blocked"})
                          or (node["kind"] == "hint"
                              and node["status"] in {"open", "blocked"}))]
            recent = []
            for node in reversed(self._nodes.values()):
                if len(recent) >= max(1, int(limit or 14)):
                    break
                if node["kind"] in {"fact", "finding"}:
                    recent.append(node)
            limit = max(1, int(limit or 14))
            # Criteria drive the acceptance decision; keep them even when a
            # long run has produced more hints or intents than the digest fits.
            chosen.extend(criteria_open[:limit])
            room = max(0, limit - len(chosen))
            if room and others:
                chosen.extend(others[-room:])
            room = max(0, limit - len(chosen))
            if room:
                chosen.extend(reversed(recent[:room]))
            for node in chosen:
                anchors = ""
                if node["anchors"]:
                    anchors = " @ " + ", ".join(node["anchors"][:3])
                text = _clean(node["text"], text_chars)
                lines.append(
                    f"- [{node['kind']}/{node['status']}] {node['id']} {node['label']}"
                    + (f": {text}" if text else "") + anchors)
            return "\n".join(lines)[:3_500]

    def snapshot(self, node_limit: int = 48, edge_limit: int = 80) -> dict:
        """Bounded UI state: recent nodes, the edges among them and coverage."""
        with self._lock:
            raw = list(self._nodes.values())
            criteria_raw = [node for node in raw if node["kind"] == "criterion"][:8]
            if len(raw) > node_limit:
                limit = max(1, int(node_limit or 48))
                # The goal anchors the run and criteria define success; neither
                # should disappear from the UI because a long run produced many
                # facts after they were seeded.
                protected = ([node for node in raw if node["kind"] == "goal"][:1]
                             + criteria_raw
                             + [node for node in raw
                                if node["kind"] in {"intent", "hint"}
                                and node["status"] == "blocked"][:8])
                if len(protected) > limit:
                    protected = protected[:limit]
                known = {node["id"] for node in protected}
                room = max(0, limit - len(protected))
                tail = [node for node in raw if node["id"] not in known]
                chosen = protected + (tail[-room:] if room else [])
            else:
                chosen = raw
            nodes = [self._view_locked(node) for node in chosen]
            criteria = [self._view_locked(node) for node in criteria_raw]
            known = {node["id"] for node in nodes}
            edge_limit = max(1, int(edge_limit or 80))
            edges = [dict(edge) for key, edge in list(self._edges.items())[-edge_limit:]
                     if edge["source"] in known and edge["target"] in known]
            return {
                "nodes": nodes, "edges": edges,
                "counts": self.coverage(),
                "frontier": self.frontier(limit=8),
                "criteria": criteria,
                "contributors": self.contributors(limit=10),
                "anchors": [{"ref": ref, "nodes": len(items)}
                            for ref, items in list(self._by_anchor.items())[-40:]],
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._nodes)

    # -- refinement ------------------------------------------------------
    def consolidate(self, *, author: str = "leader", round_no: int = 0) -> dict:
        """Merge duplicate facts, link related findings, and promote supported facts.

        Returns a summary of the changes made.  This runs between review rounds so
        the planner sees a cleaner graph: identical claims become one node with
        combined anchors, and a fact that multiple peers derived independently
        gains enough supporting edges to be promoted to a verified finding.
        """
        with self._lock:
            self._revision += 1
            merged = 0
            promoted = 0
            linked = 0

            # 1. Merge duplicate facts/findings: same kind + label + trimmed text.
            by_signature: dict[tuple[str, str, str], str] = {}
            for node in list(self._nodes.values()):
                if node["kind"] not in ("fact", "finding"):
                    continue
                sig = (node["kind"], node["label"], node["text"])
                if not sig[1] or not sig[2]:
                    continue
                existing = by_signature.get(sig)
                if existing is None:
                    by_signature[sig] = node["id"]
                    continue
                existing_node = self._nodes[existing]
                # Combine anchors; keep the older node as the survivor.
                new_anchors = [a for a in node["anchors"] if a not in existing_node["anchors"]]
                for anchor in new_anchors:
                    self._anchor_locked(existing, anchor)
                merged += 1
                # Redirect edges and delete the duplicate.  The duplicate's own
                # edge key must always be dropped: when the redirected edge already
                # exists nothing is inserted, so leaving the old key behind would
                # keep an edge that points at a node the graph no longer holds.
                for key in [k for k in self._edges if node["id"] in (k[0], k[1])]:
                    source, target, kind = key
                    source = existing if source == node["id"] else source
                    target = existing if target == node["id"] else target
                    if (source, target, kind) != key:
                        self._edges.pop(key, None)
                    if source == target:
                        continue
                    edge_key = (source, target, kind)
                    if edge_key not in self._edges:
                        self._edges[edge_key] = {"source": source, "target": target,
                                                  "kind": kind, "label": ""}
                        linked += 1
                # Drop the duplicate's anchor index entries before removing the node.
                for ref in node["anchors"]:
                    self._drop_anchor_ref_locked(ref, node["id"])
                self._nodes.pop(node["id"])

            # 2. Promote well-supported facts to findings.
            # Independent corroboration means distinct authors, not just distinct edges:
            # two findings from the same reviewer do not make a raw fact verified.
            # One pass over the edges builds the author sets by target; the old
            # nested loop was O(nodes x edges) on every consolidation round.
            support: dict[str, set[str]] = {}
            for edge in self._edges.values():
                if edge["kind"] not in SUPPORT_EDGE_KINDS:
                    continue
                source = self._nodes.get(edge["source"])
                if source is not None and source["author"]:
                    support.setdefault(edge["target"], set()).add(source["author"])
            for node in self._nodes.values():
                if node["kind"] != "fact":
                    continue
                if len(support.get(node["id"], ())) >= MIN_FINDING_SUPPORT:
                    node["kind"] = "finding"
                    if node["status"] == "open":
                        node["status"] = "active"
                    promoted += 1

            self._record_refinement(author, round_no, merged, promoted, linked)
            return {"merged": merged, "promoted": promoted, "linked": linked}

    def record_round(self) -> None:
        """Snapshot the current graph signature at the end of a round."""
        with self._lock:
            self._round_signatures.append(self._signature_locked())

    def convergence(self) -> float:
        """Round-to-round stability of the graph, 0.0 (volatile) to 1.0 (stable).

        The coordinator calls :meth:`record_round` after each review round so the
        score reflects changes between rounds, not the volatile work phase. A high
        convergence score with open criteria still present means the swarm is
        re-deriving the same conclusions; the leader can stop early and synthesize
        instead of looping.
        """
        with self._lock:
            history = list(self._round_signatures)
            if len(history) < 2:
                return 0.0
            changed = sum(1 for a, b in zip(history, history[1:]) if a != b)
            transitions = len(history) - 1
            return max(0.0, 1.0 - (changed / max(1, transitions)))

    def _signature_locked(self) -> str:
        """A compact, order-stable hash of the current node set."""
        parts = []
        for node in self._nodes.values():
            parts.append(
                f"{node['kind']}:{node['id']}:{node['status']}:{node['label']}"
                f":{len(node['anchors'])}")
        parts.sort()
        return "|".join(parts)

    def _record_refinement(self, author: str, round_no: int,
                           merged: int, promoted: int, linked: int) -> None:
        """Update the single refinement hint node documenting the last consolidation."""
        if not (merged or promoted or linked):
            return
        text = (
            f"Consolidated graph: merged {merged} duplicate(s), "
            f"promoted {promoted} fact(s) to finding(s), "
            f"linked {linked} edge(s).")
        existing = next((key for key, node in self._nodes.items()
                         if node["kind"] == "hint" and node["label"] == "Graph refined"), None)
        self._counter += 1
        identifier = existing or f"g{self._counter}"
        self._nodes[identifier] = {
            "id": identifier, "kind": "hint", "label": "Graph refined",
            "text": _clean(text, MAX_NODE_TEXT), "status": "dismissed",
            "author": _clean(author, 48) or "leader", "round": int(round_no or 0),
            "at": _now(), "anchors": [],
        }
        self._evict_nodes_locked()

    # -- internals -------------------------------------------------------
    def _patch_locked(self, node_id: str, **fields) -> None:
        node = self._nodes.get(node_id)
        if node is None:
            return
        if "label" in fields:
            node["label"] = _clean(fields["label"], MAX_LABEL) or node["label"]
        if "text" in fields:
            node["text"] = _clean(fields["text"], MAX_NODE_TEXT)
        if "status" in fields and fields["status"] in NODE_STATUSES:
            node["status"] = fields["status"]
        if "author" in fields:
            node["author"] = _clean(fields["author"], 48)
        if "round_no" in fields:
            try:
                node["round"] = int(fields["round_no"] or 0)
            except (TypeError, ValueError):
                pass

    def _view_locked(self, node: dict) -> dict:
        return {
            "id": node["id"], "kind": node["kind"], "label": node["label"],
            "text": node["text"], "status": node["status"], "author": node["author"],
            "round": node["round"], "at": node["at"],
            "anchors": list(node["anchors"]),
        }

    def _add_edge_locked(self, source: str, target: str, kind: str,
                         label: str = "") -> bool:
        if source not in self._nodes or target not in self._nodes or source == target:
            return False
        kind = kind if kind in EDGE_KINDS else "related"
        key = (source, target, kind)
        if key in self._edges:
            return False
        self._edges[key] = {
            "source": source, "target": target, "kind": kind,
            "label": _clean(label, MAX_LABEL),
        }
        while len(self._edges) > self.max_edges:
            self._edges.popitem(last=False)
        return True

    def _anchor_locked(self, node_id: str, ref) -> bool:
        node = self._nodes.get(node_id)
        ref = _clean(ref, 240)
        if node is None or not ref:
            return False
        if ref in node["anchors"]:
            return False
        node["anchors"].append(ref)
        while len(node["anchors"]) > MAX_ANCHORS_PER_NODE:
            dropped = node["anchors"].pop(0)
            self._drop_anchor_ref_locked(dropped, node_id)
        self._by_anchor.setdefault(ref, OrderedDict())[node_id] = None
        while len(self._by_anchor) > self.max_anchors:
            dropped, _ = self._by_anchor.popitem(last=False)
            for linked in list(self._nodes):
                if dropped in self._nodes[linked]["anchors"]:
                    self._nodes[linked]["anchors"].remove(dropped)
        return True

    def _drop_anchor_ref_locked(self, ref: str, node_id: str) -> None:
        holders = self._by_anchor.get(ref)
        if holders is None:
            return
        holders.pop(node_id, None)
        if not holders:
            self._by_anchor.pop(ref, None)

    def _evict_nodes_locked(self) -> None:
        # Protect exactly one goal (the run's anchor) and the criteria that
        # define success.  Protecting every goal would let a caller that adds
        # several goal nodes push out every intent and fact while the graph
        # still claims to be bounded.  Criteria are bounded by the size of the
        # success-criteria list and are seeded once.
        protected = {key for key, node in self._nodes.items() if node["kind"] == "criterion"}
        anchor = next((key for key, node in self._nodes.items()
                       if node["kind"] == "goal"), None)
        if anchor is not None:
            protected.add(anchor)
        while len(self._nodes) > self.max_nodes:
            victim = next((key for key in self._nodes if key not in protected), None)
            if victim is None:
                victim = next(iter(self._nodes))
            node = self._nodes.pop(victim)
            protected.discard(victim)
            for ref in node["anchors"]:
                self._drop_anchor_ref_locked(ref, victim)
            for key in [key for key in self._edges
                        if victim in (key[0], key[1])]:
                self._edges.pop(key, None)


class SwarmTrace:
    """Bounded, indexed process traces that peers can search by keyword."""

    def __init__(self, max_entries: int = MAX_TRACE_ENTRIES,
                 max_chars: int = MAX_TRACE_CHARS,
                 max_terms: int = MAX_TRACE_TERMS):
        self.max_entries = max(2, min(MAX_TRACE_ENTRIES, int(max_entries or 0)))
        self.max_chars = max(200, min(MAX_TRACE_CHARS, int(max_chars or 0)))
        self.max_terms = max(20, min(MAX_TRACE_TERMS, int(max_terms or 0)))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, dict] = OrderedDict()
        self._index: dict[str, OrderedDict[str, None]] = {}
        self._counter = 0
        # Derived views are recomputed only after the trace changes.  Mission
        # events ask for stats and per-member activity several times per second
        # while a tool burst is the only writer, so the scans were repeated work.
        self._revision = 0
        self._stats_cache: tuple[int, dict] | None = None
        self._agents_cache: tuple[int, list[dict]] | None = None
        self._tools_cache: tuple[int, list[dict]] | None = None

    def record(self, member: str, tool: str, arguments=None, observation="",
               *, ok: bool = True, phase: str = "work", round_no: int = 0,
               step: int = 0, cached: bool = False, intent: str = "",
               inputs_json: str | None = None) -> dict:
        """Store one tool step; returns its summary (never the full result)."""
        member_id = _clean(member, 48) or "member"
        tool_id = _clean(tool, 80) or "tool"
        if inputs_json is None:
            try:
                inputs = json.dumps(arguments, ensure_ascii=False, default=str,
                                    sort_keys=True, separators=(",", ":"))
            except (TypeError, ValueError):
                inputs = str(arguments or "")
        else:
            inputs = str(inputs_json)
        inputs = _clean(inputs, 500)
        try:
            result = (observation if isinstance(observation, str)
                      else json.dumps(observation, ensure_ascii=False, default=str,
                                      separators=(",", ":")))
        except (TypeError, ValueError):
            result = str(observation or "")
        result = _clip(result, self.max_chars)
        with self._lock:
            self._counter += 1
            identifier = f"tr-{self._counter}"
            terms = _terms(f"{tool_id} {inputs} {result}")[:96]
            entry = {
                "id": identifier, "member": member_id, "intent": _clean(intent, 48),
                "tool": tool_id, "input": inputs, "result": result, "ok": bool(ok),
                "phase": _clean(phase, 24) or "work", "round": int(round_no or 0),
                "step": int(step or 0), "cached": bool(cached),
                "at": _now(), "terms": terms,
            }
            self._entries[identifier] = entry
            for term in terms:
                self._index.setdefault(term, OrderedDict())[identifier] = None
            self._trim_locked()
            self._revision += 1
            return self._summary_locked(entry)

    def search(self, query, limit: int = 5, *, exclude_member: str = "",
               member: str = "", tool: str = "", phase: str = "",
               round_no=None, ok=None) -> list[dict]:
        """Rank entries that share query terms; another member's step is data."""
        query_terms = _terms(str(query or ""))
        limit = max(1, min(10, int(limit or 5)))
        if not query_terms:
            return []
        with self._lock:
            scores: dict[str, int] = {}
            for term in query_terms[:12]:
                for identifier in self._index.get(term, {}):
                    scores[identifier] = scores.get(identifier, 0) + 1
            rows = []
            exclude_member = _clean(exclude_member, 48)
            member = _clean(member, 48)
            tool = _clean(tool, 80)
            phase = _clean(phase, 24)
            for identifier, matched in scores.items():
                entry = self._entries.get(identifier)
                if entry is None:
                    continue
                if exclude_member and entry["member"] == exclude_member:
                    continue
                if member and entry["member"] != member:
                    continue
                if tool and entry["tool"] != tool:
                    continue
                if phase and entry["phase"] != phase:
                    continue
                if round_no is not None:
                    try:
                        wanted_round = int(round_no)
                    except (TypeError, ValueError):
                        return []
                    if entry["round"] != wanted_round:
                        continue
                if ok is not None and entry["ok"] != bool(ok):
                    continue
                rows.append((matched, entry["at"], identifier))
            rows.sort(reverse=True)
            return [self._summary_locked(self._entries[identifier])
                    for _, _, identifier in rows[:limit]]

    def get(self, identifiers, limit: int = 5) -> list[dict]:
        """Full stored steps by id; unknown or malformed ids are skipped."""
        if isinstance(identifiers, str):
            identifiers = [identifiers]
        elif not isinstance(identifiers, (list, tuple, set)):
            identifiers = [] if identifiers in (None, "") else [identifiers]
        maximum = max(1, min(10, int(limit or 5)))
        selected = [identifier for identifier in list(identifiers)[:maximum]
                    if isinstance(identifier, str)]
        with self._lock:
            return [self._entry_locked(self._entries[identifier])
                    for identifier in selected if identifier in self._entries]

    def list(self, limit: int = 20, *, exclude_member: str = "",
             member: str = "") -> list[dict]:
        limit = max(1, min(40, int(limit or 20)))
        exclude_member = _clean(exclude_member, 48)
        member = _clean(member, 48)
        with self._lock:
            rows = []
            for entry in reversed(self._entries.values()):
                if exclude_member and entry["member"] == exclude_member:
                    continue
                if member and entry["member"] != member:
                    continue
                rows.append(self._summary_locked(entry))
                if len(rows) >= limit:
                    break
            return rows

    def stats(self) -> dict:
        with self._lock:
            cached = self._stats_cache
            if cached is not None and cached[0] == self._revision:
                return dict(cached[1])
            members = {entry["member"] for entry in self._entries.values()}
            tools = {entry["tool"] for entry in self._entries.values()}
            result = {
                "entries": len(self._entries), "terms": len(self._index),
                "members": len(members), "tools": len(tools),
                "failures": sum(1 for entry in self._entries.values() if not entry["ok"]),
                "rounds": len({entry["round"] for entry in self._entries.values()}),
                "capacity": self.max_entries,
            }
            self._stats_cache = (self._revision, result)
            return dict(result)

    def agents(self, limit: int = 16) -> list[dict]:
        """Per-member activity: entries, failures, tools and the newest step."""
        limit = max(1, min(64, int(limit or 16)))
        with self._lock:
            cached = self._agents_cache
            if cached is not None and cached[0] == self._revision:
                return [dict(row) for row in cached[1][:limit]]
            rows: dict[str, dict] = {}
            for entry in self._entries.values():
                row = rows.get(entry["member"])
                if row is None:
                    row = {"member": entry["member"], "entries": 0, "failed": 0,
                           "tools": set(), "rounds": set(), "last": 0.0}
                    rows[entry["member"]] = row
                row["entries"] += 1
                row["failed"] += 0 if entry["ok"] else 1
                row["tools"].add(entry["tool"])
                row["rounds"].add(entry["round"])
                row["last"] = max(row["last"], entry["at"])
            result = [{"member": row["member"], "entries": row["entries"],
                       "failed": row["failed"], "tools": len(row["tools"]),
                       "rounds": len(row["rounds"]), "last": row["last"]}
                      for row in rows.values()]
            result.sort(key=lambda item: (-item["entries"], item["member"]))
            self._agents_cache = (self._revision, result)
            return [dict(row) for row in result[:limit]]

    def tools(self, limit: int = 12) -> list[dict]:
        """Per-tool activity: calls, failures, members and the newest step."""
        limit = max(1, min(48, int(limit or 12)))
        with self._lock:
            cached = self._tools_cache
            if cached is not None and cached[0] == self._revision:
                return [dict(row) for row in cached[1][:limit]]
            rows: dict[str, dict] = {}
            for entry in self._entries.values():
                row = rows.get(entry["tool"])
                if row is None:
                    row = {"tool": entry["tool"], "calls": 0, "failed": 0,
                           "members": set(), "last": 0.0}
                    rows[entry["tool"]] = row
                row["calls"] += 1
                row["failed"] += 0 if entry["ok"] else 1
                row["members"].add(entry["member"])
                row["last"] = max(row["last"], entry["at"])
            result = [{"tool": row["tool"], "calls": row["calls"],
                       "failed": row["failed"], "members": len(row["members"]),
                       "last": row["last"]} for row in rows.values()]
            result.sort(key=lambda item: (-item["calls"], item["tool"]))
            self._tools_cache = (self._revision, result)
            return [dict(row) for row in result[:limit]]

    def digest(self, limit: int = 6) -> str:
        """A compact peer-process view for prompts and reports."""
        rows = self.list(limit=limit)
        if not rows:
            return "(no tool steps yet)"
        return "\n".join(
            f"- {item['id']} {item['member']} {item['tool']}"
            f" {'ok' if item['ok'] else 'FAILED'}: {item['snippet'][:180]}"
            for item in rows)[:2_000]

    def snapshot(self, limit: int = 24) -> list[dict]:
        return self.list(limit=limit)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # -- internals -------------------------------------------------------
    def _summary_locked(self, entry: dict) -> dict:
        return {
            "id": entry["id"], "member": entry["member"], "tool": entry["tool"],
            "phase": entry["phase"], "round": entry["round"], "step": entry["step"],
            "ok": entry["ok"], "cached": entry["cached"], "at": entry["at"],
            "snippet": _snippet(entry["result"], entry["terms"]),
        }

    def _entry_locked(self, entry: dict) -> dict:
        return {**self._summary_locked(entry), "input": entry["input"],
                "result": entry["result"]}

    def _trim_locked(self) -> None:
        while len(self._entries) > self.max_entries:
            identifier, entry = self._entries.popitem(last=False)
            for term in entry["terms"]:
                holders = self._index.get(term)
                if holders is None:
                    continue
                holders.pop(identifier, None)
                if not holders:
                    self._index.pop(term, None)
        while len(self._index) > self.max_terms:
            term = next(iter(self._index))
            holders = self._index.pop(term)
            for identifier in list(holders):
                entry = self._entries.get(identifier)
                if entry is not None and term in entry["terms"]:
                    entry["terms"].remove(term)


def _snippet(text: str, terms: list[str], limit: int = 280) -> str:
    """A short result window around the first matching term."""
    if not text:
        return ""
    lowered = text.lower()
    position = -1
    for term in terms:
        found = lowered.find(term)
        if found >= 0 and (position < 0 or found < position):
            position = found
    if position < 0:
        snippet = text[:limit]
    else:
        start = max(0, position - 80)
        snippet = text[start:start + limit]
        if start:
            snippet = "…" + snippet
    if len(text) > len(snippet):
        snippet = snippet.rstrip() + "…"
    return _clean(snippet, limit + 2)


class SwarmTodos:
    """A dependency-aware mission todolist that survives review rounds.

    Steps carry a stable id, owner, prerequisites, priority, evidence and a
    blocker reason.  ``replace`` is the planner path, ``add`` is append-only,
    and ``claim``/``complete``/``block``/``reopen`` are the member paths.
    """

    def __init__(self, limit: int = MAX_TODOS):
        self.limit = max(4, min(MAX_TODOS, int(limit or 0)))
        self._lock = threading.RLock()
        self._steps: list[dict] = []
        self._counter = 0

    def replace(self, value) -> list[dict]:
        """Replace the list while preserving known statuses by id or text."""
        raw = value
        if isinstance(value, dict):
            raw = value.get("todos", value.get("steps", value.get("plan", [])))
        if not isinstance(raw, (list, tuple)):
            return self.snapshot()["steps"]
        with self._lock:
            previous = {step["id"]: step for step in self._steps}
            by_text = {step["text"].lower(): step for step in self._steps}
            steps: list[dict] = []
            seen: set[str] = set()
            for item in list(raw)[:self.limit]:
                if isinstance(item, str):
                    item = {"text": item}
                if not isinstance(item, dict):
                    continue
                text = _clean(item.get("text") or item.get("title") or "", MAX_TODO_TEXT)
                if not text:
                    continue
                # ``add`` marks appended items fresh: an append must not inherit a
                # same-text step's status, owner or evidence from ``replace``.
                old = (None if item.get("_fresh") else
                       previous.get(_identifier(item.get("id"), ""))
                       or by_text.get(text.lower()))
                identifier = _identifier(item.get("id") or (old or {}).get("id"), "", 24)
                while not identifier or identifier in seen:
                    self._counter += 1
                    identifier = f"t{self._counter}"
                seen.add(identifier)
                status = str(item.get("status") or (old or {}).get("status") or "pending").lower()
                if status not in TODO_STATUSES:
                    status = "pending"
                depends_on = item.get("depends_on", (old or {}).get("depends_on", []))
                if isinstance(depends_on, str):
                    depends_on = [depends_on]
                dependencies = []
                for dep in (depends_on if isinstance(depends_on, list) else []):
                    value = _identifier(dep, "", 24)
                    if value and value != identifier and value not in dependencies:
                        dependencies.append(value)
                reason = _clean(item.get("blocked_reason") or item.get("reason")
                                or (old or {}).get("blocked_reason"), MAX_TODO_REASON)
                steps.append({
                    "id": identifier, "text": text, "status": status,
                    "owner": _identifier(item.get("owner") or (old or {}).get("owner"),
                                          "", 48),
                    "depends_on": dependencies[:8],
                    "evidence": _clean(item.get("evidence") or (old or {}).get("evidence"),
                                       MAX_TODO_EVIDENCE),
                    "priority": _priority(item.get("priority", (old or {}).get("priority", 5))),
                    "blocked_reason": reason if status == "blocked" else "",
                    "created": (old or {}).get("created") or _now(),
                    "updated": _now(),
                })
            known = {step["id"] for step in steps}
            for step in steps:
                # A full replacement that drops a completed prerequisite must not
                # leave its dependants blocked on an id that no longer exists.
                step["depends_on"] = [dep for dep in step["depends_on"] if dep in known]
            self._steps = self._break_cycles_locked(steps)
            return self.snapshot()["steps"]

    def update(self, value) -> list[dict]:
        return self.replace(value)

    def add(self, value) -> list[dict]:
        """Append steps without removing or reordering existing work.

        An appended step starts from its own fields: a repeated text never
        inherits the existing step's status, owner, evidence or priority.
        """
        raw = value
        if isinstance(value, dict):
            raw = value.get("todos", value.get("steps", [value]))
        if not isinstance(raw, (list, tuple)):
            return self.snapshot()["steps"]
        with self._lock:
            room = self.limit - len(self._steps)
            if room <= 0:
                return self.snapshot()["steps"]
            combined = [dict(step) for step in self._steps]
            used_text = {step["text"].lower() for step in self._steps}
            for item in raw:
                if len(combined) - len(self._steps) >= room:
                    break
                if isinstance(item, str):
                    text = _clean(item, MAX_TODO_TEXT)
                    if not text or text.lower() in used_text:
                        continue
                    used_text.add(text.lower())
                    combined.append({"text": text, "_fresh": True})
                elif isinstance(item, dict):
                    text = _clean(item.get("text") or item.get("title") or "",
                                  MAX_TODO_TEXT)
                    if not text:
                        continue
                    if text.lower() in used_text and not str(item.get("id") or "").strip():
                        continue
                    used_text.add(text.lower())
                    combined.append({**item, "_fresh": True})
            return self.replace(combined)

    def claim(self, step_id: str, owner: str, *, force: bool = False) -> dict | None:
        """Mark one step active for an owner; another owner's claim is kept."""
        step_id = _identifier(step_id, "", 24)
        owner = _identifier(owner, "", 48)
        if not step_id or not owner:
            return None
        with self._lock:
            done = {step["id"] for step in self._steps if step["status"] == "done"}
            for step in self._steps:
                if step["id"] != step_id:
                    continue
                if step["status"] == "done":
                    return None
                if step["status"] == "blocked" and not force:
                    # An explicit blocker survives a later phase; only a planner
                    # update or a forced claim may clear it.
                    return None
                if step["owner"] and step["owner"] != owner and not force:
                    return None
                if any(dep not in done for dep in step["depends_on"]) and not force:
                    return None
                step["owner"] = owner
                step["status"] = "active"
                step["blocked_reason"] = ""
                step["updated"] = _now()
                return dict(step)
        return None

    def claim_next(self, owner: str, *, force: bool = False) -> dict | None:
        """Claim the highest-priority ready step this owner may take."""
        owner = _identifier(owner, "", 48)
        for step in self.frontier():
            if step["owner"] and step["owner"] != owner:
                continue
            claimed = self.claim(step["id"], owner, force=force)
            if claimed is not None:
                return claimed
        return None

    def release(self, step_id: str) -> bool:
        """Return an active step to the ready pool and clear its owner."""
        return self._transition(step_id, "pending", clear_owner=True)

    def complete(self, step_id: str, evidence: str = "") -> bool:
        return self.set_status(step_id, "done", evidence=evidence)

    def block(self, step_id: str, reason: str = "") -> bool:
        return self.set_status(step_id, "blocked", reason=reason)

    def reopen(self, step_id: str) -> bool:
        return self._transition(step_id, "pending")

    def remove(self, step_id: str) -> bool:
        step_id = _identifier(step_id, "", 24)
        with self._lock:
            kept = [step for step in self._steps if step["id"] != step_id]
            if len(kept) == len(self._steps):
                return False
            self._steps = kept
            known = {step["id"] for step in kept}
            for step in kept:
                step["depends_on"] = [dep for dep in step["depends_on"] if dep in known]
            return True

    def prune_owners(self, known) -> int:
        """Clear owners naming a member that does not exist in this run."""
        if isinstance(known, str):
            known = [known]
        elif isinstance(known, dict):
            known = list(known)
        elif not isinstance(known, (list, tuple, set, frozenset)):
            return 0
        allowed = {_identifier(owner, "", 48) for owner in known if _identifier(owner, "", 48)}
        changed = 0
        with self._lock:
            for step in self._steps:
                if step["owner"] and step["owner"] not in allowed:
                    step["owner"] = ""
                    step["updated"] = _now()
                    changed += 1
        return changed

    def mark_owner(self, owner: str, status: str, evidence: str = "") -> bool:
        """Advance every step owned by one member; used when a member stops.

        A completed step is terminal, and a phase that starts or finishes does
        not clear an explicit blocker; only the member's own status action does.
        """
        owner = _identifier(owner, "", 48)
        if not owner or status not in TODO_STATUSES:
            return False
        changed = False
        with self._lock:
            for step in self._steps:
                if step["owner"] != owner:
                    continue
                if step["status"] != status:
                    if step["status"] == "done" and status != "done":
                        continue  # no later phase may reopen or block completed work
                    if (step["status"] == "blocked" and status in {"active", "done"}
                            and step.get("blocked_reason")):
                        # An explicit blocker (a reason recorded by the member or the
                        # planner) survives a later phase.  A reasonless blocker is
                        # phase-imposed, so a later successful phase clears it.
                        continue
                    step["status"] = status
                    changed = True
                if status == "done" and evidence and not step.get("evidence"):
                    step["evidence"] = _clean(evidence, MAX_TODO_EVIDENCE)
                if status != "blocked" and step.get("blocked_reason"):
                    step["blocked_reason"] = ""
                step["updated"] = _now()
        return changed

    def set_status(self, step_id: str, status: str, evidence: str = "",
                   reason: str = "") -> bool:
        if status not in TODO_STATUSES:
            return False
        step_id = _identifier(step_id, "", 24)
        with self._lock:
            for step in self._steps:
                if step["id"] != step_id:
                    continue
                step["status"] = status
                if evidence:
                    step["evidence"] = _clean(evidence, MAX_TODO_EVIDENCE)
                step["blocked_reason"] = (
                    _clean(reason, MAX_TODO_REASON) if status == "blocked" else "")
                step["updated"] = _now()
                return True
        return False

    def frontier(self) -> list[dict]:
        """Ready pending/active steps, highest priority first."""
        with self._lock:
            done = {step["id"] for step in self._steps if step["status"] == "done"}
            rows = []
            for index, step in enumerate(self._steps):
                if step["status"] not in {"pending", "active"}:
                    continue
                if all(dep in done for dep in step["depends_on"]):
                    priority = step.get("priority")
                    priority = 5 if priority is None else int(priority)
                    rows.append((-priority, index, step))
            rows.sort(key=lambda row: (row[0], row[1]))
            return [dict(row[2]) for row in rows]

    def blocked(self, limit: int = 12) -> list[dict]:
        """Steps that cannot start, with the prerequisites still missing."""
        with self._lock:
            done = {step["id"] for step in self._steps if step["status"] == "done"}
            rows = []
            for step in self._steps:
                waiting = [dep for dep in step["depends_on"] if dep not in done]
                if step["status"] == "blocked" or (
                        step["status"] in {"pending", "active"} and waiting):
                    rows.append({**dict(step), "waiting_on": waiting})
            return rows[:max(1, min(self.limit, int(limit or 12)))]

    def progress(self) -> dict:
        with self._lock:
            return self._progress_locked()

    def search(self, query, limit: int = 12) -> list[dict]:
        """Rank steps by text, owner, evidence or blocker overlap."""
        terms = _terms(str(query or ""))[:12]
        if not terms:
            return []
        with self._lock:
            rows = []
            for index, step in enumerate(self._steps):
                haystack = (f"{step['text']} {step['owner']} {step['evidence']} "
                            f"{step['blocked_reason']}").lower()
                matched = sum(1 for term in terms if term in haystack)
                if matched:
                    rows.append((matched, -index, step))
            rows.sort(key=lambda row: (-row[0], -row[1]))
            return [dict(row[2]) for row in
                    rows[:max(1, min(self.limit, int(limit or 12)))]]

    def snapshot(self) -> dict:
        with self._lock:
            steps = [dict(step) for step in self._steps]
            progress = self._progress_locked()
            return {
                "steps": steps, "counts": dict(progress["counts"]),
                "total": progress["total"], "done": progress["done"],
                "frontier": list(progress["frontier"]), "progress": progress,
                "blocked": progress["blocked"], "owners": progress["owners"],
                "percent": progress["percent"], "next": progress["next"],
            }

    def digest(self, limit: int = 16) -> str:
        with self._lock:
            if not self._steps:
                return "(no mission todolist)"
            done = {step["id"] for step in self._steps if step["status"] == "done"}
            ready = {step["id"] for step in self._steps
                     if step["status"] in {"pending", "active"}
                     and all(dep in done for dep in step["depends_on"])}
            lines = []
            for step in self._steps[:max(1, int(limit or 16))]:
                owner = f" @{step['owner']}" if step["owner"] else ""
                deps = (f" after {', '.join(step['depends_on'])}"
                        if step["depends_on"] else "")
                evidence = f" — {step['evidence']}" if step["evidence"] else ""
                reason = (f" [blocked: {step['blocked_reason']}]"
                          if step["status"] == "blocked" and step["blocked_reason"] else "")
                priority = (f" p{step['priority']}" if step.get("priority", 5) != 5 else "")
                marker = "*" if step["id"] in ready else " "
                lines.append(f"-{marker}[{step['status']}] {step['id']}: {step['text']}"
                             f"{owner}{priority}{deps}{evidence}{reason}")
            return "\n".join(lines)[:2_800]

    def __len__(self) -> int:
        with self._lock:
            return len(self._steps)

    # -- internals -------------------------------------------------------
    def _transition(self, step_id: str, status: str, *, clear_owner: bool = False) -> bool:
        step_id = _identifier(step_id, "", 24)
        if not step_id or status not in TODO_STATUSES:
            return False
        with self._lock:
            for step in self._steps:
                if step["id"] != step_id:
                    continue
                step["status"] = status
                if clear_owner:
                    step["owner"] = ""
                step["blocked_reason"] = ""
                step["updated"] = _now()
                return True
        return False

    def _progress_locked(self) -> dict:
        counts = {state: 0 for state in TODO_STATUSES}
        for step in self._steps:
            counts[step["status"]] = counts.get(step["status"], 0) + 1
        total = len(self._steps)
        done = counts["done"]
        done_ids = {step["id"] for step in self._steps if step["status"] == "done"}
        ready = []
        for index, step in enumerate(self._steps):
            if step["status"] in {"pending", "active"} and all(
                    dep in done_ids for dep in step["depends_on"]):
                priority = step.get("priority")
                priority = 5 if priority is None else int(priority)
                ready.append((-priority, index, step))
        ready.sort(key=lambda row: (row[0], row[1]))
        active = [step["id"] for step in self._steps if step["status"] == "active"]
        next_step = dict(ready[0][2]) if ready else None
        blocked = []
        for step in self._steps:
            waiting = [dep for dep in step["depends_on"] if dep not in done_ids]
            if step["status"] == "blocked" or (
                    step["status"] in {"pending", "active"} and waiting):
                blocked.append({**dict(step), "waiting_on": waiting})
        owners: dict[str, dict] = {}
        for step in self._steps:
            owner = step["owner"] or "(unassigned)"
            row = owners.get(owner)
            if row is None:
                row = {"owner": owner, "total": 0, "done": 0, "active": 0,
                       "pending": 0, "blocked": 0}
                owners[owner] = row
            row["total"] += 1
            row[step["status"]] += 1
        return {
            "total": total, "done": done,
            "percent": int(round(100.0 * done / total)) if total else 0,
            "counts": counts, "frontier": [row[2]["id"] for row in ready],
            "next": next_step, "active": active, "blocked": blocked[:12],
            "owners": sorted(owners.values(),
                             key=lambda item: (-item["total"], item["owner"])),
        }

    @staticmethod
    def _break_cycles_locked(steps: list[dict]) -> list[dict]:
        """Drop prerequisite edges that close a cycle, keeping the list usable."""
        by_id = {step["id"]: step for step in steps}
        state: dict[str, int] = {}

        def visit(identifier: str) -> None:
            state[identifier] = 1
            for dep in list(by_id[identifier]["depends_on"]):
                if dep not in by_id:
                    continue
                if state.get(dep) == 1:
                    by_id[identifier]["depends_on"].remove(dep)
                elif state.get(dep, 0) == 0:
                    visit(dep)
            state[identifier] = 2

        for identifier in list(by_id):
            if state.get(identifier, 0) == 0:
                visit(identifier)
        return steps


class SwarmTimeline:
    """A bounded, de-duplicated activity log for one mission."""

    def __init__(self, limit: int = MAX_TIMELINE_ENTRIES):
        self.limit = max(8, min(MAX_TIMELINE_ENTRIES, int(limit or 0)))
        self._lock = threading.RLock()
        self._entries: list[dict] = []
        self._counts: dict[str, int] = {}
        self._counter = 0

    def record(self, kind: str, text, *, actor: str = "", ref: str = "",
               round_no: int = 0) -> dict | None:
        """Add one event; an immediately repeated event is ignored."""
        kind = kind if kind in TIMELINE_KINDS else "note"
        text = _clean(text, MAX_TIMELINE_TEXT)
        if not text:
            return None
        actor = _clean(actor, 48)
        ref = _clean(ref, 80)
        with self._lock:
            if self._entries:
                last = self._entries[-1]
                if (last["kind"], last["text"], last["actor"], last["ref"]) == (
                        kind, text, actor, ref):
                    return None
            self._counter += 1
            entry = {"id": f"ev-{self._counter}", "kind": kind, "text": text,
                     "actor": actor, "ref": ref, "round": int(round_no or 0),
                     "at": _now()}
            self._entries.append(entry)
            if len(self._entries) > self.limit:
                del self._entries[:len(self._entries) - self.limit]
            self._counts[kind] = self._counts.get(kind, 0) + 1
            return dict(entry)

    def list(self, limit: int = 20, *, kinds=None) -> list[dict]:
        if isinstance(kinds, str):
            kinds = [kinds]
        elif isinstance(kinds, dict):
            kinds = list(kinds)
        elif kinds not in (None, "", [], ()):
            if not isinstance(kinds, (list, tuple, set, frozenset)):
                return []
        allowed = ({str(kind).lower() for kind in kinds} & TIMELINE_KINDS
                   if kinds else None)
        with self._lock:
            take = max(1, min(self.limit, int(limit or 20)))
            rows = []
            for entry in reversed(self._entries):
                if allowed is not None and entry["kind"] not in allowed:
                    continue
                rows.append(dict(entry))
                if len(rows) >= take:
                    break
            rows.reverse()
            return rows

    def latest(self, kind: str = "") -> dict | None:
        rows = self.list(limit=1, kinds=[kind] if kind else None)
        return rows[-1] if rows else None

    def digest(self, limit: int = 6) -> str:
        rows = self.list(limit=limit)
        if not rows:
            return "(no mission activity)"
        return "\n".join(
            f"- [{entry['kind']}] {entry['text']}"
            + (f" ({entry['actor']})" if entry["actor"] else "")
            for entry in rows)[:2_000]

    def stats(self) -> dict:
        with self._lock:
            return {"entries": len(self._entries), "recorded": self._counter,
                    "kinds": dict(self._counts), "capacity": self.limit}

    def snapshot(self, limit: int = 16) -> dict:
        return {"entries": self.list(limit=limit), "stats": self.stats()}

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def mission_snapshot(graph: SwarmGraph, todos: SwarmTodos, trace: SwarmTrace,
                     timeline: SwarmTimeline, *, node_limit: int = 48,
                     edge_limit: int = 80, timeline_limit: int = 16,
                     trace_limit: int = 16, include_traces: bool = False) -> dict:
    """One bounded view shared by events, results, snapshots and the UI."""
    todo_state = todos.snapshot()
    graph_state = graph.snapshot(node_limit=node_limit, edge_limit=edge_limit)
    payload = {
        "todos": todo_state,
        "graph": graph_state,
        "trace": trace.stats(),
        "trace_agents": trace.agents(),
        "timeline": timeline.snapshot(limit=timeline_limit),
        "progress": todo_state["progress"],
        "criteria": [dict(node) for node in graph_state.get("criteria") or []],
        "convergence": round(graph.convergence(), 3),
    }
    if include_traces:
        payload["traces"] = trace.snapshot(limit=trace_limit)
    return payload


def mission_report(graph: SwarmGraph, todos: SwarmTodos, trace: SwarmTrace,
                   timeline: SwarmTimeline, *, goal: str = "",
                   limit: int = 24) -> str:
    """A Markdown hand-off that a person or the leader can read in one place."""
    limit = max(4, min(MAX_TODOS, int(limit or 24)))
    progress = todos.progress()
    todo_state = todos.snapshot()
    criteria = graph.find("criterion")
    findings = graph.find("finding")[-max(1, limit // 2):]
    hints = [node for node in graph.find("hint")
             if node["status"] in {"open", "blocked"}][-max(1, limit // 2):]
    blocked_intents = [node for node in graph.find("intent")
                       if node["status"] == "blocked"][-max(1, limit // 2):]
    lines = ["# Mission report"]
    if goal:
        lines.append(f"Goal: {_clean(goal, 800)}")
    lines.append(
        f"Progress: {progress['done']}/{progress['total']} todos done "
        f"({progress['percent']}%); {progress['counts']['active']} active, "
        f"{progress['counts']['blocked']} blocked."
        if progress["total"] else "Progress: no todolist was created.")
    if criteria:
        met = sum(1 for node in criteria if node["status"] == "done")
        lines.append(f"\n## Success criteria ({met}/{len(criteria)} met)")
        for node in criteria[:limit]:
            lines.append(f"- [{node['status']}] {node['label']}"
                         + (f": {_clean(node['text'], 220)}" if node["text"] else ""))
    if todo_state["steps"]:
        lines.append("\n## Todolist")
        for step in todo_state["steps"][:limit]:
            suffix = ""
            if step["owner"]:
                suffix += f" @{step['owner']}"
            if step["depends_on"]:
                suffix += f" after {', '.join(step['depends_on'])}"
            if step["status"] == "blocked" and step["blocked_reason"]:
                suffix += f" - {step['blocked_reason']}"
            if step["evidence"]:
                suffix += f" - evidence: {step['evidence']}"
            lines.append(f"- [{step['status']}] {step['id']}: {step['text']}{suffix}")
    if findings:
        lines.append("\n## Findings")
        for node in findings:
            lines.append(f"- {node['label']}"
                         + (f": {_clean(node['text'], 240)}" if node["text"] else ""))
    if hints:
        lines.append("\n## Open hints")
        for node in hints:
            lines.append(f"- [{node['status']}] {node['label']}"
                         + (f": {_clean(node['text'], 240)}" if node["text"] else ""))
    if blocked_intents:
        lines.append("\n## Blocked work")
        for node in blocked_intents:
            lines.append(f"- {node['label']}"
                         + (f": {_clean(node['text'], 240)}" if node["text"] else ""))
    activity = timeline.digest(limit=8)
    lines.append("\n## Recent activity")
    lines.append(activity)
    stats = trace.stats()
    lines.append(f"\n## Process\n{stats['entries']} tool step(s) from "
                 f"{stats['members']} member(s), {stats['failures']} failure(s).")
    return "\n".join(lines)[:6_000]


__all__ = [
    "EDGE_KINDS", "MAX_TODOS", "MEMBER_NODE_KINDS", "NODE_KINDS", "NODE_STATUSES",
    "TIMELINE_KINDS", "TODO_STATUSES",
    "SwarmGraph", "SwarmTimeline", "SwarmTodos", "SwarmTrace",
    "mission_report", "mission_snapshot",
]
