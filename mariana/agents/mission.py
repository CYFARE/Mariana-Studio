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
MAX_COLD_NODES = 2_000
COLD_DIGEST_SIZE = 8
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
_IDENTIFIER = re.compile(r"[^a-z0-9]+")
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
    text = str(value or "")
    if not (text.isascii() and not any(
            char in text for char in ("  ", "\t", "\n", "\r", "\f", "\v"))):
        text = _SPACE.sub(" ", text)
    return text.strip()[:limit]


def _clip(value, limit: int) -> str:
    """Cap stored process text while keeping line breaks and indentation."""
    text = str(value or "").replace("\x00", "")
    return text[:max(0, int(limit or 0))]


def _now() -> float:
    return time.time()


def _int(value, default=0):
    """Integer coercion for untrusted numeric fields; ``default`` on failure."""
    try:
        return int(0 if value is None else value)
    except (TypeError, ValueError, OverflowError):
        return default


def _priority(value) -> int:
    """A bounded work priority; 9 is most urgent."""
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return 5
    return max(0, min(MAX_TODO_PRIORITY, number))


def _identifier(value, fallback: str = "", limit: int = 24) -> str:
    """Canonical todo id or owner, matching the coordinator's id cleaner."""
    candidate = _IDENTIFIER.sub("-", str(value or "").lower()).strip("-")
    return (candidate or fallback)[:limit]


def _terms(text: str) -> list[str]:
    """Unique lowercase index terms, including path components."""
    found: list[str] = []
    seen: set[str] = set()
    lowered = str(text or "").lower()
    for token in _TOKEN.findall(lowered):
        if token[-1] in "._-/\\":
            token = token.rstrip("._-/\\")
            if not token:
                continue
        if len(token) < 2 or token in _STOPWORDS:
            continue
        if token not in seen:
            seen.add(token)
            found.append(token)
        if not token.isalnum():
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
        # Claim lookups are hot on every member mission add.  Keep exact and
        # case/whitespace-normalised indexes so neither an idempotent repeat nor
        # a peer's corroborating claim needs a scan over the whole graph.
        self._claims: dict[tuple[str, str, str, str], str] = {}
        self._similar: dict[tuple[str, str, str], str] = {}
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
        self._digest_cache: tuple[int, int, int, str] | None = None
        # Cold archive: nodes evicted by the hard cap stay searchable and
        # restorable instead of disappearing from a long run's memory.
        self._cold: OrderedDict[str, dict] = OrderedDict()
        self._cold_generation = 0
        self._cold_digest_cache: tuple[int, int, int, list[dict]] | None = None
        # Search rebuilds each node's lowercased haystack only when the graph
        # revision changes; repeated mission searches reuse the joined text.
        self._search_cache_key: tuple[int, int] | None = None
        self._search_haystacks: dict[str, str] = {}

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
            if node_id and node_id in self._nodes:
                node = self._nodes[node_id]
                old_keys = self._claim_keys_locked(node)
                changed = self._patch_locked(
                    node_id, label=label, text=text, status=status,
                    author=author, round_no=round_no)
                for ref in list(anchors or [])[:MAX_ANCHORS_PER_NODE]:
                    changed = self._anchor_locked(node_id, ref) or changed
                if parent:
                    changed = self._add_edge_locked(parent, node_id, edge_kind) or changed
                if changed:
                    self._reindex_node_locked(node, old_keys)
                    self._revision += 1
                return self._view_locked(node)
            self._revision += 1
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
                "status": status, "author": _clean(author, 48), "round": _int(round_no, 0),
                "at": _now(), "anchors": [],
            }
            # An active node always wins over a stale archived copy of the id.
            if self._cold.pop(identifier, None) is not None:
                self._cold_generation += 1
                self._cold_digest_cache = None
            self._nodes[identifier] = node
            self._evict_nodes_locked()
            self._index_node_locked(node)
            for ref in list(anchors or [])[:MAX_ANCHORS_PER_NODE]:
                self._anchor_locked(identifier, ref)
            if parent:
                self._add_edge_locked(parent, identifier, edge_kind)
            return self._view_locked(node)

    def update(self, node_id: str, **fields) -> bool:
        """Patch a known node; unknown fields and invalid statuses are ignored."""
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return False
            old_keys = self._claim_keys_locked(node)
            if self._patch_locked(node_id, **fields):
                self._reindex_node_locked(node, old_keys)
                self._revision += 1
            return True

    def anchor(self, node_id: str, ref) -> bool:
        """Tie a node to a file, tool or artifact; duplicates are free."""
        with self._lock:
            if not self._anchor_locked(node_id, ref):
                return False
            self._revision += 1
            return True

    def anchor_many(self, node_id: str, refs) -> list[str]:
        """Tie several refs to one node in a single lock and revision pass."""
        added: list[str] = []
        with self._lock:
            for ref in refs:
                if self._anchor_locked(node_id, ref):
                    added.append(_clean(ref, 240))
            if added:
                self._revision += 1
        return added

    def add_edge(self, source: str, target: str, kind: str = "related",
                 label: str = "") -> bool:
        with self._lock:
            if not self._add_edge_locked(source, target, kind, label):
                return False
            self._revision += 1
            return True

    def corroborate(self, node_id: str, author: str, *, parent: str = "",
                    edge_kind: str = "proves", anchors=()) -> bool:
        """Attach a peer's anchors and attributed support to an existing claim.

        The edge records the corroborating member as its support author even
        when the lineage source is a shared intent node, so consolidation can
        promote a fact that independent members confirmed.
        """
        author = _clean(author, 48)
        if not author:
            return False
        if not isinstance(anchors, (list, tuple)):
            anchors = []
        with self._lock:
            if node_id not in self._nodes:
                return False
            changed = False
            for ref in list(anchors or [])[:MAX_ANCHORS_PER_NODE]:
                changed = self._anchor_locked(node_id, ref) or changed
            if parent and parent in self._nodes and parent != node_id:
                kind = edge_kind if edge_kind in EDGE_KINDS else "proves"
                changed = self._add_edge_locked(
                    parent, node_id, kind, "", support_author=author) or changed
            if changed:
                self._revision += 1
            return changed

    def get(self, node_id: str) -> dict | None:
        with self._lock:
            node = self._nodes.get(node_id)
            return self._view_locked(node) if node is not None else None

    # -- cold archive ----------------------------------------------------
    def cold_count(self) -> int:
        with self._lock:
            return len(self._cold)

    def cold_snapshot(self, limit: int = 24) -> list[dict]:
        """Newest archived nodes, bounded; each carries its old edges."""
        take = max(1, min(100, int(limit or 24)))
        with self._lock:
            entries = list(self._cold.values())[-take:]
            return [{**self._view_locked(entry["node"]), "cold": True,
                     "edges": [dict(edge) for edge in entry.get("edges") or []]}
                    for entry in reversed(entries)]

    def cold_digests(self, limit: int = 8, chars: int = 280) -> list[dict]:
        """Compact deterministic digests of archived nodes, newest first."""
        take = max(1, min(32, int(limit or 8)))
        size = max(80, min(2_000, int(chars or 280)))
        with self._lock:
            cached = self._cold_digest_cache
            if cached is not None and cached[:3] == (
                    self._cold_generation, take, size):
                return [dict(row) for row in cached[3]]
            entries = list(self._cold.values())
            digests = []
            per_item = max(32, size // max(1, COLD_DIGEST_SIZE))
            for index in range(0, len(entries), COLD_DIGEST_SIZE):
                chunk = entries[index:index + COLD_DIGEST_SIZE]
                parts = []
                members = []
                for entry in chunk:
                    node = entry["node"]
                    text = _clean(node.get("text"), per_item)
                    parts.append(
                        f"[{node['kind']}/{node['status']}] {_clean(node['label'], 80)}"
                        + (f": {text}" if text else ""))
                    members.append(node["id"])
                digests.append({
                    "id": f"cold-{index // COLD_DIGEST_SIZE + 1}",
                    "body": _clean("; ".join(parts), size),
                    "member_count": len(chunk),
                    "members": members,
                })
            result = list(reversed(digests[-take:]))
            self._cold_digest_cache = (self._cold_generation, take, size, result)
            return [dict(row) for row in result]

    def expand_cold(self, target: str):
        """Expand a cold digest id or restore one archived node with its edges."""
        key = str(target or "").strip()
        if not key:
            return None
        with self._lock:
            if key.startswith("cold-"):
                try:
                    number = int(key.split("-", 1)[1])
                except (TypeError, ValueError):
                    return None
                entries = list(self._cold.values())
                start = (number - 1) * COLD_DIGEST_SIZE
                if number < 1 or start >= len(entries):
                    return None
                chunk = entries[start:start + COLD_DIGEST_SIZE]
                return {"id": key, "nodes": [
                    {**self._view_locked(entry["node"]), "cold": True,
                     "edges": [dict(edge) for edge in entry.get("edges") or []]}
                    for entry in chunk], "member_count": len(chunk)}
            entry = self._cold.get(key)
            if entry is None:
                return None
            return {**self._view_locked(entry["node"]), "cold": True,
                    "edges": [dict(edge) for edge in entry.get("edges") or []]}

    def restore_node(self, node_id: str) -> dict | None:
        """Bring an archived node back into the active graph."""
        node_id = str(node_id or "").strip()
        with self._lock:
            if node_id in self._nodes:
                return self._view_locked(self._nodes[node_id])
            entry = self._cold.pop(node_id, None)
            if entry is None:
                return None
            node = entry["node"]
            self._nodes[node["id"]] = node
            self._index_node_locked(node)
            saved_anchors = list(node.get("anchors") or [])
            node["anchors"] = []
            for ref in saved_anchors:
                self._anchor_locked(node["id"], ref)
            for edge in entry.get("edges") or []:
                self._add_edge_locked(edge.get("source"), edge.get("target"),
                                      edge.get("kind"), edge.get("label") or "",
                                      edge.get("support_author") or "")
            # Make room from the active graph without immediately re-evicting
            # the node the caller explicitly restored.
            self._evict_nodes_locked(protect={node["id"]})
            self._revision += 1
            self._cold_generation += 1
            self._cold_digest_cache = None
            return self._view_locked(self._nodes.get(node["id"], node))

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
        key = (kind, label, text, author)
        with self._lock:
            node = self._nodes.get(self._claims.get(key, ""))
            if node is not None and self._claim_tuple(node) == key:
                return self._view_locked(node)
            for candidate in self._nodes.values():
                if self._claim_tuple(candidate) == key:
                    self._claims.setdefault(key, candidate["id"])
                    return self._view_locked(candidate)
        return None

    def find_similar_claim(self, kind: str, label, text="") -> dict | None:
        """A claim with the same kind and normalised label/text from any author.

        Concurrent members often record the same fact with different casing or
        whitespace.  Returning the existing node lets the coordinator attach the
        peer's anchor and lineage edge as corroboration instead of adding a
        duplicate that consolidation would have to merge later.
        """
        kind = kind if kind in NODE_KINDS else "fact"
        label = _clean(label, MAX_LABEL) or kind
        text = _clean(text, MAX_NODE_TEXT)
        key = (kind, self._normalise_claim(label), self._normalise_claim(text))
        with self._lock:
            node = self._nodes.get(self._similar.get(key, ""))
            if node is not None and self._similar_tuple(node) == key:
                return self._view_locked(node)
            for candidate in self._nodes.values():
                if self._similar_tuple(candidate) == key:
                    self._similar.setdefault(key, candidate["id"])
                    return self._view_locked(candidate)
        return None

    def search(self, query, *, kinds=None, limit: int = 8,
               include_cold: bool = True) -> list[dict]:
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
        cap = max(1, min(20, int(limit or 8)))
        with self._lock:
            cache_key = (self._revision, self._cold_generation)
            if self._search_cache_key != cache_key:
                self._search_haystacks.clear()
                self._search_cache_key = cache_key
            haystacks = self._search_haystacks

            def rows_for(nodes, cold: bool):
                result = []
                for node in nodes:
                    if allowed is not None and node["kind"] not in allowed:
                        continue
                    identifier = node["id"]
                    haystack = haystacks.get(identifier)
                    if haystack is None:
                        haystack = (f"{node['label']} {node['text']} "
                                    + " ".join(node["anchors"])).lower()
                        haystacks[identifier] = haystack
                    matched = 0
                    for term in terms:
                        if term in haystack:
                            matched += 1
                    if matched:
                        result.append((matched, node["at"], identifier, cold))
                return result

            active = rows_for(self._nodes.values(), False)
            cold_rows = rows_for(
                (entry["node"] for entry in self._cold.values()), True
            ) if include_cold else []
            # Active hits always rank before archived hits at the same score.
            active.sort(reverse=True)
            cold_rows.sort(reverse=True)
            result = []
            for matched, at, identifier, cold in active + cold_rows:
                if len(result) >= cap:
                    break
                if cold:
                    entry = self._cold.get(identifier)
                    if entry is not None:
                        result.append({**self._view_locked(entry["node"]), "cold": True})
                else:
                    node = self._nodes.get(identifier)
                    if node is not None:
                        result.append(self._view_locked(node))
            return result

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
                intents: list[dict] = []
                hints: list[dict] = []
                for node in self._nodes.values():
                    if node["kind"] == "intent" and node["status"] in {"open", "active"}:
                        intents.append(self._view_locked(node))
                    elif node["kind"] == "hint" and node["status"] in {"open", "blocked"}:
                        hints.append(self._view_locked(node))
                self._frontier_cache = (self._revision, intents, hints)
            # Intents are a member's own assigned work, so they lead the frontier
            # and are kept first when the view is truncated; the newest hints fill
            # whatever space remains.
            chosen = intents[-limit:]
            room = max(0, limit - len(chosen))
            return [{**node, "anchors": list(node["anchors"])}
                    for node in chosen + (hints[-room:] if room else [])]

    # -- summaries -------------------------------------------------------
    def coverage(self) -> dict:
        with self._lock:
            cached = self._coverage_cache
            if cached is not None and cached[0] == self._revision:
                return dict(cached[1])
            counts = {kind: 0 for kind in NODE_KINDS}
            files = tools = 0
            contributors = set()
            open_criteria = met_criteria = blocked_intents = 0
            blocked_hints = open_intents = 0
            for node in self._nodes.values():
                kind = node["kind"]
                status = node["status"]
                counts[kind] = counts.get(kind, 0) + 1
                if node["author"]:
                    contributors.add(node["author"])
                if kind == "criterion":
                    if status in {"open", "active"}:
                        open_criteria += 1
                    elif status == "done":
                        met_criteria += 1
                elif kind == "intent":
                    if status == "blocked":
                        blocked_intents += 1
                    if status in {"open", "active"}:
                        open_intents += 1
                elif kind == "hint" and status == "blocked":
                    blocked_hints += 1
            for ref in self._by_anchor:
                if ref.startswith(("file:", "path:")):
                    files += 1
                elif ref.startswith("tool:"):
                    tools += 1
            result = {
                "nodes": len(self._nodes), "edges": len(self._edges),
                "anchors": len(self._by_anchor), "files": files, "tools": tools,
                "intents": counts["intent"], "facts": counts["fact"],
                "findings": counts["finding"], "hints": counts["hint"],
                "criteria": counts["criterion"],
                "open_criteria": open_criteria,
                "met_criteria": met_criteria,
                "contributors": len(contributors),
                "blocked_intents": blocked_intents,
                "blocked_hints": blocked_hints,
                "open_intents": open_intents,
            }
            self._coverage_cache = (self._revision, result)
            return dict(result)

    def digest(self, limit: int = 14, text_chars: int = 220) -> str:
        """A compact planner/member prompt view, never larger than ~3.5 KB."""
        limit = max(1, int(limit or 14))
        text_chars = max(40, int(text_chars or 220))
        with self._lock:
            cached = self._digest_cache
            if cached is not None and cached[:3] == (self._revision, limit, text_chars):
                return cached[3]
            coverage = self.coverage()
            lines = [
                (f"Mission graph: {coverage['intents']} intents, {coverage['facts']} facts, "
                 f"{coverage['findings']} findings, {coverage['hints']} hints, "
                 f"{coverage['anchors']} anchors ({coverage['files']} files, "
                 f"{coverage['tools']} tools).")
            ]
            criteria: list[dict] = []
            criteria_open: list[dict] = []
            others: list[dict] = []
            recent: list[dict] = []
            for node in self._nodes.values():
                kind = node["kind"]
                status = node["status"]
                if kind == "criterion":
                    criteria.append(node)
                    if status in {"open", "active", "blocked"}:
                        criteria_open.append(node)
                elif kind in {"fact", "finding"}:
                    recent.append(node)
                elif ((kind == "intent"
                       and status in {"open", "active", "blocked"})
                      or (kind == "hint" and status in {"open", "blocked"})):
                    others.append(node)
            if criteria:
                met = sum(1 for node in criteria if node["status"] == "done")
                open_labels = [f"{node['id']} {node['label']}" for node in criteria
                               if node["status"] != "done"][:6]
                lines.append(f"Criteria: {met}/{len(criteria)} met"
                             + ((": " + "; ".join(open_labels)) if open_labels else "."))
            chosen: list[dict] = []
            # Criteria drive the acceptance decision; keep them even when a
            # long run has produced more hints or intents than the digest fits.
            chosen.extend(criteria_open[:limit])
            room = max(0, limit - len(chosen))
            if room and others:
                chosen.extend(others[-room:])
            room = max(0, limit - len(chosen))
            if room and recent:
                chosen.extend(recent[-room:])
            for node in chosen:
                anchors = ""
                if node["anchors"]:
                    anchors = " @ " + ", ".join(node["anchors"][:3])
                text = _clean(node["text"], text_chars)
                lines.append(
                    f"- [{node['kind']}/{node['status']}] {node['id']} {node['label']}"
                    + (f": {text}" if text else "") + anchors)
            result = "\n".join(lines)[:3_500]
            self._digest_cache = (self._revision, limit, text_chars, result)
            return result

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
                    old_edge = self._edges.pop(key, None)
                    if source == target:
                        continue
                    edge_key = (source, target, kind)
                    if edge_key not in self._edges:
                        redirected = dict(old_edge or {
                            "source": source, "target": target, "kind": kind,
                            "label": ""})
                        redirected["source"] = source
                        redirected["target"] = target
                        self._edges[edge_key] = redirected
                        linked += 1
                    elif old_edge and old_edge.get("support_author"):
                        # First-wins evidence: keep the survivor edge's label but do
                        # not lose the duplicate's attributed corroboration.
                        survivor = self._edges[edge_key]
                        if not survivor.get("support_author"):
                            survivor["support_author"] = old_edge["support_author"]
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
                support_author = edge.get("support_author") or (
                    source["author"] if source is not None else "")
                if support_author:
                    support.setdefault(edge["target"], set()).add(support_author)
            for node in self._nodes.values():
                if node["kind"] != "fact":
                    continue
                if len(support.get(node["id"], ())) >= MIN_FINDING_SUPPORT:
                    node["kind"] = "finding"
                    if node["status"] == "open":
                        node["status"] = "active"
                    promoted += 1

            if merged or promoted or linked:
                self._record_refinement(author, round_no, merged, promoted, linked)
                self._rebuild_claim_index_locked()
                self._revision += 1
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
        if existing is not None:
            # The hint is replaced, so anchors attached to its previous copy
            # must leave the anchor index with it instead of lingering as
            # phantom anchors pointing at an empty node.
            for ref in self._nodes[existing].get("anchors") or []:
                self._drop_anchor_ref_locked(ref, existing)
        self._counter += 1
        identifier = existing or f"g{self._counter}"
        self._nodes[identifier] = {
            "id": identifier, "kind": "hint", "label": "Graph refined",
            "text": _clean(text, MAX_NODE_TEXT), "status": "dismissed",
            "author": _clean(author, 48) or "leader", "round": _int(round_no, 0),
            "at": _now(), "anchors": [],
        }
        self._evict_nodes_locked()

    # -- internals -------------------------------------------------------
    @staticmethod
    def _normalise_claim(text) -> str:
        return " ".join(str(text or "").lower().split())

    @classmethod
    def _claim_tuple(cls, node: dict) -> tuple[str, str, str, str]:
        return (node["kind"], node["label"], node["text"], node["author"])

    @classmethod
    def _similar_tuple(cls, node: dict) -> tuple[str, str, str]:
        return (node["kind"], cls._normalise_claim(node["label"]),
                cls._normalise_claim(node["text"]))

    def _claim_keys_locked(self, node: dict) -> tuple[tuple, tuple]:
        return self._claim_tuple(node), self._similar_tuple(node)

    def _index_node_locked(self, node: dict) -> None:
        if self._nodes.get(node["id"]) is not node:
            return
        self._claims.setdefault(self._claim_tuple(node), node["id"])
        self._similar.setdefault(self._similar_tuple(node), node["id"])

    def _unindex_node_locked(self, node: dict) -> None:
        exact = self._claim_tuple(node)
        if self._claims.get(exact) == node["id"]:
            self._claims.pop(exact, None)
        similar = self._similar_tuple(node)
        if self._similar.get(similar) == node["id"]:
            self._similar.pop(similar, None)

    def _reindex_node_locked(self, node: dict,
                             old_keys: tuple[tuple, tuple]) -> None:
        old_exact, old_similar = old_keys
        if self._claims.get(old_exact) == node["id"]:
            self._claims.pop(old_exact, None)
        if self._similar.get(old_similar) == node["id"]:
            self._similar.pop(old_similar, None)
        self._index_node_locked(node)

    def _rebuild_claim_index_locked(self) -> None:
        self._claims = {}
        self._similar = {}
        for node in self._nodes.values():
            self._index_node_locked(node)

    def _patch_locked(self, node_id: str, **fields) -> bool:
        node = self._nodes.get(node_id)
        if node is None:
            return False
        changed = False
        if "label" in fields:
            label = _clean(fields["label"], MAX_LABEL) or node["label"]
            if label != node["label"]:
                node["label"] = label
                changed = True
        if "text" in fields:
            text = _clean(fields["text"], MAX_NODE_TEXT)
            if text != node["text"]:
                node["text"] = text
                changed = True
        if "status" in fields and fields["status"] in NODE_STATUSES:
            if fields["status"] != node["status"]:
                node["status"] = fields["status"]
                changed = True
        if "author" in fields:
            author = _clean(fields["author"], 48)
            if author != node["author"]:
                node["author"] = author
                changed = True
        if "round_no" in fields:
            round_no = _int(fields["round_no"], None)
            if round_no is not None and round_no != node["round"]:
                node["round"] = round_no
                changed = True
        return changed

    def _view_locked(self, node: dict) -> dict:
        return {
            "id": node["id"], "kind": node["kind"], "label": node["label"],
            "text": node["text"], "status": node["status"], "author": node["author"],
            "round": node["round"], "at": node["at"],
            "anchors": list(node["anchors"]),
        }

    def export_state(self) -> dict:
        """A complete, bounded serialisable state for durable mission storage."""
        with self._lock:
            return {
                "version": 1,
                "counter": self._counter,
                "nodes": [self._view_locked(node) for node in self._nodes.values()],
                "edges": [dict(edge) for edge in self._edges.values()],
                "cold": [
                    {"node": self._view_locked(entry["node"]),
                     "edges": [dict(edge) for edge in entry.get("edges") or []],
                     "cold_at": entry.get("cold_at", _now())}
                    for entry in self._cold.values()
                ],
                "round_signatures": list(self._round_signatures),
            }

    def import_state(self, state) -> "SwarmGraph":
        """Replace this graph with a previously exported state, bounded.

        Every field is parsed and validated before live collections are
        cleared, so a malformed archive raises ``ValueError`` and leaves the
        current mission intact.
        """
        source = state if isinstance(state, dict) else {}
        nodes = source.get("nodes") if isinstance(source.get("nodes"), list) else []
        edges = source.get("edges") if isinstance(source.get("edges"), list) else []
        cold = source.get("cold") if isinstance(source.get("cold"), list) else []
        counter = max(0, min(10**9, int(source.get("counter") or 0)))
        prepared_nodes = []
        seen: set[str] = set()
        for raw in nodes[:self.max_nodes]:
            if not isinstance(raw, dict):
                continue
            identifier = _clean(raw.get("id"), 24)
            if not identifier or identifier in seen:
                continue
            kind_raw = raw.get("kind")
            kind = kind_raw if isinstance(kind_raw, str) and kind_raw in NODE_KINDS else "fact"
            status_raw = raw.get("status")
            status = (status_raw if isinstance(status_raw, str)
                      and status_raw in NODE_STATUSES else "open")
            anchors = raw.get("anchors") if isinstance(raw.get("anchors"), list) else []
            node = {
                "id": identifier, "kind": kind,
                "label": _clean(raw.get("label"), MAX_LABEL) or kind,
                "text": _clean(raw.get("text"), MAX_NODE_TEXT),
                "status": status, "author": _clean(raw.get("author"), 48),
                "round": int(raw.get("round") or 0),
                "at": float(raw.get("at") or _now()), "anchors": [],
            }
            refs = [str(item) for item in anchors][:MAX_ANCHORS_PER_NODE]
            prepared_nodes.append((node, refs))
            seen.add(identifier)
        prepared_edges = []
        for raw in edges[:self.max_edges]:
            if not isinstance(raw, dict):
                continue
            kind_raw = raw.get("kind")
            prepared_edges.append((
                str(raw.get("source") or ""), str(raw.get("target") or ""),
                kind_raw if isinstance(kind_raw, str) and kind_raw in EDGE_KINDS
                else "related",
                str(raw.get("label") or ""), str(raw.get("support_author") or "")))
        prepared_cold: OrderedDict[str, dict] = OrderedDict()
        for raw in cold[-MAX_COLD_NODES:]:
            if not isinstance(raw, dict) or not isinstance(raw.get("node"), dict):
                continue
            node_raw = raw["node"]
            identifier = _clean(node_raw.get("id"), 24)
            if not identifier or identifier in seen:
                continue
            kind_raw = node_raw.get("kind")
            kind = (kind_raw if isinstance(kind_raw, str) and kind_raw in NODE_KINDS
                    else "fact")
            status_raw = node_raw.get("status")
            status = (status_raw if isinstance(status_raw, str)
                      and status_raw in NODE_STATUSES else "open")
            anchors = node_raw.get("anchors")
            anchors = ([str(item) for item in anchors][:MAX_ANCHORS_PER_NODE]
                       if isinstance(anchors, list) else [])
            node = {
                "id": identifier, "kind": kind,
                "label": _clean(node_raw.get("label"), MAX_LABEL) or kind,
                "text": _clean(node_raw.get("text"), MAX_NODE_TEXT),
                "status": status, "author": _clean(node_raw.get("author"), 48),
                "round": int(node_raw.get("round") or 0),
                "at": float(node_raw.get("at") or _now()), "anchors": anchors,
            }
            raw_edges = raw.get("edges") if isinstance(raw.get("edges"), list) else []
            prepared_cold[identifier] = {
                "node": node,
                "edges": [dict(edge) for edge in raw_edges[:64]
                          if isinstance(edge, dict)],
                "cold_at": float(raw.get("cold_at") or _now()),
            }
        while len(prepared_cold) > MAX_COLD_NODES:
            prepared_cold.popitem(last=False)
        signatures = source.get("round_signatures")
        prepared_signatures = deque(
            [str(item)[:400] for item in signatures[-CONVERGENCE_WINDOW - 1:]]
            if isinstance(signatures, list) else [],
            maxlen=CONVERGENCE_WINDOW + 1)
        with self._lock:
            self._nodes.clear()
            self._edges.clear()
            self._by_anchor.clear()
            self._claims.clear()
            self._similar.clear()
            self._cold.clear()
            self._round_signatures = prepared_signatures
            self._cold_generation += 1
            self._cold_digest_cache = None
            self._counter = counter
            for node, refs in prepared_nodes:
                self._nodes[node["id"]] = node
                self._index_node_locked(node)
                for ref in refs:
                    if ref.strip():
                        self._anchor_locked(node["id"], ref)
            for source_id, target_id, kind, label, support_author in prepared_edges:
                self._add_edge_locked(source_id, target_id, kind, label, support_author)
            for identifier, entry in prepared_cold.items():
                if identifier in self._nodes:
                    continue
                self._cold[identifier] = entry
            self._revision += 1
            self._coverage_cache = None
            self._frontier_cache = None
            self._contributors_cache = None
            self._digest_cache = None
            return self

    @classmethod
    def from_state(cls, state, **kwargs) -> "SwarmGraph":
        graph = cls(**kwargs)
        graph.import_state(state)
        return graph

    def _add_edge_locked(self, source: str, target: str, kind: str,
                         label: str = "", support_author: str = "") -> bool:
        if source not in self._nodes or target not in self._nodes or source == target:
            return False
        kind = kind if kind in EDGE_KINDS else "related"
        key = (source, target, kind)
        if key in self._edges:
            if support_author:
                edge = self._edges[key]
                previous = edge.get("support_author") or ""
                if not previous:
                    edge["support_author"] = _clean(support_author, 48)
                    return True
            return False
        edge = {
            "source": source, "target": target, "kind": kind,
            "label": _clean(label, MAX_LABEL),
        }
        if support_author:
            edge["support_author"] = _clean(support_author, 48)
        self._edges[key] = edge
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
            dropped, holders = self._by_anchor.popitem(last=False)
            for linked in list(holders):
                holder = self._nodes.get(linked)
                if holder is not None and dropped in holder["anchors"]:
                    holder["anchors"].remove(dropped)
        return True

    def _drop_anchor_ref_locked(self, ref: str, node_id: str) -> None:
        holders = self._by_anchor.get(ref)
        if holders is None:
            return
        holders.pop(node_id, None)
        if not holders:
            self._by_anchor.pop(ref, None)

    def _evict_nodes_locked(self, protect=()) -> None:
        # Protect exactly one goal (the run's anchor) and the criteria that
        # define success.  Protecting every goal would let a caller that adds
        # several goal nodes push out every intent and fact while the graph
        # still claims to be bounded.  Criteria are bounded by the size of the
        # success-criteria list and are seeded once.
        if len(self._nodes) <= self.max_nodes:
            return
        protected = {key for key, node in self._nodes.items() if node["kind"] == "criterion"}
        protected.update(key for key in protect if key in self._nodes)
        anchor = next((key for key, node in self._nodes.items()
                       if node["kind"] == "goal"), None)
        if anchor is not None:
            protected.add(anchor)
        excess = len(self._nodes) - self.max_nodes
        victims: list[str] = []
        for key in self._nodes:
            if len(victims) >= excess:
                break
            if key not in protected:
                victims.append(key)
        # If every surviving node is protected, the oldest one still yields so
        # the store stays inside its hard cap.
        for key in self._nodes:
            if len(victims) >= excess:
                break
            if key not in victims:
                victims.append(key)
        victim_set = set(victims)
        edges_by_victim: dict[str, list[dict]] = {victim: [] for victim in victims}
        for edge in self._edges.values():
            if edge["source"] in victim_set:
                edges_by_victim.setdefault(edge["source"], []).append(dict(edge))
            if edge["target"] in victim_set:
                edges_by_victim.setdefault(edge["target"], []).append(dict(edge))
        for victim in victims:
            node = self._nodes.pop(victim, None)
            if node is None:
                continue
            self._archive_cold_locked(node, edges_by_victim.get(victim, []))
            protected.discard(victim)
            self._unindex_node_locked(node)
            for ref in node["anchors"]:
                self._drop_anchor_ref_locked(ref, victim)
        # One pass over the edge list instead of one scan per evicted node.
        self._edges = OrderedDict(
            (key, edge) for key, edge in self._edges.items()
            if key[0] not in victim_set and key[1] not in victim_set)

    def _archive_cold_locked(self, node: dict, edges: list[dict]) -> None:
        """Keep an evicted node searchable instead of discarding its knowledge."""
        copy = {
            "id": node["id"], "kind": node["kind"], "label": node["label"],
            "text": node["text"], "status": node["status"],
            "author": node["author"], "round": node["round"],
            "at": node["at"], "anchors": list(node["anchors"]),
        }
        identifier = node["id"]
        saved = [dict(edge) for edge in edges]
        # Active edges disappear when their first endpoint is evicted.  Copy
        # edges touching this node out of older cold entries as well so the
        # link survives when the two endpoints are restored in either order.
        for entry in self._cold.values():
            for edge in entry.get("edges") or []:
                if (edge.get("source") == identifier
                        or edge.get("target") == identifier) and edge not in saved:
                    saved.append(dict(edge))
        self._cold[identifier] = {
            "node": copy,
            "edges": saved[:64],
            "cold_at": _now(),
        }
        while len(self._cold) > MAX_COLD_NODES:
            self._cold.popitem(last=False)
        self._cold_generation += 1
        self._cold_digest_cache = None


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
        # Tokenising a multi-kilobyte result is the expensive part of a trace
        # write; keep it outside the lock so concurrent members do not queue on
        # the regex while stats/agents readers are waiting.
        terms = _terms(f"{tool_id} {inputs} {result}")[:96]
        lowered = result.lower()
        with self._lock:
            self._counter += 1
            identifier = f"tr-{self._counter}"
            snippet = _snippet(result, terms, lowered=lowered)
            entry = {
                "id": identifier, "member": member_id, "intent": _clean(intent, 48),
                "tool": tool_id, "input": inputs, "result": result, "ok": bool(ok),
                "phase": _clean(phase, 24) or "work", "round": _int(round_no, 0),
                "step": _int(step, 0), "cached": bool(cached),
                "at": _now(), "terms": terms, "lowered": lowered,
                "snippet": snippet,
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
        snippet = entry.get("snippet")
        if snippet is None:
            snippet = _snippet(entry["result"], entry["terms"],
                               lowered=entry.get("lowered"))
        return {
            "id": entry["id"], "member": entry["member"], "tool": entry["tool"],
            "phase": entry["phase"], "round": entry["round"], "step": entry["step"],
            "ok": entry["ok"], "cached": entry["cached"], "at": entry["at"],
            "snippet": snippet,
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
                    entry["snippet"] = _snippet(
                        entry["result"], entry["terms"], lowered=entry.get("lowered"))


def _snippet(text: str, terms: list[str], limit: int = 280,
             lowered: str | None = None) -> str:
    """A short result window around the first matching term."""
    if not text:
        return ""
    if lowered is None:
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
        # Mission events ask for progress, frontier and snapshot together, often
        # several times per tool burst while no step has changed.
        self._revision = 0
        self._progress_cache: tuple[int, dict] | None = None
        self._frontier_cache: tuple[int, list[dict]] | None = None
        self._digest_cache: tuple[int, int, str] | None = None

    def export_state(self) -> dict:
        """Serialise the todolist (steps preserve owner, evidence and blockers)."""
        with self._lock:
            return {"version": 1, "counter": self._counter,
                    "steps": [dict(step) for step in self._steps]}

    def import_state(self, state) -> "SwarmTodos":
        """Replace this todolist from an exported state, bounded by ``limit``."""
        source = state if isinstance(state, dict) else {}
        steps = source.get("steps") if isinstance(source.get("steps"), list) else []
        # Validate the counter before replacing anything so a malformed archive
        # leaves the current todolist untouched.
        source_counter = max(0, int(source.get("counter") or 0))
        with self._lock:
            self._steps = []
            self._counter = 0
            self.replace(steps)
            numeric = []
            for step in self._steps:
                match = re.fullmatch(r"t(\d+)", str(step.get("id") or ""))
                if match:
                    numeric.append(int(match.group(1)))
            self._counter = max(self._counter, source_counter,
                                max(numeric, default=0))
            self._touch_locked()
            return self

    def _touch_locked(self) -> None:
        self._revision += 1
        self._progress_cache = None
        self._frontier_cache = None
        self._digest_cache = None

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
                    "created": (old or {}).get("created") or (
                        item.get("created")
                        if isinstance(item.get("created"), (int, float))
                        and not isinstance(item.get("created"), bool) else _now()),
                    "updated": _now(),
                })
            known = {step["id"] for step in steps}
            for step in steps:
                # A full replacement that drops a completed prerequisite must not
                # leave its dependants blocked on an id that no longer exists.
                step["depends_on"] = [dep for dep in step["depends_on"] if dep in known]
            self._steps = self._break_cycles_locked(steps)
            self._touch_locked()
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
                self._touch_locked()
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
            self._touch_locked()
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
            if changed:
                self._touch_locked()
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
        mutated = False
        with self._lock:
            for step in self._steps:
                if step["owner"] != owner:
                    continue
                step_changed = False
                if step["status"] != status:
                    if step["status"] == "done" and status != "done":
                        continue  # no later phase may reopen or block completed work
                    if (step["status"] == "blocked" and status != "blocked"
                            and step.get("blocked_reason")):
                        # An explicit blocker (a reason recorded by the member or the
                        # planner) survives every later phase transition.  Only the
                        # member's own status action clears it.  A reasonless blocker
                        # is phase-imposed, so a later phase can clear it.
                        continue
                    step["status"] = status
                    step_changed = True
                    changed = True
                if status == "done" and evidence and not step.get("evidence"):
                    step["evidence"] = _clean(evidence, MAX_TODO_EVIDENCE)
                    step_changed = True
                if status != "blocked" and step.get("blocked_reason"):
                    step["blocked_reason"] = ""
                    step_changed = True
                if step_changed:
                    step["updated"] = _now()
                    mutated = True
            if mutated:
                self._touch_locked()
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
                # First-wins evidence: reopening or re-completing a step must not
                # overwrite the evidence that originally proved it done.
                if evidence and not step.get("evidence"):
                    step["evidence"] = _clean(evidence, MAX_TODO_EVIDENCE)
                step["blocked_reason"] = (
                    _clean(reason, MAX_TODO_REASON) if status == "blocked" else "")
                step["updated"] = _now()
                self._touch_locked()
                return True
        return False

    def frontier(self) -> list[dict]:
        """Ready pending/active steps, highest priority first."""
        with self._lock:
            cached = self._frontier_cache
            if cached is None or cached[0] != self._revision:
                progress, rows = self._derive_locked()
                self._progress_cache = (self._revision, progress)
                self._frontier_cache = (self._revision, rows)
                cached = self._frontier_cache
            return [self._step_copy(row) for row in cached[1]]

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
            cached = self._progress_cache
            if cached is None or cached[0] != self._revision:
                progress, rows = self._derive_locked()
                self._progress_cache = (self._revision, progress)
                self._frontier_cache = (self._revision, rows)
                cached = self._progress_cache
            return self._copy_progress(cached[1])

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
            steps = [self._step_copy(step) for step in self._steps]
            cached = self._progress_cache
            if cached is None or cached[0] != self._revision:
                progress, rows = self._derive_locked()
                self._progress_cache = (self._revision, progress)
                self._frontier_cache = (self._revision, rows)
                cached = self._progress_cache
            progress = self._copy_progress(cached[1])
            return {
                "steps": steps, "counts": dict(progress["counts"]),
                "total": progress["total"], "done": progress["done"],
                "frontier": list(progress["frontier"]), "progress": progress,
                "blocked": progress["blocked"], "owners": progress["owners"],
                "percent": progress["percent"], "next": progress["next"],
            }

    def digest(self, limit: int = 16) -> str:
        take = max(1, int(limit or 16))
        with self._lock:
            cached = self._digest_cache
            if cached is not None and cached[:2] == (self._revision, take):
                return cached[2]
            if not self._steps:
                return "(no mission todolist)"
            done = {step["id"] for step in self._steps if step["status"] == "done"}
            ready = {step["id"] for step in self._steps
                     if step["status"] in {"pending", "active"}
                     and all(dep in done for dep in step["depends_on"])}
            lines = []
            for step in self._steps[:take]:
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
            result = "\n".join(lines)[:2_800]
            self._digest_cache = (self._revision, take, result)
            return result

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
                self._touch_locked()
                return True
        return False

    @staticmethod
    def _step_copy(step: dict) -> dict:
        item = dict(step)
        item["depends_on"] = list(step.get("depends_on") or [])
        return item

    @classmethod
    def _copy_progress(cls, progress: dict) -> dict:
        return {
            "total": progress["total"], "done": progress["done"],
            "percent": progress["percent"],
            "counts": dict(progress["counts"]),
            "frontier": list(progress["frontier"]),
            "next": cls._step_copy(progress["next"]) if progress["next"] else None,
            "active": list(progress["active"]),
            "blocked": [cls._step_copy(item) for item in progress["blocked"]],
            "owners": [dict(item) for item in progress["owners"]],
        }

    def _derive_locked(self) -> tuple[dict, list[dict]]:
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
        next_step = self._step_copy(ready[0][2]) if ready else None
        blocked = []
        owners: dict[str, dict] = {}
        for step in self._steps:
            waiting = [dep for dep in step["depends_on"] if dep not in done_ids]
            if step["status"] == "blocked" or (
                    step["status"] in {"pending", "active"} and waiting):
                blocked.append({**dict(step), "waiting_on": waiting})
            owner = step["owner"] or "(unassigned)"
            row = owners.get(owner)
            if row is None:
                row = {"owner": owner, "total": 0, "done": 0, "active": 0,
                       "pending": 0, "blocked": 0}
                owners[owner] = row
            row["total"] += 1
            row[step["status"]] += 1
        progress = {
            "total": total, "done": done,
            "percent": int(round(100.0 * done / total)) if total else 0,
            "counts": counts, "frontier": [row[2]["id"] for row in ready],
            "next": next_step, "active": active, "blocked": blocked[:12],
            "owners": sorted(owners.values(),
                             key=lambda item: (-item["total"], item["owner"])),
        }
        frontier_rows = [self._step_copy(row[2]) for row in ready]
        return progress, frontier_rows

    def _progress_locked(self) -> dict:
        return self._derive_locked()[0]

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
        self._digest_cache: tuple[int, int, str] | None = None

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
                     "actor": actor, "ref": ref, "round": _int(round_no, 0),
                     "at": _now()}
            self._entries.append(entry)
            if len(self._entries) > self.limit:
                del self._entries[:len(self._entries) - self.limit]
            self._counts[kind] = self._counts.get(kind, 0) + 1
            self._digest_cache = None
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
        take = max(1, min(self.limit, int(limit or 6)))
        with self._lock:
            cached = self._digest_cache
            if cached is not None and cached[:2] == (self._counter, take):
                return cached[2]
            rows = self._entries[-take:]
            if not rows:
                return "(no mission activity)"
            result = "\n".join(
                f"- [{entry['kind']}] {entry['text']}"
                + (f" ({entry['actor']})" if entry["actor"] else "")
                for entry in rows)[:2_000]
            self._digest_cache = (self._counter, take, result)
            return result

    def stats(self) -> dict:
        with self._lock:
            return {"entries": len(self._entries), "recorded": self._counter,
                    "kinds": dict(self._counts), "capacity": self.limit}

    def snapshot(self, limit: int = 16) -> dict:
        return {"entries": self.list(limit=limit), "stats": self.stats()}

    def export_state(self) -> dict:
        with self._lock:
            return {"version": 1, "counter": self._counter,
                    "entries": [dict(entry) for entry in self._entries]}

    def import_state(self, state) -> "SwarmTimeline":
        source = state if isinstance(state, dict) else {}
        entries = source.get("entries") if isinstance(source.get("entries"), list) else []
        source_counter = max(0, int(source.get("counter") or 0))
        prepared: list[dict] = []
        counts: dict[str, int] = {}
        counter = 0
        for raw in entries[-self.limit:]:
            if not isinstance(raw, dict):
                continue
            kind_raw = raw.get("kind")
            kind = (kind_raw if isinstance(kind_raw, str) and kind_raw in TIMELINE_KINDS
                    else "note")
            text = _clean(raw.get("text"), MAX_TIMELINE_TEXT)
            if not text:
                continue
            counter += 1
            entry = {
                "id": _clean(raw.get("id"), 40) or f"ev-{counter}",
                "kind": kind, "text": text,
                "actor": _clean(raw.get("actor"), 48),
                "ref": _clean(raw.get("ref"), 80),
                "round": int(raw.get("round") or 0),
                "at": float(raw.get("at") or _now()),
            }
            prepared.append(entry)
            counts[kind] = counts.get(kind, 0) + 1
        with self._lock:
            self._entries = prepared
            self._counts = counts
            self._counter = max(counter, source_counter)
            self._digest_cache = None
            return self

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
        "cold": {"count": graph.cold_count(),
                 "digests": graph.cold_digests(limit=4)},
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
    cold_count = graph.cold_count()
    if cold_count:
        lines.append(f"\n## Archived history\n{cold_count} older node(s) were "
                     "compacted into cold digests and can be expanded with "
                     "mission.expand.")
        for digest in graph.cold_digests(limit=4):
            lines.append(f"- {digest['id']}: {_clean(digest['body'], 240)}")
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
