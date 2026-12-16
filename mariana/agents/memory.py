"""Bounded hierarchical agent memory with hybrid recall and consolidation.

Agent runs produce two different kinds of knowledge: short-lived working state
and durable facts a later turn or another agent can reuse.  A flat transcript
or a last-write-wins blackboard keeps neither reliably.  This module keeps three
tiers — ``working``, ``episodic`` and ``semantic`` — and retrieves from them with
a deterministic hybrid score:

* lexical overlap between the query and the item (a cosine-like term score),
* exact anchor matches (paths, symbols, URLs and commands extracted by CRAFT),
* importance, recency decay and access frequency,
* a small tier prior that favours durable facts over old working state.

Consolidation deduplicates repeated episodes, promotes durable items to semantic
memory and keeps the store inside hard item and character budgets.  There is no
model call and no external dependency, so recall is cheap enough to run before
every prompt and deterministic enough to test.
"""

from __future__ import annotations

import math
import re
import threading
import time
import uuid

from .compression import extract_anchors

LAYERS = ("working", "episodic", "semantic")
MAX_ITEMS = 240
MAX_TEXT_CHARS = 2_400
MAX_ANCHORS = 12
MAX_TERMS = 96
HALF_LIFE = {"working": 4 * 3600, "episodic": 14 * 86400, "semantic": 180 * 86400}
_TIER_PRIOR = {"working": 0.03, "episodic": 0.05, "semantic": 0.10}
_TOKEN = re.compile(r"[a-z0-9_][a-z0-9_./:#-]{1,80}")
_DECISION = re.compile(
    r"\b(must|should|never|always|use|avoid|decision|constraint|verified|"
    r"root cause|cannot|required|prefer)\b", re.IGNORECASE)
_ERROR = re.compile(
    r"\b(error|exception|failed|failure|timeout|denied|regression|bug|broken)\b",
    re.IGNORECASE)
_STOP = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "into", "when", "then",
    "than", "have", "has", "had", "are", "was", "were", "will", "would", "could",
    "should", "can", "may", "might", "not", "but", "you", "your", "our", "its",
    "their", "they", "them", "there", "here", "what", "which", "who", "how",
    "why", "all", "any", "each", "also", "only", "just", "more", "most", "some",
    "such", "very", "now", "new", "one", "two", "use", "using", "used", "make",
    "made", "get", "got", "see", "say", "said", "run", "ran", "file", "files",
})


def _one_line(value, limit: int = MAX_TEXT_CHARS) -> str:
    text = str(value or "").strip()
    return text[:limit]


def terms(value) -> list[str]:
    """Normalised terms for lexical recall, deduplicated and bounded."""
    seen: set[str] = set()
    result: list[str] = []
    for match in _TOKEN.finditer(str(value or "").lower()):
        word = match.group(0).strip(".:/")
        if len(word) < 2 or word in _STOP or word in seen:
            continue
        seen.add(word)
        result.append(word[:80])
        if len(result) >= MAX_TERMS:
            break
    return result


def _timestamp(value, default: float) -> float:
    """A finite persisted timestamp, falling back to ``default`` on bad data."""
    try:
        stamp = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    if not math.isfinite(stamp) or stamp <= 0:
        return float(default)
    return stamp


def _importance(value, text: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.5
    score = max(0.0, min(1.0, score))
    if _DECISION.search(text):
        score = min(1.0, score + 0.08)
    if _ERROR.search(text):
        score = min(1.0, score + 0.10)
    return round(score, 3)


class AgentMemory:
    """Thread-safe, bounded memory shared by a workspace or one agent run."""

    def __init__(self, max_items: int = MAX_ITEMS, half_life: dict | None = None):
        self.max_items = max(1, int(max_items))
        self.half_life = {**HALF_LIFE, **(half_life or {})}
        self._lock = threading.RLock()
        self._items: dict[str, dict] = {}
        self._order: list[str] = []
        # O(1) dedup indexes.  Every insert used to normalise and compare every
        # stored item's full text, which made a burst of memories quadratic.
        self._by_key: dict[str, str] = {}
        self._by_text: dict[str, str] = {}

    # -- write -----------------------------------------------------------
    def remember(self, text, *, layer: str = "episodic", source: str = "",
                 key: str = "", importance: float = 0.5, anchors=None,
                 now: float | None = None) -> dict | None:
        """Store one item; a repeated key or text updates the existing item."""
        body = _one_line(text)
        if not body:
            return None
        tier = str(layer or "episodic").strip().lower()
        if tier not in LAYERS:
            tier = "episodic"
        now = time.time() if now is None else float(now)
        item_terms = terms(body)
        item_anchors = list(dict.fromkeys(
            [str(value)[:240] for value in (anchors or []) if str(value).strip()]
            + extract_anchors(body, limit=MAX_ANCHORS)
        ))[:MAX_ANCHORS]
        score = _importance(importance, body)
        with self._lock:
            existing = self._find_locked(key.strip()[:120], body, tier)
            if existing is not None:
                existing["importance"] = max(existing["importance"], score)
                existing["accessed"] = now
                existing["accesses"] += 1
                existing["anchors"] = list(dict.fromkeys(
                    [*existing["anchors"], *item_anchors]))[:MAX_ANCHORS]
                if len(body) > len(existing["text"]):
                    old_normal = self._normalise_text(existing["text"])
                    if self._by_text.get(old_normal) == existing["id"]:
                        self._by_text.pop(old_normal, None)
                    existing["text"] = body
                    existing["terms"] = item_terms
                    self._by_text.setdefault(self._normalise_text(body), existing["id"])
                return dict(existing)
            item = {
                "id": f"mem-{uuid.uuid4().hex[:12]}",
                "text": body, "layer": tier,
                "source": str(source or "")[:200], "key": key.strip()[:120],
                "importance": score, "created": now, "accessed": now, "accesses": 0,
                "anchors": item_anchors, "terms": item_terms,
            }
            self._items[item["id"]] = item
            self._order.append(item["id"])
            self._index_locked(item)
            self._prune_locked(now)
            return dict(item)

    @staticmethod
    def _normalise_text(text) -> str:
        return " ".join(str(text or "").lower().split())

    def _index_locked(self, item: dict) -> None:
        key = item.get("key") or ""
        if key:
            self._by_key.setdefault(key, item["id"])
        normal = self._normalise_text(item.get("text"))
        if normal:
            self._by_text.setdefault(normal, item["id"])

    def _unindex_locked(self, item: dict) -> None:
        key = item.get("key") or ""
        if key and self._by_key.get(key) == item["id"]:
            self._by_key.pop(key, None)
        normal = self._normalise_text(item.get("text"))
        if normal and self._by_text.get(normal) == item["id"]:
            self._by_text.pop(normal, None)

    def _rebuild_indexes_locked(self) -> None:
        self._by_key = {}
        self._by_text = {}
        for item_id in self._order:
            item = self._items.get(item_id)
            if item is not None:
                self._index_locked(item)

    def _find_locked(self, key: str, body: str, layer: str) -> dict | None:
        if key:
            item = self._items.get(self._by_key.get(key, ""))
            if item is not None and item.get("key") == key:
                return item
        normal = self._normalise_text(body)
        if normal:
            item = self._items.get(self._by_text.get(normal, ""))
            if item is not None and self._normalise_text(item.get("text")) == normal:
                return item
        return None

    # -- read ------------------------------------------------------------
    def recall(self, query, limit: int = 8, layers=None,
               min_score: float = 0.16, now: float | None = None) -> list[dict]:
        """Best items for a query, highest hybrid score first."""
        now = time.time() if now is None else float(now)
        query_text = str(query or "")
        query_terms = set(terms(query_text))
        lowered = query_text.lower()
        allowed = {str(layer) for layer in layers or LAYERS}
        rows = []
        with self._lock:
            for item in self._items.values():
                if item.get("layer") not in allowed:
                    continue
                item_terms = set(item.get("terms") or [])
                overlap = len(query_terms & item_terms)
                denominator = math.sqrt(max(1, len(query_terms)) * max(1, len(item_terms)))
                lexical = overlap / denominator if denominator else 0.0
                anchors = [str(anchor).lower() for anchor in item.get("anchors") or []]
                anchor_hits = sum(1 for anchor in anchors
                                  if anchor and anchor in lowered)
                anchor_score = min(0.24, 0.12 * anchor_hits)
                age = max(0.0, now - float(item.get("accessed") or now))
                half_life = max(1.0, float(self.half_life.get(item["layer"], 86400)))
                recency = 0.5 ** (age / half_life)
                access = min(1.0, math.log1p(int(item.get("accesses") or 0)) / 5.0)
                score = (0.58 * lexical + 0.20 * float(item.get("importance") or 0.5)
                         + 0.12 * recency + 0.05 * access + anchor_score
                         + _TIER_PRIOR.get(item["layer"], 0.05))
                if query_terms and lexical == 0 and anchor_hits == 0:
                    score *= 0.55
                if score < min_score:
                    continue
                rows.append((score, item))
            rows.sort(key=lambda pair: (-pair[0], -float(pair[1].get("accessed") or 0)))
            selected = rows[:max(1, min(32, int(limit or 8)))]
            for score, item in selected:
                item["accessed"] = now
                item["accesses"] = int(item.get("accesses") or 0) + 1
        return [{**dict(item), "score": round(score, 3)} for score, item in selected]

    # -- consolidation ---------------------------------------------------
    def consolidate(self, min_group: int = 2, now: float | None = None) -> dict:
        """Merge repeated or durable items into semantic memory."""
        now = time.time() if now is None else float(now)
        min_group = max(2, int(min_group or 2))
        created = 0
        merged_groups = 0
        with self._lock:
            groups: dict[str, list[dict]] = {}
            for item in self._items.values():
                if item.get("layer") == "semantic":
                    continue
                group_key = str(item.get("key") or "")
                if not group_key:
                    top = tuple(sorted(set(item.get("terms") or []))[:6])
                    group_key = "terms:" + "|".join(top)
                groups.setdefault(group_key, []).append(item)
            removed: set[str] = set()
            for group_key, group in groups.items():
                if len(group) < min_group:
                    continue
                group.sort(key=lambda item: (float(item.get("created") or 0), item["id"]))
                parts: list[str] = []
                anchors: list[str] = []
                sources: list[str] = []
                importance = 0.0
                for item in group:
                    body = str(item.get("text") or "")
                    lowered = " ".join(body.lower().split())
                    if body and all(" ".join(part.lower().split()) != lowered for part in parts):
                        parts.append(body)
                    anchors.extend(item.get("anchors") or [])
                    if item.get("source"):
                        sources.append(str(item["source"])[:120])
                    importance = max(importance, float(item.get("importance") or 0.5))
                    removed.add(item["id"])
                text = " | ".join(parts)[:MAX_TEXT_CHARS]
                key = group_key if not group_key.startswith("terms:") else ""
                # Remove the source episodes before writing the merged item so the
                # deduper cannot match and update one of the items being replaced.
                for group_item in group:
                    self._unindex_locked(group_item)
                    self._items.pop(group_item["id"], None)
                item = self.remember(
                    text, layer="semantic", source="consolidated:"
                    + ",".join(dict.fromkeys(sources))[:160],
                    key=key, importance=min(1.0, importance + 0.08),
                    anchors=anchors, now=now,
                )
                if item is not None:
                    stored = self._items.get(item["id"])
                    if stored is not None:
                        stored["sources"] = list(dict.fromkeys(sources))[:12]
                    created += 1
                    merged_groups += 1
            for item in list(self._items.values()):
                if item.get("layer") != "semantic" and float(item.get("importance") or 0) >= 0.85:
                    item["layer"] = "semantic"
                    created += 1
            for item_id in removed:
                self._items.pop(item_id, None)
            self._order = [item_id for item_id in self._order if item_id in self._items]
            self._rebuild_indexes_locked()
            promoted = sum(1 for item in self._items.values()
                           if item.get("layer") == "semantic")
            self._prune_locked(now)
        return {"created": created, "groups": merged_groups,
                "semantic": promoted, "items": len(self)}

    def _prune_locked(self, now: float) -> None:
        if len(self._items) <= self.max_items:
            return
        def retain(item: dict) -> tuple:
            age = max(0.0, now - float(item.get("accessed") or now))
            half_life = max(1.0, float(self.half_life.get(item["layer"], 86400)))
            return (item.get("layer") == "semantic",
                    float(item.get("importance") or 0.5) + 0.5 ** (age / half_life))
        keep = sorted(self._items.values(), key=retain, reverse=True)[:self.max_items]
        keep_ids = {item["id"] for item in keep}
        self._items = {item_id: item for item_id, item in self._items.items()
                       if item_id in keep_ids}
        self._order = [item_id for item_id in self._order if item_id in keep_ids]
        self._rebuild_indexes_locked()

    # -- persistence -----------------------------------------------------
    def load(self, items) -> None:
        """Replace the store from a snapshot; malformed entries are skipped."""
        loaded: dict[str, dict] = {}
        order: list[str] = []
        if not isinstance(items, (list, tuple)):
            items = []
        for raw in items[:self.max_items]:
            if not isinstance(raw, dict):
                continue
            text = _one_line(raw.get("text"))
            layer = str(raw.get("layer") or "episodic")
            if not text or layer not in LAYERS:
                continue
            item_id = str(raw.get("id") or f"mem-{uuid.uuid4().hex[:12]}")
            if item_id in loaded:
                continue
            created = _timestamp(raw.get("created"), time.time())
            accessed = _timestamp(raw.get("accessed"), created)
            try:
                accesses = max(0, int(raw.get("accesses") or 0))
            except (TypeError, ValueError, OverflowError):
                accesses = 0
            anchors_value = raw.get("anchors")
            anchors = anchors_value if isinstance(anchors_value, (list, tuple)) else []
            item = {
                "id": item_id, "text": text, "layer": layer,
                "source": str(raw.get("source") or "")[:200],
                "key": str(raw.get("key") or "")[:120],
                "importance": _importance(raw.get("importance"), text),
                "created": created,
                "accessed": accessed,
                "accesses": accesses,
                "anchors": [str(value)[:240] for value in anchors][:MAX_ANCHORS],
                "terms": terms(text),
            }
            if isinstance(raw.get("sources"), list):
                item["sources"] = [str(value)[:120] for value in raw["sources"]][:12]
            loaded[item_id] = item
            order.append(item_id)
        with self._lock:
            self._items = loaded
            self._order = order
            self._rebuild_indexes_locked()
            self._prune_locked(time.time())

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(self._items[item_id]) for item_id in self._order
                    if item_id in self._items]

    def forget(self, item_id: str) -> bool:
        with self._lock:
            key = str(item_id or "")
            removed = self._items.pop(key, None)
            if removed is None:
                return False
            self._order = [value for value in self._order if value != key]
            # A duplicate key or text loaded from a snapshot may still hold the
            # index slot; rebuild so the surviving item remains findable.
            if (self._by_key.get(removed.get("key") or "") == key
                    or self._by_text.get(self._normalise_text(removed.get("text"))) == key):
                self._rebuild_indexes_locked()
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


__all__ = ["AgentMemory", "LAYERS", "MAX_ITEMS", "MAX_TEXT_CHARS", "terms"]
