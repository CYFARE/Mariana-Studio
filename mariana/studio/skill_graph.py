"""A compact, searchable graph of agent skills.

The graph keeps metadata only: ids, names, descriptions, tags and a few
content keywords.  It never stores or returns the full ``SKILL.md`` text, so a
workspace with thousands of skills can expose a small index and let the model
load just the skills a task needs with ``skill.search`` and ``skill.read``.

The index is a BM25 posting list with one graph hop: skills that match a query
also pull in close neighbours through specific shared tags.  Build and search
are pure Python and bounded, so an index of 10,000 skills fits in memory and a
query does not scan every skill body.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

GRAPH_VERSION = 1
MAX_RECORDS = 20_000
MAX_QUERY_CHARS = 2_000
MAX_RESULTS = 20
DEFAULT_RESULTS = 8
FULL_INDEX_LIMIT = 24
MAX_INDEX_CLUSTERS = 10
MAX_CLUSTER_IDS = 4
MAX_TAGS = 16
MAX_KEYWORDS = 24

_K1 = 1.5
_B = 0.75
_TAG_BOOST = 0.45

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_+#.-]{1,40}")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SPACE = re.compile(r"\s+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do",
    "does", "for", "from", "had", "has", "have", "how", "if", "in", "into", "is",
    "it", "its", "may", "not", "of", "on", "or", "our", "should", "so", "such",
    "than", "that", "the", "their", "then", "there", "these", "they", "this",
    "to", "use", "used", "using", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "you", "your",
})


def _tokens(value) -> list[str]:
    """Lowercase search tokens from one field, splitting camel case."""
    text = _CAMEL.sub(" ", str(value or ""))
    found = _TOKEN.findall(text.lower())
    return [token for token in found if len(token) >= 2 and token not in _STOPWORDS]


def _clean_text(value, limit: int) -> str:
    return _SPACE.sub(" ", str(value or "")).strip()[:limit]


def _clean_tags(value) -> list[str]:
    tags = []
    if isinstance(value, str):
        value = re.split(r"[,;]", value)
    if not isinstance(value, (list, tuple, set)):
        return tags
    for item in value:
        tag = _clean_text(item, 40).lower()
        if tag and tag not in tags:
            tags.append(tag)
        if len(tags) >= MAX_TAGS:
            break
    return tags


def normalize_record(item: dict) -> dict | None:
    """One skill record with the fields the graph searches, or ``None``."""
    if not isinstance(item, dict):
        return None
    skill_id = _clean_text(item.get("id"), 80).lower()
    if not skill_id:
        return None
    keywords = item.get("keywords") or []
    if isinstance(keywords, str):
        keywords = _tokens(keywords)
    elif not isinstance(keywords, (list, tuple, set)):
        keywords = []
    clean_keywords = []
    for word in keywords:
        token = _clean_text(word, 40).lower()
        if token and token not in clean_keywords:
            clean_keywords.append(token)
        if len(clean_keywords) >= MAX_KEYWORDS:
            break
    return {
        "id": skill_id,
        "name": _clean_text(item.get("name") or skill_id, 120),
        "description": _clean_text(item.get("description"), 600),
        "tags": _clean_tags(item.get("tags")),
        "keywords": clean_keywords,
        "scope": _clean_text(item.get("scope"), 40),
    }


class SkillGraph:
    """Metadata for many skills plus a small BM25 inverted index."""

    def __init__(self, records=(), *, fingerprint: str = "", built_at: float | None = None):
        cleaned = []
        seen = set()
        for item in records:
            record = normalize_record(item)
            if record is None or record["id"] in seen:
                continue
            seen.add(record["id"])
            cleaned.append(record)
            if len(cleaned) >= MAX_RECORDS:
                break
        self.records = cleaned
        self.fingerprint = str(fingerprint or "")
        self.built_at = float(built_at if built_at is not None else time.time())
        self._postings: dict[str, list[tuple[int, float]]] = {}
        self._lengths: list[float] = []
        self._tag_postings: dict[str, list[int]] = {}
        self._build_index()

    # -- construction ----------------------------------------------------
    def _weighted_tokens(self, record: dict) -> dict[str, float]:
        weighted: dict[str, float] = {}
        for field, weight in (("name", 3.0), ("id", 2.0), ("description", 1.0),
                              ("keywords", 1.5)):
            for token in _tokens(record[field]):
                weighted[token] = weighted.get(token, 0.0) + weight
        for tag in record["tags"]:
            for token in _tokens(tag):
                weighted[token] = weighted.get(token, 0.0) + 4.0
        return weighted

    def _build_index(self) -> None:
        postings: dict[str, list[tuple[int, float]]] = {}
        lengths = []
        tag_postings: dict[str, list[int]] = {}
        for index, record in enumerate(self.records):
            weighted = self._weighted_tokens(record)
            lengths.append(sum(weighted.values()))
            for token, frequency in weighted.items():
                postings.setdefault(token, []).append((index, frequency))
            for tag in record["tags"]:
                tag_postings.setdefault(tag, []).append(index)
        self._postings = postings
        self._lengths = lengths
        self._tag_postings = tag_postings

    # -- search ----------------------------------------------------------
    def search(self, query, limit: int = DEFAULT_RESULTS,
               scopes=None) -> list[dict]:
        """Rank skills for one task description, with a one-hop tag expansion."""
        if not self.records:
            return []
        try:
            limit = max(1, min(MAX_RESULTS, int(limit)))
        except (TypeError, ValueError, OverflowError):
            limit = DEFAULT_RESULTS
        wanted = {_clean_text(scope, 40).lower() for scope in scopes or []
                  if _clean_text(scope, 40)}
        terms = _tokens(_clean_text(query, MAX_QUERY_CHARS))[:24]
        if not terms:
            return []
        scores = [0.0] * len(self.records)
        # Only matched skills need labels; a dense list of sets for 10,000
        # records would allocate megabytes on every query.
        matched: dict[int, set[str]] = {}
        average = sum(self._lengths) / len(self._lengths) or 1.0
        count = len(self.records)
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            document_frequency = len(postings)
            inverse = math.log(1.0 + (count - document_frequency + 0.5)
                               / (document_frequency + 0.5))
            for index, frequency in postings:
                if wanted and self.records[index]["scope"] not in wanted:
                    continue
                length = self._lengths[index] or 1.0
                denominator = frequency + _K1 * (1.0 - _B + _B * length / average)
                scores[index] += inverse * frequency * (_K1 + 1.0) / denominator
                matched.setdefault(index, set()).add(term)
        seeds = sorted((index for index, score in enumerate(scores) if score > 0),
                       key=lambda index: scores[index], reverse=True)[:5]
        # Expand only through specific tags: a tag shared by most of the
        # collection carries no signal and would swamp the textual ranking.
        tag_limit = max(8, int(count * 0.12))
        for seed in seeds:
            for tag in self.records[seed]["tags"]:
                postings = self._tag_postings.get(tag) or []
                if not 2 <= len(postings) <= tag_limit:
                    continue
                for index in postings:
                    if index == seed or scores[index] > 0:
                        continue
                    if wanted and self.records[index]["scope"] not in wanted:
                        continue
                    scores[index] += _TAG_BOOST
                    matched.setdefault(index, set()).add(f"tag:{tag}")
        ranked = sorted((index for index, score in enumerate(scores) if score > 0),
                        key=lambda index: (-scores[index], self.records[index]["name"],
                                           self.records[index]["id"]))
        results = []
        for index in ranked[:limit]:
            record = self.records[index]
            labels = sorted(matched.get(index, ()))
            reason = "matched " + ", ".join(labels[:6])
            if len(labels) > 6:
                reason += f" and {len(labels) - 6} more"
            results.append({
                **record,
                # Retrieval only needs enough description to choose an id; the
                # full text arrives with skill.read.
                "description": record["description"][:300],
                "matched": labels[:12],
                "score": round(scores[index], 3),
                "reason": reason,
            })
        return results

    # -- prompt index ----------------------------------------------------
    def index_text(self, max_chars: int = 1_400,
                   title: str = "Skill graph") -> str:
        """A bounded index for the system prompt; never the skill bodies."""
        if not self.records:
            return ""
        try:
            max_chars = max(240, int(max_chars))
        except (TypeError, ValueError, OverflowError):
            max_chars = 1_400
        if len(self.records) <= FULL_INDEX_LIMIT:
            lines = [f"{title}: {len(self.records)} skills. Only this index is loaded; "
                     "call skill.read with an id for the full instructions."]
            size = len(lines[0])
            for index, record in enumerate(self.records):
                scope = f" ({record['scope']})" if record["scope"] else ""
                detail = f" — {record['description'][:120]}" if record["description"] else ""
                line = f"- {record['id']}{scope}: {record['name']}{detail}"
                remaining = [item["id"] for item in self.records[index:]]
                tail = ("- Also available (call skill.read with an id): "
                        + ", ".join(remaining))
                if index + 1 < len(self.records) and (
                        size + len(line) + 1 + len(tail) + 1 > max_chars):
                    lines.append(tail)
                    break
                if size + len(line) + 1 > max_chars:
                    lines.append(tail)
                    break
                lines.append(line)
                size += len(line) + 1
            return self._bounded(lines, max_chars)
        lines = [
            f"{title}: {len(self.records)} skills. Only this graph index is loaded; "
            "skill bodies are not in the context. "
            'Search with skill.search({"query": "<task wording>"}) and then call '
            "skill.read for the best ids; do not load unrelated skills.",
        ]
        clusters = self._clusters()
        for label, ids in clusters:
            lines.append(f"- {label}: {', '.join(ids)}")
        lines.append("Use the task wording as the search query; search again with a "
                     "narrower phrase if the first results do not fit.")
        return self._bounded(lines, max_chars)

    def _clusters(self) -> list[tuple[str, list[str]]]:
        rows = []
        for tag, postings in self._tag_postings.items():
            if len(postings) < 2:
                continue
            members = sorted((self.records[index] for index in postings),
                             key=lambda record: (record["name"], record["id"]))
            ids = [record["id"] for record in members[:MAX_CLUSTER_IDS]]
            if len(members) > len(ids):
                ids.append(f"+{len(members) - len(ids)} more")
            rows.append((f"{_clean_text(tag, 60)} ({len(members)})", ids))
        if not rows:
            # No tags: fall back to the most distinctive name/description terms.
            ranked = sorted(self._postings.items(),
                            key=lambda item: (-len(item[1]), item[0]))
            for term, postings in ranked[:MAX_INDEX_CLUSTERS]:
                members = sorted((self.records[index] for index, _ in postings),
                                 key=lambda record: (record["name"], record["id"]))
                ids = [record["id"] for record in members[:MAX_CLUSTER_IDS]]
                rows.append((f"{term} ({len(members)})", ids))
        rows.sort(key=lambda row: (-len(row[1]), row[0]))
        return rows[:MAX_INDEX_CLUSTERS]

    @staticmethod
    def _bounded(lines: list[str], max_chars: int) -> str:
        text = ""
        for line in lines:
            candidate = f"{text}\n{line}" if text else line
            if len(candidate) > max_chars:
                if not text:
                    return candidate[:max_chars]
                break
            text = candidate
        return text

    # -- statistics and persistence --------------------------------------
    def stats(self) -> dict:
        return {
            "version": GRAPH_VERSION,
            "count": len(self.records),
            "tags": len(self._tag_postings),
            "terms": len(self._postings),
            "built_at": self.built_at,
            "fingerprint": self.fingerprint,
        }

    def to_dict(self) -> dict:
        return {
            "version": GRAPH_VERSION,
            "fingerprint": self.fingerprint,
            "built_at": self.built_at,
            "records": self.records,
        }

    @classmethod
    def from_dict(cls, value) -> "SkillGraph | None":
        if not isinstance(value, dict) or value.get("version") != GRAPH_VERSION:
            return None
        records = value.get("records")
        if not isinstance(records, list):
            return None
        try:
            built_at = float(value.get("built_at") or 0.0)
        except (TypeError, ValueError, OverflowError):
            built_at = 0.0
        return cls(records, fingerprint=str(value.get("fingerprint") or ""),
                   built_at=built_at)

    def save(self, path: Path) -> bool:
        """Atomically persist the metadata index; failures leave the cache usable."""
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_text(json.dumps(self.to_dict(), ensure_ascii=False),
                                 encoding="utf-8")
            try:
                os.chmod(temporary, 0o600)
            except OSError:
                pass
            temporary.replace(target)
        except (OSError, ValueError, TypeError):
            return False
        return True

    @classmethod
    def load(cls, path: Path, *, fingerprint: str | None = None) -> "SkillGraph | None":
        """Load a persisted graph, rejecting a stale or malformed index."""
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        graph = cls.from_dict(value)
        if graph is None:
            return None
        if fingerprint is not None and graph.fingerprint != str(fingerprint):
            return None
        return graph
