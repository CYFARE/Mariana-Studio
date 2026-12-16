"""Lexical tool projection (Tool RAG) for large tool catalogues.

A model with dozens of MCP/custom tools pays for every schema on every turn.
:func:`project_tools` ranks the bound tools against the current goal with a small
BM25 implementation, always keeps the core tools, and returns the original order
of the selected subset.  It never adds, removes permissions or rewrites a tool:
it only narrows what this turn shows.  Small catalogues pass through unchanged.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

DEFAULT_TOP_K = 12
DEFAULT_MIN_CATALOG = 20
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text) -> list[str]:
    """Lowercase alphanumeric tokens from tool metadata."""
    return _TOKEN.findall(str(text or "").lower())


def _tool_text(tool: dict) -> str:
    parts = [
        str(tool.get("id") or ""), str(tool.get("type") or ""),
        str(tool.get("label") or ""), str(tool.get("description") or ""),
    ]
    params = tool.get("params")
    if isinstance(params, list):
        for param in params[:40]:
            if isinstance(param, dict):
                parts.append(str(param.get("key") or ""))
                parts.append(str(param.get("label") or ""))
    elif isinstance(tool.get("input_schema"), dict):
        properties = tool["input_schema"].get("properties")
        if isinstance(properties, dict):
            parts.extend(str(key) for key in list(properties)[:40])
    return " ".join(parts)


def _scores(query_tokens: list[str], documents: list[list[str]]) -> list[float]:
    count = len(documents)
    if not count or not query_tokens:
        return [0.0] * count
    df: dict[str, int] = {}
    frequencies: list[dict[str, int]] = []
    lengths: list[int] = []
    for tokens in documents:
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        frequencies.append(tf)
        lengths.append(len(tokens))
        for token in tf:
            df[token] = df.get(token, 0) + 1
    average = max(1.0, sum(lengths) / max(1, count))
    k1, b = 1.2, 0.75
    result = [0.0] * count
    seen: set[str] = set()
    for token in query_tokens:
        if token in seen or df.get(token, 0) == 0:
            continue
        seen.add(token)
        idf = math.log(1.0 + (count - df[token] + 0.5) / (df[token] + 0.5))
        for index, tf in enumerate(frequencies):
            frequency = tf.get(token, 0)
            if not frequency:
                continue
            norm = k1 * (1.0 - b + b * lengths[index] / average)
            result[index] += idf * frequency * (k1 + 1.0) / (frequency + norm)
    return result


def project_tools(query: str, tools: list[dict], *, core: Iterable[str] = (),
                  top_k: int = DEFAULT_TOP_K, min_catalog: int = DEFAULT_MIN_CATALOG
                  ) -> tuple[list[dict], bool]:
    """Return ``(selected_tools, projected)`` for one turn.

    ``core`` names tools that are always kept when present.  A catalogue smaller
    than ``min_catalog``, or an empty query, is returned unchanged.
    """
    if not isinstance(tools, list) or not tools:
        return list(tools or []), False
    try:
        limit = max(1, min(200, int(top_k)))
    except (TypeError, ValueError, OverflowError):
        limit = DEFAULT_TOP_K
    try:
        threshold = max(1, int(min_catalog))
    except (TypeError, ValueError, OverflowError):
        threshold = DEFAULT_MIN_CATALOG
    query_tokens = tokenize(query)
    if not query_tokens or len(tools) < threshold:
        return list(tools), False
    keep = {str(item) for item in (core or ()) if str(item)}
    candidates = [tool for tool in tools
                  if str(tool.get("id") or tool.get("type") or "") not in keep]
    if len(candidates) <= limit:
        return list(tools), False
    documents = [tokenize(_tool_text(tool)) for tool in candidates]
    scores = _scores(query_tokens, documents)
    order = sorted(range(len(candidates)),
                   key=lambda index: (-scores[index],
                                      str(candidates[index].get("id") or "")))
    selected = {id(candidates[index]) for index in order[:limit]}
    result = []
    for tool in tools:
        identifier = str(tool.get("id") or tool.get("type") or "")
        if identifier in keep or id(tool) in selected:
            result.append(tool)
    return result, True


def core_names(tools: list[dict], *, always: Iterable[str] = (),
               limit: int = 8) -> list[str]:
    """Pick a stable core set from a tool catalogue for one agent surface."""
    try:
        cap = max(0, int(limit))
    except (TypeError, ValueError, OverflowError):
        cap = 8
    always = {str(item) for item in (always or ()) if str(item)}
    present = [str(tool.get("id") or tool.get("type") or "") for tool in tools]
    kept: list[str] = []
    for name in present:
        if name in always and name not in kept:
            kept.append(name)
            if len(kept) >= cap:
                break
    if len(kept) >= cap:
        return kept
    # File/read/search/plan tools are useful regardless of the task wording.
    preferred = ("file.read", "file.search", "file.list", "file.edit", "file.write",
                 "skill.search", "skill.read", "ask_user", "spill.read", "plan")
    for name in preferred:
        if len(kept) >= cap:
            break
        if name in present and name not in kept:
            kept.append(name)
    return kept


__all__ = ["DEFAULT_MIN_CATALOG", "DEFAULT_TOP_K", "core_names", "project_tools",
           "tokenize"]
