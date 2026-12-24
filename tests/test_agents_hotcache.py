"""Process-wide hot cache: bounded LRU, signatures and disk invalidation."""

from __future__ import annotations

import os
import time
from pathlib import Path

from mariana.agents import hotcache
from mariana.agents.hotcache import (
    HotCache, TextCache, ToolHotCache, read_cached, read_text_cached,
)


def test_hot_cache_is_an_lru_with_signature_checks():
    cache = HotCache(budget=120, ttl=60)
    assert cache.put("a", "1", b"a" * 50)
    assert cache.get("a", "1") == b"a" * 50
    assert cache.get("a", "2") is None  # the file changed on disk
    assert cache.put("a", "2", b"a" * 50)
    assert cache.get("a", "2") == b"a" * 50

    assert cache.put("b", "1", b"b" * 50)
    assert cache.put("c", "1", b"c" * 50)
    assert cache.get("a", "1") is None  # the oldest entry was evicted
    assert cache.get("c", "1") == b"c" * 50
    assert cache.stats()["evictions"] >= 1

    assert cache.put("huge", "1", b"x" * 121) is False  # rejected, never stored
    assert cache.invalidate("b") == 1
    assert cache.stats()["entries"] == 1


def test_read_cached_reuses_bytes_until_the_file_changes(tmp_path: Path):
    cache = HotCache(budget=1_000, ttl=60)
    path = tmp_path / "data.txt"
    path.write_text("one", encoding="utf-8")

    first, _ = read_cached(path, 1_000, cache=cache)
    second, _ = read_cached(path, 1_000, cache=cache)
    assert first == second == b"one"
    assert cache.stats()["hits"] == 1

    path.write_text("two", encoding="utf-8")
    # Ensure the nanosecond signature differs even on a coarse filesystem.
    now = time.time() + 2
    os.utime(path, (now, now))
    changed, _ = read_cached(path, 1_000, cache=cache)
    assert changed == b"two"


def test_read_cached_does_not_store_rejected_bytes(tmp_path: Path):
    cache = HotCache(budget=1_000, ttl=60)
    path = tmp_path / "binary.bin"
    path.write_bytes(b"a\x00b")
    data, _ = read_cached(path, 1_000, cache=cache, accept=lambda value: b"\x00" not in value)
    assert data is None
    assert cache.stats()["entries"] == 0


def test_text_cache_reuses_decode_and_exposes_line_slices(tmp_path: Path):
    cache = TextCache(budget=10_000, ttl=60)
    path = tmp_path / "lines.txt"
    path.write_text("one\ntwo\nthree", encoding="utf-8")

    first, _ = read_text_cached(path, 1_000, cache=cache)
    second, _ = read_text_cached(path, 1_000, cache=cache)
    assert first is second
    assert first.total_lines == 3
    assert first.line(1) == "one\n"
    assert first.slice_lines(2, 3) == "two\nthree"
    assert list(first.iter_lines()) == ["one\n", "two\n", "three"]
    assert len(first.sha256) == 64
    assert cache.stats()["hits"] == 1

    path.write_text("changed", encoding="utf-8")
    now = time.time() + 2
    os.utime(path, (now, now))
    changed, _ = read_text_cached(path, 1_000, cache=cache)
    assert changed.text == "changed"
    assert changed.total_lines == 1


def test_text_cache_does_not_store_rejected_bytes(tmp_path: Path):
    cache = TextCache(budget=10_000, ttl=60)
    path = tmp_path / "binary.bin"
    path.write_bytes(b"a\x00b")
    decoded, _ = read_text_cached(
        path, 1_000, cache=cache, accept=lambda value: b"\x00" not in value)
    assert decoded is None
    assert cache.stats()["entries"] == 0


def test_tool_hot_cache_reuses_a_signed_result_and_expires(monkeypatch):
    clock = {"now": 1_000.0}
    monkeypatch.setattr(hotcache.time, "monotonic", lambda: clock["now"])
    cache = ToolHotCache(max_entries=64, ttl=10)
    key = cache.key("/workspace", "file.read", "mtime:size", {"path": "a.txt"})
    assert cache.get(key) is None
    assert cache.put(key, '{"content":"hello"}', elapsed=1.5) is True
    assert cache.get(key) == ('{"content":"hello"}', 1.5)
    assert cache.stats()["saved_seconds"] == 1.5

    clock["now"] += 11
    assert cache.get(key) is None
    assert cache.stats()["evictions"] == 1


def test_tool_hot_cache_rejects_an_oversize_result():
    cache = ToolHotCache()
    assert cache.put("k", "x" * (hotcache.MAX_TOOL_CACHE_RESULT + 1)) is False
    assert cache.stats()["entries"] == 0


def test_tool_hot_cache_keys_normalise_relative_paths():
    canonical = ToolHotCache.key(
        "/workspace", "file.read", "sig", {"path": "x.txt"}, digest="d")
    for spelling in ("./x.txt", "sub/../x.txt", "sub//./../x.txt", "sub\\..\\x.txt"):
        assert ToolHotCache.key(
            "/workspace", "file.read", "sig", {"path": spelling},
            digest="d") == canonical
    assert ToolHotCache.key(
        "/workspace", "file.read", "sig", {"path": "sub/../x.txt"},
        digest="d", path="x.txt") == canonical
    assert canonical.startswith("/workspace\x1fx.txt\x1f")
