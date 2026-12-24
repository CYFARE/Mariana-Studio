"""Process-wide, memory-aware caches for agent workspace work.

The swarm reads the same files repeatedly: duplicate member reads, follow-up
searches, re-checks after a review.  A run-scoped tool cache already removes
duplicate executor calls, but every new run and every different tool call still
hits the disk.  Three layers sit below the tools and never touch the disk:

* :class:`HotCache` keeps file bytes keyed by absolute path and the file's
  ``mtime_ns``/size, so a changed file is never served from a stale entry.
* :class:`TextCache` keeps the decoded text plus a compact ``array('Q')`` table
  of line offsets.  Repeated reads and searches reuse the decode, the line
  split and the SHA-256 digest; a line range is one slice instead of a scan.
* :class:`ToolHotCache` keeps successful read-only tool results so a later
  swarm run reuses evidence when its file signature is unchanged.

The budgets adapt to the machine instead of being fixed constants.  Bytes use a
fifth of free RAM (64 MiB–2 GiB, ``MARIANA_HOT_CACHE_MB``); decoded text uses a
tenth (32 MiB–1 GiB, ``MARIANA_TEXT_CACHE_MB``).  Large files and binary data
are never stored.  Every cache is in-memory only.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
import time
from array import array
from collections import OrderedDict
from itertools import accumulate

MIN_BUDGET = 64 * 1024 * 1024
MAX_BUDGET = 2 * 1024 * 1024 * 1024
DEFAULT_BUDGET = 256 * 1024 * 1024
MAX_ENTRY_BYTES = 8 * 1024 * 1024
DEFAULT_TTL = 600.0
MIN_TEXT_BUDGET = 32 * 1024 * 1024
MAX_TEXT_BUDGET = 1024 * 1024 * 1024
DEFAULT_TEXT_BUDGET = 128 * 1024 * 1024
MIN_TOOL_CACHE_ENTRIES = 64
MAX_TOOL_CACHE_ENTRIES = 4096
DEFAULT_TOOL_CACHE_ENTRIES = 512
DEFAULT_TOOL_CACHE_CHARS = 32_000_000
MAX_TOOL_CACHE_RESULT = 512_000


def _available_memory() -> int:
    """Best-effort free RAM in bytes, without a third-party dependency."""
    try:
        with open("/proc/meminfo", encoding="ascii", errors="ignore") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return 0


def cache_budget() -> int:
    """The byte-cache budget: an explicit env override, else a share of free RAM."""
    override = os.environ.get("MARIANA_HOT_CACHE_MB", "").strip()
    if override:
        try:
            value = int(float(override) * 1024 * 1024)
        except ValueError:
            value = 0
        if value > 0:
            return max(MIN_BUDGET, min(MAX_BUDGET, value))
    available = _available_memory()
    if available <= 0:
        return DEFAULT_BUDGET
    return max(MIN_BUDGET, min(MAX_BUDGET, available // 5))


def text_cache_budget() -> int:
    """The decoded-text budget: an explicit env override, else free RAM/10."""
    override = os.environ.get("MARIANA_TEXT_CACHE_MB", "").strip()
    if override:
        try:
            value = int(float(override) * 1024 * 1024)
        except ValueError:
            value = 0
        if value > 0:
            return max(MIN_TEXT_BUDGET, min(MAX_TEXT_BUDGET, value))
    available = _available_memory()
    if available <= 0:
        return DEFAULT_TEXT_BUDGET
    return max(MIN_TEXT_BUDGET, min(MAX_TEXT_BUDGET, available // 10))


def hot_agents_enabled() -> bool:
    """Whether a swarm may reuse read-only results from an earlier run."""
    value = os.environ.get("MARIANA_SWARM_HOT_AGENTS", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def file_signature(path) -> str:
    """A cheap change signature for one file or directory (``""`` when absent)."""
    try:
        info = os.stat(path)
    except OSError:
        return ""
    return f"{info.st_mtime_ns}:{info.st_size}"


class HotCache:
    """A bounded LRU of ``key -> (signature, bytes, expires_at)``."""

    def __init__(self, budget: int | None = None, ttl: float = DEFAULT_TTL):
        self.budget = max(0, int(budget if budget is not None else cache_budget()))
        self.ttl = max(1.0, float(ttl))
        self._entries: OrderedDict[str, tuple[str, bytes, float]] = OrderedDict()
        self._chars = 0
        self._stats = {"hits": 0, "misses": 0, "evictions": 0, "stores": 0}
        self._lock = threading.Lock()

    def get(self, key: str, signature: str) -> bytes | None:
        """Return cached bytes for an unchanged signature, else ``None``."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._stats["misses"] += 1
                return None
            stored_signature, value, expires = entry
            if stored_signature != signature or expires <= now:
                self._entries.pop(key, None)
                self._chars -= len(value)
                self._stats["misses"] += 1
                if expires <= now:
                    self._stats["evictions"] += 1
                return None
            self._entries.move_to_end(key)
            self._stats["hits"] += 1
            return value

    def put(self, key: str, signature: str, value: bytes,
            ttl: float | None = None) -> bool:
        """Store bytes when they fit the per-entry and total budgets."""
        if self.budget <= 0 or len(value) > MAX_ENTRY_BYTES or len(value) > self.budget:
            return False
        expires = time.monotonic() + (self.ttl if ttl is None else max(1.0, float(ttl)))
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._chars -= len(old[1])
            self._entries[key] = (signature, value, expires)
            self._chars += len(value)
            self._stats["stores"] += 1
            while self._chars > self.budget and self._entries:
                _, dropped = self._entries.popitem(last=False)
                self._chars -= len(dropped[1])
                self._stats["evictions"] += 1
        return True

    def invalidate(self, prefix: str = "") -> int:
        """Drop one key, or every key beginning with ``prefix``."""
        with self._lock:
            if not prefix:
                count = len(self._entries)
                self._entries.clear()
                self._chars = 0
                return count
            doomed = [key for key in self._entries if key.startswith(prefix)]
            for key in doomed:
                _, value, _ = self._entries.pop(key)
                self._chars -= len(value)
            return len(doomed)

    def clear(self) -> None:
        self.invalidate()

    def stats(self) -> dict:
        with self._lock:
            return {
                **self._stats, "entries": len(self._entries), "chars": self._chars,
                "budget": self.budget,
            }


HOT_CACHE = HotCache()


class DecodedText:
    """Decoded text with a compact line-offset table.

    ``starts`` is an ``array('Q')`` of character offsets (one per line plus a
    sentinel).  A line-range read is then an O(1) lookup and one string slice,
    and the offsets cost eight bytes per line instead of another copy of the
    text.  ``lines`` is the exact ``splitlines`` result and is retained because
    the search and read paths scan it; both views share the same decode.
    """

    __slots__ = ("text", "lines", "starts", "sha256", "encoding", "chars")

    def __init__(self, text: str, sha256: str, encoding: str):
        self.text = text
        self.lines = text.splitlines(keepends=True)
        # accumulate/map run the offset math in C; the equivalent Python loop
        # spent ~10 ms on a 1 MB, 90k-line source every time Studio re-read it.
        self.starts = array("Q", accumulate(map(len, self.lines), initial=0))
        self.sha256 = sha256
        self.encoding = encoding
        # Both the text and the retained line strings occupy memory.
        self.chars = len(text) * 2 + 8 * len(self.lines)

    @property
    def total_lines(self) -> int:
        return len(self.lines)

    def line(self, number: int) -> str:
        """The 1-based line, including its terminator, or ``""``."""
        if number < 1 or number > len(self.lines):
            return ""
        return self.lines[number - 1]

    def slice_lines(self, start: int, end: int) -> str:
        """The text for the 1-based inclusive line range ``start..end``."""
        total = len(self.lines)
        if not total or start < 1 or start > total or end < start:
            return ""
        end = min(total, end)
        return self.text[self.starts[start - 1]:self.starts[end]]

    def iter_lines(self, start: int = 1, end: int | None = None):
        """Yield retained lines (with terminators) in the requested range."""
        first = max(0, int(start) - 1)
        last = len(self.lines) if end is None else min(len(self.lines), int(end))
        for index in range(first, last):
            yield self.lines[index]

    def stats(self) -> dict:
        """A small description for the run cache counters."""
        return {"lines": len(self.lines), "chars": len(self.text),
                "encoding": self.encoding, "sha256": self.sha256}


class TextCache:
    """A bounded LRU of ``key -> (signature, DecodedText, expires_at)``."""

    def __init__(self, budget: int | None = None, ttl: float = DEFAULT_TTL):
        self.budget = max(0, int(budget if budget is not None else text_cache_budget()))
        self.ttl = max(1.0, float(ttl))
        self._entries: OrderedDict[str, tuple[str, DecodedText, float]] = OrderedDict()
        self._chars = 0
        self._loading: dict[tuple[str, str], threading.Event] = {}
        self._stats = {"hits": 0, "misses": 0, "evictions": 0, "stores": 0,
                       "coalesced": 0}
        self._lock = threading.Lock()

    def get(self, key: str, signature: str) -> DecodedText | None:
        """Return decoded text for an unchanged signature, else ``None``."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._stats["misses"] += 1
                return None
            stored_signature, value, expires = entry
            if stored_signature != signature or expires <= now:
                self._entries.pop(key, None)
                self._chars -= value.chars
                self._stats["misses"] += 1
                if expires <= now:
                    self._stats["evictions"] += 1
                return None
            self._entries.move_to_end(key)
            self._stats["hits"] += 1
            return value

    def get_or_load(self, key: str, signature: str, loader) -> DecodedText | None:
        """Fetch one entry, decoding it once even when several members ask together."""
        value = self.get(key, signature)
        if value is not None:
            return value
        token = (key, signature)
        with self._lock:
            event = self._loading.get(token)
            leader = event is None
            if leader:
                event = threading.Event()
                self._loading[token] = event
            else:
                self._stats["coalesced"] += 1
        if not leader:
            event.wait(timeout=60.0)
            return self.get(key, signature)
        try:
            value = loader()
            if value is not None:
                self.put(key, signature, value)
            return value
        finally:
            with self._lock:
                self._loading.pop(token, None)
            event.set()

    def put(self, key: str, signature: str, value: DecodedText,
            ttl: float | None = None) -> bool:
        """Store decoded text when it fits the per-entry and total budgets."""
        if (self.budget <= 0 or value.chars > MAX_ENTRY_BYTES * 2
                or value.chars > self.budget):
            return False
        expires = time.monotonic() + (self.ttl if ttl is None else max(1.0, float(ttl)))
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._chars -= old[1].chars
            self._entries[key] = (signature, value, expires)
            self._chars += value.chars
            self._stats["stores"] += 1
            while self._chars > self.budget and self._entries:
                _, dropped = self._entries.popitem(last=False)
                self._chars -= dropped[1].chars
                self._stats["evictions"] += 1
        return True

    def invalidate(self, prefix: str = "") -> int:
        """Drop one key, or every key beginning with ``prefix``."""
        with self._lock:
            if not prefix:
                count = len(self._entries)
                self._entries.clear()
                self._chars = 0
                return count
            doomed = [key for key in self._entries if key.startswith(prefix)]
            for key in doomed:
                _, value, _ = self._entries.pop(key)
                self._chars -= value.chars
            return len(doomed)

    def clear(self) -> None:
        self.invalidate()

    def stats(self) -> dict:
        with self._lock:
            return {
                **self._stats, "entries": len(self._entries), "chars": self._chars,
                "budget": self.budget, "loading": len(self._loading),
            }


TEXT_CACHE = TextCache()


class ToolHotCache:
    """A bounded LRU of successful read-only tool results shared across runs.

    A swarm keeps a run-scoped result cache.  This layer lets the *next* run
    reuse the same evidence when the caller supplies a scope (usually the
    workspace) and a file signature; a changed file invalidates the lookup.
    """

    def __init__(self, max_entries: int = DEFAULT_TOOL_CACHE_ENTRIES,
                 max_chars: int = DEFAULT_TOOL_CACHE_CHARS,
                 ttl: float = 120.0):
        self.max_entries = max(MIN_TOOL_CACHE_ENTRIES,
                               min(MAX_TOOL_CACHE_ENTRIES, int(max_entries)))
        self.max_chars = max(1_000_000, int(max_chars))
        self.ttl = max(1.0, float(ttl))
        self._entries: OrderedDict[str, tuple[float, str, float]] = OrderedDict()
        self._chars = 0
        self._stats = {"hits": 0, "misses": 0, "stores": 0, "evictions": 0,
                       "saved_seconds": 0.0}
        self._lock = threading.Lock()

    @staticmethod
    def key(scope: str, tool_id: str, signature: str, arguments=None, *,
            digest: str | None = None, path: str | None = None) -> str:
        """A stable key over the sandbox scope, target path, tool, signature and input.

        The path sits directly after the scope so a write can invalidate one
        file's entries (``scope\x1fpath\x1f``) without discarding cached reads
        of other files.  Callers that already hashed the canonical input may
        pass ``digest`` and skip a second JSON serialisation; callers that
        resolved the target against their workspace may pass the canonical
        relative ``path`` so equivalent spellings share invalidation.
        """
        if path is None:
            path = ""
            if isinstance(arguments, dict):
                raw = arguments.get("path") or arguments.get("file")
                if isinstance(raw, str):
                    path = raw.strip().strip("`'\"").replace("\\", "/")
                    while path.startswith("./"):
                        path = path[2:]
                    parts: list[str] = []
                    for part in path.split("/"):
                        if part in {"", "."}:
                            continue
                        if part == ".." and parts:
                            parts.pop()
                            continue
                        parts.append(part)
                    path = "/".join(parts)
        if digest is None:
            payload = json.dumps({"tool": tool_id, "input": arguments},
                                 sort_keys=True, default=str, separators=(",", ":"))
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"{scope}\x1f{path}\x1f{tool_id}\x1f{signature}\x1f{digest}"

    def get(self, key: str) -> tuple[str, float] | None:
        """Return ``(encoded, elapsed)`` for a live entry, else ``None``."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._stats["misses"] += 1
                return None
            expires, encoded, elapsed = entry
            if expires <= now:
                self._entries.pop(key, None)
                self._chars -= len(encoded)
                self._stats["misses"] += 1
                self._stats["evictions"] += 1
                return None
            self._entries.move_to_end(key)
            self._stats["hits"] += 1
            self._stats["saved_seconds"] += elapsed
            return encoded, elapsed

    def put(self, key: str, encoded: str, elapsed: float = 0.0,
            ttl: float | None = None) -> bool:
        """Store one bounded result; a result above the per-entry cap is skipped."""
        if not encoded or len(encoded) > MAX_TOOL_CACHE_RESULT:
            return False
        expires = time.monotonic() + (self.ttl if ttl is None else max(1.0, float(ttl)))
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._chars -= len(old[1])
            self._entries[key] = (expires, encoded, float(elapsed))
            self._chars += len(encoded)
            self._stats["stores"] += 1
            while (len(self._entries) > self.max_entries
                   or self._chars > self.max_chars):
                _, dropped = self._entries.popitem(last=False)
                self._chars -= len(dropped[1])
                self._stats["evictions"] += 1
        return True

    def invalidate(self, prefix: str = "") -> int:
        """Drop one key, or every key beginning with ``prefix``."""
        with self._lock:
            if not prefix:
                count = len(self._entries)
                self._entries.clear()
                self._chars = 0
                return count
            doomed = [key for key in self._entries if key.startswith(prefix)]
            for key in doomed:
                _, encoded, _ = self._entries.pop(key)
                self._chars -= len(encoded)
            return len(doomed)

    def clear(self) -> None:
        self.invalidate()

    def stats(self) -> dict:
        with self._lock:
            return {
                **self._stats, "entries": len(self._entries), "chars": self._chars,
                "max_entries": self.max_entries, "max_chars": self.max_chars,
            }


TOOL_HOT_CACHE = ToolHotCache()


def read_cached(path, max_bytes: int, cache: HotCache | None = None, accept=None,
                *, info=None):
    """Read a small file through the hot cache.

    Returns ``(data, stat)`` or ``(None, stat)`` when the path is missing, too
    large, unreadable, or rejected by ``accept(data)``.  Rejected bytes are not
    cached, so binary files never occupy the budget.
    """
    cache = cache or HOT_CACHE
    if info is None:
        try:
            info = os.stat(path)
        except OSError:
            return None, None
    if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
        return None, info
    signature = f"{info.st_mtime_ns}:{info.st_size}"
    key = str(path)
    data = cache.get(key, signature)
    if data is None:
        try:
            with open(path, "rb") as handle:
                data = handle.read(max_bytes + 1)
        except OSError:
            return None, info
        if len(data) > max_bytes or (accept is not None and not accept(data)):
            return None, info
        cache.put(key, signature, data)
    return data, info


def read_text_cached(path, max_bytes: int, encoding: str = "utf-8",
                     errors: str = "replace", cache: TextCache | None = None,
                     accept=None):
    """Read and decode a small text file through the decoded-text cache.

    Returns ``(DecodedText, stat)`` or ``(None, stat)``.  The decode, line split
    and SHA-256 digest run once per unchanged file; a line read or a search
    reuses all three.  Concurrent callers for the same file share one decode.
    """
    cache = cache or TEXT_CACHE
    try:
        info = os.stat(path)
    except OSError:
        return None, None
    if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
        return None, info
    signature = f"{info.st_mtime_ns}:{info.st_size}"
    key = f"{path}\x00{encoding}\x00{errors}"

    def load() -> DecodedText | None:
        data, _ = read_cached(path, max_bytes, accept=accept, info=info)
        if data is None:
            return None
        try:
            text = data.decode(encoding, errors=errors)
        except (LookupError, UnicodeError):
            return None
        try:
            after = os.stat(path)
        except OSError:
            return None
        if f"{after.st_mtime_ns}:{after.st_size}" != signature:
            return None  # changed while decoding; never cache a stale view
        if text.startswith("\ufeff"):
            text = text[1:]
        return DecodedText(text, hashlib.sha256(data).hexdigest(), encoding)

    value = cache.get_or_load(key, signature, load)
    return value, info


__all__ = [
    "DEFAULT_BUDGET", "DEFAULT_TEXT_BUDGET", "DEFAULT_TOOL_CACHE_CHARS",
    "DEFAULT_TOOL_CACHE_ENTRIES", "DecodedText", "HOT_CACHE", "HotCache",
    "MAX_ENTRY_BYTES", "MAX_TEXT_BUDGET", "MAX_TOOL_CACHE_ENTRIES",
    "MAX_TOOL_CACHE_RESULT", "MIN_BUDGET", "MIN_TEXT_BUDGET", "MIN_TOOL_CACHE_ENTRIES",
    "TEXT_CACHE", "TOOL_HOT_CACHE", "TextCache", "ToolHotCache", "cache_budget",
    "file_signature", "hot_agents_enabled", "read_cached", "read_text_cached",
    "text_cache_budget",
]
