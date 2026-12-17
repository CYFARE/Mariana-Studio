"""Recoverable spill files for oversized tool and agent observations.

A bounded observation protects the context window, but truncating the only copy
loses the test log, search output or command transcript the model may need next.
:class:`SpillStore` writes the full payload into a bounded, session-scoped
directory under ``agent-workspace/spill`` and returns a small handle the model
can read back with ``spill.read``.  Writes are atomic; reads are bounded and
path-safe; cleanup is amortised on write so a long session cannot grow without
limit.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

from ..workspace import ensure_workspace

SPILL_ID = re.compile(r"spill-[a-f0-9]{12,32}\Z")
NAMESPACE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}\Z")
MAX_WRITE_BYTES = 32_000_000
MAX_READ_CHARS = 100_000
DEFAULT_READ_CHARS = 20_000
MAX_FILES = 64
MAX_AGE_SECONDS = 86_400.0


def _namespace_parts(namespace) -> list[str]:
    raw = str(namespace or "default")
    parts = [part for part in re.split(r"[/\\]+", raw) if part]
    if not parts:
        parts = ["default"]
    cleaned = []
    for part in parts[-4:]:
        if not NAMESPACE.fullmatch(part):
            part = re.sub(r"[^a-zA-Z0-9_.-]+", "-", part).strip(".-")[:48] or "session"
        cleaned.append(part)
    return cleaned


def parse_json_text(encoded: str):
    """Decode our own JSON text, converting non-finite numbers to null."""
    return json.loads(encoded, parse_constant=lambda _token: None)


def encode_json(value) -> str:
    """Encode a JSON-like value the same way :func:`agents.tools.json_safe` does."""
    # Most payloads contain no NaN/Infinity, so the strict single pass avoids a
    # full decode and re-encode of every tool observation.
    try:
        return json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
    except (TypeError, RecursionError):
        return json.dumps(str(value), ensure_ascii=False)
    except ValueError:
        pass
    try:
        encoded = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return json.dumps(str(value), ensure_ascii=False)
    # Neutralise NaN/Infinity before the text goes into a spill file or preview.
    try:
        return json.dumps(parse_json_text(encoded), ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return json.dumps(str(value), ensure_ascii=False)


def _within(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


class SpillStore:
    """Bounded per-session spill files readable by id or by ``spill.read``."""

    def __init__(self, root: Path, namespace: str = "default", *,
                 max_files: int = MAX_FILES, max_age_seconds: float = MAX_AGE_SECONDS,
                 max_bytes: int = MAX_WRITE_BYTES):
        self.root = ensure_workspace(root)
        self.namespace = "/".join(_namespace_parts(namespace))
        self.directory = (self.root / "spill").joinpath(*_namespace_parts(namespace))
        self.max_files = max(1, min(512, int(max_files or MAX_FILES)))
        self.max_age_seconds = max(60.0, float(max_age_seconds or MAX_AGE_SECONDS))
        self.max_bytes = max(1_000, min(MAX_WRITE_BYTES, int(max_bytes or MAX_WRITE_BYTES)))
        self._lock = threading.Lock()
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            pass

    def _path(self, spill_id: str) -> Path:
        identifier = str(spill_id or "").strip()
        if not SPILL_ID.fullmatch(identifier):
            raise ValueError("Invalid spill id; use the id returned with the tool result")
        path = (self.directory / f"{identifier}.txt").resolve()
        if not _within(self.directory, path):
            raise ValueError("Invalid spill id")
        return path

    def _meta_path(self, spill_id: str) -> Path:
        return self._path(spill_id).with_suffix(".json")

    def write(self, content, *, label: str = "output") -> dict:
        """Store one payload atomically and return its bounded metadata."""
        text = content if isinstance(content, str) else str(content if content is not None else "")
        payload = text.encode("utf-8", errors="replace")
        original_bytes = len(payload)
        stored = payload[:self.max_bytes]
        truncated = original_bytes > len(stored)
        if truncated:
            stored += (f"\n… (spill stored the first {len(stored):,} of "
                       f"{original_bytes:,} bytes)").encode("utf-8")
        identifier = f"spill-{secrets.token_hex(8)}"
        path = self._path(identifier)
        meta_path = self._meta_path(identifier)
        temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary.write_bytes(stored)
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        stored_chars = len(stored.decode("utf-8", errors="replace"))
        metadata = {
            "spill_id": identifier,
            "label": str(label or "output")[:120],
            "bytes": len(stored),
            "chars": stored_chars,
            "original_chars": len(text),
            "original_bytes": original_bytes,
            "truncated": truncated,
            "created": time.time(),
            "namespace": self.namespace,
        }
        try:
            meta_tmp = meta_path.with_name(f".{meta_path.name}.{secrets.token_hex(4)}.tmp")
            meta_tmp.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
            os.replace(meta_tmp, meta_path)
        except OSError:
            pass
        self.cleanup()
        return metadata

    def metadata(self, spill_id: str) -> dict:
        path = self._path(spill_id)
        if not path.is_file():
            raise FileNotFoundError(f"Spill file {spill_id!r} was not found")
        meta_path = self._meta_path(spill_id)
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["spill_id"] = spill_id
                return data
        except (OSError, json.JSONDecodeError):
            pass
        stat = path.stat()
        return {"spill_id": spill_id, "bytes": stat.st_size, "chars": stat.st_size,
                "truncated": False, "created": stat.st_mtime, "namespace": self.namespace,
                "label": "output"}

    def read(self, spill_id: str, offset: int = 0, limit: int = DEFAULT_READ_CHARS) -> dict:
        """Read a bounded slice of one spill file by character offset."""
        path = self._path(spill_id)
        if not path.is_file():
            raise FileNotFoundError(f"Spill file {spill_id!r} was not found")
        try:
            start = max(0, int(offset or 0))
        except (TypeError, ValueError, OverflowError):
            start = 0
        try:
            size = int(limit or DEFAULT_READ_CHARS)
        except (TypeError, ValueError, OverflowError):
            size = DEFAULT_READ_CHARS
        size = max(1, min(MAX_READ_CHARS, size))
        text = path.read_text(encoding="utf-8", errors="replace")
        total = len(text)
        end = min(total, start + size)
        return {
            "spill_id": spill_id,
            "offset": start,
            "next_offset": end if end < total else None,
            "total_chars": total,
            "truncated": end < total,
            "text": text[start:end],
        }

    def list(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(200, int(limit or 50)))
        entries = []
        try:
            files = list(self.directory.glob("spill-*.txt"))
        except OSError:
            return []
        files.sort(key=lambda item: item.stat().st_mtime if item.exists() else 0.0,
                   reverse=True)
        for path in files[:limit]:
            identifier = path.stem
            try:
                entries.append(self.metadata(identifier))
            except (OSError, ValueError):
                continue
        return entries

    def delete(self, spill_id: str) -> bool:
        path = self._path(spill_id)
        removed = False
        for target in (path, self._meta_path(spill_id)):
            try:
                target.unlink()
                removed = True
            except OSError:
                pass
        return removed

    def cleanup(self) -> int:
        """Drop expired or excess spill files; safe to call often."""
        removed = 0
        now = time.time()
        with self._lock:
            try:
                files = [path for path in self.directory.glob("spill-*.txt")
                         if path.is_file()]
            except OSError:
                return 0
            infos = []
            for path in files:
                try:
                    infos.append((path.stat().st_mtime, path))
                except OSError:
                    continue
            infos.sort(key=lambda item: item[0])
            keep_from = max(0, len(infos) - self.max_files)
            for index, (mtime, path) in enumerate(infos):
                expired = (now - mtime) > self.max_age_seconds
                over = index < keep_from
                if not (expired or over):
                    continue
                for target in (path, path.with_suffix(".json")):
                    try:
                        target.unlink()
                        if target == path:
                            removed += 1
                    except OSError:
                        pass
        return removed

    def exists(self, spill_id: str) -> bool:
        try:
            return self._path(spill_id).is_file()
        except ValueError:
            return False


def bounded_json(value, limit: int, spill: SpillStore | None = None, *,
                 field: str = "tool_output", label: str = "tool"):
    """Bound a tool observation, spilling the full payload when a store is given.

    The return shape matches :func:`agents.tools.json_safe` for small values and
    for oversized values without a spill store.  With a store, the oversized
    result additionally carries ``spill_id`` and ``spill_chars`` so a later
    ``spill.read`` can load the rest without re-running the tool.
    """
    limit = max(1, int(limit or 1))
    encoded = encode_json(value)
    if len(encoded) <= limit:
        try:
            return parse_json_text(encoded)
        except (TypeError, ValueError, RecursionError):
            return str(value)
    preview = encoded[:limit]
    if spill is None:
        return {"truncated": True, "chars": len(encoded), "preview": preview}
    metadata = spill.write(encoded, label=f"{label}:{field}")
    return {
        "truncated": True,
        "chars": len(encoded),
        "preview": preview,
        "spill_id": metadata["spill_id"],
        "spill_chars": metadata["chars"],
        "spill_bytes": metadata["bytes"],
        "hint": ("The full result is saved as a spill file. Call spill.read with "
                 f"spill_id={metadata['spill_id']!r} and offset/limit to read it."),
    }


__all__ = [
    "DEFAULT_READ_CHARS", "SpillStore", "bounded_json", "encode_json",
    "parse_json_text",
]
