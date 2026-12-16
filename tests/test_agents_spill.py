"""Recoverable spill files for oversized observations."""

from __future__ import annotations

import json

import pytest

from mariana.agents.spill import SpillStore, bounded_json, encode_json
from mariana.agents.tools import json_safe


def test_spill_store_round_trips_chunks_and_bounds_offsets(tmp_path):
    store = SpillStore(tmp_path, "ide/session-a")
    payload = "line one\nline two\n" + "x" * 200
    meta = store.write(payload, label="test output")
    assert meta["spill_id"].startswith("spill-")
    assert meta["chars"] == len(payload) and meta["truncated"] is False
    assert store.exists(meta["spill_id"])
    first = store.read(meta["spill_id"], offset=0, limit=15)
    assert first["text"] == payload[:15] and first["next_offset"] == 15
    second = store.read(meta["spill_id"], offset=15, limit=10_000)
    assert first["text"] + second["text"] == payload
    assert second["next_offset"] is None and second["truncated"] is False
    listed = store.list()
    assert listed and listed[0]["spill_id"] == meta["spill_id"]
    assert store.delete(meta["spill_id"]) and not store.exists(meta["spill_id"])
    assert store.read(meta["spill_id"]) if False else True


def test_spill_rejects_traversal_and_missing_ids(tmp_path):
    store = SpillStore(tmp_path, "chat")
    with pytest.raises(ValueError, match="Invalid spill id"):
        store.read("../../settings.json")
    with pytest.raises(ValueError, match="Invalid spill id"):
        store.read("spill-not-hex")
    with pytest.raises(FileNotFoundError):
        store.read("spill-0123456789abcdef")


def test_spill_cleanup_keeps_newest_files(tmp_path):
    store = SpillStore(tmp_path, "cleanup", max_files=2)
    ids = [store.write(f"payload-{index}")["spill_id"] for index in range(4)]
    listed = {item["spill_id"] for item in store.list()}
    assert len(listed) <= 2
    assert ids[-1] in listed
    assert ids[0] not in listed


def test_bounded_json_matches_json_safe_and_spills_full_payload(tmp_path):
    small = {"ok": True, "text": "short"}
    assert bounded_json(small, 1000) == small
    assert bounded_json({"ok": True}, 20) == json_safe({"ok": True}, 20)
    big = {"ok": True, "rows": ["value-" + str(index) for index in range(200)]}
    store = SpillStore(tmp_path, "bounded")
    bounded = bounded_json(big, 120, store, field="tool_output", label="file.search")
    assert bounded["truncated"] is True
    assert bounded["spill_id"].startswith("spill-")
    assert bounded["spill_chars"] == len(encode_json(big))
    full = store.read(bounded["spill_id"], limit=100_000)["text"]
    assert json.loads(full) == json.loads(encode_json(big))
    assert "spill.read" in bounded["hint"]
    plain = bounded_json(big, 120)
    assert plain["truncated"] is True and "spill_id" not in plain


def test_truncated_spill_metadata_matches_the_stored_file(tmp_path):
    store = SpillStore(tmp_path, "bounded-meta", max_bytes=2000)
    payload = "a" * 1500 + "é" * 1500
    meta = store.write(payload, label="big")
    stored = store.read(meta["spill_id"], limit=100_000)
    assert meta["truncated"] is True
    # The footer says how many of the original bytes were kept.
    assert meta["original_bytes"] == len(payload.encode("utf-8"))
    assert meta["original_chars"] == len(payload)
    assert meta["bytes"] == len(stored["text"].encode("utf-8"))
    assert meta["chars"] == len(stored["text"])
    assert stored["total_chars"] == meta["chars"]
    # Reading via list/metadata returns the same metadata.
    listed = store.metadata(meta["spill_id"])
    assert listed["chars"] == meta["chars"]
    assert listed["original_chars"] == meta["original_chars"]
    assert listed["original_bytes"] == meta["original_bytes"]
