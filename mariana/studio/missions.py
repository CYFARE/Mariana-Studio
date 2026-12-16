"""Durable storage for swarm mission ledgers (graph, todolist and timeline).

Every completed (or failed) swarm can save its exported mission state under
``agent-workspace/missions/<id>.json``.  The archive keeps the cold node history
so a later run or operator can expand an old digest, search the archived graph,
or restore a node without re-running the swarm.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from ..agents.mission import SwarmGraph
from ..workspace import ensure_workspace, read_json, write_json
from .errors import BadRequestError, NotFoundError

MISSION_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,119}\Z")
MAX_MISSIONS = 300
MAX_STATE_BYTES = 8_000_000


def _clean_id(value) -> str:
    identifier = str(value or "").strip()
    if not identifier or not MISSION_ID.fullmatch(identifier):
        raise BadRequestError(
            "A mission id uses letters, digits, dots, dashes, underscores or colons")
    return identifier


class MissionStore:
    """Persist, list, inspect and restore swarm mission archives."""

    def __init__(self, root: Path, settings=None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.directory = self.workspace / "missions"
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._settings = settings if callable(settings) else (lambda: settings or {})

    def _path(self, mission_id: str) -> Path:
        identifier = _clean_id(mission_id)
        path = (self.directory / f"{identifier}.json").resolve()
        try:
            path.relative_to(self.directory.resolve())
        except ValueError:
            raise BadRequestError("A valid mission id is required") from None
        return path

    def save(self, mission_id: str, state: dict, *, meta: dict | None = None) -> dict:
        """Save one exported mission state atomically, pruning old archives."""
        if not isinstance(state, dict):
            raise BadRequestError("Mission state must be an object")
        identifier = _clean_id(mission_id)
        record = {
            "version": 1,
            "id": identifier,
            "updated": time.time(),
            "meta": {
                str(key)[:60]: str(value)[:300]
                for key, value in (meta or {}).items() if value is not None
            },
            "state": state,
        }
        encoded_size = len(str(record).encode("utf-8", errors="replace"))
        if encoded_size > MAX_STATE_BYTES:
            raise BadRequestError("Mission state is too large to archive")
        write_json(self._path(identifier), record, mode=0o600)
        self._prune()
        return self.summary(record)

    def _prune(self) -> None:
        try:
            files = sorted(self.directory.glob("*.json"),
                           key=lambda item: item.stat().st_mtime if item.exists() else 0.0,
                           reverse=True)
        except OSError:
            return
        for path in files[MAX_MISSIONS:]:
            try:
                path.unlink()
            except OSError:
                pass

    @staticmethod
    def summary(record: dict) -> dict:
        state = record.get("state") if isinstance(record.get("state"), dict) else {}
        graph = state.get("graph") if isinstance(state.get("graph"), dict) else {}
        todos = state.get("todos") if isinstance(state.get("todos"), dict) else {}
        nodes = graph.get("nodes") if isinstance(graph.get("nodes"), list) else []
        cold = graph.get("cold") if isinstance(graph.get("cold"), list) else []
        steps = todos.get("steps") if isinstance(todos.get("steps"), list) else []
        return {
            "id": record.get("id"),
            "updated": record.get("updated"),
            "goal": str(state.get("goal") or record.get("meta", {}).get("goal") or "")[:300],
            "meta": record.get("meta") if isinstance(record.get("meta"), dict) else {},
            "nodes": len(nodes),
            "edges": len(graph.get("edges") or []) if isinstance(graph.get("edges"), list) else 0,
            "cold": len(cold),
            "todos": len(steps),
        }

    def _load_record(self, mission_id: str) -> dict:
        stored = read_json(self._path(mission_id), {})
        if not isinstance(stored, dict) or not isinstance(stored.get("state"), dict):
            raise NotFoundError("That mission archive was not found")
        return stored

    def list(self, limit: int = 50) -> dict:
        take = max(1, min(200, int(limit or 50)))
        items = []
        try:
            files = sorted(self.directory.glob("*.json"),
                           key=lambda item: item.stat().st_mtime if item.exists() else 0.0,
                           reverse=True)
        except OSError:
            files = []
        for path in files[:take]:
            stored = read_json(path, {})
            if isinstance(stored, dict) and isinstance(stored.get("state"), dict):
                items.append(self.summary(stored))
        return {"missions": items, "count": len(items)}

    def load(self, mission_id: str) -> dict:
        record = self._load_record(mission_id)
        return {"id": record.get("id"), "updated": record.get("updated"),
                "meta": record.get("meta") or {}, "state": record["state"],
                "summary": self.summary(record)}

    def latest(self) -> dict:
        items = self.list(limit=1)["missions"]
        if not items:
            raise NotFoundError("No mission archives have been saved yet")
        return items[0]

    def _graph(self, mission_id: str) -> tuple[dict, SwarmGraph]:
        record = self._load_record(mission_id)
        state = record["state"]
        graph_state = state.get("graph") if isinstance(state.get("graph"), dict) else {}
        return record, SwarmGraph.from_state(graph_state)

    def search(self, mission_id: str, query: str, *, limit: int = 20) -> dict:
        record, graph = self._graph(mission_id)
        hits = graph.search(str(query or ""), limit=limit, include_cold=True)
        return {"mission_id": record.get("id"), "query": str(query or ""),
                "results": hits, "count": len(hits)}

    def expand(self, target: str, *, mission_id: str = "") -> dict:
        """Expand one cold digest id (``cold-1``) or archived node from a mission."""
        wanted = str(mission_id or "").strip()
        if not wanted:
            wanted = str(self.latest()["id"])
        record, graph = self._graph(wanted)
        expanded = graph.expand_cold(str(target or "").strip())
        if expanded is None:
            raise NotFoundError(
                "That mission node or cold digest is not in the archive; list or search "
                "the mission first")
        return {"mission_id": record.get("id"), "expansion": expanded}

    def restore(self, node_id: str, *, mission_id: str = "") -> dict:
        """Bring one archived node back into a mission's active graph and save it."""
        wanted = str(mission_id or "").strip()
        if not wanted:
            wanted = str(self.latest()["id"])
        record, graph = self._graph(wanted)
        restored = graph.restore_node(str(node_id or "").strip())
        if restored is None:
            raise NotFoundError("That node is not archived in this mission")
        state = dict(record["state"])
        state["graph"] = graph.export_state()
        record = {"version": 1, "id": record.get("id"), "updated": time.time(),
                  "meta": record.get("meta") or {}, "state": state}
        write_json(self._path(str(record["id"])), record, mode=0o600)
        return {"mission_id": record["id"], "restored": restored,
                "summary": self.summary(record)}

    def remove(self, mission_id: str) -> dict:
        identifier = _clean_id(mission_id)
        path = self._path(identifier)
        if not path.is_file():
            raise NotFoundError("That mission archive was not found")
        try:
            path.unlink()
        except OSError as error:
            raise BadRequestError(f"Could not remove mission archive: {error}") from None
        return {"deleted": True, "id": identifier}


__all__ = ["MissionStore"]
