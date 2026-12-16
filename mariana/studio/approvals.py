"""Unified approval registry, decision audit trail and one-time remote tokens.

The IDE dialog and Chat's interactive tools register one pending request with
this service.  Every decision records who decided (human, rule, model, system or
turbo), where it came from and a redacted input preview; the bounded audit trail
survives a restart.  Remote approval links and chat buttons carry a random
one-time token whose SHA-256 digest is the only value stored.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import secrets
import threading
import time
from pathlib import Path

from ..agents.envguard import redact_value
from ..workspace import ensure_workspace, read_json, write_json
from .errors import BadRequestError, ConflictError, NotFoundError

DECIDED_BY = ("human", "rule", "model", "system", "turbo", "autonomous")
DECISIONS = ("allow", "deny", "allow_thread")
DEFAULT_AUDIT_LIMIT = 500
DEFAULT_REMOTE_EXPIRY = 1800
DEFAULT_PENDING_TIMEOUT = 300
MAX_PENDING = 256
MAX_AUDIT = 10_000
MAX_TOKENS = 512


def _hash_token(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()


def _preview(arguments, limit: int = 1_500) -> dict:
    try:
        bounded = redact_value(arguments if isinstance(arguments, dict) else {"value": arguments},
                               limit=400, depth=3)
        encoded = json.dumps(bounded, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return {"preview": str(arguments)[:limit]}
    if len(encoded) > limit:
        return {"preview": encoded[:limit] + "…"}
    return bounded if isinstance(bounded, dict) else {"preview": bounded}


def _invoke_resolver(callback, decision: str, actor: str, source: str,
                     answer: str | None):
    """Pass the optional free-text answer only when the resolver accepts it."""
    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        signature = None
    accepts_answer = False
    if signature is not None:
        parameters = list(signature.parameters.values())
        accepts_answer = any(parameter.kind == inspect.Parameter.VAR_KEYWORD
                             for parameter in parameters) or any(
            parameter.name == "answer" for parameter in parameters)
    if accepts_answer and answer is not None:
        return callback(decision, actor, source, answer)
    return callback(decision, actor, source)


class ApprovalRegistry:
    """Pending human questions, decision audit and single-use remote tokens."""

    def __init__(self, root: Path, settings=None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.path = self.workspace / "approvals.json"
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._lock = threading.RLock()
        self._pending: dict[str, dict] = {}
        self._audit: list[dict] = []
        self._tokens: dict[str, dict] = {}
        self._seq = 0
        self._load()

    def _config(self) -> dict:
        try:
            value = self._settings().get("approvals")
        except Exception:  # noqa: BLE001
            value = None
        value = value if isinstance(value, dict) else {}
        return {
            "audit_limit": max(50, min(MAX_AUDIT, int(value.get("audit_limit") or
                                                       DEFAULT_AUDIT_LIMIT))),
            "remote_expiry_seconds": max(60, min(86_400, int(
                value.get("remote_expiry_seconds") or DEFAULT_REMOTE_EXPIRY))),
            "pending_timeout_seconds": max(10, min(3_600, int(
                value.get("pending_timeout_seconds") or DEFAULT_PENDING_TIMEOUT))),
        }

    def _load(self) -> None:
        stored = read_json(self.path, {})
        if not isinstance(stored, dict):
            return
        entries = stored.get("audit")
        if isinstance(entries, list):
            self._audit = [dict(item) for item in entries[-MAX_AUDIT:]
                           if isinstance(item, dict)]
        tokens = stored.get("tokens")
        now = time.time()
        if isinstance(tokens, dict):
            for digest, record in list(tokens.items())[:MAX_TOKENS]:
                if isinstance(record, dict) and float(record.get("expires") or 0) > now \
                        and not record.get("used"):
                    self._tokens[str(digest)] = dict(record)

    def _persist_locked(self) -> None:
        limit = self._config()["audit_limit"]
        if len(self._audit) > limit:
            self._audit = self._audit[-limit:]
        payload = {"version": 1, "updated": time.time(),
                   "audit": self._audit, "tokens": self._tokens}
        try:
            write_json(self.path, payload, mode=0o600)
        except OSError:
            pass

    # -- pending requests ------------------------------------------------
    def register(self, request: dict, resolve=None, *, request_id: str | None = None,
                 timeout: float | None = None) -> dict:
        """Register one waiting request; ``resolve(decision, actor, source)`` resolves it."""
        with self._lock:
            self._cleanup_pending_locked()
            if len(self._pending) >= MAX_PENDING:
                raise ConflictError(
                    "Too many approval requests are waiting; answer or dismiss one first")
            identifier = str(request_id or f"apr-{secrets.token_hex(6)}")[:80]
            if identifier in self._pending:
                raise ConflictError(
                    "An approval request with that id is already waiting; decide or withdraw it first")
            # A fresh request with a reused id must not inherit old links.
            self._tokens = {digest: record for digest, record in self._tokens.items()
                            if record.get("request_id") != identifier}
            config = self._config()
            lifetime = max(10.0, min(3_600.0, float(timeout or
                                                   config["pending_timeout_seconds"])))
            now = time.time()
            entry = {
                "id": identifier, "created": now, "expires": now + lifetime,
                "kind": str(request.get("kind") or "permission")[:40],
                "tool": str(request.get("tool") or "")[:120],
                "reason": str(request.get("reason") or "")[:2_000],
                "arguments": _preview(request.get("arguments")),
                "parent_id": str(request.get("parent_id") or "")[:120],
                "workspace_id": str(request.get("workspace_id") or "")[:64],
                "run_id": str(request.get("run_id") or "")[:80],
                "question": str(request.get("question") or "")[:1_000],
                "options": list(request.get("options") or [])[:12],
                "allow_free_text": bool(request.get("allow_free_text")),
            }
            self._pending[identifier] = {"entry": entry, "resolve": resolve}
            return self.public(entry)

    def _cleanup_pending_locked(self) -> None:
        now = time.time()
        expired = [identifier for identifier, item in self._pending.items()
                   if float(item["entry"].get("expires") or 0.0) <= now]
        for identifier in expired:
            item = self._pending.pop(identifier, None)
            self._tokens = {digest: record for digest, record in self._tokens.items()
                            if record.get("request_id") != identifier}
            if item is not None:
                self._append_audit_locked({
                    "ts": now, "request_id": identifier,
                    "tool": item["entry"].get("tool"),
                    "decision": "expired", "decided_by": "system",
                    "source": "timeout",
                    "workspace_id": item["entry"].get("workspace_id"),
                    "run_id": item["entry"].get("run_id"),
                })

    @staticmethod
    def public(entry: dict) -> dict:
        return {
            "id": entry["id"], "kind": entry.get("kind") or "permission",
            "tool": entry.get("tool") or "", "reason": entry.get("reason") or "",
            "arguments": entry.get("arguments") or {}, "question": entry.get("question") or "",
            "options": list(entry.get("options") or []),
            "allow_free_text": bool(entry.get("allow_free_text")),
            "parent_id": entry.get("parent_id") or "",
            "workspace_id": entry.get("workspace_id") or "",
            "run_id": entry.get("run_id") or "",
            "created": entry.get("created"), "expires": entry.get("expires"),
        }

    def pending(self, *, workspace_id: str = "", run_id: str = "",
                parent_id: str = "") -> list[dict]:
        with self._lock:
            self._cleanup_pending_locked()
            items = []
            for item in self._pending.values():
                entry = item["entry"]
                if workspace_id and entry.get("workspace_id") != workspace_id:
                    continue
                if run_id and entry.get("run_id") != run_id:
                    continue
                if parent_id and entry.get("parent_id") != parent_id:
                    continue
                items.append(self.public(entry))
            items.sort(key=lambda item: float(item.get("created") or 0.0))
            return items

    def get_pending(self, request_id: str) -> dict | None:
        with self._lock:
            self._cleanup_pending_locked()
            item = self._pending.get(str(request_id or ""))
            return self.public(item["entry"]) if item else None

    def withdraw(self, request_id: str, *, reason: str = "withdrawn") -> bool:
        """Drop a waiting request that was resolved or abandoned outside the registry."""
        identifier = str(request_id or "")
        with self._lock:
            item = self._pending.pop(identifier, None)
            if item is None:
                return False
            entry = item["entry"]
            self._tokens = {digest: record for digest, record in self._tokens.items()
                            if record.get("request_id") != identifier}
            self._append_audit_locked({
                "ts": time.time(), "request_id": identifier,
                "kind": entry.get("kind"), "tool": entry.get("tool"),
                "decision": "withdrawn", "decided_by": "system",
                "source": str(reason or "withdrawn")[:40],
                "workspace_id": entry.get("workspace_id"),
                "run_id": entry.get("run_id"),
                "parent_id": entry.get("parent_id"),
            })
            self._persist_locked()
            return True

    @staticmethod
    def _validate_decision(entry: dict, decision, answer) -> str:
        decision_value = str(decision or "").strip().lower()
        if decision_value not in DECISIONS:
            if (answer is not None and str(answer).strip()
                    and entry.get("kind") == "elicitation"):
                decision_value = "allow"
            else:
                raise BadRequestError("decision must be allow, deny or allow_thread")
        if entry.get("kind") == "elicitation" and answer is not None:
            value = str(answer).strip()
            options = [str(item) for item in entry.get("options") or []]
            if (value and not entry.get("allow_free_text") and options
                    and value not in options):
                raise BadRequestError("Choose one of the offered options")
        return decision_value

    def decide(self, request_id: str, decision: str, *, actor: str = "human",
               source: str = "ui", decided_by: str = "human",
               answer: str | None = None) -> dict:
        """Resolve one waiting request and record its audit entry."""
        identifier = str(request_id or "")
        with self._lock:
            self._cleanup_pending_locked()
            item = self._pending.get(identifier)
            if item is None:
                if str(decision or "").strip().lower() not in DECISIONS:
                    raise BadRequestError("decision must be allow, deny or allow_thread")
                raise NotFoundError("That approval request is no longer waiting")
            entry = item["entry"]
            decision_value = self._validate_decision(entry, decision, answer)
            self._pending.pop(identifier, None)
            # Unused links for this request are now dead; keep used ones so a
            # replay still reports "already used" rather than "not found".
            self._tokens = {
                digest: record for digest, record in self._tokens.items()
                if record.get("request_id") != identifier or record.get("used")
            }
            self._persist_locked()
        started = float(entry.get("created") or time.time())
        callback = item.get("resolve")
        error_text = ""
        result = None
        try:
            if callback is not None:
                result = _invoke_resolver(callback, decision_value, str(actor or ""),
                                          str(source or ""), answer)
        except Exception as failure:  # noqa: BLE001 - audit the failed resolution
            error_text = str(failure)[:300]
        record = self.record({
            "request_id": identifier, "kind": entry.get("kind"),
            "tool": entry.get("tool"), "decision": decision_value,
            "decided_by": decided_by if decided_by in DECIDED_BY else "human",
            "source": str(source or "ui")[:40], "actor": str(actor or "")[:120],
            "workspace_id": entry.get("workspace_id"), "run_id": entry.get("run_id"),
            "parent_id": entry.get("parent_id"),
            "reason": entry.get("reason"), "arguments": entry.get("arguments"),
            "duration_ms": round((time.time() - started) * 1000.0, 1),
        })
        return {"request_id": identifier, "decision": decision_value,
                "decided_by": record["decided_by"], "source": record["source"],
                "resolved": result if result is not None else True,
                "error": error_text}

    def batch_decide(self, request_ids, decision: str, *, actor: str = "human",
                     source: str = "ui") -> dict:
        if not isinstance(request_ids, (list, tuple)):
            raise BadRequestError("request_ids must be a list")
        results, failures = [], []
        for identifier in list(request_ids)[:64]:
            try:
                results.append(self.decide(str(identifier), decision, actor=actor,
                                           source=source))
            except (BadRequestError, NotFoundError, ConflictError) as failure:
                failures.append({"request_id": str(identifier), "error": str(failure)})
        return {"decided": results, "failed": failures, "count": len(results)}

    # -- audit ------------------------------------------------------------
    def record(self, entry: dict) -> dict:
        """Append one decision record (bounded, redacted, persisted)."""
        now = time.time()
        record = {
            "id": f"dec-{secrets.token_hex(5)}",
            "ts": float(entry.get("ts") or now),
            "request_id": str(entry.get("request_id") or "")[:80],
            "kind": str(entry.get("kind") or "permission")[:40],
            "tool": str(entry.get("tool") or "")[:120],
            "decision": str(entry.get("decision") or "")[:40],
            "decided_by": (str(entry.get("decided_by") or "human")
                           if str(entry.get("decided_by") or "human") in DECIDED_BY
                           else "human"),
            "source": str(entry.get("source") or "ui")[:40],
            "actor": str(entry.get("actor") or "")[:120],
            "workspace_id": str(entry.get("workspace_id") or "")[:64],
            "run_id": str(entry.get("run_id") or "")[:80],
            "parent_id": str(entry.get("parent_id") or "")[:120],
            "reason": str(entry.get("reason") or "")[:2_000],
            "arguments": entry.get("arguments") if isinstance(entry.get("arguments"), dict)
            else _preview(entry.get("arguments")),
            "duration_ms": float(entry.get("duration_ms") or 0.0),
        }
        with self._lock:
            self._append_audit_locked(record)
            self._persist_locked()
        return record

    def _append_audit_locked(self, record: dict) -> None:
        self._audit.append(record)
        limit = self._config()["audit_limit"]
        if len(self._audit) > limit:
            del self._audit[:len(self._audit) - limit]

    def history(self, *, limit: int = 100, workspace_id: str = "",
                tool: str = "", decided_by: str = "") -> dict:
        take = max(1, min(500, int(limit or 100)))
        with self._lock:
            rows = []
            for item in reversed(self._audit):
                if workspace_id and item.get("workspace_id") != workspace_id:
                    continue
                if tool and item.get("tool") != tool:
                    continue
                if decided_by and item.get("decided_by") != decided_by:
                    continue
                rows.append(dict(item))
                if len(rows) >= take:
                    break
            return {"decisions": rows, "count": len(rows), "total": len(self._audit)}

    # -- remote one-time tokens ------------------------------------------
    def issue_token(self, request_id: str, *, base_url: str = "",
                    expiry_seconds: int | None = None) -> dict:
        identifier = str(request_id or "")
        with self._lock:
            self._cleanup_pending_locked()
            if identifier not in self._pending:
                raise NotFoundError("That approval request is no longer waiting")
            config = self._config()
            lifetime = max(60, min(86_400, int(
                expiry_seconds or config["remote_expiry_seconds"])))
            token = f"apr-{secrets.token_urlsafe(24)}"
            digest = _hash_token(token)
            now = time.time()
            self._tokens[digest] = {
                "request_id": identifier, "created": now, "expires": now + lifetime,
                "used": False,
            }
            # Bound the token table; expire/used entries go first.
            if len(self._tokens) > MAX_TOKENS:
                now_value = time.time()
                ranked = sorted(self._tokens.items(), key=lambda item: (
                    0 if (item[1].get("used") is True
                          or float(item[1].get("expires") or 0.0) <= now_value) else 1,
                    float(item[1].get("expires") or 0.0)))
                for key, _value in ranked[:len(self._tokens) - MAX_TOKENS]:
                    self._tokens.pop(key, None)
            self._persist_locked()
        path = f"/api/approvals/remote/{token}"
        return {"token": token, "request_id": identifier,
                "expires": now + lifetime,
                "path": path,
                "url": (str(base_url).rstrip("/") + path) if base_url else path}

    def token_info(self, token: str) -> dict:
        digest = _hash_token(token)
        with self._lock:
            record = self._tokens.get(digest)
            if not record:
                raise NotFoundError("That approval link is invalid or was already used")
            if record.get("used"):
                raise ConflictError("That approval link was already used")
            if float(record.get("expires") or 0) <= time.time():
                raise NotFoundError("That approval link has expired")
            pending = self.get_pending(record["request_id"])
            if pending is None:
                raise NotFoundError("The approval request has already been decided")
            return {"request": pending, "expires": record.get("expires")}

    def consume_token(self, token: str, decision: str, *, actor: str = "remote",
                      source: str = "link", answer: str | None = None) -> dict:
        digest = _hash_token(token)
        with self._lock:
            record = self._tokens.get(digest)
            if not record:
                raise NotFoundError("That approval link is invalid or was already used")
            if record.get("used"):
                raise ConflictError("That approval link was already used")
            if float(record.get("expires") or 0.0) <= time.time():
                raise NotFoundError("That approval link has expired")
            request_id = str(record.get("request_id"))
            self._cleanup_pending_locked()
            item = self._pending.get(request_id)
            if item is None:
                raise NotFoundError("The approval request has already been decided")
            decision_value = self._validate_decision(item["entry"], decision, answer)
            record["used"] = True
            self._persist_locked()
            # Keep the lock across both steps so a sibling link cannot race the
            # pending check and burn its token without resolving anything.
            return self.decide(request_id, decision_value, actor=actor, source=source,
                               decided_by="human", answer=answer)

    def revoke_tokens(self, request_id: str) -> int:
        removed = 0
        with self._lock:
            for digest in [key for key, value in self._tokens.items()
                           if value.get("request_id") == request_id]:
                self._tokens.pop(digest, None)
                removed += 1
            if removed:
                self._persist_locked()
        return removed

    def close(self) -> None:
        # Pending callbacks belong to live runs; just flush the audit state.
        with self._lock:
            self._persist_locked()


__all__ = ["ApprovalRegistry"]
