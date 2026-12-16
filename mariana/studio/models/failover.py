"""Provider failover chains and a persistent circuit breaker.

When the selected model cannot serve a request (quota/credit exhausted, a
revoked key, a rate limit, an unavailable model or a transport outage), the
gateway walks an ordered chain of fallback models instead of failing the whole
run.  Each model has a small circuit-breaker state stored under
``agent-workspace/model-health.json``: deterministic failures trip immediately
and transient failures after ``soft_trip`` consecutive errors, with a
1m/5m/30m cooling-off ladder (or an operator override).  A successful call
resets the failure streak, so clean operation costs no disk writes at all.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

from ...agents.envguard import redact_text
from ...workspace import ensure_workspace, read_json, write_json
from ..errors import BadRequestError, UpstreamError, UnavailableError

DEFAULT_SOFT_TRIP = 3
BACKOFF = (60.0, 300.0, 1800.0)
MAX_CHAIN = 8
_QUOTA = re.compile(
    r"insufficient[_ -]?quota|quota[_ -]?(?:exceeded|exhausted)|exceeded your current quota|"
    r"billing[_ -]?(?:hard[_ -]?limit|not[_ -]?active)|credit balance|insufficient credit|"
    r"insufficient balance|balance is too low|payment required|status 402|out of credit|"
    r"credit used up|resource[_ -]?exhausted", re.IGNORECASE)
_AUTH = re.compile(
    r"invalid[_ -]?(?:api[_ -]?)?key|incorrect api key|authentication|unauthorized|"
    r"permission denied|forbidden|revoked|invalid x-api-key|\b401\b|\b403\b", re.IGNORECASE)
_MODEL_UNAVAILABLE = re.compile(
    r"model not found|does not exist|not available|cannot run chat|no chat model|"
    r"unsupported model|model .* not found|is not installed|unavailable", re.IGNORECASE)
_TRANSIENT = re.compile(
    r"rate[_ -]?limit|too many requests|overloaded|temporarily|try again|"
    r"timed out|timeout|connection|network|broken pipe|connection reset|"
    r"service unavailable|bad gateway|gateway timeout|\b(?:408|429|500|502|503|504)\b",
    re.IGNORECASE)
_INVALID_REQUEST = re.compile(
    r"context length|too many tokens|maximum context|invalid parameter|missing required|"
    r"messages must|temperature must|max_tokens|does not support tools|invalid request|"
    r"malformed", re.IGNORECASE)


def _status_of(error) -> int:
    for candidate in (getattr(error, "status", None),
                      getattr(error, "status_code", None),
                      (getattr(error, "detail", {}) or {}).get("status")
                      if isinstance(getattr(error, "detail", None), dict) else None):
        try:
            value = int(candidate)
            if value:
                return value
        except (TypeError, ValueError):
            continue
    return 0


def classify_failure(error) -> str:
    """Return ``deterministic``, ``transient`` or ``invalid`` for a failure."""
    text = str(error or "")
    status = _status_of(error)
    if _INVALID_REQUEST.search(text) and status in {0, 400, 422}:
        return "invalid"
    if _QUOTA.search(text) or status in {401, 402, 403} or _AUTH.search(text):
        return "deterministic"
    # Explicit transient signals (rate limits, 5xx/503, timeouts, transport errors)
    # win over the broader word "unavailable" in the model-unavailable rule.
    if status in {408, 429, 500, 502, 503, 504} or _TRANSIENT.search(text):
        return "transient"
    if _MODEL_UNAVAILABLE.search(text) or status == 404:
        return "deterministic"
    if isinstance(error, (TimeoutError, ConnectionError, OSError,
                          UpstreamError, UnavailableError)):
        return "transient"
    if isinstance(error, BadRequestError):
        return "invalid"
    return "transient"


def error_message(error, limit: int = 300) -> str:
    text = str(error) or type(error).__name__
    return redact_text(text, limit=limit)


class FailoverRegistry:
    """Ordered model chains plus persisted per-model circuit-breaker state."""

    def __init__(self, root: Path, settings=None, clock=time.time):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.path = self.workspace / "model-health.json"
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._clock = clock
        self._lock = threading.RLock()
        self._states: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        stored = read_json(self.path, {})
        raw = stored.get("models") if isinstance(stored, dict) else stored
        states: dict[str, dict] = {}
        if isinstance(raw, dict):
            for model_id, item in list(raw.items())[:500]:
                if not isinstance(item, dict):
                    continue
                states[str(model_id)[:200]] = self._clean_state(item)
        return states

    @staticmethod
    def _clean_state(value: dict) -> dict:
        def number(key, default=0.0):
            try:
                return float(value.get(key) or default)
            except (TypeError, ValueError):
                return default
        return {
            "fails": max(0, int(number("fails", 0))),
            "trips": max(0, int(number("trips", 0))),
            "open_until": max(0.0, number("open_until", 0.0)),
            "last_error": str(value.get("last_error") or "")[:300],
            "last_at": max(0.0, number("last_at", 0.0)),
            "last_success": max(0.0, number("last_success", 0.0)),
            "total_failures": max(0, int(number("total_failures", 0))),
        }

    def _save_locked(self) -> None:
        try:
            write_json(self.path, {"version": 1, "updated": self._clock(),
                                   "models": self._states}, mode=0o600)
        except OSError:
            pass

    def config(self) -> dict:
        try:
            value = self._settings().get("model_failover")
        except Exception:  # noqa: BLE001
            value = None
        value = value if isinstance(value, dict) else {}
        try:
            soft_trip = max(0, min(100, int(value.get("soft_trip", DEFAULT_SOFT_TRIP))))
        except (TypeError, ValueError):
            soft_trip = DEFAULT_SOFT_TRIP
        try:
            cooldown = max(0, min(86_400, int(value.get("cooldown_seconds") or 0)))
        except (TypeError, ValueError):
            cooldown = 0
        return {
            "enabled": value.get("enabled", True) is not False,
            "models": [str(item) for item in value.get("models") or []
                       if str(item).strip()][:16],
            "soft_trip": soft_trip,
            "cooldown_seconds": cooldown,
        }

    def state(self, model_id: str) -> dict:
        with self._lock:
            state = self._states.get(str(model_id))
            return dict(state) if state else {
                "fails": 0, "trips": 0, "open_until": 0.0, "last_error": "",
                "last_at": 0.0, "last_success": 0.0, "total_failures": 0,
            }

    def available(self, model_id: str, now: float | None = None) -> bool:
        with self._lock:
            state = self._states.get(str(model_id))
            if not state:
                return True
            moment = self._clock() if now is None else float(now)
            return moment >= float(state.get("open_until") or 0.0)

    def chain(self, requested: str, fallbacks=None) -> list[str]:
        """Requested model first, then explicit/profile/settings fallbacks."""
        requested = str(requested or "").strip()
        config = self.config()
        if not requested:
            return []
        if not config["enabled"]:
            return [requested]
        ordered = [requested]
        for pool in (fallbacks if isinstance(fallbacks, (list, tuple)) else [],
                     config["models"]):
            for item in pool:
                name = str(item or "").strip()[:200]
                if name and name not in ordered:
                    ordered.append(name)
                if len(ordered) >= MAX_CHAIN:
                    return ordered
        return ordered

    def mark_success(self, model_id: str) -> None:
        identifier = str(model_id or "")
        with self._lock:
            state = self._states.get(identifier)
            if not state:
                return
            if state["fails"] or state["open_until"]:
                state["fails"] = 0
                state["open_until"] = 0.0
                state["last_success"] = self._clock()
                self._save_locked()

    def mark_failure(self, model_id: str, error) -> dict:
        identifier = str(model_id or "")
        if not identifier:
            return {}
        kind = classify_failure(error)
        config = self.config()
        moment = self._clock()
        with self._lock:
            state = self._states.setdefault(identifier, {
                "fails": 0, "trips": 0, "open_until": 0.0, "last_error": "",
                "last_at": 0.0, "last_success": 0.0, "total_failures": 0,
            })
            state["fails"] += 1
            state["total_failures"] += 1
            state["last_error"] = error_message(error)
            state["last_at"] = moment
            if kind == "deterministic" or state["fails"] >= max(1, config["soft_trip"]):
                state["trips"] += 1
                if config["cooldown_seconds"]:
                    cooldown = float(config["cooldown_seconds"])
                else:
                    index = min(len(BACKOFF) - 1, state["trips"] - 1)
                    cooldown = BACKOFF[max(0, index)]
                state["open_until"] = moment + cooldown
            self._save_locked()
            return dict(state)

    def close(self) -> None:
        """Persist the last health state; the registry owns no threads."""
        with self._lock:
            self._save_locked()

    def reset(self, model_id: str | None = None) -> None:
        with self._lock:
            if model_id:
                self._states.pop(str(model_id), None)
            else:
                self._states.clear()
            self._save_locked()

    def health(self) -> dict:
        now = self._clock()
        with self._lock:
            models = []
            for model_id, state in sorted(self._states.items()):
                open_for = max(0.0, float(state.get("open_until") or 0.0) - now)
                models.append({"model": model_id, "open": open_for > 0,
                               "open_for_seconds": round(open_for, 1),
                               **state})
            return {"settings": self.config(), "models": models,
                    "path": self.path.relative_to(self.root).as_posix()}


__all__ = ["FailoverRegistry", "classify_failure", "error_message"]
