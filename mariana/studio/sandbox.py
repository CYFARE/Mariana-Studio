"""Server-wide sandbox policy shared by IDE and Chat ability execution.

``execute_ability`` accepts explicit environment and network-host policies.  The
Studio settings own those values (``sandbox.env_allow``, ``network_allow`` and
``network_deny``); every agent surface reads them here so an ability runs with
the same policy whether the IDE, Chat Solo, a swarm member or a custom tool
invoked it.  Request/model input can never widen the policy.
"""

from __future__ import annotations

from ..agents.permissions import normalize_policy


def _string_list(value, limit: int = 128) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    result = []
    for item in value[:limit]:
        text = str(item or "").strip()
        if text and text not in result:
            result.append(text[:200])
    return result


def sandbox_policy(settings) -> dict:
    """Return the effective env/network allow-lists for ability execution."""
    try:
        value = settings().get("sandbox") if callable(settings) else None
    except Exception:  # noqa: BLE001 - a settings failure keeps safe defaults
        value = None
    section = value if isinstance(value, dict) else {}
    try:
        memory_mb = max(0, min(1_048_576, int(section.get("memory_mb") or 0)))
    except (TypeError, ValueError):
        memory_mb = 0
    try:
        cpu_seconds = max(0, min(86_400, int(section.get("cpu_seconds") or 0)))
    except (TypeError, ValueError):
        cpu_seconds = 0
    return {
        "mode": str(section.get("mode") or "off")[:20],
        "env_allow": _string_list(section.get("env_allow")),
        "network_allow": _string_list(section.get("network_allow")),
        "network_deny": _string_list(section.get("network_deny")),
        "memory_mb": memory_mb,
        "cpu_seconds": cpu_seconds,
    }


def permission_policy(settings) -> dict:
    """The normalized server tool permission policy."""
    try:
        value = settings().get("tool_permissions") if callable(settings) else None
    except Exception:  # noqa: BLE001
        value = None
    return normalize_policy(value if isinstance(value, dict) else None)


__all__ = ["permission_policy", "sandbox_policy"]
