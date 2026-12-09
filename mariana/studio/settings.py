"""Studio settings: a small validated JSON document in the workspace."""

from __future__ import annotations

import copy
import re
import threading
from pathlib import Path

from ..agents.permissions import MODES as PERMISSION_MODES
from ..workspace import read_json, settings_path, write_json
from .errors import BadRequestError

DEFAULTS = {
    "model_dirs": [],            # extra folders scanned for models
    "discover_local": True,      # look for Ollama, llama.cpp, LM Studio, the HF cache…
    "gguf_runtime": "auto",      # auto | llama-server | llama-cpp-python
    "llama_server_path": "",     # explicit path to a llama-server binary
    "llama_gpu_layers": "auto",  # auto, or the number of layers to offload
    "ollama_url": "",            # empty = OLLAMA_HOST or http://127.0.0.1:11434
    "idle_unload_minutes": 10,   # stop the managed llama.cpp server when idle (0 = never)
    "auto_install_dependencies": True,  # install missing optional requirement groups on startup
    "check_for_updates": True,   # compare VERSION.txt with the latest GitHub release on startup
    "allow_os_access": False,    # let shell.exec run and HTTP reach private addresses
    "tool_permissions": {"default": "allow", "tools": {}},
    "agent_profiles": {},
    "compaction_percent": 80,
    "use_global_instructions": True,
}
GGUF_RUNTIMES = ("auto", "llama-server", "llama-cpp-python")
PROFILE_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
PROFILE_KEYS = frozenset({"description", "tools", "model", "effort", "fast",
                          "permission_default"})
EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
MAX_PERMISSION_RULES = 100


def _permission_rule(value, field: str) -> dict:
    if isinstance(value, str):
        value = {"pattern": value}
    if not isinstance(value, dict):
        raise BadRequestError(f"{field} rules must be strings or objects with a pattern")
    pattern = str(value.get("pattern") or "")
    if not pattern:
        raise BadRequestError(f"{field} rules need a non-empty pattern")
    if len(pattern) > 500:
        raise BadRequestError(f"{field} patterns are limited to 500 characters")
    try:
        re.compile(pattern)
    except re.error as error:
        raise BadRequestError(
            f"{field} pattern {pattern!r} is not a valid regular expression: {error}") from None
    return {"pattern": pattern, "case_sensitive": bool(value.get("case_sensitive"))}


def _clean_permissions(value) -> dict:
    """A bounded tool policy; malformed or unsafe patterns are rejected here."""
    if not isinstance(value, dict):
        raise BadRequestError("tool_permissions must be an object")
    default = str(value.get("default") or "allow").strip().lower()
    if default not in PERMISSION_MODES:
        raise BadRequestError("tool_permissions.default must be allow, confirm or deny")
    raw_tools = value.get("tools") or {}
    if not isinstance(raw_tools, dict):
        raise BadRequestError("tool_permissions.tools must be an object")
    if len(raw_tools) > 100:
        raise BadRequestError("tool_permissions.tools holds at most 100 entries")
    tools: dict[str, dict] = {}
    for name, raw in raw_tools.items():
        tool = str(name or "").strip()
        if not tool or len(tool) > 100:
            raise BadRequestError("Each tool_permissions key must be a tool id")
        if isinstance(raw, str):
            raw = {"default": raw}
        if not isinstance(raw, dict):
            raise BadRequestError(f"tool_permissions.tools.{tool} must be an object")
        unknown = set(raw) - {"default", "always_allow", "always_confirm", "always_deny"}
        if unknown:
            raise BadRequestError(
                f"tool_permissions.tools.{tool} has unknown keys: "
                + ", ".join(sorted(str(key) for key in unknown)))
        policy = {}
        if "default" in raw:
            decision = str(raw.get("default") or "").strip().lower()
            if decision not in PERMISSION_MODES:
                raise BadRequestError(
                    f"tool_permissions.tools.{tool}.default must be allow, confirm or deny")
            policy["default"] = decision
        for key in ("always_allow", "always_confirm", "always_deny"):
            rules = raw.get(key)
            if rules in (None, ""):
                continue
            if not isinstance(rules, list):
                raise BadRequestError(
                    f"tool_permissions.tools.{tool}.{key} must be a list")
            if len(rules) > 50:
                raise BadRequestError(
                    f"tool_permissions.tools.{tool}.{key} holds at most 50 rules")
            policy[key] = [_permission_rule(rule, f"{tool}.{key}") for rule in rules]
        tools[tool] = policy
    return {"default": default, "tools": tools}


def _clean_profiles(value) -> dict:
    """Named per-session tool/model profiles, bounded and snake_case."""
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise BadRequestError("agent_profiles must be an object of named profiles")
    if len(value) > 50:
        raise BadRequestError("agent_profiles holds at most 50 profiles")
    profiles: dict[str, dict] = {}
    for name, raw in value.items():
        profile_id = str(name or "").strip().lower()
        if not PROFILE_NAME.fullmatch(profile_id):
            raise BadRequestError(
                "Profile names use lowercase letters, digits and dashes, up to 40 characters")
        if not isinstance(raw, dict):
            raise BadRequestError(f"Profile {profile_id!r} must be an object")
        unknown = set(raw) - PROFILE_KEYS
        if unknown:
            raise BadRequestError(
                f"Profile {profile_id!r} has unknown keys: {', '.join(sorted(unknown))}")
        profile: dict = {}
        if "description" in raw:
            profile["description"] = str(raw.get("description") or "")[:300]
        if "tools" in raw:
            tools = raw.get("tools")
            if not isinstance(tools, list):
                raise BadRequestError(f"Profile {profile_id!r} tools must be a list")
            cleaned = []
            for item in tools[:100]:
                tool = str(item or "").strip()
                if not tool or len(tool) > 100:
                    raise BadRequestError(f"Profile {profile_id!r} has an invalid tool id")
                if tool not in cleaned:
                    cleaned.append(tool)
            profile["tools"] = cleaned
        if "model" in raw:
            profile["model"] = str(raw.get("model") or "")[:2000]
        if "effort" in raw:
            effort = str(raw.get("effort") or "").strip().lower()
            if effort and effort not in EFFORTS:
                raise BadRequestError(
                    f"Profile {profile_id!r} effort must be low, medium, high, xhigh or max")
            profile["effort"] = effort
        if "fast" in raw:
            profile["fast"] = bool(raw.get("fast"))
        if "permission_default" in raw:
            decision = str(raw.get("permission_default") or "").strip().lower()
            if decision not in PERMISSION_MODES:
                raise BadRequestError(
                    f"Profile {profile_id!r} permission_default must be allow, confirm or deny")
            profile["permission_default"] = decision
        profiles[profile_id] = profile
    return profiles


def _clean(patch: dict) -> dict:
    clean = {}
    for key, value in patch.items():
        if key not in DEFAULTS:
            raise BadRequestError(f"Unknown setting: {key}")
        if key == "model_dirs":
            if not isinstance(value, list):
                raise BadRequestError("model_dirs must be a list of folders")
            folders = []
            for item in value[:32]:
                folder = Path(str(item)).expanduser()
                if not folder.is_dir():
                    raise BadRequestError(f"Model folder does not exist: {item}")
                resolved = str(folder.resolve())
                if resolved not in folders:
                    folders.append(resolved)
            clean[key] = folders
        elif key == "discover_local":
            clean[key] = bool(value)
        elif key == "gguf_runtime":
            if value not in GGUF_RUNTIMES:
                raise BadRequestError("gguf_runtime must be auto, llama-server, or llama-cpp-python")
            clean[key] = value
        elif key == "llama_server_path":
            text = str(value or "").strip()
            if text and not Path(text).expanduser().is_file():
                raise BadRequestError("llama_server_path does not point to a file")
            clean[key] = text
        elif key == "llama_gpu_layers":
            if value in (None, "", "auto"):
                clean[key] = "auto"
            else:
                try:
                    layers = int(value)
                except (TypeError, ValueError):
                    raise BadRequestError("llama_gpu_layers must be auto or a number") from None
                if not -1 <= layers <= 1000:
                    raise BadRequestError("llama_gpu_layers must be between -1 and 1000")
                clean[key] = layers
        elif key == "ollama_url":
            text = str(value or "").strip().rstrip("/")
            if text and not text.startswith(("http://", "https://")):
                raise BadRequestError("ollama_url must start with http:// or https://")
            clean[key] = text
        elif key == "idle_unload_minutes":
            try:
                minutes = float(value)
            except (TypeError, ValueError):
                raise BadRequestError("idle_unload_minutes must be a number") from None
            if not 0 <= minutes <= 1440:
                raise BadRequestError("idle_unload_minutes must be between 0 and 1440")
            clean[key] = minutes
        elif key == "auto_install_dependencies":
            clean[key] = bool(value)
        elif key == "check_for_updates":
            clean[key] = bool(value)
        elif key == "allow_os_access":
            clean[key] = bool(value)
        elif key == "tool_permissions":
            clean[key] = _clean_permissions(value)
        elif key == "agent_profiles":
            clean[key] = _clean_profiles(value)
        elif key == "compaction_percent":
            try:
                percent = int(value)
            except (TypeError, ValueError):
                raise BadRequestError("compaction_percent must be a number") from None
            if not 50 <= percent <= 95:
                raise BadRequestError("compaction_percent must be between 50 and 95")
            clean[key] = percent
        elif key == "use_global_instructions":
            clean[key] = bool(value)
    return clean


class SettingsStore:
    """Thread-safe access to ``agent-workspace/settings.json``."""

    def __init__(self, root: Path):
        self.path = settings_path(root)
        self._lock = threading.Lock()
        self._value: dict | None = None

    def get(self) -> dict:
        with self._lock:
            if self._value is None:
                stored = read_json(self.path, {})
                value = copy.deepcopy(DEFAULTS)
                if isinstance(stored, dict):
                    value.update({key: stored[key] for key in DEFAULTS if key in stored})
                self._value = value
            return dict(self._value)

    def update(self, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise BadRequestError("Settings must be a JSON object")
        clean = _clean(patch)
        current = self.get()
        current.update(clean)
        with self._lock:
            write_json(self.path, current)
            self._value = current
            return dict(current)
