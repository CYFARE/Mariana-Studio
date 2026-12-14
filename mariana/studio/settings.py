"""Studio settings: a small validated JSON document in the workspace."""

from __future__ import annotations

import copy
import re
import threading
from pathlib import Path

from ..agents.permissions import MODES as PERMISSION_MODES
from ..workspace import read_json, settings_path, write_json
from .errors import BadRequestError
from .team import TEAM_TRANSPORT_IDS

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
    "update_check_hours": 6.0,   # automatic update-check interval (1–168 hours)
    "allow_os_access": False,    # let shell.exec run and HTTP reach private addresses
    "tool_permissions": {"default": "allow", "tools": {}},
    "agent_profiles": {},
    "compaction_percent": 80,
    "use_global_instructions": True,
    # Everything below backs the unified Settings workspace.  Keeping the keys
    # here (rather than in several stores) gives one validated document and one
    # place to add a feature.
    "appearance": {
        "theme": "system", "accent": "", "density": "comfortable",
        "font_scale": 100, "reduce_motion": False,
    },
    "workbench": {
        "terminal_shell": "", "terminal_font_size": 13, "browser_home": "",
        "assistant_model": "", "assistant_instructions": "",
        "keep_terminals": True,
    },
    "mcp_servers": [],
    "acp_agents": [],
    "team": {
        "enabled": False, "display_name": "", "stun_urls": [],
        "turn_url": "", "turn_username": "", "turn_credential": "",
        "default_transport": "auto", "enabled_transports": [],
        "max_rooms": 8, "max_members": 16,
    },
    # Sessions do not expire; the lock screen is the deliberate alternative.
    "access_control": {"enabled": False},
}
GGUF_RUNTIMES = ("auto", "llama-server", "llama-cpp-python")
THEMES = ("system", "light", "dark", "paper", "forest", "rose", "midnight")
DENSITIES = ("comfortable", "compact")
COMMAND_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
MAX_COMMANDS = 20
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


def _bounded_text(value, field: str, limit: int, *, required: bool = False) -> str:
    text = str(value or "").strip()
    if required and not text:
        raise BadRequestError(f"{field} is required")
    if len(text) > limit:
        raise BadRequestError(f"{field} is limited to {limit} characters")
    return text


def _bounded_int(value, field: str, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise BadRequestError(f"{field} must be a number") from None
    if not low <= number <= high:
        raise BadRequestError(f"{field} must be between {low} and {high}")
    return number


def _url(value, field: str) -> str:
    text = _bounded_text(value, field, 2048)
    if text and not text.startswith(("http://", "https://")):
        raise BadRequestError(f"{field} must start with http:// or https://")
    return text


def _string_list(value, field: str, limit: int = 32, item_limit: int = 1000) -> list[str]:
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise BadRequestError(f"{field} must be a list")
    items = []
    for item in value[:limit]:
        text = _bounded_text(item, field, item_limit)
        if text and text not in items:
            items.append(text)
    return items


def _clean_appearance(value) -> dict:
    if not isinstance(value, dict):
        raise BadRequestError("appearance must be an object")
    unknown = set(value) - set(DEFAULTS["appearance"])
    if unknown:
        raise BadRequestError(
            "appearance has unknown keys: " + ", ".join(sorted(unknown)))
    clean = dict(DEFAULTS["appearance"])
    if "theme" in value:
        theme = str(value.get("theme") or "system").strip().lower()
        if theme not in THEMES:
            raise BadRequestError("appearance.theme must be one of: " + ", ".join(THEMES))
        clean["theme"] = theme
    if "accent" in value:
        accent = str(value.get("accent") or "").strip().lower()
        if accent and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", accent):
            raise BadRequestError("appearance.accent uses lowercase letters, digits and dashes")
        clean["accent"] = accent
    if "density" in value:
        density = str(value.get("density") or "comfortable").strip().lower()
        if density not in DENSITIES:
            raise BadRequestError("appearance.density must be comfortable or compact")
        clean["density"] = density
    if "font_scale" in value:
        clean["font_scale"] = _bounded_int(value.get("font_scale"), "appearance.font_scale", 80, 160)
    if "reduce_motion" in value:
        clean["reduce_motion"] = bool(value.get("reduce_motion"))
    return clean


def _clean_workbench(value) -> dict:
    if not isinstance(value, dict):
        raise BadRequestError("workbench must be an object")
    unknown = set(value) - set(DEFAULTS["workbench"])
    if unknown:
        raise BadRequestError(
            "workbench has unknown keys: " + ", ".join(sorted(unknown)))
    clean = dict(DEFAULTS["workbench"])
    if "terminal_shell" in value:
        clean["terminal_shell"] = _bounded_text(value.get("terminal_shell"), "workbench.terminal_shell", 500)
    if "terminal_font_size" in value:
        clean["terminal_font_size"] = _bounded_int(
            value.get("terminal_font_size"), "workbench.terminal_font_size", 10, 28)
    if "browser_home" in value:
        clean["browser_home"] = _url(value.get("browser_home"), "workbench.browser_home")
    if "assistant_model" in value:
        clean["assistant_model"] = _bounded_text(
            value.get("assistant_model"), "workbench.assistant_model", 200)
    if "assistant_instructions" in value:
        clean["assistant_instructions"] = _bounded_text(
            value.get("assistant_instructions"), "workbench.assistant_instructions", 4000)
    if "keep_terminals" in value:
        clean["keep_terminals"] = bool(value.get("keep_terminals"))
    return clean


def _clean_commands(value, field: str) -> list[dict]:
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise BadRequestError(f"{field} must be a list")
    if len(value) > MAX_COMMANDS:
        raise BadRequestError(f"{field} holds at most {MAX_COMMANDS} entries")
    entries: list[dict] = []
    used: set[str] = set()
    for raw in value:
        if not isinstance(raw, dict):
            raise BadRequestError(f"Each {field} entry must be an object")
        unknown = set(raw) - {"id", "name", "command", "args", "env", "cwd", "enabled",
                              "auto_approve"}
        if unknown:
            raise BadRequestError(
                f"{field} entry has unknown keys: " + ", ".join(sorted(str(key) for key in unknown)))
        entry_id = str(raw.get("id") or "").strip().lower()
        if not COMMAND_ID.fullmatch(entry_id):
            raise BadRequestError(
                f"{field} ids use lowercase letters, digits and dashes, up to 40 characters")
        if entry_id in used:
            raise BadRequestError(f"{field} ids must be unique: {entry_id}")
        used.add(entry_id)
        env_raw = raw.get("env") or {}
        if not isinstance(env_raw, dict) or len(env_raw) > 50:
            raise BadRequestError(f"{field}.{entry_id}.env must be an object of at most 50 values")
        env = {}
        for key, item in env_raw.items():
            name = str(key or "").strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,99}", name):
                raise BadRequestError(f"{field}.{entry_id}.env has an invalid variable name")
            env[name] = _bounded_text(item, f"{field}.{entry_id}.env.{name}", 4000)
        entries.append({
            "id": entry_id,
            "name": _bounded_text(raw.get("name") or entry_id, f"{field}.name", 120),
            "command": _bounded_text(raw.get("command"), f"{field}.command", 500, required=True),
            "args": _string_list(raw.get("args"), f"{field}.args", 32, 1000),
            "env": env,
            "cwd": _bounded_text(raw.get("cwd"), f"{field}.cwd", 1000),
            "enabled": bool(raw.get("enabled", True)),
            "auto_approve": bool(raw.get("auto_approve")),
        })
    return entries


def _clean_team(value) -> dict:
    if not isinstance(value, dict):
        raise BadRequestError("team must be an object")
    unknown = set(value) - set(DEFAULTS["team"])
    if unknown:
        raise BadRequestError(
            "team has unknown keys: " + ", ".join(sorted(unknown)))
    clean = dict(DEFAULTS["team"])
    if "enabled" in value:
        clean["enabled"] = bool(value.get("enabled"))
    if "display_name" in value:
        clean["display_name"] = _bounded_text(value.get("display_name"), "team.display_name", 80)
    if "stun_urls" in value:
        urls = _string_list(value.get("stun_urls"), "team.stun_urls", 8, 300)
        for url in urls:
            if not re.fullmatch(r"stuns?:[A-Za-z0-9.:\[\]-]+", url):
                raise BadRequestError("team.stun_urls entries must be stun: or stuns: URLs")
        clean["stun_urls"] = urls
    if "turn_url" in value:
        url = _bounded_text(value.get("turn_url"), "team.turn_url", 300)
        if url and not re.fullmatch(r"turns?:[A-Za-z0-9.:\[\]-]+", url):
            raise BadRequestError("team.turn_url must be a turn: or turns: URL")
        clean["turn_url"] = url
    if "turn_username" in value:
        clean["turn_username"] = _bounded_text(value.get("turn_username"), "team.turn_username", 200)
    if "turn_credential" in value:
        clean["turn_credential"] = _bounded_text(
            value.get("turn_credential"), "team.turn_credential", 1000)
    if "default_transport" in value:
        transport = _bounded_text(
            value.get("default_transport"), "team.default_transport", 40).lower() or "auto"
        if transport not in TEAM_TRANSPORT_IDS:
            raise BadRequestError(
                "team.default_transport must be one of: " + ", ".join(TEAM_TRANSPORT_IDS))
        clean["default_transport"] = transport
    if "enabled_transports" in value:
        methods = [item.lower() for item in _string_list(
            value.get("enabled_transports"), "team.enabled_transports",
            len(TEAM_TRANSPORT_IDS), 40)]
        unknown = [item for item in methods if item not in TEAM_TRANSPORT_IDS]
        if unknown:
            raise BadRequestError(
                "team.enabled_transports has unknown methods: " + ", ".join(unknown))
        clean["enabled_transports"] = methods
    if "max_rooms" in value:
        clean["max_rooms"] = _bounded_int(value.get("max_rooms"), "team.max_rooms", 1, 64)
    if "max_members" in value:
        clean["max_members"] = _bounded_int(value.get("max_members"), "team.max_members", 2, 64)
    return clean


def _clean_access_control(value) -> dict:
    if not isinstance(value, dict):
        raise BadRequestError("access_control must be an object")
    # ``session_minutes`` is accepted from older settings files but deliberately
    # ignored: sessions no longer expire.  Dropping it keeps the document clean.
    unknown = set(value) - set(DEFAULTS["access_control"]) - {"session_minutes"}
    if unknown:
        raise BadRequestError(
            "access_control has unknown keys: " + ", ".join(sorted(unknown)))
    clean = dict(DEFAULTS["access_control"])
    if "enabled" in value:
        clean["enabled"] = bool(value.get("enabled"))
    return clean


def redact(settings: dict) -> dict:
    """A settings copy safe to return to the browser: secrets become presence flags."""
    value = copy.deepcopy(settings)
    team = value.get("team")
    if isinstance(team, dict):
        credential = team.pop("turn_credential", "")
        team["has_turn_credential"] = bool(credential)
    for key in ("mcp_servers", "acp_agents"):
        entries = value.get(key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict):
                env = entry.pop("env", {})
                entry["has_env"] = bool(env)
    return value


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
        elif key == "update_check_hours":
            try:
                hours = float(value)
            except (TypeError, ValueError):
                raise BadRequestError("update_check_hours must be a number") from None
            if not 1 <= hours <= 168:
                raise BadRequestError("update_check_hours must be between 1 and 168")
            clean[key] = hours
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
        elif key == "appearance":
            clean[key] = _clean_appearance(value)
        elif key == "workbench":
            clean[key] = _clean_workbench(value)
        elif key == "mcp_servers":
            clean[key] = _clean_commands(value, "mcp_servers")
        elif key == "acp_agents":
            clean[key] = _clean_commands(value, "acp_agents")
        elif key == "team":
            clean[key] = _clean_team(value)
        elif key == "access_control":
            clean[key] = _clean_access_control(value)
    return clean


class SettingsStore:
    """Thread-safe access to ``agent-workspace/settings.json``."""

    def __init__(self, root: Path):
        self.path = settings_path(root)
        self._lock = threading.Lock()
        # Serializes a whole read-validate-merge-write update; ``_lock`` only
        # guards the in-memory cache for the duration of a read or a commit.
        self._transaction = threading.Lock()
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
        with self._transaction:
            current = self.get()
            # Nested sections are partial updates too: sending only one appearance
            # control must not reset the others to their defaults.  Keys that are no
            # longer part of the schema are dropped here, so an older settings file
            # migrates on its first save instead of failing validation.
            patch = dict(patch)
            for key in ("appearance", "workbench", "team", "access_control"):
                if isinstance(patch.get(key), dict) and isinstance(current.get(key), dict):
                    base = {name: current[key][name] for name in DEFAULTS[key]
                            if name in current[key]}
                    patch[key] = {**base, **patch[key]}
            # Command entries are matched by id so an edit that omits the write-only
            # environment map does not erase stored credentials.
            for key in ("mcp_servers", "acp_agents"):
                if not isinstance(patch.get(key), list):
                    continue
                previous = {str(item.get("id")): item for item in current.get(key) or []
                            if isinstance(item, dict)}
                merged = []
                for entry in patch[key]:
                    if isinstance(entry, dict):
                        old = previous.get(str(entry.get("id") or "").lower())
                        if old is not None:
                            env = old.get("env") if isinstance(old.get("env"), dict) else {}
                            if isinstance(entry.get("env"), dict):
                                env = {**env, **entry["env"]}
                            entry = {**old, **entry, "env": env}
                        entry.pop("has_env", None)
                    merged.append(entry)
                patch[key] = merged
            if (isinstance(patch.get("team"), dict) and not patch["team"].get("turn_credential")
                    and isinstance(current.get("team"), dict)):
                # TURN credentials are write-only: an omitted or blank value keeps the
                # stored secret instead of erasing it on every unrelated save.
                patch = dict(patch)
                merged = {**patch["team"]}
                merged["turn_credential"] = current["team"].get("turn_credential", "")
                patch["team"] = merged
            clean = _clean(patch)
            current.update(clean)
            with self._lock:
                # Settings carry write-only secrets (TURN credentials and command
                # environments), so the document is private to its owner.
                write_json(self.path, current, mode=0o600)
                self._value = current
                return dict(current)
