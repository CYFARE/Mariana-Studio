"""Studio settings: a small validated JSON document in the workspace."""

from __future__ import annotations

import copy
import re
import threading
from pathlib import Path

from ..agents.envguard import is_secret_name
from ..agents.permissions import MODES as PERMISSION_MODES
from ..agents.permissions import argv_rule_problem
from ..workspace import read_json, settings_path, write_json
from .errors import BadRequestError
from .team import TEAM_TRANSPORT_IDS
from .vault import SecretVault, VaultError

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
    "tool_rag": {"enabled": True, "top_k": 12, "min_catalog": 20},
    "approvals": {
        "judge_enabled": False, "judge_model": "", "turbo": False,
        "remote_expiry_seconds": 1800, "pending_timeout_seconds": 300,
        "audit_limit": 500, "chat_approvals": True,
    },
    "model_failover": {
        "enabled": True, "models": [], "soft_trip": 3, "cooldown_seconds": 0,
    },
    "notifications": {
        "enabled": False, "channels": [], "send_excerpts": False,
        "link_back_url": "",
        "telegram_bridge": {
            "enabled": False, "token": "", "allowed_chats": [],
            "allowed_users": [], "poll_seconds": 3,
        },
    },
    "traffic": {
        "enabled": True, "capture_browser": True, "capture_http": True,
        "max_exchanges": 5000, "max_body_bytes": 131072, "max_age_days": 14,
    },
    "side_questions": {
        "enabled": True, "max_concurrent": 4, "timeout_seconds": 120,
        "max_history": 40, "max_question_chars": 4000,
    },
    "lessons": {
        "mode": "off", "max_items": 200, "inject_chars": 1800,
        "auto_extract": True,
    },
    "llm_telemetry": {
        "context_enabled": True, "record_bodies": False, "retention_days": 30,
        "max_records": 20000, "body_chars": 20000,
    },
    "sandbox": {
        "mode": "off", "env_allow": [], "network_allow": [], "network_deny": [],
        "memory_mb": 0, "cpu_seconds": 0,
    },
    "secrets": {"encrypt_at_rest": True},
    "browser": {"profile_scope": "shared", "takeover_seconds": 300},
    "remote": {
        "enabled": True, "strict_host_key": True, "auto_sync": True,
        "connect_timeout": 15, "command_timeout": 120,
        "max_transfer_bytes": 32 * 1024 * 1024, "max_tree_entries": 10_000,
    },
}
GGUF_RUNTIMES = ("auto", "llama-server", "llama-cpp-python")
THEMES = ("system", "light", "dark", "paper", "forest", "rose", "midnight")
DENSITIES = ("comfortable", "compact")
COMMAND_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
MAX_COMMANDS = 20
PROFILE_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
PROFILE_KEYS = frozenset({"description", "tools", "model", "effort", "fast",
                          "permission_default", "fallback_models", "turbo",
                          "autonomous", "max_steps", "max_seconds"})
EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
MAX_PERMISSION_RULES = 100


def _permission_rule(value, field: str) -> dict:
    if isinstance(value, str):
        value = {"pattern": value}
    elif isinstance(value, (list, tuple)):
        value = {"argv": list(value)}
    if not isinstance(value, dict):
        raise BadRequestError(
            f"{field} rules must be strings, argv lists or objects with a pattern or argv")
    if "argv" in value:
        unknown = set(value) - {"argv", "case_sensitive"}
        if unknown:
            raise BadRequestError(
                f"{field} argv rule has unknown keys: " + ", ".join(sorted(unknown)))
        problem = argv_rule_problem(value.get("argv"), for_allow="always_allow" in field)
        if problem:
            raise BadRequestError(f"{field} {problem}")
        cleaned = [str(item) for item in value["argv"]]
        return {"argv": cleaned, "case_sensitive": bool(value.get("case_sensitive"))}
    unknown = set(value) - {"pattern", "case_sensitive"}
    if unknown:
        raise BadRequestError(
            f"{field} rule has unknown keys: " + ", ".join(sorted(str(key) for key in unknown)))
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
                    f"Profile {profile_id!r} effort must be none, low, medium, high, "
                    "xhigh or max")
            profile["effort"] = effort
        if "fast" in raw:
            profile["fast"] = bool(raw.get("fast"))
        if "permission_default" in raw:
            decision = str(raw.get("permission_default") or "").strip().lower()
            if decision not in PERMISSION_MODES:
                raise BadRequestError(
                    f"Profile {profile_id!r} permission_default must be allow, confirm or deny")
            profile["permission_default"] = decision
        if "fallback_models" in raw:
            models = raw.get("fallback_models")
            if not isinstance(models, list):
                raise BadRequestError(
                    f"Profile {profile_id!r} fallback_models must be a list of model ids")
            cleaned_models = []
            for item in models[:16]:
                model_id = str(item or "").strip()[:200]
                if model_id and model_id not in cleaned_models:
                    cleaned_models.append(model_id)
            profile["fallback_models"] = cleaned_models
        if "turbo" in raw:
            profile["turbo"] = bool(raw.get("turbo"))
        if "autonomous" in raw:
            profile["autonomous"] = bool(raw.get("autonomous"))
        if "max_steps" in raw:
            value = raw.get("max_steps")
            try:
                steps = int(value)
            except (TypeError, ValueError, OverflowError):
                raise BadRequestError(
                    f"Profile {profile_id!r} max_steps must be a number") from None
            if not 1 <= steps <= 100_000:
                raise BadRequestError(
                    f"Profile {profile_id!r} max_steps must be between 1 and 100000")
            profile["max_steps"] = steps
        if "max_seconds" in raw:
            value = raw.get("max_seconds")
            try:
                seconds = int(value)
            except (TypeError, ValueError, OverflowError):
                raise BadRequestError(
                    f"Profile {profile_id!r} max_seconds must be a number") from None
            if not 30 <= seconds <= 604_800:
                raise BadRequestError(
                    f"Profile {profile_id!r} max_seconds must be between 30 and 604800")
            profile["max_seconds"] = seconds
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


NOTIFICATION_KINDS = ("webhook", "slack", "telegram", "teams", "email",
                      "dingtalk", "feishu", "wecom")
NOTIFICATION_EVENTS = ("run_finished", "run_failed", "run_cancelled",
                       "approval_requested", "ask_user", "job_finished",
                       "job_failed", "approval_resolved")
SEVERITIES = ("info", "low", "medium", "high", "critical")
_SECRET_CONFIG_KEYS = frozenset({
    "token", "bot_token", "webhook_url", "url", "secret", "password", "api_key",
    "authorization", "headers", "client_secret", "signing_secret",
})


def _secret_config_key(name) -> bool:
    """Whether a notification config key must be write-only."""
    key = str(name or "").strip().lower()
    return key in _SECRET_CONFIG_KEYS or is_secret_name(key)
_SECTION_MERGE_KEYS = ("appearance", "workbench", "team", "access_control", "tool_rag",
                       "approvals", "model_failover", "notifications", "traffic",
                       "side_questions", "lessons", "llm_telemetry", "sandbox",
                       "secrets", "browser", "remote")


def _clean_unknown(value, name: str, keys) -> dict:
    if not isinstance(value, dict):
        raise BadRequestError(f"{name} must be an object")
    unknown = set(value) - set(keys)
    if unknown:
        raise BadRequestError(
            f"{name} has unknown keys: " + ", ".join(sorted(str(key) for key in unknown)))
    return value


def _clean_tool_rag(value) -> dict:
    raw = _clean_unknown(value, "tool_rag", DEFAULTS["tool_rag"])
    clean = dict(DEFAULTS["tool_rag"])
    if "enabled" in raw:
        clean["enabled"] = bool(raw.get("enabled"))
    if "top_k" in raw:
        clean["top_k"] = _bounded_int(raw.get("top_k"), "tool_rag.top_k", 1, 200)
    if "min_catalog" in raw:
        clean["min_catalog"] = _bounded_int(
            raw.get("min_catalog"), "tool_rag.min_catalog", 4, 500)
    return clean


def _clean_approvals(value) -> dict:
    raw = _clean_unknown(value, "approvals", DEFAULTS["approvals"])
    clean = dict(DEFAULTS["approvals"])
    for key in ("judge_enabled", "turbo", "chat_approvals"):
        if key in raw:
            clean[key] = bool(raw.get(key))
    if "judge_model" in raw:
        clean["judge_model"] = _bounded_text(raw.get("judge_model"), "approvals.judge_model", 200)
    if "remote_expiry_seconds" in raw:
        clean["remote_expiry_seconds"] = _bounded_int(
            raw.get("remote_expiry_seconds"), "approvals.remote_expiry_seconds", 60, 86_400)
    if "pending_timeout_seconds" in raw:
        clean["pending_timeout_seconds"] = _bounded_int(
            raw.get("pending_timeout_seconds"), "approvals.pending_timeout_seconds", 10, 3_600)
    if "audit_limit" in raw:
        clean["audit_limit"] = _bounded_int(
            raw.get("audit_limit"), "approvals.audit_limit", 50, 10_000)
    return clean


def _clean_model_failover(value) -> dict:
    raw = _clean_unknown(value, "model_failover", DEFAULTS["model_failover"])
    clean = dict(DEFAULTS["model_failover"])
    if "enabled" in raw:
        clean["enabled"] = bool(raw.get("enabled"))
    if "models" in raw:
        models = raw.get("models")
        if not isinstance(models, list):
            raise BadRequestError("model_failover.models must be a list of model ids")
        cleaned = []
        for item in models[:16]:
            model_id = str(item or "").strip()[:200]
            if model_id and model_id not in cleaned:
                cleaned.append(model_id)
        clean["models"] = cleaned
    if "soft_trip" in raw:
        clean["soft_trip"] = _bounded_int(
            raw.get("soft_trip"), "model_failover.soft_trip", 0, 100)
    if "cooldown_seconds" in raw:
        clean["cooldown_seconds"] = _bounded_int(
            raw.get("cooldown_seconds"), "model_failover.cooldown_seconds", 0, 86_400)
    return clean


def _clean_channel_config(value, kind: str) -> dict:
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise BadRequestError("Each notification channel config must be an object")
    if len(value) > 40:
        raise BadRequestError("A notification channel config holds at most 40 keys")
    clean = {}
    for key, item in value.items():
        name = str(key or "").strip()
        if not name or len(name) > 80:
            raise BadRequestError("Notification config keys must be short names")
        if isinstance(item, bool) or item is None:
            clean[name] = bool(item)
        elif isinstance(item, (int, float)):
            if not isinstance(item, bool) and item == item:
                clean[name] = item
        elif isinstance(item, str):
            clean[name] = _bounded_text(item, f"notifications.{kind}.{name}", 8000)
        elif isinstance(item, list):
            clean[name] = _string_list(item, f"notifications.{kind}.{name}", 64, 4000)
        elif isinstance(item, dict):
            # Header maps are the only nested object we accept.
            if name.lower() not in {"headers", "query"} or len(item) > 40:
                raise BadRequestError(
                    "Notification config nested objects are limited to headers/query")
            clean[name] = {str(k)[:200]: _bounded_text(v, f"notifications.{kind}.{name}", 4000)
                           for k, v in item.items()}
    return clean


def _clean_notifications(value) -> dict:
    raw = _clean_unknown(value, "notifications", DEFAULTS["notifications"])
    clean = copy.deepcopy(DEFAULTS["notifications"])
    if "enabled" in raw:
        clean["enabled"] = bool(raw.get("enabled"))
    if "send_excerpts" in raw:
        clean["send_excerpts"] = bool(raw.get("send_excerpts"))
    if "link_back_url" in raw:
        clean["link_back_url"] = _url(raw.get("link_back_url"), "notifications.link_back_url")
    if "channels" in raw:
        channels = raw.get("channels")
        if not isinstance(channels, list):
            raise BadRequestError("notifications.channels must be a list")
        if len(channels) > 20:
            raise BadRequestError("notifications.channels holds at most 20 channels")
        cleaned = []
        used = set()
        for item in channels:
            if not isinstance(item, dict):
                raise BadRequestError("Each notification channel must be an object")
            unknown = set(item) - {"id", "name", "kind", "enabled", "events",
                                   "min_severity", "config"}
            if unknown:
                raise BadRequestError(
                    "Notification channel has unknown keys: "
                    + ", ".join(sorted(str(key) for key in unknown)))
            channel_id = str(item.get("id") or "").strip().lower()
            if not COMMAND_ID.fullmatch(channel_id):
                raise BadRequestError(
                    "Notification channel ids use lowercase letters, digits and dashes, up to 40")
            if channel_id in used:
                raise BadRequestError(f"Notification channel ids must be unique: {channel_id}")
            used.add(channel_id)
            kind = str(item.get("kind") or "webhook").strip().lower()
            if kind not in NOTIFICATION_KINDS:
                raise BadRequestError(
                    "Notification channel kind must be one of: " + ", ".join(NOTIFICATION_KINDS))
            events = item.get("events")
            if events is None or events == "":
                events = list(NOTIFICATION_EVENTS)
            elif not isinstance(events, list):
                raise BadRequestError("Notification channel events must be a list")
            cleaned_events = []
            for event in events[:len(NOTIFICATION_EVENTS)]:
                name = str(event or "").strip().lower()
                if name not in NOTIFICATION_EVENTS:
                    raise BadRequestError("Unknown notification event: " + str(event))
                if name not in cleaned_events:
                    cleaned_events.append(name)
            severity = str(item.get("min_severity") or "info").strip().lower()
            if severity not in SEVERITIES:
                raise BadRequestError("min_severity must be info, low, medium, high or critical")
            cleaned.append({
                "id": channel_id,
                "name": _bounded_text(item.get("name") or channel_id,
                                      "notifications.name", 120),
                "kind": kind,
                "enabled": bool(item.get("enabled", True)),
                "events": cleaned_events,
                "min_severity": severity,
                "config": _clean_channel_config(item.get("config"), kind),
            })
        clean["channels"] = cleaned
    bridge_raw = raw.get("telegram_bridge")
    if bridge_raw is not None:
        bridge = _clean_unknown(bridge_raw, "notifications.telegram_bridge",
                                DEFAULTS["notifications"]["telegram_bridge"])
        clean_bridge = dict(DEFAULTS["notifications"]["telegram_bridge"])
        if "enabled" in bridge:
            clean_bridge["enabled"] = bool(bridge.get("enabled"))
        if "token" in bridge:
            clean_bridge["token"] = _bounded_text(
                bridge.get("token"), "notifications.telegram_bridge.token", 500)
        for key in ("allowed_chats", "allowed_users"):
            if key in bridge:
                raw_items = bridge.get(key)
                if not isinstance(raw_items, list):
                    raise BadRequestError(f"notifications.telegram_bridge.{key} must be a list")
                values = []
                for item in raw_items[:256]:
                    value_text = str(item if item is not None else "").strip()[:80]
                    if value_text and value_text not in values:
                        values.append(value_text)
                clean_bridge[key] = values
        if "poll_seconds" in bridge:
            clean_bridge["poll_seconds"] = _bounded_int(
                bridge.get("poll_seconds"), "notifications.telegram_bridge.poll_seconds", 1, 60)
        clean["telegram_bridge"] = clean_bridge
    return clean


def _clean_traffic(value) -> dict:
    raw = _clean_unknown(value, "traffic", DEFAULTS["traffic"])
    clean = dict(DEFAULTS["traffic"])
    for key in ("enabled", "capture_browser", "capture_http"):
        if key in raw:
            clean[key] = bool(raw.get(key))
    if "max_exchanges" in raw:
        clean["max_exchanges"] = _bounded_int(
            raw.get("max_exchanges"), "traffic.max_exchanges", 50, 100_000)
    if "max_body_bytes" in raw:
        clean["max_body_bytes"] = _bounded_int(
            raw.get("max_body_bytes"), "traffic.max_body_bytes", 1024, 2_000_000)
    if "max_age_days" in raw:
        clean["max_age_days"] = _bounded_int(
            raw.get("max_age_days"), "traffic.max_age_days", 1, 365)
    return clean


def _clean_side_questions(value) -> dict:
    raw = _clean_unknown(value, "side_questions", DEFAULTS["side_questions"])
    clean = dict(DEFAULTS["side_questions"])
    if "enabled" in raw:
        clean["enabled"] = bool(raw.get("enabled"))
    for key, low, high in (("max_concurrent", 1, 32), ("timeout_seconds", 10, 600),
                           ("max_history", 4, 200), ("max_question_chars", 100, 4000)):
        if key in raw:
            clean[key] = _bounded_int(raw.get(key), f"side_questions.{key}", low, high)
    return clean


def _clean_lessons(value) -> dict:
    raw = _clean_unknown(value, "lessons", DEFAULTS["lessons"])
    clean = dict(DEFAULTS["lessons"])
    if "mode" in raw:
        mode = str(raw.get("mode") or "off").strip().lower()
        if mode not in {"off", "shadow", "inject"}:
            raise BadRequestError("lessons.mode must be off, shadow or inject")
        clean["mode"] = mode
    if "auto_extract" in raw:
        clean["auto_extract"] = bool(raw.get("auto_extract"))
    if "max_items" in raw:
        clean["max_items"] = _bounded_int(raw.get("max_items"), "lessons.max_items", 10, 2000)
    if "inject_chars" in raw:
        clean["inject_chars"] = _bounded_int(
            raw.get("inject_chars"), "lessons.inject_chars", 200, 6000)
    return clean


def _clean_llm_telemetry(value) -> dict:
    raw = _clean_unknown(value, "llm_telemetry", DEFAULTS["llm_telemetry"])
    clean = dict(DEFAULTS["llm_telemetry"])
    for key in ("context_enabled", "record_bodies"):
        if key in raw:
            clean[key] = bool(raw.get(key))
    if "retention_days" in raw:
        clean["retention_days"] = _bounded_int(
            raw.get("retention_days"), "llm_telemetry.retention_days", 1, 365)
    if "max_records" in raw:
        clean["max_records"] = _bounded_int(
            raw.get("max_records"), "llm_telemetry.max_records", 100, 200_000)
    if "body_chars" in raw:
        clean["body_chars"] = _bounded_int(
            raw.get("body_chars"), "llm_telemetry.body_chars", 1000, 100_000)
    return clean


def _clean_sandbox(value) -> dict:
    raw = _clean_unknown(value, "sandbox", DEFAULTS["sandbox"])
    clean = dict(DEFAULTS["sandbox"])
    if "mode" in raw:
        mode = str(raw.get("mode") or "off").strip().lower()
        if mode not in {"off", "auto", "required"}:
            raise BadRequestError("sandbox.mode must be off, auto or required")
        clean["mode"] = mode
    for key in ("env_allow",):
        if key in raw:
            names = _string_list(raw.get(key), f"sandbox.{key}", 128, 100)
            clean[key] = [name.upper() for name in names]
    for key in ("network_allow", "network_deny"):
        if key in raw:
            patterns = []
            for item in _string_list(raw.get(key), f"sandbox.{key}", 128, 200):
                lowered = item.lower().strip()
                if not re.fullmatch(r"(?:\*\.)?[a-z0-9.-]+(?::[0-9*]+)?", lowered):
                    raise BadRequestError(
                        f"sandbox.{key} entries must be host names or *.suffix patterns")
                if lowered not in patterns:
                    patterns.append(lowered)
            clean[key] = patterns
    if "memory_mb" in raw:
        clean["memory_mb"] = _bounded_int(
            raw.get("memory_mb"), "sandbox.memory_mb", 0, 262_144)
    if "cpu_seconds" in raw:
        clean["cpu_seconds"] = _bounded_int(
            raw.get("cpu_seconds"), "sandbox.cpu_seconds", 0, 86_400)
    return clean


def _clean_secrets(value) -> dict:
    raw = _clean_unknown(value, "secrets", DEFAULTS["secrets"])
    clean = dict(DEFAULTS["secrets"])
    if "encrypt_at_rest" in raw:
        clean["encrypt_at_rest"] = bool(raw.get("encrypt_at_rest"))
    return clean


def _clean_browser(value) -> dict:
    raw = _clean_unknown(value, "browser", DEFAULTS["browser"])
    clean = dict(DEFAULTS["browser"])
    if "profile_scope" in raw:
        scope = str(raw.get("profile_scope") or "shared").strip().lower()
        if scope not in {"shared", "workspace", "session"}:
            raise BadRequestError("browser.profile_scope must be shared, workspace or session")
        clean["profile_scope"] = scope
    if "takeover_seconds" in raw:
        clean["takeover_seconds"] = _bounded_int(
            raw.get("takeover_seconds"), "browser.takeover_seconds", 30, 3600)
    return clean


def _clean_remote(value) -> dict:
    raw = _clean_unknown(value, "remote", DEFAULTS["remote"])
    clean = dict(DEFAULTS["remote"])
    for key in ("enabled", "strict_host_key", "auto_sync"):
        if key in raw:
            clean[key] = bool(raw.get(key))
    if "connect_timeout" in raw:
        clean["connect_timeout"] = _bounded_int(
            raw.get("connect_timeout"), "remote.connect_timeout", 1, 300)
    if "command_timeout" in raw:
        clean["command_timeout"] = _bounded_int(
            raw.get("command_timeout"), "remote.command_timeout", 1, 600)
    if "max_transfer_bytes" in raw:
        clean["max_transfer_bytes"] = _bounded_int(
            raw.get("max_transfer_bytes"), "remote.max_transfer_bytes",
            1024, 1024 * 1024 * 1024)
    if "max_tree_entries" in raw:
        clean["max_tree_entries"] = _bounded_int(
            raw.get("max_tree_entries"), "remote.max_tree_entries", 100, 100_000)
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
    notifications = value.get("notifications")
    if isinstance(notifications, dict):
        channels = notifications.get("channels")
        if isinstance(channels, list):
            for channel in channels:
                if not isinstance(channel, dict) or not isinstance(channel.get("config"), dict):
                    continue
                config = channel["config"]
                for key in list(config):
                    if _secret_config_key(key):
                        present = bool(config.pop(key))
                        channel[f"has_{str(key).lower()}"] = present
        bridge = notifications.get("telegram_bridge")
        if isinstance(bridge, dict):
            token = bridge.pop("token", "")
            bridge["has_token"] = bool(token)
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
        elif key == "tool_rag":
            clean[key] = _clean_tool_rag(value)
        elif key == "approvals":
            clean[key] = _clean_approvals(value)
        elif key == "model_failover":
            clean[key] = _clean_model_failover(value)
        elif key == "notifications":
            clean[key] = _clean_notifications(value)
        elif key == "traffic":
            clean[key] = _clean_traffic(value)
        elif key == "side_questions":
            clean[key] = _clean_side_questions(value)
        elif key == "lessons":
            clean[key] = _clean_lessons(value)
        elif key == "llm_telemetry":
            clean[key] = _clean_llm_telemetry(value)
        elif key == "sandbox":
            clean[key] = _clean_sandbox(value)
        elif key == "secrets":
            clean[key] = _clean_secrets(value)
        elif key == "browser":
            clean[key] = _clean_browser(value)
        elif key == "remote":
            clean[key] = _clean_remote(value)
    return clean


class SettingsStore:
    """Thread-safe access to ``agent-workspace/settings.json``."""

    def __init__(self, root: Path):
        self.path = settings_path(root)
        self.vault = SecretVault(root)
        self._lock = threading.Lock()
        # Serializes a whole read-validate-merge-write update; ``_lock`` only
        # guards the in-memory cache for the duration of a read or a commit.
        self._transaction = threading.Lock()
        self._value: dict | None = None

    def get(self) -> dict:
        with self._lock:
            if self._value is None:
                stored = read_json(self.path, {})
                if isinstance(stored, dict) and stored:
                    try:
                        stored = self.vault.unprotect(stored)
                    except VaultError:
                        raise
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
            for key in _SECTION_MERGE_KEYS:
                if isinstance(patch.get(key), dict) and isinstance(current.get(key), dict):
                    base = {name: current[key][name] for name in DEFAULTS[key]
                            if name in current[key]}
                    patch[key] = {**base, **patch[key]}
            if (isinstance(patch.get("notifications"), dict)
                    and isinstance(current.get("notifications"), dict)):
                notifications = dict(patch["notifications"])
                current_notifications = current["notifications"]
                if isinstance(notifications.get("telegram_bridge"), dict) \
                        and isinstance(current_notifications.get("telegram_bridge"), dict):
                    old_bridge = current_notifications["telegram_bridge"]
                    bridge_patch = {key: value for key, value in
                                    notifications["telegram_bridge"].items()
                                    if not str(key).startswith("has_")}
                    if not str(bridge_patch.get("token") or "").strip():
                        bridge_patch["token"] = old_bridge.get("token", "")
                    notifications["telegram_bridge"] = {**old_bridge, **bridge_patch}
                if isinstance(notifications.get("channels"), list):
                    old_channels = {str(item.get("id")): item
                                    for item in current_notifications.get("channels") or []
                                    if isinstance(item, dict)}
                    merged_channels = []
                    for entry in notifications["channels"]:
                        if isinstance(entry, dict):
                            old = old_channels.get(str(entry.get("id") or ""))
                            if isinstance(old, dict) and isinstance(entry.get("config"), dict):
                                old_config = old.get("config") if isinstance(
                                    old.get("config"), dict) else {}
                                config = dict(entry["config"])
                                for secret_key, old_value in old_config.items():
                                    if _secret_config_key(secret_key) \
                                            and not str(config.get(secret_key) or "").strip():
                                        config[secret_key] = old_value
                                entry = {**entry, "config": config}
                            entry = {key: value for key, value in entry.items()
                                     if not str(key).startswith("has_")}
                        merged_channels.append(entry)
                    notifications["channels"] = merged_channels
                patch["notifications"] = notifications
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
                # Settings carry write-only secrets (TURN credentials, notification
                # tokens and integration environments), so the document is private
                # to its owner and encrypted at rest by default.
                encrypted = current
                if current.get("secrets", {}).get("encrypt_at_rest", True):
                    encrypted = self.vault.protect(current)
                write_json(self.path, encrypted, mode=0o600)
                self._value = current
                return dict(current)
