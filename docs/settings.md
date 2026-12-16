# Unified settings

Every Studio-wide option lives in one validated document:
`agent-workspace/settings.json`. The **Settings** workspace edits it through
`GET/PUT /api/settings`. Sections save together and unknown keys or invalid
values are rejected at the boundary.

## Sections

| Tab | Keys | Notes |
| --- | --- | --- |
| Appearance | `appearance.*` | theme, density, interface scale, reduce motion. The theme also applies immediately through the existing theme control. |
| Workbench | `workbench.*`, `allow_os_access` | terminal shell and font, browser home, assistant model and instructions, terminal persistence, OS access. |
| MCP & ACP | `mcp_servers`, `acp_agents` | bounded command entries; start/stop controls and tool counts. |
| Team | `team.*` | enable rooms, display name, STUN/TURN, default and allowed connection methods, room limits, remote capabilities. |
| Access | `access_control.*` | sign-in gate (`enabled`) and account management. Sessions do not expire; locking is a session action, not a setting. |
| Models & agents | discovery, Ollama, GGUF runtime, idle unload, compaction, updates, dependency installation, global instructions, extra model folders. | Tool permissions and named agent profiles keep their dedicated editors in Models and the IDE. |
| Agent operations | `tool_rag`, `approvals`, `model_failover`, `notifications`, `traffic`, `side_questions`, `lessons`, `llm_telemetry`, `sandbox`, `browser` | Notifications/channel secrets are write-only and reported as `has_*`; see `docs/agent-operations.md` for each section's behaviour and bounds. |
| Remote | `remote.*` | Enable remote operations, host key verification, auto-sync, timeouts, transfer and tree limits; see `docs/remote.md`. |
| About | read-only | version, project folder and device. |

## Validation rules

- Enum values (`theme`, `density`, `gguf_runtime`) are allow-listed.
- Numbers are range-checked (`font_scale` 80–160, compaction 50–95, and so on).
- Connection methods are allow-listed; `team.default_transport` and every entry
  in `team.enabled_transports` must be a known method. An empty allow-list
  enables every method.
- MCP/ACP ids are unique, lowercase and dash-separated; commands are required;
  arguments and environment values are bounded.
- Team URLs must be `stun:`/`stuns:`/`turn:`/`turns:`; host limits are clamped.
- `model_dirs` folders must exist.
- `agent_profiles` accepts `description`, `tools`, `model`, `effort`, `fast`,
  `permission_default`, `fallback_models`, `turbo`, `autonomous`, `max_steps`
  (1–100000) and `max_seconds` (30–604800); unknown keys are rejected.
  `autonomous: true` enables unattended long runs for runs that select that
  profile, and `max_steps`/`max_seconds` override the dynamic default run
  budget for such runs without overriding an explicit request value.
- `auto_install_dependencies` (default `true`) checks the optional requirement
  groups on every Studio start and installs what is missing in one background
  job. Requirement markers are evaluated for this interpreter, an externally
  managed system Python or missing pip is reported with exact `.venv`/
  `mariana.py setup` guidance instead of retrying, and packages pip proves
  unavailable for the platform are remembered in
  `agent-workspace/dependencies-state.json` (the panel offers a manual
  "Retry anyway"). Set `MARIANA_STUDIO_AUTO_INSTALL=0` to disable automatic
  installation.
- Secrets are write-only: `team.turn_credential` is returned as
  `has_turn_credential`, and a blank save keeps the stored value.

## Saving and precedence

`PUT /api/settings` validates a patch, merges it into the stored document and
writes it atomically. `SettingsStore` caches the parsed document and reads it
once per process. Services receive a callable (`settings.get`) rather than a
snapshot, so a save applies without a restart; a few model-discovery inputs also
call `gateway.invalidate()`.

Appearance is a server setting and a local preference. The theme control still
writes the local value immediately; saving Appearance records it for other
browsers and future sessions.

When access control is enabled, only an administrator may write settings or
manage accounts. Every signed-in account can use the rest of Studio. Enabling
sign-in ensures an enabled `admin` account exists, creating the default
`admin` / `admin` account when none does.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/settings` | redacted settings document |
| PUT | `/api/settings` | validated patch |
| GET | `/api/workbench` | terminal/browser/assistant status used by the Workbench tab |
| GET | `/api/team/remote` | viewer/server capabilities used by the Team tab |
| GET | `/api/mcp`, `/api/acp` | runtime state used by the Integrations tab |

`tests/test_studio_settings.py` covers defaults, validation, bounds, redaction
and credential preservation.
