# Agent operations: boundaries, capture, approvals and reliability

This runbook covers the cross-cutting agent services that sit behind the IDE,
Chat Solo/Swarm, AML flows and the HTTP API. Every surface shares one
implementation, stdlib-first and CPU-only testable.

## Untrusted-data boundary

`mariana/agents/untrusted.py` frames derived content (tool output, files, web
pages, MCP/ACP replies, skills, memory, lessons, peer messages) with a fresh
per-message nonce:

```
[[MARIANA_DATA nonce=<32 hex> field=tool:file.read:ok]]
...data...
[[END_MARIANA_DATA nonce=<32 hex>]]
```

Markers reproduced inside a payload are neutralized before framing.
`UNTRUSTED_RULES` is appended once to IDE, Chat, Swarm and AML system prompts
(`system_tail`), while the rules themselves never live inside editable project
instructions. Observation messages in the IDE, Chat and flows wrap their JSON in
one message-scoped envelope; the envelope is advisory and never replaces
permission checks or sandboxing.

## Recoverable tool spill

`mariana/agents/spill.py` stores oversized observations under
`agent-workspace/spill/<namespace>/spill-<id>.txt` (atomic writes, bounded reads,
expiry and file caps). The IDE and Chat bound observations as before, but when a
structural trim cannot fit the result they call `bounded_json(..., spill)`,
which returns `truncated`, `preview`, `spill_id`, `spill_chars` and a hint. The
model reads the rest with the read-only `spill.read` tool (`spill_id`, `offset`,
`limit`). Spill ids are validated and never leave their namespace directory.

## Captured traffic

`mariana/studio/traffic.py` records HTTP exchanges in a WAL-mode SQLite database
at `agent-workspace/traffic/traffic.db` with FTS5 search and a bounded
background writer queue, so model calls and the browser thread never wait on
disk.

- Captured sources: `http.fetch` (`source="http"`), the shared browser panel
  (`source="browser"`, request/response/failed events), replay (`source="replay"`,
  with `parent_id`) and HAR imports (`source="import"`).
- Limits and retention come from `settings.traffic` (`max_exchanges`,
  `max_body_bytes`, `max_age_days`, capture toggles).
- API: `GET /api/traffic`, `/search`, `/surface`, `/stats`, `/har`,
  `GET/DELETE /api/traffic/{id}`, `POST /api/traffic/{id}/replay`,
  `POST /api/traffic/prune`, `DELETE /api/traffic`, `POST /api/traffic/har`.
- IDE/Chat tools: `traffic.search`, `traffic.get`, `traffic.surface`,
  `traffic.har`, `traffic.replay`. `traffic.get` redacts credential headers and
  token-shaped body text before the model sees it.
- Replay validates the target URL, blocks cloud metadata and private/loopback
  addresses unless server-level OS access is enabled, validates every redirect
  and caps response size. Request values are never replayed through a shell.

`surface()` returns only method, path template, statuses, content types, query
parameter names and auth header names — never values.

## Persistent interactive shells

`mariana/studio/shells.py` keeps stdin/stdout pipe sessions alive between turns
(no PTY): dev servers, REPLs and interactive CLIs. Processes run in their own
process group in the owner's workspace; `cwd` cannot escape it. Output is a
bounded ring buffer with absolute cursors (`cursor` / `next_cursor`), input is
capped, idle and lifetime reaping runs on every operation, and `close()` kills
the process group. Each session belongs to one owner (workspace/session or chat
id) and cannot be read or written by another owner. Child environments are
sanitized by `agents/envguard.py` with `sandbox.env_allow` as the allow-list.

- API: `GET /api/shells`, `POST /api/shells`, `POST /api/shells/{id}/send`,
  `GET /api/shells/{id}/read`, `DELETE /api/shells/{id}`.
- IDE Auto and Chat OS-access tools: `shell.open`, `shell.send`, `shell.read`,
  `shell.close`, `shell.list`.
- Server consent is still required (`MARIANA_AGENT_ALLOW_SHELL` or
  `allow_os_access`); the API returns 503 when shells are disabled.

## Side questions (`/btw`)

`mariana/studio/side_questions.py` answers a follow-up from a frozen snapshot
of the main IDE/Chat/Swarm context, without tools, transcript writes or model
context changes for the running task.

- The IDE, Chat Solo and Chat Swarm capture the snapshot before each model turn
  (`agent-workspace/side-questions/<parent>.json`, debounced atomic flush).
- One running request per parent and a global cap; timeouts and cancellation are
  enforced; question/answer history is bounded per parent.
- API: `GET /api/side-questions/{parent}`, `/snapshot`, `/history`,
  `POST /api/side-questions/{parent}`, `DELETE /api/side-questions/{parent}`,
  `POST /api/side-questions/requests/{id}/cancel`, and
  `GET /api/side-questions/requests/{id}` / `/stream` (SSE snapshots until
  done). Settings live under `side_questions`.

## Approvals, elicitation and remote links

`mariana/studio/approvals.py` is the single pending-request registry for the IDE
and Chat, with a persisted audit trail and one-time remote tokens.

- Pending requests carry `kind` (permission/elicitation), tool, reason, redacted
  argument preview, workspace/run/parent ids, expiry and options.
- `decide(request_id, decision, actor, source, decided_by, answer)` resolves the
  waiting callback (`allow`/`deny`/`allow_thread`, plus an optional free-text
  answer), records an audit row and persists it. `withdraw` drops a request that
  ended locally; `batch_decide` resolves several at once.
- Remote links use `apr-<random>` tokens; only their SHA-256 digests are stored,
  they are single-use, expire, and can be revoked. `/api/approvals/remote/{token}`
  is reachable without a Studio session because the token itself authorizes the
  request; every other approval route needs the normal session when access
  control is on.
- IDE permission and `ask_user` dialogs register with the registry and resolve
  through the same path whether answered in the panel, by an API client or by a
  remote link. Chat confirm-gated tools wait on the same registry.
- `approvals.turbo` (or profile `turbo`) auto-approves confirm-gated tools with a
  `decided_by="turbo"` audit row; hard denials are never overridden.
  `approvals.judge_enabled` + `judge_model` consult a conservative model judge
  for confirm-gated IDE tools and audit `decided_by="model"`. An autonomous run
  (`autonomous: true`) auto-approves confirm-gated tools with a
  `decided_by="autonomous"` audit row and does not wait on `ask_user`; hard
  denials and sandbox rules still apply.
- API: `GET /api/approvals/pending`, `/history`, `POST /api/approvals/{id}/decide`,
  `/batch`, `POST/DELETE /api/approvals/{id}/token`, public
  `GET/POST /api/approvals/remote/{token}`.

## Unattended long runs

Autonomous mode is available to the IDE (composer toggle, request flag or
profile key), Chat Solo/Swarm (conversation settings checkbox) and AML flows
(`settings.autonomous`). It rolls step/time or iteration budgets forward while
progress continues, auto-approves confirm-gated tools through the audit path,
and returns non-blocking guidance for questions. The IDE retries transient
endpoint failures with exponential backoff, retries an empty/truncated
reasoning turn at the same reasoning effort, checkpoints messages, plan,
changes and limits, and resumes interrupted autonomous sessions on startup
(`IdeService.resume_interrupted`) or via
`POST /api/ide/sessions/{session_id}/resume`. Normal runs keep the existing hard
budgets and human gates.

## Failover, model health and LLM telemetry

`mariana/studio/models/failover.py` walks an ordered chain (requested model,
explicit/profile fallbacks, then `settings.model_failover.models`, max 8) before
any visible output. Failures are classified as `deterministic`, `transient` or
`invalid`; deterministic failures trip a persisted circuit breaker immediately,
transient failures after `soft_trip`, with a 60s/5m/30m ladder or an explicit
`cooldown_seconds`. A successful call resets the breaker. Each attempt uses a
private cancellation proxy so a finished/failed attempt never cancels the user's
run. Health lives in `agent-workspace/model-health.json` and is exposed at
`GET /api/models/health` and `POST /api/models/health/reset`.

`mariana/studio/models/telemetry.py` writes bounded model-call rows to
`agent-workspace/telemetry/llm.db` (WAL) through a background queue:
model, lane, status, latency, prompt/output/cache tokens, context window and
byte composition (system, tools, user, assistant, other, last message, tool
results). Request/response bodies are opt-in (`llm_telemetry.record_bodies`) and
redacted. Lanes are `ide`, `chat-solo`, `swarm-leader`, `swarm-member`,
`agent-flow` and `judge`. API: `GET /api/llm/telemetry`,
`GET /api/llm/telemetry/calls[/{id}]`, `POST /api/llm/telemetry/prune`,
`DELETE /api/llm/telemetry`.

## Sandbox policy

`mariana/studio/sandbox.py` reads `settings.sandbox` once per ability call and
passes `env_allow`, `network_allow`, `network_deny`, `memory_mb` and
`cpu_seconds` to `execute_ability`. The IDE and Chat pass the same policy to
every ability and custom tool, so command-line, HTTP and environment behaviour
does not differ by surface. Environment variables are scrubbed by
`agents/envguard.py` (provider/Studio/agent secrets removed, explicit allow-list
preserved); network allow/deny globs are checked before every request/redirect;
POSIX child commands get `RLIMIT_CPU`/`RLIMIT_AS` when configured. Model input
can never widen these lists.

## Lessons, notifications and custom tools

- `mariana/studio/lessons.py`: durable lessons in `lessons.json` with modes
  `off`/`shadow`/`inject`. Capture is deterministic (mission findings and
  explicit `Lesson:`/`Remember:` summary lines), text is redacted and bounded,
  duplicates share one row, and injection adds at most `inject_chars` inside a
  fresh data envelope while recording usage. API under `/api/lessons`.
- `mariana/studio/notifications.py`: webhook, Slack, Telegram, Teams, email
  (SMTP), DingTalk, Feishu and WeCom adapters behind one bounded daemon queue.
  Channels filter by event and minimum severity; excerpts are redacted and
  omitted unless `send_excerpts` is on; `link_back_url` is attached. IDE run
  results and approval/ask_user events are emitted. API: `GET /api/notifications`,
  `POST /api/notifications/test`, `POST /api/notifications/bridge` (the same
  allow-listed Telegram bridge command handler: `/approvals`,
  `/allow <token>`, `/deny <token>`).
- `mariana/studio/custom_tools.py`: owner-configured `command`, `http` and
  `script` tools with validated parameter schemas, `{{param}}` rendering with
  no shell, sanitized environments, bounded redacted output, and
  `SecretVault`-protected headers/env at rest. They appear as `custom:<id>` tools
  in the IDE and Chat, still subject to the permission policy and server OS
  opt-in. API under `/api/custom-tools`, including `/catalog` and `/test`.

## Mission archive and skill bundles

- `mariana/studio/missions.py` saves each swarm's
  `SwarmCoordinator.export_state()` (graph, cold archive, todolist, timeline)
  under `agent-workspace/missions/<id>.json`. The IDE exposes `mission.list`,
  `mission.expand` and `mission.restore` tools; the API exposes
  `GET /api/missions`, `/api/missions/{id}`, `/search`, `/expand`,
  `POST /api/missions/{id}/restore` and `DELETE /api/missions/{id}`.
- Bundled skill `references/` and `scripts/` files are listed in `skill.read`'s
  `files` metadata and read as bounded data with `skill.read file=<path>`.
  Symlinks, escapes, hidden files and files over 200 KB are rejected; scripts are
  never executed automatically.

## External MCP server

`scripts/mcp_server.py` is a standalone stdio MCP server that talks to a running
loopback Studio over its HTTP API:

```bash
python scripts/mcp_server.py --url http://127.0.0.1:8765 --token <session>
```

It exposes read-only tools for health, workspaces, sessions, traffic stats/
search/surface, pending approvals and LLM telemetry. `--allow-actions` adds the
bounded `studio_approval_decide` tool. Non-loopback URLs are refused unless
`--allow-remote` is explicit; output and timeouts are bounded.

## Verification

Mapped tests cover each service and route, including local mock HTTP servers
(no external network), permission/redaction checks, single-use remote tokens,
failover chains and telemetry, crash-safe archives and a subprocess MCP
handshake. Run the narrowest mapped file while developing, then:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pyflakes mariana tests scripts/mcp_server.py
```
