# MCP and ACP integrations

Studio speaks both agent-integration protocols. Servers and agents are plain
settings entries; their processes are launched as argument vectors and never
through a shell.

## MCP (Model Context Protocol)

Add an entry in **Settings → MCP & ACP**:

```json
{
  "id": "docs",
  "name": "Documentation server",
  "command": "npx",
  "args": ["-y", "@modelcontextprotocol/server-filesystem", "/work/docs"],
  "env": {"TOKEN": "…"},
  "cwd": "",
  "enabled": true
}
```

- `id` uses lowercase letters, digits and dashes and is unique.
- `command` must be on `PATH` or an absolute path.
- `args` are one argument per line in the UI.
- `cwd` is optional; it must be an existing folder.
- `env` values are write-only. `GET /api/settings` reports `has_env`, and a save
  that leaves the environment blank keeps the stored values and merges any new
  `KEY=value` lines. Prefer env over args for secrets; command and args are
  visible in settings.

Start the server once from the settings panel (or `POST
/api/mcp/servers/{id}/start`). Studio performs the `initialize` handshake,
sends `notifications/initialized`, discovers tools, resources, resource
templates and prompts (declared capabilities are read by presence, so an empty
`"resources": {}` still counts) and keeps the child process alive until
stopped. Server `tools/list_changed`, `resources/list_changed` and
`prompts/list_changed` notifications refresh the catalog automatically; `POST
/api/mcp/servers/{id}/refresh` forces the same rediscovery. `protocol_version`,
`updated_at` and `notification_seq` are reported in server status.

### IDE integration

Every discovered tool becomes an IDE tool named `mcp:<server>:<tool>` with the
JSON Schema flattened into the prompt and any `outputSchema` carried as
`output_schema` in the tool catalog. Calls run through the normal permission
policy and return bounded text/content, plus `structured` when the server
returns `structuredContent`; `resource_link` items contribute their title or
URI to the text. Start a server before a run; tools from stopped servers are
not advertised.

### Routes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/mcp` | server state and current tools |
| POST | `/api/mcp/servers/{id}/start` / `stop` / `restart` | lifecycle |
| POST | `/api/mcp/servers/{id}/refresh` | rediscover tools, resources, templates and prompts |
| POST | `/api/mcp/servers/{id}/ping` | protocol `ping` with latency |
| GET | `/api/mcp/servers/{id}/notifications?since=<seq>` | recent server notifications |
| POST | `/api/mcp/tools/{tool}/call` | call `mcp:<server>:<tool>` |
| POST | `/api/mcp/servers/{id}/resources/read` | resource by URI |
| POST | `/api/mcp/servers/{id}/prompts/get` | prompt with arguments |

The transport is newline-delimited JSON-RPC 2.0 on stdio, with bounded lines,
bounded results, a drained stderr buffer and proper child-process shutdown.
A request that times out sends `notifications/cancelled` for that request id.
Studio answers server-to-client `ping` and `roots/list` (the Studio root) and
advertises `sampling` only when a model sampler is configured; Studio supplies
one backed by its configured chat model, and the sampling request is bounded
and returns role/content/model. Unsupported server requests get JSON-RPC
`-32601` instead of blocking the reader.

## ACP (Agent Client Protocol)

Add an external ACP agent the same way:

```json
{
  "id": "reviewer",
  "name": "Review agent",
  "command": "my-acp-agent",
  "args": ["--stdio"],
  "cwd": "/work/project",
  "enabled": true,
  "auto_approve": false
}
```

Studio opens `session/new` and exposes an `acp.prompt` IDE tool. The tool takes
`agent`, `task` and an optional `timeout`. Replies are collected from
`session/update` notifications and returned with the stop reason.

`auto_approve` is off by default: `session/request_permission` requests are
answered with a cancellation. Turn it on only for an agent you trust to run the
tools it asks for; Studio prefers an `allow_once` option over `allow_always`
when both are offered. A prompt that times out sends `session/cancel` to the
agent, and `POST /api/acp/agents/{id}/cancel` cancels on demand (returning
whether a running session was told to stop).

### Mariana as an ACP agent

`scripts/acp_server.py` serves Mariana over stdio for another editor:

```bash
python scripts/acp_server.py --root /path/to/project --model <model-id>
```

It implements `initialize`, `session/new`, `session/prompt`, `session/cancel`
and streams `agent_message_chunk` plus `agent_thought_chunk` updates for model
reasoning. The session's working directory is included in the system context,
and `--model` pins the Studio model id for prompts (empty uses the default chat
model). Protocol output only goes to stdout; logs go to stderr.

### Routes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/acp` | configured agents and live sessions |
| POST | `/api/acp/agents/{id}/start` / `stop` / `restart` | lifecycle |
| POST | `/api/acp/agents/{id}/cancel` | ask a running agent to stop its prompt |
| POST | `/api/acp/agents/{id}/prompt` | non-streaming prompt |
| POST | `/api/acp/agents/{id}/stream` | SSE `start`, `delta`, `done` |
