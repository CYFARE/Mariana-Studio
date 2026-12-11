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
sends `notifications/initialized`, discovers tools/resources/prompts and keeps
the child process alive until stopped.

### IDE integration

Every discovered tool becomes an IDE tool named `mcp:<server>:<tool>` with the
JSON Schema flattened into the prompt. Calls run through the normal permission
policy and return bounded text/content. Start a server before a run; tools from
stopped servers are not advertised.

### Routes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/mcp` | server state and current tools |
| POST | `/api/mcp/servers/{id}/start` / `stop` / `restart` | lifecycle |
| POST | `/api/mcp/tools/{tool}/call` | call `mcp:<server>:<tool>` |
| POST | `/api/mcp/servers/{id}/resources/read` | resource by URI |
| POST | `/api/mcp/servers/{id}/prompts/get` | prompt with arguments |

The transport is newline-delimited JSON-RPC 2.0 on stdio, with bounded lines,
bounded results, a drained stderr buffer and proper child-process shutdown.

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
tools it asks for.

### Mariana as an ACP agent

`scripts/acp_server.py` serves Mariana over stdio for another editor:

```bash
python scripts/acp_server.py --root /path/to/project
```

It implements `initialize`, `session/new`, `session/prompt`, `session/cancel`
and streams `agent_message_chunk` updates. Protocol output only goes to stdout;
logs go to stderr.

### Routes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/acp` | configured agents and live sessions |
| POST | `/api/acp/agents/{id}/start` / `stop` / `restart` | lifecycle |
| POST | `/api/acp/agents/{id}/prompt` | non-streaming prompt |
| POST | `/api/acp/agents/{id}/stream` | SSE `start`, `delta`, `done` |
