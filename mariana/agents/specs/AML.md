# Agent Management Language (AML) v1.28

AML is a portable, human-readable format for describing an agent as a directed
flowchart with abilities, model settings, schedules and run controls. The
canonical encoding is JSON; YAML is accepted on import when PyYAML is
installed. Studio stores the normalized JSON form.

- Media type: `application/vnd.mariana.aml+json`
- Current version: `1.28` (a superset of `1.27`, `1.26`, `1.25`, `1.24`, `1.23`, `1.22`, `1.21`, `1.20`, `1.19`, `1.18`, `1.17`, `1.16`, `1.15`, `1.14`, `1.13`, `1.12`, `1.11`, `1.10`, `1.9`, `1.8`, `1.7`, `1.6`, `1.5`, `1.4`, `1.3`, `1.2`, `1.1` and `1.0`; see [Changelog](#9-changelog))
- Transport for execution: [Agent Management Protocol (AMP)](./AMP.md)
- Studio location: **Agents** workspace → **Spec** panel

AML is designed so a person or another LLM can author, validate, run, test and
debug an automation entirely through HTTP.

---

## 1. Document shape

```json
{
  "aml": "1.28",
  "kind": "agent",
  "id": "daily-digest",
  "name": "Daily digest",
  "description": "Summarise the front page every morning.",
  "version": "1.0.0",
  "icon": "⇗",
  "model": "trained-model/mariana.pt",
  "vars": {"team": "support", "dry_run": false},
  "input_schema": {
    "type": "object",
    "required": ["message"],
    "properties": {"message": {"type": "string", "minLength": 1}},
    "additionalProperties": false
  },
  "swarm": {
    "max_agents": 16, "max_steps": 8, "max_rounds": 2, "max_seconds": 300,
    "max_messages": 200, "allow_write": false, "allow_ipc": true,
    "shared_memory": true
  },
  "settings": {
    "max_steps": 100,
    "timeout": 120,
    "on_error": "stop",
    "max_output_chars": 60000
  },
  "abilities": [
    {
      "id": "fetch",
      "type": "http.fetch",
      "label": "Fetch a page",
      "enabled": true,
      "config": {"method": "GET", "timeout": 15, "allow_private": false}
    }
  ],
  "nodes": [
    {"id": "start", "type": "start", "label": "Start", "x": 60, "y": 160},
    {"id": "summary", "type": "llm", "label": "Summarise", "x": 320, "y": 140,
     "data": {"prompt": "Summarise: {{ input.message }}", "temperature": 0.4, "max_tokens": 500}},
    {"id": "end", "type": "end", "label": "Return", "x": 600, "y": 160,
     "data": {"output": "{{ nodes.summary.text }}"}}
  ],
  "edges": [
    {"from": "start", "to": "summary"},
    {"from": "summary", "to": "end"}
  ],
  "trigger": {"type": "manual"},
  "schedule": {
    "enabled": false,
    "type": "cron",
    "cron": "0 9 * * *",
    "input": {"message": "Morning news"}
  }
}
```

### Top-level fields

| Field | Type | Required | Notes |
|---|---|---|---|
| `aml` | string | recommended | `"1.27"`, `"1.26"`, `"1.25"`, `"1.24"`, `"1.23"`, `"1.22"`, `"1.21"`, `"1.20"`, `"1.19"`, `"1.18"`, `"1.17"`, `"1.16"`, `"1.15"`, `"1.14"`, `"1.13"`, `"1.12"`, `"1.11"`, `"1.10"`, `"1.9"`, `"1.8"`, `"1.7"`, `"1.6"`, `"1.5"`, `"1.4"`, `"1.3"`, `"1.2"`, `"1.1"` or `"1.0"`. An omitted value defaults to the current version; documents are normalized to `1.27`, and an unknown value validates with a warning. |
| `kind` | string | yes | Must be `"agent"`. |
| `id` | slug | recommended | Lowercase letters, digits and dashes. Derived from `name` when omitted. |
| `name` | string | yes | Display name, max 120 chars. |
| `description` | string | no | Max 2000 chars. |
| `version` | string | no | Author-managed semantic version. |
| `icon` | string | no | One or two display characters. |
| `model` | string | no | Default model id from `GET /api/models`. Empty = first available chat model. |
| `vars` | object | no | Initial flow variables, available as `vars.<name>` before any node runs. At most 100 keys; values are plain JSON. |
| `input_schema` | object | no | Bounded JSON Schema for the run input. An absent or empty schema accepts any JSON value. See **Run input contract** below. |
| `swarm` | object | no | Defaults and caps for every `swarm` node in the document. See **Swarm policy** below. |
| `model_settings` | object | no | `device`, `top_p` defaults for LLM nodes. |
| `settings` | object | no | Runtime limits, see below. |
| `abilities` | array | no | Explicitly granted tools. |
| `nodes` | array | yes | Flow nodes, at least one `start`. |
| `edges` | array | yes | Directed connections. |
| `trigger` | object | no | Informational (`manual`, `schedule`, `subagent`). |
| `schedule` | object | no | Durable automation schedule. |

### Settings

| Key | Default | Range | Meaning |
|---|---:|---:|---|
| `max_steps` | 100 | 1–1000 | Node executions allowed per run (up to 100000 in autonomous mode). |
| `timeout` | 120 | 1–3600 | Wall-clock seconds, excluding debug pauses (up to 604800 in autonomous mode). |
| `on_error` | `stop` | `stop`, `continue` | `continue` stores `{error, node}` and follows the first outgoing edge. |
| `max_output_chars` | 60000 | ≥ 1000 | Run history output truncation limit. |
| `autonomous` | `false` | boolean | Unattended long-run mode: AI agent nodes roll their iteration budget while work is progressing, confirm-gated abilities are auto-approved (hard denials still apply), `human` nodes use their default instead of waiting, and the longer step/time ranges above are allowed. |

### Run input contract

`input_schema` declares the shape of the value a run must receive. It uses the
same bounded JSON Schema subset as a `validate` node (see
[`validate`](#validate-structured-output-guardrail)), including its nesting and
size limits. When the field is absent or `{}`, every JSON value is accepted.

The schema is checked **before** the first node runs, for every entry point:
a manual run, a scheduled run (`schedule.input`), and a `subagent` or `foreach`
child call. Inputs are checked as received: a scalar run input is only wrapped
as `{"value": ...}` for templates after the contract passes. On a mismatch the
run does not start. When a schedule is enabled, its `input` is also checked
during document validation, so an unsatisfiable schedule is reported as a
warning (`field: "schedule"`) before it fires.

```json
"input_schema": {
  "type": "object",
  "required": ["message"],
  "properties": {
    "message": {"type": "string", "minLength": 1},
    "priority": {"enum": ["normal", "urgent"]}
  },
  "additionalProperties": false
}
```

In AMP, an input that fails the contract is rejected with HTTP 400,
`code: invalid_run_input`, and a `detail.issues` list using the same
`{path, rule, message}` shape as `validate`. An author can test a sample input
without starting a run by sending it as `input` to
`POST /api/agents/validate`. Invalid schemas are rejected when the document is
validated or saved, with `field: "input_schema"` on every issue.

### Swarm policy

The top-level `swarm` object is both the default and the security envelope for
every `swarm` node. A node may narrow it, never widen it.

| Key | Default | Range | Meaning |
|---|---:|---:|---|
| `max_agents` | 16 | 1–64 | Members in one swarm. The leader chooses the team; the runtime meters concurrent model and tool calls separately. |
| `max_steps` | 8 | 1–24 | Model rounds per member per phase. |
| `max_rounds` | 2 | 0–4 | Feedback rounds available to a node. |
| `max_seconds` | 300 | 10–3600 | Active time for one swarm node. |
| `max_messages` | 200 | 0–1000 | Total IPC messages in one swarm. |
| `max_message_chars` | 4000 | 200–20000 | Characters in one message. |
| `max_memory_entries` | 120 | 0–1000 | Shared-blackboard keys. |
| `max_memory_chars` | 8000 | 200–100000 | Serialized size of one memory value. |
| `max_context_chars` | 400000 | 0–2000000 | Run-wide extra prompt characters members may borrow; `0` disables dynamic context. |
| `max_model_concurrency` | 32 | 1–64 | Concurrent provider calls across the whole swarm. Agents beyond this run in parallel but queue their model turns. |
| `max_tool_concurrency` | 64 | 1–128 | Concurrent tool executions across the whole swarm. |
| `max_agent_context_chars` | 96000 | 0–500000 | Most extra context one member may hold at once. |
| `max_context_item_chars` | 32000 | 500–200000 | Largest slice one context request may return. |
| `allow_write` | `false` | bool | Members may use write-like tools. |
| `allow_ipc` | `true` | bool | Members may message each other. |
| `shared_memory` | `true` | bool | Members may use the blackboard. |

A `swarm` node with `write: true` is rejected unless `allow_write` is true.

---

## 2. Nodes

Every node has:

```json
{"id": "unique-node-id", "type": "llm", "label": "Human label", "x": 320, "y": 140, "data": {}}
```

`x` and `y` are designer coordinates; the runtime ignores them. `data` is
type-specific. Unknown top-level node keys are ignored.

### Node types

| Type | Category | Purpose | `data` |
|---|---|---|---|
| `start` | trigger | Exactly one per agent. Receives the run input as `input`. | `{}` |
| `end` | output | Finishes the run. | `{"output": "<template>"}` |
| `llm` | intelligence | Calls a model once. | `model`, `system`, `prompt`, `format` (`text`/`json`), `temperature`, `max_tokens`, `fallback_model` |
| `agent` | intelligence | **AI agent** (1.1): a model that chooses abilities itself until it has an answer. | `model`, `system`, `goal`, `abilities` (ids; empty = all granted), `max_iterations` (1–40), `temperature`, `max_tokens`, `fallback_model` |
| `swarm` | intelligence | **Agent swarm** (1.4): a leader model plans a team, members work, talk, remember and review, then the leader synthesises. | `model`, `leader_model`, `system`, `goal`, `agents`, `tools`, `strategy`, `rounds`, `max_agents`, `max_steps`, `max_seconds`, `checks`, `write`, `memory`, `ipc` |
| `tool` | action | Executes a granted ability. | `ability` (ability id), `input` (template/JSON) |
| `condition` | logic | Boolean branch. | `{"expression": "<safe expression>"}` |
| `assert` | logic | **Assert** (1.7): fail the run when a safe expression is false; a guardrail for a contract. | `expression`, `message` (template; `{{ expression }}` and `{{ value }}` are available) |
| `validate` | logic | **Validate JSON** (1.7): check a value against the bounded schema subset, then stop or warn. | `target` (template; empty = `last`), `schema`, `mode` (`fail`/`warn`) |
| `transform` | logic | Render or assign variables. | `template`, `format` (`text`/`json`), `assign` |
| `delay` | flow | Wait 0–300 seconds. | `{"seconds": 2}` |
| `human` | flow | **Human input** (1.1): pause until a person approves or answers. | `prompt`, `kind` (`approve`/`text`/`choice`), `choices`, `default`, `timeout` (0–86400 s, 0 = forever) |
| `subagent` | action | Run another agent (max depth 3). | `agent`, `input` |
| `foreach` | flow | **For each** (1.1): run another agent once per list item, in order. | `items` (template → list), `agent`, `input` (`{{ item }}`, `{{ index }}`), `max_items` (1–200) |
| `memory` | action | Persistent per-agent key/value memory. | `action` (`set`/`get`/`list`/`delete`), `key`, `value` |
| `note` | annotation | Designer note; passes `last` through. | `{"text": "..."}` |

Any node may include `"retry": 0..5` and `"retry_delay": seconds` in `data`.
Retries run the same node again before the error policy applies.

The live schema — every type with its label, icon, field definitions and
default `data` — is served by `GET /api/agents/protocol` (`node_types`,
`common_fields`). Designers and LLM authors should read it instead of
hardcoding this table.

#### `agent`: an LLM that uses abilities on its own

The node gives a chat model the granted abilities as tools and loops: the model
answers with a tool call, the runtime executes the ability and returns the
result, and so on until the model answers with a final result or
`max_iterations` is reached. The protocol is plain chat, so it works with any
model in the library:

```json
{"tool": "<ability id>", "input": {"<key>": "<value>"}}
{"calls": [{"tool": "<id>", "input": {}}, {"tool": "<id>", "input": {}}]}
{"plan": [{"text": "<step>", "status": "pending|active|done"}]}
{"final": "<the complete answer>"}
```

The runtime also accepts DeepSeek's DSML `<invoke>` markup and provider-native
function calls. Native definitions are derived from the ability's `params`;
provider-safe aliases (`file_read`) are translated back to the ability id. A
prompted reply may also use the provider's own `{"tool_calls": [...]}` or
`{"function_call": ...}` envelope; JSON-string arguments are decoded.
Every spelling produces the same `tool_call` and `tool_result` events and obeys
the same allow-list, write scope and sandbox. An endpoint that rejects native
tools falls back to the prompted JSON form.

A `calls` array runs several tools in order and returns all observations in one
message. A reply that contains only two or more tool-call objects as siblings is
also treated as a batch, so a model that omits the `calls` envelope does not lose
the earlier call; prose or quoted JSON still keeps the last-action rule. A `plan`
updates `events` (type `plan`) without ending the loop. A reply
that is not such an object is taken as the final answer. An unknown, disabled or
failing tool is reported back to the model, which may recover. All sandbox rules
of §5 apply to every call.

AML 1.2 raises the tool-round limit to 40 and adds the coding abilities below,
so an `agent` node can inspect, edit and verify a project directly.

Both `llm` and `agent` nodes accept `fallback_model`. If the main model call
fails, the runtime logs the failure and retries that call with the fallback; an
agent node keeps using the fallback for its remaining tool rounds. An empty
fallback, or one equal to the main model, is ignored and reported as a warning.

#### `swarm`: a leader-led team of agents

A `swarm` node runs one bounded, leader-driven run. A leader model reads the
goal and plans the team; members work in parallel (or in a pipeline), exchange
addressed messages, share a run-scoped blackboard, and — when feedback rounds
are configured — review and revise each other's work. The leader synthesises
the final answer. The leader may be a different model (`leader_model`).

```json
{
  "id": "team",
  "type": "swarm",
  "label": "Research team",
  "data": {
    "model": "",
    "goal": "{{ input.message }}",
    "criteria": "Every claim cites a file path.\nThe answer states what was not verified.",
    "system": "Prefer primary sources and quote exact paths.",
    "agents": [
      {"id": "reader", "label": "Reader", "role": "investigator",
       "task": "Read the affected module", "tools": ["read", "search"],
       "writes": [], "plan": ["Locate the entry point", "Collect evidence"]},
      {"id": "checker", "label": "Checker", "role": "verifier",
       "task": "Check the tests and call sites", "read_only": true,
       "depends_on": ["reader"]}
    ],
    "tools": [],
    "strategy": "peer_review",
    "rounds": 1,
    "effort": "high",
    "adaptive_effort": true,
    "reflection": true,
    "max_agents": 16,
    "max_steps": 6,
    "max_seconds": 240,
    "write": false,
    "memory": true,
    "ipc": true
  }
}
```

| Key | Default | Meaning |
|---|---:|---|
| `model` | agent model | Model for members. |
| `leader_model` | `model` | Model for the leader. |
| `goal` | `last` | Task for the whole swarm. |
| `criteria` | – | Optional acceptance checks, one per line. The leader must verify them in the final answer; empty lets it derive testable criteria from the goal. |
| `system` | – | Extra instructions shared by every member. |
| `agents` | `[]` | Optional `[{id, label, role, lead, task, instruction, description, model, effort, fast, deny_tools, tools, writes, read_only, context_chars, depends_on, plan}]`. `lead` groups a subagent under a team lead without changing dependency order. `deny_tools` removes granted abilities per member (`["*"]` removes all); `model`, `effort` and `fast` override the model call for that member. Empty lets the leader choose the team, its plans and dependencies. A writing member needs a `writes` scope; omit it to keep that member read-only. |
| `delegate` | inferred | Optional boolean or empty string. `true` runs the first supplied member as a delegation with no leader plan, review loop or synthesis; `false` keeps leader planning; `""` (or omitted) infers: one supplied member with the `auto` strategy delegates, several members form a team. Discovery exposes this as a tri-state select. |
| `tools` | all granted | Ability ids members may use. `[]` means every granted ability. |
| `strategy` | `auto` | `auto`, `map_reduce`, `peer_review`, `debate` or `pipeline`. |
| `rounds` | `1` | Peer-review/revision rounds, 0–4. The leader may choose fewer, never more. Each round reviews then revises. |
| `effort` | `""` | `low`, `medium`, `high` or empty (provider default). Sent as `reasoning_effort` where the endpoint supports it, for planning, member work, review decisions and synthesis. |
| `adaptive_effort` | `true` | Spend the configured effort on the first turn and the final answer; routine tool loops and peer reviews use low effort. `false` sends the configured level on every turn. |
| `reflection` | `true` | Ask a member once to finish or justify open plan steps before it returns its answer. |
| `max_agents` | `16` | Team size, 1–64. |
| `max_steps` | `6` | Model rounds per member per phase, 1–12. |
| `max_seconds` | `240` | Active time budget, 10–1800. |
| `checks` | `[]` | Up to 6 verification commands (for example `python -m pytest -q`). After a write phase the coordinator runs up to 3 of them, records each result, emits `swarm_verify`, turns a failure into a mission gap and an unmet criterion, and puts the failure in the synthesis. Empty lets the runtime detect test/lint/build commands from the project when a `shell.exec` or `env.run` tool is granted. |
| `write` | `false` | Members may use write-like tools. Requires top-level `swarm.allow_write`. |
| `memory` | `true` | Shared blackboard. |
| `ipc` | `true` | Agent-to-agent messages. |

The team shape is the leader's decision, using the goal and any `agents` the
caller supplied. A single supplied member with the `auto` strategy is a
delegation: the worker runs directly and its answer is the node output, with no
leader planning, review loop or synthesis. Two or more members start a team.
Explicit member tasks win; the leader can add roles, tools, write scopes, plans
and extra members up to `max_agents`. An explicit `agents` list may hold up to
64 entries. A `lead` field groups a subagent under a
coordinator for prompts, review assignment and the UI; it is not a dependency
edge, so a lead and its subagents run in the same wave unless `depends_on`
requests a hand-off. A team lead reviews its own subagents first in a feedback
round, and up to half of the review slots are reserved for team leads so a
leader's cross-team picks cannot crowd them out. The mission graph records the
team `spawns` edge. `depends_on` turns
the team into a small DAG: members whose dependencies are still running wait,
and each dependency wave runs concurrently. Unknown ids, self-dependencies and
cycles are removed by the coordinator with a warning. `strategy: "pipeline"`
runs members in dependency order and gives each one the previous outputs; every
other strategy uses dependency waves (members without dependencies start
together).

**Leader protocol.** The leader answers with one JSON object per phase:

```json
{"strategy": "map_reduce|peer_review|debate|pipeline", "rounds": 0,
 "success_criteria": ["testable check"],
 "agents": [{"id": "...", "label": "...", "role": "...", "lead": "<team lead id>",
              "task": "...",
              "instruction": "...", "tools": ["ability-id"], "writes": ["src/"],
              "read_only": true, "context_chars": 16000,
              "depends_on": ["<member-id>"],
              "plan": [{"text": "<step>", "status": "pending|active|done"}]}],
 "notes": "..."}

{"reviews": [{"reviewer": "member-id", "target": "member-id", "focus": "..."}],
 "reason": "..."}

{"continue": true, "reason": "...", "gaps": ["unmet requirement"]}

{"final": "...", "summary": "...", "warnings": [],
 "unmet_criteria": ["criterion without evidence"], "confidence": 0.0}
```

**Member protocol.** A member answers with one JSON object per turn; a plain
reply becomes its final answer. Actions may be supplied together in an
`actions` array or as top-level keys:

```json
{"tool": "<ability id>", "input": {"<key>": "<value>"}}
{"calls": [{"tool": "...", "input": {...}}]}
{"say": {"to": "leader|all|<member-id>", "kind": "message|request|response|review|feedback|status|handoff",
         "text": "...", "reply_to": "<message id, optional>"}}
{"memory": {"action": "set|get|list|delete", "key": "finding.x", "value": {"ok": true},
            "note": "why it matters"}}
{"plan": [{"text": "<step>", "status": "pending|active|done"}]}
{"context": {"action": "get|find|release|status", "handle": "ctx-…",
             "key": "finding.x", "peer": "<member-id>", "query": "<text>",
             "chars": 8000, "offset": 0}}
{"review": {"target": "<member-id>", "score": 1-5, "strengths": [], "issues": [],
             "suggestions": [], "summary": "..."}}
{"final": "<complete findings>"}
```

A member sees its unread messages, a compact blackboard digest, its own peer-results
digest, its current plan, the leader's success criteria, the leader's per-member
instruction (if any), and the tools it was assigned before every model round. A
malformed turn is reported back with the expected shape, so a small model can
recover. The leader's `rounds` choice is capped by the node's `rounds` value.

**Planning and reflection.** A member's `plan` action replaces its plan, is
persisted in the snapshot and result, and may contain at most 12 steps; if a
model marks several active steps, only the first stays active. The plan is
included in every following prompt. When `reflection` is true and a member is
about to finish with open steps, the coordinator asks it once to complete them
or state why they are unnecessary. If it still finishes, the run records a
warning. The leader's plan seeds the team's starting plans on the blackboard.

**Tool grants.** The runtime never offers a tool the node did not grant. A member
that names any retrieval tool receives the whole retrieval family
(`web.search`, `news.headlines`, `http.fetch`, `browser.fetch`) when those
abilities are available, so an empty or blocked feed has a fallback. A task that asks for a
file or a blackboard hand-off receives `file.write` when the swarm allows writes
and the member has a write scope (or the server grants OS access); the executor
still enforces the scope on every write. `tools: ["*"]` on a member grants every
tool the node was given, an omitted list does the same, and `tools: ["none"]`
grants no tools to a member that only reasons over the briefing.

**Tool reliability.** A read-only call whose failure looks temporary (timeout,
connection reset, rate limit, 5xx) is retried once with a status event and the
attempt count in `swarm_agent_tool`. Writes are never retried automatically,
because a timed-out write may already have landed. Deterministic failures
(missing path, sandbox denial, invalid input, unknown tool) return immediately
with a short next-action hint; an unknown tool id is matched to the closest
granted id when one is unambiguous. Repeated identical calls earn a hint after
the third attempt. Every member reports `tool_calls`, `tool_failures` and
`tool_retries`, and the same retry/hint rules apply to an `agent` node.

**Shared knowledge.** Before the work phase the runtime seeds the blackboard with
`swarm.goal` and `swarm.plan` (strategy, rounds, success criteria and a compact
team snapshot: id, label, lead and, while it fits, role, dependencies and task),
authored by `leader`. A large team is progressively compacted to stay inside
`max_memory_chars`; if the entry had to shrink, the run records a warning.
When a member finishes a work or
revision phase its result is written to `result.<member-id>` (label, role, score,
version, summary and output) as that member, so peers never need to ask for it.
Member and reviewer prompts include a short peer-results digest
(`label (id, role, vN, score S): output`) and a bounded team directory: the
member's own lead and subagents first, then a sample of peers, with the rest
summarised by count. Long values remain on the blackboard and are read with
`memory get`. These
writes count against `max_memory_entries`; when the board is full, automatic
writes are skipped and the run continues. Duplicate plan tasks (case- and
whitespace-insensitive) are dropped with a warning so two members never do the
same work.

**Dynamic context.** Context is a shared, run-wide resource. Each member starts
with `max_prompt_chars` and may borrow extra characters from a pool of
`max_context_chars` (no member holds more than `max_agent_context_chars`). A
borrowed grant is released when its phase ends, so idle or finished members stop
consuming space and another member can use it. A prompt is also capped by the
selected model's real context window (when the gateway reports one), so a grant
cannot push a request past what the model accepts.

Truncation is loss-free. Long tool results, peer results and compacted turns are
stored under `ctx-…` handles; the prompt shows a preview plus the handle. A
member reads a stored item, a blackboard key or another member's complete result
with the `context` action:

```json
{"context": {"action": "get", "handle": "ctx-1a2b3c4d5e", "chars": 8000, "offset": 0}}
{"context": {"action": "get", "key": "finding.hot-loop", "chars": 12000}}
{"context": {"action": "get", "peer": "profiler", "chars": 8000}}
{"context": {"action": "find", "query": "retry helper"}}
{"context": {"action": "status"}}  or  {"context": {"action": "release"}}
```

A request is granted only while the pool has free space; the reply reports the
exact granted slice, the total size and the offset to request next, or an
actionable used/free report when it cannot grant anything. Compaction keeps a
ledger message naming the handles for the turns it removed, so a long coding run
can still recall an earlier path or tool output instead of guessing. The leader
may pre-allocate `context_chars` in a plan for a member that must read unusually
long files or logs.

**Dynamic step budget.** A member that is still gathering evidence when it
reaches `max_steps` gets one bounded extension (half the original budget, at most
8 extra rounds and never above 24) provided it has collected at least one
observation. The extension is announced with `swarm_agent_status` and recorded in
`warnings`; a model that only loops errors does not receive it. A one-round
budget is never extended. `max_seconds` still bounds the run.

**Feedback loop.** With `rounds > 0` the leader assigns peer reviews (or a
safe ring if the model returns no valid assignment). Reviewers may use read-only
tools to verify a claim, then record a score, issues and concrete suggestions.
Those reviews are delivered to the target over IPC and stored in the blackboard.
The target revises its work in the next phase, incrementing its output version.
Between rounds the leader decides whether another round would help; the loop
stops at `rounds`, on the leader's decision, or when no review was produced.
A review that fails is recorded in `warnings` and never discards the member's
already completed work; a reviewer that names the wrong target is corrected to
its assignment and asked to retry.

**Security.** IPC and memory are private to one swarm run. There is no network
transport, no global registry and no delivery across runs; recipients, message
kinds, sizes, per-sender quotas, `reply_to` links and memory keys are checked.
Messages are data and never become tool calls. Members can use only their
assigned abilities; when writes are enabled, write calls are serialized and a
member's `writes` prefixes are enforced before the sandbox runs. A member with
no `writes` scope is read-only unless it explicitly sets `read_only: false` or
the server grants OS access to that writing run; `writes: ["*"]` grants
unrestricted sandbox writes. A member with
a write scope cannot use `shell.exec`, because a command cannot be constrained
to that scope. The time budget is checked before every model and tool call, and
the run stops waiting at the deadline even when a backend ignores cancellation;
unfinished members are finalised in the result. An empty model reply is retried
once before it fails a member step or a leader step.

#### `assert`: a contract that stops a bad run

An `assert` node evaluates its `expression` with the same safe expression
language as a condition. A truthy result passes the previous output through as
`{ok: true, value, expression}`. A false result fails the node with
`Assertion failed at <node>: <message>`; the message is a template and may use
`{{ expression }}` and `{{ value }}`. The normal `retry` policy and
top-level `on_error` setting still apply.

```json
{
  "id": "has-sources",
  "type": "assert",
  "data": {
    "expression": "contains(lower(last.text), 'sources')",
    "message": "The report must include a Sources section"
  }
}
```

#### `validate`: structured-output guardrail

A `validate` node checks `target` (or `last` when the target is empty) against a
bounded JSON Schema subset. The supported keywords are `type`, `required`,
`properties`, `additionalProperties` (boolean), `items`, `enum`, `const`,
`anyOf`, `minimum`, `maximum`, `minLength`, `maxLength`, `minItems`, `maxItems`
and `pattern`. Unknown keywords are validation errors rather than silently
ignored constraints.

`mode: "fail"` fails the node with up to five `path: message` details.
`mode: "warn"` continues and returns `{valid, errors, value, mode}`, so a
condition can branch on `nodes.<id>.valid`. Every execution emits a
`validation` run event with the error list bounded for the stream.

```json
{
  "id": "check-report",
  "type": "validate",
  "data": {
    "target": "{{ nodes.report.json }}",
    "mode": "fail",
    "schema": {
      "type": "object",
      "required": ["title", "items"],
      "properties": {
        "title": {"type": "string", "minLength": 3},
        "items": {"type": "array", "minItems": 1, "items": {"type": "string"}}
      },
      "additionalProperties": false
    }
  }
}
```

#### `human`: wait for a person

The run reports `status: "paused"` with `awaiting_input` set until someone
answers through `POST /api/agents/runs/{run_id}/input`. The wait does not count
toward `settings.timeout`. When `timeout` elapses the node uses `default`, or
fails if there is none. In test mode or autonomous mode it never waits: it uses
`default`, else `true` / the first choice / an empty string.

### Node output and state

The interpreter keeps a context available to every template:

```json
{
  "input": "<the run input>",
  "vars": {"<name>": "<value>", "...": "..."},
  "last": "<previous node output>",
  "nodes": {"<node-id>": "<that node's output>", "...": "..."},
  "agent": {"id": "...", "name": "...", "model": "..."},
  "run": {"id": "...", "trigger": "manual", "dry_run": false},
  "now": "2026-01-01T09:00:00"
}
```

If the run input is not an object, it is wrapped as `{"value": <input>}`.

Node outputs:

- `start`: the run input.
- `llm`: `{"text", "model", "usage", "elapsed", "prompt_format"}`. With `format: "json"`, the parsed value is also returned as `json`; a reply with no JSON value fails the node with an actionable error.
- `agent`: `{"text", "iterations", "steps": [{"iteration", "ability", "input", "output" | "error"}], "model", "usage", "exhausted"}`.
- `swarm`: `{"ok", "swarm", "final", "summary", "text", "strategy", "round", "phase", "agents", "completed", "failed", "messages", "reviews", "blackboard", "context", "context_items", "context_handles", "changed_files", "success_criteria", "unmet_criteria", "gaps", "usage", "warnings", "elapsed"}`. `text` is the leader's synthesised answer, suitable for an `end` node. `success_criteria` lists the caller's and leader's checks; `unmet_criteria` and `gaps` report what the leader could not verify. `context` reports the pool capacity, used and free characters plus each member's grant; `context_handles` lists recent temporary handles by label and size.
- `tool`: the ability result (for example `{"status", "headers", "body", "json"}` from `http.fetch`).
- `condition`: `{"result": true|false, "value", "expression"}`.
- `assert`: `{"ok": true, "value", "expression"}`; a false assertion fails the node with the rendered message.
- `validate`: `{"valid", "errors": [{"path", "rule", "message"}], "value", "mode"}`; conditions can branch on `valid` in warn mode.
- `transform`: `{"value", "assigned"}`.
- `delay`: `{"delayed": seconds, "dry_run": bool}`.
- `memory`: `{"key", "value", ...}` or `{"keys", "values"}`.
- `human`: `{"value", "text", "timed_out"}` plus `"approved": bool` for `kind: "approve"`.
- `subagent`: the child agent's final output.
- `foreach`: `{"items": [child outputs], "count", "truncated"}`.
- `end`: `{"output": rendered-output}`; the run result is the unwrapped `output`.

---

## 3. Edges and branching

```json
{"from": "source-id", "to": "target-id", "when": "always"}
```

- `when` is `always` (default), `true`, or `false`.
- Ordinary nodes follow their first outgoing edge. Additional outgoing edges are
  never followed; validation warns about them.
- A `condition` node chooses the edge whose `when` matches the boolean result.
  If no matching branch exists but an `always` edge exists, that edge is used;
  otherwise the run fails with an actionable error.
- Cycles are allowed and bounded by `settings.max_steps`.
- Exactly one edge is followed per visited node. Parallel fan-out is not part of
  AML; use a sequence, a `subagent`, or `foreach` instead.

---

## 4. Templates and expressions

Template placeholders use `{{ ... }}`.

- If the whole string is one placeholder (`"{{ nodes.summary.text }}"`), the
  native value is returned (object, list, number, bool).
- Mixed text (`"Report: {{ last }}"`) interpolates stringified values. Several
  placeholders in one string are evaluated independently.
- `vars.<name>` is available from the first node and starts with the document's
  top-level `vars` object.
- `null` stringifies to empty, booleans to `true`/`false`, objects to JSON.

### Safe expression language

Conditions and templates use a sandboxed expression subset. There is no
`eval`, attribute access to arbitrary Python objects, imports, or I/O.

Supported syntax: constants, names from the context, lists, tuples, dicts,
subscripts/slices, unary `not`/`-`/`+`, arithmetic `+ - * / // % **`
(exponent limited), comparisons, `and`/`or`, and `x if test else y`.
`and`/`or` short-circuit and return the deciding operand, as in Python, so
`{{ input.name or 'anonymous' }}` yields the name or the fallback.

Names: `input`, `vars`, `last`, `nodes`, `agent`, `run`, `now`, `true`,
`false`, `null`.

Helpers:

| Helper | Meaning |
|---|---|
| `contains(value, needle)` | substring test |
| `startswith(value, prefix)` / `endswith(value, suffix)` | string prefix/suffix |
| `lower`, `upper`, `trim` | string transforms |
| `split(value, sep?)`, `join(values, sep?)` | string/list conversion |
| `len(value)` / `length(value)` | size |
| `str`, `int`, `float`, `bool`, `json`, `dumps` | conversion |
| `coalesce(a, b, ...)` | first non-empty value |
| `matches(value, regex)` | regular-expression search |
| `get(value, "a.b.c", default)` | dotted lookup |
| `now()`, `today()` | local time helpers |
| `min`, `max`, `round`, `abs`, `floor`, `ceil` | arithmetic helpers |

Safe methods: string methods `lower`, `upper`, `strip`, `lstrip`, `rstrip`,
`startswith`, `endswith`, `split`, `replace`, `find`, `count`, `join`; dict
methods `get`, `keys`, `values`, `items`; list methods `count`, `index`.

Examples:

```text
contains(lower(nodes.classify.text), 'urgent')
nodes.fetch.json.hits[0].title
input.message if input.message else 'empty request'
len(nodes.list.files) > 3 and not vars.paused
```

---

## 5. Abilities

Abilities are **granted** on the agent document and referenced by node `data.ability`.
A node cannot use an ability that is not listed. `enabled: false` disables it.

Before an ability runs, its required input keys are checked against the merged
grant configuration and call input. A `file.write` therefore cannot blank a file
because `content` was omitted; an explicit empty `content`, or an empty
`file.edit` replacement `new`, is accepted as intentional. Native tool schemas
use each ability's real required keys and leave free-form `json` parameters
unconstrained, so an array input such as `sqlite.query.params` is valid.

```json
{"id": "fetch", "type": "http.fetch", "label": "Fetch", "enabled": true,
 "config": {"method": "GET", "timeout": 15, "allow_private": false}}
```

| Type | Config | Output |
|---|---|---|
| `http.fetch` | `url` or node input, `method`, `headers`, `body`, `timeout`, `allow_private`, `extract` (`raw`/`text`), `max_chars` | `status`, `headers`, `body`, `json` when parseable; with `extract: "text"`, `text` (readable text, HTML stripped) replaces `body` |
| `download.fetch` | `url`, `path` (file or folder), `connections` (1–16), `tool` (`auto`/`builtin`/`aria2c`/`axel`/`lftp`/`bits`/`powershell`/`curl`/`wget`/`wget2`/`bitsadmin`/`certutil`), `sha256`, `expected_bytes`, `resume`, `overwrite`, `timeout`, `probe` | `path`, `bytes`, `sha256`, `tool`, `parallel`, `native`, `platform`, `connections`, `ranges`, `resumed`, `verified`, `seconds`, `url`, `content_type`, and the help-derived `command` when a native tool ran; a checksum mismatch removes the file |
| `news.headlines` | `url` (empty = Google News), `query`, `source` (`auto`/`google`/`bing`), `region`, `language`, `date`, `limit` (1–50), `include_summary`, `timeout` | `url`, `source_used`, `feed_title`, `items[{title, link, source, published, date}]`, `count`, `total`, `date_matched`, `latest_date`, `dates`, `note`; `auto` tries Google News then Bing News. Compatibility feed-only path; prefer `web.search` for combined results |
| `web.search` | `query`, `source` (`auto`/`all`/`web`/`news`, a provider id such as `wikipedia`/`hackernews`/`arxiv`/`bbc`, a group such as `india`/`world`/`tech`/`academic`/`developer`, or a comma-separated list of those), `scope` (`auto`/`all`/`web`/`news`), `url` (custom RSS/Atom feed), `region`, `language`, `date`, `since`, `until`, `recency` (`24h`, `7d`, `2w`, `1m`, `1y`, `today`/`week`/`month`/`year`), `domains` (include host names; subdomains match), `exclude_domains`, `limit` (1–50), `offset` (0–1,000), `sort` (`provider`/`relevance`/`newest`), `max_per_domain` (0–50, 0 = unlimited), `fetch_pages` (0–5), `max_page_chars` (200–20,000, default 4,000), `include_summary`, `timeout` | `ok`, `query`, `as_of`, `source_used`, `providers_used`, `providers_tried`, `fallbacks`, `feed_title`, `results[{title, url, snippet?, source, published?, date?, kind, provider, score, rank, ref, content?, content_chars?, content_truncated?, content_type?, content_error?}]`, `count`, `total`, `truncated`, `offset`, `sort`, `domains`, `exclude_domains`, `max_per_domain`, `requested_date`, `date_matched`, `requested_since`, `requested_until`, `recency`, `date_range_matched`, `latest_date`, `dates`, `facets{domains, sources, providers, kinds}`, `pages_requested?`, `pages_fetched?`, `page_failures?`, `note`; built-in providers cover general web (Bing, DuckDuckGo, Mojeek, Wikipedia, Hacker News), developer/reference (GitHub repositories and issues, Stack Overflow, Reddit), academic (arXiv, Crossref, OpenAlex, PubMed, Semantic Scholar) and RSS news (Google News, Bing News, Yahoo News, BBC, CNN, NPR, Guardian, Al Jazeera, France 24, DW, Sky News, CNBC, TechCrunch, The Verge, Wired, Ars Technica, MIT Technology Review, Hacker News RSS, The Hindu, Times of India, Indian Express, NDTV, Hindustan Times, Mint, Economic Times, Firstpost, Reddit r/news, ScienceDaily, NASA, Nature, ESPN); merges web and news providers, deduplicates URLs, falls back per family and reports partial provider failures instead of failing when results arrived |
| `browser.fetch` | `url`, `timeout`, `max_chars`, `include_links`, `include_forms`, `include_aria`, `include_headings`, `include_meta`, `include_frames`, `include_console`, `include_network`, `include_errors`, `include_selection`, `console_limit`, `network_limit` | `title`, `text`, `chars`, `truncated`, `links`, `forms`, `aria?`, `headings?`, `meta?`/`lang?`, `frames?`/`frame_count?`, `console?`/`dialogs?`/`downloads?`, `network?`/`network_total?`, `page_errors?`, `selection?`/`active?`/`scroll?`/`viewport?`, `engine`; renders JavaScript in Playwright or a Chromium binary and requires OS access. In the panel, console/network/error collections come from the shared session's bounded telemetry with sensitive headers redacted |
| `browser.act` | `url`, `actions` (up to 20 objects: `click`, `dblclick`, `rightclick`, `fill`, `clear`, `type`, `press`, `key_down`, `key_up`, `select`, `check`, `uncheck`, `hover`, `drag`, `mouse_move`, `mouse_click`, `mouse_down`, `mouse_up`, `wait`, `wait_for`, `wait_for_text`, `wait_for_url`, `wait_for_load_state`, `wait_for_function`, `scroll`, `goto`, `reload`, `back`, `forward`, `upload`, `download`, `focus`, `blur`), `timeout`, `max_chars`, inspection `include_*` flags, `screenshot`, `screenshot_path`, `full_page` | `url`, `title`, `text`, optional inspection collections, `actions[{index, type, ok, error?, path?, suggested_filename?}]`, optional `screenshot`; requires Playwright and OS access, and a route guard aborts private-address requests made by page JavaScript; `download` saves inside the sandbox |
| `browser.dom` | `action` (`query`, `count`, `exists`, `text`, `text_content`, `html`, `outer_html`, `attribute`, `value`, `bbox`, `computed`, `role`, `accessible_name`, `visible`, `enabled`, `checked`, `focused`, `set_text`, `set_html`, `insert_html`, `set_attribute`, `remove_attribute`, `fill`, `clear`, `type`, `press`, `select`, `check`, `uncheck`, `click`, `dblclick`, `rightclick`, `hover`, `focus`, `blur`, `scroll_into_view`, `remove`, `wait_for`), `selector`, `value`, `attribute`, `all`, `html_position`, `state`, `url`, `max_chars`, `timeout` | `action`, `selector`, `count`, `total`, `matches[{index, ok, tag?, id?, classes?, text?, html?, attributes?, bbox?, value?, role?, name?, styles?, error?}]`, `truncated`, `url`, `title`; `count`/`exists` add a scalar `value`; `wait_for` accepts `state` (`visible`, `hidden`, `attached`, `detached`); requires the IDE browser panel or a host that provides one, and OS access |
| `browser.eval` | `expression` (JavaScript), `arg` (optional JSON argument), `url`, `max_chars`, `timeout` | `result` (JSON or a bounded string preview), `chars`, `truncated`, `url`, `title`; promises are awaited; executes in the authenticated page and requires OS access |
| `browser.context` | `action` (`info`, `open`, `switch`, `close`, `viewport`, `headers`, `offline`, `media`, `geolocation`, `permissions`, `timezone`, `route`, `routes`, `unroute`, `network`, `console`, `performance`, `frames`, `dialog`, `clear_logs`), `index`, `url`, `width`, `height`, `headers`, `offline`, `color_scheme`, `reduced_motion`, `forced_colors`, `contrast`, `media`, `pattern`, `kind`, `status`, `body`, `content_type`, `delay_ms`, `latitude`, `longitude`, `accuracy`, `timezone`, `permission`, `origin`, `accept`, `prompt_text`, `method`, `type`, `query`, `limit`, `id`, `all`, `timeout` | `context{headless, profile, viewport, offline, header_names, user_agent, locale, timezone, timezone_override, permissions, permission_origin, dialog_policy, route_count, network_entries, console_messages, page_errors}`, `pages[{index, url, title, active}]`, `active`, `url`, `title`, plus `entries` for `network`, `messages`/`errors`/`dialogs`/`downloads` for `console`, `metrics`/`timing` for `performance`, `frames` for `frames`, `rule`/`rules`/`removed` for route management, and `cleared` for `clear_logs`; manages the shared panel's tabs, emulation, request rules, dialog policy and inspection logs |
| `browser.session` | `action` (`info`, `cookies`, `set_cookie`, `remove_cookie`, `clear_cookies`, `storage`, `set_storage`, `remove_storage`, `clear_storage`, `save`, `list`, `restore`, `delete`, `clear`), `kind` (`local`/`session`), `key`, `value`, `name`, `url`, `domain`, `path`, `same_site`, `http_only`, `secure`, `expires`, `snapshot`, `timeout` | Redacted cookie and storage metadata, counts, snapshot names and restore warnings; raw cookie/storage values are never returned. Snapshots are stored under the browser profile and require OS access |
| `image.inspect` | `path`, `ocr` | `format`, `width`, `height`, `mime`, `exif?`, `analysis`, `ocr?`; local image analysis with Pillow and Tesseract as optional extras |
| `vision.analyze` | `path`, `question`; author config `endpoint`, `model`, `api_key_env`, `detail`, `max_tokens`, `timeout` | `answer`, `model`, `host`, `has_api_key`, `usage`; sends one image to an author-configured OpenAI-compatible multimodal endpoint and requires OS access |
| `code.outline` | `path`, `max_symbols` | `language`, `engine` (`ast`/`regex`), `total_lines`, `symbols[{name, kind, line, end_line?, signature?, decorators?, doc?, depth}]`, `imports`, `truncated`, `parse_error?` |
| `code.symbols` | `query`, `path` (file or folder), `mode` (`definitions`/`references`), `kind` (function/class/method/type/...), `exact`, `regex`, `case_sensitive`, `max_results` (1–300) | `query`, `mode`, `path`, `count`, `files_scanned`, `truncated`, `engine`, `symbols[{path, name, kind, line, language, engine, end_line?, signature?, decorators?, doc?, depth?}]` in definitions mode or `matches[{path, line, column, text}]` in references mode, `hint?` |
| `code.verify` | `commands` (list of strings or argv lists), `path`, `venv`, `timeout` (total), `max_commands`, `fail_fast` | `ok`, `verified`, `passed`, `failed`, `unavailable`, `skipped`, `checks[{command, ok, returncode, timed_out, seconds, output, failures, unavailable?, reason?, install?}]`, `project`, `venv`, `python`, `python_version`, `timeout`, `hint`; commands run without a shell and use the project venv (including lane-named folders) |
| `file.inspect` | `path`, `preview_chars`, `max_entries`, `ocr` | `mime`, `kind`, `language`, `binary`, `encoding?`, `line_count?`, `preview?`, `structured?`, `entries?`, `tables?`, `width`/`height`, `exif?`, `analysis?`, `hex?`, `hint`; type-aware metadata for any file |
| `file.read` | `path`, `start_line`, `end_line` (default 200 lines), `max_chars` (200–20,000, default 3,600), `symbol` (a name from the outline), `ranges` (up to 12 disjoint `[start_line, end_line]` spans; mutually exclusive with `symbol`) | `path`, `content`, `start_line`, `end_line`, `total_lines` (null while streaming a large file), `ranges?` (when several spans were read), `truncated`, `bytes`, `sha256` (null while streaming); a directory returns `entries`, a binary file returns `binary: true`, and a large file returns `large_file: true` |
| `file.write` | `path`, `content`, `expected_sha256` | `path`, `bytes`, `written`, `sha256`; a mismatched expected hash refuses the write |
| `file.list` | `path`, `pattern`, `recursive`, `max_entries` | `path`, `pattern`, `entries[{path, type, bytes?, modified?}]`, `files[{name, bytes, modified, path}]`, `truncated` |
| `file.edit` | `path`, `old`, `new`, `replace_all`, `expected_sha256` | `path`, `replacements`, `bytes`, `changed`, `sha256`; the old text must be unique unless `replace_all`, a miss suggests the closest block, and a mismatched expected hash refuses the edit |
| `file.patch` | `diff` (unified diff with `---`/`+++` and `@@` hunks, up to 50 files) or `path` plus `edits` (`[{old, new, replace_all?}]`), `expected_sha256` (single-file only) | `files[{path, hunks, added, removed, changed, created, bytes, sha256, replacements?}]`, `file_count`, `hunks`, `added`, `removed`, `changed`, `changed_files`, and `path`/`sha256` for one file; every hunk is matched against the exact current text before an atomic write, hunks may not overlap, and creation needs `--- /dev/null`. Deletions and renames are refused |
| `file.move` | `from`, `to`, `overwrite` (default false) | `from`, `to`, `moved`, `kind`, `overwritten`, `changed`, `changed_files`, `removed_files`, `files?`, `files_truncated?`; moves or renames a file or folder inside the sandbox, refuses symlink sources, moving a folder into itself, and replacing an existing file without `overwrite` (folders are never replaced) |
| `file.copy` | `from`, `to`, `overwrite` (default false) | `from`, `to`, `copied`, `kind`, `files`, `bytes`, `overwritten?`, `skipped_symlinks?`, `changed_files`, `sha256?`; copies a file or folder inside the sandbox, skipping symlinks, bounded to 2,000 files and 100 MB, and refusing an existing folder destination |
| `file.search` | `query`, `regex` (default true; an invalid pattern is searched literally), `case_sensitive`, `include` (comma-separated globs), `max_results`, `context` (0–5 lines before/after each match), `files_only` | `query`, `matches[{path, line, text, before?, after?}]`, `files_scanned` (null when Git grep ran), `truncated`, `engine`, `context?`, `files?`/`file_count?`/`files_only?` with unique paths and match counts, `regex_fallback?`, `regex_error?` (the exact pattern error), `hint?` with an escaped example or `regex=false` |
| `file.tree` | `max_entries` (up to 20,000), `depth` | `entries[{path, type, bytes?}]`, `truncated`, `depth`; dependency folders are skipped |
| `file.delete` | `path` | `path`, `deleted` |
| `text.diff` | `left`, `right` (sandbox files) or `left_text`, `right_text`; `context` (0–10, default 3), `ignore_whitespace`, `max_chars` | `mode` (`files`/`text`), `left`, `right`, `identical`, `changed`, `similarity`, `added_lines`, `removed_lines`, `hunks`, `diff` (bounded unified diff), `truncated`, `left_bytes`, `right_bytes` |
| `json.query` | `path` or `data`, `query` (bounded path language: `.key`, `['key']`, `[n]`, `[*]`, slices, `..key`, filters `[?(@.field op literal)]`, or JSON Pointer `/a/b/0`), `format` (`auto`/`json`/`jsonl`), `limit` (1–5,000), `max_chars` | `source`, `format`, `query`, `count`, `matches[{path, value}]`, `truncated`, `values_truncated`, `first`, `hint?`; node, depth and value-size limits are enforced |
| `json.validate` | `path` or `data`, `schema` (object or JSON string) or `schema_path`, `format`, `max_errors` (1–50) | `source`, `mode`, `schema_source`, `schema_valid`, `schema_errors`, `valid`, `errors[{path, rule, message}]`, `error_count`, `errors_truncated`, `records`, `hint`; JSON Lines records are validated individually with `$[index]` paths |
| `archive.list` | `path`, `format?`, `limit` (1–10,000) | `path`, `format`, `entries[{name, type, size, compressed_size?, modified?, path?, unsafe?, suspicious?, encrypted?}]`, `count`, `total`, `truncated`, `uncompressed_bytes`, `warning?`, `hint?` |
| `archive.extract` | `path`, `destination` (default archive name without its suffix), `members` (names, folders or glob patterns), `overwrite`, `max_files` (1–2,000), `max_bytes` | `path`, `format`, `destination`, `extracted`, `files`, `directories`, `bytes`, `skipped[{name, reason}]`, `skipped_count`, `overwritten`, `changed`, `changed_files`; refuses traversal, absolute paths, links, devices, encrypted entries, oversized members and suspicious compression ratios |
| `archive.create` | `path`, `sources` (up to 200 files or folders), `format` (`zip`/`tar`/`tar.gz`/`tar.bz2`/`tar.xz`, or inferred), `base`, `overwrite` | `path`, `format`, `entries`, `files`, `source_bytes`, `bytes`, `sha256`, `created`, `overwritten`, `changed`, `changed_files`, `skipped[{path, reason}]`, `skipped_count`; writes to a temporary archive and replaces atomically |
| `code.diagnostics` | `path` (file, folder or empty) | `files_checked`, `files_skipped`, `files_unsupported`, `unsupported_extensions`, `supported_extensions`, `issues[{path, line, column, message, rule, severity}]`, `ok`, `note` (when nothing was checked); checks Python syntax (`.py`, `.pyw`) and JSON, plus optional pyflakes rules. `ok` is true only when at least one supported file was checked and no issues were found. |
| `sqlite.query` | `path`, `sql`, `params` (list or object), `max_rows`, `timeout`; ability config `write` (default false) | `columns`, `rows`, `row_count`, `truncated`, `changes`; one parameterized SQLite statement in the sandbox |
| `csv.read` | `path`, `delimiter`, `header` (default true), `max_rows`, `offset`, `columns` | `columns`, `rows` (objects), `row_count`, `truncated`, `offset?`, `available_columns?`, `missing_columns?`; CSV/TSV in the sandbox with column projection and row paging |
| `csv.write` | `path`, `rows` (list of objects or lists), `columns`, `delimiter`, `header` (default true), `append`, `expected_sha256` | `path`, `rows_written`, `columns`, `delimiter`, `header`, `append`, `bytes`, `sha256`, `changed`, `written?`, `changed_files?`; append preserves existing rows and requires matching columns, and writes are atomic |
| `git.inspect` | `action` (`status`/`diff`/`log`/`show`/`branches`), `path`, `ref` (for `show`), `staged`, `limit`, `max_chars` | Read-only `branch`/`files`/`diff`/`commits`/`text` (for `show`)/`branches[{name, current, hash, date, subject}]` for a Git repository inside the sandbox (git must be installed); every result carries `repository: true`, an empty repository's log returns `commits: []` with a hint, and `show` rejects option-like or invalid refs |
| `memory` | `action`, `key`, `value` | memory result |
| `math.eval` | `expression` | `expression`, `value` |
| `time.now` | – | `local`, `utc`, `epoch` |
| `time.calc` | `action` (`parse`/`add`/`diff`/`format`/`convert`), `value`, `start`, `end`, `amount`, `unit` (`seconds`/`minutes`/`hours`/`days`/`weeks`/`months`/`years`), `timezone` (IANA name or offset), `format` (strftime pattern) | Parse returns `iso`, `utc`, `epoch`, `timezone`, `utc_offset_seconds`, `date`, `time`, `has_time`, `weekday`, `weekday_number`, `day_of_year`; `add` returns the resulting fields with `amount`/`unit` (calendar months/year clamp the day); `diff` returns signed `total_seconds`, decomposed `days`/`hours`/`minutes`/`seconds`, totals and `calendar_days`; `format` returns `formatted`; `convert` returns the target timezone fields. Naive values are UTC unless `timezone` is set |
| `env.inspect` | `path`, `max_files` | `languages`, `kinds`, `manifests` (parsed name, dependencies and scripts), `commands` (install/test/lint/build/run), `test_frameworks`, `tests`, `files`, `entry_points`, `packages`, `venvs`, `toolchains`, `summary`, `visual` (platform, session, display, capture methods/tools, Pillow/OCR and vision configuration without secret values), `system` (bounded host summary, tool count and `system.inspect` hint); a bounded project survey |
| `env.create` | `kind` (`auto`/`python`/`node`), `path`, `python`, `install`, `upgrade_pip`, `timeout` | `venv` (`path`, `python`, `version`), `commands[{command, ok, returncode, output?}]`, `installed`; creates a venv with `python -m venv` or installs Node dependencies from the lockfile; requires OS access and only uses fixed argument lists |
| `env.run` | `command`, `venv`, `timeout` (1–600 s), `shell` | `command`, `venv`, `python`, `python_version`, `returncode`, `stdout`, `stderr`, `ok`, `timeout`, optional `timeout_requested`/`timeout_clamped`; detects a project venv at the workspace root, including lane-named folders such as `.venv-gil`, and runs with `VIRTUAL_ENV` and its scripts folder on PATH; a string is split with `shlex` unless `shell` is true; requires OS access |
| `system.inspect` | `section` (`overview`/`system`/`tools`/`flatpaks`/`all`), `query`, `limit` (1–500), `refresh` | Bounded host inventory: `system` (OS/distro, kernel, architecture, Python, CPU, memory, GPUs), `display` session (x11/wayland/macos/windows/headless), `tools` (`matches[{name, paths}]`, `matched`, `total`, `count`, `path_dirs`, `flatpak_export_dirs`, `truncated`), `flatpaks` (`available`, `apps`, `count`, `note`), overview counts, notable tools and a hint; reads every executable on PATH plus Flatpak export directories and installed Flatpak applications |
| `script.run` | `path`, optional `content`, `language` (`auto`/`python`/`shell`/`powershell`/`batch`/`node`/`typescript`/`ruby`/`perl`/`php`/`lua`/`r`/`julia`/`go`/`groovy`/`tcl`), `args` (list or quoted string), `cwd`, `venv` (`auto` or a relative path), `create_venv`, `requirements`, `packages` (validated pip specs), `timeout` (1–600 s) | `ok`, `language`, `path`, `command`, `interpreter`, `args`, `cwd`, `venv`, `created_venv`, `returncode`, `stdout`, `stderr`, `timed_out`, `timeout`, `elapsed`, `commands?`, `stdout_truncated?`/`stderr_truncated?`; writes the script atomically when `content` is given, infers the language from extension/shebang or defaults to Python, reuses an existing project venv (`.venv`, `venv`, `env`, lane-named), creates one on demand, installs from a requirements file or validated package list, and invokes the interpreter directly as argv (never through a shell); requires OS access |
| `shell.exec` | `command`, `cwd` (relative to the sandbox), `timeout` (1–600 s) | `command`, `cwd`, `venv`, `returncode`, `stdout`, `stderr`, `ok`, `timeout`, optional `timeout_requested`/`timeout_clamped`, `warning` when a `cd` failed; the project venv is put on PATH; the hardcoded denylist blocks catastrophic recursive deletes before the command runs |
| `ask_user` | `question`, `options` (a list of 2 to 4 concrete labels for an ambiguous, subjective or visual brief), `allow_free_text`, `timeout` | `question`, `selected` (the chosen label or free-text answer); an interactive client renders the question, a non-interactive run returns a clear error instead of guessing |

### Security model

- File abilities are sandboxed to `agent-workspace/files`. Absolute paths are
  allowed only when they resolve inside that directory. Path traversal and
  symlink escapes are rejected.
- `file.patch` matches every hunk against the exact current text before writing;
  all files are prepared in memory and written atomically, with rollback on a
  write failure. It refuses symlink paths, deletions, renames and traversal.
  `file.move` and `file.copy` stay inside the sandbox, refuse symlink sources and
  never overwrite existing files unless `overwrite` is true; directory copy is
  bounded and skips symlinks. `csv.write` rewrites atomically and supports an
  `expected_sha256` guard.
- `archive.extract` and `archive.create` use bounded entry, member and byte
  limits. Extraction rejects absolute paths and `..` traversal, skips symlinks,
  hardlinks, devices and encrypted entries, refuses a suspicious compression
  ratio, checks every target against the sandbox and never overwrites an existing
  file unless `overwrite` is true. `archive.list` flags unsafe or suspicious
  entries without extracting them. `archive.create` writes to a temporary archive
  and replaces the destination atomically.
- `json.query` and `json.validate` read bounded JSON or JSON Lines files (or
  inline data) and enforce node, depth, result and character limits; queries are
  a fixed path language, not executable code. `text.diff`, `code.symbols` and
  `time.calc` are read-only and bounded.
- HTTP blocks localhost/private/link-local/reserved addresses by default. Set
  `allow_private: true` on that specific ability to opt in. Cloud metadata
  addresses (`169.254.169.254`, `metadata.google.internal`) are always blocked.
- `web.search` runs through a provider registry. Default web providers (Bing web RSS, DuckDuckGo, Mojeek, Wikipedia, Hacker News) and default news providers (Google News, Bing News, Yahoo News, or a custom RSS/Atom feed) are tried in fallback order per family; `source` can instead name one provider, a group (for example `india`, `world`, `tech`, `science`, `academic`, `developer`, `business`, `sports`, `general`) or a comma-separated list of providers and groups, which are tried in that order. News feeds that do not take a query in the URL are filtered locally and skipped when nothing matches. Results are normalised, merged and deduplicated by URL. Domain filters are applied to every provider's results (so a provider with no match falls through), and engines that support search operators also receive `site:`/`-site:` terms. Exact-date, date-range and recency filters return the newest available items with a mismatch note when nothing qualifies; undated items are dropped only when a date range is requested and dated items match. Results receive a deterministic `score`, optional `sort` (`relevance`/`newest`), `offset` paging, `max_per_domain` caps and an `rN` reference. `fetch_pages` reads up to five top result URLs through the same guarded HTTP fetcher, converts HTML to readable text and reports per-page failures in `page_failures` without failing the search. A failed provider is reported in `fallbacks` and partial results still succeed; only total failure raises an actionable error. It needs a `query`, sends every request through the guarded HTTP path, and blocks private addresses unless the server owner enables **OS access** or the ability opts in.
- `news.headlines` reads a public RSS/Atom feed and returns structured, dated
  headlines. With no URL it uses Google News for `region` and `language`; a
  `query` becomes a Google News search or filters a supplied feed. `source: auto`
  retries the query on Bing News when Google returns nothing, and `source: bing`
  selects Bing directly. Both news and HTTP can reach private addresses when the
  server owner enables **OS access**.
- `browser.fetch`, `browser.act`, `browser.screenshot`, `browser.dom`,
  `browser.eval`, `browser.context` and `browser.session` require **OS access**.
  In the IDE they use the user's persistent, authenticated browser panel; the
  DOM, JavaScript, tab/context and session abilities need that host session (an
  AML flow without a panel returns an actionable error). `browser.eval` can run
  arbitrary same-origin JavaScript and therefore read page-visible storage;
  `browser.session` redacts cookie and storage values in every result and stores
  named snapshots under the browser profile with owner-only permissions.
  `browser.context` can change tabs, the viewport, extra headers, offline mode
  and media emulation. The Playwright path installs a request route that aborts
  private-address requests made by page JavaScript when the host does not opt
  into private addresses; the URL check applies to redirects and every `goto`
  action. `browser.screenshot` writes only inside the sandbox. The Chromium
  binary fallback can enforce only the initial URL, not subrequests; use
  Playwright when loading an untrusted page.
- `vision.analyze` sends an image off the machine and therefore requires **OS
  access**. The endpoint, model and API-key environment variable are author
  configuration; model input cannot redirect the image. The key is read from the
  environment and never returned.
- `env.create`, `env.run` and `script.run` require **OS access**. They use
  fixed argument lists, restrict the interpreter name, install only from a
  project manifest or lockfile (or an explicitly validated package list for
  `script.run`), and enforce a timeout. `script.run` runs an interpreter with the
  script as an argv element and never enables shell expansion.
- `sqlite.query` opens a sandbox database read-only unless the ability config sets
  `write: true`; a model or node input cannot widen that permission. `ATTACH` is
  denied, and every query runs with a deadline.
- `git.inspect` runs fixed, read-only `git status`, `git diff`, `git log`,
  `git show` or `git for-each-ref` arguments with external diffs, text
  conversion, pager and fsmonitor disabled. It never accepts a shell command,
  rejects option-like or pathspec-style `ref` values and hides denied paths from
  diffs and status results.
- `shell.exec`, `env.create`, `env.run` and `script.run` require the server owner to opt in,
  either with `allow_os_access` in Studio settings, `MARIANA_AGENT_ALLOW_OS=1`,
  or `MARIANA_AGENT_ALLOW_SHELL=1`; otherwise the node fails with an actionable
  error. OS access also lets HTTP tools reach private addresses and enables the
  browser and vision abilities. A model cannot widen this permission from a node
  input or an imported AML document.
- A `swarm` shares no channels or memory with another swarm or run. Member
  messages, blackboard entries and write scopes are validated by the runtime;
  write-like member calls are serialized and require both `swarm.allow_write`
  and the node's `write` flag. A swarm cannot use an ability it was not granted,
  and an inability to parse a model's JSON turn is reported back to that model.
- Test mode (`dry_run`) mocks every LLM call and skips all side effects:
  HTTP, file writes, SQLite writes, shell commands, memory writes, and delays.
  File reads, CSV/SQLite reads, Git inspection and expression evaluation still
  run so logic can be tested.
- AML is executable automation. Only import agents you trust, and keep Studio
  bound to `127.0.0.1`.

---

## 6. Schedules

Schedules are durable; Studio persists the next run time and a background
scheduler starts runs even when the Agentic tab is not open.

```json
"schedule": {
  "enabled": true,
  "type": "cron",
  "cron": "0 9 * * 1-5",
  "input": {"message": "Weekday report"}
}
```

| Type | Fields | Semantics |
|---|---|---|
| `manual` | – | No automatic runs. Must be disabled. |
| `interval` | `interval_minutes` (1–525600) | First run after one interval, then repeating. |
| `cron` | `cron` (5 fields) | Standard minute/hour/day/month/weekday expression. |
| `once` | `once_at` (ISO date-time) | Runs once at a future local time. |

Cron supports `*`, numbers, names for months/weekdays, lists (`1,15`), ranges
(`9-17`), and steps (`*/5`, `0-30/10`). Sunday is `0` or `7`. The server uses
local time. Day-of-month and day-of-week are ORed when both are restricted,
matching common cron behavior.

Scheduled runs use `trigger: "schedule"` and pass `schedule.input` as the run
input. Overlapping runs for the same agent are skipped.

---

## 7. Authoring checklist (for humans and LLMs)

1. Use a fresh lowercase `id` and a display `name`.
2. Include exactly one `start` and at least one `end`.
3. Give every node a unique id. Connect from `start` through every reachable node.
4. Use a `condition` node for branches; add one outgoing `when: "true"` and one
   `when: "false"` edge.
5. Grant only the abilities the flow actually uses, and reference the ability id
   from each `tool` node.
6. Prefer templates that reference `nodes.<id>` or `last`; test with `dry_run`.
7. Set `model` at agent level or on each `llm` / `agent` node.
8. Keep `max_steps` and `timeout` as tight as practical.
9. Enable a schedule only after a successful manual test.
10. Validate with `POST /api/agents/validate` before saving or running; fix every
    entry of `issues` with `level: "error"`.
11. Prefer one `agent` node over a long chain of `tool` nodes when the steps
    depend on what earlier steps return; keep `max_iterations` low.
12. Put a `human` node before any irreversible action.
13. Use a `swarm` node when a task has independent parts, needs several areas
    investigated at once, or benefits from independent review; keep `rounds` at
    1 unless a second review pass is clearly useful.
14. Enable `swarm` writes only on a document whose `swarm.allow_write` is true,
    and give each writing member a disjoint `writes` scope. A member without a
    scope stays read-only; use `writes: ["*"]` only when unrestricted sandbox
    writes are intended.
15. Declare `input_schema` when the flow expects a fixed input shape, and test a
    representative input through `POST /api/agents/validate` before scheduling.

---

## 8. Complete example: support triage

```json
{
  "aml": "1.17",
  "kind": "agent",
  "id": "support-triage",
  "name": "Support triage",
  "model": "",
  "settings": {"max_steps": 40, "timeout": 180, "on_error": "stop"},
  "abilities": [{"id": "memory", "type": "memory", "config": {}}],
  "nodes": [
    {"id": "start", "type": "start", "label": "Message", "x": 40, "y": 240},
    {"id": "classify", "type": "llm", "label": "Classify", "x": 240, "y": 220,
     "data": {"temperature": 0, "max_tokens": 8,
              "prompt": "Answer urgent or normal for: {{ input.message }}"}},
    {"id": "branch", "type": "condition", "label": "Urgent?", "x": 470, "y": 240,
     "data": {"expression": "contains(lower(nodes.classify.text), 'urgent')"}},
    {"id": "escalate", "type": "memory", "label": "Escalate", "x": 700, "y": 120,
     "data": {"action": "set", "key": "last-urgent", "value": "{{ input.message }}"}},
    {"id": "queue", "type": "memory", "label": "Queue", "x": 700, "y": 360,
     "data": {"action": "set", "key": "last-normal", "value": "{{ input.message }}"}},
    {"id": "end", "type": "end", "label": "Return", "x": 930, "y": 240,
     "data": {"output": "{{ nodes.classify.text }}"}}
  ],
  "edges": [
    {"from": "start", "to": "classify"},
    {"from": "classify", "to": "branch"},
    {"from": "branch", "to": "escalate", "when": "true"},
    {"from": "branch", "to": "queue", "when": "false"},
    {"from": "escalate", "to": "end"},
    {"from": "queue", "to": "end"}
  ],
  "schedule": {"enabled": false, "type": "manual"}
}
```

---

## 9. Changelog

### 1.28

- Expanded Playwright automation and inspection without new ability ids.
  `browser.fetch` and `browser.act` accept optional `include_headings`, `include_meta`,
  `include_frames`, `include_console`, `include_network`, `include_errors` and
  `include_selection` collections. The shared panel keeps bounded console,
  page-error, dialog, download and network telemetry (timestamps, resource type,
  status, timing, size and bounded body previews when traffic capture is on) and
  redacts sensitive request/response headers such as `Authorization`, `Cookie`
  and `Set-Cookie`.
- `browser.act` adds `dblclick`, `rightclick`, `clear`, `type`, `key_down`,
  `key_up`, drag-to-selector or coordinates, mouse move/click/down/up,
  `wait_for_text`, `wait_for_url`, `wait_for_load_state`, `wait_for_function`
  and bounded `download` saving to a sandbox path. `browser.dom` adds `count`,
  `exists`, visibility/enabled/checked/focus checks, computed styles, outer HTML,
  textContent, role and accessible name reads plus hover, double/right click,
  press, type and clear writes; `wait_for` accepts a state. `browser.eval`
  accepts an optional JSON `arg` and awaits promises.
- `browser.context` adds `geolocation`, `permissions`, `timezone`,
  `route`/`routes`/`unroute` request block or mock rules, `network`, `console`,
  `performance`, `frames`, `dialog` policy and `clear_logs`, and extends `media`
  with forced colours, contrast and media type. Additive only; existing
  abilities, routes, response fields and documents are unchanged.

### 1.27

- Added workspace-editing abilities. `file.patch` applies a unified diff (up to
  50 files) or an ordered `edits` list to sandbox files atomically: every hunk
  is matched against the current text before any write, `expected_sha256`
  guards single-file patches, creation uses `--- /dev/null`, and deletions and
  renames are refused. `file.move` and `file.copy` move, rename or copy files
  and folders inside the sandbox with symlink and self-containment checks and
  bounded recursion. `file.search` adds `context` lines and a `files_only`
  unique-path summary.
- Added structured-data abilities. `json.query` evaluates a bounded path
  language over JSON or JSON Lines (keys, indices, wildcards, slices, recursive
  descent, simple filters and JSON Pointer); `json.validate` reports path errors
  against the bounded schema subset; `csv.write` writes or appends CSV/TSV rows
  atomically and `csv.read` adds `columns` projection and `offset` paging;
  `text.diff` compares files or inline text with a unified diff and similarity.
- Added archive abilities `archive.list`, `archive.extract` and
  `archive.create` for zip and tar archives. Extraction rejects traversal and
  absolute names, skips symlinks, hardlinks, devices and encrypted entries,
  refuses oversized members and suspicious compression ratios, and never
  overwrites an existing file unless `overwrite` is true; creation writes to a
  temporary archive and replaces atomically.
- Added `code.symbols`, a project-wide symbol definition and reference search
  (Python AST plus bounded patterns for other languages), and `time.calc` for
  parsing, adding, comparing, converting and formatting dates, times and unix
  timestamps with IANA or fixed-offset timezones.
- `git.inspect` adds read-only `show` (with a validated `ref`) and `branches`
  actions.

### 1.26

- Extended `web.search` with result controls that keep existing calls and the
  response shape unchanged: `domains`/`exclude_domains` filters (with site
  operators added for engines that support them), `since`/`until` date ranges,
  `recency` durations, deterministic relevance `score` plus `sort`
  (`provider`/`relevance`/`newest`), `offset` paging, `max_per_domain` caps and
  `rN` result references. Results include `facets` (top domains, sources,
  providers and kinds), and total failure hints when filters are active.
- `web.search` can read page text: `fetch_pages` (0–5) fetches the readable text of
  the top results through the same guarded HTTP fetcher, bounded by
  `max_page_chars` (200–20,000), returning `content`,
  `content_chars`/`content_truncated`/`content_type` or `content_error` per
  result plus `pages_requested`, `pages_fetched` and `page_failures`; a page
  failure is reported and never fails the search.

### 1.25

- Added `system.inspect`, a read-only host inventory ability. It reports the OS
  and kernel, architecture, Python, CPU, memory and GPUs, the display session,
  every executable found on PATH and Flatpak export directories (with paths and
  search), and installed Flatpak applications. Results are cached in memory and
  at `agent-workspace/system-inventory.json`. `env.inspect` now includes a
  compact `system` block, and the IDE system prompt includes the host summary.
- Added `script.run`: write (optionally) and run a script in any installed
  language, Python by default, inferred from `language`, the file extension or a
  shebang. Python scripts reuse an existing project virtual environment, can
  create one with `create_venv`, install from a `requirements` file or validated
  `packages`, and report the resolved venv and interpreter. The script is
  invoked directly as argv without a shell; OS access is required.
- `env.inspect`'s `visual` block now reports the display session, per-session
  capture methods (`window_capture`, `region_capture`) and an actionable hint.

### 1.24

- `file.read` accepts three optional inputs: `max_chars` (200–20,000,
  default 3,600), `symbol` to read a whole function or class located by the
  outline, and `ranges` to read up to 12 disjoint line spans in one call. Its
  result includes `ranges` when several spans were read. `file.search` reports
  the exact `regex_error` and hint when an invalid pattern falls back to a
  literal search. `env.inspect` now includes a `visual` block describing the
  host display, capture tools, Pillow/OCR availability and whether a vision
  endpoint is configured (never credentials). Existing calls and results are
  unchanged.

### 1.23

- Added `settings.autonomous` for unattended long-running flows. In autonomous
  mode AI agent nodes extend their iteration budget while progress continues,
  confirm-gated abilities are auto-approved with an audit log line (hard policy
  denials still apply), `human` nodes resolve immediately from their default,
  and the `settings.max_steps`, `settings.timeout` and agent-node
  `max_iterations` ranges are raised to the multi-day backstops. Existing
  documents and runtime behavior are unchanged when `autonomous` is absent.

### 1.22

- Expanded `web.search` from four providers to a catalog of 52 built-in
  providers across general web search (Bing, DuckDuckGo, Mojeek, Wikipedia,
  Hacker News), developer/reference sources (GitHub repositories and issues,
  Stack Overflow, Reddit), academic indexes (arXiv, Crossref, OpenAlex, PubMed,
  Semantic Scholar) and RSS news feeds covering world, India, technology,
  science, business and sports (BBC, CNN, NPR, Guardian, Al Jazeera, France 24,
  DW, Sky News, CNBC, TechCrunch, The Verge, Wired, Ars Technica, MIT Technology
  Review, Hacker News RSS, The Hindu, Times of India, Indian Express, NDTV,
  Hindustan Times, Mint, Economic Times, Firstpost, Reddit r/news, ScienceDaily,
  NASA, Nature and ESPN).
- `source` accepts provider ids, groups (`india`, `world`, `tech`, `science`,
  `academic`, `developer`, `business`, `sports`, `reference`, `social`,
  `general`, `startups`, `europe`, `middle_east`, `space`, `medical`, `hindi`)
  and comma-separated provider/group lists; provider metadata is published in
  the ability discovery document and the designer's source picker. The default
  fallback chains are now Bing→DuckDuckGo→Mojeek→Wikipedia→Hacker News for web
  and Google News→Bing News→Yahoo News for news. RSS feeds without query
  parameters are filtered locally by the query and skipped when nothing
  matches. `news.headlines` and the `web.search` response shape are unchanged;
  the change is additive.

### 1.21

- New `web.search` ability unifies public web search and the news collection
  behind one provider registry. It merges general web results (Bing web RSS,
  DuckDuckGo fallback) with dated news feeds (Google News, Bing News, optional
  custom RSS/Atom URL), deduplicates URLs, and returns one normalised result
  shape with provider fallback notes. `news.headlines` remains as a compatible
  feed-only path over the same news providers. The change is additive: existing
  abilities, configs and routes are unchanged.

### 1.20

- New `browser.dom` ability reads or changes elements in the authenticated page:
  query, text, HTML, attributes, form values and position; set text, HTML,
  attributes or form values; insert or remove nodes; click, focus, blur, scroll
  into view and wait for a selector. `all` applies a mutation to up to 100
  matches.
- New `browser.eval` ability evaluates one JavaScript expression in the page and
  returns a bounded JSON result. It is intentionally powerful: it can read
  page-visible storage and call same-origin APIs.
- New `browser.context` ability manages the shared panel's tabs (`info`, `open`,
  `switch`, `close`), viewport size, extra HTTP headers, offline mode and media
  emulation.
- New `browser.session` ability inspects and changes cookies, localStorage and
  sessionStorage, saves/restores/deletes named session snapshots, and clears
  site data. Cookie and storage values are redacted from every result; snapshot
  files live under the browser profile with owner-only permissions.
- The four new abilities are additive. In the IDE, `browser.fetch`,
  `browser.act` and `browser.screenshot` can omit `url` to use the current
  authenticated page, and all browser abilities share one persistent panel
  session. The Playwright package and matching Chromium build are available as
  the **Embedded browser** requirement group.

### 1.19

- Swarm plans may group members into two-level teams with an optional `lead`
  field on a member. A lead is a grouping for prompts, review assignment and
  the UI, not a dependency edge: leads and their subagents run in the same wave
  unless `depends_on` requests a hand-off. A team lead reviews its own subagents
  first in a feedback round, and the mission graph records the team relation.
- Large teams keep a bounded prompt: the team list names the member's own lead
  and subagents plus a peer sample, and team-lead reviews keep a reserved share
  of `max_reviews`. The shared `swarm.plan` seed is compacted to fit
  `max_memory_chars`, and a pipeline runs members in dependency order. An
  explicit `agents` list may contain up to 64 entries.
- The default swarm model/tool concurrency rises to 32/64. The IDE and Chat set
  the model semaphore to the team ceiling, so a full first wave can call the
  provider together.

### 1.18

- New `download.fetch` ability for large public downloads. It writes inside the
  sandbox, uses parallel HTTP `Range` requests with a resumable `.part` manifest
  by default (standard library only), verifies size and optional SHA-256, and
  removes a file that fails its checksum. With OS access it detects native tools
  on the current platform: aria2c, axel and lftp for multi-connection transfers;
  Windows BITS, PowerShell, bitsadmin and certutil; and curl or wget/wget2 for a
  resumable single stream. Each candidate's own help output is parsed and a
  no-shell command is assembled only from the options it documents. A transfer
  with `Authorization`, `Cookie` or another sensitive header stays on the
  built-in path so the value never appears in a process list. The result reports
  the chosen tool, platform, parallel/native flags, connection count, resumed
  state and command.

### 1.17

- Local commands stream progress while they run. `shell.exec`, `env.run`,
  `env.create` and `code.verify` emit `tool_output` events (`call`, `iteration`,
  `tool`, `text`) before the final `tool_result`; long commands therefore show
  live output instead of appearing silent until completion.
- Swarm members stream reasoning separately from their visible answer:
  `swarm_agent_reasoning` (`swarm`, `agent`, `iteration`, `phase`, `round`,
  `text`). A UI can show parallel thinking without mixing it into the final
  member text.

### 1.16

- Project commands no longer inherit the runtime's own virtual environment.
  `env.run`, `code.verify` and `shell.exec` detect a venv at the workspace root,
  including lane-named folders such as `.venv-gil`, put it on PATH and report the
  resolved `python` path. Without one, the server venv is removed from PATH.
- `code.verify` distinguishes a missing linter or module from a code failure:
  the check carries `unavailable: true`, a `reason` and an `install` clue, and
  the result counts `unavailable` and `skipped` separately from `failed`.
- `env.run` and `shell.exec` accept a timeout up to 600 seconds and report a
  clamped request with `timeout_requested` and `timeout_clamped`.
- `shell.exec` accepts `cwd` (relative to the sandbox) so a command does not need
  an absolute `cd`; a failed `cd` sets `ok: false` and adds `warning` even when
  a later command exits 0.

### 1.15

- New `code.outline` ability returns classes, functions, methods, types and
  imports with line numbers. Python uses the AST; other languages use bounded
  line patterns, and binary files are refused.
- New `code.verify` ability runs up to five test/lint/build commands without a
  shell, uses the project virtual environment automatically, returns each
  status, return code, output tail and parsed failure lines, and reports
  `ok: false` when no check ran. Commands are author-supplied or detected from
  the project; OS access is required.
- `file.read` returns a whole-file `sha256` (and byte size) when the file is
  fully read. `file.write` and `file.edit` accept `expected_sha256` and refuse a
  stale write instead of overwriting a concurrent change. `file.inspect`
  includes the hash when the file is within the version-check limit.
- `file.edit` on a missing exact block now returns the closest block with line
  numbers and a similarity score; an ambiguous block lists its first occurrence
  lines. The edit is never applied automatically.

### 1.14

- New coding abilities: `file.inspect` (MIME, kind, language, image dimensions,
  archive entries, SQLite tables and a bounded preview), `image.inspect` (local
  pixel analysis and optional OCR), `env.inspect` (project survey), `env.create`
  (Python virtual environment or Node dependency install) and `env.run` (run a
  command with the project virtual environment on PATH).
- New browser and vision abilities: `browser.act` (bounded click/fill/press/wait
  /scroll/goto/upload actions), `browser.screenshot` (save and analyse a page
  image) and `vision.analyze` (ask an author-configured OpenAI-compatible
  multimodal endpoint about an image).
- `browser.fetch` now installs a Playwright route guard that aborts requests to
  private addresses made by page JavaScript, not only the top-level URL.
- A `swarm` node accepts `checks`; the coordinator verifies a write phase,
  reports `swarm_verify`, and turns a failed check into a gap and an unmet
  criterion. Two members writing the same file emit `swarm_conflict` and a gap.
- A swarm plan may name up to 64 edited files; a plan larger than the agent
  budget is split into one editor batch per slot instead of dropping entries.

### 1.13

AML 1.13 is additive. Every 1.12, 1.11, 1.10, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4,
1.3, 1.2, 1.1 and 1.0 document is valid and runs unchanged.

- The `code.diagnostics` result distinguishes a clean pass from an unchecked
  target. It now returns `files_skipped`, `files_unsupported`,
  `unsupported_extensions`, `supported_extensions` and a `note` when no file
  was checked; `ok` is true only after at least one supported file passes.
  Python `.pyw` files are checked, while unsupported languages are reported
  instead of being silently skipped.
- The `git.inspect` status, diff and log results carry `repository: true`. A
  repository without commits returns an empty `commits` list with a hint
  instead of a tool error.

### 1.12

AML 1.12 is additive. Every 1.11, 1.10, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4,
1.3, 1.2, 1.1 and 1.0 document is valid and runs unchanged.

- Discovery now exposes the `swarm` node `delegate` field as a tri-state choice
  (`""` infer, `"true"` always delegate, `"false"` never delegate), matching
  the runtime. Numeric node fields and `model_settings` are validated at save
  time instead of failing during a run.
- Malformed array entries, nested `data`/`config`, string `enabled` flags and
  non-JSON YAML scalars are reported as field-scoped issues instead of being
  silently dropped or crashing the validator.
- DSML parsing now accepts V4 `tool_calls`, V3.2 `function_calls` and V3.1
  special-token calls; string parameters preserve their exact bytes, and bare
  markup inside a string value is never executed as another tool call.
- AMP discovery publishes each ability's required input keys and the template
  routes, and `input_schema.applies_to` includes `foreach`.

### 1.11

AML 1.11 is additive. Every 1.10, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1 and
1.0 document is valid and runs unchanged.

- New `ask_user` ability: a decision question with at least two options or an
  optional free-text answer. The IDE shows the question and returns the chosen
  answer to the model, so a run stops and asks instead of guessing or spending
  steps on the wrong interpretation. A client with no interactive channel
  receives an explanatory error; the ability never invents an answer.

### 1.10

AML 1.10 is additive. Every 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1 and 1.0
document is valid and runs unchanged.

- New optional top-level `input_schema`: a bounded JSON Schema for the run
  input. It is checked before the first node for manual, scheduled and
  subagent runs, so a malformed request fails with a precise path instead of
  producing a confusing flow error. An absent or empty schema accepts any
  JSON input.
- Swarm member objects accept `description`, `model`, `effort`, `fast` and
  `deny_tools`, and a `swarm` node accepts `delegate`. One supplied member with
  the `auto` strategy is a delegation with no leader plan, review loop or
  synthesis; several members keep the leader-driven team. Together with the
  unchanged `subagent` node, this is the single delegation surface for flows.
- `kind` is checked when present; a document that declares another kind is
  rejected instead of being silently normalized.

### 1.9

AML 1.9 is additive. Every 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1 and 1.0
document is valid and runs unchanged.

- The `swarm` node accepts `adaptive_effort` (default `true`). With an
  `effort` set, routine tool turns and peer reviews run at low effort while the
  first turn and the final answer keep the configured level.
- `file.list` accepts `path`, `recursive` and `max_entries`; `file.tree` accepts
  `depth` and up to 20,000 entries; `file.search` accepts comma-separated
  `include` globs, reports its `engine`, and searches an invalid regular
  expression as literal text. All additions are optional.
- Swarm teams may contain up to 64 agents. The leader chooses the team size;
  concurrent model and tool calls are metered separately (defaults 16 and 32),
  and reports from large teams are condensed in parallel groups before the
  final synthesis.
- Default context capacity is larger (24,000 prompt characters, 8,000 per
  observation, a 400,000-character bank, 96,000 per agent, 32,000 per retrieval
  slice). The runtime compacts observations and turns with anchor-preserving
  episode cards; the schema is unchanged.

### 1.8

AML 1.8 is additive. Every 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1 and 1.0
document is valid and runs unchanged.

- Swarm leaders now produce testable `success_criteria`, a per-member `plan`
  and optional `depends_on` edges. Members without dependencies run together;
  dependent waves wait for their inputs. Cycles are removed with a warning.
- New `swarm` node fields: `criteria` (caller acceptance checks), `effort`
  (`low`, `medium`, `high` or provider default) and `reflection` (one plan
  self-check before a member finishes).
- A member's `plan` action is persisted, exposed in snapshots/results and
  replayed in every prompt; finishing with open steps triggers one reflection
  turn and a warning if the steps remain open.
- Leaders report `gaps` after a review round and `unmet_criteria` at synthesis;
  both reach revisions, the final result and the swarm card.
- Read-only tool failures with a temporary error are retried once in swarms and
  agent nodes. Writes are never retried. Deterministic failures carry a short
  recovery hint, and an unknown tool id is matched to the closest granted id.
- New `swarm_agent_plan` event carries the structured plan, its version and its
  completion count.

### 1.7

AML 1.7 is additive. Every 1.6, 1.5, 1.4, 1.3, 1.2, 1.1 and 1.0 document is
valid and runs unchanged.

- New `assert` node: evaluate a safe expression and fail with an actionable
  message when it is false. The message can interpolate `{{ expression }}` and
  `{{ value }}`.
- New `validate` node: validate a value against a bounded JSON Schema subset
  (`type`, `required`, `properties`, `additionalProperties`, `items`, `enum`,
  `const`, `anyOf`, numeric and length bounds, `pattern`). `mode: "fail"` stops
the node; `mode: "warn"` exposes `valid` and `errors` for a condition.
- The new `validation` run event reports the validation result without making a
template parse the full error list.
- `llm` and `agent` nodes accept `fallback_model`. A provider failure retries the
  call with the fallback; an agent keeps the fallback for its remaining rounds.

### 1.6

AML 1.6 is additive. Every 1.5, 1.4, 1.3, 1.2, 1.1 and 1.0 document is valid
and runs unchanged.

- Swarm members gain a `context` action (`get`, `find`, `release`, `status`) for
  dynamic context management. A run-wide pool grants extra prompt characters
  while it has free space, and long content is retained behind `ctx-…` handles
  instead of being dropped.
- New top-level `swarm` policy keys: `max_context_chars`,
  `max_agent_context_chars` and `max_context_item_chars`.
- Swarm plans and explicit member specs accept `context_chars` to pre-allocate
  a larger context grant to one member.
- Compaction of long member conversations keeps a retrievable ledger, and prompt
  fitting uses the model's real context window when it is known.
- New `news.headlines` ability for public RSS/Atom feeds, including Google News
  search, Bing News fallback, region/language selection and date filtering, so
  agents can retrieve current headlines with sources and dates. Results are
  compact by default; a requested date with no items returns the newest items
  plus a `date_matched: false` note.
- New `browser.fetch` ability renders JavaScript pages with Playwright or a
  Chromium binary when OS access is enabled.
- Swarm plans accept `tools: ["*"]` to grant a broad researcher every tool the
  swarm was given, and the leader is instructed to use it rather than starving a
  researcher of alternate retrieval tools.
- A swarm member that reaches its tool budget is asked once more, without tools,
  to answer from the observations it already collected. If that also fails, the
  collected observations are shared with the leader instead of failing the whole
  turn.
- Public web tools are available to Chat and the IDE; shell access is controlled
  by the server-wide `allow_os_access` setting (or `MARIANA_AGENT_ALLOW_OS=1` /
  `MARIANA_AGENT_ALLOW_SHELL=1`) and can be granted to swarm members without a
  file write scope.
- The `swarm` node output adds `context` and `context_items`; the new
  `swarm_context` event reports grants, denials, searches and releases.

### 1.5

AML 1.5 is additive. Every 1.4, 1.3, 1.2, 1.1 and 1.0 document is valid and
runs unchanged.

- The `agent` and `swarm` nodes accept provider-native function calls and
  DeepSeek DSML `<invoke>` markup in addition to the canonical JSON action.
  Native definitions are derived from ability `params`; provider-safe aliases
  are translated back to the ability id.
- Every spelling shares one allow-list, write scope, sandbox and event stream:
  `tool_call`, `tool_result` and `swarm_agent_tool` are unchanged.
- An endpoint that rejects native tools automatically falls back to the
  prompted JSON path.

### 1.4

AML 1.4 is additive. Every 1.3, 1.2, 1.1 and 1.0 document is valid and runs
unchanged.

- New `swarm` node: a leader model plans a team, members work in parallel or in
  a pipeline, exchange addressed IPC messages, share a run-scoped blackboard,
  review and revise each other for a configurable number of rounds, and the
  leader synthesises one answer.
- New top-level `swarm` policy with agent, step, round, time, message and memory
  limits plus `allow_write`, `allow_ipc` and `shared_memory` caps.
- Swarm members can use every granted ability, including coding abilities when
  writing is explicitly enabled; write calls are serialized and scoped.
- The node output includes the leader's synthesis, member state, messages,
  reviews, shared memory and changed files.
- New run events: `swarm_start`, `swarm_plan`, `swarm_leader`, `swarm_round`,
  `swarm_agent_start`, `swarm_agent_step`, `swarm_agent_delta`,
  `swarm_agent_status`, `swarm_agent_tool`, `swarm_agent_end`, `swarm_message`,
  `swarm_memory`, `swarm_review` and `swarm_end`.

### 1.3

AML 1.3 is additive. Every 1.2, 1.1 and 1.0 document is valid and runs unchanged.

- New sandbox integrations: `sqlite.query`, `csv.read` and `git.inspect`.
  SQLite is read-only unless the ability config opts into writes; Git inspection
  is fixed to read-only status, diff and log commands.
- `llm` nodes accept `format: "json"`, which adds a parsed `json` field to the
  node output and fails the node when the reply contains no JSON value.
- The document accepts a top-level `vars` object with the initial flow variables.
- Fix: every `{{ ... }}` placeholder in a mixed string is now interpolated;
  previously the outer delimiters were captured as one expression when a string
  contained several placeholders.

### 1.2

AML 1.2 is additive. Every 1.1 and 1.0 document is valid and runs unchanged.

- New coding abilities: `file.edit`, `file.search`, `file.tree`, `file.delete`
  and `code.diagnostics`. File writes and edits are atomic; search and tree skip
  dependency folders (`.git`, `node_modules`, virtualenvs, caches).
- `agent` nodes accept `max_iterations` up to 40 and may return a `calls` array
  (several tools in order) or a `plan` object in addition to `tool` and `final`.
  Plans are emitted as the new `plan` run event.
- `shell.exec` accepts a timeout up to 120 seconds for test runs.
- The file sandbox may be pointed at a project folder by embedding callers (the
  Studio IDE does this), while the documented sandbox stays
  `agent-workspace/files` for AML flows.

### 1.1

AML 1.1 is additive. Every 1.0 document is valid and runs unchanged.

- New node types: `agent` (an LLM that chooses abilities), `human` (approval or
  input from a person) and `foreach` (a sub-agent per list item).
- `http.fetch` accepts `extract: "text"` and `max_chars` to return readable
  text instead of raw markup.
- Validation returns structured `issues` (`level`, `message`, `node`, `edge`,
  `field`) next to `errors` and `warnings`, and warns when a non-condition node
  has more than one outgoing edge.
- `and` / `or` follow Python semantics (short-circuit, return the deciding
  operand). In 1.0 they returned a boolean; a condition is unaffected because
  its result is converted to a boolean either way.
- Fix: abilities run by a flow now use `agent-workspace/files` and
  `agent-workspace/memory` as documented; 1.0 runs wrote one directory deeper.
