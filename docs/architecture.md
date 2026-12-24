# Studio architecture

This is the implementation map for `mariana/studio/`: the local web server, its
services, the browser client, and the boundaries between them. The model and
training architecture is described separately in
[`architecture.txt`](../architecture.txt); the contribution rules are in
[`AGENTS.md`](../AGENTS.md).

Run this for a live inventory and contract audit instead of trusting a stale
list in prose:

```bash
python scripts/architecture.py          # orientation report + audit exit code
python scripts/architecture.py --json   # machine-readable inventory and findings
```

The audit is also exercised by `tests/test_architecture.py`. It inspects the
repository with the standard library and does not import Studio services.

## Design goals

1. **Local-first and fail-closed.** One process on one machine, no required
   account system, no cloud dependency. Anything reachable from the network
   without authentication is a deliberate, explicit decision; optional access
   control exists for RDP and public hosting.
2. **Dependencies point downward.** Transport depends on handlers, handlers
   depend on services, and services never import HTTP types.
3. **Bounded work.** Every run, stream, cache, queue and graph has a size or a
   time limit. A model, client or filesystem cannot make memory grow forever.
4. **Observable by default.** A monitor can ask whether the process is alive,
   how many requests it served, how slow they were, and how many streams are
   open without reading logs or private state.
5. **Recoverable state.** User data is written atomically and interpreted
   defensively; a corrupt file is skipped rather than crashing the studio.

## Runtime topology

```mermaid
flowchart TB
  subgraph Browser["Browser (no build step)"]
    Shell["Shell + views"]
    Streams["SSE readers"]
  end
  subgraph Transport["Transport"]
    HTTP["HTTP transport"]
    Assets["Static assets"]
  end
  subgraph API["Handlers (api/*.py)"]
    Routes["Router /api"]
  end
  subgraph Services["Services"]
    Gateway["ModelGateway"]
    Jobs["JobRegistry"]
    Ide["IdeService"]
    Agents["AgentManager"]
    Fine["Fine-tune and deploy"]
    Ops["Settings and operations"]
  end
  subgraph Data["Runtime data (git-ignored)"]
    Workspace["agent-workspace"]
    Models["models and exports"]
  end
  Browser -->|HTTP| HTTP
  Streams -->|SSE| HTTP
  HTTP --> Assets
  HTTP --> Routes
  Routes --> Services
  Services --> Data
```

The browser is a single assembled document (`index.html` plus `views/*.html`)
using classic scripts under a strict CSP. There is no bundler, framework, CDN
or origin other than the Studio process. That constraint is deliberate: the UI
is inspectable, starts without a toolchain and cannot silently pull remote code.

## Unified feature contract

Every capability uses the same slice, so future work has one obvious place in
each layer and one machine check for every wiring point:

| Layer | Owns | Single source of truth |
| --- | --- | --- |
| Ability metadata | What an agent tool accepts and shows in the designer | `ABILITY_TYPES` in `mariana/agents/aml.py` |
| Ability execution | Sandbox, limits and side effects | same-named method on `_AbilityRunner` in `mariana/agents/tools.py` |
| Agent protocol | Permissions, tool-call normalization, AML/AMP specs | `mariana/agents/permissions.py`, `aml.py`, `specs/AML.md`, `specs/AMP.md` |
| Studio service | Domain state, one lock per manager, bounded work, `close()` | constructed once via `Studio._service(name, service)` in `app.py` |
| HTTP API | One validated service call per handler | module listed in `API_MODULE_ORDER` in `api/__init__.py` |
| Frontend state | Presentation, shared `Studio.*` modules and view lifecycle | `js/views/<name>.js` + `views/<name>.html` + `index.html` + `Studio.views.register(name, ...)` |
| Persistence | Atomic JSON and workspace paths | `mariana/workspace.py` (`ensure_workspace`, `read_json`, `write_json`) |
| Tests | One mapped file per source path; architecture audit | `tests/test_<source path>.py`, `tests/test_architecture.py` |

Consequences for new features:

- A service that starts a thread or process has `close()`; registering it with
  `Studio._service` puts it in reverse-order shutdown automatically. Direct
  attribute assignment is an audit finding.
- An API module is imported and merged by `API_MODULE_ORDER`; adding the file
  without the one-line registration is an audit finding.
- A view is assembled exactly once: HTML include, navigation entry, script tag,
  matching `#<name>-view` section and one `Studio.views.register` call. The
  browser runtime also logs a visible error if a link or section is missing.
- An ability has exactly one executor method and every IDE mode only lists known
  tools. `execute_ability` reports a clear error if an AML ability is declared
  without an executor instead of raising `AttributeError`.
- New standalone tooling goes in `scripts/`; reusable repository checks go in
  `mariana/architecture.py`, never in the web stack or a new dependency.

## Request lifecycle

1. `BaseHTTPRequestHandler` accepts the connection. `Host` must be a loopback
   authority unless the operator explicitly allowed a remote bind. A foreign
   `Origin`, a cross-site `Sec-Fetch-Site`, or a non-JSON write body is rejected.
2. A correlation ID is accepted from `X-Request-ID` when it matches a strict
   token pattern, otherwise generated. Every response carries it.
3. Static paths are served from the asset cache, with `ETag`,
   `Last-Modified`, gzip and revalidation. API paths go through the router.
4. The router selects the most literal matching route and fills `Request`.
   Handlers read the request, call one service, and return a dict, `Response`
   or `EventStream`.
5. `StudioError` subclasses map to one error shape:
   `{"error": "<actionable message>", "code": "<snake_case>"}`. Unexpected
   exceptions are logged on stderr; a 500 response carries a stable message and
   the request id, never the exception text or a traceback.
6. Telemetry records route, method, status and duration. A stream records open
   and close separately so an hour-long SSE connection does not distort the
   request latency buckets.

## Layer responsibilities

| Layer | Owns | Must not |
| --- | --- | --- |
| `server.py`, `http.py`, `assets.py` | Sockets, routing, static files, headers, SSE framing | contain domain behaviour |
| `app.py` | Service construction, named registration and reverse-order shutdown | contain feature logic |
| `api/*.py` | Boundary validation and one service call per handler | hold locks, spawn threads or do long work |
| Services (`training`, `jobs`, `corpus`, `models/`, `finetune/`, `ide`, `browser`, `terminal`, `deploy`, `dependencies`, `updates`, `voice`, `monitor`, `telemetry`, `workbench`, `team`, `mcp`, `acp`) | Domain state and work | import `http` request/response types |
| `mariana/agents/` | AML/AMP, runtime, swarm, abilities, coding intelligence, store | speak HTTP |
| `mariana/studio/web/` | Presentation and browser state | load off-origin code or bypass the API |
| `mariana/*.py` | Model, training, generation and export | import `studio` or `agents` |

## Trust boundaries

| Boundary | Control |
| --- | --- |
| Another web page → the server | Loopback `Host`, same-origin `Origin`, `Sec-Fetch-Site`, JSON content type on writes, no CORS; DNS rebinding blocked. |
| Remote network → the server | Loopback bind by default. A non-loopback bind requires `--allow-remote` or `MARIANA_ALLOW_REMOTE=1`; enable optional access control in Settings → Access so the bind asks for a sign-in. |
| Browser → rendered markup | Strict CSP, no inline script/style/handlers, DOM built with `textContent`/`Studio.h`; `innerHTML` only after the Markdown renderer escapes. |
| Agent/imported document → filesystem | Resolved workspace paths, symlink and `..` checks, per-ability write scopes, opt-in OS access, denied private subtrees. |
| Agent → network | `web.search`/`http.fetch`/`news.headlines`/`browser.fetch` block loopback, private, link-local, metadata and reserved addresses unless the ability opts in; redirects and the connected peer are checked. |
| Agent → authenticated browser | The IDE panel shares one persistent Playwright profile with the user. Browser abilities require the same OS-access opt-in, the panel exposes frames and page text but never cookie values, and the user can stop the browser at any time. |
| Model/checkpoint file → process | `mariana/checkpoint.py` loads with `weights_only=True`; a checkpoint containing arbitrary Python objects is rejected with an actionable error. |
| API response → browser | API keys are write-only (`has_api_key`, never the key); error responses carry no traceback. |
| Remote endpoint | User-configured only; a saved endpoint is not a permission grant for agent tools. |

## Concurrency and background work

- `ThreadingHTTPServer` is keep-alive and daemon-threaded. Shutdown closes every
  service once, including child processes and model runtimes.
- Long work is a `Job`: a daemon thread or subprocess with a bounded log,
  numeric progress, cancellation and a terminal state. Requests return quickly.
- Trainers log `step <n>/<total> | total <loss> | <key> <value>` so every
  progress view can parse the same stream.
- Managers hold one lock per state change, never across disk or network I/O.
- Swarms meter model and tool calls with semaphores; the mission ledger, tool
  cache, context bank and per-run traces are all bounded.
- SSE producers close on client disconnect and on `Studio.close()`; telemetry
  exposes the active count and the transport admits at most 64 concurrent
  streams, returning a 503 beyond that instead of blocking another thread.

## Persistence

Runtime state is JSON on disk under `agent-workspace/` (agents, runs,
IDE sessions/snapshots, endpoints, settings) and model artifacts under
`trained-model/`, `models/`, `datasets/`, `exports/` and `backups/`. None of
these are committed. Writes go through a temporary file plus `replace`; reads
treat malformed data as absent and surface an actionable message when the user
explicitly opens it. New fields are additive; formats that need a migration
carry an explicit version or marker and are upgraded on read.

Secrets (endpoint API keys) live in `endpoints.json` with mode `0600` when the
platform allows it and never leave the boundary in a response.

## Observability

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Cheap liveness: version, uptime, active requests/streams/jobs. |
| `GET /api/metrics` | Bounded request counts, status classes, error counts, fixed latency buckets and per-handler totals. |
| `GET /api/routes` | The registered route table. |
| `GET /api/system` | Hardware, software and workspace summary. |
| `GET /api/events`, `/api/jobs/events` | Live state streams. |

Telemetry never records query strings, bodies, headers or error text. Route
labels are handler names, and the route table is capped so a long session has a
fixed cardinality.

## Performance rules

- Virtualise repeated UI rows and editor lines; checkpoint lexer state so
  scrolling a large file does not rescan from the top.
- Cache derived filesystem views by root state and a TTL, and invalidate them
  after writes or shell commands that can change the tree.
- Reuse static assets with validators and gzip; no per-view build step.
- Prefer one shared pool or semaphore over per-call threads.
- Keep progress streams small and typed; send a snapshot when a UI needs full
  state rather than replaying every event.

## Add a capability

1. Service: pure Python, type hints, one lock around state, bounded inputs and
   outputs, `close()` if it starts a thread or process; register it with
   `Studio._service(name, service)` in `app.py`.
2. Handler: validate with `studio.validation`, call the service once, return a
   dict or `StudioError`; add its module to `API_MODULE_ORDER`.
3. For a frontend view: add JS, HTML section, include, nav entry and script in
   `index.html`, then register it under the matching name and title.
4. For an agent ability: add `ABILITY_TYPES` metadata, the same-named
   `_AbilityRunner` method, permission behavior and any IDE/AML/AMP surface.
5. Test the service directly, the route through `tests/helpers.studio`, and the
   frontend contract in `tests/test_studio_assets.py`; run
   `python scripts/architecture.py` and `tests/test_architecture.py`.
6. If it does long work, create a job and report progress; do not hold the
   request open.
7. If it changes behaviour, update the README, docs and `CHANGELOG.md`; if it
   changes AML/AMP, update the spec in the same change.

## Architecture audit

`mariana/architecture.py` is a pure-stdlib inventory and contract checker. It
reports:

- core modules importing Studio or agents at module level;
- agent modules importing Studio, and Studio services importing HTTP transport;
- API modules missing from `API_MODULE_ORDER`, route docstrings/signatures and
  duplicate routes;
- frontend views or local JS/CSS/HTML assets missing from the assembled page,
  including view names, sections and navigation links;
- top-level service classes that are not registered through
  `Studio._service(name, service)`;
- AML abilities and `_AbilityRunner` executors that do not match one-to-one, or
  IDE mode tool ids that are not known abilities/IDE tools.

Use `--json` for machine consumption; the process exits non-zero when any
finding exists so it can be a pre-hand-off gate. Keep the checks focused on
structural drift; behavioral verification still belongs to the mapped tests.

## Known limits and next steps

- **Authentication.** Access control is an optional local sign-in gate
  (`admin`/`admin` by default) with admin-managed accounts. It has no lockout,
  rate limiting or external identity provider; expose Studio only behind a
  trusted network or reverse proxy.
- **Large modules.** `studio/ide.py`, `agents/swarm.py` and `agents/tools.py`
  are cohesive but large. The next split is by responsibility (editor, agent
  loop, swarm phases) with the same public service API.
- **Search index.** The IDE name index is an in-memory walk with a TTL. A
  persistent incremental index is only justified when projects routinely exceed
  the walk budget.
- **Update trust.** Updates run through the checkout's git remote. Signature or
  checksum verification would add supply-chain protection beyond TLS.
- **Metrics export.** `/api/metrics` is JSON for a local monitor. Prometheus
  text can be added without changing the in-process counters.
