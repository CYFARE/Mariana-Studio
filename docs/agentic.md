# Agents in Mariana Studio: AML and AMP

> **Whitepaper:** [AML and AMP](whitepapers/aml-amp.md) covers the design goals,
> document and execution models, security boundary, and tradeoffs in full. This
> page is the practical guide.

Mariana Studio's **Agents** workspace is a visual and programmatic automation suite.
It has two public specifications:

- [Agent Management Language (AML) v1.27](../mariana/agents/specs/AML.md) — the
  portable agent/flow document.
- [Agent Management Protocol (AMP) v1.27](../mariana/agents/specs/AMP.md) — the
  HTTP/JSON protocol for creating, validating, running, testing, debugging and
  scheduling AML agents.

Agent and swarm nodes accept canonical JSON tool calls, DeepSeek DSML markup and
provider-native function calls. DeepSeek endpoints use the native function-call
and thinking-mode API (`reasoning_effort` plus replayed `reasoning_content` when
tools are present); DSML parsing remains a fallback for local or legacy chat
templates. AMP discovery publishes the accepted formats
under `tool_calling`; every format shares the same allow-list, sandbox and event
stream. The model prompt lists each tool's required input keys as `(required)`,
directs keys to the top level of `input` (native arguments use the same keys
directly), and forbids an extra `input`/`arguments` wrapper. The runtime still
unwraps one when a model or provider adds it, so a valid nested call runs rather
than failing as a missing argument.

Public web retrieval is available to AML flows and the IDE: `web.search` merges 52
built-in providers across general web search (Bing, DuckDuckGo, Mojeek,
Wikipedia, Hacker News), developer/reference sources (GitHub, Stack Overflow,
Reddit), academic indexes (arXiv, Crossref, OpenAlex, PubMed, Semantic Scholar)
and dated RSS news feeds covering world, India, technology, science, business
and sports (Google News, Bing News, Yahoo News, BBC, CNN, NPR, Guardian, Al
Jazeera, France 24, DW, Sky News, CNBC, TechCrunch, The Verge, Wired, Ars
Technica, MIT Technology Review, Hacker News RSS, The Hindu, Times of India,
Indian Express, NDTV, Hindustan Times, Mint, Economic Times, Firstpost, Reddit
r/news, ScienceDaily, NASA, Nature and ESPN), plus any custom RSS/Atom URL.
Results are normalised and deduplicated, and per-provider fallbacks are
reported. `source` selects one provider, a group (`india`, `world`, `tech`,
`science`, `academic`, `developer`, `business`, `sports`, and more) or a
comma-separated list of providers and groups. AML/AMP 1.26 extends `web.search`
with domain include/exclude filters (also sent as `site:` operators to engines
that support them), `since`/`until` date ranges and `recency` durations, a
deterministic relevance `score` with `sort` (`provider`/`relevance`/`newest`),
`offset` paging, `max_per_domain` caps and `rN` result references; responses add
`facets` and date-range metadata while preserving existing fields. Setting
`fetch_pages` (0–5) reads the readable text of the top results through the same
guarded HTTP fetcher, bounded by `max_page_chars`, and reports per-page failures
without failing the search. `news.headlines` remains the
compatible feed-only path, `http.fetch` reads a specific page, and
`download.fetch` moves a large public file into the sandbox (write permission
required). Shell
commands, a headless browser (`browser.fetch`) and private-network HTTP are a
server-wide opt-in: enable **OS access** in Models → Runtimes, or start Studio
with `MARIANA_AGENT_ALLOW_OS=1` / `MARIANA_AGENT_ALLOW_SHELL=1`. A node input or
an imported document cannot widen that permission.

Every tool call also passes the permission layer in
`mariana/agents/permissions.py`. A hardcoded rule always denies a recursive
delete of `/`, `~`, `$HOME`, `.` or `..`, including through `sh -c`, `sudo`,
`env`, `eval`, `$(...)` or backticks. A recursive `rm` whose target is an
unresolved variable or substitution is denied because it could expand to `/`.
Server settings can then allow, confirm or deny a tool, with regular-expression
rules per tool; a `confirm` call waits for a person and a non-interactive run
treats it as denied. The same policy covers the IDE, AML flows and
swarm members. See [IDE: tool permissions](ide.md#tool-permissions).

## Unattended long runs

The IDE and AML flows share an explicit `autonomous` mode
for work that should continue without a person in the loop. The IDE toggles it
in the composer or through a profile's `autonomous` flag; an
AML agent sets `settings.autonomous: true` (AML/AMP 1.23 and later). In
autonomous mode:

- Confirm-gated tools are auto-approved and recorded with
  `decided_by="autonomous"` (hard `deny` rules and the workspace sandbox still
  apply), and questions do not block: `ask_user` returns an instruction to make
  and document a safe assumption, while AML `human` nodes resolve from their
  default.
- Swarm and AML agent loops roll their step/time or iteration budgets
  forward while they keep producing distinct successful work, up to multi-day
  backstops (100,000 iterations/steps, 7 days). A repeated identical call is not
  progress, so stalled loops still stop at their segment boundary.
- The IDE retries transient endpoint failures with bounded exponential backoff,
  retries an empty/truncated reasoning reply without lowering its reasoning
  effort, and resumes interrupted autonomous conversations on Studio startup or
  through `POST /api/ide/sessions/{id}/resume`. Context consolidation and
  checkpointing continue throughout, so a long task does not exhaust the model
  window.

Normal (non-autonomous) requests keep their existing limits, permission dialogs
and human waits.

For the coding workspace and its dedicated `/api/ide` protocol, see
[IDE: agentic coding in Studio](ide.md).

## Coding, browser and environment abilities

AML 1.14–1.27 add the abilities a long coding task needs beyond reading
and editing text:

- `system.inspect` (AML 1.25) surveys the host without changing it: OS and kernel,
  architecture, Python, CPU, memory, GPUs, the display session, every executable
  on PATH and in Flatpak export folders (searchable by name or path) and
  installed Flatpak applications. The inventory is cached at
  `agent-workspace/system-inventory.json`; `env.inspect` and the IDE system
  prompt include a compact host summary. `script.run` (AML 1.25) writes an
  optional script and runs it in any installed language, Python by default
  (inferred from `language`, extension or shebang). Python scripts reuse an
  existing project virtual environment, can create one with `create_venv`,
  install a requirements file or validated package specs, and report the
  resolved interpreter and venv. The interpreter receives the script as argv,
  never through a shell, and OS access is required.

- `file.inspect` is type-aware metadata for any file. It reports the MIME type,
  kind, language, encoding and line count, a bounded text preview, JSON/CSV/TOML
  structure, image dimensions and EXIF, archive entries (including Office
  documents), SQLite tables, a PDF page count and a hex head for binary data,
  then names the tool that can read the file next. `file.read` points a binary
  hit at it instead of dead-ending and decodes UTF-8 or BOM-marked UTF-16 text.
  `image.inspect` adds local pixel analysis
  (brightness, contrast, dominant colours) and optional Tesseract OCR.
  `env.inspect` includes a secret-free `visual` block (platform, display
  session, per-session capture methods and tools, Pillow/OCR, whether a vision
  endpoint is configured) so an agent can check how it can see pixels before
  trying.
- `code.outline` lists classes, functions, methods, types and imports with line
  numbers (Python AST; bounded patterns elsewhere), so a large file can be read
  and edited by symbol rather than in one pass. `code.verify` runs up to five
  test/lint/build checks without a shell, detects a project venv (including
  lane-named folders such as `.venv-gil`), returns each status, output tail,
  parsed failure lines and the resolved python, marks a missing linter or module
  as `unavailable` with an install clue, and refuses to call an empty run a pass.
  `file.read` returns a whole-file `sha256`, defaults to 200 lines or about
  3,600 characters, and accepts `max_chars` (up to 20,000), `ranges` (up to 12
  disjoint spans) and `symbol` (read one function or class from the outline);
  `file.write` and `file.edit` accept `expected_sha256` and refuse a stale
  write. A missed `file.edit` block now returns the closest block with line
  numbers and a similarity score, never an automatic fuzzy edit.
- `file.patch` applies a unified diff (up to 50 files) or an ordered `edits`
  list atomically: every hunk is matched against the exact current text before
  any write, creation uses `--- /dev/null`, and deletions or renames are refused.
  `file.move` and `file.copy` move, rename or copy files and folders inside the
  sandbox with symlink, self-containment and overwrite checks; directory copy is
  bounded. `file.search` adds `context` lines and a `files_only` summary.
- Structured data and archives now have first-class abilities. `json.query`
  evaluates a bounded path language over JSON or JSON Lines (keys, indices,
  wildcards, slices, recursive descent, filters and JSON Pointer);
  `json.validate` reports path errors against the bounded schema subset;
  `csv.write` writes or appends CSV/TSV atomically while `csv.read` adds
  `columns` projection and `offset` paging; `text.diff` compares files or inline
  text. `archive.list`, `archive.extract` and `archive.create` handle zip and tar
  archives with traversal, link, encryption, size and compression-ratio guards.
  `code.symbols` finds definitions and references across the project (Python AST
  and bounded patterns for other languages), and `time.calc` parses, adds,
  compares, converts and formats dates and times. `git.inspect` adds `show` and
  `branches`.
- `env.inspect` surveys the project without starting a process: languages,
  parsed manifests and dependencies, install/test/lint/build/run commands,
  test files and frameworks, entry points, monorepo packages, Python virtual
  environments and the toolchains available on the machine, including native
  transfer and archive tools such as aria2c, curl, wget, BITS, PowerShell,
  certutil, tar, unzip and 7z. `env.create`
  creates a Python venv with `python -m venv` or installs Node dependencies from
  the lockfile; `env.run` runs one command with `VIRTUAL_ENV` and the venv
  scripts folder on PATH, and `shell.exec` accepts a `cwd` and uses a detected
  project venv. Both honor a timeout up to 600 seconds and report a clamped
  request. Long local commands emit live `tool_output` events while they run;
  swarm members emit `swarm_agent_reasoning` separately from their answer. All
  use fixed argument lists where they install or create anything, and require OS
  access.
- `browser.act` drives a page with up to twenty bounded actions (click, fill,
  press, select, check, hover, wait, scroll, goto, upload) and returns the
  resulting text, links, form fields and an optional ARIA snapshot.
  `browser.screenshot` saves a page image in the sandbox and returns its path,
  dimensions and local analysis. Both require Playwright and OS access; the
  Playwright path also aborts private-address requests made by page JavaScript,
  not only the URL the model supplied. On the shared panel that guard stays
  installed until the next plain navigation, so a delayed page request cannot
  slip out after the tool call returned. URLs containing backslashes or control
  characters are rejected before either path sees them, and custom headers are
  validated and may not replace client-managed fields such as `Host` or
  `Content-Length`. In the IDE, `browser.fetch`, `browser.act` and
  `browser.screenshot` use the user's persistent browser panel instead of a
  throw-away context, and `url` may be omitted to work on the authenticated page
  already open. Cookies stay in the panel's profile and are never returned to
  the model. See `docs/ide.md`.
- `browser.dom`, `browser.eval`, `browser.context` and `browser.session` add
  direct DOM reads and mutations (including computed styles, role/accessible
  name and state checks), page JavaScript with an optional JSON argument,
  tabs/viewport/headers/media/geolocation/permissions/timezone context control,
  bounded block/mock request rules, dialog policy, network/console/performance
  inspection, and redacted cookie/storage plus named session snapshots. They
  use the same shared IDE panel and require OS access. See `docs/ide.md` for the
  complete action list and the security notes.
- `download.fetch` moves large public files into the sandbox. The built-in path
  uses parallel HTTP `Range` requests over one preallocated `.part` file, resumes
  completed ranges from a small manifest, verifies size and optional SHA-256, and
  removes a file that fails its checksum. When OS access is enabled, installed
  Linux and Windows tools (aria2c, axel, lftp, BITS, PowerShell, curl, wget/wget2,
  bitsadmin, certutil) are offered; the agent parses each candidate's own help
  and builds an argument list only from the options it documents. No shell is
  involved. A request carrying `Authorization`, `Cookie` or another sensitive
  header stays on the built-in path so the value never appears in a process
  list. The result reports the chosen transport, platform, parallel and native
  flags, connection count, resumed state and command.
  The IDE offers it in Auto mode.
- `vision.analyze` asks an author-configured OpenAI-compatible multimodal
  endpoint about an image. The endpoint, model and API-key environment variable
  live in the ability config, so a model cannot redirect the image; the key is
  read from the environment and never returned. Use `image.inspect` when the
  task can be answered offline.

The IDE exposes these abilities in Ask, Edit and Auto
where they make sense: `file.inspect`, `image.inspect`, `env.inspect`,
`code.outline`, `code.symbols`, `json.query`, `json.validate`, `text.diff`,
`archive.list` and `time.calc` in every mode; `file.patch`, `file.move`,
`file.copy`, `csv.write` and `archive.create` in Edit/Auto; `archive.extract`,
creation, verification, automation, screenshots and vision in Auto. Every
touched file is snapshotted for review and revert.

Both are also served live by the Studio server and are readable in the designer's
**Spec** panel:

```text
GET http://127.0.0.1:8765/api/agents/spec/aml
GET http://127.0.0.1:8765/api/agents/spec/amp
GET http://127.0.0.1:8765/api/agents/protocol
```

## Designer workspace

The designer has four panes: the node palette on the left, the flow canvas in
the middle, the inspector on the right and the details tabs (problems, run
events, schedule and specs) below the canvas. Drag a divider to resize a pane,
double-click or press Enter on it to fold the pane, and use the panel menu to
restore it. `Ctrl+B` toggles the palette, `Ctrl+Shift+B` toggles the inspector
and `Ctrl+J` toggles the details panel. Sizes and folded state are stored in the
browser; the panel menu can reset both or focus the canvas by folding all three
side panes. The details panel starts folded and opens automatically when a run,
a pause or a validation problem needs attention.

A **Swarm** node uses the same inspector: pick the member model and goal, choose
a strategy and feedback rounds, and optionally list member tasks, tools and
write scopes. A swarm with one explicit member and the `auto` strategy is a
delegation: the worker runs directly and its answer is the node output, with no
leader plan, review loop or synthesis. Two or more members form a leader-planned
team. A writing leader can return an `edits` plan with one entry per file; the
runtime assigns one editor per file in the first wave, applies disjoint files in
parallel under per-file locks, then reviews the edits in the configured feedback
round. When the plan names more files than the team has agents, the entries are
split into one editor batch per slot so every file keeps an owner. A swarm node
with a project workspace also receives a bounded repository survey (languages,
manifests, test/lint/build commands, venvs and entry points), adds likely test
files to its parallel read survey, and runs verification after a write phase:
`checks` commands or project-detected checks, with every result reported and a
failure turned into a mission gap and an unmet criterion. A source-writing tool
step, including `archive.extract`, marks verification pending; a read-only phase
skips it. Two members writing
the same file emit `swarm_conflict`; the run result carries `verification`,
`verified`, `conflicts`, `file_owners` and a bounded `coding` survey. A member
that read a file also carries its `sha256` into the next `file.write`/`file.edit`
automatically, so a peer's intervening change fails safely instead of being
overwritten. Member objects may also set `description`, `model`, `effort`, `fast` and
`deny_tools`, so a team can mix a strong planner model with cheap workers or a
tool-free reasoning worker. This is the same mechanism the IDE exposes as
`agent.swarm`; there is no separate subagent worker protocol. The document-wide
**Swarm policy** in the agent settings caps
agents, steps, rounds, time, messages, shared memory, write access and the
run-wide context pool (`max_context_chars`, `max_agent_context_chars`,
`max_context_item_chars`) for every swarm in that document. Members borrow from
that pool when they need more of a long file or a peer result, and long content
remains readable behind `ctx-…` handles after compaction. A request is charged
only for the slice it actually returns, and an offset at or past the end is
reported without touching the pool. Peer digests are ranked against the member's
own task, identical results are sent once, and a result already shown in full (a
review target, or an earlier pipeline stage) is not repeated. A review records
its own feedback and keeps the member's work summary. Compaction keeps the task
at the head and tells the member to continue from the ledger and the newest
observations, so a long member does not restart after its history is reduced. It
drops whole turns (an assistant message together with its observations), so an
empty-reply nudge never leaves an orphaned observation behind. A
member that is still researching when it reaches its step budget gets one bounded
extension, so a long coding or news task is not cut off mid-search; the run's
time budget still caps the work.

The swarm inspector also exposes **Acceptance criteria**, **Reasoning effort**
and **Self-check unfinished plans**. The leader derives testable criteria when
none are supplied, gives every member a short plan, and may order members with
`depends_on`; independent members run together while dependent waves wait. If a
plan accidentally closes a dependency cycle, only the edges that close it are
dropped, so the rest of the chain keeps its order. A leader that returns
`success_criteria` as a newline-delimited string has it parsed as lines rather
than characters. Non-finite or out-of-range review scores, synthesis confidence,
plan rounds and trace limits are bounded or fall back to defaults, and a
reserved member id such as `leader` is renamed together with any `lead` or
`depends_on` references to it.
Members update their plans as they work, and a member that tries to finish with
open steps gets one chance to complete or justify them. After a review round the
leader reports open gaps, which feed the next revision and the synthesis. The
leader's `unmet_criteria` list is an explicit verdict: every entry must match a
criterion before the remaining open criteria are marked done. An unmatched entry
leaves them open rather than reporting a failed criterion as complete. The swarm
card shows each plan, the criteria and any gap that remained. The leader's
synthesis starts with a larger output budget, doubles it on retry up to 65,536
tokens, and retries once with low reasoning effort when a reasoning model spends
the whole budget without writing visible text, so a high-effort leader no longer
falls back to raw hand-offs after two truncated attempts. When a run
ends without a leader synthesis (the time budget or a leader failure), the
swarm card keeps every full hand-off behind its agent row and lists run notes in
a collapsible section.

The run also carries a bounded mission ledger. An exploration graph records
`goal`, `criterion`, `intent`, `fact`, `finding` and `hint` nodes with
`spawns`/`yields`/`derived_from`/`proves` lineage, file/tool/member/evidence
anchors, per-author contribution counts and a planner-readable digest. Members
can search the graph, attach evidence and add findings; the goal and the
leader's criteria stay read-only to them. Every member tool step is indexed as a
process trace that a peer can search and filter without repeating it; traces are
leads, not verified facts. The leader's dependency-aware todolist persists across
review rounds, supports claims, blockers, priorities and evidence, reports a
percentage and ready frontier, and the review decision can advance it. A bounded
timeline records every mission change with its actor. A member result is one
fact node updated in place after each revision, repeating an identical claim is
idempotent, an explicit blocker survives the member's later successful phase,
and reviewer verification findings name their round. Malformed round or step
values from untrusted input are coerced instead of crashing the ledger. The IDE
swarm card shows mission progress, criterion coverage, blocked steps, activity,
graph anchors and trace counts, while the result and snapshot expose the full
bounded state under `todos`, `graph`, `trace`, `traces`, `trace_agents`,
`timeline`, `criteria`, `progress` and a Markdown `mission.report`.

### Latency and cache reuse

A swarm reuses work instead of repeating it. Known read-only tools (file
list/read/search/tree/inspect, diagnostics, `git.inspect`, CSV and skill search/reads,
and the web/browser fetchers) keep a bounded, in-memory result cache for the run.
Concurrent identical calls are single-flight: one member executes, the others
wait and reuse the result. A member turn accepts up to 16 batched tool calls and
independent reads in one call run in parallel up to 16 at a time; writes stay
ordered and serialised.

Cache invalidation is scoped, not global. Single-file reads (`file.read`,
`file.inspect`, `code.outline`, `csv.read`) carry the file's path and a per-path
revision; `file.list` carries its directory and an ancestor-directory revision.
A `file.write`/`file.edit`/`file.patch`/`csv.write` bumps only the written
files, the ancestor directory revisions and the workspace-wide results
(search, tree, git), so cached reads of every other file stay valid. A write
whose targets are not exact files (a shell command, archive extraction, move or
copy of a tree, a delete without a file list) clears every non-network entry and
raises a cache epoch; in-flight results are stored only when their scope
revision is still current, so a stale read can never be written back. Failures
are not cached; network entries expire after 30 seconds and local entries after
two minutes. The cross-run file hot cache keys entries by workspace, target path,
file signature and input, and a write invalidates only the written path; a
changed file also misses through its signature. The run result and snapshot
report hits, saved time, stored bytes and the prompt-cache hit rate; the IDE's
bounded swarm observation surfaces the hits and hit rate while the run is live.
The cache is never written to disk.

Large-swarm edit throughput is dominated by post-edit diagnostics, not disk
writes or worker threads. The runtime reuses one pyflakes annotation wrapper
(a fresh wrapper per annotation previously hit a super-linear free-threaded
CPython function-attribute slow path), runs incremental top-level Python syntax
checks for large files instead of whole-file pyflakes, trims unchanged lines
before unified diffs, and caches snapshot pre-images. On a 32-CPU machine with
CPython 3.14.8 free-threaded, 8 parallel 131 KiB `.py` edits dropped from 25.7 s
to 22 ms warm (217 ms cold), and a 16-agent 32 KiB swarm wave from 15.3 s to
0.13 s; worker framing alone is ~1 ms. See
[editing-performance.md](editing-performance.md) for the protocols, numbers and
correctness properties.

Leader-prefetched files seed the same run cache the members use, so a member
that still requests one of those files (even with a model spelling such as
`filePath`) gets the cached observation instead of a second executor read; the
prefetch also fills the cross-run file hot cache when the file signature is
unchanged. While a member surveys those files, its blackboard recall skips the
matching `read.` notes so the same text is not repeated in its prompt.

Startup no longer waits for the whole leader response before work can begin.
The runtime follows the streamed plan's top-level JSON fields as they close:
when `reads` is complete it starts the parallel prefetch, and once the team
fields (`strategy`, `rounds`, `reads`, `edits` for a write run and `agents`)
are complete it builds the members, emits `swarm_plan` and launches the first
wave while the leader is still writing its criteria, todolist and notes. The
tail is applied to the mission ledger as it arrives; non-streaming gateways
and single-chunk replies keep the original path, and the final reply is still
parsed normally. Read-only IDE calls whose caller already supplied every task
receive an explicit read-only tool grant and skip the leader call entirely.
Planning also defaults to low adaptive effort on short runs even when the
caller configured no effort, so a reasoning model does not spend its startup
budget before the first wave. Project surveys classify entries from their
names without opening files, reuse a bounded name/suffix cache and skip root
runtime directories (`agent-workspace`, `trained-model`, `models`, `datasets`,
`exports`, `backups`); the IDE project map and workspace watcher skip the same
root runtime directories. On the development machine, `scan_project` over this
repository's tree dropped from about 113 ms to about 8 ms and a synthetic
20,000-file tree from about 524 ms to about 115 ms with a warm filesystem.

Concurrent members also see each other's results between phases. Each member
tracks the peer result versions already shown in its phase prompt; when a peer
finishes or revises mid-phase, the next tool observation carries one bounded
"New peer results" block for that version and never repeats it. The observation's
blackboard digest skips automatic `result.*` entries, so peer prose is sent once
from the peer block rather than duplicated. Identical mission claims from two
members are merged atomically under the mission lock: the existing claim keeps
its author, while the peer's anchors and a lineage edge attributed to that
member are attached as corroboration. Consolidation counts those distinct-member
support edges and can promote a corroborated fact to a finding without waiting
for duplicate nodes to appear and be merged. Merging duplicates redirects their
edges to the survivor with the label and `support_author` intact, and fills a
missing support author on a colliding edge from the duplicate, so independent
corroboration is not lost.

The leader has a free hand to plan a large team. The safety ceiling is 64
agents (default 16 in AML and 32 in the IDE); the leader is told to
size the team to the work, give every independent workstream its own member in
one wave, and never add filler. When a plan has eight or more members the leader
is told to appoint 2-5 **team leads** and put subagents under them with a `lead`
field. A lead is an organisational grouping, not a dependency: the lead and its
team start in the same first wave unless a task truly consumes another member's
output, and each lead reviews its own team first, with up to half of the review
slots reserved for team leads. The mission
graph draws the `spawns` edge from the lead's intent to each subagent, and the
IDE card groups the team under its lead. Model calls
and tool executions are metered by separate semaphores (defaults 32 and 64
concurrent, overridable with `MARIANA_SWARM_MODEL_CONCURRENCY` and
`MARIANA_SWARM_TOOL_CONCURRENCY`) so a large plan queues safely instead of
firing every provider and disk call at once. The IDE sizes the model
semaphore to the agent ceiling, so a full 64-agent first wave can call the
provider together. A single read pool serves every
member, so a large team cannot create hundreds of per-turn threads. The leader
can list files in a `reads` plan; the runtime fetches the whole list in parallel
before any member starts and puts the survey in every read-capable member
prompt, avoiding a sequential first round of identical reads. Leader `edits` entries still become
one editor per file in the first wave. Planning
output grows with the team size, and reports from more than 12 agents are
condensed in parallel groups before the final synthesis, so every member stays
represented without exceeding the leader's prompt.

#### Execution core: threads, waits and working memory

The coordinator's own CPU is part of a swarm's latency, so the core is built
around a few cheap primitives rather than polling:

- **Provider calls** run on a bounded pool of reusable daemon workers. A call
  no longer creates and joins a thread; a call that misses its deadline is
  abandoned and its worker replaced, up to a hard multiple of the
  model-concurrency limit, so a client that ignores its socket timeout cannot
  monopolise the pool or create unbounded threads. The deadline lives on the
  cancel proxy checked by the stream and blocking call loops instead of a
  per-call `threading.Timer` thread. OpenAI-compatible transports keep a bounded
  pool of idle HTTP/1.1 keep-alive connections (with the urllib path as a safe
  fallback for proxies and redirects), so a large swarm reuses provider TCP/TLS
  sessions across member turns and retries. Member prompt tails and provider
  prompt-cache keys are cached per unique stable system prompt, and prompt
  fitting returns the existing message list when everything already fits.
- **Provider batching** keeps the critical path short. Every work phase fans
  out its ready members; feedback rounds run all eligible members' reflection
  self-checks in one parallel batch and overlap the leader's review-assignment
  call with that batch, because the assignment depends on finished work rather
  than reflection hints. Peer-review assignments fan out per assignment, so a
  reviewer with two targets calls the provider for both at once with
  per-member state guards preventing lost step, usage or trace counters.
  Dependency work starts as soon as a member's own prerequisites finish instead
  of waiting for unrelated slow members in the same topological layer, while
  the emitted wave number still equals the dependency depth. Synthesis group
  summaries run concurrently as before. `cache` reports `model_calls`,
  `model_peak_concurrency`, `parallel_batches` and `largest_batch` alongside
  the existing reuse counters, and the model/tool concurrency caps still bound
  every batch.
- **Verification overlap** runs post-write checks on a daemon thread while the
  first reflection round calls the provider, then joins before graph
  consolidation and peer review. Reviewers still see every verification gap
  and todolist failure, while a slow test command costs no critical-path time
  behind a slower reflection batch. Large teams coalesce the per-member
  completion mission event to avoid a burst of ledger snapshots; small teams
  keep one event per member.
- **Member phases** wait on one completion event. The previous loop joined
  every worker with a 20 ms timeout, which woke the coordinator up to 50 times
  per second per thread just to re-check cancellation and the deadline.
- **Swarm IPC and shared memory** keep message passing and prompt assembly off
  the lock-heavy path. `SwarmChannel` validates input, creates message ids and
  preformats digest lines before taking its lock, keeps quota checks plus O(1)
  queue/index/counter updates under it, drains unread messages directly into
  those cached lines, and tracks pending counts incrementally. A member tool
  observation can drain 20 queued messages and a phase or review prompt 12, so
  an addressed backlog does not need several model rounds to arrive.
  `SwarmBlackboard` caches each entry's token set, marker flag and rendered
  value, caches per-epoch recall/digest results, formats selected rows with one
  lock pass while compressing outside it, uses scalar fast paths for JSON
  values, and returns bounded tails without copying the whole board. Peer digest
  ranking caches lowercased outputs, topic words, extracted anchors and
  relevance scores by immutable input, so repeated prompt construction is
  dictionary lookup and string joins. Evidence anchors, trace snippets, todo,
  timeline and graph digests are revision/snippet cached; bounded UI snapshots
  request only the tail they render. Dependency waiting blocks on condition
  notifications and the work deadline rather than polling.
- **Shared memory** keeps the blackboard in an insertion-ordered dict with a
  per-key `(version, terms, haystack)` cache. A write drops one slot in O(1)
  instead of scanning every cached token set, digest/recall render and tokenise
  outside the lock, and recall takes an entry snapshot before scoring. A long
  recall no longer blocks every writer or the `epoch` check.
- **Working memory** uses a deque for context-bank eviction, caches each item's
  lowercase haystack and body, stores identical long content under one shared
  handle, and shares one anchor extraction between the evidence index and the
  context bank instead of scanning the same observation twice. AgentMemory
  deduplicates through key and normalised-text indexes instead of scanning and
  normalising every stored item on write, and hoists the query lowercasing out
  of recall's item loop.
- **Mission ledger** keeps exact and case/whitespace-normalised claim indexes;
  no-op anchors, edges and updates do not bump the graph revision or discard
  cached coverage/frontier/contributors/digest views, anchor eviction visits only
  the anchor's holders, and node eviction filters edges in one pass. Todo
  progress and frontier views are revision-cached and returned as detached
  copies; trace record tokenises outside its lock and summaries reuse a stored
  lowercase result for snippets. Graph coverage/frontier/contributors and trace
  stats/agents/tools are cached by revision; mission events no longer rescan a
  600-entry ledger several times per second.
- **Tool dispatch** resolves ability types through a fixed id map, computes one
  canonical compact JSON signature and SHA-256 per call and reuses it for both
  the run cache and the cross-run hot cache, and finds reply JSON with
  `str.find` + `JSONDecoder.raw_decode` at the index after a cheap object/array
  start pre-screen, avoiding suffix copies and error line/column scans for
  prose braces. Members use a `slots=True` dataclass; channel history and the
  timeline copy only the requested tail.
- **Python hot paths** (`toolcalls.py`, `compression.py`, `untrusted.py`,
  `permissions.py`, `tools.py`, `spill.py`): markup detection rejects large
  prose with one lowercased marker check; DSML tag scanning resolves the next
  closer once in a linear pass; DSML residue is repaired only when the marker
  is present and protected reasoning code is restored in one regex pass. CRAFT
  anchors deduplicate incrementally while preserving order, collapse clean ASCII
  whitespace without a regex and guard impossible URL/path/file/line searches;
  compression scoring skips path regexes when a unit has no `.` or `/`.
  Untrusted framing checks the marker stem with a lowercase scan and precompiles
  its field cleaner. Permission checks fast-path simple shell commands and skip
  `shlex` and substitution work when a command cannot contain `rm`; tool
  argument normalisation precomputes alias keys and regexes; `json_safe` returns
  scalars without a decode round trip and spill JSON encoding uses one strict
  pass before falling back to NaN neutralisation. On the development machine
  (CPython 3.14), 210-220 KB `usable_text()` drops from 5.4 to 0.18 ms, 200 KB
  DSML parsing from 11.8 to 1.1 ms, `strip_reasoning_markup()` from 27.4 to
  3.7 ms, brace-heavy `extract_action_span()` from 1.18 to 0.08 ms, 80 KB
  `compress_text()` from 46.5 to 7.1 ms and `compact_turns()` from 40.5 to
  12.1 ms; tool argument normalisation drops from 44 to 18 µs and a simple
  shell permission check from 21 to 6 µs.
- **Remaining agent modules** (`web_search.py`, `envguard.py`, `coding.py`,
  `runtime.py`, `schema.py`, `aml.py`, `hotcache.py`, `authoring.py`):
  `html_to_text()` runs a pre-screened regex pipeline for well-formed pages and
  falls back to an exact parser-equivalent scan for unusual markup; secret
  redaction guards each regex with a literal marker; project scans use
  `os.scandir`, cached MIME suffix lookups and cached toolchain probes, reuse
  the classification head for small files and skip line splitting for shebangs;
  runtime JSON extraction pre-screens candidates and decodes at the index;
  schema validation caches compiled patterns/identifier checks and skips
  per-value allocations; AML caches parsed expressions/patterns and skips
  template regexes when no marker is present; hot-cache reads avoid duplicate
  `stat` calls and authoring reference prompts are cached. On the development
  machine (CPython 3.14), 300 KB HTML extraction drops from 53.7 to 11.5 ms,
  210 KB plain redaction from 42.1 to 1.3 ms (secret-bearing text 42.4 to
  10.1 ms), a 1,020-file project scan from 75.0 to 28.6 ms, valid 200-item
  schema validation from 3.1 to 1.9 ms and cached AML expression evaluation
  from 14 to 5 µs; differential runs over 10,000 random HTML samples and 3,000
  JSON strings matched the previous parsers.
- **Swarm memory and mission search**: `SwarmBlackboard` caches each entry's
  rendered and compressed value by version (invalidated by write/delete), and
  `SwarmGraph.search` caches lowercased node haystacks by graph revision and
  cold generation. On the same machine, a 600-node graph search drops from 0.69
  to 0.29 ms, warmed blackboard `recall()` from 1.58 to 0.35 ms and `digest()`
  from 2.74 to 0.016 ms.

On the reference RTX 4060 laptop (CPython 3.14.10, GIL lane), an instant-gateway
8-member plan with three tool turns per member and one peer-review round measured
**370 ms median before and 255 ms after (1.45x)** across nine runs each. This
isolates orchestration CPU: a real run is dominated by provider latency, and the
free-threaded lane can use the newly shorter critical sections in parallel.

Member prompts separate immutable instructions, tool descriptions and briefing
from mutable state. Peer digests, the blackboard, the member plan, unread
messages and feedback live in the user turn; the system prefix stays
byte-identical across tool turns and phases. OpenAI receives a stable
`prompt_cache_key`, llama.cpp receives `cache_prompt`, other compatible
providers use their automatic prefix cache, Anthropic receives `cache_control`
on the system and tool blocks, and cached-token counts flow back into the run
usage. A provider that rejects a cache parameter is retried once without it. If
a caller supplies complete member tasks and explicit tool grants,
the leader planning call is skipped; a feedback round where every review scores
4+ with no open issue also stops without another leader decision. When a
reasoning effort is configured, routine tool turns run at low effort while the
first turn and the final wrap-up keep the configured level. Set
`adaptive_effort: false` on a swarm node to send the configured level on every
turn instead.

These are algorithmic reductions in model and tool work. They are not a
published wall-clock comparison against a separate coding agent; use a matched
corpus, model, tool set and time budget before claiming an external speed record.

Tool calls are reliability-checked in `agent`, `swarm` and the IDE coding loop.
A read-only failure that looks temporary (timeout, connection reset, rate limit,
5xx) is retried once; writes are never retried. Deterministic failures come
back with a short recovery hint, an unknown tool id gets a closest-match
suggestion, and a third identical call is called out explicitly. These rules are
published under `swarm.reliability` in AMP discovery.

Project commands do not inherit Studio's virtual environment. `env.run`,
`code.verify` and `shell.exec` detect a project venv at the workspace root,
including lane-named folders such as `.venv-gil`, and report the resolved
`python` path. Without one, the server's `VIRTUAL_ENV` and its `bin` folder are
removed from the child environment, so a check cannot pass inside Studio's own
packages by accident. `code.verify` marks a missing linter or module as
`unavailable` with an install hint instead of counting it as a code failure.

### Real-project reads and the hot cache

Below the run cache, a process-wide hot cache keeps workspace file bytes in
RAM, keyed by absolute path and `mtime_ns`/size so a changed file is never served
stale. Its budget is a fifth of available memory (64 MiB–2 GiB) and can be set
with `MARIANA_HOT_CACHE_MB`. Writes and shell commands that may change files
invalidate entries; large and binary files are never stored.

Agent and run store snapshots are cached the same way: listing parses only
files whose `mtime_ns`/size changed, and saving, trimming or deleting an entry
invalidates it. A long run history therefore opens without re-reading every run
file, while a live run's latest save is always visible.

The decoded layer above it keeps the text and a compact `array('Q')` table of
line offsets, so a repeated `file.read`, `file.search`, `code.diagnostics` or
`csv.read` reuses the decode, the line split and the SHA-256 digest. A line
range is then a slice instead of a scan. Concurrent readers of one file
share a single decode. Its budget is a tenth of free RAM (32 MiB–1 GiB,
`MARIANA_TEXT_CACHE_MB`). These layers deliberately stay in portable Python:
the offset table, C-level decode/split and hashlib digest need no compiler, GPU
driver or operating-system change.

`file.read` now lists a directory instead of failing, follows symlinks that stay
inside the sandbox, reports binary files, streams files above 8 MB by line range,
and suggests close paths and nearby entries when a path is missing. `file.list`
takes a folder, nested pattern and recursion, and `file.tree` reports folders
too, with a depth limit and up to 20,000 entries. `file.search` uses `git grep`
in a Git work tree and falls back to the Python walker elsewhere; it scans up to
50,000 files and treats an invalid regular expression as a literal search,
returning the exact `regex_error` plus a hint with an escaped example or
`regex=false`.

Swarm tool arguments are normalised before dispatch (`file_path`, `filePath`,
`startLine`, `from`/`to`, `q`, `glob`, `cmd`, numeric strings), so a model's
spelling habit is not a tool failure and equivalent calls share the cache.
Synthesis never accepts tool-call markup as the final answer, and a member whose
reasoning consumes the visible output budget gets one compact evidence-only
repair prompt. When that still yields no visible text, the member loop receives
an empty reply so it can nudge, run the tool-free wrap-up or fall back to the
observations already collected; the member only fails with the actionable
output-budget message when nothing can be recovered. A truncated non-empty reply
is kept and usage from both attempts is counted. Short runs reserve 15% of their
budget for synthesis, and member
prompts keep the shared instruction/briefing prefix first so the first member
warms the provider cache for the rest.

A successful read-only result can also be reused by the *next* swarm run in the
same workspace. The key is the workspace, tool, normalised input and the file's
`mtime_ns`/size, so an edited file is an automatic miss; directory scans and
repository-wide tools stay run-scoped. Set `MARIANA_SWARM_HOT_AGENTS=0` to keep
reuse inside one run. The result and snapshot report `reuse_hits`,
`reuse_saved_seconds`, `reuse_entries` and the decoded-text hit counters under
`cache`.

Member signals are delivered through one deque per recipient instead of a scan
over the whole message history, and a condition variable lets a caller wait for
the next message without polling. `swarm_end` and the result carry
`signals: {sent, delivered, pending, history, quota}`.

On the 3.5k-file Shotcut checkout with the saved DeepSeek endpoint, a read-only
bug audit finished in 156 s with 46 tool calls and no failures, a targeted
three-agent audit in 56 s with 27 calls and no failures, and a four-agent
ownership audit in 93 s with 16 calls and no failures. A documentation swarm
edited only `README.md` in a disposable copy. These are observed local runs;
they are not a matched comparison against another coding agent.

`python scripts/swarm_bench.py --workspace /path/to/project --goal "..."` runs
the same path against any folder, using a saved Studio endpoint (default
`endpoint:deepseek`); add `--write` for edits and `--json` for a machine-readable
summary with phase timings and cache counters.

### Context compression (CRAFT)

CRAFT — **C**ontext **R**eduction with **A**nchors, **F**acts and **T**races —
follows the provenance-first direction of the agent-context survey: the failure
mode that matters is not only losing bytes, but losing the path or line that
proves a later claim. It has three layers:

1. **Anchors** — URLs, file paths, `path:line` references, commands, quoted
   symbols and error lines are extracted verbatim before anything is shortened.
2. **Facts** — units are ranked by goal overlap, error/decision markers, recency
   and anchor density, then deduplicated; head and tail units are reserved so a
   conclusion is never crowded out by filler.
3. **Traces** — the original text stays behind a `ctx-…` handle; the compacted
   prompt says how to request it back. Nothing is silently destroyed.

The compressor spends no model call, so it runs on every observation inside a
large team. Tool results are compressed structure-aware: search matches keep
`path:line` and match text, reads keep range/error metadata plus a bounded body,
trees keep counts and representative paths. The member observation path is
newest-first, so a long older result can no longer push the latest evidence out
of the window.

Compacted turns become an **episode card** naming the tools used, anchors, errors
and decisions, instead of only a list of handles. A run-wide evidence ledger
collects anchors seen by any member and places a compact line in every member
prompt, so the second agent can reuse the first agent's provenance instead of
re-reading the file. Handles also carry a 260-character summary and anchor list.

Default budgets are larger: 24,000 prompt characters, 8,000 observation
characters, a 400,000-character context bank, 96,000 characters per agent and
32,000 per retrieval slice. `cache` reports `compacted_raw_chars`,
`compacted_chars`, `compression_ratio`, `context_episodes`, `context_items` and
`evidence_anchors`.

**Hierarchical memory.** CRAFT compresses the active context; a separate
bounded memory keeps what should survive it. `mariana/agents/memory.py` stores
`working`, `episodic` and `semantic` items with source, key, importance, access
count and CRAFT anchors. Recall is a deterministic hybrid score: term overlap,
anchor matching, importance, per-tier recency decay and access frequency, with
a small semantic-tier prior. Consolidation merges repeated episodes, promotes
durable decisions and verification findings to semantic memory, and prunes the
store to its item budget. The IDE persists one store per workspace under
`agent-workspace/ide/memory/` and adds the best few items to a prompt as
background; `ask_user` answers become durable workspace preferences. Swarm
blackboards use relevance recall for each member's task and for review and
synthesis, instead of sending only the newest notes.

Reference direction: *Context Compression for LLM Agents: A Survey of Methods,
Failure Modes, and Evaluation* and its curated index
[`YerbaPage/Awesome-Agent-Context-Compression`](https://github.com/YerbaPage/Awesome-Agent-Context-Compression).

An `agent` node keeps its own history bounded. After about 24,000 characters it
replaces the oldest tool rounds with a ledger naming the tools already called and
keeps the goal and newest observations verbatim. An empty reply gets a
correction turn. A reply that looks like an action but cannot be parsed, or a
JSON object with no tool call, plan or final answer (including an empty
`{"final": ""}`), gets up to two correction turns instead of being returned as
the answer. Correction turns never append an empty assistant message, so a
strict provider does not reject the retry.

Run events are ordered. The terminal `run_<status>` event is appended under the
same lock that flips the final status, so a client that sees the run finish also
sees its terminal event, and late worker events are dropped instead of landing
after it.

Streaming `llm` and `agent` nodes publish coalesced `assistant_delta` and
`reasoning_delta` events (AMP 1.10). The Agents **Run & events** panel uses them
for its **Live output** pane, hides token deltas from the event log by default,
and keeps the full JSON behind each row's **Details** disclosure. The same
deltas feed a one-line live preview on the flow canvas node and the swarm card,
with character count, streaming rate and first-delta latency. Reasoning is display
only: native tool-call markup is stripped from the accumulated text, including
inside fenced code samples, before it is shown, so a thought panel never turns
into a copy of the DSML envelope.

The **New agent** button offers the short starting paths: describe the agent in
plain language, use a working template, import AML, or start blank. The same
choices appear above the agent settings when nothing is selected. Templates,
AI drafts, import/export, schedules, specs and deletion live in the **More**
menu, keeping the toolbar's primary actions to the agent picker, New, Save and
Run.

Canvas interaction stays out of the way until asked for. Double-click empty
space, press `N` or use the add-node button to search node types and place one
at the pointer. Adding a step while another node is selected wires it
automatically: into that node's single outgoing connection, or directly after
it when nothing follows yet. Dropping a palette node onto a connection inserts
it between the two nodes. Drag from a port and drop anywhere on another step to
connect, or drop on empty space (or click the port) to add the next node
already connected. `Ctrl+F` searches labels, types, ids and configuration, and
Enter cycles the matches. Double-click a node title (or press `F2`) to rename
it, click a connection to inspect or insert into it, and right-click any node
or connection for its actions. Space drags the canvas temporarily, `H` toggles a
persistent pan mode, and the minimap is draggable. Nodes follow the pointer
freely while dragging and snap to other nodes' edges and centres with alignment
guides; hold Alt to place one exactly. Multi-selections can be aligned, spread
and fitted from the floating toolbar or the inspector, and arrow keys nudge by
20px (Shift nudges one pixel).

Node cards show a one-line summary of their most important setting, so the flow
stays readable without opening each node. The connection hit area is wider than
the visible line, so thin edges remain easy to select at any zoom. The inspector
shows only essential fields first; sampling, retries, ids, positions and other
advanced options sit behind collapsed disclosures. Template and expression fields have an **Insert
variable** picker for `input`, `last`, `vars.*`, `nodes.*` and loop
`item`/`index`; condition nodes also have a **Build condition** helper for
common comparisons. JSON fields validate inline and offer a Format action.

**Run** reuses the agent's last input. The first run asks once for input, and
the caret menu offers Run with input, a dry-run Test, the Debugger and Stop.
The run panel filters events, follows the running node, focuses a node when its
event is clicked and shows step/resume controls when a debugger pauses. The
status bar reports node and connection counts, selection, run state, zoom, save
state and validation; `?` opens the full shortcut sheet.

## Concept

An agent is a directed flowchart:

- exactly one `start` node and at least one `end` node;
- `llm`, `agent` (an LLM that picks abilities itself), `tool`, `condition`,
  `assert` (a guardrail), `validate` (structured-output schema check),
  `transform`, `delay`, `human` (approval or input), `subagent` (a single-member
  delegation), `foreach`,
  `memory`, and `note` nodes;
- edges with an optional `true` / `false` branch;
- explicitly granted abilities (HTTP, sandboxed files with edit/search/tree,
  SQLite, CSV/TSV, Git inspection, memory, math, time, diagnostics, `ask_user`,
  and opt-in shell);
- optional top-level `vars` for initial values, `input_schema` for a run-input
  contract, and `format: "json"` on `llm` nodes for parsed structured replies;
  `fallback_model` on `llm` and `agent` nodes keeps a run alive when a provider
  fails;
- a durable schedule (`interval`, `cron`, or `once`).

Runs, run events, memory, sandbox files, and schedule state live in
`agent-workspace/`. Add that directory to backups if you want to preserve
automations.

**Guardrails.** An `assert` node evaluates the same safe expression language as
a condition and fails the run with an explicit message when the expression is
false. A `validate` node checks the previous output (or a rendered target)
against a documented JSON Schema subset — types, required fields, properties,
arrays, enums, numeric/length bounds, patterns and `anyOf` — and can either
stop the node or continue in warn mode with `valid` and `errors` available to a
condition. Unknown schema keywords are rejected instead of silently ignored.
Both are read-only and work in dry-run mode, so a flow can be tested without
side effects. An optional top-level `input_schema` applies the same bounded
schema subset to the run input before the first node, for manual, scheduled and
subagent runs; AMP rejects a mismatch with `invalid_run_input` and the precise
failing paths, and the validate endpoint can check a sample input without
starting a run. `llm` and `agent` nodes may also set `fallback_model`; a provider
failure is logged and the call is retried on the fallback model.

While a run is active, `GET /api/agents/runs/{run_id}/events?since=<seq>` streams
complete snapshots as server-sent events. The Agents view uses it; a script can
still poll `GET /api/agents/runs/{run_id}?since=<seq>` and get the same state.

## Quick programmatic loop

```bash
BASE=http://127.0.0.1:8765

# 1. Ask the server what it supports
curl -s $BASE/api/agents/protocol | jq '{version, node_types, abilities}'

# 2. Validate and save an AML document
curl -s -X POST $BASE/api/agents/validate \
  -H 'Content-Type: application/json' --data-binary @agent.json | jq .
curl -s -X POST $BASE/api/agents \
  -H 'Content-Type: application/json' --data-binary @agent.json | jq .

# 3. Test the logic without side effects
curl -s -X POST $BASE/api/agents/my-agent/runs \
  -H 'Content-Type: application/json' \
  -d '{"input":{"message":"hello"},"dry_run":true}' | jq .id

# 4. Poll the run
curl -s "$BASE/api/agents/runs/<run-id>?since=0" | jq '{status, steps, output}'

# 4b. Or follow complete snapshots as server-sent events
curl -N "$BASE/api/agents/runs/<run-id>/events?since=0"

# 5. Debug with a breakpoint
curl -s -X POST $BASE/api/agents/my-agent/runs \
  -H 'Content-Type: application/json' \
  -d '{"input":{},"debug":true,"breakpoints":["llm-1"]}' | jq .id
curl -s -X POST "$BASE/api/agents/runs/<run-id>/step" \
  -H 'Content-Type: application/json' -d '{}' | jq .
curl -s -X POST "$BASE/api/agents/runs/<run-id>/resume" \
  -H 'Content-Type: application/json' -d '{}' | jq .

# 6. Answer a human node that is waiting
curl -s "$BASE/api/agents/runs/<run-id>" | jq .awaiting_input
curl -s -X POST "$BASE/api/agents/runs/<run-id>/input" \
  -H 'Content-Type: application/json' -d '{"value": true}' | jq .status

# 7. Let a model draft an agent (returned for review, not saved)
curl -s -X POST $BASE/api/agents/generate \
  -H 'Content-Type: application/json' \
  -d '{"description":"Fetch a URL and summarise it in three bullets"}' | jq .agent
```

Every request that changes state needs `Content-Type: application/json`, even
with an empty `{}` body — the server uses it to refuse cross-site requests.

## Security

- Keep Studio bound to `127.0.0.1`.
- File abilities are sandboxed to `agent-workspace/files`.
- `sqlite.query` is read-only unless the ability config sets `write: true`.
  `ATTACH` is denied and every query has a deadline.
- `git.inspect` is limited to fixed read-only status, diff and log commands.
- Private HTTP targets are blocked unless the specific ability sets
  `allow_private: true`.
- `shell.exec` is disabled unless the server starts with
  `MARIANA_AGENT_ALLOW_SHELL=1` / `MARIANA_AGENT_ALLOW_OS=1` or `allow_os_access`
  is enabled. Every call additionally passes the hardcoded recursive-delete
  denylist and the configured tool permission policy; a `confirm` decision needs
  an interactive client, otherwise the call is denied.
- `ask_user` never guesses: a non-interactive client receives an explanatory
  error instead of an invented answer. Autonomous mode does not invent an answer
  either; it tells the model to decide and document the assumption itself.
- Imported AML is executable. Review abilities and URLs before running.
