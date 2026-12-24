# Changelog

All notable changes to Mariana Studio are recorded here, newest first.

## v2.4.4 — 2026-12-24

### Fixes

- Bug sweep of the editing/diagnostics path: incremental Python syntax
  diagnostics now fall back to a full parse whenever a slice reports an issue
  or contains a partial future import, so parser messages keep file-level line
  numbers and mid-file `from __future__` imports are caught; content-shared
  syntax results rewrite the issue `path` for the requesting file; and the
  semantic validator now rejects walrus expressions rebinding comprehension
  iteration variables, repeated `global`/`nonlocal` declarations after a use or
  assignment, and reports declaration conflicts at the same line and message as
  CPython. Anchor extraction keeps path anchors ahead of bare-file anchors even
  with hundreds of file tokens, cross-run hot-cache keys use canonical
  workspace-relative paths and write invalidation covers ancestor directories,
  and a malformed `runtime.json` marker is ignored instead of raising a
  `TypeError` during packaged setup.
- Large agent swarms no longer queue on the diagnostics CPU path. Compile-time
  Python syntax errors are checked by a pure-Python AST validator instead of
  `compile(tree)` (which scaled only ~1.3× at 32 threads), pyflakes' `Checker`
  reference cycles are released so checkers free by refcount (500 checks with
  GC off: 4.4 M tracked objects / 1.4 GB RSS → no growth), and a refcounted GC
  window raises the young-generation threshold only while syntax checks are
  active and restores the caller's threshold when the last check exits
  (32-thread `ast.parse`: 84–116 ms → ~31 ms median). Syntax results are also
  cached by content with single-flight parsing and the validator's per-scope
  allocations were cut. The 32-lane 64 KiB swarm-edit benchmark dropped from
  331 ms wall / 303 ms median call to ~26–33 ms wall / ~9 ms median call for
  identical copy payloads; 32 distinct 66 KiB quick checks run at ~50 ms
  median, and diagnostics hot paths never call the reference compiler.
- `code.diagnostics` and automatic post-edit diagnostics now report pyflakes
  warnings again: pyflakes 4.x messages have no `.code` attribute, and the old
  collector's `AttributeError` was swallowed, silently dropping every warning.
  Building the pyflakes annotation wrapper once instead of per annotation also
  removes a super-linear free-threaded CPython contention path (8 concurrent
  131 KiB checks: 25.5 s → 0.27 s), and `DecodedText` builds line offsets with
  `itertools.accumulate`. The pyflakes fast path also skips the no-op deferred
  annotation handlers pyflakes 4.x schedules for unannotated arguments and
  returns, avoids empty `TypeScope` setup, and `_diagnose_text` parses the AST
  once for both syntax validation and pyflakes instead of compiling twice.
- `scripts/parallel_bench.py` reports timings to microsecond precision so
  sub-millisecond runs (such as the 2-task JSON contract test) do not round to
  zero after the compression speedup below.
- Context anchors preserve complete file extensions (`foo.hpp`, `bar.json`
  were truncated to `foo.h`, `bar.js`) and no longer turn `obj.method` into an
  `obj.m` anchor. Long single-line observations no longer pay a whole-text
  case-insensitive regex scan per anchor extraction; non-ASCII lines still use
  the Unicode-aware error matcher.
- The embedded browser panel is responsive to clicks and typing again. Chromium
  now pushes live frames through CDP screencast while the panel is viewing, the
  browser worker pumps frames between commands and stops the stream when idle,
  clicks are forwarded immediately (the second click of a double click carries
  `click_count` 2), input invalidates the cached frame, and pointer moves are
  coalesced outside the input queue.
- Packaged restarts now relaunch the outer AppImage, binary, Flatpak, macOS app
  or Windows executable with the original launcher arguments instead of
  re-execing the internal runtime Python. `mstudio` records
  `MARIANA_INSTALL_FORMAT` and `MARIANA_LAUNCHER_COMMAND` when it enters the
  prepared runtime, and the Flatpak host commands restore host XDG defaults
  (`XDG_DATA_HOME` etc.) because `flatpak-spawn --host` otherwise forwards the
  sandbox `~/.var/app/<id>/data` paths.

### Studio

- Updates are format-aware across every distribution: `mstudio update` and
  Studio's update job detect git checkout, AppImage, Flatpak, standalone Linux
  binary, macOS `.app` and Windows zip; download the matching release asset
  (with redirect-host/size checks and optional `SHA256SUMS-<version>.txt`
  verification), install atomically (AppImage/binary replace, Flatpak bundle via
  `flatpak-spawn --host flatpak install --user --reinstall`, macOS bundle swap,
  Windows rename), and relaunch with the original arguments (`execv` for
  AppImage/binary, detached spawn for Flatpak/macOS/Windows). Studio exposes
  `install` metadata (`format`, `can_self_update`, `reasons`, `target`,
  `launcher`) in `GET /api/updates`, offers **Update now** for packaged builds,
  and restarts automatically after a successful update (`auto_restart`). The
  Flatpak manifest grants `--talk-name=org.freedesktop.Flatpak`; `build.py`
  exports the versioned standalone binary and `SHA256SUMS-<version>.txt`.
- Added the `mstudio` command and the `packages/` toolchain: one cross-platform
  launcher that opens Studio by default (like `zed`), forwards the Mariana model
  CLI, selects the checkout's `.venv-nogil`/`.venv` lane or prepares a per-user
  runtime for packaged builds (system Python or uv fallback, `setup`, `runtime`,
  `--device`/`--extras`/`--recreate`, `--root`), and packages Mariana Studio as
  a PyInstaller binary, Linux AppImage, Flatpak (runtime Python plus per-user
  venv bootstrap), macOS `mstudio.app`, Windows portable zip and a per-user
  installer with desktop entry, hicolor icons and AppStream metadata. Studio's
  `--root` option and `server.run(root=...)` select the data root.
- Unified the feature architecture for future expansion: `Studio` now registers
  every service through `_service(name, service)` for automatic reverse-order
  shutdown, API modules have one `API_MODULE_ORDER` registry, frontend views
  validate their names, titles, sections and navigation, and IDE capability
  sets share one definition. Added `mariana/architecture.py`, the
  `python scripts/architecture.py` inventory/audit command and
  `tests/test_architecture.py`, covering layer boundaries, API/route contracts,
  frontend wiring, service registration and the AML ability/executor mapping.
- Playwright browser automation and inspection are substantially richer:
  bounded network/console/error/dialog/download telemetry with sensitive
  headers redacted; block/mock request rules; geolocation, permissions,
  timezone, dialog policy, performance metrics and frame-tree inspection;
  snapshot collections for headings, metadata, frames, selection, console,
  errors and filtered network entries; and DOM/eval capabilities for element
  counts, existence, computed styles, roles, accessible names and state.
- `browser.act` adds double/right click, clear, typing, key down/up, drag, raw
  mouse move/click/down/up, text/URL/load-state/function waits and bounded
  downloads. `browser.dom` adds matching click/hover/press/type/clear actions
  and richer element state reads. AML/AMP advance to 1.28.

### IDE

- Large-scale editing is much faster. Automatic post-edit diagnostics run full
  syntax + pyflakes for files up to 64 KiB and a new incremental top-level
  syntax checker above that (`diagnostics.deep: false`, with explicit
  `code.diagnostics` still running the full pass). The review diff trims the
  unchanged line prefix/suffix before matching, repeated edits reuse a cached
  decoded pre-image snapshot, and agent edits evict only the written file from
  the decoded-read cache. Measured on the benchmark workspace, a 131 KiB Python
  edit dropped from 144 ms to 2.6 ms warm, a 1 MiB edit to 14.8 ms warm, and
  8 parallel 131 KiB writes from 25.7 s to 22 ms warm (217 ms cold). Added
  `scripts/swarm_edit_bench.py` and
  [`docs/editing-performance.md`](docs/editing-performance.md).
- Agent edits of an existing visible file patch the workspace stats and path
  index caches by byte delta (copy-on-write under the lock) instead of
  re-walking the whole project; on an 8,000-file workspace that avoids a
  7.8 ms stats rebuild and a 14.8 ms index rebuild per edit. Creates, deletes,
  missing snapshots and truncated caches still drop and rebuild as before.

### Agents

- Swarm read reuse is scoped per file and directory: single-file reads carry a
  per-path revision and `file.list` an ancestor-directory revision, so a file
  write invalidates that file, its ancestor listings and workspace-wide results
  while cached reads of unrelated files stay valid. Unknown-target writes
  (shell, archives, directory moves/copies, untargeted deletes) still clear the
  whole scoped cache, and in-flight results are checked against their scope
  revision before being stored. The cross-run hot cache key includes the target
  path and invalidates per path.
- Anchor extraction uses one linear token scan plus extension/path validation
  instead of whole-text lookbehind regexes: a 24 KiB JSON observation dropped
  from 5.3–6.5 ms to 0.6–1.6 ms per `extract_anchors` call, which runs on every
  swarm tool observation.
- `file.search` (Python fallback) walks with `os.scandir` entries as string
  path/relative pairs, scans literal queries once over decoded text instead of
  lowering every line, and checks ASCII files byte-wise before decoding so
  non-matching files skip decode, SHA-256 and the line table. On an 8,000-file
  tree the walk dropped from 20.7 ms to 5.3 ms, an absent search from 273 ms
  to 93 ms cold and from 82 ms to 34 ms warm. `code.diagnostics` and
  `code.symbols` use the same string walker.

## v2.4.3 — 2026-12-22

### Studio

- IDE defaults: new agent tabs start in Auto mode with reasoning effort Max,
  Fast mode on and Autonomous mode on; saved per-tab and per-workspace choices
  still take precedence.
- Swarm startup is dramatically shorter: a streaming leader plan is followed
  top-level field by top-level field so reads prefetch and the first wave starts
  while the leader is still writing criteria, todos and notes; read-only IDE
  swarms with explicit tasks skip leader planning; short-run planning defaults
  to low adaptive effort when no effort is configured; project surveys classify
  names without opening every file and skip root runtime data directories
  (`agent-workspace`, `trained-model`, `models`, `datasets`, `exports`,
  `backups`); and the IDE map and workspace watcher skip those runtime folders.
  On the development machine the repository survey dropped from about 113 ms
  to about 8 ms, and a synthetic 20,000-file tree from about 524 ms to about
  115 ms (warm filesystem).
- Skills no longer have a 30,000-character review gate or a 60,000-character
  content cap: the full skill text is reviewed, installed and returned in pages
  through `skill.read`, and the model's context window decides how much it can
  load. IDE skill listing and editing accept large `SKILL.md` files
  instead of skipping or rejecting them. Skill review, evaluate, improve, merge
  and draft use the assistant model selected in Settings (falling back to the
  first available chat model) instead of failing with "Select a model first",
  and internal exact-text skill calls can bypass the gateway's default
  24,000-character per-message clamp.
- Removed the Chat workspace and its backend: `chat_solo.py`, `chat_swarm.py`,
  `chat_tools.py`, `chats.py`, the `/api/chat`, `/api/chat/stream`,
  `/api/chat/swarm/stream` and `/api/chats*` routes, and the Chat and artifacts
  frontend views. The IDE agent panel is the single model workspace. Existing
  conversation data under `agent-workspace/chats` is left untouched.
- Swarm leader synthesis starts with a larger output budget, doubles it on retry
  up to 65,536 tokens, and retries once with low reasoning effort when a
  reasoning model spends its whole budget without visible text; a JSON answer
  under `answer`, `report`, `content` or `output` is also accepted. This stops
  swarms from repeatedly ending with "The leader could not synthesise this run"
  on high-effort reasoning models.
- Tabs can be dragged and arranged wherever a tab bar exists: shared workspace
  tabs (Skills, Models, Settings, Fine-tune, Agents details, IDE explorer, API
  examples and the Workbench dock), IDE file/project/agent tabs and document
  sheet tabs. The shared `js/sortable.js` primitive uses
  pointer drag with a small threshold, transform-only animation coalesced to one
  frame, FLIP settle, keyboard `Alt+Arrow` reordering with live announcements,
  Escape cancel and persisted order. Project tabs can still be dragged onto an
  agent tab to assign the workspace, and file/project/agent reorders mutate the
  shared state in place without rebuilding the tab bar mid-drag.
- IDE performance: typing uses `beforeinput` edit ranges to splice the editor
  line index instead of diffing the whole buffer per keystroke; bracket matching
  jumps over long gaps with native search; lexer checkpoints and editor paint
  writes are reduced; the explorer reuses window rows; streaming previews, scroll
  follow and live tool output coalesce to one animation frame; composer mention
  scanning and height measurement are bounded; and the IDE service's lazy tree
  probe, language detection, directory index and watcher do less work per entry.
- Deep frontend algorithm pass: diff parsing streams lines and word diff trims
  shared token prefix/suffix before a bounded LCS; explorer tree replacements
  unindex only the replaced subtree and selection pruning uses the path index;
  editor find uses a native literal scan and monotonic line ranges; Markdown
  block classification skips impossible regexes and table dividers without a
  dash; flowchart subgraphs use Set membership and one node-id map; and the 3D
  graph spatial-hashes label collisions, caches projected visibility and edge
  bounds for squared-distance picking and memoizes stats until the model or a
  filter changes. On the reference machine a 4 MB diff reports stats in
  1.66 ms instead of 22.8 ms, 120 word-diff pairs take 0.32 ms instead of
  7.68 ms, a 31 KB flowchart parses in 1.83 ms instead of 17.25 ms, and hover
  hit-testing on a 180-node graph takes 0.035 ms instead of 0.438 ms.
- Frontend bug sweep: `@`-mention detection now matches the legacy regex for
  control characters and Unicode whitespace; streamed tool-call JSON previews
  catch `"final"`/`"plan"` keys split across chunks even with long whitespace
  and wait for a partial ` ```json ` fence instead of sticking in Markdown mode;
  paused 3D graphs keep their frame clock current so resuming does not take a
  stale large simulation step; the token byte fallback encodes malformed
  surrogates like `TextEncoder` instead of throwing; and a spreadsheet-typed
  document without sheet blocks renders an empty state instead of crashing.
- Frontend hot paths: the composer's token meter updates incrementally from only
  the typed suffix; the document viewer toggles selection highlights in place,
  tracks plain-text length once per block and batches table/sheet rows; the
  agents designer caches node search text, reuses a node index for edges and
  nearest-edge drops, skips unchanged status/selection-toolbar rebuilds and
  allocates the minimap through `Studio.canvasScale`; paused settled 3D graph
  frames short-circuit; in-thread search coalesces input to one frame, caches
  lowercased text nodes and dedupes article highlights while transcript scroll
  reuses one layout read and only changes classes that differ; terminal and
  assistant streams append to text nodes and coalesce scrolling; markdown
  escapes lines without join/split copies; live clocks, split drags and sortable
  drags skip duplicate writes and per-frame geometry allocation.
- Backend bug sweep: skill companion reads fall back to the default page size for
  malformed `max_chars` instead of raising a type or overflow error; voice
  transcription URLs replace a full `/chat/completions` base before applying
  `api_path`, tolerate malformed saved headers and skip audio-model endpoints
  whose `audio_input` capability is explicitly off; leader synthesis respects a
  declared output limit below 4,000 tokens; early streamed-plan launch survives
  a failed plan event instead of skipping its work wave; and replacing the
  graph-refinement hint drops stale anchor index entries.
- Skills can be created from a typed or dictated description and improved with
  optional typed or dictated instructions, using the existing review gate
  before load. Studio discovers system skills installed in `~/.agents/skills`,
  `~/.claude/skills`, `~/.codex/skills` and `MARIANA_SKILL_DIRS`, lists them in
  the Skills workspace as read-only system skills, and makes them available to
  the IDE agent; loading one copies the reviewed text into managed storage.
- Voice input works even when the browser has no speech recognition and no
  local Whisper is installed: recordings are transcribed through a local
  backend (faster-whisper, whisper.cpp or Whisper CLI), a saved
  OpenAI-compatible `/audio/transcriptions` endpoint, or an audio-capable chat
  model using `input_audio`; local failures fall through to the next configured
  backend. The frontend records with `MediaRecorder` or a Web Audio PCM/WAV
  fallback when `MediaRecorder` is missing, and browser dictation remains the
  last resort. Added the installable `voice` requirement group
  (`requirements-voice.txt`, `POST /api/ide/voice/install`), endpoint
  `transcription`/`audio_input` capabilities, `MARIANA_TRANSCRIBE_ENDPOINT` and
  `MARIANA_TRANSCRIBE_MODEL`, and a refreshable voice status tooltip.

## v2.4.2 — 2026-12-20

### Agents

- Swarm plan streaming: the coordinator's incremental plan reader (`_PlanStream`)
  starts the leader's parallel file prefetch when `reads` closes and launches
  the team as soon as strategy, rounds, reads, edits (for write swarms) and
  agents are complete, overlapping the metadata tail with first-wave work.
  Criteria and todos from the tail are applied idempotently to the mission
  ledger; non-streaming or single-chunk replies keep the original path.
- Swarm runtime hardening: a deleted-and-reinstated blackboard key can no
  longer be poisoned by a stale concurrent digest/recall (epoch-guarded cache
  write-back); expired provider calls are rejected before submission and an
  abandoned queued call is cancelled instead of still running; tool calls
  re-check the work deadline after waiting for a concurrency slot, a shared
  cache result or a retry; every file-target write tool shares per-path locks
  and a shell command excludes all path writes; work-phase batches and
  autonomous deadline rolls are accounted for; prefetched review-assignment
  usage is recorded immediately and timed-out reviews report `ok: false`;
  background verification cancellation can no longer abort a run or mutate
  the ledger after it finishes; restored cold mission nodes re-index their
  anchors.
- Swarm critical-path latency dropped further: model calls no longer spawn a
  `threading.Timer` thread (deadlines live on the cancel proxy), a member turn
  accepts up to 16 batched tool calls with 16 parallel reads, prompt-fit
  checks use a zero-copy fast path, member prompt boundary tails and provider
  prompt-cache keys are cached, and large teams coalesce completion mission
  events. OpenAI-compatible provider calls now reuse a bounded pool of HTTP/1.1
  keep-alive connections with automatic stale-socket recovery (urllib remains
  the proxy/redirect fallback). Post-write verification overlaps the first
  reflection round and joins before consolidation and peer review, so test
  commands no longer add critical-path time behind reflection. Graph anchor
  updates batch through one lock/revision pass.
- Swarm IPC and shared-memory hot paths are now cached and lock-lean: channel
  sends build ids, metadata validation and digest lines off-lock while digest
  drains preformatted unread lines directly and tracks pending messages
  incrementally; message backlogs drain up to 20 per tool observation and 12
  per phase or review prompt. Blackboard recall/digest cache tokenisation,
  marker flags, rendered values and per-epoch results with batch formatting in
  one lock pass; peer digest ranking caches lowercased outputs, topic words,
  extracted anchors and relevance scores by immutable input; trace snippets
  are computed once; evidence, todo, timeline and graph digests are
  revision-cached; UI snapshots copy only their rendered tails; and dependency
  waits block on condition notifications instead of polling.
- Swarm execution batches provider calls across phases: reflection runs every
  eligible member's self-check concurrently and overlaps the leader's
  review-assignment call with that batch, peer-review assignments fan out even
  when one reviewer has several targets, dependency waves start each member as
  soon as its own prerequisites finish, and synthesis groups stay parallel.
  `cache` now reports `model_calls`, `model_peak_concurrency`,
  `parallel_batches` and `largest_batch`; the model and tool concurrency caps
  are unchanged.

### Studio

- 3D Agents bug fixes: a new run's prompt now creates the task node (the
  `run_started` event carries `prompt`), a re-seeded or restarted graph can no
  longer reuse cached projections from an earlier run, `run_started` clears
  stale pins/selection/inspector, `swarm_end` settles leader, memory, member
  and verification nodes with duplicate verification records collapsed,
  keyboard zoom keeps its target instead of snapping back, a small pointer
  jitter no longer pins a node on a click, and seeded swarm cards keep
  verification nodes and synergy links. Chat swarm cancellation now marks
  unfinished agents as stopped, attachment prompt/context caches refresh
  after edits or hydration, workspace document saves ignore a stale
  conversation after navigation, and the design preview sanitizer no longer
  skips attributes while removing them. Diagram state start/end markers are
  distinct and class/state/ER/sequence edge labels carry selection metadata.
- Conversation workspace file versions use microsecond timestamps, so the
  browser's JSON round-trip matches the optimistic version check on save.
- 3D Agents gets a large visual and interaction upgrade: a two-row glass HUD
  with phase, node/link counts, live running badge, zoom percentage, zoom
  buttons, view presets, auto-orbit and follow-live toggles, Pause and Reset;
  a node search field with match rings and `current/total` navigation; and
  clickable legend filters with live counts for Run, Agent, Thought, Tool,
  File, Verify and synergy links. Nodes now render as kind-specific 3D shapes
  with inner glyphs, specular highlights, animated status rings, pinned
  markers and labels with pill backdrops; swarm members get dashed hulls; the
  scene adds a perspective floor grid, radar sweep, orbital rings, depth glow,
  vignette, a live minimap and an orientation compass. Nodes can be dragged
  and pinned in place, double-clicked or focused to centre the camera, and
  the camera supports Perspective/Top/Front/Side presets, eased pan/zoom
  focus, and an auto-orbit toggle. Selecting a node or link dims unrelated
  elements, highlights its neighbourhood and opens a richer inspector with a
  status pill, metadata chips, clickable connections, source/target buttons,
  Focus, Pin and Open file actions. Reduced motion disables the new
  animations and camera tweens.
- Document viewing and AI-assisted editing in the IDE and Chat: PDF, DOCX,
  XLSX, PPTX, ODT, ODS, ODP, RTF and EPUB files render as structured pages,
  slides and sheets through a bounded standard-library parser (no new
  dependency), embedded images and speaker notes included. Marking text, a
  block, table/spreadsheet cells or a diagram element and describing a change
  streams a live preview through `POST /api/documents/edit`; the marked area
  updates while the model replies and nothing is written until **Accept**, with
  **Discard**/**Stop** and optimistic version checks on save. DOCX/ODT/XLSX/ODS/
  PPTX/ODP/RTF rewrite their owning format, PDF edits use a consistent text
  overlay, and legacy `.doc`/`.xls`/`.ppt` files explain how to re-save.
- Mermaid support expanded across the IDE and Chat preview panel: class, state,
  entity-relationship, gantt, journey, mindmap, timeline, gitGraph,
  quadrantChart and xyChart diagrams join flowcharts, sequence diagrams and pie
  charts, with source-line metadata on rendered elements so clicking a node,
  edge or label marks its source lines for live AI editing. The same viewer
  edits `.mmd` files in the IDE, Mermaid code blocks in Chat replies, `.mmd`
  attachments and conversation-workspace files.
- Chat attachments accept documents, extract their text for both Solo and Swarm
  prompts, persist the document bytes with the conversation, and hydrate
  previews lazily after reload; conversation workspace document reads and saves
  are available through `PUT /api/chats/{id}/file` with version conflict checks.

- IDE agent panel: pending edits now live in the bottom **Edits** activity
  bar (collapsed by default, bounded edited-files list with Review / Reject /
  Keep actions and Review Changes / Reject All / Keep All controls) instead of
  an always-visible diff pane above the transcript. The conversation is one
  vertical scroll, inline edit cards stay open when a live edit completes, and
  color-only diffs are content-sized rather than nested vertical scrollers.
- IDE diff loading can no longer pin the panel: review requests carry a
  session/change signature, abort and time out after 8 seconds, discard stale
  replies on session switches and render the session's diff immediately while
  review metadata loads. Pending edits and missing review hunks use animated
  skeleton bars with an actionable Retry state instead of a stuck
  `Loading diff…` label.
- The IDE system prompt ceiling is now 40,000 characters (the model gateway
  caps system messages at 48,000, leaving ordinary messages at 24,000), so a
  normal workspace with project
  instructions, a full project map and an active file no longer trips the
  "later sections are clipped" warning. Prompt pieces are ordered by priority:
  task, instructions and instruction files, selected/pinned/active/open-file
  context, plan and session state, then map and host inventory, with the
  untrusted-data boundary always last; when the ceiling is genuinely reached
  the trailing reference sections are clipped before the user's context, and
  the token dialog counts sections in the same order as the live prompt.

## v2.4.1 — 2026-12-18

### Agents

- Swarm output-budget recovery: a member turn that exhausts its output budget on
  hidden reasoning is retried once at a larger budget, and if the visible reply
  is still empty the member loop receives an empty reply instead of failing the
  member outright. The loop can then nudge, wrap up from the observations it
  already collected or fall back to a partial report; when nothing can be
  recovered the member still reports the actionable output-budget error, and a
  truncated non-empty partial reply is kept with usage from both attempts.
- Swarm planning, review and messaging hardening: leader `success_criteria`
  returned as a newline-delimited string is parsed as lines instead of
  characters; non-finite or out-of-range plan rounds, trace limits, review
  scores and synthesis confidence are handled safely; a reserved member id
  (`leader`) is renamed for `depends_on` edges as well as `lead`;
  `SwarmChannel.send` coerces a non-string `reply_to` before lookup; message
  compaction drops whole turns so an empty-reply nudge cannot orphan its
  observation; extracting an archive marks verification pending.
- Mission ledger hardening: graph consolidation preserves redirected edge
  `label` and `support_author` metadata, transfers the duplicate's corroboration
  author when redirected edges collide, and safely coerces non-numeric or
  non-finite round/step values in graph nodes, traces and timeline entries;
  `_apply_criteria(report=True)` returns the documented tuple even when no
  criteria exist.
- `json.query` no longer marks an exact-limit result as truncated: only results
  beyond the requested limit report `truncated: true`, including filtered and
  sliced queries.

## v2.4.0 — 2026-12-17

### Security

- Web/Studio security audit fixes: saved model-endpoint credentials stay bound
  to their origin, so changing `base_url` to another host never forwards a
  stored API key, secret header, OAuth token or provider-env key; `api_key_env`
  resolves only on its provider preset origin (or for non-secret names), and
  `api_path` rejects absolute or protocol-relative URLs. Endpoint secret headers
  are write-only in API responses (`has_secret_headers`, filtered `headers`) and
  preserved on update only while the origin is unchanged.
- Notification settings redact nested secret keys (`access_token`, tokens,
  passwords) as write-only `has_*` fields and preserve them on update.
- Login runs a dummy PBKDF2 hash for unknown, disabled or malformed accounts to
  blunt username-enumeration timing; the session cookie gains `Secure` behind a
  TLS reverse proxy (`X-Forwarded-Proto` / `Forwarded: proto=https`).
- Custom HTTP tools re-check the connected peer IP after DNS resolution, so a
  hostname cannot rebind from public to loopback/private after validation.

### Studio

- Provider API refresh: the Kimi preset and Kimi sign-in use the current Kimi
  Code models (`k3.1-pro`, `k3.1-pro-highspeed`, `kimi-for-coding`,
  `kimi-for-coding-highspeed`) and send top-level `reasoning_effort`,
  `max_completion_tokens`, preserved `reasoning_content`, `prompt_cache_key` and
  Kimi K2.6 `thinking` controls while omitting fixed sampling fields. Together
  uses `https://api.together.ai/v1`. OpenAI GPT-6 models get the reasoning family
  profile and the `developer` role. Gemini Code Assist and Gemini sign-in use the
  Gemini 4 and 3.8 Flash line-up with thinking levels, and the OpenAI-compatible
  Gemini path enables thought summaries. Anthropic `pause_turn` and
  `model_context_window_exceeded` stop reasons are handled; Ollama sends `think`,
  JSON `format` and reports cached prompt tokens; OpenRouter reasoning defaults
  and `none` effort plus flat/cache-write usage fields are read. The endpoint
  dialog also offers the `ultra` reasoning effort.
- MCP client improvements: capability discovery now treats declared empty
  capability objects (for example `"resources": {}`) as supported, so resource and
  prompt discovery works; resource templates are discovered and reported as
  `resource_templates`; server status adds `protocol_version`, `updated_at` and
  `notification_seq`. `notifications/tools/list_changed`,
  `resources/list_changed` and `prompts/list_changed` refresh the catalog in the
  background, and new routes `POST /api/mcp/servers/{id}/refresh`, `POST
  /api/mcp/servers/{id}/ping` and `GET /api/mcp/servers/{id}/notifications`
  expose refresh, latency checks and paged notification history. Tool results
  include bounded `structured` data from `structuredContent` and
  `resource_link` text; the tool catalog carries `output_schema`. Studio answers
  server-to-client `ping`, `roots/list` and (when a sampler is configured)
  `sampling/createMessage` with bounded model replies, unsupported requests
  return JSON-RPC `-32601`, and a request timeout sends
  `notifications/cancelled`.
- ACP improvements: `auto_approve` now prefers the least-privilege `allow_once`
  option, prompt timeouts send `session/cancel`, and `POST
  /api/acp/agents/{id}/cancel` cancels on demand and reports whether a running
  session was notified. The Mariana ACP agent (`scripts/acp_server.py`) streams
  model reasoning as `agent_thought_chunk`, includes the session working
  directory in its system context, and accepts `--model` to pin the model id.

### Agents

- AML 1.27 and AMP 1.27 add a full workspace, data and archive toolkit to the
  agent tools. `file.patch` applies a unified diff (up to 50 files) or an ordered
  `edits` list atomically with exact hunk matching and `expected_sha256`
  protection; `file.move` and `file.copy` move, rename and copy files or folders
  with symlink, containment and overwrite checks. `json.query` evaluates a
  bounded path language (keys, indices, wildcards, slices, recursive descent,
  filters and JSON Pointer) over JSON or JSON Lines; `json.validate` reports
  path errors against the bounded schema subset; `csv.write` writes or appends
  CSV/TSV atomically while `csv.read` adds `columns` projection and `offset`
  paging; `text.diff` compares files or inline text. `archive.list`,
  `archive.extract` and `archive.create` handle zip/tar archives with traversal,
  link, encryption, size and compression-ratio guards. `code.symbols` finds
  definitions and references across the project and `time.calc` parses, adds,
  compares, converts and formats dates and times. `file.search` adds `context`
  lines and a `files_only` summary; `git.inspect` adds read-only `show` and
  `branches` actions. Chat exposes the read tools with files enabled and the
  write tools with writes enabled; the IDE adds them to Ask, Edit and Auto and
  snapshots every file touched by a multi-file write. Existing abilities,
  routes, documents and response fields are unchanged.
- Agent tool hardening and performance: unchanged files reuse a bounded,
  signature-validated outline cache for `code.outline`/`code.symbols`,
  directory copies stream atomically instead of loading files into memory,
  and `file.search` context reads reuse decoded text lines. Bug fixes:
  `file.patch` rejects creating over an existing file and honours
  `expected_sha256` on creation; `text.diff` and JSON tools decode BOM-marked
  UTF-16; JSON filter equality is recursive and filter literals may contain
  brackets; `json.query` supports the empty-key JSON Pointer; `json.validate`
  bounds errors to the schema limit; `time.calc` reports out-of-range dates as
  tool errors; `archive.extract` accepts JSON-string member lists and gives a
  hint when matching entries were all skipped; `archive.create` refuses
  symlink sources.
- `web.search` gains result controls that preserve existing calls and response
  fields: domain include/exclude filters (also added as `site:`/`-site:` terms
  for engines that support search operators, with per-provider fallthrough when
  a filter empties a provider), exact-date plus `since`/`until` range and
  `recency` (`24h`, `7d`, `2w`, `1m`, `1y`, `today`/`week`/`month`/`year`)
  filtering with mismatch notes, deterministic relevance `score` and `sort`
  (`provider`/`relevance`/`newest`), `offset` paging, `max_per_domain` caps,
  absolute `rank`/`rN` references, `facets` (top domains, sources, providers and
  kinds), and actionable validation errors. `offset`, domain and sort options
  are normalised from the usual model spellings in the tool executor.
- `web.search` adds bounded page-text extraction: `fetch_pages` (0–5) reads the
  top results through the same guarded HTTP fetcher, converts HTML to readable
  text and returns `content`, `content_chars`, `content_truncated`,
  `content_type` or `content_error` per result plus `pages_requested`,
  `pages_fetched` and `page_failures`; a page failure never fails the search,
  and private addresses remain blocked unless the ability opts in. AML/AMP 1.26
  publishes the new parameters and fields; existing abilities, routes and
  documents are unchanged.

### Performance

- Sprint-DRV training (`mariana/model.py`, `mariana/train.py`,
  `scripts/benchmark_training.py`): time-bucket adaLN conditioning now runs the
  time MLP over the `n_time_buckets` table and projects that small table once
  per block, embedding it by `times` instead of running token-sized
  `dim -> 6*dim` modulation GEMMs and their backward passes; bucket 0 remains
  the exact zero identity. Dense Sprint-DRV `--compile` (and the automatic
  compile for long CUDA runs) now compiles corruption, mask construction,
  forward and losses into one graph with AOTAutograd compiling the backward,
  and passes the mask-annealing threshold as a device scalar so the graph does
  not recompile each step. `train_step` routes through it, the benchmark script
  uses it for `fast --compile`, and latent/SAINT, MoE, CF-LoopT and Flex keep
  their existing compiled-model path. On the reference RTX 4060 Laptop GPU,
  `--fast --compile` measured 17.56 ms/step, 233,248 byte-tokens/s and 620 MiB
  peak (previously 21.2 ms/step, 193,543 byte-tokens/s and 675 MiB), and legacy
  `--compile` 37.11 ms/step versus 42.4; eager throughput is unchanged.
  `tests/test_model.py` covers bucket-table equivalence with token conditioning
  and exact zero at bucket 0; `tests/test_train.py` covers tensor annealing
  thresholds, objective tracing/fallbacks and the compiled fast step.
- NCM training and inference (`mariana/ncm/layers.py`, `quantizer.py`,
  `tokenizer.py`, `generator.py`, `train.py`): block-diagonal hierarchy
  attention runs the prompt and each active level as independent SDPA segments
  instead of one dense quadratic mask, and `torch.split` keeps backward to a
  single concatenation of segment gradients instead of full-sequence zero fills
  per slice (attention kernels ~44→~13 ms per generator step on the reference
  GPU); RoPE tables are computed once per forward and shared by every block,
  with small fp32 inference shapes skipping the Triton launch; training paths
  remove host synchronizations (Python update counter and scatter-add histograms
  replace CUDA `bincount`/buffer reads, CPU-derived padding hints replace
  per-batch device reads, truncated rows use one index list instead of repeated
  boolean-index `nonzero`, and one full cross-entropy pass feeds both full and
  truncated nested reconstruction); robust code corruption is vectorized across
  levels, final-latent reconstruction skips the prefix stack and cumsum,
  nested reconstruction batches the truncated rows, grouped refiner weights are
  cached while the frozen tokenizer is unchanged, and RMSNorm reuses its
  autocast weight cast under no-grad. On the reference RTX 4060 Laptop GPU,
  torch 2.15, CUDA bf16 AMP, batch 32 and the 12-level 128-byte ladder (two
  alternating rounds), tokenizer step time 50.8–53.7→36.6–46.1 ms, generator
  step time 207.3–224.2→179.9–189.8 ms at the default self-condition 0.5 /
  prompt-dropout 0.1 (165.8–181.9→139.0–148.2 ms with self-conditioning off),
  and cached greedy generation 62.2–66.6→58.8–59.9 ms. `tests/test_ncm.py` adds
  segmented-attention/dense-mask parity (including padded prompt masks), block
  segment parity, final-latent reconstruction, update-counter reload, grouped
  refiner cache invalidation and padding-hint parity tests.
- Studio frontend JavaScript hot paths across `mariana/studio/web/js/`:
  `markdown.js` caches line classification, appends finished stream blocks
  incrementally instead of rebuilding the stable prefix and skips inline passes
  whose markers are absent; `highlight.js` replaces per-token slice and regex
  construction with reused sticky/global patterns, in-place token range
  shifting and character-code scans; `editor.js` adds lexer-state continuation,
  allocation-free plain token rendering and offset-based bracket/decor checks;
  `api.js` walks newline offsets in SSE frames; `dom.js`, `ui.js`, `events.js`,
  `overlay.js`, `palette.js` and `boot.js` guard writes and cache lookup data;
  `agent-graph.js` reuses spatial buckets, geometry, projections, gradients and
  label buffers; `views/chat.js`, `views/agents.js`, `views/ide.js`,
  `views/models.js`, `views/home.js`, `views/deploy.js`, `swarm.js`,
  `workbench.js`, `jobs.js`, `catalog.js`, `browser-panel.js`, `accelerate.js`,
  `training-viz.js`, `diagrams.js` and `artifacts.js` cache derived keys and
  sets, coalesce paints, batch transcript appends and tail-truncate streaming
  text. On the Node microbenchmark, Markdown `render` 0.98→0.88–0.91 ms, block
  pass 0.82→0.70–0.73 ms and 400-block stream 12.1→9.1–10.0 ms; CSS highlight
  1.25→0.37–0.63 ms, YAML 0.29→0.15 ms, JSON 0.20→0.14 ms, Markup 0.73→0.45 ms,
  Python 0.69→0.47 ms and Markdown 0.21→0.14 ms. All modules pass `node --check`
  and the asset suite (229 tests).
- Test suite and training startup: `mariana/optim.py` strips PyTorch's lazy
  Dynamo wrappers from eager optimizer methods and builds AdamW without
  importing `torch._dynamo` or Inductor (about a second per training
  subprocess); `model.py`, `ncm/layers.py` and `train.py` defer FlexAttention
  and `torch.compiler.disable` imports until block-mask or compile use;
  `finetune/__init__.py` and `finetune/trainer.py` load torch and dataset
  modules lazily for CLI preflight. `tests/test_studio_assets.py` reuses one
  Node VM worker instead of spawning a process per check, server and test
  servers poll at 10–50 ms rather than 500 ms, remote fake shells run with `-S`,
  SFTP directory creation batches commands, and the parquet training test runs
  in-process. The CPU suite (2682 passed, 14 skipped) drops from about 325 s to
  132 s; `tests/test_optim.py` guards the no-Dynamo/no-Inductor contract.
- DOM construction (`dom.js`) flattens nested children into bounded batches of
  128 and sends one native `append()` per batch instead of one per child, keeps
  a direct fast path for a single child, iterates attribute and style keys with
  indexed loops and reuses the CSSOM declaration in `setStyle()`. On the Node
  DOM-stub benchmark, 2,000 appends of 1,000 children drop from 642.4 to
  409.0 ms and make 16,000 append calls instead of 2,000,000, 40,000 nested
  elements drop from 112.6 to 87.6 ms, and 100,000 four-property style updates
  drop from 37.7 to 21.7 ms. Extreme stress workloads (100,000 flat children,
  20 appends of 50,000 children, 100,000 nested arrays and 1,000,000 style
  updates) produce identical output and also improve. The child-filtering,
  fast-path and batching semantics are covered in `tests/test_studio_assets.py`.
  See `docs/frontend-performance.md`.
- Agent Python hot paths (`toolcalls.py`, `compression.py`, `untrusted.py`,
  `permissions.py`, `tools.py`, `spill.py`, `mission.py`, `swarm.py`, `aml.py`):
  tool-call parsing pre-screens JSON object/array candidates and calls
  `raw_decode` at the index (no suffix copies or line/column scans for prose
  braces), resolves DSML tag closers in one linear pass, repairs DSML residue
  only when the marker appears and restores protected reasoning code in one
  regex pass; CRAFT anchors deduplicate incrementally, collapse clean ASCII
  whitespace without regexes and skip impossible path/URL/file/line searches;
  untrusted framing and shell permission checks add marker and simple-command
  fast paths; tool argument normalisation precomputes alias keys and compiled
  regexes; `json_safe` skips the decode round trip for scalars and spill JSON
  encoding uses one strict pass; mission graph search caches node haystacks by
  revision and the swarm blackboard caches rendered and compressed values by
  entry version. Measured on CPython 3.14: 210 KB `usable_text()` 5.4→0.18 ms,
  200 KB DSML parse 11.8→1.1 ms, `strip_reasoning_markup()` 27.4→3.7 ms, 80 KB
  `compress_text()` 46.5→7.1 ms, `compact_turns()` 40.5→12.1 ms, 600-node
  graph search 0.69→0.29 ms, warmed blackboard recall 1.58→0.35 ms and digest
  2.74→0.016 ms; tool argument normalisation 44→18 µs and simple shell
  permission check 21→6 µs. Cache-invalidation and quoted-`rm` regression tests
  were added.
- Remaining agent Python modules (`web_search.py`, `envguard.py`, `coding.py`,
  `runtime.py`, `schema.py`, `aml.py`, `hotcache.py`, `authoring.py`): HTML text
  extraction uses a pre-screened regex pipeline for well-formed markup and an
  exact parser-equivalent scan for unusual markup instead of per-tag
  `HTMLParser` callbacks; secret redaction guards each regex with the literal
  marker it needs; project scanning walks with `os.scandir`, caches MIME suffix
  lookups and toolchain probes, reuses the classification head for small files
  and avoids building a full line list for shebangs; runtime JSON extraction
  pre-screens object/array starts and decodes at the index without suffix copies
  or error line/column scans; schema validation caches compiled patterns and
  identifier checks and skips per-value list/generator allocations; AML caches
  parsed expressions and patterns and skips template regexes when no marker is
  present; hot-cache reads avoid duplicate `stat` calls and authoring reference
  prompts are cached. Measured on CPython 3.14: 300 KB HTML extraction
  53.7→11.5 ms, 210 KB plain redaction 42.1→1.3 ms (secret-bearing 42.4→10.1 ms),
  a 1,020-file project scan 75.0→28.6 ms, `classify_file` 38→21 µs,
  `inspect_file` 99→51 µs, valid 200-item schema validation 3.1→1.9 ms and
  cached AML expression evaluation 14→5 µs. HTML and runtime JSON changes were
  differential-tested against the previous implementations.

## v2.3.9 — 2026-12-16

### Studio

- Whole-Studio KISS pass: one compact, flat, token-driven visual language across
  Home, Models, Train, Fine-tune, Chat, Agents, Skills, Deploy, Settings and the
  workbench dock. The shared scale uses 4/6/8px radii, a 52px top bar, a 216px
  sidebar and 32px controls; cards and result cards are flat with 1px borders,
  and tabs, badges, fields, lists, dialogs, popovers, empty states and agent
  surfaces are denser.
- Home quick actions are compact icon + title rows with descriptions as
  tooltips, and workspace stats are inline chips. Chat composer utilities
  (attach, prompts, jump-to-latest, stop and send) are icon controls with
  accessible labels and tooltips; Models, Settings, Skills and Deploy
  refresh/utility actions are icon-only. Skills empty states span the card grid,
  and Settings no longer repeats the footer Save button.
- Dependency installer and update panels use flat progress bars without animated
  gradient borders or pulse/shimmer effects. The sidebar device chip truncates
  to one line and exposes the full device description as its tooltip.

### IDE

- The agent panel follows the editor layout: a compact header with plan and run
  pills, a plan popover, color-only diff cards, command pills, a condensed
  composer with one action row and icon-only actions, with reasoning effort,
  fast mode and autonomous mode in the model-options popover.
- Agent cards, inline word-level diff ranges and code diffs follow the One
  Light/One Dark palette tokens, and change review stays inline in the
  transcript.

## v2.3.8 — 2026-12-16

### Security

- Agent observations and derived content (tool results, files, web/MCP/ACP
  replies, skills, memory, lessons, peer messages) are framed with a per-message
  code-owned nonce, marker stems inside data are neutralised, and the untrusted
  boundary rules are appended once to IDE, Chat, Swarm and AML system prompts.
- Child processes (shells, MCP servers, browser launch, custom tools) inherit a
  sanitized environment with provider/Studio/agent secrets removed; settings
  credentials, provider auth/endpoints and custom-tool headers are encrypted at
  rest with a stdlib ChaCha20-Poly1305 vault and can be rotated.
- Network allow/deny policy and optional POSIX CPU/memory limits apply to IDE
  and Chat abilities and custom tools; approval audit rows redact argument
  previews and remote approval tokens are stored only as SHA-256 digests.

### Studio

- Autonomous unattended mode for the IDE, Chat Solo and Chat Swarm: the IDE
  composer toggle (`ide-autonomous`), request `autonomous` flag and profile key
  run with rolling step/time segments, auto-approved confirm-gated tools audited
  as `decided_by="autonomous"`, non-blocking `ask_user`, bounded exponential
  endpoint retries, empty/truncated reasoning retries at the same effort, and
  crash resume (`IdeService.resume_interrupted`, session resume API).
- Endpoint configuration accepts `max_tokens`, `max_output_tokens`,
  `max_completion_tokens`, `reasoning_effort` and capability flags (`tools`,
  `images`, `parallel_tool_calls`, `prompt_cache_key`, `chat_completions`,
  `interleaved_reasoning`, `max_tokens_parameter`). Choosing a model fills its
  best-known context, output, effort and capability profile automatically, and
  the OpenAI-compatible backend honours those flags, including using
  `max_completion_tokens` when `max_tokens` is unsupported.
- Captured HTTP/browser traffic (`TrafficService`) with WAL SQLite, FTS5
  search, route surface summaries, request replay, HAR import/export, background
  capture queue and `/api/traffic` routes; `traffic.*` tools are available to
  IDE and Chat and `traffic.get` redacts credential headers/bodies.
- Persistent interactive shell sessions (`ShellSessionService`) with ownership,
  bounded ring buffers/cursors, process-group shutdown, sanitized environments,
  `/api/shells` routes and `shell.*` IDE/Chat tools.
- Frozen-snapshot side questions (`SideQuestionService`) with SSE streaming,
  concurrency/timeout/cancel controls, history and `/api/side-questions` routes;
  IDE, Chat Solo and Chat Swarm capture snapshots before model turns.
- Unified approval registry (`ApprovalRegistry`) with persisted audit history,
  batch decisions, single-use remote links (public only for `/api/approvals/remote/*`),
  turbo and optional model-judge modes, IDE/Chat waiting integration, and
  `/api/approvals` routes.
- LLM telemetry (`ModelTelemetry`) recording latency, tokens, cache usage and
  context byte composition in WAL SQLite with optional redacted bodies; model
  failover chains with a persisted circuit breaker walk before visible output
  and expose `/api/models/health` and `/api/llm/telemetry`.
- Durable lessons (`off`/`shadow`/`inject`) with deterministic extraction,
  redaction, usage tracking and framed prompt injection; outbound notification
  channels (webhook, Slack, Telegram, Teams, email, DingTalk, Feishu, WeCom)
  with filters, test delivery and the allow-listed Telegram bridge commands;
  custom command/HTTP/script tools with `custom:<id>` catalog entries and
  `/api/custom-tools`; mission archives with `mission.list/expand/restore` and
  `/api/missions`; bundle `references/` and `scripts/` support in `skill.read`.
- `scripts/mcp_server.py` exposes a running loopback Studio as a read-only
  stdio MCP server with an opt-in bounded approval action.
- Remote servers and remote folders (`RemoteService`): encrypted connections
  for SSH, SFTP, SCP, FTP and FTPS, batched OpenSSH/SFTP transfers, optional
  paramiko password auth, direct browse/read/write/move/delete/search/exec
  routes under `/api/remote`, mirrored IDE workspaces with job-backed pull,
  push and two-way sync, conflict detection, prune and dry-run planning, and
  debounced auto-push on IDE saves. A remote panel lives in the IDE More menu and
  the `remote` settings section bounds timeouts, transfers and tree scans.
- Mariana Studio opens in its own chromeless app window when Chrome, Chromium or
  Edge is installed (`--app=URL`), falling back to the default browser tab;
  `/manifest.webmanifest`, PNG app icons, theme-color metadata and a pass-through
  service worker make it installable as a standalone PWA with no stale caching.
- DeepSeek Chat Completions support now uses the native API surface: thinking
  mode and effort mapping (`low`/`high`/`max`, `none` disables), model profiles
  for `deepseek-flash` and `deepseek-v4-pro` (1M context, 384K output, Flash
  vision), native function definitions with prior `reasoning_content` replayed
  on every assistant turn when tools are present, `max_tokens`, automatic
  context-cache usage, refusal notices and `/models` metadata defaults. DeepSeek
  no longer relies on the prompted DSML workaround; JSON/DSML parsing remains a
  fallback for local and legacy chat templates.
- Dependencies are checked on every Studio start (`DependencyManager.startup_check`)
  and missing optional requirement groups start one background pip job;
  requirement markers are evaluated for real (`platform_machine`, `python_version`,
  `and`/`or`/`not`, parentheses, version comparisons), an externally managed
  system Python or missing pip is reported with exact `.venv`/`setup` guidance
  instead of looping, and packages pip proves unavailable for this platform are
  remembered in `agent-workspace/dependencies-state.json` so later starts do not
  retry them. The dependency panel opens automatically, shows the guidance and
  platform-unavailable groups, and never auto-retries a failed signature.
- Host inventory (`mariana/system_inventory.py`, `GET /api/system/inventory`)
  scans and caches OS/distro, kernel, architecture, Python, CPU, memory, GPUs,
  display session, every executable on PATH plus Flatpak export directories
  (with all discovered paths and search) and installed Flatpak applications at
  `agent-workspace/system-inventory.json`; the IDE system prompt includes a
  compact host/tool summary.
- IDE and Chat Solo default run budgets are dynamic (`mariana/studio/run_budget.py`):
  step and time budgets scale with the resolved model context window and output
  setting (byte-denominated DRV-LM windows converted at four bytes per token),
  explicit request values and new profile `max_steps`/`max_seconds` overrides
  win, the frontend no longer hardcodes `max_steps: 40`/`max_seconds: 3600`, and
  `run_started`/`context_budget` include the applied `budget_basis`.
- Cross-platform screen capture: X11 (import, scrot, maim, gnome-screenshot,
  spectacle, xwd+convert), Wayland (grim/wayshot/gnome-screenshot/spectacle,
  compositor window geometry via hyprctl/swaymsg/i3-msg/kdotool and an
  xdg-desktop-portal fallback), macOS (`screencapture` with Quartz window
  lookup) and Windows (DPI-aware Pillow ImageGrab with a PowerShell
  System.Drawing fallback), plus `screen.capture` `region='x,y,width,height'`
  and actionable platform/display-server permission hints; `visual_environment`
  reports per-session capture methods.

### Agents

- AML/AMP 1.25 adds `system.inspect` (bounded host inventory: OS, kernel, CPU,
  memory, GPUs, display session, PATH and Flatpak executable search with paths,
  and Flatpak apps) and `script.run` (write and run scripts in Python or any
  installed language, reuse or create a virtual environment, install a
  requirements file or validated package specs, direct argv execution without a
  shell; OS access required). `env.inspect` adds a `system` block and its
  `visual` block reports display session, capture methods and a hint. Existing
  calls and documents are unchanged.
- AML/AMP 1.24 extends `file.read` with optional `max_chars` (up to 20,000),
  `symbol` (one outlined function or class) and `ranges` (up to 12 disjoint
  line spans); `file.search` reports the exact `regex_error` and a hint when an
  invalid pattern falls back to literal search; `env.inspect` includes a
  secret-free `visual` block (display, capture tools, Pillow/OCR, vision
  configuration). Existing calls and documents are unchanged.
- AML/AMP 1.23 adds `settings.autonomous` for unattended long runs: AI agent
  nodes extend their iteration budget while progress continues, confirm-gated
  and `ask_user` abilities auto-resolve (hard policy denials still apply),
  `human` nodes use their defaults immediately, snapshots report `autonomous`,
  and the step/time/iteration ceilings allow multi-day runs. Chat Solo/Swarm
  accept `autonomous` with extended budgets and the same auto-approval path.
- A swarm retry after an empty or truncated reasoning reply keeps the
  configured reasoning effort instead of lowering it, and `xhigh`/`max` are
  accepted as coordinator and member effort levels.
- Oversized IDE/Chat observations spill their full payload under
  `agent-workspace/spill/` and return a `spill_id` readable with `spill.read`;
  Tool RAG narrows large external (MCP/custom) catalogues while keeping every
  built-in tool.
- Swarm missions export/import their graph (including the cold archive),
  todolist and timeline, and each done/failed swarm archives its state.
- Failover-aware model streaming uses private per-attempt cancellation,
  telemetry lanes and the configured fallback chain; flow runtimes wrap system
  prompts and observations with the untrusted-data boundary.
- Tool-call parsing recovers nested `calls`/`input` envelopes, `list` plan
  payloads, flattened arguments beside the tool name, escaped-quote DSML
  attributes and leaked attribute fragments in tool ids
  (`calls" string="false`), so those replies execute instead of being rejected
  as unknown tools.
- Tool arguments nested under an extra `input`/`arguments`/`args` object are
  unwrapped before validation, so a native or prompted call such as
  `{"input": {"path": "massextract/gui.py"}}` reaches `file.read` instead of
  failing as a missing `path`; real free-form `params` and declared external
  `input` parameters are preserved. Every agent prompt now marks required input
  keys as `(required)` and explicitly says to place keys directly inside
  `input` without another wrapper.

### Chat

- Solo and Swarm share the new traffic, persistent shell, spill, approvals,
  custom-tool and MCP catalogues/executors, capture frozen side-question
  snapshots before model turns, inject opted-in lessons, and run confirm-gated
  tools through the unified approval registry.
- When OS access is enabled, Chat exposes `remote.list`, `remote.read`,
  `remote.search`, `remote.write` and `remote.exec` for configured SSH, SFTP,
  SCP, FTP and FTPS connections.

### IDE

- Long IDE runs are legible: a sticky run strip shows step `n / limit`,
  auto-continue count, elapsed time, current tool with a live timer and context
  usage with a **Stop after step** button; `step_budget` events drive it, and
  budget/auto-continue notices offer **Continue**, **Stop after this step** and
  **Switch to autonomous**. `POST /api/ide/runs/{run_id}/stop-after-step` stops
  at the next boundary and `POST /api/ide/runs/{run_id}/autonomous` flips a live
  run to autonomous mode. A run that closes plan steps without successful
  write/command/verification tool evidence marks them `unverified` instead of
  silently claiming completion, and the system prompt asks for evidence.
- IDE reading and verification are cheaper: `file.read` accepts `max_chars`
  (up to 20,000), `ranges` and `symbol`, shortened reads keep the full content
  behind a `spill_id` for `spill.read`, observations are capped at 16,000
  characters per call / 36,000 per round, transport keys are stripped, and a
  consolidation recap now keeps a working set (files read with line ranges,
  files changed, re-read-only-needed guidance). `file.read`
  keys are published in the prompt and ability schema; a repeated identical
  failure gets a corrective hint and warning. `screen.capture` captures the
  host screen or a window to the workspace (including rootless Xwayland active
  windows), `env.inspect` and `/api/ide` report a secret-free `visual` block,
  `vision.analyze` is hidden until configured, visual tool results render an
  inline thumbnail preview, and an attachment notice warns when the selected
  model has no image capability. Successful capture methods are recorded as
  workspace lessons.
- Shell commands that look able to modify sources (redirection, in-place
  edits, `rm`/`mv`/`cp`, mutating git/dependency commands) ask for confirmation
  outside autonomous mode, and every shell command is compared against a
  before/after workspace snapshot so files changed by a script are reported in
  `changed_files` with a review hint and transcript notice. A `file.write`
  overwrite of an existing 150+ line file adds a review hint.
- The IDE transcript and Markdown export are readable: historical Thinking
  blocks collapse to their `Thought for X s` header (live thinking still expands
  inline), the **Open Thread as Markdown** dialog defaults to a concise export
  (one line per tool, grouped **Exploration**, diff fences, check summaries,
  image links, no raw JSON) with a **Full log** toggle, tool cards render inline
  image previews, context-compaction notices show the working-set recap, and
  notices expose the budget controls.
- The IDE composer has an **Autonomous mode** toggle; autonomous runs never
  wait on `ask_user`, auto-approve confirm-gated tools with an audit entry,
  roll step and time segments on distinct progress, retry transient endpoint
  failures and empty reasoning output without lowering effort, and resume
  interrupted autonomous sessions after a Studio restart or through
  `POST /api/ide/sessions/{session_id}/resume`.
- When a reasoning model spends its whole output budget on hidden thinking, the
  IDE retries once with a larger output budget and the same configured effort;
  the failure guidance no longer asks the user to lower reasoning effort.
- The IDE adds `remote.*` tools (list/read/search/write/sync and SSH exec in
  Auto), remote workspace metadata on workspace descriptions, remote save/delete
  push notifications, the Remote servers and folders panel in the More menu,
  `spill.read`, `traffic.*`, `shell.*`, `mission.list/expand/restore`,
  `custom:<id>` and `mcp:<server>:<tool>` tools, side-question snapshots,
  approvals audit/turbo/judge integration, scoped lesson injection, skill
  bundle references/scripts in `skill.read`, traffic capture from `http.fetch`
  and the shared browser, and browser takeover/profile routes
  (`/api/ide/browser/takeover`, `/handback`, `/profiles`, `/profile`).
- Agent panel modes are per conversation tab again: the toolbar selection, the
  mode sent with each run, the context preview and the exported transcript now
  agree, and a run's mode label comes from the tool set it actually executes.
  Unknown tool ids get one focused correction request instead of a failed tool
  round, and "not enabled" errors name the actual mode with a single
  nearest-tool hint instead of listing every tool id.
- IDE focus mode expands the IDE to the full browser viewport by hiding only the
  global Studio sidebar and top bar; the explorer, editor and agent panes stay
  visible, continue live updates, and keep their pane shortcuts working.

### Fixes

- IDE: accept the `none` reasoning effort; parse resume flags and clamp or
  roll back interrupted-session budgets and profile copies; skip orphaned
  subagents on restart; filter excluded search paths before applying the result
  cap; return tool errors for malformed numeric arguments; expose skill tool
  schemas to native calling; apply turbo/judge overrides to confirm-gated
  abilities; reload the skills modal and apply profile defaults from the picker.
- Chat: redact HAR query strings; keep skills, lessons and the tool protocol
  intact before the untrusted-data rules; preserve the newest swarm briefing
  turns and long swarm replies; do not retry non-idempotent tool calls; remember
  `allow_thread` approvals; keep tool activity on provider errors; validate
  sampling options before opening SSE; include prior turns in swarm side
  question snapshots; delete conversation spill and side-question files with the
  conversation.
- Agents: cover shell keywords, grouping, `exec`, `!` and combined `sh -lc`
  forms in permission checks; treat `code.verify` as a write tool in read-only
  and review swarms; filter denied paths from Git search and inspection; scrub
  subprocess environments in transfers, browser probes and version checks;
  validate malformed AML sections, persisted memory entries and swarm archive
  imports without crashes or partial mutation; preserve first todo evidence and
  explicit blockers; invalidate cold-archive digest caches; parse dotless DSML
  tool ids in swarm members.

## v2.3.7 — 2026-12-15

### Performance

- IDE prompt and file hot paths: project maps, pinned-context candidate walks,
  parsed manifests, instruction files (by stat signature), skill directory
  listings and the prompt's browser-panel snapshot are cached and cleared by
  Studio writes, settings changes and watcher batches; SKILL.md stats still run
  on every scan so a skill edit is visible immediately. Editor reads reuse a
  bounded strict-decode/split/digest cache keyed by the file stat signature and
  return the full file without a re-join, save conflict checks reuse the shared
  byte cache, and read-only session documents and transcript summaries are
  cached by file signature/transcript identity. The workspace watcher, tree,
  file index, stats, session listing and the agent file tools walk with
  `os.scandir` directory entries instead of building a `Path` and extra
  `stat`/`lstat`/`resolve` calls per entry, keeping symlink containment checks.
  On the development machine a 1,644-file project map walk took 0.89 ms with a
  cached repeat at 1.1 µs, a cached full read of a 60,000-line file fell from
  1.15 ms to 0.12 ms, and the bounded watch scan took 4.2 ms.
- Swarm coordination stops redoing shared work: leader-prefetched files seed
  the member run cache and cross-run hot cache, identical long context-bank
  payloads share one handle, and each member sees newly finished or revised peer
  results once in its next tool observation instead of waiting for the next
  phase. Cross-member duplicate mission claims are merged atomically and attach
  attributed corroboration edges; consolidation counts distinct-member support.
  Graph claim lookups use exact and normalised indexes, no-op anchors/edges/
  updates no longer bump the revision or discard cached views, node eviction
  removes edges in one pass and anchor eviction visits only holders, todo
  progress/frontier are revision-cached, trace writes tokenise outside the lock,
  and `AgentMemory` deduplicates through key/text indexes instead of scanning
  every stored item.
- IDE frontend: explorer lookups use a shared path-to-node index kept in sync by
  lazy folder loads, refreshes, unloads and tree replacement instead of a tree
  walk; syntax highlighting keys its bounded LRU directly by source string with
  per-grammar buckets (no large combined key string); and streaming tool output
  appends its delta to the existing text node instead of replacing up to 24 KB
  per chunk. See `docs/frontend-performance.md`.

### Studio

- The provider sign-in dialog opens and copies the device-flow
  `verification_url` when a session has no `auth_url`, so the Kimi Code
  sign-in page no longer opens Studio itself and the link is no longer copied
  empty.
- The browser panel sends the Chrome user agent of the running build instead of
  Playwright's `HeadlessChrome` marker, so headless sessions no longer receive
  HTTP 403 from sites such as x.com before the sign-in page can render.
- The browser panel collapse chevron updates its icon and **Expand** label in
  both the docked header and the floating title bar, so a collapsed panel no
  longer looks unchanged.
- The browser worker stays responsive: link and form snapshots are read in one
  page-side pass, timed-out queued commands are cancelled instead of executed
  late, a busy worker reuses the cached JPEG frame, status polls skip the
  dependency probe while the browser is running, input skips the extra title
  round-trip, and navigation settling is bounded instead of waiting seconds for
  network-idle on polling pages.
- `browser.act` selects a visible enabled match when a selector matches hidden
  duplicates and fails immediately with the reason when a field is hidden,
  disabled or inert, instead of waiting out a 60–90 s timeout. `browser.session`
  ignores `kind: cookie` for cookie actions and maps `no_restriction`/`lax`
  SameSite values.

### Agents

- A peer's identical mission fact or finding is now corroboration instead of a
  duplicate node: the existing claim keeps its author, the peer's anchors and
  lineage edge are recorded with that member as the support author, and a fact
  corroborated by two distinct members promotes during consolidation. Concurrent
  duplicate claims are serialized under the mission lock, and live peer results
  reach a member's next observation without reprinting a previous version.

### IDE

- Agent-tab bug sweep: moving a tab with a conversation, draft, queue or
  attachment now confirms before the workspace-bound state is cleared, and the
  16-tab limit guards the replacement tab created when the last tab leaves a
  project. Closing, reassigning or disposing a tab releases its wake lock and
  composer/transcript overlays; stale view callbacks can no longer render into
  a reassigned tab; deleting a conversation clears every tab showing it (and is
  refused while another tab is still sending); auto-generated and renamed titles
  sync to the tab strip; and every running agent tab resumes its stream after
  leaving and re-entering the IDE view. A background agent tab now refreshes
  the shared workspace UI of the visible sibling tab (tree, open files, editor
  callbacks, terminal output, session list and diagnostics), tabs whose saved
  conversation was deleted clear the stale session id instead of retrying a 404,
  background permission dialogs answer from the keyboard, visibility changes
  reacquire wake locks for every running tab, and nested subagent runs reserve
  their session so two concurrent delegates cannot start the same subagent.
- The agent panel supports multiple agent tabs. Each tab is bound to a project
  and owns its conversation, draft, queue, review, plan, model settings and live
  run, while tabs assigned to the same project share that project's explorer,
  editor tabs, terminal and open files. Open a tab with **+**, assign a project
  from the header folder menu, the tab context menu, a project tab's context
  menu, or by dragging a project tab onto an agent tab; project tabs show a count
  badge and clicking one activates its last agent tab. Tabs and assignments are
  restored on reload. The backend now counts active runs per workspace so
  different conversations in one project can run concurrently from separate
  tabs (each conversation still allows one active turn).
- Agent edit tool cards now show the pending diff live: the service publishes a
  `tool_preview` event with the computed unified diff before the write lands,
  the card expands with it while the edit is in flight, and an unsuccessful edit
  is marked **Interrupted edit** with a dashed border. Streaming terminal tool
  cards carry a **Stop** button that cancels only that command through
  `POST /api/ide/runs/{run_id}/tools/{call_id}/stop`; `tool_result` reports
  `stopped: true`, the partial stdout/stderr is kept and the run continues.
  Live command output now flushes within 120 ms even when the process pauses.
- Web search and the news collection are unified behind the new `web.search`
  ability/tool. A provider registry covers 52 built-in providers across general
  web search (Bing, DuckDuckGo, Mojeek, Wikipedia, Hacker News),
  developer/reference sources (GitHub repositories and issues, Stack Overflow,
  Reddit), academic indexes (arXiv, Crossref, OpenAlex, PubMed, Semantic
  Scholar) and RSS news feeds for world, India, technology, science, business
  and sports (Google News, Bing News, Yahoo News, BBC, CNN, NPR, Guardian, Al
  Jazeera, France 24, DW, Sky News, CNBC, TechCrunch, The Verge, Wired, Ars
  Technica, MIT Technology Review, Hacker News RSS, The Hindu, Times of India,
  Indian Express, NDTV, Hindustan Times, Mint, Economic Times, Firstpost, Reddit
  r/news, ScienceDaily, NASA, Nature, ESPN) plus a custom RSS/Atom feed.
  `source` selects a provider, a group (`india`, `world`, `tech`, `science`,
  `academic`, `developer`, `business`, `sports`, and more) or a comma-separated
  list of providers and groups; the default web chain is Bing, DuckDuckGo,
  Mojeek, Wikipedia, Hacker News and the news chain is Google News, Bing News,
  Yahoo News. Results are merged and deduplicated, partial provider failures
  are reported in `fallbacks`/`note`, and an actionable error is raised only
  when every provider fails. `news.headlines` stays as the compatible
  feed-only path. Chat, the IDE (all modes), Swarm retrieval families,
  permissions, native tool schemas and the IDE transcript (clickable result
  rows with title/source/snippet) are wired to it; AML and AMP advance to
  1.22.
- Inline agent-edit review now paints live diffs over the actual file:
  full-row forest-green backgrounds behind added lines, red backgrounds at
  removed-line anchors (green with a red edge on modified lines), word-level
  green highlights over rewritten spans, and matching editor gutters. The file
  content and editing behaviour stay unchanged, and agent-panel tool and hunk
  diffs drop the textual `+`/`-` marker column in favour of full-row backgrounds.
- **Follow agent edits** now uses a crosshair button and follows reads as well as
  edits: completed `file.read` and `go_to_definition` calls open at the line the
  agent saw, the active file is auto-revealed in the explorer when switching
  tabs, and the explorer context menu opens a folder in the terminal.
- An opened conversation keeps the full saved thread reachable: scrolling to the
  top or pressing **Load older** prepends the next page without jumping to the
  bottom, preserves the reader's scroll anchor, and keeps loaded history
  instead of trimming it back to the newest 160 entries.
- The IDE tool path guard only resolves `path` inside the workspace for
  file-oriented tools, so `browser.session` cookie paths such as `/` are no
  longer rejected as outside the workspace. Browser tool descriptions now list
  valid `browser.act`, `browser.dom`, `browser.context` and `browser.session`
  actions, and common session-verb aliases are accepted.
- The IDE agent panel keeps live thinking in normal transcript flow: the
  thought no longer claims the full panel height or pushes the conversation
  out of view, the transcript simply scrolls to the newest output, and the
  thought stays expanded when the answer starts and after the turn completes
  instead of auto-collapsing to its summary row. The header toggle still
  collapses it to the four-line tail.
- The IDE agent panel follows a queue-first conversation flow: a collapsible
  **N Queued Messages** block with **Clear All**, next-message marker, **Steer**
  toggle, **Edit**, **Remove** and **Send Now**; editing or `Up` in an empty
  composer moves a queued message back into the draft; and queue shortcuts
  (`Ctrl+Alt+Shift+Enter`, `Ctrl+Shift+Backspace`, `Ctrl+Alt+E`,
  `Ctrl+Alt+S`, `Ctrl+Alt+Backspace`).
- Composer and transcript controls now match an editor agent panel: `Enter`
  sends, `Shift+Enter` adds a line, `Ctrl+Enter` sends and follows agent edits,
  `Ctrl+Shift+Enter` interrupts and sends now, `Shift+Alt+Escape` or the expand
  button grows the editor, `/compact` consolidates without an extra turn, and
  an **Expand Message Editor** / **Minimize Message Editor** button shows the
  state. Assistant turns expose hover/focus copy and scroll-to-user controls, a
  right-click message menu (copy, copy as Markdown, scroll, open thread as
  Markdown), page/line/home/end transcript scrolling with
  `Shift+PageUp`/`Shift+PageDown` message jumps, a **Scroll to top** button, an
  expandable **Context Compacted** notice, dismissible errors and inline thread
  title editing. Alt-only shortcuts such as `Alt+Up` now reach the active view
  and arrow-key combos resolve consistently.
- The agent panel gains in-thread search (`Ctrl+F`, `Enter`/`F3`, `Shift+Enter`/
  `Shift+F3`, `Escape`) with CSS Custom Highlight matches that do not rebuild
  the transcript, plus a **Recent prompt** corner button and **Copy Link** /
  **Copy Code** message-menu actions.
- The composer completes slash commands (`/compact`, `/new`, `/summary` and
  `/help`, with arrow/Enter/Tab/Escape navigation) and shows a dismissible
  auto-compact banner with **Compact now** and **New from summary** near the
  context threshold. Context compaction now refreshes the token estimate
  immediately after finishing.
- Editing a user message opens an inline editor (Enter resends, Shift+Enter
  adds a line, Escape/Cancel restores the bubble) instead of a modal dialog.
  Error callouts offer **Retry Generation**, and assistant turns/menus offer
  **Regenerate Response**, resending from the matching user turn.
- Review and permission workflows have keyboard shortcuts: `Shift+Alt+A/Q/X`
  allow once/thread/deny; `Alt+Y` or `Ctrl+Alt+Y` keep a focused hunk/file,
  `Ctrl+Alt+X` rejects one, `Alt+Shift+Y`/`Z` keep/reject all and `Alt+Shift+U`
  undoes the last reject. `Ctrl+Alt+Z` rejects inside a focused review panel and
  keeps its focus-mode role elsewhere. The backend keeps a bounded reject-undo
  stack (without leaving `*.orig` files) behind
  `POST /api/ide/sessions/{session_id}/changes/undo-reject`.
- Composer and agent navigation shortcuts cover page/line/top/bottom scrolling,
  user-message jumps, mode/model/effort cycling and fast-mode toggling
  (`Ctrl+Alt+M/L/R/F` and Shift variants). Conversations switch with
  `Ctrl+Alt+[` / `Ctrl+Alt+]`, and the agent panel includes a **Worktrees…**
  picker to open, create, start a thread in or remove delegation worktrees.
- Empty conversations use a centred empty state, thinking headers reveal their
  disclosure icon on hover/focus, and the composer no longer runs duplicate
  token estimation while updating the compact banner.
- Agent tool cards use a consistent structured presentation: non-streaming
  pending tools show a compact running state instead of a fake live console;
  shell/env cards show working directory, command, exit code, timeout and
  separate stdout/stderr; `code.verify` renders per-check rows;
  `go_to_definition`, code actions, skill search, Git status/diff/log,
  HTTP/browser fetches, `ask_user`, MCP and ACP replies render structured output
  instead of raw JSON; delegated subagents get a card with model, worktree
  status, output, changed files and **Open subagent**; and cards surface
  shortened-output markers, retry attempts and success hints/warnings. Fast
  tools no longer show a `0:00` elapsed time, and Git diff results without an
  edit snapshot are rendered as diffs instead of disappearing into raw JSON.

## v2.3.6 — 2026-12-14

### Performance

- Added optional fused CUDA kernels (`mariana/kernels.py`,
  `mariana/kernels_triton.py`): interleaved RoPE and SwiGLU each run one
  forward and one backward kernel, and cpu fp32 RoPE uses a complex64 multiply.
  Every fast path falls back to the portable PyTorch expression, and
  `MARIANA_DISABLE_FUSED_KERNELS=1` forces the fallbacks. Measured on the
  reference RTX 4060 laptop: Sprint-DRV dense 29.5 -> 27.3 ms/step, SAINT
  171.7 -> 144.6 ms/step, AR decode 9.3 -> 8.2 ms/token. See
  `docs/cuda-training.md`.
- The model forward hoists the draft-mask cast, folds the relative
  time/region embeddings into small delta tables, drops the cancelled adaLN
  bias, and skips the whole adaLN projection plus relative embeddings on the
  clean AR path (`zero_conditioning`). `need_verify=False` omits the verifier
  head where it is not read. Generation vectorises draft unmasking and
  speculative acceptance over each block, removing per-token device
  synchronisations; the reference MoE path sorts tokens once into expert runs
  (ONNX export keeps the portable scan); and `corrupt_batch` no longer
  materialises an extra mask pass or an extra corruption temporary.
- Swarm execution core: model calls now use a bounded reusable daemon worker
  pool instead of a thread per turn, member phases wait on one completion event
  instead of joining every worker every 20 ms, the blackboard uses an
  insertion-ordered dict plus a versioned per-key token/haystack cache with
  rendering outside the lock, the context bank uses a deque and shares one
  anchor extraction with the evidence index, graph/trace derived views are
  cached by revision, and tool type/write/read decisions use a fixed id map.
  One canonical compact JSON signature and SHA-256 now serve both tool caches,
  and reply JSON is found with `str.find` + `raw_decode`. A fast-gateway
  8-member/3-turn/1-review workload measured 370 -> 255 ms median (1.45x) on
  the reference machine; real runs are provider-latency bound. See
  `docs/agentic.md`.

### Security

- The browser panel and the browser/HTTP/download abilities reject backslashes
  in URLs. Browsers normalize a backslash to a path separator, so an authority
  such as `127.0.0.1\@example.com` can pass a hostname check and then reach a
  different host. Control characters are rejected by the same shape check.
- Custom HTTP headers are validated as tokens on both paths. Header values may
  not contain line breaks or other control characters, and a model cannot
  override client-managed fields such as `Host`, `Content-Length` or
  `Transfer-Encoding`, which could route a request through an internal virtual
  host or desynchronise the body.
- The panel's private-address route guard now stays installed after an agent
  operation until the next plain panel navigation. Releasing it at the end of
  the call let delayed page JavaScript fetch a private or metadata address after
  the agent had already received its result.
- A team member's event stream ends as soon as the member leaves or is pruned,
  instead of continuing to deliver room events to a token that is no longer
  valid. WebRTC signalling is rate-limited to 240 messages per minute per
  member; `bye` keeps a separate 10/minute allowance so a peer can still leave
  after exhausting the SDP/ICE quota.

### Studio

- The browser worker reaps a panel engine whose window was closed, stopping the
  Playwright driver even when the panel is never reopened.
- VNC/RDP viewers launched from a team room are reaped by a daemon waiter
  instead of becoming zombies, and transport probing survives a container with
  no home directory. Closing a room marks it closed under the registry lock so a
  concurrent join cannot add a member to a removed room, and the owner leaving
  now closes the room instead of orphaning one that can never be closed.

### Agents

- `SwarmContextPool` and `SwarmContextBank` treat non-finite numeric input as
  "no change" instead of raising `OverflowError`. The shared provider-call pool
  no longer counts a worker whose thread failed to start, so a transient
  thread-creation failure cannot shrink or corrupt its accounting.

### IDE

- Permission and question dialogs close when their request resolves or the run
  ends. The run now streams `permission_resolved` and `elicitation_resolved`
  events, so a replayed event log cannot re-open an already answered dialog and
  a late answer no longer produces a not-found toast. A permission request on a
  finished run returns the contract's empty decision instead of a boolean.
- Editing and resending an earlier turn now drops every protocol message after
  the edit point even when the saved history was trimmed or replaced by a
  consolidation recap. A consolidated window previously kept newer turns and
  their tool results in the next request.
- Two writes to one file in a parallel tool batch (`a.py` and `./a.py`, for
  example) now run in order under one snapshot instead of racing; the batch
  compares resolved paths before choosing parallelism.
- A continued subagent that belongs to another workspace, such as an isolated
  worktree, keeps its edits there instead of adopting same-named paths into the
  parent conversation's review.
- Removing a delegation worktree no longer refuses a session whose saved
  checkpoint still says `running` after a crash; only a live run in this process
  blocks removal.
- A queued message that has been steered into the live run is locked from Edit
  and Remove until the run consumes it, because the backend already holds it.
- The 3D agents graph settles a permission gate to approved or denied on
  `permission_resolved` instead of leaving it waiting forever.

### Model

- Added opt-in QuietAttention (softmax1) block self-attention:
  `--quiet-attention` / `Config.quiet_attention`. One implicit zero key/value
  enters the denominator as `exp(0) = 1`, so a head can abstain instead of
  forcing weight onto every visible token, which is the outlier-suppression
  mechanism proposed by Evan Miller. The sink is appended in the kernel, so
  SDPA keeps its fused backends; FlexAttention uses the exact
  `out * sigmoid(lse)` rescale; a fully masked row returns 0 rather than NaN.
  The default is off, so existing checkpoints, AR generation and GGUF exports
  are unchanged. Enabling it changes the trained function and needs a fresh or
  warm-started run; `--resume` keeps the checkpoint's choice. GGUF/LLaMA
  conversion rejects quiet checkpoints, while ONNX export is numerically
  parity-tested. See `docs/cuda-training.md`.
- Added opt-in SAINT v2 (`--latent-v2`, implies `--latent`): the thought tree
  becomes computational and every compute depth is trained. Parent-only
  hierarchy dropout forces the compressed decoder to use the coarse level; a
  zero-gated parent-to-child projection writes parent codes back into the
  continuous slots; a parent-code reconstruction loss aligns the sampled parent
  codebook with the child symbols the decoder reads; and natural batches
  randomly stop the thought loop at a shorter prefix, so the decoder is trained
  at every length (recall and grammar batches keep the full budget). Prefix
  training also reduces thought-loop compute. Every switch defaults off, so
  existing SAINT checkpoints keep their exact parameter layout and training
  distribution; `--resume` cannot add the zero-gated top-down parameters, while
  `--init-from` can warm-start them. Individual flags support ablations. See
  `docs/whitepapers/saint.md` and `docs/latent-language.md`.

### Fine-tuning

- Added **DoRA** (weight-decomposed LoRA) to Studio fine-tuning, selectable in
  the Fine-tune view or with `lora.use_dora`. A DoRA layer trains a per-output
  magnitude next to the low-rank update; its forward normalizes the frozen base
  from the weight without materialising the full `(out, in)` delta, and its
  merge path reproduces the base exactly when the adapter starts at zero.
  Adapters record `"use_dora"` and PEFT-compatible `lora_magnitude_vector`
  keys, so existing (LoRA-only) adapters load unchanged and PEFT can read both.
  Planning counts the magnitude per output feature, including GPT-2 Conv1D
  weights stored as `(in, out)`.
- Fine-tuning needs far less VRAM: the LM-head loss is computed in 256-token
  hidden slices after one backbone pass (full logits for soft-capped or scaled
  heads are kept as a portable fallback), gradient checkpointing uses the
  non-reentrant path, AdamW uses the fused CUDA kernel when present, base
  loading passes `low_cpu_mem_usage`, and CUDA runs enable TF32 and fused
  attention. Auto memory tuning now also shortens the context (down to 64
  tokens) after batch and checkpointing levers, instead of failing at batch 1.
- Fixed **QLoRA on current bitsandbytes**. 4-bit weights are stored packed as
  `(numel // 2, 1)`, so adapter rank, target shapes and validation now come
  from the layer's declared `in_features`/`out_features` instead of the
  storage shape. DoRA reads the base through bitsandbytes' 4-bit/8-bit
  dequantizers (and the HQQ/torchao equivalents) rather than treating packed
  bytes as float weights, so its magnitude and per-step weight norm are
  correct. Quantized loading now passes the compute dtype, so an fp32
  checkpoint does not leave embeddings and norms in fp32 (bitsandbytes adopts
  the input dtype); when the effective compute dtype is fp16, the gradient
  scaler is enabled even if the requested precision says fp32. Both 4-bit and
  8-bit DoRA fine-tunes were exercised end to end on CUDA, including the CPU
  merge of a DoRA adapter trained on a 4-bit base.
- Merging now refuses a quantized base for plain LoRA as well as DoRA instead
  of writing packed bytes as if they were float weights. The trainer's merge
  job keeps reloading an unquantized CPU copy, so saving a merged model is
  unchanged.
- `count_parameters` reports the logical size of packed 4-bit weights, so
  QLoRA logs and metadata no longer report half of the base parameters.
- The trainable-parameter estimate now orients DoRA magnitudes correctly:
  GPT-2/OpenAI-GPT Conv1D weights are transposed, GPT-Neo and GPT-BigCode
  (which reuse the `c_attn`/`c_fc` names with ordinary linear weights) are not,
  and embedding tables are excluded by name even when the vocabulary is not
  four times the hidden size.
- The Fine-tune view no longer sends a hidden quantization or DoRA choice after
  the method is switched away from LoRA, which made planning fail on a control
  the user could not see.

### Setup

- `python mariana.py setup` now prepares the free-threaded `.venv-nogil` lane
automatically alongside the GIL fallback `.venv`, so the wrapper runs the nogil
version by default with no manual activation step. Both lanes receive the same
requirements profile and optional extras.
- Setup installs uv with its official installer when uv is missing (respecting
`MARIANA_UV`, `UV_INSTALL_DIR` and `--no-uv`), then uses a free-threaded
`python3.14t`/`3.13t` when one exists or lets uv install one.
- `.venv-nogil` is created with `uv venv --seed` (or `python -m venv` as a
fallback) and pip is verified, fixing lanes that were left without `python` or
`pip` on machines without a GPU. A lane marked `"ready": false` in
`.mariana-nogil.json` is never selected by the wrapper until a later setup or
`scripts/venv_matrix.py create --install` repairs it.
- Added `--no-nogil` and `--no-uv`; `--recreate` rebuilds both lanes.
  `scripts/venv_matrix.py create --install` also installs uv automatically and
  seeds pip. A custom free-threaded lane path is set with
  `MARIANA_NOGIL_VENV`, which both setup and the wrapper honour.
- Hardened setup across Windows, macOS and Linux: PowerShell-to-pwsh fallback
for the uv installer, `Scripts/python.exe` handling, read-only venv retry and
locked-environment messages, tolerant probing of broken interpreters, GIL pip
repair, and warning-only fallback when uv, a free-threaded build, a wheel or an
optional extra is unavailable.
- The Windows uv installer now chooses PowerShell or pwsh **before** running
  the script. A real PowerShell failure is reported once instead of being rerun
  with pwsh and mislabeled as a missing shell.
- Setup refuses to run when the GIL and free-threaded environments resolve to
  the same or nested paths (for example `MARIANA_NOGIL_VENV=.venv`). Rebuilding
  the lane would otherwise delete the freshly created GIL venv; the error asks
  for separate `--venv`/`MARIANA_NOGIL_VENV` folders. The standalone
  `scripts/venv_matrix.py create` helper enforces the same guard.
- A failed lane setup no longer writes `.mariana-nogil.json` into an ordinary
  directory, and a rebuild only deletes a directory that is a real virtual
  environment (`pyvenv.cfg`). A mistyped `MARIANA_NOGIL_VENV` can therefore not
  turn a later setup into a recursive delete.
- An activated GIL or conda environment is now respected when a verified
  `.venv-nogil` lane exists, matching the setup documentation; `--nogil` still
  moves an activated environment to the free-threaded lane explicitly.
- `--recreate` now refuses before rebuilding anything when the running
  interpreter lives in either lane. Previously it could rebuild the GIL
  environment and only then refuse to delete the activated free-threaded one.
- Setup no longer downloads or validates uv when a usable free-threaded lane is
  already present; uv is only ensured when a lane must be obtained or repaired,
  and `--no-uv` no longer lets an installed uv download a free-threaded Python.
- `scripts/venv_matrix.py create` without `--install` keeps an existing verified
  `ready` marker instead of downgrading the lane, and no longer prints "lane
  ready" for an unverified environment. `--recreate` unlinks a symlinked lane
  instead of failing on it or deleting the symlink's target. Both setup and
  `venv_matrix create --install` clear the ready flag before pip runs, so an
  interrupted or failed install cannot leave a stale verified lane.
- The dependency status is resilient to a broken environment: an unreadable
  distribution version is reported as missing, and a corrupted pip spec is
  reported as `pip: false` instead of failing the status route. An explicit
  empty group selection is rejected with an actionable 400.
- The core bootstrap (`ensure_core`) treats a corrupt `torch`/`numpy` spec as
  missing and invalidates the import cache after pip installs, so a repaired
  environment is visible immediately. Browser cache probing also survives a
  container with no home directory.

### Updates

- Git output is now read with `LC_ALL=C`/`LANGUAGE=C` and no pager in both the
  CLI and Studio jobs. A localized "no local changes to save" message could
  previously look like a saved stash and make the update pop an unrelated older
  stash.
- A restored local `VERSION.txt` edit no longer hides a fast-forward: the update
  also treats git's `Fast-forward` output as a change, so Studio still asks for
  a restart and reports the new code instead of claiming the checkout was
  already current.
- Studio runs the read-only git preflight outside the update manager's lock, so
  status requests do not wait for `git status`. Failed automatic checks now
  retry on the documented two-minute backoff instead of waiting for the next
  six-hour interval, and preflight failures only suggest switching away from a
  detached HEAD when that is the actual blocker.
- A failed, cancelled or interrupted update now restores the stash before the
  error propagates. Ctrl+C during the fetch and a cancelled Studio update job
  can no longer leave local changes hidden in `git stash` without saying so.
  When a restore conflict leaves markers in `VERSION.txt`, the reported version
  is the first real line instead of a `<<<<<<<` marker.
- `mariana update --check` now says when the checkout is newer than the latest
  published release instead of calling it "up to date", and
  `MARIANA_NO_RESTART` accepts the same truthy values as the other environment
  switches.
- A cancelled Studio update now really does restore the stash: the cleanup pop
  runs with cancellation suppressed and is not exposed to a second cancel, and
  a cleanup failure is still logged for a cancelled job. The CLI now prints the
  stash-restore warning, and a `git stash pop` that cannot start is reported as
  an actionable stash message on both the success and failure paths.
- A failed automatic check now retries after the documented two-minute backoff
  even though the failed result is cached for ten minutes; the cache no longer
  hides the shorter retry window.
- A later no-op update no longer clears a restart that an earlier update already
  requested. Restart also supports a `python -m mariana studio` start, which is
  rerun as `-m mariana` instead of executing `__main__.py` directly (that form
  broke the package's relative imports).
- `update_check_hours` is now a validated Studio setting (1–168 hours, default
  6), so the documented automatic-check interval can actually be changed.
- `run_git` stops its child when the output callback fails instead of leaving
  git running unobserved, and the update panel reports a check that outlives its
  polling budget instead of silently flipping to "up to date".

### NCM

- NCM generator training can sample `N` levels per micro-batch
  (`--sample-levels` / `--ncm-sample-levels`). The hierarchy mask makes levels
  independent, so the sampled chunks are packed into one exact forward pass and
  the `K/N` reweighted loss is an unbiased estimate of the full level objective.
  Evaluation and `FREE` still use every level. Measured on the reference RTX
  4060 laptop, batch 32 and the 12-level ladder: 178 ms/step with all levels,
  73 ms with 6 (2.4x) and 55 ms with 4 (3.2x); those timings used the old
  self-condition `0.25`. Byte auxiliaries reject sampling because they
  reconstruct the full hierarchy.
- NCM tokenizers now seed each codebook from the first batch's residual vectors
  and scale dead-code recovery by the level's expected occupancy. On a 6.4 MB
  code corpus this raised codebook usage from 5.3% to 51.6% and reconstruction
  accuracy from 95.1% to 99.8% at step 100.
- NCM codebook EMA updates now run after each level's codes have been looked
  up, so the reconstruction and VQ losses are measured against the entries that
  produced the codes instead of entries already changed by this batch's update.
- New NCM runs default to corruption `0.7`, self-conditioning `0.5` and robust
  tokenizer decoding (`--robust-recon 0.5`). The decoder is trained on latents
  rebuilt from corrupted codes, matching the generator's free-running error
  distribution. On a 6.4 MB held-out code corpus at 300 tokenizer + 300
  generator steps, the 3-level ladder moved `free_bytes` from 0.109 (reference
  `0.5`/`0.25`, robust 0) to 0.165 with teacher accuracy 0.400; the 12-level
  ladder moved from 0.091 to 0.119. `--sample-levels 2` kept 0.166 while cutting
  the 300-step generator from 30.5 s to 23.3 s. Old checkpoints resume with
  their stored values (a missing `robust_recon` loads as 0).
- Nested tokenizer reconstruction decodes the selected hierarchy only for rows
  whose sampled cutoff is below the final level; full-cutoff rows reuse their
  full logits, removing a duplicate decoder pass without changing the loss.
  NCM blocks also use the shared fused SwiGLU kernel when it is available.

## v2.3.5 — 2026-12-11

### Security

- Removed the bundled Google OAuth client secret from
  `mariana/studio/models/auth.py`. Gemini sign-in now reads
  `MARIANA_GEMINI_CLIENT_ID` and `MARIANA_GEMINI_CLIENT_SECRET` from the
  environment, never writes them to disk, and explains the configuration when
  they are absent. This prevents GitHub push protection from blocking the
  release and keeps a shared credential out of the repository. See
  `docs/provider-login.md`.

### Studio

- Added the Studio-wide **Workbench** dock: a project terminal, the shared
  authenticated browser and a Mariana assistant available from every workspace,
  including Skills. The assistant can read the open page and terminal output;
  the browser can capture the page as Markdown or draft a reviewed skill from it.
  Terminal sessions stream `start`/`output`/`done` events, keep a per-session
  folder, stop whole process groups and offer model-written commands for review.
- Added a unified **Settings** workspace for appearance, workbench, MCP/ACP,
  team, access control, models, updates and about. One validated document, one
  save; write-only TURN credentials are reported as presence flags. See
  `docs/settings.md`.
- Added optional **user access control** for RDP and publicly reachable
  deployments: enabling sign-in seeds the default `admin`/`admin` account,
  administrators create, edit and remove accounts and roles, and every signed-in
  account can use the workspaces. PBKDF2 passwords, HttpOnly sessions and a
  sign-in gate; there is no lockout or read-only role policy. See
  `docs/access-control.md`.
- Added the **Team** panel to the IDE with the same dock, resize, side and hide
  controls as the other panels: presence, chat, peer-to-peer WebRTC voice, video
  and screen sharing, STUN/TURN configuration, and VNC/RDP viewer brokers with
  platform capability detection. Media never passes through the server. See
  `docs/team.md`.
- Added **MCP** server support (stdio JSON-RPC, initialize handshake, tool,
  resource and prompt discovery) and **ACP** agent support. MCP tools appear to
  the IDE agent as `mcp:<server>:<tool>`; external agents appear as
  `acp.prompt`. Settings starts/stops each process and shows its tools. Mariana
  can also act as an ACP agent through `scripts/acp_server.py`. See
  `docs/integrations.md`.
- The syntax highlighter now tokenizes nested languages instead of falling back
  to plain text: HTML `<script>`/`<style>` with JSON/TypeScript variants, CSS and
  JavaScript attribute values, JavaScript template expressions and tagged
  `html`/`css`/`sql`/`json`/`graphql` templates, JSX/TSX tags and expressions,
  and Markdown fences plus embedded HTML. State survives line boundaries. See
  `docs/syntax-highlighting.md`.
- The dependency installer now includes an **Embedded browser** group. It
  installs `playwright` and then downloads the matching Chromium build with a
  fixed `python -m playwright install chromium` step, skipping the download when
  a system Chrome, Chromium or Edge is available. The installer detects the
  browser revision Playwright actually expects, so a stale cached build does
  not masquerade as ready.
- The IDE has an authenticated browser panel (`Ctrl+Shift+G`). It runs a
  persistent real browser with its own profile, streams the live viewport into a
  resizable dock, and forwards clicks and typing so you can sign in while the
  coding agent works. `browser.fetch`, `browser.act` and `browser.screenshot`
  use that same session and may omit `url` to work on the current page, under
  the existing OS-access opt-in. The profile lives in
  `agent-workspace/browser/profile`; cookie values are never returned to the
  model. The browser menu can open, switch and close tabs, save or restore a
  named session snapshot, and clear cookies and current-site storage. See
  `docs/ide.md`.
- Model providers now support direct sign-in alongside API keys. Claude Pro/Max
  uses the Anthropic OAuth code flow, Kimi Code uses the device flow, and Google
  Gemini uses the Gemini CLI OAuth flow with the Code Assist transport. Tokens
  are stored write-only in `agent-workspace/provider-auth.json`; endpoints only
  reference the provider, refresh before expiry and report signed-out state.
  See `docs/provider-login.md`.
- Saving a provider or completing a direct sign-in now fetches the live model
  list from the provider (OpenAI-compatible `/models`, Ollama tags, Anthropic or
  Gemini) and fills the model field; fetched lists are cached for five minutes
  and refreshed on demand. Provider sessions persist across restarts and refresh
  automatically until the user signs out.
- Chat and the IDE agent accept up to eight image or text-file attachments by
  picker, paste or drag-and-drop, with a compact attachment strip. Chat already
  supported images; the IDE now also accepts UTF-8 code and text files, which
  travel as named `<attached-file>` text parts.
- The IDE terminal can turn a natural-language request into one command for
  review (`? …`, `ai …`, or the sparkle button). The suggestion is never run
  automatically and goes through the normal shell opt-in when confirmed.
- Every IDE panel now has a compact layout control at its top right. The menus
  move the explorer and agent left or right, stack the agent below the editor,
  dock the browser and terminal bottom or right (both can share the right
  column), apply compact/comfortable/wide size presets, open the full layout
  menu and hide the panel. The browser and terminal dividers are full-edge
  splitters like the explorer and agent: drag, arrow keys, double-click or
  Enter to hide, Home to hide and End to widen; the right dock shares one
  width. Moves morph with the View Transitions API where supported; resizes
  animate through registered size properties; pointer drags stay 1:1 and
  reduced-motion preferences disable the animation. The browser can now dock
  beside the editor as well as below it.
- IDE panels can be resized, collapsed, stacked, swapped (explorer right, agent
  left) and the terminal docked bottom or right; the choice is remembered.
- Added Paper, Forest, Rose and Midnight themes alongside System, Light and
  Dark, with a picker in the theme menu and Models → Runtimes & settings. See
  `docs/themes.md`.
- The updater now stashes tracked local changes before a fast-forward and
  restores them afterwards; a conflicting restore keeps the work in `git stash`
  with an actionable warning. Update-complete now offers **Restart Studio**,
  which re-execs the server with the same host, port and flags.
- Added the Skills workspace: an open-source catalog with a model-backed security
  review (URLs, IPs, FQDNs, prompt injection, destructive actions, exfiltration,
  obfuscation), install/uninstall, load/unload, evaluate, improve and merge.
  Enabled skills guide Chat, swarms and the IDE agent. See
  `docs/skills-marketplace.md`.
- Skills are now retrieved from a cached metadata graph instead of injecting
  every installed skill body into the prompt. Up to 24 enabled skills keep the
  direct list; a larger collection (tested with 10,000) enters the prompt as a
  bounded index (about 1,800 characters) and the model calls `skill.search`,
  then `skill.read` for the ids that fit. The graph uses BM25 with one-hop tag
  expansion, reads only skill metadata, and is cached in memory and in
  `agent-workspace/skills/.graph.json`, rebuilding when a skill file changes.
  Chat Solo, Chat Swarm and the IDE expose `skill.search`; reads still require
  a safe review of the exact current text.
- Team rooms can use twelve connection methods: automatic WebRTC, direct LAN,
  SIP/VoIP, Bluetooth PAN, LoRa/packet radio, satellite, MANET mesh, Reticulum,
  Yggdrasil, ZeroTier/Tailscale, Tor and serial/AX.25. Each method has a media
  hint and ICE profile; Settings chooses the default and an allow-list. See
  `docs/team.md`.
- Access-control sessions no longer expire. Sessions are persisted as SHA-256
  digests and survive a Studio restart. The topbar lock button shows an opaque,
  top-layer lock screen while jobs and streams keep running; the server answers
  every other API route with `423 Locked` until the account password unlocks it.
  See `docs/access-control.md`.
- IDE and workbench panels can float into draggable windows, collapse to their
  title bar, and resize from all four sides and corners while floating. Position,
  size and state are remembered per panel. See `docs/ide.md` and
  `docs/workbench.md`.

### Fixes

- The IDE browser panel no longer prefixes `about:blank` into the invalid
  `https://about:blank`, and the server rejects malformed hosts and ports with a
  clear 400 before Playwright sees them. Address submissions are serialized, a
  typed address is not overwritten by the status poll, and a failed navigation
  keeps the attempted URL in the focused field, so repeated Enter cannot queue
  reloads or replace the text with the old page.
- The IDE browser panel now runs its Playwright browser headless by default, so
  a separate Chrome window no longer competes with the dock; set
  `MARIANA_BROWSER_HEADLESS=0` to request a headed window. A closed session is
  reported as such with an **Open browser** action instead of the raw
  `Page.screenshot` protocol error, and the empty-state overlay is centered in
  the panel.
- Headless Chromium now prefers Playwright's full build in the new headless mode
  over the old headless shell, falls back to an installed Chrome or Edge, and
  adds `--disable-dev-shm-usage` for containers. `browser.fetch`, `browser.act`
  and `browser.screenshot` use the same launch policy outside the panel, so they
  keep rendering when the Playwright download is missing but a system browser is
  installed; a missing build now names the exact `playwright install chromium`
  or `install-deps` command instead of surfacing a raw protocol error. See
  `docs/ide.md`.
- Browser frames no longer allocate a Blob and object URL several times a
  second; the panel loads the same-origin JPEG directly and boosts its cadence
  after input. The browser worker prioritises input, navigation and agent calls
  over screenshots, and frame metadata skips a redundant title round trip.
- Team signalling is filtered per recipient, unauthenticated room reads hide
  signalling entirely, unchanged media heartbeats publish nothing, and stale
  presence pruning and transport probing are throttled.
- Editing a message after a tool-using turn keeps the completed turn and its
  observation instead of truncating the model history mid-turn. Declining a
  structured question resolves the run immediately, **Allow for this thread**
  actually grants the tool, a denied write leaves no phantom review entry, and
  reverting every hunk of a created file deletes it.
- Skill review sends the whole bounded body instead of silently cutting the
  tail, installed reviews survive later proposals, uninstall reports a folder it
  could not remove, and the skill graph drops edited or deleted bodies.
- A metadata-only chat save (pin, rename, model change) no longer rewrites the
  2,000-message read window back to disk and delete older history. A failed
  message edit, delete, pin or rename rolls the UI back instead of leaving a
  state the server never accepted. Stop now returns from a blocked Solo tool
  promptly: tools run in a worker, the stream emits keep-alives while waiting,
  and the cancellation signal reaches the executor.
- Cancelling an agent run closes its in-flight node, and a leader's unmatched
  unmet criteria no longer promote every open criterion to done. AML cycle
  validation is iterative, so very long valid flows do not hit the recursion
  limit. Writes through a symlink inside the workspace are refused.

### Agents

- AML 1.20 and AMP 1.20 add four browser abilities: `browser.dom` (query and
  mutate elements, attributes, HTML and form values), `browser.eval` (evaluate
  one JavaScript expression), `browser.context` (tabs, viewport, headers,
  offline and media emulation) and `browser.session` (redacted cookies and
  storage, set/clear site data, and named session snapshots). They use the IDE's
  shared authenticated panel, require OS access, and are additive: existing
  documents and routes are unchanged. See `docs/ide.md` and
  `docs/whitepapers/aml-amp.md`.

## v2.3.4 — 2026-12-08

### Training

- CUDA training now configures TF32/high-precision fp32 matmuls, enables the
  fused SDPA backends, and uses `causal_attn=True` (FlashAttention with no
  materialised mask) for clean causal passes in legacy AR training,
  generation prefill and latent summarisation. adaLN modulation and residual
  gating use `addcmul`, and SwiGLU uses an in-place SiLU. Dense and
  latent/SAINT CUDA runs of 1000+ steps enable `torch.compile` automatically;
  `--no-compile` forces eager and `--compile` forces it earlier. SAINT's cached
  thought steps no longer allocate all-true attention masks, and its dynamic
  cached shapes compile profitably before falling back to eager. Sparse-MoE
  auto-compilation stays off: `torch.compile` graph-breaks the grouped FFN to
  preserve its CUDA kernel, and the net gain is architecture-dependent (faster
  on a shallow profile, slower on the default deep MoE + SAINT profile).
  Studio passes its compile toggle through explicitly. See
  `docs/cuda-training.md`.
- Sparse-MoE training no longer reads the expert sizes back to the host during
  the forward pass; the grouped weight-gradient backward performs that one read
  and keeps the serial per-expert GEMMs, which measured faster than a padded
  batched GEMM on the reference GPU. Gate/up fusion and all routing and
  gradient-parity guarantees are unchanged.
- FlexAttention is now selected only with `torch.compile` and a head size of at
  least 16. Its eager fallback materialises the score matrix and measured more
  than five times slower than the equivalent SDPA mask, so a `--flex` request
  without compilation is declined with an explanation instead of silently
  taking the slow path.
- Added CF-LoopT (`--cf-loopt`): a cross-frequency fast/slow loop state with
  zero-initialised depth FiLM and input injection, curriculum depth sampling,
  and any-depth loop probes with weighted CE, an entropy-regularised
  early-exit signal, and KL self-distillation from the stop-gradient
  final-output distribution. Every main-path output is zero-initialised, so
  enabling it on a base checkpoint starts at the baseline forward. GGUF/LLaMA-
  safetensors export refuses CF checkpoints; ONNX and raw safetensors keep the
  full model.
- CF-LoopT now trains an auxiliary exit head with an agreement BCE, a
  ponder-style expected-depth cost, and a geometric halting-prior KL
  (`--w-cf-exit`, `--w-cf-ponder`, `--w-cf-prior`, `--cf-prior-lambda`), and
  exposes an eval-only, cache-free sequence halting rule through
  `--cf-halt-threshold`. The head never changes the returned logits, halting is
  ignored for cached or training forwards, and `0` keeps canonical depth.
  Resuming a CF checkpoint saved before FiLM or the exit head existed upgrades
  only those known additive keys; any other layout mismatch is still refused.
- CF-LoopT construction no longer consumes RNG before the shared model is
  initialised, so a same-seed baseline and CF arm start from identical weights.
  Cached forwards now reject `n_loops != max_loops` instead of building a cache
  whose length does not match the flattened depth, and NCM training rejects
  CF-only flags instead of silently ignoring them. Studio Deploy now offers CF
  checkpoints only ONNX and raw Safetensors, and the export job passes `--raw`
  for that format instead of failing on the LLaMA conversion.

### Fixes

- Added project-wide memory failsafes. `tests/conftest.py` now keeps the
  default suite CPU-only (`MARIANA_TEST_CUDA=1` opts into the CUDA parity
  tests); `mariana train` preflights RAM/VRAM and reduces batch and gradient
  accumulation before a step can thrash the host, with
  `MARIANA_ALLOW_LOW_MEMORY=1` as the only override. Studio's Transformers and
  Mariana backends check a model's weight size before loading and convert any
  backend OOM into an actionable `ModelError` after freeing the device cache.
  Fine-tuning also checks host RAM before loading base weights. On the
  frontend, every canvas now goes through `Studio.canvasScale`, capping the
  backing store at 8 MP and DPR at 2 so a 4K/high-DPI window cannot allocate an
  unbounded surface. See `docs/resource-safety.md`.
- The IDE terminal now runs `cd pkg && command` through the shell instead of
  treating the whole line as a folder name, can enter ignored folders such as
  `node_modules` and `.venv`, applies a `cd` back to the workspace root, reports
  a failed `cd` as a warning, rejects invalid UTF-8 and oversized timeouts, and
  stops its child process when the panel is closed, the workspace is deleted or
  Studio shuts down.
- Terminal streaming and the agent panel no longer force-scroll a reader who has
  scrolled up; long output shows an explicit omission marker instead of silently
  dropping its head.
- A 64-member swarm prompt now lists its own lead and subagents plus a bounded
  peer sample, so tools and the member's task survive elision; the shared plan
  seed is compacted to fit `max_memory_chars` instead of silently disappearing.
- Team-lead reviews are guaranteed a share of `max_reviews`, and pipeline swarms
  run in dependency order rather than plan order.
- Nested or cyclic team leads render each agent once in the swarm card, failed
  members keep delivered output visible beside their error, and a model that
  streams visible text without separate reasoning no longer shows only
  "Waiting for the model…".
- A truncated final swarm card is merged by member id, so it no longer drops
  agents the live board already displayed; the card also preserves an expanded
  member's scroll position and focus across live repaints.
- Swarm `review_count` reports the real total rather than the number of review
  rows left after truncation, and a persisted swarm card keeps its timeout,
  assembly, criteria, gap and error fields.
- AML flow swarms render the `lead` field and accept up to 64 explicit members
  instead of 12.
- SAINT's next-action grammar loss now trains the logits that produced each
  sampled symbol instead of a one-step lookahead the hidden state had not seen;
  the order head ignores equal adjacent symbols instead of fitting contradictory
  labels; a local window narrower than one `key op key` triple skips the
  grammar curriculum instead of writing the right operand into the continuation;
  and over-subscribed recall/grammar fractions are rejected instead of silently
  starving the grammar task (`saint.py`, `latent.py`).
- SAINT's draft cross-attention no longer reads its own denoising targets. The
  latent context ends at or before the earliest diffusion draft position; when
  the configured window leaves no safe natural context, the compressed loss is
  still trained but its memory is withheld from the draft (`train.py`,
  `saint.py`, `latent.py`).
- NCM's legacy optimizer migration maps every saved moment to the parameter
  that produced it rather than to the same position in the reordered
  decay/no-decay groups; integrated `train --resume` keeps the checkpoint's
  prefix-noise, prefix-dropout, byte-weight and free-byte-weight settings; and
  `--flex` is rejected on CPU/MPS with an actionable message instead of failing
  at the first backward (`ncm/train.py`, `ncm/cli.py`, `ncm/generator.py`).
  Fine-tuning also refuses an output name that would overwrite the base NCM
  generator's companion tokenizer (`studio/finetune/native.py`).
- Hugging Face fine-tuning accumulates token sums and normalises once per
  optimizer step, so the objective no longer changes with `grad_accum` or with
  unequal assistant-token counts; validation OOM retries keep their starting
  index and no longer double-count earlier examples or skip the tail; and a
  context limit discovered only after the weights load rebuilds the tokenized
  examples at the model's real limit (`studio/finetune/trainer.py`).

- Graph consolidation no longer leaves an edge pointing at a merged-away node
  when the redirected edge already exists: the duplicate's key is removed before
  the replacement is inserted, so `coverage()` cannot count edges that the
  snapshot and card would hide.
- A malformed agent dependency cycle drops only the edges that close the cycle.
  The rest of the plan keeps its order, so a chain such as *read → patch → test*
  still runs in waves instead of being flattened into one parallel burst.
- A planned todo can no longer stay owned by an agent that the hard agent
  ceiling dropped: owners are pruned against the members that are actually
  built, not the untruncated leader plan.
- A later successful phase clears a blocker that a failed phase imposed, while
  an explicit blocker (one with a recorded reason) still survives; the todolist
  now matches the documented rule instead of leaving recovered work `blocked`.
- An ability definition with a malformed `params` entry no longer aborts leader
  planning: non-object entries are dropped at the tool boundary and input keys
  are rendered defensively.
- A work or revise turn can no longer record a peer review through the generic
  `actions` list; reviews are accepted only in the review phase, matching the
  protocol and the top-level review action.
- The graph frontier lists intents before unresolved hints, keeps intents when
  the view is truncated, and fills the remaining room with the newest hints.
- A saved Chat swarm card keeps its `timedOut`, `assembled` and `error` state,
  so a reloaded time-limited or assembled run no longer reads as a plain "Done".
- The mission graph protects exactly one goal from eviction, so a run that adds
  several goals cannot push out every intent and fact. Todo dependencies that
  point at steps omitted by a later planner update are dropped, so a completed
  prerequisite no longer blocks its dependants forever. A single-string anchor
  is treated as one anchor instead of individual characters.
- Saved Chat swarm cards keep the bounded `todos`, `graph` and `trace` state
  across a reload instead of silently dropping it during sanitisation.
- Chat file previews read at most the preview window instead of loading an
  arbitrarily large text file. Chat swarm admission is checked again when the
  stream starts, closing the prepare/stream race.
- `JobRegistry` closes a child's stdout, replaces invalid UTF-8 instead of
  aborting on it, terminates an orphaned child after a reader failure, and uses
  daemon timers so cancellation cannot delay process shutdown. Other subprocess
  readers use the same replacement decoding.
- The IDE external-workspace registry accepts a single string where a path list
  is expected, and the test HTTP helper closes its `HTTPError` response.
- Mission ledger integrity: todo ids stay unique when a generated id collides
  with an explicit one, `mark_owner` can no longer reopen completed steps, and
  member `todo_add`, `done` and `block` refuse pre-completed, pre-assigned or
  unowned steps. Priority `0` now outranks `5`, planner todos naming unknown
  members are unassigned instead of stranded, abandoned members no longer leave
  intents or todos active, and an abandoned run does not duplicate the member's
  fact. Criterion matching no longer accepts substring collisions (`error`
  matching `no error`), unknown `link` kinds are rejected instead of coerced,
  and a failing mission operation returns an actionable message instead of
  aborting the member turn.
- Trace storage: trimming no longer calls `popitem(last=False)` on a plain dict,
  `get()` accepts scalar, list and object ids, `kinds` filters accept a scalar
  or any case, and `search`/`frontier` replies stay valid JSON instead of being
  cut off mid-object.
- Mission views: a graph snapshot no longer overflows its node limit when the
  protected goal and criteria fill it, blocked hints and intents remain visible
  in the frontier, digest and report, the IDE keeps the goal and criteria in the
  graph instead of slicing to the last 14 nodes, and a saved swarm card with a
  non-object `mission` no longer breaks the summary.
- A worker that raises now closes its mission state: its intent and owned steps
  become `blocked` and its error becomes a hint, instead of leaving `active`
  work in an otherwise successful run. A member abandoned at the deadline can
  no longer mutate the ledger.
- An appended todo starts from its own fields, so adding a step with the same
  text as a finished step no longer inherits its `done` status, owner, evidence
  or priority. Criterion ids are matched as whole normalised labels, so
  `{"id": "error"}` cannot verify `no error`, and members can no longer anchor
  the leader-owned goal or criteria. A graph snapshot clamps a zero or negative
  edge limit instead of returning an unbounded slice.
- Planner-authored todo ids, dependencies and owners are canonicalised, so a
  member can claim, complete or block a step whose id contains spaces or capital
  letters instead of receiving "No mission todo has id …".
- Reviewers can use the mission and peer-trace actions during a review turn;
  those operations were parsed and then silently dropped.
- The IDE swarm tool result carries the mission report, criteria, timeline,
  progress, trace agents and terminal flags, and uses a card-sized bound
  separate from the parent model's 6 KB observation. The mission report now
  renders and survives a session reload instead of collapsing to an opaque
  preview.
- The IDE swarm card reports failed, cancelled and tool-failed runs instead of
  "Done", and shows the time-limit, assembled and error state that Chat already
  displayed.

### Studio

- Added an IDE terminal panel, collapsed by default and opened from a small
  toolbar icon, **More → View → Terminal** or ``Ctrl+` ``. It streams bounded
  command output over SSE, follows `cd`, keeps command history, clears and stops
  a running command, and respects the same server-wide shell opt-in as
  `shell.exec`.
- The IDE agent panel now renders a running swarm as the panel itself: a
  sticky status row and full-width agent rows, with active reasoning streamed in
  place and completed members collapsed to one line. Older entries scroll above
  the live board, and a running thought owns the panel width and height until
  the answer starts. Tool rows use per-tool glyphs.
- Swarm cards group subagents under their team lead, and the live board keeps
  the mission progress visible while the team works.
- Studio's HTTP transport is now buffered and Nagle-free. The handler sets
  `TCP_NODELAY`, buffers status/headers/body, and accepts a 128-deep connection
  backlog (`server.py`). A small JSON request on a keep-alive loopback
  connection dropped from about 42 ms to 0.23 ms on the reference machine;
  the old delay was Nagle plus delayed ACK, not handler work.
- Route dispatch uses a segment trie instead of scanning every route regex
  (`http.py`). With 150 routes, resolution fell from 20–25 µs to 3.5–4.8 µs
  while keeping literal-beats-parameter matching and registration-order ties.
- Added `mariana/parallel.py`, an ordered lane-aware mapper: CPU-bound batches
  use threads on the verified nogil lane and a process pool on the GIL lane,
  I/O uses threads, small batches stay serial, and a missing importable
  `__main__` falls back to threads. `MARIANA_PARALLEL=off|threads|processes`
  pins a lane. Corpus inspection and extraction use it (`corpus.py`): 3,000
  tiny files inspect in 71 ms instead of 268 ms on the nogil lane, and 3,000
  files use 183 ms instead of 299 ms through the GIL process pool; a 400-file
  extraction dropped from 210 ms to 62 ms on the nogil lane. Output, skip
  reports and fingerprints remain byte-for-byte ordered.
- The IDE context meter's token estimate counts ASCII in C instead of one
  Python iteration per character (`tokens.py`); an all-ASCII string now uses
  the interpreter's cached ASCII flag and a mixed string uses
  `encode("ascii", "ignore")`. Estimating 1 MB of context fell from 28.8 ms
  to microseconds.
- Local Mariana generation now runs under `torch.inference_mode()`, reuses the
  1×1 decode token and mask tensors, and applies the CUDA TF32/high-precision
  matmul and fused-SDPA policy through `device.configure_inference`
  (`generate.py`, `latent.py`, `saint.py`, `device.py`). This removes autograd
  bookkeeping and per-token allocations from the decode loop.

- Cached decoding now uses a growable preallocated KV cache (`model.py`,
  `generate.py`, `latent.py`, `saint.py`). Prefill opts in with
  `grow_cache=True`; each step writes only new rows instead of concatenating
  the whole prefix, speculative rejection truncates the logical end without a
  copy, and the buffer doubles only when needed. The reference RTX 4060
  measured 96 decode steps in 0.225 s instead of 0.601 s (2.67×). CPU decode
  was unchanged; the list cache remains the default for callers that do not
  opt in, so exports and training are untouched.

- IDE work now reuses content-addressed results. Outline and definition rows,
  quick-fix lists and per-file diagnostics are cached by a bounded digest, so a
  repeated check of 200 unchanged files fell from 340 ms to 12 ms and a cached
  27 KB outline fell from 5.5 ms to about 30–80 µs; edits change the digest and
  recompute. `read_file` shares the agent hot byte cache, and every atomic IDE
  write invalidates its entry. The static index also caches its view-file list
  by directory mtime, cutting a warm `/` request from 0.34 ms to 0.25 ms.
- Hugging Face generation uses `torch.inference_mode()` and applies the same
  CUDA TF32/fused-SDPA policy as local Mariana generation.

- Saved endpoint metadata is cached by file signature (`endpoints.py`), so the
  model catalog no longer reads and parses `endpoints.json` twice on every
  warm `/api/models` request. A save or an external edit invalidates it.

- Agent and run metadata is cached by file signature (`agents/store.py`). A
  listing parses only changed files, and save/trim/delete invalidates the
  entry; 300 agents plus 1,000 runs listed in 12.7 ms instead of 36.4 ms. Live
  run saves stay visible because they evict their own path.
- Checkpoint-backed chat memory-maps the CPU state and builds the model on its
  final device before loading weights (`checkpoint.py`, `backends/mariana.py`),
  avoiding a full random-weight CPU copy and a second resident copy of the
  state. Training/continue validation uses the same mmap path.
- Production startup warms CUDA, the hardware snapshot and model discovery in a
  daemon thread (`server.run`), so the first page request does not pay CUDA
  initialization or local-server probing.
- The Studio frontend no longer re-renders whole documents on every live tick.
  `markdown.stream` caches normalised source lines and re-parses only from the
  start of the last top-level block; a streamed 142 KB reply costs 0.23 ms per
  append tick instead of 4.3 ms for a full block pass (worst tick 0.95 ms). The
  token meter takes an ASCII fast path (1 MB in 0.52 ms instead of 3.87 ms) and
  mixed text scans only non-ASCII runs; inline Markdown returns immediately when
  no marker is present and escaping skips the replace pass for ordinary prose
  (`markdown.js`, `tokens.js`). Chat's live meter accumulates character counts
  per delta instead of re-estimating the whole reply every 250 ms, and reasoning
  sanitising is cached by exact input (`chat.js`, `agent-output.js`). The loss
  chart caches theme colours and its data layer in an offscreen canvas,
  coalesces hover redraws to one animation frame, updates stat tiles in place,
  and skips unchanged log joins and long-array spreads (`training-viz.js`). The
  highlighter uses char-code tables for whitespace, operators, digits and
  identifiers, and agent-graph bounds JSON previews instead of stringifying huge
  tool payloads; shared DOM/primitive helpers skip identical writes and integer
  counts format without the ICU formatter (`highlight.js`, `agent-graph.js`,
  `dom.js`, `ui.js`, `format.js`). See
  `docs/frontend-performance.md`.

- The IDE agent panel now starts the plan collapsed. While the model is
  thinking, the thought row fills the panel vertically and shows the complete
  sanitized transcript, then collapses to its short summary when the answer
  starts; the longer streamed text is kept for a later expand. Reasoning
  Markdown gains setext headings, task lists, aligned tables, safe images and
  tilde/longer fenced blocks, code fences are highlighted while they stream,
  and DSML sanitising removes unknown marked envelopes and partial tags split
  across chunks. File-changing tool cards stay expanded so additions,
  removals and adjacent context remain inline in the transcript. See
  `docs/ide.md`.
- The IDE agent context picker is now a browse-first dialog: one filter with
  folder/file counts, the active file with a single **Pin** action, and **Add
  context…** for typed paths, diffs, URLs and conversations. Attached, pinned
  and hidden paths are collapsed groups that open only when populated, and
  Enter pins the first unpinned match or the typed path. Result rows update
  their Pin state in place and refresh after hiding, loading, empty and error
  states no longer claim list semantics, counts are announced politely, and the
  dialog re-renders after the refreshed token estimate instead of on a fixed
  timer. See `docs/ide.md`.
- The IDE agent panel gains a per-project **3D Agents** mode, toggled beside
  the mode selector, in the project menu, or from a project tab. It replaces the
  transcript with an interactive three-dimensional graph built from the live run
  event stream: task and plan, tool calls and changed files, swarm leaders and
  members, their parallel thoughts, messages, reviews, shared memory, conflicts,
  verification checks, synergy links between members that touch the same file,
  and the final synthesis. Drag orbits, scroll or `+`/`-` zooms, click inspects a
  node, and Enter opens its file. The preference is remembered per project, a
  mid-run toggle replays the saved transcript first, the graph is bounded and
  honours reduced motion, and it needs no new endpoint, network access or
  third-party library. See `docs/ide.md`.
- The 3D Agents renderer is substantially faster and more robust on large runs:
  spatial hashing limits force and collision checks to nearby nodes, the camera
  basis and screen projections are reused per frame, node glows come from cached
  sprites, only the 28 newest active pipes animate, and a settled layout stops
  the force simulation until the next event. Node size, label size, spacing and
  fit now adapt to the pane size and node count. Screen-space boundary steering
  keeps nodes clear of the HUD and legend, iterative collision separation
  prevents overlap, and labels clamp and flip near edges. Active connectors carry animated glowing
  packets and comet trails, with animated dashes for handoffs and dependencies;
  pause and reduced-motion freeze them. Headless JS coverage now asserts the
  responsive metrics, screen bounds, separation and active-pipeline count.
- 3D Agents input and lifecycle bugs are fixed: keyboard shortcuts ignore
  Ctrl/Meta/Alt so Ctrl+R still reloads the page, Ctrl/Meta+wheel keeps browser
  zoom instead of orbiting, a lost pointer capture no longer breaks dragging,
  closing the mode returns focus to the composer, and toggling the graph from an
  inactive project's tab changes that project's preference without disturbing
  the active panel. A collapsed or hidden pane stops doing layout work, stale
  hover cards are cleared, streamed token deltas are batched instead of
  restarting the layout per token, and the narrow-pane help remains available as
  the canvas description after it is visually hidden.
- 3D Agents nodes can now be navigated from the keyboard, and links inspected
  with a click or tap: `[`/`]` cycle nodes, `A` jumps to the most recently
  active node, and every selection is announced through the status line. Links
  show their kind, endpoints and recorded detail, directed links carry an
  arrowhead at the target, incident links emphasise with the selected node, and
  a two-finger pinch zooms on touch screens. The canvas accessible name now
  reports the node/link count and phase.
- 3D Agents data-flow links now arc through world space instead of bending only
  on the screen, so they change silhouette as the camera orbits. Active pipes
  carry a tapered comet trail and a direction chevron; messages and synergy
  links animate a second dimmer packet, and links are drawn far to near for a
  stable depth read. The projected arc for every link is cached once per frame
  for drawing, hit testing and packets, dense graphs drop arc resolution from 14
  to 10 or 8 samples, the animated-pipe budget scales with the pane area, and
  packets use cached glow sprites instead of per-packet shadow blur.
- 3D Agents motion is now continuous rather than event-snapped: releasing a
  drag keeps orbit inertia, wheel zoom eases to its target, and Reset tweens
  the camera home. New nodes scale and fade in, new links draw themselves along
  their cached 3D arc, updates emit expanding ripples, the selected link keeps
  a packet animating unless paused or reduced motion, and deterministic
  parallax dust adds depth behind the graph. The panel and inspector fade in
  with the phase badge, and `prefers-reduced-motion` makes the motion instant
  or static.
- 3D Agents state bugs are fixed: pruned file and tool maps are cleaned up and
  a file reappears when it changes again, deletions are shown as successful
  changes, completed/failed/cancelled runs finish every running or waiting
  node, cancelled runs leave the working phase, a replayed finished session
  starts with no running nodes, plan revisions drop removed steps, completed
  tools release their pending map entry, results without call ids update the
  active tool, and a new turn no longer attaches file changes to the previous
  tool. Cancelled swarm members are no longer rendered as failures. Completed
  swarm groups are pruned as a unit so the node cap holds without dropping the
  live swarm, and a seeded finished swarm ends its leader instead of leaving it
  planning. A click during the camera reset no longer cancels it, and a
  cancelled pointer no longer selects a node.
- The IDE agent panel is cleaner and harder to misuse: **Send** stays disabled
  until the composer has text and while a request is in flight, so a double
  click cannot start two runs. Closing the last project now clears the agent
  status, queue, attachments and plan and shows an empty state; without a
  project the task box, model, effort, mode, context and send controls are
  disabled. The queue, pinned context and attachments have labelled list/group
  semantics, the token ring is a described button instead of an invalid nested
  meter, the running badge pulses, and narrow agent panes wrap the model and
  mode controls instead of overflowing. Conversation naming is consistent across
  the title, menus and empty states.
- The Train view defaults to three recurrent loops (`loops: 3`), and Smart
  Options now respects an explicitly requested loop depth instead of always
  recommending two. The loop count remains fully editable for DRV runs.
- Deploy now exports sparse-MoE and MoE + CF-LoopT checkpoints to ONNX or raw
  safetensors instead of blocking them. GGUF and LLaMA-format safetensors still
  refuse those architectures; safetensors jobs pass `--raw` automatically.
- `code.diagnostics` no longer reports `ok` when it checked no files. The
  result now counts unsupported files in `files_skipped`, returns
  `files_unsupported`, `unsupported_extensions` and a `note` that names the
  extension, and only raises `ok` after at least one supported file was checked.
  The IDE auto-runs diagnostics only for the files the checker actually covers
  (`.py`, `.pyw`, `.json`), and the coding prompt now requires a project-specific
  check (`php -l`, `node --check`, …) or an explicit "not verified" statement
  for other languages. The diagnostics view no longer says "No problems found"
  for a zero-file result. This is the additive AML 1.13 result-shape change.
- Large tool calls keep their structure in the IDE transcript: a long
  `file.write` now shortens its content in place instead of replacing the whole
  input with an opaque preview, so the call still shows its path and other keys.
- File abilities now fail with an actionable `ToolError` instead of leaking an
  exception: invalid Unicode in a path or write body, a directory as a
  `file.write` target, a file where a parent directory is expected, and
  OS-level write, edit or delete failures. `file.write` creates missing parent
  folders, and a dry run no longer reports a `written` key. The IDE workspace
  manifest (`.mariana-ide.json`) can no longer be read or written by the file
  tools.
- `execute_ability` maps a bare string input to the primary argument of every
  ability instead of a hardcoded subset, so a bare `file.search` call works the
  same way as `file.read`.
- `git.inspect` now reports `"repository": true` for status, diff and log
  results, and an empty repository's log returns `commits: []` with a hint
  instead of failing.
- `memory.delete` now reports `deleted: true` when the removed entry was stored
  as `None`, and `math.eval` wraps arithmetic failures such as division by zero
  in an `ExpressionError` instead of leaking `ZeroDivisionError`.
- The ability suite now covers file, diagnostics, CSV, SQLite, Git, memory,
  math and `ask_user` edge cases, plus a full agentic coding run against a
  temporary sample repository that edits, tests, diagnoses and reverts real
  files.
- An IDE step that exhausts its output budget on hidden reasoning now retries
  with the saved endpoint's declared `max_output_tokens` when that is above the
  normal 16,384-token per-step cap (up to 131,072), so raising the setting on
  the endpoint can actually rescue the run. If the endpoint is already at its
  configured limit, the retry keeps that budget and lowers reasoning effort.
  `max_tokens` is treated as a token-limit finish reason alongside `length` in
  the IDE, Chat Solo and swarms, and the retry's usage is counted even when the
  first empty attempt reported none.
- IDE thought rows now render the cleaned reasoning as Markdown while it
  streams and once more when the turn ends, instead of showing Markdown syntax
  in a plain text block. Reasoning sanitisation removes DSML and `<invoke>` call
  envelopes even when the model wraps them in backticks or a fenced code sample,
  without letting an unclosed inline tag swallow the prose that follows;
  ordinary code and markup such as `<kml>` are preserved.
- The updater now checks periodically in the background (default every 6 hours,
  clamped 1–168), backs off after a failed check from 2 minutes doubling to 1
  hour instead of retrying on every poll, and lets a manual check bypass the
  backoff. The panel reports when the automatic retry happens. Before applying,
  a git preflight lists a dirty tracked checkout or detached HEAD as blockers
  and refuses to start, while untracked files are allowed. Release notes show
  up to 4,000 characters and a completed update offers **Copy restart command**.
  See `docs/update.md`.

- New `mariana/studio/telemetry.py` records bounded request, status, error,
  latency-bucket, route and SSE-stream counters without input data.
  `GET /api/health` and `GET /api/metrics` expose the snapshot for monitors.
  At most 64 SSE streams are admitted at once; the extra request gets a 503 with
  an actionable message instead of another blocked thread.
- The IDE name/stats caches now expire after 30/60 seconds, and a `shell.exec`
  step invalidates both so an external or shell-driven tree change cannot leave
  the explorer stale indefinitely.
- Added [docs/architecture.md](docs/architecture.md): runtime topology, request
  lifecycle, trust boundaries, persistence, concurrency, observability and the
  extension checklist.
- Added a GitHub Actions quality workflow for pyflakes and the CPU test suite.

### Fine-tuning

- A Hugging Face fine-tune can no longer choose an output folder that is the
  base model or one of its parents; the plan and the job starter both refuse it
  before an existing base can be moved into backups. Native fine-tuning also
  refuses an output path that is a directory or an ancestor of its base
  checkpoint.
- The trainer's parameter estimate now imports the Studio model catalog
  correctly. Previously an unknown parameter count silently fell back to zero
  and could underestimate memory. Job files are also validated for
  `eval_every`, `eval_batches`, `warmup`, `log_every`, `trainable_layers`, LoRA
  rank/alpha/dropout, weight decay, finite `lr`, and well-formed `lora`/`data`
  objects.
- A cancelled or killed trainer no longer leaves stale staging folders next to
  the output, and a malformed `config.json` context field falls back to the
  default instead of raising a traceback.

### Fixes

- `file.read` now decodes BOM-marked UTF-16 text instead of reporting it as
  binary, while unmarked invalid UTF-8 still becomes U+FFFD. `file.edit`
  preserves a UTF-8 BOM while matching the visible first line, and write, edit
  and delete results use the same forward-slash paths as reads.
- `file.inspect` no longer raises on an empty CSV, reads only a bounded prefix
  of a large text file, treats SVG as source text, and identifies HEIC/AVIF
  images and M4A audio whose container magic is shared with MP4. Local image
  analysis skips pixel decoding above its memory budget but still reports header
  dimensions, parses JPEGs with legal fill bytes before the frame header, and
  falls back to the decoder's size for formats the header parser does not know
  (TIFF, ICO).
- Project scanning uses the actual nested-venv interpreter path, quotes venv
  and requirements paths containing spaces, prefers `requirements.txt` over its
  dev variant, runs ruff through the venv interpreter, matches manifest names
  case-insensitively (including a lower-case `makefile`), survives malformed
  `pyproject.toml` dependency fields, and stops after a bounded directory count
  instead of walking an enormous tree.
- `code.verify` reports failure lines only for checks that failed and keeps
  `verified` false when no check actually started. Child output is captured
  through a bounded buffer, commands cannot wait on inherited stdin, and
  cancellation stops the verification loop instead of being recorded as a
  failed check.
- Swarm verification uses a granted `env.run` or `code.verify` when `shell.exec`
  is absent, honours a verifier result that reports only `returncode`, preserves
  a leading dot in conflict paths, and cannot be disabled by an empty
  `expected_sha256`. Verification is skipped with a warning when no OS-access
  tool can run the checks.
- Browser screenshots reject the unsupported `.webp` suffix and normalise it to
  `.png`, and an empty `vision.analyze` question uses the documented screenshot
  default. `env.create` installs `setup.cfg` projects in editable mode.
- `code.outline` now lists C/C++ `#include` lines and TypeScript arrow functions
  with a type annotation, and marks the result `truncated` when the import or
  line budget cut the scan short.
- A swarm node with `tools: ["*"]` now expands to every enabled ability instead
  of running with an empty tool list. Swarm limits, AML numeric fields and IDE
  swarm arguments ignore non-finite or overflowing numbers instead of raising,
  and the IDE `agent.swarm` schema exposes the verification `checks` result.
- The final training step now emits a progress line, so a short run or a Studio
  continuation reaches `current_step == total_steps` instead of stopping one
  step behind while the checkpoint is already saved.
- Studio continuation no longer sends the form's loop count; the checkpoint
  config owns the depth. Continuing a 2-loop CF-LoopT checkpoint with the new
  3-loop GUI default used to fail with a resize error.
- Studio continuation also preserves the checkpoint's stored Sprint-DRV/legacy
  objective instead of sending the selected technique card as an override, and
  the job title and Smart Options use the stored technique. Continuing a legacy
  checkpoint with the default Sprint-DRV card no longer switches the objective
  or rewrites `cfg.fast_train`.
- Legacy two-pass training accepts the narrow smoke-test batches that
  `corrupt_batch` advertises; the clean AR pass uses the fused causal SDPA flag
  instead of a materialised mask, and validation builds corruption and masks on
  the model device instead of the CPU.
- The short-row error now states the real three-byte minimum, Studio checkpoint
  validation accepts a `stage: drv` marker, and Continue refuses an
  `--init-from` base instead of launching a command the CLI rejects.
- The Sprint-DRV whitepaper states the legacy AR denominator (`1/L`), the
  `KL(AR || diffusion)` alignment direction used by the code, and the scalar
  non-finite-gradient synchronization.
- The grouped MoE CUDA path now falls back to the reference experts when
  autocast is requested with a dtype other than bf16/fp16, so an fp32 autocast
  context no longer silently computes the experts in fp16. Its fused gate/up
  cache is also cleared by device/dtype moves, so a warmed module cannot reuse
  a tensor from another GPU or precision. Compiled FlexAttention falls back to
  the equivalent SDPA masks when the head size is below the Triton kernel's
  minimum of 16 instead of failing inside Inductor.
- Explicit indexed devices (`--device cuda:0`, `cuda:1`, `xpu:1`) are now
  resolved against the real device count: a valid ordinal is used, and a
  missing one falls back to CPU with the promised warning instead of being
  rejected or failing later.
- Legacy two-pass training now applies MoE load balancing to both the clean AR
  and the hybrid pass (averaged to keep the auxiliary scale comparable with
  Sprint-DRV). `moe_lb` reports the average and `moe_lb_ar` the clean pass.
- Negative `--freeze-layers` values are rejected instead of silently training
  the whole model, and a checkpoint that is not a dictionary is rejected with
  an actionable message instead of failing later on `.get()`.
- Generation accepts the documented CPU string device (the helpers previously
  assumed a `torch.device`), normalises numeric token/step bounds, and rejects
  `--refine-steps 0` with an actionable error instead of reading an unbound
  draft tensor.
- A model with `n_pre=n_core=n_post=0` no longer divides by zero during residual
  initialisation, and negative block counts are rejected before training
  instead of silently becoming empty block lists.
- GGUF and Safetensors export validate the checkpoint architecture before
  requiring the optional writer, so a CF-LoopT/MoE checkpoint reports its real
  export limitation instead of a misleading missing-package error.
- The hardcoded shell denylist now inspects command substitutions recursively,
  so `echo $(rm -rf /)`, `rm -rf /$(printf '')` or a backtick wrapper cannot
  slip past an allow policy. A recursive `rm` whose target is only an
  unresolved variable/substitution is also denied because it could expand to
  `/`. A substitution inside single quotes is a literal command argument, not a
  nested command; a recursive `rm` still refuses an unresolved target.
- IDE tool flags now treat the string `"false"` as false for
  `ask_user.allow_free_text`, delegated `isolate`, and diff `staged`. An
  elicitation answer must be one of the offered options unless free text is
  allowed, so a malformed client cannot inject an arbitrary choice.
- The Home dashboard re-renders when the monitor's accelerator state changes,
  so a GPU that appears after startup gets its meter and a lost GPU shows the
  reason instead of a stale reading.
- A permission-policy denial now tells the model not to retry the call and to
  explain or ask for approval, instead of the generic path/scope hint.
- A `plan` or `todos` pseudo-tool is moved back into the plan action in every
  mode, including Auto, instead of failing as an unknown ability. Plan payloads
  using `items`, `tasks`, `task` or `step` are accepted too.
- Reasoning sanitizing leaves `<think>`/`<thinking>` wrappers, ordinary markup
  and fenced or inline code intact; only DSML call envelopes and their bare
  markers outside those components are hidden.
- DSML and tool-call markup no longer appear in thinking output. The IDE, Chat
  and Agents reasoning views strip whole call blocks and bare markers from the
  accumulated stream, final reasoning is sanitized before it is saved or
  returned, markup-only thoughts are omitted, and saved reasoning is bounded
  after stripping so protocol tags cannot crowd out the thought.

- Chat Solo, Chat swarms and AML runs now apply the server `tool_permissions`
  policy, not only the IDE. A denied or failed ability is also reported as a
  failed step in an AML agent or swarm member instead of a success. A `confirm`
  rule in a client with no permission prompt now says it cannot ask, instead of
  implying the user denied the call.
- An explicit `--device cuda` request now warns before entering a CPU-only
  nogil lane even when the wrapper passes no explicit argv, and a CPU device
  label no longer says the GPU is unavailable when CUDA is present but simply
  not selected. MPS and a failed accelerator reading now explain why the GPU
  meter is empty.

- Studio reports the interpreter lane, torch build and GPU availability in the
  dashboard instead of hiding a missing accelerator, and re-resolves the device
  after a short interval rather than caching a CPU fallback forever. The cause
  of the missing GPU was a CPU-only `.venv-nogil` created by the old default
  `--profile cpu`; `scripts/venv_matrix.py` now defaults to `auto`, forces a
  reinstall when switching a lane from CPU to GPU, and `python mariana.py
  runtime` prints the torch/GPU state of both lanes. On the reference machine
  the free-threaded lane now runs a CUDA matmul with the GIL disabled, and
  `/api/system` reports `type: cuda` with a live memory meter.
- An IDE run that consolidates its context now adds a resume note to the newest
  user turn and republishes the live budget event, so the model continues the
  same task from the recap instead of stalling or restarting. Auto-continue also
  keeps an active plan going after a successful tool round, not only after a
  plan step is marked done; the "Stopped after N steps" reply remains for a run
  whose budget is genuinely exhausted.
- The agent-panel diff, thinking row, scrollbars and theme docs describe their
  editor-style design without naming an external editor.

- An IDE run can no longer extend its step budget from read-only exploration
  alone, but a plan with a completed step and unfinished work no longer stops
  at the budget either. Auto-continue keeps the same run going in 40-step
  segments up to the 512-step ceiling, logs the new budget and tells the model
  to make the next concrete change; the time budget remains the hard stop. A
  plan with no completed step still stops at its budget.
- Context recaps keep the original task at the top and no longer nest a previous
  recap inside the new one. A long run consolidates repeatedly without burying
  the task under repeated "Earlier conversation, consolidated" text.
- IDE title generation treats the gateway's empty-reply sentinel as empty and
  keeps the fallback title. A damaged DSML parameter tag named `input` no longer
  becomes a call to a non-existent `input` tool; an invoke with a JSON body and
  a dotted tool id now keeps that body as its input.
- DeepSeek DSML sentinels can no longer leak into tool arguments. A closer that
  lost the `parameter` word (`</｜｜DSML｜｜>`) no longer becomes part of a path or
  line number, and a trailing sentinel in a JSON value is removed before type
  conversion. The swarm now uses the same action reader as the IDE, Solo chat and
  flow agents, so its `calls` envelope repair is applied there too.
- DeepSeek replies that copy a protocol envelope key into the tool name now do
  what they mean: `{"tool": "calls", "input": [...]}` runs the batch it wraps
  and `{"tool": "plan", ...}` records a plan update, instead of failing with
  "Tool 'calls' is not enabled in Auto mode". The shared action parser repairs
  this, so the IDE, Solo chat and flow agents all accept it.
- Studio no longer renders a stray `""` at the bottom of the page. A literal
  pair of quotes in `web/index.html` was parsed as a visible text node; the
  asset test now rejects visible text outside the page shell.
- A model reply that contains two sibling JSON tool calls now runs both. The
  parser previously kept only the last action-shaped object, so the earlier call
  was silently dropped; this was observed in a live DeepSeek swarm run where a
  member's first `file.read` never executed. DSML, `calls` arrays and the
  last-action-wins rule for quoted JSON are unchanged.
- Chat swarm's `rounds` request is now the hard round cap it reports. The
  caller's validated value was stored on the request while `limits.max_rounds`
  stayed at the default maximum, so the two budget fields disagreed. The
  coordinator still used the requested value; the request is now internally
  consistent for 0 through the maximum.
- The IDE no longer reports an in-band ability failure as a successful tool
  call. A `shell.exec` with a nonzero exit code or an `http.fetch` error
  response is marked failed, records no change, and a failed first write no
  longer leaves an orphaned `.orig` snapshot behind.
- Chat Solo clears its cached reads after any write-class tool, even when that
  tool reports failure: a shell command can change files before it exits
  nonzero, so a stale `file.read` could otherwise be replayed from the cache.
- Native tool schemas fall back to the central ability parameter table when an
  IDE or AML tool definition has no `params`, so the provider receives a real
  argument schema instead of an empty object.
- A response truncated by the token limit (`finish_reason` `length` or
  `max_tokens`) no longer executes the partial native tool call it contains.
- Two streamed tool calls that arrive without an index and without an id stay
  separate when they name different functions, instead of merging into one
  invalid call.
- Swarm tool normalisation preserves the grant's `config`, so required values
  supplied by a grant are no longer demanded again from the model.
- Chat completion routes accept the larger bodies the conversation store already
  allows: a conversation above 1 MB no longer fails with a 413 before reaching
  the model. Chat saves and deletes are serialised per conversation, so a pin,
  rename or second save cannot overwrite the newest message.
- Reading a legacy conversation with more than the message cap keeps the newest
  messages instead of the oldest; a later field-only save no longer writes the
  truncated old window back.
- Chat Solo treats the gateway's empty-reply sentinel as empty and reports an
  exhausted output budget instead of returning the sentinel as an answer. A tool
  call cut off by the token limit is reported as a truncation rather than echoed
  as prose, and a batch of large tool results shares one observation budget.
- A saved swarm card keeps every reported member and its changed-file list, and
  restores a stored mission todolist when the conversation is reopened.
- Chat no longer offers **Regenerate** on the reply that is still streaming, and
  **Stop** marks a partial swarm cancelled, keeps tool activity, and records why
  the answer was cut short. An SSE stream that ends without a terminal event is
  reported as an error instead of being saved as a successful reply.
- A recurring IDE watcher state, an idle pause or a server restart now forces a
  reset instead of silently missing edits, and a bounded scan never reports a
  file as deleted when it may simply be outside the scan limit. Studio's own
  saves, deletes and reverts are recorded so they are not reported as external
  changes.
- The IDE preview marks a file with invalid UTF-8 outside its sample window as
  read-only, so replacement characters can no longer overwrite the original
  bytes. Skill creation and discovery reject a symlinked `.agents` folder that
  escapes the workspace.
- Several IDE view races are fixed: a save keeps a tab dirty when more typing
  arrived during the request, a background reload cannot discard newer edits,
  background project runs no longer overwrite the visible project's usage and
  tab strip, and reopening a closed tab or creating a file from another
  project's menu uses that project.
- Tool-call and command execution are hardened. `file.edit` keeps the exact
  `old`/`new` text instead of trimming whitespace and quotes, a bad `timeout`
  reports the accepted units, `file.read` handles empty files and starts past
  EOF, and shell output keeps both its head and tail with
  `stdout_truncated`/`stderr_truncated` markers. Non-GET HTTP calls are never
  retried, so a timeout cannot repeat a write; a truncated or malformed action
  reply is repaired instead of being returned as the answer, and batched
  observations stay valid JSON inside the 18k budget.
- Keeping a file and then editing it again returns it to the pending review
  list. Recording a new agent write now clears the stored `accepted` flag and
  hunk decisions instead of leaving the newer edit hidden.
- `shell.exec` no longer forwards `PYTHON_GIL=0` from Studio's free-threaded
  lane to child commands. A regular `python3` inherited the flag and aborted
  before running its script with `config_read_gil: Disabling the GIL is not
  supported by this build`; the shell now drops `PYTHON_GIL` unless it is an
  explicit `1`, and the IDE prompt asks the agent to use the project's
  virtualenv instead of bare `python3`. The prompt also forbids embedding API
  keys or tokens in a command, log or reply.
- A DSML closer that lost its final `>` no longer leaks into a tool argument,
  so a timeout such as `30\n<｜｜DSML｜｜ </` is read as `30`. Numeric arguments
  also accept a unit suffix (`30s`), and a single-step plan written as
  `{"tool": "plan", "input": {"text": ..., "status": ...}}` is a plan update
  instead of an unknown ability.
- A shell command that hits its timeout now returns the output produced before
  the deadline with `timed_out: true` instead of discarding it behind an
  exception, and every failed command carries a concise `error` naming its exit
  code so the model gets a next-step hint. The IDE prompt steers
  repository-wide searches to `file.search` instead of recursive `grep`.
- Agent and swarm failures no longer lose completed work: a failed or
  budget-ended revision keeps the previous answer and version, a timed-out
  leader review decision assembles the collected results instead of aborting,
  failed members are excluded from review and synthesis, and a node that fails
  on a deadline publishes `node_failed`. A dependency cycle now drops only its
  internal edges, and member token usage is included in the run totals.
- Tool calling is stricter and more predictable: configured `POST` and writing
  SQLite abilities are not retried, nested calls and plan envelopes under
  `tools`/`tool_calls` are repaired instead of executed as literal tools,
  compaction keeps each observation beside its call, Git regex search falls
  back to Python when the dialects differ, `file.tree` honours `path`, and a
  `file.read` limit without `start_line` reads from line 1.
- AML schedules and expressions are bounded: timezone-aware `once_at` values
  run, cron accepts Sunday as 7 inside a range and finds leap-day schedules, and
  expression results are capped so a large string or list multiplication cannot
  exhaust memory.

### Security

- The permission layer expands a JSON-list `code.verify.commands` before the
  hardcoded denylist and allow/deny rules, inspects browser action URLs and
  upload paths, and follows environment wrappers such as `sudo -u user` when
  checking recursive deletes. A catastrophic command can no longer hide in an
  opaque list string or behind wrapper options.
- Every tool call now passes a shared permission layer. A hardcoded rule always
  denies a recursive delete of `/`, `~`, `$HOME`, `.`, `..` or a chain that
  reaches one, including through `sh -c`, `sudo`, `env` and `eval`. Server
  `tool_permissions` adds a global default and per-tool `always_allow`,
  `always_confirm` and `always_deny` patterns, validated when settings are saved;
  a non-`allow` shell policy also rejects substitutions that cannot be checked.
  A `confirm` call opens an IDE modal, and a client that cannot answer denies it.
  The denial reason is always actionable, including a default-deny rule.
- A server `always_allow` rule must match every command segment: `git status; rm
  -rf build` no longer inherits the allow rule for `git status`. Path deny rules
  see normalised paths (`./secrets`, backslash separators, `..`), the same keys
  cover read, inspect, list, tree, CSV, git and code-action abilities, and the
  hard deny also catches an unclosed substitution such as `rm -rf $(echo /)`.
- Swarm write gating now follows the granted ability type, not only the tool id.
  An ability granted under a custom name (for example `save` with type
  `file.write`) can no longer bypass read-only mode, the review-phase write ban,
  per-file locks or its member's write scope.

- DRV-LM and NCM checkpoints now load through one shared
  `mariana/checkpoint.py` helper with `weights_only=True`. A `.pt` file that
  contains arbitrary Python objects is rejected with an actionable error instead
  of executing pickle code. Missing files and ordinary I/O failures keep their
  normal errors.
- A non-loopback Studio bind now fails closed. `--allow-remote` (or
  `MARIANA_ALLOW_REMOTE=1`) is required; the supported remote path remains an
  authenticating reverse proxy in front of a loopback server.
- Responses add `X-Frame-Options: DENY`, `Cross-Origin-Opener-Policy` and a
  `Permissions-Policy` that keeps microphone access same-origin for dictation,
  and every response carries a sanitised or generated `X-Request-ID`.
- A 500 response no longer echoes the exception text. The browser receives a
  stable message and the request id; the traceback stays on the operator's
  stderr.

### Agents

- The swarm leader is now told to plan wide teams for broad work, appoint 2-5
  team leads with subagents under them, and avoid serialising a hierarchical
  team through unnecessary dependencies. A `lead` field groups a member under a
  team lead; the mission graph records the team edge and the lead reviews its
  own subagents first. AML/AMP are now 1.19 for the additive `lead` member
  field and the new default concurrency.
- IDE swarms default to 32 agents (up to 64), Chat to 16, and both size model
  and tool concurrency, message, memory and review budgets to the team. Global
  defaults rise to 32 concurrent model calls and 64 tool calls.
- New `download.fetch` ability for large public files. The built-in path uses
  parallel HTTP `Range` requests over a preallocated `.part` file, resumes
  completed ranges from a manifest, verifies size and optional SHA-256, and
  removes a checksum mismatch. With OS access it detects native Linux and
  Windows tools: aria2c, axel and lftp for multi-connection transfers; Windows
  BITS, PowerShell, bitsadmin and certutil; and curl or wget/wget2 for a
  resumable single stream. Each candidate's own help output is parsed and a
  no-shell argument list is assembled only from the options it documents;
  sensitive headers stay on the built-in path. AML and AMP are now 1.18.
- Project commands no longer inherit Studio's virtual environment. `env.run`,
  `code.verify` and `shell.exec` detect the project venv, including lane-named
  folders such as `.venv-gil`, and report the resolved `python` path. A check
  whose linter or module is missing is marked `unavailable` with an install clue
  instead of being counted as a code failure. `shell.exec` accepts `cwd` and
  reports a failed `cd` even when a later shell command exits 0; the project
  command timeout now reaches 600 s and reports a clamped request. AML and AMP
  are now 1.18.
- Long local commands (`shell.exec`, `env.run`, `env.create` and `code.verify`)
  stream `tool_output` events while they run, and swarm members stream
  `swarm_agent_reasoning` separately from their visible answer. The IDE renders
  live output in the pending tool card and shows parallel agent thinking boxes.
- Plan updates encoded as a JSON string are parsed into steps instead of one
  raw checkbox, and a call wrapped as `{"input": {"tool": ...}}` is repaired
  to the named tool.
- The reverse DSML damage is repaired too: an `<invoke name="input">` (or
  `arguments`/`args`) carrying a `tool` parameter runs the named ability with
  the remaining parameters as its input, instead of failing with “Tool 'input'
  is not enabled”. This shape appeared in an exported IDE run.
- Robust coding additions: `code.outline` lists Python AST symbols or bounded
  pattern matches in other languages; `code.verify` runs up to five test/lint/
  build checks without a shell, uses the project venv, and returns structured
  status, output tails and failure lines (empty checks are not a pass). File
  reads now return a whole-file `sha256`; `file.write`/`file.edit` accept
  `expected_sha256` and refuse a stale write. Swarm members carry the hash from
  their last full read into their next write automatically, so a peer's
  intervening change fails safely. A missed exact `file.edit` block returns the
  closest block with line numbers and a similarity score, and an ambiguous block
  reports its occurrence lines, without applying a fuzzy edit.
- New coding abilities: `file.inspect` returns type-aware metadata and a bounded
  preview for any file (MIME, language, encoding, structured text, image
  dimensions and EXIF, archive entries, SQLite tables, PDF pages and a hex
  head); `image.inspect` adds offline pixel analysis and optional OCR;
  `env.inspect` surveys languages, manifests, commands, tests, packages, entry
  points and virtual environments; `env.create` creates a Python venv or
  installs Node dependencies; `env.run` runs a command with the venv on PATH.
  `file.read` points a binary hit at `file.inspect` instead of dead-ending.
  Chat exposes the read-only tools whenever files are enabled and the
  environment tools with OS access; the IDE exposes them in Ask/Edit/Auto.
- New browser and vision abilities: `browser.act` drives a page with up to
  twenty bounded click/fill/press/wait/scroll/goto/upload actions and returns
  text, links, form fields and an optional ARIA snapshot; `browser.screenshot`
  saves a page image and returns its dimensions and local analysis;
  `vision.analyze` asks an author-configured OpenAI-compatible multimodal
  endpoint about an image without exposing the key. Playwright now installs a
  request route that aborts private-address requests made by page JavaScript,
  not only the URL the model supplied. All three require OS access.
- Swarms understand coding projects: when a workspace is supplied, a bounded
  `coding.scan_project` survey (languages, manifests, checks, tests, venvs,
  packages and entry points) reaches the leader and every member; likely test
  files for planned edits join the parallel read survey; and up to 64 planned
  edits are split into one editor batch per available agent instead of dropping
  the tail. After a write phase the coordinator runs up to three author-supplied
  `checks` or project-detected verification commands, emits `swarm_verify`,
  records every result, and turns a failure into a mission gap and an unmet
  criterion. Two members writing the same file emit `swarm_conflict`; the
  result adds `verification`, `verified`, `conflicts`, `file_owners` and a
  bounded `coding` survey. AML and AMP are now 1.14.
- The swarm leader can return an `edits` plan with one entry per file. Each file
  gets one editor in the first wave; disjoint files are applied in parallel under
  per-file write locks while the same file and shell commands stay serialized.
  Duplicate writers for a planned file are removed, and the feedback round
  reviews the edits before synthesis. Multi-file work is steered to the swarm in
  the IDE operating rules.
- The leader can also return a `reads` survey. The runtime reads the whole list
  once in parallel before any member starts, adds it to every read-capable
  member prompt and the shared blackboard, and raises the per-member parallel
  read batch from 8 to 16. Independent reads and planned edits now start
  together instead of a sequential first round of repeated file reads. AMP
  discovery is now 1.13 and publishes `reads`/`edits` in the leader protocol.
- Workspace memory is now a bounded three-tier store (`working`, `episodic`,
  `semantic`) with deterministic hybrid recall: term overlap, CRAFT anchor
  matches, importance, per-tier recency and access frequency. Finished runs add
  their task, answer, errors and changed files; `ask_user` answers become durable
  semantic preferences. Consolidation merges repeated episodes and promotes
  durable facts. Swarm blackboards use the same relevance idea for member,
  review and synthesis prompts instead of sending only the newest notes.
- An `agent.swarm` call with one task and an explicit `strategy: "auto"` now
  delegates like an omitted strategy. Member `tools`, `writes`, `deny_tools`
  and `depends_on` accept one string as well as a list, so a string
  `deny_tools: "*"` no longer silently grants every tool. A bare string
  argument means `task`, and an empty `tasks` list falls back to `task`.
- Flow swarm members keep a templated `fast` value so the coordinator can parse
  `"true"`, and a one-member dry run reports `delegate` instead of `auto`.
- Flow swarm member `tools`, `writes`, `depends_on` and `deny_tools` given as one
  string are no longer split into characters, which previously stripped the
  member's tools.
- Agent tool calls accept the provider's own `{"tool_calls": [...]}` and
  `{"function_call": ...}` JSON envelopes in prompted replies, decode
  JSON-string arguments, and run sibling calls as one batch. Required
  arguments are checked centrally before any ability executes, using the merged
  ability config: omitting `file.write` content can no longer blank a file,
  while an explicit empty `content` or `file.edit` replacement `new` is
  allowed.
- Native tool schemas mark each ability's real required keys, subtract values
  fixed by the grant (a configured `http.fetch` URL is not demanded again), and
  leave free-form JSON parameters unconstrained, so array inputs such as
  `sqlite.query.params` are accepted by the provider.
- AML and AMP are now 1.12 (additive; every 1.11 document runs unchanged). AML
  validation reports malformed arrays, data and config blocks, string `enabled`,
  bad `model_settings`, `max_output_chars`, numeric node fields and unhashable
  ability ids, and treats `delegate` as tri-state. AMP discovery publishes each
  ability's `required` keys, `foreach` input schemas, template routes, the swarm
  `trace` action and the `delegate` field.
- The action parser understands current DeepSeek DSML: V4
  `<｜DSML｜tool_calls>`, V3.2 `<｜DSML｜function_calls>` and the V3.1
  `<｜tool▁calls▁begin｜>` tokens. Structural tags require a DSML marker, so a
  normal `<span title="calls">` is not markup; tags inside a parameter value
  stay literal text, which closes a tool-call injection through file content.
  `string="true"` values keep exact whitespace and entities, `<think>` blocks
  are stripped before parsing, and a marked closer is preferred over a bare
  `</parameter>` inside the value.
- More tool-call shapes are accepted: zero-argument dotless ids run only when
  the tool is granted, parameterised `answer`/`final` invokes become final text,
  duplicate parameter names drop the call, provider objects with `index` batch
  in order, and double-encoded `function.arguments` are decoded.

- AML is now v1.11 (additive; every 1.10 document runs unchanged) and adds the
  `ask_user` ability. It asks one decision question with two or more options, an
  optional free-text answer and a timeout. The IDE renders the question and
  returns the answer to the model; a non-interactive client fails with a clear
  error instead of guessing. AMP discovery reports AML 1.11.
- Tool permission policy is shared by the IDE, Solo chat, AML flows and swarm
  members, so an imported flow cannot bypass a `deny` or `confirm` rule intended
  for an interactive tool.
- AML 1.10 adds the optional top-level `input_schema` and AMP 1.11 publishes it
  in discovery. It declares the run-input
  contract using the same bounded JSON Schema subset as a `validate` node.
  Manual, scheduled and `subagent`/`foreach` inputs are checked before the first
  node; a mismatch starts no run and AMP returns HTTP 400 with
  `code: invalid_run_input` and `detail.issues` paths. The validate endpoint
  accepts an optional `input` sample and reports `input_ok`/`input_issues`, and
  discovery publishes the entry points, keywords, limits and error shape under
  `input_schema`.
- `kind` is now checked when a document declares it, so an AML document cannot
  silently normalize a non-agent kind. Schema keys must be strings, preventing a
  YAML-authored schema from passing an unenforceable definition.
- The Agents inspector has a **Run input schema (JSON)** field in Advanced
  settings; the run dialog and schedule status surface a rejected input before
  any work starts.
- Delegation is now part of the swarm system rather than a separate worker
  path. A single-member swarm (one `agents` entry, or the IDE's `task` form)
  returns the worker's answer directly with no leader plan, review loop or
  synthesis; two or more members still form a leader-planned team. Member
  objects accept `description`, `model`, `effort`, `fast` and `deny_tools`,
  and the AMP metadata describes the same model. The AML `subagent` node is
  relabelled **Delegated agent** and documented as a single-member delegation.

- Swarms now carry a mission ledger. A bounded exploration graph
  records `intent`, `fact`, `finding` and `hint` nodes with `spawns`,
  `yields`, `derived_from` and `proves` lineage plus file/tool/member anchors
  and coverage; the planner and synthesis prompts receive a compact digest.
- Members can search each other's tool-step traces through a term-indexed,
  bounded `trace` action (`search`, `get`, `list`). The caller's own steps are
  excluded, traces are labelled as raw process rather than verified facts, and
  search never scans the full log.
- The leader writes a dependency-aware mission todolist that survives review
  rounds; the review decision can advance it, and member completion marks the
  owned steps done or blocked. The frontier exposes only steps whose
  prerequisites are complete.
- Swarm snapshots and results expose `todos`, `graph`, `trace` and `traces`;
  a new `swarm_mission` event keeps Chat and IDE cards current without waiting
  for a full snapshot. All ledger structures are per-run, in-memory and capped.
- Members now control the mission through a bounded `mission` action: `status`,
  `report`, `frontier`, `search`, `add`, `update`, `resolve`, `anchor`, `link`,
  `todo_add`, `claim`, `done`, `block` and `reopen`. Members may add facts,
  findings, hints and anchors, but the goal and the leader's criteria stay
  read-only; every mutation has the same caps as the coordinator's writes.
- Success criteria are seeded as `criterion` graph nodes and protected from
  eviction. Review decisions and the final synthesis record `done` or `blocked`
  verdicts with evidence, so criterion coverage is checkable instead of being a
  free-text afterthought.
- The shared todolist gains claims, blocker reasons, priorities, first-wins
  evidence, append-only adds, step search, progress and per-owner counts, and it
  breaks model-authored dependency cycles instead of stalling every step.
- A bounded `SwarmTimeline` records each plan, claim, completion, blocker,
  finding, review and criterion verdict with its actor. `swarm_mission`,
  snapshots and results now carry `timeline`, `trace_agents`, `criteria` and
  `progress`, the result adds a Markdown `mission.report`, and saved Chat cards
  keep the new views through the bounded sanitiser.
- A realistic long-run integration test drives an eight-member, two-round audit
  with dependency waves, streaming reasoning/status events, failing and cached
  tools, a provider failure and reviewer mission searches. It exposed and fixed
  three ledger issues: a member's result is one `fact` node updated in place
  across revisions, an identical member claim is idempotent, and a member's
  explicit todo blocker survives its later successful phase. Review verification
  findings are labelled with their round. The test also pins prompt,
  concurrency, event-size and trace bounds.

### Chat

- Chat **Solo** can use the conversation's tools. With files, writes or web
  enabled, a solo turn is a short agent loop: the model answers directly or asks
  for a tool, Chat runs it in the conversation workspace and returns the
  observation, and the next call writes the answer. The reply card lists every
  call with its result and any changed files, and written files join the preview
  panel exactly like a swarm run. The final answer streams as the model writes
  it while the protocol JSON stays hidden; independent read-only calls run
  together, repeated reads reuse a run-scoped cache that a successful write
  clears, and a transient read failure is retried once. The loop is bounded to
  eight rounds and 180 seconds by default (`max_steps` up to 24, `max_seconds`
  up to 1800), reports unknown or malformed calls back to the model, and keeps
  cancellation honest. `POST /api/chat` and `POST /api/chat/stream` select the
  loop only when a `tools` object is present, so plain completions are
  unchanged.

### IDE

- `skill.read` returns long skills in pages. A truncated page includes
  `next_start`, and the tool accepts `start` and `max_chars` so the agent can
  read the rest instead of following a silently cut instruction pack.
- Focus mode is now a persisted toggle with a toolbar button, `aria-pressed`
  state and On/Off entries in the More, layout and command menus. It hides both
  panes without collapsing them, so their widths, scroll positions and content
  return unchanged. While focused, the explorer, transcript, plan, composer,
  change card and outline stop rebuilding their DOM; live output, diagnostics
  and editor review decorations keep updating, and the hidden panes repaint
  once when focus mode ends. `Ctrl+B`/`Ctrl+Shift+B` leave focus mode and reveal
  that pane.
- Auto-continue now keeps a run going across distinct work instead of only a
  plan or a write. The ceiling is 4,096 steps in 40-step segments; a sequence of
  different successful read-only calls qualifies, while replaying one identical
  call still stops. The time budget remains the hard stop.
- High-frequency rendering is cheaper. Multi-file agent writes coalesce their
  change card, tree and review refresh into one animation frame; watcher batches
  render the explorer once after the last folder; selection changes toggle row
  attributes instead of rebuilding the virtualised window; unchanged session
  lists are skipped; and live tool output paints its text immediately while
  syntax colouring moves to an idle callback. The editor's line index now
  updates in O(lines) for ordinary typing instead of rescanning the whole file.
- CSS rendering is cheaper: input, result-card and agent-node shadows change
  without a transition, the indeterminate progress bar slides with a transform,
  and the IDE, Chat and Agents surfaces switch without the full-view fade. Chat
  transcripts, the IDE transcript, change card, editor surface, agent canvas and
  solo tool cards are layout- and paint-contained; the mobile menu locks
  scrolling with a body class instead of `:has()`; and the dependency installer
  stops its border and shimmer animations once it finishes.
- Running tool calls show a live mm:ss timer in both the IDE agent panel and
  Chat, and the final elapsed time is persisted with the tool step. The timer
  shares one interval across visible rows and stops when the last call ends.
- The explorer supports multi-selection: Ctrl/Cmd+click toggles rows,
  Shift+click selects a range, Ctrl/Cmd+A selects all visible rows, Space
  toggles the focused row and Escape clears. A compact selection bar and an
  adapted right-click menu offer Open, Copy paths, Pin to agent context and
  Delete; the menu adds Hide/Show, and folders cover their contents for bulk
  actions. The project menu can select every changed file, expand changed
  folders and collapse all folders.
- The conversation's changed files now live in the agent panel, replacing the
  separate Review modal and editor review bar. A compact card shows the count
  and `+added / −removed`, then one row per file with its Added/Modified/Deleted
  status, Open, Keep and Revert actions. Expanding a row fetches and shows its
  hunks with per-hunk Keep/Revert and a jump to the hunk's line; **Revert all**,
  collapse and keyboard access are preserved, and actions are disabled while a
  run is active. The command palette can focus the card.
- The explorer tints paths changed by the open conversation like an editor's
  source-control view: green for created files, accent for modified files, red
  for deleted files, and accent folders containing a change. The active row
  keeps its selection colour, and the statuses come from the conversation's
  change record rather than watcher timestamps, so agent writes still colour
  correctly when the watcher suppresses them.
- The IDE chrome is denser without hiding controls: the project picker and its
  create/open buttons share one toolbar row, the coding model and agent mode
  moved into the agent panel header, breadcrumbs and the file-view switcher
  share one row, explorer rows are 24px, tool calls render as flat expandable
  log lines, and the composer uses a compact single action row. The keyboard
  hint stays in the empty composer, the idle agent status has a tooltip, and
  every command, shortcut and the **More** menu is unchanged.
- The agent panel renders code changes like a change view: hunk headers, old and
  new line-number gutters, numbered context, full-row green backgrounds for
  additions and full-row red backgrounds for deletions, and a file-named header
  with `+added / −removed` counts. Disjoint writes in one tool batch now apply in
  parallel; same-file writes and shell commands stay ordered.
- Workspace memory is persisted under `agent-workspace/ide/memory/` and recalled
  before every prompt as a bounded **Relevant memory** section marked as
  background. The API can list, forget one item, or clear the store. Consolidation
  and pruning keep it small across many conversations.
- Typed context items join pinned files: a symbol definition, a line selection,
  diagnostics, a working-tree or staged diff, another conversation, or a URL.
  Items are read from their authoritative source at request time, rendered with
  line numbers and a **do not re-read** note, bounded to 24 items and 20,000
  characters, and stored with the conversation. The tab, explorer and context
  menus add them; a URL is not fetched while the token estimate is computed.
- The agent gains navigation and safe refactoring tools: `go_to_definition`,
  `find_references` and `get_code_actions` in every mode, plus
  `apply_code_action` in Edit and Auto. Python definitions and unused imports
  use the AST; other languages use the outline patterns. Applying a quick fix
  re-checks the target line first and goes through the normal snapshot, Review
  and revert path.
- `agent.delegate` runs one lightweight subagent with its own conversation and
  tools, without the swarm mission ledger. It returns the answer, changed files
  and a session id for follow-up, adopts its edits into the parent's snapshot
  history, and removes nested delegation from the child. `isolate: true` runs it
  in a detached Git worktree; worktrees are listed, created and removed through
  `/api/ide/worktrees` and `/api/ide/workspaces/{id}/worktrees`.
- Named agent profiles (`agent_profiles`) restrict tools and set model, effort,
  fast mode and a session permission default; **More → Agent → Profile** picks
  one. `compaction_percent` (50–95) configures automatic consolidation. Project
  instructions now accept `.rules`, `.cursorrules`, `.windsurfrules`,
  `.clinerules`, `.github/copilot-instructions.md`, `AGENT.md`, `CLAUDE.md` and
  `GEMINI.md` as first-match alternatives, and a user-global
  `$XDG_CONFIG_HOME/mariana/AGENTS.md` is read before them.
- Hunk review now reads a removed line whose text starts with `--` (and an
  added line starting with `++`) as diff body, not a file header. Such a hunk
  previously parsed as empty, so **Revert hunk** silently left the file
  unchanged and the line counts and inline colours were wrong. The change-line
  locator and tool-output diff statistics use the same rule, including
  multi-file diffs.
- A diff larger than the review limit is refused for hunk keep/revert with a
  clear conflict instead of matching a truncated prefix and leaving part of the
  change behind; the review pane disables the hunk buttons for it.
- Reverting a file or its last hunk now deletes the change's `.orig` snapshot,
  and a re-edit after a revert reuses one snapshot instead of leaking one per
  cycle. A rejected editor save no longer creates its parent folders.
- **Duplicate thread** keeps the source's reasoning effort and fast mode, and
  archiving or restoring a thread from the global switcher updates an
  already-open project's conversation list.
- `PATCH /api/ide/sessions/{id}` parses `pinned` and `archived` with the shared
  flag parser, so `"false"` no longer archives or pins the conversation. An
  unknown hunk `action` is rejected with 400 instead of being treated as keep.
- The agent panel now classifies tool output before rendering it. Source and
  logs are syntax-highlighted, unlabelled code fences and raw JSON are detected,
  unified diffs keep distinct added/removed colours with `+`/`−` totals in both
  tool results and Markdown, and offscreen transcript entries defer
  highlighting to idle time. Thinking opens to the full reasoning while the
  model is thinking, then collapses to its newest four lines with **Show more**
  once the answer starts; a manual expand or collapse is preserved.
- The IDE toolbar now keeps only the everyday controls: project picker, **New
  project**, **Open folder**, quick open, model, agent mode and **Save**.
  Refresh, layout, model providers, **Check project**, **Revert session edits**,
  focus mode, shortcuts and **Close project** moved into one **More** menu; all
  remain in the command palette.
- The agent composer is one action row instead of two, the duplicate context
  button is gone, the context summary truncates in place, and empty context no
  longer reserves a blank line.
- With no project open, the explorer and editor offer **Open folder** and **New
  project** as the next step. A single open project no longer shows a redundant
  project-tab row; the row appears with the second project.
- The empty agent panel offers three starter prompts (**Explain this project**,
  **Review my changes**, **Add a feature**) that fill the composer and focus it,
  so the first task does not start from a blank box.
- The IDE now watches the open project for external changes. A bounded mtime
  scan reports created, changed and deleted paths (including empty folders)
  through `GET /api/ide/workspaces/{id}/changes`; the view polls it every two
  seconds, reloads clean tabs, marks dirty tabs stale, closes clean deleted tabs,
  keeps dirty deleted buffers, and rebuilds the tree after a reset. Studio's own
  agent writes are recorded in the snapshot so they do not reappear as external
  edits.
- **Follow agent edits** is a persisted eye toggle in the agent panel and a
  palette command. While it is on, each `file_changed` event opens the file at
  the first changed line, restores the task-box focus, and skips dirty or
  deleted buffers. The event now carries `line` and `deleted`.
- Python and JSON files now get automatic diagnostics when opened, saved, or
  reloaded by the agent/watcher. A status-bar problems button shows error and
  warning counts, marks results stale after an edit, and opens a clickable list
  (`Ctrl+Shift+M`). Re-checking a dirty file asks for a save first.
- Project navigation now goes beyond the active file: `Ctrl+T` searches project
  declarations, `F12` goes to definition (active outline first, then project
  declarations), and `Shift+F12` lists references. The picker reads the symbol
  under the caret, searches saved files with the existing bounded search, and
  filters declaration lines through the outline extractor. F12 now reaches the
  IDE shortcut while the editor has focus.
- The composer queues while a run is active: **Send** becomes **Queue**, each
  queued message can be edited, removed or **Steer**ed into the live run, and
  steering arrives at the next model iteration (marked in the transcript).
  Every user message can be **edited and resent** with `rewind_to`, which drops
  that turn and later ones from both the transcript and the model history.
- Conversations now have a global **Threads** switcher (`Ctrl+Alt+J`) grouped by
  project with search and an archive/history view. The first completed turn gets
  a model-written title (with **Regenerate title**), and **New from summary**
  starts a thread from a deterministic recap. Archived threads leave the active
  list and can be restored.
- Changed files get a summary above the composer and a multi-file review pane:
  keep or revert a whole file, decide each hunk, or review inline with added/
  removed decorations and a Previous/Next/Keep/Revert bar. Reverts refuse a file
  changed after the agent (`409`) instead of overwriting it.
- Images can be attached by picker, paste or drop (four PNG/JPEG/WebP/GIF files,
  4 MB each). They reach OpenAI-compatible, Anthropic and Ollama as native image
  parts; text-only local runtimes receive an attachment note. Reasoning effort
  and fast mode are sent when the provider supports them.
- `agent.swarm` replaces `agent.spawn` as the only team tool. A single `task` or
  one-item `tasks` list delegates to one worker; several tasks start a swarm.
  Per-member `model`, `effort`, `fast` and `deny_tools` are sent with each
  model call, and the separate **Subagent model…** setting is gone.
- **More → Notifications and focus** adds desktop notifications (background tab
  or unfocused window), an optional done sound and a screen wake lock during
  runs. The wake lock is released on completion, cancellation and tab hide.
- The IDE agent panel streams long shell output into the pending tool card as it
  arrives, coalescing updates at 4 KB or 120 ms and keeping the newest 24,000
  characters, so `shell.exec`, `env.run`, `env.create` and `code.verify` show
  progress before the command returns instead of a silent spinner. Completed
  calls keep their final bounded output.
- Very long agent transcripts now render a bounded window of the newest 160
  entries with a **Showing the last N of M entries** row and **Show older**. New
  events append their DOM in place, a finished run trims old nodes with the
  scroll position preserved, and replaying a finished session only appends or
  refreshes entries whose shape is unchanged, so a multi-thousand-entry session
  no longer rebuilds the panel on every update.
- Parallel swarm thinking is compact: one thinking agent keeps the full-width
  thought row, while two or more show an animated box of per-agent tiles with
  **Expand all**/**Collapse all**; tiles update from `swarm_agent_reasoning` as
  each member thinks. See `docs/ide.md`.
- The explorer gains drag-and-drop moves into folders (refusing a move into the
  source itself or a descendant), **Enter**/F2/Delete/Backspace on the focused
  row, and an **F5** or toolbar refresh. A move remaps open tabs and refreshes
  the tree.
- Voice commands work without leaving dictation: a “Mariana …” phrase sends,
  stops, starts a conversation, saves, checks the project, reads the last reply,
  stops reading or refreshes files. Transcription jobs show their progress in
  the voice status, and the palette adds **Dictate a task**, **Read the last
  reply aloud** and **Stop reading aloud**.

- The swarm tool card shows a mission progress bar, the next ready step,
  dependencies, evidence and blocker reasons, criterion coverage, the activity
  timeline, graph anchors and the mission report. It handles the expanded
  `swarm_mission` payload incrementally and shares the mission row and graph
  helpers with Chat.
- The IDE now owns the viewport: no page padding or raised card, editor-first
  tab chrome, flatter One Dark surfaces and an editor-style status bar. `Ctrl+Alt+Z`
  toggles focus mode, which folds both side panels and hides the global sidebar
  and top bar; leaving the view restores them.
- The swarm tool card shows the mission todolist, exploration-graph counts and
  trace count, and handles `swarm_mission` events incrementally.
- Removed the top-bar backdrop blur, added paint containment to the side panes
  and switched to overlay scrollbar thumbs, reducing per-frame compositing work
  in long sessions.

### Performance

- The agent hot cache gained a decoded-text layer with a compact `array('Q')`
  line-offset table. Repeated `file.read`, `file.search`, `code.diagnostics` and
  `csv.read` calls reuse the decode, line split and SHA-256 digest, and
  concurrent readers share one decode. A successful read-only result can also be
  reused by the next swarm run in the same workspace; the key includes the file's
  `mtime_ns`/size, so an edited file is a miss. `MARIANA_SWARM_HOT_AGENTS=0`
  disables cross-run reuse and `MARIANA_TEXT_CACHE_MB` sets its budget.
- Swarm signal delivery uses one deque per recipient and a condition variable
  instead of scanning the full message history on every `unread`; `swarm_end`
  and the result report `signals: {sent, delivered, pending, history, quota}`.
  Blackboard recall caches its token set per entry version.
- A free-threaded CPython lane (`.venv-nogil`) now runs beside the GIL
  environment and is used by default when installed and verified. The wrapper
  re-executes into it before PyTorch is imported; `--gil` (or
  `MARIANA_NOGIL=0`) forces the GIL lane, `--nogil` keeps a missing lane
  explicit, and an unavailable lane falls back silently in the default mode.
  `scripts/venv_matrix.py` creates/installs the lane, runs the two test suites in
  parallel, and compares both interpreters; `scripts/parallel_bench.py` measures
  a representative pure-Python agent workload. On an Intel i9-14900HX, 8 threads
  delivered 7.60× on the nogil lane versus 0.65× on the GIL lane, a 10.9×
  threaded-throughput advantage, at the cost of a slightly slower single-thread
  run. Use `--gil` for GPU wheels or workloads that have no free-threaded build.
- The runtime report (`python mariana.py runtime`) lists the GIL and nogil
  interpreters, their versions, paths and actual GIL state, and the matrix
  rejects a free-threaded build started with `PYTHON_GIL=1`.

- The client token estimate now scans UTF-16 code units directly instead of
  allocating an iterator per character; a 100,000-character draft estimate is
  about twice as fast, and surrogate pairs still count once.
- The outline extractor skips Python/Ruby body lines that cannot be declarations,
  uses a character loop for indentation and brace depth, and reuses the family
  pattern/comment tables. A 20,000-line Python file without symbols extracts
  roughly 3–4× faster; JavaScript brace families improve more modestly.
- Agents run-event rows serialize their JSON details on first open instead of
  building a formatted string for every rendered event.
- The IDE folder watcher pauses when the browser tab is hidden and reconnects the
  active project when it becomes visible again.

## v2.3.3 — 2026-11-24

### Agents

- Swarm tools now use a run-scoped read-result cache with single-flight
  duplicate suppression: two members reading the same file or fetching the same
  page share one execution, and a successful write clears the cache before any
  later read. Only known read-only tools are cached, results are bounded and
  in-memory, failures are never cached, and network entries expire after 30 s.
  Independent read batches execute in parallel while writes stay ordered; the
  result reports cache hits, saved time and stored size.
- The leader has a free hand to plan a large team: the safety ceiling is 64
  agents (default 16 in AML and 8 in Chat). Model calls are metered separately
  from tool executions (defaults 16 and 32 concurrent) so a 64-agent plan queues
  safely instead of firing every provider and disk call at once. Chat and IDE
  defaults were raised to 8 and 16 agents. Planning output grows with the team
  size, and reports from more than 12 agents are condensed in parallel groups
  before the final synthesis so no member is silently dropped. One read pool
  serves every member, so a large team cannot create hundreds of per-turn
  threads.
- Member prompts now put the immutable instructions, tools and briefing first
  and mutable state (peer digest, blackboard, plan, inbox) in the user turn.
  The system prefix is byte-identical across phases and tool turns, so provider
  prompt caching can reuse it: OpenAI receives `prompt_cache_key`, llama.cpp
  receives `cache_prompt`, other compatible providers use their automatic prefix
  cache, Anthropic receives `cache_control` on the system/tools block, and
  cached-token usage is parsed and reported. A rejected cache parameter is
  retried without it.
- The leader skips planning when the caller already supplied complete agent
  tasks and tool grants; a feedback round where every review scores 4+ with no
  open issue stops without a leader decision. With a reasoning effort set,
  routine tool turns reuse low effort while the first turn and wrap-up keep the
  configured level; the swarm node exposes this as `adaptive_effort` (default
  true, false sends the configured level on every turn).
- Swarm snapshots and results expose `cache` (tool hits, saved time, stored
  bytes, prompt-cache hit rate); Chat swarm cards and the IDE's bounded swarm
  observation show the hits and hit rate. The cache is per run and never
  written to disk.
- The designer metadata for a swarm node no longer lists the `goal` field
  twice, and the protocol test now rejects duplicate field keys.
- AML is now v1.9 (additive; every 1.8 document runs unchanged). AMP 1.10
  discovery reports the new field, and its specification documents the `cache`
  result object.
- A process-wide hot cache keeps decoded workspace files in system RAM, keyed by
  absolute path plus `mtime_ns`/size so a changed file is never served stale.
  Its budget is a fifth of available memory (64 MiB–2 GiB), overridable with
  `MARIANA_HOT_CACHE_MB`; large and binary files are excluded and writes or
  shell commands that may change files invalidate entries. `cache` now reports
  `hot_hits`, `hot_misses`, `hot_entries`, `hot_chars` and `hot_budget`.
- Workspace tools handle real projects: `file.read` lists a directory instead of
  failing, follows symlinks that stay inside the sandbox, detects binary files,
  streams files above 8 MB by line range, and suggests close paths plus nearby
  entries when a path is missing. `file.list` accepts a folder, nested pattern
  and recursion; `file.tree` reports directories too, supports depth and up to
  20,000 entries.
- Context compression now uses CRAFT (Context Reduction with Anchors, Facts and
  Traces). Observations are ordered newest-first, tool results are compressed
  structure-aware, compacted turns become episode cards naming tools, anchors,
  errors and decisions, and a run-wide evidence ledger shares paths/lines seen
  by any member. Handles keep a 260-character summary and anchor list while the
  full text remains retrievable. Default budgets increased to 24,000 prompt
  characters, 8,000 observation characters, a 400,000-character context bank,
  96,000 characters per agent and 32,000 per retrieval slice; `cache` reports
  compression ratio, episode count, stored items and evidence anchors.
- `file.search` uses `git grep` in a Git work tree (respecting `.gitignore` and
  searching in milliseconds), falls back to the Python walker for non-Git
  folders, raises the scan ceiling from 2,000 to 50,000 files, and treats an
  invalid regular expression as a literal search instead of failing. Search
  results report their engine and the fallback.
- Swarm tool arguments are normalised before dispatch: `file_path`/`filePath`
  map to `path`, `startLine`/`from`/`to` to line ranges, `q`/`glob` to query and
  include, `cmd` to command, numeric strings to numbers, and quotes/backslashes
  are cleaned. Equivalent spellings now share one cache entry and one executor
  call.
- A leader/verifier reply that contains only DSML or tool-call markup is never
  used as the final answer; synthesis falls back to the members' work. A member
  whose reasoning consumes the visible output budget gets one compact,
  evidence-only repair prompt instead of returning raw observations.
- Short runs reserve 15% of their budget for synthesis, no longer extend a 6-8
  step member budget, give members a visible step-budget warning, and tell the
  planner not to add an agent that only waits for every other member. Member
  prompts put all shared instructions and briefing first and member-specific
  tools/identity last, so the first member warms the provider prefix cache for
  the rest. Planning uses low effort on runs of 300 s or less.
- A synthetic 150 ms-per-read benchmark measured 0.151 s for two identical
  reads (one executor call), and four distinct reads at 0.602 s serial versus
  0.154 s when batched. This measures the tool/cache path only; it is not a
  matched end-to-end agent benchmark.
- Live checks used the saved DeepSeek endpoint against the 3.5k-file Shotcut
  checkout. A read-only bug audit completed in 156 s with 46 tool calls, zero
  tool failures and a verified seven-row table; a targeted three-agent audit of
  two source trees completed in 56 s (6 s planning, 27 calls, zero failures)
  with a nine-row table and its rejected candidates listed separately; a
  four-agent ownership audit completed in 93 s with 16 calls and zero failures.
  A documentation swarm updated only `README.md` in a disposable copy in 188 s.
  These are observed local runs, not a matched comparison with another coding
  agent.
- Native tool markup can no longer become an answer. The tolerant DSML reader
  accepts lost slashes, duplicated closers, unclosed blocks, truncated markers,
  `<parameter name="file.read">` envelopes and an `invoke name="plan"` body;
  a batch sent as one JSON array inside `<calls>` or `<invoke name="calls">` now
  executes every call instead of only the last JSON object. A reply that still
  cannot be parsed is repaired with a concrete JSON example, and the final text,
  transcript and swarm member output run through one sanitiser that returns
  prose or nothing, never markup. Replaying a real 32-turn DeepSeek audit raised
  parsed calls from 1 to 2 on each batched turn (the model had repeatedly
  observed "only one result returned?"); a targeted read-only rerun against
  Shotcut then finished in 240 s with a 2,157-character report and no markup in
  the output.
- The leader now plans for parallelism rather than a small team: size the team to
  the work, give every independent workstream its own member and reserve
  `depends_on` for a real hand-off, so a broad audit starts with a wide first
  wave instead of a chain. The IDE's swarm hint says sixteen agents (was six),
  and the IDE runs eight read-only tool calls concurrently (was four).

### Interface

- The IDE context ring moves during a run. The server publishes a `budget` event
  after every tool round with used tokens, the context window, percent and
  remaining context; the composer still substitutes the live draft locally
  between events, so typing and tool work both move the ring before the run
  ends.
- IDE panes have no fixed maximum width or height: the explorer, editor and
  agent can each be dragged until the next pane reaches its minimum, so one
  pane can fill the window. Preferred sizes are still remembered and restored.
- Agent-panel tool cards show a failure callout with the error and recovery
  hint, and offer **Copy result** and **Copy input** beside **Open file**. The
  streaming status line distinguishes a tool call in flight, a plan and a final
  answer.
- **Copy conversation** sits above **Export as Markdown** for every
  conversation. Both include tool calls, tool output and errors, so a pasted
  transcript keeps the evidence.
- IDE interaction fixes: choosing an `@` file mention inserts the path without
  leaving the trigger character behind, the mention popover closes when the
  project changes or the view is left, a conversation from another project
  opens in that project, and a draft typed while a send is in flight is kept.
  The last answer appears immediately and survives a failed session reload,
  and pending tool cards are marked ended rather than running forever. Reload
  on a stale tab asks before discarding unsaved edits, and rapid reopen or
  duplicate-open requests cannot create a second tab or overwrite a newer
  buffer.
- Package docstrings, `mariana --help`, and the citation metadata now describe
  Mariana as a one-stop research and development studio for language models,
  matching the README. The technical model documentation keeps its DRV-LM and
  hybrid diffusion-AR terminology.

### Reliability

- Tool arguments are normalised in one shared helper used by the IDE, the flow
  runtime and the swarm: `file_path`, `filename` and `path` become `path`, `q`
  becomes `query`, `offset` becomes `start_line`, `limit` becomes `end_line`, a
  bare string becomes the tool's primary argument, list and number spellings
  are coerced, and `file_search` resolves to `file.search`. The swarm no longer
  keeps a private copy of the alias table, so the three callers cannot drift.
- An incomplete native tool call is returned to the model with a repair round
  that names the missing keys instead of running and failing. After two rounds
  the call runs so the executor's precise error is visible, and the repair
  budget resets only after a complete call, so a stubborn model cannot be
  repaired forever.
- IDE bug sweep. Session lists apply their recent-window after filtering by
  project, so a busy project cannot hide another project's older conversations;
  deleting a project reserves it until its files are gone, so a run cannot
  start in a half-deleted workspace; change snapshots are written atomically; a
  failed `file.edit` no longer creates empty parent folders; cancelling a run
  interrupts the network retry wait; pinning a file no longer filters the
  project map down to that file; hidden paths are removed from both shapes of a
  `file.list` result; and a corrupt session timestamp no longer breaks the
  conversation list.

### Training

- New AXIOM corpus codec (`mariana/axiom.py`, `train --axiom`). Its English
  semantic layer replaces connectors with one-byte mathematical operators,
  canonicalises number words and typography, and iterates to an idempotent
  normal form. Its codec layer makes the technique safe on any dataset.
- AXIOM `auto` profile detects the corpus from a spread sample and selects the
  smallest codec: a lossless 129-entry dictionary for text (words, phrases,
  Unicode math symbols, emoji, LaTeX commands and CJK n-grams), 4-bit DNA
  packing, 5-bit protein packing, or an identity codec for binary and
  incompressible data. Non-English and mixed-language corpora use the
  dictionary without the English semantic layer. `compact` and `reversible`
  force English connectors; `lossless` keeps text exact.
- The selected codec is stored in the checkpoint (`axiom_codec` JSON) and in
  the prepared-corpus manifest. `gen`, `think` and `bench` encode their prompt
  and decode their output with it; a resumed run validates the corpus against
  the stored codec and refuses a mismatch. `--show-axiom` prints glyphs,
  dictionary previews or the packing label.
- AXIOM-prepared corpora are cached under `trained-model/axiom/`; large corpora
  are sampled for codec selection and encoded line by line. Studio exposes the
  toggle and four profiles in Advanced settings for DRV-LM runs and rejects
  AXIOM with NCM.
- New `scripts/axiom_corpus.py` to measure, inspect or pre-convert a corpus, and
  `docs/whitepapers/axiom.md` plus `docs/axiom.md` for the design, measurements
  and evaluation protocol.
- AXIOM 2.2 bug sweep and escape mode: streamed and in-memory rewrites now
  agree on lone CR and mixed line endings, canonicalisation freezes line
  protection so filler removal cannot create or reclassify a fence,
  ambiguity-weighted language scores plus sentence votes stop English and
  Spanish prose being called mixed, truncated cache payloads and in-place
  rewrites are rejected, and a literal operator byte is escaped as
  `0x00 <byte>` instead of disabling the connector layer. On a 206 MB English
  corpus with a few stray C0 bytes this raised the saving from 15.5% to 26.0%
  and kept 6.2 M connector hits.
- NCM generator LR now defaults to `1e-3` (was `3e-4`), including the integrated
  `--ncm-generator-lr`; Studio Smart Options scales from `1e-3`. On a 7.6 MB
  English sample, 800 generator steps reached teacher code accuracy 0.312 versus
  0.229 at the old default; free-running code accuracy also rose. Tokenizer LR
  is unchanged.
- NCM evaluation prints `free_bytes` alongside greedy `FREE` code accuracy: the
  fraction of generated bytes that match the tokenizer's decode of the true
  codes. It separates generator drift from the frozen tokenizer ceiling.
- NCM short-run sweep. A single global concept level is high-entropy on varied
  text and drives error accumulation; the 12-level paper ladder reached 0.080
  free-byte accuracy after 800 steps, while `64,96,128` reached 0.150 with
  3 NFE and `32,...,128` reached 0.123 with 7 NFE. A single-level ladder is not
  recommended (0.071: every position loses the informative draft). The runbook
  documents the measured trade-off; the paper ladder remains the default.
- NCM opt-in stabilizers: `--prefix-noise` and `--prefix-dropout` perturb the
  cumulative prefix latent while training, and `--byte-weight` /
  `--free-byte-weight` add a frozen-decoder byte-reconstruction auxiliary. Noise
  0.5 raised free code accuracy 0.0053 -> 0.0071 on the paper ladder; both byte
  auxiliaries changed the code/byte trade-off and were mixed across ladders, so
  all four are off by default.
- NCM bug fixes: `RMSNorm` casts its weight to the activation dtype, restoring
  the fused kernel under bf16/fp16 autocast; code caching now puts the frozen
  tokenizer in eval mode and restores its previous mode, so `--cache-codes` is
  deterministic even for a tokenizer with dropout.
- DRV-LM checkpoints are written atomically (temporary file plus `os.replace`),
  and Ctrl+C saves the last completed optimizer step, so a crash, full disk or
  interrupt no longer leaves a truncated checkpoint.
- Resume is validated before training: `--resume` requires the checkpoint for
  the stage being continued, rejects an NCM checkpoint in DRV-LM, and `--steps`
  must exceed the saved step; `--init-from` and `--resume` are mutually
  exclusive. A shape mismatch reports the config hint instead of a raw
  `load_state_dict` error.
- Model geometry is checked before allocation and at the Studio boundary:
  `dim` must divide by `heads` into an even RoPE head size, and context, block
  size and loop count have explicit lower bounds.
- A non-finite DRV-LM gradient update is dropped with a warning instead of
  stepping NaN weights. NCM keeps its documented abort-on-nonfinite behavior.
- FlexAttention block masks now receive the per-row causal-only annealing
  decisions, which were previously ignored on the `--flex` path.
- Studio reads checkpoints, creates overwrite backups and copies NCM tokenizer
  files without holding the job-state lock, so `/api/state` and the UI stay
  responsive during large backups. It reports a crashed paused run as failed,
  terminates and reaps a trainer if output reading fails or Studio closes, and
  turns corrupt checkpoint/load errors into actionable messages.

## v2.3.2 — 2026-11-22

### Agents

- New `assert` guardrail node: a safe expression must be true, and a false
  result fails the run with an interpolated, actionable message.
- New `validate` guardrail node: structured output is checked against a bounded
  JSON Schema subset with precise `path: message` errors. `warn` mode exposes
  `valid`/`errors` to a following condition instead of failing the node.
- `llm` and `agent` nodes accept `fallback_model`. A failed main model call is
  retried on the fallback, and an agent keeps using that fallback for its
  remaining tool rounds.
- Swarm leaders now plan testable success criteria, a short plan for every member
  and optional `depends_on` edges. Members without dependencies run together;
  dependent waves wait for their inputs. Cycles are removed with a warning.
- New swarm fields: `criteria` (caller acceptance checks), `effort`
  (`low`/`medium`/`high` reasoning where supported) and `reflection` (one
  plan self-check before a member finishes).
- Member plans persist across turns and appear in prompts, snapshots, results and
  the swarm card. A member that finishes with open steps is asked once to
  complete or justify them.
- After a review round the leader reports `gaps`; synthesis verifies the success
  criteria and returns `unmet_criteria`. Both reach the result, warnings and UI.
- Read-only tool failures with a temporary error are retried once in swarms and
  flow agents. Writes are never retried. Deterministic failures carry a recovery
  hint, and an unknown tool id gets a closest-match suggestion.
- A member that repeats the same call three times receives an explicit anti-loop
  hint, and member state reports `tool_calls`, `tool_failures` and
  `tool_retries`.
- Swarm peer digests are ranked by relevance to the member's own task and
  identical results are sent once. A review prompt no longer repeats its
  target's result, a pipeline stage shown in full is excluded from the digest,
  and a review keeps the member's work summary instead of replacing it.
- A swarm retry after an empty or truncated turn keeps native tool calling, and
  a member may self-check an open plan once in every work phase.
- AML `agent` nodes compact older tool rounds into a ledger once the transcript
  passes about 24,000 characters, and repair a malformed or empty action with up
  to two correction turns instead of returning raw prose or `{}` as the answer.
- Swarm context reads are charged only for the slice returned; an offset at or
  past the end is reported without reserving pool space.
- AML is now v1.8 and AMP v1.10, with updated specifications, discovery metadata,
  the new `swarm_agent_plan` event, live `assistant_delta`/`reasoning_delta`
  events and a `swarm.reliability` description. The project version remains
  unchanged.

### Interface

- Chat streaming now shows a live turn row with the current phase (`Waiting`,
  `Thinking`, `Writing`), elapsed time, time to first token, an output rate and
  an inline Stop button. Reasoning streams into a disclosure that stays
  collapsed once the user closes it.
- The message area gains a `New output ↓` affordance while the reader is scrolled
  away from a live reply, and live Markdown carries an accent edge so streaming
  text is distinguishable from a finished answer without shifting the layout.
- The Agents run panel gains a **Live output** pane for the current model turn
  and every active swarm member, with reasoning, per-block status, character
  count, streaming rate, time to first delta and automatic follow when the
  reader is at the bottom. A copy button grabs the current live transcript.
  Token deltas are hidden from the event log by default; a **Hide token deltas**
  toggle brings them back for inspection.
- Agents canvas cards show a live one-line preview while their node writes, with
  a pulsing dot and an accent border. A swarm card names the active member count
  and the latest member's text.
- Run events now lead with a human-readable summary (started/finished, tool and
  path, plan, swarm review, log) and keep the full JSON in a collapsed
  **Details** disclosure. The run header adds a live indicator and a cumulative
  output-token badge. Swarm events carry their owning node id, so the canvas and
  event log can place them on the right card.
- Chat live reasoning keeps its open or closed state through the final render
  and shows a growing character count; the live row adds a running token
  estimate alongside elapsed time, first-token latency and estimated tok/s.
- A swarm run that ends without a leader synthesis now replies with a compact
  report: the outcome, one headline per agent that delivered, the agents that
  did not finish with their reason, and a pointer to the full hand-offs. The
  raw member concatenation no longer fills the chat bubble, and a synthesised
  answer is still returned unchanged.
- The swarm card now renders below the answer instead of above it. It gains an
  **Assembled** badge for runs without a leader synthesis, a **Time limit**
  badge, a collapsible **Run notes** list, a one-line result preview on finished
  agent rows, and a visible expand/collapse affordance on every row. The notice
  under a swarm reply shows one short note plus a count instead of a truncated
  concatenation of every warning.
- Chat's swarm settings now have a **Research depth** preset: Standard (5 min,
  10 rounds), Deep research (15 min, 16 rounds) and Extended (30 min, 24 rounds).
  Deep research is the new default; saved settings from the old hidden 5-minute
  default migrate to it. The server accepts up to 30 minutes and 24 rounds
  instead of the old 5-minute/12-round ceiling, and the mode tooltip and context
  line show the selected duration. A timed-out report points to the setting.
- When a Chat run writes or edits files, the last previewable file now opens in
  the preview panel automatically (when automatic previews are on), and every
  written file stays selectable there. HTML designs render script-free, code
  opens as source, and images open from a bounded data URL. A new read-only
  `GET /api/chats/{id}/file?path=…` serves conversation-workspace files with a
  resolved-path check, and previews survive a reload through the run's
  `changed_files`.
- The swarm card shows a live elapsed badge and pulsing activity dot, per-member
  token rate after a turn, and a dashed live preview that says “Preparing a tool
  call…” instead of flashing partial JSON. Live output auto-follows when the
  reader has not scrolled away.
- Home is now a compact command centre: one primary action, a four-item quick
  action strip, workspace counts, recent conversations and jobs, and system
  health. The oversized hero, duplicate stat tiles and separate runtimes card
  are gone.
- A missing chat-ready model is explained on Home with a direct route to
  Discover, instead of failing later in Chat.
- Mobile navigation is a proper disclosure: the menu button reports
  `aria-expanded`, opening moves focus into the navigation, `Escape` closes it
  and returns focus, and resizing to desktop closes it cleanly.
- The command palette now opens with workspaces and actions only; chat models
  join the list once the person types, so the resting palette stays short.
- The theme follows the operating system until an explicit choice is made, and
  the saved choice now survives reloads (it was stored as JSON but read as a
  raw string before).
- Smaller polish: calmer top bar, view-change fade, consistent pressed states,
  interactive list-row hover and a wider mobile drawer.
- Chat's empty state now has a clear recovery path for a missing or unavailable
  model and three prompt starters that fill the composer; the prompt menu uses
  the same helper.
- Mobile Chat gained a visible conversations button and a close button in the
  drawer; the drawer now fills the chat area instead of leaving a gap below the
  top bar.
- The Models empty state distinguishes an empty library from filtered results:
  filtered views offer **Clear filters**, while an empty library offers Discover
  and Add endpoint.
- Models and Fine-tune remember the last tab for the session, so returning from
  another workspace no longer jumps back to Library or Setup.
- Train and Fine-tune keep their primary action in a sticky footer while the
  form scrolls, so starting a long run does not require scrolling to the end.

### IDE

- Coding skills are now automatic: every skill's id, name and description is in
  the agent prompt (bounded to a small section budget, with any overflow ids
  still listed), and the prompt tells the agent to load the relevant ones with
  `skill.read` when a task needs them instead of waiting for the user to name a
  skill. The manual **Use** button is gone; the skills manager states that all
  skills are available automatically. Swarm members receive the same automatic
  skill list.

- Breadcrumbs above the editor show the workspace, folders and active file.
  Folders reveal and expand in the explorer; the row ends with copy-path and
  file-action controls.
- The command palette now lists IDE actions as well as global ones: quick open,
  save/save-all, find/replace, go-to-line, reopen/close/tab switching, panel
  toggles, focus mode, font scaling, reveal, pin-context, new file/folder/chat,
  project check, refresh and revert. `Ctrl+Shift+P` opens it directly.
- Quick open starts with per-project recent files, supports arrow/Home/End
  navigation, and marks results that are already open or edited.
- The tab strip preserves its horizontal position, scrolls the active tab into
  view, scrolls sideways with the wheel, and gains an open-files menu with
  active/edited markers, save-all and close actions. `Ctrl+Shift+T` reopens the
  last closed tab, and `Ctrl+PageUp`/`Ctrl+PageDown` cycle tabs.
- File and project tabs support Left/Right keyboard navigation; file tabs also
  support Home/End.
- The editor font scales between 12 and 22 pixels with `Ctrl+=`, `Ctrl+-` and
  `Ctrl+0`; changing it re-measures the gutter, overlay and virtualised window.
  The preference is remembered and applied per editor.
- The status bar keeps the file path and the cursor line/column in separate
  fields, so the path no longer disappears while typing.
- Focus mode folds both side panes and restores them in one step from the layout
  menu or the palette. `Ctrl+Shift+F` opens project search from anywhere in the
  IDE.
- The composer has a selection button that inserts the current editor selection
  as a path-labelled fenced block, capped at 40k characters.
- The empty editor offers Quick open, New file and New chat actions, and
  `Ctrl+Shift+?` opens a shortcut reference.
- A new **Outline** tab lists functions, classes, types, Markdown headings and
  HTML ids with nesting and line numbers. Rows jump to their line and highlight
  as the caret moves; a filter box narrows long files. `Ctrl+Shift+O` opens the
  searchable **Go to symbol** picker, and both actions appear in the palette.

### Fine-tuning

- Hugging Face fine-tuning now supports 4-bit NF4 and 8-bit QLoRA. The frozen
  base is quantized with double quantization, LoRA updates stay in float32, and
  older CUDA cards use fp16 with a gradient scaler. A 7B base that needed ~14 GB
  in bf16 fits a 6-8 GB card at short context.
- Added the **Low-VRAM LoRA (4-bit)** preset: batch 1, accumulation 8,
  gradient checkpointing, quantized weights and an adapter-only result. The
  preset is selectable in Fine-tune and documented in
  [`docs/low-vram-finetuning.md`](docs/low-vram-finetuning.md).
- Auto memory tuning reads the base parameter count and total VRAM before
  loading, switches to 4-bit when uncompressed weights do not fit, enables
  gradient checkpointing, and halves the micro-batch while raising accumulation
  to keep the effective batch. It logs every decision.
- The training loop recovers from a real CUDA out-of-memory: it empties the
  cache, shrinks the micro-batch (or enables checkpointing at batch 1) and
  restarts the step. An unrecoverable case stops with 4-bit and context advice.
- Validation batches shrink or skip with a warning instead of failing the run.
- Cross-entropy is computed in 256-token slices, so a large vocabulary no
  longer materialises a full float32 logits tensor for the batch.
- Chat data is streamed and text is tokenized into a compact int32 token store;
  `max_tokens` and `max_examples` caps bound memory on very large datasets and
  are adjustable in Advanced.
- Training now uses shuffled epoch batches with length grouping instead of
  independent random draws, so every example is seen and padding is lower.
- A requested merged model is built on CPU after training. If the merge runs out
  of RAM, the adapter is still published and the job completes with a warning.
- The plan estimates peak VRAM, shows a 4-bit peak when the base does not fit,
  warns about full or final-layer training on a small card, and explains a
  missing bitsandbytes or accelerate install before the run starts.

### Performance

- Studio's Python transport now keeps HTTP/1.1 connections alive, serves
  gzip-compressed text assets, and sends ETag/Last-Modified validators, so a
  reload transfers 304s instead of every script and stylesheet.
- Assembled `index.html`, every view include and every static file are cached in
  memory and invalidated by mtime, eliminating repeated disk reads and template
  splicing on each asset request. Error responses close the connection so a
  keep-alive socket can never be left with an unread body.
- The loss chart gets a WASM min/max decimator: long runs keep the spike in every
  pixel column, reducing a 100k-point series to a few thousand drawable points.
  Browsers without WebAssembly use the identical JavaScript fallback.
- When WebGPU is available, the chart grid and polylines render on the GPU and
  are composited beneath the 2D labels and markers. A small startup read-back
  self-test verifies the pipeline; failures, device loss or a blank frame fall
  back to Canvas 2D immediately.
- Chat live rendering coalesces Markdown paints as before; reasoning text is
  painted at most every 100 ms and the elapsed/rate row updates at 4 Hz without
  rebuilding the message.
- AML `llm` and `agent` streams now emit coalesced `assistant_delta` and
  `reasoning_delta` events about eight times a second, so the run panel can show
  live text without an event per token. Deltas are trimmed first when a run's
  bounded history overflows.
- The run live pane rescans events only when the latest sequence changes, and
  hidden delta rows are skipped before filtering and row construction.
- The IDE now sends the full task once as the user message and keeps only a
  600-character anchor in the system prompt, removing up to 2,400 duplicated
  characters from every model call in a long run. A truncated active-file or
  pinned-file preview is explicitly labelled instead of silently ending mid-file.
- Each IDE tool result is bounded once and the same value is used for the
  transcript and the event, removing a second JSON serialisation on every call.
- Swarm context grants use O(1) accounting instead of summing every member's
  grant on each request, and peer digests avoid repeating results already shown
  in the prompt.
- Chart extents are now found in one pass instead of allocating `steps`/`values`
  arrays and spreading them into `Math.min`/`Math.max`, which also removes the
  argument-limit failure on very long runs.
- The WebGPU path builds line and grid vertices into one flat `Float32Array`,
  reuses a grow-only vertex buffer across frames and rewrites the resolution
  uniform only when the chart size changes, removing per-frame allocation and
  upload work.
- `application/wasm` is compressed like the text assets, so the decimation
  kernel transfers gzipped alongside scripts and stylesheets.
- IDE coding runs now execute independent read-only tool calls in parallel, up
  to four at a time. Writes, deletes, shell commands and swarms stay strictly
  ordered, and results are still returned in the order the model requested.
- `file.read` now returns up to 200 lines or about 3,600 characters, reports the
  real `end_line`, and adds `next_start_line` for continuation, avoiding wasted
  re-read rounds on larger files.
- Tool-observation clipping preserves the exact included line range; shortened
  reads no longer leave a stale `end_line` that could make an agent skip code.
- Saved conversation lists use an mtime/size-keyed cache, removing repeated JSON
  parsing when a project refreshes its session list during long coding runs.
- The code editor rebuilds its line index and finds the edit boundary in a single
  pass instead of two full-buffer scans per keystroke.
- Find-in-file refresh is debounced, and bracket matching is cached by text
  version, grammar and selection, so scrolling and typing stay responsive in
  large files.
- Applying an agent edit reads the changed file once instead of twice.
- Chat streaming now repaints the live Markdown at most once per 80 ms instead
  of once per token, coalesces scroll-to-bottom to one frame, and pauses paints
  in a hidden tab until it is visible again. The final reply is still rendered
  authoritatively when the stream ends.
- Swarm cards repaint at most about eight times a second and immediately on a
  terminal event, so agent chatter no longer rebuilds the card every frame.
- Conversation search, model-library filters and the IDE session search are
  debounced; typing no longer rebuilds every sidebar row or model card per key.
- Chat renders are now incremental: sending or finishing a message rebuilds
  only the article that changed instead of re-parsing and re-highlighting the
  whole conversation. The streamed Markdown is painted block by block, reusing
  completed blocks and caching closed code fences, so live output scales with
  the text that is still growing rather than with the whole reply.
- The IDE live preview uses the same incremental Markdown path and resets its
  block cache only when the bounded preview window slides.
- The chat sidebar keeps a snapshot, reuses rows by conversation id, and skips
  rebuilding when the list and search have not changed. Saving a message only
  refreshes the row whose title, preview or timestamp changed.
- The Agents canvas reuses node and edge SVG elements between renders. Node
  status, selection, labels and positions are patched in place, and edges are
  rebuilt only when the connection structure changes; editing node data no
  longer recreates the whole diagram. Selecting an edge repaints two paths
  instead of every connection.
- Run event history merges each new batch into the existing ordered list in a
  single pass, replacing the per-frame map, sort and full-history spread. The
  event panel also prepends only newly arrived rows and trims the oldest,
  instead of rebuilding 140 rows and their listeners on every snapshot.
- Historical chat and IDE messages highlight code in idle slices; the visible
  two turns stay eager, so opening a long conversation paints immediately and
  fills in syntax colour without blocking input.
- Preview artifacts are cached per message, so the conversation-wide artifact
  list no longer re-scans every code fence on each preview or stream finish.
- Node summaries are cached against a document revision, model catalog and
  agent list; validation and run repaints no longer rebuild every summary.
- The minimap redraws at 10 fps during drag, pan and zoom instead of every
  frame, and pointer-driven edge hit testing is coalesced to one animation
  frame with a node map instead of repeated linear searches.
- Arrow-key nudging and drag completion update only the inspector's position
  value, leaving every other field and its focus untouched.
- Chat, IDE tree and transcript scroll listeners are passive, so scrolling is
  never delayed by the inline handlers.
- The Agents run panel is built once per run. Status, steps, elapsed time,
  variables and output update in place, event rows are rebuilt only when the
  event list or filter changes, and the inspector is rebuilt only when its
  selection, node outcome or breakpoints change. Editing a field or typing in
  the event filter keeps focus while a run streams.
- Run snapshots repaint node status classes in place instead of recreating
  every node element, keeping large flows responsive during a run.
- The IDE project tabs, file tabs and workspace picker skip rebuilding when
  their visible state is unchanged, which removes redundant DOM work on every
  project switch and status event. The model source picker is reused when the
  catalog has not changed.
- Symbol extraction is cached per tab and only runs while the Outline panel is
  visible. Typing coalesces refreshes to one scan per 250 ms, and identical
  outlines are not repainted.

### Reliability

- Parallel tool batches preserve the model's call order, transcript order and
  per-call signatures. A batch containing a write, delete, shell command or
  swarm falls back to ordered execution.
- Parallel tool workers are daemon threads, so a slow request cannot keep the
  Studio process alive during shutdown or cancellation.
- Read-result truncation now distinguishes a whole-line cut from
  `content_cut_midline`, giving the agent an actionable hint for minified files.
- Explicit find/replace actions flush a pending debounced search before using
  match offsets.
- Session-list cache entries are invalidated on save, rename, duplication and
  deletion, including workspace removal.
- Coalesced chat and swarm paints are cancelled on completion, error, abort and
  view changes, so the authoritative final render always wins and never writes
  into a conversation the user has since left.
- The Agents run filter and human-input fields keep their focus and caret while
  snapshots arrive, because the panel is no longer recreated per snapshot.
- Selecting or clearing an edge updates only the affected paths, and starting
  a marquee now clears the previous edge highlight instead of leaving it stale.
- A fresh incremental Markdown stream clears leftover content first, so a
  preview that switches between raw tool-call text and Markdown can never
  duplicate or strand blocks.
- Closed-tab history and recent files are per project; forced closes caused by
  deletion or a missing file are not remembered. Tab rebuilds restore the
  horizontal scroll position and then reveal the active tab.
- Outline rows keep working after edits: a changed text invalidates only that
  tab's cached symbols, and jumping from a rendered preview switches the tab to
  Code before moving the caret. Binary files and unknown languages show a clear
  empty state instead of stale rows.
- A transient read-only tool failure is retried once with its attempt count in
  the result; writes are never retried, so a timeout cannot duplicate an edit.
  Tool failures now carry a recovery hint, and unknown tool ids suggest the
  closest granted id instead of only listing the allow-list.
- A swarm dependency cycle cannot deadlock a run: unknown edges, self-edges and
  cycles are removed before work starts and reported as a warning.
- Asset paths are normalised to POSIX separators after `resolve()`, so the
  "view fragments are never served standalone" check also holds when Studio runs
  on Windows, where `Path.relative_to()` otherwise returns backslashes.
- Cancelling an IDE run now stops waiting for parallel read workers and for tool
  retries as soon as the cancel flag is set, instead of blocking on a slow read.
- `file.edit` refuses a non-UTF-8 file with an actionable error instead of
  decoding it with replacement characters and writing corrupted bytes back.
- A review no longer overwrites the reviewer's work summary, so the swarm card
  and synthesis keep the member's findings.
- A member cannot silently skip its own plan: finishing with open steps triggers
  one reflection turn, and a still-open plan is recorded in the run warnings.
- Coalesced live deltas are split into events of at most 4000 characters, so a
  large burst keeps every character; previously only the first slice was sent
  and the tail was lost. Live panels count the full stream, not the preview
  window.
- An empty model reply gets a corrective turn, and an empty `{"final": ""}` is
  repaired instead of silently ending the run with no summary.
- A swarm member that returns an empty final is asked once for its complete
  finding before the fallback observation is used.
- Events from a worker that arrive after an IDE run reached a terminal state are
  ignored, so the event log, counters and replays cannot grow past the run's
  `run_<status>` event.
- Agent runs now append their terminal event and flip the final status under one
  lock. A stream waiter can no longer observe `finished` before `run_<status>`
  exists, and `LiveRun.event()` ignores late worker events the same way the IDE
  run does.
- Swarm event delivery is serialized, so a worker callback cannot land after
  `swarm_end` and reopen a finished run's stream. The time budget restarts when
  `run()` begins, and a member finish arriving after cancellation or timeout is
  ignored instead of rewriting the result.
- Coalesced swarm member deltas are split into events of at most 4000 characters,
  so a large burst reaches the live card intact.
- A swarm member that returns an empty reply is asked for its findings instead
  of finishing with no output. Correction turns never append an empty assistant
  message, which strict providers reject, so one bad reply cannot fail the run.
- Swarm native tool schemas now match the member's actual grant (and review
  calls see read tools only), instead of offering every tool the swarm owns.
- A revision prompt includes the member's previous answer and its result handle,
  so feedback is applied to the work being revised rather than to an unseen
  answer.
- Repeated empty replies move to the tool-free wrap-up instead of finishing the
  member as successful with no finding; coordinator nudges are filtered out of
  the partial-result fallback so they are never presented as evidence.
- A JSON turn with no usable action now returns a corrective observation. A
  partial reply that hits the output limit is kept when its larger retry returns
  nothing, and a final truncation is recorded as a warning.
- Member ids that would shadow channel participants (`leader`, `all`, operator)
  are renamed, and explicit no-tool grants are no longer widened by task text.
- Absolute and escaping write scopes are rejected before a member starts; a
  plan that supplied only such scopes records a read-only warning. Malformed
  tool parameter metadata no longer breaks prompt construction.
- Review-assignment failures are isolated so one bad target does not cancel the
  reviewer's remaining assignments, and compacted history keeps the handles from
  earlier compactions.
- Swarm leaders now see the run's total time budget in the plan prompt and are
  told that pipeline stages run strictly in sequence and share that budget. For
  fan-out then verification they are directed to `map_reduce` with `depends_on`,
  so collectors run together and the verifier waits for both. A pipeline plan
  with no dependencies is flagged in the run notes. Members in a parallel plan
  now receive the full output of the teammates they depend on.
- A swarm now reserves the last part of its time budget for the finish: tool
  rounds stop at the work deadline (10% of `max_seconds`, at least 5 s and at
  most 90 s), members answer from observations they already collected, later
  dependency waves and peer review are skipped with a warning, and the leader
  still synthesises. If the reserve is also gone, the answer is assembled from
  the members' work and the run completes with `timed_out: true`; only a run
  where no agent produced output still fails with the time-budget error. This
  fixes a tool-looping member turning a partly successful swarm into a total
  failure.
- A worker abandoned at the work deadline can no longer reopen its member or
  rewrite the assembled result, and skipped members are finalised before
  synthesis instead of staying `running`.
- Swarm results, snapshots and `swarm_end` expose `timed_out`, and the swarm
  card shows a **Time limit** badge. A run that succeeded with one failed member
  reads **Done · N failed** instead of **Finished with failures**.

### Documentation and tests

- Added tests for gzip/ETag/304 static delivery, the immutable asset cache,
  WebAssembly decimation equivalence, compressed WASM delivery and the CSP's
  `wasm-unsafe-eval` grant.
- Added [`docs/web-acceleration.md`](docs/web-acceleration.md) covering the WASM
  kernel, WebGPU fallbacks, asset caching and the `chart.wasm` rebuild command.
- Updated `docs/ide.md` for parallel read batches and the new `file.read`
  continuation contract.
- Added regression tests for parallel read execution, ordered write/read
  batches, accurate read continuations and session-cache refresh.
- Added symbol-outline tests for Python, JavaScript arrow functions, Markdown
  fences, HTML ids, unknown languages and the outline/go-to-symbol wiring.
- Updated the AML and AMP specifications, `docs/agentic.md` and the agents
  whitepaper for guardrail nodes, swarm planning, dependency waves, reasoning
  effort and tool retry rules, and added schema/runtime tests for the new agent
  features.
- Added tests for relevance-ranked and deduplicated peer digests, review-target
  exclusion, pipeline prompt deduplication, native tools on a retried swarm
  turn, per-phase plan reflection, review summary preservation, flow-agent
  compaction, malformed-action repair, non-UTF-8 edit refusal and labelled
  truncated previews. Updated `docs/agentic.md` and `docs/ide.md` for the new
  context and repair behaviour.
- Added tests for coalesced AML model deltas and the run panel's live-block
  derivation, plus source and stylesheet checks for the Chat live turn row,
  live reasoning, event summaries and delta filtering. AMP is now v1.10 with
  the additive `assistant_delta`/`reasoning_delta` events documented in the
  specification and discovery metadata.
- Added regression tests for large-burst delta delivery without truncation,
  empty-reply and empty-final recovery in the agent loop and swarm, and late
  IDE events after a terminal run event. New tests also cover an empty member
  reply without an empty assistant message and the terminal-event invariant for
  concurrent waiters on an agent run.
- Added [`docs/low-vram-finetuning.md`](docs/low-vram-finetuning.md) with the
  QLoRA quick path, expected 6 GB/8 GB footprints, large-dataset caps, merge
  behaviour and troubleshooting.
- Added low-VRAM planner tests for 4-bit selection, explicit settings, batch
  shrinkage and 6 GB/8 GB reports; dataset tests for the compact token store,
  epoch coverage and streamed text/chat data; and trainer tests for the chunked
  loss equivalence and new job options.
- Added swarm regression tests for a fresh run budget, member-scoped native
  tools, burst delta delivery, reserved member ids, revision context, absolute
  write-scope rejection, retained compaction handles, empty-reply wrap-up,
  no-fake-findings fallback, malformed-action correction, truncation/partial
  retry handling, late-finish protection and the new-phase live-text reset.
- AMP now documents the reserved channel roles and the member-id rename rule.
- Added swarm regression tests for the bounded finish reserve, tool refusal past
  the work deadline, skipped peer review, synthesis-timeout fallback and a
  timed-out tool loop that still returns the productive member's work. Updated
  the AMP `swarm_end` payload and reliability notes and `docs/ide.md` for the
  work deadline and graceful timeout behaviour.
- Added Chat reply tests for the assembled report, headline digests and compact
  notices, and swarm-state tests for `timed_out`/`assembled` propagation.
- Added tests for the 30-minute/24-round research bounds, the larger finish
  reserve on long runs, and prerequisite output reaching a dependent member in a
  parallel plan.
- Added tests for conversation-workspace file previews (text, image, truncation,
  traversal and binary refusal), the new chat-file route, and workspace files
  becoming preview artifacts.
- Added tests that every skill reaches the coding prompt and swarm briefing, and
  that the manual skill Use button is gone.
