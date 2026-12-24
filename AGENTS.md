# Mariana engineering standard

The single reference for anyone — human or LLM agent — changing this repository.
Read it before writing code. `tests/test_standards.py` enforces the checkable
parts. If the code and this document disagree, report the mismatch and fix
whichever is wrong in the same change.

## 0. Working agreement for coding agents

You are changing a live working tree, not a clean sandbox. Work in this order:

1. **Orient.** Read this file, run `git --no-optional-locks status --short`, then
   read the owning source file, its mapped test and the nearest runbook. Search
   with `grep`/`find_path` before opening large files. Never read or modify
   `trained-model/`, `models/`, `datasets/`, `exports/`, `backups/` or
   `agent-workspace/`.
2. **Plan.** Name the smallest coherent change and the files it touches. Reuse
   the existing service, helper, component or protocol before adding a new one.
   If the task needs a new dependency, a public-spec change or a data migration,
   explain why before implementing.
3. **Preserve.** The tree may contain unrelated edits. Do not revert, reformat,
   stash, commit or "clean up" work you did not make. Do not rewrite a file just
   to change its style.
4. **Edit.** Fix the root cause at the owning layer. Update every call site and
   add the test that proves the behaviour. A bug fix without a regression test
   is incomplete.
5. **Validate.** Run the narrowest relevant test first, then the gate in §7.
   A browser view is not verified by a unit test; say exactly what you exercised.
6. **Hand off.** Use the template in §7. Never claim a command passed unless you
   ran it and saw it pass.

Ground rules: code and tests are the source of truth; this document explains
intent. Do not weaken, delete or skip an existing test to get green. Do not add
network access, a new package or a GPU requirement to a test. Do not commit
unless asked. If you must deviate from the standard, say why in the hand-off and
update the standard if the rule was wrong.

Use the repository virtualenv (`.venv/bin/python`) or activate it first. Do not
upgrade or pin dependencies to make a test pass.

## 1. Map

| Path | Owns | Must not |
| --- | --- | --- |
| `mariana/*.py` | Core DRV-LM: config, model, train, generate, latent, saint, axiom, cli, setup, and the torch-free release updater | import `studio` or `agents` at module level |
| `mariana/architecture.py` | Repository inventory and contract audit (pure stdlib, AST/filesystem only) | instantiate or import Studio/agents services |
| `mariana/browser_runtime.py` | Headless Chromium discovery and launch policy shared by Studio and agents | import `studio` or `agents` |
| `mariana/ncm/` | Next-Concept Modeling | import `studio` |
| `mariana/export/` | GGUF / ONNX / safetensors converters | import `studio` |
| `mariana/agents/` | AML language, flow runtime, swarm coordinator and IPC, abilities, store, scheduler | speak HTTP |
| `mariana/studio/` | Mariana Studio backend (see §3) | put logic in `api/` or `server.py` |
| `mariana/studio/web/` | Studio frontend: `index.html`, `views/`, `css/`, `js/` | load anything off-origin |
| `scripts/` | Standalone utilities runnable as `python scripts/<name>.py`; `architecture.py` prints the live map and runs the contract audit | be imported by the package |
| `packages/` | `mstudio` command shims, AppImage/Flatpak/macOS/Windows packaging recipes and per-user installers | be imported by the package |
| `tests/` | pytest suite, one file per source path (see §5) | touch the network or need a GPU |
| `docs/` | Design notes and runbooks, kebab-case `.md` | duplicate the README |
| `docs/whitepapers/` | One technical whitepaper per technique plus its index | replace the runbooks |

Runtime data is git-ignored: `trained-model/` (checkpoints, prepared corpora),
`models/` (downloaded and fine-tuned third-party models), `datasets/` (fine-tuning
datasets downloaded from hubs), `exports/`, `backups/`,
`agent-workspace/` (agents, runs, endpoints, settings). The repository
ships without checkpoints, corpora, or model weights; these directories are
created on demand and their generated contents can be deleted at any time.

### Task router

| If you are changing… | Start here | First tests |
| --- | --- | --- |
| Architecture, a new capability, or a cross-layer change | `docs/architecture.md`, `mariana/architecture.py`; run `python scripts/architecture.py` | `test_architecture`, `test_standards` |
| Core model, training, generation, latent/SAINT, AXIOM | `mariana/model.py`, `train.py`, `generate.py`, `config.py`, `saint.py`, `latent.py`, `axiom.py` | `test_model`, `test_train`, `test_generate`, `test_latent`, `test_saint`, `test_axiom` |
| Loop transformer / CF-LoopT | `mariana/cf_loopt.py`, `model.py`, `train.py` | `test_cf_loopt`, `test_model`, `test_train` |
| NCM or export | `mariana/ncm/`, `mariana/export/` | `test_ncm`, `test_export` |
| CLI, bootstrap, setup | `mariana.py`, `mariana/cli.py`, `mariana/bootstrap.py`, `mariana/setup.py` | `test_bootstrap`, `test_setup`; add `test_cli.py` for testable CLI logic |
| Packaging and the `mstudio` command | `mariana/mstudio.py`, `mariana/packaging.py`, `packages/build.py`, `packages/install.py` | `test_mstudio`, `test_packaging` |
| Studio transport and API | `mariana/studio/http.py`, `server.py`, `api/<resource>.py`, `api/__init__.py` | `test_studio_http`, `test_studio_server`, `test_studio_api_*` |
| Studio services | `mariana/studio/training.py`, `jobs.py`, `corpus.py`, `ide.py`, `deploy.py`, `updates.py`, `telemetry.py`, `skills.py`, `auth.py`, `terminal.py`, `browser.py`, `team.py`, `mcp.py`, `acp.py`, `workbench.py` | the same-named `test_studio_*` |
| Workbench, terminal, browser or assistant | `mariana/studio/terminal.py`, `browser.py`, `workbench.py`, `api/terminal.py`, `api/workbench.py`, `web/js/workbench.js` | `test_studio_terminal`, `test_studio_browser`, `test_studio_workbench`, `test_studio_api_terminal`, `test_studio_api_workbench`, `test_studio_assets` |
| MCP or ACP | `mariana/studio/mcp.py`, `acp.py`, `api/mcp.py`, `api/acp.py`, `scripts/acp_server.py` | `test_studio_mcp`, `test_studio_acp`, `test_studio_api_mcp`, `test_studio_api_acp` |
| Team rooms and calls | `mariana/studio/team.py`, `api/team.py`, `web/js/team-panel.js` | `test_studio_team`, `test_studio_api_team`, `test_studio_assets` |
| Access control and unified settings | `mariana/studio/auth.py`, `settings.py`, `api/auth.py`, `api/system.py`, `web/js/auth.js`, `web/js/views/settings.js` | `test_studio_auth`, `test_studio_api_auth`, `test_studio_settings`, `test_studio_assets` |
| Models and fine-tuning | `mariana/studio/models/`, `mariana/studio/finetune/` | `test_studio_models_*`, `test_studio_finetune_*` |
| Agents, AML/AMP, abilities | `mariana/agents/aml.py`, `runtime.py`, `tools.py`, `schema.py`, `store.py`, `specs/` | `test_agents`, `test_agents_schema`, `test_agents_tools`, `test_agents_toolcalls` |
| Swarm and mission ledger | `mariana/agents/swarm.py`, `mariana/agents/mission.py` | `test_agents_swarm`, `test_agents_mission` (including the long-run scenario) |

| Skills marketplace | `mariana/studio/skills.py`, `api/skills.py`, `web/js/views/skills.js` | `test_studio_skills`, `test_studio_api_skills` |
| IDE | `mariana/studio/ide.py`, `web/js/views/ide.js`, `web/js/editor.js`, `web/js/highlight.js`, `web/js/agent-output.js` | `test_studio_ide`, `test_studio_api_ide`, `test_studio_assets` |
| Frontend shell and shared modules | `web/index.html`, `web/views/*.html`, `web/js/*.js`, `web/css/*.css` | `test_studio_assets` plus the view/API test |
| Docs and release metadata | `docs/`, `AGENTS.md`, `CHANGELOG.md`, `VERSION.txt`, `CITATION.cff`, `README.md` | `test_standards`, `test_update` |

Test names above are short forms of `tests/<name>.py`. Use the task router as a
starting point, not a substitute for reading the code.

## 2. Naming

| Thing | Rule | Example |
| --- | --- | --- |
| Python module / package | `snake_case` noun, no layer prefixes | `corpus.py`, not `gui_corpus.py` |
| Class / exception | `PascalCase`; exceptions end in `Error` | `ModelGateway`, `ModelError` |
| Function / variable | `snake_case`; functions start with a verb | `inspect_folder` |
| Module-private helper | leading underscore | `_sandbox_path` |
| Constant | `UPPER_SNAKE_CASE` at module top | `MAX_HTTP_BYTES` |
| Test file | `tests/test_<source path with _>.py` | `mariana/studio/corpus.py` → `tests/test_studio_corpus.py` |
| Test function | `test_<behaviour in words>` | `test_private_urls_are_blocked` |
| CLI flag | `--kebab-case` | `--freeze-layers` |
| HTTP route | `/api/<resource>[/{id}[/<action>]]`, plural nouns | `/api/agents/{id}/runs` |
| JSON key (requests, responses, files) | `snake_case` | `"max_tokens"` |
| Web asset | `kebab-case` | `training-viz.js` |
| JavaScript | `camelCase` functions, `PascalCase` classes, one `Studio.<name>` namespace per file | `Studio.swarm` |
| CSS class / custom property | `kebab-case`; state as a second class | `.model-item.active`, `--accent-soft` |
| DOM id | `<view>-<thing>` | `ide-send` |
| Docs | `kebab-case.md` | `docs/fast-training.md` |
| Whitepaper | `kebab-case.md` in `docs/whitepapers/` | `docs/whitepapers/sprint-drv.md` |

Use the vocabulary already in the code: *checkpoint* (a Mariana `.pt`), *model*
(any catalog entry), *endpoint* (a remote model), *job* (background work),
*run* (one agent execution), *ability* (an agent tool), *workspace* (the view of
the UI, or `agent-workspace/` on disk).

## 3. Backend (`mariana/studio/`)

**Layers — dependencies point downward only.**

1. `server.py`, `http.py` — transport: sockets, static files, security headers, routing.
2. `api/<resource>.py` — handlers: read the request, call one service, return a dict.
3. Services — `training.py`, `jobs.py`, `corpus.py`, `models/`, `finetune/`,
   `ide.py`, `deploy.py`, `dependencies.py`, `updates.py`, `telemetry.py`, `auth.py`,
   `terminal.py`, `browser.py`, `team.py`, `mcp.py`, `acp.py`, `workbench.py`, and
   `mariana.agents`. Plain Python, no HTTP types, unit-testable.

**Add an endpoint**

```python
# mariana/studio/api/widgets.py
from ..errors import NotFoundError
from ..http import Router

router = Router()

@router.get("/api/widgets/{id}")
def read_widget(app, request):
    """Return one widget by id."""
    widget = app.widgets.get(request.params["id"])      # service call
    if widget is None:
        raise NotFoundError("Widget not found; refresh the list")
    return {"widget": widget}                            # dict -> 200 JSON
```

Add the module name to `API_MODULE_ORDER` in `api/__init__.py` (the single
source of truth for imports and route order), then add a test in
`tests/test_studio_api_widgets.py`. Every handler has a docstring and a
`(app, request)` signature; the architecture audit enforces it.

**Add a service**

Construct the service once in `Studio.__init__` through
`self._service("widgets", WidgetService(...))`. Registration owns the attribute
and the reverse-order shutdown; never assign a service directly or add it to a
second close list. Use `close_first=True` only for the monitor and
`close_last=True` only for the model gateway. `python scripts/architecture.py`
fails when a top-level `*Service`, `*Manager`, `*Store`, `*Registry` or
`*Monitor` class is not registered.

**Rules**

- **Errors.** Raise `StudioError` subclasses from `studio/errors.py` (`BadRequestError` 400,
  `NotFoundError` 404, `ConflictError` 409). Services may raise `ValueError`; the server
  maps it to 400. Every message says what is wrong *and* what to do next. The wire shape is
  always `{"error": "<message>", "code": "<snake_case>"}`. Never leak a traceback.
- **Validation.** Validate at the boundary with `studio.validation.number()` and explicit
  allow-lists. Reject unknown enum values; never pass request text to a shell.
- **Long work is a job.** A request returns in well under a second. GPU work runs in a
  subprocess, I/O in a daemon thread, both reported through `jobs.JobRegistry`. Trainers
  log `step <n>/<total> | total <loss> | <key> <value> | …` so every progress view works.
- **Optional dependencies.** Import them inside the function that needs them. A missing
  backend yields a catalog entry with `"available": false` and a `"reason"` containing the
  exact `pip install …` line — never an import error at startup. Tests use
  `pytest.importorskip`.
- **Memory safety.** Allocation-heavy entry points use `mariana.memory`
  (`snapshot`, `check`, `estimate_training_bytes`, `is_oom_error`) before a large
  load or training step. An OOM becomes an actionable `MemoryPressureError` or
  `ModelError` with the original detail; `MARIANA_ALLOW_LOW_MEMORY=1` is the only
  override. Never let a routine test or server process allocate unbounded GPU
  memory.
- **Filesystem.** Write only under the runtime directories in §1. Resolve, then check
  `relative_to()` before touching a user-supplied path. Write atomically (temp file +
  `replace`). Never overwrite a base model; back up before replacing a checkpoint.
- **Concurrency.** One lock per manager, held only around state changes — no network or
  disk I/O under it. Threads are daemons with names. Anything that starts a thread or a
  process has `close()`, and services are registered with `self._service(...)` so
  `Studio.close()` reaches them automatically.
- **Security.** Bind to loopback. The server rejects foreign `Host`/`Origin` headers and
  non-JSON writes. Secrets are write-only: return `has_api_key`, never the key. Agent file
  access stays in `agent-workspace/files`; private-network HTTP and the shell are opt-in.
- **Dependencies.** Only `dependencies.py` may run `pip`; it installs the fixed files in
  the repository root with `sys.executable -m pip`, one job at a time, and never accepts
  package names or commands from a request. The browser can hide the installer but the
  job continues; make automatic installation opt-outable through
  `auto_install_dependencies`.
- **Streaming.** Server-sent events: `data: <json>\n\n`, each object has a `type`.
- **Compatibility.** `AML`/`AMP` are public specs: changes are additive, bump the minor
  version, and update `mariana/agents/specs/*.md` in the same change.
- **Style.** `from __future__ import annotations`, type hints on public functions, a module
  docstring stating the module's single responsibility, standard library first. Comments
  explain *why*. No new required dependency without discussion; the web stack is stdlib only.

## 4. Frontend (`mariana/studio/web/`)

- No build step, no CDN, no framework. The page ships with a strict
  `Content-Security-Policy`: **no inline `<script>`, no `style=""`, no `on*=""` attributes.**
- One file per view in `js/views/`, with a matching `views/<name>.html` section
  `id="<name>-view"`, navigation entry, `index.html` include and script tag, and
  one `Studio.views.register(name, {...})` call where the name matches the file
  stem. `Studio.views.register` rejects duplicate names and definitions without
  a title; `python scripts/architecture.py` verifies the static wiring.
  Shared behaviour lives in focused modules: `js/dom.js` (elements and selectors),
  `js/events.js` (event bus and shortcuts), `js/format.js`, `js/storage.js`,
  `js/util.js`, `js/feedback.js` (toasts, dialogs, busy actions), `js/api.js`
  (`Studio.api`, streams and feeds), `js/catalog.js` (`Studio.models`),
  `js/router.js` (`Studio.views`), `js/ui.js` (primitives), `js/overlay.js`
  (floating panels, menus, modals, path picker), `js/components.js` (composed
  cards, result cards, list rows, section headings), `js/form.js` (declarative
  form fields and value collection), `js/highlight.js` (the stateful, line-based
  syntax tokenizer), `js/agent-output.js` (tool output classification),
  `js/editor.js` (the code editor used by the IDE),
  `js/split.js` (resizable, collapsible and auto-stacking panes),
  `js/tokens.js` (the context meter's client estimate), `js/voice.js`
  (dictation, transcription jobs and narration) and `js/dependencies.js` (the
  startup requirement installer). Do not re-implement them per view. Use
  `Studio.components` for cards and rows, `Studio.ui.render()` to clear and fill
  a container, and `Studio.form.field()` for settings instead of assembling
  inputs by hand.
- Build DOM with `Studio.h()` / `textContent`. `innerHTML` is allowed only for output of
  `Studio.markdown.render()`, which escapes first.
- Colours, spacing, radii and type sizes come from `css/tokens.css`. No raw hex values in
  component or view CSS. Body text is never below 12px.
- Canvas backing stores go through `Studio.canvasScale(width, height, dpr)`: it
  caps the device-pixel ratio at 2 and the surface at 8,000,000 pixels while
  keeping the CSS size. Never assign `devicePixelRatio` to `canvas.width`
  directly.
- Every control is reachable by keyboard, has a visible focus ring and an accessible name.
  Destructive actions go through `Studio.confirm()`; never `window.confirm`.
- Every id passed to `$()` exists exactly once in the assembled page (test-enforced).
- Add a new view's HTML include and `<script>` to `index.html` in dependency
  order; the asset test checks module order, CSP safety, unique ids and asset
  existence, and the architecture audit checks every local JS/CSS/view file is
  assembled exactly once.

## 5. Tests

- pytest only: `python -m pytest`. No `sys.path` edits, no `__main__` runners.
- The default suite is **CPU-only**: `tests/conftest.py` hides CUDA unless
  `MARIANA_TEST_CUDA=1`. A test must never require a GPU, and a routine run must
  not initialize a display/compute driver.
- One test file per source path (§2). Shared fixtures live in `tests/conftest.py`;
  reusable non-fixture helpers live in `tests/helpers.py`.
- Use `tmp_path`. Mock remote services with a server on `127.0.0.1:0`. Use `device="cpu"`
  and tiny configs; a test should finish in seconds. Poll with `wait_for`, never bare `sleep`.
- Tests that write under the repository use a unique name and clean up in `finally`.
- A bug fix lands with the regression test that would have caught it.
- Test the real code path, not a mock of the thing under test. Mock only the boundary
  (provider, clock, filesystem root, subprocess).
- Prefer one behaviour per test and `pytest.raises(..., match="...")` for errors.
- For frontend helpers, use the existing Node/`vm` harness in `tests/test_studio_assets.py`;
  run `node --check` on changed JavaScript as a syntax smoke test.
- `tests/test_architecture.py` is the executable architecture contract. It must
  pass without weakening; add a contract check there when a new layer or registry
  is introduced.

## 6. Change recipes

**Bug fix**

1. Read the owning module and its mapped test. Reproduce the failure with a new test.
2. Fix the root cause at the owning layer; keep messages actionable.
3. Run the mapped test, then the full gate. Update docs/changelog only if the
   behaviour is user-visible.

**Backend endpoint or service**

1. Handler: validate input, call one service, return a `snake_case` dict, raise a
   `StudioError` on failure, and include a docstring.
2. Add the module name to `API_MODULE_ORDER` in `api/__init__.py`; keep HTTP types
   out of services.
3. Construct a new service through `self._service(name, service)` in `Studio`.
4. Test success plus validation, not-found and conflict paths. Long work goes
   through `JobRegistry`, never a blocking request.
5. Run `python scripts/architecture.py` and the mapped service/API tests.

**Agent ability / tool**

1. Add the metadata entry to `ABILITY_TYPES` in `mariana/agents/aml.py` and the
   matching method to `_AbilityRunner` in `mariana/agents/tools.py` (the audit
   requires a one-to-one match). Update permissions and, if exposed in the IDE,
   `MODE_INFO` / `_IDE_TOOL_INFO` and any AML/AMP surface changes.
2. Enforce the workspace sandbox, write scopes and limits at the executor; never
   interpolate request text into a shell.
3. Add `tests/test_agents_tools.py` / `test_agents_schema.py` coverage. Dangerous
   abilities stay opt-in and documented.

**Swarm / mission ledger**

1. `swarm.py` owns orchestration; `mission.py` owns the bounded graph, traces,
   todos and timeline. Neither may import `studio`.
2. Route every ledger write through the bounded API; preserve first-wins
   evidence, one live result node per member and explicit blockers.
3. A failed member or phase must close its intent and owned steps.
4. Update `docs/whitepapers/swarm-mission.md` and `docs/agentic.md`; run
   `test_agents_swarm.py`, `test_agents_mission.py` and the IDE swarm tests.

**Frontend view or component**

1. Add `js/views/<name>.js` and `web/views/<name>.html`; add the include, nav
   entry and script tag in `index.html`; register the view with the same name
   and `title`. `python scripts/architecture.py` verifies every asset is
   assembled exactly once and every name matches.
2. Reuse `Studio.ui`, `Studio.components`, `Studio.form`, `Studio.overlay` and
   the CSS tokens. Keep every id unique and every control keyboard reachable.
3. Test with `test_studio_assets.py` plus the API/service test; run
   `node --check` and exercise the view in a browser if possible.

**Training, model or technique**

1. Keep CPU/tiny-config tests in the mapped `test_*.py`; use `tmp_path` and
   avoid real datasets or GPUs.
2. Preserve checkpoint compatibility or document the migration; never overwrite
   a base model.
3. Update the technique's whitepaper and runbook, with measurements conditional
   on the hardware and protocol that produced them.

**Docs or release**

1. Docs are kebab-case. Update the nearest index (`docs/README.md`,
   `docs/whitepapers/README.md`, root `README.md`) in the same change.
2. The release procedure is in §8.
3. Run `test_standards` and `test_update` after metadata changes.

## 7. Validation and hand-off

Run the narrowest check that can fail, then widen:

| Scope | Command |
| --- | --- |
| One source path | `python -m pytest tests/test_<mapped>.py -q` |
| One behaviour | `python -m pytest tests/test_<mapped>.py -q -k "<name>"` |
| Studio API / assets / standards | `python -m pytest tests/test_studio_api_*.py tests/test_studio_assets.py tests/test_standards.py -q` |
| Architecture contract | `python scripts/architecture.py` and `python -m pytest tests/test_architecture.py -q` |
| JavaScript syntax | `node --check mariana/studio/web/js/<file>.js` |
| Whole project | `python -m pytest -q` |
| Lint | `python -m pyflakes mariana tests` |
| Live Studio | `python mariana.py studio --no-browser` |

**Definition of done**

```bash
python scripts/architecture.py          # architecture inventory + audit clean
python -m pytest -q                     # everything green
python -m pyflakes mariana tests        # no unused imports or undefined names
python mariana.py studio --no-browser   # starts; exercise the changed view by hand
```

Then update `README.md` / `docs/` if behaviour changed, keep generated files out
of git, and describe what was verified — and what was not.

**Hand-off template**

```
Changed: <the behaviour and the files>
Verified: <commands run and their actual result>
Not verified: <manual/browser/GPU paths you did not exercise>
Risks / follow-ups: <compatibility, migration, known gaps>
```

A view is not "verified" because its unit tests pass. Say "not exercised in a
browser" when that is true. If the full suite was not run, say so and why.

## 8. Release checklist

1. `CHANGELOG.md`: replace `## Unreleased` with `## vX.Y.Z — YYYY-MM-DD`; keep
   every entry, grouped by Fixes, Security, Studio, Agents and IDE.
2. Set the same version in `VERSION.txt` and `mariana/__init__.py`; `test_update`
   requires them to match.
3. Update `CITATION.cff` version, `date-released`, abstract and keywords.
4. Update the `README.md` version badge.
5. Update the project citation and current-release text in
   `docs/whitepapers/README.md`.
6. For a new or revised paper, update its header and BibTeX version. Leave the
   header of an untouched paper at the release it was last revised for.
7. Add new docs and whitepapers to `README.md`, `docs/README.md` and the
   whitepaper index.
8. Run `python -m pytest tests/test_update.py tests/test_standards.py -q`, then
   the full gate. Do not tag or commit unless asked.

## 9. Hard stops and sharp edges

- **Never touch runtime data.** `trained-model/`, `models/`, `datasets/`,
  `exports/`, `backups/` and `agent-workspace/` are user data, not source.
- **Never rewrite unrelated work.** Check `git status`; preserve existing edits
  and untracked files that are not yours. If an unrelated test already fails,
  report it; do not "fix" it as part of this change unless asked.
- **Never weaken a test.** No deleting assertions, `skip`, `xfail` or loosening a
  match to get green. Add the missing regression test instead.
- **No network, GPU or real model in tests.** Use `127.0.0.1:0`, `tmp_path`,
  `device="cpu"`, `pytest.importorskip` and small fixtures.
- **No `sys.path` hacks or `__main__` test runners.** One test file per source.
- **No secrets in code, logs, responses or tests.** Return `has_api_key`, never
  the key; never echo a traceback or request body in an error.
- **No shell from request text.** Validate and use the ability/executor boundary.
- **Keep core torch-free.** `mariana/*.py` must not import `studio` or `agents`;
  `tests/test_standards.py` checks the core subset.
- **Keep AML/AMP additive.** Bump the minor version and update the canonical
  specs with the code.
- **Keep the frontend offline.** No CDN, no inline script/style/handlers, no raw
  hex outside `tokens.css`, no `innerHTML` except escaped Markdown output.
- **Keep tests fast.** The suite must stay CPU-only and finish in seconds per
  test; use the long-run swarm test as the model for a realistic, bounded test.
- **Commit only when asked.** A clean hand-off is a diff and a validation record,
  not a commit or a branch.
