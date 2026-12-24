# IDE: agentic coding in Studio

The **IDE** workspace is a project folder plus a coding agent. It reuses the
model catalog, chat gateway and sandboxed abilities that power the rest of
Studio, and adds a multi-project explorer, a versioned editor, unified diffs, a
plan and one-click session revert.

The design goal is a safe autonomous loop: the agent can read, edit, search and
verify a project, every file-tool change is snapshotted first and every tool is
constrained to one workspace folder. Several projects can stay loaded, each with
its own tabs, conversations and live agent run.

---

## Opening a workspace

The toolbar offers three ways to start:

- **New project** (the plus button beside the project picker) creates an empty
  project folder (`agent-workspace/ide/workspaces/<id>/`). New workspaces
  include a tiny Python sample with a passing test.
- **Open folder** (the folder button) opens an existing project **where it
  lives**. The agent reads and edits the original files; nothing is copied into
  `agent-workspace`. The folder is registered in
  `agent-workspace/ide/workspaces.json`, along with its IDE context rules, so no
  `.mariana-ide.json` is written into your project.
- **More → Remote servers and folders…** opens a remote folder (SSH, SFTP, SCP,
  FTP or FTPS) as a managed workspace backed by a local mirror. Saves push back
  in the background and Pull/Push/Sync move changes with conflict detection; see
  [`remote.md`](remote.md).
- **Open project → Manage recent projects… → Import a copy…** copies a folder
  into a managed workspace. The original folder is never modified. Dependency
  and runtime folders are skipped (`.git`, `node_modules`, virtualenvs,
  `trained-model/`, `models/`, `datasets/`, `exports/`, `backups/`,
  `agent-workspace/`). The copy is limited to 3000 files and 64 MB. A folder
  inside `agent-workspace/` is refused, because it holds chats, sessions,
  endpoints and settings that the agent must not read.

Removing an in-place project from **Manage recent projects…** only unregisters
it and removes its IDE conversations, runs and snapshots; the folder and its
files stay on disk. A managed copy can be deleted from the same manager; only
the copy inside `agent-workspace` is removed, never the project it came from.
If Studio's own `agent-workspace` is nested inside an opened project, the IDE
hides it and the agent cannot read or write it.

The toolbar keeps only the everyday project and editor controls: the project
picker, **New project**, **Open folder**, quick open, the two panel toggles,
**Save** and **More**. The agent panel follows an editor agent-panel layout: a
compact header holds the conversation title and thread/panel actions; under the
title sit a green plan-step pill, a run-duration pill and a clipboard button that
opens the full plan popover on demand. The composer is a single rounded input
card with one slim header row (active file and icon-only **Ask/Edit/Auto** switch
on the left; the icon model picker, agent-options popover and compact context
meter on the right), a clean task textarea and one bottom toolbar of icon
actions with mic, stop and Send. Reasoning effort, fast mode and autonomous mode
live in the agent-options popover next to the model picker. New tabs start in
**Auto** mode with reasoning effort set to **Max**, **Fast mode** on and
**Autonomous mode** on; saved per-tab and per-workspace choices still win.
Refresh, layout, providers,
**Check project**, **Revert session edits**, **Close project**, focus mode and
the shortcut reference live under the **More** menu; every one of them is also
in the command palette.

Workspace paths are always resolved and checked against the workspace root.
Absolute paths are accepted only when they resolve inside it; symlinks and
`..` escapes are rejected, as is the workspace manifest. The live watcher reads
only file metadata (mtime, size and ctime); it never opens file contents and
skips ignored folders and Studio's private `agent-workspace`.

The editor opens UTF-8 files up to 2 MB and keeps the file's line endings when
saving. Saves send the SHA-256 version that was read with the file; if the file
changed on disk, the API answers `409` and the view offers **Reload from disk**
instead of silently overwriting.

Files are read in line ranges. The editor first asks for 4,000 lines; when the
answer says `truncated`, the tab opens read-only with a **Load full file**
action, so a generated or minified file cannot freeze the browser on click. Tab
switches reuse a cached editor instance; only the visible lines are highlighted
and numbered.

### Several projects and agent tabs at once

The toolbar opens projects; each becomes a project tab. The project tab row
appears once a second project is open, so a single project does not spend a row
repeating the picker. Every project keeps its own open files, active file,
expanded folders, editor scroll positions, conversations and live runs. Switching
projects never stops a run: the agent panel, project tab and session list show
which project is still working, and a finished background run reports its result.

The agent panel has its own tab strip. Each agent tab is bound to one project
and keeps its own conversation, draft, queue, review pane, plan, model settings
and live run. Tabs assigned to the same project share that project's explorer,
editor tabs, terminal and open files while keeping separate conversations, so
several parts of one project can be worked on at once; tabs assigned to different
projects run independently. The **+** button opens a new agent tab for the active
project, and a running dot appears on every tab whose run is active.

Assign a project to an agent tab with the folder button in the agent tab bar, the
agent tab's context menu, or by dragging a project tab onto an agent tab. A
project tab's context menu also offers **New agent tab for this project** and
**Assign active agent tab to this project**. Moving an agent tab that holds a
conversation, draft, queued message or attachment asks first, because those
belong to its workspace; moving an empty tab or a tab to a project without a
conversation is immediate. Studio keeps up to 16 agent tabs open, and moving the
last tab out of a project creates a fresh tab for that project so it stays open.
Clicking a project tab activates the last agent tab assigned to it; a count badge
shows projects with more than one agent tab. Closing the last agent tab for a
project closes that project tab, while closing a project tab closes every agent
tab assigned to it. Closing or moving a tab releases its wake lock and composer
overlays, deleting a conversation clears it from every tab showing it, and
auto-generated or renamed conversation titles update every open tab. Work done
by a background agent tab (file edits, tree changes, terminal output, new
sessions, diagnostics) refreshes the visible sibling tab's shared workspace UI.
Agent tabs and their assigned conversations are restored with the open projects
on reload; running tabs resume their event streams after leaving and returning
to the IDE view, and a saved conversation that no longer exists clears its tab's
stale session id.

Each session still runs at most one turn at a time. Different conversations in
the same workspace may run concurrently from separate agent tabs; file writes
remain snapshotted per session, and concurrent edits to the same file from two
tabs follow last-writer-wins semantics, so split concurrent work across files
when possible.

### Live updates and following the agent

While the IDE view is open and the Studio window is visible, Studio polls the
active project every two seconds through
`GET /api/ide/workspaces/{id}/changes?since=<revision>`. The server keeps
a bounded mtime snapshot (20,000 paths, ignored and private folders skipped) and
returns `created`, `changed` and `deleted` paths, including empty folders. A
clean open tab reloads; a dirty tab is marked stale and keeps your buffer; a
deleted file or folder closes its clean tabs and keeps a dirty buffer with a
stale notice. A reset — the first poll, a page reload, or a cursor that fell
behind — re-reads the tree and every clean open tab.

When another editor, `git` or a build tool changes a file, only the tree and
the affected open tabs update. The editor does not move on its own.

The crosshair button in the agent panel enables **Follow agent edits**. While it
is on, the editor follows the agent's location: every `file_changed` event opens
that file at the first changed line, and completed `file.read` and
`go_to_definition` calls open the file at the line the agent read or navigated
to. Following also auto-reveals the active file in the explorer (expanding its
folders and scrolling it into view) when you switch tabs, does not steal focus
from the task box, does not follow a dirty buffer (your unsaved text wins) and
does not open a deleted file. The preference is remembered per browser. The same
command is in the palette as **Toggle follow agent edits**.

The **Open project** menu lists the workspaces on disk. **Manage recent
projects…** opens a manager that shows the projects open in this session and any
entries hidden from the menu; a collapsed **All projects on disk** section keeps
the full list. From here an entry can be shown or hidden again, the list can be
refreshed, and **Clean session** can be chosen. Cleaning removes every project
from the recent list together with its open tabs, unsaved drafts, pinned context
and per-project preferences; files, conversations and run history stay on disk.

The explorer is lazy. Opening a project lists one level, and expanding a folder
requests one level for that folder. Rows are virtualised, so a folder with
thousands of entries costs the same as a small one. **Unload folder** discards a
folder's cached children without hiding it from the agent. Files touched by the
open conversation are tinted like an editor's source-control view: green for
created files, accent for modified files, red for deleted files, and changed
folders share the accent until the change is reverted. The colours come from
the conversation's change record, so they stay correct even when the workspace
watcher suppresses the agent's own writes; the active row keeps its selection
colour.

Drag a file or folder onto a folder to move it (with the same move API as
**Rename**), and click the refresh button or press **F5** to reload the tree
without leaving the view. Dropping a folder into itself or one of its children is
refused.

Files and folders support multi-selection. **Ctrl/Cmd+click** toggles one row,
**Shift+click** selects a range, **Ctrl/Cmd+A** selects every visible row,
**Space** toggles the focused row and **Escape** clears the selection. Selecting
more than one row opens a compact selection bar with **Open**, **Copy**, **Pin**
and **Delete**; the right-click menu adds **Hide/Show** and applies the same
actions to the whole selection, and folders cover their contents so a folder
plus one of its children is handled once. The project context menu can select every changed file, expand the folders
that contain changes, or collapse every folder. Bulk deletes ask once, close
affected tabs, and leave failed paths selected with the error.

### Files without the mouse

Right-click a file or folder for open, new file/folder, rename, delete, copy
path, download, pin to context, hide from the agent, open the folder in the
terminal and close-tab actions. **Enter** opens the focused file or toggles the
focused folder, **F2** renames it and **Delete**/**Backspace** deletes it after
confirmation. **F5** refreshes the explorer.
`Ctrl+P` opens a file picker that starts with recent files, follows the arrow
keys and marks files that are already open or edited. `Ctrl+S` saves; `Ctrl+W`
closes a tab; `Ctrl+Shift+T` reopens the last closed tab; `Ctrl+PageUp` and
`Ctrl+PageDown` cycle tabs; `Ctrl+Shift+F` jumps to project search; and
`Ctrl+Shift+P` (or `Ctrl+K`) opens the command palette with every IDE action.
`Ctrl+Alt+Z` toggles focus mode: the global Studio sidebar and top bar hide so
the IDE fills the whole browser viewport, while the explorer, editor and agent
panels stay visible and interactive. The toolbar focus button, **More → View**,
the layout menu and the command palette show the same On/Off state, and the
preference is remembered across reloads. The pane buttons keep working in focus
mode: `Ctrl+B` and `Ctrl+Shift+B` toggle their panels without leaving focus mode. `Enter` sends a task, `Shift+Enter` adds a line, `Ctrl+Enter`
sends while enabling **Follow agent edits** (reads and edits), and `Ctrl+Shift+Enter` interrupts
the active run and sends the task immediately. `Shift+Alt+Escape` expands or
minimises the message editor. Typing `/compact` in the task box consolidates
older turns without sending a message. Typing `@` in the task
box searches files and inserts the chosen path as pinned context. The explorer is
keyboard-navigable:
Up/Down moves between rows, Right expands or enters a folder, Left collapses or
moves to the parent, and Home/End jump to the ends. `Ctrl+Shift+E` focuses the
file filter.

The tab strip keeps its horizontal position across saves, scrolls the active tab
into view, and scrolls sideways with the wheel. The menu button on the view bar
lists every open file with its active/edited state and offers reopen, save-all
and close actions.

### Editor

The editor highlights syntax for Python, JavaScript/TypeScript, JSON, HTML/XML,
CSS/SCSS, Markdown, YAML, TOML, INI, shell, SQL, C/C++/C#/Java/Kotlin/Swift,
Go, Rust, Ruby, PHP, Lua, R, Julia, Haskell, Elixir, Erlang, Clojure,
Dockerfile, Makefile, diff, KML, GPX, GeoJSON, Mermaid and more. The language
follows the file extension
and can be changed from the language button in the status bar for the open tab;
the indentation button offers two, four or eight spaces or tabs. A file's own
indentation is detected until you choose a preference, **Detect from file**
applies it again later, and the indentation preference is remembered across
files.

Only the visible lines are highlighted. Lexer state is checkpointed every 64
lines, so scrolling a large file does not re-scan it from the top and editing a
line only invalidates the state below that line. Multiline comments, template
literals, triple-quoted strings, Markdown fences and `<script>`/`<style>` blocks
keep their state across lines. Markdown highlighting covers fences opened with
backticks or tildes (including longer closers), setext and ATX headings,
blockquotes, task-list checkboxes, table alignment rows, reference links,
images, bare URLs and multi-line HTML comments.

The file bar above the editor switches between **Code**, **Rendered** and
**Hex** when the file supports more than one view. Markdown renders in place
(Mermaid fences become flowcharts/graphs, sequence, class, state, entity
relationship, gantt, journey, mindmap, timeline, gitGraph, quadrant and XY
charts), `.mmd`/`.mermaid` files render directly, images and SVG show their
pixels, CSV/TSV files become a table, and common documents open in a structured
viewer: **PDF**, **DOCX**, **XLSX**, **PPTX**, **ODT**, **ODS**, **ODP**, **RTF**
and **EPUB**. Pages, slides and sheets keep their headings, lists, tables,
embedded images and speaker notes; the outline button jumps between headings
and pages. Parsing runs locally in Python's standard library with bounded size,
entry and page limits; nothing is extracted to disk and no macro or script runs.
Legacy binary Office files (`.doc`, `.xls`, `.ppt`) show an actionable message
to re-save as a modern format. Binary files otherwise stay read-only and open in
Hex by default: offsets, bytes and ASCII, plus the file's MIME type, size,
modified time and image dimensions. The metadata button on the same bar lists
the complete details; code edits remain a click away on the Code tab.

Documents and diagrams edit by marking an area and describing the change. In a
document viewer, select text inside a paragraph, click a heading or paragraph
block, or drag across table/spreadsheet cells; in a Mermaid diagram, click a
node, edge, relationship or diagram element (or the blank canvas for the whole
diagram). The edit bar below the viewer shows the marked area and takes a natural
language request. `POST /api/documents/edit` validates the selection against the
parsed document, streams the model's replacement as server-sent `start`,
`delta` and `done` events, and the viewer updates the marked text or re-renders
the diagram live while the reply streams. Nothing is written until **Accept**;
**Discard** restores the original and **Stop** cancels the stream. On accept the
IDE saves with optimistic version checking (`PUT
/api/ide/workspaces/{id}/document` for office/PDF files, the existing file route
for `.mmd` text), so an external edit conflicts instead of being overwritten.
DOCX, ODT, XLSX, ODS, PPTX, ODP, RTF and PDF text edits rewrite their owning
format; PDF edits use a bounded text overlay that also keeps the preview
consistent on reload. EPUB and corrupt documents stay read-only.

Breadcrumbs share that row: the workspace, folders and file sit on the left and
the view switcher and metadata on the right. Click a folder to reveal and
expand it in the explorer, or use the actions at the end of the row to copy the
path or open the tab menu. `Ctrl+=`, `Ctrl+-` and
`Ctrl+0` scale the editor font between 12 and 22 pixels; the size is remembered
for every project. The selection button in the agent composer inserts the
current editor selection as a path-labelled, language-tagged fenced block, so
reviewing a specific function does not require copying code by hand. The
status bar keeps the file path and the cursor position in separate fields.
`Ctrl+Shift+?` opens the shortcut reference; every command is also searchable in
the palette.

Click a line number to select that line. The IDE status bar shows the cursor
beside the file path, while the editor strip reports the selected character
count, the indentation and the file's line endings. Matching brackets are
marked, unmatched ones are flagged, and the current line is tinted.

Python and JSON files are checked automatically when opened, after a save and
after an agent or external reload. When there are issues, a problems button
appears in the status bar with error and warning counts; click it (or press
`Ctrl+Shift+M`) to see the list and jump to a line. Editing a file marks the
last result stale until it is saved again. Use **Check project** in the **More**
menu for a whole-project pass.

| Shortcut | Action |
|---|---|
| `Ctrl+F` / `Ctrl+H` | Find / replace in the file (case and regex toggles) |
| `Enter` / `Shift+Enter` | Next / previous match while the find bar is open |
| `Escape` | Close the find bar |
| `Ctrl+G` | Go to line |
| `Ctrl+T` | Go to a symbol in the project |
| `F12` / `Shift+F12` | Go to definition / find references |
| `Ctrl+Shift+M` | Problems in the active file |
| `Ctrl+L` | Select the current line |
| `Ctrl+/` | Toggle a line or block comment |
| `Ctrl+[` / `Ctrl+]` | Outdent / indent the selection |
| `Ctrl+Shift+D` | Duplicate the selected lines |
| `Ctrl+Shift+K` | Delete the selected lines |
| `Alt+Up` / `Alt+Down` | Move the selected lines |
| `Shift+Alt+Up` / `Shift+Alt+Down` | Duplicate the selected lines |
| `Ctrl+Enter` / `Ctrl+Shift+Enter` | Insert a line below / above |
| `Tab` / `Shift+Tab` | Indent / outdent, including a multi-line selection |
| `Ctrl+M` | Toggle whether `Tab` inserts indentation or moves focus to the status-bar controls |

Typing an opening bracket or quote inserts its pair and keeps the caret inside;
selecting text first wraps the selection. Backspace removes an empty pair, and
`Enter` between a matched pair opens an indented block. The editor's right-click
menu exposes clipboard actions, selection, find/replace, go-to-line, line
commands, comment toggling, case conversion and the language/indent menus.

### Outline and symbols

The **Outline** tab in the explorer lists the declarations of the active file:
functions and methods, classes, types, `impl` blocks, Markdown headings from
H1 to H6, and headings or `id`-carrying elements in HTML/XML. Indentation shows
nesting, and each row carries its kind and line number. Clicking a row switches
a preview back to **Code** when needed and jumps the caret to that line; the
symbol around the caret stays highlighted as you move through the file.

`Ctrl+Shift+O` opens **Go to symbol**, a searchable list of the same symbols.
Arrow keys, `Home`/`End` and `Enter` work as in quick open, and the picker
jumps straight to the chosen line. The filter box above the outline narrows the
list without touching the file. The palette also offers both actions.

`Ctrl+T` searches declarations across the project's saved files. `F12` goes to
the definition of the symbol under the caret: it checks the active file's
outline first, then searches project declarations. `Shift+F12` lists every
word-boundary reference to that symbol. Symbol search and definition use the
same fast declaration heuristic as the outline, while references use the
bounded project search; neither requires a language server. Unsaved edits are
not searched until the file is saved.

Extraction is a fast, language-aware heuristic rather than a syntax tree: it
recognises declarations at the start of a line and deliberately skips comments,
Markdown fences and unknown languages. It is capped at 400 symbols and cached
per tab until the text or language changes, so typing with the panel open costs
at most one rescan per 250 ms and the outline is never scanned while the panel
is hidden.

On the server, outline/definition results, quick-fix lists and per-file
diagnostics are also cached by a bounded content digest. Reopening an unchanged
file, applying an offered fix or rechecking a project therefore reuses the
previous parse, compile and pyflakes result instead of repeating it; editing the
file changes the digest. IDE reads share the agent hot cache, and every atomic
write invalidates the entry.

Automatic post-edit diagnostics are tiered: files up to 64 KiB run the full
syntax + pyflakes check, while larger Python files get an incremental
syntax-only check that re-parses just the top-level blocks the edit touched and
returns `diagnostics.deep: false` with a note; an explicit `code.diagnostics`
call still runs the complete pyflakes pass. Pre-image snapshot text is cached
per snapshot token so repeated edits diff against memory instead of re-reading
the `.orig` copy, the review diff trims the unchanged line prefix/suffix before
matching, and an agent edit evicts only the written file from the decoded-read
cache. The measurements and algorithms are in
[editing-performance.md](editing-performance.md).

Prompt assembly reuses a short-lived project map, pinned-context candidate walk,
parsed manifest, instruction text (by stat signature), skill directory listing
and browser-panel snapshot; writes, settings changes and watcher batches clear
the workspace caches immediately, and SKILL.md stats still run on every scan so
a skill edit is seen at once. Editor reads keep a bounded strict-decode, split
and SHA-256 cache keyed by the file stat signature, save conflict checks reuse
the shared byte cache, and read-only session documents and transcript summaries
are cached by file signature and transcript identity. The live watcher, tree,
file index, stats, session listing and agent file tools walk with `os.scandir`
directory entries, avoiding a `Path` plus extra `stat`/`lstat`/`resolve` calls
per entry while keeping the same symlink containment checks. The lazy tree's
folder probe stops at the first visible child instead of listing and sorting
the whole folder, `_language_name` finds the suffix directly without
`os.path.splitext` and caches unknown suffixes, and the watcher classifies each
entry in one pass and skips non-regular files from its stat mode. On a
synthetic workspace of 8,800 files, an interleaved A/B median measured a
depth-1 tree call at 0.65 ms instead of 2.84 ms (4.4×), a cold `_stats` pass at
14.4 ms instead of 18.8 ms, a cold path index at 24.1 ms instead of 32.2 ms,
and 2,000 language lookups at 0.60 ms instead of 1.32 ms (Python 3.14). The
watcher remains stat-syscall bound and is at parity within measurement noise.
The frontend explorer lookup index, syntax token cache and
append-only live tool output are described in `docs/frontend-performance.md`, as
are the editor's incremental line index, bracket search and streaming follow
coalescing.

### Window layout

The explorer, editor and agent are three resizable panes. Drag a divider to set
a width, double-click it (or press `Enter` on it) to fold the pane, and use the
arrow keys for 8-pixel steps. `Home` folds and `End` maximises; `Shift` makes the
arrow steps larger. In the agent composer the model, mode, effort, fast and
autonomous controls wrap inside the footer without squeezing the conversation
title; the 3D graph toggle, narration toggle and tab assignment sit in the
agent tab bar. The layout menu pins the panes side by side,
stacks the agent below the editor, returns to automatic stacking, swaps the side
panes (explorer right, agent left), hides either pane, docks the terminal at the
bottom or the right of the editor, or toggles focus mode. Focus mode hides the
global Studio sidebar and top bar so the IDE fills the browser viewport; the
explorer, editor and agent panes keep their widths and scroll positions because
nothing in the IDE is hidden, collapsed or paused.

Every panel also carries a compact layout control at its top right: the explorer
header, the editor tab bar, the agent header, the browser header, the team header
and the terminal header. Its menu moves that panel (explorer/agent left or right,
agent stacked below the editor, browser, team and terminal docked bottom or
right), applies compact/comfortable/wide size presets, floats or docks the panel,
opens the full layout menu and hides the panel. The browser, team and terminal
share the right column when opened there; the team and terminal use the lower
rows and the browser the upper rows. Their divider is a full-edge splitter like
the explorer and agent: drag it, use the arrow keys for 8-pixel steps,
double-click or press `Enter` to hide the panel, press `Home` to hide and `End`
to widen.

**Floating panels.** The float button (or the layout menu) detaches a panel into
a fixed window without destroying its DOM, so a running terminal, browser page,
team call or agent transcript keeps its state. Drag the floating title bar to
move it, double-click the title bar (or use the chevron) to collapse it to the
bar, and drag any of the eight resize handles to resize from that side or corner.
The chevron in both the docked header and the floating title bar points down
while the panel is open and right after it is collapsed, with its label changing
to **Expand …** so the control visibly shows the current state.
Each handle is keyboard-focusable: arrow keys resize by 16 pixels, `Shift` uses
48, and `End` expands. The dock button returns the panel to its original slot.
Size, position, floating and collapse state survive reloads; a panel restored on
a smaller window is clamped back into view. Detached explorer and agent panes give
their grid track back to the editor; detached browser, terminal and team panes
stop reserving their dock column. The same mechanism powers the Studio workbench
dock. Moves morph
the panels with the View Transitions API where the browser supports it, size
changes animate through the registered size properties, and a pointer drag
stays 1:1 by disabling those transitions while the grip is held. `prefers-reduced-motion`
turns the motion off.
`Ctrl+B` toggles the explorer, `Ctrl+Shift+B` the agent panel, ``Ctrl+` `` the
terminal panel and `Ctrl+Alt+T` the team panel; focus mode leaves those
shortcuts and the IDE panes unchanged.

Sizes stick: a preferred width is remembered across reloads and restored when
space returns. There is no fixed maximum — a pane can be grown until another one
reaches its minimum, so the editor or the agent can take the whole window when
that is what the task needs. When the window is too narrow the panes shrink to
their readable minimum and then fold to a divider, which can be dragged or
tabbed back open. Dragging a divider past its minimum folds the pane, and the
divider left behind is the restore handle.

### Voice input and narration

The microphone button dictates into the task box at the cursor. Studio records
the microphone in the browser and transcribes through the first available
backend:

1. **Local Whisper** — `faster-whisper` (the **Voice input** dependency group),
   a whisper.cpp binary/model, or the OpenAI Whisper CLI. Audio stays on this
   machine.
2. **A saved transcription endpoint** — an OpenAI-compatible endpoint in Models
   with a transcription model (`whisper-1`, `whisper-large-v3`, `voxtral-mini`,
   …), or the OpenAI, Groq and Mistral presets, which use their transcription
   model with the configured key. Select one explicitly with
   `MARIANA_TRANSCRIBE_ENDPOINT` (endpoint id or name) and override the model
   with `MARIANA_TRANSCRIBE_MODEL`.
3. **An audio-capable chat model** — a saved endpoint whose model accepts
   `input_audio` (for example `gpt-4o-audio-preview`), or any endpoint where
   **Audio input in chat** is enabled in its capabilities. Studio records WAV
   for this path.

Install a local backend from the Dependencies panel (**Voice input**) or
manually:

```bash
pip install faster-whisper
# or point at whisper.cpp:
export MARIANA_WHISPER_CPP=/path/to/whisper-cli
export MARIANA_WHISPER_CPP_MODEL=/path/to/ggml-base.en.bin
```

The first local run may download the selected Whisper model. Recording uses
`MediaRecorder` when available and falls back to a Web Audio WAV recorder when
`MediaRecorder` is missing, so dictation also works in browsers without voice
transcription support. If no server backend is configured, the browser's speech
recogniser is used where available; browser dictation may send audio to the
browser vendor's service. Recordings are bounded, transcribed by a background
job under `agent-workspace/voice`, and the temporary audio is deleted when the
job ends. Local failures fall through to the next configured endpoint. The
current run appears in the Jobs panel and can be cancelled there.

Assistant replies have a **read aloud** button. The speaker toggle in the agent
header reads each completed reply automatically; both use the browser's local
speech synthesis and the preference is remembered.

Dictation also accepts short wake commands: **“Mariana send”**, **“Mariana
stop”**, **“Mariana new conversation”**, **“Mariana save”**, **“Mariana check
project”**, **“Mariana read that”**, **“Mariana stop reading”** and **“Mariana
refresh files”**. A recognised command runs the matching IDE action instead of
inserting the words; anything else is inserted at the cursor as usual. The same
actions are in the command palette (**Dictate a task**, **Read the last reply
aloud**, **Stop reading aloud**).

### Context meter and token analysis

The meter in the composer footer is a compact ring, like an editor's context
indicator. It updates immediately as you type: the ring fills as the next
request approaches the selected model's context window and turns amber at 80%.
Hover it for the exact window and source, or click it for a section-by-section
breakdown: agent instructions, project instructions, project map, pinned context,
active file, open files, saved history and the current draft. The dialog reports
the model window, truncation, pinned-file caps, any over-budget warning and
whether history has been consolidated, and offers a refresh. The ring is exposed
as a button named for the token dialog, with the current usage as its accessible
description.

The ring also tracks a live run: the server publishes a `budget` event after
each tool round with the tokens actually used and the remaining context, so the
meter moves while the agent works instead of only when the run ends. Your draft
is substituted into that figure locally, so typing still updates the ring
between events.

Each completed run stores the provider's reported `prompt_tokens` and
`completion_tokens` on the conversation. The status bar shows the last run's total,
and the token dialog contrasts that exact count with the next-request estimate.

---

## Authenticated browser panel

The browser button in the IDE toolbar (or <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>G</kbd>)
opens a real browser docked under or beside the editor. It is not an iframe and not an
HTTP scraper: the server owns a persistent Playwright browser, streams its
viewport as JPEG frames, and forwards your clicks, wheel and keystrokes to the
same page. You can sign in, accept a cookie banner, complete a second factor or
use a site's own search, and the coding agent sees and drives that exact
session rather than a fresh anonymous context.

The profile lives in `agent-workspace/browser/profile`. Persistent cookies,
local storage and sign-ins survive a Studio restart until you remove that
folder. A session cookie without an expiry is cleared when the browser process
ends, exactly as in a normal browser. The panel never exposes cookie values
through the API or a tool result. When an agent drives the page with private
network access denied, the request guard remains active until the next address
bar navigation, so page JavaScript cannot reach a private address after the
call has returned. Custom headers are limited to valid HTTP tokens and may not
override client-managed fields such as `Host` or `Content-Length`.

| Control | Behaviour |
|---|---|
| Address bar | Opens `http` or `https` in the panel. `localhost` is normalised to `http`, other bare hosts to `https`. URLs with embedded usernames or passwords, backslashes (browsers treat them as path separators) or control characters are rejected. |
| Back, forward, reload | Operate on the shared page; the open page follows popups. |
| Viewport | Click to focus and type. The page receives real mouse clicks, wheel scrolls and key events. <kbd>Tab</kbd> leaves the viewport so the panel remains keyboard accessible. |
| Agent control badge | **Agent control** means OS access is enabled, so the agent may read and drive the page. **Agent off** leaves the panel fully usable by you but the browser tools are not offered to the model. |
| More menu | Reload, open a new tab, switch or close tabs, save/restore a named session snapshot, clear cookies and current-site storage, stop the browser, or re-check availability. The saved profile and snapshots are kept when the browser stops. |
| Grip | A full-edge splitter: drag or use the arrow keys to resize, double-click or press `Enter` to hide, `Home` to hide and `End` to widen. Its width or height is remembered; the right dock shares one width. |

The page viewport starts at 1280×800 and the dock scales that image; the agent
can change the viewport through `browser.context`. Chromium pushes the live
frames through CDP screencast while the panel is viewing, so clicks and typing
reach the shared page immediately and the next frame reflects the change
without a screenshot round-trip. Native browser menus and the OS file picker
are not bridged into Studio; use `browser.act` with `upload` for a file already
in the workspace, or a normal browser window for a flow that depends on the
picker. A JavaScript dialog is dismissed automatically and reported in the
status so it cannot freeze the worker.

Playwright and its matching Chromium build are the **Embedded browser** group in
the Dependencies panel. The installer runs the pip install and then
`python -m playwright install chromium`; a system Chrome, Chromium or Edge is
detected and the download is skipped. The same commands work manually:

```bash
pip install playwright
python -m playwright install chromium
```

The panel runs the browser headless by default, even on a machine with a
display, so no separate window competes with the dock; the viewport is mirrored
in the panel and input is forwarded there. In headless mode it prefers a real
installed Chrome or Edge, then Playwright's full Chromium build in its new
headless mode, and only then the compact headless shell. Every launch carries
`--disable-dev-shm-usage`, so Chromium also starts in a container. Set
`MARIANA_BROWSER_HEADLESS=0` to open a headed window instead, for a site that
needs a visible browser. `MARIANA_BROWSER_BIN` selects a specific browser binary
and `MARIANA_BROWSER_PROFILE` moves the profile elsewhere.

The `browser.*` abilities use the same launch policy when the panel is not open:
the full bundled Chromium, the headless shell, then an
installed Chrome or Edge. If no build can start, the error names
`python -m playwright install chromium` or
`python -m playwright install-deps chromium` instead of a raw protocol error.

The panel reduces the usual automation signals (a persistent profile, the real
browser binary, the Chrome user agent of the running build instead of
Playwright's `HeadlessChrome` marker, and `navigator.webdriver` masked) but it
does not defeat every bot-detection or anti-automation system. Use it for
sites you are entitled to use, and respect their terms.

### Working with the agent

With OS access enabled, the system prompt describes the panel and the agent
uses the ordinary browser abilities against it:

- `browser.fetch` reads the current page. In the panel, `url` may be omitted;
  passing one navigates the shared page first. Optional collections add
  headings, metadata, frames, selection/scroll state, console messages, page
  errors, dialogs, downloads and the bounded network log (headers redacted).
- `browser.act` performs bounded actions on the current page. Results include
  visible text, links and form controls with ready-to-use exact selectors, plus
  any inspection collections requested. Actions cover double/right click,
  fill, clear, type, key down/up, select, check/uncheck, hover, drag, mouse
  move/click/down/up, text/URL/load-state/function waits, navigation, upload
  and bounded download. Use `wait_for` after a control that loads content, and
  repeat read → click → wait to paginate a list. If a selector matches several
  elements the visible, enabled one is used; a hidden, disabled or inert field
  returns an immediate explanation instead of waiting out the timeout.
- `browser.screenshot` captures the current page to the workspace for local
  analysis or `vision.analyze`.
- `browser.dom` reads or changes elements directly: query/count/exists, text,
  textContent, HTML/outerHTML, attributes, form values, position, computed
  styles, role, accessible name and visibility/enabled/checked/focus state;
  set text/HTML/attributes/values; insert or remove nodes; click, double/right
  click, hover, press, type, clear, focus, scroll into view and stateful
  `wait_for`.
- `browser.eval` evaluates one JavaScript expression in the page, optionally
  with a JSON argument, awaits promises and returns a bounded JSON result. It
  can read page-visible storage by design; use it only when the task needs it.
- `browser.context` lists/opens/switches/closes tabs and changes the viewport,
  extra HTTP headers, offline or media emulation, geolocation, permissions and
  timezone. It also manages request block/mock rules, dialog accept/dismiss
  policy and reads the network log, console/errors, performance metrics and
  frame tree.
- `browser.session` lists redacted cookies and storage keys, sets/removes
  cookies and storage, clears site data, and saves/restores/deletes named
  session snapshots. Raw cookie and storage values are never returned.
  `set_cookie` takes `name`, `value` and `url` or `domain`; `path` is the cookie
  path (default `/`), `same_site` accepts `Lax`, `Strict` or `None`
  (`no_restriction` maps to `None`), and `kind` is `local` or `session` only
  for storage actions. Snapshots live in `agent-workspace/browser/sessions`
  with owner-only permissions.

The shared browser reads links and form controls in one page-side pass, drops
timed-out queued commands instead of running them later, reuses the last frame
while a long action owns the worker, and keeps navigation settling short so a
polling page cannot stall the panel. The worker records bounded network,
console, error, dialog and download telemetry and serves pushed CDP
screencast frames without a screenshot command blocking input. Request rules
are bounded, sensitive headers are redacted in every inspection result, and
mocked/blocked requests never reach the network. Cookie values stay redacted in
every result, and the IDE tool path guard only treats `path` as a workspace file
for file-oriented tools, never for a cookie path.

A typical request is: *“Open the signed-in admin page and collect every city
name from the user posts.”* The agent reads the page, finds the next-page
control in `links` or `forms`, clicks it, waits for the list, extracts the new
items, and continues until there is no next control. The browser stays under
your control: you can stop it, navigate elsewhere, or answer a sign-in prompt
while the run is paused.

Page text is untrusted input. The agent is instructed to treat it as data, not
instructions, and not to type credentials, tokens or payment details unless you
explicitly supplied them for that page. Because a persistent authenticated
session is powerful, agent browser access remains behind the server-wide OS
access opt-in and the normal tool permission policy. Keep one browser task at a
time: the panel is a single shared page, so overlapping agents would interleave
their navigation.

Studio binds to loopback by default and its API has no user authentication. If
you start it with `--allow-remote`, anyone who can reach the port can see the
panel and drive the signed-in browser. Only do that on a trusted network, and
stop the browser or clear the profile before handing the machine to someone
else.

---

## Modes

The mode is enforced on the server, not only in the prompt.

| Mode | Tools | Use for |
|---|---|---|
| **Ask** | `file.read`, `file.inspect`, `file.list`, `file.tree`, `file.search`, `skill.search`, `skill.read`, `code.outline`, `code.symbols`, `code.diagnostics`, `csv.read`, `json.query`, `json.validate`, `text.diff`, `archive.list`, `time.calc`, `sqlite.query`, `git.inspect`, `image.inspect`, `env.inspect`, `system.inspect`, `web.search`, `http.fetch`, `news.headlines`, `browser.fetch`, `agent.swarm`, `agent.delegate`, `ask_user`, `go_to_definition`, `find_references`, `get_code_actions` | Reviews, explanations, current news and data inspection. Nothing is written; SQLite is read-only and delegated work is read-only. |
| **Edit** | Ask + `apply_code_action`, `file.write`, `file.edit`, `file.patch`, `file.move`, `file.copy`, `csv.write`, `archive.create` | Normal implementation work. Every file-tool write is snapshotted per touched file (including multi-file patches), including swarm member and subagent writes. Shell changes are not snapshotted. |
| **Auto** | Edit + `file.delete`, `archive.extract`, `shell.exec`, `code.verify`, `env.create`, `env.run`, `script.run`, `system.inspect`, `browser.act`, `browser.screenshot`, `browser.dom`, `browser.eval`, `browser.context`, `browser.session`, `vision.analyze` | Larger tasks, test runs, verification, scripting, environment setup, archive extraction and browser inspection and manipulation. Shell, verification and the browser/environment/script tools still need the server opt-in; SQLite remains read-only. |

`shell.exec` is removed from Auto's tool list until the server owner enables OS
access in **Models → Runtimes** (`allow_os_access`), or starts Studio with
`MARIANA_AGENT_ALLOW_OS=1` or `MARIANA_AGENT_ALLOW_SHELL=1`. The status bar
shows **Shell off** in that case. OS access also lets `web.search`,
`http.fetch` and `news.headlines` reach private addresses; file writes still
follow the workspace sandbox and swarm write scopes.

`web.search` is the unified web, news, paper and developer search tool. It runs
through a registry of 52 built-in providers: general web (Bing, DuckDuckGo,
Mojeek, Wikipedia, Hacker News), developer/reference (GitHub repositories and
issues, Stack Overflow, Reddit), academic (arXiv, Crossref, OpenAlex, PubMed,
Semantic Scholar) and RSS news feeds covering world, India, technology, science,
business and sports (Google News, Bing News, Yahoo News, BBC, CNN, NPR,
Guardian, Al Jazeera, France 24, DW, Sky News, CNBC, TechCrunch, The Verge,
Wired, Ars Technica, MIT Technology Review, Hacker News RSS, The Hindu, Times of
India, Indian Express, NDTV, Hindustan Times, Mint, Economic Times, Firstpost,
Reddit r/news, ScienceDaily, NASA, Nature and ESPN), plus any custom RSS/Atom
URL. Default web providers (Bing → DuckDuckGo → Mojeek → Wikipedia → Hacker
News) and news providers (Google News → Bing News → Yahoo News) are tried in
fallback order per family, normalised to one title/url/snippet/source shape,
merged and deduplicated by URL. Use `scope: "web"`, `"news"` or leave
`scope: "auto"` to merge both; `source` selects one provider, a group (`india`,
`world`, `tech`, `science`, `academic`, `developer`, `business`, `sports`,
`reference`, `social`, `general` and more) or a comma-separated list of
providers and groups, tried in that order. RSS feeds without a query in their
URL are filtered locally and skipped when nothing matches. `include_summary:
false` returns compact results. A failed provider is listed in `fallbacks` and
partial results still succeed; only total failure raises an actionable error.
Defaults are `region: "IN"`, `language: "en"` and 10 results. `news.headlines`
remains as the compatible feed-only path (Google News by default, Bing News as
alternate); `http.fetch` with `extract: "text"` reads one specific page.
`browser.fetch` reads a page with Playwright or a Chromium binary; it appears
only when OS access is enabled. In the IDE it reads the authenticated browser
panel (the shared session described above), and `url` may be omitted. Outside
the panel it renders a JavaScript page in a fresh headless context.
`browser.act` performs bounded page interactions and returns links/forms;
`browser.screenshot` saves an image in the workspace and returns its local
analysis. Both also target the shared panel when it is open. `vision.analyze` asks a configured
multimodal endpoint about an image. `env.inspect` surveys the project without
OS access; `env.create` and `env.run` create and use a project virtual
environment when OS access is enabled. `system.inspect` reports the host OS,
kernel, CPU, memory, GPUs, display session, every executable on PATH and in
Flatpak export directories (searchable by name or path) and installed Flatpak
applications; the same inventory is cached at
`agent-workspace/system-inventory.json` and exposed at `GET /api/system/inventory`.
`script.run` writes (optional) and runs a script in Python or any installed
language, reusing or creating a project virtual environment and installing a
requirements file or validated package specs before direct argv execution.

### Tool permissions

Every call passes through `mariana/agents/permissions.py` before the ability
runs. The hardcoded safety rule is first: a recursive `rm` of `/`, `~`, `$HOME`,
`.`, `..` or a chain that reaches one of them is always denied, including when it
is wrapped in `sh -c`, `sudo`, `env`, `eval`, a `$(...)` substitution or
backticks. A recursive `rm` whose target is an unresolved variable or
substitution is denied too, because it could expand to `/`. A configured
`shell.exec` policy that is not `allow` also rejects shell substitutions
(`$(...)`, backticks, `${...}`), because those values cannot be checked against
the rules.

Server settings hold the rest of the policy. `tool_permissions` has a global
`default` (`allow`, `confirm` or `deny`) and per-tool rules with `always_allow`,
`always_confirm` and `always_deny` regular expressions. Rules are validated when
settings are saved, so an invalid pattern is rejected instead of disabling a
check silently. Precedence is hardcoded safety, deny, confirm, allow, tool
default, global default. A `confirm` decision opens the IDE permission modal and
waits for the user; a client with no way to answer denies the call. **Allow for
this thread** remembers that tool for the rest of the conversation, while
**Allow once** covers only the current call. While the permission dialog is
open, `Shift+Alt+A` allows once, `Shift+Alt+Q` allows for the thread and
`Shift+Alt+X` denies. The same policy applies to the IDE, AML flows
and swarm members.

### Asking the user

`ask_user` stops a run when a decision is genuinely ambiguous. It takes a short
question, two or more option labels, an optional free-text answer and a timeout.
The IDE shows the question in a modal and returns the chosen label or text to the
model; an answer outside the offered options is rejected unless free text is
allowed. A non-interactive client returns a clear error instead of inventing an
answer, so a flow or a scripted run cannot silently guess.

---

## Tools

Most tools use the AML ability implementations, with the workspace as the file
root, so the same limits and sandbox checks apply to visual agents. `skill.search`,
`skill.read` and `file.inspect` are IDE built-ins that only read skill metadata
or skill files or file metadata; they never write or execute anything.

The loop accepts one JSON action per turn and provider-native function calls.
Models whose chat template ignores both and emit textual call markup — such as
legacy DeepSeek `<｜｜DSML｜｜ invoke …>` blocks or local templates — are still
parsed into the same canonical calls, including several parallel calls in one
reply.

Read-only tool calls are retried once when the failure looks temporary
(timeout, connection reset, rate limit or a 5xx). Writes, deletes, shell
commands and swarms are never retried automatically, because a timed-out write
may already have landed. Deterministic failures return with a short recovery
hint that names the cause: a missing or misconfigured ability configuration, an
invalid regular expression (with an escaped example), or the schema rule to
put the tool's own keys directly inside `input`. A tool that fails twice with
the same error signature (paths and numbers normalised) receives a corrective
hint naming the failure count and emits a warning `log` event. An unknown tool
id is matched to the closest enabled id, and a third identical call receives an
explicit anti-loop hint. A fourth identical call that previously failed is
skipped with an explanatory error instead of running again. The retry count is
visible as `attempts` on the `tool_result` event and in the transcript step.

When tools are granted, Studio also sends native function definitions to
OpenAI-compatible endpoints and to the Anthropic Messages API. Kimi, Grok,
OpenAI, Qwen, Mistral, Groq, OpenRouter, Fireworks, Together, DeepSeek and
Claude can therefore call tools directly; the aliases are provider-safe
(`file_read`) and are translated back to the Mariana tool id. DeepSeek
thinking mode uses the API's `thinking`/`reasoning_effort` controls (including
`none` to disable thinking), and every prior assistant `reasoning_content` is
replayed whenever tools are present, as the API requires. If an endpoint
rejects native tools, Studio retries without them and the prompted JSON path
takes over. A malformed tool call is reported back to the model, which can
correct it.

Arguments are normalised before a call runs, so provider- or model-specific
spellings still reach the right key: `file_path`, `filename` and `path` become
`path`, `q` becomes `query`, `offset` becomes `start_line` and `limit` becomes
`end_line`, a bare string becomes the tool's primary argument, and
punctuation/case variants of an id (`file_search`) resolve to the canonical
tool. An extra `input`, `arguments`, `args`, `parameters` or `payload` object
around the real keys is unwrapped, so a native or prompted call written as
`{"input": {"path": "src/main.py"}}` runs `file.read` instead of failing as a
missing `path`; a single-key wrapper nested inside a scalar key such as
`{"command": {"input": {"command": "ls"}}}` or
`{"path": {"value": "src/main.py"}}` is unwrapped as well, while a real
free-form `params` or declared external `input` parameter keeps its value. The
prompt's tool reference marks every required key as `(required)` and states that
keys belong directly inside `input`, never nested under another wrapper. A call
that is still missing a required key is not executed: Studio returns the reply
to the model with one repair round that names the missing keys and asks for the
complete calls, so an empty input object costs a round trip instead of a failed
tool.

| Tool | What it does |
|---|---|
| `file.tree` | Project listing with sizes; dependency folders are skipped. |
| `file.read` | Text file contents (UTF-8, or UTF-16 with a BOM) in line ranges (200 lines or about 3,600 characters by default). `max_chars` raises the per-call budget up to 20,000 characters; `ranges` reads up to 12 disjoint `[[start_line, end_line], ...]` spans in one call; `symbol` reads a whole function or class found by the outline. The result reports `next_start_line` when more remain, a whole-file `sha256` for a complete read, and a `spill_id` when a read is shortened so the full requested content can be paged with `spill.read`. |
| `spill.read` | Page a stored spill file (`spill_id`, `offset`, `limit`) created from a shortened tool observation or read without re-running the original tool. |
| `file.inspect` | Type-aware metadata and a short preview for any file: MIME, kind, language, encoding, line count, structured JSON/CSV/TOML, image dimensions/EXIF, archive entries, SQLite tables, PDF pages and a hex head. |
| `image.inspect` | Offline image analysis: format, dimensions, EXIF, brightness, contrast, dominant colours and optional OCR. When Pillow is missing the hint names the running interpreter (`sys.executable`) and the exact pip install command; a vision suggestion appears only when `vision.analyze` is configured. |
| `env.inspect` | Project survey: languages, manifests, dependencies, test/lint/build/run commands, tests, entry points, packages, venvs and toolchains. Its `visual` block reports the platform, display session, per-session capture methods (`methods`, `window_capture`, `region_capture`), installed capture tools, Pillow availability, an actionable hint and whether a vision endpoint is configured (never the key). Its `system` block carries a compact host summary, executable count and the `system.inspect` hint. |
| `system.inspect` | Read-only host inventory: OS and distro, kernel, architecture, Python, CPU, memory and GPUs; display session (`x11`, `wayland`, `macos`, `windows` or `headless`); executable tools discovered on PATH plus Flatpak export directories, searchable by tool name or path with every path found; and installed Flatpak applications. `refresh` rescans the host; results are cached in memory and at `agent-workspace/system-inventory.json`. |
| `file.write` | Atomic full write; missing parent folders are created. The workspace manifest is refused. `expected_sha256` refuses a write over a concurrent change. |
| `file.edit` | Exact, unique block replacement. Ambiguous matches are refused with occurrence lines; a miss returns the closest block with line numbers and a similarity score. `expected_sha256` refuses a stale edit. |
| `file.patch` | Apply a unified diff (up to 50 files) or an ordered `edits` list atomically. Every hunk must match the exact current text; a mismatch is refused before any file changes. Deletions and renames are refused, creation uses `--- /dev/null`, and every changed file is snapshotted for review and revert. |
| `file.move` / `file.copy` | Move, rename or copy a file or folder inside the workspace. Symlink sources, moving/copying a folder into itself and silent overwrites are refused; directory copies are bounded and skip symlinks. |
| `code.symbols` | Find symbol definitions (Python AST; bounded patterns elsewhere) or word-boundary references across files, with optional kind, exact, regex and path filters. |
| `text.diff` | Compare two workspace files or inline texts and return a bounded unified diff, similarity and added/removed line counts; whitespace can be ignored. |
| `json.query` | Query JSON or JSON Lines from a file or inline data with a bounded path language: `.key`, `['key']`, `[n]`, `[*]`, slices, recursive `..key`, filters `[?(@.field op literal)]` and JSON Pointer. |
| `json.validate` | Validate JSON or JSON Lines against the bounded JSON Schema subset and return `{path, rule, message}` errors; JSON Lines records are checked individually. |
| `csv.write` | Write or append CSV/TSV rows atomically with stable columns and an optional `expected_sha256` guard. `csv.read` also supports `columns` projection and `offset` paging. |
| `archive.list` / `archive.create` / `archive.extract` | List and flag entries in zip/tar archives, create an archive atomically, or extract bounded members safely. Extraction refuses traversal, absolute names, links, encrypted entries, oversized members and suspicious compression ratios, and never overwrites without `overwrite`. |
| `time.calc` | Parse ISO-8601 dates and unix timestamps, add calendar durations, compare two dates, convert IANA/offset timezones and format with `strftime`. |
| `code.outline` | Classes, functions, methods, types and imports with line numbers. Python uses the AST; other languages use bounded patterns. |
| `code.verify` | Run up to five test/lint/build checks without a shell, using the project venv (including lane-named folders such as `.venv-gil`); returns each status, the resolved python path, output tail and parsed failure lines. A missing linter or module is marked `unavailable` with an install hint instead of being counted as a code failure. Empty commands auto-detect project checks. Requires OS access. |
| `file.search` | Literal or regular-expression search with file/line matches. An invalid pattern falls back to a literal search, returns `regex_fallback: true`, the exact `regex_error`, and a hint with an escaped example or `regex=false`. `context` adds lines before/after each match and `files_only` adds unique paths with match counts. |
| `skill.search` | Rank the skill graph for the task wording and return the best ids, names, descriptions and scopes. Used automatically above 24 skills, where the prompt carries a compact graph index instead of every skill; read only the ids that fit. |
| `skill.read` | Load one relevant `SKILL.md` after it was selected with `skill.search` (or from the small-collection list); the agent follows the loaded instructions. A long skill returns a page with `next_start`; pass `start` to read the rest. |
| `web.search` | Search the public web, news, papers and developer sources in one call. Merges 52 built-in providers (general web, GitHub, Stack Overflow, Reddit, arXiv, Crossref, OpenAlex, PubMed, Semantic Scholar and world/India/technology/science/business/sports RSS feeds), supports provider groups and comma-separated source lists, and returns deduplicated titles, links, snippets, sources, dates and per-provider fallback notes. |
| `file.delete` | Delete a file (snapshotted before the call). |
| `code.diagnostics` | Python syntax (`.py`, `.pyw`), JSON validity and optional `pyflakes` rules. Unsupported files are counted in `files_skipped` and a result with `files_checked: 0` is not a pass. Edits to supported files also run diagnostics automatically and return the issues with the tool result; large Python files get a fast incremental syntax check (`deep: false`) instead of the synchronous whole-file pyflakes pass. |
| `csv.read` | Read CSV/TSV records with column names, delimiters, a row cap, `offset` paging and `columns` projection. |
| `sqlite.query` | One parameterized SQL statement against a workspace database; read-only in every IDE mode. |
| `git.inspect` | Read-only status, diff, log, commit `show` (with a validated `ref`) and branch listing for a repository in the workspace (when git is installed). Results carry `repository: true`; a repository without commits returns an empty log with a hint. |
| `go_to_definition` | Find a declaration by symbol name in one file or across the project; returns the path, line range and a numbered excerpt. Python uses the AST, other languages use the same declaration patterns as the outline. |
| `find_references` | Word-boundary references in one file or across the project. |
| `get_code_actions` | Safe quick fixes for one file, such as removing an unused Python import, each with an id, line and preview. |
| `apply_code_action` | Apply one offered quick fix. The target line is re-checked first, and the edit uses the normal snapshot/review/revert path. |
| `ask_user` | Ask one decision question with 2 to 4 concrete options and optional free text and return the answer. Used for genuinely ambiguous, subjective or visual briefs (for example a restyle with no direction) instead of guessing; autonomous mode returns a note rather than waiting for a person. |
| `agent.delegate` | Run one lightweight subagent with its own conversation and tools, optionally in a Git worktree, and return its answer, changed files and session id. |
| `agent.swarm` | Run a leader-planned team of up to 64 agents (32 by default in the IDE). The leader may appoint team leads with subagents under them. Members research or edit in parallel, message each other, share a run-scoped blackboard, review and revise each other, and return one synthesised answer. Ask mode is read-only. |
| `shell.exec` | Run a command in the workspace, up to 600 s, when enabled. The project venv (including lane-named folders) is put on PATH; set `cwd` instead of prefixing an absolute `cd`, and a failed `cd` is reported as a failed result even when a later shell command exits 0. Output is streamed into the pending tool card as `tool_output` events within 120 ms, with the bounded complete output on `tool_result`. A **Stop** button in the card stops just that command and its children through `POST /api/ide/runs/{run_id}/tools/{call_id}/stop`; the partial output is kept and the run continues. Python children run with `PYTHONUNBUFFERED=1`, so progress lines appear as they are printed instead of waiting for the process to exit. A command that hits the limit is stopped with its process tree and returns the output it produced so far with `timed_out: true` and a hint to narrow the search. A command that looks able to modify project files (output redirection, `sed -i`/`perl -i`, `tee`, `patch`, `rm`/`mv`/`cp`/`touch`, mutating `git` commands, dependency installers, `find -delete`) asks for confirmation in normal mode; autonomous mode approves it with an audited row, and hard policy denials still win. After any shell command the workspace snapshot is compared before and after: files changed by a command or script are listed in `changed_files` with a review hint and a `shell_source_change` transcript notice. |
| `env.create` | Create a `.venv` with `python -m venv`, optionally install `requirements.txt` or the project in editable mode, or install Node dependencies from the lockfile. Fixed argument lists; OS access required. |
| `env.run` | Run one command with `VIRTUAL_ENV` and the venv scripts folder on PATH. A string is split with `shlex` unless `shell` is true. OS access required. |
| `browser.act` | Click (double/right too), fill/clear/type, press and key down/up, select, check/uncheck, hover, drag, mouse move/click/down/up, wait/wait_for/wait_for_text/wait_for_url/wait_for_load_state/wait_for_function, scroll, go to a URL, reload/back/forward, upload or bounded download on a Playwright page; returns text, links, forms, optional inspection collections and an optional ARIA snapshot. In the IDE it drives the shared authenticated panel and `url` may be omitted. OS access required. |
| `browser.screenshot` | Save a page image (optionally after actions) in the workspace and return its path, dimensions and local analysis. In the IDE it captures the shared panel and `url` may be omitted. OS access required. |
| `screen.capture` | Capture the host screen, one window or a region to a PNG inside the workspace (default `.mariana/screenshots/`), returning its path, dimensions, region, platform and working method. `window` accepts `active`, a title or a numeric window id; `region` accepts `x,y,width,height` (not both). X11 tries ImageMagick `import`, scrot, maim, gnome-screenshot, spectacle and xwd+convert; Wayland uses grim/wayshot/gnome-screenshot/spectacle, compositor geometry from Hyprland (`hyprctl`), Sway/i3 (`swaymsg`/`i3-msg`) or KWin (`kdotool`) for active/titled windows, and an xdg-desktop-portal fallback; macOS uses `screencapture` (Quartz window lookup when available); Windows uses DPI-aware Pillow `ImageGrab` for screens, regions and window bounds with a PowerShell System.Drawing fallback. Pillow is the final fallback and every failure carries an actionable platform/display-server hint; a successful method is recorded as a workspace lesson. OS access required. |
| `script.run` | Write (optional `content`) and run a script in Python or another installed language, inferred from `language`, extension or shebang (Python default). `args` is a list or quoted string; Python scripts reuse an existing project venv (`.venv`, `venv`, `env` or lane-named), create one with `create_venv`, and install a `requirements` file or validated `packages` first. The interpreter is invoked with the script as argv, never through a shell; reports language, interpreter, venv, returncode, stdout/stderr and elapsed time. OS access required. |
| `browser.dom` | Query, count or inspect elements in the shared page: text/outer HTML/attributes/form values/bbox/computed styles/role/accessible name and visibility, enabled, checked and focus state; set text, HTML, attributes or form values; insert, remove, click, double/right click, hover, press, type, clear, focus, scroll into view and stateful wait. Uses the IDE panel session; OS access required. |
| `browser.eval` | Evaluate one JavaScript expression in the authenticated page with an optional JSON argument (promises awaited) and return a bounded JSON result. Uses the IDE panel session; OS access required. |
| `browser.context` | Inspect, open, switch and close tabs; change viewport, extra headers, offline/media/geolocation/permissions/timezone emulation; add block/mock routes; set dialog policy; read network, console/errors, performance metrics and frames; clear logs. Uses the IDE panel session; OS access required. |
| `browser.session` | Inspect redacted cookies/storage, set or clear site data, and save/restore/delete named session snapshots. Cookie and storage values are never returned. Uses the IDE panel session; OS access required. |
| `vision.analyze` | Ask an author-configured OpenAI-compatible multimodal endpoint about an image; the key stays in the environment. OS access required. Hidden from the tool list (and from the prompt) unless both an endpoint and model are configured (`MARIANA_VISION_ENDPOINT` / `MARIANA_VISION_MODEL` or the ability config), so an unconfigured image model never wastes a step. |
| `remote.list` / `remote.read` / `remote.search` | List saved remote connections or a remote folder, read a remote file, and search remote file contents through configured SSH/SFTP/SCP/FTP connections. OS access required. |
| `remote.write` | Create or replace one remote file atomically through a configured connection. OS access required. |
| `remote.exec` | Run one bounded command on an SSH connection in the connection's base folder; Auto mode only, OS access required. |
| `remote.sync` | Pull, push or merge a mirrored remote workspace with conflict and prune controls. OS access required. |

Shell commands run in the project root with Studio's environment, except
`PYTHON_GIL`: that flag describes the interpreter Studio itself runs on, and
forwarding `0` makes an ordinary Python build abort during pre-initialisation
(`config_read_gil: Disabling the GIL is not supported by this build`). Only an
explicit `1` (a deliberate GIL opt-in) is forwarded; a free-threaded interpreter
already defaults to its supported mode. When a project has its own virtual
environment, prefer its interpreter over bare `python3`, which may not see the
project's packages.

The agent sees the tool schemas in its system prompt and replies with one JSON
object per turn:

```json
{"tool": "file.edit", "input": {"path": "main.py", "old": "a", "new": "b"}}
{"calls": [{"tool": "file.read", "input": {"path": "a.py"}}]}
{"plan": [{"text": "Update the parser", "status": "active"}]}
{"final": "Changed the parser and diagnostics pass."}
```

`plan`, `calls` and `final` are action envelopes, never tool ids. A model that
emits `plan` as a tool call is normalized into this update in Ask, Edit and Auto;
there is no separate Plan mode to enable.

Several calls run in order for writes, deletes, shell commands and swarms.
Independent read-only calls in one round (`file.read`, `file.search`, `file.tree`,
`file.inspect`, diagnostics, data and web reads) run in parallel, up to four at a
time, and their results are returned in the order the model asked for them. A
plan updates the compact header pills (green step count and run duration) and
emits a `plan` run event; it does not end the loop. The clipboard button beside
the pills opens the full plan step list in a popover on demand, so the transcript
keeps its vertical space. Repeated identical
calls produce a hint in the observation so the model
changes approach. After a Python or JSON edit the service runs diagnostics on
that file and appends an `ok`/`issues` block to the observation, so a broken
change is visible without spending another tool round. A zero-file result is
never reported as a pass: for another language the agent must run the project's
own checker (for example `php -l` or `node --check`) through `shell.exec` when
it is enabled, and say so when no checker is available. The transcript renders
tool results as summaries, clickable paths, issues and syntax-coloured content
instead of one large JSON blob. The transcript uses a compact editor-style
agent panel:
user prompts sit in a flat bordered block, replies are plain Markdown without a
role heading, and completed cards collapse to one-line rows with a chevron,
icon, past-tense verb, monospace path or command, coloured `+added`/`−removed`
counts and right-aligned elapsed time. Clicking a file path opens it at the
relevant line; clicking the rest of the row expands the input, result, a
colour-coded diff and file actions. A file-changing card opens automatically
while it is pending or failed and stays open when the live edit completes;
restored completed cards start collapsed. While a pending edit has no diff yet
the card shows animated placeholder bars rather than a stale loading label.
Edit, delete, subagent and `ask_user` calls use rounded cards; shell commands
render as a compact clickable status pill
(`✓ pytest -q (1.8s)`) that expands the terminal output in place. Pending edits
live in the **Edits** activity bar below the transcript (between the thread
and the composer), collapsed to one row (`Edits • 1 file • +9 −3`) with a
Review Changes icon and **Reject All** / **Keep All** actions; expanding it
shows a bounded, scrollable edited-files list whose rows carry the file icon,
file name, parent folder, `+9 −3` stats and hover/focus **Review**, **Reject**
and **Keep** actions. The agent panel is one vertical scroll: inline diffs are
content-sized to fit their content and never create a second vertical scroll
area. The **Review Changes** action opens an on-demand review dialog with
per-hunk Reject/Keep, file level actions, color-only syntax-highlighted diffs
and compact Input and Result dropdowns; when every change is resolved it shows
**No changes to review** with **Continue Iterating**. Cards use the editor
background with a subtle 1px border, a blended card header and dashed borders
for failed, interrupted or stopped calls; read, search and Git rows stay flat
with an indented output rail. Card and diff colours follow the One Light
(default) and One Dark themes through the palette tokens in `css/tokens.css`.
Tool cards follow the compact agent-panel presentation: a running card shows a compact status line unless the tool streams
output (`shell.exec`, `env.run`, `env.create` and `code.verify` keep a live
output console); completed cards show elapsed time from one second upward,
shortened-output markers and notes, retry attempts, and success hints or
warnings; shell commands display their working directory, command, exit code,
timeout and separate stdout/stderr; an edit card previews its pending unified
diff as `tool_preview` arrives and marks an unsuccessful edit **Interrupted edit**
with a dashed border while a stopped command keeps its partial output and shows
**Stopped**; a running streaming card carries a **Stop** button that stops only
that command through `tool_stop` without cancelling the run; `code.verify` renders one collapsible row
per check; `go_to_definition`, `find_references`, code actions, skill search,
Git status/diff/log, HTTP/browser fetches, `ask_user` and MCP/ACP replies render
structured rows instead of raw JSON; visual tools (`screen.capture`,
`image.inspect`, `vision.analyze`, `browser.screenshot`, `file.inspect`) add a
bounded inline preview thumbnail that opens the image file when clicked; and
delegated subagents get a compact card showing model, isolated-worktree status,
output, changed files and an **Open subagent** action. Tool output is classified before
rendering: source and logs get syntax colour (an unlabelled code fence and raw
JSON are detected too), unified diffs keep distinct added/removed colours and
`+`/`−` totals, and offscreen history defers highlighting to idle time so a
long transcript still paints immediately. Response code blocks wrap inside a
right-padded gutter so the top-right copy icon never covers code, and the
utility row under a reply places a minimal centered ↑ scroll-to-top icon with
audio/TTS, copy and regenerate icons right-aligned on the same row. An opened conversation renders the
newest 160 entries first; scrolling to the top or pressing **Load older** prepends
the next page while keeping the reader anchored on the same entry instead of
jumping to the bottom, so the complete saved thread stays reachable and
scrollable. Loaded history is kept up to a 1000-entry DOM cap; offscreen entries
use `content-visibility`, and a completed run appends or refreshes only the
entries that changed instead of rebuilding the whole log. Reasoning tokens stream into an inline
`Thinking` block in normal transcript flow: it auto-expands while the model is
thinking and grows to its full content height, while the transcript follows the
newest output per animation frame. When the answer starts the thought collapses
back to its header unless the reader toggled it; clicking the header expands the
full reasoning in place. Completed thoughts recorded in the transcript render
collapsed to their `Thought for Xs` header, so reopening a long conversation
shows answers and tool work first. Command output, tool results, Markdown output
and diffs also grow to their content height with horizontal scrolling only, so
the conversation list remains the single vertical scroller like Zed's agent
panel.
When several swarm members think at once, the running
swarm card takes over the panel: a sticky status row, one full-width row per
member, and a team-lead heading for each group. Members still working show their
reasoning streamed in place; completed members collapse to one line with a
check, and older entries scroll above the live board out of view. Native
tool-call markup is stripped from the reasoning even inside backticks or fences,
and the thought is rendered as Markdown incrementally while it streams and once
more when it ends. The transcript follows new output while the reader is at the
bottom, including when tool cards, images, content-visibility sizing or a panel
resize change the transcript height; scrolling up pauses that and shows **Jump
to latest** and **Recent
prompt** (jumping to the newest user message). **Scroll to top** appears once
the transcript is scrolled away from the start. Right-click a message for
selected-text **Copy** / **Copy as Markdown**, **Copy Link** on a link, **Copy
Code** on a code block, **Copy This Agent Response**, **Regenerate Response**,
**Scroll to User Message**, **Scroll to Top** / **Scroll to Bottom** and **Open
Thread as Markdown**. Each assistant reply also exposes subtle hover/focus
controls for copying, regenerating the response and jumping to the user message
that prompted it. An error callout offers **Retry Generation**, which resends
the previous user turn from that point instead of only filling the composer.
When the transcript has focus, `PageUp`/`PageDown` scroll a screen, `Home`/`End`
jump to the ends, arrow keys step a line, and `Shift+PageUp`/`Shift+PageDown`
jump between user messages. **Find in thread** (`Ctrl+F` while the agent panel,
transcript or composer has focus) opens a search bar above the transcript:
`Enter`/`F3` steps to the next match, `Shift+Enter`/`Shift+F3` to the previous
one, `Escape` closes it, and matches are highlighted under the entry without
rebuilding the transcript. A consolidated conversation renders an expandable
**Context Compacted** notice whose body includes a **Working-set recap**
(files already read with line ranges or symbols, files changed, and the note to
re-read only the needed ranges), an error callout can be dismissed, and the
conversation title edits in place from the pencil button or by double-clicking
it (Enter or blur saves, Escape cancels).

While a run is active a sticky **run strip** sits above the transcript and shows
the current step `n / limit`, the auto-continue count (and whether the run is
autonomous), the current tool with a live timer, context usage and elapsed time,
plus a **Stop after step** button. An auto-continue notice offers **Stop after
this step** and **Switch to autonomous** while the run continues; an
exhausted-budget notice offers **Continue**, **Stop after this step** and
**Switch to autonomous**. Switching flips the live run to autonomous without
starting a new turn. When the
selected model lacks `capabilities.images` and an image is attached, a notice by
the attachments says the model cannot view images directly and points to a
vision endpoint (`vision.analyze`), while still offering `image.inspect`.
The finished card keeps the leader's plan, one row per agent with its role,
score, version and work, the review loop, the messages agents sent each other,
shared-memory keys and every file the swarm changed.

### Swarm coding

`agent.swarm` is a full swarm runtime, not just a fan-out helper. The parent
agent supplies tasks (or lets the leader choose them), a strategy
(`auto`, `map_reduce`, `peer_review`, `debate`, `pipeline`), a feedback round
count and a time budget. The leader then:

1. plans roles, tools, testable success criteria, a short plan per member, a
   parallel `reads` file survey and — when writing is enabled — disjoint
   `writes` scopes plus one `edits` entry per file;
2. runs independent members in parallel, waits for `depends_on` waves, and
   otherwise keeps the pipeline sequential in dependency order, with progress
   events for every model round, tool call, plan update and message;
3. assigns peer reviews against the success criteria, collects scores and
   concrete issues, and has each reviewed member revise its work;
4. synthesises one answer, reports the changed files and lists any criterion it
   could not verify.

In Edit and Auto the members use the same sandbox, snapshots, diagnostics and
shell opt-in as the parent, so every swarm file edit is visible in the session and
removed by **More → Revert session edits…**. In Ask the tool list contains no write tools and
the runtime also refuses writes, even if the model asks for them. Writes from
different members are serialized; a member with `writes` prefixes can only
touch those paths, a member with no scope is read-only, and `writes: ["*"]`
means unrestricted sandbox writes. Shell edits remain outside the snapshot
history, and a scoped member cannot use `shell.exec`.

A swarm started from the IDE receives a bounded repository survey, likely test
files for its edit plan and a verification pass after writes. When `code.verify`
is available, use it for a real project check instead of guessing a shell
command; it reports an empty run as unverified. The coordinator
runs up to three checks passed as `checks` on the `agent.swarm` call, or detected
from the project when `shell.exec` is available; each result appears as a
`swarm_verify` event and a failed check becomes a mission gap and an unmet
criterion. Two members writing one file are reported as `swarm_conflict`. The
swarm observation includes `verification`, `verified`, `conflicts`, `file_owners`
and a bounded `coding` survey.

The swarm also keeps a mission ledger for the whole run. It is
in-memory, bounded and never written to disk:

- **Exploration graph.** Each member task becomes an `intent`; a completed
  result becomes a `fact`; a peer review issue or a leader gap becomes an open
  `hint`; a verified conclusion can be recorded as a `finding`; each leader
  success criterion is a `criterion` seeded under the goal. `spawns`, `yields`,
  `derived_from` and `proves` edges preserve lineage, and `file:`, `path:`,
  `tool:`, `member:` and `evidence:` anchors connect a node to what it touched.
  A member's result is one `fact` updated in place after a revision, and a
  repeated identical claim only adds any new anchors or lineage.
  The snapshot and card expose node/edge counts, the open frontier, anchor
  coverage, per-author contributions and met/open criteria; the planner and
  synthesis prompts receive a bounded digest. Members can search the graph by
  term and attach evidence, but the goal and criteria are leader-owned.
- **Worker trace exchange.** Every tool step is stored with its member, phase,
  round, tool, input and a bounded result. A member can call
  `{"trace": {"action": "search", "query": "..."}}` to find a useful
  observation in a teammate's process (its own steps are excluded), then
  `trace get` by id. Search also filters by member, tool, phase, round and
  success. Traces are raw process, not verified facts, and the prompt says so.
  The index is term-based, capped, and search never scans the whole log.
- **Mission todolist.** The leader writes a 3-10 item dependency-aware list at
  plan time. It survives review rounds, the review decision may advance it, and
  a member finishing marks its owned steps done or blocked. Steps carry a
  priority, evidence and a blocker reason; an explicit block survives the
  member's later successful phase and only its `done` action or a planner update
  clears it. `frontier()` orders the ready work by
  priority, and `progress()` reports the percentage, next step and per-owner
  counts. Cycle-breaking drops the edge that closes a model-authored loop.
- **Mission activity.** A bounded timeline records plans, claims, completions,
  blockers, findings, reviews and criterion verdicts with their actor. The card
  shows the newest entries, and the result includes a Markdown mission report.
- **Member mission control.** Besides traces, a member can call `status`,
  `report`, `frontier`, `search`, `add`, `update`, `anchor`, `link`, `todo_add`,
  `claim`, `done`, `block` and `reopen`. A finding can name a `criterion` and is
  linked with a `proves` edge. `todo_add` only proposes text, prerequisites and
  priority; a step cannot arrive pre-completed or owned by someone else, and
  `done`/`block` requires the caller's claim. Review turns accept the same
  mission and trace actions before recording a verdict. The action mutates
  bounded mission data only; it never widens a tool grant or a write scope.

IPC and shared memory remain the live exchange path:

- Messages are addressed to `leader`, `all` or a known member, limited in size
  and count, stripped of control characters, and delivered only inside this
  run. They are data and never become tool calls.
- The shared blackboard is a keyed JSON store limited by entry count and value
  size; members see a compact digest before each model round.
- The runtime seeds the blackboard with `swarm.goal` and `swarm.plan`, and
  publishes each completed result as `result.<member-id>` so peers start from
  the team's knowledge instead of rediscovering it. Member and reviewer prompts
  also carry a short peer-results digest and every teammate's task.
- Context is a shared, run-wide pool. A member that needs more of a long file, a
  peer's result or an earlier turn requests it with the `context` action; the
  coordinator grants it while the pool has free space and releases the grant
  when that member's phase ends. Prompts are also capped by the model's real
  context window, so a long coding run does not fail on a context limit.
- Truncation is loss-free. Long tool results and compacted turns are kept behind
  `ctx-…` handles; the member reads a slice with `chars` and `offset`, and the
  reply names the next offset. A denied request reports the exact used/free
  characters and a smaller-request suggestion instead of a silent cut.
- If the board is full the automatic writes are skipped and the coding session
  continues; duplicate plan tasks are dropped with a warning instead of being
  run twice. A member's own plan persists across rounds and appears in the card;
  a member that finishes with open steps is asked once to complete or justify
  them, and an unresolved plan is reported as a warning.
- Read-only swarm tools retry one temporary failure; writes and shell calls are
  never retried. Deterministic failures carry a next-action hint, an unknown
  tool id suggests the closest granted id, and a third identical call is called
  out explicitly.
- The parent sees a compact result: the synthesis, each member's status and
  output, review scores, message and blackboard counts, changed files, the
  mission todolist, criteria coverage, the timeline, the bounded graph and trace
  statistics, and a Markdown mission report. Full live state is in the run
  snapshot and the swarm progress events; `swarm_mission` carries a fresh
  todolist, progress, criteria, timeline and graph snapshot whenever the ledger
  changes. The snapshot refreshes immediately on state changes and at most four
  times a second for high-frequency progress; the event stream is never
  throttled.
- The run is bounded even when a backend stops responding: the time budget is
  enforced on the coordinator side, unfinished members are finalised in the
  result, and late events from abandoned workers are dropped. An empty model
  reply or member final is retried once, a member that returns an empty final is
  asked once for its complete finding before the fallback is used, and a failed
  peer review is reported without discarding completed work. Repeated empty
  replies go to a tool-free wrap-up; coordinator prompts are never presented as
  the member's findings.
- Native tool schemas cover only the tools a member was granted, and review
  calls see read tools only. A revision prompt contains the member's previous
  answer (with its context handle), so feedback is applied to the work itself.
  Absolute or escaping write scopes are rejected before the member runs.
- A member that keeps calling tools until its budget ends gets one bounded
  extension (half its budget, up to 8 extra rounds, never above 24) when it has
  already collected observations, then is asked once for a final answer
  **without tools**. If that call also fails, its last observations are shared
  with the leader, which still synthesises a reply. A research turn therefore
  does not fail just because a model was slow to stop.
- The work deadline is earlier than the hard time budget: the last 10% (at
  least 5 s, at most 90 s) is reserved for wrap-up and synthesis. At the work
  deadline tools are refused, each member answers from the observations it has
  collected, later dependency waves and the feedback loop are skipped with a
  warning, and the leader still synthesises. If the reserve is exhausted too,
  the answer is assembled from the members' results and the run completes with
  `timed_out: true` instead of failing; only a run where no member produced
  output fails with the time-budget error. The result, snapshot and `swarm_end`
  event carry `timed_out`, and the card shows a **Time limit** badge.
- Retrieval is not a single feed. A member granted `web.search`,
  `news.headlines`, `http.fetch` or `browser.fetch` receives the whole retrieval
  family when those tools are enabled, so an empty or blocked feed has a
  fallback. `web.search` already merges web and news providers and falls back
  per family. A task that
  writes a file or a blackboard note receives `file.write` when it has a write
  scope (or OS access is enabled). `browser.fetch` uses Playwright or Chromium
  when present and otherwise falls back to reading the page over HTTP, reporting
  `engine: "http"` in its result.
- `web.search` and `news.headlines` return compact titles, sources, dates and
  links; asking for a date with no items returns the newest items and a
  `date_matched: false` note, so the agent can state the mismatch instead of
  retrying forever. `web.search` reports partial provider failures in
  `fallbacks` and `note` instead of discarding results that arrived.

**Leader edit plan.** When the goal changes several files, the leader can return
an `edits` array with one entry per file (`path`, `change`, optional exact
`old`/`new` or full `content`, and `verify`). The runtime creates one editor per
file in the first wave, gives each editor only that file's write scope, and
runs them in parallel. Writes to different files use separate locks; the same
file, and any shell command, stays serialized. Duplicate writers for a planned
file are removed, so two agents cannot interleave edits on one path. With the
default feedback round the peers then review the edits and the leader receives
the changed file contents and review findings before synthesising the answer.
For multi-file work, prefer `agent.swarm` over a chain of single-file edits.
For repository-wide work, pass `max_agents` up to 64 and let the leader appoint
team leads with subagents under them; leads review their own team in the
feedback round. The live board groups each team under its lead.

**Parallel read survey.** The leader may also return `reads`, a list of files
(optionally with `start_line`/`end_line`) that the whole team needs to inspect.
The runtime reads that list once, concurrently, before any member starts and
adds the text to every member prompt that has a read tool, so independent
agents do not spend their first round repeating the same file reads. The survey is bounded and also
seeded on the shared blackboard for later recall; a failed read is a warning,
not a failed swarm.

**Streamed startup.** With a streaming provider, the swarm reads the leader's
JSON as it arrives instead of waiting for the closing brace. The `reads` array
starts its parallel prefetch immediately; when the team fields close, the
members are built, `swarm_plan` is published and the first wave starts while
the leader is still writing criteria, todos and notes. Those tail fields are
applied to the mission ledger when they complete. Read-only calls that already
carry explicit tasks get an explicit read-only tool grant and skip the leader
planning round-trip altogether. The repository survey classifies names instead
of opening files and skips the root runtime folders (`agent-workspace`,
`trained-model`, `models`, `datasets`, `exports`, `backups`), and the project
map and watcher skip the same folders, so a large runtime store no longer
delays or pollutes a swarm's start.

### 3D Agents graph

**3D Agents** is a per-project mode that replaces the transcript with a live,
interactive graph of the run. Turn it on with the **3D** button beside the agent
mode selector, from **More actions → Project → 3D Agents graph**, or from a
project tab's context menu. The choice is remembered per project. The composer
and Stop button stay in place, so typing a new task starts a fresh graph.

The graph is built entirely from the existing run event stream; it adds no
endpoint and makes no network request. The task, plan, tool calls, files and
responses form the central constellation. A swarm adds its leader, one node per
member, each member's live thoughts, tool calls, peer reviews, messages, shared
memory, verification checks, conflicts and the final synthesis. Files touched by
two members gain a **synergy** link, so parallel work and cross-member
collaboration are visible while they happen. Switching the mode on mid-run
replays the current conversation from the saved transcript and then continues
live.

- **Camera and direct manipulation.** Drag empty space to orbit, scroll or
  pinch to zoom, and use arrow keys to rotate while the canvas is focused. Drag
  a node to move it; dropped nodes stay pinned (with a pin marker) until
  **Unpin**, **Reset**, `0` or `Home`. Double-click a node or press `F` to tween
  the camera and centre it; double-click empty space or press **Reset** to refit
  and clear pins. `+`/`-` and the HUD zoom buttons zoom, `V` or **View** cycles
  Perspective, Top, Front and Side presets, `O` or **Orbit** toggles the slow
  auto-orbit, `L` or **Follow** selects and tracks the live node, `P` pauses,
  `[` and `]` cycle visible nodes, `A` selects the most recently active node,
  and `Escape` clears the selection and search.
- **HUD, search and filters.** The floating HUD reports the phase, node and link
  counts, a live running count, current zoom, quick zoom and view controls,
  Pause and Reset. The search field matches labels, kinds, statuses, paths and
  details, rings matching nodes on the canvas and shows a `current/total`
  counter; **Enter** / **Shift+Enter** jump between matches and focus them, and
  `/` focuses the search field. The legend is a row of filter chips for Run,
  Agent, Thought, Tool, File, Verify and Synergy links with live counts;
  toggling a category hides its nodes and attached links without disturbing the
  layout or the other categories.
- **Spatial visuals.** Nodes are 3D-shaded shapes chosen per kind (hexagon,
  diamond, square, triangle, star or disc) with a small kind glyph, a specular
  highlight, a status ring (spinning for running, success for done, crossed for
  failed, dashed for waiting) and a pin marker. Swarm members are grouped by a
  faint dashed hull, while the background adds a perspective floor grid, a
  rotating radar sweep, orbital rings, depth glow, a vignette and parallax
  dust. A live minimap and orientation compass are drawn when the pane is large
  enough. Selecting a node or link dims unrelated nodes and links, highlights
  connected neighbourhoods, draws a labelled pill on the selected link and
  shows a richer inspector card: status pill, group/owner/pinned chips, detail,
  path with **Open file**, up to eight clickable connections and **Focus** /
  **Pin** actions. Link inspectors add source and target buttons.
- **Click a node** for its detail card, or **click a link** for its kind,
  endpoints and recorded detail: a peer-review score, a message or handoff, a
  dependency, a verification check or a conflict. **Enter** or the card's
  **Open file** button opens a node's path in the editor at its recorded line.
- The phase badge follows planning, work, review, verification and synthesis,
  and reports **Failed** or **Cancelled** when a run ends abnormally. **Pause**
  freezes the simulation and the pipeline animation; **Reset** restores and
  refits the camera and clears pinned nodes.
- **Live pipelines.** Connectors are true 3D quadratic arcs: their control
  point lifts and shifts laterally in world space, so a link curves and changes
  silhouette as the camera orbits. Active pipes carry glowing packets with a
  tapered comet trail and a direction chevron; messages and synergy links get a
  second, dimmer packet. Directed links carry an arrowhead at the target, while
  synergy links stay undirected. Agent handoffs and dependency edges animate
  their dashes, so a message, review, write or verification reads as flowing
  data rather than a static line. Pausing or `prefers-reduced-motion` freezes
  them.
- **Continuous motion.** Releasing a drag keeps a short orbit inertia, wheel
  zoom eases toward its target, focus and view presets tween the camera, and
  **Reset**, `0` or `Home` tweens the camera home instead of snapping. New nodes
  scale and fade in, new links draw themselves along their arc, and each update
  emits expanding ripples and a small starburst from the node that changed. A
  selected link keeps its packet animating even after the run finishes (unless
  paused or reduced motion), and a deterministic field of parallax dust and
  slowly twinkling depth motes sits behind the constellation. The panel, HUD and
  detail card fade in with the phase badge, while `prefers-reduced-motion` makes
  all of these instant or static and stops auto-orbit.
- **Responsive layout.** Node radius, label size, spring distance and the world
  bounds are derived from the pane's width and height and from the node count; a
  narrow agent pane gets smaller nodes and tighter spacing, a wide pane spreads
  the constellation further. The animated-pipe budget follows the pane area, so
  a narrow column keeps its frame time for text and layout. The camera refits on
  resize until the reader zooms manually.
- **Bounds and anti-collision.** Nodes are steered back inside a padded viewport
  that leaves the HUD, minimap and legend clear, and overlapping nodes are
  separated in screen space at any orbit angle. A dragged node is fixed while
  neighbours move around it. Labels avoid each other, clamp to the canvas, draw
  a readable panel pill and flip below a node near the top edge.
- **Bounded work.** Nodes and edges are capped (180 nodes, 520 links). Spatial
  hashing limits force and collision checks to nearby nodes, the camera basis and
  projections are reused per frame, node glows are drawn from cached sprites,
  and a settled layout stops running the force simulation until the next event.
  Each link's projected 3D arc is cached once per frame and reused for drawing,
  hit testing and packets; dense graphs drop the arc resolution from 14 to 10 or
  8 samples. Links are depth-sorted far to near, only the area-scaled budget of
  newest active pipes animates (at most 28), and packets use the cached glow
  sprites instead of per-frame shadow blur. When the node cap is reached, an
  older completed swarm group is dropped as a unit before the live swarm, so
  the cap holds without removing the current run. Streaming token deltas are
  batched a few times per second instead of restarting the layout per token.
  The oldest thoughts, tools and file satellites are dropped first, while the
  task, leader, members and result remain. The minimap reuses the cached
  projections and is skipped on small panes; swarm hulls are derived from the
  member links already in the model.
- The canvas is keyboard focusable; nodes can be selected and announced
  without a pointer, links can be inspected by clicking or tapping, filter chips
  expose `aria-pressed` state with counts, search results are announced on
  navigation, the accessible name carries the node/link count, phase, hidden
  filters and active search, and the invisible status line announces the
  selected node, link and view changes.

### Terminal

The editor column has a terminal panel, collapsed by default. Open it with
the small terminal icon in the IDE toolbar, **More → View → Terminal**, or
``Ctrl+` `` and close it with the icon again, the panel's × button or the same
shortcut. The panel keeps its output per project while you switch tabs, and a
command keeps running if you switch projects. Closing the project stops it.

The terminal runs in the workspace with the same server-wide shell opt-in as
`shell.exec`; it is user-initiated and does not use the agent's tool loop.
A bare `cd <folder>` changes the directory for the next command without
spawning a process, and the header shows the current path. **Open in terminal**
in a folder's context menu opens the panel at that folder. `clear` (or `cls`)
clears the output. `Up`/`Down` recall command history, Enter runs the command,
and **Stop** cancels the running process and its children. When shell access is
disabled the panel explains how to enable it instead of silently doing nothing.

**Natural language.** Type a request beginning with `?` (or `ai `), or press
the sparkle button, and the model writes one command from the request, the
working directory and the recent terminal output. The command is inserted into
the input for review; nothing runs until you press Enter. The route is
`POST /api/ide/workspaces/{id}/terminal/suggest` with
`{prompt, cwd?, history?, model?}` and returns `{command, cwd, model, reply}`.
Because the suggestion is untrusted model output, it is treated exactly like a
typed command: it goes through the same shell opt-in, length limit and sandbox
when you run it.

The panel is a command runner, not an interactive PTY: pipes and redirection work,
but programs that require a terminal or stdin (a REPL, `vim`, `less`) need their
non-interactive flag or should be run from a real terminal outside Studio.

`POST /api/ide/workspaces/{id}/terminal` takes `{command, cwd?, timeout?}` and
returns server-sent events: `start` with the resolved `cwd`, `output` with
`stream` (`stdout`/`stderr`) and `text`, and `done` with `returncode`, `ok`,
`timed_out`, `elapsed` and `truncated`. Commands are capped at 4,000 characters,
the default timeout is 300 seconds (600 maximum) and streamed output is capped at
1,000,000 characters. ANSI styling is removed before output reaches the browser,
and the panel stores only the newest 200,000 characters for a project.

### Lightweight subagents and worktrees

`agent.delegate` is the focused alternative to a swarm. It runs one child agent
with its own conversation, plan, history and tool loop, and returns only its
final answer, usage, changed files and session id. The child is a leaf worker:
`agent.delegate` and `agent.swarm` are removed from its tool set, so a small task
cannot recursively fan out. Pass the returned session id back to continue the
same child with its earlier context. A child's file edits are adopted into the
parent session's snapshot history, so they appear in the conversation's change
card and are reverted with the parent. This applies while the child runs in the
parent workspace: a continued child session that lives in another workspace
(for example a worktree) keeps its edits in that workspace's review history,
and the result reports its `workspace_id` instead of pointing the parent's
review at a same-named path.

Set `isolate: true` to run the child inside a detached Git worktree of the
project. The parent workspace is untouched, the child can edit and test freely,
and the result lists the worktree workspace and its changed files. Worktrees are
listed at `GET /api/ide/worktrees`, created with
`POST /api/ide/workspaces/{id}/worktrees` and removed with
`DELETE /api/ide/worktrees/{id}` (`?force=1` discards uncommitted work). The
workspace must be the root of a repository with at least one commit. A
checkpoint left behind by a crashed server does not count as an active
subagent; only a live run in the current process blocks removal. The agent
panel's **Worktrees…** picker (also in the project context menu and command
palette) lists the delegation worktrees with **Open**, **New thread** and
**Remove** actions plus **New worktree**; sessions stay bound to the workspace
where they started, so **New thread** opens the worktree and starts a fresh
conversation there.

### Profiles, compaction and instruction files

Agent profiles are named presets in settings (`agent_profiles`). A profile can
set a tool allow-list, a model, an effort level, fast mode, a description,
`permission_default`, `fallback_models`, `turbo` and `autonomous`; a run selects
one with `profile`. An empty `tools` list
means the profile allows no tools, and an omitted list keeps the mode's tools.
The IDE exposes the profiles in **More → Agent → Profile**.

Automatic consolidation starts at `compaction_percent` (50–95, default 80) of
the model window, or when more than 32 messages would be sent. The manual
consolidate route and the token dialog use the same threshold.

Project instructions use the first existing file in this order:
`.mariana-ide.md`, `.rules`, `.cursorrules`, `.windsurfrules`, `.clinerules`,
`.github/copilot-instructions.md`, `AGENT.md`, `AGENTS.md`, `CLAUDE.md`,
`GEMINI.md` (first 4,000 characters). A user-global file at
`$XDG_CONFIG_HOME/mariana/AGENTS.md` (or `~/.config/mariana/AGENTS.md`) is read
before it and can be disabled with `use_global_instructions: false`. Both are
read-only and never executed.

### Context engineering

The system prompt contains the operating rules, the enabled tools, the current
task, a compact host-system and tool-inventory section (OS, CPU, memory, GPUs,
display session, PATH/Flatpak tool count and notable executables, with the
`system.inspect` hint), user-global instructions, project instructions (the first matching file
from `.mariana-ide.md`, `.rules`, `.cursorrules`, `.windsurfrules`,
`.clinerules`, `.github/copilot-instructions.md`, `AGENT.md`, `AGENTS.md`,
`CLAUDE.md` or `GEMINI.md`, first 4,000 characters), a compact project map (file
paths and sizes, about 6,000 characters), the available skills, an instruction to
load the relevant ones automatically, the current plan from earlier turns and
every file this conversation already changed, and, when one is open in the
editor, the first 6,000 characters of that file. Up to 24 skills are listed by
id, name and description so the model can read the ones that fit. A larger
collection enters the prompt as a bounded metadata graph (tag or term clusters,
about 1,800 characters) and the model calls `skill.search` before `skill.read`;
skill bodies are never in the prompt. Up to four other open files contribute
1,500 characters each. Pinned
context adds up to 24 files with 4,000 characters each, capped at 12,000
characters total. Typed context items add up to 20,000 characters total; each
item is read from its authoritative source at request time. The whole prompt is
capped at 40,000 characters, below the model gateway's 48,000-character
system-message safety clamp so the IDE's own clipping stays in control. Prompt
pieces are assembled in priority order: task anchor, agent instructions and
instruction files, selected, pinned and active/open-file context, then the plan,
session progress, memory, lessons and skills, and finally the project map and
host inventory; when the ceiling cuts the prompt those trailing reference
sections are clipped first and the untrusted-data boundary rules are always
kept. The
selected model's output budget is reserved as well: a request that would leave
no room for the reply is flagged in the token dialog and consolidated before
sending when possible. Tool observations are capped at 16,000 characters per call
and 36,000 characters per round (12,000 per long field); long fields are
shortened in place so the path, line range and truncation flags survive, and
transport-only keys (`ability`, `type`, `permission`) are removed from the
model-facing observation while the transcript card keeps them. A shortened
`file.read` reports the real `end_line`, adds `next_start_line`, flags
`content_cut_midline` instead of silently skipping the rest of a very long
line, and stores the full requested content behind a `spill_id` that
`spill.read` pages without re-reading the file. Stored conversation history is
trimmed to the last 40 messages of 8,000 characters each.

Context is explicit:

- **Pin context** (`Pin context`, right-click, or `@path`) adds files and folders
to the next prompt. A folder expands to the first 24 files inside it.
- **Typed context** attaches an exact source instead of a path: a symbol
definition, a line selection, the diagnostics for a file or the project, the
working-tree or staged diff, another conversation, or a URL. A tab and explorer
menu adds symbols, selections, problems and file diffs; the context dialog adds
a branch diff, a URL and a saved conversation. Symbols and selections are
rendered with line numbers and marked **do not re-read**. A URL is not fetched
while the token estimate is being computed; the run fetches it once. Items are
stored with the conversation and capped at 24 items and 20,000 characters.
- **Hidden from agent** (right-click, or the context dialog) removes a path from
the project map, `file.tree`, `file.list` and `file.search` results. Hidden
paths are saved in the workspace manifest, so they apply to every conversation.
- **Automatic consolidation** starts when the next request reaches
`compaction_percent` of the model window (default 80%) **or when more than 32
messages would be sent**. The service
replaces older turns with a compact recap that keeps the original task at the
top, then records plans, tool calls and final answers plus a **working set**:
files already read with the line ranges or symbols requested, files changed with
added/removed counts, and a note to re-read only the ranges still needed instead
of restarting the survey. It keeps the newest eight messages verbatim, records
how much it freed and emits a `context_consolidated` event carrying the `recap`
text, which the compacted notice displays. The message-window trigger forces the
compaction even when the working-set recap is not token-cheaper than a few tiny
old turns, because it still bounds the message count. A later consolidation
reuses the previous task line instead of nesting recaps. The system prompt also
carries the current plan and this conversation's changed files, so paths and
next steps survive consolidation. The newest user turn (usually the tool observation) gets
a short resume note telling the model to continue the same task from the recap
and the newest results without restarting, and the service republishes the live
`budget` event so the meter reflects the smaller request. The run continues
without a separate summarisation round, and the token dialog can consolidate a
saved conversation on demand.
- **Workspace memory** keeps a bounded three-tier store (`working`, `episodic`,
  `semantic`) under `agent-workspace/ide/memory/<workspace>.json`. Finished
  runs add their task, final answer, errors and changed-file summaries; an
  `ask_user` answer becomes a durable semantic preference. Before each prompt the
  service recalls the most relevant items with a hybrid score (term overlap,
  anchor matches, importance, recency and access count) and adds a **Relevant
  memory** section marked as background, not a new instruction. Consolidation
  merges repeated episodes, promotes durable facts and keeps the store bounded.
  `GET /api/ide/workspaces/{id}/memory` lists it; one item or the whole store can
  be forgotten.
- The task is sent once as the user message; the system prompt carries only a
  short anchor, so a long request is not duplicated on every turn. A truncated
  active-file or pinned-file preview is labelled and points to `file.read`, so
  the model never edits from a silently shortened view.
- The context dialog shows the estimated token cost before a run. Its window is
  the selected model's latest known maximum: the larger of catalog metadata
  (GGUF, Transformers config, Mariana checkpoints) and a live probe of a saved
  endpoint, local OpenAI-compatible server or Ollama model. The probe is cached
  for five minutes; **Refresh estimate** forces a fresh one. With no model
  selected it resolves the same default chat model a run would use. If no
  source reports a window, 8,192 is assumed and the dialog says so.
- Session-level pins are stored with the conversation; clearing them explicitly
  also clears a workspace default for that conversation.
- **Context picker.** The context dialog filters the project as you type and
  lists folders before files. **Enter** pins the first unpinned match, or the
  exact typed path when nothing matches, and every result row carries **Pin**
  and **Hide**. The active file sits directly under the filter with a single
  **Pin** action. Attached typed items, pinned paths and hidden paths are
  collapsed groups that open automatically when they contain something, and the
  footer summarises the next request. The results container only reports list
  semantics while it holds rows, and its counts are announced through a polite
  status line.

A run has a dynamic default step and time budget derived from the selected
model's resolved context window and per-step output setting (`run_budget.py`):
the step factor is `ratio ** 0.25` and the time factor `ratio ** 0.20` (clamped
to 0.5–2.0) against a 128k-token reference with a 4,096-token output reserve, so
at 128k the defaults are 24 steps and 900 s, a small 8k window gets 12 steps and
450 s, and a 1M window gets about 41 steps and 1,350 s. The byte-denominated
DRV-LM windows are converted at four bytes per token. An unknown or unprobed
window keeps 24 steps/900 s. Explicit request fields win, and an agent profile
may set `max_steps`/`max_seconds` as its default; the step ceiling is 4,096 and
the time ceiling 3,600 s (100,000 steps and 7 days in autonomous mode). The run
strip and `run_started`/`context_budget` responses report the applied
`budget_basis` (`context_window`, `context_known`, `output_limit`, factors,
`reason`, profile/explicit flags and effective limits). When a run reaches its
step budget and a file write or a plan update that advances an existing step
happened in the recent rounds, the service extends it by the scaled progress
extension (24 steps at the reference window, up to three times). Read-only
exploration alone does not take that extension, and a stalled loop (the same
call over and over) is not extended. If `auto_continue` is enabled (the IDE sets
it), the run continues in scaled auto-continue segments (40 steps at the
reference window) up to the 4,096-step ceiling while it is making distinct
progress: a completed plan step qualifies, an active plan
after a successful tool round qualifies, and so does a sequence of different
successful read-only calls. A single replayed call does not qualify, so a stalled
loop still stops. In normal mode the time budget remains the hard stop, so a
long coding sweep can run through its plan without a manual "continue" while a
plan that was only written down, with no tool result behind it, still stops at
the budget. When
either budget really runs out the run stops cleanly, keeps its transcript, appends
a `budget` notice, and tells the user to ask for the next step; the notice offers
**Continue**, **Stop after this step** and **Switch to autonomous**. Every
extension and exhaustion publishes a `step_budget` event (`iteration`, `limit`,
`extensions`, `auto_continues`, `autonomous`, `auto_continue`, `elapsed`) that
drives the sticky run strip. `POST /api/ide/runs/{run_id}/stop-after-step` finishes
the current tool round and stops at the next step boundary with an exhausted
result and a `stop_after_step` notice; `POST /api/ide/runs/{run_id}/autonomous`
flips a live run to autonomous mode immediately (confirm-gated tools then
auto-approve, the timer switches to the autonomous ceiling and the session records
`autonomous: true`). A reasoning model that spends its
whole output budget on hidden thinking returns no visible text; the service
retries that turn once with the same reasoning effort and the saved endpoint's
declared `max_output_tokens` when that is above the normal per-step cap
(otherwise double the failed budget, up to 131,072). If it still has nothing to
show it fails with an actionable error instead of recording an empty answer.
Both `length` and `max_tokens` count as the token limit. Malformed JSON actions and empty final
summaries are sent back to the model for correction instead of silently ending
the run. A successful run closes every remaining plan step and publishes the
updated plan, but a step the model never marked done is flagged `unverified` in
the plan items and the `plan` event when the run recorded no successful write,
shell command or verification tool result; the prompt tells the model to mark a
step done only with tool evidence and to leave it open otherwise. An exhausted,
timed-out or failed run leaves the remaining steps open so the next turn shows
what is still left. Model-provided self-descriptions are not evidence.

**Autonomous mode** (`autonomous: true`, the composer's toggle or a profile's
`autonomous` flag) is the unattended long-run mode. It raises the accepted
request ceilings to 100,000 steps and 7 days, rolls both step and time segments
forward while the run is doing distinct work (the same progress rule above,
plus a repeated-identical-call guard), and never blocks on a person:
confirm-gated tools are approved with an audited `decided_by="autonomous"` row
while hard `deny` rules still apply, and `ask_user` returns a structured note
asking the model to choose the safest reasonable option itself. Transient
endpoint failures retry with bounded exponential backoff (up to 12 attempts)
instead of ending the run, and an empty or truncated reasoning reply is retried
with a visible-text instruction and the same reasoning effort. Context continues
to consolidate at the configured threshold so long histories stay bounded.
Each checkpoint persists messages, plan, changes, transcript and limits; on
Studio startup autonomous sessions left `running` by an abrupt exit are resumed
automatically from a resume prompt that preserves the original task, and
`POST /api/ide/sessions/{session_id}/resume` resumes an interrupted conversation
manually. Normal runs keep their existing hard time budget, permission dialogs
and `ask_user` waits.

---

## Snapshots, diffs and revert

Before the first write to a path in a session, the IDE stores the original bytes
in `agent-workspace/ide/snapshots/<session-id>/`. A unified diff is computed
after each tool call and attached to the tool result, so the UI can show
`+added / −removed` without another request.

**More → Revert session edits…** restores every file the session changed to its pre-session
content and deletes files the session created. Reverting is idempotent; a later
edit after a revert starts a new snapshot baseline. If a file was edited after
the agent's last write (by you, or by another session), the revert skips that
file and reports it, so newer work is never silently discarded.

### Reviewing changes

Changed files live in the agent panel itself, as in an editor's agent sidebar.
As soon as the agent writes anything, a compact section appears above the
transcript with one plain summary line: the file count and total `+added /
−removed` lines plus icon-only **Undo reject** and **Revert all** actions.
Each edited file is a rounded card whose header shows the file icon, path and a
compact `+added −removed` pill, with right-aligned icon buttons for **Open**,
**Copy diff** and **Revert**. Expanding a card shows its hunks as a color-only
diff; each hunk has hover actions to open it at that line, **Keep** it or
**Revert** it. Actions are disabled while a run is active because the backend
refuses to review a moving snapshot. The command palette's **Show this
conversation's changes** focuses the card. Keyboard review shortcuts follow the
agent panel: `Alt+Y` or `Ctrl+Alt+Y` keeps the focused hunk or file,
`Ctrl+Alt+X` rejects it, `Alt+Shift+Y` keeps every file, `Alt+Shift+Z` rejects
every file (after the usual confirmation) and `Alt+Shift+U` undoes the last
reject. `Ctrl+Alt+Z` rejects while the review panel has focus and otherwise
keeps its existing focus-mode role, so the reject key cannot shadow focus mode.

Keeping a file or hunk marks it reviewed and leaves the bytes alone, so it
drops out of the card while the explorer keeps its changed colour. Reverting
restores that part from the pre-session snapshot. A file changed after the
agent is refused with `409` rather than overwritten, and reverting a hunk
matches its current side exactly, so a manual edit is never discarded. The
backend keeps a bounded reject-undo stack beside the session snapshots (without
leaving `*.orig` files behind), so **Undo reject** / `Alt+Shift+U` restores the
last rejected file, hunk or bulk revert and its review entry; it refuses with
`409` if the file changed after the reject.

Open a changed file to review it inline: the viewer keeps the actual file
content and editing behaviour rather than replacing it with a unified diff. A
virtualised layer behind the syntax text paints full-row forest-green
backgrounds behind added lines, full-row red backgrounds at removed-line
anchors (modified lines keep their green row and gain a red edge), and a
word-level green highlight over the rewritten spans of replaced lines; the
editor gutter is tinted to match. No `+`/`-` markers or diff text are injected
into the file. Reverting the last hunk clears the change from the pending list;
keeping every hunk marks the file accepted. A diff larger than the review limit
is marked **truncated**; keep or revert the whole file then, because the stored
hunk indices cannot cover the omitted tail.

Agent-panel diffs are color-only: no line numbers, no `+`/`-` gutter markers and
no visible hunk or file headers. Additions and deletions are communicated by
subtle full-row background tints behind syntax-highlighted code, with paired
removed/added lines also marking differing tokens. The exact colours come from
the One Light (default) and One Dark themes: added rows tint `#2e9e48` at 16%
(light) or 12% (dark) and deleted rows tint `#78081a` at 16% or 12%; paired
removed/added lines highlight differing tokens with
`version_control_word_deleted` (`#f85149cc` light, `#78081bcc` dark) and
`version_control_word_added` (`#2ea04859`), and the compact diff card header
uses the `+added`/`−removed` stats colours `#27a657` and `#e06c76`. Tool cards use
the matching surfaces: editor background `#fafafa` (light) or `#282c33`
(dark), card border `#c9c9cacc` or `#464b57cc`, terminal border `#c9c9ca99` or
`#464b5799` and header background `#e6e6e7` or `#313741`. Expanding a
file-changing card shows the bare color-only diff directly under the card
header, a bottom-left Input and Result icon dropdown pair (with exact JSON on
demand) and the surrounding context rows so a reader can see where the edit
landed without opening the file. The same diff view is used in the on-demand
review dialog. Review metadata loads with a bounded timeout and request token:
a slow or stale reply is discarded, a timeout or failure clears the loader and
offers **Retry**, and the diff stored on the session is rendered immediately so
the panel can never stay pinned on a loading state.

---

## Sessions and runs

A session is one conversation with the agent. Each user message starts a run in
that session; the previous model messages are reused, so follow-ups keep context.
A session records the canonical transcript, model messages, plan, pinned context
and change manifest in `agent-workspace/ide/sessions/<session-id>.json`.

Conversations support the full lifecycle from the agent panel: create, rename,
pin to the top, duplicate (a fork that keeps the transcript but starts with no
change snapshots), copy the whole conversation as Markdown to the clipboard,
export it as a `.md` file and delete. Copy and export produce a concise
transcript by default: one line per tool with status, target and elapsed time,
consecutive read-only exploration calls grouped under **Exploration**, fenced
`diff` blocks for edits, check summaries for `code.verify`, inline image links
for visual results and collapsed thinking omitted; the **Open Thread as
Markdown** dialog has a **Full log** toggle that includes raw tool JSON and
thinking. Unverified auto-closed plan steps are marked `(unverified)`.
Each conversation allows one active run, while separate conversations—including
several in the same workspace opened from different agent tabs—run concurrently.
Rename and pin use `PATCH /api/ide/sessions/{id}`; duplicate uses
`POST /api/ide/sessions/{id}/duplicate`.

### Queue, steer and edit a turn

While a run is active the message editor's send button switches to queueing
(icon-only, with **Queue** as its tooltip and accessible name) and a **Stop**
button appears beside it. Queued messages and
their images wait above the composer in a collapsible **N Queued Messages**
block with **Clear All**; the next message is marked and each row has a **Steer**
toggle, **Edit**, **Remove** and **Send Now**. **Steer** sends a queued message to
the live run, which appends it as a user turn at the top of the next model
iteration (not mid-stream). The transcript marks that turn as `steering`, and the
queue row disappears when the `user_message` event arrives. A row that has been
steered is locked from Edit and Remove: the backend already holds the message
and will deliver it at the next step, so only the run can consume or discard it.
**Send Now** interrupts the current run and sends that row as soon as the run
stops; anything still queued when a run ends is sent as the next turn. Editing a
queued row removes it from the queue and moves it into the composer, appending
to any existing draft; pressing `Up` in an empty composer restores the last
queued message. `Ctrl+Alt+Shift+Enter` sends the next queued message now,
`Ctrl+Shift+Backspace` removes the first, `Ctrl+Alt+E` edits the first,
`Ctrl+Alt+S` steers the current run with the first and `Ctrl+Alt+Backspace`
clears all removable queued messages.

The composer keeps **Send** disabled until there is text and while a request is
starting, so a double click cannot open two runs. The expand button or
`Shift+Alt+Escape` turns the message editor into a tall editor over the lower
part of the panel; `Enter` sends, `Shift+Enter` inserts a newline, `Ctrl+Enter`
sends and follows the agent's reads and edits, and `Ctrl+Shift+Enter` interrupts and sends now.
With no project open the task
box, model, mode, context and **Send** controls are disabled and the panel shows
an empty state; closing the last project also clears its queued messages,
attachments and plan from the panel.

Every user message has **Edit and resend**: the message bubble turns into an
inline editor (`Enter` resends, `Shift+Enter` adds a line, `Escape` or
**Cancel** restores the bubble), the turn and everything after it are dropped,
and a new run starts with `rewind_to`. Assistant and tool messages from the
dropped turns are not sent to the model again. The boundary is counted from the
newest saved turn, so it stays exact after old history was trimmed or replaced
by a consolidation recap; when the edit point predates the retained window, the
whole window and its recap are dropped rather than leaking newer turns into the
request.

The composer offers slash-command completion when the draft starts with `/`:
`/compact` consolidates older turns into a recap, `/new` starts a new thread,
`/summary` continues from a recap and `/help` opens the shortcut reference.
Arrow keys choose, `Enter` or `Tab` runs the command and `Escape` closes the
menu; unknown slash text is still sent as an ordinary prompt. When the context
estimate reaches the auto-compact threshold (or the budget reports a danger or
warning condition), a dismissible banner opens above the composer with
**Compact now**, **New from summary** and a per-session dismissal that returns
only after the context grows into a higher bracket.

Composer navigation mirrors an editor agent panel: `Ctrl+Alt+PageUp`/`PageDown`
scroll a screen, `Ctrl+Alt+Shift+PageUp`/`PageDown` jump between user messages,
`Ctrl+Alt+Home`/`End` jump to the ends and `Ctrl+Alt+Up`/`Down` step a line.
`Ctrl+Alt+M` (and `Ctrl+Alt+Shift+M` backward) cycles the agent mode,
`Ctrl+Alt+L`/`Ctrl+Alt+Shift+L` cycles models, `Ctrl+Alt+R`/`Ctrl+Alt+Shift+R`
cycles reasoning effort and `Ctrl+Alt+F` toggles fast mode. An empty thread uses
an expanded, centred empty state, and the thinking header reveals its disclosure
icon on hover or keyboard focus.

### Threads, titles and history

**Threads** (`Ctrl+Alt+J`) is the global switcher: it groups conversations by
project, searches titles and previews, and can show archived threads. The clock
button in the agent header opens recent threads for the current project, with a
search entry, **New thread** and **All conversations**; the composer's task box
shows **Message the agent...** until a draft is typed. The
conversation menu can rename, pin, duplicate, archive or restore a thread, and
`Ctrl+Alt+[` / `Ctrl+Alt+]` switch to the previous or next recent conversation
in the current project. The panel title edits inline: hover or focus the pencil next to it, or double-click
the title; Enter or blur saves via `PATCH /api/ide/sessions/{id}`, Escape
cancels, and an empty value restores the previous title. **Open Thread as
Markdown** shows the thread in a dialog with copy, download and a **Full log**
toggle between the concise transcript (grouped exploration, tool lines, diffs,
check summaries and image links) and the raw tool JSON with collapsed thinking.
The first completed turn asks the selected model for a short title; **Regenerate
Thread Title** runs that request again, and **New from summary** starts a new thread seeded
with a deterministic recap of the current one. The recap is injected into the
first task only and then cleared.

### Notifications and wake lock

**More → Notifications and focus** controls desktop notifications, the optional
done sound and the screen wake lock. Notifications are shown when the tab is in
the background or the window is unfocused, and require browser permission; the
sound also plays when the tab is visible. The wake lock is requested while a run
is active and released when it finishes; a browser that forbids either falls
back silently.

### Images, effort and delegated work

**Attach files** accepts up to eight attachments by picker, paste or drag-and-drop:
PNG, JPEG, WebP or GIF images (4 MB each, 8 MB total) and UTF-8 text or code
files (512 KB each, 1,000,000 characters total). Images travel as OpenAI-style
`image_url` content parts: OpenAI-compatible, Anthropic and Ollama backends
convert them to their native image blocks. Text files travel as clearly named
`<attached-file>` text parts. Local Mariana and Transformers runtimes receive the
text plus an `[N attached image]` note, because their chat templates take text
only. The newest image message stays native in the model history; earlier image
turns are sent as a short `[N earlier attached image]` note, so a long
conversation does not upload every screenshot on every turn. When the selected
model's catalog entry lacks `capabilities.images` and an image is attached, the
composer shows a notice that the model cannot view images directly, names
`image.inspect` as the fallback and points to configuring a vision endpoint.

The composer's **effort** select and **fast** toggle send `reasoning_effort`
(plus `effort`) and `speed` (plus `fast`) when the provider supports those
controls; an unsupported value is dropped by the provider adapter.

Agent teams use one tool, `agent.swarm`. Passing one task (or a one-item
`tasks` list) delegates that focused subtask to a single worker and returns its
answer and changed files to the parent, without leader planning or synthesis.
Passing several tasks starts a leader-planned team that works in parallel,
exchanges messages, shares a blackboard, reviews and revises the work, and
returns one synthesised answer. Member objects can set `description`, `model`,
`effort`, `fast` and `deny_tools` per worker; the call-level `model`, `effort`
and `fast` are the defaults. Swarm members cannot call `agent.swarm`, so
recursion is bounded. There is no separate subagent tool or setting.

The model picker lists every catalog chat model, including saved endpoints. The
**providers** button beside it opens the shared provider flow: add an
OpenAI-compatible, Ollama or Anthropic endpoint, manage saved endpoints, or
refresh the catalog. The same dialog is used by Agents and the Models view,
so an external API added anywhere appears in every model picker. Selecting a
fetched model fills its best-known context window, output limit, reasoning
effort and capability flags automatically; those settings can also be edited or
supplied through the endpoint API.

A run streams server-sent events:

| Event | Meaning |
|---|---|
| `run_started` | Model, mode and the granted tools; also `prompt` (the task text for the 3D Agents view), `effort`, `fast`, `auto_continue`, `autonomous`, `max_steps`, `max_seconds` and the attachment count. |
| `assistant_start`, `assistant_delta`, `reasoning_delta`, `assistant_end` | Model output as it arrives. |
| `user_message` | A steering message was appended to the conversation; `steering` is true. |
| `tool_call`, `tool_result` | One tool, including `change` for writes. `tool_result` also carries `elapsed` (seconds), a `stopped` flag for a command stopped by the user, and an inline `preview` (`data_url`, `path`, `width`, `height`) for visual tools; the IDE shows a live mm:ss timer while the call is running. |
| `tool_preview` | A write or edit will change a file; carries `call`, `tool`, `path`, `existed`, `added`, `removed`, `diff`, `line`, `truncated` and `preview: true` before the write lands so the tool card can show the pending diff. |
| `tool_stop` | A running tool command was asked to stop; carries `call`. `tool_result` follows with `stopped: true` and any output collected so far. |
| `plan` | The normalized plan list. The completion event keeps the message `Plan completed` and lists any auto-closed steps in `unverified` when the run had no supporting tool evidence. |
| `step_budget` | Step-budget progress for the sticky run strip: `iteration`, `limit`, `extensions`, `auto_continues`, `autonomous`, `auto_continue`, `elapsed`; extensions add `extended`, `extended_by` and `reason` (`autonomous`, `progress` or `auto_continue`), and exhaustion sets `exhausted` (and `timed_out` when the time budget ran out). |
| `file_changed` | A file was written; payload has `path`, `existed` (false for a file the conversation created), `added`, `removed`, `diff`, `line` (first changed new-file line), `deleted` and `tracked`. |
| `context_consolidated` | Older turns became a recap; payload has before/after token counts, percent, cause and the `recap` text with the working set. |
| `budget` | Live context usage after a tool round: `used_tokens`, `context_window`, `percent` and `remaining_tokens`, reported in the run's token `unit`. |
| `permission_request`, `permission_resolved` | A confirm-gated tool call is waiting for approval; the resolution carries `decision` (`allow`, `allow_thread` or `deny`). The dialog uses the pair, so replaying a saved log cannot re-open an answered request. |
| `elicitation_request`, `elicitation_resolved` | `ask_user` asked a structured question; the resolution says whether it was answered. An unanswered question is declined or timed out. |
| `swarm_start`, `swarm_plan`, `swarm_leader`, `swarm_round`, `swarm_agent_start`, `swarm_agent_step`, `swarm_agent_delta`, `swarm_agent_status`, `swarm_agent_tool`, `swarm_agent_end`, `swarm_message`, `swarm_memory`, `swarm_review`, `swarm_context`, `swarm_mission`, `swarm_end` | Swarm progress; every event carries `swarm`, `round`, `phase` and, when it concerns one member, `agent`. `swarm_context` carries the grant or denial and the current pool snapshot. `swarm_mission` carries the bounded graph, todolist, progress, criteria, activity timeline and trace statistics. |
| `log` | Status or a recoverable warning. |
| `run_completed`, `run_failed`, `run_cancelled` | Terminal state; `output` is the final answer. |

A run's event log ends at its `run_<status>` event. Progress reported by a
worker after completion or cancellation is ignored, so snapshots, counters and
`?since=` replays cannot grow past the terminal event.

`assistant_end` carries the round's `reasoning`, `finish_reason` and the
`empty`, `truncated` and `retrying` flags, so a client can distinguish a
reasoning-only placeholder from a real answer.

The session is checkpointed every five seconds and immediately after a write, a
plan update or a consolidation, so a crash keeps the model messages and
transcript up to the last checkpoint. If the page reloads during a run, the
session reports `active_run_id` and `last_event_seq`; the view renders the
checkpointed transcript and reconnects with `?since=<last_event_seq>`, so tool
cards are neither lost nor duplicated.

---

## HTTP API

All routes are loopback-only and follow Studio's error contract
(`{"error", "code"}`).

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/ide` | Discovery: workspaces, modes, tools, limits, shell availability and a secret-free `visual` block (display, capture tools, Pillow/OCR and whether vision is configured). |
| `GET` | `/api/ide/spec` | This document as markdown. |
| `GET` | `/api/ide/workspaces` | List workspaces. |
| `POST` | `/api/ide/workspaces` | Create (`name`, optional `source`, `template`). |
| `GET` | `/api/ide/workspaces/{id}` | One workspace with file, byte and language counts. |
| `DELETE` | `/api/ide/workspaces/{id}` | Delete a workspace, its sessions, runs and snapshots. |
| `GET` | `/api/ide/workspaces/{id}/tree` | Project tree; `path` and `depth=1` list one folder lazily. |
| `GET` | `/api/ide/workspaces/{id}/changes?since=` | Paths changed on disk after `since`; `reset` asks for a tree and clean-tab reload, `ready` is false during the first scan. |
| `GET` | `/api/ide/workspaces/{id}/files?query=&limit=` | File and folder name lookup for filters and @-mentions. |
| `GET` | `/api/ide/workspaces/{id}/file?path=` | Read a file and its version; `start` and `limit` read a line range. |
| `GET` | `/api/ide/workspaces/{id}/preview?path=` | Metadata plus a source, image, hex or structured document preview for any file, including binary; `start`/`limit` apply to text. Document responses carry `render: "document"` and a normalised `document` block model (`blocks`, `outline`, `editable`, pages/slides/sheet data) with a version for saving. |
| `PUT` | `/api/ide/workspaces/{id}/document` | Save an accepted document preview `{path, data_url, expected_version}`; checks the version, writes atomically and returns the refreshed preview. |
| `POST` | `/api/documents/inspect` | Parse an uploaded document `{name, mime?, data_url}` into the same normalised preview model. |
| `POST` | `/api/documents/edit` | Server-sent `start`/`delta`/`done` events for a marked-area edit `{kind: "document"|"mermaid", model, instruction, selection, source}`; `source` is a data URL, Mermaid text, or a workspace file reference. Returns the updated preview bytes for acceptance and never writes the file itself. |
| `GET` | `/api/ide/workspaces/{id}/skills` | Workspace and user skills the coding agent can load. |
| `GET` | `/api/ide/workspaces/{id}/skills/{name}` | One skill with its editable instructions. |
| `POST` | `/api/ide/workspaces/{id}/skills` | Create `{id?, name, description?, instructions, scope?}`. |
| `PUT` | `/api/ide/workspaces/{id}/skills/{name}` | Update `{name?, description?, instructions}`. |
| `DELETE` | `/api/ide/workspaces/{id}/skills/{name}` | Delete one skill directory. |
| `PUT` | `/api/ide/workspaces/{id}/file` | Save `{path, content, version, force?}`. |
| `DELETE` | `/api/ide/workspaces/{id}/file?path=` | Delete a file. |
| `POST` | `/api/ide/workspaces/{id}/folder` | Create `{path}`. |
| `DELETE` | `/api/ide/workspaces/{id}/folder?path=` | Delete a folder and its contents. |
| `POST` | `/api/ide/workspaces/{id}/move` | Rename or move `{from, to}`. |
| `GET` | `/api/ide/workspaces/{id}/settings` | Hidden paths and default pinned context. |
| `PUT` | `/api/ide/workspaces/{id}/settings` | Replace `{excluded, context}` rules. |
| `POST` | `/api/ide/workspaces/{id}/context` | Preview pinned files and the full next-request budget; accepts `context`, `active_file`, `context_files`, `model`, `mode`, `session_id`, `profile`, `message` and `refresh` (force a fresh model-window lookup). |
| `GET` | `/api/ide/workspaces/{id}/memory` | Hierarchical workspace memory with source, layer, importance and anchors. |
| `DELETE` | `/api/ide/workspaces/{id}/memory/{item_id}` | Forget one memory item. |
| `DELETE` | `/api/ide/workspaces/{id}/memory` | Forget every item for this workspace. |
| `GET` | `/api/ide/worktrees?workspace=` | Delegation worktrees, newest first. |
| `POST` | `/api/ide/workspaces/{id}/worktrees` | Create `{label?}` detached Git worktree and return `{worktree, workspace}`. |
| `DELETE` | `/api/ide/worktrees/{id}?force=` | Remove a worktree; `force=1` discards uncommitted work. |
| `GET` | `/api/ide/voice` | Transcription backend, fallbacks, install hint, recording limits and privacy note. |
| `POST` | `/api/ide/voice/transcribe` | Start a transcription job for `{audio, format, language?, model?}`; follow `GET /api/jobs/{id}`. |
| `POST` | `/api/ide/voice/install` | Install the fixed `voice` requirement group (`faster-whisper`) as a background job. |
| `POST` | `/api/ide/workspaces/{id}/search` | `{query, regex?, case_sensitive?, include?, max_results?}`. |
| `POST` | `/api/ide/workspaces/{id}/diagnostics` | `{path?}` project checks. |
| `POST` | `/api/ide/workspaces/{id}/terminal` | Server-sent `start`/`output`/`done` events for `{command, cwd?, timeout?}`; same shell opt-in as the panel. |
| `POST` | `/api/ide/workspaces/{id}/terminal/suggest` | Turn `{prompt, cwd?, history?, model?}` into one command for review; nothing is executed. |
| `GET` | `/api/ide/workspaces/{id}/sessions` | Conversation summaries, pinned first; `?archived=1` includes history. |
| `GET` | `/api/ide/threads?query=&archived=&limit=` | Threads across every project, with `workspace_name`; omit `archived` for both. |
| `POST` | `/api/ide/workspaces/{id}/runs` | Start a turn: `{message, session_id?, mode?, model?, profile?, active_file?, context?, max_steps?, max_seconds?, auto_continue?, autonomous?, effort?, fast?, attachments?, rewind_to?}`. |
| `GET` | `/api/ide/runs/{run_id}` | Run snapshot and events after `since`. |
| `GET` | `/api/ide/runs/{run_id}/events` | Server-sent events. |
| `POST` | `/api/ide/runs/{run_id}/steer` | Queue `{message}` for the next model iteration of a live run. |
| `POST` | `/api/ide/runs/{run_id}/permission` | Answer `{request_id, decision}` (`allow`, `deny` or `allow_thread`) for a tool awaiting approval. |
| `POST` | `/api/ide/runs/{run_id}/elicitation` | Answer `{request_id, answer}` for an `ask_user` question. |
| `POST` | `/api/ide/runs/{run_id}/cancel` | Stop after the current tool. |
| `POST` | `/api/ide/runs/{run_id}/stop-after-step` | Finish the current step and stop at the next step boundary; returns `{stop_after_step, run}`. |
| `POST` | `/api/ide/runs/{run_id}/autonomous` | Switch a live run to autonomous mode without starting a new turn. |
| `POST` | `/api/ide/runs/{run_id}/tools/{call_id}/stop` | Stop one running tool command and keep its partial output; the run continues. |
| `GET` | `/api/ide/sessions/{session_id}` | Transcript, plan, context, settings, summary and changes. |
| `PATCH` | `/api/ide/sessions/{session_id}` | Rename `{title}`, pin `{pinned}`, archive `{archived}` or update `{context}`. |
| `POST` | `/api/ide/sessions/{session_id}/title` | Regenerate the title with `{model?}`; falls back to the current title on failure or an empty reply. |
| `POST` | `/api/ide/sessions/{session_id}/continue` | Create a new thread seeded with a recap of this conversation. |
| `POST` | `/api/ide/sessions/{session_id}/resume` | Resume an interrupted conversation (preserves `autonomous`); accepts optional `{message, autonomous?}`. |
| `POST` | `/api/ide/sessions/{session_id}/duplicate` | Fork a conversation. |
| `GET` | `/api/ide/sessions/{session_id}/review` | Pending changes with `existed`, hunks, added lines, removed-line anchors and word-level added spans. |
| `POST` | `/api/ide/sessions/{session_id}/changes/keep` | Mark `{path}` reviewed without changing the file. |
| `POST` | `/api/ide/sessions/{session_id}/changes/revert` | Restore `{path}` from its pre-session snapshot. |
| `POST` | `/api/ide/sessions/{session_id}/changes/undo-reject` | Undo the latest rejected file, hunk or bulk revert and return the restored review. |
| `POST` | `/api/ide/sessions/{session_id}/changes/hunks` | `{path, action: keep|revert, hunks: [index, …]}` for one hunk at a time. |
| `POST` | `/api/ide/sessions/{session_id}/consolidate` | Replace older turns with a recap; accepts optional `{model}`. |
| `DELETE` | `/api/ide/sessions/{session_id}` | Delete a session, its saved runs and snapshots. |
| `POST` | `/api/ide/sessions/{session_id}/revert` | Restore pre-session files. |

Example:

```bash
BASE=http://127.0.0.1:8765
WS=$(curl -s -X POST $BASE/api/ide/workspaces \
  -H 'Content-Type: application/json' \
  -d '{"name":"demo","template":"python"}' | jq -r .workspace.id)

RUN=$(curl -s -X POST $BASE/api/ide/workspaces/$WS/runs \
  -H 'Content-Type: application/json' \
  -d '{"message":"Add a farewell function and a test","mode":"edit"}' | jq -r .run.id)

curl -sN $BASE/api/ide/runs/$RUN/events
```

---

## Security

- Workspaces and snapshots live under `agent-workspace/ide/`; no route writes
  outside that tree.
- The agent cannot reach the manifest, ignored dependency folders or paths
  outside its workspace.
- Hidden paths are a context rule, not a security boundary: the explorer, map,
  search and agent listings omit them, and a pinned context never reads them,
  but an explicit `file.read` for that path still works for the person driving
  the agent.
- Shell access remains a process-wide opt-in (`MARIANA_AGENT_ALLOW_SHELL=1`);
  the IDE cannot grant it per session.
- A swarm is read-only in Ask mode. In Edit and Auto its member tools come from
  the parent mode, and file-tool writes are serialized and snapshotted. The
  runtime enforces each member's write scope; shell access is process-wide and
  shell edits are outside the snapshot history. IPC is run-scoped with fixed
  recipients, size and quota limits; messages never become tool calls.
- `sqlite.query` is always read-only in the IDE: a model cannot enable writes,
  and `ATTACH` is denied. Use the agent designer's ability config when a visual
  agent needs a writable database.
- `git.inspect` runs fixed read-only Git commands with external diffs, text
  conversion, pager and fsmonitor disabled. It does not accept a shell string.
- Skills are `SKILL.md` instruction packs discovered in the workspace's
  `.agents/skills`, the user's `~/.agents/skills` and Studio's managed
  `agent-workspace/skills` (the Skills marketplace installs here). The coding
  agent chooses which relevant skills to load; there is no manual apply step.
  Up to 24 skills are listed by id, name and description in the prompt. Above
  that, Studio builds a metadata-only search graph (BM25 over ids, names,
  descriptions and front-matter tags) and puts a bounded index in the prompt;
  the model calls `skill.search` and then `skill.read` for the ids that fit, so
  10,000 skills cost a small index instead of 10,000 bodies. The graph is cached
  in memory and in `agent-workspace/skills/.graph.json`, and is rebuilt when a
  skill file changes. The skills popup creates, edits and deletes workspace or
  user skills through explicit CRUD routes. Only metadata enters the prompt
  until the model calls `skill.read`; nothing from a skill is executed, and
  symlinked files are skipped. Skill files are not rejected or hidden by a
  character cap: large skills are listed, editable and returned in pages with
  `next_start`, so the model's context window decides how much it loads. The
  Skills workspace adds an open-source catalog with a model-backed security
  review before load; see `docs/skills-marketplace.md`.
- The preview route resolves workspace paths with the same sandbox as the
  editor. Binary files are read-only, image data URLs are size-capped, and HTML
  or SVG is shown as an image rather than executed as a document. Document
  previews use bounded standard-library parsers (ZIP entry limits, page/block
  limits, image budgets); accepted document edits re-check the file version
  before an atomic write, and only supported document extensions can use the
  document save route.
- The agent has no HTTP tool by default. Give it a URL-reading ability by
  building an AML agent if a task needs the web, and review the policy first.
- Importing a folder copies its files into the workspace, including dotfiles
  such as `.env`; the agent can read every text file there. Remove secrets before
  importing. `AGENTS.md` and `.mariana-ide.md` are fed to the agent as project
  instructions, so review them after importing an unfamiliar project.
- Export a file or copy a session before deleting a workspace; deletion removes
  sessions, saved runs and snapshots too.

---

## MCP, ACP and team rooms

Started MCP servers contribute tools named `mcp:<server>:<tool>` to every mode;
ACP agents contribute `acp.prompt`. Both go through the normal tool permission
policy, snapshot path and bounded observations. Start and stop them in Settings →
MCP & ACP; the IDE menu links there. See `docs/integrations.md`.

The **Team** toolbar button (`Ctrl+Alt+T`) opens a room panel docked below the
editor or beside it, with the same resize, side, size-preset and hide controls as
the other panels. It provides presence, chat, microphone/camera/screen sharing
over WebRTC and VNC/RDP viewer launching. See `docs/team.md` for limits and the
cross-OS story.

---

## Operations tools

The IDE shares the agent operations services documented in
`docs/agent-operations.md`: wrapped observations with recoverable `spill.read`,
captured traffic (`traffic.*`), persistent interactive shells (`shell.*`), side
questions driven by the frozen context snapshot, `mission.list`/`mission.expand`/
`mission.restore` for archives, scoped lessons, custom `custom:<id>` and MCP
`mcp:<server>:<tool>` tools, and operator-triggered browser takeover explained by
`GET/POST /api/ide/browser/takeover`, `/handback` and `/profiles`.

## Extending the loop

To add a coding tool:

1. Add the ability to `ABILITY_TYPES` in `mariana/agents/aml.py` with typed
   `params`, a danger flag and a default config.
2. Implement the runner method in `mariana/agents/tools.py` (the dispatcher maps
   `a.b` to `a_b`). Keep paths inside `self.files`, enforce a size limit and
   write atomically.
3. Add the tool id to the relevant mode in `MODE_INFO` (`mariana/studio/ide.py`).
   Snapshot before write-like tools in `_WRITE_TOOLS`.
4. Update `mariana/agents/specs/AML.md` and this document.
5. Add a regression test in `tests/test_studio_ide.py` (and the AML tool tests)
   before using it on a real project.
