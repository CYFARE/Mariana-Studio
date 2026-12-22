# Frontend performance

The Studio frontend ships without a build step and without third-party
packages, so performance work targets the hot paths that run while a model is
streaming, while a chart is hovered, or while the IDE repaints. This note
records what was changed, the measured result on the reference machine, and the
rules a future change must keep.

## What was optimized

| Area | Change | Effect |
| --- | --- | --- |
| Live Markdown (`js/markdown.js`) | `stream()` caches normalised source lines and re-parses only from the start of the last top-level block. Finished blocks are reused as HTML; a full rebuild happens only when text is edited backwards. | A 142 KB streamed reply costs 0.23 ms per append tick instead of 4.3 ms for a full block pass (74 ticks; worst tick 0.95 ms). |
| Token estimate (`js/tokens.js`) | ASCII is counted by a single native scan; mixed text visits only non-ASCII runs; `bytes()` skips `TextEncoder` for ASCII. New `measure()`/`combine()` let a live meter accumulate counts per delta. | 1 MB of ASCII estimates in 0.52 ms instead of 3.87 ms. |
| Inline Markdown and escaping | `inline()` returns the input when it contains no Markdown marker or URL; `escapeHtml()` returns the original string when nothing needs escaping; normalisation skips the regex passes when no CR/NUL is present. | Plain prose avoids a dozen replace passes. |

| Reasoning sanitising (`js/agent-output.js`) | Exact-input LRU (32 entries, 64 KB cap) around the DSML/call-tag pipeline; a hit is a `Map` lookup. | Finished thought rows re-render without regex stacks. |
| Loss chart (`js/training-viz.js`) | Theme colours are cached per theme; the grid, lines and labels render into an offscreen base canvas; hover repaints blit the base and redraw markers on one animation frame; stage buttons, stat tiles and logs are updated in place; the best loss uses a loop instead of a spread. | Hover no longer re-decimates a run or resolves CSS; long log links are not re-joined when the tail is unchanged. |
| Highlighter (`js/highlight.js`) | The generic scanner uses typed-array character-class tables for whitespace, operators, word characters and identifier starts, guarded first-character sets for strings and comments, direct identifier scanning, and code-unit string terminators. | Removes per-character regex tests and per-word sticky regexes while producing identical token ranges. |
| Agent graph (`js/agent-graph.js`) | Tool input/output JSON is fully stringified only when small; a large payload is summarised from its top-level keys because the label keeps 260 characters. | A huge tool result no longer costs a full serialisation per label. |
| Shared primitives (`js/dom.js`, `js/ui.js`, `js/format.js`) | `h()` iterates own keys instead of allocating entry pairs; meters and progress bars skip identical ARIA, class and width writes; integer counts group digits without the ICU formatter. | Less churn on live dashboard ticks, tables and large renders. |
| DOM construction (`js/dom.js`) | Nested children are flattened into bounded batches of 128 and passed to one native `append()` per batch; single children keep a direct fast path. Attribute and style keys use indexed loops, and the CSSOM declaration is reused. | The Node DOM-stub benchmark dropped from 112.6 to 87.6 ms for 40,000 nested elements, from 642.4 to 409.0 ms for 2,000 appends of 1,000 children, and from 37.7 to 21.7 ms for 100,000 four-property style updates. The append workload makes 16,000 append calls instead of 2,000,000. |
| Explorer tree index (`js/views/ide.js`) | A shared path-to-node `Map` answers `findNode` in O(1); lazy folder loads, directory refreshes, unloads and tree replacement keep it in sync. | Expanded-folder restore, watcher folder refreshes, drag/drop and reveal no longer walk the whole tree per lookup. |
| Syntax token cache (`js/views/ide.js`) | The bounded LRU keys sources directly and stores one token bucket per grammar instead of concatenating a large `grammar + source` key string. | Re-rendering a transcript reuses token ranges without copying the source for a cache key. |
| Streaming tool output (`js/views/ide.js`) | `paintToolLiveOutput` appends new chunks to the existing text node while the bounded output grows; it replaces the node only when output slides past its cap or resets. | Shell and verify output no longer rebuilds a multi-kilobyte text node on every stream tick. |
| Editor line index (`js/editor.js`) | `beforeinput` records the edited range before the browser applies it; the `input` handler validates it by length and caret and splices the line-start array with binary search. Newline edits splice the affected starts instead of rescanning the buffer; the old prefix/suffix diff remains the fallback for scripted value changes. | On a 510,885-character Python buffer, 200 typed characters take about 68 ms instead of 520–532 ms (~8×) and 200 backspaces about 70 ms instead of 456–491 ms. |
| Editor bracket matching and repaint (`js/editor.js`) | `matchBracket` jumps over long gaps with native `indexOf`/`lastIndexOf` and switches to a direct character scan in dense regions; lexer checkpoints are 16 lines apart; band, gutter, review and highlight transforms and status labels are written only when they change. | 100 bracket cursor moves across a 200,000-character span take 0.5–1 ms instead of 54–61 ms (dense bracket buffers stay at parity), and 300 scroll paints drop from about 77–78 ms to 68–72 ms. |
| Streaming preview and transcript follow (`js/views/ide.js`) | JSON tool-call preview classification remembers whether `"plan"` and `"final"` appeared and scans only the new tail; the preview text node is updated only when the state changes. Scroll follow coalesces a burst of stream events into one animation frame and one layout read; `updateJumpButton` reuses its metrics and the cached transcript user flag; open live tool output pins its scroll position once per frame. | 50 follow calls in one burst make 1 frame request and 1 layout read instead of 50; 20 JSON deltas make 3 placeholder writes and one thought finish. |
| Explorer window rows (`js/views/ide.js`) | Rendered tree rows are cached by node identity and visible state and reused across window repaints; selection toggles only rebuild changed rows; `renderTree` no longer paints the same restored range twice. | Scrolling the explorer reuses row buttons, icons and drag listeners instead of rebuilding every visible row. |
| Composer input (`js/views/ide.js`) | `@`-mention detection scans only the whitespace-delimited token before the caret; textarea height measurement is coalesced to one animation frame; send-button and budget-meter attributes are written only when they change. | Typing in a long draft no longer copies the draft prefix or forces repeated layout and attribute writes per keystroke. |
| Live token meter (`js/tokens.js`, `js/views/ide.js`) | `Studio.tokens.advance()` updates a cached measurement from only the appended or removed suffix and falls back to a full scan on mid-string edits, unit changes and split surrogate pairs; the composer keeps that cache per draft. | Keystroke updates no longer re-scan the whole draft to refresh the context meter. |
| Document viewer (`js/documents.js`) | Block, cell, text and Mermaid selection changes toggle highlight classes in place instead of rebuilding the document stage; `plainText()` tracks length incrementally; table/sheet width loops replace spread/map arrays and rows append in bounded batches. | Selecting an area no longer re-renders the document DOM, and large tables/sheets avoid quadratic joins and hundreds of per-row append calls. |
| Agents designer (`js/views/agents.js`) | Searchable node text is cached per node and `docVersion`; a shared node index answers `nearestEdge`/`edgeMidpoint`; status and selection-toolbar rebuilds skip identical signatures; the minimap allocates its backing store through `Studio.canvasScale`. | Repeated find keystrokes, drags and status updates avoid JSON serialisation, map rebuilds and unchanged DOM churn; the minimap respects the shared canvas pixel budget. |
| Paused 3D graph (`js/agent-graph.js`) | A paused, settled frame short-circuits before metric, cache and camera work when nothing is dirty or moving. | An idle paused graph on a background/side panel stops doing per-frame simulation and layout work. |
| Streaming terminal and assistant (`js/views/ide.js`, `js/workbench.js`) | Terminal output appends to the trailing text node and coalesces its `scrollHeight`/scroll follow into one animation frame; assistant deltas append only the new tail to one text node and scroll the transcript directly. | Long command output and streamed replies no longer rebuild the full string/DOM or walk ancestors with `scrollIntoView` per chunk. |
| Markdown escaping and shared primitives (`js/markdown.js`, `js/ui.js`, `js/split.js`, `js/sortable.js`) | Markdown escapes each line in place instead of joining and splitting the body again; live clocks skip identical text writes; split drags skip duplicate rounded paints; sortable drags precompute neighbour centres and drop per-frame filters/index lookups. | Removes large intermediate strings, unchanged DOM writes and repeated geometry allocations on hot render/scroll/drag paths. |
| Diff parsing and word diff (`js/agent-output.js`, `js/views/ide.js`) | Diff detection, stats and rows scan with `indexOf("\n")` and character codes instead of splitting every line and recompiling per-line regexes; `diffWordMarks` trims the common token prefix and suffix before the bounded LCS table; `diffSpanSegments` walks sorted boundaries with advancing token/range cursors instead of `Set` + `.find`/`.some` per boundary. | On a 4 MB, 120k-line diff, `diffStats` drops from 22.8 to 1.66 ms and `diffRows(…, 500)` from 1.72 to 0.075 ms; 120 word-diff pairs take 0.32 ms instead of 7.68 ms; 800 tokens × 200 ranges take 0.93 ms instead of 6.49 ms. |
| Explorer tree index maintenance and selection (`js/views/ide.js`) | Replacing or clearing a folder unindexes only that subtree instead of scanning the whole index map; `selectionNodes` and `pruneTreeSelection` look up the shared path index and filter rows once instead of rebuilding `byPath` or walking the tree. | Replacing children on a 10k-node tree drops from 0.49 to 0.043 ms. |
| Editor find, line ranges and paint (`js/editor.js`) | Literal case-sensitive find uses a native `indexOf` loop (metacharacters stay literal) instead of a regex; find ranges use a monotonic line cursor; indentation detection skips lines without leading whitespace; line painting advances one decoration cursor per segment. | Literal find over 1.75 MB takes 0.176 ms instead of 0.465 ms. |
| Markdown block classification (`js/markdown.js`) | First-non-space character guards skip impossible list, rule and setext regexes; table detection short-circuits dividers without a dash; list rendering uses the same guard. | 2 MB of plain Markdown renders in 12.96 ms instead of 22.6 ms; a 144 KB list takes 1.40 ms instead of 2.78 ms. |
| Flowchart parsing and rendering (`js/diagrams.js`) | Subgraph membership uses a `Set` per group instead of `nodeIds.includes`; subgraph boxes map layout nodes by id once instead of filtering the node list per group. | A 31 KB flowchart with a 1,200-node chain and 20 subgraphs parses in 1.83 ms instead of 17.25 ms and renders in 17.94 ms instead of 65.99 ms. |
| 3D graph labels, picking and stats (`js/agent-graph.js`) | Label collision boxes use a 128 px spatial hash; projected points cache visibility and pinned flags and edges cache bounds; hit tests use squared distances and reject by edge bounds; `stats()` memoizes until the model, filters or query change; `Math.hypot` is replaced with squared-distance arithmetic on the simulation and picking paths. | Hover hit-testing on a 180-node graph drops from 0.438 to 0.035 ms per call, and repeated `stats()` calls drop from 0.0367 to 0.000043 ms. |

## Measurement protocol

Measurements come from Node (`node .bench_frontend.mjs`-style harness) loading
the real modules through `vm`, on the reference machine. The Markdown stream
benchmark builds a 142 KB document of headings, paragraphs, lists and fenced
code, then calls `markdown.stream` with append-only prefixes in 2 KB steps; the
full-pass baseline calls `markdown.blocks` with the same prefixes. The token
benchmark estimates a 1 MB ASCII string and a 0.5 MB mixed-script string. The
DOM benchmark uses a counting DOM stub and reports the median of nine runs; it
measures JavaScript and append-call overhead with a constant-cost fake DOM. The
same stub runs stress workloads — 100,000 flat children, 20 appends of 50,000
children, 100,000 nested arrays, deep nesting and 1,000,000 style updates — and
checks that the batched path produces the same child totals as the per-child
path. On Node 26 a single 100,000-child append makes 782 native calls and takes
23.6 ms instead of 45.1 ms, 20 appends of 50,000 children take 219.1 ms instead
of 362.9 ms, 100,000 nested arrays take 18.3 ms instead of 47.0 ms, and 1,000,000
four-property style updates take 213.6 ms instead of 236.0 ms.

The editor benchmark loads `js/highlight.js` and `js/editor.js` in a Node `vm`
with the same fake DOM the asset tests use: a 510,885-character, 12,000-line
Python buffer, a 600 px viewport (about 40 visible lines), synthetic
`beforeinput` → `setRangeText` → `input` events, 200 typed characters, 200
backspaces, 300 scroll frames and 100 cursor moves beside a bracket across a
200,000-character gap. The IDE streaming benchmark loads `js/views/ide.js` with
a counting fake element and reports scroll-height reads, pending animation
frames, preview text writes and tree row identity; the backend IDE timings in
`docs/ide.md` use a synthetic workspace of 40 packages with 8,800 files on
Python 3.14.

The algorithm benchmarks load the real modules in Node `vm` and compare the
previous and current implementations on the same inputs: the diff corpus is a
4 MB, 120k-line unified diff (plus repeated word-diff pairs and token/range
segments), the Markdown corpus is 2 MB of plain blocks and a 144 KB list, the
flowchart corpus is a 31 KB graph with a 1,200-node chain and 20 subgraphs, and
the graph harness mounts 180 nodes and 179 edges with a recording 2D context.
Browser paint, layout and GPU time are not included. A change that improves a
Node micro-benchmark still has to be exercised in a browser before it is called
verified.

## Rules for future changes

- Keep the CSP: no inline script, style or event handler, and no raw hex outside
  `css/tokens.css`.
- `innerHTML` stays limited to `Studio.markdown.render()` output.
- A streaming optimization must produce the same block HTML as `render()`; the
  Node harness in `tests/test_studio_assets.py` checks assembly equality.
- Cache only immutable inputs or invalidate on the real event (theme, resize,
  edit). Bounded caches are preferred; never let a cache grow with the
  conversation.
- Prefer coalescing to one animation frame over drawing per input event.
- Build DOM trees with `Studio.h()` or `Studio.append()`; they filter empty
  children and flatten nested arrays into bounded 128-child native `append()`
  batches. Use `Studio.setStyle()` for CSSOM writes instead of style strings.
- A frontend helper change needs `python -m pytest tests/test_studio_assets.py`
  and `node --check` on every edited file.
- Tab reordering (`js/sortable.js`) caches item rectangles at drag start, changes
  only transforms while dragging (coalesced to one animation frame), mutates the
  DOM once on drop and reuses the shared FLIP settle. Keep new tab bars on
  `Studio.sortable` rather than adding per-view drag listeners.
- Selection-only changes toggle classes or attributes on existing elements; a full
  stage/panel rebuild is reserved for model, sheet or phase changes.
- Search and highlight caches key on immutable node/string identity or an explicit
  `docVersion`/document identity and are invalidated when that document changes;
  never let a search cache retain removed nodes.
- Terminal and streaming output appends to the trailing text node and coalesces
  layout/auto-scroll to one animation frame; a chunk must not force layout per
  event.
