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
| Chat live meter (`js/views/chat.js`) | The 250 ms clock reads accumulated ASCII/wide counts; the delta handler measures only the new chunk. | No full-reply rescan per clock tick. |
| Reasoning sanitising (`js/agent-output.js`) | Exact-input LRU (32 entries, 64 KB cap) around the DSML/call-tag pipeline; a hit is a `Map` lookup. | Finished thought rows re-render without regex stacks. |
| Loss chart (`js/training-viz.js`) | Theme colours are cached per theme; the grid, lines and labels render into an offscreen base canvas; hover repaints blit the base and redraw markers on one animation frame; stage buttons, stat tiles and logs are updated in place; the best loss uses a loop instead of a spread. | Hover no longer re-decimates a run or resolves CSS; long log links are not re-joined when the tail is unchanged. |
| Highlighter (`js/highlight.js`) | The generic scanner uses typed-array character-class tables for whitespace, operators, word characters and identifier starts, guarded first-character sets for strings and comments, direct identifier scanning, and code-unit string terminators. | Removes per-character regex tests and per-word sticky regexes while producing identical token ranges. |
| Agent graph (`js/agent-graph.js`) | Tool input/output JSON is fully stringified only when small; a large payload is summarised from its top-level keys because the label keeps 260 characters. | A huge tool result no longer costs a full serialisation per label. |
| Shared primitives (`js/dom.js`, `js/ui.js`, `js/format.js`) | `h()` iterates own keys instead of allocating entry pairs; meters and progress bars skip identical ARIA, class and width writes; integer counts group digits without the ICU formatter. | Less churn on live dashboard ticks, tables and large renders. |
| DOM construction (`js/dom.js`) | Nested children are flattened into bounded batches of 128 and passed to one native `append()` per batch; single children keep a direct fast path. Attribute and style keys use indexed loops, and the CSSOM declaration is reused. | The Node DOM-stub benchmark dropped from 112.6 to 87.6 ms for 40,000 nested elements, from 642.4 to 409.0 ms for 2,000 appends of 1,000 children, and from 37.7 to 21.7 ms for 100,000 four-property style updates. The append workload makes 16,000 append calls instead of 2,000,000. |
| Explorer tree index (`js/views/ide.js`) | A shared path-to-node `Map` answers `findNode` in O(1); lazy folder loads, directory refreshes, unloads and tree replacement keep it in sync. | Expanded-folder restore, watcher folder refreshes, drag/drop and reveal no longer walk the whole tree per lookup. |
| Syntax token cache (`js/views/ide.js`) | The bounded LRU keys sources directly and stores one token bucket per grammar instead of concatenating a large `grammar + source` key string. | Re-rendering a transcript reuses token ranges without copying the source for a cache key. |
| Streaming tool output (`js/views/ide.js`) | `paintToolLiveOutput` appends new chunks to the existing text node while the bounded output grows; it replaces the node only when output slides past its cap or resets. | Shell and verify output no longer rebuilds a multi-kilobyte text node on every stream tick. |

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
