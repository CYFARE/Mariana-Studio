# Large-swarm editing performance

When many agents edit a large codebase at once, **the bottleneck is not file I/O
and not the worker threads**. It is the CPU work a single edit used to trigger
synchronously after the bytes were already on disk: a whole-file `pyflakes`
pass, a second whole-file diff for the review pane, and cache invalidation that
flushed every other file's cached reads. This page records the measurements,
the fixes, and the algorithms that replaced those costs.

## How to reproduce

The benchmark is CPU-only, uses temporary workspaces under the system temporary
directory, and needs no model or GPU:

```bash
python scripts/swarm_edit_bench.py --mode all \
    --sizes 16384,131072,1048576 --repeats 3 \
    --batch-workers 8 --swarm-size 32768 --swarm-agents 16 --swarm-workers 8
```

`--mode` accepts `io`, `ide`, `batch`, `swarm` or `all`. `batch` runs the real
`_run_tool_batch` parallel-write path over disjoint files; `swarm` calls the
real `SwarmCoordinator._member_tool` with either a no-op executor (worker
framing overhead only) or the real `IdeService._swarm_executor`.

The numbers below were measured on one machine:

- Linux 7.4 (x86-64), 32 logical CPUs
- CPython 3.14.8 **free-threaded** build (`.venv-nogil`), `/tmp` on `tmpfs`
- warm page cache, medians of 3 runs unless noted, wall-clock Python timers
- 1 MiB Python source = about 30,000 small functions / 90,000 lines, generated
  deterministically by the benchmark

Because `/tmp` is `tmpfs`, the raw I/O rows are the fastest case for storage; on
a spinning or network filesystem the write portion grows, but it was still two
to three orders of magnitude smaller than the CPU work removed below.

## What the measurements showed (before)

| Path | Time | What dominated |
| --- | --- | --- |
| Raw atomic write + replace, 1 MiB | 0.19 ms | file I/O itself |
| Raw read, 1 MiB | 0.055 ms | file I/O itself |
| `difflib.unified_diff` over 1 MiB of lines | 10.6 ms | whole-file diff |
| Swarm worker framing, 16 agents, no-op executor | 6.0 ms wall; 0.58 ms median call | worker overhead is tiny |
| One `file.edit` on a 131 KiB `.py` | 144 ms | whole-file pyflakes (136 ms) |
| One `file.edit` on a 16 KiB `.py` | 19 ms | whole-file pyflakes (17 ms) |
| Parallel write batch, 8 disjoint 131 KiB `.py` files | **25,709 ms** | pyflakes contention, not I/O |
| Swarm, 16 agents × 32 KiB `.py`, 8 lanes | **15,258 ms wall; 7,208 ms median call** | same contention |

Two findings explained the gap:

1. **Every edit ran a full-file `pyflakes` pass synchronously** in
   `_execute_defined_tool` (via `code.diagnostics`), even when only one line
   changed. Cost grows linearly with file size: 15 ms at 16 KiB, 105 ms at
   131 KiB, ~940 ms at 1 MiB. `compile()` plus `ast.parse` was also paid twice
   per check.
2. **pyflakes 4.1.0 builds a new wrapper function for every annotation**
   (`in_annotation(Checker.handleNode)` inside
   `handle_annotation_always_deferred`, even for an empty return annotation).
   Each call runs `functools.wraps`, which writes function attributes. On this
   free-threaded CPython build, concurrent writes to function attributes
   degrade super-linearly: 8 threads checking 8 files of ~131 KiB took **25.5 s**
   versus ~0.9 s of total work sequentially. A 2-thread check was ~8× slower
   than one thread; 4 threads were ~68× slower. The interpreter made the swarm
   *slower* as lanes were added.

File writes, snapshots and worker bookkeeping were noise next to this.

## What changed

| Change | Where | Effect |
| --- | --- | --- |
| Reuse one cached pyflakes annotation wrapper instead of building one per annotation | `mariana/agents/tools.py` (`_install_pyflakes_fast_path`) | 8 concurrent 131 KiB checks: 25.5 s → 0.27 s (~90×); concurrent checks now scale with cores |
| Tiered automatic post-edit diagnostics: full syntax + pyflakes ≤ 64 KiB; incremental syntax-only above | `mariana/agents/tools.py`, `mariana/studio/ide.py` (`AUTO_DIAGNOSTIC_DEEP_BYTES`, `_auto_diagnostics`) | removes the 1 s/1 MiB pyflakes pass from the edit critical path; explicit `code.diagnostics` still runs it |
| Incremental top-level Python syntax checker | `mariana/agents/tools.py` (`quick_diagnostic_issues`, `_incremental_python_spans`) | after one full parse, an edit re-parses only the top-level blocks its changed line window touches: ~0.9 ms per edit on a 64 KiB/800-function module versus 11 ms full compile; 1 MiB warm edit 11–15 ms |
| Trimmed unified diff | `mariana/studio/review.py` (`unified_diff_lines`) | matches identical line prefix/suffix in 256-line C-level slices first, then runs `SequenceMatcher` only on the changed window; output stays `difflib.unified_diff`-compatible (hunks, line numbers, reversion) |
| Decoded pre-image cache per snapshot token | `mariana/studio/ide.py` (`_snapshot_text_cache`, `_cache_snapshot_text`) | repeated edits diff against memory instead of re-reading `.orig`; `_read_snapshot` is not called on later edits |
| Path/directory-scoped swarm result cache | `mariana/agents/swarm.py` (`_tool_scope`, `_scope_revision`, `_invalidate_tool_cache`) | a write to `src/a.py` invalidates `src/a.py`, ancestor directory listings and workspace-wide results, but keeps cached `file.read` results for every other file; unknown-target writes (shell, archive) still clear everything |
| Hot-cache keys carry the target path; invalidation is per path | `mariana/agents/hotcache.py` (`ToolHotCache.key`) | the cross-run read cache keeps other files after a write; a changed file misses through its signature |
| `DecodedText` line offsets via `accumulate(map(len, lines))` | `mariana/agents/hotcache.py` | ~10 ms → ~3.7 ms for 40,000 lines on every decode; the automatic syntax check bypasses it entirely |
| Fix pyflakes 4.x message collection | `mariana/agents/tools.py` (`_PyflakesCollector`) | `message.code` no longer exists in pyflakes 4; the old `AttributeError` was swallowed and silently hid every pyflakes warning in diagnostics |

### Incremental syntax correctness

`quick_diagnostic_issues` keeps the last valid parsed text and its top-level
statement line spans per absolute path. On an edit it:

1. Finds the changed line window by trimming the common line prefix and suffix.
2. Binary-searches the cached spans for the overlapping blocks.
3. Repairs both slice edges until they are real top-level boundaries in the new
   text (skipping blank and comment-only lines). This handles deleting a suite
   header so its body joins the previous block, inserting an indented line into
   the block above, and a decorator line left behind by a removed definition
   attaching to the next one.
4. Includes one following block so a moved decorator is re-parsed with its
   definition.
5. Parses only that slice with `ast.parse`, validates it with the AST semantic
   validator (so `return`/`nonlocal`/`await` placement errors are still
   caught), and splices the new spans in. Any unexpected shape, any slice
   syntax issue, or a partial future import falls back to a full parse so
   parser messages keep file-level line numbers and module context.

Empty cached text, syntax errors, and files changed out from under the cache
all fall back to a full parse. Tests compare the incremental checker against a
full parse over thousands of randomized mutations (including structural
insert/delete/decorator/indent/comment edits) and verify the cached spans match
a fresh `ast.parse`.

## After

Medians from the command above, same machine and workspace generator.

| Case | Before | After | Notes |
| --- | --- | --- | --- |
| Single `file.edit`, 16 KiB `.py` | 19.2 ms | 12.2 ms | small file still gets full syntax + pyflakes |
| Single `file.edit`, 131 KiB `.py` | 144 ms | **2.6 ms** warm (51.8 ms first edit) | first edit parses once; later edits are incremental |
| Single `file.edit`, 1 MiB `.py` | ~1.25 s (pyflakes 0.94 s + compile 0.3 s alone) | **14.8 ms** warm (365 ms first edit) | edit pipeline median of 3; preview 19.5 ms |
| Single `file.edit`, 1 MiB `.txt` | — | 9.7 ms | no diagnostics; diff + snapshot + write |
| Batch, 8 disjoint 16 KiB `.py` | 3,442 ms | **58 ms** cold / 33 ms warm | `_run_tool_batch`, 8 lanes |
| Batch, 8 disjoint 131 KiB `.py` | 25,709 ms | **217 ms** cold / 22 ms warm | 118× on the first write, ~1,160× once spans are cached |
| Batch, 8 disjoint 1 MiB `.py` | — | 1,095 ms cold / 80 ms warm | 8 MB of Python parsed/compiled once per file |
| Swarm, 16 agents × 32 KiB `.py`, 8 lanes | 15,258 ms wall; 7,208 ms median call | **129 ms wall; 60 ms median call** | 118× wall; worker no-op framing is 1.5 ms median |
| Swarm, 32 agents × 1 MiB `.py`, 8 lanes | — | 9.7 ms no-op vs 4.84 s real | cold: every distinct file pays its one full syntax parse; warm edits are ~15 ms |

The 16 KiB small-file case still runs the full pyflakes rules because the file
is below `AUTO_DIAGNOSTIC_DEEP_BYTES = 64 KiB`; only the cached-wrapper fix
applies there. Large files report `diagnostics.deep: false` with a note telling
the model to call `code.diagnostics` when it wants the full rule set. Explicit
`code.diagnostics` remains a complete check and now reports pyflakes warnings
correctly.

## Round 2: the remaining per-call costs

Once the edit critical path was fixed, profiling the *swarm loop itself* and
the read paths it feeds found three more costs that grow with the number of
agents and files:

| Path | Before | After | What dominated |
| --- | --- | --- | --- |
| `SwarmCoordinator._member_tool` with a 24 KiB JSON observation | 5.3–6.5 ms | **0.6–1.6 ms** | `compression.extract_anchors` scanned the whole encoded observation with the big case-insensitive `_ERROR` regex (3.8 ms by itself) and the lookbehind `_PATH`/`_FILE` patterns (~1.5 ms) |
| `_stats` + `_path_index` after one agent edit on an 8,000-file workspace | 7.8 ms + 14.8 ms re-walk per edit | **patched by size delta, no walk** | `_drop_workspace_caches` dropped both tree caches on every write, even when only one existing file's bytes changed |
| `file.search` (Python fallback, 8,000 files, absent query) | 273 ms cold; 82 ms warm | **93 ms cold; 34 ms warm** | `_walk_files` built a `Path` and called `relative_to`/`resolve` per file (20.7 ms), then every line was lowered in Python; full decode ran before knowing there was no match |
| `file.edit`, 16 KiB `.py` (full pyflakes) | 16.7 ms | **12.6 ms** | pyflakes deferred a no-op annotation handler for every unannotated argument/return and entered an empty `TypeScope` per function, then the module was parsed twice |

### Anchor extraction: linear token scan instead of whole-text regex
The compressor runs `extract_anchors` on every tool observation (and the same
observation is stored in the evidence index and context bank). The regex
`_ERROR` with `re.IGNORECASE` over a 21-branch alternation cost 3.8 ms on a
24 KB single-line JSON read result even when nothing matched. ASCII text now
checks lowercased substrings (`_has_error`); non-ASCII text keeps the regex so
Unicode case folding stays exact. Path and bare-file anchors are found by one
linear `[\w./-]+` token scan; candidates containing a dot are validated with
an anchored path match or the extension set, so the quadratic lookbehind scan
is gone. This also fixed two anchor bugs: `foo.json` is no longer truncated to
`foo.js` (nor `foo.hpp` to `foo.h`), and the identifier `obj.method` no longer
yields a false `obj.m` anchor. Lines longer than the 180-character anchor cap
are skipped before the error check because they cannot be stored verbatim.

### Tree caches: patch one entry instead of re-walking the project
When an agent edit rewrites an existing visible file, the file set and language
mix are unchanged; only that file's byte size changed. `_forget_workspace_caches`
now patches `_stats_cache` by the byte delta and replaces the single
`_path_index` entry by binary search, both copy-on-write under the lock so
concurrent readers keep a consistent snapshot. Creates, deletes, missing
snapshots, `.tmp`/manifest paths and truncated caches still drop or keep the
caches as appropriate; map/context caches and the written file's decoded read
are still invalidated.

### `file.search`: lean walk, whole-text literal scan, byte prefilter
`_walk_entries` uses `os.scandir` entries directly and yields `(path,
relative)` strings in the same sorted order as the old `Path` walk; the
`_walk_files` `Path` wrapper remains for compatibility. For a literal query
with no line-ending character, `_literal_match_lines` searches `decoded.text`
once in C and maps positions to line numbers with `bisect_right` over the
retained line offsets. Before decoding, an ASCII file is checked byte-wise for
an ASCII literal query: files with no match skip UTF-8 decode, SHA-256 and the
line table entirely. Non-ASCII case-insensitive text and regex queries fall
back to the exact per-line path. An 8,000-file walk dropped from 20.7 ms to
5.3 ms.

### pyflakes: one parse, no empty scopes
On Python 3.14 pyflakes defers every annotation (including the `None` entry
`LAMBDA` produces for unannotated arguments and returns) and enters an empty
`TypeScope` for each definition. The fast path skips `None` annotation
handlers, bypasses the no-op outer annotation context, and returns a shared
empty context manager when `type_params` is empty. `_diagnose_text` parses the
AST once, validates placement with the AST semantic validator (round 3), and
hands the tree to pyflakes through a thread-local instead of compiling the
module twice.

### Round 2 verification

- `tests/test_agents_compression.py`: whole-extension extraction, no identifier
  prefix anchors, scanning past long lines, oversized error lines, non-ASCII
  error lines, and exact small-input anchors.
- `tests/test_agents_tools.py`: literal search matches line-by-line results
  for case-sensitive, case-insensitive, CRLF, non-ASCII, repeated and
  newline-containing queries; existing walk order/symlink/deny tests still pass.
- `tests/test_studio_ide.py`: an agent edit patches stats and index without any
  workspace `scandir`, keeps the old snapshot unchanged, and a create still
  drops and rebuilds them.
- `tests/test_agents_tools.py` diagnostics tests: `_diagnose_text` matches the
  direct pyflakes path on annotated, generic and lambda code (including
  undefined type-parameter bounds) and returns the same syntax issue shape;
  the existing diagnostic cache and concurrent-wrapper checks still pass.

Run the focused suite with:

```bash
python -m pytest tests/test_agents_compression.py tests/test_agents_tools.py \
    tests/test_studio_review.py tests/test_studio_ide.py \
    tests/test_agents_swarm.py tests/test_agents_hotcache.py -q
```

## Round 3: workers, file I/O, or the diagnostics CPU path?

Scaling the swarm to 32 lanes on 64 KiB Python files made the bottleneck
visible: it was **neither file I/O nor the worker framework**. A no-op
executor stayed at 0.2–0.7 ms per member and a 1 MiB write costs ~0.18 ms;
the real executor grew to ~300 ms median at 32 lanes. The cost was the
post-edit diagnostics pass:

| Cost | Measurement | Why it hurt a swarm |
| --- | --- | --- |
| `compile(tree)` for compile-time SyntaxErrors | 32 threads on distinct 66 KiB trees: 189–262 ms wall, 67–201 ms median, **~1.3× speedup** vs serial | CPython's compiler does not scale under free-threading; every Python edit paid it |
| Pyflakes `Checker` reference cycles | 500 `_diagnose_text` calls with GC off left **4.4 M tracked objects / 1.4 GB RSS** | Every check left its AST + scopes for the cyclic GC, causing 100–200 ms stop-the-world spikes across agents |
| Cyclic GC during `ast.parse` | 32-thread parse: **84–116 ms median** with default threshold vs **~31 ms** with GC paused or a high threshold | AST allocation triggers a gen0 collection every ~2,000 net allocations; the pause serialises all lanes |
| Identical snapshots parsed per path | 32 copies of the same 66 KiB edit: 32 parses | Copies, generated files and scratch members have the same bytes under different paths |
| Validator allocation pressure | 32-thread validation of pre-parsed trees: ~50 ms median, **3× the serial CPU per call** | Eager scope sets and repeated list building amplified allocator contention |

### What changed

- **Pure-Python compile-time semantic validation.** `_PythonSyntaxValidator`
  replaces `compile(tree, ...)` on every hot path (`_compile_and_spans`,
  `_syntax_issues`, `_diagnose_text`). `ast.parse` still checks the grammar; the
  walker checks the compiler-only rules: `return`/`yield`/`await` placement,
  async generators/`async for`/`async with`/async comprehensions, `break` and
  `continue`, `nonlocal`/`global` binding and ordering, duplicate arguments and
  keyword arguments, `import *` placement, `from __future__` placement and
  nesting, `__debug__` assignment/deletion, starred-expression contexts, walrus
  restrictions in annotations/comprehension iterables/type scopes, PEP 695
  type-alias and TypeVar bound/default contexts, `match` pattern binding rules
  and duplicate keys, duplicate type parameters, and `except*` control flow.
  The regression test compares accept/reject, message and line with `compile()`
  across a table covering every category; a package-wide sweep found no false
  positives on 1,026 valid files.
- **Release pyflakes' cycles.** A `Checker` stores bound-method handlers on
  itself and `Binding.used` tuples pointing back at scopes. `_release_pyflakes_checker`
  clears the handler cache and collapses used tuples in `finally`, so the AST,
  scopes and bindings free by reference counting. Repeated checks with GC off
  now leave **zero** live checkers and no tracked-object growth.
- **Bounded GC window for syntax bursts.** `_syntax_gc_window` raises the young
  generation threshold to 50,000 while one or more syntax checks are active and
  restores the caller's exact threshold when the last check exits (it is a
  refcounted no-op when GC is disabled). AST nodes and released pyflakes
  scopes are acyclic, so nothing waited for the collector; 32-thread parse
  median dropped from ~84–116 ms to **~31 ms** and net tracked count returns to
  zero after the burst.
- **Content-addressed syntax cache with single-flight parsing.** Syntax results
  are cached by `(length, hash)` and verified by exact text equality as well as
  by path. Identical snapshots under different paths share one parse; concurrent
  callers for the same new snapshot wait for the first parser instead of all
  parsing the same bytes. Localized edits still take the incremental
  top-level-block path first.
- **Cheaper validator scopes.** Per-scope allocation was cut by merging the
  redundant `assigned` set into `bindings`, storing parameters as a tuple,
  lazily creating `used`, `annotated`, `global`/`nonlocal` declarations and
  loop stacks, and adding explicit fast branches for the common expression
  nodes (`Constant`, `Name`, `BinOp`, `UnaryOp`, `BoolOp`, `Attribute`,
  `Compare`, `IfExp`) instead of allocating an `iter_child_nodes` generator.
  32-thread validation dropped from ~53 ms to **~23 ms** median; serial
  validation dropped from 15.9 ms to 9.3 ms on a 66 KiB file.

### After

| Case | Before | After |
| --- | --- | --- |
| Swarm edit, 64 KiB `.py`, 32 agents / 32 lanes (`scripts/swarm_edit_bench.py --mode swarm --swarm-size 65536 --swarm-agents 32 --swarm-workers 32`) | 331 ms wall, 303 ms median call | **~26–33 ms wall, ~9 ms median call** (identical copy payloads; one parse shared) |
| Quick diagnostic, 32 distinct 66 KiB Python texts | ~150 ms median (parse+validate) | **~50 ms median, ~110 ms max** |
| 32-thread `ast.parse` on 66 KiB | 84–116 ms median | **~31 ms** median (GC window) |
| 32-thread validation on pre-parsed 66 KiB trees | ~53 ms median | **~23 ms** median |
| 500 `_diagnose_text` with GC off | 4.4 M tracked objects, 1.4 GB RSS | **0 growth** |

### Round 3 verification

- `tests/test_agents_tools.py::test_python_semantic_validator_matches_the_compiler`
  compares the validator against `compile()` (accept/reject, error message and
  line) over valid and invalid sources for every rule category above.
- `test_edit_diagnostics_do_not_call_the_reference_compiler` spies on
  `builtins.compile` and proves the edit/diagnostic hot paths only parse with
  `PyCF_ONLY_AST`.
- `test_pyflakes_releases_its_reference_cycles_between_checks` tracks checkers
  with weakrefs while GC is disabled and requires all to die by refcount.
- `test_identical_python_snapshots_share_one_syntax_check` and
  `test_identical_python_snapshots_parse_once_under_threads` prove content
  reuse and single-flight parsing; `test_syntax_checks_restore_the_gc_threshold_window`
  proves the threshold is restored after concurrent checks.
- Existing incremental-syntax mutation and IDE auto-diagnostic tests still
  match the compiler and report syntax errors on the edited line.

## Why batching file writes was not the fix

The write itself is already batched and parallel where it can be: disjoint
files in a parallel tool batch use separate temp files and `os.replace` (no
shared lock in the IDE; the swarm `_write_guard` allows disjoint path writes
together), and `file.patch` applies multiple files atomically. The write cost
at 1 MiB is 0.18 ms; batching it saves microseconds. What needed coalescing was
the work *around* the write: the whole-file diagnostics pass, the duplicate
whole-file diff, and the global cache invalidation. Those are now per-changed-
region, per-path, and amortized.

## Verification

The regressions have deterministic tests rather than timing assertions:

- `tests/test_agents_tools.py`: the pyflakes wrapper is built once and reused;
  concurrent checks stay correct; incremental syntax re-parses a small slice,
  reports file-level line numbers, matches full `compile()` on randomized
  mutations, and keeps spans equal to `ast.parse`.
- `tests/test_studio_review.py`: `unified_diff_lines` matches `difflib` for
  localized edits, only matches the trimmed window (10,000-line file, changed
  window < 100 lines), and round-trips through `revert_hunks`.
- `tests/test_studio_ide.py`: a large `.py` edit skips synchronous pyflakes,
  reports `deep: false`, reports syntax errors at the right line, and an
  explicit `code.diagnostics` still reports pyflakes; repeated edits use the
  cached pre-image without calling `_read_snapshot`.
- `tests/test_agents_swarm.py`: a write keeps unrelated file and directory
  caches alive, refreshes the written file and ancestor listings, and an
  untargeted delete clears scoped caches.

Run the focused suite with:

```bash
python -m pytest tests/test_agents_tools.py tests/test_studio_review.py \
    tests/test_studio_ide.py tests/test_agents_swarm.py -q
```

Measurements above came from `scripts/swarm_edit_bench.py` and CPU-only
microbenchmarks; run the benchmark command at the top of this page to reproduce
the edit/swarm rows on your machine.
