# Swarm mission ledger: graph, criteria, traces, todolist and timeline

**Whitepaper · Mariana v2.4.3 · 2026-12-22**

A Mariana swarm is a leader model plus member models that run tools in
parallel, exchange messages, review each other and return one synthesis. The
leader plans once; without shared state, a later member can repeat a step an
earlier member already ran, and a planner has to re-derive a serial task chain
on every call.

A single supplied member with the `auto` strategy is a delegation, not a team:
the worker runs directly and its answer is the result, with no leader plan,
review loop or synthesis. Several members keep the leader-driven path. Member
specs may set `description`, `model`, `effort`, `fast` and `deny_tools`, so one
team can mix provider models and reasoning levels while keeping the same channel,
ledger and write controls. This is the only delegation surface: `agent.swarm` in
the IDE and a one-member `swarm` node use it, and the AML `subagent` node is the
same idea expressed as a single flow action.

A plan with eight or more members may form a two-level team. The leader appoints
2-5 **team leads** and gives every other member a `lead` id. A lead is a
grouping, not a dependency edge: the lead and its subagents run in the same first
wave unless a real hand-off requires `depends_on`, so hierarchy never serialises
the team by itself. The coordinator seeds the lead/subagent `spawns` edges in the
mission graph, adds the team relationship to member prompts, reviews each
team's work with its lead first, and groups the agent rows in the IDE swarm card.
A lead that is missing, self-referential or part of a cycle is dropped
locally; the run continues with the remaining edges and a warning.

The mission ledger adds four bounded, in-memory structures to one
:class:`SwarmCoordinator` (`mariana/agents/mission.py`). It combines an
exploration graph, a success-criteria view, worker traces, a planner todolist
and an activity timeline, but it stays inside a single Python process and adds
no database or scheduler. Members can read and advance it through a dedicated
`mission` action; the coordinator seeds, publishes and reports it.

## Exploration graph

`SwarmGraph` stores nodes of six kinds:

| Kind | Meaning |
| --- | --- |
| `goal` | The run's goal, seeded once and protected from eviction. |
| `criterion` | One success criterion seeded from the leader plan. |
| `intent` | One member's task, spawned from the goal. |
| `fact` | A completed member result or an observed step outcome. |
| `finding` | A verified conclusion worth carrying into synthesis. |
| `hint` | A peer-review issue or planner gap that is still open. |

Edges (`spawns`, `yields`, `derived_from`, `proves`, `related`) preserve
lineage. Anchors (`file:`, `path:`, `tool:`, `member:`, `evidence:`) connect a
node to the artifacts it touched. `coverage()` reports node, intent, fact,
finding, hint, criterion, file, tool and contributor counts, plus open and met
criteria. `digest()` produces a compact prompt view: open criteria, intents and
hints first, then recent facts and findings, capped at about 3.5 KB.

A member can search the graph by term across labels, text and anchors
(`search`), inspect one node's lineage (`neighborhood`) and see who contributed
what (`contributors`). `snapshot()` keeps the goal and up to eight criteria
even when a long run exceeds the node limit, so success coverage never silently
disappears. A completed member result is one `fact` node keyed to its intent;
a later revision updates that node in place, so the graph holds the current
result rather than one copy per version. Repeating an identical member claim is
idempotent and only adds any new anchors or lineage.

Nodes and edges are capped (600 nodes, 1,200 edges, 600 anchors, 16 anchors per
node). Eviction removes the oldest non-goal, non-criterion node, its edges and
its anchor links, so a long run cannot grow without bound. Every public method
is guarded by one re-entrant lock; the graph is never serialised to disk.

## Success criteria

The leader's plan creates 3-6 testable criteria. They are seeded as `criterion`
nodes under the goal before any member starts. A reviewer can attach a finding
to a criterion; at the review decision the leader may return

```json
{"criteria": [{"id": "g2", "status": "blocked", "evidence": "no test covers it"}]}
```

and a structured synthesis records the final verdict: criteria named in
`unmet_criteria` become `blocked`, the rest become `done`, and each change is
written to the timeline. `coverage()` and the card expose `met/total`, so a run
cannot claim success while an unverified criterion remains hidden.

## Worker trace exchange

`SwarmTrace` records each tool step: member, phase, round, step number, tool,
input, a clipped result, success and cache status. A term index maps lowercase
words (including path components) to entry ids, so `search(query)` visits only
the postings for the query terms rather than scanning the log. Results are
ranked by distinct matched terms and recency, and filters narrow by member,
tool, phase, round and success. The caller's own steps are excluded by default.

A member reaches the store through the internal action

```json
{"trace": {"action": "search", "query": "ParseError", "limit": 5}}
```

and then `{"trace": {"action": "get", "ids": ["tr-7"]}}` for the full step.
Traces are raw process, not verified facts, and both the prompt and the returned
text say so. The store is capped by entry count, characters per entry and index
terms; eviction removes the oldest entry and its postings. `agents()` and
`tools()` aggregate entries, failures, rounds, tools and the newest step without
copying any result bodies.

## Shared todolist

`SwarmTodos` keeps the planner's dependency-aware list across review rounds.
Each step has an id, text, state, owner, prerequisite ids, priority, evidence and
an optional blocker reason:

| Field | Meaning |
| --- | --- |
| `status` | `pending`, `active`, `done` or `blocked`. |
| `owner` | The member that claimed the step. |
| `depends_on` | Up to eight prerequisite ids. |
| `priority` | 0-9, highest first in the ready frontier. |
| `evidence` | The path, line or result that proves completion. |
| `blocked_reason` | What is missing, shown in the card and the planner digest. |

`replace()` is the planner path and preserves known ids and statuses.
`add()` is append-only and de-duplicates by text. Members use `claim`,
`complete`, `block` and `reopen`; an owner's active claim is never stolen
without an explicit force. Ids, owners and prerequisites are canonicalised
(lowercase, punctuation runs become `-`), so a member can quote a planner id
with its original spacing or capitals in a `claim`, `done` or `block` action.
An explicit `block` survives a later phase: a member that finishes its turn
does not silently turn its own blocked step into `done`; only the member's
`done` action (or a planner update) clears it.
`mark_owner()` advances the steps a finished member
owns without overwriting evidence the member already recorded. `remove()` drops
a step and its dangling prerequisites.

`frontier()` returns only ready pending or active steps, highest priority first.
`blocked()` names the missing prerequisites or the recorded reason.
`progress()` reports total, done, percent, per-state counts, the next step,
per-owner counts and the blocked list. `snapshot()` embeds that progress view.
`search()` ranks steps by text, owner, evidence or blocker.

A full replacement also breaks prerequisite cycles by dropping the edge that
closes the cycle, so a model-authored dependency loop cannot stall every step
forever. The review-decision prompt receives the current list and may return an
updated one; the plan prompt creates the first version. This keeps a serial
chain stable when planning is stateless: the chain is written once, then
advanced one prerequisite at a time.

## Mission timeline

`SwarmTimeline` is the bounded activity log: id, kind, text, actor, reference,
round and timestamp. Kinds are `plan`, `todo`, `node`, `hint`, `criterion`,
`member`, `review` and `note`. Consecutive identical events are de-duplicated,
the newest entries are retained up to a bounded cap (at most 500; the
coordinator scales it with the team), and `digest()` feeds planners and reports.
The timeline answers "what changed, and who changed it" without asking a model
to reconstruct the run from a final answer.

## Member mission protocol

Every member prompt advertises the mission forms. The `status` action returns
progress, ready steps, owned steps, the compact todolist, the graph digest and
the newest activity. The write actions are bounded by the same caps as the
coordinator's own writes:

| Action | Effect |
| --- | --- |
| `status` / `report` | Read the compact view or the full Markdown hand-off. |
| `frontier` | List the ready steps. |
| `search` | Search graph nodes by label, text or anchor. |
| `add` | Add a `fact`, `finding`, `hint` or `intent` node. |
| `update` / `resolve` | Change the status or text of a node the member authored. |
| `anchor` | Attach a path, tool or evidence reference to a node. |
| `link` | Add a lineage edge between two nodes. |
| `todo_add` | Append one or more mission steps. |
| `claim` | Claim a ready step (or the next ready step when no id is given). |
| `done` | Complete a claimed step, with evidence. |
| `block` | Mark a step blocked, with a reason. |
| `reopen` | Return a step to the pending pool. |

Example:

```json
{"mission": {"action": "add", "kind": "finding", "label": "Parser proof",
             "text": "line 42 raises ParseError",
             "anchors": ["path:src/parser.py"]}}
```

Concurrent members often discover the same claim. `add` first looks up the
member's exact claim and then a case/whitespace-normalised equivalent from any
author under one mission lock, so only one node is created. A peer's anchors and
a lineage edge are attached to the existing node as corroboration; the edge
carries the corroborating member as `support_author`, and consolidation counts
those distinct-member support edges when deciding whether to promote a fact to a
finding. When consolidation merges duplicate claims, their edges redirect to the
survivor with `label` and `support_author` intact; if the redirected key already
exists without a support author, it gains the duplicate's author instead of
losing the evidence. The response names the existing author instead of
duplicating the work.

Newly completed or revised peer results also reach a running member without
waiting for its next phase: each member records which peer result versions it
has seen, and the next tool observation includes a bounded "New peer results"
block for each unseen version once. Automatic `result.*` blackboard entries stay
out of the incremental blackboard digest because the peer block already carries
them.

The goal and the leader's criteria are read-only to members. A member cannot
rewrite another member's node, and a criterion is verified by the leader, not
declared done by the agent that happens to be inspecting it. Adding a finding
with `"criterion": "g2"` links it to the criterion with a `proves` edge, which is
the supported way to supply evidence. `todo_add` accepts text, prerequisites and
priority only: a member cannot pre-complete or pre-assign work, and `done` or
`block` requires the caller's claim. A review turn accepts the same `mission`
and `trace` actions, so a reviewer can inspect the ledger or leave evidence
before recording its verdict. Each verification finding is labelled with its
review round, keeping a re-review distinguishable from the first pass.

## Coordinator use

- The plan event seeds the goal, criteria, one intent per member, anchors for
  declared write scopes and the first todolist.
- A member start claims its owned step; a finish marks it done or blocked and
  writes the evidence.
- Peer review turns strengths into `finding` nodes, issues into `hint` nodes and
  timeline entries.
- The review decision can update todos, gaps and criteria.
- Synthesis receives the todolist, graph, criteria coverage and recent activity,
  and writes a `Mission report` into the result.
- `swarm_mission` carries the bounded graph, todolist, progress, criteria,
  timeline and per-agent trace counters; `swarm_end` and the result carry the
  same views plus the traces and the Markdown report.

## Cost and failure behaviour

- The ledger adds no model call. It adds O(1) bookkeeping per tool step and one
  bounded snapshot to state-changing events (`swarm_mission`). Claim lookups
  use exact and normalised indexes rather than scanning every node; no-op
  anchors, edges and updates keep the graph revision unchanged so derived views
  stay cached, and todo progress/frontier, coverage, frontier, contributors and
  digests are revision-cached with detached copies returned to callers. Graph
  search caches each node's lowercased haystack by revision and cold generation,
  so repeated mission searches reuse the joined text while nothing changes.
  Anchor eviction touches only the holders of the dropped anchor, and node
  eviction removes incident edges in a single pass.
- A ledger failure is swallowed at the tool boundary: it can never fail a tool
  call or the run. Numeric round and step fields in graph nodes, traces and
  timeline entries are coerced with a safe default instead of raising, so a
  malformed caller cannot crash the ledger.
- Traces and graph text are untrusted model output. They stay in the run, carry
  no permissions, and are capped before they enter a prompt. A mission action
  can change data, never a tool grant or a write scope.
- The snapshot and result expose `todos`, `graph`, `trace`, `traces`,
  `trace_agents`, `timeline`, `criteria`, `progress` and a bounded `mission`
  report; the IDE swarm card renders the todolist, criteria, activity and graph
  incrementally, and keeps them when the conversation is reloaded.

## Coding-task context, verification and file ownership

A swarm that edits a real project needs more than a tool list. When a caller
supplies a `workspace`, the coordinator scans it once with
`mariana.agents.coding.scan_project` and adds a bounded survey to the leader
plan and to every member's stable system prefix: languages, parsed manifests and
dependencies, test/lint/build/run commands, test files and frameworks, entry
points, monorepo packages, Python virtual environments and available toolchains.
The scan never starts a process and is capped by file count, dependency count and
prompt characters. It classifies entries from names without opening files,
caches name/suffix results and skips root runtime directories (`agent-workspace`,
`trained-model`, `models`, `datasets`, `exports`, `backups`), so model weights,
datasets and Studio's private workspace neither delay the survey nor dominate
its language and test-file statistics. With a streaming provider, the plan
reader reports top-level JSON fields as they close: the read survey prefetches
before the leader finishes, and the first wave starts once the team fields are
complete while the metadata tail is still being written and applied.

The same scan supplies two deterministic optimisations:

- When the leader's edit plan names files, the coordinator adds likely test files
  (`tests/test_<stem>.py`, sibling `_test`/`.test`/`.spec` files, Go `_test.go`
  and Rust integration tests) to the parallel read survey. Editors start with the
  tests already in context instead of discovering them one by one.
- Edits are bounded at 64 files. If the plan names more files than the team has
  agents, entries are split round-robin into one batch per available editor. Each
  file keeps exactly one owner, and the run reports the batching in `warnings`;
  the tail of a large plan is never silently dropped.

### Verification after writes

After the work phase, and after every revision round that changes a file, the
coordinator runs up to three verification commands. A source-writing tool step,
including `archive.extract`, marks verification pending; a read-only phase skips
it. The commands come from the
swarm node's `checks` field when supplied; otherwise they are detected from the
project and filtered to executables that exist on this machine. A check is never
a model's tool call: it is author configuration or project metadata.

Each result is recorded as `{command, kind, phase, ok, elapsed, output}` and
emitted as `swarm_verify` with `command`, `check_kind`, `ok`, `output`, `round`
and `phase`. A failure is added to the mission gaps and creates a high-priority
todolist item, so the review/revise loop can fix it. The synthesis prompt marks
the results as authoritative and the result exposes `verification` and
`verified`; a failed check is also appended to `unmet_criteria`, so a leader
cannot claim a green run while the build is red. Verification skips itself when
less than eight seconds remain in the work budget and says so in `warnings`.

A custom caller may pass `verifier(command)` instead of granting `shell.exec`;
the callback returns an observation with `ok` and output. The coordinator uses
the same record and event path for both.

### Concurrent write conflicts

The existing path locks serialise writes to one file, but they cannot stop two
members from making logically conflicting changes in sequence. The coordinator
therefore records the first writer of every changed path. A second member that
writes the same path produces one `swarm_conflict` event and a mission gap naming
both members; the result carries `conflicts` and `file_owners`. This is a review
signal, not a merge: the final content must still be verified.

Members also carry version guards without having to remember them. A successful
whole-file `file.read` stores its `sha256` on the member; the coordinator injects
that hash as `expected_sha256` into the member's next `file.write` or `file.edit`
unless the call already has one. A file changed by a peer, a person or an
outside process then fails safely and the member is told to re-read instead of
overwriting the newer content. A successful versioned write updates the tracked
hash, and `file.delete` clears it. The guard is per member and per run; it never
adds disk state.

### Bounded result

The result and snapshot add `verification`, `verified`, `conflicts`,
`file_owners` and a bounded `coding` object (summary, languages, manifests,
commands, test frameworks, venvs, entry points, checks, verification, conflicts
and changed files). None of these include a full file list or file contents, so
the payload stays small on a large repository.

## Tests

- `tests/test_agents_coding.py` covers file classification, type-aware
  inspection, project scanning, command detection, test association and
  toolchain filtering.
- `tests/test_agents_tools.py` covers `file.inspect`, `image.inspect`,
  `env.inspect`, `env.create`/`env.run`, browser action validation, the Chromium
  screenshot fallback, `vision.analyze` against a local endpoint and exact-limit
  `json.query` truncation.
- `tests/test_agents_swarm.py` covers successful and failing verification,
  conflict reporting, batched edit plans, the project survey in the result,
  prefetch cache seeding, live peer-result updates, shared context handles,
  output-budget recovery, whole-turn compaction and the automatic read-hash
  guard on a member's next write.
- `tests/test_agents_mission.py` covers lineage, anchors, eviction, frontier,
  graph search/neighbourhood/contributors, criterion protection, claims,
  blockers, priority, progress, cycle breaking, append-only adds, bounded trace
  search/filters/statistics, timeline bounds, revision no-ops, claim indexes,
  redirected edge metadata and corroboration during consolidation, non-numeric
  round/step coercion, search-cache invalidation and the report.
- `tests/test_agents_swarm.py` runs a two-member swarm where the second member
  discovers the first member's file observation through `trace search`, and a
  member that records a finding, claims a todo and completes it with evidence;
  the result reports progress, criteria, timeline and the mission report.
- A realistic long-run test (~40 scripted model turns, eight members, two
  feedback rounds, dependency waves, streaming reasoning, failing and cached
  tools, a provider failure and reviewer mission searches) asserts mission
  invariants, one live result node per member, idempotent claims, blocker
  preservation, trace counts, and prompt, concurrency and event-size bounds.
- `tests/test_studio_ide.py` verifies the mission report and
  `tests/test_studio_assets.py` verifies the swarm card views.

## Citation

```bibtex
@techreport{mariana_swarm_mission_2026,
  title       = {Swarm Mission Ledger: Graph, Criteria, Traces, Todolist and Timeline},
  author      = {{Mariana contributors}},
  institution = {Mariana},
  year        = {2026},
  version     = {2.4.3},
  url         = {https://github.com/CYFARE/Mariana/blob/main/docs/whitepapers/swarm-mission.md}
}
```
