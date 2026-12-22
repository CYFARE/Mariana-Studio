# Skills marketplace

Studio's **Skills** workspace is an open-source catalog of `SKILL.md`
instruction packs with a review gate before anything is loaded. It is for
behavioural guidance, not executable plugins: a loaded skill becomes extra
instructions for the IDE agent, and nothing in a skill is run as code.

## Where skills live

The marketplace installs into `agent-workspace/skills/<id>/`:

- `SKILL.md` — the instructions.
- `skill.json` — name, description, tags, license, digest and the last review.
- `.graph.json` — a cached, metadata-only search index (ids, names,
  descriptions and tags; never instruction bodies), rebuilt when a skill file
  or the review cache changes.

Studio also discovers hand-written skills installed on the system. Read-only
system folders are `~/.agents/skills`, `~/.claude/skills` and `~/.codex/skills`,
plus any paths listed in the `MARIANA_SKILL_DIRS` environment variable
(`:`-separated on Unix, `;` on Windows). Each `<root>/<id>/SKILL.md` is scanned
with a bounded, symlink-free walk and cached by a stat fingerprint. Discovered
skills are listed in the Skills workspace under **Discovered on this system**,
are available to the IDE agent as-is, and stay read-only: Review, Evaluate and
Improve work on them, and Load copies the
reviewed text into the managed `agent-workspace/skills/` store. Ids that collide
with a managed install or the open-source catalog are skipped, and bundling
`references/` or `scripts/` follows the same safe companion rules as managed
skills. The IDE additionally reads a project's `.agents/skills` and
`.mariana/skills` folders.

Enabled marketplace skills and discovered system skills are indexed for the IDE
agent. Up to 24 skills are listed in full; a larger collection is exposed as a
compact metadata graph, and the model calls `skill.search` to pick an id and
`skill.read` to load only that skill. `reviews.json` stores the model reviews
keyed by skill id and content digest; a read of a managed skill is refused if
the current text does not match a safe review. Skill retrieval tools read the
metadata graph directly.

## The review gate

1. **Review** sends the exact text that would be installed to the connected chat
   model. There is no character-size gate or silent truncation: the full skill
   is sent and the model's context window decides whether it fits. The model
   returns JSON with:
   `verdict` (`safe`, `caution` or `dangerous`), a short `summary`, a bounded
   `flags` list and a `recommendation`.
2. The UI shows every flag. Flag kinds cover external **URLs**, **IP
   addresses**, **FQDNs**, prompt injection, destructive commands, data
   exfiltration, obfuscation, secrets and other supply-chain risks. The model is
   asked to quote the exact risky text; Studio does not regex-scan the skill.
3. **Load** is allowed only when a cached review matches the content digest.
   A `dangerous` verdict is refused. Editing or merging a skill changes the
   digest, so the new text needs a new review.

Model-assisted actions (review, evaluate, improve, merge and draft) use the
assistant model selected in **Settings → Workbench**, and fall back to the first
available chat model in the catalog when that setting is empty. The gateway's
default per-message character clamp does not apply to these exact-text calls,
so a large skill is reviewed in full rather than silently shortened. If the
configured model is missing or unavailable its real error is returned; only
when no chat model exists at all does Studio ask you to connect one in Models.
The catalog itself stays browsable.

## Create, evaluate, improve and merge

- **New skill** turns a typed or dictated description into a proposed
  `SKILL.md` through the connected chat model. The proposal shows its name,
  description, tags and full text, and only loads after the same review gate.
  Voice input uses `Studio.voice` (local Whisper, a saved transcription endpoint
  or an audio-capable model, with browser speech recognition as the final
  fallback), with interim text and errors shown in the dialog's status line.
- **Evaluate** asks for a 1–5 score plus strengths, gaps and suggestions.
- **Improve** opens a dialog where optional typed or dictated instructions
  ("make it shorter", "add a verification step") guide the model. Without
  instructions it asks for a general improvement. The rewritten `SKILL.md` is
  not installed automatically; it goes through the same review gate.
- **Merge** takes two to eight selected managed skills and asks the model for
  one coherent `SKILL.md` with duplicated rules removed. The merged proposal is
  reviewed before it is installed as a new skill.

Discovered system skills can be reviewed, evaluated and improved directly; an
improvement is installed as a managed copy after review and never edits the
original system folder.

Every model response is parsed as bounded JSON; if the model returns prose
instead, the review degrades to `caution` with the text as its summary rather
than silently approving. The connected model's name is shown with the review.
Installed and discovered skills are kept in full; large skills are read in
pages through `skill.read` so the model loads only the sections it needs.

## HTTP surface

| Route | Purpose |
| --- | --- |
| `GET /api/skills` | Managed installed skills, the marketplace and `discovered` system skills, annotated with load state. |
| `POST /api/skills/draft` | Draft a skill from `{instructions, name?, description?}` or from a browser page (`{capture: true}` or `{title, url, text, instructions?}`). |
| `POST /api/skills/{id}/review` | Review the current text, or `{content}` for a proposal. |
| `POST /api/skills/{id}/install` | Load `{content?, name?, description?}` after a matching review; copies a discovered skill into managed storage. |
| `POST /api/skills/{id}/enabled` | Load or unload a managed skill with `{enabled: true|false}`. |
| `POST /api/skills/{id}/evaluate` | Score clarity, safety and reusability. |
| `POST /api/skills/{id}/improve` | Return an improved proposal, optionally guided by `{instructions}`. |
| `POST /api/skills/merge` | Merge `{ids: [...]}` into one proposal. |
| `DELETE /api/skills/{id}` | Delete a marketplace-managed skill (never a discovered system skill). |

## Adding a catalog skill

Add one entry to `CATALOG` in `mariana/studio/skills.py` with:

- a kebab-case `id` unique in the catalog;
- `name`, `description`, `tags`, `version`, `license` and `author`;
- `content` as a complete `SKILL.md` starting with YAML front matter.

Keep instructions short and testable, name no network endpoints, and never
include destructive commands without an explicit safeguard. The catalog is
reviewed by the same gate as any other skill, so a bad entry cannot load
silently.
