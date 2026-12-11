# Skills marketplace

Studio's **Skills** workspace is an open-source catalog of `SKILL.md`
instruction packs with a review gate before anything is loaded. It is for
behavioural guidance, not executable plugins: a loaded skill becomes extra
instructions for Chat and the IDE agent, and nothing in a skill is run as code.

## Where skills live

The marketplace installs into `agent-workspace/skills/<id>/`:

- `SKILL.md` — the instructions.
- `skill.json` — name, description, tags, license, digest and the last review.
- `.graph.json` — a cached, metadata-only search index (ids, names,
  descriptions and tags; never instruction bodies), rebuilt when a skill file
  or the review cache changes.

The IDE also discovers hand-written skills in a project's `.agents/skills` and
in `~/.agents/skills`. Enabled marketplace skills are indexed for Chat Solo, Chat
Swarm and the IDE agent. Up to 24 skills are listed in full; a larger collection
is exposed as a compact metadata graph, and the model calls `skill.search` to
pick an id and `skill.read` to load only that skill. `reviews.json` stores the
model reviews keyed by skill id and content digest; a read is refused if the
current text does not match a safe review.

## The review gate

1. **Review** sends the exact text that would be installed to the connected chat
   model. The model returns JSON with:
   `verdict` (`safe`, `caution` or `dangerous`), a short `summary`, a bounded
   `flags` list and a `recommendation`.
2. The UI shows every flag. Flag kinds cover external **URLs**, **IP
   addresses**, **FQDNs**, prompt injection, destructive commands, data
   exfiltration, obfuscation, secrets and other supply-chain risks. The model is
   asked to quote the exact risky text; Studio does not regex-scan the skill.
3. **Load** is allowed only when a cached review matches the content digest.
   A `dangerous` verdict is refused. Editing or merging a skill changes the
   digest, so the new text needs a new review.

If no chat model is connected, review/evaluate/improve/merge return an
actionable `400` asking for a model in Models. The catalog itself stays
browsable.

## Evaluate, improve and merge

- **Evaluate** asks for a 1–5 score plus strengths, gaps and suggestions.
- **Improve** returns a rewritten `SKILL.md`. The rewrite is not installed
  automatically; it goes through the same review gate.
- **Merge** takes two to eight selected skills and asks the model for one
  coherent `SKILL.md` with duplicated rules removed. The merged proposal is
  reviewed before it is installed as a new skill.

Every model response is parsed as bounded JSON; if the model returns prose
instead, the review degrades to `caution` with the text as its summary rather
than silently approving. The connected model's name is shown with the review.

## HTTP surface

| Route | Purpose |
| --- | --- |
| `GET /api/skills` | Installed skills and the marketplace, annotated with load state. |
| `POST /api/skills/{id}/review` | Review the current text, or `{content}` for a proposal. |
| `POST /api/skills/{id}/install` | Load `{content?, name?, description?}` after a matching review. |
| `POST /api/skills/{id}/enabled` | Load or unload with `{enabled: true|false}`. |
| `POST /api/skills/{id}/evaluate` | Score clarity, safety and reusability. |
| `POST /api/skills/{id}/improve` | Return an improved proposal. |
| `POST /api/skills/merge` | Merge `{ids: [...]}` into one proposal. |
| `DELETE /api/skills/{id}` | Delete a marketplace-managed skill. |

## Adding a catalog skill

Add one entry to `CATALOG` in `mariana/studio/skills.py` with:

- a kebab-case `id` unique in the catalog;
- `name`, `description`, `tags`, `version`, `license` and `author`;
- `content` as a complete `SKILL.md` starting with YAML front matter.

Keep instructions short and testable, name no network endpoints, and never
include destructive commands without an explicit safeguard. The catalog is
reviewed by the same gate as any other skill, so a bad entry cannot load
silently.
