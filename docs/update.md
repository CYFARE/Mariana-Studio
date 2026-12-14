# Updates

Mariana compares the release written in `VERSION.txt` with the latest
[GitHub release](https://github.com/CYFARE/Mariana-Studio/releases) and updates
a git checkout in place. There is no package server and no compiled payload:
`git` is the only transport.

## Command line

```bash
python mariana.py update          # check, then fast-forward the checkout
python mariana.py update --check  # report without changing any file
python -m mariana update          # the same command
```

The command runs before PyTorch is imported, so it still works when the model
runtime is missing or broken. It prints the local version, the latest release,
and the release URL before touching the checkout. When an update is installed
it asks you to restart:

```bash
python mariana.py studio
```

Version comparison is numeric (`2.10.0` is newer than `2.9.9`), and a leading
`v` in a tag is ignored.

## Studio

Studio checks after boot and then on a daemon timer (every six hours by
default; set the validated `update_check_hours` setting, 1–168, to change it)
and shows a non-modal panel when a release is available. A failed check backs off from two
minutes up to one hour and reports `retry_in`; a manual **Check again** bypasses
the cache and the backoff. The panel follows the git job, shows the full release
notes, and offers **Restart Studio** when it completes. It runs a local
preflight before offering **Update now**: a detached HEAD is a blocker, while
uncommitted tracked files are stashed automatically and restored afterwards.
Automatic checks can be turned off in **Models → Runtimes & settings**; **Check
for updates** next to that setting runs a manual check either way.

The HTTP surface is small:

| Route | Purpose |
| --- | --- |
| `GET /api/updates` | Cached status (local version, release, git facts, preflight, retry window, latest job); starts a background check when none exists. |
| `POST /api/updates/check` | Starts a fresh background check. |
| `POST /api/updates/apply` | Starts the update job (`202`), visible in the job centre. |
| `POST /api/system/restart` | Replaces the running Studio process with the same host, port and flags. Running jobs stop; the page reconnects. |

A completed update reports `restart_required: true` when the checkout changed;
the running process keeps the code it imported until it is restarted. The
preflight is a read-only `git status`/`git rev-parse` pair and does not fetch or
modify anything.

## What the update does

1. Refuses a non-git copy, a missing `git`, or a detached `HEAD`.
2. Stashes tracked, uncommitted changes with an identifiable message.
3. `git fetch --tags --prune origin`
4. `git merge --ff-only origin/<branch>`
5. Restores the stash. If the new release conflicts with the local work, the
   update still succeeds and the changes stay in `git stash` with a warning.
   A failed, cancelled or interrupted fetch/merge restores the stash before the
   command exits; if that restore conflicts, the changes stay in `git stash`
   with the same warning, which the CLI prints and Studio records in the job.

Only fast-forwards are allowed, so local commits are never merged or rewritten.
Untracked files are ignored because a fast-forward aborts rather than
overwriting them. If `git` asks for credentials the command fails instead of
waiting for input (`GIT_TERMINAL_PROMPT=0`). Git runs with a C locale and no
pager, so a localized system cannot change how stash output is interpreted.

If the checkout has diverged, the usual recovery is:

```bash
git status
git pull --ff-only
```

Any automatic stash is listed by `git stash list`; restore it with
`git stash pop` when the conflict is resolved. Then run
`python mariana.py update` again.

## Network and privacy

The check contacts `api.github.com` only. It sends no workspace data, model
names, or telemetry. Set `check_for_updates` to `false` in Studio settings to
disable the automatic check; the `update` command remains available.
