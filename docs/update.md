# Updates

Mariana compares the release written in `VERSION.txt` with the latest
[GitHub release](https://github.com/CYFARE/Mariana-Studio/releases) and updates
this installation in place. The updater is format-aware: a git checkout is
fast-forwarded with git, while a packaged build downloads the release asset that
matches its install format, installs it atomically and relaunches the outer
artifact with its original arguments.

| Install format | Release asset | Install | Relaunch |
| --- | --- | --- | --- |
| git checkout | — | stash, `git fetch`, `git merge --ff-only`, restore stash | `os.execv` into the checkout's Python |
| AppImage | `mstudio-<version>-linux-<arch>.AppImage` | download next to the image, chmod, `os.replace` | `os.execv` the replaced AppImage |
| Flatpak | `mstudio-<version>-linux-<arch>.flatpak` | `flatpak-spawn --host flatpak install --user --reinstall --noninteractive <bundle>` | `flatpak-spawn --host flatpak run com.cyfare.MarianaStudio …` |
| standalone binary (Linux) | `mstudio-<version>-linux-<arch>` | download next to the binary, chmod, `os.replace` | `os.execv` the replaced binary |
| macOS `.app` | `mstudio-<version>-macos-<arch>.zip` | extract next to the bundle, swap directories, keep a backup until the swap succeeds | `open -n mstudio.app --args …` |
| Windows portable/install | `mstudio-<version>-windows-<arch>.zip` | extract `mstudio.exe`, rename the running exe aside, move the new one in | spawn the new executable, exit the old process |

When the release publishes `SHA256SUMS-<version>.txt`, the downloaded asset is
verified against it before anything is replaced; a mismatch deletes the download
and leaves the current install untouched. Without a checksum file the download
still uses GitHub HTTPS, a repository-only download URL check, a redirect host
allowlist and a 1 GiB size cap.

## Command line

```bash
python mariana.py update          # check, then fast-forward a checkout
python mariana.py update --check  # report without changing any file
python -m mariana update          # the same command
mstudio update                    # update a packaged build (or a checkout)
mstudio update --check            # report the release asset without installing
```

The updater runs before PyTorch is imported, so it still works when the model
runtime is missing or broken. It prints the local version, the latest release,
the release URL and the selected asset before replacing anything. For a git
checkout it asks you to restart with `python mariana.py studio`; for a packaged
build restart with `mstudio` (or `flatpak run com.cyfare.MarianaStudio`).

`mstudio` records the outer artifact in `MARIANA_INSTALL_FORMAT` and the relaunch
argv in `MARIANA_LAUNCHER_COMMAND` when it re-execs into the prepared runtime.
That lets `mstudio update`, Studio's update job and the restart endpoint find the
AppImage/binary/app bundle even though the active Studio process runs the
per-user runtime Python under `~/.local/share/mstudio/runtime`.

Version comparison is numeric (`2.10.0` is newer than `2.9.9`), and a leading
`v` in a tag is ignored.

## Studio

Studio checks after boot and then on a daemon timer (every six hours by
default; set the validated `update_check_hours` setting, 1–168, to change it)
and shows a non-modal panel when a release is available. A failed check backs off
from two minutes up to one hour and reports `retry_in`; a manual **Check again**
bypasses the cache and the backoff.

The panel follows the update job, streams its progress (bytes during the
download, then install steps), shows the full release notes, and offers **Update
now** for every format that can update in place. A packaged build shows **Open
release page** instead when it cannot self-update (a read-only AppImage/binary
folder, missing Flatpak host bridge, or a release without the matching asset).
A successful update reports `auto_restart: true`; the page calls the restart
endpoint automatically and reconnects when the new process is ready. **Restart
later** remains available.

The preflight is local and read-only:

- A git checkout reports a detached `HEAD` or missing `git` as blockers;
  uncommitted tracked files are stashed automatically and restored afterwards.
- A packaged build checks that its target is writable (or that `flatpak-spawn`
  is present inside the Flatpak) and that the latest release carries the asset
  for its platform and architecture. Flatpak host commands restore the host XDG
  defaults (`~/.local/share`, `~/.config`, `~/.cache`, `~/.local/state`) because
  `flatpak-spawn --host` otherwise forwards the sandbox `XDG_DATA_HOME` under
  `~/.var/app/<id>/data`, which would install or launch from the wrong Flatpak
  installation.

Automatic checks can be turned off in **Models → Runtimes & settings**; **Check
for updates** next to that setting runs a manual check either way.

The HTTP surface is small:

| Route | Purpose |
| --- | --- |
| `GET /api/updates` | Cached status (local/running version, release, `install` format and targets, preflight, retry window, latest job); starts a background check when none exists. |
| `POST /api/updates/check` | Starts a fresh background check. |
| `POST /api/updates/apply` | Starts the update job (`202`), visible in the job centre. |
| `POST /api/system/restart` | Replaces or relaunches Studio with the same host, port and flags. Running jobs stop; the page reconnects. |

`status.install` carries `format` (`checkout`, `appimage`, `flatpak`, `binary`,
`macos` or `windows`), `can_self_update`, `reasons`, `target` and `launcher`;
the cached preflight carries the selected `asset`, `asset_url` and `version`.

## Git checkout update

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

## Packaged build update

1. Detects the install format (`MARIANA_INSTALL_FORMAT`, AppImage/Flatpak
   markers, `sys.frozen`, or the recorded launcher command).
2. Selects the release asset name for that format, platform and CPU architecture
   from the GitHub release's `assets` list; only
   `https://github.com/CYFARE/Mariana-Studio/releases/download/…` URLs are kept.
3. Streams the download to a temporary file beside the target (or in
   `<data-root>/updates` for Flatpak and archives) with progress and a size cap.
4. Verifies `SHA256SUMS-<version>.txt` when that release asset exists.
5. Installs by format:
   - **AppImage / Linux binary:** `chmod 755`, then `os.replace` over the
     existing file. A running executable keeps its old inode until the restart.
   - **Flatpak:** runs the host `flatpak install --user --reinstall
     --noninteractive <bundle>` through `flatpak-spawn --host` with restored
     host XDG defaults, then removes the temporary bundle.
   - **macOS:** extracts the zip beside the bundle (rejecting traversal paths),
     restores executable bits, renames the old bundle aside, moves the new one
     into place and deletes the backup. A failed move restores the old bundle.
   - **Windows:** extracts the zip, renames the running `mstudio.exe` to
     `mstudio.exe.old-<pid>`, moves the new executable into place and removes
     stale `.old-*` files on the next update.
6. Relaunches with the recorded launcher argv: `execv` for AppImage and Linux
   binary, and a detached spawn plus exit for Flatpak (`flatpak run`), macOS
   (`open -n … --args …`) and Windows (the new `mstudio.exe`). The browser
   reconnects to the same port.

Local data, models, agent workspace and the prepared runtime are never touched
by a packaged update. A read-only install (for example an AppImage in `/opt`) is
reported in the preflight instead of failing after the download; move it to a
writable folder or update it manually.

### Flatpak permission and host installation

The Flatpak manifest grants `--talk-name=org.freedesktop.Flatpak` so the sandbox
can call `flatpak-spawn --host` for `flatpak install` and `flatpak run`. Without
that bridge the preflight reports that `flatpak-spawn` is unavailable and the
panel offers the release page instead. Updates install into the host user
installation (`~/.local/share/flatpak`); a system-wide install is shadowed by
the user override until it is removed with `flatpak uninstall --user` or the
system package catches up.

### Release assets

`packages/build.py` writes matching names into `packages/dist` and generates
`SHA256SUMS-<version>.txt`:

- `mstudio-<version>-linux-<arch>` — standalone PyInstaller binary
- `mstudio-<version>-linux-<arch>.AppImage`
- `mstudio-<version>-linux-<arch>.flatpak`
- `mstudio-<version>-macos-<arch>.zip`
- `mstudio-<version>-windows-<arch>.zip`
- `SHA256SUMS-<version>.txt` — optional checksums verified by the updater

## Network and privacy

The check contacts `api.github.com` only. A packaged update downloads the chosen
release asset from `github.com/CYFARE/Mariana-Studio/releases/download/…`, which
GitHub may redirect to `objects.githubusercontent.com` or
`release-assets.githubusercontent.com`; any other redirect host is refused. The
update sends no workspace data, model names, or telemetry. Set
`check_for_updates` to `false` in Studio settings to disable the automatic check;
the `update` command remains available.
