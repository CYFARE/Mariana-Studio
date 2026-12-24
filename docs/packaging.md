# Packaging and the `mstudio` command

`mstudio` is the single-word entry point for Mariana Studio. Running `mstudio`
opens Studio (like `zed` opens Zed), and the Mariana model CLI commands pass
through unchanged. The launcher and packaging helpers live in
[`mariana/mstudio.py`](../mariana/mstudio.py) and
[`mariana/packaging.py`](../mariana/packaging.py); the build recipes, installers,
shims and icons live in [`packages/`](../packages/README.md).

## Components

| Component | Responsibility |
| --- | --- |
| `mariana/mstudio.py` | Torch-free CLI: argument dispatch, platform data roots, app-source resolution, packaged runtime bootstrap and launcher re-exec. |
| `mariana/packaging.py` | Pure-stdlib package metadata (desktop entry, AppStream, plist), AppImage/Flatpak/macOS/Windows staging, icon containers and per-user install/uninstall. |
| `packages/build.py` | Build orchestration for `binary`, `appimage`, `flatpak`, `app`, `windows` and `all`. |
| `packages/install.py` | Per-user install, status and uninstall; can install a built binary or a checkout launcher. |
| `packages/mstudio`, `packages/mstudio.cmd` | Uninstalled shims that run `python -m mariana.mstudio` from the checkout. |
| `packages/entry.py` | PyInstaller entry point for the standalone binary. |
| `packages/assets/` | `mstudio.png` (512 px) and `mstudio.svg`; the `.ico` and `.icns` containers are generated from these and the Studio web icons. |
| `packages/dist/` | Git-ignored build output. |

The app identity is `com.cyfare.MarianaStudio`; the command is `mstudio`; the
display name is `Mariana Studio`.

## Command contract

```
mstudio [command] [options]

(none), studio, gui   Open Mariana Studio (default)
setup                 Prepare or repair a packaged runtime
update                Update this checkout or packaged build to the latest release
runtime               Show app, Studio data root and runtime paths
train, gen, think, bench, export, ncm   Model CLI commands
--host, --port, --no-browser, --allow-remote, --root
--gil / --nogil (checkout lane selection)
-V/--version, -h/--help
```

Studio options are forwarded to `mariana.studio.server.run`, which now accepts
`root`; the CLI's `studio`/`gui` parser adds `--root PATH`.

## Two modes

### Source checkout

`bundled_app_source()` finds a checkout by its `pyproject.toml` and
`mariana/studio/` directory. `mstudio` mirrors the `mariana.py` wrapper: it sets
`PYTHONPATH` to the checkout and calls `mariana.setup.reexec_in_venv(module=True,
argv=["studio", ...])` so `mariana/__main__.py` applies the verified
free-threaded `.venv-nogil` / `.venv` lane, `ensure_core()` and the CLI. `setup`,
`update` and `runtime` delegate to their modules without importing PyTorch.

### Packaged build

A packaged app has no checkout marker. `mstudio`:

1. Resolves the app source: `MARIANA_APP_ROOT` (AppImage/Flatpak wrappers),
   `sys._MEIPASS/app` (PyInstaller one-file), or an installed `app/` folder.
2. Copies a temporary PyInstaller app source into `<data-root>/app` with a
   `.mstudio-version` marker so upgrades replace it once.
3. Resolves the Studio data root: `--root` → `MARIANA_ROOT` → platform data
   directory (`~/.local/share/mstudio`, `~/Library/Application Support/mstudio`,
   `%LOCALAPPDATA%\mstudio`; Flatpak's `XDG_DATA_HOME` yields
   `~/.var/app/com.cyfare.MarianaStudio/data/mstudio`).
4. Prepares the runtime in `<data-root>/runtime/venv` when missing:
   - `ensure_runtime()` reuses `mariana.setup.create_venv`,
     `upgrade_pip`, `install_requirements`, `install_browser` and
     `verify_environment` with the selected requirements profile
     (`requirements.txt` default, `requirements-cpu.txt` for `--device cpu`).
   - Base interpreters come from `python3.15` … `python3.10`, `python3`,
     `python`; if none exists it installs `uv` and creates a uv-managed CPython
     venv, then installs with `uv pip`.
   - `runtime.json` records the version, requirements hash, extras, profile,
     verified torch/numpy versions and interpreter. An `--device auto` launch
     accepts any installed profile; an explicit device or changed requirements
     reinstalls into the existing venv; `--recreate` rebuilds it.
5. Re-execs the runtime interpreter with `-m mariana.mstudio` and
   `MARIANA_MSTUDIO_ACTIVE=1`, `MARIANA_APP_ROOT`, `MARIANA_ROOT`,
   `MARIANA_INSTALL_FORMAT` and `MARIANA_LAUNCHER_COMMAND` (the outer relaunch
   argv as JSON), plus `PYTHONPATH`. The active child launches Studio directly
   (or forwards model commands to `mariana.cli`); the format and launcher let
   the updater replace the outer AppImage/binary/bundle and restart it with the
   original arguments instead of re-execing the internal runtime Python.

`existing_runtime_python()` also honours `MARIANA_RUNTIME_PYTHON`, which is how
mounted builds can point at an already-prepared interpreter.

## Package formats

### PyInstaller binary (`binary`)

One-file bundle of `mariana.mstudio` plus stdlib and the staged app source
(`--add-data stage:app`). It excludes `torch`, `numpy` and `tkinter`: the launcher
bootstraps the heavy runtime into the user data directory, keeping the executable
small (~13 MiB on Linux) and independent of a system Python. On Linux the build
also exports the versioned release asset
`packages/dist/mstudio-<version>-linux-<arch>` used by the standalone-binary
self-update path. Linux binaries inherit the build host's glibc; build release
artifacts on the oldest distribution you support.

### AppImage (`appimage`)

`stage_appimage()` writes an AppDir with `AppRun`, `usr/bin/mstudio` (the
PyInstaller binary), `usr/lib/mstudio/app/`, the desktop entry, icons,
`.DirIcon` and AppStream metainfo. `AppRun` exports
`MARIANA_APP_ROOT=$APPDIR/usr/lib/mstudio/app` and execs the launcher. The
runtime and Studio data stay in the host user's `~/.local/share/mstudio`.

### Flatpak (`flatpak`)

The Flatpak runs on `org.freedesktop.Platform//25.08`, which ships Python 3.13.
It therefore packages the app source and a `/app/bin/mstudio` shell wrapper that
exports `MARIANA_APP_ROOT=/app/lib/mstudio/app`, `PYTHONPATH`, and execs
`/usr/bin/python3 -m mariana.mstudio`. No host-built executable enters the
sandbox, so the package is glibc-independent. `finish-args` cover the loopback
Studio URL and model downloads (`--share=network`), workspaces/models
(`--filesystem=home`), rendering (`--device=dri`, Wayland/X11) and audio.
`--talk-name=org.freedesktop.Flatpak` lets the in-app updater run
`flatpak-spawn --host flatpak install --user --reinstall` and relaunch with
`flatpak run`; the host commands restore the host XDG default directories
because the sandbox environment points `XDG_DATA_HOME` at
`~/.var/app/<id>/data`.

`build.py flatpak` stages `packages/dist/flatpak/` (manifest plus `files/`),
runs flatpak-builder when available (`flatpak-builder`, `FLATPAK_BUILDER`, or
`flatpak run --command=flatpak-builder org.flatpak.Builder`), installs the app
for the current user, and exports `mstudio-<version>-linux-<arch>.flatpak` with
`flatpak build-bundle`. Without flatpak-builder the staged manifest is left with
the exact build command printed.

When the builder runs as the `org.flatpak.Builder` Flatpak, flatpak-builder's
host `flatpak info` command inherits the sandbox `XDG_DATA_HOME`; a
user-installed SDK is therefore invisible unless the SDK/runtime are in that
data directory or installed system-wide.

### macOS app (`app`)

`stage_macos_bundle()` writes `mstudio.app/Contents/{Info.plist,MacOS/mstudio,
Resources/mstudio.icns,Resources/mstudio.png}`. `Info.plist` carries
`CFBundleIdentifier=com.cyfare.MarianaStudio`, the version, developer-tools
category and high-resolution support. The ICNS is a PNG-based `ic09` container
built without `iconutil`. The zip is created on macOS only.

### Windows (`windows`)

`stage_windows_bundle()` writes `mstudio.exe` into a portable folder; `build.py`
zips it. Windows icons are PNG-in-ICO containers built from the 180 px and
192 px Studio icons. `install.py` copies `mstudio.exe` into
`%LOCALAPPDATA%\Programs\mstudio\bin` and appends that directory to the user
`PATH` through `HKCU\Environment`.

## Release assets and self-update

`packages/build.py` writes the exact asset names the format-aware updater
expects into `packages/dist` and generates `SHA256SUMS-<version>.txt`:

| Format | Asset | Update action |
| --- | --- | --- |
| `binary` (Linux) | `mstudio-<version>-linux-<arch>` | atomic replace of the launcher binary |
| `appimage` | `mstudio-<version>-linux-<arch>.AppImage` | atomic replace of the AppImage |
| `flatpak` | `mstudio-<version>-linux-<arch>.flatpak` | host `flatpak install --user --reinstall` |
| `app` (macOS) | `mstudio-<version>-macos-<arch>.zip` | bundle swap beside `mstudio.app` |
| `windows` | `mstudio-<version>-windows-<arch>.zip` | rename running exe, place the new one |

`mstudio update` (and Studio's update job) selects the asset matching the
running install and CPU architecture, verifies
`SHA256SUMS-<version>.txt` when the release publishes it, installs atomically
and relaunches with the recorded launcher arguments. Studio then reconnects the
browser to the same port. See [update.md](update.md) for the complete flow and
Flatpak host-permission details.

## Per-user install and uninstall

`packaging.install()` writes atomically (temp file + `os.replace`) and records
installed paths in `<data-root>/.mstudio-install.json`:

- Linux: binary at `<data-root>/bin/mstudio`, `~/.local/bin/mstudio` symlink,
  desktop entry, hicolor PNG/SVG icons and AppStream metainfo.
- macOS: `~/Applications/mstudio.app` plus `~/.local/bin/mstudio` symlink.
- Windows: `mstudio.exe` on the user `PATH`.
- `--source`: a generated launcher that exports `PYTHONPATH` to the checkout and
  runs `python -m mariana.mstudio`.

`packaging.uninstall()` removes recorded files, known desktop assets and the
symlink only when it points at our binary or was recorded. It keeps the Studio
data root, `agent-workspace/`, models and the prepared runtime, and never
deletes an unrelated `mstudio` file it did not install.

## Metadata and validation

- Desktop entry: `Development;IDE;`, `Exec=mstudio` (or the absolute installed
  command), `Icon=com.cyfare.MarianaStudio`, `X-AppImage-Version`.
- AppStream: `com.cyfare.MarianaStudio`, CC0 metadata license, AGPL-3.0-only
  project license, `<developer id="com.cyfare">`, launchable desktop id and
  `mstudio` binary. `appstreamcli validate --no-net` accepts it.
- `desktop-file-validate` accepts the desktop entry.
- `tests/test_mstudio.py` covers platform data roots, checkout detection,
  frozen app copying, CLI dispatch, packaged bootstrap/reexec (including install
  format and launcher metadata), packaged `mstudio update`, runtime reuse and uv
  fallback.
- `tests/test_packaging.py` covers app staging, desktop/AppStream/plist
  rendering, ICO/ICNS containers, AppImage/Flatpak/macOS/Windows layouts,
  release asset names, per-platform install paths, install/dry-run/uninstall
  and preservation of unrelated files.
- `tests/test_update.py` covers git updates, install-format detection for every
  packaged variant, release asset selection, download caps/cancellation/redirect
  refusal, checksum verification, atomic per-format installers, relaunch and
  the packaged CLI.

## Known limits

- Packaged builds self-update from GitHub release assets when the install target
  is writable (or, for Flatpak, when the host `flatpak-spawn` bridge is present).
  Read-only installs (for example an AppImage in `/opt`) and releases missing
  the matching asset are reported in the preflight and fall back to the release
  page; replace those manually.
- Flatpak updates install into the host user installation
  (`~/.local/share/flatpak`) and shadow a system-wide copy until the system copy
  catches up or `flatpak uninstall --user` removes the override. The preflight
  restores host XDG defaults for the host command because `flatpak-spawn --host`
  otherwise forwards the sandbox `XDG_DATA_HOME`.
- Flatpak GPU acceleration depends on the host exposing devices to the sandbox;
  `mstudio setup --device cpu` is the predictable default inside Flatpak.
- macOS bundles and Windows executables are unsigned; Gatekeeper and SmartScreen
  require the usual first-run confirmation. Build them on their own OS.
- Linux binaries/AppImages inherit the build host's glibc; release builds
  should use the oldest supported distribution or a CI runner.
