# Mariana Studio packages — `mstudio`

`mstudio` is the single command that opens Mariana Studio, the way `zed` opens
Zed. It defaults to `studio`, forwards the Mariana model CLI commands
(`train`, `gen`, `think`, `bench`, `export`, `ncm`), and works from a git
checkout or from a packaged build on Linux, macOS and Windows.

This folder builds and installs it:

| Path | What it is |
| --- | --- |
| `mstudio`, `mstudio.cmd` | Run `mstudio` directly from a checkout without installing. |
| `build.py` | Builds the PyInstaller binary, AppImage, Flatpak, macOS app and Windows zip. |
| `install.py` | Installs or removes the per-user `mstudio` command and desktop integration. |
| `entry.py` | PyInstaller entry point for the standalone launcher. |
| `assets/` | Application icon (`mstudio.png`, `mstudio.svg`). |
| `dist/` | Build output (git-ignored). |

## Try it from a checkout

```bash
./packages/mstudio --version       # mstudio 2.4.4 (Mariana Studio)
./packages/mstudio                 # opens Studio
./packages/mstudio --no-browser    # print the URL instead of opening a window
./packages/mstudio runtime         # show the GIL/nogil checkout lanes
./packages/mstudio --help
```

From a checkout, `mstudio` selects the same `.venv-nogil` / `.venv` lane that
`python mariana.py` uses and accepts `--gil` and `--nogil`. Windows users run
`packages\mstudio.cmd`.

## Install the `mstudio` command

```bash
python packages/install.py              # build the binary, then install it for this user
python packages/install.py --source     # development: a launcher that runs this checkout
python packages/install.py status
python packages/install.py uninstall
```

Options: `--binary PATH` installs an existing binary or `mstudio.app` instead
of building one; `--no-desktop` skips the desktop entry, icon and AppStream
metadata; `--dry-run` prints the planned actions without changing files.

| OS | `mstudio` command | Installed app | Desktop integration |
| --- | --- | --- | --- |
| Linux | `~/.local/bin/mstudio` → `~/.local/share/mstudio/bin/mstudio` | binary in `~/.local/share/mstudio/bin/` | `~/.local/share/applications/com.cyfare.MarianaStudio.desktop`, hicolor icons, AppStream metainfo |
| macOS | `~/.local/bin/mstudio` → `~/Applications/mstudio.app/Contents/MacOS/mstudio` | `~/Applications/mstudio.app` | Finder/Dock via the `.app` bundle and icon |
| Windows | `%LOCALAPPDATA%\Programs\mstudio\bin\mstudio.exe` on the user `PATH` | same folder | Start by name after opening a new terminal |

`XDG_DATA_HOME` and `XDG_BIN_HOME` are honoured on Linux. Uninstalling removes
the command, binary, desktop files and install record; **user data and the
prepared Python runtime are kept**.

## Build targets

```bash
python packages/build.py binary      # PyInstaller single-file launcher
python packages/build.py appimage    # Linux AppImage (builds the binary first)
python packages/build.py flatpak     # Linux Flatpak; builds/installs when flatpak-builder exists
python packages/build.py app         # macOS mstudio.app + zip
python packages/build.py windows     # Windows portable folder + zip
python packages/build.py all         # every target supported on this OS
python packages/build.py --list
python packages/build.py --clean
```

Artifacts land in `packages/dist/`:

| Target | Host | Output |
| --- | --- | --- |
| `binary` | Linux, macOS, Windows | `dist/binary/<os>-<arch>/mstudio` (`mstudio.exe` on Windows); Linux also exports `dist/mstudio-<version>-linux-<arch>` |
| `appimage` | Linux | `dist/mstudio-<version>-linux-<arch>.AppImage` |
| `flatpak` | Linux | `dist/flatpak/` sources + build, a user Flatpak install, and `dist/mstudio-<version>-linux-<arch>.flatpak` |
| `app` | macOS | `dist/macos/mstudio.app` and `dist/mstudio-<version>-macos-<arch>.zip` |
| `windows` | Windows | `dist/windows/mstudio/mstudio.exe` and `dist/mstudio-<version>-windows-<arch>.zip` |

Every build run also writes `dist/SHA256SUMS-<version>.txt` for the versioned
release assets so the format-aware updater can verify its download.

Prerequisites:

- **PyInstaller** for `binary`, `appimage`, `app` and `windows`
  (`pip install pyinstaller`; `build.py` also uses a `pyinstaller` on `PATH`).
- **appimagetool** for `appimage`: `build.py` uses `APPIMAGETOOL`, an
  `appimagetool` on `PATH`, or downloads the official release into
  `packages/dist/tools/`.
- **flatpak-builder** for `flatpak`: a `flatpak-builder` on `PATH`,
  `FLATPAK_BUILDER`, or `org.flatpak.Builder` from Flathub, plus the
  `org.freedesktop.Sdk//25.08` runtime:
  ```bash
  flatpak install flathub org.flatpak.Builder org.freedesktop.Sdk//25.08
  ```
  Without flatpak-builder the manifest and `files/` tree are still staged so a
  release pipeline can build them. When using the `org.flatpak.Builder` app,
  install the SDK system-wide (not with `--user`): the Builder's host commands
  only see the system Flatpak installation. A `flatpak-builder` on `PATH` works
  with a user-installed SDK.

Build each artifact on its own OS: `app` on macOS, `windows` on Windows.
On Linux, the PyInstaller binary and AppImage inherit the build host's glibc;
build release artifacts on the oldest distribution you support (or a CI runner
such as Ubuntu 22.04) for the widest compatibility. The Flatpak does not embed
the binary — it runs the app source on the freedesktop runtime's Python, so it
is independent of the build host's glibc.

## How the launcher works

```mermaid
flowchart LR
    Cmd["mstudio"] --> Checkout{"git checkout?"}
    Checkout -- yes --> Lanes["Re-exec into .venv-nogil / .venv\n(mariana.py lane selection)"]
    Checkout -- no --> Runtime{"prepared runtime?"}
    Runtime -- no --> Bootstrap["Create venv in user data dir,\ninstall requirements, verify"]
    Runtime -- yes --> Launch
    Bootstrap --> Launch["python -m mariana.mstudio"]
    Launch --> Studio["Studio server + app window"]
```

- **Source checkout:** `mstudio` re-execs into the project's selected virtual
  environment with `python -m mariana studio ...`, so it mirrors `mariana.py`
  exactly (`ensure_core`, `--gil`/`--nogil`, `setup`, `update`, `runtime`).
- **Packaged build (binary, AppImage, macOS app, Windows exe):** the first
  launch copies the bundled app source to the user data directory and prepares
  a runtime virtual environment there. It uses a system CPython 3.10+ when one
  is available, otherwise it installs `uv` and a managed CPython automatically.
  `requirements.txt` (GPU-first wheel with CPU fallback) is installed, then
  `mstudio` re-execs into the runtime. Later launches reuse it immediately.
- **Flatpak:** `/app` is read-only and the runtime already ships Python 3.13,
  so the wrapper runs `python3 -m mariana.mstudio`; the same per-user runtime is
  created under the sandbox's `~/.var/app/.../data/mstudio`.

Runtime commands in a packaged build:

```bash
mstudio setup                      # prepare/repair the runtime (auto profile)
mstudio setup --device cpu         # smaller CPU-only PyTorch wheel
mstudio setup --extras export      # optional groups: data,export,finetune,browser,voice
mstudio setup --recreate           # rebuild the runtime environment
mstudio runtime                    # app, Studio data root and runtime paths
```

`mstudio update` updates a git checkout with git and packaged builds in place:
it downloads the matching release asset, verifies `SHA256SUMS-<version>.txt`
when published, installs atomically and relaunches the outer AppImage, binary,
Flatpak, macOS app or Windows executable with the original arguments. Studio
offers **Update now** for packaged builds and restarts automatically when the
job finishes. See [`docs/update.md`](../docs/update.md).

### Data and environment variables

| Location | Linux (incl. AppImage) | macOS | Windows | Flatpak |
| --- | --- | --- | --- | --- |
| Studio data root | `~/.local/share/mstudio` | `~/Library/Application Support/mstudio` | `%LOCALAPPDATA%\mstudio` | `~/.var/app/com.cyfare.MarianaStudio/data/mstudio` |
| Runtime venv | `<root>/runtime/venv` | `<root>/runtime/venv` | `<root>\runtime\venv` | `<root>/runtime/venv` |
| App source copy | `<root>/app` | `<root>/app` | `<root>\app` | `/app/lib/mstudio/app` |

`--root PATH` or `MARIANA_ROOT` selects another Studio data root;
`MARIANA_RUNTIME_DIR` moves the runtime; `MARIANA_RUNTIME_PYTHON` selects an
existing interpreter; `MARIANA_APP_ROOT` marks a bundled app source directory.

## Flatpak details

The manifest is `com.cyfare.MarianaStudio.yml`, staged with a `files/` tree by
`build.py flatpak`. `finish-args` allow:

- `--share=network` — first-run PyTorch download, model downloads, and the
  loopback Studio URL (`http://127.0.0.1:8765`) reachable from the host browser.
- `--filesystem=home` — IDE workspaces, `models/`, `datasets/` and exports.
- `--device=dri`, Wayland/X11 and PulseAudio — rendering and voice features.
- `--talk-name=org.freedesktop.Flatpak` — self-update and relaunch through
  `flatpak-spawn --host flatpak install --user --reinstall` and `flatpak run`.
  The updater restores host XDG defaults for those commands because the sandbox
  `XDG_DATA_HOME` points at `~/.var/app/com.cyfare.MarianaStudio/data`.

Install/run:

```bash
# built and installed for the current user by `python packages/build.py flatpak`
flatpak run com.cyfare.MarianaStudio
flatpak run com.cyfare.MarianaStudio setup --device cpu   # recommended in the sandbox
flatpak run com.cyfare.MarianaStudio --no-browser --port 8765

# or install the single-file bundle elsewhere
flatpak install --user ./packages/dist/mstudio-2.4.4-linux-x86_64.flatpak

# optional `mstudio` alias on PATH
ln -sf "$HOME/.local/share/flatpak/exports/bin/com.cyfare.MarianaStudio" \
       "$HOME/.local/bin/mstudio"

flatpak uninstall --user com.cyfare.MarianaStudio
```

Use `setup --device cpu` inside the Flatpak: CUDA/NVIDIA drivers are not
normally exposed to the sandbox, so the default GPU-first wheel is wasted
bandwidth and falls back to CPU. Data and the runtime stay in
`~/.var/app/com.cyfare.MarianaStudio/data/mstudio`.

## AppImage, macOS and Windows notes

- **AppImage:** `chmod +x packages/dist/mstudio-*.AppImage` then run it. The
  AppImage extracts its bundled app source and keeps the runtime in
  `~/.local/share/mstudio`, like the standalone binary. If FUSE is unavailable,
  run with `--appimage-extract-and-run`. Updating replaces the AppImage file
  atomically and relaunches it; keep it in a writable folder.
- **macOS:** unzip `mstudio-<version>-macos-<arch>.zip` and move `mstudio.app`
  to `/Applications` (or use `python packages/install.py --binary mstudio.app`).
  Release builds are unsigned; Gatekeeper requires right-click → Open the first
  time, or `xattr -dr com.apple.quarantine mstudio.app`. The app's data lives in
  `~/Library/Application Support/mstudio`.
- **Windows:** unzip `mstudio-<version>-windows-<arch>.zip` and run
  `mstudio\mstudio.exe`, or use `python packages\install.py` to add it to the
  user `PATH`. Open a new terminal after the installer updates `PATH`. The
  first launch prepares `%LOCALAPPDATA%\mstudio\runtime` and downloads PyTorch.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| First launch takes a while or downloads a lot | It is installing PyTorch. Use `mstudio setup --device cpu` for the smaller CPU wheel, or wait for the one-time install to finish. |
| `mstudio runtime` shows no python | Run `mstudio setup` (or `mstudio setup --recreate`). |
| A runtime is broken after changing Python or requirements | `mstudio setup --recreate`. |
| `PyInstaller is required` during build | `pip install pyinstaller` into the interpreter running `packages/build.py`, or put `pyinstaller` on `PATH`. |
| `flatpak-builder is not installed` | `flatpak install flathub org.flatpak.Builder org.freedesktop.Sdk//25.08` and rebuild. |
| `mstudio update` says the update format could not be determined | Run the installed AppImage, packaged binary, Flatpak or app bundle (not a loose app-source folder); it updates in place or explains the missing Flatpak host bridge / read-only target. |
