# Setup

`python mariana.py setup` prepares a working Mariana environment on Linux,
macOS and Windows in one command. It chooses a CPython interpreter, creates a
GIL fallback environment in `.venv`, creates the free-threaded `.venv-nogil`
lane, installs the fixed requirements files inside both, and verifies that
PyTorch and NumPy import. `uv` is installed automatically when it is missing so
the free-threaded lane can be created without a manual step.

The command runs before PyTorch is imported, so it works on a fresh checkout
where nothing is installed yet. It never installs into the system interpreter,
so PEP 668 ("externally managed environment") distributions are left untouched.

## Quick start

```bash
git clone https://github.com/CYFARE/Mariana-Studio.git
cd Mariana-Studio
python mariana.py setup
python mariana.py studio
```

The `mariana.py` wrapper re-execs into the free-threaded `.venv-nogil` lane by
default, so no activation step is required after setup. Activate the default
environment only for direct tools such as `pip`, `pytest` or `pyflakes`:

```bash
# Linux / macOS — the default free-threaded lane
source .venv-nogil/bin/activate

# Windows (cmd)
.venv-nogil\Scripts\activate

# Windows (PowerShell)
.venv-nogil\Scripts\Activate.ps1
```

Use `.venv` instead when you deliberately want the GIL fallback (`python
mariana.py --gil ...`).

Without activation, call the environment directly:

```bash
.venv-nogil/bin/python mariana.py studio         # Linux / macOS
.venv-nogil\Scripts\python.exe mariana.py studio # Windows
```

Set `MARIANA_NO_VENV=1` to stop the wrapper from selecting a project environment
(for example when you deliberately want another interpreter).

Re-running `setup` is safe: it reuses `.venv` and a verified `.venv-nogil`,
upgrades pip and applies the selected requirements to both. A lane that is
missing its interpreter or pip is repaired automatically. Changing `--python`
to a different `major.minor` line requires `--recreate`, because an existing
virtual environment keeps the interpreter it was built with. Run `--recreate`
from outside both lanes: setup refuses before changing anything when the
running interpreter lives in `.venv` or `.venv-nogil`, because rebuilding would
delete the environment in use.

## How the environment is selected

`python mariana.py ...` and `python -m mariana ...` prefer the verified
free-threaded `.venv-nogil` lane, then fall back to `.venv` (or a legacy `venv`)
next to the checkout. When the current interpreter is the system Python, the
wrapper re-executes itself with the lane interpreter and marks the child with
`MARIANA_VENV_ACTIVE=1`, so this happens once and never loops. An already active
virtual environment is respected; pass `--nogil` to move an activated GIL or
conda environment to the free-threaded lane explicitly.

This matters beyond imports: Studio installs optional requirements with the
interpreter that runs the server. Starting Studio through the wrapper therefore
means pip installs into the selected lane, while PEP 668 distributions such as
Arch, Debian and Fedora never see a system-wide install. Setup records lane
metadata in `.venv-nogil/.mariana-nogil.json`; a lane marked `"ready": false`
after a failed install is never selected automatically.

Set `MARIANA_NO_VENV=1` to keep the current interpreter. Set `MARIANA_VENV` to
the path of a custom environment created with `--venv`. The `setup`, `update`
and `--help` paths always work without the venv.

## Flags

| Flag | Meaning |
| --- | --- |
| `--python VERSION` | CPython line or exact patch, e.g. `3.14` or `3.14.2`. Default: the line of the interpreter running setup. |
| `--venv PATH` | GIL fallback environment directory. Default: `.venv` in the checkout; the wrapper honours `MARIANA_VENV`. |
| `--device auto` | `requirements.txt`, the GPU-first wheel with automatic CPU fallback. Default. |
| `--device cpu` | `requirements-cpu.txt`, the small CPU-only wheel. |
| `--device cuda` | `requirements-cuda.txt`, the CUDA wheel (identical to the default on purpose). |
| `--device xpu` | `requirements-xpu.txt`, the Intel Arc / XPU wheel. |
| `--extras LIST` | Comma-separated optional groups: `data`, `export`, `finetune`, `browser`, or `all`. |
| `--recreate` | Delete and rebuild the existing GIL and free-threaded environments. Refuses to delete a directory that is not a venv. |
| `--no-nogil` | Skip the free-threaded lane and keep `.venv` only. |
| `--no-uv` | Never download uv; use an installed uv or a free-threaded Python already on `PATH`. |
| `--install-pyenv` | Clone pyenv into `PYENV_ROOT` (or `~/.pyenv`) when it is missing. |
| `--no-pyenv` | Ignore pyenv and use an installed interpreter, for CI or a distro-managed Python. |

Examples:

```bash
# CPU-only server
python mariana.py setup --device cpu

# Intel Arc graphics
python mariana.py setup --device xpu

# Reproducible Python line plus every optional toolchain
python mariana.py setup --python 3.14 --extras all

# Existing virtual environment that should be rebuilt
python mariana.py setup --recreate
```

## Interpreter policy

1. If `--python` is omitted, setup requests the same `major.minor` as the
   interpreter running the command, when that line is at least Python 3.10.
   Otherwise it requests 3.12.
2. When pyenv is found (through `PATH`, `PYENV_ROOT`, or `~/.pyenv`), setup uses
   it. An installed matching version is reused; otherwise the newest patch is
   installed with `pyenv install`. Installing CPython compiles it, so the first
   run can take several minutes.
3. Without pyenv, setup accepts an installed interpreter on `PATH` (for example
   `python3.13`). If none matches, it stops with the exact pyenv command to run.
4. `--install-pyenv` clones pyenv when it is absent. `--no-pyenv` skips the
   version manager entirely.
5. Setup looks for `uv` in `MARIANA_UV`, `PATH` and the official `~/.local/bin`
   location. When it is missing, setup downloads and runs the official installer
   with `UV_NO_MODIFY_PATH=1`, so your shell profile is not edited. A failed uv
   download is a warning; the GIL lane still finishes.
6. The free-threaded lane uses an existing `python3.14t`/`python3.13t` when one
   is available, otherwise uv installs a managed free-threaded CPython. If no
   free-threaded build or wheel is available, setup keeps the GIL lane and says
   so instead of leaving a half-built `.venv-nogil`.

The project supports Python 3.10 and newer. Lines newer than the newest tested
one (3.15) are allowed, with a warning, as long as pip can find wheels.

When `--install-pyenv` clones pyenv, the checkout lives at `PYENV_ROOT` (or
`~/.pyenv`). Setup uses it directly, so no shell configuration is required for
Mariana. To use the same pyenv from other terminals, add it to your shell:

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
```

On Windows, add `%USERPROFILE%\.pyenv\pyenv-win\bin` and
`%USERPROFILE%\.pyenv\pyenv-win\shims` to `PATH` instead.

## Requirements

| Group | File | Installs |
| --- | --- | --- |
| core (default) | `requirements.txt` | PyTorch and NumPy, GPU-first with CPU fallback |
| CPU | `requirements-cpu.txt` | CPU-only PyTorch wheels |
| CUDA | `requirements-cuda.txt` | CUDA PyTorch wheels |
| XPU | `requirements-xpu.txt` | Intel XPU PyTorch wheels |
| `data` | `requirements-data.txt` | Hugging Face datasets, Hub client, Parquet |
| `export` | `requirements-export.txt` | GGUF, ONNX, ONNX Runtime, safetensors |
| `finetune` | `requirements-finetune.txt` | Transformers and safetensors |
| `voice` | `requirements-voice.txt` | Local speech-to-text with faster-whisper |
| `browser` | `requirements-browser.txt` | Playwright and the matching Chromium build for the IDE browser panel |

Only one device profile is installed at a time. Optional groups are installed
after the core runtime; if one fails, setup reports the failure, keeps the
working core environment and exits successfully so training can still start.
The `browser` group also runs `python -m playwright install chromium`; Studio's
Dependencies view can install the same group later if it was skipped.

## What setup verifies

Inside each environment, setup imports `torch` and `numpy`, prints their
versions and reports whether CUDA, XPU or MPS is available. A failed import in
the GIL lane is an error that names the interpreter and virtual environment
involved; a missing device is not, because Mariana falls back to CPU. The
free-threaded lane is verified separately: if its interpreter, pip or wheel
install is incomplete, setup marks it `"ready": false`, prints why, and the
wrapper keeps using the GIL lane until the next successful setup.

## Troubleshooting

**`Could not create a virtual environment` on Debian/Ubuntu.** The `venv`
module is a separate package:

```bash
sudo apt install python3-venv
```

**`pyenv install` fails while compiling.** pyenv needs a C toolchain and the
development headers. On Debian/Ubuntu:

```bash
sudo apt install build-essential libssl-dev zlib1g-dev libbz2-dev \
  libreadline-dev libsqlite3-dev libffi-dev liblzma-dev
```

macOS users need the Xcode command-line tools (`xcode-select --install`).
Windows users of pyenv-win get a prebuilt installer instead of a compile.

**`pyenv has no CPython 3.x to install`.** Update the pyenv checkout
(`git pull`) or choose a line it knows: `python mariana.py setup --python 3.13`.

**No matching wheels.** A brand-new CPython line may not have PyTorch wheels
for your platform yet. Choose the previous line:

```bash
python mariana.py setup --python 3.13 --recreate
```

**Corporate proxy.** Set the usual pip variables before running setup, for
example `HTTPS_PROXY` and `PIP_CERT`; setup forwards the environment to pip.

**uv could not be downloaded.** Corporate networks or offline machines can skip
it with `python mariana.py setup --no-uv`. Setup will use an existing
`python3.14t` when one is on `PATH`; otherwise it keeps the GIL lane. Set
`MARIANA_UV=/path/to/uv` to use a local binary and `UV_INSTALL_DIR` to choose
where the automatic installer writes it.

**The free-threaded lane has no python or pip.** Run setup again; it detects a
lane without an interpreter or pip, rebuilds it with `uv venv --seed`, and only
marks the lane ready after both work. `--recreate` forces a clean rebuild of
both lanes. The older manual route remains available:

```bash
python scripts/venv_matrix.py create --install --recreate
```

**`The GIL and free-threaded environments resolve to the same or nested paths`.**
`--venv` and `MARIANA_NOGIL_VENV` must point to separate folders, and neither
may contain the other. This guard keeps a lane rebuild from deleting the other
environment. Choose distinct paths or unset `MARIANA_NOGIL_VENV`.

**Studio says `pip refused to install ... externally managed`.** Studio was
started with the system Python, so pip correctly refused a system-wide install.
Restart it through the wrapper (which selects the free-threaded lane, then
`.venv`, automatically):

```bash
python mariana.py studio
```

Then retry the dependency panel. `.venv-nogil/bin/python mariana.py studio`
(`.venv-nogil\Scripts\python.exe mariana.py studio` on Windows) does the same
thing without relying on the wrapper; use `.venv` instead for the GIL lane.

**Remove the environments.** Delete `.venv` and `.venv-nogil` (`.gitignore`
already excludes both). The system interpreter and pyenv installations are
unaffected.

## Free-threaded lane

The free-threaded lane is created by `setup` and used by default when verified:

```bash
python mariana.py setup
python mariana.py studio              # free-threaded lane by default
python mariana.py --gil studio        # force the GIL environment
python scripts/venv_matrix.py status
python mariana.py runtime             # interpreter, torch build and GPU per lane
```

`setup` installs uv automatically when needed, seeds pip into the lane, installs
the same requirements profile as `.venv`, and verifies the lane before writing
the ready marker. Re-run `python scripts/venv_matrix.py create --install
--profile auto --reinstall` when you deliberately want to replace a CPU-only
wheel or repair the lane outside setup. The default profile is the GPU-first
`auto`; use `--profile cpu` for a deliberately small lane, `--profile cuda|xpu`
to pin a wheel index, and `--extras all` for the optional groups.

## Cross-platform behavior

- **Windows:** setup uses `Scripts/python.exe` and `Scripts/Activate.ps1`, runs the
  uv installer with PowerShell (using pwsh only when PowerShell is absent), and
  retries read-only venv files before reporting a locked environment.
  `UV_INSTALL_DIR` defaults to `%USERPROFILE%\.local\bin` and `--no-uv` skips the
  download entirely.
- **Linux / macOS:** setup uses `bin/python`, `bin/activate` and the official
  shell installer. `uv` is installed without editing shell profiles; setup and
  the wrapper use the returned path directly.
- **Offline or proxied hosts:** a failed uv download is a warning, not a setup
  failure. Setup reuses an existing `.venv-nogil`, and otherwise leaves the GIL
  lane in place. Set `HTTPS_PROXY` / `PIP_CERT` for pip, `MARIANA_UV` for a local
  uv binary, and `UV_INSTALL_DIR` for a writable installer location.
- **Locked environments:** if Windows or antivirus keeps a venv file open, setup
  names the path and asks you to close Studio or the terminal using it. Run
  `--recreate` after closing, and no partial lane is selected by the wrapper.
- **Python without `venv` or `ensurepip`:** use `--no-pyenv` with an interpreter
  that provides them, or install the distro package (for example
  `sudo apt install python3-venv` on Debian/Ubuntu). Setup reports the exact
  interpreter and command when it cannot continue.

## Related

- [Readme quick start](../README.md#quick-start)
- [Parallel Python venvs](parallel-python.md)
- [Update the checkout](update.md)
- [Engineering standard](../AGENTS.md)
