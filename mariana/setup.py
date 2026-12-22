"""Create the pyenv interpreter and virtual environment used by ``mariana setup``.

The module is deliberately torch-free and dependency-free: it is the first
command a fresh checkout runs, on any OS, before anything is installed.  It
never installs into the system interpreter, so distributions that mark Python
as externally managed (PEP 668) are left untouched.

The steps are: choose a CPython line with pyenv when available, create a
virtual environment, install one ``requirements*.txt`` profile inside it, then
verify that PyTorch and NumPy import from that environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from .runtime import (NOGIL_ACTIVE, NOGIL_ENV, accelerator, configured_nogil_venv,
                      nogil_python, torch_capabilities)

MIN_PYTHON = (3, 10)
KNOWN_GOOD_MAX = (3, 15)
FALLBACK_PYTHON = "3.12"
DEFAULT_VENV = ".venv"
PYENV_REPOSITORY = "https://github.com/pyenv/pyenv.git"
PYENV_WIN_REPOSITORY = "https://github.com/pyenv-win/pyenv-win.git"
UV_INSTALL_URL = "https://astral.sh/uv/install.sh"
UV_INSTALL_PS1_URL = "https://astral.sh/uv/install.ps1"
UV_DOWNLOAD_TIMEOUT = 60.0
UV_INSTALL_TIMEOUT = 600.0
NOGIL_MARKER = ".mariana-nogil.json"
FREE_THREADED_REQUESTS = ("3.14t", "3.13t")
COMMAND_TIMEOUT = 120.0
VERIFY_TIMEOUT = 600.0

DEVICE_REQUIREMENTS = {
    "auto": "requirements.txt",
    "cpu": "requirements-cpu.txt",
    "cuda": "requirements-cuda.txt",
    "xpu": "requirements-xpu.txt",
}
EXTRAS = {
    "data": "requirements-data.txt",
    "export": "requirements-export.txt",
    "finetune": "requirements-finetune.txt",
    "browser": "requirements-browser.txt",
    "voice": "requirements-voice.txt",
}
_VERSION = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")
_VERSION_FIELD = re.compile(r"^(\d+\.\d+(?:\.\d+)?)")
VERIFY_SCRIPT = (
    "import json\n"
    "import numpy, torch\n"
    "print(json.dumps({\n"
    "    'torch': torch.__version__,\n"
    "    'numpy': numpy.__version__,\n"
    "    'cuda': bool(torch.cuda.is_available()),\n"
    "    'xpu': bool(getattr(torch, 'xpu', None) and torch.xpu.is_available()),\n"
    "    'mps': bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()),\n"
    "}))\n"
)


class SetupError(RuntimeError):
    """Setup could not finish; the message says what to do next."""


# ---------------------------------------------------------------------------
# Versions and paths
# ---------------------------------------------------------------------------
def repository_root() -> Path:
    """The checkout that contains this package."""
    return Path(__file__).resolve().parents[1]


def _home_directory() -> Path | None:
    """The user's home, or ``None`` in a container without HOME/USERPROFILE."""
    try:
        return Path.home()
    except (RuntimeError, KeyError):
        return None


def version_tuple(value: object) -> tuple[int, ...] | None:
    """``"3.14"`` -> ``(3, 14)``; anything that is not a version -> ``None``."""
    match = _VERSION.match(str(value or "").strip())
    if not match:
        return None
    return tuple(int(part) for part in match.groups() if part is not None)


def version_matches(candidate: object, requested: object) -> bool:
    """True when ``candidate`` is ``requested`` or one of its patch releases."""
    left, right = version_tuple(candidate), version_tuple(requested)
    if not left or not right:
        return False
    return left[:len(right)] == right


def best_version(versions, requested: object) -> str | None:
    """The newest entry of ``versions`` that satisfies ``requested``."""
    matching = [str(item) for item in versions if version_matches(item, requested)]
    if not matching:
        return None
    return max(matching, key=lambda item: version_tuple(item) or ())


def default_python(version_info=None) -> str:
    """The CPython line to request: the running one when it is new enough."""
    info = version_info if version_info is not None else sys.version_info
    minor = getattr(info, "minor", 0)
    if getattr(info, "major", 0) == 3 and MIN_PYTHON[1] <= minor <= KNOWN_GOOD_MAX[1]:
        return f"3.{minor}"
    return FALLBACK_PYTHON


def require_supported(version: str) -> None:
    """Raise when ``version`` is too old for the package."""
    parts = version_tuple(version)
    if parts is None or parts[:2] < MIN_PYTHON:
        raise SetupError(
            f"Mariana needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer; "
            f"Python {version or '?'} does not qualify. "
            "Pass `--python 3.14` (or another stable line) and let setup use pyenv."
        )


def find_pyenv() -> Path | None:
    """Locate pyenv from ``PYENV_ROOT``, the usual install, or ``PATH``."""
    roots = []
    configured = os.environ.get("PYENV_ROOT")
    if configured:
        roots.append(Path(configured).expanduser())
    home = _home_directory()
    if home is not None:
        roots.append(home / ".pyenv")
    relatives = (
        "pyenv-win/bin/pyenv.bat",
        "pyenv-win/bin/pyenv.exe",
        "bin/pyenv",
        "bin/pyenv.exe",
    )
    for root in roots:
        for relative in relatives:
            candidate = root / relative
            if candidate.is_file():
                return candidate
    found = shutil.which("pyenv")
    return Path(found) if found else None


def venv_python(venv: Path, windows: bool | None = None) -> Path:
    """The interpreter path inside a virtual environment."""
    if windows is None:
        windows = os.name == "nt"
    return Path(venv) / ("Scripts/python.exe" if windows else "bin/python")


def project_venv_python(root: Path | None = None) -> Path | None:
    """The interpreter of an existing project virtual environment."""
    configured = os.environ.get("MARIANA_VENV")
    if configured:
        python = venv_python(Path(configured).expanduser())
        if python.is_file():
            return python
    base = Path(root or repository_root())
    for name in (DEFAULT_VENV, "venv"):
        python = venv_python(base / name)
        if python.is_file():
            return python
    return None


def _nogil_preference(explicit: bool | None) -> bool | None:
    """``True``/``False`` when forced, ``None`` for the default preference."""
    if explicit is not None:
        return explicit
    value = str(os.environ.get(NOGIL_ENV, "")).strip().lower()
    if not value or value == "auto":
        return None
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return None


def _exec_python(python: Path, module: bool, argv: list[str] | None,
                 nogil: bool) -> None:
    arguments = [str(python)]
    if module:
        arguments += ["-m", "mariana"]
    else:
        arguments.append(sys.argv[0])
    arguments += list(sys.argv[1:] if argv is None else argv)
    environment = {**os.environ, "MARIANA_VENV_ACTIVE": "1"}
    if nogil:
        environment[NOGIL_ACTIVE] = "1"
        environment["PYTHON_GIL"] = "0"
    os.execve(str(python), arguments, environment)


def _requested_device(argv: list[str] | None) -> str:
    """The explicit ``--device`` value, if the child command carries one."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    for index, argument in enumerate(arguments):
        if argument == "--device" and index + 1 < len(arguments):
            return str(arguments[index + 1]).lower()
        if argument.startswith("--device="):
            return argument.split("=", 1)[1].lower()
    return ""


def _warn_missing_gpu_lane(target: Path, argv: list[str] | None) -> None:
    """Warn once when an explicit GPU request lands in a CPU-only lane."""
    requested = _requested_device(argv)
    if requested not in {"cuda", "xpu", "mps"}:
        return
    capabilities = torch_capabilities(target)
    if capabilities is None or not capabilities.get("torch"):
        return
    if accelerator(capabilities):
        return
    profile = requested if requested in {"cuda", "xpu"} else "auto"
    print(f"The free-threaded lane has torch {capabilities.get('version')} without "
          f"{requested.upper()} support, so `--device {requested}` would fall back "
          f"to the CPU. Install a matching build with "
          f"`python scripts/venv_matrix.py create --install --profile {profile} "
          f"--reinstall`, or use `--gil` to train in the GIL lane. "
          f"Continuing in the free-threaded lane.")


def reexec_in_venv(module: bool = False, argv: list[str] | None = None,
                   nogil: bool | None = None) -> None:
    """Replace this process with the project venv interpreter when appropriate.

    ``python mariana.py ...`` from the system Python would otherwise make Studio's
    dependency installer call the system pip, which PEP 668 distributions reject.
    The child is marked with ``MARIANA_VENV_ACTIVE`` so this never loops, and
    ``MARIANA_NO_VENV=1`` keeps the current interpreter.

    The verified free-threaded lane is preferred by default.  ``--gil`` or
    ``MARIANA_NOGIL=0`` forces the GIL environment; ``--nogil`` makes a missing
    lane explicit with one hint.  An unavailable lane falls back silently in the
    default mode rather than failing a command that would otherwise work.
    """
    preference = _nogil_preference(nogil)
    disabled = os.environ.get("MARIANA_NO_VENV", "").strip().lower()
    if disabled in {"1", "true", "yes", "on"}:
        return
    venv_active = os.environ.get("MARIANA_VENV_ACTIVE") == "1"
    nogil_active = os.environ.get(NOGIL_ACTIVE, "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    inside_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    # A manually activated GIL/conda environment is the user's explicit choice;
    # only `--nogil` moves it to the free-threaded lane. Our own re-exec is
    # marked with MARIANA_VENV_ACTIVE and must never switch again.
    manual_venv = inside_venv and not venv_active
    if (preference is not False and not nogil_active
            and not (manual_venv and preference is not True)):
        if not venv_active or preference is True:
            target = nogil_python(root=repository_root())
            if target is None:
                if preference is True:
                    print("Free-threaded Python was requested, but .venv-nogil is "
                          "missing or not usable; run `python mariana.py setup` "
                          "(or `python scripts/venv_matrix.py create --install`). "
                          "Continuing with the GIL interpreter.")
                os.environ[NOGIL_ENV] = "0"
            elif Path(sys.executable).resolve() == target.resolve():
                # Already inside the lane, but a shell-level PYTHON_GIL=1 may
                # have re-enabled the GIL; relaunch once with it disabled.
                checker = getattr(sys, "_is_gil_enabled", None)
                if checker is not None and checker():
                    try:
                        _exec_python(target, module, argv, nogil=True)
                    except OSError:
                        pass
                return
            else:
                _warn_missing_gpu_lane(target, argv)
                try:
                    _exec_python(target, module, argv, nogil=True)
                except OSError as error:
                    print(f"Could not start the free-threaded interpreter ({error}); "
                          f"continuing with {sys.executable}.")
                    os.environ[NOGIL_ENV] = "0"
    if venv_active:
        return
    if inside_venv:
        return  # already inside a virtual environment; respect it

    python = project_venv_python()
    if python is None:
        return
    if Path(sys.executable).resolve() == python.resolve():
        return

    try:
        _exec_python(python, module, argv, nogil=False)
    except OSError as error:
        print(f"Could not start the project virtual environment ({error}); "
              f"continuing with {sys.executable}.")


def can_recreate(venv: Path) -> bool:
    """Only delete a directory that really is a virtual environment."""
    return Path(venv).is_dir() and (Path(venv) / "pyvenv.cfg").is_file()


def _remove_venv(venv: Path, label: str = "virtual environment") -> None:
    """Remove a venv, retrying read-only files and explaining a locked path."""
    def writable(path: Path) -> None:
        try:
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE | stat.S_IEXEC)
        except OSError:
            pass

    try:
        shutil.rmtree(venv)
        return
    except OSError:
        # Windows often marks venv files read-only; make one retry possible.
        for folder, _, files in os.walk(venv):
            writable(Path(folder))
            for name in files:
                writable(Path(folder) / name)
    try:
        shutil.rmtree(venv)
    except OSError as error:
        raise SetupError(
            f"Could not remove the {label} at {venv}: {error}. Close Studio and any "
            "terminal using this environment, then run setup again."
        ) from None


def venv_version(venv: Path) -> str | None:
    """The CPython version recorded in ``pyvenv.cfg``."""
    try:
        text = (Path(venv) / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for key in ("version", "version_info"):
        for line in text.splitlines():
            name, _, value = line.partition("=")
            if name.strip() != key:
                continue
            match = _VERSION_FIELD.match(value.strip())
            if match:
                return match.group(1)
    return None


def requirements_for(device: str) -> str:
    """The requirements file that matches a device profile."""
    try:
        return DEVICE_REQUIREMENTS[device]
    except KeyError:
        raise SetupError(
            f"Unknown device profile {device!r}; choose auto, cpu, cuda or xpu."
        ) from None


def parse_extras(value: str) -> list[str]:
    """Parse ``data,export`` (or ``all``) into a validated, stable order."""
    items = [part.strip().lower() for part in str(value or "").split(",") if part.strip()]
    if not items:
        return []
    if "all" in items:
        return list(EXTRAS)
    unknown = [item for item in items if item not in EXTRAS]
    if unknown:
        raise SetupError(
            f"Unknown optional group(s): {', '.join(unknown)}. "
            f"Choose from {', '.join(EXTRAS)}, or use `--extras all`."
        )
    return [name for name in EXTRAS if name in items]


# ---------------------------------------------------------------------------
# Running commands
# ---------------------------------------------------------------------------
def _tail(output: str, limit: int = 12) -> str:
    lines = [line.strip() for line in str(output or "").splitlines() if line.strip()]
    return "\n".join(lines[-limit:])


def _capture(command: list[str], env: dict | None = None,
             timeout: float | None = None) -> tuple[int, str]:
    """Run a short command and return ``(exit_code, combined_output)``."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout or COMMAND_TIMEOUT, env=env,
        )
    except FileNotFoundError:
        raise SetupError(
            f"{command[0]} is not installed; install it and run setup again."
        ) from None
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SetupError(f"Could not run {command[0]}: {error}") from None
    output = "\n".join(part for part in (result.stdout, result.stderr) if part)
    return result.returncode, output


def _stream_with_env(command: list[str], what: str,
                     env: dict | None = None) -> None:
    """Run a long command with the user's terminal and an optional environment."""
    try:
        subprocess.run(command, check=True, env=env)
    except FileNotFoundError:
        raise SetupError(
            f"{what} needs {command[0]}, which is not installed; install it and try again."
        ) from None
    except subprocess.CalledProcessError as error:
        raise SetupError(
            f"{what} failed (exit code {error.returncode}); the error is printed above."
        ) from None
    except OSError as error:
        raise SetupError(f"{what} could not start: {error}") from None


def _stream(command: list[str], what: str) -> None:
    """Run a long command with the user's terminal attached."""
    _stream_with_env(command, what)


# ---------------------------------------------------------------------------
# pyenv
# ---------------------------------------------------------------------------
def _pyenv_command(pyenv: Path, arguments: list[str]) -> list[str]:
    """Build a pyenv invocation, going through cmd.exe for pyenv-win."""
    if Path(pyenv).suffix.lower() in {".bat", ".cmd"}:
        return ["cmd", "/c", str(pyenv), *arguments]
    return [str(pyenv), *arguments]


def _numeric_versions(output: str) -> list[str]:
    """Keep the plain CPython versions in a pyenv listing."""
    versions = []
    for line in str(output or "").splitlines():
        value = line.strip()
        if version_tuple(value) is not None:
            versions.append(value)
    return versions


def installed_versions(pyenv: Path) -> list[str]:
    """CPython versions that pyenv already manages."""
    code, output = _capture(_pyenv_command(Path(pyenv), ["versions", "--bare"]))
    if code != 0:
        raise SetupError(
            f"Could not list the pyenv versions:\n{_tail(output)}\n"
            "Run `pyenv versions` by hand, then try setup again."
        )
    return _numeric_versions(output)


def available_versions(pyenv: Path) -> list[str]:
    """CPython versions that pyenv knows how to install."""
    code, output = _capture(_pyenv_command(Path(pyenv), ["install", "--list"]))
    if code != 0:
        raise SetupError(
            f"Could not ask pyenv which Pythons it can install:\n{_tail(output)}\n"
            "Update pyenv (git pull in its checkout) and try again."
        )
    return _numeric_versions(output)


def ensure_pyenv_python(pyenv: Path, requested: str) -> str:
    """Return an installed pyenv version, installing the newest patch if needed."""
    chosen = best_version(installed_versions(pyenv), requested)
    if chosen:
        return chosen

    candidate = best_version(available_versions(pyenv), requested)
    if candidate is None:
        raise SetupError(
            f"pyenv has no CPython {requested} to install. "
            "Update pyenv (git pull in its checkout) or pass another version "
            "such as `--python 3.13`."
        )

    print(f"CPython {candidate} is not installed; asking pyenv to install it "
          "(this compiles CPython and can take a few minutes)…")
    arguments = ["install"]
    if Path(pyenv).suffix.lower() in {".bat", ".cmd"}:
        arguments.append("-q")  # pyenv-win otherwise opens an installer wizard
    arguments.append(candidate)
    _stream(_pyenv_command(Path(pyenv), arguments),
            f"Installing CPython {candidate} with pyenv")

    chosen = best_version(installed_versions(pyenv), requested)
    if chosen is None:
        raise SetupError(
            f"pyenv reported success but CPython {requested} is still missing. "
            "Check the pyenv output above and run `pyenv install <version>` by hand."
        )
    return chosen


def _pyenv_prefix(pyenv: Path, version: str) -> Path:
    """Where pyenv placed one interpreter."""
    code, output = _capture(_pyenv_command(Path(pyenv), ["prefix", version]))
    if code == 0:
        for line in reversed(output.strip().splitlines()):
            candidate = Path(line.strip())
            if candidate.is_dir():
                return candidate

    code, output = _capture(_pyenv_command(Path(pyenv), ["root"]))
    if code == 0 and output.strip():
        root = Path(output.strip().splitlines()[-1].strip())
        candidate = root / "versions" / version
        if candidate.is_dir():
            return candidate

    roots = []
    if os.environ.get("PYENV_ROOT"):
        roots.append(Path(os.environ["PYENV_ROOT"]).expanduser())
    if Path(pyenv).parent.name == "bin":
        # Unix: <root>/bin/pyenv; pyenv-win: <root>/pyenv-win/bin/pyenv.bat.
        roots.append(Path(pyenv).parent.parent)
    for root in roots:
        candidate = root / "versions" / version
        if candidate.is_dir():
            return candidate

    raise SetupError(
        f"pyenv could not report where CPython {version} lives. "
        f"Run `pyenv prefix {version}` by hand and then re-run setup."
    )


def pyenv_interpreter(pyenv: Path, version: str, windows: bool | None = None) -> Path:
    """The ``python`` executable of a pyenv-managed version."""
    if windows is None:
        windows = os.name == "nt"
    prefix = _pyenv_prefix(Path(pyenv), version)
    candidate = prefix / ("python.exe" if windows else "bin/python")
    if not candidate.is_file():
        raise SetupError(
            f"pyenv installed CPython {version} but {candidate} is missing; "
            f"run `pyenv install {version}` again."
        )
    return candidate


def install_pyenv(target: Path | None = None, windows: bool | None = None) -> Path:
    """Clone pyenv into ``target`` (or the usual location) when it is absent."""
    if windows is None:
        windows = os.name == "nt"
    if target:
        root = Path(target).expanduser()
    elif os.environ.get("PYENV_ROOT"):
        root = Path(os.environ["PYENV_ROOT"]).expanduser()
    else:
        home = _home_directory()
        if home is None:
            raise SetupError(
                "Could not find a home directory for pyenv. Set PYENV_ROOT to a "
                "writable folder and run setup again."
            )
        root = home / ".pyenv"
    executable = (root / "pyenv-win" / "bin" / "pyenv.bat") if windows \
        else (root / "bin" / "pyenv")
    if executable.is_file():
        return executable

    if shutil.which("git") is None:
        raise SetupError(
            "Installing pyenv needs git; install git and run "
            "`python mariana.py setup --install-pyenv` again."
        )
    try:
        if root.exists() and not root.is_dir():
            raise SetupError(
                f"{root} exists and is not a directory; move it away or set "
                "PYENV_ROOT to another path."
            )
        if root.is_dir() and any(root.iterdir()):
            raise SetupError(
                f"{root} already contains files but no pyenv. Move it away, "
                "or set PYENV_ROOT to an empty directory and try again."
            )
    except OSError as error:
        raise SetupError(
            f"Could not inspect {root}: {error}. Move it away or set PYENV_ROOT "
            "to another path and run setup again."
        ) from None

    print(f"Installing pyenv into {root}…")
    repository = PYENV_WIN_REPOSITORY if windows else PYENV_REPOSITORY
    _stream(["git", "clone", "--depth", "1", repository, str(root)], "Installing pyenv")
    if not executable.is_file():
        raise SetupError(
            f"pyenv was cloned into {root} but {executable} is missing. "
            "Remove the directory and try again, or install pyenv by hand."
        )
    return executable


# ---------------------------------------------------------------------------
# uv bootstrap and the free-threaded lane
# ---------------------------------------------------------------------------
LANE_PROBE = (
    "import json, sys, sysconfig\n"
    "try:\n"
    "    import importlib.util\n"
    "    pip = importlib.util.find_spec('pip') is not None\n"
    "except Exception:\n"
    "    pip = False\n"
    "print(json.dumps({\n"
    "    'executable': sys.executable,\n"
    "    'version': '%d.%d.%d' % sys.version_info[:3],\n"
    "    'free_threaded': bool(sysconfig.get_config_var('Py_GIL_DISABLED')),\n"
    "    'gil_enabled': bool(getattr(sys, '_is_gil_enabled', lambda: True)()),\n"
    "    'pip': pip,\n"
    "}))\n"
)


def find_uv(windows: bool | None = None) -> Path | None:
    """Locate uv from an override, ``PATH`` or the official install folder."""
    if windows is None:
        windows = os.name == "nt"
    configured = os.environ.get("MARIANA_UV")
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
        found = shutil.which(configured)
        if found:
            candidates.append(Path(found))
    found = shutil.which("uv")
    if found:
        candidates.append(Path(found))
    names = ("uv.exe", "uv") if windows else ("uv",)
    folders = []
    home = _home_directory()
    if home is not None:
        folders.extend([home / ".local" / "bin", home / ".cargo" / "bin"])
    install_dir = os.environ.get("UV_INSTALL_DIR")
    if install_dir:
        folders.insert(0, Path(install_dir).expanduser())
    for folder in folders:
        candidates.extend(folder / name for name in names)
    for candidate in candidates:
        if candidate.is_file() and (windows or os.access(candidate, os.X_OK)):
            return candidate
    return None


def _download_text(url: str) -> str:
    """Fetch the official uv installer without requiring curl or wget."""
    try:
        with urllib.request.urlopen(url, timeout=UV_DOWNLOAD_TIMEOUT) as response:
            payload = response.read()
    except (OSError, urllib.error.URLError) as error:
        raise SetupError(f"Could not download {url}: {error}") from None
    return payload.decode("utf-8", errors="replace")


def install_uv(windows: bool | None = None) -> Path:
    """Install uv with its official installer and return the executable."""
    if windows is None:
        windows = os.name == "nt"
    configured_dir = os.environ.get("UV_INSTALL_DIR")
    if configured_dir:
        install_dir = Path(configured_dir).expanduser()
    else:
        home = _home_directory()
        if home is None:
            raise SetupError(
                "Could not find a home directory for the uv installer. Set "
                "UV_INSTALL_DIR to a writable folder and run setup again."
            )
        install_dir = home / ".local" / "bin"
    try:
        install_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SetupError(
            f"Could not create the uv install folder {install_dir}: {error}. "
            "Set UV_INSTALL_DIR to a writable directory and try again."
        ) from None
    url = UV_INSTALL_PS1_URL if windows else UV_INSTALL_URL
    print(f"Installing uv into {install_dir}…")
    script = _download_text(url)
    suffix = ".ps1" if windows else ".sh"
    try:
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=suffix, delete=False, encoding="utf-8")
    except OSError as error:
        raise SetupError(f"Could not write the uv installer: {error}") from None
    try:
        with handle:
            handle.write(script)
        environment = {
            **os.environ,
            # Do not edit shell profiles; the wrapper and setup use the path directly.
            "UV_NO_MODIFY_PATH": "1",
            "UV_INSTALL_DIR": str(install_dir),
        }
        if windows:
            shell = ("powershell" if shutil.which("powershell")
                     else "pwsh" if shutil.which("pwsh") else None)
            if shell is None:
                raise SetupError(
                    "Installing uv on Windows needs PowerShell or pwsh; install one "
                    "and run setup again, or install uv by hand from "
                    "https://docs.astral.sh/uv/")
            if shell == "pwsh":
                print("PowerShell was not available; using pwsh.")
            arguments = ["-NoProfile", "-ExecutionPolicy", "Bypass",
                         "-File", handle.name]
            _stream_with_env([shell, *arguments], "Installing uv", environment)
        else:
            _stream_with_env(["sh", handle.name], "Installing uv", environment)
    finally:
        try:
            Path(handle.name).unlink(missing_ok=True)
        except OSError:
            pass

    candidate = install_dir / ("uv.exe" if windows else "uv")
    if candidate.is_file() and (windows or os.access(candidate, os.X_OK)):
        return candidate
    found = find_uv(windows)
    if found is not None:
        return found
    raise SetupError(
        "The uv installer finished but no uv executable was found. "
        "Install uv by hand from https://docs.astral.sh/uv/ and run setup again."
    )


def _uv_works(path: Path) -> bool:
    """Whether a uv candidate can actually answer ``--version``."""
    try:
        code, _ = _capture([str(path), "--version"])
    except SetupError:
        return False
    return code == 0


def ensure_uv(install: bool = True) -> Path | None:
    """Return uv, installing it automatically when it is missing."""
    found = find_uv()
    if found is not None and _uv_works(found):
        return found
    if found is not None:
        print(f"Warning: {found} is not a working uv; installing a fresh copy.")
    if not install:
        print("uv is not usable; using an existing free-threaded Python or the "
              "GIL environment. Run setup without `--no-uv` to install uv "
              "automatically.")
        return None
    try:
        installed = install_uv()
    except (SetupError, OSError) as error:
        print(f"Warning: {error}")
        return None
    if _uv_works(installed):
        return installed
    print(f"Warning: uv was installed at {installed} but does not run; "
          "the GIL environment will still be prepared.")
    return None


def probe_lane(python: Path, env: dict | None = None) -> dict | None:
    """Ask an interpreter about its version, GIL state and pip without importing torch."""
    environment = env if env is not None else {**os.environ, "PYTHON_GIL": "0"}
    if not Path(python).is_file():
        return None
    try:
        code, output = _capture([str(python), "-c", LANE_PROBE], env=environment)
    except SetupError:
        return None
    if code != 0:
        return None
    for line in reversed(output.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            value["path"] = str(python)
            return value
    return None


def _usable_free_threaded(python: Path) -> bool:
    info = probe_lane(python)
    return bool(info and info.get("free_threaded") and not info.get("gil_enabled"))


def find_free_threaded_interpreter(uv: Path | None = None,
                                   install: bool = False) -> Path | None:
    """Find (or install with uv) a working free-threaded CPython."""
    configured = os.environ.get("MARIANA_NOGIL_PYTHON")
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.is_file():
            found = shutil.which(configured)
            if found:
                candidate = Path(found)
        if _usable_free_threaded(candidate):
            return candidate
        print(f"Warning: {candidate} is not a free-threaded interpreter with the GIL "
              "disabled; ignoring MARIANA_NOGIL_PYTHON.")
    for name in ("python3.14t", "python3.13t", "python3t"):
        found = shutil.which(name)
        if found and _usable_free_threaded(Path(found)):
            return Path(found)
    if uv is None:
        return None
    for request in FREE_THREADED_REQUESTS:
        try:
            code, output = _capture(
                [str(uv), "python", "find", "--no-python-downloads", request])
        except SetupError:
            continue
        if code == 0:
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            if lines:
                candidate = Path(lines[-1])
                if _usable_free_threaded(candidate):
                    return candidate
    if not install:
        return None
    for request in FREE_THREADED_REQUESTS:
        print(f"Installing free-threaded CPython {request} with uv…")
        try:
            code, output = _capture(
                [str(uv), "python", "install", request], timeout=UV_INSTALL_TIMEOUT)
        except SetupError as error:
            print(f"uv could not install {request}: {error}")
            continue
        if code != 0:
            print(f"uv could not install {request}:\n{_tail(output)}")
            continue
        try:
            code, output = _capture(
                [str(uv), "python", "find", "--no-python-downloads", request])
        except SetupError:
            continue
        if code != 0:
            continue
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if lines and _usable_free_threaded(Path(lines[-1])):
            return Path(lines[-1])
    return None


def ensure_pip(uv: Path | None, python: Path, label: str = "free-threaded lane") -> None:
    """Seed pip into a lane so ``python -m pip`` always works after setup."""
    def available() -> bool:
        code, _ = _capture([str(python), "-m", "pip", "--version"])
        return code == 0

    if available():
        return
    print(f"Seeding pip into the {label}…")
    if uv is not None:
        try:
            _capture([str(uv), "pip", "install", "--python", str(python),
                      "pip", "setuptools", "wheel"], timeout=UV_INSTALL_TIMEOUT)
        except SetupError as error:
            print(f"Warning: uv could not seed pip: {error}")
    if not available():
        try:
            _capture([str(python), "-m", "ensurepip", "--upgrade"],
                     timeout=UV_INSTALL_TIMEOUT)
        except SetupError as error:
            print(f"Warning: ensurepip failed: {error}")
    if not available():
        raise SetupError(
            f"The {label} at {python.parent.parent} has no pip. "
            "Re-run setup with `--recreate`, or install pip with "
            f"`{python} -m ensurepip --upgrade`."
        )


def create_nogil_venv(uv: Path | None, interpreter: Path, venv: Path,
                      recreate: bool = False,
                      windows: bool | None = None) -> Path:
    """Create or repair the free-threaded venv and return its interpreter."""
    venv = Path(venv)
    python = venv_python(venv, windows)

    if venv.is_symlink() and (recreate or not venv.exists()):
        try:
            venv.unlink()
        except OSError as error:
            raise SetupError(
                f"Could not remove the symlink at {venv}: {error}. Remove it "
                "yourself and run setup again."
            ) from None

    if recreate and venv.exists():
        if _is_inside(sys.executable, venv):
            raise SetupError(
                f"The interpreter running setup lives inside {venv}, so `--recreate` "
                "would delete the environment being used. Run setup from the system "
                "or GIL Python."
            )
        if not can_recreate(venv):
            raise SetupError(
                f"{venv} does not look like a virtual environment, so setup will "
                "not delete it. Remove it yourself or set MARIANA_NOGIL_VENV."
            )
        print(f"Removing the existing free-threaded environment at {venv}…")
        _remove_venv(venv, "free-threaded environment")

    if venv.exists() and not venv.is_dir():
        raise SetupError(
            f"{venv} exists and is not a directory; remove it or set "
            "MARIANA_NOGIL_VENV to another path."
        )

    if python.is_file() and _usable_free_threaded(python):
        try:
            ensure_pip(uv, python, "free-threaded lane")
        except SetupError:
            if not can_recreate(venv):
                raise
            print(f"Rebuilding {venv} because it has no usable pip…")
            _remove_venv(venv, "free-threaded environment")
        else:
            print(f"Reusing the free-threaded environment at {venv} "
                  "(pass `--recreate` to rebuild it).")
            return python
    elif venv.is_dir() and any(venv.iterdir()):
        if not can_recreate(venv):
            raise SetupError(
                f"{venv} exists but is not a virtual environment. Remove it yourself "
                "or set MARIANA_NOGIL_VENV to another path.")
        print(f"Rebuilding the incomplete free-threaded environment at {venv}…")
        _remove_venv(venv, "free-threaded environment")

    print(f"Creating a free-threaded environment at {venv}…")
    if uv is not None:
        try:
            _stream([str(uv), "venv", "--python", str(interpreter),
                     "--seed", str(venv)], "Creating the free-threaded environment")
        except SetupError:
            print("uv could not create the environment; falling back to python -m venv.")
            if venv.is_dir() and not can_recreate(venv):
                try:
                    _remove_venv(venv, "partial free-threaded environment")
                except SetupError:
                    pass
            _stream([str(interpreter), "-m", "venv", str(venv)],
                    "Creating the free-threaded environment")
    else:
        _stream([str(interpreter), "-m", "venv", str(venv)],
                "Creating the free-threaded environment")

    if not python.is_file():
        raise SetupError(
            f"The free-threaded environment at {venv} has no interpreter at {python}; "
            "remove it and run setup again."
        )
    ensure_pip(uv, python, "free-threaded lane")
    if not _usable_free_threaded(python):
        raise SetupError(
            f"{python} is not running as a free-threaded interpreter with the GIL "
            "disabled. Unset PYTHON_GIL and recreate the lane with `--recreate`."
        )
    return python


def _write_nogil_marker(venv: Path, info: dict | None, profile: str,
                        extras: list[str], details: dict | None, ready: bool) -> None:
    """Record lane metadata and whether the wrapper may select it by default."""
    info = info or {}
    torch_info = None
    if details:
        torch_info = {
            "torch": bool(details.get("torch")),
            "version": details.get("torch"),
            "numpy": details.get("numpy"),
            "cuda_available": bool(details.get("cuda")),
            "xpu_available": bool(details.get("xpu")),
            "mps_available": bool(details.get("mps")),
        }
    marker = {
        "python": info.get("path"),
        "version": info.get("version"),
        "free_threaded": info.get("free_threaded"),
        "gil_enabled": info.get("gil_enabled"),
        "pip": info.get("pip"),
        "profile": profile,
        "extras": extras,
        "torch": torch_info,
        "ready": bool(ready),
        "source": "setup",
        "created": time.time(),
    }
    temporary = None
    try:
        # Only mark a directory that really is a virtual environment. A typo in
        # MARIANA_NOGIL_VENV must never turn an ordinary folder into something a
        # later setup considers safe to delete.
        if not can_recreate(Path(venv)):
            return
        marker_path = Path(venv) / NOGIL_MARKER
        temporary = marker_path.with_name(marker_path.name + ".tmp")
        temporary.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, marker_path)
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def prepare_nogil_lane(root: Path, venv: Path, interpreter: Path,
                       uv: Path | None, device: str, extras: list[str],
                       recreate: bool, failed_extras: list[str]) -> tuple[dict | None, Path | None]:
    """Create, install and verify the free-threaded lane; never abort GIL setup."""
    try:
        python = create_nogil_venv(uv, interpreter, venv, recreate=recreate)
    except SetupError as error:
        print(f"Warning: the free-threaded lane is not ready: {error}")
        _write_nogil_marker(venv, None, device, extras, None, ready=False)
        print("The wrapper will use the GIL environment until the lane is repaired.")
        return None, None
    # Clear the ready flag before pip runs.  An interrupted install must not
    # leave a lane that a previous run verified marked still selectable.
    _write_nogil_marker(venv, probe_lane(python), device, extras, None, ready=False)
    try:
        install_requirements(python, root / requirements_for(device))
    except SetupError as error:
        # An offline re-run may fail to download yet leave a working lane; the
        # import check below decides whether the lane is actually usable.
        print(f"Warning: could not install {requirements_for(device)} into the "
              f"free-threaded lane: {error}")
    for extra in extras:
        try:
            install_requirements(python, root / EXTRAS[extra])
            if extra == "browser":
                install_browser(python)
        except SetupError as error:
            print(f"Warning: nogil optional group {extra!r} was not fully "
                  f"installed: {error}")
            failed_extras.append(f"nogil:{extra}")
    try:
        details = verify_environment(python)
    except SetupError as error:
        print(f"Warning: the free-threaded lane is not ready: {error}")
        _write_nogil_marker(venv, None, device, extras, None, ready=False)
        print("The wrapper will use the GIL environment until the lane is repaired.")
        return None, None
    info = probe_lane(python)
    _write_nogil_marker(venv, info, device, extras, details, ready=True)
    print(f"Free-threaded lane ready: {python}")
    return details, python


# ---------------------------------------------------------------------------
# System interpreters and the virtual environment
# ---------------------------------------------------------------------------
def interpreter_version(python: Path) -> str | None:
    """Ask an interpreter for its ``major.minor.patch`` version."""
    try:
        code, output = _capture([
            str(python), "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])",
        ])
    except SetupError:
        return None
    if code != 0:
        return None
    for line in reversed(output.strip().splitlines()):
        if version_tuple(line.strip()) is not None:
            return line.strip()
    return None


def system_interpreter(requested: str) -> tuple[Path, str]:
    """Find a matching interpreter without pyenv, or explain how to get one."""
    parts = str(requested).split(".")
    names = []
    if len(parts) >= 2:
        names.append(f"python{parts[0]}.{parts[1]}")
    names.extend(["python3", "python"])

    candidates: list[Path] = []
    for name in names:
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    if sys.executable:
        candidates.append(Path(sys.executable))

    seen: set[str] = set()
    available = []
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key in seen:
            continue
        seen.add(key)
        version = interpreter_version(candidate)
        if version is None:
            continue
        available.append(version)
        if version_matches(version, requested):
            return candidate, version

    found = ", ".join(available) or "none"
    raise SetupError(
        f"Requested Python {requested}, but the available interpreters are {found}. "
        "Install a matching CPython with pyenv "
        "(`python mariana.py setup --install-pyenv --python 3.14`), "
        "or choose an installed version with `--python 3.13`."
    )


def _is_inside(path: Path, folder: Path) -> bool:
    """True when ``path`` is inside ``folder`` after resolving symlinks."""
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
    except (OSError, ValueError):
        return False
    return True


def create_venv(interpreter: Path, venv: Path,
                recreate: bool = False, windows: bool | None = None,
                expected_version: str | None = None) -> Path:
    """Create (or reuse) the project virtual environment and return its python."""
    venv = Path(venv)
    python = venv_python(venv, windows)

    if venv.is_symlink() and (recreate or not venv.exists()):
        try:
            venv.unlink()
        except OSError as error:
            raise SetupError(
                f"Could not remove the symlink at {venv}: {error}. Remove it "
                "yourself and run setup again."
            ) from None

    if recreate and _is_inside(sys.executable, venv):
        raise SetupError(
            f"The interpreter running setup lives inside {venv}, so `--recreate` "
            "would delete the environment being used. Run setup from the system "
            "or pyenv Python (deactivate the venv first)."
        )

    if venv.exists() and recreate:
        if not can_recreate(venv):
            raise SetupError(
                f"{venv} does not look like a virtual environment, so setup will "
                "not delete it. Remove it yourself or pass another `--venv` path."
            )
        print(f"Removing the existing virtual environment at {venv}…")
        _remove_venv(venv, "virtual environment")

    if venv.exists() and not venv.is_dir():
        raise SetupError(
            f"{venv} exists and is not a directory; remove it or choose another "
            "`--venv` path."
        )

    if python.is_file():
        existing = venv_version(venv)
        if expected_version and existing and \
                version_tuple(existing)[:2] != version_tuple(expected_version)[:2]:
            raise SetupError(
                f"{venv} was created with Python {existing}, but setup selected "
                f"{expected_version}. Pass `--recreate` to rebuild it with the "
                "selected interpreter."
            )
        try:
            ensure_pip(None, python, "GIL lane")
        except SetupError:
            if not can_recreate(venv):
                raise
            print(f"Rebuilding {venv} because it has no usable pip…")
            _remove_venv(venv, "virtual environment")
        else:
            print(f"Reusing the virtual environment at {venv} "
                  "(pass `--recreate` to rebuild it).")
            return python

    if venv.is_dir() and any(venv.iterdir()):
        if not can_recreate(venv):
            raise SetupError(
                f"{venv} exists but has no interpreter at {python}. "
                "Pass `--recreate` to rebuild it, or choose another `--venv` path."
            )
        print(f"Rebuilding the incomplete virtual environment at {venv}…")
        _remove_venv(venv, "virtual environment")

    print(f"Creating a virtual environment at {venv}…")
    try:
        _stream([str(interpreter), "-m", "venv", str(venv)],
                "Creating the virtual environment")
    except SetupError:
        if venv.is_dir() and not can_recreate(venv):
            try:
                _remove_venv(venv, "partial virtual environment")
            except SetupError:
                pass
        raise SetupError(
            f"Could not create a virtual environment with {interpreter}.\n"
            "  Debian/Ubuntu: sudo apt install python3-venv\n"
            "  Or let setup manage CPython: "
            "python mariana.py setup --install-pyenv"
        ) from None

    if not python.is_file():
        raise SetupError(
            f"The virtual environment at {venv} has no interpreter at {python}; "
            "remove it and run setup again."
        )
    ensure_pip(None, python, "GIL lane")
    return python


def upgrade_pip(python: Path) -> None:
    """Best-effort pip upgrade; an old pip is still usable."""
    print("Upgrading pip inside the virtual environment…")
    try:
        _stream([
            str(python), "-m", "pip", "install", "--disable-pip-version-check",
            "--no-input", "--upgrade", "pip",
        ], "Upgrading pip")
    except SetupError as error:
        print(f"Warning: {error} Continuing with the bundled pip.")


def install_requirements(python: Path, requirements: Path) -> None:
    """Install one fixed requirements file inside the virtual environment."""
    requirements = Path(requirements)
    if not requirements.is_file():
        raise SetupError(
            f"{requirements} is missing from the checkout; re-clone the repository "
            "or restore the file, then run setup again."
        )
    print(f"Installing {requirements.name}…")
    _stream([
        str(python), "-m", "pip", "install", "--disable-pip-version-check",
        "--no-input", "-r", str(requirements),
    ], f"Installing {requirements.name}")


def install_browser(python: Path) -> None:
    """Download the Chromium build used by the IDE browser panel."""
    print("Downloading Chromium for the embedded browser…")
    _stream([str(python), "-m", "playwright", "install", "chromium"],
            "Downloading Chromium for Playwright")


def verify_environment(python: Path) -> dict:
    """Import PyTorch and NumPy inside the venv and report the available devices."""
    code, output = _capture([str(python), "-c", VERIFY_SCRIPT], timeout=VERIFY_TIMEOUT)
    if code != 0:
        raise SetupError(
            f"The packages installed, but PyTorch could not be imported with {python}:\n"
            f"{_tail(output)}\n"
            "Check the wheel support for this platform and Python version."
        )
    result = {}
    for line in reversed(output.strip().splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                result = json.loads(stripped)
            except ValueError:
                result = {}
            break
    return result if isinstance(result, dict) else {}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """The ``mariana setup`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="mariana setup",
        description=(
            "Create a pyenv-managed CPython, the GIL fallback environment and the "
            "free-threaded .venv-nogil lane, then install the core runtime inside "
            "both. uv is installed automatically when the free-threaded lane needs "
            "it. The system interpreter is never modified."
        ),
    )
    parser.add_argument(
        "--python", metavar="VERSION", default=None,
        help="CPython line or exact version, e.g. 3.14 or 3.14.2 "
             "(default: the interpreter running this command)",
    )
    parser.add_argument(
        "--venv", metavar="PATH", default=None,
        help=f"GIL fallback environment directory (default: {DEFAULT_VENV} in the checkout)",
    )
    parser.add_argument(
        "--device", choices=tuple(DEVICE_REQUIREMENTS), default="auto",
        help="requirements profile: auto (GPU-first, CPU fallback), cpu, cuda or xpu",
    )
    parser.add_argument(
        "--extras", metavar="LIST", default="",
        help="optional groups to install: data,export,finetune,browser (or all)",
    )
    parser.add_argument(
        "--recreate", action="store_true",
        help="delete and rebuild the existing GIL and free-threaded environments",
    )
    parser.add_argument(
        "--no-nogil", action="store_true",
        help="skip the free-threaded lane and keep the GIL environment only",
    )
    parser.add_argument(
        "--no-uv", action="store_true",
        help="never download uv; use an installed uv or an existing free-threaded Python",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--install-pyenv", action="store_true",
        help="clone pyenv into PYENV_ROOT or ~/.pyenv when it is missing",
    )
    group.add_argument(
        "--no-pyenv", action="store_true",
        help="ignore pyenv and use an installed interpreter",
    )
    return parser


def _choose_interpreter(requested: str, install_missing_pyenv: bool,
                        no_pyenv: bool) -> tuple[Path, str, str]:
    """Return ``(python, version, provider)`` following the pyenv policy."""
    pyenv = None if no_pyenv else find_pyenv()
    if pyenv is None and install_missing_pyenv:
        pyenv = install_pyenv()

    if pyenv is not None:
        version = ensure_pyenv_python(pyenv, requested)
        return pyenv_interpreter(pyenv, version), version, f"pyenv {version}"

    python, version = system_interpreter(requested)
    note = " (pyenv was not found; run setup with `--install-pyenv` for a managed interpreter)"
    return python, version, f"system Python {version}{note}"


def _print_ready(venv: Path, details: dict, failed_extras: list[str], *,
                 nogil_venv: Path | None = None, nogil_details: dict | None = None,
                 nogil_path: Path | None = None, nogil_skipped: bool = False) -> None:
    windows = os.name == "nt"
    python = venv_python(venv, windows)
    devices = [name for name in ("cuda", "xpu", "mps") if details.get(name)]
    runtime = details.get("torch")
    numpy = details.get("numpy")

    print()
    if runtime and numpy:
        where = ", ".join(devices) if devices else "cpu"
        print(f"Verified GIL lane: torch {runtime} ({where}), numpy {numpy}")
    else:
        print("Verified GIL lane: PyTorch and NumPy import inside the virtual environment")
    if nogil_path is not None:
        lane_details = nogil_details or {}
        lane_devices = [name for name in ("cuda", "xpu", "mps")
                        if lane_details.get(name)]
        lane_where = ", ".join(lane_devices) if lane_devices else "cpu"
        print(f"Verified free-threaded lane: torch {lane_details.get('torch', 'ready')} "
              f"({lane_where}), numpy {lane_details.get('numpy', 'ready')}")
    elif nogil_skipped:
        print("Free-threaded lane: skipped (`--no-nogil`); using the GIL environment.")
    else:
        print("Free-threaded lane: not ready; the wrapper will use the GIL environment.")
    if failed_extras:
        print("Optional groups skipped: " + ", ".join(failed_extras) +
              " (fix the error above and re-run setup with `--extras`).")

    default_venv = nogil_venv if nogil_path is not None and nogil_venv else venv
    default_python = nogil_path or python
    default_activate = default_venv / ("Scripts/activate" if windows else "bin/activate")
    print()
    if nogil_path is not None:
        print("Mariana is ready. The wrapper runs the free-threaded lane by default:")
    else:
        print("Mariana is ready. The wrapper uses the project GIL environment:")
    print("    python mariana.py studio")
    print("    python -m mariana train --steps 100")
    if nogil_path is not None:
        print("    python mariana.py --gil studio          # force the GIL lane")
    print()
    print("Activate the default lane only for direct tools such as pip, pytest or pyflakes:")
    if windows:
        print(f"    {default_activate}       (cmd)")
        print(f"    {default_venv / 'Scripts/Activate.ps1'}  (PowerShell)")
    else:
        print(f"    source {default_activate}")
    print(f"    {default_python} -m pytest -q                 # without activation")


def run(args: argparse.Namespace) -> int:
    """Execute the selected setup plan; returns a process exit code."""
    root = repository_root()
    venv = Path(args.venv).expanduser() if args.venv else root / DEFAULT_VENV
    if not venv.is_absolute():
        venv = (Path.cwd() / venv).resolve()
    nogil_venv = configured_nogil_venv(root)
    if not nogil_venv.is_absolute():
        nogil_venv = (Path.cwd() / nogil_venv).resolve()
    no_nogil = bool(getattr(args, "no_nogil", False))
    no_uv = bool(getattr(args, "no_uv", False))
    if not no_nogil and (
        venv.resolve() == nogil_venv.resolve()
        or _is_inside(venv, nogil_venv)
        or _is_inside(nogil_venv, venv)
    ):
        raise SetupError(
            "The GIL and free-threaded environments resolve to the same or nested "
            f"paths ({venv} and {nogil_venv}). Set MARIANA_NOGIL_VENV or --venv to "
            "separate folders; setup will not delete either one.")
    # Check this before choosing an interpreter or touching either lane: a
    # recreate that starts with the GIL environment and only then refuses to
    # delete the free-threaded one would already have rebuilt half the setup.
    if args.recreate and _is_inside(sys.executable, venv):
        raise SetupError(
            f"The interpreter running setup lives inside {venv}, so `--recreate` "
            "would delete the environment being used. Run setup from the system "
            "or pyenv Python (deactivate the venv first).")
    if args.recreate and not no_nogil and _is_inside(sys.executable, nogil_venv):
        raise SetupError(
            f"The interpreter running setup lives inside {nogil_venv}, so `--recreate` "
            "would delete the environment being used. Run setup from the system or "
            "GIL Python (`--gil` or `MARIANA_NOGIL=0`).")
    extras = parse_extras(args.extras)
    requested = args.python or default_python()
    require_supported(requested)

    print("Mariana setup")
    print(f"  project  {root}")
    print(f"  venv     {venv}")
    if not no_nogil:
        print(f"  nogil    {nogil_venv}")
    print(f"  python   {requested} (requested)")
    print(f"  profile  {requirements_for(args.device)}")

    interpreter, version, provider = _choose_interpreter(
        requested, args.install_pyenv, args.no_pyenv,
    )
    require_supported(version)
    if version_tuple(version)[:2] > KNOWN_GOOD_MAX:
        print(f"Warning: Python {version} is newer than the newest tested line "
              f"({KNOWN_GOOD_MAX[0]}.{KNOWN_GOOD_MAX[1]}); pip needs matching wheels.")
    print(f"Using {provider} at {interpreter}")

    python = create_venv(interpreter, venv, recreate=args.recreate,
                         expected_version=version)
    upgrade_pip(python)
    install_requirements(python, root / requirements_for(args.device))

    failed_extras = []
    for extra in extras:
        try:
            install_requirements(python, root / EXTRAS[extra])
            if extra == "browser":
                install_browser(python)
        except SetupError as error:
            print(f"Warning: optional group {extra!r} was not fully installed: {error}")
            failed_extras.append(extra)

    details = verify_environment(python)
    nogil_details = None
    nogil_path = None
    if not no_nogil:
        existing_lane = venv_python(nogil_venv)
        nogil_interpreter = (existing_lane
                             if existing_lane.is_file()
                             and _usable_free_threaded(existing_lane) else None)
        uv = None
        if nogil_interpreter is None:
            uv = ensure_uv(install=not no_uv)
            try:
                nogil_interpreter = find_free_threaded_interpreter(
                    uv, install=not no_uv)
            except SetupError as error:
                print(f"Warning: could not prepare a free-threaded Python: {error}")
                nogil_interpreter = None
        if nogil_interpreter is None:
            print("Warning: could not obtain a free-threaded CPython; "
                  "the wrapper will use the GIL environment. Install python3.14t "
                  "or re-run setup without `--no-uv`.")
        else:
            print(f"Using free-threaded Python at {nogil_interpreter}")
            nogil_details, nogil_path = prepare_nogil_lane(
                root, nogil_venv, nogil_interpreter, uv, args.device, extras,
                args.recreate, failed_extras)
    _print_ready(venv, details, failed_extras, nogil_venv=nogil_venv,
                 nogil_details=nogil_details, nogil_path=nogil_path,
                 nogil_skipped=no_nogil)
    return 0


def main(argv: list[str] | None = None) -> int:
    """``mariana setup``; returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except SetupError as error:
        print(f"Setup failed: {error}")
        return 1
    except OSError as error:
        print(f"Setup failed: {error}")
        return 1
    except KeyboardInterrupt:
        print("\nSetup cancelled.")
        return 130


if __name__ == "__main__":  # pragma: no cover - the wrappers call main()
    sys.exit(main())
