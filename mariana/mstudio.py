"""The ``mstudio`` command: one cross-platform launcher for Mariana Studio.

``mstudio`` opens Studio by default the way ``zed`` opens Zed, and forwards the
Mariana model CLI commands unchanged.  In a source checkout it reuses the
project's virtual-environment lane selection.  In a packaged build (PyInstaller
binary, AppImage, Flatpak, macOS app or Windows executable) it keeps a per-user
runtime under the platform data directory and prepares it on first launch, so
the same command works on Linux, macOS and Windows.

The module is torch-free at import time: parsing, version output and runtime
selection must work before PyTorch is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

APP_ID = "com.cyfare.MarianaStudio"
COMMAND = "mstudio"
DISPLAY_NAME = "Mariana Studio"
VERSION_FILE = "VERSION.txt"

APP_ROOT_ENV = "MARIANA_APP_ROOT"
DATA_ROOT_ENV = "MARIANA_ROOT"
RUNTIME_DIR_ENV = "MARIANA_RUNTIME_DIR"
RUNTIME_PYTHON_ENV = "MARIANA_RUNTIME_PYTHON"
ACTIVE_ENV = "MARIANA_MSTUDIO_ACTIVE"

CLI_COMMANDS = ("train", "gen", "think", "bench", "export", "ncm")
STUDIO_COMMANDS = ("studio", "gui")
SERVICE_COMMANDS = ("setup", "update", "runtime")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
APP_DIR_NAME = "app"
RUNTIME_DIR_NAME = "runtime"
VERSION_MARKER = ".mstudio-version"
_IGNORED_COPY = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store")

HELP_TEXT = f"""usage: {COMMAND} [command] [options]

{DISPLAY_NAME}: one local workspace for training, fine-tuning, agents, the IDE and deploy.
Running `{COMMAND}` opens Studio, like `zed` opens Zed.

commands:
  (none), studio, gui   Open Mariana Studio (default)
  setup                 Prepare or repair the Python runtime of a packaged build
  update                Update this checkout or packaged build to the latest release
  runtime               Show where the app and runtime live
  train, gen, think, bench, export, ncm
                        Forward to the Mariana model CLI

studio options:
  --host HOST           Interface to listen on (default: {DEFAULT_HOST})
  --port PORT           Port to listen on (default: {DEFAULT_PORT})
  --no-browser          Do not open a window or browser tab
  --allow-remote        Accept a non-loopback bind (Studio has no authentication)
  --root PATH           Studio data root (default: checkout, or the per-user data folder)
  --gil / --nogil       Select the GIL or free-threaded checkout lane

general options:
  -h, --help            Show this help and exit
  -V, --version         Show the version and exit
"""


class MStudioError(RuntimeError):
    """A launch or runtime step failed; the message says what to do next."""


# ---------------------------------------------------------------------------
# Paths and platform data directories
# ---------------------------------------------------------------------------
def read_version(root: Path | str | None = None) -> str:
    """The checkout or packaged version: ``VERSION.txt`` first, then the package."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        text = (base / VERSION_FILE).read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    for line in text.splitlines():
        value = line.strip()
        # A conflicted stash pop leaves markers in the working tree; never
        # report a marker as a version.
        if value and not value.startswith(("<<<<<<<", "=======", ">>>>>>>")):
            return value
    from . import __version__

    return str(__version__)


def home_directory(environ=None) -> Path:
    """The user's home from the environment, falling back to ``Path.home()``."""
    env = os.environ if environ is None else environ
    for key in ("HOME", "USERPROFILE"):
        value = env.get(key)
        if value:
            return Path(value)
    drive, tail = env.get("HOMEDRIVE"), env.get("HOMEPATH")
    if drive and tail:
        return Path(drive + tail)
    try:
        return Path.home()
    except (RuntimeError, KeyError):
        return Path.cwd()


def platform_name(value: str | None = None) -> str:
    """Normalise a platform identifier to ``linux``, ``macos``, ``windows`` or ``other``."""
    text = (sys.platform if value is None else value).lower()
    if text.startswith("win") or text in {"windows", "nt"}:
        return "windows"
    if text.startswith("darwin") or text in {"macos", "mac"}:
        return "macos"
    if text.startswith("linux"):
        return "linux"
    return "other"


def default_data_root(platform: str | None = None, environ=None) -> Path:
    """The per-user Studio data directory for the current platform.

    Flatpak sets ``XDG_DATA_HOME`` to the sandboxed ``~/.var/app/<id>/data``
    folder; honouring it keeps the packaged runtime and Studio data writable
    inside the sandbox.
    """
    env = os.environ if environ is None else environ
    system = platform_name(platform)
    home = home_directory(env)
    if system == "windows":
        local = env.get("LOCALAPPDATA")
        base = Path(local) if local else home / "AppData" / "Local"
        return base / "mstudio"
    if system == "macos":
        return home / "Library" / "Application Support" / "mstudio"
    configured = env.get("XDG_DATA_HOME")
    if configured and Path(configured).is_absolute():
        base = Path(configured)
    else:
        base = home / ".local" / "share"
    return base / "mstudio"


def runtime_directory(platform: str | None = None, environ=None) -> Path:
    """Where the packaged launcher keeps its bootstrap virtual environment."""
    env = os.environ if environ is None else environ
    configured = env.get(RUNTIME_DIR_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    return default_data_root(platform, env) / RUNTIME_DIR_NAME


def runtime_python_path(runtime: Path | str, windows: bool | None = None) -> Path:
    """The interpreter inside a packaged runtime directory."""
    windows = (os.name == "nt") if windows is None else windows
    return Path(runtime) / "venv" / ("Scripts/python.exe" if windows else "bin/python")


def is_checkout(root: Path | str) -> bool:
    """True for a repository checkout, which uses the project's own venv lanes."""
    path = Path(root)
    return (path / "pyproject.toml").is_file() and (path / "mariana" / "studio").is_dir()


def _has_package(root: Path) -> bool:
    return (root / "mariana" / "__init__.py").is_file()


def bundled_app_source(*, frozen: bool | None = None,
                       environ=None) -> tuple[Path, bool] | None:
    """Locate the app source shipped with the launcher as ``(path, temporary)``.

    ``temporary`` is true for a PyInstaller extraction directory, whose contents
    vanish when the launcher exits and therefore must be copied to user data.
    """
    env = os.environ if environ is None else environ
    configured = env.get(APP_ROOT_ENV)
    if configured:
        path = Path(configured).expanduser()
        if not _has_package(path):
            raise MStudioError(
                f"{APP_ROOT_ENV} points to {path}, which does not contain a mariana "
                "package. Point it at the folder that contains mariana/ or unset it.")
        return path.resolve(), False
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if is_frozen:
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        for candidate in (base / APP_DIR_NAME, base):
            if _has_package(candidate):
                return candidate.resolve(), True
        return None
    package_root = Path(__file__).resolve().parents[1]
    if _has_package(package_root):
        return package_root, False
    executable_dir = Path(sys.executable).resolve().parent
    for candidate in (executable_dir / APP_DIR_NAME,
                      executable_dir.parent / "lib" / "mstudio" / APP_DIR_NAME):
        if _has_package(candidate):
            return candidate, False
    return None


def ensure_app_source(data_root: Path | str | None = None, *, frozen: bool | None = None,
                      environ=None, platform: str | None = None) -> Path:
    """A persistent directory that contains the ``mariana`` package."""
    found = bundled_app_source(frozen=frozen, environ=environ)
    if found is None:
        raise MStudioError(
            "The Mariana package could not be located. Run mstudio from a checkout "
            "or reinstall the packaged build.")
    source, temporary = found
    if not temporary:
        return source
    root = (Path(data_root) if data_root is not None
            else default_data_root(platform, environ))
    target = root / APP_DIR_NAME
    version = read_version(source)
    marker = target / VERSION_MARKER
    try:
        current = marker.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        current = ""
    if current == version and _has_package(target):
        return target
    staging = target.parent / f".{APP_DIR_NAME}-{os.getpid()}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(source, staging, ignore=_IGNORED_COPY)
        (staging / VERSION_MARKER).write_text(version + "\n", encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
    except OSError as error:
        raise MStudioError(
            f"Could not unpack the Mariana app into {target}: {error}. Check that "
            "the data folder is writable and run mstudio again.") from None
    return target


def studio_root(explicit: str | Path | None = None, *, app_source: Path | str,
                frozen: bool | None = None, platform: str | None = None,
                environ=None) -> Path:
    """The Studio data root: flag, ``MARIANA_ROOT``, checkout or user data."""
    env = os.environ if environ is None else environ
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()
    configured = env.get(DATA_ROOT_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if not is_frozen and is_checkout(Path(app_source)):
        return Path(app_source).resolve()
    return default_data_root(platform, env).resolve()


# ---------------------------------------------------------------------------
# Runtime selection and bootstrap
# ---------------------------------------------------------------------------
def _file_digest(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _marker_path(runtime: Path) -> Path:
    return Path(runtime) / "runtime.json"


def _read_marker(runtime: Path) -> dict | None:
    try:
        data = json.loads(_marker_path(runtime).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    for key in ("extras", "failed_extras"):
        value = data.get(key)
        if value is not None and not (
                isinstance(value, list) and all(isinstance(item, str) for item in value)):
            return None
    return data


def _write_marker(runtime: Path, payload: dict) -> None:
    path = _marker_path(runtime)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)
    except OSError as error:
        raise MStudioError(
            f"Could not record the runtime state in {path}: {error}. Check that the "
            "data folder is writable and run mstudio again.") from None


def existing_runtime_python(runtime: Path | str, *, environ=None,
                            windows: bool | None = None) -> Path | None:
    """The prepared runtime interpreter, or ``None`` when it must be built."""
    env = os.environ if environ is None else environ
    configured = env.get(RUNTIME_PYTHON_ENV)
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return candidate
    runtime = Path(runtime)
    python = runtime_python_path(runtime, windows)
    marker = _read_marker(runtime)
    if python.is_file() and marker is not None:
        recorded = str(marker.get("python") or "")
        if not recorded or Path(recorded) == python:
            return python
    return None


def interpreter_candidates(*, environ=None,
                           platform: str | None = None) -> list[tuple[Path, str]]:
    """System CPython interpreters usable to create the packaged runtime."""
    from . import setup

    env = os.environ if environ is None else environ
    names = [f"python3.{minor}"
             for minor in range(setup.KNOWN_GOOD_MAX[1], setup.MIN_PYTHON[1] - 1, -1)]
    names.extend(("python3", "python"))
    frozen_exe = None
    if getattr(sys, "frozen", False):
        frozen_exe = Path(sys.executable).resolve()
    candidates: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for name in names:
        found = shutil.which(name, path=env.get("PATH"))
        if not found:
            continue
        path = Path(found)
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if frozen_exe is not None and path.resolve() == frozen_exe:
            continue
        version = setup.interpreter_version(path)
        parts = setup.version_tuple(version)
        if parts is None or parts[:2] < setup.MIN_PYTHON:
            continue
        candidates.append((path, str(version)))
    return candidates


def _runtime_payload(*, app_source: Path, python: Path, device: str,
                     requirements_name: str, digest: str, extras: tuple[str, ...],
                     details: dict, interpreter: Path | None = None,
                     used_uv: bool = False, failed_extras: tuple[str, ...] = ()) -> dict:
    return {
        "version": read_version(app_source),
        "device": device,
        "requirements": requirements_name,
        "requirements_sha256": digest,
        "extras": list(extras),
        "failed_extras": list(failed_extras),
        "python": str(python),
        "interpreter": str(interpreter) if interpreter else "",
        "torch": details.get("torch"),
        "numpy": details.get("numpy"),
        "uv": bool(used_uv),
        "verified_at": time.time(),
    }


def _marker_current(marker: dict | None, *, app_source: Path, python: Path,
                    device: str, requirements_name: str, digest: str,
                    extras: tuple[str, ...]) -> bool:
    if not isinstance(marker, dict):
        return False
    if str(marker.get("python") or "") != str(python):
        return False
    if str(marker.get("version") or "") != read_version(app_source):
        return False
    if not set(extras) <= set(marker.get("extras") or []):
        return False
    if device == "auto":
        # An unspecified launch keeps whichever profile was installed.
        return True
    return (marker.get("device") == device
            and marker.get("requirements") == requirements_name
            and marker.get("requirements_sha256") == digest)


def ensure_runtime(app_source: Path | str, runtime: Path | str, *,
                   device: str = "auto", extras: tuple[str, ...] | list[str] = (),
                   recreate: bool = False, environ=None, platform: str | None = None,
                   log=None) -> dict:
    """Create or repair the packaged runtime virtual environment.

    Returns ``{"python": Path, "created": bool, "reused": bool, "marker": dict}``.
    Reuses the shared ``mariana.setup`` helpers so the wheel profile, pip
    handling and verification match the checkout workflow.
    """
    from . import setup

    env = os.environ if environ is None else environ
    say = log if log is not None else print
    app_source = Path(app_source)
    runtime = Path(runtime)
    windows = platform_name(platform) == "windows"
    try:
        requirements_name = setup.requirements_for(device)
        wanted_extras = tuple(setup.parse_extras(",".join(extras)) if extras else ())
    except setup.SetupError as error:
        raise MStudioError(str(error)) from None
    requirements = app_source / requirements_name
    if not requirements.is_file():
        raise MStudioError(
            f"{requirements} is missing from the installed app at {app_source}; "
            "reinstall the package and try again.")
    digest = _file_digest(requirements)
    venv = runtime / "venv"
    python = runtime_python_path(runtime, windows)
    marker = _read_marker(runtime)
    try:
        runtime.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise MStudioError(
            f"Could not create the runtime folder {runtime}: {error}. Set "
            f"{RUNTIME_DIR_ENV} to a writable directory and try again.") from None

    if not recreate and python.is_file():
        if _marker_current(marker, app_source=app_source, python=python,
                           device=device, requirements_name=requirements_name,
                           digest=digest, extras=wanted_extras):
            return {"python": python, "created": False, "reused": True,
                    "marker": marker or {}}
        say(f"Using the existing runtime at {venv}.")
        recorded = marker or {}
        use_uv = bool(recorded.get("uv"))
        active_name = requirements_name
        if device == "auto":
            recorded_name = str(recorded.get("requirements") or "")
            if (recorded_name in setup.DEVICE_REQUIREMENTS.values()
                    and (app_source / recorded_name).is_file()):
                active_name = recorded_name
        active_requirements = app_source / active_name
        active_digest = _file_digest(active_requirements)
        if (recorded.get("requirements") != active_name
                or recorded.get("requirements_sha256") != active_digest
                or recorded.get("version") != read_version(app_source)):
            if use_uv:
                _uv_install_requirements(setup, python, active_requirements)
            else:
                setup.install_requirements(python, active_requirements)
        installed, failed = _install_extras(
            setup, python, app_source, wanted_extras, recorded, say, use_uv=use_uv)
        details = setup.verify_environment(python)
        kept_extras = set(recorded.get("extras") or []) | set(installed)
        payload = _runtime_payload(
            app_source=app_source, python=python, device=device,
            requirements_name=active_name, digest=active_digest,
            extras=tuple(sorted(kept_extras)), details=details,
            interpreter=Path(str(recorded.get("interpreter"))) if recorded.get("interpreter")
            else None, used_uv=use_uv,
            failed_extras=tuple(failed))
        _write_marker(runtime, payload)
        return {"python": python, "created": False, "reused": True, "marker": payload}

    interpreter: Path | None = None
    last_error: Exception | None = None
    for candidate, candidate_version in interpreter_candidates(environ=env, platform=platform):
        try:
            python = setup.create_venv(candidate, venv, recreate=recreate,
                                       windows=windows, expected_version=candidate_version)
        except (setup.SetupError, OSError) as error:
            last_error = error
            say(f"Python {candidate_version} at {candidate} could not create the "
                f"runtime: {error}")
            continue
        interpreter = candidate
        break

    used_uv = False
    if interpreter is None:
        used_uv = True
        python = _create_uv_runtime(setup, runtime, venv, requirements, windows, say,
                                    recreate=recreate, previous_error=last_error)

    say(f"Installing {requirements_name} into the runtime…")
    if used_uv:
        python = _uv_install_requirements(setup, python, requirements)
    else:
        setup.upgrade_pip(python)
        setup.install_requirements(python, requirements)
    installed, failed = _install_extras(
        setup, python, app_source, wanted_extras, None, say, use_uv=used_uv)
    if failed:
        say("Optional groups skipped: " + ", ".join(failed) +
            " (fix the error above and run `mstudio setup --recreate`).")
    details = setup.verify_environment(python)
    payload = _runtime_payload(
        app_source=app_source, python=python, device=device,
        requirements_name=requirements_name, digest=digest,
        extras=tuple(installed), details=details, interpreter=interpreter,
        used_uv=used_uv, failed_extras=tuple(failed))
    _write_marker(runtime, payload)
    return {"python": python, "created": True, "reused": False, "marker": payload}


def _create_uv_runtime(setup, runtime: Path, venv: Path, requirements: Path,
                       windows: bool, say, *, recreate: bool = False,
                       previous_error: Exception | None = None) -> Path:
    """Create the runtime with a uv-managed CPython when none is installed."""
    uv = setup.ensure_uv(install=True)
    if uv is None:
        detail = f" (last error: {previous_error})" if previous_error else ""
        raise MStudioError(
            "No Python 3.10+ interpreter was found and uv could not be installed"
            f"{detail}. Install Python 3.10+ (or uv) and run `mstudio setup` again.")
    requested = setup.default_python()
    say(f"Creating the runtime with uv-managed CPython {requested}…")
    command = [str(uv), "venv", "--python", requested]
    if recreate:
        command.append("--clear")
    command.append(str(venv))
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise MStudioError(
            f"uv could not create the runtime environment at {venv}: {error}. "
            "Install a Python 3.10+ interpreter and run `mstudio setup` again.") from None
    python = runtime_python_path(runtime, windows)
    if not python.is_file():
        raise MStudioError(
            f"uv finished but no interpreter appeared at {python}; run `mstudio setup` again.")
    return python


def _uv_install_requirements(setup, python: Path, requirements: Path) -> Path:
    """Install one requirements file with uv; returns the interpreter."""
    uv = setup.find_uv()
    if uv is None:
        raise MStudioError("uv disappeared during setup; run `mstudio setup` again.")
    try:
        subprocess.run([str(uv), "pip", "install", "--python", str(python),
                        "-r", str(requirements)], check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise MStudioError(
            f"uv could not install {requirements.name}: {error}. Check the network "
            "connection and run `mstudio setup` again.") from None
    return python


def _install_extras(setup, python: Path, app_source: Path, extras: tuple[str, ...],
                    recorded: dict, say, *, use_uv: bool = False) -> tuple[list[str], list[str]]:
    """Install optional feature groups; returns ``(installed, failed)``."""
    already = set((recorded or {}).get("extras") or [])
    installed: list[str] = []
    failed: list[str] = []
    for extra in extras:
        if extra in already:
            installed.append(extra)
            continue
        path = app_source / setup.EXTRAS[extra]
        if not path.is_file():
            say(f"Optional group {extra!r} is unavailable: {path} is missing.")
            failed.append(extra)
            continue
        try:
            if use_uv:
                _uv_install_requirements(setup, python, path)
            else:
                setup.install_requirements(python, path)
            if extra == "browser":
                setup.install_browser(python)
        except (setup.SetupError, MStudioError, OSError) as error:
            say(f"Warning: optional group {extra!r} was not installed: {error}")
            failed.append(extra)
            continue
        installed.append(extra)
    return installed, failed


# ---------------------------------------------------------------------------
# CLI parsers and launch
# ---------------------------------------------------------------------------
def studio_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """The Studio options shared by ``mstudio`` and ``mstudio studio``."""
    parser = argparse.ArgumentParser(
        prog=prog or COMMAND,
        description=f"{DISPLAY_NAME}: open the local Studio workspace.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help=f"interface to listen on (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"port to listen on (default: {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open an app window or browser tab")
    parser.add_argument("--allow-remote", action="store_true",
                        help="accept a non-loopback bind; Studio has no authentication")
    parser.add_argument("--root", default=None,
                        help="Studio data root (default: checkout or per-user data folder)")
    return parser


def setup_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """The packaged-runtime setup options."""
    from . import setup

    parser = argparse.ArgumentParser(
        prog=prog or f"{COMMAND} setup",
        description=("Prepare or repair the Python runtime used by the packaged "
                     f"{COMMAND} launcher."),
    )
    parser.add_argument("--device", choices=tuple(setup.DEVICE_REQUIREMENTS), default="auto",
                        help="requirements profile (default: auto: GPU-first, CPU fallback)")
    parser.add_argument("--extras", default="",
                        help="comma-separated optional groups: "
                             f"{', '.join(setup.EXTRAS)} (or all)")
    parser.add_argument("--recreate", action="store_true",
                        help="delete and rebuild the runtime environment")
    return parser


def _configure_threads() -> None:
    """Match the checkout wrapper's thread defaults before PyTorch loads."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("OMP_NUM_THREADS", str(min(24, os.cpu_count() or 4)))
    os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])


def _reexec(python: Path, argv: list[str], extra_env: dict[str, str],
            app_source: Path) -> None:
    """Replace this process with the prepared runtime interpreter."""
    environment = {**os.environ, **extra_env}
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (str(app_source) if not existing
                                 else str(app_source) + os.pathsep + existing)
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execve(str(python), [str(python), *argv], environment)
    except OSError as error:
        raise MStudioError(
            f"Could not start the runtime interpreter {python}: {error}. Run "
            f"`{COMMAND} setup --recreate` to rebuild it.") from None


def _run_checkout(app_source: Path, mariana_args: list[str], nogil: bool | None) -> int:
    """Re-exec into the checkout's selected lane, then run the Mariana CLI."""
    from . import setup

    needed = str(app_source)
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = needed if not existing else needed + os.pathsep + existing
    setup.reexec_in_venv(module=True, argv=mariana_args, nogil=nogil)
    # No project lane exists (or this interpreter is already the chosen one):
    # mirror the `mariana.py` wrapper and run the command here.
    bootstrap = importlib.import_module(".bootstrap", __package__)
    bootstrap.ensure_core()
    cli = importlib.import_module(".cli", __package__)
    cli.main(mariana_args)
    return 0


def _run_studio(root: Path, options: argparse.Namespace) -> int:
    """Launch the Studio server rooted at ``root``."""
    _configure_threads()
    try:
        import torch
    except ImportError as error:
        raise MStudioError(
            f"PyTorch could not be imported from this runtime ({error}). Run "
            f"`{COMMAND} setup --recreate` to rebuild it.") from None
    try:
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
        torch.set_num_interop_threads(1)
        torch.set_flush_denormal(True)
    except Exception:  # noqa: BLE001 - optional tuning must never block Studio
        pass
    studio = importlib.import_module(".studio", __package__)
    studio.run(options.host, options.port, open_browser=not options.no_browser,
               allow_remote=options.allow_remote, root=str(root))
    return 0


def _run_model_cli(cli_args: list[str]) -> int:
    _configure_threads()
    cli = importlib.import_module(".cli", __package__)
    cli.main(cli_args)
    return 0


def _packaged_launcher(install_format: str, child_args: list[str], *,
                       environ=None, executable: Path | str | None = None) -> list[str]:
    """The outer command that relaunches this packaged app with ``child_args``."""
    from . import update

    env = os.environ if environ is None else environ
    exe = Path(executable or sys.executable)
    if install_format == "appimage":
        appimage = str(env.get(update.APPIMAGE_ENV) or "").strip()
        return [appimage, *child_args] if appimage else []
    if install_format == "flatpak":
        prefix = update.flatpak_host_command(environ=env)
        return [*prefix, "run", APP_ID, *child_args] if prefix else []
    if install_format == "macos":
        bundle = update.macos_bundle_path(exe)
        if bundle is None:
            return []
        return ["/usr/bin/open", "-n", str(bundle), "--args", *child_args]
    if install_format in {"binary", "windows"}:
        try:
            path = exe.resolve()
        except OSError:
            path = exe
        return [str(path), *child_args]
    return []


def _runtime_summary(app_source: Path, data_root: Path, runtime: Path,
                     python: Path | None, marker: dict | None) -> list[str]:
    lines = [
        f"{COMMAND} {read_version(app_source)} ({DISPLAY_NAME})",
        f"  app       {app_source}",
        f"  studio    {data_root}",
        f"  runtime   {runtime}",
        f"  python    {python if python else 'not prepared - run `' + COMMAND + ' setup`'}",
    ]
    if python is not None and marker:
        packages = []
        if marker.get("torch"):
            packages.append(f"torch {marker.get('torch')}")
        if marker.get("numpy"):
            packages.append(f"numpy {marker.get('numpy')}")
        if packages:
            lines.append("  packages  " + ", ".join(packages))
        if marker.get("extras"):
            lines.append("  extras    " + ", ".join(str(item) for item in marker["extras"]))
    return lines


def _packaged_command(command: str, rest: list[str],
                      studio_options: argparse.Namespace | None, *,
                      active: bool) -> int:
    """Dispatch a command in a packaged installation."""
    default_root = default_data_root(platform_name(), os.environ)
    app_source = ensure_app_source(default_root)
    data_root = studio_root(
        studio_options.root if studio_options is not None else None,
        app_source=app_source)

    if command == "update":
        from . import update

        install_format = update.detect_install_format(
            environ=os.environ, executable=sys.executable)
        if install_format == "checkout":
            if is_checkout(app_source):
                return int(update.main(rest) or 0)
            print(f"{COMMAND}: this is a packaged installation whose update format could "
                  "not be determined. Download the latest release from "
                  f"{update.RELEASES_URL} or run {COMMAND} from a git checkout.",
                  file=sys.stderr)
            return 1
        return int(update.packaged_main(
            rest, app_source=app_source, work_directory=data_root,
            install_format=install_format) or 0)
    if command == "runtime":
        runtime = runtime_directory()
        python = existing_runtime_python(runtime)
        print("\n".join(_runtime_summary(app_source, data_root, runtime, python,
                                         _read_marker(runtime))))
        return 0
    if command == "setup":
        options = setup_parser().parse_args(rest)
        from . import setup

        try:
            parsed_extras = tuple(setup.parse_extras(options.extras))
        except setup.SetupError as error:
            print(f"{COMMAND}: {error}", file=sys.stderr)
            return 1
        runtime = runtime_directory()
        details = ensure_runtime(app_source, runtime, device=options.device,
                                 extras=parsed_extras, recreate=options.recreate)
        print("\n".join(_runtime_summary(
            app_source, data_root, runtime, Path(details["python"]),
            details.get("marker"))))
        return 0

    if active:
        if command in STUDIO_COMMANDS:
            return _run_studio(data_root, studio_options)
        if command in CLI_COMMANDS:
            return _run_model_cli([command, *rest])
        raise MStudioError(f"unknown command {command!r}; try `{COMMAND} --help`.")

    runtime = runtime_directory()
    python = existing_runtime_python(runtime)
    if python is None:
        print(f"{COMMAND}: preparing the Python runtime in {runtime} (this happens "
              "once; PyTorch is downloaded into the user data folder).")
        details = ensure_runtime(app_source, runtime, device="auto")
        python = Path(details["python"])
    child_args = (["studio", *rest] if command in STUDIO_COMMANDS
                  else [command, *rest])
    from . import update

    install_format = update.detect_install_format(
        environ=os.environ, executable=sys.executable,
        frozen=bool(getattr(sys, "frozen", False)))
    extra_env = {ACTIVE_ENV: "1", APP_ROOT_ENV: str(app_source),
                 DATA_ROOT_ENV: str(data_root)}
    if install_format != "checkout":
        extra_env[update.INSTALL_FORMAT_ENV] = install_format
        launcher = _packaged_launcher(install_format, child_args)
        if launcher:
            extra_env[update.LAUNCHER_COMMAND_ENV] = json.dumps(launcher)
    _reexec(python, ["-m", "mariana.mstudio", *child_args], extra_env, app_source)
    return 0


def _main(argv: list[str] | None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    from .runtime import take_runtime_flags

    stripped, nogil = take_runtime_flags([COMMAND, *raw])
    raw = stripped[1:]
    if not raw:
        command, rest = "studio", []
    elif raw[0].startswith("-") and raw[0] not in {"--version", "-V", "--help", "-h"}:
        command, rest = "studio", raw
    else:
        command, rest = raw[0], raw[1:]

    if command in {"--version", "-V", "version"}:
        print(f"{COMMAND} {read_version()} ({DISPLAY_NAME})")
        return 0
    if command in {"--help", "-h", "help"}:
        print(HELP_TEXT, end="")
        return 0
    known = set(STUDIO_COMMANDS) | set(CLI_COMMANDS) | set(SERVICE_COMMANDS)
    if command not in known:
        print(f"{COMMAND}: unknown command {command!r}. Try `{COMMAND} --help`.",
              file=sys.stderr)
        return 2

    studio_options = studio_parser().parse_args(rest) if command in STUDIO_COMMANDS else None
    found = bundled_app_source()
    if found is None:
        raise MStudioError(
            "The Mariana package could not be located. Run mstudio from a checkout "
            "or reinstall the packaged build.")
    app_source, _temporary = found
    active = os.environ.get(ACTIVE_ENV) == "1"
    packaged = active or bool(getattr(sys, "frozen", False)) or not is_checkout(app_source)

    if packaged:
        return _packaged_command(command, rest, studio_options, active=active)

    if command == "setup":
        from .setup import main as setup_main

        return int(setup_main(rest) or 0)
    if command == "update":
        from .update import main as update_main

        return int(update_main(rest) or 0)
    if command == "runtime":
        from .runtime import main as runtime_main

        return int(runtime_main(rest) or 0)
    if command in STUDIO_COMMANDS:
        mariana_args = ["studio", *rest]
    else:
        mariana_args = [command, *rest]
    return _run_checkout(Path(app_source), mariana_args, nogil)


def main(argv: list[str] | None = None) -> int:
    """``mstudio`` entry point; returns a process exit code."""
    try:
        return _main(argv)
    except MStudioError as error:
        print(f"{COMMAND}: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"\n{COMMAND}: interrupted.", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001 - setup helpers carry actionable text
        from . import setup

        if isinstance(error, (setup.SetupError, OSError)):
            print(f"{COMMAND}: {error}", file=sys.stderr)
            return 1
        raise


__all__ = [
    "APP_ID", "COMMAND", "DISPLAY_NAME", "MStudioError", "bundled_app_source",
    "default_data_root", "ensure_app_source", "ensure_runtime",
    "existing_runtime_python", "home_directory", "interpreter_candidates",
    "is_checkout", "main", "platform_name", "read_version", "runtime_directory",
    "runtime_python_path", "setup_parser", "studio_parser", "studio_root",
]


if __name__ == "__main__":
    raise SystemExit(main())
