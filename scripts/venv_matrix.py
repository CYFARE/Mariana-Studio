#!/usr/bin/env python3
"""Create and compare the GIL and free-threaded (nogil) Python environments.

The free-threaded lane lives in ``.venv-nogil`` and is optional.  It is safe for
PyTorch free-threaded wheels, NumPy and the torch-free Mariana
agent/studio-memory modules.  Recent PyTorch releases publish CUDA, XPU and CPU
wheels for the free-threaded ABI; the default profile is ``auto`` so the lane
matches the GIL environment.  Optional packages may still lag behind, so the
installer reports the torch build and accelerator it actually resolved instead
of assuming a GPU wheel exists.

Examples
--------
    python scripts/venv_matrix.py status
    python scripts/venv_matrix.py create --install          # uv-managed 3.14t, auto GPU
    python scripts/venv_matrix.py create --install --profile cuda --reinstall
    python scripts/venv_matrix.py create --install --extras all
    python scripts/venv_matrix.py test                      # safe subset, nogil
    python scripts/venv_matrix.py test --both               # both lanes in parallel
    python scripts/venv_matrix.py bench
    python scripts/venv_matrix.py run -- scripts/parallel_bench.py

No runtime data under trained-model/, models/, datasets/, exports/, backups/ or
agent-workspace/ is read or written.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIL_VENV = ROOT / ".venv"
NOGIL_VENV = ROOT / ".venv-nogil"
MARKER = ".mariana-nogil.json"
PROFILES = ("auto", "cpu", "cuda", "xpu")
EXTRAS = ("data", "export", "finetune")
# Pure-Python or core-runtime tests that do not require a GPU, optional model
# toolchain, network, or runtime data.  ``--full`` runs the complete suite.
SAFE_TESTS = (
    "tests/test_agents.py",
    "tests/test_agents_schema.py",
    "tests/test_agents_toolcalls.py",
    "tests/test_agents_mission.py",
    "tests/test_agents_tools.py",
    "tests/test_studio_chats.py",
    "tests/test_studio_chat_solo.py",
    "tests/test_studio_chat_swarm.py",
    "tests/test_studio_ide.py",
    "tests/test_standards.py",
)
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
RESET = "\033[0m"
TORCH_PROBE = (
    "import json\n"
    "info = {'torch': False}\n"
    "try:\n"
    "    import torch\n"
    "except Exception as error:\n"
    "    info['error'] = str(error) or type(error).__name__\n"
    "else:\n"
    "    info.update({'torch': True, 'version': str(torch.__version__)})\n"
    "    def names(getter, count):\n"
    "        result = []\n"
    "        for index in range(max(0, int(count))):\n"
    "            try:\n"
    "                result.append(str(getter(index)))\n"
    "            except Exception:\n"
    "                result.append('')\n"
    "        return result\n"
    "    try:\n"
    "        info['cuda_available'] = bool(torch.cuda.is_available())\n"
    "        count = int(torch.cuda.device_count()) if info['cuda_available'] else 0\n"
    "        info['cuda_device_names'] = names(torch.cuda.get_device_name, count)\n"
    "    except Exception:\n"
    "        info['cuda_available'] = False\n"
    "    try:\n"
    "        xpu = getattr(torch, 'xpu', None)\n"
    "        info['xpu_available'] = bool(xpu is not None and xpu.is_available())\n"
    "        count = int(xpu.device_count()) if info['xpu_available'] else 0\n"
    "        info['xpu_device_names'] = names(xpu.get_device_name, count) if count else []\n"
    "    except Exception:\n"
    "        info['xpu_available'] = False\n"
    "    try:\n"
    "        mps = getattr(torch.backends, 'mps', None)\n"
    "        info['mps_available'] = bool(\n"
    "            mps is not None and mps.is_built() and mps.is_available())\n"
    "    except Exception:\n"
    "        info['mps_available'] = False\n"
    "print(json.dumps(info))\n"
)


def _accelerator(info: dict | None) -> str:
    if not info or not info.get("torch"):
        return ""
    for name in ("cuda", "xpu", "mps"):
        if info.get(f"{name}_available"):
            return name
    return ""


def _color(text: str, color: str) -> str:
    return text if not sys.stdout.isatty() else f"{color}{text}{RESET}"


def _python(venv: Path) -> Path:
    windows = os.name == "nt"
    return venv / ("Scripts/python.exe" if windows else "bin/python")


def _is_inside(path: Path, folder: Path) -> bool:
    """True when ``path`` is inside ``folder`` after resolving symlinks."""
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
    except (OSError, ValueError):
        return False
    return True


def _run(command: list[str], *, timeout: float | None = None, check: bool = False,
         env: dict | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=check, env=env,
        capture_output=capture,
    )


def _uv() -> str | None:
    return shutil.which("uv")


def _ensure_uv(install: bool = True) -> str | None:
    """Find uv, installing it through the project setup helper when allowed."""
    found = _uv()
    if found:
        return found
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from mariana.setup import ensure_uv
    except Exception as error:  # noqa: BLE001 - the script stays usable without it
        print(f"Could not load the uv bootstrap from mariana.setup: {error}")
        return None
    try:
        path = ensure_uv(install=install)
    except Exception as error:  # noqa: BLE001 - report the actionable message
        print(f"Could not install uv automatically: {error}")
        return None
    return str(path) if path is not None else None


def _uv_find(request: str, uv: str | None = None) -> Path | None:
    """Ask uv for an already-installed interpreter without downloading one."""
    uv = uv or _uv()
    if uv is None:
        return None
    try:
        result = _run([uv, "python", "find", "--no-python-downloads", request],
                      timeout=30, capture=True)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    candidate = Path(result.stdout.strip().splitlines()[-1].strip())
    return candidate if candidate.is_file() else None


def find_nogil_interpreter(install: bool = False) -> Path | None:
    """Find a free-threaded CPython, optionally installing one with uv."""
    configured = os.environ.get("MARIANA_NOGIL_PYTHON")
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.is_file():
            found = shutil.which(configured)
            if found:
                candidate = Path(found)
        if candidate.is_file():
            return candidate
    for name in ("python3.14t", "python3.13t", "python3t"):
        found = shutil.which(name)
        if found:
            return Path(found)
    uv = _ensure_uv(install) if install else _uv()
    for request in ("3.14t", "3.13t"):
        found = _uv_find(request, uv)
        if found:
            return found
    if install:
        if uv is None:
            print("uv is not installed and could not be installed automatically, "
                  "so no free-threaded interpreter can be downloaded. Install "
                  "CPython with free-threading (python3.14t) and pass "
                  "MARIANA_NOGIL_PYTHON=/path/to/python3.14t.")
            return None
        print("Installing a free-threaded CPython with uv…")
        for request in ("3.14t", "3.13t"):
            try:
                result = _run([uv, "python", "install", request])
            except (OSError, subprocess.TimeoutExpired) as error:
                print(f"uv could not install {request}: {error}")
                continue
            if result.returncode != 0:
                continue
            found = _uv_find(request, uv)
            if found:
                return found
        return None
    return None


def _interpreter_info(python: Path) -> dict | None:
    """Probe a lane without importing the project into this process."""
    code = (
        "import json, sys, sysconfig; print(json.dumps({"
        "'version': '%d.%d.%d' % sys.version_info[:3],"
        "'free_threaded': bool(sysconfig.get_config_var('Py_GIL_DISABLED')),"
        "'gil_enabled': bool(getattr(sys, '_is_gil_enabled', lambda: True)())}))"
    )
    try:
        result = _run([str(python), "-c", code], timeout=20, capture=True)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            value["path"] = str(python)
            return value
    return None


def _torch_info(python: Path) -> dict | None:
    """Probe a lane's torch build and accelerators without importing it here."""
    try:
        result = _run([str(python), "-c", TORCH_PROBE], timeout=90, capture=True)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _requirements(profile: str, extras: list[str]) -> list[str]:
    filename = "requirements.txt" if profile == "auto" else f"requirements-{profile}.txt"
    files = [ROOT / filename]
    files.extend(ROOT / f"requirements-{name}.txt" for name in extras)
    missing = [str(path.name) for path in files if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing requirement file(s): {', '.join(missing)}")
    return [str(path) for path in files]


def _install(python: Path, profile: str, extras: list[str], dev: bool,
             reinstall: bool = False) -> None:
    packages = ["-r", *_requirements(profile, extras)]
    if dev:
        packages += ["pytest", "pyflakes"]
    uv = _uv()
    if uv:
        command = [uv, "pip", "install", "--python", str(python), *packages]
        if reinstall:
            command.insert(3, "--reinstall")
    else:
        command = [str(python), "-m", "pip", "install",
                   "--disable-pip-version-check", *packages]
        if reinstall:
            command.insert(4, "--force-reinstall")
    print("Installing into the free-threaded lane:")
    print("  " + " ".join(command))
    result = _run(command, timeout=None)
    if result.returncode != 0 and uv:
        print("uv could not install the requirements; retrying with python -m pip.")
        command = [str(python), "-m", "pip", "install",
                   "--disable-pip-version-check", *packages]
        if reinstall:
            command.insert(4, "--force-reinstall")
        result = _run(command, timeout=None)
    if result.returncode != 0:
        raise SystemExit("The free-threaded install failed; see the output above.")


def _write_marker(venv: Path, info: dict, profile: str, extras: list[str],
                  torch_info: dict | None = None, ready: bool = True) -> None:
    marker = {
        "python": info.get("path"),
        "version": info.get("version"),
        "free_threaded": info.get("free_threaded"),
        "gil_enabled": info.get("gil_enabled"),
        "profile": profile,
        "extras": extras,
        "torch": torch_info,
        "ready": bool(ready),
        "source": "venv_matrix",
        "created": time.time(),
    }
    temporary = None
    try:
        marker_path = venv / MARKER
        temporary = marker_path.with_name(marker_path.name + ".tmp")
        temporary.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, marker_path)
    except OSError as error:
        print(f"Warning: could not write {marker_path}: {error}")
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _read_marker(venv: Path) -> dict | None:
    try:
        value = json.loads((venv / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _pip_available(python: Path) -> bool:
    try:
        result = _run([str(python), "-m", "pip", "--version"],
                      timeout=30, capture=True)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _ensure_pip(python: Path, uv: str | None) -> bool:
    """Make ``python -m pip`` usable even for a uv-created venv."""
    if _pip_available(python):
        return True
    print("Seeding pip into the free-threaded lane…")
    try:
        if uv:
            _run([uv, "pip", "install", "--python", str(python),
                  "pip", "setuptools", "wheel"])
        if not _pip_available(python):
            _run([str(python), "-m", "ensurepip", "--upgrade"])
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Warning: could not seed pip: {error}")
    return _pip_available(python)


def _remove_existing_venv(venv: Path) -> None:
    """Remove a lane, unlinking a symlink instead of following it to its target."""
    if venv.is_symlink():
        try:
            venv.unlink()
        except OSError as error:
            raise SystemExit(
                f"Could not remove the symlink at {venv}: {error}. Remove it yourself "
                "and run the command again."
            ) from None
        return
    _remove_tree(venv)


def _remove_tree(venv: Path) -> None:
    try:
        shutil.rmtree(venv)
        return
    except OSError:
        pass
    for folder, _, files in os.walk(venv):
        for name in [folder, *(str(Path(folder) / item) for item in files)]:
            try:
                os.chmod(name, stat.S_IREAD | stat.S_IWRITE | stat.S_IEXEC)
            except OSError:
                pass
    try:
        shutil.rmtree(venv)
    except OSError as error:
        raise SystemExit(
            f"Could not remove {venv}: {error}. Close Studio or any terminal "
            "using it, then run the command again."
        ) from None


def command_create(args: argparse.Namespace) -> int:
    venv = Path(args.venv).expanduser() if args.venv else NOGIL_VENV
    python = _python(venv)
    if (_is_inside(venv, GIL_VENV) or _is_inside(GIL_VENV, venv)
            or venv.resolve() == GIL_VENV.resolve()):
        raise SystemExit(
            "Refusing to use the GIL environment for the free-threaded lane; "
            "pass a separate --venv path or set MARIANA_NOGIL_VENV.")
    install_requested = bool(args.install or args.install_python)
    uv = _ensure_uv(install_requested)
    if args.recreate and (venv.exists() or venv.is_symlink()):
        if venv.resolve() == ROOT.resolve():
            raise SystemExit("Refusing to recreate the repository root")
        if not venv.is_symlink() and not (venv / "pyvenv.cfg").is_file():
            raise SystemExit(f"Refusing to remove {venv}: it is not a virtual environment")
        print(f"Removing {venv} …")
        _remove_existing_venv(venv)
    if not python.is_file():
        interpreter = find_nogil_interpreter(install=install_requested)
        if interpreter is None:
            print("No free-threaded CPython was found. Run with "
                  "`--install-python` (uses uv) or install python3.14t.")
            return 2
        print(f"Creating {venv} from {interpreter} …")
        try:
            result = None
            if uv:
                result = _run([uv, "venv", "--python", str(interpreter),
                               "--seed", str(venv)])
                if result.returncode != 0:
                    print("uv could not create the environment; trying python -m venv.")
                    result = _run([str(interpreter), "-m", "venv", str(venv)])
            else:
                result = _run([str(interpreter), "-m", "venv", str(venv)])
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"Creating the free-threaded virtual environment failed: {error}")
            return 2
        if result.returncode != 0 or not python.is_file():
            print("Creating the free-threaded virtual environment failed.")
            return 2
    if not _ensure_pip(python, uv):
        print("The free-threaded environment has no pip; recreate it with "
              "`create --install --recreate`.")
        return 2
    info = _interpreter_info(python)
    if not info or not info.get("free_threaded"):
        print(f"{python} is not a free-threaded CPython build.")
        return 2
    if info.get("gil_enabled"):
        print(f"{python} is free-threaded but the GIL is enabled; unset PYTHON_GIL "
              "and recreate the lane.")
        return 2
    extras = list(args.extras or [])
    torch_info = _torch_info(python) if args.install else None
    if args.install:
        # Invalidate the old marker before pip runs: an interrupted or failed
        # install must never leave a lane that a previous run verified marked
        # still ready.
        _write_marker(venv, info, args.profile, extras, torch_info, ready=False)
        # A CPU-only torch already satisfies `torch>=2.5`, so a plain install
        # will not replace it when the requested profile is GPU-capable.  Force
        # the download when the lane currently has no accelerator or the caller
        # asked explicitly.
        switch_gpu = (args.profile in {"auto", "cuda", "xpu"}
                      and torch_info is not None
                      and torch_info.get("torch")
                      and not _accelerator(torch_info))
        _install(python, args.profile, extras, dev=not args.no_dev,
                 reinstall=args.reinstall or switch_gpu)
        info = _interpreter_info(python) or info
        torch_info = _torch_info(python)
        ready = bool(torch_info and torch_info.get("torch"))
        _write_marker(venv, info, args.profile, extras, torch_info, ready=ready)
    elif (_read_marker(venv) or {}).get("ready") is True:
        # `create` without --install verifies and repairs the environment; it
        # must not downgrade the marker left by an earlier successful install.
        ready = True
        print("Keeping the existing verified lane marker; pass `--install` to refresh it.")
    else:
        ready = False
        _write_marker(venv, info, args.profile, extras, None, ready=False)
    if ready:
        print(_color("Free-threaded lane ready.", GREEN))
    elif args.install:
        print(_color("The lane is installed but torch is not importable, so it is not "
                     "marked ready; inspect the output above.", YELLOW))
    else:
        print("Free-threaded environment prepared; pass `--install` to install the "
              "requirements and mark it ready.")
    print(f"  venv      {venv}")
    print(f"  python    {info.get('version')} ({info.get('path')})")
    print(f"  profile   {args.profile}"
          + (f" + {', '.join(extras)}" if extras else ""))
    if torch_info:
        if torch_info.get("torch"):
            hardware = _accelerator(torch_info) or "CPU only"
            print(f"  torch     {torch_info.get('version')} ({hardware})")
            if (args.profile in {"auto", "cuda", "xpu"}
                    and not _accelerator(torch_info)):
                print(_color(
                    "  warning   this install resolved a CPU-only torch build; the "
                    "free-threaded lane cannot use the GPU until a matching wheel "
                    "is available. The GIL lane remains usable with `--gil`.",
                    YELLOW))
        else:
            print(_color(f"  torch     not importable: {torch_info.get('error', '')}",
                         YELLOW))
    print("  run       python mariana.py studio")
    print("  force GIL python mariana.py --gil studio")
    return 0


def command_status(args: argparse.Namespace) -> int:
    gil = _interpreter_info(_python(GIL_VENV))
    nogil = _interpreter_info(_python(NOGIL_VENV))
    marker = _read_marker(NOGIL_VENV)
    gil_torch = _torch_info(_python(GIL_VENV)) if gil else None
    nogil_torch = _torch_info(_python(NOGIL_VENV)) if nogil else None
    data = {
        "root": str(ROOT),
        "gil": gil,
        "nogil": nogil,
        "gil_torch": gil_torch,
        "nogil_torch": nogil_torch,
        "marker": marker,
        "default_python": sys.executable,
    }
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    print("Mariana interpreter matrix")
    for label, info, torch_info in (("GIL venv", gil, gil_torch),
                                    ("nogil venv", nogil, nogil_torch)):
        if not info:
            print(f"  {label:<12} missing ({_python(GIL_VENV if label == 'GIL venv' else NOGIL_VENV)})")
            continue
        lane = ("nogil" if info.get("free_threaded") and not info.get("gil_enabled")
                else "free-threaded (GIL on)" if info.get("free_threaded") else "GIL")
        print(f"  {label:<12} {info.get('version'):<10} {lane:<20} {info.get('path')}")
        if torch_info and torch_info.get("torch"):
            hardware = _accelerator(torch_info) or "CPU only"
            print(f"  {'':<12} torch {torch_info.get('version')} ({hardware})")
        else:
            print(f"  {'':<12} torch not available")
    print(f"  script       {sys.executable}")
    if marker:
        print(f"  profile      {marker.get('profile')}"
              + (f" + {', '.join(marker.get('extras') or [])}"
                 if marker.get("extras") else ""))
    if nogil and nogil.get("free_threaded") and not nogil.get("gil_enabled"):
        if marker and marker.get("ready") is False:
            print(_color(
                "  Default: unavailable until setup or create --install repairs the lane",
                YELLOW))
            return 0
        print(_color("  Default: the free-threaded lane is used when verified", GREEN))
        print("  Force GIL: python mariana.py --gil studio")
        if nogil_torch and nogil_torch.get("torch") and not _accelerator(nogil_torch):
            print(_color(
                "  GPU: the free-threaded lane has a CPU-only torch build; reinstall "
                "with `create --install --profile auto --reinstall` for a GPU wheel.",
                YELLOW))
    else:
        print(_color("  Run: python scripts/venv_matrix.py create --install", YELLOW))
    return 0


def _pytest_command(python: Path, full: bool) -> list[str]:
    tests = [] if full else list(SAFE_TESTS)
    return [str(python), "-m", "pytest", "-q", *tests]


def command_test(args: argparse.Namespace) -> int:
    nogil_python = _python(NOGIL_VENV)
    if not nogil_python.is_file():
        print("The nogil venv is missing; run create --install first.")
        return 2
    env = {**os.environ, "PYTHON_GIL": "0", "MARIANA_NOGIL": "1"}
    if not args.both:
        return _run(_pytest_command(nogil_python, args.full), env=env).returncode
    gil_python = _python(GIL_VENV)
    if not gil_python.is_file():
        print("The GIL venv is missing; run `python mariana.py setup` first.")
        return 2
    print("Running the GIL and nogil test lanes in parallel…")
    processes = [
        ("GIL", subprocess.Popen(_pytest_command(gil_python, args.full), cwd=ROOT,
                                 text=True, env={**os.environ, "PYTHON_GIL": "1"})),
        ("nogil", subprocess.Popen(_pytest_command(nogil_python, args.full), cwd=ROOT,
                                   text=True, env=env)),
    ]
    failed = 0
    for label, process in processes:
        code = process.wait()
        print(f"{label}: exit {code}")
        failed += code != 0
    return 1 if failed else 0


def _bench(python: Path, tasks: int) -> dict | None:
    try:
        result = _run([str(python), str(ROOT / "scripts" / "parallel_bench.py"),
                       "--json", "--tasks", str(tasks)], timeout=600, capture=True,
                      env={**os.environ, "PYTHONPATH": str(ROOT)})
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "speedup" in value:
            return value
    return None


def command_bench(args: argparse.Namespace) -> int:
    gil = _bench(_python(GIL_VENV), args.tasks) if _python(GIL_VENV).is_file() else None
    nogil = _bench(_python(NOGIL_VENV), args.tasks) if _python(NOGIL_VENV).is_file() else None
    if not gil and not nogil:
        print("Neither lane is ready; create the venvs first.")
        return 2
    print("Mariana parallel benchmark")
    for label, result in (("GIL", gil), ("nogil", nogil)):
        if not result:
            print(f"  {label:<8} unavailable")
            continue
        print(f"  {label:<8} serial {result['serial_seconds']:>6.3f}s  "
              f"threaded {result['threaded_seconds']:>6.3f}s  "
              f"speedup {result['speedup']:>5.2f}x  "
              f"workers {result['workers']}")
    if gil and nogil and gil.get("threaded_seconds") and nogil.get("threaded_seconds"):
        ratio = gil["threaded_seconds"] / nogil["threaded_seconds"]
        print(f"  nogil threaded throughput advantage: {ratio:.2f}x")
        if ratio < 1.05:
            print("  The lanes are close; nogil is not a clear win for this workload.")
    return 0


def command_run(args: argparse.Namespace) -> int:
    python = _python(NOGIL_VENV)
    if not python.is_file():
        print("The nogil venv is missing; run create --install first.")
        return 2
    command = list(args.command or [])
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        print("Pass a command after `--`, for example: "
              "venv_matrix.py run -- scripts/parallel_bench.py")
        return 2
    env = {**os.environ, "PYTHON_GIL": "0", "MARIANA_NOGIL": "1",
           "PYTHONPATH": str(ROOT)}
    return _run([str(python), *command], env=env).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create", help="create/install the free-threaded venv")
    create.add_argument("--venv", default=None, help="target directory (default .venv-nogil)")
    create.add_argument("--profile", choices=PROFILES, default="auto",
                        help="requirements profile (default auto: GPU-first when a "
                             "matching free-threaded wheel exists)")
    create.add_argument("--extras", nargs="*", choices=EXTRAS, default=[],
                        help="optional requirement groups")
    create.add_argument("--install", action="store_true",
                        help="install requirements into the lane")
    create.add_argument("--reinstall", action="store_true",
                        help="force a fresh wheel download (needed to replace a "
                             "CPU-only torch with a GPU build)")
    create.add_argument("--install-python", action="store_true",
                        help="let uv download a free-threaded CPython when missing")
    create.add_argument("--no-dev", action="store_true",
                        help="do not install pytest/pyflakes")
    create.add_argument("--recreate", action="store_true",
                        help="delete an existing .venv-nogil first")
    create.set_defaults(handler=command_create)

    status = sub.add_parser("status", help="show the interpreter matrix")
    status.add_argument("--json", action="store_true")
    status.set_defaults(handler=command_status)

    test = sub.add_parser("test", help="run tests in the nogil lane")
    test.add_argument("--full", action="store_true", help="run the complete suite")
    test.add_argument("--both", action="store_true",
                      help="run the GIL and nogil lanes in parallel")
    test.set_defaults(handler=command_test)

    bench = sub.add_parser("bench", help="compare threaded throughput in both lanes")
    bench.add_argument("--tasks", type=int, default=6000)
    bench.set_defaults(handler=command_bench)

    run = sub.add_parser("run", help="run a torch-free command under nogil")
    run.add_argument("command", nargs=argparse.REMAINDER)
    run.set_defaults(handler=command_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
