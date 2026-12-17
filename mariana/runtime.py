"""Interpreter capabilities and the optional free-threaded (nogil) lane.

Mariana runs on the standard GIL CPython build unless a verified free-threaded
CPython (``python3.14t``) is installed beside it in ``.venv-nogil``.  That lane is
the default when available; ``--gil`` or ``MARIANA_NOGIL=0`` forces the GIL
environment.  This module is deliberately torch-free and dependency-free so the
wrapper, setup and standalone scripts can inspect either interpreter before
importing the model runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

NOGIL_VENV = ".venv-nogil"
NOGIL_MARKER = ".mariana-nogil.json"
NOGIL_ENV = "MARIANA_NOGIL"
NOGIL_ACTIVE = "MARIANA_NOGIL_ACTIVE"
NOGIL_PYTHON_ENV = "MARIANA_NOGIL_PYTHON"
NOGIL_VENV_ENV = "MARIANA_NOGIL_VENV"
PROBE_TIMEOUT = 15.0
TORCH_PROBE_TIMEOUT = 45.0
_PROBE = (
    "import json, sys, sysconfig\n"
    "print(json.dumps({\n"
    "    'executable': sys.executable,\n"
    "    'version': '%d.%d.%d' % sys.version_info[:3],\n"
    "    'implementation': sys.implementation.name,\n"
    "    'prefix': sys.prefix,\n"
    "    'base_prefix': getattr(sys, 'base_prefix', sys.prefix),\n"
    "    'cache_tag': sys.implementation.cache_tag,\n"
    "    'free_threaded': bool(sysconfig.get_config_var('Py_GIL_DISABLED')),\n"
    "    'gil_enabled': bool(getattr(sys, '_is_gil_enabled', lambda: True)()),\n"
    "}))\n"
)
# Importing torch takes a second or two, so this probe only runs for the explicit
# `mariana runtime` view, an explicit device request, or the dashboard's own
# torch process.  The parent interpreter never imports torch here.
_TORCH_PROBE = (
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
    "        info['cuda_device_count'] = count\n"
    "        info['cuda_device_names'] = names(torch.cuda.get_device_name, count)\n"
    "        info['cuda_version'] = str(getattr(torch.version, 'cuda', '') or '')\n"
    "    except Exception as error:\n"
    "        info['cuda_available'] = False\n"
    "        info['cuda_error'] = str(error) or type(error).__name__\n"
    "    try:\n"
    "        xpu = getattr(torch, 'xpu', None)\n"
    "        info['xpu_available'] = bool(xpu is not None and xpu.is_available())\n"
    "        count = int(xpu.device_count()) if info['xpu_available'] else 0\n"
    "        info['xpu_device_count'] = count\n"
    "        info['xpu_device_names'] = names(xpu.get_device_name, count) if count else []\n"
    "    except Exception as error:\n"
    "        info['xpu_available'] = False\n"
    "        info['xpu_error'] = str(error) or type(error).__name__\n"
    "    try:\n"
    "        mps = getattr(torch.backends, 'mps', None)\n"
    "        info['mps_available'] = bool(\n"
    "            mps is not None and mps.is_built() and mps.is_available())\n"
    "    except Exception as error:\n"
    "        info['mps_available'] = False\n"
    "        info['mps_error'] = str(error) or type(error).__name__\n"
    "print(json.dumps(info))\n"
)


def repository_root() -> Path:
    """The checkout that contains the package."""
    return Path(__file__).resolve().parents[1]


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on", "auto"}


def nogil_requested() -> bool:
    """Whether the environment asks for the free-threaded interpreter."""
    return _truthy(os.environ.get(NOGIL_ENV))


def gil_enabled() -> bool:
    """Whether the *current* interpreter holds the GIL."""
    checker = getattr(sys, "_is_gil_enabled", None)
    return True if checker is None else bool(checker())


def take_runtime_flags(argv: list[str]) -> tuple[list[str], bool | None]:
    """Strip ``--nogil``/``--gil`` from any position before argparse sees them.

    The choice travels to the child through ``MARIANA_NOGIL``; the marker the
    venv re-exec sets prevents a loop.  Returns ``(argv, requested)`` where
    ``requested`` is ``None`` when no flag was present.
    """
    rest = [argv[0]] if argv else ["mariana"]
    requested: bool | None = None
    for argument in argv[1:]:
        if argument == "--nogil":
            requested = True
        elif argument == "--gil":
            requested = False
        else:
            rest.append(argument)
    if requested is True:
        os.environ[NOGIL_ENV] = "1"
    elif requested is False:
        os.environ.pop(NOGIL_ENV, None)
    return rest, requested


def free_threaded() -> bool:
    """Whether the current interpreter is a free-threaded CPython build."""
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def venv_python(venv: Path | str, windows: bool | None = None) -> Path:
    """The interpreter path inside a virtual environment."""
    if windows is None:
        windows = os.name == "nt"
    return Path(venv) / ("Scripts/python.exe" if windows else "bin/python")


def interpreter_info(python: Path | str | None = None,
                     timeout: float = PROBE_TIMEOUT,
                     env: dict | None = None) -> dict | None:
    """Ask an interpreter for its version, venv and GIL state.

    Returns ``None`` when the path is missing, not executable, or does not
    answer with the expected JSON.  No project modules are imported.
    """
    path = Path(python or sys.executable)
    if not path.is_file():
        return None
    try:
        result = subprocess.run(
            [str(path), "-c", _PROBE], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in reversed(str(result.stdout or "").strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            value["path"] = str(path)
            return value
    return None


def torch_capabilities(python: Path | str | None = None,
                       timeout: float = TORCH_PROBE_TIMEOUT,
                       env: dict | None = None) -> dict | None:
    """Ask an interpreter what torch and its accelerators can do.

    Returns ``None`` when the path is missing or does not answer.  An
    interpreter without torch returns ``{"torch": False, "error": ...}`` so a
    CPU-only lane and a broken install stay distinguishable.
    """
    path = Path(python or sys.executable)
    if not path.is_file():
        return None
    try:
        result = subprocess.run(
            [str(path), "-c", _TORCH_PROBE], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in reversed(str(result.stdout or "").strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            value["path"] = str(path)
            return value
    return None


def accelerator(capabilities: dict | None) -> str:
    """The accelerator torch can use in a probed lane (``""`` when none)."""
    if not capabilities or not capabilities.get("torch"):
        return ""
    for name in ("cuda", "xpu", "mps"):
        if capabilities.get(f"{name}_available"):
            return name
    return ""


def lane_label() -> str:
    """A short name for the running interpreter lane."""
    if not free_threaded():
        return "GIL"
    return "nogil" if not gil_enabled() else "free-threaded (GIL on)"


def gpu_summary(capabilities: dict | None) -> str:
    """One line describing torch and its accelerator for the runtime view."""
    if not capabilities:
        return "missing"
    if not capabilities.get("torch"):
        return f"torch missing ({capabilities.get('error', 'not installed')})"
    version = str(capabilities.get("version") or "?")
    kind = accelerator(capabilities)
    if kind == "cuda":
        names = [name for name in capabilities.get("cuda_device_names") or [] if name]
        return f"torch {version}; CUDA {', '.join(names) or 'available'}"
    if kind == "xpu":
        names = [name for name in capabilities.get("xpu_device_names") or [] if name]
        return f"torch {version}; XPU {', '.join(names) or 'available'}"
    if kind == "mps":
        return f"torch {version}; Apple MPS"
    return f"torch {version}; CPU only"


def configured_nogil_venv(root: Path | str | None = None) -> Path:
    """The free-threaded venv path, honouring ``MARIANA_NOGIL_VENV``."""
    configured = os.environ.get(NOGIL_VENV_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path(root or repository_root()) / NOGIL_VENV


def nogil_lane_ready(venv: Path | str | None = None) -> bool:
    """Whether an installer left the lane ready; missing markers mean usable."""
    if venv is None:
        return True
    try:
        value = json.loads(
            (Path(venv) / NOGIL_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return not (isinstance(value, dict) and value.get("ready") is False)


def nogil_python(root: Path | str | None = None,
                 verify: bool = True) -> Path | None:
    """The first usable free-threaded interpreter, or ``None``.

    Candidates are ``MARIANA_NOGIL_PYTHON``, the project ``.venv-nogil`` and,
    when ``verify`` is false, the usual ``python3.14t``/``python3.13t`` names.
    With ``verify`` the interpreter must report a free-threaded build with the
    GIL disabled, so a broken or re-enabled environment never becomes the lane.
    """
    override = os.environ.get(NOGIL_PYTHON_ENV)
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    venv = configured_nogil_venv(root)
    venv_interpreter = venv_python(venv)
    candidates.append(venv_interpreter)
    if not verify:
        for name in ("python3.14t", "python3.13t", "python3t"):
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))
    seen: set[str] = set()
    env = {**os.environ, "PYTHON_GIL": "0"}
    for candidate in candidates:
        key = str(candidate)
        if key in seen or not candidate.is_file():
            continue
        seen.add(key)
        if candidate == venv_interpreter and not override and not nogil_lane_ready(venv):
            continue  # setup marked a half-installed lane as not selectable
        if not verify:
            return candidate
        info = interpreter_info(candidate, env=env)
        if info and info.get("free_threaded") and not info.get("gil_enabled"):
            return candidate
    return None


def report(root: Path | str | None = None, probe_torch: bool = False) -> dict:
    """Describe the current interpreter and both project virtual environments.

    ``probe_torch`` runs one short subprocess per lane and reports its torch
    build and accelerators.  It is off by default because the dashboard and
    tests do not need to pay for three torch imports.
    """
    root = Path(root or repository_root())
    project = root / ".venv"
    if not venv_python(project).is_file() and venv_python(root / "venv").is_file():
        project = root / "venv"
    nogil = configured_nogil_venv(root)
    data = {
        "root": str(root),
        "current": interpreter_info(sys.executable),
        "project_venv": interpreter_info(venv_python(project)),
        "nogil_venv": interpreter_info(venv_python(nogil)),
        "nogil_available": nogil_python(root) is not None,
        "nogil_requested": nogil_requested(),
        "environment": {
            NOGIL_ENV: os.environ.get(NOGIL_ENV, ""),
            NOGIL_ACTIVE: os.environ.get(NOGIL_ACTIVE, ""),
            "PYTHON_GIL": os.environ.get("PYTHON_GIL", ""),
        },
    }
    if probe_torch:
        lanes = [key for key in ("current", "project_venv", "nogil_venv") if data[key]]
        # The project venv and the running interpreter are usually the same
        # executable; probing each distinct path once, in parallel, avoids
        # paying for two or three sequential torch imports.
        targets: dict[str, str] = {}
        for key in lanes:
            # ``abspath`` normalises relative paths without resolving the venv's
            # interpreter symlink (which would escape the virtual environment).
            path = str(data[key]["path"])
            targets[key] = os.path.abspath(path)
        distinct = list(dict.fromkeys(targets[key] for key in lanes))
        results: dict[str, dict | None] = {}
        if len(distinct) == 1:
            results[distinct[0]] = torch_capabilities(distinct[0])
        elif distinct:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=len(distinct), thread_name_prefix="torch-probe") as pool:
                pending = {target: pool.submit(torch_capabilities, target) for target in distinct}
                for target, future in pending.items():
                    try:
                        results[target] = future.result()
                    except Exception:  # noqa: BLE001 - a broken probe reports missing
                        results[target] = None
        for key in lanes:
            data[key]["torch"] = results.get(targets[key])
    return data


def _line(label: str, info: dict | None) -> str:
    if not info:
        return f"{label:<14} missing"
    runtime = "nogil" if info.get("free_threaded") and not info.get("gil_enabled") else (
        "free-threaded (GIL on)" if info.get("free_threaded") else "GIL")
    return (f"{label:<14} {info.get('version', '?'):<10} {runtime:<20} "
            f"{info.get('executable', '')}")


def _gpu_line(info: dict | None) -> str:
    if not info:
        return ""
    return gpu_summary(info.get("torch"))


def main(argv: list[str] | None = None) -> int:
    """``python -m mariana.runtime [--json]``: print the interpreter matrix."""
    parser = argparse.ArgumentParser(
        prog="mariana runtime",
        description="Show the GIL/nogil interpreter matrix, torch build and "
                    "whether each lane has a usable accelerator.",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--no-torch", action="store_true",
                        help="skip the torch/GPU probe for a fast interpreter-only view")
    parser.add_argument("--require-nogil", action="store_true",
                        help="exit 1 unless a usable free-threaded interpreter exists")
    args = parser.parse_args(argv)
    data = report(probe_torch=not args.no_torch)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print("Mariana interpreters")
        for label, key in (("current", "current"), ("project venv", "project_venv"),
                           ("nogil venv", "nogil_venv")):
            info = data[key]
            print(_line(label, info))
            if info is not None:
                print(f"{'':<14} {_gpu_line(info)}")
        print()
        if data["nogil_available"]:
            print("Free-threaded lane: available and preferred "
                  "(use `--gil` or MARIANA_NOGIL=0 to force the GIL lane)")
            nogil = data.get("nogil_venv") or {}
            caps = nogil.get("torch")
            if not args.no_torch and caps and caps.get("torch") and not accelerator(caps):
                print("GPU in the free-threaded lane: unavailable. Install a GPU "
                      "build there with `python scripts/venv_matrix.py create "
                      "--install --profile auto --reinstall`.")
        else:
            print("Free-threaded lane: not installed; using the GIL lane "
                  "(run `python scripts/venv_matrix.py create --install`)")
    return 1 if args.require_nogil and not data["nogil_available"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
