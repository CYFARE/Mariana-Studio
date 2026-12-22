"""Detect and install the optional Python requirement groups Studio can use.

The web UI asks this service which requirement files are not satisfied and can
start one background pip job.  Only the known files below are ever installed;
callers cannot supply package names or commands.  Platform markers are
evaluated for real, an externally managed system Python or a missing pip is
reported with an exact next step instead of looping, and packages pip proves
unavailable for this platform are remembered so every Studio start does not
retry the same impossible install.
"""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import re
import sys
import sysconfig
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..workspace import read_json, write_json
from .browser import browser_runtime_ready
from .errors import BadRequestError, UnavailableError

REQUIREMENTS_ROOT = Path(__file__).resolve().parents[2]
_CACHE_SECONDS = 15.0
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_EXTERNALLY_MANAGED = (
    "externally-managed-environment",
    "externally managed environment",
    "externally managed",
)
_STATE_VERSION = 1
_MAX_SIGNATURES = 8
_MAX_BLOCKED_PACKAGES = 200
_MARKER_TOKENS = ("===", "==", "!=", ">=", "<=", "~=", ">", "<")
_NO_MATCH_PATTERNS = (
    r"No matching distribution found for\s+([A-Za-z0-9][A-Za-z0-9._-]*)",
    r"Could not find a version that satisfies the requirement\s+([A-Za-z0-9][A-Za-z0-9._-]*)",
    r"Failed building wheel for\s+([A-Za-z0-9][A-Za-z0-9._-]*)",
    r"Could not build wheels for\s+([A-Za-z0-9][A-Za-z0-9._-]*)",
)


@dataclass(frozen=True)
class RequirementGroup:
    """One requirements file and the feature it unlocks."""

    id: str
    title: str
    description: str
    file: str
    required: bool = False
    browser: bool = False


GROUPS = (
    RequirementGroup("core", "Core runtime", "PyTorch and NumPy", "requirements.txt", required=True),
    RequirementGroup("finetune", "Fine-tuning", "Transformers chat, adapters and training", "requirements-finetune.txt"),
    RequirementGroup("export", "Export toolchain", "GGUF, ONNX and safetensors conversion", "requirements-export.txt"),
    RequirementGroup("data", "Dataset tooling", "Hugging Face downloads and Parquet corpus support", "requirements-data.txt"),
    RequirementGroup("voice", "Voice input", "Local Whisper transcription (faster-whisper)", "requirements-voice.txt"),
    RequirementGroup("browser", "Embedded browser",
                     "Playwright and a Chromium build for the IDE browser panel",
                     "requirements-browser.txt", browser=True),
)
_BY_ID = {group.id: group for group in GROUPS}


class _UnknownMarker(ValueError):
    """A marker uses a variable or syntax this evaluator does not support."""


def _marker_environment() -> dict[str, str]:
    return {
        "platform_system": platform.system(),
        "sys_platform": sys.platform,
        "os_name": os.name,
        "platform_machine": platform.machine(),
        "platform_release": platform.release(),
        "platform_version": platform.version(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_full_version": platform.python_version(),
        "implementation_name": sys.implementation.name,
        "implementation_version": platform.python_version(),
    }


def _numeric_parts(value: str):
    try:
        return tuple(int(part) for part in str(value).split("."))
    except ValueError:
        return None


def _marker_compare(left, op: str, right) -> bool:
    left_text, right_text = str(left), str(right)
    if op in {"in", "not in"}:
        found = left_text in right_text
        return found if op == "in" else not found
    left_version, right_version = _numeric_parts(left_text), _numeric_parts(right_text)
    if op == "~=":
        if left_version is None or right_version is None or not right_version:
            return left_text.lower() == right_text.lower()
        prefix = right_version[:-1] if len(right_version) > 1 else right_version
        return left_version >= right_version and left_version[:len(prefix)] == prefix
    if left_version is not None and right_version is not None:
        width = max(len(left_version), len(right_version))
        a = left_version + (0,) * (width - len(left_version))
        b = right_version + (0,) * (width - len(right_version))
    elif op in {"==", "===", "!="}:
        a, b = left_text.lower(), right_text.lower()
    else:
        a, b = left_text, right_text
    if op in {"==", "==="}:
        return a == b
    if op == "!=":
        return a != b
    if op == ">=":
        return a >= b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == "<":
        return a < b
    raise _UnknownMarker(f"unsupported marker operator {op!r}")


class _MarkerParser:
    """Recursive-descent evaluator for the PEP 508 marker subset in requirements."""

    def __init__(self, expression: str, environment: dict[str, str]):
        self.tokens = self._tokenize(expression)
        self.environment = environment
        self.index = 0

    @staticmethod
    def _tokenize(expression: str) -> list[tuple[str, str]]:
        tokens: list[tuple[str, str]] = []
        index = 0
        while index < len(expression):
            char = expression[index]
            if char.isspace():
                index += 1
                continue
            if char in "()":
                tokens.append((char, char))
                index += 1
                continue
            operator = next((item for item in _MARKER_TOKENS
                             if expression.startswith(item, index)), "")
            if operator:
                tokens.append(("op", operator))
                index += len(operator)
                continue
            if char in "\"'":
                quote = char
                index += 1
                start = index
                while index < len(expression) and expression[index] != quote:
                    index += 1
                if index >= len(expression):
                    raise _UnknownMarker("unterminated marker string")
                tokens.append(("str", expression[start:index]))
                index += 1
                continue
            word = re.match(r"[A-Za-z_][A-Za-z0-9_]*", expression[index:])
            if word:
                tokens.append(("ident", word.group(0)))
                index += len(word.group(0))
                continue
            number = re.match(r"[0-9][A-Za-z0-9._*+!-]*", expression[index:])
            if number:
                tokens.append(("str", number.group(0)))
                index += len(number.group(0))
                continue
            raise _UnknownMarker(f"unsupported marker character {char!r}")
        return tokens

    def _peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def _next(self):
        token = self._peek()
        if token is None:
            raise _UnknownMarker("unexpected end of marker")
        self.index += 1
        return token

    def _accept_ident(self, word: str) -> bool:
        token = self._peek()
        if token and token[0] == "ident" and token[1].lower() == word:
            self.index += 1
            return True
        return False

    def parse(self) -> bool:
        value = self._or()
        if self._peek() is not None:
            raise _UnknownMarker("trailing marker tokens")
        return bool(value)

    def _or(self):
        value = self._and()
        while self._accept_ident("or"):
            other = self._and()
            value = bool(value) or bool(other)
        return value

    def _and(self):
        value = self._not()
        while self._accept_ident("and"):
            other = self._not()
            value = bool(value) and bool(other)
        return value

    def _not(self):
        if self._accept_ident("not"):
            return not bool(self._not())
        return self._comparison()

    def _value(self):
        kind, raw = self._next()
        if kind == "(":
            value = self._or()
            closing = self._next()
            if closing[0] != ")":
                raise _UnknownMarker("expected closing parenthesis in marker")
            return value
        if kind == "str":
            return raw
        if kind == "ident":
            lowered = raw.lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
            if raw not in self.environment:
                raise _UnknownMarker(f"unknown marker variable {raw!r}")
            return self.environment[raw]
        raise _UnknownMarker("unexpected token in marker")

    def _comparison(self):
        left = self._value()
        token = self._peek()
        if token is None:
            return left
        operator = ""
        if token[0] == "op":
            operator = token[1]
            self.index += 1
        elif token[0] == "ident" and token[1].lower() == "in":
            operator = "in"
            self.index += 1
        elif token[0] == "ident" and token[1].lower() == "not":
            saved = self.index
            self.index += 1
            if self._accept_ident("in"):
                operator = "not in"
            else:
                self.index = saved
        if not operator:
            return left
        right = self._value()
        return _marker_compare(left, operator, right)


def _marker_applies(marker: str) -> bool:
    """Evaluate a PEP 508 environment marker for this interpreter.

    Supports boolean ``and``/``or``/``not``, parentheses, the comparison
    operators (including ``~=`` and ``in``) and the standard platform, Python
    and implementation variables.  An unsupported expression stays installable
    instead of silently dropping a dependency.
    """
    expression = str(marker or "").strip()
    if not expression:
        return True
    try:
        return _MarkerParser(expression, _marker_environment()).parse()
    except (_UnknownMarker, ValueError, TypeError, RecursionError):
        return True


def _packages(path: Path) -> tuple[list[dict], str]:
    """Parse one requirements file into distributions, or ``( [], error )``."""
    if not path.is_file():
        return [], f"{path.name} is missing from the Mariana repository"
    packages, seen = [], set()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = raw.split("#", 1)[0].strip()
        if not text or text.startswith("-"):
            continue
        _, separator, marker = text.partition(";")
        if separator and not _marker_applies(marker):
            continue
        match = _NAME.match(text)
        if not match:
            continue
        name = match.group(1)
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        packages.append({"name": name, "spec": text, "installed": None})
    return packages, ""


class DependencyManager:
    """Requirement detection and one-at-a-time pip installation."""

    def __init__(self, root: Path, registry, settings: Callable[[], dict],
                 requirements_root: Path | None = None, browser_ready=None,
                 state_path: Path | None = None):
        self.root = Path(root).resolve()
        self.registry = registry
        self.settings = settings
        self.requirements_root = Path(requirements_root or REQUIREMENTS_ROOT).resolve()
        self.state_path = Path(state_path) if state_path is not None else None
        self._lock = threading.RLock()
        self._cache: tuple[float, dict] | None = None
        self._browser_ready = browser_ready or browser_runtime_ready
        self._memory_state: dict = {}

    # -- environment and failure memory -----------------------------------
    def _environment(self) -> dict:
        """Facts that decide whether pip can safely install into this Python."""
        in_venv = sys.prefix != sys.base_prefix
        externally_managed = False
        if not in_venv:
            try:
                stdlib = sysconfig.get_path("stdlib")
                externally_managed = bool(
                    stdlib and (Path(stdlib) / "EXTERNALLY-MANAGED").is_file())
            except Exception:  # noqa: BLE001 - an odd stdlib layout is not fatal
                externally_managed = False
        pip = self._pip_available()
        hint = ""
        if externally_managed:
            hint = (
                f"{sys.executable} is managed by the operating system, so pip refuses "
                "to modify it. Run `python mariana.py setup` once to create the project "
                ".venv, then start Studio with `python mariana.py studio` (it selects "
                ".venv automatically), or create one: python3 -m venv .venv && "
                ".venv/bin/python -m pip install -r requirements.txt")
        elif not pip:
            hint = (
                f"pip is not available in {sys.executable}. Install pip or start Studio "
                "with the project virtual environment (run `python mariana.py setup`).")
        return {
            "python": sys.executable,
            "version": platform.python_version(),
            "in_venv": in_venv,
            "externally_managed": externally_managed,
            "pip": pip,
            "can_install": bool(pip and not externally_managed),
            "hint": hint,
        }

    def _signature(self) -> str:
        return "|".join((sys.executable, platform.python_version(),
                         platform.system(), platform.machine()))

    def _load_state(self) -> dict:
        if self.state_path is not None:
            value = read_json(self.state_path, default={})
            return copy.deepcopy(value) if isinstance(value, dict) else {}
        with self._lock:
            return copy.deepcopy(self._memory_state)

    def _save_state(self, state: dict) -> None:
        if self.state_path is not None:
            try:
                write_json(self.state_path, state)
            except OSError:
                pass
            return
        with self._lock:
            self._memory_state = copy.deepcopy(state)

    def _blocked_packages(self) -> dict[str, str]:
        state = self._load_state()
        blocked = state.get("blocked") if isinstance(state.get("blocked"), dict) else {}
        entry = blocked.get(self._signature())
        packages = entry.get("packages") if isinstance(entry, dict) else {}
        if not isinstance(packages, dict):
            return {}
        result = {}
        for name, info in packages.items():
            reason = info.get("reason") if isinstance(info, dict) else str(info or "")
            result[str(name)] = str(reason or "not available for this platform")[:300]
        return result

    def _record_blocked(self, mapping: dict[str, str], group: str = "") -> None:
        if not mapping:
            return
        state = self._load_state()
        if state.get("version") != _STATE_VERSION:
            state = {"version": _STATE_VERSION, "blocked": {}}
        blocked = state.get("blocked") if isinstance(state.get("blocked"), dict) else {}
        signature = self._signature()
        entry = blocked.get(signature) if isinstance(blocked.get(signature), dict) else {}
        packages = dict(entry.get("packages") or {}) if isinstance(entry.get("packages"), dict) else {}
        now = time.time()
        for name, reason in mapping.items():
            packages[name] = {"reason": str(reason)[:300], "at": now, "group": str(group)}
        if len(packages) > _MAX_BLOCKED_PACKAGES:
            ordered = sorted(packages.items(),
                             key=lambda item: float((item[1] or {}).get("at") or 0),
                             reverse=True)[:_MAX_BLOCKED_PACKAGES]
            packages = dict(ordered)
        blocked[signature] = {"updated": now, "packages": packages}
        if len(blocked) > _MAX_SIGNATURES:
            newest = sorted(blocked.items(),
                            key=lambda item: float((item[1] or {}).get("updated") or 0),
                            reverse=True)[:_MAX_SIGNATURES]
            blocked = dict(newest)
        state["blocked"] = blocked
        self._save_state(state)
        with self._lock:
            self._cache = None

    def _clear_blocked(self, names=(), group: str = "") -> None:
        wanted = {str(name) for name in names if str(name)}
        if not wanted and not group:
            return
        state = self._load_state()
        blocked = state.get("blocked") if isinstance(state.get("blocked"), dict) else {}
        signature = self._signature()
        entry = blocked.get(signature) if isinstance(blocked.get(signature), dict) else None
        if entry is None:
            return
        packages = dict(entry.get("packages") or {}) if isinstance(entry.get("packages"), dict) else {}
        removed = [
            name for name, info in packages.items()
            if name in wanted or (group and isinstance(info, dict)
                                  and str(info.get("group") or "") == group)
        ]
        if not removed:
            return
        for name in removed:
            packages.pop(name, None)
        entry["packages"] = packages
        blocked[signature] = entry
        state["blocked"] = blocked
        self._save_state(state)
        with self._lock:
            self._cache = None

    # -- detection --------------------------------------------------------
    def _installed(self, distribution: str) -> str | None:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            return None
        except Exception:  # noqa: BLE001 - one broken package must not hide the rest
            return None

    def _pip_available(self) -> bool:
        """Whether the interpreter can import pip (a broken spec counts as no pip)."""
        try:
            return importlib.util.find_spec("pip") is not None
        except (ImportError, ValueError):
            return False

    def _detect(self) -> dict:
        blocked = self._blocked_packages()
        groups, missing, missing_packages, errors = [], [], [], []
        for group in GROUPS:
            packages, error = _packages(self.requirements_root / group.file)
            absent, skipped = [], []
            runtime = None
            runtime_ready = True
            if group.browser and not error:
                runtime_ready = bool(self._browser_ready())
                runtime = {
                    "ready": runtime_ready,
                    "label": "Chromium build",
                    "reason": "" if runtime_ready else (
                        "No system Chrome/Chromium or matching Playwright browser "
                        "was found; the installer downloads one."),
                }
            if error:
                errors.append(group.id)
            else:
                for package in packages:
                    package["installed"] = self._installed(package["name"])
                    if not package["installed"]:
                        reason = blocked.get(package["name"])
                        if reason:
                            package["unavailable"] = reason
                            skipped.append({"name": package["name"], "reason": reason})
                        else:
                            absent.append(package["name"])
                missing_packages.extend(absent)
                if absent or (runtime is not None and not runtime_ready):
                    missing.append(group.id)
            groups.append({
                "id": group.id, "title": group.title, "description": group.description,
                "file": group.file, "required": group.required,
                "packages": packages, "missing": absent, "skipped": skipped,
                "error": error,
                "blocked": bool(skipped and not absent and not error
                                and not (runtime is not None and not runtime_ready)),
                "runtime": runtime,
                "runtime_missing": bool(runtime is not None and not runtime_ready),
            })
        return {"groups": groups, "missing": missing, "errors": errors,
                "missing_packages": list(dict.fromkeys(missing_packages)),
                "blocked": [group["id"] for group in groups if group["blocked"]],
                "blocked_packages": blocked,
                "installed": (not missing and not errors
                              and not any(group["skipped"] for group in groups))}

    def _detected(self) -> dict:
        now = time.monotonic()
        with self._lock:
            if self._cache and now - self._cache[0] < _CACHE_SECONDS:
                return self._cache[1]
            value = self._detect()
            self._cache = (now, value)
            return value

    def invalidate(self) -> None:
        """Forget detected versions after pip changes the environment."""
        importlib.invalidate_caches()
        with self._lock:
            self._cache = None

    # -- installation -----------------------------------------------------
    def _auto_install(self) -> bool:
        override = os.environ.get("MARIANA_STUDIO_AUTO_INSTALL")
        if override is not None:
            return override.strip().lower() not in {"0", "false", "no", "off"}
        try:
            return bool(self.settings().get("auto_install_dependencies", True))
        except Exception:  # noqa: BLE001 - a settings failure must not block the popup
            return True

    def _select(self, groups: list[str] | None) -> list[RequirementGroup]:
        if groups is None:
            return [_BY_ID[group_id] for group_id in self._detected()["missing"]]
        if not isinstance(groups, list):
            raise BadRequestError("groups must be a list of requirement group ids")
        if not groups:
            raise BadRequestError("Select at least one requirement group to install")
        selected = []
        for raw in groups:
            if not isinstance(raw, str) or raw not in _BY_ID:
                raise BadRequestError(f"Unknown requirement group: {raw}")
            if raw not in [group.id for group in selected]:
                selected.append(_BY_ID[raw])
        return selected

    def _failure_detail(self, job) -> str:
        logs = [line.strip() for line in job.snapshot(logs=True).get("logs", []) if line.strip()]
        for line in reversed(logs):
            lowered = line.lower()
            if "error" in lowered or "no matching distribution" in lowered or "could not find" in lowered:
                return line
        return logs[-1] if logs else "See the job log for details."

    @staticmethod
    def _job_log_text(job) -> str:
        return "\n".join(str(line) for line in job.snapshot(logs=True).get("logs", []))

    def _incompatible_packages(self, log_text: str, group: RequirementGroup) -> list[str]:
        """Package names pip proved have no distribution for this platform."""
        declared = {item["name"].lower(): item["name"]
                    for item in _packages(self.requirements_root / group.file)[0]}
        found: list[str] = []
        for pattern in _NO_MATCH_PATTERNS:
            for name in re.findall(pattern, log_text, re.IGNORECASE):
                key = str(name).split("[", 1)[0].strip().lower()
                if not key or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", key):
                    continue
                found.append(declared.get(key, str(name).strip()))
        return list(dict.fromkeys(found))

    def _install(self, job, groups: list[RequirementGroup]) -> dict:
        total = len(groups)
        job.update(stage="Preparing pip", current=0, total=total, unit="group")
        try:
            for index, group in enumerate(groups):
                job.check_cancelled()
                job.update(stage=f"Installing {group.title}", current=index, total=total,
                           unit="group", group=group.id)
                command = [
                    sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--no-input", "-r", str(self.requirements_root / group.file),
                ]
                code = self.registry.run_process(
                    job, command, cwd=self.root, env={"PIP_DISABLE_PIP_VERSION_CHECK": "1"},
                )
                job.check_cancelled()
                if code != 0:
                    detail = self._failure_detail(job)
                    log_text = self._job_log_text(job)
                    lowered = f"{detail} {log_text}".lower()
                    if any(marker in lowered for marker in _EXTERNALLY_MANAGED):
                        raise RuntimeError(
                            f"pip refused to install into {sys.executable} because it is "
                            "externally managed. Start Studio with the project virtual "
                            "environment (`python mariana.py studio` now selects .venv "
                            "automatically), or run `python mariana.py setup` again."
                        )
                    incompatible = self._incompatible_packages(log_text, group)
                    if incompatible:
                        reason = (f"no compatible wheel or local build for "
                                  f"{platform.system()} {platform.machine()} / "
                                  f"Python {platform.python_version()}")
                        self._record_blocked({name: reason for name in incompatible},
                                             group=group.id)
                        raise RuntimeError(
                            f"pip could not install {group.title} with {sys.executable}. "
                            f"{detail} Recorded as unavailable for this platform ({reason}) "
                            "so Studio will not retry it automatically: "
                            + ", ".join(incompatible))
                    raise RuntimeError(
                        f"pip could not install {group.title} with {sys.executable}. {detail}"
                    )
                group_packages = [item["name"] for item in
                                  _packages(self.requirements_root / group.file)[0]]
                self._clear_blocked(group_packages, group=group.id)
                if group.browser:
                    self._install_browser(job)
                job.update(current=index + 1)
            job.update(stage="Refreshing feature detection")
            return {"groups": [group.id for group in groups]}
        finally:
            self.invalidate()

    def _install_browser(self, job) -> None:
        """Download Playwright's matching Chromium unless a system browser exists."""
        if self._browser_ready():
            job.log("A system Chrome/Chromium or matching Playwright browser is available; "
                    "skipping the browser download.")
            return
        job.check_cancelled()
        job.update(stage="Downloading Chromium", group="browser")
        command = [sys.executable, "-m", "playwright", "install", "chromium"]
        code = self.registry.run_process(job, command, cwd=self.root)
        job.check_cancelled()
        if code != 0:
            detail = self._failure_detail(job)
            raise RuntimeError(
                "Playwright installed, but the Chromium download failed. Run "
                "`python -m playwright install chromium` manually, or install "
                f"Chrome/Chromium. {detail}"
            )
        job.log("Chromium is ready for the IDE browser panel.")

    def install(self, groups: list[str] | None = None) -> dict:
        """Start one pip job for the selected groups (default: every missing group)."""
        with self._lock:
            active = self.registry.active("dependency")
            if active:
                return {"job": active[0], "started": False}
            selected = self._select(groups)
            if not selected:
                if groups is None and self._detected()["errors"]:
                    raise BadRequestError("Some requirement files are missing; restore them before installing")
                return {"job": None, "started": False, "installed": True}
            environment = self._environment()
            if not environment["pip"]:
                raise UnavailableError("pip is not available in this Python environment; install pip first")
            if environment["externally_managed"]:
                raise UnavailableError(environment["hint"])
            for group in selected:
                if not (self.requirements_root / group.file).is_file():
                    raise BadRequestError(f"{group.file} is missing from the Mariana repository")
            # An explicit retry clears remembered platform failures for the
            # selected groups so the user can attempt once more if they fixed
            # the environment; automatic startup checks never get here for a
            # blocked package because it is no longer in `missing`.
            for group in selected:
                self._clear_blocked(
                    (item["name"] for item in
                     _packages(self.requirements_root / group.file)[0]),
                    group=group.id)
            job = self.registry.create(
                "dependency", "Install Python dependencies",
                meta={"groups": [group.id for group in selected],
                      "files": [group.file for group in selected]},
            )
            self.registry.start(job, lambda current: self._install(current, selected))
            return {"job": job.snapshot(), "started": True}

    # -- startup ----------------------------------------------------------
    def startup_check(self) -> dict:
        """Detect missing groups on Studio start and start one install when safe.

        Never raises and never retries a group this platform already rejected;
        returns a small summary that the server can log and tests can assert.
        """
        try:
            status = self.status()
            missing = list(status["missing"])
            result = {
                "checked": True, "started": False, "missing": missing,
                "auto_install": status["auto_install"],
                "can_install": status["environment"]["can_install"],
                "environment": status["environment"],
                "blocked_packages": status["blocked_packages"],
                "job": status.get("job"),
            }
            if not missing:
                result["reason"] = (
                    "every optional requirement group is ready" if status["installed"]
                    else "no installable requirement groups remain")
                return result
            if not status["auto_install"]:
                result["reason"] = "automatic installation is disabled"
                return result
            if not status["environment"]["pip"]:
                result["reason"] = "pip is not available in this Python environment"
                return result
            if status["environment"]["externally_managed"]:
                result["reason"] = status["environment"]["hint"]
                return result
            active = self.registry.active("dependency")
            if active:
                result["job"] = active[0]
                result["reason"] = "a dependency installation job is already running"
                return result
            started = self.install(missing)
            result["started"] = bool(started.get("started"))
            result["job"] = started.get("job")
            result["reason"] = ("installing missing groups in the background"
                                if result["started"] else "installation did not start")
            return result
        except Exception as failure:  # noqa: BLE001 - startup must never crash Studio
            return {"checked": False, "started": False,
                    "reason": "dependency check failed", "error": str(failure)[:300]}

    # -- views ------------------------------------------------------------
    def status(self) -> dict:
        """Detected groups, missing packages, the auto-install preference and the latest job."""
        detected = self._detected()
        environment = self._environment()
        jobs = [job for job in self.registry.list() if job.get("kind") == "dependency"]
        latest = max(jobs, key=lambda item: item.get("created") or 0, default=None)
        return {
            **detected,
            "python": sys.executable,
            "auto_install": self._auto_install(),
            "pip": environment["pip"],
            "can_install": environment["can_install"],
            "environment": environment,
            "busy": bool(self.registry.active("dependency")),
            "job": latest,
        }
