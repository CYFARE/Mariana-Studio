"""Studio-wide terminal sessions.

Each session remembers a working directory and streams command output as
server-sent events.  Commands run only when OS access is enabled, exactly like
the IDE terminal and ``shell.exec``; a plain ``cd`` updates the session without
spawning a process.  Sessions are process-local and bounded.
"""

from __future__ import annotations

import locale
import os
import platform
import shlex
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

from .errors import BadRequestError, ConflictError, NotFoundError, UnavailableError

MAX_SESSIONS = 8
MAX_COMMAND = 4_000
MAX_OUTPUT_CHARS = 400_000
HISTORY = 25


def shell_enabled() -> bool:
    """Whether this process may start commands."""
    if os.environ.get("MARIANA_AGENT_ALLOW_SHELL") == "1" \
            or os.environ.get("MARIANA_AGENT_ALLOW_OS") == "1":
        return True
    return False


def default_shell() -> str:
    if platform.system() == "Windows":
        return os.environ.get("COMSPEC") or "cmd.exe"
    return os.environ.get("SHELL") or "/bin/sh"


def _terminate(process: subprocess.Popen | None) -> None:
    """Ask a command's whole process group to stop, then fall back to the child."""
    if process is None or process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            return
        except OSError:
            pass
    try:
        process.terminate()
    except OSError:
        pass


class TerminalSession:
    """One named terminal: a cwd, a bounded history and at most one command."""

    def __init__(self, session_id: str, title: str, cwd: Path, shell: str,
                 closable: bool = True):
        self.id = session_id
        self.title = title
        self.cwd = cwd
        self.shell = shell
        self.closable = closable
        self.created = time.time()
        self.history: list[str] = []
        self.output: list[str] = []
        self.output_chars = 0
        self.process: subprocess.Popen | None = None
        self.cancelled = threading.Event()
        self.lock = threading.Lock()

    def append(self, text: str) -> None:
        self.output.append(text)
        self.output_chars += len(text)
        while self.output_chars > MAX_OUTPUT_CHARS and len(self.output) > 1:
            self.output_chars -= len(self.output.pop(0))

    def status(self) -> dict:
        with self.lock:
            running = self.process is not None and self.process.poll() is None
            return {
                "id": self.id, "title": self.title, "cwd": str(self.cwd),
                "shell": self.shell, "running": running, "closable": self.closable,
                "created_at": self.created,
                "history": list(self.history),
                "output": "".join(self.output)[-40_000:],
            }


class TerminalService:
    """Create, list, run and close the workbench terminals."""

    def __init__(self, root: Path, settings=None):
        self.root = Path(root).resolve()
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._lock = threading.RLock()
        self._sessions: dict[str, TerminalSession] = {}
        self._closed = False

    # -- policy -----------------------------------------------------------
    def enabled(self) -> bool:
        if shell_enabled():
            return True
        try:
            return bool(self._settings().get("allow_os_access"))
        except Exception:  # noqa: BLE001 - a settings failure keeps the safe default
            return False

    def shell(self) -> str:
        try:
            configured = str(self._settings().get("workbench", {}).get("terminal_shell") or "")
        except Exception:  # noqa: BLE001
            configured = ""
        return configured.strip() or default_shell()

    def _cwd(self, value) -> Path:
        path = Path(value or self.root).expanduser().resolve()
        if not path.is_dir():
            raise BadRequestError(f"Terminal folder does not exist: {path}")
        try:
            path.relative_to(self.root)
        except ValueError:
            raise BadRequestError(
                "Terminal folders must stay inside the Studio project folder") from None
        return path

    # -- sessions ---------------------------------------------------------
    def list(self) -> list[dict]:
        with self._lock:
            return [session.status() for session in self._sessions.values()]

    def create(self, cwd=None, title: str = "") -> dict:
        if not self.enabled():
            raise UnavailableError(
                "The terminal needs OS access. Enable Allow OS access in Settings → Workbench, "
                "then try again.")
        folder = self._cwd(cwd)
        with self._lock:
            if len(self._sessions) >= MAX_SESSIONS:
                raise BadRequestError(
                    f"At most {MAX_SESSIONS} terminal sessions can be open; close one first")
            session_id = uuid.uuid4().hex[:12]
            session = TerminalSession(
                session_id, str(title or "").strip()[:80] or f"Terminal {len(self._sessions) + 1}",
                folder, self.shell())
            self._sessions[session_id] = session
            return session.status()

    def get(self, session_id: str) -> TerminalSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise NotFoundError(
                "That terminal session no longer exists; open a new terminal")
        return session

    def clear(self, session_id: str) -> dict:
        session = self.get(session_id)
        with session.lock:
            session.output.clear()
            session.output_chars = 0
        return session.status()

    def close_session(self, session_id: str) -> dict:
        session = self.get(session_id)
        session.cancelled.set()
        with session.lock:
            process = session.process
        if process is not None and process.poll() is None:
            _terminate(process)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except OSError:
                    pass
        with self._lock:
            self._sessions.pop(session_id, None)
        return {"closed": True, "id": session_id}

    def stop(self, session_id: str) -> dict:
        session = self.get(session_id)
        session.cancelled.set()
        with session.lock:
            process = session.process
        _terminate(process)
        return session.status()

    # -- running ----------------------------------------------------------
    def run(self, session_id: str, command: str, cancelled: threading.Event | None = None):
        """Yield ``start``/``output``/``done`` objects for one command."""
        if not self.enabled():
            raise UnavailableError(
                "The terminal needs OS access. Enable Allow OS access in Settings → Workbench.")
        session = self.get(session_id)
        text = str(command or "").strip()
        if not text:
            raise BadRequestError("Type a command to run")
        if len(text) > MAX_COMMAND:
            raise BadRequestError(f"Terminal commands are limited to {MAX_COMMAND:,} characters")
        with session.lock:
            if session.process is not None and session.process.poll() is None:
                raise ConflictError(
                    "A command is already running in this terminal; stop it or wait for it "
                    "to finish")
        changed = self._split_cd(text)
        if changed is not None:
            target = Path(changed).expanduser()
            if not target.is_absolute():
                target = (session.cwd / target).resolve()
            else:
                target = target.resolve()
            if not target.is_dir():
                raise BadRequestError(f"No such folder: {changed}")
            try:
                target.relative_to(self.root)
            except ValueError:
                raise BadRequestError(
                    "Terminal folders must stay inside the Studio project folder") from None
            session.cwd = target
            with session.lock:
                session.history.append(text)
                session.history = session.history[-HISTORY:]
                session.append(f"$ {text}\n")
            return iter([{"type": "start", "command": text, "cwd": str(target)},
                         {"type": "done", "ok": True, "returncode": 0, "cwd": str(target)}])

        session.cancelled = threading.Event()
        if cancelled is not None:
            def relay():
                while not cancelled.is_set():
                    if session.cancelled.wait(0.2):
                        return
                session.cancelled.set()
            threading.Thread(target=relay, name="terminal-cancel", daemon=True).start()

        def events():
            environment = dict(os.environ)
            environment.setdefault("PYTHONIOENCODING", "utf-8")
            encoding = locale.getpreferredencoding(False) or "utf-8"
            try:
                process = subprocess.Popen(
                    text, shell=True, executable=session.shell or None,
                    cwd=str(session.cwd), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment,
                    text=True, encoding=encoding, errors="replace", bufsize=1,
                    start_new_session=(platform.system() != "Windows"),
                )
            except OSError as error:
                yield {"type": "output", "text": f"{error}\n"}
                yield {"type": "done", "ok": False, "returncode": -1}
                return
            with session.lock:
                session.process = process
                session.history.append(text)
                session.history = session.history[-HISTORY:]
                session.append(f"$ {text}\n")
            yield {"type": "start", "command": text, "cwd": str(session.cwd),
                   "pid": getattr(process, "pid", None)}
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    if session.cancelled.is_set():
                        break
                    session.append(line)
                    yield {"type": "output", "text": line}
                if session.cancelled.is_set():
                    _terminate(process)
                try:
                    returncode = process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _terminate(process)
                    returncode = process.wait(timeout=3)
            finally:
                with session.lock:
                    session.process = None
            ok = returncode == 0 and not session.cancelled.is_set()
            if session.cancelled.is_set() and returncode != 0:
                yield {"type": "done", "ok": False, "returncode": returncode,
                       "cancelled": True, "cwd": str(session.cwd)}
            else:
                yield {"type": "done", "ok": ok, "returncode": returncode,
                       "cwd": str(session.cwd)}

        return events()

    @staticmethod
    def _split_cd(command: str) -> str | None:
        """A change-directory command, with nothing else to run."""
        try:
            parts = shlex.split(command, posix=platform.system() != "Windows")
        except ValueError:
            return None
        if len(parts) == 2 and parts[0] == "cd":
            return parts[1]
        if len(parts) == 1 and parts[0].startswith("cd "):
            return parts[0][3:].strip()
        return None

    # -- suggestion -------------------------------------------------------
    def suggest(self, gateway, prompt: str, cwd: str = "", context: str = "") -> dict:
        """Ask the configured model for one shell command, without running it."""
        request_text = str(prompt or "").strip()
        if not request_text:
            raise BadRequestError("Describe the command you want")
        system = (
            "You write one shell command for a developer's terminal. Reply with ONLY a JSON "
            'object {"command": "...", "explanation": "one sentence"}. Prefer portable '
            "commands, quote paths, do not use destructive flags, and never invent files. "
            "The user reviews the command before it runs."
        )
        user = (
            f"Platform: {platform.system()}\nWorking directory: {cwd or self.root}\n"
            f"Recent terminal output:\n{str(context or '')[-4000:]}\n\n"
            f"Task: {request_text}"
        )
        reply = gateway.chat({
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": 300,
        })
        raw = str((reply or {}).get("reply") or "").strip()
        command, explanation = raw, ""
        try:
            import json
            value = json.loads(raw)
            if isinstance(value, dict):
                command = str(value.get("command") or "").strip()
                explanation = str(value.get("explanation") or "").strip()
        except (ValueError, TypeError):
            pass
        return {"command": command[:MAX_COMMAND], "explanation": explanation[:1000]}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.cancelled.set()
            with session.lock:
                process = session.process
            _terminate(process)
