"""Persistent interactive shell sessions for IDE and Chat agents.

One-shot ``shell.exec`` cannot keep a dev server, REPL, SSH prompt or interactive
CLI alive between turns: the process is killed at the tool timeout.  This
service owns bounded PTY-less interactive sessions (stdin/stdout pipes, process
group kill, ring-buffer output, absolute cursors).  Each session belongs to an
owner (workspace/session) and is confined to that owner's workspace root; idle
sessions are reaped, output and input are capped, and every worker thread is a
named daemon stopped by :meth:`close`.
"""

from __future__ import annotations

import os
import platform
import re
import signal
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from ..agents.envguard import sanitize_environment
from .errors import BadRequestError, ConflictError, NotFoundError, UnavailableError

MAX_SESSIONS = 32
MAX_PER_OWNER = 8
MAX_FINISHED = 32
MAX_BUFFER_CHARS = 400_000
MAX_READ_CHARS = 100_000
DEFAULT_READ_CHARS = 20_000
MAX_INPUT_CHARS = 20_000
MAX_IDLE_SECONDS = 1_800.0
MAX_LIFETIME_SECONDS = 7_200.0
OWNER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,159}\Z")
SESSION_ID = re.compile(r"sh-[a-f0-9]{8,24}\Z")


def _within(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


class _ShellSession:
    def __init__(self, identifier: str, owner: str, workspace: Path,
                 process: subprocess.Popen, shell: str, label: str = ""):
        self.id = identifier
        self.owner = owner
        self.workspace = workspace
        self.process = process
        self.shell = shell
        self.label = label
        self.created = time.time()
        self.last_used = self.created
        self.closed = False
        self.exit_code: int | None = None
        self.pgid = process.pid if os.name == "posix" else None
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._buffer = ""
        self._base = 0
        self._total = 0
        self._dropped = 0
        self._reader = threading.Thread(
            target=self._read_loop, name=f"shell-{identifier}", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        stream = self.process.stdout
        try:
            if stream is not None:
                while True:
                    try:
                        chunk = os.read(stream.fileno(), 4096)
                    except (OSError, ValueError):
                        break
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", errors="replace")
                    if not text:
                        continue
                    with self._condition:
                        self._buffer += text
                        self._total += len(text)
                        if len(self._buffer) > MAX_BUFFER_CHARS:
                            extra = len(self._buffer) - MAX_BUFFER_CHARS
                            self._buffer = self._buffer[extra:]
                            self._base += extra
                            self._dropped += extra
                        self._condition.notify_all()
        finally:
            try:
                code = self.process.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                code = None
            with self._condition:
                self.exit_code = code
                self.closed = True
                self._condition.notify_all()

    def running(self) -> bool:
        with self._condition:
            return not self.closed and self.process.poll() is None

    def write(self, text: str) -> None:
        # Keep blocking pipe writes off the state lock so read/summary/close can
        # still run when a child stops draining stdin.
        with self._write_lock:
            with self._condition:
                if self.closed or self.process.poll() is not None:
                    raise ConflictError(
                        "This shell session has ended; open a new one with shell.open")
                stream = self.process.stdin
                if stream is None:
                    raise ConflictError("This shell session has no input stream")
            try:
                stream.write(text.encode("utf-8", errors="replace"))
                stream.flush()
            except (BrokenPipeError, OSError, ValueError):
                raise ConflictError(
                    "The shell session closed while writing; open a new one with shell.open"
                ) from None
            with self._condition:
                self.last_used = time.time()

    def read(self, cursor: int | None = None, limit: int = DEFAULT_READ_CHARS,
             wait: float = 0.0) -> dict:
        size = max(1, min(MAX_READ_CHARS, int(limit or DEFAULT_READ_CHARS)))
        try:
            offset = int(cursor) if cursor not in (None, "") else self._base
        except (TypeError, ValueError, OverflowError):
            offset = self._base
        offset = max(self._base, offset)
        deadline = time.monotonic() + max(0.0, min(30.0, float(wait or 0.0)))
        with self._condition:
            self.last_used = time.time()
            while (offset >= self._base + len(self._buffer)
                   and not self.closed and time.monotonic() < deadline):
                self._condition.wait(min(0.2, max(0.01, deadline - time.monotonic())))
            end_available = self._base + len(self._buffer)
            start = max(self._base, min(offset, end_available))
            stop = min(end_available, start + size)
            text = self._buffer[start - self._base:stop - self._base]
            return {
                "session_id": self.id, "output": text,
                "cursor": start, "next_cursor": stop,
                "dropped_chars": self._dropped,
                "total_chars": self._total,
                "truncated": stop < end_available,
                "running": not self.closed and self.process.poll() is None,
                "closed": self.closed, "exit_code": self.exit_code,
                "elapsed": round(time.time() - self.created, 2),
            }

    def summary(self) -> dict:
        with self._condition:
            return {
                "session_id": self.id, "owner": self.owner, "label": self.label,
                "shell": Path(self.shell).name, "cwd": str(self.workspace),
                "running": not self.closed and self.process.poll() is None,
                "pid": self.process.pid, "closed": self.closed,
                "exit_code": self.exit_code,
                "created": self.created, "last_used": self.last_used,
                "buffered_chars": len(self._buffer),
                "total_chars": self._total,
            }

    def close(self, timeout: float = 2.0) -> dict:
        with self._condition:
            self.last_used = time.time()
        try:
            if self.process.stdin is not None:
                self.process.stdin.close()
        except OSError:
            pass
        self._signal()
        try:
            self.process.wait(timeout=max(0.1, min(5.0, float(timeout or 2.0))))
        except subprocess.TimeoutExpired:
            self._kill()
        # Signal the process group even when the leader already exited: a
        # background child in the group would otherwise stay orphaned.
        self._signal()
        with self._condition:
            self.closed = True
            if self.exit_code is None:
                self.exit_code = self.process.poll()
            self._condition.notify_all()
        return self.summary()

    def _signal(self) -> None:
        try:
            if os.name == "posix" and self.pgid:
                os.killpg(self.pgid, signal.SIGTERM)
            else:
                self.process.terminate()
        except OSError:
            if self.process.poll() is None:
                try:
                    self.process.terminate()
                except OSError:
                    pass

    def _kill(self) -> None:
        try:
            if os.name == "posix" and self.pgid:
                os.killpg(self.pgid, signal.SIGKILL)
            else:
                self.process.kill()
        except OSError:
            if self.process.poll() is None:
                try:
                    self.process.kill()
                except OSError:
                    pass


class ShellSessionService:
    """Create, drive, read and reap persistent agent shell sessions."""

    def __init__(self, root: Path, settings=None):
        self.root = Path(root).resolve()
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _ShellSession] = OrderedDict()
        self._closed = False

    def _shell_path(self) -> str:
        try:
            configured = str(self._settings().get("workbench", {}).get("terminal_shell") or "")
        except Exception:  # noqa: BLE001
            configured = ""
        if configured:
            candidate = Path(configured).expanduser()
            if candidate.is_file():
                return str(candidate)
        if platform.system() == "Windows":
            return os.environ.get("COMSPEC") or "cmd.exe"
        # A non-interactive fish process started on a pipe emits nothing for
        # piped commands; prefer a POSIX shell that executes stdin reliably.
        supported = {"sh", "bash", "dash", "zsh", "ksh", "mksh", "ash"}
        preferred = os.environ.get("SHELL") or ""
        if preferred and Path(preferred).name in supported and Path(preferred).is_file():
            return preferred
        for candidate in ("/bin/sh", "/bin/bash", "/bin/dash"):
            if Path(candidate).is_file():
                return candidate
        return "/bin/sh"

    def _environment(self, extra=None) -> dict[str, str]:
        try:
            sandbox = self._settings().get("sandbox") or {}
        except Exception:  # noqa: BLE001
            sandbox = {}
        allow = sandbox.get("env_allow") if isinstance(sandbox, dict) else None
        environment = sanitize_environment(os.environ, keep=allow or (),
                                           extra=extra if isinstance(extra, dict) else None)
        environment["PYTHONUNBUFFERED"] = "1"
        return environment

    def _validate_owner(self, owner) -> str:
        value = str(owner or "").strip()
        if not value or not OWNER.fullmatch(value):
            raise BadRequestError("A valid session owner is required for a shell session")
        return value

    def _cleanup_locked(self) -> None:
        now = time.time()
        stale = []
        for identifier, session in self._sessions.items():
            summary = session.summary()
            age = now - summary["created"]
            idle = now - summary["last_used"]
            if summary["running"] and (age > MAX_LIFETIME_SECONDS or idle > MAX_IDLE_SECONDS):
                stale.append(session)
            elif summary["closed"] and idle > 60.0:
                stale.append(session)
        for session in stale:
            try:
                session.close(timeout=0.5)
            except Exception:  # noqa: BLE001
                pass
            self._sessions.pop(session.id, None)
        closed = [item for item in self._sessions.values() if item.closed]
        while len(closed) > MAX_FINISHED:
            old = closed.pop(0)
            self._sessions.pop(old.id, None)

    def open(self, owner: str, *, workspace: Path, command: str = "", label: str = "",
             cwd: str | None = None, extra_env=None, shell: str | None = None) -> dict:
        """Start one interactive shell in ``workspace`` and return its summary."""
        owner = self._validate_owner(owner)
        root = Path(workspace).resolve()
        target = root
        if cwd:
            candidate = (root / str(cwd)).resolve()
            if not _within(root, candidate):
                raise BadRequestError("Shell cwd must stay inside the workspace")
            target = candidate
        if not target.is_dir():
            raise BadRequestError("Shell cwd does not exist")
        executable = str(shell or self._shell_path())
        try:
            resolved = str(Path(executable).expanduser())
            if not Path(resolved).exists():
                resolved = executable
        except OSError:
            resolved = executable
        if not resolved:
            raise UnavailableError("No shell executable is available")
        with self._lock:
            if self._closed:
                raise ConflictError("Studio is shutting down")
            self._cleanup_locked()
            active = [item for item in self._sessions.values()
                      if not item.closed and item.owner == owner]
            if len(active) >= MAX_PER_OWNER:
                raise ConflictError(
                    f"At most {MAX_PER_OWNER} live shell sessions are allowed per session; "
                    "close one with shell.close first")
            if len([item for item in self._sessions.values() if not item.closed]) >= MAX_SESSIONS:
                raise ConflictError(
                    "Too many live shell sessions across Studio; close one with shell.close")
        environment = self._environment(extra_env)
        try:
            process = subprocess.Popen(
                [resolved], cwd=str(target), env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=0, start_new_session=(os.name == "posix"),
            )
        except OSError as error:
            raise UnavailableError(f"Could not start shell {resolved!r}: {error}") from None
        identifier = f"sh-{uuid.uuid4().hex[:12]}"
        session = _ShellSession(identifier, owner, target, process, resolved,
                                str(label or "")[:120])
        with self._lock:
            self._sessions[identifier] = session
        if command:
            session.write(str(command)[:MAX_INPUT_CHARS] + "\n")
        return session.summary()

    def _session(self, owner: str | None, session_id: str) -> _ShellSession:
        identifier = str(session_id or "").strip()
        if not SESSION_ID.fullmatch(identifier):
            raise BadRequestError("A valid shell session_id is required")
        with self._lock:
            session = self._sessions.get(identifier)
            if session is None:
                raise NotFoundError(
                    "That shell session does not exist; open one with shell.open")
            if owner is not None and session.owner != owner:
                raise NotFoundError("That shell session belongs to another workspace or chat")
            session.last_used = time.time()
            return session

    def send(self, owner: str, session_id: str, text: str, *, enter: bool | None = None,
             keys: list[str] | None = None) -> dict:
        session = self._session(owner, session_id)
        value = str(text if text is not None else "")
        if len(value) > MAX_INPUT_CHARS:
            raise BadRequestError(f"Shell input is limited to {MAX_INPUT_CHARS} characters")
        if enter is None:
            # Text is a command line by default; control keys are literal unless
            # the caller explicitly asks to press Enter too.
            press_enter = not keys
        else:
            press_enter = bool(enter)
        if not value and not press_enter and not keys:
            raise BadRequestError("Give shell.send text, enter or keys to send")
        if keys:
            if len(keys) > 64:
                raise BadRequestError("At most 64 special keys can be sent at once")
            allowed = {"ctrl-c", "ctrl-d", "ctrl-z", "up", "down", "left", "right",
                       "enter", "tab", "escape", "backspace"}
            cleaned = [str(key).lower() for key in keys if str(key).lower() in allowed]
            mapping = {"ctrl-c": "\x03", "ctrl-d": "\x04", "ctrl-z": "\x1a",
                       "enter": "\n", "tab": "\t", "escape": "\x1b", "backspace": "\x7f",
                       "up": "\x1b[A", "down": "\x1b[B", "right": "\x1b[C", "left": "\x1b[D"}
            payload = value + "".join(mapping[key] for key in cleaned)
            if press_enter and not payload.endswith("\n"):
                payload += "\n"
        else:
            payload = value + ("\n" if press_enter else "")
        if len(payload) > MAX_INPUT_CHARS:
            raise BadRequestError(f"Shell input is limited to {MAX_INPUT_CHARS} characters")
        session.write(payload)
        return {"sent": True, "chars": len(payload), "session": session.summary()}

    def read(self, owner: str, session_id: str, *, cursor=None, limit: int = DEFAULT_READ_CHARS,
             wait: float = 0.0) -> dict:
        session = self._session(owner, session_id)
        return session.read(cursor=cursor, limit=limit, wait=wait)

    def list(self, owner: str | None = None) -> dict:
        with self._lock:
            self._cleanup_locked()
            items = [session.summary() for session in self._sessions.values()
                     if owner is None or session.owner == owner]
        return {"sessions": items, "count": len(items)}

    def close_session(self, owner: str, session_id: str) -> dict:
        session = self._session(owner, session_id)
        result = session.close()
        with self._lock:
            self._cleanup_locked()
        return result

    def close_owner(self, owner: str) -> int:
        """Close every session owned by one workspace/chat/session."""
        value = str(owner or "").strip()
        with self._lock:
            sessions = [session for session in self._sessions.values()
                        if session.owner == value]
        for session in sessions:
            try:
                session.close(timeout=1.0)
            except Exception:  # noqa: BLE001 - cleanup is best effort
                pass
        with self._lock:
            for session in sessions:
                self._sessions.pop(session.id, None)
        return len(sessions)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            try:
                session.close(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass


__all__ = ["ShellSessionService"]
