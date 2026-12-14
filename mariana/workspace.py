"""Shared local workspace paths and small JSON persistence helpers.

Everything user-created (agents, runs, chats, endpoints, settings, agent files)
lives in one visible directory so it is easy to inspect, back up, or delete.
The directory is inside the project root and ignored by git.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path

WORKSPACE_DIR = "agent-workspace"
_SUBDIRECTORIES = ("agents", "runs", "files")
_write_lock = threading.Lock()


def workspace_path(root: Path | str) -> Path:
    return Path(root).resolve() / WORKSPACE_DIR


def ensure_workspace(root: Path | str) -> Path:
    path = workspace_path(root)
    path.mkdir(parents=True, exist_ok=True)
    for name in _SUBDIRECTORIES:
        (path / name).mkdir(parents=True, exist_ok=True)
    return path


def settings_path(root: Path | str) -> Path:
    return ensure_workspace(root) / "settings.json"


def endpoints_path(root: Path | str) -> Path:
    return ensure_workspace(root) / "endpoints.json"


def provider_auth_path(root: Path | str) -> Path:
    """OAuth and device-login credentials for subscription model providers."""
    return ensure_workspace(root) / "provider-auth.json"


def skills_path(root: Path | str, create: bool = True) -> Path:
    """Installed agent skills, one folder per skill."""
    path = ensure_workspace(root) / "skills"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def chats_path(root: Path | str) -> Path:
    path = ensure_workspace(root) / "chats"
    path.mkdir(parents=True, exist_ok=True)
    return path


def files_path(root: Path | str) -> Path:
    """The agent file sandbox shared by AML flows and Chat workspaces."""
    path = ensure_workspace(root) / "files"
    path.mkdir(parents=True, exist_ok=True)
    return path


def chat_files_path(root: Path | str, chat_id: str, create: bool = True) -> Path:
    """One conversation's tool workspace, inside the agent file sandbox."""
    path = files_path(root) / "chats" / str(chat_id)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def jobs_path(root: Path | str) -> Path:
    path = ensure_workspace(root) / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path | str, default=None):
    """Return the parsed JSON file, or ``default`` if it is missing or corrupt."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError,
            RecursionError):
        return default


def write_json(path: Path | str, value, *, indent: int | None = 2,
               mode: int | None = None) -> None:
    """Write JSON atomically: a crash leaves either the old or the new file.

    ``mode`` gives the new file explicit permissions (for example ``0o600`` for
    documents that carry secrets).  It is applied to the temporary file before
    the replace, so the target never appears with broader access.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    payload = json.dumps(value, indent=indent, ensure_ascii=False, default=str)
    with _write_lock:
        try:
            if mode is None:
                temporary.write_text(payload, encoding="utf-8")
            else:
                descriptor = os.open(
                    temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode & 0o777)
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    handle.write(payload)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
