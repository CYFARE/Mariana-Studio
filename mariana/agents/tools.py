"""Granted abilities for agent flows.

Abilities are explicitly listed on the agent document.  This module enforces
the sandbox and the dry-run contract so a workflow can be tested before it is
allowed to touch files, the network, or the shell.
"""

from __future__ import annotations

import base64
import csv
import difflib
import hashlib
import http.client
import io
import ipaddress
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from . import coding
from . import transfer
from .coding import IGNORED_DIRS
from .toolcalls import clean_tool_text, clean_tool_value
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from collections import OrderedDict, deque
from pathlib import Path

from .aml import ABILITY_TYPES, evaluate_expression
from .hotcache import HOT_CACHE, read_cached, read_text_cached
from .permissions import CONFIRM, DENY, check_permission
from .. import browser_runtime
from ..workspace import ensure_workspace

PRIVATE_BLOCKLIST = {"169.254.169.254", "metadata.google.internal"}
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 Mariana-Agent/1.0"
)
MAX_HTTP_BYTES = 1_000_000
MAX_FILE_BYTES = 2_000_000
MAX_OUTPUT_CHARS = 64_000
MAX_PROCESS_CAPTURE_CHARS = 4_000_000
DEFAULT_TEXT_CHARS = 20_000
MAX_SEARCH_RESULTS = 500
# A real project is larger than the old 2,000-file ceiling (Shotcut is ~3.5k
# files).  Git grep handles big trees in milliseconds; the Python fallback is
# bounded by this count and the hot cache makes repeated scans cheap.
MAX_SEARCH_FILES = 50_000
MAX_SEARCH_FILE_BYTES = 2_000_000
MAX_TREE_ENTRIES = 20_000
MAX_LIST_ENTRIES = 1_000
MAX_READ_SCAN_BYTES = 64 * 1024 * 1024
MAX_READ_STREAM_BYTES = 8 * 1024 * 1024
READ_CHUNK_LINES = 200
READ_CHUNK_CHARS = 3_600
MAX_DIAGNOSTIC_FILES = 200
MAX_DIAGNOSTIC_ISSUES = 1000
# A file that did not change cannot produce different issues.  Keep a bounded
# content-addressed cache so the IDE's repeated checks are CPU-free on a hit.
DIAGNOSTIC_CACHE_ENTRIES = 256
# The checker is deliberately narrow: it must never claim a pass for a language
# it cannot parse. Keep this set and the IDE auto-verification in sync.
DIAGNOSTIC_SUFFIXES = frozenset({".py", ".pyw", ".json"})
MAX_VERIFY_COMMANDS = 5
MAX_VERIFY_OUTPUT = 4_000
MAX_VERIFY_FAILURES = 8
MAX_VERIFY_COMMAND_CHARS = 500
# A real test suite, install or data build can exceed two minutes.  The process
# is cancellable and its whole tree is stopped at the deadline, so a longer cap
# does not leave a stray child behind.  Exports showed models requesting 900 s
# and being silently cut to 120 s, then resorting to untracked background jobs.
MAX_PROJECT_COMMAND_SECONDS = 600.0
MAX_BROWSER_ACTIONS = 20
MAX_BROWSER_ACTION_CHARS = 40_000
MAX_BROWSER_LINKS = 50
MAX_BROWSER_FORM_FIELDS = 40
MAX_SCREENSHOT_BYTES = 12_000_000
MAX_VISION_IMAGE_BYTES = 8_000_000
MAX_VISION_ANSWER_CHARS = 20_000
SCREENSHOT_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
BROWSER_ACTIONS = frozenset({
    "wait", "wait_for", "click", "fill", "press", "select", "check", "uncheck",
    "hover", "scroll", "goto", "upload", "focus", "blur", "reload", "back",
    "forward",
})
BROWSER_DOM_ACTIONS = frozenset({
    "query", "text", "html", "attribute", "value", "bbox", "set_text", "set_html",
    "insert_html", "set_attribute", "remove_attribute", "fill", "select", "check",
    "uncheck", "click", "focus", "blur", "scroll_into_view", "remove", "wait_for",
})
BROWSER_CONTEXT_ACTIONS = frozenset({
    "info", "open", "switch", "close", "viewport", "headers", "offline", "media",
})
BROWSER_SESSION_ACTIONS = frozenset({
    "info", "cookies", "set_cookie", "remove_cookie", "clear_cookies", "storage",
    "set_storage", "remove_storage", "clear_storage", "save", "list", "restore",
    "delete", "clear",
})
_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "svg", "head", "template", "iframe"})
_BLOCK_TAGS = frozenset({
    "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header", "footer",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "hr", "nav", "main", "aside",
})


class ToolError(ValueError):
    pass


# Tools that change state.  They are never retried automatically: a timeout after
# a write may still have applied the change, and repeating it could duplicate it.
WRITE_ABILITY_TYPES = frozenset({
    "file.write", "file.edit", "file.delete", "shell.exec", "env.create", "env.run",
    "browser.act", "browser.screenshot", "browser.dom", "browser.eval",
    "browser.context", "browser.session", "code.verify", "download.fetch",
})
TOOL_ATTEMPTS = 2
_RETRYABLE_MARKERS = (
    "timed out", "timeout", "temporar", "try again", "rate limit", "too many requests",
    "connection reset", "connection refused", "connection aborted", "broken pipe",
    "network is unreachable", "name or service not known", "eof occurred",
    "service unavailable", "bad gateway", "gateway timeout", "429", "502", "503", "504",
)


def retryable_tool_failure(error) -> bool:
    """Whether a read-only tool failure is worth one automatic retry.

    Deterministic failures (missing path, sandbox denial, unknown tool, invalid
    input) are returned to the model immediately so it can correct the call.
    """
    text = str(error or "").lower()
    return bool(text) and any(marker in text for marker in _RETRYABLE_MARKERS)


def tool_failure_hint(tool_id: str, error) -> str:
    """A short next action the model can use instead of repeating a failed call."""
    text = str(error or "").lower()
    if not text:
        return ""
    if "built-in safety" in text:
        return ("The built-in safety rule blocked this call. Do not retry it; "
                "choose a safe alternative or ask the user to run it manually.")
    if "cannot ask for permission" in text:
        return ("This client cannot prompt for permission. Do not retry it; use an "
                "allowed tool or ask the user to enable it.")
    if "tool_permissions" in text or "permission policy" in text:
        return ("The tool permission policy blocked this call. Do not retry it; "
                "explain the limitation or ask the user to approve or widen the rule.")
    if "command timed out" in text or "timed out after" in text:
        return ("The command exceeded its time budget. Narrow the target or use "
                "file.search/git.inspect for a repository-wide lookup, then retry once.")
    if "not found" in text or "no such file" in text or "does not exist" in text:
        return "List the directory or project tree, then retry with an exact existing path."
    if "outside" in text or "denied" in text or "permission" in text or "read-only" in text:
        return "Choose a path or operation inside the granted workspace and scope."
    if "unknown" in text and "tool" in text:
        return "Use one of the available tool ids exactly as listed."
    if "needs" in text or "required" in text or "invalid" in text or "must be" in text:
        return "Provide the required input keys, then retry the call."
    if retryable_tool_failure(text):
        return "The endpoint did not answer reliably; retry once, or use another source."
    return "Change the input or approach instead of repeating the same call."


def nearest_tool_id(value: str, known) -> str:
    """The closest available tool id, for an actionable unknown-tool message."""
    import difflib

    wanted = clean_tool_text(value).strip().lower()
    candidates = [str(item) for item in known]
    if not wanted or not candidates:
        return ""
    by_key = {re.sub(r"[^a-z0-9]", "", item.lower()): item for item in candidates}
    key = re.sub(r"[^a-z0-9]", "", wanted)
    if key in by_key:
        return by_key[key]
    matches = difflib.get_close_matches(key, list(by_key), n=1, cutoff=0.62)
    return by_key[matches[0]] if matches else ""


def resolve_tool_id(value: str, known) -> str:
    """An exact tool id, or one that differs only in punctuation and case.

    Models sometimes spell ``file.search`` as ``file_search`` or ``fileSearch``.
    Correcting that is safe because the normalised keys are identical; anything
    less certain is left untouched so the model gets a suggestion instead of an
    unintended tool running.
    """
    wanted = clean_tool_text(value).strip()
    candidates = [str(item) for item in known]
    if wanted in candidates:
        return wanted
    key = re.sub(r"[^a-z0-9]", "", wanted.lower())
    if not key:
        return ""
    for candidate in candidates:
        if re.sub(r"[^a-z0-9]", "", candidate.lower()) == key:
            return candidate
    return ""


_PATH_ALIASES = frozenset({"path", "file", "filename", "filepath", "file_path", "target",
                           "location", "dir", "folder"})

# The argument spellings models commonly invent, mapped onto the keys the
# abilities actually read.  Keeping this table next to the executor means the
# IDE, the flow runtime and the swarm all accept the same calls.
_TOOL_ALIASES = {
    "http.fetch": {
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "method": {"method", "verb"},
        "headers": {"headers", "header"},
        "body": {"body", "payload", "data"},
        "extract": {"extract", "format", "as"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "news.headlines": {
        "url": {"url", "feed", "feed_url"},
        "query": {"query", "q", "topic", "search", "term", "keywords"},
        "source": {"source", "provider"},
        "region": {"region", "country", "locale"},
        "language": {"language", "lang"},
        "limit": {"limit", "count", "max", "max_results", "maxresults"},
        "date": {"date", "day", "published"},
        "include_summary": {"include_summary", "includesummary", "summary", "summaries"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "browser.fetch": {
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
    },
    "browser.act": {
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "actions": {"actions", "steps", "script", "interactions"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
        "screenshot_path": {"screenshot_path", "screenshotpath", "image_path", "save_to"},
        "full_page": {"full_page", "fullpage", "full"},
    },
    "browser.dom": {
        "action": {"action", "op", "operation"},
        "selector": {"selector", "target", "css", "element"},
        "value": {"value", "text", "content"},
        "attribute": {"attribute", "attr", "name"},
        "all": {"all", "all_matches", "every"},
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "html_position": {"html_position", "position", "where"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "browser.eval": {
        "expression": {"expression", "script", "code", "js", "javascript"},
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "browser.context": {
        "action": {"action", "op", "operation"},
        "index": {"index", "tab_index", "page_index", "tab"},
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "width": {"width", "viewport_width"},
        "height": {"height", "viewport_height"},
        "headers": {"headers", "header"},
        "offline": {"offline", "disconnected"},
        "color_scheme": {"color_scheme", "colours", "colors", "theme"},
        "reduced_motion": {"reduced_motion", "reducedmotion"},
    },
    "browser.session": {
        "action": {"action", "op", "operation"},
        "kind": {"kind", "storage", "storage_kind"},
        "key": {"key", "storage_key", "storagekey"},
        "value": {"value", "content", "text"},
        "name": {"name", "cookie", "cookie_name"},
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "domain": {"domain", "host"},
        "path": {"path", "cookie_path"},
        "same_site": {"same_site", "samesite"},
        "http_only": {"http_only", "httponly"},
        "secure": {"secure"},
        "expires": {"expires", "expiry", "expiration"},
        "snapshot": {"snapshot", "session", "label"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "browser.screenshot": {
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "path": _PATH_ALIASES,
        "screenshot_path": {"screenshot_path", "screenshotpath", "image_path", "save_to"},
        "actions": {"actions", "steps", "script", "interactions"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "full_page": {"full_page", "fullpage", "full"},
        "width": {"width", "viewport_width"},
        "height": {"height", "viewport_height"},
    },
    "vision.analyze": {
        "path": _PATH_ALIASES,
        "question": {"question", "prompt", "ask", "query", "instruction"},
        "endpoint": {"endpoint", "url", "api_url"},
        "model": {"model", "model_id", "name"},
        "api_key_env": {"api_key_env", "key_env", "token_env"},
        "max_tokens": {"max_tokens", "maxtokens", "budget"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "download.fetch": {
        "url": {"url", "uri", "link", "href", "endpoint", "address", "source"},
        "path": _PATH_ALIASES,
        "connections": {"connections", "parallel", "threads", "segments", "split"},
        "tool": {"tool", "accelerator", "engine", "downloader"},
        "expected_bytes": {"expected_bytes", "size", "bytes", "length"},
        "sha256": {"sha256", "checksum", "digest", "hash"},
        "resume": {"resume", "continue", "cont"},
        "overwrite": {"overwrite", "replace"},
        "headers": {"headers", "header"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "probe": {"probe", "probe_only", "check"},
    },
    "env.inspect": {
        "path": _PATH_ALIASES,
        "max_files": {"max_files", "maxfiles", "limit", "count"},
    },
    "env.create": {
        "kind": {"kind", "type", "runtime", "ecosystem"},
        "path": _PATH_ALIASES,
        "python": {"python", "interpreter", "executable"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "install": {"install", "dependencies", "deps"},
        "upgrade_pip": {"upgrade_pip", "upgradepip", "upgrade"},
    },
    "env.run": {
        "command": {"command", "cmd", "script", "line", "args"},
        "venv": {"venv", "environment", "env_path", "virtualenv"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "shell": {"shell", "use_shell", "useshell"},
    },
    "code.outline": {
        "path": _PATH_ALIASES,
        "max_symbols": {"max_symbols", "maxsymbols", "limit", "count", "max"},
    },
    "code.verify": {
        "commands": {"commands", "checks", "tests", "cmd", "command"},
        "path": _PATH_ALIASES,
        "venv": {"venv", "environment", "env_path"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "max_commands": {"max_commands", "maxcommands", "limit", "count", "max"},
        "fail_fast": {"fail_fast", "failfast", "stop_on_failure"},
    },
    "file.write": {
        "path": _PATH_ALIASES,
        "content": {"content", "text", "body", "data", "value", "contents", "file_content"},
        "expected_sha256": {"expected_sha256", "expectedsha256", "sha256", "hash",
                            "expected_hash"},
    },
    "file.edit": {
        "path": _PATH_ALIASES,
        "old": {"old", "oldstring", "old_string", "oldtext", "old_text", "find",
                "search", "before"},
        "new": {"new", "newstring", "new_string", "newtext", "new_text",
                "replace", "replacement", "after", "with"},
        "replace_all": {"replaceall", "replace_all", "all"},
        "expected_sha256": {"expected_sha256", "expectedsha256", "sha256", "hash",
                            "expected_hash"},
    },
    "image.inspect": {
        "path": _PATH_ALIASES,
        "ocr": {"ocr", "read_text", "text"},
    },
    "file.read": {
        "path": _PATH_ALIASES,
        "start_line": {"start", "startline", "start_line", "from", "firstline",
                       "first_line", "begin", "offset"},
        "end_line": {"end", "endline", "end_line", "to", "lastline", "last_line", "stop"},
        "limit": {"limit", "count", "lines", "num_lines"},
    },

    "file.delete": {"path": _PATH_ALIASES},
    "file.list": {
        "path": _PATH_ALIASES,
        "pattern": {"pattern", "glob", "include", "filter", "file_pattern"},
        "recursive": {"recursive", "recurse", "deep"},
        "max_entries": {"maxentries", "max_entries", "limit", "count", "max"},
    },
    "file.tree": {
        "path": _PATH_ALIASES,
        "max_entries": {"maxentries", "max_entries", "limit", "count", "max"},
        "depth": {"depth", "max_depth", "maxdepth", "levels"},
    },
    "file.search": {
        "query": {"query", "q", "search", "term", "needle", "text", "expression"},
        "include": {"include", "include_pattern", "includepattern", "glob", "pattern",
                    "filepattern", "file_pattern", "path_glob", "filter"},
        "max_results": {"maxresults", "maxresult", "max_results", "max", "limit", "count",
                        "take"},
    },
    "code.diagnostics": {"path": _PATH_ALIASES},
    "git.inspect": {
        "path": _PATH_ALIASES,
        "action": {"action", "command", "op", "mode", "subcommand"},
        "limit": {"limit", "count", "max", "number"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
    },
    "csv.read": {
        "path": _PATH_ALIASES,
        "delimiter": {"delimiter", "sep", "separator"},
        "header": {"header", "headers", "has_header"},
        "max_rows": {"maxrows", "max_rows", "limit", "rows"},
    },
    "sqlite.query": {
        "path": _PATH_ALIASES,
        "sql": {"sql", "query", "statement", "sql_query"},
        "params": {"params", "parameters", "bind", "values"},
        "max_rows": {"maxrows", "max_rows", "limit", "rows"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "shell.exec": {
        "command": {"command", "cmd", "shell", "script", "line"},
        "cwd": {"cwd", "working_directory", "workingdirectory", "workdir", "dir"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "math.eval": {"expression": {"expression", "expr", "formula", "math", "input"}},
    "memory": {
        "action": {"action", "op", "operation"},
        "key": {"key", "name", "id"},
        "value": {"value", "content", "text", "data"},
    },
    "skill.read": {
        "name": {"name", "id", "skill", "skill_id", "skillid"},
        "start": {"start", "offset", "from", "first_char"},
        "max_chars": {"max_chars", "maxchars", "limit", "chars", "length"},
    },
    "file.inspect": {
        "path": _PATH_ALIASES,
        "preview_chars": {"preview_chars", "previewchars", "max_chars", "chars"},
        "max_entries": {"max_entries", "maxentries", "limit", "count"},
        "ocr": {"ocr", "read_text"},
    },
    "go_to_definition": {
        "path": _PATH_ALIASES,
        "symbol": {"symbol", "name", "query", "identifier", "definition"},
    },
    "find_references": {
        "path": _PATH_ALIASES,
        "symbol": {"symbol", "name", "query", "identifier"},
        "max_results": {"maxresults", "max_results", "limit", "count", "max"},
    },
    "get_code_actions": {
        "path": _PATH_ALIASES,
        "line": {"line", "start_line", "lineno", "row"},
    },
    "apply_code_action": {
        "path": _PATH_ALIASES,
        "action": {"action", "id", "action_id", "actionid", "title", "kind"},
    },
    "agent.delegate": {
        "task": {"task", "message", "prompt", "goal", "instruction", "request"},
        "label": {"label", "name", "title"},
        "model": {"model", "model_id"},
        "session_id": {"session_id", "session", "thread", "conversation_id"},
    },
}

# The key a bare string argument means for each tool ({"tool": "file.read",
# "input": "src/main.py"} is a common model shortcut).
_TOOL_PRIMARY_ARGUMENT = {
    "http.fetch": "url", "news.headlines": "query", "browser.fetch": "url",
    "download.fetch": "url",
    "code.outline": "path", "code.verify": "commands",
    "browser.act": "url", "browser.screenshot": "url",
    "browser.dom": "selector", "browser.eval": "expression",
    "browser.context": "action", "browser.session": "action",
    "file.read": "path", "file.write": "path", "file.edit": "path",
    "file.delete": "path", "file.list": "path", "file.tree": "path",
    "file.search": "query", "code.diagnostics": "path", "git.inspect": "path",
    "csv.read": "path", "sqlite.query": "sql", "shell.exec": "command",
    "math.eval": "expression", "skill.read": "name", "file.inspect": "path",
    "image.inspect": "path", "vision.analyze": "path",
    "env.inspect": "path", "env.create": "path", "env.run": "command",
    "agent.swarm": "task", "ask_user": "question",
    "agent.delegate": "task",
    "go_to_definition": "symbol", "find_references": "symbol",
    "get_code_actions": "path", "apply_code_action": "path",
}

# Keys every call to the tool needs before it can do useful work.  Catching a
# missing one here produces a precise correction prompt instead of a failed
# execution that the model has to diagnose from an error string.
_REQUIRED_TOOL_INPUTS = {
    "http.fetch": ("url",), "browser.fetch": ("url",), "download.fetch": ("url",),
    "code.outline": ("path",), "code.verify": (),
    "browser.act": ("url",), "browser.screenshot": ("url",),
    "browser.dom": ("selector",), "browser.eval": ("expression",),
    "browser.context": ("action",), "browser.session": ("action",),
    "file.read": ("path",), "file.write": ("path", "content"),
    "file.edit": ("path", "old", "new"), "file.delete": ("path",),
    "file.search": ("query",), "sqlite.query": ("sql",),
    "shell.exec": ("command",), "math.eval": ("expression",),
    "csv.read": ("path",), "skill.read": ("name",), "file.inspect": ("path",),
    "image.inspect": ("path",), "vision.analyze": ("path", "question"),
    "env.run": ("command",),
    "ask_user": ("question",),
    "agent.delegate": ("task",),
    "go_to_definition": ("symbol",), "find_references": ("symbol",),
    "get_code_actions": ("path",), "apply_code_action": ("path", "action"),
}
# Empty is a meaningful value for these keys: an empty file is intentional, and
# an empty replacement deletes the matched block.  The key must still be present.
_EMPTY_ALLOWED_TOOL_INPUTS = frozenset({"content", "new", "question"})

_TOOL_INT_ARGUMENTS = frozenset({
    "start_line", "end_line", "limit", "max_results", "max_entries", "depth",
    "timeout", "max_chars", "max_rows", "max_agents", "max_steps", "max_seconds",
    "rounds", "max_tokens", "rows", "count", "max_files", "preview_chars",
    "width", "height", "ms", "max_symbols", "max_commands", "index", "expires",
})
_TOOL_FLAG_ARGUMENTS = frozenset({
    "regex", "case_sensitive", "recursive", "replace_all", "staged", "header",
    "include_summary", "write", "memory", "ipc", "translate", "allow_free_text",
    "ocr", "full_page", "include_links", "include_forms", "include_aria",
    "install", "upgrade_pip", "shell", "screenshot", "fail_fast",
    "all", "offline", "http_only", "secure",
})
_TOOL_LIST_ARGUMENTS = frozenset({"tasks", "agents", "tools", "writes", "headers", "params",
                                  "options", "actions", "commands"})
_STRIPPED_STRING_ARGUMENTS = frozenset({
    "path", "query", "include", "pattern", "command", "url", "sql", "expression",
    "name", "action", "question", "endpoint", "model", "api_key_env", "venv",
    "kind", "screenshot_path", "expected_sha256", "cwd",
})


def _lexical_path(value) -> str:
    """An absolute path without following symlinks, for PATH comparisons."""
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(value))))


def _requested_seconds(value) -> float | None:
    """The timeout a model asked for before capping, for an honest result."""
    if value in (None, ""):
        return None
    match = re.match(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
                     clean_tool_text(str(value)).strip())
    if not match:
        return None
    try:
        seconds = float(match.group(0))
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) else None


def _seconds_argument(value, default: float, maximum: float, label: str) -> float:
    """A finite timeout from a model-supplied value, or an actionable ToolError."""
    raw = default if value in (None, "") else value
    if isinstance(raw, str):
        text = clean_tool_text(raw).strip()
        # A leaked sentinel or a unit suffix must not turn a valid number into a
        # failed call: accept the leading numeric token (``30``, ``30s``).
        match = re.match(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text)
        if match:
            raw = match.group(0)
    try:
        seconds = float(raw)
    except (TypeError, ValueError) as error:
        raise ToolError(f"{label} must be a number of seconds") from error
    if not math.isfinite(seconds):
        raise ToolError(f"{label} must be a finite number of seconds")
    return max(1.0, min(maximum, seconds))


def _capture_stream(stream, captured: list,
                    limit: int = MAX_PROCESS_CAPTURE_CHARS,
                    on_chunk=None) -> None:
    """Drain a child pipe while retaining only its bounded tail.

    With ``on_chunk`` the stream is read line by line so a build or install can
    be shown while it runs.  Without it, large blocks are read at once for the
    cheapest possible capture.
    """
    kept: deque[str] = deque()
    received = 0
    kept_chars = 0
    try:
        while True:
            chunk = (stream.readline(65_536) if on_chunk is not None
                     else stream.read(65_536))
            if not chunk:
                break
            kept.append(chunk)
            received += len(chunk)
            kept_chars += len(chunk)
            while kept_chars > limit and kept:
                first = kept[0]
                excess = kept_chars - limit
                if len(first) <= excess:
                    kept.popleft()
                    kept_chars -= len(first)
                else:
                    kept[0] = first[excess:]
                    kept_chars -= excess
                    break
            if on_chunk is not None:
                try:
                    on_chunk(chunk)
                except Exception:  # noqa: BLE001 - a display callback must not stop capture
                    on_chunk = None
    except (OSError, ValueError):
        pass
    text = "".join(kept)
    if received > len(text):
        text = f"\n…[{received - len(text)} characters omitted]…\n" + text
    captured[:] = [text, received]


def _bounded_output(text: str, limit: int = MAX_OUTPUT_CHARS):
    """Keep both ends of long command output and say how much was dropped."""
    value = str(text or "")
    if len(value) <= limit:
        return value, False
    marker = f"\n…[{len(value) - limit} characters omitted]…\n"
    head = max(0, limit // 4)
    tail = max(0, limit - head - len(marker))
    return value[:head] + marker + (value[-tail:] if tail else ""), True


def normalise_tool_arguments(tool_id: str, arguments) -> dict:
    """Map the argument spellings models use onto the ability's real keys.

    A missing ``file_path`` or a camelCase ``startLine`` is a model habit, not a
    tool failure.  Normalising here also lets the read cache deduplicate calls
    that were semantically identical but spelled differently, and makes the IDE,
    the flow runtime and the swarm behave the same way.
    """
    if isinstance(arguments, str):
        text = clean_tool_text(arguments).strip()
        try:
            parsed = json.loads(text) if text[:1] in {"{", "["} else None
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            arguments = parsed
        elif isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
            arguments = parsed[0]
        else:
            primary = _TOOL_PRIMARY_ARGUMENT.get(tool_id)
            arguments = {primary: text} if primary else {"input": text}
    if not isinstance(arguments, dict):
        arguments = {"input": arguments}
    result = clean_tool_value(dict(arguments))
    key_lookup = {re.sub(r"[-_\s]", "", str(key)).lower(): key for key in result}
    for canonical, spellings in _TOOL_ALIASES.get(tool_id, {}).items():
        if canonical in result:
            continue
        for spelling in spellings:
            original = key_lookup.get(re.sub(r"[-_\s]", "", str(spelling)).lower())
            if original is not None and original in result:
                result[canonical] = result.pop(original)
                break
    primary = _TOOL_PRIMARY_ARGUMENT.get(tool_id)
    if primary and primary not in result:
        # Many models send a bare string as the only argument.
        for key in ("input", "file", "value"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                result[primary] = value
                result.pop(key, None)
                break
    for key in list(result):
        value = result[key]
        if isinstance(value, str) and key in _STRIPPED_STRING_ARGUMENTS:
            stripped = value.strip()
            if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in "`'\"":
                stripped = stripped[1:-1]
            result[key] = stripped
        if key in {"path", "include", "pattern"} and isinstance(result[key], str):
            result[key] = result[key].replace("\\", "/")
    for key in _TOOL_LIST_ARGUMENTS:
        value = result.get(key)
        if isinstance(value, str) and value.strip()[:1] in {"[", "{"}:
            try:
                result[key] = json.loads(value)
            except (TypeError, ValueError):
                pass
    for key in _TOOL_INT_ARGUMENTS:
        if key in result and not isinstance(result[key], (int, float)):
            try:
                result[key] = int(float(str(result[key]).strip()))
            except (TypeError, ValueError, OverflowError):
                pass
    for key in _TOOL_FLAG_ARGUMENTS:
        if key in result and not isinstance(result[key], bool):
            text = str(result[key]).strip().lower()
            if text in {"1", "true", "yes", "on"}:
                result[key] = True
            elif text in {"0", "false", "no", "off"}:
                result[key] = False
    if tool_id == "file.read" and "limit" in result and "end_line" not in result:
        start = result.get("start_line", 1)
        if not isinstance(start, int) or start < 1:
            start = 1
        count = result.get("limit")
        if isinstance(count, int) and count > 0:
            result["end_line"] = start + count - 1
            result.pop("limit", None)
    return result


def missing_required_arguments(tool_id: str, arguments, config=None) -> list[str]:
    """Required input keys the call omitted or left blank.

    Ability configuration counts as input: a tool whose ``url`` or ``path`` is
    fixed in its grant does not need the model to repeat it.  An empty
    ``content`` or replacement ``new`` is intentional; those keys only need to
    be present.
    """
    required = _REQUIRED_TOOL_INPUTS.get(tool_id, ())
    if not required:
        return []
    values = {}
    if isinstance(config, dict):
        values.update(config)
    if isinstance(arguments, dict):
        values.update(arguments)
    missing = []
    for key in required:
        if key not in values or values[key] is None:
            missing.append(key)
        elif (isinstance(values[key], str) and not values[key].strip()
              and key not in _EMPTY_ALLOWED_TOOL_INPUTS):
            missing.append(key)
    return missing


def missing_required_message(tool_id: str, missing) -> str:
    """One consistent correction message for every agent loop."""
    return (f"{tool_id} is missing {', '.join(missing)}. Required input keys: "
            f"{', '.join(required_arguments(tool_id))}")


def required_arguments(tool_id: str) -> tuple[str, ...]:
    """The keys a model must provide for this tool (for correction prompts)."""
    return _REQUIRED_TOOL_INPUTS.get(tool_id, ())


def describe_abilities() -> dict:
    return ABILITY_TYPES


class _ReadableText(HTMLParser):
    """Collect the visible text of an HTML document, one block per line."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIPPED_TAGS:
            self.skipping += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIPPED_TAGS:
            self.skipping = max(0, self.skipping - 1)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def html_to_text(document: str, max_chars: int = DEFAULT_TEXT_CHARS) -> str:
    """Readable text of an HTML page: no scripts or styles, whitespace collapsed."""
    parser = _ReadableText()
    try:
        parser.feed(document)
        parser.close()
    except Exception:  # noqa: BLE001 - malformed markup still yields the text seen so far
        pass
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    text = "\n".join(line for line in lines if line)
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"


def _feed_local_name(tag) -> str:
    """An XML tag without its namespace, lowercased."""
    return str(tag or "").rsplit("}", 1)[-1].lower()


def _feed_text(value, limit: int = 600) -> str:
    """Readable, whitespace-collapsed feed text (descriptions often contain HTML)."""
    text = html_to_text(str(value or ""), limit)
    return " ".join(text.split())[:limit]


def _feed_date(value) -> str:
    """A feed timestamp as ``YYYY-MM-DD``, for filtering and grouping."""
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = parsedate_to_datetime(text)
        if parsed is not None:
            return parsed.date().isoformat()
    except (TypeError, ValueError, OverflowError):
        pass
    match = re.search(r"\d{4}-\d{2}-\d{2}", text)
    return match.group(0) if match else ""


def _feed_child(node, names: tuple[str, ...], limit: int = 600) -> str:
    """The first non-empty child whose local name is in ``names``."""
    for child in list(node):
        if _feed_local_name(child.tag) not in names:
            continue
        value = child.text or child.get("href") or ""
        if str(value).strip():
            return _feed_text(value, limit)
    return ""


def _feed_items(root, include_summary: bool = False) -> list[dict]:
    """RSS ``item`` and Atom ``entry`` elements as compact headline records."""
    items = []
    for node in root.iter():
        if _feed_local_name(node.tag) not in {"item", "entry"}:
            continue
        title = _feed_child(node, ("title",), 300)
        link = _feed_child(node, ("link", "id"), 1_000)
        source = _feed_child(node, ("source",), 120)
        published = _feed_child(node, ("pubdate", "published", "updated", "date"), 120)
        if not title and not link:
            continue
        item = {"title": title, "link": link, "source": source,
                "published": published, "date": _feed_date(published)}
        if include_summary:
            item["summary"] = _feed_child(node, ("description", "summary", "content"), 400)
        items.append(item)
    return items


def _feed_title(root) -> str:
    """The channel or feed title, if the document names one."""
    for node in root.iter():
        if _feed_local_name(node.tag) not in {"channel", "feed"}:
            continue
        title = _feed_child(node, ("title",), 200)
        if title:
            return title
    return ""


def execute_ability(ability: dict, node_input, context: dict, root: Path,
                    dry_run: bool = False, files_root: Path | None = None,
                    cancelled=None, deny: list[str | Path] | None = None,
                    os_access: bool = False, permissions: dict | None = None,
                    confirm=None, on_output=None, browser=None) -> dict:
    """Run one granted ability.

    ``root`` is the Studio root; files, memory and the shell are confined to
    ``<root>/agent-workspace``.  ``files_root`` overrides the file sandbox for
    callers that own a project folder (the IDE workspace), so the same ability
    definitions and safety checks serve both AML flows and the coding agent.
    ``deny`` names subtrees of an in-place project the abilities must never
    touch (Studio's private runtime folder).  ``cancelled`` is an optional
    event that long-running abilities poll.  ``os_access`` is a server-level
    opt-in that lets ``shell.exec`` run and lets HTTP reach private addresses;
    it is never read from model input or ability configuration.  ``permissions``
    is a tool permission policy; ``confirm`` is called for a ``confirm`` decision
    and must return true to run the ability.  A missing callback denies it.
    ``on_output`` receives ``(stream, chunk)`` for a long-running local command
    so a caller can show live output before the ability returns.  ``browser`` is
    an optional shared panel session (the IDE passes its persistent browser);
    the browser abilities then read and drive that page instead of launching a
    throw-away context, and ``url`` may be omitted to use the current page.
    """
    ability_type = ability.get("type")
    if ability_type not in ABILITY_TYPES:
        raise ToolError(f"Unknown ability type: {ability_type}")
    if ability.get("enabled") is False:
        raise ToolError(f"Ability {ability.get('id')} is disabled")
    params = dict(ability.get("config") or {})
    if isinstance(node_input, dict):
        params.update(node_input)
    elif node_input not in (None, ""):
        if ability_type == "news.headlines" and node_input not in (None, ""):
            params.setdefault("query", node_input)
        else:
            params["input"] = node_input
            primary = _TOOL_PRIMARY_ARGUMENT.get(ability_type)
            if primary:
                params.setdefault(primary, node_input)
    if ability_type in {"http.fetch", "news.headlines", "browser.fetch", "browser.act",
                       "browser.screenshot", "browser.dom", "browser.eval",
                       "browser.context", "browser.session", "vision.analyze",
                       "download.fetch"}:
        # Network reach is an author decision, never something a model can widen per call.
        params["allow_private"] = (
            _truthy((ability.get("config") or {}).get("allow_private"), False) or os_access
        )
    missing = missing_required_arguments(ability_type, params)
    if (missing and browser is not None
            and ability_type in {"browser.fetch", "browser.act", "browser.screenshot"}):
        missing = [key for key in missing if key != "url"]
    if missing:
        raise ToolError(missing_required_message(ability_type, missing))
    if ability_type == "sqlite.query":
        # A model cannot turn a read-only database ability into a write one.
        params["write"] = _truthy((ability.get("config") or {}).get("write"), False)
    if ability_type == "vision.analyze":
        # The destination and the key variable are the author's decision; a model
        # must not redirect an image to an endpoint of its choosing.  Remove any
        # model-supplied value first, then accept only the ability config (or the
        # server's environment fallback documented in the spec).
        configured = ability.get("config") or {}
        for key in ("endpoint", "model", "api_key_env"):
            params.pop(key, None)
            if configured.get(key):
                params[key] = configured[key]
    decision, reason = check_permission(ability_type, params, permissions)
    if decision == DENY:
        return {"ok": False,
                "error": reason or f"{ability_type} is denied by the tool permission policy",
                "permission": DENY}
    if decision == CONFIRM:
        approved = False
        if confirm is not None:
            try:
                approved = bool(confirm(ability_type, params, reason))
            except Exception as failure:  # noqa: BLE001 - a broken prompt denies the call
                return {"ok": False, "error": f"Permission prompt failed: {failure}",
                        "permission": CONFIRM}
        if not approved:
            return {
                "ok": False,
                "error": ("This client cannot ask for permission; set the tool to allow "
                          "or run it in the IDE." if confirm is None
                          else reason or "The user denied this tool call."),
                "permission": CONFIRM,
            }
    runner = _AbilityRunner(root, dry_run, files_root=files_root, cancelled=cancelled,
                            deny=deny, os_access=os_access, on_output=on_output,
                            browser=browser)
    result = getattr(runner, ability_type.replace(".", "_"))(params, context)
    result.setdefault("ability", ability.get("id"))
    result.setdefault("type", ability_type)
    result.setdefault("permission", decision)
    return result


def _truthy(value, default: bool = False) -> bool:
    """Accept JSON booleans and the usual string spellings from a model."""
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
# The HTTP client owns framing and routing fields.  A model-supplied Host or
# Content-Length could target an internal virtual host or desynchronise the body.
_MANAGED_HEADERS = frozenset({
    "host", "content-length", "transfer-encoding", "connection", "upgrade",
    "te", "trailer", "proxy-authorization", "proxy-authenticate",
})


def _request_headers(value) -> dict:
    """Validate model-supplied HTTP headers and reject client-managed fields."""
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ToolError("headers must be a JSON object")
    if len(value) > 50:
        raise ToolError("headers may contain at most 50 entries")
    cleaned = {}
    for key, item in value.items():
        name = str(key or "").strip()
        text = str(item if item is not None else "")
        if not name or len(name) > 100 or not _HEADER_NAME.fullmatch(name):
            raise ToolError("Every custom header name must be a valid HTTP token")
        if name.lower() in _MANAGED_HEADERS:
            raise ToolError(f"The {name} header is managed by the HTTP client")
        if len(text) > 4_000 or any(
                (ord(char) < 0x20 and char != "\t") or ord(char) == 0x7f
                for char in text):
            raise ToolError(
                "Custom header values cannot contain control characters and must "
                "stay under 4,000 characters")
        cleaned[name] = text
    return cleaned


_SHELL_READ_ONLY = frozenset({
    "ls", "cat", "head", "tail", "grep", "egrep", "fgrep", "rg", "find", "wc",
    "pwd", "tree", "stat", "file", "du", "df", "which", "whereis", "echo",
})
_GIT_READ_ONLY = frozenset({
    "status", "diff", "log", "show", "grep", "ls-files", "rev-parse", "blame",
    "describe", "shortlog", "branch", "remote", "tag",
})


def _shell_may_write(command: str) -> bool:
    """Whether a shell command may change files and must invalidate the cache."""
    parts = str(command or "").strip().split()
    if not parts:
        return True
    head = os.path.basename(parts[0])
    if head in _SHELL_READ_ONLY:
        return False
    if head == "git":
        return len(parts) < 2 or parts[1] not in _GIT_READ_ONLY
    return True


_CHANGE_DIRECTORY_FAILURE = re.compile(
    r"(?mi)^(?:[^\n:]*:\s*)?(?:(?:line\s+)?\d+:\s*)?cd:\s+"
    r".*(?:no such file or directory|not a directory).*$")


def _shell_change_directory_failed(stderr: str) -> bool:
    """Whether a shell's ``cd`` failed even though a later command exited 0.

    ``cd /missing && task & echo started`` returns 0: the background list and
    the echo are independent shell commands.  Without this check the model sees
    ``ok: true`` and believes the task started when it never ran.
    """
    return bool(_CHANGE_DIRECTORY_FAILURE.search(str(stderr or "")))


def _git_regex_compatible(query: str) -> bool:
    """Whether a Python regular expression is safe to hand to ``git grep -E``.

    POSIX ERE treats escapes such as ``\\d`` and ``\\b`` literally.  Git then
    exits 1, which looks like "no matches" and prevents the Python walker from
    running, so unsupported constructs must skip Git entirely.
    """
    if "(?" in query:
        return False
    for match in re.finditer(r"\\(.)", query):
        if match.group(1) not in r".[](){}*+?|^$\\-":
            return False
    return True


def _text_bytes(path: Path, max_bytes: int = MAX_SEARCH_FILE_BYTES) -> bytes | None:
    """Read a small textual file through the process-wide hot cache."""
    data, _ = read_cached(
        path, max_bytes, accept=lambda value: b"\x00" not in value[:4096])
    return data


def _write_text_atomic(path: Path, text: str, encoding: str = "utf-8") -> None:
    """A crash leaves either the old file or the complete new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temporary.write_bytes(text.encode(encoding))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    HOT_CACHE.invalidate(str(path))


_MEMORY_LOCKS: dict[str, threading.Lock] = {}
_MEMORY_LOCKS_GUARD = threading.Lock()


def _memory_lock(path: Path) -> threading.Lock:
    """The one lock serialising a memory file's read-modify-write cycles."""
    key = str(path)
    with _MEMORY_LOCKS_GUARD:
        lock = _MEMORY_LOCKS.get(key)
        if lock is None:
            lock = _MEMORY_LOCKS[key] = threading.Lock()
        return lock


def _pyflakes_issues(text: str, relative: str) -> list[dict]:
    """Optional static checks: a missing pyflakes never breaks diagnostics."""
    try:
        from pyflakes import api as pyflakes_api
    except ImportError:
        return []

    class Collector:
        def __init__(self):
            self.issues: list[dict] = []

        def flake(self, message):
            try:
                detail = message.message % message.message_args
            except (TypeError, ValueError):
                detail = str(message.message)
            self.issues.append({
                "path": relative, "line": int(message.lineno or 1),
                "column": int(getattr(message, "col", 1) or 1),
                "message": detail, "rule": str(message.code or "pyflakes"),
                "severity": "warning",
            })

        def unexpectedError(self, filename, message):  # noqa: N802 - pyflakes API
            self.issues.append({"path": relative, "line": 1, "column": 1,
                                "message": str(message), "rule": "pyflakes",
                                "severity": "error"})

        def syntaxError(self, filename, message, lineno, column, source):  # noqa: N802
            self.issues.append({"path": relative, "line": int(lineno or 1),
                                "column": int(column or 1), "message": str(message),
                                "rule": "syntax", "severity": "error"})

    reporter = Collector()
    try:
        pyflakes_api.check(text, relative, reporter)
    except Exception:  # noqa: BLE001 - diagnostics must never break a run
        pass
    return reporter.issues


_DIAGNOSTIC_CACHE: "OrderedDict[tuple[str, str], tuple[dict, ...]]" = OrderedDict()
_DIAGNOSTIC_LOCK = threading.Lock()


def _diagnose_text(text: str, relative: str, suffix: str) -> list[dict]:
    """Syntax/JSON/pyflakes issues for one decoded file."""
    issues: list[dict] = []
    if suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            issues.append({"path": relative, "line": error.lineno,
                           "column": error.colno, "message": error.msg,
                           "rule": "json", "severity": "error"})
        return issues
    try:
        compile(text, relative, "exec")
    except SyntaxError as error:
        issues.append({"path": relative, "line": error.lineno or 1,
                       "column": error.offset or 1, "message": error.msg,
                       "rule": "syntax", "severity": "error"})
        return issues
    return _pyflakes_issues(text, relative)


def _cached_diagnostic(key: tuple[str, str]) -> tuple[dict, ...] | None:
    with _DIAGNOSTIC_LOCK:
        cached = _DIAGNOSTIC_CACHE.get(key)
        if cached is not None:
            _DIAGNOSTIC_CACHE.move_to_end(key)
        return cached


def _cache_diagnostic(key: tuple[str, str], issues: list[dict]) -> tuple[dict, ...]:
    value = tuple(dict(issue) for issue in issues)
    with _DIAGNOSTIC_LOCK:
        _DIAGNOSTIC_CACHE[key] = value
        _DIAGNOSTIC_CACHE.move_to_end(key)
        while len(_DIAGNOSTIC_CACHE) > DIAGNOSTIC_CACHE_ENTRIES:
            _DIAGNOSTIC_CACHE.popitem(last=False)
    return value




def _private_address(address: str) -> bool:
    """True for loopback, private, link-local, metadata and other non-public IPs."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global


class _GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect target, not just the URL the flow supplied."""

    def __init__(self, validate):
        super().__init__()
        self._validate = validate

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._validate(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _GuardedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, connection):
        super().__init__()
        self._connection = connection

    def http_open(self, req):
        return self.do_open(self._connection, req)


class _GuardedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, connection):
        super().__init__()
        self._connection = connection

    def https_open(self, req):
        return self.do_open(self._connection, req, context=self._context)


def _guarded_connection(base, allow_private: bool):
    """A connection class that re-checks the peer address after DNS resolution."""

    class Guarded(base):
        def connect(self):
            super().connect()
            if allow_private:
                return
            try:
                address = self.sock.getpeername()[0]
            except (AttributeError, OSError):
                return
            if _private_address(address):
                self.close()
                raise ToolError(
                    "Private addresses are blocked; set allow_private on this ability to opt in"
                )

    Guarded.__name__ = f"Guarded{base.__name__}"
    return Guarded


class _AbilityRunner:
    def __init__(self, root: Path, dry_run: bool, files_root: Path | None = None,
                 cancelled=None, deny: list[str | Path] | None = None,
                 os_access: bool = False, on_output=None, browser=None):
        self.root = ensure_workspace(root)  # <root>/agent-workspace
        self.files = (Path(files_root).resolve() if files_root
                      else self.root / "files")
        self.files.mkdir(parents=True, exist_ok=True)
        self.deny = [Path(item).expanduser().resolve() for item in (deny or [])]
        self.dry_run = dry_run
        self.cancelled = cancelled
        self.os_access = bool(os_access)
        self.on_output = on_output
        self.browser = browser

    def _panel_guard(self, allow_private: bool):
        """The URL check for private-address access, shared with the panel."""
        if allow_private:
            return None
        return lambda target: self._validate_public_url(target, False)

    def _denied(self, path: Path) -> bool:
        for private in self.deny:
            try:
                path.relative_to(private)
                return True
            except ValueError:
                continue
        return False

    @staticmethod
    def _clean_path(value) -> str:
        """A model-supplied path without quotes, ``./`` noise or Windows slashes."""
        text = str(value or "").strip().strip("`'\"")
        if text.startswith("file://"):
            text = urllib.parse.unquote(text[7:])
        text = text.replace("\\", "/")
        while text.startswith("./"):
            text = text[2:]
        return text

    def _suggest_path(self, value: str, limit: int = 3) -> list[str]:
        """Close existing paths, so a missing file does not become a dead end."""
        target = self._clean_path(value)
        if not target:
            return []
        candidates = []
        try:
            for path in self._walk_files():
                try:
                    candidates.append(path.relative_to(self.files).as_posix())
                except ValueError:
                    continue
                if len(candidates) >= 5_000:
                    break
        except OSError:
            pass
        close = difflib.get_close_matches(target, candidates, n=limit, cutoff=0.55)
        if close:
            return close
        base = Path(target).name
        return [item for item in candidates if Path(item).name == base][:limit]

    def _missing_path_message(self, path: Path) -> str:
        relative = self._relative(path)
        suggestions = self._suggest_path(relative)
        nearby = []
        parent = path.parent
        if parent.is_dir():
            try:
                nearby = [item.name + ("/" if item.is_dir() else "")
                          for item in sorted(parent.iterdir())[:12]
                          if not item.name.startswith(".")]
            except OSError:
                nearby = []
        message = f"File not found: {relative}."
        if suggestions:
            message += " Did you mean: " + ", ".join(suggestions) + "?"
        if nearby:
            message += " Nearby: " + ", ".join(nearby) + "."
        if not suggestions and not nearby:
            message += " Use file.tree or file.list to find the right path."
        return message

    def _directory_listing(self, path: Path, limit: int = 200) -> dict:
        entries = []
        truncated = False
        try:
            children = sorted(path.iterdir(),
                              key=lambda item: (not item.is_dir(), item.name.lower()))
        except OSError as error:
            raise ToolError(f"Cannot list {self._relative(path)}: {error}") from error
        for child in children:
            if len(entries) >= limit:
                truncated = True
                break
            if child.name == ".mariana-ide.json":
                continue
            try:
                resolved = child.resolve()
                resolved.relative_to(self.files)
            except (OSError, ValueError):
                continue
            if self._denied(resolved):
                continue
            if resolved.is_dir():
                entries.append({"path": self._relative(child) + "/", "type": "dir"})
            elif resolved.is_file():
                try:
                    entries.append({"path": self._relative(child), "type": "file",
                                    "bytes": resolved.stat().st_size})
                except OSError:
                    continue
        return {"path": self._relative(path), "directory": True, "entries": entries,
                "truncated": truncated,
                "hint": "This path is a directory. Use file.tree or pass a file path."}

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.files).as_posix()
        except ValueError:
            return str(path)

    def _reject_write_symlink(self, candidate: Path) -> None:
        """Refuse a write that would traverse a symlink inside the sandbox.

        Swarm scope checks operate on the lexical target while the filesystem
        resolves links, so writing through ``src/link`` could escape a member's
        ``src`` scope.  Reads may still follow an in-sandbox link; a write must
        name the real path.
        """
        try:
            relative = candidate.relative_to(self.files)
        except ValueError:
            return
        current = self.files
        for part in relative.parts:
            current = current / part
            try:
                if current.is_symlink():
                    raise ToolError(
                        f"Writing through the symlink {self._relative(current)!r} is not "
                        "allowed; write the real path or remove the link")
            except OSError:
                continue

    def _sandbox_path(self, value: str, for_write: bool = False,
                      create_parents: bool = True) -> Path:
        raw = self._clean_path(value)
        if not raw:
            raise ToolError("A file path is required")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self.files / candidate
            # Models often prefix paths with the project folder name; accept that
            # spelling when the direct path does not exist.
            prefix = f"{self.files.name}/"
            if not candidate.exists() and raw.startswith(prefix):
                alternative = self.files / raw[len(prefix):]
                if alternative.exists() or (for_write and alternative.parent.exists()):
                    candidate = alternative
        if for_write and not self.dry_run:
            self._reject_write_symlink(candidate)
        try:
            candidate = candidate.resolve(strict=False)
        except ValueError as error:
            # NUL bytes and unpaired surrogates cannot be represented as a
            # filesystem path; keep the raw value out of the message because it
            # may itself be unencodable in the JSON response.
            raise ToolError(
                "The path contains invalid characters (a NUL byte or an "
                "unpaired surrogate)"
            ) from error
        except OSError as error:
            raise ToolError(f"Cannot resolve {raw}: {error}") from error
        try:
            candidate.relative_to(self.files)
        except ValueError:
            raise ToolError(
                "File abilities are restricted to paths inside the file sandbox; "
                f"{raw} resolves outside {self.files}"
            ) from None
        if candidate.name == ".mariana-ide.json":
            raise ToolError(
                "The workspace manifest (.mariana-ide.json) is managed by Studio "
                "and cannot be read or changed by file tools"
            )
        if self._denied(candidate):
            raise ToolError("This folder is private to Mariana Studio")
        if for_write and not self.dry_run and create_parents:
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise ToolError(
                    "Cannot create the parent folder for "
                    f"{self._relative(candidate)}: {error}"
                ) from error
        return candidate

    def _walk_paths(self):
        """Paths under the sandbox, pruning ignored folders and denied subtrees."""
        for folder, directories, names in os.walk(self.files):
            base = Path(folder)
            directories[:] = sorted(
                name for name in directories
                if name not in IGNORED_DIRS
                and not (base / name).is_symlink()
                and not self._denied(base / name))
            for name in sorted(names):
                yield base / name

    def _check_cancelled(self) -> None:
        if self.cancelled is not None and self.cancelled.is_set():
            raise ToolError("Ability cancelled")

    def http_fetch(self, params: dict, context: dict) -> dict:
        url = str(params.get("url") or params.get("input") or "").strip()
        if not url:
            raise ToolError("http.fetch needs a url")
        self._check_cancelled()
        method = str(params.get("method") or "GET").upper()
        if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise ToolError("Unsupported HTTP method")
        headers = _request_headers(params.get("headers"))
        # A browser-like identity avoids needless 403s from public publishers while
        # still keeping the caller's explicit headers authoritative.
        headers.setdefault("User-Agent", BROWSER_USER_AGENT)
        headers.setdefault("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
        headers.setdefault("Accept-Language", "en-US,en;q=0.9")
        body = params.get("body") or params.get("data")
        timeout = _seconds_argument(params.get("timeout"), 15.0, 30.0, "http.fetch timeout")
        allow_private = _truthy(params.get("allow_private"), False)
        self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        if self.dry_run:
            extract_text = str(params.get("extract") or "raw").lower() == "text"
            result = {
                "dry_run": True, "ok": True, "status": 200, "url": url, "method": method,
                "headers": {"Content-Type": "text/plain" if extract_text else "application/json"},
                "note": "HTTP request skipped in test mode",
            }
            if extract_text:
                result["text"] = f"[test mode] HTTP response from {url}"
            else:
                mock = json.dumps({"dry_run": True, "url": url})
                result["body"] = mock
                result["json"] = {"dry_run": True, "url": url}
            return result
        payload = None
        if body is not None:
            if isinstance(body, (dict, list)):
                payload = json.dumps(body).encode("utf-8")
                headers.setdefault("Content-Type", "application/json")
            else:
                payload = str(body).encode("utf-8")
        request = urllib.request.Request(url, data=payload, method=method, headers=headers)
        validate = lambda target: self._validate_public_url(target, allow_private)  # noqa: E731
        opener = urllib.request.build_opener(
            _GuardedRedirectHandler(validate),
            _GuardedHTTPHandler(_guarded_connection(http.client.HTTPConnection, allow_private)),
            _GuardedHTTPSHandler(_guarded_connection(http.client.HTTPSConnection, allow_private)),
        )
        try:
            with opener.open(request, timeout=timeout) as response:
                raw = response.read(MAX_HTTP_BYTES + 1)
                status = response.status
                response_headers = dict(response.headers.items())
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as error:
            body_text = error.read(MAX_HTTP_BYTES).decode("utf-8", errors="replace")
            return {
                "ok": False, "status": error.code, "url": url,
                "body": body_text[:MAX_OUTPUT_CHARS], "error": f"HTTP {error.code}",
            }
        except urllib.error.URLError as error:
            raise ToolError(f"HTTP request failed: {error.reason}") from error
        except (TimeoutError, socket.timeout) as error:
            raise ToolError("HTTP request timed out") from error
        truncated = len(raw) > MAX_HTTP_BYTES
        text = raw[:MAX_HTTP_BYTES].decode("utf-8", errors="replace")
        result = {
            "ok": 200 <= status < 400, "status": status, "url": url,
            "headers": response_headers, "body": text, "truncated": truncated,
        }
        if "json" in content_type.lower():
            try:
                result["json"] = json.loads(text)
            except json.JSONDecodeError:
                pass
        if str(params.get("extract") or "raw").lower() == "text":
            # Readable text instead of markup: raw HTML wastes a model's context window.
            try:
                limit = max(100, min(200_000, int(params.get("max_chars") or DEFAULT_TEXT_CHARS)))
            except (TypeError, ValueError, OverflowError):
                limit = DEFAULT_TEXT_CHARS
            markup = "html" in content_type.lower() or text.lstrip()[:15].lower().startswith(("<!doctype", "<html"))
            result["text"] = html_to_text(text, limit) if markup else text[:limit]
            result.pop("body")
            result["headers"] = {"Content-Type": content_type}
        return result

    def download_fetch(self, params: dict, context: dict) -> dict:
        """Download a public URL, accelerating large files with native tools.

        The built-in path needs only the standard library.  Installed Linux and
        Windows tools (aria2c, axel, lftp, BITS, PowerShell, curl, wget/wget2,
        bitsadmin, certutil) are used only with OS access and only after their
        own help output confirms the options; sensitive headers never leave the
        built-in path.
        """
        url = str(params.get("url") or params.get("input") or "").strip()
        if not url:
            raise ToolError("download.fetch needs a url")
        self._check_cancelled()
        allow_private = _truthy(params.get("allow_private"), False)
        self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        raw_path = str(params.get("path") or params.get("file") or "").strip() or "."
        wants_directory = raw_path.endswith(("/", "\\"))
        probe_only = _truthy(params.get("probe"), False)
        destination = self._sandbox_path(raw_path, for_write=not probe_only)
        if wants_directory and not self.dry_run and not probe_only:
            try:
                destination.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise ToolError(
                    f"Cannot create the download folder {self._relative(destination)}: {error}"
                ) from error
        try:
            connections = max(1, min(transfer.MAX_CONNECTIONS,
                                     int(params.get("connections") or 8)))
        except (TypeError, ValueError, OverflowError):
            connections = 8
        try:
            expected_bytes = max(0, int(params.get("expected_bytes") or 0))
        except (TypeError, ValueError, OverflowError):
            raise ToolError("expected_bytes must be a non-negative integer") from None
        sha256 = str(params.get("sha256") or "").strip().lower()
        if sha256 and not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ToolError("sha256 must be 64 hexadecimal characters")
        tool = str(params.get("tool") or "auto").strip().lower()
        if tool not in {"auto", "builtin", *transfer.tool_names()}:
            raise ToolError(
                "tool must be auto, builtin, or one of: "
                + ", ".join(transfer.tool_names()))
        timeout = _seconds_argument(params.get("timeout"), 120.0,
                                    MAX_PROJECT_COMMAND_SECONDS, "download.fetch timeout")
        resume = _truthy(params.get("resume"), True)
        overwrite = _truthy(params.get("overwrite"), False)
        headers = _request_headers(params.get("headers"))
        if self.dry_run:
            available = transfer.installed_tools() if self.os_access else []
            return {
                "dry_run": True, "url": url, "path": self._relative(destination),
                "connections": connections, "tool": tool,
                "platform": transfer.platform_key(),
                "accelerators": available, "resume": resume, "overwrite": overwrite,
                "note": "Download skipped in test mode",
            }
        validate = lambda target: self._validate_public_url(target, allow_private)  # noqa: E731
        opener = urllib.request.build_opener(
            _GuardedRedirectHandler(validate),
            _GuardedHTTPHandler(_guarded_connection(http.client.HTTPConnection, allow_private)),
            _GuardedHTTPSHandler(_guarded_connection(http.client.HTTPSConnection, allow_private)),
        )
        download_target = (str(destination) + os.sep) if wants_directory else destination
        try:
            result = transfer.download(
                url, download_target, headers=headers, timeout=timeout,
                connections=connections, expected_bytes=expected_bytes, sha256=sha256,
                resume=resume, overwrite=overwrite, cancelled=self.cancelled, tool=tool,
                allow_external=self.os_access, opener=opener, probe_only=probe_only,
            )
        except transfer.TransferCancelled as error:
            raise ToolError("Ability cancelled") from error
        except transfer.TransferError as error:
            raise ToolError(str(error)) from error
        actual = Path(result.get("path") or destination)
        result["path"] = self._relative(actual)
        if not probe_only and result.get("tool") != "already-present":
            result["written"] = True
        HOT_CACHE.invalidate(str(actual))
        return result

    def news_headlines(self, params: dict, context: dict) -> dict:
        """Read a public RSS/Atom feed as dated, linked headlines.

        Google News is the default source.  A caller can pass any public feed
        URL; a ``query`` filters that feed, and is also sent to Google News as
        its search term.  Only public addresses are reached unless the server
        is in OS-access mode or the ability explicitly opts in.
        """
        url = str(params.get("url") or "").strip()
        query = str(params.get("query") or "").strip()
        source = str(params.get("source") or "auto").strip().lower()
        requested_date = str(params.get("date") or "").strip()
        include_summary = _truthy(params.get("include_summary"), False)
        region = str(params.get("region") or "").strip().upper()
        language = str(params.get("language") or "en").strip().lower() or "en"
        try:
            limit = max(1, min(50, int(params.get("limit") or 10)))
        except (TypeError, ValueError, OverflowError):
            limit = 10
        try:
            timeout = min(30.0, max(1.0, float(params.get("timeout") or 15)))
        except (TypeError, ValueError):
            timeout = 15.0

        def google_url() -> str:
            base = "https://news.google.com/rss"
            separator = "?"
            if query:
                base = ("https://news.google.com/rss/search?q="
                        + urllib.parse.quote_plus(query))
                separator = "&"
            if region:
                code = language.split("-")[0]
                hl = language if "-" in language else f"{code}-{region}"
                return (f"{base}{separator}hl={urllib.parse.quote_plus(hl)}"
                        f"&gl={urllib.parse.quote_plus(region)}"
                        f"&ceid={urllib.parse.quote_plus(region)}:"
                        f"{urllib.parse.quote_plus(code)}")
            return base

        def bing_url() -> str:
            search = urllib.parse.quote_plus(query or "world news")
            market = f"&setmkt=en-{region}" if region else ""
            return f"https://www.bing.com/news/search?q={search}&format=RSS{market}"

        if url:
            candidates = [(url, "custom")]
            if source == "auto" and query:
                candidates.extend([(google_url(), "google"), (bing_url(), "bing")])
        elif source == "bing":
            if not query:
                raise ToolError("news.headlines with source=bing needs a query")
            candidates = [(bing_url(), "bing")]
        elif source == "google":
            candidates = [(google_url(), "google")]
        else:
            candidates = [(google_url(), "google")]
            if query:
                candidates.append((bing_url(), "bing"))
        if self.dry_run:
            return {"dry_run": True, "url": candidates[0][0],
                    "urls_tried": [candidate for candidate, _ in candidates],
                    "source": source, "query": query, "region": region,
                    "requested_date": requested_date, "date_matched": None,
                    "items": [], "count": 0, "total": 0, "truncated": False,
                    "note": "News feed skipped in test mode"}
        items: list[dict] = []
        feed_title = ""
        used_url = candidates[0][0]
        used_source = candidates[0][1]
        failures: list[str] = []
        for candidate_url, name in candidates:
            try:
                fetched = self.http_fetch({
                    "url": candidate_url, "method": "GET", "timeout": timeout,
                    "allow_private": _truthy(params.get("allow_private"), False),
                }, context)
                if fetched.get("ok") is False:
                    raise ToolError(str(fetched.get("error") or fetched.get("status")))
                raw = str(fetched.get("body") or "")
                if not raw.strip():
                    raise ToolError("empty body")
                try:
                    root = ET.fromstring(raw)
                except ET.ParseError as error:
                    raise ToolError("not valid RSS or Atom XML") from error
                parsed = _feed_items(root, include_summary=include_summary)
                if not any(_feed_local_name(node.tag) in {"rss", "feed", "channel", "rdf"}
                           for node in root.iter()):
                    raise ToolError("XML is not an RSS or Atom feed")
                if query and name == "custom":
                    words = [word for word in re.split(r"\W+", query.lower())
                             if len(word) >= 2]
                    if words:
                        parsed = [item for item in parsed
                                  if all(word in f"{item['title']} "
                                         f"{item.get('summary') or ''}".lower()
                                         for word in words)]
                        if not parsed:
                            failures.append("custom: no items matched the query")
                            continue
                if parsed:
                    items = parsed
                    feed_title = _feed_title(root)
                    used_url, used_source = candidate_url, name
                    break
                failures.append(f"{name}: no items")
            except ToolError as failure:
                failures.append(f"{name}: {failure}")
        if not items:
            raise ToolError("No news items returned; " + "; ".join(failures or ["empty feed"]))
        total = len(items)
        dates: dict[str, int] = {}
        for item in items:
            if item.get("date"):
                dates[item["date"]] = dates.get(item["date"], 0) + 1
        latest_date = max(dates, default="")
        date_matched = None
        note = ""
        if requested_date:
            matched = [item for item in items if item.get("date") == requested_date]
            date_matched = bool(matched)
            if matched:
                items = matched
            else:
                note = (f"No items dated {requested_date}; the newest available item is "
                        f"{latest_date or 'undated'}. Returned the newest items instead; "
                        "state the date mismatch in the answer.")
        available = len(items)
        items = items[:limit]
        return {
            "ok": True, "as_of": datetime.now(timezone.utc).date().isoformat(),
            "url": used_url, "urls_tried": [candidate for candidate, _ in candidates],
            "source_used": used_source, "feed_title": feed_title,
            "query": query, "region": region,
            "requested_date": requested_date, "date_matched": date_matched,
            "latest_date": latest_date, "dates": dict(sorted(dates.items(), reverse=True)[:10]),
            "items": items, "count": len(items), "total": total,
            "truncated": len(items) < available, "note": note,
            "fallbacks": failures,
        }

    def browser_fetch(self, params: dict, context: dict) -> dict:
        """Render a page in a headless browser and return its visible text.

        Playwright is used when installed; otherwise a Chromium binary is driven
        with ``--dump-dom``.  Launching a browser is an OS action, so this ability
        requires the server-wide OS-access opt-in.
        """
        if not self.os_access:
            raise ToolError(
                "A headless browser requires OS access. Enable allow_os_access in Models "
                "settings, or start Studio with MARIANA_AGENT_ALLOW_OS=1."
            )
        url = str(params.get("url") or params.get("input") or "").strip()
        shared = self.browser is not None
        if not url and not shared:
            raise ToolError(
                "browser.fetch needs a url; in the IDE you can omit it to read the "
                "page already open in the browser panel")
        self._check_cancelled()
        try:
            timeout = min(60.0, max(5.0, float(params.get("timeout") or 25)))
        except (TypeError, ValueError):
            timeout = 25.0
        try:
            max_chars = max(500, min(200_000, int(params.get("max_chars") or 20_000)))
        except (TypeError, ValueError, OverflowError):
            max_chars = 20_000
        allow_private = _truthy(params.get("allow_private"), False)
        if url:
            self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        if self.dry_run:
            return {"dry_run": True, "ok": True, "url": url, "title": "", "text": "",
                    "chars": 0, "truncated": False, "engine": "test",
                    "shared": shared,
                    "note": "Browser skipped in test mode"}
        if shared:
            try:
                result = self.browser.fetch(
                    url=url or None, guard=self._panel_guard(allow_private),
                    allow_private=allow_private, timeout_ms=int(timeout * 1000),
                    params={"max_chars": max_chars, "include_links": True,
                            "include_forms": True, "include_aria": False},
                )
            except Exception as failure:  # noqa: BLE001 - the panel owns its errors
                raise ToolError(str(failure)) from failure
            result.update({"ok": True, "engine": "panel", "shared": True})
            return result
        title, text, engine, problem = "", "", "", ""
        sync_playwright = None
        try:
            from playwright.sync_api import sync_playwright as _sync_playwright
            sync_playwright = _sync_playwright
        except ImportError:
            pass
        if sync_playwright is not None:
            try:
                with sync_playwright() as runtime:
                    browser, launch_problem = self._launch_headless(runtime)
                    if browser is None:
                        problem = launch_problem
                    else:
                        try:
                            browser_context = browser.new_context(user_agent=BROWSER_USER_AGENT)
                            self._browser_route_guard(browser_context, allow_private)
                            try:
                                page = browser_context.new_page()
                                page.goto(url, wait_until="domcontentloaded",
                                          timeout=int(timeout * 1000))
                                try:
                                    page.wait_for_load_state(
                                        "networkidle", timeout=min(5_000, int(timeout * 1000)))
                                except Exception:  # noqa: BLE001 - some pages never go idle
                                    pass
                                title = str(page.title() or "")
                                text = str(page.inner_text("body") or "")
                                engine = "playwright"
                            finally:
                                browser_context.close()
                        finally:
                            browser.close()
            except Exception as failure:  # noqa: BLE001 - fall back to a Chromium binary
                problem = f"Playwright failed: {failure}"
        if not text:
            binary = self._browser_binary()
            if not binary:
                # A headless browser is optional.  Falling back to HTTP text keeps the
                # tool useful on a small install while telling the model what happened.
                fetched = self.http_fetch({
                    "url": url, "method": "GET", "timeout": timeout,
                    "extract": "text", "max_chars": max_chars,
                    "allow_private": allow_private,
                }, context)
                if fetched.get("ok") is False:
                    raise ToolError(
                        f"Browser fallback request failed: "
                        f"{fetched.get('error') or fetched.get('status')}"
                    )
                text = str(fetched.get("text") or fetched.get("body") or "")
                return {
                    "ok": True, "url": url, "title": "",
                    "text": text[:max_chars], "chars": len(text),
                    "truncated": len(text) > max_chars, "engine": "http",
                    "note": (("No headless browser is installed; returned HTTP text instead. "
                              "Install Playwright or Chromium for JavaScript pages. ")
                             + (problem + " " if problem else "")),
                }
            try:
                completed = subprocess.run(
                    [binary, "--headless=new", "--disable-gpu", "--no-sandbox",
                     "--dump-dom", url],
                    capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                )
            except (OSError, subprocess.TimeoutExpired) as failure:
                raise ToolError(f"Headless browser failed: {failure}") from failure
            dom = completed.stdout or ""
            if completed.returncode != 0 and not dom.strip():
                detail = (completed.stderr or "returned no DOM").strip()[:500]
                raise ToolError(f"Headless browser failed: {detail}")
            match = re.search(r"<title[^>]*>(.*?)</title>", dom, re.IGNORECASE | re.DOTALL)
            title = html_to_text(match.group(1), 300) if match else ""
            text = html_to_text(dom, max_chars)
            engine = "chromium"
        self._check_cancelled()
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        full_length = len(text)
        text = text[:max_chars]
        result = {
            "ok": True, "url": url, "title": title, "text": text, "chars": full_length,
            "truncated": full_length > len(text), "engine": engine,
        }
        if problem:
            result["note"] = problem
        return result

    @staticmethod
    def _browser_binary() -> str:
        """A system Chrome/Chromium path for the dump-dom screenshot fallback."""
        return browser_runtime.system_chromium()

    @staticmethod
    def _playwright_runtime():
        """The Playwright entry point, or ``None`` when it is not installed."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return None
        return sync_playwright

    @staticmethod
    def _launch_headless(runtime) -> tuple[object | None, str]:
        """Start a throwaway headless Chromium, falling back across installs.

        Playwright's full Chromium in its new headless mode is tried first, then
        the compact headless shell, then an installed Chrome or Edge.  Every
        candidate carries the container-safe arguments, so the same call works
        in Docker.  Returns ``(browser, problem)``; ``problem`` describes the
        last failure when nothing started.
        """
        failures = []
        for options in browser_runtime.headless_attempts(
                os.environ.get("MARIANA_BROWSER_BIN", "").strip()):
            try:
                return runtime.chromium.launch(**options), ""
            except Exception as failure:  # noqa: BLE001 - try the next browser
                failures.append(failure)
        return None, browser_runtime.launch_failure(failures)

    def _browser_route_guard(self, browser_context, allow_private: bool) -> None:
        """Abort every request a page makes to a private address.

        Checking only the URL the model supplied is not enough: page JavaScript
        can fetch ``http://169.254.169.254/`` after load.  A Playwright route
        handler sees each request before it leaves the browser.
        """
        if allow_private:
            return

        def handler(route):
            url = str(getattr(route.request, "url", "") or "")
            if url.startswith(("http://", "https://")):
                try:
                    self._validate_public_url(url, False)
                except ToolError:
                    route.abort()
                    return
            route.continue_()

        try:
            browser_context.route("**/*", handler)
        except Exception:  # noqa: BLE001 - an older Playwright can still load the page
            pass

    def _browser_actions(self, params: dict, allow_private: bool) -> list[dict]:
        """Validate the bounded action list a model asked a browser to perform."""
        raw = params.get("actions")
        if raw in (None, "", []):
            return []
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError) as error:
                raise ToolError("actions must be a JSON list of action objects") from error
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            raise ToolError("actions must be a JSON list of action objects")
        if len(raw) > MAX_BROWSER_ACTIONS:
            raise ToolError(f"At most {MAX_BROWSER_ACTIONS} browser actions are allowed")
        actions = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ToolError(f"Action {index + 1} must be a JSON object")
            kind = str(item.get("type") or item.get("action") or "").strip().lower()
            if kind not in BROWSER_ACTIONS:
                raise ToolError(
                    f"Unknown browser action {kind!r}; use one of "
                    + ", ".join(sorted(BROWSER_ACTIONS)))
            action = {"type": kind}
            selector = str(item.get("selector") or item.get("target") or "").strip()
            if selector:
                action["selector"] = selector[:500]
            if kind == "wait":
                try:
                    milliseconds = int(item.get("ms") or item.get("milliseconds") or 500)
                except (TypeError, ValueError, OverflowError):
                    milliseconds = 500
                action["ms"] = max(0, min(10_000, milliseconds))
            elif kind == "wait_for":
                if not selector:
                    raise ToolError(f"Action {index + 1} (wait_for) needs a selector")
            elif kind == "fill":
                if not selector:
                    raise ToolError(f"Action {index + 1} (fill) needs a selector")
                action["value"] = str(item.get("value", item.get("text", "")))[:20_000]
            elif kind == "select":
                if not selector:
                    raise ToolError(f"Action {index + 1} (select) needs a selector")
                action["value"] = str(item.get("value", item.get("option", "")))[:2_000]
            elif kind == "press":
                key = str(item.get("key") or item.get("value") or "").strip()
                if not key:
                    raise ToolError(f"Action {index + 1} (press) needs a key")
                action["key"] = key[:40]
            elif kind in {"click", "check", "uncheck", "hover", "focus", "blur"}:
                if not selector:
                    raise ToolError(f"Action {index + 1} ({kind}) needs a selector")
            elif kind in {"reload", "back", "forward"}:
                pass  # navigation actions need no input
            elif kind == "scroll":
                try:
                    action["dy"] = max(-10_000, min(10_000, int(item.get("dy") or 600)))
                    action["dx"] = max(-10_000, min(10_000, int(item.get("dx") or 0)))
                except (TypeError, ValueError, OverflowError):
                    action["dy"], action["dx"] = 600, 0
            elif kind == "goto":
                target = str(item.get("url") or "").strip()
                if not target:
                    raise ToolError(f"Action {index + 1} (goto) needs a url")
                self._validate_public_url(target, allow_private, resolve=not self.dry_run)
                action["url"] = target
            elif kind == "upload":
                if not selector:
                    raise ToolError(f"Action {index + 1} (upload) needs a selector")
                upload = str(item.get("path") or item.get("file") or "").strip()
                if not upload:
                    raise ToolError(f"Action {index + 1} (upload) needs a path")
                action["path"] = str(self._sandbox_path(upload))
            actions.append(action)
        return actions

    @staticmethod
    def _browser_dialogs(page) -> None:
        """Dismiss alerts/confirms so a modal cannot hang the bounded run."""
        try:
            page.on("dialog", lambda dialog: dialog.dismiss())
        except Exception:  # noqa: BLE001 - an older Playwright still applies actions
            pass

    @staticmethod
    def _browser_perform(page, actions: list[dict], timeout_ms: int) -> list[dict]:
        """Run validated actions in order; stop at the first failure."""
        results = []
        for index, action in enumerate(actions):
            kind = action["type"]
            outcome = {"index": index, "type": kind, "ok": True}
            try:
                if kind == "wait":
                    page.wait_for_timeout(action["ms"])
                elif kind == "wait_for":
                    page.wait_for_selector(action["selector"], timeout=timeout_ms)
                elif kind == "click":
                    page.locator(action["selector"]).first.click(timeout=timeout_ms)
                elif kind == "fill":
                    page.locator(action["selector"]).first.fill(action["value"],
                                                                timeout=timeout_ms)
                elif kind == "press":
                    if action.get("selector"):
                        page.locator(action["selector"]).first.press(action["key"],
                                                                     timeout=timeout_ms)
                    else:
                        page.keyboard.press(action["key"])
                elif kind == "select":
                    page.locator(action["selector"]).first.select_option(
                        action["value"], timeout=timeout_ms)
                elif kind in {"check", "uncheck"}:
                    locator = page.locator(action["selector"]).first
                    getattr(locator, kind)(timeout=timeout_ms)
                elif kind == "hover":
                    page.locator(action["selector"]).first.hover(timeout=timeout_ms)
                elif kind == "focus":
                    page.locator(action["selector"]).first.focus(timeout=timeout_ms)
                elif kind == "blur":
                    page.locator(action["selector"]).first.blur(timeout=timeout_ms)
                elif kind == "scroll":
                    page.mouse.wheel(action["dx"], action["dy"])
                elif kind == "goto":
                    page.goto(action["url"], wait_until="domcontentloaded",
                              timeout=timeout_ms)
                elif kind == "reload":
                    page.reload(wait_until="domcontentloaded", timeout=timeout_ms)
                elif kind == "back":
                    page.go_back(wait_until="domcontentloaded", timeout=timeout_ms)
                elif kind == "forward":
                    page.go_forward(wait_until="domcontentloaded", timeout=timeout_ms)
                elif kind == "upload":
                    page.locator(action["selector"]).first.set_input_files(
                        action["path"], timeout=timeout_ms)
            except Exception as failure:  # noqa: BLE001 - report the page's own error
                outcome.update({"ok": False, "error": str(failure)[:500]})
                results.append(outcome)
                break
            results.append(outcome)
        return results

    def _browser_snapshot(self, page, params: dict) -> dict:
        """A compact page state: title, URL, visible text, links, forms and ARIA."""
        try:
            max_chars = max(500, min(200_000, int(params.get("max_chars") or 20_000)))
        except (TypeError, ValueError, OverflowError):
            max_chars = 20_000
        title = str(page.title() or "")
        url = str(page.url or "")
        try:
            text = str(page.inner_text("body") or "")
        except Exception:  # noqa: BLE001 - a page without a body is still a page
            text = ""
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        full_length = len(text)
        result = {"url": url, "title": title, "text": text[:max_chars],
                  "chars": full_length, "truncated": full_length > max_chars}
        if _truthy(params.get("include_links"), True):
            links = []
            seen = set()
            try:
                anchors = page.locator("a[href]").all()[:200]
            except Exception:  # noqa: BLE001
                anchors = []
            for anchor in anchors:
                try:
                    href = str(anchor.get_attribute("href") or "").strip()
                    if not href or href.startswith(("javascript:", "#")) or href in seen:
                        continue
                    seen.add(href)
                    label = " ".join(str(anchor.inner_text() or "").split())[:160]
                    links.append({"text": label, "href": href[:1_000]})
                except Exception:  # noqa: BLE001 - a detached node is not fatal
                    continue
                if len(links) >= MAX_BROWSER_LINKS:
                    break
            result["links"] = links
        if _truthy(params.get("include_forms"), True):
            fields = []
            try:
                controls = page.locator("input, textarea, select, button").all()[:200]
            except Exception:  # noqa: BLE001
                controls = []
            for control in controls:
                try:
                    tag = str(control.evaluate("node => node.tagName") or "").lower()
                    item = {"tag": tag,
                            "type": str(control.get_attribute("type") or "")[:40],
                            "name": str(control.get_attribute("name") or "")[:100],
                            "placeholder": str(control.get_attribute("placeholder") or "")[:160],
                            "label": " ".join(str(control.get_attribute("aria-label") or "").split())[:160]}
                    if item["name"] or item["placeholder"] or item["label"]:
                        fields.append(item)
                except Exception:  # noqa: BLE001
                    continue
                if len(fields) >= MAX_BROWSER_FORM_FIELDS:
                    break
            result["forms"] = fields
        if _truthy(params.get("include_aria"), False):
            try:
                aria = page.locator("body").aria_snapshot()
                result["aria"] = str(aria or "")[:MAX_BROWSER_ACTION_CHARS]
            except Exception:  # noqa: BLE001 - older Playwright has no ARIA snapshot
                pass
        return result

    def _screenshot_path(self, params: dict) -> Path:
        """Resolve a sandbox path for a screenshot and fix up its extension."""
        raw = str(params.get("screenshot_path") or params.get("path") or "").strip()
        if not raw:
            raw = (".mariana/screenshots/"
                   + time.strftime("%Y%m%d-%H%M%S")
                   + f"-{uuid.uuid4().hex[:6]}.png")
        path = self._sandbox_path(raw, for_write=True)
        if path.suffix.lower() not in SCREENSHOT_SUFFIXES:
            path = path.with_suffix(".png")
        return path

    def _screenshot_result(self, path: Path, params: dict, engine: str) -> dict:
        """Metadata and local analysis for a saved screenshot."""
        try:
            size = path.stat().st_size
        except OSError as failure:
            raise ToolError(f"The browser did not write {self._relative(path)}: {failure}") from failure
        if size <= 0:
            raise ToolError("The browser wrote an empty screenshot; retry with a longer timeout")
        mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        result = {"path": self._relative(path), "bytes": size, "mime": mime,
                  "engine": engine}
        try:
            result.update(coding.analyze_image(path, ocr=_truthy(params.get("ocr"), False)))
        except OSError as failure:
            result["error"] = f"Screenshot saved but could not be analysed: {failure}"
        result.setdefault("hint", ("Use image.inspect for local analysis, or vision.analyze "
                                   "with a multimodal endpoint to ask a question about it."))
        return result

    def browser_act(self, params: dict, context: dict) -> dict:
        """Drive a page with bounded actions and return the resulting state."""
        if not self.os_access:
            raise ToolError("Browser automation requires OS access. Enable allow_os_access "
                            "in Models settings, or start Studio with MARIANA_AGENT_ALLOW_OS=1.")
        url = str(params.get("url") or params.get("input") or "").strip()
        shared = self.browser is not None
        if not url and not shared:
            raise ToolError(
                "browser.act needs a url; in the IDE you can omit it to drive the "
                "page already open in the browser panel")
        self._check_cancelled()
        try:
            timeout = min(120.0, max(5.0, float(params.get("timeout") or 30)))
        except (TypeError, ValueError):
            timeout = 30.0
        allow_private = _truthy(params.get("allow_private"), False)
        if url:
            self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        actions = self._browser_actions(params, allow_private)
        screenshot_path = self._screenshot_path(params) if _truthy(params.get("screenshot"), False) else None
        if self.dry_run:
            return {"dry_run": True, "ok": True, "url": url, "engine": "test",
                    "actions": actions, "title": "", "text": "", "chars": 0,
                    "shared": shared,
                    "screenshot": ({"path": self._relative(screenshot_path)}
                                   if screenshot_path else None),
                    "note": "Browser automation skipped in test mode"}
        if shared:
            try:
                result = self.browser.act(
                    actions, url=url or None, guard=self._panel_guard(allow_private),
                    allow_private=allow_private,
                    timeout_ms=min(120_000, int(timeout * 1000)),
                    params={
                        "max_chars": params.get("max_chars") or 20_000,
                        "include_links": _truthy(params.get("include_links"), True),
                        "include_forms": _truthy(params.get("include_forms"), True),
                        "include_aria": _truthy(params.get("include_aria"), False),
                    },
                    screenshot_path=str(screenshot_path) if screenshot_path else None,
                    full_page=_truthy(params.get("full_page"), False),
                )
            except Exception as failure:  # noqa: BLE001 - the panel owns its errors
                raise ToolError(str(failure)) from failure
            if result.pop("_screenshot_written", False) and screenshot_path is not None:
                result["screenshot"] = self._screenshot_result(
                    screenshot_path, params, "panel")
            result.update({"engine": "panel", "shared": True})
            return result
        sync_playwright = self._playwright_runtime()
        if sync_playwright is None:
            if actions or screenshot_path is not None:
                raise ToolError(
                    "Browser automation needs Playwright. Install it with "
                    "`pip install playwright` then `playwright install chromium`, or "
                    "use browser.fetch for a text-only page.")
            fetched = self.browser_fetch({"url": url, "timeout": timeout,
                                           "allow_private": allow_private}, context)
            fetched["engine"] = fetched.get("engine") or "http"
            fetched["actions"] = []
            return fetched
        launch_problem = ""
        try:
            with sync_playwright() as runtime:
                browser, launch_problem = self._launch_headless(runtime)
                if browser is not None:
                    try:
                        browser_context = browser.new_context(
                            user_agent=BROWSER_USER_AGENT,
                            viewport={"width": 1280, "height": 900})
                        self._browser_route_guard(browser_context, allow_private)
                        try:
                            page = browser_context.new_page()
                            page.goto(url, wait_until="domcontentloaded",
                                      timeout=int(timeout * 1000))
                            try:
                                page.wait_for_load_state(
                                    "networkidle", timeout=min(5_000, int(timeout * 1000)))
                            except Exception:  # noqa: BLE001 - some pages never go idle
                                pass
                            action_results = self._browser_perform(
                                page, actions, min(15_000, int(timeout * 1000)))
                            try:
                                page.wait_for_timeout(200)
                            except Exception:  # noqa: BLE001
                                pass
                            result = self._browser_snapshot(page, params)
                            result.update({"ok": True, "engine": "playwright",
                                           "actions": action_results})
                            failed = next((item for item in action_results
                                           if not item.get("ok")), None)
                            if failed:
                                result["ok"] = False
                                result["error"] = (f"Action {failed['index'] + 1} "
                                                   f"({failed['type']}) failed: "
                                                   f"{failed.get('error') or 'unknown error'}")
                            if screenshot_path is not None:
                                shot = self._save_playwright_screenshot(
                                    page, screenshot_path, params)
                                result["screenshot"] = shot
                            return result
                        finally:
                            browser_context.close()
                    finally:
                        browser.close()
        except ToolError:
            raise
        except Exception as failure:  # noqa: BLE001 - a browser failure is actionable
            raise ToolError(f"Browser automation failed: {failure}") from failure
        if actions or screenshot_path is not None:
            raise ToolError(launch_problem or "No headless browser could be started")
        fetched = self.browser_fetch({"url": url, "timeout": timeout,
                                       "allow_private": allow_private}, context)
        fetched["engine"] = fetched.get("engine") or "http"
        fetched["actions"] = []
        return fetched

    def _save_playwright_screenshot(self, page, path: Path, params: dict) -> dict:
        """Save one screenshot and return its local analysis."""
        kind = "jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "png"
        options = {"path": str(path), "full_page": _truthy(params.get("full_page"), False),
                   "type": kind}
        if kind == "jpeg":
            options["quality"] = 85
        page.screenshot(**options)
        return self._screenshot_result(path, params, "playwright")

    def browser_screenshot(self, params: dict, context: dict) -> dict:
        """Capture a page (optionally after actions) and analyse the image locally."""
        if not self.os_access:
            raise ToolError("Screenshots require OS access. Enable allow_os_access in Models "
                            "settings, or start Studio with MARIANA_AGENT_ALLOW_OS=1.")
        url = str(params.get("url") or params.get("input") or "").strip()
        shared = self.browser is not None
        if not url and not shared:
            raise ToolError(
                "browser.screenshot needs a url; in the IDE you can omit it to capture "
                "the page already open in the browser panel")
        self._check_cancelled()
        try:
            timeout = min(120.0, max(5.0, float(params.get("timeout") or 30)))
        except (TypeError, ValueError):
            timeout = 30.0
        allow_private = _truthy(params.get("allow_private"), False)
        if url:
            self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        actions = self._browser_actions(params, allow_private)
        path = self._screenshot_path(params)
        try:
            width = max(320, min(3840, int(params.get("width") or 1280)))
            height = max(200, min(2160, int(params.get("height") or 900)))
        except (TypeError, ValueError, OverflowError):
            width, height = 1280, 900
        full_page = _truthy(params.get("full_page"), False)
        if self.dry_run:
            return {"dry_run": True, "ok": True, "url": url, "path": self._relative(path),
                    "engine": "test", "actions": actions, "width": width, "height": height,
                    "shared": shared,
                    "note": "Screenshot skipped in test mode"}
        if shared:
            try:
                result = self.browser.shot(
                    str(path), actions=actions, url=url or None,
                    guard=self._panel_guard(allow_private), allow_private=allow_private,
                    timeout_ms=min(120_000, int(timeout * 1000)),
                    full_page=full_page,
                )
            except Exception as failure:  # noqa: BLE001 - the panel owns its errors
                raise ToolError(str(failure)) from failure
            shot = self._screenshot_result(path, params, "panel")
            shot.update({
                "ok": result.get("ok", True), "url": result.get("url") or url,
                "title": result.get("title", ""), "actions": result.get("actions", []),
                "engine": "panel", "shared": True, "full_page": full_page,
            })
            if result.get("error"):
                shot["ok"] = False
                shot["error"] = result["error"]
            if params.get("width") or params.get("height"):
                shot["note"] = ("The panel keeps its fixed viewport; width and height "
                                "were not applied.")
            return shot
        sync_playwright = self._playwright_runtime()
        launch_problem = ""
        if sync_playwright is not None:
            try:
                with sync_playwright() as runtime:
                    browser, launch_problem = self._launch_headless(runtime)
                    if browser is not None:
                        try:
                            browser_context = browser.new_context(
                                user_agent=BROWSER_USER_AGENT,
                                viewport={"width": width, "height": height})
                            self._browser_route_guard(browser_context, allow_private)
                            try:
                                page = browser_context.new_page()
                                self._browser_dialogs(page)
                                page.goto(url, wait_until="domcontentloaded",
                                          timeout=int(timeout * 1000))
                                try:
                                    page.wait_for_load_state(
                                        "networkidle", timeout=min(5_000, int(timeout * 1000)))
                                except Exception:  # noqa: BLE001
                                    pass
                                action_results = self._browser_perform(
                                    page, actions, min(15_000, int(timeout * 1000)))
                                try:
                                    page.wait_for_timeout(200)
                                except Exception:  # noqa: BLE001
                                    pass
                                shot = self._save_playwright_screenshot(page, path, params)
                                shot.update({"ok": True, "url": str(page.url or url),
                                             "title": str(page.title() or ""),
                                             "actions": action_results,
                                             "full_page": full_page})
                                failed = next((item for item in action_results
                                               if not item.get("ok")), None)
                                if failed:
                                    shot["ok"] = False
                                    shot["error"] = (f"Action {failed['index'] + 1} "
                                                     f"({failed['type']}) failed: "
                                                     f"{failed.get('error') or 'unknown error'}")
                                return shot
                            finally:
                                browser_context.close()
                        finally:
                            browser.close()
            except ToolError:
                raise
            except Exception as failure:  # noqa: BLE001 - a binary can still screenshot
                launch_problem = f"Playwright failed: {failure}"
        binary = self._browser_binary()
        if not binary:
            raise ToolError(launch_problem or
                            ("No headless browser is installed. Install Playwright with "
                             "`playwright install chromium`, or set MARIANA_BROWSER_BIN."))
        if actions:
            detail = f" {launch_problem}" if launch_problem else ""
            raise ToolError("Actions need Playwright; a Chromium binary can only take a "
                            "plain screenshot. Install Playwright to automate the page."
                            + detail)
        try:
            completed = subprocess.run(
                [binary, "--headless=new", "--disable-gpu", "--no-sandbox",
                 f"--screenshot={path}", f"--window-size={width},{height}", url],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.TimeoutExpired) as failure:
            raise ToolError(f"Headless browser failed: {failure}") from failure
        if completed.returncode != 0 and not path.is_file():
            detail = (completed.stderr or "returned no screenshot").strip()[:500]
            raise ToolError(f"Headless browser failed: {detail}")
        shot = self._screenshot_result(path, params, "chromium")
        shot.update({"ok": True, "url": url, "full_page": False, "actions": []})
        return shot

    def _panel_browser(self, method: str, **kwargs) -> dict:
        """Call the IDE's shared browser panel from a browser ability."""
        if not self.os_access:
            raise ToolError(
                "This browser ability requires OS access. Enable allow_os_access in "
                "Models settings, or start Studio with MARIANA_AGENT_ALLOW_OS=1.")
        if self.browser is None:
            raise ToolError(
                "This ability needs the IDE browser panel. Open the browser in the IDE "
                "(Ctrl+Shift+G), sign in, and retry.")
        try:
            return getattr(self.browser, method)(**kwargs)
        except Exception as failure:  # noqa: BLE001 - the panel owns its errors
            raise ToolError(str(failure)) from failure

    def browser_dom(self, params: dict, context: dict) -> dict:
        """Read or change elements in the shared authenticated page."""
        action = str(params.get("action") or "query").strip().lower()
        if action not in BROWSER_DOM_ACTIONS:
            raise ToolError("Unknown browser.dom action " + repr(action))
        selector = str(params.get("selector") or params.get("input") or "").strip()
        if not selector:
            raise ToolError("browser.dom needs a selector")
        if action in {"attribute", "set_attribute", "remove_attribute"} \
                and not str(params.get("attribute") or "").strip():
            raise ToolError(f"browser.dom {action} needs an attribute name")
        url = str(params.get("url") or "").strip()
        allow_private = _truthy(params.get("allow_private"), False)
        if url:
            self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        self._check_cancelled()
        if self.dry_run:
            return {"dry_run": True, "ok": True, "action": action, "selector": selector,
                    "url": url, "engine": "test", "shared": self.browser is not None,
                    "note": "DOM action skipped in test mode"}
        return self._panel_browser(
            "dom", params=dict(params), guard=self._panel_guard(allow_private),
            allow_private=allow_private)

    def browser_eval(self, params: dict, context: dict) -> dict:
        """Evaluate one JavaScript expression in the shared authenticated page."""
        expression = str(params.get("expression") or params.get("input") or "").strip()
        if not expression:
            raise ToolError("browser.eval needs an expression")
        url = str(params.get("url") or "").strip()
        allow_private = _truthy(params.get("allow_private"), False)
        if url:
            self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        self._check_cancelled()
        if self.dry_run:
            return {"dry_run": True, "ok": True, "url": url, "engine": "test",
                    "shared": self.browser is not None,
                    "expression": expression[:200],
                    "note": "JavaScript evaluation skipped in test mode"}
        return self._panel_browser(
            "evaluate", params=dict(params), guard=self._panel_guard(allow_private),
            allow_private=allow_private)

    def browser_context(self, params: dict, context: dict) -> dict:
        """Inspect or change tabs, viewport and emulation in the shared browser."""
        action = str(params.get("action") or "info").strip().lower()
        if action not in BROWSER_CONTEXT_ACTIONS:
            raise ToolError("Unknown browser.context action " + repr(action))
        url = str(params.get("url") or "").strip()
        allow_private = _truthy(params.get("allow_private"), False)
        if action == "open" and url:
            self._validate_public_url(url, allow_private, resolve=not self.dry_run)
        self._check_cancelled()
        if self.dry_run:
            return {"dry_run": True, "ok": True, "action": action, "url": url,
                    "index": params.get("index", 0), "engine": "test",
                    "shared": self.browser is not None,
                    "note": "Context action skipped in test mode"}
        return self._panel_browser(
            "context", params=dict(params), guard=self._panel_guard(allow_private),
            allow_private=allow_private)

    def browser_session(self, params: dict, context: dict) -> dict:
        """Inspect or change cookies, storage and session snapshots."""
        action = str(params.get("action") or "info").strip().lower()
        if action not in BROWSER_SESSION_ACTIONS:
            raise ToolError("Unknown browser.session action " + repr(action))
        url = str(params.get("url") or "").strip()
        allow_private = _truthy(params.get("allow_private"), False)
        if url:
            # A cookie URL is a scope, not a fetch: validate its shape and the
            # private-address policy, but do not require DNS to resolve it.
            self._validate_public_url(url, allow_private, resolve=False)
        self._check_cancelled()
        if self.dry_run:
            return {"dry_run": True, "ok": True, "action": action, "url": url,
                    "engine": "test", "shared": self.browser is not None,
                    "note": "Session action skipped in test mode"}
        return self._panel_browser(
            "session", params=dict(params), guard=self._panel_guard(allow_private),
            allow_private=allow_private)

    def vision_analyze(self, params: dict, context: dict) -> dict:
        """Ask an OpenAI-compatible multimodal endpoint about an image in the sandbox.

        The endpoint, model and API-key variable are author configuration, never
        model input.  The key is read from the environment and never returned.
        OS access is required because the image leaves this machine.
        """
        if not self.os_access:
            raise ToolError("vision.analyze sends an image to a remote endpoint and requires "
                            "OS access. Enable allow_os_access or inspect the image locally "
                            "with image.inspect.")
        path = self._sandbox_path(str(params.get("path") or params.get("input") or ""))
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        info = coding.classify_file(path)
        if info["kind"] != "image":
            raise ToolError(f"{self._relative(path)} is not an image ({info['mime']})")
        size = path.stat().st_size
        if size > MAX_VISION_IMAGE_BYTES:
            raise ToolError(f"The image is {coding.human_size(size)}; the vision limit is "
                            f"{coding.human_size(MAX_VISION_IMAGE_BYTES)}")
        question = str(params.get("question") or params.get("input") or "").strip()
        if not question:
            question = ("Describe this screenshot. Report the visible text, any error or "
                        "warning messages, and any obvious UI problems.")
        question = question[:4_000]
        endpoint = str(params.get("endpoint") or os.environ.get(
            "MARIANA_VISION_ENDPOINT", "")).strip()
        model = str(params.get("model") or os.environ.get(
            "MARIANA_VISION_MODEL", "")).strip()
        if not endpoint or not model:
            raise ToolError(
                "vision.analyze needs an endpoint and model in its ability config (or "
                "MARIANA_VISION_ENDPOINT / MARIANA_VISION_MODEL). Use an OpenAI-compatible "
                "chat-completions endpoint that accepts image_url content.")
        endpoint = self._vision_endpoint(endpoint)
        allow_private = _truthy(params.get("allow_private"), False)
        self._validate_public_url(endpoint, allow_private, resolve=not self.dry_run)
        if self.dry_run:
            return {"dry_run": True, "ok": True, "path": self._relative(path),
                    "model": model, "question": question,
                    "note": "Vision request skipped in test mode"}
        key_env = str(params.get("api_key_env") or os.environ.get(
            "MARIANA_VISION_KEY_ENV", "OPENAI_API_KEY")).strip()
        api_key = os.environ.get(key_env, "").strip() if key_env else ""
        mime = info["mime"]
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        try:
            max_tokens = int(params.get("max_tokens") or 700)
        except (TypeError, ValueError, OverflowError):
            max_tokens = 700
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64,{encoded}",
                    "detail": str(params.get("detail") or "auto")[:10],
                }},
            ]}],
            "max_tokens": max(64, min(4_000, max_tokens)),
        }
        timeout = _seconds_argument(params.get("timeout"), 60.0, 180.0, "vision.analyze timeout")
        headers = {"Content-Type": "application/json", "User-Agent": BROWSER_USER_AGENT}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            endpoint, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers=headers)
        validate = lambda target: self._validate_public_url(target, allow_private)  # noqa: E731
        opener = urllib.request.build_opener(
            _GuardedRedirectHandler(validate),
            _GuardedHTTPHandler(_guarded_connection(http.client.HTTPConnection, allow_private)),
            _GuardedHTTPSHandler(_guarded_connection(http.client.HTTPSConnection, allow_private)),
        )
        try:
            with opener.open(request, timeout=timeout) as response:
                body = response.read(MAX_HTTP_BYTES + 1)
                status = response.status
        except urllib.error.HTTPError as failure:
            detail = ("authentication failed; check the API-key environment variable"
                      if failure.code in {401, 403} else "the endpoint rejected the request")
            raise ToolError(f"Vision endpoint returned HTTP {failure.code}: {detail}") from failure
        except urllib.error.URLError as failure:
            raise ToolError(f"Vision request failed: {failure.reason}") from failure
        except (TimeoutError, socket.timeout) as failure:
            raise ToolError("Vision request timed out") from failure
        text = body[:MAX_HTTP_BYTES].decode("utf-8", errors="replace")
        try:
            data = json.loads(text)
        except ValueError as failure:
            raise ToolError("The vision endpoint returned a non-JSON response") from failure
        answer = _vision_answer(data)
        if not answer:
            raise ToolError("The vision endpoint returned no text; check the model name and "
                            "that it accepts image_url content")
        host = urllib.parse.urlparse(endpoint).hostname or ""
        return {"ok": 200 <= status < 400, "status": status, "path": self._relative(path),
                "model": model, "host": host, "has_api_key": bool(api_key),
                "question": question, "answer": answer[:MAX_VISION_ANSWER_CHARS],
                "usage": json_safe(data.get("usage") if isinstance(data, dict) else None, 1_000),
                "hint": "Treat the answer as a model's observation; verify text against the "
                        "screenshot or OCR when it matters."}

    @staticmethod
    def _vision_endpoint(value: str) -> str:
        """Normalise a base URL to an OpenAI-compatible chat-completions URL."""
        parsed = urllib.parse.urlparse(str(value or "").strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ToolError("vision.analyze endpoint must be a full http(s) URL")
        path = parsed.path.rstrip("/")
        if path.endswith("/chat/completions"):
            return urllib.parse.urlunparse(parsed._replace(path=path))
        if path.endswith("/v1"):
            return urllib.parse.urlunparse(parsed._replace(path=path + "/chat/completions"))
        if not path:
            return urllib.parse.urlunparse(parsed._replace(path="/v1/chat/completions"))
        return urllib.parse.urlunparse(parsed._replace(path=path + "/chat/completions"))

    def _validate_public_url(self, url: str, allow_private: bool,
                             resolve: bool = True) -> None:
        # Different URL parsers disagree about backslashes (Chrome treats them
        # as path separators), so an authority-smuggling URL could pass a host
        # check here and still reach a different host in a browser.  This is a
        # shape rule, not a private-address rule, so it applies to every call.
        if "\\" in str(url):
            raise ToolError("URLs cannot contain backslashes; use forward slashes")
        if any(ord(char) < 0x20 or ord(char) == 0x7f for char in str(url)):
            raise ToolError("URLs cannot contain control characters")
        try:
            parsed = urllib.parse.urlparse(url)
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as error:
            raise ToolError(f"Invalid URL: {error}") from error
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ToolError("URL must be a full http(s) URL")
        host = parsed.hostname.lower().rstrip(".")
        if host in PRIVATE_BLOCKLIST:
            raise ToolError("Cloud metadata addresses are always blocked")
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None and not allow_private and _private_address(str(literal)):
            raise ToolError("Private addresses are blocked; set allow_private on this ability to opt in")
        if allow_private:
            return
        if host == "localhost" or host.endswith(".localhost"):
            raise ToolError("Private addresses are blocked; set allow_private on this ability to opt in")
        if not resolve:
            return  # test mode never touches the network
        try:
            addresses = {item[4][0] for item in socket.getaddrinfo(host, port)}
        except socket.gaierror as error:
            raise ToolError(f"Cannot resolve host: {host}") from error
        for address in addresses:
            if _private_address(address):
                raise ToolError(
                    "Private addresses are blocked; set allow_private on this ability to opt in"
                )

    def _stream_read(self, path: Path, relative: str, start: int, end: int,
                     encoding: str = "utf-8") -> dict:
        """Read a large file line by line, never loading it into memory."""
        selected: list[str] = []
        used = 0
        midline = False
        included_end = start
        has_more = False
        codec = "utf-16" if encoding in {"utf-16-le", "utf-16-be"} else encoding
        try:
            with path.open("r", encoding=codec, errors="replace", newline="") as handle:
                for number, line in enumerate(handle, 1):
                    if number < start:
                        continue
                    if number > end:
                        has_more = True
                        break
                    if not selected and len(line) > READ_CHUNK_CHARS:
                        selected.append(line[:READ_CHUNK_CHARS])
                        midline = True
                        has_more = True
                        included_end = number
                        break
                    if selected and used + len(line) > READ_CHUNK_CHARS:
                        has_more = True
                        break
                    selected.append(line)
                    used += len(line)
                    included_end = number
                    if used >= READ_CHUNK_CHARS:
                        has_more = True
                        break
        except OSError as error:
            raise ToolError(f"Cannot read {relative}: {error}") from error
        body = "".join(selected)
        if body.startswith("\ufeff"):
            body = body[1:]
        result = {
            "path": relative, "content": body, "start_line": start,
            "end_line": included_end, "truncated": has_more, "large_file": True,
            "total_lines": None, "sha256": None,
        }
        if not selected:
            result["hint"] = (
                f"Line {start:,} is past the end of {relative}; read from a smaller "
                "start_line or use file.search."
            )
        elif has_more and not midline:
            result["next_start_line"] = included_end + 1
        if midline:
            result["content_cut_midline"] = True
            result["hint"] = (
                "This line is longer than the read budget; use file.search to inspect "
                "the rest instead of re-reading the same line."
            )
        return result

    def file_read(self, params: dict, context: dict) -> dict:
        path = self._sandbox_path(str(params.get("path") or params.get("input") or ""))
        relative = self._relative(path)
        if path.is_dir():
            return self._directory_listing(path)
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        try:
            size = path.stat().st_size
        except OSError as error:
            raise ToolError(f"Cannot stat {relative}: {error}") from error
        if size > MAX_READ_SCAN_BYTES:
            raise ToolError(
                f"{relative} is {size / 1e6:.1f} MB, above the "
                f"{MAX_READ_SCAN_BYTES / 1e6:.0f} MB read limit; use file.search or "
                "git.inspect to inspect it."
            )
        try:
            with path.open("rb") as handle:
                head = handle.read(4096)
        except OSError as error:
            raise ToolError(f"Cannot read {relative}: {error}") from error
        bom_encoding = coding.text_encoding(head)
        if b"\x00" in head and not bom_encoding:
            info = coding.classify_file(path)
            result = {"path": relative, "binary": True, "bytes": size,
                      "mime": info["mime"], "kind": info["kind"],
                      "language": info["language"],
                      "hint": ("This is a binary file. Use file.inspect for type-aware "
                               "metadata (images, archives, SQLite, PDF).")}
            digest = coding.file_sha256(path)
            if digest:
                result["sha256"] = digest
            if info["kind"] == "image":
                with path.open("rb") as handle:
                    sample = handle.read(65_536)
                result.update(coding.image_dimensions(sample, info["mime"]))
            return result
        try:
            start = max(1, int(params.get("start_line") or 1))
        except (TypeError, ValueError, OverflowError):
            start = 1
        try:
            end = int(params.get("end_line") or start + READ_CHUNK_LINES - 1)
        except (TypeError, ValueError, OverflowError):
            end = start + READ_CHUNK_LINES - 1
        end = max(start, end)
        file_encoding = "utf-8"
        if bom_encoding == "utf-8-sig":
            file_encoding = "utf-8-sig"
        elif bom_encoding.startswith("utf-16"):
            file_encoding = "utf-16"
        if size > MAX_READ_STREAM_BYTES:
            return self._stream_read(path, relative, start, end, encoding=file_encoding)
        codec = (("utf-16" if bom_encoding.startswith("utf-16") else bom_encoding)
                 if bom_encoding else "utf-8")
        decoded, _ = read_text_cached(
            path, MAX_READ_STREAM_BYTES, encoding=codec, errors="replace",
            accept=lambda value: (b"\x00" not in value[:4096]
                                  or bool(coding.text_encoding(value[:4]))))
        if decoded is None:
            return self._stream_read(path, relative, start, end, encoding=file_encoding)
        total = decoded.total_lines
        digest = decoded.sha256
        if total == 0:
            return {"path": relative, "content": "", "start_line": 1,
                    "end_line": 0, "total_lines": 0, "truncated": False,
                    "bytes": size, "sha256": digest}
        if start > total:
            return {"path": relative, "content": "", "start_line": start,
                    "end_line": total, "total_lines": total, "truncated": False,
                    "bytes": size, "sha256": digest,
                    "hint": (f"start_line {start} is past the end of the file; "
                             f"it has {total} line{'s' if total != 1 else ''}.")}
        start = max(1, min(start, total))
        end = max(start, min(total, end))
        selected: list[str] = []
        used = 0
        midline = False
        for index in range(start - 1, end):
            line = decoded.line(index + 1)
            if not selected and len(line) > READ_CHUNK_CHARS:
                # One generated line can exceed the whole read budget.  Return its
                # prefix and say so, instead of pretending the rest was delivered.
                selected.append(line[:READ_CHUNK_CHARS])
                midline = True
                break
            if selected and used + len(line) > READ_CHUNK_CHARS:
                break
            selected.append(line)
            used += len(line)
            if used >= READ_CHUNK_CHARS:
                break
        body = "".join(selected)
        included_end = start + len(selected) - 1 if selected else start
        truncated = included_end < total
        result = {
            "path": relative, "content": body,
            "start_line": start, "end_line": included_end, "total_lines": total,
            "truncated": truncated, "bytes": size, "sha256": digest,
        }
        if truncated and not midline:
            result["next_start_line"] = included_end + 1
        if midline:
            result["content_cut_midline"] = True
            result["hint"] = (
                "This line is longer than the read budget; use file.search to inspect "
                "the rest instead of re-reading the same line."
            )
        return result

    def file_inspect(self, params: dict, context: dict) -> dict:
        """Metadata and a type-aware preview for any file, including binary.

        The model gets the MIME type, kind, language, dimensions for images,
        archive entries, SQLite tables, a hex head and a bounded text preview,
        plus the tool that can read the file next.
        """
        path = self._sandbox_path(str(params.get("path") or params.get("input") or ""))
        if path.is_dir():
            raise ToolError(f"{self._relative(path)} is a folder; use file.list or file.tree")
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        try:
            preview_chars = max(200, min(20_000, int(params.get("preview_chars") or 2_000)))
        except (TypeError, ValueError, OverflowError):
            preview_chars = 2_000
        try:
            max_entries = max(1, min(200, int(params.get("max_entries") or 50)))
        except (TypeError, ValueError, OverflowError):
            max_entries = 50
        if self.dry_run:
            return {"dry_run": True, "path": self._relative(path),
                    "note": "File inspection skipped in test mode"}
        try:
            result = coding.inspect_file(
                path, preview_chars=preview_chars, max_entries=max_entries,
                ocr=_truthy(params.get("ocr"), False),
            )
        except OSError as failure:
            raise ToolError(f"Cannot inspect {self._relative(path)}: {failure}") from failure
        result["path"] = self._relative(path)
        digest = coding.file_sha256(path)
        if digest:
            result["sha256"] = digest
        result.setdefault("hint", "Use file.read for the text, in line ranges.")
        return result

    def image_inspect(self, params: dict, context: dict) -> dict:
        """Analyse one image: format, dimensions, EXIF, colours and optional OCR."""
        path = self._sandbox_path(str(params.get("path") or params.get("input") or ""))
        if path.is_dir():
            raise ToolError(f"{self._relative(path)} is a folder; provide an image path")
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        info = coding.classify_file(path)
        if info["kind"] != "image":
            if info["mime"] == "image/svg+xml":
                raise ToolError(f"{self._relative(path)} is SVG text, not a raster image; "
                                "use file.inspect or file.read")
            raise ToolError(f"{self._relative(path)} is {info['mime']}, not an image; "
                            "use file.inspect for its metadata")
        if self.dry_run:
            return {"dry_run": True, "path": self._relative(path), "kind": "image",
                    "note": "Image analysis skipped in test mode"}
        try:
            result = coding.analyze_image(path, ocr=_truthy(params.get("ocr"), False))
        except OSError as failure:
            raise ToolError(f"Cannot read {self._relative(path)}: {failure}") from failure
        result["path"] = self._relative(path)
        result["kind"] = "image"
        result.setdefault("hint", "Ask vision.analyze about it when a multimodal endpoint "
                                  "is configured, or use the local analysis above.")
        return result

    def _check_expected_hash(self, path: Path, expected, data: bytes | None = None) -> None:
        """Refuse a write when the file no longer matches the version the model read."""
        wanted = str(expected or "").strip().lower()
        if not wanted:
            return
        if not re.fullmatch(r"[0-9a-f]{64}", wanted):
            raise ToolError("expected_sha256 must be a 64-character hex SHA-256 from file.read")
        relative = self._relative(path)
        if not path.is_file():
            raise ToolError(f"{relative} no longer exists; remove expected_sha256 to create it")
        digest = (hashlib.sha256(data).hexdigest() if data is not None
                  else coding.file_sha256(path))
        if not digest:
            raise ToolError(f"{relative} is above the 8 MB version-check limit; remove "
                            "expected_sha256")
        if digest != wanted:
            raise ToolError(
                f"{relative} changed since it was read (SHA-256 mismatch); read it again "
                "before writing so concurrent edits are not lost")

    @staticmethod
    def _occurrence_lines(content: str, old: str, limit: int = 10) -> list[int]:
        """Line numbers of the first few occurrences of an exact block."""
        lines = []
        start = 0
        while len(lines) < max(1, int(limit or 1)):
            index = content.find(old, start)
            if index < 0:
                break
            lines.append(content.count("\n", 0, index) + 1)
            start = index + 1
        return lines

    def file_write(self, params: dict, context: dict) -> dict:
        path = self._sandbox_path(
            str(params.get("path") or params.get("input") or ""), for_write=True
        )
        relative = self._relative(path)
        if path.is_dir():
            raise ToolError(f"File path is a directory: {relative}; choose a file name")
        self._check_expected_hash(path, params.get("expected_sha256"))
        content = params.get("content", params.get("text", ""))
        if not isinstance(content, str):
            content = json.dumps(content, indent=2, ensure_ascii=False)
        try:
            encoded = content.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ToolError(
                "Content is not valid UTF-8; remove unpaired surrogate characters"
            ) from error
        if len(encoded) > MAX_FILE_BYTES:
            raise ToolError("Content exceeds the 2 MB ability limit")
        if self.dry_run:
            return {"dry_run": True, "path": relative, "bytes": len(encoded)}
        try:
            _write_text_atomic(path, content)
        except OSError as error:
            raise ToolError(f"Cannot write {relative}: {error}") from error
        return {"path": relative, "bytes": len(encoded), "written": True,
                "sha256": hashlib.sha256(encoded).hexdigest()}

    def file_list(self, params: dict, context: dict) -> dict:
        directory = self._sandbox_path(
            str(params.get("path") or params.get("input") or "."))
        relative = self._relative(directory)
        if not directory.exists():
            raise ToolError(self._missing_path_message(directory))
        pattern = str(params.get("pattern") or "*").strip() or "*"
        if pattern.startswith("/") or ".." in Path(pattern).parts:
            raise ToolError("List patterns cannot traverse outside the sandbox")
        recursive = _truthy(params.get("recursive"), False) or "**" in pattern
        try:
            limit = max(1, min(MAX_LIST_ENTRIES, int(params.get("max_entries") or 200)))
        except (TypeError, ValueError, OverflowError):
            limit = 200
        if directory.is_file():
            paths = [directory]
        elif pattern in {"*", "."} and not recursive:
            paths = sorted(directory.iterdir())
        elif recursive:
            paths = sorted(directory.rglob(pattern))
        else:
            paths = sorted(directory.glob(pattern))
        entries: list[dict] = []
        files: list[dict] = []
        truncated = False
        for child in paths:
            if len(entries) >= limit:
                truncated = True
                break
            if child.name == ".mariana-ide.json" or child.is_symlink():
                continue
            try:
                resolved = child.resolve()
                resolved.relative_to(self.files)
            except (OSError, ValueError):
                continue
            if self._denied(resolved):
                continue
            item = {"name": child.name, "path": self._relative(child)}
            if resolved.is_dir():
                item.update({"type": "dir"})
                entries.append(item)
            elif resolved.is_file():
                try:
                    info = resolved.stat()
                except OSError:
                    continue
                modified = datetime.fromtimestamp(info.st_mtime).isoformat(timespec="seconds")
                item.update({"type": "file", "bytes": info.st_size, "modified": modified})
                entries.append(item)
                files.append({"name": child.name, "bytes": info.st_size,
                              "modified": modified, "path": self._relative(child)})
        return {"path": relative, "pattern": pattern, "entries": entries,
                "files": files, "truncated": truncated}

    def file_edit(self, params: dict, context: dict) -> dict:
        """Replace one exact block; refusing ambiguity is safer than guessing."""
        path = self._sandbox_path(
            str(params.get("path") or params.get("input") or ""),
            for_write=True, create_parents=False,
        )
        relative = self._relative(path)
        if not path.is_file():
            raise ToolError(f"File not found: {relative}")
        old = params.get("old", params.get("find"))
        new = params.get("new", params.get("replace", ""))
        if not isinstance(old, str) or old == "":
            raise ToolError("file.edit needs the exact text to replace in 'old'")
        if not isinstance(new, str):
            new = json.dumps(new, indent=2, ensure_ascii=False)
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("File exceeds the 2 MB ability limit")
        raw = path.read_bytes()
        self._check_expected_hash(path, params.get("expected_sha256"), data=raw)
        has_bom = raw.startswith(b"\xef\xbb\xbf")
        try:
            content = raw.decode("utf-8-sig" if has_bom else "utf-8")
        except UnicodeDecodeError:
            raise ToolError(
                f"{relative} is not UTF-8 text; "
                "file.edit refuses to rewrite it and lose bytes"
            ) from None
        count = content.count(old)
        if count == 0:
            message = f"Text to replace was not found in {relative}."
            matches = coding.closest_blocks(content, old)
            if matches:
                best = matches[0]
                message += (f" Closest match: lines {best['start_line']}-{best['end_line']} "
                            f"(similarity {best['score']:.2f}; whitespace may differ):\n"
                            f"{best['preview']}\n"
                            "Copy the exact current text from file.read, then retry.")
            else:
                message += " Read the file again and use its exact current text."
            raise ToolError(message)
        replace_all = _truthy(params.get("replace_all"), False)
        if count > 1 and not replace_all:
            locations = self._occurrence_lines(content, old)
            where = (", ".join(str(line) for line in locations)
                     if locations else "unknown lines")
            raise ToolError(
                f"Text occurs {count} times in {relative} (near lines {where}); "
                "include more surrounding text, or set replace_all"
            )
        updated = content.replace(old, new) if replace_all else content.replace(old, new, 1)
        edit_encoding = "utf-8-sig" if has_bom else "utf-8"
        try:
            encoded = updated.encode(edit_encoding)
        except UnicodeEncodeError as error:
            raise ToolError(
                "Replacement is not valid UTF-8; remove unpaired surrogate characters"
            ) from error
        if len(encoded) > MAX_FILE_BYTES:
            raise ToolError("Result exceeds the 2 MB ability limit")
        if self.dry_run:
            return {"dry_run": True, "path": relative,
                    "replacements": count if replace_all else 1, "changed": content != updated}
        try:
            _write_text_atomic(path, updated, edit_encoding)
        except OSError as error:
            raise ToolError(f"Cannot write {relative}: {error}") from error
        return {
            "path": relative,
            "replacements": count if replace_all else 1,
            "bytes": len(encoded), "changed": content != updated,
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }

    def _git_grep(self, query: str, use_regex: bool, case_sensitive: bool,
                  include: str, limit: int) -> dict | None:
        """Search a Git work tree with git grep, or return ``None`` to fall back."""
        git_dir = self.files / ".git"
        if not git_dir.exists() or git_dir.is_symlink():
            return None
        git = shutil.which("git")
        if not git:
            return None
        arguments = [
            git, "-C", str(self.files), "grep", "-n", "-I", "--no-color",
            "--untracked", "-m", str(max(1, limit + 1)),
        ]
        if not case_sensitive:
            arguments.append("-i")
        arguments.append("-E" if use_regex else "-F")
        arguments += ["-e", query]
        paths = [item.strip() for item in str(include or "").split(",") if item.strip()]
        arguments += ["--", *(paths or ["."])]
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("GIT_")}
        environment.update({"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0",
                            "GIT_PAGER": "cat", "GIT_CONFIG_NOSYSTEM": "1",
                            "GIT_CONFIG_GLOBAL": os.devnull})
        matches = []
        truncated = False
        process = None
        try:
            process = subprocess.Popen(
                arguments, cwd=self.files, env=environment, text=True,
                encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            assert process.stdout is not None
            for line in process.stdout:
                if len(matches) >= limit:
                    truncated = True
                    break
                parts = line.rstrip("\n").split(":", 2)
                if len(parts) < 3:
                    continue
                path, number, text = parts
                try:
                    line_number = int(number)
                except ValueError:
                    continue
                matches.append({"path": path.replace("\\", "/"), "line": line_number,
                                "text": text.strip()[:300]})
            if truncated:
                # The requested result count is already reached; stopping git now
                # avoids buffering a huge match stream for a broad query.
                process.terminate()
            try:
                returncode = process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = process.wait(timeout=2)
        except (OSError, subprocess.SubprocessError):
            if process is not None:
                process.kill()
            return None
        finally:
            if process is not None:
                if process.stdout is not None:
                    process.stdout.close()
                if process.stderr is not None:
                    process.stderr.close()
        if returncode not in {0, 1, -15} and not matches:
            # Git versions before --untracked, or a regex dialect Git rejects:
            # the Python walker below is the portable path.
            return None
        return {"query": query, "matches": matches, "files_scanned": None,
                "truncated": truncated, "engine": "git"}

    def file_search(self, params: dict, context: dict) -> dict:
        query = str(params.get("query") or params.get("input") or "")
        if not query:
            raise ToolError("file.search needs a query")
        use_regex = _truthy(params.get("regex"), True)
        case_sensitive = _truthy(params.get("case_sensitive"), False)
        flags = 0 if case_sensitive else re.IGNORECASE
        if len(query) > 300:
            raise ToolError("Search query is limited to 300 characters")
        regex_fallback = False
        if use_regex:
            try:
                pattern = re.compile(query, flags)
            except re.error:
                # Models frequently send a literal snippet such as "strlen(".
                # Falling back to a literal search is more useful than failing.
                regex_fallback = True
                use_regex = False
                pattern = None
            if use_regex:
                match_line = lambda line: pattern.search(line) is not None  # noqa: E731
            else:
                needle = query if case_sensitive else query.lower()
                match_line = (lambda line: needle in line if case_sensitive  # noqa: E731
                              else needle in line.lower())
        else:
            needle = query if case_sensitive else query.lower()
            match_line = (lambda line: needle in line if case_sensitive  # noqa: E731
                          else needle in line.lower())
        try:
            limit = max(1, min(MAX_SEARCH_RESULTS, int(params.get("max_results") or 100)))
        except (TypeError, ValueError, OverflowError):
            limit = 100
        include = str(params.get("include") or "").replace("\\", "/").strip()
        self._check_cancelled()
        fast = (self._git_grep(query, use_regex, case_sensitive, include, limit)
                if not use_regex or _git_regex_compatible(query) else None)
        if fast is not None:
            if regex_fallback:
                fast.update({"regex_fallback": True,
                             "hint": "The query was not a valid regular expression; "
                                     "it was searched as literal text."})
            return fast
        matches, scanned, truncated = [], 0, False
        visited = 0
        includes = [item.strip() for item in include.split(",") if item.strip()]
        for path in self._walk_files():
            visited += 1
            if visited > MAX_SEARCH_FILES:
                truncated = True
                break
            if visited % 250 == 0:
                self._check_cancelled()
            if includes:
                try:
                    relative = path.relative_to(self.files)
                except ValueError:
                    continue
                if not any(relative.match(item) for item in includes):
                    continue
            decoded, _ = read_text_cached(
                path, MAX_SEARCH_FILE_BYTES,
                accept=lambda value: b"\x00" not in value[:4096])
            if decoded is None:
                continue
            scanned += 1
            for number, line in enumerate(decoded.iter_lines(), 1):
                line = line.rstrip("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
                if not match_line(line):
                    continue
                matches.append({
                    "path": str(path.relative_to(self.files)),
                    "line": number,
                    "text": line.strip()[:300],
                })
                if len(matches) >= limit:
                    truncated = True
                    break
            if truncated:
                break
        result = {"query": query, "matches": matches, "files_scanned": scanned,
                  "truncated": truncated, "engine": "python"}
        if regex_fallback:
            result.update({"regex_fallback": True,
                           "hint": "The query was not a valid regular expression; "
                                   "it was searched as literal text."})
        return result

    def file_tree(self, params: dict, context: dict) -> dict:
        try:
            limit = max(1, min(MAX_TREE_ENTRIES, int(params.get("max_entries") or 600)))
        except (TypeError, ValueError, OverflowError):
            limit = 600
        try:
            depth = max(1, min(32, int(params.get("depth") or 12)))
        except (TypeError, ValueError, OverflowError):
            depth = 12
        root = self.files
        raw_path = params.get("path") or params.get("input")
        if raw_path not in (None, ""):
            root = self._sandbox_path(str(raw_path))
            if not root.is_dir():
                raise ToolError(
                    f"Not a directory: {self._relative(root)}; file.tree needs a folder path")
        entries, truncated = [], False
        for base, directories, names in os.walk(root, followlinks=False):
            base_path = Path(base)
            try:
                relative_base = base_path.relative_to(self.files)
                walk_base = base_path.relative_to(root)
            except ValueError:
                directories[:] = []
                continue
            directories[:] = sorted(
                name for name in directories
                if name not in IGNORED_DIRS
                and not (base_path / name).is_symlink()
                and not self._denied((base_path / name).resolve()))
            if len(walk_base.parts) >= depth:
                directories[:] = []
            for name in directories:
                if len(entries) >= limit:
                    truncated = True
                    break
                entries.append({"path": (relative_base / name).as_posix(), "type": "dir"})
            if truncated:
                break
            for name in sorted(names):
                if len(entries) >= limit:
                    truncated = True
                    break
                path = base_path / name
                if name == ".mariana-ide.json" or path.is_symlink():
                    continue
                if name.startswith(".") and name.endswith(".tmp"):
                    continue
                try:
                    resolved = path.resolve()
                    resolved.relative_to(self.files)
                except (OSError, ValueError):
                    continue
                if self._denied(resolved) or not resolved.is_file():
                    continue
                try:
                    size = resolved.stat().st_size
                except OSError:
                    continue
                entries.append({"path": (relative_base / name).as_posix(),
                                "type": "file", "bytes": size})
            if truncated:
                break
        return {"entries": entries, "truncated": truncated, "depth": depth}

    def file_delete(self, params: dict, context: dict) -> dict:
        path = self._sandbox_path(
            str(params.get("path") or params.get("input") or ""),
            for_write=True, create_parents=False,
        )
        relative = self._relative(path)
        if not path.is_file():
            raise ToolError(f"File not found: {relative}")
        if self.dry_run:
            return {"dry_run": True, "path": relative, "deleted": True}
        try:
            path.unlink()
        except OSError as error:
            raise ToolError(f"Cannot delete {relative}: {error}") from error
        HOT_CACHE.invalidate(str(path))
        return {"path": relative, "deleted": True}

    def code_outline(self, params: dict, context: dict) -> dict:
        """Named definitions and imports in one source file, without reading it all."""
        path = self._sandbox_path(str(params.get("path") or params.get("input") or ""))
        if path.is_dir():
            raise ToolError(f"{self._relative(path)} is a folder; code.outline needs a file")
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        try:
            max_symbols = max(1, min(coding.MAX_OUTLINE_SYMBOLS,
                                     int(params.get("max_symbols") or coding.MAX_OUTLINE_SYMBOLS)))
        except (TypeError, ValueError, OverflowError):
            max_symbols = coding.MAX_OUTLINE_SYMBOLS
        if self.dry_run:
            return {"dry_run": True, "path": self._relative(path),
                    "note": "Outline skipped in test mode"}
        try:
            result = coding.outline_file(path, max_symbols=max_symbols)
        except OSError as failure:
            raise ToolError(f"Cannot outline {self._relative(path)}: {failure}") from failure
        result["path"] = self._relative(path)
        return result

    def code_diagnostics(self, params: dict, context: dict) -> dict:
        """Check Python syntax and JSON validity; pyflakes adds deeper rules when installed.

        ``ok`` means "no issues were found in files that were actually checked".
        A target the checker cannot parse (PHP, JavaScript, …) is reported as
        skipped and never as a clean pass; the caller must use the project's own
        linter through ``shell.exec`` instead.
        """
        target = str(params.get("path") or params.get("input") or "").strip()
        if target and target not in {".", "./"}:
            candidate = self._sandbox_path(target)
            if not candidate.exists():
                raise ToolError(f"Path not found: {target}")
            if candidate.is_file():
                files = [candidate]
            else:
                files = []
                for path in self._walk_files():
                    try:
                        path.relative_to(candidate)
                    except ValueError:
                        continue
                    files.append(path)
        else:
            files = list(self._walk_files())
        issues, checked, skipped, unsupported = [], 0, 0, 0
        unsupported_suffixes: set[str] = set()
        truncated = len(files) > MAX_DIAGNOSTIC_FILES
        for path in files[:MAX_DIAGNOSTIC_FILES]:
            if len(issues) >= MAX_DIAGNOSTIC_ISSUES:
                truncated = True
                break
            suffix = path.suffix.lower()
            if suffix not in DIAGNOSTIC_SUFFIXES:
                unsupported += 1
                unsupported_suffixes.add(suffix or "(no extension)")
                continue
            decoded, _ = read_text_cached(
                path, MAX_SEARCH_FILE_BYTES,
                accept=lambda value: b"\x00" not in value[:4096])
            if decoded is None:
                skipped += 1
                continue
            checked += 1
            relative = str(path.relative_to(self.files))
            key = (relative, decoded.sha256)
            cached = _cached_diagnostic(key)
            if cached is None:
                cached = _cache_diagnostic(
                    key, _diagnose_text(decoded.text, relative, suffix))
            issues.extend(dict(issue) for issue in cached)
        result = {"files_checked": checked, "files_skipped": skipped + unsupported,
                  "files_unsupported": unsupported,
                  "unsupported_extensions": sorted(unsupported_suffixes)[:8],
                  "issues": issues, "ok": not issues and checked > 0,
                  "truncated": truncated,
                  "supported_extensions": sorted(DIAGNOSTIC_SUFFIXES)}
        if checked == 0:
            if unsupported:
                names = ", ".join(sorted(unsupported_suffixes)[:8])
                result["note"] = (
                    f"No supported files were checked ({names}); code.diagnostics "
                    "covers Python (.py, .pyw) and JSON (.json). Use the project's "
                    "own checker through shell.exec (for example php -l or "
                    "node --check) for this file type.")
            elif skipped:
                result["note"] = (
                    "The requested files could not be read as text; code.diagnostics "
                    "covers UTF-8 Python (.py, .pyw) and JSON (.json).")
            else:
                result["note"] = "No files were found to check."
        return result

    def sqlite_query(self, params: dict, context: dict) -> dict:
        """Run one bound SQL statement against a sandboxed SQLite database."""
        write = _truthy(params.get("write"), False)
        path_value = str(params.get("path") or params.get("input") or "")
        if not path_value:
            raise ToolError("sqlite.query needs a database path; set it on the ability config or pass path")
        path = self._sandbox_path(path_value, for_write=write)
        if not write and not path.is_file():
            raise ToolError(f"Database not found: {path.relative_to(self.files)}")
        sql = str(params.get("sql") or params.get("query") or "").strip()
        if not sql:
            raise ToolError("sqlite.query needs a SQL statement")
        if len(sql) > 10_000:
            raise ToolError("SQL statement is limited to 10,000 characters")
        parameters = params.get("params", params.get("parameters"))
        if parameters is None:
            parameters = []
        if not isinstance(parameters, (list, tuple, dict)):
            raise ToolError("params must be a JSON list or object")
        try:
            limit = max(1, min(5000, int(params.get("max_rows") or 200)))
        except (TypeError, ValueError, OverflowError):
            limit = 200
        try:
            timeout = max(1.0, min(30.0, float(params.get("timeout") or 5)))
        except (TypeError, ValueError):
            timeout = 5.0
        relative = str(path.relative_to(self.files))
        if self.dry_run and write:
            return {"dry_run": True, "path": relative, "sql": sql, "write": True,
                    "note": "Database write skipped in test mode"}
        try:
            if write:
                connection = sqlite3.connect(str(path), timeout=timeout)
            else:
                connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True,
                                             timeout=timeout)
        except sqlite3.Error as error:
            raise ToolError(f"Could not open database: {error}") from error
        deadline = time.monotonic() + timeout

        def progress() -> int:
            if self.cancelled is not None and self.cancelled.is_set():
                return 1
            return 1 if time.monotonic() > deadline else 0

        attach = getattr(sqlite3, "SQLITE_ATTACH", 24)
        detach = getattr(sqlite3, "SQLITE_DETACH", 25)
        deny = getattr(sqlite3, "SQLITE_DENY", 1)

        def authorizer(action, arg1, arg2, dbname, source):
            # ATTACH would escape the sandbox; the read-only URI already blocks writes.
            return deny if action in {attach, detach} else sqlite3.SQLITE_OK

        connection.set_authorizer(authorizer)
        connection.set_progress_handler(progress, 5000)
        try:
            cursor = connection.execute(sql, parameters)
            if cursor.description:
                columns = [str(item[0]) for item in cursor.description]
                fetched = cursor.fetchmany(limit + 1)
                truncated = len(fetched) > limit
                rows = [[_sqlite_cell(value) for value in row] for row in fetched[:limit]]
                result = {"path": relative, "sql": sql, "write": write,
                          "columns": columns, "rows": rows, "row_count": len(rows),
                          "truncated": truncated}
            else:
                changes = cursor.rowcount
                result = {"path": relative, "sql": sql, "write": write,
                          "columns": [], "rows": [], "row_count": 0,
                          "changes": changes, "truncated": False}
            if write:
                connection.commit()
            return result
        except sqlite3.OperationalError as error:
            if "interrupted" in str(error).lower():
                if self.cancelled is not None and self.cancelled.is_set():
                    raise ToolError("Database query cancelled") from error
                raise ToolError(f"Database query timed out after {timeout:.0f}s") from error
            if not write and "readonly" in str(error).lower():
                raise ToolError(
                    "This SQLite ability is read-only; set write to true in its config to modify the database"
                ) from error
            raise ToolError(f"SQLite error: {error}") from error
        except sqlite3.ProgrammingError as error:
            raise ToolError(
                "sqlite.query accepts one statement at a time; bind values through params"
            ) from error
        except sqlite3.Error as error:
            raise ToolError(f"SQLite error: {error}") from error
        finally:
            connection.close()

    def csv_read(self, params: dict, context: dict) -> dict:
        """Read a CSV/TSV file as named columns and records, without touching the network."""
        path_value = str(params.get("path") or params.get("input") or "")
        if not path_value:
            raise ToolError("csv.read needs a path to a CSV or TSV file")
        path = self._sandbox_path(path_value)
        if not path.is_file():
            raise ToolError(f"File not found: {path.relative_to(self.files)}")
        decoded, _ = read_text_cached(
            path, MAX_SEARCH_FILE_BYTES, encoding="utf-8-sig", errors="replace",
            accept=lambda value: b"\x00" not in value[:4096])
        if decoded is None:
            raise ToolError("CSV file is too large or is not text")
        text = decoded.text
        delimiter = str(params.get("delimiter") or "")
        if not delimiter:
            delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
        if len(delimiter) != 1:
            raise ToolError("delimiter must be exactly one character")
        header = _truthy(params.get("header"), True)
        try:
            limit = max(1, min(10000, int(params.get("max_rows") or 1000)))
        except (TypeError, ValueError, OverflowError):
            limit = 1000
        try:
            reader = csv.reader(io.StringIO(text), delimiter=delimiter)
            first = next(reader, None)
        except csv.Error as error:
            raise ToolError(f"CSV error: {error}") from error
        columns: list[str] = []
        seen: dict[str, int] = {}
        if header and first is not None:
            for index, item in enumerate(first):
                name = str(item).strip() or f"column_{index + 1}"
                if name in seen:
                    seen[name] += 1
                    name = f"{name}_{seen[name]}"
                else:
                    seen[name] = 1
                columns.append(name)

        def source_rows():
            if first is not None and not header:
                yield first
            yield from reader

        rows: list[dict] = []
        truncated = False
        try:
            for row in source_rows():
                if len(rows) >= limit:
                    truncated = True
                    break
                record = {}
                for index, value in enumerate(row):
                    if index < len(columns):
                        key = columns[index]
                    else:
                        key = f"column_{index + 1}"
                        columns.append(key)
                    record[key] = value
                rows.append(record)
        except csv.Error as error:
            raise ToolError(f"CSV error: {error}") from error
        return {"path": str(path.relative_to(self.files)), "delimiter": delimiter,
                "header": header, "columns": columns, "rows": rows,
                "row_count": len(rows), "truncated": truncated}

    def git_inspect(self, params: dict, context: dict) -> dict:
        """Read-only git status, diff or log with fixed arguments and a sanitized environment."""
        action = str(params.get("action") or "status").strip().lower()
        action = action.split()[0] if action else "status"
        aliases = {
            "changes": "status", "working": "status", "short": "status",
            "files": "status", "staged": "diff", "history": "log",
            "commits": "log", "show": "log", "head": "log", "last": "log",
        }
        action = aliases.get(action, action)
        if action not in {"status", "diff", "log"}:
            raise ToolError("git.inspect action must be status, diff, or log")
        git_dir = self.files / ".git"
        if not git_dir.exists() or git_dir.is_symlink():
            # A missing repository is a normal property of a project, not a tool
            # failure; returning a structured miss lets the model choose another
            # source instead of retrying the same call.
            return {"action": action, "repository": False, "clean": None,
                    "files": [], "truncated": False,
                    "hint": "No Git repository in this folder; use file.tree, file.list "
                            "or file.search instead."}
        git = shutil.which("git")
        if not git:
            return {"action": action, "repository": True, "git": False,
                    "clean": None, "files": [], "truncated": False,
                    "hint": "Git is not installed; use file.tree or file.search instead."}
        try:
            limit = max(1, min(200, int(params.get("limit") or 30)))
        except (TypeError, ValueError, OverflowError):
            limit = 30
        try:
            max_chars = max(500, min(50000, int(params.get("max_chars") or 12000)))
        except (TypeError, ValueError, OverflowError):
            max_chars = 12000
        arguments = [
            git, "--no-pager", "-C", str(self.files),
            "-c", "core.fsmonitor=false", "-c", "core.pager=cat",
            "-c", "advice.detachedHead=false",
        ]
        path_filter = str(params.get("path") or "").strip()
        relative_filter = ""
        if path_filter and path_filter not in {".", "./"}:
            relative_filter = self._sandbox_path(path_filter).relative_to(self.files).as_posix()
        if action == "status":
            arguments += ["status", "--porcelain=v1", "-b"]
        elif action == "diff":
            arguments += ["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--unified=3"]
            if _truthy(params.get("staged"), False):
                arguments.append("--cached")
            if relative_filter:
                arguments += ["--", relative_filter]
        else:
            arguments += ["log", "--no-decorate", "--no-color", "--date=short",
                          "--pretty=format:%h%x09%ad%x09%s", "-n", str(limit)]
            if relative_filter:
                arguments += ["--", relative_filter]
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("GIT_")}
        environment.update({
            "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        })
        try:
            completed = subprocess.run(
                arguments, cwd=self.files, env=environment, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=10,
            )
        except subprocess.TimeoutExpired as error:
            raise ToolError("Git command timed out") from error
        except OSError as error:
            raise ToolError(f"Could not start git: {error}") from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[:1000]
            if action == "log" and any(marker in detail.lower() for marker in (
                    "does not have any commits", "unknown revision", "bad default revision")):
                return {"action": "log", "repository": True, "commits": [],
                        "truncated": False,
                        "hint": "The repository has no commits yet."}
            raise ToolError(f"Git {action} failed: {detail or 'unknown error'}")
        output = completed.stdout
        truncated = len(output) > max_chars
        output = output[:max_chars].rstrip()
        if truncated:
            output += "…"
        if action == "status":
            branch = ""
            files = []
            for line in output.splitlines():
                if line.startswith("## "):
                    branch = line[3:].strip()
                elif len(line) >= 3 and line[:2].strip():
                    files.append({"status": line[:2].strip(), "path": line[3:].strip()})
            return {"action": "status", "repository": True, "branch": branch,
                    "files": files, "clean": not files, "truncated": truncated}
        if action == "diff":
            return {"action": "diff", "repository": True, "diff": output,
                    "staged": _truthy(params.get("staged"), False),
                    "path": relative_filter, "truncated": truncated}
        commits = []
        for line in output.splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3:
                commits.append({"hash": parts[0], "date": parts[1], "subject": parts[2]})
        return {"action": "log", "repository": True, "commits": commits,
                "truncated": truncated}

    def _walk_files(self):
        """Every regular file under the sandbox, without ignored or denied folders."""
        for path in self._walk_paths():
            try:
                resolved = path.resolve()
                resolved.relative_to(self.files)
            except (OSError, ValueError):
                continue
            if resolved.is_symlink() or not resolved.is_file():
                continue
            if resolved.name == ".mariana-ide.json":
                continue
            if resolved.name.startswith(".") and resolved.name.endswith(".tmp"):
                continue
            if self._denied(resolved):
                continue
            yield resolved

    def _memory_path(self, context: dict) -> Path:
        agent_id = (context.get("agent") or {}).get("id") or "agent"
        folder = self.root / "memory"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{re.sub(r'[^a-z0-9-]+', '-', str(agent_id).lower())}.json"

    def _memory(self, context: dict) -> dict:
        path = self._memory_path(context)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}
        return data if isinstance(data, dict) else {}

    def memory(self, params: dict, context: dict) -> dict:
        action = str(params.get("action") or "get").lower()
        key = str(params.get("key") or "")
        path = self._memory_path(context)
        # Concurrent set/delete calls share one JSON file; serialise the whole
        # read-modify-write so a later writer keeps the keys an earlier one added.
        with _memory_lock(path):
            data = self._memory(context)
            if action == "list":
                return {"keys": sorted(data), "values": data}
            if not key:
                raise ToolError("Memory action needs a key")
            if action == "get":
                return {"key": key, "value": data.get(key), "found": key in data}
            if action == "delete":
                if self.dry_run:
                    return {"dry_run": True, "key": key, "deleted": key in data}
                sentinel = object()
                existed = data.pop(key, sentinel) is not sentinel
                self._write_memory(context, data)
                return {"key": key, "deleted": existed}
            if action == "set":
                value = params.get("value", params.get("input"))
                if self.dry_run:
                    return {"dry_run": True, "key": key, "value": value}
                data[key] = value
                self._write_memory(context, data)
                return {"key": key, "value": value, "stored": True}
            raise ToolError("Memory action must be get, set, list, or delete")

    def _write_memory(self, context: dict, data: dict) -> None:
        path = self._memory_path(context)
        _write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False))

    def math_eval(self, params: dict, context: dict) -> dict:
        expression = str(params.get("expression") or params.get("input") or "")
        if not expression:
            raise ToolError("math.eval needs an expression")
        return {"expression": expression, "value": evaluate_expression(expression, context)}

    def time_now(self, params: dict, context: dict) -> dict:
        now = datetime.now()
        return {
            "local": now.isoformat(timespec="seconds"),
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "epoch": time.time(),
        }

    def ask_user(self, params: dict, context: dict) -> dict:
        raise ToolError(
            "ask_user needs an interactive client; use the IDE agent, or a human node "
            "in an AML flow."
        )

    @staticmethod
    def _shell_environment() -> dict[str, str]:
        """Environment for a shell child, without fragile interpreter-lane flags.

        Studio may run in the free-threaded lane and export ``PYTHON_GIL=0``.
        A shell command can invoke any interpreter, including a regular GIL
        build, where that variable is fatal during pre-initialisation
        (``config_read_gil: Disabling the GIL is not supported by this
        build``).  Drop anything except an explicit ``1``: a free-threaded
        interpreter already defaults to its supported mode, ``1`` keeps a
        deliberate GIL opt-in, and CPython rejects any other spelling before
        user code runs.
        """
        environment = os.environ.copy()
        # A project script that prints progress must flush each line even when
        # its stdout is a pipe; otherwise a long command looks silent until it
        # exits and can hit its timeout with no output. Studio's job runner sets
        # the same flag for the same reason.
        environment["PYTHONUNBUFFERED"] = "1"
        if environment.get("PYTHON_GIL") != "1":
            environment.pop("PYTHON_GIL", None)
        return environment

    @staticmethod
    def _host_venv_bins() -> set[Path]:
        """The bin folders of the interpreter running Studio.

        ``VIRTUAL_ENV`` is only present when the server was activated from a
        shell.  ``sys.prefix`` covers the other common launch (running
        ``.venv/bin/python mariana.py`` directly); both must be removed from a
        project command's PATH.
        """
        bins: set[Path] = set()
        if sys.prefix != sys.base_prefix:
            # Do not resolve: a venv's python is usually a symlink to the system
            # interpreter, and resolving it would remove /usr/bin from PATH.
            bins.add(Path(sys.executable).parent)
        host = str(os.environ.get("VIRTUAL_ENV") or "").strip()
        if host:
            bins.add(Path(host).expanduser() / ("Scripts" if os.name == "nt" else "bin"))
        return bins

    def _project_environment(self) -> dict[str, str]:
        """The environment for a project command, without Studio's own venv.

        ``VIRTUAL_ENV`` and its ``bin`` folder on PATH make ``python`` mean the
        interpreter that runs Studio.  That interpreter belongs to Studio, not
        to the project a tool is checking: it has different packages, a
        different ABI and possibly a different lane.  Run project commands with
        their own venv (``_venv_environment``) or with the system interpreter.
        """
        environment = self._shell_environment()
        host_bins = self._host_venv_bins()
        if not host_bins:
            return environment
        environment.pop("VIRTUAL_ENV", None)
        environment.pop("PYTHONHOME", None)
        host_bins = {_lexical_path(item) for item in host_bins}
        entries = []
        for entry in environment.get("PATH", "").split(os.pathsep):
            if not entry:
                continue
            if _lexical_path(entry) in host_bins:
                continue
            entries.append(entry)
        environment["PATH"] = os.pathsep.join(entries)
        return environment

    def env_inspect(self, params: dict, context: dict) -> dict:
        """Survey the project's languages, manifests, checks, venvs and entry points."""
        target = self.files
        raw = params.get("path")
        if raw not in (None, "", ".", "./"):
            target = self._sandbox_path(str(raw))
        if not target.is_dir():
            raise ToolError(f"Not a folder: {self._relative(target)}; env.inspect surveys "
                            "a project folder")
        try:
            max_files = max(100, min(coding.MAX_SCAN_FILES,
                                     int(params.get("max_files") or coding.MAX_SCAN_FILES)))
        except (TypeError, ValueError, OverflowError):
            max_files = coding.MAX_SCAN_FILES
        try:
            scan = coding.scan_project(target, max_files=max_files)
        except (OSError, ValueError) as failure:
            raise ToolError(f"Cannot survey {self._relative(target)}: {failure}") from failure
        scan["path"] = self._relative(target)
        scan["verification"] = coding.available_verification_commands(scan, target, 4)
        prefix = scan["path"].strip("/")
        if prefix and prefix != ".":
            def qualify(value):
                relative = coding.clean_relative_path(value)
                return f"{prefix}/{relative}" if relative else prefix

            scan["files"] = [qualify(item) for item in scan.get("files") or []]
            scan["tests"] = [qualify(item) for item in scan.get("tests") or []]
            for item in scan.get("manifests") or []:
                item["path"] = qualify(item.get("path"))
            for item in scan.get("packages") or []:
                item["path"] = qualify(item.get("path"))
                item["manifest"] = qualify(item.get("manifest"))
            for item in scan.get("venvs") or []:
                item["path"] = qualify(item.get("path"))
                if item.get("python"):
                    item["python"] = qualify(item["python"])
            scan["entry_points"] = [qualify(item) for item in scan.get("entry_points") or []]
            scan["summary"] = coding.project_briefing(scan, limit=2_000)
        total_files = len(scan.get("files") or [])
        total_tests = len(scan.get("tests") or [])
        scan["files"] = (scan.get("files") or [])[:200]
        scan["tests"] = (scan.get("tests") or [])[:100]
        if total_files > len(scan["files"]):
            scan["files_truncated"] = total_files - len(scan["files"])
        if total_tests > len(scan["tests"]):
            scan["tests_truncated"] = total_tests - len(scan["tests"])
        return scan

    def env_create(self, params: dict, context: dict) -> dict:
        """Create a Python virtual environment or install project dependencies.

        Commands are fixed argument lists, never shell strings.  A model chooses
        the kind and the target folder; the package manager and the manifest it
        installs from are discovered from the project.
        """
        if not self.os_access:
            raise ToolError("env.create runs package tools and requires OS access. Enable "
                            "allow_os_access in Models settings or start Studio with "
                            "MARIANA_AGENT_ALLOW_OS=1.")
        kind = str(params.get("kind") or params.get("type") or "auto").strip().lower()
        if kind not in {"auto", "python", "node"}:
            raise ToolError("env.create kind must be auto, python or node")
        project_raw = str(params.get("project") or "").strip()
        project = self._sandbox_path(project_raw) if project_raw else self.files
        if not project.is_dir():
            raise ToolError(f"Not a project folder: {self._relative(project)}")
        if kind == "auto":
            if (project / "pyproject.toml").is_file() or (project / "setup.py").is_file() \
                    or (project / "setup.cfg").is_file() \
                    or (project / "requirements.txt").is_file():
                kind = "python"
            elif (project / "package.json").is_file():
                kind = "node"
            else:
                kind = "python"
        timeout = _seconds_argument(params.get("timeout"), 120.0, 600.0, "env.create timeout")
        install = _truthy(params.get("install"), False)
        commands: list[dict] = []
        if kind == "python":
            raw_target = str(params.get("path") or "").strip() or ".venv"
            target = self._sandbox_path(raw_target, for_write=True)
            interpreter, interpreter_name = self._python_interpreter(
                str(params.get("python") or ""))
            reused = False
            if target.exists():
                if not target.is_dir():
                    raise ToolError(f"{self._relative(target)} is a file, not a venv folder")
                if (target / "pyvenv.cfg").is_file():
                    reused = True
                elif any(target.iterdir()):
                    raise ToolError(f"{self._relative(target)} is not empty; choose another "
                                    "folder or remove it first")
            if self.dry_run:
                return {"dry_run": True, "ok": True, "kind": kind,
                        "project": self._relative(project), "interpreter": interpreter,
                        "venv": {"path": self._relative(target)}, "install": install,
                        "install_command": self._install_command(project, kind)[1],
                        "note": "Environment creation skipped in test mode"}
            if not reused:
                outcome = self._run_process(
                    [interpreter, "-m", "venv", str(target)], shell=False,
                    timeout=min(timeout, 180.0), cwd=project,
                    env=self._shell_environment(), on_output=self.on_output)
                commands.append(self._command_record(
                    f"{interpreter_name} -m venv {self._relative(target)}", outcome))
                if not outcome["ok"]:
                    return {"ok": False, "kind": kind, "project": self._relative(project),
                            "error": outcome.get("error") or "venv creation failed",
                            "commands": commands}
            venv_python = self._venv_python(target)
            if venv_python is None:
                return {"ok": False, "kind": "python",
                        "error": f"The virtual environment at {self._relative(target)} has "
                                 "no Python executable; recreate it.",
                        "commands": commands}
            version = self._python_version(venv_python)
            if _truthy(params.get("upgrade_pip"), False):
                outcome = self._run_process(
                    [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
                    shell=False, timeout=min(timeout, 180.0), cwd=project,
                    env=self._venv_environment(target), on_output=self.on_output)
                commands.append(self._command_record("pip install --upgrade pip", outcome))
            if install:
                _, arguments = self._install_command(project, "python")
                if arguments:
                    outcome = self._run_process(
                        [str(venv_python), "-m", "pip", "install", *arguments],
                        shell=False, timeout=timeout, cwd=project,
                        env=self._venv_environment(target), on_output=self.on_output)
                    commands.append(self._command_record(
                        f"pip install {' '.join(arguments)}", outcome))
                    if not outcome["ok"]:
                        return {"ok": False, "kind": "python",
                                "project": self._relative(project),
                                "venv": {"path": self._relative(target),
                                         "python": venv_python.relative_to(target).as_posix(),
                                         "version": version},
                                "error": outcome.get("error") or "dependency installation failed",
                                "commands": commands}
                else:
                    commands.append({"command": "pip install", "ok": False,
                                     "note": "No requirements.txt, pyproject.toml or "
                                             "setup.py found to install from."})
            HOT_CACHE.clear()
            return {"ok": True, "kind": "python", "project": self._relative(project),
                    "venv": {"path": self._relative(target),
                             "python": venv_python.relative_to(target).as_posix(),
                             "version": version},
                    "interpreter": interpreter_name, "reused": reused,
                    "installed": install, "commands": commands,
                    "hint": (f"Run project commands with env.run and venv={self._relative(target)!r}, "
                             f"or use {self._relative(venv_python)} directly.")}
        # Node: install the dependency tree with the lockfile's package manager.
        package = project / "package.json"
        if not package.is_file():
            raise ToolError("env.create kind=node needs a package.json in the project folder")
        manager, arguments = self._node_install(project)
        if self.dry_run:
            return {"dry_run": True, "ok": True, "kind": "node",
                    "project": self._relative(project),
                    "install_command": f"{manager} {' '.join(arguments)}",
                    "note": "Dependency installation skipped in test mode"}
        outcome = self._run_process([manager, *arguments], shell=False, timeout=timeout,
                                    cwd=project, env=self._shell_environment(),
                                    on_output=self.on_output)
        commands.append(self._command_record(f"{manager} {' '.join(arguments)}", outcome))
        HOT_CACHE.clear()
        if not outcome["ok"]:
            return {"ok": False, "kind": "node", "project": self._relative(project),
                    "error": outcome.get("error") or "dependency installation failed",
                    "commands": commands}
        return {"ok": True, "kind": "node", "project": self._relative(project),
                "package_manager": manager, "commands": commands,
                "hint": "Run scripts with env.run (for example npm test)."}

    def env_run(self, params: dict, context: dict) -> dict:
        """Run one command with a project virtual environment on PATH.

        A string command is split with ``shlex`` unless ``shell`` is true, so a
        model does not silently get shell expansion.  OS access is required.
        """
        if not self.os_access and os.environ.get("MARIANA_AGENT_ALLOW_SHELL") != "1":
            raise ToolError("env.run runs a local command and requires OS access. Enable "
                            "allow_os_access or MARIANA_AGENT_ALLOW_SHELL=1.")
        raw = params.get("command", params.get("input"))
        use_shell = _truthy(params.get("shell"), False)
        if isinstance(raw, list):
            argv = [str(item) for item in raw if str(item).strip()]
            if not argv:
                raise ToolError("env.run needs a command")
            use_shell = False
            display = " ".join(shlex.quote(item) for item in argv)
        else:
            display = str(raw or "").strip()
            if not display:
                raise ToolError("env.run needs a command")
            if len(display) > 20_000:
                raise ToolError("env.run command is limited to 20,000 characters")
            if use_shell:
                argv = display
            else:
                try:
                    argv = shlex.split(display)
                except ValueError as failure:
                    raise ToolError(f"The command cannot be split into arguments: {failure}; "
                                    "quote values or send a JSON list") from failure
                if not argv:
                    raise ToolError("env.run needs a command")
        venv_value = str(params.get("venv") or "").strip()
        venv = self._sandbox_path(venv_value) if venv_value else self._detect_venv(self.files)
        if venv is not None and not venv.is_dir():
            raise ToolError(f"Virtual environment not found: {self._relative(venv)}")
        timeout = _seconds_argument(params.get("timeout"), 60.0,
                                    MAX_PROJECT_COMMAND_SECONDS, "env.run timeout")
        requested_timeout = _requested_seconds(params.get("timeout"))
        if self.dry_run:
            return {"dry_run": True, "command": display,
                    "venv": self._relative(venv) if venv else "", "returncode": 0,
                    "stdout": "", "stderr": "", "ok": True, "shell": use_shell,
                    "note": "Environment command skipped in test mode"}
        environment = self._venv_environment(venv) if venv else self._project_environment()
        outcome = self._run_process(argv, shell=use_shell, timeout=timeout,
                                    cwd=self.files, env=environment,
                                    on_output=self.on_output)
        HOT_CACHE.clear()
        stdout, stdout_truncated = _bounded_output(outcome["stdout"])
        stderr, stderr_truncated = _bounded_output(outcome["stderr"])
        result = {"command": display, "venv": self._relative(venv) if venv else "",
                  "shell": use_shell, "returncode": outcome["returncode"],
                  "stdout": stdout, "stderr": stderr,
                  "ok": outcome["ok"], "timed_out": outcome["timed_out"],
                  "timeout": timeout, **self._command_interpreter(environment)}
        if requested_timeout is not None and requested_timeout > timeout + 0.001:
            result["timeout_requested"] = requested_timeout
            result["timeout_clamped"] = True
        if outcome.get("error"):
            result["error"] = outcome["error"]
        if stdout_truncated:
            result["stdout_truncated"] = True
        if stderr_truncated:
            result["stderr_truncated"] = True
        return result

    def code_verify(self, params: dict, context: dict) -> dict:
        """Run project checks with a bounded budget and return structured results.

        Commands are author-supplied or detected from the project.  They are
        split with ``shlex`` and run without a shell, so a test command cannot
        smuggle a second command through ``;`` or a pipe.  OS access is required.
        """
        if not self.os_access and os.environ.get("MARIANA_AGENT_ALLOW_SHELL") != "1":
            raise ToolError("code.verify runs local checks and requires OS access. Enable "
                            "allow_os_access or MARIANA_AGENT_ALLOW_SHELL=1.")
        raw_path = str(params.get("path") or "").strip()
        project = self._sandbox_path(raw_path) if raw_path not in {"", ".", "./"} else self.files
        if not project.is_dir():
            raise ToolError(f"Not a project folder: {self._relative(project)}")
        commands = self._verify_commands(params, project)
        try:
            max_commands = max(1, min(MAX_VERIFY_COMMANDS,
                                      int(params.get("max_commands") or MAX_VERIFY_COMMANDS)))
        except (TypeError, ValueError, OverflowError):
            max_commands = MAX_VERIFY_COMMANDS
        commands = commands[:max_commands]
        venv_value = str(params.get("venv") or "").strip()
        venv = self._sandbox_path(venv_value) if venv_value else self._detect_venv(project)
        if venv is not None and not venv.is_dir():
            raise ToolError(f"Virtual environment not found: {self._relative(venv)}")
        timeout = _seconds_argument(params.get("timeout"), 180.0, 900.0,
                                    "code.verify timeout")
        requested_timeout = _requested_seconds(params.get("timeout"))
        planned = [display for display, _argv in commands]
        if self.dry_run:
            return {"dry_run": True, "ok": True, "verified": False,
                    "project": self._relative(project), "commands": planned,
                    "venv": self._relative(venv) if venv else "",
                    "note": "Verification skipped in test mode"}
        if not commands:
            return {"ok": False, "verified": False, "checks": [],
                    "project": self._relative(project),
                    "note": ("No checks were supplied or detected, so verification did not "
                             "run. Pass commands, or add a test script or manifest.")}
        environment = self._venv_environment(venv) if venv else self._project_environment()
        deadline = time.monotonic() + timeout
        fail_fast = _truthy(params.get("fail_fast"), False)
        checks = []
        for display, provided in commands:
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                checks.append({"command": display[:MAX_VERIFY_COMMAND_CHARS], "ok": False,
                               "skipped": True,
                               "error": "Verification budget exhausted before this check"})
                break
            started = time.monotonic()
            try:
                argv = provided if provided is not None else shlex.split(display)
            except ValueError as failure:
                checks.append({"command": display[:MAX_VERIFY_COMMAND_CHARS], "ok": False,
                               "error": f"Cannot split the command into arguments: {failure}",
                               "failures": [str(failure)[:300]]})
                if fail_fast:
                    break
                continue
            if not argv:
                checks.append({"command": display[:MAX_VERIFY_COMMAND_CHARS], "ok": False,
                               "error": "The check has no command"})
                continue
            try:
                outcome = self._run_process(argv, shell=False, timeout=remaining,
                                            cwd=project, env=environment,
                                            on_output=self.on_output)
            except ToolError as failure:
                if self.cancelled is not None and self.cancelled.is_set():
                    raise
                checks.append({"command": display[:MAX_VERIFY_COMMAND_CHARS],
                               "ok": False, "error": str(failure)[:400],
                               "failures": [str(failure)[:300]]})
                if fail_fast:
                    break
                continue
            combined = "\n".join(part for part in (outcome["stdout"], outcome["stderr"])
                                 if part.strip())
            output = combined[-MAX_VERIFY_OUTPUT:]
            unavailable = _unavailable_check(combined) if not outcome["ok"] else None
            failures = [] if outcome["ok"] else _verification_failures(combined)
            if not outcome["ok"] and not failures and outcome.get("error"):
                failures = [str(outcome["error"])[:300]]
            record = {
                "command": display[:MAX_VERIFY_COMMAND_CHARS],
                "ok": outcome["ok"], "returncode": outcome["returncode"],
                "timed_out": outcome["timed_out"],
                "seconds": round(time.monotonic() - started, 2),
                "output": output,
                "failures": failures,
            }
            if unavailable:
                # A missing linter is not a code failure.  Say so, and give the
                # exact install line, instead of asking the model to "fix the
                # first failing check" when the check never ran.
                reason, install = unavailable
                record["unavailable"] = True
                record["reason"] = reason
                if install:
                    record["install"] = install
            if outcome.get("error"):
                record["error"] = outcome["error"][:400]
            checks.append(record)
            if fail_fast and not record["ok"]:
                break
        HOT_CACHE.clear()
        passed = sum(1 for item in checks if item.get("ok"))
        unavailable = sum(1 for item in checks if item.get("unavailable"))
        skipped = sum(1 for item in checks if item.get("skipped"))
        failed = sum(1 for item in checks
                     if not item.get("ok") and not item.get("unavailable")
                     and not item.get("skipped"))
        executed = sum(1 for item in checks if "returncode" in item)
        result = {"ok": (executed > 0 and failed == 0 and unavailable == 0
                          and skipped == 0),
                  "verified": executed > 0,
                  "passed": passed, "failed": failed, "unavailable": unavailable,
                  "skipped": skipped, "checks": checks,
                  "project": self._relative(project),
                  "venv": self._relative(venv) if venv else "",
                  "timeout": timeout, **self._command_interpreter(environment)}
        if requested_timeout is not None and requested_timeout > timeout + 0.001:
            result["timeout_requested"] = requested_timeout
            result["timeout_clamped"] = True
        if not result["ok"]:
            hints = []
            if unavailable:
                names = sorted({str(item.get("reason") or "") for item in checks
                                if item.get("unavailable")} - {""})
                installs = sorted({str(item.get("install") or "") for item in checks
                                   if item.get("unavailable")} - {""})
                detail = f" ({', '.join(names[:3])})" if names else ""
                commands = [value for value in installs
                            if value.startswith(("python -m pip install", "npm install"))]
                guidance = [value for value in installs if value not in commands]
                action = ""
                if commands:
                    action += f" Install them with: {'; '.join(commands[:3])}."
                if guidance:
                    action += " " + " ".join(guidance[:2])
                if not action:
                    action = " Install the missing tools in the project environment."
                hints.append(f"{unavailable} check(s) could not run because a tool or "
                             f"module is missing{detail}.{action} The remaining checks "
                             "are reported above.")
            if failed:
                hints.append("Fix the first failing check and rerun it; code.verify runs "
                             "each command without a shell, so use shell.exec for pipes "
                             "and redirection.")
            if skipped:
                hints.append("Raise the timeout or reduce the check count; some checks "
                             "were skipped when the budget ran out.")
            result["hint"] = " ".join(hints) if hints else (
                "Fix the first failing check and rerun it. code.verify runs each command "
                "without a shell; use shell.exec for pipes and redirection.")
        return result

    def _verify_commands(self, params: dict, project: Path) -> list[tuple[str, list[str] | None]]:
        """Normalise supplied checks, or detect project commands when none are given."""
        raw = params.get("commands")
        if isinstance(raw, str):
            text = raw.strip()
            if text.startswith("["):
                try:
                    raw = json.loads(text)
                except (TypeError, ValueError):
                    raw = [text]
            else:
                raw = [text]
        elif isinstance(raw, dict):
            raw = [raw]
        values: list[tuple[str, list[str] | None]] = []
        seen = set()
        for item in raw if isinstance(raw, (list, tuple)) else []:
            provided = None
            if isinstance(item, (list, tuple)):
                argv = [str(value) for value in item if str(value).strip()]
                if not argv:
                    continue
                display = " ".join(shlex.quote(value) for value in argv)
                provided = argv
            elif isinstance(item, dict):
                value = item.get("command") or item.get("cmd") or ""
                if isinstance(value, (list, tuple)):
                    argv = [str(part) for part in value if str(part).strip()]
                    if not argv:
                        continue
                    display = " ".join(shlex.quote(part) for part in argv)
                    provided = argv
                else:
                    display = str(value).strip()
            else:
                display = str(item or "").strip()
            if not display or display in seen or len(display) > MAX_VERIFY_COMMAND_CHARS:
                continue
            seen.add(display)
            values.append((display, provided))
        if values:
            return values[:MAX_VERIFY_COMMANDS]
        try:
            scan = coding.scan_project(project)
        except (OSError, ValueError) as failure:
            raise ToolError(f"Cannot detect project checks: {failure}") from failure
        detected = coding.available_verification_commands(scan, project, MAX_VERIFY_COMMANDS)
        return [(item["command"], None) for item in detected]

    def _python_interpreter(self, value: str) -> tuple[str, str]:
        """A safe Python interpreter name or an existing Python executable path."""
        candidates = [str(value or "").strip(), os.environ.get("MARIANA_PYTHON", "").strip()]
        candidates += ["python3", "python"]
        for candidate in candidates:
            if not candidate:
                continue
            if "/" in candidate or "\\" in candidate:
                path = Path(candidate).expanduser()
                if not path.is_absolute():
                    path = self.files / path
                try:
                    path = path.resolve()
                except OSError:
                    continue
                if (path.is_file() and os.access(path, os.X_OK)
                        and path.name.lower().startswith(("python", "pypy"))):
                    return str(path), path.name
                continue
            if not re.fullmatch(r"(?:python|pypy)\d*(?:\.\d+)*", candidate):
                continue
            found = shutil.which(candidate)
            if found:
                return found, candidate
        raise ToolError("No Python interpreter found; install python3, set MARIANA_PYTHON, "
                        "or pass python with an existing executable path")

    @staticmethod
    def _venv_python(venv: Path) -> Path | None:
        for candidate in ("bin/python", "bin/python3", "Scripts/python.exe",
                          "Scripts/python3.exe"):
            path = venv / candidate
            if path.is_file():
                return path
        return None

    def _venv_environment(self, venv: Path) -> dict[str, str]:
        environment = self._project_environment()
        environment["VIRTUAL_ENV"] = str(venv)
        scripts = venv / ("Scripts" if os.name == "nt" else "bin")
        if scripts.is_dir():
            environment["PATH"] = str(scripts) + os.pathsep + environment.get("PATH", "")
        environment.pop("PYTHONHOME", None)
        return environment

    def _detect_venv(self, folder: Path) -> Path | None:
        """The project's own virtual environment, if it keeps one.

        A project can keep a lane-specific folder (``.venv-gil``,
        ``.venv-py314``).  Detecting one of those is much better than falling
        back to Studio's interpreter, which has the wrong packages and lane.
        """
        for name in (".venv", "venv", "env"):
            candidate = folder / name
            if (candidate / "pyvenv.cfg").is_file():
                return candidate
        try:
            candidates = sorted(
                (child for child in folder.iterdir()
                 if child.is_dir() and not child.is_symlink()
                 and (child / "pyvenv.cfg").is_file()
                 and "venv" in child.name.lower()),
                key=lambda path: path.name.lower(),
            )
        except OSError:
            return None
        return candidates[0] if candidates else None

    def _command_interpreter(self, environment: dict[str, str]) -> dict[str, str]:
        """The ``python`` a project command will actually resolve to.

        Commands are written as ``python -m pytest``; reporting the resolved
        path makes a wrong environment visible instead of letting a check pass
        inside Studio's own venv.
        """
        path = (shutil.which("python", path=environment.get("PATH"))
                or shutil.which("python3", path=environment.get("PATH")))
        if not path:
            return {}
        result = {"python": path}
        version = self._python_version(Path(path))
        if version:
            result["python_version"] = version
        return result

    @staticmethod
    def _python_version(python: Path) -> str:
        try:
            completed = subprocess.run([str(python), "--version"], capture_output=True,
                                       text=True, encoding="utf-8", errors="replace",
                                       timeout=10)
        except (OSError, subprocess.SubprocessError):
            return ""
        output = (completed.stdout or completed.stderr or "").strip()
        return output.splitlines()[-1][:60] if output else ""

    @staticmethod
    def _install_command(project: Path, kind: str) -> tuple[Path | None, list[str]]:
        """The manifest to install from and fixed pip arguments, if any."""
        if kind == "python":
            for name in ("requirements.txt", "requirements-dev.txt"):
                path = project / name
                if path.is_file():
                    return path, ["-r", name]
            if ((project / "pyproject.toml").is_file()
                    or (project / "setup.py").is_file()
                    or (project / "setup.cfg").is_file()):
                return project, ["-e", "."]
        return None, []

    @staticmethod
    def _node_install(project: Path) -> tuple[str, list[str]]:
        if (project / "pnpm-lock.yaml").is_file():
            return "pnpm", ["install", "--frozen-lockfile"]
        if (project / "yarn.lock").is_file():
            return "yarn", ["install", "--frozen-lockfile"]
        if (project / "package-lock.json").is_file():
            return "npm", ["ci"]
        return "npm", ["install"]

    @staticmethod
    def _command_record(command: str, outcome: dict) -> dict:
        output = (" ".join(str(outcome.get("stdout") or "").splitlines()[-8:])
                  + " " + " ".join(str(outcome.get("stderr") or "").splitlines()[-4:])).strip()
        record = {"command": command[:300], "ok": bool(outcome.get("ok")),
                  "returncode": outcome.get("returncode")}
        if output:
            record["output"] = output[:2_000]
        if outcome.get("error"):
            record["error"] = str(outcome["error"])[:400]
        return record

    def _run_process(self, command, *, shell: bool, timeout: float, cwd: Path,
                     env: dict[str, str], on_output=None) -> dict:
        """Run one bounded process and return its output without raising on exit codes."""
        try:
            process = subprocess.Popen(
                command, shell=shell, cwd=cwd, env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", start_new_session=(os.name != "nt"),
            )
        except OSError as error:
            raise ToolError(f"Could not start command: {error}") from error
        stdout_capture: list = ["", 0]
        stderr_capture: list = ["", 0]

        def emit(stream_name: str, chunk: str) -> None:
            if on_output is None:
                return
            try:
                on_output(stream_name, chunk)
            except Exception:  # noqa: BLE001 - display output must not stop the process
                pass

        readers = [
            threading.Thread(target=_capture_stream,
                             args=(process.stdout, stdout_capture),
                             kwargs={"on_chunk": (
                                 lambda chunk: emit("stdout", chunk)
                             ) if on_output is not None else None},
                             daemon=True,
                             name=f"{threading.current_thread().name}-stdout"),
            threading.Thread(target=_capture_stream,
                             args=(process.stderr, stderr_capture),
                             kwargs={"on_chunk": (
                                 lambda chunk: emit("stderr", chunk)
                             ) if on_output is not None else None},
                             daemon=True,
                             name=f"{threading.current_thread().name}-stderr"),
        ]
        for reader in readers:
            reader.start()
        deadline = time.monotonic() + timeout
        timed_out = False
        try:
            while True:
                if self.cancelled is not None and self.cancelled.is_set():
                    self._stop_process(process)
                    raise ToolError("Command cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._stop_process(process)
                    timed_out = True
                    break
                try:
                    process.wait(timeout=min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                self._stop_process(process)
            self._finish_readers(process, readers)
        stdout = stdout_capture[0]
        stderr = stderr_capture[0]
        result = {"returncode": process.returncode, "stdout": stdout or "",
                  "stderr": stderr or "", "timed_out": timed_out,
                  "ok": process.returncode == 0 and not timed_out}
        if timed_out:
            detail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
            result["timeout"] = timeout
            result["error"] = (f"Command timed out after {timeout:.0f}s"
                               + (f": {detail[:300]}" if detail else ""))
        elif process.returncode != 0:
            detail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
            result["error"] = (f"Command failed with exit code {process.returncode}"
                               + (f": {detail[:300]}" if detail else ""))
        return result

    def shell_exec(self, params: dict, context: dict) -> dict:
        if not self.os_access and os.environ.get("MARIANA_AGENT_ALLOW_SHELL") != "1":
            raise ToolError(
                "Shell ability is disabled. Enable OS access in Models settings, "
                "set allow_os_access in agent-workspace/settings.json, or start Studio "
                "with MARIANA_AGENT_ALLOW_SHELL=1 to opt in."
            )
        command = str(params.get("command") or params.get("input") or "").strip()
        if not command:
            raise ToolError("shell.exec needs a command")
        timeout = _seconds_argument(params.get("timeout"), 30.0,
                                    MAX_PROJECT_COMMAND_SECONDS, "shell.exec timeout")
        requested_timeout = _requested_seconds(params.get("timeout"))
        raw_cwd = str(params.get("cwd") or "").strip()
        cwd = self.files
        if raw_cwd and raw_cwd not in {".", "./"}:
            cwd = self._sandbox_path(raw_cwd)
            if not cwd.is_dir():
                raise ToolError(f"Not a folder: {self._relative(cwd)}; use cwd for a "
                                "folder inside the workspace, or a relative path")
        if self.dry_run:
            return {"dry_run": True, "command": command, "returncode": 0,
                    "stdout": "", "stderr": "", "ok": True, "cwd": self._relative(cwd),
                    "note": "Shell command skipped in test mode"}
        venv = self._detect_venv(cwd) or self._detect_venv(self.files)
        environment = self._venv_environment(venv) if venv else self._project_environment()
        outcome = self._run_process(command, shell=True, timeout=timeout, cwd=cwd,
                                    env=environment, on_output=self.on_output)
        if _shell_may_write(command):
            HOT_CACHE.clear()
        stdout, stdout_truncated = _bounded_output(outcome["stdout"])
        stderr, stderr_truncated = _bounded_output(outcome["stderr"])
        result = {
            "command": command, "cwd": self._relative(cwd),
            "venv": self._relative(venv) if venv else "",
            "returncode": outcome["returncode"],
            "stdout": stdout, "stderr": stderr,
            "ok": outcome["ok"], "timeout": timeout,
        }
        if requested_timeout is not None and requested_timeout > timeout + 0.001:
            result["timeout_requested"] = requested_timeout
            result["timeout_clamped"] = True
        if _shell_change_directory_failed(stderr):
            # ``cd /missing && long-task & echo started`` exits 0 because the
            # background list and the echo are separate shell commands.  The
            # model then believes its work started when nothing ran.
            result["ok"] = False
            result["warning"] = (
                "A cd in the command failed; the remaining commands may still have run. "
                "Use cwd for the project folder instead of an absolute cd path.")
        if outcome.get("error"):
            result["error"] = outcome["error"]
        if outcome.get("timed_out"):
            result["timed_out"] = True
        if stdout_truncated:
            result["stdout_truncated"] = True
        if stderr_truncated:
            result["stderr_truncated"] = True
        return result

    @staticmethod
    def _finish_readers(process: subprocess.Popen, readers: list[threading.Thread]) -> None:
        """Join pipe readers and release their descriptors, even after a stuck child."""
        for reader in readers:
            reader.join(timeout=2)
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except (AttributeError, OSError, ValueError):
                pass
        for reader in readers:
            if reader.is_alive():
                reader.join(timeout=1)

    @staticmethod
    def _stop_process(process: subprocess.Popen) -> None:
        """Kill a shell and its children; readers collect whatever was buffered."""
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, timeout=10, check=False)
            except (OSError, subprocess.SubprocessError):
                process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)  # the shell and its children
            except (ProcessLookupError, PermissionError):
                process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


_VERIFY_FAILURE_LINE = re.compile(
    r"(?mi)^\s*(?:FAILED\s|ERROR\s|FAIL\s|--- FAIL:|E\s{2,}|✕\s|●\s|panic:|"
    r"AssertionError|error(?:\[[^\]]+\])?:).+$")

_MISSING_MODULE = re.compile(r"No module named ['\"]?([A-Za-z0-9_.-]+)")
_MISSING_COMMANDS = (
    re.compile(r"(?mi)^(?:[^\n:]*:\s*)?(?:(?:line\s+)?\d+:\s*)?"
               r"([A-Za-z0-9_.@+/-]+): (?:command )?not found\s*$"),
    re.compile(r"(?mi)^[^\n:]*:\s*command not found:\s*([A-Za-z0-9_.@+/-]+)"),
    re.compile(r"(?mi)^\s*'?([^'\n]+)'? is not recognized as an internal or "
               r"external command"),
    re.compile(r"(?mi)^\s*env:\s*['\"]?([A-Za-z0-9_.@+/-]+)['\"]?: "
               r"no such file or directory"),
)
_MISSING_NODE_MODULE = re.compile(r"Cannot find module ['\"]([^'\"]+)['\"]")
_DISTRIBUTION_NAMES = {
    "yaml": "PyYAML", "PIL": "Pillow", "cv2": "opencv-python",
    "sklearn": "scikit-learn", "bs4": "beautifulsoup4", "dotenv": "python-dotenv",
    "pytest_cov": "pytest-cov", "dateutil": "python-dateutil",
}


def _install_hint(name: str, kind: str) -> str:
    """The command or instruction that makes a missing check available."""
    clean = str(name or "").strip().strip("'\"")
    if not re.fullmatch(r"[A-Za-z0-9_.@+/-]+", clean):
        return ""
    if kind == "python":
        distribution = _DISTRIBUTION_NAMES.get(clean.split(".")[0], clean)
        return f"python -m pip install {distribution}"
    if kind == "node" and "/" not in clean and not clean.startswith("."):
        return f"npm install {clean}"
    if kind == "node":
        return ""
    return (f"Install the {clean} command in the project environment, or use "
            "env.create to install its dependencies")


def _unavailable_check(text: str) -> tuple[str, str] | None:
    """A missing tool or module behind a failed check, with an install line.

    A linter that is not installed did not fail; it did not run.  Reporting the
    two the same way made the model try to "fix" a missing package and, in the
    observed runs, install tools into Studio's own venv.  Keep the distinction
    in the result so the next step is unambiguous.
    """
    body = str(text or "")
    match = _MISSING_MODULE.search(body)
    if match:
        name = match.group(1)
        return f"No module named {name!r}", _install_hint(name, "python")
    for pattern in _MISSING_COMMANDS:
        match = pattern.search(body)
        if match:
            name = match.group(1).strip()
            return f"{name} is not installed", _install_hint(name, "command")
    match = _MISSING_NODE_MODULE.search(body)
    if match:
        name = match.group(1).strip()
        return f"Cannot find module {name!r}", _install_hint(name, "node")
    return None


def _verification_failures(text: str, limit: int = MAX_VERIFY_FAILURES) -> list[str]:
    """The actionable failure lines from a test or build log."""
    found = []
    seen = set()
    for match in _VERIFY_FAILURE_LINE.finditer(str(text or "")):
        line = " ".join(match.group(0).split())[:300]
        if not line or line in seen:
            continue
        seen.add(line)
        found.append(line)
        if len(found) >= max(1, int(limit or 8)):
            return found
    if found:
        return found
    tail = [" ".join(line.split())[:300] for line in str(text or "").splitlines()
            if line.strip()]
    return tail[-min(3, len(tail)):]


def _vision_answer(data) -> str:
    """The text of an OpenAI-compatible chat completion, in either content shape."""
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else {}
        content = message.get("content") if isinstance(message, dict) else ""
    else:
        content = data.get("content") or data.get("response") or data.get("answer")
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", "")) for part in content
            if isinstance(part, dict) and part.get("type", "text") == "text")
    return str(content or "").strip()


def json_safe(value, limit: int = MAX_OUTPUT_CHARS):
    """Make ability outputs safe for run history and JSON responses."""
    try:
        if isinstance(value, bytes):
            value = base64.b64encode(value).decode("ascii")
        encoded = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        encoded = json.dumps(str(value), ensure_ascii=False)
    if len(encoded) > limit:
        return {"truncated": True, "chars": len(encoded), "preview": encoded[:limit]}
    # Python's encoder writes NaN/Infinity, which are not valid JSON and break
    # strict clients.  Decode our own text with a constant hook that nulls them.
    return json.loads(encoded, parse_constant=lambda _token: None)


def _sqlite_cell(value):
    """SQLite values are JSON-friendly except blobs, which become base64 text."""
    return base64.b64encode(value).decode("ascii") if isinstance(value, bytes) else value
