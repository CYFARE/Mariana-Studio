"""Granted abilities for agent flows.

Abilities are explicitly listed on the agent document.  This module enforces
the sandbox and the dry-run contract so a workflow can be tested before it is
allowed to touch files, the network, or the shell.
"""

from __future__ import annotations

import ast
import base64
import calendar
import contextlib
import csv
import difflib
import fnmatch
import gc
import hashlib
import http.client
import importlib.util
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
import stat
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

from . import coding
from . import transfer
from .coding import IGNORED_DIRS
from .schema import MAX_ERRORS as MAX_SCHEMA_ERRORS, schema_errors, validate_value
from .toolcalls import clean_tool_text, clean_tool_value
from .web_search import (
    WebSearchError, html_to_text, run_news_headlines, run_web_search,
)
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from collections import OrderedDict, deque
from pathlib import Path
from bisect import bisect_right

from .aml import ABILITY_TYPES, evaluate_expression
from .hotcache import HOT_CACHE, read_cached, read_text_cached
from .envguard import sanitize_environment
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
MAX_READ_CHUNK_CHARS = 20_000
MAX_READ_RANGES = 12
MAX_DIAGNOSTIC_FILES = 200
MAX_DIAGNOSTIC_ISSUES = 1000
# Patching, diffing and structured data tools stay bounded so a model cannot
# exhaust memory or rewrite a whole tree in one call.
MAX_PATCH_FILES = 50
MAX_PATCH_EDITS = 100
MAX_DIFF_CHARS = 40_000
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_JSON_NODES = 200_000
MAX_JSON_DEPTH = 64
MAX_JSON_RESULTS = 5_000
MAX_JSON_CHARS = 40_000
MAX_CSV_WRITE_ROWS = 100_000
MAX_COPY_FILES = 2_000
MAX_COPY_BYTES = 100 * 1024 * 1024
MAX_SYMBOL_FILES = 5_000
MAX_SYMBOL_RESULTS = 300
MAX_SYMBOL_FILE_BYTES = 2_000_000
MAX_ARCHIVE_ENTRIES = 10_000
MAX_ARCHIVE_MEMBERS = 2_000
MAX_ARCHIVE_MEMBER_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_EXTRACT_BYTES = 200 * 1024 * 1024
MAX_ARCHIVE_RATIO = 200
MAX_ARCHIVE_CREATE_BYTES = 256 * 1024 * 1024
_LINE_ENDINGS = "\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029"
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
    "wait", "wait_for", "wait_for_text", "wait_for_url", "wait_for_load_state",
    "wait_for_function", "click", "dblclick", "rightclick", "fill", "clear", "type",
    "press", "key_down", "key_up", "select", "check", "uncheck", "hover", "drag",
    "scroll", "mouse_move", "mouse_click", "mouse_down", "mouse_up", "goto",
    "upload", "download", "focus", "blur", "reload", "back", "forward",
})
BROWSER_DOM_ACTIONS = frozenset({
    "query", "text", "html", "attribute", "value", "bbox", "set_text", "set_html",
    "insert_html", "set_attribute", "remove_attribute", "fill", "select", "check",
    "uncheck", "click", "dblclick", "rightclick", "hover", "press", "type", "clear",
    "focus", "blur", "scroll_into_view", "remove", "wait_for", "count", "exists",
    "visible", "enabled", "checked", "focused", "computed", "outer_html",
    "text_content", "accessible_name", "role",
})
BROWSER_CONTEXT_ACTIONS = frozenset({
    "info", "open", "switch", "close", "viewport", "headers", "offline", "media",
    "geolocation", "permissions", "timezone", "route", "unroute", "routes",
    "network", "console", "performance", "frames", "dialog", "clear_logs",
})
BROWSER_SESSION_ACTIONS = frozenset({
    "info", "cookies", "set_cookie", "remove_cookie", "clear_cookies", "storage",
    "set_storage", "remove_storage", "clear_storage", "save", "list", "restore",
    "delete", "clear",
})
# Scripting: agents can write a script in any common language and run it with
# the interpreter already installed on the host, or with a project virtualenv.
MAX_SCRIPT_SOURCE_BYTES = 200_000
MAX_SCRIPT_PACKAGES = 30
_SCRIPT_EXTENSION_LANGUAGES = {
    ".py": "python", ".pyw": "python",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".ksh": "shell",
    ".fish": "fish", ".ps1": "powershell", ".psm1": "powershell",
    ".bat": "batch", ".cmd": "batch",
    ".js": "node", ".mjs": "node", ".cjs": "node",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript", ".tsx": "typescript",
    ".rb": "ruby", ".rake": "ruby", ".pl": "perl", ".pm": "perl", ".php": "php",
    ".lua": "lua", ".r": "r", ".jl": "julia", ".go": "go", ".groovy": "groovy",
    ".tcl": "tcl",
}
_SCRIPT_LANGUAGE_ALIASES = {
    "py": "python", "python": "python", "python3": "python", "python2": "python",
    "sh": "shell", "bash": "shell", "shell": "shell", "zsh": "shell", "ksh": "shell",
    "fish": "fish", "ps1": "powershell", "powershell": "powershell", "pwsh": "powershell",
    "bat": "batch", "cmd": "batch", "batch": "batch",
    "js": "node", "javascript": "node", "node": "node", "nodejs": "node",
    "ts": "typescript", "typescript": "typescript", "deno": "typescript",
    "bun": "typescript", "rb": "ruby", "ruby": "ruby", "pl": "perl", "perl": "perl",
    "php": "php", "lua": "lua", "r": "r", "julia": "julia", "jl": "julia",
    "go": "go", "golang": "go", "groovy": "groovy", "tcl": "tcl",
}
_PACKAGE_SPEC = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9._,-]+\])?"
    r"(?:\s*(?:===|==|>=|<=|!=|~=|>|<)\s*[A-Za-z0-9._*+!-]+"
    r"(?:\s*,\s*(?:===|==|>=|<=|!=|~=|>|<)\s*[A-Za-z0-9._*+!-]+)*)?$")


def _script_language_from_shebang(source: str) -> str:
    """The canonical script language implied by a ``#!`` line, if any."""
    first = source.splitlines()[0].strip() if source else ""
    if not first.startswith("#!"):
        return ""
    try:
        tokens = shlex.split(first[2:].strip())
    except ValueError:
        return ""
    if not tokens:
        return ""
    candidate = tokens[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
    if candidate == "env":
        rest = [token for token in tokens[1:] if not token.startswith("-")]
        if not rest:
            return ""
        candidate = rest[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
    if candidate.startswith("python"):
        return "python"
    if candidate in {"node", "nodejs"}:
        return "node"
    if candidate in {"deno", "bun"}:
        return "typescript"
    return _SCRIPT_LANGUAGE_ALIASES.get(candidate, "")


class ToolError(ValueError):
    pass


# Tools that change state.  They are never retried automatically: a timeout after
# a write may still have applied the change, and repeating it could duplicate it.
WRITE_ABILITY_TYPES = frozenset({
    "file.write", "file.edit", "file.delete", "file.patch", "file.move", "file.copy",
    "csv.write", "archive.extract", "archive.create",
    "shell.exec", "env.create", "env.run", "script.run",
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
    if "managed by the http client" in text:
        return ("Remove Host, Content-Length and other transport headers from the tool "
                "input; the HTTP client sets them. Retry with only application headers.")
    if "cannot resolve host" in text or "name or service not known" in text:
        return ("DNS lookup failed. Check the hostname or URL, use another source, "
                "or report the unresolved host instead of retrying the same call.")
    if "command timed out" in text or "timed out after" in text:
        return ("The command exceeded its time budget. Narrow the target or use "
                "file.search/git.inspect for a repository-wide lookup, then retry once.")
    if "not found" in text or "no such file" in text or "does not exist" in text:
        return "List the directory or project tree, then retry with an exact existing path."
    if "outside" in text or "denied" in text or "permission" in text or "read-only" in text:
        return "Choose a path or operation inside the granted workspace and scope."
    if "no web search results" in text or "no news items" in text:
        return ("Change the query or source, or try another scope; report the provider "
                "failure instead of repeating the same call.")
    if "unknown" in text and "tool" in text:
        return "Use one of the available tool ids exactly as listed."
    if ("ability config" in text or "not configured" in text
            or "mariana_vision" in text or "configured endpoint" in text
            or ("needs an endpoint" in text)):
        return ("This ability has no configuration for the current runtime. Do not retry it; "
                "tell the user which setting or endpoint to configure, or use another tool.")
    if any(token in text for token in (
            "regular expression", "regex", "subpattern", "unbalanced parenthesis",
            "nothing to repeat", "bad character range")):
        return ("Fix the regular expression (for example escape a literal parenthesis as "
                "`App\\(`) or pass regex=false to search literally, then retry.")
    if ("is missing" in text or "needs" in text or "required" in text
            or "invalid" in text or "must be" in text):
        return ("Pass the tool's own keys directly inside input (for example "
                "{\"tool\": \"shell.exec\", \"input\": {\"command\": \"...\"}}); "
                "do not nest them under another input or arguments wrapper.")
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
    by_key = {_TOOL_KEY_NORMALIZE.sub("", item.lower()): item for item in candidates}
    key = _TOOL_KEY_NORMALIZE.sub("", wanted)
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
    key = _TOOL_KEY_NORMALIZE.sub("", wanted.lower())
    if not key:
        return ""
    for candidate in candidates:
        if _TOOL_KEY_NORMALIZE.sub("", candidate.lower()) == key:
            return candidate
    return ""


_KEY_NORMALIZE = re.compile(r"[-_\s]")
_TOOL_KEY_NORMALIZE = re.compile(r"[^a-z0-9]")
_NUMBER_PREFIX = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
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
        "include_summary": {"include_summary", "includesummary", "summary", "summaries",
                            "include_snippets", "includesnippets", "snippets"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "web.search": {
        "url": {"url", "feed", "feed_url"},
        "query": {"query", "q", "topic", "search", "term", "keywords"},
        "source": {"source", "provider", "engine"},
        "scope": {"scope", "kind", "mode", "category"},
        "region": {"region", "country", "locale"},
        "language": {"language", "lang"},
        "limit": {"limit", "count", "max", "max_results", "maxresults"},
        "date": {"date", "day", "published"},
        "domains": {"domains", "domain", "site", "sites", "include_domains",
                    "includedomains"},
        "exclude_domains": {"exclude_domains", "excludedomains", "exclude_sites",
                            "excludesites", "excluded_domains", "blocked_domains"},
        "since": {"since", "after", "from_date", "start_date"},
        "until": {"until", "before", "to_date", "end_date"},
        "recency": {"recency", "freshness", "recent", "time_range", "timerange"},
        "offset": {"offset", "skip", "start", "page_offset", "pageoffset"},
        "sort": {"sort", "order_by", "orderby", "sort_by", "sortby", "rank_by",
                 "ranking"},
        "max_per_domain": {"max_per_domain", "maxperdomain", "per_domain", "perdomain",
                           "max_per_site", "maxpersite"},
        "fetch_pages": {"fetch_pages", "fetchpages", "content_pages", "contentpages",
                        "extract_pages", "extractpages", "read_pages", "readpages",
                        "pages"},
        "max_page_chars": {"max_page_chars", "maxpagechars", "page_chars", "pagechars",
                           "max_chars", "maxchars"},
        "include_summary": {"include_summary", "includesummary", "summary", "summaries",
                            "include_snippets", "includesnippets", "snippets"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "browser.fetch": {
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
        "include_links": {"include_links", "links"},
        "include_forms": {"include_forms", "forms"},
        "include_aria": {"include_aria", "aria"},
        "include_headings": {"include_headings", "headings"},
        "include_meta": {"include_meta", "meta"},
        "include_frames": {"include_frames", "frames"},
        "include_console": {"include_console", "console"},
        "include_network": {"include_network", "network"},
        "include_errors": {"include_errors", "errors"},
        "include_selection": {"include_selection", "selection"},
        "console_limit": {"console_limit", "consolelimit"},
        "network_limit": {"network_limit", "networklimit"},
    },
    "browser.act": {
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "actions": {"actions", "steps", "script", "interactions"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
        "screenshot_path": {"screenshot_path", "screenshotpath", "image_path", "save_to"},
        "full_page": {"full_page", "fullpage", "full"},
        "include_links": {"include_links", "links"},
        "include_forms": {"include_forms", "forms"},
        "include_aria": {"include_aria", "aria"},
        "include_headings": {"include_headings", "headings"},
        "include_meta": {"include_meta", "meta"},
        "include_frames": {"include_frames", "frames"},
        "include_console": {"include_console", "console"},
        "include_network": {"include_network", "network"},
        "include_errors": {"include_errors", "errors"},
        "include_selection": {"include_selection", "selection"},
    },
    "browser.dom": {
        "action": {"action", "op", "operation"},
        "selector": {"selector", "target", "css", "element"},
        "value": {"value", "text", "content"},
        "attribute": {"attribute", "attr", "name"},
        "all": {"all", "all_matches", "every"},
        "url": {"url", "uri", "link", "href", "endpoint", "address"},
        "html_position": {"html_position", "position", "where"},
        "state": {"state", "wait_state", "condition"},
        "max_chars": {"maxchars", "max_chars", "maxlength", "max_length"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
    },
    "browser.eval": {
        "expression": {"expression", "script", "code", "js", "javascript"},
        "arg": {"arg", "argument", "args"},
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
        "forced_colors": {"forced_colors", "forcedcolors"},
        "contrast": {"contrast"},
        "pattern": {"pattern", "glob", "filter"},
        "kind": {"kind", "rule_kind"},
        "status": {"status", "status_code"},
        "body": {"body", "response_body"},
        "content_type": {"content_type", "contenttype", "mime"},
        "delay_ms": {"delay_ms", "delay", "latency"},
        "latitude": {"latitude", "lat"},
        "longitude": {"longitude", "lon", "lng"},
        "accuracy": {"accuracy"},
        "timezone": {"timezone", "timezone_id"},
        "permission": {"permission", "permissions"},
        "origin": {"origin"},
        "accept": {"accept", "accept_dialog"},
        "prompt_text": {"prompt_text", "prompttext"},
        "method": {"method"},
        "type": {"type", "resource_type"},
        "query": {"query", "search"},
        "limit": {"limit", "max"},
        "id": {"id", "rule_id"},
        "all": {"all"},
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
    "system.inspect": {
        "section": {"section", "view", "scope", "part"},
        "query": {"query", "search", "name", "filter"},
        "limit": {"limit", "count", "max"},
        "refresh": {"refresh", "rescan"},
    },
    "script.run": {
        "path": {*_PATH_ALIASES, "script", "file", "script_path"},
        "content": {"content", "code", "source", "script_content"},
        "language": {"language", "lang", "interpreter"},
        "args": {"args", "arguments"},
        "cwd": {"cwd", "workdir", "working_dir"},
        "venv": {"venv", "virtualenv", "env_path", "environment"},
        "create_venv": {"create_venv", "createvenv", "make_venv"},
        "requirements": {"requirements", "requirements_file"},
        "packages": {"packages", "install", "dependencies"},
        "timeout": {"timeout", "timeout_seconds", "seconds"},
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
        "max_chars": {"max_chars", "maxchars", "maxlength", "max_length", "chars"},
        "symbol": {"symbol", "symbol_name", "symbolname", "definition", "function",
                   "method", "class_name"},
        "ranges": {"ranges", "spans", "slices", "line_ranges"},
    },

    "file.patch": {
        "path": _PATH_ALIASES,
        "diff": {"diff", "patch", "unified", "unified_diff", "unifieddiff",
                 "patch_text", "diff_text"},
        "edits": {"edits", "changes", "replacements", "operations"},
        "expected_sha256": {"expected_sha256", "expectedsha256", "sha256", "hash",
                            "expected_hash"},
    },
    "file.move": {
        "from": {"from", "src", "source", "old_path", "oldpath", "source_path",
                 "sourcepath", "path"},
        "to": {"to", "dest", "destination", "target", "new_path", "newpath",
               "destination_path", "destinationpath"},
        "overwrite": {"overwrite", "replace", "force"},
    },
    "file.copy": {
        "from": {"from", "src", "source", "old_path", "oldpath", "source_path",
                 "sourcepath", "path"},
        "to": {"to", "dest", "destination", "target", "new_path", "newpath",
               "destination_path", "destinationpath"},
        "overwrite": {"overwrite", "replace", "force"},
    },
    "text.diff": {
        "left": {"left", "a", "from", "old", "original", "path", "left_path",
                 "leftpath", "file_a", "filea"},
        "right": {"right", "b", "to", "new", "other", "right_path", "rightpath",
                  "file_b", "fileb"},
        "left_text": {"left_text", "lefttext", "text_a", "texta", "a_text"},
        "right_text": {"right_text", "righttext", "text_b", "textb", "b_text"},
        "context": {"context", "context_lines", "contextlines", "surround", "around",
                    "n"},
        "ignore_whitespace": {"ignore_whitespace", "ignorewhitespace", "whitespace",
                              "ignore_ws", "ignorews"},
        "max_chars": {"max_chars", "maxchars", "maxlength", "max_length"},
    },
    "json.query": {
        "path": _PATH_ALIASES,
        "data": {"data", "json", "content", "document", "input_json", "payload"},
        "query": {"query", "q", "json_path", "jsonpath", "expression", "expr",
                  "select", "selector", "pointer"},
        "format": {"format", "kind"},
        "limit": {"limit", "count", "max", "max_results", "maxresults"},
        "max_chars": {"max_chars", "maxchars", "maxlength", "max_length"},
    },
    "json.validate": {
        "path": _PATH_ALIASES,
        "data": {"data", "json", "content", "document", "input_json", "payload"},
        "schema": {"schema", "input_schema", "inputschema", "json_schema",
                   "jsonschema"},
        "schema_path": {"schema_path", "schemapath", "schema_file", "schemafile"},
        "format": {"format", "kind"},
        "max_errors": {"max_errors", "maxerrors", "limit", "count", "max"},
    },
    "code.symbols": {
        "query": {"query", "q", "symbol", "name", "term", "search", "needle"},
        "path": _PATH_ALIASES,
        "mode": {"mode", "scope", "action"},
        "kind": {"kind", "kinds", "symbol_kind", "symbolkind"},
        "exact": {"exact", "exact_match", "exactmatch"},
        "max_results": {"max_results", "maxresults", "limit", "count", "max"},
    },
    "time.calc": {
        "action": {"action", "op", "operation", "mode"},
        "value": {"value", "input", "at", "datetime", "date", "time", "when",
                  "timestamp"},
        "start": {"start", "from", "a", "earlier", "since"},
        "end": {"end", "to", "b", "later", "until"},
        "amount": {"amount", "delta", "by", "number", "count", "n"},
        "unit": {"unit", "units", "granularity", "period"},
        "timezone": {"timezone", "tz", "zone", "time_zone", "timezone_name"},
        "format": {"format", "fmt", "pattern", "strftime"},
    },
    "archive.list": {
        "path": _PATH_ALIASES,
        "limit": {"limit", "count", "max", "max_entries", "maxentries"},
    },
    "archive.extract": {
        "path": _PATH_ALIASES,
        "destination": {"destination", "dest", "to", "output", "target", "folder"},
        "members": {"members", "files", "only", "include", "entries"},
        "overwrite": {"overwrite", "replace", "force"},
        "max_files": {"max_files", "maxfiles", "limit", "count", "max"},
        "max_bytes": {"max_bytes", "maxbytes", "limit_bytes", "limitbytes"},
    },
    "archive.create": {
        "path": _PATH_ALIASES,
        "sources": {"sources", "files", "inputs", "paths", "from", "include"},
        "format": {"format", "kind", "type"},
        "overwrite": {"overwrite", "replace", "force"},
        "base": {"base", "root", "prefix"},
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
        "context": {"context", "context_lines", "contextlines", "before_after", "surround"},
        "files_only": {"files_only", "filesonly", "names_only", "namesonly",
                       "filenames_only", "filenamesonly", "files"},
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
        "columns": {"columns", "column", "fields", "select", "projection"},
        "offset": {"offset", "skip", "start"},
    },
    "csv.write": {
        "path": _PATH_ALIASES,
        "rows": {"rows", "records", "data", "values", "items"},
        "columns": {"columns", "column", "fields"},
        "delimiter": {"delimiter", "sep", "separator"},
        "header": {"header", "has_header", "hasheader"},
        "append": {"append", "extend"},
        "expected_sha256": {"expected_sha256", "expectedsha256", "sha256", "hash",
                            "expected_hash"},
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
# Pre-normalise the alias spellings once: normalise_tool_arguments runs on every
# model tool call and previously rebuilt these regex-derived keys each time.
_TOOL_ALIAS_KEYS = {
    tool_id: tuple(
        (canonical, tuple(_KEY_NORMALIZE.sub("", str(spelling)).lower()
                          for spelling in spellings))
        for canonical, spellings in aliases.items()
    )
    for tool_id, aliases in _TOOL_ALIASES.items()
}

# The key a bare string argument means for each tool ({"tool": "file.read",
# "input": "src/main.py"} is a common model shortcut).
_TOOL_PRIMARY_ARGUMENT = {
    "http.fetch": "url", "news.headlines": "query", "web.search": "query",
    "browser.fetch": "url", "download.fetch": "url",
    "code.outline": "path", "code.verify": "commands",
    "browser.act": "url", "browser.screenshot": "url",
    "browser.dom": "selector", "browser.eval": "expression",
    "browser.context": "action", "browser.session": "action",
    "file.read": "path", "file.write": "path", "file.edit": "path",
    "file.delete": "path", "file.list": "path", "file.tree": "path",
    "file.patch": "diff", "file.move": "from", "file.copy": "from",
    "file.search": "query", "code.diagnostics": "path", "git.inspect": "path",
    "csv.read": "path", "csv.write": "path", "sqlite.query": "sql",
    "text.diff": "left", "json.query": "path", "json.validate": "path",
    "code.symbols": "query", "time.calc": "value",
    "archive.list": "path", "archive.extract": "path", "archive.create": "path",
    "shell.exec": "command",
    "math.eval": "expression", "skill.read": "name", "file.inspect": "path",
    "image.inspect": "path", "vision.analyze": "path",
    "env.inspect": "path", "env.create": "path", "env.run": "command",
    "script.run": "path", "system.inspect": "section",
    "agent.swarm": "task", "ask_user": "question",
    "agent.delegate": "task",
    "go_to_definition": "symbol", "find_references": "symbol",
    "get_code_actions": "path", "apply_code_action": "path",
}

# Keys every call to the tool needs before it can do useful work.  Catching a
# missing one here produces a precise correction prompt instead of a failed
# execution that the model has to diagnose from an error string.
_REQUIRED_TOOL_INPUTS = {
    "http.fetch": ("url",), "web.search": ("query",), "browser.fetch": ("url",),
    "download.fetch": ("url",),
    "code.outline": ("path",), "code.verify": (),
    "browser.act": ("url",), "browser.screenshot": ("url",),
    "browser.dom": ("selector",), "browser.eval": ("expression",),
    "browser.context": ("action",), "browser.session": ("action",),
    "file.read": ("path",), "file.write": ("path", "content"),
    "file.edit": ("path", "old", "new"), "file.delete": ("path",),
    "file.move": ("from", "to"), "file.copy": ("from", "to"),
    "file.search": ("query",), "sqlite.query": ("sql",),
    "shell.exec": ("command",), "math.eval": ("expression",),
    "csv.read": ("path",), "csv.write": ("path", "rows"),
    "archive.list": ("path",), "archive.extract": ("path",),
    "archive.create": ("path", "sources"), "code.symbols": ("query",),
    "skill.read": ("name",), "file.inspect": ("path",),
    "image.inspect": ("path",), "vision.analyze": ("path", "question"),
    "env.run": ("command",),
    "script.run": ("path",),
    "ask_user": ("question",),
    "agent.delegate": ("task",),
    "go_to_definition": ("symbol",), "find_references": ("symbol",),
    "get_code_actions": ("path",), "apply_code_action": ("path", "action"),
}
# Service tools are not AML abilities, so execute_ability is not their entry
# point; their executors keep their own validation messages.  These keys are still
# marked required in model prompts so a call is framed correctly the first time.
_PROMPT_REQUIRED_INPUTS = {
    "skill.search": ("query",),
    "spill.read": ("spill_id",),
    "traffic.search": ("query",),
    "traffic.get": ("id",),
    "traffic.replay": ("id",),
    "remote.read": ("connection_id", "path"),
    "remote.search": ("connection_id", "query"),
    "remote.write": ("connection_id", "path", "content"),
    "remote.exec": ("connection_id", "command"),
    "shell.send": ("session_id",),
    "shell.read": ("session_id",),
    "shell.close": ("session_id",),
    "mission.expand": ("target",),
    "mission.restore": ("node_id",),
}
# Empty is a meaningful value for these keys: an empty file is intentional, and
# an empty replacement deletes the matched block.  The key must still be present.
_EMPTY_ALLOWED_TOOL_INPUTS = frozenset({"content", "new", "question"})

_TOOL_INT_ARGUMENTS = frozenset({
    "start_line", "end_line", "limit", "max_results", "max_entries", "depth",
    "timeout", "max_chars", "max_rows", "max_agents", "max_steps", "max_seconds",
    "rounds", "max_tokens", "rows", "count", "max_files", "preview_chars",
    "width", "height", "ms", "max_symbols", "max_commands", "index", "expires",
    "offset", "max_per_domain", "fetch_pages", "max_page_chars",
    "context", "max_errors", "max_files", "max_bytes", "console_limit", "network_limit",
    "delay_ms", "click_count", "steps",
})
_TOOL_FLAG_ARGUMENTS = frozenset({
    "regex", "case_sensitive", "recursive", "replace_all", "staged", "header",
    "include_summary", "write", "memory", "ipc", "translate", "allow_free_text",
    "ocr", "full_page", "include_links", "include_forms", "include_aria",
    "include_headings", "include_meta", "include_frames", "include_console",
    "include_network", "include_errors", "include_selection", "accept",
    "install", "upgrade_pip", "shell", "screenshot", "fail_fast",
    "all", "offline", "http_only", "secure", "enter", "files_only",
    "ignore_whitespace", "exact", "append", "overwrite",
})
_TOOL_LIST_ARGUMENTS = frozenset({"tasks", "agents", "tools", "writes", "headers", "params",
                                  "options", "actions", "commands", "ranges",
                                  "domains", "exclude_domains", "edits", "columns",
                                  "sources", "members", "rows"})
_STRIPPED_STRING_ARGUMENTS = frozenset({
    "path", "query", "include", "pattern", "command", "url", "sql", "expression",
    "name", "action", "question", "endpoint", "model", "api_key_env", "venv",
    "kind", "screenshot_path", "expected_sha256", "cwd", "symbol", "window",
    "domains", "exclude_domains", "since", "until", "recency", "sort",
    "destination", "from", "to", "left", "right", "schema_path", "timezone",
    "unit", "format", "mode",
})

# Keys whose value is always a single scalar.  When a model nests a wrapper
# ({"command": {"input": {"command": "ls"}}}) under one of these, unwrap it.
_SCALAR_TOOL_ARGUMENTS = frozenset({
    "command", "path", "query", "url", "name", "expression", "sql", "question",
    "cwd", "symbol", "window", "from", "to", "destination", "value", "start",
    "end", "timezone", "unit", "mode", "kind", "left", "right", "schema_path",
})


def _unwrap_nested_argument(tool_id: str, result: dict) -> dict:
    """Unwrap a wrapper dict nested inside a single scalar argument.

    A model that misreads the action envelope sometimes sends
    ``{"command": {"input": {"command": "ls"}}}``.  The outer key was right
    but the value is another copy of the envelope; running ``str(dict)`` as a
    shell command would execute a Python repr.  Only scalar keys are touched
    and only when the inner object clearly repeats the same key or one of the
    input wrappers.
    """
    for _pass in range(3):
        changed = False
        for key in list(result):
            if key not in _SCALAR_TOOL_ARGUMENTS:
                continue
            inner = result.get(key)
            for _depth in range(3):
                if not isinstance(inner, dict):
                    break
                if key in inner and len(inner) == 1:
                    inner = inner[key]
                    continue
                wrappers = [name for name in _INPUT_WRAPPER_KEYS if name in inner]
                if len(inner) == 1 and wrappers:
                    inner = inner[wrappers[0]]
                    continue
                if len(inner) == 1:
                    only_key, only = next(iter(inner.items()))
                    if isinstance(only, dict):
                        inner = only
                        continue
                    if only_key in {"value", "text", "string"} and isinstance(only, str):
                        inner = only
                        continue
                break
            if isinstance(inner, str) and result.get(key) is not inner:
                result[key] = inner
                changed = True
        if not changed:
            break
    return result


def _lexical_path(value) -> str:
    """An absolute path without following symlinks, for PATH comparisons."""
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(value))))


def _requested_seconds(value) -> float | None:
    """The timeout a model asked for before capping, for an honest result."""
    if value in (None, ""):
        return None
    match = _NUMBER_PREFIX.match(clean_tool_text(str(value)).strip())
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
        match = _NUMBER_PREFIX.match(text)
        if match:
            raw = match.group(0)
    try:
        seconds = float(raw)
    except (TypeError, ValueError) as error:
        raise ToolError(f"{label} must be a number of seconds") from error
    if not math.isfinite(seconds):
        raise ToolError(f"{label} must be a finite number of seconds")
    return max(1.0, min(maximum, seconds))


def _read_budget(value) -> int:
    """Per-call character budget for file.read (default 3,600, up to 20,000)."""
    if value in (None, ""):
        return READ_CHUNK_CHARS
    try:
        budget = int(float(clean_tool_text(str(value)).strip()))
    except (TypeError, ValueError, OverflowError):
        return READ_CHUNK_CHARS
    return max(200, min(MAX_READ_CHUNK_CHARS, budget))


def _read_spans(value) -> list[tuple[int, int]]:
    """Normalised (start, end) pairs from a file.read ranges argument."""
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError) as error:
            raise ToolError(
                "file.read ranges must be a list of [start_line, end_line] pairs") from error
    if isinstance(value, dict):
        value = value.get("ranges") or []
    if not isinstance(value, list) or not value:
        raise ToolError("file.read ranges must be a list of [start_line, end_line] pairs")
    if len(value) > MAX_READ_RANGES:
        raise ToolError(f"file.read accepts at most {MAX_READ_RANGES} ranges")
    spans: list[tuple[int, int]] = []
    for item in value:
        if isinstance(item, dict):
            raw_start = item.get("start_line", item.get("start", 1))
            raw_end = item.get("end_line", item.get("end", raw_start))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_start, raw_end = item[0], item[1]
        else:
            raise ToolError("Each file.read range must be [start_line, end_line]")
        try:
            start = int(raw_start)
            end = int(raw_end)
        except (TypeError, ValueError, OverflowError) as error:
            raise ToolError("file.read range lines must be integers") from error
        if start < 1 or end < start:
            raise ToolError("file.read ranges need 1 <= start_line <= end_line")
        spans.append((start, end))
    return spans


def vision_configuration(config=None) -> dict:
    """Whether vision.analyze has an endpoint and model, without exposing keys."""
    cfg = config if isinstance(config, dict) else {}
    endpoint = str(cfg.get("endpoint") or os.environ.get(
        "MARIANA_VISION_ENDPOINT", "")).strip()
    model = str(cfg.get("model") or os.environ.get(
        "MARIANA_VISION_MODEL", "")).strip()
    key_env = str(cfg.get("api_key_env") or os.environ.get(
        "MARIANA_VISION_KEY_ENV", "OPENAI_API_KEY")).strip()
    return {
        "configured": bool(endpoint and model),
        "model": model,
        "has_api_key": bool(key_env and os.environ.get(key_env)),
        "key_env": key_env,
    }


def visual_environment() -> dict:
    """Cheap, secret-free probe of how an agent can see pixels on this host."""
    import platform

    capture_names = ("import", "magick", "xwd", "grim", "wayshot", "gnome-screenshot",
                     "spectacle", "scrot", "maim", "flameshot", "screencapture")
    helper_names = ("xprop", "xdotool", "wmctrl", "hyprctl", "swaymsg", "i3-msg",
                    "kdotool", "slurp", "gdbus", "osascript", "powershell", "pwsh",
                    "convert", "tesseract")
    tools = {name: bool(shutil.which(name)) for name in (*capture_names, *helper_names)}
    pillow = importlib.util.find_spec("PIL") is not None
    vision = vision_configuration()
    system = platform.system()
    x11 = bool(os.environ.get("DISPLAY"))
    wayland = bool(os.environ.get("WAYLAND_DISPLAY")) or str(
        os.environ.get("XDG_SESSION_TYPE") or "").strip().lower() == "wayland"
    if system == "Darwin":
        session = "macos"
    elif system == "Windows":
        session = "windows"
    elif wayland:
        session = "wayland"
    elif x11:
        session = "x11"
    else:
        session = "headless"
    capture_tools = [name for name in capture_names if tools.get(name)]
    methods: list[str] = []
    window_capture = False
    region_capture = False
    if system == "Darwin":
        if tools.get("screencapture"):
            methods += ["screencapture", "screencapture-window", "screencapture-region"]
            window_capture = region_capture = True
    elif system == "Windows":
        if pillow:
            methods += ["pillow", "pillow-window", "pillow-region"]
            window_capture = region_capture = True
        if tools.get("powershell") or tools.get("pwsh"):
            methods.append("powershell")
            region_capture = True
    elif session == "wayland":
        geometry_helpers = bool(
            tools.get("hyprctl") or tools.get("swaymsg") or tools.get("i3-msg")
            or tools.get("kdotool"))
        if tools.get("grim"):
            methods.append("grim")
            region_capture = True
            if geometry_helpers:
                methods.append("grim-window")
                window_capture = True
        if tools.get("wayshot"):
            methods.append("wayshot")
        if tools.get("gnome-screenshot"):
            methods += ["gnome-screenshot", "gnome-screenshot-window"]
            window_capture = True
        if tools.get("spectacle"):
            methods += ["spectacle", "spectacle-window", "spectacle-region"]
            window_capture = region_capture = True
        if x11 and (tools.get("import") or tools.get("magick")):
            methods += ["import-root", "import-window"]
            window_capture = True
        if tools.get("gdbus"):
            methods.append("portal")
    elif session == "x11":
        if tools.get("import") or tools.get("magick"):
            methods += ["import-root", "import-window", "import-region"]
            window_capture = region_capture = True
        if tools.get("scrot"):
            methods += ["scrot", "scrot-active", "scrot-region"]
            window_capture = region_capture = True
        if tools.get("maim"):
            methods += ["maim", "maim-window", "maim-region"]
            window_capture = region_capture = True
        if tools.get("gnome-screenshot"):
            methods += ["gnome-screenshot", "gnome-screenshot-window"]
            window_capture = True
        if tools.get("spectacle"):
            methods += ["spectacle", "spectacle-window", "spectacle-region"]
            window_capture = region_capture = True
        if tools.get("xwd") and (tools.get("convert") or tools.get("magick")):
            methods.append("xwd")
    if pillow and session != "headless":
        methods.append("pillow")
    methods = list(dict.fromkeys(methods))
    available = bool(methods)
    hint = ""
    if session == "headless":
        hint = ("No display session (DISPLAY and WAYLAND_DISPLAY are unset); use "
                "browser.screenshot for web pages or run inside a graphical session.")
    elif system == "Darwin" and not available:
        hint = "Install the Xcode command line tools for screencapture or install Pillow."
    elif not available:
        hint = ("Install ImageMagick (import), scrot, maim or grim/gnome-screenshot/"
                "spectacle, or Pillow for screen capture.")
    return {
        "platform": system,
        "session": session,
        "display": {"x11": x11, "wayland": wayland, "session": session},
        "screenshot": {
            "tools": capture_tools,
            "pillow": pillow,
            "available": available,
            "methods": methods,
            "window_capture": window_capture,
            "region_capture": region_capture,
            "ability": "screen.capture",
            "hint": hint,
        },
        "image_analysis": {"pillow": pillow, "ocr": tools.get("tesseract", False)},
        "vision": {
            "configured": vision["configured"],
            "model": vision["model"],
            "has_api_key": vision["has_api_key"],
        },
    }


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


_INPUT_WRAPPER_KEYS = ("input", "arguments", "args", "parameters", "payload")


def _wrapped_input_object(value) -> dict | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = clean_tool_text(value).strip()
        if text[:1] in {"{", "["}:
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError):
                return None
            if isinstance(parsed, dict):
                return parsed
    return None


def _explicit_tool_keys(tool_id: str, params=None) -> set[str]:
    keys: set[str] = set()
    for field in params if isinstance(params, list) else []:
        if isinstance(field, dict) and field.get("key"):
            keys.add(str(field["key"]))
    meta = ABILITY_TYPES.get(tool_id)
    if isinstance(meta, dict):
        for field in meta.get("params", []) or []:
            if isinstance(field, dict) and field.get("key"):
                keys.add(str(field["key"]))
    keys.update(_REQUIRED_TOOL_INPUTS.get(tool_id, ()))
    return keys


def _declared_tool_keys(tool_id: str, params=None, explicit=None) -> set[str]:
    keys = set(explicit) if explicit is not None else _explicit_tool_keys(tool_id, params)
    for canonical, spellings in _TOOL_ALIASES.get(tool_id, {}).items():
        keys.add(canonical)
        keys.update(str(item) for item in spellings)
    primary = _TOOL_PRIMARY_ARGUMENT.get(tool_id)
    if primary:
        keys.add(primary)
    return keys


def _unwrap_input_wrappers(tool_id: str, result: dict, params=None) -> dict:
    """Unwrap arguments a model or provider nested under input/arguments.

    Native tool calls and some prompted replies wrap the real keys in one more
    ``{"input": {...}}`` object (or ``arguments``/``args``/``parameters``).
    Unwrap only when the wrapper is not a real parameter of the tool, so a
    legitimate free-form ``params`` key or an external tool's own ``input``
    parameter keeps its value.
    """
    explicit = _explicit_tool_keys(tool_id, params)
    declared = _declared_tool_keys(tool_id, params, explicit)
    known = declared
    for _ in range(3):
        changed = False
        for key in _INPUT_WRAPPER_KEYS:
            if key not in result or key in explicit:
                continue
            inner = _wrapped_input_object(result.get(key))
            if inner is None:
                continue
            shared = bool(set(inner) & known)
            # A wrapper spelling that is also an alias (http.fetch payload ->
            # body, sqlite.query parameters -> params) is only a wrapper when
            # its inner object contains a key the tool actually understands.
            if key in declared and not shared:
                continue
            outer = {name: value for name, value in result.items() if name != key}
            if outer and known and not shared:
                continue
            result = {**inner, **outer}
            changed = True
            break
        if not changed:
            break
    return result


def normalise_tool_arguments(tool_id: str, arguments, params=None) -> dict:
    """Map the argument spellings models use onto the ability's real keys.

    A missing ``file_path``, a camelCase ``startLine`` or an extra ``input``
    wrapper around the real keys is a model habit, not a tool failure.
    Normalising here also lets the read cache deduplicate calls that were
    semantically identical but spelled differently, and makes the IDE, the flow
    runtime and the swarm behave the same way.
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
    result = _unwrap_input_wrappers(tool_id, result, params)
    result = _unwrap_nested_argument(tool_id, result)
    key_lookup = {_KEY_NORMALIZE.sub("", str(key)).lower(): key for key in result}
    for canonical, spellings in _TOOL_ALIAS_KEYS.get(tool_id, ()):
        if canonical in result:
            continue
        for spelling in spellings:
            original = key_lookup.get(spelling)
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
    if tool_id == "file.read" and "ranges" in result and isinstance(result["ranges"], str):
        try:
            result["ranges"] = json.loads(result["ranges"])
        except (TypeError, ValueError):
            pass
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


def format_tool_inputs(tool_id: str, params=None, fallback: str = "") -> str:
    """Model-facing input keys with required keys marked ``(required)``."""
    keys: list[str] = []
    for field in params if isinstance(params, list) else []:
        if isinstance(field, dict):
            key = str(field.get("key") or "").strip()
            if key and key not in keys:
                keys.append(key)
    if not keys:
        meta = ABILITY_TYPES.get(tool_id) or {}
        for field in meta.get("params", []) or []:
            if isinstance(field, dict):
                key = str(field.get("key") or "").strip()
                if key and key not in keys:
                    keys.append(key)
    if not keys:
        return fallback or "none"
    required = set(required_arguments(tool_id))
    required.update(_PROMPT_REQUIRED_INPUTS.get(tool_id, ()))
    for field in params if isinstance(params, list) else []:
        if (isinstance(field, dict) and field.get("required") is True
                and field.get("key")):
            required.add(str(field["key"]))
    return ", ".join(f"{key} (required)" if key in required else key for key in keys)


def describe_abilities() -> dict:
    return ABILITY_TYPES


def execute_ability(ability: dict, node_input, context: dict, root: Path,
                    dry_run: bool = False, files_root: Path | None = None,
                    cancelled=None, deny: list[str | Path] | None = None,
                    os_access: bool = False, permissions: dict | None = None,
                    confirm=None, on_output=None, browser=None,
                    env_allow=None, network_allow=None, network_deny=None,
                    on_http=None, memory_mb: int = 0, cpu_seconds: int = 0) -> dict:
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
        if ability_type in {"news.headlines", "web.search"} and node_input not in (None, ""):
            params.setdefault("query", node_input)
        else:
            params["input"] = node_input
            primary = _TOOL_PRIMARY_ARGUMENT.get(ability_type)
            if primary:
                params.setdefault(primary, node_input)
    configured = ability.get("config") or {}
    if ability_type in {"http.fetch", "news.headlines", "web.search", "browser.fetch", "browser.act",
                       "browser.screenshot", "browser.dom", "browser.eval",
                       "browser.context", "browser.session", "vision.analyze",
                       "download.fetch"}:
        # Network reach is an author decision, never something a model can widen per call.
        params["allow_private"] = (
            _truthy(configured.get("allow_private"), False) or os_access
        )
        # Host policies come from the server/workspace policy, never model input.
        for key, value in (("network_allow", network_allow), ("network_deny", network_deny)):
            source = value if value is not None else configured.get(key)
            if source:
                params[key] = [str(item) for item in source][:128]
            else:
                params.pop(key, None)
    env_source = env_allow if env_allow is not None else configured.get("env_allow")
    if env_source:
        params["env_allow"] = [str(item) for item in env_source][:128]
    else:
        params.pop("env_allow", None)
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
    try:
        limit_memory = max(0, min(1_048_576, int(
            memory_mb or configured.get("memory_mb") or 0)))
        limit_cpu = max(0, min(86_400, int(
            cpu_seconds or configured.get("cpu_seconds") or 0)))
    except (TypeError, ValueError):
        limit_memory, limit_cpu = 0, 0
    runner = _AbilityRunner(root, dry_run, files_root=files_root, cancelled=cancelled,
                            deny=deny, os_access=os_access, on_output=on_output,
                            browser=browser, env_allow=params.get("env_allow"),
                            network_allow=params.get("network_allow"),
                            network_deny=params.get("network_deny"),
                            on_http=on_http, memory_mb=limit_memory,
                            cpu_seconds=limit_cpu)
    executor = getattr(runner, ability_type.replace(".", "_"), None)
    if not callable(executor):
        raise ToolError(
            f"Ability {ability_type!r} is declared in AML but has no executor; "
            "add the matching method to _AbilityRunner")
    result = executor(params, context)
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


def _accept_text_bytes(value: bytes) -> bool:
    """Reject binary files from the text caches on their first 4 KB."""
    return b"\x00" not in value[:4096]


def _text_bytes(path: Path, max_bytes: int = MAX_SEARCH_FILE_BYTES) -> bytes | None:
    """Read a small textual file through the process-wide hot cache."""
    data, _ = read_cached(path, max_bytes, accept=_accept_text_bytes)
    return data


def _literal_match_lines(decoded, needle: str, case_sensitive: bool, limit: int):
    """1-based line numbers containing a literal needle, ascending, at most limit.

    Returns ``None`` when the whole-text fast path does not apply: non-ASCII
    case-insensitive text (where ``lower()`` can change offsets).  A needle
    without line-ending characters cannot span two ``splitlines`` lines, so
    scanning ``decoded.text`` finds exactly the lines the per-line loop finds
    while paying one C-level search per file instead of a Python iteration and
    a ``lower()`` allocation per line.
    """
    if limit <= 0:
        return []
    text = decoded.text
    if case_sensitive:
        source, target = text, needle
    elif text.isascii() and needle.isascii():
        source, target = text.lower(), needle
    else:
        return None
    starts = decoded.starts
    found: list[int] = []
    position = source.find(target)
    while position != -1:
        index = bisect_right(starts, position) - 1
        found.append(index + 1)
        if len(found) >= limit:
            break
        following = starts[index + 1] if index + 1 < len(starts) else len(source)
        position = source.find(target, following)
    return found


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


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes atomically: a crash leaves the old file or the complete new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    HOT_CACHE.invalidate(str(path))


def _copy_file_atomic(source: Path, destination: Path) -> None:
    """Copy one file atomically without loading its bytes into memory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    HOT_CACHE.invalidate(str(destination))


def _decode_text_bytes(raw: bytes) -> str | None:
    """Decode UTF-8 or BOM-marked UTF-16 text; ``None`` for binary or other bytes."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            return None
    if b"\x00" in raw[:4096] and not raw.startswith(b"\xef\xbb\xbf"):
        return None
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


def _normalised_relative(value) -> str:
    """A model-supplied relative path without quotes, ``./``, or Windows slashes."""
    text = str(value or "").strip().strip("`'\"")
    if text.startswith("file://"):
        text = urllib.parse.unquote(text[7:])
    text = text.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _patch_diff_paths(diff: str, limit: int = 64) -> list[str]:
    """The target paths named by a unified diff's ``+++`` headers, bounded."""
    paths: list[str] = []
    for line in str(diff or "").splitlines():
        if not line.startswith("+++ "):
            continue
        token = line[4:]
        if "\t" in token:
            token = token.split("\t", 1)[0]
        token = token.strip()
        if token.startswith('"') and token.endswith('"') and len(token) >= 2:
            try:
                token = json.loads(token)
            except ValueError:
                token = token[1:-1]
        token = token.replace("\\", "/")
        if token.startswith("b/"):
            token = token[2:]
        if not token or token == "/dev/null":
            continue
        token = _normalised_relative(token)
        if token and token not in paths:
            paths.append(token)
        if len(paths) >= max(1, int(limit)):
            break
    return paths


def _archive_default_destination(path: str) -> str:
    """The folder an archive extracts into when no destination is given."""
    text = _normalised_relative(path)
    if not text:
        return "."
    lower = text.lower()
    for suffix, _fmt in _ARCHIVE_FORMATS:
        if lower.endswith(suffix):
            stripped = text[: len(text) - len(suffix)]
            return stripped or "."
    return f"{text}.extracted"


def tool_write_targets(tool_type: str, arguments: dict, limit: int = 64) -> list[str]:
    """Relative paths a write-like tool call is expected to change.

    This is a planning helper shared by swarm write-scope checks and the IDE's
    per-file snapshots; the executor still enforces the sandbox itself.
    """
    args = arguments if isinstance(arguments, dict) else {}
    kind = str(tool_type or "")

    def add(value, output: list[str]) -> None:
        path = _normalised_relative(value)
        if path and path not in output and len(output) < limit:
            output.append(path)

    if kind in {"file.write", "file.edit", "file.delete", "csv.write", "archive.create"}:
        output: list[str] = []
        add(args.get("path"), output)
        return output
    if kind == "file.patch":
        output = []
        diff = args.get("diff")
        if isinstance(diff, str) and diff.strip():
            for path in _patch_diff_paths(diff, limit):
                add(path, output)
        if not output:
            add(args.get("path"), output)
        return output
    if kind == "file.move":
        output = []
        add(args.get("from"), output)
        add(args.get("to"), output)
        return output
    if kind == "file.copy":
        output = []
        add(args.get("to"), output)
        return output
    if kind == "archive.extract":
        destination = args.get("destination")
        if not destination:
            destination = _archive_default_destination(str(args.get("path") or ""))
        output = []
        add(destination, output)
        return output
    if kind == "download.fetch":
        output = []
        add(args.get("path"), output)
        return output
    return []


_HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")


def _diff_header_path(value: str, prefix: str) -> str:
    """The path from a ``---``/``+++`` header, without a timestamp or ``a/`` prefix."""
    text = str(value or "").strip()
    if "\t" in text:
        text = text.split("\t", 1)[0].strip()
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        try:
            text = json.loads(text)
        except ValueError:
            text = text[1:-1]
    text = text.replace("\\", "/")
    if text == "/dev/null":
        return text
    if text.startswith(prefix):
        text = text[len(prefix):]
    while text.startswith("./"):
        text = text[2:]
    return text


def _parse_unified_diff(diff: str) -> list[dict]:
    """Parse a unified diff into file sections with validated hunks."""
    if not isinstance(diff, str) or not diff.strip():
        raise ToolError("The unified diff is empty")
    lines = diff.splitlines()
    files: list[dict] = []
    current: dict | None = None
    index = 0

    def malformed(message: str, line_number: int) -> ToolError:
        return ToolError(f"Malformed unified diff at line {line_number}: {message}")

    while index < len(lines):
        raw = lines[index].rstrip("\r")
        if raw.startswith("--- "):
            old = _diff_header_path(raw[4:], "a/")
            if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
                raise malformed("'---' must be followed by a '+++' header", index + 1)
            new = _diff_header_path(lines[index + 1][4:], "b/")
            current = {"old": old, "new": new, "hunks": []}
            files.append(current)
            index += 2
            continue
        match = _HUNK_HEADER.match(raw)
        if match:
            if current is None:
                raise malformed("hunk appears before any '---'/'+++' headers", index + 1)
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            header_line = index + 1
            index += 1
            entries: list[dict] = []
            old_seen = 0
            new_seen = 0
            while old_seen < old_count or new_seen < new_count:
                if index >= len(lines):
                    raise malformed(
                        f"hunk starting at line {header_line} ends before its "
                        f"declared {old_count} old and {new_count} new lines",
                        len(lines))
                text = lines[index].rstrip("\r")
                if text.startswith("\\ No newline at end of file"):
                    if entries:
                        entries[-1]["no_newline"] = True
                    index += 1
                    continue
                if text == "":
                    tag, content = " ", ""
                else:
                    tag, content = text[0], text[1:]
                if tag == " ":
                    if old_seen >= old_count or new_seen >= new_count:
                        raise malformed(
                            "context line exceeds the hunk line counts", index + 1)
                    old_seen += 1
                    new_seen += 1
                elif tag == "-":
                    if old_seen >= old_count:
                        raise malformed(
                            "deletion exceeds the hunk old-line count", index + 1)
                    old_seen += 1
                elif tag == "+":
                    if new_seen >= new_count:
                        raise malformed(
                            "addition exceeds the hunk new-line count", index + 1)
                    new_seen += 1
                else:
                    raise malformed(
                        "expected a context, '+' or '-' line", index + 1)
                entries.append({"tag": tag, "text": content, "no_newline": False})
                index += 1
            if index < len(lines) and lines[index].startswith("\\ No newline"):
                if entries:
                    entries[-1]["no_newline"] = True
                index += 1
            current["hunks"].append({
                "old_start": old_start, "old_count": old_count,
                "new_start": new_start, "new_count": new_count,
                "entries": entries, "line": header_line,
            })
            continue
        index += 1
    if not files:
        raise ToolError(
            "No file headers found in the diff; expected unified diff lines starting "
            "with '---' and '+++'")
    for item in files:
        if not item["hunks"]:
            raise ToolError(f"The diff for {item['new'] or item['old']} has no hunks")
    return files


def _apply_unified_hunks(text: str, hunks: list[dict], label: str
                         ) -> tuple[str, int, int]:
    """Apply validated hunks to text with exact context matching."""
    original = text.splitlines(keepends=True)
    line_ending = "\r\n" if any(line.endswith("\r\n") for line in original[:20]) else "\n"
    output: list[str] = []
    cursor = 0
    added = 0
    removed = 0
    for hunk in hunks:
        old_start = hunk["old_start"]
        old_count = hunk["old_count"]
        start = old_start - 1 if old_count > 0 else old_start
        if start < cursor:
            raise ToolError(
                f"Hunks overlap in {label} near line {old_start}; regenerate the diff "
                "from the current file")
        if start > len(original):
            raise ToolError(
                f"Hunk in {label} starts at line {old_start}, past the end of the file "
                f"({len(original)} lines); read the file again")
        output.extend(original[cursor:start])
        position = start
        for entry in hunk["entries"]:
            tag = entry["tag"]
            expected = entry["text"]
            if tag in {" ", "-"}:
                if position >= len(original):
                    raise ToolError(
                        f"Hunk in {label} at line {position + 1} expects {expected!r} "
                        "but the file ended; read the file again and regenerate the diff")
                current = original[position]
                actual = current.rstrip("\r\n")
                if actual != expected:
                    raise ToolError(
                        f"Hunk in {label} near line {position + 1} does not match the "
                        f"current file: expected {expected!r}, found {actual!r}. Read "
                        "the file again and regenerate the diff.")
                if tag == " ":
                    output.append(actual if entry["no_newline"] else current)
                else:
                    removed += 1
                position += 1
            else:
                if output and not output[-1].endswith(("\n", "\r")):
                    output.append(line_ending)
                output.append(expected if entry["no_newline"] else expected + line_ending)
                added += 1
        cursor = position
    output.extend(original[cursor:])
    return "".join(output), added, removed


def _diff_line_counts(before: str, after: str) -> tuple[int, int]:
    """Added and removed line counts between two texts."""
    left = before.splitlines()
    right = after.splitlines()
    added = 0
    removed = 0
    matcher = difflib.SequenceMatcher(None, left, right)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            removed += i2 - i1
        if tag in {"replace", "insert"}:
            added += j2 - j1
    return added, removed


_JSON_IDENTIFIER = re.compile(r"[A-Za-z_$][A-Za-z0-9_$-]*")
_JSON_INDEX = re.compile(r"-?\d+")
_JSON_FILTER = re.compile(
    r"^@((?:\.[A-Za-z_$][A-Za-z0-9_$-]*|\[(?:\d+|'[^']*'|\"[^\"]*\")\])*)\s*"
    r"(?:(==|!=|>=|<=|>|<)\s*(.+))?$")


def _json_path_label(base: str, key) -> str:
    """A readable JSON path for one key or list index."""
    if isinstance(key, int):
        return f"{base}[{key}]"
    text = str(key)
    if _JSON_IDENTIFIER.fullmatch(text):
        return f"{base}.{text}"
    return f"{base}[{json.dumps(text, ensure_ascii=False)}]"


def _json_unquote(text: str) -> str:
    """A Python/JSON string literal from a query expression."""
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        raise ToolError(f"Invalid quoted string {text!r} in json.query") from None
    if not isinstance(value, str):
        raise ToolError(f"Expected a quoted string in json.query, got {text!r}")
    return value


def _split_json_path(text: str, start: int) -> tuple[str, int]:
    """Read a quoted key starting at ``start``; return value and next index."""
    quote = text[start]
    index = start + 1
    escaped = False
    while index < len(text):
        char = text[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == quote:
            return _json_unquote(text[start:index + 1]), index + 1
        index += 1
    raise ToolError(f"Unclosed quote in json.query expression {text!r}")


def _parse_json_filter(raw: str) -> dict:
    """Parse ``@.field <op> literal`` from a JSONPath-style filter."""
    match = _JSON_FILTER.match(str(raw or "").strip())
    if not match:
        raise ToolError(
            "Unsupported filter in json.query; use [?(<expr>)] with @.path, an "
            "optional comparison (==, !=, >, >=, <, <=) and a literal")
    path_text = match.group(1) or ""
    operator = match.group(2) or ""
    literal_text = (match.group(3) or "").strip()
    fields: list = []
    index = 0
    while index < len(path_text):
        if path_text[index] == ".":
            index += 1
            name_match = re.match(r"[A-Za-z_$][A-Za-z0-9_$-]*", path_text[index:])
            if not name_match:
                raise ToolError("Invalid field path in a json.query filter")
            fields.append(name_match.group(0))
            index += len(name_match.group(0))
            continue
        scan = index + 1
        quote = ""
        escaped = False
        end = -1
        while scan < len(path_text):
            char = path_text[scan]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = ""
            elif char in "'\"":
                quote = char
            elif char == "]":
                end = scan
                break
            scan += 1
        if end < 0:
            raise ToolError("Invalid bracket step in a json.query filter")
        token = path_text[index + 1:end].strip()
        if token.startswith(("'", '"')):
            fields.append(_json_unquote(token))
        elif _JSON_INDEX.fullmatch(token):
            fields.append(int(token))
        else:
            raise ToolError("Invalid bracket step in a json.query filter")
        index = end + 1
    value = None
    if operator:
        try:
            value = json.loads(literal_text)
        except (TypeError, ValueError):
            text = literal_text.strip()
            if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
                value = _json_unquote(text)
            elif re.fullmatch(r"-?\d+(?:\.\d+)?", text):
                value = float(text) if "." in text else int(text)
            else:
                value = text
    return {"fields": fields, "operator": operator, "value": value}


def _parse_json_query(expression: str) -> list[tuple]:
    """Parse the bounded JSON path language used by ``json.query``."""
    text = str(expression or "").strip()
    if not text or text == "$":
        return []
    if text.startswith("/"):
        steps: list[tuple] = []
        for part in text.split("/")[1:]:
            decoded = part.replace("~1", "/").replace("~0", "~")
            steps.append(("pointer", decoded))
        return steps
    if text.startswith("$"):
        text = text[1:]
    elif not text.startswith((".", "[")):
        text = "." + text
    steps = []
    index = 0
    length = len(text)
    pending_recursive = False
    while index < length:
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char == ".":
            if index + 1 < length and text[index + 1] == ".":
                pending_recursive = True
                index += 2
                if index < length and text[index] == "*":
                    steps.append(("descend_wild",))
                    pending_recursive = False
                    index += 1
                elif index < length and text[index] == "[":
                    continue
                else:
                    name_match = _JSON_IDENTIFIER.match(text, index)
                    if not name_match:
                        raise ToolError(
                            "Expected a key name after '..' in json.query; use $..name "
                            "or $..['name']")
                    steps.append(("descend_key", name_match.group(0)))
                    pending_recursive = False
                    index = name_match.end()
                continue
            index += 1
            name_match = _JSON_IDENTIFIER.match(text, index)
            if not name_match:
                raise ToolError(
                    "Expected a key name after '.' in json.query; use bracket notation "
                    "$['odd key'] for other keys")
            steps.append(("key", name_match.group(0)))
            index = name_match.end()
            continue
        if char == "[":
            index += 1
            while index < length and text[index].isspace():
                index += 1
            if index >= length:
                raise ToolError("Unclosed '[' in json.query expression")
            if text[index] in "'\"":
                key, index = _split_json_path(text, index)
                while index < length and text[index].isspace():
                    index += 1
                if index >= length or text[index] != "]":
                    raise ToolError("Expected ']' after a quoted key in json.query")
                index += 1
                steps.append(("descend_key", key) if pending_recursive else ("key", key))
                pending_recursive = False
                continue
            if text[index] == "*":
                index += 1
                while index < length and text[index].isspace():
                    index += 1
                if index >= length or text[index] != "]":
                    raise ToolError("Expected ']' after '*' in json.query")
                index += 1
                steps.append(("descend_wild",) if pending_recursive else ("wildcard",))
                pending_recursive = False
                continue
            if text[index] == "?":
                start = index
                depth = 0
                quote = ""
                escaped = False
                while index < length:
                    char = text[index]
                    if quote:
                        if escaped:
                            escaped = False
                        elif char == "\\":
                            escaped = True
                        elif char == quote:
                            quote = ""
                    elif char in "'\"":
                        quote = char
                    elif char == "(":
                        depth += 1
                    elif char == ")":
                        depth -= 1
                    elif char == "]" and depth <= 0:
                        break
                    index += 1
                if index >= length:
                    raise ToolError("Unclosed filter in json.query; expected ']'")
                raw = text[start:index].strip()
                if raw.startswith("?(") and raw.endswith(")"):
                    raw = raw[2:-1].strip()
                elif raw.startswith("?"):
                    raw = raw[1:].strip()
                index += 1
                steps.append(("filter", _parse_json_filter(raw)))
                pending_recursive = False
                continue
            end = text.find("]", index)
            if end < 0:
                raise ToolError("Unclosed '[' in json.query expression")
            token = text[index:end].strip()
            index = end + 1
            if not token:
                raise ToolError("Empty '[]' step in json.query")
            if ":" in token:
                parts = [part.strip() for part in token.split(":")]
                if len(parts) > 3:
                    raise ToolError(
                        f"Invalid slice [{token}] in json.query; use [start:end:step]")
                values: list = []
                for part in parts:
                    if part == "":
                        values.append(None)
                    else:
                        try:
                            values.append(int(part))
                        except ValueError:
                            raise ToolError(
                                f"Invalid slice [{token}] in json.query; bounds must be "
                                "integers") from None
                while len(values) < 3:
                    values.append(None)
                steps.append(("slice", values[0], values[1], values[2]))
            elif _JSON_INDEX.fullmatch(token):
                steps.append(("index", int(token)))
            else:
                raise ToolError(
                    f"Unsupported bracket step [{token}] in json.query; use an index, "
                    "[slice], [*], ['key'] or a filter [?(...)]")
            pending_recursive = False
            continue
        raise ToolError(
            f"Unexpected character {char!r} in json.query at position {index}")
    return steps


def _json_equal(left, right, depth: int = 0) -> bool:
    """JSON equality that does not confuse ``True`` with ``1`` at any depth."""
    if depth > MAX_JSON_DEPTH:
        return False
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return (len(left) == len(right)
                and all(_json_equal(first, second, depth + 1)
                        for first, second in zip(left, right)))
    if isinstance(left, dict) and isinstance(right, dict):
        return (left.keys() == right.keys()
                and all(_json_equal(left[key], right[key], depth + 1)
                        for key in left))
    if type(left) is not type(right):
        return False
    return left == right


def _json_filter_value(item, fields: list):
    """Walk a filter's field path; return ``(found, value)``."""
    current = item
    for field in fields:
        if isinstance(field, int):
            if not isinstance(current, list):
                return False, None
            try:
                current = current[field]
            except IndexError:
                return False, None
        else:
            if not isinstance(current, dict) or field not in current:
                return False, None
            current = current[field]
    return True, current


def _json_compare(actual, operator: str, expected) -> bool:
    """Evaluate one filter comparison."""
    if operator == "==":
        return _json_equal(actual, expected)
    if operator == "!=":
        return not _json_equal(actual, expected)
    if isinstance(actual, bool) or isinstance(expected, bool):
        return False
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        left, right = actual, expected
    elif isinstance(actual, str) and isinstance(expected, str):
        left, right = actual, expected
    else:
        return False
    if operator == ">":
        return left > right
    if operator == ">=":
        return left >= right
    if operator == "<":
        return left < right
    if operator == "<=":
        return left <= right
    return False


def _json_query_matches(document, expression: str, limit: int = 100) -> dict:
    """Evaluate a parsed JSON path against a decoded JSON value."""
    steps = _parse_json_query(expression)
    result_limit = max(1, min(MAX_JSON_RESULTS, int(limit or 100)))
    states: list[tuple[str, object]] = [("$", document)]
    truncated = False
    visited = len(states)

    def stop() -> bool:
        nonlocal truncated
        if visited > MAX_JSON_NODES:
            truncated = True
            return True
        return False

    def descend(start_path: str, start_value, target, wild: bool,
                output: list[tuple[str, object]]) -> None:
        nonlocal visited, truncated
        stack = [(start_path, start_value, 0)]
        while stack:
            path, value, depth = stack.pop()
            visited += 1
            if stop():
                return
            if depth > MAX_JSON_DEPTH:
                continue
            if wild:
                if isinstance(value, dict):
                    for key, child in value.items():
                        output.append((_json_path_label(path, key), child))
                        if len(output) > result_limit:
                            truncated = True
                            break
                elif isinstance(value, list):
                    for index, child in enumerate(value):
                        output.append((_json_path_label(path, index), child))
                        if len(output) > result_limit:
                            truncated = True
                            break
                if truncated:
                    return
            elif isinstance(value, dict) and target in value:
                output.append((_json_path_label(path, target), value[target]))
                if len(output) > result_limit:
                    truncated = True
                    return
            children = []
            if isinstance(value, dict):
                children = [(key, child) for key, child in value.items()]
            elif isinstance(value, list):
                children = list(enumerate(value))
            for key, child in reversed(children):
                stack.append((_json_path_label(path, key), child, depth + 1))

    for step in steps:
        if not states:
            break
        kind = step[0]
        following: list[tuple[str, object]] = []
        if kind in {"key", "pointer"}:
            key = step[1]
            for path, value in states:
                if isinstance(value, dict) and key in value:
                    following.append((_json_path_label(path, key), value[key]))
                elif (kind == "pointer" and isinstance(value, list)
                      and str(key).isdigit() and int(key) < len(value)):
                    following.append((_json_path_label(path, int(key)), value[int(key)]))
        elif kind == "index":
            index = step[1]
            for path, value in states:
                if isinstance(value, list):
                    actual = index if index >= 0 else len(value) + index
                    if 0 <= actual < len(value):
                        following.append((_json_path_label(path, actual), value[actual]))
        elif kind == "wildcard":
            for path, value in states:
                if isinstance(value, dict):
                    for key, child in value.items():
                        following.append((_json_path_label(path, key), child))
                        if len(following) > result_limit:
                            truncated = True
                            break
                elif isinstance(value, list):
                    for index, child in enumerate(value):
                        following.append((_json_path_label(path, index), child))
                        if len(following) > result_limit:
                            truncated = True
                            break
                if truncated:
                    break
        elif kind == "slice":
            start, stop_index, step_value = step[1], step[2], step[3]
            if step_value == 0:
                raise ToolError("json.query slice step cannot be 0")
            for path, value in states:
                if not isinstance(value, list):
                    continue
                for index in range(*slice(start, stop_index, step_value).indices(len(value))):
                    following.append((_json_path_label(path, index), value[index]))
                    if len(following) > result_limit:
                        truncated = True
                        break
                if truncated:
                    break
        elif kind in {"descend_key", "descend_wild"}:
            wild = kind == "descend_wild"
            target = None if wild else step[1]
            for path, value in states:
                descend(path, value, target, wild, following)
                if len(following) > result_limit or truncated:
                    truncated = True
                    break
        elif kind == "filter":
            parsed = step[1]
            for path, value in states:
                if isinstance(value, list):
                    items = list(enumerate(value))
                elif isinstance(value, dict):
                    items = list(value.items())
                else:
                    continue
                for key, item in items:
                    found, actual = _json_filter_value(item, parsed["fields"])
                    if not found:
                        continue
                    operator = parsed["operator"]
                    passed = (bool(actual) if not operator
                              else _json_compare(actual, operator, parsed["value"]))
                    if passed:
                        following.append((_json_path_label(path, key), item))
                        if len(following) > result_limit:
                            truncated = True
                            break
                if truncated:
                    break
        visited += len(following)
        if stop():
            states = []
            break
        if len(following) > result_limit:
            following = following[:result_limit]
            truncated = True
        states = following
    matches = states[:result_limit]
    if len(states) > result_limit:
        truncated = True
    return {"matches": matches, "truncated": truncated}


_TIME_OFFSET = re.compile(r"^(?:UTC|GMT)?([+-])(\d{1,2})(?::?(\d{2}))?$")
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _timezone_from_name(value):
    """An IANA zone or fixed offset; returns ``(tzinfo, label)``."""
    text = str(value or "").strip()
    if not text:
        return None, ""
    if text.lower() in {"utc", "z", "gmt"}:
        return timezone.utc, "UTC"
    match = _TIME_OFFSET.fullmatch(text)
    if match:
        sign = 1 if match.group(1) == "+" else -1
        hours = int(match.group(2))
        minutes = int(match.group(3) or 0)
        if hours > 14 or minutes > 59:
            raise ToolError(f"Invalid timezone offset {text!r}; use -12:00 to +14:00")
        return timezone(sign * timedelta(hours=hours, minutes=minutes)), text
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    except ImportError:  # pragma: no cover - Python without zoneinfo
        raise ToolError(
            "IANA timezones need the zoneinfo module; use UTC or an offset such as "
            "+05:30") from None
    try:
        return ZoneInfo(text), text
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise ToolError(
            f"Unknown timezone {text!r}; use an IANA name such as UTC, Asia/Kolkata "
            "or Europe/London, or an offset like +05:30") from None


def _parse_time_value(value, default_tz=None, label: str = "value"
                      ) -> tuple[datetime, bool]:
    """Parse ISO-8601, a common date spelling, or a unix timestamp."""
    if isinstance(value, bool) or value is None:
        raise ToolError(f"{label} must be a date/time string or unix timestamp")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ToolError(f"{label} is not a finite timestamp")
        try:
            moment = datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise ToolError(f"{label} is outside the supported timestamp range") from None
        if default_tz is not None:
            moment = moment.astimezone(default_tz)
        return moment, True
    text = str(value).strip()
    if not text:
        raise ToolError(f"{label} is empty")
    lowered = text.lower()
    if lowered == "now":
        moment = datetime.now(timezone.utc)
        return (moment.astimezone(default_tz) if default_tz is not None else moment), True
    if lowered == "today":
        moment = datetime.now(default_tz or timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
        return moment, False
    has_time = not _DATE_ONLY.fullmatch(text)
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    moment = None
    try:
        moment = datetime.fromisoformat(normalized)
    except ValueError:
        for fmt in ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d", "%d %b %Y", "%b %d %Y",
                    "%Y%m%d"):
            try:
                moment = datetime.strptime(text, fmt)
                has_time = "%H" in fmt
                break
            except ValueError:
                continue
    if moment is None:
        try:
            moment = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            moment = None
    if moment is None:
        raise ToolError(
            f"Could not parse {label} {text!r}; use ISO 8601 such as "
            "2026-01-31T09:00:00Z or 2026-01-31")
    if moment.tzinfo is None or moment.utcoffset() is None:
        moment = moment.replace(tzinfo=default_tz or timezone.utc)
    elif default_tz is not None:
        moment = moment.astimezone(default_tz)
    return moment, has_time


def _add_calendar_months(moment: datetime, months: int) -> datetime:
    """Add calendar months, clamping the day to the target month's length."""
    total = moment.year * 12 + (moment.month - 1) + months
    year, month_index = divmod(total, 12)
    month = month_index + 1
    day = min(moment.day, calendar.monthrange(year, month)[1])
    return moment.replace(year=year, month=month, day=day)


def _time_payload(moment: datetime, has_time: bool = True,
                  timezone_label: str = "") -> dict:
    """A stable JSON view of one aware datetime."""
    utc = moment.astimezone(timezone.utc)
    offset = moment.utcoffset() or timedelta(0)
    epoch = moment.timestamp()
    return {
        "iso": moment.isoformat(timespec="seconds"),
        "utc": utc.isoformat(timespec="seconds"),
        "epoch": int(epoch) if float(epoch).is_integer() else round(epoch, 3),
        "timezone": timezone_label or moment.tzname() or "UTC",
        "utc_offset_seconds": int(offset.total_seconds()),
        "date": moment.date().isoformat(),
        "time": moment.strftime("%H:%M:%S"),
        "has_time": bool(has_time),
        "weekday": moment.strftime("%A"),
        "weekday_number": moment.isoweekday(),
        "day_of_year": moment.timetuple().tm_yday,
    }


_ARCHIVE_FORMATS = (
    (".tar.gz", "tar.gz"), (".tgz", "tar.gz"), (".tar.bz2", "tar.bz2"),
    (".tbz2", "tar.bz2"), (".tbz", "tar.bz2"), (".tar.xz", "tar.xz"),
    (".txz", "tar.xz"), (".tar", "tar"), (".zip", "zip"), (".jar", "zip"),
    (".war", "zip"), (".whl", "zip"),
)
_ARCHIVE_FORMAT_ALIASES = {
    "zip": "zip", "jar": "zip", "war": "zip", "whl": "zip", "tar": "tar",
    "tgz": "tar.gz", "gz": "tar.gz", "tar.gz": "tar.gz", "gzip": "tar.gz",
    "tbz2": "tar.bz2", "bz2": "tar.bz2", "tar.bz2": "tar.bz2",
    "txz": "tar.xz", "xz": "tar.xz", "tar.xz": "tar.xz",
}
_TAR_MODES = {"tar": "w", "tar.gz": "w:gz", "tar.bz2": "w:bz2", "tar.xz": "w:xz"}


def _archive_format(path: Path, explicit: str = "") -> str:
    """The archive format from an explicit name, the suffix, or file magic."""
    name = str(explicit or "").strip().lower()
    if name:
        fmt = _ARCHIVE_FORMAT_ALIASES.get(name)
        if not fmt:
            raise ToolError(
                "Unsupported archive format; use zip, tar, tar.gz, tar.bz2 or tar.xz")
        return fmt
    lower = path.name.lower()
    for suffix, fmt in _ARCHIVE_FORMATS:
        if lower.endswith(suffix):
            return fmt
    try:
        if path.is_file() and zipfile.is_zipfile(path):
            return "zip"
        if path.is_file() and tarfile.is_tarfile(path):
            return "tar"
    except OSError:
        pass
    raise ToolError(
        f"Could not infer the archive format from {path.name!r}; use a .zip, .tar, "
        ".tar.gz, .tar.bz2 or .tar.xz file, or pass format")


def _safe_archive_member(name: str) -> str:
    """A normalised relative member path, refusing traversal and absolute names."""
    raw = str(name or "").replace("\\", "/")
    if not raw or "\x00" in raw:
        raise ToolError("Archive contains an entry with an invalid name")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ToolError(
            f"Archive entry {name!r} is an absolute path; refusing to extract it")
    cleaned = []
    for part in raw.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            raise ToolError(
                f"Archive entry {name!r} escapes the destination; refusing to extract it")
        cleaned.append(part)
    if not cleaned:
        raise ToolError(f"Archive entry {name!r} has an empty path")
    return "/".join(cleaned)


def _sha256_file(path: Path) -> str:
    """Streaming SHA-256 for an archive or copied file of any bounded size."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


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


class _PyflakesCollector:
    """Collect pyflakes messages in the diagnostics issue shape."""

    def __init__(self, relative: str):
        self.relative = relative
        self.issues: list[dict] = []

    def flake(self, message):
        try:
            detail = message.message % message.message_args
        except (TypeError, ValueError):
            detail = str(message.message)
        self.issues.append({
            "path": self.relative, "line": int(message.lineno or 1),
            "column": int(getattr(message, "col", 1) or 1),
            "message": detail,
            "rule": str(getattr(message, "code", None) or "pyflakes"),
            "severity": "warning",
        })

    def unexpectedError(self, filename, message):  # noqa: N802 - pyflakes API
        self.issues.append({"path": self.relative, "line": 1, "column": 1,
                            "message": str(message), "rule": "pyflakes",
                            "severity": "error"})

    def syntaxError(self, filename, message, lineno, column, source):  # noqa: N802
        self.issues.append({"path": self.relative, "line": int(lineno or 1),
                            "column": int(column or 1), "message": str(message),
                            "rule": "syntax", "severity": "error"})


_PYFLAKES_LOCK = threading.Lock()


class _NoOpContext:
    """A shared empty context manager for scopes with nothing to enter."""

    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_NO_OP_CONTEXT = _NoOpContext()


def _install_pyflakes_fast_path(pyflakes_api):
    """Remove per-annotation and per-definition overhead from pyflakes 4.x.

    pyflakes 4.x calls ``in_annotation(Checker.handleNode)`` inside
    ``handle_annotation_always_deferred`` for every function annotation, even
    when the annotation is ``None``.  Each call runs ``functools.wraps``,
    which writes function attributes.  On the free-threaded CPython 3.14 build,
    concurrent writes to function attributes degrade super-linearly, so a
    group of agents checking Python files together could spend seconds per
    file instead of milliseconds.  The wrapper is stateless, so build it once
    and reuse it.

    On Python 3.14 pyflakes defers *every* annotation, including the ``None``
    entries LAMBDA generates for unannotated arguments and returns, and wraps
    the deferral in another annotation context manager.  Skipping the ``None``
    deferrals and the no-op outer context is equivalent (the deferred handler
    enters the annotation context itself) and removes most of the remaining
    cost on ordinary source files.  A definition with no type parameters also
    needs no ``TypeScope``; reusing one empty context avoids ``ExitStack``
    setup for every function and class.
    """
    from pyflakes import checker as pyflakes_checker

    check = getattr(pyflakes_checker, "Checker", None)
    if check is None or not hasattr(check, "handle_annotation_always_deferred"):
        return pyflakes_api
    with _PYFLAKES_LOCK:
        if getattr(check, "_mariana_cached_annotation_wrapper", False):
            return pyflakes_api
        handle_node = pyflakes_checker.in_annotation(check.handleNode)
        original_annotation = check.handleAnnotation
        original_type_params = getattr(check, "_type_param_scope", None)
        python312 = sys.version_info >= (3, 12)
        python314 = sys.version_info >= (3, 14)

        def handle_annotation_always_deferred(self, annotation, parent):
            if annotation is None:
                return
            self.deferFunction(lambda: handle_node(self, annotation, parent))

        def handle_annotation(self, annotation, node):
            if annotation is None:
                return
            if self.annotationsFutureEnabled or python314:
                self.handle_annotation_always_deferred(annotation, node)
            else:  # pragma: <3.14 cover
                original_annotation(self, annotation, node)

        check.handle_annotation_always_deferred = handle_annotation_always_deferred
        check.handleAnnotation = handle_annotation
        if python312 and original_type_params is not None:
            def type_param_scope(self, node):
                if not getattr(node, "type_params", None):
                    return _NO_OP_CONTEXT
                return original_type_params(self, node)

            check._type_param_scope = type_param_scope
        check._mariana_cached_annotation_wrapper = True
    return pyflakes_api


_PARSE_HANDOFF = threading.local()

# Parsing and binding a syntax tree allocates thousands of short-lived tracked
# containers per file.  The cyclic collector cannot reclaim anything there
# (AST nodes and released pyflakes scopes are acyclic), yet its default young
# generation threshold fires a stop-the-world pause every ~700 net allocations
# across all interpreter threads.  A 32-lane swarm then spends most of its time
# in collections instead of parsing.  This refcounted window raises the young
# threshold only while checks are active and restores the caller's setting
# when the last one exits; net tracked-object count returns to zero afterwards.
_SYNTAX_GC_THRESHOLD = 50_000
_SYNTAX_GC_LOCK = threading.Lock()
_SYNTAX_GC_DEPTH = 0
_SYNTAX_GC_SAVED = None
_SYNTAX_GC_APPLIED = None


@contextlib.contextmanager
def _syntax_gc_window():
    global _SYNTAX_GC_DEPTH, _SYNTAX_GC_SAVED, _SYNTAX_GC_APPLIED
    if not gc.isenabled():
        yield
        return
    with _SYNTAX_GC_LOCK:
        if _SYNTAX_GC_DEPTH == 0:
            saved = gc.get_threshold()
            _SYNTAX_GC_SAVED = None
            _SYNTAX_GC_APPLIED = None
            if saved[0] < _SYNTAX_GC_THRESHOLD:
                applied = (_SYNTAX_GC_THRESHOLD, saved[1], saved[2])
                gc.set_threshold(*applied)
                _SYNTAX_GC_SAVED = saved
                _SYNTAX_GC_APPLIED = applied
        _SYNTAX_GC_DEPTH += 1
    try:
        yield
    finally:
        with _SYNTAX_GC_LOCK:
            _SYNTAX_GC_DEPTH -= 1
            if _SYNTAX_GC_DEPTH == 0 and _SYNTAX_GC_SAVED is not None:
                if gc.get_threshold() == _SYNTAX_GC_APPLIED:
                    gc.set_threshold(*_SYNTAX_GC_SAVED)
                _SYNTAX_GC_SAVED = None
                _SYNTAX_GC_APPLIED = None


def _release_pyflakes_checker(warnings) -> None:
    """Break pyflakes' reference cycles so its AST and bindings free by refcount.

    A pyflakes ``Checker`` keeps a dict of bound method handlers (a self-cycle)
    and each used ``Binding.used`` stores ``(scope, node)`` (a scope cycle).
    Every check therefore left its whole AST and scope graph for the cyclic GC,
    which made concurrent swarms allocate hundreds of thousands of tracked
    objects per edit and triggered stop-the-world collections (multi-100 ms
    tail latencies).  Clearing the instance handler cache and dropping the
    scope back-references releases everything immediately.
    """
    try:
        handlers = warnings.__dict__.get("_nodeHandlers")
        if isinstance(handlers, dict):
            handlers.clear()
        scopes = list(getattr(warnings, "deadScopes", ()) or ())
        stack = getattr(warnings, "scopeStack", None)
        if stack:
            scopes.extend(stack)
        seen: set[int] = set()
        for scope in scopes:
            if id(scope) in seen:
                continue
            seen.add(id(scope))
            try:
                values = scope.values()
            except Exception:  # noqa: BLE001 - never let cleanup break diagnostics
                continue
            for binding in values:
                if isinstance(getattr(binding, "used", None), tuple):
                    binding.used = True
    except Exception:  # noqa: BLE001 - cleanup must never break diagnostics
        pass


def _pyflakes_issues(text: str, relative: str) -> list[dict]:
    """Optional static checks: a missing pyflakes never breaks diagnostics."""
    try:
        from pyflakes import api as pyflakes_api
        from pyflakes import checker as pyflakes_checker
    except ImportError:
        return []
    pyflakes_api = _install_pyflakes_fast_path(pyflakes_api)
    reporter = _PyflakesCollector(relative)
    pending = getattr(_PARSE_HANDOFF, "parsed", None)
    _PARSE_HANDOFF.parsed = None
    tree = None
    if pending is not None and pending[0] == relative and pending[1] is text:
        # The caller already parsed the file for the syntax check; reuse it.
        tree = pending[2]
    if tree is None:
        try:
            tree = ast.parse(text, filename=relative)
        except SyntaxError as error:
            reporter.syntaxError(relative, error.args[0] if error.args else error.msg,
                                 error.lineno, error.offset, error.text)
            return reporter.issues
        except Exception:  # noqa: BLE001 - mirror pyflakes.api.check
            reporter.unexpectedError(relative, "problem decoding source")
            return reporter.issues
    warnings = None
    try:
        warnings = pyflakes_checker.Checker(tree, filename=relative)
        warnings.messages.sort(key=lambda message: message.lineno)
        for warning in warnings.messages:
            reporter.flake(warning)
    except Exception:  # noqa: BLE001 - diagnostics must never break a run
        pass
    finally:
        if warnings is not None:
            _release_pyflakes_checker(warnings)
    return reporter.issues


_DIAGNOSTIC_CACHE: "OrderedDict[tuple[str, str], tuple[dict, ...]]" = OrderedDict()
_DIAGNOSTIC_LOCK = threading.Lock()


def _syntax_issues(text: str, relative: str, suffix: str) -> list[dict]:
    """Syntax/JSON validity only; the caller adds pyflakes when it fits."""
    issues: list[dict] = []
    if suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            issues.append({"path": relative, "line": error.lineno,
                           "column": error.colno, "message": error.msg,
                           "rule": "json", "severity": "error"})
        return issues
    with _syntax_gc_window():
        try:
            tree = ast.parse(text, filename=relative)
        except SyntaxError as error:
            return [_syntax_issue(relative, error.lineno, error.offset, error.msg)]
        return _python_semantic_issues(tree, relative)


def _diagnose_text(text: str, relative: str, suffix: str) -> list[dict]:
    """Syntax/JSON/pyflakes issues for one decoded file."""
    if suffix == ".json":
        return _syntax_issues(text, relative, suffix)
    with _syntax_gc_window():
        # Parse once: the semantic validator catches compile-time placement
        # errors without the interpreter's serialised compiler, and the AST is
        # handed to pyflakes below.
        try:
            tree = ast.parse(text, filename=relative)
        except SyntaxError as error:
            return [_syntax_issue(relative, error.lineno, error.offset, error.msg)]
        issues = _python_semantic_issues(tree, relative)
        if issues:
            return issues
        _PARSE_HANDOFF.parsed = (relative, text, tree)
        try:
            return _pyflakes_issues(text, relative)
        finally:
            _PARSE_HANDOFF.parsed = None


# Top-level statement spans from the last valid parse, keyed by absolute path.
# A localized edit re-parses only the top-level blocks its changed line window
# overlaps instead of the whole file; the unedited prefix and suffix already
# parsed and cannot affect each other once cut at top-level boundaries.
_SYNTAX_CACHE_ENTRIES = 48
_SYNTAX_CACHE_CHARS = 12_000_000
_SYNTAX_CACHE: "OrderedDict[str, tuple[str, tuple[int, ...] | None, tuple[dict, ...]]]" = OrderedDict()
_SYNTAX_CACHE_CHARS_USED = 0
# The same snapshot can exist under several paths (copies, generated files,
# scratch members).  Cache the parse by content so identical text is parsed
# once; ``_SYNTAX_INFLIGHT`` lets concurrent callers wait for the first parse
# instead of all parsing the same bytes.
_SYNTAX_CONTENT_CACHE: "OrderedDict[tuple[int, int], tuple[str, tuple[int, ...] | None, tuple[dict, ...]]]" = OrderedDict()
_SYNTAX_CONTENT_CHARS_USED = 0
_SYNTAX_INFLIGHT: "dict[tuple[int, int], threading.Event]" = {}
_SYNTAX_LOCK = threading.Lock()


def _syntax_issue(relative: str, line, column, message: str) -> dict:
    return {"path": relative, "line": int(line or 1),
            "column": int(column or 1), "message": str(message),
            "rule": "syntax", "severity": "error"}


class _SemanticSyntaxError(Exception):
    """A compile-time syntax error found by the AST validator."""

    def __init__(self, line, column, message):
        super().__init__(message)
        self.line = int(line or 1)
        self.column = int(column or 1)
        self.message = str(message)


def _semantic_fail(node, message: str):
    raise _SemanticSyntaxError(
        getattr(node, "lineno", 1), getattr(node, "col_offset", 0) + 1,
        message)


class _SemanticScope:
    __slots__ = (
        "kind", "parent", "bindings", "global_decls", "nonlocal_decls",
        "global_nodes", "nonlocal_nodes", "params", "used",
        "annotated", "loop_depth", "loop_stars", "except_star", "has_yield",
        "return_value", "comp_generators",
    )

    def __init__(self, kind: str, parent=None):
        self.kind = kind
        self.parent = parent
        self.bindings: set[str] = set()
        self.global_decls = None
        self.nonlocal_decls = None
        self.global_nodes = None
        self.nonlocal_nodes = None
        self.params = None
        self.used = None
        self.annotated = None
        self.loop_depth = 0
        # ``except*`` blocks reject break/continue/return that leave them.
        self.loop_stars = None
        self.except_star = 0
        self.has_yield = False
        self.return_value = None
        self.comp_generators = None


_COMP_KINDS = frozenset({"listcomp", "setcomp", "dictcomp", "genexp"})
_YIELD_COMP_MESSAGES = {
    "listcomp": "'yield' inside list comprehension",
    "setcomp": "'yield' inside set comprehension",
    "dictcomp": "'yield' inside dict comprehension",
    "genexp": "'yield' inside generator expression",
}
# Expression contexts the compiler treats as deferred/evaluation scopes.  Each
# carries its own compile-time error wording; a comprehension inside a type
# scope has one extra walrus restriction.
_CONTEXT_ARTICLES = {
    "annotation": "an annotation",
    "type alias": "a type alias",
    "TypeVar bound": "a TypeVar bound",
    "TypeVar default": "a TypeVar default",
}
# CPython reports TypeVar defaults with the bound wording inside comprehensions.
_COMPREHENSION_CONTEXT = {
    "type alias": "type alias",
    "TypeVar bound": "TypeVar bound",
    "TypeVar default": "TypeVar bound",
}
_EXCEPT_STAR_CONTROL = "'break', 'continue' and 'return' cannot appear in an except* block"
_FUTURE_PLACEMENT = "from __future__ imports must occur at the beginning of the file"


class _PythonSyntaxValidator:
    """Pure-Python replacement for the compile-time SyntaxError checks.

    ``ast.parse`` verifies the grammar, but ``compile(tree)`` also rejects
    contextual errors (``return`` outside a function, ``await`` outside an
    async function, invalid ``nonlocal``/``global`` declarations, duplicate
    arguments, ``import *`` below module level, misplaced future imports and
    assignment to ``__debug__``).  Calling ``compile`` on every edit made
    free-threaded swarms queue on the interpreter's compiler lock, so this
    walker performs those checks on the AST instead; it allocates only small
    scope records and scales with the worker threads.
    """

    def __init__(self, tree):
        self.tree = tree
        self.pending_nonlocals: list[tuple[str, object, _SemanticScope]] = []

    def issues(self) -> list[_SemanticSyntaxError]:
        try:
            scope = _SemanticScope("module")
            self._visit_module(self.tree.body, scope)
            self._resolve_nonlocals()
        except _SemanticSyntaxError as failure:
            return [failure]
        return []

    # -- scope bookkeeping -------------------------------------------------
    @staticmethod
    def _note_use(scope: _SemanticScope, name: str) -> None:
        used = scope.used
        if used is None:
            used = set()
            scope.used = used
        used.add(name)

    @staticmethod
    def _bind_name(name: str, node, scope: _SemanticScope) -> None:
        if name == "__debug__":
            _semantic_fail(node, "cannot assign to __debug__")
        scope.bindings.add(name)

    def _bind_target(self, target, scope: _SemanticScope) -> None:
        if isinstance(target, ast.Name):
            name = target.id
            if name == "__debug__":
                _semantic_fail(target, "cannot assign to __debug__")
            scope.bindings.add(name)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._bind_target(element, scope)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value, scope)
        elif isinstance(target, ast.Attribute):
            self._visit_expr(target.value, scope)
        elif isinstance(target, ast.Subscript):
            self._visit_expr(target.value, scope)
            self._visit_expr(target.slice, scope, allow_starred=True)
        else:
            self._visit_expr(target, scope)

    def _delete_target(self, target, scope: _SemanticScope) -> None:
        if isinstance(target, ast.Name):
            if target.id == "__debug__":
                _semantic_fail(target, "cannot delete __debug__")
            self._bind_name(target.id, target, scope)
        elif isinstance(target, ast.Starred):
            _semantic_fail(target, "cannot delete starred")
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._delete_target(element, scope)
        elif isinstance(target, ast.Attribute):
            self._visit_expr(target.value, scope)
        elif isinstance(target, ast.Subscript):
            self._visit_expr(target.value, scope)
            self._visit_expr(target.slice, scope, allow_starred=True)
        else:
            self._visit_expr(target, scope)

    def _bind_arguments(self, arguments, scope: _SemanticScope) -> None:
        names: list[str] = []
        for sequence in (arguments.posonlyargs, arguments.args, arguments.kwonlyargs):
            for arg in sequence:
                name = arg.arg
                if name == "__debug__":
                    _semantic_fail(arg, "cannot assign to __debug__")
                if name in names:
                    _semantic_fail(arg, f"duplicate argument '{name}' in function definition")
                names.append(name)
        for extra in (arguments.vararg, arguments.kwarg):
            if extra is None:
                continue
            name = extra.arg
            if name == "__debug__":
                _semantic_fail(extra, "cannot assign to __debug__")
            if name in names:
                _semantic_fail(extra, f"duplicate argument '{name}' in function definition")
            names.append(name)
        if names:
            scope.params = tuple(names)
            scope.bindings.update(names)

    def _visit_argument_header(self, arguments, scope: _SemanticScope) -> None:
        for sequence in (arguments.posonlyargs, arguments.args, arguments.kwonlyargs):
            for arg in sequence:
                if arg.annotation is not None:
                    self._visit_expr(arg.annotation, scope, context="annotation")
        for extra in (arguments.vararg, arguments.kwarg):
            if extra is not None and extra.annotation is not None:
                self._visit_expr(extra.annotation, scope, context="annotation")
        for default in arguments.defaults:
            self._visit_expr(default, scope)
        for default in arguments.kw_defaults:
            if default is not None:
                self._visit_expr(default, scope)

    def _resolve_nonlocals(self) -> None:
        for name, node, scope in self.pending_nonlocals:
            parent = scope.parent
            found = False
            while parent is not None:
                if parent.kind in {"function", "async_function"}:
                    declared_global = (parent.global_decls is not None
                                       and name in parent.global_decls)
                    if not declared_global and (
                            name in parent.bindings
                            or (parent.nonlocal_decls is not None
                                and name in parent.nonlocal_decls)):
                        found = True
                        break
                elif parent.kind == "module":
                    break
                parent = parent.parent
            if not found:
                _semantic_fail(node, f"no binding for nonlocal '{name}' found")

    # -- module and statements --------------------------------------------
    def _visit_module(self, body, scope: _SemanticScope) -> None:
        seen_other = False
        for index, stmt in enumerate(body):
            is_docstring = (
                index == 0 and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
                if seen_other:
                    _semantic_fail(stmt, _FUTURE_PLACEMENT)
                self._visit_importfrom(stmt, scope, direct=True)
                continue
            if not is_docstring:
                seen_other = True
            self._visit_statement(stmt, scope, direct=True)

    def _visit_statements(self, statements, scope: _SemanticScope) -> None:
        for stmt in statements:
            self._visit_statement(stmt, scope)

    def _visit_statement(self, node, scope: _SemanticScope, direct: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._visit_function(node, scope, isinstance(node, ast.AsyncFunctionDef))
            return
        if isinstance(node, ast.ClassDef):
            for decorator in node.decorator_list:
                self._visit_expr(decorator, scope)
            for base in node.bases:
                self._visit_expr(base, scope, allow_starred=True)
            self._visit_keywords(node.keywords, scope)
            self._visit_type_params(node, scope)
            self._bind_name(node.name, node, scope)
            self._visit_statements(node.body, _SemanticScope("class", scope))
            return
        if isinstance(node, ast.Return):
            if scope.kind not in {"function", "async_function"}:
                _semantic_fail(node, "'return' outside function")
            if scope.except_star:
                _semantic_fail(node, _EXCEPT_STAR_CONTROL)
            if node.value is not None:
                self._visit_expr(node.value, scope)
                if scope.kind == "async_function" and scope.return_value is None:
                    scope.return_value = node
            return
        if isinstance(node, ast.Global):
            self._visit_global(node, scope)
            return
        if isinstance(node, ast.Nonlocal):
            self._visit_nonlocal(node, scope)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if bound == "__debug__":
                    _semantic_fail(alias if hasattr(alias, "lineno") else node,
                                   "cannot assign to __debug__")
                self._bind_name(bound, alias if hasattr(alias, "lineno") else node, scope)
            return
        if isinstance(node, ast.ImportFrom):
            self._visit_importfrom(node, scope, direct)
            return
        if isinstance(node, ast.Assign):
            self._visit_expr(node.value, scope)
            for target in node.targets:
                self._bind_target(target, scope)
            return
        if isinstance(node, ast.AnnAssign):
            self._visit_annassign(node, scope)
            return
        if isinstance(node, ast.AugAssign):
            self._visit_expr(node.value, scope)
            if isinstance(node.target, ast.Name):
                self._note_use(scope, node.target.id)
                self._bind_name(node.target.id, node.target, scope)
            else:
                self._bind_target(node.target, scope)
            return
        if isinstance(node, ast.Delete):
            for target in node.targets:
                self._delete_target(target, scope)
            return
        if isinstance(node, ast.Expr):
            self._visit_expr(node.value, scope)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            if isinstance(node, ast.AsyncFor) and scope.kind != "async_function":
                _semantic_fail(node, "'async for' outside async function")
            self._visit_expr(node.iter, scope)
            self._bind_target(node.target, scope)
            scope.loop_depth += 1
            stars = scope.loop_stars
            if stars is None:
                stars = []
                scope.loop_stars = stars
            stars.append(scope.except_star)
            try:
                self._visit_statements(node.body, scope)
            finally:
                stars.pop()
                scope.loop_depth -= 1
            self._visit_statements(node.orelse, scope)
            return
        if isinstance(node, ast.While):
            self._visit_expr(node.test, scope)
            scope.loop_depth += 1
            stars = scope.loop_stars
            if stars is None:
                stars = []
                scope.loop_stars = stars
            stars.append(scope.except_star)
            try:
                self._visit_statements(node.body, scope)
            finally:
                stars.pop()
                scope.loop_depth -= 1
            self._visit_statements(node.orelse, scope)
            return
        if isinstance(node, ast.If):
            self._visit_expr(node.test, scope)
            self._visit_statements(node.body, scope)
            self._visit_statements(node.orelse, scope)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            if isinstance(node, ast.AsyncWith) and scope.kind != "async_function":
                _semantic_fail(node, "'async with' outside async function")
            for item in node.items:
                self._visit_expr(item.context_expr, scope)
                if item.optional_vars is not None:
                    self._bind_target(item.optional_vars, scope)
            self._visit_statements(node.body, scope)
            return
        try_star = getattr(ast, "TryStar", None)
        if isinstance(node, (ast.Try, try_star if try_star is not None else ast.Try)):
            is_star = try_star is not None and isinstance(node, try_star)
            self._visit_statements(node.body, scope)
            for handler in node.handlers:
                if handler.type is not None:
                    self._visit_expr(handler.type, scope)
                if handler.name:
                    if handler.name == "__debug__":
                        _semantic_fail(handler, "cannot assign to __debug__")
                    self._bind_name(handler.name, handler, scope)
                if is_star:
                    scope.except_star += 1
                try:
                    self._visit_statements(handler.body, scope)
                finally:
                    if is_star:
                        scope.except_star -= 1
            self._visit_statements(node.orelse, scope)
            self._visit_statements(node.finalbody, scope)
            return
        if isinstance(node, ast.Match):
            self._visit_expr(node.subject, scope)
            for case in node.cases:
                duplicate_names: set[str] = set()
                self._visit_pattern(case.pattern, scope, duplicate_names)
                if case.guard is not None:
                    self._visit_expr(case.guard, scope)
                self._visit_statements(case.body, scope)
            return
        if isinstance(node, getattr(ast, "TypeAlias", ())):
            self._visit_type_params(node, scope)
            self._bind_name(node.name.id, node.name, scope)
            self._visit_expr(node.value, scope, context="type alias")
            return
        if isinstance(node, (ast.Pass,)):
            return
        if isinstance(node, ast.Break):
            if not scope.loop_stars:
                if scope.except_star:
                    _semantic_fail(node, _EXCEPT_STAR_CONTROL)
                _semantic_fail(node, "'break' outside loop")
            if scope.loop_stars[-1] != scope.except_star:
                _semantic_fail(node, _EXCEPT_STAR_CONTROL)
            return
        if isinstance(node, (ast.Continue,)):
            if not scope.loop_stars:
                if scope.except_star:
                    _semantic_fail(node, _EXCEPT_STAR_CONTROL)
                _semantic_fail(node, "'continue' not properly in loop")
            if scope.loop_stars[-1] != scope.except_star:
                _semantic_fail(node, _EXCEPT_STAR_CONTROL)
            return
        if isinstance(node, ast.Raise):
            if node.exc is not None:
                self._visit_expr(node.exc, scope)
            if node.cause is not None:
                self._visit_expr(node.cause, scope)
            return
        if isinstance(node, ast.Assert):
            self._visit_expr(node.test, scope)
            if node.msg is not None:
                self._visit_expr(node.msg, scope)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                self._visit_statement(child, scope)
            elif isinstance(child, ast.expr):
                self._visit_expr(child, scope)

    def _visit_global(self, node, scope: _SemanticScope) -> None:
        for name in node.names:
            if scope.params is not None and name in scope.params:
                _semantic_fail(node, f"name '{name}' is parameter and global")
            if scope.annotated is not None and name in scope.annotated:
                _semantic_fail(node, f"annotated name '{name}' can't be global")
            if name in scope.bindings:
                _semantic_fail(node, f"name '{name}' is assigned to before global declaration")
            if scope.used is not None and name in scope.used:
                _semantic_fail(node, f"name '{name}' is used prior to global declaration")
            nonlocals = scope.nonlocal_decls
            if nonlocals is not None and name in nonlocals:
                nodes = scope.nonlocal_nodes or {}
                _semantic_fail(nodes.get(name, node), f"name '{name}' is nonlocal and global")
            if scope.global_decls is None:
                scope.global_decls = set()
                scope.global_nodes = {}
            scope.global_decls.add(name)
            scope.global_nodes[name] = node
            scope.bindings.discard(name)

    def _visit_nonlocal(self, node, scope: _SemanticScope) -> None:
        if scope.kind == "module":
            _semantic_fail(node, "nonlocal declaration not allowed at module level")
        for name in node.names:
            if scope.params is not None and name in scope.params:
                _semantic_fail(node, f"name '{name}' is parameter and nonlocal")
            if scope.annotated is not None and name in scope.annotated:
                _semantic_fail(node, f"annotated name '{name}' can't be nonlocal")
            if name in scope.bindings:
                _semantic_fail(node, f"name '{name}' is assigned to before nonlocal declaration")
            if scope.used is not None and name in scope.used:
                _semantic_fail(node, f"name '{name}' is used prior to nonlocal declaration")
            globals_ = scope.global_decls
            if globals_ is not None and name in globals_:
                nodes = scope.global_nodes or {}
                _semantic_fail(nodes.get(name, node), f"name '{name}' is nonlocal and global")
            if scope.nonlocal_decls is None:
                scope.nonlocal_decls = set()
                scope.nonlocal_nodes = {}
            scope.nonlocal_decls.add(name)
            scope.nonlocal_nodes[name] = node
            scope.bindings.discard(name)
            self.pending_nonlocals.append((name, node, scope))

    def _visit_importfrom(self, node, scope: _SemanticScope, direct: bool = False) -> None:
        if node.module == "__future__":
            if not direct or scope.kind != "module":
                _semantic_fail(node, _FUTURE_PLACEMENT)
            return
        for alias in node.names:
            if alias.name == "*":
                if scope.kind != "module":
                    _semantic_fail(
                        alias if hasattr(alias, "lineno") else node,
                        "import * only allowed at module level")
                continue
            bound = alias.asname or alias.name
            if bound == "__debug__":
                _semantic_fail(alias if hasattr(alias, "lineno") else node,
                               "cannot assign to __debug__")
            self._bind_name(bound, alias if hasattr(alias, "lineno") else node, scope)

    def _visit_annassign(self, node, scope: _SemanticScope) -> None:
        if node.annotation is not None:
            self._visit_expr(node.annotation, scope, context="annotation")
        if node.value is not None:
            self._visit_expr(node.value, scope)
        if isinstance(node.target, ast.Name):
            name = node.target.id
            if name == "__debug__":
                _semantic_fail(node.target, "cannot assign to __debug__")
            globals_ = scope.global_decls
            if globals_ is not None and name in globals_:
                _semantic_fail(node.target, f"annotated name '{name}' can't be global")
            nonlocals = scope.nonlocal_decls
            if nonlocals is not None and name in nonlocals:
                _semantic_fail(node.target, f"annotated name '{name}' can't be nonlocal")
            if scope.annotated is None:
                scope.annotated = set()
            scope.annotated.add(name)
            scope.bindings.add(name)
        else:
            self._bind_target(node.target, scope)

    def _visit_function(self, node, scope: _SemanticScope, is_async: bool) -> None:
        for decorator in node.decorator_list:
            self._visit_expr(decorator, scope)
        self._visit_argument_header(node.args, scope)
        if node.returns is not None:
            self._visit_expr(node.returns, scope, context="annotation")
        self._visit_type_params(node, scope)
        self._bind_name(node.name, node, scope)
        inner = _SemanticScope("async_function" if is_async else "function", scope)
        self._bind_arguments(node.args, inner)
        self._visit_statements(node.body, inner)
        if is_async and inner.has_yield and inner.return_value is not None:
            _semantic_fail(inner.return_value, "'return' with value in async generator")

    def _visit_keywords(self, keywords, scope: _SemanticScope) -> None:
        seen: set[str] = set()
        for keyword in keywords:
            if keyword.arg is not None:
                if keyword.arg in seen:
                    _semantic_fail(keyword, f"keyword argument repeated: {keyword.arg}")
                seen.add(keyword.arg)
            self._visit_expr(keyword.value, scope)

    def _visit_type_params(self, node, scope: _SemanticScope) -> None:
        seen: set[str] = set()
        for param in getattr(node, "type_params", ()) or ():
            name = getattr(param, "name", None)
            if name == "__debug__":
                _semantic_fail(param, "cannot assign to __debug__")
            if name is not None:
                if name in seen:
                    _semantic_fail(param, f"duplicate type parameter '{name}'")
                seen.add(name)
            self._visit_type_param(param, scope)

    def _visit_type_param(self, param, scope: _SemanticScope) -> None:
        bound = getattr(param, "bound", None)
        if bound is not None:
            self._visit_expr(bound, scope, context="TypeVar bound")
        default = getattr(param, "default_value", None)
        if default is not None:
            self._visit_expr(default, scope, context="TypeVar default")

    def _bind_pattern_name(self, name: str, node, scope: _SemanticScope,
                           seen: set[str]) -> None:
        if name == "__debug__":
            _semantic_fail(node, "cannot assign to __debug__")
        if name in seen:
            _semantic_fail(node, f"multiple assignments to name '{name}' in pattern")
        seen.add(name)
        scope.bindings.add(name)

    def _visit_pattern(self, pattern, scope: _SemanticScope, seen: set[str]) -> None:
        if isinstance(pattern, ast.MatchValue):
            self._visit_expr(pattern.value, scope)
        elif isinstance(pattern, ast.MatchSingleton):
            return
        elif isinstance(pattern, ast.MatchSequence):
            if sum(isinstance(item, ast.MatchStar) for item in pattern.patterns) > 1:
                _semantic_fail(pattern, "multiple starred names in sequence pattern")
            for item in pattern.patterns:
                self._visit_pattern(item, scope, seen)
        elif isinstance(pattern, ast.MatchMapping):
            literal_keys: list = []
            for key, item in zip(pattern.keys, pattern.patterns):
                self._visit_expr(key, scope)
                try:
                    literal = ast.literal_eval(key)
                    hash(literal)
                except Exception:  # noqa: BLE001 - attribute lookups are legal keys
                    literal = None
                else:
                    if any(literal == existing for existing in literal_keys):
                        _semantic_fail(pattern, f"mapping pattern checks duplicate key ({literal!r})")
                    literal_keys.append(literal)
                self._visit_pattern(item, scope, seen)
            if pattern.rest is not None:
                self._bind_pattern_name(pattern.rest, pattern, scope, seen)
        elif isinstance(pattern, ast.MatchClass):
            self._visit_expr(pattern.cls, scope)
            attributes: set[str] = set()
            for attribute, item in zip(pattern.kwd_attrs, pattern.kwd_patterns):
                if attribute in attributes:
                    _semantic_fail(item, f"attribute name repeated in class pattern: {attribute}")
                attributes.add(attribute)
            for item in pattern.patterns:
                self._visit_pattern(item, scope, seen)
            for item in pattern.kwd_patterns:
                self._visit_pattern(item, scope, seen)
        elif isinstance(pattern, ast.MatchStar):
            if pattern.name:
                self._bind_pattern_name(pattern.name, pattern, scope, seen)
        elif isinstance(pattern, ast.MatchAs):
            if pattern.pattern is not None:
                self._visit_pattern(pattern.pattern, scope, seen)
            if pattern.name:
                self._bind_pattern_name(pattern.name, pattern, scope, seen)
        elif isinstance(pattern, ast.MatchOr):
            alternative_sets: list[set[str]] = []
            for item in pattern.patterns:
                alternative_seen: set[str] = set()
                self._visit_pattern(item, scope, alternative_seen)
                alternative_sets.append(alternative_seen)
            if any(names != alternative_sets[0] for names in alternative_sets[1:]):
                _semantic_fail(pattern, "alternative patterns bind different names")
            for name in alternative_sets[0]:
                if name in seen:
                    _semantic_fail(pattern, f"multiple assignments to name '{name}' in pattern")
            seen.update(alternative_sets[0])

    # -- expressions -------------------------------------------------------
    def _visit_expr(self, node, scope: _SemanticScope, context=None,
                    comp_iter: bool = False, comp_forbidden=None,
                    allow_starred: bool = False) -> None:
        if node is None:
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                name = node.id
                used = scope.used
                if used is None:
                    used = set()
                    scope.used = used
                used.add(name)
            else:
                self._bind_name(node.id, node, scope)
            return
        if isinstance(node, ast.Constant):
            return
        if isinstance(node, ast.BinOp):
            self._visit_expr(node.left, scope, context, comp_iter, comp_forbidden)
            self._visit_expr(node.right, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.UnaryOp):
            self._visit_expr(node.operand, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                self._visit_expr(value, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.Attribute):
            self._visit_expr(node.value, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.Compare):
            self._visit_expr(node.left, scope, context, comp_iter, comp_forbidden)
            for comparator in node.comparators:
                self._visit_expr(comparator, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.IfExp):
            self._visit_expr(node.test, scope, context, comp_iter, comp_forbidden)
            self._visit_expr(node.body, scope, context, comp_iter, comp_forbidden)
            self._visit_expr(node.orelse, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.Starred):
            if not allow_starred:
                _semantic_fail(node, "can't use starred expression here")
            self._visit_expr(node.value, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.Lambda):
            for default in list(node.args.defaults) + list(node.args.kw_defaults):
                if default is not None:
                    self._visit_expr(default, scope, context, comp_iter, comp_forbidden)
            inner = _SemanticScope("lambda", scope)
            self._bind_arguments(node.args, inner)
            self._visit_expr(node.body, inner, None, comp_iter, None)
            return
        if isinstance(node, ast.Await):
            if context:
                _semantic_fail(
                    node,
                    f"await expression cannot be used within {_CONTEXT_ARTICLES[context]}")
            if not self._await_allowed(scope):
                nearest = self._nearest_code_scope(scope)
                if nearest is not None and nearest.kind in {"function", "lambda"}:
                    _semantic_fail(node, "'await' outside async function")
                _semantic_fail(node, "'await' outside function")
            self._visit_expr(node.value, scope, None, comp_iter, comp_forbidden)
            return
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            self._visit_yield(node, scope, isinstance(node, ast.YieldFrom), context,
                              comp_iter, comp_forbidden)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            kind = ("listcomp" if isinstance(node, ast.ListComp)
                    else "setcomp" if isinstance(node, ast.SetComp) else "dictcomp")
            self._visit_comprehension(node, scope, kind, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.GeneratorExp):
            self._visit_comprehension(node, scope, "genexp", context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.NamedExpr):
            if context:
                _semantic_fail(
                    node,
                    f"named expression cannot be used within {_CONTEXT_ARTICLES[context]}")
            if comp_iter:
                _semantic_fail(
                    node,
                    "assignment expression cannot be used in a comprehension iterable expression")
            if comp_forbidden:
                _semantic_fail(
                    node,
                    "assignment expression within a comprehension cannot be used "
                    f"in a {comp_forbidden}")
            if isinstance(node.target, ast.Name):
                target_name = node.target.id
                enclosing = scope
                while enclosing is not None:
                    if enclosing.kind in _COMP_KINDS:
                        for generator in enclosing.comp_generators or ():
                            if self._target_binds(generator.target, target_name):
                                _semantic_fail(
                                    node,
                                    "assignment expression cannot rebind "
                                    f"comprehension iteration variable '{target_name}'")
                    elif enclosing.kind in {"function", "async_function",
                                            "lambda", "class", "module"}:
                        break
                    enclosing = enclosing.parent
            self._visit_expr(node.value, scope, None, comp_iter, comp_forbidden)
            target_scope = scope
            while target_scope.kind in _COMP_KINDS:
                target_scope = target_scope.parent
            if isinstance(node.target, ast.Name):
                self._bind_name(node.target.id, node.target, target_scope)
            return
        if isinstance(node, ast.Call):
            self._visit_expr(node.func, scope, context, comp_iter, comp_forbidden)
            for argument in node.args:
                self._visit_expr(argument, scope, context, comp_iter, comp_forbidden,
                                 allow_starred=True)
            seen_keywords: set[str] = set()
            for keyword in node.keywords:
                if keyword.arg is not None:
                    if keyword.arg in seen_keywords:
                        _semantic_fail(keyword, f"keyword argument repeated: {keyword.arg}")
                    seen_keywords.add(keyword.arg)
                self._visit_expr(keyword.value, scope, context, comp_iter, comp_forbidden)
            return
        if isinstance(node, ast.Subscript):
            self._visit_expr(node.value, scope, context, comp_iter, comp_forbidden)
            self._visit_expr(node.slice, scope, context, comp_iter, comp_forbidden,
                             allow_starred=True)
            return
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for element in node.elts:
                self._visit_expr(element, scope, context, comp_iter, comp_forbidden,
                                 allow_starred=True)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self._visit_expr(child, scope, context, comp_iter, comp_forbidden)
            elif isinstance(child, ast.keyword):
                self._visit_expr(child.value, scope, context, comp_iter, comp_forbidden)

    def _visit_yield(self, node, scope: _SemanticScope, is_from: bool,
                     context, comp_iter: bool, comp_forbidden) -> None:
        comp = self._nearest_comprehension(scope)
        if comp is not None:
            _semantic_fail(node, _YIELD_COMP_MESSAGES[comp.kind])
        if context:
            _semantic_fail(
                node,
                f"yield expression cannot be used within {_CONTEXT_ARTICLES[context]}")
        inner = self._nearest_code_scope(scope)
        if inner is None or inner.kind not in {"function", "async_function", "lambda"}:
            _semantic_fail(node, "'yield from' outside function" if is_from
                           else "'yield' outside function")
        if is_from and inner.kind == "async_function":
            _semantic_fail(node, "'yield from' inside async function")
        current = inner
        if current.kind in {"function", "async_function"}:
            current.has_yield = True
        self._visit_expr(node.value, scope, None, comp_iter, comp_forbidden)

    def _comprehension_needs_async(self, node) -> bool:
        for generator in node.generators:
            if generator.is_async:
                return True
        for generator in node.generators[1:]:
            if self._expr_needs_async(generator.iter):
                return True
        for generator in node.generators:
            for test in generator.ifs:
                if self._expr_needs_async(test):
                    return True
        parts = ([node.key, node.value] if isinstance(node, ast.DictComp)
                 else [node.elt])
        return any(self._expr_needs_async(part) for part in parts)

    def _visit_comprehension(self, node, scope: _SemanticScope, kind: str,
                             context, comp_iter: bool, comp_forbidden) -> None:
        generators = node.generators
        first = generators[0]
        # The outermost iterable runs in the enclosing scope (and annotation or
        # type scope); everything else runs in the comprehension's own scope.
        self._visit_expr(first.iter, scope, context, True, comp_forbidden)
        if kind != "genexp" and self._comprehension_needs_async(node) \
                and (context is not None or not self._await_allowed(scope)):
            _semantic_fail(
                node, "asynchronous comprehension outside of an asynchronous function")
        inner_forbidden = comp_forbidden
        if inner_forbidden is None and context in _COMPREHENSION_CONTEXT:
            inner_forbidden = _COMPREHENSION_CONTEXT[context]
        inner = _SemanticScope(kind, scope)
        inner.comp_generators = generators
        self._bind_target(first.target, inner)
        for condition in first.ifs:
            self._visit_expr(condition, inner, None, comp_iter, inner_forbidden)
        for generator in generators[1:]:
            self._visit_expr(generator.iter, inner, None, True, inner_forbidden)
            self._bind_target(generator.target, inner)
            for condition in generator.ifs:
                self._visit_expr(condition, inner, None, comp_iter, inner_forbidden)
        if isinstance(node, ast.DictComp):
            self._visit_expr(node.key, inner, None, comp_iter, inner_forbidden)
            self._visit_expr(node.value, inner, None, comp_iter, inner_forbidden)
        else:
            self._visit_expr(node.elt, inner, None, comp_iter, inner_forbidden)

    @staticmethod
    def _target_binds(target, name: str) -> bool:
        stack = [target]
        while stack:
            current = stack.pop()
            if isinstance(current, ast.Name):
                if current.id == name:
                    return True
            elif isinstance(current, (ast.Tuple, ast.List)):
                stack.extend(current.elts)
            elif isinstance(current, ast.Starred):
                stack.append(current.value)
            elif isinstance(current, getattr(ast, "MatchStar", ())):
                if getattr(current, "name", None) == name:
                    return True
        return False

    @staticmethod
    def _nearest_comprehension(scope: _SemanticScope):
        current = scope
        while current is not None:
            if current.kind in _COMP_KINDS:
                return current
            if current.kind in {"function", "async_function", "lambda", "class", "module"}:
                return None
            current = current.parent
        return None

    @staticmethod
    def _nearest_code_scope(scope: _SemanticScope):
        current = scope
        while current is not None:
            if current.kind in {"function", "async_function", "lambda", "class", "module"}:
                return current
            current = current.parent
        return None

    @staticmethod
    def _await_allowed(scope: _SemanticScope) -> bool:
        current = scope
        while current is not None:
            if current.kind in {"async_function", "genexp"}:
                return True
            if current.kind in {"function", "lambda", "class", "module"}:
                return False
            current = current.parent
        return False

    @staticmethod
    def _expr_needs_async(expr) -> bool:
        stack = [expr]
        while stack:
            current = stack.pop()
            if isinstance(current, (ast.Lambda, ast.GeneratorExp)):
                continue
            if isinstance(current, ast.Await):
                return True
            if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp)):
                if any(generator.is_async for generator in current.generators):
                    return True
            stack.extend(ast.iter_child_nodes(current))
        return False


def _python_semantic_issues(tree, relative: str) -> list[dict]:
    """Compile-time semantic syntax checks without CPython's serialised compiler."""
    try:
        failures = _PythonSyntaxValidator(tree).issues()
    except RecursionError:
        # Pathologically deep trees fall back to the reference compiler.
        try:
            compile(tree, relative, "exec")
        except SyntaxError as error:
            return [_syntax_issue(relative, error.lineno, error.offset, error.msg)]
        return []
    return [_syntax_issue(relative, failure.line, failure.column, failure.message)
            for failure in failures]


def _top_level_spans(tree) -> tuple[int, ...]:
    """Flat ``(start, end)`` line spans (zero-based, end exclusive) per block."""
    spans: list[int] = []
    for node in tree.body:
        start = int(getattr(node, "lineno", 1) or 1)
        for decorator in getattr(node, "decorator_list", ()) or ():
            start = min(start, int(getattr(decorator, "lineno", start) or start))
        end = int(getattr(node, "end_lineno", None) or start)
        spans.extend((max(0, start - 1), max(start, end)))
    return tuple(spans)


def _shift_syntax_message(message: str, line_offset: int) -> str:
    """Rewrite line references inside a parser message for a parsed slice."""
    if not line_offset:
        return str(message)
    return re.sub(
        r"\b(on line |detected at line )(\d+)",
        lambda match: match.group(1) + str(int(match.group(2)) + line_offset),
        str(message))


def _compile_and_spans(text: str, relative: str, line_offset: int = 0):
    """Parse once, run semantic syntax checks and read the top-level spans."""
    with _syntax_gc_window():
        try:
            tree = ast.parse(text, filename=relative)
        except SyntaxError as error:
            return None, [_syntax_issue(
                relative, (error.lineno or 1) + line_offset, error.offset or 1,
                _shift_syntax_message(error.msg, line_offset))]
        except (ValueError, OverflowError, MemoryError) as error:
            return None, [_syntax_issue(relative, 1 + line_offset, 1, str(error))]
        issues = _python_semantic_issues(tree, relative)
        if issues:
            for issue in issues:
                issue["line"] = int(issue["line"]) + line_offset
            return None, issues
        spans = _top_level_spans(tree)
        if line_offset:
            spans = tuple(value + line_offset for value in spans)
        return spans, []


def _changed_window(before_lines: list[str], after_lines: list[str]):
    """Common prefix count and exclusive change ends in old and new lines.

    Matches 256-line blocks first so a small edit in a large file trims in a
    few hundred C-level list comparisons rather than one Python loop per line.
    """
    limit = min(len(before_lines), len(after_lines))
    step = 256
    prefix = 0
    while (prefix + step <= limit
           and before_lines[prefix:prefix + step] == after_lines[prefix:prefix + step]):
        prefix += step
    while prefix < limit and before_lines[prefix] == after_lines[prefix]:
        prefix += 1
    suffix = 0
    remaining = limit - prefix
    while suffix + step <= remaining:
        if (before_lines[len(before_lines) - suffix - step:len(before_lines) - suffix]
                != after_lines[len(after_lines) - suffix - step:len(after_lines) - suffix]):
            break
        suffix += step
    while (suffix < remaining
           and before_lines[len(before_lines) - 1 - suffix]
           == after_lines[len(after_lines) - 1 - suffix]):
        suffix += 1
    return prefix, len(before_lines) - suffix, len(after_lines) - suffix


def _block_ending_after(spans: tuple[int, ...], line: int) -> int:
    """First block whose end is strictly after ``line`` (binary search)."""
    low, high = 0, len(spans) // 2
    while low < high:
        middle = (low + high) // 2
        if spans[2 * middle + 1] <= line:
            low = middle + 1
        else:
            high = middle
    return low


def _block_starting_at_or_after(spans: tuple[int, ...], line: int) -> int:
    """First block whose start is at or after ``line`` (binary search)."""
    low, high = 0, len(spans) // 2
    while low < high:
        middle = (low + high) // 2
        if spans[2 * middle] < line:
            low = middle + 1
        else:
            high = middle
    return low


def _first_code_line(lines: list[str], start: int, stop: int) -> int:
    """First line that is neither blank nor a comment-only line."""
    position = start
    while position < stop:
        stripped = lines[position].strip()
        if stripped and not stripped.startswith("#"):
            return position
        position += 1
    return position


def _incremental_python_spans(old_lines: list[str], new_lines: list[str],
                             spans: tuple[int, ...], relative: str):
    """Re-parse only the top-level blocks an edit can have changed."""
    if not spans or len(spans) % 2:
        raise ValueError("no cached spans")
    blocks = len(spans) // 2
    old_count = len(old_lines)
    if (spans[0] < 0 or spans[-1] > old_count
            or spans[0] > spans[1] or spans[-2] > spans[-1]):
        raise ValueError("bad cached span")
    prefix, old_hi, new_hi = _changed_window(old_lines, new_lines)
    delta = len(new_lines) - len(old_lines)
    first = _block_ending_after(spans, prefix)
    last_exclusive = _block_starting_at_or_after(spans, old_hi)
    if first < blocks and spans[2 * first] < old_hi:
        # At least one top-level block overlaps the changed line window.  Keep
        # one following block in the slice: a decorator left behind by the
        # changed block can become the decorator of that next definition.
        if last_exclusive <= first:
            raise ValueError("overlap outside block list")
        start_index = first
        remove_end = min(blocks, last_exclusive + 1)
        slice_start = min(spans[2 * first], prefix)
    else:
        # Comments, blank lines, or a new statement between blocks.  Include the
        # following block whole so a decorator inserted above it stays attached.
        start_index = last_exclusive
        remove_end = min(blocks, last_exclusive + 1)
        previous_end = spans[2 * last_exclusive - 1] if last_exclusive > 0 else 0
        if previous_end > prefix:
            raise ValueError("window starts inside a block")
        slice_start = previous_end
    # A change can move the boundary of an unchanged block: deleting a suite
    # header lets the following indented lines join the previous block, and an
    # inserted indented line joins the block above it.  Expand to neighbouring
    # blocks until both slice edges are real top-level boundaries in the new
    # text, so a slice is always a complete module fragment on its own.
    slice_end = (spans[2 * remove_end] + delta if remove_end < blocks
                 else len(new_lines))
    while True:
        limit = min(slice_end, len(new_lines))
        probe = _first_code_line(new_lines, slice_start, limit)
        if probe >= limit or not new_lines[probe][:1].isspace():
            break
        if start_index <= 0:
            break
        start_index -= 1
        slice_start = spans[2 * start_index]
    while remove_end < blocks:
        boundary = spans[2 * remove_end] + delta
        if not (0 <= boundary <= len(new_lines)):
            raise ValueError("invalid boundary")
        if boundary >= len(new_lines) or not new_lines[boundary][:1].isspace():
            break
        remove_end += 1
    slice_end = (spans[2 * remove_end] + delta if remove_end < blocks
                 else len(new_lines))
    if not (0 <= slice_start <= slice_end <= len(new_lines)):
        raise ValueError("invalid slice bounds")
    if slice_start > prefix or slice_end < new_hi:
        raise ValueError("slice does not cover the change")
    slice_text = "".join(new_lines[slice_start:slice_end])
    if ("__future__" in slice_text
            and (slice_start > 0 or slice_end < len(new_lines))):
        # A future import is only legal before any other module statement; a
        # partial slice cannot know what precedes it in the untouched prefix.
        raise ValueError("future import requires module context")
    slice_spans, issues = _compile_and_spans(slice_text, relative, slice_start)
    if issues:
        # A slice can cut off a delimiter, string or comment that continues in
        # the untouched suffix; let the full parse produce the authoritative
        # error and message instead of reporting a slice-relative one.
        raise ValueError("slice syntax requires a full parse")
    if slice_spans is None:
        raise ValueError("slice produced no spans")
    before = spans[:start_index * 2]
    if delta:
        after = tuple(value + delta for value in spans[remove_end * 2:])
    else:
        after = spans[remove_end * 2:]
    if before and slice_spans and before[-1] > slice_spans[0]:
        raise ValueError("blocks overlap before slice")
    if after and slice_spans and slice_spans[-1] > after[0]:
        raise ValueError("blocks overlap after slice")
    if before and not slice_spans and after and before[-1] > after[0]:
        raise ValueError("blocks overlap across slice")
    result = before + slice_spans + after
    return result, []


def _store_syntax_cache(path_key: str, text: str, spans, issues) -> None:
    global _SYNTAX_CACHE_CHARS_USED
    value = (text, spans, tuple(dict(issue) for issue in issues))
    with _SYNTAX_LOCK:
        old = _SYNTAX_CACHE.pop(path_key, None)
        if old is not None:
            _SYNTAX_CACHE_CHARS_USED -= len(old[0])
        if len(text) * 2 > _SYNTAX_CACHE_CHARS:
            return
        _SYNTAX_CACHE[path_key] = value
        _SYNTAX_CACHE_CHARS_USED += len(text)
        while (len(_SYNTAX_CACHE) > _SYNTAX_CACHE_ENTRIES
               or _SYNTAX_CACHE_CHARS_USED > _SYNTAX_CACHE_CHARS):
            _, dropped = _SYNTAX_CACHE.popitem(last=False)
            _SYNTAX_CACHE_CHARS_USED -= len(dropped[0])


def _store_content_syntax(key, text: str, spans, issues) -> None:
    global _SYNTAX_CONTENT_CHARS_USED
    value = (text, spans, tuple(dict(issue) for issue in issues))
    with _SYNTAX_LOCK:
        old = _SYNTAX_CONTENT_CACHE.pop(key, None)
        if old is not None:
            _SYNTAX_CONTENT_CHARS_USED -= len(old[0])
        if len(text) * 2 > _SYNTAX_CACHE_CHARS:
            return
        _SYNTAX_CONTENT_CACHE[key] = value
        _SYNTAX_CONTENT_CHARS_USED += len(text)
        while (len(_SYNTAX_CONTENT_CACHE) > _SYNTAX_CACHE_ENTRIES
               or _SYNTAX_CONTENT_CHARS_USED > _SYNTAX_CACHE_CHARS):
            _, dropped = _SYNTAX_CONTENT_CACHE.popitem(last=False)
            _SYNTAX_CONTENT_CHARS_USED -= len(dropped[0])


def _incremental_python_syntax(path_key: str, relative: str, text: str) -> list[dict]:
    """Syntax-check Python text, re-parsing only edited top-level blocks."""
    with _SYNTAX_LOCK:
        entry = _SYNTAX_CACHE.get(path_key)
        if entry is not None:
            _SYNTAX_CACHE.move_to_end(path_key)
    if entry is not None and entry[0] == text:
        return [dict(issue) for issue in entry[2]]
    computed = False
    spans: tuple[int, ...] | None = None
    issues: list[dict] = []
    if entry is not None and entry[1] is not None and entry[0] != text:
        try:
            old_lines = entry[0].splitlines(keepends=True)
            new_lines = text.splitlines(keepends=True)
            spans, issues = _incremental_python_spans(
                old_lines, new_lines, entry[1], relative)
            computed = True
        except (ValueError, IndexError):
            computed = False
    if computed:
        key = (len(text), hash(text))
        _store_content_syntax(key, text, spans, issues)
    if not computed:
        key = (len(text), hash(text))
        owner = False
        event = None
        with _SYNTAX_LOCK:
            content = _SYNTAX_CONTENT_CACHE.get(key)
            if content is not None and content[0] == text:
                _SYNTAX_CONTENT_CACHE.move_to_end(key)
                spans = content[1]
                issues = [dict(issue, path=relative) for issue in content[2]]
                computed = True
            else:
                event = _SYNTAX_INFLIGHT.get(key)
                if event is None:
                    event = threading.Event()
                    _SYNTAX_INFLIGHT[key] = event
                    owner = True
        if not computed and not owner:
            event.wait(timeout=60.0)
            with _SYNTAX_LOCK:
                content = _SYNTAX_CONTENT_CACHE.get(key)
                if content is not None and content[0] == text:
                    _SYNTAX_CONTENT_CACHE.move_to_end(key)
                    spans = content[1]
                    issues = [dict(issue, path=relative) for issue in content[2]]
                    computed = True
        if not computed:
            if owner:
                try:
                    spans, issues = _compile_and_spans(text, relative)
                    _store_content_syntax(key, text, spans, issues)
                    computed = True
                finally:
                    with _SYNTAX_LOCK:
                        _SYNTAX_INFLIGHT.pop(key, None)
                    event.set()
            else:
                spans, issues = _compile_and_spans(text, relative)
                _store_content_syntax(key, text, spans, issues)
                computed = True
    _store_syntax_cache(path_key, text, spans, issues)
    return [dict(issue) for issue in issues]


def quick_diagnostic_issues(path_key: str, relative: str, text: str,
                            suffix: str) -> list[dict]:
    """Cheap validity check for automatic post-edit diagnostics.

    Large Python files re-parse only the top-level blocks an edit touched;
    pyflakes runs on the explicit ``code.diagnostics`` path instead.
    """
    if suffix in {".py", ".pyw"}:
        return _incremental_python_syntax(path_key, relative, text)
    if suffix == ".json":
        return _syntax_issues(text, relative, suffix)
    return []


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
                 os_access: bool = False, on_output=None, browser=None,
                 env_allow=None, network_allow=None, network_deny=None, on_http=None,
                 memory_mb: int = 0, cpu_seconds: int = 0):
        self.project_root = Path(root).resolve()  # <root> (Studio project root)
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
        self.env_allow = [str(item) for item in (env_allow or []) if str(item).strip()][:128]
        self.network_allow = [str(item).lower().strip() for item in (network_allow or [])
                              if str(item).strip()][:128]
        self.network_deny = [str(item).lower().strip() for item in (network_deny or [])
                             if str(item).strip()][:128]
        self.on_http = on_http
        self.memory_mb = max(0, int(memory_mb or 0))
        self.cpu_seconds = max(0, int(cpu_seconds or 0))

    def _resource_preexec(self):
        """Apply configured POSIX CPU/memory limits to one child process."""
        if os.name != "posix" or (not self.memory_mb and not self.cpu_seconds):
            return None
        memory = self.memory_mb
        cpu = self.cpu_seconds

        def apply_limits() -> None:
            try:
                import resource
            except ImportError:  # pragma: no cover - platform without resource
                return
            if cpu and hasattr(resource, "RLIMIT_CPU"):
                try:
                    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
                except (ValueError, OSError):
                    pass
            if memory and hasattr(resource, "RLIMIT_AS"):
                limit = memory * 1024 * 1024
                try:
                    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
                except (ValueError, OSError):
                    pass

        return apply_limits

    def _emit_http(self, method: str, url: str, status: int, headers, body,
                   started: float) -> None:
        """Report one completed HTTP exchange to an optional capture callback."""
        if self.on_http is None:
            return
        try:
            self.on_http({
                "method": str(method or "GET").upper()[:16],
                "url": str(url or "")[:4_000],
                "status": int(status or 0),
                "headers": headers if isinstance(headers, (dict, list)) else {},
                "body": body if isinstance(body, (str, bytes)) else "",
                "duration_ms": max(0.0, (time.monotonic() - started) * 1000.0),
            })
        except Exception:  # noqa: BLE001 - capture must never affect the request
            pass

    def _panel_guard(self, allow_private: bool):
        """The URL check for private-address access, shared with the panel.

        The network allow/deny policy applies even when private addresses are
        permitted, so this validator always stays installed.
        """
        return lambda target: self._validate_public_url(target, bool(allow_private))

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
            for _path, relative in self._walk_entries():
                candidates.append(relative)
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
        started = time.monotonic()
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
            try:
                error_headers = dict(error.headers.items()) if error.headers else {}
            except (AttributeError, TypeError):
                error_headers = {}
            self._emit_http(method, url, error.code, error_headers, body_text, started)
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
        self._emit_http(method, url, status, response_headers, text, started)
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

    def _web_fetcher(self, context: dict):
        """Adapt this runner's guarded http.fetch into the search provider fetcher."""
        def fetcher(url: str, timeout: float, allow_private: bool) -> dict:
            return self.http_fetch({
                "url": url, "method": "GET", "timeout": timeout,
                "allow_private": allow_private,
            }, context)
        return fetcher

    def web_search(self, params: dict, context: dict) -> dict:
        """Search the web, news, papers and developer sources through the shared registry.

        The default web providers (Bing, DuckDuckGo, Mojeek, Wikipedia, Hacker News)
        and news feeds (Google News, Bing News, Yahoo News, an optional custom feed)
        are merged and deduplicated; ``source`` can also name any built-in provider,
        a group such as ``india`` or ``academic``, or a comma-separated list.  A
        provider failure falls through to the next source and is reported in
        ``fallbacks`` instead of failing the whole search; total failure raises
        an actionable error.  Optional domain, date-range and recency filters narrow
        results, and ``sort``, ``offset`` and ``max_per_domain`` control ranking and
        paging.  ``fetch_pages`` reads readable text from the top results through the
        same guarded HTTP fetcher, bounded by ``max_page_chars``.
        """
        self._check_cancelled()
        try:
            return run_web_search(params, self._web_fetcher(context),
                                  dry_run=self.dry_run, cancelled=self.cancelled)
        except WebSearchError as error:
            raise ToolError(str(error)) from error

    def news_headlines(self, params: dict, context: dict) -> dict:
        """Read a public RSS/Atom feed as dated, linked headlines.

        Google News is the default source.  A caller can pass any public feed
        URL; a ``query`` filters that feed, and is also sent to Google News as
        its search term.  Only public addresses are reached unless the server
        is in OS-access mode or the ability explicitly opts in.
        """
        self._check_cancelled()
        try:
            return run_news_headlines(params, self._web_fetcher(context),
                                      dry_run=self.dry_run, cancelled=self.cancelled)
        except WebSearchError as error:
            raise ToolError(str(error)) from error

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
            snapshot_params = self._browser_snapshot_params(params)
            snapshot_params["max_chars"] = max_chars
            try:
                result = self.browser.fetch(
                    url=url or None, guard=self._panel_guard(allow_private),
                    allow_private=allow_private, timeout_ms=int(timeout * 1000),
                    params=snapshot_params,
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
                    env=self._shell_environment(),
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
        def handler(route):
            url = str(getattr(route.request, "url", "") or "")
            if url.startswith(("http://", "https://")):
                try:
                    self._validate_public_url(url, bool(allow_private))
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
                state = str(item.get("state") or "visible").strip().lower()
                action["state"] = state if state in {
                    "attached", "detached", "hidden", "visible"} else "visible"
            elif kind == "wait_for_text":
                text = str(item.get("text") or item.get("value") or "").strip()
                if not text:
                    raise ToolError(f"Action {index + 1} (wait_for_text) needs text")
                action["text"] = text[:2_000]
                action["exact"] = bool(item.get("exact"))
            elif kind == "wait_for_url":
                pattern = str(item.get("pattern") or item.get("url") or "").strip()
                if not pattern:
                    raise ToolError(f"Action {index + 1} (wait_for_url) needs a pattern or url")
                if "://" in pattern:
                    self._validate_public_url(pattern, allow_private, resolve=not self.dry_run)
                action["pattern"] = pattern[:1_000]
            elif kind == "wait_for_load_state":
                state = str(item.get("state") or "load").strip().lower()
                action["state"] = state if state in {
                    "commit", "domcontentloaded", "load", "networkidle"} else "load"
            elif kind == "wait_for_function":
                expression = str(item.get("expression") or item.get("value") or "").strip()
                if not expression:
                    raise ToolError(f"Action {index + 1} (wait_for_function) needs an expression")
                action["expression"] = expression[:4_000]
            elif kind in {"fill", "type"}:
                if not selector:
                    raise ToolError(f"Action {index + 1} ({kind}) needs a selector")
                action["value"] = str(item.get("value", item.get("text", "")))[:20_000]
            elif kind == "clear":
                if not selector:
                    raise ToolError(f"Action {index + 1} (clear) needs a selector")
            elif kind == "select":
                if not selector:
                    raise ToolError(f"Action {index + 1} (select) needs a selector")
                action["value"] = str(item.get("value", item.get("option", "")))[:2_000]
            elif kind == "press":
                key = str(item.get("key") or item.get("value") or "").strip()
                if not key:
                    raise ToolError(f"Action {index + 1} (press) needs a key")
                action["key"] = key[:40]
            elif kind in {"key_down", "key_up"}:
                key = str(item.get("key") or "").strip()
                if not key:
                    raise ToolError(f"Action {index + 1} ({kind}) needs a key")
                action["key"] = key[:40]
            elif kind in {"click", "dblclick", "rightclick", "check", "uncheck",
                           "hover", "focus", "blur"}:
                if not selector:
                    raise ToolError(f"Action {index + 1} ({kind}) needs a selector")
            elif kind == "drag":
                if not selector:
                    raise ToolError(f"Action {index + 1} (drag) needs a selector")
                target = str(item.get("target") or item.get("to_selector") or "").strip()
                if target:
                    action["target"] = target[:500]
                elif any(key in item for key in ("to_x", "to_y", "x", "y")):
                    try:
                        action["to_x"] = float(item.get("to_x", item.get("x", 0)))
                        action["to_y"] = float(item.get("to_y", item.get("y", 0)))
                    except (TypeError, ValueError, OverflowError):
                        raise ToolError(
                            f"Action {index + 1} (drag) needs numeric to_x/to_y") from None
                else:
                    raise ToolError(
                        f"Action {index + 1} (drag) needs a target selector or to_x/to_y")
                try:
                    action["steps"] = max(1, min(50, int(item.get("steps") or 10)))
                except (TypeError, ValueError, OverflowError):
                    action["steps"] = 10
            elif kind in {"mouse_move", "mouse_click", "mouse_down", "mouse_up"}:
                try:
                    action["x"] = float(item.get("x") or 0)
                    action["y"] = float(item.get("y") or 0)
                except (TypeError, ValueError, OverflowError):
                    raise ToolError(
                        f"Action {index + 1} ({kind}) needs numeric x and y") from None
                button = str(item.get("button") or "left").strip().lower()
                action["button"] = button if button in {"left", "middle", "right"} else "left"
                if kind == "mouse_click":
                    try:
                        action["click_count"] = max(
                            1, min(3, int(item.get("click_count") or 1)))
                    except (TypeError, ValueError, OverflowError):
                        action["click_count"] = 1
            elif kind == "download":
                if not selector:
                    raise ToolError(f"Action {index + 1} (download) needs a selector")
                target = str(item.get("path") or item.get("file") or "").strip()
                if not target:
                    raise ToolError(f"Action {index + 1} (download) needs a path")
                action["path"] = str(self._sandbox_path(target, for_write=True))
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
                    page.wait_for_selector(action["selector"],
                                           state=action.get("state") or "visible",
                                           timeout=timeout_ms)
                elif kind == "wait_for_text":
                    page.get_by_text(action["text"],
                                     exact=bool(action.get("exact"))).first.wait_for(
                                         state="visible", timeout=timeout_ms)
                elif kind == "wait_for_url":
                    page.wait_for_url(action["pattern"], timeout=timeout_ms)
                elif kind == "wait_for_load_state":
                    page.wait_for_load_state(action.get("state") or "load",
                                             timeout=timeout_ms)
                elif kind == "wait_for_function":
                    page.wait_for_function(action["expression"], timeout=timeout_ms)
                elif kind == "click":
                    page.locator(action["selector"]).first.click(timeout=timeout_ms)
                elif kind == "dblclick":
                    page.locator(action["selector"]).first.dblclick(timeout=timeout_ms)
                elif kind == "rightclick":
                    page.locator(action["selector"]).first.click(
                        button="right", timeout=timeout_ms)
                elif kind == "fill":
                    page.locator(action["selector"]).first.fill(action["value"],
                                                                timeout=timeout_ms)
                elif kind == "clear":
                    page.locator(action["selector"]).first.fill("", timeout=timeout_ms)
                elif kind == "type":
                    page.locator(action["selector"]).first.press_sequentially(
                        action["value"], timeout=timeout_ms)
                elif kind == "press":
                    if action.get("selector"):
                        page.locator(action["selector"]).first.press(action["key"],
                                                                     timeout=timeout_ms)
                    else:
                        page.keyboard.press(action["key"])
                elif kind == "key_down":
                    page.keyboard.down(action["key"])
                elif kind == "key_up":
                    page.keyboard.up(action["key"])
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
                elif kind == "drag":
                    source = page.locator(action["selector"]).first
                    if action.get("target"):
                        source.drag_to(page.locator(action["target"]).first,
                                       timeout=timeout_ms)
                    else:
                        box = source.bounding_box()
                        if not box:
                            raise ToolError("Drag source has no bounding box")
                        start_x = box["x"] + box["width"] / 2.0
                        start_y = box["y"] + box["height"] / 2.0
                        page.mouse.move(start_x, start_y)
                        page.mouse.down()
                        page.mouse.move(float(action.get("to_x", start_x)),
                                        float(action.get("to_y", start_y)),
                                        steps=int(action.get("steps") or 10))
                        page.mouse.up()
                elif kind in {"mouse_move", "mouse_click", "mouse_down", "mouse_up"}:
                    button = action.get("button") or "left"
                    if kind == "mouse_move":
                        page.mouse.move(action["x"], action["y"])
                    elif kind == "mouse_click":
                        page.mouse.click(action["x"], action["y"], button=button,
                                         click_count=int(action.get("click_count") or 1))
                    elif kind == "mouse_down":
                        page.mouse.move(action["x"], action["y"])
                        page.mouse.down(button=button)
                    else:
                        page.mouse.move(action["x"], action["y"])
                        page.mouse.up(button=button)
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
                elif kind == "download":
                    with page.expect_download(timeout=timeout_ms) as download_info:
                        page.locator(action["selector"]).first.click(timeout=timeout_ms)
                    download = download_info.value
                    download.save_as(action["path"])
                    outcome.update({
                        "path": action["path"],
                        "suggested_filename": str(
                            getattr(download, "suggested_filename", "") or "")[:200],
                    })
            except Exception as failure:  # noqa: BLE001 - report the page's own error
                outcome.update({"ok": False, "error": str(failure)[:500]})
                results.append(outcome)
                break
            results.append(outcome)
        return results

    @staticmethod
    def _browser_snapshot_params(params: dict) -> dict:
        """Select and bound the inspection collections a snapshot returns."""
        flags = {
            "include_links": True, "include_forms": True, "include_aria": False,
            "include_headings": False, "include_meta": False, "include_frames": False,
            "include_console": False, "include_network": False, "include_errors": False,
            "include_selection": False,
        }
        result = {"max_chars": params.get("max_chars") or 20_000}
        for key, default in flags.items():
            result[key] = _truthy(params.get(key), default)
        for key in ("console_limit", "network_limit", "network_url", "network_method",
                    "network_status", "network_type"):
            if key in params and params.get(key) not in (None, ""):
                result[key] = params[key]
        return result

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
        if any(_truthy(params.get(key), False)
               for key in ("include_headings", "include_meta", "include_selection")):
            try:
                info = page.evaluate(
                    "() => { const clean = v => String(v || '').replace(/\\s+/g, ' ').trim();"
                    " const headings = []; for (const node of document.querySelectorAll('h1,h2,h3,h4,h5,h6')) {"
                    " const text = clean(node.innerText || node.textContent).slice(0, 200);"
                    " if (!text) continue; const item = {level: Number(String(node.tagName || 'h1').slice(1)) || 1, text};"
                    " const id = String(node.id || '').trim();"
                    " if (/^[A-Za-z][A-Za-z0-9_-]{0,80}$/.test(id)) item.selector = '#' + id;"
                    " headings.push(item); if (headings.length >= 50) break; }"
                    " const meta = {}; for (const node of document.querySelectorAll('meta[name],meta[property]')) {"
                    " const key = clean(node.getAttribute('name') || node.getAttribute('property')).slice(0, 80);"
                    " const content = clean(node.getAttribute('content')).slice(0, 300);"
                    " if (key && content && !(key in meta)) meta[key] = content; }"
                    " const active = document.activeElement; let activeInfo = null;"
                    " if (active && active !== document.body) { activeInfo = {tag: String(active.tagName || '').toLowerCase()};"
                    " const id = String(active.id || '').trim(); if (id) activeInfo.id = id.slice(0, 120); }"
                    " const selection = window.getSelection ? String(window.getSelection() || '').slice(0, 2000) : '';"
                    " return {lang: document.documentElement.lang || '', headings, meta, active: activeInfo,"
                    " selection, scroll: {x: Math.round(window.scrollX || 0), y: Math.round(window.scrollY || 0),"
                    " width: Math.round(document.documentElement.scrollWidth || 0),"
                    " height: Math.round(document.documentElement.scrollHeight || 0)},"
                    " viewport: {width: window.innerWidth || 0, height: window.innerHeight || 0}}; }") or {}
            except Exception:  # noqa: BLE001
                info = {}
            if _truthy(params.get("include_headings"), False):
                result["headings"] = list(info.get("headings") or [])[:50]
            if _truthy(params.get("include_meta"), False):
                result["meta"] = dict(info.get("meta") or {})
                result["lang"] = str(info.get("lang") or "")
            if _truthy(params.get("include_selection"), False):
                result["selection"] = str(info.get("selection") or "")
                result["active"] = info.get("active")
                result["scroll"] = info.get("scroll") or {}
                result["viewport"] = info.get("viewport") or {}
        if _truthy(params.get("include_frames"), False):
            frames = []
            try:
                all_frames = list(page.frames)
            except Exception:  # noqa: BLE001
                all_frames = []
            index_by_frame = {id(frame): index for index, frame in enumerate(all_frames)}
            for index, frame in enumerate(all_frames[:50]):
                parent = getattr(frame, "parent_frame", None)
                frames.append({
                    "index": index,
                    "url": str(getattr(frame, "url", "") or "")[:2_000],
                    "name": str(getattr(frame, "name", "") or "")[:200],
                    "is_main": frame == getattr(page, "main_frame", None),
                    "parent": index_by_frame.get(id(parent), -1) if parent is not None else -1,
                })
            result["frames"] = frames
            result["frame_count"] = len(all_frames)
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
        vision = vision_configuration()
        if vision["configured"]:
            hint = ("Use image.inspect for local analysis, or vision.analyze to ask a "
                    "question about it.")
        else:
            hint = ("Use image.inspect for local analysis; no vision endpoint is "
                    "configured on this server.")
        result.setdefault("hint", hint)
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
            snapshot_params = self._browser_snapshot_params(params)
            try:
                result = self.browser.act(
                    actions, url=url or None, guard=self._panel_guard(allow_private),
                    allow_private=allow_private,
                    timeout_ms=min(120_000, int(timeout * 1000)),
                    params=snapshot_params,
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
                env=self._shell_environment(),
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
            raise ToolError(
                "Unknown browser.dom action " + repr(action) + "; use one of "
                + ", ".join(sorted(BROWSER_DOM_ACTIONS)))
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
            raise ToolError(
                "Unknown browser.context action " + repr(action) + "; use one of "
                + ", ".join(sorted(BROWSER_CONTEXT_ACTIONS)))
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
        raw_action = str(params.get("action") or "info").strip().lower()
        kind = str(params.get("kind") or "").strip().lower()
        action = raw_action
        # Accept the natural verbs models reach for while the canonical names
        # stay explicit in the error and the tool description.
        if action in {"inspect", "show", "summary"}:
            action = "info"
        elif action in {"list_cookies", "get_cookies", "cookie"}:
            action = "cookies"
        elif action in {"set", "write"}:
            action = "set_storage" if kind in {"local", "session"} else "set_cookie"
        elif action == "remove":
            action = "remove_storage" if kind in {"local", "session"} else "remove_cookie"
        elif action == "snapshots":
            action = "list"
        if action not in BROWSER_SESSION_ACTIONS:
            raise ToolError(
                "Unknown browser.session action " + repr(raw_action) + "; use one of "
                + ", ".join(sorted(BROWSER_SESSION_ACTIONS)))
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
        request = dict(params)
        request["action"] = action
        return self._panel_browser(
            "session", params=request, guard=self._panel_guard(allow_private),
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
        self._check_network_policy(host, port)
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

    @staticmethod
    def _host_pattern_match(host: str, pattern: str) -> bool:
        host = str(host or "").lower().rstrip(".")
        pattern = str(pattern or "").lower().strip().rstrip(".")
        if not host or not pattern:
            return False
        if pattern.startswith("*."):
            suffix = pattern[1:]
            return host.endswith(suffix) and len(host) > len(suffix)
        return host == pattern

    def _check_network_policy(self, host: str, port: int) -> None:
        """Enforce the workspace's host allow/deny lists before any fetch."""
        if not self.network_allow and not self.network_deny:
            return
        for pattern in self.network_deny:
            host_pattern, _, port_pattern = pattern.partition(":")
            if self._host_pattern_match(host, host_pattern) and (
                    not port_pattern or str(port) == port_pattern):
                raise ToolError(f"Network policy blocks host {host}")
        if self.network_allow:
            for pattern in self.network_allow:
                host_pattern, _, port_pattern = pattern.partition(":")
                if self._host_pattern_match(host, host_pattern) and (
                        not port_pattern or str(port) == port_pattern):
                    return
            raise ToolError(
                f"Network policy allows only: {', '.join(self.network_allow[:8])}")

    def _stream_read(self, path: Path, relative: str, start: int, end: int,
                     encoding: str = "utf-8",
                     budget: int = READ_CHUNK_CHARS) -> dict:
        """Read a large file line by line, never loading it into memory."""
        budget = max(200, min(MAX_READ_CHUNK_CHARS, int(budget or READ_CHUNK_CHARS)))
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
                    if not selected and len(line) > budget:
                        selected.append(line[:budget])
                        midline = True
                        has_more = True
                        included_end = number
                        break
                    if selected and used + len(line) > budget:
                        has_more = True
                        break
                    selected.append(line)
                    used += len(line)
                    included_end = number
                    if used >= budget:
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

    @staticmethod
    def _ranges_result(relative: str, chunks: list[dict], size: int,
                       digest: str | None, total_lines: int | None,
                       truncated: bool) -> dict:
        parts = []
        multi = len(chunks) > 1
        for chunk in chunks:
            body = chunk["content"]
            if multi:
                body = (f"--- {relative} lines {chunk['start_line']}-{chunk['end_line']} ---\n"
                        + body)
            parts.append(body)
        first = chunks[0] if chunks else {"start_line": 1, "end_line": 0}
        last = chunks[-1] if chunks else first
        result = {
            "path": relative, "content": "".join(parts),
            "start_line": first["start_line"], "end_line": last["end_line"],
            "total_lines": total_lines,
            "ranges": [{"start_line": item["start_line"], "end_line": item["end_line"]}
                       for item in chunks],
            "truncated": truncated, "bytes": size, "sha256": digest,
        }
        if any(item.get("midline") for item in chunks):
            result["content_cut_midline"] = True
            result["hint"] = ("A requested line is longer than the read budget; use "
                              "file.search to inspect the rest of that line.")
        elif truncated:
            result["hint"] = ("Some ranges reached the end of the file or the read budget; "
                              "request a narrower range or pass a larger max_chars.")
        return result

    def _stream_read_ranges(self, path: Path, relative: str, spans, encoding: str,
                            budget: int, size: int) -> dict:
        """Read several line spans from a large file in one pass."""
        codec = "utf-16" if encoding in {"utf-16-le", "utf-16-be"} else encoding
        max_end = max(end for _start, end in spans)
        collected: dict[int, list[str]] = {index: [] for index in range(len(spans))}
        used = 0
        truncated = False
        try:
            with path.open("r", encoding=codec, errors="replace", newline="") as handle:
                for number, line in enumerate(handle, 1):
                    if number > max_end:
                        break
                    for index, (start, end) in enumerate(spans):
                        if not (start <= number <= end):
                            continue
                        if used + len(line) > budget:
                            truncated = True
                            break
                        collected[index].append(line)
                        used += len(line)
                    if truncated:
                        break
        except OSError as error:
            raise ToolError(f"Cannot read {relative}: {error}") from error
        chunks = []
        for index, (start, end) in enumerate(spans):
            lines_out = collected[index]
            if lines_out and lines_out[0].startswith("\ufeff"):
                lines_out[0] = lines_out[0][1:]
            if not lines_out:
                chunks.append({"start_line": start, "end_line": start,
                               "content": "", "clipped": True})
                continue
            actual_end = start + len(lines_out) - 1
            chunks.append({"start_line": start, "end_line": actual_end,
                           "content": "".join(lines_out),
                           "clipped": actual_end < end})
        return self._ranges_result(
            relative, chunks, size, None, None,
            truncated or any(chunk.get("clipped") for chunk in chunks))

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
        budget = _read_budget(params.get("max_chars"))
        try:
            start = max(1, int(params.get("start_line") or 1))
        except (TypeError, ValueError, OverflowError):
            start = 1
        try:
            end = int(params.get("end_line") or start + READ_CHUNK_LINES - 1)
        except (TypeError, ValueError, OverflowError):
            end = start + READ_CHUNK_LINES - 1
        symbol = str(params.get("symbol") or "").strip()
        ranges = _read_spans(params.get("ranges"))
        if symbol and ranges:
            raise ToolError("file.read accepts ranges or symbol, not both")
        if symbol:
            outlined = coding.outline_file(path)
            if not outlined.get("ok"):
                raise ToolError(outlined.get("error") or f"Cannot outline {relative}")
            symbols = [item for item in outlined.get("symbols") or []
                       if isinstance(item, dict)]
            wanted = symbol.lower()
            exact = [item for item in symbols
                     if str(item.get("name") or "").lower() == wanted]
            loose = [item for item in symbols
                     if wanted in str(item.get("name") or "").lower()]
            match = (exact or loose or [None])[0]
            if match is None:
                names = ", ".join(str(item.get("name")) for item in symbols[:12]) or "none"
                raise ToolError(
                    f"No symbol matching {symbol!r} in {relative}; available symbols: {names}")
            start = max(1, int(match.get("line") or 1))
            end = max(start, int(match.get("end_line") or (start + READ_CHUNK_LINES - 1)))
        end = max(start, end)
        file_encoding = "utf-8"
        if bom_encoding == "utf-8-sig":
            file_encoding = "utf-8-sig"
        elif bom_encoding.startswith("utf-16"):
            file_encoding = "utf-16"
        if size > MAX_READ_STREAM_BYTES:
            if ranges:
                return self._stream_read_ranges(path, relative, ranges, file_encoding,
                                                budget, size)
            return self._stream_read(path, relative, start, end, encoding=file_encoding,
                                     budget=budget)
        codec = (("utf-16" if bom_encoding.startswith("utf-16") else bom_encoding)
                 if bom_encoding else "utf-8")
        decoded, _ = read_text_cached(
            path, MAX_READ_STREAM_BYTES, encoding=codec, errors="replace",
            accept=lambda value: (b"\x00" not in value[:4096]
                                  or bool(coding.text_encoding(value[:4]))))
        if decoded is None:
            if ranges:
                return self._stream_read_ranges(path, relative, ranges, file_encoding,
                                                budget, size)
            return self._stream_read(path, relative, start, end, encoding=file_encoding,
                                     budget=budget)
        total = decoded.total_lines
        digest = decoded.sha256
        if total == 0:
            return {"path": relative, "content": "", "start_line": 1,
                    "end_line": 0, "total_lines": 0, "truncated": False,
                    "bytes": size, "sha256": digest}
        if ranges:
            chunks = []
            remaining = budget
            truncated = False
            for index, (span_start, span_end) in enumerate(ranges):
                if span_start > total:
                    chunks.append({"start_line": span_start, "end_line": total,
                                   "content": "", "clipped": True})
                    truncated = True
                    continue
                s = max(1, min(span_start, total))
                e = max(s, min(total, span_end))
                lines_out: list[str] = []
                used = 0
                midline = False
                for line_no in range(s - 1, e):
                    line = decoded.line(line_no + 1)
                    if not lines_out and len(line) > remaining:
                        lines_out.append(line[:remaining])
                        midline = True
                        break
                    if lines_out and used + len(line) > remaining:
                        break
                    lines_out.append(line)
                    used += len(line)
                    if used >= remaining:
                        break
                body = "".join(lines_out)
                remaining = max(0, remaining - len(body))
                actual_end = s + len(lines_out) - 1 if lines_out else s
                if midline:
                    actual_end = s
                clipped = actual_end < e
                if clipped or midline:
                    truncated = True
                chunks.append({"start_line": s, "end_line": actual_end,
                               "content": body, "midline": midline,
                               "clipped": clipped})
                if remaining <= 0:
                    if index < len(ranges) - 1:
                        truncated = True
                    break
            return self._ranges_result(relative, chunks, size, digest, total, truncated)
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
            if not selected and len(line) > budget:
                # One generated line can exceed the whole read budget.  Return its
                # prefix and say so, instead of pretending the rest was delivered.
                selected.append(line[:budget])
                midline = True
                break
            if selected and used + len(line) > budget:
                break
            selected.append(line)
            used += len(line)
            if used >= budget:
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
        vision = vision_configuration()
        if vision["configured"]:
            hint = ("Ask vision.analyze about it; a vision endpoint is configured"
                    + (f" ({vision['model']})" if vision.get("model") else "") + ".")
        else:
            hint = ("No vision endpoint is configured (set MARIANA_VISION_ENDPOINT and "
                    "MARIANA_VISION_MODEL or configure the ability); use this local "
                    "analysis or attach the image to the conversation.")
        result.setdefault("hint", hint)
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
        entries: list[dict] = []
        files: list[dict] = []
        truncated = False
        if directory.is_file():
            candidates = [(directory, False)]
        elif pattern in {"*", "."} and not recursive:
            try:
                with os.scandir(directory) as scan:
                    raw = sorted(scan, key=lambda entry: entry.name)
            except OSError:
                raw = []
            candidates = [(Path(entry.path), True) for entry in raw]
        else:
            paths = sorted(directory.rglob(pattern)) if recursive \
                else sorted(directory.glob(pattern))
            candidates = [(child, False) for child in paths]
        deny = self.deny
        for child, scanned in candidates:
            if len(entries) >= limit:
                truncated = True
                break
            if child.name == ".mariana-ide.json" or child.is_symlink():
                continue
            if scanned:
                try:
                    info = child.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISLNK(info.st_mode):
                    continue
                is_dir = stat.S_ISDIR(info.st_mode)
                is_file = stat.S_ISREG(info.st_mode)
                if deny and self._denied(child):
                    continue
            else:
                try:
                    resolved = child.resolve()
                    resolved.relative_to(self.files)
                except (OSError, ValueError):
                    continue
                if self._denied(resolved):
                    continue
                try:
                    info = resolved.stat()
                except OSError:
                    continue
                is_dir = resolved.is_dir()
                is_file = resolved.is_file()
            item = {"name": child.name, "path": self._relative(child)}
            if is_dir:
                item.update({"type": "dir"})
                entries.append(item)
            elif is_file:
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

    def _excluded_git_path(self, relative) -> bool:
        """Whether a Git-reported path is ignored or denied by workspace policy."""
        value = str(relative or "").replace("\\", "/").strip()
        if not value:
            return False
        if any(part in IGNORED_DIRS for part in value.split("/")):
            return True
        if not self.deny:
            return False
        try:
            return self._denied(self.files / value)
        except (OSError, ValueError):
            return True

    def _filter_git_diff(self, output: str) -> str:
        """Drop diff blocks whose file is hidden by ignores or a deny rule."""
        if not output:
            return output
        kept: list[str] = []
        block: list[str] = []
        hidden = False

        def flush() -> None:
            nonlocal block, hidden
            if block and not hidden:
                kept.extend(block)
            block = []
            hidden = False

        for line in output.splitlines(keepends=True):
            if line.startswith("diff --git "):
                flush()
                block = [line]
                match = re.match(r"diff --git a/(.*?) b/(.*?)\s*$", line)
                if match:
                    hidden = any(self._excluded_git_path(path)
                                 for path in match.groups())
                continue
            block.append(line)
        flush()
        return "".join(kept)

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
                relative_path = path.replace("\\", "/")
                if self._excluded_git_path(relative_path):
                    continue
                try:
                    line_number = int(number)
                except ValueError:
                    continue
                if len(matches) >= limit:
                    truncated = True
                    break
                matches.append({"path": relative_path, "line": line_number,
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
        regex_error = ""
        if use_regex:
            try:
                pattern = re.compile(query, flags)
            except re.error as failure:
                # Models frequently send a literal snippet such as "strlen(".
                # Falling back to a literal search is more useful than failing,
                # but the result must say why so an intended pattern is not
                # mistaken for zero matches.
                regex_fallback = True
                regex_error = str(failure)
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
        try:
            context = max(0, min(5, int(params.get("context") or 0)))
        except (TypeError, ValueError, OverflowError):
            context = 0
        files_only = _truthy(params.get("files_only"), False)
        self._check_cancelled()
        fast = (self._git_grep(query, use_regex, case_sensitive, include, limit)
                if context == 0 and (not use_regex or _git_regex_compatible(query))
                else None)
        if fast is not None:
            if regex_fallback:
                fast.update({"regex_fallback": True, "regex_error": regex_error,
                             "hint": ("The query was not a valid regular expression "
                                      f"({regex_error}); it was searched as literal text. "
                                      "Fix the pattern (escape a literal parenthesis as "
                                      "App\\( ) or pass regex=false to search literally.")})
            return self._search_summary(fast, files_only)
        matches, scanned, truncated = [], 0, False
        visited = 0
        includes = [item.strip() for item in include.split(",") if item.strip()]
        # A literal needle with no line-ending character cannot span lines, so
        # one C-level search of the decoded text yields the same line numbers
        # as scanning every line in Python.
        fast_literal = (not use_regex
                        and not any(char in needle for char in _LINE_ENDINGS))
        raw_skip = fast_literal and needle.isascii()
        needle_bytes = needle.encode("ascii") if raw_skip else b""
        for path, relative in self._walk_entries():
            visited += 1
            if visited > MAX_SEARCH_FILES:
                truncated = True
                break
            if visited % 250 == 0:
                self._check_cancelled()
            if includes and not any(Path(relative).match(item) for item in includes):
                continue
            counted = False
            if raw_skip:
                # ASCII files dominate source trees.  Searching their bytes
                # first skips the UTF-8 decode, SHA-256 and line table for
                # every file with no match, which is most of a tree.
                raw, _ = read_cached(
                    path, MAX_SEARCH_FILE_BYTES, accept=_accept_text_bytes)
                if raw is None:
                    continue
                if raw.isascii():
                    counted = True
                    scanned += 1
                    haystack = raw if case_sensitive else raw.lower()
                    if needle_bytes not in haystack:
                        continue
            decoded, _ = read_text_cached(
                path, MAX_SEARCH_FILE_BYTES, accept=_accept_text_bytes)
            if decoded is None:
                continue
            if not counted:
                scanned += 1
            numbers = None
            if fast_literal:
                numbers = _literal_match_lines(
                    decoded, needle, case_sensitive, limit - len(matches))
            if numbers is None:
                numbers = (number for number, raw_line in enumerate(decoded.lines, 1)
                           if match_line(raw_line.rstrip(_LINE_ENDINGS)))
            for number in numbers:
                line = decoded.lines[number - 1].rstrip(_LINE_ENDINGS)
                match = {
                    "path": relative,
                    "line": number,
                    "text": line.strip()[:300],
                }
                if context:
                    start = max(1, number - context)
                    end = min(decoded.total_lines, number + context)
                    match["before"] = [
                        {"line": index,
                         "text": decoded.line(index).rstrip(_LINE_ENDINGS).strip()[:300]}
                        for index in range(start, number)]
                    match["after"] = [
                        {"line": index,
                         "text": decoded.line(index).rstrip(_LINE_ENDINGS).strip()[:300]}
                        for index in range(number + 1, end + 1)]
                matches.append(match)
                if len(matches) >= limit:
                    truncated = True
                    break
            if truncated:
                break
        result = {"query": query, "matches": matches, "files_scanned": scanned,
                  "truncated": truncated, "engine": "python"}
        if context:
            result["context"] = context
        if regex_fallback:
            result.update({"regex_fallback": True, "regex_error": regex_error,
                           "hint": ("The query was not a valid regular expression "
                                    f"({regex_error}); it was searched as literal text. "
                                    "Fix the pattern (escape a literal parenthesis as "
                                    "App\\( ) or pass regex=false to search literally.")})
        return self._search_summary(result, files_only)

    @staticmethod
    def _search_summary(result: dict, files_only: bool) -> dict:
        """Add a unique-file summary when file.search ran in files_only mode."""
        if not files_only:
            return result
        counts: OrderedDict[str, int] = OrderedDict()
        for match in result.get("matches") or []:
            path = match.get("path")
            if not path:
                continue
            counts[path] = counts.get(path, 0) + 1
        result["files"] = [{"path": path, "matches": count}
                           for path, count in counts.items()]
        result["file_count"] = len(result["files"])
        result["files_only"] = True
        result.setdefault("hint", "Use file.read on a listed path for full context.")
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
        try:
            root_relative = root.relative_to(self.files).as_posix()
        except ValueError:
            root_relative = ""
        if root_relative == ".":
            root_relative = ""
        deny = self.deny
        stack = [(root_relative, root, 0)]
        while stack and not truncated:
            relative_folder, base_path, folder_depth = stack.pop()
            try:
                with os.scandir(base_path) as scan:
                    raw_entries = list(scan)
            except OSError:
                continue
            directories = []
            regular = []
            for entry in raw_entries:
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_dir:
                    if entry.name in IGNORED_DIRS:
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                    except OSError:
                        continue
                    if deny and self._denied(Path(entry.path)):
                        continue
                    directories.append(entry)
                else:
                    regular.append(entry)
            directories.sort(key=lambda item: item.name)
            if folder_depth >= depth:
                directories = []
            base = f"{relative_folder}/" if relative_folder else ""
            for entry in directories:
                if len(entries) >= limit:
                    truncated = True
                    break
                entries.append({"path": f"{base}{entry.name}", "type": "dir"})
            if truncated:
                break
            for entry in sorted(regular, key=lambda item: item.name):
                if len(entries) >= limit:
                    truncated = True
                    break
                name = entry.name
                if name == ".mariana-ide.json":
                    continue
                if name.startswith(".") and name.endswith(".tmp"):
                    continue
                try:
                    if entry.is_symlink():
                        continue
                    if deny and self._denied(Path(entry.path)):
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    size = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
                entries.append({"path": f"{base}{name}", "type": "file", "bytes": size})
            if truncated:
                break
            for entry in reversed(directories):
                stack.append((f"{base}{entry.name}", entry.path, folder_depth + 1))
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

    def file_patch(self, params: dict, context: dict) -> dict:
        """Apply a unified diff or ordered exact edits atomically inside the sandbox."""
        diff_text = params.get("diff", params.get("patch"))
        edits = params.get("edits", params.get("changes"))
        if isinstance(edits, str) and edits.strip()[:1] in "[{":
            try:
                edits = json.loads(edits)
            except ValueError:
                raise ToolError(
                    "file.patch edits must be a JSON list of {old, new} objects") from None
        plan: dict[Path, dict] = {}
        expected_hash = str(params.get("expected_sha256") or "").strip()

        def read_text(path: Path, relative: str) -> tuple[str, bytes, bool]:
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ToolError(f"{relative} exceeds the 2 MB ability limit")
            raw = path.read_bytes()
            has_bom = raw.startswith(b"\xef\xbb\xbf")
            try:
                content = raw.decode("utf-8-sig" if has_bom else "utf-8")
            except UnicodeDecodeError:
                raise ToolError(
                    f"{relative} is not UTF-8 text; file.patch refuses to rewrite it "
                    "and lose bytes") from None
            return content, raw, has_bom

        if isinstance(diff_text, str) and diff_text.strip():
            sections = _parse_unified_diff(diff_text)
            if len(sections) > MAX_PATCH_FILES:
                raise ToolError(
                    f"A patch may change at most {MAX_PATCH_FILES} files; split it into "
                    "smaller patches")
            if expected_hash and len(sections) != 1:
                raise ToolError(
                    "expected_sha256 applies to a single-file patch; remove it or "
                    "patch one file at a time")
            for section in sections:
                old_name = section["old"]
                new_name = section["new"]
                if new_name == "/dev/null":
                    raise ToolError(
                        f"The diff deletes {old_name}; file.patch does not delete files. "
                        "Use file.delete for that file.")
                if not new_name:
                    raise ToolError(
                        "A diff file section has no target path; add a '+++ b/path' header")
                if old_name not in {new_name, "/dev/null"}:
                    raise ToolError(
                        f"The diff renames {old_name} to {new_name}; file.patch does not "
                        "rename files. Use file.move and regenerate the diff.")
                creating = old_name == "/dev/null"
                path = self._sandbox_path(new_name, for_write=True, create_parents=False)
                relative = self._relative(path)
                if path in plan:
                    raise ToolError(
                        f"The diff patches {relative} more than once; combine its hunks")
                if path.is_dir():
                    raise ToolError(
                        f"File path is a directory: {relative}; choose a file name")
                existed = path.is_file()
                if existed and creating:
                    raise ToolError(
                        f"file.patch will not overwrite existing file {relative} with a "
                        "new-file diff; choose another path or use a regular diff")
                if existed:
                    before, before_bytes, has_bom = read_text(path, relative)
                    self._check_expected_hash(path, expected_hash, data=before_bytes)
                elif creating:
                    self._check_expected_hash(path, expected_hash)
                    before, before_bytes, has_bom = "", b"", False
                else:
                    raise ToolError(
                        self._missing_path_message(path)
                        + " To create a new file, use --- /dev/null in the diff or file.write.")
                after, added, removed = _apply_unified_hunks(
                    before, section["hunks"], relative)
                if not existed and not after:
                    raise ToolError(f"The diff creates {relative} with no content")
                plan[path] = {
                    "relative": relative, "before": before, "before_bytes": before_bytes,
                    "after": after, "existed": existed, "created": not existed,
                    "encoding": "utf-8-sig" if has_bom else "utf-8",
                    "hunks": len(section["hunks"]), "added": added, "removed": removed,
                }
        elif edits is not None:
            path_value = str(params.get("path") or params.get("input") or "").strip()
            if not path_value:
                raise ToolError("file.patch with edits needs a path")
            if not isinstance(edits, list) or not edits:
                raise ToolError(
                    "file.patch needs a unified diff in 'diff' or a non-empty 'edits' list")
            if len(edits) > MAX_PATCH_EDITS:
                raise ToolError(
                    f"file.patch accepts at most {MAX_PATCH_EDITS} edits per call")
            path = self._sandbox_path(path_value, for_write=True, create_parents=False)
            relative = self._relative(path)
            if not path.is_file():
                raise ToolError(self._missing_path_message(path))
            before, before_bytes, has_bom = read_text(path, relative)
            self._check_expected_hash(path, expected_hash, data=before_bytes)
            after = before
            replacements = 0
            for index, edit in enumerate(edits, 1):
                if not isinstance(edit, dict):
                    raise ToolError(
                        f"Edit {index} in file.patch must be an object with old and new")
                old = edit.get("old", edit.get("find"))
                new = edit.get("new", edit.get("replace", ""))
                if not isinstance(old, str) or old == "":
                    raise ToolError(f"Edit {index} in file.patch needs non-empty 'old' text")
                if not isinstance(new, str):
                    new = json.dumps(new, indent=2, ensure_ascii=False)
                count = after.count(old)
                if count == 0:
                    message = f"Edit {index} text to replace was not found in {relative}."
                    matches = coding.closest_blocks(after, old)
                    if matches:
                        best = matches[0]
                        message += (
                            f" Closest match: lines {best['start_line']}-{best['end_line']} "
                            f"(similarity {best['score']:.2f}; whitespace may differ):\n"
                            f"{best['preview']}\nCopy the exact current text from file.read "
                            "and retry.")
                    else:
                        message += " Read the file again and use its exact current text."
                    raise ToolError(message)
                replace_all = _truthy(edit.get("replace_all"), False)
                if count > 1 and not replace_all:
                    locations = self._occurrence_lines(after, old)
                    where = ", ".join(str(line) for line in locations) or "unknown lines"
                    raise ToolError(
                        f"Edit {index} text occurs {count} times in {relative} (near lines "
                        f"{where}); include more surrounding text, or set replace_all")
                after = (after.replace(old, new) if replace_all
                         else after.replace(old, new, 1))
                replacements += count if replace_all else 1
            added, removed = _diff_line_counts(before, after)
            plan[path] = {
                "relative": relative, "before": before, "before_bytes": before_bytes,
                "after": after, "existed": True, "created": False,
                "encoding": "utf-8-sig" if has_bom else "utf-8",
                "hunks": len(edits), "added": added, "removed": removed,
                "replacements": replacements,
            }
        else:
            raise ToolError(
                "file.patch needs a unified diff in 'diff' or path plus an 'edits' list")

        files: list[dict] = []
        total_added = total_removed = total_hunks = 0
        for path, item in plan.items():
            try:
                encoded = item["after"].encode(item["encoding"])
            except UnicodeEncodeError:
                raise ToolError(
                    f"The patched result for {item['relative']} is not valid UTF-8; "
                    "remove unpaired surrogate characters") from None
            if len(encoded) > MAX_FILE_BYTES:
                raise ToolError(
                    f"The patched result for {item['relative']} exceeds the 2 MB "
                    "ability limit")
            item["encoded"] = encoded
            item["changed"] = encoded != item["before_bytes"]
            item["bytes"] = len(encoded)
            item["sha256"] = hashlib.sha256(encoded).hexdigest()
            total_added += item["added"]
            total_removed += item["removed"]
            total_hunks += item["hunks"]
            entry = {
                "path": item["relative"], "hunks": item["hunks"],
                "added": item["added"], "removed": item["removed"],
                "changed": item["changed"], "created": item["created"],
                "bytes": item["bytes"], "sha256": item["sha256"],
            }
            if "replacements" in item:
                entry["replacements"] = item["replacements"]
            files.append(entry)
        changed_paths = [entry["path"] for entry in files
                         if entry["changed"] or entry["created"]]
        result = {
            "files": files, "file_count": len(files), "hunks": total_hunks,
            "added": total_added, "removed": total_removed,
            "changed": bool(changed_paths), "changed_files": changed_paths,
        }
        if len(files) == 1:
            result["path"] = files[0]["path"]
            result["sha256"] = files[0]["sha256"]
        if self.dry_run:
            return {"dry_run": True, **result}
        written: list[tuple[Path, bool, bytes]] = []
        try:
            for path, item in plan.items():
                if not item["changed"] and not item["created"]:
                    continue
                _write_bytes_atomic(path, item["encoded"])
                written.append((path, item["existed"], item["before_bytes"]))
        except OSError as error:
            for path, existed, before_bytes in reversed(written):
                try:
                    if existed:
                        _write_bytes_atomic(path, before_bytes)
                    else:
                        path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise ToolError(f"Cannot write the patch: {error}") from error
        if changed_paths:
            result["written"] = True
        return result

    def _source_symlink_check(self, value: str) -> Path:
        """Resolve a source path and refuse a symlink in its lexical spelling."""
        raw = self._clean_path(value)
        if not raw:
            raise ToolError("A source path is required")
        lexical = Path(raw).expanduser()
        if not lexical.is_absolute():
            lexical = self.files / lexical
        try:
            relative = lexical.relative_to(self.files)
        except ValueError:
            relative = None
        if relative is not None:
            current = self.files
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    raise ToolError(
                        f"Cannot use the symlink {self._relative(current)!r} as a move or "
                        "copy source; use the real path")
        return self._sandbox_path(value)

    def file_move(self, params: dict, context: dict) -> dict:
        """Move or rename one file or folder inside the sandbox."""
        source_value = str(params.get("from") or "").strip()
        target_value = str(params.get("to") or "").strip()
        if not source_value or not target_value:
            raise ToolError("file.move needs from and to paths")
        source = self._source_symlink_check(source_value)
        target = self._sandbox_path(target_value, for_write=True, create_parents=False)
        source_relative = self._relative(source)
        target_relative = self._relative(target)
        if source == self.files:
            raise ToolError("The workspace root cannot be moved")
        if not source.exists():
            raise ToolError(self._missing_path_message(source))
        if source == target:
            raise ToolError("Source and destination are the same path")
        kind = "dir" if source.is_dir() else "file"
        if kind == "dir":
            inside = True
            try:
                target.relative_to(source)
            except ValueError:
                inside = False
            if inside:
                raise ToolError("Cannot move a folder into itself or its descendant")
        overwrite = _truthy(params.get("overwrite"), False)
        existed = target.exists()
        if existed:
            if not overwrite:
                raise ToolError(
                    f"Destination already exists: {target_relative}; choose another path "
                    "or set overwrite")
            if kind == "dir" or target.is_dir():
                raise ToolError(
                    "file.move will not replace an existing folder; choose a new destination")
        moved_files: list[str] = []
        removed_files: list[str] = [source_relative]
        files_truncated = False
        if kind == "dir":
            removed_files = []
            for folder, names, filenames in os.walk(source, followlinks=False):
                base = Path(folder)
                names[:] = [name for name in names if not (base / name).is_symlink()]
                for name in sorted(filenames):
                    child = base / name
                    if child.is_symlink():
                        continue
                    suffix = child.relative_to(source).as_posix()
                    moved_files.append(self._relative(target / suffix))
                    removed_files.append(self._relative(child))
                    if len(moved_files) >= 500:
                        files_truncated = True
                        break
                if files_truncated:
                    break
        if self.dry_run:
            return {"dry_run": True, "from": source_relative, "to": target_relative,
                    "moved": True, "kind": kind}
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if kind == "file" and existed:
                os.replace(source, target)
            else:
                shutil.move(str(source), str(target))
        except OSError as error:
            raise ToolError(
                f"Cannot move {source_relative} to {target_relative}: {error}") from error
        HOT_CACHE.invalidate(str(source))
        HOT_CACHE.invalidate(str(source) + os.sep)
        HOT_CACHE.invalidate(str(target))
        result = {
            "from": source_relative, "to": target_relative, "moved": True,
            "kind": kind, "overwritten": existed, "changed": True,
            "written": True,
            "changed_files": moved_files[:500] if kind == "dir" else [target_relative],
            "removed_files": removed_files[:500],
        }
        if kind == "dir":
            result["files"] = len(moved_files)
            if files_truncated:
                result["files_truncated"] = True
        return result

    def file_copy(self, params: dict, context: dict) -> dict:
        """Copy one file or folder inside the sandbox with bounded recursion."""
        source_value = str(params.get("from") or "").strip()
        target_value = str(params.get("to") or "").strip()
        if not source_value or not target_value:
            raise ToolError("file.copy needs from and to paths")
        source = self._source_symlink_check(source_value)
        target = self._sandbox_path(target_value, for_write=True, create_parents=False)
        source_relative = self._relative(source)
        target_relative = self._relative(target)
        if source == self.files:
            raise ToolError("The workspace root cannot be copied as a folder; copy its subfolders")
        if not source.exists():
            raise ToolError(self._missing_path_message(source))
        if source == target:
            raise ToolError("Source and destination are the same path")
        overwrite = _truthy(params.get("overwrite"), False)
        if source.is_dir():
            inside = True
            try:
                target.relative_to(source)
            except ValueError:
                inside = False
            if inside:
                raise ToolError("Cannot copy a folder into itself or its descendant")
            if target.exists():
                raise ToolError(
                    f"Destination folder already exists: {target_relative}; choose a new path")
            plan: list[tuple[Path, Path, int]] = []
            directories: list[tuple[Path, Path]] = []
            skipped = 0
            total_bytes = 0
            for folder, names, filenames in os.walk(source, followlinks=False):
                base = Path(folder)
                if self._denied(base):
                    names[:] = []
                    continue
                kept_dirs = []
                for name in sorted(names):
                    child = base / name
                    if child.is_symlink() or self._denied(child):
                        skipped += 1
                        continue
                    kept_dirs.append(name)
                    directories.append((child, target / child.relative_to(source)))
                names[:] = kept_dirs
                for name in sorted(filenames):
                    child = base / name
                    if child.is_symlink() or self._denied(child):
                        skipped += 1
                        continue
                    try:
                        size = child.stat().st_size
                    except OSError:
                        continue
                    if len(plan) >= MAX_COPY_FILES:
                        raise ToolError(
                            f"Copy exceeds {MAX_COPY_FILES} files; copy a smaller folder "
                            "or split the task")
                    total_bytes += size
                    if total_bytes > MAX_COPY_BYTES:
                        raise ToolError(
                            "Copy exceeds the 100 MB limit; copy a smaller folder")
                    plan.append((child, target / child.relative_to(source), size))
            copied_paths = [self._relative(destination)
                            for _src, destination, _size in plan]
            if self.dry_run:
                return {"dry_run": True, "from": source_relative, "to": target_relative,
                        "copied": True, "kind": "dir", "files": len(plan),
                        "bytes": total_bytes, "skipped_symlinks": skipped}
            try:
                target.mkdir(parents=True, exist_ok=True)
                for _src, destination in directories:
                    destination.mkdir(parents=True, exist_ok=True)
                for src, destination, _size in plan:
                    _copy_file_atomic(src, destination)
            except OSError as error:
                raise ToolError(
                    f"Cannot copy {source_relative} to {target_relative}: {error}") from error
            result = {"from": source_relative, "to": target_relative, "copied": True,
                      "kind": "dir", "files": len(plan), "bytes": total_bytes,
                      "skipped_symlinks": skipped, "changed": True, "written": True,
                      "changed_files": copied_paths[:500]}
            if len(copied_paths) > 500:
                result["files_truncated"] = True
            return result
        existed = target.exists()
        if existed and not overwrite:
            raise ToolError(
                f"Destination already exists: {target_relative}; choose another path or "
                "set overwrite")
        if target.is_dir():
            raise ToolError(
                f"Destination is a folder: {target_relative}; choose a file path")
        try:
            size = source.stat().st_size
        except OSError as error:
            raise ToolError(f"Cannot read {source_relative}: {error}") from error
        if size > MAX_COPY_BYTES:
            raise ToolError("Copy exceeds the 100 MB limit; copy a smaller file")
        if self.dry_run:
            return {"dry_run": True, "from": source_relative, "to": target_relative,
                    "copied": True, "kind": "file", "files": 1, "bytes": size}
        try:
            _copy_file_atomic(source, target)
        except OSError as error:
            raise ToolError(
                f"Cannot copy {source_relative} to {target_relative}: {error}") from error
        return {"from": source_relative, "to": target_relative, "copied": True,
                "kind": "file", "files": 1, "bytes": size, "overwritten": existed,
                "changed": True, "written": True,
                "changed_files": [target_relative], "sha256": _sha256_file(target)}

    def _diff_side(self, value, inline, label: str) -> tuple[str, str]:
        """Read one side of a text.diff comparison from a file or inline text."""
        if inline is not None:
            if not isinstance(inline, str):
                inline = json.dumps(inline, ensure_ascii=False)
            if len(inline.encode("utf-8")) > MAX_FILE_BYTES:
                raise ToolError(f"{label} exceeds the 2 MB limit")
            return inline, label
        path_value = str(value or "").strip()
        if not path_value:
            raise ToolError(
                "text.diff needs left and right file paths, or left_text and right_text")
        path = self._sandbox_path(path_value)
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ToolError(f"{self._relative(path)} exceeds the 2 MB ability limit")
        raw = path.read_bytes()
        text = _decode_text_bytes(raw)
        if text is None:
            raise ToolError(
                f"{self._relative(path)} appears to be binary or is not UTF-8/UTF-16 "
                "text; text.diff compares text files")
        return text, self._relative(path)

    def text_diff(self, params: dict, context: dict) -> dict:
        """Compare two sandbox files or two text strings as a bounded unified diff."""
        using_inline = "left_text" in params or "right_text" in params
        if using_inline:
            left_text, left_label = self._diff_side(
                params.get("left"), params.get("left_text"), "text A")
            right_text, right_label = self._diff_side(
                params.get("right"), params.get("right_text"), "text B")
            mode = "text"
        else:
            left_text, left_label = self._diff_side(params.get("left"), None, "left")
            right_text, right_label = self._diff_side(params.get("right"), None, "right")
            mode = "files"
        ignore_whitespace = _truthy(params.get("ignore_whitespace"), False)
        try:
            context_lines = max(0, min(10, int(params.get("context") or 3)))
        except (TypeError, ValueError, OverflowError):
            context_lines = 3
        try:
            max_chars = max(500, min(MAX_DIFF_CHARS, int(params.get("max_chars") or 20_000)))
        except (TypeError, ValueError, OverflowError):
            max_chars = 20_000

        def lines_for(text: str) -> tuple[list[str], list[str]]:
            raw = text.splitlines(keepends=True)
            if not ignore_whitespace:
                return raw, [line.rstrip("\r\n") for line in raw]
            normalized = [" ".join(line.split()) for line in text.splitlines()]
            return [line + "\n" for line in normalized], normalized

        left_lines, left_plain = lines_for(left_text)
        right_lines, right_plain = lines_for(right_text)
        identical = left_plain == right_plain
        matcher = difflib.SequenceMatcher(None, left_plain, right_plain)
        added = 0
        removed = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in {"replace", "delete"}:
                removed += i2 - i1
            if tag in {"replace", "insert"}:
                added += j2 - j1
        if not left_plain and not right_plain:
            similarity = 1.0
        elif not left_plain or not right_plain:
            similarity = 0.0
        else:
            similarity = round(matcher.ratio(), 4)
        full_diff = "".join(difflib.unified_diff(
            left_lines, right_lines, fromfile=f"a/{left_label}",
            tofile=f"b/{right_label}", n=context_lines,
        ))
        hunks = sum(1 for line in full_diff.splitlines() if line.startswith("@@ "))
        truncated = len(full_diff) > max_chars
        diff_text = full_diff[:max_chars] + ("…" if truncated else "")
        return {
            "mode": mode, "left": left_label, "right": right_label,
            "identical": identical, "changed": not identical,
            "similarity": similarity, "added_lines": added, "removed_lines": removed,
            "hunks": hunks, "context": context_lines,
            "ignore_whitespace": ignore_whitespace, "diff": diff_text,
            "truncated": truncated,
            "left_bytes": len(left_text.encode("utf-8")),
            "right_bytes": len(right_text.encode("utf-8")),
        }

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
                files = [(str(candidate), self._relative(candidate))]
            else:
                try:
                    prefix = candidate.relative_to(self.files).as_posix()
                except ValueError:
                    prefix = ""
                prefix = "" if prefix in {"", "."} else prefix.rstrip("/") + "/"
                files = [(path, relative) for path, relative in self._walk_entries()
                         if not prefix or relative.startswith(prefix)]
        else:
            files = list(self._walk_entries())
        issues, checked, skipped, unsupported = [], 0, 0, 0
        unsupported_suffixes: set[str] = set()
        truncated = len(files) > MAX_DIAGNOSTIC_FILES
        for path, relative in files[:MAX_DIAGNOSTIC_FILES]:
            if len(issues) >= MAX_DIAGNOSTIC_ISSUES:
                truncated = True
                break
            suffix = os.path.splitext(relative)[1].lower()
            if suffix not in DIAGNOSTIC_SUFFIXES:
                unsupported += 1
                unsupported_suffixes.add(suffix or "(no extension)")
                continue
            decoded, _ = read_text_cached(
                path, MAX_SEARCH_FILE_BYTES, accept=_accept_text_bytes)
            if decoded is None:
                skipped += 1
                continue
            checked += 1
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
            offset = max(0, min(1_000_000, int(params.get("offset") or 0)))
        except (TypeError, ValueError, OverflowError):
            offset = 0
        selected = params.get("columns")
        if isinstance(selected, str):
            selected = [item.strip() for item in selected.split(",") if item.strip()]
        if selected is not None and not isinstance(selected, list):
            raise ToolError("csv.read columns must be a list of column names")
        selected_columns = [str(item) for item in selected] if selected is not None else None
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
        skipped = 0
        try:
            for row in source_rows():
                if skipped < offset:
                    skipped += 1
                    continue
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
        missing_columns: list[str] = []
        result_columns = columns
        if selected_columns is not None:
            available = set(columns)
            missing_columns = [name for name in selected_columns if name not in available]
            rows = [{name: record.get(name, "") for name in selected_columns}
                    for record in rows]
            result_columns = selected_columns
        result = {"path": str(path.relative_to(self.files)), "delimiter": delimiter,
                  "header": header, "columns": result_columns, "rows": rows,
                  "row_count": len(rows), "truncated": truncated}
        if offset:
            result["offset"] = offset
        if selected_columns is not None:
            result["available_columns"] = columns
            if missing_columns:
                result["missing_columns"] = missing_columns
        return result

    def csv_write(self, params: dict, context: dict) -> dict:
        """Write or append CSV/TSV rows inside the sandbox atomically."""
        path_value = str(params.get("path") or params.get("input") or "").strip()
        if not path_value:
            raise ToolError("csv.write needs a destination path")
        rows = params.get("rows", params.get("records", params.get("data")))
        if isinstance(rows, str):
            stripped = rows.strip()
            if stripped[:1] != "[":
                raise ToolError(
                    "csv.write rows must be a JSON list of objects or lists")
            try:
                rows = json.loads(stripped)
            except ValueError:
                raise ToolError(
                    "csv.write rows must be a JSON list of objects or lists") from None
        if not isinstance(rows, list):
            raise ToolError("csv.write needs rows: a JSON list of objects or lists")
        if len(rows) > MAX_CSV_WRITE_ROWS:
            raise ToolError(
                f"csv.write accepts at most {MAX_CSV_WRITE_ROWS} rows per call")
        path = self._sandbox_path(path_value, for_write=True, create_parents=False)
        relative = self._relative(path)
        if path.is_dir():
            raise ToolError(f"File path is a directory: {relative}; choose a file name")
        delimiter = str(params.get("delimiter") or "")
        if not delimiter:
            delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
        if len(delimiter) != 1:
            raise ToolError("delimiter must be exactly one character")
        header = _truthy(params.get("header"), True)
        append = _truthy(params.get("append"), False)
        requested = params.get("columns")
        if isinstance(requested, str):
            requested = [item.strip() for item in requested.split(",") if item.strip()]
        if requested is not None and not isinstance(requested, list):
            raise ToolError("csv.write columns must be a list of column names")
        requested_columns = [str(item) for item in requested] if requested is not None else None
        if requested_columns is not None and not requested_columns:
            raise ToolError("csv.write columns must name at least one column")
        if rows and any(isinstance(row, dict) for row in rows) and any(
                not isinstance(row, dict) for row in rows):
            raise ToolError("csv.write rows must all be objects or all be lists")
        for index, row in enumerate(rows, 1):
            if not isinstance(row, (dict, list, tuple)):
                raise ToolError(
                    f"Row {index} in csv.write must be an object or a list of values")
        self._check_expected_hash(path, params.get("expected_sha256"))
        existing_rows: list[list[str]] = []
        existing_header: list[str] = []
        if append and path.is_file():
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ToolError(f"{relative} exceeds the 2 MB ability limit")
            raw = path.read_bytes()
            try:
                existing_text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                raise ToolError(
                    f"{relative} is not UTF-8 text; csv.write cannot append to it") from None
            try:
                existing_rows = [list(row) for row in csv.reader(
                    io.StringIO(existing_text), delimiter=delimiter)]
            except csv.Error as error:
                raise ToolError(f"Existing CSV error in {relative}: {error}") from error
            if header and existing_rows:
                existing_header = [str(item) for item in existing_rows[0]]
        if requested_columns is not None:
            columns = requested_columns
        elif append and existing_header:
            columns = existing_header
        elif any(isinstance(row, dict) for row in rows):
            columns = []
            for row in rows:
                for key in row:
                    name = str(key)
                    if name not in columns:
                        columns.append(name)
        elif rows:
            width = max(len(row) for row in rows)
            columns = (["value"] if width == 1
                       else [f"column_{index}" for index in range(1, width + 1)])
        else:
            columns = []
        if append and existing_header and columns != existing_header:
            raise ToolError(
                f"Appending with columns {columns} would not match the existing columns "
                f"{existing_header} in {relative}; set columns to match")

        def cell(value) -> str:
            if value is None:
                return ""
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, (dict, list)):
                return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            return str(value)

        def row_values(row) -> list[str]:
            if isinstance(row, dict):
                return [cell(row.get(column, "")) for column in columns]
            values = list(row)
            if len(values) > len(columns):
                if not columns:
                    return [cell(value) for value in values]
                raise ToolError(
                    f"A CSV row has {len(values)} values but only {len(columns)} columns "
                    "were defined")
            return [cell(value) for value in values] + [""] * (len(columns) - len(values))

        new_rows = [row_values(row) for row in rows]
        if append and existing_rows:
            output_rows = existing_rows + new_rows
        else:
            output_rows = ([columns] if header and columns else []) + new_rows
        buffer = io.StringIO(newline="")
        try:
            writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
            writer.writerows(output_rows)
        except csv.Error as error:
            raise ToolError(f"CSV error: {error}") from error
        encoded = buffer.getvalue().encode("utf-8")
        if len(encoded) > MAX_FILE_BYTES:
            raise ToolError("The CSV result exceeds the 2 MB ability limit")
        result = {
            "path": relative, "rows_written": len(new_rows), "columns": columns,
            "delimiter": delimiter, "header": header, "append": append,
            "bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest(),
            "changed": bool(new_rows) or not append,
        }
        if self.dry_run:
            return {"dry_run": True, **result}
        try:
            _write_bytes_atomic(path, encoded)
        except OSError as error:
            raise ToolError(f"Cannot write {relative}: {error}") from error
        result["written"] = True
        result["changed_files"] = [relative]
        return result

    @staticmethod
    def _decode_json_lines(text: str, source: str) -> list:
        records = []
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except ValueError as error:
                raise ToolError(
                    f"Invalid JSON on line {number} of {source}: {error}") from None
        return records

    def _json_input(self, params: dict, label: str) -> tuple[object, str, str]:
        """Decode JSON or JSON Lines from inline data or a sandbox file."""
        fmt = str(params.get("format") or "auto").strip().lower()
        if fmt not in {"auto", "json", "jsonl", "ndjson", "lines"}:
            raise ToolError("format must be auto, json or jsonl")
        lines_mode = fmt in {"jsonl", "ndjson", "lines"}
        if "data" in params:
            data = params.get("data")
            if isinstance(data, str):
                text = data.strip()
                if not text:
                    raise ToolError(f"{label} data is empty")
                if lines_mode:
                    return self._decode_json_lines(text, "inline data"), "inline data", "jsonl"
                try:
                    return json.loads(text), "inline data", "json"
                except ValueError as error:
                    if fmt == "auto" and "\n" in text:
                        try:
                            return (self._decode_json_lines(text, "inline data"),
                                    "inline data", "jsonl")
                        except ToolError:
                            pass
                    raise ToolError(f"Invalid JSON in {label} data: {error}") from None
            return data, "inline data", "jsonl" if lines_mode else "json"
        path_value = str(params.get("path") or "").strip()
        if not path_value:
            raise ToolError(f"{label} needs a path to a JSON file or inline data")
        path = self._sandbox_path(path_value)
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        relative = self._relative(path)
        if path.stat().st_size > MAX_JSON_BYTES:
            raise ToolError(
                f"{relative} exceeds the {MAX_JSON_BYTES // (1024 * 1024)} MB JSON limit")
        raw = path.read_bytes()
        text = _decode_text_bytes(raw)
        if text is None:
            raise ToolError(
                f"{relative} appears to be binary or is not UTF-8/UTF-16 text; "
                f"{label} expects JSON text")
        if lines_mode or (fmt == "auto"
                          and path.suffix.lower() in {".jsonl", ".ndjson"}):
            return self._decode_json_lines(text, relative), relative, "jsonl"
        try:
            return json.loads(text), relative, "json"
        except ValueError as error:
            if fmt == "auto":
                try:
                    return self._decode_json_lines(text, relative), relative, "jsonl"
                except ToolError:
                    pass
            raise ToolError(f"Invalid JSON in {relative}: {error}") from None

    def json_query(self, params: dict, context: dict) -> dict:
        """Query a JSON or JSON Lines document with a bounded path expression."""
        document, source, mode = self._json_input(params, "json.query")
        expression = str(params.get("query") or "$")
        try:
            limit = max(1, min(MAX_JSON_RESULTS, int(params.get("limit") or 100)))
        except (TypeError, ValueError, OverflowError):
            limit = 100
        try:
            max_chars = max(200, min(MAX_JSON_CHARS,
                                     int(params.get("max_chars") or 20_000)))
        except (TypeError, ValueError, OverflowError):
            max_chars = 20_000
        self._check_cancelled()
        outcome = _json_query_matches(document, expression, limit)
        matches = []
        values_truncated = False
        for path, value in outcome["matches"]:
            safe = json_safe(value, max_chars)
            if (isinstance(safe, dict) and safe.get("truncated") is True
                    and set(safe) == {"truncated", "chars", "preview"}):
                values_truncated = True
            matches.append({"path": path, "value": safe})
        result = {
            "source": source, "format": mode, "query": expression,
            "count": len(matches), "matches": matches,
            "truncated": bool(outcome["truncated"]),
            "values_truncated": values_truncated,
            "first": matches[0]["value"] if matches else None,
        }
        if not matches:
            result["hint"] = (
                "No value matched; check the path, for example $.items[0].name, "
                "$..id, $[1:3] or $[?(@.status == \"open\")].")
        return result

    def json_validate(self, params: dict, context: dict) -> dict:
        """Validate JSON or JSON Lines against the bounded schema subset."""
        document, source, mode = self._json_input(params, "json.validate")
        schema = params.get("schema")
        schema_source = "inline"
        if schema is None and params.get("schema_path"):
            schema_path = self._sandbox_path(str(params.get("schema_path") or ""))
            if not schema_path.is_file():
                raise ToolError(self._missing_path_message(schema_path))
            if schema_path.stat().st_size > 256 * 1024:
                raise ToolError(
                    f"{self._relative(schema_path)} exceeds the 256 KB schema limit")
            try:
                schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as error:
                raise ToolError(
                    f"Invalid JSON schema file {self._relative(schema_path)}: {error}") from error
            schema_source = self._relative(schema_path)
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except ValueError as error:
                raise ToolError(f"Invalid JSON in schema: {error}") from None
        if not isinstance(schema, dict):
            raise ToolError(
                "json.validate needs a JSON Schema object in schema or a schema_path file")
        try:
            max_errors = max(1, min(MAX_SCHEMA_ERRORS,
                                     int(params.get("max_errors") or 50)))
        except (TypeError, ValueError, OverflowError):
            max_errors = 50
        definition_errors = schema_errors(schema)
        result = {
            "source": source, "mode": mode, "schema_source": schema_source,
            "schema_valid": not definition_errors,
            "schema_errors": definition_errors[:max_errors],
            "valid": False, "errors": [], "error_count": 0,
            "errors_truncated": False, "records": 0,
        }
        if definition_errors:
            result["hint"] = (
                "Fix the schema first: it uses a keyword outside the supported subset "
                "or a malformed rule.")
            return result
        if mode == "jsonl":
            records = document if isinstance(document, list) else []
            all_errors: list[dict] = []
            truncated = False
            for index, record in enumerate(records):
                if index % 500 == 0:
                    self._check_cancelled()
                found = validate_value(record, schema, path=f"$[{index}]")
                if not found:
                    continue
                if len(all_errors) + len(found) > max_errors:
                    all_errors.extend(found[:max_errors - len(all_errors)])
                    truncated = True
                    break
                all_errors.extend(found)
            result.update({
                "records": len(records), "errors": all_errors,
                "error_count": len(all_errors), "errors_truncated": truncated,
                "valid": not all_errors,
            })
        else:
            errors = validate_value(document, schema)
            truncated = (len(errors) > max_errors
                         or (len(errors) >= MAX_SCHEMA_ERRORS
                             and max_errors >= MAX_SCHEMA_ERRORS))
            errors = errors[:max_errors]
            result.update({
                "records": 1, "errors": errors, "error_count": len(errors),
                "errors_truncated": truncated, "valid": not errors,
            })
        if result["valid"]:
            result["hint"] = "The value matches the schema."
        elif result["errors"]:
            result["hint"] = (
                "Fix the values at the reported paths, or adjust the schema if the data "
                "is correct.")
        return result

    def code_symbols(self, params: dict, context: dict) -> dict:
        """Find symbol definitions or references across files in the sandbox."""
        query = str(params.get("query") or params.get("input") or "").strip()
        if not query:
            raise ToolError("code.symbols needs a query (a symbol name or pattern)")
        if len(query) > 200:
            raise ToolError("code.symbols query is limited to 200 characters")
        mode = str(params.get("mode") or "definitions").strip().lower()
        mode_aliases = {
            "definition": "definitions", "defs": "definitions",
            "declarations": "definitions", "reference": "references",
            "refs": "references", "usages": "references",
        }
        mode = mode_aliases.get(mode, mode)
        if mode not in {"definitions", "references"}:
            raise ToolError("code.symbols mode must be definitions or references")
        try:
            max_results = max(1, min(MAX_SYMBOL_RESULTS,
                                     int(params.get("max_results") or 100)))
        except (TypeError, ValueError, OverflowError):
            max_results = 100
        use_regex = _truthy(params.get("regex"), False)
        case_sensitive = _truthy(params.get("case_sensitive"), False)
        exact = _truthy(params.get("exact"), False)
        flags = 0 if case_sensitive else re.IGNORECASE
        compiled = None
        if use_regex:
            try:
                compiled = re.compile(query, flags)
            except re.error as failure:
                raise ToolError(f"Invalid regular expression: {failure}") from None
            name_matches = lambda name: compiled.search(name) is not None  # noqa: E731
        elif exact:
            if case_sensitive:
                name_matches = lambda name: name == query  # noqa: E731
            else:
                wanted = query.lower()
                name_matches = lambda name: name.lower() == wanted  # noqa: E731
        else:
            needle = query if case_sensitive else query.lower()
            name_matches = (lambda name: needle in name if case_sensitive  # noqa: E731
                            else needle in name.lower())
        kind_filter = str(params.get("kind") or "").strip().lower()
        if kind_filter in {"", "any", "all", "*"}:
            kind_filter = ""
        path_value = str(params.get("path") or "").strip()
        root = self.files
        if path_value:
            root = self._sandbox_path(path_value)
            if not root.exists():
                raise ToolError(self._missing_path_message(root))
        reference_pattern = None
        if mode == "references":
            reference_pattern = (compiled if compiled is not None else re.compile(
                r"(?<![A-Za-z0-9_])" + re.escape(query) + r"(?![A-Za-z0-9_])", flags))
        if root.is_file():
            iterator = [(str(root), self._relative(root))]
        else:
            iterator = self._walk_entries()
        scanned = 0
        results: list[dict] = []
        truncated = False
        self._check_cancelled()
        for path, relative in iterator:
            scanned += 1
            if scanned > MAX_SYMBOL_FILES:
                truncated = True
                break
            if scanned % 100 == 0:
                self._check_cancelled()
            if mode == "references":
                decoded, _ = read_text_cached(
                    path, MAX_SYMBOL_FILE_BYTES, accept=_accept_text_bytes)
                if decoded is None:
                    continue
                for number, raw_line in enumerate(decoded.lines, 1):
                    text = raw_line.rstrip(_LINE_ENDINGS)
                    found = reference_pattern.search(text)
                    if not found:
                        continue
                    results.append({
                        "path": relative, "line": number,
                        "column": found.start() + 1, "text": text.strip()[:300],
                    })
                    if len(results) >= max_results:
                        truncated = True
                        break
                if truncated:
                    break
                continue
            if not coding.file_language(path):
                continue
            try:
                if os.stat(path).st_size > MAX_SYMBOL_FILE_BYTES:
                    continue
                outline = coding.outline_file(path, max_symbols=coding.MAX_OUTLINE_SYMBOLS)
            except OSError:
                continue
            if not outline.get("ok"):
                continue
            language = outline.get("language") or coding.file_language(path)
            engine = outline.get("engine") or "regex"
            for symbol in outline.get("symbols") or []:
                name = str(symbol.get("name") or "")
                kind = str(symbol.get("kind") or "")
                if kind_filter and kind_filter not in kind.lower():
                    continue
                if not name_matches(name):
                    continue
                item = {
                    "path": relative, "name": name,
                    "kind": kind, "line": symbol.get("line"),
                    "language": language, "engine": engine,
                }
                for key in ("end_line", "signature", "decorators", "doc", "depth"):
                    if symbol.get(key) is not None:
                        item[key] = symbol[key]
                results.append(item)
                if len(results) >= max_results:
                    truncated = True
                    break
            if truncated:
                break
        result = {
            "query": query, "mode": mode,
            "path": self._relative(root) if path_value else ".",
            "count": len(results), "files_scanned": scanned,
            "truncated": truncated,
            "engine": "ast+regex" if mode == "definitions" else "text",
        }
        result["symbols" if mode == "definitions" else "matches"] = results
        if not results:
            result["hint"] = (
                "No symbol matched; try a shorter name, another kind, or mode=references "
                "to search usages.")
        return result

    def time_calc(self, params: dict, context: dict) -> dict:
        """Parse, add to, compare, convert and format dates and times."""
        action = str(params.get("action") or "parse").strip().lower()
        action_aliases = {
            "difference": "diff", "between": "diff", "duration": "diff",
            "strftime": "format", "shift": "add", "inspect": "parse",
        }
        action = action_aliases.get(action, action)
        if action not in {"parse", "add", "diff", "format", "convert"}:
            raise ToolError(
                "time.calc action must be parse, add, diff, format or convert")
        tz, tz_label = _timezone_from_name(params.get("timezone"))
        if action == "diff":
            start_raw = params.get("start", params.get("value"))
            end_raw = params.get("end")
            if start_raw in (None, "") or end_raw in (None, ""):
                raise ToolError("time.calc diff needs start and end values")
            start, start_has_time = _parse_time_value(start_raw, tz, "start")
            end, end_has_time = _parse_time_value(end_raw, tz, "end")
            total = (end - start).total_seconds()
            absolute = abs(total)
            whole = int(absolute)
            days, remainder = divmod(whole, 86_400)
            hours, remainder = divmod(remainder, 3_600)
            minutes, seconds = divmod(remainder, 60)
            earlier = "start" if total > 0 else "end" if total < 0 else "same"
            return {
                "action": "diff",
                "start": _time_payload(start, start_has_time, tz_label),
                "end": _time_payload(end, end_has_time, tz_label),
                "total_seconds": int(total) if float(total).is_integer() else round(total, 3),
                "absolute_seconds": int(absolute) if float(absolute).is_integer()
                else round(absolute, 3),
                "days": days, "hours": hours, "minutes": minutes, "seconds": seconds,
                "total_minutes": round(total / 60.0, 3),
                "total_hours": round(total / 3_600.0, 3),
                "total_days": round(total / 86_400.0, 3),
                "calendar_days": (end.date() - start.date()).days,
                "earlier": earlier,
            }
        raw = params.get("value")
        if raw in (None, ""):
            raise ToolError(f"time.calc {action} needs a value")
        moment, has_time = _parse_time_value(raw, tz, "value")
        if action == "parse":
            return {"action": "parse", **_time_payload(moment, has_time, tz_label)}
        if action == "convert":
            if tz is None:
                raise ToolError(
                    "time.calc convert needs a timezone such as UTC, Asia/Kolkata or +05:30")
            converted = moment.astimezone(tz)
            return {"action": "convert", **_time_payload(converted, has_time, tz_label)}
        if action == "format":
            pattern = str(params.get("format") or "").strip()
            if not pattern:
                raise ToolError(
                    "time.calc format needs a format string such as %Y-%m-%d %H:%M")
            if len(pattern) > 200:
                raise ToolError("time.calc format is limited to 200 characters")
            try:
                formatted = moment.strftime(pattern)
            except (ValueError, OverflowError) as error:
                raise ToolError(f"Invalid format string: {error}") from None
            payload = _time_payload(moment, has_time, tz_label)
            return {
                "action": "format", "pattern": pattern, "formatted": formatted,
                "iso": payload["iso"], "utc": payload["utc"],
                "epoch": payload["epoch"], "timezone": payload["timezone"],
            }
        amount_raw = params.get("amount")
        if amount_raw in (None, "") or isinstance(amount_raw, bool):
            raise ToolError("time.calc add needs a numeric amount")
        try:
            amount = float(amount_raw)
        except (TypeError, ValueError):
            raise ToolError("time.calc add needs a numeric amount") from None
        if not math.isfinite(amount):
            raise ToolError("time.calc amount must be finite")
        unit = str(params.get("unit") or "days").strip().lower()
        unit_aliases = {
            "sec": "seconds", "s": "seconds", "second": "seconds",
            "min": "minutes", "m": "minutes", "minute": "minutes",
            "h": "hours", "hr": "hours", "hour": "hours", "hours": "hours",
            "d": "days", "day": "days", "days": "days",
            "w": "weeks", "week": "weeks", "weeks": "weeks",
            "mo": "months", "month": "months", "months": "months",
            "y": "years", "yr": "years", "year": "years", "years": "years",
        }
        unit = unit_aliases.get(unit, unit)
        if unit in {"months", "years"}:
            if not amount.is_integer():
                raise ToolError(f"time.calc {unit} amount must be a whole number")
            months = int(amount) * (12 if unit == "years" else 1)
            try:
                updated = _add_calendar_months(moment, months)
            except (ValueError, OverflowError):
                raise ToolError(
                    "The resulting date is outside the supported range") from None
        elif unit in {"seconds", "minutes", "hours", "days", "weeks"}:
            seconds = amount * {
                "seconds": 1, "minutes": 60, "hours": 3_600,
                "days": 86_400, "weeks": 604_800,
            }[unit]
            try:
                updated = moment + timedelta(seconds=seconds)
            except OverflowError:
                raise ToolError(
                    "The resulting date is outside the supported range") from None
        else:
            raise ToolError(
                "time.calc unit must be seconds, minutes, hours, days, weeks, months "
                "or years")
        return {"action": "add", "amount": amount, "unit": unit,
                **_time_payload(updated, has_time, tz_label)}

    def _archive_path(self, params: dict) -> tuple[Path, str, str]:
        """Resolve a sandbox archive path and detect its format."""
        path_value = str(params.get("path") or params.get("input") or "").strip()
        if not path_value:
            raise ToolError("An archive path is required")
        path = self._sandbox_path(path_value)
        if not path.is_file():
            raise ToolError(self._missing_path_message(path))
        explicit = str(params.get("format") or "")
        return path, self._relative(path), _archive_format(path, explicit)

    def archive_list(self, params: dict, context: dict) -> dict:
        """List entries in a zip or tar archive inside the sandbox."""
        path, relative, fmt = self._archive_path(params)
        try:
            limit = max(1, min(MAX_ARCHIVE_ENTRIES, int(params.get("limit") or 200)))
        except (TypeError, ValueError, OverflowError):
            limit = 200
        entries: list[dict] = []
        total = 0
        uncompressed = 0
        truncated = False
        self._check_cancelled()
        if fmt == "zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    infos = archive.infolist()
                    total = len(infos)
                    for info in infos:
                        if len(entries) >= limit or len(entries) >= MAX_ARCHIVE_ENTRIES:
                            truncated = True
                            break
                        mode = (info.external_attr >> 16) & 0xFFFF
                        if info.is_dir():
                            kind = "dir"
                        elif stat.S_ISLNK(mode):
                            kind = "symlink"
                        else:
                            kind = "file"
                        item = {
                            "name": info.filename[:500], "type": kind,
                            "size": int(info.file_size),
                            "compressed_size": int(info.compress_size),
                        }
                        try:
                            item["modified"] = datetime(*info.date_time).isoformat(
                                timespec="seconds")
                        except (TypeError, ValueError, OverflowError):
                            pass
                        if info.flag_bits & 0x1:
                            item["encrypted"] = True
                        try:
                            safe = _safe_archive_member(info.filename)
                            if safe != info.filename:
                                item["path"] = safe[:500]
                        except ToolError:
                            item["unsafe"] = True
                        if (kind == "file" and info.compress_size
                                and info.file_size > 1024 * 1024
                                and info.file_size / max(1, info.compress_size)
                                > MAX_ARCHIVE_RATIO):
                            item["suspicious"] = True
                        if kind == "file":
                            uncompressed += int(info.file_size)
                        entries.append(item)
                    if total > MAX_ARCHIVE_ENTRIES:
                        truncated = True
            except (zipfile.BadZipFile, OSError, RuntimeError) as error:
                raise ToolError(
                    f"Could not read zip archive {relative}: {error}") from error
        else:
            try:
                with tarfile.open(path, "r:*") as archive:
                    for member in archive:
                        total += 1
                        if total > MAX_ARCHIVE_ENTRIES or len(entries) >= limit:
                            truncated = True
                            break
                        if member.isdir():
                            kind = "dir"
                        elif member.issym():
                            kind = "symlink"
                        elif member.islnk():
                            kind = "hardlink"
                        elif member.isreg():
                            kind = "file"
                        else:
                            kind = "other"
                        item = {"name": str(member.name)[:500], "type": kind,
                                "size": int(member.size or 0)}
                        try:
                            item["modified"] = datetime.fromtimestamp(
                                member.mtime, tz=timezone.utc).isoformat(timespec="seconds")
                        except (TypeError, ValueError, OverflowError, OSError):
                            pass
                        try:
                            safe = _safe_archive_member(member.name)
                            if safe != member.name:
                                item["path"] = safe[:500]
                        except ToolError:
                            item["unsafe"] = True
                        if kind == "file":
                            uncompressed += int(member.size or 0)
                        entries.append(item)
            except (tarfile.TarError, OSError, EOFError) as error:
                raise ToolError(
                    f"Could not read tar archive {relative}: {error}") from error
        result = {
            "path": relative, "format": fmt, "entries": entries,
            "count": len(entries), "total": total, "truncated": truncated,
            "uncompressed_bytes": uncompressed,
        }
        if truncated:
            result["hint"] = (
                f"The listing is bounded to {limit} entries; pass a higher limit "
                "or select an archive member to inspect.")
        if any(entry.get("suspicious") for entry in entries):
            result["warning"] = (
                "Some entries have a high compression ratio; extract only from a "
                "trusted archive.")
        return result

    def archive_extract(self, params: dict, context: dict) -> dict:
        """Safely extract bounded members of a zip or tar archive into the sandbox."""
        path, relative, fmt = self._archive_path(params)
        destination_value = str(params.get("destination") or "").strip()
        if not destination_value:
            destination_value = _archive_default_destination(relative)
        destination = self._sandbox_path(destination_value, for_write=True,
                                         create_parents=False)
        if destination.exists() and not destination.is_dir():
            raise ToolError(
                f"Extraction destination is not a folder: "
                f"{self._relative(destination)}")
        destination_relative = self._relative(destination)
        overwrite = _truthy(params.get("overwrite"), False)
        try:
            max_files = max(1, min(MAX_ARCHIVE_MEMBERS,
                                   int(params.get("max_files") or 1000)))
        except (TypeError, ValueError, OverflowError):
            max_files = 1000
        try:
            max_bytes = max(1, min(
                MAX_ARCHIVE_EXTRACT_BYTES,
                int(params.get("max_bytes") or MAX_ARCHIVE_EXTRACT_BYTES)))
        except (TypeError, ValueError, OverflowError):
            max_bytes = MAX_ARCHIVE_EXTRACT_BYTES
        raw_members = params.get("members")
        patterns: list[str] = []
        if raw_members not in (None, "", []):
            if isinstance(raw_members, str):
                stripped_members = raw_members.strip()
                if stripped_members.startswith("["):
                    try:
                        raw_members = json.loads(stripped_members)
                    except ValueError:
                        raise ToolError(
                            "archive.extract members must be a list of names or patterns") from None
            if isinstance(raw_members, str):
                patterns = [item.strip() for item in raw_members.split(",") if item.strip()]
            elif isinstance(raw_members, list):
                patterns = [str(item).strip() for item in raw_members if str(item).strip()]
            else:
                raise ToolError(
                    "archive.extract members must be a list of names or patterns")

        def wanted(name: str) -> bool:
            if not patterns:
                return True
            return any(
                fnmatch.fnmatchcase(name, pattern) or name == pattern
                or name.startswith(pattern.rstrip("/") + "/")
                for pattern in patterns)

        files: list[dict] = []
        directories: list[Path] = []
        skipped: list[dict] = []
        seen: set[str] = set()
        total_bytes = 0
        self._check_cancelled()

        def plan_entry(raw_name: str, kind: str, size: int, compressed=None,
                       encrypted: bool = False) -> None:
            nonlocal total_bytes
            if not wanted(raw_name):
                return
            name = _safe_archive_member(raw_name)
            if name in seen:
                raise ToolError(f"Archive contains duplicate entry {name!r}")
            seen.add(name)
            if kind in {"symlink", "hardlink", "other"}:
                skipped.append({"name": name[:300], "reason": kind})
                return
            if encrypted:
                skipped.append({"name": name[:300], "reason": "encrypted"})
                return
            target_value = (f"{destination_relative}/{name}"
                            if destination_relative != "." else name)
            target = self._sandbox_path(target_value, for_write=True,
                                        create_parents=False)
            try:
                target.relative_to(destination)
            except ValueError:
                raise ToolError(
                    f"Archive entry {name!r} resolves outside the destination") from None
            if kind == "dir":
                if target.exists() and not target.is_dir():
                    raise ToolError(
                        f"Cannot create folder {self._relative(target)}: a file exists there")
                directories.append(target)
                return
            if size > MAX_ARCHIVE_MEMBER_BYTES:
                raise ToolError(
                    f"Archive entry {name!r} is larger than the "
                    f"{MAX_ARCHIVE_MEMBER_BYTES // (1024 * 1024)} MB member limit")
            if (compressed and size > 1024 * 1024
                    and size / max(1, compressed) > MAX_ARCHIVE_RATIO):
                raise ToolError(
                    f"Archive entry {name!r} has a suspicious compression ratio; "
                    "refusing to extract it")
            if len(files) >= max_files:
                raise ToolError(
                    f"Archive has more than {max_files} files; raise max_files or "
                    "select members")
            total_bytes += size
            if total_bytes > max_bytes:
                raise ToolError(
                    f"Archive expands past the {max_bytes} byte extraction limit")
            if target.exists():
                if not target.is_file():
                    raise ToolError(
                        f"Cannot extract {name!r}: destination path is not a regular file")
                if not overwrite:
                    raise ToolError(
                        f"Destination file already exists: {self._relative(target)}; "
                        "set overwrite or choose another destination")
            files.append({
                "raw": raw_name, "name": name, "size": int(size),
                "target": target, "path": self._relative(target),
                "existed": target.exists(),
            })

        if fmt == "zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    infos = archive.infolist()
                    if len(infos) > MAX_ARCHIVE_ENTRIES:
                        raise ToolError(
                            f"Archive has more than {MAX_ARCHIVE_ENTRIES} entries")
                    for info in infos:
                        mode = (info.external_attr >> 16) & 0xFFFF
                        if info.is_dir():
                            kind = "dir"
                        elif stat.S_ISLNK(mode):
                            kind = "symlink"
                        else:
                            kind = "file"
                        plan_entry(info.filename, kind, int(info.file_size),
                                   int(info.compress_size),
                                   bool(info.flag_bits & 0x1))
            except (zipfile.BadZipFile, OSError, RuntimeError) as error:
                raise ToolError(
                    f"Could not read zip archive {relative}: {error}") from error
        else:
            try:
                with tarfile.open(path, "r:*") as archive:
                    count = 0
                    for member in archive:
                        count += 1
                        if count > MAX_ARCHIVE_ENTRIES:
                            raise ToolError(
                                f"Archive has more than {MAX_ARCHIVE_ENTRIES} entries")
                        if member.isdir():
                            kind = "dir"
                        elif member.issym():
                            kind = "symlink"
                        elif member.islnk():
                            kind = "hardlink"
                        elif member.isreg():
                            kind = "file"
                        else:
                            kind = "other"
                        plan_entry(member.name, kind, int(member.size or 0))
            except (tarfile.TarError, OSError, EOFError) as error:
                raise ToolError(
                    f"Could not read tar archive {relative}: {error}") from error
        if self.dry_run:
            return {
                "dry_run": True, "path": relative, "format": fmt,
                "destination": destination_relative,
                "files": [item["path"] for item in files],
                "extracted": len(files), "directories": len(set(directories)),
                "bytes": total_bytes, "skipped": skipped[:50],
                "skipped_count": len(skipped),
            }

        def extract_to(target: Path, item: dict, stream) -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(
                f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
            written_bytes = 0
            try:
                with temporary.open("wb") as output:
                    while True:
                        budget = item["size"] + 1 - written_bytes
                        if budget <= 0:
                            break
                        chunk = stream.read(min(1024 * 1024, budget))
                        if not chunk:
                            break
                        written_bytes += len(chunk)
                        if written_bytes > item["size"]:
                            raise ToolError(
                                f"Archive entry {item['name']!r} is larger than its "
                                "recorded size")
                        output.write(chunk)
                if written_bytes != item["size"]:
                    raise ToolError(
                        f"Archive entry {item['name']!r} ended early "
                        f"({written_bytes} of {item['size']} bytes)")
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            HOT_CACHE.invalidate(str(target))

        written: list[str] = []
        overwritten = 0
        try:
            destination.mkdir(parents=True, exist_ok=True)
            for directory in sorted(set(directories), key=lambda path: len(path.parts)):
                directory.mkdir(parents=True, exist_ok=True)
            if fmt == "zip":
                with zipfile.ZipFile(path) as archive:
                    by_name = {info.filename: info for info in archive.infolist()}
                    for item in files:
                        info = by_name.get(item["raw"])
                        if info is None:
                            raise ToolError(
                                f"Archive changed while extracting {item['name']!r}")
                        with archive.open(info) as handle:
                            extract_to(item["target"], item, handle)
                        if item["existed"]:
                            overwritten += 1
                        written.append(item["path"])
            else:
                with tarfile.open(path, "r:*") as archive:
                    by_name = {}
                    for member in archive:
                        by_name.setdefault(member.name, member)
                    for item in files:
                        member = by_name.get(item["raw"])
                        if member is None:
                            raise ToolError(
                                f"Archive changed while extracting {item['name']!r}")
                        handle = archive.extractfile(member)
                        if handle is None:
                            raise ToolError(
                                f"Cannot read archive member {item['name']!r}")
                        with handle:
                            extract_to(item["target"], item, handle)
                        if item["existed"]:
                            overwritten += 1
                        written.append(item["path"])
        except (OSError, zipfile.BadZipFile, tarfile.TarError, EOFError) as error:
            raise ToolError(
                f"Cannot extract {relative} to {destination_relative}: {error}") from error
        result = {
            "path": relative, "format": fmt, "destination": destination_relative,
            "extracted": len(written), "files": written,
            "directories": len(set(directories)),
            "bytes": sum(item["size"] for item in files),
            "skipped": skipped[:50], "skipped_count": len(skipped),
            "overwritten": overwritten, "changed": bool(written),
            "changed_files": written,
        }
        if written:
            result["written"] = True
        elif not files and not directories:
            result["hint"] = (
                "No archive members matched the requested names or patterns.")
        elif skipped:
            result["hint"] = (
                "Matching archive members were skipped (symlinks, hardlinks, devices "
                "or encrypted entries); nothing was extracted.")
        return result

    def archive_create(self, params: dict, context: dict) -> dict:
        """Create a zip or tar archive from sandbox files or folders."""
        path_value = str(params.get("path") or params.get("input") or "").strip()
        if not path_value:
            raise ToolError("archive.create needs a destination archive path")
        path = self._sandbox_path(path_value, for_write=True, create_parents=False)
        relative = self._relative(path)
        if path.is_dir():
            raise ToolError(
                f"Archive path is a directory: {relative}; choose a file name")
        fmt = _archive_format(path, str(params.get("format") or ""))
        raw_sources = params.get("sources", params.get("files"))
        if isinstance(raw_sources, str):
            stripped = raw_sources.strip()
            if stripped.startswith("["):
                try:
                    raw_sources = json.loads(stripped)
                except ValueError:
                    raw_sources = [raw_sources]
            else:
                raw_sources = [item.strip() for item in stripped.split(",") if item.strip()]
        if not isinstance(raw_sources, list) or not raw_sources:
            raise ToolError(
                "archive.create needs sources: a list of sandbox files or folders")
        if len(raw_sources) > 200:
            raise ToolError("archive.create accepts at most 200 sources per call")
        existed_before = path.exists()
        overwrite = _truthy(params.get("overwrite"), False)
        if existed_before and not overwrite:
            raise ToolError(
                f"Archive already exists: {relative}; choose a new path or set overwrite")
        base_value = str(params.get("base") or "").strip()
        base = self._sandbox_path(base_value) if base_value else self.files
        if base_value and not base.is_dir():
            raise ToolError(f"Base path is not a folder: {self._relative(base)}")
        sources: list[Path] = []
        for raw in raw_sources:
            if not isinstance(raw, str) or not raw.strip():
                raise ToolError("Every archive.create source must be a non-empty path")
            source = self._source_symlink_check(raw.strip())
            if source == path:
                continue
            if not source.exists():
                raise ToolError(self._missing_path_message(source))
            try:
                source.relative_to(base)
            except ValueError:
                raise ToolError(
                    f"Source {self._relative(source)} is outside base "
                    f"{self._relative(base)}; adjust base or sources") from None
            sources.append(source)
        entries: list[tuple[Path, str, str]] = []
        skipped: list[dict] = []
        seen_arcnames: set[str] = set()
        total_bytes = 0
        file_count = 0
        self._check_cancelled()

        def add_entry(item: Path, arcname: str, kind: str) -> None:
            nonlocal total_bytes, file_count
            if not arcname or arcname in seen_arcnames:
                return
            if kind == "file":
                try:
                    size = item.stat().st_size
                except OSError:
                    return
                file_count += 1
                if file_count > MAX_ARCHIVE_MEMBERS:
                    raise ToolError(
                        f"Archive sources exceed {MAX_ARCHIVE_MEMBERS} files; archive a "
                        "smaller set or split the task")
                total_bytes += size
                if total_bytes > MAX_ARCHIVE_CREATE_BYTES:
                    raise ToolError(
                        "Archive sources exceed the "
                        f"{MAX_ARCHIVE_CREATE_BYTES // (1024 * 1024)} MB limit")
            seen_arcnames.add(arcname)
            entries.append((item, arcname, kind))

        for source in sources:
            if source == path:
                continue
            if source.is_file():
                add_entry(source, source.relative_to(base).as_posix(), "file")
                continue
            arc_root = source.relative_to(base).as_posix()
            if arc_root and arc_root != ".":
                add_entry(source, arc_root, "dir")
            for folder, names, filenames in os.walk(source, followlinks=False):
                base_dir = Path(folder)
                if self._denied(base_dir):
                    names[:] = []
                    continue
                kept = []
                for name in sorted(names):
                    child = base_dir / name
                    if child.is_symlink() or self._denied(child):
                        skipped.append({"path": self._relative(child),
                                        "reason": "symlink or private"})
                        continue
                    kept.append(name)
                    add_entry(child, child.relative_to(base).as_posix(), "dir")
                names[:] = kept
                for name in sorted(filenames):
                    child = base_dir / name
                    if child == path:
                        continue
                    if child.is_symlink() or self._denied(child):
                        skipped.append({"path": self._relative(child),
                                        "reason": "symlink or private"})
                        continue
                    if not child.is_file():
                        continue
                    add_entry(child, child.relative_to(base).as_posix(), "file")
        entries = [item for item in entries if item[0] != path]
        if not any(kind == "file" for _item, _arc, kind in entries):
            raise ToolError(
                "No files matched the archive.create sources; check the paths and base")
        entries.sort(key=lambda item: item[1])
        file_entries = [item for item in entries if item[2] == "file"]
        result = {
            "path": relative, "format": fmt, "entries": len(entries),
            "files": len(file_entries), "source_bytes": total_bytes,
            "skipped": skipped[:50], "skipped_count": len(skipped),
        }
        if self.dry_run:
            return {"dry_run": True, **result}
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if fmt == "zip":
                with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
                    for item, arcname, kind in entries:
                        if kind == "dir":
                            info = zipfile.ZipInfo(arcname.rstrip("/") + "/")
                            info.external_attr = (0o40755 << 16)
                            archive.writestr(info, b"")
                        else:
                            archive.write(item, arcname)
            else:
                with tarfile.open(temporary, _TAR_MODES[fmt]) as archive:
                    for item, arcname, kind in entries:
                        info = archive.gettarinfo(
                            str(item), arcname=arcname.rstrip("/") if kind == "dir" else arcname)
                        if kind == "dir":
                            archive.addfile(info)
                        else:
                            with item.open("rb") as handle:
                                archive.addfile(info, handle)
            os.replace(temporary, path)
        except (OSError, tarfile.TarError, zipfile.BadZipFile, ValueError) as error:
            raise ToolError(f"Cannot create {relative}: {error}") from error
        finally:
            temporary.unlink(missing_ok=True)
        HOT_CACHE.invalidate(str(path))
        result.update({
            "bytes": path.stat().st_size, "sha256": _sha256_file(path),
            "created": True, "overwritten": existed_before, "written": True,
            "changed": True, "changed_files": [relative],
        })
        return result

    def git_inspect(self, params: dict, context: dict) -> dict:
        """Read-only git status, diff, log, show or branches without a shell."""
        action = str(params.get("action") or "status").strip().lower()
        action = action.split()[0] if action else "status"
        aliases = {
            "changes": "status", "working": "status", "short": "status",
            "files": "status", "staged": "diff", "history": "log",
            "commits": "log", "head": "log", "last": "log", "branch": "branches",
            "refs": "branches",
        }
        action = aliases.get(action, action)
        if action not in {"status", "diff", "log", "show", "branches"}:
            raise ToolError(
                "git.inspect action must be status, diff, log, show or branches")
        ref = str(params.get("ref") or "HEAD").strip()
        if action == "show" and (
                not ref or ref.startswith("-")
                or not re.fullmatch(r"[A-Za-z0-9._/@{}~^+-]+", ref)):
            raise ToolError(
                "git.inspect show needs a valid commit ref such as HEAD, main or a "
                "commit hash")
        if action == "branches":
            ref = ""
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
            if self._excluded_git_path(relative_filter):
                return {"action": action, "repository": True, "git": True,
                        "clean": True, "files": [], "truncated": False,
                        "hint": "That path is hidden by the workspace policy."}
        if action == "status":
            arguments += ["status", "--porcelain=v1", "-b"]
        elif action == "diff":
            arguments += ["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--unified=3"]
            if _truthy(params.get("staged"), False):
                arguments.append("--cached")
            if relative_filter:
                arguments += ["--", relative_filter]
        elif action == "branches":
            arguments += [
                "for-each-ref", "--sort=-committerdate", f"--count={limit}",
                "--format=%(HEAD)%09%(refname:short)%09%(objectname:short)%09"
                "%(committerdate:short)%09%(subject)", "refs/heads/",
            ]
        elif action == "show":
            arguments += [
                "show", "--no-ext-diff", "--no-textconv", "--no-color",
                "--date=iso", "--stat", "--patch", ref,
            ]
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
        if action in {"diff", "show"}:
            output = self._filter_git_diff(output)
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
                    path = line[3:].strip()
                    if not self._excluded_git_path(path):
                        files.append({"status": line[:2].strip(), "path": path})
            return {"action": "status", "repository": True, "branch": branch,
                    "files": files, "clean": not files, "truncated": truncated}
        if action == "diff":
            return {"action": "diff", "repository": True, "diff": output,
                    "staged": _truthy(params.get("staged"), False),
                    "path": relative_filter, "truncated": truncated}
        if action == "show":
            return {"action": "show", "repository": True, "git": True, "ref": ref,
                    "path": relative_filter, "text": output, "truncated": truncated}
        if action == "branches":
            branches = []
            for line in output.splitlines():
                parts = line.split("\t", 4)
                if len(parts) < 2:
                    continue
                branches.append({
                    "name": parts[1], "current": parts[0].strip() == "*",
                    "hash": parts[2] if len(parts) > 2 else "",
                    "date": parts[3] if len(parts) > 3 else "",
                    "subject": parts[4] if len(parts) > 4 else "",
                })
            return {"action": "branches", "repository": True, "git": True,
                    "branches": branches, "count": len(branches),
                    "truncated": truncated}
        commits = []
        for line in output.splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3:
                commits.append({"hash": parts[0], "date": parts[1], "subject": parts[2]})
        return {"action": "log", "repository": True, "commits": commits,
                "truncated": truncated}

    def _walk_files(self):
        """Every regular file under the sandbox as a ``Path``, without ignored or denied folders.

        A compatibility wrapper over :meth:`_walk_entries`; hot callers use the
        string pairs directly and skip the per-file ``Path`` and ``relative_to``.
        """
        for path, _relative in self._walk_entries():
            yield Path(path)

    def _walk_entries(self):
        """Every regular file under the sandbox as ``(path, relative)`` strings.

        Directory entries answer the type and symlink checks from ``d_type`` on
        Linux, avoiding a ``resolve()`` and extra stat calls per file.  A real
        symlink is still resolved and kept only when it stays inside the sandbox.
        Files and folders are yielded in sorted name order, with a folder's files
        before its subfolders, preserving tree/list/search output order.
        """
        root = os.fspath(self.files)
        root_check = os.path.normcase(root) if os.name == "nt" else root
        prefix = root_check + os.sep
        deny = [os.fspath(item) for item in self.deny]
        windows = os.name == "nt"
        if windows:
            deny = [os.path.normcase(item) for item in deny]

        def denied(path: str) -> bool:
            if not deny:
                return False
            target = os.path.normcase(path) if windows else path
            return any(target == item or target.startswith(item + os.sep)
                       for item in deny)

        stack = [(root, "")]
        while stack:
            folder, relative_base = stack.pop()
            try:
                with os.scandir(folder) as scan:
                    entries = list(scan)
            except OSError:
                continue
            base = f"{relative_base}/" if relative_base else ""
            directories = []
            files = []
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        name = entry.name
                        if name in IGNORED_DIRS or entry.is_symlink():
                            continue
                        if deny and denied(entry.path):
                            continue
                        directories.append((name, entry.path))
                    else:
                        files.append(entry)
                except OSError:
                    continue
            files.sort(key=lambda item: item.name)
            for entry in files:
                name = entry.name
                if name == ".mariana-ide.json":
                    continue
                if name.startswith(".") and name.endswith(".tmp"):
                    continue
                try:
                    if entry.is_symlink():
                        resolved = os.path.realpath(entry.path)
                        check = os.path.normcase(resolved) if windows else resolved
                        if not check.startswith(prefix) or not os.path.isfile(resolved):
                            continue
                        if deny and denied(resolved):
                            continue
                        path = resolved
                        relative = os.path.relpath(resolved, root).replace(os.sep, "/")
                    else:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        path = entry.path
                        if deny and denied(path):
                            continue
                        relative = f"{base}{name}"
                except (OSError, ValueError):
                    continue
                yield path, relative
            directories.sort(key=lambda item: os.path.normcase(item[0])
                             if windows else item[0])
            for name, path in reversed(directories):
                stack.append((path, f"{base}{name}"))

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

    def _shell_environment(self) -> dict[str, str]:
        """Environment for a shell child, without fragile flags or server secrets.

        Studio may run in the free-threaded lane and export ``PYTHON_GIL=0``.
        A shell command can invoke any interpreter, including a regular GIL
        build, where that variable is fatal during pre-initialisation
        (``config_read_gil: Disabling the GIL is not supported for this
        build``).  Drop anything except an explicit ``1``; provider keys and
        Studio tokens are scrubbed by :mod:`agents.envguard`.
        """
        environment = sanitize_environment(os.environ, keep=self.env_allow)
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

    def system_inspect(self, params: dict, context: dict) -> dict:
        """Survey the host system, executable tools and Flatpak applications."""
        from .. import system_inventory

        section = str(params.get("section") or "overview").strip().lower()
        query = str(params.get("query") or "").strip()[:200]
        try:
            limit = max(1, min(500, int(params.get("limit") or 100)))
        except (TypeError, ValueError, OverflowError):
            limit = 100
        try:
            return system_inventory.query_inventory(
                self.project_root, section=section, query=query, limit=limit,
                refresh=_truthy(params.get("refresh"), False),
            )
        except ValueError as failure:
            raise ToolError(str(failure)) from failure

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
        scan["visual"] = visual_environment()
        try:
            from .. import system_inventory
            scan["system"] = {
                "summary": system_inventory.prompt_summary(self.project_root, max_chars=600),
                "tool_count": len(system_inventory.load_inventory(self.project_root)
                                  .get("tools", {}).get("tools", {})),
                "ability": "system.inspect",
            }
        except Exception:  # noqa: BLE001 - a host probe must not break env.inspect
            pass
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

    def _script_language(self, explicit: str, path: Path,
                         sources: list[str]) -> str:
        """Resolve the script language from the argument, extension or shebang."""
        requested = str(explicit or "auto").strip().lower()
        if requested and requested not in {"auto", "detect"}:
            language = _SCRIPT_LANGUAGE_ALIASES.get(requested, "")
            if not language:
                raise ToolError(
                    f"Unsupported script language {requested!r}; use python, shell, "
                    "powershell, batch, node, typescript/deno, ruby, perl, php, lua, r, "
                    "julia, go, groovy or tcl")
            return language
        language = _SCRIPT_EXTENSION_LANGUAGES.get(path.suffix.lower(), "")
        if language:
            return language
        for source in sources:
            detected = _script_language_from_shebang(source)
            if detected:
                return detected
        return "python"

    @staticmethod
    def _script_binary(names: tuple[str, ...]) -> str:
        for name in names:
            found = shutil.which(name)
            if found:
                return found
        return ""

    def _script_command(self, language: str, script: Path, args: list[str],
                        venv_python: Path | None = None) -> tuple[list[str], str]:
        """Build the direct argv for one script; no shell is ever involved."""
        if language == "python":
            if venv_python is not None:
                interpreter = str(venv_python)
            else:
                try:
                    interpreter, _name = self._python_interpreter("")
                except ToolError:
                    interpreter = sys.executable
            return [interpreter, str(script), *args], interpreter
        if language in {"shell", "fish"}:
            names = ("fish",) if language == "fish" else ("bash", "sh")
            binary = self._script_binary(names)
            if not binary and language == "shell" and os.name != "nt":
                for fallback in ("/bin/sh", "/usr/bin/sh"):
                    if os.path.isfile(fallback) and os.access(fallback, os.X_OK):
                        binary = fallback
                        break
            if not binary:
                raise ToolError(
                    f"No {'fish' if language == 'fish' else 'bash or sh'} interpreter was "
                    "found on PATH; install it or write the script in Python.")
            return [binary, str(script), *args], binary
        if language == "powershell":
            binary = self._script_binary(("pwsh", "powershell", "powershell.exe"))
            if not binary:
                raise ToolError(
                    "PowerShell was not found on PATH; install PowerShell 7 (pwsh) or "
                    "write the script in Python.")
            return [binary, "-NoProfile", "-File", str(script), *args], binary
        if language == "batch":
            if os.name != "nt":
                raise ToolError(
                    "Windows batch scripts (.bat/.cmd) run only on Windows; write a "
                    "shell or Python script instead.")
            binary = (os.environ.get("COMSPEC")
                      or self._script_binary(("cmd", "cmd.exe")) or "cmd.exe")
            return [binary, "/c", str(script), *args], binary
        if language == "node":
            binary = self._script_binary(("node", "node.exe"))
            if not binary:
                raise ToolError(
                    "Node.js was not found on PATH; install Node.js or write the script "
                    "in Python.")
            return [binary, str(script), *args], binary
        if language == "typescript":
            bun = self._script_binary(("bun", "bun.exe"))
            if bun:
                return [bun, "run", str(script), *args], bun
            deno = self._script_binary(("deno", "deno.exe"))
            if deno:
                return [deno, "run", "--allow-all", str(script), *args], deno
            raise ToolError(
                "TypeScript scripts need deno or bun on PATH; install one or use a "
                "JavaScript or Python script.")
        if language == "go":
            binary = self._script_binary(("go", "go.exe"))
            if not binary:
                raise ToolError("Go was not found on PATH; install Go or write the script in Python.")
            return [binary, "run", str(script), *args], binary
        simple = {
            "ruby": ("ruby", "ruby.exe"), "perl": ("perl", "perl.exe"),
            "php": ("php", "php.exe"), "lua": ("lua", "luajit", "lua.exe"),
            "r": ("Rscript", "Rscript.exe"), "julia": ("julia", "julia.exe"),
            "groovy": ("groovy", "groovy.exe"), "tcl": ("tclsh", "tclsh.exe"),
        }
        names = simple.get(language)
        if names:
            binary = self._script_binary(names)
            if binary:
                return [binary, str(script), *args], binary
        label = {"r": "R (Rscript)", "julia": "Julia", "tcl": "Tcl (tclsh)"}.get(
            language, language)
        raise ToolError(
            f"No {label} interpreter was found on PATH; install it or write the script "
            f"in Python (available as {sys.executable}).")

    def script_run(self, params: dict, context: dict) -> dict:
        """Write (optionally) and run a script with an interpreter or project venv."""
        if not self.os_access and os.environ.get("MARIANA_AGENT_ALLOW_SHELL") != "1":
            raise ToolError("script.run runs a local script and requires OS access. Enable "
                            "allow_os_access or MARIANA_AGENT_ALLOW_SHELL=1.")
        raw_path = str(params.get("path") or "").strip()
        if not raw_path:
            raise ToolError("script.run needs a script path inside the workspace, for "
                            "example scripts/report.py")
        content = params.get("content")
        if content is not None and not isinstance(content, str):
            content = json.dumps(content, indent=2, ensure_ascii=False, default=str)
        if content is not None and len(content.encode("utf-8")) > MAX_SCRIPT_SOURCE_BYTES:
            raise ToolError(f"Script source exceeds the {MAX_SCRIPT_SOURCE_BYTES:,}-byte limit")
        path = self._sandbox_path(raw_path, for_write=content is not None)
        if path.is_dir():
            raise ToolError(f"Script path is a directory: {self._relative(path)}; choose a file name")
        if content is None and not path.is_file():
            raise ToolError(
                f"Script not found: {self._relative(path)}. Pass content to create it or "
                "write it with file.write first.")
        sources = [content] if content is not None else []
        if not sources and path.is_file():
            try:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    sources = [handle.read(4096)]
            except OSError:
                sources = []
        language = self._script_language(str(params.get("language") or "auto"), path, sources)

        raw_args = params.get("args")
        if raw_args in (None, ""):
            args: list[str] = []
        elif isinstance(raw_args, (list, tuple)):
            args = [str(item) for item in raw_args][:200]
        elif isinstance(raw_args, str):
            try:
                args = shlex.split(raw_args)[:200]
            except ValueError as failure:
                raise ToolError(
                    f"Arguments cannot be split into values: {failure}; quote values or "
                    "pass a JSON list") from failure
        else:
            raise ToolError("script.run args must be a JSON list or a quoted string")
        if any("\x00" in item for item in args) or sum(len(item) for item in args) > 20_000:
            raise ToolError("script.run arguments are limited to 20,000 characters")

        raw_cwd = str(params.get("cwd") or "").strip()
        cwd = self.files if raw_cwd in {"", ".", "./"} else self._sandbox_path(raw_cwd)
        if not cwd.is_dir():
            raise ToolError(f"Working folder not found: {self._relative(cwd)}")
        timeout = _seconds_argument(params.get("timeout"), 120.0,
                                    MAX_PROJECT_COMMAND_SECONDS, "script.run timeout")
        requested_timeout = _requested_seconds(params.get("timeout"))

        # Virtual environment selection: explicit path, auto-detect, or create.
        venv_value = str(params.get("venv") or params.get("venv_path") or "").strip()
        create_venv = _truthy(params.get("create_venv"), False)
        disabled = venv_value.lower() in {"none", "off", "no"}
        venv: Path | None = None
        venv_target: Path | None = None
        if language == "python" and not disabled:
            if not venv_value or venv_value.lower() == "auto":
                venv = self._detect_venv(self.files)
                if venv is None and cwd != self.files:
                    venv = self._detect_venv(cwd)
                if venv is None and create_venv:
                    venv_target = self.files / ".venv"
            else:
                candidate = self._sandbox_path(venv_value, for_write=create_venv)
                if candidate.exists():
                    if not candidate.is_dir():
                        raise ToolError(f"{self._relative(candidate)} is a file, not a venv folder")
                    venv = candidate
                elif create_venv:
                    venv_target = candidate
                else:
                    raise ToolError(
                        f"Virtual environment not found: {self._relative(candidate)}; "
                        "pass create_venv=true to create it or run env.create.")
        elif create_venv and disabled:
            raise ToolError("create_venv cannot be combined with a disabled venv; omit "
                            "venv='none' to create .venv")
        elif create_venv and language != "python":
            raise ToolError("Virtual environments apply to Python scripts; use "
                            "language='python' or omit create_venv")
        if venv is not None and not (venv / "pyvenv.cfg").is_file() \
                and self._venv_python(venv) is None:
            raise ToolError(f"{self._relative(venv)} is not a Python virtual environment; "
                            "recreate it or choose another folder")
        if venv_target is not None and venv_target.exists():
            if not venv_target.is_dir():
                raise ToolError(f"{self._relative(venv_target)} is a file, not a venv folder")
            if (venv_target / "pyvenv.cfg").is_file():
                venv, venv_target = venv_target, None
            elif any(venv_target.iterdir()):
                raise ToolError(f"{self._relative(venv_target)} is not empty; choose "
                                "another venv folder or remove it first")

        requirements_raw = str(params.get("requirements") or "").strip()
        requirement_path = None
        if requirements_raw:
            if language != "python":
                raise ToolError("script.run requirements apply to Python scripts only")
            requirement_path = self._sandbox_path(requirements_raw)
            if not requirement_path.is_file():
                raise ToolError(f"Requirements file not found: {self._relative(requirement_path)}")
        raw_packages = params.get("packages")
        packages: list[str] = []
        if raw_packages not in (None, "", []):
            if language != "python":
                raise ToolError("script.run packages apply to Python scripts only")
            if isinstance(raw_packages, str):
                try:
                    raw_packages = shlex.split(raw_packages)
                except ValueError as failure:
                    raise ToolError(f"packages cannot be parsed: {failure}") from failure
            if not isinstance(raw_packages, (list, tuple)):
                raise ToolError("script.run packages must be a JSON list of pip requirement specs")
            for item in list(raw_packages)[:MAX_SCRIPT_PACKAGES]:
                spec = str(item or "").strip()
                if not spec or len(spec) > 120 or not _PACKAGE_SPEC.fullmatch(spec):
                    raise ToolError(
                        f"Invalid package requirement {spec!r}; use a package name with "
                        "an optional version such as 'requests>=2.31'")
                packages.append(spec)
        installs = bool(requirement_path is not None or packages)
        if installs and venv is None and venv_target is None:
            raise ToolError(
                "Installing requirements or packages needs a virtual environment; "
                "pass venv='.venv' with create_venv=true (or run env.create first).")

        if self.dry_run:
            planned_venv = venv or venv_target
            if language == "python":
                placeholder = (planned_venv / ("Scripts/python.exe" if os.name == "nt"
                                               else "bin/python")) if planned_venv \
                    else None
                try:
                    argv, interpreter = self._script_command(language, path, args,
                                                             placeholder)
                except ToolError:
                    argv, interpreter = ["python", str(path), *args], "python"
            else:
                try:
                    argv, interpreter = self._script_command(language, path, args, None)
                except ToolError:
                    argv, interpreter = [language, str(path), *args], language
            return {
                "dry_run": True, "ok": True, "language": language,
                "path": self._relative(path), "args": args,
                "command": " ".join(shlex.quote(item) for item in argv),
                "interpreter": interpreter,
                "venv": self._relative(planned_venv) if planned_venv else "",
                "create_venv": bool(venv_target),
                "install": installs, "written": content is not None,
                "timeout": timeout,
                "note": "Script execution skipped in test mode",
            }

        commands: list[dict] = []
        created_venv = False
        if venv_target is not None:
            base_python, base_name = self._python_interpreter("")
            outcome = self._run_process(
                [base_python, "-m", "venv", str(venv_target)], shell=False,
                timeout=min(timeout, 180.0), cwd=cwd, env=self._shell_environment(),
                on_output=self.on_output)
            commands.append(self._command_record(
                f"{base_name} -m venv {self._relative(venv_target)}", outcome))
            if not outcome["ok"]:
                return {"ok": False, "language": language, "path": self._relative(path),
                        "venv": self._relative(venv_target),
                        "error": outcome.get("error") or "venv creation failed",
                        "commands": commands}
            venv = venv_target
            created_venv = True
        venv_python = self._venv_python(venv) if venv is not None else None
        if venv is not None and venv_python is None:
            return {"ok": False, "language": language, "path": self._relative(path),
                    "error": (f"The virtual environment at {self._relative(venv)} has no "
                              "Python executable; recreate it."),
                    "commands": commands}
        environment = (self._venv_environment(venv) if venv is not None
                       else self._project_environment())
        if installs:
            if venv_python is None:
                raise ToolError(
                    "Installing requirements or packages needs a virtual environment; "
                    "pass venv='.venv' with create_venv=true (or run env.create first).")
            pip_argv = [str(venv_python), "-m", "pip", "install",
                        "--disable-pip-version-check", "--no-input"]
            if requirement_path is not None:
                pip_argv += ["-r", str(requirement_path)]
            pip_argv += packages
            pip_display = "pip install " + " ".join(
                ([f"-r {self._relative(requirement_path)}"] if requirement_path is not None else [])
                + packages)
            outcome = self._run_process(
                pip_argv, shell=False, timeout=timeout, cwd=cwd, env=environment,
                on_output=self.on_output)
            commands.append(self._command_record(pip_display, outcome))
            if not outcome["ok"]:
                return {"ok": False, "language": language, "path": self._relative(path),
                        "venv": self._relative(venv),
                        "error": (outcome.get("error") or "dependency installation failed"),
                        "commands": commands}

        if content is not None:
            try:
                _write_text_atomic(path, content)
            except OSError as error:
                raise ToolError(f"Cannot write {self._relative(path)}: {error}") from error

        argv, interpreter = self._script_command(language, path, args, venv_python)
        display = " ".join(shlex.quote(str(item)) for item in
                           [interpreter, self._relative(path), *args])
        started = time.monotonic()
        outcome = self._run_process(argv, shell=False, timeout=timeout, cwd=cwd,
                                    env=environment, on_output=self.on_output)
        elapsed = round(time.monotonic() - started, 3)
        HOT_CACHE.clear()
        stdout, stdout_truncated = _bounded_output(outcome["stdout"])
        stderr, stderr_truncated = _bounded_output(outcome["stderr"])
        result = {
            "ok": outcome["ok"], "language": language, "path": self._relative(path),
            "command": display, "interpreter": interpreter, "args": args,
            "cwd": self._relative(cwd),
            "venv": self._relative(venv) if venv is not None else "",
            "created_venv": created_venv, "returncode": outcome["returncode"],
            "stdout": stdout, "stderr": stderr, "timed_out": outcome["timed_out"],
            "timeout": timeout, "elapsed": elapsed,
        }
        if language == "python":
            result.update(self._command_interpreter(environment))
        if commands:
            result["commands"] = commands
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
            completed = subprocess.run(
                [str(python), "--version"], capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=10,
                env=sanitize_environment(os.environ))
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
            preexec = self._resource_preexec()
            options = {"preexec_fn": preexec} if preexec is not None else {}
            process = subprocess.Popen(
                command, shell=shell, cwd=cwd, env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", start_new_session=(os.name != "nt"),
                **options,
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
    # Scalars survive a JSON round trip unchanged (except non-finite floats),
    # so skip decoding the text this function just encoded.
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    # Python's encoder writes NaN/Infinity, which are not valid JSON and break
    # strict clients.  Decode our own text with a constant hook that nulls them.
    return json.loads(encoded, parse_constant=lambda _token: None)


def _sqlite_cell(value):
    """SQLite values are JSON-friendly except blobs, which become base64 text."""
    return base64.b64encode(value).decode("ascii") if isinstance(value, bytes) else value
