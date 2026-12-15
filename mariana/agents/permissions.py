"""Tool permission rules and the hardcoded shell denylist.

The same policy serves the IDE, Solo chat, AML flows and swarm members.  A
policy has a global default and per-tool rules::

    {"default": "allow",
     "tools": {"shell.exec": {"default": "confirm",
                              "always_allow": [{"pattern": "^git status"}],
                              "always_deny": [{"pattern": "rm\\\\s+-rf"}]}}}

Precedence is the same everywhere: hardcoded safety, deny, confirm, allow,
tool default, global default.  A ``confirm`` decision must be answered by the
caller; without a confirmation callback it is denied so a non-interactive run
never executes an unapproved action.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex

ALLOW = "allow"
DENY = "deny"
CONFIRM = "confirm"
MODES = frozenset({ALLOW, DENY, CONFIRM})
DEFAULT_POLICY = {"default": ALLOW, "tools": {}}

HARD_DENY_MESSAGE = (
    "Blocked by the built-in safety rule: recursive deletion of the filesystem "
    "root, home directory, current directory or parent directory is never allowed."
)
INVALID_PATTERN_MESSAGE = (
    "The tool permission pattern {pattern!r} is not a valid regular expression. "
    "Fix tool_permissions in settings before using this tool."
)
SHELL_SUBSTITUTION_MESSAGE = (
    "This command uses shell substitutions, which cannot be checked against the "
    "permission rules. Resolve the values first, or ask the user for the literal "
    "command."
)

_SHELL_DANGEROUS_TARGETS = frozenset({
    "/", ".", "..", "~", "$HOME", "${HOME}",
})
_SHELL_SUBSTITUTION = re.compile(
    r"(?:\$\(|\$\{|\$[A-Za-z_][A-Za-z0-9_]*|`|<\s*\(|>\s*\(|\$\(\()"
)
_COMMAND_SUBSTITUTION = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")
_SINGLE_QUOTED = re.compile(r"'[^']*'")
_LONE_VARIABLE = re.compile(
    r"^\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*|[0-9@#?$!*\-])$")
_SHELLS = frozenset({"sh", "bash", "dash", "zsh", "fish", "ksh", "ash"})
_SHELL_WRAPPERS = frozenset({"sudo", "doas", "su", "runuser", "command", "builtin",
                             "nice", "time", "env", "xargs", "chroot", "setsid",
                             "nohup", "timeout", "busybox"})


def normalize_policy(value) -> dict:
    """A policy mapping with a valid default; malformed rules are kept inert."""
    if not isinstance(value, dict):
        return {"default": ALLOW, "tools": {}}
    default = str(value.get("default") or ALLOW).strip().lower()
    tools = value.get("tools")
    return {
        "default": default if default in MODES else ALLOW,
        "tools": tools if isinstance(tools, dict) else {},
    }


def _pattern(rule) -> tuple[re.Pattern | None, str]:
    raw = rule.get("pattern") if isinstance(rule, dict) else rule
    pattern = str(raw or "")
    if not pattern:
        return None, ""
    case_sensitive = bool(rule.get("case_sensitive", False)) \
        if isinstance(rule, dict) else False
    try:
        return re.compile(pattern, 0 if case_sensitive else re.IGNORECASE), pattern
    except re.error:
        return None, pattern


def _matches(rule, values: list[str]) -> tuple[bool, str]:
    compiled, pattern = _pattern(rule)
    if compiled is None:
        return False, pattern
    return any(compiled.search(value) for value in values), pattern


def _permission_path(value) -> str:
    """One path spelling the way the file tools will resolve it.

    A deny rule must not be bypassed by ``./``, backslashes or an embedded
    ``..`` that the executor normalises after the permission check.
    """
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return posixpath.normpath(text) if text else ""


def _command_text(value) -> str:
    """One command as text, whether the caller sent a string, object or argv list."""
    if isinstance(value, dict):
        value = value.get("command") or value.get("cmd") or ""
    if isinstance(value, (list, tuple)):
        return " ".join(shlex.quote(str(item)) for item in value)
    return str(value or "")


def _verify_command_texts(arguments: dict) -> list[str]:
    """The checks a ``code.verify`` call will run, including a JSON-list string.

    The executor parses a JSON array before running it.  The permission check
    must see the same expanded list, otherwise a catastrophic command can hide
    inside an opaque string that matched an allow rule.
    """
    raw = arguments.get("commands")
    if isinstance(raw, str) and raw.strip().startswith("["):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, list):
            raw = parsed
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    elif isinstance(raw, dict) or raw not in (None, ""):
        items = [raw]
    else:
        items = []
    return [text for text in (_command_text(item) for item in items) if text.strip()]


def _browser_action_values(arguments: dict) -> list[str]:
    """URLs and upload/screenshot paths inside a browser action list."""
    raw = arguments.get("actions")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    values = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        for key in ("url", "path", "file"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            values.append(value if key == "url" else _permission_path(value))
    return values


def _primary_values(tool_type: str, arguments: dict) -> list[str]:
    """The text a permission pattern is matched against for one tool call."""
    if tool_type == "code.verify":
        values = _verify_command_texts(arguments)
        path = arguments.get("path")
        if path:
            values.append(_permission_path(path))
        return [value for value in values if value]
    if tool_type in {"browser.act", "browser.screenshot"}:
        values = [str(arguments.get("url") or "")]
        for key in ("screenshot_path", "path"):
            if arguments.get(key):
                values.append(_permission_path(arguments[key]))
        values.extend(_browser_action_values(arguments))
        return [value for value in values if value]
    if tool_type in {"browser.dom", "browser.eval", "browser.context", "browser.session"}:
        keys = {
            "browser.dom": ("url", "action", "selector", "attribute"),
            "browser.eval": ("url", "expression"),
            "browser.context": ("url", "action"),
            "browser.session": ("url", "action", "domain", "snapshot", "name", "key"),
        }[tool_type]
        values = [str(arguments.get(key) or "") for key in keys]
        if tool_type == "browser.context" and isinstance(arguments.get("headers"), dict):
            values.extend(str(key) for key in arguments["headers"])
        return [value for value in values if value]
    keys = {
        "shell.exec": ("command",),
        "env.run": ("command", "venv"),
        "env.create": ("path",),
        "code.outline": ("path",),
        "env.inspect": ("path",),
        "http.fetch": ("url",),
        "download.fetch": ("url", "path"),
        "browser.fetch": ("url",),
        "browser.act": ("url",),
        "browser.screenshot": ("url",),
        "vision.analyze": ("path",),
        "news.headlines": ("url", "query"),
        "web.search": ("query", "url", "source", "scope"),
        "file.read": ("path",),
        "file.inspect": ("path",),
        "image.inspect": ("path",),
        "file.list": ("path",),
        "file.tree": ("path",),
        "csv.read": ("path",),
        "git.inspect": ("path",),
        "get_code_actions": ("path",),
        "apply_code_action": ("path",),
        "file.write": ("path",),
        "file.edit": ("path",),
        "file.delete": ("path",),
        "file.move": ("from", "to"),
        "file.copy": ("from", "to"),
        "file.rename": ("from", "to"),
    }.get(tool_type)
    if keys:
        values = [str(arguments.get(key) or "") for key in keys]
        if tool_type not in {"shell.exec", "env.run"} and not tool_type.startswith(
                ("http.", "browser.", "news.", "web.", "vision.")):
            values = [_permission_path(value) for value in values]
    else:
        values = [str(value) for value in arguments.values()
                  if isinstance(value, (str, int, float))]
    return [value for value in values if value]


def shell_segments(command: str) -> list[str]:
    """Split a shell one-liner into the commands a permission rule must cover."""
    text = str(command or "")
    segments = [item.strip() for item in re.split(r"\|\||&&|[;|\n&]", text)]
    return [item for item in segments if item]


def _rm_targets(segment: str) -> bool:
    """True when one ``rm`` invocation deletes a critical directory."""
    try:
        parts = shlex.split(segment, posix=True)
    except ValueError:
        parts = segment.split()
    if not parts:
        return False
    head = posixpath.basename(parts[0])
    if head in _SHELLS:
        for index, part in enumerate(parts[1:], 1):
            if part == "-c" and index + 1 < len(parts):
                return dangerous_shell_command(parts[index + 1])
        return False
    if head == "eval":
        return dangerous_shell_command(" ".join(parts[1:]))
    if head in _SHELL_WRAPPERS:
        # Skip the wrapper's own option values (``sudo -u user``) and recurse at
        # the first nested command, so a wrapper cannot hide an rm or shell.
        rest = parts[1:]
        for index, part in enumerate(rest):
            if part in {"-c", "--command", "-S"} and index + 1 < len(rest):
                if dangerous_shell_command(rest[index + 1]):
                    return True
            name = posixpath.basename(part)
            if name in _SHELLS or name in {"eval", "rm"} or name in _SHELL_WRAPPERS:
                if index == 0 and name == head:
                    continue
                return dangerous_shell_command(
                    " ".join(shlex.quote(part) for part in rest[index:]))
        return False
    if head != "rm":
        return False
    paths = []
    flags_done = False
    recursive = False
    for part in parts[1:]:
        if part == "--" and not flags_done:
            flags_done = True
            continue
        if not flags_done and part.startswith("-"):
            if part == "--recursive" or "r" in part[1:] or "R" in part[1:]:
                recursive = True
            continue
        paths.append(part)
    for path in paths:
        candidate = path.rstrip("*")
        if candidate.endswith("/"):
            candidate = candidate.rstrip("/")
        # A recursive delete whose target is an unresolved variable or command
        # substitution could expand to `/`; refuse it rather than guess.
        if recursive and (_COMMAND_SUBSTITUTION.search(path)
                          or _LONE_VARIABLE.fullmatch(candidate)
                          or "$(" in path or "`" in path or "$((" in candidate
                          or path.startswith(("/$", "/`"))):
            return True
        normalized = posixpath.normpath(candidate or "/")
        if normalized in _SHELL_DANGEROUS_TARGETS or path in _SHELL_DANGEROUS_TARGETS:
            return True
        # ``rm -rf /tmp/../..`` normalizes to ``/``.
        if candidate.startswith("/") and normalized == "/":
            return True
        if candidate.startswith("$HOME") or candidate.startswith("${HOME}"):
            suffix = candidate.replace("${HOME}", "", 1).replace("$HOME", "", 1)
            if suffix in {"", "/"}:
                return True
        if candidate.startswith("~"):
            suffix = candidate[1:]
            if suffix in {"", "/"}:
                return True
            # ``~root`` is a home directory even without a slash.
            if "/" not in suffix:
                return True
    return False


def _command_substitutions(command: str) -> list[str]:
    """The bodies of ``$(...)`` and backtick substitutions outside single quotes."""
    text = _SINGLE_QUOTED.sub("''", str(command or ""))
    bodies = []
    for match in _COMMAND_SUBSTITUTION.finditer(text):
        body = match.group(1) or match.group(2) or ""
        if body:
            bodies.append(body)
    return bodies


def dangerous_shell_command(command: str) -> bool:
    """Whether a shell command contains a catastrophic recursive delete.

    Command substitutions are checked recursively so ``echo $(rm -rf /)``
    cannot hide behind a harmless outer command.  Substitutions inside single
    quotes are literals to the shell and stay exempt.
    """
    text = str(command or "")
    if any(_rm_targets(segment) for segment in shell_segments(text)):
        return True
    return any(dangerous_shell_command(body) for body in _command_substitutions(text))


def has_shell_substitution(command: str) -> bool:
    return bool(_SHELL_SUBSTITUTION.search(str(command or "")))


def _decide(
    tool_type: str,
    arguments: dict,
    policy: dict,
) -> tuple[str, str]:
    tool_rules = policy.get("tools", {}).get(tool_type)
    tool_rules = tool_rules if isinstance(tool_rules, dict) else {}
    values = _primary_values(tool_type, arguments)
    shell = tool_type in {"shell.exec", "env.run"}
    raw_command = arguments.get("command")
    if isinstance(raw_command, (list, tuple)):
        command = " ".join(shlex.quote(str(item)) for item in raw_command)
    else:
        command = str(raw_command or "")
    uses_a_shell = tool_type == "shell.exec" or (
        tool_type == "env.run" and str(arguments.get("shell") or "").lower()
        in {"1", "true", "yes", "on"})
    segments = shell_segments(command) if uses_a_shell else []
    segment_values = segments or values
    rule_values = ([command, *segments] if shell and command else values)
    verify_commands = _verify_command_texts(arguments) if tool_type == "code.verify" else []

    if ((shell and dangerous_shell_command(command))
            or any(dangerous_shell_command(item) for item in verify_commands)):
        return DENY, HARD_DENY_MESSAGE

    for rule in tool_rules.get("always_deny") or []:
        matched, pattern = _matches(rule, rule_values)
        if pattern and not _pattern(rule)[0]:
            return DENY, INVALID_PATTERN_MESSAGE.format(pattern=pattern)
        if matched:
            return DENY, f"Blocked by the tool_permissions deny rule: {pattern}"

    confirm_match = ""
    for rule in tool_rules.get("always_confirm") or []:
        matched, pattern = _matches(rule, rule_values)
        if pattern and not _pattern(rule)[0]:
            return DENY, INVALID_PATTERN_MESSAGE.format(pattern=pattern)
        if matched:
            confirm_match = pattern
            break

    allow_rules = list(tool_rules.get("always_allow") or [])
    # An allow rule covers one shell segment.  Matching the whole one-liner
    # would let ``git status; rm -rf build`` inherit the ``^git status`` allow.
    # A substitution is expanded after this check, so no allow rule may cover
    # one either: fall through to the default and the substitution denial below.
    allow_matched = (
        bool(allow_rules) and bool(segment_values)
        and not (uses_a_shell and has_shell_substitution(command))
        and all(
            any(_matches(rule, [value])[0] for rule in allow_rules)
            for value in segment_values
        )
    )

    if confirm_match:
        return CONFIRM, f"Matches the confirmation rule: {confirm_match}"
    if allow_matched:
        decision = ALLOW
    else:
        decision = str(tool_rules.get("default")
                       or policy.get("default") or ALLOW).strip().lower()
        if decision not in MODES:
            decision = ALLOW

    if (uses_a_shell and decision != ALLOW and has_shell_substitution(command)):
        return DENY, SHELL_SUBSTITUTION_MESSAGE
    return decision, ""


def check_permission(tool_type: str, arguments: dict, policy=None) -> tuple[str, str]:
    """Return ``(allow|deny|confirm, reason)`` for one tool call."""
    return _decide(str(tool_type or ""), arguments if isinstance(arguments, dict) else {},
                   normalize_policy(policy))


__all__ = [
    "ALLOW", "CONFIRM", "DENY", "DEFAULT_POLICY", "HARD_DENY_MESSAGE",
    "MODES", "check_permission", "dangerous_shell_command", "has_shell_substitution",
    "normalize_policy", "shell_segments",
]
