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
import os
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
INVALID_ARGV_MESSAGE = (
    "The tool permission argv rule is invalid: {detail}. Fix tool_permissions in "
    "settings before using this tool."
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
                             "nohup", "timeout", "busybox", "exec"})
_SHELL_PREFIX_WORDS = frozenset({
    "if", "then", "else", "elif", "fi", "while", "until", "do", "done",
    "for", "in", "case", "esac", "select", "function", "!",
})
_ARGV_MAX_TOKENS = 8
_ARGV_META = re.compile(r"[\n\r;|&<>`!(){}]|\$\(")
_ARGV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_ARGV_ALLOW_DENY_PROGRAMS = frozenset({
    "sh", "bash", "dash", "zsh", "fish", "ksh", "ash", "cmd", "powershell",
    "pwsh", "awk", "gawk", "env", "xargs", "sudo", "doas", "su", "runuser",
    "eval", "exec", "command", "builtin", "chroot", "setsid", "nohup", "timeout",
    "busybox", "find", "curl", "wget", "ssh", "scp",
})
_ARGV_INTERPRETERS = frozenset({
    "python", "py", "node", "nodejs", "perl", "ruby", "php", "lua", "pypy",
})
_ARGV_CODE_FLAGS = frozenset({"-c", "-e", "-r", "-E", "--eval", "--print", "-p",
                              "-command", "-encodedcommand", "/c", "-s"})
_ARGV_SHORT_CODE_LETTERS = frozenset({"c", "e", "r", "E", "p"})
_WRAPPER_VALUE_OPTIONS = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-T", "-r", "-t", "-U", "-D"},
    "doas": {"-u", "-C"},
    "su": {"-s", "-g", "-G", "-w"},
    "runuser": {"-s", "-g", "-G", "-u", "--session-command"},
    "env": {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"},
    "nice": {"-n", "--adjustment"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "xargs": {"-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s", "-J"},
    "chroot": {"--userspec", "--groups"},
}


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


def _argv_tokens(rule) -> tuple[str, ...] | None:
    """The token list of an argv rule, or ``None`` when this is a regex rule."""
    raw = None
    if isinstance(rule, (list, tuple)):
        raw = rule
    elif isinstance(rule, dict) and "argv" in rule:
        raw = rule.get("argv")
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        return ()
    tokens = []
    for item in raw:
        token = str(item) if isinstance(item, str) else ""
        if not token or len(token) > 400 or any(char.isspace() or ord(char) < 32
                                                 for char in token):
            return ()
        tokens.append(token)
    if not tokens or len(tokens) > _ARGV_MAX_TOKENS:
        return ()
    return tuple(tokens)


def argv_rule_problem(tokens, *, for_allow: bool = False) -> str:
    """Why an argv rule cannot be used, or an empty string when it is valid."""
    if isinstance(tokens, dict):
        raw = tokens.get("argv")
    else:
        raw = tokens
    if not isinstance(raw, (list, tuple)) or not raw:
        return "argv must be a non-empty list of 1 to 8 command tokens"
    if len(raw) > _ARGV_MAX_TOKENS:
        return f"argv accepts at most {_ARGV_MAX_TOKENS} tokens"
    cleaned = []
    for item in raw:
        token = str(item) if isinstance(item, str) else ""
        if not token or len(token) > 400:
            return "every argv token must be a short non-empty string"
        if any(char.isspace() or ord(char) < 32 for char in token):
            return "argv tokens cannot contain whitespace or control characters"
        cleaned.append(token)
    if for_allow:
        program = posixpath.basename(cleaned[0].replace("\\", "/").lower())
        if program.startswith("-"):
            return "an argv allow rule must name the program first"
        base = re.sub(r"\d+(?:\.\d+)*$", "", program)
        if program in _ARGV_ALLOW_DENY_PROGRAMS or base in _ARGV_ALLOW_DENY_PROGRAMS:
            return (f"program {cleaned[0]!r} cannot be always allowed: it can run "
                    "arbitrary code or cause unbounded damage whatever its arguments")
        if program in _ARGV_INTERPRETERS or base in _ARGV_INTERPRETERS:
            if len(cleaned) < 2:
                return (f"program {cleaned[0]!r} needs a specific non-code subcommand "
                        "to be always allowed")
            for token in cleaned[1:]:
                flag = token.lower()
                if flag in _ARGV_CODE_FLAGS or flag.startswith(("--eval", "--print")):
                    return (f"program {cleaned[0]!r} with {token!r} can run arbitrary "
                            "code and cannot be always allowed")
                if (flag.startswith("-") and not flag.startswith("--")
                        and (flag.startswith(("-c", "-e", "-r"))
                             or any(ch in flag[1:] for ch in _ARGV_SHORT_CODE_LETTERS))):
                    return (f"program {cleaned[0]!r} with {token!r} can run arbitrary "
                            "code and cannot be always allowed")
    return ""


def _argv_rule_case(rule) -> bool:
    return bool(rule.get("case_sensitive", False)) if isinstance(rule, dict) else False


def _same_token(left: str, right: str, *, program: bool, case_sensitive: bool) -> bool:
    first = str(left or "")
    second = str(right or "")
    if program:
        first = posixpath.basename(first.replace("\\", "/"))
        second = posixpath.basename(second.replace("\\", "/"))
    if not case_sensitive:
        first, second = first.lower(), second.lower()
    return first == second


def _trusted_program_path(rule_token: str, command_token: str) -> bool:
    """Reject executable paths outside PATH when an allow rule names a bare program."""
    rule = str(rule_token or "")
    if "/" in rule or "\\" in rule:
        return True
    normalized = str(command_token or "").replace("\\", "/")
    if "/" not in normalized:
        return True
    if not normalized.startswith("/") or ".." in normalized.split("/"):
        return False
    parent_dir = posixpath.dirname(posixpath.normpath(normalized)).rstrip("/").lower()
    trusted = {"/usr/bin", "/bin", "/usr/local/bin", "/usr/sbin", "/sbin"}
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        try:
            trusted.add(os.path.abspath(entry).replace("\\", "/").rstrip("/").lower())
        except OSError:
            continue
    return parent_dir in trusted


def _argv_commands(command: str) -> list[str]:
    """Every command a shell construct can execute, for deny/confirm rules."""
    result: list[str] = []
    seen: set[str] = set()

    def visit(value, depth: int) -> None:
        if depth > 5:
            return
        text = str(value or "").strip()
        if not text:
            return
        if text[:1] in "({":
            inner = text
            while inner[:1] in "({":
                inner = inner[1:].lstrip()
            while inner[-1:] in ")}":
                inner = inner[:-1].rstrip()
            if inner and inner != text:
                visit(inner, depth + 1)
                text = inner
        elif text[-1:] in ")}" and text.count("(") == 0 and text.count("{") == 0:
            # A trailing closer left over from splitting ``(a; b)``.
            inner = text[:-1].rstrip()
            if inner:
                visit(inner, depth + 1)
                text = inner
        if not text or text in seen:
            return
        seen.add(text)
        result.append(text)
        for body in _command_substitutions(text):
            visit(body, depth + 1)
        for segment in shell_segments(text):
            if segment != text:
                visit(segment, depth + 1)
        try:
            argv = shlex.split(text, posix=True)
        except ValueError:
            return
        while argv and (_ARGV_ASSIGNMENT.match(argv[0])
                        or argv[0] in _SHELL_PREFIX_WORDS):
            argv = argv[1:]
        if not argv:
            return
        head = posixpath.basename(argv[0].replace("\\", "/").lower())
        if head in _SHELLS:
            for index, part in enumerate(argv[1:], 1):
                low = part.lower()
                if low == "-c" or (low.startswith("-") and not low.startswith("--")
                                    and "c" in low[1:]):
                    if index + 1 < len(argv):
                        visit(argv[index + 1], depth + 1)
                    break
        elif head == "eval":
            visit(" ".join(argv[1:]), depth + 1)
        elif head in _SHELL_WRAPPERS:
            rest = argv[1:]
            value_options = _WRAPPER_VALUE_OPTIONS.get(head, set())
            skip_duration = head == "timeout"
            index = 0
            while index < len(rest):
                part = rest[index]
                if _ARGV_ASSIGNMENT.match(part):
                    index += 1
                    continue
                if part == "--":
                    index += 1
                    break
                if part.startswith("-"):
                    if "=" in part:
                        index += 1
                        continue
                    if part in value_options and index + 1 < len(rest):
                        index += 2
                        continue
                    index += 1
                    continue
                if skip_duration:
                    skip_duration = False
                    index += 1
                    continue
                break
            if index < len(rest):
                visit(" ".join(shlex.quote(part) for part in rest[index:]), depth + 1)

    visit(command, 0)
    return result


def _argv_match_one(rule: tuple[str, ...], command: str, *, allow: bool,
                    case_sensitive: bool) -> bool:
    text = str(command or "").strip()
    if not text:
        return False
    if allow:
        # An allow rule names one simple command: no pipes, lists, redirections,
        # substitutions or background jobs, and no wrapper hiding the program.
        if len(shell_segments(text)) != 1 or _ARGV_META.search(text):
            return False
        if has_shell_substitution(text):
            return False
        if argv_rule_problem(rule, for_allow=True):
            return False
    for segment in (_argv_commands(text) if not allow else [text]):
        try:
            argv = shlex.split(segment, posix=True)
        except ValueError:
            continue
        while argv and (_ARGV_ASSIGNMENT.match(argv[0])
                        or argv[0] in _SHELL_PREFIX_WORDS):
            if allow:
                return False
            argv = argv[1:]
        if not argv or len(argv) < len(rule):
            continue
        if allow:
            program = posixpath.basename(argv[0].replace("\\", "/").lower())
            if program in _SHELL_WRAPPERS:
                return False
        if not _same_token(rule[0], argv[0], program=True, case_sensitive=case_sensitive):
            continue
        if allow and not _trusted_program_path(rule[0], argv[0]):
            continue
        matched = True
        for index, token in enumerate(rule[1:], 1):
            if not _same_token(token, argv[index], program=False,
                               case_sensitive=case_sensitive):
                matched = False
                break
        if matched:
            return True
    return False


def _rule_matches(rule, values: list[str], *, commands: list[str], allow: bool,
                  rule_values: list[str]) -> tuple[bool, str, bool]:
    """Evaluate one rule.

    Returns ``(matched, label, invalid)`` where ``label`` is the regex pattern
    or the argv tokens and ``invalid`` marks a malformed rule that should fail
    with an actionable message.
    """
    argv = _argv_tokens(rule)
    if argv is not None:
        problem = argv_rule_problem(argv, for_allow=allow)
        if problem:
            return False, problem, True
        case_sensitive = _argv_rule_case(rule)
        source = commands if commands else values
        matched = any(_argv_match_one(argv, value, allow=allow,
                                      case_sensitive=case_sensitive)
                      for value in source)
        return matched, " ".join(argv), False
    compiled, pattern = _pattern(rule)
    if compiled is None:
        return False, pattern, bool(pattern)
    matched = any(compiled.search(value) for value in rule_values)
    return matched, pattern, False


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
            "browser.context": ("url", "action", "pattern"),
            "browser.session": ("url", "action", "domain", "snapshot", "name", "key"),
        }[tool_type]
        values = [str(arguments.get(key) or "") for key in keys]
        if tool_type == "browser.context" and isinstance(arguments.get("headers"), dict):
            values.extend(str(key) for key in arguments["headers"])
        return [value for value in values if value]
    if tool_type == "file.patch":
        values = []
        path = arguments.get("path")
        if path:
            values.append(_permission_path(path))
        diff = arguments.get("diff")
        if isinstance(diff, str):
            for line in diff.splitlines():
                if not line.startswith("+++ "):
                    continue
                target = line[4:].split("\t", 1)[0].strip().strip('"')
                if target.startswith("b/"):
                    target = target[2:]
                if target and target != "/dev/null":
                    values.append(_permission_path(target))
                    if len(values) >= 60:
                        break
        return [value for value in values if value]
    if tool_type == "archive.create":
        values = []
        for key in ("path", "base"):
            if arguments.get(key):
                values.append(_permission_path(arguments[key]))
        sources = arguments.get("sources")
        if isinstance(sources, (list, tuple)):
            values.extend(_permission_path(item) for item in sources[:40]
                          if isinstance(item, str))
        elif isinstance(sources, str) and sources.strip():
            values.append(_permission_path(sources))
        return [value for value in values if value]
    keys = {
        "shell.exec": ("command",),
        "env.run": ("command", "venv"),
        "script.run": ("path", "language", "venv"),
        "system.inspect": ("section", "query"),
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
        "web.search": ("query", "url", "source", "scope", "domains",
                       "exclude_domains", "since", "until", "recency", "sort"),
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
        "text.diff": ("left", "right"),
        "json.query": ("path",),
        "json.validate": ("path", "schema_path"),
        "csv.write": ("path",),
        "archive.list": ("path",),
        "archive.extract": ("path", "destination"),
        "code.symbols": ("path", "query"),
        "time.calc": ("value", "start", "end"),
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
    """Split a shell one-liner into the commands a permission rule must cover.

    The scanner respects quotes, escapes and ``$(...)``/``${...}`` expansions
    while splitting lists, pipelines, newlines and subshell/brace groups.  A
    quoted ``;`` or ``(`` is data, not a second command.
    """
    text = str(command or "")
    if text and not any(char in text for char in "();|&\n{}'\"\\$"):
        stripped = text.strip()
        return [stripped] if stripped else []
    segments: list[str] = []
    buf: list[str] = []
    quote = None
    index = 0
    length = len(text)

    def flush() -> None:
        item = "".join(buf).strip()
        if item:
            segments.append(item)
        buf.clear()

    while index < length:
        char = text[index]
        if quote:
            buf.append(char)
            if char == "\\" and quote == '"' and index + 1 < length:
                buf.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "'\"":
            quote = char
            buf.append(char)
            index += 1
            continue
        if char == "\\" and index + 1 < length:
            buf.append(char)
            buf.append(text[index + 1])
            index += 2
            continue
        if char == "$" and index + 1 < length and text[index + 1] in "({":
            opener = text[index + 1]
            closer = "}" if opener == "{" else ")"
            depth = 1
            cursor = index + 2
            inner_quote = None
            while cursor < length and depth:
                current = text[cursor]
                if inner_quote:
                    if current == "\\" and inner_quote == '"' and cursor + 1 < length:
                        cursor += 2
                        continue
                    if current == inner_quote:
                        inner_quote = None
                elif current in "'\"":
                    inner_quote = current
                elif current == opener:
                    depth += 1
                elif current == closer:
                    depth -= 1
                cursor += 1
            buf.append(text[index:cursor])
            index = cursor
            continue
        if char in "();|&\n":
            if char == "&" and ((index > 0 and text[index - 1] == ">")
                                or (index + 1 < length and text[index + 1] == ">")):
                # A redirection such as 2>&1 or &>file is not a background job.
                buf.append(char)
                index += 1
                continue
            flush()
            index += 1
            continue
        if char in "{}":
            previous = text[index - 1] if index else ""
            following = text[index + 1] if index + 1 < length else ""
            if ((not previous or previous.isspace() or previous in ";|&")
                    and (not following or following.isspace()
                         or following in ";|&")):
                # A brace group delimiter, not brace expansion in an argument.
                flush()
                index += 1
                continue
        buf.append(char)
        index += 1
    flush()
    return segments


def _rm_targets(segment: str) -> bool:
    """True when one ``rm`` invocation deletes a critical directory."""
    try:
        parts = shlex.split(segment, posix=True)
    except ValueError:
        parts = segment.split()
    if not parts:
        return False
    while parts and (_ARGV_ASSIGNMENT.match(parts[0])
                     or parts[0] in _SHELL_PREFIX_WORDS or parts[0] in {"(", "{"}):
        parts = parts[1:]
    if not parts:
        return False
    head = posixpath.basename(parts[0])
    if head in _SHELLS:
        for index, part in enumerate(parts[1:], 1):
            low = part.lower()
            if low == "-c" or (low.startswith("-") and not low.startswith("--")
                                and "c" in low[1:]):
                if index + 1 < len(parts):
                    return dangerous_shell_command(parts[index + 1])
                return False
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
    raw = str(command or "")
    if "$(" not in raw and "`" not in raw:
        return []
    text = _SINGLE_QUOTED.sub("''", raw)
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
    # A catastrophic command needs an eventual ``rm`` and cannot be built from
    # quoting, escapes or substitutions that this text does not contain.
    if "rm" not in text and not any(char in text for char in "'\"\\$`"):
        return False
    if any(_rm_targets(segment) for segment in shell_segments(text)):
        return True
    if "$(" not in text and "`" not in text:
        return False
    return any(dangerous_shell_command(body) for body in _command_substitutions(text))


def has_shell_substitution(command: str) -> bool:
    return bool(_SHELL_SUBSTITUTION.search(str(command or "")))


def _decide_detail(
    tool_type: str,
    arguments: dict,
    policy: dict,
) -> tuple[str, str, str]:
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
    # Commands an argv rule may inspect: code.verify's checks or the one command
    # string for shell/env tools.  Other tools never match an argv rule.
    argv_commands = (verify_commands if tool_type == "code.verify"
                     else [command] if shell and command else [])

    if ((shell and dangerous_shell_command(command))
            or any(dangerous_shell_command(item) for item in verify_commands)):
        return DENY, HARD_DENY_MESSAGE, "system"

    for rule in tool_rules.get("always_deny") or []:
        matched, pattern, invalid = _rule_matches(
            rule, values, commands=argv_commands, allow=False, rule_values=rule_values)
        if invalid:
            message = (INVALID_ARGV_MESSAGE.format(detail=pattern)
                       if _argv_tokens(rule) is not None
                       else INVALID_PATTERN_MESSAGE.format(pattern=pattern))
            return DENY, message, "system"
        if matched:
            return DENY, f"Blocked by the tool_permissions deny rule: {pattern}", "rule"

    confirm_match = ""
    for rule in tool_rules.get("always_confirm") or []:
        matched, pattern, invalid = _rule_matches(
            rule, values, commands=argv_commands, allow=False, rule_values=rule_values)
        if invalid:
            message = (INVALID_ARGV_MESSAGE.format(detail=pattern)
                       if _argv_tokens(rule) is not None
                       else INVALID_PATTERN_MESSAGE.format(pattern=pattern))
            return DENY, message, "system"
        if matched:
            confirm_match = pattern
            break

    allow_rules = list(tool_rules.get("always_allow") or [])
    allow_matched = False
    if (allow_rules and segment_values
            and not (uses_a_shell and has_shell_substitution(command))):
        allow_matched = True
        for value in segment_values:
            value_matched = False
            for rule in allow_rules:
                argv = _argv_tokens(rule)
                if argv is not None:
                    # An argv allow rule is evaluated against the whole command so
                    # a compound line cannot be split into separately matching parts.
                    problem = argv_rule_problem(argv, for_allow=True)
                    if problem:
                        continue
                    target = command if shell and command else value
                    if _argv_match_one(argv, target, allow=True,
                                       case_sensitive=_argv_rule_case(rule)):
                        value_matched = True
                        break
                else:
                    matched, pattern = _matches(rule, [value])
                    if matched:
                        value_matched = True
                        break
            if not value_matched:
                allow_matched = False
                break

    if confirm_match:
        return CONFIRM, f"Matches the confirmation rule: {confirm_match}", "rule"
    if allow_matched:
        decision = ALLOW
        source = "rule"
    else:
        tool_default = str(tool_rules.get("default") or "").strip().lower()
        decision = str(tool_default or policy.get("default") or ALLOW).strip().lower()
        if decision not in MODES:
            decision = ALLOW
        source = "policy" if tool_default in MODES else "default"

    if (uses_a_shell and decision != ALLOW and has_shell_substitution(command)):
        return DENY, SHELL_SUBSTITUTION_MESSAGE, "system"
    return decision, "", source


def _decide(
    tool_type: str,
    arguments: dict,
    policy: dict,
) -> tuple[str, str]:
    decision, reason, _source = _decide_detail(tool_type, arguments, policy)
    return decision, reason


def check_permission(tool_type: str, arguments: dict, policy=None) -> tuple[str, str]:
    """Return ``(allow|deny|confirm, reason)`` for one tool call."""
    return _decide(str(tool_type or ""), arguments if isinstance(arguments, dict) else {},
                   normalize_policy(policy))


def check_permission_detail(tool_type: str, arguments: dict, policy=None
                            ) -> tuple[str, str, str]:
    """Return ``(decision, reason, source)``; source is system/rule/policy/default."""
    return _decide_detail(str(tool_type or ""),
                          arguments if isinstance(arguments, dict) else {},
                          normalize_policy(policy))


__all__ = [
    "ALLOW", "CONFIRM", "DENY", "DEFAULT_POLICY", "HARD_DENY_MESSAGE",
    "MODES", "argv_rule_problem", "check_permission", "check_permission_detail",
    "dangerous_shell_command", "has_shell_substitution", "normalize_policy",
    "shell_segments",
]
