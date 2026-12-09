"""Language-aware symbol outline, definitions, references and quick fixes.

The IDE deliberately has no language-server dependency.  Python files are
parsed with :mod:`ast`, which gives exact definition ranges; other languages
use the same careful declaration patterns as the browser outline.  Every
function is bounded and returns plain dictionaries so the service layer can
put the result directly into a tool observation.
"""

from __future__ import annotations

import ast
import hashlib
import re
import threading
from collections import OrderedDict

MAX_SYMBOLS = 400
MAX_REFERENCES = 500
MAX_SNIPPET_LINES = 200
MAX_SNIPPET_CHARS = 12_000
MAX_TOKEN_CHARS = 400
# Parsing is the expensive part of outline/definition/code actions.  Cache the
# small result by file identity and content digest so typing or re-opening a
# file does not re-parse an unchanged buffer.  Only the result is retained; the
# source text itself never lives in this cache.
SYMBOL_CACHE_ENTRIES = 128
SYMBOL_CACHE_MIN_CHARS = 256
_SYMBOL_CACHE: "OrderedDict[tuple[str, bytes], object]" = OrderedDict()
_SYMBOL_LOCK = threading.Lock()

_PYTHON_SUFFIXES = {".py", ".pyi", ".pyw"}

_GENERIC_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*"
                r"([A-Za-z_$][\w$]*)"), "function"),
    (re.compile(r"^\s*(?:export\s+(?:default\s+)?)?class\s+([A-Za-z_$][\w$]*)"), "class"),
    (re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
                r"(?:async\s*)?(?:function\b|(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>)"), "function"),
    (re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][\w$]*)"), "type"),
    (re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(?:struct|interface)"), "type"),
    (re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+"
                r"([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|mod)\s+"
                r"([A-Za-z_]\w*)"), "type"),
    (re.compile(r"^\s*impl(?:\s*<[^>]*>)?\s+([A-Za-z_]\w*)"), "impl"),
    (re.compile(r"^\s*(?:[A-Za-z_]\w*\s+)*class\s+([A-Za-z_]\w*)"), "class"),
    (re.compile(r"^\s*def\s+(?:self\.)?([A-Za-z_]\w*[?!=]?)"), "function"),
    (re.compile(r"^\s*(?:class|module)\s+([A-Za-z_]\w*)"), "class"),
    (re.compile(r"^\s*(?:[A-Za-z_]\w*\s+)*function\s+([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^\s*(?:class|struct|union|enum|namespace)\s+([A-Za-z_]\w*)"), "type"),
    (re.compile(r"^\s*([A-Za-z_]\w*)\s*\(\s*\)\s*\{"), "function"),
)

_DEFINITION_HINT = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?|pub(?:\([^)]*\))?\s+|async\s+|static\s+|"
    r"public\s+|private\s+|protected\s+|def\s+|class\s+|function\s+|fn\s+|func\s+|"
    r"const\s+|let\s+|var\s+|type\s+|interface\s+|struct\s+|enum\s+|trait\s+|impl\s+)+"
    r"([A-Za-z_$][\w$]*)"
)


def _is_python(path: str) -> bool:
    return str(path or "").lower().endswith(tuple(_PYTHON_SUFFIXES))


def _cache_key(text: str, path: str) -> tuple[str, bytes]:
    return (str(path or ""), hashlib.blake2b(
        text.encode("utf-8", "replace"), digest_size=16).digest())


def _cached(key: tuple[str, bytes]):
    with _SYMBOL_LOCK:
        value = _SYMBOL_CACHE.get(key)
        if value is not None:
            _SYMBOL_CACHE.move_to_end(key)
        return value


def _cache(key: tuple[str, bytes], value) -> None:
    with _SYMBOL_LOCK:
        _SYMBOL_CACHE[key] = value
        _SYMBOL_CACHE.move_to_end(key)
        while len(_SYMBOL_CACHE) > SYMBOL_CACHE_ENTRIES:
            _SYMBOL_CACHE.popitem(last=False)


def clear_symbol_cache() -> None:
    """Drop cached outlines and quick fixes (tests and editor-side invalidation)."""
    with _SYMBOL_LOCK:
        _SYMBOL_CACHE.clear()


def _line_count(text: str) -> int:
    return max(1, text.count("\n") + (0 if text.endswith("\n") else 1))


def _bounded_symbol(name: str, kind: str, line: int, end_line: int,
                    container: str = "") -> dict:
    entry = {"name": str(name)[:200], "kind": kind,
             "line": max(1, int(line)), "end_line": max(int(line), int(end_line))}
    if container:
        entry["container"] = str(container)[:200]
    return entry


def _python_outline(text: str) -> list[dict]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    symbols: list[dict] = []

    def walk(node, class_stack: list[str]) -> None:
        for child in getattr(node, "body", []):
            if isinstance(child, ast.ClassDef):
                symbols.append(_bounded_symbol(
                    child.name, "class", child.lineno, getattr(child, "end_lineno", child.lineno)))
                walk(child, class_stack + [child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if class_stack else "function"
                symbols.append(_bounded_symbol(
                    child.name, kind, child.lineno, getattr(child, "end_lineno", child.lineno),
                    class_stack[-1] if class_stack else ""))
                walk(child, class_stack)
            elif isinstance(child, (ast.If, ast.Try, ast.With, ast.For, ast.While,
                                    ast.AsyncFor, ast.AsyncWith)):
                # Definitions inside a top-level branch are common (platform guards).
                walk(child, class_stack)
                for handler in getattr(child, "handlers", []) or []:
                    walk(handler, class_stack)
                for extra in getattr(child, "orelse", []) or []:
                    if isinstance(extra, ast.ClassDef):
                        symbols.append(_bounded_symbol(
                            extra.name, "class", extra.lineno,
                            getattr(extra, "end_lineno", extra.lineno)))
                    elif isinstance(extra, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(_bounded_symbol(
                            extra.name, "method" if class_stack else "function",
                            extra.lineno, getattr(extra, "end_lineno", extra.lineno),
                            class_stack[-1] if class_stack else ""))

    walk(tree, [])
    return symbols


def outline(text: str, path: str = "") -> list[dict]:
    """Declaration rows ordered by line: ``{name, kind, line, end_line, container?}``."""
    body = str(text or "")
    key = _cache_key(body, path) if len(body) >= SYMBOL_CACHE_MIN_CHARS else None
    if key is not None:
        cached = _cached(key)
        if cached is not None:
            return [dict(item) for item in cached]
    symbols = _python_outline(body) if _is_python(path) else []
    if not symbols:
        symbols = []
        for number, line in enumerate(body.splitlines(), 1):
            stripped = line.lstrip()
            if not stripped or stripped.startswith(("#", "//", "/*", "*", "<!--")):
                continue
            for pattern, kind in _GENERIC_PATTERNS:
                match = pattern.match(line)
                if match:
                    symbols.append(_bounded_symbol(match.group(1), kind, number, number))
                    break
            if len(symbols) >= MAX_SYMBOLS:
                break
    symbols.sort(key=lambda item: (item["line"], item["name"]))
    result = symbols[:MAX_SYMBOLS]
    if key is not None:
        _cache(key, tuple(dict(item) for item in result))
    return result


def snippet(text: str, start_line: int, end_line: int,
            max_lines: int = 80, max_chars: int = MAX_SNIPPET_CHARS) -> dict:
    """A bounded, line-numbered excerpt.  Line numbers are 1-based and inclusive."""
    lines = str(text or "").splitlines()
    total = len(lines)
    if total == 0:
        return {"start_line": 1, "end_line": 0, "lines": 0, "text": "",
                "truncated": False, "total_lines": 0}
    try:
        first = max(1, min(total, int(start_line or 1)))
        last = max(first, min(total, int(end_line or first)))
    except (TypeError, ValueError):
        first, last = 1, min(total, 1)
    wanted = last - first + 1
    if wanted > max_lines:
        last = first + max_lines - 1
    rendered: list[str] = []
    used = 0
    for number in range(first, last + 1):
        line = lines[number - 1]
        if len(line) > MAX_TOKEN_CHARS:
            line = line[:MAX_TOKEN_CHARS] + "…"
        row = f"{number:>6} | {line}"
        if used + len(row) > max_chars:
            break
        rendered.append(row)
        used += len(row) + 1
    reached = first + len(rendered) - 1
    return {
        "start_line": first, "end_line": reached, "lines": len(rendered),
        "text": "\n".join(rendered), "truncated": reached < last or last < end_line,
        "total_lines": total,
    }


def _match_definition(symbols: list[dict], name: str) -> dict | None:
    wanted = str(name or "").strip()
    if not wanted:
        return None
    parts = [part for part in wanted.split(".") if part]
    if len(parts) > 1:
        container, leaf = parts[-2], parts[-1]
        for symbol in symbols:
            if symbol["name"] == leaf and symbol.get("container") == container:
                return symbol
    for symbol in symbols:
        if symbol["name"] == wanted:
            return symbol
    if len(parts) > 1:
        for symbol in symbols:
            if symbol["name"] == parts[-1]:
                return symbol
    return None


def definition(text: str, path: str, name: str) -> dict | None:
    """The declaration for ``name`` (``Class.method`` is accepted)."""
    body = str(text or "")
    symbols = outline(body, path)
    found = _match_definition(symbols, name)
    if found is not None:
        return {**found, "path": str(path or "")}
    wanted = str(name or "").strip().split(".")[-1]
    if not wanted:
        return None
    token = re.escape(wanted)
    pattern = re.compile(
        rf"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|fn|func|struct|enum|"
        rf"trait|interface|type|const|let|var)\s+{token}\b|"
        rf"^\s*{token}\s*[=:]\s*", re.MULTILINE)
    match = pattern.search(body)
    if match is None:
        return None
    line = body.count("\n", 0, match.start()) + 1
    return {"name": wanted, "kind": "definition", "line": line, "end_line": line,
            "path": str(path or "")}


def references(text: str, name: str, limit: int = 200) -> list[dict]:
    """Word-boundary occurrences with a short code excerpt."""
    wanted = str(name or "").strip().split(".")[-1]
    if not wanted:
        return []
    try:
        pattern = re.compile(rf"(?<![\w$]){re.escape(wanted)}(?![\w$])")
    except re.error:
        return []
    capped = max(1, min(MAX_REFERENCES, int(limit or 200)))
    rows: list[dict] = []
    for number, line in enumerate(str(text or "").splitlines(), 1):
        for match in pattern.finditer(line):
            rows.append({
                "line": number, "column": match.start() + 1,
                "text": line.strip()[:MAX_TOKEN_CHARS],
            })
            if len(rows) >= capped:
                return rows
    return rows


def _comment_suffix(line: str) -> tuple[str, str]:
    """Split a line at a trailing ``#`` comment so an edit keeps it."""
    in_string = ""
    for index, char in enumerate(line):
        if in_string:
            if char == in_string and (index == 0 or line[index - 1] != "\\"):
                in_string = ""
        elif char in {"'", '"'}:
            in_string = char
        elif char == "#":
            return line[:index].rstrip(), line[index:]
    return line.rstrip(), ""


def _split_items(value: str) -> list[str]:
    items: list[str] = []
    current = ""
    depth = 0
    for char in value:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            items.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        items.append(current.strip())
    return items


def _bound_name(item: str) -> str:
    parts = item.split()
    if len(parts) >= 3 and parts[-2] == "as":
        return parts[-1]
    return parts[0].split(".")[0] if parts else ""


def _remove_alias(line: str, name: str) -> str | None:
    code, comment = _comment_suffix(line)
    match = re.match(r"^(\s*)(import|from)\s+(.*)$", code)
    if match is None:
        return None
    indent, keyword, rest = match.groups()
    prefix = f"{indent}{keyword} "
    if keyword == "from":
        split = re.match(r"^(\S+)\s+import\s+(.*)$", rest)
        if split is None:
            return None
        prefix = f"{indent}from {split.group(1)} import "
        items_text = split.group(2)
    else:
        items_text = rest
    wrapped = items_text.startswith("(") and items_text.endswith(")")
    if wrapped:
        items_text = items_text[1:-1]
    items = _split_items(items_text)
    kept = [item for item in items if _bound_name(item) != name]
    if len(kept) == len(items):
        return None
    if not kept:
        return ""
    body = ", ".join(kept)
    if wrapped:
        body = f"({body})"
    return f"{prefix}{body}{('  ' + comment) if comment else ''}"


def _import_actions(text: str, path: str) -> list[dict]:
    """Safe "remove this unused import" fixes for Python files."""
    if not _is_python(path):
        return []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    lines = text.splitlines()
    used: set[str] = set()
    exported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and node.value.isidentifier():
            # String annotations are names too; keeping a used import is safe.
            used.add(node.value)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    for item in getattr(node.value, "elts", []) or []:
                        if isinstance(item, ast.Constant) and isinstance(item.value, str):
                            exported.add(item.value)
    used |= exported
    actions: list[dict] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        start = getattr(node, "lineno", 0)
        end = getattr(node, "end_lineno", start)
        names = [(alias.asname or (alias.name.split(".")[0] if isinstance(node, ast.Import)
                  else alias.name)) for alias in node.names]
        if not names or any(name == "*" for name in names):
            continue
        unused = [name for name in names if name not in used]
        if not unused:
            continue
        multi_line = end > start
        if multi_line:
            if len(unused) != len(names):
                continue  # a partial edit of a parenthesised import is not safe here
            old = "\n".join(lines[start - 1:end])
            actions.append({
                "id": f"unused-import:{start}:{unused[0]}", "kind": "quickfix",
                "title": (f"Remove unused import {', '.join(unused)}" if len(unused) > 1
                          else f"Remove unused import '{unused[0]}'"),
                "path": path, "line": start, "end_line": end,
                "old": old, "new": "", "names": unused,
            })
            continue
        line = lines[start - 1] if 0 < start <= len(lines) else ""
        for name in unused:
            new = _remove_alias(line, name)
            if new is None:
                continue
            actions.append({
                "id": f"unused-import:{start}:{name}", "kind": "quickfix",
                "title": f"Remove unused import '{name}'", "path": path,
                "line": start, "end_line": start, "old": line, "new": new,
                "names": [name],
            })
    unique: dict[str, dict] = {}
    for action in actions:
        unique.setdefault(action["id"], action)
    return list(unique.values())


def code_actions(text: str, path: str) -> list[dict]:
    """Bounded quick fixes that this module can apply without a language server."""
    body = str(text or "")
    key = _cache_key(body, f"actions:{path}") if len(body) >= SYMBOL_CACHE_MIN_CHARS else None
    if key is not None:
        cached = _cached(key)
        if cached is not None:
            return [dict(item) for item in cached]
    actions = _import_actions(body, path)[:40]
    if key is not None:
        _cache(key, tuple(dict(item) for item in actions))
    return actions


def apply_action(text: str, action: dict) -> tuple[str, dict]:
    """Apply one quick fix after checking the target line still matches.

    Returns ``(new_text, summary)``.  A stale action raises :class:`ValueError`
    so the caller can ask the model to fetch the actions again.
    """
    body = str(text or "")
    if not isinstance(action, dict):
        raise ValueError("Choose a code action from get_code_actions")
    old = str(action.get("old") or "")
    new = str(action.get("new") or "")
    start = int(action.get("line") or 0)
    end = int(action.get("end_line") or start)
    lines = body.splitlines(keepends=True)
    if start < 1 or end < start or end > len(lines):
        raise ValueError("That code action no longer matches the file; fetch it again")
    current = "".join(lines[start - 1:end])
    current_plain = current[:-1] if current.endswith("\n") else current
    if current_plain != old:
        raise ValueError("The file changed after that action was offered; fetch it again")
    replacement = (new + "\n") if new else ""
    updated = "".join(lines[:start - 1]) + replacement + "".join(lines[end:])
    return updated, {
        "applied": str(action.get("title") or "Quick fix")[:200],
        "line": start, "end_line": end,
        "removed": len(current.splitlines()), "added": len(replacement.splitlines()),
    }


__all__ = [
    "MAX_REFERENCES", "MAX_SNIPPET_CHARS", "MAX_SNIPPET_LINES", "MAX_SYMBOLS",
    "apply_action", "clear_symbol_cache", "code_actions", "definition", "outline",
    "references", "snippet",
]
