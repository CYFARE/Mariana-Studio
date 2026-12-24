"""Unified-diff parsing and hunk-level review for the IDE.

The IDE snapshots the file before the agent's first write and recomputes a
cumulative diff after each write.  The review panel accepts or reverts whole
files, and the inline editor can accept or revert one hunk.  Reverting a hunk
must be exact: the current file is matched against the new side of that hunk
before anything is replaced, so a later manual edit is never overwritten.

This module is pure: it has no filesystem, HTTP or model dependencies, which
makes the line arithmetic testable in isolation.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable

_HUNK = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)

# Word-level highlighting compares paired lines character by character.  A
# minified line can be huge, so skip the expensive comparison rather than block
# the review request; the row-level background still marks the whole line.
_MAX_WORD_DIFF_LINE = 4000
_MAX_WORD_SPANS = 4000


class HunkConflict(ValueError):
    """The file no longer matches the diff; reload before reviewing a hunk."""


def _format_range(start: int, stop: int) -> str:
    beginning = start + 1
    length = stop - start
    if length == 1:
        return str(beginning)
    if not length:
        beginning -= 1
    return f"{beginning},{length}"


def _grouped_opcodes(opcodes: list[tuple], n: int):
    """Group opcodes with ``n`` context lines, matching difflib's output."""
    if not opcodes:
        return
    codes = list(opcodes)
    if codes[0][0] == "equal":
        tag, i1, i2, j1, j2 = codes[0]
        codes[0] = (tag, max(i1, i2 - n), i2, max(j1, j2 - n), j2)
    if codes[-1][0] == "equal":
        tag, i1, i2, j1, j2 = codes[-1]
        codes[-1] = (tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n))
    nn = n + n
    group: list[tuple] = []
    for tag, i1, i2, j1, j2 in codes:
        if tag == "equal" and i2 - i1 > nn:
            group.append((tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n)))
            yield group
            group = []
            i1, j1 = max(i1, i2 - n), max(j1, j2 - n)
        group.append((tag, i1, i2, j1, j2))
    if group and not (len(group) == 1 and group[0][0] == "equal"):
        yield group


def unified_diff_lines(before: list[str], after: list[str], fromfile: str,
                       tofile: str, n: int = 3) -> str:
    """A unified diff without matching the unchanged prefix and suffix.

    ``difflib.unified_diff`` runs its quadratic-greedy matcher over the whole
    file.  Code edits usually change a few lines in a large file, so trim the
    identical line prefix and suffix first and match only the changed window;
    the output has the same unified format and line numbers.
    """
    if before == after:
        return ""
    limit = min(len(before), len(after))
    step = 256
    prefix = 0
    while (prefix + step <= limit
           and before[prefix:prefix + step] == after[prefix:prefix + step]):
        prefix += step
    while prefix < limit and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    remaining = limit - prefix
    while suffix + step <= remaining:
        if (before[len(before) - suffix - step:len(before) - suffix]
                != after[len(after) - suffix - step:len(after) - suffix]):
            break
        suffix += step
    while (suffix < remaining
           and before[len(before) - 1 - suffix] == after[len(after) - 1 - suffix]):
        suffix += 1
    old_end = len(before) - suffix
    new_end = len(after) - suffix
    opcodes: list[tuple] = []
    if prefix:
        opcodes.append(("equal", 0, prefix, 0, prefix))
    matcher = SequenceMatcher(None, before[prefix:old_end], after[prefix:new_end])
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        opcodes.append((tag, i1 + prefix, i2 + prefix, j1 + prefix, j2 + prefix))
    if suffix:
        opcodes.append(("equal", old_end, len(before), new_end, len(after)))
    output: list[str] = []
    started = False
    for group in _grouped_opcodes(opcodes, n):
        if not started:
            started = True
            output.append(f"--- {fromfile}\n")
            output.append(f"+++ {tofile}\n")
        first, last = group[0], group[-1]
        output.append(f"@@ -{_format_range(first[1], last[2])} "
                      f"+{_format_range(first[3], last[4])} @@\n")
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for line in before[i1:i2]:
                    output.append(" " + line)
                continue
            if tag in {"replace", "delete"}:
                for line in before[i1:i2]:
                    output.append("-" + line)
            if tag in {"replace", "insert"}:
                for line in after[j1:j2]:
                    output.append("+" + line)
    return "".join(output)


def parse_hunks(diff: str) -> list[dict]:
    """The hunks in one unified diff, in file order.

    Body lines are collected until the hunk's own line counts are exhausted.
    File headers can therefore only be skipped before the first hunk: a removed
    line whose text starts with ``--`` is ``--- ...`` in the diff and is a
    legitimate body line, not a ``--- a/file`` header.
    """
    hunks: list[dict] = []
    current: dict | None = None
    old_left = new_left = 0
    for line in str(diff or "").splitlines(keepends=True):
        match = _HUNK.match(line)
        if match:
            current = {
                "index": len(hunks),
                "header": line.rstrip("\r\n"),
                "old_start": int(match.group("old_start")),
                "old_count": int(match.group("old_count") or 1),
                "new_start": int(match.group("new_start")),
                "new_count": int(match.group("new_count") or 1),
                "lines": [],
            }
            hunks.append(current)
            old_left = current["old_count"]
            new_left = current["new_count"]
            continue
        if current is None:
            continue
        prefix = line[:1]
        if line.startswith("\\"):
            current["lines"].append(line)
            continue
        if prefix not in {" ", "+", "-"}:
            # A malformed or truncated body: stop collecting instead of
            # folding the next file header into this hunk.
            current = None
            old_left = new_left = 0
            continue
        current["lines"].append(line)
        if prefix in {" ", "-"}:
            old_left -= 1
        if prefix in {" ", "+"}:
            new_left -= 1
        if old_left <= 0 and new_left <= 0:
            current = None
            old_left = new_left = 0
    for hunk in hunks:
        hunk["added"] = _count(hunk["lines"], "+")
        hunk["removed"] = _count(hunk["lines"], "-")
    return hunks


def _count(lines: Iterable[str], prefix: str) -> int:
    return sum(1 for line in lines if line.startswith(prefix))


def hunk_summaries(diff: str) -> list[dict]:
    """JSON-safe hunk metadata for the review UI."""
    return [{
        "index": hunk["index"],
        "header": hunk["header"],
        "old_start": hunk["old_start"],
        "old_count": hunk["old_count"],
        "new_start": hunk["new_start"],
        "new_count": hunk["new_count"],
        "added": hunk["added"],
        "removed": hunk["removed"],
        "lines": hunk["lines"],
    } for hunk in parse_hunks(diff)]


def added_line_numbers(diff: str) -> list[int]:
    """One-based new-file line numbers for added lines, for inline decoration."""
    added: list[int] = []
    for hunk in parse_hunks(diff):
        line = hunk["new_start"]
        for item in hunk["lines"]:
            if item.startswith("+"):
                added.append(line)
                line += 1
            elif item.startswith(" "):
                line += 1
            # A removed line does not occupy a line in the new file.  The
            # "\\ No newline at end of file" marker occupies none either.
    return added


def removed_anchors(diff: str) -> list[int]:
    """New-file line numbers where removed text used to be.

    A removed line has no line in the new file, so the editor marks the line
    immediately after the removal (or the last line when the removal is at EOF).
    """
    anchors: list[int] = []
    for hunk in parse_hunks(diff):
        line = hunk["new_start"]
        for item in hunk["lines"]:
            if item.startswith("-"):
                anchors.append(max(1, line))
            elif item.startswith("+"):
                line += 1
            elif item.startswith(" "):
                line += 1
    return sorted(set(anchors))


def word_spans(diff: str) -> list[dict]:
    """Character spans of added text inside replaced lines.

    Each item is ``{"line": new_line, "start": start, "end": end}`` using a
    one-based new-file line number and zero-based character offsets.  Whole-line
    additions have no span because the editor already paints the whole row; only
    paired removed/added lines are compared, so the inline highlight covers just
    the rewritten words like a word-level diff.
    """
    spans: list[dict] = []
    for hunk in parse_hunks(diff):
        line = hunk["new_start"]
        items = hunk["lines"]
        index = 0
        while index < len(items) and len(spans) < _MAX_WORD_SPANS:
            item = items[index]
            if item.startswith(("-", "+")):
                old_lines: list[str] = []
                new_lines: list[str] = []
                start = line
                while index < len(items) and (
                    items[index].startswith(("-", "+")) or items[index].startswith("\\")
                ):
                    if items[index].startswith("-"):
                        old_lines.append(items[index][1:].rstrip("\r\n"))
                    elif items[index].startswith("+"):
                        new_lines.append(items[index][1:].rstrip("\r\n"))
                    index += 1
                for offset in range(min(len(old_lines), len(new_lines))):
                    old = old_lines[offset]
                    new = new_lines[offset]
                    if len(old) + len(new) > _MAX_WORD_DIFF_LINE:
                        continue
                    matcher = SequenceMatcher(None, old, new, autojunk=False)
                    new_line = start + offset
                    for tag, _old_start, _old_end, new_start, new_end in matcher.get_opcodes():
                        if tag in {"replace", "insert"} and new_end > new_start:
                            spans.append({"line": new_line, "start": new_start, "end": new_end})
                            if len(spans) >= _MAX_WORD_SPANS:
                                break
                    if len(spans) >= _MAX_WORD_SPANS:
                        break
                line += len(new_lines)
                continue
            if item.startswith(" "):
                line += 1
            index += 1
    return spans


def revert_hunks(current_text: str, diff: str, indices: Iterable[int]) -> str:
    """Reverse the selected hunks in ``current_text``.

    Hunks are applied from the bottom of the file upward so an earlier replacement
    cannot move a later hunk.  Every context/add line must still match; otherwise
    :class:`HunkConflict` is raised and the caller leaves the file untouched.
    """
    hunks = parse_hunks(diff)
    wanted = sorted({int(index) for index in indices}, reverse=True)
    if not wanted:
        return current_text
    if any(index < 0 or index >= len(hunks) for index in wanted):
        raise HunkConflict("That hunk is no longer in the diff; refresh the review")
    lines = str(current_text).splitlines(keepends=True)
    for index in wanted:
        hunk = hunks[index]
        new_side = [line[1:] for line in hunk["lines"] if line.startswith((" ", "+"))]
        old_side = [line[1:] for line in hunk["lines"] if line.startswith((" ", "-"))]
        start = _locate(lines, new_side, max(0, hunk["new_start"] - 1))
        lines[start:start + len(new_side)] = old_side
    return "".join(lines)


def _locate(lines: list[str], wanted: list[str], start: int) -> int:
    """The exact position of ``wanted`` near ``start``, or raise a conflict."""
    if not wanted:
        return min(max(0, start), len(lines))
    if lines[start:start + len(wanted)] == wanted:
        return start
    # Reviewing a hunk after a manual edit can shift every later line.  A
    # bounded search keeps that safe without accepting a fuzzy match.
    lower = max(0, start - 200)
    upper = min(len(lines), start + 200)
    for position in range(lower, upper + 1):
        if lines[position:position + len(wanted)] == wanted:
            return position
    raise HunkConflict(
        "The file changed after the agent; reload it before accepting or reverting "
        "this hunk"
    )
