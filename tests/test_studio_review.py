"""Unified-diff parsing and hunk-level review."""

from __future__ import annotations

import pytest

from mariana.studio import review as review_module
from mariana.studio.review import (
    HunkConflict, _locate, added_line_numbers, hunk_summaries, parse_hunks,
    removed_anchors, revert_hunks, unified_diff_lines, word_spans,
)

ORIGINAL = "alpha\nbeta\ngamma\ndelta\n"
CHANGED = "alpha\nBETA\ngamma\ndelta\nepsilon\n"


def diff_of(before: str, after: str) -> str:
    import difflib

    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="a/notes.txt", tofile="b/notes.txt", n=1,
    ))


def test_parse_hunks_reports_counts_and_lines():
    hunks = parse_hunks(diff_of(ORIGINAL, CHANGED))
    assert hunks and hunks[0]["new_start"] >= 1
    summaries = hunk_summaries(diff_of(ORIGINAL, CHANGED))
    assert summaries[0]["added"] >= 1 and summaries[0]["removed"] >= 1
    assert summaries[0]["lines"] and summaries[0]["header"].startswith("@@")


def test_reverting_every_hunk_restores_the_original():
    assert revert_hunks(CHANGED, diff_of(ORIGINAL, CHANGED), [0]) == ORIGINAL


def test_reverting_one_of_two_hunks_keeps_the_other_change():
    original = "one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\n"
    changed = "ONE\ntwo\nthree\nfour\nfive\nsix\nseven\nEIGHT\n"
    diff = diff_of(original, changed)
    hunks = parse_hunks(diff)
    assert len(hunks) == 2
    result = revert_hunks(changed, diff, [1])
    assert result.startswith("ONE\n")
    assert result.endswith("eight\n")
    assert "eight" in result and "EIGHT" not in result


def test_a_changed_file_is_rejected_instead_of_overwritten():
    diff = diff_of(ORIGINAL, CHANGED)
    with pytest.raises(HunkConflict, match="file changed"):
        revert_hunks(CHANGED.replace("alpha", "manual"), diff, [0])


def test_added_and_removed_line_hints_follow_the_new_file():
    diff = diff_of(ORIGINAL, CHANGED)
    added = added_line_numbers(diff)
    anchors = removed_anchors(diff)
    assert added and all(line >= 1 for line in added)
    assert anchors and all(line >= 1 for line in anchors)
    assert 2 in added  # BETA replaced beta on line 2


def test_word_spans_mark_only_changed_words_in_replaced_lines():
    diff = diff_of(ORIGINAL, CHANGED)
    spans = word_spans(diff)
    assert {"line": 2, "start": 0, "end": 4} in spans  # beta -> BETA
    assert all(span["line"] != 5 for span in spans)  # epsilon is a whole-line addition

    single = diff_of("return a - b\n", "return a + b\n")
    assert word_spans(single) == [{"line": 1, "start": 9, "end": 10}]


def test_a_hunk_at_the_search_margin_is_still_found():
    lines = ["unchanged\n"] * 200 + ["target\n"]
    assert _locate(lines, ["target\n"], 0) == 200


def test_content_lines_that_look_like_file_headers_are_parsed_and_reverted():
    original = "-- old comment\nkeep\n++ old tail\n"
    changed = "++ new comment\nkeep\n-- new tail\n"
    diff = diff_of(original, changed)
    hunks = parse_hunks(diff)
    assert len(hunks) == 1
    assert hunks[0]["removed"] == 2 and hunks[0]["added"] == 2
    summaries = hunk_summaries(diff)
    assert summaries[0]["removed"] == 2 and summaries[0]["added"] == 2
    assert added_line_numbers(diff) == [1, 3]
    assert revert_hunks(changed, diff, [0]) == original


def test_unified_diff_lines_matches_difflib_for_localized_edits():
    import difflib

    cases = [
        (["a\n"], ["a\n", "b\n"]),
        (["a\n", "b\n"], ["a\n"]),
        ([], ["one\n"]),
        ([f"line {index}\n" for index in range(50)],
         [f"line {index}\n" for index in range(50)][:10]
         + ["changed\n"]
         + [f"line {index}\n" for index in range(50)][11:]),
        ([f"row {index}\n" for index in range(400)],
         ["top\n"] + [f"row {index}\n" for index in range(400)]),
    ]
    for before, after in cases:
        expected = "".join(difflib.unified_diff(
            before, after, fromfile="a/x", tofile="b/x", n=3))
        assert unified_diff_lines(before, after, "a/x", "b/x", 3) == expected


def test_unified_diff_lines_matches_only_the_changed_window(monkeypatch):
    before = [f"line {index}\n" for index in range(10_000)]
    after = list(before)
    after[5_000] = "changed\n"
    sizes: list[tuple[int, int]] = []
    original = review_module.SequenceMatcher

    class RecordingMatcher(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            sizes.append((len(self.a), len(self.b)))

    monkeypatch.setattr(review_module, "SequenceMatcher", RecordingMatcher)
    diff = unified_diff_lines(before, after, "a/x", "b/x", 3)
    assert "-line 5000\n" in diff and "+changed\n" in diff
    # The matcher saw the trimmed window, not the 10,000-line file.
    assert sizes and max(width for pair in sizes for width in pair) < 100


def test_unified_diff_lines_roundtrips_through_hunk_reversion():
    import random

    rng = random.Random(7)
    for _ in range(60):
        before = [f"line {index}\n" for index in range(rng.randint(1, 120))]
        after = list(before)
        for _ in range(rng.randint(1, 4)):
            if after and rng.random() < 0.5:
                del after[rng.randrange(len(after))]
            else:
                after.insert(rng.randrange(len(after) + 1),
                             f"new {rng.randint(0, 20)}\n")
        if rng.random() < 0.4 and after:
            after[rng.randrange(len(after))] = "changed\n"
        diff = unified_diff_lines(before, after, "a/x", "b/x", 3)
        if not diff:
            assert before == after
            continue
        hunks = parse_hunks(diff)
        assert hunks
        assert revert_hunks("".join(after), diff,
                            [hunk["index"] for hunk in hunks]) == "".join(before)
