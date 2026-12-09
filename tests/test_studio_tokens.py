"""Token estimates shared by the IDE context meter and the server budget."""

from __future__ import annotations

import math

from mariana.studio.tokens import estimate_tokens, message_tokens, utf8_length


def test_empty_text_costs_nothing():
    assert utf8_length("") == 0
    assert estimate_tokens("") == 0
    assert message_tokens([]) == 0


def test_byte_models_count_utf8_bytes_exactly():
    assert utf8_length("hello") == 5
    assert utf8_length("héllo") == 6
    assert estimate_tokens("héllo", "bytes") == 6


def test_token_models_use_a_positive_heuristic():
    assert estimate_tokens("hello world") == 3
    assert estimate_tokens("你好世界") == 3
    assert estimate_tokens("你好世界", "bytes") == 12
    # More text never lowers the estimate.
    assert estimate_tokens("a" * 4_000) > estimate_tokens("a" * 400)


def test_message_overhead_is_counted_per_message():
    assert message_tokens(["abcd"]) == estimate_tokens("abcd") + 4
    assert message_tokens(["abcd", "efgh"]) == 10


def test_ascii_and_mixed_text_keep_the_reference_estimate():
    def reference(value):
        ascii_chars = sum(ord(char) < 128 for char in value)
        wide_chars = len(value) - ascii_chars
        return max(1, math.ceil(ascii_chars / 4 + wide_chars / 1.6))

    for sample in ("plain ascii source code\n" * 5, "mixed héllo 你好 🙂\n" * 5,
                   "\u2603" * 4):
        assert estimate_tokens(sample) == reference(sample)
