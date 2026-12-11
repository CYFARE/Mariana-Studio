"""Shared boundary helpers: bounded numbers, token digests and safe names."""

from __future__ import annotations

import hashlib

import pytest

from mariana.studio.errors import BadRequestError
from mariana.studio.validation import bounded_int, safe_name, token_digest


def test_bounded_int_defaults_and_clamps_every_malformed_shape():
    assert bounded_int(None, 7, 0, 10) == 7
    assert bounded_int("bad", 7, 0, 10) == 7
    assert bounded_int(10**100, 7, 0, 10) == 10
    assert bounded_int(-3, 7, 0, 10) == 0
    assert bounded_int(99, 7, 0, 10) == 10
    assert bounded_int(5, 7, 0, 10) == 5


def test_token_digest_is_stable_and_never_returns_the_token():
    digest = token_digest("member-token")
    assert digest == hashlib.sha256(b"member-token").hexdigest()
    assert digest != "member-token"
    assert token_digest(None) == hashlib.sha256(b"").hexdigest()


def test_safe_name_rejects_path_components():
    assert safe_name("notes.md") == "notes.md"
    with pytest.raises(BadRequestError, match="only letters"):
        safe_name("../notes.md")
    with pytest.raises(BadRequestError, match="only letters"):
        safe_name("")
