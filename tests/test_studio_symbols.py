"""Tests for the language-aware symbol helpers used by the IDE."""

from __future__ import annotations

from mariana.studio import symbols


PYTHON = '''"""Example module."""

import os
import sys
from typing import Any, Optional


class Greeter:
    """Say hello."""

    def greet(self, name: str) -> str:
        return f"Hello, {name}"


def build(name: Optional[str] = None) -> Any:
    greeter = Greeter()
    return greeter.greet(name or "world")


if os.name == "nt":
    def windows_only():
        return sys.platform
'''


def test_outline_finds_classes_methods_and_functions():
    rows = symbols.outline(PYTHON, "example.py")
    found = {(row["name"], row["kind"], row["line"]) for row in rows}
    assert ("Greeter", "class", 8) in found
    assert ("greet", "method", 11) in found
    assert ("build", "function", 15) in found
    assert any(row["name"] == "windows_only" for row in rows)
    greet = next(row for row in rows if row["name"] == "greet")
    assert greet["container"] == "Greeter"
    assert greet["end_line"] == 12


def test_definition_accepts_a_qualified_name_and_returns_a_snippet():
    entry = symbols.definition(PYTHON, "example.py", "Greeter.greet")
    assert entry and entry["line"] == 11
    excerpt = symbols.snippet(PYTHON, entry["line"], entry["end_line"])
    assert "def greet" in excerpt["text"]
    assert excerpt["text"].splitlines()[0].startswith("    11 |")


def test_definition_and_references_are_word_bounded():
    assert symbols.definition(PYTHON, "example.py", "build")["line"] == 15
    rows = symbols.references(PYTHON, "greet")
    assert [row["line"] for row in rows] == [11, 17]
    assert all("greet" in row["text"] for row in rows)


def test_generic_outline_covers_javascript_declarations():
    source = (
        "export function load(path) {}\n"
        "const save = async (value) => value;\n"
        "class Store {}\n"
    )
    rows = symbols.outline(source, "app.js")
    assert {(row["name"], row["kind"]) for row in rows} == {
        ("load", "function"), ("save", "function"), ("Store", "class"),
    }


def test_unused_imports_offer_removable_actions():
    actions = symbols.code_actions(PYTHON, "example.py")
    titles = {action["title"] for action in actions}
    assert "Remove unused import 'Optional'" not in titles
    assert "Remove unused import 'Any'" not in titles
    # Both os and sys are used only in the guarded function, so they stay.
    assert actions == []

    unused = "import os\nimport sys\n\nprint('hi')\n"
    actions = symbols.code_actions(unused, "small.py")
    assert len(actions) == 2
    action = next(item for item in actions if item["names"] == ["os"])
    updated, summary = symbols.apply_action(unused, action)
    assert updated.startswith("import sys\n")
    assert summary["removed"] == 1


def test_partial_import_line_is_edited_not_removed():
    source = "import os, sys\n\nprint(sys.version)\n"
    actions = symbols.code_actions(source, "partial.py")
    assert len(actions) == 1
    updated, _ = symbols.apply_action(source, actions[0])
    assert updated == "import sys\n\nprint(sys.version)\n"


def test_stale_actions_are_rejected():
    source = "import os\n\nprint('hi')\n"
    action = symbols.code_actions(source, "stale.py")[0]
    try:
        symbols.apply_action(source.replace("import os", "import os  # changed"), action)
    except ValueError as error:
        assert "fetch it again" in str(error)
    else:  # pragma: no cover - the assertion below reports the regression
        raise AssertionError("a stale quick fix was applied")


def test_dunder_all_keeps_imports_alive():
    source = "from .store import Store\n\n__all__ = ['Store']\n"
    assert symbols.code_actions(source, "exports.py") == []


def test_snippet_is_bounded_by_lines_and_characters():
    source = "\n".join(f"line {number}" for number in range(1, 300))
    excerpt = symbols.snippet(source, 1, 299, max_lines=10)
    assert excerpt["lines"] == 10
    assert excerpt["truncated"] is True
    assert excerpt["start_line"] == 1 and excerpt["end_line"] == 10
    narrow = symbols.snippet(source, 20, 30, max_chars=40)
    assert narrow["lines"] < 6


def test_outline_and_actions_are_cached_without_exposing_the_cache(monkeypatch):
    symbols.clear_symbol_cache()
    source = (
        "import os\nimport sys\n\nprint(sys.version)\n"
        + "# filler keeps this above the cache threshold\n" * 10
    )
    calls = {"outline": 0, "actions": 0}
    original_outline = symbols._python_outline
    original_actions = symbols._import_actions

    def counted_outline(body):
        calls["outline"] += 1
        return original_outline(body)

    def counted_actions(body, path):
        calls["actions"] += 1
        return original_actions(body, path)

    monkeypatch.setattr(symbols, "_python_outline", counted_outline)
    monkeypatch.setattr(symbols, "_import_actions", counted_actions)

    rows = symbols.outline(source, "cached.py")
    again = symbols.outline(source, "cached.py")
    assert again == rows and calls["outline"] == 1
    if rows:
        rows[0]["name"] = "mutated"
        assert symbols.outline(source, "cached.py")[0]["name"] != "mutated"

    actions = symbols.code_actions(source, "cached.py")
    repeated = symbols.code_actions(source, "cached.py")
    assert repeated == actions and calls["actions"] == 1
    symbols.outline(source + "\nprint('changed')\n", "cached.py")
    assert calls["outline"] == 2
    symbols.clear_symbol_cache()
