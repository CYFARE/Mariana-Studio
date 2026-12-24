"""Sandboxed coding abilities: atomic edits, search, tree and diagnostics."""

from __future__ import annotations

import http.client
import hashlib
import io
import json
import os
import shlex
import shutil
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import types
import urllib.request
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mariana.agents.aml import ExpressionError
from mariana.agents.tools import (
    ToolError,
    _GuardedRedirectHandler,
    _capture_stream,
    _guarded_connection,
    _private_address,
    execute_ability,
    format_tool_inputs,
    json_safe,
    missing_required_arguments,
    normalise_tool_arguments,
    resolve_tool_id,
    tool_failure_hint,
    tool_write_targets,
    vision_configuration,
    visual_environment,
)
from tests.helpers import mock_provider, serving


def run(tmp_path: Path, ability_type: str, payload=None, **config):
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    return execute_ability(
        {"id": "probe", "type": ability_type, "config": config}, payload or {},
        {"agent": {"id": "test"}}, tmp_path, files_root=project,
    )


def test_a_permission_denial_is_not_reported_as_a_path_problem():
    hint = tool_failure_hint(
        "shell.exec", "Blocked by the built-in safety rule: recursive deletion")
    assert "safety" in hint and "manually" in hint
    hint = tool_failure_hint(
        "file.read", "file.read is denied by the tool permission policy")
    assert "permission policy" in hint and "retry" in hint
    assert "path or operation" not in hint
    hint = tool_failure_hint(
        "shell.exec", "This client cannot ask for permission; set the tool to allow")
    assert "cannot prompt" in hint and "retry" in hint


def test_file_root_override_edits_atomically_and_refuses_ambiguity(tmp_path):
    run(tmp_path, "file.write", {"path": "notes.txt", "content": "alpha\nbeta\nalpha\n"})
    project = tmp_path / "project"
    assert (project / "notes.txt").read_text() == "alpha\nbeta\nalpha\n"

    with pytest.raises(ToolError, match="occurs 2 times"):
        run(tmp_path, "file.edit", {"path": "notes.txt", "old": "alpha", "new": "gamma"})
    result = run(tmp_path, "file.edit", {
        "path": "notes.txt", "old": "beta", "new": "delta",
    })
    assert result["changed"] is True and result["replacements"] == 1
    assert "delta" in (project / "notes.txt").read_text()

    with pytest.raises(ToolError, match="not found"):
        run(tmp_path, "file.edit", {"path": "notes.txt", "old": "missing", "new": "x"})
    with pytest.raises(ToolError, match="inside"):
        run(tmp_path, "file.read", {"path": "../outside.txt"})


def test_file_edit_preserves_a_utf8_bom_and_matches_the_visible_text(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    path = project / "bom.py"
    path.write_bytes(b"\xef\xbb\xbfvalue = 1\n")
    read = run(tmp_path, "file.read", {"path": "bom.py"})
    assert read["content"] == "value = 1\n"
    edited = run(tmp_path, "file.edit", {
        "path": "bom.py", "old": "value = 1", "new": "value = 2",
        "expected_sha256": read["sha256"],
    })
    assert edited["changed"] is True
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert path.read_text(encoding="utf-8-sig") == "value = 2\n"


def test_file_edit_refuses_to_corrupt_non_utf8_bytes(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    path = project / "latin1.txt"
    path.write_bytes(b"caf\xe9\n")

    with pytest.raises(ToolError, match="not UTF-8"):
        run(tmp_path, "file.edit", {"path": "latin1.txt", "old": "caf", "new": "tea"})
    assert path.read_bytes() == b"caf\xe9\n"


def test_file_read_reports_the_last_included_line_and_the_continuation(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "long.py").write_text(
        "".join(f"value_{index} = {index}  # " + "x" * 80 + "\n" for index in range(1, 201)),
        encoding="utf-8",
    )

    first = run(tmp_path, "file.read", {"path": "long.py"})
    assert first["start_line"] == 1 and first["total_lines"] == 200
    assert first["end_line"] == first["content"].count("\n")
    assert first["end_line"] < 200 and first["truncated"] is True
    assert first["next_start_line"] == first["end_line"] + 1

    second = run(tmp_path, "file.read", {
        "path": "long.py", "start_line": first["next_start_line"],
    })
    assert second["start_line"] == first["next_start_line"]
    assert second["end_line"] >= second["start_line"]
    assert second["content"].startswith(f"value_{second['start_line']} = ")


def test_file_read_handles_empty_files_and_past_the_end_starts(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "empty.txt").write_text("", encoding="utf-8")
    (project / "short.txt").write_text("one\ntwo\n", encoding="utf-8")

    empty = run(tmp_path, "file.read", {"path": "empty.txt"})
    assert empty["content"] == "" and empty["total_lines"] == 0
    assert empty["start_line"] == 1 and empty["end_line"] == 0

    past = run(tmp_path, "file.read", {"path": "short.txt", "start_line": 99})
    assert past["content"] == "" and past["total_lines"] == 2
    assert past["start_line"] == 99 and "past the end" in past["hint"]


def test_file_read_decodes_utf16_text_and_keeps_a_stable_hash(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    path = project / "notes.txt"
    path.write_text("hello\nworld\n", encoding="utf-16")

    result = run(tmp_path, "file.read", {"path": "notes.txt"})
    assert result["content"] == "hello\nworld\n"
    assert "binary" not in result and len(result["sha256"]) == 64

    inspected = run(tmp_path, "file.inspect", {"path": "notes.txt"})
    assert inspected["encoding"].startswith("utf-16")
    assert inspected["preview"].startswith("hello")


def test_file_inspect_handles_an_empty_csv(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "empty.csv").write_text("", encoding="utf-8")
    result = run(tmp_path, "file.inspect", {"path": "empty.csv"})
    assert result["kind"] == "data"
    assert result["structured"]["columns"] == []
    assert result["structured"]["rows_sampled"] == 0


def test_infinite_numeric_arguments_fall_back_instead_of_crashing(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.txt").write_text("needle\n", encoding="utf-8")
    read = run(tmp_path, "file.read", {
        "path": "a.txt", "start_line": float("inf"), "end_line": float("inf"),
    })
    assert read["content"] == "needle\n" and read["start_line"] == 1
    listed = run(tmp_path, "file.list", {"max_entries": float("inf")})
    assert [item["path"] for item in listed["entries"]] == ["a.txt"]


def test_file_read_marks_one_line_that_exceeds_the_character_budget(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "minified.js").write_text("x" * 5_000 + "\n", encoding="utf-8")

    result = run(tmp_path, "file.read", {"path": "minified.js"})
    assert result["content_cut_midline"] is True
    assert len(result["content"]) < 5_000
    assert result["end_line"] == 1 and "next_start_line" not in result
    assert "hint" in result


def test_search_tree_and_manifest_are_scoped(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".mariana-ide.json").write_text('{"name": "private"}\n', encoding="utf-8")
    (project / "src").mkdir()
    (project / "src" / "app.py").write_text("import os\n\nprint('needle')\n", encoding="utf-8")
    (project / "node_modules").mkdir()
    (project / "node_modules" / "dep.js").write_text("needle\n", encoding="utf-8")

    found = run(tmp_path, "file.search", {"query": "needle", "regex": False})
    assert [match["path"] for match in found["matches"]] == ["src/app.py"]
    tree = run(tmp_path, "file.tree", {})
    paths = {entry["path"] for entry in tree["entries"]}
    assert "src/app.py" in paths and "node_modules" not in paths
    assert ".mariana-ide.json" not in paths


def test_diagnostics_reports_python_and_json_problems(tmp_path):
    run(tmp_path, "file.write", {"path": "ok.py", "content": "def add(a, b):\n    return a + b\n"})
    run(tmp_path, "file.write", {"path": "bad.py", "content": "def broken(:\n    pass\n"})
    run(tmp_path, "file.write", {"path": "data.json", "content": '{"a": 1,}\n'})
    report = run(tmp_path, "code.diagnostics", {})
    assert report["ok"] is False and report["files_checked"] == 3
    rules = {(issue["path"], issue["rule"]) for issue in report["issues"]}
    assert ("bad.py", "syntax") in rules and ("data.json", "json") in rules
    assert all(issue["line"] >= 1 for issue in report["issues"])


def test_diagnostics_reuses_unmodified_file_results(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    calls = {"count": 0}
    original = tools_module._pyflakes_issues

    def counted(text, relative):
        calls["count"] += 1
        return original(text, relative)

    monkeypatch.setattr(tools_module, "_pyflakes_issues", counted)
    marker = f"# cache marker {tmp_path.name}\n"
    project = tmp_path / "project"
    project.mkdir()
    source = project / "app.py"
    source.write_text(marker + "import os\n\nprint(os.name)\n", encoding="utf-8")

    first = run(tmp_path, "code.diagnostics", {})
    second = run(tmp_path, "code.diagnostics", {})
    assert first == second and calls["count"] == 1

    source.write_text(marker + "import os\nimport sys\n\nprint(sys.version)\n",
                      encoding="utf-8")
    changed = run(tmp_path, "code.diagnostics", {})
    assert calls["count"] == 2 and changed["files_checked"] == 1


def test_diagnose_text_reuses_its_parse_for_pyflakes(tmp_path):
    from mariana.agents import tools as tools_module

    source = (
        "from __future__ import annotations\n"
        "import os\n"
        "type Alias[T] = list[T]\n"
        "def f(a: int, b: 'Missing') -> 'AlsoMissing':\n"
        "    return a\n"
        "class Box[T]:\n"
        "    def get(self) -> T:\n"
        "        return self.value\n"
        "def pick[T: Bounded](x: T) -> T:\n"
        "    return x\n"
        "handle = lambda x, y=1: x + z\n"
    )
    direct = tools_module._pyflakes_issues(source, "sample.py")
    diagnosed = tools_module._diagnose_text(source, "sample.py", ".py")
    assert diagnosed == direct
    messages = "\n".join(issue["message"] for issue in diagnosed)
    assert "'os' imported but unused" in messages
    assert "undefined name 'Missing'" in messages
    assert "undefined name 'Bounded'" in messages
    assert "undefined name 'z'" in messages

    broken = "def broken(:\n    pass\n"
    assert (tools_module._diagnose_text(broken, "bad.py", ".py")
            == tools_module._syntax_issues(broken, "bad.py", ".py"))


def test_pyflakes_reuses_one_annotation_wrapper_between_checks(monkeypatch):
    import functools

    from mariana.agents import tools as tools_module

    source = (
        "import os\n\n"
        "def annotated(value: int) -> int:\n"
        "    return value\n"
    )
    warm = tools_module._pyflakes_issues(source, "annotated.py")
    assert any("os" in issue["message"] for issue in warm)
    calls: list[str] = []
    original = functools.update_wrapper

    def counted(wrapper, wrapped, *args, **kwargs):
        calls.append(getattr(wrapped, "__name__", ""))
        return original(wrapper, wrapped, *args, **kwargs)

    monkeypatch.setattr(functools, "update_wrapper", counted)
    issues = tools_module._pyflakes_issues(source, "annotated.py")
    assert issues == warm
    # pyflakes used to rebuild a functools.wraps wrapper for every annotation;
    # that per-annotation function attribute write is what livelocked the
    # free-threaded interpreter when several agents checked files at once.
    assert calls == []

    results: dict[int, list[dict]] = {}

    def worker(index: int) -> None:
        text = f"import unused_{index}\n\ndef fn_{index}():\n    return {index}\n"
        results[index] = tools_module._pyflakes_issues(text, f"file_{index}.py")

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(results) == 4
    for index, issues_for_file in results.items():
        assert any(f"unused_{index}" in issue["message"]
                   for issue in issues_for_file), issues_for_file


def test_incremental_python_syntax_reparses_only_the_edited_blocks(monkeypatch):
    from mariana.agents import tools as tools_module

    def block(index: int) -> str:
        return (
            f"def function_{index:06d}(value):\n"
            f"    total = value + {index}\n"
            f"    return total\n\n"
        )

    source = '"""Big module."""\n' + "".join(block(i) for i in range(400))
    key = f"incremental-syntax-{id(source)}"
    assert tools_module.quick_diagnostic_issues(key, "big.py", source, ".py") == []

    slices: list[int] = []
    original = tools_module._compile_and_spans

    def counted(text, relative, line_offset=0):
        slices.append(len(text))
        return original(text, relative, line_offset)

    monkeypatch.setattr(tools_module, "_compile_and_spans", counted)
    edited = source.replace("    total = value + 123\n",
                            "    total = value * 2 + 123\n", 1)
    assert edited != source
    assert tools_module.quick_diagnostic_issues(key, "big.py", edited, ".py") == []
    assert slices and max(slices) < len(source) // 4

    broken = edited.replace("    total = value * 2 + 123\n",
                            "    total = value * 2 +\n", 1)
    issues = tools_module.quick_diagnostic_issues(key, "big.py", broken, ".py")
    expected_line = broken.splitlines().index("    total = value * 2 +") + 1
    assert issues and issues[0]["rule"] == "syntax"
    assert issues[0]["line"] == expected_line
    assert issues[0]["path"] == "big.py"

    assert tools_module.quick_diagnostic_issues(key, "big.py", edited, ".py") == []
    # Structural edits: inserting, decorating, deleting and indenting blocks all
    # move the top-level spans; the incremental result must match a full parse.
    variants = [
        "def added(x):\n    return x\n\n" + edited,
        edited.replace("def function_000010(value):",
                       "@staticmethod\ndef function_000010(value):", 1),
        edited.replace("def function_000020(value):\n"
                       "    total = value + 20\n"
                       "    return total\n\n", "", 1),
        "if True:\n" + "".join(
            "    " + line + "\n" for line in
            block(7).rstrip("\n").split("\n")) + "\n" + edited,
        edited + "# trailing comment\n",
    ]
    import ast

    for candidate in variants:
        assert tools_module.quick_diagnostic_issues(
            key, "big.py", candidate, ".py") == []
        entry = tools_module._SYNTAX_CACHE[key]
        assert entry[0] == candidate
        assert entry[1] == tools_module._top_level_spans(ast.parse(candidate))


def test_incremental_python_syntax_matches_full_compile_on_mutations():
    import random

    from mariana.agents import tools as tools_module

    template = (
        '"""Module."""\nimport os\nimport sys\n\nCONSTANT = 1\n\n'
        "@staticmethod\n"
        "def decorated(value):\n    return value\n\n"
        "class Widget:\n"
        "    def render(self, text):\n        return text\n\n"
        "def helper(a, b=2):\n"
        "    total = a + b\n"
        "    if total > 10:\n        return total\n"
        "    return 0\n"
    )
    rng = random.Random(2026)
    key = "incremental-mutations"
    assert tools_module.quick_diagnostic_issues(key, "m.py", template, ".py") == []
    for _ in range(80):
        lines = template.splitlines(keepends=True)
        for _ in range(rng.randint(1, 2)):
            position = rng.randrange(len(lines))
            choice = rng.choice(["insert", "delete", "replace", "indent", "dedent"])
            if choice == "insert":
                lines[position:position] = rng.choice([
                    ["@staticmethod\n"], ["def added(x):\n", "    return x\n"],
                    ["    # comment\n"], ["\n"], ["return 1\n"],
                    ["if True:\n"], ["    return 1\n"],
                ])
            elif choice == "delete":
                del lines[position]
            elif choice == "replace":
                lines[position] = rng.choice([
                    "    return value + 1\n", "def broken(:\n",
                    "    return 2\n", "if True:\n", "@property\n", "    x = 2\n",
                ])
            elif choice == "indent":
                lines[position] = "    " + lines[position]
            elif lines[position].startswith("    "):
                lines[position] = lines[position][4:]
        candidate = "".join(lines)
        try:
            compile(candidate, "m.py", "exec")
            invalid = False
        except SyntaxError:
            invalid = True
        issues = tools_module.quick_diagnostic_issues(key, "m.py", candidate, ".py")
        assert bool(issues) == invalid
        if invalid:
            # Leave the cache on the template for a deterministic next step.
            assert tools_module.quick_diagnostic_issues(
                key, "m.py", template, ".py") == []


def test_quick_diagnostic_issues_skip_pyflakes_for_large_python():
    from mariana.agents import tools as tools_module

    source = "import os\n\ndef f():\n    return 1\n"
    assert tools_module._diagnose_text(source, "a.py", ".py")
    assert tools_module.quick_diagnostic_issues("quick-key", "a.py", source, ".py") == []
    assert tools_module.quick_diagnostic_issues("quick-key", "a.py", "def broken(:\n", ".py")


def test_python_semantic_validator_matches_the_compiler():
    import ast

    from mariana.agents import tools as tools_module

    valid = [
        'from __future__ import annotations\nx = 1\n',
        '"""doc"""\nfrom __future__ import annotations\n',
        'def f(x):\n    return x\n',
        'async def f():\n    yield 1\n',
        'async def f():\n    yield 1\n    return\n',
        '(await x for x in y)\n',
        '(x async for x in y)\n',
        'x: (await y for y in z)\n',
        'x: (lambda: (y := 1))\n',
        'x: [y := z for _ in w]\n',
        'x: [y for y in z if (w := q)]\n',
        'def f[T](T): pass\n',
        'class C[T]:\n    type X = T\n',
        'type X = lambda: (y := z)\n',
        'type X = [lambda: (y := 1) for _ in w]\n',
        '[*x]\n',
        '{*x}\n',
        'f(*x)\n',
        'a[*x]\n',
        'class A(*b): pass\n',
        'match v:\n    case [a] | [a]: pass\n',
        'match v:\n    case {A.x: 1, A.x: 2}: pass\n',
        'match v:\n    case C(a=x, b=y): pass\n',
        '[(x := 1) for y in w]\n',
        '[lambda: (y := 1) for y in w]\n',
        'def f():\n    global x\n    global x\n',
        'def f():\n    x = 1\n    def g():\n        nonlocal x\n        nonlocal x\n',
        'def f():\n    global x\n    def h(): pass\n    global x\n',
        'def f():\n    try: pass\n    except* E:\n        for x in y:\n            break\n',
        'def f():\n    try: pass\n    except* E:\n        def g():\n            return 1\n',
        'def f():\n    x = 1\n    class A:\n        nonlocal x\n        x = 2\n',
    ]
    if sys.version_info < (3, 11):
        for newer in ('a[*x]\n', 'def f():\n    try: pass\n    except* E:\n'
                      '        for x in y:\n            break\n',
                      'def f():\n    try: pass\n    except* E:\n'
                      '        def g():\n            return 1\n'):
            valid.remove(newer)
    if sys.version_info < (3, 12):
        for newer in ('def f[T](T): pass\n', 'class C[T]:\n    type X = T\n',
                      'type X = lambda: (y := z)\n',
                      'type X = [lambda: (y := 1) for _ in w]\n'):
            valid.remove(newer)
    if sys.version_info >= (3, 13):
        valid.append('def f[T = __debug__](): pass\n')

    invalid = [
        'return 1\n',
        'class A:\n    return 1\n',
        'yield 1\n',
        'yield from x\n',
        'await f()\n',
        'def f():\n    await x\n',
        'def f():\n    async with x: pass\n',
        'def f():\n    async for x in y: pass\n',
        '[x async for x in y]\n',
        '[await x for x in y]\n',
        'break\n',
        'continue\n',
        'for x in y:\n    class A:\n        break\n',
        'for x in y:\n    def f():\n        break\n',
        'nonlocal x\n',
        'def f():\n    nonlocal x\n',
        'def f(x):\n    global x\n',
        'def f():\n    x = 1\n    global x\n',
        'def f():\n    print(x)\n    global x\n',
        'def f():\n    x: int\n    global x\n',
        'def f(a, a): pass\n',
        'def f(a, /, a): pass\n',
        'def f():\n    from x import *\n',
        'class A:\n    from x import *\n',
        'x = 1\nfrom __future__ import annotations\n',
        'if True:\n    from __future__ import annotations\n',
        'def f():\n    from __future__ import annotations\n',
        'from __future__ import nope\n',
        '__debug__ = 1\n',
        'del __debug__\n',
        'for __debug__ in x: pass\n',
        'def f(__debug__): pass\n',
        'x: await f()\n',
        'def f():\n    x: (yield 1)\n',
        'async def f():\n    yield 1\n    return 2\n',
        'async def f():\n    yield from x\n',
        'def f():\n    x = 1\n    def g():\n        nonlocal x\n        global x\n',
        'def f():\n    x = 1\n    def g():\n        global x\n        nonlocal x\n',
        'def f():\n    x += 1\n    global x\n',
        'def f():\n    return *x\n',
        'def f():\n    yield *x\n',
        '*x\n',
        'a = *x\n',
        'a += *x\n',
        'for a in *x: pass\n',
        'del *x\n',
        'x: (y := 1)\n',
        'def f(x: (y := 1)): pass\n',
        '[x for x in (y := z)]\n',
        'x: [y for y in (z := w)]\n',
        'x: [await y for y in z]\n',
        'x: [y for y in (yield z)]\n',
        'x: [(yield y) for y in z]\n',
        'match v:\n    case [a, a]: pass\n',
        'match v:\n    case [a] | [b]: pass\n',
        'match v:\n    case [*a, *b]: pass\n',
        'match v:\n    case [a] as a: pass\n',
        'match v:\n    case {"a": x, "a": y}: pass\n',
        'match v:\n    case {1: a, True: b}: pass\n',
        'match v:\n    case C(a=x, a=y): pass\n',
        'match v:\n    case __debug__: pass\n',
        '[y := z for y in w]\n',
        '[(x := 1) for y in w for x in z]\n',
        '[[x := 1 for y in q] for x in z]\n',
        '[x for x in w if (x := 1)]\n',
        '[[(y := 1) for z in q] for y in w]\n',
        'def f():\n    global x\n    x = 1\n    global x\n',
        'def f():\n    global x\n    print(x)\n    global x\n',
        'def f():\n    x = 1\n    def g():\n        nonlocal x\n        x = 2\n        nonlocal x\n',
        'def f():\n    x = 1\n    def g():\n        nonlocal x\n        print(x)\n        nonlocal x\n',
        'def f():\n    x = 1\n    def g():\n        nonlocal x\n        print(x)\n        global x\n',
        'def f():\n    x = 1\n    def g():\n        global x\n        x = 2\n        nonlocal x\n',
        'def f():\n    global x\n    x = 1\n    def g():\n        nonlocal x\n',
        'f(a=1, a=2)\n',
        'class A(a=1, a=2): pass\n',
        'f(a=1, **d, a=2)\n',
    ]
    if sys.version_info >= (3, 11):
        invalid.extend([
            'def f():\n    try: pass\n    except* E:\n        return\n',
            'def f():\n    try: pass\n    except* E:\n        continue\n',
            'for x in y:\n    try: pass\n    except* E:\n        break\n',
            'def f():\n    try: pass\n    except* E:\n        try:\n            return\n'
            '        except: pass\n',
        ])
    if sys.version_info >= (3, 12):
        invalid.extend([
            'def f[T, T](): pass\n',
            'class C[T, T]: pass\n',
            'type X[T, T] = int\n',
            'def f[__debug__](): pass\n',
            'def f[T: (y := 1)](): pass\n',
            'type X = await y\n',
            'type X = (y := z)\n',
            'type X = [(y := z) for _ in w]\n',
            'type X = [y for y in (z := w)]\n',
            'type X = [await y for y in z]\n',
        ])
    if sys.version_info >= (3, 13):
        invalid.append('def f[T = (y := z)](): pass\n')

    for source in valid + invalid:
        try:
            compile(source, '<sample>', 'exec')
            expected = None
        except SyntaxError as error:
            expected = error
        try:
            tree = ast.parse(source, filename='<sample>')
        except SyntaxError as error:
            issues = [{'line': error.lineno, 'column': error.offset,
                       'message': error.msg}]
        else:
            issues = tools_module._python_semantic_issues(tree, '<sample>')
        if expected is None:
            assert issues == [], (source, issues)
        else:
            assert issues, source
            assert issues[0]['line'] == expected.lineno, (source, issues, expected.lineno)
            assert issues[0]['message'] == expected.msg, (source, issues, expected.msg)


def test_edit_diagnostics_do_not_call_the_reference_compiler(monkeypatch):
    import ast
    import builtins

    from mariana.agents import tools as tools_module

    for index in range(2):
        tools_module._diagnose_text('x = 1\n', f'warm{index}.py', '.py')
    calls: list[tuple[str, int]] = []
    original = builtins.compile

    def spy(source, filename, mode, flags=0, *args, **kwargs):
        if not flags & ast.PyCF_ONLY_AST:
            calls.append((str(filename), flags))
        return original(source, filename, mode, flags, *args, **kwargs)

    monkeypatch.setattr(builtins, 'compile', spy)
    assert tools_module._diagnose_text(
        'def f(a: int) -> int:\n    return a\n', 'spy.py', '.py') == []
    assert tools_module._diagnose_text('x = 1\n', 'spy.py', '.py') == []
    syntax_error = tools_module._diagnose_text('return 1\n', 'spy.py', '.py')
    assert syntax_error and syntax_error[0]['rule'] == 'syntax'
    assert tools_module.quick_diagnostic_issues(
        'compiler-spy', 'spy.py', 'x = 1\n', '.py') == []
    star_error = tools_module.quick_diagnostic_issues(
        'compiler-spy', 'spy.py', 'def f():\n    return *x\n', '.py')
    assert star_error and star_error[0]['rule'] == 'syntax'
    assert calls == []


def test_pyflakes_releases_its_reference_cycles_between_checks(monkeypatch):
    import gc
    import weakref

    from mariana.agents import tools as tools_module

    checker = pytest.importorskip('pyflakes.checker')
    source = (
        'import os\nimport sys\n'
        'def f(a: int, b: str) -> int:\n    return a + z\n'
        'class Box:\n    def get(self) -> int:\n        return self.value\n'
    )
    for index in range(3):
        tools_module._diagnose_text(source, f'cycle-warm-{index}.py', '.py')
    references: list = []
    original_checker = checker.Checker

    class TrackingChecker(original_checker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            references.append(weakref.ref(self))

    monkeypatch.setattr(checker, 'Checker', TrackingChecker)
    gc.collect()
    gc.disable()
    try:
        for index in range(20):
            tools_module._diagnose_text(source, f'cycle-{index}.py', '.py')
        alive = [reference for reference in references if reference() is not None]
    finally:
        gc.enable()
        gc.collect()
    assert len(references) == 20
    assert alive == []


def test_identical_python_snapshots_share_one_syntax_check(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    source = f'"""cache {tmp_path.name}"""\ndef f():\n    return 1\n'
    assert tools_module.quick_diagnostic_issues(
        'content-a', 'a.py', source, '.py') == []
    calls: list[str] = []
    original = tools_module._compile_and_spans

    def counted(text, relative, line_offset=0):
        calls.append(relative)
        return original(text, relative, line_offset)

    monkeypatch.setattr(tools_module, '_compile_and_spans', counted)
    assert tools_module.quick_diagnostic_issues(
        'content-b', 'b.py', source, '.py') == []
    assert calls == []
    assert (tools_module._SYNTAX_CACHE['content-b'][1]
            == tools_module._SYNTAX_CACHE['content-a'][1])

    broken = source + '\nreturn 1\n'
    first = tools_module.quick_diagnostic_issues('bad-a', 'bad_a.py', broken, '.py')
    assert first and first[0]['rule'] == 'syntax'
    assert first[0]['path'] == 'bad_a.py'
    assert len(calls) == 1
    second = tools_module.quick_diagnostic_issues('bad-b', 'bad_b.py', broken, '.py')
    assert second and second[0]['path'] == 'bad_b.py'
    assert {key: value for key, value in second[0].items() if key != 'path'} \
        == {key: value for key, value in first[0].items() if key != 'path'}
    assert len(calls) == 1


def test_identical_python_snapshots_parse_once_under_threads(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    source = f'"""single flight {tmp_path.name}"""\ndef f():\n    return 1\n'
    calls: list[str] = []
    lock = threading.Lock()
    original = tools_module._compile_and_spans

    def counted(text, relative, line_offset=0):
        with lock:
            calls.append(relative)
        time.sleep(0.05)
        return original(text, relative, line_offset)

    monkeypatch.setattr(tools_module, '_compile_and_spans', counted)
    results: dict[int, list[dict]] = {}
    barrier = threading.Barrier(8)

    def worker(index: int) -> None:
        barrier.wait()
        results[index] = tools_module.quick_diagnostic_issues(
            f'flight-{index}', f'flight_{index}.py', source, '.py')

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(results) == 8 and all(value == [] for value in results.values())
    assert len(calls) == 1


def test_syntax_checks_restore_the_gc_threshold_window(tmp_path):
    import gc

    from mariana.agents import tools as tools_module

    gc.collect()
    original = gc.get_threshold()
    assert gc.isenabled()
    if original[0] < tools_module._SYNTAX_GC_THRESHOLD:
        with tools_module._syntax_gc_window():
            assert gc.get_threshold()[0] == tools_module._SYNTAX_GC_THRESHOLD
            with tools_module._syntax_gc_window():
                assert gc.get_threshold()[0] == tools_module._SYNTAX_GC_THRESHOLD
        assert gc.get_threshold() == original
    source = f'"""gc {tmp_path.name}"""\ndef f():\n    return 1\n'
    results: dict[int, list[dict]] = {}
    barrier = threading.Barrier(4)

    def worker(index: int) -> None:
        barrier.wait()
        text = source + f'# {index}\n'
        results[index] = tools_module._diagnose_text(text, f'gc_{index}.py', '.py')

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(results) == 4 and all(value == [] for value in results.values())
    assert gc.get_threshold() == original


def test_incremental_python_syntax_errors_match_full_parse_context(tmp_path):
    from mariana.agents import tools as tools_module

    blocks = [f'def function_{index}(value):\n    return value + {index}\n\n'
              for index in range(40)]
    source = 'docs = "module"\n\n' + ''.join(blocks)
    key = f'incremental-errors-{tmp_path.name}'
    assert tools_module.quick_diagnostic_issues(key, 'big.py', source, '.py') == []

    dedented = source.replace('    return value + 20\n', 'return value + 20\n', 1)
    expected_line = dedented.splitlines().index(
        'def function_20(value):') + 1
    issues = tools_module.quick_diagnostic_issues(key, 'big.py', dedented, '.py')
    _, full = tools_module._compile_and_spans(dedented, 'big.py')
    assert issues == full and issues[0]['line'] == expected_line + 1
    assert f'function definition on line {expected_line}' in issues[0]['message']
    assert tools_module.quick_diagnostic_issues(key, 'big.py', source, '.py') == []

    # A future import inserted mid-file is only invalid relative to the whole
    # module; the slice fallback must see the earlier statements.
    mid_file_future = source.replace(
        'def function_30(value):\n',
        'from __future__ import annotations\ndef function_30(value):\n', 1)
    issues = tools_module.quick_diagnostic_issues(
        key, 'big.py', mid_file_future, '.py')
    _, full = tools_module._compile_and_spans(mid_file_future, 'big.py')
    assert issues == full
    assert 'from __future__ imports must occur at the beginning' in issues[0]['message']
    assert issues[0]['line'] == mid_file_future.splitlines().index(
        'from __future__ import annotations') + 1

    unterminated = source.replace(
        'def function_30(value):\n',
        'text = """unterminated\ndef function_30(value):\n', 1)
    issues = tools_module.quick_diagnostic_issues(
        key, 'big.py', unterminated, '.py')
    _, full = tools_module._compile_and_spans(unterminated, 'big.py')
    assert issues == full

    _, shifted = tools_module._compile_and_spans(
        'def f():\nreturn 1\n', 'slice.py', line_offset=10)
    assert shifted[0]['line'] == 12
    assert 'on line 11' in shifted[0]['message']


def test_diagnostics_never_passes_an_unsupported_file(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "page.php").write_text("<?php echo 'hi';\n", encoding="utf-8")

    report = run(tmp_path, "code.diagnostics", {"path": "page.php"})
    assert report["ok"] is False
    assert report["files_checked"] == 0
    assert report["files_skipped"] == 1 and report["files_unsupported"] == 1
    assert report["unsupported_extensions"] == [".php"]
    assert ".php" in report["note"] and "php -l" in report["note"]
    assert ".pyw" in report["supported_extensions"]


def test_diagnostics_checks_pyw_and_counts_unsupported_files(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "app.pyw").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (project / "site.js").write_text("const okay = true;\n", encoding="utf-8")

    report = run(tmp_path, "code.diagnostics", {"path": "app.pyw"})
    assert report["files_checked"] == 1 and report["ok"] is False
    assert report["issues"][0]["path"] == "app.pyw"
    assert report["issues"][0]["rule"] == "syntax"

    report = run(tmp_path, "code.diagnostics", {})
    assert report["files_checked"] == 1
    assert report["files_skipped"] == 1 and report["files_unsupported"] == 1
    assert report["unsupported_extensions"] == [".js"]
    assert report["ok"] is False  # the .pyw syntax error is still reported


def test_diagnostics_distinguishes_unreadable_files_from_unsupported(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "binary.py").write_bytes(b"\x00\x01")
    report = run(tmp_path, "code.diagnostics", {"path": "binary.py"})
    assert report["ok"] is False and report["files_checked"] == 0
    assert report["files_skipped"] == 1 and report["files_unsupported"] == 0
    assert "read as text" in report["note"]


def test_diagnostics_bounds_the_file_and_issue_scan(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("x = 1\n", encoding="utf-8")
    (project / "b.py").write_text("x = 2\n", encoding="utf-8")
    monkeypatch.setattr(tools_module, "MAX_DIAGNOSTIC_FILES", 1)
    bounded = run(tmp_path, "code.diagnostics", {})
    assert bounded["files_checked"] == 1 and bounded["truncated"] is True

    monkeypatch.setattr(tools_module, "MAX_DIAGNOSTIC_FILES", 200)
    (project / "bad1.py").write_text("def broken(:\n", encoding="utf-8")
    (project / "bad2.py").write_text("def broken2(:\n", encoding="utf-8")
    monkeypatch.setattr(tools_module, "MAX_DIAGNOSTIC_ISSUES", 1)
    limited = run(tmp_path, "code.diagnostics", {})
    assert len(limited["issues"]) == 1 and limited["truncated"] is True


def test_symlinks_cannot_expose_files_outside_the_sandbox(tmp_path):
    if os.name == "nt":
        pytest.skip("creating symlinks needs extra privileges on Windows")
    secret = tmp_path / "secret.txt"
    secret.write_text("outside secret\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "inside.txt").write_text("inside\n", encoding="utf-8")
    (project / "link.txt").symlink_to(secret)
    (project / "inside-link.txt").symlink_to(project / "inside.txt")
    found = run(tmp_path, "file.search", {"query": "secret", "regex": False})
    assert found["matches"] == []
    tree = run(tmp_path, "file.tree", {})
    assert "link.txt" not in {entry["path"] for entry in tree["entries"]}
    with pytest.raises(ToolError, match="symlink|inside"):
        run(tmp_path, "file.read", {"path": "link.txt"})
    inside = run(tmp_path, "file.read", {"path": "inside-link.txt"})
    assert inside["content"] == "inside\n"


def test_file_edit_and_delete_refuse_writes_through_symlinks(tmp_path):
    if os.name == "nt":
        pytest.skip("creating symlinks needs extra privileges on Windows")
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "other").mkdir()
    # ``src`` stands in for a swarm member's write scope; the target sits outside it.
    target = project / "other" / "target.txt"
    target.write_text("outside the src scope\n", encoding="utf-8")
    real = project / "src" / "real.txt"
    real.write_text("plain\n", encoding="utf-8")
    (project / "src" / "link.txt").symlink_to(target)
    (project / "src" / "inside-link.txt").symlink_to(real)

    for path in ("src/link.txt", "src/inside-link.txt"):
        with pytest.raises(ToolError, match="symlink"):
            run(tmp_path, "file.edit", {"path": path, "old": "plain", "new": "changed"})
        with pytest.raises(ToolError, match="symlink"):
            run(tmp_path, "file.delete", {"path": path})
    assert target.read_text(encoding="utf-8") == "outside the src scope\n"
    assert real.read_text(encoding="utf-8") == "plain\n"


def test_search_falls_back_to_literal_text_for_an_invalid_regex(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "main.cpp").write_text("if (strlen(value) > 3) {\n", encoding="utf-8")
    found = run(tmp_path, "file.search", {"query": "strlen(", "regex": True})
    assert found["regex_fallback"] is True
    assert found["matches"] and found["matches"][0]["path"] == "main.cpp"
    assert "literal" in found["hint"]


def test_read_accepts_a_path_prefixed_with_the_project_folder(tmp_path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "src" / "main.cpp").write_text("int main() {}\n", encoding="utf-8")
    result = run(tmp_path, "file.read", {"path": "project/src/main.cpp"})
    assert result["content"] == "int main() {}\n"


def test_read_lists_a_directory_and_list_walks_subfolders(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").mkdir()
    (project / "src" / "app.py").write_text("print('x')\n", encoding="utf-8")
    (project / "src" / "widgets").mkdir()

    directory = run(tmp_path, "file.read", {"path": "src"})
    assert directory["directory"] is True
    assert {entry["type"] for entry in directory["entries"]} == {"dir", "file"}
    assert any(entry["path"] == "src/app.py" for entry in directory["entries"])

    listed = run(tmp_path, "file.list", {"path": "src", "pattern": "*.py"})
    assert [item["path"] for item in listed["entries"]] == ["src/app.py"]
    assert listed["files"][0]["name"] == "app.py"


def test_read_streams_a_file_above_the_read_cache_limit(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    monkeypatch.setattr(tools_module, "MAX_READ_STREAM_BYTES", 120)
    project = tmp_path / "project"
    project.mkdir()
    (project / "big.txt").write_text(
        "".join(f"line {index:03d}\n" for index in range(500)), encoding="utf-8")
    first = run(tmp_path, "file.read", {"path": "big.txt"})
    assert first["large_file"] is True and first["truncated"] is True
    assert first["total_lines"] is None
    assert first["next_start_line"] == first["end_line"] + 1
    second = run(tmp_path, "file.read", {
        "path": "big.txt", "start_line": first["next_start_line"],
    })
    assert second["start_line"] == first["next_start_line"]
    assert second["content"].startswith(f"line {second['start_line'] - 1:03d}")


def test_delete_checks_existence_and_dry_run_skips_side_effects(tmp_path):
    run(tmp_path, "file.write", {"path": "remove.txt", "content": "bye"})
    project = tmp_path / "project"
    assert (project / "remove.txt").exists()
    with pytest.raises(ToolError, match="not found"):
        run(tmp_path, "file.delete", {"path": "missing.txt"})
    result = execute_ability(
        {"id": "probe", "type": "file.delete"}, {"path": "remove.txt"},
        {"agent": {"id": "test"}}, tmp_path, dry_run=True, files_root=project,
    )
    assert result["dry_run"] is True and (project / "remove.txt").exists()


def test_sqlite_queries_are_bound_read_only_and_bounded(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    connection = sqlite3.connect(project / "app.db")
    connection.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT)")
    connection.executemany("INSERT INTO people (name) VALUES (?)", [("Ada",), ("Linus",), ("Grace",)])
    connection.commit()
    connection.close()

    found = run(tmp_path, "sqlite.query", {
        "sql": "SELECT id, name FROM people ORDER BY id",
    }, path="app.db")
    assert found["columns"] == ["id", "name"]
    assert found["rows"] == [[1, "Ada"], [2, "Linus"], [3, "Grace"]]

    bound = run(tmp_path, "sqlite.query", {
        "sql": "SELECT name FROM people WHERE id = ?", "params": [2],
    }, path="app.db")
    assert bound["rows"] == [["Linus"]]

    limited = run(tmp_path, "sqlite.query", {
        "sql": "SELECT name FROM people ORDER BY id", "max_rows": 2,
    }, path="app.db")
    assert limited["row_count"] == 2 and limited["truncated"] is True

    with pytest.raises(ToolError, match="read-only"):
        run(tmp_path, "sqlite.query", {"sql": "DELETE FROM people"}, path="app.db")
    with pytest.raises(ToolError, match="read-only"):
        # A model or tool node cannot widen the ability's write permission.
        run(tmp_path, "sqlite.query", {"sql": "DELETE FROM people", "write": True}, path="app.db")
    changed = run(tmp_path, "sqlite.query", {
        "sql": "DELETE FROM people WHERE name = ?", "params": ["Grace"],
    }, path="app.db", write=True)
    assert changed["changes"] == 1 and changed["write"] is True
    counted = run(tmp_path, "sqlite.query", {"sql": "SELECT COUNT(*) AS n FROM people"},
                  path="app.db")
    assert counted["rows"] == [[2]]

    skipped = execute_ability(
        {"id": "db", "type": "sqlite.query", "config": {"path": "app.db", "write": True}},
        {"sql": "DELETE FROM people"}, {"agent": {"id": "test"}}, tmp_path,
        dry_run=True, files_root=project,
    )
    assert skipped["dry_run"] is True
    assert run(tmp_path, "sqlite.query", {"sql": "SELECT COUNT(*) AS n FROM people"},
               path="app.db")["rows"] == [[2]]
    with pytest.raises(ToolError, match="inside"):
        run(tmp_path, "sqlite.query", {"sql": "SELECT 1"}, path="../app.db")


def test_csv_reads_headers_values_and_tsv_delimiters(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "people.csv").write_text("name,age\nAda,36\nLinus,54\n", encoding="utf-8")
    (project / "notes.tsv").write_text("key\tvalue\nalpha\t1\n", encoding="utf-8")

    found = run(tmp_path, "csv.read", {"path": "people.csv"})
    assert found["columns"] == ["name", "age"]
    assert found["rows"] == [{"name": "Ada", "age": "36"}, {"name": "Linus", "age": "54"}]
    assert found["row_count"] == 2 and found["truncated"] is False

    tsv = run(tmp_path, "csv.read", {"path": "notes.tsv"})
    assert tsv["delimiter"] == "\t" and tsv["rows"][0] == {"key": "alpha", "value": "1"}

    plain = run(tmp_path, "csv.read", {"path": "people.csv", "header": False})
    assert plain["columns"] == ["column_1", "column_2"]
    assert plain["rows"][0] == {"column_1": "name", "column_2": "age"}

    limited = run(tmp_path, "csv.read", {"path": "people.csv", "max_rows": 1})
    assert limited["row_count"] == 1 and limited["truncated"] is True
    with pytest.raises(ToolError, match="one character"):
        run(tmp_path, "csv.read", {"path": "people.csv", "delimiter": "::"})


@pytest.mark.skipif(not shutil.which("git"), reason="git is not installed")
def test_git_search_caps_a_broad_result_without_buffering_it(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    git = shutil.which("git")
    subprocess.run([git, "init", "-q"], cwd=project, check=True)
    (project / "many.txt").write_text("needle\n" * 300, encoding="utf-8")
    found = run(tmp_path, "file.search", {"query": "needle", "regex": False,
                                           "max_results": 5})
    assert found["engine"] == "git" and len(found["matches"]) == 5
    assert found["truncated"] is True


@pytest.mark.skipif(not shutil.which("git"), reason="git is not installed")
def test_git_search_and_inspect_never_leak_denied_paths(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "private").mkdir()
    (project / "public").mkdir()
    (project / "private" / "secret.txt").write_text("TOP_SECRET_TOKEN\n", encoding="utf-8")
    (project / "public" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    deny = [project / "private"]
    ability = {"id": "search", "type": "file.search", "config": {}}
    found = execute_ability(ability, {"query": "TOP_SECRET_TOKEN"},
                            {"agent": {"id": "test"}}, tmp_path,
                            files_root=project, deny=deny)
    assert found["matches"] == []

    git = shutil.which("git")
    subprocess.run([git, "init", "-q"], cwd=project, check=True)
    subprocess.run([git, "config", "user.email", "test@example.com"], cwd=project, check=True)
    subprocess.run([git, "config", "user.name", "Test"], cwd=project, check=True)
    subprocess.run([git, "add", "private/secret.txt", "public/main.py"],
                   cwd=project, check=True)
    subprocess.run([git, "commit", "-qm", "seed"], cwd=project, check=True)
    (project / "private" / "secret.txt").write_text("TOP_SECRET_TOKEN changed\n",
                                                       encoding="utf-8")
    (project / "public" / "main.py").write_text("print('changed')\n", encoding="utf-8")

    inspect = {"id": "git", "type": "git.inspect", "config": {}}
    status = execute_ability(inspect, {"action": "status"}, {"agent": {"id": "test"}},
                             tmp_path, files_root=project, deny=deny)
    assert status["files"] and all(not item["path"].startswith("private")
                                  for item in status["files"])
    diff = execute_ability(inspect, {"action": "diff"}, {"agent": {"id": "test"}},
                           tmp_path, files_root=project, deny=deny)
    assert "TOP_SECRET_TOKEN" not in diff["diff"]
    assert "public/main.py" in diff["diff"]
    with pytest.raises(ToolError, match="private"):
        execute_ability(inspect, {"action": "diff", "path": "private/secret.txt"},
                        {"agent": {"id": "test"}}, tmp_path,
                        files_root=project, deny=deny)


@pytest.mark.skipif(not shutil.which("git"), reason="git is not installed")
def test_git_inspection_reports_status_diff_and_log_read_only(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    git = shutil.which("git")
    subprocess.run([git, "init", "-q"], cwd=project, check=True)
    subprocess.run([git, "config", "user.email", "test@example.com"], cwd=project, check=True)
    subprocess.run([git, "config", "user.name", "Test"], cwd=project, check=True)
    (project / "a.txt").write_text("one\n", encoding="utf-8")
    subprocess.run([git, "add", "a.txt"], cwd=project, check=True)
    subprocess.run([git, "commit", "-qm", "first"], cwd=project, check=True)
    (project / "a.txt").write_text("two\n", encoding="utf-8")

    status = run(tmp_path, "git.inspect", {"action": "status"})
    assert status["clean"] is False
    assert status["files"] == [{"status": "M", "path": "a.txt"}]

    diff = run(tmp_path, "git.inspect", {"action": "diff", "path": "a.txt"})
    assert "-one" in diff["diff"] and "+two" in diff["diff"] and diff["path"] == "a.txt"

    log = run(tmp_path, "git.inspect", {"action": "log"})
    assert log["commits"][0]["subject"] == "first"

    aliased = run(tmp_path, "git.inspect", {"action": "history 5"})
    assert aliased["action"] == "log" and aliased["commits"][0]["subject"] == "first"

    with pytest.raises(ToolError, match="action must be"):
        run(tmp_path, "git.inspect", {"action": "push"})


def test_git_inspection_reports_a_missing_repository_without_failing(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability({"id": "git", "type": "git.inspect", "config": {}}, {},
                             {"agent": {"id": "test"}}, tmp_path, files_root=project)
    assert result["repository"] is False and result["files"] == []
    assert "No Git repository" in result["hint"]


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.1.2.3", "169.254.169.254", "192.168.1.1", "::1",
    "::ffff:127.0.0.1", "100.64.0.1", "0.0.0.0",
])
def test_private_addresses_are_recognised(address):
    assert _private_address(address) is True


def test_public_addresses_are_allowed():
    assert _private_address("8.8.8.8") is False
    assert _private_address("1.1.1.1") is False
    assert _private_address("2606:4700:4700::1111") is False


def test_redirect_targets_are_validated_before_they_are_followed():
    seen = []

    def validate(url):
        seen.append(url)
        if "127.0.0.1" in url:
            raise ToolError("Private addresses are blocked")

    handler = _GuardedRedirectHandler(validate)
    request = urllib.request.Request("https://example.com/")
    with pytest.raises(ToolError, match="Private addresses"):
        handler.redirect_request(request, None, 302, "Found", {}, "http://127.0.0.1/admin")
    assert seen == ["http://127.0.0.1/admin"]


def test_the_connected_peer_is_checked_after_dns_resolution(tmp_path):
    provider = mock_provider({})
    with serving(provider) as base:
        host, port = base.rsplit("//", 1)[1].split(":")
        blocked = _guarded_connection(http.client.HTTPConnection, False)(host, int(port), timeout=5)
        try:
            with pytest.raises(ToolError, match="Private addresses"):
                blocked.connect()
        finally:
            blocked.close()
        allowed = _guarded_connection(http.client.HTTPConnection, True)(host, int(port), timeout=5)
        try:
            allowed.connect()
        finally:
            allowed.close()


def test_url_validation_rejects_authority_smuggling(tmp_path):
    fetch = {"id": "fetch", "type": "http.fetch", "config": {}}
    context = {"agent": {"id": "test"}}
    with pytest.raises(ToolError, match="backslash"):
        execute_ability(fetch, {"url": "https://127.0.0.1\\@example.com/"},
                        context, tmp_path, dry_run=True)
    with pytest.raises(ToolError, match="control characters"):
        execute_ability(fetch, {"url": "https://example.com/\x7f"},
                        context, tmp_path, dry_run=True)


def test_http_headers_reject_split_and_client_managed_fields(tmp_path):
    fetch = {"id": "fetch", "type": "http.fetch", "config": {}}
    context = {"agent": {"id": "test"}}
    with pytest.raises(ToolError, match="header"):
        execute_ability(fetch, {"url": "https://example.com",
                                "headers": {"X-Test": "ok\r\nInjected: 1"}},
                        context, tmp_path, dry_run=True)
    with pytest.raises(ToolError, match="managed"):
        execute_ability(fetch, {"url": "https://example.com",
                                "headers": {"Host": "internal.example"}},
                        context, tmp_path, dry_run=True)
    accepted = execute_ability(fetch, {"url": "https://example.com",
                                       "headers": {"X-Test": "ok"}},
                               context, tmp_path, dry_run=True)
    assert accepted["ok"] is True


def test_model_input_cannot_widen_the_private_network_opt_in(tmp_path):
    fetch = {"id": "fetch", "type": "http.fetch", "config": {"allow_private": False}}
    with pytest.raises(ToolError, match="Private addresses"):
        execute_ability(
            fetch, {"url": "http://127.0.0.1:9/", "allow_private": True},
            {"agent": {"id": "test"}}, tmp_path,
        )


RSS_FEED = b'''<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>India Daily</title>
<item><title>Budget passes after debate</title><link>https://example.com/budget</link>
<source>The Hindu</source><pubDate>Thu, 20 Nov 2026 05:00:00 GMT</pubDate>
<description><![CDATA[<p>The budget passed after a long debate.</p>]]></description></item>
<item><title>Rain expected in the north</title><link>https://example.com/weather</link>
<source>BBC News</source><pubDate>Thu, 20 Nov 2026 06:00:00 GMT</pubDate>
<description>Light rain is expected.</description></item>
</channel></rss>'''


def test_news_headlines_parses_rss_and_filters(tmp_path):
    provider = mock_provider({
        ("GET", "/india.xml"): lambda handler, payload: (
            200, RSS_FEED, {"Content-Type": "application/rss+xml"}),
    })
    with serving(provider) as base:
        result = execute_ability(
            {"id": "news", "type": "news.headlines", "config": {"allow_private": True}},
            {"url": base + "/india.xml", "query": "budget", "limit": 10,
             "include_summary": True},
            {"agent": {"id": "test"}}, tmp_path,
        )
    assert result["feed_title"] == "India Daily"
    assert result["count"] == 1 and result["total"] == 1
    item = result["items"][0]
    assert item["title"] == "Budget passes after debate"
    assert item["source"] == "The Hindu"
    assert item["date"] == "2026-11-20"
    assert "long debate" in item["summary"]
    assert item["link"].endswith("/budget")


def test_news_headlines_falls_back_to_the_newest_items_for_a_missing_date(tmp_path):
    provider = mock_provider({
        ("GET", "/india.xml"): lambda handler, payload: (
            200, RSS_FEED, {"Content-Type": "application/rss+xml"}),
    })
    with serving(provider) as base:
        result = execute_ability(
            {"id": "news", "type": "news.headlines", "config": {"allow_private": True}},
            {"url": base + "/india.xml", "date": "2026-11-21", "limit": 10},
            {"agent": {"id": "test"}}, tmp_path,
        )
    assert result["date_matched"] is False
    assert result["requested_date"] == "2026-11-21"
    assert result["latest_date"] == "2026-11-20"
    assert result["items"] and "No items dated 2026-11-21" in result["note"]
    assert "summary" not in result["items"][0]  # compact by default


def test_news_headlines_builds_a_google_news_search_url(tmp_path):
    result = execute_ability(
        {"id": "news", "type": "news.headlines", "config": {}},
        {"query": "India news", "region": "IN", "language": "en", "limit": 5},
        {"agent": {"id": "test"}}, tmp_path, dry_run=True,
    )
    assert "news.google.com/rss/search" in result["url"]
    assert "q=India+news" in result["url"]
    assert "gl=IN" in result["url"] and "ceid=IN:en" in result["url"]
    assert result["items"] == [] and result["dry_run"] is True

    bing = execute_ability(
        {"id": "news", "type": "news.headlines", "config": {"source": "bing"}},
        {"query": "Pakistan", "region": "PK"}, {"agent": {"id": "test"}}, tmp_path,
        dry_run=True,
    )
    assert "bing.com/news/search" in bing["url"] and "setmkt=en-PK" in bing["url"]


def test_news_headlines_falls_back_from_google_to_bing(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    def fetch(self, params, context):
        if "google" in params["url"]:
            raise tools_module.ToolError("blocked")
        return {"ok": True, "status": 200, "body": RSS_FEED.decode("utf-8")}

    monkeypatch.setattr(tools_module._AbilityRunner, "http_fetch", fetch)
    result = execute_ability(
        {"id": "news", "type": "news.headlines", "config": {"source": "auto"}},
        {"query": "Pakistan", "region": "PK", "limit": 5},
        {"agent": {"id": "test"}}, tmp_path,
    )
    assert result["source_used"] == "bing" and result["count"] >= 1
    assert result["fallbacks"] and "google" in result["fallbacks"][0]


def png_bytes(width: int = 1, height: int = 1) -> bytes:
    """A valid RGB PNG without third-party libraries."""
    rows = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def test_file_read_versions_and_stale_writes_are_refused(tmp_path):
    run(tmp_path, "file.write", {"path": "a.py", "content": "value = 1\n"})
    read = run(tmp_path, "file.read", {"path": "a.py"})
    assert len(read["sha256"]) == 64 and read["bytes"] == 10

    edited = run(tmp_path, "file.edit", {
        "path": "a.py", "old": "value = 1", "new": "value = 2",
        "expected_sha256": read["sha256"],
    })
    assert edited["changed"] is True and edited["sha256"] != read["sha256"]

    with pytest.raises(ToolError, match="SHA-256 mismatch"):
        run(tmp_path, "file.edit", {
            "path": "a.py", "old": "value = 2", "new": "value = 3",
            "expected_sha256": read["sha256"],
        })
    assert (tmp_path / "project" / "a.py").read_text(encoding="utf-8") == "value = 2\n"

    with pytest.raises(ToolError, match="expected_sha256"):
        run(tmp_path, "file.write", {
            "path": "new.py", "content": "x = 1\n", "expected_sha256": read["sha256"],
        })


def test_file_edit_suggests_the_closest_block_on_a_whitespace_mismatch(tmp_path):
    run(tmp_path, "file.write", {
        "path": "module.py", "content": "def run():\n    return 1\n",
    })
    with pytest.raises(ToolError) as failure:
        run(tmp_path, "file.edit", {
            "path": "module.py", "old": "def run():\n  return 1\n", "new": "changed",
        })
    message = str(failure.value)
    assert "Closest match" in message and "lines 1-2" in message
    assert "def run():" in message


def test_code_outline_returns_symbols_without_reading_the_whole_file(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "module.py").write_text(
        "class Box:\n    def open(self):\n        return True\n\n"
        "def build(value):\n    return value\n", encoding="utf-8")
    result = run(tmp_path, "code.outline", {"path": "module.py"})
    assert result["engine"] == "ast"
    assert {item["name"] for item in result["symbols"]} == {"Box", "open", "build"}
    (project / "blob.bin").write_bytes(b"\x00\x01")
    binary = run(tmp_path, "code.outline", {"path": "blob.bin"})
    assert binary["ok"] is False and "binary" in binary["error"]


def test_code_verify_runs_checks_without_a_shell_and_reports_failures(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    passing = [sys.executable, "-c", "print('ok')"]
    failing = [sys.executable, "-c", "print('boom'); raise SystemExit(2)"]
    result = execute_ability(
        {"id": "verify", "type": "code.verify", "config": {}},
        {"commands": [passing, failing], "timeout": 30},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is False and result["verified"] is True
    assert result["passed"] == 1 and result["failed"] == 1
    assert result["checks"][0]["ok"] is True
    assert result["checks"][0]["failures"] == []
    assert result["checks"][1]["ok"] is False
    assert result["checks"][1]["failures"]

    dry = execute_ability(
        {"id": "verify", "type": "code.verify", "config": {}},
        {"commands": [passing]}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, os_access=True, dry_run=True)
    expected = " ".join(shlex.quote(value) for value in passing)
    assert dry["dry_run"] is True and dry["commands"] == [expected]


def test_code_verify_does_not_claim_verification_when_no_check_can_run(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability(
        {"id": "verify", "type": "code.verify", "config": {}},
        {"commands": ["echo 'unterminated"], "timeout": 30},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is False and result["verified"] is False
    assert result["checks"][0]["error"] and "returncode" not in result["checks"][0]


def test_code_verify_labels_a_missing_tool_as_unavailable(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    missing = [sys.executable, "-m", "mariana_missing_module_xyz"]
    result = execute_ability(
        {"id": "verify", "type": "code.verify", "config": {}},
        {"commands": [missing], "timeout": 30},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is False and result["verified"] is True
    assert result["failed"] == 0 and result["unavailable"] == 1
    check = result["checks"][0]
    assert check["unavailable"] is True
    assert "mariana_missing_module_xyz" in check["reason"]
    assert check["install"] == "python -m pip install mariana_missing_module_xyz"
    assert "could not run" in result["hint"]


def test_code_verify_refuses_no_checks_and_requires_os_access(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability(
        {"id": "verify", "type": "code.verify", "config": {}}, {},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is False and result["verified"] is False
    assert "did not run" in result["note"]
    with pytest.raises(ToolError, match="OS access"):
        execute_ability(
            {"id": "verify", "type": "code.verify", "config": {}}, {},
            {"agent": {"id": "test"}}, tmp_path, files_root=project)


def test_file_inspect_reads_type_specific_metadata(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (project / "shot.png").write_bytes(png_bytes(4, 3))
    with zipfile.ZipFile(project / "bundle.zip", "w") as archive:
        archive.writestr("word/document.xml", "<doc/>")
    connection = sqlite3.connect(project / "data.db")
    connection.execute("create table item (id integer)")
    connection.commit()
    connection.close()

    text = run(tmp_path, "file.inspect", {"path": "main.py"})
    assert text["kind"] == "source" and text["language"] == "Python"
    assert "print('hi')" in text["preview"] and text["line_count"] == 1

    image = run(tmp_path, "file.inspect", {"path": "shot.png"})
    assert image["kind"] == "image" and image["width"] == 4 and image["height"] == 3

    archive = run(tmp_path, "file.inspect", {"path": "bundle.zip"})
    assert archive["format"] == "docx" and archive["office"] == "docx"

    database = run(tmp_path, "file.inspect", {"path": "data.db"})
    assert database["format"] == "sqlite" and database["tables"][0]["name"] == "item"


def test_image_inspect_analyses_an_image_and_rejects_other_files(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "shot.png").write_bytes(png_bytes(2, 2))
    (project / "notes.txt").write_text("text", encoding="utf-8")
    result = run(tmp_path, "image.inspect", {"path": "shot.png"})
    assert result["kind"] == "image" and result["width"] == 2
    with pytest.raises(ToolError, match="not an image"):
        run(tmp_path, "image.inspect", {"path": "notes.txt"})


def test_env_inspect_surveys_the_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["pytest"]\n', encoding="utf-8")
    (project / "tests").mkdir()
    (project / "tests" / "test_demo.py").write_text("def test_x(): pass\n",
                                                       encoding="utf-8")
    result = run(tmp_path, "env.inspect", {})
    assert any(item["name"] == "Python" for item in result["languages"])
    assert result["commands"]["test"]
    assert result["summary"]


def test_env_inspect_uses_workspace_relative_paths_for_a_subfolder(tmp_path):
    project = tmp_path / "project"
    package = project / "pkg"
    (package / "src").mkdir(parents=True)
    (package / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["pytest"]\n', encoding="utf-8")
    (package / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    scan = execute_ability(
        {"id": "env", "type": "env.inspect", "config": {}},
        {"path": "pkg"}, {"agent": {"id": "test"}}, tmp_path, files_root=project)
    assert scan["path"] == "pkg"
    assert "pkg/src/app.py" in scan["files"]
    assert scan["manifests"][0]["path"] == "pkg/pyproject.toml"
    assert "pkg/pyproject.toml" in scan["summary"]


def test_env_create_validates_a_dry_run(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    result = execute_ability(
        {"id": "env", "type": "env.create", "config": {}},
        {"kind": "python", "install": True}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, dry_run=True, os_access=True)
    assert result["dry_run"] is True and result["kind"] == "python"
    assert result["install_command"] == ["-r", "requirements.txt"]
    with pytest.raises(ToolError, match="OS access"):
        execute_ability(
            {"id": "env", "type": "env.create", "config": {}}, {"kind": "python"},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, dry_run=True)


def test_env_create_installs_from_a_setup_cfg_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "setup.cfg").write_text("[metadata]\nname = demo\n", encoding="utf-8")
    result = execute_ability(
        {"id": "env", "type": "env.create", "config": {}},
        {"kind": "python", "install": True}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, dry_run=True, os_access=True)
    assert result["kind"] == "python"
    assert result["install_command"] == ["-e", "."]


@pytest.mark.skipif(os.name == "nt", reason="POSIX virtualenv layout")
def test_env_run_puts_the_virtual_environment_on_path(tmp_path):
    project = tmp_path / "project"
    scripts = project / ".venv" / "bin"
    scripts.mkdir(parents=True)
    (project / ".venv" / "pyvenv.cfg").write_text("version = 3.12.1\n", encoding="utf-8")
    fake = scripts / "python"
    fake.write_text("#!/bin/sh\nprintf 'venv:%s' \"$VIRTUAL_ENV\"\n", encoding="utf-8")
    fake.chmod(0o755)
    result = execute_ability(
        {"id": "run", "type": "env.run", "config": {}},
        {"command": ["python"]}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, os_access=True)
    assert result["ok"] is True
    assert result["venv"] == ".venv" and "venv:" in result["stdout"]


def test_env_run_detects_a_lane_specific_virtual_environment(tmp_path):
    project = tmp_path / "project"
    scripts = project / ".venv-gil" / "bin"
    scripts.mkdir(parents=True)
    (project / ".venv-gil" / "pyvenv.cfg").write_text(
        "version = 3.14.0\n", encoding="utf-8")
    fake = scripts / "python"
    fake.write_text(
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'Python 3.14.0'; exit 0; fi\n"
        "printf 'lane:%s' \"$VIRTUAL_ENV\"\n", encoding="utf-8")
    fake.chmod(0o755)
    result = execute_ability(
        {"id": "run", "type": "env.run", "config": {}},
        {"command": ["python"]}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, os_access=True)
    assert result["ok"] is True
    assert result["venv"] == ".venv-gil" and "lane:" in result["stdout"]
    assert result["python"].endswith(".venv-gil/bin/python")


def test_a_project_command_does_not_inherit_studios_virtual_environment(
        tmp_path, monkeypatch):
    host = tmp_path / "host-venv"
    (host / "bin").mkdir(parents=True)
    monkeypatch.setenv("VIRTUAL_ENV", str(host))
    monkeypatch.setenv("PATH", str(host / "bin") + os.pathsep + os.environ.get("PATH", ""))
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability(
        {"id": "run", "type": "env.run", "config": {}},
        {"command": ["sh", "-c", "printf 'venv:%s' \"$VIRTUAL_ENV\""]},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is True
    assert result["stdout"] == "venv:"


def test_shell_exec_puts_the_project_venv_on_path(tmp_path):
    project = tmp_path / "project"
    scripts = project / ".venv" / "bin"
    scripts.mkdir(parents=True)
    (project / ".venv" / "pyvenv.cfg").write_text("version = 3.12.1\n", encoding="utf-8")
    fake = scripts / "python"
    fake.write_text("#!/bin/sh\nprintf 'lane:%s' \"$VIRTUAL_ENV\"\n", encoding="utf-8")
    fake.chmod(0o755)
    result = execute_ability(
        {"id": "shell", "type": "shell.exec", "config": {}},
        {"command": "python"}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, os_access=True)
    assert result["ok"] is True and result["venv"] == ".venv"
    assert "lane:" in result["stdout"]


def test_shell_exec_uses_cwd_and_reports_a_failed_cd(tmp_path):
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    result = execute_ability(
        {"id": "shell", "type": "shell.exec", "config": {}},
        {"command": "pwd", "cwd": "sub"}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, os_access=True)
    assert result["ok"] is True and result["cwd"] == "sub"
    assert result["stdout"].strip().endswith("/sub")

    missing = execute_ability(
        {"id": "shell", "type": "shell.exec", "config": {}},
        {"command": "cd /definitely/missing-mariana-path && echo started; echo finished"},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert missing["returncode"] == 0 and "finished" in missing["stdout"]
    assert missing["ok"] is False and "cd" in missing["warning"]


def test_shell_exec_streams_output_before_the_command_returns(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    chunks = []
    result = execute_ability(
        {"id": "shell", "type": "shell.exec", "config": {}},
        {"command": "printf 'first line\\n'; printf 'second line\\n'"},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True,
        on_output=lambda stream, chunk: chunks.append((stream, chunk)),
    )
    assert result["ok"] is True and "second line" in result["stdout"]
    assert any(stream == "stdout" and "first line" in chunk for stream, chunk in chunks)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell syntax")
def test_project_commands_flush_python_progress_to_the_stream(tmp_path):
    result = execute_ability(
        {"id": "shell", "type": "shell.exec", "config": {}},
        {"command": "printf '%s' \"${PYTHONUNBUFFERED-unset}\""},
        {"agent": {"id": "test"}}, tmp_path, os_access=True)
    assert result["ok"] is True
    assert result["stdout"] == "1"


def test_shell_exec_reports_a_clamped_timeout(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    command = f"{shlex.quote(sys.executable)} -c 'print(1)'"
    result = execute_ability(
        {"id": "shell", "type": "shell.exec", "config": {}},
        {"command": command, "timeout": 900}, {"agent": {"id": "test"}}, tmp_path,
        files_root=project, os_access=True)
    assert result["ok"] is True
    assert result["timeout"] == 600
    assert result["timeout_requested"] == 900 and result["timeout_clamped"] is True


def test_browser_act_validates_actions_and_requires_os_access(tmp_path):
    with pytest.raises(ToolError, match="OS access"):
        execute_ability(
            {"id": "act", "type": "browser.act", "config": {}},
            {"url": "https://example.com"}, {"agent": {"id": "test"}}, tmp_path)
    result = execute_ability(
        {"id": "act", "type": "browser.act", "config": {}},
        {"url": "https://example.com",
         "actions": [{"type": "click", "selector": "#go"},
                     {"type": "wait", "ms": 50}]},
        {"agent": {"id": "test"}}, tmp_path, dry_run=True, os_access=True)
    assert [item["type"] for item in result["actions"]] == ["click", "wait"]
    with pytest.raises(ToolError, match="Unknown browser action"):
        execute_ability(
            {"id": "act", "type": "browser.act", "config": {}},
            {"url": "https://example.com", "actions": [{"type": "evaluate"}]},
            {"agent": {"id": "test"}}, tmp_path, dry_run=True, os_access=True)


def test_browser_act_validates_advanced_actions_in_dry_run(tmp_path):
    result = execute_ability(
        {"id": "act", "type": "browser.act", "config": {}},
        {"url": "https://example.com", "actions": [
            {"type": "dblclick", "selector": "#a"},
            {"type": "rightclick", "selector": "#a"},
            {"type": "type", "selector": "#field", "value": "hi"},
            {"type": "clear", "selector": "#field"},
            {"type": "drag", "selector": "#a", "target": "#b"},
            {"type": "mouse_click", "x": 10, "y": 20, "button": "right",
             "click_count": 2},
            {"type": "key_down", "key": "Shift"},
            {"type": "wait_for_text", "text": "Done"},
            {"type": "wait_for_load_state", "state": "networkidle"},
            {"type": "wait_for_url", "pattern": "**/done"},
            {"type": "download", "selector": "#dl", "path": "out.bin"},
        ]},
        {"agent": {"id": "test"}}, tmp_path, dry_run=True, os_access=True)
    actions = result["actions"]
    assert [item["type"] for item in actions] == [
        "dblclick", "rightclick", "type", "clear", "drag", "mouse_click",
        "key_down", "wait_for_text", "wait_for_load_state", "wait_for_url",
        "download"]
    assert actions[2]["value"] == "hi"
    assert actions[4]["target"] == "#b"
    assert actions[5]["button"] == "right" and actions[5]["click_count"] == 2
    assert actions[6]["key"] == "Shift"
    assert actions[8]["state"] == "networkidle"
    assert actions[-1]["path"].endswith("out.bin")
    with pytest.raises(ToolError, match="drag.*target"):
        execute_ability(
            {"id": "act", "type": "browser.act", "config": {}},
            {"url": "https://example.com", "actions": [
                {"type": "drag", "selector": "#a"}]},
            {"agent": {"id": "test"}}, tmp_path, dry_run=True, os_access=True)
    with pytest.raises(ToolError, match="download.*needs a path"):
        execute_ability(
            {"id": "act", "type": "browser.act", "config": {}},
            {"url": "https://example.com", "actions": [
                {"type": "download", "selector": "#dl"}]},
            {"agent": {"id": "test"}}, tmp_path, dry_run=True, os_access=True)


@pytest.mark.skipif(os.name == "nt", reason="a POSIX script stands in for Chromium")
def test_browser_screenshot_normalises_an_unsupported_image_suffix(tmp_path):
    result = execute_ability(
        {"id": "shot", "type": "browser.screenshot", "config": {}},
        {"url": "https://example.com", "path": "shots/page.webp"},
        {"agent": {"id": "test"}}, tmp_path, dry_run=True, os_access=True)
    assert result["dry_run"] is True
    assert result["path"].endswith(".png")


def test_browser_screenshot_falls_back_to_a_chromium_binary(tmp_path, monkeypatch):
    fake = tmp_path / "chromium"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import pathlib, sys\n"
        "for arg in sys.argv[1:]:\n"
        "    if arg.startswith('--screenshot='):\n"
        "        pathlib.Path(arg.split('=', 1)[1]).write_bytes(bytes.fromhex(\n"
        f"            '{png_bytes(3, 2).hex()}'))\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("MARIANA_BROWSER_BIN", str(fake))
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    result = execute_ability(
        {"id": "shot", "type": "browser.screenshot", "config": {}},
        {"url": "http://127.0.0.1:1/", "path": "shots/page.png"},
        {"agent": {"id": "test"}}, tmp_path, os_access=True)
    assert result["ok"] is True and result["engine"] == "chromium"
    assert result["width"] == 3 and result["height"] == 2
    assert (tmp_path / "agent-workspace" / "files" / "shots" / "page.png").is_file()


class _FakeLocator:
    def all(self):
        return []


class _FakePage:
    url = "https://example.com/"

    def goto(self, *args, **kwargs):
        return None

    def wait_for_load_state(self, *args, **kwargs):
        return None

    def wait_for_timeout(self, *args, **kwargs):
        return None

    def on(self, *args, **kwargs):
        return None

    def title(self):
        return "Example page"

    def inner_text(self, selector):
        return "Rendered text"

    def locator(self, selector):
        return _FakeLocator()

    def screenshot(self, path=None, **kwargs):
        Path(path).write_bytes(png_bytes(3, 2))


class _FakeBrowserContext:
    def route(self, pattern, handler):
        return None

    def new_page(self):
        return _FakePage()

    def close(self):
        return None


class _FakeBrowser:
    def new_context(self, **kwargs):
        return _FakeBrowserContext()

    def close(self):
        return None


class _FakePlaywright:
    def __init__(self, chromium):
        self.chromium = chromium

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_playwright(monkeypatch, chromium):
    """Install a fake ``playwright.sync_api`` module for a thrown-away browser."""
    module = types.ModuleType("playwright.sync_api")
    module.sync_playwright = lambda: _FakePlaywright(chromium)
    parent = types.ModuleType("playwright")
    parent.sync_api = module
    monkeypatch.setitem(sys.modules, "playwright", parent)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", module)
    return chromium


def test_browser_fetch_uses_a_system_channel_when_the_bundle_is_missing(
        tmp_path, monkeypatch):
    class Chromium:
        def __init__(self):
            self.calls = []

        def launch(self, **options):
            self.calls.append(options)
            if options.get("channel") != "chrome":
                raise RuntimeError(
                    "Executable doesn't exist at ~/.cache/ms-playwright/chromium-1")
            return _FakeBrowser()

    chromium = _fake_playwright(monkeypatch, Chromium())
    result = execute_ability(
        {"id": "browser", "type": "browser.fetch", "config": {}},
        {"url": "https://example.com/"}, {"agent": {"id": "test"}}, tmp_path,
        os_access=True)
    assert result["engine"] == "playwright"
    assert result["title"] == "Example page" and result["text"] == "Rendered text"
    assert chromium.calls[0]["channel"] == "chromium"
    assert chromium.calls[-1]["channel"] == "chrome"
    assert all("--disable-dev-shm-usage" in call["args"] for call in chromium.calls)


def test_browser_act_reports_the_install_command_when_no_browser_starts(
        tmp_path, monkeypatch):
    class Chromium:
        def launch(self, **options):
            raise RuntimeError("Executable doesn't exist at ~/.cache/ms-playwright/chromium-1")

    _fake_playwright(monkeypatch, Chromium())
    with pytest.raises(ToolError, match="playwright install chromium"):
        execute_ability(
            {"id": "act", "type": "browser.act", "config": {}},
            {"url": "https://example.com/",
             "actions": [{"type": "click", "selector": "#go"}]},
            {"agent": {"id": "test"}}, tmp_path, os_access=True)


def test_browser_act_without_actions_falls_back_to_http_text(tmp_path, monkeypatch):
    class Chromium:
        def launch(self, **options):
            raise RuntimeError("Executable doesn't exist at ~/.cache/ms-playwright/chromium-1")

    _fake_playwright(monkeypatch, Chromium())
    provider = mock_provider({
        ("GET", "/page"): lambda handler, payload: (
            200, b"<html><head><title>Page</title></head>"
                 b"<body><p>Fallback text</p></body></html>",
            {"Content-Type": "text/html"}),
    })
    with serving(provider) as base:
        result = execute_ability(
            {"id": "act", "type": "browser.act", "config": {}},
            {"url": base + "/page"}, {"agent": {"id": "test"}}, tmp_path,
            os_access=True)
    assert result["engine"] == "http" and result["actions"] == []
    assert "Fallback text" in result["text"]


@pytest.mark.skipif(os.name == "nt", reason="a POSIX script stands in for Chromium")
def test_browser_screenshot_uses_a_binary_when_playwright_cannot_launch(
        tmp_path, monkeypatch):
    fake = tmp_path / "chromium"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import pathlib, sys\n"
        "for arg in sys.argv[1:]:\n"
        "    if arg.startswith('--screenshot='):\n"
        "        pathlib.Path(arg.split('=', 1)[1]).write_bytes(bytes.fromhex(\n"
        f"            '{png_bytes(3, 2).hex()}'))\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("MARIANA_BROWSER_BIN", str(fake))

    class Chromium:
        def launch(self, **options):
            raise RuntimeError("Executable doesn't exist at ~/.cache/ms-playwright/chromium-1")

    _fake_playwright(monkeypatch, Chromium())
    result = execute_ability(
        {"id": "shot", "type": "browser.screenshot", "config": {}},
        {"url": "http://127.0.0.1:1/", "path": "shots/page.png"},
        {"agent": {"id": "test"}}, tmp_path, os_access=True)
    assert result["ok"] is True and result["engine"] == "chromium"
    assert result["width"] == 3 and result["height"] == 2
    assert (tmp_path / "agent-workspace" / "files" / "shots" / "page.png").is_file()


def test_vision_analyze_accepts_an_empty_question_and_uses_the_default(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "shot.png").write_bytes(png_bytes())
    result = execute_ability(
        {"id": "vision", "type": "vision.analyze",
         "config": {"endpoint": "https://vision.example/v1", "model": "fake-vision"}},
        {"path": "shot.png", "question": ""},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, dry_run=True,
        os_access=True)
    assert result["dry_run"] is True
    assert result["question"].startswith("Describe this screenshot")


def test_vision_analyze_uses_a_configured_endpoint_without_leaking_the_key(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "shot.png").write_bytes(png_bytes())
    provider = mock_provider({
        ("POST", "/v1/chat/completions"): lambda handler, payload: (
            200, {"choices": [{"message": {"content": "A red square."}}],
                  "usage": {"total_tokens": 9}}),
    })
    with serving(provider) as base:
        result = execute_ability(
            {"id": "vision", "type": "vision.analyze",
             "config": {"endpoint": base + "/v1/chat/completions", "model": "fake-vision"}},
            {"path": "shot.png", "question": "What is shown?"},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is True and result["answer"] == "A red square."
    assert result["has_api_key"] is False and result["model"] == "fake-vision"
    assert result["host"] == "127.0.0.1"
    # A model cannot redirect the image by supplying its own endpoint/model.
    with pytest.raises(ToolError, match="endpoint and model"):
        execute_ability(
            {"id": "vision", "type": "vision.analyze", "config": {}},
            {"path": "shot.png", "question": "What?",
             "endpoint": base + "/v1/chat/completions", "model": "attacker-model"},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)


def test_browser_fetch_requires_os_access(tmp_path):
    with pytest.raises(ToolError, match="OS access"):
        execute_ability(
            {"id": "browser", "type": "browser.fetch", "config": {}},
            {"url": "http://127.0.0.1:1/"}, {"agent": {"id": "test"}}, tmp_path,
            os_access=False,
        )


def test_browser_fetch_falls_back_to_http_text(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr("mariana.agents.tools.shutil.which", lambda name: None)
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    provider = mock_provider({
        ("GET", "/page"): lambda handler, payload: (
            200, b"<html><head><title>Page</title></head><body><p>Fallback text</p></body></html>",
            {"Content-Type": "text/html"}),
    })
    with serving(provider) as base:
        result = execute_ability(
            {"id": "browser", "type": "browser.fetch", "config": {}},
            {"url": base + "/page"}, {"agent": {"id": "test"}}, tmp_path,
            os_access=True,
        )
    assert result["engine"] == "http"
    assert "Fallback text" in result["text"]
    assert "No headless browser" in result["note"]


def test_browser_fetch_uses_a_chromium_binary(tmp_path, monkeypatch):
    fake = tmp_path / "chromium"
    fake.write_text(
        "#!/bin/sh\nprintf '<html><head><title>Example</title></head>"
        "<body><p>Hello rendered</p></body></html>'\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setattr("mariana.agents.tools.shutil.which",
                        lambda name: str(fake) if name == "chromium" else None)
    result = execute_ability(
        {"id": "browser", "type": "browser.fetch", "config": {}},
        {"url": "http://127.0.0.1:1/"}, {"agent": {"id": "test"}}, tmp_path,
        os_access=True,
    )
    assert result["engine"] == "chromium"
    assert result["title"] == "Example"
    assert "Hello rendered" in result["text"]


def test_an_invalid_news_feed_reports_an_actionable_error(tmp_path):
    provider = mock_provider({
        ("GET", "/not-a-feed"): lambda handler, payload: (
            200, b"<html><body>not a feed</body></html>",
            {"Content-Type": "text/html"}),
    })
    with serving(provider) as base:
        with pytest.raises(ToolError, match="RSS or Atom"):
            execute_ability(
                {"id": "news", "type": "news.headlines", "config": {"allow_private": True}},
                {"url": base + "/not-a-feed"}, {"agent": {"id": "test"}}, tmp_path,
            )


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell syntax")
def test_os_access_enables_shell_without_the_environment_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    ability = {"id": "probe", "type": "shell.exec", "config": {}}
    result = execute_ability(ability, {"command": "printf os-access"},
                             {"agent": {"id": "test"}}, tmp_path, os_access=True)
    assert result["ok"] is True and result["stdout"] == "os-access"
    with pytest.raises(ToolError, match="OS access|disabled"):
        execute_ability(ability, {"command": "printf blocked"},
                        {"agent": {"id": "test"}}, tmp_path, os_access=False)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell syntax")
def test_shell_does_not_inherit_the_free_threaded_lane_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    ability = {"id": "probe", "type": "shell.exec", "config": {}}

    def child_gil() -> str:
        result = execute_ability(
            ability, {"command": "printf '%s' \"${PYTHON_GIL-unset}\""},
            {"agent": {"id": "test"}}, tmp_path, os_access=True,
        )
        assert result["ok"] is True
        return result["stdout"]

    # The nogil lane exports this to its own interpreter; a regular python3
    # aborts before running a script when it inherits the value.
    monkeypatch.setenv("PYTHON_GIL", "0")
    assert child_gil() == "unset"
    monkeypatch.setenv("PYTHON_GIL", "false")
    assert child_gil() == "unset"
    # An explicit request to re-enable the GIL is still honoured.
    monkeypatch.setenv("PYTHON_GIL", "1")
    assert child_gil() == "1"


def test_os_access_allows_private_http(tmp_path):
    provider = mock_provider({("GET", "/ok"): lambda handler, payload: (200, {"ok": True})})
    with serving(provider) as base:
        result = execute_ability(
            {"id": "fetch", "type": "http.fetch", "config": {}},
            {"url": base + "/ok"}, {"agent": {"id": "test"}}, tmp_path,
            os_access=True,
        )
    assert result["ok"] is True and result["json"] == {"ok": True}


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX-specific")
def test_shell_timeout_stops_the_whole_process_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability(
        {"id": "probe", "type": "shell.exec", "config": {}},
        {"command": "printf started; sleep 1.25; touch late.txt", "timeout": 1},
        {"agent": {"id": "test"}}, tmp_path, files_root=project,
    )
    assert result["ok"] is False and result["timed_out"] is True
    assert "timed out" in result["error"]
    # Output produced before the deadline is kept instead of discarded.
    assert result["stdout"] == "started"
    time.sleep(0.4)
    assert not (project / "late.txt").exists()


def test_dry_run_http_fetch_returns_the_real_shape_without_dns(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("test mode must not resolve DNS")

    monkeypatch.setattr("mariana.agents.tools.socket.getaddrinfo", no_network)
    fetch = {"id": "fetch", "type": "http.fetch", "config": {}}
    context = {"agent": {"id": "test"}}
    raw = execute_ability(
        fetch, {"url": "https://example.com/api"}, context, tmp_path, dry_run=True,
    )
    assert raw["ok"] is True and raw["status"] == 200
    assert "example.com" in raw["body"] and raw["json"]["dry_run"] is True
    text = execute_ability(
        fetch, {"url": "https://example.com/page", "extract": "text"},
        context, tmp_path, dry_run=True,
    )
    assert text["text"].startswith("[test mode]") and "body" not in text
    with pytest.raises(ToolError, match="Private addresses"):
        execute_ability(fetch, {"url": "http://127.0.0.1/"}, context, tmp_path, dry_run=True)


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX-specific")
def test_shell_cancellation_stops_the_whole_process_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    project = tmp_path / "project"
    project.mkdir()
    cancelled = threading.Event()
    outcome = {}

    def work():
        try:
            execute_ability(
                {"id": "probe", "type": "shell.exec", "config": {}},
                {"command": "sleep 0.4; touch cancelled-late.txt", "timeout": 30},
                {"agent": {"id": "test"}}, tmp_path, files_root=project,
                cancelled=cancelled,
            )
        except ToolError as error:
            outcome["error"] = str(error)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    time.sleep(0.1)
    cancelled.set()
    thread.join(timeout=5)
    assert not thread.is_alive() and "cancelled" in outcome.get("error", "").lower()
    time.sleep(0.4)
    assert not (project / "cancelled-late.txt").exists()


def test_edit_text_keeps_whitespace_and_quotes():
    assert normalise_tool_arguments("file.edit", {
        "path": "src/app.py", "old": "    pass\n", "new": "        pass\n",
    })["old"] == "    pass\n"
    assert normalise_tool_arguments("file.edit", {
        "path": "src/app.py", "old": "'x'", "new": "\"y\"",
    })["new"] == "\"y\""


def test_timeout_arguments_fail_with_an_actionable_error(tmp_path):
    shell = {"id": "probe", "type": "shell.exec", "config": {}}
    for value in ("soon", float("inf")):
        with pytest.raises(ToolError, match="timeout must be"):
            execute_ability(shell, {"command": "printf x", "timeout": value},
                            {"agent": {"id": "test"}}, tmp_path, os_access=True)
    for value in ("30s", "30\n<｜｜DSML｜｜ </"):
        result = execute_ability(shell, {"command": "printf x", "timeout": value},
                                 {"agent": {"id": "test"}}, tmp_path, os_access=True)
        assert result["ok"] is True and result["stdout"] == "x"
    with pytest.raises(ToolError, match="timeout must be"):
        execute_ability({"id": "fetch", "type": "http.fetch", "config": {}},
                        {"url": "https://example.com", "timeout": "soon"},
                        {"agent": {"id": "test"}}, tmp_path)


def test_process_output_capture_keeps_a_bounded_tail():
    captured = []
    _capture_stream(io.StringIO("abcdefghij"), captured, limit=4)
    assert captured[1] == 10
    assert captured[0].endswith("ghij")
    assert "6 characters omitted" in captured[0]


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell syntax")
def test_shell_output_truncation_keeps_both_ends_and_reports_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    result = execute_ability(
        {"id": "probe", "type": "shell.exec", "config": {}},
        {"command": "printf BEGIN; yes x | head -c 70000; printf END"},
        {"agent": {"id": "test"}}, tmp_path, os_access=True,
    )
    assert result["ok"] is True and result["stdout_truncated"] is True
    assert result["stdout"].startswith("BEGIN")
    assert result["stdout"].endswith("END")
    assert "characters omitted" in result["stdout"]


def test_tool_arguments_accept_bare_strings_and_alias_spellings():
    assert normalise_tool_arguments("file.search", "needle") == {"query": "needle"}
    assert normalise_tool_arguments("file.read", {"filePath": "src/main.py", "offset": "10",
                                                  "limit": "5"}) == {
        "path": "src/main.py", "start_line": 10, "end_line": 14,
    }
    assert normalise_tool_arguments("file.search", {
        "q": "needle", "include_pattern": "*.py", "maxResults": "20",
    }) == {"query": "needle", "include": "*.py", "max_results": 20}
    assert normalise_tool_arguments("file.write", {
        "file_path": "notes.txt", "contents": "body",
    }) == {"path": "notes.txt", "content": "body"}
    assert normalise_tool_arguments("agent.swarm", "read main.py") == {
        "task": "read main.py"}
    assert normalise_tool_arguments("agent.swarm", {"input": "check the tests"}) == {
        "task": "check the tests"}
    assert normalise_tool_arguments("file.list", {
        "path": "tools/mapinate</｜｜DSML｜｜>",
        "max_entries": "300</｜｜DSML｜｜>",
        "recursive": "true</｜｜DSML｜｜>",
    }) == {"path": "tools/mapinate", "max_entries": 300, "recursive": True}
    assert normalise_tool_arguments("file.read", {
        "path": "tools/mapinate/index.php",
        "start_line": "1｜｜DSML｜｜ parameter>",
    }) == {"path": "tools/mapinate/index.php", "start_line": 1}

    assert resolve_tool_id("file_search", ["file.read", "file.search"]) == "file.search"
    assert resolve_tool_id("file.search", ["file.read", "file.search"]) == "file.search"
    assert resolve_tool_id("file.orphan", ["file.read", "file.search"]) == ""


def test_nested_input_wrappers_are_unwrapped_without_losing_real_params():
    assert normalise_tool_arguments(
        "file.read", {"input": {"path": "massextract/gui.py"}},
    ) == {"path": "massextract/gui.py"}
    assert normalise_tool_arguments(
        "file.read", {"input": {"input": {"path": "a.py"}}},
    ) == {"path": "a.py"}
    assert normalise_tool_arguments(
        "file.read", {"arguments": '{"filePath": "src/app.py", "startLine": "2"}'},
    ) == {"path": "src/app.py", "start_line": 2}
    assert normalise_tool_arguments(
        "file.write", {"input": {"path": "a.txt", "content": "hi"}},
    ) == {"path": "a.txt", "content": "hi"}
    assert normalise_tool_arguments(
        "file.read", {"input": {"path": "a.py"}, "start_line": "3"},
    ) == {"path": "a.py", "start_line": 3}
    # A real free-form params key and an external tool's declared input param
    # keep their values instead of being mistaken for wrappers.
    assert normalise_tool_arguments(
        "sqlite.query", {"path": "db.sqlite", "sql": "select 1", "params": [1]},
    ) == {"path": "db.sqlite", "sql": "select 1", "params": [1]}
    assert normalise_tool_arguments(
        "math.eval", {"input": {"expression": "1 + 1"}},
    ) == {"expression": "1 + 1"}
    assert normalise_tool_arguments(
        "http.fetch", {"url": "https://x", "payload": {"a": 1}},
    ) == {"url": "https://x", "body": {"a": 1}}
    assert normalise_tool_arguments(
        "custom:echo", {"input": {"nested": 1}}, [{"key": "input", "type": "json"}],
    ) == {"input": {"nested": 1}}


def test_tool_input_reference_marks_required_and_capability_keys():
    assert format_tool_inputs("file.read") == (
        "path (required), start_line, end_line, max_chars, symbol, ranges")
    assert format_tool_inputs("file.write") == (
        "path (required), content (required), expected_sha256")
    assert format_tool_inputs(
        "spill.read", [{"key": "spill_id"}, {"key": "offset"}],
    ) == "spill_id (required), offset"
    assert format_tool_inputs("unknown.tool", [], "none") == "none"
    hint = tool_failure_hint(
        "file.read", "file.read is missing path. Required input keys: path")
    assert "directly inside input" in hint


def test_missing_required_tool_arguments_are_reported_by_canonical_key():
    assert missing_required_arguments("file.search", {}) == ["query"]
    assert missing_required_arguments(
        "file.search", normalise_tool_arguments("file.search", {"q": "x"})) == []
    assert missing_required_arguments("file.read", {"path": "   "}) == ["path"]
    assert missing_required_arguments(
        "file.write", normalise_tool_arguments("file.write", {"path": "a.txt"})) == ["content"]
    assert missing_required_arguments("time.now", {}) == []


def test_required_arguments_accept_ability_config_and_intentional_empty_values():
    assert missing_required_arguments(
        "http.fetch", {}, {"url": "https://example.com"}) == []
    assert missing_required_arguments(
        "file.write", {"path": "a.txt"}, {"content": "from config"}) == []
    assert missing_required_arguments("file.write", {"path": "a.txt", "content": ""}) == []
    assert missing_required_arguments(
        "file.edit", {"path": "a.txt", "old": "x", "new": ""}) == []
    assert missing_required_arguments(
        "file.edit", {"path": "a.txt", "old": "x"}) == ["new"]


def test_execute_ability_refuses_a_write_without_content(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    ability = {"id": "write", "type": "file.write", "config": {}}
    with pytest.raises(ToolError, match="missing content"):
        execute_ability(ability, {"path": "blank.txt"}, {}, tmp_path, files_root=project)
    assert not (project / "blank.txt").exists()

    execute_ability(ability, {"path": "blank.txt", "content": ""}, {}, tmp_path,
                    files_root=project)
    assert (project / "blank.txt").read_text(encoding="utf-8") == ""


def test_execute_ability_uses_config_for_required_arguments_and_allows_deletion(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    execute_ability({"id": "write", "type": "file.write",
                     "config": {"content": "from config"}}, {"path": "config.txt"},
                    {}, tmp_path, files_root=project)
    assert (project / "config.txt").read_text(encoding="utf-8") == "from config"

    (project / "edit.txt").write_text("alpha beta", encoding="utf-8")
    execute_ability({"id": "edit", "type": "file.edit", "config": {}},
                    {"path": "edit.txt", "old": " beta", "new": ""},
                    {}, tmp_path, files_root=project)
    assert (project / "edit.txt").read_text(encoding="utf-8") == "alpha"


def test_git_search_falls_back_for_python_regex_syntax(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    (project / "a.txt").write_text("abc123\n", encoding="utf-8")

    result = run(tmp_path, "file.search", {"query": r"\d+", "regex": True})

    assert result["engine"] == "python"
    assert any("123" in item["text"] for item in result["matches"])


def test_file_tree_honours_a_subfolder_path(tmp_path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "other").mkdir()
    (project / "src" / "a.py").write_text("print('a')\n", encoding="utf-8")
    (project / "other" / "b.py").write_text("print('b')\n", encoding="utf-8")

    result = run(tmp_path, "file.tree", {"path": "src"})

    paths = {item["path"] for item in result["entries"]}
    assert "src/a.py" in paths
    assert "other/b.py" not in paths
    assert all(path.startswith("src/") for path in paths)


def test_a_huge_numeric_argument_is_ignored_instead_of_raising():
    parsed = normalise_tool_arguments("file.read", {
        "path": "a.py", "limit": "1e309",
    })
    assert parsed["path"] == "a.py"
    assert parsed["limit"] == "1e309"


def test_a_read_limit_without_a_start_reads_from_the_first_line():
    parsed = normalise_tool_arguments("file.read", {"path": "a.py", "limit": 5})
    assert parsed["end_line"] == 5
    assert "limit" not in parsed


# -- edge cases: paths, writes and read ranges ------------------------------

def test_file_tools_reject_empty_or_unresolvable_paths(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    for value in ("", "   ", None):
        with pytest.raises(ToolError):
            execute_ability({"id": "p", "type": "file.read"}, {"path": value},
                            {}, tmp_path, files_root=project)
    for value in ("a\x00b", "a\ud800b"):
        with pytest.raises(ToolError, match="resolve|path"):
            execute_ability({"id": "p", "type": "file.read"}, {"path": value},
                            {}, tmp_path, files_root=project)


def test_file_read_and_write_stay_inside_the_sandbox(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    for tool, payload in [
        ("file.read", {"path": "../outside.txt"}),
        ("file.write", {"path": "../outside.txt", "content": "changed"}),
        ("file.read", {"path": str(outside)}),
        ("file.write", {"path": str(outside), "content": "changed"}),
    ]:
        with pytest.raises(ToolError, match="outside"):
            execute_ability({"id": "p", "type": tool}, payload, {}, tmp_path,
                            files_root=project)
    assert outside.read_text(encoding="utf-8") == "secret"


def test_file_write_creates_parents_and_preserves_exact_bytes(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    payload = "alpha\r\nbeta\n\u2603\n"
    result = run(tmp_path, "file.write", {"path": "nested/dir/file.txt", "content": payload})
    assert result["written"] is True and result["bytes"] == len(payload.encode("utf-8"))
    assert (project / "nested/dir/file.txt").read_bytes() == payload.encode("utf-8")
    assert not list((project / "nested/dir").glob("*.tmp"))


def test_file_write_rejects_directory_targets_and_file_parents(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "folder").mkdir()
    (project / "plain").write_text("file", encoding="utf-8")
    with pytest.raises(ToolError, match="directory|not a file"):
        run(tmp_path, "file.write", {"path": "folder", "content": "x"})
    with pytest.raises(ToolError, match="directory|not a file|parent"):
        run(tmp_path, "file.write", {"path": "plain/child.txt", "content": "x"})
    assert (project / "plain").read_text(encoding="utf-8") == "file"
    assert (project / "folder").is_dir()


def test_file_write_rejects_invalid_unicode_content(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(ToolError, match="UTF-8|unicode|surrogate"):
        run(tmp_path, "file.write", {"path": "bad.txt", "content": "x\ud800"})
    assert not (project / "bad.txt").exists()


def test_file_tools_protect_the_workspace_manifest(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    manifest = project / ".mariana-ide.json"
    manifest.write_text('{"id": "keep"}', encoding="utf-8")
    for tool, payload in [
        ("file.read", {"path": ".mariana-ide.json"}),
        ("file.write", {"path": ".mariana-ide.json", "content": "{}"}),
        ("file.edit", {"path": ".mariana-ide.json", "old": "keep", "new": "x"}),
        ("file.delete", {"path": ".mariana-ide.json"}),
    ]:
        with pytest.raises(ToolError, match="manifest"):
            run(tmp_path, tool, payload)
    assert manifest.read_text(encoding="utf-8") == '{"id": "keep"}'
    listed = run(tmp_path, "file.list", {"path": "."})
    assert ".mariana-ide.json" not in {item["path"] for item in listed["entries"]}


def test_file_read_handles_bom_crlf_invalid_utf8_and_missing_newline(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "bom.txt").write_bytes(b"\xef\xbb\xbfhello\n")
    assert run(tmp_path, "file.read", {"path": "bom.txt"})["content"] == "hello\n"
    (project / "crlf.txt").write_bytes(b"one\r\ntwo\r\n")
    crlf = run(tmp_path, "file.read", {"path": "crlf.txt"})
    assert crlf["content"] == "one\r\ntwo\r\n" and crlf["end_line"] == 2
    (project / "invalid.txt").write_bytes(b"ok\xff\n")
    assert "\ufffd" in run(tmp_path, "file.read", {"path": "invalid.txt"})["content"]
    (project / "tail.txt").write_text("one\ntwo", encoding="utf-8")
    tail = run(tmp_path, "file.read", {"path": "tail.txt"})
    assert tail["total_lines"] == 2 and tail["content"] == "one\ntwo"


def test_file_read_clamps_odd_line_ranges(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "lines.txt").write_text("a\nb\nc\n", encoding="utf-8")
    assert run(tmp_path, "file.read", {"path": "lines.txt", "start_line": 0})["content"].startswith("a")
    assert run(tmp_path, "file.read", {"path": "lines.txt", "start_line": "oops"})["content"].startswith("a")
    assert run(tmp_path, "file.read", {
        "path": "lines.txt", "start_line": 2, "end_line": 1,
    })["content"] == "b\n"
    beyond = run(tmp_path, "file.read", {
        "path": "lines.txt", "start_line": 2, "end_line": 99,
    })
    assert beyond["content"] == "b\nc\n" and beyond["end_line"] == 3
    past = run(tmp_path, "file.read", {"path": "lines.txt", "start_line": 99})
    assert past["content"] == "" and "past the end" in past["hint"]


def test_file_edit_edge_cases(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "folder").mkdir()
    path = project / "edit.txt"
    path.write_text("alpha beta alpha\n", encoding="utf-8")
    with pytest.raises(ToolError, match="occurs 2 times"):
        run(tmp_path, "file.edit", {"path": "edit.txt", "old": "alpha", "new": "gamma"})
    replaced = run(tmp_path, "file.edit", {
        "path": "edit.txt", "old": "alpha", "new": "gamma", "replace_all": True,
    })
    assert replaced["replacements"] == 2 and path.read_text(encoding="utf-8") == "gamma beta gamma\n"
    removed = run(tmp_path, "file.edit", {"path": "edit.txt", "old": "beta ", "new": ""})
    assert removed["changed"] is True and path.read_text(encoding="utf-8") == "gamma gamma\n"
    intact = path.read_text(encoding="utf-8")
    unchanged = run(tmp_path, "file.edit", {
        "path": "edit.txt", "old": "gamma gamma", "new": "gamma gamma",
    })
    assert unchanged["changed"] is False and path.read_text(encoding="utf-8") == intact
    with pytest.raises(ToolError, match="old"):
        run(tmp_path, "file.edit", {"path": "edit.txt", "old": "", "new": "x"})
    with pytest.raises(ToolError, match="not found"):
        run(tmp_path, "file.edit", {"path": "edit.txt", "old": "missing", "new": "x"})
    with pytest.raises(ToolError, match="File not found"):
        run(tmp_path, "file.edit", {"path": "folder", "old": "a", "new": "b"})


def test_file_edit_refuses_to_grow_past_the_limit(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    monkeypatch.setattr(tools_module, "MAX_FILE_BYTES", 8)
    project = tmp_path / "project"
    project.mkdir()
    path = project / "small.txt"
    path.write_text("a\n", encoding="utf-8")
    with pytest.raises(ToolError, match="exceeds|limit"):
        run(tmp_path, "file.edit", {"path": "small.txt", "old": "a", "new": "123456789"})
    assert path.read_text(encoding="utf-8") == "a\n"


def test_file_list_and_tree_edge_cases(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("print('a')\n", encoding="utf-8")
    (project / "b.txt").write_text("b\n", encoding="utf-8")
    single = run(tmp_path, "file.list", {"path": "a.py"})
    assert [item["path"] for item in single["entries"]] == ["a.py"]
    with pytest.raises(ToolError, match="traverse|sandbox"):
        run(tmp_path, "file.list", {"pattern": "../*"})
    clipped = run(tmp_path, "file.list", {"path": ".", "max_entries": 1})
    assert len(clipped["entries"]) == 1 and clipped["truncated"] is True
    with pytest.raises(ToolError, match="directory"):
        run(tmp_path, "file.tree", {"path": "a.py"})
    with pytest.raises(ToolError, match="directory|not found"):
        run(tmp_path, "file.tree", {"path": "missing"})
    shallow = run(tmp_path, "file.tree", {"depth": 1})
    assert {item["path"] for item in shallow["entries"]} == {"a.py", "b.txt"}


def test_csv_handles_empty_duplicate_headers_and_binary(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "empty.csv").write_text("", encoding="utf-8")
    empty = run(tmp_path, "csv.read", {"path": "empty.csv"})
    assert empty["columns"] == [] and empty["rows"] == [] and empty["row_count"] == 0

    (project / "dup.csv").write_text("name,name\nAda,Byron\n", encoding="utf-8")
    duplicate = run(tmp_path, "csv.read", {"path": "dup.csv"})
    assert duplicate["columns"] == ["name", "name_2"]
    assert duplicate["rows"] == [{"name": "Ada", "name_2": "Byron"}]

    (project / "wide.csv").write_text("a,b\n1,2,3\n", encoding="utf-8")
    wide = run(tmp_path, "csv.read", {"path": "wide.csv"})
    assert wide["columns"] == ["a", "b", "column_3"]
    assert wide["rows"] == [{"a": "1", "b": "2", "column_3": "3"}]

    (project / "binary.csv").write_bytes(b"\x00\x01")
    with pytest.raises(ToolError, match="not text|too large"):
        run(tmp_path, "csv.read", {"path": "binary.csv"})
    with pytest.raises(ToolError, match="not found"):
        run(tmp_path, "csv.read", {"path": "missing.csv"})


def test_sqlite_rejects_multiple_statements_and_handles_blobs(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(ToolError, match="not found"):
        run(tmp_path, "sqlite.query", {"sql": "SELECT 1"}, path="missing.db")

    connection = sqlite3.connect(project / "blob.db")
    connection.execute("CREATE TABLE payloads (id INTEGER PRIMARY KEY, body BLOB)")
    connection.execute("INSERT INTO payloads (body) VALUES (?)", (sqlite3.Binary(b"\x00\x01"),))
    connection.commit()
    connection.close()
    blob = run(tmp_path, "sqlite.query", {"sql": "SELECT id, body FROM payloads"},
               path="blob.db")
    assert blob["rows"] == [[1, "AAE="]]
    named = run(tmp_path, "sqlite.query", {
        "sql": "SELECT :value + 1 AS n", "params": {"value": 2},
    }, path="blob.db")
    assert named["rows"] == [[3]]

    with pytest.raises(ToolError, match="one statement"):
        run(tmp_path, "sqlite.query", {"sql": "SELECT 1; SELECT 2"}, path="blob.db")
    with pytest.raises(ToolError, match="10,000"):
        run(tmp_path, "sqlite.query", {"sql": "SELECT 1" + "x" * 10_000}, path="blob.db")
    with pytest.raises(ToolError, match="list or object"):
        run(tmp_path, "sqlite.query", {"sql": "SELECT 1", "params": "nope"},
            path="blob.db")


@pytest.mark.skipif(not shutil.which("git"), reason="git is not installed")
def test_git_inspect_handles_an_empty_repository_and_staged_diff(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    status = run(tmp_path, "git.inspect", {"action": "status"})
    assert status["repository"] is True and status["files"] == []
    log = run(tmp_path, "git.inspect", {"action": "log"})
    assert log["repository"] is True and log["commits"] == []

    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=project, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=project, check=True)
    (project / "a.txt").write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=project, check=True)
    staged = run(tmp_path, "git.inspect", {"action": "diff", "staged": True})
    assert "+one" in staged["diff"] and staged["staged"] is True
    assert staged["repository"] is True

    with pytest.raises(ToolError, match="outside"):
        run(tmp_path, "git.inspect", {"action": "diff", "path": "../outside.txt"})


def test_memory_actions_are_scoped_and_handle_none_values(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    run(tmp_path, "memory", {"action": "set", "key": "note", "value": {"a": 1}})
    fetched = run(tmp_path, "memory", {"action": "get", "key": "note"})
    assert fetched["found"] is True and fetched["value"] == {"a": 1}
    listed = run(tmp_path, "memory", {"action": "list"})
    assert listed["keys"] == ["note"]

    run(tmp_path, "memory", {"action": "set", "key": "empty", "value": None})
    deleted = run(tmp_path, "memory", {"action": "delete", "key": "empty"})
    assert deleted["deleted"] is True
    assert run(tmp_path, "memory", {"action": "get", "key": "empty"})["found"] is False

    with pytest.raises(ToolError, match="key"):
        run(tmp_path, "memory", {})
    with pytest.raises(ToolError, match="get, set, list"):
        run(tmp_path, "memory", {"action": "clear", "key": "note"})

    other = execute_ability(
        {"id": "p", "type": "memory"}, {"action": "get", "key": "note"},
        {"agent": {"id": "other"}}, tmp_path, files_root=project,
    )
    assert other["found"] is False

    dry = execute_ability(
        {"id": "p", "type": "memory"}, {"action": "set", "key": "dry", "value": 1},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, dry_run=True,
    )
    assert dry["dry_run"] is True
    assert run(tmp_path, "memory", {"action": "get", "key": "dry"})["found"] is False


def test_concurrent_memory_writes_keep_every_key(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    workers = 8
    start = threading.Barrier(workers)
    failures: list[Exception] = []

    # A slow read widens the read-modify-write window, so a missing lock loses
    # keys deterministically instead of relying on thread scheduling luck.
    real_read_text = Path.read_text

    def slow_read_text(self, *args, **kwargs):
        if self.parent.name == "memory":
            time.sleep(0.02)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", slow_read_text)

    def store(index: int) -> None:
        try:
            start.wait(timeout=5)
            execute_ability(
                {"id": "p", "type": "memory"},
                {"action": "set", "key": f"key-{index}", "value": index},
                {"agent": {"id": "test"}}, tmp_path, files_root=project,
            )
        except Exception as error:  # noqa: BLE001 - collected for the assertion
            failures.append(error)

    threads = [threading.Thread(target=store, args=(index,)) for index in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert failures == []
    listed = run(tmp_path, "memory", {"action": "list"})
    assert sorted(listed["keys"]) == [f"key-{index}" for index in range(workers)]


def test_math_eval_rejects_code_execution_and_bad_values(tmp_path):
    assert run(tmp_path, "math.eval", {"expression": "2 + 3 * 4"})["value"] == 14
    with pytest.raises(ToolError, match="expression"):
        run(tmp_path, "math.eval", {"expression": ""})
    with pytest.raises(ExpressionError, match="Unknown function"):
        run(tmp_path, "math.eval", {"expression": "__import__('os')"})
    with pytest.raises(ExpressionError, match="division"):
        run(tmp_path, "math.eval", {"expression": "1 / 0"})
    with pytest.raises(ExpressionError, match="too large"):
        run(tmp_path, "math.eval", {"expression": "'x' * 10**9"})


def test_time_now_and_ask_user_contracts(tmp_path):
    now = run(tmp_path, "time.now", {})
    assert set(now) >= {"local", "utc", "epoch"}
    assert isinstance(now["epoch"], (int, float))
    with pytest.raises(ToolError, match="interactive"):
        run(tmp_path, "ask_user", {"question": "Pick one", "options": ["a", "b"]})


def test_execute_ability_rejects_unknown_disabled_and_denied_calls(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(ToolError, match="Unknown ability type"):
        execute_ability({"id": "p", "type": "nope"}, {}, {}, tmp_path, files_root=project)
    with pytest.raises(ToolError, match="disabled"):
        execute_ability({"id": "p", "type": "file.write", "enabled": False},
                        {"path": "a.txt", "content": "x"}, {}, tmp_path,
                        files_root=project)

    policy = {"default": "allow", "tools": {"file.write": {"default": "deny"}}}
    denied = execute_ability(
        {"id": "p", "type": "file.write"}, {"path": "denied.txt", "content": "x"},
        {}, tmp_path, files_root=project, permissions=policy,
    )
    assert denied["ok"] is False and denied["permission"] == "deny"
    assert not (project / "denied.txt").exists()

    confirm_policy = {"default": "allow", "tools": {"file.write": {"default": "confirm"}}}
    unconfirmed = execute_ability(
        {"id": "p", "type": "file.write"}, {"path": "confirm.txt", "content": "x"},
        {}, tmp_path, files_root=project, permissions=confirm_policy,
    )
    assert unconfirmed["ok"] is False and unconfirmed["permission"] == "confirm"
    refused = execute_ability(
        {"id": "p", "type": "file.write"}, {"path": "confirm.txt", "content": "x"},
        {}, tmp_path, files_root=project, permissions=confirm_policy,
        confirm=lambda *_: False,
    )
    assert refused["ok"] is False and not (project / "confirm.txt").exists()
    approved = execute_ability(
        {"id": "p", "type": "file.write"}, {"path": "confirm.txt", "content": "x"},
        {}, tmp_path, files_root=project, permissions=confirm_policy,
        confirm=lambda *_: True,
    )
    assert approved["permission"] == "confirm" and (project / "confirm.txt").read_text() == "x"


def test_execute_ability_dry_run_and_result_metadata(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability(
        {"id": "writer", "type": "file.write"},
        {"path": "dry.txt", "content": "x"}, {}, tmp_path,
        files_root=project, dry_run=True,
    )
    assert result["dry_run"] is True and "written" not in result
    assert result["ability"] == "writer" and result["type"] == "file.write"
    assert result["permission"] == "allow"
    assert not (project / "dry.txt").exists()

    (project / "a.txt").write_text("needle\n", encoding="utf-8")
    read = execute_ability(
        {"id": "reader", "type": "file.read"}, {"path": "a.txt"}, {}, tmp_path,
        files_root=project,
    )
    assert read["ability"] == "reader" and read["type"] == "file.read"
    assert read["content"] == "needle\n"


def test_bare_string_inputs_map_to_the_primary_argument(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.txt").write_text("needle\n", encoding="utf-8")
    read = execute_ability({"id": "p", "type": "file.read"}, "a.txt", {}, tmp_path,
                           files_root=project)
    assert read["content"] == "needle\n"
    searched = execute_ability({"id": "p", "type": "file.search"}, "needle", {}, tmp_path,
                               files_root=project)
    assert searched["matches"][0]["path"] == "a.txt"
    evaluated = execute_ability({"id": "p", "type": "math.eval"}, "1 + 1", {}, tmp_path,
                                files_root=project)
    assert evaluated["value"] == 2


@pytest.mark.parametrize(("tool", "expected"), [
    ("http.fetch", ["url"]),
    ("browser.fetch", ["url"]),
    ("file.read", ["path"]),
    ("file.write", ["path", "content"]),
    ("file.edit", ["path", "old", "new"]),
    ("file.delete", ["path"]),
    ("file.search", ["query"]),
    ("sqlite.query", ["sql"]),
    ("shell.exec", ["command"]),
    ("math.eval", ["expression"]),
    ("csv.read", ["path"]),
    ("skill.read", ["name"]),
    ("file.inspect", ["path"]),
    ("code.outline", ["path"]),
    ("code.verify", []),
    ("image.inspect", ["path"]),
    ("vision.analyze", ["path", "question"]),
    ("browser.act", ["url"]),
    ("browser.screenshot", ["url"]),
    ("browser.dom", ["selector"]),
    ("browser.eval", ["expression"]),
    ("browser.context", ["action"]),
    ("browser.session", ["action"]),
    ("env.run", ["command"]),
    ("env.inspect", []),
    ("env.create", []),
    ("ask_user", ["question"]),
    ("agent.delegate", ["task"]),
    ("go_to_definition", ["symbol"]),
    ("find_references", ["symbol"]),
    ("get_code_actions", ["path"]),
    ("apply_code_action", ["path", "action"]),
])
def test_required_argument_contract_for_every_ability(tool, expected):
    assert missing_required_arguments(tool, {}) == expected


class SharedPanel:
    def __init__(self):
        self.calls = []

    def _result(self, **extra):
        return {"ok": True, "engine": "panel", "shared": True,
                "url": "https://example.com/", "title": "Example", **extra}

    def dom(self, params, guard=None, allow_private=True):
        self.calls.append(("dom", params, guard, allow_private))
        return self._result(action=params.get("action"), selector=params.get("selector"))

    def evaluate(self, params, guard=None, allow_private=True):
        self.calls.append(("evaluate", params, guard, allow_private))
        return self._result(result="Example")

    def context(self, params, guard=None, allow_private=True):
        self.calls.append(("context", params, guard, allow_private))
        return self._result(context={}, pages=[])

    def session(self, params, guard=None, allow_private=True):
        self.calls.append(("session", params, guard, allow_private))
        return self._result(cookies=0, storage={})

    def fetch(self, url=None, guard=None, allow_private=True, timeout_ms=0, params=None):
        self.calls.append(("fetch", params))
        return self._result(ok=True, text="", chars=0, truncated=False)

    def act(self, actions, url=None, guard=None, allow_private=True, timeout_ms=0,
            params=None, screenshot_path=None, full_page=False):
        self.calls.append(("act", params))
        return self._result(ok=True, actions=[], text="", chars=0, truncated=False)


def test_new_browser_abilities_require_the_shared_ide_panel(tmp_path):
    cases = [
        ("browser.dom", {"action": "query", "selector": "#x"}, "dom"),
        ("browser.eval", {"expression": "document.title"}, "evaluate"),
        ("browser.context", {"action": "info"}, "context"),
        ("browser.session", {"action": "info"}, "session"),
    ]
    panel = SharedPanel()
    for ability, payload, method in cases:
        result = execute_ability(
            {"id": method, "type": ability, "config": {}}, payload,
            {"agent": {"id": "test"}}, tmp_path, os_access=True, browser=panel)
        assert result["engine"] == "panel" and result["shared"] is True
        assert panel.calls[-1][0] == method
    for ability, payload, _method in cases:
        with pytest.raises(ToolError, match="IDE browser panel"):
            execute_ability(
                {"id": "browser", "type": ability, "config": {}}, payload,
                {"agent": {"id": "test"}}, tmp_path, os_access=True)


def test_browser_session_accepts_common_aliases_and_lists_valid_actions(tmp_path):
    panel = SharedPanel()
    execute_ability(
        {"id": "session", "type": "browser.session", "config": {}},
        {"action": "inspect"}, {"agent": {"id": "test"}}, tmp_path,
        os_access=True, browser=panel)
    assert panel.calls[-1][1]["action"] == "info"
    execute_ability(
        {"id": "session", "type": "browser.session", "config": {}},
        {"action": "set", "kind": "cookie", "name": "sid", "value": "v",
         "url": "https://example.com/"}, {"agent": {"id": "test"}}, tmp_path,
        os_access=True, browser=panel)
    assert panel.calls[-1][1]["action"] == "set_cookie"
    with pytest.raises(ToolError, match="use one of.*set_cookie"):
        execute_ability(
            {"id": "session", "type": "browser.session", "config": {}},
            {"action": "teleport"}, {"agent": {"id": "test"}}, tmp_path,
            os_access=True, browser=panel)


def test_extended_browser_abilities_forward_inspection_options(tmp_path):
    panel = SharedPanel()
    execute_ability(
        {"id": "fetch", "type": "browser.fetch", "config": {}},
        {"url": "https://example.com", "include_headings": True,
         "include_meta": True, "include_frames": True, "include_console": True,
         "include_network": True, "include_errors": True, "include_selection": True,
         "console_limit": 10, "network_limit": 20},
        {"agent": {"id": "test"}}, tmp_path, os_access=True, browser=panel)
    params = panel.calls[-1][1]
    assert panel.calls[-1][0] == "fetch"
    assert params["include_headings"] is True and params["include_network"] is True
    assert params["include_errors"] is True and params["include_frames"] is True
    assert params["console_limit"] == 10 and params["network_limit"] == 20

    execute_ability(
        {"id": "act", "type": "browser.act", "config": {}},
        {"url": "https://example.com", "actions": [{"type": "click", "selector": "#a"}],
         "include_console": True, "include_network": True,
         "include_headings": True},
        {"agent": {"id": "test"}}, tmp_path, os_access=True, browser=panel)
    params = panel.calls[-1][1]
    assert panel.calls[-1][0] == "act"
    assert params["include_console"] is True and params["include_network"] is True
    assert params["include_headings"] is True

    execute_ability(
        {"id": "ctx", "type": "browser.context", "config": {}},
        {"action": "network", "url": "api", "status": "2xx", "limit": 5},
        {"agent": {"id": "test"}}, tmp_path, os_access=True, browser=panel)
    context_params = panel.calls[-1][1]
    assert panel.calls[-1][0] == "context"
    assert context_params["action"] == "network" and context_params["limit"] == 5

    execute_ability(
        {"id": "dom", "type": "browser.dom", "config": {}},
        {"action": "computed", "selector": "#x", "value": "color,width"},
        {"agent": {"id": "test"}}, tmp_path, os_access=True, browser=panel)
    assert panel.calls[-1][0] == "dom"
    assert panel.calls[-1][1]["action"] == "computed"

    execute_ability(
        {"id": "eval", "type": "browser.eval", "config": {}},
        {"expression": "(x) => x.a", "arg": {"a": 2}},
        {"agent": {"id": "test"}}, tmp_path, os_access=True, browser=panel)
    assert panel.calls[-1][0] == "evaluate"
    assert panel.calls[-1][1]["arg"] == {"a": 2}


def test_json_safe_bounds_a_large_result():
    bounded = json_safe({"text": "x" * 100}, limit=20)
    assert bounded["truncated"] is True and bounded["chars"] > 20
    assert isinstance(bounded["preview"], str) and len(bounded["preview"]) == 20
    assert json_safe({"ok": True}, limit=20) == {"ok": True}


def test_json_safe_turns_non_finite_floats_into_null():
    safe = json_safe({
        "nan": float("nan"), "infinity": float("inf"),
        "negative": [float("-inf"), {"nested": float("nan")}],
        "finite": 1.5,
    })
    assert safe == {"nan": None, "infinity": None,
                    "negative": [None, {"nested": None}], "finite": 1.5}

    def reject_constant(token):
        raise AssertionError(f"invalid JSON constant: {token}")

    # JSON.parse rejects these tokens; allow_nan=False and parse_constant are the
    # Python equivalents of that strictness.
    text = json.dumps(safe, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text, parse_constant=reject_constant) == safe


def test_download_fetch_dry_run_reports_its_sandbox_and_skips_bytes(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability(
        {"id": "get", "type": "download.fetch", "config": {"allow_private": True}},
        {"url": "http://127.0.0.1:9/file.bin", "path": "assets/file.bin",
         "connections": "6", "sha256": "0" * 64},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, dry_run=True,
    )
    assert result["dry_run"] is True
    assert result["path"] == "assets/file.bin"
    assert result["connections"] == 6
    assert not (project / "assets").exists()

    with pytest.raises(ToolError, match="url"):
        execute_ability(
            {"id": "get", "type": "download.fetch", "config": {}}, {},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, dry_run=True)
    with pytest.raises(ToolError, match="sha256"):
        execute_ability(
            {"id": "get", "type": "download.fetch", "config": {"allow_private": True}},
            {"url": "http://127.0.0.1:9/file.bin", "sha256": "not-a-hash"},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, dry_run=True)


def test_download_fetch_probe_does_not_create_the_destination(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    calls = []

    def fake_download(url, destination, **kwargs):
        calls.append((destination, kwargs))
        return {"path": str(destination), "tool": "builtin"}

    monkeypatch.setattr("mariana.agents.tools.transfer.download", fake_download)
    result = execute_ability(
        {"id": "get", "type": "download.fetch", "config": {"allow_private": True}},
        {"url": "http://127.0.0.1:9/file.bin", "path": "newdir/", "probe": True},
        {"agent": {"id": "test"}}, tmp_path, files_root=project,
    )
    assert result["path"] == "newdir"
    assert not (project / "newdir").exists()
    assert calls and calls[0][1]["probe_only"] is True
    assert str(calls[0][0]).endswith(os.sep)


def test_download_fetch_writes_a_verified_file_inside_the_sandbox(tmp_path):
    payload = b"downloaded bytes"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    project = tmp_path / "project"
    project.mkdir()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/file.bin"
        result = execute_ability(
            {"id": "get", "type": "download.fetch",
             "config": {"allow_private": True}},
            {"url": url, "path": "downloads/file.bin", "connections": 2,
             "sha256": hashlib.sha256(payload).hexdigest()},
            {"agent": {"id": "test"}}, tmp_path, files_root=project,
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    assert (project / "downloads" / "file.bin").read_bytes() == payload
    assert result["path"] == "downloads/file.bin"
    assert result["written"] is True
    assert result["verified"] is True


def test_directory_entry_walks_keep_sorted_tree_list_and_search_output(tmp_path):
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    for relative in ("b.py", "a.py", "sub/c.py", "sub/a.py"):
        (project / relative).write_text("value = 1\n", encoding="utf-8")
    (project / ".git").mkdir()
    (project / ".git" / "ignored.py").write_text("value = 1\n", encoding="utf-8")

    tree = run(tmp_path, "file.tree", {})
    assert [item["path"] for item in tree["entries"]] == [
        "sub", "a.py", "b.py", "sub/a.py", "sub/c.py"]

    listed = run(tmp_path, "file.list", {"path": "."})
    assert [item["name"] for item in listed["entries"]] == [".git", "a.py", "b.py", "sub"]

    found = run(tmp_path, "file.search", {"query": "value", "regex": False})
    assert [item["path"] for item in found["matches"]] == [
        "a.py", "b.py", "sub/a.py", "sub/c.py"]


def test_nested_scalar_argument_wrappers_are_unwrapped():
    assert normalise_tool_arguments(
        "shell.exec", {"command": {"input": {"command": "echo hi"}}},
    ) == {"command": "echo hi"}
    assert normalise_tool_arguments(
        "file.read", {"path": {"input": {"path": "src/app.py"}}},
    ) == {"path": "src/app.py"}
    assert normalise_tool_arguments(
        "file.read", {"path": {"value": "src/app.py"}},
    ) == {"path": "src/app.py"}


def test_failure_hints_name_configuration_regex_and_schema_causes():
    config = tool_failure_hint(
        "vision.analyze", "vision.analyze needs an endpoint; not configured")
    assert "configure" in config and "directly inside input" not in config
    regex = tool_failure_hint("file.search", "missing ), unterminated subpattern")
    assert "App\\(" in regex and "regex=false" in regex
    schema = tool_failure_hint("file.read", "file.read is missing path")
    assert "directly inside input" in schema and "shell.exec" in schema
    managed = tool_failure_hint("http.fetch", "The Content-Length header is managed by the HTTP client")
    assert "Content-Length" in managed and "transport headers" in managed
    dns = tool_failure_hint("http.fetch", "Cannot resolve host: auth.example.invalid")
    assert "DNS" in dns and "hostname" in dns


def test_vision_configuration_and_visual_environment_stay_secret_free(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_VISION_ENDPOINT", raising=False)
    monkeypatch.delenv("MARIANA_VISION_MODEL", raising=False)
    monkeypatch.setenv("MARIANA_VISION_KEY_ENV", "TEST_VISION_SECRET")
    monkeypatch.setenv("TEST_VISION_SECRET", "sk-should-not-leak")
    unconfigured = vision_configuration()
    assert unconfigured["configured"] is False
    monkeypatch.setenv("MARIANA_VISION_ENDPOINT", "https://vision.invalid/v1")
    monkeypatch.setenv("MARIANA_VISION_MODEL", "vision-test")
    configured = vision_configuration()
    assert configured["configured"] is True
    assert configured["model"] == "vision-test" and configured["has_api_key"] is True
    assert "sk-should-not-leak" not in json.dumps(configured)
    visual = visual_environment()
    assert {"display", "screenshot", "image_analysis", "vision"} <= set(visual)
    assert visual["screenshot"]["ability"] == "screen.capture"
    assert visual["vision"]["configured"] is True
    assert "sk-should-not-leak" not in json.dumps(visual)
    inspected = run(tmp_path, "env.inspect", {})
    assert inspected["visual"]["vision"]["configured"] is True
    assert "sk-should-not-leak" not in json.dumps(inspected)


def test_file_read_supports_symbols_ranges_and_larger_budgets(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    source = ("import os\n\nclass Box:\n    def open(self):\n        return True\n\n"
              "def build(value):\n    return value\n")
    (project / "mod.py").write_text(source, encoding="utf-8")
    symbol = run(tmp_path, "file.read", {"path": "mod.py", "symbol": "build"})
    assert symbol["start_line"] == 7 and symbol["end_line"] == 8
    assert "def build" in symbol["content"] and "class Box" not in symbol["content"]
    spans = run(tmp_path, "file.read", {"path": "mod.py", "ranges": [[1, 2], [6, 8]]})
    assert [item["start_line"] for item in spans["ranges"]] == [1, 6]
    assert "import os" in spans["content"] and "def build" in spans["content"]
    assert "lines 1-2" in spans["content"] and "lines 6-8" in spans["content"]
    with pytest.raises(ToolError, match="1 <= start_line"):
        run(tmp_path, "file.read", {"path": "mod.py", "ranges": [[0, 2]]})
    with pytest.raises(ToolError, match="ranges or symbol"):
        run(tmp_path, "file.read", {"path": "mod.py", "symbol": "build",
                                      "ranges": [[1, 2]]})
    with pytest.raises(ToolError, match="No symbol matching"):
        run(tmp_path, "file.read", {"path": "mod.py", "symbol": "missing_helper"})
    long_source = "".join(f"line {index} " + "x" * 400 + "\n" for index in range(20))
    (project / "long.txt").write_text(long_source, encoding="utf-8")
    default = run(tmp_path, "file.read", {"path": "long.txt"})
    assert default["truncated"] is True and default.get("next_start_line")
    small = run(tmp_path, "file.read", {"path": "long.txt", "max_chars": 500})
    assert small["truncated"] is True and len(small["content"]) <= 520
    large = run(tmp_path, "file.read", {"path": "long.txt", "max_chars": 20000})
    assert large["truncated"] is False and large["end_line"] == 20


def test_file_search_reports_an_invalid_regex_and_falls_back(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "app.py").write_text("App(foo)\n", encoding="utf-8")
    result = run(tmp_path, "file.search", {"query": "App("})
    assert result["regex_fallback"] is True
    assert "unterminated subpattern" in result["regex_error"]
    assert "App\\(" in result["hint"]
    assert [item["path"] for item in result["matches"]] == ["app.py"]


def test_visual_environment_reports_session_specific_capture_methods(monkeypatch):
    from mariana.agents import tools as tools_module

    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    available = {"grim": "/usr/bin/grim", "hyprctl": "/usr/bin/hyprctl"}
    monkeypatch.setattr(tools_module.shutil, "which",
                        lambda name: available.get(name))
    visual = tools_module.visual_environment()
    assert visual["session"] == "wayland"
    assert visual["display"]["session"] == "wayland"
    screenshot = visual["screenshot"]
    assert "grim" in screenshot["methods"] and "grim-window" in screenshot["methods"]
    assert screenshot["window_capture"] is True and screenshot["region_capture"] is True
    assert screenshot["ability"] == "screen.capture" and screenshot["available"] is True

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    monkeypatch.setattr(tools_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(tools_module.importlib.util, "find_spec", lambda name: None)
    headless = tools_module.visual_environment()
    assert headless["session"] == "headless"
    assert headless["screenshot"]["available"] is False
    assert "No display session" in headless["screenshot"]["hint"]


def test_script_run_writes_and_runs_python_and_other_languages(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    result = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "scripts/hello.py",
         "content": "import sys\nprint('hi', *sys.argv[1:])\n",
         "args": ["a", "b"]},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is True and result["language"] == "python"
    assert result["path"] == "scripts/hello.py" and result["args"] == ["a", "b"]
    assert result["stdout"] == "hi a b\n" and result["returncode"] == 0
    assert result["created_venv"] is False and result["cwd"] == "."
    assert (project / "scripts" / "hello.py").is_file()
    again = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "scripts/hello.py", "args": "c"}, {"agent": {"id": "test"}},
        tmp_path, files_root=project, os_access=True)
    assert again["ok"] is True and again["stdout"] == "hi c\n"
    if os.name != "nt":
        shell = execute_ability(
            {"id": "script", "type": "script.run", "config": {}},
            {"path": "bin/hello.sh",
             "content": "#!/bin/sh\nprintf 'shell:%s' \"$1\"\n", "args": "world"},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
        assert shell["ok"] is True and shell["language"] == "shell"
        assert shell["stdout"] == "shell:world"


def test_script_run_validates_access_paths_and_arguments(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(ToolError, match="OS access"):
        execute_ability({"id": "script", "type": "script.run", "config": {}},
                        {"path": "x.py"}, {"agent": {"id": "test"}}, tmp_path,
                        files_root=project)
    with pytest.raises(ToolError, match="Script not found"):
        execute_ability({"id": "script", "type": "script.run", "config": {}},
                        {"path": "missing.py"}, {"agent": {"id": "test"}}, tmp_path,
                        files_root=project, os_access=True)
    with pytest.raises(ToolError, match="inside the file sandbox"):
        execute_ability({"id": "script", "type": "script.run", "config": {}},
                        {"path": "../escape.py", "content": "print(1)"},
                        {"agent": {"id": "test"}}, tmp_path,
                        files_root=project, os_access=True)
    with pytest.raises(ToolError, match="Unsupported script language"):
        execute_ability({"id": "script", "type": "script.run", "config": {}},
                        {"path": "x.py", "language": "brainfuck", "content": "print(1)"},
                        {"agent": {"id": "test"}}, tmp_path,
                        files_root=project, os_access=True)
    dry = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "scripts/plan.py", "content": "print('never')", "args": ["--flag"]},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True,
        dry_run=True)
    assert dry["dry_run"] is True and dry["ok"] is True
    assert dry["language"] == "python" and dry["written"] is True
    assert not (project / "scripts" / "plan.py").exists()


def test_script_run_reuses_a_project_virtualenv_and_validates_packages(tmp_path):
    project = tmp_path / "project"
    scripts = project / ".venv" / "bin"
    scripts.mkdir(parents=True)
    (project / ".venv" / "pyvenv.cfg").write_text("version = 3.14.0\n", encoding="utf-8")
    fake = scripts / "python"
    fake.write_text(
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'Python 3.14.0'; exit 0; fi\n"
        "printf 'venv:%s' \"$VIRTUAL_ENV\"\n", encoding="utf-8")
    fake.chmod(0o755)
    result = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "which_env.py", "content": "print('ok')\n"},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    assert result["ok"] is True and result["venv"] == ".venv"
    assert result["created_venv"] is False
    assert "venv:" in result["stdout"] and ".venv" in result["stdout"]

    with pytest.raises(ToolError, match="Invalid package requirement"):
        execute_ability(
            {"id": "script", "type": "script.run", "config": {}},
            {"path": "which_env.py", "content": "print('ok')\n",
             "packages": ["--upgrade"]},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    (project / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    with pytest.raises(ToolError, match="needs a virtual environment"):
        execute_ability(
            {"id": "script", "type": "script.run", "config": {}},
            {"path": "plain.py", "content": "print('ok')\n", "venv": "none",
             "requirements": "requirements.txt"},
            {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    planned = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "new.py", "content": "print('ok')\n", "create_venv": True},
        {"agent": {"id": "test"}}, tmp_path, files_root=fresh, os_access=True,
        dry_run=True)
    assert planned["create_venv"] is True and planned["venv"] == ".venv"


def test_script_run_infers_languages_from_extension_and_shebang(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    node = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "tool.mjs", "content": "console.log('hi');", "language": "auto"},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True,
        dry_run=True)
    assert node["language"] == "node" and node["dry_run"] is True
    ps = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "tool.ps1", "content": "Write-Output hi"},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True,
        dry_run=True)
    assert ps["language"] == "powershell"
    shebang = execute_ability(
        {"id": "script", "type": "script.run", "config": {}},
        {"path": "runme", "content": "#!/usr/bin/env python3\nprint('ok')\n"},
        {"agent": {"id": "test"}}, tmp_path, files_root=project, os_access=True,
        dry_run=True)
    assert shebang["language"] == "python"


def test_system_abilities_declare_their_required_inputs():
    assert missing_required_arguments("script.run", {}) == ["path"]
    assert missing_required_arguments("system.inspect", {}) == []


def test_system_inspect_reports_and_searches_the_host_inventory(tmp_path, monkeypatch):
    from mariana import system_inventory

    system_inventory.clear_cache()
    fake = {
        "system": {"os": {"system": "Linux", "release": "6.8", "pretty": "TestOS 1"},
                   "architecture": "x86_64",
                   "cpu": {"model": "Test CPU", "logical_cores": 4, "physical_cores": 2},
                   "memory": {"total_bytes": 8 * 1024 ** 3, "available_bytes": 4 * 1024 ** 3},
                   "gpus": {"gpus": [], "source": "none"}},
        "display": {"session": "x11", "x11": True, "wayland": False},
        "tools": {"tools": {"python3": ["/usr/bin/python3"],
                            "custom-tool": ["/opt/tools/custom-tool"]},
                  "count": 2, "path_dirs": ["/usr/bin"], "extra_dirs": [],
                  "truncated": False},
        "flatpaks": {"available": True, "apps": [{"id": "org.example.App", "name": "Example"}],
                     "count": 1, "truncated": False, "note": ""},
    }
    monkeypatch.setattr(system_inventory, "_host_scan",
                        lambda include_flatpaks=True, refresh=False, ttl=None: fake)
    project = tmp_path / "project"
    project.mkdir()
    try:
        overview = execute_ability(
            {"id": "sys", "type": "system.inspect", "config": {}}, {},
            {"agent": {"id": "test"}}, tmp_path, files_root=project)
        assert overview["system"]["os"]["pretty"] == "TestOS 1"
        assert overview["display"]["session"] == "x11"
        assert "python3" in overview["notable_tools"]
        assert overview["flatpak"]["count"] == 1
        found = execute_ability(
            {"id": "sys", "type": "system.inspect", "config": {}},
            {"section": "tools", "query": "custom"}, {"agent": {"id": "test"}},
            tmp_path, files_root=project)
        assert [item["name"] for item in found["tools"]["matches"]] == ["custom-tool"]
        assert found["tools"]["matches"][0]["paths"] == ["/opt/tools/custom-tool"]
        flatpaks = execute_ability(
            {"id": "sys", "type": "system.inspect", "config": {}},
            {"section": "flatpaks"}, {"agent": {"id": "test"}}, tmp_path,
            files_root=project)
        assert flatpaks["flatpaks"]["apps"][0]["id"] == "org.example.App"
        with pytest.raises(ToolError, match="section must be one of"):
            execute_ability(
                {"id": "sys", "type": "system.inspect", "config": {}},
                {"section": "secrets"}, {"agent": {"id": "test"}}, tmp_path,
                files_root=project)
        assert (tmp_path / "agent-workspace" / "system-inventory.json").is_file()
        inspected = execute_ability(
            {"id": "env", "type": "env.inspect", "config": {}},
            {}, {"agent": {"id": "test"}}, tmp_path, files_root=project)
        assert inspected["system"]["ability"] == "system.inspect"
        assert "TestOS 1" in inspected["system"]["summary"]
        assert inspected["system"]["tool_count"] == 2
    finally:
        system_inventory.clear_cache()


def test_file_patch_applies_unified_diff_atomically_and_refuses_mismatches(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    source = project / "a.txt"
    source.write_text("one\ntwo\nthree\n", encoding="utf-8")
    diff = ("--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,4 @@\n one\n-two\n+TWO\n"
            " three\n+four\n")
    ability = {"id": "probe", "type": "file.patch", "config": {}}
    dry = execute_ability(ability, {"diff": diff}, {"agent": {"id": "test"}},
                          tmp_path, dry_run=True, files_root=project)
    assert dry["dry_run"] is True and source.read_text(encoding="utf-8") == "one\ntwo\nthree\n"

    result = run(tmp_path, "file.patch", {"diff": diff})
    assert result["changed"] is True and result["path"] == "a.txt"
    assert result["added"] == 2 and result["removed"] == 1 and result["hunks"] == 1
    assert result["changed_files"] == ["a.txt"]
    assert source.read_text(encoding="utf-8") == "one\nTWO\nthree\nfour\n"
    assert result["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()

    with pytest.raises(ToolError, match="does not match"):
        run(tmp_path, "file.patch", {"diff":
            "--- a/a.txt\n+++ b/a.txt\n@@ -1,1 +1,1 @@\n-nope\n+yep\n"})
    assert source.read_text(encoding="utf-8") == "one\nTWO\nthree\nfour\n"

    created = run(tmp_path, "file.patch", {"diff":
        "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+alpha\n+beta\n"})
    assert created["files"][0]["created"] is True and created["path"] == "new.txt"
    assert (project / "new.txt").read_text(encoding="utf-8") == "alpha\nbeta\n"
    with pytest.raises(ToolError, match="no longer exists"):
        run(tmp_path, "file.patch", {
            "diff": "--- /dev/null\n+++ b/other.txt\n@@ -0,0 +1 @@\n+x\n",
            "expected_sha256": "0" * 64})
    assert not (project / "other.txt").exists()
    with pytest.raises(ToolError, match="already exists|will not overwrite"):
        run(tmp_path, "file.patch", {"diff":
            "--- /dev/null\n+++ b/a.txt\n@@ -0,0 +1 @@\n+x\n"})

    with pytest.raises(ToolError, match="does not delete"):
        run(tmp_path, "file.patch", {"diff":
            "--- a/new.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-alpha\n-beta\n"})

    with pytest.raises(ToolError, match="Edit 2"):
        run(tmp_path, "file.patch", {"path": "a.txt", "edits": [
            {"old": "one", "new": "ONE"}, {"old": "missing", "new": "x"}]})
    assert source.read_text(encoding="utf-8") == "one\nTWO\nthree\nfour\n"

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    edits = run(tmp_path, "file.patch", {"path": "a.txt", "edits": [
        {"old": "one", "new": "ONE"}, {"old": "four", "new": "FOUR"}],
        "expected_sha256": digest})
    assert edits["files"][0]["replacements"] == 2 and edits["changed"] is True
    assert source.read_text(encoding="utf-8") == "ONE\nTWO\nthree\nFOUR\n"
    with pytest.raises(ToolError, match="SHA-256 mismatch"):
        run(tmp_path, "file.patch", {"path": "a.txt",
            "edits": [{"old": "ONE", "new": "one"}], "expected_sha256": digest})

    with pytest.raises(ToolError, match="inside|outside"):
        run(tmp_path, "file.patch", {"diff":
            "--- /dev/null\n+++ b/../evil.txt\n@@ -0,0 +1 @@\n+evil\n"})
    assert not (tmp_path / "evil.txt").exists()


def test_file_patch_rolls_back_earlier_files_when_a_later_write_fails(tmp_path, monkeypatch):
    from mariana.agents import tools as tools_module

    project = tmp_path / "project"
    project.mkdir()
    (project / "a.txt").write_text("a\n", encoding="utf-8")
    (project / "b.txt").write_text("b\n", encoding="utf-8")
    original_write = tools_module._write_bytes_atomic
    calls = {"count": 0}

    def failing_write(path, data):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("disk full")
        return original_write(path, data)

    monkeypatch.setattr(tools_module, "_write_bytes_atomic", failing_write)
    diff = ("--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-a\n+A\n"
            "--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-b\n+B\n")
    with pytest.raises(ToolError, match="Cannot write the patch"):
        run(tmp_path, "file.patch", {"diff": diff})
    assert (project / "a.txt").read_text(encoding="utf-8") == "a\n"
    assert (project / "b.txt").read_text(encoding="utf-8") == "b\n"


def test_file_move_and_copy_are_sandboxed_and_never_overwrite_silently(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.txt").write_text("alpha\n", encoding="utf-8")
    (project / "folder").mkdir()
    (project / "folder" / "inner.txt").write_text("inner\n", encoding="utf-8")

    moved = run(tmp_path, "file.move", {"from": "a.txt", "to": "b.txt"})
    assert moved["moved"] is True and moved["changed_files"] == ["b.txt"]
    assert not (project / "a.txt").exists()
    assert (project / "b.txt").read_text(encoding="utf-8") == "alpha\n"

    (project / "c.txt").write_text("other\n", encoding="utf-8")
    with pytest.raises(ToolError, match="already exists"):
        run(tmp_path, "file.move", {"from": "b.txt", "to": "c.txt"})
    run(tmp_path, "file.move", {"from": "b.txt", "to": "c.txt", "overwrite": True})
    assert (project / "c.txt").read_text(encoding="utf-8") == "alpha\n"

    copied = run(tmp_path, "file.copy", {"from": "c.txt", "to": "copy.txt"})
    assert copied["copied"] is True and (project / "copy.txt").read_text("utf-8") == "alpha\n"
    with pytest.raises(ToolError, match="already exists"):
        run(tmp_path, "file.copy", {"from": "c.txt", "to": "copy.txt"})
    folder_copy = run(tmp_path, "file.copy", {"from": "folder", "to": "folder-copy"})
    assert folder_copy["files"] == 1 and folder_copy["changed_files"] == ["folder-copy/inner.txt"]
    assert (project / "folder-copy" / "inner.txt").read_text("utf-8") == "inner\n"
    with pytest.raises(ToolError, match="itself"):
        run(tmp_path, "file.copy", {"from": "folder", "to": "folder/sub"})
    moved_dir = run(tmp_path, "file.move", {"from": "folder", "to": "moved"})
    assert moved_dir["changed_files"] == ["moved/inner.txt"]
    assert moved_dir["removed_files"] == ["folder/inner.txt"]
    assert not (project / "folder").exists()
    assert (project / "moved" / "inner.txt").exists()
    with pytest.raises(ToolError, match="inside|outside"):
        run(tmp_path, "file.copy", {"from": "c.txt", "to": "../escape.txt"})
    if os.name != "nt":
        (project / "link.txt").symlink_to(project / "c.txt")
        with pytest.raises(ToolError, match="symlink"):
            run(tmp_path, "file.copy", {"from": "link.txt", "to": "linked.txt"})


def test_text_diff_compares_files_and_inline_text(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "left.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    (project / "right.txt").write_text("alpha\nBETA\ngamma\ndelta\n", encoding="utf-8")
    result = run(tmp_path, "text.diff", {"left": "left.txt", "right": "right.txt"})
    assert result["mode"] == "files" and result["identical"] is False
    assert result["added_lines"] == 2 and result["removed_lines"] == 1
    assert "+BETA" in result["diff"] and "-beta" in result["diff"]
    assert 0 < result["similarity"] < 1
    same = run(tmp_path, "text.diff", {"left": "left.txt", "right": "left.txt"})
    assert same["identical"] is True and same["diff"] == "" and same["added_lines"] == 0
    whitespace = run(tmp_path, "text.diff", {
        "left_text": "a  b\n", "right_text": " a b \n", "ignore_whitespace": True})
    assert whitespace["identical"] is True and whitespace["mode"] == "text"
    (project / "u16.txt").write_text("alpha\nbeta\n", encoding="utf-16")
    (project / "u8.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    utf16 = run(tmp_path, "text.diff", {"left": "u16.txt", "right": "u8.txt"})
    assert utf16["identical"] is True
    (project / "binary.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ToolError, match="binary"):
        run(tmp_path, "text.diff", {"left": "binary.bin", "right": "left.txt"})


def test_json_query_supports_paths_filters_slices_and_json_lines(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    document = {
        "users": [
            {"id": 1, "name": "Ada", "tags": ["admin", "eng"]},
            {"id": 2, "name": "Linus", "tags": ["eng"]},
            {"id": 3, "name": "Grace", "tags": ["admin"]},
        ],
        "meta": {"owner": {"id": 9}},
    }
    (project / "data.json").write_text(json.dumps(document), encoding="utf-8")
    names = run(tmp_path, "json.query", {"path": "data.json",
                                          "query": "$.users[*].name"})
    assert [item["value"] for item in names["matches"]] == ["Ada", "Linus", "Grace"]
    filtered = run(tmp_path, "json.query", {"path": "data.json",
                                             "query": "$.users[?(@.id >= 2)].name"})
    assert [item["value"] for item in filtered["matches"]] == ["Linus", "Grace"]
    assert filtered["matches"][0]["path"] == "$.users[1].name"
    recursive = run(tmp_path, "json.query", {"path": "data.json", "query": "$..id"})
    assert {item["value"] for item in recursive["matches"]} == {1, 2, 3, 9}
    sliced = run(tmp_path, "json.query", {"path": "data.json",
                                          "query": "$.users[0:2]"})
    assert len(sliced["matches"]) == 2 and sliced["matches"][0]["value"]["name"] == "Ada"
    pointer = run(tmp_path, "json.query", {"path": "data.json", "query": "/users/0/name"})
    assert pointer["first"] == "Ada"
    inline = run(tmp_path, "json.query", {"data": {"a": [10, 20, 30]},
                                          "query": "$.a[1]"})
    assert inline["first"] == 20
    (project / "lines.jsonl").write_text('{"name": "a", "n": 1}\n{"name": "b", "n": 2}\n',
                                          encoding="utf-8")
    lines = run(tmp_path, "json.query", {"path": "lines.jsonl", "query": "$[1].name"})
    assert lines["format"] == "jsonl" and lines["first"] == "b"
    limited = run(tmp_path, "json.query", {"path": "data.json", "query": "$..id",
                                           "limit": 2})
    assert limited["count"] == 2 and limited["truncated"] is True
    empty_key = run(tmp_path, "json.query", {"data": {"": 7}, "query": "/"})
    assert empty_key["first"] == 7
    nested = run(tmp_path, "json.query", {
        "data": [{"x": {"a": True}}, {"x": {"a": 1}}],
        "query": '$[?(@.x == {"a": 1})]'})
    assert [item["value"] for item in nested["matches"]] == [{"x": {"a": 1}}]
    bracket_literal = run(tmp_path, "json.query", {
        "data": [{"name": "a]b"}, {"name": "other"}],
        "query": '$[?(@.name == "a]b")]'})
    assert [item["value"]["name"] for item in bracket_literal["matches"]] == ["a]b"]
    with pytest.raises(ToolError, match="json.query"):
        run(tmp_path, "json.query", {"path": "data.json", "query": "$.users[?bad]"})


def test_json_query_does_not_report_truncation_at_the_exact_limit(tmp_path):
    exact = run(tmp_path, "json.query", {"data": [1, 2, 3], "query": "$[*]", "limit": 3})
    assert exact["count"] == 3 and exact["truncated"] is False
    over = run(tmp_path, "json.query", {"data": [1, 2, 3], "query": "$[*]", "limit": 2})
    assert over["count"] == 2 and over["truncated"] is True

    filtered = run(tmp_path, "json.query", {
        "data": [{"a": 1}, {"a": 2}], "query": "$[?(@.a > 0)]", "limit": 2})
    assert filtered["count"] == 2 and filtered["truncated"] is False
    sliced = run(tmp_path, "json.query", {"data": [1, 2], "query": "$[0:2]", "limit": 2})
    assert sliced["count"] == 2 and sliced["truncated"] is False


def test_json_validate_checks_schema_and_reports_paths(tmp_path):
    schema = {
        "type": "object", "required": ["name", "age"],
        "properties": {"name": {"type": "string", "minLength": 1},
                       "age": {"type": "integer", "minimum": 0}},
        "additionalProperties": False,
    }
    valid = run(tmp_path, "json.validate", {
        "data": {"name": "Ada", "age": 36}, "schema": schema})
    assert valid["valid"] is True and valid["schema_valid"] is True and valid["errors"] == []
    invalid = run(tmp_path, "json.validate", {
        "data": {"name": "", "age": -1, "extra": True}, "schema": schema})
    assert invalid["valid"] is False
    rules = {(item["path"], item["rule"]) for item in invalid["errors"]}
    assert ("$.name", "minLength") in rules and ("$.age", "minimum") in rules
    assert ("$", "additionalProperties") in rules
    lines = run(tmp_path, "json.validate", {
        "data": '{"age": 1}\n{"name": "ok", "age": 2}\n{"name": "", "age": -3}\n',
        "format": "jsonl", "schema": schema})
    assert lines["records"] == 3
    assert any(item["path"].startswith("$[0]") for item in lines["errors"])
    bad_schema = run(tmp_path, "json.validate", {
        "data": {}, "schema": {"type": "object", "unknownKeyword": 1}})
    assert bad_schema["valid"] is False and bad_schema["schema_valid"] is False
    assert "unsupported keyword" in bad_schema["schema_errors"][0]
    many = run(tmp_path, "json.validate", {
        "data": {}, "schema": {"type": "object", "required": ["a", "b", "c"]},
        "max_errors": 2})
    assert many["error_count"] == 2 and many["errors_truncated"] is True
    inline_lines = run(tmp_path, "json.validate", {
        "data": [{"name": "ok"}, {"age": 2}], "format": "jsonl",
        "schema": {"type": "object", "required": ["name", "age"]}})
    assert inline_lines["mode"] == "jsonl" and inline_lines["records"] == 2
    assert {(item["path"], item["rule"]) for item in inline_lines["errors"]} == {
        ("$[0]", "required"), ("$[1]", "required")}
    with pytest.raises(ToolError, match="Invalid JSON"):
        run(tmp_path, "json.validate", {"data": "{bad", "schema": {"type": "object"}})


def test_csv_write_appends_and_csv_read_projects_and_pages(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    first = run(tmp_path, "csv.write", {"path": "people.csv", "rows": [
        {"name": "Ada", "age": 36}, {"name": "Linus", "age": 54}]})
    assert first["columns"] == ["name", "age"] and first["rows_written"] == 2
    data = run(tmp_path, "csv.read", {"path": "people.csv"})
    assert data["columns"] == ["name", "age"]
    assert data["rows"][0] == {"name": "Ada", "age": "36"}
    appended = run(tmp_path, "csv.write", {"path": "people.csv", "append": True,
                                           "rows": [{"name": "Grace", "age": 85}]})
    assert appended["rows_written"] == 1
    assert run(tmp_path, "csv.read", {"path": "people.csv"})["row_count"] == 3
    partial = run(tmp_path, "csv.write", {"path": "people.csv", "append": True,
                                          "rows": [{"name": "Partial"}]})
    assert partial["rows_written"] == 1
    assert run(tmp_path, "csv.read", {"path": "people.csv"})["rows"][-1] == {
        "name": "Partial", "age": ""}
    with pytest.raises(ToolError, match="match the existing columns"):
        run(tmp_path, "csv.write", {"path": "people.csv", "append": True,
            "columns": ["name"], "rows": [{"name": "Bad"}]})
    projected = run(tmp_path, "csv.read", {"path": "people.csv", "columns": ["name"],
                                           "offset": 1, "max_rows": 1})
    assert projected["columns"] == ["name"] and projected["rows"] == [{"name": "Linus"}]
    assert "age" in projected["available_columns"] and projected["offset"] == 1
    tsv = run(tmp_path, "csv.write", {"path": "table.tsv", "header": False,
                                      "rows": [["a", 1], ["b", 2]]})
    assert tsv["delimiter"] == "\t" and tsv["columns"] == ["column_1", "column_2"]
    digest = hashlib.sha256((project / "people.csv").read_bytes()).hexdigest()
    with pytest.raises(ToolError, match="SHA-256 mismatch"):
        run(tmp_path, "csv.write", {"path": "people.csv", "rows": [],
                                     "expected_sha256": "0" * 64})
    assert hashlib.sha256((project / "people.csv").read_bytes()).hexdigest() == digest


def test_code_symbols_finds_definitions_and_references(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").mkdir()
    (project / "src" / "app.py").write_text(
        "class Widget:\n    def render(self):\n        return helper(1)\n\n"
        "def helper(value):\n    return value + 1\n", encoding="utf-8")
    (project / "src" / "main.js").write_text(
        "function helper(x) { return x; }\nhelper(2);\n", encoding="utf-8")
    definitions = run(tmp_path, "code.symbols", {"query": "helper"})
    assert definitions["mode"] == "definitions" and definitions["count"] == 2
    assert {item["path"] for item in definitions["symbols"]} == {
        "src/app.py", "src/main.js"}
    methods = run(tmp_path, "code.symbols", {"query": "render", "kind": "method"})
    assert methods["count"] == 1 and methods["symbols"][0]["kind"] == "method"
    references = run(tmp_path, "code.symbols", {"query": "helper", "mode": "references"})
    assert any(item["path"] == "src/app.py" and item["line"] == 3
               for item in references["matches"])
    assert any(item["path"] == "src/main.js" and item["line"] == 2
               for item in references["matches"])
    exact = run(tmp_path, "code.symbols", {"query": "Help", "exact": True})
    assert exact["count"] == 0 and "hint" in exact
    with pytest.raises(ToolError, match="regular expression"):
        run(tmp_path, "code.symbols", {"query": "(", "regex": True})


def test_time_calc_parses_adds_compares_and_formats(tmp_path):
    parsed = run(tmp_path, "time.calc", {"value": "2026-01-31T09:00:00Z"})
    assert parsed["iso"] == "2026-01-31T09:00:00+00:00"
    assert parsed["utc"] == "2026-01-31T09:00:00+00:00"
    assert parsed["weekday"] == "Saturday" and parsed["has_time"] is True
    added = run(tmp_path, "time.calc", {"action": "add", "value": "2026-01-31",
                                        "amount": 1, "unit": "months"})
    assert added["date"] == "2026-02-28" and added["has_time"] is False
    added_hours = run(tmp_path, "time.calc", {"action": "add",
        "value": "2026-01-01T00:00:00Z", "amount": 1.5, "unit": "hours"})
    assert added_hours["iso"] == "2026-01-01T01:30:00+00:00"
    diff = run(tmp_path, "time.calc", {"action": "diff", "start": "2026-01-01",
                                       "end": "2026-01-03T12:00:00Z"})
    assert diff["days"] == 2 and diff["hours"] == 12
    assert diff["total_hours"] == 60.0 and diff["earlier"] == "start"
    reverse = run(tmp_path, "time.calc", {"action": "diff", "start": "2026-01-03",
                                          "end": "2026-01-01"})
    assert reverse["total_seconds"] < 0 and reverse["earlier"] == "end"
    formatted = run(tmp_path, "time.calc", {"action": "format",
        "value": "2026-03-04T05:06:07Z", "format": "%Y/%m/%d %H:%M",
        "timezone": "+05:30"})
    assert formatted["formatted"] == "2026/03/04 10:36"
    converted = run(tmp_path, "time.calc", {"action": "convert",
        "value": "2026-01-01T00:00:00Z", "timezone": "+02:00"})
    assert converted["iso"] == "2026-01-01T02:00:00+02:00"
    assert converted["epoch"] == 1767225600
    epoch = run(tmp_path, "time.calc", {"value": 0})
    assert epoch["iso"] == "1970-01-01T00:00:00+00:00"
    with pytest.raises(ToolError, match="outside the supported range"):
        run(tmp_path, "time.calc", {"action": "add", "value": "2026-01-01",
                                     "amount": 10**9, "unit": "years"})
    with pytest.raises(ToolError, match="outside the supported range"):
        run(tmp_path, "time.calc", {"action": "add", "value": "2026-01-01",
                                     "amount": 10**12, "unit": "days"})
    with pytest.raises(ToolError, match="Unknown timezone"):
        run(tmp_path, "time.calc", {"value": "2026-01-01", "timezone": "Mars/Olympus"})


def test_archive_tools_list_extract_create_with_safety_guards(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with zipfile.ZipFile(project / "bundle.zip", "w") as archive:
        archive.writestr("docs/readme.txt", "hello")
        archive.writestr("docs/notes.txt", "notes")
    listed = run(tmp_path, "archive.list", {"path": "bundle.zip"})
    assert listed["format"] == "zip" and listed["count"] == 2
    assert {item["name"] for item in listed["entries"]} == {
        "docs/readme.txt", "docs/notes.txt"}
    dry = execute_ability({"id": "probe", "type": "archive.extract", "config": {}},
                          {"path": "bundle.zip", "destination": "out"},
                          {"agent": {"id": "test"}}, tmp_path, dry_run=True,
                          files_root=project)
    assert dry["dry_run"] is True and not (project / "out").exists()
    extracted = run(tmp_path, "archive.extract", {"path": "bundle.zip",
                                                  "destination": "out"})
    assert extracted["extracted"] == 2
    assert (project / "out" / "docs" / "readme.txt").read_text("utf-8") == "hello"
    with pytest.raises(ToolError, match="already exists"):
        run(tmp_path, "archive.extract", {"path": "bundle.zip", "destination": "out"})
    replaced = run(tmp_path, "archive.extract", {"path": "bundle.zip",
        "destination": "out", "overwrite": True})
    assert replaced["overwritten"] == 2
    selected = run(tmp_path, "archive.extract", {"path": "bundle.zip",
        "destination": "one", "members": ["docs/notes.txt"]})
    assert selected["files"] == ["one/docs/notes.txt"]
    selected_json = run(tmp_path, "archive.extract", {"path": "bundle.zip",
        "destination": "two", "members": '["docs/readme.txt"]'})
    assert selected_json["files"] == ["two/docs/readme.txt"]
    created = run(tmp_path, "archive.create", {"path": "made.tar.gz",
                                                "sources": ["out"]})
    assert created["format"] == "tar.gz" and created["files"] == 2
    listed_tar = run(tmp_path, "archive.list", {"path": "made.tar.gz"})
    assert listed_tar["format"] == "tar.gz" and listed_tar["count"] >= 2
    with pytest.raises(ToolError, match="already exists"):
        run(tmp_path, "archive.create", {"path": "made.tar.gz", "sources": ["out"]})

    with zipfile.ZipFile(project / "evil.zip", "w") as archive:
        archive.writestr("../evil.txt", "bad")
    flagged = run(tmp_path, "archive.list", {"path": "evil.zip"})
    assert flagged["entries"][0]["unsafe"] is True
    with pytest.raises(ToolError, match="escapes"):
        run(tmp_path, "archive.extract", {"path": "evil.zip", "destination": "evil-out"})
    assert not (project / "evil.txt").exists() and not (tmp_path / "evil.txt").exists()

    with zipfile.ZipFile(project / "links.zip", "w") as archive:
        info = zipfile.ZipInfo("link")
        info.external_attr = (0o120777 << 16)
        archive.writestr(info, "/etc/passwd")
        archive.writestr("safe.txt", "ok")
    links = run(tmp_path, "archive.extract", {"path": "links.zip",
                                              "destination": "links-out"})
    assert links["files"] == ["links-out/safe.txt"]
    assert links["skipped"][0]["reason"] == "symlink"
    if os.name != "nt":
        (project / "real.txt").write_text("real\n", encoding="utf-8")
        (project / "link-source.txt").symlink_to(project / "real.txt")
        with pytest.raises(ToolError, match="symlink"):
            run(tmp_path, "archive.create", {"path": "linked.zip",
                                              "sources": ["link-source.txt"]})


def test_file_search_matches_literal_queries_line_by_line(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "mixed.txt").write_text(
        "Needle at top\nsecond line\nNEEDLE twice: needle needle\n"
        "café needle\nlast",
        encoding="utf-8")
    (project / "crlf.txt").write_bytes(b"one\r\ntwo needle\r\nthree NEEDLE\r\n")
    (project / "multi.txt").write_text("needle\n", encoding="utf-8")

    result = run(tmp_path, "file.search", {"query": "needle", "regex": False})
    assert [(item["path"], item["line"]) for item in result["matches"]] == [
        ("crlf.txt", 2), ("crlf.txt", 3), ("mixed.txt", 1),
        ("mixed.txt", 3), ("mixed.txt", 4), ("multi.txt", 1)]

    sensitive = run(tmp_path, "file.search",
                    {"query": "needle", "regex": False, "case_sensitive": True})
    assert [(item["path"], item["line"]) for item in sensitive["matches"]] == [
        ("crlf.txt", 2), ("mixed.txt", 3), ("mixed.txt", 4), ("multi.txt", 1)]

    accented = run(tmp_path, "file.search", {"query": "CAFÉ", "regex": False})
    assert [(item["path"], item["line"]) for item in accented["matches"]] == [
        ("mixed.txt", 4)]

    spanning = run(tmp_path, "file.search", {"query": "needle\n", "regex": False})
    assert spanning["matches"] == []


def test_file_search_returns_context_and_file_summary(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "one.txt").write_text("first\nneedle here\nthird\n", encoding="utf-8")
    (project / "two.txt").write_text("needle again\n", encoding="utf-8")
    result = run(tmp_path, "file.search", {"query": "needle", "regex": False,
                                            "context": 1, "files_only": True})
    assert result["files_only"] is True and result["file_count"] == 2
    assert result["files"] == [{"path": "one.txt", "matches": 1},
                               {"path": "two.txt", "matches": 1}]
    match = next(item for item in result["matches"] if item["path"] == "one.txt")
    assert match["before"] == [{"line": 1, "text": "first"}]
    assert match["after"] == [{"line": 3, "text": "third"}]


def test_git_inspect_show_and_branches_are_read_only(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    git = shutil.which("git")
    subprocess.run([git, "init", "-q"], cwd=project, check=True)
    subprocess.run([git, "config", "user.email", "test@example.com"], cwd=project, check=True)
    subprocess.run([git, "config", "user.name", "Test"], cwd=project, check=True)
    (project / "a.txt").write_text("one\n", encoding="utf-8")
    subprocess.run([git, "add", "a.txt"], cwd=project, check=True)
    subprocess.run([git, "commit", "-qm", "first commit"], cwd=project, check=True)
    shown = run(tmp_path, "git.inspect", {"action": "show", "ref": "HEAD"})
    assert shown["action"] == "show" and "first commit" in shown["text"]
    assert "+one" in shown["text"]
    branches = run(tmp_path, "git.inspect", {"action": "branches"})
    assert branches["action"] == "branches" and branches["count"] == 1
    assert branches["branches"][0]["current"] is True
    assert branches["branches"][0]["hash"]
    with pytest.raises(ToolError, match="valid commit ref"):
        run(tmp_path, "git.inspect", {"action": "show", "ref": "--help"})


def test_tool_write_targets_plans_multi_file_patches_and_moves():
    diff = ("--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-a\n+b\n"
            "--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-c\n+d\n")
    assert tool_write_targets("file.patch", {"diff": diff}) == ["a.txt", "b.txt"]
    assert tool_write_targets("file.patch", {"path": "one.py", "edits": []}) == ["one.py"]
    assert tool_write_targets("file.move", {"from": "a", "to": "b"}) == ["a", "b"]
    assert tool_write_targets("file.copy", {"from": "a", "to": "b"}) == ["b"]
    assert tool_write_targets("archive.extract", {"path": "bundle.tar.gz"}) == ["bundle"]
    assert tool_write_targets("csv.write", {"path": "data.csv"}) == ["data.csv"]
