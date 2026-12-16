"""Lexical tool projection for large tool catalogues."""

from __future__ import annotations

from mariana.agents.toolrag import core_names, project_tools, tokenize


def _catalog(count: int = 30) -> list[dict]:
    tools = [{
        "id": "file.read", "type": "file.read", "label": "Read a file",
        "description": "Read lines from a workspace file", "params": [{"key": "path"}],
    }, {
        "id": "file.edit", "type": "file.edit", "label": "Edit a file",
        "description": "Replace text in a workspace file", "params": [{"key": "path"}],
    }]
    for index in range(count):
        tools.append({
            "id": f"mcp:server-{index}:tool", "type": f"mcp:server-{index}:tool",
            "label": f"Tool {index}",
            "description": f"Handles domain action {index} for solar calendar events",
            "params": [{"key": "query"}],
        })
    tools.append({
        "id": "mcp:git:diff", "type": "mcp:git:diff", "label": "Git diff",
        "description": "Show working tree git diff for a repository",
        "params": [{"key": "path"}],
    })
    return tools


def test_small_catalog_and_empty_query_pass_through_unchanged():
    tools = _catalog(2)
    projected, changed = project_tools("anything", tools)
    assert projected == tools and changed is False
    large = _catalog(30)
    projected, changed = project_tools("", large)
    assert projected == large and changed is False


def test_large_catalog_projects_relevant_tools_and_keeps_core_in_order():
    tools = _catalog(30)
    selected, projected = project_tools(
        "show the git diff in the repository", tools,
        core=["file.read"], top_k=3, min_catalog=10)
    assert projected is True
    ids = [tool["id"] for tool in selected]
    assert ids[0] == "file.read"
    assert "mcp:git:diff" in ids
    assert len(selected) <= 4
    assert [tool["id"] for tool in tools].index("file.read") < ids.index("mcp:git:diff")
    assert core_names(tools) [0] == "file.read"


def test_tokenization_and_deterministic_ties():
    assert tokenize("Git_Diff v2") == ["git", "diff", "v2"]
    tools = _catalog(30)
    first, _ = project_tools("solar calendar", tools, core=[], top_k=5, min_catalog=10)
    second, _ = project_tools("solar calendar", list(tools), core=[], top_k=5,
                              min_catalog=10)
    assert [tool["id"] for tool in first] == [tool["id"] for tool in second]
    assert all(isinstance(tool, dict) for tool in first)


def test_core_names_strictly_respects_the_limit():
    tools = _catalog(10)
    assert core_names(tools, limit=0) == []
    assert len(core_names(tools, limit=1)) == 1
    limited = core_names(tools, limit=2)
    assert limited == ["file.read", "file.edit"]
    # Explicit always names are capped too and never exceed the limit.
    always = core_names(tools, always=["mcp:git:diff", "mcp:server-0:tool"], limit=1)
    assert len(always) == 1 and always[0] in {"mcp:git:diff", "mcp:server-0:tool"}
    assert core_names(tools, always=["missing"], limit=0) == []
