"""Skill graph: tokenisation, bounded search, prompt index and persistence."""

from __future__ import annotations

import json
import time

from mariana.studio.skill_graph import (
    FULL_INDEX_LIMIT,
    MAX_RESULTS,
    SkillGraph,
    _tokens,
    normalize_record,
)


def record(skill_id: str, name: str, description: str, **extra) -> dict:
    return {"id": skill_id, "name": name, "description": description, **extra}


def test_tokens_split_camel_case_and_drop_common_words():
    tokens = _tokens("ReviewHTTPServer pull_request for the API")
    assert "review" in tokens and "http" in tokens and "server" in tokens
    assert "pull_request" in tokens
    assert "for" not in tokens and "the" not in tokens


def test_normalize_record_bounds_and_deduplicates_metadata():
    value = normalize_record({
        "id": " Code-Review ",
        "name": "  Code   review ",
        "description": "x" * 900,
        "tags": ["Quality", "quality", " ship "],
        "keywords": "diff, tests, diff",
        "path": "/private/SKILL.md",
    })
    assert value["id"] == "code-review"
    assert value["name"] == "Code review"
    assert len(value["description"]) == 600
    assert value["tags"] == ["quality", "ship"]
    assert value["keywords"] == ["diff", "tests"]
    assert "path" not in value
    assert normalize_record({"name": "no id"}) is None


def test_search_finds_the_skill_by_task_vocabulary_and_tag():
    graph = SkillGraph([
        record("code-review", "Code review", "Review a diff for regressions",
               tags=["quality"]),
        record("release", "Release flow", "Ship a package with checks",
               tags=["shipping"]),
        record("notes", "Meeting notes", "Summarise a discussion"),
    ])
    results = graph.search("quality regressions", limit=5)
    assert results and results[0]["id"] == "code-review"
    assert "score" in results[0] and "reason" in results[0]
    assert graph.search("ship the release", limit=1)[0]["id"] == "release"
    assert graph.search("", limit=5) == []
    assert graph.search("unrelated phrase", limit=5) == []


def test_search_scopes_and_limit_are_bounded():
    graph = SkillGraph([
        record("workspace-skill", "Review", "Review code", scope="workspace"),
        record("user-skill", "Review", "Review code", scope="user"),
    ] + [record(f"extra-{index}", "Review", "Review code") for index in range(40)])

    workspace = graph.search("review", limit=50, scopes=["workspace"])
    assert workspace and all(item["scope"] == "workspace" for item in workspace)
    assert len(graph.search("review", limit=500)) == MAX_RESULTS
    assert len(graph.search("review", limit="bad")) <= MAX_RESULTS


def test_tag_expansion_uses_specific_tags_not_hub_tags():
    records = [
        record("alpha-seed", "Alpha", "Alpha seed", tags=["specific", "hub"]),
        record("alpha-neighbour", "Neighbour", "Something else",
               tags=["specific"]),
    ]
    records.extend(
        record(f"hub-{index}", f"Unrelated {index}", "Different work",
               tags=["hub"])
        for index in range(90)
    )
    graph = SkillGraph(records)
    results = {item["id"] for item in graph.search("alpha", limit=20)}
    # The specific tag pulls its one neighbour in; the hub tag is shared by
    # most of the collection and must not swarm the ranking.
    assert "alpha-neighbour" in results
    assert "hub-0" not in results


def test_small_index_lists_every_id_and_large_index_stays_bounded():
    small = SkillGraph([
        record(f"skill-{index}", f"Skill {index}", "Description")
        for index in range(FULL_INDEX_LIMIT)
    ])
    text = small.index_text()
    for index in range(FULL_INDEX_LIMIT):
        assert f"- skill-{index}" in text
    assert "skill.read" in text
    assert "skill.search" not in text
    assert len(text) <= 1_400

    large = SkillGraph([
        record(f"skill-{index}", f"Skill {index}", "Body should never appear",
               tags=[f"group-{index % 12}"])
        for index in range(400)
    ])
    text = large.index_text(max_chars=1_400)
    assert len(text) <= 1_400
    assert "skill.search" in text and "skill.read" in text
    assert "Body should never appear" not in text
    assert "- group-0" in text
    assert text.count("skill-") <= 60


def test_small_index_keeps_every_id_visible_with_long_descriptions():
    graph = SkillGraph([
        record(f"skill-{index}", f"Skill {index}", "x" * 600)
        for index in range(FULL_INDEX_LIMIT)
    ])
    text = graph.index_text(max_chars=900)
    assert len(text) <= 900
    assert "Also available" in text
    for index in range(FULL_INDEX_LIMIT):
        assert f"skill-{index}" in text


def test_large_index_falls_back_to_terms_without_tags():
    graph = SkillGraph([
        record(f"skill-{index}", f"Skill {index}", f"Handles workflow {index}")
        for index in range(100)
    ])
    text = graph.index_text(max_chars=1_400, title="Skills")
    assert len(text) <= 1_400
    assert "Skills: 100 skills" in text
    assert "workflow" in text or "handles" in text


def test_graph_round_trips_and_rejects_stale_or_malformed_caches(tmp_path):
    graph = SkillGraph([
        record("one", "One", "First", tags=["a"]),
        record("two", "Two", "Second", tags=["b"]),
    ], fingerprint="now")
    path = tmp_path / ".graph.json"
    assert graph.save(path)
    loaded = SkillGraph.load(path, fingerprint="now")
    assert loaded is not None
    assert [item["id"] for item in loaded.search("second", limit=2)] == ["two"]
    assert SkillGraph.load(path, fingerprint="older") is None

    path.write_text("{not json", encoding="utf-8")
    assert SkillGraph.load(path) is None
    path.write_text(json.dumps({"version": 999, "records": []}), encoding="utf-8")
    assert SkillGraph.load(path) is None


def test_ten_thousand_skills_build_and_search_within_a_generous_budget():
    records = []
    for index in range(10_000):
        topic = ("data analysis" if index % 3 == 0
                 else "release automation" if index % 5 == 0 else "code review")
        records.append(record(
            f"skill-{index:05d}", f"Handler {index}", f"Handles {topic} workflow {index}",
            tags=[f"topic-{index % 40}"],
            scope="workspace" if index % 2 == 0 else "user",
        ))
    started = time.perf_counter()
    graph = SkillGraph(records, fingerprint="ten-thousand")
    build_seconds = time.perf_counter() - started
    started = time.perf_counter()
    results = graph.search("release automation", limit=8)
    search_seconds = time.perf_counter() - started

    assert results and len(results) == 8
    assert build_seconds < 3.0
    assert search_seconds < 0.5
    text = graph.index_text(max_chars=1_800)
    assert len(text) <= 1_800
    assert "10000 skills" in text and "skill.search" in text
