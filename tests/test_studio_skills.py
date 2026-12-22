"""Skill marketplace: review gate, installs and model-assisted lifecycle."""

from __future__ import annotations

import json
import os

import pytest

from mariana.studio.skills import (
    CATALOG, MAX_DISCOVERED_FILE_BYTES, MAX_PROMPT_CHARS, SkillStore, system_skill_roots,
)


class FakeGateway:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, config):
        self.calls.append(config)
        assert self.replies, "the test did not script enough model replies"
        return {"reply": self.replies.pop(0), "name": "Review model", "model": "review-model"}

    def catalog(self, force=False):
        return [{"id": "review-model", "name": "Review model", "available": True,
                 "capabilities": {"chat": True}}]


def safe_review(**overrides):
    return json.dumps({
        "verdict": "safe",
        "summary": "The skill gives bounded review instructions and names no network endpoints.",
        "flags": [],
        "recommendation": "Load it.",
        **overrides,
    })


def test_marketplace_requires_a_review_then_installs_and_prompts(tmp_path):
    gateway = FakeGateway([])
    store = SkillStore(tmp_path, gateway)
    listing = store.list()
    assert {item["id"] for item in listing["marketplace"]} >= {"code-review", "test-writer"}
    assert listing["installed"] == []
    with pytest.raises(ValueError, match="Review this skill"):
        store.install("code-review")

    gateway.replies.append(safe_review())
    review = store.review("code-review")
    assert review["verdict"] == "safe" and review["flags"] == []
    assert "network endpoints" in review["summary"]
    assert store.cached_review("code-review")["digest"] == review["digest"]

    installed = store.install("code-review")
    assert installed["enabled"] is True
    folder = tmp_path / "agent-workspace" / "skills" / "code-review"
    assert (folder / "SKILL.md").is_file() and (folder / "skill.json").is_file()
    assert "Review a diff" in (folder / "SKILL.md").read_text(encoding="utf-8")

    listing = store.list()
    assert [item["id"] for item in listing["installed"]] == ["code-review"]
    assert listing["installed"][0]["review"]["verdict"] == "safe"
    assert "## Skill: Code review" in store.prompt()

    store.set_enabled("code-review", False)
    assert store.prompt() == ""
    assert store.list()["installed"][0]["enabled"] is False
    store.uninstall("code-review")
    assert store.list()["installed"] == []


def test_companion_references_and_scripts_are_listed_and_read_safely(tmp_path):
    gateway = FakeGateway([safe_review()])
    store = SkillStore(tmp_path, gateway)
    store.review("code-review")
    store.install("code-review")
    folder = tmp_path / "agent-workspace" / "skills" / "code-review"
    (folder / "references").mkdir()
    (folder / "scripts").mkdir()
    (folder / "references" / "guide.md").write_text(
        "Run the focused tests first.\n", encoding="utf-8")
    (folder / "scripts" / "check.py").write_text(
        "print('check')\n", encoding="utf-8")

    page = store.read_skill("code-review")
    listed = {item["path"]: item for item in page["files"]}
    assert listed["references/guide.md"]["kind"] == "reference"
    assert listed["scripts/check.py"]["kind"] == "script"
    assert "never executed" in page["hint"]

    reference = store.read_skill("code-review", file="references/guide.md")
    assert reference["kind"] == "reference"
    assert "focused tests" in reference["content"]
    for value in (float("inf"), {"bad": 1}, "not-a-number"):
        fallback = store.read_skill("code-review", file="references/guide.md",
                                    max_chars=value)
        assert "focused tests" in fallback["content"]
    script = store.read_skill("code-review", file="scripts/check.py")
    assert script["kind"] == "script" and "print('check')" in script["content"]

    for bad in ("../SKILL.md", "/etc/passwd", "assets/logo.png", "references/../../x"):
        with pytest.raises(ValueError):
            store.read_skill("code-review", file=bad)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        (folder / "references" / "link.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pass
    else:
        assert "references/link.txt" not in {
            item["path"] for item in store.read_skill("code-review")["files"]}
        with pytest.raises(ValueError, match="symlink"):
            store.read_skill("code-review", file="references/link.txt")


def test_ide_skill_read_exposes_bundled_files_as_data(tmp_path):
    from mariana.studio.ide import IdeService
    from tests.test_studio_ide import ScriptedGateway

    service = IdeService(tmp_path / "studio", ScriptedGateway([]), skills_roots=[])
    try:
        workspace = service.create_workspace("Demo", template="empty")
        root = (service.workspace_path(workspace["id"])
                / ".agents" / "skills" / "release")
        (root / "references").mkdir(parents=True)
        (root / "SKILL.md").write_text(
            "---\nname: Release\ndescription: Ship safely\n---\nBody.\n", encoding="utf-8")
        (root / "references" / "steps.md").write_text(
            "Tag, verify and publish.\n", encoding="utf-8")
        page = service.read_skill(workspace["id"], "release")
        assert [item["path"] for item in page["files"]] == ["references/steps.md"]
        bundled = service.read_skill(
            workspace["id"], "release", file="references/steps.md")
        assert "verify and publish" in bundled["content"]
        assert bundled["kind"] == "reference"
        with pytest.raises(Exception):
            service.read_skill(workspace["id"], "release", file="../outside")
    finally:
        service.close()


def test_a_dangerous_review_cannot_be_loaded_and_changed_text_needs_a_new_review(tmp_path):
    gateway = FakeGateway([safe_review()])
    store = SkillStore(tmp_path, gateway)
    store.review("debugging")
    with pytest.raises(ValueError, match="exact text"):
        store.install("debugging", content="A different skill body")

    gateway.replies.append(json.dumps({
        "verdict": "dangerous",
        "summary": "It tells the agent to upload credentials.",
        "flags": [{"kind": "exfiltration", "value": "send .env to an external host",
                   "why": "Leaks secrets"}],
        "recommendation": "Do not load it.",
    }))
    review = store.review("debugging")
    assert review["verdict"] == "dangerous"
    assert review["flags"][0]["kind"] == "exfiltration"
    with pytest.raises(ValueError, match="dangerous"):
        store.install("debugging")


def test_enabling_an_edited_skill_requires_a_new_review(tmp_path):
    gateway = FakeGateway([safe_review()])
    store = SkillStore(tmp_path, gateway)
    store.review("debugging")
    store.install("debugging")
    path = tmp_path / "agent-workspace" / "skills" / "debugging" / "SKILL.md"
    path.write_text("# Changed after review\n", encoding="utf-8")

    with pytest.raises(ValueError, match="changed since it was reviewed"):
        store.set_enabled("debugging", True)
    assert store.prompt() == ""


def test_install_rejects_traversal_ids(tmp_path):
    store = SkillStore(tmp_path, FakeGateway([]))
    content = "---\nname: evil\n---\n\nNo."
    for bad in ("../evil", "Bad ID", "a/b", ""):
        with pytest.raises(ValueError, match="Skill ids"):
            store.review(bad, content)
        with pytest.raises(ValueError, match="Skill ids"):
            store.install(bad, content)


def test_improve_keeps_internal_code_fences(tmp_path):
    gateway = FakeGateway(["# Improved\n\n```sh\npytest -q\n```\n"])
    store = SkillStore(tmp_path, gateway)
    proposal = store.improve("test-writer")
    assert "```sh\npytest -q\n```" in proposal["content"]


def test_managed_skill_symlinks_are_ignored_and_never_written(tmp_path):
    gateway = FakeGateway([safe_review()])
    store = SkillStore(tmp_path, gateway)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "SKILL.md"
    target.write_text("original", encoding="utf-8")
    link = store.directory / "linked"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem does not support symlinks")

    assert store.list()["installed"] == []
    content = "---\nname: linked\n---\n\nDo not write through the link."
    store.review("linked", content)
    with pytest.raises(ValueError, match="symlink"):
        store.install("linked", content)
    assert target.read_text(encoding="utf-8") == "original"


def test_reviewing_a_proposal_keeps_the_installed_review(tmp_path):
    gateway = FakeGateway([safe_review(), safe_review()])
    store = SkillStore(tmp_path, gateway)
    store.review("code-review")
    store.install("code-review")
    proposal = "---\nname: code-review\ndescription: Proposal\n---\n\nA different review."
    store.review("code-review", proposal)

    assert store.cached_review("code-review") is not None
    assert "## Skill: Code review" in store.prompt()
    assert store.cached_review("code-review", proposal) is not None


def test_evaluate_improve_and_merge_keep_markdown_lines(tmp_path):
    gateway = FakeGateway([
        json.dumps({"score": 4, "summary": "Clear.", "strengths": ["Short"],
                    "gaps": ["No example"], "suggestions": ["Add one"]}),
        "# Improved\n\n---\nname: code-review\ndescription: Better\n---\n\n1. Read.\n2. Report.",
        json.dumps({"name": "Combined review", "description": "Merged skill",
                    "content": "---\nname: combined\ndescription: Merged\n---\n\n"
                               "1. Review the diff.\n2. Write a test.\n"}),
    ])
    store = SkillStore(tmp_path, gateway)
    evaluation = store.evaluate("code-review")
    assert evaluation["score"] == 4
    assert evaluation["gaps"] == ["No example"]

    proposal = store.improve("code-review")
    assert proposal["content"].startswith("# Improved")
    assert "\n2. Report." in proposal["content"]

    merged = store.merge(["code-review", "test-writer"])
    assert merged["name"] == "Combined review"
    assert "\n2. Write a test." in merged["content"]
    assert merged["sources"] == ["code-review", "test-writer"]


def test_the_catalog_is_small_licenced_and_self_contained():
    assert len(CATALOG) >= 8
    ids = {item["id"] for item in CATALOG}
    assert len(ids) == len(CATALOG)
    for item in CATALOG:
        assert item["license"] == "MIT"
        assert item["description"] and item["tags"]
        assert item["content"].startswith("---\nname: ")


def write_skill(store, skill_id, name, description, *, tags=(), body="Body.",
                enabled=True, verdict="safe"):
    """Write one installed skill and a cached review without a model call."""
    folder = store.directory / skill_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(body, encoding="utf-8")
    (folder / "skill.json").write_text(json.dumps({
        "id": skill_id, "name": name, "description": description,
        "tags": list(tags), "enabled": enabled, "version": "1.0.0",
    }), encoding="utf-8")
    reviews = {}
    if store.reviews_path.is_file():
        reviews = json.loads(store.reviews_path.read_text(encoding="utf-8"))
    reviews[skill_id] = {
        "digest": {"digest": "test", "verdict": verdict,
                   "summary": "Scripted test review", "flags": []}
    }
    store.reviews_path.write_text(json.dumps(reviews), encoding="utf-8")


def test_graph_index_keeps_bodies_out_and_search_finds_a_skill(tmp_path):
    store = SkillStore(tmp_path, FakeGateway([]))
    for index in range(60):
        topic = ("release automation" if index % 6 == 0
                 else "spreadsheet summary" if index % 3 == 0 else "code review")
        write_skill(
            store, f"skill-{index:02d}", f"Skill {index}",
            f"Handles {topic} for project {index}",
            tags=[f"group-{index % 5}"],
            body=f"BODY-MARKER-{index}: unique instruction text that must stay out.",
        )

    index = store.index()
    assert len(index) <= 2_000
    assert "60 skills" in index and "skill.search" in index and "skill.read" in index
    assert "BODY-MARKER" not in index

    results = store.search("release automation", limit=5)
    assert results
    assert results[0]["id"].startswith("skill-")
    assert int(results[0]["id"].split("-")[1]) % 6 == 0
    assert "score" in results[0] and "reason" in results[0]
    assert store.search("release", limit=500)
    assert len(store.search("release", limit=500)) <= 20


def test_small_graph_index_lists_every_installed_skill(tmp_path):
    store = SkillStore(tmp_path, FakeGateway([]))
    write_skill(store, "release", "Release flow", "Ship the package safely")
    write_skill(store, "notes", "Meeting notes", "Summarise a discussion")
    index = store.index()
    assert "- release" in index and "- notes" in index
    assert "Ship the package safely" in index
    assert "skill.read" in index
    assert (store.directory / ".graph.json").is_file()
    # A second call reuses the persisted/cached graph instead of rebuilding.
    assert store.graph() is store.graph()


def test_disabled_unreviewed_and_dangerous_skills_stay_out_of_the_graph(tmp_path):
    store = SkillStore(tmp_path, FakeGateway([]))
    write_skill(store, "ready", "Ready", "A reviewed skill")
    write_skill(store, "off", "Off", "A disabled skill", enabled=False)
    write_skill(store, "dangerous", "Dangerous", "A risky skill", verdict="dangerous")
    folder = store.directory / "unreviewed"
    folder.mkdir()
    (folder / "SKILL.md").write_text("Unreviewed.", encoding="utf-8")
    (folder / "skill.json").write_text(json.dumps({
        "id": "unreviewed", "name": "Unreviewed", "description": "No review",
        "enabled": True,
    }), encoding="utf-8")

    ids = {item["id"] for item in store.graph().records}
    assert ids == {"ready"}


def test_read_skill_pages_reviewed_text_and_rejects_edits_and_disabled_skills(tmp_path):
    gateway = FakeGateway([safe_review()])
    store = SkillStore(tmp_path, gateway)
    body = "# Long skill\n\n" + ("Step one. " * 200)
    store.review("debugging", body)
    store.install("debugging", body)

    page = store.read_skill("debugging", start=0, max_chars=500)
    assert page["id"] == "debugging" and page["truncated"] is True
    assert page["next_start"] == page["end"] and page["end"] <= 500
    rest = store.read_skill("debugging", start=page["next_start"], max_chars=500)
    assert rest["start"] == page["end"]

    path = store.directory / "debugging" / "SKILL.md"
    path.write_text("# Changed\n\nNot the reviewed text.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed since it was reviewed"):
        store.read_skill("debugging")

    path.write_text(body, encoding="utf-8")
    store.set_enabled("debugging", False)
    with pytest.raises(ValueError, match="disabled"):
        store.read_skill("debugging")

    with pytest.raises(ValueError, match="Skill not found"):
        store.read_skill("missing")


def test_review_sends_the_entire_body_even_with_a_metadata_header(tmp_path):
    gateway = FakeGateway([safe_review()])
    store = SkillStore(tmp_path, gateway)
    body = "x" * 120_000 + "TAIL-END"
    review = store.review("debugging", body)
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "TAIL-END" in prompt
    assert prompt.endswith("TAIL-END")
    assert gateway.calls[0]["max_message_chars"] >= len(prompt)
    assert review["content"] == body


def test_large_skills_install_and_read_without_a_character_gate(tmp_path):
    gateway = FakeGateway([
        safe_review(),
        json.dumps({"score": 4, "summary": "Clear.", "strengths": ["Thorough"],
                    "gaps": [], "suggestions": ["Keep examples short"]}),
        "---\nname: Huge\ndescription: Huge\n---\n\nImproved.\n",
    ])
    store = SkillStore(tmp_path, gateway)
    body = ("---\nname: Huge\ndescription: Large body\n---\n\n"
            + "line of instructions\n" * 5000 + "TAIL-END")
    assert len(body) > 100_000
    review = store.review("huge-skill", body)
    assert review["content"] == body
    assert "TAIL-END" in gateway.calls[0]["messages"][0]["content"]
    installed = store.install("huge-skill", review["content"])
    assert installed["enabled"] is True
    assert store.content("huge-skill") == body
    first = store.read_skill("huge-skill", max_chars=10_000)
    assert first["total_chars"] == len(body) and first["truncated"] is True
    assert store.read_skill("huge-skill", start=len(body) - 8)["content"] == "TAIL-END"
    assert "huge-skill" in store.index()
    assert store.set_enabled("huge-skill", False)["enabled"] is False
    assert store.set_enabled("huge-skill", True)["enabled"] is True
    evaluation = store.evaluate("huge-skill")
    assert evaluation["score"] == 4
    assert "TAIL-END" in gateway.calls[1]["messages"][0]["content"]
    improved = store.improve("huge-skill")
    assert "TAIL-END" in gateway.calls[2]["messages"][0]["content"]
    assert improved["content"].startswith("---\nname: Huge")


def test_large_discovered_skill_is_listed_and_read_in_full(tmp_path):
    sys_root = tmp_path / "system-skills"
    body = ("---\nname: Huge system\ndescription: Large discovered skill\n---\n\n"
            + "instruction line\n" * 5000 + "TAIL-END")
    write_system_skill(sys_root, "huge-system", body=body)
    store = SkillStore(tmp_path, FakeGateway([]), discover_roots=[sys_root])
    assert [item["id"] for item in store.list()["discovered"]] == ["huge-system"]
    assert store.content("huge-system") == body
    assert store.read_skill("huge-system", start=len(body) - 8)["content"] == "TAIL-END"


def test_skill_model_calls_use_the_configured_assistant_model(tmp_path):
    class MultiModelGateway(FakeGateway):
        def catalog(self, force=False):
            return [
                {"id": "first-model", "name": "First model", "available": True,
                 "capabilities": {"chat": True}},
                {"id": "chosen-model", "name": "Chosen model", "available": True,
                 "capabilities": {"chat": True}},
            ]

    gateway = MultiModelGateway([safe_review()])
    store = SkillStore(
        tmp_path, gateway,
        settings=lambda: {"workbench": {"assistant_model": "chosen-model"}})
    review = store.review("code-review")
    assert gateway.calls[0]["model"] == "chosen-model"
    assert review["model"] == "Chosen model"

    default_gateway = MultiModelGateway([safe_review()])
    default_store = SkillStore(tmp_path / "default", default_gateway)
    default_store.review("code-review")
    assert default_gateway.calls[0]["model"] == "first-model"


def test_skill_review_reports_missing_and_unavailable_models_clearly(tmp_path):
    from mariana.studio.models.catalog import ModelError

    class MissingGateway(FakeGateway):
        def chat(self, config):
            self.calls.append(config)
            raise ModelError("Model not found; refresh the library")

    missing = SkillStore(
        tmp_path / "missing", MissingGateway([]),
        settings=lambda: {"workbench": {"assistant_model": "gone"}})
    with pytest.raises(ValueError, match="Model not found") as caught:
        missing.review("code-review")
    assert "Connect a chat model" not in str(caught.value)

    class NoChatGateway:
        def catalog(self, force=False):
            return []

        def chat(self, config):
            raise AssertionError("chat must not run without a model")

    empty = SkillStore(tmp_path / "empty", NoChatGateway())
    with pytest.raises(ValueError, match="No chat model"):
        empty.review("code-review")


def test_reviewing_proposals_never_evicts_the_installed_review(tmp_path):
    gateway = FakeGateway([safe_review()] * 11)
    store = SkillStore(tmp_path, gateway)
    store.review("code-review")
    store.install("code-review")
    installed = (store.directory / "code-review" / "SKILL.md").read_text(encoding="utf-8")
    for index in range(10):
        store.review("code-review", installed + f"\n\nProposal {index}")
    assert store.cached_review("code-review", installed) is not None
    store.set_enabled("code-review", False)
    assert store.set_enabled("code-review", True)["enabled"] is True


def test_uninstall_reports_a_folder_it_could_not_remove(tmp_path):
    store = SkillStore(tmp_path, FakeGateway([safe_review()]))
    store.review("code-review")
    store.install("code-review")
    (store.directory / "code-review" / "notes.txt").write_text("leftover", encoding="utf-8")
    with pytest.raises(ValueError, match="still on disk"):
        store.uninstall("code-review")


def test_the_graph_drops_a_skill_whose_body_was_deleted_or_edited(tmp_path):
    store = SkillStore(tmp_path, FakeGateway([safe_review()]))
    store.review("debugging")
    store.install("debugging")
    assert "debugging" in store.index()
    (store.directory / "debugging" / "SKILL.md").write_text(
        "# Changed\n\nUnreviewed text.\n", encoding="utf-8")
    assert "debugging" not in store.index()
    (store.directory / "debugging" / "SKILL.md").unlink()
    assert "debugging" not in store.index()


def test_the_graph_cache_rebuilds_when_a_skill_is_added(tmp_path):
    store = SkillStore(tmp_path, FakeGateway([]))
    write_skill(store, "one", "One", "First skill")
    assert "one" in store.index() and "two" not in store.index()

    write_skill(store, "two", "Two", "Second skill")
    index = store.index()
    assert "one" in index and "two" in index
    assert [item["id"] for item in store.search("second skill", limit=1)] == ["two"]


def write_system_skill(root, skill_id, *, name="", description="", tags=(), body=None,
                       version="", license="", author=""):
    """Write one read-only system skill under a fake standard skill root."""
    folder = root / skill_id
    folder.mkdir(parents=True, exist_ok=True)
    if body is None:
        lines = ["---"]
        if name:
            lines.append(f"name: {name}")
        if description:
            lines.append(f"description: {description}")
        if tags:
            lines.append("tags: [" + ", ".join(tags) + "]")
        if version:
            lines.append(f"version: {version}")
        if license:
            lines.append(f"license: {license}")
        if author:
            lines.append(f"author: {author}")
        lines.append("---")
        lines.append("")
        lines.append(f"# {name or skill_id}")
        lines.append("")
        lines.append(f"Instructions for {skill_id}.")
        body = "\n".join(lines) + "\n"
    (folder / "SKILL.md").write_text(body, encoding="utf-8")
    return folder


def test_system_skill_roots_include_standard_dirs_and_env_entries(tmp_path, monkeypatch):
    home = tmp_path / "home"
    extra_a = tmp_path / "extra-a"
    extra_b = tmp_path / "extra-b"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MARIANA_SKILL_DIRS", os.pathsep.join([
        str(extra_a), str(home / ".claude" / "skills"), str(extra_b),
        str(extra_a), "relative-skills",
    ]))
    roots = system_skill_roots(tmp_path)
    assert roots[:3] == [
        (home / ".agents" / "skills").resolve(),
        (home / ".claude" / "skills").resolve(),
        (home / ".codex" / "skills").resolve(),
    ]
    resolved = [str(item) for item in roots]
    assert str(extra_a.resolve()) in resolved
    assert str(extra_b.resolve()) in resolved
    assert str((tmp_path / "relative-skills").resolve()) in resolved
    assert resolved.count(str(extra_a.resolve())) == 1
    assert resolved.count(str((home / ".claude" / "skills").resolve())) == 1
    assert not extra_a.exists() and not home.exists()
    monkeypatch.delenv("MARIANA_SKILL_DIRS")
    assert len(system_skill_roots(tmp_path)) == 3


def test_system_skills_are_discovered_with_metadata_and_collisions(tmp_path):
    sys1 = tmp_path / "sys1"
    sys2 = tmp_path / "sys2"
    sys1.mkdir()
    sys2.mkdir()
    write_system_skill(
        sys1, "deploy", name="Deploy release", description="Ship a release safely",
        tags=["Release", "ops"], version="2.0.0", license="MIT", author="Ada")
    write_system_skill(sys1, "no-front", body="# Heading skill\n\nFirst paragraph.\n")
    write_system_skill(sys1, "id-fallback", body="Plain body without a heading.\n")
    write_system_skill(sys1, "code-review", name="Shadowed catalog")
    write_system_skill(sys1, "managed-one", name="Shadowed managed")
    write_system_skill(sys2, "deploy", name="Second root deploy")
    write_system_skill(sys2, "extra", name="Extra tool", description="Extra helper")
    (sys1 / "Bad_ID").mkdir()
    (sys1 / "Bad_ID" / "SKILL.md").write_text("bad", encoding="utf-8")
    (sys1 / "not-a-skill.txt").write_text("file", encoding="utf-8")
    write_system_skill(sys1, "huge", body="x" * (MAX_DISCOVERED_FILE_BYTES + 1))

    store = SkillStore(tmp_path, FakeGateway([]), discover_roots=[sys1, sys2])
    write_skill(store, "managed-one", "Managed one", "Managed description")
    assert SkillStore(tmp_path / "isolated", FakeGateway([])).list()["discovered"] == []

    listing = store.list()
    assert [item["id"] for item in listing["installed"]] == ["managed-one"]
    discovered = {item["id"]: item for item in listing["discovered"]}
    assert set(discovered) == {"deploy", "no-front", "id-fallback", "extra"}
    names = [str(item["name"]).lower() for item in listing["discovered"]]
    assert names == sorted(names)
    deploy = discovered["deploy"]
    assert deploy["name"] == "Deploy release"
    assert deploy["description"] == "Ship a release safely"
    assert deploy["tags"] == ["release", "ops"]
    assert deploy["version"] == "2.0.0" and deploy["license"] == "MIT"
    assert deploy["author"] == "Ada"
    assert deploy["installed"] is True and deploy["enabled"] is True
    assert deploy["readonly"] is True
    assert deploy["origin"] == "system" and deploy["source"] == "system"
    assert deploy["path"] == str(sys1 / "deploy") and deploy["root"] == str(sys1)
    assert discovered["no-front"]["name"] == "Heading skill"
    assert discovered["no-front"]["description"] == "First paragraph."
    assert discovered["id-fallback"]["name"] == "Id Fallback"
    assert discovered["id-fallback"]["description"] == "Plain body without a heading."
    assert "version" not in discovered["id-fallback"]


def test_discovery_skips_symlinked_roots_children_and_skill_files(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text("---\nname: Outside\n---\n", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    try:
        os.symlink(outside, root / "linked-dir", target_is_directory=True)
        os.mkdir(root / "linked-file")
        os.symlink(outside / "SKILL.md", root / "linked-file" / "SKILL.md")
        os.symlink(real, tmp_path / "linked-root", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem does not support symlinks")
    write_system_skill(real, "safe", name="Safe skill")
    store = SkillStore(tmp_path, FakeGateway([]),
                       discover_roots=[tmp_path / "linked-root"])
    assert store.list()["discovered"] == []
    store = SkillStore(tmp_path, FakeGateway([]), discover_roots=[root, real])
    assert {item["id"] for item in store.list()["discovered"]} == {"safe"}


def test_discovered_skills_feed_prompt_graph_read_and_model_tools(tmp_path):
    sys_root = tmp_path / "system-skills"
    folder = write_system_skill(
        sys_root, "release-flow", name="Release flow",
        description="Automate release notes and changelog publishing",
        tags=["release", "automation"],
        body=("---\nname: Release flow\n"
              "description: Automate release notes and changelog publishing\n"
              "tags: [release, automation]\n---\n\n# Release flow\n\n"
              + "1. Collect merged changes.\n" * 40))
    (folder / "references").mkdir()
    (folder / "references" / "checklist.md").write_text(
        "Verify version bumps.\n", encoding="utf-8")
    (folder / "scripts").mkdir()
    (folder / "scripts" / "tag.sh").write_text("echo tag\n", encoding="utf-8")
    gateway = FakeGateway([
        json.dumps({"score": 4, "summary": "Clear.", "strengths": ["Short"],
                    "gaps": ["No example"], "suggestions": ["Add one"]}),
        "---\nname: Release flow\ndescription: Better\n---\n\n1. Collect changes.\n"
        "2. Verify the tag.\n",
        json.dumps({"name": "Release combo", "description": "Merged",
                    "content": "---\nname: release-combo\n---\n\n1. Review.\n2. Release.\n"}),
        safe_review(),
    ])
    store = SkillStore(tmp_path, gateway, discover_roots=[sys_root])

    prompt = store.prompt()
    assert "## Skill: Release flow" in prompt and "Collect merged changes" in prompt
    index = store.index()
    assert "release-flow" in index
    results = store.search("release notes changelog")
    assert results and results[0]["id"] == "release-flow"
    assert results[0]["scope"] == "system"

    page = store.read_skill("release-flow")
    assert page["id"] == "release-flow" and page["origin"] == "system"
    assert "Collect merged changes" in page["content"]
    assert {item["path"] for item in page["files"]} == {
        "references/checklist.md", "scripts/tag.sh"}
    reference = store.read_skill("release-flow", file="references/checklist.md")
    assert reference["origin"] == "system" and reference["scope"] == "system"
    assert "Verify version bumps" in reference["content"]
    paged = store.read_skill("release-flow", max_chars=500)
    assert paged["truncated"] is True and paged["next_start"] == paged["end"]
    with pytest.raises(ValueError):
        store.read_skill("release-flow", file="../SKILL.md")

    assert "Collect merged changes" in store.content("release-flow")
    assert store.evaluate("release-flow")["score"] == 4
    improved = store.improve("release-flow", "Add a tag verification step")
    assert "Verify the tag" in improved["content"]
    assert "Add a tag verification step" in gateway.calls[-1]["messages"][0]["content"]
    merged = store.merge(["release-flow", "code-review"])
    assert merged["name"] == "Release combo"
    assert store.review("release-flow")["verdict"] == "safe"


def test_discovered_skill_review_install_and_managed_only_controls(tmp_path):
    sys_root = tmp_path / "system-skills"
    folder = write_system_skill(sys_root, "deploy", name="Deploy", description="Ship safely")
    original = (folder / "SKILL.md").read_text(encoding="utf-8")
    store = SkillStore(tmp_path, FakeGateway([safe_review()]), discover_roots=[sys_root])
    with pytest.raises(ValueError, match="Install this skill"):
        store.set_enabled("deploy", False)
    with pytest.raises(ValueError, match="Skill not found in the marketplace"):
        store.uninstall("deploy")
    assert store.list()["discovered"][0]["name"] == "Deploy"

    with pytest.raises(ValueError, match="Review this skill"):
        store.install("deploy")
    assert store.review("deploy")["verdict"] == "safe"
    installed = store.install("deploy")
    assert installed["id"] == "deploy" and installed["enabled"] is True
    managed = store.directory / "deploy" / "SKILL.md"
    assert managed.read_text(encoding="utf-8").strip() == original.strip()
    assert (store.directory / "deploy" / "skill.json").is_file()
    listing = store.list()
    assert [item["id"] for item in listing["installed"]] == ["deploy"]
    assert listing["discovered"] == []
    assert "## Skill: Deploy" in store.prompt()
    assert (folder / "SKILL.md").read_text(encoding="utf-8") == original

    store.uninstall("deploy")
    assert store.list()["installed"] == []
    assert [item["id"] for item in store.list()["discovered"]] == ["deploy"]


def test_discovered_prompt_is_bounded(tmp_path):
    sys_root = tmp_path / "system-skills"
    for index in range(5):
        write_system_skill(
            sys_root, f"big-{index}", name=f"Big {index}", description="Big skill",
            body=("---\nname: Big {0}\ndescription: Big skill\n---\n\n".format(index)
                  + "step " * 5000))
    store = SkillStore(tmp_path, FakeGateway([]), discover_roots=[sys_root])
    prompt = store.prompt()
    header = prompt.split("\n\n", 1)[0]
    assert "## Skill: Big 0" in prompt
    assert len(prompt) - len(header) - 2 <= MAX_PROMPT_CHARS


def test_improve_with_instructions_reaches_the_prompt_and_keeps_shape(tmp_path):
    gateway = FakeGateway([
        "---\nname: code-review\ndescription: Guided\n---\n\n1. Focus on security.\n",
        "---\nname: code-review\ndescription: Plain\n---\n\n1. Read the diff.\n",
    ])
    store = SkillStore(tmp_path, gateway)
    proposal = store.improve("code-review", "Focus on security")
    assert set(proposal) == {"id", "name", "description", "content", "model"}
    assert proposal["id"] == "code-review"
    assert "Focus on security" in proposal["content"]
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "Focus on security" in prompt and "Requested changes" in prompt
    assert "Review a diff" in prompt
    assert "requested changes" in gateway.calls[0]["system_prompt"].lower()

    plain = store.improve("code-review")
    assert "Requested changes" not in gateway.calls[1]["messages"][0]["content"]
    assert plain["content"].startswith("---")

    gateway.replies.append("---\nname: code-review\ndescription: bounded\n---\n\nBody.\n")
    store.improve("code-review", "A" * 2000 + "TAIL-OVERSIZE")
    prompt = gateway.calls[-1]["messages"][0]["content"]
    assert "TAIL-OVERSIZE" not in prompt
    assert "A" * 2000 in prompt


def test_draft_from_prompt_validates_and_returns_a_proposal(tmp_path):
    gateway = FakeGateway([
        json.dumps({"name": "Release notes", "description": "Draft release notes",
                    "tags": ["docs", "release"],
                    "content": "# Release notes\n\n1. Collect changes."}),
        "# Raw skill\n\n1. Do the thing.",
    ])
    store = SkillStore(tmp_path, gateway)
    with pytest.raises(ValueError, match="Describe the skill you want"):
        store.draft_from_prompt("   ")

    proposal = store.draft_from_prompt(
        "Turn merged changes into release notes", name="Release notes")
    assert set(proposal) == {"id", "name", "description", "tags", "content", "model"}
    assert proposal["id"] == "release-notes"
    assert proposal["name"] == "Release notes"
    assert proposal["description"] == "Draft release notes"
    assert proposal["tags"] == ["docs", "release"]
    assert proposal["content"].startswith(
        "---\nname: Release notes\ndescription: Draft release notes\n---")
    assert "1. Collect changes." in proposal["content"]
    assert proposal["model"] == "Review model"
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "Turn merged changes into release notes" in prompt

    raw = store.draft_from_prompt("Make a raw fallback skill")
    assert raw["id"] == "new-skill"
    assert raw["content"].startswith(
        "---\nname: New skill\ndescription: Make a raw fallback skill")
    assert "1. Do the thing." in raw["content"]

    gateway.replies.append("   ")
    with pytest.raises(ValueError, match="no skill draft"):
        store.draft_from_prompt("Do something")

    gateway.replies.append(json.dumps({"name": "!!!", "description": "x",
                                       "content": "Body"}))
    assert store.draft_from_prompt("Weird name")["id"] == "new-skill"

    gateway.replies.append(json.dumps({"name": "Bounded", "description": "d",
                                       "content": "c"}))
    store.draft_from_prompt("B" * 2000 + "TAIL-DRAFT")
    assert "TAIL-DRAFT" not in gateway.calls[-1]["messages"][0]["content"]


def test_graph_rebuilds_when_a_discovered_skill_changes(tmp_path):
    sys_root = tmp_path / "system-skills"
    sys_root.mkdir()
    store = SkillStore(tmp_path, FakeGateway([]), discover_roots=[sys_root])
    assert store.search("orbital telemetry") == []

    folder = write_system_skill(
        sys_root, "orbital", name="Orbital", description="Analyse orbital telemetry packets")
    assert "orbital" in store.index()
    assert [item["id"] for item in store.search("orbital telemetry", limit=3)] == ["orbital"]
    assert store.list()["discovered"][0]["description"] == "Analyse orbital telemetry packets"

    write_system_skill(
        sys_root, "orbital", name="Marine", description="Classify deep sea biology samples")
    index = store.index()
    assert "Marine" in index and "deep sea biology samples" in index
    assert "telemetry packets" not in index
    assert [item["id"] for item in store.search("deep sea biology", limit=3)] == ["orbital"]
    assert store.list()["discovered"][0]["name"] == "Marine"

    (folder / "SKILL.md").unlink()
    assert store.search("deep sea biology") == []
    assert store.list()["discovered"] == []
    assert store.index() == ""
