"""Skill marketplace: review gate, installs and model-assisted lifecycle."""

from __future__ import annotations

import json
import os

import pytest

from mariana.studio.skills import CATALOG, SkillStore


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
    from mariana.studio.skills import MAX_REVIEW_CONTENT_CHARS

    gateway = FakeGateway([safe_review()])
    store = SkillStore(tmp_path, gateway)
    body = "x" * (MAX_REVIEW_CONTENT_CHARS - 100) + "TAIL-END"
    store.review("debugging", body)
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "TAIL-END" in prompt
    assert prompt.endswith("TAIL-END")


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
