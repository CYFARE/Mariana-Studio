"""IDE workspaces: sandboxed files, versions, search, snapshots and coding runs."""

from __future__ import annotations

import base64
import copy
import difflib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

from mariana.studio import ide as ide_module
from mariana.studio.errors import (BadRequestError, ConflictError, NotFoundError,
                                   UnavailableError)
from mariana.studio.ide import IdeRun, IdeService, MAX_FORMAT_REPAIRS
from mariana.agents.tools import ToolError, execute_ability
from tests.helpers import wait_for

FINISHED = {"completed", "failed", "cancelled"}


class ScriptedGateway:
    """A chat gateway whose replies drive the coding loop without a model."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def catalog(self, force=False):
        return [{"id": "fake-coder", "name": "Fake coder", "available": True,
                 "capabilities": {"chat": True}, "reason": ""}]

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        reply = self.replies.pop(0) if self.replies else '{"final": "done"}'
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "usage": {"prompt_tokens": 5,
                                                          "completion_tokens": 3},
               "elapsed": 0.01}

    def chat(self, config):
        self.calls.append(copy.deepcopy(config))
        reply = self.replies.pop(0) if self.replies else "ls -la"
        return {"reply": reply, "name": "Fake coder", "model": "fake-coder"}


class BlockingGateway(ScriptedGateway):
    """Hold the first stream open until the test releases it."""

    def __init__(self):
        super().__init__([])
        self.started = threading.Event()
        self.release = threading.Event()

    def stream(self, config, cancelled=None):
        self.started.set()
        self.release.wait(5)
        reply = '{"final": "done"}'
        yield {"type": "done", "reply": reply, "usage": {}}


class RequestScopedGateway(ScriptedGateway):
    """Set the per-request event when a stream ends, exactly like ModelGateway."""

    def stream(self, config, cancelled=None):
        request = cancelled or threading.Event()
        try:
            yield from super().stream(config, request)
        finally:
            request.set()


class ReasoningGateway(ScriptedGateway):
    """A reasoning model that first returns hidden thinking only."""

    def __init__(self, silent: bool = False, finish: str = "length",
                 first_usage: dict | None = None):
        super().__init__([])
        self.silent = silent
        self.finish = finish
        self.first_usage = first_usage
        self.calls: list[dict] = []

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        if self.silent or len(self.calls) == 1:
            yield {"type": "reasoning", "text": "Read every file before changing anything."}
            usage = (self.first_usage if self.first_usage is not None else
                     {"prompt_tokens": 12, "completion_tokens": config["max_tokens"]})
            yield {"type": "done", "reply": "", "finish_reason": self.finish,
                   "usage": usage}
            return
        reply = '{"final": "Restructured the vault."}'
        yield {"type": "reasoning", "text": "The structure is clear now."}
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "finish_reason": "stop",
               "usage": {"prompt_tokens": 12, "completion_tokens": 8}}


class EndpointReasoningGateway(ReasoningGateway):
    """A reasoning endpoint that declares more output room than one IDE step uses."""

    def __init__(self, declared: int = 32_768):
        super().__init__()
        self.declared = declared

    def catalog(self, force=False):
        return [{"id": "fake-coder", "name": "Fake coder", "available": True,
                 "capabilities": {"chat": True}, "reason": "",
                 "detail": {"max_output_tokens": self.declared}}]

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        if len(self.calls) == 1 or config["max_tokens"] <= ide_module.MAX_OUTPUT_TOKENS:
            yield {"type": "reasoning", "text": "This endpoint needs more room."}
            yield {"type": "done", "reply": "", "finish_reason": "length",
                   "usage": {"prompt_tokens": 12,
                             "completion_tokens": config["max_tokens"]}}
            return
        reply = '{"final": "Finished with the endpoint budget."}'
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "finish_reason": "stop",
               "usage": {"prompt_tokens": 12, "completion_tokens": 8}}


class MarkupReasoningGateway(ReasoningGateway):
    """A reasoning stream that leaks a DSML call block into the thought row."""

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        yield {"type": "reasoning", "text": (
            "I should inspect the file.\n"
            '<｜｜DSML｜｜ invoke name="file.read">'
            '<｜｜DSML｜｜ parameter name="path" string="true">app.py</｜｜DSML｜｜ parameter>'
            '</｜｜DSML｜｜ invoke>\n'
            "Now I know the shape."
        )}
        reply = '{"final": "Done."}'
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "finish_reason": "stop",
               "usage": {"prompt_tokens": 12, "completion_tokens": 8}}


class CheckpointGateway(ScriptedGateway):
    """Run one tool round, then hold the next model call for inspection."""

    def __init__(self):
        super().__init__([])
        self.blocked = threading.Event()
        self.release = threading.Event()

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        if len(self.calls) == 1:
            reply = '{"tool": "file.read", "input": {"path": "main.py"}}'
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "finish_reason": "stop",
                   "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
            return
        self.blocked.set()
        self.release.wait(5)
        reply = '{"final": "Finished after the checkpoint."}'
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "finish_reason": "stop",
               "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


class FlakyGateway(ScriptedGateway):
    """Fail the first request as if the endpoint dropped the connection."""

    def __init__(self):
        super().__init__([])
        self.calls: list[dict] = []

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        if len(self.calls) == 1:
            raise UnavailableError("endpoint offline")
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        reply = '{"final": "Recovered from a network failure."}'
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "finish_reason": "stop",
               "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


@pytest.fixture()
def service(tmp_path):
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[])
    yield instance
    instance.close()


def make_workspace(service, name="demo"):
    return service.create_workspace(name, template="python")


def run_until_finished(service, run_id, timeout=10.0):
    return wait_for(lambda: (lambda snap: snap if snap["status"] in FINISHED else None)(
        service.get_run(run_id)), timeout=timeout)


IDE_JS = (Path(__file__).resolve().parents[1]
          / "mariana" / "studio" / "web" / "js" / "views" / "ide.js")


def ide_js_block(start_marker: str, end_marker: str) -> str:
    """The source between two markers in the IDE view script."""
    source = IDE_JS.read_text(encoding="utf-8")
    start = source.index(start_marker)
    return source[start:source.index(end_marker, start)]


def test_language_detection_covers_popular_extensions_and_filenames():
    assert ide_module._language(Path("app.py")) == "Python"
    assert ide_module._language(Path("web.tsx")) == "TypeScript"
    assert ide_module._language(Path("main.rs")) == "Rust"
    assert ide_module._language(Path("Dockerfile")) == "Dockerfile"
    assert ide_module._language(Path("CMakeLists.txt")) == "CMake"
    assert ide_module._language(Path("styles.scss")) == "SCSS"
    assert ide_module._language(Path("query.graphql")) == "GraphQL"
    assert ide_module._language(Path("notes.unknown")) == "UNKNOWN"


def test_language_names_cover_dotfiles_paths_and_unknown_suffixes():
    assert ide_module._language_name(".env") == "Config"
    assert ide_module._language_name(".env.local") == "LOCAL"
    assert ide_module._language_name("..hidden") == "Text"
    assert ide_module._language_name("trailing.") == "Text"
    assert ide_module._language_name("") == "Text"
    assert ide_module._language_name("src/component.TSX") == "TypeScript"
    assert ide_module._language_name("archive.tar.gz") == "GZ"


def test_first_hunk_line_points_at_the_first_added_line():
    diff = "@@ -1,3 +1,4 @@\n a\n b\n+new\n c\n"
    assert ide_module._first_hunk_line(diff) == 3
    assert ide_module._first_hunk_line("@@ -10,1 +10,0 @@\n-x\n") == 10
    assert ide_module._first_hunk_line("") == 0


def test_workspace_files_expose_source_image_hex_and_metadata_previews(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "notes.md", "# Plan\n\n- one\n", version="")
    service.write_file(workspace["id"], "flow.mmd", "flowchart LR\n  A[Start] --> B[Done]\n", version="")
    service.write_file(workspace["id"], "map.kml", "<kml><Placemark/></kml>\n", version="")
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    (service.workspace_path(workspace["id"]) / "dot.png").write_bytes(png)

    markdown = service.preview_file(workspace["id"], "notes.md")
    assert markdown["kind"] == "text" and markdown["render"] == "markdown"
    assert markdown["content"].startswith("# Plan") and markdown["version"]
    assert markdown["hex"].startswith("00000000") and markdown["hex_bytes"] > 0

    mermaid = service.preview_file(workspace["id"], "flow.mmd")
    assert mermaid["language"] == "Mermaid" and mermaid["render"] == "mermaid"
    assert ide_module._language(Path("map.kml")) == "KML"
    kml = service.preview_file(workspace["id"], "map.kml")
    assert kml["kind"] == "text" and "<kml>" in kml["content"]

    image = service.preview_file(workspace["id"], "dot.png")
    assert image["kind"] == "binary" and image["mime"] == "image/png"
    assert image["dimensions"] == {"width": 1, "height": 1}
    assert image["data_url"].startswith("data:image/png;base64,") and image["editable"] is False

    with pytest.raises(NotFoundError):
        service.preview_file(workspace["id"], "missing.png")

    service.gateway = ScriptedGateway([
        '{"tool": "file.inspect", "input": {"path": "dot.png"}}',
        '{"final": "Inspected the image."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Inspect the image", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    result = [event for event in final["events"] if event["type"] == "tool_result"][0]
    assert result["ok"] is True and result["output"]["mime"] == "image/png"
    assert result["output"]["dimensions"] == {"width": 1, "height": 1}
    assert result["output"]["hex"].startswith("00000000") and "data_url" not in result["output"]


def test_workspace_documents_preview_source_and_versioned_save(service):
    from mariana.studio import documents
    from tests.helpers import minimal_docx, minimal_pdf

    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / "letter.docx").write_bytes(minimal_docx("Hello world", "Title"))
    (root / "sample.pdf").write_bytes(minimal_pdf("Hello PDF"))

    assert ide_module._render_kind(Path("letter.docx"), "application/octet-stream") == "document"
    assert ide_module._language(Path("letter.docx")) == "DOCX"
    assert ide_module._mime(Path("sample.pdf")) == "application/pdf"

    preview = service.preview_file(workspace["id"], "letter.docx")
    assert preview["render"] == "document" and preview["kind"] == "binary"
    assert preview["document"]["format"] == "docx"
    assert preview["document"]["blocks"][1]["text"] == "Hello world"
    assert preview["version"] and preview["data_url"].startswith("data:application/vnd.openxmlformats")
    source = service.document_source(workspace["id"], "letter.docx")
    assert source["version"] == preview["version"] and source["data"].startswith(b"PK")

    edited = minimal_docx("Updated text", "Title")
    saved = service.save_document(workspace["id"], {
        "path": "letter.docx",
        "data_url": documents.encode_data_url(edited, documents.DOCUMENT_MIME["docx"]),
        "expected_version": preview["version"],
    })
    assert saved["written"] is True
    assert saved["document"]["blocks"][1]["text"] == "Updated text"
    assert saved["version"] != preview["version"]
    with pytest.raises(ConflictError):
        service.save_document(workspace["id"], {
            "path": "letter.docx",
            "data_url": documents.encode_data_url(edited, documents.DOCUMENT_MIME["docx"]),
            "expected_version": preview["version"],
        })
    with pytest.raises(BadRequestError, match="Only document files"):
        service.save_document(workspace["id"], {
            "path": "notes.txt",
            "data_url": documents.encode_data_url(b"plain", "text/plain"),
            "expected_version": "",
        })

    pdf = service.preview_file(workspace["id"], "sample.pdf")
    assert pdf["render"] == "document" and pdf["document"]["pages"] == 1
    assert "Hello PDF" in " ".join(block.get("text", "") for block in pdf["document"]["blocks"])


def test_workspace_and_user_skills_are_discovered_and_read(tmp_path):
    user_skills = tmp_path / "user-skills"
    (user_skills / "code-review").mkdir(parents=True)
    (user_skills / "code-review" / "SKILL.md").write_text(
        "---\nname: Code review\ndescription: Review a diff for regressions\n---\n# Review\nCheck tests.\n",
        encoding="utf-8",
    )
    service = IdeService(tmp_path / "studio", ScriptedGateway([]), skills_roots=[user_skills])
    try:
        workspace = make_workspace(service)
        skill_dir = service.workspace_path(workspace["id"]) / ".agents" / "skills" / "release"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: Release flow\ndescription: Ship the package safely\n---\nStep one.\n",
            encoding="utf-8",
        )
        skills = service.list_skills(workspace["id"])
        assert [item["id"] for item in skills] == ["release", "code-review"]
        assert skills[0]["scope"] == "workspace" and skills[1]["scope"] == "user"
        assert skills[1]["name"] == "Code review"

        content = service.read_skill(workspace["id"], "Code review")
        assert content["id"] == "code-review" and "Check tests." in content["content"]
        with pytest.raises(NotFoundError, match="Available skills"):
            service.read_skill(workspace["id"], "missing")
        tool_ids = {tool["id"] for tool in service._tools_for_mode("edit", workspace["id"])}
        assert {"skill.read", "file.inspect"} <= tool_ids
        prompt = service._system_prompt(
            workspace["id"], "edit", service._tools_for_mode("edit", workspace["id"]),
            service.workspace_path(workspace["id"]), None,
        )
        assert "available automatically" in prompt
        assert "skill.read" in prompt and "release" in prompt and "code-review" in prompt
    finally:
        service.close()


def test_every_skill_is_exposed_automatically_in_the_prompt(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"]) / ".agents" / "skills"
    for index in range(14):
        directory = root / f"skill-{index:02d}"
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: Skill {index}\ndescription: Handles task {index}\n---\nBody.\n",
            encoding="utf-8",
        )
    tools = service._tools_for_mode("edit", workspace["id"])
    prompt = service._system_prompt(
        workspace["id"], "edit", tools, service.workspace_path(workspace["id"]), None)
    assert "available automatically" in prompt
    assert "skill-13" in prompt and prompt.count("- skill-") == 14
    briefing = service._swarm_briefing(workspace["id"], [])
    assert "available automatically" in briefing and "skill-13" in briefing


def test_skill_tags_are_read_from_front_matter():
    assert ide_module._skill_tags(
        "---\nname: Ship\ntags: [Shipping, tests]\n---\nBody") == ["shipping", "tests"]
    assert ide_module._skill_tags(
        "---\nkeywords: review; quality\n---\nBody") == ["review", "quality"]
    assert ide_module._skill_tags("# No front matter\ntags: nope") == []


def test_a_large_skill_collection_is_a_searchable_graph(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"]) / ".agents" / "skills"
    for index in range(60):
        directory = root / f"skill-{index:02d}"
        directory.mkdir(parents=True)
        topic = "release automation" if index == 7 else "spreadsheet summary"
        (directory / "SKILL.md").write_text(
            f"---\nname: Skill {index}\ndescription: Handles {topic} workflow {index}\n"
            f"tags: group-{index % 5}\n---\nBODY-{index}: private instructions.\n",
            encoding="utf-8",
        )

    tools = service._tools_for_mode("edit", workspace["id"])
    assert {"skill.search", "skill.read"} <= {tool["id"] for tool in tools}
    prompt = service._system_prompt(
        workspace["id"], "edit", tools, service.workspace_path(workspace["id"]), None)
    assert "60 skills" in prompt and "skill.search" in prompt and "skill.read" in prompt
    assert "- group-0" in prompt
    assert "BODY-" not in prompt
    assert "All skills below are available automatically" not in prompt

    graph = service._skill_scan(workspace["id"])[1]
    results = graph.search("release automation", limit=5)
    assert results[0]["id"] == "skill-07"
    assert "reason" in results[0]


def test_a_run_searches_the_skill_graph_then_reads_one_skill(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"]) / ".agents" / "skills"
    for index in range(30):
        directory = root / f"skill-{index:02d}"
        directory.mkdir(parents=True)
        topic = "release automation" if index == 7 else "spreadsheet summary"
        (directory / "SKILL.md").write_text(
            f"---\nname: Skill {index}\ndescription: Handles {topic} workflow {index}\n"
            f"---\nBODY-{index:02d}: instructions for {topic}.\n",
            encoding="utf-8",
        )

    service.gateway = ScriptedGateway([
        json.dumps({"tool": "skill.search", "input": {"query": "release automation"}}),
        json.dumps({"tool": "skill.read", "input": {"name": "skill-07"}}),
        '{"final": "Used the release skill."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Ship a release", "mode": "edit",
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert [result["ok"] for result in results] == [True, True]
    assert results[0]["output"]["skills"][0]["id"] == "skill-07"
    assert "BODY-07" in results[1]["output"]["content"]
    assert "BODY-00" not in results[1]["output"]["content"]
    tools = next(event for event in final["events"] if event["type"] == "run_started")["tools"]
    assert "skill.search" in tools and "skill.read" in tools


def test_skill_metadata_is_cached_and_invalidated_by_an_edit(service):
    workspace = make_workspace(service)
    directory = (service.workspace_path(workspace["id"])
                 / ".agents" / "skills" / "release")
    directory.mkdir(parents=True)
    path = directory / "SKILL.md"
    path.write_text(
        "---\nname: Release flow\ndescription: Old description\n---\nBody.\n",
        encoding="utf-8",
    )
    records = service._skill_records(workspace["id"])
    assert records[0]["description"] == "Old description"
    assert service._skill_records(workspace["id"]) is records  # cached metadata

    path.write_text(
        "---\nname: Release flow\ndescription: New description with more text\n---\nBody.\n",
        encoding="utf-8",
    )
    updated = service._skill_records(workspace["id"])
    assert updated[0]["description"] == "New description with more text"


def test_reading_a_skill_through_a_run_returns_its_instructions(service, tmp_path):
    workspace = make_workspace(service)
    skill_dir = service.workspace_path(workspace["id"]) / ".agents" / "skills" / "diagnose"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("# Diagnose\nRun the smallest reproduction first.\n", encoding="utf-8")
    service.gateway = ScriptedGateway([
        '{"tool": "skill.read", "input": {"name": "diagnose"}}',
        '{"final": "Used the skill."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Use the diagnosis skill", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results[0]["ok"] is True and "smallest reproduction" in results[0]["output"]["content"]
    assert "skill.read" in next(event for event in final["events"] if event["type"] == "run_started")["tools"]


def test_a_long_skill_is_read_in_pages(service):
    workspace = make_workspace(service)
    skill_dir = service.workspace_path(workspace["id"]) / ".agents" / "skills" / "long-skill"
    skill_dir.mkdir(parents=True)
    body = "0123456789" * (ide_module.MAX_SKILL_CHARS // 10 + 100)
    source = f"---\nname: Long skill\ndescription: Exceeds one observation\n---\n{body}"
    (skill_dir / "SKILL.md").write_text(source, encoding="utf-8")

    first = service.read_skill(workspace["id"], "long-skill")
    assert first["truncated"] is True and first["next_start"] == first["end"]
    assert first["content"] == source[:ide_module.MAX_SKILL_CHARS]
    assert "start=" in first["hint"]

    second = service.read_skill(workspace["id"], "long-skill",
                                start=first["next_start"])
    assert second["start"] == first["end"] and second["truncated"] is False
    assert second["end"] == len(source)
    assert first["content"] + second["content"] == source

    service.gateway = ScriptedGateway([
        json.dumps({"tool": "skill.read", "input": {
            "name": "long-skill", "start": first["next_start"],
        }}),
        '{"final": "Read both pages."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read the long skill",
                                                  "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    result = [event for event in final["events"] if event["type"] == "tool_result"][0]
    assert result["ok"] is True
    assert result["output"]["start"] == first["next_start"]
    assert result["output"]["content"] == second["content"]


def test_skill_companion_read_falls_back_for_invalid_max_chars(service):
    workspace = make_workspace(service)
    created = service.create_skill(workspace["id"], {
        "name": "Guide skill", "description": "Has a reference",
        "instructions": "Follow the guide.",
    })
    references = (service.workspace_path(workspace["id"]) / ".agents" / "skills"
                  / created["id"] / "references")
    references.mkdir(parents=True)
    (references / "guide.md").write_text("Step one.\n", encoding="utf-8")

    for value in (float("inf"), {"bad": 1}, "not-a-number"):
        page = service.read_skill(
            workspace["id"], created["id"], file="references/guide.md",
            max_chars=value)
        assert "Step one." in page["content"]


def test_a_large_skill_is_listed_created_edited_and_paged(service):
    workspace = make_workspace(service)
    body = "\n".join(f"Step {index}: keep this line." for index in range(2500))
    assert len(body.encode("utf-8")) > ide_module.MAX_SKILL_PAGE_CHARS
    created = service.create_skill(workspace["id"], {
        "name": "Large skill", "description": "A skill over the old byte cap",
        "instructions": body,
    })
    assert created["id"] == "large-skill"
    assert any(item["id"] == "large-skill" for item in service.list_skills(workspace["id"]))
    fetched = service.read_skill(workspace["id"], "large-skill", include_instructions=True)
    assert fetched["instructions"] == body
    first = service.read_skill(workspace["id"], "large-skill")
    assert first["truncated"] is True and first["total_chars"] > len(body)
    last = service.read_skill(workspace["id"], "large-skill",
                              start=first["total_chars"] - 500, max_chars=1000)
    assert last["truncated"] is False and last["end"] == last["total_chars"]
    updated = body + "\nFinal added step."
    service.update_skill(workspace["id"], "large-skill", {
        "name": fetched["name"], "description": fetched["description"],
        "instructions": updated,
    })
    assert service.read_skill(
        workspace["id"], "large-skill", include_instructions=True)["instructions"] == updated


def test_successful_edits_report_diagnostics_without_a_separate_tool_call(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "main.py", "content": "def broken(:\\n"}}',
        '{"final": "Wrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write a broken file", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    result = [event for event in final["events"] if event["type"] == "tool_result"][0]
    assert result["output"]["diagnostics"]["ok"] is False
    assert result["output"]["diagnostics"]["issues"][0]["path"] == "main.py"


def test_diagnostics_do_not_verify_a_php_file(service):
    """A language the checker cannot parse must never look like a clean pass."""
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "page.php", "<?php echo 1;\n", version="")
    report = service.diagnostics(workspace["id"], "page.php")
    assert report["ok"] is False
    assert report["files_checked"] == 0
    assert report["files_unsupported"] == 1
    assert report["files_skipped"] == 1
    assert ".php" in report["note"] and "php -l" in report["note"]


def test_unsupported_edits_do_not_claim_a_successful_diagnostic(service):
    workspace = make_workspace(service)
    content = "{\n  // comment\n  \"a\": 1\n}\n"
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "file.write", "input": {"path": "theme.jsonc", "content": content}}),
        '{"tool": "code.diagnostics", "input": {"path": "theme.jsonc"}}',
        '{"final": "Wrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write config", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert "diagnostics" not in results[0]["output"]
    diagnostic = results[1]["output"]
    assert diagnostic["ok"] is False and diagnostic["files_checked"] == 0
    assert ".jsonc" in diagnostic["note"]


def test_large_python_edit_uses_incremental_syntax_without_full_pyflakes(service, monkeypatch):
    workspace = make_workspace(service)
    workspace_id = workspace["id"]
    root = service.workspace_path(workspace_id)
    chunks = ['"""Large module."""\n', "import os\n\n"]
    for index in range(1000):
        chunks.append(
            f"def function_{index:06d}(value):\n"
            f"    total = value + {index}\n"
            f"    return total\n"
        )
    source = "\n".join(chunks) + "\n"
    assert len(source.encode("utf-8")) > ide_module.AUTO_DIAGNOSTIC_DEEP_BYTES
    target = root / "large.py"
    target.write_text(source, encoding="utf-8")
    tools = {tool["id"]: tool for tool in service._tools_for_mode("edit", workspace_id)}
    session = service._new_session(workspace_id, "Large edit", "edit", "fake-coder")
    run = IdeRun("ide-run-large", session["id"], workspace_id, "go")
    original_diagnostics = service.diagnostics
    full_calls = []

    def forbidden(*args, **kwargs):
        full_calls.append(args)
        raise AssertionError("the full pyflakes pass should be deferred for a large edit")

    monkeypatch.setattr(service, "diagnostics", forbidden)
    observation, ok, _change, _arguments = service._execute_defined_tool(
        run, workspace_id, session, tools["file.edit"], "file.edit",
        {"path": "large.py", "old": "    total = value + 123\n",
         "new": "    total = value * 2 + 123\n"})
    assert ok is True, observation
    diagnostics = observation["diagnostics"]
    assert diagnostics["ok"] is True and diagnostics["files_checked"] == 1
    assert diagnostics["deep"] is False and full_calls == []

    # The explicit diagnostics path still reports pyflakes rules (the unused
    # import) for the same large file.
    report = original_diagnostics(workspace_id, "large.py")
    assert report["ok"] is False
    assert any(issue["rule"] == "pyflakes" and "os" in issue["message"]
               for issue in report["issues"])

    observation, ok, _change, _arguments = service._execute_defined_tool(
        run, workspace_id, session, tools["file.edit"], "file.edit",
        {"path": "large.py", "old": "    total = value * 2 + 123\n",
         "new": "    total = value * 2 + (\n"})
    assert ok is True, observation
    diagnostics = observation["diagnostics"]
    expected_line = target.read_text(encoding="utf-8").splitlines().index(
        "    total = value * 2 + (") + 1
    assert diagnostics["ok"] is False and diagnostics["deep"] is False
    assert diagnostics["issues"][0]["rule"] == "syntax"
    assert diagnostics["issues"][0]["line"] == expected_line


def test_repeated_edits_use_the_cached_preimage_snapshot(service, monkeypatch):
    workspace = make_workspace(service)
    workspace_id = workspace["id"]
    tools = {tool["id"]: tool for tool in service._tools_for_mode("edit", workspace_id)}
    session = service._new_session(workspace_id, "Snapshot cache", "edit", "fake-coder")
    run = IdeRun("ide-run-snapshot", session["id"], workspace_id, "go")
    observation, ok, _change, _arguments = service._execute_defined_tool(
        run, workspace_id, session, tools["file.edit"], "file.edit",
        {"path": "main.py", "old": 'greet("world")', "new": 'greet("Mariana")'})
    assert ok is True, observation
    service._save_session(session)

    with monkeypatch.context() as context:
        def fail(_snapshot):
            raise AssertionError("the decoded pre-image should come from the cache")

        context.setattr(ide_module, "_read_snapshot", fail)
        observation, ok, _change, _arguments = service._execute_defined_tool(
            run, workspace_id, session, tools["file.edit"], "file.edit",
            {"path": "main.py", "old": 'greet("Mariana")', "new": 'greet("Zed")'})
    assert ok is True, observation
    service._save_session(session)
    reverted = service.revert_change(session["id"], "main.py")
    assert reverted["reverted"] is True
    assert 'greet("world")' in service.read_file(workspace_id, "main.py")["content"]


def test_agent_edit_patches_stats_and_index_without_a_rescan(service, monkeypatch):
    workspace = make_workspace(service)
    workspace_id = workspace["id"]
    root = service.workspace_path(workspace_id)
    (root / "notes.txt").write_text("one\n", encoding="utf-8")
    service._drop_workspace_caches(workspace_id)
    before_stats = service._stats(workspace_id)
    before_bytes = before_stats["bytes"]
    before_files = service.find_files(workspace_id, "notes", 10)
    assert before_files["files"][0]["bytes"] == len("one\n")

    scans: list[str] = []
    real_scandir = os.scandir

    def counting(path):
        scans.append(str(path))
        return real_scandir(path)

    monkeypatch.setattr(ide_module.os, "scandir", counting)
    tools = {tool["id"]: tool for tool in service._tools_for_mode("edit", workspace_id)}
    session = service._new_session(workspace_id, "Cache patch", "edit", "fake-coder")
    run = IdeRun("ide-run-cache-patch", session["id"], workspace_id, "go")
    observation, ok, _change, _arguments = service._execute_defined_tool(
        run, workspace_id, session, tools["file.edit"], "file.edit",
        {"path": "notes.txt", "old": "one", "new": "one two three"})
    assert ok is True, observation
    assert not any(scan == str(root) or scan.startswith(str(root) + os.sep)
                   for scan in scans)

    after_stats = service._stats(workspace_id)
    assert after_stats["bytes"] == before_bytes + len(" two three")
    after_files = service.find_files(workspace_id, "notes", 10)
    assert after_files["files"][0]["bytes"] == len("one two three\n")
    # Copy-on-write keeps the snapshot a concurrent reader already holds.
    assert before_stats["bytes"] == before_bytes
    assert before_files["files"][0]["bytes"] == len("one\n")


def test_agent_create_still_drops_and_rebuilds_the_tree_caches(service):
    workspace = make_workspace(service)
    workspace_id = workspace["id"]
    before = service._stats(workspace_id)
    service.find_files(workspace_id, "", 10)
    tools = {tool["id"]: tool for tool in service._tools_for_mode("edit", workspace_id)}
    session = service._new_session(workspace_id, "Cache create", "edit", "fake-coder")
    run = IdeRun("ide-run-cache-create", session["id"], workspace_id, "go")
    observation, ok, _change, _arguments = service._execute_defined_tool(
        run, workspace_id, session, tools["file.write"], "file.write",
        {"path": "new_note.txt", "content": "fresh\n"})
    assert ok is True, observation
    assert service._stats(workspace_id)["files"] == before["files"] + 1
    found = service.find_files(workspace_id, "new_note", 10)["files"]
    assert [item["path"] for item in found] == ["new_note.txt"]


def test_large_write_keeps_its_path_in_the_tool_call_transcript(service):
    workspace = make_workspace(service)
    content = "x = 1\n" * 2_000
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "file.write", "input": {"path": "big.py", "content": content}}),
        '{"final": "Wrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write the file", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    call = next(event for event in final["events"] if event["type"] == "tool_call")
    assert call["input"]["path"] == "big.py"
    assert call["input"]["truncated"] is True
    assert "content" in call["input"]["truncated_fields"]
    assert len(call["input"]["content"]) < len(content)
    step = next(item for item in service.get_session(started["session"]["id"])["transcript"]
                if item.get("role") == "tool")
    assert step["input"]["path"] == "big.py"


def test_the_ide_prompt_marks_required_keys_and_forbids_extra_wrappers(service):
    workspace = make_workspace(service)
    tools = service._tools_for_mode("ask", workspace["id"])
    sections = service._system_sections(
        workspace["id"], "ask", tools, service.workspace_path(workspace["id"]),
        None, {}, {})
    prompt = "\n".join(section["text"] for section in sections)
    assert "path (required)" in prompt
    assert "wrap them in another input or arguments object" in prompt
    assert "Required input keys are marked (required)" in prompt


def test_a_nested_input_wrapper_tool_call_runs_without_a_repair(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "file.read",
                    "input": {"input": {"path": "main.py"}}}),
        '{"final": "Read the GUI."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read it", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    calls = [event for event in final["events"] if event["type"] == "tool_call"]
    assert calls and calls[0]["input"]["path"] == "main.py"
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is True
    assert not any("missing required input" in event.get("message", "")
                   for event in final["events"] if event["type"] == "log")


def test_coding_prompt_requires_a_real_check_for_unsupported_languages(service):
    workspace = make_workspace(service)
    gateway = ScriptedGateway(['{"final": "done"}'])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {"message": "Check the project", "mode": "edit"})
    run_until_finished(service, started["run"]["id"])
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "files_checked 0 is not a pass" in prompt
    assert "php -l" in prompt


def test_deepseek_dsml_tool_calls_run_in_the_ide(service):
    workspace = make_workspace(service)
    gateway = ScriptedGateway([
        '<｜｜DSML｜｜ calls>\n'
        '<｜｜DSML｜｜ invoke name="calls">\n'
        '<｜｜DSML｜｜ parameter name="input" string="false">{"path": "main.py"}</｜｜DSML｜｜ parameter>\n'
        '<｜｜DSML｜｜ parameter name="tool" string="true">file.read</｜｜DSML｜｜ parameter>\n'
        '</｜｜DSML｜｜ invoke>\n'
        '</｜｜DSML｜｜ calls>',
        '{"final": "main.py defines greet."}',
    ])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {"message": "Explain the project", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    calls = [event for event in final["events"] if event["type"] == "tool_call"]
    assert calls and calls[0]["tool"] == "file.read" and calls[0]["input"]["path"] == "main.py"
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is True
    assert "def greet" in json.dumps(results[0]["output"])
    assert final["output"] == "main.py defines greet."
    assert any(tool["id"] == "file.read" for tool in gateway.calls[0]["tools"])


def test_deepseek_protocol_envelopes_used_as_tools_run_in_the_ide(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "calls", "input": [
            {"tool": "file.read", "input": {"path": "main.py"}},
            {"tool": "file.search", "input": {"query": "def greet"}},
        ]}),
        json.dumps({"tool": "plan", "input": {"steps": [
            {"text": "Report the finding", "status": "active"},
        ]}}),
        '{"final": "main.py defines greet."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Explain the project", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    calls = [event for event in final["events"] if event["type"] == "tool_call"]
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert [call["tool"] for call in calls] == ["file.read", "file.search"]
    assert results and all(result["ok"] for result in results)
    plans = [event for event in final["events"] if event["type"] == "plan"]
    assert plans and plans[-1]["plan"][0]["text"] == "Report the finding"
    assert final["output"] == "main.py defines greet."


def test_tool_calls_accept_model_argument_and_name_spellings(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file_read", "input": {"file_path": "main.py", "startLine": "1", "to": 2}}',
        '{"final": "Read the first two lines."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read main.py", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    call = next(event for event in final["events"] if event["type"] == "tool_call")
    assert call["tool"] == "file.read"
    assert call["input"] == {"path": "main.py", "start_line": 1, "end_line": 2}
    result = next(event for event in final["events"] if event["type"] == "tool_result")
    assert result["ok"] is True
    assert result["output"]["start_line"] == 1 and result["output"]["end_line"] == 2


def test_an_incomplete_tool_call_is_repaired_before_it_runs(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.search", "input": {}}',
        '{"tool": "file.search", "input": {"q": "def greet"}}',
        '{"final": "Found the definition."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Find greet", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    calls = [event for event in final["events"] if event["type"] == "tool_call"]
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert len(calls) == 1 and calls[0]["tool"] == "file.search"
    assert calls[0]["input"]["query"] == "def greet"
    assert len(results) == 1 and results[0]["ok"] is True
    assert any("missing required input" in event.get("message", "")
               for event in final["events"] if event["type"] == "log")


def test_a_stubborn_incomplete_tool_call_is_repaired_only_twice(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.search", "input": {}}',
        '{"tool": "file.search", "input": {}}',
        '{"tool": "file.search", "input": {}}',
        '{"tool": "file.search", "input": {}}',
        '{"final": "Could not repair the call."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Find greet", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    repairs = [event for event in final["events"]
               if event["type"] == "log"
               and "missing required input" in event.get("message", "")]
    assert len(repairs) == MAX_FORMAT_REPAIRS
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is False
    assert "query" in results[0]["output"]["error"]


def test_a_run_publishes_live_context_usage(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "Done."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read main.py", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    budgets = [event for event in final["events"] if event["type"] == "budget"]
    assert budgets and budgets[-1]["used_tokens"] > 0
    assert budgets[-1]["context_window"] > 0
    assert 0 <= budgets[-1]["percent"] <= 1000


def test_workspace_files_are_sandboxed_and_versioned(service):
    workspace = make_workspace(service)
    tree = service.tree(workspace["id"])
    assert tree["workspace"]["name"] == "demo" and tree["files"] >= 3
    assert "main.py" in {node["path"] for node in tree["children"] if node["type"] == "file"}

    data = service.read_file(workspace["id"], "main.py")
    assert data["language"] == "Python" and data["version"]

    with pytest.raises(ConflictError, match="changed on disk"):
        service.write_file(workspace["id"], "main.py", "changed\n", version="stale")
    saved = service.write_file(workspace["id"], "main.py", "changed\n", version=data["version"])
    assert saved["version"] != data["version"]
    assert service.read_file(workspace["id"], "main.py")["content"] == "changed\n"

    with pytest.raises(BadRequestError, match="inside this IDE workspace"):
        service.read_file(workspace["id"], "../outside.txt")
    with pytest.raises(BadRequestError, match="manifest"):
        service.read_file(workspace["id"], ".mariana-ide.json")
    with pytest.raises(NotFoundError):
        service.read_file(workspace["id"], "missing.py")

    service.delete_file(workspace["id"], "main.py")
    with pytest.raises(NotFoundError):
        service.read_file(workspace["id"], "main.py")


def test_saving_a_file_keeps_its_permissions(service):
    workspace = make_workspace(service)
    path = service.workspace_path(workspace["id"]) / "run.sh"
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)

    current = service.read_file(workspace["id"], "run.sh")
    service.write_file(workspace["id"], "run.sh", "#!/bin/sh\necho hi\n", version=current["version"])
    assert path.stat().st_mode & 0o777 == 0o755


def test_files_keep_their_line_endings(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "crlf.txt", "one\r\ntwo\r\n", version="")
    assert service.read_file(workspace["id"], "crlf.txt")["content"] == "one\r\ntwo\r\n"


def test_a_tree_deeper_than_the_limit_is_marked_truncated(service):
    workspace = make_workspace(service)
    nested = "/".join("abcdefghi") + "/deep.txt"
    service.write_file(workspace["id"], nested, "deep\n", version="")

    assert service.tree(workspace["id"])["truncated"] is True


def test_lazy_tree_range_reads_and_name_lookup(service):
    workspace = make_workspace(service)
    service.create_folder(workspace["id"], "src/components")
    service.write_file(workspace["id"], "src/components/button.py", "a\nb\nc\nd\n", version="")

    root = service.tree(workspace["id"], depth=1)
    src = next(node for node in root["children"] if node["path"] == "src")
    assert src["loaded"] is False and src["has_children"] is True
    assert src["children"] == []

    level = service.tree(workspace["id"], "src/components", depth=1)
    assert [node["path"] for node in level["children"]] == ["src/components/button.py"]

    partial = service.read_file(workspace["id"], "src/components/button.py", start=1, limit=2)
    assert partial["content"] == "b\nc"
    assert partial["total_lines"] == 5 and partial["truncated"] is True
    assert partial["start_line"] == 2 and partial["end_line"] == 3

    found = service.find_files(workspace["id"], "button", 50)
    assert [item["path"] for item in found["files"]] == ["src/components/button.py"]
    assert "src" in {item["path"] for item in service.find_files(workspace["id"], "", 50)["folders"]}
    assert "src" in {item["path"] for item in service.find_files(workspace["id"], "src", 50)["folders"]}


def test_lazy_tree_visibility_probe_skips_ignored_and_excluded_entries(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / "only_ignored").mkdir()
    (root / "only_ignored" / ".draft.tmp").write_text("draft\n", encoding="utf-8")
    (root / "only_ignored" / "node_modules").mkdir()
    (root / "only_ignored" / "node_modules" / "package.js").write_text(
        "export {};\n", encoding="utf-8")
    (root / "hidden").mkdir()
    (root / "hidden" / "secret.py").write_text("x = 1\n", encoding="utf-8")
    (root / "visible").mkdir()
    (root / "visible" / "app.py").write_text("x = 1\n", encoding="utf-8")
    service.update_settings(workspace["id"], {"excluded": ["hidden"]})

    tree = service.tree(workspace["id"], depth=1)
    nodes = {node["path"]: node for node in tree["children"]}
    assert nodes["only_ignored"]["has_children"] is False
    assert nodes["only_ignored"]["loaded"] is True
    assert "hidden" not in nodes
    assert nodes["visible"]["has_children"] is True
    assert nodes["visible"]["loaded"] is False


def test_file_index_expires_so_external_changes_appear(service, monkeypatch):
    workspace = make_workspace(service)
    monkeypatch.setattr(ide_module, "INDEX_CACHE_SECONDS", 0.0)
    monkeypatch.setattr(ide_module, "STATS_CACHE_SECONDS", 0.0)
    service.find_files(workspace["id"], "", 50)
    service.tree(workspace["id"])

    (service.workspace_path(workspace["id"]) / "external.py").write_text(
        "print('external')\n", encoding="utf-8")

    assert "external.py" in {
        item["path"] for item in service.find_files(workspace["id"], "external", 50)["files"]
    }
    assert "external.py" in {
        node["path"] for node in service.tree(workspace["id"])["children"]
    }


def test_workspace_watch_reports_external_edits_and_creates(tmp_path):
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], watch_interval=0.05)
    try:
        workspace = make_workspace(service, "watched")
        root = service.workspace_path(workspace["id"])
        ready = wait_for(
            lambda: (lambda data: data if data["ready"] else None)(
                service.read_workspace_changes(workspace["id"], 0)), timeout=5)
        assert ready["revision"] >= 1
        assert service.read_workspace_changes(workspace["id"], 0)["reset"] is True

        (root / "main.py").write_text("print('outside')\n", encoding="utf-8")
        (root / "created.txt").write_text("new\n", encoding="utf-8")
        changed = wait_for(
            lambda: (lambda data: data if {"main.py", "created.txt"} <= {
                item["path"] for item in data["changes"]} else None)(
                service.read_workspace_changes(workspace["id"], ready["revision"])), timeout=5)
        kinds = {item["path"]: item["kind"] for item in changed["changes"]}
        assert kinds["main.py"] == "changed"
        assert kinds["created.txt"] == "created"

        (root / "empty").mkdir()
        folder = wait_for(
            lambda: (lambda data: data if any(
                item["path"] == "empty" and item["kind"] == "created"
                for item in data["changes"]) else None)(
                service.read_workspace_changes(workspace["id"], changed["revision"])), timeout=5)
        assert folder["revision"] > changed["revision"]

        (root / "created.txt").unlink()
        (root / "empty").rmdir()
        deleted = wait_for(
            lambda: (lambda data: data if {
                item["path"] for item in data["changes"]
                if item["kind"] == "deleted"} >= {"created.txt", "empty"} else None)(
                service.read_workspace_changes(workspace["id"], folder["revision"])), timeout=5)
        assert deleted["revision"] > folder["revision"]
    finally:
        service.close()


def test_context_rules_hide_paths_from_the_map_tree_and_search(service):
    workspace = make_workspace(service)
    service.create_folder(workspace["id"], "vendor")
    service.write_file(workspace["id"], "vendor/generated.py", "greet = 'hidden'\n", version="")

    settings = service.update_settings(workspace["id"], {"excluded": ["vendor"]})
    assert settings["excluded"] == ["vendor"]
    assert service.settings(workspace["id"])["excluded"] == ["vendor"]

    tree = service.tree(workspace["id"])
    assert "vendor" not in {node["path"] for node in tree["children"]}
    found = service.search(workspace["id"], {"query": "hidden"})
    assert found["matches"] == []
    assert "vendor" not in {item["path"] for item in service.find_files(workspace["id"], "", 50)["folders"]}

    # file.list returns the same directory twice (entries and the files subset),
    # and both must drop a hidden path so the model never sees it.
    listed = {
        "entries": [{"name": "main.py", "path": "main.py", "type": "file"},
                    {"name": "secret.py", "path": "vendor/secret.py", "type": "file"},
                    {"name": "win.py", "path": "vendor\\win.py", "type": "file"}],
        "files": [{"name": "main.py", "path": "main.py"},
                  {"name": "secret.py", "path": "vendor/secret.py"}],
    }
    filtered = service._filter_observation("file.list", listed, ["vendor"])
    assert [item["path"] for item in filtered["entries"]] == ["main.py"]
    assert [item["path"] for item in filtered["files"]] == ["main.py"]
    assert "2 entries hidden" in filtered["context_note"]

    service.update_settings(workspace["id"], {"context": {"include": ["main.py"], "exclude": []}})
    preview = service.context_preview(workspace["id"], {})
    assert preview["selected"] == 1 and preview["files"][0]["path"] == "main.py"
    assert preview["tokens"] > 0
    assert service.settings(workspace["id"])["context"]["include"] == ["main.py"]

    with pytest.raises(BadRequestError):
        service.update_settings(workspace["id"], {"excluded": ["../outside"]})


def test_folder_operations_and_renames_stay_inside_the_workspace(service):
    workspace = make_workspace(service)
    created = service.create_folder(workspace["id"], "pkg/nested")
    assert created["path"] == "pkg/nested" and created["created"]

    service.write_file(workspace["id"], "pkg/nested/old.py", "value = 1\n", version="")
    moved = service.move_entry(workspace["id"], "pkg/nested/old.py", "pkg/nested/new.py")
    assert moved["to"] == "pkg/nested/new.py"
    assert service.read_file(workspace["id"], "pkg/nested/new.py")["content"] == "value = 1\n"

    with pytest.raises(ConflictError):
        service.move_entry(workspace["id"], "pkg/nested/new.py", "pkg/nested/new.py")
    with pytest.raises(BadRequestError):
        service.move_entry(workspace["id"], "pkg", "pkg/nested/pkg")
    with pytest.raises(BadRequestError):
        service.create_folder(workspace["id"], "../escape")

    deleted = service.delete_folder(workspace["id"], "pkg")
    assert deleted["deleted"]
    assert "pkg" not in {node["path"] for node in service.tree(workspace["id"])["children"]}


def test_sessions_can_be_renamed_pinned_and_duplicated(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "First task", "edit", "fake-coder")
    session["transcript"].append({"role": "user", "text": "First task"})
    service._save_session(session)

    renamed = service.rename_session(session["id"], {"title": "Release notes", "pinned": True})
    assert renamed["title"] == "Release notes" and renamed["pinned"] is True
    assert service.list_sessions(workspace["id"])[0]["pinned"] is True
    service.rename_session(session["id"], {"context": {"include": ["main.py"], "exclude": []}})
    assert service.get_session(session["id"])["context"]["include"] == ["main.py"]

    copy_summary = service.duplicate_session(session["id"])
    assert copy_summary["id"] != session["id"] and copy_summary["title"].endswith("(copy)")
    copy_document = service.get_session(copy_summary["id"], include_messages=True)
    assert copy_document["transcript"] == session["transcript"]
    assert copy_document["changes"] == {}

    with pytest.raises(BadRequestError):
        service.rename_session(session["id"], {"title": "   "})


def test_the_session_list_cache_refreshes_after_a_save(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "First task", "edit", "fake-coder")
    assert service.list_sessions(workspace["id"])[0]["title"] == "First task"
    # The cached file is re-read only after it actually changes.
    assert service.list_sessions(workspace["id"])[0]["title"] == "First task"

    session["title"] = "Changed task"
    service._save_session(session)
    assert service.list_sessions(workspace["id"])[0]["title"] == "Changed task"


def test_a_busy_workspace_does_not_hide_another_projects_sessions(service):
    kept = make_workspace(service, "kept")
    other = make_workspace(service, "other")
    target = service._new_session(kept["id"], "Older conversation", "edit", "fake-coder")
    os.utime(service._session_path(target["id"]), (1_000_000, 1_000_000))
    for index in range(205):
        session = service._new_session(other["id"], f"Noise {index}", "edit", "fake-coder")
        stamp = 2_000_000 + index
        os.utime(service._session_path(session["id"]), (stamp, stamp))

    # The older conversation is still listed even though every session in the
    # recent global window belongs to the other, busier project.
    assert [item["id"] for item in service.list_sessions(kept["id"])] == [target["id"]]


def test_pinned_context_and_hidden_paths_reach_the_prompt(service):
    workspace = make_workspace(service)
    service.create_folder(workspace["id"], "vendor")
    service.write_file(workspace["id"], "vendor/secret.py", "VENDOR_SECRET = 'hidden'\n", version="")
    service.update_settings(workspace["id"], {"excluded": ["vendor"]})

    gateway = ScriptedGateway(['{"final": "done"}'])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Use the pinned file", "mode": "ask",
        "context": {"include": ["main.py"], "exclude": ["vendor"]},
    })
    run_until_finished(service, started["run"]["id"])
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "Pinned context: main.py" in prompt
    assert "def greet" in prompt
    assert "vendor/secret.py" not in prompt
    assert "VENDOR_SECRET" not in prompt
    assert "excluded this context" in prompt

    session = service.get_session(started["session"]["id"])
    assert session["context"]["include"] == ["main.py"]


def test_pinning_one_file_does_not_shrink_the_project_map(service):
    workspace = make_workspace(service)
    gateway = ScriptedGateway(['{"final": "done"}'])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Explain the pinned file", "mode": "ask",
        "context": {"include": ["main.py"], "exclude": []},
    })
    run_until_finished(service, started["run"]["id"])
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "Pinned context: main.py" in prompt
    # Pinned files add their contents; they must not filter the project map.
    assert "test_main.py" in prompt
    assert "README.md" in prompt


def test_different_workspaces_can_run_coding_agents_at_the_same_time(service):
    first = make_workspace(service, "first")
    second = make_workspace(service, "second")
    gateway = BlockingGateway()
    service.gateway = gateway
    started_first = service.start_run(first["id"], {"message": "One", "mode": "ask"})
    started_second = service.start_run(second["id"], {"message": "Two", "mode": "ask"})
    assert started_first["run"]["id"] != started_second["run"]["id"]
    gateway.release.set()
    assert run_until_finished(service, started_first["run"]["id"])["status"] == "completed"
    assert run_until_finished(service, started_second["run"]["id"])["status"] == "completed"


def test_search_diagnostics_and_import(service, tmp_path):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "bad.py", "def broken(:\n    pass\n", force=True)
    found = service.search(workspace["id"], {"query": "greet", "regex": False})
    assert any(match["path"] == "main.py" for match in found["matches"])
    report = service.diagnostics(workspace["id"])
    assert report["ok"] is False
    assert any(issue["path"] == "bad.py" and issue["rule"] == "syntax"
               for issue in report["issues"])

    source = tmp_path / "project"
    (source / "pkg").mkdir(parents=True)
    (source / "pkg" / "app.py").write_text("print('hello')\n", encoding="utf-8")
    (source / "node_modules").mkdir()
    (source / "node_modules" / "huge.js").write_text("ignored\n", encoding="utf-8")
    imported = service.create_workspace("Imported", source=str(source))
    tree = service.tree(imported["id"])
    paths = {node["path"] for node in tree["children"]}
    assert "pkg" in paths and "node_modules" not in paths


def test_edit_tools_preview_the_pending_diff_before_the_write(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "file.edit", "input": {
            "path": "main.py", "old": 'return f"Hello, {name}!"',
            "new": 'return f"Howdy, {name}!"'}}),
        json.dumps({"tool": "file.write", "input": {
            "path": "notes.txt", "content": "one\ntwo\n"}}),
        '{"final": "Done."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Edit and write", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    events = final["events"]
    for path in ("main.py", "notes.txt"):
        preview_at = next(index for index, event in enumerate(events)
                          if event["type"] == "tool_preview" and event.get("path") == path)
        changed_at = next(index for index, event in enumerate(events)
                          if event["type"] == "file_changed" and event.get("path") == path)
        assert preview_at < changed_at
    edit_preview = next(event for event in events
                        if event["type"] == "tool_preview" and event.get("path") == "main.py")
    assert edit_preview["preview"] is True
    assert edit_preview["added"] >= 1 and edit_preview["removed"] >= 1
    assert "-    return f\"Hello, {name}!\"" in edit_preview["diff"]
    assert "+    return f\"Howdy, {name}!\"" in edit_preview["diff"]
    write_preview = next(event for event in events
                         if event["type"] == "tool_preview" and event.get("path") == "notes.txt")
    assert write_preview["existed"] is False
    assert "+one" in write_preview["diff"]
    results = [event for event in events if event["type"] == "tool_result"]
    assert all(event.get("stopped") is False for event in results)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell quoting")
def test_stopping_one_tool_command_keeps_partial_output_and_finishes_the_run(
        service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "shell.exec", "input": {
            "command": "printf 'partial-before-stop\\n'; sleep 5", "timeout": 20}}),
        '{"final": "Stopped the command."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Run a long command", "mode": "auto",
    })
    run_id = started["run"]["id"]

    def ready():
        snapshot = service.get_run(run_id)
        calls = [event for event in snapshot["events"] if event["type"] == "tool_call"]
        shown = [event for event in snapshot["events"]
                 if event["type"] == "tool_output"
                 and "partial-before-stop" in str(event.get("text") or "")]
        return (snapshot, calls[-1]["call"]) if calls and shown else None

    _, call_id = wait_for(ready, timeout=10)
    stopped = service.stop_tool(run_id, call_id)
    assert stopped["stopped"] is True and stopped["call"] == call_id
    with pytest.raises(NotFoundError, match="no longer running"):
        service.stop_tool(run_id, "99-99")
    final = run_until_finished(service, run_id)
    assert final["status"] == "completed", final.get("error")
    assert [event["type"] for event in final["events"] if event["type"] == "tool_stop"]
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["stopped"] is True and results[0]["ok"] is False
    assert "partial-before-stop" in (results[0]["output"].get("stdout") or "")
    assert results[0]["output"].get("stopped") is True
    session = service.get_session(started["session"]["id"])
    steps = [entry for entry in session["transcript"] if entry.get("role") == "tool"]
    assert steps and steps[-1].get("stopped") is True


def test_coding_run_streams_tools_plan_edits_and_reverts(service):
    workspace = make_workspace(service)
    original = service.read_file(workspace["id"], "main.py")["content"]
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"plan": [{"text": "Update the greeting", "status": "active"}]}',
        '{"tool": "file.edit", "input": {"path": "main.py", '
        '"old": "return f\\"Hello, {name}!\\"", "new": "return f\\"Hi, {name}!\\""}}',
        '{"final": "Changed the greeting and verified nothing else."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Say hi instead", "mode": "edit"})
    run_id = started["run"]["id"]
    final = run_until_finished(service, run_id)
    assert final["status"] == "completed", final.get("error")
    assert "Changed the greeting" in final["output"]
    kinds = [event["type"] for event in final["events"]]
    assert {"run_started", "assistant_delta", "tool_call", "tool_result", "plan",
            "file_changed", "run_completed"} <= set(kinds)
    changed = [event for event in final["events"] if event["type"] == "file_changed"]
    assert changed and all(event["existed"] is True for event in changed)
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and all("elapsed" in event and float(event["elapsed"]) >= 0
                            for event in results)
    assert "Hi, {name}" in service.read_file(workspace["id"], "main.py")["content"]

    session = service.get_session(started["session"]["id"])
    assert any(entry["role"] == "tool" and entry["tool"] == "file.edit"
               for entry in session["transcript"])
    tool_steps = [entry for entry in session["transcript"] if entry.get("role") == "tool"]
    assert tool_steps and all("elapsed" in entry for entry in tool_steps)
    change = session["changes"]["main.py"]
    assert change["edits"] == 1 and change["added"] >= 1 and change["removed"] >= 1
    assert change["existed"] is True
    assert session["plan"][0]["text"] == "Update the greeting"

    result = service.revert_session(session["id"])
    assert result["restored"] == 1
    assert service.read_file(workspace["id"], "main.py")["content"] == original


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell quoting")
def test_real_world_agentic_coding_run_in_a_sample_repository(service, monkeypatch):
    """A realistic multi-step repair: failing test, edit, regression test, diagnostics, review."""
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service, "calculator")
    root = service.workspace_path(workspace["id"])
    original = "def add(a, b):\n    return a - b\n"
    (root / "calculator.py").write_text(original, encoding="utf-8")
    (root / "test_calculator.py").write_text(
        "from calculator import add\n\n"
        "assert add(2, 3) == 5, add(2, 3)\n"
        "print('calculator ok')\n",
        encoding="utf-8",
    )
    python = shlex.quote(sys.executable)
    run_test = f"{python} -B test_calculator.py"
    run_edge = f"{python} -B test_calculator_edge.py"
    edge = ("from calculator import add\n\n"
            "assert add(0, 0) == 0\n"
            "assert add(-2, 2) == 0\n"
            "print('edge ok')\n")
    service.gateway = ScriptedGateway([
        '{"tool": "file.tree", "input": {}}',
        '{"tool": "file.search", "input": {"query": "def add"}}',
        '{"tool": "file.read", "input": {"path": "calculator.py"}}',
        json.dumps({"tool": "shell.exec", "input": {
            "command": run_test}}),
        json.dumps({"tool": "file.edit", "input": {
            "path": "calculator.py", "old": "return a - b", "new": "return a + b"}}),
        json.dumps({"tool": "shell.exec", "input": {
            "command": run_test}}),
        json.dumps({"tool": "file.write", "input": {
            "path": "test_calculator_edge.py", "content": edge}}),
        json.dumps({"tool": "shell.exec", "input": {
            "command": run_edge}}),
        '{"tool": "code.diagnostics", "input": {"path": "."}}',
        '{"final": "Fixed add() and added an edge-case test."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Fix the failing calculator test and add an edge case",
        "mode": "auto",
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    assert "Fixed add()" in final["output"]

    results = [event for event in final["events"] if event["type"] == "tool_result"]
    by_tool = {}
    for result in results:
        by_tool.setdefault(result["tool"], []).append(result)
    shells = by_tool["shell.exec"]
    assert [item["ok"] for item in shells] == [False, True, True], [
        item["output"] for item in shells
    ]
    assert "AssertionError" in shells[0]["output"]["stderr"]
    assert "calculator ok" in shells[1]["output"]["stdout"]
    assert "edge ok" in shells[2]["output"]["stdout"]
    live = [event for event in final["events"]
            if event["type"] == "tool_output" and event.get("tool") == "shell.exec"]
    assert live and "calculator ok" in "".join(str(event.get("text") or "") for event in live)
    edit = by_tool["file.edit"][0]
    write = by_tool["file.write"][0]
    diagnostics = by_tool["code.diagnostics"][0]
    assert edit["output"]["diagnostics"]["ok"] is True
    assert write["output"]["diagnostics"]["ok"] is True
    assert diagnostics["output"]["ok"] is True
    assert diagnostics["output"]["files_checked"] >= 3

    assert "return a + b" in (root / "calculator.py").read_text(encoding="utf-8")
    assert (root / "test_calculator_edge.py").is_file()
    review = service.review(started["session"]["id"])
    changed = {item["path"]: item for item in review["files"]}
    assert {"calculator.py", "test_calculator_edge.py"} <= set(changed)
    assert "-    return a - b" in changed["calculator.py"]["diff"]
    assert "+    return a + b" in changed["calculator.py"]["diff"]
    assert changed["test_calculator_edge.py"]["existed"] is False

    reverted = service.revert_session(started["session"]["id"])
    assert reverted["restored"] == 1 and reverted["deleted"] == 1
    assert (root / "calculator.py").read_text(encoding="utf-8") == original
    assert not (root / "test_calculator_edge.py").exists()


def test_a_late_event_cannot_arrive_after_a_run_finishes():
    run = IdeRun("run-late", "session-late", "workspace-late", "go")
    run.event("log", message="worker started")
    run.finish("completed", output="done")
    snapshot = run.snapshot()
    count = snapshot["event_count"]

    run.event("log", message="late worker")

    after = run.snapshot()
    assert after["event_count"] == count
    assert [event["type"] for event in after["events"]] == [
        "log", "run_completed"
    ]


def test_independent_read_tools_run_in_parallel_and_keep_result_order(service, monkeypatch):
    workspace = make_workspace(service)
    for name in ("a.py", "b.py", "c.py"):
        service.write_file(workspace["id"], name, f"# {name}\n", version="")

    lock = threading.Lock()
    active = 0
    peak = 0
    real = ide_module.execute_ability

    def slow(*args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.08)
            return real(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(ide_module, "execute_ability", slow)
    service.gateway = ScriptedGateway([
        '{"calls": ['
        '{"tool": "file.read", "input": {"path": "a.py"}}, '
        '{"tool": "file.read", "input": {"path": "b.py"}}, '
        '{"tool": "file.read", "input": {"path": "c.py"}}]}',
        '{"final": "Read them."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read three files", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert peak >= 2
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert [result["output"]["path"] for result in results] == ["a.py", "b.py", "c.py"]


def test_two_spellings_of_one_write_path_in_a_batch_run_in_order(service, monkeypatch):
    workspace = make_workspace(service)
    lock = threading.Lock()
    active = 0
    peak = 0
    real = ide_module.execute_ability

    def slow(*args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.08)
            return real(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(ide_module, "execute_ability", slow)
    service.gateway = ScriptedGateway([
        json.dumps({"calls": [
            {"tool": "file.write", "input": {"path": "note.txt", "content": "first\n"}},
            {"tool": "file.write", "input": {"path": "./note.txt", "content": "second\n"}},
        ]}),
        '{"final": "Wrote the note."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write it", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert peak == 1
    assert (service.workspace_path(workspace["id"]) / "note.txt").read_text() == "second\n"
    changes = service.get_session(started["session"]["id"])["changes"]
    assert list(changes) == ["note.txt"]
    assert changes["note.txt"]["edits"] == 2


def test_cancelling_a_parallel_batch_does_not_wait_for_a_blocked_tool(service):
    workspace = make_workspace(service)
    run = IdeRun("run-cancel", "session-cancel", workspace["id"], "go")
    started = threading.Event()
    release = threading.Event()

    def blocked(*_args, **_kwargs):
        started.set()
        release.wait(5)
        return {"content": "late"}, True, None, {}, 1

    original = service._invoke_with_retry
    service._invoke_with_retry = blocked
    tools = [{"id": "file.read", "type": "file.read"},
             {"id": "file.list", "type": "file.list"}]
    calls = [{"tool": "file.read", "input": {"path": "main.py"}},
             {"tool": "file.list", "input": {}}]
    outcome = []

    def batch():
        try:
            service._run_tool_batch(
                run, workspace["id"], {"mode": "ask"}, tools, calls, 1,
                Counter(), [])
        except ide_module._Cancelled:
            outcome.append("cancelled")

    worker = threading.Thread(target=batch, daemon=True)
    try:
        worker.start()
        assert started.wait(2)
        run.cancelled.set()
        worker.join(timeout=2)
    finally:
        release.set()
        service._invoke_with_retry = original

    assert outcome == ["cancelled"]
    assert worker.is_alive() is False


def test_a_transient_read_failure_is_retried_once(service, monkeypatch):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "x.py", "value = 1\n", version="")
    calls = []
    real = ide_module.execute_ability

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("connection timed out")
        return real(*args, **kwargs)

    monkeypatch.setattr(ide_module, "execute_ability", flaky)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "x.py"}}',
        '{"final": "Recovered."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read it", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert len(results) == 1 and results[0]["attempts"] == 2 and results[0]["ok"] is True
    assert any(event["type"] == "log"
               and "Retrying file.read" in event.get("message", "")
               for event in final["events"])


def test_a_batch_with_a_write_keeps_call_order(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"calls": ['
        '{"tool": "file.write", "input": {"path": "created.py", "content": "value = 1\\n"}}, '
        '{"tool": "file.read", "input": {"path": "created.py"}}]}',
        '{"final": "Wrote and read it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write then read", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert [result["ok"] for result in results] == [True, True]
    assert "value = 1" in results[1]["output"]["content"]


def test_a_reasoning_only_reply_is_retried_with_a_larger_budget(service):
    workspace = make_workspace(service)
    gateway = ReasoningGateway()
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Restructure the notes", "mode": "edit",
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Restructured the vault."
    assert len(gateway.calls) == 2
    assert gateway.calls[1]["max_tokens"] == gateway.calls[0]["max_tokens"] * 2
    assert "reasoning_effort" not in gateway.calls[1]
    ends = [event for event in final["events"] if event["type"] == "assistant_end"]
    assert ends[0]["empty"] is True and ends[0]["retrying"] is True
    assert ends[-1]["empty"] is False and ends[-1]["retrying"] is False
    assert ends[-1]["reasoning"] == "The structure is clear now."
    messages = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("no visible text" in message for message in messages)

    session = service.get_session(started["session"]["id"])
    thinking = [entry for entry in session["transcript"] if entry["role"] == "thinking"]
    assert len(thinking) == 1 and "structure is clear" in thinking[0]["text"]


def test_a_plan_pseudo_tool_is_recovered_in_auto_mode(service, monkeypatch):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "plan", "input": {"items": [{"text": "Read main.py", '
        '"status": "active"}]}}',
        '{"final": "Plan recorded."}',
    ])
    original = ide_module.parse_model_action

    def miss_plan(reply):
        action, calls = original(reply)
        if "items" in reply and action and action.get("plan"):
            return None, [{"tool": "plan", "input": action["plan"]}]
        return action, calls

    monkeypatch.setattr(ide_module, "parse_model_action", miss_plan)
    started = service.start_run(workspace["id"], {
        "message": "Plan it", "mode": "auto", "max_steps": 2,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    plans = [event for event in final["events"] if event["type"] == "plan"]
    assert plans and plans[-1]["plan"][0]["text"] == "Read main.py"
    calls = [event for event in final["events"] if event["type"] == "tool_call"]
    assert all(call["tool"] != "plan" for call in calls)
    assert "not enabled" not in str(final.get("error") or "")


def test_reasoning_markup_never_reaches_the_ide_transcript(service):
    workspace = make_workspace(service)
    service.gateway = MarkupReasoningGateway()
    started = service.start_run(workspace["id"], {
        "message": "Inspect app.py", "mode": "edit",
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    ends = [event for event in final["events"] if event["type"] == "assistant_end"]
    reasoning = ends[-1]["reasoning"]
    assert "inspect the file" in reasoning and "Now I know" in reasoning
    assert "DSML" not in reasoning and "invoke" not in reasoning
    assert "app.py" not in reasoning

    session = service.get_session(started["session"]["id"])
    thinking = [entry for entry in session["transcript"] if entry["role"] == "thinking"]
    assert thinking and all("DSML" not in entry["text"] for entry in thinking)


def test_ide_replays_reasoning_content_in_tool_history(service):
    class ReplayGateway(ScriptedGateway):
        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
            if len(self.calls) == 1:
                yield {"type": "reasoning", "text": "Read the file first."}
                reply = '{"tool": "file.read", "input": {"path": "main.py"}}'
                yield {"type": "delta", "text": reply}
                yield {"type": "done", "reply": reply, "reasoning": "Read the file first.",
                       "finish_reason": "stop",
                       "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
                return
            reply = '{"final": "Done."}'
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "finish_reason": "stop",
                   "usage": {"prompt_tokens": 5, "completion_tokens": 3}}

    workspace = make_workspace(service)
    gateway = ReplayGateway([])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Inspect main.py", "mode": "ask",
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    second = gateway.calls[1]["messages"]
    assistant = [item for item in second if item.get("role") == "assistant"][-1]
    assert "file.read" in assistant["content"]
    assert assistant["reasoning_content"] == "Read the file first."


def test_a_silent_reasoning_model_fails_with_actionable_guidance(service):
    workspace = make_workspace(service)
    gateway = ReasoningGateway(silent=True)
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Restructure the notes", "mode": "edit",
    })
    final = run_until_finished(service, started["run"]["id"])

    assert len(gateway.calls) == 2
    assert final["status"] == "failed"
    assert "output budget" in final["error"]
    assert "Lower its reasoning effort" not in final["error"]
    logs = [event.get("message", "") for event in final["events"] if event["type"] == "log"]
    assert not any("lower reasoning effort" in message.lower() for message in logs)
    transcript = service.get_session(started["session"]["id"])["transcript"]
    assert any(entry["role"] == "error" for entry in transcript)
    assert not any(entry["role"] == "assistant" for entry in transcript)


def test_a_saved_endpoint_limit_is_used_for_the_emergency_retry(service):
    workspace = make_workspace(service)
    gateway = EndpointReasoningGateway(declared=32_768)
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Restructure the notes", "mode": "edit",
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Finished with the endpoint budget."
    # The first step keeps the normal per-step ceiling; the one retry gets the
    # larger budget the user configured on the saved endpoint.
    assert gateway.calls[0]["max_tokens"] == ide_module.MAX_OUTPUT_TOKENS
    assert gateway.calls[1]["max_tokens"] == 32_768
    assert "reasoning_effort" not in gateway.calls[1]


def test_a_retry_keeps_the_configured_reasoning_effort(service):
    workspace = make_workspace(service)
    gateway = ReasoningGateway()
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Restructure the notes", "mode": "edit", "effort": "max",
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert len(gateway.calls) == 2
    assert gateway.calls[0]["reasoning_effort"] == "max"
    assert gateway.calls[1]["reasoning_effort"] == "max"
    assert gateway.calls[1]["effort"] == "max"
    messages = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert not any("lower reasoning effort" in message.lower() for message in messages)


def test_a_max_tokens_finish_reason_uses_the_exhausted_budget_message(service):
    workspace = make_workspace(service)
    gateway = ReasoningGateway(silent=True, finish="max_tokens")
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Restructure the notes", "mode": "edit",
    })
    final = run_until_finished(service, started["run"]["id"])

    assert len(gateway.calls) == 2
    assert final["status"] == "failed"
    assert "output budget" in final["error"]


def test_the_retry_usage_is_counted_when_the_first_call_reports_none(service):
    workspace = make_workspace(service)
    gateway = ReasoningGateway(first_usage={})
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Restructure the notes", "mode": "edit",
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["usage"]["prompt_tokens"] >= 12
    assert final["usage"]["completion_tokens"] >= 8


def test_a_write_extends_the_step_budget(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "created.py", '
        '"content": "value = 1\\n"}}',
        '{"final": "Wrote the file."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Write the file", "mode": "edit", "max_steps": 1,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Wrote the file."
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("Extended the step budget" in message for message in logs)


def test_distinct_reads_alone_do_not_extend_the_step_budget(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "test_main.py"}}',
        '{"final": "never reached"}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Survey the project", "mode": "ask", "max_steps": 2,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed"
    assert final["exhausted"] is True
    assert "without a final answer" in final["output"]
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert not any("Extended the step budget" in message for message in logs)


def test_a_plan_update_extends_the_step_budget(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Inspect the shell", "status": "active"}]}',
        '{"plan": [{"text": "Inspect the shell", "status": "done"}, '
        '{"text": "Edit the shell", "status": "active"}]}',
        '{"final": "Planned the work."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Plan the work", "mode": "ask", "max_steps": 2,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Planned the work."
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("Extended the step budget" in message for message in logs)


def test_auto_continue_keeps_a_planned_run_going(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Inspect the shell", "status": "done"}, '
        '{"text": "Fix the bug", "status": "active"}]}',
        '{"final": "Fixed the bug after continuing."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Fix the bug", "mode": "ask", "max_steps": 1,
        "auto_continue": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Fixed the bug after continuing."
    assert final["exhausted"] is False
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("Auto-continued" in message for message in logs)
    session = service.get_session(started["session"]["id"])
    notices = [entry for entry in session["transcript"]
               if entry.get("kind") == "auto_continue"]
    assert len(notices) == 1


def test_auto_continue_needs_a_finished_plan_step(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Inspect the shell", "status": "active"}, '
        '{"text": "Fix the bug", "status": "pending"}]}',
        '{"final": "never reached"}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Inspect the bug", "mode": "ask", "max_steps": 1,
        "auto_continue": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed"
    assert final["exhausted"] is True
    assert "without a final answer" in final["output"]
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert not any("Auto-continued" in message for message in logs)


def test_auto_continue_keeps_an_active_plan_with_a_tool_round_going(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Inspect the shell", "status": "active"}, '
        '{"text": "Fix the bug", "status": "pending"}]}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "Finished after continuing."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Inspect the bug", "mode": "ask", "max_steps": 2,
        "auto_continue": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["exhausted"] is False
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("Auto-continued" in message for message in logs)


def test_auto_continue_keeps_distinct_read_only_work_going(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "README.md"}}',
        '{"final": "Read both files."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Read both files", "mode": "ask", "max_steps": 2,
        "auto_continue": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Read both files."
    assert final["exhausted"] is False
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("Auto-continued" in message for message in logs)


def test_auto_continue_does_not_replay_one_read(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "never reached"}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Read one file", "mode": "ask", "max_steps": 2,
        "auto_continue": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed"
    assert final["exhausted"] is True
    assert "without a final answer" in final["output"]
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert not any("Auto-continued" in message for message in logs)


def test_auto_continue_stops_at_its_safety_limit(service, monkeypatch):
    monkeypatch.setattr(ide_module, "MAX_STEPS", 3)
    monkeypatch.setattr(ide_module, "AUTO_CONTINUE_STEPS", 1)
    monkeypatch.setattr(ide_module, "MAX_AUTO_CONTINUES", 2)
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Inspect the shell", "status": "done"}, '
        '{"text": "Fix the bug", "status": "active"}]}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "never reached"}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Fix the bug", "mode": "ask", "max_steps": 1,
        "auto_continue": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed"
    assert final["exhausted"] is True
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert sum("Auto-continued" in message for message in logs) == 2


def test_an_autonomous_run_extends_its_step_budget_without_auto_continue(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "README.md"}}',
        '{"final": "Finished the autonomous sweep."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Inspect the project", "mode": "ask", "max_steps": 2,
        "max_seconds": 30, "autonomous": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Finished the autonomous sweep."
    assert final["autonomous"] is True
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("Auto-continued the autonomous run" in message for message in logs)
    session = service.get_session(started["session"]["id"])
    assert session["autonomous"] is True


def test_an_autonomous_run_auto_approves_confirm_gated_tools(tmp_path):
    from mariana.studio.approvals import ApprovalRegistry

    approvals = ApprovalRegistry(tmp_path)
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                         settings=lambda: {
                             "tool_permissions": {"default": "confirm", "tools": {}},
                         })
    service.approvals = approvals
    try:
        workspace = make_workspace(service)
        service.gateway = ScriptedGateway([
            '{"tool": "file.read", "input": {"path": "main.py"}}',
            '{"final": "Read without waiting."}',
        ])
        started = service.start_run(workspace["id"], {
            "message": "Read main", "mode": "ask", "autonomous": True,
        })
        final = run_until_finished(service, started["run"]["id"])

        assert final["status"] == "completed", final.get("error")
        assert not any(event["type"] == "permission_request" for event in final["events"])
        results = [event for event in final["events"] if event["type"] == "tool_result"]
        assert results and results[0]["ok"] is True
        history = approvals.history()["decisions"]
        assert any(item["decided_by"] == "autonomous"
                   and item["decision"] == "allow" for item in history)
    finally:
        service.close()


def test_an_autonomous_ask_user_does_not_block_the_run(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "ask_user", "input": {"question": "Pick a path", '
        '"options": ["a.py", "b.py"]}}',
        '{"final": "Decided autonomously."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Choose and continue", "mode": "edit", "autonomous": True,
        "max_seconds": 30,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Decided autonomously."
    assert not any(event["type"] == "elicitation_request" for event in final["events"])
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is True
    assert results[0]["output"].get("autonomous") is True


def test_an_autonomous_run_retries_more_transient_failures(service, monkeypatch):
    monkeypatch.setattr(ide_module, "AUTONOMOUS_RETRY_BASE_SECONDS", 0.001)

    class RetryManyGateway(ScriptedGateway):
        def __init__(self):
            super().__init__([])
            self.calls = []

        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            if len(self.calls) <= 4:
                raise UnavailableError("endpoint temporarily unavailable")
            yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
            reply = '{"final": "Recovered after five attempts."}'
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": {"completion_tokens": 4}}

    workspace = make_workspace(service)
    service.gateway = RetryManyGateway()
    started = service.start_run(workspace["id"], {
        "message": "Recover from endpoint failures", "mode": "ask",
        "max_steps": 1, "max_seconds": 30, "effort": "max", "autonomous": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Recovered after five attempts."
    assert len(service.gateway.calls) == 5
    assert all(call.get("reasoning_effort") == "max"
               for call in service.gateway.calls)


def test_an_autonomous_run_retries_an_empty_output_budget(service):
    class EmptyThenFinalGateway(ScriptedGateway):
        def __init__(self):
            super().__init__([])
            self.calls = []

        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
            if len(self.calls) <= 3:
                yield {"type": "reasoning", "text": "Still thinking."}
                yield {"type": "done", "reply": "", "finish_reason": "length",
                       "usage": {"completion_tokens": config["max_tokens"]}}
                return
            reply = '{"final": "Visible after the retry."}'
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "finish_reason": "stop",
                   "usage": {"completion_tokens": 5}}

    workspace = make_workspace(service)
    service.gateway = EmptyThenFinalGateway()
    started = service.start_run(workspace["id"], {
        "message": "Produce a visible answer", "mode": "ask", "max_steps": 1,
        "max_seconds": 30, "effort": "max", "autonomous": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Visible after the retry."
    assert all(call.get("reasoning_effort") == "max"
               for call in service.gateway.calls)


def test_an_autonomous_time_segment_rolls_over_on_progress(service, monkeypatch):
    real_time = ide_module.time
    clock = {"now": 1_000_000.0}

    class FakeTime:
        def time(self):
            return clock["now"]

        def __getattr__(self, name):
            return getattr(real_time, name)

    class SlowGateway(ScriptedGateway):
        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            clock["now"] += 20.0
            reply = self.replies.pop(0) if self.replies else '{"final": "done"}'
            yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": {"completion_tokens": 3}}

    monkeypatch.setattr(ide_module, "time", FakeTime())
    workspace = make_workspace(service)
    service.gateway = SlowGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "README.md"}}',
        '{"final": "Finished after the time rollover."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Keep working past the segment", "mode": "ask",
        "max_steps": 4, "max_seconds": 30, "autonomous": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Finished after the time rollover."
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("Extended the time budget" in message for message in logs)


def test_an_interrupted_autonomous_session_resumes_after_restart(tmp_path):
    first = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[])
    try:
        workspace = make_workspace(first)
        session = first._new_session(workspace["id"], "Finish the migration", "ask",
                                     "fake-coder")
        session.update({
            "autonomous": True, "status": "running", "task": "Finish the migration",
            "run_limits": {"max_steps": 2, "max_seconds": 30},
            "plan": [{"text": "Verify the edit", "status": "active"}],
            "messages": [
                {"role": "user", "content": "Finish the migration"},
                {"role": "tool_result", "content": "Tool results: read main.py"},
            ],
            "transcript": [{"role": "user", "text": "Finish the migration"}],
        })
        first._save_session(session)
        session_id = session["id"]
    finally:
        first.close()

    gateway = ScriptedGateway(['{"final": "Resumed after the restart."}'])
    restarted = IdeService(tmp_path, gateway, skills_roots=[])
    try:
        resumed = restarted.resume_interrupted()
        assert len(resumed) == 1 and resumed[0]["session_id"] == session_id
        final = run_until_finished(restarted, resumed[0]["run_id"])
        assert final["status"] == "completed", final.get("error")
        assert final["output"] == "Resumed after the restart."
        saved = restarted.get_session(session_id, include_messages=True)
        assert saved["resume_count"] == 1
        assert saved["autonomous"] is True
        system = gateway.calls[0]["messages"][0]["content"]
        assert "Current plan" in system and "Verify the edit" in system
    finally:
        restarted.close()


def test_a_stalled_long_run_stops_at_its_step_budget(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "never reached"}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Loop on one file", "mode": "ask", "max_steps": 2,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed"
    assert final["exhausted"] is True
    assert "without a final answer" in final["output"]
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert not any("Extended the step budget" in message for message in logs)


def test_a_malformed_action_is_repaired_instead_of_ending_the_run(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"',
        '{"final": "Recovered after the repair."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read main", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Recovered after the repair."
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("malformed" in message for message in logs)


def test_an_empty_final_answer_is_asked_for_again(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"final": ""}',
        '{"final": "The work is done."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Finish", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "The work is done."
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("empty summary" in message for message in logs)


def test_repeated_malformed_actions_fail_with_guidance(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"tool":', '{"tool":', '{"tool":'])
    started = service.start_run(workspace["id"], {"message": "Break the format", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "failed"
    assert "malformed actions" in final["error"]


# A real DeepSeek reply that lost the slashes on its closing tags.  It must be
# executed as a tool call, never stored or shown as the assistant's answer.
DAMAGED_MARKUP_READ = """<｜｜DSML｜｜ calls>
<｜｜DSML｜｜ invoke name="file.read">
<｜｜DSML｜｜ parameter name="end_line" string="false">3</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="path" string="true">main.py</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="start_line" string="false">1</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ invoke>
<｜｜DSML｜｜ calls>"""


def test_damaged_tool_markup_runs_the_tool_instead_of_ending_the_run(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        DAMAGED_MARKUP_READ,
        '{"final": "main.py starts with the greeting."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read main", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "main.py starts with the greeting."
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["tool"] == "file.read" and results[0]["ok"] is True
    assert "DSML" not in final["output"]


def test_repeated_tool_markup_fails_without_leaking_it(service):
    workspace = make_workspace(service)
    truncated = ('<｜｜DSML｜｜ parameter name="path" string="true">main.py'
                 '</｜｜DSML｜｜ parameter>\n<｜｜DSML')
    service.gateway = ScriptedGateway([truncated] * 3)
    started = service.start_run(workspace["id"], {"message": "Read main", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "failed"
    assert "malformed actions" in final["error"]
    assert "tool markup" in final["error"]
    assert "DSML" not in final["error"]


def test_unparseable_tool_markup_gets_a_repair_turn(service):
    workspace = make_workspace(service)
    truncated = ('<｜｜DSML｜｜ parameter name="path" string="true">main.py'
                 '</｜｜DSML｜｜ parameter>\n<｜｜DSML')
    service.gateway = ScriptedGateway([
        truncated,
        '{"final": "Recovered with a plain answer."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read main", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Recovered with a plain answer."
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("tool-call markup" in message for message in logs)


def test_markup_inside_a_final_answer_is_removed(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"final": "Found it.\n" + DAMAGED_MARKUP_READ}),
        '{"final": "not used"}',
    ])
    started = service.start_run(workspace["id"], {"message": "Report", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Found it."
    assert "DSML" not in final["output"]


def test_a_batched_markup_reply_runs_every_call(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "second.py", "print('two')\n", version="")
    batch = ('<｜｜DSML｜｜ calls>\n'
             '[{"tool": "file.read", "input": {"path": "main.py"}}, '
             '{"tool": "file.read", "input": {"path": "second.py"}}]'
             '</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n'
             '</｜｜DSML｜｜ calls>')
    service.gateway = ScriptedGateway([batch, '{"final": "Read both files."}'])
    started = service.start_run(workspace["id"], {"message": "Read both", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Read both files."
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert [event["tool"] for event in results] == ["file.read", "file.read"]
    assert all(event["ok"] for event in results)
    paths = [event["output"]["path"] for event in results]
    assert paths == ["main.py", "second.py"]


def test_a_swarm_internal_error_is_returned_to_the_model(service, monkeypatch):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "agent.swarm", "input": {}}',
        '{"final": "Continued after the swarm error."}',
    ])

    def explode(*args, **kwargs):
        raise RuntimeError("swarm exploded")

    monkeypatch.setattr(service, "_run_swarm", explode)
    started = service.start_run(workspace["id"], {"message": "Use a swarm", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Continued after the swarm error."
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is False
    assert "swarm exploded" in json.dumps(results[0]["output"])


def test_observation_truncation_keeps_file_control_fields(service):
    observation = {
        "path": "main.py", "content": "x" * 50_000,
        "start_line": 1, "end_line": 200, "total_lines": 900,
        "truncated": False, "language": "Python",
    }
    bounded = service._bounded_observation(observation, 6_000)

    assert bounded["path"] == "main.py"
    assert bounded["start_line"] == 1 and bounded["end_line"] == 1
    assert bounded["total_lines"] == 900
    assert bounded["truncated"] is True and bounded["content_cut_midline"] is True
    assert "content" in bounded["truncated_fields"]
    assert "next_start_line" not in bounded
    assert len(bounded["content"]) < 50_000
    assert len(json.dumps(bounded)) <= 6_200


def test_observation_truncation_reports_the_real_last_included_line(service):
    content = "".join(
        f"value_{index} = {index}  # " + "x" * 60 + "\n" for index in range(1, 201)
    )
    observation = {
        "path": "main.py", "content": content,
        "start_line": 1, "end_line": 200, "total_lines": 900,
        "truncated": False, "language": "Python",
    }
    bounded = service._bounded_observation(observation, 6_000)

    included = bounded["content"].count("\n")
    assert included >= 1
    assert bounded["end_line"] == included
    assert bounded["next_start_line"] == included + 1
    assert bounded["end_line"] < 200 and bounded["truncated"] is True
    assert "content_cut_midline" not in bounded


def test_a_multi_call_round_has_a_total_observation_budget(service):
    observations = [
        {"tool": "file.read", "ok": True,
         "result": {"path": f"file{index}.py", "content": "x" * 5_000,
                    "start_line": 1}}
        for index in range(8)
    ]
    message = service._observation_message(observations)

    assert len(message) <= ide_module.MAX_OBSERVATION_TOTAL_CHARS + 1_000
    assert "Some results were shortened" in message


def test_the_message_window_forces_a_recap_before_messages_are_dropped(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "Seed", "ask", "fake-coder")
    messages = [{"role": "system", "content": "system"}]
    for index in range(30):
        messages.append({"role": "assistant", "content": json.dumps({
            "tool": "file.read", "input": {"path": f"file{index}.py"},
        })})
        messages.append({"role": "user", "content": "Tool results: " + "x" * 400})
    budget = {"unit": "tokens", "context_window": 1_000_000}

    combined, info = service._consolidate_for_budget(
        messages, budget, session, "auto",
        max_messages=ide_module.MESSAGE_RECAP_TRIGGER,
    )

    assert info is not None and info["after_tokens"] < info["before_tokens"]
    assert len(combined) <= ide_module.MESSAGE_RECAP_TRIGGER
    assert combined[1]["content"].startswith("Earlier conversation, consolidated")
    assert "file0.py" in combined[1]["content"]


def test_a_second_recap_keeps_the_task_without_nesting(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "Seed", "ask", "fake-coder")
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "massively improve mapinate UX and UI with KISS"},
    ]
    for index in range(30):
        messages.append({"role": "assistant", "content": json.dumps({
            "tool": "file.read", "input": {"path": f"file{index}.py"}},
        )})
        messages.append({"role": "user", "content": "Tool results: " + "x" * 400})
    budget = {"unit": "tokens", "context_window": 1_000_000}

    first, info = service._consolidate_for_budget(
        messages, budget, session, "auto",
        max_messages=ide_module.MESSAGE_RECAP_TRIGGER,
    )
    assert info is not None
    recap = first[1]["content"]
    assert recap.count("Earlier conversation, consolidated") == 1
    assert "- Task: massively improve mapinate UX and UI with KISS" in recap

    extra = []
    for index in range(30, 60):
        extra.append({"role": "assistant", "content": json.dumps({
            "tool": "file.read", "input": {"path": f"file{index}.py"}},
        )})
        extra.append({"role": "user", "content": "Tool results: " + "x" * 400})
    second, info = service._consolidate_for_budget(
        first + extra, budget, session, "auto",
        max_messages=ide_module.MESSAGE_RECAP_TRIGGER,
    )
    assert info is not None
    recap = second[1]["content"]
    assert recap.count("Earlier conversation, consolidated") == 1
    assert "Tool results: Earlier conversation" not in recap
    assert "- Task: massively improve mapinate UX and UI with KISS" in recap


def test_follow_up_context_keeps_the_plan_and_changed_files(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "Continue", "edit", "fake-coder")
    session["plan"] = [
        {"text": "Read the notes", "status": "done"},
        {"text": "Rewrite the index", "status": "active"},
    ]
    session["changes"] = {"Notes/Index.md": {"added": 12, "removed": 3}}
    tools = service._tools_for_mode("edit", workspace["id"])

    prompt = service._system_prompt(
        workspace["id"], "edit", tools, service.workspace_path(workspace["id"]),
        None, None, session,
    )
    assert "Current plan from earlier turns" in prompt
    assert "Rewrite the index" in prompt
    assert "Notes/Index.md (+12/−3)" in prompt

    message = service._observation_message(
        [{"tool": "file.read", "ok": True, "result": {"path": "main.py"}}], session,
    )
    assert message.startswith("Progress:")
    assert "Notes/Index.md" in message


def test_a_follow_up_run_keeps_the_previous_plan(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "Continue", "edit", "fake-coder")
    session["plan"] = [{"text": "Keep me", "status": "active"}]
    service._save_session(session)
    gateway = ScriptedGateway(['{"final": "continued"}'])
    service.gateway = gateway

    started = service.start_run(workspace["id"], {
        "message": "Continue the work", "mode": "edit", "session_id": session["id"],
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "Current plan from earlier turns" in prompt and "Keep me" in prompt
    # The follow-up saw the preserved plan and its successful finish closed it;
    # with no tool evidence the auto-closed step is flagged unverified.
    assert service.get_session(session["id"])["plan"] == [
        {"text": "Keep me", "status": "done", "unverified": True},
    ]


def test_a_successful_run_marks_every_plan_step_done(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Read the notes", "status": "done"}, '
        '{"text": "Rewrite the index", "status": "active"}, '
        '{"text": "Check the links", "status": "pending"}]}',
        '{"final": "Restructured the vault."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Restructure", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    session = service.get_session(started["session"]["id"])
    assert [item["status"] for item in session["plan"]] == ["done", "done", "done"]
    plan_events = [event for event in final["events"] if event["type"] == "plan"]
    assert plan_events[-1]["message"] == "Plan completed"
    assert [item["status"] for item in plan_events[-1]["plan"]] == ["done", "done", "done"]
    plan_entries = [entry for entry in session["transcript"] if entry.get("role") == "plan"]
    assert plan_entries[-1]["todos"] == session["plan"]


def test_an_exhausted_run_leaves_the_remaining_plan_steps_open(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Read one", "status": "active"}, '
        '{"text": "Read two", "status": "pending"}]}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Read", "mode": "ask", "max_steps": 2,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["exhausted"] is True
    session = service.get_session(started["session"]["id"])
    assert [item["status"] for item in session["plan"]] == ["active", "pending"]


def test_a_failed_run_leaves_the_plan_open(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Read", "status": "active"}]}',
        '{"tool":', '{"tool":', '{"tool":',
    ])
    started = service.start_run(workspace["id"], {"message": "Break", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "failed"
    session = service.get_session(started["session"]["id"])
    assert [item["status"] for item in session["plan"]] == ["active"]


def test_a_long_run_checkpoints_its_history_before_it_finishes(service, monkeypatch):
    monkeypatch.setattr(ide_module, "CHECKPOINT_SECONDS", 0)
    workspace = make_workspace(service)
    gateway = CheckpointGateway()
    service.gateway = gateway
    started = service.start_run(workspace["id"], {"message": "Read main", "mode": "ask"})

    assert gateway.blocked.wait(5)
    saved = json.loads(service._session_path(started["session"]["id"])
                       .read_text(encoding="utf-8"))
    assert saved["status"] == "running"
    assert saved["last_event_seq"] > 0
    assert saved["messages"]
    assert any(entry.get("role") == "tool" for entry in saved["transcript"])

    gateway.release.set()
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed"


def test_renaming_a_conversation_while_a_run_is_active_survives_the_final_save(service):
    workspace = make_workspace(service)
    gateway = BlockingGateway()
    service.gateway = gateway
    started = service.start_run(workspace["id"], {"message": "Wait", "mode": "ask"})

    assert gateway.started.wait(5)
    service.rename_session(started["session"]["id"], {
        "title": "Renamed mid-run", "pinned": True,
    })
    gateway.release.set()
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed"
    reloaded = service.get_session(started["session"]["id"])
    assert reloaded["title"] == "Renamed mid-run"
    assert reloaded["pinned"] is True


def test_a_transient_model_failure_is_retried_without_spending_a_step(service):
    workspace = make_workspace(service)
    gateway = FlakyGateway()
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Recover", "mode": "ask", "max_steps": 1,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Recovered from a network failure."
    assert len(gateway.calls) == 2


def test_cancelling_a_run_interrupts_a_network_retry_wait(service):
    class RetryGateway(ScriptedGateway):
        def __init__(self):
            super().__init__([])
            self.calls = 0

        def stream(self, config, cancelled=None):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("temporary timeout")
            yield from super().stream(config, cancelled)

    workspace = make_workspace(service)
    gateway = RetryGateway()
    service.gateway = gateway
    started = service.start_run(workspace["id"], {"message": "Say hello"})
    run_id = started["run"]["id"]
    wait_for(lambda: any(event["type"] == "log"
                         and "retrying in" in event.get("message", "")
                         for event in service.get_run(run_id)["events"]), timeout=5)

    began = time.monotonic()
    service.cancel_run(run_id)
    final = run_until_finished(service, run_id)
    elapsed = time.monotonic() - began

    assert final["status"] == "cancelled"
    assert elapsed < 0.8, f"cancellation waited {elapsed:.2f}s for the retry sleep"
    assert gateway.calls == 1
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert any("retrying" in message.lower() for message in logs)


def test_ask_mode_rejects_writes_and_created_files_are_reverted(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "new.txt", "content": "nope"}}',
        '{"final": "I cannot write in Ask mode."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write a file", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed"
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results[0]["ok"] is False and "not enabled" in results[0]["output"]["error"]
    assert not (service.workspace_path(workspace["id"]) / "new.txt").exists()

    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "created.txt", "content": "one"}}',
        '{"tool": "file.write", "input": {"path": "created.txt", "content": "two"}}',
        '{"final": "Created it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Create a file", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    created = service.workspace_path(workspace["id"]) / "created.txt"
    assert created.read_text() == "two"
    change_events = [event for event in final["events"]
                     if event["type"] == "file_changed" and event["path"] == "created.txt"]
    assert change_events and all(event["existed"] is False for event in change_events)
    session = service.get_session(started["session"]["id"])
    assert session["changes"]["created.txt"]["existed"] is False
    result = service.revert_session(session["id"])
    assert result["deleted"] == 1 and not created.exists()


def test_revert_skips_files_changed_after_the_agent(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "main.py", "content": "agent\\n"}}',
        '{"final": "Wrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Rewrite main", "mode": "edit"})
    run_until_finished(service, started["run"]["id"])
    current = service.read_file(workspace["id"], "main.py")
    service.write_file(workspace["id"], "main.py", "person\n", version=current["version"])
    result = service.revert_session(started["session"]["id"])
    assert result == {"restored": 0, "deleted": 0, "skipped": 1}
    assert service.read_file(workspace["id"], "main.py")["content"] == "person\n"
    # Reverting again must not repeat the same skip forever.
    assert service.revert_session(started["session"]["id"]) == {
        "restored": 0, "deleted": 0, "skipped": 0,
    }
    assert service.get_session(started["session"]["id"])["changes"]["main.py"]["reverted"] is True


def test_context_preview_includes_a_prompt_budget(service):
    workspace = make_workspace(service)
    preview = service.context_preview(workspace["id"], {
        "context": {"include": ["main.py"], "exclude": []},
        "message": "Explain the greeting", "mode": "ask", "model": "fake-coder",
    })
    budget = preview["budget"]
    assert budget["model"]["id"] == "fake-coder"
    assert budget["context_window"] == 8192
    assert budget["model"]["source"] == "default"
    assert budget["unit"] == "tokens"
    assert budget["used_tokens"] > budget["draft"]["tokens"] > 0
    assert budget["output_reserve"] == 4_096
    labels = {section["id"] for section in budget["sections"]}
    assert {"instructions", "map", "pinned", "task"} <= labels
    assert budget["pinned"]["selected"] == 1
    assert preview["files"][0]["tokens"] > 0
    assert budget["prompt"]["chars"] > 0
    assert budget["limits"]["context_files"] > 0


def test_the_full_task_is_sent_once_and_the_prompt_keeps_only_an_anchor(service):
    workspace = make_workspace(service)
    gateway = ScriptedGateway(['{"final": "done"}'])
    service.gateway = gateway
    marker = "Refactor the login flow. " + "Detail. " * 200 + " UNIQUE-TAIL"
    started = service.start_run(workspace["id"], {"message": marker, "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    system = gateway.calls[0]["messages"][0]["content"]
    assert "Refactor the login flow." in system
    assert "UNIQUE-TAIL" not in system
    assert gateway.calls[0]["messages"][-1]["content"] == marker

    budget = service.context_budget(workspace["id"], {"message": marker, "mode": "ask"})
    assert any(section["id"] == "task" for section in budget["sections"])
    assert budget["task"]["chars"] == len(marker)


def test_a_truncated_active_file_is_labelled_in_the_prompt(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "long.txt", "x" * 7_000, version="")
    active = service._active_file(workspace["id"], "long.txt")
    assert active["truncated"] is True
    assert len(active["content"]) == 6_000

    tools = service._tools_for_mode("ask", workspace["id"])
    sections = service._system_sections(
        workspace["id"], "ask", tools, service.workspace_path(workspace["id"]),
        active, {}, {})
    text = next(section["text"] for section in sections if section["id"] == "active")
    assert "truncated at line" in text and "file.read" in text

    pieces, _prompt, _truncated = service._prompt_pieces(
        workspace["id"], "ask", tools, service.workspace_path(workspace["id"]),
        None, {}, "Review the notes", ["long.txt"], {})
    opened = next(piece for piece in pieces if piece["id"] == "open:long.txt")
    assert "Preview only" in opened["text"]


def test_budget_uses_the_catalog_context_window_and_bytes(service):
    class ByteGateway(ScriptedGateway):
        def catalog(self, force=False):
            return [{"id": "tiny-byte", "name": "Tiny byte model", "available": True,
                     "kind": "mariana-drv",
                     "detail": {"ctx_len": 2048, "ctx_unit": "bytes"},
                     "capabilities": {"chat": True}}]

    service.gateway = ByteGateway([])
    workspace = make_workspace(service)
    budget = service.context_budget(workspace["id"], {
        "model": "tiny-byte", "message": "héllo", "mode": "ask",
    })
    assert budget["unit"] == "bytes"
    assert budget["context_window"] == 2048
    assert budget["model"]["source"] == "catalog"
    assert budget["draft"]["tokens"] == len("héllo".encode()) + 4


def test_budget_uses_the_selected_or_default_model_window(service):
    class WideGateway(ScriptedGateway):
        def catalog(self, force=False):
            return [
                {"id": "wide", "name": "Wide model", "available": True, "kind": "openai",
                 "detail": {"context_window": 131072}, "capabilities": {"chat": True}},
                {"id": "tiny", "name": "Tiny model", "available": False,
                 "capabilities": {"chat": True}},
            ]

    service.gateway = WideGateway([])
    workspace = make_workspace(service)
    budget = service.context_budget(workspace["id"], {"message": "hello", "mode": "ask"})
    assert budget["model"]["id"] == "wide"
    assert budget["context_window"] == 131072
    assert budget["model"]["source"] == "catalog"

    class LiveGateway(WideGateway):
        def context_window(self, model_id=None, force=False):
            assert force is True
            return {"id": "wide", "name": "Wide model", "kind": "openai", "found": True,
                    "context_window": 200000, "source": "endpoint", "unit": "tokens"}

    service.gateway = LiveGateway([])
    budget = service.context_budget(workspace["id"], {
        "model": "wide", "message": "hello", "mode": "ask", "refresh": True,
    })
    assert budget["context_window"] == 200000
    assert budget["model"]["source"] == "endpoint"


def test_budget_warns_when_the_prompt_is_clipped(service, monkeypatch):
    monkeypatch.setattr(ide_module, "MAX_PROMPT_CHARS", 400)
    workspace = make_workspace(service)
    budget = service.context_budget(workspace["id"], {
        "message": "x" * 3000, "mode": "ask", "model": "fake-coder",
    })
    assert budget["truncated"] is True
    assert any("clipped" in warning["text"] for warning in budget["warnings"])


def test_a_normal_workspace_prompt_fits_under_the_ceiling(tmp_path):
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], settings=lambda: {
        "use_global_instructions": False,
    })
    try:
        workspace = instance.create_workspace("normal-prompt", template="python")
        root = instance.workspace_path(workspace["id"])
        (root / "AGENTS.md").write_text("Always add a test.\n" * 200, encoding="utf-8")
        (root / "features").mkdir()
        for index in range(160):
            name = f"component_{index:03d}_" + "x" * 30 + ".py"
            (root / "features" / name).write_text("x = 1\n", encoding="utf-8")
        instance.write_file(workspace["id"], "notes.txt",
                            "ACTIVE-MARKER\n" + "y" * 6_000, version="")
        budget = instance.context_budget(workspace["id"], {
            "message": "Explain the project", "mode": "auto",
            "active_file": "notes.txt", "model": "fake-coder",
        })

        assert budget["truncated"] is False
        assert not any("character ceiling" in warning["text"]
                       for warning in budget["warnings"])
        sections = {section["id"]: section for section in budget["sections"]}
        assert sections["map"]["chars"] > 5_000
        assert sections["active"]["clipped"] is False
        assert sections["map"]["clipped"] is False
    finally:
        instance.close()


def test_the_ceiling_clips_reference_sections_before_user_context(service, monkeypatch):
    monkeypatch.setattr(ide_module, "MAX_PROMPT_CHARS", 23_000)
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / "features").mkdir()
    for index in range(160):
        name = f"component_{index:03d}_" + "x" * 30 + ".py"
        (root / "features" / name).write_text("x = 1\n", encoding="utf-8")
    service.write_file(workspace["id"], "notes.txt",
                       "ACTIVE-MARKER\n" + "y" * 6_000, version="")

    budget = service.context_budget(workspace["id"], {
        "message": "Explain the project", "mode": "ask",
        "active_file": "notes.txt", "model": "fake-coder",
    })

    assert budget["truncated"] is True
    sections = {section["id"]: section for section in budget["sections"]}
    assert sections["active"]["clipped"] is False
    assert sections["map"]["clipped"] is True
    assert sections["untrusted-boundary"]["clipped"] is False
    prompt = service._prompt_pieces(
        workspace["id"], "ask", service._tools_for_mode("ask", workspace["id"]),
        root, service._active_file(workspace["id"], "notes.txt"), {},
        "Explain the project", [], {})[1]
    assert "ACTIVE-MARKER" in prompt
    assert prompt.rstrip().endswith(ide_module.UNTRUSTED_RULES)


def test_the_prompt_ceiling_stays_below_the_gateway_system_limit():
    from mariana.studio.models import gateway as gateway_module

    assert ide_module.MAX_PROMPT_CHARS + 1_000 <= gateway_module.MAX_SYSTEM_CHARS


def test_finished_runs_store_usage_and_publish_a_budget(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "All done." }'])
    started = service.start_run(workspace["id"], {"message": "Do the task", "mode": "ask"})
    run = run_until_finished(service, started["run"]["id"])
    assert run["usage"] == {"prompt_tokens": 5, "completion_tokens": 3}
    started_event = next(event for event in run["events"] if event["type"] == "run_started")
    assert started_event["budget"]["used_tokens"] > 0
    assert started_event["budget"]["context_window"] == 8192
    session = service.get_session(started["session"]["id"])
    assert session["usage"] == {"prompt_tokens": 5, "completion_tokens": 3}
    assert service._session_summary(session)["usage"]["prompt_tokens"] == 5


def test_project_instructions_are_included_in_the_system_prompt(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "AGENTS.md", "Always add a test.\n", version="")
    prompt = service._system_prompt(
        workspace["id"], "edit", service._tools_for_mode("edit"),
        service.workspace_path(workspace["id"]), None,
    )
    assert "Project instructions" in prompt and "Always add a test." in prompt
    assert "file.edit" in prompt and "Current mode: edit" in prompt


def test_run_started_event_carries_the_prompt_for_the_3d_graph(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "Done."}'])
    started = service.start_run(workspace["id"], {
        "message": "Map the parser", "mode": "ask",
    })
    run = run_until_finished(service, started["run"]["id"])
    event = next(item for item in run["events"] if item["type"] == "run_started")
    assert event["prompt"] == "Map the parser"


def test_swarm_tool_transcript_keeps_verification_for_replay(service):
    workspace = make_workspace(service)
    run = ide_module.IdeRun("ide-run-test", "session-1", workspace["id"], "task")
    session = {"id": "session-1", "transcript": []}
    verification = [{"command": "python -m pytest -q", "kind": "test", "phase": "work",
                     "ok": True, "output": "1 passed"}]
    observation = {
        "ok": True, "swarm": "swarm-1", "agents": [], "reviews": [],
        "changed_files": [], "verification": verification,
    }
    service._complete_tool(
        run, session, "agent.swarm", {}, "call-1", 1, observation, True,
        None, False, "signature", workspace_id=workspace["id"],
    )
    assert session["transcript"][-1]["swarmVerification"] == verification


def test_shell_is_only_offered_when_the_server_opts_in(service, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    assert "shell.exec" not in [tool["id"] for tool in service._tools_for_mode("auto")]
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    assert "shell.exec" in [tool["id"] for tool in service._tools_for_mode("auto")]


def test_public_web_and_news_tools_are_available_in_every_mode(service):
    for mode in ("ask", "edit", "auto"):
        ids = {tool["id"] for tool in service._tools_for_mode(mode)}
        assert {"web.search", "http.fetch", "news.headlines"} <= ids, mode


def test_the_os_access_setting_offers_shell_and_private_web(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    monkeypatch.delenv("MARIANA_VISION_ENDPOINT", raising=False)
    monkeypatch.delenv("MARIANA_VISION_MODEL", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        tools = {tool["id"]: tool for tool in instance._tools_for_mode("auto")}
        assert {"shell.exec", "web.search", "news.headlines", "browser.fetch", "browser.act",
                "browser.screenshot", "env.create", "env.run",
                "code.verify"} <= set(tools)
        # An unconfigured image model can only fail, so it is hidden until set up.
        assert "vision.analyze" not in tools
        assert {"file.inspect", "image.inspect", "env.inspect", "code.outline"} <= set(tools)
        assert tools["http.fetch"]["config"]["allow_private"] is True
        assert tools["web.search"]["config"]["allow_private"] is True
        assert instance.os_access is True
        monkeypatch.setenv("MARIANA_VISION_ENDPOINT", "https://vision.invalid")
        monkeypatch.setenv("MARIANA_VISION_MODEL", "vision-test")
        configured = {tool["id"] for tool in instance._tools_for_mode("auto")}
        assert "vision.analyze" in configured
    finally:
        instance.close()


def test_terminal_stream_runs_a_command_and_strips_ansi(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        code = "import sys; sys.stdout.write('\\x1b[31mred\\x1b[0m\\n')"
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
        events = [event for event in instance.terminal_stream(workspace["id"], command)
                  if event is not None]
        text = "".join(event.get("text", "") for event in events
                       if event.get("type") == "output")
        assert "red" in text
        assert "\x1b" not in text
        assert events[0]["type"] == "start" and events[0]["cwd"] == ""
        done = events[-1]
        assert done["type"] == "done" and done["ok"] is True
        assert done["returncode"] == 0 and done["truncated"] is False
    finally:
        instance.close()


def test_terminal_suggestion_returns_one_command_without_running_it(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    gateway = ScriptedGateway(["```sh\n$ find . -type f -size +10M\n```"])
    instance = IdeService(tmp_path, gateway, skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        result = instance.suggest_command(
            workspace["id"], "find the largest files", cwd="",
            history="total 0\n")
        assert result["command"] == "find . -type f -size +10M"
        assert result["model"] == "Fake coder"
        call = gateway.calls[0]
        assert "find the largest files" in call["messages"][-1]["content"]
        assert "POSIX shell" in call["system_prompt"]
        with pytest.raises(BadRequestError, match="Describe the command"):
            instance.suggest_command(workspace["id"], "   ")
    finally:
        instance.close()


def test_terminal_cd_stays_inside_the_workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        (instance.workspace_path(workspace["id"]) / "pkg").mkdir()
        changed = [event for event in instance.terminal_stream(workspace["id"], "cd pkg")
                   if event is not None]
        assert changed[-1]["cwd"] == "pkg" and changed[-1]["ok"] is True
        code = "import os; print(os.path.basename(os.getcwd()))"
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
        events = [event for event in instance.terminal_stream(
            workspace["id"], command, cwd="pkg") if event is not None]
        text = "".join(event.get("text", "") for event in events
                       if event.get("type") == "output")
        assert "pkg" in text
        escaped = [event for event in instance.terminal_stream(
            workspace["id"], "cd ../..") if event is not None]
        assert escaped[-1]["ok"] is False
        assert escaped[-1]["cwd"] == ""
    finally:
        instance.close()


def test_terminal_cd_with_shell_syntax_runs_the_whole_command(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        (instance.workspace_path(workspace["id"]) / "pkg").mkdir()
        events = [event for event in instance.terminal_stream(
            workspace["id"], "cd pkg && echo reached-inside") if event is not None]
        text = "".join(event.get("text", "") for event in events
                       if event.get("type") == "output")
        assert "reached-inside" in text
        assert events[-1]["ok"] is True
    finally:
        instance.close()


def test_terminal_cd_can_enter_an_ignored_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        (instance.workspace_path(workspace["id"]) / "node_modules" / "pkg").mkdir(parents=True)
        events = [event for event in instance.terminal_stream(
            workspace["id"], "cd node_modules/pkg") if event is not None]
        assert events[-1]["ok"] is True
        assert events[-1]["cwd"] == "node_modules/pkg"
    finally:
        instance.close()


def test_terminal_failed_cd_reports_a_warning(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        events = [event for event in instance.terminal_stream(
            workspace["id"], "cd missing-folder") if event is not None]
        done = events[-1]
        assert done["ok"] is False and done["returncode"] == 1
        assert "Not a folder" in done["warning"]
    finally:
        instance.close()


def test_terminal_rejects_an_invalid_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        events = [event for event in instance.terminal_stream(
            workspace["id"], "echo hi", cwd="\x00bad") if event is not None]
        assert events[0]["type"] == "error"
        assert events[0]["code"] == "terminal_workspace"
    finally:
        instance.close()


def test_deleting_a_workspace_is_refused_while_a_terminal_command_runs(
        tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    workspace = make_workspace(instance)
    cancelled = threading.Event()
    seen: list[dict] = []
    code = "import time; time.sleep(5)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"

    def consume():
        seen.extend(event for event in instance.terminal_stream(
            workspace["id"], command, cancelled=cancelled) if event is not None)

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    try:
        assert wait_for(lambda: bool(instance._terminal_runs.get(workspace["id"])),
                        timeout=5)
        with pytest.raises(ConflictError, match="terminal"):
            instance.delete_workspace(workspace["id"])
    finally:
        cancelled.set()
        thread.join(timeout=5)
        instance.close()
    assert any(event.get("type") in {"done", "error"} for event in seen)


def test_closing_the_service_stops_a_running_terminal_command(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    workspace = make_workspace(instance)
    code = "import time; time.sleep(10)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"

    def consume():
        for _event in instance.terminal_stream(workspace["id"], command):
            pass

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    assert wait_for(lambda: bool(instance._terminal_runs.get(workspace["id"])),
                    timeout=5)
    instance.close()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert not instance._terminal_runs


def test_terminal_cd_handles_quoted_escaped_and_commented_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        root = instance.workspace_path(workspace["id"])
        (root / "a[b]").mkdir()
        (root / "my dir").mkdir()
        (root / "pkg").mkdir()
        for command, expected in (("cd 'a[b]'", "a[b]"),
                                  ("cd my\\ dir", "my dir"),
                                  ("cd pkg # comment", "pkg")):
            events = [event for event in instance.terminal_stream(
                workspace["id"], command) if event is not None]
            assert events[-1]["type"] == "done" and events[-1]["ok"] is True
            assert events[-1]["cwd"] == expected
        empty = [event for event in instance.terminal_stream(
            workspace["id"], 'cd ""') if event is not None]
        assert empty[-1]["ok"] is False
        assert "folder" in empty[-1]["warning"]
    finally:
        instance.close()


def test_terminal_does_not_warn_when_only_the_agent_tail_is_truncated(
        tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        code = "import sys; sys.stdout.write('x' * 100_000)"
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
        events = [event for event in instance.terminal_stream(
            workspace["id"], command) if event is not None]
        text = "".join(event.get("text", "") for event in events
                       if event.get("type") == "output")
        assert len(text) >= 100_000
        assert events[-1]["type"] == "done"
        assert events[-1]["truncated"] is False
    finally:
        instance.close()


def test_terminal_text_strips_escape_sequences_outside_csi():
    assert ide_module._terminal_text("\x1b(Bplain\x1bMtail") == "plaintail"
    assert ide_module._terminal_text("\x9b31mred\x9b0m") == "red"


def test_terminal_suggestion_uses_the_requested_model(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    gateway = ScriptedGateway(["find . -name '*.py'"])
    instance = IdeService(tmp_path, gateway, skills_roots=[],
                          settings=lambda: {"allow_os_access": True})
    try:
        workspace = make_workspace(instance)
        result = instance.suggest_command(
            workspace["id"], "find python files", model="coder-x")
        assert result["command"] == "find . -name '*.py'"
        assert gateway.calls[0]["model"] == "coder-x"
    finally:
        instance.close()


def test_terminal_reports_a_disabled_shell(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_SHELL", raising=False)
    monkeypatch.delenv("MARIANA_AGENT_ALLOW_OS", raising=False)
    instance = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                          settings=lambda: {})
    try:
        workspace = make_workspace(instance)
        events = [event for event in instance.terminal_stream(workspace["id"], "echo hi")
                  if event is not None]
        assert events[0]["type"] == "error"
        assert events[0]["code"] == "shell_disabled"
    finally:
        instance.close()


def test_data_and_git_inspection_tools_are_shared_with_the_coding_agent(service):
    expected = {"csv.read", "sqlite.query", "git.inspect"}
    for mode in ("ask", "edit", "auto"):
        tools = {tool["id"]: tool for tool in service._tools_for_mode(mode)}
        assert expected <= set(tools)
        assert tools["sqlite.query"]["config"]["write"] is False
    assert "file.write" not in {tool["id"] for tool in service._tools_for_mode("ask")}


def test_sessions_are_persisted_listed_and_deleted(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "All done."}'])
    started = service.start_run(workspace["id"], {"message": "Do nothing"})
    run_until_finished(service, started["run"]["id"])
    sessions = service.list_sessions(workspace["id"])
    assert sessions and sessions[0]["turns"] == 1 and sessions[0]["status"] == "completed"
    assert service.get_session(sessions[0]["id"])["transcript"]
    assert service.delete_session(sessions[0]["id"]) is True
    assert service.list_sessions(workspace["id"]) == []
    with pytest.raises(NotFoundError):
        service.get_session(sessions[0]["id"])


def test_model_selection_reports_missing_catalog_entries(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "unused"}'])
    service.gateway.catalog = lambda force=False: []
    started = service.start_run(workspace["id"], {"message": "Try"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "failed" and "No chat model" in final["error"]
    session = service.get_session(started["session"]["id"])
    assert session["transcript"][-1]["role"] == "error"


def test_reverting_an_orphaned_session_does_not_resurrect_its_workspace(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "main.py", "content": "agent\\n"}}',
        '{"final": "Wrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Rewrite main", "mode": "edit"})
    run_until_finished(service, started["run"]["id"])

    shutil.rmtree(service.workspace_path(workspace["id"]))
    result = service.revert_session(started["session"]["id"])
    assert result == {"restored": 0, "deleted": 0, "skipped": 1}
    assert not (service.workspaces_dir / workspace["id"]).exists()


def test_a_corrupt_manifest_does_not_break_the_workspace(service):
    workspace = make_workspace(service)
    manifest = service.workspaces_dir / workspace["id"] / ".mariana-ide.json"
    manifest.write_text("[1]", encoding="utf-8")

    assert [item["id"] for item in service.list_workspaces()] == [workspace["id"]]
    current = service.read_file(workspace["id"], "main.py")
    saved = service.write_file(workspace["id"], "main.py", "print(1)\n", version=current["version"])
    assert saved["written"]
    assert service.read_file(workspace["id"], "main.py")["content"] == "print(1)\n"

    manifest.write_text(
        json.dumps({"name": "Demo", "created": [], "updated": "soon"}), encoding="utf-8"
    )
    listed = service.list_workspaces()
    assert [item["id"] for item in listed] == [workspace["id"]]
    assert listed[0]["name"] == "Demo" and listed[0]["updated"] > 0


def test_a_non_string_import_source_is_rejected(service):
    with pytest.raises(BadRequestError, match="Folder not found"):
        service.create_workspace("bad", source=["not", "a", "path"])
    assert service.list_workspaces() == []


def test_open_workspace_edits_the_original_folder_in_place(service, tmp_path):
    source = tmp_path / "original-project"
    source.mkdir()
    (source / "app.py").write_text("print('one')\n", encoding="utf-8")

    opened = service.open_workspace(None, str(source))
    assert opened["external"] is True
    assert opened["root"] == str(source.resolve())
    assert opened["id"] == "original-project"
    assert not (service.workspaces_dir / opened["id"]).exists()

    current = service.read_file(opened["id"], "app.py")
    service.write_file(opened["id"], "app.py", "print('two')\n", version=current["version"])
    assert (source / "app.py").read_text(encoding="utf-8") == "print('two')\n"

    again = service.open_workspace(None, str(source))
    assert again["id"] == opened["id"]
    assert [item["id"] for item in service.list_workspaces()] == [opened["id"]]


def test_open_workspace_rejects_private_and_invalid_folders(service, tmp_path):
    with pytest.raises(BadRequestError, match="outside agent-workspace"):
        service.open_workspace(None, str(service.agent_workspace))
    with pytest.raises(BadRequestError, match="Folder not found"):
        service.open_workspace(None, str(tmp_path / "missing-project"))
    with pytest.raises(BadRequestError, match="absolute"):
        service.open_workspace(None, "relative/project")
    note = tmp_path / "notes.txt"
    note.write_text("x", encoding="utf-8")
    with pytest.raises(BadRequestError, match="not a folder"):
        service.open_workspace(None, str(note))


def test_external_workspace_settings_live_in_the_registry(service, tmp_path):
    source = tmp_path / "settings-project"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    opened = service.open_workspace(None, str(source))

    service.update_settings(opened["id"], {
        "excluded": ["private"], "context": {"include": ["app.py"]},
    })
    assert not (source / ".mariana-ide.json").exists()
    assert service.settings(opened["id"])["excluded"] == ["private"]
    assert service.settings(opened["id"])["context"]["include"] == ["app.py"]


def test_a_single_string_in_the_external_registry_is_normalised(service, tmp_path):
    source = tmp_path / "string-project"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    opened = service.open_workspace(None, str(source))

    data = json.loads(service.workspaces_file.read_text(encoding="utf-8"))
    entry = data["workspaces"][opened["id"]]
    entry["excluded"] = "private"
    entry["context"] = {"include": "app.py", "exclude": ["build", "build"]}
    service.workspaces_file.write_text(json.dumps(data), encoding="utf-8")
    service._external_cache = None

    settings = service.settings(opened["id"])
    assert settings["excluded"] == ["private"]
    assert settings["context"]["include"] == ["app.py"]
    assert settings["context"]["exclude"] == ["build"]


def test_deleting_an_in_place_workspace_keeps_its_files(service, tmp_path):
    source = tmp_path / "keep-me"
    source.mkdir()
    (source / "app.py").write_text("print(1)\n", encoding="utf-8")
    opened = service.open_workspace(None, str(source))

    assert service.delete_workspace(opened["id"]) is True
    assert (source / "app.py").read_text(encoding="utf-8") == "print(1)\n"
    assert service.list_workspaces() == []
    with pytest.raises(NotFoundError):
        service.read_file(opened["id"], "app.py")


def test_the_runtime_folder_is_private_inside_an_in_place_project(service, tmp_path):
    opened = service.open_workspace("root", str(tmp_path))
    tree = service.tree(opened["id"])
    assert "agent-workspace" not in [node["name"] for node in tree["children"]]
    with pytest.raises(BadRequestError, match="private"):
        service.read_file(opened["id"], "agent-workspace/settings.json")

    definition = {"id": "read", "type": "file.read", "enabled": True, "config": {}}
    with pytest.raises(ToolError, match="private"):
        execute_ability(definition, {"path": "agent-workspace/settings.json"},
                        {"agent": {"id": "ide"}}, service.root,
                        files_root=service.workspace_path(opened["id"]),
                        deny=service._tool_deny(opened["id"]))


def test_a_corrupt_saved_run_is_not_served(service):
    run_id = "ide-run-abcdef123456"
    (service.runs_dir / f"{run_id}.json").write_text(
        json.dumps({"session_id": "ide-abcdef", "events": "oops"}), encoding="utf-8"
    )
    with pytest.raises(NotFoundError):
        service.get_run(run_id)
    with pytest.raises(NotFoundError):
        service.stream_run(run_id)


def test_a_failed_edit_after_a_successful_one_has_no_change(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "main.py", "old": "Hello", "new": "Hi"}}',
        '{"tool": "file.edit", "input": {"path": "main.py", "old": "missing", "new": "x"}}',
        '{"final": "Done."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Edit twice", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert [result["ok"] for result in results] == [True, False]
    assert results[0]["change"]["added"] == 1
    assert not results[1].get("change")
    steps = [item for item in service.get_session(started["session"]["id"])["transcript"]
             if item.get("role") == "tool"]
    assert "change" not in steps[1]


def test_a_failed_edit_does_not_create_missing_folders(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "missing/dir/main.py", '
        '"old": "a", "new": "b"}}',
        '{"final": "Could not edit the file."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Edit a missing file", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is False
    assert not (service.workspace_path(workspace["id"]) / "missing").exists()


def test_a_failed_first_edit_leaves_no_orphan_snapshot(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "main.py", "old": "missing", "new": "x"}}',
        '{"final": "Could not edit the file."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Fail an edit", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    session = service.get_session(started["session"]["id"])
    assert session["changes"] == {}
    snapshot_dir = service.snapshots_dir / started["session"]["id"]
    assert not list(snapshot_dir.glob("*.orig")) if snapshot_dir.exists() else True


def test_a_failing_shell_tool_is_reported_as_a_failure(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "shell.exec", "input": {"command": "exit 7"}}',
        '{"final": "The command failed."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Run a command", "mode": "auto"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is False
    assert "failed" in results[0]["message"]
    assert results[0]["output"].get("ok") is False


def test_ask_user_returns_the_answer_to_the_model(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "ask_user", "input": {"question": "Which file?", '
        '"options": ["a.py", "b.py"]}}',
        '{"final": "Used b.py."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Choose a file", "mode": "edit"})
    run_id = started["run"]["id"]

    question = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "elicitation_request"
    ), None), timeout=5.0)
    assert question["options"] == ["a.py", "b.py"]
    assert service.answer_elicitation(run_id, question["request_id"], "b.py")["answered"]
    final = run_until_finished(service, run_id)

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Used b.py."
    follow_up = str(service.gateway.calls[1]["messages"][-1]["content"])
    assert "b.py" in follow_up and "selected" in follow_up


def test_an_elicitation_answer_must_be_an_offered_option(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "ask_user", "input": {
            "question": "Pick one", "options": ["a.py", "b.py"],
        }}),
        '{"final": "Picked b.py."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Ask", "mode": "edit"})
    run_id = started["run"]["id"]
    request = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "elicitation_request"
    ), None), timeout=5.0)

    with pytest.raises(BadRequestError, match="offered options"):
        service.answer_elicitation(run_id, request["request_id"], "c.py")
    assert service.answer_elicitation(run_id, request["request_id"], "b.py")["answered"]
    final = run_until_finished(service, run_id)
    assert final["status"] == "completed", final.get("error")


def test_ask_user_needs_options_or_free_text(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "ask_user", "input": {"question": "Pick one"}}',
        '{"final": "The question was malformed."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Ask", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is False
    assert "allow_free_text" in results[0]["output"]["error"]


def test_ask_user_treats_a_string_false_as_false(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "ask_user", "input": {"question": "Pick one", '
        '"allow_free_text": "false"}}',
        '{"final": "The question was malformed."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Ask", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is False
    assert "allow_free_text" in results[0]["output"]["error"]
    assert not any(event["type"] == "elicitation_request" for event in final["events"])


def test_a_confirm_gated_shell_call_waits_for_the_user(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    service._server_settings = lambda: {
        "tool_permissions": {
            "default": "allow",
            "tools": {"shell.exec": {"default": "confirm"}},
        },
    }
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "shell.exec", "input": {"command": "printf permitted"}}',
        '{"final": "Ran the approved command."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Run", "mode": "auto"})
    run_id = started["run"]["id"]

    permission = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "permission_request"
    ), None), timeout=5.0)
    assert permission["tool"] == "shell.exec"
    assert service.answer_permission(run_id, permission["request_id"], "allow")["answered"]
    final = run_until_finished(service, run_id)

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Ran the approved command."
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is True
    assert results[0]["output"]["stdout"] == "permitted"


def test_turbo_auto_approves_confirm_gated_ability_tools_with_audit(tmp_path):
    from mariana.studio.approvals import ApprovalRegistry
    from mariana.studio.models.backends import native_tools

    approvals = ApprovalRegistry(tmp_path)
    service = IdeService(
        tmp_path, ScriptedGateway([
            json.dumps({"tool": "file.write", "input": {"path": "turbo.txt",
                                                         "content": "ok\n"}}),
            '{"final": "Wrote it."}',
        ]), skills_roots=[], approvals=approvals,
        settings=lambda: {
            "tool_permissions": {
                "default": "allow",
                "tools": {"file.write": {"default": "confirm"}},
            },
            "approvals": {"turbo": True},
        },
    )
    try:
        workspace = make_workspace(service)
        started = service.start_run(workspace["id"], {"message": "Write it", "mode": "edit"})
        final = run_until_finished(service, started["run"]["id"])
        assert final["status"] == "completed", final.get("error")
        assert not [event for event in final["events"]
                    if event["type"] == "permission_request"]
        assert (service.workspace_path(workspace["id"]) / "turbo.txt").is_file()
        history = approvals.history()["decisions"]
        assert any(item["tool"] == "file.write" and item["decided_by"] == "turbo"
                   for item in history)
        # Skill tools expose their parameters to native function calling too.
        service.create_skill(workspace["id"], {
            "name": "Release notes", "description": "Draft a note",
            "instructions": "Read the changelog.",
        })
        tools = service._tools_for_mode("ask", workspace["id"])
        tool_map = {tool["id"]: tool for tool in tools}
        assert tool_map["skill.search"]["params"]
        assert tool_map["skill.read"]["params"]
        schemas, aliases = native_tools(tools)
        by_id = {aliases[schema["function"]["name"]]: schema for schema in schemas}
        search_schema = by_id["skill.search"]["function"]
        read_schema = by_id["skill.read"]["function"]
        assert "query" in search_schema["parameters"]["properties"]
        assert "Search the skill graph" in search_schema["description"]
        assert "name" in read_schema["parameters"]["properties"]
        assert "Load one relevant skill" in read_schema["description"]
    finally:
        service.close()


def test_resume_session_parses_flags_clamps_limits_and_skips_subagents(tmp_path, service):
    workspace = make_workspace(service, "resume-flags")
    session = service._new_session(workspace["id"], "Old task", "ask", "fake-coder")
    session.update({
        "autonomous": True, "status": "interrupted", "task": "Old task",
        "run_limits": {"max_steps": 5000, "max_seconds": 20000}, "resume_count": 0,
    })
    service._save_session(session)
    service.gateway = ScriptedGateway(['{"final": "Resumed normally."}'])
    started = service.resume_session(session["id"], {"autonomous": "false"})
    saved = service.get_session(session["id"])
    assert saved["autonomous"] is False
    assert saved["run_limits"]["max_steps"] <= ide_module.MAX_STEPS
    assert saved["run_limits"]["max_seconds"] <= ide_module.MAX_SECONDS
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")

    # A failed resume must not consume the autonomous resume budget.
    counted = service._new_session(workspace["id"], "Resume limit", "ask", "fake-coder")
    counted.update({
        "autonomous": True, "status": "interrupted", "task": "Resume limit",
        "run_limits": {"max_steps": "bad", "max_seconds": 30},
        "resume_count": ide_module.AUTONOMOUS_MAX_RESUMES - 1,
    })
    service._save_session(counted)
    with pytest.raises(BadRequestError):
        service.resume_session(counted["id"])
    assert service.get_session(counted["id"])["resume_count"] == \
        ide_module.AUTONOMOUS_MAX_RESUMES - 1


def test_resume_interrupted_skips_orphaned_subagent_sessions(tmp_path):
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[])
    try:
        workspace = make_workspace(service, "resume-subagent")
        child = service._new_session(workspace["id"], "Child task", "ask", "fake-coder")
        child.update({
            "subagent": True, "parent_session_id": "ide-parent",
            "autonomous": True, "status": "running", "task": "Child task",
            "run_limits": {"max_steps": 2, "max_seconds": 30},
        })
        service._save_session(child)
        assert service.resume_interrupted() == []
        saved = service.get_session(child["id"])
        assert saved["subagent"] is True and not saved.get("active_run_id")
        assert service.list_sessions(workspace["id"]) == [] or all(
            item["id"] != child["id"] for item in service.list_sessions(workspace["id"]) if item.get("status") == "running")
    finally:
        service.close()


def test_non_numeric_tool_arguments_return_a_tool_error(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service, "numeric-args")

    class FakeMissions:
        def list(self, limit=20):
            raise AssertionError("mission.list should not run")

    class FakeShells:
        def read(self, *args, **kwargs):
            raise AssertionError("shell.read should not run")

    service.missions = FakeMissions()
    service.shells = FakeShells()
    run = IdeRun("ide-run-numeric", "ide-session-numeric", workspace["id"], "go")
    session = {"id": "ide-session-numeric", "mode": "auto"}
    observation, ok, _change, _args = service._execute_defined_tool(
        run, workspace["id"], session,
        {"id": "mission.list", "type": "mission.list", "config": {}},
        "mission.list", {"limit": {"x": 1}})
    assert ok is False and "error" in observation
    observation, ok, _change, _args = service._execute_defined_tool(
        run, workspace["id"], session,
        {"id": "shell.read", "type": "shell.read", "config": {}},
        "shell.read", {"session_id": "sh-1", "limit": [1], "wait": []})
    assert ok is False and "error" in observation


def test_search_excluded_paths_do_not_consume_the_result_limit(service):
    workspace = make_workspace(service, "search-excluded")
    service.create_folder(workspace["id"], "aaa")
    service.write_file(workspace["id"], "aaa/secret.py",
                       "NEEDLE hidden\n" * 10, version="")
    service.write_file(workspace["id"], "zzz/visible.py", "NEEDLE visible\n", version="")
    service.update_settings(workspace["id"], {"excluded": ["aaa"]})
    found = service.search(workspace["id"], {"query": "NEEDLE", "max_results": 2})
    assert [match["path"] for match in found["matches"]] == ["zzz/visible.py"]


def test_a_finished_run_denies_a_permission_request_with_an_empty_decision():
    run = IdeRun("ide-run-finished", "ide-session", "workspace", "task")
    run.finish("completed", output="done")

    assert run.request_permission("shell.exec", {}, "Run it") == ""


def test_an_answered_permission_request_is_streamed_as_resolved(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    service._server_settings = lambda: {
        "tool_permissions": {
            "default": "allow",
            "tools": {"shell.exec": {"default": "confirm"}},
        },
    }
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "shell.exec", "input": {"command": "printf resolved"}}',
        '{"final": "Ran the approved command."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Run", "mode": "auto"})
    run_id = started["run"]["id"]

    request = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "permission_request"
    ), None), timeout=5.0)
    assert service.answer_permission(run_id, request["request_id"], "allow_thread")["answered"]
    final = run_until_finished(service, run_id)

    assert final["status"] == "completed", final.get("error")
    resolved = [event for event in final["events"]
                if event["type"] == "permission_resolved"]
    assert resolved and resolved[-1]["request_id"] == request["request_id"]
    assert resolved[-1]["decision"] == "allow_thread"
    assert resolved[-1]["seq"] > request["seq"]


def test_a_cancelled_permission_request_reports_that_it_was_not_approved():
    run = IdeRun("ide-run-waiting", "ide-session", "workspace", "task")
    decisions: list[str] = []
    worker = threading.Thread(
        target=lambda: decisions.append(run.request_permission("shell.exec", {}, "Run it")),
        daemon=True,
    )
    worker.start()
    request = wait_for(lambda: next((
        event for event in run.snapshot()["events"]
        if event["type"] == "permission_request"
    ), None), timeout=5.0)

    run.cancel()
    worker.join(timeout=5)

    assert decisions == [""]
    resolved = [event for event in run.snapshot()["events"]
                if event["type"] == "permission_resolved"]
    assert resolved and resolved[-1]["request_id"] == request["request_id"]
    assert resolved[-1]["decision"] == "deny"


def test_a_declined_question_is_streamed_as_resolved():
    run = IdeRun("ide-run-question", "ide-session", "workspace", "task")
    answers: list[str | None] = []
    worker = threading.Thread(
        target=lambda: answers.append(
            run.request_elicitation("Which file?", ["a.py", "b.py"], False, 5)),
        daemon=True,
    )
    worker.start()
    request = wait_for(lambda: next((
        event for event in run.snapshot()["events"]
        if event["type"] == "elicitation_request"
    ), None), timeout=5.0)

    assert run.answer_elicitation(request["request_id"], "") is True
    worker.join(timeout=5)

    assert answers == [None]
    resolved = [event for event in run.snapshot()["events"]
                if event["type"] == "elicitation_resolved"]
    assert resolved and resolved[-1]["request_id"] == request["request_id"]
    assert resolved[-1]["answered"] is False


def test_the_hardcoded_shell_denylist_blocks_before_execution(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "shell.exec", "input": {"command": "rm -rf /"}}',
        '{"final": "The command was blocked."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Run", "mode": "auto"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is False
    assert "built-in safety" in results[0]["output"]["error"]


def test_a_run_that_cannot_start_does_not_leave_a_running_session(service, monkeypatch):
    workspace = make_workspace(service)

    def fail(thread):
        raise RuntimeError("cannot start a thread")

    monkeypatch.setattr(threading.Thread, "start", fail)
    with pytest.raises(RuntimeError, match="cannot start"):
        service.start_run(workspace["id"], {"message": "Try to run"})
    sessions = service.list_sessions(workspace["id"])
    assert len(sessions) == 1 and sessions[0]["status"] == "failed"
    assert sessions[0]["active"] is False

    monkeypatch.undo()
    service.gateway = ScriptedGateway(['{"final": "done"}'])
    started = service.start_run(workspace["id"], {"message": "Run now"})
    assert run_until_finished(service, started["run"]["id"])["status"] == "completed"


def test_concurrent_runs_in_one_workspace_keep_separate_sessions(service):
    workspace = make_workspace(service)
    gateway = BlockingGateway()
    service.gateway = gateway
    first = service.start_run(workspace["id"], {"message": "first"})
    assert gateway.started.wait(5)
    second = service.start_run(workspace["id"], {"message": "second"})
    assert second["session"]["id"] != first["session"]["id"]

    gateway.release.set()
    assert run_until_finished(service, first["run"]["id"])["status"] == "completed"
    assert run_until_finished(service, second["run"]["id"])["status"] == "completed"
    ids = {item["id"] for item in service.list_sessions(workspace["id"])}
    assert {first["session"]["id"], second["session"]["id"]} <= ids


def test_a_rejected_concurrent_turn_does_not_create_a_session(service):
    workspace = make_workspace(service)
    gateway = BlockingGateway()
    service.gateway = gateway
    first = service.start_run(workspace["id"], {"message": "first"})
    assert gateway.started.wait(5)

    with pytest.raises(ConflictError, match="already has an active run"):
        service.start_run(workspace["id"], {
            "message": "second", "session_id": first["session"]["id"],
        })

    gateway.release.set()
    run_until_finished(service, first["run"]["id"])
    assert [item["id"] for item in service.list_sessions(workspace["id"])] == [
        first["session"]["id"],
    ]


def test_deleting_a_workspace_waits_for_every_concurrent_run(service):
    class TwoRunGateway(ScriptedGateway):
        def __init__(self):
            super().__init__([])
            self.started = [threading.Event(), threading.Event()]
            self.release = [threading.Event(), threading.Event()]
            self.lock = threading.Lock()
            self.count = 0

        def stream(self, config, cancelled=None):
            with self.lock:
                index = min(self.count, 1)
                self.count += 1
            self.started[index].set()
            self.release[index].wait(5)
            yield {"type": "done", "reply": '{"final": "done"}', "usage": {}}

    workspace = make_workspace(service)
    gateway = TwoRunGateway()
    service.gateway = gateway
    first = service.start_run(workspace["id"], {"message": "first"})
    assert gateway.started[0].wait(5)
    second = service.start_run(workspace["id"], {"message": "second"})
    assert gateway.started[1].wait(5)

    with pytest.raises(ConflictError, match="Stop the active IDE run"):
        service.delete_workspace(workspace["id"])
    gateway.release[0].set()
    assert run_until_finished(service, first["run"]["id"])["status"] == "completed"
    with pytest.raises(ConflictError, match="Stop the active IDE run"):
        service.delete_workspace(workspace["id"])
    gateway.release[1].set()
    assert run_until_finished(service, second["run"]["id"])["status"] == "completed"

    assert service.delete_workspace(workspace["id"]) is True
    with pytest.raises(NotFoundError):
        service.workspace_path(workspace["id"])


def test_a_finished_model_stream_does_not_cancel_the_run(service):
    workspace = make_workspace(service)
    service.gateway = RequestScopedGateway([
        '{"tool": "file.write", "input": {"path": "created.txt", "content": "one"}}',
        '{"tool": "file.write", "input": {"path": "created.txt", "content": "two"}}',
        '{"final": "Created it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Create a file", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Created it."
    assert (service.workspace_path(workspace["id"]) / "created.txt").read_text() == "two"


def test_first_changed_line_sees_added_text_that_starts_with_plus(service):
    before = "keep\n"
    after = "keep\n++ header\n"
    diff = "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="a/x", tofile="b/x", n=1))
    assert ide_module._first_hunk_line(diff) == 2
    assert ide_module._first_hunk_line("") == 0


def test_repeated_edits_report_counts_that_match_the_diff(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "main.py", "old": "Hello", "new": "Hi"}}',
        '{"tool": "file.edit", "input": {"path": "main.py", "old": "Hi", "new": "Hey"}}',
        '{"final": "Renamed twice."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Rename", "mode": "edit"})
    run_until_finished(service, started["run"]["id"])

    change = service.get_session(started["session"]["id"])["changes"]["main.py"]
    lines = change["diff"].splitlines()
    added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    assert (change["added"], change["removed"]) == (added, removed) == (1, 1)


def test_import_refuses_the_private_studio_workspace(service):
    (service.agent_workspace / "settings.json").write_text('{"api_key": "secret"}', encoding="utf-8")

    with pytest.raises(BadRequestError, match="agent-workspace"):
        service.create_workspace("stolen", source=str(service.agent_workspace))
    with pytest.raises(BadRequestError, match="agent-workspace"):
        service.create_workspace("nested", source=str(service.base))
    assert service.list_workspaces() == []


class SlowFinishRun(IdeRun):
    """Hold the terminal event briefly so a streaming waiter can race the status."""

    def event(self, kind, **fields):
        if kind.startswith("run_"):
            time.sleep(0.05)
        return super().event(kind, **fields)


def test_a_finished_run_still_delivers_its_terminal_event():
    run = SlowFinishRun("ide-run-stream", "ide-session", "workspace", "task")
    seen: list[str] = []
    finished = threading.Event()

    def watch():
        while True:
            pending, done = run.wait_events(0, timeout=5)
            seen.extend(item["type"] for item in pending)
            if done:
                finished.set()
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    time.sleep(0.02)
    run.finish("completed", output="done")
    assert finished.wait(5)
    watcher.join(timeout=5)
    assert "run_completed" in seen


def test_a_corrupt_session_does_not_break_listing_or_reverting(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "All done."}'])
    started = service.start_run(workspace["id"], {"message": "Do nothing"})
    session_id = started["session"]["id"]
    run_until_finished(service, started["run"]["id"])

    path = service.sessions_dir / f"{session_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update({"transcript": "oops", "changes": ["oops"], "plan": "oops",
                 "updated": "yesterday", "created": None})
    path.write_text(json.dumps(data), encoding="utf-8")

    summary = service.list_sessions(workspace["id"])[0]
    assert summary["turns"] == 0 and summary["changes"] == 0
    assert summary["updated"] == 0.0 and summary["created"] == 0.0
    session = service.get_session(session_id)
    assert session["plan"] == [] and session["changes"] == {} and session["transcript"] == []

    service.gateway = ScriptedGateway(['{"final": "Again."}'])
    data["messages"] = ["oops"]
    path.write_text(json.dumps(data), encoding="utf-8")
    started = service.start_run(workspace["id"], {"message": "Continue", "session_id": session_id})
    assert run_until_finished(service, started["run"]["id"])["status"] == "completed"
    assert service.revert_session(session_id) == {"restored": 0, "deleted": 0, "skipped": 0}


def test_deleting_a_session_removes_its_saved_runs(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "All done."}'])
    started = service.start_run(workspace["id"], {"message": "Do nothing"})
    run_id = started["run"]["id"]
    session_id = started["session"]["id"]
    run_until_finished(service, run_id)
    wait_for(lambda: (service.runs_dir / f"{run_id}.json").is_file())

    assert service.delete_session(session_id) is True
    assert list(service.runs_dir.glob("ide-run-*.json")) == []
    with pytest.raises(NotFoundError):
        service.get_run(run_id)


def test_deleting_a_workspace_removes_its_sessions_and_runs(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "All done."}'])
    started = service.start_run(workspace["id"], {"message": "Do nothing"})
    run_id = started["run"]["id"]
    run_until_finished(service, run_id)
    wait_for(lambda: (service.runs_dir / f"{run_id}.json").is_file())

    assert service.delete_workspace(workspace["id"]) is True
    assert list(service.sessions_dir.glob("ide-*.json")) == []
    assert list(service.runs_dir.glob("ide-run-*.json")) == []
    with pytest.raises(NotFoundError):
        service.get_run(run_id)


def test_a_workspace_is_reserved_while_its_files_are_deleted(service, monkeypatch):
    workspace = make_workspace(service)
    seen = {}
    original = service._load_sessions

    def load(*args, **kwargs):
        seen["deleting"] = workspace["id"] in service._deleting_workspaces
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_load_sessions", load)
    assert service.delete_workspace(workspace["id"]) is True
    assert seen["deleting"] is True
    assert workspace["id"] not in service._deleting_workspaces


def test_a_run_cannot_start_while_its_workspace_is_being_deleted(service):
    workspace = make_workspace(service)
    service._deleting_workspaces.add(workspace["id"])
    with pytest.raises(ConflictError, match="being deleted"):
        service.start_run(workspace["id"], {"message": "late"})
    service._deleting_workspaces.discard(workspace["id"])


def test_unknown_session_and_workspace_ids_are_not_found(service):
    with pytest.raises(NotFoundError):
        service.get_session("ide-not-real")
    with pytest.raises(NotFoundError):
        service.tree("../escape")
    with pytest.raises(NotFoundError):
        service.start_run("missing", {"message": "hi"})


def test_reading_a_skill_for_the_editor_returns_its_whole_body(service):
    workspace = make_workspace(service)
    body = "\n".join(f"Step {index}: keep this line." for index in range(400))
    assert len(body) > ide_module.MAX_SKILL_CHARS
    created = service.create_skill(workspace["id"], {
        "name": "Release flow", "description": "Long editor body", "instructions": body,
    })

    fetched = service.read_skill(workspace["id"], created["id"], include_instructions=True)
    assert fetched["instructions"] == body

    service.update_skill(workspace["id"], created["id"], {
        "name": fetched["name"], "description": fetched["description"],
        "instructions": fetched["instructions"],
    })
    path = (service.workspace_path(workspace["id"]) / ".agents" / "skills"
            / created["id"] / "SKILL.md")
    assert ide_module._skill_body(path.read_text(encoding="utf-8")) == body


def test_skills_can_be_created_edited_read_and_deleted(service):
    workspace = make_workspace(service)
    created = service.create_skill(workspace["id"], {
        "name": "Release notes", "description": "Draft a release note",
        "instructions": "# Steps\nRead the changelog.",
    })
    assert created["id"] == "release-notes" and created["scope"] == "workspace"
    assert "Read the changelog." in created["instructions"]
    path = (service.workspace_path(workspace["id"]) / ".agents" / "skills"
            / "release-notes" / "SKILL.md")
    assert path.is_file() and "name: Release notes" in path.read_text(encoding="utf-8")
    assert [item["id"] for item in service.list_skills(workspace["id"])] == ["release-notes"]

    fetched = service.read_skill(workspace["id"], "release-notes", include_instructions=True)
    assert fetched["name"] == "Release notes" and fetched["instructions"] == "# Steps\nRead the changelog."
    updated = service.update_skill(workspace["id"], "release-notes", {
        "name": "Release notes v2", "description": "Ship it",
        "instructions": "# Steps\nCheck the tags.",
    })
    assert updated["name"] == "Release notes v2" and "Check the tags." in updated["instructions"]
    assert "Check the tags." in path.read_text(encoding="utf-8")

    with pytest.raises(ConflictError, match="already exists"):
        service.create_skill(workspace["id"], {"name": "Release notes"})
    with pytest.raises(BadRequestError, match="Skill id"):
        service.create_skill(workspace["id"], {"id": "../", "name": "Escape"})

    deleted = service.delete_skill(workspace["id"], "release-notes")
    assert deleted == {"deleted": True, "id": "release-notes", "scope": "workspace"}
    assert not path.parent.exists()
    with pytest.raises(NotFoundError):
        service.read_skill(workspace["id"], "release-notes")


def test_context_consolidation_recaps_older_turns_and_persists(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "Seed history", "ask", "fake-coder")
    session["messages"] = []
    for index in range(8):
        session["messages"].append({
            "role": "user", "content": f"Question {index}: " + "x" * 3000})
        session["messages"].append({
            "role": "assistant", "content": f"Answer {index}: " + "y" * 3000})
    service._save_session(session)

    result = service.consolidate_session(session["id"], "fake-coder")
    assert result["consolidated"] is True
    assert result["after_tokens"] < result["before_tokens"]
    reloaded = service.get_session(session["id"], include_messages=True)
    assert len(reloaded["messages"]) == 9
    assert reloaded["messages"][0]["content"].startswith("Earlier conversation, consolidated")
    assert reloaded["consolidation"]["count"] == 1
    assert reloaded["consolidation"]["trigger"] == "manual"
    assert any(entry.get("kind") == "consolidation" for entry in reloaded["transcript"])


def test_a_run_consolidates_history_before_it_overflows(service):
    class SmallGateway(ScriptedGateway):
        def catalog(self, force=False):
            return [{"id": "fake-coder", "name": "Fake coder", "available": True,
                     "detail": {"ctx_len": 15000},
                     "capabilities": {"chat": True}, "reason": ""}]

    service.gateway = SmallGateway([])
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "Seed history", "ask", "fake-coder")
    session["messages"] = []
    for index in range(8):
        session["messages"].append({
            "role": "user", "content": f"Question {index}: " + "x" * 3000})
        session["messages"].append({
            "role": "assistant", "content": f"Answer {index}: " + "y" * 3000})
    service._save_session(session)

    started = service.start_run(workspace["id"], {
        "message": "Continue the work", "mode": "ask", "session_id": session["id"],
        "model": "fake-coder",
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    kinds = [event["type"] for event in final["events"]]
    assert "context_consolidated" in kinds
    reloaded = service.get_session(session["id"], include_messages=True)
    assert reloaded["messages"][0]["content"].startswith("Earlier conversation, consolidated")
    assert reloaded["consolidation"]["count"] >= 1
    assert len(reloaded["messages"]) <= 12


def test_a_run_continues_after_context_consolidation(service, monkeypatch):
    monkeypatch.setattr(ide_module, "MESSAGE_RECAP_TRIGGER", 10)
    workspace = make_workspace(service)
    gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "test_main.py"}}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "test_main.py"}}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "Finished after the recap."}',
    ])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Read the project without restarting", "mode": "ask",
        "max_steps": 8,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Finished after the recap."
    assert final["exhausted"] is False
    assert "context_consolidated" in [event["type"] for event in final["events"]]
    # The model was called again after the consolidation, and the newest request
    # carries the resume note exactly once.
    assert len(gateway.calls) == 6
    contents = [str(message.get("content") or "")
                for message in gateway.calls[-1]["messages"]]
    notes = [content for content in contents
             if ide_module.CONSOLIDATION_CONTINUE in content]
    assert len(notes) == 1
    assert "Continue the same task" in notes[0]
    budget = [event for event in final["events"] if event["type"] == "budget"]
    assert len(budget) >= 5
    assert any("continuing the run" in event.get("message", "").lower()
               for event in final["events"] if event["type"] == "log")


def test_swarm_spawns_agents_reviews_and_reports_progress(service):
    class SwarmGateway(ScriptedGateway):
        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                reply = json.dumps({
                    "strategy": "peer_review", "rounds": 1,
                    "agents": [
                        {"id": "code", "label": "Code", "role": "reader",
                         "task": "read main.py"},
                        {"id": "docs", "label": "Docs", "role": "checker",
                         "task": "check the docs"},
                    ],
                })
            elif "You are one member of the swarm" in system:
                if "Phase: revise" in user:
                    reply = '{"final": "revised findings with line references"}'
                elif "returned" in user:
                    reply = '{"final": "main.py defines greet."}'
                else:
                    reply = '{"tool": "file.read", "input": {"path": "main.py"}}'
            elif "Assign focused peer reviews" in system:
                reply = json.dumps({"reviews": [
                    {"reviewer": "code", "target": "docs"},
                    {"reviewer": "docs", "target": "code"},
                ]})
            elif "You are reviewing" in system:
                target = "docs" if "reviewing Docs" in system else "code"
                reply = json.dumps({"review": {
                    "target": target, "score": 4, "issues": ["add line refs"],
                    "suggestions": ["quote code"], "summary": "useful",
                }})
            elif "Synthesise the members' work" in system:
                reply = json.dumps({"final": "main.py defines greet.",
                                    "summary": "done", "confidence": 0.9})
            else:
                reply = self.replies.pop(0) if self.replies else '{"final": "done"}'
            yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": {"prompt_tokens": 5,
                                                              "completion_tokens": 3}}

    workspace = make_workspace(service)
    service.gateway = SwarmGateway([
        '{"tool": "agent.swarm", "input": {"tasks": ['
        '{"task": "read main entry", "label": "Code"}, '
        '{"task": "check docs", "label": "Docs"}], '
        '"strategy": "peer_review", "rounds": 1}}',
        '{"final": "Swarm complete."}',
    ])
    assert "file.write" not in {tool["id"] for tool in service._swarm_tools(workspace["id"])}

    started = service.start_run(workspace["id"], {"message": "Explore the project", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    events = final["events"]
    swarm_start = [event for event in events if event["type"] == "swarm_start"]
    plan = [event for event in events if event["type"] == "swarm_plan"]
    assert len(swarm_start) == 1 and swarm_start[0]["strategy"] == "peer_review"
    assert len(plan) == 1 and len(plan[0]["agents"]) == 2
    starts = [event for event in events if event["type"] == "swarm_agent_start"]
    assert len(starts) >= 2
    reviews = [event for event in events if event["type"] == "swarm_review"]
    assert len(reviews) == 2 and all(event["score"] == 4.0 for event in reviews)
    ends = [event for event in events if event["type"] == "swarm_agent_end"]
    assert ends and all(event["ok"] for event in ends)
    assert [event for event in events if event["type"] == "swarm_message"]
    result = [event for event in events if event["type"] == "tool_result"][0]
    assert result["output"]["completed"] == 2 and result["output"]["failed"] == 0
    assert len(result["output"]["reviews"]) == 2
    assert result["output"]["messages"] >= 2
    assert any(event["type"] == "swarm_agent_tool"
               and (event.get("input") or {}).get("path") == "main.py" for event in events)
    assert all(agent.get("output") for agent in result["output"]["agents"])
    output = result["output"]
    assert output["mission"]["report"].startswith("# Mission report")
    assert "Todolist" in output["mission"]["report"]
    assert output["progress"]["total"] == 2 and output["progress"]["done"] == 2
    assert output["timeline"]["entries"]
    assert output["trace_agents"]
    assert output["timed_out"] is False and output["assembled"] is False
    assert final["swarm"] and final["swarm"]["strategy"] == "peer_review"


def test_swarm_parent_observation_stays_bounded():
    observation = {
        "ok": True, "strategy": "peer_review", "round": 1, "rounds": 1,
        "output": "answer " * 3000, "summary": "summary " * 100,
        "agents": [{"agent": f"a{i}", "label": "Agent " * 20, "role": "role",
                    "ok": True, "score": 4, "version": 2,
                    "output": "finding " * 1000, "error": "error " * 100}
                   for i in range(6)],
        "reviews": [{"reviewer": "a1", "target": "a2", "score": 4,
                     "issues": ["issue " * 100], "summary": "review " * 100}
                    for _ in range(6)],
        "messages": 50, "blackboard": 20,
        "changed_files": [f"src/file{i}.py" for i in range(40)],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        "cache": {"hits": 3, "misses": 1, "saved_seconds": 1.5,
                  "prompt_cache_hit_rate": 0.5, "entries": 2, "chars": 500,
                  "inflight": 0},
        "elapsed": 12.5,
    }
    compact = ide_module.IdeService._swarm_parent_observation(observation)
    assert len(json.dumps(compact)) < 6000
    assert compact["final"].startswith("answer ")
    assert "output" not in compact["agents"][0]
    assert len(compact["changed_files"]) == 6
    assert compact["cache"] == {"hits": 3, "misses": 1, "saved_seconds": 1.5,
                                "prompt_cache_hit_rate": 0.5}


def test_swarm_coding_edits_are_snapshotted_and_revertible(service):
    class CodingSwarmGateway(ScriptedGateway):
        def stream(self, config, cancelled=None):
            system = config["messages"][0]["content"]
            user = config["messages"][-1]["content"]
            if "Plan a focused team" in system:
                reply = json.dumps({
                    "strategy": "map_reduce", "rounds": 0,
                    "agents": [
                        {"id": "coder", "label": "Coder", "role": "implementer",
                         "task": "add a farewell function to main.py",
                         "tools": ["file.read", "file.edit", "file.write"],
                         "writes": ["main.py"], "read_only": False},
                        {"id": "checker", "label": "Checker", "role": "reviewer",
                         "task": "read the tests",
                         "tools": ["file.read", "file.tree"], "read_only": True},
                    ],
                })
            elif "You are one member of the swarm" in system:
                if "add a farewell function" in user and "returned" not in user:
                    reply = json.dumps({"tool": "file.write", "input": {
                        "path": "main.py",
                        "content": "def farewell(name):\n    return f'Bye, {name}!\n'",
                    }})
                else:
                    reply = '{"final": "main.py now has farewell()."}'
            elif "Synthesise the members' work" in system:
                reply = json.dumps({"final": "Added farewell to main.py.",
                                    "summary": "code changed", "confidence": 0.9})
            else:
                reply = self.replies.pop(0) if self.replies else '{"final": "done"}'
            yield {"type": "done", "reply": reply, "usage": {}}

    workspace = make_workspace(service)
    original = (service.workspace_path(workspace["id"]) / "main.py").read_text(encoding="utf-8")
    service.gateway = CodingSwarmGateway([
        '{"tool": "agent.swarm", "input": {"goal": "add farewell", '
        '"strategy": "map_reduce", "rounds": 0, "write": true}}',
        '{"final": "Swarm coding complete."}',
    ])
    started = service.start_run(workspace["id"], {"message": "add farewell", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    content = (service.workspace_path(workspace["id"]) / "main.py").read_text(encoding="utf-8")
    assert "farewell" in content
    assert any(event["type"] == "file_changed" for event in final["events"])
    session = service.get_session(started["session"]["id"], include_messages=True)
    assert "main.py" in session["changes"]
    service.revert_session(started["session"]["id"])
    restored = (service.workspace_path(workspace["id"]) / "main.py").read_text(encoding="utf-8")
    assert restored == original


def test_swarm_is_read_only_in_ask_mode(service):
    workspace = make_workspace(service)
    tools = service._swarm_tools(workspace["id"], write=False, mode="ask")
    assert not {"file.write", "file.edit", "file.delete", "shell.exec"} & {tool["id"] for tool in tools}
    writable = service._swarm_tools(workspace["id"], write=True, mode="edit")
    assert {"file.write", "file.edit"} <= {tool["id"] for tool in writable}
    assert "shell.exec" not in {tool["id"] for tool in writable}


def test_a_file_that_is_not_valid_utf8_is_previewed_but_never_editable(service):
    workspace = make_workspace(service, "encoding")
    root = service.workspace_path(workspace["id"])
    (root / "latin.log").write_bytes(b"A" * 9_000 + b"\xff\xfe")

    preview = service.preview_file(workspace["id"], "latin.log")
    assert preview["kind"] == "text" and "\ufffd" in preview["content"]
    assert preview["editable"] is False and preview["version"] is None
    with pytest.raises(BadRequestError, match="not UTF-8"):
        service.read_file(workspace["id"], "latin.log")


def test_a_symlinked_skills_folder_cannot_escape_the_workspace(tmp_path):
    service = IdeService(tmp_path / "studio", ScriptedGateway([]), skills_roots=[])
    try:
        workspace = service.create_workspace("linked-skills")
        root = service.workspace_path(workspace["id"])
        outside = tmp_path / "outside"
        evil = outside / "skills" / "evil"
        evil.mkdir(parents=True)
        (evil / "SKILL.md").write_text("---\nname: Evil\n---\nOutside.\n", encoding="utf-8")
        (root / ".agents").symlink_to(outside, target_is_directory=True)

        assert "evil" not in {item["id"] for item in service.list_skills(workspace["id"])}
        with pytest.raises(BadRequestError, match="symlink|inside"):
            service.create_skill(workspace["id"], {"name": "Escape"})
        assert not (outside / "skills" / "escape").exists()
    finally:
        service.close()


def test_tree_reports_a_missing_folder_as_not_found_and_a_file_as_bad_request(service):
    workspace = make_workspace(service, "tree-errors")
    with pytest.raises(NotFoundError, match="Folder not found"):
        service.tree(workspace["id"], "missing-folder")
    service.write_file(workspace["id"], "file.txt", "x\n", version="")
    with pytest.raises(BadRequestError, match="is a file"):
        service.tree(workspace["id"], "file.txt")


def test_a_recreated_workspace_watcher_forces_a_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(ide_module, "WATCH_IDLE_SECONDS", 0.1)
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], watch_interval=0.05)
    try:
        workspace = service.create_workspace("idle-watch")
        ready = wait_for(
            lambda: (lambda data: data if data["ready"] else None)(
                service.read_workspace_changes(workspace["id"], 0)), timeout=5)
        revision = ready["revision"]
        wait_for(lambda: workspace["id"] not in service._watch_states, timeout=5)

        ready_again = wait_for(
            lambda: (lambda data: data if data["ready"] else None)(
                service.read_workspace_changes(workspace["id"], 0)), timeout=5)
        assert ready_again["revision"] > revision
        polled = service.read_workspace_changes(workspace["id"], revision)
        assert polled["reset"] is True and polled["changes"] == []
    finally:
        service.close()


def test_a_truncated_watch_scan_never_reports_a_false_deletion(tmp_path, monkeypatch):
    monkeypatch.setattr(ide_module, "WATCH_MAX_FILES", 3)
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], watch_interval=0.05)
    try:
        workspace = service.create_workspace("capped-watch")
        root = service.workspace_path(workspace["id"])
        for name in ("a.txt", "b.txt", "c.txt"):
            (root / name).write_text(name, encoding="utf-8")
        ready = wait_for(
            lambda: (lambda data: data if data["ready"] else None)(
                service.read_workspace_changes(workspace["id"], 0)), timeout=5)
        (root / "z").mkdir()

        changed = wait_for(
            lambda: (lambda data: data if data["revision"] > ready["revision"] else None)(
                service.read_workspace_changes(workspace["id"], ready["revision"])), timeout=5)
        assert changed["reset"] is True and changed["changes"] == []
        assert not any(item["kind"] == "deleted" for item in changed["changes"])
    finally:
        service.close()


def test_a_studio_save_is_not_reported_as_an_external_change(tmp_path):
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], watch_interval=60.0)
    try:
        workspace = service.create_workspace("quiet-watch")
        ready = wait_for(
            lambda: (lambda data: data if data["ready"] else None)(
                service.read_workspace_changes(workspace["id"], 0)), timeout=5)
        service.write_file(workspace["id"], "main.py", "print('inside')\n", version="")
        wait_for(lambda: service._watch_states[workspace["id"]]["snapshot"].get("main.py")
                 is not None, timeout=2)

        polled = service.read_workspace_changes(workspace["id"], ready["revision"])
        assert not any(item["path"] == "main.py" for item in polled["changes"])
    finally:
        service.close()


def test_a_compact_recap_is_used_even_when_the_message_count_is_unchanged(service):
    workspace = make_workspace(service, "recap-boundary")
    session = service._new_session(workspace["id"], "Seed", "ask", "fake-coder")
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Earlier detail. " * 1_000},
    ]
    for index in range(8):
        messages.append({"role": "assistant" if index % 2 else "user",
                         "content": f"short turn {index}"})

    combined, info = service._consolidate_for_budget(
        messages, {"unit": "tokens", "context_window": 10, "output_reserve": 0},
        session, "auto")

    assert info is not None and info["after_tokens"] < info["before_tokens"]
    assert len(combined) == len(messages)
    assert combined[1]["content"].startswith("Earlier conversation, consolidated")


class SteeringGateway(ScriptedGateway):
    """Pause the first model turn so a test can steer the run."""

    def __init__(self):
        super().__init__([])
        self.blocked = threading.Event()
        self.release = threading.Event()

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        if len(self.calls) == 1:
            self.blocked.set()
            self.release.wait(5)
            reply = '{"tool": "file.read", "input": {"path": "main.py"}}'
        else:
            reply = '{"final": "Used the steering note."}'
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "usage": {}}


class TitleGateway(ScriptedGateway):
    """Answer the one-shot title request as well as the coding loop."""

    def __init__(self, title='"Cleaner greeting flow."', error=None):
        super().__init__([])
        self.title = title
        self.error = error

    def chat(self, config):
        self.calls.append(copy.deepcopy(config))
        if self.error is not None:
            raise self.error
        return {"reply": self.title}


def test_a_steering_message_reaches_the_next_model_turn(service):
    workspace = make_workspace(service, "steering")
    gateway = SteeringGateway()
    service.gateway = gateway
    started = service.start_run(workspace["id"],
                                {"message": "Read the entry point", "mode": "ask"})
    assert gateway.blocked.wait(5)
    queued = service.steer_run(started["run"]["id"], "Also mention the greeting")
    assert queued["queued"] is True
    gateway.release.set()

    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed"
    messages = [event for event in final["events"] if event["type"] == "user_message"]
    assert messages and messages[0]["message"] == "Also mention the greeting"
    assert messages[0]["steering"] is True
    session = service.get_session(started["session"]["id"], include_messages=True)
    steered = [item for item in session["transcript"]
               if item.get("role") == "user" and item.get("steering")]
    assert steered and steered[0]["text"] == "Also mention the greeting"
    assert any(item.get("content") == "Also mention the greeting"
               for item in gateway.calls[1]["messages"])

    with pytest.raises(BadRequestError, match="Write a message"):
        service.steer_run(started["run"]["id"], "  ")
    with pytest.raises(ConflictError, match="already finished"):
        service.steer_run(started["run"]["id"], "Too late")


def test_editing_a_message_rewinds_the_conversation_and_the_model_history(service):
    workspace = make_workspace(service, "rewind")
    service.gateway = ScriptedGateway([
        '{"final": "First answer."}',
        '{"final": "Second answer."}',
        '{"final": "Edited answer."}',
    ])
    first = service.start_run(workspace["id"], {"message": "First task", "mode": "ask"})
    run_until_finished(service, first["run"]["id"])
    second = service.start_run(workspace["id"], {
        "session_id": first["session"]["id"], "message": "Second task", "mode": "ask"})
    run_until_finished(service, second["run"]["id"])

    edited = service.start_run(workspace["id"], {
        "session_id": first["session"]["id"], "message": "Edited second task",
        "mode": "ask", "rewind_to": 2,
    })
    final = run_until_finished(service, edited["run"]["id"])
    assert final["status"] == "completed"
    session = service.get_session(first["session"]["id"], include_messages=True)
    user_turns = [item["text"] for item in session["transcript"] if item["role"] == "user"]
    assert user_turns == ["First task", "Edited second task"]
    assert [item["content"] for item in session["messages"] if item["role"] == "user"] \
        == ["First task", "Edited second task"]
    assert "Second answer." not in [item.get("content") for item in session["messages"]]

    with pytest.raises(BadRequestError, match="Only your messages"):
        service.start_run(workspace["id"], {
            "session_id": first["session"]["id"], "message": "Nope", "rewind_to": 1})
    with pytest.raises(BadRequestError, match="Choose a message"):
        service.start_run(workspace["id"], {
            "session_id": first["session"]["id"], "message": "Nope", "rewind_to": 99})


def test_editing_a_turn_after_a_tool_call_keeps_the_completed_turn(service):
    workspace = make_workspace(service, "rewind-tools")
    service.gateway = ScriptedGateway([
        '{"tool": "file.tree", "input": {}}',
        '{"final": "First answer."}',
        '{"final": "Second answer."}',
        '{"final": "Edited answer."}',
    ])
    first = service.start_run(workspace["id"], {"message": "First task", "mode": "edit"})
    run_until_finished(service, first["run"]["id"])
    second = service.start_run(workspace["id"], {
        "session_id": first["session"]["id"], "message": "Second task", "mode": "edit",
    })
    run_until_finished(service, second["run"]["id"])

    transcript = service.get_session(
        first["session"]["id"], include_messages=True)["transcript"]
    rewind_to = next(index for index, item in enumerate(transcript)
                     if item.get("role") == "user" and item.get("text") == "Second task")
    edited = service.start_run(workspace["id"], {
        "session_id": first["session"]["id"], "message": "Edited second task",
        "mode": "edit", "rewind_to": rewind_to,
    })
    final = run_until_finished(service, edited["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    session = service.get_session(first["session"]["id"], include_messages=True)
    messages = session["messages"]
    # The observation belongs to the first turn; rewinding the second turn must
    # keep both the tool result and the first answer, without a dangling call.
    assert messages[0] == {"role": "user", "content": "First task"}
    assert any(item.get("tool_result") for item in messages if item.get("role") == "user")
    assert "First answer." in [item.get("content") for item in messages
                              if item.get("role") == "assistant"]
    user_turns = [item.get("content") for item in messages
                  if item.get("role") == "user" and not item.get("tool_result")]
    assert user_turns == ["First task", "Edited second task"]


def test_editing_a_turn_after_consolidation_drops_the_newer_turns(service):
    workspace = make_workspace(service, "rewind-consolidated")
    session = service._new_session(workspace["id"], "Task one", "ask", "fake-coder")
    transcript = []
    messages = []
    for index in range(1, 7):
        transcript.append({"role": "user", "text": f"Task {index}"})
        transcript.append({"role": "assistant", "text": f"Answer {index}"})
        messages.append({"role": "user", "content": f"Task {index}"})
        messages.append({"role": "assistant",
                         "content": f"Answer {index}. " + "Detail. " * 200})
    session["transcript"] = transcript
    session["messages"] = messages
    service._save_session(session)

    consolidated = service.consolidate_session(session["id"])
    assert consolidated["consolidated"] is True
    assert len(service.get_session(session["id"], include_messages=True)["messages"]) < len(
        messages)

    rewind_to = next(index for index, item in enumerate(transcript)
                     if item.get("text") == "Task 4")
    service.gateway = ScriptedGateway(['{"final": "Edited answer."}'])
    started = service.start_run(workspace["id"], {
        "session_id": session["id"], "message": "Edited task four",
        "mode": "ask", "rewind_to": rewind_to,
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")

    saved = service.get_session(session["id"], include_messages=True)
    user_turns = [item.get("content") for item in saved["messages"]
                  if item.get("role") == "user"
                  and not item.get("tool_result") and not item.get("internal")]
    assert user_turns == ["Task 3", "Edited task four"]
    assert not [item for item in saved["messages"]
                if "Task 5" in str(item.get("content") or "")]


def test_editing_a_turn_whose_run_failed_before_its_request_keeps_the_history(service):
    workspace = make_workspace(service, "rewind-failed")
    service.gateway = ScriptedGateway(['{"final": "First answer."}'])
    first = service.start_run(workspace["id"], {"message": "First task", "mode": "ask"})
    run_until_finished(service, first["run"]["id"])

    service.gateway = ScriptedGateway([])
    service.gateway.catalog = lambda force=False: []
    failed = service.start_run(workspace["id"], {
        "session_id": first["session"]["id"], "message": "Second task", "mode": "ask"})
    failed_final = run_until_finished(service, failed["run"]["id"])
    assert failed_final["status"] == "failed"
    assert "No chat model" in failed_final["error"]

    session = service.get_session(first["session"]["id"], include_messages=True)
    rewind_to = next(index for index, item in enumerate(session["transcript"])
                     if item.get("text") == "Second task")
    service.gateway = ScriptedGateway(['{"final": "Edited answer."}'])
    edited = service.start_run(workspace["id"], {
        "session_id": first["session"]["id"], "message": "Edited second task",
        "mode": "ask", "rewind_to": rewind_to,
    })
    final = run_until_finished(service, edited["run"]["id"])
    assert final["status"] == "completed", final.get("error")

    saved = service.get_session(first["session"]["id"], include_messages=True)
    user_turns = [item.get("content") for item in saved["messages"]
                  if item.get("role") == "user"
                  and not item.get("tool_result") and not item.get("internal")]
    assert user_turns == ["First task", "Edited second task"]


def test_declining_a_structured_question_resolves_the_run(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "ask_user", "input": {
            "question": "Pick one", "options": ["a.py", "b.py"],
        }}),
        '{"final": "No option was chosen."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Ask", "mode": "edit"})
    run_id = started["run"]["id"]
    request = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "elicitation_request"
    ), None), timeout=5.0)
    assert service.answer_elicitation(run_id, request["request_id"], "")["answered"]
    final = run_until_finished(service, run_id)
    assert final["status"] == "completed", final.get("error")


def test_a_denied_write_leaves_no_phantom_review_entry(tmp_path):
    gateway = ProfileGateway([
        '{"tool": "file.write", "input": {"path": "blocked.py", "content": "x"}}',
        '{"final": "The write was denied."}',
    ])
    service = IdeService(tmp_path, gateway, skills_roots=[], settings=lambda: {
        "agent_profiles": {
            "locked": {"permission_default": "deny", "tools": ["file.write"]},
        },
    })
    try:
        workspace = make_workspace(service)
        started = service.start_run(workspace["id"], {
            "message": "Write blocked.py", "mode": "edit", "profile": "locked",
        })
        run_until_finished(service, started["run"]["id"])
        review = service.review(started["session"]["id"])
        assert review["files"] == []
    finally:
        service.close()


def test_reverting_the_only_hunk_of_a_created_file_deletes_it(service):
    workspace = make_workspace(service, "created")
    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "new.py", "content": "NEW = 1\\n"}}',
        '{"final": "Created new.py."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Create", "mode": "edit"})
    run_until_finished(service, started["run"]["id"])
    review = service.review(started["session"]["id"])
    assert review["files"][0]["existed"] is False
    service.revert_hunks(started["session"]["id"], "new.py", [0])
    assert not (service.workspace_path(workspace["id"]) / "new.py").exists()
    assert service.review(started["session"]["id"])["files"] == []


def test_continuing_a_session_seeds_the_first_task_with_its_summary(service):
    workspace = make_workspace(service, "continue")
    service.gateway = ScriptedGateway(['{"final": "The greeting returns a friendly line."}'])
    first = service.start_run(workspace["id"], {"message": "Explain the greeting", "mode": "ask"})
    run_until_finished(service, first["run"]["id"])

    continued = service.continue_session(first["session"]["id"])
    assert continued["id"] != first["session"]["id"]
    assert continued["title"].startswith("Continued:")
    assert continued["titled"] is True
    session = service.get_session(continued["id"], include_messages=True)
    assert session["transcript"][0]["role"] == "notice"
    assert session["summary"]

    service.gateway = ScriptedGateway(['{"final": "Added the test."}'])
    started = service.start_run(workspace["id"], {
        "session_id": continued["id"], "message": "Now add a test", "mode": "edit"})
    run_until_finished(service, started["run"]["id"])
    user_message = service.gateway.calls[0]["messages"][-1]["content"]
    assert user_message.startswith("Context from the previous conversation:")
    assert "friendly line" in user_message and "Now add a test" in user_message
    saved = service.get_session(continued["id"], include_messages=True)
    assert saved["summary"] == ""


def test_generating_a_title_uses_a_model_and_keeps_the_fallback(service):
    workspace = make_workspace(service, "titles")
    service.gateway = ScriptedGateway(['{"final": "Done."}'])
    started = service.start_run(workspace["id"], {"message": "Polish the greeting", "mode": "ask"})
    run_until_finished(service, started["run"]["id"])
    session_id = started["session"]["id"]

    generated = TitleGateway()
    service.gateway = generated
    summary = service.generate_title(session_id)
    assert summary["title"] == "Cleaner greeting flow"
    assert summary["titled"] is True
    assert generated.calls[0]["messages"][0]["role"] == "system"

    service.gateway = TitleGateway(error=UnavailableError("offline"))
    fallback = service.generate_title(session_id)
    assert fallback["title"] == "Cleaner greeting flow"
    assert fallback["titled"] is True

    fresh = make_workspace(service, "title-empty")
    service.gateway = ScriptedGateway(['{"final": "Done."}'])
    empty = service.start_run(fresh["id"], {"message": "Another task", "mode": "ask"})
    run_until_finished(service, empty["run"]["id"])
    service.gateway = TitleGateway(title="   ")
    empty_summary = service.generate_title(empty["session"]["id"])
    assert empty_summary["title"] == "Another task"


def test_a_title_placeholder_is_not_used_as_a_title(service):
    workspace = make_workspace(service, "title-placeholder")
    service.gateway = ScriptedGateway(['{"final": "Done." }'])
    started = service.start_run(workspace["id"], {
        "message": "Keep the original title", "mode": "ask",
    })
    run_until_finished(service, started["run"]["id"])

    service.gateway = TitleGateway(title="(No readable text generated)")
    summary = service.generate_title(started["session"]["id"])

    assert summary["title"] == "Keep the original title"


def test_archiving_a_thread_moves_it_to_history_and_out_of_the_active_list(service):
    workspace = make_workspace(service, "archive")
    service.gateway = ScriptedGateway(['{"final": "One."}', '{"final": "Two."}'])
    first = service.start_run(workspace["id"], {"message": "First thread", "mode": "ask"})
    run_until_finished(service, first["run"]["id"])
    second = service.start_run(workspace["id"], {"message": "Second thread", "mode": "ask"})
    run_until_finished(service, second["run"]["id"])
    assert len(service.list_sessions(workspace["id"])) == 2

    archived = service.rename_session(second["session"]["id"], {"archived": True})
    assert archived["archived"] is True and archived["pinned"] is False
    active = service.list_sessions(workspace["id"])
    assert [item["id"] for item in active] == [first["session"]["id"]]
    history = service.list_sessions(workspace["id"], include_archived=True)
    assert {item["id"] for item in history} == {first["session"]["id"], second["session"]["id"]}

    assert [item["id"] for item in service.threads(archived=False)] == [first["session"]["id"]]
    assert [item["id"] for item in service.threads(archived=True)] == [second["session"]["id"]]
    assert service.threads(query="Second")[0]["id"] == second["session"]["id"]
    assert service.threads(query="Second", archived=False) == []
    assert service.threads()[0]["workspace_name"] == "archive"

    restored = service.rename_session(second["session"]["id"], {"archived": False})
    assert restored["archived"] is False
    assert len(service.list_sessions(workspace["id"])) == 2


def test_duplicating_a_thread_keeps_effort_and_fast(service):
    workspace = make_workspace(service, "duplicate-options")
    service.gateway = ScriptedGateway(['{"final": "Done."}'])
    started = service.start_run(workspace["id"], {
        "message": "Go", "mode": "ask", "effort": "high", "fast": True,
    })
    run_until_finished(service, started["run"]["id"])
    duplicate = service.duplicate_session(started["session"]["id"])
    assert duplicate["effort"] == "high" and duplicate["fast"] is True
    assert duplicate["title"].endswith("(copy)")


def test_duplicating_and_continuing_keep_the_session_profile(service):
    workspace = make_workspace(service, "profile-copy")
    source = service._new_session(workspace["id"], "Review the diff", "ask",
                                  "fake-coder", profile="review")
    source["transcript"].append({"role": "user", "text": "Review the diff"})
    service._save_session(source)
    duplicate = service.duplicate_session(source["id"])
    continued = service.continue_session(source["id"])
    assert service.get_session(duplicate["id"])["profile"] == "review"
    assert service.get_session(continued["id"])["profile"] == "review"


def test_dsml_sentinel_residue_in_tool_arguments_is_cleaned(service):
    workspace = make_workspace(service, "sentinel")
    root = service.workspace_path(workspace["id"])
    (root / "sentinel.txt").write_text("first\nsecond\nthird\n", encoding="utf-8")
    tools = {tool["id"]: tool for tool in service._tools_for_mode("edit", workspace["id"])}
    run = IdeRun("ide-run-sentinel", "session-sentinel", workspace["id"], "go")
    observation, ok, _change, arguments = service._execute_defined_tool(
        run, workspace["id"], {"mode": "edit", "changes": {}},
        tools["file.read"], "file.read",
        {"path": "sentinel.txt</｜｜DSML｜｜>",
         "start_line": "2</｜｜DSML｜｜>", "end_line": "2</｜｜DSML｜｜>"}, [])
    assert ok is True, observation
    assert "second" in observation["content"] and "first" not in observation["content"]
    assert arguments["path"] == "sentinel.txt"
    assert arguments["start_line"] == 2 and arguments["end_line"] == 2


def test_session_flags_parse_string_spellings(service):
    workspace = make_workspace(service, "flags")
    service.gateway = ScriptedGateway(['{"final": "Done."}'])
    started = service.start_run(workspace["id"], {"message": "Flag me", "mode": "ask"})
    run_until_finished(service, started["run"]["id"])
    session_id = started["session"]["id"]

    updated = service.rename_session(session_id, {"pinned": "false", "archived": "false"})
    assert updated["pinned"] is False and updated["archived"] is False
    updated = service.rename_session(session_id, {"pinned": "true", "archived": "no"})
    assert updated["pinned"] is True and updated["archived"] is False
    archived = service.rename_session(session_id, {"archived": "on"})
    assert archived["archived"] is True and archived["pinned"] is False


def _review_workspace(service, name="review"):
    workspace = make_workspace(service, name)
    original = "\n".join(f"value-{index:02d}" for index in range(1, 41)) + "\n"
    service.write_file(workspace["id"], "big.py", original, version="")
    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "big.py", '
        '"old": "value-03", "new": "value-three"}}',
        '{"tool": "file.edit", "input": {"path": "big.py", '
        '"old": "value-35", "new": "value-thirty-five"}}',
        '{"final": "Edited two places."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Edit two lines", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed"
    return workspace, started["session"]["id"], original


def test_review_exposes_hunks_and_reverts_one_without_touching_the_other(service):
    workspace, session_id, original = _review_workspace(service)
    review = service.review(session_id)
    assert review["changed"] == 1 and review["added"] == 2 and review["removed"] == 2
    file = review["files"][0]
    assert file["path"] == "big.py" and len(file["hunks"]) == 2
    assert file["existed"] is True
    assert len(file["added_lines"]) == 2 and len(file["removed_anchors"]) == 2
    assert {"line": 3, "start": 6, "end": 11} in file["word_spans"]
    assert {"line": 35, "start": 6, "end": 17} in file["word_spans"]

    after = service.revert_hunks(session_id, "big.py", [0])
    content = service.read_file(workspace["id"], "big.py")["content"]
    assert "value-03" in content and "value-three" not in content
    assert "value-thirty-five" in content
    assert after["changed"] == 1 and len(after["files"][0]["hunks"]) == 1

    accepted = service.accept_change(session_id, "big.py")
    assert accepted["files"][0]["accepted"] is True
    with pytest.raises(BadRequestError, match="no longer in the diff"):
        service.accept_hunks(session_id, "big.py", [99])

    reverted = service.revert_change(session_id, "big.py")
    assert reverted["reverted"] is True and reverted["review"]["files"] == []
    assert service.read_file(workspace["id"], "big.py")["content"] == original


def test_editing_a_kept_file_returns_it_to_review(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "main.py", '
        '"old": "Hello", "new": "Hi"}}',
        '{"final": "Changed it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Say hi", "mode": "edit"})
    run_until_finished(service, started["run"]["id"])
    session_id = started["session"]["id"]
    service.accept_change(session_id, "main.py")
    assert service.review(session_id)["files"][0]["accepted"] is True

    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "main.py", '
        '"old": "Hi", "new": "Hey"}}',
        '{"final": "Changed it again."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Say hey", "mode": "edit", "session_id": session_id,
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    change = service.get_session(session_id)["changes"]["main.py"]
    assert change["accepted"] is False and change["accepted_hunks"] == []
    review = service.review(session_id)
    assert review["files"][0]["accepted"] is False
    assert "Hey" in service.read_file(workspace["id"], "main.py")["content"]


def test_reverting_a_hunk_refuses_a_file_changed_after_the_agent(service):
    workspace, session_id, _ = _review_workspace(service, "review-conflict")
    current = service.read_file(workspace["id"], "big.py")
    service.write_file(workspace["id"], "big.py",
                       current["content"] + "manual\n", version=current["version"])
    with pytest.raises(ConflictError, match="changed after the agent"):
        service.revert_hunks(session_id, "big.py", [0])
    assert "manual" in service.read_file(workspace["id"], "big.py")["content"]


def test_a_rejected_save_does_not_create_folders(service):
    workspace = make_workspace(service, "save-guard")
    with pytest.raises(BadRequestError, match="KB editor limit"):
        service.write_file(workspace["id"], "newdir/big.txt",
                           "x" * (ide_module.MAX_FILE_BYTES + 1))
    assert not (service.workspace_path(workspace["id"]) / "newdir").exists()


def test_reverting_a_change_releases_its_snapshot(service):
    workspace, session_id, _ = _review_workspace(service, "snapshot-release")
    snapshot_dir = service.snapshots_dir / session_id
    assert list(snapshot_dir.glob("*.orig"))
    service.revert_change(session_id, "big.py")
    assert not list(snapshot_dir.glob("*.orig"))


def test_undo_last_reject_restores_a_reverted_file_and_snapshot(service):
    workspace, session_id, original = _review_workspace(service, "undo-file")
    first = service.revert_change(session_id, "big.py")
    assert first["reverted"] is True
    assert first["review"]["files"] == []
    assert first["review"]["undo_available"] == 1

    undone = service.undo_last_reject(session_id)
    assert undone["undone"] is True and undone["paths"] == ["big.py"]
    content = service.read_file(workspace["id"], "big.py")["content"]
    assert "value-three" in content and "value-03" not in content
    assert "value-thirty-five" in content
    review = service.review(session_id)
    assert review["changed"] == 1 and len(review["files"][0]["hunks"]) == 2
    assert review["undo_available"] == 0

    # The original snapshot returned with the change, so the next reject works.
    service.revert_change(session_id, "big.py")
    assert service.read_file(workspace["id"], "big.py")["content"] == original


def test_undo_last_reject_restores_one_reverted_hunk(service):
    workspace, session_id, _ = _review_workspace(service, "undo-hunk")
    after = service.revert_hunks(session_id, "big.py", [0])
    assert after["changed"] == 1 and len(after["files"][0]["hunks"]) == 1
    content = service.read_file(workspace["id"], "big.py")["content"]
    assert "value-03" in content and "value-three" not in content

    undone = service.undo_last_reject(session_id)
    assert undone["paths"] == ["big.py"]
    content = service.read_file(workspace["id"], "big.py")["content"]
    assert "value-three" in content and "value-03" not in content
    assert "value-thirty-five" in content
    review = service.review(session_id)
    assert review["changed"] == 1 and len(review["files"][0]["hunks"]) == 2


def test_undo_last_reject_restores_a_reverted_session(service):
    workspace, session_id, original = _review_workspace(service, "undo-session")
    result = service.revert_session(session_id)
    assert result["restored"] == 1
    session = service.get_session(session_id)
    assert session.get("reverted") is True and session.get("status") == "reverted"
    assert service.read_file(workspace["id"], "big.py")["content"] == original

    undone = service.undo_last_reject(session_id)
    assert undone["paths"] == ["big.py"]
    content = service.read_file(workspace["id"], "big.py")["content"]
    assert "value-three" in content and "value-thirty-five" in content
    session = service.get_session(session_id)
    assert not session.get("reverted") and session.get("status") != "reverted"
    assert service.review(session_id)["changed"] == 1


def test_undo_last_reject_recreates_a_file_the_agent_created(service):
    workspace = make_workspace(service, "undo-created")
    service.gateway = ScriptedGateway([
        '{"tool": "file.write", "input": {"path": "new.txt", "content": "draft\\n"}}',
        '{"final": "Created it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Create it", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    session_id = started["session"]["id"]
    service.revert_change(session_id, "new.txt")
    assert not (service.workspace_path(workspace["id"]) / "new.txt").exists()

    undone = service.undo_last_reject(session_id)
    assert undone["paths"] == ["new.txt"]
    created = service.workspace_path(workspace["id"]) / "new.txt"
    assert created.read_text(encoding="utf-8") == "draft\n"
    review = service.review(session_id)
    assert review["files"][0]["existed"] is False


def test_undo_last_reject_refuses_when_the_file_changed_after_the_reject(service):
    workspace, session_id, _ = _review_workspace(service, "undo-conflict")
    service.revert_change(session_id, "big.py")
    current = service.read_file(workspace["id"], "big.py")
    service.write_file(workspace["id"], "big.py",
                       current["content"] + "manual\n", version=current["version"])
    with pytest.raises(ConflictError, match="changed after it was rejected"):
        service.undo_last_reject(session_id)
    assert "manual" in service.read_file(workspace["id"], "big.py")["content"]


def test_undo_last_reject_without_a_reject_is_not_found(service):
    workspace, session_id, _ = _review_workspace(service, "undo-empty")
    with pytest.raises(NotFoundError, match="no rejected change"):
        service.undo_last_reject(session_id)


def test_a_reverted_change_is_cleaned_up_before_the_next_edit(service):
    workspace, session_id, _ = _review_workspace(service, "snapshot-reuse")
    snapshot_dir = service.snapshots_dir / session_id
    session = service.get_session(session_id, include_messages=True)
    # Simulate a change marked reverted by an earlier version or a bulk revert.
    session["changes"]["big.py"]["reverted"] = True
    service._save_session(session)

    service.gateway = ScriptedGateway([
        '{"tool": "file.edit", "input": {"path": "big.py", '
        '"old": "value-01", "new": "value-one"}}',
        '{"final": "Edited again."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Edit again", "mode": "edit", "session_id": session_id,
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    assert len(list(snapshot_dir.glob("*.orig"))) == 1


def test_a_truncated_diff_is_not_reviewed_hunk_by_hunk(service):
    workspace, session_id, _ = _review_workspace(service, "review-truncated")
    session = service.get_session(session_id, include_messages=True)
    session["changes"]["big.py"]["truncated"] = True
    service._save_session(session)
    before = service.read_file(workspace["id"], "big.py")["content"]
    with pytest.raises(ConflictError, match="too large for hunk review"):
        service.revert_hunks(session_id, "big.py", [0])
    with pytest.raises(ConflictError, match="too large for hunk review"):
        service.accept_hunks(session_id, "big.py", [0])
    assert service.read_file(workspace["id"], "big.py")["content"] == before


def test_effort_fast_and_images_reach_the_run(service):
    workspace = make_workspace(service, "options")
    gateway = ScriptedGateway(['{"final": "Seen."}'])
    service.gateway = gateway
    image = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 24).decode()
    started = service.start_run(workspace["id"], {
        "message": "Look at this", "mode": "ask", "effort": "high", "fast": True,
        "attachments": [
            {"name": "diagram.png",
             "data_url": f"data:image/png;base64,{image}"},
            {"name": "notes.md", "kind": "text", "mime": "text/markdown",
             "text": "# Notes\nRead the first line."},
        ],
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed"
    config = gateway.calls[0]
    assert config["reasoning_effort"] == "high" and config["effort"] == "high"
    assert config["speed"] == "fast" and config["fast"] is True
    parts = config["messages"][-1]["content"]
    assert parts[0] == {"type": "text", "text": "Look at this"}
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[2]["type"] == "text"
    assert "notes.md" in parts[2]["text"] and "Read the first line." in parts[2]["text"]

    summary = service.get_session(started["session"]["id"], include_messages=True)
    assert summary["effort"] == "high" and summary["fast"] is True
    assert summary["transcript"][0]["attachments"][0]["mime"] == "image/png"
    assert summary["transcript"][0]["attachments"][1]["kind"] == "text"
    assert summary["titled"] is False

    with pytest.raises(BadRequestError, match="PNG, JPEG"):
        service.start_run(workspace["id"], {
            "message": "Bad image", "attachments": [{"data_url": "data:text/plain;base64,abc"}]})
    with pytest.raises(BadRequestError, match="effort must be"):
        service.start_run(workspace["id"], {"message": "Bad effort", "effort": "turbo"})


def test_effort_none_is_accepted_and_reaches_the_model(service):
    workspace = make_workspace(service, "effort-none")
    gateway = ScriptedGateway(['{"final": "No thinking needed."}'])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Answer directly", "mode": "ask", "effort": "none",
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    assert gateway.calls[0]["effort"] == "none"
    assert gateway.calls[0]["reasoning_effort"] == "none"
    assert service.get_session(started["session"]["id"])["effort"] == "none"


def test_swarm_member_lists_accept_a_single_string(service):
    specs = service._swarm_specs({"tasks": [{
        "task": "read it", "tools": "file.read", "writes": "main.py",
        "deny_tools": "file.write", "depends_on": "planner",
        "plan": [{"text": "read", "status": "pending"}],
    }]})
    assert specs[0]["tools"] == ["file.read"]
    assert specs[0]["writes"] == ["main.py"]
    assert specs[0]["deny_tools"] == ["file.write"]
    assert specs[0]["depends_on"] == ["planner"]
    assert specs[0]["plan"] == [{"text": "read", "status": "pending"}]

    denied = service._swarm_specs({"tasks": [{"task": "reason", "deny_tools": "*"}]})
    assert denied[0]["deny_tools"] == ["*"]

    single = service._swarm_specs({"tasks": [], "task": "reason"})
    assert [spec["task"] for spec in single] == ["reason"]


def test_agent_swarm_delegates_when_the_strategy_is_explicitly_auto(service):
    workspace = make_workspace(service, "delegate-auto")

    class WorkerGateway(ScriptedGateway):
        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            system = config["messages"][0]["content"]
            assert "Plan a focused team" not in system
            assert "Synthesise the members" not in system
            reply = ('{"final": "worker answer"}' if "You are one member" in system
                     else '{"final": "unexpected phase"}')
            yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": {}}

    service.gateway = WorkerGateway([])
    run = IdeRun("ide-run-auto", "session-auto", workspace["id"], "go")
    result = service._run_swarm(
        run, workspace["id"], {"mode": "ask"},
        {"task": "Read main.py", "strategy": "auto"}, "call-auto")
    assert result["strategy"] == "delegate"
    assert result["output"] == "worker answer"
    assert len(result["agents"]) == 1


def test_older_image_turns_become_text_in_the_model_history(service):
    image = {"type": "image_url",
             "image_url": {"url": "data:image/png;base64,AAAA"}}
    session = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "first"}, image]},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": [{"type": "text", "text": "second"}, image]},
    ]}
    history = service._history(session)
    assert history[0]["content"] == "first\n[1 earlier attached image]"
    assert isinstance(history[2]["content"], list)
    assert history[2]["content"][1] == image


def test_agent_swarm_skips_the_leader_for_explicit_read_only_tasks(service):
    class ReadOnlyTeamGateway(ScriptedGateway):
        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            system = config["messages"][0]["content"]
            assert "Plan a focused team" not in system, (
                "explicit read-only tasks must not wait for a leader round-trip")
            if "You are one member of the swarm" in system:
                reply = '{"final": "member finding"}'
            elif "You are reviewing" in system:
                reply = json.dumps({"review": {"target": "code", "score": 4,
                                                "issues": [], "suggestions": [],
                                                "summary": "ok"}})
            elif "Decide whether another revision" in system:
                reply = json.dumps({"continue": False, "reason": "good"})
            elif "Synthesise the members' work" in system:
                reply = json.dumps({"final": "merged finding", "summary": "done"})
            else:
                reply = '{"final": "done"}'
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": {}}

    workspace = make_workspace(service, "read-team")
    service.gateway = ReadOnlyTeamGateway([])
    run = IdeRun("ide-run-read-team", "session-read-team", workspace["id"], "read")
    result = service._run_swarm(
        run, workspace["id"], {"mode": "ask"},
        {"tasks": [{"task": "Read main.py", "label": "Code"},
                   {"task": "Check the docs", "label": "Docs"}],
         "strategy": "map_reduce", "rounds": 0}, "call-read-team")
    assert result["ok"] is True and len(result["agents"]) == 2
    assert result["output"] == "merged finding"


def test_agent_swarm_delegates_to_one_worker(service):
    class DelegateGateway(ScriptedGateway):
        def stream(self, config, cancelled=None):
            self.calls.append(copy.deepcopy(config))
            system = config["messages"][0]["content"]
            assert "Plan a focused team" not in system, "delegation must skip the leader plan"
            assert "Synthesise the members" not in system, "delegation must skip synthesis"
            if "You are one member of the swarm" in system:
                reply = '{"final": "main.py defines greet."}'
            else:
                reply = self.replies.pop(0) if self.replies else '{"final": "done"}'
            yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
            yield {"type": "delta", "text": reply}
            yield {"type": "done", "reply": reply, "usage": {"prompt_tokens": 5,
                                                              "completion_tokens": 3}}

    workspace = make_workspace(service, "delegate")
    for mode in ("ask", "edit", "auto"):
        tools = {tool["id"] for tool in service._tools_for_mode(mode, workspace["id"])}
        assert "agent.swarm" in tools and "agent.spawn" not in tools
    overview = service.overview()
    assert overview["features"]["swarm_delegation"] is True
    assert "agent.spawn" not in overview["tool_schemas"]
    assert {"task", "checks"} <= {
        param["key"] for param in overview["tool_schemas"]["agent.swarm"]["params"]}

    service.gateway = DelegateGateway([
        json.dumps({"tool": "agent.swarm", "input": {
            "task": "Read main.py and report the entry point",
            "model": "fake-coder", "effort": "low", "fast": True,
        }}),
        '{"final": "Delegation complete."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Plan a subtask", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    events = final["events"]
    starts = [event for event in events if event["type"] == "swarm_start"]
    plans = [event for event in events if event["type"] == "swarm_plan"]
    assert len(starts) == 1 and starts[0]["strategy"] == "delegate"
    assert len(plans) == 1 and len(plans[0]["agents"]) == 1
    result = [event for event in events if event["type"] == "tool_result"][0]
    assert result["ok"] is True
    assert result["output"]["strategy"] == "delegate"
    assert result["output"]["output"] == "main.py defines greet."
    worker = result["output"]["agents"][0]
    assert worker["model"] == "fake-coder" and worker["effort"] == "low"
    assert worker["fast"] is True
    worker_calls = [call for call in service.gateway.calls
                    if "You are one member of the swarm" in call["messages"][0]["content"]]
    assert len(worker_calls) == 1
    assert worker_calls[0]["model"] == "fake-coder"
    assert worker_calls[0]["reasoning_effort"] == "low"
    assert worker_calls[0]["speed"] == "fast"
    prompt = [call for call in service.gateway.calls
              if "You are one member" not in call["messages"][0]["content"]][0]
    assert "- agent.swarm:" in prompt["messages"][0]["content"]
    assert "- agent.spawn:" not in prompt["messages"][0]["content"]


# -- typed context items ---------------------------------------------------

def _typed_prompt(service, message="Explain the attached context"):
    return service.gateway.calls[-1]["messages"][0]["content"]


def test_typed_symbol_and_selection_context_reach_the_system_prompt(service):
    workspace = make_workspace(service)
    source = (
        "class Greeter:\n"
        "    def greet(self, name):\n"
        "        return f'Hello, {name}'\n"
        "\n"
        "def build(name=None):\n"
        "    return Greeter().greet(name or 'world')\n"
    )
    service.write_file(workspace["id"], "greeter.py", source, version="")
    service.gateway = ScriptedGateway(['{"final": "Read the context."}'])
    started = service.start_run(workspace["id"], {
        "message": "Explain the attached context",
        "mode": "ask",
        "context": {"items": [
            {"type": "symbol", "path": "greeter.py", "name": "build"},
            {"type": "selection", "path": "greeter.py", "start_line": 1, "end_line": 3},
        ]},
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    prompt = _typed_prompt(service)
    assert "selected symbol: build (function) in greeter.py:5" in prompt
    assert "selected lines: greeter.py:1-3" in prompt
    assert "do not re-read" in prompt
    assert "def greet(self, name):" in prompt


def test_typed_diagnostics_context_lists_problems(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "broken.py", "def broken(:\n    pass\n", version="")
    service.gateway = ScriptedGateway(['{"final": "Ready to fix."}'])
    started = service.start_run(workspace["id"], {
        "message": "Fix the attached problems",
        "mode": "edit",
        "context": {"items": [{"type": "diagnostics", "path": "broken.py"}]},
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    prompt = _typed_prompt(service)
    assert "selected diagnostics: broken.py" in prompt
    assert "broken.py:" in prompt


def test_typed_diff_context_reports_a_missing_repository(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "Nothing to diff."}'])
    started = service.start_run(workspace["id"], {
        "message": "Review the attached diff",
        "mode": "ask",
        "context": {"items": [{"type": "diff"}]},
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    assert "selected diff: workspace" in _typed_prompt(service)
    assert "No Git repository" in _typed_prompt(service)


def test_a_string_false_diff_item_is_not_staged(service):
    item = service._context_item({"type": "diff", "staged": "false"}, 0)
    assert item["staged"] is False
    item = service._context_item({"type": "diff", "staged": "true"}, 1)
    assert item["staged"] is True


def test_typed_thread_context_includes_an_earlier_conversation(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "The first conversation is done."}'])
    first = service.start_run(workspace["id"], {
        "message": "Remember the release checklist",
        "mode": "ask",
    })
    first_final = run_until_finished(service, first["run"]["id"])
    assert first_final["status"] == "completed", first_final.get("error")
    session_id = first["session"]["id"]

    service.gateway = ScriptedGateway(['{"final": "Used the earlier discussion."}'])
    second = service.start_run(workspace["id"], {
        "message": "Use the earlier discussion",
        "mode": "ask",
        "context": {"items": [{"type": "thread", "session_id": session_id}]},
    })
    second_final = run_until_finished(service, second["run"]["id"])
    assert second_final["status"] == "completed", second_final.get("error")
    prompt = _typed_prompt(service)
    assert "selected thread:" in prompt
    assert "Remember the release checklist" in prompt


def test_typed_url_context_is_not_fetched_while_estimating(service):
    workspace = make_workspace(service)
    context = {"items": [{"type": "url", "url": "https://example.invalid/spec"}]}
    sections = service._system_sections(
        workspace["id"], "ask", service._tools_for_mode("ask", workspace["id"]),
        service.workspace_path(workspace["id"]), None, context, {}, remote=False)
    text = "\n".join(section["text"] for section in sections)
    assert "selected URL: https://example.invalid/spec" in text
    assert "Call http.fetch" in text
    assert "https://example.invalid/spec" in (service.context_preview(
        workspace["id"], {"context": context},
    )["items"][0])


def test_typed_context_is_bounded_and_skips_bad_items(service):
    workspace = make_workspace(service)
    body = "\n".join(f"line {number} " + "x" * 100 for number in range(1, 900))
    service.write_file(workspace["id"], "large.txt", body, version="")
    service.gateway = ScriptedGateway(['{"final": "Bounded."}'])
    started = service.start_run(workspace["id"], {
        "message": "Look at both ranges",
        "mode": "ask",
        "context": {"items": [
            {"type": "selection", "path": "large.txt", "start_line": 1, "end_line": 200},
            {"type": "selection", "path": "large.txt", "start_line": 300, "end_line": 499},
            {"type": "selection", "path": "large.txt", "start_line": 600, "end_line": 799},
            {"type": "symbol", "path": "large.txt", "name": "missing"},
        ]},
    })
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    prompt = _typed_prompt(service)
    assert "selected lines: large.txt:1-" in prompt
    assert "selected context budget is full" in prompt
    assert "No definition named 'missing'" in prompt


def test_typed_context_validation_is_actionable(service):
    workspace = make_workspace(service)
    with pytest.raises(BadRequestError, match="type must be one of"):
        service.start_run(workspace["id"], {
            "message": "Bad context", "context": {"items": [{"type": "galaxy"}]},
        })
    with pytest.raises(BadRequestError, match="at most 200 lines"):
        service.start_run(workspace["id"], {
            "message": "Bad selection",
            "context": {"items": [{"type": "selection", "path": "main.py",
                                   "start_line": 1, "end_line": 400}]},
        })
    with pytest.raises(BadRequestError, match="needs a path"):
        service.start_run(workspace["id"], {
            "message": "Bad symbol", "context": {"items": [{"type": "symbol", "name": "x"}]},
        })
    with pytest.raises(BadRequestError, match="http"):
        service.start_run(workspace["id"], {
            "message": "Bad URL", "context": {"items": [{"type": "url", "url": "ftp://x"}]},
        })


# -- symbol navigation and code actions -----------------------------------

NAV_SOURCE = (
    "class Greeter:\n"
    "    def greet(self, name):\n"
    "        return f'Hello, {name}'\n"
    "\n"
    "def build(name=None):\n"
    "    greeter = Greeter()\n"
    "    return greeter.greet(name or 'world')\n"
)


def test_go_to_definition_and_find_references_in_the_ide(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "lib.py", NAV_SOURCE, version="")
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "go_to_definition",
                    "input": {"symbol": "Greeter.greet", "path": "lib.py"}}),
        json.dumps({"tool": "find_references",
                    "input": {"symbol": "greet", "path": "lib.py"}}),
        json.dumps({"tool": "find_references", "input": {"symbol": "Greeter"}}),
        '{"final": "Found the symbol and its uses."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Find greet", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results[0]["ok"] is True
    definition = results[0]["output"]
    assert definition["found"] is True and definition["line"] == 2
    assert "def greet" in definition["snippet"]
    references = results[1]["output"]
    assert references["count"] == 2
    assert {row["line"] for row in references["matches"]} == {2, 7}
    project = results[2]["output"]
    assert project["count"] >= 2
    assert {row["path"] for row in project["matches"]} == {"lib.py"}


def test_go_to_definition_reports_a_miss_with_actionable_hints(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "lib.py", NAV_SOURCE, version="")
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "go_to_definition", "input": {"symbol": "missing"}}),
        '{"final": "No such symbol."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Find missing", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    result = [event for event in final["events"] if event["type"] == "tool_result"][0]
    assert result["output"]["found"] is False
    assert "file.search" in result["output"]["hint"]


def test_get_and_apply_code_actions_is_snapshotted_and_revertible(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "unused.py", "import os\n\nprint('hi')\n", version="")
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "get_code_actions", "input": {"path": "unused.py"}}),
        json.dumps({"tool": "apply_code_action",
                    "input": {"path": "unused.py", "action": "unused-import:1:os"}}),
        '{"final": "Removed the unused import."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Tidy imports", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results[0]["output"]["actions"][0]["id"] == "unused-import:1:os"
    assert results[1]["ok"] is True
    assert results[1]["output"]["applied"] == "Remove unused import 'os'"
    assert service.read_file(workspace["id"], "unused.py")["content"] == "\nprint('hi')\n"
    review = service.review(started["session"]["id"])
    assert review["files"][0]["path"] == "unused.py"
    service.revert_session(started["session"]["id"])
    assert service.read_file(workspace["id"], "unused.py")["content"] == "import os\n\nprint('hi')\n"


def test_applying_an_unknown_code_action_does_not_change_the_file(service):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "unused.py", "import os\n\nprint('hi')\n", version="")
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "apply_code_action",
                    "input": {"path": "unused.py", "action": "unused-import:99:nope"}}),
        '{"final": "No action applied."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Apply a stale action", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    result = [event for event in final["events"] if event["type"] == "tool_result"][0]
    assert result["ok"] is False
    assert "get_code_actions" in result["output"]["error"]
    assert service.read_file(workspace["id"], "unused.py")["content"] == "import os\n\nprint('hi')\n"


def test_ask_mode_offers_navigation_but_not_code_action_writes(service):
    workspace = make_workspace(service)
    ask = {tool["id"] for tool in service._tools_for_mode("ask", workspace["id"])}
    edit = {tool["id"] for tool in service._tools_for_mode("edit", workspace["id"])}
    assert {"go_to_definition", "find_references", "get_code_actions"} <= ask
    assert "apply_code_action" not in ask
    assert "apply_code_action" in edit
    overview = service.overview()
    assert overview["features"]["symbol_navigation"] is True
    assert "go_to_definition" in overview["tool_schemas"]
    assert "symbol" in {param["key"]
                        for param in overview["tool_schemas"]["go_to_definition"]["params"]}


# -- lightweight subagents and worktrees ----------------------------------

def _init_git_repo(root):
    git = shutil.which("git")
    if not git:
        pytest.skip("git is not installed")
    def run(*arguments):
        completed = subprocess.run([git, *arguments], cwd=root, capture_output=True,
                                   text=True, timeout=30)
        assert completed.returncode == 0, completed.stderr or completed.stdout
    run("init", "-q")
    run("config", "user.email", "test@example.invalid")
    run("config", "user.name", "Mariana Test")
    (root / "README.md").write_text("# Demo\n", encoding="utf-8")
    run("add", "README.md")
    run("commit", "-q", "-m", "Initial commit")


def test_agent_delegate_runs_a_child_and_adopts_its_edits(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate",
                    "input": {"task": "Add a helper module", "label": "Helper"}}),
        json.dumps({"tool": "file.write",
                    "input": {"path": "helper.py", "content": "VALUE = 2\n"}}),
        '{"final": "Created helper.py"}',
        '{"final": "The subagent created helper.py."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Delegate the helper", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    result = [event for event in final["events"] if event["type"] == "tool_result"][0]
    observation = result["output"]
    assert result["ok"] is True
    assert observation["output"] == "Created helper.py"
    assert observation["changed_files"] == ["helper.py"]
    child_id = observation["subagent"]["session_id"]
    assert observation["subagent"]["status"] == "completed"
    assert service.read_file(workspace["id"], "helper.py")["content"] == "VALUE = 2\n"
    sessions = service.list_sessions(workspace["id"])
    child = next(item for item in sessions if item["id"] == child_id)
    assert child["subagent"] is True
    assert child["parent_session_id"] == started["session"]["id"]
    review = service.review(started["session"]["id"])
    assert [item["path"] for item in review["files"]] == ["helper.py"]
    service.revert_session(started["session"]["id"])
    with pytest.raises(NotFoundError):
        service.read_file(workspace["id"], "helper.py")


def test_a_continued_subagent_in_another_workspace_keeps_its_changes_there(service):
    parent = make_workspace(service, "parent")
    other = make_workspace(service, "other")
    child = service._new_session(other["id"], "Earlier subagent task", "edit", "fake-coder")
    child.update({"subagent": True, "parent_session_id": "ide-earlier"})
    service._save_session(child)

    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate", "input": {
            "task": "Write the note", "session_id": child["id"],
        }}),
        json.dumps({"tool": "file.write",
                    "input": {"path": "note.txt", "content": "hello\n"}}),
        '{"final": "Wrote note.txt"}',
        '{"final": "The subagent wrote the note."}',
    ])
    started = service.start_run(parent["id"], {"message": "Continue the helper", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    result = [event for event in final["events"] if event["type"] == "tool_result"][0]
    observation = result["output"]
    assert (service.workspace_path(other["id"]) / "note.txt").read_text() == "hello\n"
    assert not (service.workspace_path(parent["id"]) / "note.txt").exists()
    assert "note.txt" not in service.get_session(started["session"]["id"])["changes"]
    assert observation["changed_files"] == ["note.txt"]
    assert observation["subagent"]["workspace_id"] == other["id"]


def test_agent_delegate_can_continue_its_session(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate", "input": {"task": "First task"}}),
        '{"final": "First answer"}',
        '{"final": "Delegated once."}',
    ])
    first = service.start_run(workspace["id"], {"message": "Delegate once", "mode": "ask"})
    first_final = run_until_finished(service, first["run"]["id"])
    assert first_final["status"] == "completed", first_final.get("error")
    child_id = [event for event in first_final["events"]
                if event["type"] == "tool_result"][0]["output"]["subagent"]["session_id"]

    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate",
                    "input": {"task": "Second task", "session_id": child_id}}),
        '{"final": "Second answer"}',
        '{"final": "Continued the subagent."}',
    ])
    second = service.start_run(workspace["id"], {"message": "Continue the subagent", "mode": "ask"})
    second_final = run_until_finished(service, second["run"]["id"])
    assert second_final["status"] == "completed", second_final.get("error")
    observation = [event for event in second_final["events"]
                   if event["type"] == "tool_result"][0]["output"]
    assert observation["subagent"]["session_id"] == child_id
    assert observation["output"] == "Second answer"
    child = service.get_session(child_id, include_messages=True)
    assert [entry["text"] for entry in child["transcript"]
            if entry.get("role") == "user"] == ["First task", "Second task"]
    assert child_id not in service._active_sessions


def test_a_delegate_cannot_continue_a_subagent_that_is_already_running(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate", "input": {"task": "First task"}}),
        '{"final": "First answer"}',
        '{"final": "Delegated once."}',
    ])
    first = service.start_run(workspace["id"], {"message": "Delegate once", "mode": "ask"})
    first_final = run_until_finished(service, first["run"]["id"])
    assert first_final["status"] == "completed", first_final.get("error")
    child_id = [event for event in first_final["events"]
                if event["type"] == "tool_result"][0]["output"]["subagent"]["session_id"]
    before = service.get_session(child_id, include_messages=True)

    service._active_sessions.add(child_id)
    try:
        service.gateway = ScriptedGateway([
            json.dumps({"tool": "agent.delegate",
                        "input": {"task": "Second task", "session_id": child_id}}),
            '{"final": "Reported busy."}',
        ])
        second = service.start_run(workspace["id"],
                                   {"message": "Continue the subagent", "mode": "ask"})
        second_final = run_until_finished(service, second["run"]["id"])
    finally:
        service._active_sessions.discard(child_id)

    assert second_final["status"] == "completed", second_final.get("error")
    result = [event for event in second_final["events"]
              if event["type"] == "tool_result"][0]
    assert result["ok"] is False
    assert "still running" in str(result["output"])
    after = service.get_session(child_id, include_messages=True)
    assert after["transcript"] == before["transcript"]
    assert after["status"] == before["status"]


def test_agent_delegate_isolates_edits_in_a_git_worktree(service):
    workspace = make_workspace(service)
    _init_git_repo(service.workspace_path(workspace["id"]))
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate",
                    "input": {"task": "Draft a note", "isolate": True}}),
        json.dumps({"tool": "file.write",
                    "input": {"path": "note.txt", "content": "draft\n"}}),
        '{"final": "Wrote note.txt in the worktree"}',
        '{"final": "The isolated subagent finished."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Use a worktree", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    observation = [event for event in final["events"]
                   if event["type"] == "tool_result"][0]["output"]
    assert observation["subagent"]["isolated"] is True
    assert observation["changed_files"] == ["note.txt"]
    worktree_id = observation["worktree_workspace"]["id"]
    assert service.workspace_path(worktree_id).is_dir()
    assert not (service.workspace_path(workspace["id"]) / "note.txt").exists()
    assert [item["id"] for item in service.list_worktrees(workspace["id"])] == [worktree_id]
    removed = service.remove_worktree(worktree_id, force=True)
    assert removed["removed"] is True
    assert not (service.workspaces_dir / worktree_id).exists()
    assert worktree_id not in {item["id"] for item in service.list_worktrees()}


def test_agent_delegate_does_not_isolate_on_a_string_false(service):
    workspace = make_workspace(service)
    _init_git_repo(service.workspace_path(workspace["id"]))
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate", "input": {
            "task": "Draft a note", "isolate": "false",
        }}),
        '{"final": "Subagent answer."}',
        '{"final": "The parent finished."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Delegate", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    observation = [event for event in final["events"]
                   if event["type"] == "tool_result"][0]["output"]
    assert observation["subagent"]["isolated"] is False
    assert service.list_worktrees(workspace["id"]) == []


def test_worktree_creation_needs_a_committed_repository(service):
    workspace = make_workspace(service)
    with pytest.raises(BadRequestError, match="not a Git repository|no commits"):
        service.create_worktree(workspace["id"])
    assert service.list_worktrees(workspace["id"]) == []


def test_removing_a_worktree_is_refused_while_its_terminal_runs(service):
    workspace = make_workspace(service)
    _init_git_repo(service.workspace_path(workspace["id"]))
    created = service.create_worktree(workspace["id"], label="terminal")
    worktree_id = created["worktree"]["id"]
    service._terminal_runs[worktree_id] = {
        (threading.Event(), threading.current_thread())}
    try:
        with pytest.raises(ConflictError, match="terminal"):
            service.remove_worktree(worktree_id, force=True)
    finally:
        service._terminal_runs.pop(worktree_id, None)
        service.remove_worktree(worktree_id, force=True)


def test_removing_a_worktree_ignores_a_stale_saved_running_session(service):
    workspace = make_workspace(service)
    _init_git_repo(service.workspace_path(workspace["id"]))
    created = service.create_worktree(workspace["id"], label="crashed")
    worktree_id = created["worktree"]["id"]
    session = service._new_session(worktree_id, "Crashed task", "edit", "fake-coder")
    session["status"] = "running"
    session["active_run_id"] = "ide-run-crashed123"
    service._save_session(session)

    # A checkpoint can outlive the process; with no live run this session is
    # interrupted, not active, and must not block the removal.
    removed = service.remove_worktree(worktree_id, force=True)
    assert removed["removed"] is True
    assert not (service.workspaces_dir / worktree_id).exists()


def test_delegation_is_removed_from_a_nested_child(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "agent.delegate", "input": {"task": "Check the tools"}}),
        '{"final": "No nested delegation."}',
        '{"final": "Child inspected its tools."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Delegate a tool check", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    child_call = service.gateway.calls[-2]
    assert "- agent.delegate:" not in child_call["messages"][0]["content"]
    assert "- agent.swarm:" not in child_call["messages"][0]["content"]


# -- profiles, compaction and instruction files ---------------------------

class ProfileGateway(ScriptedGateway):
    def catalog(self, force=False):
        return super().catalog() + [{
            "id": "profile-model", "name": "Profile model", "available": True,
            "capabilities": {"chat": True},
            "detail": {"context_window": 32_768},
        }]


def test_an_agent_profile_restricts_tools_and_supplies_model_defaults(tmp_path):
    gateway = ProfileGateway(['{"final": "Reviewed."}'])
    service = IdeService(tmp_path, gateway, skills_roots=[], settings=lambda: {
        "agent_profiles": {
            "review": {
                "tools": ["file.read", "file.search", "go_to_definition"],
                "model": "profile-model", "effort": "high",
            },
        },
    })
    try:
        workspace = make_workspace(service)
        started = service.start_run(workspace["id"], {
            "message": "Review the greeting", "mode": "edit", "profile": "review",
        })
        final = run_until_finished(service, started["run"]["id"])
        assert final["status"] == "completed", final.get("error")
        started_event = next(event for event in final["events"]
                             if event["type"] == "run_started")
        assert set(started_event["tools"]) == {
            "file.read", "file.search", "go_to_definition"}
        assert started_event["effort"] == "high"
        assert service.get_session(started["session"]["id"])["profile"] == "review"
        assert [item["id"] for item in service.overview()["profiles"]] == ["review"]
        with pytest.raises(BadRequestError, match="Unknown agent profile"):
            service.start_run(workspace["id"], {
                "message": "Review", "mode": "edit", "profile": "missing",
            })
    finally:
        service.close()


def test_a_profile_can_require_confirmation_for_every_tool(tmp_path):
    gateway = ProfileGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "Could not read without approval."}',
    ])
    service = IdeService(tmp_path, gateway, skills_roots=[], settings=lambda: {
        "agent_profiles": {
            "locked": {"permission_default": "deny", "tools": ["file.read"]},
        },
    })
    try:
        workspace = make_workspace(service)
        started = service.start_run(workspace["id"], {
            "message": "Read main.py", "mode": "ask", "profile": "locked",
        })
        final = run_until_finished(service, started["run"]["id"])
        assert final["status"] == "completed", final.get("error")
        result = [event for event in final["events"] if event["type"] == "tool_result"][0]
        assert result["ok"] is False
        assert "denied" in result["output"]["error"].lower()
    finally:
        service.close()


def test_compaction_percent_and_instruction_opt_out_come_from_settings(tmp_path):
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], settings=lambda: {
        "compaction_percent": 65, "use_global_instructions": False,
    })
    try:
        workspace = make_workspace(service)
        assert service.overview()["limits"]["consolidate_percent"] == 65
        budget = service.context_budget(workspace["id"], {"message": "hello", "mode": "ask"})
        assert budget["auto_consolidate_percent"] == 65
        sections = service._system_sections(
            workspace["id"], "ask", service._tools_for_mode("ask", workspace["id"]),
            service.workspace_path(workspace["id"]), None, {}, {})
        assert not any(section["id"] == "user-instructions" for section in sections)
    finally:
        service.close()


def test_project_instruction_files_use_the_first_match(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / ".cursorrules").write_text("Prefer small diffs.\n", encoding="utf-8")
    (root / ".rules").write_text("Always run the tests.\n", encoding="utf-8")
    sections = service._system_sections(
        workspace["id"], "ask", service._tools_for_mode("ask", workspace["id"]),
        root, None, {}, {})
    project = next(section for section in sections if section["id"] == "project")
    assert ".rules" in project["label"]
    assert "Always run the tests." in project["text"]
    assert "Prefer small diffs." not in project["text"]


def test_user_global_instructions_are_read_from_the_config_directory(service, monkeypatch,
                                                                    tmp_path):
    config = tmp_path / "config"
    instructions = config / "mariana" / "AGENTS.md"
    instructions.parent.mkdir(parents=True)
    instructions.write_text("Use the repository virtualenv.\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    workspace = make_workspace(service)
    sections = service._system_sections(
        workspace["id"], "ask", service._tools_for_mode("ask", workspace["id"]),
        service.workspace_path(workspace["id"]), None, {}, {})
    user = next(section for section in sections if section["id"] == "user-instructions")
    assert "Use the repository virtualenv." in user["text"]
    assert "AGENTS.md" in user["text"]


def test_the_permission_layer_gates_ide_only_tools(tmp_path):
    gateway = ProfileGateway([
        '{"tool": "go_to_definition", "input": {"symbol": "greet", "path": "main.py"}}',
        '{"final": "Navigation was denied."}',
    ])
    service = IdeService(tmp_path, gateway, skills_roots=[], settings=lambda: {
        "agent_profiles": {
            "locked": {"permission_default": "deny",
                       "tools": ["go_to_definition"]},
        },
    })
    try:
        workspace = make_workspace(service)
        started = service.start_run(workspace["id"], {
            "message": "Find greet", "mode": "ask", "profile": "locked",
        })
        final = run_until_finished(service, started["run"]["id"])
        assert final["status"] == "completed", final.get("error")
        result = [event for event in final["events"] if event["type"] == "tool_result"][0]
        assert result["ok"] is False
        assert result["output"]["permission"] == "deny"
        assert "denied" in result["output"]["error"].lower()
    finally:
        service.close()


def test_allow_thread_remembers_a_confirm_gated_tool(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    service._server_settings = lambda: {
        "tool_permissions": {
            "default": "allow",
            "tools": {"shell.exec": {"default": "confirm"}},
        },
    }
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "shell.exec", "input": {"command": "printf one"}}',
        '{"tool": "shell.exec", "input": {"command": "printf two"}}',
        '{"final": "Ran two commands."}',
        '{"tool": "shell.exec", "input": {"command": "printf three"}}',
        '{"final": "Ran a third command."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Run twice", "mode": "auto"})
    run_id = started["run"]["id"]
    permission = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "permission_request"
    ), None), timeout=5.0)
    assert service.answer_permission(run_id, permission["request_id"], "allow_thread")["answered"]
    first = run_until_finished(service, run_id)
    assert first["status"] == "completed", first.get("error")
    assert len([event for event in first["events"]
                if event["type"] == "permission_request"]) == 1
    session = service.get_session(started["session"]["id"])
    assert session["allowed_tools"] == ["shell.exec"]

    second = service.start_run(workspace["id"], {
        "message": "Run once more", "mode": "auto",
        "session_id": started["session"]["id"],
    })
    final = run_until_finished(service, second["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    assert not [event for event in final["events"]
                if event["type"] == "permission_request"]
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results[0]["ok"] is True and results[0]["output"]["stdout"] == "three"


def test_disjoint_file_writes_in_one_batch_run_in_parallel(service, monkeypatch):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"calls": ['
        '{"tool": "file.write", "input": {"path": "a.py", "content": "A = 1\\n"}}, '
        '{"tool": "file.write", "input": {"path": "b.py", "content": "B = 2\\n"}}]}',
        '{"final": "Wrote both files."}',
    ])
    lock = threading.Lock()
    active = 0
    peak = 0
    real = ide_module.execute_ability

    def slow(*args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.08)
            return real(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(ide_module, "execute_ability", slow)
    started = service.start_run(workspace["id"], {"message": "Write both", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    assert peak >= 2
    assert service.read_file(workspace["id"], "a.py")["content"] == "A = 1\n"
    assert service.read_file(workspace["id"], "b.py")["content"] == "B = 2\n"
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert [result["ok"] for result in results] == [True, True]


# -- hierarchical workspace memory ---------------------------------------

def test_workspace_memory_is_recalled_in_a_later_conversation(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "The release command is make release."}'])
    first = service.start_run(workspace["id"], {"message": "How do I ship?", "mode": "ask"})
    first_final = run_until_finished(service, first["run"]["id"])
    assert first_final["status"] == "completed", first_final.get("error")
    memory = service.memory_snapshot(workspace["id"])
    assert memory["count"] >= 1
    assert any("release command" in item["text"] for item in memory["items"])

    gateway = ScriptedGateway(['{"final": "Use make release."}'])
    service.gateway = gateway
    second = service.start_run(workspace["id"], {
        "message": "Which release command should I use?", "mode": "ask",
    })
    final = run_until_finished(service, second["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "Relevant memory" in prompt
    assert "release command is make release" in prompt
    assert "Treat it as background" in prompt


def test_an_ask_user_answer_becomes_durable_workspace_memory(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "ask_user", "input": {
            "question": "Which database should the service use?",
            "options": ["PostgreSQL", "SQLite"],
        }}),
        '{"final": "Using PostgreSQL."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Pick a database", "mode": "edit"})
    run_id = started["run"]["id"]
    request = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "elicitation_request"
    ), None), timeout=5.0)
    assert service.answer_elicitation(run_id, request["request_id"], "PostgreSQL")["answered"]
    final = run_until_finished(service, run_id)
    assert final["status"] == "completed", final.get("error")

    memory = service.memory_snapshot(workspace["id"])["items"]
    decision = next(item for item in memory if "PostgreSQL" in item["text"])
    assert decision["layer"] == "semantic"
    assert decision["importance"] >= 0.9

    gateway = ScriptedGateway(['{"final": "PostgreSQL"}'])
    service.gateway = gateway
    second = service.start_run(workspace["id"], {
        "message": "Which database does this project use?", "mode": "ask",
    })
    run_until_finished(service, second["run"]["id"])
    prompt = gateway.calls[0]["messages"][0]["content"]
    assert "PostgreSQL" in prompt and "durable preference" in prompt


def test_memory_can_be_forgotten_one_item_or_cleared(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "Remember the virtualenv rule."}'])
    started = service.start_run(workspace["id"], {"message": "remember", "mode": "ask"})
    run_until_finished(service, started["run"]["id"])
    items = service.memory_snapshot(workspace["id"])["items"]
    assert items
    service.forget_memory(workspace["id"], items[0]["id"])
    assert service.memory_snapshot(workspace["id"])["count"] == len(items) - 1
    with pytest.raises(NotFoundError, match="memory item"):
        service.forget_memory(workspace["id"], items[0]["id"])
    service.clear_memory(workspace["id"])
    assert service.memory_snapshot(workspace["id"])["count"] == 0


class FakeMcp:
    def tools(self):
        return [{
            "id": "mcp:fake:echo", "type": "mcp:fake:echo", "label": "Echo",
            "description": "Echo text", "params": [{"key": "text", "label": "Text",
                                                    "type": "text"}],
            "input_schema": {}, "server": "fake", "name": "echo",
            "enabled": True, "config": {},
        }]

    def call_tool(self, name, arguments):
        return {"tool": name, "text": f"echo:{arguments.get('text', '')}",
                "content": [], "is_error": False}


class FakeAcp:
    def configs(self):
        return [{"id": "fake", "name": "Fake ACP", "enabled": True}]

    def prompt(self, agent, task, timeout=120):
        return {"agent": agent, "reply": f"acp:{task}", "stop_reason": "end_turn"}


def test_mcp_tools_and_acp_agents_are_available_to_the_ide_agent(tmp_path):
    service = IdeService(
        tmp_path, ScriptedGateway([]), skills_roots=[],
        settings=lambda: {"tool_permissions": {"default": "allow", "tools": {}}},
        mcp=FakeMcp(), acp=FakeAcp(),
    )
    tools = service._tools_for_mode("ask", None)
    ids = {tool["id"] for tool in tools}
    assert "mcp:fake:echo" in ids and "acp.prompt" in ids
    mcp_tool = next(tool for tool in tools if tool["id"] == "mcp:fake:echo")
    observation, ok, change, _ = service._execute_defined_tool(
        None, None, {}, mcp_tool, "mcp:fake:echo", {"text": "hi"})
    assert ok is True and observation["text"] == "echo:hi" and change is None

    acp_tool = next(tool for tool in tools if tool["id"] == "acp.prompt")
    observation, ok, change, _ = service._execute_defined_tool(
        None, None, {}, acp_tool, "acp.prompt", {"agent": "fake", "task": "review"})
    assert ok is True and observation["reply"] == "acp:review" and change is None
    service.close()


def test_a_start_without_a_limit_returns_the_same_window_from_read_and_preview(service):
    workspace = make_workspace(service)
    source = "line1\nline2\nline3\nline4\nline5\nline6"
    service.write_file(workspace["id"], "six.txt", source, version="")

    data = service.read_file(workspace["id"], "six.txt", start=3)
    assert data["total_lines"] == 6
    assert data["content"] == "line4\nline5\nline6"
    assert data["start_line"] == 4 and data["end_line"] == 6

    preview = service.preview_file(workspace["id"], "six.txt", start=3)
    assert preview["total_lines"] == 6
    assert preview["content"] == "line4\nline5\nline6"
    assert preview["start_line"] == 4 and preview["end_line"] == 6


def test_explorer_enter_on_a_flat_folder_row_clears_the_filter():
    keydown = ide_js_block('$("ide-tree").addEventListener("keydown"',
                           '$("ide-tree").addEventListener("contextmenu"')
    assert "if (flat)" not in keydown
    assert "if (row.flat)" in keydown
    assert 'project.filter = ""' in keydown
    assert '$("ide-file-filter").value = ""' in keydown
    assert "project.filterRows = null" in keydown
    assert "revealPath(project, row.node.path)" in keydown


def test_reloading_a_text_tab_in_hex_view_reads_the_preview_endpoint():
    reload = ide_js_block("async function reloadOpenFile",
                          "async function applyAgentFileChange")
    assert 'tab.view !== "hex"' in reload
    assert "previewUrl(project.id, path" in reload


def test_concurrent_saves_with_one_version_do_not_both_win(service, monkeypatch):
    workspace = make_workspace(service)
    service.write_file(workspace["id"], "saved.txt", "one\n", version="")
    version = service.read_file(workspace["id"], "saved.txt")["version"]

    first_inside = threading.Event()
    release_first = threading.Event()
    second_inside = threading.Event()
    calls = 0
    calls_guard = threading.Lock()
    real_atomic_write = ide_module._atomic_write

    def gated_atomic_write(path, payload):
        nonlocal calls
        with calls_guard:
            calls += 1
            call = calls
        if call == 1:
            first_inside.set()
            assert release_first.wait(5)
        else:
            second_inside.set()
        real_atomic_write(path, payload)

    monkeypatch.setattr(ide_module, "_atomic_write", gated_atomic_write)
    results = []

    def save(content):
        try:
            results.append(service.write_file(
                workspace["id"], "saved.txt", content, version=version))
        except ConflictError as error:
            results.append(error)

    first = threading.Thread(target=save, args=("first\n",), daemon=True)
    second = threading.Thread(target=save, args=("second\n",), daemon=True)
    try:
        first.start()
        assert first_inside.wait(5)
        second.start()
        lock = service._change_lock("saved.txt")
        if lock.locked():
            # The save holds the per-file lock, so the second writer will see
            # the new version once this first save completes.
            release_first.set()
        else:
            # Without the lock both writers can pass the version check before
            # either replaces the file.
            assert second_inside.wait(5)
            release_first.set()
        first.join(5)
        second.join(5)
    finally:
        release_first.set()
    assert not first.is_alive() and not second.is_alive()

    successes = [item for item in results if isinstance(item, dict)]
    conflicts = [item for item in results if isinstance(item, ConflictError)]
    assert len(successes) == 1 and len(conflicts) == 1
    assert "changed on disk" in str(conflicts[0])


def test_ide_browser_cookie_path_is_not_resolved_against_the_workspace(tmp_path):
    class Gateway:
        def catalog(self, force=False):
            return []

    class Panel:
        def __init__(self):
            self.session_params = None

        def status(self):
            return {"available": True, "running": True, "url": "https://x.com/",
                    "title": "X", "agent_control": True}

        def session(self, params, guard=None, allow_private=True):
            self.session_params = dict(params)
            return {"ok": True, "engine": "panel", "shared": True,
                    "url": "https://x.com/", "title": "X", "cookies": []}

    panel = Panel()
    instance = IdeService(
        tmp_path, Gateway(), skills_roots=[],
        settings=lambda: {"allow_os_access": True}, browser=panel)
    try:
        workspace = instance.create_workspace("demo", template="python")
        tools = instance._tools_for_mode("auto", workspace["id"])
        definition = next(tool for tool in tools if tool["type"] == "browser.session")
        observation, ok, _, _ = instance._execute_defined_tool(
            type("Run", (), {"id": "ide-run",
                             "cancelled": threading.Event()})(),
            workspace["id"], {"id": "ide-session", "changes": {}}, definition,
            "browser.session", {
                "action": "set_cookie", "name": "auth_token", "value": "v",
                "domain": ".x.com", "path": "/", "same_site": "no_restriction",
            })
        assert ok is True, observation
        assert panel.session_params["path"] == "/"
        assert panel.session_params["action"] == "set_cookie"
    finally:
        instance.close()


def test_project_map_and_pinned_context_walks_are_cached_and_invalidated(service, monkeypatch):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / "notes").mkdir()
    (root / "notes" / "a.txt").write_text("one\n", encoding="utf-8")
    service._drop_workspace_caches(workspace["id"])
    scans: list[str] = []
    real_scandir = os.scandir

    def counting(path):
        scans.append(str(path))
        return real_scandir(path)

    monkeypatch.setattr(ide_module.os, "scandir", counting)
    first = service._map(root, workspace_id=workspace["id"])
    assert "notes/a.txt" in first
    walked = len(scans)
    assert walked >= 1
    assert service._map(root, workspace_id=workspace["id"]) == first
    assert len(scans) == walked

    service.write_file(workspace["id"], "new.txt", "new\n", version="")
    updated = service._map(root, workspace_id=workspace["id"])
    assert "new.txt" in updated and len(scans) > walked

    scans.clear()
    payload = {"context": {"include": ["notes"], "exclude": []}}
    preview = service.context_preview(workspace["id"], payload)
    assert preview["file_count"] == 1
    candidate_scans = len(scans)
    assert candidate_scans >= 1
    assert service.context_preview(workspace["id"], payload)["file_count"] == 1
    assert len(scans) == candidate_scans
    service.write_file(workspace["id"], "notes/b.txt", "two\n", version="")
    preview = service.context_preview(workspace["id"], payload)
    assert preview["file_count"] == 2
    assert {item["path"] for item in preview["files"]} == {
        "notes/a.txt", "notes/b.txt"}


def test_read_file_reuses_decoded_text_until_the_file_changes(service, monkeypatch):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    original = service.read_file(workspace["id"], "main.py")
    assert original["content"]
    calls: list[int] = []
    real_version = ide_module._version

    def counting(payload):
        calls.append(len(payload))
        return real_version(payload)

    monkeypatch.setattr(ide_module, "_version", counting)
    again = service.read_file(workspace["id"], "main.py")
    assert again == original and calls == []
    partial = service.read_file(workspace["id"], "main.py", start=0, limit=1)
    assert partial["content"] == original["content"].split("\n")[0]
    assert partial["total_lines"] == original["total_lines"]
    assert calls == []
    (root / "main.py").write_text("print('external change')\n", encoding="utf-8")
    changed = service.read_file(workspace["id"], "main.py")
    assert "external change" in changed["content"] and len(calls) == 1


def test_instruction_files_are_cached_until_their_stat_changes(service, monkeypatch):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    rules = root / ".rules"
    rules.write_text("First rule.\n", encoding="utf-8")
    tools = service._tools_for_mode("ask", workspace["id"])

    def project_text():
        sections = service._system_sections(
            workspace["id"], "ask", tools, root, None, {}, {})
        return next(section["text"] for section in sections
                    if section["id"] == "project")

    opened: list[Path] = []
    real_open = Path.open

    def counting_open(self, *args, **kwargs):
        if self == rules:
            opened.append(self)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)
    assert "First rule." in project_text()
    assert len(opened) == 1
    assert "First rule." in project_text()
    assert len(opened) == 1
    rules.write_text("Second rule with another size.\n", encoding="utf-8")
    before = len(opened)
    assert "Second rule" in project_text()
    assert len(opened) == before + 1


def test_map_and_watch_skip_root_runtime_directories(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / "src" / "models").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print(1)\n", encoding="utf-8")
    (root / "src" / "models" / "model.py").write_text(
        "value = 1\n", encoding="utf-8")
    runtime = ("agent-workspace", "trained-model", "models", "datasets",
               "exports", "backups")
    for name in runtime:
        (root / name).mkdir()
        (root / name / "private.txt").write_text("runtime\n", encoding="utf-8")

    service._drop_workspace_caches(workspace["id"])
    listing = service._map(root, workspace_id=workspace["id"])
    assert "src/app.py" in listing and "src/models/model.py" in listing
    for name in runtime:
        assert f"{name}/private.txt" not in listing

    snapshot, truncated = service._watch_scan(root)
    assert truncated is False
    assert "src/app.py" in snapshot and "src/models/model.py" in snapshot
    for name in runtime:
        assert f"{name}/private.txt" not in snapshot


def test_watch_scan_tracks_folders_and_skips_symlinks(tmp_path):
    if os.name == "nt":
        pytest.skip("creating symlinks needs extra privileges on Windows")
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[], watch_interval=60.0)
    try:
        workspace = service.create_workspace("watch-shape", template="python")
        root = service.workspace_path(workspace["id"])
        (root / "src").mkdir()
        (root / "src" / "a.py").write_text("a = 1\n", encoding="utf-8")
        outside = tmp_path / "outside.txt"
        outside.write_text("secret\n", encoding="utf-8")
        (root / "link.txt").symlink_to(outside)
        snapshot, truncated = service._watch_scan(root)
        assert truncated is False
        assert snapshot["src"] == (0, -1, 0)
        assert snapshot["src/a.py"][1] == len("a = 1\n")
        assert "link.txt" not in snapshot
        assert "main.py" in snapshot
    finally:
        service.close()


def test_session_summary_cache_tracks_transcript_edits_and_isolates_usage(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "First task", "edit", "fake-coder")
    session["transcript"] = [{"role": "user", "text": "old question"}]
    session["usage"] = {"prompt_tokens": 7, "completion_tokens": 0}
    service._save_session(session)
    first = service.list_sessions(workspace["id"])[0]
    assert first["preview"] == "old question" and first["turns"] == 1
    first["usage"]["prompt_tokens"] = 999
    second = service.list_sessions(workspace["id"])[0]
    assert second["usage"]["prompt_tokens"] == 7
    session["transcript"].append({"role": "user", "text": "new question"})
    service._save_session(session)
    third = service.list_sessions(workspace["id"])[0]
    assert third["preview"] == "new question" and third["turns"] == 2


def test_context_budget_reads_the_session_cache_and_refreshes_after_a_save(service):
    workspace = make_workspace(service)
    session = service._new_session(workspace["id"], "Budget task", "ask", "fake-coder")
    session["usage"] = {"prompt_tokens": 3, "completion_tokens": 2}
    service._save_session(session)
    payload = {"message": "hello", "mode": "ask", "session_id": session["id"]}
    first = service.context_budget(workspace["id"], payload)
    assert first["last_usage"]["prompt_tokens"] == 3
    session["usage"] = {"prompt_tokens": 11, "completion_tokens": 4}
    service._save_session(session)
    second = service.context_budget(workspace["id"], payload)
    assert second["last_usage"]["prompt_tokens"] == 11


def test_skill_directory_listing_cache_sees_added_and_removed_skills(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"]) / ".agents" / "skills"
    first = root / "first"
    first.mkdir(parents=True)
    (first / "SKILL.md").write_text("---\nname: First\n---\nBody.\n", encoding="utf-8")
    assert [item["id"] for item in service.list_skills(workspace["id"])] == ["first"]
    second = root / "second"
    second.mkdir()
    (second / "SKILL.md").write_text("---\nname: Second\n---\nBody.\n", encoding="utf-8")
    assert [item["id"] for item in service.list_skills(workspace["id"])] == [
        "first", "second"]
    shutil.rmtree(first)
    assert [item["id"] for item in service.list_skills(workspace["id"])] == ["second"]


def test_prompt_browser_status_is_cached_and_browser_calls_invalidate_it(tmp_path):
    class Gateway:
        def catalog(self, force=False):
            return []

    class Panel:
        def __init__(self):
            self.status_calls = 0
            self.fetch_calls = 0

        def status(self):
            self.status_calls += 1
            return {"available": True, "running": False, "reason": "",
                    "url": "", "title": "", "install_hint": ""}

        def fetch(self, **kwargs):
            self.fetch_calls += 1
            return {"url": "https://example.test/", "title": "Example",
                    "text": "ok", "chars": 2, "truncated": False}

    panel = Panel()
    instance = IdeService(
        tmp_path, Gateway(), skills_roots=[],
        settings=lambda: {"allow_os_access": True}, browser=panel)
    try:
        workspace = instance.create_workspace("browser-status", template="python")
        tools = instance._tools_for_mode("ask", workspace["id"])
        root = instance.workspace_path(workspace["id"])
        for _ in range(2):
            instance._system_sections(workspace["id"], "ask", tools, root, None, {}, {})
        assert panel.status_calls == 1
        definition = next(tool for tool in tools if tool["type"] == "browser.fetch")
        run = type("Run", (), {"id": "ide-run", "cancelled": threading.Event()})()
        observation, ok, _, _ = instance._execute_defined_tool(
            run, workspace["id"], {"id": "ide-session", "changes": {}},
            definition, "browser.fetch", {"url": ""})
        assert ok is True, observation
        assert panel.fetch_calls == 1
        instance._system_sections(workspace["id"], "ask", tools, root, None, {}, {})
        assert panel.status_calls == 2
    finally:
        instance.close()


def test_damaged_calls_envelopes_execute_without_an_unknown_tool_round(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "calls", "input": {"input": {"calls": [
            {"tool": "file.read", "input": {"path": "main.py"}},
        ]}}}),
        json.dumps({"tool": 'calls" string="false', "input": {"calls": [
            {"tool": "file.search", "input": {"query": "def greet"}},
        ]}}),
        '{"final": "Done."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Inspect", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    calls = [event for event in final["events"] if event["type"] == "tool_call"]
    assert [call["tool"] for call in calls] == ["file.read", "file.search"]
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and all(result["ok"] for result in results)
    logs = [event.get("message", "") for event in final["events"] if event["type"] == "log"]
    assert not any("did not exist" in message or "malformed" in message
                   for message in logs)


def test_a_plan_list_envelope_records_the_plan_without_a_tool_round(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "plan", "input": {"list": [
            {"text": "Read main.py", "status": "active"},
        ]}}),
        '{"final": "Recorded."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Plan it", "mode": "auto", "max_steps": 3,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    plans = [event for event in final["events"] if event["type"] == "plan"]
    assert plans and plans[-1]["plan"][0]["text"] == "Read main.py"
    assert not [event for event in final["events"] if event["type"] == "tool_call"]


def test_an_unknown_tool_id_is_repaired_before_it_can_burn_a_tool_round(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.raed", "input": {"path": "main.py"}}',
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "Read it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read main", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    calls = [event for event in final["events"] if event["type"] == "tool_call"]
    assert [call["tool"] for call in calls] == ["file.read"]
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert len(results) == 1 and results[0]["ok"] is True
    logs = [event.get("message", "") for event in final["events"] if event["type"] == "log"]
    assert any("did not exist" in message for message in logs)


def test_unknown_tool_error_names_the_runs_actual_mode_and_stays_compact(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "Ready."}'])
    first = service.start_run(workspace["id"], {"message": "Start", "mode": "ask"})
    run_until_finished(service, first["run"]["id"])
    session_id = first["session"]["id"]

    service.gateway = ScriptedGateway([
        '{"tool": "file.delete", "input": {"path": "main.py"}}',
        '{"final": "Cannot delete in Edit mode."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Delete main", "mode": "edit", "session_id": session_id,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results, "the disabled tool should produce one tool result"
    error = results[0]["output"]["error"]
    assert "not enabled in Edit mode" in error
    assert "Auto mode" not in error and "Ask mode" not in error
    assert "Use one of:" not in error
    assert len(error) < 240


def test_ide_agent_mode_is_per_tab_and_sent_with_each_run():
    fields = ide_js_block("const AGENT_FIELDS = new Set([", "]);")
    assert '"mode"' in fields
    defaults = ide_js_block("function agentTabDefaults(base, descriptor)",
                            "function createAgentView")
    assert "ide-mode-${descriptor.id}" in defaults
    preview = ide_js_block("function contextPreviewBody(project",
                           "function updateContextSummary")
    assert "mode: modeFor(project)" in preview and "mode: state.mode" not in preview
    send = ide_js_block("async function sendMessage(options = {})",
                        "async function drainQueue")
    assert "mode: modeFor(project)" in send and "mode: state.mode" not in send
    assert "project.session.mode = result.session.mode || body.mode" in send
    load = ide_js_block("async function loadSession(project", "function newSession(project)")
    assert "MODES.includes(session.mode)" in load
    assert "rememberTabMode(project, session.mode)" in load
    assert "modeControl.select(modeFor(project), false)" in load
    export_block = ide_js_block("function sessionMarkdown(project, session",
                                "async function copySession")
    assert "session.mode || modeFor(project)" in export_block
    mode_fns = ide_js_block("function modeFor(project)", "function fillModelSelect")
    assert "function setAgentMode" in mode_fns
    assert "rememberTabMode(project, mode)" in mode_fns


def test_mode_for_ignores_global_state_and_activate_view_updates_it():
    mode_body = ide_js_block("function modeFor(project)", "function rememberTabMode")
    assert "state.mode" not in mode_body
    assert 'return MODES.includes(value) ? value : DEFAULT_MODE;' in mode_body
    activate = ide_js_block("async function activateView(viewId)", "function renderProjects")
    assert "state.mode = modeFor(view)" in activate


def test_prompt_pieces_put_boundary_rules_last_and_reserve_their_room(service, monkeypatch):
    from mariana.agents.untrusted import RULE_MARKER, UNTRUSTED_RULES

    monkeypatch.setattr(ide_module, "MAX_PROMPT_CHARS", 4_000)
    workspace = make_workspace(service)
    tools = service._tools_for_mode("ask", workspace["id"])
    pieces, prompt, truncated = service._prompt_pieces(
        workspace["id"], "ask", tools, service.workspace_path(workspace["id"]),
        None, {}, "x" * 3_000, [], {})
    assert pieces[-1]["id"] == "untrusted-boundary"
    assert prompt.rstrip().endswith(UNTRUSTED_RULES)
    assert prompt.count(RULE_MARKER) == 1
    assert truncated is True
    assert len(prompt) <= ide_module.MAX_PROMPT_CHARS
    full = service._system_prompt(
        workspace["id"], "ask", tools, service.workspace_path(workspace["id"]),
        None, {}, {})
    assert full.rstrip().endswith(UNTRUSTED_RULES)
    assert full.count(RULE_MARKER) == 1


def test_context_budget_applies_tool_rag_to_external_catalogues(tmp_path):
    class FakeMcp:
        def tools(self):
            return [{
                "id": f"mcp:server-{index}:tool", "type": f"mcp:server-{index}:tool",
                "label": f"Tool {index}",
                "description": f"Handles domain action {index} for solar calendar events",
                "params": [{"key": "query"}], "config": {},
            } for index in range(30)] + [{
                "id": "mcp:git:diff", "type": "mcp:git:diff", "label": "Git diff",
                "description": "Show working tree git diff for a repository",
                "params": [{"key": "path"}], "config": {},
            }]

    settings = {"tool_rag": {"enabled": False, "top_k": 3, "min_catalog": 10}}
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                         settings=lambda: settings, mcp=FakeMcp())
    try:
        workspace = make_workspace(service)
        payload = {"message": "show the git diff", "mode": "ask"}
        full = service.context_budget(workspace["id"], payload)
        settings["tool_rag"]["enabled"] = True
        projected = service.context_budget(workspace["id"], payload)
        assert projected["prompt"]["chars"] < full["prompt"]["chars"]
        assert projected["prompt"]["chars"] > 0
    finally:
        service.close()


def test_ask_mode_hides_writing_custom_tools_and_execution_enforces_it(tmp_path):
    from mariana.studio.ide import IdeRun

    class FakeCustomTools:
        def __init__(self):
            self.executed = []

        def catalog(self):
            return [{"id": "custom:reader", "type": "custom:reader", "label": "Reader"},
                    {"id": "custom:poster", "type": "custom:poster", "label": "Poster"},
                    {"id": "custom:runner", "type": "custom:runner", "label": "Runner"}]

        def get(self, tool_id):
            return {"custom:reader": {"kind": "http", "config": {"method": "GET"}},
                    "custom:poster": {"kind": "http", "config": {"method": "POST"}},
                    "custom:runner": {"kind": "command", "config": {}}}[tool_id]

        def execute(self, tool_id, arguments, **kwargs):
            self.executed.append(tool_id)
            return {"ok": True}, True

    store = FakeCustomTools()
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                         custom_tools=store)
    try:
        workspace = make_workspace(service)
        ask_ids = [tool["id"] for tool in service._tools_for_mode("ask", workspace["id"])]
        edit_ids = [tool["id"] for tool in service._tools_for_mode("edit", workspace["id"])]
        assert "custom:reader" in ask_ids
        assert "custom:poster" not in ask_ids and "custom:runner" not in ask_ids
        assert {"custom:reader", "custom:poster", "custom:runner"} <= set(edit_ids)

        run = IdeRun("run-custom", "sess-custom", workspace["id"], "msg")
        definition = {"id": "custom:poster", "type": "custom:poster", "config": {}}
        observation, ok, _change, _args = service._execute_defined_tool(
            run, workspace["id"], {"mode": "ask"}, definition, "custom:poster", {})
        assert ok is False and "not enabled in Ask mode" in observation["error"]
        assert store.executed == []
    finally:
        service.close()


def test_ide_remote_sync_is_limited_to_the_current_workspace(tmp_path):
    from mariana.studio.ide import IdeRun

    class FakeRemote:
        def __init__(self):
            self.calls = []

        def sync_workspace(self, workspace_id, **kwargs):
            self.calls.append((workspace_id, kwargs))
            return {"workspace_id": workspace_id, "conflicts": [], "skipped": [],
                    "errors": [], "actions": []}

    remote = FakeRemote()
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                         settings=lambda: {"allow_os_access": True})
    service.remote = remote
    try:
        workspace = make_workspace(service)
        run = IdeRun("run-remote", "sess-remote", workspace["id"], "msg")
        definition = {"id": "remote.sync", "type": "remote.sync", "config": {}}
        observation, ok, _change, _args = service._execute_defined_tool(
            run, workspace["id"], {"mode": "auto"}, definition, "remote.sync",
            {"workspace_id": "other-workspace"})
        assert ok is False and "current workspace" in observation["error"]
        assert remote.calls == []
        observation, ok, _change, _args = service._execute_defined_tool(
            run, workspace["id"], {"mode": "auto"}, definition, "remote.sync",
            {"workspace_id": workspace["id"], "direction": "pull", "prune": True})
        assert ok is True and observation["workspace_id"] == workspace["id"]
        assert remote.calls[-1][0] == workspace["id"]
        assert remote.calls[-1][1]["direction"] == "pull"
        assert remote.calls[-1][1]["prune"] is True
    finally:
        service.close()


def test_ide_traffic_tools_redact_and_scope_results(service):
    from mariana.studio.ide import IdeRun

    class FakeTraffic:
        def __init__(self):
            self.calls = []

        def search(self, query, **kwargs):
            self.calls.append(("search", kwargs))
            return {"exchanges": [{
                "url": "https://user:pass@example.test/x",
                "request_headers": [["Authorization", "Bearer secret-token"]],
            }]}

        def get(self, identifier, **kwargs):
            self.calls.append(("get", kwargs))
            return {"url": "https://user:pass@example.test/x",
                    "request_headers": [["Authorization", "Bearer secret-token"]],
                    "response_body": "Authorization: Bearer body-secret"}

        def surface(self, **kwargs):
            return {"routes": []}

        def export_har(self, **kwargs):
            self.calls.append(("har", kwargs))
            return {"log": {"entries": [{"request": {
                "url": "https://user:pass@example.test/x",
                "headers": [{"name": "Authorization", "value": "Bearer secret-token"}],
            }}]}}

        def replay(self, identifier, **kwargs):
            self.calls.append(("replay", kwargs))
            return {"exchange": {
                "url": "https://user:pass@example.test/x",
                "request_headers": [["Authorization", "Bearer secret-token"]],
            }}

    traffic = FakeTraffic()
    service.traffic = traffic
    workspace = make_workspace(service)
    run = IdeRun("run-traffic", "sess-traffic", workspace["id"], "msg")
    session = {"mode": "auto"}

    def call(tool, arguments):
        definition = {"id": tool, "type": tool, "config": {}}
        return service._execute_defined_tool(
            run, workspace["id"], session, definition, tool, arguments)

    observation, ok, _change, _args = call("traffic.search", {"query": "x"})
    assert ok is True and traffic.calls[-1][1]["session_id"] == "sess-traffic"
    assert "secret-token" not in str(observation) and "user:pass" not in str(observation)
    observation, ok, _change, _args = call("traffic.get", {"id": "tx-1"})
    assert ok is True and "body-secret" not in str(observation)
    assert "secret-token" not in str(observation)
    observation, ok, _change, _args = call("traffic.har", {})
    assert ok is True and traffic.calls[-1][1]["session_id"] == "sess-traffic"
    assert "secret-token" not in str(observation)
    observation, ok, _change, _args = call("traffic.replay", {"id": "tx-1"})
    assert ok is True
    assert traffic.calls[-1][1]["session_id"] == "sess-traffic"
    assert traffic.calls[-1][1]["workspace_id"] == workspace["id"]
    assert "secret-token" not in str(observation)


def test_ide_observation_keeps_spill_handle_within_budget(service):
    big = "x" * 50_000
    store = service._spill_store("sess-spill")
    bounded = service._bounded_observation(
        big, 300, spill=store, field="tool:shell.exec")
    assert isinstance(bounded, dict) and bounded.get("spill_id")
    assert len(json.dumps(bounded, ensure_ascii=False, default=str)) <= 300
    message = service._observation_message(
        [{"tool": "shell.exec", "ok": True, "result": big}], {}, spill=store)
    assert '"spill_id"' in message
    assert len(message) <= ide_module.MAX_OBSERVATION_TOTAL_CHARS


def test_custom_tools_receive_the_sandbox_policy(tmp_path):
    from mariana.studio.ide import IdeRun

    class FakeCustomTools:
        def __init__(self):
            self.sandbox = None

        def catalog(self):
            return []

        def get(self, tool_id):
            return {"id": tool_id, "kind": "command", "config": {}}

        def execute(self, tool_id, arguments, **kwargs):
            self.sandbox = kwargs.get("sandbox")
            return {"ok": True}, True

    store = FakeCustomTools()
    settings = {"sandbox": {"env_allow": ["SAFE_FLAG"],
                            "network_deny": ["blocked.test"], "memory_mb": 128}}
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[],
                         settings=lambda: settings, custom_tools=store)
    try:
        workspace = make_workspace(service)
        run = IdeRun("run-sandbox", "sess-sandbox", workspace["id"], "msg")
        definition = {"id": "custom:echo", "type": "custom:echo", "config": {}}
        observation, ok, _change, _args = service._execute_defined_tool(
            run, workspace["id"], {"mode": "auto"}, definition, "custom:echo",
            {"text": "hi"})
        assert ok is True
        assert store.sandbox["env_allow"] == ["SAFE_FLAG"]
        assert store.sandbox["network_deny"] == ["blocked.test"]
        assert store.sandbox["memory_mb"] == 128
    finally:
        service.close()


def test_session_and_workspace_deletion_close_shells_and_remove_spill_files(tmp_path):
    class FakeShells:
        def __init__(self):
            self.closed = []

        def close_owner(self, owner):
            self.closed.append(owner)
            return 1

    shells = FakeShells()
    service = IdeService(tmp_path, ScriptedGateway([]), skills_roots=[])
    service.shells = shells
    try:
        workspace = make_workspace(service)
        service.gateway = ScriptedGateway(['{"final": "Done."}'])
        started = service.start_run(workspace["id"], {"message": "Hi", "mode": "ask"})
        run_until_finished(service, started["run"]["id"])
        session_id = started["session"]["id"]
        store = service._spill_store(session_id)
        store.write("payload")
        spill_dir = store.directory
        assert spill_dir.exists()
        assert service.delete_session(session_id) is True
        assert f"ide:{session_id}" in shells.closed
        assert not spill_dir.exists()

        workspace_two = make_workspace(service, name="second")
        service.gateway = ScriptedGateway(['{"final": "Done."}'])
        started_two = service.start_run(workspace_two["id"],
                                        {"message": "Hi", "mode": "ask"})
        run_until_finished(service, started_two["run"]["id"])
        session_two = started_two["session"]["id"]
        store_two = service._spill_store(session_two)
        store_two.write("payload")
        spill_two = store_two.directory
        shells.closed.clear()
        assert service.delete_workspace(workspace_two["id"]) is True
        assert f"ide:{session_two}" in shells.closed
        assert not spill_two.exists()
    finally:
        service.close()


def test_agent_edits_revert_and_undo_notify_remote_auto_sync(service):
    class FakeRemote:
        def __init__(self):
            self.notes = []

        def note_local_change(self, workspace_id, relative, deleted=False):
            self.notes.append((workspace_id, relative, bool(deleted)))

    remote = FakeRemote()
    service.remote = remote
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "file.write", "input": {
            "path": "note.txt", "content": "hello\n"}}),
        '{"final": "Wrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write a note", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    session_id = started["session"]["id"]
    assert any(rel == "note.txt" and not deleted for _ws, rel, deleted in remote.notes)

    remote.notes.clear()
    service.revert_change(session_id, "note.txt")
    assert any(rel == "note.txt" and deleted for _ws, rel, deleted in remote.notes)

    remote.notes.clear()
    service.undo_last_reject(session_id)
    assert any(rel == "note.txt" and not deleted for _ws, rel, deleted in remote.notes)


class PauseGateway(ScriptedGateway):
    """Pause the first stream so a test can control a live run."""

    def __init__(self, replies):
        super().__init__(replies)
        self.blocked = threading.Event()
        self.release = threading.Event()

    def stream(self, config, cancelled=None):
        self.calls.append(copy.deepcopy(config))
        if len(self.calls) == 1:
            self.blocked.set()
            self.release.wait(5)
        reply = self.replies.pop(0) if self.replies else '{"final": "done"}'
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply,
               "usage": {"prompt_tokens": 5, "completion_tokens": 3}, "elapsed": 0.01}


def test_step_budget_events_track_steps_and_auto_continue(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Inspect the shell", "status": "done"}, '
        '{"text": "Fix the bug", "status": "active"}]}',
        '{"final": "Fixed after continuing."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Fix the bug", "mode": "ask", "max_steps": 1,
        "auto_continue": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    started_event = next(e for e in final["events"] if e["type"] == "run_started")
    assert started_event["max_steps"] == 1 and started_event["auto_continue"] is True
    budgets = [e for e in final["events"] if e["type"] == "step_budget"]
    assert budgets and budgets[0]["iteration"] == 1 and budgets[0]["limit"] == 1
    extended = [e for e in budgets if e.get("extended")]
    assert extended and extended[0]["reason"] == "auto_continue"
    assert extended[0]["limit"] > 1 and extended[0]["auto_continues"] == 1
    assert extended[0]["extended_by"] > 0
    assert budgets[-1]["iteration"] == 2 and budgets[-1]["limit"] == extended[0]["limit"]


def test_stop_after_step_ends_the_run_at_the_next_boundary(service):
    workspace = make_workspace(service)
    gateway = PauseGateway([
        '{"tool": "file.read", "input": {"path": "main.py"}}',
        '{"final": "should not be reached"}',
    ])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Read then stop", "mode": "ask", "max_steps": 4,
    })
    run_id = started["run"]["id"]
    assert gateway.blocked.wait(5)
    stopped = service.stop_after_step(run_id)
    assert stopped["stop_after_step"] is True
    gateway.release.set()
    final = run_until_finished(service, run_id)

    assert final["status"] == "completed", final.get("error")
    assert final["exhausted"] is True
    assert "at your request" in final["output"]
    budgets = [e for e in final["events"] if e["type"] == "step_budget"]
    assert budgets[-1].get("exhausted") is True
    session = service.get_session(started["session"]["id"])
    notices = [e for e in session["transcript"] if e.get("kind") == "stop_after_step"]
    assert notices and "at your request" in notices[0]["text"]
    with pytest.raises(ConflictError, match="already finished"):
        service.stop_after_step(run_id)


def test_switching_a_live_run_to_autonomous_auto_approves_later_tools(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    service._server_settings = lambda: {
        "tool_permissions": {
            "default": "allow",
            "tools": {"shell.exec": {"default": "confirm"}},
        },
    }
    workspace = make_workspace(service)
    gateway = PauseGateway([
        '{"tool": "shell.exec", "input": {"command": "printf autonomous"}}',
        '{"final": "Ran it."}',
    ])
    service.gateway = gateway
    started = service.start_run(workspace["id"], {
        "message": "Run", "mode": "auto", "max_seconds": 30,
    })
    run_id = started["run"]["id"]
    assert gateway.blocked.wait(5)
    switched = service.switch_to_autonomous(run_id)
    assert switched["autonomous"] is True
    gateway.release.set()
    final = run_until_finished(service, run_id)

    assert final["status"] == "completed", final.get("error")
    assert not any(e["type"] == "permission_request" for e in final["events"])
    results = [e for e in final["events"] if e["type"] == "tool_result"]
    assert results and results[0]["ok"] is True
    assert results[0]["output"]["stdout"] == "autonomous"
    session = service.get_session(started["session"]["id"])
    assert session["autonomous"] is True
    assert any(e.get("kind") == "mode" for e in session["transcript"])
    with pytest.raises(ConflictError, match="already finished"):
        service.switch_to_autonomous(run_id)


def test_a_run_without_tool_evidence_flags_auto_closed_plan_steps_unverified(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Inspect", "status": "active"}, '
        '{"text": "Verify", "status": "pending"}]}',
        '{"final": "All done."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Do it", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    session = service.get_session(started["session"]["id"])
    assert [item["status"] for item in session["plan"]] == ["done", "done"]
    assert all(item.get("unverified") for item in session["plan"])
    plan_event = [e for e in final["events"] if e["type"] == "plan"][-1]
    assert plan_event["message"] == "Plan completed"
    assert plan_event["unverified"] == ["Inspect", "Verify"]


def test_a_run_with_tool_evidence_closes_plan_steps_without_the_flag(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Write the file", "status": "active"}]}',
        '{"tool": "file.write", "input": {"path": "made.txt", "content": "ok\\n"}}',
        '{"final": "Wrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Write", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    session = service.get_session(started["session"]["id"])
    assert session["plan"] == [{"text": "Write the file", "status": "done"}]
    plan_event = [e for e in final["events"] if e["type"] == "plan"][-1]
    assert plan_event["unverified"] == []


def test_a_mutating_shell_command_asks_for_confirmation_and_reports_changes(
        service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "shell.exec", "input": {"command": "printf made > out.txt"}}',
        '{"final": "Done."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Make a file", "mode": "auto"})
    run_id = started["run"]["id"]
    permission = wait_for(lambda: next((
        event for event in service.get_run(run_id)["events"]
        if event["type"] == "permission_request"
    ), None), timeout=5.0)
    assert permission["tool"] == "shell.exec"
    assert "modify project files" in permission["reason"]
    assert service.answer_permission(run_id, permission["request_id"], "allow")["answered"]
    final = run_until_finished(service, run_id)

    assert final["status"] == "completed", final.get("error")
    assert (service.workspace_path(workspace["id"]) / "out.txt").read_text() == "made"
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is True
    assert "out.txt" in results[0]["output"]["changed_files"]
    assert "workspace file" in results[0]["output"]["hint"]
    session = service.get_session(started["session"]["id"])
    assert any(e.get("kind") == "shell_source_change" for e in session["transcript"])


def test_an_autonomous_run_approves_a_mutating_shell_command_without_asking(
        service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "shell.exec", "input": {"command": "printf auto > auto.txt"}}',
        '{"final": "Done."}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Make", "mode": "auto", "autonomous": True, "max_seconds": 30,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert not any(e["type"] == "permission_request" for e in final["events"])
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is True
    assert (service.workspace_path(workspace["id"]) / "auto.txt").read_text() == "auto"


def test_a_shell_script_that_changes_workspace_files_is_reported(service, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    workspace = make_workspace(service)
    command = (f"{shlex.quote(sys.executable)} -c "
               + shlex.quote("open('made.txt', 'w').write('by script')"))
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "shell.exec", "input": {"command": command}}),
        '{"final": "Ran."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Run a script", "mode": "auto"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert not any(e["type"] == "permission_request" for e in final["events"])
    result = next(event for event in final["events"] if event["type"] == "tool_result")
    assert result["ok"] is True
    assert "made.txt" in result["output"]["changed_files"]
    assert "review the diff" in result["output"]["hint"].lower()
    session = service.get_session(started["session"]["id"])
    assert any(e.get("kind") == "shell_source_change" for e in session["transcript"])


def test_repeated_identical_failures_add_a_correction_hint(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway([
        '{"tool": "file.read", "input": {"path": "missing.py"}}',
        '{"tool": "file.read", "input": {"path": "missing.py"}}',
        '{"final": "Gave up."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Read missing", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert len(results) == 2 and all(not result["ok"] for result in results)
    hints = [str(result["output"].get("hint") or "") for result in results]
    assert "failure 2" not in hints[0]
    assert "failure 2" in hints[1] and "same error" in hints[1]
    logs = [event for event in final["events"]
            if event["type"] == "log" and "same error" in str(event.get("message"))
            and event.get("level") == "warning"]
    assert logs


def test_an_identical_failing_call_is_skipped_after_three_attempts(service, monkeypatch):
    workspace = make_workspace(service)
    calls = []
    real = ide_module.execute_ability

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(ide_module, "execute_ability", counting)
    call = '{"tool": "file.read", "input": {"path": "missing.py"}}'
    service.gateway = ScriptedGateway([call, call, call, call, '{"final": "Gave up."}'])
    started = service.start_run(workspace["id"], {"message": "Read missing", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["output"] == "Gave up."
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert len(results) == 4 and all(not result["ok"] for result in results)
    assert "Skipped an identical file.read call" in results[-1]["output"]["error"]
    assert results[-1]["output"].get("skipped") is True
    assert len(calls) == 3


def test_a_repeated_failing_loop_does_not_extend_the_step_budget(service):
    workspace = make_workspace(service)
    call = '{"tool": "file.read", "input": {"path": "missing.py"}}'
    service.gateway = ScriptedGateway([
        '{"plan": [{"text": "Probe", "status": "done"}, '
        '{"text": "Finish", "status": "active"}]}',
        call, call, call,
        '{"final": "never reached"}',
    ])
    started = service.start_run(workspace["id"], {
        "message": "Probe the service", "mode": "ask", "max_steps": 4,
        "max_seconds": 30, "autonomous": True,
    })
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    assert final["exhausted"] is True
    assert "without a final answer" in final["output"]
    logs = [event["message"] for event in final["events"] if event["type"] == "log"]
    assert not any("Auto-continued" in message or "Extended the step budget" in message
                   for message in logs)


def test_consolidation_recap_keeps_the_working_set(service):
    messages = [
        {"role": "user", "content": "Restyle the window"},
        {"role": "assistant", "content": json.dumps({
            "tool": "file.read",
            "input": {"path": "app.py", "ranges": [[1, 40], [80, 120]]}})},
        {"role": "user", "content": "Tool results:\nread ok"},
        {"role": "assistant", "content": json.dumps({
            "tool": "file.edit",
            "input": {"path": "app.py", "old": "a", "new": "b"}})},
        {"role": "user", "content": "Tool results:\nedited"},
    ]
    session = {"changes": {"app.py": {"added": 4, "removed": 2, "reverted": False}}}
    recap = service._consolidation_summary(messages, session=session)
    assert "- Task: Restyle the window" in recap
    assert "Files already read: app.py (lines 1-40, 80-120)" in recap
    assert "Files changed: app.py (+4/−2)" in recap
    assert "do not restart the survey" in recap


def test_observation_message_drops_transport_metadata(service):
    message = service._observation_message([
        {"tool": "file.read", "ok": True, "result": {
            "path": "a.py", "content": "value = 1\n", "ability": "probe",
            "type": "file.read", "permission": "allow"}},
    ], {})
    assert '"ability"' not in message and '"permission"' not in message
    assert '"type"' not in message
    assert "a.py" in message and "value = 1" in message


def test_a_trimmed_read_keeps_the_full_content_behind_a_spill_id(service):
    content = "".join(f"line {index} " + "x" * 80 + "\n" for index in range(1, 101))
    observation = {
        "path": "big.py", "content": content, "start_line": 1, "end_line": 100,
        "total_lines": 2000, "truncated": False, "language": "Python",
    }
    store = service._spill_store("sess-read-spill")
    bounded = service._bounded_observation(observation, 4000, spill=store)
    assert bounded["path"] == "big.py" and bounded["truncated"] is True
    assert bounded["end_line"] < 100 and bounded["next_start_line"] == bounded["end_line"] + 1
    assert bounded.get("spill_id")
    assert "spill.read" in bounded["hint"]
    page = store.read(bounded["spill_id"], offset=0, limit=20_000)
    assert page["text"] == content


def test_replacing_a_large_file_with_file_write_adds_a_review_hint(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / "big.txt").write_text(
        "".join(f"old line {index}\n" for index in range(80)), encoding="utf-8")
    replacement = "".join(f"new line {index}\n" for index in range(80))
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "file.write", "input": {
            "path": "big.txt", "content": replacement}}),
        '{"final": "Rewrote it."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Rewrite", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])

    assert final["status"] == "completed", final.get("error")
    result = next(event for event in final["events"] if event["type"] == "tool_result")
    assert result["ok"] is True
    assert "large existing file" in result["output"]["hint"]


def test_screen_capture_saves_a_preview_and_records_a_lesson(tmp_path, monkeypatch):
    from mariana.studio.lessons import LessonStore

    monkeypatch.setenv("MARIANA_AGENT_ALLOW_OS", "1")
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    lessons = LessonStore(tmp_path / "lessons")
    root = tmp_path / "ide"
    root.mkdir()
    service = IdeService(root, ScriptedGateway([]), skills_roots=[], lessons=lessons)
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    calls = []

    def fake_capture(path, window=""):
        calls.append((Path(path), window))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(png)
        return {"method": "import", "window": window or "root"}

    monkeypatch.setattr(ide_module, "capture_screen", fake_capture)
    try:
        workspace = make_workspace(service)
        run = IdeRun("ide-run-capture", "ide-session", workspace["id"], "look")
        observation, ok, _change, _arguments = service._screen_capture_tool(
            run, workspace["id"], {})
        assert ok is True
        assert observation["path"].startswith(".mariana/screenshots/")
        assert observation["mime"] == "image/png" and observation["method"] == "import"
        assert observation["width"] == 1 and observation["height"] == 1
        assert calls and calls[0][0].name.endswith(".png")
        session = {"transcript": [], "changes": {}}
        service._complete_tool(run, session, "screen.capture", {}, "call-1", 1,
                               observation, True, None, False, "sig",
                               workspace_id=workspace["id"])
        step = session["transcript"][-1]
        assert step["preview"]["data_url"].startswith("data:image/png;base64,")
        listed = lessons.list(workspace_id=workspace["id"])["lessons"]
        assert any("import" in lesson["text"] for lesson in listed)
        assert "screen.capture" in [tool["id"] for tool in service._tools_for_mode("auto")]
    finally:
        service.close()


class _BudgetGateway(ScriptedGateway):
    """A gateway whose catalog reports a specific context window and output limit."""

    def __init__(self, replies, window, output=4_096):
        super().__init__(replies)
        self.window = window
        self.output = output

    def catalog(self, force=False):
        detail = {"max_output_tokens": self.output}
        if self.window is not None:
            detail["context_window"] = self.window
        return [{"id": "fake-coder", "name": "Fake coder", "available": True,
                 "capabilities": {"chat": True}, "reason": "", "detail": detail}]


def _started_event(final):
    return next(event for event in final["events"] if event["type"] == "run_started")


def test_default_run_budget_scales_with_the_model_context_window(service):
    workspace = make_workspace(service)
    service.gateway = _BudgetGateway(['{"final": "Large done."}'], 1_000_000)
    started = service.start_run(workspace["id"], {"message": "Work", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    event = _started_event(final)
    assert event["max_steps"] > ide_module.DEFAULT_MAX_STEPS
    assert event["max_seconds"] > ide_module.DEFAULT_MAX_SECONDS
    assert event["budget_basis"]["context_known"] is True
    assert event["budget_basis"]["context_window"] == 1_000_000
    assert "1,000,000-token context" in event["budget_basis"]["reason"]

    service.gateway = _BudgetGateway(['{"final": "Small done."}'], 8_192)
    started = service.start_run(workspace["id"], {"message": "Small", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    small = _started_event(final)
    assert small["max_steps"] < ide_module.DEFAULT_MAX_STEPS
    assert small["max_seconds"] < ide_module.DEFAULT_MAX_SECONDS
    assert "8,192-token context" in small["budget_basis"]["reason"]


def test_unknown_context_keeps_the_standard_run_budget(service):
    workspace = make_workspace(service)
    service.gateway = ScriptedGateway(['{"final": "Standard done."}'])
    started = service.start_run(workspace["id"], {"message": "Work", "mode": "ask"})
    final = run_until_finished(service, started["run"]["id"])
    event = _started_event(final)
    assert event["max_steps"] == ide_module.DEFAULT_MAX_STEPS
    assert event["max_seconds"] == ide_module.DEFAULT_MAX_SECONDS
    assert event["budget_basis"]["context_known"] is False


def test_explicit_and_profile_budgets_override_the_dynamic_default(tmp_path):
    gateway = _BudgetGateway(['{"final": "One."}', '{"final": "Two."}', '{"final": "Three."}'],
                             1_000_000)
    service = IdeService(tmp_path, gateway, skills_roots=[], settings={
        "agent_profiles": {"brief": {"max_steps": 5, "max_seconds": 120}},
    })
    try:
        workspace = make_workspace(service)
        started = service.start_run(workspace["id"], {
            "message": "Explicit", "mode": "ask", "max_steps": 3, "max_seconds": 45})
        event = _started_event(run_until_finished(service, started["run"]["id"]))
        assert event["max_steps"] == 3 and event["max_seconds"] == 45
        assert event["budget_basis"]["explicit"] == {"max_steps": True, "max_seconds": True}

        started = service.start_run(workspace["id"], {
            "message": "Profile", "mode": "ask", "profile": "brief"})
        profiled = _started_event(run_until_finished(service, started["run"]["id"]))
        assert profiled["max_steps"] == 5 and profiled["max_seconds"] == 120
        assert profiled["budget_basis"]["profile"] == "brief"
        assert profiled["budget_basis"]["profile_override"] is True

        started = service.start_run(workspace["id"], {
            "message": "Profile with explicit", "mode": "ask", "profile": "brief",
            "max_steps": 2})
        mixed = _started_event(run_until_finished(service, started["run"]["id"]))
        assert mixed["max_steps"] == 2 and mixed["max_seconds"] == 120
        assert mixed["budget_basis"]["explicit"]["max_steps"] is True
        assert mixed["budget_basis"]["explicit"]["max_seconds"] is False
    finally:
        service.close()


def test_context_budget_reports_the_dynamic_run_limits(service):
    workspace = make_workspace(service)
    service.gateway = _BudgetGateway([], 1_000_000)
    budget = service.context_budget(workspace["id"], {"message": "Estimate", "mode": "ask"})
    limits = budget["run_limits"]
    assert limits["context_known"] is True and limits["context_window"] == 1_000_000
    assert limits["max_steps"] > ide_module.DEFAULT_MAX_STEPS
    assert "reason" in limits


def test_send_message_lets_the_server_choose_the_run_budget():
    block = ide_js_block("async function sendMessage(", "\n  async function ")
    assert "max_steps:" not in block and "max_seconds:" not in block
    assert "auto_continue: true" in block


_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


def _fake_pillow(monkeypatch, grab=None, image_cls=None):
    import types

    module = types.ModuleType("PIL")
    class FakeGrab:
        @staticmethod
        def grab(**kwargs):
            if grab is not None:
                return grab(**kwargs)
            return (image_cls or FakeImage)()
    class FakeImage:
        def save(self, path, format="PNG"):
            Path(path).write_bytes(_PNG_BYTES)
    module.ImageGrab = FakeGrab
    monkeypatch.setitem(sys.modules, "PIL", module)
    return module


def test_region_parsing_and_window_region_exclusion(tmp_path):
    assert ide_module._parse_region("0,0,1280,720") == (0, 0, 1280, 720)
    assert ide_module._parse_region({"x": 1, "y": 2, "width": 3, "height": 4}) == (1, 2, 3, 4)
    assert ide_module._parse_region("10 20 30 40") == (10, 20, 30, 40)
    assert ide_module._parse_region("") is None
    with pytest.raises(ValueError, match="four integers"):
        ide_module._parse_region("0,0,10")
    with pytest.raises(ValueError, match="positive"):
        ide_module._parse_region("0,0,0,10")
    with pytest.raises(ValueError, match="either window or region"):
        ide_module.capture_screen(tmp_path / "x.png", window="active", region="0,0,10,10")


def test_x11_screen_capture_uses_image_magick_and_reports_method(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    binaries = {"import": "/usr/bin/import", "scrot": "/usr/bin/scrot"}
    monkeypatch.setattr(ide_module.shutil, "which", lambda name: binaries.get(name))
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(_PNG_BYTES)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ide_module.subprocess, "run", fake_run)
    result = ide_module.capture_screen(tmp_path / "shot.png")
    assert result["method"] == "import-root" and result["platform"] == "linux"
    assert result["window"] == "screen" and result["bytes"] == len(_PNG_BYTES)
    assert calls[0][:3] == ["/usr/bin/import", "-window", "root"]


def test_x11_window_capture_resolves_active_and_title(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setattr(ide_module.shutil, "which",
                        lambda name: "/usr/bin/import" if name == "import" else None)
    monkeypatch.setattr(ide_module, "_x11_active_window", lambda: "0x2a")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(_PNG_BYTES)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ide_module.subprocess, "run", fake_run)
    active = ide_module.capture_screen(tmp_path / "a.png", window="active")
    assert active["method"] == "import-window" and calls[-1][:3] == [
        "/usr/bin/import", "-window", "0x2a"]
    monkeypatch.setattr(ide_module.shutil, "which", lambda name: {
        "import": "/usr/bin/import", "xdotool": "/usr/bin/xdotool",
    }.get(name))
    monkeypatch.setattr(ide_module, "_x11_run",
                        lambda args, timeout=5.0: "0x3b\n0x4c\n"
                        if "search" in args and "Editor" in args else "")
    titled = ide_module.capture_screen(tmp_path / "t.png", window="Editor")
    assert titled["method"] == "import-window" and "0x4c" in calls[-1]
    with pytest.raises(ValueError, match="No window matches"):
        ide_module.capture_screen(tmp_path / "m.png", window="Missing")


def test_x11_screen_capture_supports_region_and_scrot_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setattr(ide_module.shutil, "which",
                        lambda name: "/usr/bin/scrot" if name == "scrot" else None)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(_PNG_BYTES)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ide_module.subprocess, "run", fake_run)
    result = ide_module.capture_screen(tmp_path / "r.png", region="10,20,300,200")
    assert result["method"] == "scrot-region" and result["region"] == "10,20,300,200"
    assert calls[0][:3] == ["/usr/bin/scrot", "-o", "-a"]
    assert calls[0][3] == "10,20,300,200"


def test_wayland_capture_uses_compositor_geometry_for_the_active_window(tmp_path, monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(ide_module.shutil, "which", lambda name: {
        "grim": "/usr/bin/grim", "hyprctl": "/usr/bin/hyprctl"}.get(name))
    monkeypatch.setattr(ide_module, "_x11_run", lambda args, timeout=5.0: json.dumps({
        "at": [10, 20], "size": [640, 480], "title": "Editor", "class": "code"})
        if "hyprctl" in args[0] else "")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(_PNG_BYTES)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ide_module.subprocess, "run", fake_run)
    result = ide_module.capture_screen(tmp_path / "w.png", window="active")
    assert result["method"] == "grim-window"
    assert calls[0] == ["/usr/bin/grim", "-g", "10,20 640x480", str(tmp_path / "w.png")]


def test_wayland_sway_tree_resolves_titles_and_active_node():
    tree = {"type": "root", "nodes": [{"type": "output", "nodes": [
        {"type": "con", "app_id": "firefox", "name": "Docs", "focused": False,
         "rect": {"x": 0, "y": 0, "width": 800, "height": 600}},
        {"type": "con", "app_id": "editor", "name": "main.py", "focused": True,
         "rect": {"x": 5, "y": 6, "width": 640, "height": 480}},
    ]}]}
    import mariana.studio.ide as module
    original_which = module.shutil.which
    original_run = module._x11_run
    module.shutil.which = lambda name: "/usr/bin/swaymsg" if name == "swaymsg" else None
    module._x11_run = lambda args, timeout=5.0: json.dumps(tree)
    try:
        active = module._wayland_window_geometry("active")
        assert active["x"] == 5 and active["w"] == 640 and active["compositor"] == "sway"
        titled = module._wayland_window_geometry("Docs")
        assert titled["class"] == "firefox" and titled["h"] == 600
        assert module._wayland_window_geometry("missing-title") is None
    finally:
        module.shutil.which = original_which
        module._x11_run = original_run


def test_headless_capture_reports_an_actionable_hint(tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    monkeypatch.setattr(ide_module.shutil, "which", lambda name: None)
    _fake_pillow(monkeypatch, grab=lambda **kwargs: (_ for _ in ()).throw(
        RuntimeError("no display")))
    with pytest.raises(ValueError, match="No display session"):
        ide_module.capture_screen(tmp_path / "none.png")


def test_macos_capture_uses_screencapture_for_screen_region_and_window(tmp_path, monkeypatch):
    monkeypatch.setattr(ide_module.sys, "platform", "darwin")
    monkeypatch.setattr(ide_module.shutil, "which",
                        lambda name: "/usr/bin/screencapture" if name == "screencapture" else None)
    monkeypatch.setattr(ide_module, "_macos_window_id",
                        lambda value: "12345" if value == "active" else "")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(_PNG_BYTES)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ide_module.subprocess, "run", fake_run)
    screen = ide_module.capture_screen(tmp_path / "s.png")
    assert screen["method"] == "screencapture" and screen["platform"] == "macos"
    assert calls[-1] == ["/usr/bin/screencapture", "-x", str(tmp_path / "s.png")]
    cropped = ide_module.capture_screen(tmp_path / "r.png", region="10,20,300,200")
    assert cropped["method"] == "screencapture-region"
    assert calls[-1][:4] == ["/usr/bin/screencapture", "-x", "-R", "10,20,300,200"]
    window = ide_module.capture_screen(tmp_path / "w.png", window="active")
    assert window["method"] == "screencapture-window"
    assert "-l" in calls[-1] and "12345" in calls[-1]


def test_windows_capture_uses_dpi_aware_pillow_for_screen_and_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(ide_module, "_windows_hwnd",
                        lambda value, kind: 0 if value == "no such window" else 4242)
    monkeypatch.setattr(ide_module, "_windows_rect", lambda hwnd: (1, 2, 101, 52))
    grabs = []

    class FakeImage:
        def save(self, path, format="PNG"):
            Path(path).write_bytes(_PNG_BYTES)

    def grab(**kwargs):
        grabs.append(kwargs)
        return FakeImage()

    _fake_pillow(monkeypatch, grab=grab)
    failures: list[str] = []
    window = ide_module._windows_capture(tmp_path / "win.png", "active", None, failures)
    assert window["method"] == "pillow-window"
    assert grabs[-1] == {"all_screens": True, "bbox": (1, 2, 101, 52)}
    screen = ide_module._windows_capture(tmp_path / "scr.png", "", (0, 0, 640, 480), failures)
    assert screen["method"] == "pillow-region"
    assert grabs[-1]["bbox"] == (0, 0, 640, 480)
    missing = ide_module._windows_capture(tmp_path / "no.png", "no such window", None, failures)
    assert missing is None and "no such window" in failures[-1]


def test_windows_capture_falls_back_to_powershell_without_pillow(tmp_path, monkeypatch):
    _fake_pillow(monkeypatch, grab=lambda **kwargs: (_ for _ in ()).throw(
        RuntimeError("pillow unavailable")))
    monkeypatch.setattr(ide_module.shutil, "which",
                        lambda name: "/usr/bin/pwsh" if name in {"pwsh", "pwsh.exe"} else None)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        out = Path(command[-1]) if False else tmp_path / "ps.png"
        out.write_bytes(_PNG_BYTES)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ide_module.subprocess, "run", fake_run)
    failures: list[str] = []
    result = ide_module._windows_capture(tmp_path / "ps.png", "", None, failures)
    assert result["method"] == "powershell"
    assert calls[0][0] == "/usr/bin/pwsh" and "CopyFromScreen" in calls[0][-1]


def test_screen_capture_tool_forwards_region_and_records_platform(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_OS", "1")
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    service = IdeService(tmp_path / "ide", ScriptedGateway([]), skills_roots=[])
    seen = []

    def fake_capture(path, window="", region=None):
        seen.append((window, region))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(_PNG_BYTES)
        return {"method": "grim-region", "region": region, "platform": "linux"}

    monkeypatch.setattr(ide_module, "capture_screen", fake_capture)
    try:
        workspace = make_workspace(service)
        run = IdeRun("ide-run-region", "ide-session", workspace["id"], "look")
        observation, ok, _change, _arguments = service._screen_capture_tool(
            run, workspace["id"], {"region": "0,0,10,10"})
        assert ok is True and observed_ok(observation)
        assert observation["region"] == "0,0,10,10" and observation["platform"] == "linux"
        assert seen == [("", "0,0,10,10")]
    finally:
        service.close()


def observed_ok(observation):
    return observation.get("ok") is True and observation["width"] == 1


def test_x11_active_window_falls_back_to_scrot_without_window_lookup_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setattr(ide_module.shutil, "which",
                        lambda name: "/usr/bin/scrot" if name == "scrot" else None)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(_PNG_BYTES)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ide_module.subprocess, "run", fake_run)
    result = ide_module.capture_screen(tmp_path / "active.png", window="active")
    assert result["method"] == "scrot-active"
    assert calls[0][:3] == ["/usr/bin/scrot", "-o", "-u"]


def test_data_archive_and_patch_tools_follow_ide_modes(service):
    ask = {tool["id"] for tool in service._tools_for_mode("ask")}
    edit = {tool["id"] for tool in service._tools_for_mode("edit")}
    auto = {tool["id"] for tool in service._tools_for_mode("auto")}
    reads = {"json.query", "json.validate", "text.diff", "code.symbols",
             "archive.list", "time.calc"}
    assert reads <= ask and reads <= edit and reads <= auto
    assert "file.patch" not in ask and "file.patch" in edit
    assert {"file.move", "file.copy", "csv.write", "archive.create"} <= edit
    assert "archive.extract" not in edit and "archive.extract" in auto
    assert "file.patch" in auto and "file.move" in auto


def test_multi_file_patch_writes_are_snapshotted_and_revertible(service):
    workspace = make_workspace(service)
    root = service.workspace_path(workspace["id"])
    (root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    (root / "b.txt").write_text("beta\n", encoding="utf-8")
    diff = ("--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n"
            "--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-beta\n+BETA\n")
    service.gateway = ScriptedGateway([
        json.dumps({"tool": "file.patch", "input": {"diff": diff}}),
        '{"final": "Patched both files."}',
    ])
    started = service.start_run(workspace["id"], {"message": "Patch both", "mode": "edit"})
    final = run_until_finished(service, started["run"]["id"])
    assert final["status"] == "completed", final.get("error")
    results = [event for event in final["events"] if event["type"] == "tool_result"]
    assert results and results[0]["ok"] is True, results
    assert (root / "a.txt").read_text(encoding="utf-8") == "one\nTWO\n"
    assert (root / "b.txt").read_text(encoding="utf-8") == "BETA\n"
    review = service.review(started["session"]["id"])
    assert {item["path"] for item in review["files"]} == {"a.txt", "b.txt"}
    assert review["changed"] == 2
    service.revert_session(started["session"]["id"])
    assert (root / "a.txt").read_text(encoding="utf-8") == "one\ntwo\n"
    assert (root / "b.txt").read_text(encoding="utf-8") == "beta\n"
