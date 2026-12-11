"""Workbench context packaging and the browser-to-skill draft flow."""

from __future__ import annotations

import json

import pytest

from mariana.studio.skills import SkillStore
from mariana.studio.workbench import WorkbenchService


class FakeBrowser:
    def __init__(self, running=True):
        self.running = running
        self.calls = []

    def status(self):
        return {"available": True, "running": self.running, "url": "https://example.test/doc",
                "title": "Example docs", "install_hint": ""}

    def fetch(self, params=None):
        self.calls.append(params)
        return {"url": "https://example.test/doc", "title": "Example docs",
                "text": "Step one. Step two.", "chars": 20, "truncated": False,
                "links": [{"text": "More", "href": "https://example.test/more"}]}


class FakeSession:
    cwd = "/project"
    output = ["$ pytest -q\n", "3 passed\n"]


class FakeTerminal:
    def enabled(self):
        return True

    def shell(self):
        return "/bin/sh"

    def list(self):
        return [{"id": "t1"}]

    def get(self, session_id):
        return FakeSession()


class FakeGateway:
    def __init__(self):
        self.config = None

    def chat(self, config):
        self.config = config
        return {"reply": "Use the search box."}

    def prepare(self, config):
        self.prepared = config

    def stream(self, config, cancelled=None):
        yield {"type": "start"}
        yield {"type": "delta", "text": "Use "}
        yield {"type": "delta", "text": "the search box."}
        yield {"type": "done", "reply": "Use the search box."}


def service(tmp_path, running=True):
    gateway = FakeGateway()
    workbench = WorkbenchService(tmp_path, gateway, settings=lambda: {}, browser=FakeBrowser(running),
                                 terminal=FakeTerminal())
    return workbench, gateway


def test_capture_reads_the_shared_page(tmp_path):
    workbench, _ = service(tmp_path)
    capture = workbench.capture(include_links=True)
    assert capture["url"] == "https://example.test/doc"
    assert capture["text"] == "Step one. Step two."
    assert capture["links"][0]["href"] == "https://example.test/more"


def test_capture_requires_an_open_browser(tmp_path):
    workbench, _ = service(tmp_path, running=False)
    with pytest.raises(Exception, match="Open the browser panel first"):
        workbench.capture()


def test_assistant_context_includes_page_and_terminal(tmp_path):
    workbench, gateway = service(tmp_path)
    config = workbench.config_for(
        "Where do I search?", include_browser=True, include_terminal=True,
        terminal_session="t1", view="skills")
    system = config["messages"][0]["content"]
    assert "Example docs" in system and "Step one" in system
    assert "Terminal output" in system and "3 passed" in system
    assert "skills workspace" in system
    assert config["messages"][-1] == {"role": "user", "content": "Where do I search?"}


def test_assistant_rejects_empty_prompts(tmp_path):
    workbench, _ = service(tmp_path)
    with pytest.raises(Exception, match="Ask the assistant a question"):
        workbench.config_for("  ")


class DraftGateway:
    def catalog(self):
        return [{"id": "fake", "name": "Fake model", "available": True,
                 "capabilities": {"chat": True}}]

    def chat(self, config):
        system = config.get("system_prompt") or ""
        if "security reviewer" in system:
            return {"reply": json.dumps({
                "verdict": "safe", "summary": "No risky instructions.", "flags": [],
                "recommendation": "Load it.",
            })}
        return {"reply": json.dumps({
            "name": "Search the docs",
            "description": "Find an answer in the example documentation.",
            "tags": ["docs", "search"],
            "content": "---\nname: search-the-docs\ndescription: Find an answer.\n---\n\n"
                       "1. Open the search box.\n2. Enter the task wording.\n",
        })}


def test_browser_page_becomes_a_reviewed_installable_skill(tmp_path):
    store = SkillStore(tmp_path, DraftGateway())
    proposal = store.draft_from_page(
        "Example docs", "https://example.test/doc", "Step one. Step two.")
    assert proposal["id"] == "search-the-docs"
    assert proposal["tags"] == ["docs", "search"]
    assert proposal["content"].startswith("---")
    assert "Source: https://example.test/doc" in proposal["content"]
    assert store._installed() == []

    review = store.review(proposal["id"], proposal["content"])
    assert review["verdict"] == "safe"
    installed = store.install(proposal["id"], proposal["content"],
                              proposal["name"], proposal["description"])
    assert installed["enabled"] is True
    assert installed["name"] == "Search the docs"
    assert [item["id"] for item in store._installed()] == ["search-the-docs"]


def test_an_empty_page_cannot_become_a_skill(tmp_path):
    store = SkillStore(tmp_path, DraftGateway())
    with pytest.raises(Exception, match="no readable text"):
        store.draft_from_page("Blank", "https://example.test", "   ")
