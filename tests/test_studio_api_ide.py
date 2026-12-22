"""IDE HTTP routes: workspace files, search, sessions, runs and the event stream."""

from __future__ import annotations

import json
import threading
import shlex
import shutil
import subprocess
import sys

from mariana.studio import browser as browser_module
from tests.helpers import read_events, request, request_error, studio, wait_for


class ScriptedGateway:
    def __init__(self, replies):
        self.replies = list(replies)

    def catalog(self, force=False):
        return [{"id": "fake-coder", "name": "Fake coder", "available": True,
                 "capabilities": {"chat": True}}]

    def chat(self, config):
        return {"reply": '"Route title"'}

    def stream(self, config, cancelled=None):
        reply = self.replies.pop(0) if self.replies else '{"final": "done"}'
        yield {"type": "start", "model_id": "fake-coder", "model": "fake"}
        yield {"type": "delta", "text": reply}
        yield {"type": "done", "reply": reply, "usage": {"completion_tokens": 2},
               "elapsed": 0.01}


class BlockingGateway(ScriptedGateway):
    """Hold the first model turn open so a route can steer the run."""

    def __init__(self):
        super().__init__([])
        self.started = threading.Event()
        self.release = threading.Event()

    def stream(self, config, cancelled=None):
        self.started.set()
        self.release.wait(5)
        yield {"type": "done", "reply": '{"final": "done"}', "usage": {}}


class NoModelGateway:
    def catalog(self, force=False):
        return []


def create(base, name="api-demo"):
    response = request(base + "/api/ide/workspaces", {"name": name, "template": "python"})
    return response["workspace"]


def wait_for_run(base, run_id, timeout=10.0):
    return wait_for(lambda: (lambda run: run if run["status"] in
                             {"completed", "failed", "cancelled"} else None)(
        request(base + f"/api/ide/runs/{run_id}")), timeout=timeout)


def test_terminal_route_streams_a_workspace_command(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    with studio(tmp_path) as (_, base):
        workspace = create(base)
        code = "print('terminal-route-ok')"
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
        events = read_events(
            base + f"/api/ide/workspaces/{workspace['id']}/terminal",
            {"command": command}, limit=20,
        )
        text = "".join(event.get("text", "") for event in events
                       if isinstance(event, dict) and event.get("type") == "output")
        assert "terminal-route-ok" in text
        done = [event for event in events if isinstance(event, dict)
                and event.get("type") == "done"][-1]
        assert done["ok"] is True and done["returncode"] == 0


def test_ide_discovery_and_workspace_file_routes(tmp_path):
    with studio(tmp_path) as (_, base):
        overview = request(base + "/api/ide")
        assert overview["protocol"] == "IDE"
        assert {mode["id"] for mode in overview["modes"]} == {"ask", "edit", "auto"}
        assert "file.edit" in overview["tool_schemas"]
        assert "agent.swarm" in overview["tool_schemas"]
        assert "agent.spawn" not in overview["tool_schemas"]
        assert "task" in {param["key"]
                           for param in overview["tool_schemas"]["agent.swarm"]["params"]}
        assert overview["features"]["context_consolidation"] is True
        assert overview["features"]["research_swarm"] is True
        assert overview["features"]["live_workspace_changes"] is True
        assert overview["features"]["follow_agent"] is True
        assert overview["features"]["swarm_delegation"] is True
        assert overview["features"]["subagents"] is True
        assert overview["features"]["worktrees"] is True
        assert "agent.delegate" in overview["tool_schemas"]
        assert "go_to_definition" in overview["tool_schemas"]
        assert "permission_request" in overview["event_types"]
        assert "elicitation_request" in overview["event_types"]
        assert "tool_preview" in overview["event_types"]
        assert "tool_stop" in overview["event_types"]
        assert overview["features"]["live_edit_preview"] is True
        assert overview["features"]["tool_stop"] is True
        assert overview["profiles"] == []
        assert "context_consolidated" in overview["event_types"]
        assert "The **IDE** workspace" in request(base + "/api/ide/spec")
        voice = request(base + "/api/ide/voice")
        assert "available" in voice and voice["max_bytes"] > 0
        assert "models" in voice and voice["default_model"]

        workspace = create(base)
        assert workspace["files"] >= 3
        listing = request(base + "/api/ide/workspaces")
        assert workspace["id"] in {item["id"] for item in listing["workspaces"]}

        tree = request(base + f"/api/ide/workspaces/{workspace['id']}/tree")
        assert tree["files"] >= 3 and tree["children"]
        data = request(base + f"/api/ide/workspaces/{workspace['id']}/file?path=main.py")
        assert "def greet" in data["content"]
        preview = request(base + f"/api/ide/workspaces/{workspace['id']}/preview?path=main.py")
        assert preview["kind"] == "text" and preview["hex"].startswith("00000000")
        assert "def greet" in preview["content"]
        request(base + f"/api/ide/workspaces/{workspace['id']}/file", {
            "path": ".agents/skills/review/SKILL.md",
            "content": "---\nname: Review\ndescription: Check a diff\n---\nRead the change.\n",
            "version": "",
        }, method="PUT")
        skills = request(base + f"/api/ide/workspaces/{workspace['id']}/skills")["skills"]
        assert any(item["id"] == "review" and item["scope"] == "workspace" for item in skills)
        assert "skill.read" in overview["tool_schemas"]
        skill = request(base + f"/api/ide/workspaces/{workspace['id']}/skills/review")["skill"]
        assert "Read the change." in skill["instructions"]
        request(base + f"/api/ide/workspaces/{workspace['id']}/skills/review", {
            "name": "Review", "description": "Check a diff",
            "instructions": "Read the change and the tests.",
        }, method="PUT")
        created_skill = request(base + f"/api/ide/workspaces/{workspace['id']}/skills", {
            "name": "Release notes", "description": "Ship it",
            "instructions": "# Steps\nRead the changelog.",
        })["skill"]
        assert created_skill["id"] == "release-notes"
        request(base + f"/api/ide/workspaces/{workspace['id']}/skills/release-notes",
                method="DELETE")
        status, _ = request_error(
            base + f"/api/ide/workspaces/{workspace['id']}/skills/release-notes")
        assert status == 404

        saved = request(base + f"/api/ide/workspaces/{workspace['id']}/file", {
            "path": "main.py", "content": "print('api')\n", "version": data["version"],
        }, method="PUT")
        assert saved["written"] and saved["version"] != data["version"]
        status, error = request_error(base + f"/api/ide/workspaces/{workspace['id']}/file", {
            "path": "main.py", "content": "stale\n", "version": data["version"],
        }, method="PUT")
        assert status == 409 and "reload" in error["error"]

        found = request(base + f"/api/ide/workspaces/{workspace['id']}/search",
                        {"query": "api", "regex": False})
        assert found["matches"] and found["matches"][0]["path"] == "main.py"
        diagnostics = request(base + f"/api/ide/workspaces/{workspace['id']}/diagnostics", {})
        assert diagnostics["ok"] is True and diagnostics["files_checked"] >= 1
        one_file = request(base + f"/api/ide/workspaces/{workspace['id']}/diagnostics",
                          {"path": "main.py"})
        assert one_file["files_checked"] == 1
        request(base + f"/api/ide/workspaces/{workspace['id']}/file", {
            "path": "broken.json", "content": "{", "version": "",
        }, method="PUT")
        broken = request(base + f"/api/ide/workspaces/{workspace['id']}/diagnostics",
                         {"path": "broken.json"})
        assert broken["ok"] is False
        assert broken["issues"][0]["path"] == "broken.json"

        request(base + f"/api/ide/workspaces/{workspace['id']}/file?path=main.py",
                method="DELETE")
        status, error = request_error(
            base + f"/api/ide/workspaces/{workspace['id']}/file?path=main.py")
        assert status == 404
        request(base + f"/api/ide/workspaces/{workspace['id']}", method="DELETE")
        status, error = request_error(base + f"/api/ide/workspaces/{workspace['id']}/tree")
        assert status == 404


def test_skill_editor_get_then_put_keeps_a_long_instructions_body(tmp_path):
    with studio(tmp_path) as (_, base):
        workspace = create(base, "skill-round-trip")
        body = "\n".join(f"Step {index}: keep this line." for index in range(400))
        created = request(base + f"/api/ide/workspaces/{workspace['id']}/skills", {
            "name": "Long skill", "description": "A long editor body", "instructions": body,
        })["skill"]
        assert len(body) > 5_000

        fetched = request(
            base + f"/api/ide/workspaces/{workspace['id']}/skills/{created['id']}")["skill"]
        assert fetched["instructions"] == body

        request(base + f"/api/ide/workspaces/{workspace['id']}/skills/{created['id']}", {
            "name": fetched["name"], "description": fetched["description"],
            "instructions": fetched["instructions"],
        }, method="PUT")
        saved = request(
            base + f"/api/ide/workspaces/{workspace['id']}/skills/{created['id']}")["skill"]
        assert saved["instructions"] == body
        assert saved["instructions"].endswith("Step 399: keep this line.")


def test_workspace_changes_route_reports_a_ready_reset(tmp_path):
    with studio(tmp_path) as (server, base):
        server.app.ide._watch_interval = 0.05
        workspace = create(base)
        ready = wait_for(
            lambda: (lambda data: data if data["ready"] else None)(
                request(base + f"/api/ide/workspaces/{workspace['id']}/changes")), timeout=5)
        assert ready["revision"] >= 1
        reset = request(base + f"/api/ide/workspaces/{workspace['id']}/changes?since=0")
        assert reset["reset"] is True and reset["changes"] == []
        status, _ = request_error(base + "/api/ide/workspaces/missing/changes")
        assert status == 404


def test_run_stream_session_and_revert_routes(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base)
        server.app.ide.gateway = ScriptedGateway([
            '{"tool": "file.edit", "input": {"path": "main.py", '
            '"old": "return f\\"Hello, {name}!\\"", "new": "return f\\"Hey, {name}!\\""}}',
            '{"final": "Renamed the greeting."}',
        ])
        started = request(base + f"/api/ide/workspaces/{workspace['id']}/runs", {
            "message": "Change the greeting", "mode": "edit",
        })
        run_id = started["run"]["id"]
        session_id = started["session"]["id"]
        events = read_events(base + f"/api/ide/runs/{run_id}/events", limit=200)
        assert any(event["type"] == "tool_call" for event in events)
        changed = next(event for event in events if event["type"] == "file_changed")
        assert changed["path"] == "main.py"
        assert changed["line"] >= 1
        assert changed["deleted"] is False
        assert changed["existed"] is True
        final = wait_for_run(base, run_id)
        assert final["status"] == "completed", final.get("error")
        assert "Renamed" in final["output"]

        session = request(base + f"/api/ide/sessions/{session_id}")["session"]
        assert session["transcript"] and session["changes"]["main.py"]["edits"] == 1
        assert session["changes"]["main.py"]["existed"] is True
        listed = request(base + f"/api/ide/workspaces/{workspace['id']}/sessions")
        assert session_id in {item["id"] for item in listed["sessions"]}
        assert "Hey, {name}" in request(
            base + f"/api/ide/workspaces/{workspace['id']}/file?path=main.py")["content"]

        reverted = request(base + f"/api/ide/sessions/{session_id}/revert", {})
        assert reverted == {"restored": 1, "deleted": 0, "skipped": 0}
        assert "Hello, {name}" in request(
            base + f"/api/ide/workspaces/{workspace['id']}/file?path=main.py")["content"]

        consolidated = request(base + f"/api/ide/sessions/{session_id}/consolidate", {})
        assert consolidated["consolidated"] is False

        request(base + f"/api/ide/sessions/{session_id}", method="DELETE")
        status, _ = request_error(base + f"/api/ide/sessions/{session_id}")
        assert status == 404


def test_workspace_operations_context_and_session_crud_routes(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base)
        root = request(base + f"/api/ide/workspaces/{workspace['id']}/tree?depth=1")
        assert root["children"]
        settings = request(base + f"/api/ide/workspaces/{workspace['id']}/settings")
        assert settings["excluded"] == []
        updated = request(base + f"/api/ide/workspaces/{workspace['id']}/settings", {
            "excluded": ["hidden"],
            "context": {"include": ["main.py"]},
        }, method="PUT")
        assert updated["excluded"] == ["hidden"]

        request(base + f"/api/ide/workspaces/{workspace['id']}/folder", {"path": "pkg/deep"})
        request(base + f"/api/ide/workspaces/{workspace['id']}/file", {
            "path": "pkg/deep/mod.py", "content": "x = 1\n", "version": "",
        }, method="PUT")
        found = request(base + f"/api/ide/workspaces/{workspace['id']}/files?query=mod")
        assert [item["path"] for item in found["files"]] == ["pkg/deep/mod.py"]
        moved = request(base + f"/api/ide/workspaces/{workspace['id']}/move", {
            "from": "pkg/deep/mod.py", "to": "pkg/deep/renamed.py",
        })
        assert moved["to"] == "pkg/deep/renamed.py"
        preview = request(base + f"/api/ide/workspaces/{workspace['id']}/context", {
            "context": {"include": ["pkg"], "exclude": []},
        })
        assert preview["selected"] == 1 and preview["files"][0]["path"] == "pkg/deep/renamed.py"

        session = server.app.ide._new_session(workspace["id"], "Route task", "edit", "")
        renamed = request(base + f"/api/ide/sessions/{session['id']}", {
            "title": "Renamed route", "pinned": True,
        }, method="PATCH")
        assert renamed["session"]["title"] == "Renamed route"
        assert renamed["session"]["pinned"] is True
        pinned = request(base + f"/api/ide/sessions/{session['id']}", {
            "context": {"include": ["main.py"], "exclude": ["pkg"]},
        }, method="PATCH")
        assert pinned["session"]["context"] == {"include": 1, "exclude": 1}
        copy = request(base + f"/api/ide/sessions/{session['id']}/duplicate", {})
        assert copy["session"]["id"] != session["id"]

        request(base + f"/api/ide/workspaces/{workspace['id']}/folder?path=pkg", method="DELETE")
        gone = request(base + f"/api/ide/workspaces/{workspace['id']}/files?query=renamed")
        assert gone["files"] == []


def test_tool_stop_route_stops_only_one_running_command(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIANA_AGENT_ALLOW_SHELL", "1")
    with studio(tmp_path) as (server, base):
        workspace = create(base, "tool-stop-route")
        server.app.ide.gateway = ScriptedGateway([
            json.dumps({"tool": "shell.exec", "input": {
                "command": "printf 'route-partial\\n'; sleep 5", "timeout": 20}}),
            '{"final": "Command stopped."}',
        ])
        started = request(base + f"/api/ide/workspaces/{workspace['id']}/runs", {
            "message": "Run a command", "mode": "auto",
        })
        run_id = started["run"]["id"]

        def ready():
            snapshot = request(base + f"/api/ide/runs/{run_id}")
            calls = [event for event in snapshot["events"] if event["type"] == "tool_call"]
            shown = [event for event in snapshot["events"]
                     if event["type"] == "tool_output"
                     and "route-partial" in str(event.get("text") or "")]
            return calls[-1]["call"] if calls and shown else None

        call_id = wait_for(ready, timeout=10)
        stopped = request(
            base + f"/api/ide/runs/{run_id}/tools/{call_id}/stop", {}, method="POST")
        assert stopped["stopped"] is True and stopped["call"] == call_id
        status, _ = request_error(
            base + f"/api/ide/runs/{run_id}/tools/missing/stop", {}, method="POST")
        assert status in {404, 409}
        final = wait_for_run(base, run_id)
        assert final["status"] == "completed", final.get("error")
        results = [event for event in final["events"] if event["type"] == "tool_result"]
        assert results and results[0]["stopped"] is True
        assert "route-partial" in (results[0]["output"].get("stdout") or "")


def test_run_without_a_chat_model_fails_with_actionable_events(tmp_path):
    with studio(tmp_path) as (server, base):
        server.app.ide.gateway = NoModelGateway()
        workspace = create(base)
        started = request(base + f"/api/ide/workspaces/{workspace['id']}/runs", {
            "message": "Do anything", "mode": "edit",
        })
        run = wait_for_run(base, started["run"]["id"])
        assert run["status"] == "failed"
        assert "No chat model" in run["error"]
        streamed = read_events(base + f"/api/ide/runs/{run['id']}/events", limit=100)
        assert any(event["type"] == "run_failed" for event in streamed)
        status, _ = request_error(base + f"/api/ide/runs/{run['id']}/cancel", {})
        assert status == 409


def test_steer_route_queues_a_message_for_a_live_run(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base, "steer-route")
        gateway = BlockingGateway()
        server.app.ide.gateway = gateway
        started = request(base + f"/api/ide/workspaces/{workspace['id']}/runs", {
            "message": "Read the entry point", "mode": "ask",
        })
        assert gateway.started.wait(5)
        queued = request(base + f"/api/ide/runs/{started['run']['id']}/steer", {
            "message": "Also mention the greeting",
        })
        assert queued["queued"] is True
        gateway.release.set()
        assert wait_for_run(base, started["run"]["id"])["status"] == "completed"

        status, error = request_error(base + f"/api/ide/runs/{started['run']['id']}/steer", {
            "message": "Too late",
        })
        assert status == 409 and "already finished" in error["error"]
        status, _ = request_error(base + f"/api/ide/runs/{started['run']['id']}/steer", {
            "message": "  ",
        })
        assert status == 400


def test_thread_routes_list_titles_continue_and_archive(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base, "threads-route")
        server.app.ide.gateway = ScriptedGateway(['{"final": "Done."}'])
        started = request(base + f"/api/ide/workspaces/{workspace['id']}/runs", {
            "message": "First route thread", "mode": "ask",
        })
        session_id = started["session"]["id"]
        assert wait_for_run(base, started["run"]["id"])["status"] == "completed"

        threads = request(base + "/api/ide/threads")
        row = next(item for item in threads["threads"] if item["id"] == session_id)
        assert row["workspace_name"] == "threads-route"

        titled = request(base + f"/api/ide/sessions/{session_id}/title", {})
        assert titled["session"]["title"] == "Route title"
        assert titled["session"]["titled"] is True

        continued = request(base + f"/api/ide/sessions/{session_id}/continue", {})
        new_id = continued["session"]["id"]
        assert new_id != session_id
        assert continued["session"]["title"].startswith("Continued:")

        request(base + f"/api/ide/sessions/{session_id}", {"archived": True}, method="PATCH")
        active = request(base + f"/api/ide/workspaces/{workspace['id']}/sessions")
        assert session_id not in {item["id"] for item in active["sessions"]}
        history = request(base + f"/api/ide/workspaces/{workspace['id']}/sessions?archived=1")
        assert session_id in {item["id"] for item in history["sessions"]}
        archived = request(base + "/api/ide/threads?archived=1")
        assert {item["id"] for item in archived["threads"]} == {session_id}
        assert {item["id"] for item in request(base + "/api/ide/threads?archived=0")["threads"]} \
            == {new_id}
        assert request(base + "/api/ide/threads?query=First")["threads"][0]["id"] == session_id


def test_review_routes_keep_and_revert_files_and_hunks(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base, "review-route")
        original = "\n".join(f"value-{index:02d}" for index in range(1, 41)) + "\n"
        request(base + f"/api/ide/workspaces/{workspace['id']}/file", {
            "path": "big.py", "content": original, "version": "",
        }, method="PUT")
        server.app.ide.gateway = ScriptedGateway([
            '{"tool": "file.edit", "input": {"path": "big.py", '
            '"old": "value-03", "new": "value-three"}}',
            '{"tool": "file.edit", "input": {"path": "big.py", '
            '"old": "value-35", "new": "value-thirty-five"}}',
            '{"final": "Edited two places."}',
        ])
        started = request(base + f"/api/ide/workspaces/{workspace['id']}/runs", {
            "message": "Edit two lines", "mode": "edit",
        })
        session_id = started["session"]["id"]
        assert wait_for_run(base, started["run"]["id"])["status"] == "completed"

        review = request(base + f"/api/ide/sessions/{session_id}/review")
        assert review["changed"] == 1 and len(review["files"][0]["hunks"]) == 2
        assert review["files"][0]["existed"] is True
        assert review["files"][0]["word_spans"]
        status, error = request_error(
            base + f"/api/ide/sessions/{session_id}/changes/hunks",
            {"path": "big.py", "action": "delete", "hunks": [0]})
        assert status == 400 and "keep or revert" in error["error"]
        kept = request(base + f"/api/ide/sessions/{session_id}/changes/hunks", {
            "path": "big.py", "action": "keep", "hunks": [0],
        })
        assert kept["files"][0]["accepted_hunks"] == [0]
        reverted = request(base + f"/api/ide/sessions/{session_id}/changes/hunks", {
            "path": "big.py", "action": "revert", "hunks": [1],
        })
        assert len(reverted["files"][0]["hunks"]) == 1
        content = request(base + f"/api/ide/workspaces/{workspace['id']}/file?path=big.py")["content"]
        assert "value-three" in content and "value-03" not in content
        assert "value-35" in content and "value-thirty-five" not in content

        accepted = request(base + f"/api/ide/sessions/{session_id}/changes/keep", {
            "path": "big.py",
        })
        assert accepted["files"][0]["accepted"] is True
        restored = request(base + f"/api/ide/sessions/{session_id}/changes/revert", {
            "path": "big.py",
        })
        assert restored["reverted"] is True and restored["review"]["files"] == []
        content = request(base + f"/api/ide/workspaces/{workspace['id']}/file?path=big.py")["content"]
        assert content == original

        status, error = request_error(
            base + f"/api/ide/sessions/{session_id}/changes/keep", {"path": "missing.py"})
        assert status == 404 and "no pending change" in error["error"]


def test_undo_reject_route_restores_the_last_rejected_change(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base, "undo-route")
        original = "\n".join(f"value-{index:02d}" for index in range(1, 11)) + "\n"
        request(base + f"/api/ide/workspaces/{workspace['id']}/file", {
            "path": "big.py", "content": original, "version": "",
        }, method="PUT")
        server.app.ide.gateway = ScriptedGateway([
            '{"tool": "file.edit", "input": {"path": "big.py", '
            '"old": "value-03", "new": "value-three"}}',
            '{"final": "Edited one line."}',
        ])
        started = request(base + f"/api/ide/workspaces/{workspace['id']}/runs", {
            "message": "Edit one line", "mode": "edit",
        })
        session_id = started["session"]["id"]
        assert wait_for_run(base, started["run"]["id"])["status"] == "completed"

        reverted = request(base + f"/api/ide/sessions/{session_id}/changes/revert", {
            "path": "big.py",
        })
        assert reverted["reverted"] is True
        content = request(base + f"/api/ide/workspaces/{workspace['id']}/file?path=big.py")["content"]
        assert content == original

        undone = request(base + f"/api/ide/sessions/{session_id}/changes/undo-reject", {})
        assert undone["undone"] is True and undone["paths"] == ["big.py"]
        assert undone["review"]["changed"] == 1
        assert undone["review"]["undo_available"] == 0
        content = request(base + f"/api/ide/workspaces/{workspace['id']}/file?path=big.py")["content"]
        assert "value-three" in content

        status, error = request_error(
            base + f"/api/ide/sessions/{session_id}/changes/undo-reject", {})
        assert status == 404 and "no rejected change" in error["error"]


def _git_repo(root):
    git = shutil.which("git")
    if not git:
        import pytest
        pytest.skip("git is not installed")

    def run(*arguments):
        completed = subprocess.run([git, *arguments], cwd=root, capture_output=True,
                                   text=True, timeout=30)
        assert completed.returncode == 0, completed.stderr or completed.stdout

    run("init", "-q")
    run("config", "user.email", "test@example.invalid")
    run("config", "user.name", "Mariana Test")
    (root / "README.md").write_text("# API demo\n", encoding="utf-8")
    run("add", "README.md")
    run("commit", "-q", "-m", "Initial commit")


def test_worktree_routes_create_list_and_remove(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base)
        root = server.app.ide.workspace_path(workspace["id"])
        _git_repo(root)
        created_worktree = request(
            base + f"/api/ide/workspaces/{workspace['id']}/worktrees", {"label": "review"})
        worktree_id = created_worktree["worktree"]["id"]
        assert worktree_id.startswith("wt-")
        assert created_worktree["workspace"]["worktree"]["parent_workspace_id"] == workspace["id"]
        listing = request(base + f"/api/ide/worktrees?workspace={workspace['id']}")
        assert [item["id"] for item in listing["worktrees"]] == [worktree_id]
        assert request(base + "/api/ide")["worktrees"][0]["id"] == worktree_id
        removed = request(base + f"/api/ide/worktrees/{worktree_id}?force=1", method="DELETE")
        assert removed["removed"] is True
        assert request(base + f"/api/ide/worktrees?workspace={workspace['id']}")["worktrees"] == []


def test_browser_panel_routes_report_availability_and_install_hint(tmp_path, monkeypatch):
    with studio(tmp_path) as (_, base):
        monkeypatch.setattr(browser_module, "playwright_available", lambda: False)
        status = request(base + "/api/ide/browser")["browser"]
        assert status["available"] is False
        assert "pip install playwright" in status["reason"]
        assert request(base + "/api/ide")["browser"]["available"] is False

        code, body = request_error(base + "/api/ide/browser/start", {})
        assert code == 503 and body["code"] == "unavailable"
        code, body = request_error(base + "/api/ide/browser/frame")
        assert code == 409 and body["code"] == "conflict"
        code, body = request_error(base + "/api/ide/browser/open",
                                   {"url": "javascript:alert(1)"})
        assert code == 400 and body["code"] == "bad_request"
        code, body = request_error(base + "/api/ide/browser/open",
                                   {"url": "https://about:blank"})
        assert code == 400 and "port" in body["error"]
        code, body = request_error(base + "/api/ide/browser/open",
                                   {"url": "https://example.com/" + "a" * 3_000})
        assert code == 400 and body["code"] == "bad_request"
        code, body = request_error(base + "/api/ide/browser/input",
                                   {"kind": "key", "key": ""})
        assert code == 400 and body["code"] == "bad_request"
        code, body = request_error(base + "/api/ide/browser/action",
                                   {"action": "evaluate"})
        assert code == 400 and body["code"] == "bad_request"
        code, body = request_error(base + "/api/ide/browser/context",
                                   {"action": "evaluate"})
        assert code == 400 and body["code"] == "bad_request"
        code, body = request_error(base + "/api/ide/browser/session",
                                   {"action": "steal"})
        assert code == 400 and body["code"] == "bad_request"


def test_memory_routes_read_forget_and_clear(tmp_path):
    with studio(tmp_path) as (server, base):
        workspace = create(base)
        server.app.ide._remember(
            workspace["id"], "Use the repository virtualenv for every command.",
            layer="semantic", key="workspace.virtualenv", importance=0.9)
        memory = request(base + f"/api/ide/workspaces/{workspace['id']}/memory")
        assert memory["count"] == 1
        item = memory["items"][0]
        assert item["key"] == "workspace.virtualenv"
        removed = request(
            base + f"/api/ide/workspaces/{workspace['id']}/memory/{item['id']}",
            method="DELETE")
        assert removed["removed"] is True
        assert request(
            base + f"/api/ide/workspaces/{workspace['id']}/memory")["count"] == 0
        server.app.ide._remember(workspace["id"], "another fact", importance=0.5)
        cleared = request(
            base + f"/api/ide/workspaces/{workspace['id']}/memory", method="DELETE")
        assert cleared["cleared"] is True
        assert request(
            base + f"/api/ide/workspaces/{workspace['id']}/memory")["count"] == 0


def test_voice_install_route_starts_the_local_transcription_group(tmp_path, monkeypatch):
    (tmp_path / "agent-workspace").mkdir()
    (tmp_path / "agent-workspace" / "settings.json").write_text(
        json.dumps({"auto_install_dependencies": False, "discover_local": False}),
        encoding="utf-8",
    )
    with studio(tmp_path) as (server, base):
        app = server.app
        monkeypatch.setattr(app.dependencies, "_installed", lambda name: None)
        calls = []

        def fake_run(job, command, **kwargs):
            calls.append(command)
            return 0

        monkeypatch.setattr(app.dependencies.registry, "run_process", fake_run)
        result = request(base + "/api/ide/voice/install", {})
        assert result["started"] is True
        assert result["job"]["meta"]["groups"] == ["voice"]
        job = wait_for(lambda: (lambda snapshot: snapshot if not snapshot["active"] else None)(
            request(base + f"/api/jobs/{result['job']['id']}")["job"]))
        assert job["status"] == "completed"
        assert calls and calls[0][-1].endswith("requirements-voice.txt")
        voice = request(base + "/api/ide/voice")
        assert voice["requirement_group"] == "voice"
