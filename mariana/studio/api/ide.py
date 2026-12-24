"""IDE routes: workspaces, files, sessions and the streaming coding agent.

Handlers translate HTTP into calls on :class:`mariana.studio.ide.IdeService`.
The service owns the sandbox, snapshots and the tool loop; nothing here touches
the filesystem directly.
"""

from __future__ import annotations

import threading
from pathlib import Path
from urllib.parse import quote

from ..browser import MAX_URL_CHARS
from ..documents import MAX_DOCUMENT_BYTES
from ..errors import BadRequestError
from ..http import (HARD_BODY_LIMIT, EventStream, Response, Router, accepted, created,
                    guarded_stream)
from ..ide import MAX_FILE_BYTES, MAX_READ_LINES
from ..validation import choice, flag, number, text

router = Router()
SPEC = Path(__file__).resolve().parents[3] / "docs" / "ide.md"
MARKDOWN = "text/markdown; charset=utf-8"


@router.get("/api/ide")
def read_ide(app, request):
    """IDE discovery: workspaces, modes, limits, tool schemas and shell availability."""
    return app.ide.overview()


@router.get("/api/ide/spec")
def read_spec(app, request):
    """The IDE protocol and workflow documentation as markdown."""
    return Response.text(SPEC.read_text(encoding="utf-8") if SPEC.is_file() else "", MARKDOWN)


@router.get("/api/ide/workspaces")
def list_workspaces(app, request):
    """Every IDE workspace with its size and language mix."""
    return {"workspaces": app.ide.list_workspaces()}


@router.post("/api/ide/workspaces")
def create_workspace(app, request):
    """Create a workspace, optionally copying an existing folder into it."""
    body = request.json
    return created({"workspace": app.ide.create_workspace(
        body.get("name"), source=body.get("source") or None,
        template=body.get("template") or "empty",
    )})


@router.post("/api/ide/workspaces/open")
def open_workspace(app, request):
    """Open an existing folder in place; the files are not copied."""
    body = request.json
    workspace = app.ide.open_workspace(body.get("name"), body.get("source"))
    return created({"workspace": workspace, "external": workspace.get("external", True)})


@router.get("/api/ide/worktrees")
def list_worktrees(app, request):
    """Git worktrees created for focused delegation."""
    return {"worktrees": app.ide.list_worktrees(request.arg("workspace") or None)}


@router.post("/api/ide/workspaces/{id}/worktrees")
def create_worktree(app, request):
    """Create a detached Git worktree that a subagent can edit in isolation."""
    body = request.json
    return created(app.ide.create_worktree(
        request.params["id"], str(body.get("label") or "")))


@router.delete("/api/ide/worktrees/{worktree_id}")
def remove_worktree(app, request):
    """Remove a delegation worktree; uncommitted work requires force."""
    return app.ide.remove_worktree(
        request.params["worktree_id"], force=request.flag("force"))


@router.get("/api/ide/workspaces/{id}")
def read_workspace(app, request):
    """One workspace with its file and language statistics."""
    return {"workspace": app.ide.describe_workspace(request.params["id"])}


@router.delete("/api/ide/workspaces/{id}")
def delete_workspace(app, request):
    """Delete a workspace, its sessions, their runs and their snapshots."""
    app.ide.delete_workspace(request.params["id"])
    return {"deleted": True, "id": request.params["id"]}


@router.get("/api/ide/workspaces/{id}/tree")
def read_tree(app, request):
    """The workspace tree; ``depth`` and ``path`` list one folder for lazy loading."""
    return app.ide.tree(
        request.params["id"], request.arg("path"),
        request.int_arg("depth", 0, 0, 8),
    )


@router.get("/api/ide/workspaces/{id}/changes")
def read_changes(app, request):
    """Files changed on disk after ``since``; ``since=0`` requests a reset."""
    return app.ide.read_workspace_changes(
        request.params["id"], request.int_arg("since", 0, 0, 10**9),
    )


@router.get("/api/ide/workspaces/{id}/files")
def find_files(app, request):
    """File and folder paths matching a query, for filters and @-mentions."""
    return app.ide.find_files(
        request.params["id"], request.arg("query"),
        request.int_arg("limit", 200, 1, 1000),
    )


@router.get("/api/ide/workspaces/{id}/file")
def read_file(app, request):
    """One UTF-8 file with the version the editor must send back on save."""
    return app.ide.read_file(
        request.params["id"], request.arg("path"),
        start=request.int_arg("start", 0, 0, 10**9),
        limit=request.int_arg("limit", 0, 0, MAX_READ_LINES),
    )


@router.get("/api/ide/workspaces/{id}/preview")
def preview_file(app, request):
    """Metadata and a source, image or hex preview for any file, including binary."""
    return app.ide.preview_file(
        request.params["id"], request.arg("path"),
        start=request.int_arg("start", 0, 0, 10**9),
        limit=request.int_arg("limit", 0, 0, MAX_READ_LINES),
    )


@router.put("/api/ide/workspaces/{id}/document")
def save_document(app, request):
    """Save an accepted document preview back to a workspace file."""
    return {"preview": app.ide.save_document(
        request.params["id"], request.large_json(MAX_DOCUMENT_BYTES * 2))}


@router.get("/api/ide/workspaces/{id}/skills")
def list_skills(app, request):
    """Workspace and user skills the coding agent can load."""
    return {"skills": app.ide.list_skills(request.params["id"])}


@router.get("/api/ide/workspaces/{id}/skills/{name}")
def read_skill(app, request):
    """One skill with its editable instructions."""
    return {"skill": app.ide.read_skill(
        request.params["id"], request.params["name"], include_instructions=True,
        file=request.arg("file"))}


@router.post("/api/ide/workspaces/{id}/skills")
def create_skill(app, request):
    """Create a workspace or user skill from the skills editor."""
    return created({"skill": app.ide.create_skill(
        request.params["id"], request.large_json(HARD_BODY_LIMIT))})


@router.put("/api/ide/workspaces/{id}/skills/{name}")
def update_skill(app, request):
    """Replace a skill's display fields and instructions."""
    return {"skill": app.ide.update_skill(
        request.params["id"], request.params["name"],
        request.large_json(HARD_BODY_LIMIT))}


@router.delete("/api/ide/workspaces/{id}/skills/{name}")
def delete_skill(app, request):
    """Delete one skill directory from a known skills folder."""
    return app.ide.delete_skill(request.params["id"], request.params["name"])


@router.put("/api/ide/workspaces/{id}/file")
def write_file(app, request):
    """Save a file; a stale version is rejected instead of overwriting changes."""
    body = request.large_json(MAX_FILE_BYTES * 3 + 10_000)
    content = body.get("content")
    if not isinstance(content, str):
        raise BadRequestError("content must be a string")
    version = body.get("version")
    return app.ide.write_file(
        request.params["id"], str(body.get("path") or ""), content,
        version=None if version is None else str(version),
        force=flag(body, "force", False),
    )


@router.delete("/api/ide/workspaces/{id}/file")
def delete_file(app, request):
    """Delete one file from a workspace."""
    return app.ide.delete_file(request.params["id"], request.arg("path"))


@router.post("/api/ide/workspaces/{id}/folder")
def create_folder(app, request):
    """Create a folder in the workspace explorer."""
    return created(app.ide.create_folder(request.params["id"], request.json.get("path")))


@router.delete("/api/ide/workspaces/{id}/folder")
def delete_folder(app, request):
    """Delete a folder and its contents from the workspace."""
    return app.ide.delete_folder(request.params["id"], request.arg("path"))


@router.post("/api/ide/workspaces/{id}/move")
def move_entry(app, request):
    """Rename or move a file or folder inside the workspace."""
    body = request.json
    return app.ide.move_entry(
        request.params["id"], body.get("from"), body.get("to"),
    )


@router.get("/api/ide/workspaces/{id}/settings")
def read_settings(app, request):
    """The workspace context rules shared by every conversation."""
    return app.ide.settings(request.params["id"])


@router.put("/api/ide/workspaces/{id}/settings")
def write_settings(app, request):
    """Replace hidden paths or the default pinned context."""
    return app.ide.update_settings(request.params["id"], request.json)


@router.post("/api/ide/workspaces/{id}/context")
def preview_context(app, request):
    """Estimate the files and tokens a context selection would add to a prompt."""
    return app.ide.context_preview(request.params["id"], request.json)


@router.get("/api/ide/workspaces/{id}/memory")
def read_memory(app, request):
    """Everything this workspace remembers from earlier runs."""
    return app.ide.memory_snapshot(request.params["id"])


@router.delete("/api/ide/workspaces/{id}/memory")
def clear_memory(app, request):
    """Forget every memory item for this workspace."""
    return app.ide.clear_memory(request.params["id"])


@router.delete("/api/ide/workspaces/{id}/memory/{item_id}")
def forget_memory(app, request):
    """Forget one memory item."""
    return app.ide.forget_memory(request.params["id"], request.params["item_id"])


@router.get("/api/ide/voice")
def read_voice(app, request):
    """Local speech-to-text availability, accepted formats and privacy notes."""
    return app.voice.status()


@router.post("/api/ide/voice/transcribe")
def transcribe_voice(app, request):
    """Start a background transcription of one short microphone recording."""
    return accepted(app.voice.transcribe(request.large_json(12_000_000)))


@router.post("/api/ide/voice/install")
def install_voice(app, request):
    """Start the background install job for the local speech-to-text group."""
    return accepted(app.dependencies.install(["voice"]))


@router.post("/api/ide/workspaces/{id}/terminal")
def run_terminal(app, request):
    """Server-sent events for one command typed into the IDE terminal."""
    body = request.json
    app.ide.workspace_path(request.params["id"])  # fail with 404 before opening a stream
    cancelled = threading.Event()
    events = app.ide.terminal_stream(
        request.params["id"], body.get("command"),
        cwd=body.get("cwd") or "", timeout=body.get("timeout"),
        cancelled=cancelled,
    )
    return guarded_stream(events, cancelled)


@router.post("/api/ide/workspaces/{id}/terminal/suggest")
def suggest_terminal_command(app, request):
    """Turn a natural-language request into one command for the user to confirm."""
    body = request.json
    return app.ide.suggest_command(
        request.params["id"], body.get("prompt"), cwd=body.get("cwd") or "",
        history=body.get("history") or "", model=body.get("model") or "",
    )


@router.post("/api/ide/workspaces/{id}/search")
def search_files(app, request):
    """Search workspace text files by literal text or regular expression."""
    return app.ide.search(request.params["id"], request.json)


@router.post("/api/ide/workspaces/{id}/diagnostics")
def check_diagnostics(app, request):
    """Check Python syntax, JSON validity and optional pyflakes rules."""
    body = request.json
    return app.ide.diagnostics(request.params["id"], str(body.get("path") or ""))


@router.get("/api/ide/workspaces/{id}/sessions")
def list_sessions(app, request):
    """Coding conversations in this workspace, newest first."""
    return {"sessions": app.ide.list_sessions(
        request.params["id"], include_archived=request.flag("archived"))}


@router.get("/api/ide/threads")
def list_threads(app, request):
    """Every conversation across projects for the global thread switcher."""
    raw = request.arg("archived")
    archived = None if raw in (None, "") else raw in {"1", "true", "yes", "on"}
    return {"threads": app.ide.threads(
        request.arg("query"), archived, request.int_arg("limit", 200, 1, 500))}


@router.post("/api/ide/sessions/{session_id}/title")
def generate_title(app, request):
    """Regenerate a conversation title with the selected or supplied model."""
    body = request.json
    return {"session": app.ide.generate_title(
        request.params["session_id"], str(body.get("model") or ""))}


@router.post("/api/ide/sessions/{session_id}/continue")
def continue_session(app, request):
    """Start a new thread seeded with a summary of an existing conversation."""
    return created({"session": app.ide.continue_session(request.params["session_id"])})


@router.post("/api/ide/sessions/{session_id}/resume")
def resume_session(app, request):
    """Resume an interrupted conversation, preserving its autonomous mode."""
    return accepted(app.ide.resume_session(request.params["session_id"], request.json))


@router.get("/api/ide/sessions/{session_id}/review")
def review_session(app, request):
    """Pending file changes and their hunks for the review panes."""
    return app.ide.review(request.params["session_id"])


@router.post("/api/ide/sessions/{session_id}/changes/keep")
def keep_change(app, request):
    """Mark one changed file reviewed without changing it."""
    return app.ide.accept_change(request.params["session_id"],
                                 str(request.json.get("path") or ""))


@router.post("/api/ide/sessions/{session_id}/changes/revert")
def revert_change(app, request):
    """Restore one changed file to its pre-agent snapshot."""
    return app.ide.revert_change(request.params["session_id"],
                                 str(request.json.get("path") or ""))


@router.post("/api/ide/sessions/{session_id}/changes/undo-reject")
def undo_last_reject(app, request):
    """Undo the latest rejected file or hunk change in a conversation."""
    return app.ide.undo_last_reject(request.params["session_id"])


@router.post("/api/ide/sessions/{session_id}/changes/hunks")
def review_hunks(app, request):
    """Accept or revert selected hunks in one changed file."""
    body = request.json
    path = str(body.get("path") or "")
    indices = body.get("hunks")
    indices = [int(item) for item in indices if isinstance(item, int)] if isinstance(indices, list) else []
    action = str(body.get("action") or "keep")
    if action not in {"keep", "revert"}:
        raise BadRequestError("action must be keep or revert")
    if action == "revert":
        return app.ide.revert_hunks(request.params["session_id"], path, indices)
    return app.ide.accept_hunks(request.params["session_id"], path, indices)


@router.post("/api/ide/sessions/{session_id}/consolidate")
def consolidate_session(app, request):
    """Consolidate older turns in one saved conversation when the context is full."""
    body = request.json
    return app.ide.consolidate_session(
        request.params["session_id"], str(body.get("model") or ""),
    )


@router.post("/api/ide/workspaces/{id}/runs")
def start_run(app, request):
    """Start one coding turn; follows the run stream at ``/api/ide/runs/{run_id}/events``."""
    return accepted(app.ide.start_run(request.params["id"], request.json))


@router.get("/api/ide/runs/{run_id}")
def read_run(app, request):
    """Run state with the events after ``since``."""
    return app.ide.get_run(
        request.params["run_id"], request.int_arg("since", 0, 0, 10**9),
    )


@router.get("/api/ide/runs/{run_id}/events")
def stream_run(app, request):
    """Server-sent events for one coding run; the stream ends with the run."""
    return EventStream(app.ide.stream_run(
        request.params["run_id"], request.int_arg("since", 0, 0, 10**9),
    ))


@router.post("/api/ide/runs/{run_id}/steer")
def steer_run(app, request):
    """Deliver a message to a running agent at its next model turn."""
    body = request.json
    return app.ide.steer_run(request.params["run_id"], str(body.get("message") or ""))


@router.post("/api/ide/runs/{run_id}/permission")
def answer_permission(app, request):
    """Allow or deny one tool call that is waiting for approval."""
    body = request.json
    return app.ide.answer_permission(
        request.params["run_id"], str(body.get("request_id") or ""),
        str(body.get("decision") or ""),
    )


@router.post("/api/ide/runs/{run_id}/elicitation")
def answer_elicitation(app, request):
    """Answer one structured question the agent asked mid-run."""
    body = request.json
    return app.ide.answer_elicitation(
        request.params["run_id"], str(body.get("request_id") or ""),
        str(body.get("answer") or ""),
    )


@router.post("/api/ide/runs/{run_id}/cancel")
def cancel_run(app, request):
    """Ask a running coding agent to stop after its current tool."""
    return app.ide.cancel_run(request.params["run_id"])


@router.post("/api/ide/runs/{run_id}/stop-after-step")
def stop_after_step(app, request):
    """Stop a run at the next step boundary instead of interrupting the current call."""
    return app.ide.stop_after_step(request.params["run_id"])


@router.post("/api/ide/runs/{run_id}/autonomous")
def switch_to_autonomous(app, request):
    """Switch a live run to autonomous mode without starting a new turn."""
    return app.ide.switch_to_autonomous(request.params["run_id"])


@router.post("/api/ide/runs/{run_id}/tools/{call_id}/stop")
def stop_tool(app, request):
    """Stop one running tool command without cancelling the whole run."""
    return app.ide.stop_tool(request.params["run_id"], request.params["call_id"])


@router.get("/api/ide/sessions/{session_id}")
def read_session(app, request):
    """One coding conversation with its transcript, plan and changes."""
    return {"session": app.ide.get_session(request.params["session_id"])}


@router.patch("/api/ide/sessions/{session_id}")
def rename_session(app, request):
    """Rename, pin or update the pinned context of a coding conversation."""
    return {"session": app.ide.rename_session(request.params["session_id"], request.json)}


@router.post("/api/ide/sessions/{session_id}/duplicate")
def duplicate_session(app, request):
    """Fork a coding conversation for another attempt."""
    return created({"session": app.ide.duplicate_session(request.params["session_id"])})


@router.delete("/api/ide/sessions/{session_id}")
def delete_session(app, request):
    """Delete a coding conversation, its saved runs and its snapshots."""
    app.ide.delete_session(request.params["session_id"])
    return {"deleted": True, "id": request.params["session_id"]}


@router.get("/api/ide/browser")
def read_browser(app, request):
    """The embedded browser panel: availability, engine and current page."""
    return {"browser": app.browser.status()}


@router.post("/api/ide/browser/start")
def start_browser(app, request):
    """Start the persistent browser with its saved profile."""
    return {"browser": app.browser.start()}


@router.post("/api/ide/browser/open")
def open_browser(app, request):
    """Navigate the panel to a URL the user typed."""
    body = request.json
    # Read one character past the limit so an overlong URL is rejected instead of
    # being silently truncated into a different, navigable address.
    url = text(body, "url", "", MAX_URL_CHARS + 1)
    if not url:
        raise BadRequestError("Enter a URL to open in the browser")
    return {"browser": app.browser.navigate(url)}


@router.post("/api/ide/browser/action")
def run_browser_action(app, request):
    """Go back, forward or reload the panel's page."""
    body = request.json
    action = choice(body, "action", "reload", ("back", "forward", "reload"), "action")
    return {"browser": app.browser.action(action)}


@router.post("/api/ide/browser/input")
def forward_browser_input(app, request):
    """Forward one click, scroll, typed string or key press to the page."""
    body = request.json
    kind = choice(body, "kind", "click",
                  ("click", "dblclick", "move", "scroll", "text", "key"), "kind")
    event = {"kind": kind}
    if kind in {"click", "dblclick", "move"}:
        event["x"] = number(body, "x", 0, -10_000, 10_000, cast=float)
        event["y"] = number(body, "y", 0, -10_000, 10_000, cast=float)
        if kind == "click" and "click_count" in body:
            event["click_count"] = number(body, "click_count", 1, 1, 3)
    elif kind == "scroll":
        event["dx"] = number(body, "dx", 0, -10_000, 10_000)
        event["dy"] = number(body, "dy", 0, -10_000, 10_000)
        if "x" in body or "y" in body:
            event["x"] = number(body, "x", 0, -10_000, 10_000, cast=float)
            event["y"] = number(body, "y", 0, -10_000, 10_000, cast=float)
    elif kind == "text":
        # Do not strip: a trailing space is a real keystroke between words.
        raw = body.get("text")
        event["text"] = "" if raw is None else str(raw)[:20_000]
        if not event["text"]:
            raise BadRequestError("No text to type")
    elif kind == "key":
        event["key"] = text(body, "key", "", 40)
        if not event["key"]:
            raise BadRequestError("A key name is required")
    return {"browser": app.browser.input(event)}


@router.post("/api/ide/browser/context")
def browser_context(app, request):
    """Inspect or change the panel's tabs, viewport, headers and emulation."""
    return {"context": app.browser.context(request.json)}


@router.post("/api/ide/browser/session")
def browser_session(app, request):
    """Inspect or change cookies, storage and session snapshots; values stay redacted."""
    return {"session": app.browser.session(request.json)}


@router.get("/api/ide/browser/frame")
def read_browser_frame(app, request):
    """The newest JPEG frame of the panel viewport (204 while one is pending)."""
    data, meta = app.browser.frame()
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if meta.get("url"):
        headers["X-Browser-Url"] = quote(str(meta["url"])[:2048], safe="")
    if meta.get("title"):
        headers["X-Browser-Title"] = quote(str(meta["title"])[:512], safe="")
    return Response(data or b"", 204 if data is None else 200, "image/jpeg", headers)


@router.delete("/api/ide/browser")
def stop_browser(app, request):
    """Stop the browser process; the saved profile and its sign-ins remain."""
    return {"browser": app.browser.close_browser()}


@router.post("/api/ide/sessions/{session_id}/revert")
def revert_session(app, request):
    """Restore every file this conversation changed to its first snapshot."""
    return app.ide.revert_session(request.params["session_id"])
