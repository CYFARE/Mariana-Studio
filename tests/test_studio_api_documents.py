"""Document HTTP routes: inspection, streaming edits and accepted saves."""

from __future__ import annotations

import json

import pytest

from mariana.studio import documents
from mariana.workspace import chat_files_path
from tests.helpers import (
    minimal_docx, minimal_pdf, read_events, request, request_error, studio,
)


class FakeGateway:
    def __init__(self, chunks=None, *, prepare_error=None):
        self.chunks = list(chunks or ["Updated"])
        self.prepare_error = prepare_error
        self.calls: list[dict] = []

    def prepare(self, config):
        if self.prepare_error:
            raise self.prepare_error
        self.calls.append({"prepare": config})
        return {"id": config.get("model") or "fake", "name": "Fake editor"}, None

    def stream(self, config, cancelled=None):
        self.calls.append(config)
        yield {"type": "start", "model_id": config.get("model"), "name": "Fake editor"}
        for chunk in self.chunks:
            yield {"type": "delta", "text": chunk}
        yield {"type": "done", "reply": "".join(self.chunks), "model_id": config.get("model"),
               "model_name": "Fake editor", "usage": {"completion_tokens": 4}, "elapsed": 0.1}


@pytest.fixture()
def api(tmp_path):
    (tmp_path / "agent-workspace").mkdir()
    (tmp_path / "agent-workspace" / "settings.json").write_text(
        json.dumps({"discover_local": False}))
    gateway = FakeGateway(["Updated", " paragraph"])
    with studio(tmp_path) as (server, base):
        server.app.gateway = gateway
        yield server, base, tmp_path, gateway


def _workspace(base: str) -> dict:
    return request(base + "/api/ide/workspaces", {"name": "docs", "template": "empty"})["workspace"]


def test_inspect_parses_uploaded_documents_and_rejects_bad_payloads(api):
    _, base, _, _ = api
    payload = minimal_docx("Hello words", "Heading")
    data_url = documents.encode_data_url(payload, documents.DOCUMENT_MIME["docx"])
    result = request(base + "/api/documents/inspect",
                     {"name": "report.docx", "data_url": data_url})
    model = result["document"]
    assert model["format"] == "docx" and model["editable"] is True
    assert [block["type"] for block in model["blocks"]] == ["heading", "paragraph", "table"]
    assert model["blocks"][1]["text"] == "Hello words"

    status, body = request_error(base + "/api/documents/inspect", {"name": "x.pdf"})
    assert status == 400 and "data URL" in body["error"]
    status, body = request_error(base + "/api/documents/inspect",
                                 {"name": "x.pdf", "data_url": "data:application/pdf;base64,!!!!"})
    assert status == 400 and ("base64" in body["error"] or "payload" in body["error"])


def test_document_edit_streams_preview_and_save_is_explicit_and_versioned(api):
    server, base, _tmp, gateway = api
    workspace = _workspace(base)
    root = server.app.ide.workspace_path(workspace["id"])
    (root / "letter.docx").write_bytes(minimal_docx("Hello world", "Title"))
    body = {
        "kind": "document", "model": "fake", "name": "letter.docx",
        "instruction": "Make it cheerful",
        "selection": {"kind": "block", "block_id": "b1"},
        "source": {"workspace_id": workspace["id"], "path": "letter.docx"},
    }
    events = read_events(base + "/api/documents/edit", body, limit=20)
    assert events[0]["type"] == "start" and events[0]["original"] == "Hello world"
    deltas = [event["text"] for event in events if event["type"] == "delta"]
    assert deltas == ["Updated", " paragraph"]
    done = events[-1]
    assert done["type"] == "done"
    assert done["document"]["blocks"][1]["text"] == "Updated paragraph"
    assert done["summary"] == "1 block updated"
    assert done["version"] == server.app.ide.document_source(
        workspace["id"], "letter.docx")["version"]
    # The edit is a preview until the person accepts it.
    on_disk = server.app.ide.document_source(workspace["id"], "letter.docx")["data"]
    assert "Hello world" in documents.document_plain_text(
        documents.parse_document(on_disk, "letter.docx"))

    saved = request(base + f"/api/ide/workspaces/{workspace['id']}/document", {
        "path": "letter.docx", "data_url": done["data_url"],
        "expected_version": done["version"],
    }, method="PUT")
    assert saved["preview"]["written"] is True
    assert saved["preview"]["document"]["blocks"][1]["text"] == "Updated paragraph"
    assert saved["preview"]["version"] != done["version"]

    status, error = request_error(base + f"/api/ide/workspaces/{workspace['id']}/document", {
        "path": "letter.docx", "data_url": done["data_url"],
        "expected_version": done["version"],
    }, method="PUT")
    assert status == 409 and "changed on disk" in error["error"]

    status, error = request_error(base + f"/api/ide/workspaces/{workspace['id']}/document", {
        "path": "notes.txt", "data_url": documents.encode_data_url(b"plain", "text/plain"),
        "expected_version": "",
    }, method="PUT")
    assert status == 400 and "Only document files" in error["error"]


def test_pdf_document_preview_and_edit_over_http(api):
    server, base, _, gateway = api
    workspace = _workspace(base)
    root = server.app.ide.workspace_path(workspace["id"])
    (root / "sample.pdf").write_bytes(minimal_pdf("Hello PDF"))
    preview = request(
        base + f"/api/ide/workspaces/{workspace['id']}/preview?path=sample.pdf")
    assert preview["render"] == "document" and preview["document"]["format"] == "pdf"
    assert preview["document"]["pages"] == 1 and preview["version"]
    assert preview["data_url"].startswith("data:application/pdf;base64,")

    gateway.chunks = ["Edited PDF text"]
    events = read_events(base + "/api/documents/edit", {
        "kind": "document", "model": "fake", "name": "sample.pdf",
        "instruction": "Rewrite the paragraph",
        "selection": {"kind": "block", "block_id": "b0"},
        "source": {"workspace_id": workspace["id"], "path": "sample.pdf"},
    }, limit=20)
    done = events[-1]
    assert done["type"] == "done"
    text = " ".join(" ".join(block.get("text", "").split())
                    for block in done["document"]["blocks"])
    assert "Edited PDF text" in text


def test_mermaid_edit_and_chat_workspace_files(api):
    server, base, tmp, gateway = api
    gateway.chunks = ["flowchart LR\n  A --> C\n"]
    source = "flowchart LR\n  A --> B\n"
    events = read_events(base + "/api/documents/edit", {
        "kind": "mermaid", "model": "fake", "name": "flow.mmd",
        "instruction": "Point A at C",
        "selection": {"kind": "mermaid", "whole": True},
        "source": {"name": "flow.mmd", "text": source},
    }, limit=20)
    done = events[-1]
    assert done["type"] == "done" and "A --> C" in done["source"]

    chat = request(base + "/api/chats", {"messages": []})["chat"]
    root = chat_files_path(tmp, chat["id"], create=True)
    (root / "notes.docx").write_bytes(minimal_docx("Chat document", "Heading"))
    record = request(base + f"/api/chats/{chat['id']}/file?path=notes.docx")["file"]
    assert record["kind"] == "document" and record["render"] == "document"
    assert record["document"]["blocks"][1]["text"] == "Chat document"
    assert record["data_url"].startswith("data:")

    updated_data = documents.encode_data_url(
        minimal_docx("Updated chat document", "Heading"),
        documents.DOCUMENT_MIME["docx"])
    saved = request(base + f"/api/chats/{chat['id']}/file", {
        "path": "notes.docx", "data_url": updated_data,
        "expected_version": record["version"],
    }, method="PUT")
    assert saved["file"]["document"]["blocks"][1]["text"] == "Updated chat document"
    assert saved["file"]["version"] != record["version"]

    status, error = request_error(base + f"/api/chats/{chat['id']}/file", {
        "path": "notes.docx", "data_url": updated_data,
        "expected_version": record["version"],
    }, method="PUT")
    assert status == 409 and "changed in the workspace" in error["error"]

    status, error = request_error(
        base + f"/api/chats/{chat['id']}/file?path=../escape.docx")
    assert status == 400 and "outside" in error["error"]


def test_edit_validation_errors_arrive_before_the_stream(api):
    server, base, _, _ = api
    base_body = {
        "kind": "mermaid", "model": "fake", "name": "flow.mmd",
        "instruction": "Change it",
        "selection": {"kind": "mermaid", "whole": True},
        "source": {"name": "flow.mmd", "text": "flowchart LR\n A-->B\n"},
    }
    status, body = request_error(base + "/api/documents/edit", {**base_body, "instruction": ""})
    assert status == 400 and "Describe the change" in body["error"]
    status, body = request_error(base + "/api/documents/edit", {**base_body, "model": ""})
    assert status == 400 and "Choose a chat model" in body["error"]
    status, body = request_error(base + "/api/documents/edit",
                                 {**base_body, "selection": None})
    assert status == 400 and "Mark text" in body["error"]

    server.app.gateway = FakeGateway(prepare_error=ValueError("Endpoint offline"))
    status, body = request_error(base + "/api/documents/edit", base_body)
    assert status == 400 and "Endpoint offline" in body["error"]


def test_chat_stores_document_attachments_with_extracted_text(api):
    _, base, _, _ = api
    data_url = documents.encode_data_url(minimal_docx("Attached doc", "Heading"),
                                         documents.DOCUMENT_MIME["docx"])
    created = request(base + "/api/chats", {"messages": [{
        "role": "user", "content": "Summarize this",
        "attachments": [{
            "id": "a1", "kind": "document", "name": "brief.docx",
            "mime": documents.DOCUMENT_MIME["docx"], "size": 100,
            "data_url": data_url, "text": "Heading\nAttached doc",
        }],
    }]})
    chat_id = created["chat"]["id"]
    loaded = request(base + f"/api/chats/{chat_id}")["chat"]
    attachment = loaded["messages"][0]["attachments"][0]
    assert attachment["kind"] == "document"
    assert attachment["data_url"] == data_url
    assert "Attached doc" in attachment["text"]

    rejected = request(base + "/api/chats", {"messages": [{
        "role": "user", "content": "bad",
        "attachments": [{
            "id": "a2", "kind": "document", "name": "x.exe",
            "mime": "application/x-msdownload", "size": 4,
            "data_url": "data:application/x-msdownload;base64,AAAA",
        }],
    }]})
    loaded_bad = request(base + f"/api/chats/{rejected['chat']['id']}")["chat"]
    assert "attachments" not in loaded_bad["messages"][0]
