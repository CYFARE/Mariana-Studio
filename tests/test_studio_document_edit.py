"""AI document and Mermaid edit orchestration: prompts, streams and validation."""

from __future__ import annotations

import pytest

from mariana.studio import document_edit, documents
from mariana.studio.errors import BadRequestError
from tests.helpers import minimal_docx, minimal_epub, minimal_pdf


class FakeGateway:
    def __init__(self, chunks=None, *, prepare_error=None, reply=""):
        self.chunks = list(["Updated", " text"] if chunks is None else chunks)
        self.prepare_error = prepare_error
        self.reply = reply
        self.prepared: list[dict] = []
        self.calls: list[dict] = []

    def prepare(self, config):
        self.prepared.append(config)
        if self.prepare_error:
            raise self.prepare_error
        return {"id": config.get("model") or "fake", "name": "Fake editor"}, None

    def stream(self, config, cancelled=None):
        self.calls.append(config)
        yield {"type": "start", "model_id": config.get("model"), "name": "Fake editor"}
        for chunk in self.chunks:
            yield {"type": "delta", "text": chunk}
        yield {"type": "done", "reply": self.reply, "model_id": config.get("model"),
               "model_name": "Fake editor", "usage": {"completion_tokens": 7},
               "elapsed": 0.2, "finish_reason": "stop"}


class FakeIde:
    def __init__(self, files=None):
        self.files = files or {}

    def document_source(self, workspace_id, path):
        data = self.files[(workspace_id, path)]
        return {"name": path.rsplit("/", 1)[-1], "data": data, "version": "v1",
                "mime": documents.document_mime(path), "bytes": len(data)}


class FakeApp:
    def __init__(self, gateway=None, ide=None):
        self.gateway = gateway or FakeGateway()
        self.ide = ide


def _docx_body(instruction="Make the greeting cheerful", block_id="b1"):
    payload = minimal_docx("Hello world", "Title")
    return {
        "kind": "document",
        "model": "fake",
        "name": "letter.docx",
        "instruction": instruction,
        "selection": {"kind": "block", "block_id": block_id},
        "source": {"name": "letter.docx",
                   "data_url": documents.encode_data_url(payload, documents.DOCUMENT_MIME["docx"])},
    }


def test_document_edit_prompt_contains_context_and_streams_a_preview():
    gateway = FakeGateway(["Hello", " bright world"])
    app = FakeApp(gateway)
    prepared = document_edit.prepare_request(app, _docx_body())
    assert prepared.kind == "document" and prepared.target["block_id"] == "b1"
    system = gateway.prepared[0]["system_prompt"]
    user = gateway.prepared[0]["messages"][0]["content"]
    assert "replacement text" in system
    assert "letter.docx" in user and "Hello world" in user
    assert "Title" in user  # neighbouring heading is context
    assert "Make the greeting cheerful" in user
    assert prepared.config["temperature"] == 0.1

    events = list(document_edit.stream_edit(app, prepared))
    assert [event["type"] for event in events] == ["start", "delta", "delta", "done"]
    assert events[0]["original"] == "Hello world"
    assert events[1]["text"] == "Hello"
    done = events[-1]
    assert done["document"]["blocks"][1]["text"] == "Hello bright world"
    assert done["document"]["blocks"][0]["text"] == "Title"
    assert done["summary"] == "1 block updated"
    assert done["model_name"] == "Fake editor" and done["usage"]["completion_tokens"] == 7
    edited, _mime = documents.decode_data_url(done["data_url"])
    assert "Hello bright world" in documents.document_plain_text(
        documents.parse_document(edited, "letter.docx"))


def test_document_edit_supports_partial_text_and_cells():
    body = _docx_body()
    body["selection"] = {"kind": "text", "block_id": "b1", "text": "world",
                         "start": 6, "end": 11}
    gateway = FakeGateway(["there"])
    app = FakeApp(gateway)
    prepared = document_edit.prepare_request(app, body)
    events = list(document_edit.stream_edit(app, prepared))
    done = events[-1]
    assert done["document"]["blocks"][1]["text"] == "Hello there"

    cells_body = _docx_body()
    cells_body["selection"] = {"kind": "cells", "block_id": "b2",
                               "range": {"row_start": 0, "row_end": 0,
                                         "col_start": 0, "col_end": 1}}
    cells_body["instruction"] = "Rename both cells"
    gateway = FakeGateway(["C1\tC2"])
    app = FakeApp(gateway)
    prepared = document_edit.prepare_request(app, cells_body)
    assert "2 column(s)" in gateway.prepared[0]["system_prompt"]
    assert "A1\tB1" in gateway.prepared[0]["messages"][0]["content"]
    done = list(document_edit.stream_edit(app, prepared))[-1]
    assert done["document"]["blocks"][2]["rows"] == [["C1", "C2"]]


def test_pdf_edits_return_an_overlay_preview():
    gateway = FakeGateway(["Revised PDF line"])
    app = FakeApp(gateway)
    payload = minimal_pdf("Hello PDF")
    body = {
        "kind": "document", "model": "fake", "name": "sample.pdf",
        "instruction": "Replace the line", "selection": {"kind": "block", "block_id": "b0"},
        "source": {"name": "sample.pdf", "data_url": documents.encode_data_url(payload, "application/pdf")},
    }
    prepared = document_edit.prepare_request(app, body)
    done = list(document_edit.stream_edit(app, prepared))[-1]
    text = " ".join(" ".join(block.get("text", "").split())
                    for block in done["document"]["blocks"])
    assert "Revised PDF line" in text and "Hello PDF" not in text


def test_mermaid_edit_strips_fences_and_returns_complete_source():
    source = "flowchart LR\n  A[Start] --> B[End]\n"
    gateway = FakeGateway(["```mermaid\nflowchart LR\n  A[Start] --> B[Finish]\n  B --> C[Ship]\n```"])
    app = FakeApp(gateway)
    body = {
        "kind": "mermaid", "model": "fake", "name": "flow.mmd",
        "instruction": "Add a Ship step after Finish and rename End",
        "selection": {"kind": "mermaid", "line_start": 2, "line_end": 2,
                      "label": "B[End]", "element_kind": "node"},
        "source": {"name": "flow.mmd", "text": source},
    }
    prepared = document_edit.prepare_request(app, body)
    assert prepared.kind == "mermaid"
    assert prepared.selection["whole"] is False and prepared.selection["line_start"] == 2
    prompt = gateway.prepared[0]["messages"][0]["content"]
    assert "Complete current Mermaid source" in prompt and "A[Start] --> B[End]" in prompt
    assert "Add a Ship step" in prompt
    events = list(document_edit.stream_edit(app, prepared))
    start, done = events[0], events[-1]
    assert start["kind"] == "mermaid"
    assert done["type"] == "done"
    assert done["source"].startswith("flowchart LR")
    assert "B --> C[Ship]" in done["source"]
    assert "```" not in done["source"] and done["changed"] is True
    assert done["original"].strip() == source.strip()


def test_workspace_source_propagation_and_errors():
    payload = minimal_docx("Workspace text", "Title")
    ide = FakeIde({("ws1", "docs/report.docx"): payload})
    gateway = FakeGateway(["New workspace text"])
    app = FakeApp(gateway, ide)
    body = _docx_body()
    body["selection"] = {"kind": "block", "block_id": "b1"}
    body["source"] = {"workspace_id": "ws1", "path": "docs/report.docx"}
    prepared = document_edit.prepare_request(app, body)
    assert prepared.source_meta["workspace_id"] == "ws1"
    done = list(document_edit.stream_edit(app, prepared))[-1]
    assert done["version"] == "v1"
    assert done["document"]["blocks"][1]["text"] == "New workspace text"

    with pytest.raises(BadRequestError, match="Describe the change"):
        document_edit.prepare_request(app, {**body, "instruction": "  "})
    with pytest.raises(BadRequestError, match="Choose a chat model"):
        document_edit.prepare_request(app, {**body, "model": ""})
    with pytest.raises(BadRequestError, match="Mark text"):
        document_edit.prepare_request(app, {**body, "selection": None})
    with pytest.raises(BadRequestError, match="source"):
        document_edit.prepare_request(app, {**body, "source": {}})
    with pytest.raises(BadRequestError, match="source"):
        document_edit.prepare_request(
            app, {**body, "source": {"chat_id": "chat-removed", "path": "docs/report.docx"}})
    with pytest.raises(BadRequestError, match="no longer exists"):
        document_edit.prepare_request(
            app, {**body, "selection": {"kind": "block", "block_id": "b99"}})

    read_only = {
        "kind": "document", "model": "fake", "name": "book.epub",
        "instruction": "Change a chapter", "selection": {"kind": "block", "block_id": "b0"},
        "source": {"name": "book.epub",
                   "data_url": documents.encode_data_url(minimal_epub(), "application/epub+zip")},
    }
    with pytest.raises(BadRequestError, match="read-only"):
        document_edit.prepare_request(app, read_only)

    failing = FakeApp(FakeGateway(prepare_error=ValueError("Model not ready")), ide)
    with pytest.raises(BadRequestError, match="Model not ready"):
        document_edit.prepare_request(failing, body)


def test_empty_or_oversized_model_replies_fail_cleanly():
    payload = minimal_docx("Hello world", "Title")
    body = _docx_body()
    body["source"] = {"name": "letter.docx",
                      "data_url": documents.encode_data_url(payload, documents.DOCUMENT_MIME["docx"])}
    empty = FakeApp(FakeGateway([], reply=""))
    prepared = document_edit.prepare_request(empty, body)
    with pytest.raises(BadRequestError, match="no edit text"):
        list(document_edit.stream_edit(empty, prepared))

    huge = FakeApp(FakeGateway(["x" * 50_000, "y" * (document_edit.MAX_REPLY_CHARS + 1)]))
    prepared = document_edit.prepare_request(huge, body)
    with pytest.raises(BadRequestError, match="too long"):
        list(document_edit.stream_edit(huge, prepared))
