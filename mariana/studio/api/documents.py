"""Document routes: bounded inspection and streaming AI-assisted edits."""

from __future__ import annotations

import threading

from .. import document_edit, documents
from ..errors import BadRequestError
from ..http import Router, guarded_stream
from ..validation import text

router = Router()
MAX_INSPECT_REQUEST = 15_000_000
MAX_EDIT_REQUEST = 15_000_000


@router.post("/api/documents/inspect")
def inspect_document(app, request):
    """Parse an uploaded document into the normalised preview block model."""
    body = request.large_json(MAX_INSPECT_REQUEST)
    data_url = body.get("data_url")
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        raise BadRequestError("A document data URL is required to inspect a document")
    name = text(body, "name", "document", 240) or "document"
    try:
        payload, mime = documents.decode_data_url(data_url, limit=documents.MAX_DOCUMENT_BYTES)
    except documents.DocumentError as error:
        raise BadRequestError(str(error)) from None
    if not name or name == "document":
        name = text(body, "filename", "document", 240) or "document"
    detected = documents.document_mime(name, mime or text(body, "mime", "", 120), payload)
    model = documents.parse_document(payload, name, detected)
    return {
        "document": model,
        "name": name,
        "mime": detected,
        "bytes": len(payload),
    }


@router.post("/api/documents/edit")
def edit_document(app, request):
    """Server-sent events: stream a marked-area edit and return the updated preview."""
    body = request.large_json(MAX_EDIT_REQUEST)
    prepared = document_edit.prepare_request(app, body)  # fail before the stream opens
    cancelled = threading.Event()
    events = document_edit.stream_edit(app, prepared, cancelled)
    return guarded_stream(events, cancelled)
