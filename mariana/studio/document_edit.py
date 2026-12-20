"""AI-assisted document and Mermaid edits: validation, prompting and SSE events.

A request marks an area (a text block, a text range, table cells or a diagram
element) and describes the change.  This service resolves the source, validates
the selection against the parsed document, streams the model's replacement and
returns a ready-to-preview result.  It never writes workspace files itself:
the caller applies the returned bytes after the person accepts the preview.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from . import documents
from .errors import BadRequestError, UnavailableError

MAX_INSTRUCTION_CHARS = 4_000
MAX_REPLY_CHARS = 400_000
MAX_CONTEXT_BLOCKS = 2


@dataclass
class PreparedEdit:
    """One validated edit request ready to stream to a model."""

    kind: str
    name: str
    mime: str
    config: dict
    selection: dict
    target: dict
    original: str
    data: bytes = b""
    model: dict | None = None
    source_meta: dict = field(default_factory=dict)


def _bounded(value, limit: int) -> str:
    return str(value or "")[:limit]


def _selection_dict(body: dict) -> dict:
    raw = body.get("selection")
    if not isinstance(raw, dict):
        raise BadRequestError(
            "Mark text, a block, table cells or a diagram element before asking for an edit")
    return raw


def _source_dict(body: dict) -> dict:
    raw = body.get("source")
    if not isinstance(raw, dict):
        raise BadRequestError(
            "A source is required: a data URL, text, or a workspace/conversation file path")
    return raw


def _read_source_bytes(source: dict, kind: str, app) -> tuple[bytes, str, str, dict]:
    """Resolve a request source to bytes, a display name, a MIME type and metadata."""
    name = _bounded(source.get("name") or "", 240)
    if "text" in source and kind == "mermaid":
        text = _bounded(source.get("text"), documents.MAX_DOCUMENT_BYTES)
        return (text.encode("utf-8"), name or "diagram.mmd", "text/vnd.mermaid",
                {"text": True, "version": None})
    if "data_url" in source:
        try:
            data, mime = documents.decode_data_url(source.get("data_url"),
                                                   limit=documents.MAX_DOCUMENT_EDIT_BYTES)
        except documents.DocumentError as error:
            raise BadRequestError(str(error)) from None
        if kind == "mermaid":
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                raise BadRequestError("A Mermaid source file must be UTF-8 text") from None
            return text.encode("utf-8"), name or "diagram.mmd", "text/vnd.mermaid", {
                "text": True, "version": None}
        mime = documents.document_mime(name, mime, data)
        return data, name or "document", mime, {"data_url": True, "version": None}
    workspace_id = _bounded(source.get("workspace_id"), 80)
    chat_id = _bounded(source.get("chat_id"), 80)
    path = _bounded(source.get("path"), 500)
    if workspace_id or chat_id:
        if not path:
            raise BadRequestError("A file path is required for a workspace source")
        service = None
        identity = ""
        if workspace_id:
            service = getattr(app, "ide", None)
            identity = workspace_id
        else:
            service = getattr(app, "chat_swarm", None)
            identity = chat_id
        if service is None or not hasattr(service, "document_source"):
            raise BadRequestError("That workspace source is not available in this server")
        record = service.document_source(identity, path)
        data = bytes(record.get("data") or b"")
        name = name or record.get("name") or path.rsplit("/", 1)[-1]
        mime = documents.document_mime(name, record.get("mime") or "", data)
        if kind == "mermaid":
            if b"\x00" in data[:4096]:
                raise BadRequestError(f"{name} is binary; choose a Mermaid (.mmd) file")
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                raise BadRequestError(f"{name} must be UTF-8 text to edit a diagram") from None
            mime = "text/vnd.mermaid"
        meta = {"workspace_id": workspace_id, "chat_id": chat_id, "path": path,
                "version": record.get("version"), "bytes": len(data)}
        return data, name, mime, meta
    raise BadRequestError(
        "Provide a document source: a data URL, text or a workspace file path")


def _kind_for(body: dict, source: dict) -> str:
    declared = _bounded(body.get("kind"), 40).strip().lower()
    if declared in {"document", "mermaid"}:
        return declared
    name = str(body.get("name") or source.get("name") or source.get("path") or "").lower()
    if name.endswith((".mmd", ".mermaid")):
        return "mermaid"
    if "text" in source and "data_url" not in source:
        return "mermaid"
    return "document"


def _mermaid_selection(source_text: str, raw: dict) -> dict:
    lines = source_text.split("\n")
    whole = bool(raw.get("whole"))
    line_start = raw.get("line_start")
    line_end = raw.get("line_end")
    try:
        start = int(line_start) if line_start is not None else 0
    except (TypeError, ValueError):
        start = 0
    try:
        end = int(line_end) if line_end is not None else start
    except (TypeError, ValueError):
        end = start
    if not whole and start > 0 and end >= start:
        start = min(start, len(lines))
        end = min(max(end, start), len(lines))
        snippet = "\n".join(lines[start - 1:end])[:6_000]
        return {"kind": "mermaid", "whole": False, "line_start": start, "line_end": end,
                "label": _bounded(raw.get("label") or raw.get("element_id"), 200),
                "element_kind": _bounded(raw.get("element_kind") or "element", 40),
                "text": snippet}
    return {"kind": "mermaid", "whole": True, "line_start": 0, "line_end": 0,
            "label": "", "element_kind": "diagram", "text": source_text[:6_000]}


def _document_prompt(name: str, model: dict, target: dict, instruction: str) -> tuple[str, str]:
    block = target["block"]
    kind = target["kind"]
    block_id = target["block_id"]
    block_type = str(block.get("type") or "text")
    rows = model.get("blocks") or []
    index = next((position for position, item in enumerate(rows)
                  if item.get("id") == block_id), 0)
    context_lines = []
    for position in range(max(0, index - MAX_CONTEXT_BLOCKS),
                          min(len(rows), index + MAX_CONTEXT_BLOCKS + 1)):
        item = rows[position]
        if position == index or item.get("type") == "image":
            continue
        marker = "before" if position < index else "after"
        snippet = str(item.get("text") or "")
        if not snippet and item.get("rows"):
            snippet = "\n".join("\t".join(str(cell) for cell in row)
                                for row in item["rows"][:12])
        if snippet.strip():
            context_lines.append(f"[{marker} · {item.get('type')}]\n{snippet[:1_200]}")
    context = "\n\n".join(context_lines) or "(no neighbouring text)"
    doc_format = str(model.get("format") or "document").upper()
    if kind == "cells":
        cells = target["cells"]
        height = cells["row_end"] - cells["row_start"] + 1
        width = cells["col_end"] - cells["col_start"] + 1
        system = (
            "You edit an existing document. Return ONLY the replacement text for the "
            "marked cells: exactly "
            f"{height} row(s) and {width} column(s), separated by tab characters, with no "
            "header, explanation, JSON or Markdown code fence. Keep the same language, "
            "tone and style unless the requested change says otherwise."
        )
        user = (
            f"Document: {name} ({doc_format})\n"
            f"Marked area: cells at rows {cells['row_start'] + 1}-{cells['row_end'] + 1}, "
            f"columns {cells['col_start'] + 1}-{cells['col_end'] + 1} of block {block_id} "
            f"({block.get('name') or block.get('type')})\n"
            f"Current marked cells (tab-separated):\n{target['text']}\n\n"
            f"Neighbouring context:\n{context}\n\n"
            f"Requested change:\n{instruction}\n\n"
            "Return only the replacement tab-separated cells."
        )
        return system, user
    system = (
        "You edit an existing document. Return ONLY the replacement text for the marked "
        "area. Do not include explanations, surrounding quotation marks, JSON or Markdown "
        "code fences. Keep the same language, tone and style unless the requested change "
        "says otherwise. Preserve useful line breaks."
    )
    if kind == "text":
        area = (
            f"Marked text inside block {block_id} ({block_type}):\n{target['text']}\n\n"
            f"Full block for context:\n{block.get('text') or ''}"
        )
    else:
        area = f"Marked block {block_id} ({block_type}):\n{target['text']}"
    user = (
        f"Document: {name} ({doc_format})\n"
        f"{area}\n\n"
        f"Neighbouring context:\n{context}\n\n"
        f"Requested change:\n{instruction}\n\n"
        "Return only the replacement text for the marked area."
    )
    return system, user


def _mermaid_prompt(name: str, source: str, selection: dict, instruction: str) -> tuple[str, str]:
    line_count = len(source.split("\n"))
    system = (
        "You edit Mermaid diagrams. Apply the requested change to the marked part while "
        "keeping the rest of the diagram intact. Return ONLY the complete updated Mermaid "
        "source, starting with the diagram declaration. Do not wrap it in code fences and "
        "do not explain."
    )
    if selection.get("whole"):
        marked = "Marked area: the whole diagram."
    else:
        marked = (
            f"Marked area: {selection.get('element_kind', 'element')} "
            f"{selection.get('label') or ''} at source lines "
            f"{selection.get('line_start')}-{selection.get('line_end')}.\n"
            f"Marked source lines:\n{selection.get('text')}"
        ).strip()
    user = (
        f"Diagram file: {name} ({line_count} source lines)\n"
        f"{marked}\n\n"
        f"Complete current Mermaid source:\n{source}\n\n"
        f"Requested change:\n{instruction}\n\n"
        "Return only the complete updated Mermaid source."
    )
    return system, user


def prepare_request(app, body: dict) -> PreparedEdit:
    """Validate and resolve an edit request before any SSE response opens."""
    if not isinstance(body, dict):
        raise BadRequestError("An edit request must be a JSON object")
    instruction = _bounded(body.get("instruction"), MAX_INSTRUCTION_CHARS).strip()
    if not instruction:
        raise BadRequestError("Describe the change you want before sending it to the model")
    model_id = _bounded(body.get("model"), 200).strip()
    if not model_id:
        raise BadRequestError("Choose a chat model before editing a document or diagram")
    gateway = getattr(app, "gateway", None)
    if gateway is None:
        raise UnavailableError("No model gateway is configured; choose a model in Settings first")
    source = _source_dict(body)
    selection_raw = _selection_dict(body)
    kind = _kind_for(body, source)
    data, name, mime, source_meta = _read_source_bytes(source, kind, app)
    if kind == "mermaid":
        try:
            source_text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise BadRequestError(f"{name} is not UTF-8 text") from None
        if not source_text.strip():
            raise BadRequestError(f"{name} is empty; there is no diagram source to edit")
        selection = _mermaid_selection(source_text, selection_raw)
        if len(selection["text"]) > 8_000:
            selection["text"] = selection["text"][:8_000]
        system, user = _mermaid_prompt(name, source_text[:60_000], selection, instruction)
        target = selection
        original = selection["text"]
        model = None
    else:
        model = documents.parse_document(data, name, mime)
        if model.get("error") or not model.get("editable"):
            raise BadRequestError(
                model.get("error") or f"{name} is read-only in the document preview")
        if not documents.is_document(name, mime, data):
            raise BadRequestError(
                f"{name} is not a supported document; open a DOCX, PDF, XLSX, PPTX, ODT, "
                "ODS, ODP or RTF file")
        try:
            target = documents.describe_selection(model, selection_raw)
        except documents.DocumentError as error:
            raise BadRequestError(str(error)) from None
        target = dict(target)
        target["block"] = {key: value for key, value in target["block"].items()
                           if key != "runs"}
        system, user = _document_prompt(name, model, target, instruction)
        original = target["text"]
        selection = {"kind": target["kind"], "block_id": target["block_id"],
                     "block_type": target["block"].get("type")}
        if target["kind"] == "text":
            selection.update(text=target["text"], start=target["start"], end=target["end"])
        elif target["kind"] == "cells":
            selection["range"] = dict(target["cells"])
            selection["text"] = target["text"]
    config = {
        "model": model_id,
        "messages": [{"role": "user", "content": user}],
        "system_prompt": system,
        "temperature": 0.1,
    }
    prepare = getattr(gateway, "prepare", None)
    entry: dict = {"id": model_id, "name": model_id}
    if callable(prepare):
        try:
            resolved, _request = prepare(config)
            if isinstance(resolved, dict):
                entry = resolved
        except Exception as error:  # noqa: BLE001 - surface model validation before SSE opens
            message = str(error) or "The selected model could not be prepared"
            raise BadRequestError(message) from None
    prepared = PreparedEdit(
        kind=kind, name=name, mime=mime, config=config, selection=selection,
        target=target, original=original, data=data, model=model,
        source_meta=source_meta,
    )
    prepared.config["model"] = str(entry.get("id") or model_id)
    prepared.source_meta["model_name"] = str(entry.get("name") or model_id)
    return prepared


def _clean_reply(reply: str, kind: str) -> str:
    value = str(reply or "").strip()
    if value.startswith("```") and "```" in value[3:]:
        first_newline = value.find("\n")
        if first_newline > 0:
            value = value[first_newline + 1:]
        else:
            value = value[3:]
        closing = value.rfind("```")
        if closing >= 0:
            value = value[:closing]
        value = value.strip("\n")
    if kind == "mermaid":
        lines = value.split("\n")
        if lines and lines[0].strip().lower() in {"mermaid", "mmd"}:
            value = "\n".join(lines[1:]).strip()
    return value.strip("\n") if kind == "document" else value.strip()


def stream_edit(app, prepared: PreparedEdit, cancelled: threading.Event | None = None):
    """Yield the edit's SSE events, returning an accept-ready preview result."""
    cancelled = cancelled or threading.Event()
    original = prepared.original
    yield {
        "type": "start",
        "kind": prepared.kind,
        "name": prepared.name,
        "format": prepared.model.get("format") if prepared.model else "mermaid",
        "selection": prepared.selection,
        "original": original[:8_000],
        "model": prepared.config.get("model"),
        "model_name": prepared.source_meta.get("model_name"),
    }
    parts: list[str] = []
    final_event: dict = {}
    for event in app.gateway.stream(prepared.config, cancelled):
        if cancelled.is_set():
            return
        kind = event.get("type")
        if kind == "delta":
            chunk = str(event.get("text") or "")
            if not chunk:
                continue
            if sum(len(part) for part in parts) + len(chunk) > MAX_REPLY_CHARS:
                raise BadRequestError(
                    "The model's edit was too long for the document; ask for a smaller change")
            parts.append(chunk)
            yield {"type": "delta", "text": chunk}
        elif kind == "status":
            yield {"type": "status", "message": str(event.get("message") or "")[:400]}
        elif kind == "done":
            final_event = event
            break
    reply = _clean_reply(str(final_event.get("reply") or "".join(parts)), prepared.kind)
    if not reply.strip():
        raise BadRequestError(
            "The model returned no edit text; try again, rephrase the request or choose another model")
    meta = {
        "model": final_event.get("model_id") or prepared.config.get("model") or "",
        "model_name": final_event.get("model_name") or prepared.source_meta.get("model_name") or "",
        "usage": final_event.get("usage") or {},
        "elapsed": final_event.get("elapsed"),
        "finish_reason": final_event.get("finish_reason") or "",
    }
    if prepared.kind == "mermaid":
        original_source = prepared.data.decode("utf-8", errors="replace")
        yield {
            "type": "done",
            "text": reply,
            "source": reply,
            "original": original_source[:8_000],
            "changed": reply.strip() != original_source.strip(),
            "name": prepared.name,
            "kind": "mermaid",
            "mime": "text/vnd.mermaid",
            "data_url": documents.encode_data_url(reply.encode("utf-8"), "text/vnd.mermaid"),
            "version": prepared.source_meta.get("version"),
            **meta,
        }
        return
    assert prepared.model is not None
    try:
        new_data, updated = documents.apply_document_edit(
            prepared.data, prepared.name, prepared.selection, reply, mime=prepared.mime)
    except documents.DocumentError as error:
        raise BadRequestError(
            f"The edit could not be applied to the document: {error}") from None
    result = {
        "type": "done",
        "text": reply,
        "document": updated,
        "data_url": documents.encode_data_url(new_data, prepared.mime),
        "summary": documents.edit_summary(prepared.model, updated),
        "changed": new_data != prepared.data,
        "name": prepared.name,
        "format": updated.get("format") or prepared.model.get("format"),
        "mime": prepared.mime,
        "version": prepared.source_meta.get("version"),
        "selection": prepared.selection,
        **meta,
    }
    yield result
