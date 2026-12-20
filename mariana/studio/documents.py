"""Common document formats: bounded parsing, normalised blocks and text edits.

The IDE and Chat preview PDF, Word, spreadsheets, presentations, OpenDocument,
RTF and EPUB files without third-party packages.  Every parser produces the
same bounded block model the browser renders; edits rewrite the owning format
(OOXML/ODF XML, text, or a PDF text overlay) so a marked area can be changed
by an assistant and shown as a live preview.  No parser executes content or
extracts archives to disk.
"""

from __future__ import annotations

import base64
import copy
import csv
import io
import mimetypes
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from html.parser import HTMLParser
from pathlib import Path

MAX_DOCUMENT_BYTES = 10_000_000
MAX_DOCUMENT_EDIT_BYTES = 10_000_000
MAX_ZIP_ENTRIES = 2_000
MAX_ZIP_ENTRY_BYTES = 16_000_000
MAX_BLOCKS = 1_500
MAX_TABLE_ROWS = 300
MAX_TABLE_COLUMNS = 32
MAX_SHEET_ROWS = 500
MAX_SHEET_COLUMNS = 50
MAX_TEXT_CHARS = 400_000
MAX_IMAGE_BYTES = 800_000
MAX_TOTAL_IMAGE_BYTES = 3_000_000
MAX_PDF_PAGES = 200
MAX_PDF_TEXT_CHARS = 300_000
MAX_PDF_OBJECTS = 20_000

DOCUMENT_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
    ".odt": "odt",
    ".ods": "ods",
    ".odp": "odp",
    ".rtf": "rtf",
    ".epub": "epub",
    ".mmd": "mermaid",
    ".mermaid": "mermaid",
}
DOCUMENT_MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "odt": "application/vnd.oasis.opendocument.text",
    "ods": "application/vnd.oasis.opendocument.spreadsheet",
    "odp": "application/vnd.oasis.opendocument.presentation",
    "rtf": "application/rtf",
    "epub": "application/epub+zip",
    "mermaid": "text/vnd.mermaid",
}
_MIME_FORMATS = {mime: fmt for fmt, mime in DOCUMENT_MIME.items()}
_LEGACY_SUFFIXES = frozenset({".doc", ".xls", ".ppt"})

_WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_DRAWING = "http://schemas.openxmlformats.org/drawingml/2006/main"
_PRESENTATION = "http://schemas.openxmlformats.org/presentationml/2006/main"
_OFFICE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_ODF_OFFICE = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
_ODF_TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_ODF_TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_ODF_DRAW = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
_ODF_STYLE = "urn:oasis:names:tc:opendocument:xmlns:style:1.0"
_ODF_FO = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
_ODF_XLINK = "http://www.w3.org/1999/xlink"
_ODF_PRESENTATION = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"
_ODF_SVG = "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
_XML = "http://www.w3.org/XML/1998/namespace"
_EPUB_OPF = "http://www.idpf.org/2007/opf"
_EPUB_CONTAINER = "urn:oasis:names:tc:opendocument:xmlns:container"

for _prefix, _namespace in (
    ("w", _WORD), ("x", _SHEET), ("a", _DRAWING), ("p", _PRESENTATION),
    ("r", _OFFICE_REL), ("office", _ODF_OFFICE), ("text", _ODF_TEXT),
    ("table", _ODF_TABLE), ("draw", _ODF_DRAW), ("style", _ODF_STYLE),
    ("fo", _ODF_FO), ("xlink", _ODF_XLINK), ("presentation", _ODF_PRESENTATION),
    ("svg", _ODF_SVG), ("opc", _PKG_REL),
):
    try:
        ET.register_namespace(_prefix, _namespace)
    except ValueError:
        pass

_DATA_URL = re.compile(r"^data:([^;,]*)?(;base64)?,(.*)$", re.S)
_NUMERIC = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_INTEGER = re.compile(r"^[+-]?\d+$")
_CELL_REF = re.compile(r"^\$?([A-Za-z]+)\$?(\d+)$")


class DocumentError(ValueError):
    """A document could not be parsed or edited with an actionable reason."""


def _q(namespace: str, tag: str) -> str:
    return f"{{{namespace}}}{tag}"


def _local(tag: str) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _text(value) -> str:
    return str("" if value is None else value)


def _clean(value, limit: int = MAX_TEXT_CHARS) -> str:
    cleaned = _text(value).replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    return cleaned[:limit]


def document_format(name: str = "", mime: str = "", data: bytes = b"") -> str:
    """Return the canonical document format for a name, MIME type or bytes."""
    suffix = Path(str(name or "")).suffix.lower()
    if suffix in DOCUMENT_EXTENSIONS:
        return DOCUMENT_EXTENSIONS[suffix]
    if suffix in _LEGACY_SUFFIXES:
        return "legacy"
    normalized = str(mime or "").split(";", 1)[0].strip().lower()
    if normalized in _MIME_FORMATS:
        return _MIME_FORMATS[normalized]
    if normalized == "text/rtf":
        return "rtf"
    if data:
        head = bytes(data[:512])
        if head.startswith(b"%PDF-"):
            return "pdf"
        if head.lstrip().startswith(b"{\\rtf"):
            return "rtf"
        if head.startswith(b"PK\x03\x04"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    names = set(archive.namelist()[:400])
                if "word/document.xml" in names:
                    return "docx"
                if "xl/workbook.xml" in names:
                    return "xlsx"
                if "ppt/presentation.xml" in names:
                    return "pptx"
                if "mimetype" in names:
                    kind = archive_mimetype(data)
                    for fmt, value in DOCUMENT_MIME.items():
                        if value == kind:
                            return fmt
                if "META-INF/container.xml" in names:
                    return "epub"
            except (zipfile.BadZipFile, OSError):
                pass
    return ""


def archive_mimetype(data: bytes) -> str:
    """The uncompressed ``mimetype`` entry of an ODF or EPUB archive."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return archive.read("mimetype").decode("ascii", "ignore").strip()
    except (zipfile.BadZipFile, KeyError, OSError):
        return ""


def is_document(name: str = "", mime: str = "", data: bytes = b"") -> bool:
    """Whether the preview should hand this file to the document renderer."""
    fmt = document_format(name, mime, data)
    return fmt in {"pdf", "docx", "xlsx", "pptx", "odt", "ods", "odp", "rtf", "epub"}


def document_mime(name: str = "", mime: str = "", data: bytes = b"") -> str:
    """A stable content type for a document, falling back to the filename."""
    normalized = str(mime or "").split(";", 1)[0].strip().lower()
    if normalized and normalized not in {"application/octet-stream", "binary/octet-stream"}:
        if normalized.startswith("image/") or "/" in normalized:
            return normalized
    fmt = document_format(name, "", data)
    if fmt in DOCUMENT_MIME:
        return DOCUMENT_MIME[fmt]
    guessed, _ = mimetypes.guess_type(str(name or ""))
    return guessed or "application/octet-stream"


def decode_data_url(value, limit: int = MAX_DOCUMENT_BYTES) -> tuple[bytes, str]:
    """Decode a data URL into bytes plus its MIME type, with a size limit."""
    if not isinstance(value, str) or not value.startswith("data:"):
        raise DocumentError("A document data URL is required")
    match = _DATA_URL.match(value)
    if not match:
        raise DocumentError("That data URL is malformed")
    mime = (match.group(1) or "application/octet-stream").strip().lower()
    payload = match.group(3)
    try:
        if match.group(2):
            data = base64.b64decode(payload, validate=True)
        else:
            from urllib.parse import unquote_to_bytes
            data = unquote_to_bytes(payload)
    except (ValueError, base64.binascii.Error) as error:
        raise DocumentError("The document payload is not valid base64") from error
    if len(data) > limit:
        raise DocumentError(
            f"The document is {len(data) // 1_000_000} MB; the limit is "
            f"{limit // 1_000_000} MB"
        )
    return data, mime


def encode_data_url(data: bytes, mime: str) -> str:
    """Encode bytes as a base64 data URL."""
    return f"data:{mime or 'application/octet-stream'};base64," + base64.b64encode(data).decode("ascii")


# ---------------------------------------------------------------------------
# Block model helpers


def _merge_run(runs: list[dict], text: str, **fmt) -> None:
    if not text:
        return
    cleaned = {key: value for key, value in fmt.items()
               if value and key in {"bold", "italic", "underline", "strike", "code", "href"}}
    if runs and {key: value for key, value in runs[-1].items() if key != "text"} == cleaned:
        runs[-1]["text"] += text
        return
    item = {"text": text}
    item.update(cleaned)
    runs.append(item)


def _run_text(runs) -> str:
    return "".join(str(item.get("text") or "") for item in (runs or [])
                   if isinstance(item, dict))


def _plain_runs(runs) -> list[dict] | None:
    """The runs when any formatting or link was captured; otherwise ``None``."""
    items = [item for item in (runs or []) if isinstance(item, dict) and item.get("text")]
    if not items:
        return None
    formatted = any(key != "text" for item in items for key in item)
    return items if formatted else None


class _Builder:
    """Bounded collector: assigns stable ``bN`` ids in document order."""

    def __init__(self) -> None:
        self.blocks: list[dict] = []
        self.truncated = False
        self.chars = 0
        self.image_bytes = 0

    def add(self, kind: str, *, text: str | None = None, runs=None, **fields) -> dict | None:
        if len(self.blocks) >= MAX_BLOCKS:
            self.truncated = True
            return None
        block: dict = {"id": f"b{len(self.blocks)}", "type": kind}
        if text is not None:
            value = _clean(text)
            room = MAX_TEXT_CHARS - self.chars
            if len(value) > room:
                value = value[:max(0, room)]
                self.truncated = True
            self.chars += len(value)
            block["text"] = value
            plain = _plain_runs(runs)
            if plain:
                block["runs"] = plain
        for key, value in fields.items():
            if value is None:
                continue
            block[key] = value
        self.blocks.append(block)
        return block

    def image(self, data_url: str, size: int, *, alt: str = "", **fields) -> dict | None:
        if not data_url or size <= 0:
            return None
        if size > MAX_IMAGE_BYTES or self.image_bytes + size > MAX_TOTAL_IMAGE_BYTES:
            return None
        self.image_bytes += size
        return self.add("image", src=data_url, alt=alt, **fields)


def _outline(blocks: list[dict]) -> list[dict]:
    outline = []
    for block in blocks:
        if block.get("type") == "heading":
            item = {"id": block["id"], "text": block.get("text", "")[:160],
                    "level": max(1, min(6, int(block.get("level") or 1)))}
            for key in ("page", "slide", "sheet"):
                if key in block:
                    item[key] = block[key]
            outline.append(item)
    return outline


def _finish(name: str, fmt: str, kind: str, builder: _Builder, *, editable: bool,
            title: str = "", error: str = "", **extra) -> dict:
    model = {
        "name": name,
        "filename": name,
        "format": fmt,
        "kind": kind,
        "title": _clean(title or name, 300),
        "editable": bool(editable) and not error,
        "truncated": builder.truncated,
        "blocks": builder.blocks,
        "outline": _outline(builder.blocks),
        "mime": DOCUMENT_MIME.get(fmt, "application/octet-stream"),
    }
    if error:
        model["error"] = error
    model.update(extra)
    return model


def _message_model(name: str, fmt: str, message: str, *, editable: bool = False) -> dict:
    builder = _Builder()
    builder.add("paragraph", text=message)
    model = _finish(name, fmt, "document", builder, editable=editable, error=message)
    model["editable"] = editable
    return model


def _kind_for(fmt: str) -> str:
    if fmt in {"xlsx", "ods"}:
        return "spreadsheet"
    if fmt in {"pptx", "odp"}:
        return "presentation"
    if fmt == "pdf":
        return "pdf"
    return "document"


# ---------------------------------------------------------------------------
# Archive and XML helpers


def _open_zip(data: bytes) -> zipfile.ZipFile:
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentError(
            f"The document is {len(data) // 1_000_000} MB; the limit is "
            f"{MAX_DOCUMENT_BYTES // 1_000_000} MB")
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise DocumentError("This document is not a valid ZIP container") from error
    infos = archive.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        archive.close()
        raise DocumentError("This document has too many embedded entries to preview safely")
    for info in infos:
        if info.file_size > MAX_ZIP_ENTRY_BYTES and not info.is_dir():
            archive.close()
            raise DocumentError(f"The document entry {info.filename[:80]} is too large to preview")
    return archive


def _zip_entry(archive: zipfile.ZipFile, name: str, required: bool = False) -> bytes | None:
    try:
        info = archive.getinfo(name)
    except KeyError:
        if required:
            raise DocumentError(f"This document is missing {name}") from None
        return None
    if info.is_dir():
        return None
    if info.file_size > MAX_ZIP_ENTRY_BYTES:
        raise DocumentError(f"The document entry {name[:80]} is too large to preview")
    try:
        return archive.read(info)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise DocumentError(f"The document entry {name[:80]} could not be read") from error


def _rewrite_zip(data: bytes, replacements: dict[str, bytes]) -> bytes:
    """Copy every archive entry, replacing the named XML or media entries."""
    source = _open_zip(data)
    output = io.BytesIO()
    try:
        with zipfile.ZipFile(output, "w") as target:
            for info in source.infolist():
                raw = replacements.get(info.filename)
                if raw is None:
                    if info.is_dir():
                        raw = b""
                    else:
                        raw = _zip_entry(source, info.filename) or b""
                clone = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                clone.compress_type = info.compress_type
                clone.external_attr = info.external_attr
                clone.internal_attr = info.internal_attr
                clone.create_system = info.create_system
                clone.comment = info.comment
                target.writestr(clone, raw)
            for name, raw in replacements.items():
                if not any(item.filename == name for item in source.infolist()):
                    target.writestr(name, raw)
    finally:
        source.close()
    return output.getvalue()


def _parse_xml(payload: bytes, label: str, *, max_bytes: int = MAX_ZIP_ENTRY_BYTES) -> ET.Element:
    if not payload or len(payload) > max_bytes:
        raise DocumentError(f"{label} is empty or too large to read")
    try:
        return ET.fromstring(payload)
    except ET.ParseError as error:
        raise DocumentError(f"{label} is not valid XML ({str(error)[:120]})") from error


def _serialize_xml(root: ET.Element) -> bytes:
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _rels_path(part: str) -> str:
    directory, _, filename = part.rpartition("/")
    return f"{directory}/_rels/{filename}.rels" if directory else f"_rels/{filename}.rels"


def _zip_path(base_dir: str, target: str) -> str:
    target = str(target or "").replace("\\", "/")
    if target.startswith("/"):
        combined = target.lstrip("/")
    elif base_dir:
        combined = f"{base_dir}/{target}"
    else:
        combined = target
    parts: list[str] = []
    for part in combined.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


def _ooxml_rels(archive: zipfile.ZipFile, part: str) -> dict[str, dict]:
    payload = _zip_entry(archive, _rels_path(part))
    if not payload:
        return {}
    root = _parse_xml(payload, _rels_path(part))
    base = part.rpartition("/")[0]
    rels: dict[str, dict] = {}
    for item in root:
        if _local(item.tag) != "Relationship":
            continue
        rel_id = item.get("Id") or ""
        target = _zip_path(base, item.get("Target") or "")
        rels[rel_id] = {
            "target": target,
            "type": item.get("Type") or "",
            "mode": item.get("TargetMode") or "",
        }
    return rels


_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)


def _image_mime(name: str, payload: bytes) -> str | None:
    for magic, mime in _IMAGE_MAGIC:
        if payload.startswith(magic):
            return mime
    if payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return "image/webp"
    if payload.lstrip()[:4] in (b"<svg", b"<?xm"):
        return "image/svg+xml"
    guessed, _ = mimetypes.guess_type(str(name))
    if guessed and guessed.startswith("image/"):
        return guessed
    return None


class _Images:
    """Bounded embedded-image loader for a document archive."""

    def __init__(self, archive: zipfile.ZipFile) -> None:
        self.archive = archive
        self.total = 0

    def load(self, path: str) -> tuple[str, int] | None:
        try:
            payload = _zip_entry(self.archive, path)
        except DocumentError:
            return None
        if not payload:
            return None
        mime = _image_mime(path, payload)
        if not mime:
            return None
        if len(payload) > MAX_IMAGE_BYTES or self.total + len(payload) > MAX_TOTAL_IMAGE_BYTES:
            return None
        self.total += len(payload)
        return f"data:{mime};base64," + base64.b64encode(payload).decode("ascii"), len(payload)


# ---------------------------------------------------------------------------
# DOCX


def _docx_styles(archive: zipfile.ZipFile) -> dict[str, str]:
    payload = _zip_entry(archive, "word/styles.xml")
    if not payload:
        return {}
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return {}
    styles: dict[str, str] = {}
    for style in root.findall(_q(_WORD, "style")):
        style_id = style.get(_q(_WORD, "styleId")) or ""
        name = style.find(_q(_WORD, "name"))
        label = name.get(_q(_WORD, "val")) if name is not None else ""
        if style_id:
            styles[style_id] = label or style_id
    return styles


def _docx_style_info(styles: dict[str, str], style_id: str, paragraph) -> tuple[str, int]:
    label = str(styles.get(style_id, style_id or "")).strip().lower()
    ppr = paragraph.find(_q(_WORD, "pPr"))
    if ppr is not None:
        outline = ppr.find(_q(_WORD, "outlineLvl"))
        if outline is not None:
            try:
                return "heading", max(1, min(6, int(outline.get(_q(_WORD, "val"))) + 1))
            except (TypeError, ValueError):
                pass
    match = re.search(r"(?:heading|heading\s*)(\d)", label) or re.fullmatch(r"h(\d)", label)
    if match:
        return "heading", max(1, min(6, int(match.group(1))))
    if label == "title":
        return "heading", 1
    if label == "subtitle":
        return "heading", 2
    return "paragraph", 0


def _docx_run_format(run, href: str = "") -> dict:
    flags: dict = {}
    if href:
        flags["href"] = href
    rpr = run.find(_q(_WORD, "rPr"))
    if rpr is None:
        return flags

    def enabled(tag: str) -> bool:
        item = rpr.find(_q(_WORD, tag))
        if item is None:
            return False
        value = item.get(_q(_WORD, "val"))
        return value not in {"0", "false", "off", "none"}

    if enabled("b"):
        flags["bold"] = True
    if enabled("i"):
        flags["italic"] = True
    if enabled("u"):
        flags["underline"] = True
    if enabled("strike"):
        flags["strike"] = True
    return flags


def _docx_paragraph_content(paragraph, rels: dict[str, dict], images: _Images) -> tuple[str, list[dict], list[dict]]:
    runs: list[dict] = []
    found_images: list[dict] = []

    def walk(node, href: str = "") -> None:
        for child in node:
            tag = child.tag
            if tag == _q(_WORD, "r"):
                fmt = _docx_run_format(child, href)
                for sub in child:
                    sub_tag = sub.tag
                    if sub_tag == _q(_WORD, "t"):
                        _merge_run(runs, sub.text or "", **fmt)
                    elif sub_tag == _q(_WORD, "tab"):
                        _merge_run(runs, "\t", **fmt)
                    elif sub_tag in {_q(_WORD, "br"), _q(_WORD, "cr")}:
                        _merge_run(runs, "\n", **fmt)
                    elif sub_tag in {_q(_WORD, "drawing"), _q(_WORD, "pict")}:
                        for blip in sub.iter(_q(_DRAWING, "blip")):
                            rel = blip.get(_q(_OFFICE_REL, "embed")) or blip.get(_q(_OFFICE_REL, "link"))
                            target = (rels.get(rel or "") or {}).get("target")
                            loaded = images.load(target) if target else None
                            if loaded:
                                found_images.append({
                                    "src": loaded[0], "alt": Path(target).name,
                                    "bytes": loaded[1],
                                })
            elif tag == _q(_WORD, "hyperlink"):
                rel_id = child.get(_q(_OFFICE_REL, "id")) or ""
                target = (rels.get(rel_id) or {}).get("target") or ""
                walk(child, target)
            elif tag in {_q(_WORD, "ins"), _q(_WORD, "smartTag"), _q(_WORD, "sdt"),
                         _q(_WORD, "sdtContent"), _q(_WORD, "moveTo")}:
                walk(child, href)
            elif tag == _q(_WORD, "t"):
                _merge_run(runs, child.text or "", **({} if not href else {"href": href}))
            elif tag == _q(_WORD, "del") or tag == _q(_WORD, "moveFrom"):
                continue

    walk(paragraph)
    return _run_text(runs), runs, found_images


def _docx_cell_text(cell, rels: dict[str, dict]) -> str:
    pieces = []
    for paragraph in cell.findall(_q(_WORD, "p")):
        text, _runs, _images = _docx_paragraph_content(paragraph, rels, _NoImages())  # type: ignore[arg-type]
        if text.strip():
            pieces.append(text)
    return "\n".join(pieces)


class _NoImages:
    def load(self, path: str):
        return None


def _docx_table_rows(table, rels: dict[str, dict]) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in table.findall(_q(_WORD, "tr"))[:MAX_TABLE_ROWS]:
        cells = []
        for cell in row.findall(_q(_WORD, "tc"))[:MAX_TABLE_COLUMNS]:
            cells.append(_docx_cell_text(cell, rels))
        rows.append(cells)
    return rows


def _walk_docx(container, builder: _Builder, rels: dict[str, dict], styles: dict[str, str],
               images, refs: dict[str, dict] | None = None) -> None:
    for child in container:
        tag = child.tag
        if tag == _q(_WORD, "p"):
            text, runs, found_images = _docx_paragraph_content(child, rels, images)
            ppr = child.find(_q(_WORD, "pPr"))
            style_id = ""
            if ppr is not None:
                style = ppr.find(_q(_WORD, "pStyle"))
                if style is not None:
                    style_id = style.get(_q(_WORD, "val")) or ""
            kind, level = _docx_style_info(styles, style_id, child)
            list_info = None
            if ppr is not None:
                numbering = ppr.find(_q(_WORD, "numPr"))
                if numbering is not None:
                    ilvl = numbering.find(_q(_WORD, "ilvl"))
                    try:
                        list_level = int(ilvl.get(_q(_WORD, "val"))) + 1 if ilvl is not None else 1
                    except (TypeError, ValueError):
                        list_level = 1
                    list_info = {"level": max(1, min(9, list_level)), "ordered": False}
                    kind = "list_item"
            if text.strip():
                fields: dict = {}
                if kind == "heading":
                    fields["level"] = level
                elif kind == "list_item" and list_info:
                    fields.update(list_info)
                block = builder.add(kind, text=text, runs=runs, **fields)
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "paragraph", "element": child}
            for image in found_images:
                block = builder.image(image["src"], image["bytes"], alt=image["alt"])
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "image"}
        elif tag == _q(_WORD, "tbl"):
            rows = _docx_table_rows(child, rels)
            if rows:
                header = False
                first_row = child.find(_q(_WORD, "tr"))
                if first_row is not None:
                    trpr = first_row.find(_q(_WORD, "trPr"))
                    if trpr is not None and trpr.find(_q(_WORD, "tblHeader")) is not None:
                        header = True
                block = builder.add("table", rows=rows, header_row=header,
                                    row_count=len(rows),
                                    col_count=max((len(row) for row in rows), default=0))
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "table", "element": child}
        elif tag in {_q(_WORD, "sdt"), _q(_WORD, "sdtContent"), _q(_WORD, "ins"), _q(_WORD, "customXml")}:
            _walk_docx(child, builder, rels, styles, images, refs)


def _parse_docx(data: bytes, name: str) -> dict:
    with _open_zip(data) as archive:
        payload = _zip_entry(archive, "word/document.xml", required=True)
        root = _parse_xml(payload or b"", "word/document.xml")
        rels = _ooxml_rels(archive, "word/document.xml")
        styles = _docx_styles(archive)
        images = _Images(archive)
        body = root.find(_q(_WORD, "body"))
        if body is None:
            raise DocumentError("The Word document has no body")
        builder = _Builder()
        _walk_docx(body, builder, rels, styles, images)
        core = _zip_entry(archive, "docProps/core.xml")
        title = ""
        if core:
            try:
                core_root = ET.fromstring(core)
                for node in core_root.iter():
                    if _local(node.tag) == "title" and node.text:
                        title = node.text
                        break
            except ET.ParseError:
                pass
        return _finish(name, "docx", "document", builder, editable=True, title=title)


def _docx_clear_paragraph(paragraph) -> ET.Element:
    first_rpr = None
    for run in paragraph.iter(_q(_WORD, "r")):
        rpr = run.find(_q(_WORD, "rPr"))
        if rpr is not None:
            first_rpr = copy.deepcopy(rpr)
            break
    for child in list(paragraph):
        if child.tag != _q(_WORD, "pPr"):
            paragraph.remove(child)
    return first_rpr


def _docx_write_run(run: ET.Element, text: str) -> None:
    for child in list(run):
        if child.tag != _q(_WORD, "rPr"):
            run.remove(child)
    parts = re.split(r"(\n|\t)", text)
    for part in parts:
        if part == "\n":
            ET.SubElement(run, _q(_WORD, "br"))
        elif part == "\t":
            ET.SubElement(run, _q(_WORD, "tab"))
        elif part:
            node = ET.SubElement(run, _q(_WORD, "t"))
            node.set(f"{{{_XML}}}space", "preserve")
            node.text = part


def _docx_set_paragraph(paragraph, text: str) -> None:
    rpr = _docx_clear_paragraph(paragraph)
    run = ET.SubElement(paragraph, _q(_WORD, "r"))
    if rpr is not None:
        run.append(rpr)
    _docx_write_run(run, text)


def _docx_split_cell(cell) -> list[ET.Element]:
    paragraphs = cell.findall(_q(_WORD, "p"))
    if not paragraphs:
        paragraph = ET.SubElement(cell, _q(_WORD, "p"))
        paragraphs = [paragraph]
    for extra in paragraphs[1:]:
        cell.remove(extra)
    return paragraphs


def _docx_set_cell(cell, text: str) -> None:
    paragraph = _docx_split_cell(cell)[0]
    _docx_set_paragraph(paragraph, text)


def _docx_table_grid(table) -> list[list[ET.Element]]:
    grid: list[list[ET.Element]] = []
    for row in table.findall(_q(_WORD, "tr")):
        grid.append(row.findall(_q(_WORD, "tc")))
    return grid



def _edit_docx(data: bytes, block_id: str, new_text: str | None,
               cells: dict | None = None) -> bytes:
    with _open_zip(data) as archive:
        payload = _zip_entry(archive, "word/document.xml", required=True) or b""
        root = _parse_xml(payload, "word/document.xml")
        rels = _ooxml_rels(archive, "word/document.xml")
        styles = _docx_styles(archive)
        body = root.find(_q(_WORD, "body"))
        if body is None:
            raise DocumentError("The Word document has no body")
        builder = _Builder()
        refs: dict[str, dict] = {}
        _walk_docx(body, builder, rels, styles, _Images(archive), refs)
        target = refs.get(block_id)
        if target is None:
            raise DocumentError("That marked area no longer exists in the document")
        if cells is not None:
            if target.get("kind") != "table":
                raise DocumentError("Marked cells must belong to a table")
            grid = _docx_table_grid(target["element"])
            start_row = int(cells["row_start"])
            start_col = int(cells["col_start"])
            for offset_row, row in enumerate(cells.get("rows") or []):
                row_index = start_row + offset_row
                if row_index >= len(grid):
                    break
                for offset_col, value in enumerate(row):
                    col_index = start_col + offset_col
                    if col_index >= len(grid[row_index]):
                        continue
                    _docx_set_cell(grid[row_index][col_index], _text(value))
        else:
            if target.get("kind") != "paragraph":
                raise DocumentError("Only text blocks can be replaced directly")
            _docx_set_paragraph(target["element"], _text(new_text))
        replacement = _serialize_xml(root)
    return _rewrite_zip(data, {"word/document.xml": replacement})


# ---------------------------------------------------------------------------
# OOXML spreadsheets


def _column_index(letters: str) -> int:
    index = 0
    for char in str(letters).upper():
        if "A" <= char <= "Z":
            index = index * 26 + (ord(char) - 64)
    return max(0, index - 1)


def _column_name(index: int) -> str:
    value = int(index) + 1
    letters = ""
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    payload = _zip_entry(archive, "xl/sharedStrings.xml")
    if not payload:
        return []
    root = _parse_xml(payload, "xl/sharedStrings.xml")
    strings = []
    for item in root.findall(_q(_SHEET, "si")):
        pieces = [node.text or "" for node in item.iter(_q(_SHEET, "t"))]
        strings.append("".join(pieces))
    return strings


def _xlsx_sheets(archive: zipfile.ZipFile) -> list[dict]:
    payload = _zip_entry(archive, "xl/workbook.xml", required=True) or b""
    root = _parse_xml(payload, "xl/workbook.xml")
    rels = _ooxml_rels(archive, "xl/workbook.xml")
    sheets = []
    for item in root.iter(_q(_SHEET, "sheet")):
        name = item.get("name") or f"Sheet {len(sheets) + 1}"
        rel_id = item.get(_q(_OFFICE_REL, "id")) or ""
        target = (rels.get(rel_id) or {}).get("target") or ""
        if not target:
            target = f"xl/worksheets/sheet{len(sheets) + 1}.xml"
        sheets.append({"name": name, "path": target})
    if not sheets:
        raise DocumentError("The spreadsheet has no sheets")
    return sheets


def _xlsx_sheet_rows(payload: bytes, shared: list[str]) -> tuple[list[list[str]], int, int, bool]:
    root = _parse_xml(payload, "worksheet")
    rows: list[list[str]] = []
    max_cols = 0
    truncated = False
    for row in root.iter(_q(_SHEET, "row")):
        if len(rows) >= MAX_SHEET_ROWS:
            truncated = True
            break
        values: dict[int, str] = {}
        next_col = 0
        for cell in row.findall(_q(_SHEET, "c")):
            ref = cell.get("r") or ""
            match = _CELL_REF.match(ref)
            col = _column_index(match.group(1)) if match else next_col
            next_col = col + 1
            if col >= MAX_SHEET_COLUMNS:
                truncated = True
                continue
            kind = cell.get("t") or ""
            value = ""
            if kind == "inlineStr":
                node = cell.find(_q(_SHEET, "is"))
                if node is not None:
                    value = "".join(item.text or "" for item in node.iter(_q(_SHEET, "t")))
            else:
                node = cell.find(_q(_SHEET, "v"))
                raw = node.text if node is not None else ""
                if kind == "s":
                    try:
                        value = shared[int(raw or "0")]
                    except (ValueError, IndexError):
                        value = ""
                elif kind == "b":
                    value = "TRUE" if raw in {"1", "true", "TRUE"} else "FALSE"
                elif kind in {"str", "e"}:
                    value = raw or ""
                else:
                    value = raw or ""
                if not value:
                    formula = cell.find(_q(_SHEET, "f"))
                    if formula is not None and formula.text:
                        value = "=" + formula.text
            values[col] = _clean(value, 10_000)
            max_cols = max(max_cols, col + 1)
        if values:
            width = max(values) + 1
            row_values = [values.get(index, "") for index in range(min(width, MAX_SHEET_COLUMNS))]
        else:
            row_values = []
        rows.append(row_values)
    while rows and not any(rows[-1]):
        rows.pop()
    return rows, max(len(row) for row in rows) if rows else 0, max_cols, truncated


def _parse_xlsx(data: bytes, name: str) -> dict:
    with _open_zip(data) as archive:
        shared = _xlsx_shared_strings(archive)
        sheets = _xlsx_sheets(archive)
        builder = _Builder()
        for sheet in sheets:
            payload = _zip_entry(archive, sheet["path"])
            if payload is None:
                continue
            rows, width, _cols, truncated = _xlsx_sheet_rows(payload, shared)
            if truncated:
                builder.truncated = True
            builder.add("sheet", name=sheet["name"], rows=rows,
                        row_count=len(rows), col_count=width)
        return _finish(name, "xlsx", "spreadsheet", builder, editable=True)


def _xlsx_cell_element(root: ET.Element, row_index: int, col_index: int):
    sheet_data = root.find(_q(_SHEET, "sheetData"))
    if sheet_data is None:
        sheet_data = ET.SubElement(root, _q(_SHEET, "sheetData"))
    row_ref = row_index + 1
    row = None
    rows = sheet_data.findall(_q(_SHEET, "row"))
    for item in rows:
        try:
            number = int(item.get("r") or "0")
        except ValueError:
            continue
        if number == row_ref:
            row = item
            break
    if row is None:
        row = ET.Element(_q(_SHEET, "row"), {"r": str(row_ref)})
        inserted = False
        for index, item in enumerate(list(sheet_data)):
            try:
                number = int(item.get("r") or "0")
            except ValueError:
                number = 0
            if number > row_ref:
                sheet_data.insert(index, row)
                inserted = True
                break
        if not inserted:
            sheet_data.append(row)
    cell_ref = f"{_column_name(col_index)}{row_ref}"
    cell = None
    for item in row.findall(_q(_SHEET, "c")):
        if (item.get("r") or "").upper() == cell_ref:
            cell = item
            break
    if cell is None:
        cell = ET.Element(_q(_SHEET, "c"), {"r": cell_ref})
        inserted = False
        for index, item in enumerate(list(row)):
            match = _CELL_REF.match(item.get("r") or "")
            if match and _column_index(match.group(1)) > col_index:
                row.insert(index, cell)
                inserted = True
                break
        if not inserted:
            row.append(cell)
    row.set("spans", f"1:{max(col_index + 1, 1)}")
    return cell


def _xlsx_set_cell(cell: ET.Element, value: str) -> None:
    value = _text(value)
    for child in list(cell):
        cell.remove(child)
    cell.attrib.pop("t", None)
    stripped = value.strip()
    if _NUMERIC.match(stripped) and not (len(stripped) > 1 and stripped.startswith("0") and stripped[1] != "."):
        node = ET.SubElement(cell, _q(_SHEET, "v"))
        node.text = stripped
    elif stripped in {"TRUE", "FALSE"}:
        cell.set("t", "b")
        node = ET.SubElement(cell, _q(_SHEET, "v"))
        node.text = "1" if stripped == "TRUE" else "0"
    else:
        cell.set("t", "inlineStr")
        inline = ET.SubElement(cell, _q(_SHEET, "is"))
        node = ET.SubElement(inline, _q(_SHEET, "t"))
        node.set(f"{{{_XML}}}space", "preserve")
        node.text = value


def _edit_xlsx(data: bytes, block_id: str, cells: dict) -> bytes:
    with _open_zip(data) as archive:
        sheets = _xlsx_sheets(archive)
        try:
            index = int(block_id.lstrip("b"))
        except ValueError:
            raise DocumentError("Unknown spreadsheet sheet") from None
        if index < 0 or index >= len(sheets):
            raise DocumentError("That marked sheet no longer exists")
        sheet = sheets[index]
        payload = _zip_entry(archive, sheet["path"], required=True) or b""
        root = _parse_xml(payload, sheet["path"])
        start_row = int(cells["row_start"])
        start_col = int(cells["col_start"])
        for offset_row, row in enumerate(cells.get("rows") or []):
            for offset_col, value in enumerate(row):
                if start_row + offset_row >= MAX_SHEET_ROWS or start_col + offset_col >= MAX_SHEET_COLUMNS:
                    continue
                cell = _xlsx_cell_element(root, start_row + offset_row, start_col + offset_col)
                _xlsx_set_cell(cell, value)
        replacement = _serialize_xml(root)
    return _rewrite_zip(data, {sheet["path"]: replacement})


# ---------------------------------------------------------------------------
# PPTX


def _pptx_slides(archive: zipfile.ZipFile) -> list[str]:
    payload = _zip_entry(archive, "ppt/presentation.xml", required=True) or b""
    root = _parse_xml(payload, "ppt/presentation.xml")
    rels = _ooxml_rels(archive, "ppt/presentation.xml")
    slides = []
    for item in root.iter(_q(_PRESENTATION, "sldId")):
        rel_id = item.get(_q(_OFFICE_REL, "id")) or ""
        target = (rels.get(rel_id) or {}).get("target") or ""
        if target:
            slides.append(target)
    if not slides:
        for name in sorted(archive.namelist()):
            if re.fullmatch(r"ppt/slides/slide\d+\.xml", name):
                slides.append(name)
    return slides[:MAX_PDF_PAGES]


def _pptx_paragraph_runs(paragraph) -> tuple[str, list[dict]]:
    runs: list[dict] = []
    for node in paragraph:
        tag = node.tag
        if tag == _q(_DRAWING, "r"):
            rpr = node.find(_q(_DRAWING, "rPr"))
            fmt: dict = {}
            if rpr is not None:
                if rpr.get("b") in {"1", "true"}:
                    fmt["bold"] = True
                if rpr.get("i") in {"1", "true"}:
                    fmt["italic"] = True
                if rpr.get("u") and rpr.get("u") != "none":
                    fmt["underline"] = True
                if rpr.get("strike"):
                    fmt["strike"] = True
            text_node = node.find(_q(_DRAWING, "t"))
            if text_node is not None:
                _merge_run(runs, text_node.text or "", **fmt)
        elif tag == _q(_DRAWING, "br"):
            _merge_run(runs, "\n")
        elif tag == _q(_DRAWING, "fld"):
            text_node = node.find(_q(_DRAWING, "t"))
            if text_node is not None:
                _merge_run(runs, text_node.text or "")
    return _run_text(runs), runs


def _pptx_paragraph_kind(paragraph, placeholder: str) -> tuple[str, dict]:
    ppr = paragraph.find(_q(_DRAWING, "pPr"))
    level = 1
    bullet = False
    if ppr is not None:
        try:
            level = max(1, min(9, int(ppr.get("lvl") or "0") + 1))
        except ValueError:
            level = 1
        bullet = any(ppr.find(_q(_DRAWING, tag)) is not None
                     for tag in ("buChar", "buAutoNum", "buBlip"))
    if placeholder in {"title", "ctrTitle"}:
        return "heading", {"level": 1}
    if placeholder in {"subTitle"}:
        return "heading", {"level": 2}
    if bullet:
        return "list_item", {"level": level, "ordered": False}
    return "paragraph", {}


def _pptx_text_body(shape, builder: _Builder, slide_no: int, refs: dict | None, path: str) -> None:
    nv = shape.find(_q(_PRESENTATION, "nvSpPr"))
    placeholder = ""
    if nv is not None:
        ph = nv.find(f"{_q(_PRESENTATION, 'nvPr')}/{_q(_PRESENTATION, 'ph')}")
        if ph is not None:
            placeholder = ph.get("type") or "body"
    tx_body = shape.find(_q(_PRESENTATION, "txBody"))
    if tx_body is None:
        return
    for paragraph in tx_body.findall(_q(_DRAWING, "p")):
        text, runs = _pptx_paragraph_runs(paragraph)
        if not text.strip():
            continue
        kind, fields = _pptx_paragraph_kind(paragraph, placeholder)
        block = builder.add(kind, text=text, runs=runs, slide=slide_no, **fields)
        if block and refs is not None:
            refs[block["id"]] = {"kind": "paragraph", "element": paragraph, "path": path}


def _pptx_table(table, builder: _Builder, slide_no: int, refs: dict | None, path: str) -> None:
    rows = []
    for row in table.findall(_q(_DRAWING, "tr"))[:MAX_TABLE_ROWS]:
        cells = []
        for cell in row.findall(_q(_DRAWING, "tc"))[:MAX_TABLE_COLUMNS]:
            pieces = []
            tx_body = cell.find(_q(_DRAWING, "txBody"))
            if tx_body is not None:
                for paragraph in tx_body.findall(_q(_DRAWING, "p")):
                    text, _runs = _pptx_paragraph_runs(paragraph)
                    if text:
                        pieces.append(text)
            cells.append("\n".join(pieces))
        rows.append(cells)
    if rows:
        block = builder.add("table", rows=rows, slide=slide_no, header_row=True,
                            row_count=len(rows),
                            col_count=max((len(row) for row in rows), default=0))
        if block and refs is not None:
            refs[block["id"]] = {"kind": "table", "element": table, "path": path}


def _walk_pptx_shapes(container, builder: _Builder, slide_no: int, rels: dict[str, dict],
                      images: _Images, refs: dict[str, dict] | None, path: str) -> None:
    for child in container:
        tag = child.tag
        if tag == _q(_PRESENTATION, "sp"):
            _pptx_text_body(child, builder, slide_no, refs, path)
        elif tag == _q(_PRESENTATION, "graphicFrame"):
            table = child.find(f".//{_q(_DRAWING, 'tbl')}")
            if table is not None:
                _pptx_table(table, builder, slide_no, refs, path)
        elif tag == _q(_PRESENTATION, "pic"):
            for blip in child.iter(_q(_DRAWING, "blip")):
                rel_id = blip.get(_q(_OFFICE_REL, "embed")) or blip.get(_q(_OFFICE_REL, "link"))
                target = (rels.get(rel_id or "") or {}).get("target")
                loaded = images.load(target) if target else None
                if loaded:
                    builder.image(loaded[0], loaded[1], alt=Path(target).name, slide=slide_no)
        elif tag == _q(_PRESENTATION, "grpSp"):
            _walk_pptx_shapes(child, builder, slide_no, rels, images, refs, path)


def _pptx_notes_text(archive: zipfile.ZipFile, slide_path: str) -> str:
    rels = _ooxml_rels(archive, slide_path)
    notes_path = ""
    for entry in rels.values():
        if entry.get("type", "").endswith("/notesSlide") and entry.get("target"):
            notes_path = entry["target"]
            break
    if not notes_path:
        return ""
    payload = _zip_entry(archive, notes_path)
    if not payload:
        return ""
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return ""
    pieces = []
    for shape in root.iter(_q(_PRESENTATION, "sp")):
        nv = shape.find(_q(_PRESENTATION, "nvSpPr"))
        if nv is not None:
            ph = nv.find(f"{_q(_PRESENTATION, 'nvPr')}/{_q(_PRESENTATION, 'ph')}")
            if ph is not None and ph.get("type") == "sldNum":
                continue
        tx_body = shape.find(_q(_PRESENTATION, "txBody"))
        if tx_body is None:
            continue
        for paragraph in tx_body.findall(_q(_DRAWING, "p")):
            text, _runs = _pptx_paragraph_runs(paragraph)
            if text.strip():
                pieces.append(text)
    return "\n".join(pieces)


def _parse_pptx(data: bytes, name: str) -> dict:
    with _open_zip(data) as archive:
        slides = _pptx_slides(archive)
        images = _Images(archive)
        builder = _Builder()
        for index, slide_path in enumerate(slides, start=1):
            payload = _zip_entry(archive, slide_path)
            if payload is None:
                continue
            root = _parse_xml(payload, slide_path)
            tree = root.find(f".//{_q(_PRESENTATION, 'spTree')}")
            if tree is not None:
                rels = _ooxml_rels(archive, slide_path)
                _walk_pptx_shapes(tree, builder, index, rels, images, None, slide_path)
            notes = _pptx_notes_text(archive, slide_path)
            if notes.strip():
                builder.add("note", text=notes, slide=index)
        return _finish(name, "pptx", "presentation", builder, editable=True,
                       slide_count=len(slides))


def _pptx_set_paragraph(paragraph, text: str) -> None:
    first_rpr = None
    for node in paragraph.findall(_q(_DRAWING, "r")):
        rpr = node.find(_q(_DRAWING, "rPr"))
        if rpr is not None:
            first_rpr = copy.deepcopy(rpr)
            break
    for child in list(paragraph):
        if child.tag not in {_q(_DRAWING, "pPr"), _q(_DRAWING, "endParaRPr")}:
            paragraph.remove(child)
    parts = re.split(r"(\n)", _text(text))
    for part in parts:
        if part == "\n":
            ET.SubElement(paragraph, _q(_DRAWING, "br"))
        elif part:
            run = ET.SubElement(paragraph, _q(_DRAWING, "r"))
            if first_rpr is not None:
                run.append(copy.deepcopy(first_rpr))
            node = ET.SubElement(run, _q(_DRAWING, "t"))
            node.text = part


def _pptx_set_cell(cell, text: str) -> None:
    tx_body = cell.find(_q(_DRAWING, "txBody"))
    if tx_body is None:
        tx_body = ET.SubElement(cell, _q(_DRAWING, "txBody"))
    body = ET.SubElement(tx_body, _q(_DRAWING, "bodyPr"))
    body.set("wrap", "square")
    paragraphs = tx_body.findall(_q(_DRAWING, "p"))
    if not paragraphs:
        paragraph = ET.SubElement(tx_body, _q(_DRAWING, "p"))
        paragraphs = [paragraph]
    for extra in paragraphs[1:]:
        tx_body.remove(extra)
    _pptx_set_paragraph(paragraphs[0], text)


def _edit_pptx(data: bytes, block_id: str, new_text: str | None,
               cells: dict | None = None) -> bytes:
    with _open_zip(data) as archive:
        slides = _pptx_slides(archive)
        images = _Images(archive)
        builder = _Builder()
        refs: dict[str, dict] = {}
        roots: dict[str, ET.Element] = {}
        for index, slide_path in enumerate(slides, start=1):
            payload = _zip_entry(archive, slide_path)
            if payload is None:
                continue
            root = _parse_xml(payload, slide_path)
            roots[slide_path] = root
            tree = root.find(f".//{_q(_PRESENTATION, 'spTree')}")
            if tree is not None:
                rels = _ooxml_rels(archive, slide_path)
                _walk_pptx_shapes(tree, builder, index, rels, images, refs, slide_path)
            notes = _pptx_notes_text(archive, slide_path)
            if notes.strip():
                builder.add("note", text=notes, slide=index)
        target = refs.get(block_id)
        if target is None:
            raise DocumentError("That marked area no longer exists in the presentation")
        if cells is not None:
            if target.get("kind") != "table":
                raise DocumentError("Marked cells must belong to a table")
            table = target["element"]
            grid = [row.findall(_q(_DRAWING, "tc")) for row in table.findall(_q(_DRAWING, "tr"))]
            start_row = int(cells["row_start"])
            start_col = int(cells["col_start"])
            for offset_row, row in enumerate(cells.get("rows") or []):
                row_index = start_row + offset_row
                if row_index >= len(grid):
                    break
                for offset_col, value in enumerate(row):
                    col_index = start_col + offset_col
                    if col_index >= len(grid[row_index]):
                        continue
                    _pptx_set_cell(grid[row_index][col_index], _text(value))
        else:
            if target.get("kind") != "paragraph":
                raise DocumentError("Only text blocks can be replaced directly")
            _pptx_set_paragraph(target["element"], _text(new_text))
        slide_path = target.get("path") or slides[0]
        replacement = _serialize_xml(roots[slide_path])
    return _rewrite_zip(data, {slide_path: replacement})


# ---------------------------------------------------------------------------
# OpenDocument (ODT, ODS, ODP)


def _odf_styles(root: ET.Element) -> dict[str, dict]:
    styles: dict[str, dict] = {}
    for style in root.iter(_q(_ODF_STYLE, "style")):
        name = style.get(_q(_ODF_STYLE, "name")) or ""
        props = style.find(_q(_ODF_STYLE, "text-properties"))
        flags: dict = {}
        if props is not None:
            if (props.get(_q(_ODF_FO, "font-weight")) or "").lower() == "bold":
                flags["bold"] = True
            if (props.get(_q(_ODF_FO, "font-style")) or "").lower() == "italic":
                flags["italic"] = True
            decoration = (props.get(_q(_ODF_FO, "text-underline-style")) or "").lower()
            if decoration and decoration != "none":
                flags["underline"] = True
            if (props.get(_q(_ODF_FO, "text-line-through-style")) or "").lower() not in {"", "none"}:
                flags["strike"] = True
        if name:
            styles[name] = flags
    return styles


def _odf_runs(element, styles: dict[str, dict], href: str = "") -> list[dict]:
    runs: list[dict] = []

    def walk(node, link: str, inherited: dict) -> None:
        if node.text:
            _merge_run(runs, node.text, **inherited, **(({"href": link} if link else {})))
        for child in node:
            tag = child.tag
            if tag == _q(_ODF_TEXT, "s"):
                try:
                    count = max(1, min(50, int(child.get(_q(_ODF_TEXT, "c")) or "1")))
                except ValueError:
                    count = 1
                _merge_run(runs, " " * count, **inherited)
            elif tag == _q(_ODF_TEXT, "tab"):
                _merge_run(runs, "\t", **inherited)
            elif tag == _q(_ODF_TEXT, "line-break"):
                _merge_run(runs, "\n", **inherited)
            elif tag == _q(_ODF_TEXT, "a"):
                child_link = child.get(_q(_ODF_XLINK, "href")) or link
                walk(child, child_link, inherited)
            elif tag == _q(_ODF_OFFICE, "annotation"):
                pass
            else:
                flags = dict(inherited)
                style_name = child.get(_q(_ODF_TEXT, "style-name"))
                if style_name and style_name in styles:
                    flags.update(styles[style_name])
                walk(child, link, flags)
            if child.tail:
                _merge_run(runs, child.tail, **inherited, **(({"href": link} if link else {})))

    flags = {key: value for key, value in styles.get(element.get(_q(_ODF_TEXT, "style-name")) or "", {}).items()}
    walk(element, href, flags)
    return runs


def _odf_table_rows(table) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in table.findall(_q(_ODF_TABLE, "table-row")):
        repeat_rows = 1
        try:
            repeat_rows = max(1, min(50, int(row.get(_q(_ODF_TABLE, "number-rows-repeated")) or "1")))
        except ValueError:
            repeat_rows = 1
        cells: list[str] = []
        for cell in row.findall(_q(_ODF_TABLE, "table-cell")):
            try:
                repeat = max(1, min(50, int(cell.get(_q(_ODF_TABLE, "number-columns-repeated")) or "1")))
            except ValueError:
                repeat = 1
            pieces = []
            for paragraph in cell.findall(_q(_ODF_TEXT, "p")):
                runs = _odf_runs(paragraph, {})
                text = _run_text(runs)
                if text.strip():
                    pieces.append(text)
            value = "\n".join(pieces)
            if not value:
                value = cell.get(_q(_ODF_OFFICE, "string-value")) or ""
                if not value and cell.get(_q(_ODF_OFFICE, "value")) is not None:
                    value = cell.get(_q(_ODF_OFFICE, "value")) or ""
                if not value and cell.get(_q(_ODF_OFFICE, "boolean-value")):
                    value = "TRUE" if cell.get(_q(_ODF_OFFICE, "boolean-value")) == "true" else "FALSE"
            for _ in range(min(repeat, MAX_TABLE_COLUMNS - len(cells))):
                cells.append(_clean(value, 10_000))
            if len(cells) >= MAX_TABLE_COLUMNS:
                break
        for _ in range(min(repeat_rows, MAX_TABLE_ROWS - len(rows))):
            rows.append(list(cells))
        if len(rows) >= MAX_TABLE_ROWS:
            break
    while rows and not any(rows[-1]):
        rows.pop()
    return rows


def _walk_odt(container, builder: _Builder, styles: dict[str, dict], images: _Images,
              refs: dict[str, dict] | None = None, level: int = 1) -> None:
    for child in container:
        tag = child.tag
        if tag == _q(_ODF_TEXT, "h"):
            runs = _odf_runs(child, styles)
            text = _run_text(runs)
            outline = 1
            try:
                outline = max(1, min(6, int(child.get(_q(_ODF_TEXT, "outline-level")) or "1")))
            except ValueError:
                outline = 1
            if text.strip():
                block = builder.add("heading", text=text, runs=runs, level=outline)
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "paragraph", "element": child, "path": "content.xml"}
        elif tag == _q(_ODF_TEXT, "p"):
            runs = _odf_runs(child, styles)
            text = _run_text(runs)
            if text.strip():
                block = builder.add("paragraph", text=text, runs=runs)
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "paragraph", "element": child, "path": "content.xml"}
            for image in child.iter(_q(_ODF_DRAW, "image")):
                href = image.get(_q(_ODF_XLINK, "href")) or ""
                if href:
                    loaded = images.load(_zip_path("", href))
                    if loaded:
                        builder.image(loaded[0], loaded[1], alt=Path(href).name)
        elif tag == _q(_ODF_TEXT, "list"):
            _walk_odf_list(child, builder, styles, images, refs, 1)
        elif tag == _q(_ODF_TABLE, "table"):
            rows = _odf_table_rows(child)
            if rows:
                block = builder.add("table", rows=rows,
                                    name=child.get(_q(_ODF_TABLE, "name")) or "",
                                    header_row=True, row_count=len(rows),
                                    col_count=max((len(row) for row in rows), default=0))
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "table", "element": child, "path": "content.xml"}
        elif tag in {_q(_ODF_TEXT, "section"), _q(_ODF_TEXT, "index-body")}:
            _walk_odt(child, builder, styles, images, refs, level)


def _walk_odf_list(list_node, builder: _Builder, styles: dict[str, dict], images: _Images,
                   refs: dict[str, dict] | None, level: int) -> None:
    ordered = False
    style_name = list_node.get(_q(_ODF_TEXT, "style-name")) or ""
    if "number" in style_name.lower() or "ordered" in style_name.lower():
        ordered = True
    for item in list_node.findall(_q(_ODF_TEXT, "list-item")):
        for child in item:
            if child.tag == _q(_ODF_TEXT, "p"):
                runs = _odf_runs(child, styles)
                text = _run_text(runs)
                if text.strip():
                    block = builder.add("list_item", text=text, runs=runs, level=level, ordered=ordered)
                    if block and refs is not None:
                        refs[block["id"]] = {"kind": "paragraph", "element": child, "path": "content.xml"}
            elif child.tag == _q(_ODF_TEXT, "list"):
                _walk_odf_list(child, builder, styles, images, refs, level + 1)


def _parse_odt(data: bytes, name: str) -> dict:
    with _open_zip(data) as archive:
        payload = _zip_entry(archive, "content.xml", required=True) or b""
        root = _parse_xml(payload, "content.xml")
        styles = _odf_styles(root)
        body = root.find(f"{_q(_ODF_OFFICE, 'body')}/{_q(_ODF_OFFICE, 'text')}")
        if body is None:
            raise DocumentError("The OpenDocument text file has no body")
        builder = _Builder()
        _walk_odt(body, builder, styles, _Images(archive))
        return _finish(name, "odt", "document", builder, editable=True)


def _parse_ods(data: bytes, name: str) -> dict:
    with _open_zip(data) as archive:
        payload = _zip_entry(archive, "content.xml", required=True) or b""
        root = _parse_xml(payload, "content.xml")
        body = root.find(f"{_q(_ODF_OFFICE, 'body')}/{_q(_ODF_OFFICE, 'spreadsheet')}")
        if body is None:
            raise DocumentError("The OpenDocument spreadsheet has no body")
        builder = _Builder()
        for table in body.findall(_q(_ODF_TABLE, "table")):
            rows = _odf_table_rows(table)
            builder.add("sheet", name=table.get(_q(_ODF_TABLE, "name")) or f"Sheet {len(builder.blocks) + 1}",
                        rows=rows, row_count=len(rows),
                        col_count=max((len(row) for row in rows), default=0))
        return _finish(name, "ods", "spreadsheet", builder, editable=True)


def _parse_odp(data: bytes, name: str) -> dict:
    with _open_zip(data) as archive:
        payload = _zip_entry(archive, "content.xml", required=True) or b""
        root = _parse_xml(payload, "content.xml")
        styles = _odf_styles(root)
        body = root.find(f"{_q(_ODF_OFFICE, 'body')}/{_q(_ODF_OFFICE, 'presentation')}")
        if body is None:
            raise DocumentError("The OpenDocument presentation has no body")
        builder = _Builder()
        images = _Images(archive)
        pages = body.findall(_q(_ODF_DRAW, "page"))
        for index, page in enumerate(pages, start=1):
            _walk_odp_page(page, builder, styles, images, index)
        return _finish(name, "odp", "presentation", builder, editable=True,
                       slide_count=len(pages))


def _walk_odp_page(page, builder: _Builder, styles: dict[str, dict], images: _Images,
                   slide_no: int, refs: dict[str, dict] | None = None) -> None:
    for frame in page:
        tag = frame.tag
        if tag in {_q(_ODF_DRAW, "frame"), _q(_ODF_DRAW, "custom-shape"), _q(_ODF_DRAW, "g"),
                   _q(_ODF_DRAW, "rect"), _q(_ODF_DRAW, "ellipse")}:
            presentation_class = (frame.get(_q(_ODF_PRESENTATION, "class")) or "").lower()
            for paragraph in frame.iter(_q(_ODF_TEXT, "p")):
                runs = _odf_runs(paragraph, styles)
                text = _run_text(runs)
                if not text.strip():
                    continue
                fields: dict = {"slide": slide_no}
                if presentation_class in {"title", "subtitle"}:
                    kind = "heading"
                    fields["level"] = 1 if presentation_class == "title" else 2
                else:
                    kind = "paragraph"
                block = builder.add(kind, text=text, runs=runs, **fields)
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "paragraph", "element": paragraph}
            for image in frame.iter(_q(_ODF_DRAW, "image")):
                href = image.get(_q(_ODF_XLINK, "href")) or ""
                if href:
                    loaded = images.load(_zip_path("", href))
                    if loaded:
                        builder.image(loaded[0], loaded[1], alt=Path(href).name, slide=slide_no)
        elif tag == _q(_ODF_TABLE, "table"):
            rows = _odf_table_rows(frame)
            if rows:
                block = builder.add("table", rows=rows, slide=slide_no, header_row=True,
                                    row_count=len(rows),
                                    col_count=max((len(row) for row in rows), default=0))
                if block and refs is not None:
                    refs[block["id"]] = {"kind": "table", "element": frame}
        elif tag == _q(_ODF_PRESENTATION, "notes"):
            pieces = []
            for paragraph in frame.iter(_q(_ODF_TEXT, "p")):
                text = _run_text(_odf_runs(paragraph, styles))
                if text.strip():
                    pieces.append(text)
            if pieces:
                builder.add("note", text="\n".join(pieces), slide=slide_no)


def _odf_set_paragraph(paragraph, text: str) -> None:
    for child in list(paragraph):
        paragraph.remove(child)
    paragraph.text = ""
    parts = re.split(r"(\n|\t)", _text(text))
    cursor: ET.Element = paragraph
    if paragraph.text is None:
        paragraph.text = ""
    for part in parts:
        if part == "\n":
            node = ET.SubElement(paragraph, _q(_ODF_TEXT, "line-break"))
            node.tail = ""
            cursor = node
        elif part == "\t":
            node = ET.SubElement(paragraph, _q(_ODF_TEXT, "tab"))
            node.tail = ""
            cursor = node
        elif part:
            if cursor is paragraph and not list(paragraph):
                paragraph.text = (paragraph.text or "") + part
            else:
                cursor.tail = (cursor.tail or "") + part


def _odf_set_cell(cell, text: str) -> None:
    for child in list(cell):
        cell.remove(child)
    cell.text = ""
    for attr in (_q(_ODF_OFFICE, "value"), _q(_ODF_OFFICE, "string-value"),
                 _q(_ODF_OFFICE, "date-value"), _q(_ODF_OFFICE, "boolean-value"),
                 _q(_ODF_OFFICE, "currency"), _q(_ODF_OFFICE, "time-value")):
        cell.attrib.pop(attr, None)
    cell.set(_q(_ODF_OFFICE, "value-type"), "string")
    paragraph = ET.SubElement(cell, _q(_ODF_TEXT, "p"))
    _odf_set_paragraph(paragraph, text)


def _odf_grid(table) -> list[list[ET.Element]]:
    rows: list[list[ET.Element]] = []
    for row in table.findall(_q(_ODF_TABLE, "table-row")):
        rows.append(row.findall(_q(_ODF_TABLE, "table-cell")))
    return rows


def _edit_odf(data: bytes, fmt: str, block_id: str, new_text: str | None,
              cells: dict | None = None) -> bytes:
    with _open_zip(data) as archive:
        payload = _zip_entry(archive, "content.xml", required=True) or b""
        root = _parse_xml(payload, "content.xml")
        styles = _odf_styles(root)
        if fmt == "odt":
            body = root.find(f"{_q(_ODF_OFFICE, 'body')}/{_q(_ODF_OFFICE, 'text')}")
            if body is None:
                raise DocumentError("The OpenDocument text file has no body")
            builder = _Builder()
            refs: dict[str, dict] = {}
            _walk_odt(body, builder, styles, _Images(archive), refs)
            target = refs.get(block_id)
            if target is None:
                raise DocumentError("That marked area no longer exists in the document")
            if cells is not None:
                if target.get("kind") != "table":
                    raise DocumentError("Marked cells must belong to a table")
                grid = _odf_grid(target["element"])
                _apply_cell_grid(grid, cells, _odf_set_cell)
            else:
                if target.get("kind") != "paragraph":
                    raise DocumentError("Only text blocks can be replaced directly")
                _odf_set_paragraph(target["element"], _text(new_text))
        elif fmt == "ods":
            body = root.find(f"{_q(_ODF_OFFICE, 'body')}/{_q(_ODF_OFFICE, 'spreadsheet')}")
            if body is None:
                raise DocumentError("The OpenDocument spreadsheet has no body")
            tables = body.findall(_q(_ODF_TABLE, "table"))
            try:
                index = int(block_id.lstrip("b"))
            except ValueError:
                raise DocumentError("Unknown spreadsheet sheet") from None
            if index < 0 or index >= len(tables):
                raise DocumentError("That marked sheet no longer exists")
            if cells is None:
                raise DocumentError("Mark a cell or range of cells to edit a spreadsheet")
            table = tables[index]
            _ensure_odf_grid(table, cells)
            grid = _odf_grid(table)
            _apply_cell_grid(grid, cells, _odf_set_cell)
        else:
            body = root.find(f"{_q(_ODF_OFFICE, 'body')}/{_q(_ODF_OFFICE, 'presentation')}")
            if body is None:
                raise DocumentError("The OpenDocument presentation has no body")
            # Re-walk slide frames with the same traversal as the parser so
            # block ids line up exactly.
            slides = body.findall(_q(_ODF_DRAW, "page"))
            builder = _Builder()
            refs = {}
            image_loader = _Images(archive)
            for index, page in enumerate(slides, start=1):
                _walk_odp_page(page, builder, styles, image_loader, index, refs)
            target = refs.get(block_id)
            if target is None:
                raise DocumentError("That marked area no longer exists in the presentation")
            if cells is not None:
                if target.get("kind") != "table":
                    raise DocumentError("Marked cells must belong to a table")
                grid = _odf_grid(target["element"])
                _apply_cell_grid(grid, cells, _odf_set_cell)
            else:
                if target.get("kind") != "paragraph":
                    raise DocumentError("Only text blocks can be replaced directly")
                _odf_set_paragraph(target["element"], _text(new_text))
        replacement = _serialize_xml(root)
    return _rewrite_zip(data, {"content.xml": replacement})



def _apply_cell_grid(grid: list[list[ET.Element]], cells: dict, writer) -> None:
    start_row = int(cells["row_start"])
    start_col = int(cells["col_start"])
    for offset_row, row in enumerate(cells.get("rows") or []):
        row_index = start_row + offset_row
        if row_index >= len(grid):
            break
        for offset_col, value in enumerate(row):
            col_index = start_col + offset_col
            if col_index >= len(grid[row_index]):
                continue
            writer(grid[row_index][col_index], _text(value))


def _ensure_odf_grid(table, cells: dict) -> None:
    needed_rows = int(cells["row_start"]) + len(cells.get("rows") or [])
    needed_cols = int(cells["col_start"]) + max((len(row) for row in cells.get("rows") or []), default=0)
    rows = table.findall(_q(_ODF_TABLE, "table-row"))
    while len(rows) < needed_rows:
        row = ET.SubElement(table, _q(_ODF_TABLE, "table-row"))
        rows.append(row)
    for row in rows[:needed_rows]:
        existing = row.findall(_q(_ODF_TABLE, "table-cell"))
        while len(existing) < needed_cols:
            cell = ET.SubElement(row, _q(_ODF_TABLE, "table-cell"))
            existing.append(cell)


# ---------------------------------------------------------------------------
# RTF


def _parse_rtf(data: bytes, name: str) -> dict:
    try:
        source = data.decode("cp1252")
    except UnicodeDecodeError:
        source = data.decode("latin-1", errors="replace")
    if not source.lstrip().startswith("{\\rtf"):
        raise DocumentError("The RTF file does not start with an RTF header")
    builder = _Builder()
    paragraphs: list[list[dict]] = [[]]
    state_stack: list[dict] = []
    state = {"bold": False, "italic": False, "underline": False, "skip": False, "uc": 1}
    ignored_destinations = {
        "fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "header", "footer",
        "headerl", "headerr", "footerl", "footerr", "listtable", "listoverridetable",
        "rsidtbl", "generator", "xmlnstbl", "themedata", "colorschememapping", "panose",
        "fldinst", "datafield", "latentstyles", "datastore",
    }
    index = 0
    length = len(source)
    pending_skip = 0

    def add(text: str) -> None:
        if state["skip"]:
            return
        fmt = {}
        if state["bold"]:
            fmt["bold"] = True
        if state["italic"]:
            fmt["italic"] = True
        if state["underline"]:
            fmt["underline"] = True
        _merge_run(paragraphs[-1], text, **fmt)

    while index < length:
        char = source[index]
        if char == "{":
            state_stack.append(dict(state))
            index += 1
        elif char == "}":
            if state_stack:
                state = state_stack.pop()
            index += 1
        elif char == "\\":
            index += 1
            if index >= length:
                break
            nxt = source[index]
            if nxt in "\\{}":
                if pending_skip:
                    pending_skip -= 1
                else:
                    add(nxt)
                index += 1
                continue
            if nxt == "'":
                hex_text = source[index + 1:index + 3]
                index += 3
                if pending_skip:
                    pending_skip -= 1
                else:
                    try:
                        add(bytes([int(hex_text, 16)]).decode("cp1252", "replace"))
                    except ValueError:
                        pass
                continue
            if nxt == "*":
                state["skip"] = True
                index += 1
                continue
            if nxt in "\r\n":
                if nxt == "\r" and source[index + 1:index + 2] == "\n":
                    index += 1
                add("\n")
                index += 1
                continue
            match = re.match(r"([a-zA-Z]+)(-?\d+)? ?", source[index:])
            if not match:
                index += 1
                continue
            word = match.group(1)
            param = match.group(2)
            index += match.end()
            if word in ignored_destinations:
                state["skip"] = True
                continue
            if word == "par":
                paragraphs.append([])
            elif word == "line":
                add("\n")
            elif word == "tab":
                add("\t")
            elif word == "b":
                state["bold"] = param != "0"
            elif word == "i":
                state["italic"] = param != "0"
            elif word == "ul":
                state["underline"] = param != "0"
            elif word == "uc":
                try:
                    state["uc"] = max(0, min(4, int(param or "1")))
                except ValueError:
                    state["uc"] = 1
            elif word == "u":
                try:
                    codepoint = int(param or "0")
                    if codepoint < 0:
                        codepoint += 65536
                    add(chr(codepoint))
                except (ValueError, OverflowError):
                    pass
                pending_skip = state["uc"]
            elif word in {"pard", "plain"}:
                if word == "plain":
                    state["bold"] = state["italic"] = state["underline"] = False
            elif word in {"fonttbl", "colortbl", "stylesheet", "info", "pict"}:
                state["skip"] = True
        elif char in "\r\n":
            index += 1
        else:
            if pending_skip:
                pending_skip -= 1
            else:
                add(char)
            index += 1
    for runs in paragraphs:
        text = _run_text(runs).strip("\n")
        if text.strip():
            builder.add("paragraph", text=text, runs=runs)
    title = ""
    match = re.search(r"\\title\s+([^\\}]+)", source)
    if match:
        title = match.group(1).strip()
    return _finish(name, "rtf", "document", builder, editable=True, title=title)


def _rtf_escape(text: str) -> str:
    output = []
    for char in text:
        if char == "\\":
            output.append("\\\\")
        elif char == "{":
            output.append("\\{")
        elif char == "}":
            output.append("\\}")
        elif char == "\n":
            output.append("\\line ")
        elif char == "\t":
            output.append("\\tab ")
        elif ord(char) < 128:
            output.append(char)
        else:
            code = ord(char)
            if code > 65535:
                code -= 65536
                high, low = divmod(code, 1024)
                output.append(f"\\u{0xD800 + high}?\\u{0xDC00 + low}?")
            else:
                output.append(f"\\u{code}?")
    return "".join(output)


def _edit_rtf(data: bytes, block_id: str, new_text: str) -> bytes:
    model = _parse_rtf(data, "document.rtf")
    blocks = model["blocks"]
    target = next((block for block in blocks if block["id"] == block_id), None)
    if target is None or target.get("type") != "paragraph":
        raise DocumentError("That marked area no longer exists in the document")
    paragraphs = [block.get("text", "") for block in blocks if block.get("type") == "paragraph"]
    indices = [block["id"] for block in blocks if block.get("type") == "paragraph"]
    position = indices.index(block_id)
    paragraphs[position] = _text(new_text)
    body = "\\par\n".join(_rtf_escape(line) for line in paragraphs)
    payload = ("{\\rtf1\\ansi\\deff0{\\fonttbl{\\f0 Helvetica;}}\n" + body + "}").encode("cp1252", "replace")
    return payload


# ---------------------------------------------------------------------------
# EPUB


class _EpubHtml(HTMLParser):
    def __init__(self, builder: _Builder, on_href=None) -> None:
        super().__init__(convert_charrefs=True)
        self.builder = builder
        self.on_href = on_href
        self.stack: list[str] = []
        self.current: dict | None = None
        self.list_depth = 0
        self.list_ordered = False
        self.skip_depth = 0

    def _flush(self) -> None:
        if self.current is None:
            return
        text = " ".join("".join(self.current["parts"]).split())
        kind = self.current["kind"]
        fields = self.current["fields"]
        if text:
            self.builder.add(kind, text=text, **fields)
        self.current = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in {"script", "style", "head", "nav", "svg"}:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._flush()
            self.current = {"kind": "heading", "parts": [], "fields": {"level": int(tag[1])}}
        elif tag == "p":
            self._flush()
            self.current = {"kind": "paragraph", "parts": [], "fields": {}}
        elif tag == "blockquote":
            self._flush()
            self.current = {"kind": "quote", "parts": [], "fields": {}}
        elif tag in {"ul", "ol"}:
            self._flush()
            self.list_depth += 1
            self.list_ordered = tag == "ol"
        elif tag == "li":
            self._flush()
            self.current = {"kind": "list_item", "parts": [],
                            "fields": {"level": max(1, self.list_depth), "ordered": self.list_ordered}}
        elif tag == "pre":
            self._flush()
            self.current = {"kind": "code", "parts": [], "fields": {}}
        elif tag == "img" and self.on_href:
            attrs_map = {key.lower(): value for key, value in attrs}
            src = attrs_map.get("src") or ""
            if src:
                self.on_href(src, attrs_map.get("alt") or "")
        elif tag == "br" and self.current is not None:
            self.current["parts"].append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"script", "style", "head", "nav", "svg"}:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li", "pre"}:
            self._flush()
        elif tag in {"ul", "ol"}:
            self._flush()
            self.list_depth = max(0, self.list_depth - 1)

    def handle_data(self, data):
        if self.skip_depth or self.current is None:
            return
        self.current["parts"].append(data)


def _parse_epub(data: bytes, name: str) -> dict:
    with _open_zip(data) as archive:
        container = _zip_entry(archive, "META-INF/container.xml")
        if not container:
            raise DocumentError("The EPUB is missing META-INF/container.xml")
        container_root = ET.fromstring(container)
        opf_path = ""
        for node in container_root.iter():
            if _local(node.tag) == "rootfile":
                opf_path = node.get("full-path") or ""
                break
        if not opf_path:
            raise DocumentError("The EPUB does not declare a package document")
        opf_payload = _zip_entry(archive, opf_path, required=True) or b""
        opf = ET.fromstring(opf_payload)
        manifest: dict[str, str] = {}
        for item in opf.iter():
            if _local(item.tag) == "item":
                manifest[item.get("id") or ""] = item.get("href") or ""
        package_dir = opf_path.rpartition("/")[0]
        order = []
        for item in opf.iter():
            if _local(item.tag) == "itemref":
                href = manifest.get(item.get("idref") or "")
                if href:
                    order.append(_zip_path(package_dir, href))
        if not order:
            order = [_zip_path(package_dir, href) for href in manifest.values()
                     if re.search(r"\.(?:x?html?)$", href, re.I)]
        builder = _Builder()
        images = _Images(archive)
        for chapter in order[:MAX_PDF_PAGES]:
            payload = _zip_entry(archive, chapter)
            if not payload:
                continue
            chapter_dir = chapter.rpartition("/")[0]

            def on_href(src: str, alt: str, base: str = chapter_dir) -> None:
                loaded = images.load(_zip_path(base, src))
                if loaded:
                    builder.image(loaded[0], loaded[1], alt=alt or Path(src).name)

            parser = _EpubHtml(builder, on_href)
            try:
                parser.feed(payload.decode("utf-8", errors="replace"))
                parser.close()
            except Exception:  # noqa: BLE001 - keep chapters that partially parsed
                pass
        title = ""
        for node in opf.iter():
            if _local(node.tag) == "title" and node.text:
                title = node.text
                break
        return _finish(name, "epub", "document", builder, editable=False, title=title,
                       editable_reason="EPUB viewing is read-only; edit the source XHTML chapters.")


# ---------------------------------------------------------------------------
# PDF parsing and overlay editing


class _PdfName(str):
    pass


class _PdfKeyword(str):
    pass


class _PdfRef:
    __slots__ = ("num", "gen")

    def __init__(self, num: int, gen: int = 0) -> None:
        self.num = int(num)
        self.gen = int(gen)

    def __repr__(self) -> str:
        return f"{self.num} {self.gen} R"


class _PdfStream:
    __slots__ = ("attrs", "raw")

    def __init__(self, attrs: dict, raw: bytes) -> None:
        self.attrs = attrs
        self.raw = raw


_PDF_WS = b"\x00\t\n\x0c\r "
_PDF_DELIMS = b"()<>[]{}/%"


class _PdfParser:
    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    def skip(self) -> None:
        data = self.data
        length = len(data)
        while self.pos < length:
            byte = data[self.pos]
            if byte in _PDF_WS:
                self.pos += 1
            elif byte == 0x25:  # %
                end = data.find(b"\n", self.pos)
                self.pos = length if end < 0 else end + 1
            else:
                break

    def parse(self):
        self.skip()
        data = self.data
        length = len(data)
        if self.pos >= length:
            return None
        byte = data[self.pos]
        if byte == 0x2F:  # /
            return self._name()
        if byte == 0x28:  # (
            return self._literal()
        if byte == 0x5B:  # [
            self.pos += 1
            items = []
            while True:
                self.skip()
                if self.pos >= length:
                    break
                if data[self.pos] == 0x5D:
                    self.pos += 1
                    break
                before = self.pos
                value = self.parse()
                if self.pos == before:
                    self.pos += 1
                    continue
                items.append(value)
            return items
        if byte == 0x3C:  # <
            if data[self.pos:self.pos + 2] == b"<<":
                self.pos += 2
                result: dict[str, object] = {}
                while True:
                    self.skip()
                    if self.pos >= length:
                        break
                    if data[self.pos:self.pos + 2] == b">>":
                        self.pos += 2
                        break
                    if data[self.pos] != 0x2F:
                        self.pos += 1
                        continue
                    key = str(self._name())
                    value = self.parse()
                    result[key] = value
                return result
            return self._hex_string()
        if byte == 0x3E:  # >
            if data[self.pos:self.pos + 2] == b">>":
                self.pos += 2
                return _PdfKeyword(">>")
            self.pos += 1
            return _PdfKeyword(">")
        if data.startswith(b"true", self.pos):
            self.pos += 4
            return True
        if data.startswith(b"false", self.pos):
            self.pos += 5
            return False
        if data.startswith(b"null", self.pos):
            self.pos += 4
            return None
        if byte in b"+-.0123456789":
            value = self._number()
            if isinstance(value, int) and value >= 0 and self.pos < length:
                saved = self.pos
                self.skip()
                if self.pos < length and self.data[self.pos] in b"0123456789":
                    gen = self._number()
                    if isinstance(gen, int) and gen >= 0:
                        self.skip()
                        if self.pos < length and self.data[self.pos:self.pos + 1] == b"R":
                            after = self.pos + 1
                            if after >= length or data[after] in _PDF_WS + _PDF_DELIMS:
                                self.pos = after
                                return _PdfRef(value, gen)
                self.pos = saved
            return value
        # Keyword / operator
        start = self.pos
        while self.pos < length:
            current = data[self.pos]
            if current in _PDF_WS or current in _PDF_DELIMS:
                break
            self.pos += 1
        if self.pos == start:
            self.pos += 1
        token = data[start:self.pos].decode("latin-1")
        return _PdfKeyword(token)

    def _name(self) -> _PdfName:
        self.pos += 1
        data = self.data
        length = len(data)
        out = bytearray()
        while self.pos < length:
            byte = data[self.pos]
            if byte in _PDF_WS or byte in _PDF_DELIMS:
                break
            if byte == 0x23 and self.pos + 2 < length:
                try:
                    out.append(int(data[self.pos + 1:self.pos + 3], 16))
                    self.pos += 3
                    continue
                except ValueError:
                    pass
            out.append(byte)
            self.pos += 1
        return _PdfName(out.decode("latin-1"))

    def _literal(self) -> bytes:
        self.pos += 1
        data = self.data
        length = len(data)
        depth = 1
        out = bytearray()
        while self.pos < length and depth > 0:
            byte = data[self.pos]
            self.pos += 1
            if byte == 0x5C:  # backslash
                if self.pos >= length:
                    break
                nxt = data[self.pos]
                self.pos += 1
                mapping = {0x6E: 0x0A, 0x72: 0x0D, 0x74: 0x09, 0x62: 0x08, 0x66: 0x0C,
                           0x28: 0x28, 0x29: 0x29, 0x5C: 0x5C}
                if nxt in mapping:
                    out.append(mapping[nxt])
                elif nxt in b"01234567":
                    digits = [nxt]
                    for _ in range(2):
                        if self.pos < length and data[self.pos] in b"01234567":
                            digits.append(data[self.pos])
                            self.pos += 1
                        else:
                            break
                    out.append(int(bytes(digits), 8) & 0xFF)
                elif nxt in (0x0A, 0x0D):
                    if nxt == 0x0D and self.pos < length and data[self.pos] == 0x0A:
                        self.pos += 1
                else:
                    out.append(nxt)
                continue
            if byte == 0x28:
                depth += 1
                out.append(byte)
            elif byte == 0x29:
                depth -= 1
                if depth > 0:
                    out.append(byte)
            else:
                out.append(byte)
        return bytes(out)

    def _hex_string(self) -> bytes:
        self.pos += 1
        data = self.data
        length = len(data)
        digits = bytearray()
        while self.pos < length:
            byte = data[self.pos]
            self.pos += 1
            if byte == 0x3E:
                break
            if byte in _PDF_WS:
                continue
            if 48 <= byte <= 57 or 65 <= byte <= 70 or 97 <= byte <= 102:
                digits.append(byte)
        if len(digits) % 2:
            digits.append(0x30)
        try:
            return bytes.fromhex(digits.decode("ascii"))
        except ValueError:
            return b""

    def _number(self):
        data = self.data
        length = len(data)
        start = self.pos
        if self.pos < length and data[self.pos] in b"+-":
            self.pos += 1
        seen_dot = False
        while self.pos < length:
            byte = data[self.pos]
            if 48 <= byte <= 57:
                self.pos += 1
            elif byte == 0x2E and not seen_dot:
                seen_dot = True
                self.pos += 1
            else:
                break
        raw = data[start:self.pos].decode("latin-1")
        try:
            return float(raw) if seen_dot else int(raw)
        except ValueError:
            return 0


def _pdf_resolve(value, objects: dict, depth: int = 0):
    if isinstance(value, _PdfRef) and depth < 8:
        target = objects.get(value.num)
        if target is None:
            return None
        return _pdf_resolve(target, objects, depth + 1)
    return value


def _pdf_dict(value, objects: dict) -> dict:
    resolved = _pdf_resolve(value, objects)
    if isinstance(resolved, _PdfStream):
        return resolved.attrs
    return resolved if isinstance(resolved, dict) else {}


def _pdf_name(value) -> str:
    return str(value) if isinstance(value, _PdfName) else ""


def _pdf_ascii_hex(data: bytes) -> bytes:
    cleaned = bytes(byte for byte in data if byte not in _PDF_WS)
    if b">" in cleaned:
        cleaned = cleaned[:cleaned.index(b">")]
    if len(cleaned) % 2:
        cleaned += b"0"
    try:
        return bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return b""


def _pdf_ascii85(data: bytes) -> bytes:
    cleaned = bytes(byte for byte in data if byte not in _PDF_WS)
    if cleaned.startswith(b"<~"):
        cleaned = cleaned[2:]
    if cleaned.endswith(b"~>"):
        cleaned = cleaned[:-2]
    try:
        return base64.a85decode(cleaned)
    except ValueError:
        return b""


def _pdf_runlength(data: bytes) -> bytes:
    out = bytearray()
    index = 0
    while index < len(data):
        length = data[index]
        index += 1
        if length == 128:
            break
        if length < 128:
            out += data[index:index + length + 1]
            index += length + 1
        else:
            if index < len(data):
                out += bytes([data[index]]) * (257 - length)
                index += 1
    return bytes(out)


def _pdf_unpredict(data: bytes, parms: dict, objects: dict) -> bytes:
    predictor = _pdf_resolve(parms.get("Predictor"), objects)
    if not isinstance(predictor, int) or predictor < 10:
        return data
    columns = _pdf_resolve(parms.get("Columns"), objects) or 1
    colors = _pdf_resolve(parms.get("Colors"), objects) or 1
    bits = _pdf_resolve(parms.get("BitsPerComponent"), objects) or 8
    try:
        columns, colors, bits = int(columns), int(colors), int(bits)
    except (TypeError, ValueError):
        return data
    bpp = max(1, (colors * bits + 7) // 8)
    row_length = (columns * colors * bits + 7) // 8
    if row_length <= 0 or bpp <= 0:
        return data
    out = bytearray()
    previous = bytearray(row_length)
    index = 0
    while index + 1 <= len(data):
        filter_type = data[index]
        index += 1
        row = bytearray(data[index:index + row_length])
        if len(row) < row_length:
            break
        index += row_length
        if filter_type == 0:
            pass
        elif filter_type == 1:
            for i in range(bpp, row_length):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif filter_type == 2:
            for i in range(row_length):
                row[i] = (row[i] + previous[i]) & 0xFF
        elif filter_type == 3:
            for i in range(row_length):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(row_length):
                left = row[i - bpp] if i >= bpp else 0
                up = previous[i]
                up_left = previous[i - bpp] if i >= bpp else 0
                estimate = left + up - up_left
                pa = abs(estimate - left)
                pb = abs(estimate - up)
                pc = abs(estimate - up_left)
                predictor_value = left if pa <= pb and pa <= pc else up if pb <= pc else up_left
                row[i] = (row[i] + predictor_value) & 0xFF
        out += row
        previous = row
    return bytes(out)


def _pdf_decode_stream(stream: _PdfStream, objects: dict) -> bytes:
    data = stream.raw
    filters = _pdf_resolve(stream.attrs.get("Filter"), objects)
    parms = _pdf_resolve(stream.attrs.get("DecodeParms"), objects)
    if filters is None:
        return data
    filter_list = filters if isinstance(filters, list) else [filters]
    parm_list = parms if isinstance(parms, list) else [parms] * len(filter_list)
    for index, item in enumerate(filter_list):
        name = _pdf_name(_pdf_resolve(item, objects))
        parm = _pdf_resolve(parm_list[index], objects) if index < len(parm_list) else None
        if name in {"FlateDecode", "Fl"}:
            try:
                data = zlib.decompress(data)
            except zlib.error:
                try:
                    data = zlib.decompress(data, -zlib.MAX_WBITS)
                except zlib.error:
                    return b""
            if isinstance(parm, dict):
                data = _pdf_unpredict(data, parm, objects)
        elif name in {"ASCIIHexDecode", "AHx"}:
            data = _pdf_ascii_hex(data)
        elif name in {"ASCII85Decode", "A85"}:
            data = _pdf_ascii85(data)
        elif name in {"RunLengthDecode", "RL"}:
            data = _pdf_runlength(data)
        elif name in {"DCTDecode", "DCT"}:
            return data
        elif name in {"LZWDecode", "LZW"}:
            return b""
        else:
            return b""
    return data


_PDF_OBJ = re.compile(rb"(?<![0-9])(\d+)\s+(\d+)\s+obj\b")


def _pdf_top_level_objects(data: bytes) -> dict[int, object]:
    objects: dict[int, object] = {}
    position = 0
    length = len(data)
    while position < length and len(objects) < MAX_PDF_OBJECTS:
        match = _PDF_OBJ.search(data, position)
        if not match:
            break
        num = int(match.group(1))
        parser = _PdfParser(data, match.end())
        try:
            value = parser.parse()
        except (IndexError, ValueError):
            position = match.end()
            continue
        parser.skip()
        if isinstance(value, dict) and data.startswith(b"stream", parser.pos):
            stream_start = parser.pos + 6
            if data[stream_start:stream_start + 2] == b"\r\n":
                stream_start += 2
            elif data[stream_start:stream_start + 1] in {b"\n", b"\r"}:
                stream_start += 1
            length_value = value.get("Length")
            raw = None
            end_after = stream_start
            if isinstance(length_value, int) and 0 <= length_value <= length - stream_start:
                raw = data[stream_start:stream_start + length_value]
                end_after = stream_start + length_value
                end_marker = data.find(b"endstream", end_after)
                if end_marker >= 0 and end_marker - end_after < 64:
                    end_after = end_marker + 9
            if raw is None:
                end_marker = data.find(b"endstream", stream_start)
                if end_marker < 0:
                    raw = data[stream_start:]
                    end_after = length
                else:
                    raw = data[stream_start:end_marker]
                    if raw.endswith(b"\r\n"):
                        raw = raw[:-2]
                    elif raw.endswith((b"\n", b"\r")):
                        raw = raw[:-1]
                    end_after = end_marker + 9
            value = _PdfStream(value, raw)
            position = end_after
        else:
            endobj = data.find(b"endobj", parser.pos)
            position = endobj + 6 if endobj >= 0 else parser.pos + 1
        if num not in objects:
            objects[num] = value
    return objects


def _pdf_expand_objects(objects: dict[int, object]) -> None:
    for obj in list(objects.values()):
        if not isinstance(obj, _PdfStream):
            continue
        if _pdf_name(obj.attrs.get("Type")) != "ObjStm":
            continue
        decoded = _pdf_decode_stream(obj, objects)
        if not decoded:
            continue
        count = obj.attrs.get("N")
        first = obj.attrs.get("First")
        if not isinstance(count, int) or not isinstance(first, int) or first < 0:
            continue
        header = decoded[:first]
        numbers = [int(item) for item in re.findall(rb"\d+", header)]
        pairs = list(zip(numbers[0::2], numbers[1::2]))[:max(0, count)]
        for index, (number, offset) in enumerate(pairs):
            if number in objects:
                continue
            start = first + offset
            if start < 0 or start >= len(decoded):
                continue
            parser = _PdfParser(decoded, start)
            try:
                value = parser.parse()
            except (IndexError, ValueError):
                continue
            objects[number] = value


class _PdfDocument:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.objects = _pdf_top_level_objects(data)
        _pdf_expand_objects(self.objects)
        self.root_num = 0
        self.info_num = 0
        for num, obj in self.objects.items():
            if isinstance(obj, _PdfStream):
                if _pdf_name(obj.attrs.get("Type")) == "Catalog":
                    self.root_num = num
                    break
            elif isinstance(obj, dict) and _pdf_name(obj.get("Type")) == "Catalog":
                self.root_num = num
                break
        for match in re.finditer(rb"trailer\s*<<", data):
            parser = _PdfParser(data, match.end() + 2)
            try:
                trailer = parser.parse()
            except (IndexError, ValueError):
                continue
            if isinstance(trailer, dict):
                root_ref = trailer.get("Root")
                info_ref = trailer.get("Info")
                if isinstance(root_ref, _PdfRef) and root_ref.num in self.objects and not self.root_num:
                    self.root_num = root_ref.num
                if isinstance(info_ref, _PdfRef) and info_ref.num in self.objects:
                    self.info_num = info_ref.num
        if not self.root_num:
            for num, obj in self.objects.items():
                attrs = obj.attrs if isinstance(obj, _PdfStream) else obj
                if not isinstance(attrs, dict):
                    continue
                if _pdf_name(attrs.get("Type")) == "XRef":
                    root_ref = attrs.get("Root")
                    if isinstance(root_ref, _PdfRef) and root_ref.num in self.objects:
                        self.root_num = root_ref.num
                    break
        if not self.info_num:
            for num, obj in self.objects.items():
                if isinstance(obj, dict) and any(key in obj for key in ("Producer", "Title", "Creator")):
                    self.info_num = num
                    break
        self.pages: list[dict] = []
        if self.root_num:
            catalog = _pdf_dict(self.objects.get(self.root_num), self.objects)
            self._collect_pages(catalog.get("Pages"), {}, set())

    def _collect_pages(self, node_ref, inherited: dict, seen: set[int]) -> None:
        if len(self.pages) >= MAX_PDF_PAGES:
            return
        if isinstance(node_ref, _PdfRef):
            if node_ref.num in seen:
                return
            seen.add(node_ref.num)
        node = _pdf_resolve(node_ref, self.objects)
        if not isinstance(node, dict):
            return
        kind = _pdf_name(node.get("Type"))
        attrs = dict(inherited)
        for key in ("Resources", "MediaBox", "CropBox"):
            if key in node:
                attrs[key] = node[key]
        if kind == "Pages" or ("Kids" in node and kind != "Page"):
            kids = _pdf_resolve(node.get("Kids"), self.objects)
            if isinstance(kids, list):
                for kid in kids:
                    if len(self.pages) >= MAX_PDF_PAGES:
                        break
                    self._collect_pages(kid, attrs, seen)
            return
        if kind == "Page" or "Contents" in node:
            self.pages.append({
                "num": node_ref.num if isinstance(node_ref, _PdfRef) else 0,
                "attrs": dict(node),
                "resources": _pdf_dict(attrs.get("Resources"), self.objects),
                "width": _pdf_box_size(attrs.get("MediaBox"))[0],
                "height": _pdf_box_size(attrs.get("MediaBox"))[1],
            })
            seen.discard(node_ref.num if isinstance(node_ref, _PdfRef) else -1)


def _pdf_box_size(value) -> tuple[float, float]:
    if isinstance(value, list) and len(value) >= 4:
        try:
            values = [float(_pdf_resolve(item, {})) for item in value[:4]]
            return abs(values[2] - values[0]), abs(values[3] - values[1])
        except (TypeError, ValueError):
            pass
    return 612.0, 792.0


_GLYPH_NAMES = {
    "space": " ", "exclam": "!", "quotedbl": '"', "numbersign": "#", "dollar": "$",
    "percent": "%", "ampersand": "&", "quotesingle": "'", "quoteright": "'",
    "parenleft": "(", "parenright": ")", "asterisk": "*", "plus": "+", "comma": ",",
    "hyphen": "-", "minus": "-", "period": ".", "slash": "/", "colon": ":",
    "semicolon": ";", "less": "<", "equal": "=", "greater": ">", "question": "?",
    "at": "@", "bracketleft": "[", "backslash": "\\", "bracketright": "]",
    "asciicircum": "^", "underscore": "_", "grave": "`", "braceleft": "{", "bar": "|",
    "braceright": "}", "asciitilde": "~", "bullet": "•", "endash": "–", "emdash": "—",
    "quoteleft": "‘", "quotedblleft": "“", "quotedblright": "”", "ellipsis": "…",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "fi": "fi", "fl": "fl",
}


class _PdfFont:
    def __init__(self, value, objects: dict) -> None:
        resolved = _pdf_resolve(value, objects)
        attrs = resolved.attrs if isinstance(resolved, _PdfStream) else resolved
        if not isinstance(attrs, dict):
            attrs = {}
        self.subtype = _pdf_name(attrs.get("Subtype"))
        self.to_unicode: dict[bytes, str] = {}
        self.code_lengths: set[int] = set()
        self.differences: dict[int, str] = {}
        to_unicode = _pdf_resolve(attrs.get("ToUnicode"), objects)
        if isinstance(to_unicode, _PdfStream):
            self._load_cmap(_pdf_decode_stream(to_unicode, objects))
        encoding = _pdf_resolve(attrs.get("Encoding"), objects)
        if isinstance(encoding, dict):
            differences = _pdf_resolve(encoding.get("Differences"), objects)
            if isinstance(differences, list):
                code = 0
                for item in differences:
                    if isinstance(item, int):
                        code = item
                    elif isinstance(item, _PdfName):
                        self.differences[code] = _glyph_char(str(item))
                        code += 1

    def _load_cmap(self, payload: bytes) -> None:
        if not payload:
            return
        for block in re.finditer(rb"beginbfchar(.*?)endbfchar", payload, re.S):
            for source, target in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block.group(1)):
                self._map_hex(source, target)
        for block in re.finditer(rb"beginbfrange(.*?)endbfrange", payload, re.S):
            body = block.group(1)
            for match in re.finditer(
                    rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[(.*?)\])",
                    body, re.S):
                try:
                    low = int(match.group(1), 16)
                    high = int(match.group(2), 16)
                except ValueError:
                    continue
                if high - low > 512:
                    continue
                source_length = max(1, len(match.group(1)))
                if match.group(3):
                    try:
                        base = int(match.group(3), 16)
                    except ValueError:
                        continue
                    for offset in range(high - low + 1):
                        key = (low + offset).to_bytes(source_length, "big")
                        self.to_unicode[key] = _decode_utf16_hex(f"{base + offset:04x}")
                        self.code_lengths.add(source_length)
                elif match.group(4):
                    items = re.findall(rb"<([0-9A-Fa-f]+)>", match.group(4))
                    for offset, item in enumerate(items[:high - low + 1]):
                        key = (low + offset).to_bytes(source_length, "big")
                        self.to_unicode[key] = _decode_utf16_hex(item.decode("ascii"))
                        self.code_lengths.add(source_length)

    def _map_hex(self, source: bytes, target: bytes) -> None:
        try:
            key = bytes.fromhex(source.decode("ascii"))
            value = _decode_utf16_hex(target.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            return
        if key:
            self.to_unicode[key] = value
            self.code_lengths.add(len(key))

    def decode(self, payload: bytes) -> str:
        if not payload:
            return ""
        if not self.to_unicode and not self.differences:
            if self.subtype == "Type0":
                return payload.decode("utf-16-be", errors="ignore")
            return payload.decode("cp1252", errors="replace")
        out: list[str] = []
        index = 0
        lengths = sorted(self.code_lengths, reverse=True)
        while index < len(payload):
            matched = False
            if self.to_unicode:
                for size in lengths:
                    if index + size <= len(payload):
                        key = payload[index:index + size]
                        if key in self.to_unicode:
                            out.append(self.to_unicode[key])
                            index += size
                            matched = True
                            break
            if matched:
                continue
            byte = payload[index]
            index += 1
            if byte in self.differences:
                out.append(self.differences[byte])
            elif self.subtype == "Type0" and index < len(payload):
                # Identity-H fallback: skip the paired byte as one glyph.
                out.append("")
                index += 1
            else:
                out.append(bytes([byte]).decode("cp1252", errors="ignore"))
        return "".join(out)


def _glyph_char(name: str) -> str:
    if name in _GLYPH_NAMES:
        return _GLYPH_NAMES[name]
    if len(name) == 1:
        return name
    if name.startswith("uni") and len(name) >= 7:
        try:
            return chr(int(name[3:7], 16))
        except ValueError:
            pass
    if name.startswith("u") and 5 <= len(name) <= 6:
        try:
            return chr(int(name[1:], 16))
        except ValueError:
            pass
    return ""


def _decode_utf16_hex(value: str) -> str:
    if not value:
        return ""
    if len(value) % 4:
        value = value.rjust(((len(value) + 3) // 4) * 4, "0")
    # A single 4-digit value is one UTF-16 code unit, not two ASCII bytes.
    chunks = [value[index:index + 4] for index in range(0, len(value), 4)]
    raw = b"".join(int(chunk, 16).to_bytes(2, "big") for chunk in chunks)
    try:
        return raw.decode("utf-16-be")
    except UnicodeDecodeError:
        return value


def _pdf_fonts(resources: dict, objects: dict) -> dict[str, _PdfFont]:
    fonts: dict[str, _PdfFont] = {}
    raw = _pdf_resolve(resources.get("Font"), objects)
    if isinstance(raw, dict):
        for name, ref in raw.items():
            fonts[str(name)] = _PdfFont(ref, objects)
    return fonts


def _mat_translate(matrix: list[float], tx: float, ty: float) -> list[float]:
    a, b, c, d, e, f = matrix
    return [a, b, c, d, e + tx * a + ty * c, f + tx * b + ty * d]


def _pdf_text_items(content: bytes, fonts: dict[str, _PdfFont]) -> list[dict]:
    parser = _PdfParser(content, 0)
    items: list[dict] = []
    stack: list = []
    state = {
        "font": None, "size": 12.0, "tm": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "lm": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], "leading": 0.0,
    }
    saved: list[dict] = []
    operations = 0

    def show(payload: bytes) -> None:
        font = state["font"]
        size = float(state["size"]) or 12.0
        text = font.decode(payload) if font else payload.decode("cp1252", errors="replace")
        if not text:
            return
        matrix = state["tm"]
        x, y = matrix[4], matrix[5]
        scale = abs(matrix[0] * matrix[3] - matrix[1] * matrix[2]) ** 0.5
        effective = abs(size) * (scale if scale > 1e-6 else 1.0)
        width = sum(0.28 if char == " " else 0.55 for char in text) * effective
        items.append({"text": text, "x": x, "y": y, "size": max(4.0, effective),
                      "width": width})
        advance = width / (scale if scale > 1e-6 else 1.0)
        matrix[4] += advance * matrix[0]
        matrix[5] += advance * matrix[1]

    while parser.pos < len(content) and operations < 500_000:
        parser.skip()
        if parser.pos >= len(content):
            break
        before = parser.pos
        value = parser.parse()
        if parser.pos == before:
            parser.pos += 1
            continue
        if not isinstance(value, _PdfKeyword):
            stack.append(value)
            continue
        operator = str(value)
        operations += 1
        if operator == "BI":
            id_pos = content.find(b"ID", parser.pos)
            if id_pos < 0:
                break
            end = re.search(rb"\sEI(?=[\s]|$)", content[id_pos + 2:])
            parser.pos = (id_pos + 2 + end.end()) if end else len(content)
            stack.clear()
            continue
        if operator == "q":
            saved.append(copy.deepcopy(state))
        elif operator == "Q":
            if saved:
                state = saved.pop()
        elif operator == "BT":
            state["tm"] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            state["lm"] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        elif operator == "Tf" and len(stack) >= 2:
            font_name = str(_pdf_name(stack[-2]))
            try:
                size = float(stack[-1])
            except (TypeError, ValueError):
                size = 12.0
            state["font"] = fonts.get(font_name)
            state["size"] = size
        elif operator == "Tm" and len(stack) >= 6:
            try:
                values = [float(item) for item in stack[-6:]]
            except (TypeError, ValueError):
                values = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            state["tm"] = values
            state["lm"] = list(values)
        elif operator in {"Td", "TD"} and len(stack) >= 2:
            try:
                tx, ty = float(stack[-2]), float(stack[-1])
            except (TypeError, ValueError):
                tx = ty = 0.0
            state["lm"] = _mat_translate(state["lm"], tx, ty)
            state["tm"] = list(state["lm"])
            if operator == "TD":
                state["leading"] = -ty
        elif operator == "TL" and stack:
            try:
                state["leading"] = float(stack[-1])
            except (TypeError, ValueError):
                pass
        elif operator == "T*":
            state["lm"] = _mat_translate(state["lm"], 0.0, -float(state["leading"]))
            state["tm"] = list(state["lm"])
        elif operator == "Tj" and stack and isinstance(stack[-1], bytes):
            show(stack[-1])
        elif operator == "'" and stack and isinstance(stack[-1], bytes):
            state["lm"] = _mat_translate(state["lm"], 0.0, -float(state["leading"]))
            state["tm"] = list(state["lm"])
            show(stack[-1])
        elif operator == '"' and len(stack) >= 3 and isinstance(stack[-1], bytes):
            state["lm"] = _mat_translate(state["lm"], 0.0, -float(state["leading"]))
            state["tm"] = list(state["lm"])
            show(stack[-1])
        elif operator == "TJ" and stack and isinstance(stack[-1], list):
            for part in stack[-1]:
                if isinstance(part, bytes):
                    show(part)
                elif isinstance(part, (int, float)):
                    adjustment = -float(part) / 1000.0 * float(state["size"] or 12.0)
                    if adjustment > max(1.0, float(state["size"] or 12.0) * 0.25):
                        if items and not items[-1]["text"].endswith(" "):
                            items[-1]["text"] += " "
                            items[-1]["width"] += adjustment
                    state["tm"][4] += adjustment * state["tm"][0]
                    state["tm"][5] += adjustment * state["tm"][1]
        stack.clear()
    return items


def _pdf_page_blocks(items: list[dict], page_no: int, builder: _Builder) -> None:
    if not items:
        return
    items = sorted(items, key=lambda item: (-item["y"], item["x"]))
    lines: list[dict] = []
    for item in items:
        tolerance = max(2.0, min(12.0, item["size"] * 0.45))
        if lines and abs(lines[-1]["y"] - item["y"]) <= max(tolerance, lines[-1]["size"] * 0.45):
            lines[-1]["items"].append(item)
        else:
            lines.append({"y": item["y"], "size": item["size"], "items": [item]})
    prepared = []
    for line in lines:
        line_items = sorted(line["items"], key=lambda item: item["x"])
        text = ""
        end_x = None
        for item in line_items:
            if text and end_x is not None and not text.endswith(" "):
                gap = item["x"] - end_x
                if gap > max(1.5, item["size"] * 0.18) and not item["text"].startswith(" "):
                    text += " "
            text += item["text"]
            end_x = item["x"] + item["width"]
        if text.strip():
            prepared.append({
                "text": text.strip(), "y": line["y"], "size": line["size"],
                "x0": min(item["x"] for item in line_items),
                "x1": max(item["x"] + item["width"] for item in line_items),
            })
    paragraph: list[dict] = []

    def flush() -> None:
        if not paragraph:
            return
        text = "\n".join(line["text"] for line in paragraph)
        x0 = min(line["x0"] for line in paragraph)
        x1 = max(line["x1"] for line in paragraph)
        y_low = min(line["y"] for line in paragraph)
        y_high = max(line["y"] for line in paragraph)
        size = max(line["size"] for line in paragraph)
        block = builder.add(
            "paragraph", text=text, page=page_no,
            bbox=[round(x0, 2), round(y_low - size * 0.25, 2),
                  round(x1, 2), round(y_high + size * 1.1, 2)],
            font_size=round(size, 2),
        )
        if block is None:
            return
        paragraph.clear()

    for line in prepared:
        if not paragraph:
            paragraph.append(line)
            continue
        previous = paragraph[-1]
        gap = previous["y"] - line["y"]
        ratio = max(previous["size"], line["size"]) / max(1.0, min(previous["size"], line["size"]))
        if gap <= max(previous["size"], line["size"]) * 2.3 and ratio <= 1.6:
            paragraph.append(line)
        else:
            flush()
            paragraph.append(line)
    flush()


def _pdf_page_images(page: dict, objects: dict, builder: _Builder, page_no: int) -> None:
    resources = page.get("resources") or {}
    xobjects = _pdf_resolve(resources.get("XObject"), objects)
    if not isinstance(xobjects, dict):
        return
    loaded = 0
    for name, ref in xobjects.items():
        if loaded >= 3:
            break
        stream = _pdf_resolve(ref, objects)
        if not isinstance(stream, _PdfStream):
            continue
        if _pdf_name(stream.attrs.get("Subtype")) != "Image":
            continue
        filters = _pdf_resolve(stream.attrs.get("Filter"), objects)
        names = [_pdf_name(_pdf_resolve(item, objects)) for item in (filters if isinstance(filters, list) else [filters])]
        if "DCTDecode" not in names and "DCT" not in names:
            continue
        raw = stream.raw
        if len(raw) > MAX_IMAGE_BYTES or not raw.startswith(b"\xff\xd8"):
            continue
        data_url = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
        if builder.image(data_url, len(raw), alt=f"Page {page_no} image ({name})", page=page_no):
            loaded += 1


def _pdf_info(pdf: _PdfDocument) -> dict:
    info = {}
    if pdf.info_num:
        attrs = _pdf_dict(pdf.objects.get(pdf.info_num), pdf.objects)
        for key in ("Title", "Author", "Subject", "Creator", "Producer"):
            value = _pdf_resolve(attrs.get(key), pdf.objects)
            if isinstance(value, bytes) and value:
                if value.startswith(b"\xfe\xff"):
                    text = value[2:].decode("utf-16-be", errors="ignore")
                elif value.startswith(b"\xff\xfe"):
                    text = value[2:].decode("utf-16-le", errors="ignore")
                else:
                    text = value.decode("cp1252", errors="replace")
                if text.strip():
                    info[key.lower()] = text.strip()[:300]
    return info


def _pdf_inside_rect(item: dict, rect: list[float]) -> bool:
    try:
        x0, y0, x1, y1 = (float(value) for value in rect[:4])
    except (TypeError, ValueError):
        return False
    x = float(item.get("x") or 0.0)
    y = float(item.get("y") or 0.0)
    return x0 <= x <= x1 and y0 <= y <= y1


def _parse_pdf(data: bytes, name: str) -> dict:
    if not data.startswith(b"%PDF-"):
        raise DocumentError("The file does not start with a PDF header")
    pdf = _PdfDocument(data)
    if not pdf.pages:
        raise DocumentError("No readable pages were found in this PDF")
    builder = _Builder()
    metadata = _pdf_info(pdf)
    for number, page in enumerate(pdf.pages, start=1):
        raw_contents = page["attrs"].get("Contents")
        resolved_contents = _pdf_resolve(raw_contents, pdf.objects)
        streams: list[_PdfStream] = []
        if isinstance(resolved_contents, _PdfStream):
            streams.append(resolved_contents)
        elif isinstance(resolved_contents, list):
            for ref in resolved_contents[:200]:
                stream = _pdf_resolve(ref, pdf.objects)
                if isinstance(stream, _PdfStream):
                    streams.append(stream)
        elif isinstance(raw_contents, list):
            for ref in raw_contents[:200]:
                stream = _pdf_resolve(ref, pdf.objects)
                if isinstance(stream, _PdfStream):
                    streams.append(stream)
        fonts = _pdf_fonts(page.get("resources") or {}, pdf.objects)
        items: list[dict] = []
        for stream in streams:
            decoded = _pdf_decode_stream(stream, pdf.objects)
            if not decoded:
                continue
            marker = stream.attrs.get("MarianaEdit")
            if isinstance(marker, list) and len(marker) == 4:
                items = [item for item in items if not _pdf_inside_rect(item, marker)]
            items.extend(_pdf_text_items(decoded, fonts))
        before = len(builder.blocks)
        _pdf_page_blocks(items, number, builder)
        if len(builder.blocks) == before:
            _pdf_page_images(page, pdf.objects, builder, number)
    metadata.update({"pages": len(pdf.pages), "outline": []})
    return _finish(name, "pdf", "pdf", builder, editable=True,
                   title=metadata.get("title") or name, metadata=metadata,
                   pages=len(pdf.pages), page_sizes=[
                       {"number": index + 1, "width": round(page["width"], 1),
                        "height": round(page["height"], 1)}
                       for index, page in enumerate(pdf.pages)
                   ])


def _pdf_escape_literal(payload: bytes) -> bytes:
    out = bytearray(b"(")
    for byte in payload:
        if byte in (0x5C, 0x28, 0x29):
            out += b"\\" + bytes([byte])
        elif byte < 0x20 or byte > 0x7E:
            out += f"\\{byte:03o}".encode("ascii")
        else:
            out.append(byte)
    out += b")"
    return out


def _pdf_wrap_lines(text: str, width: float, size: float) -> list[str]:
    limit = max(8, int(width / max(1.0, size * 0.5)))
    lines: list[str] = []
    for raw in text.split("\n"):
        if not raw:
            lines.append("")
            continue
        words = raw.split(" ")
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if len(candidate) <= limit:
                current = candidate
                continue
            if current:
                lines.append(current)
            while len(word) > limit:
                lines.append(word[:limit])
                word = word[limit:]
            current = word
        lines.append(current)
    return lines or [""]


def _pdf_overlay_content(block: dict, new_text: str, font_name: str) -> tuple[bytes, list[float]]:
    bbox = block.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise DocumentError("This PDF area has no text position to edit; choose another block")
    x0, y0, x1, y1 = (float(value) for value in bbox)
    size = float(block.get("font_size") or 11.0)
    size = max(7.0, min(16.0, size))
    width = max(40.0, x1 - x0)
    lines = _pdf_wrap_lines(new_text, width, size)
    line_height = size * 1.25
    needed_height = max(y1 - y0, len(lines) * line_height + 4)
    box_bottom = max(2.0, y1 - needed_height)
    commands = [
        b"q",
        b"1 1 1 rg",
        f"{x0 - 1.0:.2f} {box_bottom:.2f} {width + 2.0:.2f} {needed_height:.2f} re f".encode(),
        b"Q",
        b"BT",
        f"/{font_name} {size:.2f} Tf".encode(),
        b"0 0 0 rg",
    ]
    y = y1 - size
    for line in lines:
        encoded = line.encode("cp1252", errors="replace")
        commands.append(f"1 0 0 1 {x0 + 1.0:.2f} {y:.2f} Tm".encode())
        commands.append(_pdf_escape_literal(encoded) + b" Tj")
        y -= line_height
    commands.append(b"ET")
    rect = [round(x0 - 2.0, 2), round(box_bottom - 1.0, 2),
            round(x0 + width + 3.0, 2), round(y1 + 1.0, 2)]
    return b"\n".join(commands), rect


def _pdf_serialize_name(name: str) -> bytes:
    out = bytearray(b"/")
    for byte in str(name).encode("utf-8", errors="replace"):
        if byte < 0x21 or byte > 0x7E or byte in b"#()<>[]{}/%":
            out += f"#{byte:02X}".encode()
        else:
            out.append(byte)
    return bytes(out)


def _pdf_serialize_value(value) -> bytes:
    if value is None:
        return b"null"
    if value is True:
        return b"true"
    if value is False:
        return b"false"
    if isinstance(value, _PdfName):
        return _pdf_serialize_name(value)
    if isinstance(value, _PdfKeyword):
        return str(value).encode("latin-1", "replace")
    if isinstance(value, _PdfRef):
        return f"{value.num} {value.gen} R".encode()
    if isinstance(value, int):
        return str(value).encode()
    if isinstance(value, float):
        return f"{value:.10g}".encode()
    if isinstance(value, bytes):
        return b"<" + value.hex().encode() + b">"
    if isinstance(value, str):
        return _pdf_serialize_name(value)
    if isinstance(value, list):
        return b"[" + b" ".join(_pdf_serialize_value(item) for item in value) + b"]"
    if isinstance(value, dict):
        parts = [b"<<"]
        for key, item in value.items():
            if key in {"Length", "Filter"}:
                pass
            parts.append(_pdf_serialize_name(str(key)))
            parts.append(_pdf_serialize_value(item))
        parts.append(b">>")
        return b" ".join(parts)
    if isinstance(value, _PdfStream):
        attrs = dict(value.attrs)
        attrs["Length"] = len(value.raw)
        header = _pdf_serialize_value(attrs)
        return header + b"\nstream\n" + value.raw + b"\nendstream"
    return b"null"


def _pdf_write_document(objects: dict[int, object], root_num: int, info_num: int) -> bytes:
    output = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    writable: dict[int, object] = {}
    for num, obj in objects.items():
        if isinstance(obj, _PdfStream):
            kind = obj.attrs.get("Type")
            if isinstance(kind, _PdfName) and str(kind) in {"ObjStm", "XRef"}:
                continue
        writable[num] = obj
    offsets: dict[int, int] = {}
    for num in sorted(writable):
        offsets[num] = len(output)
        output += f"{num} 0 obj\n".encode()
        output += _pdf_serialize_value(writable[num])
        output += b"\nendobj\n"
    xref = len(output)
    size = (max(writable) if writable else 0) + 1
    output += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    for num in range(1, size):
        if num in offsets:
            output += f"{offsets[num]:010d} 00000 n \n".encode()
        else:
            output += b"0000000000 65535 f \n"
    trailer = f"<< /Size {size} /Root {root_num} 0 R"
    if info_num and info_num in writable:
        trailer += f" /Info {info_num} 0 R"
    trailer += " >>"
    output += f"trailer\n{trailer}\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(output)


def _edit_pdf(data: bytes, block_id: str, new_text: str) -> bytes:
    pdf = _PdfDocument(data)
    if not pdf.pages:
        raise DocumentError("This PDF has no editable pages")
    model = _parse_pdf(data, "document.pdf")
    block = next((item for item in model["blocks"] if item["id"] == block_id), None)
    if block is None:
        raise DocumentError("That marked area no longer exists in the PDF")
    if block.get("type") != "paragraph" or not block.get("page"):
        raise DocumentError("Only text paragraphs in the PDF can be edited")
    page_index = int(block["page"]) - 1
    if page_index < 0 or page_index >= len(pdf.pages):
        raise DocumentError("The marked PDF page no longer exists")
    page = pdf.pages[page_index]
    if not page.get("num"):
        raise DocumentError("This PDF page is stored inline and cannot be edited safely")
    page_num = page["num"]
    page_attrs = copy.deepcopy(page["attrs"])
    resource_attrs = copy.deepcopy(page.get("resources") or {})
    font_name = "FMarianaEdit"
    next_num = max(pdf.objects.keys() or [0]) + 1
    font_num = next_num
    appearance_num = next_num + 1
    font_dict = {
        "Type": _PdfName("Font"),
        "Subtype": _PdfName("Type1"),
        "BaseFont": _PdfName("Helvetica"),
        "Encoding": _PdfName("WinAnsiEncoding"),
    }
    fonts = _pdf_resolve(resource_attrs.get("Font"), pdf.objects)
    font_map = dict(fonts) if isinstance(fonts, dict) else {}
    font_map[font_name] = _PdfRef(font_num)
    resource_attrs["Font"] = font_map
    appearance, rect = _pdf_overlay_content(block, new_text, font_name)
    page_attrs["Resources"] = resource_attrs
    contents = page_attrs.get("Contents")
    new_contents: list = []
    if isinstance(contents, _PdfRef):
        new_contents.append(contents)
    elif isinstance(contents, list):
        new_contents.extend(item for item in contents if isinstance(item, _PdfRef))
        if len(new_contents) != len(contents):
            raise DocumentError("This PDF page uses inline content streams that cannot be edited safely")
    elif contents is not None:
        raise DocumentError("This PDF page has an unsupported content layout")
    new_contents.append(_PdfRef(appearance_num))
    page_attrs["Contents"] = new_contents
    pdf.objects[page_num] = page_attrs
    pdf.objects[font_num] = font_dict
    pdf.objects[appearance_num] = _PdfStream({"MarianaEdit": rect}, appearance)
    return _pdf_write_document(pdf.objects, pdf.root_num, pdf.info_num)


# ---------------------------------------------------------------------------
# Plain-text rendering for prompts and selection extraction


def document_plain_text(model: dict, limit: int = 60_000) -> str:
    """A bounded plain-text rendering of a document model for prompts."""
    if not isinstance(model, dict):
        return ""
    pieces: list[str] = []
    for block in model.get("blocks") or []:
        kind = block.get("type")
        text = block.get("text") or ""
        if kind == "heading":
            prefix = "#" * max(1, min(6, int(block.get("level") or 1)))
            pieces.append(f"{prefix} {text}")
        elif kind == "list_item":
            indent = "  " * (max(1, int(block.get("level") or 1)) - 1)
            marker = "1." if block.get("ordered") else "-"
            pieces.append(f"{indent}{marker} {text}")
        elif kind == "quote":
            pieces.append("\n".join(f"> {line}" for line in text.split("\n")))
        elif kind == "code":
            pieces.append(f"```\n{text}\n```")
        elif kind == "table":
            rows = block.get("rows") or []
            table = "\n".join("\t".join(str(cell) for cell in row) for row in rows)
            if table:
                pieces.append(table)
        elif kind == "sheet":
            rows = block.get("rows") or []
            table = "\n".join("\t".join(str(cell) for cell in row) for row in rows)
            pieces.append(f"Sheet: {block.get('name', '')}\n{table}")
        elif kind == "note":
            pieces.append(f"Notes: {text}")
        elif kind == "image":
            pieces.append(f"[Image: {block.get('alt') or 'embedded image'}]")
        elif text:
            pieces.append(text)
        if sum(len(piece) for piece in pieces) > limit * 2:
            break
    return "\n\n".join(pieces)[:limit]


# ---------------------------------------------------------------------------
# Public entry points


def parse_document(data: bytes, name: str = "document", mime: str = "") -> dict:
    """Parse a supported document into the bounded block model.

    Parsing failures never raise to the preview path: they return a readable
    message model marked read-only so the caller can still offer download/hex.
    """
    if not isinstance(data, (bytes, bytearray)):
        data = bytes(data or b"")
    data = bytes(data)
    if len(data) > MAX_DOCUMENT_BYTES:
        return _message_model(
            name, document_format(name, mime, data[:512]),
            f"This document is {len(data) // 1_000_000} MB; previews load up to "
            f"{MAX_DOCUMENT_BYTES // 1_000_000} MB")
    fmt = document_format(name, mime, data)
    parsers = {
        "docx": _parse_docx, "xlsx": _parse_xlsx, "pptx": _parse_pptx,
        "odt": _parse_odt, "ods": _parse_ods, "odp": _parse_odp,
        "rtf": _parse_rtf, "epub": _parse_epub, "pdf": _parse_pdf,
    }
    if fmt == "legacy":
        return _message_model(
            name, "legacy",
            "Legacy binary Office files (.doc/.xls/.ppt) cannot be previewed; "
            "save the file as DOCX, XLSX, PPTX, ODT, ODS or PDF and open it again.")
    parser = parsers.get(fmt)
    if parser is None:
        return _message_model(name, fmt or "file",
                              "This file type has no document preview. Use Code or Hex.")
    try:
        return parser(data, name)
    except DocumentError as error:
        return _message_model(name, fmt, str(error))
    except Exception as error:  # noqa: BLE001 - a malformed file must not fail preview
        return _message_model(name, fmt, f"This {fmt.upper()} file could not be read: {error}")


def _normalise_cells(block: dict, selection: dict) -> dict:
    rows = block.get("rows")
    if not isinstance(rows, list) or not rows:
        raise DocumentError("The marked table has no cells")
    raw_range = selection.get("range") if isinstance(selection.get("range"), dict) else {}
    try:
        row_start = max(0, int(raw_range.get("row_start", raw_range.get("row", 0))))
        col_start = max(0, int(raw_range.get("col_start", raw_range.get("col", 0))))
        row_end = max(row_start, int(raw_range.get("row_end", row_start)))
        col_end = max(col_start, int(raw_range.get("col_end", col_start)))
    except (TypeError, ValueError):
        raise DocumentError("The cell range is invalid") from None
    row_end = min(row_end, MAX_SHEET_ROWS - 1)
    col_end = min(col_end, MAX_SHEET_COLUMNS - 1)
    return {"row_start": row_start, "row_end": row_end,
            "col_start": col_start, "col_end": col_end}


def _parse_cell_reply(reply: str, cells: dict) -> list[list[str]]:
    width = cells["col_end"] - cells["col_start"] + 1
    height = cells["row_end"] - cells["row_start"] + 1
    text = _text(reply).strip("\n")
    rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
    rows = [row[:width] for row in rows[:height]]
    while len(rows) < height:
        rows.append([""] * width)
    for row in rows:
        while len(row) < width:
            row.append("")
    return rows


def describe_selection(model: dict, selection: dict) -> dict:
    """Validate a browser selection against a parsed document model.

    Returns the owning block plus the exact selected text (or table cell grid)
    so the prompt builder and the format editors agree on what is marked.
    """
    if not isinstance(selection, dict):
        raise DocumentError("A marked area is required before editing")
    block_id = _text(selection.get("block_id") or "").strip()
    if not block_id:
        block_ids = selection.get("block_ids")
        if isinstance(block_ids, list) and block_ids:
            block_id = _text(block_ids[0]).strip()
    block = next((item for item in model.get("blocks") or [] if item.get("id") == block_id), None)
    if block is None:
        raise DocumentError("That marked area no longer exists in the document")
    kind = _text(selection.get("kind") or selection.get("type")).strip().lower()
    if not kind:
        kind = "cells" if isinstance(selection.get("range"), dict) else (
            "text" if selection.get("text") else "block")
    if kind not in {"text", "block", "cells"}:
        raise DocumentError("Choose a paragraph, a text range or a cell range to edit")
    if kind == "cells":
        if block.get("type") not in {"table", "sheet"}:
            raise DocumentError("Mark cells in a table or spreadsheet to edit them")
        cells = _normalise_cells(block, selection)
        rows = block.get("rows") or []
        selected_rows = []
        for row_index in range(cells["row_start"], cells["row_end"] + 1):
            row = rows[row_index] if row_index < len(rows) else []
            selected_rows.append([
                _text(row[col] if col < len(row) else "")
                for col in range(cells["col_start"], cells["col_end"] + 1)
            ])
        return {"kind": "cells", "block": block, "block_id": block_id,
                "cells": cells, "text": "\n".join("\t".join(row) for row in selected_rows),
                "start": 0, "end": len(selected_rows)}
    editable_types = {"paragraph", "heading", "list_item", "quote", "code", "note"}
    if block.get("type") not in editable_types:
        raise DocumentError("Mark a paragraph or a cell range to edit this area")
    current = _text(block.get("text") or "")
    start = selection.get("start")
    end = selection.get("end")
    snippet = selection.get("text") if kind == "text" else None
    if (isinstance(snippet, str) and snippet and isinstance(start, int) and isinstance(end, int)
            and 0 <= start < end <= len(current) and current[start:end] == snippet):
        return {"kind": "text", "block": block, "block_id": block_id,
                "text": snippet, "start": start, "end": end}
    if isinstance(snippet, str) and snippet and snippet in current:
        offset = current.find(snippet)
        return {"kind": "text", "block": block, "block_id": block_id,
                "text": snippet, "start": offset, "end": offset + len(snippet)}
    return {"kind": kind if kind == "text" else "block", "block": block,
            "block_id": block_id, "text": current, "start": 0, "end": len(current)}


def apply_document_edit(data: bytes, name: str, selection: dict, reply: str, *,
                        mime: str = "") -> tuple[bytes, dict]:
    """Apply an assistant's replacement to a marked document area.

    ``selection`` is the bounded selection shape produced by the browser:
    ``kind`` is ``text``, ``block`` or ``cells``; text selections carry an
    optional ``text`` snippet (with ``start``/``end`` offsets), and cell
    selections carry a ``range``.  Returns the new bytes and parsed model.
    """
    reply = _text(reply)
    if not reply.strip():
        raise DocumentError("The assistant returned no replacement text")
    fmt = document_format(name, mime, data)
    model = parse_document(data, name, mime)
    if model.get("error") or not model.get("editable"):
        raise DocumentError(model.get("error") or "This document is read-only")
    target = describe_selection(model, selection)
    block_id = target["block_id"]
    block = target["block"]
    if target["kind"] == "cells":
        cells = dict(target["cells"])
        rows = _parse_cell_reply(reply, cells)
        cells["rows"] = rows
        if fmt == "docx":
            new_data = _edit_docx(data, block_id, None, cells)
        elif fmt == "xlsx":
            new_data = _edit_xlsx(data, block_id, cells)
        elif fmt in {"odt", "ods", "odp"}:
            new_data = _edit_odf(data, fmt, block_id, None, cells)
        elif fmt == "pptx":
            new_data = _edit_pptx(data, block_id, None, cells)
        else:
            raise DocumentError(f"Cell editing is not available for {fmt.upper()} files")
    else:
        current = _text(block.get("text") or "")
        new_text = reply
        if target["kind"] == "text":
            start, end = int(target["start"]), int(target["end"])
            new_text = current[:start] + reply + current[end:]
        if fmt == "docx":
            new_data = _edit_docx(data, block_id, new_text)
        elif fmt == "pptx":
            new_data = _edit_pptx(data, block_id, new_text)
        elif fmt in {"odt", "ods", "odp"}:
            new_data = _edit_odf(data, fmt, block_id, new_text)
        elif fmt == "rtf":
            new_data = _edit_rtf(data, block_id, new_text)
        elif fmt == "pdf":
            new_data = _edit_pdf(data, block_id, new_text)
        else:
            raise DocumentError(f"Text editing is not available for {fmt.upper()} files")
    updated = parse_document(new_data, name, mime)
    if updated.get("error"):
        raise DocumentError(updated["error"])
    return new_data, updated


def edit_summary(before: dict, after: dict) -> str:
    """A short human-readable summary of changed blocks for the UI."""
    old = {block.get("id"): block for block in (before.get("blocks") or [])}
    changed = 0
    for block in after.get("blocks") or []:
        previous = old.get(block.get("id"))
        if previous is None or previous.get("text") != block.get("text") \
                or previous.get("rows") != block.get("rows"):
            changed += 1
    if not changed:
        return "No visible text changed"
    return f"{changed} block{'s' if changed != 1 else ''} updated"
