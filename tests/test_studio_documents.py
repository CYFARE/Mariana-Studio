"""Common document parsing, normalised blocks and round-trip edits."""

from __future__ import annotations

import io
import zipfile

import pytest

from mariana.studio import documents
from tests.helpers import minimal_epub


def _archive(entries: dict[str, bytes | str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload.encode("utf-8") if isinstance(payload, str) else payload)
    return buffer.getvalue()


def _docx_bytes() -> bytes:
    document = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Report Title</w:t></w:r></w:p>
    <w:p><w:r><w:t xml:space="preserve">Hello </w:t></w:r>
      <w:r><w:rPr><w:b/></w:rPr><w:t>bold</w:t></w:r>
      <w:r><w:t xml:space="preserve"> world</w:t></w:r></w:p>
    <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>
      <w:r><w:t>Item one</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:trPr><w:tblHeader/></w:trPr>
        <w:tc><w:p><w:r><w:t>A1</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>B1</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>A2</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>B2</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    styles = """<?xml version="1.0" encoding="UTF-8"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>
</w:styles>"""
    return _archive({
        "[Content_Types].xml": "<Types/>",
        "_rels/.rels": "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'/>",
        "word/document.xml": document,
        "word/styles.xml": styles,
    })


def _xlsx_bytes() -> bytes:
    workbook = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Budget" sheetId="1" r:id="rId1"/></sheets>
</workbook>"""
    rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
    Target="worksheets/sheet1.xml"/>
</Relationships>"""
    shared = """<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="2" uniqueCount="2">
  <si><t>Item</t></si><si><t>Cost</t></si></sst>"""
    sheet = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
    <row r="2"><c r="A2"><v>42</v></c></row>
  </sheetData>
</worksheet>"""
    return _archive({
        "xl/workbook.xml": workbook,
        "xl/_rels/workbook.xml.rels": rels,
        "xl/sharedStrings.xml": shared,
        "xl/worksheets/sheet1.xml": sheet,
    })


def _pptx_bytes() -> bytes:
    presentation = """<?xml version="1.0" encoding="UTF-8"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>
</p:presentation>"""
    rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide"
    Target="slides/slide1.xml"/>
</Relationships>"""
    slide = """<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:sp><p:nvSpPr><p:cNvPr id="1" name="Title"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>
      <p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>Quarterly deck</a:t></a:r></a:p></p:txBody></p:sp>
    <p:sp><p:nvSpPr><p:cNvPr id="2" name="Body"/><p:cNvSpPr/><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>
      <p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>First bullet</a:t></a:r></a:p></p:txBody></p:sp>
  </p:spTree></p:cSld>
</p:sld>"""
    return _archive({
        "ppt/presentation.xml": presentation,
        "ppt/_rels/presentation.xml.rels": rels,
        "ppt/slides/slide1.xml": slide,
    })


ODF_NS = (
    'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
    'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
    'xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" '
    'xmlns:xlink="http://www.w3.org/1999/xlink" '
    'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" '
    'xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"'
)


def _odt_bytes() -> bytes:
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document-content {ODF_NS}>
  <office:body><office:text>
    <text:h text:outline-level="1">Doc title</text:h>
    <text:p>First paragraph with <text:span text:style-name="Strong">bold</text:span> word.</text:p>
    <text:list><text:list-item><text:p>Point one</text:p></text:list-item></text:list>
    <table:table table:name="T1">
      <table:table-row>
        <table:table-cell><text:p>c1</text:p></table:table-cell>
        <table:table-cell><text:p>c2</text:p></table:table-cell>
      </table:table-row>
    </table:table>
  </office:text></office:body>
</office:document-content>"""
    return _archive({"mimetype": "application/vnd.oasis.opendocument.text", "content.xml": content})


def _ods_bytes() -> bytes:
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document-content {ODF_NS}>
  <office:body><office:spreadsheet>
    <table:table table:name="Ledger">
      <table:table-row>
        <table:table-cell office:value-type="string"><text:p>Name</text:p></table:table-cell>
        <table:table-cell office:value-type="float" office:value="10"><text:p>10</text:p></table:table-cell>
      </table:table-row>
    </table:table>
  </office:spreadsheet></office:body>
</office:document-content>"""
    return _archive({"mimetype": "application/vnd.oasis.opendocument.spreadsheet",
                     "content.xml": content})


def _odp_bytes() -> bytes:
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document-content {ODF_NS}>
  <office:body><office:presentation>
    <draw:page draw:name="Slide1">
      <draw:frame presentation:class="title"><draw:text-box><text:p>Deck title</text:p></draw:text-box></draw:frame>
      <draw:frame><draw:text-box><text:p>Slide body</text:p></draw:text-box></draw:frame>
    </draw:page>
  </office:presentation></office:body>
</office:document-content>"""
    return _archive({"mimetype": "application/vnd.oasis.opendocument.presentation",
                     "content.xml": content})



def _simple_pdf(text: str = "Hello PDF") -> bytes:
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"),
        4: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        5: b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    }
    output = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for number in sorted(objects):
        offsets[number] = len(output)
        output += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref = len(output)
    output += b"xref\n0 6\n0000000000 65535 f \n"
    for number in range(1, 6):
        output += f"{offsets[number]:010d} 00000 n \n".encode()
    output += f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(output)


def test_rtf_and_epub_parse_into_blocks():
    rtf = (b"{\\rtf1\\ansi\\deff0{\\fonttbl{\\f0 Helvetica;}}"
           b"{\\b Bold title}\\par\nPlain {\\i italic} text.}")
    model = documents.parse_document(rtf, "notes.rtf")
    assert model["format"] == "rtf" and model["editable"] is True
    assert [block["type"] for block in model["blocks"]] == ["paragraph", "paragraph"]
    assert model["blocks"][0]["text"] == "Bold title"
    assert model["blocks"][0]["runs"][0]["bold"] is True
    assert model["blocks"][1]["text"] == "Plain italic text."

    epub = documents.parse_document(minimal_epub(), "book.epub")
    assert epub["format"] == "epub" and epub["editable"] is False
    assert epub["title"] == "Small Book"
    texts = [block.get("text") for block in epub["blocks"]]
    assert "Chapter One" in texts and "The opening paragraph." in texts and "First point" in texts
    assert epub["blocks"][0]["type"] == "heading"


def test_document_format_detects_extension_mime_and_magic():
    assert documents.document_format("report.PDF") == "pdf"
    assert documents.document_format("", "application/vnd.oasis.opendocument.text") == "odt"
    assert documents.document_format("upload.bin", data=b"%PDF-1.7\n") == "pdf"
    assert documents.document_format("upload.bin", data=_docx_bytes()) == "docx"
    assert documents.document_format("legacy.doc") == "legacy"
    assert documents.is_document("slides.pptx") is True
    assert documents.is_document("main.py") is False
    legacy = documents.parse_document(b"\xd0\xcf\x11\xe0", "old.doc")
    assert legacy["editable"] is False and "DOCX" in legacy["blocks"][0]["text"]


def test_docx_blocks_and_round_trip_edits():
    data = _docx_bytes()
    model = documents.parse_document(data, "report.docx")
    assert model["format"] == "docx" and model["editable"] is True
    assert [block["type"] for block in model["blocks"]] == [
        "heading", "paragraph", "list_item", "table"]
    heading, paragraph, item, table = model["blocks"]
    assert heading["level"] == 1 and heading["text"] == "Report Title"
    assert paragraph["text"] == "Hello bold world"
    assert any(run.get("bold") for run in paragraph["runs"])
    assert item["level"] == 1
    assert table["rows"] == [["A1", "B1"], ["A2", "B2"]]
    assert table["header_row"] is True
    assert model["outline"] == [{"id": heading["id"], "text": "Report Title", "level": 1}]

    edited, updated = documents.apply_document_edit(
        data, "report.docx", {"kind": "block", "block_id": paragraph["id"]},
        "Hello brave new world")
    assert updated["blocks"][1]["text"] == "Hello brave new world"
    assert updated["blocks"][0]["text"] == "Report Title"
    # The edited file remains a readable ZIP document.
    assert documents.document_format("report.docx", data=edited) == "docx"

    edited_cells, updated_cells = documents.apply_document_edit(
        edited, "report.docx",
        {"kind": "cells", "block_id": table["id"],
         "range": {"row_start": 1, "row_end": 1, "col_start": 0, "col_end": 1}},
        "X\tY")
    assert updated_cells["blocks"][-1]["rows"] == [["A1", "B1"], ["X", "Y"]]

    # A partial text selection replaces only the marked snippet.
    model = documents.parse_document(edited, "report.docx")
    snippet_edit, updated_snippet = documents.apply_document_edit(
        edited, "report.docx",
        {"kind": "text", "block_id": "b1", "text": "brave", "start": 6, "end": 11},
        "bold")
    assert updated_snippet["blocks"][1]["text"] == "Hello bold new world"
    assert model["blocks"][1]["text"] == "Hello brave new world"


def test_xlsx_sheets_and_cell_edits():
    data = _xlsx_bytes()
    model = documents.parse_document(data, "budget.xlsx")
    assert model["kind"] == "spreadsheet" and model["editable"] is True
    sheet = model["blocks"][0]
    assert sheet["type"] == "sheet" and sheet["name"] == "Budget"
    assert sheet["rows"] == [["Item", "Cost"], ["42"]]

    edited, updated = documents.apply_document_edit(
        data, "budget.xlsx",
        {"kind": "cells", "block_id": sheet["id"],
         "range": {"row_start": 0, "row_end": 0, "col_start": 0, "col_end": 1}},
        "Product\tPrice")
    assert updated["blocks"][0]["rows"][0] == ["Product", "Price"]
    assert updated["blocks"][0]["rows"][1] == ["42"]

    edited, updated = documents.apply_document_edit(
        edited, "budget.xlsx",
        {"kind": "cells", "block_id": sheet["id"],
         "range": {"row_start": 1, "row_end": 1, "col_start": 0, "col_end": 0}},
        "99")
    assert updated["blocks"][0]["rows"][1][0] == "99"


def test_pptx_slides_and_text_edit():
    data = _pptx_bytes()
    model = documents.parse_document(data, "deck.pptx")
    assert model["kind"] == "presentation" and model["slide_count"] == 1
    assert model["blocks"][0]["type"] == "heading" and model["blocks"][0]["slide"] == 1
    assert model["blocks"][0]["text"] == "Quarterly deck"
    assert model["blocks"][1]["text"] == "First bullet"
    edited, updated = documents.apply_document_edit(
        data, "deck.pptx", {"kind": "block", "block_id": model["blocks"][1]["id"]},
        "Revised bullet\nSecond line")
    assert updated["blocks"][1]["text"] == "Revised bullet\nSecond line"
    assert updated["blocks"][0]["text"] == "Quarterly deck"


def test_opendocument_text_spreadsheet_and_presentation_round_trip():
    odt = documents.parse_document(_odt_bytes(), "notes.odt")
    assert [block["type"] for block in odt["blocks"]] == [
        "heading", "paragraph", "list_item", "table"]
    assert odt["blocks"][1]["text"] == "First paragraph with bold word."
    assert odt["blocks"][3]["rows"] == [["c1", "c2"]]
    edited, updated = documents.apply_document_edit(
        _odt_bytes(), "notes.odt", {"kind": "block", "block_id": odt["blocks"][1]["id"]},
        "Rewritten paragraph")
    assert updated["blocks"][1]["text"] == "Rewritten paragraph"
    edited_cells, updated_cells = documents.apply_document_edit(
        edited, "notes.odt", {"kind": "cells", "block_id": odt["blocks"][3]["id"],
                              "range": {"row_start": 0, "row_end": 0, "col_start": 0, "col_end": 1}},
        "n1\tn2")
    assert updated_cells["blocks"][3]["rows"] == [["n1", "n2"]]

    ods = documents.parse_document(_ods_bytes(), "ledger.ods")
    assert ods["blocks"][0]["rows"] == [["Name", "10"]]
    edited, updated = documents.apply_document_edit(
        _ods_bytes(), "ledger.ods",
        {"kind": "cells", "block_id": ods["blocks"][0]["id"],
         "range": {"row_start": 1, "row_end": 1, "col_start": 0, "col_end": 1}},
        "Total\t20")
    assert updated["blocks"][0]["rows"] == [["Name", "10"], ["Total", "20"]]

    odp = documents.parse_document(_odp_bytes(), "slides.odp")
    assert odp["blocks"][0]["type"] == "heading" and odp["blocks"][0]["text"] == "Deck title"
    assert odp["blocks"][1]["text"] == "Slide body"
    edited, updated = documents.apply_document_edit(
        _odp_bytes(), "slides.odp", {"kind": "block", "block_id": odp["blocks"][1]["id"]},
        "Updated slide body")
    assert updated["blocks"][1]["text"] == "Updated slide body"


def test_rtf_edit_rewrites_paragraphs():
    rtf = b"{\\rtf1\\ansi First paragraph.\\par Second paragraph.}"
    model = documents.parse_document(rtf, "letter.rtf")
    assert [block["text"] for block in model["blocks"]] == ["First paragraph.", "Second paragraph."]
    edited, updated = documents.apply_document_edit(
        rtf, "letter.rtf", {"kind": "block", "block_id": model["blocks"][0]["id"]},
        "Updated first paragraph")
    assert updated["blocks"][0]["text"] == "Updated first paragraph"
    assert updated["blocks"][1]["text"] == "Second paragraph."


def test_pdf_extracts_text_and_edits_with_an_overlay():
    data = _simple_pdf("Hello PDF")
    model = documents.parse_document(data, "sample.pdf")
    assert model["format"] == "pdf" and model["pages"] == 1 and model["editable"] is True
    paragraph = model["blocks"][0]
    assert paragraph["type"] == "paragraph" and paragraph["page"] == 1
    assert "Hello PDF" in paragraph["text"]
    assert paragraph["bbox"][2] > paragraph["bbox"][0]

    edited, updated = documents.apply_document_edit(
        data, "sample.pdf", {"kind": "block", "block_id": paragraph["id"]},
        "Updated PDF text")
    assert edited.startswith(b"%PDF-")
    texts = " ".join(" ".join(block.get("text", "").split()) for block in updated["blocks"])
    assert "Updated PDF text" in texts
    assert "Hello PDF" not in texts
    # The rewritten PDF is readable again after a round trip.
    reparsed = documents.parse_document(edited, "sample.pdf")
    assert "Updated PDF text" in " ".join(
        " ".join(block.get("text", "").split()) for block in reparsed["blocks"])


def test_pdf_page_images_are_exposed_when_a_page_has_no_text():
    jpeg = b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9"
    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
            b"/Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R >>"),
        4: (b"<< /Type /XObject /Subtype /Image /Width 6 /Height 6 /ColorSpace /DeviceRGB "
            b"/BitsPerComponent 8 /Filter /DCTDecode /Length " + str(len(jpeg)).encode()
            + b" >>\nstream\n" + jpeg + b"\nendstream"),
        5: b"<< /Length 0 >>\nstream\n\nendstream",
    }
    output = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for number in sorted(objects):
        offsets[number] = len(output)
        output += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref = len(output)
    output += b"xref\n0 6\n0000000000 65535 f \n"
    for number in range(1, 6):
        output += f"{offsets[number]:010d} 00000 n \n".encode()
    output += f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    model = documents.parse_document(bytes(output), "scan.pdf")
    assert model["blocks"][0]["type"] == "image"
    assert model["blocks"][0]["src"].startswith("data:image/jpeg;base64,")


def test_data_url_helpers_and_limits():
    payload = b"%PDF-1.4\nsample"
    url = documents.encode_data_url(payload, "application/pdf")
    decoded, mime = documents.decode_data_url(url, limit=100)
    assert decoded == payload and mime == "application/pdf"
    with pytest.raises(documents.DocumentError, match="limit"):
        documents.decode_data_url(url, limit=4)
    with pytest.raises(documents.DocumentError):
        documents.decode_data_url("not-a-data-url")


def test_document_plain_text_keeps_structure():
    model = documents.parse_document(_docx_bytes(), "report.docx")
    text = documents.document_plain_text(model)
    assert "# Report Title" in text
    assert "- Item one" in text
    assert "A1\tB1" in text


def test_corrupt_and_unsupported_documents_return_readable_models():
    broken = documents.parse_document(b"PK\x03\x04broken", "broken.docx")
    assert broken["editable"] is False and broken["blocks"][0]["text"]
    plain = documents.parse_document(b"hello", "main.py")
    assert plain["editable"] is False and "Code" in plain["blocks"][0]["text"]
    with pytest.raises(documents.DocumentError):
        documents.apply_document_edit(
            b"hello", "main.py", {"kind": "block", "block_id": "b0"}, "new")


def test_apply_rejects_unknown_blocks_and_empty_replies():
    data = _docx_bytes()
    with pytest.raises(documents.DocumentError, match="no replacement"):
        documents.apply_document_edit(data, "report.docx",
                                      {"kind": "block", "block_id": "b0"}, "   ")
    with pytest.raises(documents.DocumentError, match="no longer exists"):
        documents.apply_document_edit(data, "report.docx",
                                      {"kind": "block", "block_id": "b99"}, "changed")
    base = documents.parse_document(_simple_pdf(), "sample.pdf")
    with pytest.raises(documents.DocumentError, match="table or spreadsheet"):
        documents.apply_document_edit(
            _simple_pdf(), "sample.pdf",
            {"kind": "cells", "block_id": base["blocks"][0]["id"],
             "range": {"row_start": 0, "row_end": 0, "col_start": 0, "col_end": 0}},
            "x")
