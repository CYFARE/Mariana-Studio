"""Repository, file-type and environment intelligence for coding agents."""

from __future__ import annotations

import json
import sqlite3
import struct
import sys
import types
import zipfile
import zlib
from pathlib import Path

from mariana.agents import coding
from mariana.agents.coding import (
    _toolchains,
    analyze_image,
    associated_tests,
    available_verification_commands,
    classify_file,
    clean_relative_path,
    closest_blocks,
    file_sha256,
    image_dimensions,
    inspect_file,
    outline_file,
    project_briefing,
    scan_project,
    verification_commands,
)


def png_bytes(width: int = 2, height: int = 2) -> bytes:
    """A valid RGB PNG without third-party libraries."""
    rows = b"".join(
        b"\x00" + b"\xff\x00\x00" * width for _ in range(height)
    )
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "packages" / "web").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nrequires-python = ">=3.11"\n'
        'dependencies = ["pytest>=8", "ruff"]\n'
        '[project.scripts]\ndemo = "demo.cli:main"\n'
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
        encoding="utf-8",
    )
    (root / "src" / "demo.py").write_text(
        "def main():\n    return 1\n", encoding="utf-8")
    (root / "src" / "util.js").write_text(
        "export const add = (a, b) => a + b;\n", encoding="utf-8")
    (root / "tests" / "test_demo.py").write_text(
        "def test_main():\n    assert True\n", encoding="utf-8")
    (root / "packages" / "web" / "package.json").write_text(
        json.dumps({"name": "web", "scripts": {"test": "vitest run"}}),
        encoding="utf-8",
    )
    venv = root / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("version = 3.12.1\n", encoding="utf-8")
    python = venv / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    return root


def test_classify_file_recognises_text_images_documents_and_databases(tmp_path):
    root = project(tmp_path)
    assert classify_file(root / "src" / "demo.py")["kind"] == "source"
    assert classify_file(root / "src" / "demo.py")["language"] == "Python"
    assert classify_file(root / "pyproject.toml")["kind"] == "config"

    image = root / "shot.png"
    image.write_bytes(png_bytes())
    info = classify_file(image)
    assert info["kind"] == "image" and info["mime"] == "image/png"
    assert info["binary"] is True

    archive = root / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("word/document.xml", "<doc/>")
    assert classify_file(archive)["kind"] == "archive"

    database = root / "data.db"
    connection = sqlite3.connect(database)
    connection.execute("create table item (id integer)")
    connection.commit()
    connection.close()
    assert classify_file(database)["kind"] == "database"

    binary = root / "blob.bin"
    binary.write_bytes(b"\x00\x01\x02")
    assert classify_file(binary)["kind"] == "binary"


def test_inspect_file_reports_structured_text_and_binary_metadata(tmp_path):
    root = project(tmp_path)
    (root / "data.json").write_text('{"name": "demo", "items": [1, 2]}', encoding="utf-8")
    (root / "rows.csv").write_text("name,age\nalice,30\nbob,40\n", encoding="utf-8")
    archive = root / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("word/document.xml", "<doc/>")
    database = root / "data.db"
    connection = sqlite3.connect(database)
    connection.execute("create table item (id integer, name text)")
    connection.commit()
    connection.close()

    data = inspect_file(root / "data.json")
    assert data["kind"] == "config"
    assert data["structured"]["format"] == "json"
    assert data["structured"]["keys"] == ["name", "items"]
    assert data["line_count"] == 1 and data["encoding"] == "utf-8"

    rows = inspect_file(root / "rows.csv")
    assert rows["kind"] == "data"
    assert rows["structured"]["columns"] == ["name", "age"]

    bundle = inspect_file(archive)
    assert bundle["format"] == "docx" and bundle["office"] == "docx"
    assert bundle["entries"][0]["path"] == "word/document.xml"

    sqlite = inspect_file(database)
    assert sqlite["format"] == "sqlite"
    assert sqlite["tables"][0]["name"] == "item"
    assert sqlite["tables"][0]["columns"] == ["id", "name"]


def test_inspect_file_reports_image_dimensions_and_optional_analysis(tmp_path):
    path = tmp_path / "shot.png"
    path.write_bytes(png_bytes(3, 2))
    data = inspect_file(path)
    assert data["kind"] == "image"
    assert data["format"] == "PNG" and data["width"] == 3 and data["height"] == 2
    assert data["mime"] == "image/png"
    assert "analysis" in data
    analysis = analyze_image(path, ocr=False)
    assert analysis["width"] == 3 and analysis["height"] == 2


def test_inspect_file_handles_an_empty_csv_without_an_index_error(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    result = inspect_file(path)
    assert result["kind"] == "data"
    assert result["structured"]["columns"] == []
    assert result["structured"]["rows_sampled"] == 0


def test_svg_is_text_source_not_a_raster_image(tmp_path):
    path = tmp_path / "icon.svg"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg"><title>Icon</title></svg>',
                    encoding="utf-8")
    info = classify_file(path)
    assert info["kind"] == "source" and info["language"] == "SVG"
    assert info["binary"] is False
    result = inspect_file(path)
    assert result["kind"] == "source" and "<svg" in result["preview"]
    assert result["structured"]["root"] == "svg"


def test_heic_and_m4a_suffixes_override_the_ftyp_magic(tmp_path):
    heic = tmp_path / "photo.heic"
    heic.write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic")
    info = classify_file(heic)
    assert info["kind"] == "image" and info["mime"].startswith("image/")

    m4a = tmp_path / "clip.m4a"
    m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00mp42isom")
    audio = classify_file(m4a)
    assert audio["kind"] == "audio" and audio["mime"].startswith("audio/")


def test_inspect_text_reads_only_a_bounded_prefix(tmp_path, monkeypatch):
    path = tmp_path / "notes.txt"
    path.write_text("hello\nworld\n", encoding="utf-8")

    def fail(*_args, **_kwargs):
        raise AssertionError("inspect_file must not read the whole file")

    monkeypatch.setattr(Path, "read_bytes", fail)
    result = inspect_file(path)
    assert result["kind"] == "text" and result["preview"].startswith("hello")


def test_a_large_image_keeps_header_dimensions_without_pixel_analysis(tmp_path, monkeypatch):
    path = tmp_path / "shot.png"
    path.write_bytes(png_bytes(3, 2))
    monkeypatch.setattr("mariana.agents.coding.MAX_IMAGE_ANALYSIS_BYTES", 8)
    result = analyze_image(path)
    assert result["width"] == 3 and result["height"] == 2
    assert result["analysis"]["pixel_statistics"] is False
    assert "limited" in result["analysis"]["reason"]
    assert inspect_file(path)["width"] == 3


def jpeg_header_with_fill_bytes(width: int = 3, height: int = 2) -> bytes:
    """A JPEG head whose frame header is preceded by a legal fill byte pair."""
    app0 = (bytes.fromhex("ffe0") + (16).to_bytes(2, "big")
            + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    frame = (bytes.fromhex("ffc0") + (17).to_bytes(2, "big")
             + b"\x08" + struct.pack(">HH", height, width)
             + b"\x03\x01\x11\x00\x02\x11\x01\x03\x11\x01")
    return bytes.fromhex("ffd8") + app0 + bytes.fromhex("ffff") + frame


def test_jpeg_dimensions_skip_fill_bytes_before_the_frame_header():
    result = image_dimensions(jpeg_header_with_fill_bytes(3, 2), "image/jpeg")
    assert result == {"format": "JPEG", "width": 3, "height": 2}


def test_analyze_image_uses_the_decoder_size_for_an_unsupported_header(
        tmp_path, monkeypatch):
    class FakeImage:
        width, height = 37, 19
        size = (37, 19)
        mode, format = "RGB", "TIFF"
        info: dict = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def convert(self, mode):
            return self

        def thumbnail(self, size):
            pass

        def getexif(self):
            return {}

        def getcolors(self, maxcolors):
            return [(37 * 19, (255, 0, 0))]

    class FakeStat:
        mean = [120.0]
        stddev = [3.0]

    fake_image = types.ModuleType("PIL.Image")
    fake_image.open = lambda handle: FakeImage()
    fake_stat = types.ModuleType("PIL.ImageStat")
    fake_stat.Stat = lambda image: FakeStat()
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_image
    fake_pil.ImageStat = fake_stat
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image)
    monkeypatch.setitem(sys.modules, "PIL.ImageStat", fake_stat)

    path = tmp_path / "scan.tiff"
    path.write_bytes(b"II*\x00" + b"\x00" * 64)
    result = analyze_image(path)
    assert result["width"] == 37 and result["height"] == 19
    assert result["analysis"]["pixel_statistics"] is True


def test_inspect_file_accepts_a_relative_sqlite_path(tmp_path, monkeypatch):
    database = tmp_path / "data.db"
    connection = sqlite3.connect(database)
    connection.execute("create table item (id integer)")
    connection.commit()
    connection.close()
    monkeypatch.chdir(tmp_path)
    result = inspect_file("data.db")
    assert result["format"] == "sqlite" and result["tables"][0]["name"] == "item"


def test_scan_project_skips_runtime_dirs_without_reading_file_contents(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "src" / "models").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print(1)\n", encoding="utf-8")
    (root / "src" / "models" / "model.py").write_text("value = 1\n", encoding="utf-8")
    for name, filename in (("agent-workspace", "runs/run.json"),
                           ("trained-model", "weights.bin"),
                           ("models", "downloaded.bin"),
                           ("datasets", "rows.csv"),
                           ("exports", "model.gguf"),
                           ("backups", "old.txt")):
        folder = root / name / Path(filename).parent
        folder.mkdir(parents=True, exist_ok=True)
        (root / name / filename).write_text("runtime data\n", encoding="utf-8")

    def fail(*_args, **_kwargs):
        raise AssertionError("a project survey must classify names, not open every file")

    monkeypatch.setattr(coding, "classify_file", fail)
    scan = scan_project(root)
    assert scan["file_count"] == 2
    assert sorted(scan["files"]) == ["src/app.py", "src/models/model.py"]
    assert scan["languages"] == [{"name": "Python", "files": 2, "bytes": 19}]
    assert scan["kinds"] == {"source": 2}


def test_scan_project_finds_languages_manifests_venv_and_commands(tmp_path):
    root = project(tmp_path)
    scan = scan_project(root)
    languages = {item["name"]: item["files"] for item in scan["languages"]}
    assert languages["Python"] >= 2 and languages["JavaScript"] >= 1
    assert scan["test_files"] >= 1
    assert any(item["path"] == "pyproject.toml" and item["name"] == "demo"
               for item in scan["manifests"])
    assert scan["venvs"][0]["path"] == ".venv/"
    assert scan["venvs"][0]["version"] == "3.12.1"
    assert scan["commands"]["test"][0]["command"].startswith(".venv/bin/python -m pytest")
    assert any("demo.cli:main" in item for item in scan["entry_points"])
    assert scan["packages"][0]["path"] == "packages/web/"
    assert "Languages:" in project_briefing(scan)


def test_a_nested_venv_command_is_relative_to_the_project_root(tmp_path):
    root = tmp_path / "project"
    package = root / "pkg" / "app"
    venv = package / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("version = 3.12\n", encoding="utf-8")
    python = venv / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    (package / "pyproject.toml").write_text('[project]\nname = "app"\n', encoding="utf-8")

    scan = scan_project(root)
    assert scan["venvs"][0]["path"] == "pkg/app/.venv/"
    assert scan["venvs"][0]["python"] == "pkg/app/.venv/bin/python"
    command = scan["commands"]["test"][0]["command"]
    assert command.startswith("./pkg/app/.venv/bin/python")
    assert available_verification_commands(scan, root)[0]["command"] == command


def test_a_malformed_pyproject_dependency_field_does_not_break_the_scan(tmp_path):
    for index, value in enumerate(("{a = 1}", "5")):
        root = tmp_path / f"case-{index}"
        root.mkdir()
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "bad"\ndependencies = {value}\n', encoding="utf-8")
        scan = scan_project(root)
        assert scan["manifests"][0]["dependencies"] == []


def test_a_lowercase_makefile_is_a_manifest(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "makefile").write_text("test:\n\tpython3 -m pytest\n", encoding="utf-8")
    scan = scan_project(root)
    assert [item["path"] for item in scan["manifests"]] == ["makefile"]
    assert scan["commands"]["test"][0]["command"] == "make test"


def test_manifest_names_are_matched_case_insensitively(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "PYPROJECT.TOML").write_text(
        '[project]\nname = "demo"\ndependencies = ["pytest"]\n', encoding="utf-8")
    scan = scan_project(root)
    assert scan["commands"]["test"][0]["command"].endswith("pytest -q")


def test_manifest_parsing_reads_a_bounded_prefix(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")

    def fail(*_args, **_kwargs):
        raise AssertionError("manifest parsing must not call read_text()")

    monkeypatch.setattr(Path, "read_text", fail)
    scan = scan_project(root)
    assert scan["manifests"][0]["name"] == "demo"


def test_a_venv_folder_with_a_space_produces_a_quoted_command(tmp_path):
    root = tmp_path / "project"
    venv = root / "my env"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("version = 3.12\n", encoding="utf-8")
    python = venv / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    (root / "app.py").write_text("print('hi')\n", encoding="utf-8")

    scan = scan_project(root)
    command = scan["commands"]["test"][0]["command"]
    assert command.startswith("'./my env/bin/python'")
    assert available_verification_commands(scan, root)[0]["command"] == command


def test_scan_project_caps_directory_traversal(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "a" / "one.py").write_text("x = 1\n", encoding="utf-8")
    (root / "b" / "two.py").write_text("y = 2\n", encoding="utf-8")
    monkeypatch.setattr("mariana.agents.coding.MAX_SCAN_DIRS", 2)
    scan = scan_project(root)
    assert scan["truncated"] is True
    assert "a/one.py" in scan["files"]
    assert "b/two.py" not in scan["files"]


def test_install_prefers_the_base_requirements_file(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (root / "requirements-dev.txt").write_text("ruff\n", encoding="utf-8")
    scan = scan_project(root)
    install = scan["commands"]["install"][0]["command"]
    assert install.endswith("-r requirements.txt")


def test_venv_lint_checks_run_through_the_project_interpreter(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["ruff"]\n', encoding="utf-8")
    venv = root / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("version = 3.12\n", encoding="utf-8")
    python = venv / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    scan = scan_project(root)
    lint = scan["commands"]["lint"][0]["command"]
    assert lint == ".venv/bin/python -m ruff check ."


def test_a_node_project_does_not_receive_python_checks(tmp_path):
    root = tmp_path / "web"
    root.mkdir()
    (root / "package.json").write_text(json.dumps({
        "name": "web", "scripts": {"test": "vitest run", "build": "vite build"},
    }), encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "app.test.js").write_text("test('x', () => {});\n", encoding="utf-8")
    scan = scan_project(root)
    test_commands = [item["command"] for item in scan["commands"]["test"]]
    assert test_commands and all("npm" in item or "yarn" in item or "pnpm" in item
                                 for item in test_commands)


def test_outline_file_finds_python_symbols_and_imports(tmp_path):
    path = tmp_path / "module.py"
    path.write_text(
        "import os\nfrom pathlib import Path\n\n"
        "class Service:\n    def run(self, value: int) -> int:\n"
        "        \"\"\"Do the work.\"\"\"\n        return value\n\n"
        "async def helper(a, b=1):\n    return a + b\n",
        encoding="utf-8",
    )
    result = outline_file(path)
    assert result["ok"] is True and result["engine"] == "ast"
    assert result["imports"] == ["os", "pathlib"]
    names = {item["name"]: item for item in result["symbols"]}
    assert names["Service"]["kind"] == "class"
    assert names["run"]["kind"] == "method" and names["run"]["line"] == 5
    assert "value" in names["run"]["signature"]
    assert names["helper"]["kind"] == "function"
    assert result["total_lines"] == 10


def test_outline_file_uses_patterns_for_other_languages(tmp_path):
    path = tmp_path / "app.js"
    path.write_text(
        'import fs from "fs";\n'
        "export function hello(name) { return name; }\n"
        "export class Box { open() {} }\n"
        "const add = (a, b) => a + b;\n",
        encoding="utf-8",
    )
    result = outline_file(path)
    assert result["engine"] == "regex"
    kinds = {item["name"]: item["kind"] for item in result["symbols"]}
    assert kinds == {"hello": "function", "Box": "class", "add": "function"}
    assert result["imports"] and "fs" in result["imports"][0]

    broken = tmp_path / "broken.py"
    broken.write_text("def fallback(:\n", encoding="utf-8")
    assert outline_file(broken)["parse_error"]["line"] == 1


def test_outline_file_marks_a_line_truncated_scan(tmp_path):
    path = tmp_path / "long.js"
    path.write_text("\n" * (40_001) + "function end() {}\n", encoding="utf-8")
    result = outline_file(path)
    assert result["truncated"] is True


def test_outline_file_caches_results_until_the_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "cached.py"
    path.write_text("def first():\n    return 1\n", encoding="utf-8")
    calls = {"count": 0}
    original = coding._python_outline

    def counted(text, limit):
        calls["count"] += 1
        return original(text, limit)

    monkeypatch.setattr(coding, "_python_outline", counted)
    first = outline_file(path)
    assert first["symbols"][0]["name"] == "first"
    first["symbols"].append({"name": "mutated"})
    second = outline_file(path)
    assert [item["name"] for item in second["symbols"]] == ["first"]
    assert calls["count"] == 1
    path.write_text("def second():\n    return 2\n", encoding="utf-8")
    third = outline_file(path)
    assert [item["name"] for item in third["symbols"]] == ["second"]
    assert calls["count"] == 2


def test_outline_file_reads_c_includes_and_typed_typescript_arrows(tmp_path):
    c_file = tmp_path / "app.c"
    c_file.write_text("#include <stdio.h>\nint add(int a, int b) {\n    return a + b;\n}\n",
                      encoding="utf-8")
    c_outline = outline_file(c_file)
    assert "stdio.h" in c_outline["imports"]
    assert any(item["name"] == "add" for item in c_outline["symbols"])

    ts_file = tmp_path / "app.ts"
    ts_file.write_text("type Handler = (value: number) => number;\n"
                       "const twice: Handler = (value) => value * 2;\n",
                       encoding="utf-8")
    ts_outline = outline_file(ts_file)
    kinds = {item["name"]: item["kind"] for item in ts_outline["symbols"]}
    assert kinds == {"Handler": "type", "twice": "function"}


def test_file_hash_and_closest_blocks_support_safe_edits(tmp_path):
    path = tmp_path / "module.py"
    path.write_text("def run():\n    return 1\n", encoding="utf-8")
    digest = file_sha256(path)
    assert len(digest) == 64
    assert closest_blocks(path.read_text(encoding="utf-8"),
                          "def run():\n  return 1")[0]["score"] >= 0.9
    path.write_text("changed\n", encoding="utf-8")
    assert file_sha256(path) != digest


def test_associated_tests_match_common_layouts(tmp_path):
    files = [
        "src/demo.py", "tests/test_demo.py", "src/web.ts", "src/web.test.ts",
        "pkg/main.go", "pkg/main_test.go", "tests/other/test_demo.py",
    ]
    assert "tests/test_demo.py" in associated_tests("src/demo.py", files)
    assert associated_tests("./src/demo.py", files) == associated_tests("src/demo.py", files)
    assert "src/web.test.ts" in associated_tests("src/web.ts", files)
    assert "pkg/main_test.go" in associated_tests("pkg/main.go", files)
    assert associated_tests("src/missing.py", files) == []


def test_clean_relative_path_preserves_a_leading_dot():
    assert clean_relative_path("./.env") == ".env"
    assert clean_relative_path(".github/workflows/ci.yml") == ".github/workflows/ci.yml"
    assert clean_relative_path(r"src\app.py") == "src/app.py"


def test_verification_commands_are_ordered_and_filtered_to_available_tools(tmp_path):
    root = project(tmp_path)
    scan = scan_project(root)
    commands = verification_commands(scan, limit=3)
    assert commands and commands[0]["kind"] == "test"
    available = available_verification_commands(scan, root, limit=3)
    assert available and available[0] == commands[0]
    assert available[0]["command"].startswith(".venv/bin/python")
    assert {item["command"] for item in available} <= {
        item["command"] for item in commands}


def test_a_missing_toolchain_is_not_suggested_as_a_check(tmp_path, monkeypatch):
    root = tmp_path / "empty"
    root.mkdir()
    (root / "Cargo.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
    monkeypatch.setattr("mariana.agents.coding.shutil.which", lambda name: None)
    scan = scan_project(root)
    commands = verification_commands(scan)
    assert commands and commands[0]["command"] == "cargo test"
    # A missing executable becomes a missing check, never a failed run.
    assert available_verification_commands(scan, root) == []


def test_toolchains_report_native_transfer_and_archive_tools(monkeypatch):
    installed = {"aria2c", "curl", "certutil", "tar", "sha256sum"}
    monkeypatch.setattr(
        "mariana.agents.coding.shutil.which",
        lambda name: f"/bin/{name}" if name in installed else None,
    )
    found = _toolchains()
    assert "aria2c" in found["transfer"] and "curl" in found["transfer"]
    assert "certutil" in found["transfer"]
    assert "tar" in found["archive"]
    assert "sha256sum" in found["checksum"]
