"""Deterministic repository, file-type and environment intelligence.

Coding agents need the same answers before they can act: what kind of project is
this, which languages and manifests does it use, how are its tests and checks
run, which Python virtual environment exists, and what is actually inside this
file.  This module answers those questions without calling a model, starting a
process or writing to disk, so the abilities (``file.inspect``, ``env.inspect``)
and the swarm planner share one bounded, testable source of truth.

Every scan is capped.  A large monorepo therefore produces a useful survey in
bounded time and marks the result ``truncated`` instead of pretending it saw
everything.  Functions never follow symlinks and never read outside the root
they are given.
"""

from __future__ import annotations

import ast
import csv
import difflib
import hashlib
import io
import json
import mimetypes
import os
import re
import shlex
import shutil
import sqlite3
import struct
import sys
import tarfile
import threading
import zipfile
from collections import OrderedDict
from pathlib import Path

from .hotcache import read_cached

#: Folders that never carry project information an agent needs.
IGNORED_DIRS = frozenset({
    ".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode",
    ".mariana", ".tox", ".nox", "target", "vendor", "coverage", ".next", ".nuxt",
})

#: Runtime data directories at a workspace root.  They hold checkpoints, model
#: weights, datasets, exports, backups and Studio's private agent workspace:
#: none of it is project source, and walking it made a large workspace's survey
#: slow and dominated by JSON/SQLite noise instead of the code it describes.
RUNTIME_DIRS = frozenset({
    "agent-workspace", "trained-model", "models", "datasets", "exports", "backups",
})

#: Suffixes that are config by name alone, used by the name-only scan classifier.
_CONFIG_SUFFIXES = frozenset({
    ".json", ".jsonc", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".conf",
    ".properties", ".plist",
})
_DOC_LANGUAGES = frozenset({"Markdown", "reStructuredText", "AsciiDoc"})

MAX_SCAN_FILES = 20_000
MAX_SCAN_DIRS = 5_000
MAX_LISTED_FILES = 4_000
MAX_TEST_FILES = 800
MAX_MANIFESTS = 24
MAX_DEPENDENCIES = 40
MAX_SCRIPT_ENTRIES = 20
MAX_PACKAGES = 40
MAX_ENTRY_POINTS = 16
MAX_VENVS = 8
MAX_LANGUAGES = 12
MAX_COMMANDS_PER_KIND = 4
MAX_COMMAND_CHARS = 500
MAX_ARCHIVE_ENTRIES = 50
MAX_PREVIEW_CHARS = 4_000
MAX_STRUCTURED_BYTES = 256 * 1024
MAX_TEXT_BYTES = 8 * 1024 * 1024
MAX_HEX_BYTES = 48
MAX_EXIF_TAGS = 20
MAX_IMAGE_COLORS = 6
MAX_OCR_CHARS = 4_000
MAX_SQLITE_TABLES = 12
MAX_PDF_SCAN_BYTES = 8 * 1024 * 1024
MAX_PROMPT_CHARS = 4_000
MAX_OUTLINE_SYMBOLS = 300
MAX_OUTLINE_BYTES = 2_000_000
MAX_OUTLINE_LINES = 40_000
MAX_OUTLINE_SIGNATURE = 240
MAX_OUTLINE_IMPORTS = 40
MAX_CLOSEST_BLOCKS = 3
#: Pixel analysis decodes the whole image, so very large files keep their header
#: dimensions without risking the process memory budget.
MAX_IMAGE_ANALYSIS_BYTES = 32 * 1024 * 1024
IMAGE_HEADER_BYTES = 1_000_000
#: Unchanged files keep their parsed outline; project-wide symbol search and
#: repeated code.outline calls then skip the read, decode and AST parse.
MAX_OUTLINE_CACHE = 512

#: Executable suffix -> language, used for the survey and ``file.inspect``.
LANGUAGES = {
    ".py": "Python", ".pyw": "Python", ".pyi": "Python",
    ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".jsx": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".go": "Go", ".rs": "Rust", ".c": "C", ".h": "C", ".cc": "C++",
    ".cpp": "C++", ".cxx": "C++", ".hpp": "C++", ".hh": "C++", ".hxx": "C++",
    ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin", ".scala": "Scala",
    ".cs": "C#", ".fs": "F#", ".vb": "Visual Basic", ".php": "PHP",
    ".rb": "Ruby", ".swift": "Swift", ".m": "Objective-C", ".mm": "Objective-C++",
    ".lua": "Lua", ".pl": "Perl", ".pm": "Perl", ".r": "R", ".jl": "Julia",
    ".dart": "Dart", ".ex": "Elixir", ".exs": "Elixir", ".erl": "Erlang",
    ".hs": "Haskell", ".clj": "Clojure", ".cljs": "Clojure", ".zig": "Zig",
    ".nim": "Nim", ".sol": "Solidity", ".sql": "SQL", ".sh": "Shell",
    ".bash": "Shell", ".zsh": "Shell", ".fish": "Shell", ".ps1": "PowerShell",
    ".html": "HTML", ".htm": "HTML", ".css": "CSS", ".scss": "SCSS",
    ".sass": "Sass", ".less": "Less", ".vue": "Vue", ".svelte": "Svelte",
    ".md": "Markdown", ".rst": "reStructuredText", ".adoc": "AsciiDoc",
    ".toml": "TOML", ".yaml": "YAML", ".yml": "YAML", ".json": "JSON",
    ".jsonc": "JSON", ".xml": "XML", ".svg": "SVG", ".ini": "INI", ".cfg": "INI",
    ".conf": "Config", ".dockerfile": "Dockerfile", ".cmake": "CMake",
    ".gradle": "Gradle", ".proto": "Protocol Buffers", ".graphql": "GraphQL",
}

#: Suffixes whose content is compiled or packaged rather than read as source.
IMAGE_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff",
    ".ico", ".heic", ".avif",
})
AUDIO_SUFFIXES = frozenset({".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"})
ARCHIVE_SUFFIXES = frozenset({".zip", ".jar", ".war", ".whl", ".apk", ".aab", ".tar",
                              ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"})
DOCUMENT_SUFFIXES = frozenset({".pdf", ".docx", ".xlsx", ".pptx", ".odt", ".ods",
                               ".odp", ".epub"})
DATABASE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3", ".db3"})
DATA_SUFFIXES = frozenset({".csv", ".tsv", ".parquet", ".arrow", ".feather",
                           ".ndjson", ".jsonl"})
FONT_SUFFIXES = frozenset({".ttf", ".otf", ".woff", ".woff2", ".ttc"})

#: Known build and package manifests.  ``ecosystem`` drives command suggestions.
MANIFEST_INFO = {
    "pyproject.toml": {"kind": "python", "ecosystem": "pip"},
    "setup.py": {"kind": "python", "ecosystem": "pip"},
    "setup.cfg": {"kind": "python", "ecosystem": "pip"},
    "requirements.txt": {"kind": "python", "ecosystem": "pip"},
    "requirements-dev.txt": {"kind": "python", "ecosystem": "pip"},
    "Pipfile": {"kind": "python", "ecosystem": "pipenv"},
    "poetry.lock": {"kind": "python", "ecosystem": "poetry"},
    "uv.lock": {"kind": "python", "ecosystem": "uv"},
    "package.json": {"kind": "node", "ecosystem": "npm"},
    "pnpm-lock.yaml": {"kind": "node", "ecosystem": "pnpm"},
    "yarn.lock": {"kind": "node", "ecosystem": "yarn"},
    "package-lock.json": {"kind": "node", "ecosystem": "npm"},
    "Cargo.toml": {"kind": "rust", "ecosystem": "cargo"},
    "Cargo.lock": {"kind": "rust", "ecosystem": "cargo"},
    "go.mod": {"kind": "go", "ecosystem": "go"},
    "go.sum": {"kind": "go", "ecosystem": "go"},
    "pom.xml": {"kind": "java", "ecosystem": "maven"},
    "build.gradle": {"kind": "java", "ecosystem": "gradle"},
    "build.gradle.kts": {"kind": "java", "ecosystem": "gradle"},
    "settings.gradle": {"kind": "java", "ecosystem": "gradle"},
    "settings.gradle.kts": {"kind": "java", "ecosystem": "gradle"},
    "Gemfile": {"kind": "ruby", "ecosystem": "bundler"},
    "composer.json": {"kind": "php", "ecosystem": "composer"},
    "Makefile": {"kind": "make", "ecosystem": "make"},
    "CMakeLists.txt": {"kind": "cmake", "ecosystem": "cmake"},
    "meson.build": {"kind": "c", "ecosystem": "meson"},
    "Dockerfile": {"kind": "container", "ecosystem": "docker"},
    "docker-compose.yml": {"kind": "container", "ecosystem": "docker"},
    "docker-compose.yaml": {"kind": "container", "ecosystem": "docker"},
    "compose.yml": {"kind": "container", "ecosystem": "docker"},
    "compose.yaml": {"kind": "container", "ecosystem": "docker"},
}
_MANIFEST_BY_LOWER = {name.lower(): info for name, info in MANIFEST_INFO.items()}

#: Host tools worth reporting to an environment-aware agent.
TOOLCHAINS = (
    ("python3", "python"), ("python", "python"), ("node", "node"), ("npm", "node"),
    ("pnpm", "node"), ("yarn", "node"), ("bun", "node"), ("cargo", "rust"),
    ("rustc", "rust"), ("go", "go"), ("java", "java"), ("javac", "java"),
    ("mvn", "java"), ("gradle", "java"), ("dotnet", "dotnet"), ("ruby", "ruby"),
    ("bundle", "ruby"), ("php", "php"), ("composer", "php"), ("make", "make"),
    ("cmake", "c"), ("gcc", "c"), ("cc", "c"), ("g++", "c"), ("clang", "c"),
    ("git", "tooling"), ("docker", "container"), ("podman", "container"),
    ("pytest", "python"), ("ruff", "python"), ("pyflakes", "python"),
    ("tesseract", "tooling"), ("ffmpeg", "tooling"),
    # Transfer and archive tools are reported so an agent knows which native
    # Linux/Windows path it can choose before it calls download.fetch or shell.
    ("aria2c", "transfer"), ("axel", "transfer"), ("lftp", "transfer"),
    ("curl", "transfer"), ("wget", "transfer"), ("wget2", "transfer"),
    ("powershell", "transfer"), ("pwsh", "transfer"),
    ("bitsadmin", "transfer"), ("certutil", "transfer"),
    ("tar", "archive"), ("unzip", "archive"), ("7z", "archive"),
    ("sha256sum", "checksum"), ("sha1sum", "checksum"),
    ("robocopy", "tooling"), ("expand", "archive"),
)

_SPECIAL_LANGUAGES = {
    "dockerfile": "Dockerfile", "makefile": "Makefile", "cmakelists.txt": "CMake",
    ".gitignore": "Git Config", ".dockerignore": "Docker", ".editorconfig": "EditorConfig",
    ".env": "Environment", ".env.example": "Environment", "gemfile": "Ruby",
    "rakefile": "Ruby", "procfile": "Procfile",
}
_TEST_DIRECTORIES = frozenset({"tests", "test", "__tests__", "spec", "specs"})
_TEST_SUFFIXES = (".test.js", ".test.ts", ".test.jsx", ".test.tsx",
                  ".spec.js", ".spec.ts", ".spec.jsx", ".spec.tsx")
_SKIP_SCAN_NAMES = frozenset({".DS_Store", "Thumbs.db"})


def _manifest_info(name: str) -> dict | None:
    """Manifest metadata for an exact or differently-cased file name."""
    return MANIFEST_INFO.get(name) or _MANIFEST_BY_LOWER.get(str(name).lower())


def human_size(value) -> str:
    """A compact byte count for prompts and messages."""
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "0 B"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _language_from_name(name: str, suffix: str) -> str:
    special = _SPECIAL_LANGUAGES.get(name)
    if special:
        return special
    if name.endswith((".d.ts", ".d.tsx")):
        return "TypeScript"
    if name.startswith("dockerfile."):
        return "Dockerfile"
    if name.startswith("requirements") and name.endswith(".txt"):
        return "Python Requirements"
    return LANGUAGES.get(suffix, "")


def file_language(path: Path | str) -> str:
    """The language of a file from its name, or an empty string."""
    item = Path(path)
    name = item.name.lower()
    return _language_from_name(name, Path(name).suffix)


_MIME_SUFFIX_CACHE: dict[str, str] = {}


def _guess_mime(name: str, suffix: str) -> str:
    """``mimetypes.guess_type`` with a suffix cache for the common plain case."""
    if (suffix and suffix not in mimetypes.encodings_map
            and suffix not in mimetypes.suffix_map):
        cached = _MIME_SUFFIX_CACHE.get(suffix)
        if cached is not None:
            return cached
        guessed = mimetypes.guess_type("file" + suffix)[0] or ""
        if len(_MIME_SUFFIX_CACHE) < 512:
            _MIME_SUFFIX_CACHE[suffix] = guessed
        return guessed
    return mimetypes.guess_type(name)[0] or ""


def _magic_mime(head: bytes) -> str:
    """MIME type from a file's leading bytes; empty when the bytes say nothing."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:6] in {b"GIF87a", b"GIF89a"}:
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:2] == b"BM":
        return "image/bmp"
    if head[:4] in {b"II*\x00", b"MM\x00*"}:
        return "image/tiff"
    if head.startswith(b"%PDF"):
        return "application/pdf"
    if head.startswith(b"SQLite format 3\x00"):
        return "application/vnd.sqlite3"
    if head.startswith(b"\x7fELF"):
        return "application/x-executable"
    if head.startswith(b"MZ"):
        return "application/x-dosexec"
    if head[:4] in {b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe",
                    b"\xcf\xfa\xed\xfe"}:
        return "application/x-mach-binary"
    if head.startswith(b"PK\x03\x04"):
        return "application/zip"
    if head.startswith(b"\x1f\x8b"):
        return "application/gzip"
    if head.startswith(b"BZh"):
        return "application/x-bzip2"
    if head.startswith(b"\xfd7zXZ\x00"):
        return "application/x-xz"
    if head.startswith(b"OggS"):
        return "audio/ogg"
    if head[:4] == b"fLaC":
        return "audio/flac"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    if head[4:8] == b"ftyp":
        return "video/mp4"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "video/webm"
    if head.startswith(b"OTTO"):
        return "font/otf"
    if head.startswith(b"\x00\x01\x00\x00"):
        return "font/ttf"
    if head.startswith(b"wOFF"):
        return "font/woff"
    if head.startswith(b"wOF2"):
        return "font/woff2"
    return ""


def _text_encoding(head: bytes) -> str:
    """The text encoding named by a byte-order mark, or an empty string."""
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if head.startswith(b"\xff\xfe"):
        return "utf-16-le"
    if head.startswith(b"\xfe\xff"):
        return "utf-16-be"
    return ""


def _looks_binary(head: bytes) -> bool:
    """A conservative binary test for the first block of a file."""
    if not head:
        return False
    if _text_encoding(head):
        return False
    return b"\x00" in head


def classify_file(path: Path | str) -> dict:
    """MIME type, kind and language for one file, from its name and first bytes."""
    if not isinstance(path, Path):
        path = Path(path)
    suffix = path.suffix.lower()
    name = path.name.lower()
    try:
        with path.open("rb") as handle:
            head = handle.read(4096)
    except OSError:
        head = b""
    guessed = _guess_mime(name, suffix)
    mime = _magic_mime(head) or guessed
    language = _language_from_name(name, suffix)
    if suffix == ".svg" or mime == "image/svg+xml":
        # SVG is XML text, not a raster image: reading it as pixels hides its
        # source and makes file.read/regex search useless for it.
        mime = "image/svg+xml"
        kind = "source"
    elif suffix in IMAGE_SUFFIXES and (
            not mime or mime.startswith("video/") or mime == "application/octet-stream"):
        # ftyp-based formats (HEIC/AVIF) share MP4's magic, and some image
        # suffixes are absent from the platform MIME database.
        mime = guessed if guessed.startswith("image/") else f"image/{suffix.lstrip('.')}"
        kind = "image"
    elif mime.startswith("image/"):
        kind = "image"
    elif suffix in AUDIO_SUFFIXES and (mime.startswith("video/") or not mime):
        # M4A files use an ISO-BMFF container that the MP4 magic detection
        # labels as video; the suffix is the stronger signal here.
        mime = guessed if guessed.startswith("audio/") else "audio/mp4"
        kind = "audio"
    elif mime.startswith("audio/"):
        kind = "audio"
    elif mime.startswith("video/"):
        kind = "video"
    elif mime.startswith("font/") or suffix in FONT_SUFFIXES:
        kind = "font"
    elif suffix in DOCUMENT_SUFFIXES:
        kind = "document"
    elif suffix in ARCHIVE_SUFFIXES or mime in {
            "application/zip", "application/gzip", "application/x-bzip2",
            "application/x-xz"}:
        kind = "archive"
    elif suffix in DATABASE_SUFFIXES or "sqlite" in mime:
        kind = "database"
    elif suffix in DATA_SUFFIXES or mime == "text/csv":
        kind = "data"
    elif _manifest_info(name) or name.startswith((".env", ".git", ".docker")):
        kind = "config"
    elif suffix in {".json", ".jsonc", ".toml", ".yaml", ".yml", ".ini", ".cfg",
                    ".conf", ".properties", ".plist"}:
        kind = "config"
    elif language and language not in {"Markdown", "reStructuredText", "AsciiDoc"}:
        kind = "source"
    elif language in {"Markdown", "reStructuredText", "AsciiDoc"}:
        kind = "docs"
    elif suffix in {".txt", ".log"}:
        kind = "text"
    else:
        kind = "binary" if _looks_binary(head) else "text"
    return {
        "name": path.name,
        "suffix": suffix,
        "mime": mime or "application/octet-stream",
        "kind": kind,
        "language": language,
        "binary": kind in {"image", "audio", "video", "font", "archive", "database",
                           "binary", "document"},
        "_head": head,
    }


def image_dimensions(payload: bytes, mime: str) -> dict:
    """Format and pixel dimensions parsed from common image headers."""
    try:
        if mime == "image/png" and len(payload) >= 24:
            width, height = struct.unpack(">II", payload[16:24])
            return {"format": "PNG", "width": int(width), "height": int(height),
                    "bit_depth": payload[24] if len(payload) > 24 else None,
                    "color_type": payload[25] if len(payload) > 25 else None}
        if mime == "image/gif" and len(payload) >= 10:
            width, height = struct.unpack("<HH", payload[6:10])
            frames = 0
            index = 0
            while frames < 10_000:
                index = payload.find(b"\x21\xf9\x04", index)
                if index < 0:
                    break
                frames += 1
                index += 1
            return {"format": "GIF", "width": int(width), "height": int(height),
                    "frames": frames or None}
        if mime == "image/jpeg":
            index = 2
            size = len(payload)
            while index + 9 < size:
                if payload[index] != 0xFF:
                    index += 1
                    continue
                marker = payload[index + 1]
                if marker == 0xFF:
                    # Any number of fill bytes may precede a marker; step over
                    # one so the real marker is read on the next iteration.
                    index += 1
                    continue
                index += 2
                if marker in {0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
                    continue
                if index + 2 > size:
                    break
                length = struct.unpack(">H", payload[index:index + 2])[0]
                if length < 2 or index + length > size:
                    break
                if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                              0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                    if index + 7 <= size:
                        height, width = struct.unpack(">HH", payload[index + 3:index + 7])
                        return {"format": "JPEG", "width": int(width),
                                "height": int(height)}
                    break
                index += length
            return {"format": "JPEG"}
        if mime == "image/webp" and len(payload) >= 30:
            chunk = payload[12:16]
            if chunk == b"VP8X" and len(payload) >= 30:
                width = 1 + int.from_bytes(payload[24:27], "little")
                height = 1 + int.from_bytes(payload[27:30], "little")
                return {"format": "WebP", "width": width, "height": height}
            if chunk == b"VP8 " and len(payload) >= 30:
                width = struct.unpack("<H", payload[26:28])[0] & 0x3FFF
                height = struct.unpack("<H", payload[28:30])[0] & 0x3FFF
                return {"format": "WebP", "width": width, "height": height}
            if chunk == b"VP8L" and len(payload) >= 25:
                bits = int.from_bytes(payload[21:25], "little")
                width = (bits & 0x3FFF) + 1
                height = ((bits >> 14) & 0x3FFF) + 1
                return {"format": "WebP", "width": width, "height": height}
            return {"format": "WebP"}
        if mime == "image/bmp" and len(payload) >= 26:
            width, height = struct.unpack("<ii", payload[18:26])
            return {"format": "BMP", "width": abs(int(width)), "height": abs(int(height))}
    except (struct.error, ValueError, IndexError):
        pass
    return {"format": mime.rsplit("/", 1)[-1].upper() or "image"}


def analyze_image(path: Path | str, *, ocr: bool = False) -> dict:
    """Local image analysis: dimensions, EXIF, brightness, colours and optional OCR.

    Pillow adds pixel statistics when it is installed; dimensions come from the
    header either way, so a small install still gets a useful answer.  OCR is
    optional and reports the exact install command instead of failing.
    """
    path = Path(path)
    info = classify_file(path)
    mime = info["mime"]
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    result = {"format": "", "width": None, "height": None}
    if size > MAX_IMAGE_ANALYSIS_BYTES:
        # Decoding a very large image (or converting it to RGB) can cost far
        # more memory than its compressed size.  Keep the header facts and say
        # why pixel statistics were skipped.
        try:
            with path.open("rb") as handle:
                header = handle.read(IMAGE_HEADER_BYTES)
        except OSError:
            header = b""
        result.update(image_dimensions(header, mime))
        result["mime"] = mime
        result["bytes"] = size
        result["analysis"] = {
            "pixel_statistics": False,
            "reason": (f"Image is {human_size(size)}; local pixel analysis is limited to "
                       f"{human_size(MAX_IMAGE_ANALYSIS_BYTES)}. Dimensions come from the "
                       "file header."),
        }
        if ocr:
            result["ocr"] = {
                "available": False,
                "reason": ("The image is too large for local OCR; render a smaller image "
                           "or use vision.analyze with a multimodal endpoint."),
            }
        return result
    payload = path.read_bytes()
    result.update(image_dimensions(payload, mime))
    result["mime"] = mime
    result["bytes"] = len(payload)
    analysis: dict = {}
    try:
        from PIL import Image, ImageStat
    except ImportError:
        analysis["pixel_statistics"] = False
        analysis["reason"] = (
            "Pillow is not importable in this Python ("
            f"{sys.executable}); install it with `{sys.executable} -m pip install "
            "pillow` for brightness and colour analysis"
        )
    else:
        try:
            with Image.open(io.BytesIO(payload)) as image:
                result.setdefault("mode", image.mode)
                result.setdefault("format", image.format or result.get("format"))
                if result.get("width") is None or result.get("height") is None:
                    # Header parsers cover the common raster formats above;
                    # Pillow also decodes TIFF, ICO and similar, so its size is
                    # authoritative when the lightweight parser could not tell.
                    width, height = getattr(image, "size", (None, None))
                    if width and height:
                        result["width"], result["height"] = int(width), int(height)
                result["animated"] = bool(getattr(image, "is_animated", False))
                frames = int(getattr(image, "n_frames", 1) or 1)
                if frames > 1:
                    result["frames"] = frames
                try:
                    exif = image.getexif()
                except Exception:  # noqa: BLE001 - malformed EXIF is common
                    exif = None
                if exif:
                    tags = _exif_summary(exif)
                    if tags:
                        result["exif"] = tags
                grey = image.convert("L")
                grey.thumbnail((64, 64))
                stats = ImageStat.Stat(grey)
                analysis["brightness"] = round(float(stats.mean[0]), 1)
                analysis["contrast"] = round(float(stats.stddev[0]), 1)
                analysis["pixel_statistics"] = True
                rgb = image.convert("RGB")
                rgb.thumbnail((48, 48))
                counts = rgb.getcolors(maxcolors=48 * 48) or []
                buckets: dict[tuple[int, int, int], int] = {}
                for count, pixel in counts:
                    bucket = tuple((int(value) // 32) * 32 for value in pixel[:3])
                    buckets[bucket] = buckets.get(bucket, 0) + int(count)
                analysis["dominant_colors"] = [
                    {"rgb": list(color), "share": round(count / max(1, sum(buckets.values())), 3)}
                    for color, count in sorted(buckets.items(), key=lambda item: -item[1])
                    [:MAX_IMAGE_COLORS]
                ]
                analysis["transparent"] = (
                    "transparency" in image.info or image.mode in {"RGBA", "LA", "PA"}
                )
        except Exception as failure:  # noqa: BLE001 - keep the header answer
            analysis["pixel_statistics"] = False
            analysis["error"] = str(failure)[:200]
    result["analysis"] = analysis
    if ocr:
        result["ocr"] = ocr_image(path)
    return result


def _exif_summary(exif) -> dict:
    """A bounded, readable EXIF subset; GPS values are reported, not exposed raw."""
    try:
        from PIL.ExifTags import TAGS
    except ImportError:
        TAGS = {}
    result = {}
    try:
        items = list(exif.items())[:MAX_EXIF_TAGS * 4]
    except Exception:  # noqa: BLE001
        return result
    for tag, value in items:
        name = TAGS.get(tag, str(tag))
        if name in {"Make", "Model", "DateTime", "DateTimeOriginal", "Orientation",
                    "Software", "ImageWidth", "ImageLength", "Artist", "Copyright"}:
            text = str(value).strip()
            if text and len(text) <= 200:
                result[name] = text
        if len(result) >= MAX_EXIF_TAGS:
            break
    try:
        gps = exif.get_ifd(0x8825)
    except Exception:  # noqa: BLE001
        gps = {}
    if gps:
        result["GPS"] = ", ".join(
            f"{tag}: {value}" for tag, value in list(gps.items())[:4]
        )[:200]
    return result


def ocr_image(path: Path | str) -> dict:
    """Read text from an image with Tesseract when the optional stack exists."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return {"available": False,
                "reason": "Install OCR support with `pip install pytesseract pillow` "
                          "and the tesseract binary."}
    if not shutil.which("tesseract"):
        return {"available": False,
                "reason": "The tesseract binary is not installed; install it or use "
                          "vision.analyze with a multimodal endpoint."}
    try:
        with Image.open(path) as image:
            text = pytesseract.image_to_string(image)
    except Exception as failure:  # noqa: BLE001 - OCR is an optional extra
        return {"available": False, "reason": str(failure)[:300]}
    text = "\n".join(line.strip() for line in str(text or "").splitlines() if line.strip())
    return {"available": True, "text": text[:MAX_OCR_CHARS],
            "chars": len(text), "truncated": len(text) > MAX_OCR_CHARS}


def _decode_text(payload: bytes) -> tuple[str | None, str]:
    """Decode text bytes; ``(None, '')`` when the payload is not text."""
    encoding = _text_encoding(payload)
    candidates = [encoding] if encoding else []
    candidates += ["utf-8", "cp1252", "latin-1"]
    for candidate in candidates:
        try:
            text = payload.decode(candidate)
        except (UnicodeDecodeError, LookupError):
            continue
        if text.startswith("\ufeff"):
            text = text[1:]
        control = sum(1 for char in text[:4096] if ord(char) < 32
                      and char not in "\n\r\t\f\b")
        if control > 32 and not encoding:
            continue
        return text, candidate
    return None, ""


def text_encoding(head: bytes) -> str:
    """The text encoding named by a byte-order mark, or an empty string."""
    return _text_encoding(head)


def _json_summary(text: str) -> dict:
    """Shape of a JSON document without dumping it into the prompt."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return {"format": "json", "valid": False}
    summary: dict = {"format": "json", "valid": True,
                     "type": "array" if isinstance(value, list) else
                             "object" if isinstance(value, dict) else
                             type(value).__name__}
    if isinstance(value, dict):
        keys = list(value)[:24]
        summary["keys"] = [str(key)[:80] for key in keys]
        summary["key_count"] = len(value)
    elif isinstance(value, list):
        summary["length"] = len(value)
        if value and isinstance(value[0], dict):
            summary["item_keys"] = [str(key)[:60] for key in list(value[0])[:16]]
    return summary


def _csv_summary(text: str, delimiter: str = "") -> dict:
    """Columns and a short row preview for a delimited text file."""
    sample = text[:16_384]
    if not delimiter:
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            lines = sample.splitlines()
            delimiter = "\t" if lines and "\t" in lines[0] else ","
    try:
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        rows = []
        total = 0
        for row in reader:
            total += 1
            if len(rows) < 5:
                rows.append([str(cell)[:120] for cell in row[:24]])
            if total >= 1_000:
                break
    except csv.Error:
        return {"format": "delimited", "delimiter": delimiter, "valid": False}
    columns = rows[0] if rows else []
    return {"format": "csv" if delimiter == "," else "delimited",
            "delimiter": delimiter, "columns": columns,
            "preview": rows[1:5] if len(rows) > 1 else [],
            "rows_sampled": total, "rows_at_least": total >= 1_000}


def _toml_summary(text: str) -> dict:
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.11+
        return {"format": "toml", "valid": None}
    try:
        value = tomllib.loads(text)
    except Exception:  # noqa: BLE001 - every TOML parser raises differently
        return {"format": "toml", "valid": False}
    return {"format": "toml", "valid": True,
            "keys": [str(key)[:80] for key in list(value)[:24]],
            "key_count": len(value)}


def _yaml_summary(text: str) -> dict:
    try:
        import yaml
    except ImportError:
        return {"format": "yaml", "valid": None}
    try:
        value = yaml.safe_load(text[:64 * 1024])
    except Exception:  # noqa: BLE001 - a YAML error type is not stable
        return {"format": "yaml", "valid": False}
    return {"format": "yaml", "valid": True,
            "type": "array" if isinstance(value, list) else
                    "object" if isinstance(value, dict) else type(value).__name__,
            "keys": [str(key)[:80] for key in list(value)[:24]]
            if isinstance(value, dict) else []}


def _archive_info(path: Path, max_entries: int) -> dict:
    """Entries of a zip or tar archive, without extracting anything."""
    names: list[dict] = []
    truncated = False
    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                truncated = len(infos) > max_entries
                for info in infos[:max_entries]:
                    names.append({"path": info.filename[:300], "bytes": info.file_size,
                                  "directory": info.is_dir()})
        except (OSError, zipfile.BadZipFile) as failure:
            return {"format": "zip", "valid": False, "error": str(failure)[:200]}
    elif tarfile.is_tarfile(path):
        try:
            with tarfile.open(path) as archive:
                for member in archive:
                    if len(names) >= max_entries:
                        truncated = True
                        break
                    names.append({"path": member.name[:300], "bytes": member.size,
                                  "directory": member.isdir()})
        except (OSError, tarfile.TarError) as failure:
            return {"format": "tar", "valid": False, "error": str(failure)[:200]}
    else:
        return {"format": "archive", "valid": False}
    entries = {item["path"] for item in names}
    office = ""
    if any(name.startswith("word/") for name in entries):
        office = "docx"
    elif any(name.startswith("xl/") for name in entries):
        office = "xlsx"
    elif any(name.startswith("ppt/") for name in entries):
        office = "pptx"
    return {"format": office or ("zip" if zipfile.is_zipfile(path) else "tar"),
            "valid": True, "entries": names, "entry_count": len(names),
            "truncated": truncated, "office": office or None}


def _sqlite_info(path: Path, max_tables: int) -> dict:
    """Tables and columns of a SQLite database, opened read-only."""
    try:
        database = path.resolve()
        connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, timeout=2)
    except (OSError, ValueError, sqlite3.Error) as failure:
        return {"format": "sqlite", "valid": False, "error": str(failure)[:200]}
    try:
        try:
            rows = connection.execute(
                "select name from sqlite_master where type='table' "
                "order by name limit ?", (max_tables,)).fetchall()
        except sqlite3.Error as failure:
            return {"format": "sqlite", "valid": False, "error": str(failure)[:200]}
        tables = []
        for (name,) in rows:
            columns = []
            try:
                quoted = str(name).replace('"', '""')
                columns = [str(row[1])[:80] for row in
                           connection.execute(f'pragma table_info("{quoted}")').fetchall()[:24]]
            except sqlite3.Error:
                pass
            tables.append({"name": str(name)[:120], "columns": columns})
        return {"format": "sqlite", "valid": True, "tables": tables,
                "table_count": len(tables)}
    finally:
        connection.close()


def _pdf_summary(path: Path) -> dict:
    """Page count for a PDF, with pypdf when installed and a bounded scan otherwise."""
    try:
        from pypdf import PdfReader
    except ImportError:
        PdfReader = None
    if PdfReader is not None:
        try:
            return {"format": "pdf", "pages": len(PdfReader(str(path)).pages)}
        except Exception:  # noqa: BLE001 - a malformed PDF must not fail inspect
            pass
    try:
        size = path.stat().st_size
        if size > MAX_PDF_SCAN_BYTES:
            return {"format": "pdf", "pages": None, "truncated": True}
        data = path.read_bytes()
    except OSError:
        return {"format": "pdf", "pages": None}
    pages = len(re.findall(rb"/Type\s*/Page(?!s)", data))
    return {"format": "pdf", "pages": pages or None}


def file_sha256(path: Path | str, max_bytes: int = MAX_TEXT_BYTES) -> str:
    """The SHA-256 of a file, or an empty string above the bounding limit."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return ""
    if size > max_bytes:
        return ""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def closest_blocks(content: str, old: str, limit: int = MAX_CLOSEST_BLOCKS) -> list[dict]:
    """Nearby blocks a failed exact replacement probably meant.

    The edit is never applied automatically.  A line-numbered, scored preview
    lets the model correct its own indentation or stale context instead of
    re-reading the whole file.
    """
    old_lines = str(old or "").splitlines()
    content_lines = str(content or "").splitlines()
    window = len(old_lines)
    if not old_lines or window > len(content_lines):
        return []
    target = [line.strip() for line in old_lines]
    first = target[0]
    candidates = [index for index, line in enumerate(content_lines)
                  if line.strip() == first]
    results = []
    for start in candidates[:200]:
        block = [line.strip() for line in content_lines[start:start + window]]
        ratio = difflib.SequenceMatcher(None, target, block).ratio()
        if ratio < 0.55:
            continue
        results.append({
            "start_line": start + 1,
            "end_line": start + window,
            "score": round(ratio, 2),
            "preview": "\n".join(content_lines[start:start + window])[:400],
        })
    results.sort(key=lambda item: -item["score"])
    return results[:max(1, int(limit or 1))]


_OUTLINE_CACHE: "OrderedDict[tuple[str, int], tuple[tuple[int, int, int], dict]]" = OrderedDict()
_OUTLINE_CACHE_LOCK = threading.Lock()


def _outline_copy(result: dict) -> dict:
    """A caller-owned copy so mutating one result never edits the cache."""
    copied = dict(result)
    copied["symbols"] = [dict(item) if isinstance(item, dict) else item
                         for item in result.get("symbols") or []]
    copied["imports"] = list(result.get("imports") or [])
    if isinstance(result.get("parse_error"), dict):
        copied["parse_error"] = dict(result["parse_error"])
    return copied


def _outline_cached(key: tuple[str, int], signature: tuple[int, int, int]) -> dict | None:
    with _OUTLINE_CACHE_LOCK:
        entry = _OUTLINE_CACHE.get(key)
        if entry is None:
            return None
        stored_signature, result = entry
        if stored_signature != signature:
            _OUTLINE_CACHE.pop(key, None)
            return None
        _OUTLINE_CACHE.move_to_end(key)
        return _outline_copy(result)


def _store_outline(key: tuple[str, int], signature: tuple[int, int, int],
                   result: dict) -> None:
    with _OUTLINE_CACHE_LOCK:
        _OUTLINE_CACHE[key] = (signature, _outline_copy(result))
        _OUTLINE_CACHE.move_to_end(key)
        while len(_OUTLINE_CACHE) > MAX_OUTLINE_CACHE:
            _OUTLINE_CACHE.popitem(last=False)


def outline_file(path: Path | str, max_symbols: int = MAX_OUTLINE_SYMBOLS) -> dict:
    """Named definitions and imports in one source file, without a model call.

    Python uses the real AST; other languages use bounded, line-oriented
    patterns.  The result is deliberately shallow: enough to choose a read
    range or an edit anchor, not a second language server.  Unchanged files
    reuse a bounded, signature-validated cache entry so project symbol searches
    and repeated outline reads do not re-parse the same file.
    """
    path = Path(path)
    try:
        stat_info = path.stat()
    except OSError as failure:
        return {"ok": False, "error": str(failure)[:300]}
    try:
        limit = max(1, min(MAX_OUTLINE_SYMBOLS, int(max_symbols or MAX_OUTLINE_SYMBOLS)))
    except (TypeError, ValueError, OverflowError):
        limit = MAX_OUTLINE_SYMBOLS
    key = (str(path), limit)
    signature = (stat_info.st_mtime_ns, stat_info.st_size, stat_info.st_ino)
    cached = _outline_cached(key, signature)
    if cached is not None:
        return cached
    size = stat_info.st_size
    if size > MAX_OUTLINE_BYTES:
        return {"ok": False, "error": f"File is {human_size(size)}; outline is limited "
                                          f"to {human_size(MAX_OUTLINE_BYTES)}"}
    info = classify_file(path)
    try:
        payload, _ = read_cached(path, MAX_OUTLINE_BYTES)
    except OSError as failure:
        return {"ok": False, "error": str(failure)[:300]}
    if payload is None:
        return {"ok": False, "error": f"File is {human_size(size)} or unreadable; "
                                         f"outline is limited to {human_size(MAX_OUTLINE_BYTES)}"}
    if (info["kind"] in {"image", "audio", "video", "font", "archive", "database",
                        "document"}
            or (b"\x00" in payload[:4096] and not _text_encoding(payload[:4]))):
        return {"ok": False, "error": "File is binary; use file.inspect or file.search"}
    text, encoding = _decode_text(payload)
    if text is None:
        return {"ok": False, "error": "File is binary; use file.inspect or file.search"}
    result = {"ok": True, "language": info["language"], "encoding": encoding,
              "total_lines": text.count("\n")
              + (1 if text and not text.endswith("\n") else 0),
              "symbols": [], "imports": [], "truncated": False}
    if info["language"] == "Python":
        result.update(_python_outline(text, limit))
        result["engine"] = "ast"
    else:
        result.update(_regex_outline(text, info["language"], limit))
        result["engine"] = "regex"
    if (len(result["symbols"]) >= limit
            or len(result.get("imports") or []) >= MAX_OUTLINE_IMPORTS
            or result.get("total_lines", 0) > MAX_OUTLINE_LINES):
        result["truncated"] = True
    result["hint"] = ("Use file.read with start_line/end_line around a symbol, then "
                      "file.edit with its exact current text.")
    _store_outline(key, signature, result)
    return result


def _python_outline(text: str, limit: int) -> dict:
    try:
        tree = ast.parse(text)
    except SyntaxError as failure:
        return {"symbols": [], "imports": [],
                "parse_error": {"line": failure.lineno or 1,
                                "message": failure.msg or "invalid syntax"}}
    symbols: list[dict] = []
    imports: list[str] = []

    def signature(node, kind: str) -> str:
        if kind == "class":
            try:
                bases = ", ".join(ast.unparse(base) for base in node.bases[:4])
            except Exception:  # noqa: BLE001 - an unusual expression is optional
                bases = ""
            return f"({bases})"[:MAX_OUTLINE_SIGNATURE]
        try:
            args = ast.unparse(node.args)
        except Exception:  # noqa: BLE001
            args = "..."
        return f"({args})"[:MAX_OUTLINE_SIGNATURE]

    def visit(node, depth: int, parent: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if len(symbols) >= limit:
                return
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if parent == "class" else "function"
                item = {
                    "name": child.name[:120], "kind": kind, "line": child.lineno,
                    "end_line": getattr(child, "end_lineno", None),
                    "signature": signature(child, kind), "depth": depth,
                }
                decorators = []
                for decorator in child.decorator_list[:3]:
                    try:
                        decorators.append(ast.unparse(decorator)[:120])
                    except Exception:  # noqa: BLE001
                        continue
                if decorators:
                    item["decorators"] = decorators
                doc = ast.get_docstring(child, clean=True)
                if doc:
                    item["doc"] = " ".join(doc.splitlines()[0].split())[:160]
                symbols.append(item)
                if depth < 4:
                    visit(child, depth + 1, kind)
            elif isinstance(child, ast.ClassDef):
                item = {
                    "name": child.name[:120], "kind": "class", "line": child.lineno,
                    "end_line": getattr(child, "end_lineno", None),
                    "signature": signature(child, "class"), "depth": depth,
                }
                doc = ast.get_docstring(child, clean=True)
                if doc:
                    item["doc"] = " ".join(doc.splitlines()[0].split())[:160]
                symbols.append(item)
                if depth < 4:
                    visit(child, depth + 1, "class")
            elif depth == 0 and isinstance(child, ast.Import):
                for alias in child.names[:12]:
                    if len(imports) < MAX_OUTLINE_IMPORTS:
                        imports.append(alias.name[:160])
            elif depth == 0 and isinstance(child, ast.ImportFrom):
                module = "." * int(child.level or 0) + str(child.module or "")
                if len(imports) < MAX_OUTLINE_IMPORTS:
                    imports.append(module[:160])
            elif isinstance(child, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                if depth < 2:
                    visit(child, depth, parent)

    visit(tree, 0)
    symbols.sort(key=lambda item: item["line"])
    return {"symbols": symbols, "imports": imports}


_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_HTML_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")
_XML_ROOT_RE = re.compile(r"<([A-Za-z_][\w:.-]*)")
_OUTLINE_PATTERNS = {
    "JavaScript": (
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)",
         "function"),
        (r"^\s*(?:export\s+)?(?:default\s+)?class\s+([A-Za-z_$][\w$]*)", "class"),
        (r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*"
         r"(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>", "function"),
        (r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|async\s+|get\s+|set\s+"
         r"|readonly\s+)*([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*(?::\s*[^{]+)?\{",
         "method"),
        (r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][\w$]*)", "type"),
    ),
    "TypeScript": (
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)",
         "function"),
        (r"^\s*(?:export\s+)?(?:default\s+)?class\s+([A-Za-z_$][\w$]*)", "class"),
        (r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*"
         r"(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>", "function"),
        (r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|async\s+|get\s+|set\s+"
         r"|readonly\s+)*([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*(?::\s*[^{]+)?\{",
         "method"),
        (r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][\w$]*)", "type"),
    ),
    "Go": (
        (r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(([^)]*)\)", "function"),
        (r"^type\s+([A-Za-z_]\w*)\s+(struct|interface)", "type"),
    ),
    "Rust": (
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+"
         r"([A-Za-z_]\w*)", "function"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_]\w*)",
         "type"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?impl(?:\s*<[^>]*>)?\s+([A-Za-z_][\w:]*(?:<[^>]*>)?)",
         "impl"),
    ),
    "PHP": (
        (r"^\s*(?:public|private|protected|static|final|abstract|\s)*function\s+"
         r"([A-Za-z_]\w*)", "function"),
        (r"^\s*(?:abstract|final\s+)?class\s+([A-Za-z_]\w*)", "class"),
    ),
    "Ruby": (
        (r"^\s*def\s+([A-Za-z_]\w*[!?=]?)", "function"),
        (r"^\s*(?:class|module)\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)", "class"),
    ),
    "Shell": (
        (r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\s*\)\s*\{", "function"),
    ),
    "Markdown": (),
}
_OUTLINE_SKIP_NAMES = frozenset({
    "if", "for", "while", "switch", "catch", "with", "function", "return", "do",
    "else", "try", "new", "typeof", "await", "yield", "foreach", "using", "lock",
})
_GENERIC_TYPE = re.compile(
    r"^\s*(?:public|private|protected|internal|static|final|abstract|sealed|open|"
    r"async|virtual|override|inline|extern|unsafe|constexpr|\s)*"
    r"\b(class|interface|enum|struct|record)\s+([A-Za-z_]\w*)")
_GENERIC_FUNCTION = re.compile(
    r"^\s*(?:[\w<>\[\],:.?*&]+\s+)+([A-Za-z_]\w*)\s*\(([^;{}]*)\)"
    r"\s*(?:const\s*)?\{")
_IMPORT_PATTERNS = (
    re.compile(r"^\s*import\s+(?:static\s+)?([^;]+)"),
    re.compile(r"^\s*from\s+(\S+)\s+import\b"),
    re.compile(r"require\(\s*['\"]([^'\"]+)['\"]\s*\)"),
    re.compile(r"^\s*use\s+([^;]+);"),
    re.compile(r"#include\s+[<\"]([^>\"]+)[>\"]"),
)


def _regex_outline(text: str, language: str, limit: int) -> dict:
    lines = text.splitlines()[:MAX_OUTLINE_LINES]
    symbols: list[dict] = []
    imports: list[str] = []
    patterns = _OUTLINE_PATTERNS.get(language)
    if patterns is None:
        patterns = ()  # generic patterns are appended below
    if language == "Markdown":
        for number, line in enumerate(lines, 1):
            match = _MARKDOWN_HEADING_RE.match(line)
            if match:
                symbols.append({"name": match.group(2)[:160], "kind": "heading",
                                "line": number, "depth": len(match.group(1)) - 1})
                if len(symbols) >= limit:
                    break
        return {"symbols": symbols, "imports": []}
    generic = language not in {"JavaScript", "TypeScript", "Go", "Rust", "PHP",
                               "Ruby", "Shell"}
    for number, line in enumerate(lines, 1):
        if len(symbols) >= limit:
            break
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("//", "*", "/*", "--")) or (
                stripped.startswith("#") and not stripped.startswith("#include")):
            continue
        matched = False
        for pattern, kind in patterns:
            match = re.match(pattern, line)
            if not match:
                continue
            name_group = 2 if language == "Rust" and kind == "type" else 1
            name = match.group(name_group)
            if str(name).lower() in _OUTLINE_SKIP_NAMES:
                continue
            item = {"name": str(name)[:160], "kind": kind, "line": number,
                    "depth": min(8, (len(line) - len(line.lstrip())) // 2)}
            if (language == "Go" and kind == "function" and match.lastindex
                    and match.lastindex >= 2):
                item["signature"] = ("(" + match.group(2)[:MAX_OUTLINE_SIGNATURE]
                                     + ")")
            symbols.append(item)
            matched = True
            break
        if not matched and generic:
            match = _GENERIC_TYPE.match(line)
            if match:
                symbols.append({"name": match.group(2)[:160], "kind": "type",
                                "line": number,
                                "depth": min(8, (len(line) - len(line.lstrip())) // 2)})
                matched = True
            else:
                match = _GENERIC_FUNCTION.match(line)
                if match:
                    symbols.append({"name": match.group(1)[:160], "kind": "function",
                                    "line": number, "signature":
                                    ("(" + match.group(2)[:MAX_OUTLINE_SIGNATURE] + ")"),
                                    "depth": min(8, (len(line) - len(line.lstrip())) // 2)})
        if len(imports) < MAX_OUTLINE_IMPORTS:
            for pattern in _IMPORT_PATTERNS:
                match = pattern.search(line)
                if match:
                    imports.append(match.group(1).strip()[:160])
                    break
    return {"symbols": symbols, "imports": imports}


def inspect_file(path: Path | str, *, preview_chars: int = 2_000,
                 max_entries: int = MAX_ARCHIVE_ENTRIES, ocr: bool = False) -> dict:
    """Everything an agent needs to choose the right reading tool for a file.

    The result always names the ``kind`` and a ``hint``.  Type-specific keys are
    additive: an image gets dimensions and pixel analysis, an archive gets its
    entry list, a database its tables, and text gets encoding, line count and a
    bounded preview.
    """
    path = Path(path)
    info = classify_file(path)
    stat = path.stat()
    result = {
        "path": path.name,
        "bytes": stat.st_size,
        "mime": info["mime"],
        "kind": info["kind"],
        "language": info["language"],
        "binary": info["binary"],
        "modified": _iso(stat.st_mtime),
        "hint": "",
    }
    kind = info["kind"]
    if kind == "image":
        result.update(analyze_image(path, ocr=ocr))
        result.pop("bytes", None)
        result["bytes"] = stat.st_size
        result["hint"] = ("Image inspected. Use image.inspect with ocr=true for text, "
                          "or vision.analyze with a multimodal endpoint to ask about it.")
        return result
    if kind == "database" or info["mime"] == "application/vnd.sqlite3":
        result.update(_sqlite_info(path, MAX_SQLITE_TABLES))
        result["hint"] = "Use sqlite.query with a SELECT statement to read the tables."
        return result
    if kind == "archive" or info["mime"] in {"application/zip", "application/gzip"}:
        result.update(_archive_info(path, max_entries))
        if result.get("office"):
            result["hint"] = ("This is an Office document. Read the XML parts with "
                              "file.inspect or convert it before reading.")
        else:
            result["hint"] = "Archive contents are listed; nothing was extracted."
        return result
    if info["mime"] == "application/pdf":
        result.update(_pdf_summary(path))
        result["hint"] = ("PDF pages are not rendered by file.read; use shell.exec with a "
                          "PDF text extractor or vision.analyze on a rendered page.")
        return result
    # Text and structured text are the common case.  Read only the prefix the
    # prompt can use: a multi-gigabyte log must not be loaded into memory just
    # to report its first line.
    complete = stat.st_size <= MAX_TEXT_BYTES
    known_head = info.get("_head") or b""
    if stat.st_size <= len(known_head):
        head = known_head
    else:
        try:
            with path.open("rb") as handle:
                head = handle.read(MAX_TEXT_BYTES)
        except OSError as failure:
            result["hint"] = f"Could not read the file: {failure}"
            return result
    text, encoding = _decode_text(head)
    if text is None:
        result["binary"] = True
        result["hint"] = ("Binary file. Use file.search for embedded text or the tool "
                          "that understands this format.")
        result["hex"] = head[:MAX_HEX_BYTES].hex()
        result["hex_bytes"] = min(len(head), MAX_HEX_BYTES)
        return result
    result["encoding"] = encoding
    result["line_count"] = head.count(b"\n") + (1 if head and not head.endswith(b"\n") else 0)
    result["complete"] = complete
    preview = text[:max(0, min(MAX_PREVIEW_CHARS, int(preview_chars or 0)))]
    result["preview"] = preview
    result["preview_chars"] = len(preview)
    result["truncated"] = complete is False or len(text) > len(preview)
    if text.startswith("#!"):
        result["shebang"] = text.splitlines()[0][:200]
    suffix = info["suffix"]
    structured = None
    if suffix in {".json", ".jsonc"} or (text.lstrip()[:1] in {"{", "["} and
                                        info["mime"] == "application/json"):
        structured = _json_summary(text)
    elif suffix in {".csv", ".tsv"} or info["mime"] == "text/csv":
        structured = _csv_summary(text, "\t" if suffix == ".tsv" else "")
    elif suffix == ".toml":
        structured = _toml_summary(text)
    elif suffix in {".yaml", ".yml"}:
        structured = _yaml_summary(text)
    elif suffix in {".html", ".htm"}:
        title = _HTML_TITLE_RE.search(text[:MAX_STRUCTURED_BYTES])
        structured = {"format": "html",
                      "title": _WHITESPACE_RE.sub(" ", title.group(1)).strip()[:200]
                      if title else ""}
    elif suffix in {".xml", ".svg"}:
        root = _XML_ROOT_RE.search(text[:4_096])
        structured = {"format": "xml", "root": root.group(1) if root else ""}
    if structured:
        result["structured"] = structured
    if kind == "source":
        result["hint"] = "Use file.read for the source, then file.edit for a precise change."
    elif structured:
        result["hint"] = ("Structured data detected. Use file.read for the raw text or "
                          "the matching reader (csv.read, sqlite.query).")
    else:
        result["hint"] = "Use file.read for the text, in line ranges."
    return result


def _iso(timestamp: float) -> str:
    from datetime import datetime
    try:
        return datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")
    except (OSError, OverflowError, ValueError):
        return ""


def _is_test_path(relative: str) -> bool:
    parts = relative.lower().split("/")
    if any(part in _TEST_DIRECTORIES for part in parts[:-1]):
        return True
    name = parts[-1]
    return (name.startswith("test_") or name.endswith(("_test.py", "_test.go",
                                                       "_test.rs", "_test.c",
                                                       "_test.cpp", "_test.ts"))
            or name.endswith(_TEST_SUFFIXES)
            or ".test." in name or ".spec." in name)


def _is_source_language(language: str) -> bool:
    return bool(language) and language not in {
        "Markdown", "reStructuredText", "AsciiDoc", "TOML", "YAML", "JSON", "XML",
        "INI", "Config", "Git Config", "Environment", "EditorConfig", "Docker",
        "Dockerfile", "Procfile", "Python Requirements",
    }


def _manifest_dependencies(path: Path, info: dict) -> dict:
    """Read one manifest into a bounded, prompt-friendly record."""
    record = {"path": path.name, "kind": info["kind"], "ecosystem": info["ecosystem"]}
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            text = handle.read(MAX_STRUCTURED_BYTES)
    except OSError:
        return record
    name = path.name.lower()
    try:
        if name == "pyproject.toml":
            record.update(_python_pyproject(text))
        elif name in {"setup.cfg", "setup.py"}:
            record.update(_python_setup(text))
        elif name.startswith("requirements") and name.endswith(".txt"):
            dependencies = []
            for line in text.splitlines()[:MAX_DEPENDENCIES * 2]:
                line = line.strip()
                if not line or line.startswith(("#", "-", "git+", "http")):
                    continue
                name_match = re.match(r"([A-Za-z0-9_.-]+)", line)
                if name_match:
                    dependencies.append(name_match.group(1))
                if len(dependencies) >= MAX_DEPENDENCIES:
                    break
            record["dependencies"] = dependencies
        elif name == "package.json":
            record.update(_node_package(text))
        elif name == "cargo.toml":
            record.update(_cargo_toml(text))
        elif name == "go.mod":
            module = re.search(r"^\s*module\s+(\S+)", text, re.MULTILINE)
            version = re.search(r"^\s*go\s+([0-9.]+)", text, re.MULTILINE)
            record["name"] = module.group(1) if module else ""
            record["go"] = version.group(1) if version else ""
        elif name in {"makefile", "gnumakefile"}:
            record["targets"] = _make_targets(text)
    except (ValueError, TypeError, OSError, RecursionError):
        record["parse_error"] = True
    return record


def _python_pyproject(text: str) -> dict:
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.11+
        return _python_setup(text)
    data = tomllib.loads(text)
    project = data.get("project") if isinstance(data.get("project"), dict) else {}
    tool = data.get("tool") if isinstance(data.get("tool"), dict) else {}
    raw_dependencies = project.get("dependencies")
    dependencies = ([str(item)[:120] for item in raw_dependencies[:MAX_DEPENDENCIES]]
                    if isinstance(raw_dependencies, list) else [])
    scripts = project.get("scripts") if isinstance(project.get("scripts"), dict) else {}
    record = {
        "name": str(project.get("name") or "")[:120],
        "requires_python": str(project.get("requires-python") or "")[:40],
        "dependencies": dependencies,
        "scripts": {str(key)[:60]: str(value)[:200]
                    for key, value in list(scripts.items())[:MAX_SCRIPT_ENTRIES]},
        "pytest": "pytest" in tool or "pytest" in " ".join(dependencies).lower(),
        "ruff": "ruff" in tool or "ruff" in " ".join(dependencies).lower(),
    }
    build = data.get("build-system")
    if isinstance(build, dict):
        record["build_backend"] = str(build.get("build-backend") or "")[:120]
    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        record["extras"] = [str(key)[:40] for key in list(optional)[:12]]
    return record


def _python_setup(text: str) -> dict:
    record = {}
    match = re.search(r"\bname\s*=\s*['\"]([^'\"]+)['\"]", text)
    if match:
        record["name"] = match.group(1)[:120]
    dependencies = re.findall(r"['\"]([A-Za-z0-9_.-]+)\s*(?:[<>=!~;\[].*?)?['\"]",
                              text[:32_768])
    if dependencies:
        record["dependencies"] = dependencies[:MAX_DEPENDENCIES]
    return record


def _node_package(text: str) -> dict:
    data = json.loads(text)
    if not isinstance(data, dict):
        return {}
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}
    dependencies = {}
    for key in ("dependencies", "devDependencies"):
        group = data.get(key)
        if isinstance(group, dict):
            dependencies.update(group)
    known = {
        "react": "react", "next": "next", "vue": "vue", "svelte": "svelte",
        "express": "express", "fastify": "fastify", "jest": "jest",
        "vitest": "vitest", "mocha": "mocha", "typescript": "typescript",
        "eslint": "eslint", "vite": "vite", "webpack": "webpack",
    }
    frameworks = [label for key, label in known.items() if key in dependencies]
    return {
        "name": str(data.get("name") or "")[:120],
        "scripts": {str(key)[:60]: str(value)[:200]
                    for key, value in list(scripts.items())[:MAX_SCRIPT_ENTRIES]},
        "dependencies": [str(key)[:100] for key in list(dependencies)[:MAX_DEPENDENCIES]],
        "frameworks": frameworks[:12],
        "type": str(data.get("type") or "")[:40],
    }


def _cargo_toml(text: str) -> dict:
    try:
        import tomllib
    except ImportError:  # pragma: no cover
        return {}
    data = tomllib.loads(text)
    package = data.get("package") if isinstance(data.get("package"), dict) else {}
    dependencies = data.get("dependencies") if isinstance(data.get("dependencies"), dict) else {}
    return {"name": str(package.get("name") or "")[:120],
            "edition": str(package.get("edition") or "")[:20],
            "dependencies": [str(key)[:100] for key in list(dependencies)[:MAX_DEPENDENCIES]]}


def _make_targets(text: str) -> list[str]:
    targets = []
    for line in text.splitlines()[:4_000]:
        match = re.match(r"^([A-Za-z0-9_.-]+)\s*:(?!=)", line)
        if match and not match.group(1).startswith("."):
            targets.append(match.group(1)[:60])
        if len(targets) >= 40:
            break
    return targets


def _venv_info(folder: Path, root: Path | None = None) -> dict | None:
    """A Python virtual environment rooted at ``folder``, or ``None``.

    ``python`` is the interpreter path relative to ``root`` when the caller
    supplies it, so a venv nested inside a monorepo package produces a command
    that runs from the project root instead of a path that only exists inside
    that package.
    """
    config = folder / "pyvenv.cfg"
    if not config.is_file():
        return None
    base = root if root is not None else folder.parent
    python = None
    for candidate in ("bin/python", "bin/python3", "Scripts/python.exe",
                      "Scripts/python3.exe"):
        path = folder / candidate
        if path.is_file():
            try:
                python = path.relative_to(base).as_posix()
            except ValueError:
                python = path.as_posix()
            break
    version = ""
    try:
        for line in config.read_text(encoding="utf-8", errors="replace").splitlines()[:20]:
            if "=" in line:
                key, value = line.split("=", 1)
                if key.strip().lower() in {"version", "version_info"}:
                    version = value.strip()[:40]
                    break
    except OSError:
        pass
    try:
        display = folder.relative_to(base).as_posix() + "/"
    except ValueError:
        display = folder.name + "/"
    return {"path": display, "python": python, "version": version,
            "kind": "venv"}


_SCAN_NAME_CACHE: dict[str, tuple[str, str]] = {}
_SCAN_SUFFIX_CACHE: dict[str, tuple[str, str]] = {}


def _scan_file_info(name: str, manifest: bool | None = None) -> tuple[str, str]:
    """Language and kind for one scan entry, from its name alone.

    The survey counts files; it does not need their content.  Reading the first
    block of every file cost thousands of opens on a large tree (and often hit
    cold storage) while changing only the ``binary``/``text`` bucket for an
    unknown suffix.  Plain suffixes are cached once; exact special names
    (Dockerfile, requirements files, dotfiles, manifests) are cached by name.
    """
    lower = name.lower()
    cached = _SCAN_NAME_CACHE.get(lower)
    if cached is not None:
        return cached
    if manifest is None:
        manifest = _manifest_info(name) is not None
    dot = lower.rfind(".")
    suffix = lower[dot:] if dot > 0 else ""
    special = _SPECIAL_LANGUAGES.get(lower)
    named = (manifest or special is not None
             or lower.startswith((".env", ".git", ".docker"))
             or lower.endswith((".d.ts", ".d.tsx"))
             or lower.startswith("dockerfile.")
             or (lower.startswith("requirements") and lower.endswith(".txt")))
    if not named:
        cached_suffix = _SCAN_SUFFIX_CACHE.get(suffix)
        if cached_suffix is not None:
            return cached_suffix
        language = LANGUAGES.get(suffix, "")
        if suffix == ".svg":
            kind = "source"
        elif suffix in IMAGE_SUFFIXES:
            kind = "image"
        elif suffix in AUDIO_SUFFIXES:
            kind = "audio"
        elif suffix in VIDEO_SUFFIXES:
            kind = "video"
        elif suffix in FONT_SUFFIXES:
            kind = "font"
        elif suffix in DOCUMENT_SUFFIXES:
            kind = "document"
        elif suffix in ARCHIVE_SUFFIXES:
            kind = "archive"
        elif suffix in DATABASE_SUFFIXES:
            kind = "database"
        elif suffix in DATA_SUFFIXES or suffix == ".csv":
            kind = "data"
        elif suffix in _CONFIG_SUFFIXES:
            kind = "config"
        elif language and language not in _DOC_LANGUAGES:
            kind = "source"
        elif language in _DOC_LANGUAGES:
            kind = "docs"
        elif suffix in {".txt", ".log"} or not suffix:
            kind = "text"
        else:
            kind = "binary"
        result = (language, kind)
        if len(_SCAN_SUFFIX_CACHE) < 512:
            _SCAN_SUFFIX_CACHE[suffix] = result
        return result
    if special is not None:
        language = special
    elif lower.endswith((".d.ts", ".d.tsx")):
        language = "TypeScript"
    elif lower.startswith("dockerfile."):
        language = "Dockerfile"
    elif lower.startswith("requirements") and lower.endswith(".txt"):
        language = "Python Requirements"
    else:
        language = LANGUAGES.get(suffix, "")
    if manifest or lower.startswith((".env", ".git", ".docker")):
        kind = "config"
    elif suffix == ".svg":
        kind = "source"
    elif suffix in IMAGE_SUFFIXES:
        kind = "image"
    elif suffix in AUDIO_SUFFIXES:
        kind = "audio"
    elif suffix in VIDEO_SUFFIXES:
        kind = "video"
    elif suffix in FONT_SUFFIXES:
        kind = "font"
    elif suffix in DOCUMENT_SUFFIXES:
        kind = "document"
    elif suffix in ARCHIVE_SUFFIXES:
        kind = "archive"
    elif suffix in DATABASE_SUFFIXES:
        kind = "database"
    elif suffix in DATA_SUFFIXES or suffix == ".csv":
        kind = "data"
    elif suffix in _CONFIG_SUFFIXES:
        kind = "config"
    elif language and language not in _DOC_LANGUAGES:
        kind = "source"
    elif language in _DOC_LANGUAGES:
        kind = "docs"
    elif suffix in {".txt", ".log"} or not suffix:
        kind = "text"
    else:
        kind = "binary"
    result = (language, kind)
    if len(_SCAN_NAME_CACHE) < 65_536:
        _SCAN_NAME_CACHE[lower] = result
    return result


def _scan_walk(root: Path, max_files: int) -> dict:
    """One bounded walk that records files, languages, manifests and venvs."""
    files: list[str] = []
    tests: list[str] = []
    manifests: list[Path] = []
    venvs: list[dict] = []
    languages: dict[str, dict] = {}
    kinds: dict[str, int] = {}
    direction_counts: dict[str, int] = {"source": 0, "tests": 0}
    total_bytes = 0
    scanned = 0
    directories_seen = 0
    truncated = False
    root_text = str(root)
    # Each stack item carries the relative path of its folder so a file's
    # workspace-relative name is one concatenation instead of a relpath call.
    stack = [(root_text, "")]
    try:
        while stack:
            folder, base = stack.pop()
            if directories_seen >= MAX_SCAN_DIRS:
                truncated = True
                break
            directories_seen += 1
            try:
                with os.scandir(folder) as iterator:
                    entries = list(iterator)
            except OSError:
                continue
            directories = []
            file_entries = []
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        directories.append(entry)
                    elif entry.is_file(follow_symlinks=False):
                        file_entries.append(entry)
                except OSError:
                    continue
            keep = []
            for entry in sorted(directories, key=lambda item: item.name):
                name = entry.name
                if not base and name in RUNTIME_DIRS:
                    continue
                if entry.is_symlink():
                    continue
                if os.path.isfile(os.path.join(entry.path, "pyvenv.cfg")):
                    info = _venv_info(Path(entry.path), root)
                    if info and len(venvs) < MAX_VENVS:
                        venvs.append(info)
                    continue
                if name in IGNORED_DIRS:
                    continue
                relative_base = f"{base}/{name}" if base else name
                keep.append((entry.path, relative_base))
            prefix = f"{base}/" if base else ""
            for entry in sorted(file_entries, key=lambda item: item.name):
                name = entry.name
                if name in _SKIP_SCAN_NAMES:
                    continue
                if scanned >= max_files:
                    truncated = True
                    break
                scanned += 1
                try:
                    size = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
                relative = prefix + name
                total_bytes += size
                manifest = _manifest_info(name)
                language, kind = _scan_file_info(name, manifest=bool(manifest))
                if language:
                    bucket = languages.setdefault(language, {"files": 0, "bytes": 0})
                    bucket["files"] += 1
                    bucket["bytes"] += size
                kinds[kind] = kinds.get(kind, 0) + 1
                if len(files) < MAX_LISTED_FILES:
                    files.append(relative)
                test = _is_test_path(relative)
                if test and len(tests) < MAX_TEST_FILES:
                    tests.append(relative)
                if test:
                    direction_counts["tests"] += 1
                elif _is_source_language(language):
                    direction_counts["source"] += 1
                if manifest and len(manifests) < MAX_MANIFESTS:
                    manifests.append(Path(entry.path))
            if truncated:
                break
            stack.extend(reversed(keep))
    except OSError:
        pass
    return {"files": files, "tests": tests, "manifests": manifests,
            "venvs": venvs, "languages": languages, "kinds": kinds,
            "file_count": scanned, "bytes": total_bytes, "truncated": truncated,
            "source_files": direction_counts["source"],
            "test_files": direction_counts["tests"]}


def _command(kind: str, command: str, source: str) -> dict:
    return {"kind": kind, "command": command[:MAX_COMMAND_CHARS], "source": source[:120]}


def _python_commands(manifests: list[dict], venv: dict | None, root: Path) -> dict:
    commands: dict[str, list[dict]] = {"install": [], "test": [], "lint": [],
                                       "build": [], "run": []}
    by_name = {str(item.get("path") or "").lower(): item for item in manifests}
    has_pyproject = "pyproject.toml" in by_name
    has_setup = any(name in by_name for name in ("setup.py", "setup.cfg"))
    requirements = [item for name, item in by_name.items()
                    if name.startswith("requirements") and name.endswith(".txt")]
    install_requirements = next(
        (item for item in requirements
         if str(item.get("path") or "").lower() == "requirements.txt"),
        requirements[0] if requirements else None,
    )
    pyproject = by_name.get("pyproject.toml", {})
    python = "python3"
    if venv and venv.get("python"):
        path = venv["python"] if str(venv["python"]).startswith(".") \
            else f"./{venv['python']}"
        python = shlex.quote(path)
    if install_requirements:
        commands["install"].append(_command(
            "install", f"{python} -m pip install -r "
                       f"{shlex.quote(install_requirements['path'])}",
            install_requirements["path"]))
    if has_pyproject or has_setup:
        commands["install"].append(_command(
            "install", f"{python} -m pip install -e .", "pyproject.toml"
            if has_pyproject else "setup.py"))
    if pyproject.get("pytest"):
        commands["test"].append(_command("test", f"{python} -m pytest -q", "pytest"))
    elif (root / "tests").is_dir() or (root / "test").is_dir():
        commands["test"].append(_command(
            "test", f"{python} -m unittest discover -s tests -q", "tests/"))
    else:
        commands["test"].append(_command(
            "test", f"{python} -m compileall -q .", "syntax check"))
    if pyproject.get("ruff"):
        commands["lint"].append(_command(
            "lint", f"{python} -m ruff check ." if venv else "ruff check .", "ruff"))
    elif any("flake8" in str(item.get("dependencies") or []) for item in manifests):
        commands["lint"].append(_command("lint", f"{python} -m flake8 .", "flake8"))
    if has_pyproject and pyproject.get("build_backend"):
        commands["build"].append(_command("build", f"{python} -m build", "pyproject.toml"))
    scripts = pyproject.get("scripts") if isinstance(pyproject.get("scripts"), dict) else {}
    for name in list(scripts)[:2]:
        commands["run"].append(_command("run", f"{python} -m {name}", "project script"))
    if (root / "main.py").is_file():
        commands["run"].append(_command("run", f"{python} main.py", "main.py"))
    elif (root / "app.py").is_file():
        commands["run"].append(_command("run", f"{python} app.py", "app.py"))
    return commands


def _node_commands(manifests: list[dict], root: Path) -> dict:
    commands: dict[str, list[dict]] = {"install": [], "test": [], "lint": [],
                                       "build": [], "run": []}
    package = next((item for item in manifests
                    if str(item.get("path") or "").lower() == "package.json"), {})
    if not package:
        return commands
    if (root / "pnpm-lock.yaml").is_file():
        manager, install = "pnpm", "pnpm install --frozen-lockfile"
    elif (root / "yarn.lock").is_file():
        manager, install = "yarn", "yarn install --frozen-lockfile"
    elif (root / "package-lock.json").is_file():
        manager, install = "npm", "npm ci"
    else:
        manager, install = "npm", "npm install"
    commands["install"].append(_command("install", install, manager))
    scripts = package.get("scripts") if isinstance(package.get("scripts"), dict) else {}
    for kind, script in (("test", "test"), ("lint", "lint"), ("build", "build"),
                         ("run", "dev")):
        if script in scripts:
            commands[kind].append(_command(kind, f"{manager} run {script}",
                                           f"package.json scripts.{script}"))
    if not commands["run"] and "start" in scripts:
        commands["run"].append(_command("run", f"{manager} start", "package.json scripts.start"))
    return commands


def _rust_commands(root: Path) -> dict:
    commands: dict[str, list[dict]] = {"install": [], "test": [], "lint": [],
                                       "build": [], "run": []}
    commands["build"].append(_command("build", "cargo build", "Cargo.toml"))
    commands["test"].append(_command("test", "cargo test", "Cargo.toml"))
    commands["lint"].append(_command("lint", "cargo clippy -- -D warnings", "Cargo.toml"))
    return commands


def _go_commands(root: Path) -> dict:
    commands: dict[str, list[dict]] = {"install": [], "test": [], "lint": [],
                                       "build": [], "run": []}
    commands["build"].append(_command("build", "go build ./...", "go.mod"))
    commands["test"].append(_command("test", "go test ./...", "go.mod"))
    return commands


def _make_commands(targets: list[str]) -> dict:
    commands: dict[str, list[dict]] = {"install": [], "test": [], "lint": [],
                                       "build": [], "run": []}
    for kind in ("test", "lint", "build", "run"):
        if kind in targets:
            commands[kind].append(_command(kind, f"make {kind}", "Makefile"))
    return commands


def _merge_commands(*groups: dict) -> dict:
    merged: dict[str, list[dict]] = {"install": [], "test": [], "lint": [],
                                     "build": [], "run": []}
    for group in groups:
        for kind, items in group.items():
            for item in items:
                if item["command"] not in {existing["command"]
                                           for existing in merged.get(kind, [])}:
                    merged[kind].append(item)
    for kind in merged:
        merged[kind] = merged[kind][:MAX_COMMANDS_PER_KIND]
    return merged


def scan_project(root: Path | str, *, max_files: int = MAX_SCAN_FILES) -> dict:
    """A bounded survey of a repository: languages, manifests, checks, venvs.

    The result is prompt-friendly and comprehensive enough to plan a large
    coding task: ``languages``, ``manifests`` (parsed), ``commands`` (install,
    test, lint, build, run), ``venvs``, ``packages`` (monorepo roots),
    ``entry_points``, ``tests`` and a flat ``files`` list for associating a
    changed file with its tests.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")
    scanned = _scan_walk(root, max(1, min(MAX_SCAN_FILES, int(max_files or 0))))
    manifests = []
    for path in scanned["manifests"]:
        info = _manifest_info(path.name)
        if info is None:
            continue
        record = _manifest_dependencies(path, info)
        try:
            record["path"] = path.relative_to(root).as_posix()
        except ValueError:
            pass
        manifests.append(record)
    # Package roots inside a monorepo: any manifest that is not at the top level.
    packages = []
    for path in scanned["manifests"]:
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            continue
        if "/" not in relative:
            continue
        package_root = relative.rsplit("/", 1)[0]
        if package_root.count("/") > 2 or len(packages) >= MAX_PACKAGES:
            continue
        if package_root not in {item["path"] for item in packages}:
            packages.append({"path": package_root + "/", "manifest": relative})
    entry_points = []
    for name in ("main.py", "app.py", "manage.py", "wsgi.py", "asgi.py", "__main__.py",
                 "src/main.py", "src/index.js", "src/index.ts", "index.js", "index.ts",
                 "cmd/main.go", "src/main.rs", "main.go", "main.rs"):
        if (root / name).is_file():
            entry_points.append(name)
    for item in manifests:
        scripts = item.get("scripts")
        if isinstance(scripts, dict):
            entry_points.extend(
                f"{item['path']}: {name} -> {value}"[:240]
                for name, value in list(scripts.items())[:3])
    entry_points = entry_points[:MAX_ENTRY_POINTS]
    venv = scanned["venvs"][0] if scanned["venvs"] else None
    python_project = (any(item["kind"] == "python" for item in manifests)
                      or "Python" in scanned["languages"])
    commands = _merge_commands(
        _python_commands(manifests, venv, root) if python_project else {},
        _node_commands(manifests, root),
        _rust_commands(root) if (root / "Cargo.toml").is_file() else {},
        _go_commands(root) if (root / "go.mod").is_file() else {},
        _make_commands(next((item.get("targets") or [] for item in manifests
                             if "/" not in str(item.get("path") or "")
                             and str(item.get("path") or "").lower()
                             in {"makefile", "gnumakefile"}), [])),
    )
    languages = [
        {"name": name, **stats}
        for name, stats in sorted(scanned["languages"].items(),
                                  key=lambda item: (-item[1]["files"], item[0]))
        [:MAX_LANGUAGES]
    ]
    tests_by_framework = []
    for item in manifests:
        if item.get("pytest"):
            tests_by_framework.append("pytest")
        if (root / "Cargo.toml").is_file():
            tests_by_framework.append("cargo test")
        if (root / "go.mod").is_file():
            tests_by_framework.append("go test")
        scripts = item.get("scripts") if isinstance(item.get("scripts"), dict) else {}
        if "test" in scripts:
            tests_by_framework.append(item.get("ecosystem") or "npm")
    result = {
        "root": root.name,
        "file_count": scanned["file_count"],
        "bytes": scanned["bytes"],
        "truncated": scanned["truncated"],
        "languages": languages,
        "kinds": dict(sorted(scanned["kinds"].items())),
        "manifests": manifests[:MAX_MANIFESTS],
        "commands": commands,
        "test_frameworks": sorted(set(tests_by_framework))[:8],
        "tests": scanned["tests"],
        "files": scanned["files"],
        "entry_points": entry_points,
        "packages": packages,
        "venvs": scanned["venvs"],
        "toolchains": _toolchains(),
        "source_files": scanned["source_files"],
        "test_files": scanned["test_files"],
    }
    result["summary"] = project_briefing(result, limit=2_000)
    return result


_TOOLCHAIN_CACHE: tuple[tuple[str, object], dict[str, list[str]]] | None = None


def _toolchains() -> dict:
    """Which common host tools are on PATH (a property of the machine, not the repo)."""
    global _TOOLCHAIN_CACHE
    key = (os.environ.get("PATH", ""), shutil.which)
    cached = _TOOLCHAIN_CACHE
    if cached is not None and cached[0] == key:
        return {family: list(names) for family, names in cached[1].items()}
    found: dict[str, list[str]] = {}
    for name, family in TOOLCHAINS:
        if shutil.which(name):
            found.setdefault(family, []).append(name)
    _TOOLCHAIN_CACHE = (key, found)
    return {family: list(names) for family, names in found.items()}


def project_briefing(scan: dict, limit: int = MAX_PROMPT_CHARS) -> str:
    """A compact survey for a planning prompt."""
    if not isinstance(scan, dict) or not scan:
        return ""
    lines = []
    languages = scan.get("languages") or []
    if languages:
        lines.append("Languages: " + ", ".join(
            f"{item['name']} ({item['files']} files)" for item in languages[:8]))
    manifests = scan.get("manifests") or []
    if manifests:
        lines.append("Manifests: " + ", ".join(
            item["path"] + (f" ({item['kind']})" if item.get("kind") else "")
            for item in manifests[:8]))
    commands = scan.get("commands") or {}
    checks = []
    for kind in ("test", "lint", "build"):
        for item in (commands.get(kind) or [])[:2]:
            checks.append(f"{kind}: {item['command']}")
    if checks:
        lines.append("Checks: " + "; ".join(checks[:6]))
    tests = scan.get("tests") or []
    if tests:
        lines.append("Test files: " + ", ".join(tests[:8])
                     + (f" (+{len(tests) - 8} more)" if len(tests) > 8 else ""))
    venvs = scan.get("venvs") or []
    if venvs:
        lines.append("Virtual environments: " + ", ".join(
            f"{item['path']} {item.get('version') or ''}".strip() for item in venvs[:3]))
    packages = scan.get("packages") or []
    if packages:
        lines.append("Packages: " + ", ".join(item["path"] for item in packages[:8]))
    entries = scan.get("entry_points") or []
    if entries:
        lines.append("Entry points: " + ", ".join(entries[:8]))
    if scan.get("truncated"):
        lines.append("Note: the scan reached its file limit; some files were not inspected.")
    return ("\n".join(lines) or "No project files were found.")[
        :max(200, int(limit or MAX_PROMPT_CHARS))]


def verification_commands(scan: dict, limit: int = 3) -> list[dict]:
    """The checks worth running after an edit, ordered test → lint → build.

    Availability on this machine is a separate filter; use
    :func:`available_verification_commands` before running them.
    """
    if not isinstance(scan, dict):
        return []
    commands = scan.get("commands") if isinstance(scan.get("commands"), dict) else {}
    selected = []
    for kind in ("test", "lint", "build"):
        for item in commands.get(kind) or []:
            if not isinstance(item, dict):
                continue
            command = str(item.get("command") or "").strip()
            if command and command not in {entry["command"] for entry in selected}:
                selected.append({"command": command[:MAX_COMMAND_CHARS], "kind": kind,
                                 "source": str(item.get("source") or "")[:120]})
            if len(selected) >= max(1, int(limit or 3)):
                return selected
    return selected


def command_available(command: str, root: Path | str) -> bool:
    """Whether the head of a suggested command resolves in or outside the project."""
    try:
        parts = shlex.split(str(command or ""))
    except ValueError:
        return False
    if not parts:
        return False
    head = parts[0]
    if "/" in head or "\\" in head:
        relative = head[2:] if head.startswith("./") else head.lstrip("/\\")
        candidate = Path(root) / relative
        return candidate.is_file() and os.access(candidate, os.X_OK)
    return shutil.which(head) is not None


def available_verification_commands(scan: dict, root: Path | str,
                                    limit: int = 3) -> list[dict]:
    """``verification_commands`` filtered to commands this machine can run now."""
    return [item for item in verification_commands(scan, limit * 2)
            if command_available(item["command"], root)][:max(1, int(limit or 3))]


def clean_relative_path(value) -> str:
    """A workspace-relative path with backslashes and ``./`` noise removed.

    A leading dot is part of the name: ``.env`` must not become ``env`` and
    ``.github/workflows/ci.yml`` must keep its dot-directory.
    """
    text = str(value or "").replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def associated_tests(path: str, files, limit: int = 4) -> list[str]:
    """Likely test files for a changed path, from the project's file list."""
    target = clean_relative_path(path)
    if not target or not files:
        return []
    stem = Path(target).stem
    suffix = Path(target).suffix
    parent = Path(target).parent.as_posix()
    parent = "" if parent == "." else parent
    candidates = []
    direct = {
        f"tests/test_{stem}.py", f"test/test_{stem}.py", f"tests/{parent}/test_{stem}.py",
        f"{parent}/test_{stem}.py" if parent else f"test_{stem}.py",
        f"{parent}/{stem}_test.py" if parent else f"{stem}_test.py",
        f"{parent}/{stem}.test{suffix}" if parent else f"{stem}.test{suffix}",
        f"{parent}/{stem}.spec{suffix}" if parent else f"{stem}.spec{suffix}",
        f"{parent}/__tests__/{stem}.test{suffix}" if parent
        else f"__tests__/{stem}.test{suffix}",
        f"tests/{parent}/{stem}.test{suffix}" if parent else f"tests/{stem}.test{suffix}",
        f"{parent}/{stem}_test.go" if parent else f"{stem}_test.go",
        f"tests/{stem}.rs",
    }
    normalised = {clean_relative_path(item) for item in files}
    for candidate in direct:
        if candidate in normalised and candidate not in candidates:
            candidates.append(candidate)
    if len(candidates) < limit:
        wanted = f"test_{stem}".lower()
        for item in sorted(normalised):
            lowered = item.lower()
            if lowered == target.lower():
                continue
            if wanted in lowered and _is_test_path(item) and item not in candidates:
                candidates.append(item)
            if len(candidates) >= limit:
                break
    return candidates[:max(1, int(limit or 4))]


__all__ = [
    "IGNORED_DIRS", "LANGUAGES", "MANIFEST_INFO", "MAX_OUTLINE_SYMBOLS",
    "RUNTIME_DIRS",
    "analyze_image", "associated_tests", "available_verification_commands",
    "classify_file", "clean_relative_path", "closest_blocks", "command_available",
    "file_language", "file_sha256", "human_size", "image_dimensions",
    "inspect_file", "ocr_image", "outline_file", "project_briefing", "scan_project",
    "text_encoding", "verification_commands",
]
