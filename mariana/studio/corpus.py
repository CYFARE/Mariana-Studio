"""Corpus ingestion: turn a folder (or one file) of documents into training text.

``inspect_folder`` summarises what would be read; ``prepare_corpus`` extracts
the text into one UTF-8 file under ``trained-model/`` and reports per-file skip
reasons.  Generated ``gui-corpus-*`` artifacts are never re-ingested.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import uuid
from functools import partial
from html.parser import HTMLParser
from itertools import islice
from pathlib import Path

from ..parallel import map_ordered, parallel_mode

SKIPPED_DIRECTORIES = {
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", "node_modules",
    "venv", ".venv", "dist", "build", "agent-workspace",
}
MARKUP_EXTENSIONS = {".html", ".htm", ".xhtml", ".xml", ".svg", ".rss", ".atom"}
JSON_EXTENSIONS = {".json", ".jsonl", ".ndjson"}
PARQUET_EXTENSIONS = {".parquet", ".pq"}
CORPUS_PREFIX = "gui-corpus-"
# Bound one extraction batch by files and bytes: large files stay serial so a
# worker never has to hold a whole folder in memory or copy it over a pipe.
CORPUS_BATCH_FILES = 64
CORPUS_BATCH_BYTES = 32 * 1024 * 1024
# The probe is CPU-bound but cheap per file; the process pool only pays off on
# a very large folder, while threads are useful much earlier on the nogil lane.
CORPUS_INSPECT_THREAD_FILES = 128
CORPUS_INSPECT_PROCESS_FILES = 2000
CORPUS_INSPECT_CHUNK_FILES = 10_000
CORPUS_EXTRACT_THREAD_FILES = 8
CORPUS_EXTRACT_PROCESS_FILES = 512


def _parquet_available():
    try:
        return importlib.util.find_spec("pyarrow") is not None
    except ModuleNotFoundError:
        return False


def _is_parquet(path: Path):
    if path.suffix.lower() not in PARQUET_EXTENSIONS:
        return False
    try:
        with path.open("rb") as handle:
            if handle.read(4) != b"PAR1":
                return False
            handle.seek(-4, os.SEEK_END)
            return handle.read(4) == b"PAR1"
    except OSError:
        return False


def _decode(data: bytes):
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return data.decode("utf-32")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    sample = data[:8192]
    if b"\x00" in sample:
        return None
    controls = sum(byte < 32 and byte not in (9, 10, 13) for byte in sample)
    if sample and controls / len(sample) > 0.02:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("cp1252")
        except UnicodeDecodeError:
            return None


def _looks_text(path: Path):
    try:
        with path.open("rb") as handle:
            sample = handle.read(8192)
        if not sample:
            return True
        return _decode(sample) is not None
    except OSError:
        return False


def _is_generated(name: str) -> bool:
    return name.startswith(CORPUS_PREFIX) and name.endswith((".txt", ".tmp"))


def _extract_corpus_file(path_text: str, mode: str) -> tuple[str, str]:
    """Read and extract one ordinary file in a worker.

    Returns ``("text", value)`` or ``("skip", reason)``.  Streaming JSONL and
    Parquet never reach this function because their output is written as rows
    are parsed, which keeps the corpus file bounded.
    """
    path = Path(path_text)
    try:
        data = path.read_bytes()
    except OSError:
        data = None
    text = _decode(data) if data is not None else None
    if text is None:
        return "skip", "Binary or undecodable content"
    text = extract_text(path, text, mode).strip()
    if not text:
        return "skip", "No extractable text"
    return "text", text


def iter_corpus_files(folder: Path):
    """Yield the readable candidates under ``folder`` (or ``folder`` itself if it is a file)."""
    if folder.is_file():
        if not _is_generated(folder.name):
            yield folder
        return
    for base, directories, files in os.walk(folder, followlinks=False):
        directories[:] = sorted(
            name for name in directories if name not in SKIPPED_DIRECTORIES
        )
        for name in sorted(files):
            if _is_generated(name):
                continue
            path = Path(base) / name
            if not path.is_symlink() and path.is_file():
                yield path


def _display_root(source: Path) -> Path:
    """The directory that skip reports and fingerprints are relative to."""
    return source.parent if source.is_file() else source


def _probe_corpus_file(path_text: str, parquet_ok: bool) -> tuple[str, str, int, int]:
    """Classify one candidate without touching shared state (thread/process safe)."""
    path = Path(path_text)
    extension = path.suffix.lower()
    if extension in PARQUET_EXTENSIONS:
        if not _is_parquet(path):
            return "skip", "Invalid Parquet header or footer", 0, 0
        if not parquet_ok:
            return "skip", "Parquet support requires pyarrow", 0, 0
    elif not _looks_text(path):
        return "skip", "Binary or undecodable content", 0, 0
    stat = path.stat()
    return "ok", extension or "(no extension)", stat.st_size, stat.st_mtime_ns


def inspect_folder(folder):
    """Summarise the readable text under a folder, or in a single file."""
    source = Path(folder).expanduser().resolve()
    if not str(folder).strip() or not (source.is_dir() or source.is_file()):
        raise ValueError(f"Corpus folder does not exist: {source}")
    folder = _display_root(source)
    files, skipped, total_bytes, formats = 0, 0, 0, {}
    skipped_files, skipped_reasons = [], {}
    fingerprint = hashlib.sha256()
    # One probe for the whole scan instead of one per Parquet file.
    parquet_ok = _parquet_available()
    # Workers decode an 8 KB prefix in Python, so this is CPU-bound: threads
    # win on the nogil lane, while the GIL lane only pays for a process pool on
    # a folder large enough to amortise its start-up.  Chunks bound memory and
    # keep one pool alive long enough to pay for itself.
    lane = parallel_mode(cpu_bound=True)
    min_items = (CORPUS_INSPECT_PROCESS_FILES if lane == "processes"
                 else CORPUS_INSPECT_THREAD_FILES)

    def skip(path, reason):
        nonlocal skipped
        skipped += 1
        skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
        if len(skipped_files) < 100:
            skipped_files.append({"path": str(path.relative_to(folder)), "reason": reason})

    remaining = iter(iter_corpus_files(source))
    while True:
        paths = list(islice(remaining, CORPUS_INSPECT_CHUNK_FILES))
        if not paths:
            break
        outcomes = map_ordered(
            partial(_probe_corpus_file, parquet_ok=parquet_ok), paths,
            cpu_bound=True, min_items=min_items,
        )
        for path, outcome in zip(paths, outcomes):
            if outcome[0] == "skip":
                skip(path, outcome[1])
                continue
            _, extension, size, modified = outcome
            files += 1
            total_bytes += size
            fingerprint.update(f"{path.relative_to(folder)}:{size}:{modified}".encode())
            formats[extension] = formats.get(extension, 0) + 1
    return {
        "path": str(source), "source": "file" if source.is_file() else "folder",
        "files": files, "skipped": skipped,
        "bytes": total_bytes, "signature": fingerprint.hexdigest()[:20],
        "formats": sorted(formats.items(), key=lambda item: -item[1])[:8],
        "skipped_files": skipped_files, "skipped_reasons": sorted(skipped_reasons.items()),
    }


class _TextMarkupParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


def _json_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _json_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _json_strings(child)


def extract_text(path: Path, text: str, mode="smart"):
    if mode == "raw":
        return text
    extension = path.suffix.lower()
    try:
        if extension == ".json":
            value = json.loads(text)
            extracted = "\n".join(_json_strings(value))
            return extracted if extracted.strip() else text
        if extension in {".jsonl", ".ndjson"}:
            rows = []
            for line in text.splitlines():
                if line.strip():
                    rows.extend(_json_strings(json.loads(line)))
            return "\n".join(rows) if rows else text
        if extension in MARKUP_EXTENSIONS:
            parser = _TextMarkupParser()
            parser.feed(text)
            return "\n".join(parser.parts) if parser.parts else text
    except (ValueError, TypeError):
        return text
    return text


def _stream_jsonl(path, output):
    written, lengths = 0, []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                parts = list(_json_strings(json.loads(line)))
                text = "\n".join(parts) if parts else line
            except (ValueError, TypeError):
                text = line
            text = text.strip()
            if not text:
                continue
            size = len(text.encode("utf-8")) + 2
            output.write(text + "\n")
            written += size - 1
            lengths.append(size)
    if written:
        output.write("\n")
        written += 1
    return written, lengths


def _parquet_row_text(row, mode):
    if mode == "raw":
        return json.dumps(row, ensure_ascii=False, default=str)
    parts = list(_json_strings(row))
    return "\n".join(parts) if parts else json.dumps(row, ensure_ascii=False, default=str)


def _stream_parquet(path, output, mode):
    import pyarrow.parquet as pq

    written, lengths = 0, []
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                text = _parquet_row_text(row, mode).strip()
                if not text:
                    continue
                size = len(text.encode("utf-8")) + 2
                output.write(text + "\n")
                written += size - 1
                lengths.append(size)
    if written:
        output.write("\n")
        written += 1
    return written, lengths


def prepare_corpus(folder, trained_model_dir: Path, mode="smart"):
    if mode not in {"smart", "raw"}:
        raise ValueError("Corpus mode must be smart or raw")
    summary = inspect_folder(folder)
    source = Path(summary["path"])
    folder = _display_root(source)
    digest = hashlib.sha256(f"{source}\0{mode}".encode()).hexdigest()[:16]
    destination = Path(trained_model_dir) / f"{CORPUS_PREFIX}{digest}.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.tmp")
    files, skipped, output_bytes = 0, 0, 0
    lengths, skipped_files, skipped_reasons = [], [], {}

    def skip(path, reason):
        nonlocal skipped
        skipped += 1
        skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
        if len(skipped_files) < 100:
            skipped_files.append({"path": str(path.relative_to(folder)), "reason": reason})

    def write_result(text):
        nonlocal files, output_bytes
        output.write(text)
        output.write("\n\n")
        files += 1
        size = len(text.encode("utf-8")) + 2
        output_bytes += size
        lengths.append(size)

    batch: list[Path] = []
    batch_bytes = 0
    extraction_min_items = (CORPUS_EXTRACT_PROCESS_FILES
                            if parallel_mode(cpu_bound=True) == "processes"
                            else CORPUS_EXTRACT_THREAD_FILES)

    def flush_batch():
        """Extract the collected files in parallel, then write in input order."""
        nonlocal batch, batch_bytes
        if not batch:
            return
        outcomes = map_ordered(
            partial(_extract_corpus_file, mode=mode),
            [str(path) for path in batch],
            min_items=extraction_min_items,
        )
        for path, outcome in zip(batch, outcomes):
            if outcome[0] == "skip":
                skip(path, outcome[1])
            else:
                write_result(outcome[1])
        batch, batch_bytes = [], 0

    parquet_ok = _parquet_available()
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for path in iter_corpus_files(source):
            extension = path.suffix.lower()
            if extension in PARQUET_EXTENSIONS:
                flush_batch()
                if not _is_parquet(path):
                    skip(path, "Invalid Parquet header or footer")
                    continue
                if not parquet_ok:
                    skip(path, "Parquet support requires pyarrow")
                    continue
                try:
                    written, row_lengths = _stream_parquet(path, output, mode)
                except MemoryError:
                    raise
                except Exception as error:
                    skip(path, f"Parquet read failed: {error}")
                    continue
                if not written:
                    skip(path, "No extractable text rows")
                    continue
                files += 1
                output_bytes += written
                lengths.extend(row_lengths)
                continue
            if mode == "smart" and extension in {".jsonl", ".ndjson"} and _looks_text(path):
                flush_batch()
                try:
                    written, row_lengths = _stream_jsonl(path, output)
                except (OSError, UnicodeError):
                    written, row_lengths = 0, []
                if written:
                    files += 1
                    output_bytes += written
                    lengths.extend(row_lengths)
                    continue
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            if batch and (len(batch) >= CORPUS_BATCH_FILES
                          or batch_bytes + size > CORPUS_BATCH_BYTES):
                flush_batch()
            if size > CORPUS_BATCH_BYTES:
                # A single huge document stays serial so the batch never has to
                # hold several copies of it in memory or across a process pipe.
                outcome = _extract_corpus_file(str(path), mode)
                if outcome[0] == "skip":
                    skip(path, outcome[1])
                else:
                    write_result(outcome[1])
                continue
            batch.append(path)
            batch_bytes += size
        flush_batch()
    if not files:
        temporary.unlink(missing_ok=True)
        raise ValueError("No readable text files were found in this folder")
    os.replace(temporary, destination)
    lengths.sort()
    summary.update({
        "output": str(destination), "files": files, "skipped": skipped,
        "output_bytes": output_bytes, "mode": mode, "documents": len(lengths),
        "median_document_bytes": lengths[len(lengths) // 2] if lengths else 0,
        "p90_document_bytes": lengths[min(len(lengths) - 1, int(len(lengths) * 0.9))] if lengths else 0,
        "skipped_files": skipped_files, "skipped_reasons": sorted(skipped_reasons.items()),
    })
    return summary
