"""High-throughput transfers: parallel ranges, verification and help-derived tools."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mariana.agents import transfer

PAYLOAD = bytes(range(256)) * 8_192  # 2 MiB, so the parallel path has four ranges


class _Handler(BaseHTTPRequestHandler):
    supports_ranges = True

    def log_message(self, *_args):  # keep the test output quiet
        pass

    def _send_body(self, body: bytes, status: int = 200, headers=None):
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(PAYLOAD)))
        self.send_header("Content-Type", "application/octet-stream")
        if self.supports_ranges:
            self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        header = self.headers.get("Range") or ""
        if self.supports_ranges and header.startswith("bytes="):
            start_text, _, end_text = header[6:].partition("-")
            start = int(start_text or 0)
            end = int(end_text) if end_text else len(PAYLOAD) - 1
            end = min(end, len(PAYLOAD) - 1)
            body = PAYLOAD[start:end + 1]
            self._send_body(body, 206, {
                "Content-Range": f"bytes {start}-{end}/{len(PAYLOAD)}",
                "Accept-Ranges": "bytes",
            })
            return
        self._send_body(PAYLOAD)


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/file.bin"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_probe_reports_size_and_range_support(server):
    info = transfer.probe(server)
    assert info["total"] == len(PAYLOAD)
    assert info["ranges"] is True
    assert info["filename"] == "file.bin"


def test_a_parallel_download_reassembles_and_verifies(server, tmp_path: Path):
    destination = tmp_path / "payload.bin"
    digest = hashlib.sha256(PAYLOAD).hexdigest()
    result = transfer.download(
        server, destination, connections=4, expected_bytes=len(PAYLOAD),
        sha256=digest, allow_external=False, timeout=30,
    )
    assert result["tool"] == "builtin"
    assert result["connections"] >= 2
    assert result["parallel"] is True
    assert result["native"] is False
    assert result["platform"]
    assert result["verified"] is True
    assert destination.read_bytes() == PAYLOAD
    assert not destination.with_name(destination.name + ".part").exists()
    assert not destination.with_name(destination.name + ".part.json").exists()


def test_a_server_without_ranges_uses_one_stream(tmp_path: Path):
    class SingleHandler(_Handler):
        supports_ranges = False

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), SingleHandler)
    thread = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/file.bin"
        destination = tmp_path / "single.bin"
        result = transfer.download(url, destination, connections=4,
                                   allow_external=False, timeout=30)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    assert result["tool"] == "builtin"
    assert result["connections"] == 1
    assert destination.read_bytes() == PAYLOAD


def test_a_checksum_mismatch_removes_the_file(server, tmp_path: Path):
    destination = tmp_path / "bad.bin"
    with pytest.raises(transfer.TransferError, match="SHA-256"):
        transfer.download(server, destination, connections=2,
                          sha256="0" * 64, allow_external=False, timeout=30)
    assert not destination.exists()


def test_a_directory_destination_uses_the_server_name(server, tmp_path: Path):
    result = transfer.download(server, str(tmp_path) + "/", connections=2,
                               allow_external=False, timeout=30)
    assert Path(result["path"]) == tmp_path / "file.bin"
    assert Path(result["path"]).read_bytes() == PAYLOAD


def test_probe_only_writes_nothing(server, tmp_path: Path):
    destination = tmp_path / "probe.bin"
    result = transfer.download(server, destination, probe_only=True,
                               connections=4, allow_external=False, timeout=30)
    assert result["tool"] == "builtin"
    assert result["ranges"] is True
    assert result["command"] == []
    assert not destination.exists()

    existing = tmp_path / "keep.bin"
    existing.write_bytes(b"keep")
    transfer.download(server, existing, probe_only=True, overwrite=True,
                      connections=2, allow_external=False, timeout=30)
    assert existing.read_bytes() == b"keep"

    nested = tmp_path / "missing" / "nested" / "file.bin"
    transfer.download(server, nested, probe_only=True,
                      connections=2, allow_external=False, timeout=30)
    assert not nested.parent.exists()


def test_aria2_command_uses_only_documented_flags():
    flags = {
        "long": ["--continue", "--dir", "--out", "--split",
                 "--max-connection-per-server", "--min-split-size",
                 "--file-allocation", "--header"],
        "short": [],
    }
    command = transfer._aria2_command(
        "/bin/aria2c", flags, url="https://example.test/file",
        directory=Path("/tmp"), filename="file", connections=6,
        headers={"X-Test": "yes"},
    )
    assert command[:2] == ["/bin/aria2c", "--continue=true"]
    assert "--max-connection-per-server=6" in command
    assert "--split=6" in command
    assert "--header=X-Test: yes" in command
    assert command[-1] == "https://example.test/file"


def test_aria2_command_refuses_when_help_lacks_parallel_flags():
    flags = {"long": ["--dir", "--out"], "short": []}
    assert transfer._aria2_command(
        "/bin/aria2c", flags, url="https://example.test/file",
        directory=Path("/tmp"), filename="file", connections=4,
    ) is None


def test_axel_command_uses_num_connections_and_output():
    flags = {"long": ["--num-connections", "--output"], "short": ["n", "o", "q"]}
    command = transfer._axel_command(
        "/bin/axel", flags, url="https://example.test/file",
        directory=Path("/tmp"), filename="file", connections=8,
    )
    assert command[:6] == ["/bin/axel", "-n", "8", "-o", "file", "-q"]
    assert command[-1] == "https://example.test/file"


def test_sensitive_headers_keep_a_transfer_on_the_builtin_path():
    plan = transfer.choose_tool(
        url="https://example.test/file", directory=Path("/tmp"), filename="file",
        connections=4, headers={"Authorization": "Bearer secret"},
        tool="aria2c", allow_external=True, binary="/bin/aria2c",
    )
    assert plan is None


def test_filenames_cannot_escape_the_destination(tmp_path: Path):
    assert transfer.safe_filename("../../etc/passwd") == "passwd"
    assert transfer.suggest_filename("https://example.test/a/b.bin") == "b.bin"
    assert transfer.suggest_filename("https://example.test/") == "download.bin"
    disposition = {"Content-Disposition": 'attachment; filename="report final.pdf"'}
    assert transfer.suggest_filename("https://example.test/x", disposition) == "report final.pdf"


def test_headers_with_control_characters_are_rejected():
    with pytest.raises(transfer.TransferError, match="invalid character"):
        transfer.clean_headers({"X-Test": "one\r\nInjected: yes"})


def test_help_flags_come_from_the_binary_and_shape_the_command(tmp_path: Path):
    binary = tmp_path / "aria2c"
    binary.write_text(
        "#!/bin/sh\n"
        "cat <<'EOF'\n"
        " --split=N              split the file\n"
        " --max-connection-per-server=N  connections per server\n"
        " --dir=DIR --out=FILE --file-allocation=none\n"
        "EOF\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    flags = transfer.help_flags(binary)
    assert "--split" in flags["long"]
    plan = transfer.build_command(
        "aria2c", url="https://example.test/file", directory=tmp_path,
        filename="file.bin", connections=5, binary=str(binary),
    )
    assert "--split=5" in plan["command"]
    assert "--max-connection-per-server=5" in plan["command"]
    assert "--file-allocation=none" in plan["command"]
    assert plan["command"][-1] == "https://example.test/file"


def _fake_tool(folder: Path, name: str, help_text: str = "") -> Path:
    path = folder / name
    if help_text:
        path.write_text(
            "#!/bin/sh\n"
            "cat <<'EOF'\n" + help_text + "\nEOF\n",
            encoding="utf-8",
        )
    else:
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_installed_tools_are_platform_aware(tmp_path: Path):
    for name in ("aria2c", "curl", "powershell", "certutil", "bitsadmin"):
        _fake_tool(tmp_path, name)
    linux = {item["name"] for item in
             transfer.installed_tools(path=str(tmp_path), platform_name="linux")}
    assert {"aria2c", "curl", "powershell"} <= linux
    assert "bits" not in linux and "certutil" not in linux and "bitsadmin" not in linux

    windows = {item["name"] for item in
               transfer.installed_tools(path=str(tmp_path), platform_name="win32")}
    assert {"aria2c", "curl", "powershell", "bits", "certutil", "bitsadmin"} <= windows


def test_curl_and_wget_commands_use_documented_options(tmp_path: Path):
    curl_flags = {
        "long": ["--location", "--fail", "--silent", "--show-error", "--retry",
                 "--connect-timeout", "--continue-at", "--output", "--header"],
        "short": ["o"],
    }
    curl = transfer._curl_command(
        "curl", curl_flags, url="https://example.test/f", directory=tmp_path,
        filename="f.bin", connections=4, headers={"X-Test": "yes"}, resume=True)
    assert "--location" in curl and "--continue-at" in curl
    assert curl[curl.index("--continue-at") + 1] == "-"
    assert "--header=X-Test: yes" in curl
    assert curl[curl.index("--output") + 1] == "f.bin"
    assert curl[-1] == "https://example.test/f"

    wget_flags = {
        "long": ["--output-document", "--continue", "--tries", "--timeout",
                 "--quiet", "--header"],
        "short": ["O", "c", "q"],
    }
    wget = transfer._wget_command(
        "wget", wget_flags, url="https://example.test/f", directory=tmp_path,
        filename="f.bin", connections=4, headers={"X-Test": "yes"}, resume=True)
    assert "--continue" in wget and "--tries" in wget and "--timeout" in wget
    assert "--header=X-Test: yes" in wget
    assert wget[wget.index("--output-document") + 1] == "f.bin"
    assert wget[-1] == "https://example.test/f"


def test_lftp_pget_command_is_quoted_and_parallel(tmp_path: Path):
    flags = {"short": ["n", "o", "c"], "long": []}
    command = transfer._lftp_command(
        "lftp", flags, url='https://example.test/a?b=1&c="x"', directory=tmp_path,
        filename="file name.bin", connections=6, resume=True)
    assert command[0] == "lftp" and command[1] == "-c"
    script = command[2]
    assert script.startswith("pget -n 6 -c")
    assert '"file name.bin"' in script
    assert '\\"x\\"' in script


def test_windows_native_command_builders(tmp_path: Path):
    destination = tmp_path / "file.bin"
    bits = transfer._bits_command(
        "powershell", {"parameters": ["Source", "Destination", "TransferType",
                                      "Priority"]},
        destination=destination, platform_name="win32")
    assert bits is not None
    assert bits["command"][0] == "powershell"
    assert "Start-BitsTransfer" in bits["command"][-1]
    assert bits["environment"]["MARIANA_DL_DEST"] == str(destination)

    iwr = transfer._powershell_command(
        "powershell", {"parameters": ["Uri", "OutFile", "UseBasicParsing"]},
        destination=destination, platform_name="win32")
    assert iwr is not None
    assert "Invoke-WebRequest" in iwr["command"][-1]
    assert "-UseBasicParsing" in iwr["command"][-1]

    bitsadmin = transfer._bitsadmin_command(
        "bitsadmin", {"switches": ["transfer", "download", "priority"]},
        url="https://example.test/f", destination=destination)
    assert bitsadmin[:4] == ["bitsadmin", "/transfer", "MarianaTransfer", "/download"]
    assert bitsadmin[-2:] == ["https://example.test/f", str(destination)]

    certutil = transfer._certutil_command(
        "certutil", {"switches": ["urlcache", "split"], "short": ["f"]},
        url="https://example.test/f", destination=destination)
    assert certutil == ["certutil", "-urlcache", "-split", "-f",
                        "https://example.test/f", str(destination)]


def test_windows_help_parses_cmdlet_parameters(tmp_path: Path):
    binary = _fake_tool(
        tmp_path, "powershell",
        "Start-BitsTransfer [-Source] <String[]> [-Destination] <String> "
        "[-TransferType <TransferType>] [-Priority <Priority>]",
    )
    flags = transfer.help_flags(binary, name="bits")
    assert {"Source", "Destination", "TransferType", "Priority"} <= set(
        flags["parameters"])


def test_auto_prefers_a_parallel_tool_and_falls_back_to_builtin(monkeypatch):
    seen = []

    def build(name, **kwargs):
        seen.append(name)
        return {"tool": name, "parallel": True, "native": False}

    monkeypatch.setattr(transfer, "build_command", build)
    monkeypatch.setattr(transfer, "installed_tools", lambda **kwargs: [
        {"name": "bits", "path": "/bits", "parallel": False},
        {"name": "axel", "path": "/axel", "parallel": True},
    ])
    plan = transfer.choose_tool(
        url="https://example.test/f", directory=Path("/tmp"), filename="f",
        connections=4, tool="auto", allow_external=True, platform_name="linux")
    assert plan["tool"] == "axel" and seen == ["axel"]

    monkeypatch.setattr(transfer, "installed_tools", lambda **kwargs: [
        {"name": "bits", "path": "/bits", "parallel": False},
    ])
    assert transfer.choose_tool(
        url="https://example.test/f", directory=Path("/tmp"), filename="f",
        connections=4, tool="auto", allow_external=True,
        platform_name="linux") is None


def test_explicit_tools_need_os_access_and_the_right_platform():
    with pytest.raises(transfer.TransferError, match="OS access"):
        transfer.choose_tool(
            url="https://example.test/f", directory=Path("/tmp"), filename="f",
            connections=4, tool="curl", allow_external=False)
    with pytest.raises(transfer.TransferError, match="win32"):
        transfer.build_command(
            "bits", url="https://example.test/f", directory=Path("/tmp"),
            filename="f", connections=4, platform_name="linux", binary="/fake")


def test_build_bits_command_uses_help_and_environment(tmp_path: Path):
    binary = _fake_tool(
        tmp_path, "powershell",
        "Start-BitsTransfer [-Source] <String[]> [-Destination] <String> "
        "[-TransferType <TransferType>]",
    )
    plan = transfer.build_command(
        "bits", url="https://example.test/f", directory=tmp_path, filename="f.bin",
        connections=4, binary=str(binary), platform_name="win32")
    assert plan["tool"] == "bits" and plan["platform"] == "win32"
    assert plan["parallel"] is False and plan["native"] is True
    assert plan["environment"]["MARIANA_DL_SOURCE"] == "https://example.test/f"
    assert plan["environment"]["MARIANA_DL_DEST"] == str(tmp_path / "f.bin")


def test_build_certutil_command_uses_help_switches(tmp_path: Path):
    binary = _fake_tool(
        tmp_path, "certutil",
        "-urlcache    display or delete URL cache entries\n"
        "-split       split embedded ASN.1 content\n"
        "-f           force overwrite",
    )
    plan = transfer.build_command(
        "certutil", url="https://example.test/f", directory=tmp_path,
        filename="f.bin", connections=1, binary=str(binary),
        platform_name="win32")
    assert Path(plan["command"][0]).name == "certutil"
    assert plan["command"][1:4] == ["-urlcache", "-split", "-f"]
    assert plan["parallel"] is False and plan["native"] is True


def test_native_tools_without_header_support_refuse_custom_headers():
    with pytest.raises(transfer.TransferError, match="custom headers"):
        transfer.build_command(
            "bits", url="https://example.test/f", directory=Path("/tmp"),
            filename="f", headers={"X-Test": "yes"}, binary="/fake",
            platform_name="win32")


def test_urls_with_control_characters_never_reach_a_native_command():
    with pytest.raises(transfer.TransferError, match="control"):
        transfer.probe("http://example.test/a\nb")
    with pytest.raises(transfer.TransferError, match="control"):
        transfer.validate_url("https://example.test/a\rb")
    with pytest.raises(transfer.TransferError, match="control"):
        transfer._lftp_quote("file\nname")


def test_a_malformed_resume_manifest_is_ignored(tmp_path: Path):
    manifest = tmp_path / "file.part.json"
    manifest.write_text(
        '{"url": "https://example.test/f", "total": "not-a-number",'
        ' "completed": [0]}', encoding="utf-8")
    assert transfer._read_manifest(manifest, "https://example.test/f", 10) == set()
    manifest.write_text(
        '{"url": "https://other.test/f", "total": 10, "completed": [0]}',
        encoding="utf-8")
    assert transfer._read_manifest(manifest, "https://example.test/f", 10) == set()


def test_probe_accepts_an_explicitly_empty_file(tmp_path: Path):
    class EmptyHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), EmptyHandler)
    thread = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        info = transfer.probe(
            f"http://127.0.0.1:{httpd.server_address[1]}/empty.bin")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    assert info["total"] == 0
    assert info["ranges"] is False


def test_overwrite_replaces_an_existing_destination(server, tmp_path: Path):
    destination = tmp_path / "payload.bin"
    destination.write_bytes(b"old")
    result = transfer.download(server, destination, connections=2, overwrite=True,
                               allow_external=False, timeout=30)
    assert destination.read_bytes() == PAYLOAD
    assert result["bytes"] == len(PAYLOAD)


def test_a_download_refuses_when_the_disk_cannot_hold_it(server, tmp_path: Path,
                                                         monkeypatch):
    class Usage:
        free = 100

    monkeypatch.setattr(transfer.shutil, "disk_usage", lambda _path: Usage())
    with pytest.raises(transfer.TransferError, match="disk space"):
        transfer.download(server, tmp_path / "payload.bin", connections=2,
                          allow_external=False, timeout=30)


def test_leading_dot_filenames_are_preserved_and_dot_only_names_are_not():
    assert transfer.safe_filename(".env") == ".env"
    assert transfer.safe_filename("...") == transfer.DEFAULT_FILENAME
    assert transfer.suggest_filename("https://example.test/.env") == ".env"


def test_malformed_content_length_headers_do_not_crash_probe():
    assert transfer._int_header("not-a-number") == 0
    assert transfer._int_header("-12") == 0
    assert transfer._int_header("12") == 12


def test_a_failed_disk_check_does_not_delete_the_overwrite_target(server, tmp_path: Path,
                                                                 monkeypatch):
    destination = tmp_path / "keep.bin"
    destination.write_bytes(PAYLOAD)

    class Usage:
        free = 100

    monkeypatch.setattr(transfer.shutil, "disk_usage", lambda _path: Usage())
    with pytest.raises(transfer.TransferError, match="disk space"):
        transfer.download(server, destination, connections=2, overwrite=True,
                          allow_external=False, timeout=30)
    assert destination.read_bytes() == PAYLOAD


def test_invalid_ports_are_rejected_before_any_network_call():
    with pytest.raises(transfer.TransferError, match="port"):
        transfer.validate_url("http://example.test:99999/file")


def test_a_failed_tool_plan_does_not_delete_the_overwrite_target(server, tmp_path: Path):
    destination = tmp_path / "keep.bin"
    destination.write_bytes(PAYLOAD)
    with pytest.raises(transfer.TransferError, match="win32"):
        transfer.download(server, destination, tool="bits", overwrite=True,
                          allow_external=True, timeout=30)
    assert destination.read_bytes() == PAYLOAD


def test_resume_files_cannot_be_symlinks(server, tmp_path: Path):
    target = tmp_path / "outside.txt"
    target.write_bytes(b"safe")
    destination = tmp_path / "payload.bin"
    part = tmp_path / "payload.bin.part"
    part.symlink_to(target)
    with pytest.raises(transfer.TransferError, match="symlink"):
        transfer.download(server, destination, resume=True, allow_external=False,
                          timeout=30)
    assert target.read_bytes() == b"safe"

    part.unlink()
    manifest = tmp_path / "payload.bin.part.json"
    manifest.symlink_to(target)
    with pytest.raises(transfer.TransferError, match="symlink"):
        transfer.download(server, destination, resume=True, allow_external=False,
                          timeout=30)
    assert target.read_bytes() == b"safe"


def test_ranges_handles_an_empty_total():
    assert transfer._ranges(0, 8) == []
    assert transfer._ranges(1, 8) == [(0, 0)]


def test_probe_only_preserves_a_directory_destination(server, tmp_path: Path):
    folder = tmp_path / "newdir"
    result = transfer.download(server, str(folder) + "/", probe_only=True,
                               connections=2, allow_external=False, timeout=30)
    assert result["path"] == str(folder / "file.bin")
    assert not folder.exists()


def test_a_folder_derived_destination_symlink_is_refused(server, tmp_path: Path):
    folder = tmp_path / "downloads"
    folder.mkdir()
    target = tmp_path / "outside.txt"
    target.write_bytes(b"safe")
    (folder / "file.bin").symlink_to(target)
    with pytest.raises(transfer.TransferError, match="symlink"):
        transfer.download(server, str(folder) + "/", allow_external=False, timeout=30)
    assert target.read_bytes() == b"safe"


def test_accelerators_and_help_probes_scrub_server_secrets(monkeypatch, tmp_path: Path):
    import sys

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-1234567890")
    monkeypatch.setenv("MARIANA_AGENT_TOKEN", "mariana-secret")
    script = "import os; print('KEY=' + os.environ.get('OPENAI_API_KEY', ''))"
    help_output = transfer._help_output(
        sys.executable, ("-c", "import os; print(os.environ.get('OPENAI_API_KEY', ''))"))
    assert "sk-test-secret" not in help_output

    destination = tmp_path / "payload.bin"
    destination.write_bytes(b"old")
    plan = {
        "tool": "fake-downloader",
        "command": [sys.executable, "-c", script],
        "cwd": str(tmp_path),
        "environment": {"CUSTOM_FLAG": "yes"},
    }
    ran = transfer._run_accelerator(plan, destination, timeout=10)
    assert "sk-test-secret" not in ran["output"]
    assert "mariana-secret" not in ran["output"]
    assert ran["returncode"] == 0
