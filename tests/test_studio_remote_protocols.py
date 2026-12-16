"""Remote protocol transports: SFTP/SSH/SCP batch clients and FTP/FTPS."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from mariana.studio.errors import (
    BadRequestError, NotFoundError, TooLargeError, UnavailableError, UpstreamError,
)
from mariana.studio.remote_protocols import (
    MAX_COMMAND_OUTPUT, ScpCliTransport, SftpCliTransport, SshCliTransport,
    build_transport, binary_status, parse_unix_list_line, sftp_quote,
)
from tests.remote_helpers import (
    FtpTestServer, fake_openssh, install_fake_openssh, read_log,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX OpenSSH test doubles")


def test_parse_unix_list_line_handles_types_spaces_and_dates():
    directory = parse_unix_list_line(
        "drwxr-xr-x    2 user     group        4096 Jan  1 12:00 my folder")
    assert directory["name"] == "my folder" and directory["kind"] == "dir"
    assert directory["size"] == 4096 and directory["mtime"] > 0
    link = parse_unix_list_line(
        "lrwxrwxrwx    1 user     group          12 Jan  1  2024 link -> target.txt")
    assert link["kind"] == "symlink" and link["link"] == "target.txt"
    assert link["name"] == "link"
    file_entry = parse_unix_list_line(
        "-rw-r--r--    1 user     group         123 Dec  5 09:30 report final.pdf")
    assert file_entry["kind"] == "file" and file_entry["name"] == "report final.pdf"
    assert parse_unix_list_line("total 12") is None
    assert parse_unix_list_line("") is None
    dot = parse_unix_list_line(
        "drwxr-xr-x    2 user     group        4096 Jan  1 12:00 .")
    assert dot is None


def test_sftp_quote_escapes_globs_and_rejects_control_characters():
    assert sftp_quote("/tmp/a b") == '"/tmp/a b"'
    quoted = sftp_quote("/tmp/a*b[1]")
    assert r"\*" in quoted and r"\[" in quoted and r"\]" in quoted
    assert sftp_quote('/tmp/a"b') == '"/tmp/a\\"b"'
    with pytest.raises(BadRequestError, match="control characters"):
        sftp_quote("/tmp/bad\nname")


def test_ftp_transport_round_trip_and_errors(tmp_path):
    root = tmp_path / "ftp"
    (root / "work").mkdir(parents=True)
    (root / "work" / "a.txt").write_text("alpha\n", encoding="utf-8")
    connection = {
        "protocol": "ftp", "host": "127.0.0.1", "username": "user",
        "password": "pass",
    }
    with FtpTestServer(root, "user", "pass") as server:
        connection["port"] = server.port
        connection["base_path"] = "work"
        transport = build_transport(connection, tmp_dir=tmp_path / "tmp")
        try:
            entries = transport.list_dir("work")
            assert [entry["name"] for entry in entries] == ["a.txt"]
            assert entries[0]["kind"] == "file" and entries[0]["size"] == 6
            assert transport.stat("work/a.txt")["kind"] == "file"
            with pytest.raises(NotFoundError):
                transport.list_dir("work/missing")
            assert transport.read_bytes("work/a.txt", 100) == b"alpha\n"
            with pytest.raises(TooLargeError, match="byte limit"):
                transport.read_bytes("work/a.txt", 2)

            transport.write_bytes("work/new.txt", b"beta\n", limit=1000)
            assert (root / "work" / "new.txt").read_bytes() == b"beta\n"
            assert transport.read_bytes("work/new.txt", 100) == b"beta\n"
            with pytest.raises(TooLargeError, match="byte limit"):
                transport.write_bytes("work/big.txt", b"x" * 200, limit=100)

            transport.ensure_dirs(["work/sub/deep"])
            assert (root / "work" / "sub" / "deep").is_dir()
            transport.rename("work/new.txt", "work/sub/moved.txt")
            assert (root / "work" / "sub" / "moved.txt").is_file()
            transport.remove("work/sub/moved.txt")
            assert not (root / "work" / "sub" / "moved.txt").exists()
            transport.remove("work/sub/deep")
            assert not (root / "work" / "sub" / "deep").exists()

            local = tmp_path / "local.bin"
            items = [{"remote": "work/a.txt", "local": str(local)}]
            results = transport.download_many(items)
            assert results[0]["ok"] and local.read_text() == "alpha\n"
            upload = tmp_path / "upload.txt"
            upload.write_text("uploaded\n", encoding="utf-8")
            results = transport.upload_many(
                [{"local": str(upload), "remote": "work/sub/upload.txt"}])
            assert results[0]["ok"]
            assert (root / "work" / "sub" / "upload.txt").read_text() == "uploaded\n"
            with pytest.raises(UnavailableError, match="cannot run remote commands"):
                transport.exec("echo hi")
        finally:
            transport.close()

        bad = dict(connection, password="wrong")
        transport = build_transport(bad, tmp_dir=tmp_path / "tmp")
        try:
            with pytest.raises(UpstreamError, match="authentication failed"):
                transport.list_dir("work")
        finally:
            transport.close()


def test_sftp_transport_lists_dirs_and_batches_transfers(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    (remote_root / "project" / "sub").mkdir(parents=True)
    (remote_root / "project" / "other").mkdir()
    (remote_root / "project" / "a.txt").write_text("alpha\n", encoding="utf-8")
    (remote_root / "project" / ".hidden").write_text("dot\n", encoding="utf-8")
    (remote_root / "project" / "sub" / "b.txt").write_text("beta\n", encoding="utf-8")
    (remote_root / "project" / "sub" / "space name.txt").write_text("space\n")
    (remote_root / "project" / "link").symlink_to("a.txt")
    log_path, _bin = fake_openssh(monkeypatch, tmp_path, remote_root)
    key = tmp_path / "id_rsa"
    key.write_text("dummy key", encoding="utf-8")
    connection = {
        "protocol": "sftp", "host": "example.test", "port": 2222,
        "username": "deploy", "auth": "key", "key_path": str(key),
        "base_path": str(remote_root), "strict_host_key": True,
    }
    transport = SftpCliTransport(connection, tmp_dir=tmp_path / "tmp",
                                 connect_timeout=5, io_timeout=30)
    project = str(remote_root / "project")
    entries = transport.list_dir(project)
    names = {entry["name"]: entry for entry in entries}
    assert names["a.txt"]["kind"] == "file"
    assert names["sub"]["kind"] == "dir"
    assert names[".hidden"]["size"] == 4
    assert names["link"]["kind"] == "symlink"
    assert "." not in names and ".." not in names
    with pytest.raises(NotFoundError):
        transport.list_dir(str(remote_root / "project" / "missing"))

    before = len(read_log(log_path))
    listing = transport.list_dirs([project, str(remote_root / "project" / "sub"),
                                   str(remote_root / "project" / "other")])
    after = len(read_log(log_path))
    assert after == before + 1  # all directory listings share one sftp process
    assert {entry["name"] for entry in listing[project]} >= {"a.txt", "sub"}
    assert {entry["name"] for entry in listing[str(remote_root / "project" / "sub")]} == {
        "b.txt", "space name.txt"}
    assert listing[str(remote_root / "project" / "other")] == []

    stat = transport.stat(str(remote_root / "project" / "a.txt"))
    assert stat["kind"] == "file" and stat["size"] == 6
    stats = transport.stat_many([
        str(remote_root / "project" / "a.txt"),
        str(remote_root / "project" / "sub" / "b.txt"),
        str(remote_root / "project" / "nope.txt"),
    ])
    assert len(stats) == 2

    downloads = [
        {"remote": str(remote_root / "project" / "a.txt"),
         "local": str(tmp_path / "out" / "a.txt")},
        {"remote": str(remote_root / "project" / "sub" / "space name.txt"),
         "local": str(tmp_path / "out" / "space name.txt")},
    ]
    results = transport.download_many(downloads)
    assert all(item["ok"] for item in results), results
    assert (tmp_path / "out" / "a.txt").read_text() == "alpha\n"
    assert (tmp_path / "out" / "space name.txt").read_text() == "space\n"

    local = tmp_path / "up.txt"
    local.write_text("uploaded\n", encoding="utf-8")
    transport.ensure_dirs([str(remote_root / "project" / "fresh" / "inside")])
    results = transport.upload_many([
        {"local": str(local), "remote": str(remote_root / "project" / "fresh" / "up.txt")},
        {"local": str(local),
         "remote": str(remote_root / "project" / "fresh" / "inside" / "copy.txt")},
    ])
    assert all(item["ok"] for item in results), results
    assert (remote_root / "project" / "fresh" / "inside" / "copy.txt").read_text() == "uploaded\n"

    transport.write_bytes(str(remote_root / "project" / "atomic.txt"), b"atomic\n", limit=100)
    assert (remote_root / "project" / "atomic.txt").read_text() == "atomic\n"
    assert transport.read_bytes(str(remote_root / "project" / "atomic.txt"), 100) == b"atomic\n"
    with pytest.raises(TooLargeError, match="byte limit"):
        transport.read_bytes(str(remote_root / "project" / "atomic.txt"), 2)

    transport.rename(str(remote_root / "project" / "atomic.txt"),
                     str(remote_root / "project" / "renamed.txt"))
    assert (remote_root / "project" / "renamed.txt").is_file()
    transport.remove(str(remote_root / "project" / "renamed.txt"))
    assert not (remote_root / "project" / "renamed.txt").exists()

    invocations = read_log(log_path)
    first = invocations[0]["argv"]
    assert "-b" in first and "-P" in first and "2222" in first
    assert "BatchMode=yes" in first and "StrictHostKeyChecking=yes" in first
    assert str(key) in first and "deploy@example.test" in first


def test_ssh_exec_bounds_output_environment_and_time(tmp_path, monkeypatch):
    log_path, _bin = fake_openssh(monkeypatch, tmp_path, tmp_path / "remote")
    key = tmp_path / "id_rsa"
    key.write_text("dummy", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent.sock")
    connection = {
        "protocol": "ssh", "host": "example.test", "username": "u", "auth": "key",
        "key_path": str(key), "base_path": str(tmp_path / "remote"),
    }
    transport = SshCliTransport(connection, tmp_dir=tmp_path / "tmp",
                                connect_timeout=5, io_timeout=20)
    result = transport.exec("printf 'out'; printf 'err' >&2; exit 3")
    assert result["exit_code"] == 3
    assert result["stdout"] == "out" and result["stderr"] == "err"
    assert result["truncated"] is False

    result = transport.exec(
        "printf '%s|%s' \"$OPENAI_API_KEY\" \"$SSH_AUTH_SOCK\"")
    assert result["stdout"] == "|/tmp/agent.sock"
    assert result["exit_code"] == 0

    big = transport.exec("python3 -c \"print('x' * 300000)\"", timeout=15)
    assert big["truncated"] is True
    assert len(big["stdout"]) <= MAX_COMMAND_OUTPUT

    started = time.monotonic()
    with pytest.raises(UpstreamError, match="timed out"):
        transport.exec("sleep 30", timeout=1)
    assert time.monotonic() - started < 8

    invocations = read_log(log_path)
    assert all(entry["tool"] == "ssh" for entry in invocations)
    first = invocations[0]["argv"]
    assert "-T" in first and "BatchMode=yes" in first
    assert "ConnectTimeout=5" in first and "u@example.test" in first
    text = log_path.read_text(encoding="utf-8")
    assert "sk-secret-value" not in text


def test_scp_transport_uses_scp_and_rejects_unsafe_paths(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    (remote_root / "project").mkdir(parents=True)
    (remote_root / "project" / "a.txt").write_text("alpha\n", encoding="utf-8")
    log_path, _bin = fake_openssh(monkeypatch, tmp_path, remote_root)
    key = tmp_path / "id_rsa"
    key.write_text("dummy", encoding="utf-8")
    connection = {
        "protocol": "scp", "host": "example.test", "username": "u", "auth": "key",
        "key_path": str(key), "base_path": str(remote_root),
    }
    transport = ScpCliTransport(connection, tmp_dir=tmp_path / "tmp",
                                connect_timeout=5, io_timeout=20)
    local = tmp_path / "local.txt"
    transport.download(str(remote_root / "project" / "a.txt"), local)
    assert local.read_text() == "alpha\n"
    upload = tmp_path / "upload.txt"
    upload.write_text("scp upload\n", encoding="utf-8")
    transport.upload(upload, str(remote_root / "project" / "b.txt"))
    assert (remote_root / "project" / "b.txt").read_text() == "scp upload\n"
    transport.write_bytes(str(remote_root / "project" / "c.txt"), b"c\n", limit=100)
    assert (remote_root / "project" / "c.txt").read_text() == "c\n"
    tools = [entry["tool"] for entry in read_log(log_path)]
    assert tools.count("scp") >= 3
    with pytest.raises(BadRequestError, match="SCP paths"):
        transport.upload(upload, str(remote_root / "project" / "bad;name.txt"))
    with pytest.raises(BadRequestError, match="SCP paths"):
        transport.download(str(remote_root / "project" / "a b.txt"), local)


def test_password_auth_requires_paramiko_and_reports_availability(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "paramiko", None)
    connection = {
        "protocol": "ssh", "host": "example.test", "username": "u",
        "auth": "password", "password": "secret",
    }
    with pytest.raises(UnavailableError, match="pip install paramiko"):
        build_transport(connection, tmp_dir=tmp_path / "tmp")
    connection = {
        "protocol": "sftp", "host": "example.test", "username": "u",
        "auth": "key", "key_path": str(tmp_path / "key"), "passphrase": "strong",
    }
    (tmp_path / "key").write_text("key", encoding="utf-8")
    with pytest.raises(UnavailableError, match="requirements-remote.txt"):
        build_transport(connection, tmp_dir=tmp_path / "tmp")
    status = binary_status()
    assert set(status) == {"ssh", "sftp", "scp", "paramiko"}
    assert isinstance(status["paramiko"], bool)


def test_sftp_mkdir_failure_raises_and_rename_does_not_delete_before_source_check(tmp_path):
    connection = {"protocol": "sftp", "host": "example.test", "username": "deploy",
                  "auth": "agent"}
    transport = SftpCliTransport(connection, tmp_dir=tmp_path / "tmp")
    calls = []

    def fake_batch(commands, **kwargs):
        calls.append(list(commands))
        if commands[0].startswith("ls -d"):
            return {"code": 1, "stdout": "", "stderr": "no such file", "truncated": False}
        if commands[0].startswith("mkdir"):
            return {"code": 1, "stdout": "", "stderr": "permission denied",
                    "truncated": False}
        return {"code": 0, "stdout": "", "stderr": "", "truncated": False}

    transport._batch = fake_batch
    with pytest.raises(UpstreamError, match="permission denied"):
        transport.mkdir("/remote/new")

    calls.clear()

    def missing_stat(path):
        raise NotFoundError("Remote path not found: missing")

    transport.stat = missing_stat
    with pytest.raises(NotFoundError):
        transport.rename("/remote/missing.txt", "/remote/dest.txt")
    assert not any("-rm" in " ".join(commands) for commands in calls)


def test_sftp_download_uses_named_part_file_and_cleans_up_on_failure(tmp_path):
    import shlex

    connection = {"protocol": "sftp", "host": "example.test", "username": "deploy",
                  "auth": "agent"}
    transport = SftpCliTransport(connection, tmp_dir=tmp_path / "tmp")
    seen = []

    def fake_batch(commands, **kwargs):
        seen.append(list(commands))
        parts = shlex.split(commands[0])
        local_temp = Path(parts[-1])
        local_temp.write_bytes(b"partial")
        return {"code": 1, "stdout": "", "stderr": "no such file", "truncated": False}

    transport._batch = fake_batch
    target = tmp_path / "out" / "file.txt"
    with pytest.raises(NotFoundError):
        transport.download("/remote/file.txt", target)
    parts = shlex.split(seen[0][0])
    local_temp = Path(parts[-1])
    assert local_temp.name.startswith(".mariana-file.txt.") and local_temp.name.endswith(".part")
    assert not local_temp.exists() and not target.exists()


def test_ftps_transport_passes_a_verified_tls_context(tmp_path, monkeypatch):
    import ftplib
    import ssl

    created = {}

    class FakeFTPTLS:
        def __init__(self, timeout=None, context=None):
            created["context"] = context
            created["timeout"] = timeout

        def connect(self, host, port):
            created["target"] = (host, port)

        def login(self, username, password):
            pass

        def prot_p(self):
            pass

        def voidcmd(self, command):
            return "200 ok"

        def quit(self):
            pass

    from mariana.studio.remote_protocols import FtpTransport

    monkeypatch.setattr(ftplib, "FTP_TLS", FakeFTPTLS)
    base = {"protocol": "ftps", "host": "ftps.example.test", "username": "u",
            "password": "p"}
    transport = FtpTransport(base, tmp_dir=tmp_path / "tmp")
    transport._connect()
    context = created["context"]
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True

    insecure = FtpTransport({**base, "verify_tls": False}, tmp_dir=tmp_path / "tmp")
    insecure._connect()
    context = created["context"]
    assert context.verify_mode == ssl.CERT_NONE
    assert context.check_hostname is False


def test_paramiko_download_uses_named_part_file_and_cleans_up_on_failure(
        tmp_path, monkeypatch):
    import mariana.studio.remote_protocols as protocols

    class FakeParamiko:
        class SSHClient:
            pass

        class RejectPolicy:
            pass

        class AutoAddPolicy:
            pass

    monkeypatch.setattr(protocols, "_load_paramiko", lambda: FakeParamiko)
    transport = protocols.ParamikoTransport(
        {"protocol": "sftp", "host": "example.test", "username": "u", "auth": "agent"},
        tmp_dir=tmp_path / "tmp")
    seen = []

    class FakeSftp:
        def get(self, remote, local):
            seen.append(local)
            Path(local).write_bytes(b"partial")
            raise OSError("connection timed out")

    transport._sftp_client = lambda: FakeSftp()
    target = tmp_path / "out" / "file.txt"
    with pytest.raises(UpstreamError):
        transport.download("/remote/file.txt", target)
    local_temp = Path(seen[0])
    assert local_temp.name.startswith(".mariana-file.txt.") and local_temp.name.endswith(".part")
    assert not local_temp.exists() and not target.exists()


def test_ftp_download_cleans_up_its_part_file_on_failure(tmp_path, monkeypatch):
    from mariana.studio.remote_protocols import FtpTransport

    class FakeConnection:
        def retrbinary(self, command, callback):
            callback(b"partial")
            raise OSError("connection reset by peer")

        def close(self):
            pass

    transport = FtpTransport(
        {"protocol": "ftp", "host": "ftp.example.test", "username": "u",
         "password": "p"}, tmp_dir=tmp_path / "tmp")
    monkeypatch.setattr(transport, "_connect", lambda: FakeConnection())
    target = tmp_path / "out" / "file.txt"
    with pytest.raises(UpstreamError):
        transport.download("remote.txt", target)
    assert not target.exists()
    assert not list((tmp_path / "out").glob(".mariana-*"))


def test_fake_binary_directory_installs_three_executables(tmp_path):
    directory = install_fake_openssh(tmp_path / "bin")
    for name in ("ssh", "sftp", "scp"):
        path = directory / name
        assert path.is_file() and os.access(path, os.X_OK)
