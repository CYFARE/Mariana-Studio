"""Remote connections, files, workspace mirrors, sync and auto-push."""

from __future__ import annotations

import os
import stat
import threading
import time
from pathlib import Path

import pytest

from mariana.studio.errors import (
    BadRequestError, ConflictError, NotFoundError, TooLargeError, UnavailableError,
    UpstreamError,
)
from mariana.studio.jobs import JobRegistry
from tests.helpers import wait_for
from tests.remote_helpers import FtpTestServer, fake_openssh, make_remote

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX OpenSSH test doubles")


def _connection(service, root: Path, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    key = root / "id_rsa"
    key.write_text("dummy key", encoding="utf-8")
    payload = {
        "name": "Build server", "protocol": "sftp", "host": "example.test",
        "username": "deploy", "auth": "key", "key_path": str(key),
        "base_path": str(root),
    }
    payload.update(overrides)
    return service.create_connection(payload)


def test_connection_crud_encrypts_credentials_and_redacts_secrets(tmp_path):
    _ide, service = make_remote(tmp_path / "studio")
    try:
        connection = service.create_connection({
            "name": "Password host", "protocol": "ssh", "host": "example.test",
            "username": "deploy", "auth": "password", "password": "hunter2-super-secret",
            "passphrase": "", "base_path": "/srv/app",
        })
        connection_id = connection["id"]
        assert connection["has_password"] is True
        assert "password" not in connection and "passphrase" not in connection
        assert connection["base_path"] == "/srv/app"
        stored = tmp_path / "studio" / "agent-workspace" / "remote" / "connections.json"
        raw = stored.read_text(encoding="utf-8")
        assert "hunter2-super-secret" not in raw
        assert "enc:v1:" in raw
        if os.name == "posix":
            assert stat.S_IMODE(stored.stat().st_mode) == 0o600
        assert service._connection_internal(connection_id)["password"] == "hunter2-super-secret"

        updated = service.update_connection(connection_id, {"name": "Renamed", "password": ""})
        assert updated["name"] == "Renamed" and updated["has_password"] is True
        assert service._connection_internal(connection_id)["password"] == "hunter2-super-secret"
        cleared = service.update_connection(
            connection_id, {"auth": "agent", "clear_password": True})
        assert cleared["has_password"] is False
        assert cleared["auth"] == "agent"

        listed = service.list_connections()
        assert [item["id"] for item in listed] == [connection_id]
        described = service.describe_connection(connection_id)
        assert "password" not in described

        with pytest.raises(BadRequestError, match="unknown fields"):
            service.update_connection(connection_id, {"nope": True})
        with pytest.raises(BadRequestError, match="protocol must be one of"):
            service.create_connection({"host": "x", "protocol": "telnet"})
        with pytest.raises(BadRequestError, match="base_path"):
            service.create_connection({
                "host": "x", "protocol": "sftp", "auth": "agent", "base_path": "../escape"})
        with pytest.raises(BadRequestError, match="port"):
            service.create_connection({
                "host": "x", "protocol": "sftp", "auth": "agent", "port": 70000})
        with pytest.raises(BadRequestError, match="Key authentication"):
            service.create_connection({"host": "x", "protocol": "ssh", "auth": "key"})
        with pytest.raises(BadRequestError, match="Password authentication"):
            service.create_connection({"host": "x", "protocol": "ssh", "auth": "password"})
        with pytest.raises(BadRequestError, match="plain host"):
            service.create_connection(
                {"host": "--option", "protocol": "sftp", "auth": "agent"})
        with pytest.raises(NotFoundError, match="not found"):
            service.describe_connection("rc-missing")

        # A second service instance reads and decrypts the same store.
        from mariana.studio.remote import RemoteService
        second = RemoteService(tmp_path / "studio")
        try:
            assert second.list_connections()[0]["id"] == connection_id
        finally:
            second.close()

        deleted = service.delete_connection(connection_id)
        assert deleted["deleted"] is True
        assert service.list_connections() == []
    finally:
        service.close()


def test_remote_settings_are_validated_and_bounded(tmp_path):
    from mariana.studio.settings import SettingsStore

    store = SettingsStore(tmp_path)
    assert store.get()["remote"]["enabled"] is True
    updated = store.update({"remote": {
        "enabled": False, "connect_timeout": 30, "max_transfer_bytes": 2048,
        "max_tree_entries": 500, "auto_sync": False, "strict_host_key": False,
    }})
    assert updated["remote"]["connect_timeout"] == 30
    assert updated["remote"]["max_transfer_bytes"] == 2048
    partial = store.update({"remote": {"command_timeout": 45}})
    assert partial["remote"]["command_timeout"] == 45
    assert partial["remote"]["max_transfer_bytes"] == 2048
    assert partial["remote"]["strict_host_key"] is False
    with pytest.raises(BadRequestError, match="unknown keys"):
        store.update({"remote": {"bogus": True}})
    with pytest.raises(BadRequestError, match="max_transfer_bytes"):
        store.update({"remote": {"max_transfer_bytes": 10}})


def test_remote_access_can_be_disabled_in_settings(tmp_path):
    settings = lambda: {"remote": {"enabled": False}}  # noqa: E731
    _ide, service = make_remote(tmp_path, settings=settings)
    try:
        connection = _connection(service, tmp_path / "remote")
        with pytest.raises(UnavailableError, match="disabled"):
            service.test_connection(connection["id"])
        assert service.overview()["enabled"] is False
    finally:
        service.close()


def test_direct_operations_stay_inside_base_and_enforce_limits(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    (remote_root / "project" / "sub").mkdir(parents=True)
    (remote_root / "other").mkdir()
    (remote_root / "project" / "a.txt").write_text("alpha\n", encoding="utf-8")
    (remote_root / "project" / "sub" / "b.txt").write_text("beta line\n", encoding="utf-8")
    (remote_root / "project" / "bytes.bin").write_bytes(b"\x00\x01\x02binary")
    (remote_root / "other" / "secret.txt").write_text("outside\n", encoding="utf-8")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    settings = {"remote": {"max_transfer_bytes": 1024}}
    _ide, service = make_remote(
        tmp_path / "studio", settings=lambda: settings)
    try:
        connection = _connection(service, remote_root, base_path=str(remote_root / "project"))
        connection_id = connection["id"]

        tested = service.test_connection(connection_id)
        assert tested["ok"] is True and tested["entries"] == 3

        listing = service.list_dir(connection_id)
        names = [entry["name"] for entry in listing["entries"]]
        assert names[0] == "sub" and "a.txt" in names
        assert service.stat(connection_id, "a.txt")["size"] == 6
        tree = service.tree(connection_id)
        assert {entry["path"] for entry in tree["entries"]} == {
            "sub", "a.txt", "bytes.bin", "sub/b.txt"}

        with pytest.raises(BadRequestError, match="inside the connection"):
            service.list_dir(connection_id, "../other")
        with pytest.raises(BadRequestError, match="relative"):
            service.list_dir(connection_id, "/etc/passwd")
        with pytest.raises(BadRequestError, match="control characters"):
            service.stat(connection_id, "bad\nname")
        with pytest.raises(NotFoundError):
            service.read_file(connection_id, "missing.txt")

        read = service.read_file(connection_id, "a.txt")
        assert read["content"] == "alpha\n" and read["binary"] is False
        binary = service.read_file(connection_id, "bytes.bin")
        assert binary["binary"] is True and binary["encoding"] == "base64"
        import base64
        assert base64.b64decode(binary["content"]) == b"\x00\x01\x02binary"

        written = service.write_file(connection_id, "new/created.txt", content="created\n")
        assert written["written"] is True
        assert (remote_root / "project" / "new" / "created.txt").read_text() == "created\n"
        encoded = base64.b64encode(b"\x00binary\xff").decode("ascii")
        service.write_file(connection_id, "new/blob.bin", content_base64=encoded)
        assert (remote_root / "project" / "new" / "blob.bin").read_bytes() == b"\x00binary\xff"
        with pytest.raises(BadRequestError, match="not both"):
            service.write_file(connection_id, "x.txt", content="a", content_base64=encoded)
        with pytest.raises(BadRequestError, match="valid base64"):
            service.write_file(connection_id, "x.txt", content_base64="not base64!")

        service.create_folder(connection_id, "empty/nested")
        assert (remote_root / "project" / "empty" / "nested").is_dir()
        service.move_path(connection_id, "new/created.txt", "empty/created.txt")
        assert (remote_root / "project" / "empty" / "created.txt").is_file()
        with pytest.raises(ConflictError, match="not empty"):
            service.delete_path(connection_id, "empty")
        deleted = service.delete_path(connection_id, "empty", recursive=True)
        assert deleted["removed"] == 3 and not (remote_root / "project" / "empty").exists()

        matches = service.search(connection_id, "beta")
        assert matches["matches"][0]["path"] == "sub/b.txt"
        assert service.search(connection_id, "BETA", case_sensitive=True)["matches"] == []
        regex = service.search(connection_id, r"b(eta|inary)", regex=True)
        assert {item["path"] for item in regex["matches"]} >= {"sub/b.txt"}

        (remote_root / "project" / "large.txt").write_bytes(b"x" * 2048)
        with pytest.raises(TooLargeError, match="byte limit"):
            service.read_file(connection_id, "large.txt")
        with pytest.raises(TooLargeError, match="byte limit"):
            service.write_file(connection_id, "large2.txt", content="x" * 2048)
        with pytest.raises(BadRequestError, match="Invalid regular expression"):
            service.search(connection_id, "(", regex=True)
    finally:
        service.close()


def test_ssh_exec_requires_os_access_and_respects_cwd(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote root"
    (remote_root / "project").mkdir(parents=True)
    (remote_root / "project" / "marker.txt").write_text("here\n", encoding="utf-8")
    log_path, _bin = fake_openssh(monkeypatch, tmp_path, remote_root)
    settings = {"allow_os_access": False}
    _ide, service = make_remote(tmp_path / "studio", settings=lambda: settings)
    try:
        connection = _connection(service, remote_root, protocol="ssh",
                                 base_path=str(remote_root / "project"))
        connection_id = connection["id"]
        with pytest.raises(UnavailableError, match="Remote commands are disabled"):
            service.exec_command(connection_id, "echo hi")
        settings["allow_os_access"] = True
        result = service.exec_command(connection_id, "pwd && cat marker.txt")
        assert result["exit_code"] == 0
        assert str(remote_root / "project") in result["stdout"]
        assert "here" in result["stdout"]
        nested = service.exec_command(connection_id, "pwd", cwd=".")
        assert str(remote_root / "project") in nested["stdout"]
        with pytest.raises(BadRequestError, match="inside the connection"):
            service.exec_command(connection_id, "pwd", cwd="../")
        with pytest.raises(BadRequestError, match="protocol ssh"):
            other = _connection(service, remote_root, name="SFTP only", protocol="sftp")
            service.exec_command(other["id"], "echo hi")
        log_text = log_path.read_text(encoding="utf-8")
        assert "BatchMode=yes" in log_text

        with pytest.raises(BadRequestError, match="disabled"):
            service.update_connection(connection_id, {"enabled": False})
            service.exec_command(connection_id, "echo hi")
    finally:
        service.close()


def test_ftp_service_round_trip_and_connection_errors(tmp_path):
    root = tmp_path / "ftp"
    (root / "work").mkdir(parents=True)
    (root / "work" / "a.txt").write_text("alpha\n", encoding="utf-8")
    with FtpTestServer(root, "user", "pass") as server:
        _ide, service = make_remote(tmp_path / "studio")
        try:
            connection = service.create_connection({
                "name": "FTP", "protocol": "ftp", "host": "127.0.0.1",
                "port": server.port, "username": "user", "password": "pass",
                "base_path": "work",
            })
            connection_id = connection["id"]
            assert connection["auth"] == "password"
            tested = service.test_connection(connection_id)
            assert tested["ok"] is True and tested["entries"] == 1
            assert service.read_file(connection_id, "a.txt")["content"] == "alpha\n"
            service.write_file(connection_id, "sub/b.txt", content="beta\n")
            assert (root / "work" / "sub" / "b.txt").read_text() == "beta\n"
            assert {entry["path"] for entry in service.tree(connection_id)["entries"]} == {
                "a.txt", "sub", "sub/b.txt"}
            service.delete_path(connection_id, "sub", recursive=True)
            assert not (root / "work" / "sub").exists()

            bad = service.create_connection({
                "name": "Wrong", "protocol": "ftp", "host": "127.0.0.1",
                "port": server.port, "username": "user", "password": "wrong",
            })
            with pytest.raises(UpstreamError, match="authentication failed"):
                service.test_connection(bad["id"])
            with pytest.raises(BadRequestError, match="disabled"):
                service.update_connection(connection_id, {"enabled": False})
                service.list_dir(connection_id)
        finally:
            service.close()


def test_workspace_mirror_pull_push_conflicts_and_prune(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    project = remote_root / "project"
    (project / "sub").mkdir(parents=True)
    (project / "a.txt").write_text("alpha\n", encoding="utf-8")
    (project / "sub" / "b.txt").write_text("beta\n", encoding="utf-8")
    (project / ".git").mkdir()
    (project / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (project / "node_modules").mkdir()
    (project / "node_modules" / "x.js").write_text("ignored\n", encoding="utf-8")
    (project / "link").symlink_to("a.txt")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    settings = {"remote": {"auto_sync": False}}
    ide, service = make_remote(tmp_path / "studio", settings=lambda: settings)
    try:
        connection = _connection(service, remote_root)
        connection_id = connection["id"]
        workspace = service.open_workspace(connection_id, path="project")
        workspace_id = workspace["id"]
        assert workspace["remote"]["connection_id"] == connection_id
        assert workspace["remote"]["path"] == "project"
        assert service.open_workspace(connection_id, path="project")["id"] == workspace_id
        with pytest.raises(NotFoundError):
            service.open_workspace(connection_id, path="missing")
        with pytest.raises(ConflictError, match="used by remote workspace"):
            service.delete_connection(connection_id)

        mirror = ide.workspace_path(workspace_id)
        first = service.sync_workspace(workspace_id, direction="pull")
        assert first["downloaded"] == 2 and first["errors"] == []
        assert (mirror / "a.txt").read_text() == "alpha\n"
        assert (mirror / "sub" / "b.txt").read_text() == "beta\n"
        assert not (mirror / ".git").exists()
        assert not (mirror / "node_modules").exists()
        assert not (mirror / "link").exists()
        status = service.workspace_status(workspace_id)
        assert status["files_tracked"] == 2

        # Local and remote both changed: the default leaves the conflict alone.
        (mirror / "a.txt").write_text("local edit\n", encoding="utf-8")
        (project / "a.txt").write_text("remote edit\n", encoding="utf-8")
        (mirror / "local-new.txt").write_text("local new\n", encoding="utf-8")
        (project / "remote-new.txt").write_text("remote new\n", encoding="utf-8")
        (project / "sub" / "b.txt").write_text("remote beta\n", encoding="utf-8")

        planned = service.sync_workspace(workspace_id, dry_run=True)
        assert planned["planned"]["download"] == 2
        assert planned["planned"]["upload"] == 1
        assert [item["path"] for item in planned["conflicts"]] == ["a.txt"]
        assert (mirror / "a.txt").read_text() == "local edit\n"
        assert not (mirror / "remote-new.txt").exists()
        assert not (project / "local-new.txt").exists()

        resolved = service.sync_workspace(workspace_id, conflict="remote")
        assert resolved["downloaded"] == 3 and resolved["uploaded"] == 1
        assert resolved["conflicts"] == [] and resolved["errors"] == []
        assert (mirror / "a.txt").read_text() == "remote edit\n"
        assert (mirror / "remote-new.txt").read_text() == "remote new\n"
        assert (project / "local-new.txt").read_text() == "local new\n"
        assert (project / "a.txt").read_text() == "remote edit\n"

        (mirror / "a.txt").write_text("local push\n", encoding="utf-8")
        pushed = service.sync_workspace(workspace_id, direction="push")
        assert pushed["uploaded"] == 1
        assert (project / "a.txt").read_text() == "local push\n"

        (mirror / "local-new.txt").unlink()
        skipped = service.sync_workspace(workspace_id, prune=False)
        assert any(item["path"] == "local-new.txt" for item in skipped["skipped"])
        assert (project / "local-new.txt").exists()
        pruned = service.sync_workspace(workspace_id, direction="push", prune=True)
        assert pruned["deleted_remote"] == 1
        assert not (project / "local-new.txt").exists()

        (project / "remote-new.txt").unlink()
        pruned_local = service.sync_workspace(workspace_id, direction="pull", prune=True)
        assert pruned_local["deleted_local"] == 1
        assert not (mirror / "remote-new.txt").exists()

        updated = service.update_workspace(workspace_id, {
            "name": "Renamed remote", "exclude": ["*.log"], "auto_sync": True})
        assert updated["name"] == "Renamed remote"
        assert updated["remote"]["exclude"] == ["*.log"]
        detached = service.detach_workspace(workspace_id)
        assert "remote" not in detached
        assert not (tmp_path / "studio" / "agent-workspace" / "remote" / "state"
                    / f"{workspace_id}.json").exists()
        assert service.list_remote_workspaces() == []
    finally:
        service.close()


def test_truncated_tree_scan_suppresses_all_sync_mutations(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    project = remote_root / "project"
    project.mkdir(parents=True)
    (project / "a.txt").write_text("alpha\n", encoding="utf-8")
    (project / "b.txt").write_text("beta\n", encoding="utf-8")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    settings = {"remote": {"auto_sync": False}}
    ide, service = make_remote(tmp_path / "studio", settings=lambda: settings)
    try:
        connection = _connection(service, remote_root)
        workspace = service.open_workspace(connection["id"], path="project")
        workspace_id = workspace["id"]
        mirror = ide.workspace_path(workspace_id)
        first = service.sync_workspace(workspace_id, direction="pull")
        assert first["downloaded"] == 2

        (mirror / "local.txt").write_text("local extra\n", encoding="utf-8")
        (project / "remote.txt").write_text("remote extra\n", encoding="utf-8")
        (mirror / "a.txt").unlink()
        (project / "b.txt").unlink()
        settings["remote"]["max_tree_entries"] = 1
        result = service.sync_workspace(workspace_id, direction="both", prune=True)
        assert result["truncated"] is True
        assert result["downloaded"] == 0 and result["uploaded"] == 0
        assert result["deleted_local"] == 0 and result["deleted_remote"] == 0
        assert result["errors"] == []
        assert any("max_tree_entries" in str(item.get("reason"))
                   for item in result["skipped"])
        assert not (project / "local.txt").exists()
        assert not (mirror / "remote.txt").exists()
        assert (project / "a.txt").exists() and (mirror / "b.txt").exists()
    finally:
        service.close()


def test_scan_tree_skips_names_with_control_characters_or_backslashes(tmp_path):
    class FakeTransport:
        def list_dirs(self, paths):
            return {paths[0]: [
                {"name": "ok.txt", "kind": "file", "size": 1, "mtime": 0.0},
                {"name": "bad\nname", "kind": "file", "size": 1, "mtime": 0.0},
                {"name": "bad\rname", "kind": "file", "size": 1, "mtime": 0.0},
                {"name": "bad\\name", "kind": "file", "size": 1, "mtime": 0.0},
                {"name": "sub/escape", "kind": "file", "size": 1, "mtime": 0.0},
            ]}

    ide, service = make_remote(tmp_path / "studio")
    try:
        entries, truncated = service._scan_tree(
            FakeTransport(), "/remote", excludes=(), max_entries=50)
        assert list(entries) == ["ok.txt"]
        assert truncated is False
    finally:
        service.close()


def test_auto_sync_pushes_saves_deletes_and_reports_conflicts(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    project = remote_root / "project"
    project.mkdir(parents=True)
    (project / "a.txt").write_text("alpha\n", encoding="utf-8")
    other = remote_root / "other"
    other.mkdir()
    (other / "c.txt").write_text("gamma\n", encoding="utf-8")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    settings = {"remote": {"auto_sync": True}}
    ide, service = make_remote(tmp_path / "studio", settings=lambda: settings)
    try:
        connection = _connection(service, remote_root)
        connection_id = connection["id"]
        workspace = service.open_workspace(connection_id, path="project")
        workspace_id = workspace["id"]
        service.sync_workspace(workspace_id, direction="pull")
        quiet = service.open_workspace(connection_id, path="other")
        quiet_id = quiet["id"]
        service.sync_workspace(quiet_id, direction="pull")
        service.update_workspace(quiet_id, {"auto_sync": False})

        ide.write_file(workspace_id, "a.txt", "auto push\n", version=None, force=True)
        wait_for(lambda: (project / "a.txt").read_text(encoding="utf-8") == "auto push\n",
                 timeout=10)
        ide.write_file(workspace_id, "new.txt", "new auto\n", force=True)
        wait_for(lambda: (project / "new.txt").is_file(), timeout=10)
        wait_for(lambda: service.workspace_status(workspace_id)["files_tracked"] == 2,
                 timeout=10)

        # A quiet workspace does not push while the auto workspace is active.
        ide.write_file(quiet_id, "c.txt", "changed quietly\n", version=None, force=True)
        ide.write_file(workspace_id, "sentinel.txt", "sentinel\n", force=True)
        wait_for(lambda: (project / "sentinel.txt").is_file(), timeout=10)
        wait_for(lambda: service.workspace_status(workspace_id)["files_tracked"] == 3,
                 timeout=10)
        assert (other / "c.txt").read_text(encoding="utf-8") == "gamma\n"

        # Remote edits win conflict protection: the local save is not uploaded.
        (project / "sentinel.txt").write_text("remote wins\n", encoding="utf-8")
        time.sleep(0.02)
        ide.write_file(workspace_id, "sentinel.txt", "local loses\n", version=None, force=True)
        wait_for(lambda: "sentinel.txt" in service.workspace_status(
            workspace_id)["pending_conflicts"], timeout=10)
        assert (project / "sentinel.txt").read_text(encoding="utf-8") == "remote wins\n"

        ide.delete_file(workspace_id, "new.txt")
        wait_for(lambda: not (project / "new.txt").exists(), timeout=10)
        state = service.workspace_status(workspace_id)
        assert state["last_auto_error"] == ""
    finally:
        service.close()


def test_ide_agent_remote_tools_are_gated_and_dispatch(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    (remote_root / "project").mkdir(parents=True)
    (remote_root / "project" / "a.txt").write_text("alpha\n", encoding="utf-8")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    settings = {"allow_os_access": True, "remote": {"auto_sync": False}}
    ide, service = make_remote(tmp_path / "studio", settings=lambda: settings)
    try:
        connection = _connection(service, remote_root, protocol="ssh")
        connection_id = connection["id"]
        workspace = ide.create_workspace("Local")
        workspace_id = workspace["id"]
        tools = {tool["id"]: tool for tool in ide._tools_for_mode("auto", workspace_id)}
        assert {"remote.list", "remote.read", "remote.search", "remote.write",
                "remote.exec", "remote.sync"} <= set(tools)
        ask_tools = {tool["id"] for tool in ide._tools_for_mode("ask", workspace_id)}
        assert {"remote.list", "remote.read", "remote.search"} <= ask_tools
        assert "remote.write" not in ask_tools and "remote.exec" not in ask_tools

        run = type("Run", (), {"id": "ide-run", "cancelled": threading.Event()})()
        session = {"id": "ide-session", "changes": {}, "mode": "auto"}

        def call(tool_id, arguments):
            return ide._execute_defined_tool(
                run, workspace_id, session, tools[tool_id], tool_id, arguments, [])

        observation, ok, _, _ = call("remote.list", {})
        assert ok is True
        assert any(item["id"] == connection_id for item in observation["connections"])
        observation, ok, _, _ = call("remote.list", {"connection_id": connection_id})
        assert ok is True and "project" in {item["name"] for item in observation["entries"]}
        observation, ok, _, _ = call(
            "remote.read", {"connection_id": connection_id, "path": "project/a.txt"})
        assert ok is True and observation["content"] == "alpha\n"
        observation, ok, _, _ = call(
            "remote.write", {"connection_id": connection_id,
                             "path": "project/tool.txt", "content": "tool write\n"})
        assert ok is True
        assert (remote_root / "project" / "tool.txt").read_text() == "tool write\n"
        observation, ok, _, _ = call(
            "remote.search", {"connection_id": connection_id, "query": "tool write"})
        assert ok is True and observation["matches"][0]["path"] == "project/tool.txt"
        observation, ok, _, _ = call(
            "remote.exec", {"connection_id": connection_id,
                            "command": "printf tool-exec", "cwd": "project"})
        assert ok is True, observation
        assert observation["stdout"] == "tool-exec"

        settings["allow_os_access"] = False
        assert not any(tool["id"].startswith("remote.")
                       for tool in ide._tools_for_mode("auto", workspace_id))
        observation, ok, _, _ = call(
            "remote.read", {"connection_id": connection_id, "path": "project/a.txt"})
        assert ok is False and "OS access" in observation["error"]
    finally:
        service.close()


def test_chat_tools_expose_remote_only_with_os_access(tmp_path, monkeypatch):
    from mariana.studio.chat_tools import tool_definitions, tool_executor

    remote_root = tmp_path / "remote"
    (remote_root / "project").mkdir(parents=True)
    (remote_root / "project" / "a.txt").write_text("alpha\n", encoding="utf-8")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    _ide, service = make_remote(
        tmp_path / "studio", settings=lambda: {"allow_os_access": True})
    try:
        connection = _connection(service, remote_root, protocol="ssh")
        connection_id = connection["id"]
        no_os = {tool["id"] for tool in tool_definitions(True, False, True, False)}
        assert not any(item.startswith("remote.") for item in no_os)
        tools = {tool["id"]: tool for tool in tool_definitions(True, False, True, True)}
        assert {"remote.list", "remote.read", "remote.search", "remote.write",
                "remote.exec"} <= set(tools)
        execute = tool_executor(
            tmp_path / "studio", tmp_path / "chat-workspace", list(tools.values()),
            threading.Event(), True, run_id="chat-test", remote=service)
        observation, ok = execute({"id": "a1"}, "remote.list", {})
        assert ok is True
        assert any(item["id"] == connection_id for item in observation["connections"])
        observation, ok = execute(
            {"id": "a2"}, "remote.read",
            {"connection_id": connection_id, "path": "project/a.txt"})
        assert ok is True and observation["content"] == "alpha\n"
        observation, ok = execute(
            {"id": "a3"}, "remote.write",
            {"connection_id": connection_id, "path": "project/b.txt",
             "content": "chat write\n"})
        assert ok is True
        assert (remote_root / "project" / "b.txt").read_text() == "chat write\n"
        observation, ok = execute(
            {"id": "a4"}, "remote.exec",
            {"connection_id": connection_id, "command": "printf chat-exec"})
        assert ok is True and observation["stdout"] == "chat-exec"
        observation, ok = execute(
            {"id": "a5"}, "remote.read", {"connection_id": connection_id})
        assert ok is False and "connection_id and a path" in observation["error"]
    finally:
        service.close()


def test_sync_job_reports_progress_and_completion(tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    (remote_root / "project").mkdir(parents=True)
    (remote_root / "project" / "a.txt").write_text("alpha\n", encoding="utf-8")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    jobs = JobRegistry()
    ide, service = make_remote(
        tmp_path / "studio", settings=lambda: {"remote": {"auto_sync": False}}, jobs=jobs)
    try:
        connection = _connection(service, remote_root)
        workspace = service.open_workspace(connection["id"], path="project")
        started = service.start_sync(workspace["id"], direction="pull")
        job_id = started["job"]["id"]
        wait_for(lambda: jobs.get(job_id)["status"] == "completed", timeout=15)
        job = jobs.get(job_id)
        assert job["result"]["downloaded"] == 1
        assert job["progress"]["percent"] == 100.0
        assert (ide.workspace_path(workspace["id"]) / "a.txt").read_text() == "alpha\n"
    finally:
        service.close()
