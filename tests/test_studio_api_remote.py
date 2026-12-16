"""Remote server and remote-folder HTTP routes."""

from __future__ import annotations

import os

import pytest

from tests.helpers import request, request_error, studio, wait_for
from tests.remote_helpers import fake_openssh

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX OpenSSH test doubles")


def _wait_job(base: str, job_id: str, timeout: float = 15):
    def finished():
        job = request(base + f"/api/jobs/{job_id}")["job"]
        return job if job["status"] in {"completed", "failed", "cancelled"} else None

    job = wait_for(finished, timeout=timeout)
    assert job["status"] == "completed", job
    return job


def test_remote_connection_routes_and_secret_redaction(tmp_path, monkeypatch):
    remote_root = tmp_path / "server"
    (remote_root / "project" / "sub").mkdir(parents=True)
    (remote_root / "project" / "a.txt").write_text("alpha\n", encoding="utf-8")
    (remote_root / "project" / "sub" / "b.txt").write_text("beta\n", encoding="utf-8")
    log_path, _bin = fake_openssh(monkeypatch, tmp_path, remote_root)
    key = tmp_path / "id_rsa"
    key.write_text("dummy", encoding="utf-8")
    with studio(tmp_path) as (server, base):
        overview = request(base + "/api/remote")
        assert overview["enabled"] is True
        assert {item["id"] for item in overview["protocols"]} >= {
            "ssh", "sftp", "scp", "ftp", "ftps"}
        assert set(overview["binaries"]) == {"ssh", "sftp", "scp", "paramiko"}

        created = request(base + "/api/remote/connections", {
            "name": "Server", "protocol": "ssh", "host": "example.test",
            "username": "deploy", "auth": "key", "key_path": str(key),
            "base_path": str(remote_root),
        })
        connection = created["connection"]
        connection_id = connection["id"]
        assert connection["has_password"] is False
        assert "password" not in connection

        listed = request(base + "/api/remote/connections")
        assert [item["id"] for item in listed["connections"]] == [connection_id]
        one = request(base + f"/api/remote/connections/{connection_id}")
        assert one["connection"]["host"] == "example.test"

        updated = request(base + f"/api/remote/connections/{connection_id}", {
            "name": "Renamed server", "password": "secret-new-password",
        }, method="PUT")
        assert updated["connection"]["name"] == "Renamed server"
        assert updated["connection"]["has_password"] is True
        assert "secret-new-password" not in str(updated)
        stored = (tmp_path / "agent-workspace" / "remote" / "connections.json").read_text(
            encoding="utf-8")
        assert "secret-new-password" not in stored and "enc:v1:" in stored
        assert updated["connection"]["auth"] == "key"

        tested = request(base + f"/api/remote/connections/{connection_id}/test", {})
        assert tested["ok"] is True and tested["entries"] == 1

        listing = request(
            base + f"/api/remote/connections/{connection_id}/ls?path=project")
        assert {item["name"] for item in listing["entries"]} == {"sub", "a.txt"}
        stat = request(
            base + f"/api/remote/connections/{connection_id}/stat?path=project/a.txt")
        assert stat["size"] == 6 and stat["kind"] == "file"
        tree = request(
            base + f"/api/remote/connections/{connection_id}/tree?path=project")
        assert {item["path"] for item in tree["entries"]} == {
            "project/sub", "project/a.txt", "project/sub/b.txt"}

        read = request(
            base + f"/api/remote/connections/{connection_id}/file?path=project/a.txt")
        assert read["content"] == "alpha\n" and read["binary"] is False

        written = request(
            base + f"/api/remote/connections/{connection_id}/file", {
                "path": "project/new.txt", "content": "remote api\n",
            }, method="PUT")
        assert written["file"]["written"] is True
        assert (remote_root / "project" / "new.txt").read_text() == "remote api\n"
        binary = request(
            base + f"/api/remote/connections/{connection_id}/file", {
                "path": "project/new.bin", "content_base64": "AAEC",
            }, method="PUT")
        assert binary["file"]["size"] == 3

        folder = request(base + f"/api/remote/connections/{connection_id}/folder", {
            "path": "project/generated/deep",
        })
        assert folder["created"] is True
        moved = request(base + f"/api/remote/connections/{connection_id}/move", {
            "source": "project/new.txt", "destination": "project/generated/moved.txt"})
        assert moved["moved"] is True
        found = request(base + f"/api/remote/connections/{connection_id}/search", {
            "query": "remote api", "path": "project"})
        assert found["matches"][0]["path"] == "project/generated/moved.txt"

        status, error = request_error(
            base + f"/api/remote/connections/{connection_id}/ls?path=../escape")
        assert status == 400 and "inside the connection" in error["error"]
        status, error = request_error(
            base + f"/api/remote/connections/{connection_id}/file?path=missing.txt")
        assert status == 404

        deleted = request(
            base + f"/api/remote/connections/{connection_id}/file"
                 "?path=project/generated&recursive=1", method="DELETE")
        assert deleted["deleted"] is True and deleted["removed"] == 3
        assert not (remote_root / "project" / "generated").exists()

        # Remote commands require the server-wide OS access opt-in.
        status, error = request_error(
            base + f"/api/remote/connections/{connection_id}/exec", {"command": "echo hi"})
        assert status == 503 and "disabled" in error["error"]
        request(base + "/api/settings", {"allow_os_access": True}, method="PUT")
        result = request(
            base + f"/api/remote/connections/{connection_id}/exec", {
                "command": "printf api-exec", "cwd": "project",
            })
        assert result["result"]["exit_code"] == 0
        assert result["result"]["stdout"] == "api-exec"

        removed = request(
            base + f"/api/remote/connections/{connection_id}", method="DELETE")
        assert removed["deleted"] is True
        status, error = request_error(base + f"/api/remote/connections/{connection_id}")
        assert status == 404
        assert "Remote connection not found" in error["error"]


def test_remote_workspace_routes_sync_and_ide_integration(tmp_path, monkeypatch):
    remote_root = tmp_path / "server"
    project = remote_root / "project"
    (project / "sub").mkdir(parents=True)
    (project / "a.txt").write_text("alpha\n", encoding="utf-8")
    (project / "sub" / "b.txt").write_text("beta\n", encoding="utf-8")
    fake_openssh(monkeypatch, tmp_path, remote_root)
    key = tmp_path / "id_rsa"
    key.write_text("dummy", encoding="utf-8")
    with studio(tmp_path) as (server, base):
        request(base + "/api/settings", {"remote": {"auto_sync": True}}, method="PUT")
        connection = request(base + "/api/remote/connections", {
            "name": "Workspace server", "protocol": "sftp", "host": "example.test",
            "username": "deploy", "auth": "key", "key_path": str(key),
            "base_path": str(remote_root),
        })["connection"]
        opened = request(base + "/api/remote/workspaces", {
            "connection_id": connection["id"], "path": "project",
            "name": "Remote project",
        })
        workspace = opened["workspace"]
        workspace_id = workspace["id"]
        assert workspace["remote"]["connection_id"] == connection["id"]
        assert opened["sync"]["job"]["kind"] == "remote-sync"
        _wait_job(base, opened["sync"]["job"]["id"])

        remote_workspaces = request(base + "/api/remote/workspaces")["workspaces"]
        matched = [item for item in remote_workspaces if item["id"] == workspace_id]
        assert len(matched) == 1
        assert matched[0]["remote_status"]["files_tracked"] == 2
        assert matched[0]["remote_status"]["connection_missing"] is False
        status = request(base + f"/api/remote/workspaces/{workspace_id}")
        assert status["files_tracked"] == 2 and status["connection"]["id"] == connection["id"]

        ide_workspaces = request(base + "/api/ide/workspaces")["workspaces"]
        ide_item = next(item for item in ide_workspaces if item["id"] == workspace_id)
        assert ide_item["remote"]["path"] == "project"
        tree = request(base + f"/api/ide/workspaces/{workspace_id}/tree")
        paths = {item["path"] for item in tree["children"]}
        assert "a.txt" in paths and "sub" in paths
        file_data = request(
            base + f"/api/ide/workspaces/{workspace_id}/file?path=a.txt")
        assert file_data["content"] == "alpha\n"

        # Saving through the IDE pushes to the remote in the background.
        request(base + f"/api/ide/workspaces/{workspace_id}/file", {
            "path": "saved.txt", "content": "saved in IDE\n", "force": True,
        }, method="PUT")
        wait_for(lambda: (project / "saved.txt").is_file(), timeout=10)
        assert (project / "saved.txt").read_text() == "saved in IDE\n"

        request(base + f"/api/ide/workspaces/{workspace_id}/file?path=a.txt",
                method="DELETE")
        wait_for(lambda: not (project / "a.txt").exists(), timeout=10)

        # Manual sync through the job registry reports a dry-run plan.
        (project / "pulled.txt").write_text("pulled\n", encoding="utf-8")
        plan = request(base + f"/api/remote/workspaces/{workspace_id}/sync", {
            "direction": "both", "dry_run": True})
        job = _wait_job(base, plan["job"]["id"])
        assert job["result"]["dry_run"] is True
        assert job["result"]["planned"]["download"] == 1
        assert not (
            tmp_path / "agent-workspace" / "ide" / "workspaces" / workspace_id
            / "pulled.txt").exists()

        pulled = request(base + f"/api/remote/workspaces/{workspace_id}/sync", {
            "direction": "pull"})
        _wait_job(base, pulled["job"]["id"])
        assert (
            tmp_path / "agent-workspace" / "ide" / "workspaces" / workspace_id
            / "pulled.txt").read_text() == "pulled\n"

        updated = request(base + f"/api/remote/workspaces/{workspace_id}", {
            "auto_sync": False, "exclude": ["*.tmp"],
        }, method="PUT")
        assert updated["workspace"]["remote"]["auto_sync"] is False
        assert updated["workspace"]["remote"]["exclude"] == ["*.tmp"]

        # A linked connection requires force to delete.
        status, error = request_error(
            base + f"/api/remote/connections/{connection['id']}", method="DELETE")
        assert status == 409
        detached = request(base + f"/api/remote/workspaces/{workspace_id}/detach", {})
        assert "remote" not in detached["workspace"]
        deleted = request(
            base + f"/api/remote/connections/{connection['id']}", method="DELETE")
        assert deleted["deleted"] is True

        # Deleting the workspace removes its mirror and sync state.
        request(base + f"/api/ide/workspaces/{workspace_id}", method="DELETE")
        assert not (
            tmp_path / "agent-workspace" / "ide" / "workspaces" / workspace_id).exists()
        assert not (
            tmp_path / "agent-workspace" / "remote" / "state"
            / f"{workspace_id}.json").exists()
