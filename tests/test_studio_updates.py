"""Release checks and one-at-a-time update jobs in Studio."""

from __future__ import annotations

import json

import pytest

from mariana import packaging, update as update_module
from mariana.studio.errors import ConflictError
from mariana.studio.jobs import JobRegistry
from mariana.studio.updates import UpdateService
from tests.helpers import wait_for

RELEASE = {
    "tag": "9.9.9",
    "version": "9.9.9",
    "name": "v9.9.9",
    "url": "https://github.com/CYFARE/Mariana-Studio/releases/tag/9.9.9",
    "notes": "",
    "published_at": "",
    "prerelease": False,
}


def make_service(tmp_path, **settings):
    (tmp_path / ".git").mkdir(exist_ok=True)
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
    registry = JobRegistry()
    service = UpdateService(
        tmp_path, registry, lambda: {"check_for_updates": True, **settings},
    )
    service.fetch = lambda timeout=10: dict(RELEASE)
    return service, registry


def checked(service):
    service.start_check(force=True)
    return wait_for(lambda: (lambda status: status if not status["checking"] else None)(service.status()))


def test_status_starts_one_background_check_and_caches_it(tmp_path):
    service, _ = make_service(tmp_path)
    calls = []

    def fetch(timeout=10):
        calls.append(1)
        return dict(RELEASE)

    service.fetch = fetch
    status = checked(service)
    assert status["update_available"] is True
    assert status["latest_version"] == "9.9.9"
    assert status["git"]["checkout"] is True
    assert len(calls) == 1

    service.status()
    assert len(calls) == 1  # cached for CACHE_SECONDS


def test_auto_check_can_be_disabled_without_blocking_manual_checks(tmp_path):
    service, _ = make_service(tmp_path, check_for_updates=False)
    calls = []
    service.fetch = lambda timeout=10: calls.append(1) or dict(RELEASE)

    status = service.status()
    assert status["auto_check"] is False and status["checking"] is False
    assert calls == []

    status = checked(service)
    assert status["update_available"] is True
    assert calls == [1]


def test_apply_runs_a_job_and_requests_a_restart(tmp_path):
    service, registry = make_service(tmp_path)
    checked(service)
    commands = []

    def run(command, on_line=None):
        commands.append(command)
        if "--porcelain" in command:
            return 0, ""
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if "merge" in command:
            (tmp_path / "VERSION.txt").write_text("9.9.9", encoding="utf-8")
        return 0, "ok"

    service.run_git = run
    started = service.apply()
    assert started["started"] is True
    job = wait_for(lambda: (lambda snapshot: snapshot if not snapshot["active"] else None)(
        registry.get(started["job"]["id"])))
    assert job["status"] == "completed"
    assert job["result"]["version"] == "9.9.9"
    assert job["result"]["restart_required"] is True
    assert ["git", "merge", "--ff-only", "origin/main"] in commands
    assert service.status()["restart_required"] is True


def test_a_failed_check_backs_off_and_a_forced_check_still_runs(tmp_path):
    service, _ = make_service(tmp_path)
    calls = []

    def offline(timeout=10):
        calls.append(1)
        raise RuntimeError("offline")

    service.fetch = offline
    service.start_check(force=True)
    status = wait_for(lambda: (lambda value: value if not value["checking"] else None)(
        service.status()))
    assert status["error"] and status["retry_in"] > 0
    assert service.start_check() is False
    assert service.start_check(force=True) is True
    wait_for(lambda: (lambda value: value if not value["checking"] else None)(
        service.status()))
    assert len(calls) == 2


def test_a_failed_check_retries_after_the_backoff_despite_the_error_cache(tmp_path):
    service, _ = make_service(tmp_path)
    calls = []

    def offline(timeout=10):
        calls.append(1)
        raise RuntimeError("offline")

    service.fetch = offline
    service.start_check(force=True)
    wait_for(lambda: (lambda value: value if not value["checking"] else None)(
        service.status()))

    # The failure is still cached for ten minutes, but its retry window has passed.
    service._retry_at = 0.0
    assert service.start_check() is True
    wait_for(lambda: (lambda value: value if not value["checking"] else None)(
        service.status()))
    assert len(calls) == 2


def test_a_cancelled_update_still_restores_the_stashed_changes(tmp_path):
    from mariana.studio.jobs import JobCancelled

    service, registry = make_service(tmp_path)
    job = registry.create("update", "Update Mariana Studio")
    restored = []

    def fake_run(job, command, *, cwd=None, env=None, on_line=None, check_cancel=True):
        if check_cancel and job.cancel_requested:
            raise JobCancelled()
        if "--porcelain" in command:
            on_line(" M mariana/cli.py")
            return 0
        if "--abbrev-ref" in command:
            on_line("main")
            return 0
        if command[:3] == ["git", "stash", "push"]:
            on_line("Saved working directory")
            return 0
        if "fetch" in command:
            job.cancel_requested = True
            on_line("fatal: terminated by the user")
            return 1
        if command[:3] == ["git", "stash", "pop"]:
            restored.append(command)
            on_line("Dropped refs/stash@{0}")
            return 0
        raise AssertionError(command)

    service.run_git = None
    service.registry.run_process = fake_run
    with pytest.raises(RuntimeError, match="Fetching from GitHub failed"):
        service._apply_job(job)
    assert restored == [["git", "stash", "pop"]]


def test_a_no_op_update_does_not_clear_a_pending_restart(tmp_path, monkeypatch):
    import mariana.studio.updates as updates

    service, registry = make_service(tmp_path)
    service._restart_required = True
    monkeypatch.setattr(updates, "apply_update", lambda *args, **kwargs: {
        "previous_version": "2.3.0", "version": "2.3.0", "branch": "main",
        "updated": False, "restart_required": False, "stashed": False, "restored": True,
    })

    job = registry.create("update", "Update Mariana Studio")
    service._apply_job(job)
    assert service._restart_required is True
    assert "up to date" in job.stage.lower()


def test_apply_stashes_a_dirty_checkout_instead_of_refusing(tmp_path):
    service, registry = make_service(tmp_path)
    checked(service)
    commands = []

    def dirty(command, on_line=None):
        commands.append(command)
        if "--porcelain" in command:
            return 0, " M mariana/cli.py\n"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        return 0, ""

    service.run_git = dirty
    applied = service.apply()
    assert applied["started"] is True
    job = wait_for(lambda: next(
        (item for item in registry.list()
         if item.get("kind") == "update" and not item.get("active")), None))
    assert job["status"] == "completed"
    assert any(command[:3] == ["git", "stash", "push"] for command in commands)
    assert ["git", "stash", "pop"] in commands


def test_apply_requires_a_finished_check_and_an_available_release(tmp_path):
    service, _ = make_service(tmp_path)
    with pytest.raises(ConflictError, match="has not checked"):
        service.apply()

    service._result = {
        "local_version": "2.3.0", "latest_version": "2.3.0", "update_available": False,
        "release": None, "checked_at": 0, "error": None, "ok": True,
    }
    with pytest.raises(ConflictError, match="already up to date"):
        service.apply()


def test_the_automatic_wait_honours_the_failure_backoff(tmp_path, monkeypatch):
    import mariana.studio.updates as updates

    service, _ = make_service(tmp_path)
    monkeypatch.setattr(service, "_interval", lambda: 3600.0)
    monkeypatch.setattr(updates.time, "monotonic", lambda: 1000.0)
    service._retry_at = 1120.0
    assert service._next_wait() == 120.0
    service._retry_at = 1000.2
    assert service._next_wait() == 1.0
    service._retry_at = 0.0
    assert service._next_wait() == 3600.0


def test_apply_does_not_blame_detached_head_for_other_failures(tmp_path, monkeypatch):
    import mariana.studio.updates as updates

    service, _ = make_service(tmp_path)
    service.run_git = lambda command, on_line=None: (0, "")
    service._result = {
        "local_version": "2.3.0", "latest_version": "9.9.9",
        "update_available": True, "release": dict(RELEASE),
        "checked_at": 0, "error": None, "ok": True,
    }
    monkeypatch.setattr(updates, "preflight_update", lambda root, runner=None: {
        "ok": False, "detached": False, "reasons": ["Reading the checkout failed"],
    })
    with pytest.raises(ConflictError) as caught:
        service.apply()
    message = str(caught.value)
    assert "Reading the checkout failed" in message
    assert "detached" not in message.lower()


def test_apply_runs_preflight_outside_the_manager_lock(tmp_path):
    import threading
    import types

    service, _ = make_service(tmp_path)
    service._result = {
        "local_version": "2.3.0", "latest_version": "9.9.9",
        "update_available": True, "release": dict(RELEASE),
        "checked_at": 0, "error": None, "ok": True,
    }

    class Registry:
        def list(self):
            return []

        def active(self, kind):
            return []

        def create(self, kind, title, meta=None):
            return types.SimpleNamespace(
                snapshot=lambda: {"id": "job-1", "kind": kind, "active": True})

        def start(self, job, target):
            self.started = (job, target)

    service.registry = Registry()
    entered, release = threading.Event(), threading.Event()

    def runner(command, on_line=None):
        entered.set()
        assert release.wait(2)
        return 0, "" if "--porcelain" in command else "main\n"

    service.run_git = runner
    applied, seen = {}, {}
    applier = threading.Thread(
        target=lambda: applied.setdefault("value", service.apply()), daemon=True)
    applier.start()
    assert entered.wait(2), "apply did not reach the git preflight"

    reader = threading.Thread(
        target=lambda: seen.setdefault("value", service.status()), daemon=True)
    reader.start()
    reader.join(1.5)
    blocked = reader.is_alive()
    release.set()
    applier.join(3)
    reader.join(3)

    assert not blocked, "status blocked on the manager lock during the git preflight"
    assert seen["value"]["local_version"] == "2.3.0"
    assert applied["value"]["started"] is True


# ---------------------------------------------------------------------------
# Packaged self-updates
# ---------------------------------------------------------------------------
def _packaged_service(tmp_path, monkeypatch, fmt="appimage"):
    target = tmp_path / f"mstudio-2.4.4-linux-{packaging.architecture()}.AppImage"
    target.write_bytes(b"old")
    monkeypatch.setenv("MARIANA_INSTALL_FORMAT", fmt)
    if fmt == "appimage":
        monkeypatch.setenv("APPIMAGE", str(target))
    monkeypatch.delenv("MARIANA_NO_RESTART", raising=False)
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "VERSION.txt").write_text("2.4.4", encoding="utf-8")
    return data_root, target


def _release_with_assets(*, formats=("appimage",), platform=None, version="9.9.9"):
    assets = []
    for fmt in formats:
        name = packaging.asset_name(version, fmt, platform, packaging.architecture())
        assets.append({
            "name": name,
            "url": "https://github.com/CYFARE/Mariana-Studio/releases/download/"
                   f"{version}/{name}",
            "size": 123,
        })
    return {**RELEASE, "version": version, "tag": f"v{version}", "assets": assets}


def test_packaged_status_reports_the_install_format_and_asset(tmp_path, monkeypatch):
    data_root, target = _packaged_service(tmp_path, monkeypatch)
    release = _release_with_assets()
    service = UpdateService(data_root, JobRegistry(),
                            lambda: {"check_for_updates": True})
    service.fetch = lambda timeout=10: dict(release)
    status = checked(service)
    assert status["install"]["format"] == "appimage"
    assert status["install"]["can_self_update"] is True
    assert status["install"]["target"] == str(target.resolve())
    assert status["preflight"]["ok"] is True
    assert status["preflight"]["asset"] == release["assets"][0]["name"]
    assert status["restart_command"] == f"{target} studio"
    assert status["git"]["checkout"] is False


def test_packaged_apply_refuses_when_the_release_has_no_asset(tmp_path, monkeypatch):
    data_root, _target = _packaged_service(tmp_path, monkeypatch)
    release = {**RELEASE, "assets": []}
    service = UpdateService(data_root, JobRegistry(),
                            lambda: {"check_for_updates": True})
    service.fetch = lambda timeout=10: dict(release)
    status = checked(service)
    assert status["preflight"]["ok"] is False
    assert "has no" in "; ".join(status["preflight"]["reasons"])
    with pytest.raises(ConflictError, match="cannot update automatically"):
        service.apply()


def test_packaged_apply_runs_the_asset_job_and_requests_auto_restart(tmp_path, monkeypatch):
    import mariana.studio.updates as updates

    data_root, target = _packaged_service(tmp_path, monkeypatch)
    release = _release_with_assets()
    asset = release["assets"][0]["name"]
    service = UpdateService(data_root, JobRegistry(),
                            lambda: {"check_for_updates": True})
    service.fetch = lambda timeout=10: dict(release)
    checked(service)
    calls = []

    def fake_apply(root, release_arg, *, plan=None, work_directory=None, **kwargs):
        calls.append({"root": root, "release": release_arg, "plan": plan,
                      "work": work_directory})
        target.write_bytes(b"new")
        return {"previous_version": "2.4.4", "version": "9.9.9", "updated": True,
                "restart_required": True, "format": "appimage", "asset": asset,
                "target": str(target), "launcher": [str(target), "studio"],
                "restart_command": f"{target} studio"}

    monkeypatch.setattr(updates, "apply_packaged_update", fake_apply)
    started = service.apply()
    assert started["started"] is True
    job = wait_for(lambda: (lambda snapshot: snapshot if not snapshot["active"] else None)(
        service.registry.get(started["job"]["id"])))
    assert job["status"] == "completed"
    assert job["result"]["version"] == "9.9.9"
    assert job["result"]["auto_restart"] is True
    assert job["meta"]["format"] == "appimage" and job["meta"]["asset"] == asset
    assert calls and calls[0]["plan"]["asset"] == asset
    assert target.read_bytes() == b"new"
    status = service.status()
    assert status["restart_required"] is True
    assert status["local_version"] == "9.9.9"
    finished = wait_for(lambda: (lambda value: value if not value["checking"] else None)(
        service.status()))
    assert finished["local_version"] == "9.9.9"
    assert finished["update_available"] is False


def test_packaged_job_does_not_request_auto_restart_when_disabled(tmp_path, monkeypatch):
    import mariana.studio.updates as updates

    data_root, _target = _packaged_service(tmp_path, monkeypatch)
    monkeypatch.setenv("MARIANA_NO_RESTART", "1")
    release = _release_with_assets()
    service = UpdateService(data_root, JobRegistry(),
                            lambda: {"check_for_updates": True})
    monkeypatch.setattr(updates, "apply_packaged_update",
                        lambda *args, **kwargs: {
                            "previous_version": "2.4.4", "version": "9.9.9",
                            "updated": True, "restart_required": True,
                            "format": "appimage", "asset": release["assets"][0]["name"],
                            "target": "", "launcher": [], "restart_command": ""})
    job = service.registry.create("update", "Update Mariana Studio")
    outcome = service._apply_packaged_job(job, release, {"asset": "x"})
    assert outcome["auto_restart"] is False


def test_packaged_restart_relaunches_the_outer_appimage(tmp_path, monkeypatch):
    import mariana.studio.updates as updates

    data_root, target = _packaged_service(tmp_path, monkeypatch)
    monkeypatch.setenv("MARIANA_LAUNCHER_COMMAND", json.dumps(
        [str(target), "studio", "--port", "9001"]))
    service = UpdateService(data_root, JobRegistry(), lambda: {})
    calls = []
    monkeypatch.setattr(
        updates, "relaunch_process",
        lambda command, install_format: calls.append((command, install_format)))
    monkeypatch.setattr(updates.time, "sleep", lambda seconds: None)
    result = service.restart()
    assert result["restarting"] is True
    assert result["command"] == f"{target} studio --port 9001"
    wait_for(lambda: calls)
    assert calls == [([str(target), "studio", "--port", "9001"], "appimage")]
    assert service.status()["restart_command"] == f"{target} studio --port 9001"


def test_flatpak_without_host_bridge_reports_an_actionable_reason(tmp_path, monkeypatch):
    data_root, _target = _packaged_service(tmp_path, monkeypatch, fmt="flatpak")
    monkeypatch.setattr(update_module, "_which", lambda name, which=None: None)
    service = UpdateService(data_root, JobRegistry(),
                            lambda: {"check_for_updates": True})
    service.fetch = lambda timeout=10: dict(_release_with_assets(formats=("flatpak",)))
    status = checked(service)
    assert status["install"]["format"] == "flatpak"
    assert status["install"]["can_self_update"] is False
    assert status["preflight"]["ok"] is False
    assert "flatpak-spawn" in "; ".join(status["preflight"]["reasons"])
    with pytest.raises(ConflictError, match="cannot update automatically"):
        service.apply()
