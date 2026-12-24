"""Version comparison and the git update used by ``mariana update``."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from mariana import __version__, packaging, update
from mariana.studio.errors import ConflictError
from mariana.studio.jobs import JobRegistry
from mariana.studio.updates import UpdateService
from mariana.update import (
    UpdateError,
    apply_update,
    check_for_update,
    is_newer,
    local_version,
    preflight_update,
    version_tuple,
)
from tests.helpers import wait_for

RELEASE = {
    "tag": "9.9.9",
    "version": "9.9.9",
    "name": "v9.9.9",
    "url": "https://github.com/CYFARE/Mariana-Studio/releases/tag/9.9.9",
    "notes": "Release notes",
    "published_at": "",
    "prerelease": False,
}


def test_versions_compare_numerically_not_lexically():
    assert version_tuple("v2.10.0") == (2, 10, 0)
    assert version_tuple("release-2.4") == (2, 4)
    assert version_tuple("nightly") == ()
    assert is_newer("2.10.0", "2.9.9")
    assert is_newer("v2.4", "2.3.0")
    assert not is_newer("2.3.0", "2.3")
    assert not is_newer("2.2.9", "2.3.0")
    assert not is_newer("nightly", "2.3.0")


def test_local_version_prefers_the_version_file_then_the_package(tmp_path):
    assert local_version(tmp_path) == __version__
    (tmp_path / "VERSION.txt").write_text("9.9.9\n", encoding="utf-8")
    assert local_version(tmp_path) == "9.9.9"
    (tmp_path / "VERSION.txt").write_text(
        "<<<<<<< Updated upstream\n9.9.9\n=======\n2.3.0\n>>>>>>> Stashed changes\n",
        encoding="utf-8")
    assert local_version(tmp_path) == "9.9.9"


def test_check_reports_a_newer_release(tmp_path):
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
    result = check_for_update(tmp_path, fetch=lambda timeout=10: dict(RELEASE))
    assert result["ok"] is True and result["error"] is None
    assert result["update_available"] is True
    assert result["latest_version"] == "9.9.9"
    assert result["release"]["url"].endswith("9.9.9")


def test_check_keeps_network_errors_as_data(tmp_path):
    def offline(timeout=10):
        raise UpdateError("offline")

    result = check_for_update(tmp_path, fetch=offline)
    assert result["ok"] is False
    assert result["update_available"] is False
    assert "offline" in result["error"]


def test_fetch_latest_release_parses_tags_and_hides_the_v(monkeypatch):
    payload = json.dumps({
        "tag_name": "v9.9.9", "name": "v9.9.9", "html_url": RELEASE["url"],
        "body": "Notes", "published_at": "2026-01-01T00:00:00Z", "prerelease": False,
    }).encode("utf-8")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, limit):
            return payload

    monkeypatch.setattr(update.urllib.request, "urlopen",
                        lambda request, timeout: Response())
    release = update.fetch_latest_release()
    assert release["tag"] == "v9.9.9"
    assert release["version"] == "9.9.9"
    assert release["url"] == RELEASE["url"]
    assert release["notes"] == "Notes"


def test_run_git_forces_c_locale_and_never_prompts(monkeypatch):
    captured = {}

    class Output:
        def __iter__(self):
            return iter(["one line\n"])

        def close(self):
            captured["closed"] = True

    class Process:
        stdout = Output()

        def wait(self):
            return 0

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return Process()

    monkeypatch.setattr(update.subprocess, "Popen", fake_popen)
    code, output = update.run_git(["git", "status"])
    assert (code, output) == (0, "one line")
    assert captured["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert captured["env"]["LC_ALL"] == "C"
    assert captured["env"]["LANGUAGE"] == "C"
    assert captured["closed"] is True


def test_run_git_stops_the_child_when_the_output_callback_fails(monkeypatch):
    state = {"terminated": False, "closed": False}

    class Output:
        def __iter__(self):
            return iter(["one line\n"])

        def close(self):
            state["closed"] = True

    class Process:
        stdout = Output()

        def poll(self):
            return None

        def terminate(self):
            state["terminated"] = True

        def kill(self):
            state["killed"] = True

        def wait(self, timeout=None):
            return -15

    monkeypatch.setattr(update.subprocess, "Popen",
                        lambda command, **kwargs: Process())

    def closed_pipe(line):
        raise BrokenPipeError("the reader went away")

    with pytest.raises(BrokenPipeError):
        update.run_git(["git", "status"], closed_pipe)
    assert state["terminated"] is True
    assert state["closed"] is True


def test_apply_update_fast_forwards_a_clean_checkout(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
    commands, steps = [], []

    def runner(command, on_line=None):
        commands.append(command)
        if "--porcelain" in command:
            return 0, ""
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if "fetch" in command:
            return 0, "From github.com/CYFARE/Mariana-Studio"
        if "merge" in command:
            (tmp_path / "VERSION.txt").write_text("9.9.9", encoding="utf-8")
            return 0, "Fast-forward"
        raise AssertionError(command)

    outcome = apply_update(tmp_path, runner=runner, on_step=lambda index, label: steps.append(label))
    assert outcome == {
        "previous_version": "2.3.0", "version": "9.9.9", "branch": "main",
        "updated": True, "restart_required": True, "stashed": False, "restored": True,
    }
    assert ["git", "fetch", "--tags", "--prune", "origin"] in commands
    assert ["git", "merge", "--ff-only", "origin/main"] in commands
    assert steps == ["Checking the checkout", "Fetching the latest release",
                     "Fast-forwarding to the latest release"]


def test_apply_update_fast_forwards_a_real_checkout(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    environment = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Mariana Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Mariana Test", "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }

    def git(cwd, *arguments):
        subprocess.run(["git", *arguments], cwd=cwd, check=True, capture_output=True,
                       text=True, env=environment)

    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True,
                   capture_output=True, text=True, env=environment)
    work = tmp_path / "work"
    subprocess.run(["git", "init", "-b", "main", str(work)], check=True,
                   capture_output=True, text=True, env=environment)
    (work / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
    git(work, "add", "VERSION.txt")
    git(work, "commit", "-m", "release 2.3.0")
    git(work, "remote", "add", "origin", str(remote))
    git(work, "push", "-u", "origin", "main")

    other = tmp_path / "other"
    subprocess.run(["git", "clone", str(remote), str(other)], check=True,
                   capture_output=True, text=True, env=environment)
    (other / "VERSION.txt").write_text("9.9.9", encoding="utf-8")
    git(other, "commit", "-am", "release 9.9.9")
    git(other, "push", "origin", "main")

    outcome = apply_update(work)
    assert outcome["previous_version"] == "2.3.0"
    assert outcome["version"] == "9.9.9"
    assert outcome["branch"] == "main" and outcome["updated"] is True


def test_apply_update_stashes_and_restores_uncommitted_changes(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
    commands = []

    def runner(command, on_line=None):
        commands.append(command)
        if "--porcelain" in command:
            return 0, " M mariana/cli.py"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "Saved working directory"
        if "fetch" in command:
            return 0, "From github.com/CYFARE/Mariana-Studio"
        if "merge" in command:
            (tmp_path / "VERSION.txt").write_text("9.9.9", encoding="utf-8")
            return 0, "Fast-forward"
        if command[:3] == ["git", "stash", "pop"]:
            return 0, "Dropped refs/stash@{0}"
        raise AssertionError(command)

    outcome = apply_update(tmp_path, runner=runner)
    assert outcome["version"] == "9.9.9"
    assert outcome["stashed"] is True and outcome["restored"] is True
    assert "warning" not in outcome
    assert any(command[:3] == ["git", "stash", "push"] for command in commands)
    assert ["git", "stash", "pop"] in commands


def test_apply_update_does_not_pop_an_unrelated_stash_when_nothing_was_saved(tmp_path):
    (tmp_path / ".git").mkdir()
    commands = []

    def runner(command, on_line=None):
        commands.append(command)
        if "--porcelain" in command:
            return 0, " M mariana/cli.py"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "No local changes to save"
        if "fetch" in command:
            return 0, "Fetched"
        if "merge" in command:
            return 0, "Already up to date"
        if command[:3] == ["git", "stash", "pop"]:
            raise AssertionError("must not pop an unrelated stash")
        raise AssertionError(command)

    outcome = apply_update(tmp_path, runner=runner)
    assert outcome["stashed"] is False and outcome["restored"] is True
    assert not any(command[:3] == ["git", "stash", "pop"] for command in commands)


def test_a_restored_version_file_does_not_hide_a_fast_forward(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")

    def runner(command, on_line=None):
        if "--porcelain" in command:
            return 0, " M VERSION.txt"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "Saved working directory"
        if "fetch" in command:
            return 0, "Fetched"
        if "merge" in command:
            (tmp_path / "VERSION.txt").write_text("9.9.9", encoding="utf-8")
            return 0, "Updating 1111111..2222222\nFast-forward"
        if command[:3] == ["git", "stash", "pop"]:
            (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
            return 0, "Dropped refs/stash@{0}"
        raise AssertionError(command)

    outcome = apply_update(tmp_path, runner=runner)
    assert outcome["version"] == "2.3.0"  # the local edit wins the stash pop
    assert outcome["updated"] is True and outcome["restart_required"] is True
    assert outcome["stashed"] is True and outcome["restored"] is True


def test_a_failed_fetch_restores_the_stash(tmp_path):
    (tmp_path / ".git").mkdir()
    popped = []

    def runner(command, on_line=None):
        if "--porcelain" in command:
            return 0, " M mariana/cli.py"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "Saved working directory"
        if "fetch" in command:
            return 1, "fatal: unable to access the network"
        if command[:3] == ["git", "stash", "pop"]:
            popped.append(command)
            return 0, "Dropped refs/stash@{0}"
        raise AssertionError(command)

    with pytest.raises(UpdateError, match="Fetching from GitHub failed"):
        apply_update(tmp_path, runner=runner)
    assert popped == [["git", "stash", "pop"]]


def test_an_interrupted_update_restores_the_stash(tmp_path):
    (tmp_path / ".git").mkdir()
    popped = []

    def runner(command, on_line=None):
        if "--porcelain" in command:
            return 0, " M mariana/cli.py"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "Saved working directory"
        if "fetch" in command:
            raise KeyboardInterrupt
        if command[:3] == ["git", "stash", "pop"]:
            popped.append(command)
            return 0, "Dropped refs/stash@{0}"
        raise AssertionError(command)

    with pytest.raises(KeyboardInterrupt):
        apply_update(tmp_path, runner=runner)
    assert popped == [["git", "stash", "pop"]]


def test_a_restore_that_cannot_start_reports_the_stash(tmp_path):
    (tmp_path / ".git").mkdir()

    def runner(command, on_line=None):
        if "--porcelain" in command:
            return 0, " M mariana/cli.py"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "Saved working directory"
        if "fetch" in command:
            return 1, "fatal: unable to access the network"
        if command[:3] == ["git", "stash", "pop"]:
            raise OSError("git disappeared")
        raise AssertionError(command)

    with pytest.raises(UpdateError, match="git stash"):
        apply_update(tmp_path, runner=runner)


def test_a_restore_failure_after_a_successful_update_is_a_warning(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")

    def runner(command, on_line=None):
        if "--porcelain" in command:
            return 0, " M mariana/cli.py"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "Saved working directory"
        if "fetch" in command:
            return 0, "Fetched"
        if "merge" in command:
            return 0, "Fast-forward"
        if command[:3] == ["git", "stash", "pop"]:
            raise OSError("git disappeared")
        raise AssertionError(command)

    outcome = apply_update(tmp_path, runner=runner)
    assert outcome["restored"] is False and outcome["updated"] is True
    assert "git stash" in outcome["warning"] and "git disappeared" in outcome["warning"]


def test_apply_update_keeps_a_conflicting_stash_and_reports_it(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")

    def runner(command, on_line=None):
        if "--porcelain" in command:
            return 0, " M VERSION.txt"
        if "--abbrev-ref" in command:
            return 0, "main\n"
        if command[:3] == ["git", "stash", "push"]:
            return 0, "Saved working directory"
        if "fetch" in command:
            return 0, "Fetched"
        if "merge" in command:
            (tmp_path / "VERSION.txt").write_text("9.9.9", encoding="utf-8")
            return 0, "Fast-forward"
        if command[:3] == ["git", "stash", "pop"]:
            return 1, "CONFLICT (content): Merge conflict in VERSION.txt"
        raise AssertionError(command)

    outcome = apply_update(tmp_path, runner=runner)
    assert outcome["version"] == "9.9.9" and outcome["updated"] is True
    assert outcome["restored"] is False
    assert "git stash" in outcome["warning"] and "CONFLICT" in outcome["warning"]


def test_preflight_reports_clean_dirty_and_detached_checkouts(tmp_path):
    (tmp_path / ".git").mkdir()

    def clean(command, on_line=None):
        if "--porcelain" in command:
            return 0, ""
        return 0, "main\n"

    result = preflight_update(tmp_path, runner=clean)
    assert result["ok"] is True and result["branch"] == "main"
    assert result["dirty"] == [] and result["detached"] is False

    def dirty(command, on_line=None):
        if "--porcelain" in command:
            return 0, " M mariana/cli.py\n?? notes.txt\n"
        return 0, "main\n"

    result = preflight_update(tmp_path, runner=dirty)
    assert result["ok"] is True and result["dirty"] == ["mariana/cli.py"]
    assert result["dirty_count"] == 1 and result["will_stash"] is True
    assert result["reasons"] == []

    def detached(command, on_line=None):
        return 0, "" if "--porcelain" in command else "HEAD\n"

    result = preflight_update(tmp_path, runner=detached)
    assert result["ok"] is False and result["detached"] is True
    assert "detached HEAD" in result["reasons"]


def test_apply_update_refuses_a_detached_head(tmp_path):
    (tmp_path / ".git").mkdir()

    def detached(command, on_line=None):
        if "--porcelain" in command:
            return 0, ""
        return 0, "HEAD\n"

    with pytest.raises(UpdateError, match="detached HEAD"):
        apply_update(tmp_path, runner=detached)


def test_apply_update_requires_a_git_checkout(tmp_path):
    with pytest.raises(UpdateError, match="not a git checkout"):
        apply_update(tmp_path, runner=lambda command, on_line=None: (0, ""))


def test_restart_reuses_the_original_command_and_can_be_disabled(tmp_path, monkeypatch):
    service = UpdateService(tmp_path, JobRegistry(), lambda: {})
    started = []
    monkeypatch.setattr(service, "_restart_process", lambda: started.append(True))
    result = service.restart()
    assert result["restarting"] is True
    assert result["command"].endswith("studio") or "pytest" in result["command"]
    wait_for(lambda: started)

    monkeypatch.setenv("MARIANA_NO_RESTART", "1")
    with pytest.raises(ConflictError, match="MARIANA_NO_RESTART"):
        service.restart()

    monkeypatch.setenv("MARIANA_NO_RESTART", "true")
    with pytest.raises(ConflictError, match="MARIANA_NO_RESTART"):
        service.restart()


def test_restart_uses_the_module_form_for_a_runpy_start(tmp_path, monkeypatch):
    import mariana.studio.updates as updates

    service = UpdateService(tmp_path, JobRegistry(), lambda: {})
    service._result = {
        "local_version": "2.3.0", "latest_version": None, "update_available": False,
        "release": None, "checked_at": 0, "error": None, "ok": True,
    }
    monkeypatch.setattr(service, "_restart_process", lambda: None)
    monkeypatch.setattr(
        updates.sys, "argv", ["/repo/mariana/__main__.py", "studio", "--no-browser"])
    result = service.restart()
    assert result["command"].endswith("-m mariana studio --no-browser")
    assert service.status()["restart_command"].endswith("-m mariana studio --no-browser")


def test_cli_reports_a_checkout_newer_than_the_latest_release(tmp_path, monkeypatch, capsys):
    (tmp_path / "VERSION.txt").write_text("9.9.9", encoding="utf-8")
    monkeypatch.setattr(update, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(update, "check_for_update", lambda *args, **kwargs: {
        "local_version": "9.9.9", "latest_version": "2.3.0", "update_available": False,
        "release": {**RELEASE, "tag": "2.3.0", "version": "2.3.0"},
        "checked_at": 0, "error": None, "ok": True,
    })

    assert update.main(["--check"]) == 0
    output = capsys.readouterr().out
    assert "newer than the latest published release" in output


def test_cli_prints_the_stash_restore_warning(tmp_path, monkeypatch, capsys):
    (tmp_path / ".git").mkdir()
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
    monkeypatch.setattr(update, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(update, "git_available", lambda: True)
    monkeypatch.setattr(update, "check_for_update", lambda *args, **kwargs: {
        "local_version": "2.3.0", "latest_version": "9.9.9", "update_available": True,
        "release": dict(RELEASE), "checked_at": 0, "error": None, "ok": True,
    })
    monkeypatch.setattr(update, "apply_update", lambda *args, **kwargs: {
        "previous_version": "2.3.0", "version": "9.9.9", "branch": "main",
        "updated": True, "restart_required": True, "stashed": True, "restored": False,
        "warning": "Your local changes could not be re-applied and are saved in git stash.",
    })

    assert update.main([]) == 0
    output = capsys.readouterr().out
    assert "git stash" in output


def test_cli_check_reports_without_updating(tmp_path, monkeypatch, capsys):
    (tmp_path / "VERSION.txt").write_text("2.3.0", encoding="utf-8")
    monkeypatch.setattr(update, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(update, "check_for_update", lambda *args, **kwargs: {
        "local_version": "2.3.0", "latest_version": "9.9.9", "update_available": True,
        "release": dict(RELEASE), "checked_at": 0, "error": None, "ok": True,
    })

    assert update.main(["--check"]) == 0
    output = capsys.readouterr().out
    assert "New release: 9.9.9" in output
    assert "Restart Mariana Studio" not in output


# ---------------------------------------------------------------------------
# Format-aware packaged updates
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, payload: bytes, url: str, headers=None):
        self._payload = payload
        self._url = url
        self.headers = ({"Content-Length": str(len(payload))}
                        if headers is None else headers)
        self._offset = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def geturl(self):
        return self._url

    def read(self, size=-1):
        if self._offset >= len(self._payload):
            return b""
        end = len(self._payload) if size is None or size < 0 else self._offset + size
        chunk = self._payload[self._offset:end]
        self._offset = end
        return chunk


def opener_for(mapping, *, headers=None):
    calls = []

    def open_url(request, timeout=10):
        url = request.full_url if hasattr(request, "full_url") else str(request)
        calls.append(url)
        if url not in mapping:
            raise AssertionError(f"unexpected URL {url}")
        payload = mapping[url]
        response_headers = headers
        if isinstance(payload, tuple):
            payload, response_headers = payload
        return FakeResponse(payload, url, headers=response_headers)

    return open_url, calls


def release_for(version="9.9.9", formats=(), platform=None, arch="x86_64"):
    assets = []
    for fmt in formats:
        name = packaging.asset_name(version, fmt, platform, arch)
        assets.append({
            "name": name,
            "url": f"https://github.com/CYFARE/Mariana-Studio/releases/download/"
                   f"{version}/{name}",
            "size": 123,
        })
    return {"tag": f"v{version}", "version": version, "name": f"v{version}",
            "url": f"https://github.com/CYFARE/Mariana-Studio/releases/tag/v{version}",
            "notes": "", "published_at": "", "prerelease": False, "assets": assets}


def zip_payload(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data, mode in files:
            info = zipfile.ZipInfo(name)
            info.external_attr = (mode & 0o777) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return buffer.getvalue()


def test_fetch_latest_release_keeps_only_safe_assets(monkeypatch):
    good = ("https://github.com/CYFARE/Mariana-Studio/releases/download/v9.9.9/"
            "mstudio-9.9.9-linux-x86_64.AppImage")
    payload = json.dumps({
        "tag_name": "v9.9.9", "name": "v9.9.9", "html_url": RELEASE["url"],
        "body": "Notes", "assets": [
            {"name": "mstudio-9.9.9-linux-x86_64.AppImage",
             "browser_download_url": good, "size": 123},
            {"name": "evil", "browser_download_url": "https://evil.example/evil",
             "size": 1},
            {"name": "other", "browser_download_url":
             "https://github.com/other/repo/releases/download/1/other", "size": 2},
            {"name": "", "browser_download_url": ""}, "garbage",
        ],
    }).encode("utf-8")

    monkeypatch.setattr(
        update.urllib.request, "urlopen",
        lambda request, timeout: FakeResponse(payload, update.LATEST_RELEASE_URL))
    release = update.fetch_latest_release()
    assert release["assets"] == [
        {"name": "mstudio-9.9.9-linux-x86_64.AppImage", "url": good, "size": 123}]


def test_install_format_detection_covers_each_variant():
    detect = update.detect_install_format
    assert detect(environ={}, frozen=False, platform="linux") == "checkout"
    assert detect(environ={update.INSTALL_FORMAT_ENV: "appimage"}, frozen=False,
                  platform="linux") == "appimage"
    assert detect(environ={update.APPIMAGE_ENV: "/tmp/x.AppImage"}, frozen=False,
                  platform="linux") == "appimage"
    assert detect(environ={update.FLATPAK_ID_ENV: packaging.APP_ID}, frozen=False,
                  platform="linux") == "flatpak"
    assert detect(environ={"MARIANA_APP_ROOT": "/app/lib/mstudio/app"}, frozen=False,
                  platform="linux") == "flatpak"
    assert detect(environ={}, frozen=True, platform="linux") == "binary"
    assert detect(environ={}, frozen=True, platform="win32") == "windows"
    assert detect(environ={}, frozen=True, platform="darwin") == "macos"
    assert detect(environ={update.LAUNCHER_COMMAND_ENV: json.dumps(
        ["/opt/mstudio", "studio"])}, frozen=False, platform="linux") == "binary"
    assert detect(environ={update.INSTALL_FORMAT_ENV: "bogus"}, frozen=False,
                  platform="linux") == "checkout"
    assert detect(environ={}, frozen=False, platform="linux",
                  executable="/tmp/mstudio.AppImage") == "appimage"


def test_install_details_for_appimage_binary_macos_and_windows(tmp_path):
    appimage = tmp_path / "mstudio-2.4.4-linux-x86_64.AppImage"
    appimage.write_bytes(b"old")
    image = update.install_details(
        environ={update.APPIMAGE_ENV: str(appimage)}, which=lambda name: None)
    assert image["format"] == "appimage" and image["can_self_update"]
    assert Path(image["target"]) == appimage.resolve()
    assert image["launcher"] == [str(appimage), "studio"]
    assert image["restart_command"].startswith(str(appimage))

    binary = tmp_path / "bin" / "mstudio"
    binary.parent.mkdir()
    binary.write_bytes(b"old")
    binary.chmod(0o755)
    declared = update.install_details(frozen=True, executable=binary,
                                      platform="linux", environ={})
    assert declared["format"] == "binary" and declared["can_self_update"]
    assert Path(declared["target"]) == binary.resolve()
    assert declared["launcher"] == [str(binary.resolve()), "studio"]

    bundle = tmp_path / "mstudio.app"
    mac_exe = bundle / "Contents" / "MacOS" / "mstudio"
    mac_exe.parent.mkdir(parents=True)
    mac_exe.write_bytes(b"old")
    mac = update.install_details(frozen=True, executable=mac_exe,
                                 platform="darwin", environ={})
    assert mac["format"] == "macos" and mac["can_self_update"]
    assert Path(mac["target"]) == bundle.resolve()
    assert mac["launcher"] == ["/usr/bin/open", "-n", str(bundle.resolve()),
                               "--args", "studio"]

    win_exe = tmp_path / "mstudio.exe"
    win_exe.write_bytes(b"old")
    windows = update.install_details(frozen=True, executable=win_exe,
                                     platform="win32", environ={})
    assert windows["format"] == "windows" and windows["can_self_update"]
    assert Path(windows["target"]) == win_exe.resolve()
    assert windows["launcher"] == [str(win_exe.resolve()), "studio"]


def test_install_details_reports_read_only_targets(tmp_path, monkeypatch):
    target = tmp_path / "mstudio.AppImage"
    target.write_bytes(b"old")
    monkeypatch.setattr(update.os, "access", lambda path, mode: False)
    details = update.install_details(environ={update.APPIMAGE_ENV: str(target)},
                                     which=lambda name: None)
    assert details["can_self_update"] is False
    assert "not writable" in details["reasons"][0]


def test_flatpak_install_details_need_the_host_bridge():
    env = {update.FLATPAK_ID_ENV: packaging.APP_ID}
    spawn = lambda name: "/usr/bin/flatpak-spawn" if name == "flatpak-spawn" else None
    details = update.install_details(environ=env, which=spawn)
    assert details["format"] == "flatpak" and details["can_self_update"]
    assert details["launcher"] == ["flatpak-spawn", "--host", "flatpak", "run",
                                   packaging.APP_ID, "studio"]
    missing = update.install_details(environ=env, which=lambda name: None)
    assert missing["can_self_update"] is False
    assert "flatpak-spawn" in missing["reasons"][0]

    hosted = update.install_details(environ={**env, "HOME": "/home/tester"},
                                    which=spawn)
    assert hosted["launcher"][:2] == ["flatpak-spawn", "--host"]
    assert "--env=XDG_DATA_HOME=/home/tester/.local/share" in hosted["launcher"]
    assert hosted["launcher"][-1] == "studio"


def test_packaged_preflight_matches_the_platform_asset_and_reports_missing(tmp_path):
    target = tmp_path / "mstudio-2.4.4-linux-x86_64.AppImage"
    target.write_bytes(b"old")
    details = update.install_details(environ={update.APPIMAGE_ENV: str(target)},
                                     which=lambda name: None)
    release = release_for("9.9.9", ["appimage"], platform="linux")
    plan = update.packaged_preflight(release, details=details, platform="linux")
    assert plan["ok"] is True
    assert plan["asset"] == "mstudio-9.9.9-linux-x86_64.AppImage"
    assert plan["asset_url"].endswith(plan["asset"])
    missing = update.packaged_preflight({"version": "9.9.9", "tag": "v9.9.9",
                                          "assets": []}, details=details,
                                         platform="linux")
    assert missing["ok"] is False
    assert "has no" in "; ".join(missing["reasons"])


def test_download_release_asset_streams_progress_and_rejects_bad_inputs(tmp_path):
    url = ("https://github.com/CYFARE/Mariana-Studio/releases/download/9.9.9/"
           "mstudio-9.9.9-linux-x86_64.AppImage")
    payload = b"x" * (1_048_576 + 10) + b"tail"
    opener, calls = opener_for({url: payload})
    progress = []
    target = tmp_path / "asset"
    result = update.download_release_asset(
        url, target, opener=opener,
        on_progress=lambda done, total: progress.append((done, total)))
    assert target.read_bytes() == payload
    assert result["bytes"] == len(payload)
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()
    assert progress[-1] == (len(payload), len(payload))
    assert calls == [url]

    with pytest.raises(UpdateError, match="update limit"):
        update.download_release_asset(url, tmp_path / "big", max_bytes=100, opener=opener)
    assert not (tmp_path / "big").exists()

    with pytest.raises(UpdateError, match="cancelled"):
        update.download_release_asset(url, tmp_path / "cancel",
                                      check_cancel=lambda: True, opener=opener)
    assert not (tmp_path / "cancel").exists()

    with pytest.raises(UpdateError, match="GitHub download"):
        update.download_release_asset("https://evil.example/file", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_download_rejects_a_redirect_to_another_host(tmp_path):
    url = ("https://github.com/CYFARE/Mariana-Studio/releases/download/9.9.9/"
           "mstudio-9.9.9-linux-x86_64.AppImage")

    def open_url(request, timeout=10):
        return FakeResponse(b"payload", "https://evil.example/asset")

    with pytest.raises(UpdateError, match="unexpected host"):
        update.download_release_asset(url, tmp_path / "asset", opener=open_url)
    assert not (tmp_path / "asset").exists()


def test_apply_packaged_update_replaces_an_appimage(tmp_path):
    target = tmp_path / "mstudio-2.4.4-linux-x86_64.AppImage"
    target.write_bytes(b"old")
    target.chmod(0o755)
    release = release_for("9.9.9", ["appimage"], platform="linux")
    asset = release["assets"][0]
    payload = b"new-appimage-bytes"
    opener, calls = opener_for({asset["url"]: payload})
    steps, lines = [], []
    env = {update.APPIMAGE_ENV: str(target),
           update.INSTALL_FORMAT_ENV: "appimage",
           update.LAUNCHER_COMMAND_ENV: json.dumps([str(target), "studio"])}
    outcome = update.apply_packaged_update(
        tmp_path, release, install_format="appimage", environ=env, platform="linux",
        opener=opener, on_step=lambda index, label: steps.append(label),
        on_line=lines.append)
    assert target.read_bytes() == payload
    assert target.stat().st_mode & 0o111
    assert outcome["version"] == "9.9.9" and outcome["format"] == "appimage"
    assert outcome["updated"] is True and outcome["restart_required"] is True
    assert outcome["launcher"] == [str(target), "studio"]
    assert steps == [f"Downloading {asset['name']}", "Verifying the download",
                     "Installing the appimage update"]
    assert calls == [asset["url"]]
    assert any("Installed Mariana Studio 9.9.9" in line for line in lines)
    assert not list(tmp_path.glob(".mstudio-2.4.4-linux-x86_64.AppImage.update-*"))


def test_apply_packaged_update_replaces_a_standalone_binary(tmp_path):
    target = tmp_path / "bin" / "mstudio"
    target.parent.mkdir()
    target.write_bytes(b"old")
    target.chmod(0o755)
    release = release_for("9.9.9", ["binary"], platform="linux")
    asset = release["assets"][0]
    opener, _ = opener_for({asset["url"]: b"new-binary"})
    outcome = update.apply_packaged_update(
        tmp_path, release, frozen=True, executable=target, platform="linux",
        environ={}, opener=opener)
    assert target.read_bytes() == b"new-binary"
    assert target.stat().st_mode & 0o111
    assert outcome["format"] == "binary"
    assert outcome["launcher"] == [str(target.resolve()), "studio"]


def test_packaged_update_verifies_a_published_checksum(tmp_path):
    target = tmp_path / "mstudio-2.4.4-linux-x86_64.AppImage"
    target.write_bytes(b"old")
    release = release_for("9.9.9", ["appimage"], platform="linux")
    asset = release["assets"][0]
    payload = b"verified-appimage"
    checksum_name = "SHA256SUMS-9.9.9.txt"
    checksum_url = ("https://github.com/CYFARE/Mariana-Studio/releases/download/"
                    f"9.9.9/{checksum_name}")
    release["assets"].append({"name": checksum_name, "url": checksum_url, "size": 90})
    env = {update.APPIMAGE_ENV: str(target), update.INSTALL_FORMAT_ENV: "appimage"}

    good = f"{hashlib.sha256(payload).hexdigest()}  {asset['name']}\n".encode()
    opener, calls = opener_for({asset["url"]: payload, checksum_url: good})
    outcome = update.apply_packaged_update(
        tmp_path, release, install_format="appimage", environ=env, platform="linux",
        opener=opener)
    assert target.read_bytes() == payload and outcome["updated"] is True
    assert calls == [asset["url"], checksum_url]

    target.write_bytes(b"old")
    wrong = f"{'0' * 64}  {asset['name']}\n".encode()
    opener, _ = opener_for({asset["url"]: payload, checksum_url: wrong})
    with pytest.raises(UpdateError, match="SHA-256 checksum"):
        update.apply_packaged_update(
            tmp_path, release, install_format="appimage", environ=env,
            platform="linux", opener=opener)
    assert target.read_bytes() == b"old"


def test_apply_packaged_update_flatpak_installs_through_the_host(tmp_path):
    release = release_for("9.9.9", ["flatpak"], platform="linux")
    asset = release["assets"][0]
    work = tmp_path / "data"
    opener, _ = opener_for({asset["url"]: b"flatpak-bundle"})
    commands = []

    def runner(command, on_line=None):
        commands.append(command)
        assert Path(command[-1]).is_file()
        assert Path(command[-1]).read_bytes() == b"flatpak-bundle"
        return 0, "Installed"

    env = {update.FLATPAK_ID_ENV: packaging.APP_ID,
           "HOME": "/home/tester",
           update.LAUNCHER_COMMAND_ENV: json.dumps(
               ["flatpak-spawn", "--host", "flatpak", "run", packaging.APP_ID,
                "studio"])}
    spawn = lambda name: "/usr/bin/flatpak-spawn" if name == "flatpak-spawn" else None
    outcome = update.apply_packaged_update(
        tmp_path, release, work_directory=work, environ=env, which=spawn,
        opener=opener, runner=runner)
    assert outcome["format"] == "flatpak" and outcome["target"] == ""
    host_flags = ["--env=XDG_DATA_HOME=/home/tester/.local/share",
                  "--env=XDG_CONFIG_HOME=/home/tester/.config",
                  "--env=XDG_CACHE_HOME=/home/tester/.cache",
                  "--env=XDG_STATE_HOME=/home/tester/.local/state"]
    assert commands == [["flatpak-spawn", "--host", *host_flags, "flatpak",
                         "install", "--user", "--reinstall", "--noninteractive",
                         str(work / "updates" / asset["name"])]]
    assert not (work / "updates" / asset["name"]).exists()

    def failing(command, on_line=None):
        return 1, "error: no remote"

    opener, _ = opener_for({asset["url"]: b"flatpak-bundle"})
    with pytest.raises(UpdateError, match="Flatpak could not install"):
        update.apply_packaged_update(
            tmp_path, release, work_directory=work, environ=env, which=spawn,
            opener=opener, runner=failing)
    assert not (work / "updates" / asset["name"]).exists()


def test_apply_packaged_update_replaces_a_macos_app_bundle(tmp_path):
    bundle = tmp_path / "Applications" / "mstudio.app"
    old_exe = bundle / "Contents" / "MacOS" / "mstudio"
    old_exe.parent.mkdir(parents=True)
    old_exe.write_bytes(b"old")
    (bundle / "old-marker").write_text("old", encoding="utf-8")
    archive = zip_payload([
        ("mstudio.app/Contents/MacOS/mstudio", b"new-binary", 0o755),
        ("mstudio.app/new-marker", b"new", 0o644),
    ])
    release = release_for("9.9.9", ["macos"], platform="darwin")
    asset = release["assets"][0]
    opener, _ = opener_for({asset["url"]: archive})
    outcome = update.apply_packaged_update(
        tmp_path, release, frozen=True, executable=old_exe, platform="darwin",
        environ={}, work_directory=tmp_path / "data", opener=opener)
    assert outcome["format"] == "macos"
    assert (bundle / "new-marker").read_text(encoding="utf-8") == "new"
    assert not (bundle / "old-marker").exists()
    assert (bundle / "Contents" / "MacOS" / "mstudio").read_bytes() == b"new-binary"
    assert (bundle / "Contents" / "MacOS" / "mstudio").stat().st_mode & 0o111
    assert not list(bundle.parent.glob("mstudio.app.old-*"))


def test_apply_packaged_update_replaces_a_windows_executable(tmp_path):
    folder = tmp_path / "Programs" / "mstudio" / "bin"
    folder.mkdir(parents=True)
    target = folder / "mstudio.exe"
    target.write_bytes(b"old-exe")
    archive = zip_payload([("mstudio/mstudio.exe", b"new-exe", 0o755)])
    release = release_for("9.9.9", ["windows"], platform="win32")
    asset = release["assets"][0]
    opener, _ = opener_for({asset["url"]: archive})
    outcome = update.apply_packaged_update(
        tmp_path, release, frozen=True, executable=target, platform="win32",
        environ={}, work_directory=tmp_path / "data", opener=opener)
    assert outcome["format"] == "windows"
    assert target.read_bytes() == b"new-exe"
    assert not list(folder.glob("mstudio.exe.old-*"))


def test_relaunch_process_execs_or_spawns_by_format():
    execs, spawns, exits = [], [], []
    args = {"execve": lambda path, argv: execs.append((path, argv)),
            "popen": lambda *call, **options: spawns.append((call, options)),
            "exit_process": lambda code: exits.append(code)}
    update.relaunch_process(["mstudio", "studio", "--port", "9000"], "appimage",
                            platform="linux", **args)
    assert execs == [("mstudio", ["mstudio", "studio", "--port", "9000"])]
    assert spawns == [] and exits == []

    execs.clear()
    command = ["flatpak-spawn", "--host", "flatpak", "run", packaging.APP_ID]
    update.relaunch_process(command, "flatpak", platform="linux", **args)
    assert execs == []
    assert spawns[0][0][0] == command
    assert exits == [0]

    spawns.clear()
    exits.clear()
    update.relaunch_process(["C:\\mstudio\\mstudio.exe", "studio"], "windows",
                            platform="win32", **args)
    assert spawns[0][0][0] == ["C:\\mstudio\\mstudio.exe", "studio"]
    assert exits == [0]

    with pytest.raises(UpdateError, match="No launcher command"):
        update.relaunch_process([], "appimage", **args)


def test_packaged_cli_checks_and_installs_an_appimage(tmp_path, monkeypatch, capsys):
    app_source = tmp_path / "app"
    app_source.mkdir()
    (app_source / "VERSION.txt").write_text("2.4.4\n", encoding="utf-8")
    target = tmp_path / "mstudio-2.4.4-linux-x86_64.AppImage"
    target.write_bytes(b"old")
    release = release_for("9.9.9", ["appimage"], platform="linux")
    env = {update.APPIMAGE_ENV: str(target), update.INSTALL_FORMAT_ENV: "appimage"}
    payload = b"new-appimage"

    def fake_download(url, destination, **kwargs):
        destination = Path(destination)
        destination.write_bytes(payload)
        return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

    monkeypatch.setattr(update, "download_release_asset", fake_download)
    fetch = lambda timeout=10: release
    assert update.packaged_main(["--check"], app_source=app_source,
                                install_format="appimage", environ=env,
                                fetch=fetch) == 0
    output = capsys.readouterr().out
    assert "New release: 9.9.9" in output
    assert "Run `mstudio update` to install" in output
    assert target.read_bytes() == b"old"

    assert update.packaged_main([], app_source=app_source, install_format="appimage",
                                environ=env, fetch=fetch) == 0
    output = capsys.readouterr().out
    assert "Mariana is now 9.9.9 (appimage)." in output
    assert target.read_bytes() == payload
