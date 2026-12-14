"""Version comparison and the git update used by ``mariana update``."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from mariana import __version__, update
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
