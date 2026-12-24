"""The ``mstudio`` command: path resolution, runtime bootstrap and dispatch."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from mariana import mstudio, setup
from tests.helpers import ROOT


def _clean_env(monkeypatch):
    for name in (
        mstudio.APP_ROOT_ENV, mstudio.DATA_ROOT_ENV, mstudio.RUNTIME_DIR_ENV,
        mstudio.RUNTIME_PYTHON_ENV, mstudio.ACTIVE_ENV,
        "MARIANA_INSTALL_FORMAT", "MARIANA_LAUNCHER_COMMAND", "APPIMAGE", "FLATPAK_ID",
    ):
        monkeypatch.delenv(name, raising=False)


def _fake_app(root: Path, version_text: str = "2.4.3", *,
              checkout: bool = False) -> Path:
    (root / "mariana").mkdir(parents=True, exist_ok=True)
    (root / "mariana" / "__init__.py").write_text('__version__ = "0.0.0"\n',
                                                  encoding="utf-8")
    (root / "VERSION.txt").write_text(version_text + "\n", encoding="utf-8")
    for name in ("requirements.txt", "requirements-cpu.txt", "requirements-export.txt",
                 "requirements-data.txt"):
        (root / name).write_text("torch>=2.5\nnumpy\n", encoding="utf-8")
    if checkout:
        (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
        (root / "mariana" / "studio").mkdir(parents=True, exist_ok=True)
    return root


# ---------------------------------------------------------------------------
# Paths and platform data directories
# ---------------------------------------------------------------------------
def test_default_data_root_follows_each_platform(tmp_path):
    home = str(tmp_path / "home")
    assert mstudio.default_data_root(
        "linux", {"HOME": home, "XDG_DATA_HOME": str(tmp_path / "xdg")}) \
        == tmp_path / "xdg" / "mstudio"
    assert mstudio.default_data_root("linux", {"HOME": home}) \
        == tmp_path / "home" / ".local" / "share" / "mstudio"
    assert mstudio.default_data_root("darwin", {"HOME": home}) \
        == tmp_path / "home" / "Library" / "Application Support" / "mstudio"
    assert mstudio.default_data_root(
        "win32", {"LOCALAPPDATA": str(tmp_path / "LocalAppData")}) \
        == tmp_path / "LocalAppData" / "mstudio"
    assert mstudio.default_data_root(
        "win32", {"USERPROFILE": home}) \
        == tmp_path / "home" / "AppData" / "Local" / "mstudio"


def test_relative_xdg_data_home_is_ignored(tmp_path):
    env = {"HOME": str(tmp_path), "XDG_DATA_HOME": "relative/data"}
    assert mstudio.default_data_root("linux", env) \
        == tmp_path / ".local" / "share" / "mstudio"


def test_runtime_directory_honours_override(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    assert mstudio.runtime_directory("linux", {"HOME": str(tmp_path)}) \
        == tmp_path / ".local" / "share" / "mstudio" / "runtime"
    assert mstudio.runtime_directory(
        "linux", {"HOME": str(tmp_path), mstudio.RUNTIME_DIR_ENV: str(tmp_path / "r")}) \
        == (tmp_path / "r").resolve()


def test_studio_root_prefers_flag_then_env_then_checkout_then_default(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    checkout = _fake_app(tmp_path / "checkout", checkout=True)
    staged = _fake_app(tmp_path / "staged")
    env = {"HOME": str(tmp_path / "home")}
    assert mstudio.is_checkout(checkout) and not mstudio.is_checkout(staged)
    assert mstudio.studio_root(str(tmp_path / "flag"), app_source=checkout,
                               platform="linux", environ=env) == (tmp_path / "flag").resolve()
    assert mstudio.studio_root(None, app_source=checkout, platform="linux",
                               environ={**env, mstudio.DATA_ROOT_ENV: str(tmp_path / "env")}) \
        == (tmp_path / "env").resolve()
    assert mstudio.studio_root(None, app_source=checkout, platform="linux",
                               environ=env) == checkout.resolve()
    assert mstudio.studio_root(None, app_source=staged, platform="linux", environ=env) \
        == tmp_path / "home" / ".local" / "share" / "mstudio"


def test_platform_name_normalises_common_identifiers():
    assert mstudio.platform_name("win32") == "windows"
    assert mstudio.platform_name("darwin") == "macos"
    assert mstudio.platform_name("linux") == "linux"
    assert mstudio.platform_name("freebsd14") == "other"


# ---------------------------------------------------------------------------
# App source and frozen bundles
# ---------------------------------------------------------------------------
def test_ensure_app_source_copies_a_frozen_bundle_and_tracks_the_version(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    bundle = tmp_path / "meipass"
    source = _fake_app(bundle / "app", "1.0.0")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    data_root = tmp_path / "data"
    target = mstudio.ensure_app_source(data_root)
    assert target == data_root / "app"
    assert (target / "mariana" / "__init__.py").is_file()
    assert (target / mstudio.VERSION_MARKER).read_text(encoding="utf-8").strip() == "1.0.0"

    # Same version: the existing copy is reused, not overwritten.
    (source / "mariana" / "new-file.txt").write_text("new", encoding="utf-8")
    assert mstudio.ensure_app_source(data_root) == target
    assert not (target / "mariana" / "new-file.txt").exists()

    # New version: the copy is refreshed.
    (source / "VERSION.txt").write_text("2.0.0\n", encoding="utf-8")
    assert mstudio.ensure_app_source(data_root) == target
    assert (target / "VERSION.txt").read_text(encoding="utf-8").strip() == "2.0.0"
    assert (target / "mariana" / "new-file.txt").is_file()
    assert (target / mstudio.VERSION_MARKER).read_text(encoding="utf-8").strip() == "2.0.0"


def test_bundled_app_source_rejects_an_invalid_env_override(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv(mstudio.APP_ROOT_ENV, str(tmp_path / "missing"))
    with pytest.raises(mstudio.MStudioError, match="does not contain a mariana package"):
        mstudio.bundled_app_source()


def test_bundled_app_source_prefers_the_configured_root(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    staged = _fake_app(tmp_path / "app")
    monkeypatch.setenv(mstudio.APP_ROOT_ENV, str(staged))
    assert mstudio.bundled_app_source() == (staged.resolve(), False)


# ---------------------------------------------------------------------------
# Version, help and dispatch
# ---------------------------------------------------------------------------
def test_version_and_help_work_without_a_runtime(capsys):
    expected = (ROOT / "VERSION.txt").read_text(encoding="utf-8").strip()
    assert mstudio.main(["--version"]) == 0
    assert expected in capsys.readouterr().out
    assert mstudio.main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert "studio" in help_text and "--root" in help_text


def test_unknown_command_returns_usage_error(capsys):
    assert mstudio.main(["frobnicate"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_source_checkout_forwards_studio_arguments(monkeypatch):
    _clean_env(monkeypatch)
    captured = {}
    monkeypatch.setattr(
        mstudio, "_run_checkout",
        lambda app_source, mariana_args, nogil: captured.update(
            app_source=app_source, args=mariana_args, nogil=nogil) or 0,
    )
    assert mstudio.main([]) == 0
    assert captured["args"] == ["studio"]
    assert captured["nogil"] is None
    assert captured["app_source"] == ROOT.resolve()

    assert mstudio.main(["studio", "--port", "9000", "--no-browser",
                         "--root", "/tmp/root", "--gil"]) == 0
    assert captured["args"] == ["studio", "--port", "9000", "--no-browser",
                                "--root", "/tmp/root"]
    assert captured["nogil"] is False

    assert mstudio.main(["train", "--steps", "5"]) == 0
    assert captured["args"] == ["train", "--steps", "5"]


def test_source_checkout_delegates_setup_update_and_runtime(monkeypatch):
    _clean_env(monkeypatch)
    calls = []
    monkeypatch.setattr(setup, "main", lambda args: calls.append(("setup", args)) or 0)
    from mariana import runtime, update

    monkeypatch.setattr(update, "main", lambda args: calls.append(("update", args)) or 0)
    monkeypatch.setattr(runtime, "main", lambda args: calls.append(("runtime", args)) or 0)
    assert mstudio.main(["setup", "--no-nogil"]) == 0
    assert mstudio.main(["update", "--yes"]) == 0
    assert mstudio.main(["runtime"]) == 0
    assert calls == [("setup", ["--no-nogil"]), ("update", ["--yes"]), ("runtime", [])]


def test_packaged_active_studio_dispatches_with_the_data_root(tmp_path, monkeypatch, capsys):
    _clean_env(monkeypatch)
    app = _fake_app(tmp_path / "app")
    data_root = tmp_path / "data"
    monkeypatch.setenv(mstudio.APP_ROOT_ENV, str(app))
    monkeypatch.setenv(mstudio.DATA_ROOT_ENV, str(data_root))
    monkeypatch.setenv(mstudio.ACTIVE_ENV, "1")
    captured = {}
    monkeypatch.setattr(mstudio, "_run_studio",
                        lambda root, options: captured.update(root=root, options=options) or 0)
    assert mstudio.main(["--port", "9001", "--no-browser"]) == 0
    assert captured["root"] == data_root.resolve()
    assert captured["options"].host == "127.0.0.1"
    assert captured["options"].port == 9001
    assert captured["options"].no_browser is True
    assert captured["options"].allow_remote is False


def test_packaged_parent_bootstraps_and_reexecs(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    home = tmp_path / "home"
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    bundle = tmp_path / "meipass"
    _fake_app(bundle / "app", "2.4.3")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    runtime_python = tmp_path / "runtime-python"
    runtime_python.write_text("#!/bin/sh\n", encoding="utf-8")
    runtime_calls = []
    monkeypatch.setattr(
        mstudio, "ensure_runtime",
        lambda app_source, runtime, **kwargs: runtime_calls.append(
            (app_source, runtime, kwargs)) or {"python": runtime_python},
    )
    executed = {}
    monkeypatch.setattr(
        mstudio, "_reexec",
        lambda python, argv, extra_env, app_source: executed.update(
            python=python, argv=argv, env=extra_env, app_source=app_source),
    )
    assert mstudio.main(["studio", "--port", "9002"]) == 0
    data_root = xdg / "mstudio"
    assert executed["python"] == runtime_python
    assert executed["argv"] == ["-m", "mariana.mstudio", "studio", "--port", "9002"]
    assert executed["env"][mstudio.ACTIVE_ENV] == "1"
    assert executed["env"][mstudio.APP_ROOT_ENV] == str(data_root / "app")
    assert executed["env"][mstudio.DATA_ROOT_ENV] == str(data_root.resolve())
    assert executed["app_source"] == data_root / "app"
    assert runtime_calls and runtime_calls[0][0] == data_root / "app"
    from mariana import update

    assert executed["env"][update.INSTALL_FORMAT_ENV] == "binary"
    assert json.loads(executed["env"][update.LAUNCHER_COMMAND_ENV]) == [
        str(Path(sys.executable).resolve()), "studio", "--port", "9002"]


def test_packaged_appimage_parent_records_the_appimage_launcher(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    bundle = tmp_path / "meipass"
    _fake_app(bundle / "app", "2.4.4")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    appimage = tmp_path / "mstudio-2.4.4-linux-x86_64.AppImage"
    appimage.write_bytes(b"image")
    monkeypatch.setenv("APPIMAGE", str(appimage))
    runtime_python = tmp_path / "runtime-python"
    runtime_python.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(
        mstudio, "ensure_runtime",
        lambda app_source, runtime, **kwargs: {"python": runtime_python})
    executed = {}
    monkeypatch.setattr(
        mstudio, "_reexec",
        lambda python, argv, extra_env, app_source: executed.update(
            python=python, argv=argv, env=extra_env, app_source=app_source))
    assert mstudio.main(["studio", "--no-browser"]) == 0
    from mariana import update

    assert executed["env"][update.INSTALL_FORMAT_ENV] == "appimage"
    assert json.loads(executed["env"][update.LAUNCHER_COMMAND_ENV]) == [
        str(appimage), "studio", "--no-browser"]


def test_packaged_flatpak_parent_records_the_host_relaunch(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    app = _fake_app(tmp_path / "app", "2.4.4")
    monkeypatch.setenv(mstudio.APP_ROOT_ENV, str(app))
    monkeypatch.setenv("FLATPAK_ID", mstudio.APP_ID)
    from mariana import update

    monkeypatch.setattr(
        update, "_which",
        lambda name, which=None: "/usr/bin/flatpak-spawn" if name == "flatpak-spawn" else None)
    runtime_python = tmp_path / "runtime-python"
    runtime_python.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(
        mstudio, "ensure_runtime",
        lambda app_source, runtime, **kwargs: {"python": runtime_python})
    executed = {}
    monkeypatch.setattr(
        mstudio, "_reexec",
        lambda python, argv, extra_env, app_source: executed.update(
            python=python, argv=argv, env=extra_env, app_source=app_source))
    assert mstudio.main(["--no-browser"]) == 0

    assert executed["env"][update.INSTALL_FORMAT_ENV] == "flatpak"
    host_flags = [f"--env=XDG_DATA_HOME={home}/.local/share",
                  f"--env=XDG_CONFIG_HOME={home}/.config",
                  f"--env=XDG_CACHE_HOME={home}/.cache",
                  f"--env=XDG_STATE_HOME={home}/.local/state"]
    assert json.loads(executed["env"][update.LAUNCHER_COMMAND_ENV]) == [
        "flatpak-spawn", "--host", *host_flags, "flatpak", "run", mstudio.APP_ID,
        "studio", "--no-browser"]


def test_packaged_launcher_uses_open_for_a_macos_bundle(tmp_path):
    bundle = tmp_path / "mstudio.app"
    exe = bundle / "Contents" / "MacOS" / "mstudio"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"old")
    launcher = mstudio._packaged_launcher(
        "macos", ["studio", "--no-browser"], executable=exe, environ={})
    assert launcher == ["/usr/bin/open", "-n", str(bundle.resolve()),
                        "--args", "studio", "--no-browser"]


def test_packaged_runtime_flag_bootstraps_with_the_selected_device(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    app = _fake_app(tmp_path / "app")
    monkeypatch.setenv(mstudio.APP_ROOT_ENV, str(app))
    monkeypatch.setenv(mstudio.ACTIVE_ENV, "1")
    data_root = tmp_path / "data"
    monkeypatch.setenv(mstudio.DATA_ROOT_ENV, str(data_root))
    calls = []
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(
        mstudio, "ensure_runtime",
        lambda app_source, runtime, **kwargs: calls.append(kwargs) or {
            "python": python, "marker": {"torch": "2.5.0", "numpy": "1.26.0"}},
    )
    monkeypatch.setenv(mstudio.RUNTIME_DIR_ENV, str(tmp_path / "runtime"))
    assert mstudio.main(["setup", "--device", "cpu", "--extras", "export"]) == 0
    assert calls == [{"device": "cpu", "extras": ("export",), "recreate": False}]


def test_packaged_update_explains_the_package_manager(tmp_path, monkeypatch, capsys):
    _clean_env(monkeypatch)
    app = _fake_app(tmp_path / "app")
    monkeypatch.setenv(mstudio.APP_ROOT_ENV, str(app))
    monkeypatch.setenv(mstudio.ACTIVE_ENV, "1")
    assert mstudio.main(["update"]) == 1
    assert "packaged installation" in capsys.readouterr().err


def test_packaged_update_command_forwards_to_the_format_aware_updater(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    app = _fake_app(tmp_path / "app", "2.4.4")
    data_root = tmp_path / "data"
    monkeypatch.setenv(mstudio.APP_ROOT_ENV, str(app))
    monkeypatch.setenv(mstudio.DATA_ROOT_ENV, str(data_root))
    monkeypatch.setenv(mstudio.ACTIVE_ENV, "1")
    appimage = tmp_path / "mstudio-2.4.4-linux-x86_64.AppImage"
    appimage.write_bytes(b"image")
    monkeypatch.setenv("APPIMAGE", str(appimage))
    from mariana import update

    captured = {}
    monkeypatch.setattr(
        update, "packaged_main",
        lambda argv, **kwargs: captured.update(argv=argv, **kwargs) or 0)
    assert mstudio.main(["update", "--check"]) == 0
    assert captured["argv"] == ["--check"]
    assert captured["app_source"] == app.resolve()
    assert captured["work_directory"] == data_root.resolve()
    assert captured["install_format"] == "appimage"


# ---------------------------------------------------------------------------
# Runtime bootstrap
# ---------------------------------------------------------------------------
def test_existing_runtime_python_requires_a_matching_marker(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    runtime = tmp_path / "runtime"
    python = mstudio.runtime_python_path(runtime, windows=False)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    assert mstudio.existing_runtime_python(runtime) is None
    (runtime / "runtime.json").write_text(
        json.dumps({"python": str(python)}), encoding="utf-8")
    assert mstudio.existing_runtime_python(runtime) == python
    override = tmp_path / "other-python"
    override.write_text("#!/bin/sh\n", encoding="utf-8")
    assert mstudio.existing_runtime_python(
        runtime, environ={mstudio.RUNTIME_PYTHON_ENV: str(override)}) == override


def test_a_corrupt_runtime_marker_is_treated_as_absent(tmp_path, monkeypatch):
    _clean_env(monkeypatch)
    runtime = tmp_path / "runtime"
    python = mstudio.runtime_python_path(runtime, windows=False)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    marker = runtime / "runtime.json"
    for payload in (
        {"python": str(python), "extras": [[]]},
        {"python": str(python), "extras": [1, 2]},
        {"python": str(python), "failed_extras": [{"name": "browser"}]},
        {"python": str(python), "extras": "browser"},
    ):
        marker.write_text(json.dumps(payload), encoding="utf-8")
        assert mstudio._read_marker(runtime) is None
        assert mstudio.existing_runtime_python(runtime) is None
    marker.write_text(json.dumps(
        {"python": str(python), "extras": ["browser"], "failed_extras": []}),
        encoding="utf-8")
    assert mstudio._read_marker(runtime) is not None
    assert mstudio.existing_runtime_python(runtime) == python


def _patch_setup_runtime(monkeypatch, *, calls: list):
    def fake_create_venv(interpreter, venv, recreate=False, windows=None,
                         expected_version=None):
        calls.append(("create_venv", Path(venv), recreate, str(interpreter)))
        python = Path(venv) / ("Scripts/python.exe" if windows else "bin/python")
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        python.chmod(0o755)
        return python

    monkeypatch.setattr(setup, "create_venv", fake_create_venv)
    monkeypatch.setattr(setup, "upgrade_pip",
                        lambda python: calls.append(("upgrade_pip", Path(python))))
    monkeypatch.setattr(setup, "install_requirements",
                        lambda python, requirements: calls.append(
                            ("install_requirements", Path(python).name, Path(requirements).name)))
    monkeypatch.setattr(setup, "install_browser",
                        lambda python: calls.append(("install_browser", Path(python).name)))
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "2.5.0", "numpy": "1.26.0"})
    monkeypatch.setattr(mstudio, "interpreter_candidates",
                        lambda **kwargs: [(Path("/usr/bin/python3"), "3.14.10")])


def test_ensure_runtime_creates_reuses_and_reinstalls_the_runtime(tmp_path, monkeypatch):
    app = _fake_app(tmp_path / "app")
    runtime = tmp_path / "runtime"
    calls: list = []
    _patch_setup_runtime(monkeypatch, calls=calls)
    logs: list[str] = []

    first = mstudio.ensure_runtime(app, runtime, device="auto", log=logs.append)
    assert first["created"] is True and first["reused"] is False
    python = mstudio.runtime_python_path(runtime, windows=False)
    assert first["python"] == python and python.is_file()
    marker = json.loads((runtime / "runtime.json").read_text(encoding="utf-8"))
    assert marker["python"] == str(python)
    assert marker["version"] == "2.4.3"
    assert marker["torch"] == "2.5.0" and marker["numpy"] == "1.26.0"
    assert marker["requirements"] == "requirements.txt"
    assert ("upgrade_pip", python) in calls
    assert ("install_requirements", "python", "requirements.txt") in calls

    calls.clear()
    second = mstudio.ensure_runtime(app, runtime, device="auto", log=logs.append)
    assert second["reused"] is True and second["created"] is False
    assert calls == []

    calls.clear()
    with_extras = mstudio.ensure_runtime(app, runtime, device="auto",
                                         extras=("export",), log=logs.append)
    assert with_extras["reused"] is True
    assert ("install_requirements", "python", "requirements-export.txt") in calls
    marker = json.loads((runtime / "runtime.json").read_text(encoding="utf-8"))
    assert marker["extras"] == ["export"]

    calls.clear()
    cpu = mstudio.ensure_runtime(app, runtime, device="cpu", log=logs.append)
    assert cpu["reused"] is True
    assert ("install_requirements", "python", "requirements-cpu.txt") in calls
    marker = json.loads((runtime / "runtime.json").read_text(encoding="utf-8"))
    assert marker["device"] == "cpu"
    assert marker["requirements"] == "requirements-cpu.txt"

    calls.clear()
    rebuilt = mstudio.ensure_runtime(app, runtime, device="cpu", recreate=True,
                                     log=logs.append)
    assert rebuilt["created"] is True and rebuilt["reused"] is False
    assert ("create_venv", runtime / "venv", True, "/usr/bin/python3") in calls


def test_ensure_runtime_reports_a_missing_requirements_file(tmp_path, monkeypatch):
    app = tmp_path / "app"
    app.mkdir()
    (app / "VERSION.txt").write_text("2.4.3\n", encoding="utf-8")
    with pytest.raises(mstudio.MStudioError, match="requirements.txt is missing"):
        mstudio.ensure_runtime(app, tmp_path / "runtime", log=lambda _message: None)


def test_ensure_runtime_uses_uv_when_no_system_python_exists(tmp_path, monkeypatch):
    app = _fake_app(tmp_path / "app")
    runtime = tmp_path / "runtime"
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\n", encoding="utf-8")
    commands: list[list[str]] = []

    def fake_run(command, check=True, env=None):
        commands.append([str(item) for item in command])
        if len(command) >= 3 and command[1] == "venv":
            venv = Path(command[-1])
            python = mstudio.runtime_python_path(venv.parent, windows=False)
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("#!/bin/sh\n", encoding="utf-8")
        class Completed:
            returncode = 0
        return Completed()

    monkeypatch.setattr(mstudio, "interpreter_candidates", lambda **kwargs: [])
    monkeypatch.setattr(setup, "ensure_uv", lambda install=True: uv)
    monkeypatch.setattr(setup, "find_uv", lambda: uv)
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "2.5.0", "numpy": "1.26.0"})
    monkeypatch.setattr(mstudio.subprocess, "run", fake_run)
    logs: list[str] = []
    result = mstudio.ensure_runtime(app, runtime, log=logs.append)
    assert result["created"] is True
    python = mstudio.runtime_python_path(runtime, windows=False)
    assert python.is_file()
    assert commands[0][0] == str(uv) and commands[0][1] == "venv"
    assert commands[1][:4] == [str(uv), "pip", "install", "--python"]
    assert commands[1][-2:] == ["-r", str(app / "requirements.txt")]
    marker = json.loads((runtime / "runtime.json").read_text(encoding="utf-8"))
    assert marker["uv"] is True


def test_interpreter_candidates_filters_old_pythons(monkeypatch):
    versions = {"python3.14": "/opt/py314/python3.14",
                "python3.9": "/opt/py39/python3.9",
                "python3": "/opt/py312/python3"}

    def fake_which(name, path=None):
        return versions.get(name)

    monkeypatch.setattr(mstudio.shutil, "which", fake_which)
    monkeypatch.setattr(setup, "interpreter_version",
                        lambda path: {"python3.14": "3.14.10",
                                      "python3.9": "3.9.18",
                                      "python3": "3.12.4"}[Path(path).name])
    candidates = mstudio.interpreter_candidates(environ={"PATH": "/usr/bin"})
    assert [version for _path, version in candidates] == ["3.14.10", "3.12.4"]


def test_studio_parser_defaults_and_root(tmp_path):
    options = mstudio.studio_parser().parse_args([])
    assert options.host == "127.0.0.1"
    assert options.port == 8765
    assert options.root is None
    custom = mstudio.studio_parser().parse_args(
        ["--host", "0.0.0.0", "--port", "9000", "--no-browser", "--allow-remote",
         "--root", str(tmp_path)])
    assert custom.host == "0.0.0.0" and custom.port == 9000
    assert custom.no_browser and custom.allow_remote and custom.root == str(tmp_path)


def test_version_file_takes_precedence_over_the_package(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    assert mstudio.read_version(app).startswith("2.4")
    (app / "VERSION.txt").write_text("9.9.9\n", encoding="utf-8")
    assert mstudio.read_version(app) == "9.9.9"
    (app / "VERSION.txt").write_text(
        "<<<<<<< Updated upstream\n8.8.8\n=======\n2.0.0\n>>>>>>> Stashed changes\n",
        encoding="utf-8")
    assert mstudio.read_version(app) == "8.8.8"


def test_env_vars_use_the_documented_names():
    assert os.environ.get(mstudio.ACTIVE_ENV) != "1"
    assert mstudio.APP_ROOT_ENV == "MARIANA_APP_ROOT"
    assert mstudio.DATA_ROOT_ENV == "MARIANA_ROOT"
