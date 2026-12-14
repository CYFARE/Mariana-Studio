"""The cross-platform ``mariana setup`` bootstrap."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mariana import setup
from tests.helpers import ROOT


def test_minor_and_exact_versions_select_the_newest_patch():
    versions = ["3.12.7", "3.13.1", "3.13.10", "3.13.2", "system", "3.13.4/envs/work"]
    assert setup.best_version(versions, "3.13") == "3.13.10"
    assert setup.best_version(versions, "3.13.2") == "3.13.2"
    assert setup.best_version(versions, "3.11") is None
    assert setup.version_matches("3.14.10", "3.14")
    assert not setup.version_matches("3.14.10", "3.1")


def test_the_default_follows_the_running_interpreter_and_falls_back():
    class Current:
        major = 3
        minor = 13

    class Old:
        major = 3
        minor = 8

    assert setup.default_python(Current()) == "3.13"
    assert setup.default_python(Old()) == setup.FALLBACK_PYTHON


def test_too_old_pythons_are_rejected_with_instructions():
    with pytest.raises(setup.SetupError, match="Python 3.10 or newer"):
        setup.require_supported("3.9.18")
    setup.require_supported("3.14.2")


def test_installed_pyenv_versions_are_reused_before_installing(monkeypatch):
    monkeypatch.setattr(setup, "installed_versions", lambda pyenv: ["3.13.2", "3.14.1"])
    monkeypatch.setattr(setup, "available_versions",
                        lambda pyenv: pytest.fail("must not query installable versions"))
    assert setup.ensure_pyenv_python(Path("/fake/pyenv"), "3.14") == "3.14.1"


def test_a_missing_pyenv_version_is_installed_at_the_newest_patch(monkeypatch):
    state = {"installed": []}
    calls = []

    def record(command, what):
        calls.append(command)
        state["installed"] = ["3.14.2"]

    monkeypatch.setattr(setup, "installed_versions", lambda pyenv: list(state["installed"]))
    monkeypatch.setattr(setup, "available_versions", lambda pyenv: ["3.14.1", "3.14.2", "3.15.0"])
    monkeypatch.setattr(setup, "_stream", record)

    assert setup.ensure_pyenv_python(Path("/fake/pyenv"), "3.14") == "3.14.2"
    assert calls and calls[0][-1] == "3.14.2" and "install" in calls[0]


def test_pyenv_listings_ignore_virtualenvs_and_non_versions(monkeypatch):
    outputs = {
        "versions": "3.12.8\n3.13.4\nsystem\n3.13.4/envs/work\n",
        "install": "Available versions:\n  3.13.9\n  3.14.0t\n",
    }

    def fake_capture(command):
        return 0, outputs["install" if "--list" in command else "versions"]

    monkeypatch.setattr(setup, "_capture", fake_capture)
    assert setup.installed_versions(Path("/fake/pyenv")) == ["3.12.8", "3.13.4"]
    assert setup.available_versions(Path("/fake/pyenv")) == ["3.13.9"]


def test_pyenv_is_found_through_pyenv_root(tmp_path, monkeypatch):
    executable = tmp_path / "bin" / "pyenv"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("PYENV_ROOT", str(tmp_path))
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    assert setup.find_pyenv() == executable


def test_every_requirements_profile_exists():
    for name in list(setup.DEVICE_REQUIREMENTS.values()) + list(setup.EXTRAS.values()):
        assert (ROOT / name).is_file(), name


def test_device_profiles_and_extras_are_validated():
    assert setup.requirements_for("auto") == "requirements.txt"
    assert setup.requirements_for("cpu") == "requirements-cpu.txt"
    with pytest.raises(setup.SetupError, match="Unknown device profile"):
        setup.requirements_for("tpu")

    assert setup.parse_extras("export, data") == ["data", "export"]
    assert setup.parse_extras("browser") == ["browser"]
    assert setup.parse_extras("all") == list(setup.EXTRAS)
    assert setup.parse_extras("") == []
    with pytest.raises(setup.SetupError, match="Unknown optional group"):
        setup.parse_extras("gpu")


def test_venv_paths_follow_the_platform(tmp_path):
    assert setup.venv_python(tmp_path / "venv", windows=False) == tmp_path / "venv" / "bin" / "python"
    assert setup.venv_python(tmp_path / "venv", windows=True) == \
        tmp_path / "venv" / "Scripts" / "python.exe"


def test_venv_version_reads_pyvenv_cfg(tmp_path):
    (tmp_path / "pyvenv.cfg").write_text(
        "home = /usr/bin\nversion_info = 3.14.10.final.0\n", encoding="utf-8",
    )
    assert setup.venv_version(tmp_path) == "3.14.10"
    (tmp_path / "pyvenv.cfg").write_text("version = 3.13.2\n", encoding="utf-8")
    assert setup.venv_version(tmp_path) == "3.13.2"


def test_an_existing_venv_for_another_python_line_needs_recreate(tmp_path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("", encoding="utf-8")
    (venv / "pyvenv.cfg").write_text("version = 3.10.4\n", encoding="utf-8")
    with pytest.raises(setup.SetupError, match="--recreate"):
        setup.create_venv(Path("/unused/python"), venv, windows=False,
                          expected_version="3.14.2")


def test_project_venv_honours_the_environment_override(tmp_path, monkeypatch):
    custom = tmp_path / "custom"
    python = setup.venv_python(custom)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    monkeypatch.setenv("MARIANA_VENV", str(custom))
    assert setup.project_venv_python(tmp_path) == python


def test_recreate_refuses_to_delete_a_plain_directory(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep", encoding="utf-8")
    assert not setup.can_recreate(folder)
    with pytest.raises(setup.SetupError, match="will not delete it"):
        setup.create_venv(Path(sys.executable), folder, recreate=True)
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "keep"


def test_create_venv_makes_a_working_interpreter(tmp_path):
    venv = tmp_path / "venv"
    try:
        python = setup.create_venv(Path(sys.executable), venv)
    except setup.SetupError as error:  # a Python without ensurepip
        pytest.skip(str(error))
    assert python.is_file()
    assert (venv / "pyvenv.cfg").is_file()


def test_parser_defaults_and_exclusive_pyenv_flags():
    args = setup.build_parser().parse_args([])
    assert args.device == "auto"
    assert args.venv is None and args.python is None and args.extras == ""
    with pytest.raises(SystemExit):
        setup.build_parser().parse_args(["--install-pyenv", "--no-pyenv"])


def test_pyenv_is_preferred_over_the_system_interpreter(monkeypatch):
    monkeypatch.setattr(setup, "find_pyenv", lambda: Path("/pyenv/bin/pyenv"))
    monkeypatch.setattr(setup, "ensure_pyenv_python", lambda pyenv, requested: "3.13.4")
    monkeypatch.setattr(
        setup, "pyenv_interpreter",
        lambda pyenv, version: Path("/pyenv/versions") / version / "bin" / "python",
    )
    python, version, provider = setup._choose_interpreter("3.13", False, False)
    assert python == Path("/pyenv/versions/3.13.4/bin/python")
    assert version == "3.13.4"
    assert provider == "pyenv 3.13.4"


def test_main_reports_bad_extras_without_a_traceback(capsys):
    assert setup.main(["--extras", "gpu"]) == 1
    output = capsys.readouterr().out
    assert "Setup failed" in output
    assert "data, export, finetune" in output


def test_recreate_refuses_when_running_inside_the_venv(tmp_path, monkeypatch):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("", encoding="utf-8")
    (venv / "pyvenv.cfg").write_text("version = 3.14.0\n", encoding="utf-8")
    monkeypatch.setattr(setup.sys, "executable", str(venv / "bin" / "python"))
    with pytest.raises(setup.SetupError, match="deactivate"):
        setup.create_venv(Path("/unused/python"), venv, recreate=True, windows=False)


def test_setup_can_run_before_torch_is_available():
    code, output = setup._capture([
        sys.executable, "-c",
        "import sys, mariana.setup; print('torch' in sys.modules)",
    ])
    assert code == 0
    assert output.strip().splitlines()[-1] == "False"


def test_pyenv_prefix_falls_back_to_the_versions_directory(tmp_path, monkeypatch):
    pyenv = tmp_path / "pyenv-win" / "bin" / "pyenv.bat"
    pyenv.parent.mkdir(parents=True)
    pyenv.write_text("", encoding="utf-8")
    prefix = tmp_path / "pyenv-win" / "versions" / "3.14.2"
    prefix.mkdir(parents=True)
    monkeypatch.setattr(setup, "_capture", lambda command: (1, "no such command"))
    assert setup._pyenv_prefix(pyenv, "3.14.2") == prefix


def test_install_pyenv_clones_into_an_empty_target(tmp_path, monkeypatch):
    target = tmp_path / "pyenv"

    def fake_stream(command, what):
        assert command[:3] == ["git", "clone", "--depth"]
        (target / "bin").mkdir(parents=True)
        (target / "bin" / "pyenv").write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(setup, "_stream", fake_stream)
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/git")
    assert setup.install_pyenv(target, windows=False) == target / "bin" / "pyenv"


def test_install_pyenv_refuses_to_use_a_populated_directory(tmp_path, monkeypatch):
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/git")
    with pytest.raises(setup.SetupError, match="already contains files"):
        setup.install_pyenv(tmp_path, windows=False)


def test_reexec_switches_a_script_to_the_project_venv(tmp_path, monkeypatch):
    python = setup.venv_python(tmp_path / ".venv")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/system")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(setup.sys, "argv", ["mariana.py", "studio"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(
                            (path, arguments, environment)))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv("MARIANA_NO_VENV", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv("MARIANA_NOGIL", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_PYTHON", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_VENV", raising=False)

    setup.reexec_in_venv()
    assert calls and calls[0][0] == str(python)
    assert calls[0][1] == [str(python), "mariana.py", "studio"]
    assert calls[0][2]["MARIANA_VENV_ACTIVE"] == "1"


def test_reexec_uses_the_module_form_for_python_m_mariana(tmp_path, monkeypatch):
    python = setup.venv_python(tmp_path / ".venv")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/system")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(setup.sys, "argv", ["/repo/mariana/__main__.py", "studio"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(arguments))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv("MARIANA_NO_VENV", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_PYTHON", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_VENV", raising=False)

    setup.reexec_in_venv(module=True)
    assert calls == [[str(python), "-m", "mariana", "studio"]]


def test_reexec_stays_put_inside_a_venv_or_when_disabled(tmp_path, monkeypatch):
    python = setup.venv_python(tmp_path / ".venv")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.os, "execve", lambda *arguments: calls.append(arguments))
    monkeypatch.setattr(setup.sys, "prefix", "/system/venv")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv("MARIANA_NO_VENV", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv("MARIANA_NOGIL", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_PYTHON", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_VENV", raising=False)

    setup.reexec_in_venv()
    assert calls == []

    monkeypatch.setattr(setup.sys, "prefix", "/system")
    monkeypatch.setenv("MARIANA_NO_VENV", "1")
    setup.reexec_in_venv()
    assert calls == []


def test_reexec_selects_the_free_threaded_venv_when_requested(tmp_path, monkeypatch):
    python = setup.venv_python(tmp_path / ".venv-nogil")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/system/venv")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(setup.sys, "argv", ["mariana.py", "studio"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(
                            (path, arguments, environment)))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_PYTHON", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_VENV", raising=False)
    monkeypatch.setattr(setup, "nogil_python", lambda root=None: python)

    setup.reexec_in_venv(nogil=True)
    assert calls and calls[0][0] == str(python)
    assert calls[0][1] == [str(python), "mariana.py", "studio"]
    assert calls[0][2]["MARIANA_VENV_ACTIVE"] == "1"
    assert calls[0][2][setup.NOGIL_ACTIVE] == "1"
    assert calls[0][2]["PYTHON_GIL"] == "0"


def test_an_explicit_gpu_request_warns_about_a_cpu_only_nogil_lane(
        tmp_path, monkeypatch, capsys):
    python = setup.venv_python(tmp_path / ".venv-nogil")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/system/venv")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(setup.sys, "argv", ["mariana.py", "train", "--device", "cuda"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(
                            (path, arguments, environment)))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv(setup.NOGIL_ENV, raising=False)
    monkeypatch.setattr(setup, "nogil_python", lambda root=None: python)
    monkeypatch.setattr(setup, "torch_capabilities", lambda path, **kwargs: {
        "torch": True, "version": "2.15.0+cpu", "cuda_available": False,
    })
    monkeypatch.setattr(setup, "accelerator", lambda caps: "")

    setup.reexec_in_venv(nogil=True)
    output = capsys.readouterr().out
    assert "without CUDA support" in output
    assert "--profile cuda --reinstall" in output
    assert calls and calls[0][0] == str(python)


def test_a_missing_nogil_lane_falls_back_to_the_gil_venv(tmp_path, monkeypatch, capsys):
    python = setup.venv_python(tmp_path / ".venv")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/system")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(setup.sys, "argv", ["mariana.py", "studio"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(
                            (path, arguments, environment)))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_PYTHON", raising=False)
    monkeypatch.delenv("MARIANA_NOGIL_VENV", raising=False)
    monkeypatch.setattr(setup, "nogil_python", lambda root=None: None)

    setup.reexec_in_venv(nogil=True)
    assert "missing or not usable" in capsys.readouterr().out
    assert calls and calls[0][0] == str(python)
    assert setup.NOGIL_ACTIVE not in calls[0][2] or calls[0][2][setup.NOGIL_ACTIVE] != "1"


def test_an_activated_venv_is_not_replaced_by_the_nogil_lane(tmp_path, monkeypatch):
    gil = setup.venv_python(tmp_path / ".venv")
    gil.parent.mkdir(parents=True)
    gil.write_text("", encoding="utf-8")
    nogil = setup.venv_python(tmp_path / ".venv-nogil")
    nogil.parent.mkdir(parents=True)
    nogil.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/venv")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/venv/bin/python")
    monkeypatch.setattr(setup.sys, "argv", ["mariana.py", "studio"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(
                            (path, arguments, environment)))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv("MARIANA_NOGIL", raising=False)
    monkeypatch.setattr(setup, "nogil_python", lambda root=None: nogil)

    setup.reexec_in_venv()
    assert calls == []  # an activated GIL venv is respected

    setup.reexec_in_venv(nogil=True)
    assert calls and calls[0][0] == str(nogil)


def test_the_free_threaded_lane_is_the_default_when_verified(tmp_path, monkeypatch):
    gil = setup.venv_python(tmp_path / ".venv")
    gil.parent.mkdir(parents=True)
    gil.write_text("", encoding="utf-8")
    nogil = setup.venv_python(tmp_path / ".venv-nogil")
    nogil.parent.mkdir(parents=True)
    nogil.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/system")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(setup.sys, "argv", ["mariana.py", "studio"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(
                            (path, arguments, environment)))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv("MARIANA_NOGIL", raising=False)
    monkeypatch.setattr(setup, "nogil_python", lambda root=None: nogil)

    setup.reexec_in_venv()
    assert calls and calls[0][0] == str(nogil)
    assert calls[0][2][setup.NOGIL_ACTIVE] == "1"
    assert calls[0][2]["PYTHON_GIL"] == "0"


def test_an_explicit_gil_choice_wins_over_the_default(tmp_path, monkeypatch):
    gil = setup.venv_python(tmp_path / ".venv")
    gil.parent.mkdir(parents=True)
    gil.write_text("", encoding="utf-8")
    nogil = setup.venv_python(tmp_path / ".venv-nogil")
    nogil.parent.mkdir(parents=True)
    nogil.write_text("", encoding="utf-8")
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.sys, "prefix", "/system")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(setup.sys, "argv", ["mariana.py", "studio"])
    monkeypatch.setattr(setup.os, "execve",
                        lambda path, arguments, environment: calls.append(
                            (path, arguments, environment)))
    monkeypatch.delenv("MARIANA_VENV_ACTIVE", raising=False)
    monkeypatch.delenv(setup.NOGIL_ACTIVE, raising=False)
    monkeypatch.delenv("MARIANA_NOGIL", raising=False)
    monkeypatch.setattr(setup, "nogil_python", lambda root=None: nogil)

    setup.reexec_in_venv(nogil=False)
    assert calls and calls[0][0] == str(gil)
    assert setup.NOGIL_ACTIVE not in calls[0][2]


def test_the_nogil_marker_prevents_a_reenactment_loop(tmp_path, monkeypatch):
    python = setup.venv_python(tmp_path / ".venv-nogil")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(setup.os, "execve", lambda *arguments: calls.append(arguments))
    monkeypatch.setattr(setup.sys, "executable", str(python))
    monkeypatch.setenv(setup.NOGIL_ACTIVE, "1")
    monkeypatch.setenv("MARIANA_VENV_ACTIVE", "1")

    setup.reexec_in_venv(nogil=True)
    assert calls == []


def test_run_installs_the_profile_and_optional_groups(tmp_path, monkeypatch, capsys):
    calls = []

    def record_venv(interpreter, venv, recreate=False, expected_version=None):
        calls.append(("venv", interpreter, recreate, expected_version))
        return Path("/venv/python")

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        setup, "_choose_interpreter",
        lambda requested, install, no_pyenv: (
            Path("/chosen/python"), "3.14.2", "pyenv 3.14.2"),
    )
    monkeypatch.setattr(setup, "create_venv", record_venv)
    monkeypatch.setattr(setup, "upgrade_pip", lambda python: calls.append(("pip", python)))
    monkeypatch.setattr(
        setup, "install_requirements",
        lambda python, path: calls.append(("requirements", path.name)),
    )
    monkeypatch.setattr(
        setup, "verify_environment",
        lambda python: {"torch": "9.9", "numpy": "1.0", "cuda": False},
    )

    args = setup.build_parser().parse_args([
        "--device", "cpu", "--extras", "export", "--recreate", "--no-nogil",
    ])
    assert setup.run(args) == 0
    installed = [call[1] for call in calls if call[0] == "requirements"]
    assert installed == ["requirements-cpu.txt", "requirements-export.txt"]
    assert ("venv", Path("/chosen/python"), True, "3.14.2") in calls
    output = capsys.readouterr().out
    assert output and "Verified GIL lane: torch 9.9" in output


def test_run_downloads_chromium_for_the_browser_group(tmp_path, monkeypatch, capsys):
    calls = []

    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        setup, "_choose_interpreter",
        lambda requested, install, no_pyenv: (
            Path("/chosen/python"), "3.14.2", "pyenv 3.14.2"),
    )
    monkeypatch.setattr(
        setup, "create_venv", lambda *args, **kwargs: Path("/venv/python"))
    monkeypatch.setattr(setup, "upgrade_pip", lambda python: None)
    monkeypatch.setattr(
        setup, "install_requirements",
        lambda python, path: calls.append(("requirements", path.name)),
    )
    monkeypatch.setattr(
        setup, "install_browser",
        lambda python: calls.append(("chromium", str(python))),
    )
    monkeypatch.setattr(
        setup, "verify_environment",
        lambda python: {"torch": "9.9", "numpy": "1.0", "cuda": False},
    )

    args = setup.build_parser().parse_args([
        "--device", "cpu", "--extras", "browser", "--no-nogil",
    ])
    assert setup.run(args) == 0
    assert calls == [
        ("requirements", "requirements-cpu.txt"),
        ("requirements", "requirements-browser.txt"),
        ("chromium", "/venv/python"),
    ]
    assert "Verified GIL lane: torch 9.9" in capsys.readouterr().out


def test_uv_is_installed_into_the_user_bin_folder(tmp_path, monkeypatch):
    install_dir = tmp_path / "bin"
    monkeypatch.setenv("UV_INSTALL_DIR", str(install_dir))
    monkeypatch.setattr(setup, "_download_text", lambda url: "#!/bin/sh\n")
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: None)
    calls = []

    def fake_stream(command, what, env=None):
        calls.append((command, dict(env or {})))
        install_dir.mkdir(parents=True, exist_ok=True)
        (install_dir / "uv").write_text("", encoding="utf-8")
        (install_dir / "uv").chmod(0o755)

    monkeypatch.setattr(setup, "_stream_with_env", fake_stream)
    assert setup.install_uv(windows=False) == install_dir / "uv"
    assert calls and calls[0][0][0] == "sh"
    assert calls[0][1]["UV_NO_MODIFY_PATH"] == "1"
    assert calls[0][1]["UV_INSTALL_DIR"] == str(install_dir)


def test_install_uv_uses_powershell_and_the_windows_executable(
        tmp_path, monkeypatch):
    install_dir = tmp_path / "bin"
    monkeypatch.setenv("UV_INSTALL_DIR", str(install_dir))
    monkeypatch.setattr(setup, "_download_text", lambda url: "# installer\n")
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: None)
    monkeypatch.setattr(setup.shutil, "which",
                        lambda name: "/usr/bin/powershell" if name == "powershell" else None)
    calls = []

    def fake_stream(command, what, env=None):
        calls.append((command, dict(env or {})))
        install_dir.mkdir(parents=True, exist_ok=True)
        (install_dir / "uv.exe").write_text("", encoding="utf-8")

    monkeypatch.setattr(setup, "_stream_with_env", fake_stream)
    assert setup.install_uv(windows=True) == install_dir / "uv.exe"
    assert calls[0][0][0] == "powershell"
    assert "-File" in calls[0][0]
    assert calls[0][1]["UV_INSTALL_DIR"] == str(install_dir)


def test_install_uv_falls_back_to_pwsh_when_powershell_is_missing(
        tmp_path, monkeypatch):
    install_dir = tmp_path / "bin"
    monkeypatch.setenv("UV_INSTALL_DIR", str(install_dir))
    monkeypatch.setattr(setup, "_download_text", lambda url: "# installer\n")
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: None)
    monkeypatch.setattr(setup.shutil, "which",
                        lambda name: "/usr/bin/pwsh" if name == "pwsh" else None)
    calls = []

    def fake_stream(command, what, env=None):
        calls.append(command[0])
        install_dir.mkdir(parents=True, exist_ok=True)
        (install_dir / "uv.exe").write_text("", encoding="utf-8")

    monkeypatch.setattr(setup, "_stream_with_env", fake_stream)
    assert setup.install_uv(windows=True) == install_dir / "uv.exe"
    assert calls == ["pwsh"]


def test_a_failing_powershell_install_is_not_retried(tmp_path, monkeypatch):
    install_dir = tmp_path / "bin"
    monkeypatch.setenv("UV_INSTALL_DIR", str(install_dir))
    monkeypatch.setattr(setup, "_download_text", lambda url: "# installer\n")
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: None)
    monkeypatch.setattr(setup.shutil, "which",
                        lambda name: "/usr/bin/powershell" if name == "powershell" else None)
    calls = []

    def fail(command, what, env=None):
        calls.append(command[0])
        raise setup.SetupError("installer failed")

    monkeypatch.setattr(setup, "_stream_with_env", fail)
    with pytest.raises(setup.SetupError, match="installer failed"):
        setup.install_uv(windows=True)
    assert calls == ["powershell"]


def test_install_uv_explains_missing_windows_shells(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_INSTALL_DIR", str(tmp_path / "bin"))
    monkeypatch.setattr(setup, "_download_text", lambda url: "# installer\n")
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: None)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    with pytest.raises(setup.SetupError, match="PowerShell or pwsh"):
        setup.install_uv(windows=True)


def test_recreate_refuses_before_rebuilding_from_an_activated_lane(
        tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.delenv("MARIANA_NOGIL_VENV", raising=False)
    for name in (".venv", ".venv-nogil"):
        lane = tmp_path / name
        python = setup.venv_python(lane, windows=False)
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("", encoding="utf-8")
        (lane / "pyvenv.cfg").write_text("version = 3.14.0\n", encoding="utf-8")
        monkeypatch.setattr(setup.sys, "executable", str(python))
        monkeypatch.setattr(setup, "_choose_interpreter",
                            lambda *args: pytest.fail("must refuse before side effects"))
        args = setup.build_parser().parse_args(["--recreate", "--device", "cpu"])
        with pytest.raises(setup.SetupError, match="lives inside"):
            setup.run(args)


def test_setup_refuses_colliding_gil_and_nogil_paths(tmp_path, monkeypatch):
    shared = tmp_path / "env"
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setenv("MARIANA_NOGIL_VENV", str(shared))
    for gil in (shared, shared / "nested"):
        args = setup.build_parser().parse_args(["--venv", str(gil), "--device", "cpu"])
        with pytest.raises(setup.SetupError, match="separate folders"):
            setup.run(args)


def test_a_container_without_a_home_directory_stays_actionable(
        monkeypatch):
    monkeypatch.setattr(setup, "_home_directory", lambda: None)
    monkeypatch.delenv("UV_INSTALL_DIR", raising=False)
    monkeypatch.delenv("MARIANA_UV", raising=False)
    monkeypatch.delenv("PYENV_ROOT", raising=False)
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    assert setup.find_uv(windows=False) is None
    assert setup.find_pyenv() is None
    with pytest.raises(setup.SetupError, match="UV_INSTALL_DIR"):
        setup.install_uv(windows=False)


def test_find_uv_accepts_a_command_name_override(tmp_path, monkeypatch):
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\n", encoding="utf-8")
    uv.chmod(0o755)
    monkeypatch.setenv("MARIANA_UV", "custom-uv")
    monkeypatch.setattr(
        setup.shutil, "which",
        lambda name: str(uv) if name == "custom-uv" else None,
    )
    assert setup.find_uv(windows=False) == uv


def test_a_broken_interpreter_candidate_is_ignored(monkeypatch):
    def broken(*args, **kwargs):
        raise setup.SetupError("not executable")

    monkeypatch.setattr(setup, "_capture", broken)
    assert setup.interpreter_version(Path("/missing/python")) is None
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    assert setup.find_free_threaded_interpreter(Path("/uv"), install=False) is None


def test_remove_venv_reports_a_locked_environment(tmp_path, monkeypatch):
    def locked(path):
        raise OSError("file is in use")

    monkeypatch.setattr(setup.shutil, "rmtree", locked)
    with pytest.raises(setup.SetupError, match="Close Studio"):
        setup._remove_venv(tmp_path / "venv")


def test_create_venv_rebuilds_a_venv_without_an_interpreter(tmp_path, monkeypatch):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("version = 3.14.0\n", encoding="utf-8")
    python = setup.venv_python(venv, windows=False)

    def fake_stream(command, what):
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("", encoding="utf-8")

    monkeypatch.setattr(setup, "_stream", fake_stream)
    monkeypatch.setattr(setup, "ensure_pip", lambda *args, **kwargs: None)
    assert setup.create_venv(Path(sys.executable), venv, windows=False) == python


def test_a_partial_lane_marked_by_setup_is_rebuilt(tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("version = 3.14\n", encoding="utf-8")
    (venv / setup.NOGIL_MARKER).write_text('{"ready": false}\n', encoding="utf-8")
    python = setup.venv_python(venv, windows=False)

    def fake_stream(command, what):
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("", encoding="utf-8")

    monkeypatch.setattr(setup, "_stream", fake_stream)
    monkeypatch.setattr(setup, "ensure_pip", lambda *args, **kwargs: None)
    monkeypatch.setattr(setup, "_usable_free_threaded", lambda python: True)
    assert setup.create_nogil_venv(
        Path("/uv"), Path("/free-threaded/python"), venv, windows=False) == python


def test_a_failed_gil_creation_removes_the_partial_directory(tmp_path, monkeypatch):
    venv = tmp_path / "venv"

    def fake_stream(command, what):
        venv.mkdir(exist_ok=True)
        (venv / "partial.txt").write_text("left behind", encoding="utf-8")
        raise setup.SetupError("venv failed")

    monkeypatch.setattr(setup, "_stream", fake_stream)
    with pytest.raises(setup.SetupError, match="Could not create"):
        setup.create_venv(Path(sys.executable), venv, windows=False)
    assert not venv.exists()


def test_a_marker_never_makes_an_ordinary_directory_deletable(tmp_path):
    venv = tmp_path / "documents"
    venv.mkdir()
    (venv / "notes.txt").write_text("keep me", encoding="utf-8")
    (venv / setup.NOGIL_MARKER).write_text('{"ready": false}\n', encoding="utf-8")
    with pytest.raises(setup.SetupError, match="not a virtual environment"):
        setup.create_nogil_venv(None, Path("/free-threaded/python"), venv, windows=False)
    assert (venv / "notes.txt").is_file()

    other = tmp_path / "ordinary"
    other.mkdir()
    setup._write_nogil_marker(other, None, "cpu", [], None, ready=False)
    assert not (other / setup.NOGIL_MARKER).exists()


def test_create_nogil_venv_uses_the_windows_scripts_layout(tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    python = setup.venv_python(venv, windows=True)
    commands = []

    def fake_stream(command, what):
        commands.append(command)
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("", encoding="utf-8")

    monkeypatch.setattr(setup, "_stream", fake_stream)
    monkeypatch.setattr(setup, "ensure_pip", lambda *args, **kwargs: None)
    monkeypatch.setattr(setup, "_usable_free_threaded", lambda python: True)
    result = setup.create_nogil_venv(
        Path("/uv"), Path("/free-threaded/python"), venv, windows=True)
    assert result == python
    assert python.parent.name == "Scripts"
    assert commands and "--seed" in commands[0]


def test_ensure_uv_validates_a_broken_binary(tmp_path, monkeypatch):
    uv = tmp_path / "uv"
    uv.write_text("", encoding="utf-8")
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: uv)
    monkeypatch.setattr(setup, "_capture", lambda *args, **kwargs: (1, "broken"))
    monkeypatch.setattr(setup, "install_uv", lambda windows=None: uv)
    assert setup.ensure_uv() is None


def test_ensure_uv_accepts_a_working_binary(tmp_path, monkeypatch):
    uv = tmp_path / "uv"
    uv.write_text("", encoding="utf-8")
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: uv)
    monkeypatch.setattr(setup, "_capture", lambda *args, **kwargs: (0, "uv 1.0"))
    assert setup.ensure_uv() == uv


def test_a_failed_uv_install_is_a_warning_not_a_setup_failure(monkeypatch, capsys):
    monkeypatch.setattr(setup, "find_uv", lambda windows=None: None)

    def fail(windows=None):
        raise setup.SetupError("no network")

    monkeypatch.setattr(setup, "install_uv", fail)
    assert setup.ensure_uv() is None
    assert "no network" in capsys.readouterr().out


def test_ensure_pip_seeds_a_uv_created_venv(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")
    responses = iter([(1, "no pip"), (0, ""), (0, ""), (0, "")])
    commands = []

    def fake_capture(command, env=None, timeout=None):
        commands.append(command)
        return next(responses)

    monkeypatch.setattr(setup, "_capture", fake_capture)
    setup.ensure_pip(Path("/uv"), python)
    assert commands[0][-1] == "--version"
    assert commands[1][:4] == ["/uv", "pip", "install", "--python"]


def test_a_lane_without_an_interpreter_is_rebuilt_with_seeded_pip(tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("version = 3.14\n", encoding="utf-8")
    python = setup.venv_python(venv, windows=False)
    commands = []

    def fake_stream(command, what):
        commands.append(command)
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("", encoding="utf-8")

    monkeypatch.setattr(setup, "_stream", fake_stream)
    monkeypatch.setattr(setup, "ensure_pip", lambda *args, **kwargs: None)
    monkeypatch.setattr(setup, "_usable_free_threaded", lambda python: True)
    result = setup.create_nogil_venv(
        Path("/uv"), Path("/free-threaded/python"), venv, windows=False)
    assert result == python
    assert commands and "--seed" in commands[0]
    assert "--python" in commands[0]


def test_prepare_nogil_lane_marks_a_ready_lane(tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("version = 3.14\n", encoding="utf-8")
    python = venv / "bin" / "python"
    python.parent.mkdir()
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(setup, "create_nogil_venv",
                        lambda uv, interpreter, target, recreate=False: python)
    monkeypatch.setattr(setup, "install_requirements", lambda python, path: None)
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "9.9", "numpy": "1.0"})
    monkeypatch.setattr(setup, "probe_lane", lambda python: {
        "path": str(python), "version": "3.14.0", "free_threaded": True,
        "gil_enabled": False, "pip": True,
    })
    details, result = setup.prepare_nogil_lane(
        tmp_path, venv, Path("/free-threaded/python"), None, "cpu", [], False, [])
    assert result == python and details["torch"] == "9.9"
    marker = json.loads((venv / setup.NOGIL_MARKER).read_text(encoding="utf-8"))
    assert marker["ready"] is True and marker["free_threaded"] is True


def test_an_interrupted_lane_install_marks_the_lane_unready(
        tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("version = 3.14\n", encoding="utf-8")
    python = venv / "bin" / "python"
    python.parent.mkdir()
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(setup, "create_nogil_venv", lambda *args, **kwargs: python)
    monkeypatch.setattr(setup, "probe_lane", lambda path: {
        "path": str(path), "version": "3.14.0", "free_threaded": True,
        "gil_enabled": False, "pip": True,
    })
    monkeypatch.setattr(
        setup, "install_requirements",
        lambda python, path: (_ for _ in ()).throw(KeyboardInterrupt()))

    with pytest.raises(KeyboardInterrupt):
        setup.prepare_nogil_lane(
            tmp_path, venv, Path("/free-threaded/python"), None, "cpu", [], False, [])
    marker = json.loads((venv / setup.NOGIL_MARKER).read_text(encoding="utf-8"))
    assert marker["ready"] is False


def test_prepare_nogil_lane_marks_a_failed_lane_unready(tmp_path, monkeypatch, capsys):
    venv = tmp_path / ".venv-nogil"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("version = 3.14\n", encoding="utf-8")
    monkeypatch.setattr(setup, "create_nogil_venv",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            setup.SetupError("wheel missing")))
    details, result = setup.prepare_nogil_lane(
        tmp_path, venv, Path("/free-threaded/python"), None, "cpu", [], False, [])
    assert details is None and result is None
    assert "wheel missing" in capsys.readouterr().out
    marker = json.loads((venv / setup.NOGIL_MARKER).read_text(encoding="utf-8"))
    assert marker["ready"] is False


def test_setup_no_uv_does_not_install_a_free_threaded_python(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        setup, "_choose_interpreter",
        lambda requested, install, no_pyenv: (
            Path("/chosen/python"), "3.14.2", "pyenv 3.14.2"),
    )
    monkeypatch.setattr(
        setup, "create_venv", lambda *args, **kwargs: Path("/venv/python"))
    monkeypatch.setattr(setup, "upgrade_pip", lambda python: None)
    monkeypatch.setattr(setup, "install_requirements", lambda python, path: None)
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "9.9", "numpy": "1.0"})
    ensured, seen = [], []

    monkeypatch.setattr(
        setup, "ensure_uv",
        lambda install=True: ensured.append(install) or Path("/uv"),
    )

    def find(uv, install=False):
        seen.append((uv, install))
        return None

    monkeypatch.setattr(setup, "find_free_threaded_interpreter", find)

    def unexpected(*args, **kwargs):
        raise AssertionError("the lane must not be prepared without a free-threaded Python")

    monkeypatch.setattr(setup, "prepare_nogil_lane", unexpected)
    args = setup.build_parser().parse_args(["--device", "cpu", "--no-uv"])
    assert setup.run(args) == 0
    assert ensured == [False]
    assert seen == [(Path("/uv"), False)]
    assert "could not obtain a free-threaded CPython" in capsys.readouterr().out


def test_setup_prepares_the_free_threaded_lane_and_prints_the_default(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        setup, "_choose_interpreter",
        lambda requested, install, no_pyenv: (
            Path("/chosen/python"), "3.14.2", "pyenv 3.14.2"),
    )
    monkeypatch.setattr(
        setup, "create_venv", lambda *args, **kwargs: Path("/venv/python"))
    monkeypatch.setattr(setup, "upgrade_pip", lambda python: None)
    monkeypatch.setattr(setup, "install_requirements", lambda python, path: None)
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "9.9", "numpy": "1.0"})
    monkeypatch.setattr(setup, "ensure_uv", lambda install=True: Path("/uv"))
    monkeypatch.setattr(setup, "find_free_threaded_interpreter",
                        lambda uv, install=True: Path("/free-threaded/python"))
    prepared = []

    def fake_prepare(*args):
        prepared.append(args)
        return {"torch": "9.9", "numpy": "1.0"}, Path("/nogil/python")

    monkeypatch.setattr(setup, "prepare_nogil_lane", fake_prepare)
    args = setup.build_parser().parse_args(["--device", "cpu"])
    assert setup.run(args) == 0
    assert prepared and prepared[0][2] == Path("/free-threaded/python")
    output = capsys.readouterr().out
    assert "free-threaded lane by default" in output


def test_setup_no_nogil_skips_uv_and_the_lane(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        setup, "_choose_interpreter",
        lambda requested, install, no_pyenv: (
            Path("/chosen/python"), "3.14.2", "pyenv 3.14.2"),
    )
    monkeypatch.setattr(
        setup, "create_venv", lambda *args, **kwargs: Path("/venv/python"))
    monkeypatch.setattr(setup, "upgrade_pip", lambda python: None)
    monkeypatch.setattr(setup, "install_requirements", lambda python, path: None)
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "9.9", "numpy": "1.0"})

    def unexpected(*args, **kwargs):
        raise AssertionError("the free-threaded lane must be skipped")

    monkeypatch.setattr(setup, "ensure_uv", unexpected)
    monkeypatch.setattr(setup, "prepare_nogil_lane", unexpected)
    args = setup.build_parser().parse_args(["--device", "cpu", "--no-nogil"])
    assert setup.run(args) == 0


def test_setup_reuses_a_working_lane_without_uv_or_path(
        tmp_path, monkeypatch):
    lane = tmp_path / ".venv-nogil"
    lane_python = setup.venv_python(lane, windows=False)
    lane_python.parent.mkdir(parents=True)
    lane_python.write_text("", encoding="utf-8")
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        setup, "_choose_interpreter",
        lambda requested, install, no_pyenv: (
            Path("/chosen/python"), "3.14.2", "pyenv 3.14.2"),
    )
    monkeypatch.setattr(
        setup, "create_venv", lambda *args, **kwargs: Path("/venv/python"))
    monkeypatch.setattr(setup, "upgrade_pip", lambda python: None)
    monkeypatch.setattr(setup, "install_requirements", lambda python, path: None)
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "9.9", "numpy": "1.0"})
    monkeypatch.setattr(setup, "ensure_uv",
                        lambda install=True: (_ for _ in ()).throw(
                            AssertionError("uv must not be needed for a working lane")))
    monkeypatch.setattr(setup, "_usable_free_threaded",
                        lambda python: python == lane_python)

    def unexpected(*args, **kwargs):
        raise AssertionError("the existing lane should be used directly")

    monkeypatch.setattr(setup, "find_free_threaded_interpreter", unexpected)
    prepared = []

    def fake_prepare(*args):
        prepared.append(args)
        return {"torch": "9.9", "numpy": "1.0"}, lane_python

    monkeypatch.setattr(setup, "prepare_nogil_lane", fake_prepare)
    args = setup.build_parser().parse_args(["--device", "cpu", "--no-uv"])
    assert setup.run(args) == 0
    assert prepared and prepared[0][2] == lane_python


def test_a_failed_free_threaded_download_does_not_fail_the_gil_setup(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        setup, "_choose_interpreter",
        lambda requested, install, no_pyenv: (
            Path("/chosen/python"), "3.14.2", "pyenv 3.14.2"),
    )
    monkeypatch.setattr(
        setup, "create_venv", lambda *args, **kwargs: Path("/venv/python"))
    monkeypatch.setattr(setup, "upgrade_pip", lambda python: None)
    monkeypatch.setattr(setup, "install_requirements", lambda python, path: None)
    monkeypatch.setattr(setup, "verify_environment",
                        lambda python: {"torch": "9.9", "numpy": "1.0"})
    monkeypatch.setattr(setup, "ensure_uv", lambda install=True: Path("/uv"))

    def timeout(*args, **kwargs):
        raise setup.SetupError("uv download timed out")

    monkeypatch.setattr(setup, "find_free_threaded_interpreter", timeout)
    args = setup.build_parser().parse_args(["--device", "cpu"])
    assert setup.run(args) == 0
    output = capsys.readouterr().out
    assert "uv download timed out" in output
    assert "Free-threaded lane: not ready" in output
