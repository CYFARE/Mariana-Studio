"""Standalone GIL/nogil venv matrix helpers; no venv is created or installed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import venv_matrix


def test_every_requirement_profile_and_extra_exists():
    assert (venv_matrix.ROOT / "requirements.txt").is_file()
    for profile in venv_matrix.PROFILES:
        name = "requirements.txt" if profile == "auto" else f"requirements-{profile}.txt"
        assert (venv_matrix.ROOT / name).is_file(), name
    for extra in venv_matrix.EXTRAS:
        assert (venv_matrix.ROOT / f"requirements-{extra}.txt").is_file(), extra


def test_requirements_resolution_maps_auto_and_extras():
    files = [Path(item).name for item in venv_matrix._requirements("auto", ["data"])]
    assert files == ["requirements.txt", "requirements-data.txt"]
    files = [Path(item).name for item in venv_matrix._requirements("cpu", [])]
    assert files == ["requirements-cpu.txt"]
    with pytest.raises(SystemExit, match="Missing requirement"):
        venv_matrix._requirements("missing", [])


def test_the_create_profile_defaults_to_auto_and_can_reinstall():
    parser = venv_matrix.build_parser()
    args = parser.parse_args(["create"])
    assert args.profile == "auto" and args.reinstall is False


def test_accelerator_detection_reads_the_probe():
    assert venv_matrix._accelerator(None) == ""
    assert venv_matrix._accelerator({"torch": False}) == ""
    assert venv_matrix._accelerator({"torch": True, "cuda_available": True}) == "cuda"
    assert venv_matrix._accelerator({"torch": True, "xpu_available": True}) == "xpu"
    assert venv_matrix._accelerator({"torch": True, "mps_available": True}) == "mps"
    assert venv_matrix._accelerator({"torch": True}) == ""


def test_installing_over_a_cpu_only_lane_forces_a_reinstall(tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    python = venv_matrix._python(venv)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []
    torch_results = iter([
        {"torch": True, "version": "2.15.0+cpu", "cuda_available": False},
        {"torch": True, "version": "2.15.0+cu132", "cuda_available": True},
    ])

    monkeypatch.setattr(venv_matrix, "_interpreter_info", lambda path: {
        "path": str(path), "version": "3.14.0", "free_threaded": True,
        "gil_enabled": False,
    })
    monkeypatch.setattr(venv_matrix, "_torch_info", lambda path: next(torch_results))
    monkeypatch.setattr(venv_matrix, "_install",
                        lambda python, profile, extras, dev, reinstall=False:
                        calls.append((profile, reinstall)))
    monkeypatch.setattr(venv_matrix, "_write_marker", lambda *args, **kwargs: None)
    monkeypatch.setattr(venv_matrix, "_ensure_pip", lambda python, uv: True)

    args = venv_matrix.build_parser().parse_args([
        "create", "--venv", str(venv), "--install", "--no-dev",
    ])
    assert venv_matrix.command_create(args) == 0
    assert calls == [("auto", True)]


def test_create_refuses_to_reuse_the_gil_environment(tmp_path, monkeypatch):
    gil = tmp_path / "gil"
    gil.mkdir()
    (gil / "pyvenv.cfg").write_text("version = 3.14\n", encoding="utf-8")
    monkeypatch.setattr(venv_matrix, "GIL_VENV", gil)
    monkeypatch.setattr(venv_matrix, "_ensure_uv",
                        lambda install=True: (_ for _ in ()).throw(
                            AssertionError("must refuse before touching uv")))
    for target in (gil, gil / "nested"):
        args = venv_matrix.build_parser().parse_args([
            "create", "--venv", str(target), "--recreate"])
        with pytest.raises(SystemExit, match="GIL environment"):
            venv_matrix.command_create(args)
    assert (gil / "pyvenv.cfg").is_file()


def test_the_configured_nogil_python_wins(tmp_path, monkeypatch):
    fake = tmp_path / "python3.14t"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("MARIANA_NOGIL_PYTHON", str(fake))
    assert venv_matrix.find_nogil_interpreter() == fake


def test_an_unset_nogil_python_does_not_create_anything(tmp_path, monkeypatch):
    monkeypatch.delenv("MARIANA_NOGIL_PYTHON", raising=False)
    monkeypatch.setattr(venv_matrix.shutil, "which", lambda name: None)
    monkeypatch.setattr(venv_matrix, "_uv", lambda: None)
    assert venv_matrix.find_nogil_interpreter(install=False) is None


def test_finding_a_lane_can_install_uv_automatically(tmp_path, monkeypatch):
    fake = tmp_path / "python3.14t"
    fake.write_text("", encoding="utf-8")
    monkeypatch.delenv("MARIANA_NOGIL_PYTHON", raising=False)
    monkeypatch.setattr(venv_matrix.shutil, "which", lambda name: None)
    monkeypatch.setattr(venv_matrix, "_ensure_uv", lambda install=True: "/uv")
    monkeypatch.setattr(
        venv_matrix, "_uv_find",
        lambda request, uv=None: fake if request == "3.14t" else None,
    )
    assert venv_matrix.find_nogil_interpreter(install=True) == fake


def test_create_without_install_does_not_mark_the_lane_ready(
        tmp_path, monkeypatch, capsys):
    venv = tmp_path / ".venv-nogil"
    python = venv_matrix._python(venv)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    markers = []

    monkeypatch.setattr(venv_matrix, "_ensure_uv", lambda install=True: "/uv")
    monkeypatch.setattr(venv_matrix, "_ensure_pip", lambda python, uv: True)
    monkeypatch.setattr(venv_matrix, "_interpreter_info", lambda path: {
        "path": str(path), "version": "3.14.0", "free_threaded": True,
        "gil_enabled": False,
    })
    monkeypatch.setattr(venv_matrix, "_write_marker",
                        lambda *args, **kwargs: markers.append(kwargs.get("ready")))

    args = venv_matrix.build_parser().parse_args([
        "create", "--venv", str(venv),
    ])
    assert venv_matrix.command_create(args) == 0
    assert markers == [False]
    output = capsys.readouterr().out
    assert "pass `--install`" in output
    assert "lane ready." not in output


def test_create_without_install_keeps_a_verified_marker(tmp_path, monkeypatch, capsys):
    venv = tmp_path / ".venv-nogil"
    python = venv_matrix._python(venv)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    marker = venv / venv_matrix.MARKER
    marker.write_text(json.dumps({"ready": True, "profile": "cuda"}), encoding="utf-8")

    monkeypatch.setattr(venv_matrix, "_ensure_uv", lambda install=True: "/uv")
    monkeypatch.setattr(venv_matrix, "_ensure_pip", lambda python, uv: True)
    monkeypatch.setattr(venv_matrix, "_interpreter_info", lambda path: {
        "path": str(path), "version": "3.14.0", "free_threaded": True,
        "gil_enabled": False,
    })

    args = venv_matrix.build_parser().parse_args(["create", "--venv", str(venv)])
    assert venv_matrix.command_create(args) == 0
    preserved = json.loads(marker.read_text(encoding="utf-8"))
    assert preserved["ready"] is True and preserved["profile"] == "cuda"
    assert "Keeping the existing verified lane marker" in capsys.readouterr().out


def test_a_failed_install_leaves_the_lane_unready(tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    python = venv_matrix._python(venv)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    (venv / "pyvenv.cfg").write_text("version = 3.14.0\n", encoding="utf-8")
    marker = venv / venv_matrix.MARKER
    marker.write_text(json.dumps({"ready": True}), encoding="utf-8")

    monkeypatch.setattr(venv_matrix, "_ensure_uv", lambda install=True: "/uv")
    monkeypatch.setattr(venv_matrix, "_ensure_pip", lambda python, uv: True)
    monkeypatch.setattr(venv_matrix, "_interpreter_info", lambda path: {
        "path": str(path), "version": "3.14.0", "free_threaded": True,
        "gil_enabled": False,
    })
    monkeypatch.setattr(venv_matrix, "_torch_info", lambda path: {"torch": True})
    monkeypatch.setattr(
        venv_matrix, "_install",
        lambda *args, **kwargs: (_ for _ in ()).throw(SystemExit("install failed")))

    args = venv_matrix.build_parser().parse_args(
        ["create", "--venv", str(venv), "--install"])
    with pytest.raises(SystemExit):
        venv_matrix.command_create(args)
    assert json.loads(marker.read_text(encoding="utf-8"))["ready"] is False


def test_a_symlinked_lane_is_unlinked_without_deleting_its_target(tmp_path):
    target = tmp_path / "real-lane"
    target.mkdir()
    (target / "keep.txt").write_text("keep", encoding="utf-8")
    link = tmp_path / "lane"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this platform does not allow directory symlinks")

    venv_matrix._remove_existing_venv(link)
    assert not link.is_symlink() and not link.exists()
    assert (target / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_a_failed_uv_install_falls_back_to_the_venv_pip(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")
    commands = []
    results = iter([1, 0])

    class Result:
        def __init__(self, code):
            self.returncode = code

    def fake_run(command, **kwargs):
        commands.append(command)
        return Result(next(results))

    monkeypatch.setattr(venv_matrix, "_uv", lambda: "/uv")
    monkeypatch.setattr(venv_matrix, "_requirements",
                        lambda profile, extras: [str(tmp_path / "requirements.txt")])
    monkeypatch.setattr(venv_matrix, "_run", fake_run)
    venv_matrix._install(python, "cpu", [], dev=False)
    assert commands[0][0] == "/uv"
    assert commands[1][0] == str(python)
    assert commands[1][1:3] == ["-m", "pip"]


def test_creating_a_lane_seeds_pip_with_uv(tmp_path, monkeypatch):
    venv = tmp_path / ".venv-nogil"
    python = venv_matrix._python(venv)
    commands = []

    class Result:
        returncode = 0

    def fake_run(command, **kwargs):
        commands.append(command)
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("", encoding="utf-8")
        return Result()

    monkeypatch.setattr(venv_matrix, "find_nogil_interpreter",
                        lambda install=False: Path("/free-threaded/python"))
    monkeypatch.setattr(venv_matrix, "_ensure_uv", lambda install=True: "/uv")
    monkeypatch.setattr(venv_matrix, "_run", fake_run)
    monkeypatch.setattr(venv_matrix, "_ensure_pip", lambda python, uv: True)
    monkeypatch.setattr(venv_matrix, "_interpreter_info", lambda path: {
        "path": str(path), "version": "3.14.0", "free_threaded": True,
        "gil_enabled": False,
    })
    monkeypatch.setattr(venv_matrix, "_torch_info", lambda path: {"torch": False})
    monkeypatch.setattr(venv_matrix, "_install", lambda *args, **kwargs: None)
    monkeypatch.setattr(venv_matrix, "_write_marker", lambda *args, **kwargs: None)

    args = venv_matrix.build_parser().parse_args([
        "create", "--venv", str(venv), "--install", "--no-dev",
    ])
    assert venv_matrix.command_create(args) == 0
    created = [command for command in commands if "venv" in command][0]
    assert created[:3] == ["/uv", "venv", "--python"]
    assert "--seed" in created
