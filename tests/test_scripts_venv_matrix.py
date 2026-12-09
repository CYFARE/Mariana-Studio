"""Standalone GIL/nogil venv matrix helpers; no venv is created or installed."""

from __future__ import annotations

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

    args = venv_matrix.build_parser().parse_args([
        "create", "--venv", str(venv), "--install", "--no-dev",
    ])
    assert venv_matrix.command_create(args) == 0
    assert calls == [("auto", True)]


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
