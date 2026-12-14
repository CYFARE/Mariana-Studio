"""The optional free-threaded (nogil) interpreter lane."""

from __future__ import annotations

import json
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from mariana import runtime
from tests.helpers import ROOT


def test_the_current_interpreter_reports_consistent_capabilities():
    info = runtime.interpreter_info(sys.executable)
    assert info is not None
    assert info["version"] == "%d.%d.%d" % sys.version_info[:3]
    assert info["free_threaded"] == bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    assert runtime.free_threaded() == info["free_threaded"]
    assert runtime.gil_enabled() == info["gil_enabled"]


def test_a_missing_or_broken_interpreter_is_ignored(tmp_path):
    assert runtime.interpreter_info(tmp_path / "missing-python") is None
    broken = tmp_path / "python"
    broken.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    broken.chmod(0o755)
    assert runtime.interpreter_info(broken) is None


def test_nogil_detection_rejects_the_gil_interpreter(tmp_path, monkeypatch):
    monkeypatch.setenv(runtime.NOGIL_PYTHON_ENV, sys.executable)
    monkeypatch.setenv(runtime.NOGIL_VENV_ENV, str(tmp_path / "missing-venv"))
    found = runtime.nogil_python(root=tmp_path)
    if runtime.free_threaded() and not runtime.gil_enabled():
        # The suite itself is running in the free-threaded lane; the explicit
        # override is then the expected answer.  In the GIL lane it must be rejected.
        assert found == Path(sys.executable)
    else:
        assert found is None


def test_a_real_free_threaded_venv_is_accepted_when_present(monkeypatch):
    monkeypatch.delenv(runtime.NOGIL_PYTHON_ENV, raising=False)
    python = runtime.nogil_python()
    if python is None:
        pytest.skip("No .venv-nogil free-threaded interpreter is installed")
    info = runtime.interpreter_info(python)
    assert info is not None
    assert info["free_threaded"] is True and info["gil_enabled"] is False


def test_the_report_always_describes_all_three_slots(tmp_path, monkeypatch):
    for name in (runtime.NOGIL_PYTHON_ENV, runtime.NOGIL_VENV_ENV,
                 runtime.NOGIL_ENV, runtime.NOGIL_ACTIVE):
        monkeypatch.delenv(name, raising=False)
    data = runtime.report(tmp_path)
    assert data["root"] == str(tmp_path)
    assert data["current"]["version"] == "%d.%d.%d" % sys.version_info[:3]
    assert "project_venv" in data and "nogil_venv" in data
    assert data["nogil_available"] is False
    assert data["nogil_requested"] is False


def test_runtime_cli_outputs_machine_readable_json(capsys, monkeypatch):
    for name in (runtime.NOGIL_PYTHON_ENV, runtime.NOGIL_VENV_ENV,
                 runtime.NOGIL_ENV, runtime.NOGIL_ACTIVE):
        monkeypatch.delenv(name, raising=False)
    assert runtime.main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["current"]["version"] == "%d.%d.%d" % sys.version_info[:3]
    assert "nogil_available" in data


def test_torch_capabilities_reports_a_cpu_only_build(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")

    class Result:
        returncode = 0
        stdout = json.dumps({
            "torch": True, "version": "2.15.0+cpu",
            "cuda_available": False, "cuda_device_count": 0,
            "xpu_available": False, "mps_available": False,
        })

    monkeypatch.setattr(runtime.subprocess, "run", lambda *args, **kwargs: Result())
    capabilities = runtime.torch_capabilities(python)
    assert capabilities["torch"] is True
    assert capabilities["path"] == str(python)
    assert runtime.accelerator(capabilities) == ""
    assert "CPU only" in runtime.gpu_summary(capabilities)


def test_torch_capabilities_names_the_accelerator(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")

    class Result:
        returncode = 0
        stdout = json.dumps({
            "torch": True, "version": "2.15.0+cu132",
            "cuda_available": True, "cuda_device_count": 1,
            "cuda_device_names": ["Test GPU"],
            "xpu_available": False, "mps_available": False,
        })

    monkeypatch.setattr(runtime.subprocess, "run", lambda *args, **kwargs: Result())
    capabilities = runtime.torch_capabilities(python)
    assert runtime.accelerator(capabilities) == "cuda"
    assert "Test GPU" in runtime.gpu_summary(capabilities)


def test_torch_capabilities_reports_a_missing_torch(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")

    class Result:
        returncode = 0
        stdout = json.dumps({"torch": False, "error": "No module named 'torch'"})

    monkeypatch.setattr(runtime.subprocess, "run", lambda *args, **kwargs: Result())
    capabilities = runtime.torch_capabilities(python)
    assert capabilities["torch"] is False
    assert runtime.accelerator(capabilities) == ""
    assert "torch missing" in runtime.gpu_summary(capabilities)
    assert runtime.torch_capabilities(tmp_path / "missing") is None


def test_the_report_can_include_torch_capabilities(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "interpreter_info", lambda *args, **kwargs: {
        "version": "3.14.0", "path": "/python", "free_threaded": False,
        "gil_enabled": True,
    })
    monkeypatch.setattr(runtime, "torch_capabilities", lambda path, **kwargs: {
        "torch": True, "version": "2.15.0+cpu", "cuda_available": False,
    })
    data = runtime.report(tmp_path, probe_torch=True)
    assert data["current"]["torch"]["version"] == "2.15.0+cpu"


def test_a_lane_marked_unready_is_not_selected(tmp_path, monkeypatch):
    venv = tmp_path / runtime.NOGIL_VENV
    python = runtime.venv_python(venv)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    marker = venv / runtime.NOGIL_MARKER
    marker.write_text(json.dumps({"ready": False}), encoding="utf-8")
    monkeypatch.delenv(runtime.NOGIL_PYTHON_ENV, raising=False)
    monkeypatch.setenv(runtime.NOGIL_VENV_ENV, str(venv))
    monkeypatch.setattr(runtime, "interpreter_info", lambda *args, **kwargs: {
        "path": str(python), "free_threaded": True, "gil_enabled": False,
    })

    assert runtime.nogil_python() is None
    marker.write_text(json.dumps({"ready": True}), encoding="utf-8")
    assert runtime.nogil_python() == python


def test_runtime_flags_are_removed_from_any_position(monkeypatch):
    monkeypatch.delenv(runtime.NOGIL_ENV, raising=False)
    argv, requested = runtime.take_runtime_flags([
        "mariana.py", "studio", "--nogil", "--no-browser",
    ])
    assert argv == ["mariana.py", "studio", "--no-browser"]
    assert requested is True
    assert runtime.nogil_requested() is True

    argv, requested = runtime.take_runtime_flags(["mariana.py", "--gil", "train"])
    assert argv == ["mariana.py", "train"]
    assert requested is False
    assert runtime.nogil_requested() is False


def test_the_module_entry_point_reports_the_matrix():
    result = subprocess.run(
        [sys.executable, "-m", "mariana", "runtime", "--json"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["current"]["version"] == "%d.%d.%d" % sys.version_info[:3]
