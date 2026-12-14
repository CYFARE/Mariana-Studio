"""Dependency detection and the background pip installer."""

from __future__ import annotations

import importlib.util
import sys
import threading

import pytest

from mariana.studio import dependencies as dependencies_module
from mariana.studio.dependencies import DependencyManager
from mariana.studio.errors import BadRequestError, UnavailableError
from mariana.studio.jobs import JobRegistry
from tests.helpers import ROOT, wait_for


@pytest.fixture()
def registry():
    instance = JobRegistry()
    yield instance
    instance.close()


def manager(registry, settings=None, browser_ready=False):
    return DependencyManager(
        ROOT, registry, settings or (lambda: {"auto_install_dependencies": False}),
        requirements_root=ROOT, browser_ready=lambda: browser_ready,
    )


def settled(registry, job_id):
    return wait_for(lambda: (lambda job: job if not job["active"] else None)(registry.get(job_id)))


def test_status_lists_groups_and_missing_packages(registry, monkeypatch):
    instance = manager(registry)
    monkeypatch.setattr(
        instance, "_installed",
        lambda name: "1.0" if name in {"torch", "numpy"} else None,
    )
    status = instance.status()
    assert [group["id"] for group in status["groups"]] == [
        "core", "finetune", "export", "data", "browser"]
    assert status["missing"] == ["finetune", "export", "data", "browser"]
    assert status["missing_packages"] == [
        "transformers", "safetensors", "bitsandbytes", "accelerate",
        "gguf", "onnx", "onnxruntime", "datasets", "huggingface-hub", "pyarrow",
        "playwright",
    ]
    browser = next(group for group in status["groups"] if group["id"] == "browser")
    assert browser["runtime_missing"] is True and browser["runtime"]["ready"] is False
    assert status["installed"] is False and status["auto_install"] is False
    assert status["pip"] is True and status["busy"] is False and status["job"] is None
    assert status["python"] == sys.executable


def test_platform_markers_are_evaluated_conservatively(tmp_path, monkeypatch):
    from mariana.studio import dependencies

    path = tmp_path / "requirements.txt"
    path.write_text(
        'linux-only; platform_system == "Linux"\n'
        'mac-only; platform_system == "Darwin"\n'
        'always>=1\n'
        'unknown; python_version < "3.12"\n',
        encoding="utf-8")
    monkeypatch.setattr(dependencies.platform, "system", lambda: "Linux")
    assert [item["name"] for item in dependencies._packages(path)[0]] == [
        "linux-only", "always", "unknown"]
    monkeypatch.setattr(dependencies.platform, "system", lambda: "Darwin")
    assert [item["name"] for item in dependencies._packages(path)[0]] == [
        "mac-only", "always", "unknown"]


def test_auto_install_preference_and_environment_override(registry, monkeypatch):
    instance = manager(registry, settings=lambda: {"auto_install_dependencies": True})
    assert instance.status()["auto_install"] is True
    monkeypatch.setenv("MARIANA_STUDIO_AUTO_INSTALL", "0")
    assert instance.status()["auto_install"] is False
    monkeypatch.setenv("MARIANA_STUDIO_AUTO_INSTALL", "yes")
    assert instance.status()["auto_install"] is True


def test_install_runs_one_pip_command_per_group(registry, monkeypatch):
    instance = manager(registry)
    calls = []

    def fake_run(job, command, **kwargs):
        calls.append((command, kwargs))
        return 0

    monkeypatch.setattr(registry, "run_process", fake_run)
    started = instance.install(["finetune", "export"])
    assert started["started"] is True and started["job"]["meta"]["groups"] == ["finetune", "export"]
    job = settled(registry, started["job"]["id"])
    assert job["status"] == "completed" and job["progress"]["percent"] == 100.0
    assert len(calls) == 2
    assert calls[0][0][-1].endswith("requirements-finetune.txt")
    assert calls[1][0][-1].endswith("requirements-export.txt")
    assert instance.status()["job"]["id"] == job["id"]


def test_failed_install_reports_the_pip_error(registry, monkeypatch):
    instance = manager(registry)

    def fake_run(job, command, **kwargs):
        job.log("ERROR: Could not find a version that satisfies the requirement transformers")
        return 1

    monkeypatch.setattr(registry, "run_process", fake_run)
    started = instance.install(["finetune"])
    job = settled(registry, started["job"]["id"])
    assert job["status"] == "failed"
    assert "pip could not install Fine-tuning" in job["error"]
    assert "Could not find a version" in job["error"]


def test_externally_managed_pip_error_points_at_the_project_venv(registry, monkeypatch):
    instance = manager(registry)

    def fake_run(job, command, **kwargs):
        job.log("error: externally-managed-environment")
        return 1

    monkeypatch.setattr(registry, "run_process", fake_run)
    started = instance.install(["finetune"])
    job = settled(registry, started["job"]["id"])
    assert job["status"] == "failed"
    assert "externally managed" in job["error"]
    assert ".venv" in job["error"]
    assert "mariana.py setup" in job["error"]


def test_unknown_groups_are_rejected(registry):
    instance = manager(registry)
    with pytest.raises(BadRequestError, match="Unknown requirement group"):
        instance.install(["manufacturing"])
    with pytest.raises(BadRequestError, match="must be a list"):
        instance.install("finetune")


def test_an_explicit_empty_selection_is_rejected(registry):
    instance = manager(registry)
    with pytest.raises(BadRequestError, match="at least one"):
        instance.install([])


def test_a_broken_distribution_does_not_hide_the_rest_of_the_status(registry, monkeypatch):
    instance = manager(registry)
    real_version = dependencies_module.importlib.metadata.version

    def broken(name):
        if name == "transformers":
            raise RuntimeError("corrupt metadata")
        return real_version(name)

    monkeypatch.setattr(dependencies_module.importlib.metadata, "version", broken)
    status = instance.status()
    finetune = next(group for group in status["groups"] if group["id"] == "finetune")
    assert "transformers" in finetune["missing"]
    assert "transformers" in status["missing_packages"]


def test_a_broken_pip_probe_is_reported_instead_of_crashing(registry, monkeypatch):
    instance = manager(registry)
    real_find = importlib.util.find_spec

    def broken(name, *args, **kwargs):
        if name == "pip":
            raise ValueError("broken pip spec")
        return real_find(name, *args, **kwargs)

    monkeypatch.setattr(dependencies_module.importlib.util, "find_spec", broken)
    assert instance.status()["pip"] is False
    with pytest.raises(UnavailableError, match="pip is not available"):
        instance.install(["finetune"])


def test_a_second_install_returns_the_active_job(registry, monkeypatch):
    instance = manager(registry)
    gate = threading.Event()

    def fake_run(job, command, **kwargs):
        gate.wait(5)
        return 0

    monkeypatch.setattr(registry, "run_process", fake_run)
    first = instance.install(["finetune"])
    second = instance.install(["export"])
    assert second["started"] is False
    assert second["job"]["id"] == first["job"]["id"]
    gate.set()
    assert settled(registry, first["job"]["id"])["status"] == "completed"


def test_the_browser_group_installs_playwright_then_chromium(registry, monkeypatch):
    instance = manager(registry, browser_ready=False)
    calls = []

    def fake_run(job, command, **kwargs):
        calls.append(command)
        return 0

    monkeypatch.setattr(registry, "run_process", fake_run)
    started = instance.install(["browser"])
    job = settled(registry, started["job"]["id"])
    assert job["status"] == "completed"
    assert len(calls) == 2
    assert calls[0][-1].endswith("requirements-browser.txt")
    assert calls[1][1:] == ["-m", "playwright", "install", "chromium"]
    assert any("Chromium is ready" in line for line in job["logs"])


def test_a_ready_browser_runtime_skips_the_chromium_download(registry, monkeypatch):
    instance = manager(registry, browser_ready=True)
    calls = []

    def fake_run(job, command, **kwargs):
        calls.append(command)
        return 0

    monkeypatch.setattr(registry, "run_process", fake_run)
    started = instance.install(["browser"])
    job = settled(registry, started["job"]["id"])
    assert job["status"] == "completed"
    assert len(calls) == 1
    assert calls[0][-1].endswith("requirements-browser.txt")
    assert any("skipping the browser download" in line for line in job["logs"])


def test_an_installed_playwright_package_without_a_browser_is_missing(registry, monkeypatch):
    instance = manager(registry, browser_ready=False)
    monkeypatch.setattr(instance, "_installed", lambda name: "1.0")
    status = instance.status()
    browser = next(group for group in status["groups"] if group["id"] == "browser")
    assert browser["missing"] == []
    assert browser["runtime_missing"] is True
    assert status["missing"] == ["browser"]
    assert "playwright" not in status["missing_packages"]
    assert status["installed"] is False


def test_missing_requirement_file_is_reported(registry, tmp_path):
    instance = DependencyManager(
        ROOT, registry, lambda: {"auto_install_dependencies": False},
        requirements_root=tmp_path,
    )
    status = instance.status()
    assert all(group["error"].endswith("is missing from the Mariana repository") for group in status["groups"])
    assert status["errors"] == ["core", "finetune", "export", "data", "browser"]
    assert status["missing"] == [] and status["installed"] is False
    with pytest.raises(BadRequestError, match="is missing"):
        instance.install(["finetune"])
    with pytest.raises(BadRequestError, match="requirement files are missing"):
        instance.install()
