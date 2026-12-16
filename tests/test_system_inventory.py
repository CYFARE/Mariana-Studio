"""Host inventory scanning, caching, queries and prompt summaries."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mariana import system_inventory


@pytest.fixture(autouse=True)
def _clear_inventory_cache():
    system_inventory.clear_cache()
    yield
    system_inventory.clear_cache()


def _fake_inventory(**overrides):
    value = {
        "version": system_inventory.INVENTORY_VERSION,
        "generated_at": "2026-01-01T00:00:00",
        "generated_epoch": 1.0,
        "ttl_seconds": system_inventory.DEFAULT_TTL_SECONDS,
        "system": {
            "os": {"system": "Linux", "release": "6.8", "name": "TestOS", "pretty": "TestOS 1"},
            "architecture": "x86_64",
            "cpu": {"model": "Test CPU", "logical_cores": 8, "physical_cores": 4},
            "memory": {"total_bytes": 16 * 1024 ** 3, "available_bytes": 8 * 1024 ** 3},
            "gpus": {"gpus": [{"name": "Test GPU", "vendor": "NVIDIA"}], "source": "test"},
            "python": {"version": "3.14.0", "executable": "/opt/python", "in_venv": True},
        },
        "display": {"session": "wayland", "x11": True, "wayland": True,
                    "xdg_session_type": "wayland", "display_set": True},
        "tools": {
            "tools": {
                "python3": ["/usr/bin/python3"],
                "git": ["/usr/bin/git", "/opt/git/bin/git"],
                "custom-helper": ["/opt/tools/custom-helper"],
            },
            "count": 3, "path_dirs": ["/usr/bin", "/opt/tools"], "extra_dirs": [],
            "truncated": False,
        },
        "flatpaks": {
            "available": True, "count": 1, "truncated": False, "note": "",
            "apps": [{"id": "org.example.App", "name": "Example", "version": "1.2",
                      "branch": "stable", "origin": "flathub", "installation": "system"}],
        },
    }
    value.update(overrides)
    return value


def test_scan_path_tools_returns_each_name_with_path_precedence(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for folder in (first, second):
        tool = folder / "demo-tool"
        tool.write_text("#!/bin/sh\n", encoding="utf-8")
        tool.chmod(0o755)
    ignored = first / "not-executable"
    ignored.write_text("data", encoding="utf-8")
    ignored.chmod(0o644)
    scanned = system_inventory.scan_path_tools(
        os.pathsep.join([str(first), str(second)]), include_flatpak_exports=False)
    assert scanned["tools"]["demo-tool"] == [
        str(first / "demo-tool"), str(second / "demo-tool")]
    assert "not-executable" not in scanned["tools"]
    assert scanned["count"] == 1 and scanned["path_dirs"] == [str(first), str(second)]


def test_scan_path_tools_includes_flatpak_exported_binaries(tmp_path, monkeypatch):
    exports = tmp_path / "exports"
    exports.mkdir()
    app = exports / "org.example.Tool"
    app.write_text("#!/bin/sh\n", encoding="utf-8")
    app.chmod(0o755)
    monkeypatch.setattr(system_inventory, "_flatpak_export_dirs", lambda: [str(exports)])
    scanned = system_inventory.scan_path_tools("", include_flatpak_exports=True)
    assert scanned["tools"]["org.example.Tool"] == [str(app)]
    assert scanned["extra_dirs"] == [str(exports)]


def test_scan_flatpaks_reports_unavailable_and_parses_columns(monkeypatch):
    monkeypatch.setattr(system_inventory.shutil, "which", lambda name: None)
    missing = system_inventory.scan_flatpaks()
    assert missing["available"] is False and missing["apps"] == []
    assert "not installed" in missing["note"]

    monkeypatch.setattr(system_inventory.shutil, "which", lambda name: "/usr/bin/flatpak")
    monkeypatch.setattr(
        system_inventory, "_run",
        lambda args, timeout=None: (
            "org.example.One\tOne\t1.0\tstable\tflathub\tsystem\n"
            "org.example.Two\tTwo\t\tbeta\tflathub\tuser\n"))
    found = system_inventory.scan_flatpaks()
    assert found["available"] is True and found["count"] == 2
    assert found["apps"][0] == {
        "id": "org.example.One", "name": "One", "version": "1.0",
        "branch": "stable", "origin": "flathub", "installation": "system",
    }
    assert found["apps"][1]["version"] == "" and found["apps"][1]["installation"] == "user"


def test_load_inventory_persists_and_refreshes(tmp_path, monkeypatch):
    calls = []

    def fake_host_scan(include_flatpaks=True, refresh=False, ttl=None):
        calls.append(refresh)
        return {"system": {"os": {"system": "TestOS"}}, "display": {},
                "tools": {"tools": {}, "count": 0, "path_dirs": [], "extra_dirs": [],
                          "truncated": False},
                "flatpaks": {"available": False, "apps": [], "count": 0, "note": ""}}

    monkeypatch.setattr(system_inventory, "_host_scan", fake_host_scan)
    first = system_inventory.load_inventory(tmp_path)
    assert calls == [False]
    assert first["version"] == system_inventory.INVENTORY_VERSION
    assert first["generated_epoch"] > 0
    path = system_inventory.inventory_path(tmp_path)
    assert path.is_file() and path.parent.name == "agent-workspace"
    second = system_inventory.load_inventory(tmp_path)
    assert calls == [False] and second["generated_at"] == first["generated_at"]
    third = system_inventory.load_inventory(tmp_path, refresh=True)
    assert calls == [False, True] and third["generated_epoch"] >= first["generated_epoch"]


def test_query_inventory_filters_tools_and_rejects_unknown_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(system_inventory, "load_inventory",
                        lambda root, refresh=False: _fake_inventory())
    tools = system_inventory.query_inventory(tmp_path, "tools", query="git", limit=5)
    assert [item["name"] for item in tools["tools"]["matches"]] == ["git"]
    assert tools["tools"]["matches"][0]["paths"][0] == "/usr/bin/git"
    exact = system_inventory.query_inventory(tmp_path, "tools", query="python3")
    assert [item["name"] for item in exact["tools"]["matches"]] == ["python3"]
    flatpaks = system_inventory.query_inventory(tmp_path, "flatpaks", query="example")
    assert [item["id"] for item in flatpaks["flatpaks"]["apps"]] == ["org.example.App"]
    overview = system_inventory.query_inventory(tmp_path, "overview")
    assert overview["display"]["session"] == "wayland"
    assert "python3" in overview["notable_tools"]
    system = system_inventory.query_inventory(tmp_path, "system")
    assert system["system"]["cpu"]["logical_cores"] == 8
    with pytest.raises(ValueError, match="section must be one of"):
        system_inventory.query_inventory(tmp_path, "secrets")


def test_prompt_summary_mentions_system_tools_and_flatpaks(tmp_path, monkeypatch):
    monkeypatch.setattr(system_inventory, "load_inventory",
                        lambda root, refresh=False: _fake_inventory())
    text = system_inventory.prompt_summary(tmp_path)
    assert "TestOS" in text and "8 logical CPU cores" in text
    assert "Test GPU" in text and "wayland" in text
    assert "python3" in text and "git" in text
    assert "Example [org.example.App]" in text
    assert "system.inspect" in text
    assert len(text) <= 900


def test_real_host_scan_is_bounded_and_secret_free(tmp_path):
    inventory = system_inventory.load_inventory(tmp_path, refresh=True, ttl=0)
    assert set(inventory["system"]) >= {"os", "cpu", "memory", "gpus", "python"}
    assert isinstance(inventory["tools"]["tools"], dict)
    assert isinstance(inventory["flatpaks"]["apps"], list)
    assert Path(system_inventory.inventory_path(tmp_path)).is_file()
    text = system_inventory.prompt_summary(tmp_path)
    assert isinstance(text, str) and len(text) <= 900
