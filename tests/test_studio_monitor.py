"""Live hardware sampling: shared caching, snapshots and stream shutdown."""

from __future__ import annotations

import time

import torch

from mariana.studio import monitor as monitor_module
from mariana.studio.monitor import SystemMonitor


def test_snapshot_reports_memory_disk_and_uptime(tmp_path):
    monitor = SystemMonitor(tmp_path, started=time.time() - 5)
    try:
        stats = monitor.snapshot()
        assert stats["memory"].keys() == {"total", "available"}
        assert stats["disk"]["total"] > 0 and stats["disk"]["free"] > 0
        assert stats["uptime"] >= 4.9 and stats["sampled_at"] > 0
        assert stats["gpu"] is None or set(stats["gpu"]) == {"name", "total", "used", "free"}
    finally:
        monitor.close()


def test_snapshot_probes_once_for_every_consumer(tmp_path, monkeypatch):
    monitor = SystemMonitor(tmp_path, interval=60)
    calls = []

    def probe():
        calls.append(True)
        return {"sampled_at": 1.0, "uptime": 1.0, "memory": {}, "gpu": None, "disk": {}}

    monkeypatch.setattr(monitor, "_probe", probe)
    try:
        first = monitor.snapshot(max_age=60)
        second = monitor.snapshot(max_age=60)
        assert first is second and len(calls) == 1
        monitor.snapshot(max_age=0)
        assert len(calls) == 2
    finally:
        monitor.close()


def test_a_cpu_only_lane_reports_why_the_gpu_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor_module, "pick_device", lambda requested="auto": torch.device("cpu"))
    monkeypatch.setattr(monitor_module, "_gpu_usage", lambda device, name: None)
    monitor = SystemMonitor(tmp_path, interval=60)
    try:
        stats = monitor.snapshot()
        assert stats["gpu"] is None
        assert stats["device"]["type"] == "cpu"
        assert stats["device"]["gpu_available"] is False
        assert "No accelerator" in stats["device"]["gpu_reason"]
        assert stats["device"]["lane"]
    finally:
        monitor.close()


def test_an_accelerator_without_memory_usage_reports_why(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor_module, "pick_device", lambda requested="auto": torch.device("mps"))
    monkeypatch.setattr(monitor_module, "_gpu_usage", lambda device, name: None)
    monitor = SystemMonitor(tmp_path, interval=60)
    try:
        stats = monitor.snapshot()
        assert stats["gpu"] is None
        assert stats["device"]["type"] == "mps"
        assert stats["device"]["gpu_available"] is True
        assert "MPS" in stats["device"]["gpu_reason"]
    finally:
        monitor.close()


def test_the_device_is_probed_again_after_the_recheck_interval(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor_module, "DEVICE_RECHECK_SECONDS", 0.0)
    seen = []

    def pick(requested="auto"):
        device = torch.device("cpu" if not seen else "xpu")
        seen.append(device.type)
        return device

    monkeypatch.setattr(monitor_module, "pick_device", pick)
    monkeypatch.setattr(monitor_module, "_gpu_usage", lambda device, name: None)
    monitor = SystemMonitor(tmp_path, interval=60)
    try:
        assert monitor.snapshot(max_age=0)["device"]["type"] == "cpu"
        assert monitor.snapshot(max_age=0)["device"]["type"] == "xpu"
        assert seen == ["cpu", "xpu"]
    finally:
        monitor.close()


def test_refresh_device_bypasses_the_short_snapshot_cache(tmp_path, monkeypatch):
    calls = []

    def probe(refresh_device=False):
        calls.append(refresh_device)
        return {"sampled_at": 1.0, "uptime": 1.0, "memory": {}, "gpu": None,
                "device": {"type": "cpu"}, "disk": {}}

    monitor = SystemMonitor(tmp_path, interval=60)
    monkeypatch.setattr(monitor, "_probe", probe)
    try:
        monitor.snapshot(max_age=60)
        monitor.snapshot(max_age=60)
        monitor.snapshot(max_age=60, refresh_device=True)
        assert calls == [False, True]
    finally:
        monitor.close()


def test_streams_share_a_sample_and_stop_when_the_monitor_closes(tmp_path, monkeypatch):
    monitor = SystemMonitor(tmp_path, interval=60)
    calls = []

    def probe():
        calls.append(True)
        return {"sampled_at": 1.0, "uptime": 1.0, "memory": {}, "gpu": None, "disk": {}}

    monkeypatch.setattr(monitor, "_probe", probe)
    left, right = monitor.events(), monitor.events()
    try:
        assert next(left)["type"] == "stats"
        assert next(right)["type"] == "stats"
        assert len(calls) == 1
        monitor.close()
        assert next(left, None) is None and next(right, None) is None
    finally:
        monitor.close()
