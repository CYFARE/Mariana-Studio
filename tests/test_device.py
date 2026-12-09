"""Device diagnostics: lane names and actionable GPU install hints."""

from __future__ import annotations

import torch

from mariana import device


def test_vram_snapshot_is_unknown_for_cpu():
    assert device.vram_snapshot(torch.device("cpu")) is None


def test_configure_training_is_a_noop_off_cuda():
    """CPU/XPU/MPS runs must not touch the CUDA math policy."""
    assert device.configure_training(torch.device("cpu")) is False
    assert device.configure_inference(torch.device("cpu")) is False


def test_lane_label_reports_the_free_threaded_state(monkeypatch):
    monkeypatch.setattr(device, "free_threaded", lambda: False)
    assert device.lane_label() == "GIL"

    monkeypatch.setattr(device, "free_threaded", lambda: True)
    monkeypatch.setattr(device, "gil_enabled", lambda: False)
    assert device.lane_label() == "nogil"

    monkeypatch.setattr(device, "gil_enabled", lambda: True)
    assert device.lane_label() == "free-threaded (GIL on)"


def test_install_hint_names_the_installer_for_the_lane(monkeypatch):
    monkeypatch.setattr(device, "free_threaded", lambda: False)
    hint = device.install_hint("cuda")
    assert "CUDA-enabled" in hint
    assert "mariana.py setup --device cuda" in hint

    monkeypatch.setattr(device, "free_threaded", lambda: True)
    hint = device.install_hint("xpu")
    assert "XPU-enabled" in hint
    assert "venv_matrix.py create --install --profile xpu --reinstall" in hint
    assert "GPU-enabled" in device.install_hint("auto")


def test_describe_names_the_lane_and_explains_a_cpu_device(monkeypatch):
    monkeypatch.setattr(device, "free_threaded", lambda: False)
    monkeypatch.setattr(device, "_available", lambda name: False)
    label = device.describe(torch.device("cpu"))
    assert "Lane: GIL" in label
    assert "GPU: unavailable" in label
    assert "mariana.py setup --device auto" in label


def test_describe_does_not_call_a_available_gpu_unavailable(monkeypatch):
    monkeypatch.setattr(device, "free_threaded", lambda: False)
    monkeypatch.setattr(device, "_available", lambda name: name == "cuda")
    label = device.describe(torch.device("cpu"))
    assert "GPU: cuda available but not selected" in label
    assert "GPU: unavailable" not in label


def test_available_accepts_valid_indexed_devices(monkeypatch):
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device.torch.cuda, "device_count", lambda: 2)
    assert device._available("cuda") is True
    assert device._available("cuda:0") is True
    assert device._available("cuda:1") is True
    assert device._available("cuda:2") is False
    assert device._available("not-a-device") is False
    assert device._available("cpu") is True


def test_pick_device_uses_a_valid_ordinal_and_falls_back_from_a_missing_one(monkeypatch):
    monkeypatch.setattr(device, "free_threaded", lambda: False)
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device.torch.cuda, "device_count", lambda: 1)
    assert device.pick_device("cuda:0") == torch.device("cuda:0")
    assert device.pick_device("cuda:1") == torch.device("cpu")
