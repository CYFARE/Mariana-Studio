"""Live hardware sampling for the Studio dashboard.

One short-lived cache feeds every consumer: the dashboard's event stream and the
``/api/system`` overview share the same probe, so any number of open pages cost
at most one memory/GPU/disk reading per interval.  Streams stop as soon as the
client disconnects or Studio closes.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import torch

from ..device import lane_label, pick_device
from ..runtime import free_threaded

DEFAULT_INTERVAL = 1.0
CACHE_SECONDS = 0.5
# A GPU can appear after the first probe (a training job loads CUDA libraries)
# and a lane can be swapped between launches.  Re-resolve the device rather
# than caching a CPU fallback for the life of the Studio process.
DEVICE_RECHECK_SECONDS = 30.0


def _memory_usage() -> dict:
    """Total and available host memory in bytes (``None`` where unsupported)."""
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        return {
            "total": os.sysconf("SC_PHYS_PAGES") * page,
            "available": os.sysconf("SC_AVPHYS_PAGES") * page,
        }
    except (ValueError, OSError, AttributeError):
        return {"total": None, "available": None}


def _gpu_name(device: torch.device) -> str:
    try:
        if device.type == "cuda":
            return torch.cuda.get_device_properties(device).name
        if device.type == "xpu" and hasattr(torch, "xpu"):
            return torch.xpu.get_device_properties(device).name
    except Exception:  # noqa: BLE001 - a missing device must not break the dashboard
        pass
    return str(device)


def _gpu_usage(device: torch.device, name: str) -> dict | None:
    """Driver-level used/free memory for the selected accelerator, if it has one."""
    try:
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
        elif device.type == "xpu" and hasattr(torch, "xpu"):
            free, total = torch.xpu.mem_get_info(device)
        else:
            return None
        return {"name": name, "total": int(total), "used": int(total - free), "free": int(free)}
    except Exception:  # noqa: BLE001 - a busy or lost device must not break the dashboard
        return None


def _gpu_reason(device: torch.device) -> str:
    """Why no GPU reading is available, with the lane and install command."""
    if device.type == "mps":
        return ("Apple MPS is selected; PyTorch does not expose per-process memory "
                "usage for MPS, so the GPU meter stays unavailable.")
    if device.type in {"cuda", "xpu"}:
        return (f"The {device.type.upper()} device is selected, but its memory usage "
                f"could not be read; the dashboard retries periodically.")
    if device.type != "cpu":
        return f"The selected {device.type} device does not expose memory usage."
    if free_threaded():
        hint = ("`python scripts/venv_matrix.py create --install --profile auto "
                "--reinstall`")
    else:
        hint = "`python mariana.py setup --device auto`"
    return (f"No accelerator in the {lane_label()} lane: PyTorch {torch.__version__} "
            f"reports no CUDA, XPU or MPS device. Install a GPU-enabled build with "
            f"{hint}; training falls back to the CPU until then.")


def _disk_usage(root: Path) -> dict:
    try:
        usage = shutil.disk_usage(root)
        return {"total": usage.total, "free": usage.free}
    except OSError:
        return {"total": None, "free": None}


class SystemMonitor:
    """Samples hardware usage at most once per interval and shares the result."""

    def __init__(self, root: Path, started: float | None = None,
                 interval: float = DEFAULT_INTERVAL):
        self.root = Path(root).resolve()
        self.started = started if started is not None else time.time()
        self.interval = max(0.05, float(interval))
        self._lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self._closed = threading.Event()
        self._snapshot: dict | None = None
        self._sampled_at = 0.0
        self._device: torch.device | None = None
        self._device_name = ""
        self._device_at = 0.0

    def snapshot(self, max_age: float | None = None,
                 refresh_device: bool = False) -> dict:
        """The newest hardware snapshot, probing only when the cache is stale."""
        age = CACHE_SECONDS if max_age is None else max(0.0, float(max_age))
        with self._lock:
            if (not refresh_device and self._snapshot is not None
                    and time.monotonic() - self._sampled_at < age):
                return self._snapshot
        with self._probe_lock:
            with self._lock:
                if (not refresh_device and self._snapshot is not None
                        and time.monotonic() - self._sampled_at < age):
                    return self._snapshot
            value = (self._probe(refresh_device=True) if refresh_device
                     else self._probe())
            with self._lock:
                self._snapshot = value
                self._sampled_at = time.monotonic()
            return value

    def events(self) -> Iterator[dict]:
        """Yield one ``stats`` event per interval until the client leaves or Studio closes."""
        while not self._closed.is_set():
            yield {"type": "stats", **self.snapshot(max_age=self.interval * 0.9)}
            self._closed.wait(self.interval)

    def close(self) -> None:
        """Wake every open stream so it ends."""
        self._closed.set()

    # -- internals -------------------------------------------------------
    def _device_state(self, refresh: bool = False) -> torch.device:
        """Resolve the accelerator again when it may have changed."""
        now = time.monotonic()
        if (refresh or self._device is None
                or now - self._device_at >= DEVICE_RECHECK_SECONDS):
            self._device = pick_device("auto")
            self._device_name = _gpu_name(self._device)
            self._device_at = now
        return self._device

    def _probe(self, refresh_device: bool = False) -> dict:
        now = time.time()
        device = self._device_state(refresh_device)
        usage = _gpu_usage(device, self._device_name)
        return {
            "sampled_at": now,
            "uptime": max(0.0, now - self.started),
            "memory": _memory_usage(),
            "gpu": usage,
            "device": {
                "type": device.type,
                "name": self._device_name,
                "lane": lane_label(),
                "free_threaded": free_threaded(),
                "gpu_available": device.type != "cpu",
                "gpu_reason": "" if usage is not None else _gpu_reason(device),
            },
            "disk": _disk_usage(self.root),
        }
