"""System routes: application state, hardware overview, folder browsing, settings."""

from __future__ import annotations

import platform
from pathlib import Path

import torch

from ... import __version__
from ... import system_inventory
from ...device import describe, pick_device
from ..app import NAME
from ..errors import BadRequestError
from ..http import EventStream, Router
from ..settings import redact
from ..training import TECHNIQUES

router = Router()
HIDDEN_FOLDERS = {"venv", "node_modules", "__pycache__"}
MAX_LISTED = 400


@router.get("/api/state")
def read_state(app, request):
    """Static facts the page needs at start-up, plus the current training job."""
    return {
        "name": NAME, "version": __version__, "techniques": TECHNIQUES,
        "device": describe(pick_device("auto")), "root": str(app.root),
        "job": app.training.state(),
    }


@router.get("/api/health")
def read_health(app, request):
    """A cheap liveness/readiness probe for a monitor or reverse proxy."""
    stats = app.telemetry.snapshot()
    return {
        "status": "ok",
        "name": NAME,
        "version": __version__,
        "uptime": stats["uptime_seconds"],
        "requests": stats["requests"],
        "active_requests": stats["active_requests"],
        "active_streams": stats["streams"]["active"],
        "active_jobs": len(app.jobs.active()),
    }


@router.get("/api/metrics")
def read_metrics(app, request):
    """Bounded in-process request, latency, error and stream counters."""
    return app.telemetry.snapshot()


@router.get("/api/system")
def read_system(app, request):
    """Hardware, runtime and workspace overview for the dashboard."""
    refresh = request.flag("refresh")
    stats = app.monitor.snapshot(max_age=0 if refresh else None,
                                 refresh_device=refresh)
    hardware = stats.get("device") or {}
    # Use the monitor's resolved device so the badge and the meter cannot
    # disagree if CUDA was lost or regained between two probes.
    device = (torch.device(str(hardware["type"])) if hardware.get("type")
              else pick_device("auto"))
    models = app.gateway.catalog()
    return {
        "name": NAME, "version": __version__, "root": str(app.root),
        "uptime": stats["uptime"],
        "device": {"type": device.type, "label": describe(device), "gpu": stats["gpu"],
                   "threads": torch.get_num_threads(),
                   "lane": hardware.get("lane", ""),
                   "free_threaded": bool(hardware.get("free_threaded", False)),
                   "gpu_available": bool(hardware.get("gpu_available",
                                                      device.type != "cpu")),
                   "gpu_reason": hardware.get("gpu_reason", "")},
        "memory": stats["memory"],
        "disk": stats["disk"],
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "platform": platform.system()},
        "counts": {
            "models": len(models),
            "chat_ready": sum(1 for entry in models if entry["available"] and entry["capabilities"].get("chat")),
            "tunable": sum(1 for entry in models if entry["capabilities"].get("finetune")),
            "agents": len(app.agents.list_agents()),
            "chats": len(app.chats.list()),
            "active_jobs": len(app.jobs.active()),
        },
        "runtimes": app.gateway.runtimes(),
    }


@router.get("/api/system/inventory")
def read_system_inventory(app, request):
    """Host inventory: OS, kernel, CPU, memory, GPUs, display, PATH tools and Flatpaks."""
    section = request.arg("section") or "overview"
    query = request.arg("query") or ""
    refresh = request.flag("refresh")
    raw_limit = request.arg("limit")
    try:
        limit = int(raw_limit) if raw_limit not in (None, "") else 100
    except (TypeError, ValueError):
        limit = 100
    try:
        return system_inventory.query_inventory(
            app.root, section=section, query=query, limit=limit, refresh=refresh)
    except ValueError as failure:
        raise BadRequestError(str(failure)) from failure


@router.get("/api/system/events")
def stream_system(app, request):
    """Server-sent events: live memory, GPU and disk usage for the dashboard."""
    return EventStream(app.monitor.events())


@router.get("/api/browse")
def browse(app, request):
    """List sub-folders (and optionally files) so the page can offer a picker."""
    path = Path(request.arg("path") or str(app.root)).expanduser().resolve()
    if path.is_file():
        path = path.parent
    if not path.is_dir():
        raise BadRequestError("Folder does not exist")
    try:
        children = sorted(path.iterdir(), key=lambda child: child.name.lower())
    except PermissionError:
        raise BadRequestError("This folder cannot be read; choose another one") from None
    directories, files = [], []
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                if child.name not in HIDDEN_FOLDERS:
                    directories.append({"name": child.name, "path": str(child)})
            elif request.flag("files") and child.is_file():
                files.append({"name": child.name, "path": str(child), "bytes": child.stat().st_size})
        except OSError:
            continue
    return {
        "path": str(path), "parent": str(path.parent), "home": str(Path.home()),
        "directories": directories[:MAX_LISTED], "files": files[:MAX_LISTED],
    }


@router.get("/api/settings")
def read_settings(app, request):
    """Current Studio settings; secrets are reported as presence flags only."""
    return {"settings": redact(app.settings.get())}


@router.put("/api/settings")
def update_settings(app, request):
    """Change settings; enabling sign-in seeds the default administrator."""
    body = request.json
    settings = app.settings.update(body)
    # Enabling access control provisions admin/admin if the account list is
    # empty, so Studio is never locked without a way back in.
    app.auth.ensure_default()
    app.gateway.invalidate()
    return {"settings": redact(settings)}


@router.post("/api/system/restart")
def restart_studio(app, request):
    """Restart the Studio process to load an installed update."""
    return app.updates.restart()


@router.get("/api/routes")
def list_routes(app, request):
    """Every HTTP route the server answers, for discovery."""
    from . import router as root_router

    return {"routes": root_router.describe()}
