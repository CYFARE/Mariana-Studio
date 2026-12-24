"""HTTP API handlers, one module per resource.

Each module owns a ``router``; this package merges them into the single router
the server dispatches on.  Handlers are ``handler(app, request)`` and return a
dict (200 JSON), a ``Response`` or an ``EventStream``.

``API_MODULE_ORDER`` is the single source of truth for the module list and
registration order.  Adding a new ``api/<resource>.py`` module means adding its
name here once; ``tests/test_architecture.py`` fails if a module is missing or
listed twice.
"""

from __future__ import annotations

import importlib

from ..http import Router

API_MODULE_ORDER = (
    "auth", "mcp", "acp", "system", "browser", "shells", "side_questions",
    "approvals", "notifications", "lessons", "custom_tools", "missions", "traffic",
    "telemetry", "terminal", "team", "workbench", "remote", "corpus", "training",
    "jobs", "models", "skills", "finetune", "agents", "documents", "ide", "deploy",
    "dependencies", "updates", "openai_api",
)


def include_modules() -> Router:
    """Import every module in ``API_MODULE_ORDER`` and merge its router."""
    merged = Router()
    for name in API_MODULE_ORDER:
        module = importlib.import_module(f".{name}", __name__)
        module_router = getattr(module, "router", None)
        if not isinstance(module_router, Router):
            raise RuntimeError(
                f"mariana.studio.api.{name} must define a Router named 'router'")
        merged.include(module_router)
    return merged


router = include_modules()

__all__ = ["API_MODULE_ORDER", "router"]
