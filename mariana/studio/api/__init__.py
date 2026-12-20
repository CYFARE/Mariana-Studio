"""HTTP API handlers, one module per resource.

Each module owns a ``router``; this package merges them into the single router
the server dispatches on.  Handlers are ``handler(app, request)`` and return a
dict (200 JSON), a ``Response`` or an ``EventStream``.
"""

from __future__ import annotations

from ..http import Router
from . import (
    acp, approvals, auth, agents, browser, chat, corpus, custom_tools, dependencies, deploy,
    documents, finetune, ide, jobs, lessons, mcp, missions, models, notifications, openai_api,
    remote, shells, side_questions, skills, system, team, telemetry, terminal, traffic,
    training, updates, workbench,
)

router = Router()
for module in (
    auth, mcp, acp, system, browser, shells, side_questions, approvals, notifications,
    lessons, custom_tools, missions, traffic, telemetry, terminal, team, workbench,
    remote, corpus, training, jobs,
    models, skills, chat, finetune, agents, documents, ide, deploy, dependencies, updates,
    openai_api,
):
    router.include(module.router)

__all__ = ["router"]
