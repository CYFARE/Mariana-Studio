"""HTTP API handlers, one module per resource.

Each module owns a ``router``; this package merges them into the single router
the server dispatches on.  Handlers are ``handler(app, request)`` and return a
dict (200 JSON), a ``Response`` or an ``EventStream``.
"""

from __future__ import annotations

from ..http import Router
from . import acp, auth, agents, chat, corpus, dependencies, deploy, finetune, ide, jobs, mcp, models, openai_api, skills, system, team, terminal, training, updates, workbench

router = Router()
for module in (auth, mcp, acp, system, terminal, team, workbench, corpus, training, jobs, models, skills, chat, finetune, agents, ide, deploy, dependencies, updates, openai_api):
    router.include(module.router)

__all__ = ["router"]
