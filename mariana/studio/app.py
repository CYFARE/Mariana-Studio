"""The Studio application: every service, constructed once and shared by handlers.

Services are registered through :meth:`Studio._service`, which owns attribute
assignment and reverse-order shutdown.  A new service only has to be constructed
here; ``close()`` no longer needs a second hand-maintained list, and the
architecture audit fails if a top-level service class is left unregistered.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ..agents.manager import AgentManager
from .acp import AcpManager
from .approvals import ApprovalRegistry
from .auth import AuthService
from .browser import BrowserService
from .custom_tools import CustomToolStore
from .dependencies import DependencyManager
from .deploy import DeployService
from .finetune import FinetuneService
from .ide import IdeService
from .jobs import JobRegistry
from .lessons import LessonStore
from .mcp import McpManager
from .missions import MissionStore
from .models import ModelGateway
from .models.downloads import DownloadManager
from .models.telemetry import ModelTelemetry
from .notifications import NotificationService
from .monitor import SystemMonitor
from .remote import RemoteService
from .settings import SettingsStore
from .shells import ShellSessionService
from .side_questions import SideQuestionService
from .skills import SkillStore, system_skill_roots
from .team import TeamService
from .telemetry import Telemetry
from .terminal import TerminalService
from .traffic import TrafficService
from .training import TrainingJobs, TrainingManager
from .updates import UpdateService
from .voice import VoiceService
from .workbench import WorkbenchService

NAME = "Mariana Studio"


class Studio:
    """Service container.  Handlers receive it as their first argument."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.port: int | None = None
        self.started = time.time()
        self._close_lock = threading.Lock()
        self._closed = False
        self._services: list[tuple[str, object, str]] = []

        self._service("telemetry", Telemetry())
        self._service("monitor", SystemMonitor(self.root, self.started), close_first=True)
        self._service("settings", SettingsStore(self.root))
        self.vault = self.settings.vault
        self._service("auth", AuthService(self.root, settings=self.settings.get))
        self._service("jobs", JobRegistry())
        self._service("training", TrainingManager(self.root, registry=self.jobs))
        self.jobs.add_provider(TrainingJobs(self.training))
        self._service("gateway", ModelGateway(
            self.root, settings=self.settings.get, own_port=lambda: self.port), close_last=True)
        self._service("llm_telemetry", ModelTelemetry(
            self.root, settings=self.settings.get))
        self.gateway.telemetry = self.llm_telemetry
        self._service("traffic", TrafficService(self.root, settings=self.settings.get))
        self._service("approvals", ApprovalRegistry(
            self.root, settings=self.settings.get))
        self._service("notifications", NotificationService(
            self.root, settings=self.settings.get, approvals=self.approvals))
        self._service("shells", ShellSessionService(
            self.root, settings=self.settings.get))
        self._service("side_questions", SideQuestionService(
            self.root, self.gateway, settings=self.settings.get))
        self._service("lessons", LessonStore(
            self.root, settings=self.settings.get))
        self._service("custom_tools", CustomToolStore(
            self.root, settings=self.settings.get, vault=self.vault))
        self._service("missions", MissionStore(
            self.root, settings=self.settings.get))
        self._service("skills", SkillStore(
            self.root, self.gateway,
            discover_roots=system_skill_roots(self.root),
            settings=self.settings.get))
        self.gateway.training_active = lambda: self.training.active
        self.training.before_start.append(self.gateway.release_gpu)
        self._service("downloads", DownloadManager(
            self.root, self.jobs, on_complete=self.gateway.invalidate,
            ollama_url=self.gateway.ollama.url,
        ))
        self._service("finetune", FinetuneService(
            self.root, self.gateway, self.training, self.jobs))
        self._service("agents", AgentManager(
            self.root, self.gateway, settings=self.settings.get))
        self._service("mcp", McpManager(
            self.root, self.settings, sampler=self._mcp_sample))
        self._service("acp", AcpManager(self.root, self.settings))
        self._service("browser", BrowserService(
            self.root, settings=self.settings.get, traffic=self.traffic))
        self._service("terminal", TerminalService(
            self.root, settings=self.settings.get))
        self._service("team", TeamService(self.root, settings=self.settings.get))
        self._service("ide", IdeService(
            self.root, self.gateway, settings=self.settings.get,
            browser=self.browser, mcp=self.mcp, acp=self.acp,
            traffic=self.traffic, approvals=self.approvals,
            shells=self.shells, side_questions=self.side_questions,
            lessons=self.lessons, notifications=self.notifications,
            custom_tools=self.custom_tools, missions=self.missions))
        self._service("remote", RemoteService(
            self.root, settings=self.settings.get,
            vault=self.vault, ide=self.ide, jobs=self.jobs))
        self.ide.remote = self.remote
        self._service("voice", VoiceService(
            self.root, self.jobs, gateway=self.gateway, settings=self.settings.get))
        self._service("workbench", WorkbenchService(
            self.root, self.gateway, settings=self.settings.get,
            browser=self.browser, terminal=self.terminal))
        self._service("deploy", DeployService(self.root, self.jobs, self.gateway))
        self._service("dependencies", DependencyManager(
            self.root, self.jobs, self.settings.get,
            state_path=self.root / "agent-workspace" / "dependencies-state.json"))
        self._service("updates", UpdateService(
            self.root, self.jobs, self.settings.get))

    def _service(self, name: str, service, *, close_first: bool = False,
                 close_last: bool = False):
        """Attach one service and record its shutdown position."""
        if name in self.__dict__:
            raise RuntimeError(f"Studio service attribute {name!r} is already defined")
        if any(existing == name for existing, _service, _group in self._services):
            raise RuntimeError(f"Studio service {name!r} is already registered")
        group = "first" if close_first else ("last" if close_last else "normal")
        setattr(self, name, service)
        self._services.append((name, service, group))
        return service

    def service_names(self) -> list[str]:
        """Registered service names in construction order (ready for introspection)."""
        return [name for name, _service, _group in self._services]

    def _mcp_sample(self, messages, system_prompt: str, max_tokens: int) -> dict:
        """Answer an MCP server's sampling request with the configured chat model."""
        config = {
            "messages": ([{"role": "system", "content": system_prompt}]
                         if system_prompt else []) + list(messages),
            "max_tokens": max(1, min(4096, int(max_tokens))),
        }
        result = self.gateway.chat(config) or {}
        return {"text": str(result.get("reply") or ""),
                "model": str(result.get("served_by") or "mariana")}

    def close(self) -> None:
        """Stop every thread and child process the services started, releasing GPU memory."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        # Monitor first so no new samples/streams are queued while shutdown runs;
        # normal services close in reverse construction order so dependants stop
        # before the services they use; close_last keeps the model gateway until
        # training and background jobs have stopped.
        first = [item for item in self._services if item[2] == "first"]
        normal = [item for item in self._services if item[2] == "normal"]
        last = [item for item in self._services if item[2] == "last"]
        order = first + list(reversed(normal)) + list(reversed(last))
        for _name, service, _group in order:
            closer = getattr(service, "close", None)
            if not callable(closer):
                continue
            try:
                closer()
            except Exception:  # noqa: BLE001 - shutdown must reach every service
                pass
