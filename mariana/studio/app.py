"""The Studio application: every service, constructed once and shared by handlers."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ..agents.manager import AgentManager
from .acp import AcpManager
from .auth import AuthService
from .browser import BrowserService
from .chat_solo import ChatSolo
from .chat_swarm import ChatSwarm
from .chats import ChatStore
from .dependencies import DependencyManager
from .deploy import DeployService
from .finetune import FinetuneService
from .ide import IdeService
from .jobs import JobRegistry
from .mcp import McpManager
from .models import ModelGateway
from .models.downloads import DownloadManager
from .monitor import SystemMonitor
from .settings import SettingsStore
from .skills import SkillStore
from .team import TeamService
from .telemetry import Telemetry
from .terminal import TerminalService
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
        self.telemetry = Telemetry()
        self.monitor = SystemMonitor(self.root, self.started)
        self._close_lock = threading.Lock()
        self._closed = False
        self.settings = SettingsStore(self.root)
        self.auth = AuthService(self.root, settings=self.settings.get)
        self.jobs = JobRegistry()
        self.training = TrainingManager(self.root, registry=self.jobs)
        self.jobs.add_provider(TrainingJobs(self.training))
        self.gateway = ModelGateway(self.root, settings=self.settings.get, own_port=lambda: self.port)
        self.skills = SkillStore(self.root, self.gateway)
        self.gateway.training_active = lambda: self.training.active
        self.training.before_start.append(self.gateway.release_gpu)
        self.downloads = DownloadManager(
            self.root, self.jobs, on_complete=self.gateway.invalidate,
            ollama_url=self.gateway.ollama.url,
        )
        self.finetune = FinetuneService(self.root, self.gateway, self.training, self.jobs)
        self.agents = AgentManager(self.root, self.gateway, settings=self.settings.get)
        self.mcp = McpManager(self.root, self.settings)
        self.acp = AcpManager(self.root, self.settings)
        self.browser = BrowserService(self.root, settings=self.settings.get)
        self.terminal = TerminalService(self.root, settings=self.settings.get)
        self.team = TeamService(self.root, settings=self.settings.get)
        self.ide = IdeService(self.root, self.gateway, settings=self.settings.get,
                              browser=self.browser, mcp=self.mcp, acp=self.acp)
        self.voice = VoiceService(self.root, self.jobs)
        self.workbench = WorkbenchService(
            self.root, self.gateway, settings=self.settings.get,
            browser=self.browser, terminal=self.terminal)
        self.chats = ChatStore(self.root)
        self.chat_solo = ChatSolo(self.root, self.gateway, settings=self.settings.get,
                                  skills=self.skills)
        self.chat_swarm = ChatSwarm(self.root, self.gateway, settings=self.settings.get,
                                    skills=self.skills)
        self.deploy = DeployService(self.root, self.jobs, self.gateway)
        self.dependencies = DependencyManager(self.root, self.jobs, self.settings.get)
        self.updates = UpdateService(self.root, self.jobs, self.settings.get)

    def close(self) -> None:
        """Stop every thread and child process the services started, releasing GPU memory."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self.monitor.close()
        for service in (self.mcp, self.acp, self.browser, self.terminal, self.team, self.ide,
                        self.voice, self.agents, self.chat_solo, self.chat_swarm,
                        self.training, self.updates, self.jobs, self.auth, self.gateway):
            try:
                service.close()
            except Exception:  # noqa: BLE001 - shutdown must reach every service
                pass
