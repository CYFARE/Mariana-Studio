"""The Studio application: every service, constructed once and shared by handlers."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ..agents.manager import AgentManager
from .acp import AcpManager
from .approvals import ApprovalRegistry
from .auth import AuthService
from .browser import BrowserService
from .chat_solo import ChatSolo
from .chat_swarm import ChatSwarm
from .chats import ChatStore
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
from .skills import SkillStore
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
        self.telemetry = Telemetry()
        self.monitor = SystemMonitor(self.root, self.started)
        self._close_lock = threading.Lock()
        self._closed = False
        self.settings = SettingsStore(self.root)
        self.vault = self.settings.vault
        self.auth = AuthService(self.root, settings=self.settings.get)
        self.jobs = JobRegistry()
        self.training = TrainingManager(self.root, registry=self.jobs)
        self.jobs.add_provider(TrainingJobs(self.training))
        self.gateway = ModelGateway(self.root, settings=self.settings.get, own_port=lambda: self.port)
        self.llm_telemetry = ModelTelemetry(self.root, settings=self.settings.get)
        self.gateway.telemetry = self.llm_telemetry
        self.traffic = TrafficService(self.root, settings=self.settings.get)
        self.approvals = ApprovalRegistry(self.root, settings=self.settings.get)
        self.notifications = NotificationService(
            self.root, settings=self.settings.get, approvals=self.approvals)
        self.shells = ShellSessionService(self.root, settings=self.settings.get)
        self.side_questions = SideQuestionService(
            self.root, self.gateway, settings=self.settings.get)
        self.lessons = LessonStore(self.root, settings=self.settings.get)
        self.custom_tools = CustomToolStore(
            self.root, settings=self.settings.get, vault=self.vault)
        self.missions = MissionStore(self.root, settings=self.settings.get)
        self.skills = SkillStore(self.root, self.gateway)
        self.gateway.training_active = lambda: self.training.active
        self.training.before_start.append(self.gateway.release_gpu)
        self.downloads = DownloadManager(
            self.root, self.jobs, on_complete=self.gateway.invalidate,
            ollama_url=self.gateway.ollama.url,
        )
        self.finetune = FinetuneService(self.root, self.gateway, self.training, self.jobs)
        self.agents = AgentManager(self.root, self.gateway, settings=self.settings.get)
        self.mcp = McpManager(self.root, self.settings, sampler=self._mcp_sample)
        self.acp = AcpManager(self.root, self.settings)
        self.browser = BrowserService(self.root, settings=self.settings.get,
                                      traffic=self.traffic)
        self.terminal = TerminalService(self.root, settings=self.settings.get)
        self.team = TeamService(self.root, settings=self.settings.get)
        self.ide = IdeService(self.root, self.gateway, settings=self.settings.get,
                              browser=self.browser, mcp=self.mcp, acp=self.acp,
                              traffic=self.traffic, approvals=self.approvals,
                              shells=self.shells, side_questions=self.side_questions,
                              lessons=self.lessons, notifications=self.notifications,
                              custom_tools=self.custom_tools, missions=self.missions)
        self.remote = RemoteService(self.root, settings=self.settings.get,
                                    vault=self.vault, ide=self.ide, jobs=self.jobs)
        self.ide.remote = self.remote
        self.voice = VoiceService(self.root, self.jobs)
        self.workbench = WorkbenchService(
            self.root, self.gateway, settings=self.settings.get,
            browser=self.browser, terminal=self.terminal)
        self.chats = ChatStore(self.root)
        self.chat_solo = ChatSolo(self.root, self.gateway, settings=self.settings.get,
                                  skills=self.skills, traffic=self.traffic,
                                  approvals=self.approvals, shells=self.shells,
                                  side_questions=self.side_questions,
                                  lessons=self.lessons, custom_tools=self.custom_tools,
                                  mcp=self.mcp, remote=self.remote)
        self.chat_swarm = ChatSwarm(self.root, self.gateway, settings=self.settings.get,
                                    skills=self.skills, traffic=self.traffic,
                                    approvals=self.approvals, shells=self.shells,
                                    side_questions=self.side_questions,
                                    lessons=self.lessons, custom_tools=self.custom_tools,
                                    mcp=self.mcp, missions=self.missions, remote=self.remote)
        self.deploy = DeployService(self.root, self.jobs, self.gateway)
        self.dependencies = DependencyManager(
            self.root, self.jobs, self.settings.get,
            state_path=self.root / "agent-workspace" / "dependencies-state.json")
        self.updates = UpdateService(self.root, self.jobs, self.settings.get)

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
        self.monitor.close()
        for service in (self.mcp, self.acp, self.browser, self.terminal, self.team, self.remote,
                        self.ide, self.voice, self.agents, self.chat_solo, self.chat_swarm,
                        self.training, self.updates, self.jobs, self.auth, self.traffic,
                        self.side_questions, self.shells, self.notifications,
                        self.approvals, self.llm_telemetry, self.lessons,
                        self.gateway):
            try:
                service.close()
            except Exception:  # noqa: BLE001 - shutdown must reach every service
                pass
