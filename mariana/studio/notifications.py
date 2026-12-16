"""Outbound notifications for finished runs, failures, jobs and approvals.

Channels are configured in Settings (webhook, Slack, Telegram, Teams, email,
DingTalk, Feishu, WeCom).  Delivery is asynchronous through one bounded daemon
queue so an unavailable endpoint never slows a model call or an HTTP request;
bodies and excerpts are redacted and bounded before they leave the process.
The optional Telegram bridge handler accepts only allow-listed chats/users and
can resolve an approval link with its single-use token.
"""

from __future__ import annotations

import json
import queue
import smtplib
import ssl
import threading
import time
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path

from ..agents.envguard import redact_text
from ..workspace import ensure_workspace
from .errors import BadRequestError, NotFoundError

EVENTS = ("run_finished", "run_failed", "run_cancelled", "approval_requested",
          "ask_user", "job_finished", "job_failed", "approval_resolved")
SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
MAX_QUEUE = 256
MAX_TEXT = 2_000
MAX_RECENT = 100
HTTP_TIMEOUT = 10.0


def _post_json(url: str, payload: dict, headers: dict | None = None) -> int:
    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "User-Agent": "Mariana-Studio/1.0"}
    if isinstance(headers, dict):
        for key, value in list(headers.items())[:40]:
            if str(key).strip():
                request_headers[str(key).strip()[:120]] = str(value)[:4_000]
    request = urllib.request.Request(str(url), data=data, headers=request_headers, method="POST")
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
        response.read(4096)
        return int(response.status or 200)


def _channel_url(config: dict) -> str:
    for key in ("webhook_url", "url", "endpoint"):
        value = str(config.get(key) or "").strip()
        if value.startswith(("http://", "https://")):
            return value
    return ""


def _message(event: str, title: str, text: str, severity: str, url: str) -> str:
    parts = [part for part in (title.strip(), text.strip()) if part]
    body = "\n".join(parts) or event
    if url:
        body += f"\n{url}"
    return body[:MAX_TEXT]


def _deliver(channel: dict, payload: dict) -> int:
    """Send one payload to one channel; returns the HTTP status (or 0 for SMTP)."""
    kind = str(channel.get("kind") or "webhook").lower()
    config = channel.get("config") if isinstance(channel.get("config"), dict) else {}
    text = str(payload.get("text") or "")
    title = str(payload.get("title") or "")
    url = str(payload.get("url") or "")
    message = _message(str(payload.get("event") or ""), title, text,
                       str(payload.get("severity") or "info"), url)
    headers = config.get("headers") if isinstance(config.get("headers"), dict) else None
    if kind == "webhook":
        target = _channel_url(config)
        if not target:
            raise BadRequestError("Webhook channel needs a webhook_url or url")
        return _post_json(target, payload, headers)
    if kind == "slack":
        target = _channel_url(config)
        if not target:
            raise BadRequestError("Slack channel needs a webhook_url")
        body = {"text": message}
        if payload.get("event"):
            body["blocks"] = [{
                "type": "section",
                "text": {"type": "mrkdwn",
                         "text": f"*{title or payload['event']}*\n{text[:1800]}"},
            }]
        return _post_json(target, body, headers)
    if kind == "telegram":
        target = str(config.get("api_base") or "https://api.telegram.org").rstrip("/")
        token = str(config.get("bot_token") or config.get("token") or "").strip()
        chat = str(config.get("chat_id") or "").strip()
        if not token or not chat:
            raise BadRequestError("Telegram channel needs bot_token and chat_id")
        endpoint = _channel_url(config) or f"{target}/bot{token}/sendMessage"
        return _post_json(endpoint, {"chat_id": chat, "text": message[:4096],
                                     "disable_web_page_preview": True}, headers)
    if kind == "teams":
        target = _channel_url(config)
        if not target:
            raise BadRequestError("Teams channel needs a webhook_url")
        return _post_json(target, {
            "@type": "MessageCard", "@context": "http://schema.org/extensions",
            "summary": title or str(payload.get("event") or "Mariana Studio"),
            "themeColor": "D93F0B" if payload.get("severity") in {"high", "critical"} else "2D7FF9",
            "sections": [{"activityTitle": title or "Mariana Studio",
                          "text": message[:4000]}],
        }, headers)
    if kind == "dingtalk":
        target = _channel_url(config)
        if not target:
            raise BadRequestError("DingTalk channel needs a webhook_url")
        return _post_json(target, {"msgtype": "text", "text": {"content": message}}, headers)
    if kind == "feishu":
        target = _channel_url(config)
        if not target:
            raise BadRequestError("Feishu channel needs a webhook_url")
        return _post_json(target, {"msg_type": "text", "content": {"text": message}}, headers)
    if kind == "wecom":
        target = _channel_url(config)
        if not target:
            raise BadRequestError("WeCom channel needs a webhook_url")
        return _post_json(target, {"msgtype": "text", "text": {"content": message}}, headers)
    if kind == "email":
        return _deliver_email(config, title, message)
    raise BadRequestError(f"Unsupported notification channel kind: {kind}")


def _deliver_email(config: dict, subject: str, body: str) -> int:
    host = str(config.get("host") or config.get("smtp_host") or "").strip()
    if not host:
        raise BadRequestError("Email channel needs an SMTP host")
    try:
        port = int(config.get("port") or 587)
    except (TypeError, ValueError):
        port = 587
    sender = str(config.get("from") or config.get("sender") or "").strip()
    recipients = config.get("to") or config.get("recipients") or []
    if isinstance(recipients, str):
        recipients = [item.strip() for item in recipients.split(",") if item.strip()]
    recipients = [str(item).strip() for item in recipients[:20] if str(item).strip()]
    if not sender or not recipients:
        raise BadRequestError("Email channel needs from and to addresses")
    message = EmailMessage()
    message["Subject"] = (subject or "Mariana Studio notification")[:200]
    message["From"] = sender
    message["To"] = ", ".join(recipients)
    message.set_content(body[:20_000])
    use_ssl = bool(config.get("use_ssl")) or port == 465
    use_tls = config.get("use_tls", config.get("starttls", True))
    username = str(config.get("username") or "").strip()
    password = str(config.get("password") or "")
    context = ssl.create_default_context()
    client = (smtplib.SMTP_SSL(host, port, timeout=HTTP_TIMEOUT, context=context)
              if use_ssl else smtplib.SMTP(host, port, timeout=HTTP_TIMEOUT))
    try:
        if not use_ssl and use_tls:
            client.starttls(context=context)
        if username:
            client.login(username, password)
        client.send_message(message)
    finally:
        try:
            client.quit()
        except Exception:  # noqa: BLE001
            pass
    return 0


class NotificationService:
    """Settings-driven outbound notifications with a bounded async queue."""

    def __init__(self, root: Path, settings=None, approvals=None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self.approvals = approvals
        self._lock = threading.RLock()
        self._queue: queue.Queue = queue.Queue(maxsize=MAX_QUEUE)
        self._recent: list[dict] = []
        self._queued = 0
        self._delivered = 0
        self._failed = 0
        self._dropped = 0
        self._closed = False
        self._thread: threading.Thread | None = None
        self._thread_lock = threading.Lock()

    # -- configuration ----------------------------------------------------
    def simple_config(self) -> dict:
        try:
            value = self._settings().get("notifications")
        except Exception:  # noqa: BLE001
            value = None
        value = value if isinstance(value, dict) else {}
        channels = value.get("channels") if isinstance(value.get("channels"), list) else []
        bridge = value.get("telegram_bridge") if isinstance(value.get("telegram_bridge"), dict) else {}
        return {
            "enabled": value.get("enabled", False) is True,
            "channels": [dict(item) for item in channels if isinstance(item, dict)],
            "send_excerpts": value.get("send_excerpts", False) is True,
            "link_back_url": str(value.get("link_back_url") or "").rstrip("/"),
            "telegram_bridge": {
                "enabled": bridge.get("enabled", False) is True,
                "token": str(bridge.get("token") or ""),
                "allowed_chats": [str(item) for item in bridge.get("allowed_chats") or []],
                "allowed_users": [str(item) for item in bridge.get("allowed_users") or []],
                "poll_seconds": max(1, min(60, int(bridge.get("poll_seconds") or 3))),
            },
        }

    def matching_channels(self, event: str, severity: str) -> list[dict]:
        if event not in EVENTS:
            event = str(event or "")[:60]
        rank = SEVERITY_RANK.get(str(severity or "info"), 0)
        selected = []
        for channel in self.simple_config()["channels"]:
            if not channel.get("enabled", True):
                continue
            events = channel.get("events") or []
            if events and event not in events:
                continue
            if SEVERITY_RANK.get(str(channel.get("min_severity") or "info"), 0) > rank:
                continue
            selected.append(channel)
        return selected

    # -- dispatch ---------------------------------------------------------
    def _ensure_worker(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._worker, name="notifications", daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                channel, payload = item
                result = self._send_one(channel, payload)
                with self._lock:
                    if result["ok"]:
                        self._delivered += 1
                    else:
                        self._failed += 1
            finally:
                self._queue.task_done()

    def _send_one(self, channel: dict, payload: dict) -> dict:
        started = time.monotonic()
        record = {
            "ts": time.time(), "channel_id": str(channel.get("id") or ""),
            "channel": str(channel.get("name") or channel.get("id") or ""),
            "kind": str(channel.get("kind") or "webhook"), "event": payload.get("event"),
            "severity": payload.get("severity"), "ok": False, "status": 0, "error": "",
        }
        try:
            status = _deliver(channel, payload)
            record["ok"] = True
            record["status"] = int(status or 0)
        except (BadRequestError, NotFoundError, urllib.error.URLError, OSError,
                ValueError, KeyError, smtplib.SMTPException) as failure:
            record["error"] = redact_text(str(failure) or type(failure).__name__, limit=300)
        record["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        with self._lock:
            self._recent.append(record)
            if len(self._recent) > MAX_RECENT:
                del self._recent[:len(self._recent) - MAX_RECENT]
        return record

    def _payload(self, event: str, severity: str, title: str, text: str,
                 url: str = "", meta=None) -> dict:
        config = self.simple_config()
        excerpt = redact_text(str(text or ""), limit=600 if config["send_excerpts"] else 120)
        if not config["send_excerpts"]:
            excerpt = ""
        link = str(url or "").strip()
        if not link and config["link_back_url"] and event.startswith(("run_", "approval", "job_")):
            link = config["link_back_url"]
        payload = {
            "event": str(event or "")[:60],
            "severity": str(severity or "info") if str(severity or "info") in SEVERITY_RANK
            else "info",
            "title": redact_text(str(title or "").strip(), limit=160),
            "text": excerpt[:MAX_TEXT],
            "url": redact_text(link, limit=500),
            "timestamp": time.time(),
        }
        if isinstance(meta, dict):
            payload["meta"] = {
                str(key)[:60]: redact_text(str(value), limit=200)
                for key, value in list(meta.items())[:20]
            }
        return payload

    def notify(self, event: str, *, severity: str = "info", title: str = "",
               text: str = "", url: str = "", meta=None) -> dict:
        """Queue matching notifications; never blocks the caller."""
        config = self.simple_config()
        if not config["enabled"]:
            return {"enabled": False, "queued": 0, "channels": []}
        payload = self._payload(event, severity, title, text, url, meta)
        channels = self.matching_channels(payload["event"], payload["severity"])
        if not channels:
            return {"enabled": True, "queued": 0, "channels": []}
        self._ensure_worker()
        queued_ids = []
        for channel in channels:
            try:
                self._queue.put_nowait((channel, payload))
                queued_ids.append(str(channel.get("id") or ""))
            except queue.Full:
                with self._lock:
                    self._dropped += 1
        with self._lock:
            self._queued += len(queued_ids)
        return {"enabled": True, "queued": len(queued_ids), "channels": queued_ids}

    def test_channel(self, channel_id: str) -> dict:
        """Deliver one test message synchronously and return the delivery record."""
        wanted = str(channel_id or "").strip()
        channel = next((item for item in self.simple_config()["channels"]
                        if str(item.get("id") or "") == wanted), None)
        if channel is None:
            raise NotFoundError("That notification channel is not configured")
        payload = self._payload(
            "run_finished", "info", "Mariana Studio test notification",
            "This is a test message from Mariana Studio.", "")
        result = self._send_one(channel, payload)
        if not result["ok"]:
            raise BadRequestError(
                f"Test notification failed: {result['error'] or 'delivery error'}")
        return {"channel_id": wanted, "delivered": True, "record": result}

    def flush(self, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout or 0.0))
        while self._queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def status(self) -> dict:
        config = self.simple_config()
        with self._lock:
            recent = list(self._recent)
        return {
            "enabled": config["enabled"],
            "channels": [{"id": item.get("id"), "name": item.get("name"),
                          "kind": item.get("kind"), "enabled": item.get("enabled", True)}
                         for item in config["channels"]],
            "bridge_enabled": config["telegram_bridge"]["enabled"],
            "queue": {"queued": self._queued, "delivered": self._delivered,
                      "failed": self._failed, "dropped": self._dropped,
                      "pending": self._queue.qsize()},
            "recent": recent[-40:],
        }

    # -- optional Telegram bridge command handler ------------------------
    def handle_bridge_command(self, text: str, *, chat_id: str = "",
                              user_id: str = "") -> dict:
        """Handle one allow-listed Telegram bridge command without network I/O."""
        config = self.simple_config()["telegram_bridge"]
        if not config["enabled"] or not config["token"]:
            return {"ok": False, "reply": "The Telegram bridge is disabled."}
        allowed_chats = set(config["allowed_chats"])
        allowed_users = set(config["allowed_users"])
        # An empty allow-list fails closed; configure both lists to enable use.
        if not allowed_chats or str(chat_id) not in allowed_chats:
            return {"ok": False, "reply": "This chat is not allowed."}
        if not allowed_users or str(user_id) not in allowed_users:
            return {"ok": False, "reply": "This user is not allowed."}
        parts = str(text or "").strip().split()
        if not parts:
            return {"ok": False, "reply": "Send /approvals, /allow <token> or /deny <token>."}
        command = parts[0].lower().split("@", 1)[0]
        if command in {"/start", "/help"}:
            return {"ok": True, "reply": (
                "Commands: /approvals (pending requests), /allow <token>, /deny <token>.")}
        if command == "/approvals":
            if self.approvals is None:
                return {"ok": False, "reply": "Approvals are not available."}
            pending = self.approvals.pending()
            if not pending:
                return {"ok": True, "reply": "No approval requests are waiting."}
            lines = [f"- {item['id']}: {item.get('tool') or item.get('question')}"[:200]
                     for item in pending[:10]]
            return {"ok": True, "reply": "\n".join(lines)}
        if command in {"/allow", "/deny"}:
            if self.approvals is None:
                return {"ok": False, "reply": "Approvals are not available."}
            if len(parts) < 2:
                return {"ok": False, "reply": f"Use {command} <token>."}
            decision = "allow" if command == "/allow" else "deny"
            try:
                result = self.approvals.consume_token(
                    parts[1], decision, actor=f"telegram:{user_id}"[:80], source="bridge")
                return {"ok": True, "reply": f"Decision recorded: {result['decision']}."}
            except Exception as failure:  # noqa: BLE001 - reply in band
                return {"ok": False, "reply": str(failure) or "The token was rejected."}
        return {"ok": False, "reply": "Unknown command. Try /approvals, /allow or /deny."}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        with self._thread_lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            thread.join(timeout=2.0)


__all__ = ["NotificationService"]
