"""Notification routes: status, channel test and allow-listed bridge commands."""

from __future__ import annotations

from ..http import Router

router = Router()


@router.get("/api/notifications")
def read_notifications(app, request):
    """Notification channels, queue counters and recent delivery attempts."""
    return app.notifications.status()


@router.post("/api/notifications/test")
def test_notification(app, request):
    """Send one synchronous test message to a configured channel."""
    body = request.json
    return app.notifications.test_channel(str(body.get("channel_id") or ""))


@router.post("/api/notifications/bridge")
def bridge_command(app, request):
    """Run one Telegram-bridge command locally (same allow-list and token checks)."""
    body = request.json
    return app.notifications.handle_bridge_command(
        str(body.get("text") or ""),
        chat_id=str(body.get("chat_id") or ""),
        user_id=str(body.get("user_id") or ""),
    )
