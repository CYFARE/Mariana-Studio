"""Browser operator-takeover and persistent-profile routes."""

from __future__ import annotations

from ..http import Router
from ..validation import number, text

router = Router()


@router.get("/api/ide/browser/takeover")
def read_browser_takeover(app, request):
    """Whether the operator currently holds the shared browser and for how long."""
    return {"takeover": app.browser.takeover_status()}


@router.post("/api/ide/browser/takeover")
def start_browser_takeover(app, request):
    """Reserve the shared browser for a human sign-in or verification step."""
    body = request.json
    seconds = (number(body, "seconds", 0, 0, 3_600, float)
               if "seconds" in body else None)
    return {"takeover": app.browser.take_over(
        reason=text(body, "reason", "", 300), seconds=seconds)}


@router.post("/api/ide/browser/handback")
def hand_back_browser(app, request):
    """Release a human takeover so the agent may drive the same page again."""
    return {"takeover": app.browser.hand_back()}


@router.get("/api/ide/browser/profiles")
def list_browser_profiles(app, request):
    """Persistent browser profiles and which one is active."""
    return app.browser.list_profiles()


@router.post("/api/ide/browser/profile")
def switch_browser_profile(app, request):
    """Switch the persistent browser profile; a running browser is closed first."""
    body = request.json
    name = text(body, "name", "shared", 60).strip() or "shared"
    return app.browser.switch_profile(name)
