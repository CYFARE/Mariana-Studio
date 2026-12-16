"""HTTP routes for browser takeover and persistent profiles."""

from __future__ import annotations

from tests.helpers import request, request_error, studio


def test_browser_takeover_and_profile_routes(tmp_path):
    with studio(tmp_path) as (server, base):
        initial = request(base + "/api/ide/browser/takeover")["takeover"]
        assert initial["active"] is False

        taken = request(base + "/api/ide/browser/takeover", {
            "reason": "Complete the sign-in", "seconds": 120})["takeover"]
        assert taken["active"] is True
        assert taken["remaining_seconds"] > 0
        assert "sign-in" in taken["reason"]

        back = request(base + "/api/ide/browser/handback", {})["takeover"]
        assert back["active"] is False

        profiles = request(base + "/api/ide/browser/profiles")
        assert profiles["profiles"][0]["name"] == "shared"
        assert profiles["profiles"][0]["active"] is True

        switched = request(base + "/api/ide/browser/profile", {"name": "work"})
        active = [item for item in switched["profiles"] if item["active"]]
        assert len(active) == 1 and active[0]["name"] == "work"
        assert (tmp_path / "agent-workspace" / "browser" / "profiles" / "work").is_dir()

        status, error = request_error(base + "/api/ide/browser/profile",
                                      {"name": "../escape"})
        assert status == 400
