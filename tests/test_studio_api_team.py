"""Team HTTP routes: room lifecycle, chat and the event stream."""

from __future__ import annotations

import json

from tests.helpers import read_events, request, request_error, studio


def enable_team(tmp_path):
    folder = tmp_path / "agent-workspace"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(
        json.dumps({"team": {"enabled": True, "stun_urls": ["stun:127.0.0.1:3478"]}}),
        encoding="utf-8")


def test_team_routes_create_join_chat_and_stream(tmp_path):
    enable_team(tmp_path)
    with studio(tmp_path) as (_, base):
        listing = request(base + "/api/team")
        assert listing["enabled"] is True
        assert listing["ice_servers"] == [{"urls": "stun:127.0.0.1:3478"}]

        created = request(base + "/api/team/rooms", {
            "name": "Sprint", "display_name": "Ada"})
        room = created["room"]
        owner = created["member"]
        joined = request(base + f"/api/team/rooms/{room['id']}/join",
                         {"display_name": "Grace"})
        member = joined["member"]

        sent = request(base + f"/api/team/rooms/{room['id']}/chat", {
            "member": member["id"], "token": joined["token"], "text": "hello",
        })
        assert sent["message"]["text"] == "hello"

        heartbeat = request(base + f"/api/team/rooms/{room['id']}/heartbeat", {
            "member": member["id"], "token": joined["token"],
            "media": {"audio": True},
        })
        assert heartbeat["member"]["media"]["audio"] is True

        events = read_events(
            base + f"/api/team/rooms/{room['id']}/events?after=0"
                   f"&member={member['id']}&token={joined['token']}", limit=4)
        kinds = [event["type"] for event in events]
        assert "chat" in kinds and "media" in kinds

        signal = request(base + f"/api/team/rooms/{room['id']}/signal", {
            "member": member["id"], "token": joined["token"], "kind": "offer",
            "to": owner["id"], "sdp": "v=0", "audio": True,
        })
        assert signal["seq"] > 0

        left = request(base + f"/api/team/rooms/{room['id']}/leave", {
            "member": member["id"], "token": joined["token"]})
        assert left["left"] is True
        closed = request(base + f"/api/team/rooms/{room['id']}/close", {
            "member": owner["id"], "token": created["token"]})
        assert closed["closed"] is True


def test_team_transport_catalog_and_room_ice_profile(tmp_path):
    enable_team(tmp_path)
    with studio(tmp_path) as (_, base):
        transports = request(base + "/api/team/transports")["transports"]
        ids = {item["id"] for item in transports}
        assert {"auto", "lan", "voip", "radio", "bluetooth", "manet",
                "reticulum", "satellite", "serial"} <= ids
        lan = request(base + "/api/team/ice?transport=lan")
        assert lan["ice"]["ice_servers"] == []
        assert lan["ice"]["media"] == "full"

        created = request(base + "/api/team/rooms", {
            "name": "Mesh", "display_name": "Ada", "transport": "lan"})
        assert created["room"]["transport"] == "lan"
        assert created["ice"]["transport"] == "lan"
        status, body = request_error(base + "/api/team/rooms", {
            "name": "Bad", "display_name": "Ada", "transport": "telepathy"})
        assert status == 400 and "Connection method" in body["error"]


def test_team_requires_a_valid_member_token(tmp_path):
    enable_team(tmp_path)
    with studio(tmp_path) as (_, base):
        created = request(base + "/api/team/rooms", {"name": "R", "display_name": "A"})
        room = created["room"]
        status, body = request_error(base + f"/api/team/rooms/{room['id']}/chat", {
            "member": created["member"]["id"], "token": "wrong", "text": "hi"})
        assert status == 403 and "no longer valid" in body["error"]


def test_team_is_disabled_by_default(tmp_path):
    with studio(tmp_path) as (_, base):
        assert request(base + "/api/team")["enabled"] is False
        status, body = request_error(base + "/api/team/rooms",
                                     {"name": "R", "display_name": "A"})
        assert status == 503 and "Team server is off" in body["error"]


def test_room_event_stream_requires_member_credentials(tmp_path):
    enable_team(tmp_path)
    with studio(tmp_path) as (_, base):
        created = request(base + "/api/team/rooms", {"name": "R", "display_name": "A"})
        status, body = request_error(
            base + f"/api/team/rooms/{created['room']['id']}/events?after=0")
        assert status == 400 and "member and token" in body["error"]
