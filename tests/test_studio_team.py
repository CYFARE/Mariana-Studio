"""Team rooms: membership, presence, chat, WebRTC signals and remote brokers."""

from __future__ import annotations

import threading

import pytest

from mariana.studio.errors import BadRequestError, ConflictError, ForbiddenError, UnavailableError
from mariana.studio.settings import SettingsStore
from mariana.studio.team import TeamService


def enabled_service(tmp_path, **team):
    store = SettingsStore(tmp_path)
    store.update({"team": {"enabled": True, **team}})
    return TeamService(tmp_path, settings=store.get)


def test_rooms_are_opt_in(tmp_path):
    store = SettingsStore(tmp_path)
    service = TeamService(tmp_path, settings=store.get)
    with pytest.raises(UnavailableError, match="Team server is off"):
        service.create("Sprint", "Ada")
    service.close()


def test_create_join_chat_presence_and_leave(tmp_path):
    service = enabled_service(tmp_path)
    try:
        created = service.create("Sprint room", "Ada")
        room = created["room"]
        owner = created["member"]
        assert owner["role"] == "owner" and room["members"][0]["id"] == owner["id"]
        assert created["token"]

        joined = service.join(room["id"], "Grace")
        member = joined["member"]
        assert member["role"] == "member"
        chat = service.chat(room["id"], member["id"], joined["token"], "Hello team")
        assert chat["message"]["text"] == "Hello team"

        heartbeat = service.heartbeat(room["id"], member["id"], joined["token"],
                                      {"audio": True, "screen": True})
        assert heartbeat["member"]["media"]["audio"] is True

        with pytest.raises(ForbiddenError, match="no longer valid"):
            service.chat(room["id"], member["id"], "wrong-token", "nope")

        assert service.leave(room["id"], member["id"], joined["token"])["left"] is True
        snapshot = service.room(room["id"])
        assert [item["display_name"] for item in snapshot["members"]] == ["Ada"]
    finally:
        service.close()


def test_webrtc_signals_are_bounded_and_targeted(tmp_path):
    service = enabled_service(tmp_path)
    try:
        created = service.create("Call", "Ada")
        room = created["room"]
        joined = service.join(room["id"], "Grace")
        target = created["member"]["id"]
        result = service.signal(room["id"], joined["member"]["id"], joined["token"], {
            "kind": "offer", "to": target, "sdp": "v=0\r\n", "audio": True,
        })
        assert result["seq"] >= 3
        events = service.room(room["id"])["events"]
        offer = [event for event in events if event["type"] == "signal"][-1]
        assert offer["signal"]["to"] == target and offer["signal"]["sdp"] == "v=0\r\n"

        with pytest.raises(BadRequestError, match="Signal kind"):
            service.signal(room["id"], joined["member"]["id"], joined["token"], {"kind": "x"})
        with pytest.raises(BadRequestError, match="target member"):
            service.signal(room["id"], joined["member"]["id"], joined["token"],
                           {"kind": "ice", "to": "ghost", "candidate": "c"})
        with pytest.raises(BadRequestError, match="needs an sdp"):
            service.signal(room["id"], joined["member"]["id"], joined["token"],
                           {"kind": "answer"})
    finally:
        service.close()


def test_the_owner_leaving_closes_the_room(tmp_path):
    service = enabled_service(tmp_path)
    try:
        created = service.create("Owned", "Ada")
        room_id = created["room"]["id"]
        service.join(room_id, "Grace")
        left = service.leave(room_id, created["member"]["id"], created["token"])
        assert left["left"] is True and left["closed"] is True
        assert service.rooms() == []
    finally:
        service.close()


def test_room_limits_and_owner_close(tmp_path):
    service = enabled_service(tmp_path, max_rooms=1, max_members=2)
    try:
        created = service.create("Only room", "Ada")
        with pytest.raises(BadRequestError, match="At most 1"):
            service.create("Second", "Ada")
        joined = service.join(created["room"]["id"], "Grace")
        with pytest.raises(ConflictError, match="room is full"):
            service.join(created["room"]["id"], "Linus")
        with pytest.raises(ForbiddenError, match="owner"):
            service.close_room(created["room"]["id"], joined["member"]["id"], joined["token"])
        assert service.close_room(created["room"]["id"], created["member"]["id"],
                                  created["token"])["closed"] is True
        with pytest.raises(Exception, match="no longer exists"):
            service.room(created["room"]["id"])
    finally:
        service.close()


def test_event_wait_yields_new_events_and_heartbeats(tmp_path):
    service = enabled_service(tmp_path)
    try:
        created = service.create("Events", "Ada")
        cancelled = threading.Event()
        stream = service.wait(created["room"]["id"], 0, cancelled, timeout=0.2)
        first = next(stream)
        assert first["type"] == "room_created"
        service.join(created["room"]["id"], "Grace")
        second = next(stream)
        assert second["type"] == "member_joined"
        cancelled.set()
        assert list(stream) == []
    finally:
        service.close()


def test_transport_catalog_covers_many_links_and_chooses_a_room_profile(tmp_path):
    service = enabled_service(
        tmp_path, stun_urls=["stun:stun.example.org:3478"],
        turn_url="turn:turn.example.org:3478", turn_username="mariana",
        turn_credential="secret")
    try:
        catalog = {item["id"]: item for item in service.transport_catalog()}
        assert {"lan", "voip", "bluetooth", "radio", "satellite", "manet",
                "reticulum", "yggdrasil", "zerotier", "tor", "serial"} <= set(catalog)
        assert catalog["lan"]["available"] is True
        assert catalog["lan"]["enabled"] is True

        created = service.create("Mesh room", "Ada", transport="lan")
        assert created["room"]["transport"] == "lan"
        assert created["ice"]["transport"] == "lan"
        # Direct LAN candidates use host ICE; a configured TURN server is not forced
        # on a same-network room.
        assert created["ice"]["ice_servers"] == []
        assert created["ice"]["ice_transport_policy"] == "all"

        joined = service.join(created["room"]["id"], "Grace", transport="reticulum")
        assert joined["room"]["transport"] == "lan"
        assert joined["member"]["transport"] == "reticulum"
        assert joined["ice"]["transport"] == "reticulum"
        assert [server["urls"] for server in joined["ice"]["ice_servers"]] == [
            "turn:turn.example.org:3478"]
        assert joined["ice"]["ice_transport_policy"] == "relay"

        with pytest.raises(BadRequestError, match="Connection method"):
            service.create("Bad", "Ada", transport="telepathy")
    finally:
        service.close()


def test_targeted_signals_are_hidden_from_other_and_anonymous_readers(tmp_path):
    service = enabled_service(tmp_path)
    try:
        created = service.create("Call", "Ada")
        joined = service.join(created["room"]["id"], "Grace")
        owner_id = created["member"]["id"]
        member_id = joined["member"]["id"]
        service.signal(created["room"]["id"], member_id, joined["token"], {
            "kind": "offer", "to": owner_id, "sdp": "v=0",
        })
        owner_view = service.room(created["room"]["id"], viewer=owner_id)
        sender_view = service.room(created["room"]["id"], viewer=member_id)
        anonymous = service.room(created["room"]["id"], viewer="-")
        assert any(event["type"] == "signal" for event in owner_view["events"])
        assert not any(event["type"] == "signal" for event in sender_view["events"])
        assert not any(event["type"] == "signal" for event in anonymous["events"])
    finally:
        service.close()


def test_unchanged_media_heartbeats_do_not_publish_events(tmp_path):
    service = enabled_service(tmp_path)
    try:
        created = service.create("Presence", "Ada")
        room_id = created["room"]["id"]
        member = created["member"]
        service.heartbeat(room_id, member["id"], created["token"], {"audio": True})
        before = sum(1 for event in service.room(room_id)["events"]
                     if event["type"] == "media")
        for _ in range(3):
            service.heartbeat(room_id, member["id"], created["token"], {"audio": True})
        after = sum(1 for event in service.room(room_id)["events"]
                    if event["type"] == "media")
        assert after == before == 1
    finally:
        service.close()


def test_transport_probing_survives_a_container_without_a_home(monkeypatch):
    from mariana.studio import team as team_module

    monkeypatch.setattr(team_module, "_home_directory", lambda: None)
    monkeypatch.setattr(team_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(team_module, "_serial_device_present", lambda: False)
    available, reason = team_module._probe_transport("reticulum", set())
    assert available is False
    assert "Reticulum" in reason


def test_an_event_stream_stops_when_its_member_leaves(tmp_path):
    service = enabled_service(tmp_path)
    try:
        created = service.create("Events", "Ada")
        room_id = created["room"]["id"]
        joined = service.join(room_id, "Grace")
        member_id = joined["member"]["id"]
        cancelled = threading.Event()
        stream = service.wait(room_id, 0, cancelled, timeout=0.1, viewer=member_id)
        assert next(stream)["type"] == "room_created"
        assert next(stream)["type"] == "member_joined"

        service.leave(room_id, member_id, joined["token"])
        service.chat(room_id, created["member"]["id"], created["token"],
                     "this must not reach a departed member")
        remaining = []
        for event in stream:
            remaining.append(event)
            if len(remaining) > 8:
                break
        assert all(event["type"] != "chat" for event in remaining)
    finally:
        service.close()


def test_signal_floods_are_rate_limited_but_a_goodbye_is_allowed(
        tmp_path, monkeypatch):
    from mariana.studio import team as team_module

    service = enabled_service(tmp_path)
    try:
        created = service.create("Call", "Ada")
        room_id = created["room"]["id"]
        joined = service.join(room_id, "Grace")
        member = joined["member"]
        monkeypatch.setattr(team_module, "MAX_SIGNALS_PER_MINUTE", 3)
        monkeypatch.setattr(team_module, "MAX_BYES_PER_MINUTE", 2)
        for _ in range(3):
            service.signal(room_id, member["id"], joined["token"], {
                "kind": "ice", "candidate": {"candidate": "candidate:1"},
            })
        with pytest.raises(BadRequestError, match="Slow down"):
            service.signal(room_id, member["id"], joined["token"], {
                "kind": "ice", "candidate": {"candidate": "candidate:2"},
            })
        # A peer can still say goodbye after exhausting the SDP/ICE quota.
        service.signal(room_id, member["id"], joined["token"], {"kind": "bye"})
        service.signal(room_id, member["id"], joined["token"], {"kind": "bye"})
        with pytest.raises(BadRequestError, match="goodbye"):
            service.signal(room_id, member["id"], joined["token"], {"kind": "bye"})
    finally:
        service.close()


def test_a_launched_remote_viewer_is_reaped(tmp_path, monkeypatch):
    from mariana.studio import team as team_module

    service = enabled_service(tmp_path)
    waited = threading.Event()

    class Process:
        pid = 4321

        def wait(self):
            waited.set()
            return 0

    monkeypatch.setattr(service, "_os_access", lambda: True)
    monkeypatch.setattr(team_module, "_viewer_command",
                        lambda kind, host, port: ["viewer", host])
    monkeypatch.setattr(team_module.subprocess, "Popen",
                        lambda *args, **kwargs: Process())
    try:
        result = service.launch_remote("vnc", "127.0.0.1", 5900)
        assert result["pid"] == 4321
        assert waited.wait(2), "the viewer process was never reaped"
    finally:
        service.close()


def test_remote_capabilities_report_a_cross_platform_path(tmp_path):
    service = enabled_service(tmp_path)
    try:
        capabilities = service.remote_capabilities()
        assert capabilities["screen_share"] is True
        assert set(capabilities["viewers"]) == {"vnc", "rdp"}
        assert "WebRTC" in capabilities["note"]
        with pytest.raises(BadRequestError, match="Remote hosts"):
            service.launch_remote("vnc", "bad host!")
        with pytest.raises(UnavailableError, match="needs OS access"):
            service.launch_remote("vnc", "127.0.0.1", 5900)
    finally:
        service.close()
