"""Team routes: rooms, presence, chat, WebRTC signalling and remote desktops."""

from __future__ import annotations

import threading

from ..errors import BadRequestError
from ..http import Router, created, guarded_stream
from ..validation import number, text

router = Router()


def _member_credentials(request) -> tuple[str, str]:
    body = request.json
    member = text(body, "member", "", 64)
    token = text(body, "token", "", 200)
    if not member or not token:
        raise BadRequestError("Rejoin the room: member and token are required")
    return member, token


@router.get("/api/team")
def read_team(app, request):
    """Team availability, open rooms, connection methods and default ICE servers."""
    config = app.team.config()
    profile = app.team.ice_profile(config["default_transport"]) if config["enabled"] else None
    return {
        "enabled": config["enabled"],
        "display_name": config["display_name"],
        "rooms": app.team.rooms(),
        "transports": app.team.transport_catalog() if config["enabled"] else [],
        "default_transport": config["default_transport"],
        "ice_servers": (profile or {}).get("ice_servers", []),
        "ice_profile": profile,
        "max_rooms": config["max_rooms"],
        "max_members": config["max_members"],
    }


@router.get("/api/team/transports")
def read_transports(app, request):
    """Every supported connection method with local availability and media hints."""
    return {"transports": app.team.transport_catalog()}


@router.get("/api/team/ice")
def read_ice(app, request):
    """The ICE servers and media hint for one selected connection method."""
    return {"ice": app.team.ice_profile(request.arg("transport") or None)}


@router.post("/api/team/rooms")
def create_room(app, request):
    """Create a team room and join it as its owner."""
    body = request.json
    return created(app.team.create(text(body, "name", "", 80),
                                   text(body, "display_name", "", 80),
                                   transport=text(body, "transport", "", 40) or None))


@router.get("/api/team/rooms/{room_id}")
def read_room(app, request):
    """One room's members, messages and events; signalling stays member-only."""
    room_id = request.params["room_id"]
    member = request.arg("member")
    token = request.arg("token")
    viewer = app.team.viewer(room_id, member, token) if member and token else "-"
    return {"room": app.team.room(room_id, viewer)}


@router.post("/api/team/rooms/{room_id}/join")
def join_room(app, request):
    """Join a room with a display name; the response carries the member token."""
    body = request.json
    return created(app.team.join(request.params["room_id"],
                                 text(body, "display_name", "", 80),
                                 transport=text(body, "transport", "", 40) or None))


@router.post("/api/team/rooms/{room_id}/leave")
def leave_room(app, request):
    """Leave a room and remove the member from presence."""
    member, token = _member_credentials(request)
    return app.team.leave(request.params["room_id"], member, token)


@router.post("/api/team/rooms/{room_id}/heartbeat")
def heartbeat(app, request):
    """Refresh presence and optionally publish microphone, camera or screen state."""
    member, token = _member_credentials(request)
    media = request.json.get("media")
    return app.team.heartbeat(request.params["room_id"], member, token,
                              media if isinstance(media, dict) else None)


@router.post("/api/team/rooms/{room_id}/chat")
def send_chat(app, request):
    """Send one bounded message to everyone in the room."""
    member, token = _member_credentials(request)
    return app.team.chat(request.params["room_id"], member, token,
                         request.json.get("text"))


@router.post("/api/team/rooms/{room_id}/signal")
def relay_signal(app, request):
    """Relay one WebRTC offer, answer, ICE candidate or goodbye to the room."""
    member, token = _member_credentials(request)
    return app.team.signal(request.params["room_id"], member, token, request.json)


@router.get("/api/team/rooms/{room_id}/events")
def stream_events(app, request):
    """Server-sent events: presence, chat, media and signalling updates."""
    room_id = request.params["room_id"]
    after = request.int_arg("after", 0, 0, 10**9)
    member = request.arg("member")
    token = request.arg("token")
    if not member or not token:
        raise BadRequestError(
            "Join the room before subscribing: member and token are required")
    # Opening the stream is a presence signal, not just an anonymous subscription.
    app.team.heartbeat(room_id, member, token, None)
    cancelled = threading.Event()
    events = app.team.wait(room_id, after, cancelled, viewer=member)
    return guarded_stream(events, cancelled)


@router.post("/api/team/rooms/{room_id}/close")
def close_room(app, request):
    """Close a room; only its owner may do so."""
    member, token = _member_credentials(request)
    return app.team.close_room(request.params["room_id"], member, token)


@router.get("/api/team/remote")
def read_remote(app, request):
    """Which VNC/RDP viewers and host servers exist on this machine."""
    return {"remote": app.team.remote_capabilities()}


@router.post("/api/team/remote/launch")
def launch_remote(app, request):
    """Launch the platform VNC/RDP viewer; requires OS access."""
    body = request.json
    return {"remote": app.team.launch_remote(
        text(body, "kind", "vnc", 10), text(body, "host", "", 253),
        number(body, "port", 0, 0, 65535))}
