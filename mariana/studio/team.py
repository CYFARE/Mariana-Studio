"""Team rooms for the IDE: presence, chat, WebRTC signalling and remote desktops.

A team room is a live collaboration space.  The server never carries audio,
video or the remote frame itself: peers exchange WebRTC offers, answers and ICE
candidates through :class:`TeamService` and connect directly.  That keeps voice,
video and screen sharing working across operating systems because the browser is
the client transport.

VNC and RDP are handled as a broker: the service reports which viewers and host
servers exist on this machine and, when OS access is enabled, can launch the
platform viewer.  Screen sharing through WebRTC is the seamless cross-platform
path; VNC/RDP remain explicit opt-ins.
"""

from __future__ import annotations

import copy
import hmac
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from .errors import BadRequestError, ConflictError, ForbiddenError, NotFoundError, UnavailableError
from .validation import bounded_int, token_digest

MAX_ROOMS = 8
MAX_MEMBERS = 16
MAX_NAME = 80
MAX_MESSAGE = 4_000
MAX_EVENTS = 1_000
MAX_MESSAGES = 300
STALE_SECONDS = 120
MAX_SIGNAL_BYTES = 120_000
MAX_SIGNALS_PER_MINUTE = 240
MAX_BYES_PER_MINUTE = 10
SIGNAL_RATE_WINDOW = 60.0
TRANSPORT_CACHE_SECONDS = 30.0
PRUNE_SECONDS = 5.0

_HOST = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._:-]{0,252})")
_VNC_VIEWERS = ("vncviewer", "tigervncviewer", "xtigervncviewer")
_RDP_VIEWERS = ("xfreerdp", "xfreerdp3", "remmina", "rdesktop")
# One catalog for every link a team room can use.  Studio does not pretend to
# speak every radio stack itself: a transport describes how the HTTP/WebRTC
# signalling path reaches the room, which ICE profile fits it, and whether the
# link can carry video.  The probe only inspects the local machine; it never
# opens a socket or a serial device.  ``ice`` is ``host`` (direct candidates),
# ``stun`` (configured STUN/TURN) or ``turn`` (relay only).
TEAM_TRANSPORTS = (
    {
        "id": "auto", "label": "Automatic", "family": "WebRTC",
        "media": "full", "ice": "stun",
        "description": "Use the first reachable link and the configured STUN/TURN servers.",
        "requires": [],
    },
    {
        "id": "lan", "label": "LAN / direct", "family": "WebRTC host candidates",
        "media": "full", "ice": "host",
        "description": "Peers on the same wired or Wi-Fi network connect directly, without a relay.",
        "requires": [],
    },
    {
        "id": "voip", "label": "VoIP / SIP", "family": "SIP bridge",
        "media": "audio", "ice": "stun",
        "description": "Join by audio through a SIP or PBX bridge; video stays optional.",
        "requires": ["linphone", "baresip", "pjsua", "sipcmd"],
        "install": "Install a SIP client (Linphone, baresip or pjsua) or point the room at your PBX.",
    },
    {
        "id": "bluetooth", "label": "Bluetooth PAN", "family": "Bluetooth network",
        "media": "audio", "ice": "host",
        "description": "Use a Bluetooth personal-area network or phone tether for the room.",
        "requires": ["bnep", "bt-pan"],
        "install": "Pair the device and enable Bluetooth tethering or a PAN interface.",
    },
    {
        "id": "radio", "label": "Radio / LoRa", "family": "Packet-radio gateway",
        "media": "audio", "ice": "turn",
        "description": "Reach the room through a Meshtastic, LoRa or packet-radio gateway; audio first.",
        "requires": ["meshtastic"],
        "install": "Install the `meshtastic` CLI and connect a LoRa radio, or use a gateway URL.",
    },
    {
        "id": "satellite", "label": "Satellite", "family": "IP over satellite",
        "media": "audio", "ice": "stun",
        "description": "Use a Starlink, Iridium or VSAT link; expect latency and keep video off.",
        "requires": ["wwan", "sat"],
        "install": "Bring up the satellite terminal's network interface (usually wwan*).",
    },
    {
        "id": "manet", "label": "MANET / mesh", "family": "Mobile ad-hoc network",
        "media": "audio", "ice": "host",
        "description": "B.A.T.M.A.N., OLSR, BMX or another mesh route; peers share a mesh subnet.",
        "requires": ["bat", "mesh", "olsr"],
        "install": "Join the mesh (for example bat0 from B.A.T.M.A.N. or an OLSR interface).",
    },
    {
        "id": "reticulum", "label": "Reticulum", "family": "RNS / LXMF",
        "media": "signalling", "ice": "turn",
        "description": "Reach Studio over a Reticulum transport node; use TURN for any media.",
        "requires": ["rnsd"],
        "install": "Install Reticulum and start `rnsd`, or share an LXMF transport node address.",
    },
    {
        "id": "yggdrasil", "label": "Yggdrasil", "family": "IPv6 mesh overlay",
        "media": "full", "ice": "stun",
        "description": "Connect over the global Yggdrasil IPv6 mesh; no central server is required.",
        "requires": ["yggdrasil", "ygg0"],
        "install": "Install and start Yggdrasil, then use the peers' 200::/7 addresses.",
    },
    {
        "id": "zerotier", "label": "ZeroTier / Tailscale", "family": "SD-WAN overlay",
        "media": "full", "ice": "stun",
        "description": "Use a ZeroTier, Tailscale or WireGuard overlay address for the room.",
        "requires": ["zerotier-cli", "tailscale", "wg", "zt", "tailscale0"],
        "install": "Join a ZeroTier network, Tailscale tailnet or WireGuard overlay first.",
    },
    {
        "id": "tor", "label": "Tor onion", "family": "Onion service",
        "media": "audio", "ice": "turn",
        "description": "Reach a Studio onion service through Tor; use the TURN relay for media.",
        "requires": ["tor"],
        "install": "Run a Tor daemon and expose Studio as an onion service.",
    },
    {
        "id": "serial", "label": "Serial / AX.25", "family": "Serial or packet link",
        "media": "signalling", "ice": "none",
        "description": "Bridge chat and presence over a serial, AX.25 or KISS link.",
        "requires": ["ttyUSB", "ttyACM", "COM1"],
        "install": "Connect a serial or KISS TNC device, or use a packet-radio gateway.",
    },
)
TEAM_TRANSPORT_IDS = tuple(item["id"] for item in TEAM_TRANSPORTS)
_TRANSPORTS_BY_ID = {item["id"]: item for item in TEAM_TRANSPORTS}
_MEDIA_LABELS = {
    "full": "Voice, video and screen sharing",
    "audio": "Audio-first; video and screen sharing may be unreliable",
    "signalling": "Chat, presence and signalling only",
}


def _clean_name(value, field: str = "Name") -> str:
    text = "".join(char for char in str(value or "") if char >= " " and char != "\x7f").strip()
    if not text:
        raise BadRequestError(f"{field} is required")
    return text[:MAX_NAME]


_token_key = token_digest
_bounded = bounded_int


def _signal_visible(event: dict, viewer: str) -> bool:
    """Whether one event may be sent to ``viewer``.

    A targeted offer, answer or ICE candidate is delivered only to its recipient
    and never echoed to its sender.  ``viewer="-"`` hides every signal for an
    unauthenticated room read.
    """
    if event.get("type") != "signal":
        return True
    if viewer == "-":
        return False
    signal = event.get("signal") or {}
    if signal.get("from") == viewer:
        return False
    target = str(signal.get("to") or "")
    return not target or target == viewer


def _home_directory() -> Path | None:
    """The user's home, or ``None`` in a container without a passwd entry."""
    try:
        return Path.home()
    except (RuntimeError, KeyError):
        return None


def _interface_names() -> set[str]:
    """Local network interface names, lowercased; never opens a socket."""
    try:
        return {name.lower() for _, name in socket.if_nameindex()}
    except OSError:
        return set()


def _serial_device_present() -> bool:
    if os.name == "nt":
        return bool(shutil.which("mode"))  # a serial-capable console exists
    try:
        return any(Path("/dev").glob("ttyUSB*")) or any(Path("/dev").glob("ttyACM*"))
    except OSError:
        return False


def _probe_transport(transport: str, interfaces: set[str]) -> tuple[bool, str]:
    """Best-effort local detection for one transport, with an actionable reason."""
    spec = _TRANSPORTS_BY_ID.get(transport)
    if spec is None:
        return False, "Unknown connection method"
    if transport in {"auto", "lan"}:
        return True, ""

    def command(*names: str) -> bool:
        return any(shutil.which(name) for name in names)

    def interface(*prefixes: str) -> bool:
        return any(name.startswith(prefix) for name in interfaces for prefix in prefixes)

    available = {
        "voip": lambda: command("linphone", "baresip", "pjsua", "sipcmd"),
        "bluetooth": lambda: interface("bnep", "bt") or command("bt-network"),
        "radio": lambda: command("meshtastic") or _serial_device_present(),
        "satellite": lambda: interface("wwan", "sat"),
        "manet": lambda: interface("bat", "mesh", "olsr"),
        "reticulum": lambda: command("rnsd") or (
            (home := _home_directory()) is not None
            and (home / ".reticulum").is_dir()
        ),
        "yggdrasil": lambda: command("yggdrasil") or interface("ygg"),
        "zerotier": lambda: (command("zerotier-cli", "tailscale", "wg")
                             or interface("zt", "tailscale", "wg")),
        "tor": lambda: command("tor", "torsocks"),
        "serial": _serial_device_present,
    }.get(transport, lambda: False)()
    if available:
        return True, ""
    needs = ", ".join(spec.get("requires") or []) or "a local interface"
    hint = spec.get("install") or f"Set up {needs} first."
    return False, f"Needs {needs}. {hint}"


class Member:
    def __init__(self, display_name: str, role: str = "member", user: str = "",
                 transport: str = "auto"):
        self.id = uuid.uuid4().hex[:12]
        self.display_name = display_name
        self.role = role
        self.user = user
        self.transport = transport
        self.token = _token_key(secrets.token_urlsafe(24))
        self.joined_at = time.time()
        self.last_seen = time.time()
        self.media = {"audio": False, "video": False, "screen": False}
        self.messages: deque[float] = deque(maxlen=20)
        self.signals: deque[float] = deque(maxlen=MAX_SIGNALS_PER_MINUTE)
        self.byes: deque[float] = deque(maxlen=MAX_BYES_PER_MINUTE)

    def public(self) -> dict:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "role": self.role,
            "transport": self.transport,
            "joined_at": self.joined_at,
            "last_seen": self.last_seen,
            "media": dict(self.media),
        }

    def check(self, token: str) -> bool:
        return hmac.compare_digest(self.token, _token_key(token))


class Room:
    def __init__(self, name: str, owner: Member, max_members: int,
                 transport: str = "auto"):
        self.id = uuid.uuid4().hex[:10]
        self.name = name
        self.transport = transport
        self.created_at = time.time()
        self.max_members = max_members
        self.members: dict[str, Member] = {owner.id: owner}
        self.messages: deque[dict] = deque(maxlen=MAX_MESSAGES)
        self.events: deque[dict] = deque(maxlen=MAX_EVENTS)
        self.seq = 0
        self.closed = False
        self.condition = threading.Condition()

    def publish(self, kind: str, **data) -> dict:
        with self.condition:
            self.seq += 1
            event = {"seq": self.seq, "type": kind, "at": time.time(), **data}
            self.events.append(event)
            self.condition.notify_all()
            return event

    def snapshot(self, after: int = 0, viewer: str = "") -> dict:
        """Room state; ``viewer`` hides other members' targeted signals.

        ``viewer="-"`` means an unauthenticated read: every signal is hidden.
        Direct service callers leave it empty and get the complete room.
        """
        with self.condition:
            events = [event for event in self.events if event["seq"] > after][-200:]
            if viewer:
                events = [event for event in events
                          if _signal_visible(event, viewer)]
            return {
                "id": self.id,
                "name": self.name,
                "created_at": self.created_at,
                "transport": self.transport,
                "closed": self.closed,
                "members": [member.public() for member in self.members.values()],
                "messages": list(self.messages)[-100:],
                "events": events,
                "seq": self.seq,
            }


class TeamService:
    """Rooms, member tokens and the signalling relay for one Studio process."""

    def __init__(self, root: Path, settings=None):
        self.root = Path(root).resolve()
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self._lock = threading.RLock()
        self._rooms: dict[str, Room] = {}
        self._closed = False
        self._transport_cache: list[dict] | None = None
        self._transport_cache_at = 0.0
        self._last_prune = 0.0

    # -- configuration ----------------------------------------------------
    def config(self) -> dict:
        try:
            value = self._settings().get("team") or {}
        except Exception:  # noqa: BLE001 - a settings failure keeps the safe defaults
            value = {}
        stun = value.get("stun_urls")
        return {
            "enabled": bool(value.get("enabled")),
            "display_name": str(value.get("display_name") or ""),
            "stun_urls": [str(item) for item in stun if item][:8]
            if isinstance(stun, list) else [],
            "turn_url": str(value.get("turn_url") or ""),
            "turn_username": str(value.get("turn_username") or ""),
            "turn_credential": str(value.get("turn_credential") or ""),
            "default_transport": (
                str(value.get("default_transport") or "auto").strip().lower()
                if str(value.get("default_transport") or "auto").strip().lower()
                in TEAM_TRANSPORT_IDS else "auto"
            ),
            "enabled_transports": [
                str(item).strip().lower() for item in value.get("enabled_transports") or []
                if str(item).strip().lower() in TEAM_TRANSPORT_IDS
            ] if isinstance(value.get("enabled_transports"), list) else [],
            "max_rooms": _bounded(value.get("max_rooms"), MAX_ROOMS, 1, 64),
            "max_members": _bounded(value.get("max_members"), MAX_MEMBERS, 2, 64),
        }

    def _select_transport(self, value=None, enforce: bool = True) -> str:
        """Validate one transport id against the catalog and the allow-list."""
        config = self.config()
        wanted = str(value or config["default_transport"] or "auto").strip().lower()
        if wanted not in _TRANSPORTS_BY_ID:
            raise BadRequestError(
                "Connection method must be one of: " + ", ".join(TEAM_TRANSPORT_IDS))
        enabled = config["enabled_transports"]
        if value is None and enabled and wanted not in enabled:
            wanted = "auto"
        if enforce and enabled and wanted not in enabled and wanted != "auto":
            raise BadRequestError(
                f"The {wanted} connection method is disabled in Settings → Team")
        return wanted

    def transport_catalog(self, force: bool = False) -> list[dict]:
        """Every known link, with local detection and an actionable reason."""
        now = time.monotonic()
        with self._lock:
            cached = self._transport_cache
            fresh = cached is not None and now - self._transport_cache_at < TRANSPORT_CACHE_SECONDS
        if fresh and not force:
            return copy.deepcopy(cached)
        config = self.config()
        interfaces = _interface_names()
        catalog = []
        for spec in TEAM_TRANSPORTS:
            available, reason = _probe_transport(spec["id"], interfaces)
            item = {
                **spec,
                "media_label": _MEDIA_LABELS.get(spec["media"], spec["media"]),
                "available": available,
                "reason": reason,
                "enabled": (not config["enabled_transports"]
                            or spec["id"] in config["enabled_transports"]
                            or spec["id"] == "auto"),
                "default": spec["id"] == config["default_transport"],
            }
            catalog.append(item)
        with self._lock:
            self._transport_cache = copy.deepcopy(catalog)
            self._transport_cache_at = now
        return catalog

    def ice_profile(self, transport=None) -> dict:
        """The ICE servers and media hint for one room transport."""
        config = self.config()
        chosen = self._select_transport(transport, enforce=False)
        spec = _TRANSPORTS_BY_ID[chosen]
        stun = [{"urls": url} for url in config["stun_urls"] if url]
        turn = None
        if config["turn_url"]:
            turn = {"urls": config["turn_url"]}
            if config["turn_username"]:
                turn["username"] = config["turn_username"]
            if config["turn_credential"]:
                turn["credential"] = config["turn_credential"]
        mode = spec["ice"]
        if mode == "host":
            servers = []
        elif mode == "turn":
            servers = [turn] if turn else []
        elif mode == "none":
            servers = []
        else:
            servers = [*stun, *([turn] if turn else [])]
        probe = next((item for item in self.transport_catalog()
                      if item["id"] == chosen), None)
        available = bool(probe and probe.get("available"))
        reason = str((probe or {}).get("reason") or "")
        note = spec["description"]
        if mode == "turn" and turn is None:
            note += " Configure a TURN server in Settings → Team for relayed media."
        if mode == "host":
            note += " Both peers must be on the same reachable network"
        return {
            "transport": chosen,
            "label": spec["label"],
            "family": spec["family"],
            "media": spec["media"],
            "media_label": _MEDIA_LABELS.get(spec["media"], spec["media"]),
            "ice_servers": servers,
            "ice_transport_policy": "relay" if mode == "turn" else "all",
            "available": available,
            "reason": reason,
            "note": note,
        }

    def enabled(self) -> bool:
        return self.config()["enabled"]

    def _require_enabled(self) -> dict:
        config = self.config()
        if not config["enabled"]:
            raise UnavailableError(
                "Team server is off. Enable it in Settings → Team before creating or "
                "joining a room.")
        return config

    def _room(self, room_id: str) -> Room:
        with self._lock:
            room = self._rooms.get(room_id)
        if room is None:
            raise NotFoundError("That team room no longer exists; refresh the room list")
        return room

    def _member(self, room: Room, member_id: str, token: str) -> Member:
        with self._lock:
            member = room.members.get(str(member_id))
        if member is None or not member.check(token):
            raise ForbiddenError(
                "This member session is no longer valid; rejoin the room")
        member.last_seen = time.time()
        return member

    # -- rooms ------------------------------------------------------------
    def rooms(self) -> list[dict]:
        with self._lock:
            rooms = list(self._rooms.values())
        self.prune()
        return [{
            "id": room.id, "name": room.name, "created_at": room.created_at,
            "members": len(room.members), "closed": room.closed,
        } for room in rooms if not room.closed]

    def create(self, name, display_name, user: str = "", transport=None) -> dict:
        config = self._require_enabled()
        title = _clean_name(name, "Room name")
        chosen = self._select_transport(transport)
        owner = Member(_clean_name(display_name, "Display name"), "owner", user, chosen)
        owner.raw_token = secrets.token_urlsafe(24)
        owner.token = _token_key(owner.raw_token)
        with self._lock:
            if self._closed:
                raise UnavailableError("Studio is shutting down")
            if len(self._rooms) >= config["max_rooms"]:
                raise BadRequestError(
                    f"At most {config['max_rooms']} team rooms can be open; close one first")
            room = Room(title, owner, config["max_members"], chosen)
            self._rooms[room.id] = room
        room.publish("room_created", room={"id": room.id, "name": room.name,
                                          "transport": chosen},
                     member=owner.public())
        return {"room": room.snapshot(viewer=owner.id), "member": owner.public(),
                "token": owner.raw_token, "ice": self.ice_profile(chosen)}

    def join(self, room_id: str, display_name, user: str = "", transport=None) -> dict:
        config = self._require_enabled()
        room = self._room(room_id)
        chosen = self._select_transport(transport or room.transport,
                                        enforce=bool(transport))
        member = Member(_clean_name(display_name, "Display name"), "member", user, chosen)
        with self._lock:
            if room.closed:
                raise ConflictError("This room is closed; create a new one")
            if len(room.members) >= config["max_members"]:
                raise ConflictError(
                    f"This room is full ({config['max_members']} members); ask the owner "
                    "to close it or raise the limit in Settings.")
            member.raw_token = secrets.token_urlsafe(24)
            member.token = _token_key(member.raw_token)
            room.members[member.id] = member
        room.publish("member_joined", member=member.public())
        return {"room": room.snapshot(viewer=member.id), "member": member.public(),
                "token": member.raw_token, "ice": self.ice_profile(chosen)}

    def room(self, room_id: str, viewer: str = "") -> dict:
        return self._room(room_id).snapshot(viewer=viewer)

    def viewer(self, room_id: str, member_id: str, token: str) -> str:
        """Authenticate a member for a filtered room read."""
        return self._member(self._room(room_id), member_id, token).id

    def close_room(self, room_id: str, member_id: str, token: str) -> dict:
        """Close a room; only its owner may do so."""
        room = self._room(room_id)
        actor = self._member(room, member_id, token)
        if actor.role != "owner":
            raise ForbiddenError("Only the room owner can close it")
        with self._lock:
            # Mark it under the lock so a concurrent join cannot add a member to
            # a room that has just been removed from the registry.
            room.closed = True
            self._rooms.pop(room.id, None)
        room.publish("room_closed")
        return {"closed": True, "id": room.id}

    def leave(self, room_id: str, member_id: str, token: str) -> dict:
        room = self._room(room_id)
        member = self._member(room, member_id, token)
        if member.role == "owner":
            # A room without an owner can never be closed and still counts
            # against max_rooms.  Leaving as the owner therefore closes it.
            with self._lock:
                room.closed = True
                self._rooms.pop(room.id, None)
            room.publish("room_closed")
            return {"left": True, "id": member.id, "closed": True}
        with self._lock:
            room.members.pop(member.id, None)
        room.publish("member_left", member=member.public(), reason="left")
        return {"left": True, "id": member.id}

    def heartbeat(self, room_id: str, member_id: str, token: str, media=None) -> dict:
        room = self._room(room_id)
        member = self._member(room, member_id, token)
        changed = False
        if isinstance(media, dict):
            for key in ("audio", "video", "screen"):
                if key in media:
                    value = bool(media[key])
                    if member.media[key] != value:
                        member.media[key] = value
                        changed = True
        # Presence polls are frequent; broadcasting an unchanged media state on
        # every one would wake every event stream for no new information.
        if changed:
            room.publish("media", member=member.public())
        return {"member": member.public(), "seq": room.seq}

    def chat(self, room_id: str, member_id: str, token: str, text) -> dict:
        room = self._room(room_id)
        member = self._member(room, member_id, token)
        message = str(text or "").strip()
        if not message:
            raise BadRequestError("Write a message before sending")
        if len(message) > MAX_MESSAGE:
            raise BadRequestError(f"Team messages are limited to {MAX_MESSAGE:,} characters")
        now = time.time()
        while member.messages and now - member.messages[0] > 60:
            member.messages.popleft()
        if len(member.messages) >= 20:
            raise BadRequestError("Slow down: at most 20 team messages per minute")
        member.messages.append(now)
        record = {
            "id": uuid.uuid4().hex[:12], "member": member.id,
            "display_name": member.display_name, "text": message, "at": now,
        }
        with self._lock:
            room.messages.append(record)
        room.publish("chat", message=record)
        return {"message": record}

    def signal(self, room_id: str, member_id: str, token: str, payload: dict) -> dict:
        room = self._room(room_id)
        member = self._member(room, member_id, token)
        kind = str((payload or {}).get("kind") or "").strip().lower()
        if kind not in {"offer", "answer", "ice", "candidate", "bye"}:
            raise BadRequestError("Signal kind must be offer, answer, ice, candidate or bye")
        # A call needs a handful of candidates, not a flood.  Rate-limiting
        # signalling keeps one member from waking every event stream without
        # bound.  A goodbye has its own small allowance so it still works after
        # the main quota is exhausted, without leaving a flood path open.
        now = time.time()
        if kind == "bye":
            while member.byes and now - member.byes[0] > SIGNAL_RATE_WINDOW:
                member.byes.popleft()
            if len(member.byes) >= MAX_BYES_PER_MINUTE:
                raise BadRequestError(
                    f"Slow down: at most {MAX_BYES_PER_MINUTE} goodbye signals per minute")
            member.byes.append(now)
        else:
            while member.signals and now - member.signals[0] > SIGNAL_RATE_WINDOW:
                member.signals.popleft()
            if len(member.signals) >= MAX_SIGNALS_PER_MINUTE:
                raise BadRequestError(
                    f"Slow down: at most {MAX_SIGNALS_PER_MINUTE} WebRTC signals per minute")
            member.signals.append(now)
        target = str((payload or {}).get("to") or "").strip()
        if target and target not in room.members:
            raise BadRequestError("The target member is not in this room")
        data = {"from": member.id, "display_name": member.display_name, "kind": kind}
        if target:
            data["to"] = target
        if kind in {"offer", "answer"}:
            sdp = payload.get("sdp")
            if isinstance(sdp, dict):
                sdp = sdp.get("sdp")
            sdp = str(sdp or "")
            if not sdp:
                raise BadRequestError(f"A {kind} signal needs an sdp value")
            if len(sdp) > MAX_SIGNAL_BYTES:
                raise BadRequestError(
                    f"Session descriptions are limited to {MAX_SIGNAL_BYTES:,} characters")
            data["sdp"] = sdp
            data["audio"] = bool(payload.get("audio", True))
            data["video"] = bool(payload.get("video", False))
            data["screen"] = bool(payload.get("screen", False))
        elif kind in {"ice", "candidate"}:
            candidate = payload.get("candidate")
            if not isinstance(candidate, dict):
                candidate = {"candidate": str(candidate or "")}
            try:
                size = len(json.dumps(candidate, default=str))
            except (TypeError, ValueError, RecursionError):
                size = MAX_SIGNAL_BYTES + 1
            if size > MAX_SIGNAL_BYTES:
                raise BadRequestError(
                    f"ICE candidates are limited to {MAX_SIGNAL_BYTES:,} characters")
            data["candidate"] = candidate
        room.publish("signal", signal=data)
        return {"seq": room.seq}

    # -- remote desktop ---------------------------------------------------
    def remote_capabilities(self) -> dict:
        system = platform.system()
        viewers = {
            "vnc": next((name for name in _VNC_VIEWERS if shutil.which(name)), ""),
            "rdp": next((name for name in _RDP_VIEWERS if shutil.which(name)), ""),
        }
        if system == "Darwin":
            viewers["vnc"] = viewers["vnc"] or "open"
            viewers["rdp"] = viewers["rdp"] or "open"
        if system == "Windows":
            viewers["rdp"] = shutil.which("mstsc") or "mstsc"
        host_servers = {
            "vnc": next((name for name in ("x11vnc", "vncserver", "wayvnc")
                         if shutil.which(name)), ""),
            "rdp": "mstsc" if system == "Windows" else "",
        }
        return {
            "platform": system,
            "address": local_address(),
            "viewers": viewers,
            "host_servers": host_servers,
            "screen_share": True,
            "screen_capture": system != "Linux" or bool(shutil.which("x11vnc")
                                                         or shutil.which("pipewire")),
            "note": (
                "Voice, video and screen sharing run peer-to-peer through WebRTC and work "
                "on every operating system. VNC and RDP need a viewer installed; the "
                "screen-share path needs no extra software."),
        }

    def launch_remote(self, kind: str, host: str, port: int = 0) -> dict:
        """Launch the platform VNC/RDP viewer for one host, with OS access enabled."""
        kind = str(kind or "").strip().lower()
        if kind not in {"vnc", "rdp"}:
            raise BadRequestError("Remote kind must be vnc or rdp")
        target = str(host or "").strip()
        if not _HOST.fullmatch(target):
            raise BadRequestError("Remote hosts use letters, digits, dots, dashes and colons")
        try:
            number = int(port or (5900 if kind == "vnc" else 3389))
        except (TypeError, ValueError):
            raise BadRequestError("Remote port must be a number") from None
        if not 1 <= number <= 65535:
            raise BadRequestError("Remote port must be between 1 and 65535")
        if not self._os_access():
            raise UnavailableError(
                "Launching a VNC or RDP viewer needs OS access. Enable it in Settings → "
                "Workbench, or use the built-in screen share instead.")
        command = _viewer_command(kind, target, number)
        if not command:
            raise UnavailableError(
                f"No {kind.upper()} viewer was found. Install one, or use the built-in "
                "WebRTC screen share, which needs no extra software.")
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError as error:
            raise UnavailableError(f"Could not launch the {kind.upper()} viewer: {error}") from None
        # The viewer is an independent desktop application; keep a daemon waiter
        # so it is reaped when it exits instead of leaving a zombie for Studio's
        # lifetime.
        try:
            threading.Thread(target=process.wait, name="team-viewer-reaper",
                             daemon=True).start()
        except RuntimeError:
            pass
        return {"launched": True, "kind": kind, "host": target, "port": number,
                "command": " ".join(command), "pid": process.pid}

    def _os_access(self) -> bool:
        if os.environ.get("MARIANA_AGENT_ALLOW_OS") == "1" \
                or os.environ.get("MARIANA_AGENT_ALLOW_SHELL") == "1":
            return True
        try:
            return bool(self._settings().get("allow_os_access"))
        except Exception:  # noqa: BLE001 - a settings failure keeps the safe default
            return False

    # -- presence and events ---------------------------------------------
    def prune(self, force: bool = False) -> None:
        now = time.time()
        with self._lock:
            if not force and now - self._last_prune < PRUNE_SECONDS:
                return
            self._last_prune = now
            rooms = list(self._rooms.values())
        for room in rooms:
            stale = []
            with self._lock:
                for member in list(room.members.values()):
                    if member.role != "owner" and now - member.last_seen > STALE_SECONDS:
                        room.members.pop(member.id, None)
                        stale.append(member)
            for member in stale:
                room.publish("member_left", member=member.public(), reason="timed out")

    def wait(self, room_id: str, after: int, cancelled: threading.Event,
             timeout: float = 15.0, viewer: str = ""):
        """Yield new room events, or ``None`` every ``timeout`` seconds.

        Target-specific WebRTC signals are delivered only to their recipient (and
        never echoed to the sender), so a large room does not parse every peer's
        SDP.  The cursor still advances past hidden events.
        """
        room = self._room(room_id)
        cursor = max(0, int(after))
        while not cancelled.is_set() and not self._closed:
            with room.condition:
                if room.seq <= cursor:
                    room.condition.wait(timeout=max(0.2, min(timeout, 5.0)))
                events = [event for event in room.events if event["seq"] > cursor]
            # A member who leaves or is pruned must not keep receiving events:
            # their token is gone, so their open stream ends with the membership.
            if viewer and viewer not in room.members:
                return
            if not events:
                yield None
                continue
            for event in events:
                cursor = event["seq"]
                if viewer and not _signal_visible(event, viewer):
                    continue
                if viewer and viewer not in room.members:
                    return
                yield event
            if room.closed:
                return

    def close(self) -> None:
        """Stop serving rooms; called from ``Studio.close``."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            rooms = list(self._rooms.values())
            self._rooms.clear()
            self._transport_cache = None
        for room in rooms:
            room.closed = True
            room.publish("room_closed")
            with room.condition:
                room.condition.notify_all()


def _viewer_command(kind: str, host: str, port: int) -> list[str] | None:
    system = platform.system()
    if kind == "vnc":
        if system == "Darwin":
            return ["open", f"vnc://{host}:{port}"]
        for name in _VNC_VIEWERS:
            executable = shutil.which(name)
            if executable:
                return [executable, f"{host}::{port}"]
        return None
    if system == "Windows":
        executable = shutil.which("mstsc") or "mstsc"
        return [executable, f"/v:{host}:{port}"]
    if system == "Darwin":
        return ["open", f"rdp://{host}:{port}"]
    for name in _RDP_VIEWERS:
        executable = shutil.which(name)
        if not executable:
            continue
        if name == "remmina":
            return [executable, "-c", f"rdp://{host}:{port}"]
        if name == "rdesktop":
            return [executable, f"{host}:{port}"]
        return [executable, f"/v:{host}:{port}"]
    return None


def local_address() -> str:
    """The best-effort LAN address this machine would use for a call."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
