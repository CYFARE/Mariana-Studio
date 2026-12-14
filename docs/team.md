# Team rooms

The team server turns the IDE into a shared room with presence, chat,
peer-to-peer voice/video/screen sharing and remote-desktop brokers. Enable it in
**Settings → Team** and open **Team** from the IDE toolbar, the IDE menu, or the
panel layout controls.

## Membership

Rooms live in the Studio process: a restart ends active rooms and calls. A room
has one owner and up to `max_members` participants. Creating or joining a
room returns a member id and a one-time token. Every action sends both; the
server stores only the SHA-256 digest of the token. A missing heartbeat for two
minutes removes a non-owner member. The owner leaving closes the room, because a
room without an owner could never be closed and would still count against the
room limit.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/team` | rooms, transports, default ICE profile and limits |
| GET | `/api/team/transports` | connection catalog with local availability |
| GET | `/api/team/ice?transport=` | ICE servers and media hint for one method |
| POST | `/api/team/rooms` | create and join as owner (`transport` optional) |
| POST | `/api/team/rooms/{id}/join` / `leave` | membership (`transport` optional) |
| POST | `/api/team/rooms/{id}/heartbeat` | presence and media flags |
| POST | `/api/team/rooms/{id}/chat` | bounded room message |
| POST | `/api/team/rooms/{id}/signal` | SDP/ICE relay |
| GET | `/api/team/rooms/{id}/events` | SSE presence/chat/signal feed |
| POST | `/api/team/rooms/{id}/close` | owner only |
| GET | `/api/team/remote` | local viewer/server capabilities |
| POST | `/api/team/remote/launch` | launch the platform VNC/RDP viewer |

## Connection methods

A room can be created or joined over any catalogued link. The method selects the
signalling underlay and the ICE profile; Studio does not pretend to implement a
radio stack itself, but it detects local tooling and tells the room what the link
still needs.

| Method | Family | Media | ICE |
| --- | --- | --- | --- |
| `auto` | WebRTC | full | STUN/TURN |
| `lan` | direct WebRTC | full | host candidates, no relay |
| `voip` | SIP/PBX bridge | audio | STUN/TURN |
| `bluetooth` | Bluetooth PAN/tether | audio | host |
| `radio` | Meshtastic/LoRa/packet gateway | audio | TURN relay |
| `satellite` | Starlink/Iridium/VSAT | audio | STUN/TURN |
| `manet` | B.A.T.M.A.N./OLSR/BMX mesh | audio | host |
| `reticulum` | RNS/LXMF transport | signalling-first | TURN relay |
| `yggdrasil` | IPv6 mesh overlay | full | STUN/TURN |
| `zerotier` | ZeroTier/Tailscale/WireGuard | full | STUN/TURN |
| `tor` | onion service | audio | TURN relay |
| `serial` | serial/AX.25/KISS | signalling only | none |

Settings → Team sets the default method and an allow-list (`enabled_transports`;
an empty list allows every method). A room stores the method chosen at creation;
a member may join over a different link. The team panel disables video and screen
buttons for audio-first or signalling-only methods. Detection only inspects local
executables, interfaces and serial devices; it never opens a socket or a device.

## Calls

The server never carries media. It relays `offer`, `answer`, `ice` and `bye`
messages; browsers connect directly. Configure STUN and optional TURN in
Settings → Team. The panel:

- starts microphone and camera only after a click (`getUserMedia`);
- shares a screen with `getDisplayMedia` and stops when the browser ends it;
- mutes by disabling tracks and publishes the new media flags;
- restarts peer connections when tracks are added or removed, so late joiners
  and screen shares negotiate cleanly.

This path is browser-based and works on Windows, macOS and Linux without extra
software. Mesh calls are intended for small rooms; large meetings need an SFU,
which is outside Studio's stdlib server.

## Performance

- Targeted offers, answers and ICE candidates are filtered per recipient: a
  member never receives another pair's SDP, and an unauthenticated room read sees
  no signalling at all.
- A heartbeat publishes a `media` event only when a flag actually changed;
  presence polls no longer wake every stream with duplicate state.
- A member's SSE stream ends when the member leaves or is pruned: revoking the
token also revokes the event feed. WebRTC signalling is rate-limited to 240
messages per minute per member (offers, answers and candidates); `bye` has a
separate 10/minute allowance so a peer can still leave after the main quota is
exhausted.
- Stale-member pruning runs at most every five seconds, and the transport probe
  cache lasts thirty seconds, so polling the lobby does not scan executables or
  interfaces each time.
- The browser panel pulls frames as plain same-origin images with an adaptive
  cadence; user input is handled by a priority queue in the browser worker and is
  never delayed behind a screenshot.

Browsers only expose the camera, microphone and screen capture in a **secure
context**. `http://localhost` and `http://127.0.0.1` count; a LAN address over
plain HTTP does not. For calls between machines, put Studio behind an HTTPS
reverse proxy (or an SSH tunnel) and grant `camera`, `microphone` and
`display-capture` to that origin. Studio's default headers already allow the
permissions; the browser still asks the user.

## VNC and RDP

`GET /api/team/remote` reports the platform, the best local address, which viewers
exist (`vncviewer`, `tigervncviewer`, `xfreerdp`, `remmina`, macOS `open`, Windows
`mstsc`) and which host servers are installed. **VNC…** and **RDP…** prompt for a
host, validate it, and launch the viewer as an argument vector. Launching needs
OS access.

Limits, stated plainly:

- Studio is a signalling server and a screen sharer; it is **not** a bundled VNC
  or RDP server. A remote desktop is hosted by the operating system or a
  third-party server.
- The seamless cross-platform path is WebRTC screen sharing, which needs no
  external viewer.
- Remote control (input into a shared screen) is not implemented over WebRTC;
  use VNC/RDP for that.

## Security

- Team is off by default; every endpoint except capabilities requires an enabled
  team policy.
- Room ids and member tokens are separate secrets; tokens are stored hashed.
- Host input is validated against a strict hostname pattern and a 1-65535 port.
- Closing a room marks it closed and removes it from the registry under one
  lock, so a concurrent join cannot attach a member to a room that has just
  disappeared.
- The general settings response reports only `has_turn_credential`. The team
  endpoint returns the ICE configuration needed by a local, authenticated
  client, so use access control when Studio is shared.
- Calls are peer-to-peer, so peers can see each other's IP addresses as normal
  for WebRTC. Use TURN when that is not acceptable.
