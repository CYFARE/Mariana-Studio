"use strict";

/* Studio.teamPanel: the IDE team room — presence, chat, WebRTC calls and
   remote-desktop brokers.  Audio, video and screen frames never pass through
   the server; it only relays presence and SDP/ICE signalling. */
(function () {
  const Studio = window.Studio;
  const { $, h, api } = Studio;

  const state = {
    mounted: false,
    active: false,
    team: null,
    remote: null,
    transports: [],
    ice: null,
    transport: "auto",
    room: null,
    member: null,
    token: "",
    cursor: 0,
    unsubscribe: null,
    heartbeat: 0,
    peers: new Map(),
    candidates: new Map(),
    peerRetries: new Map(),
    remoteStreams: new Map(),
    local: null,
    screen: null,
    media: { audio: false, video: false, screen: false },
    chatDraft: "",
    busy: false,
  };

  function status(text, tone = "") {
    const node = $("ide-team-status");
    if (!node) return;
    node.textContent = text || "Offline";
    node.className = `ide-terminal-cwd muted tiny${tone ? ` ${tone}` : ""}`;
  }

  function displayName() {
    return Studio.store.get("team-name", "")
      || (state.team && state.team.display_name) || "You";
  }

  function roomUrl(suffix = "") {
    return `/api/team/rooms/${encodeURIComponent(state.room.id)}${suffix}`;
  }

  /* -- UI ------------------------------------------------------------------ */
  function transportList() {
    return state.transports.length ? state.transports
      : [{ id: "auto", label: "Automatic", available: true, reason: "", media_label: "" }];
  }

  function selectedTransport() {
    return state.transport || (state.team && state.team.default_transport) || "auto";
  }

  function transportHint(method) {
    if (!method) return "";
    const availability = method.available ? "" : ` ${method.reason || "Needs local setup."}`;
    return `${method.label}: ${method.description || ""} ${method.media_label || ""}${availability}`.trim();
  }

  function transportSelect(onChange) {
    const select = h("select", { "aria-label": "Connection method" });
    for (const method of transportList()) {
      const option = h("option", {
        value: method.id,
        text: `${method.label}${method.available === false ? " · needs setup" : ""}`,
      });
      option.disabled = method.enabled === false;
      select.append(option);
    }
    select.value = selectedTransport();
    const hint = h("p", { class: "team-note", text: transportHint(
      transportList().find(item => item.id === select.value)) });
    select.addEventListener("change", () => {
      state.transport = select.value;
      hint.textContent = transportHint(
        transportList().find(item => item.id === select.value));
      if (onChange) onChange(select.value);
    });
    return { select, hint };
  }

  function renderLobby(host) {
    Studio.ui.render(host);
    const enabled = Boolean(state.team && state.team.enabled);
    if (!enabled) {
      host.append(Studio.ui.empty({
        icon: "phone",
        title: "Team server is off",
        text: "Enable team rooms in Settings → Team to create a call, share your screen or broker a VNC/RDP session.",
        actions: [Studio.ui.button("Open team settings", {
          small: true, kind: "primary",
          onclick: () => Studio.views.go("settings", { tab: "team" }),
        })],
      }));
      status("Team off");
      return;
    }
    status("Lobby");
    const name = h("input", {
      type: "text", value: displayName(), maxlength: "80",
      "aria-label": "Your display name", placeholder: "Your name",
    });
    name.addEventListener("change", () => Studio.store.set("team-name", name.value.trim()));
    const roomName = h("input", {
      type: "text", maxlength: "80", placeholder: "Sprint review",
      "aria-label": "New room name",
    });
    const transport = transportSelect();
    const create = Studio.ui.button("Create room", {
      small: true, kind: "primary",
      onclick: () => void createRoom(name.value.trim(), roomName.value.trim(),
        transport.select.value),
    });
    const join = room => Studio.ui.button(`Join (${room.members})`, {
      small: true,
      onclick: () => void joinRoom(room.id, name.value.trim(), transport.select.value),
    });
    const list = h("div", { class: "team-members" });
    const rooms = (state.team && state.team.rooms) || [];
    if (!rooms.length) list.append(h("span", { class: "muted small", text: "No rooms yet." }));
    for (const room of rooms) {
      list.append(h("span", { class: "team-member" }, h("strong", { text: room.name }), join(room)));
    }
    host.append(
      h("div", { class: "team-lobby" },
        h("label", { class: "field" }, h("span", { text: "Display name" }), name),
        h("label", { class: "field" }, h("span", { text: "Connection method" }),
          transport.select), transport.hint,
        h("div", { class: "team-row" }, roomName, create),
        h("h3", { text: "Open rooms" }),
        list,
        h("p", { class: "team-note", text: "Voice, video and screen share use WebRTC peer-to-peer. The connection method only selects the signalling link and ICE profile. VNC and RDP launch the platform viewer only after you enter a host and OS access is enabled." })),
    );
  }

  function memberBadge(member) {
    const marks = [];
    if (member.media && member.media.audio) marks.push("mic");
    if (member.media && member.media.video) marks.push("camera");
    if (member.media && member.media.screen) marks.push("screen");
    return h("span", { class: "team-member" },
      h("strong", { text: member.display_name }),
      member.id === (state.member && state.member.id) ? h("span", { class: "muted tiny", text: "you" }) : null,
      member.transport && member.transport !== (state.room && state.room.transport)
        ? h("span", { class: "muted tiny", text: member.transport }) : null,
      ...marks.map(name => h("span", { class: "muted tiny", text: name })));
  }

  function videoTile(id, label) {
    const video = h("video", {
      autoplay: true, playsInline: true,
      muted: id === (state.member && state.member.id),
      dataset: { peer: id },
    });
    const tile = h("div", { class: "team-video" }, video, h("span", { text: label }));
    const stream = id === (state.member && state.member.id)
      ? state.local : state.remoteStreams.get(id);
    if (stream) video.srcObject = stream;
    return { tile, video };
  }

  function renderRoom(host) {
    Studio.ui.render(host);
    const room = state.room;
    const me = state.member || {};
    status(`${room.name} · ${room.members.length} member${room.members.length === 1 ? "" : "s"}`);
    const videos = h("div", { class: "team-videos" });
    for (const member of room.members) {
      if (!member.media || (!member.media.audio && !member.media.video && !member.media.screen)) {
        if (member.id !== me.id) continue;
      }
      const tile = videoTile(member.id, member.display_name);
      videos.append(tile.tile);
    }
    if (!videos.children.length) {
      videos.append(h("p", { class: "team-note", text: "Turn on the microphone, camera or screen share to start a call." }));
    }
    const members = h("div", { class: "team-members" },
      ...room.members.map(memberBadge));
    const controls = h("div", { class: "team-controls" });
    const media = (state.ice && state.ice.media) || "full";
    const audioAllowed = media !== "signalling";
    const videoAllowed = media === "full";
    const mic = Studio.ui.button(state.media.audio ? "Mic on" : "Mic off", {
      small: true, onclick: () => void toggleMedia("audio"),
    });
    mic.setAttribute("aria-pressed", String(state.media.audio));
    mic.disabled = !audioAllowed;
    if (!audioAllowed) mic.title = "This connection carries chat and signalling only.";
    const camera = Studio.ui.button(state.media.video ? "Camera on" : "Camera off", {
      small: true, onclick: () => void toggleMedia("video"),
    });
    camera.setAttribute("aria-pressed", String(state.media.video));
    camera.disabled = !videoAllowed;
    camera.title = videoAllowed ? "" : "This connection is audio-first; keep video off.";
    const screen = Studio.ui.button(state.media.screen ? "Stop sharing" : "Share screen", {
      small: true, onclick: () => void toggleMedia("screen"),
    });
    screen.setAttribute("aria-pressed", String(state.media.screen));
    screen.disabled = !videoAllowed;
    screen.title = videoAllowed ? "" : "This connection is audio-first; keep screen sharing off.";
    const vnc = Studio.ui.button("VNC…", { small: true, onclick: () => void launchRemote("vnc") });
    const rdp = Studio.ui.button("RDP…", { small: true, onclick: () => void launchRemote("rdp") });
    // An owner leaving would orphan the room (it can never be closed and still
    // counts against the room limit), so the owner closes it instead.
    const leave = me.role === "owner" ? null
      : Studio.ui.button("Leave", { small: true, kind: "danger", onclick: () => void leaveRoom() });
    controls.append(mic, camera, screen, vnc, rdp, h("span", { class: "spacer" }));
    if (leave) controls.append(leave);
    if (me.role === "owner") {
      controls.append(Studio.ui.button("Close room", {
        small: true, kind: "danger", onclick: () => void closeRoom(),
      }));
    }

    const chat = h("div", { class: "team-chat", role: "log", "aria-label": "Room chat" });
    for (const message of room.messages || []) {
      chat.append(h("p", {},
        h("strong", { text: `${message.display_name}: ` }),
        h("span", { text: message.text })));
    }
    chat.scrollTop = chat.scrollHeight;
    const chatForm = h("form", { class: "team-row" });
    const chatInput = h("input", {
      type: "text", placeholder: "Message the room…", "aria-label": "Room message",
      maxlength: "4000", value: state.chatDraft,
    });
    chatInput.addEventListener("input", () => { state.chatDraft = chatInput.value; });
    const send = h("button", { class: "button small", type: "submit", text: "Send" });
    chatForm.append(chatInput, send);
    chatForm.addEventListener("submit", event => {
      event.preventDefault();
      const text = chatInput.value.trim();
      if (!text) return;
      chatInput.value = "";
      state.chatDraft = "";
      void sendChat(text);
    });

    host.append(
      h("div", { class: "team-room" },
        h("div", { class: "team-room-head" },
          h("strong", { text: room.name }),
          h("span", { class: "muted tiny", text: `${room.members.length} member${room.members.length === 1 ? "" : "s"}` }),
          h("span", { class: "spacer" }),
          h("button", {
            class: "button small ghost", type: "button", text: "Copy invite id",
            onclick: () => void Studio.copy(room.id, "Room id copied"),
          })),
        videos,
        members,
        controls,
        chat,
        chatForm,
        h("p", { class: "team-note", text: state.ice
          ? `${state.ice.label} · ${state.ice.media_label}. ${state.ice.note}`
          : "Calls are peer-to-peer; the server only relays signalling." })),
    );
  }

  function render() {
    const host = $("ide-team-body");
    if (!host) return;
    if (state.room) renderRoom(host);
    else renderLobby(host);
  }

  async function loadTeam() {
    try {
      const [team, remote] = await Promise.all([
        api("/api/team"),
        api("/api/team/remote").catch(() => null),
      ]);
      state.team = team;
      state.transports = (team && team.transports) || [];
      state.ice = (team && team.ice_profile) || null;
      if (!state.transport) state.transport = (team && team.default_transport) || "auto";
      state.remote = remote && remote.remote;
    } catch (error) {
      state.team = { enabled: false, rooms: [] };
      state.transports = [];
      status(error.message);
    }
    render();
  }

  /* -- lobby actions ------------------------------------------------------- */
  async function createRoom(name, roomTitle, transport) {
    if (!name) return Studio.toast("Enter your display name first.", "info");
    if (!roomTitle) return Studio.toast("Name the room first.", "info");
    Studio.store.set("team-name", name);
    state.busy = true;
    try {
      const result = await api("/api/team/rooms", {
        body: { name: roomTitle, display_name: name, transport: transport || "auto" },
      });
      enterRoom(result);
    } catch (error) {
      Studio.toast(error.message, "error");
    } finally {
      state.busy = false;
    }
  }

  async function joinRoom(roomId, name, transport) {
    if (!name) return Studio.toast("Enter your display name first.", "info");
    Studio.store.set("team-name", name);
    state.busy = true;
    try {
      const result = await api(`/api/team/rooms/${encodeURIComponent(roomId)}/join`, {
        body: { display_name: name, transport: transport || "auto" },
      });
      enterRoom(result);
    } catch (error) {
      Studio.toast(error.message, "error");
    } finally {
      state.busy = false;
    }
  }

  function enterRoom(result) {
    state.room = result.room;
    state.member = result.member;
    state.token = result.token;
    state.ice = result.ice || state.ice;
    state.transport = result.room.transport || state.transport;
    state.cursor = Number(result.room.seq) || 0;
    state.remoteStreams.clear();
    render();
    subscribe();
    startHeartbeat();
  }

  function resetRoom() {
    stopCall();
    if (state.unsubscribe) {
      state.unsubscribe.close();
      state.unsubscribe = null;
    }
    if (state.heartbeat) {
      clearInterval(state.heartbeat);
      state.heartbeat = 0;
    }
    state.room = null;
    state.member = null;
    state.token = "";
    state.cursor = 0;
    state.chatDraft = "";
    state.remoteStreams.clear();
    void loadTeam();
  }

  async function leaveRoom() {
    if (!state.room || !state.member) return;
    try {
      await api(roomUrl("/leave"), {
        body: { member: state.member.id, token: state.token },
      });
    } catch (error) {
      /* leaving locally is still correct when the room expired */
    }
    resetRoom();
  }

  async function closeRoom() {
    const ok = await Studio.confirm({
      title: "Close this room?",
      message: "Every member is disconnected and the room is removed.",
      confirmLabel: "Close room", danger: true,
    });
    if (!ok) return;
    try {
      await api(roomUrl("/close"), {
        body: { member: state.member.id, token: state.token },
      });
    } catch (error) {
      Studio.toast(error.message, "error");
    }
    resetRoom();
  }

  async function sendChat(text) {
    try {
      await api(roomUrl("/chat"), {
        body: { member: state.member.id, token: state.token, text },
      });
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  /* -- signalling ---------------------------------------------------------- */
  function subscribe() {
    if (state.unsubscribe) state.unsubscribe.close();
    const path = () => roomUrl("/events")
      + `?after=${state.cursor}&member=${encodeURIComponent(state.member.id)}`
      + `&token=${encodeURIComponent(state.token)}`;
    state.unsubscribe = api.subscribe(path, handleEvent, connected => {
      if (!connected) status("Connection lost; reconnecting…", "warning");
      else status(state.room ? state.room.name : "Connected");
    });
  }

  function startHeartbeat() {
    if (state.heartbeat) clearInterval(state.heartbeat);
    state.heartbeat = setInterval(() => void heartbeat(), 20000);
    void heartbeat();
  }

  async function heartbeat() {
    if (!state.room || !state.member) return;
    try {
      await api(roomUrl("/heartbeat"), {
        body: {
          member: state.member.id,
          token: state.token,
          media: state.media,
        },
      });
    } catch (error) {
      /* the event stream reports a dead room */
    }
  }

  function handleEvent(event) {
    if (!event || !event.type) return;
    if (event.seq && event.seq <= state.cursor) return;
    if (event.seq) state.cursor = event.seq;
    if (event.type === "member_joined") {
      if (!state.room.members.some(item => item.id === event.member.id)) {
        state.room.members.push(event.member);
      }
      render();
      if (hasLocalMedia()) void offerTo(event.member.id);
    } else if (event.type === "member_left") {
      state.room.members = state.room.members.filter(item => item.id !== event.member.id);
      closePeer(event.member.id);
      render();
    } else if (event.type === "chat") {
      state.room.messages = [...(state.room.messages || []), event.message].slice(-100);
      // Append instead of rebuilding the room: a re-render replaces every video
      // element while a call is live.
      const chat = document.querySelector("#ide-team-body .team-chat");
      if (chat) {
        chat.append(h("p", {},
          h("strong", { text: `${event.message.display_name}: ` }),
          h("span", { text: event.message.text })));
        chat.scrollTop = chat.scrollHeight;
      } else {
        render();
      }
    } else if (event.type === "media") {
      const member = state.room.members.find(item => item.id === event.member.id);
      if (member) member.media = { ...member.media, ...(event.member.media || {}) };
      render();
    } else if (event.type === "signal") {
      void handleSignal(event.signal).catch(error => {
        Studio.toast(`Call signalling failed: ${error.message}`, "error");
      });
    } else if (event.type === "room_closed") {
      Studio.toast("The room was closed by its owner.", "info");
      resetRoom();
    }
  }

  function hasLocalMedia() {
    return Boolean((state.local && state.local.getTracks().some(track => track.readyState === "live"))
      || (state.screen && state.screen.getTracks().some(track => track.readyState === "live")));
  }

  function iceServers() {
    return (state.ice && state.ice.ice_servers)
      || (state.team && state.team.ice_servers) || [];
  }

  function ensurePeer(peerId) {
    let peer = state.peers.get(peerId);
    if (peer) return peer;
    const policy = state.ice && state.ice.ice_transport_policy;
    peer = new RTCPeerConnection({
      iceServers: iceServers(),
      ...(policy ? { iceTransportPolicy: policy } : {}),
    });
    state.peers.set(peerId, peer);
    state.candidates.set(peerId, []);
    if (!state.peerRetries.has(peerId)) state.peerRetries.set(peerId, 0);
    for (const stream of [state.local, state.screen]) {
      if (!stream) continue;
      for (const track of stream.getTracks()) {
        if (track.readyState === "live") peer.addTrack(track, stream);
      }
    }
    peer.onicecandidate = event => {
      if (!event.candidate) return;
      void signal({ kind: "ice", to: peerId, candidate: event.candidate.toJSON() });
    };
    peer.ontrack = event => {
      const stream = event.streams[0] || new MediaStream([event.track]);
      state.remoteStreams.set(peerId, stream);
      const tile = [...document.querySelectorAll("#ide-team-body .team-video video")]
        .find(video => video.dataset.peer === peerId);
      if (tile) tile.srcObject = stream;
      render();
    };
    peer.onconnectionstatechange = () => {
      if (peer.connectionState === "connected") {
        state.peerRetries.set(peerId, 0);
      }
      if (["failed", "disconnected", "closed"].includes(peer.connectionState)) {
        if (peer.connectionState === "failed") {
          const retries = state.peerRetries.get(peerId) || 0;
          closePeer(peerId);
          if (retries < 1 && hasLocalMedia()) {
            state.peerRetries.set(peerId, retries + 1);
            void offerTo(peerId);
          } else {
            status("Call connection failed; toggle the media again to retry", "danger");
          }
        }
        render();
      }
    };
    return peer;
  }

  async function offerTo(peerId) {
    if (!peerId || peerId === (state.member && state.member.id)) return;
    try {
      const peer = ensurePeer(peerId);
      const offer = await peer.createOffer();
      await peer.setLocalDescription(offer);
      await signal({
        kind: "offer", to: peerId, sdp: offer.sdp,
        audio: state.media.audio, video: state.media.video, screen: state.media.screen,
      });
    } catch (error) {
      Studio.toast(`Could not start the call: ${error.message}`, "error");
    }
  }

  async function handleSignal(signal) {
    if (!signal || signal.from === (state.member && state.member.id)) return;
    if (signal.to && signal.to !== state.member.id) return;
    const peerId = signal.from;
    if (signal.kind === "bye") {
      closePeer(peerId);
      return;
    }
    if (signal.kind === "ice" || signal.kind === "candidate") {
      const peer = state.peers.get(peerId);
      const candidate = signal.candidate;
      if (!peer || !candidate) return;
      if (!peer.remoteDescription) {
        state.candidates.get(peerId).push(candidate);
        return;
      }
      try {
        await peer.addIceCandidate(candidate);
      } catch (error) {
        /* a candidate that arrives too late is harmless */
      }
      return;
    }
    if (signal.kind === "offer") {
      const peer = ensurePeer(peerId);
      await peer.setRemoteDescription({ type: "offer", sdp: signal.sdp });
      for (const candidate of state.candidates.get(peerId) || []) {
        try {
          await peer.addIceCandidate(candidate);
        } catch (error) {
          /* ignore stale candidates */
        }
      }
      state.candidates.set(peerId, []);
      const answer = await peer.createAnswer();
      await peer.setLocalDescription(answer);
      await signal({
        kind: "answer", to: peerId, sdp: answer.sdp,
        audio: state.media.audio, video: state.media.video, screen: state.media.screen,
      });
    } else if (signal.kind === "answer") {
      const peer = state.peers.get(peerId);
      if (peer) await peer.setRemoteDescription({ type: "answer", sdp: signal.sdp });
    }
  }

  async function signal(payload) {
    if (!state.room || !state.member) return;
    try {
      await api(roomUrl("/signal"), {
        body: { member: state.member.id, token: state.token, ...payload },
      });
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  function closePeer(peerId) {
    const peer = state.peers.get(peerId);
    if (peer) {
      try {
        peer.close();
      } catch (error) {
        /* already closed */
      }
      state.peers.delete(peerId);
    }
    state.candidates.delete(peerId);
    state.remoteStreams.delete(peerId);
  }

  function stopCall() {
    for (const peerId of [...state.peers.keys()]) closePeer(peerId);
    state.peerRetries.clear();
    for (const stream of [state.local, state.screen]) {
      if (!stream) continue;
      for (const track of stream.getTracks()) {
        try { track.stop(); } catch (error) { /* already stopped */ }
      }
    }
    state.local = null;
    state.screen = null;
    state.media = { audio: false, video: false, screen: false };
  }

  async function restartPeers() {
    for (const peerId of [...state.peers.keys()]) closePeer(peerId);
    state.peerRetries.clear();
    if (!hasLocalMedia()) return;
    for (const member of state.room.members) {
      if (member.id !== state.member.id) await offerTo(member.id);
    }
  }

  async function addTracks(kind) {
    if (kind === "screen") {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: true });
      state.screen = stream;
      const track = stream.getVideoTracks()[0];
      if (track) track.addEventListener("ended", () => void stopScreen());
      return;
    }
    const constraints = kind === "audio" ? { audio: true } : { video: true };
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    state.local = state.local || new MediaStream();
    for (const track of stream.getTracks()) state.local.addTrack(track);
  }

  function setTrackEnabled(kind, enabled) {
    for (const stream of [state.local, state.screen]) {
      if (!stream) continue;
      for (const track of stream.getTracks()) {
        if (track.kind === kind) track.enabled = enabled;
      }
    }
  }

  async function toggleMedia(kind) {
    if (!state.room) return;
    if (kind === "screen" && state.media.screen) {
      await stopScreen();
      return;
    }
    if (state.media[kind]) {
      state.media[kind] = false;
      setTrackEnabled(kind === "audio" ? "audio" : "video", false);
      await heartbeat();
      render();
      return;
    }
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("This browser does not expose camera or microphone access");
      }
      const already = (kind === "audio" && state.local
        && state.local.getAudioTracks().length)
        || (kind === "video" && state.local
          && state.local.getVideoTracks().length);
      if (!already) await addTracks(kind);
      state.media[kind] = true;
      setTrackEnabled(kind === "audio" ? "audio" : "video", true);
      await heartbeat();
      render();
      await restartPeers();
    } catch (error) {
      Studio.toast(`Could not start the ${kind}: ${error.message}`, "error");
    }
  }

  async function stopScreen() {
    if (state.screen) {
      for (const track of state.screen.getTracks()) {
        try { track.stop(); } catch (error) { /* already stopped */ }
      }
    }
    state.screen = null;
    state.media.screen = false;
    await heartbeat();
    render();
    await restartPeers();
  }

  async function launchRemote(kind) {
    const label = kind === "vnc" ? "VNC" : "RDP";
    const host = await Studio.prompt({
      title: `Open a ${label} desktop`,
      label: `${label} host (host or host:port)`,
      placeholder: kind === "vnc" ? "192.168.1.20:5900" : "192.168.1.20:3389",
      confirmLabel: `Launch ${label} viewer`,
    });
    if (!host) return;
    let hostname = String(host).trim();
    let port = kind === "vnc" ? 5900 : 3389;
    const match = /^(.*?):(\d+)$/.exec(hostname);
    if (match) {
      hostname = match[1];
      port = Number(match[2]);
    }
    try {
      const result = await api("/api/team/remote/launch", {
        body: { kind, host: hostname, port },
      });
      Studio.toast(`Launched ${result.remote.command}.`, "success");
    } catch (error) {
      Studio.toast(error.message, "error");
    }
  }

  /* -- lifecycle ----------------------------------------------------------- */
  function mount() {
    if (state.mounted) return;
    state.mounted = true;
    void loadTeam();
  }

  function activate() {
    state.active = true;
    if (!state.mounted) mount();
    else void loadTeam();
    if (state.room && !state.unsubscribe) subscribe();
    if (state.room && !state.heartbeat) startHeartbeat();
  }

  function deactivate() {
    state.active = false;
    // A call keeps running while the panel is hidden; Leave ends it explicitly.
  }

  Studio.teamPanel = {
    mount,
    activate,
    deactivate,
    render,
    leave: leaveRoom,
    get room() { return state.room; },
  };
})();
