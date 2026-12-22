"use strict";

/* Swarm state and the agent card shared by Chat (and available to the IDE).
   A state object is plain data so it can be saved with a conversation:
   { agents, meta, reviews, messages, memory }.  Events from the server are
   applied incrementally; snapshots replace the whole picture while keeping
   the live text accumulated from agent deltas. */
(function () {
  const Studio = window.Studio;
  const { h } = Studio;

  function create(extra) {
    return {
      agents: [], meta: { ...(extra || {}) }, reviews: [], messages: [], memory: [],
      todos: [], graph: { nodes: [], edges: [], counts: {}, frontier: [], criteria: [] },
      trace: {}, traceAgents: [], timeline: [], criteria: [], progress: {},
    };
  }

  function timelineEntries(value) {
    if (Array.isArray(value)) return value;
    if (value && Array.isArray(value.entries)) return value.entries;
    return [];
  }

  function applyMission(swarm, source) {
    if (!source || typeof source !== "object") return;
    if (source.todos && Array.isArray(source.todos.steps)) {
      swarm.todos = source.todos.steps;
      if (source.todos.progress && typeof source.todos.progress === "object") {
        swarm.progress = source.todos.progress;
      }
    }
    if (source.progress && typeof source.progress === "object") swarm.progress = source.progress;
    if (source.graph && typeof source.graph === "object") {
      swarm.graph = source.graph;
      if (Array.isArray(source.graph.criteria)) swarm.criteria = source.graph.criteria;
    }
    if (Array.isArray(source.criteria)) swarm.criteria = source.criteria;
    if (source.timeline !== undefined) swarm.timeline = timelineEntries(source.timeline);
    if (Array.isArray(source.trace_agents)) swarm.traceAgents = source.trace_agents;
    if (source.trace && typeof source.trace === "object") swarm.trace = source.trace;
    if (source.mission && typeof source.mission === "object" && source.mission.report) {
      swarm.meta.missionReport = String(source.mission.report).slice(0, 6000);
    }
  }

  function normalize(value) {
    const swarm = value && typeof value === "object" ? value : {};
    if (!Array.isArray(swarm.agents)) swarm.agents = [];
    if (!Array.isArray(swarm.reviews)) swarm.reviews = [];
    if (!Array.isArray(swarm.messages)) swarm.messages = [];
    if (!Array.isArray(swarm.memory)) swarm.memory = [];
    if (!Array.isArray(swarm.todos)) {
      /* A saved swarm card persists a bounded mission object ({steps, total,
         done, counts}); an older live card may still hold the step array. */
      const stored = swarm.todos;
      if (stored && typeof stored === "object" && Array.isArray(stored.steps)) {
        swarm.todos = stored.steps;
        if (!swarm.progress || typeof swarm.progress !== "object"
            || !Object.keys(swarm.progress).length) {
          swarm.progress = {
            ...(stored.progress && typeof stored.progress === "object"
              ? stored.progress : {}),
            ...(stored.total !== undefined ? { total: stored.total } : {}),
            ...(stored.done !== undefined ? { done: stored.done } : {}),
            ...(stored.counts && typeof stored.counts === "object"
              ? { counts: stored.counts } : {}),
          };
        }
      } else {
        swarm.todos = [];
      }
    }
    if (!swarm.graph || typeof swarm.graph !== "object") {
      swarm.graph = { nodes: [], edges: [], counts: {}, frontier: [], criteria: [] };
    }
    if (!Array.isArray(swarm.graph.nodes)) swarm.graph.nodes = [];
    if (!Array.isArray(swarm.graph.edges)) swarm.graph.edges = [];
    if (!swarm.graph.counts || typeof swarm.graph.counts !== "object") swarm.graph.counts = {};
    if (!swarm.trace || typeof swarm.trace !== "object") swarm.trace = {};
    if (!Array.isArray(swarm.traceAgents)) {
      swarm.traceAgents = Array.isArray(swarm.trace_agents) ? swarm.trace_agents : [];
    }
    if (!Array.isArray(swarm.timeline)) swarm.timeline = timelineEntries(swarm.timeline);
    if (!Array.isArray(swarm.criteria)) swarm.criteria = [];
    if (!swarm.progress || typeof swarm.progress !== "object") swarm.progress = {};
    if (!swarm.meta || typeof swarm.meta !== "object") swarm.meta = {};
    if (swarm.meta.tools !== undefined && !Array.isArray(swarm.meta.tools)) {
      delete swarm.meta.tools;
    }
    return swarm;
  }

  function agentId(agent) {
    return agent ? agent.agent || agent.id || "" : "";
  }

  function findAgent(swarm, id) {
    return swarm.agents.find(agent => agentId(agent) === id);
  }

  /* Group members into two-level teams.  ``lead`` is a grouping key, never a
     dependency edge; an agent that leads anyone is rendered once as its team's
     header, independent agents form the root group, duplicate ids are dropped
     and a lead cycle is broken at the agent that closes it. */
  function teamGroups(agents) {
    const list = [];
    const byId = new Map();
    for (const agent of Array.isArray(agents) ? agents : []) {
      if (!agent) continue;
      const id = agentId(agent);
      if (id && byId.has(id)) continue;
      if (id) byId.set(id, agent);
      list.push(agent);
    }
    const directLead = agent => {
      const id = String(agent.lead || agent.team_lead || agent.parent || "");
      return id && id !== agentId(agent) && byId.has(id) ? id : "";
    };
    // Mark every member whose lead chain loops back on itself as a root.  The
    // panel renders a hierarchy one level deep, so a cycle must not duplicate.
    const cyclic = new Set();
    for (const agent of list) {
      const seen = new Set([agentId(agent)]);
      let lead = directLead(agent);
      while (lead) {
        if (seen.has(lead)) {
          if (lead === agentId(agent)) cyclic.add(agentId(agent));
          break;
        }
        seen.add(lead);
        lead = directLead(byId.get(lead));
      }
    }
    const leadOf = agent => cyclic.has(agentId(agent)) ? "" : directLead(agent);
    const leadIds = new Set();
    for (const agent of list) {
      const lead = leadOf(agent);
      if (lead) leadIds.add(lead);
    }
    const groups = new Map();
    const ensure = key => {
      if (!groups.has(key)) groups.set(key, []);
      return groups.get(key);
    };
    for (const agent of list) {
      const id = agentId(agent);
      if (id && leadIds.has(id)) {
        ensure(id);  // a lead is its team's header, never a member of another team
        continue;
      }
      ensure(leadOf(agent)).push(agent);
    }
    return [...groups].map(([leadId, members]) => ({
      leadId, lead: leadId ? byId.get(leadId) : null, agents: members,
    }));
  }

  function agentState(agent) {
    if (agent && agent.status) return String(agent.status);
    if (agent && agent.ok === false) return "failed";
    if (agent && agent.ok) return "done";
    return "queued";
  }

  const AGENT_DONE = new Set(["done", "failed", "cancelled"]);
  const FINISHED_STATUSES = new Set(["completed", "failed", "cancelled"]);
  const MESSAGE_IDS = new WeakMap();
  const REVIEW_KEYS = new WeakMap();

  function messageIdSet(list) {
    let ids = MESSAGE_IDS.get(list);
    if (!ids) {
      ids = new Set();
      for (const item of list) if (item && item.id) ids.add(item.id);
      MESSAGE_IDS.set(list, ids);
    }
    return ids;
  }

  function reviewKey(item) {
    const tag = value => `${typeof value}:${String(value)}`;
    return `${tag(item.reviewer)}|${tag(item.target)}|${tag(item.round)}`;
  }

  function reviewKeySet(list) {
    let keys = REVIEW_KEYS.get(list);
    if (!keys) {
      keys = new Set();
      for (const item of list) if (item) keys.add(reviewKey(item));
      REVIEW_KEYS.set(list, keys);
    }
    return keys;
  }

  function appendTail(text, chunk, limit) {
    const addition = String(chunk || "");
    if (!addition) return text || "";
    const next = `${text || ""}${addition}`;
    return next.length > limit ? next.slice(-limit) : next;
  }

  function outcome(meta, entryOk, agents) {
    const state = meta && typeof meta === "object" ? meta : {};
    const list = Array.isArray(agents) ? agents : [];
    let finishedCount = 0;
    let agentFailed = 0;
    for (const agent of list) {
      const value = agentState(agent);
      if (AGENT_DONE.has(value)) finishedCount += 1;
      if (value === "failed") agentFailed += 1;
    }
    return {
      finished: Boolean(state.finished) || FINISHED_STATUSES.has(state.status),
      finishedCount,
      agentFailed,
      cancelled: state.status === "cancelled" || state.cancelled === true,
      failed: state.ok === false || entryOk === false,
      timedOut: Boolean(state.timedOut),
      assembled: Boolean(state.assembled),
    };
  }

  function compactChars(value) {
    const number = Number(value) || 0;
    if (number >= 1000000) return `${(number / 1000000).toFixed(1)}M`;
    if (number >= 1000) return `${Math.round(number / 1000)}k`;
    return String(number);
  }

  function phaseLabel(phase) {
    return {
      planning: "Planning", work: "Working", review: "Reviewing",
      revise: "Revising", synthesis: "Synthesizing", stop: "Stopping",
    }[phase] || "Working";
  }

  function statusLabel(status) {
    if (status === "done") return "Done";
    if (status === "failed") return "Failed";
    if (status === "cancelled") return "Stopped";
    if (status === "reviewing") return "Reviewing";
    if (status === "revising") return "Revising";
    if (["running", "thinking", "writing", "tool"].includes(status)) return "Working";
    return "Queued";
  }

  function oneLine(value, limit) {
    const line = String(value === null || value === undefined ? "" : value)
      .replace(/\s+/g, " ").trim();
    return line.length > limit ? `${line.slice(0, limit - 1)}…` : line;
  }

  function liveAgentText(value) {
    const text = String(value || "");
    const trimmed = text.trimStart();
    /* Members usually stream a JSON action before they call a tool.  Showing
       partial JSON is noise; the final output arrives when the turn ends. */
    if (trimmed.startsWith("{") || trimmed.startsWith("```")) {
      return "Preparing a tool call…";
    }
    return text.slice(-4000);
  }

  function elapsedSeconds(meta, active) {
    if (Number(meta.elapsed) > 0) return Number(meta.elapsed);
    const started = Number(meta.startedAt) || 0;
    return active && started ? Math.max(0, (Date.now() - started) / 1000) : 0;
  }

  function setAgents(swarm, list) {
    const prior = new Map();
    for (const agent of swarm.agents) prior.set(agentId(agent), agent);
    swarm.agents = [];
    for (const item of Array.isArray(list) ? list : []) {
      if (!item || typeof item !== "object") continue;
      const id = agentId(item);
      if (!id) continue;
      const old = prior.get(id) || {};
      swarm.agents.push({ ...old, ...item, agent: id, text: item.text || old.text || "" });
    }
  }

  function ensureAgent(swarm, event) {
    const id = String(event.agent || "leader");
    let agent = findAgent(swarm, id);
    if (!agent) {
      agent = { agent: id, label: event.label || id, task: event.task || "",
        lead: event.lead || "", status: "queued" };
      swarm.agents.push(agent);
    }
    if (event.lead) agent.lead = event.lead;
    return agent;
  }

  function applySnapshot(value, snapshot) {
    if (!snapshot || typeof snapshot !== "object") return value;
    const swarm = normalize(value);
    setAgents(swarm, snapshot.agents || []);
    if (Array.isArray(snapshot.reviews)) swarm.reviews = snapshot.reviews;
    if (Array.isArray(snapshot.messages)) swarm.messages = snapshot.messages;
    if (Array.isArray(snapshot.blackboard)) swarm.memory = snapshot.blackboard;
    applyMission(swarm, snapshot);
    const meta = swarm.meta;
    if (snapshot.id) meta.id = snapshot.id;
    if (snapshot.strategy) meta.strategy = snapshot.strategy;
    if (snapshot.round !== undefined) meta.round = snapshot.round;
    if (snapshot.requested_rounds !== undefined) meta.rounds = snapshot.requested_rounds;
    if (snapshot.phase) meta.phase = snapshot.phase;
    if (snapshot.leader_model) meta.leader = snapshot.leader_model;
    if (snapshot.model) meta.model = snapshot.model;
    if (snapshot.status) meta.status = snapshot.status;
    if (snapshot.reason) meta.leaderNote = snapshot.reason;
    if (snapshot.started !== undefined && snapshot.started !== null) {
      const started = Number(snapshot.started);
      if (Number.isFinite(started) && started > 0) {
        meta.startedAt = started < 1e12 ? started * 1000 : started;
      }
    }
    if (snapshot.context && typeof snapshot.context === "object") meta.context = snapshot.context;
    if (snapshot.cache && typeof snapshot.cache === "object") meta.cache = snapshot.cache;
    if (snapshot.timed_out) meta.timedOut = true;
    if (snapshot.warnings && Array.isArray(snapshot.warnings)
        && snapshot.warnings.length) meta.warnings = snapshot.warnings;
    if (Array.isArray(snapshot.changed_files)) {
      meta.changedFiles = snapshot.changed_files.slice(0, 20);
    }
    meta.messageCount = Math.max(swarm.messages.length, Number(meta.messageCount) || 0);
    meta.reviewCount = Math.max(swarm.reviews.length, Number(meta.reviewCount) || 0);
    meta.memoryCount = Math.max(swarm.memory.length, Number(meta.memoryCount) || 0);
    return swarm;
  }

  function applyEvent(value, event) {
    if (!event || typeof event !== "object") return value;
    const swarm = normalize(value);
    const meta = swarm.meta;
    switch (event.type) {
      case "swarm_start": {
        if (event.swarm) meta.id = event.swarm;
        if (!meta.startedAt) meta.startedAt = Date.now();
        if (event.strategy) meta.strategy = event.strategy;
        if (event.leader) meta.leader = event.leader;
        if (event.model) meta.model = event.model;
        if (event.requested_rounds !== undefined) meta.rounds = event.requested_rounds;
        if (Array.isArray(event.tools)) meta.tools = event.tools;
        meta.phase = "planning";
        meta.status = "planning";
        if (Array.isArray(event.agents) && event.agents.length) setAgents(swarm, event.agents);
        break;
      }
      case "swarm_plan": {
        setAgents(swarm, event.agents || []);
        if (event.strategy) meta.strategy = event.strategy;
        if (event.rounds !== undefined) meta.rounds = event.rounds;
        if (Array.isArray(event.success_criteria)) meta.criteria = event.success_criteria;
        if (event.notes) meta.leaderNote = event.notes;
        applyMission(swarm, event);
        meta.phase = "work";
        break;
      }
      case "swarm_mission": {
        applyMission(swarm, event);
        if (!meta.leaderNote && event.message) meta.leaderNote = event.message;
        if (event.round !== undefined) meta.round = event.round;
        break;
      }
      case "swarm_leader": {
        if (event.text || event.message) meta.leaderNote = event.text || event.message;
        if (Array.isArray(event.gaps)) meta.gaps = event.gaps;
        if (event.phase) meta.phase = event.phase;
        break;
      }
      case "swarm_context": {
        if (event.context && typeof event.context === "object") meta.context = event.context;
        if (event.agent) {
          const agent = ensureAgent(swarm, event);
          const pool = event.context && event.context.agents;
          agent.contextGranted = pool && Number.isFinite(pool[event.agent]) ? pool[event.agent] : 0;
        }
        break;
      }
      case "swarm_round": {
        if (event.round !== undefined) meta.round = event.round;
        if (event.phase && event.phase !== "stop") meta.phase = event.phase;
        break;
      }
      case "swarm_verify": {
        meta.phase = "verify";
        if (event.message) meta.leaderNote = event.message;
        if (!Array.isArray(meta.verification)) meta.verification = [];
        meta.verification.push({ command: event.command, kind: event.check_kind,
          ok: event.ok !== false, output: event.output || "" });
        if (meta.verification.length > 12) meta.verification.shift();
        break;
      }
      case "swarm_conflict": {
        if (!Array.isArray(meta.conflicts)) meta.conflicts = [];
        meta.conflicts.push({ path: event.path, first: event.first, second: event.second });
        if (event.message) meta.leaderNote = event.message;
        break;
      }
      case "swarm_agent_start": {
        const agent = ensureAgent(swarm, event);
        agent.label = event.label || agent.label;
        agent.role = event.role || agent.role;
        agent.task = event.task || agent.task;
        agent.version = event.version || agent.version;
        agent.status = event.phase === "review" ? "reviewing"
          : event.phase === "revise" ? "revising" : "running";
        agent.note = event.message || "";
        agent.text = "";  // a new phase starts a new live stream
        if (event.phase) meta.phase = event.phase;
        if (event.round !== undefined) meta.round = event.round;
        break;
      }
      case "swarm_agent_step":
      case "swarm_agent_status": {
        const agent = ensureAgent(swarm, event);
        agent.status = event.phase === "review" ? "reviewing"
          : event.phase === "revise" ? "revising" : "thinking";
        agent.note = event.message || agent.note || "";
        break;
      }
      case "swarm_agent_plan": {
        const agent = ensureAgent(swarm, event);
        if (Array.isArray(event.plan)) agent.plan = event.plan;
        if (event.version !== undefined) agent.planVersion = event.version;
        agent.status = event.phase === "review" ? "reviewing"
          : event.phase === "revise" ? "revising" : "thinking";
        agent.note = event.message || agent.note || "";
        break;
      }
      case "swarm_agent_delta": {
        const agent = ensureAgent(swarm, event);
        agent.status = event.phase === "review" ? "reviewing"
          : event.phase === "revise" ? "revising" : "writing";
        agent.text = appendTail(agent.text, event.text, 8000);
        break;
      }
      case "swarm_agent_tool": {
        const agent = ensureAgent(swarm, event);
        agent.status = "tool";
        agent.lastTool = event.tool || "";
        agent.note = event.message || "";
        break;
      }
      case "swarm_agent_end": {
        const agent = ensureAgent(swarm, event);
        agent.status = event.status || (event.ok ? "done" : "failed");
        if (event.output) agent.output = event.output;
        if (event.summary) agent.note = event.summary;
        agent.error = event.error || "";
        if (event.elapsed !== undefined) agent.elapsed = event.elapsed;
        if (event.score !== undefined) agent.score = event.score;
        if (event.version !== undefined) agent.version = event.version;
        if (event.steps !== undefined) agent.steps = event.steps;
        if (event.usage) agent.usage = event.usage;
        if (event.phase) meta.phase = event.phase;
        break;
      }
      case "swarm_review": {
        const keys = reviewKeySet(swarm.reviews);
        const key = reviewKey(event);
        if (!keys.has(key)) {
          keys.add(key);
          swarm.reviews.push({
            round: event.round, reviewer: event.reviewer, target: event.target,
            score: event.score, issues: event.issues || [], summary: "",
          });
        }
        meta.reviewCount = Math.max(meta.reviewCount || 0, swarm.reviews.length);
        break;
      }
      case "swarm_message": {
        let seen = false;
        if (event.message_id) {
          const ids = messageIdSet(swarm.messages);
          seen = ids.has(event.message_id);
          if (!seen) ids.add(event.message_id);
        }
        if (!seen) {
          swarm.messages.push({
            id: event.message_id, from: event.from, to: event.to,
            kind: event.message_kind || "message", text: event.text || "", round: event.round || 0,
          });
        }
        meta.messageCount = Math.max(meta.messageCount || 0, swarm.messages.length);
        break;
      }
      case "swarm_memory": {
        if (event.action === "delete") {
          swarm.memory = swarm.memory.filter(item => item.key !== event.key);
        } else if (event.key) {
          const existing = swarm.memory.find(item => item.key === event.key);
          if (existing) existing.version = event.version;
          else swarm.memory.push({ key: event.key, version: event.version });
        }
        meta.memoryCount = swarm.memory.length;
        break;
      }
      case "swarm_end": {
        meta.finished = true;
        meta.ok = event.ok !== false;
        meta.status = event.status || (meta.ok ? "completed" : "failed");
        meta.phase = "synthesis";
        if (event.elapsed !== undefined) meta.elapsed = event.elapsed;
        else if (meta.startedAt) meta.elapsed = Math.max(0, (Date.now() - meta.startedAt) / 1000);
        if (Array.isArray(event.agents) && event.agents.length) setAgents(swarm, event.agents);
        if (event.output) meta.final = event.output;
        if (event.summary) meta.summary = event.summary;
        if (Array.isArray(event.success_criteria)) meta.criteria = event.success_criteria;
        if (Array.isArray(event.unmet_criteria)) meta.unmetCriteria = event.unmet_criteria;
        if (event.messages !== undefined) meta.messageCount = event.messages;
        if (event.reviews !== undefined) meta.reviewCount = event.reviews;
        if (event.blackboard !== undefined) meta.memoryCount = event.blackboard;
        if (Array.isArray(event.changed_files)) meta.changedFiles = event.changed_files.slice(0, 20);
        if (Array.isArray(event.verification)) meta.verification = event.verification;
        if (Array.isArray(event.conflicts)) meta.conflicts = event.conflicts;
        applyMission(swarm, event);
        if (event.cache && typeof event.cache === "object") meta.cache = event.cache;
        if (event.timed_out) meta.timedOut = true;
        if (event.assembled) meta.assembled = true;
        if (event.error) meta.error = event.error;
        break;
      }
      default:
        break;
    }
    return swarm;
  }

  /* A client-side stop closes every agent that has not reached a terminal
     state, so the kept card does not keep showing Working or a live counter. */
  function markStopped(value) {
    const swarm = normalize(value);
    const meta = swarm.meta;
    meta.finished = true;
    if (meta.status !== "failed") meta.status = "cancelled";
    for (const agent of swarm.agents) {
      if (!agent) continue;
      const state = agentState(agent);
      if (state !== "done" && state !== "failed" && state !== "cancelled") {
        agent.status = "cancelled";
      }
    }
    return swarm;
  }

  function finish(value, summary) {
    const swarm = normalize(value);
    const meta = swarm.meta;
    meta.finished = true;
    if (!summary || typeof summary !== "object") return swarm;
    if (Array.isArray(summary.agents) && summary.agents.length) setAgents(swarm, summary.agents);
    if (Array.isArray(summary.reviews)) swarm.reviews = summary.reviews;
    if (Array.isArray(summary.memory)) swarm.memory = summary.memory;
    meta.ok = summary.ok !== false;
    meta.status = summary.status || (meta.ok ? "completed" : "failed");
    if (summary.strategy) meta.strategy = summary.strategy;
    if (summary.round !== undefined) meta.round = summary.round;
    if (summary.rounds !== undefined) meta.rounds = summary.rounds;
    if (summary.leader) meta.leader = summary.leader;
    if (summary.summary) meta.summary = summary.summary;
    if (Array.isArray(summary.success_criteria)) meta.criteria = summary.success_criteria;
    if (Array.isArray(summary.unmet_criteria)) meta.unmetCriteria = summary.unmet_criteria;
    if (Array.isArray(summary.gaps)) meta.gaps = summary.gaps;
    if (summary.elapsed !== undefined) meta.elapsed = summary.elapsed;
    else if (meta.startedAt) meta.elapsed = Math.max(0, (Date.now() - meta.startedAt) / 1000);
    if (summary.usage) meta.usage = summary.usage;
    if (summary.timed_out) meta.timedOut = true;
    if (summary.assembled) meta.assembled = true;
    if (Array.isArray(summary.warnings) && summary.warnings.length) meta.warnings = summary.warnings;
    if (Array.isArray(summary.tools)) meta.tools = summary.tools.slice(0, 24).map(String);
    if (Array.isArray(summary.changed_files)) meta.changedFiles = summary.changed_files.slice(0, 20);
    applyMission(swarm, summary);
    if (summary.messages !== undefined) meta.messageCount = summary.messages;
    if (summary.review_count !== undefined) meta.reviewCount = summary.review_count;
    if (summary.memory_count !== undefined) meta.memoryCount = summary.memory_count;
    if (summary.context && typeof summary.context === "object") meta.context = summary.context;
    if (summary.cache && typeof summary.cache === "object") meta.cache = summary.cache;
    meta.messageCount = Math.max(swarm.messages.length, Number(meta.messageCount) || 0);
    meta.reviewCount = Math.max(swarm.reviews.length, Number(meta.reviewCount) || 0);
    meta.memoryCount = Math.max(swarm.memory.length, Number(meta.memoryCount) || 0);
    return swarm;
  }

  function detailsState(container) {
    const open = new Set();
    const closed = new Set();
    if (!container) return { open, closed };
    for (const details of container.querySelectorAll("details[data-swarm-key]")) {
      const key = details.getAttribute("data-swarm-key");
      if (!key) continue;
      if (details.open) open.add(key);
      else closed.add(key);
    }
    return { open, closed };
  }

  function missionStats(todos, progress) {
    const steps = Array.isArray(todos) ? todos : [];
    const state = progress && typeof progress === "object" ? progress : {};
    const counts = state.counts && typeof state.counts === "object" ? state.counts : {};
    const finite = value => value !== null && value !== undefined
      && Number.isFinite(Number(value));
    const total = finite(state.total) ? Number(state.total) : steps.length;
    const done = finite(state.done)
      ? Number(state.done) : steps.filter(step => step.status === "done").length;
    const frontier = Array.isArray(state.frontier) ? [...state.frontier] : [];
    let next = state.next && typeof state.next === "object" ? state.next : null;
    if (!next && steps.length) {
      const doneIds = new Set(steps.filter(step => step.status === "done")
        .map(step => step.id));
      const ready = steps.filter(step => ["pending", "active"].includes(step.status)
        && (Array.isArray(step.depends_on) ? step.depends_on : [])
          .every(dep => doneIds.has(dep)));
      const priority = step => step.priority !== null && step.priority !== undefined
        && Number.isFinite(Number(step.priority)) ? Number(step.priority) : 5;
      ready.sort((left, right) => priority(right) - priority(left));
      next = ready[0] || null;
      if (!frontier.length) frontier.push(...ready.map(step => step.id));
    }
    let owners = Array.isArray(state.owners) ? state.owners : [];
    if (!owners.length && steps.length) {
      const byOwner = new Map();
      for (const step of steps) {
        const owner = step.owner || "(unassigned)";
        const row = byOwner.get(owner) || { owner, total: 0, done: 0 };
        row.total += 1;
        if (step.status === "done") row.done += 1;
        byOwner.set(owner, row);
      }
      owners = [...byOwner.values()];
    }
    return {
      total,
      done,
      percent: finite(state.percent)
        ? Number(state.percent) : (total ? Math.round((done / total) * 100) : 0),
      active: Number(counts.active) || steps.filter(step => step.status === "active").length,
      blocked: Number(counts.blocked) || steps.filter(step => step.status === "blocked").length,
      pending: Number(counts.pending) || Math.max(0, total - done),
      frontier,
      next,
      owners,
    };
  }

  function missionProgress(todos, progress) {
    const stats = missionStats(todos, progress);
    if (!stats.total) return null;
    return h("div", { class: "swarm-mission-progress" },
      h("progress", { class: "swarm-progress", max: String(stats.total),
        value: String(stats.done),
        "aria-label": `Mission ${stats.done} of ${stats.total} steps done` }),
      h("span", { class: "muted tiny", text: `${stats.done}/${stats.total} · ${stats.percent}%` }),
      stats.active ? Studio.ui.badge(`${stats.active} active`, "running") : null,
      stats.blocked ? Studio.ui.badge(`${stats.blocked} blocked`, "failed") : null,
      ...stats.owners.slice(0, 4).map(owner => Studio.ui.badge(
        `${owner.owner === "(unassigned)" ? "open" : owner.owner} `
        + `${Number(owner.done) || 0}/${Number(owner.total) || 0}`,
        owner.done === owner.total ? "completed" : "muted")),
      stats.next
        ? h("span", { class: "muted tiny truncate",
          text: `Next: ${stats.next.text || stats.next.id || ""}` })
        : null);
  }

  function missionStepRow(step) {
    const state = ["pending", "active", "done", "blocked"].includes(step.status)
      ? step.status : "pending";
    const deps = Array.isArray(step.depends_on) ? step.depends_on : [];
    const priority = Number(step.priority) || 0;
    return h("div", { class: `swarm-mission-step ${state}` },
      h("span", { class: "swarm-mission-marker",
        text: state === "done" ? "✓" : state === "active" ? "▸" : state === "blocked" ? "!" : "○" }),
      h("span", { class: "grow" },
        h("span", { class: "swarm-mission-text", text: step.text || "" }),
        deps.length
          ? h("span", { class: "swarm-mission-detail", text: `after ${deps.join(", ")}` })
          : null,
        state === "blocked" && step.blocked_reason
          ? h("span", { class: "swarm-mission-detail swarm-mission-reason",
            text: `Blocked: ${step.blocked_reason}` }) : null,
        step.evidence
          ? h("span", { class: "swarm-mission-detail", text: `Evidence: ${step.evidence}` })
          : null),
      priority >= 7 ? Studio.ui.badge(`P${priority}`, "warning") : null,
      step.owner ? h("span", { class: "muted tiny", text: step.owner }) : null);
  }

  function missionRows(todos, progress, limit = 16) {
    const rows = h("div", { class: "swarm-mission" });
    for (const step of (Array.isArray(todos) ? todos : []).slice(0, limit)) {
      rows.append(missionStepRow(step));
    }
    return rows;
  }

  function criterionNodes(swarm) {
    const explicit = Array.isArray(swarm.criteria) ? swarm.criteria : [];
    const fromGraph = swarm.graph && Array.isArray(swarm.graph.nodes)
      ? swarm.graph.nodes.filter(node => node.kind === "criterion") : [];
    const byId = new Map();
    for (const node of [...explicit, ...fromGraph]) {
      if (node && typeof node === "object") {
        byId.set(node.id || node.label || JSON.stringify(node), node);
      }
    }
    return [...byId.values()];
  }

  function criteriaRows(criteria, fallback) {
    const list = h("ul", { class: "swarm-criteria" });
    const nodes = Array.isArray(criteria) ? criteria : [];
    if (nodes.length) {
      for (const node of nodes) {
        const state = node.status === "done" ? "done"
          : node.status === "blocked" ? "blocked" : "open";
        list.append(h("li", { class: `swarm-criterion ${state}` },
          h("span", { class: "swarm-criterion-marker",
            text: state === "done" ? "✓" : state === "blocked" ? "!" : "○" }),
          h("span", { class: "grow", text: node.label || "" }),
          Array.isArray(node.anchors) && node.anchors.length
            ? h("span", { class: "muted tiny", text: `${node.anchors.length} anchor`
              + (node.anchors.length === 1 ? "" : "s") }) : null));
      }
    } else {
      for (const item of (Array.isArray(fallback) ? fallback : [])) {
        list.append(h("li", { text: String(item) }));
      }
    }
    return list.children.length ? list : null;
  }

  function timelineRows(value, limit = 10) {
    const entries = timelineEntries(value);
    if (!entries.length) return null;
    const rows = h("div", { class: "swarm-timeline" });
    for (const entry of entries.slice(-limit)) {
      rows.append(h("div", { class: `swarm-timeline-entry ${entry.kind || "note"}` },
        h("span", { class: "swarm-timeline-kind", text: entry.kind || "note" }),
        h("span", { class: "grow", text: entry.text || "" }),
        entry.actor ? h("span", { class: "muted tiny", text: entry.actor }) : null,
        entry.at ? h("span", { class: "muted tiny", text: Studio.format.ago(entry.at) }) : null));
    }
    return rows;
  }

  function graphRows(nodes) {
    const rows = h("div", { class: "swarm-graph" });
    for (const node of (Array.isArray(nodes) ? nodes : [])) {
      const anchors = Array.isArray(node.anchors) ? node.anchors.length : 0;
      rows.append(h("div", { class: "swarm-graph-row" },
        h("span", { class: `swarm-graph-kind ${node.kind || "fact"}`,
          text: node.kind || "fact" }),
        h("span", { class: "grow truncate",
          text: `${node.label || node.id || ""}${node.text ? ` · ${oneLine(node.text, 120)}` : ""}` }),
        anchors
          ? h("span", { class: "muted tiny",
            text: `${anchors} anchor${anchors === 1 ? "" : "s"}` }) : null,
        node.author ? h("span", { class: "muted tiny", text: node.author }) : null,
        h("span", { class: "muted tiny", text: node.status || "" })));
    }
    return rows;
  }

  function render(container, value, options = {}) {
    const swarm = normalize(value);
    const meta = swarm.meta;
    const live = Boolean(options.live);
    const details = options.details || detailsState(container);
    const isOpen = (key, fallback) => (details.open.has(key)
      ? true : details.closed.has(key) ? false : fallback);
    const finished = Boolean(meta.finished)
      || ["completed", "failed", "cancelled"].includes(meta.status);
    const active = live && !finished;
    let failed = 0;
    let settled = 0;
    for (const agent of swarm.agents) {
      const value = agentState(agent);
      if (value === "failed") failed += 1;
      if (AGENT_DONE.has(value)) settled += 1;
    }
    const cancelled = meta.status === "cancelled";
    const ok = meta.ok !== false;
    const partial = failed > 0 && ok && finished;
    const elapsed = elapsedSeconds(meta, active);
    const duration = elapsed ? (Studio.format && Studio.format.duration
      ? Studio.format.duration(elapsed) : `${Math.round(elapsed)}s`) : "";
    const badgeText = active ? "Running"
      : cancelled ? "Stopped"
        : finished && !ok ? (failed ? "Finished with failures" : "Failed")
          : partial ? `Done · ${failed} failed`
            : finished ? "Done"
              : swarm.agents.length || meta.error ? "Stopped" : "Queued";
    const badgeTone = active ? "running"
      : cancelled ? "muted"
        : finished && !ok ? "failed"
          : partial ? "warning"
            : finished ? "completed" : "muted";
    const role = meta.strategy ? String(meta.strategy).replace(/_/g, " ") : "leader-planned";
    const cache = meta.cache && typeof meta.cache === "object" ? meta.cache : null;
    const cacheHits = cache ? Math.max(0, Number(cache.hits) || 0) : 0;
    const cacheSaved = cache ? Math.max(0, Number(cache.saved_seconds) || 0) : 0;
    const reuseHits = cache ? Math.max(0, Number(cache.reuse_hits) || 0) : 0;
    const reuseSaved = cache ? Math.max(0, Number(cache.reuse_saved_seconds) || 0) : 0;
    const hotHits = cache ? Math.max(0, Number(cache.hot_hits) || 0) : 0;
    const hotFiles = cache ? Math.max(0, Number(cache.hot_entries) || 0) : 0;
    const promptRate = cache ? Math.max(0, Math.min(1, Number(cache.prompt_cache_hit_rate) || 0)) : 0;
    const evidenceAnchors = cache ? Math.max(0, Number(cache.evidence_anchors) || 0) : 0;
    const contextEpisodes = cache ? Math.max(0, Number(cache.context_episodes) || 0) : 0;
    const todos = Array.isArray(swarm.todos) ? swarm.todos : [];
    const mission = missionStats(todos, swarm.progress);
    const todoDone = mission.done;
    const criteria = criterionNodes(swarm);
    let criteriaMet = 0;
    for (const node of criteria) if (node.status === "done") criteriaMet += 1;
    const criteriaCount = criteria.length
      || (Array.isArray(meta.criteria) ? meta.criteria.length : 0);
    const graphCounts = (swarm.graph && swarm.graph.counts) || {};
    const graphNodes = Number(graphCounts.nodes) || 0;
    const traceEntries = Math.max(0, Number(swarm.trace && swarm.trace.entries) || 0);
    const root = Studio.ui.render(container);
    const card = h("article", { class: `swarm-card${failed && !ok ? " failed" : ""}` });
    root.append(card);

    card.append(h("div", { class: "swarm-head" },
      Studio.icon("agents", "small"),
      active ? h("span", { class: "swarm-live", "aria-hidden": "true" }) : null,
      h("strong", { class: "grow", text: "Agent swarm" }),
      h("span", { class: "muted tiny", text: swarm.agents.length ? `${settled}/${swarm.agents.length} finished` : "" }),
      Studio.ui.badge(badgeText, badgeTone)));

    const metaRow = h("div", { class: "swarm-meta" },
      Studio.ui.badge(role, "accent"),
      duration ? Studio.ui.badge(active ? `${duration} · live` : duration,
        active ? "running" : "muted") : null,
      meta.timedOut ? Studio.ui.badge("Time limit", "warning",
        { title: "The work budget ended; the answer uses the work that was already collected." }) : null,
      meta.assembled && !meta.timedOut
        ? Studio.ui.badge("Assembled", "warning",
          { title: "The leader did not synthesise; this card holds each agent's hand-off." })
        : null,
      meta.round ? Studio.ui.badge(`Round ${meta.round}${meta.rounds ? `/${meta.rounds}` : ""}`, "muted") : null,
      meta.phase ? Studio.ui.badge(phaseLabel(meta.phase), active ? "running" : "muted") : null,
      meta.reviewCount ? Studio.ui.badge(`${meta.reviewCount} review${meta.reviewCount === 1 ? "" : "s"}`,
        "completed") : null,
      meta.messageCount ? Studio.ui.badge(`${meta.messageCount} message${meta.messageCount === 1 ? "" : "s"}`,
        "muted") : null,
      meta.memoryCount ? Studio.ui.badge(`${meta.memoryCount} shared key${meta.memoryCount === 1 ? "" : "s"}`,
        "muted") : null,
      meta.context && Number(meta.context.capacity) > 0
        ? Studio.ui.badge(`${compactChars(meta.context.used || 0)}/${compactChars(meta.context.capacity)} context`,
          "muted")
        : null,
      Array.isArray(meta.tools)
        ? Studio.ui.badge(meta.tools.length
          ? `${meta.tools.length} tool${meta.tools.length === 1 ? "" : "s"}`
          : "no tools", "muted")
        : null,
      todos.length
        ? Studio.ui.badge(`Mission ${mission.done}/${mission.total} · ${mission.percent}%`,
          mission.percent === 100 ? "completed" : "running",
          { title: "Planner todolist shared across review rounds." }) : null,
      criteriaCount
        ? Studio.ui.badge(`Criteria ${criteriaMet}/${criteriaCount}`,
          criteriaCount && criteriaMet === criteriaCount ? "completed" : "muted",
          { title: "Success criteria seeded from the leader plan and checked at synthesis." })
        : null,
      mission.blocked
        ? Studio.ui.badge(`${mission.blocked} blocked`, "failed",
          { title: "Mission steps that cannot proceed; see the todolist for the reason." })
        : null,
      graphNodes
        ? Studio.ui.badge(`${graphNodes} graph node${graphNodes === 1 ? "" : "s"}`, "muted",
          { title: (graphCounts.anchors || 0)
            + " artifact anchor(s); intents, facts, findings and open hints with lineage." }) : null,
      traceEntries
        ? Studio.ui.badge(`${traceEntries} trace${traceEntries === 1 ? "" : "s"}`, "muted",
          { title: "Process steps other members can search without repeating them." }) : null,
      cacheHits
        ? Studio.ui.badge(`${cacheHits} cache hit${cacheHits === 1 ? "" : "s"}`, "completed",
          { title: (cacheSaved >= 1
            ? `Repeated read-only results were reused; about ${cacheSaved.toFixed(1)} s saved.`
            : "Repeated read-only tool results were reused within this run.")
            + (hotFiles ? ` ${hotFiles} file${hotFiles === 1 ? "" : "s"} in the RAM hot cache`
              + (hotHits ? ` (${hotHits} hit${hotHits === 1 ? "" : "s"}).` : ".") : "") })
        : null,
      reuseHits
        ? Studio.ui.badge(`${reuseHits} warm hit${reuseHits === 1 ? "" : "s"}`, "muted",
          { title: (reuseSaved >= 1
            ? `Read-only evidence was reused from an earlier run; about ${reuseSaved.toFixed(1)} s saved.`
            : "Read-only evidence was reused from an earlier run in this workspace.") })
        : null,
      promptRate > 0
        ? Studio.ui.badge(`${Math.round(promptRate * 100)}% prompt cache`, "muted",
          { title: "Share of prompt tokens served from the provider's prefix cache." })
        : null,
      evidenceAnchors
        ? Studio.ui.badge(`${evidenceAnchors} evidence anchor${evidenceAnchors === 1 ? "" : "s"}`,
          "muted",
          { title: "Paths, lines, errors and commands reused from earlier tool results." })
        : null,
      contextEpisodes
        ? Studio.ui.badge(`${contextEpisodes} compacted episode${contextEpisodes === 1 ? "" : "s"}`,
          "muted",
          { title: "Dropped turn groups replaced by anchor-preserving episode cards." })
        : null);
    card.append(metaRow);

    if (meta.leaderNote) {
      card.append(h("p", { class: "swarm-note", text: meta.leaderNote }));
    }
    if (criteriaCount) {
      const criteriaView = criteriaRows(criteria, meta.criteria);
      if (criteriaView) {
        card.append(h("details", { class: "swarm-section", "data-swarm-key": "criteria",
          open: isOpen("criteria", false) },
          h("summary", { text: `Success criteria · ${criteriaMet}/${criteriaCount} met` }),
          criteriaView));
      }
    }
    if (todos.length) {
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "mission",
        open: isOpen("mission", !finished) },
        h("summary", { text: `Mission todolist · ${mission.done}/${mission.total}` }),
        missionProgress(todos, swarm.progress), missionRows(todos, swarm.progress),
        todos.length > 16
          ? h("p", { class: "muted tiny", text: `+${todos.length - 16} more mission steps.` })
          : null));
    }
    const activity = timelineRows(swarm.timeline, 10);
    if (activity) {
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "activity",
        open: isOpen("activity", false) },
        h("summary", { text: `Mission activity · ${swarm.timeline.length}` }), activity));
    }
    const graphNodesList = swarm.graph && Array.isArray(swarm.graph.nodes)
      ? swarm.graph.nodes : [];
    if (graphNodesList.length) {
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "graph",
        open: isOpen("graph", false) },
        h("summary", { text: `Exploration graph · ${graphNodesList.length} node${graphNodesList.length === 1 ? "" : "s"}` }),
        graphRows(graphNodesList)));
    }
    const openGaps = [...(meta.gaps || []), ...(meta.unmetCriteria || [])];
    if (openGaps.length) {
      card.append(Studio.ui.callout("warning",
        h("span", { text: `Open gaps: ${openGaps.slice(0, 6).join("; ")}` })));
    }
    if (!swarm.agents.length) {
      card.append(h("p", { class: "muted tiny",
        text: active ? "The leader is planning the team…" : "No agents reported." }));
    }

    const list = h("div", { class: "swarm-agents" });
    const renderAgent = (agent, isLead) => {
      const state = agentState(agent);
      const running = active && ["running", "thinking", "writing", "tool", "reviewing",
        "revising", "queued"].includes(state);
      const glyph = running
        ? h("span", { class: "spinner" })
        : h("span", { class: "swarm-glyph" },
          Studio.icon(state === "failed" ? "alert" : state === "done" ? "check" : "sparkle", "small"));
      const label = agent.label || agentId(agent) || "Agent";
      const plan = Array.isArray(agent.plan) ? agent.plan : [];
      let planDone = 0;
      for (const step of plan) if (step.status === "done") planDone += 1;
      const facts = [];
      if (agent.role) facts.push(agent.role);
      if (isLead) facts.push("team lead");
      if (agent.model) facts.push(agent.model);
      if (agent.effort) facts.push(`${agent.effort} effort`);
      if (agent.fast) facts.push("fast");
      if (plan.length) facts.push(`plan ${planDone}/${plan.length}`);
      if (agent.score !== undefined && agent.score !== null) facts.push(`${agent.score}/5`);
      if (agent.version && agent.version > 1) facts.push(`v${agent.version}`);
      if (agent.steps) facts.push(`${agent.steps} step${agent.steps === 1 ? "" : "s"}`);
      const retried = agent.tool_retries ?? agent.toolRetries ?? 0;
      if (retried) facts.push(`${retried} tool retr${retried === 1 ? "y" : "ies"}`);
      const granted = agent.contextGranted ?? agent.context_granted;
      if (granted) facts.push(`${compactChars(granted)} context`);
      if (agent.usage && agent.usage.completion_tokens && agent.elapsed) {
        facts.push(`${Math.round(agent.usage.completion_tokens / Math.max(1, agent.elapsed))} tok/s`);
      }
      if (agent.elapsed) facts.push(`${agent.elapsed}s`);
      const detail = h("div", { class: "swarm-body" });
      if (facts.length) detail.append(h("p", { class: "muted tiny swarm-facts", text: facts.join(" · ") }));
      if (agent.task) detail.append(h("p", { class: "muted tiny", text: agent.task }));
      if (plan.length) {
        const steps = h("ol", { class: "swarm-plan" });
        for (const step of plan) {
          steps.append(h("li", {
            class: `swarm-plan-step ${step.status || "pending"}`,
            text: step.text || "",
          }));
        }
        detail.append(steps);
      }
      if (agent.lastTool) detail.append(h("p", { class: "muted tiny", text: `Last tool: ${agent.lastTool}` }));
      if (agent.note && !agent.output) detail.append(h("p", { class: "muted tiny", text: agent.note }));
      if (agent.error) {
        detail.append(Studio.ui.callout("danger", h("span", { text: agent.error })));
      }
      if (agent.output) {
        const output = h("div", { class: "swarm-output", "data-swarm-output": agentId(agent) });
        Studio.markdown.into(output, agent.output);
        detail.append(output);
      } else if (agent.text) {
        detail.append(h("pre", { class: "swarm-preview live", "data-swarm-output": agentId(agent),
          text: liveAgentText(agent.text) }));
      }
      return h("details", {
        class: `swarm-agent ${state}${isLead ? " team-lead" : ""}`,
        "data-swarm-key": `agent:${agentId(agent)}`,
        open: isOpen(`agent:${agentId(agent)}`, running || state === "failed"),
      },
        h("summary", {},
          glyph,
          h("span", { class: "grow" },
            h("strong", { text: label }),
            agent.task && state !== "done"
              ? h("span", { class: "swarm-task", text: agent.task })
              : null,
            agent.note && state === "done"
              ? h("span", { class: "swarm-task swarm-result-line",
                text: oneLine(agent.note, 140) })
              : null),
          Studio.ui.badge(statusLabel(state),
            state === "done" ? "completed" : state === "failed" ? "failed"
              : state === "queued" || state === "cancelled" ? "muted" : "running")),
        detail);
    };
    for (const group of teamGroups(swarm.agents)) {
      if (group.lead) {
        const team = h("div", { class: "swarm-team" });
        team.append(renderAgent(group.lead, true));
        if (group.agents.length) {
          const members = h("div", { class: "swarm-team-members" });
          for (const agent of group.agents) members.append(renderAgent(agent, false));
          team.append(members);
        }
        list.append(team);
      } else {
        for (const agent of group.agents) list.append(renderAgent(agent, false));
      }
    }
    card.append(list);

    const warnings = Array.isArray(meta.warnings)
      ? [...new Set(meta.warnings.map(item => String(item || "").trim()).filter(Boolean))]
      : [];
    if (warnings.length) {
      const rows = h("ul", { class: "swarm-notes" });
      for (const warning of warnings.slice(0, 12)) rows.append(h("li", { text: warning }));
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "notes",
        open: isOpen("notes", false) },
        h("summary", { text: `Run notes · ${warnings.length}` }), rows));
    }

    if (swarm.reviews.length) {
      const rows = h("div", { class: "stack tight" });
      for (const review of swarm.reviews.slice(-8)) {
        const reviewer = findAgent(swarm, review.reviewer);
        const target = findAgent(swarm, review.target);
        rows.append(h("div", { class: "swarm-review" },
          Studio.ui.badge(`${review.score === undefined || review.score === null ? "?" : review.score}/5`,
            review.score >= 4 ? "completed" : "warning"),
          h("span", { class: "grow tiny",
            text: `${reviewer ? reviewer.label : review.reviewer} → ${target ? target.label : review.target}` }),
          h("span", { class: "muted tiny truncate",
            text: oneLine((review.issues || []).join("; ") || review.summary || "reviewed", 110) })));
      }
      card.append(h("details", {
        class: "swarm-section", "data-swarm-key": "reviews",
        open: isOpen("reviews", swarm.reviews.length <= 3),
      },
        h("summary", { text: `Peer review · ${swarm.reviews.length} review${swarm.reviews.length === 1 ? "" : "s"}` }),
        rows));
    }

    if (swarm.messages.length) {
      const rows = h("div", { class: "stack tight" });
      for (const message of swarm.messages.slice(-12)) {
        rows.append(h("div", { class: "swarm-message" },
          h("span", { class: "mono tiny muted", text: `${message.from} → ${message.to}` }),
          h("span", { class: "grow tiny", text: oneLine(message.text, 220) })));
      }
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "messages",
        open: isOpen("messages", false) },
        h("summary", { text: `Agent messages · ${swarm.messages.length}` }), rows));
    }

    if (swarm.memory.length) {
      const rows = h("div", { class: "row wrap" });
      for (const item of swarm.memory.slice(-16)) rows.append(Studio.ui.badge(item.key || String(item), "muted"));
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "memory",
        open: isOpen("memory", false) },
        h("summary", { text: `Shared memory · ${swarm.memory.length} key${swarm.memory.length === 1 ? "" : "s"}` }),
        rows));
    }

    if (options.showFinal && meta.final && finished) {
      const summary = h("div", { class: "swarm-final" });
      Studio.markdown.into(summary, meta.final);
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "final",
        open: isOpen("final", false) },
        h("summary", { text: "Synthesised result" }), summary));
    }
    if (meta.missionReport) {
      const report = h("div", { class: "swarm-final" });
      Studio.markdown.into(report, meta.missionReport);
      card.append(h("details", { class: "swarm-section", "data-swarm-key": "report",
        open: isOpen("report", false) },
        h("summary", { text: "Mission report" }), report));
    }
    return root;
  }

  Studio.swarm = {
    create, agentState, outcome, phaseLabel, statusLabel, detailsState,
    applySnapshot, applyEvent, finish, markStopped, render, teamGroups,
    timelineEntries, missionStats, missionProgress, missionStepRow, missionRows,
    criterionNodes, criteriaRows, timelineRows, graphRows,
  };
})();
