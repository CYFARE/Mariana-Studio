"use strict";

/* Studio.agentGraph: a dependency-free, interactive 3D view of one IDE run.
 *
 * The graph model is pure data: IDE events go in and bounded nodes/edges come
 * out, so it can be tested without a browser.  The renderer projects that model
 * onto a 2D canvas with a small perspective camera and a force layout.  There
 * is no WebGL and no third-party library, which keeps the page offline and
 * inside the strict Content-Security-Policy.
 */
(function () {
  const Studio = window.Studio;
  const MAX_NODES = 180;
  const MAX_EDGES = 520;
  const MAX_DETAIL = 1200;
  const MAX_LABEL = 46;
  const MAX_TOOL_DETAIL = 260;
  const MAX_SEED_ENTRIES = 180;
  const MAX_FLOW_EDGES = 28;
  const MAX_LABEL_CACHE = 320;
  const DELTA_EVENTS = new Set(["assistant_delta", "reasoning_delta", "swarm_agent_delta"]);
  const VISUAL_EVENTS = new Set([
    "run_started", "user_message", "assistant_start", "reasoning_delta",
    "assistant_delta", "assistant_end", "tool_call", "tool_result", "plan",
    "swarm_start", "swarm_plan", "swarm_leader", "swarm_round",
    "swarm_agent_start", "swarm_agent_step", "swarm_agent_status",
    "swarm_agent_plan", "swarm_agent_delta", "swarm_agent_tool",
    "swarm_agent_end", "swarm_message", "swarm_review", "swarm_memory",
    "swarm_verify", "swarm_conflict", "swarm_end", "file_changed",
    "permission_request", "permission_resolved",
    "run_completed", "run_failed", "run_cancelled",
  ]);

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  /* The page loads util.js first; the fallback keeps a standalone harness (and
     an older cached util.js) from allocating an unbounded canvas surface. */
  function backingScale(width, height, ratio) {
    if (typeof Studio.canvasScale === "function") {
      return Studio.canvasScale(width, height, ratio);
    }
    const area = Math.max(1, width * height);
    const allowed = Math.sqrt(8_000_000 / area);
    const scale = Math.max(0.5, Math.min(Math.max(1, ratio || 1), allowed));
    return { width: Math.max(1, Math.round(width * scale)),
      height: Math.max(1, Math.round(height * scale)), ratio: scale,
      capped: scale < ratio };
  }

  function gridHash(x, y, z) {
    return ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) >>> 0;
  }

  function stringHash(value) {
    let hash = 2166136261;
    const text = String(value || "");
    for (let index = 0; index < text.length; index += 1) {
      hash ^= text.charCodeAt(index);
      hash = Math.imul(hash, 16777619);
    }
    return hash >>> 0;
  }

  /* Layout metrics for the current canvas and node count.  The renderer uses
     these so a narrow agent pane gets smaller nodes, labels and spacing while a
     wide pane spreads the constellation further.  Exported for the tests. */
  function viewMetrics(width, height, count) {
    const w = Math.max(1, Number(width) || 1);
    const h = Math.max(1, Number(height) || 1);
    const n = Math.max(1, Math.min(MAX_NODES, Number(count) || 1));
    const minSide = Math.min(w, h);
    const density = clamp(1.08 - Math.log2(n) / 18, 0.6, 1);
    const screen = clamp(minSide / 520, 0.55, 1.4);
    const spacing = clamp(screen * density, 0.6, 1.35);
    const nodeScale = clamp((minSide / 650) * (0.82 + density * 0.28), 0.55, 1.25);
    const maxNodeRadius = clamp(minSide / 42, 7, 18)
      * clamp(0.85 + density * 0.15, 0.8, 1.05);
    return {
      width: w, height: h, count: n, spacing, nodeScale, maxNodeRadius,
      maxRadius: 300 * spacing,
      labelSize: Math.max(12, Math.min(14, Math.round(minSide / 52))),
      bounds: {
        left: clamp(w * 0.05, 18, 44),
        right: clamp(w * 0.05, 18, 44),
        top: clamp(h * 0.15, 50, 76),
        bottom: clamp(h * 0.11, 38, 58),
      },
    };
  }

  const PHASE_LABELS = {
    idle: "Idle", run: "Run", live: "Live", planning: "Planning",
    work: "Working", tools: "Tools", review: "Review", verify: "Verify",
    synthesis: "Synthesis", complete: "Complete", failed: "Failed",
    cancelled: "Cancelled",
  };

  const KIND_LABELS = {
    root: "Run", task: "Task", thought: "Thought", answer: "Answer",
    tool: "Tool", file: "File", leader: "Leader", agent: "Agent",
    step: "Step", plan: "Plan", verify: "Verify", conflict: "Conflict",
    result: "Result", memory: "Memory", gate: "Gate", message: "Message",
  };

  const KIND_TOKENS = {
    root: "task", task: "task", thought: "thought", answer: "answer",
    tool: "tool", file: "file", leader: "leader", agent: "agent",
    step: "step", plan: "plan", verify: "verify", conflict: "conflict",
    result: "result", memory: "memory", gate: "gate", message: "message",
  };

  const KIND_WEIGHT = {
    root: 3, task: 3, leader: 3, agent: 2.4, result: 2.6, conflict: 2.2,
    file: 2, plan: 1.8, tool: 1.4, thought: 1.3, step: 1.1, verify: 1.5,
    memory: 1.4, gate: 1.3, answer: 1.5,
  };

  const EDGE_LABELS = {
    task: "Task", tool: "Tool call", file: "File touch", message: "Message",
    depends: "Dependency", review: "Review", synergy: "Synergy",
    contributes: "Contribution", synthesizes: "Synthesis", conflict: "Conflict",
    member: "Member", thought: "Thought", swarm: "Swarm", verify: "Verification",
    plan: "Plan", step: "Step", answer: "Answer", gate: "Gate", memory: "Memory",
  };

  /* World-space arc height per relation.  The renderer lifts the quadratic
     control point so a handoff, dependency or review curves through the third
     dimension instead of bending only in screen space. */
  const EDGE_ARC = {
    message: 34, review: 30, conflict: 36, depends: 28, synergy: 24,
    member: 14, thought: 12, file: 10, tool: 10, verify: 12,
    contributes: 14, synthesizes: 14, plan: 10, step: 8, answer: 10,
    gate: 10, memory: 10, swarm: 10, task: 10,
  };

  const IDLE_PHASES = new Set(["idle", "complete", "failed", "cancelled"]);
  const FLOW_KINDS = new Set(["member", "tool", "file", "message", "synergy", "contributes",
    "synthesizes", "depends", "thought"]);
  const DASH_PATTERN = [3, 6];
  const SOLID_PATTERN = [];

  function clip(value, limit) {
    const text = String(value == null ? "" : value).replace(/\s+/g, " ").trim();
    if (!text) return "";
    if (text.length <= limit) return text;
    return `${text.slice(0, Math.max(1, limit - 1))}…`;
  }

  function oneLine(value, limit) {
    return clip(value, limit || MAX_LABEL);
  }

  /* Serialise a tool payload without stringifying an unbounded result.  Small
     objects keep the exact JSON the panel always showed; a big one is summarised
     from its top-level keys because only the first 260 characters are visible. */
  function jsonPreview(value) {
    let large = false;
    let keys = 0;
    const scan = (item, depth) => {
      if (large || item === null || typeof item !== "object") return;
      if (depth > 3) { large = true; return; }
      const names = Object.keys(item);
      keys += names.length;
      if (keys > 64) { large = true; return; }
      for (const name of names) {
        const nested = item[name];
        if (typeof nested === "string") {
          if (nested.length > 4096) { large = true; return; }
        } else if (nested && typeof nested === "object") scan(nested, depth + 1);
      }
    };
    scan(value, 0);
    if (!large) {
      try {
        return JSON.stringify(value);
      } catch (error) {
        return "";
      }
    }
    try {
      return `{${Object.keys(value).slice(0, 12).map(name => {
        const nested = value[name];
        let text;
        if (typeof nested === "string") text = JSON.stringify(clip(nested, 48));
        else if (typeof nested === "number" || typeof nested === "boolean" || nested === null) text = String(nested);
        else if (Array.isArray(nested)) text = `[${nested.length}]`;
        else text = "{…}";
        return `${JSON.stringify(name)}: ${text}`;
      }).join(", ")}}`;
    } catch (error) {
      return "";
    }
  }

  function inputDetail(input) {
    if (input == null || input === "") return "";
    if (typeof input !== "object") return clip(input, MAX_TOOL_DETAIL);
    for (const key of ["path", "command", "query", "name", "task", "url", "symbol", "text"]) {
      if (input[key]) return clip(`${key}: ${input[key]}`, MAX_TOOL_DETAIL);
    }
    return clip(jsonPreview(input), MAX_TOOL_DETAIL);
  }

  function outputDetail(output) {
    if (output == null || output === "") return "";
    if (typeof output === "string") return clip(output, MAX_TOOL_DETAIL);
    if (typeof output === "object") {
      for (const key of ["path", "error", "message", "summary", "text", "output", "stdout", "stderr"]) {
        if (output[key]) return clip(`${key}: ${output[key]}`, MAX_TOOL_DETAIL);
      }
      return clip(jsonPreview(output), MAX_TOOL_DETAIL);
    }
    return clip(output, MAX_TOOL_DETAIL);
  }

  function changedPaths(output) {
    if (!output || typeof output !== "object") return [];
    const paths = [];
    if (Array.isArray(output.changed_files)) paths.push(...output.changed_files);
    if (Array.isArray(output.files_changed)) paths.push(...output.files_changed);
    if (typeof output.changed_path === "string" && output.changed_path) {
      paths.push(output.changed_path);
    }
    return paths.map(path => String(path).replace(/\\/g, "/")).filter(Boolean);
  }

  function writesFiles(tool) {
    const value = String(tool || "").toLowerCase();
    if (!value) return false;
    return /(^|\.)(write|edit|delete|apply|patch|create|move|rename|upload|mkdir)$/.test(value)
      || value.includes("code_action")
      || ["shell.exec", "env.run", "code.verify"].includes(value);
  }

  function normalPath(value) {
    return String(value || "").replace(/\\/g, "/").replace(/^\.\//, "").replace(/\/{2,}/g, "/");
  }

  function mapAgentStatus(status) {
    const value = String(status || "").toLowerCase();
    if (["done", "complete", "completed", "ok", "success"].includes(value)) return "done";
    if (["failed", "error"].includes(value)) return "failed";
    if (["cancelled", "canceled"].includes(value)) return "queued";
    if (["running", "thinking", "writing", "tool", "revising", "reviewing", "active"].includes(value)) {
      return "running";
    }
    return "queued";
  }

  function snake(value) {
    return String(value || "").replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "").toLowerCase();
  }

  function edgeTitle(edge) {
    if (!edge) return "Link";
    return edge.label || EDGE_LABELS[edge.kind] || edge.kind || "Link";
  }

  /* -- model ---------------------------------------------------------------- */

  class GraphModel {
    constructor(options = {}) {
      this.maxNodes = Math.max(24, Number(options.maxNodes) || MAX_NODES);
      this.maxEdges = Math.max(48, Number(options.maxEdges) || MAX_EDGES);
      this.context = { name: "Project", session: "" };
      this.reset();
    }

    reset() {
      this.nodes = new Map();
      this.edges = new Map();
      this.swarms = new Map();
      this.files = new Map();
      this.tools = new Map();
      this.agents = new Map();
      this.counters = {
        task: 0, thought: 0, answer: 0, tool: 0, verify: 0, conflict: 0,
        result: 0, message: 0, plan: 0,
      };
      this.seedSeq = 0;
      this.turn = 0;
      this.phase = "idle";
      this.status = "Ask for a change to map the run.";
      this.root = "";
      this.active = "";
      this.activeTool = "";
      this.lastSwarm = "";
      this.seq = 0;
      this.updated = 0;
      return this;
    }

    setContext(context = {}) {
      if (context.name) this.context.name = clip(context.name, 60);
      if (context.session !== undefined) this.context.session = clip(context.session, 80);
      return this;
    }

    place(node) {
      if (node.kind === "root") {
        node.x = 0; node.y = 0; node.z = 0;
        return;
      }
      const index = this.nodes.size + 1;
      const angle = index * 2.399963229728653;
      const ring = node.kind === "agent" ? 108 : node.kind === "thought" ? 72 : 84;
      const wobble = 0.72 + ((index * 37) % 100) / 220;
      const y = Math.sin(angle * 1.7) * ring * 0.45;
      const radius = Math.sqrt(Math.max(16, ring * ring - y * y)) * wobble;
      node.x = Math.cos(angle) * radius;
      node.z = Math.sin(angle) * radius;
      node.y = y;
      node.vx = 0; node.vy = 0; node.vz = 0;
    }

    ensureNode(id, kind, label, options = {}) {
      if (!id) return null;
      let node = this.nodes.get(id);
      if (!node) {
        if (this.nodes.size >= this.maxNodes) this.prune();
        node = {
          id, kind, label: clip(label, MAX_LABEL) || KIND_LABELS[kind] || kind,
          detail: "", status: options.status || "idle", path: "", line: 0,
          owner: "", weight: KIND_WEIGHT[kind] || 1.4, bornAt: Date.now(),
          pulseAt: Date.now(), x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0,
        };
        this.place(node);
        this.nodes.set(id, node);
      }
      if (options.label) node.label = clip(options.label, MAX_LABEL) || node.label;
      if (options.detail !== undefined) node.detail = clip(options.detail, MAX_DETAIL);
      if (options.status) node.status = options.status;
      if (options.path) {
        node.path = normalPath(options.path);
        node.line = Number(options.line) || 0;
      }
      if (options.owner) node.owner = options.owner;
      if (options.weight) node.weight = Math.max(1, Math.min(6, Number(options.weight) || 1));
      if (options.pulse !== false) node.pulseAt = Date.now();
      node.owner = node.owner || "";
      this.updated += 1;
      return node;
    }

    touchNode(id, options = {}) {
      const node = this.nodes.get(id);
      if (!node) return null;
      if (options.label) node.label = clip(options.label, MAX_LABEL) || node.label;
      if (options.detail !== undefined && options.detail !== "") node.detail = clip(options.detail, MAX_DETAIL);
      if (options.append && options.append !== "") {
        node.detail = `${node.detail ? `${node.detail}\n` : ""}${options.append}`.slice(-MAX_DETAIL);
      }
      if (options.status) node.status = options.status;
      if (options.path) {
        node.path = normalPath(options.path);
        node.line = Number(options.line) || 0;
      }
      if (options.pulse !== false) node.pulseAt = Date.now();
      this.updated += 1;
      return node;
    }

    link(source, target, kind, options = {}) {
      if (!source || !target || source === target) return null;
      if (!this.nodes.has(source) || !this.nodes.has(target)) return null;
      const id = options.id || `${kind}:${source}->${target}`;
      let edge = this.edges.get(id);
      if (!edge) {
        if (this.edges.size >= this.maxEdges) this.pruneEdge();
        edge = {
          id, source, target, kind, label: "", detail: "", status: "",
          weight: Math.max(1, Number(options.weight) || 1),
          bornAt: Date.now(), pulseAt: Date.now(),
          phase: (stringHash(id) % 1000) / 1000,
          arcSign: (stringHash(id) & 1) ? 1 : -1,
        };
        this.edges.set(id, edge);
        this.updated += 1;
      }
      if (options.label !== undefined) edge.label = clip(options.label, 40);
      if (options.detail !== undefined) edge.detail = clip(options.detail, 240);
      if (options.status !== undefined) edge.status = String(options.status || "");
      if (options.weight) edge.weight = Math.max(1, Number(options.weight) || 1);
      if (options.pulse !== false) edge.pulseAt = Date.now();
      return edge;
    }

    removeNode(id) {
      if (!this.nodes.delete(id)) return false;
      for (const [edgeId, edge] of this.edges) {
        if (edge.source === id || edge.target === id) this.edges.delete(edgeId);
      }
      for (const [path, entry] of this.files) {
        if (entry.node === id) this.files.delete(path);
      }
      for (const [call, toolId] of this.tools) {
        if (toolId === id) this.tools.delete(call);
      }
      for (const [key, swarm] of this.swarms) {
        if (swarm.node === id) {
          if (this.lastSwarm === key) this.lastSwarm = "";
          this.swarms.delete(key);
        }
        for (const [agent, nodeId] of swarm.agents) {
          if (nodeId === id) swarm.agents.delete(agent);
        }
      }
      if (this.root === id) this.root = "";
      if (this.active === id) this.active = "";
      if (this.activeTool === id) this.activeTool = "";
      this.updated += 1;
      return true;
    }

    prune() {
      const removable = new Set([
        "thought", "step", "tool", "answer", "file", "verify", "memory", "gate",
      ]);
      let victim = null;
      for (const node of this.nodes.values()) {
        if (!removable.has(node.kind)) continue;
        if (!victim || node.bornAt < victim.bornAt) victim = node;
      }
      if (!victim) {
        // A graph made only of protected nodes can exceed the soft limit; first
        // drop an older turn, then an older completed swarm group.  The active
        // swarm and the newest swarm stay so the live run keeps its context.
        for (const node of this.nodes.values()) {
          if (node.kind === "task" && this.nodes.size > 1 && node.id !== this.active) {
            victim = node;
            break;
          }
        }
      }
      if (!victim) {
        let oldest = null;
        for (const [key, swarm] of this.swarms) {
          if (key === this.lastSwarm) continue;
          const leader = this.nodes.get(swarm.node);
          if (!leader) continue;
          if (["running", "planning", "waiting"].includes(leader.status)) continue;
          if (!oldest || leader.bornAt < oldest.bornAt) {
            oldest = { key, swarm, bornAt: leader.bornAt };
          }
        }
        if (oldest) {
          for (const nodeId of oldest.swarm.agents.values()) this.removeNode(nodeId);
          this.removeNode(`result:${oldest.key}`);
          this.removeNode(oldest.swarm.node);
          return;
        }
      }
      if (victim) this.removeNode(victim.id);
    }

    pruneEdge() {
      const dropOrder = {
        tool: 0, file: 1, message: 2, step: 3, thought: 4, answer: 5, verify: 6,
        memory: 6, plan: 6, conflict: 7, review: 8, depends: 9, swarm: 9,
        synthesizes: 10, synergy: 11, contributes: 11, member: 12,
      };
      let victim = null;
      let rank = Infinity;
      for (const edge of this.edges.values()) {
        const edgeRank = dropOrder[edge.kind] === undefined ? 5 : dropOrder[edge.kind];
        if (edgeRank < rank || (edgeRank === rank && (!victim || edge.bornAt < victim.bornAt))) {
          victim = edge;
          rank = edgeRank;
        }
      }
      if (victim) this.edges.delete(victim.id);
    }

    ensureRoot(detail) {
      if (this.root && this.nodes.has(this.root)) {
        if (detail) this.touchNode(this.root, { detail, pulse: false });
        return this.nodes.get(this.root);
      }
      const node = this.ensureNode("run", "root", `${this.context.name} run`, {
        detail: detail || "The agent is mapping this project.",
        status: "running", weight: 3.2,
      });
      this.root = node.id;
      return node;
    }

    agentNode(swarmKey, value) {
      const swarm = this.swarms.get(String(swarmKey || ""));
      if (!swarm) return "";
      return swarm.agents.get(String(value || "")) || "";
    }

    ensureSwarm(swarmId, event) {
      const key = String(swarmId || "swarm");
      let swarm = this.swarms.get(key);
      if (!swarm) {
        this.ensureRoot();
        const id = `swarm:${key}`;
        const node = this.ensureNode(id, "leader", event && event.leader ? `${event.leader} team` : "Swarm", {
          detail: event && event.strategy ? event.strategy : "Leader planning",
          status: "planning", weight: 3,
        });
        this.link(this.active || this.root, id, "swarm", { label: "delegates" });
        swarm = { key, node: id, agents: new Map() };
        this.swarms.set(key, swarm);
      }
      if (event) {
        const node = this.nodes.get(swarm.node);
        if (node) {
          if (event.strategy) {
            node.detail = clip(`${event.strategy}${event.requested_rounds
              ? ` · ${event.requested_rounds} round(s)` : ""}`, MAX_DETAIL);
          }
          if (event.leader) node.label = clip(`${event.leader} team`, MAX_LABEL);
          node.pulseAt = Date.now();
        }
        if (event.phase) this.phaseForSwarm(event.phase);
      }
      this.lastSwarm = key;
      return swarm;
    }

    phaseForSwarm(phase) {
      const value = String(phase || "").toLowerCase();
      if (["planning", "work", "review", "verify", "synthesis"].includes(value)) {
        this.phase = value === "synthesis" ? "synthesis" : value;
      }
    }

    ensureSwarmAgent(swarmKey, agent = {}) {
      const swarm = this.swarms.get(String(swarmKey)) || this.ensureSwarm(swarmKey);
      if (!swarm) return null;
      const raw = String(agent.id || agent.agent || agent.label || agent.role || "agent");
      const id = `agent:${swarm.key}:${raw}`;
      const status = mapAgentStatus(agent.status || (agent.phase ? "running" : "queued"));
      const node = this.ensureNode(id, "agent", agent.label || raw, {
        detail: agent.task || agent.role || "",
        status,
        weight: 2.4,
      });
      this.link(swarm.node, id, "member", {
        label: agent.role || "member",
        detail: agent.task || "",
      });
      swarm.agents.set(raw, id);
      return node;
    }

    seedTask(text, index) {
      this.ensureRoot();
      for (const node of this.nodes.values()) {
        if (node.kind === "task" && node.status === "running") node.status = "done";
      }
      const id = `task:seed:${index}`;
      const node = this.ensureNode(id, "task", text || "Earlier task", {
        detail: text || "", status: "running", weight: 3,
      });
      this.link(this.root, id, "task", { label: "asks" });
      this.active = id;
      return node;
    }

    seedThought(text) {
      if (!text) return null;
      this.counters.thought += 1;
      const id = `thought:seed:${this.counters.thought}`;
      const node = this.ensureNode(id, "thought", "Reasoning", {
        detail: text, status: "done",
      });
      this.link(this.active || this.root || this.ensureRoot().id, id, "thought");
      return node;
    }

    seedAnswer(text) {
      if (!text) return null;
      this.counters.answer += 1;
      const id = `answer:seed:${this.counters.answer}`;
      const node = this.ensureNode(id, "answer", "Response", {
        detail: text, status: "done",
      });
      this.link(this.active || this.root || this.ensureRoot().id, id, "answer");
      return node;
    }

    seedTool(entry) {
      this.seedSeq += 1;
      const id = `tool:seed:${this.seedSeq}`;
      const status = entry.pending ? "running" : entry.ok === false ? "failed" : "done";
      const detail = [
        inputDetail(entry.input),
        outputDetail(entry.output),
      ].filter(Boolean).join("\n");
      this.ensureNode(id, "tool", entry.tool || "tool", {
        detail, status, path: entry.change && entry.change.path,
      });
      this.link(this.active || this.root || this.ensureRoot().id, id, "tool");
      if (entry.change && entry.change.path) {
        this.touchFile(entry.change.path, id, entry.ok === false ? "fails" : "changes");
      }
      if (!Array.isArray(entry.swarmAgents) || !entry.swarmAgents.length) return;
      const swarmKey = `seed-${this.seedSeq}`;
      const meta = entry.swarmMeta || {};
      const swarm = this.ensureSwarm(swarmKey, {
        leader: meta.leader, strategy: meta.strategy,
        requested_rounds: meta.rounds, phase: meta.phase,
      });
      this.link(id, swarm.node, "swarm", { label: "spawns" });
      for (const agent of entry.swarmAgents) {
        const node = this.ensureSwarmAgent(swarmKey, agent);
        if (node && agent.status) node.status = mapAgentStatus(agent.status);
        if (node && Array.isArray(agent.depends_on)) {
          for (const dependency of agent.depends_on) {
            const target = this.agentNode(swarmKey, dependency);
            if (target) this.link(node.id, target, "depends", { label: "after" });
          }
        }
        if (node && Array.isArray(agent.writes)) {
          for (const path of agent.writes) this.touchFile(path, node.id, "writes", { synergy: false });
        }
      }
      for (const path of Array.isArray(entry.swarmChanged) ? entry.swarmChanged : []) {
        this.touchFile(path, "", "changed");
      }
      for (const review of Array.isArray(entry.swarmReviews) ? entry.swarmReviews : []) {
        const reviewer = this.agentNode(swarmKey, review.reviewer);
        const target = this.agentNode(swarmKey, review.target);
        if (reviewer && target) {
          this.link(reviewer, target, "review", {
            label: review.score !== undefined ? `${review.score}/5` : "review",
            status: review.score !== undefined && Number(review.score) >= 4 ? "done" : "warning",
          });
        }
      }
      for (const check of Array.isArray(entry.swarmVerification) ? entry.swarmVerification : []) {
        if (!check || !check.command) continue;
        this.counters.verify += 1;
        const verifyId = `verify:${swarmKey}:${this.counters.verify}`;
        this.ensureNode(verifyId, "verify", check.command, {
          detail: check.output || "", status: check.ok === false ? "failed" : "done", weight: 1.6,
        });
        this.link(swarm.node, verifyId, "verify", { label: check.kind || "check" });
      }
      if (meta.finished) {
        const leader = this.nodes.get(swarm.node);
        if (leader) leader.status = meta.ok === false ? "failed" : "done";
        for (const nodeId of swarm.agents.values()) {
          const member = this.nodes.get(nodeId);
          if (member && (member.status === "queued" || member.status === "running")) {
            member.status = meta.ok === false ? "failed" : "done";
          }
        }
        const resultId = `result:${swarmKey}`;
        this.ensureNode(resultId, "result", "Synthesis", {
          detail: meta.final || meta.summary || meta.error || "",
          status: meta.ok === false ? "failed" : "done", weight: 2.8,
        });
        this.link(swarm.node, resultId, "synthesizes", { label: "result" });
        for (const nodeId of swarm.agents.values()) {
          this.link(nodeId, resultId, "contributes", { label: "contributes" });
        }
      }
    }

    seed(payload = {}) {
      this.reset();
      this.setContext({ name: payload.name, session: payload.title });
      const entries = Array.isArray(payload.entries)
        ? payload.entries.slice(-MAX_SEED_ENTRIES) : [];
      const plan = Array.isArray(payload.plan) ? payload.plan.slice(0, 12) : [];
      let tasks = 0;
      let meaningful = false;
      for (const entry of entries) {
        if (!entry || typeof entry !== "object") continue;
        if (entry.role === "user") {
          this.seedTask(entry.text || "", tasks += 1);
          meaningful = true;
        } else if (entry.role === "thinking") {
          if (this.seedThought(entry.text || "")) meaningful = true;
        } else if (entry.role === "tool") {
          this.seedTool(entry);
          meaningful = true;
        } else if (entry.role === "assistant") {
          if (this.seedAnswer(entry.text || "")) meaningful = true;
        }
      }
      if (plan.length) {
        this.push({ type: "plan", plan });
        meaningful = true;
      }
      if (!meaningful) {
        this.reset();
        return this;
      }
      if (payload.running) {
        this.phase = "live";
        this.status = "Resuming the live run; new operations appear here.";
      } else {
        for (const node of this.nodes.values()) {
          if (node.status === "running") node.status = "done";
          else if (node.status === "waiting") node.status = "queued";
        }
        this.phase = "complete";
        this.status = "Mapped the latest operations in this conversation.";
      }
      return this;
    }

    touchFile(path, sourceId, kind, options = {}) {
      const clean = normalPath(path);
      if (!clean) return null;
      let entry = this.files.get(clean);
      if (entry && !this.nodes.has(entry.node)) {
        /* A bounded graph can drop an old file satellite; a fresh touch must
           bring it back instead of leaving a dangling path in this.files. */
        const users = entry.users;
        const id = `file:${clean}`;
        const label = clean.split("/").pop() || clean;
        this.ensureNode(id, "file", label, {
          detail: clean, status: "done", path: clean, weight: 2,
        });
        entry = { node: id, users };
        this.files.set(clean, entry);
      } else if (!entry) {
        const id = `file:${clean}`;
        const label = clean.split("/").pop() || clean;
        this.ensureNode(id, "file", label, {
          detail: clean, status: "done", path: clean, weight: 2,
        });
        entry = { node: id, users: new Map() };
        this.files.set(clean, entry);
      }
      const deleted = kind === "delete";
      const node = this.touchNode(entry.node, {
        detail: deleted ? `${clean} · deleted` : clean,
        status: kind === "fails" ? "failed" : "done",
        weight: 2 + Math.min(3, entry.users.size * 0.5),
      });
      if (!node) return null;
      if (sourceId) {
        this.link(sourceId, entry.node, "file", {
          label: kind || "touches",
          status: kind === "fails" ? "failed" : "",
        });
        const agentId = this.agentFor(sourceId);
        if (agentId && options.synergy !== false) {
          for (const other of entry.users.keys()) {
            if (other === agentId) continue;
            const pair = [agentId, other].sort();
            this.link(pair[0], pair[1], "synergy", {
              label: "shared file", detail: clean, status: "synergy",
            });
          }
          entry.users.set(agentId, true);
          node.weight = 2 + Math.min(4, entry.users.size);
          node.detail = `${clean} · touched by ${entry.users.size} agent(s)`;
        }
      }
      return entry;
    }

    agentFor(nodeId) {
      const node = this.nodes.get(nodeId);
      if (!node) return "";
      if (node.kind === "agent") return node.id;
      return node.owner || "";
    }

    outputTools(output) {
      if (!output || typeof output !== "object") return;
      for (const path of changedPaths(output)) this.touchFile(path, "", "changed");
    }

    push(event) {
      if (!event || !event.type) return this;
      this.seq += 1;
      const type = event.type;

      if (type === "run_started") {
        this.reset();
        this.ensureRoot(`${event.model || "Model"} · ${event.mode || "edit"} mode`);
        this.phase = "run";
        this.status = `Running with ${event.model || "the selected model"}…`;
        return this;
      }

      switch (type) {
        case "user_message": {
          const text = String(event.message || "").trim();
          if (!text) break;
          this.ensureRoot();
          for (const node of this.nodes.values()) {
            if (node.kind === "task" && node.status === "running") node.status = "done";
          }
          this.counters.task += 1;
          const id = `task:${this.counters.task}`;
          this.ensureNode(id, "task", text, {
            detail: text, status: "running", weight: 3,
          });
          this.link(this.root, id, "task", { label: "asks" });
          this.active = id;
          this.activeTool = "";
          this.status = `Task: ${oneLine(text, 90)}`;
          break;
        }
        case "assistant_start":
          this.turn += 1;
          this.phase = this.phase === "idle" ? "run" : this.phase;
          break;
        case "reasoning_delta": {
          const text = String(event.text || "");
          if (!text) break;
          const id = `thought:${this.turn}`;
          const node = this.ensureNode(id, "thought", "Reasoning", { status: "running" });
          if (node) {
            node.detail = `${node.detail}${text}`.slice(-MAX_DETAIL);
            node.pulseAt = Date.now();
          }
          this.link(this.active || this.root || this.ensureRoot().id, id, "thought");
          this.status = "The agent is thinking.";
          break;
        }
        case "assistant_delta": {
          const text = String(event.text || "");
          if (!text) break;
          const id = `answer:${this.turn}`;
          const node = this.ensureNode(id, "answer", "Response", { status: "running" });
          if (node) {
            node.detail = `${node.detail}${text}`.slice(-MAX_DETAIL);
            node.pulseAt = Date.now();
          }
          this.link(this.active || this.root || this.ensureRoot().id, id, "answer");
          break;
        }
        case "assistant_end": {
          for (const id of [`thought:${this.turn}`, `answer:${this.turn}`]) {
            const node = this.nodes.get(id);
            if (node) {
              node.status = "done";
              node.pulseAt = Date.now();
            }
          }
          if (event.reasoning && !this.nodes.has(`thought:${this.turn}`)) {
            const id = `thought:${this.turn}`;
            this.ensureNode(id, "thought", "Reasoning", {
              detail: event.reasoning, status: "done",
            });
            this.link(this.active || this.root || this.ensureRoot().id, id, "thought");
          }
          break;
        }
        case "tool_call": {
          if (!event.call) this.counters.tool += 1;
          const id = `tool:${event.call || this.counters.tool}`;
          if (event.call) this.tools.set(String(event.call), id);
          this.ensureNode(id, "tool", event.tool || "tool", {
            detail: inputDetail(event.input), status: "running",
          });
          this.link(this.active || this.root || this.ensureRoot().id, id, "tool");
          this.activeTool = id;
          this.status = `${event.tool || "Tool"} started.`;
          break;
        }
        case "tool_result": {
          const callId = String(event.call || "");
          let id = callId ? this.tools.get(callId) : this.toolForActive();
          const missing = !id || !this.nodes.has(id);
          if (missing) {
            if (!id) {
              this.counters.tool += 1;
              id = `tool:result:${this.counters.tool}`;
            }
          }
          const node = this.nodes.get(id) || this.ensureNode(id, "tool", event.tool || "tool", {
            status: "done",
          });
          if (missing) this.link(this.active || this.root || this.ensureRoot().id, id, "tool");
          if (callId) this.tools.delete(callId);
          if (node) {
            node.status = event.ok === false ? "failed" : "done";
            node.detail = outputDetail(event.output) || node.detail;
            node.pulseAt = Date.now();
          }
          if (event.change && event.change.path) {
            this.touchFile(event.change.path, id, event.change.deleted ? "delete" : "changes");
          }
          this.outputTools(event.output);
          this.status = `${event.tool || "Tool"} ${event.ok === false ? "failed" : "finished"}.`;
          break;
        }
        case "plan": {
          const todos = Array.isArray(event.plan) ? event.plan.slice(0, 12) : [];
          this.ensureRoot();
          this.counters.plan += 1;
          const hubId = "plan:current";
          const done = todos.filter(todo => todo && todo.status === "done").length;
          this.ensureNode(hubId, "plan", "Plan", {
            detail: `${done}/${todos.length} steps done`, status: "running", weight: 1.8,
          });
          this.link(this.active || this.root, hubId, "plan");
          todos.forEach((todo, index) => {
            const text = typeof todo === "string" ? todo : (todo && (todo.text || todo.step)) || "";
            const status = todo && todo.status === "done" ? "done"
              : todo && todo.status === "active" ? "running"
                : todo && todo.status === "failed" ? "failed" : "queued";
            const id = `step:${index}`;
            this.ensureNode(id, "step", text || `Step ${index + 1}`, {
              detail: text || "", status, weight: 1.2,
            });
            this.link(hubId, id, "step", { label: `step ${index + 1}` });
          });
          for (let index = todos.length; index < 12; index += 1) {
            this.removeNode(`step:${index}`);
          }
          this.phase = "work";
          this.status = `Plan updated (${done}/${todos.length} done).`;
          break;
        }
        case "swarm_start": {
          const swarm = this.ensureSwarm(event.swarm, {
            leader: event.leader, strategy: event.strategy,
            requested_rounds: event.requested_rounds, phase: "planning",
          });
          for (const agent of Array.isArray(event.agents) ? event.agents : []) {
            this.ensureSwarmAgent(swarm.key, agent);
          }
          if (Array.isArray(event.agents) && event.agents.length) {
            this.touchNode(swarm.node, {
              detail: `${event.strategy || "auto"} · ${event.agents.length} agent(s)`,
            });
          }
          this.phase = "planning";
          this.status = event.message || "The leader is planning the swarm.";
          break;
        }
        case "swarm_plan": {
          const swarm = this.ensureSwarm(event.swarm, {
            strategy: event.strategy, requested_rounds: event.rounds, phase: "work",
          });
          const agents = Array.isArray(event.agents) ? event.agents : [];
          for (const agent of agents) this.ensureSwarmAgent(swarm.key, agent);
          for (const agent of agents) {
            const own = this.agentNode(swarm.key, agent.id || agent.agent || agent.label);
            if (!own) continue;
            for (const dependency of Array.isArray(agent.depends_on) ? agent.depends_on : []) {
              let target = this.agentNode(swarm.key, dependency);
              if (!target) {
                const dep = this.ensureSwarmAgent(swarm.key, { id: dependency, label: dependency });
                target = dep ? dep.id : "";
              }
              if (target) this.link(own, target, "depends", { label: "after" });
            }
            if (Array.isArray(agent.plan)) this.applyMemberPlan(swarm.key, own, agent.plan);
          }
          for (const item of Array.isArray(event.edit_plan) ? event.edit_plan : []) {
            if (!item || !item.path) continue;
            const owner = this.agentNode(swarm.key, item.agent);
            this.touchFile(item.path, owner || "", "plans edit", { synergy: false });
          }
          this.phase = "work";
          this.status = event.message || "Swarm plan ready.";
          break;
        }
        case "swarm_leader": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const text = event.text || event.message || "";
          if (event.phase) this.phaseForSwarm(event.phase);
          if (text) {
            const id = `leader:${swarm.key}`;
            const node = this.ensureNode(id, "thought", "Leader thought", { status: "running" });
            if (node) {
              node.detail = `${node.detail}${node.detail ? "\n" : ""}${text}`.slice(-MAX_DETAIL);
              node.pulseAt = Date.now();
            }
            this.link(swarm.node, id, "thought");
            this.status = `Leader: ${oneLine(text, 100)}`;
          }
          if (event.gaps) {
            const node = this.nodes.get(swarm.node);
            if (node) node.detail = clip(`Gaps: ${event.gaps.join("; ")}`, MAX_DETAIL);
          }
          break;
        }
        case "swarm_round": {
          const swarm = this.ensureSwarm(event.swarm);
          const node = this.nodes.get(swarm.node);
          if (node) {
            node.detail = clip(`Round ${event.round || 0} · ${event.phase || "work"}`, MAX_DETAIL);
            node.pulseAt = Date.now();
          }
          if (event.phase) this.phaseForSwarm(event.phase);
          this.status = event.message || `Round ${event.round || 0} started.`;
          break;
        }
        case "swarm_agent_start": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const node = this.ensureSwarmAgent(swarm.key, {
            id: event.agent, label: event.label, task: event.task,
            role: event.role, status: "running",
          });
          if (node) {
            node.status = event.phase === "review" ? "running" : "running";
            node.detail = clip(event.task || node.detail || "", MAX_DETAIL);
            node.pulseAt = Date.now();
          }
          if (event.message) this.status = event.message;
          break;
        }
        case "swarm_agent_step":
        case "swarm_agent_status": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const node = this.ensureSwarmAgent(swarm.key, { id: event.agent });
          if (node) {
            node.status = "running";
            if (event.message) node.detail = clip(event.message, MAX_DETAIL);
            node.pulseAt = Date.now();
          }
          if (event.message) this.status = event.message;
          break;
        }
        case "swarm_agent_plan": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const node = this.ensureSwarmAgent(swarm.key, { id: event.agent });
          if (node && Array.isArray(event.plan)) {
            this.applyMemberPlan(swarm.key, node.id, event.plan);
            node.detail = clip(event.message || node.detail, MAX_DETAIL);
          }
          if (event.message) this.status = event.message;
          break;
        }
        case "swarm_agent_delta": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const agent = this.ensureSwarmAgent(swarm.key, { id: event.agent });
          if (!agent) break;
          const id = `thought:${swarm.key}:${event.agent}`;
          const node = this.ensureNode(id, "thought", "Thought", { status: "running" });
          if (node) {
            node.detail = `${node.detail}${event.text || ""}`.slice(-MAX_DETAIL);
            node.pulseAt = Date.now();
          }
          this.link(agent.id, id, "thought");
          agent.status = "running";
          agent.pulseAt = Date.now();
          this.status = `${agent.label} is thinking.`;
          break;
        }
        case "swarm_agent_tool": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const agent = this.ensureSwarmAgent(swarm.key, { id: event.agent });
          if (!agent) break;
          const key = `${event.agent}|${event.round || 0}|${event.iteration || 0}`
            + `|${event.phase || ""}|${event.tool || ""}`;
          const id = `tool:${swarm.key}:${snake(key)}`;
          const known = this.nodes.has(id);
          const started = event.ok === undefined || event.ok === null;
          const detail = started
            ? inputDetail(event.input) : (outputDetail(event.output) || inputDetail(event.input));
          const node = this.ensureNode(id, "tool", event.tool || "tool", {
            detail: detail || (known ? undefined : ""),
            status: started ? "running" : event.ok === false ? "failed" : "done",
            owner: agent.id, weight: 1.5,
          });
          this.link(agent.id, id, "tool", { status: started ? "running" : "done" });
          agent.status = "running";
          agent.pulseAt = Date.now();
          if (event.input && event.input.path) {
            const write = writesFiles(event.tool);
            this.touchFile(event.input.path, id, write ? "edit" : "reads", { synergy: write });
          }
          if (event.output && typeof event.output === "object" && writesFiles(event.tool)) {
            for (const path of changedPaths(event.output)) this.touchFile(path, id, "changes");
            const outputPath = event.output.path || event.output.changed_path;
            if (outputPath) this.touchFile(outputPath, id, "changes");
          }
          this.status = event.message || `${agent.label} is using ${event.tool || "a tool"}.`;
          break;
        }
        case "swarm_agent_end": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const agent = this.ensureSwarmAgent(swarm.key, { id: event.agent, label: event.label });
          if (!agent) break;
          agent.status = event.ok === false || mapAgentStatus(event.status) === "failed"
            ? "failed" : mapAgentStatus(event.status || "done");
          agent.detail = clip(event.error || event.summary
            || outputDetail(event.output) || agent.detail || "", MAX_DETAIL);
          agent.pulseAt = Date.now();
          const thought = this.nodes.get(`thought:${swarm.key}:${event.agent}`);
          if (thought) {
            thought.status = agent.status;
            thought.pulseAt = Date.now();
          }
          if (event.error) this.status = `${agent.label} failed: ${oneLine(event.error, 90)}`;
          else this.status = `${agent.label} finished.`;
          break;
        }
        case "swarm_message": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const from = event.from === "operator"
            ? (this.active || this.root || this.ensureRoot().id)
            : this.agentNode(swarm.key, event.from) || swarm.node;
          const to = event.to === "leader" || !event.to
            ? swarm.node
            : this.agentNode(swarm.key, event.to) || swarm.node;
          this.link(from, to, "message", {
            label: event.message_kind || "message",
            detail: event.text || "",
            weight: 1.2,
          });
          this.status = event.message || "Swarm agents exchanged a message.";
          break;
        }
        case "swarm_review": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const reviewer = this.agentNode(swarm.key, event.reviewer);
          const target = this.agentNode(swarm.key, event.target);
          if (reviewer && target) {
            this.link(reviewer, target, "review", {
              label: event.score !== undefined ? `${event.score}/5` : "review",
              detail: Array.isArray(event.issues) ? event.issues.join("; ") : "",
              status: event.score !== undefined && Number(event.score) >= 4 ? "done" : "warning",
            });
          }
          this.phase = "review";
          this.status = event.message || "A peer review was recorded.";
          break;
        }
        case "swarm_memory": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          const id = `memory:${swarm.key}`;
          const node = this.ensureNode(id, "memory", "Shared memory", { status: "running" });
          if (node) {
            node.detail = clip(`${event.action === "delete" ? "removed" : "updated"}: ${event.key || "entry"}`,
              MAX_DETAIL);
            node.pulseAt = Date.now();
          }
          this.link(swarm.node, id, "memory");
          this.status = event.message || "Swarm memory updated.";
          break;
        }
        case "swarm_verify": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          this.counters.verify += 1;
          const id = `verify:${swarm.key}:${this.counters.verify}`;
          this.ensureNode(id, "verify", event.command || "Check", {
            detail: event.output || "", status: event.ok === false ? "failed" : "done",
            weight: 1.7,
          });
          this.link(swarm.node, id, "verify", {
            label: event.check_kind || "check",
            status: event.ok === false ? "failed" : "done",
          });
          this.phase = "verify";
          this.status = event.message || `Check ${event.ok === false ? "failed" : "passed"}.`;
          break;
        }
        case "swarm_conflict": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm);
          this.counters.conflict += 1;
          const path = normalPath(event.path || "");
          const id = `conflict:${swarm.key}:${this.counters.conflict}`;
          this.ensureNode(id, "conflict", path.split("/").pop() || "Conflict", {
            detail: `${event.first || "agent"} ↔ ${event.second || "agent"}${path ? ` · ${path}` : ""}`,
            status: "failed", path, weight: 2,
          });
          this.link(swarm.node, id, "conflict", { status: "failed" });
          if (path) {
            this.touchFile(path, id, "conflict", { synergy: false });
          }
          if (event.first) {
            const first = this.agentNode(swarm.key, event.first);
            if (first) this.link(id, first, "conflict", { label: "first" });
          }
          if (event.second) {
            const second = this.agentNode(swarm.key, event.second);
            if (second) this.link(id, second, "conflict", { label: "second" });
          }
          this.status = event.message || `Conflict on ${path || "a file"}.`;
          break;
        }
        case "swarm_end": {
          const swarm = this.ensureSwarm(event.swarm || this.lastSwarm, { phase: "synthesis" });
          const node = this.nodes.get(swarm.node);
          if (node) {
            node.status = event.ok === false ? "failed" : "done";
            node.detail = clip(event.summary || node.detail || "", MAX_DETAIL);
          }
          if (Array.isArray(event.agents)) {
            for (const agent of event.agents) {
              const member = this.agentNode(swarm.key, agent.id || agent.agent || agent.label);
              if (!member) continue;
              const memberNode = this.nodes.get(member);
              if (memberNode) {
                memberNode.status = mapAgentStatus(agent.status || (agent.ok === false ? "failed" : "done"));
                memberNode.pulseAt = Date.now();
              }
            }
          }
          for (const path of Array.isArray(event.changed_files) ? event.changed_files : []) {
            this.touchFile(path, "", "changed");
          }
          for (const check of Array.isArray(event.verification) ? event.verification : []) {
            if (!check || !check.command) continue;
            this.counters.verify += 1;
            const verifyId = `verify:${swarm.key}:${this.counters.verify}`;
            this.ensureNode(verifyId, "verify", check.command, {
              detail: check.output || "", status: check.ok === false ? "failed" : "done",
            });
            this.link(swarm.node, verifyId, "verify", { label: check.kind || "check" });
          }
          this.counters.result += 1;
          const resultId = `result:${swarm.key}`;
          this.ensureNode(resultId, "result", "Synthesis", {
            detail: outputDetail(event.output) || event.summary || event.error || "",
            status: event.ok === false ? "failed" : "done", weight: 2.8,
          });
          this.link(swarm.node, resultId, "synthesizes", { label: "result" });
          for (const agentId of swarm.agents.values()) {
            this.link(agentId, resultId, "contributes", { label: "contributes" });
          }
          this.phase = event.ok === false ? "failed" : "synthesis";
          this.status = event.message || "The swarm finished its synthesis.";
          break;
        }
        case "file_changed": {
          const path = normalPath(event.path || "");
          if (!path) break;
          const source = this.toolForActive() || this.active || this.root
            || this.ensureRoot().id;
          this.touchFile(path, source, event.deleted ? "delete" : "changes");
          this.status = `${event.deleted ? "Deleted" : "Changed"} ${path}.`;
          break;
        }
        case "permission_request": {
          if (!event.request_id) this.counters.tool += 1;
          const id = `gate:${event.request_id || this.counters.tool}`;
          this.ensureNode(id, "gate", "Permission", {
            detail: event.reason || event.tool || "Waiting for approval",
            status: "waiting", weight: 1.4,
          });
          this.link(this.active || this.root || this.ensureRoot().id, id, "gate");
          this.status = "Waiting for tool permission.";
          break;
        }
        case "permission_resolved": {
          const id = `gate:${event.request_id || ""}`;
          const node = this.nodes.get(id);
          if (node) {
            const allowed = event.decision === "allow" || event.decision === "allow_thread";
            node.status = allowed ? "done" : "failed";
            node.detail = event.decision === "allow_thread" ? "Approved for this thread"
              : allowed ? "Approved once" : "Not approved";
            node.pulseAt = Date.now();
          }
          this.status = event.decision === "deny"
            ? "The tool call was not approved." : "The tool call was approved.";
          break;
        }
        case "run_completed":
        case "run_failed":
        case "run_cancelled": {
          const root = this.ensureRoot();
          const failed = type === "run_failed";
          const cancelled = type === "run_cancelled";
          const terminal = failed ? "failed" : cancelled ? "queued" : "done";
          for (const node of this.nodes.values()) {
            if (node.status === "running") node.status = terminal;
            else if (node.status === "waiting") node.status = "queued";
          }
          root.status = terminal;
          root.pulseAt = Date.now();
          this.activeTool = "";
          this.phase = failed ? "failed" : cancelled ? "cancelled" : "complete";
          this.status = failed ? "The run failed."
            : cancelled ? "The run was cancelled." : "Run complete.";
          break;
        }
        default:
          break;
      }
      this.updated += 1;
      return this;
    }

    toolForActive() {
      return this.activeTool && this.nodes.has(this.activeTool) ? this.activeTool : "";
    }

    applyMemberPlan(swarmKey, agentId, plan) {
      const steps = Array.isArray(plan) ? plan.slice(0, 8) : [];
      const done = steps.filter(step => step && step.status === "done").length;
      this.touchNode(agentId, { detail: `Plan ${done}/${steps.length}`, pulse: false });
      steps.forEach((step, index) => {
        const text = typeof step === "string" ? step : (step && (step.text || step.step)) || "";
        const status = step && step.status === "done" ? "done"
          : step && step.status === "active" ? "running"
            : step && step.status === "failed" ? "failed" : "queued";
        const id = `step:${swarmKey}:${agentId}:${index}`;
        this.ensureNode(id, "step", text || `Step ${index + 1}`, {
          detail: text || "", status, weight: 1.1,
        });
        this.link(agentId, id, "step", { label: `step ${index + 1}` });
      });
      for (let index = steps.length; index < 8; index += 1) {
        this.removeNode(`step:${swarmKey}:${agentId}:${index}`);
      }
    }

    snapshot() {
      return {
        phase: this.phase,
        status: this.status,
        nodes: [...this.nodes.values()].map(node => ({
          id: node.id, kind: node.kind, label: node.label, detail: node.detail,
          status: node.status, path: node.path, owner: node.owner,
        })),
        edges: [...this.edges.values()].map(edge => ({
          id: edge.id, source: edge.source, target: edge.target,
          kind: edge.kind, label: edge.label, status: edge.status,
          detail: edge.detail,
        })),
      };
    }
  }

  /* -- renderer ------------------------------------------------------------- */

  function mount(canvas, options = {}) {
    if (!canvas || typeof canvas.getContext !== "function") return null;
    const context = canvas.getContext("2d");
    if (!context) return null;
    const model = options.model || new GraphModel();
    const reduceMotion = Boolean(window.matchMedia
      && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    const state = {
      visible: false, paused: false, hover: "", hoverEdge: "", selected: "",
      selectedEdge: "", dragging: false, pinched: false, pointers: new Map(),
      pinch: null, lastX: 0, lastY: 0, moved: 0, yaw: -0.55, pitch: 0.36, zoom: 1,
      spinYaw: 0, spinPitch: 0, zoomGoal: 1, cameraTween: null,
      frame: 0, last: 0, width: 0, height: 0, dpr: 1, dirty: true,
      projected: [], colors: null, colorsAt: 0, announcedStatus: "",
      announcedAt: 0, ariaLabel: "", metrics: viewMetrics(1, 1, 0), metricCount: -1,
      cosY: 1, sinY: 0, cosX: 1, sinX: 0, ox: 0, oy: 0,
      nodesCache: [], edgesCache: [], edgePaths: [], cacheVersion: -1,
      settled: false, stillFrames: 0, maxSpeed: 0, flowCount: 0,
      sinceUpdate: 0, userZoom: false, pointsById: new Map(),
      geometryById: new Map(), simGrid: new Map(), simBuckets: [],
      conGrid: new Map(), conBuckets: [], orbit: [],
      bgPoint: { x: 0, y: 0, scale: 0, depth: 0 },
      arrowPoint: { x: 0, y: 0, scale: 0, depth: 0 },
      packetPoint: { x: 0, y: 0, scale: 0, depth: 0 },
      beforePoint: { x: 0, y: 0, scale: 0, depth: 0 },
      flowPoint: { x: 0, y: 0, scale: 0, depth: 0 },
      edgePoint: { x: 0, y: 0, scale: 0, depth: 0 },
      labelBoxes: [], labelBoxPool: [], labelBoxUsed: 0,
      labelBuckets: [[], [], [], []], activeFlows: [],
      bgGlow: null, bgGlowKey: "", countNodes: -1, countEdges: -1, ariaKey: "",
      deltaQueue: new Map(), deltaTimer: 0, dust: [],
    };
    /* Deterministic parallax dust, so the scene gains depth without a random
       source and without any per-frame allocation. */
    let dustSeed = 0x9e3779b9;
    const nextDust = () => {
      dustSeed = (Math.imul(dustSeed, 1664525) + 1013904223) >>> 0;
      return dustSeed / 4294967296;
    };
    for (let index = 0; index < 64; index += 1) {
      const angle = nextDust() * Math.PI * 2;
      const radius = 150 + nextDust() * 290;
      state.dust.push({
        x: Math.cos(angle) * radius,
        y: (nextDust() * 2 - 1) * 190,
        z: Math.sin(angle) * radius,
        phase: nextDust() * Math.PI * 2,
      });
    }
    const glowCache = new Map();
    const labelWidths = new Map();
    const canvasAbort = typeof AbortController === "function" ? new AbortController() : null;
    const listen = (target, type, handler, extra) => target.addEventListener(
      type, handler, canvasAbort ? { ...(extra || {}), signal: canvasAbort.signal } : extra);

    function color(name) {
      const value = state.colors && state.colors[name];
      return value || "CanvasText";
    }

    function palette() {
      const now = Date.now();
      if (state.colors && now - state.colorsAt < 1500) return state.colors;
      const styles = window.getComputedStyle
        ? window.getComputedStyle(document.documentElement) : null;
      const read = (name, fallback) => {
        const value = styles ? styles.getPropertyValue(name).trim() : "";
        return value || fallback;
      };
      state.colors = {
        bg: read("--graph-bg", read("--panel-soft", "Canvas")),
        panel: read("--panel", "Canvas"),
        text: read("--text", "CanvasText"),
        muted: read("--muted", "GrayText"),
        border: read("--border", "GrayText"),
        accent: read("--accent", "Highlight"),
        accentSoft: read("--accent-soft", "transparent"),
        edge: read("--graph-edge", read("--border-bright", "GrayText")),
        task: read("--graph-task", read("--accent-strong", "Highlight")),
        leader: read("--graph-leader", read("--violet", "Highlight")),
        agent: read("--graph-agent", read("--series-2", "Highlight")),
        thought: read("--graph-thought", read("--syntax-type", "Highlight")),
        answer: read("--graph-answer", read("--syntax-string", "Highlight")),
        tool: read("--graph-tool", read("--syntax-function", "Highlight")),
        file: read("--graph-file", read("--success", "Highlight")),
        plan: read("--graph-plan", read("--warning", "Highlight")),
        step: read("--graph-step", read("--syntax-variable", "Highlight")),
        verify: read("--graph-verify", read("--syntax-constant", "Highlight")),
        conflict: read("--graph-conflict", read("--danger", "Highlight")),
        result: read("--graph-result", read("--success", "Highlight")),
        memory: read("--graph-memory", read("--syntax-keyword", "Highlight")),
        gate: read("--graph-gate", read("--warning", "Highlight")),
        message: read("--graph-message", read("--muted", "GrayText")),
        success: read("--success", "Highlight"),
        danger: read("--danger", "Highlight"),
        warning: read("--warning", "Highlight"),
        font: read("--font-sans", "sans-serif"),
      };
      state.colorsAt = now;
      return state.colors;
    }

    function kindColor(node) {
      const key = KIND_TOKENS[node.kind] || "tool";
      return color(key);
    }

    function edgeColor(edge) {
      switch (edge.kind) {
        case "synergy": return color("warning");
        case "review": return color("warning");
        case "message": return color("message");
        case "depends": return color("agent");
        case "file": return color("file");
        case "contributes": return color("success");
        case "synthesizes": return color("result");
        case "conflict": return color("danger");
        case "thought": return color("thought");
        default: return color("edge");
      }
    }

    function resize() {
      const rect = canvas.getBoundingClientRect();
      const width = Math.max(1, Math.round(rect.width || canvas.clientWidth || 1));
      const height = Math.max(1, Math.round(rect.height || canvas.clientHeight || 1));
      const wanted = Math.min(2, window.devicePixelRatio || 1);
      const scaled = backingScale(width, height, wanted);
      if (state.width === width && state.height === height
        && state.dpr === scaled.ratio) return;
      state.width = width;
      state.height = height;
      state.dpr = scaled.ratio;
      canvas.width = scaled.width;
      canvas.height = scaled.height;
      refreshMetrics(true);
      if (!state.userZoom) {
        state.zoom = fitZoom();
        state.zoomGoal = state.zoom;
      }
      state.dirty = true;
    }

    function refreshMetrics(force = false) {
      if (!force && state.metricCount === model.nodes.size
          && state.width && state.height) return;
      state.metrics = viewMetrics(state.width, state.height, model.nodes.size);
      state.metricCount = model.nodes.size;
      state.settled = false;
      state.stillFrames = 0;
      state.sinceUpdate = 0;
      if (force && !state.userZoom) {
        state.zoom = fitZoom();
        state.zoomGoal = state.zoom;
      }
    }

    function fitZoom() {
      const span = Math.max(120, state.metrics.maxRadius * 2.15);
      return clamp(Math.min(state.width, state.height) / span, 0.55, 1.5);
    }

    function prepareCamera() {
      state.cosY = Math.cos(state.yaw);
      state.sinY = Math.sin(state.yaw);
      state.cosX = Math.cos(state.pitch);
      state.sinX = Math.sin(state.pitch);
      state.ox = state.width / 2;
      state.oy = state.height / 2 - 6;
    }

    function syncCache() {
      if (state.cacheVersion === model.updated
          && state.nodesCache.length === model.nodes.size) return;
      state.nodesCache = [...model.nodes.values()];
      state.edgesCache = [...model.edges.values()];
      state.cacheVersion = model.updated;
      refreshMetrics();
    }

    function projectInto(x, y, z, out) {
      const rx = x * state.cosY - z * state.sinY;
      const rz = x * state.sinY + z * state.cosY;
      const ry = y * state.cosX - rz * state.sinX;
      const depth = y * state.sinX + rz * state.cosX;
      const fov = 660;
      const scale = fov / Math.max(80, fov + depth);
      out.x = state.ox + rx * scale * state.zoom;
      out.y = state.oy + ry * scale * state.zoom;
      out.scale = scale * state.zoom;
      out.depth = depth;
      return out;
    }

    function project(x, y, z) {
      return projectInto(x, y, z, { x: 0, y: 0, scale: 0, depth: 0 });
    }

    function spatialBucket(grid, pool, key) {
      let bucket = grid.get(key);
      if (bucket) return bucket;
      bucket = pool[grid.size];
      if (!bucket) { bucket = []; pool.push(bucket); }
      else bucket.length = 0;
      grid.set(key, bucket);
      return bucket;
    }

    function nodeRadius(node, point) {
      const metrics = state.metrics;
      return Math.max(2.5, Math.min(metrics.maxNodeRadius,
        (4 + Math.min(6, node.weight) * 1.05) * point.scale * metrics.nodeScale));
    }

    /* Move a node by a screen-space offset.  The camera basis maps screen right
       and up back into world space, so bounds and collisions work at any orbit. */
    function pushByScreen(node, dx, dy, scale) {
      const inverse = 1 / Math.max(0.15, scale);
      node.x += (state.cosY * dx - state.sinX * state.sinY * dy) * inverse;
      node.y += (state.cosX * dy) * inverse;
      node.z += (-state.sinY * dx - state.sinX * state.cosY * dy) * inverse;
    }

    function clearDeltas() {
      if (state.deltaTimer) {
        clearTimeout(state.deltaTimer);
        state.deltaTimer = 0;
      }
      state.deltaQueue.clear();
    }

    /* Token deltas arrive tens of times per second.  Buffer them per speaker and
       apply the accumulated text a few times per second, so streaming text does
       not rebuild the model and restart the layout on every token. */
    function flushDeltas() {
      state.deltaTimer = 0;
      if (!state.deltaQueue.size) return;
      const queued = [...state.deltaQueue.values()];
      state.deltaQueue.clear();
      for (const item of queued) model.push({ ...item.event, text: item.text });
      state.settled = false;
      state.stillFrames = 0;
      state.sinceUpdate = 0;
      refreshMetrics();
      state.dirty = true;
    }

    function queueDelta(event) {
      const key = `${event.type}|${event.agent || ""}|${event.round || 0}|${event.phase || ""}`;
      let item = state.deltaQueue.get(key);
      if (!item) {
        item = { event, text: "" };
        state.deltaQueue.set(key, item);
      }
      item.event = event;
      item.text = `${item.text}${event.text || ""}`.slice(-MAX_DETAIL);
      if (!state.deltaTimer) {
        const schedule = (typeof window !== "undefined" && window.setTimeout)
          ? window.setTimeout.bind(window) : setTimeout;
        state.deltaTimer = schedule(flushDeltas, 140);
      }
    }

    function simulate(seconds) {
      syncCache();
      const nodes = state.nodesCache;
      if (!nodes.length) return;
      prepareCamera();
      const spacing = state.metrics.spacing;
      const repulsion = 26000 * spacing * spacing;
      const cell = Math.max(42, 120 * spacing);
      state.maxSpeed = 0;

      /* Spatial hash: only nearby nodes exchange repulsion.  A 3D neighbour
         sweep keeps 180 nodes cheap enough to leave room for drawing. */
      const grid = state.simGrid;
      grid.clear();
      for (let index = 0; index < nodes.length; index += 1) {
        const node = nodes[index];
        const key = gridHash(Math.floor(node.x / cell), Math.floor(node.y / cell),
          Math.floor(node.z / cell));
        spatialBucket(grid, state.simBuckets, key).push(index);
      }
      for (let index = 0; index < nodes.length; index += 1) {
        const a = nodes[index];
        const cx = Math.floor(a.x / cell);
        const cy = Math.floor(a.y / cell);
        const cz = Math.floor(a.z / cell);
        for (let dxCell = -1; dxCell <= 1; dxCell += 1) {
          for (let dyCell = -1; dyCell <= 1; dyCell += 1) {
            for (let dzCell = -1; dzCell <= 1; dzCell += 1) {
              const bucket = grid.get(gridHash(cx + dxCell, cy + dyCell, cz + dzCell));
              if (!bucket) continue;
              for (const other of bucket) {
                if (other <= index) continue;
                const b = nodes[other];
                let dx = a.x - b.x;
                let dy = a.y - b.y;
                let dz = a.z - b.z;
                let distance2 = dx * dx + dy * dy + dz * dz;
                if (distance2 < 25) {
                  dx += (index - other) || 1;
                  dy += 0.5;
                  dz += 0.7;
                  distance2 = dx * dx + dy * dy + dz * dz;
                }
                const distance = Math.sqrt(distance2) || 1;
                const force = repulsion / Math.max(160, distance2);
                dx = (dx / distance) * force;
                dy = (dy / distance) * force;
                dz = (dz / distance) * force;
                a.vx += dx; a.vy += dy; a.vz += dz;
                b.vx -= dx; b.vy -= dy; b.vz -= dz;
              }
            }
          }
        }
      }
      for (const edge of state.edgesCache) {
        const a = model.nodes.get(edge.source);
        const b = model.nodes.get(edge.target);
        if (!a || !b) continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const distance = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
        const rest = (edge.kind === "thought" ? 54
          : edge.kind === "file" ? 96
            : edge.kind === "synergy" ? 120
              : edge.kind === "member" ? 90 : 86) * spacing;
        const strength = (edge.kind === "member" ? 1.8 : 1.1) * Math.min(2, edge.weight);
        const force = (distance - rest) * strength;
        const nx = (dx / distance) * force;
        const ny = (dy / distance) * force;
        const nz = (dz / distance) * force;
        a.vx += nx; a.vy += ny; a.vz += nz;
        b.vx -= nx; b.vy -= ny; b.vz -= nz;
      }
      const maxRadius = state.metrics.maxRadius;
      const damping = Math.pow(0.88, Math.min(0.05, Math.max(0.001, seconds)) * 60);
      const step = Math.min(0.05, Math.max(0.001, seconds));
      for (const node of nodes) {
        node.vx -= node.x * 0.00055;
        node.vy -= node.y * 0.00055;
        node.vz -= node.z * 0.00055;
        node.vx *= damping;
        node.vy *= damping;
        node.vz *= damping;
        const speed = Math.hypot(node.vx, node.vy, node.vz);
        if (speed > 170) {
          const scale = 170 / speed;
          node.vx *= scale; node.vy *= scale; node.vz *= scale;
        }
        if (speed > state.maxSpeed) state.maxSpeed = speed;
        node.x += node.vx * step;
        node.y += node.vy * step;
        node.z += node.vz * step;
        const radius = Math.hypot(node.x, node.y, node.z);
        if (radius > maxRadius) {
          const scale = maxRadius / radius;
          node.x *= scale; node.y *= scale; node.z *= scale;
        }
      }
    }

    /* Screen-space boundary steering and anti-collision.  Nodes are projected
       once, pushed out of the padded viewport and out of each other, then the
       cached projections feed the renderer and hit testing. */
    function constrain() {
      syncCache();
      prepareCamera();
      const metrics = state.metrics;
      const nodes = state.nodesCache;
      if (!nodes.length) {
        state.projected = [];
        state.pointsById.clear();
        state.geometryById.clear();
        state.edgePaths = [];
        return;
      }
      const points = state.projected;
      points.length = 0;
      const pointsById = state.pointsById;
      for (const node of nodes) {
        let point = pointsById.get(node.id);
        if (!point) {
          point = { x: 0, y: 0, scale: 0, depth: 0 };
          pointsById.set(node.id, point);
        }
        projectInto(node.x, node.y, node.z, point);
        point.node = node;
        point.radius = nodeRadius(node, point);
        points.push(point);
      }
      if (pointsById.size !== nodes.length) {
        for (const key of pointsById.keys()) {
          if (!model.nodes.has(key)) pointsById.delete(key);
        }
      }
      const bounds = {
        left: metrics.bounds.left,
        right: state.width - metrics.bounds.right,
        top: metrics.bounds.top,
        bottom: state.height - metrics.bounds.bottom,
      };
      const bound = point => {
        let dx = 0;
        let dy = 0;
        if (point.x - point.radius < bounds.left) dx = bounds.left - (point.x - point.radius);
        else if (point.x + point.radius > bounds.right) dx = bounds.right - (point.x + point.radius);
        if (point.y - point.radius < bounds.top) dy = bounds.top - (point.y - point.radius);
        else if (point.y + point.radius > bounds.bottom) dy = bounds.bottom - (point.y + point.radius);
        if (!dx && !dy) return false;
        const factor = 0.65;
        pushByScreen(point.node, dx * factor, dy * factor, point.scale);
        point.x += dx * factor;
        point.y += dy * factor;
        return true;
      };
      for (const point of points) bound(point);

      const cell = Math.max(16, metrics.maxNodeRadius * 2 + 8);
      const grid = state.conGrid;
      grid.clear();
      for (let index = 0; index < points.length; index += 1) {
        const point = points[index];
        const bucket = gridHash(Math.floor(point.x / cell), Math.floor(point.y / cell), 0);
        spatialBucket(grid, state.conBuckets, bucket).push(index);
      }
      const passes = state.settled ? 1 : 2;
      for (let pass = 0; pass < passes; pass += 1) {
        for (let index = 0; index < points.length; index += 1) {
          const a = points[index];
          const cx = Math.floor(a.x / cell);
          const cy = Math.floor(a.y / cell);
          for (let dxCell = -1; dxCell <= 1; dxCell += 1) {
            for (let dyCell = -1; dyCell <= 1; dyCell += 1) {
              const bucket = grid.get(gridHash(cx + dxCell, cy + dyCell, 0));
              if (!bucket) continue;
              for (const other of bucket) {
                if (other <= index) continue;
                const b = points[other];
                const dx = b.x - a.x;
                const dy = b.y - a.y;
                const minimum = a.radius + b.radius + 3;
                const distance2 = dx * dx + dy * dy;
                if (distance2 >= minimum * minimum) continue;
                const distance = Math.sqrt(distance2);
                const nx = distance > 0.01 ? dx / distance : 1;
                const ny = distance > 0.01 ? dy / distance : 0;
                const push = (minimum - distance) * 0.5;
                pushByScreen(a.node, -nx * push, -ny * push, a.scale);
                pushByScreen(b.node, nx * push, ny * push, b.scale);
                a.x -= nx * push;
                a.y -= ny * push;
                b.x += nx * push;
                b.y += ny * push;
              }
            }
          }
        }
      }
      for (const point of points) bound(point);
      points.sort((a, b) => b.depth - a.depth);

      /* Cache the projected 3D arc once per frame for drawing, hit testing and
         flow packets, and order links far-to-near for a stable depth read.
         Geometry and sample points are reused across frames. */
      const edgePaths = state.edgePaths;
      edgePaths.length = 0;
      const geometries = state.geometryById;
      for (const edge of state.edgesCache) {
        const geometry = edgeGeometry(edge, geometries.get(edge.id));
        if (geometry) {
          geometries.set(edge.id, geometry);
          edgePaths.push(geometry);
        } else geometries.delete(edge.id);
      }
      if (geometries.size > edgePaths.length + 64) {
        for (const id of geometries.keys()) {
          if (!model.edges.has(id)) geometries.delete(id);
        }
      }
      edgePaths.sort((a, b) => b.depth - a.depth);
      state.edgePaths = edgePaths;
    }

    function drawBackground(now) {
      const colors = palette();
      context.fillStyle = colors.bg;
      context.fillRect(0, 0, state.width, state.height);
      const glowKey = `${state.width}x${state.height}:${colors.accentSoft}`;
      let glow = state.bgGlow;
      if (!glow || state.bgGlowKey !== glowKey) {
        glow = context.createRadialGradient(
          state.width * 0.3, state.height * 0.16, 8,
          state.width * 0.3, state.height * 0.16, Math.max(state.width, state.height) * 0.86);
        glow.addColorStop(0, colors.accentSoft);
        glow.addColorStop(1, "transparent");
        state.bgGlow = glow;
        state.bgGlowKey = glowKey;
      }
      context.globalAlpha = 0.55;
      context.fillStyle = glow;
      context.fillRect(0, 0, state.width, state.height);
      context.fillStyle = colors.muted;
      const scratch = state.bgPoint;
      for (const mote of state.dust) {
        projectInto(mote.x, mote.y, mote.z, scratch);
        if (scratch.scale <= 0.1) continue;
        const twinkle = reduceMotion ? 0.7 : 0.55 + 0.45 * Math.sin(now / 1400 + mote.phase);
        context.globalAlpha = clamp(0.035 + scratch.scale * 0.14 * twinkle, 0, 0.22);
        context.beginPath();
        context.arc(scratch.x, scratch.y, Math.max(0.5, scratch.scale * 1.2), 0, Math.PI * 2);
        context.fill();
      }
      context.globalAlpha = 0.28;
      context.strokeStyle = colors.border;
      context.lineWidth = 1;
      const orbitBase = Math.max(70, state.metrics.maxRadius);
      if (!state.orbit.length) {
        for (let index = 0; index <= 72; index += 1) {
          const angle = (index / 72) * Math.PI * 2;
          state.orbit.push({ x: Math.cos(angle), z: Math.sin(angle) });
        }
      }
      for (const factor of [0.34, 0.64, 0.98]) {
        const radius = orbitBase * factor;
        context.beginPath();
        for (let index = 0; index < state.orbit.length; index += 1) {
          const point = state.orbit[index];
          projectInto(point.x * radius, 0, point.z * radius, scratch);
          if (index === 0) context.moveTo(scratch.x, scratch.y);
          else context.lineTo(scratch.x, scratch.y);
        }
        context.stroke();
      }
      context.globalAlpha = 1;
      if (!model.nodes.size) {
        context.fillStyle = colors.text;
        context.textAlign = "center";
        context.textBaseline = "middle";
        context.font = `600 20px ${colors.font}`;
        context.fillText("3D Agents", state.width / 2, state.height / 2 - 14);
        context.fillStyle = colors.muted;
        context.font = `12px ${colors.font}`;
        context.fillText("Ask for a change to map the run as it happens.",
          state.width / 2, state.height / 2 + 14);
      }
    }

    function shouldLabel(node, point, selected) {
      if (selected) return true;
      if (["root", "task", "leader", "agent", "result", "conflict"].includes(node.kind)) return true;
      if (node.kind === "file" && node.weight >= 3) return true;
      if (["tool", "verify", "thought", "step", "plan", "memory"].includes(node.kind)) {
        return state.zoom > 1.15;
      }
      return state.zoom > 1.3;
    }

    function drawLabel(node, point, selected, boxes, now) {
      const colors = palette();
      const metrics = state.metrics;
      const age = reduceMotion || state.paused ? 1
        : clamp((now - node.bornAt) / 420, 0, 1);
      const appear = 1 - Math.pow(1 - age, 3);
      if (appear < 0.2 && !selected) return;
      const text = clip(node.label, metrics.count > 90 ? 22 : 30);
      const size = Math.max(12, metrics.labelSize
        + (node.kind === "root" || node.kind === "task" || selected ? 1 : 0));
      const font = `${selected ? 700 : 600} ${size}px ${colors.font}`;
      context.font = font;
      const key = `${font}|${text}`;
      let width = labelWidths.get(key);
      if (width === undefined) {
        width = context.measureText ? context.measureText(text).width : text.length * 7;
        if (labelWidths.size > MAX_LABEL_CACHE) labelWidths.clear();
        labelWidths.set(key, width);
      }
      const half = width / 2;
      const low = 8 + half;
      const high = state.width - 8 - half;
      const x = high > low ? clamp(point.x, low, high) : state.width / 2;
      const gap = Math.max(8, point.radius + 5);
      const above = point.y - gap;
      let below = above - size < 4 || above < metrics.bounds.top - 18;
      let y = below ? point.y + gap : above;
      if (below && y + size > state.height - metrics.bounds.bottom + 2) {
        below = false;
        y = above;
      }
      let box = state.labelBoxPool[state.labelBoxUsed];
      if (!box) box = state.labelBoxPool[state.labelBoxUsed] = { left: 0, right: 0, top: 0, bottom: 0 };
      box.left = x - half - 5; box.right = x + half + 5;
      box.top = (below ? y : y - size) - 4; box.bottom = (below ? y + size : y) + 5;
      if (!selected) {
        for (let index = 0; index < boxes.length; index += 1) {
          const other = boxes[index];
          if (!(box.right < other.left || box.left > other.right
              || box.bottom < other.top || box.top > other.bottom)) return;
        }
      }
      state.labelBoxUsed += 1;
      boxes.push(box);
      context.textAlign = "center";
      context.textBaseline = below ? "top" : "bottom";
      context.fillStyle = selected ? colors.accent : colors.text;
      context.globalAlpha = selected ? 1 : Math.min(1, 0.5 + point.scale * 0.6) * appear;
      context.fillText(text, x, y);
      context.globalAlpha = 1;
    }

    function glowSprite(value) {
      if (glowCache.has(value)) return glowCache.get(value);
      let sprite = null;
      try {
        if (typeof document !== "undefined" && document.createElement) {
          const piece = document.createElement("canvas");
          piece.width = 64;
          piece.height = 64;
          const paint = typeof piece.getContext === "function" ? piece.getContext("2d") : null;
          if (paint) {
            const glow = paint.createRadialGradient(32, 32, 0, 32, 32, 32);
            glow.addColorStop(0, value);
            glow.addColorStop(1, "transparent");
            paint.fillStyle = glow;
            paint.fillRect(0, 0, 64, 64);
            sprite = piece;
          }
        }
      } catch (error) {
        sprite = null;
      }
      if (glowCache.size > 48) glowCache.clear();
      glowCache.set(value, sprite);
      return sprite;
    }

    /* Build the quadratic arc in world space and cache its projected samples.
       A lateral offset in XZ plus a vertical lift makes the connector read as a
       real 3D pipeline: it curves and changes shape as the camera orbits. */
    function edgeGeometry(edge, existing) {
      const source = state.pointsById.get(edge.source);
      const target = state.pointsById.get(edge.target);
      if (!source || !target) return null;
      const a = source.node;
      const b = target.node;
      const dx = b.x - a.x;
      const dz = b.z - a.z;
      const spacing = state.metrics.spacing;
      const bend = (EDGE_ARC[edge.kind] || 12) * spacing;
      const lateral = bend * (edge.kind === "synergy" ? 0.7 : 0.45);
      let px = -dz;
      let pz = dx;
      const planar = Math.hypot(px, pz);
      if (planar < 0.001) {
        px = 1;
        pz = 0;
      } else {
        px /= planar;
        pz /= planar;
      }
      const sign = edge.kind === "synergy" ? 1 : (edge.arcSign || 1);
      const control = existing && existing.control ? existing.control : { x: 0, y: 0, z: 0 };
      control.x = (a.x + b.x) / 2 + px * lateral * sign;
      control.y = (a.y + b.y) / 2 + bend * sign;
      control.z = (a.z + b.z) / 2 + pz * lateral * sign;
      const steps = state.edgesCache.length > 300 ? 8
        : state.edgesCache.length > 160 ? 10 : 14;
      let samples = existing && existing.samples && existing.samples.length === steps + 1
        ? existing.samples : new Array(steps + 1);
      let depth = 0;
      for (let index = 0; index <= steps; index += 1) {
        const t = index / steps;
        const inverse = 1 - t;
        const x = inverse * inverse * a.x + 2 * inverse * t * control.x + t * t * b.x;
        const y = inverse * inverse * a.y + 2 * inverse * t * control.y + t * t * b.y;
        const z = inverse * inverse * a.z + 2 * inverse * t * control.z + t * t * b.z;
        let point = samples[index];
        if (!point) { point = samples[index] = { x: 0, y: 0, scale: 0, depth: 0 }; }
        projectInto(x, y, z, point);
        depth += point.depth;
      }
      const geometry = existing || {};
      geometry.edge = edge;
      geometry.source = source;
      geometry.target = target;
      geometry.control = control;
      geometry.samples = samples;
      geometry.mid = samples[Math.floor(samples.length / 2)];
      geometry.depth = depth / samples.length;
      geometry.fade = Math.min(1, (source.scale + target.scale) * 0.55);
      return geometry;
    }

    /* Resolution follows the cached projected samples, so hit testing, flow
       packets and labels do not re-evaluate the quadratic curve. */
    function sampleInto(geometry, t, out) {
      const samples = geometry.samples;
      if (!samples || !samples.length) {
        const source = geometry.source;
        out.x = source.x; out.y = source.y;
        out.scale = source.scale; out.depth = source.depth;
        return out;
      }
      if (samples.length === 1) {
        const sample = samples[0];
        out.x = sample.x; out.y = sample.y;
        out.scale = sample.scale; out.depth = sample.depth;
        return out;
      }
      const position = clamp(t, 0, 1) * (samples.length - 1);
      const index = Math.min(samples.length - 2, Math.floor(position));
      const fraction = position - index;
      const first = samples[index];
      const second = samples[index + 1];
      out.x = first.x + (second.x - first.x) * fraction;
      out.y = first.y + (second.y - first.y) * fraction;
      out.scale = first.scale + (second.scale - first.scale) * fraction;
      out.depth = first.depth + (second.depth - first.depth) * fraction;
      return out;
    }

    function sampleAt(geometry, t) {
      return sampleInto(geometry, t, { x: 0, y: 0, scale: 0, depth: 0 });
    }

    /* New links draw themselves along the cached arc instead of popping in. */
    function edgeReveal(edge, now) {
      if (reduceMotion || state.paused) return 1;
      const age = now - edge.bornAt;
      if (age >= 420) return 1;
      const progress = clamp(age / 420, 0, 1);
      return 1 - Math.pow(1 - progress, 3);
    }

    function flowActive(geometry, now) {
      if (state.paused || reduceMotion) return false;
      const edge = geometry.edge;
      if (geometry.source.node.status === "running"
          || geometry.target.node.status === "running") return true;
      if (now - edge.pulseAt < 2400) return true;
      if (IDLE_PHASES.has(model.phase)) return false;
      return FLOW_KINDS.has(edge.kind);
    }

    /* A narrow agent column gets fewer animated pipes, preserving the frame
       budget for layout and text; a wide window can show the full flow. */
    function flowBudget() {
      const area = Math.max(1, state.width * state.height);
      return Math.max(6, Math.min(MAX_FLOW_EDGES, Math.floor(area / 26000)));
    }

    /* Packets use the pre-rendered radial glow sprites instead of per-frame
       shadow blur, which is the most expensive canvas operation here. */
    function drawPacket(geometry, t, color, strength) {
      const packet = sampleInto(geometry, t, state.packetPoint);
      const before = sampleInto(geometry, Math.max(0, t - 0.025), state.beforePoint);
      const angle = Math.atan2(packet.y - before.y, packet.x - before.x);
      const sprite = glowSprite(color);
      const scale = clamp(packet.scale, 0.45, 1.45);
      if (sprite) {
        const size = (18 + state.metrics.spacing * 8) * scale * strength;
        context.globalAlpha = 0.32 * strength;
        context.drawImage(sprite, packet.x - size / 2, packet.y - size / 2, size, size);
      } else {
        context.globalAlpha = 0.28 * strength;
        context.fillStyle = color;
        context.beginPath();
        context.arc(packet.x, packet.y,
          (7 + state.metrics.spacing * 4) * scale * strength, 0, Math.PI * 2);
        context.fill();
      }
      const size = (6 + state.metrics.spacing * 2) * scale * strength;
      context.strokeStyle = color;
      context.lineWidth = 1.3;
      context.globalAlpha = 0.9 * strength;
      context.beginPath();
      context.moveTo(packet.x - Math.cos(angle - 0.55) * size,
        packet.y - Math.sin(angle - 0.55) * size);
      context.lineTo(packet.x, packet.y);
      context.lineTo(packet.x - Math.cos(angle + 0.55) * size,
        packet.y - Math.sin(angle + 0.55) * size);
      context.stroke();
      context.globalAlpha = 0.95 * strength;
      context.fillStyle = color;
      context.beginPath();
      context.arc(packet.x, packet.y,
        (2.2 + state.metrics.spacing * 0.7) * scale * strength, 0, Math.PI * 2);
      context.fill();
      context.globalAlpha = 1;
    }

    function drawFlow(geometry, now) {
      const edge = geometry.edge;
      const duration = edge.kind === "message" ? 1150
        : edge.kind === "synergy" ? 2100 : 1700;
      const offset = edge.phase === undefined
        ? (stringHash(edge.id) % 1000) / 1000 : edge.phase;
      const head = ((now / duration) + offset) % 1;
      const tail = Math.max(0, head - 0.24);
      const color = edgeColor(edge);
      context.strokeStyle = color;
      context.globalAlpha = 0.28;
      context.lineWidth = Math.max(1.2, Math.min(2.4, state.metrics.spacing * 1.8));
      context.lineCap = "round";
      context.beginPath();
      const linePoint = state.flowPoint;
      for (let index = 0; index <= 8; index += 1) {
        sampleInto(geometry, tail + (head - tail) * (index / 8), linePoint);
        if (index === 0) context.moveTo(linePoint.x, linePoint.y);
        else context.lineTo(linePoint.x, linePoint.y);
      }
      context.stroke();
      context.lineCap = "butt";
      const sprite = glowSprite(color);
      if (sprite) {
        for (let index = 1; index <= 3; index += 1) {
          sampleInto(geometry, (head - index * 0.05 + 1) % 1, linePoint);
          const scale = clamp(linePoint.scale, 0.45, 1.45);
          const size = (10 + state.metrics.spacing * 5) * scale * (1 - index * 0.18);
          context.globalAlpha = 0.34 - index * 0.07;
          context.drawImage(sprite, linePoint.x - size / 2, linePoint.y - size / 2, size, size);
        }
      }
      drawPacket(geometry, head, color, 1);
      if (edge.kind === "message" || edge.kind === "synergy") {
        drawPacket(geometry, (head + 0.5) % 1, color, 0.55);
      }
      context.globalAlpha = 1;
    }

    /* A small triangle at the target distinguishes a directed handoff, write,
       dependency or synthesis from the undirected synergy link. */
    function drawArrow(edge, geometry, alpha) {
      const target = geometry.target;
      const near = sampleInto(geometry, 0.9, state.arrowPoint);
      let dx = target.x - near.x;
      let dy = target.y - near.y;
      let length = Math.hypot(dx, dy);
      if (length < 0.01) {
        dx = target.x - geometry.source.x;
        dy = target.y - geometry.source.y;
        length = Math.hypot(dx, dy) || 1;
      }
      const ux = dx / length;
      const uy = dy / length;
      const size = Math.max(3.5, Math.min(7, 4.6 * state.metrics.spacing));
      const tipX = target.x - ux * (target.radius + 2);
      const tipY = target.y - uy * (target.radius + 2);
      const baseX = tipX - ux * size;
      const baseY = tipY - uy * size;
      const perpX = -uy * size * 0.5;
      const perpY = ux * size * 0.5;
      context.globalAlpha = alpha;
      context.fillStyle = edgeColor(edge);
      context.beginPath();
      context.moveTo(tipX, tipY);
      context.lineTo(baseX + perpX, baseY + perpY);
      context.lineTo(baseX - perpX, baseY - perpY);
      context.fill();
      context.globalAlpha = 1;
    }

    function draw() {
      if (!state.width || !state.height) return;
      prepareCamera();
      syncCache();
      if (!state.projected.length && model.nodes.size) constrain();
      const colors = palette();
      context.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
      context.clearRect(0, 0, state.width, state.height);
      context.save();
      context.beginPath();
      context.rect(0, 0, state.width, state.height);
      context.clip();
      drawBackground(performance.now());

      const projected = state.projected;
      const now = Date.now();
      const edgeWidth = Math.max(0.8, Math.min(1.8, state.metrics.spacing * 1.6));

      for (const geometry of state.edgePaths) {
        const edge = geometry.edge;
        const { source, samples } = geometry;
        const edgeSelected = edge.id === state.selectedEdge;
        const linked = edge.source === state.selected || edge.target === state.selected
          || edge.source === state.hover || edge.target === state.hover;
        const recent = state.paused || reduceMotion ? 0
          : Math.max(0, Math.min(1, 1 - (now - edge.pulseAt) / 1200));
        const alpha = edgeSelected ? 0.9 : Math.max(0.06,
          Math.min(0.72, 0.14 + geometry.fade * 0.34 + recent * 0.3 + (linked ? 0.16 : 0)));
        const reveal = edgeReveal(edge, now);
        const targetIndex = reveal * (samples.length - 1);
        const whole = Math.floor(targetIndex);
        context.strokeStyle = edgeColor(edge);
        context.globalAlpha = alpha;
        context.lineWidth = edgeWidth * (edgeSelected ? 2.1 : linked ? 1.45 : 1)
          * (edge.kind === "member" || edge.kind === "synergy" ? 1.3 : 1);
        context.setLineDash(edge.kind === "depends" || edge.kind === "message"
          ? DASH_PATTERN : SOLID_PATTERN);
        context.lineDashOffset = -((now / 55 + edge.id.length) % 9);
        context.beginPath();
        context.moveTo(source.x, source.y);
        for (let index = 1; index <= whole; index += 1) {
          context.lineTo(samples[index].x, samples[index].y);
        }
        if (whole < samples.length - 1) {
          const partial = sampleInto(geometry, reveal, state.edgePoint);
          context.lineTo(partial.x, partial.y);
        }
        context.stroke();
        context.setLineDash(SOLID_PATTERN);
        context.globalAlpha = 1;
        if (edge.kind !== "synergy" && reveal > 0.97) {
          drawArrow(edge, geometry, Math.min(0.95, alpha + 0.12));
        }
      }

      const budget = flowBudget();
      const activeFlows = state.activeFlows;
      activeFlows.length = 0;
      for (let index = state.edgePaths.length - 1;
        index >= 0 && activeFlows.length < budget; index -= 1) {
        const geometry = state.edgePaths[index];
        if (!flowActive(geometry, now)) continue;
        activeFlows.push(geometry);
      }
      for (let index = activeFlows.length - 1; index >= 0; index -= 1) {
        drawFlow(activeFlows[index], now);
      }
      if (state.selectedEdge && !state.paused && !reduceMotion) {
        const selectedPath = state.geometryById.get(state.selectedEdge);
        if (selectedPath && !activeFlows.includes(selectedPath)) {
          drawFlow(selectedPath, now);
        }
      }
      state.flowCount = activeFlows.length;

      for (const point of projected) {
        const node = point.node;
        const selected = node.id === state.selected;
        const hovered = node.id === state.hover;
        const recent = state.paused || reduceMotion ? 0
          : Math.max(0, Math.min(1, 1 - (now - node.pulseAt) / 950));
        const base = kindColor(node);
        const age = reduceMotion || state.paused ? 1 : clamp((now - node.bornAt) / 420, 0, 1);
        const appear = 1 - Math.pow(1 - age, 3);
        const alpha = Math.max(0.3, Math.min(1,
          (0.25 + point.scale * 0.95) * (0.4 + 0.6 * appear)));
        const radius = Math.max(1.5, point.radius * (0.45 + 0.55 * appear));
        if (!reduceMotion && !state.paused) {
          const ripple = (now - node.pulseAt) / 900;
          if (ripple >= 0 && ripple < 1.35) {
            context.strokeStyle = base;
            context.lineWidth = 1.2;
            for (let wave = 0; wave < 2; wave += 1) {
              const waveAge = ripple - wave * 0.35;
              if (waveAge < 0 || waveAge > 1) continue;
              context.globalAlpha = (1 - waveAge) * (1 - waveAge) * 0.3;
              context.beginPath();
              context.arc(point.x, point.y, radius + 4 + waveAge * 24, 0, Math.PI * 2);
              context.stroke();
            }
          }
        }
        if (selected || hovered) {
          const pulse = reduceMotion ? 0 : (Math.sin(now / 260 + node.id.length) + 1) * 1.2;
          context.globalAlpha = selected ? 0.42 : 0.28;
          context.strokeStyle = selected ? colors.accent : base;
          context.lineWidth = selected ? 2.2 : 1.4;
          context.beginPath();
          context.arc(point.x, point.y, radius + 5 + pulse, 0, Math.PI * 2);
          context.stroke();
        }
        context.globalAlpha = Math.min(0.5, 0.2 + recent * 0.5) * Math.max(0.35, appear);
        const sprite = glowSprite(base);
        if (sprite) {
          const size = radius * 5.6;
          context.drawImage(sprite, point.x - size / 2, point.y - size / 2, size, size);
        } else if (context.createRadialGradient) {
          const halo = context.createRadialGradient(point.x, point.y, 0, point.x, point.y, radius * 2.8);
          halo.addColorStop(0, base);
          halo.addColorStop(1, "transparent");
          context.fillStyle = halo;
          context.beginPath();
          context.arc(point.x, point.y, radius * 2.8, 0, Math.PI * 2);
          context.fill();
        }

        context.globalAlpha = alpha;
        context.fillStyle = colors.panel;
        context.beginPath();
        context.arc(point.x, point.y, radius + 1.6, 0, Math.PI * 2);
        context.fill();
        context.fillStyle = base;
        context.beginPath();
        context.arc(point.x, point.y, radius, 0, Math.PI * 2);
        context.fill();
        if (node.status === "failed" || node.status === "done" || node.status === "running") {
          context.strokeStyle = node.status === "failed" ? colors.danger
            : node.status === "done" ? colors.success : colors.accent;
          context.lineWidth = Math.max(1, radius * 0.28);
          context.globalAlpha = Math.min(1, alpha + 0.2);
          context.beginPath();
          context.arc(point.x, point.y, Math.max(1.5, radius - 1.5), 0, Math.PI * 2);
          context.stroke();
        }
        context.globalAlpha = 1;
      }

      const labelBoxes = state.labelBoxes;
      labelBoxes.length = 0;
      state.labelBoxUsed = 0;
      const buckets = state.labelBuckets;
      for (const bucket of buckets) bucket.length = 0;
      for (const point of projected) {
        const id = point.node.id;
        if (id === state.selected || id === state.hover) {
          buckets[0].push(point);
          continue;
        }
        if (!shouldLabel(point.node, point, false)) continue;
        buckets[labelPriority(point.node)].push(point);
      }
      for (const bucket of buckets) {
        for (const point of bucket) {
          const node = point.node;
          const chosen = node.id === state.selected || node.id === state.hover;
          drawLabel(node, point, chosen, labelBoxes, now);
        }
      }
      context.restore();
    }

    function labelPriority(node) {
      if (node.id === state.selected || node.id === state.hover) return 0;
      if (node.kind === "root" || node.kind === "task") return 1;
      if (node.kind === "leader" || node.kind === "agent") return 2;
      return 3;
    }

    function hitTest(x, y) {
      for (let index = state.projected.length - 1; index >= 0; index -= 1) {
        const point = state.projected[index];
        const reach = Math.max(11, point.radius + 7);
        if (Math.hypot(point.x - x, point.y - y) <= reach) return point.node;
      }
      return null;
    }

    function distanceToSegment(px, py, ax, ay, bx, by) {
      const dx = bx - ax;
      const dy = by - ay;
      const length2 = dx * dx + dy * dy;
      if (!length2) return Math.hypot(px - ax, py - ay);
      const t = clamp(((px - ax) * dx + (py - ay) * dy) / length2, 0, 1);
      return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
    }

    /* Links are cached 3D arcs; walking their projected samples keeps picking
       cheap for the capped edge count and lets a click reveal review scores,
       handoffs and conflict details that have no node of their own. */
    function hitTestEdge(x, y) {
      const reach = Math.max(7, Math.min(13, 8 * state.metrics.spacing));
      let best = null;
      let bestDistance = reach;
      for (let index = state.edgePaths.length - 1; index >= 0; index -= 1) {
        const geometry = state.edgePaths[index];
        const samples = geometry.samples;
        for (let step = 1; step < samples.length; step += 1) {
          const previous = samples[step - 1];
          const point = samples[step];
          const distance = distanceToSegment(x, y, previous.x, previous.y, point.x, point.y);
          if (distance < bestDistance) {
            best = geometry.edge;
            bestDistance = distance;
          }
        }
      }
      return best;
    }

    function inspectorText(node) {
      if (!options.inspector) return;
      const root = options.inspector;
      if (!node) {
        root.classList.add("hidden");
        root.replaceChildren();
        return;
      }
      const head = document.createElement("div");
      head.className = "ide-3d-inspector-head";
      const kind = document.createElement("span");
      kind.className = `ide-3d-kind ide-3d-kind-${node.kind}`;
      kind.textContent = KIND_LABELS[node.kind] || node.kind;
      const title = document.createElement("strong");
      title.textContent = node.label || node.id;
      head.append(kind, title);
      const body = document.createElement("p");
      body.className = "ide-3d-inspector-detail";
      body.textContent = node.detail || "No further detail yet.";
      root.replaceChildren(head, body);
      if (node.path) {
        const path = document.createElement("code");
        path.className = "ide-3d-inspector-path";
        path.textContent = node.path;
        const open = document.createElement("button");
        open.type = "button";
        open.className = "button small ghost";
        open.textContent = "Open file";
        open.addEventListener("click", () => {
          if (typeof options.onOpen === "function") options.onOpen(node);
        });
        root.append(path, open);
      }
      root.classList.remove("hidden");
    }

    function inspectorEdge(edge) {
      if (!options.inspector || !edge) return;
      const root = options.inspector;
      const source = model.nodes.get(edge.source);
      const target = model.nodes.get(edge.target);
      const head = document.createElement("div");
      head.className = "ide-3d-inspector-head";
      const kind = document.createElement("span");
      kind.className = `ide-3d-kind ide-3d-kind-${edge.kind}`;
      kind.textContent = EDGE_LABELS[edge.kind] || edge.kind;
      const title = document.createElement("strong");
      title.textContent = edgeTitle(edge);
      head.append(kind, title);
      const relation = document.createElement("p");
      relation.className = "ide-3d-inspector-relation";
      relation.textContent = `${source ? source.label : edge.source} → ${target ? target.label : edge.target}`;
      const body = document.createElement("p");
      body.className = "ide-3d-inspector-detail";
      body.textContent = edge.detail
        || (edge.status && edge.status !== "done" ? `Status: ${edge.status}` : "No further detail recorded.");
      root.replaceChildren(head, relation, body);
      root.classList.remove("hidden");
    }

    function describeNode(node) {
      const detail = node.detail ? ` · ${oneLine(node.detail, 100)}` : "";
      return `${KIND_LABELS[node.kind] || node.kind} ${node.label} · ${node.status}${detail}`;
    }

    function describeEdge(edge) {
      const source = model.nodes.get(edge.source);
      const target = model.nodes.get(edge.target);
      const detail = edge.detail ? ` · ${oneLine(edge.detail, 100)}` : "";
      return `${edgeTitle(edge)}: ${source ? source.label : edge.source}`
        + ` → ${target ? target.label : edge.target}${detail}`;
    }

    /* Selections are announced through the same role=status line as run
       progress, so keyboard and screen-reader users get the node or link they
       just chose without reading the canvas. */
    function announce(text) {
      const message = clip(text, 200);
      if (!options.status || !message) return;
      options.status.textContent = message;
      state.announcedStatus = message;
      state.announcedAt = Date.now();
    }

    function updateChrome() {
      if (options.count) {
        if (state.countNodes !== model.nodes.size || state.countEdges !== model.edges.size) {
          state.countNodes = model.nodes.size;
          state.countEdges = model.edges.size;
          options.count.textContent = `${model.nodes.size} node${model.nodes.size === 1 ? "" : "s"}`
            + ` · ${model.edges.size} link${model.edges.size === 1 ? "" : "s"}`;
        }
      }
      if (options.phase) {
        const text = PHASE_LABELS[model.phase] || model.phase || "Idle";
        if (options.phase.textContent !== text) options.phase.textContent = text;
        if (options.phase.dataset.phase !== model.phase) options.phase.dataset.phase = model.phase;
      }
      if (options.status && model.status !== state.announcedStatus) {
        const now = Date.now();
        if (now - state.announcedAt > 2200) {
          state.announcedStatus = model.status;
          state.announcedAt = now;
          options.status.textContent = model.status;
        }
      }
      if (typeof canvas.setAttribute === "function") {
        const ariaKey = `${model.nodes.size}:${model.edges.size}:${model.phase}`;
        if (ariaKey !== state.ariaKey) {
          state.ariaKey = ariaKey;
          const label = `Interactive 3D graph of the agent run; ${model.nodes.size}`
            + ` node${model.nodes.size === 1 ? "" : "s"}, ${model.edges.size}`
            + ` link${model.edges.size === 1 ? "" : "s"}, `
            + `${PHASE_LABELS[model.phase] || model.phase || "idle"} phase`;
          state.ariaLabel = label;
          canvas.setAttribute("aria-label", label);
        }
      }
      if (state.selected && !model.nodes.has(state.selected)) {
        state.selected = "";
        state.hover = "";
        inspectorText(null);
      }
      if (state.selectedEdge && !model.edges.has(state.selectedEdge)) {
        state.selectedEdge = "";
        state.hoverEdge = "";
        inspectorText(null);
      }
      if (state.hover && !model.nodes.has(state.hover)) {
        state.hover = "";
        canvas.style.cursor = state.hoverEdge ? "pointer" : "grab";
        if (!state.selected && !state.selectedEdge) inspectorText(null);
      }
      if (state.hoverEdge && !model.edges.has(state.hoverEdge)) {
        state.hoverEdge = "";
        canvas.style.cursor = state.hover ? "pointer" : "grab";
        if (!state.selected && !state.selectedEdge) inspectorText(null);
      }
    }

    /* Ease the wheel zoom and the reset animation without touching the direct
       pinch gesture, which should track the fingers exactly. */
    function advanceCamera(now, seconds) {
      let changed = false;
      if (state.cameraTween) {
        const tween = state.cameraTween;
        const progress = reduceMotion ? 1
          : clamp((now - tween.start) / tween.duration, 0, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        state.yaw = tween.fromYaw + (tween.toYaw - tween.fromYaw) * eased;
        state.pitch = tween.fromPitch + (tween.toPitch - tween.fromPitch) * eased;
        state.zoom = tween.fromZoom + (tween.toZoom - tween.fromZoom) * eased;
        state.zoomGoal = state.zoom;
        changed = true;
        if (progress >= 1) state.cameraTween = null;
      } else {
        const delta = state.zoomGoal - state.zoom;
        if (Math.abs(delta) > 0.0005) {
          state.zoom += reduceMotion ? delta
            : delta * (1 - Math.exp(-Math.max(0.001, seconds) * 14));
          changed = true;
        } else if (state.zoom !== state.zoomGoal) {
          state.zoom = state.zoomGoal;
          changed = true;
        }
      }
      return changed;
    }

    function tick(now) {
      state.frame = window.requestAnimationFrame(tick);
      if (state.width < 8 || state.height < 8) return;
      if (reduceMotion && state.settled && !state.dirty && !state.dragging) return;
      const seconds = Math.min(0.09, Math.max(0, (now - state.last) / 1000));
      state.last = now;
      refreshMetrics();
      syncCache();
      const cameraMoving = advanceCamera(now, seconds);
      if (!state.paused) {
        if (!state.dragging && !reduceMotion && !state.cameraTween && model.nodes.size) {
          const decay = Math.pow(0.9, Math.min(0.05, Math.max(0.001, seconds)) * 60);
          state.spinYaw *= decay;
          state.spinPitch *= decay;
          if (Math.abs(state.spinYaw) < 0.00005) state.spinYaw = 0;
          if (Math.abs(state.spinPitch) < 0.00005) state.spinPitch = 0;
          state.yaw += state.spinYaw + seconds * 0.045;
          state.pitch = clamp(state.pitch + state.spinPitch, -1.25, 1.25);
        }
        prepareCamera();
        if (!state.settled) {
          state.sinceUpdate += 1;
          simulate(seconds);
          if (state.maxSpeed < 2.5) state.stillFrames += 1;
          else state.stillFrames = 0;
          if (state.stillFrames > 45 || state.sinceUpdate > 150) state.settled = true;
        }
        constrain();
        state.dirty = false;
        draw(now);
        updateChrome();
      } else if (state.dirty || cameraMoving) {
        prepareCamera();
        constrain();
        state.dirty = false;
        draw(now);
        updateChrome();
      }
    }

    function setVisible(on) {
      const visible = Boolean(on);
      if (state.visible === visible) {
        if (visible) resize();
        return;
      }
      state.visible = visible;
      if (visible) {
        resize();
        state.last = performance.now();
        state.dirty = true;
        if (!state.frame) state.frame = window.requestAnimationFrame(tick);
      } else if (state.frame) {
        window.cancelAnimationFrame(state.frame);
        state.frame = 0;
      }
      if (!visible) {
        state.pointers.clear();
        state.dragging = false;
        state.pinched = false;
        state.pinch = null;
        state.spinYaw = 0;
        state.spinPitch = 0;
      }
    }

    function resetCamera() {
      const zoom = fitZoom();
      const targetYaw = -0.55;
      state.userZoom = false;
      state.zoomGoal = zoom;
      state.spinYaw = 0;
      state.spinPitch = 0;
      if (reduceMotion || !state.visible) {
        state.yaw = targetYaw;
        state.pitch = 0.36;
        state.zoom = zoom;
        state.cameraTween = null;
      } else {
        const turns = Math.round((state.yaw - targetYaw) / (Math.PI * 2));
        state.cameraTween = {
          start: performance.now(),
          duration: 520,
          fromYaw: state.yaw,
          fromPitch: state.pitch,
          fromZoom: state.zoom,
          toYaw: targetYaw + turns * Math.PI * 2,
          toPitch: 0.36,
          toZoom: zoom,
        };
      }
      state.dirty = true;
    }

    function selectNode(node) {
      const hadSelection = Boolean(state.selected || state.selectedEdge);
      state.selected = node ? node.id : "";
      state.selectedEdge = "";
      state.hover = node ? node.id : "";
      state.hoverEdge = "";
      inspectorText(node || null);
      if (node) announce(describeNode(node));
      else if (hadSelection) announce("Selection cleared.");
      state.dirty = true;
    }

    function selectEdge(edge) {
      const hadSelection = Boolean(state.selected || state.selectedEdge);
      state.selected = "";
      state.selectedEdge = edge ? edge.id : "";
      state.hover = "";
      state.hoverEdge = edge ? edge.id : "";
      if (edge) {
        inspectorEdge(edge);
        announce(describeEdge(edge));
      } else {
        inspectorText(null);
        if (hadSelection) announce("Selection cleared.");
      }
      state.dirty = true;
    }

    function cycleNode(direction) {
      const nodes = [...model.nodes.values()];
      if (!nodes.length) {
        announce("No nodes yet.");
        return;
      }
      const current = nodes.findIndex(node => node.id === state.selected);
      const index = current === -1
        ? (direction > 0 ? 0 : nodes.length - 1)
        : (current + direction + nodes.length) % nodes.length;
      selectNode(nodes[index]);
    }

    function selectActive() {
      let active = null;
      let latest = null;
      for (const node of model.nodes.values()) {
        if (!latest || node.pulseAt >= latest.pulseAt) latest = node;
        if (node.status !== "running") continue;
        if (!active || node.pulseAt >= active.pulseAt) active = node;
      }
      const chosen = active || latest;
      if (chosen) selectNode(chosen);
      else announce("No nodes yet.");
    }

    function setPaused(on) {
      state.paused = Boolean(on);
      if (state.paused) {
        state.spinYaw = 0;
        state.spinPitch = 0;
      }
      if (options.pauseButton) {
        options.pauseButton.setAttribute("aria-pressed", String(state.paused));
        options.pauseButton.textContent = state.paused ? "Resume" : "Pause";
      }
      state.dirty = true;
    }

    function togglePaused() {
      setPaused(!state.paused);
    }

    function snapshotNode() {
      return state.selected ? model.nodes.get(state.selected) || null : null;
    }

    function onPointerDown(event) {
      if (event.button !== undefined && event.button !== 0) return;
      const pointerId = event.pointerId === undefined ? 1 : event.pointerId;
      state.pointers.set(pointerId, { x: event.clientX, y: event.clientY });
      state.spinYaw = 0;
      state.spinPitch = 0;
      try {
        canvas.setPointerCapture && canvas.setPointerCapture(pointerId);
      } catch (error) {
        /* capture is an optimisation; a synthetic pointer may not support it */
      }
      if (typeof canvas.focus === "function") canvas.focus({ preventScroll: true });
      if (state.pointers.size >= 2) {
        const points = [...state.pointers.values()];
        const first = points[0];
        const second = points[1];
        state.pinched = true;
        state.dragging = false;
        state.pinch = {
          distance: Math.hypot(second.x - first.x, second.y - first.y) || 1,
          zoom: state.zoom,
          midX: (first.x + second.x) / 2,
          midY: (first.y + second.y) / 2,
        };
        return;
      }
      state.dragging = true;
      state.pinched = false;
      state.pinch = null;
      state.moved = 0;
      state.lastX = event.clientX;
      state.lastY = event.clientY;
    }

    function onPointerMove(event) {
      const pointerId = event.pointerId === undefined ? 1 : event.pointerId;
      if (state.pointers.has(pointerId)) {
        state.pointers.set(pointerId, { x: event.clientX, y: event.clientY });
      }
      if (state.pointers.size >= 2 && state.pinch) {
        const points = [...state.pointers.values()];
        const first = points[0];
        const second = points[1];
        const distance = Math.hypot(second.x - first.x, second.y - first.y) || 1;
        const midX = (first.x + second.x) / 2;
        const midY = (first.y + second.y) / 2;
        state.userZoom = true;
        state.zoom = clamp(state.pinch.zoom * (distance / state.pinch.distance), 0.38, 2.8);
        state.zoomGoal = state.zoom;
        state.cameraTween = null;
        state.yaw += (midX - state.pinch.midX) * 0.004;
        state.pitch = clamp(state.pitch + (midY - state.pinch.midY) * 0.003, -1.25, 1.25);
        state.pinch.midX = midX;
        state.pinch.midY = midY;
        state.dirty = true;
        return;
      }
      if (state.dragging) {
        const dx = event.clientX - state.lastX;
        const dy = event.clientY - state.lastY;
        state.lastX = event.clientX;
        state.lastY = event.clientY;
        state.moved += Math.abs(dx) + Math.abs(dy);
        state.cameraTween = null;
        state.spinYaw = dx * 0.008;
        state.spinPitch = dy * 0.006;
        state.yaw += dx * 0.008;
        state.pitch = Math.max(-1.25, Math.min(1.25, state.pitch + dy * 0.006));
        state.dirty = true;
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      const node = hitTest(x, y);
      const edge = node ? null : hitTestEdge(x, y);
      const id = node ? node.id : "";
      const edgeId = edge ? edge.id : "";
      if (id !== state.hover || edgeId !== state.hoverEdge) {
        state.hover = id;
        state.hoverEdge = edgeId;
        canvas.style.cursor = id || edgeId ? "pointer" : "grab";
        if (!state.selected && !state.selectedEdge) {
          if (node) inspectorText(node);
          else if (edge) inspectorEdge(edge);
          else inspectorText(null);
        }
        state.dirty = true;
      }
    }

    function onPointerUp(event) {
      const pointerId = event.pointerId === undefined ? 1 : event.pointerId;
      state.pointers.delete(pointerId);
      try {
        canvas.releasePointerCapture && canvas.releasePointerCapture(pointerId);
      } catch (error) {
        /* the capture may already be gone after a cancel or a lost pointer */
      }
      if (state.pointers.size >= 2) return;
      if (state.pointers.size === 1) {
        const [remaining] = state.pointers.values();
        state.dragging = true;
        state.lastX = remaining.x;
        state.lastY = remaining.y;
        state.pinch = null;
        return;
      }
      if (!state.dragging && !state.pinched) return;
      state.dragging = false;
      const pinched = state.pinched;
      const moved = state.moved;
      state.pinched = false;
      state.pinch = null;
      state.moved = 0;
      if (pinched) return;
      if (moved < 6) {
        const rect = canvas.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        const node = hitTest(x, y);
        if (node) {
          selectNode(node);
        } else {
          const edge = hitTestEdge(x, y);
          if (edge) selectEdge(edge);
          else selectNode(null);
        }
      }
    }

    function onPointerCancel(event) {
      const pointerId = event.pointerId === undefined ? 1 : event.pointerId;
      state.pointers.delete(pointerId);
      try {
        canvas.releasePointerCapture && canvas.releasePointerCapture(pointerId);
      } catch (error) {
        /* the capture may already be gone after a cancel or a lost pointer */
      }
      if (state.pointers.size === 1) {
        const [remaining] = state.pointers.values();
        state.dragging = true;
        state.lastX = remaining.x;
        state.lastY = remaining.y;
        state.pinch = null;
        return;
      }
      if (!state.pointers.size) {
        state.dragging = false;
        state.pinched = false;
        state.pinch = null;
        state.moved = 0;
      }
    }

    function onWheel(event) {
      if (event.ctrlKey || event.metaKey) return;
      event.preventDefault();
      state.userZoom = true;
      state.cameraTween = null;
      state.zoomGoal = clamp(state.zoomGoal * Math.exp(-event.deltaY * 0.0013), 0.38, 2.8);
      if (reduceMotion) state.zoom = state.zoomGoal;
      state.dirty = true;
    }

    function onKeyDown(event) {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const step = 0.12;
      if (event.key === "ArrowLeft") state.yaw -= step;
      else if (event.key === "ArrowRight") state.yaw += step;
      else if (event.key === "ArrowUp") state.pitch = Math.max(-1.25, state.pitch - step * 0.8);
      else if (event.key === "ArrowDown") state.pitch = Math.min(1.25, state.pitch + step * 0.8);
      else if (event.key === "+" || event.key === "=") {
        state.userZoom = true;
        state.zoom = Math.min(2.8, state.zoom * 1.12);
      } else if (event.key === "-" || event.key === "_") {
        state.userZoom = true;
        state.zoom = Math.max(0.38, state.zoom / 1.12);
      } else if (event.key === "0" || event.key === "Home" || event.key.toLowerCase() === "r") resetCamera();
      else if (event.key.toLowerCase() === "p") togglePaused();
      else if (event.key === "]" || event.code === "BracketRight") cycleNode(1);
      else if (event.key === "[" || event.code === "BracketLeft") cycleNode(-1);
      else if (event.key.toLowerCase() === "a" || event.code === "KeyA") selectActive();
      else if (event.key === "Escape") selectNode(null);
      else if (event.key === "Enter" && state.selected) {
        const node = snapshotNode();
        if (node && node.path && typeof options.onOpen === "function") options.onOpen(node);
      } else {
        return;
      }
      event.preventDefault();
      state.dirty = true;
    }

    listen(canvas, "pointerdown", onPointerDown);
    listen(canvas, "pointermove", onPointerMove);
    listen(canvas, "pointerup", onPointerUp);
    listen(canvas, "pointercancel", onPointerCancel);
    listen(canvas, "wheel", onWheel, { passive: false });
    listen(canvas, "keydown", onKeyDown);
    listen(canvas, "dblclick", resetCamera);
    if (options.resetButton) listen(options.resetButton, "click", resetCamera);
    if (options.pauseButton) {
      listen(options.pauseButton, "click", togglePaused);
      options.pauseButton.textContent = "Pause";
    }
    let observer = null;
    if (typeof ResizeObserver === "function") {
      observer = new ResizeObserver(resize);
      observer.observe(canvas.parentElement || canvas);
    } else if (window.addEventListener) {
      listen(window, "resize", resize);
    }
    canvas.style.cursor = "grab";
    state.last = performance.now();
    updateChrome();

    return {
      model,
      push(event) {
        const type = event && event.type;
        if (!type || !VISUAL_EVENTS.has(type)) return this;
        if (DELTA_EVENTS.has(type)) {
          queueDelta(event);
          return this;
        }
        if (state.deltaQueue.size) flushDeltas();
        model.push(event);
        state.edgePaths = [];
        state.settled = false;
        state.stillFrames = 0;
        state.sinceUpdate = 0;
        refreshMetrics();
        state.dirty = true;
        return this;
      },
      seed(payload) {
        clearDeltas();
        model.seed(payload);
        state.selected = "";
        state.selectedEdge = "";
        state.hover = "";
        state.hoverEdge = "";
        state.pointers.clear();
        state.dragging = false;
        state.pinched = false;
        state.pinch = null;
        state.edgePaths = [];
        state.geometryById.clear();
        state.pointsById.clear();
        state.settled = false;
        state.stillFrames = 0;
        state.sinceUpdate = 0;
        inspectorText(null);
        refreshMetrics(true);
        state.dirty = true;
        updateChrome();
        return this;
      },
      reset() {
        clearDeltas();
        model.reset();
        state.selected = "";
        state.selectedEdge = "";
        state.hover = "";
        state.hoverEdge = "";
        state.pointers.clear();
        state.dragging = false;
        state.pinched = false;
        state.pinch = null;
        state.edgePaths = [];
        state.geometryById.clear();
        state.pointsById.clear();
        state.settled = false;
        state.stillFrames = 0;
        state.sinceUpdate = 0;
        inspectorText(null);
        refreshMetrics(true);
        state.dirty = true;
        updateChrome();
        return this;
      },
      setContext: context => model.setContext(context),
      setVisible,
      setPaused,
      resize,
      resetCamera,
      select: id => selectNode(model.nodes.get(id) || null),
      selectEdge: id => selectEdge(model.edges.get(id) || null),
      selection: () => ({
        type: state.selected ? "node" : state.selectedEdge ? "edge" : "",
        id: state.selected || state.selectedEdge || "",
      }),
      snapshot: () => model.snapshot(),
      layout: () => ({
        width: state.width,
        height: state.height,
        metrics: { ...state.metrics, bounds: { ...state.metrics.bounds } },
        settled: state.settled,
        flowCount: state.flowCount,
        zoom: state.zoom,
        zoomTarget: state.zoomGoal,
        camera: { yaw: state.yaw, pitch: state.pitch },
        nodes: state.projected.map(point => ({
          id: point.node.id, x: point.x, y: point.y,
          radius: point.radius, depth: point.depth,
        })),
        edges: state.edgePaths.map(geometry => ({
          id: geometry.edge.id, kind: geometry.edge.kind, label: geometry.edge.label,
          source: geometry.edge.source, target: geometry.edge.target,
          x: geometry.mid.x, y: geometry.mid.y, depth: geometry.depth,
          samples: [0.35, 0.5, 0.65].map(t => sampleAt(geometry, t)),
        })),
      }),
      destroy() {
        clearDeltas();
        setVisible(false);
        if (observer) observer.disconnect();
        if (canvasAbort) canvasAbort.abort();
        if (state.frame) window.cancelAnimationFrame(state.frame);
        state.frame = 0;
      },
    };
  }

  Studio.agentGraph = {
    GraphModel, mount, MAX_NODES, KINDS: KIND_LABELS, PHASES: PHASE_LABELS, viewMetrics,
  };
})();
