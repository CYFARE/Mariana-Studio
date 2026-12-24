"""Agent Management Language (AML) v1.28.

AML is a portable JSON (or YAML, when PyYAML is available) document that
describes an agent as a directed flowchart plus abilities, schedules and run
settings.  This module owns the schema, normalization, validation, template
rendering and the sandboxed expression language used by conditions.

The node and ability tables below are the single source of truth: the runtime
executes them, the validator checks them, and the visual designer renders its
palette and inspector forms from them through the protocol metadata.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from functools import lru_cache
from datetime import datetime, timedelta

from .schema import schema_errors, validate_value
from .web_search import search_source_options

AML_VERSION = "1.28"
SUPPORTED_VERSIONS = ("1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "1.8",
                      "1.9", "1.10", "1.11", "1.12", "1.13", "1.14", "1.15", "1.16", "1.17",
                      "1.18", "1.19", "1.20", "1.21", "1.22", "1.23", "1.24", "1.25", "1.26",
                      "1.27", "1.28")
AUTONOMOUS_MAX_ITERATIONS = 100_000
AUTONOMOUS_MAX_SECONDS = 7 * 24 * 3600
# The leader may plan a large team, but the runtime still governs how many model
# and tool calls run at once.  Sixty-four keeps the thread and memory footprint
# bounded on a laptop while covering broad repository-wide audits.
MAX_SWARM_AGENTS = 64
DEFAULT_SWARM_AGENTS = 16
MAX_DOCUMENT_BYTES = 1_000_000
_SLUG = re.compile(r"[^a-z0-9]+")

FIELD_TYPES = (
    "text", "template", "expression", "number", "select", "boolean", "json",
    "model", "ability", "abilities", "agent",
)
_MODEL_FIELDS = [
    {"key": "model", "label": "Model", "type": "model",
     "help": "Leave empty to use the agent's default model."},
    {"key": "system", "label": "System prompt", "type": "template", "rows": 3},
]
_FALLBACK_FIELD = {
    "key": "fallback_model", "label": "Fallback model", "type": "model",
    "help": "Used when the main model call fails. Empty disables the fallback.",
}
_SAMPLING_FIELDS = [
    {"key": "temperature", "label": "Temperature", "type": "number", "min": 0, "max": 5, "step": 0.1},
    {"key": "max_tokens", "label": "Max tokens", "type": "number", "min": 1, "max": 131072, "step": 1},
]
SWARM_STRATEGIES = ("auto", "map_reduce", "peer_review", "debate", "pipeline")
SWARM_STRATEGY_LABELS = {
    "auto": "Automatic (the leader decides)",
    "map_reduce": "Map reduce (parallel, then merge)",
    "peer_review": "Peer review (work, review, revise)",
    "debate": "Debate (challenge and strengthen)",
    "pipeline": "Pipeline (each member builds on the last)",
}

NODE_TYPES = {
    "start": {
        "label": "Start", "category": "trigger", "icon": "▶",
        "description": "Entry point. Receives the run input.",
        "fields": [],
    },
    "end": {
        "label": "End", "category": "output", "icon": "■",
        "description": "Finish the run and return a value.",
        "fields": [{"key": "output", "label": "Output", "type": "template", "rows": 3,
                    "help": "What the run returns. {{ last }} is the previous node's output."}],
    },
    "llm": {
        "label": "LLM", "category": "intelligence", "icon": "✦",
        "description": "Call any model from the Studio model library once.",
        "fields": [
            *_MODEL_FIELDS,
            {"key": "prompt", "label": "Prompt", "type": "template", "rows": 6,
             "help": "Leave empty to send the previous node's output."},
            {"key": "format", "label": "Reply format", "type": "select",
             "options": [["text", "Text"], ["json", "JSON value"]],
             "help": "JSON adds a parsed value under output.json and fails the node when the reply is not JSON."},
            *_SAMPLING_FIELDS,
            _FALLBACK_FIELD,
        ],
    },
    "agent": {
        "label": "AI agent", "category": "intelligence", "icon": "✺",
        "description": "A model that decides which abilities to use, step by step, until it has an answer.",
        "fields": [
            *_MODEL_FIELDS,
            {"key": "goal", "label": "Goal", "type": "template", "rows": 5,
             "help": "The task to accomplish. Leave empty to use the previous node's output."},
            {"key": "abilities", "label": "Abilities it may use", "type": "abilities",
             "help": "None selected means every ability granted to this agent."},
            {"key": "max_iterations", "label": "Max tool rounds", "type": "number",
             "min": 1, "max": 40, "step": 1},
            *_SAMPLING_FIELDS,
            _FALLBACK_FIELD,
        ],
    },
    "swarm": {
        "label": "Agent swarm", "category": "intelligence", "icon": "⌬",
        "description": "A leader model plans a team, members work in parallel and exchange messages, "
                       "then review and revise each other's work before the leader synthesises the result.",
        "fields": [
            *_MODEL_FIELDS,
            {"key": "leader_model", "label": "Leader model", "type": "model",
             "help": "Empty uses the member model. The leader plans, decides and synthesises."},
            {"key": "goal", "label": "Swarm goal", "type": "template", "rows": 5,
             "help": "The task the whole swarm must complete. Empty uses the previous node's output."},
            {"key": "criteria", "label": "Acceptance criteria", "type": "template", "rows": 3,
             "help": "Optional checks the final answer must satisfy, one per line. Empty lets "
                     "the leader derive testable criteria from the goal."},
            {"key": "agents", "label": "Member tasks", "type": "json", "rows": 6,
             "help": "Optional JSON list of {id, label, role, task, instruction, description, "
                     "model, effort, fast, deny_tools, tools, writes, read_only, context_chars, "
                     "depends_on, plan}. One member with the auto strategy is a delegation "
                     "with no leader pass. Empty lets the leader choose the team and its plan."},
            {"key": "tools", "label": "Abilities members may use", "type": "abilities",
             "help": "None selected means every ability granted to this agent."},
            {"key": "strategy", "label": "Strategy", "type": "select",
             "options": [[name, SWARM_STRATEGY_LABELS[name]] for name in SWARM_STRATEGIES]},
            {"key": "rounds", "label": "Feedback rounds", "type": "number",
             "min": 0, "max": 4, "step": 1,
             "help": "Each round adds peer review and a revision by the reviewed members."},
            {"key": "effort", "label": "Reasoning effort", "type": "select",
             "options": [["", "Provider default"], ["low", "Low"], ["medium", "Medium"],
                         ["high", "High"]],
             "help": "Ask models that support it to think longer while planning, working and "
                     "synthesising. Empty sends no reasoning override."},
            {"key": "adaptive_effort", "label": "Adaptive reasoning", "type": "boolean",
             "help": "Spend the configured effort on the first turn and the final answer; "
                     "routine tool loops and peer reviews run at low effort."},
            {"key": "reflection", "label": "Self-check unfinished plans", "type": "boolean",
             "help": "Ask a member once to finish or justify plan steps that are still open "
                     "before it returns its answer."},
            {"key": "delegate", "label": "Delegation", "type": "select",
             "options": [["", "Infer from the team"], ["true", "Always delegate"],
                         ["false", "Never delegate"]],
             "help": "One explicit member with the automatic strategy is a single worker; "
                     "override that inference when the plan needs a leader pass either way."},
            {"key": "max_agents", "label": "Max agents", "type": "number",
             "min": 1, "max": MAX_SWARM_AGENTS, "step": 1},
            {"key": "max_steps", "label": "Max model rounds per agent", "type": "number",
             "min": 1, "max": 12, "step": 1},
            {"key": "max_seconds", "label": "Time budget (seconds)", "type": "number",
             "min": 10, "max": 1800, "step": 10},
            {"key": "checks", "label": "Verification commands", "type": "json", "rows": 4,
             "help": "Optional commands run after edits (tests, lint, build). A JSON list. "
                     "Empty detects test/lint/build commands from the project. The run "
                     "reports every failed check instead of claiming success."},
            {"key": "write", "label": "Members may edit files", "type": "boolean",
             "help": "Requires swarm.allow_write at the top of the document. Write calls are serialized."},
            {"key": "memory", "label": "Shared blackboard", "type": "boolean"},
            {"key": "ipc", "label": "Agent-to-agent messages", "type": "boolean"},
        ],
    },
    "tool": {
        "label": "Ability", "category": "action", "icon": "⚙",
        "description": "Run one of the agent's granted abilities.",
        "fields": [
            {"key": "ability", "label": "Ability", "type": "ability"},
            {"key": "input", "label": "Input", "type": "json", "rows": 5,
             "help": "A template or a JSON object of the ability's input keys. "
                     "Empty passes the previous node's output."},
        ],
    },
    "condition": {
        "label": "Condition", "category": "logic", "icon": "◇",
        "description": "Branch on a safe boolean expression.",
        "fields": [{"key": "expression", "label": "Expression", "type": "expression", "rows": 3,
                    "help": "For example: contains(lower(last.text), 'urgent'). "
                            "Read input, last, vars and nodes.<id>."}],
    },
    "assert": {
        "label": "Assert", "category": "logic", "icon": "✓",
        "description": "Fail the run when a safe expression is false; a guardrail for a contract.",
        "fields": [
            {"key": "expression", "label": "Must be true", "type": "expression", "rows": 3,
             "help": "For example: contains(last.text, 'Sources') or len(last.json.items) > 0."},
            {"key": "message", "label": "Failure message", "type": "template", "rows": 2,
             "help": "Explains what failed. {{ expression }} and {{ value }} are available."},
        ],
    },
    "validate": {
        "label": "Validate JSON", "category": "logic", "icon": "☑",
        "description": "Check a value against a small JSON schema and stop or warn on mismatch.",
        "fields": [
            {"key": "target", "label": "Value", "type": "template", "rows": 2,
             "help": "Empty checks the previous node's output."},
            {"key": "schema", "label": "JSON schema", "type": "json", "rows": 8,
             "help": "Supports type, required, properties, additionalProperties, items, "
                     "enum, const, anyOf, minimum, maximum, minLength, maxLength, "
                     "minItems, maxItems and pattern."},
            {"key": "mode", "label": "On invalid data", "type": "select",
             "options": [["fail", "Fail the node"], ["warn", "Continue with errors"]],
             "help": "Warn mode exposes valid and errors on the node output for a condition."},
        ],
    },
    "transform": {
        "label": "Transform", "category": "logic", "icon": "⇄",
        "description": "Render a template or assign variables.",
        "fields": [
            {"key": "template", "label": "Template", "type": "template", "rows": 4},
            {"key": "format", "label": "Result format", "type": "select",
             "options": [["text", "Text"], ["json", "Parse as JSON"]]},
            {"key": "assign", "label": "Assign variables", "type": "json", "rows": 4,
             "help": "A JSON object; each value is a template stored under vars.<name>."},
        ],
    },
    "delay": {
        "label": "Delay", "category": "flow", "icon": "◷",
        "description": "Wait before continuing (maximum 300 seconds).",
        "fields": [{"key": "seconds", "label": "Seconds", "type": "number",
                    "min": 0, "max": 300, "step": 1}],
    },
    "human": {
        "label": "Human input", "category": "flow", "icon": "✋",
        "description": "Pause the run until a person approves or supplies a value.",
        "fields": [
            {"key": "prompt", "label": "Question", "type": "template", "rows": 3},
            {"key": "kind", "label": "Answer type", "type": "select",
             "options": [["approve", "Approve / reject"], ["text", "Free text"],
                         ["choice", "One of several choices"]]},
            {"key": "choices", "label": "Choices", "type": "json", "rows": 3,
             "help": "A JSON list of strings, used when the answer type is a choice."},
            {"key": "default", "label": "Default answer", "type": "text",
             "help": "Used in test runs and when the wait times out."},
            {"key": "timeout", "label": "Wait at most (seconds)", "type": "number",
             "min": 0, "max": 86400, "step": 1, "help": "0 waits forever."},
        ],
    },
    "subagent": {
        "label": "Delegated agent", "category": "action", "icon": "◈",
        "description": "Run another agent as a single-member delegation and use its output.",
        "fields": [
            {"key": "agent", "label": "Agent", "type": "agent"},
            {"key": "input", "label": "Input", "type": "template", "rows": 3},
        ],
    },
    "foreach": {
        "label": "For each", "category": "flow", "icon": "⟳",
        "description": "Run another agent once for every item of a list.",
        "fields": [
            {"key": "items", "label": "Items", "type": "template", "rows": 2,
             "help": "A template that renders to a list, for example {{ nodes.fetch.json.items }}."},
            {"key": "agent", "label": "Agent to run per item", "type": "agent"},
            {"key": "input", "label": "Input per item", "type": "template", "rows": 2,
             "help": "{{ item }} is the current element and {{ index }} its position."},
            {"key": "max_items", "label": "Max items", "type": "number", "min": 1, "max": 200, "step": 1},
        ],
    },
    "memory": {
        "label": "Memory", "category": "action", "icon": "▤",
        "description": "Read or write persistent agent memory.",
        "fields": [
            {"key": "action", "label": "Action", "type": "select",
             "options": [["get", "Get"], ["set", "Set"], ["list", "List"], ["delete", "Delete"]]},
            {"key": "key", "label": "Key", "type": "template", "rows": 1},
            {"key": "value", "label": "Value", "type": "template", "rows": 3},
        ],
    },
    "note": {
        "label": "Note", "category": "annotation", "icon": "✎",
        "description": "A designer note; passes data through unchanged.",
        "fields": [{"key": "text", "label": "Note", "type": "template", "rows": 4}],
    },
}

# Options every node accepts in ``data`` in addition to its own fields.
COMMON_FIELDS = [
    {"key": "retry", "label": "Retries on error", "type": "number", "min": 0, "max": 5, "step": 1},
    {"key": "retry_delay", "label": "Seconds between retries", "type": "number",
     "min": 0, "max": 30, "step": 1},
]

ABILITY_TYPES = {
    "http.fetch": {
        "label": "HTTP request", "icon": "⇗",
        "description": "GET or POST a public URL. Private-network targets require allow_private.",
        "danger": False,
        "config": {"method": "GET", "headers": {}, "timeout": 15, "allow_private": False},
        "params": [
            {"key": "url", "label": "URL", "type": "template", "rows": 1},
            {"key": "method", "label": "Method", "type": "select",
             "options": [[name, name] for name in ("GET", "POST", "PUT", "PATCH", "DELETE")]},
            {"key": "headers", "label": "Headers", "type": "json", "rows": 2},
            {"key": "body", "label": "Body", "type": "json", "rows": 3},
            {"key": "extract", "label": "Return", "type": "select",
             "options": [["raw", "Raw body"], ["text", "Readable text (HTML stripped)"]]},
            {"key": "max_chars", "label": "Max characters of text", "type": "number",
             "min": 100, "max": 200000, "step": 100},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number", "min": 1, "max": 30, "step": 1},
        ],
    },
    "download.fetch": {
        "label": "Download a file", "icon": "⇩",
        "description": ("Download a public URL into the sandbox. Large files use parallel "
                        "HTTP ranges and resume. With OS access, installed Linux/Windows "
                        "tools (aria2c, axel, lftp, BITS, PowerShell, curl, wget/wget2, "
                        "bitsadmin, certutil) are used after their own help confirms the "
                        "options."),
        "danger": True,
        "config": {"connections": 8, "timeout": 120, "allow_private": False,
                   "resume": True, "overwrite": False},
        "params": [
            {"key": "url", "label": "URL", "type": "template", "rows": 1},
            {"key": "path", "label": "Destination", "type": "template", "rows": 1,
             "help": "A file path or folder inside the sandbox. A folder derives the "
                     "name from the server response."},
            {"key": "connections", "label": "Parallel ranges", "type": "number",
             "min": 1, "max": 16, "step": 1},
            {"key": "tool", "label": "Accelerator", "type": "select",
             "options": [["auto", "Auto"], ["builtin", "Built-in parallel"],
                         ["aria2c", "aria2c"], ["axel", "axel"],
                         ["lftp", "lftp pget"], ["bits", "BITS (Windows)"],
                         ["powershell", "PowerShell"], ["curl", "curl"],
                         ["wget", "wget"], ["wget2", "wget2"],
                         ["bitsadmin", "bitsadmin (Windows)"],
                         ["certutil", "certutil (Windows)"]]},
            {"key": "sha256", "label": "Expected SHA-256", "type": "text",
             "help": "Optional. A mismatch removes the downloaded file."},
            {"key": "expected_bytes", "label": "Expected bytes", "type": "number",
             "min": 0, "step": 1},
            {"key": "resume", "label": "Resume a partial file", "type": "boolean"},
            {"key": "overwrite", "label": "Replace an existing file", "type": "boolean"},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 600, "step": 5},
        ],
    },
    "news.headlines": {
        "label": "News headlines", "icon": "🗞",
        "description": ("Read a public RSS/Atom news feed and return dated headlines with "
                        "sources and links. Defaults to Google News; set region=IN for India. "
                        "Use web.search for combined web and news search with fallback."),
        "danger": False,
        "config": {"url": "", "query": "", "region": "IN", "language": "en",
                   "source": "auto", "limit": 10, "date": "",
                   "include_summary": False, "timeout": 15, "allow_private": False},
        "params": [
            {"key": "url", "label": "Feed URL", "type": "template", "rows": 1,
             "help": "Empty uses Google News for the region and query."},
            {"key": "query", "label": "Search or topic", "type": "text"},
            {"key": "source", "label": "Feed source", "type": "select",
             "options": [["auto", "Auto (Google, then Bing)"], ["google", "Google News"],
                         ["bing", "Bing News"]]},
            {"key": "region", "label": "Region", "type": "text",
             "help": "ISO country code such as IN or US; empty uses the feed default."},
            {"key": "language", "label": "Language", "type": "text",
             "help": "Language code such as en or hi."},
            {"key": "limit", "label": "Headlines", "type": "number", "min": 1, "max": 50},
            {"key": "date", "label": "Only this date", "type": "text",
             "help": "YYYY-MM-DD. If no item matches, the newest items are returned with a note."},
            {"key": "include_summary", "label": "Include summaries", "type": "boolean",
             "help": "Off by default: titles, sources, dates and links cost far fewer tokens."},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 1, "max": 30},
        ],
    },
    "web.search": {
        "label": "Web search", "icon": "⌕",
        "description": ("Search the public web, news, papers and developer sources in one call "
                        "and return merged, deduplicated results with titles, links, "
                        "snippets, sources, dates and relevance scores. A provider registry "
                        "covers general web search (Bing, DuckDuckGo, Mojeek, Wikipedia, "
                        "Hacker News), developer and reference sources (GitHub, Stack "
                        "Overflow, Reddit), academic indexes (arXiv, Crossref, OpenAlex, "
                        "PubMed, Semantic Scholar), world/India/technology/science/business/"
                        "sports RSS feeds and a custom RSS/Atom URL. Choose providers or "
                        "groups with source, merge web and news with scope, and fall back per "
                        "family on failure. Filter by domain, exact date, date range or "
                        "recency, rank by relevance or newest, page with offset, cap results "
                        "per domain, and optionally read the readable text of the top results."),
        "danger": False,
        "config": {"query": "", "url": "", "source": "auto", "scope": "auto",
                   "region": "IN", "language": "en", "limit": 10, "date": "",
                   "domains": "", "exclude_domains": "", "since": "", "until": "",
                   "recency": "", "offset": 0, "sort": "provider",
                   "max_per_domain": 0, "fetch_pages": 0,
                   "max_page_chars": 4_000, "include_summary": True, "timeout": 15,
                   "allow_private": False},
        "params": [
            {"key": "query", "label": "Search query", "type": "template", "rows": 1,
             "help": "What to search for; combine words and dates or a site name for precision."},
            {"key": "scope", "label": "Search scope", "type": "select",
             "options": [["auto", "Auto (web + news)"], ["all", "Web + news"],
                         ["web", "Web pages"], ["news", "News headlines"]]},
            {"key": "source", "label": "Search source", "type": "select",
             "options": search_source_options(),
             "help": "Pick one provider, a group (india, world, tech, academic, "
                     "developer, science, business, sports) or a comma-separated list of "
                     "providers and groups. auto tries the default web and news fallbacks."},
            {"key": "url", "label": "Custom feed URL", "type": "template", "rows": 1,
             "help": "Any public RSS/Atom feed; query filters it. Combined with source=auto."},
            {"key": "region", "label": "Region", "type": "text",
             "help": "ISO country code such as IN or US; empty uses the feed default."},
            {"key": "language", "label": "Language", "type": "text",
             "help": "Language code such as en or hi; selects the Wikipedia edition too."},
            {"key": "limit", "label": "Results", "type": "number", "min": 1, "max": 50},
            {"key": "offset", "label": "Skip results", "type": "number",
             "min": 0, "max": 1_000, "step": 1},
            {"key": "date", "label": "Only this date", "type": "text",
             "help": "YYYY-MM-DD. If no item matches, the newest items are returned with a note."},
            {"key": "since", "label": "From date", "type": "text",
             "help": "YYYY-MM-DD inclusive lower bound. If nothing matches, the newest dated items are returned with a note."},
            {"key": "until", "label": "To date", "type": "text",
             "help": "YYYY-MM-DD inclusive upper bound."},
            {"key": "recency", "label": "Recency", "type": "text",
             "help": "Duration such as 24h, 7d, 2w, 1m or 1y, or today/week/month/year; sets the earliest date."},
            {"key": "domains", "label": "Include domains", "type": "text",
             "help": "Comma-separated host names such as wikipedia.org, arxiv.org; subdomains match."},
            {"key": "exclude_domains", "label": "Exclude domains", "type": "text",
             "help": "Comma-separated host names to drop from results."},
            {"key": "sort", "label": "Sort results", "type": "select",
             "options": [["provider", "Provider order (default)"],
                         ["relevance", "Relevance score"], ["newest", "Newest first"]]},
            {"key": "max_per_domain", "label": "Maximum per domain", "type": "number",
             "min": 0, "max": 50, "step": 1,
             "help": "0 keeps every result; otherwise cap results from each host."},
            {"key": "fetch_pages", "label": "Read top pages", "type": "number",
             "min": 0, "max": 5, "step": 1,
             "help": "0 is off; otherwise read readable text for up to this many top results through the guarded HTTP fetcher."},
            {"key": "max_page_chars", "label": "Page text characters", "type": "number",
             "min": 200, "max": 20_000, "step": 200},
            {"key": "include_summary", "label": "Include snippets", "type": "boolean",
             "help": "Off returns only titles, links, sources and dates to save tokens."},
            {"key": "timeout", "label": "Timeout per provider (seconds)", "type": "number",
             "min": 1, "max": 30},
        ],
    },
    "browser.fetch": {
        "label": "Read a page in a browser", "icon": "🌐",
        "description": ("Read a page in a real browser and return its visible text, links, "
                        "forms, ARIA tree, headings, metadata, frames, console/errors and "
                        "network log. In the IDE it reads the shared authenticated browser "
                        "panel and url may be omitted to use the current page; otherwise "
                        "it uses a headless page. Requires OS access; uses Playwright or "
                        "Chromium and falls back to HTTP text when neither is installed."),
        "danger": True,
        "config": {"url": "", "timeout": 25, "max_chars": 20_000,
                   "include_links": True, "include_forms": True, "include_aria": False,
                   "include_headings": False, "include_meta": False,
                   "include_frames": False, "include_console": False,
                   "include_network": False, "include_errors": False,
                   "include_selection": False, "console_limit": 50, "network_limit": 50,
                   "allow_private": False},
        "params": [
            {"key": "url", "label": "URL", "type": "template", "rows": 1},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 60, "step": 1},
            {"key": "max_chars", "label": "Maximum text characters", "type": "number",
             "min": 500, "max": 200_000, "step": 500},
            {"key": "include_links", "label": "Include links", "type": "boolean"},
            {"key": "include_forms", "label": "Include form fields", "type": "boolean"},
            {"key": "include_aria", "label": "Include the ARIA tree", "type": "boolean"},
            {"key": "include_headings", "label": "Include headings", "type": "boolean"},
            {"key": "include_meta", "label": "Include metadata", "type": "boolean"},
            {"key": "include_frames", "label": "Include frames", "type": "boolean"},
            {"key": "include_console", "label": "Include console messages", "type": "boolean"},
            {"key": "include_network", "label": "Include the network log", "type": "boolean"},
            {"key": "include_errors", "label": "Include page errors", "type": "boolean"},
            {"key": "include_selection", "label": "Include selection and scroll",
             "type": "boolean"},
            {"key": "console_limit", "label": "Console entries", "type": "number",
             "min": 1, "max": 200, "step": 1},
            {"key": "network_limit", "label": "Network entries", "type": "number",
             "min": 1, "max": 300, "step": 1},
        ],
    },
    "browser.act": {
        "label": "Automate a page", "icon": "🖱",
        "description": ("Drive a page with bounded actions (click, double/right click, "
                        "fill, type, press, drag, mouse, keyboard, wait, navigation, "
                        "upload, download) and return the resulting page inspection. In "
                        "the IDE it drives the shared authenticated browser panel and "
                        "url may be omitted to act on the current page. Requires "
                        "Playwright and OS access."),
        "danger": True,
        "config": {"url": "", "actions": [], "timeout": 30, "max_chars": 20_000,
                   "include_links": True, "include_forms": True, "include_aria": False,
                   "include_headings": False, "include_meta": False,
                   "include_frames": False, "include_console": False,
                   "include_network": False, "include_errors": False,
                   "include_selection": False,
                   "screenshot": False, "screenshot_path": "", "full_page": False,
                   "allow_private": False},
        "params": [
            {"key": "url", "label": "URL", "type": "template", "rows": 1},
            {"key": "actions", "label": "Actions", "type": "json", "rows": 6,
             "help": "A JSON list of {type, selector, target, value, key, x, y, ms, "
                     "dy, url, path} objects. Types: click, dblclick, rightclick, fill, "
                     "clear, type, press, key_down, key_up, select, check, uncheck, "
                     "hover, drag, mouse_move, mouse_click, mouse_down, mouse_up, "
                     "wait, wait_for, wait_for_text, wait_for_url, wait_for_load_state, "
                     "wait_for_function, scroll, goto, reload, back, forward, upload, "
                     "download, focus, blur."},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 120, "step": 1},
            {"key": "max_chars", "label": "Maximum text characters", "type": "number",
             "min": 500, "max": 200_000, "step": 500},
            {"key": "include_links", "label": "Include links", "type": "boolean"},
            {"key": "include_forms", "label": "Include form fields", "type": "boolean"},
            {"key": "include_aria", "label": "Include the ARIA snapshot", "type": "boolean",
             "help": "A structured accessibility tree is often the best page map, but "
                     "it can be long."},
            {"key": "include_headings", "label": "Include headings", "type": "boolean"},
            {"key": "include_meta", "label": "Include metadata", "type": "boolean"},
            {"key": "include_frames", "label": "Include frames", "type": "boolean"},
            {"key": "include_console", "label": "Include console messages", "type": "boolean"},
            {"key": "include_network", "label": "Include the network log", "type": "boolean"},
            {"key": "include_errors", "label": "Include page errors", "type": "boolean"},
            {"key": "include_selection", "label": "Include selection and scroll",
             "type": "boolean"},
            {"key": "screenshot", "label": "Save a screenshot", "type": "boolean"},
            {"key": "screenshot_path", "label": "Screenshot path", "type": "text",
             "help": "Relative to the sandbox; empty generates .mariana/screenshots/…"},
            {"key": "full_page", "label": "Full-page screenshot", "type": "boolean"},
        ],
    },
    "browser.dom": {
        "label": "Manipulate the DOM", "icon": "🧩",
        "description": ("Read, inspect or change elements on the shared authenticated page: "
                        "text, HTML, attributes, computed styles, roles, accessibility "
                        "names, form values, visibility/state checks, clicks, typing, "
                        "hovering, key presses and insertions. In the IDE it uses the "
                        "browser panel; requires OS access."),
        "danger": True,
        "config": {"action": "query", "selector": "", "value": "", "attribute": "",
                   "all": False, "html_position": "beforeend", "state": "visible",
                   "max_chars": 20_000, "timeout": 30, "allow_private": False},
        "params": [
            {"key": "action", "label": "Action", "type": "select", "options": [
                ["query", "Query elements"], ["count", "Count matches"],
                ["exists", "Check existence"], ["text", "Read text"],
                ["text_content", "Read textContent"], ["html", "Read HTML"],
                ["outer_html", "Read outerHTML"], ["attribute", "Read attribute"],
                ["value", "Read form value"], ["bbox", "Read position"],
                ["computed", "Read computed styles"], ["role", "Read role"],
                ["accessible_name", "Read accessible name"],
                ["visible", "Check visibility"], ["enabled", "Check enabled"],
                ["checked", "Check checked state"], ["focused", "Check focus"],
                ["set_text", "Set text"], ["set_html", "Set inner HTML"],
                ["insert_html", "Insert HTML"], ["set_attribute", "Set attribute"],
                ["remove_attribute", "Remove attribute"], ["fill", "Fill a form field"],
                ["clear", "Clear a form field"], ["type", "Type into an element"],
                ["press", "Press a key on an element"], ["select", "Select an option"],
                ["check", "Check"], ["uncheck", "Uncheck"], ["click", "Click"],
                ["dblclick", "Double click"], ["rightclick", "Right click"],
                ["hover", "Hover"], ["focus", "Focus"], ["blur", "Blur"],
                ["scroll_into_view", "Scroll into view"], ["remove", "Remove element"],
                ["wait_for", "Wait for a selector"],
            ]},
            {"key": "selector", "label": "CSS / Playwright selector", "type": "text"},
            {"key": "value", "label": "Value / key / CSS properties", "type": "text",
             "rows": 4},
            {"key": "attribute", "label": "Attribute", "type": "text"},
            {"key": "all", "label": "Apply to every match", "type": "boolean"},
            {"key": "state", "label": "Wait state", "type": "select", "options": [
                ["visible", "Visible"], ["hidden", "Hidden"],
                ["attached", "Attached"], ["detached", "Detached"]]},
            {"key": "html_position", "label": "Insert position", "type": "select",
             "options": [["beforeend", "Inside, at the end"], ["afterbegin", "Inside, at the start"],
                         ["beforebegin", "Before the element"], ["afterend", "After the element"]]},
            {"key": "max_chars", "label": "Maximum result characters", "type": "number",
             "min": 500, "max": 200_000, "step": 500},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 120, "step": 1},
        ],
    },
    "browser.eval": {
        "label": "Run page JavaScript", "icon": "⚡",
        "description": ("Evaluate one JavaScript expression in the shared authenticated "
                        "page, optionally with a JSON argument, and return its JSON "
                        "result. Powerful: it can read page storage and call same-origin "
                        "APIs, and promises are awaited. Requires OS access."),
        "danger": True,
        "config": {"expression": "", "arg": None, "max_chars": 20_000, "timeout": 30,
                   "allow_private": False},
        "params": [
            {"key": "expression", "label": "JavaScript expression", "type": "text",
             "rows": 6},
            {"key": "arg", "label": "JSON argument", "type": "json", "rows": 2},
            {"key": "max_chars", "label": "Maximum result characters", "type": "number",
             "min": 500, "max": 200_000, "step": 500},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 120, "step": 1},
        ],
    },
    "browser.context": {
        "label": "Manage tabs and context", "icon": "🗂",
        "description": ("Inspect tabs, open/switch/close pages, change viewport, extra "
                        "headers, offline or media emulation, geolocation, permissions and "
                        "timezone, configure request block/mock routes, dialog policy, and "
                        "read the network log, console/errors, performance metrics and "
                        "frame tree. Requires Playwright and OS access."),
        "danger": True,
        "config": {"action": "info", "index": 0, "url": "", "width": 1280,
                   "height": 800, "headers": {}, "offline": False,
                   "color_scheme": "no-preference", "reduced_motion": "no-preference",
                   "forced_colors": "", "contrast": "", "media": "",
                   "pattern": "", "kind": "block", "status": 200, "body": "",
                   "content_type": "", "delay_ms": 0, "latitude": 0.0,
                   "longitude": 0.0, "accuracy": 0.0, "timezone": "",
                   "permission": "", "origin": "", "accept": False,
                   "prompt_text": "", "method": "", "type": "", "query": "",
                   "limit": 100, "id": "", "all": False,
                   "timeout": 30, "allow_private": False},
        "params": [
            {"key": "action", "label": "Action", "type": "select", "options": [
                ["info", "Context and tabs"], ["open", "Open a tab"],
                ["switch", "Switch tab"], ["close", "Close tab"],
                ["viewport", "Set viewport"], ["headers", "Set extra headers"],
                ["offline", "Set offline"], ["media", "Emulate media"],
                ["geolocation", "Set or clear geolocation"],
                ["permissions", "Grant or clear browser permissions"],
                ["timezone", "Set or clear timezone override"],
                ["route", "Add a block or mock request rule"],
                ["routes", "List request rules"], ["unroute", "Remove request rules"],
                ["network", "Read the network log"], ["console", "Read console and errors"],
                ["performance", "Read performance metrics"], ["frames", "List frames"],
                ["dialog", "Set dialog accept/dismiss policy"],
                ["clear_logs", "Clear inspection logs"],
            ]},
            {"key": "index", "label": "Tab index", "type": "number", "min": 0, "max": 19},
            {"key": "url", "label": "URL / route pattern / log filter", "type": "template", "rows": 1},
            {"key": "width", "label": "Viewport width", "type": "number",
             "min": 320, "max": 3840, "step": 10},
            {"key": "height", "label": "Viewport height", "type": "number",
             "min": 200, "max": 2160, "step": 10},
            {"key": "headers", "label": "Extra HTTP headers or mock headers", "type": "json", "rows": 3},
            {"key": "offline", "label": "Offline", "type": "boolean"},
            {"key": "color_scheme", "label": "Colour scheme", "type": "select",
             "options": [["no-preference", "No preference"], ["light", "Light"],
                         ["dark", "Dark"]]},
            {"key": "reduced_motion", "label": "Reduced motion", "type": "select",
             "options": [["no-preference", "No preference"], ["reduce", "Reduce"]]},
            {"key": "forced_colors", "label": "Forced colours", "type": "select",
             "options": [["", "Unchanged"], ["active", "Active"], ["none", "None"]]},
            {"key": "contrast", "label": "Contrast", "type": "select",
             "options": [["", "Unchanged"], ["no-preference", "No preference"], ["more", "More"]]},
            {"key": "media", "label": "Media type", "type": "select",
             "options": [["", "Unchanged"], ["screen", "Screen"], ["print", "Print"]]},
            {"key": "pattern", "label": "Route pattern / filter", "type": "text"},
            {"key": "kind", "label": "Route kind", "type": "select",
             "options": [["block", "Block"], ["mock", "Mock response"]]},
            {"key": "status", "label": "Mock status / status filter", "type": "text"},
            {"key": "body", "label": "Mock response body", "type": "text", "rows": 3},
            {"key": "content_type", "label": "Mock content type", "type": "text"},
            {"key": "delay_ms", "label": "Mock delay (ms)", "type": "number",
             "min": 0, "max": 2000},
            {"key": "latitude", "label": "Latitude", "type": "number"},
            {"key": "longitude", "label": "Longitude", "type": "number"},
            {"key": "accuracy", "label": "Accuracy (m)", "type": "number"},
            {"key": "timezone", "label": "IANA timezone", "type": "text"},
            {"key": "permission", "label": "Permission name", "type": "text"},
            {"key": "origin", "label": "Permission origin", "type": "text"},
            {"key": "accept", "label": "Accept dialogs", "type": "boolean"},
            {"key": "prompt_text", "label": "Dialog prompt text", "type": "text"},
            {"key": "method", "label": "Log method filter", "type": "text"},
            {"key": "type", "label": "Log resource/console type filter", "type": "text"},
            {"key": "query", "label": "Console search", "type": "text"},
            {"key": "limit", "label": "Log limit", "type": "number",
             "min": 1, "max": 300},
            {"key": "id", "label": "Route rule id", "type": "text"},
            {"key": "all", "label": "Remove all routes", "type": "boolean"},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 120, "step": 1},
        ],
    },
    "browser.session": {
        "label": "Manage cookies and sessions", "icon": "🔐",
        "description": ("Inspect redacted cookies and storage, set cookies/local or session "
                        "storage, save and restore named session snapshots, or clear site "
                        "data. Cookie and storage values are never returned. Requires "
                        "Playwright and OS access."),
        "danger": True,
        "config": {"action": "info", "kind": "local", "key": "", "value": "",
                   "name": "", "url": "", "domain": "", "path": "/",
                   "same_site": "Lax", "http_only": False, "secure": False,
                   "expires": -1, "snapshot": "", "timeout": 30,
                   "allow_private": False},
        "params": [
            {"key": "action", "label": "Action", "type": "select", "options": [
                ["info", "Session summary"], ["cookies", "List cookies (redacted)"],
                ["set_cookie", "Set cookie"], ["remove_cookie", "Remove cookie"],
                ["clear_cookies", "Clear cookies"],
                ["storage", "List storage keys (redacted)"],
                ["set_storage", "Set storage item"],
                ["remove_storage", "Remove storage item"],
                ["clear_storage", "Clear current storage"],
                ["save", "Save session snapshot"], ["list", "List snapshots"],
                ["restore", "Restore session snapshot"], ["delete", "Delete snapshot"],
                ["clear", "Clear cookies and current storage"],
            ]},
            {"key": "kind", "label": "Storage kind", "type": "select", "options": [
                ["local", "localStorage"], ["session", "sessionStorage"]]},
            {"key": "key", "label": "Storage key", "type": "text"},
            {"key": "value", "label": "Value", "type": "text", "rows": 3},
            {"key": "name", "label": "Cookie name", "type": "text"},
            {"key": "url", "label": "Cookie URL scope", "type": "template", "rows": 1},
            {"key": "domain", "label": "Cookie domain", "type": "text"},
            {"key": "path", "label": "Cookie path", "type": "text"},
            {"key": "same_site", "label": "SameSite", "type": "select", "options": [
                ["Lax", "Lax"], ["Strict", "Strict"], ["None", "None"]]},
            {"key": "http_only", "label": "HttpOnly", "type": "boolean"},
            {"key": "secure", "label": "Secure", "type": "boolean"},
            {"key": "expires", "label": "Expiry (unix seconds, -1 session)", "type": "number"},
            {"key": "snapshot", "label": "Snapshot name", "type": "text"},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 120, "step": 1},
        ],
    },
    "browser.screenshot": {
        "label": "Screenshot a page", "icon": "📷",
        "description": ("Capture a page, optionally after actions, save it in the sandbox "
                        "and analyse the image locally. In the IDE it captures the shared "
                        "authenticated browser panel; url may be omitted for the current "
                        "page. Requires OS access; actions need Playwright."),
        "danger": True,
        "config": {"url": "", "path": "", "actions": [], "timeout": 30,
                   "width": 1280, "height": 900, "full_page": False, "ocr": False,
                   "allow_private": False},
        "params": [
            {"key": "url", "label": "URL", "type": "template", "rows": 1},
            {"key": "path", "label": "Save as", "type": "text",
             "help": "Relative path inside the sandbox; empty generates one."},
            {"key": "actions", "label": "Actions before the shot", "type": "json",
             "rows": 4},
            {"key": "width", "label": "Viewport width", "type": "number",
             "min": 320, "max": 3840, "step": 10},
            {"key": "height", "label": "Viewport height", "type": "number",
             "min": 200, "max": 2160, "step": 10},
            {"key": "full_page", "label": "Capture the full page", "type": "boolean"},
            {"key": "ocr", "label": "Read text with OCR", "type": "boolean",
             "help": "Requires pytesseract, Pillow and the tesseract binary."},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 120, "step": 1},
        ],
    },
    "image.inspect": {
        "label": "Inspect an image", "icon": "🖼",
        "description": ("Analyse an image: format, dimensions, EXIF, brightness, "
                        "dominant colours and optional OCR. Works offline; Pillow and "
                        "Tesseract add pixel statistics and text."),
        "danger": False,
        "config": {"path": "", "ocr": False},
        "params": [
            {"key": "path", "label": "Image path", "type": "template", "rows": 1},
            {"key": "ocr", "label": "Read text with OCR", "type": "boolean"},
        ],
    },
    "vision.analyze": {
        "label": "Ask a vision model", "icon": "👁",
        "description": ("Send an image to an OpenAI-compatible multimodal endpoint and "
                        "return the answer. The endpoint, model and API-key variable are "
                        "author configuration; OS access is required."),
        "danger": True,
        "config": {"path": "", "question": "", "endpoint": "", "model": "",
                   "api_key_env": "", "detail": "auto", "max_tokens": 700,
                   "timeout": 60, "allow_private": False},
        "params": [
            {"key": "path", "label": "Image path", "type": "template", "rows": 1},
            {"key": "question", "label": "Question", "type": "template", "rows": 3,
             "help": "What to ask about the image; empty asks for visible text and problems."},
            {"key": "endpoint", "label": "Chat-completions URL", "type": "text",
             "help": "For example https://api.openai.com/v1/chat/completions."},
            {"key": "model", "label": "Vision model", "type": "text"},
            {"key": "api_key_env", "label": "API-key environment variable", "type": "text",
             "help": "The name of the variable holding the key, not the key itself."},
            {"key": "max_tokens", "label": "Maximum answer tokens", "type": "number",
             "min": 64, "max": 4000, "step": 32},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 5, "max": 180, "step": 5},
        ],
    },
    "env.inspect": {
        "label": "Inspect the environment", "icon": "🧭",
        "description": ("Survey the project: languages, manifests, test/lint/build "
                        "commands, virtual environments, packages and entry points."),
        "danger": False,
        "config": {"path": "", "max_files": 20_000},
        "params": [
            {"key": "path", "label": "Project folder", "type": "text",
             "help": "Relative to the sandbox; empty surveys the whole workspace."},
            {"key": "max_files", "label": "Maximum files to scan", "type": "number",
             "min": 100, "max": 20_000, "step": 100},
        ],
    },
    "env.create": {
        "label": "Create an environment", "icon": "🧰",
        "description": ("Create a Python virtual environment or install Node "
                        "dependencies with the project's lockfile. Requires OS access; "
                        "commands are fixed argument lists."),
        "danger": True,
        "config": {"kind": "auto", "path": "", "python": "", "install": False,
                   "upgrade_pip": False, "timeout": 120},
        "params": [
            {"key": "kind", "label": "Kind", "type": "select",
             "options": [["auto", "Detect from the project"],
                         ["python", "Python virtual environment"],
                         ["node", "Node dependencies"]]},
            {"key": "path", "label": "Environment folder", "type": "text",
             "help": "Python only; empty uses .venv."},
            {"key": "python", "label": "Python interpreter", "type": "text",
             "help": "A name such as python3 or an existing executable path."},
            {"key": "install", "label": "Install dependencies", "type": "boolean",
             "help": "Python installs requirements.txt or the project in editable mode; "
                     "Node installs from its lockfile."},
            {"key": "upgrade_pip", "label": "Upgrade pip first", "type": "boolean"},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 10, "max": 600, "step": 10},
        ],
    },
    "env.run": {
        "label": "Run in the environment", "icon": "▶",
        "description": ("Run one command with the project's virtual environment on PATH. "
                        "The command is split into arguments unless shell is enabled. "
                        "Requires OS access."),
        "danger": True,
        "config": {"command": "", "venv": "", "timeout": 60, "shell": False},
        "params": [
            {"key": "command", "label": "Command", "type": "template", "rows": 2},
            {"key": "venv", "label": "Virtual environment", "type": "text",
             "help": "Relative path; empty auto-detects .venv, venv or env."},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 1, "max": 600, "step": 1},
            {"key": "shell", "label": "Use a shell", "type": "boolean",
             "help": "Off by default so pipes and substitutions are not interpreted."},
        ],
    },
    "system.inspect": {
        "label": "Inspect the host system", "icon": "🖥",
        "description": ("Survey the host: OS and kernel, CPU, memory, GPUs, display session, "
                        "installed executables on PATH (including Flatpak exports) and "
                        "installed Flatpak applications. Search executable names or paths "
                        "with query before assuming a tool is missing."),
        "danger": False,
        "config": {"section": "overview", "query": "", "limit": 100, "refresh": False},
        "params": [
            {"key": "section", "label": "Section", "type": "select",
             "options": [["overview", "Overview"], ["system", "System information"],
                         ["tools", "Executable tools"], ["flatpaks", "Flatpak apps"],
                         ["all", "Everything"]]},
            {"key": "query", "label": "Search", "type": "text",
             "help": "Substring matched against executable names and paths, or Flatpak "
                     "ids, names and versions."},
            {"key": "limit", "label": "Results", "type": "number", "min": 1, "max": 500},
            {"key": "refresh", "label": "Rescan the host", "type": "boolean"},
        ],
    },
    "script.run": {
        "label": "Write and run a script", "icon": "📜",
        "description": ("Write (optional) and run a script in any common language, Python "
                        "by default, inferred from content, shebang or extension. Python "
                        "scripts reuse a project virtual environment, can create one on "
                        "demand and can install requirements or validated package specs "
                        "first. The script is invoked directly as argv, never through a "
                        "shell. Requires OS access."),
        "danger": True,
        "config": {"path": "", "language": "auto", "args": [],
                   "cwd": "", "venv": "", "create_venv": False, "requirements": "",
                   "packages": [], "timeout": 120},
        "params": [
            {"key": "path", "label": "Script path", "type": "template", "rows": 1,
             "help": "Relative to the sandbox, for example scripts/report.py."},
            {"key": "content", "label": "Script source", "type": "template", "rows": 4,
             "help": "Optional. When given, the file is written atomically before it runs."},
            {"key": "language", "label": "Language", "type": "select",
             "options": [["auto", "Detect from extension or shebang"],
                         ["python", "Python"], ["shell", "Shell (bash/sh)"],
                         ["powershell", "PowerShell"], ["batch", "Windows batch"],
                         ["node", "Node.js"], ["typescript", "TypeScript (deno/bun)"],
                         ["ruby", "Ruby"], ["perl", "Perl"], ["php", "PHP"],
                         ["lua", "Lua"], ["r", "R"], ["julia", "Julia"],
                         ["go", "Go"], ["groovy", "Groovy"], ["tcl", "Tcl"]]},
            {"key": "args", "label": "Arguments", "type": "json",
             "help": "JSON list of arguments or a quoted command-line string."},
            {"key": "cwd", "label": "Working folder", "type": "text",
             "help": "Relative to the sandbox; empty uses the sandbox root."},
            {"key": "venv", "label": "Virtual environment", "type": "text",
             "help": "Python only: 'auto' or empty detects .venv/venv/env; a relative "
                     "path reuses or creates that environment."},
            {"key": "create_venv", "label": "Create the virtual environment",
             "type": "boolean",
             "help": "Create .venv (or the venv path) when it does not exist yet."},
            {"key": "requirements", "label": "Requirements file", "type": "text",
             "help": "Sandbox-relative requirements.txt installed into the Python venv."},
            {"key": "packages", "label": "Packages", "type": "json",
             "help": "JSON list of pip requirement specs installed before the script runs."},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 1, "max": 600, "step": 1},
        ],
    },
    "file.inspect": {
        "label": "Inspect a file", "icon": "🔍",
        "description": ("Type-aware metadata for any file: MIME, kind, language, "
                        "dimensions for images, archive entries, SQLite tables, a hex "
                        "head and a bounded text preview, plus the tool to read it next."),
        "danger": False,
        "config": {"preview_chars": 2_000, "max_entries": 50, "ocr": False},
        "params": [
            {"key": "path", "label": "Path", "type": "template", "rows": 1},
            {"key": "preview_chars", "label": "Preview characters", "type": "number",
             "min": 200, "max": 20_000, "step": 100},
            {"key": "max_entries", "label": "Archive entries", "type": "number",
             "min": 1, "max": 200, "step": 1},
            {"key": "ocr", "label": "Read image text with OCR", "type": "boolean"},
        ],
    },
    "file.read": {
        "label": "Read file", "icon": "▤",
        "description": "Read a UTF-8 or BOM-marked UTF-16 file from the agent sandbox, in line ranges.",
        "danger": False, "config": {},
        "params": [
            {"key": "path", "label": "Path", "type": "template", "rows": 1},
            {"key": "start_line", "label": "First line", "type": "number",
             "min": 1, "max": 1000000, "step": 1},
            {"key": "end_line", "label": "Last line", "type": "number",
             "min": 1, "max": 1000000, "step": 1,
             "help": "Defaults to 200 lines or about 3,600 characters; the result "
                     "reports next_start_line when more remain."},
            {"key": "max_chars", "label": "Character budget", "type": "number",
             "min": 200, "max": 20000, "step": 200,
             "help": "Raise the per-call budget up to 20,000 characters for one long span."},
            {"key": "symbol", "label": "Symbol name", "type": "text",
             "help": "Read the whole function or class with this name from the outline."},
            {"key": "ranges", "label": "Line ranges", "type": "json",
             "help": "Several disjoint spans as [[start_line, end_line], ...]."},
        ],
    },
    "file.write": {
        "label": "Write file", "icon": "▥",
        "description": ("Write a UTF-8 file inside the agent sandbox. Pass expected_sha256 "
                        "from file.read to refuse a write over a concurrent change."),
        "danger": False, "config": {},
        "params": [
            {"key": "path", "label": "Path", "type": "template", "rows": 1},
            {"key": "content", "label": "Content", "type": "template", "rows": 4},
            {"key": "expected_sha256", "label": "Expected SHA-256", "type": "text",
             "help": "Optional file.read hash. A mismatch refuses the write instead of "
                     "overwriting a change made after the read."},
        ],
    },
    "file.list": {
        "label": "List files", "icon": "≡",
        "description": "List files and folders in a sandbox directory with an optional glob pattern.",
        "danger": False, "config": {"pattern": "*"},
        "params": [
            {"key": "path", "label": "Folder", "type": "template", "rows": 1,
             "help": "Relative to the sandbox; empty lists the top level."},
            {"key": "pattern", "label": "Pattern", "type": "text",
             "help": "A glob such as *.py; **/name recurses from the folder."},
            {"key": "recursive", "label": "Recurse", "type": "boolean"},
            {"key": "max_entries", "label": "Maximum entries", "type": "number",
             "min": 1, "max": 1000, "step": 1},
        ],
    },
    "file.edit": {
        "label": "Edit file", "icon": "✎",
        "description": ("Replace one exact, unique block of text in a sandbox file. A miss "
                        "returns the closest block with line numbers; expected_sha256 "
                        "refuses a stale edit."),
        "danger": False, "config": {},
        "params": [
            {"key": "path", "label": "Path", "type": "template", "rows": 1},
            {"key": "old", "label": "Replace this text", "type": "template", "rows": 4},
            {"key": "new", "label": "With this text", "type": "template", "rows": 4},
            {"key": "replace_all", "label": "Replace every occurrence", "type": "boolean"},
            {"key": "expected_sha256", "label": "Expected SHA-256", "type": "text",
             "help": "Optional file.read hash. A mismatch refuses the edit instead of "
                     "editing a stale version."},
        ],
    },
    "file.search": {
        "label": "Search files", "icon": "⌕",
        "description": "Search sandbox text files by regular expression or literal text.",
        "danger": False, "config": {"regex": True, "case_sensitive": False, "include": ""},
        "params": [
            {"key": "query", "label": "Search for", "type": "template", "rows": 1},
            {"key": "regex", "label": "Treat as a regular expression", "type": "boolean"},
            {"key": "case_sensitive", "label": "Match case", "type": "boolean"},
            {"key": "include", "label": "File glob", "type": "text",
             "help": "For example *.py or src/*.cpp; comma-separates several globs. "
                     "Empty searches every text file."},
            {"key": "max_results", "label": "Maximum matches", "type": "number",
             "min": 1, "max": 500, "step": 1},
            {"key": "context", "label": "Context lines", "type": "number",
             "min": 0, "max": 5, "step": 1,
             "help": "Include up to this many lines before and after each match."},
            {"key": "files_only", "label": "Summarise by file", "type": "boolean",
             "help": "Also return unique files with match counts in files."},
        ],
    },
    "file.tree": {
        "label": "File tree", "icon": "▤",
        "description": "List the sandbox project tree with file sizes.",
        "danger": False, "config": {"max_entries": 600},
        "params": [
            {"key": "max_entries", "label": "Maximum entries", "type": "number",
             "min": 1, "max": 20000, "step": 1},
            {"key": "depth", "label": "Maximum depth", "type": "number",
             "min": 1, "max": 32, "step": 1,
             "help": "Folders deeper than this are listed but not entered."},
        ],
    },
    "file.delete": {
        "label": "Delete file", "icon": "⌫",
        "description": "Delete a sandbox file. The IDE snapshots it first.",
        "danger": True, "config": {},
        "params": [{"key": "path", "label": "Path", "type": "template", "rows": 1}],
    },
    "file.patch": {
        "label": "Apply a patch", "icon": "🩹",
        "description": ("Apply a unified diff or an ordered list of exact edits to one or "
                        "more sandbox files atomically. A hunk that does not match the "
                        "current file is refused with the expected and actual line."),
        "danger": False, "config": {},
        "params": [
            {"key": "diff", "label": "Unified diff", "type": "text", "rows": 8,
             "help": "A unified diff with ---/+++ headers and @@ hunks; may cover several files."},
            {"key": "path", "label": "File path (edits mode)", "type": "template",
             "rows": 1},
            {"key": "edits", "label": "Edits", "type": "json", "rows": 4,
             "help": "A JSON list of {old, new, replace_all?} objects applied in order to path."},
            {"key": "expected_sha256", "label": "Expected SHA-256", "type": "text",
             "help": "Optional single-file hash from file.read; a mismatch refuses the patch."},
        ],
    },
    "file.move": {
        "label": "Move or rename", "icon": "➦",
        "description": ("Move or rename a file or folder inside the sandbox. Refuses "
                        "symlink sources and overwrites nothing unless overwrite is true."),
        "danger": True, "config": {"overwrite": False},
        "params": [
            {"key": "from", "label": "Source path", "type": "template", "rows": 1},
            {"key": "to", "label": "Destination path", "type": "template", "rows": 1},
            {"key": "overwrite", "label": "Replace an existing file", "type": "boolean"},
        ],
    },
    "file.copy": {
        "label": "Copy file or folder", "icon": "⧉",
        "description": ("Copy a file or folder inside the sandbox with bounded recursion; "
                        "symlinks are skipped and existing files need overwrite."),
        "danger": False, "config": {"overwrite": False},
        "params": [
            {"key": "from", "label": "Source path", "type": "template", "rows": 1},
            {"key": "to", "label": "Destination path", "type": "template", "rows": 1},
            {"key": "overwrite", "label": "Replace an existing file", "type": "boolean"},
        ],
    },
    "text.diff": {
        "label": "Compare text", "icon": "⇄",
        "description": ("Compare two sandbox files or two text strings and return a unified "
                        "diff, similarity and added/removed line counts."),
        "danger": False,
        "config": {"context": 3, "ignore_whitespace": False, "max_chars": 20000},
        "params": [
            {"key": "left", "label": "Left file", "type": "template", "rows": 1},
            {"key": "right", "label": "Right file", "type": "template", "rows": 1},
            {"key": "left_text", "label": "Left text", "type": "text", "rows": 3},
            {"key": "right_text", "label": "Right text", "type": "text", "rows": 3},
            {"key": "context", "label": "Context lines", "type": "number",
             "min": 0, "max": 10, "step": 1},
            {"key": "ignore_whitespace", "label": "Ignore whitespace", "type": "boolean"},
            {"key": "max_chars", "label": "Maximum diff characters", "type": "number",
             "min": 500, "max": 40000, "step": 500},
        ],
    },
    "json.query": {
        "label": "Query JSON", "icon": "❮❯",
        "description": ("Query JSON or JSON Lines from a sandbox file or inline data with a "
                        "bounded path language: keys, indices, wildcards, slices, recursive "
                        "descent, filters and JSON Pointer."),
        "danger": False,
        "config": {"query": "$", "format": "auto", "limit": 100, "max_chars": 20000},
        "params": [
            {"key": "path", "label": "JSON file", "type": "template", "rows": 1},
            {"key": "data", "label": "Inline JSON", "type": "json", "rows": 3,
             "help": "JSON value or JSON string; used instead of path."},
            {"key": "query", "label": "Path expression", "type": "template", "rows": 1,
             "help": "For example $.items[*].name, $..id, $[1:3], "
                     "$[?(@.status == \"open\")] or /a/b/0."},
            {"key": "format", "label": "Input format", "type": "select",
             "options": [["auto", "Auto"], ["json", "JSON"], ["jsonl", "JSON Lines"]]},
            {"key": "limit", "label": "Maximum matches", "type": "number",
             "min": 1, "max": 5000, "step": 1},
            {"key": "max_chars", "label": "Maximum characters per value", "type": "number",
             "min": 200, "max": 40000, "step": 200},
        ],
    },
    "json.validate": {
        "label": "Validate JSON", "icon": "✓",
        "description": ("Validate JSON or JSON Lines (file or inline) against the bounded "
                        "JSON Schema subset and return precise path errors."),
        "danger": False, "config": {"format": "auto", "max_errors": 50},
        "params": [
            {"key": "path", "label": "JSON file", "type": "template", "rows": 1},
            {"key": "data", "label": "Inline JSON", "type": "json", "rows": 3},
            {"key": "schema", "label": "Schema", "type": "json", "rows": 4},
            {"key": "schema_path", "label": "Schema file", "type": "template", "rows": 1},
            {"key": "format", "label": "Input format", "type": "select",
             "options": [["auto", "Auto"], ["json", "JSON"], ["jsonl", "JSON Lines"]]},
            {"key": "max_errors", "label": "Maximum errors", "type": "number",
             "min": 1, "max": 50, "step": 1},
        ],
    },
    "csv.write": {
        "label": "Write CSV / TSV", "icon": "▤",
        "description": ("Write or append CSV/TSV rows to a sandbox file atomically, with "
                        "stable columns and an optional expected hash."),
        "danger": False,
        "config": {"delimiter": "", "header": True, "append": False},
        "params": [
            {"key": "path", "label": "Path", "type": "template", "rows": 1},
            {"key": "rows", "label": "Rows", "type": "json", "rows": 4,
             "help": "A JSON list of objects or lists of values."},
            {"key": "columns", "label": "Columns", "type": "json", "rows": 2,
             "help": "Optional list of column names for order, selection or append matching."},
            {"key": "delimiter", "label": "Delimiter", "type": "text",
             "help": "Leave empty to detect from the file name; use \\t for tabs."},
            {"key": "header", "label": "Write a header row", "type": "boolean"},
            {"key": "append", "label": "Append to the existing file", "type": "boolean"},
            {"key": "expected_sha256", "label": "Expected SHA-256", "type": "text",
             "help": "Optional file.read hash; a mismatch refuses the write."},
        ],
    },
    "code.symbols": {
        "label": "Search symbols", "icon": "ƒ",
        "description": ("Find symbol definitions (Python AST and bounded patterns for other "
                        "languages) or references across files in the sandbox."),
        "danger": False,
        "config": {"mode": "definitions", "kind": "", "exact": False, "regex": False,
                   "case_sensitive": False, "max_results": 100},
        "params": [
            {"key": "query", "label": "Symbol name or pattern", "type": "template",
             "rows": 1},
            {"key": "path", "label": "File or folder", "type": "text",
             "help": "Relative to the sandbox; empty searches the whole workspace."},
            {"key": "mode", "label": "Mode", "type": "select",
             "options": [["definitions", "Definitions"], ["references", "References"]]},
            {"key": "kind", "label": "Symbol kind", "type": "text",
             "help": "Optional filter such as function, class, method or type."},
            {"key": "exact", "label": "Exact name match", "type": "boolean"},
            {"key": "regex", "label": "Treat query as a regular expression", "type": "boolean"},
            {"key": "case_sensitive", "label": "Match case", "type": "boolean"},
            {"key": "max_results", "label": "Maximum results", "type": "number",
             "min": 1, "max": 300, "step": 1},
        ],
    },
    "time.calc": {
        "label": "Date and time", "icon": "◷",
        "description": ("Parse ISO-8601 dates and timestamps, add durations, compare two "
                        "dates, convert timezones and format. Naive values are UTC unless "
                        "timezone is set."),
        "danger": False,
        "config": {"action": "parse", "unit": "days", "timezone": ""},
        "params": [
            {"key": "action", "label": "Action", "type": "select",
             "options": [["parse", "Parse"], ["add", "Add duration"],
                         ["diff", "Difference"], ["format", "Format"],
                         ["convert", "Convert timezone"]]},
            {"key": "value", "label": "Date, time or timestamp", "type": "template",
             "rows": 1},
            {"key": "start", "label": "Start (diff)", "type": "template", "rows": 1},
            {"key": "end", "label": "End (diff)", "type": "template", "rows": 1},
            {"key": "amount", "label": "Amount", "type": "number"},
            {"key": "unit", "label": "Unit", "type": "select",
             "options": [["seconds", "Seconds"], ["minutes", "Minutes"],
                         ["hours", "Hours"], ["days", "Days"], ["weeks", "Weeks"],
                         ["months", "Months"], ["years", "Years"]]},
            {"key": "timezone", "label": "Timezone", "type": "text",
             "help": "IANA name such as UTC, Asia/Kolkata or Europe/London, or +05:30."},
            {"key": "format", "label": "Format string", "type": "text",
             "help": "strftime pattern for action=format, for example %Y-%m-%d %H:%M."},
        ],
    },
    "archive.list": {
        "label": "List archive", "icon": "🗜",
        "description": ("List entries, sizes, timestamps and safety flags of a zip or tar "
                        "archive in the sandbox."),
        "danger": False, "config": {"limit": 200},
        "params": [
            {"key": "path", "label": "Archive path", "type": "template", "rows": 1},
            {"key": "limit", "label": "Maximum entries", "type": "number",
             "min": 1, "max": 10000, "step": 1},
        ],
    },
    "archive.extract": {
        "label": "Extract archive", "icon": "📦",
        "description": ("Safely extract bounded members of a zip or tar archive into a "
                        "sandbox folder; refuses traversal, symlinks, encrypted entries, "
                        "oversized members and suspicious compression ratios."),
        "danger": True,
        "config": {"destination": "", "members": [], "overwrite": False,
                   "max_files": 1000, "max_bytes": 209715200},
        "params": [
            {"key": "path", "label": "Archive path", "type": "template", "rows": 1},
            {"key": "destination", "label": "Destination folder", "type": "text",
             "help": "Relative to the sandbox; empty uses the archive name without its suffix."},
            {"key": "members", "label": "Members", "type": "json",
             "help": "Optional list of names, folders or glob patterns to extract."},
            {"key": "overwrite", "label": "Replace existing files", "type": "boolean"},
            {"key": "max_files", "label": "Maximum files", "type": "number",
             "min": 1, "max": 2000, "step": 1},
            {"key": "max_bytes", "label": "Maximum total bytes", "type": "number",
             "min": 1, "max": 209715200, "step": 1},
        ],
    },
    "archive.create": {
        "label": "Create archive", "icon": "🗄",
        "description": ("Create a zip, tar, tar.gz, tar.bz2 or tar.xz archive from sandbox "
                        "files or folders."),
        "danger": True,
        "config": {"format": "", "overwrite": False, "base": ""},
        "params": [
            {"key": "path", "label": "Archive path", "type": "template", "rows": 1},
            {"key": "sources", "label": "Sources", "type": "json", "rows": 3,
             "help": "A JSON list of files or folders inside the sandbox."},
            {"key": "format", "label": "Format", "type": "select",
             "options": [["", "From suffix"], ["zip", "zip"], ["tar", "tar"],
                         ["tar.gz", "tar.gz"], ["tar.bz2", "tar.bz2"],
                         ["tar.xz", "tar.xz"]]},
            {"key": "base", "label": "Base folder", "type": "text",
             "help": "Optional sandbox folder archive names are relative to."},
            {"key": "overwrite", "label": "Replace an existing archive", "type": "boolean"},
        ],
    },
    "memory": {
        "label": "Agent memory", "icon": "▤",
        "description": "Persistent key/value memory for this agent.",
        "danger": False, "config": {},
        "params": [
            {"key": "action", "label": "Action", "type": "select",
             "options": [["get", "Get"], ["set", "Set"], ["list", "List"], ["delete", "Delete"]]},
            {"key": "key", "label": "Key", "type": "template", "rows": 1},
            {"key": "value", "label": "Value", "type": "template", "rows": 2},
        ],
    },
    "math.eval": {
        "label": "Math / expression", "icon": "∑",
        "description": "Evaluate a sandboxed arithmetic expression.",
        "danger": False, "config": {},
        "params": [{"key": "expression", "label": "Expression", "type": "expression", "rows": 1}],
    },
    "time.now": {
        "label": "Current time", "icon": "◷",
        "description": "Return the current local and UTC time.",
        "danger": False, "config": {}, "params": [],
    },
    "code.outline": {
        "label": "Code outline", "icon": "☷",
        "description": ("List named classes, functions, methods, types and imports in one "
                        "source file with line numbers. Python uses the AST; other "
                        "languages use bounded line patterns."),
        "danger": False,
        "config": {"path": "", "max_symbols": 300},
        "params": [
            {"key": "path", "label": "File path", "type": "template", "rows": 1},
            {"key": "max_symbols", "label": "Maximum symbols", "type": "number",
             "min": 1, "max": 300, "step": 1},
        ],
    },
    "code.verify": {
        "label": "Verify the project", "icon": "✓",
        "description": ("Run up to five test/lint/build checks without a shell, using the "
                        "project virtual environment, and return each status plus failure "
                        "lines. Empty commands auto-detect project checks. OS access required."),
        "danger": True,
        "config": {"path": "", "commands": [], "venv": "", "timeout": 180,
                   "max_commands": 5, "fail_fast": False},
        "params": [
            {"key": "commands", "label": "Checks", "type": "json", "rows": 4,
             "help": "A JSON list of command strings (or argv lists). Empty detects the "
                     "project's test/lint/build commands."},
            {"key": "path", "label": "Project folder", "type": "text",
             "help": "Relative to the sandbox; empty uses the workspace root."},
            {"key": "venv", "label": "Virtual environment", "type": "text",
             "help": "Relative path; empty auto-detects .venv, venv or env."},
            {"key": "timeout", "label": "Total time budget (seconds)", "type": "number",
             "min": 5, "max": 900, "step": 5},
            {"key": "max_commands", "label": "Maximum checks", "type": "number",
             "min": 1, "max": 5, "step": 1},
            {"key": "fail_fast", "label": "Stop at the first failure", "type": "boolean"},
        ],
    },
    "code.diagnostics": {
        "label": "Code diagnostics", "icon": "⚕",
        "description": "Check Python syntax (and pyflakes rules when installed) and JSON validity. "
                       "Only .py, .pyw and .json files are checked; unsupported files are reported "
                       "as skipped rather than as a pass.",
        "danger": False, "config": {},
        "params": [{"key": "path", "label": "File or folder", "type": "text",
                   "help": "Empty checks the whole sandbox."}],
    },
    "sqlite.query": {
        "label": "SQLite query", "icon": "▦",
        "description": "Run one parameterized SQL statement against a SQLite database inside the sandbox. "
                       "Read-only unless the ability config sets write to true.",
        "danger": False, "config": {"path": "", "write": False, "timeout": 5, "max_rows": 200},
        "params": [
            {"key": "path", "label": "Database file", "type": "template", "rows": 1},
            {"key": "sql", "label": "SQL statement", "type": "template", "rows": 5},
            {"key": "params", "label": "Bound parameters", "type": "json", "rows": 2,
             "help": "A JSON list or object bound to ? or :name placeholders."},
            {"key": "max_rows", "label": "Maximum rows", "type": "number",
             "min": 1, "max": 5000, "step": 1},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number",
             "min": 1, "max": 30, "step": 1},
        ],
    },
    "csv.read": {
        "label": "Read CSV / TSV", "icon": "▤",
        "description": "Read a delimited text file from the sandbox as columns and records.",
        "danger": False, "config": {"delimiter": "", "header": True, "max_rows": 1000},
        "params": [
            {"key": "path", "label": "Path", "type": "template", "rows": 1},
            {"key": "delimiter", "label": "Delimiter", "type": "text",
             "help": "Leave empty to detect from the file name; use \\t for tabs."},
            {"key": "header", "label": "First row is a header", "type": "boolean"},
            {"key": "max_rows", "label": "Maximum rows", "type": "number",
             "min": 1, "max": 10000, "step": 1},
            {"key": "offset", "label": "Skip rows", "type": "number",
             "min": 0, "max": 1000000, "step": 1},
            {"key": "columns", "label": "Columns", "type": "json",
             "help": "Optional list of column names to return in this order."},
        ],
    },
    "git.inspect": {
        "label": "Inspect Git", "icon": "⑂",
        "description": ("Read-only git status, diff, log, show or branches for a project "
                        "folder inside the sandbox."),
        "danger": False, "config": {"action": "status", "limit": 30, "max_chars": 12000},
        "params": [
            {"key": "action", "label": "Action", "type": "select",
             "options": [["status", "Status"], ["diff", "Diff"], ["log", "Recent commits"],
                         ["show", "Show a commit"], ["branches", "Branches"]]},
            {"key": "path", "label": "Path filter", "type": "text",
             "help": "Optional workspace-relative file or folder."},
            {"key": "ref", "label": "Commit ref", "type": "text",
             "help": "Used by show: HEAD, a branch name or a commit hash."},
            {"key": "staged", "label": "Diff the index", "type": "boolean"},
            {"key": "limit", "label": "Maximum commits or branches", "type": "number",
             "min": 1, "max": 200, "step": 1},
            {"key": "max_chars", "label": "Maximum output characters", "type": "number",
             "min": 500, "max": 50000, "step": 500},
        ],
    },
    "shell.exec": {
        "label": "Shell command", "icon": "⌘",
        "description": ("Run a command on this machine. Requires OS access "
                        "(allow_os_access or MARIANA_AGENT_ALLOW_OS / ALLOW_SHELL)."),
        "danger": True, "config": {"timeout": 30},
        "params": [
            {"key": "command", "label": "Command", "type": "template", "rows": 2},
            {"key": "cwd", "label": "Working folder", "type": "text",
             "help": "Relative to the sandbox; empty runs in the workspace root."},
            {"key": "timeout", "label": "Timeout (seconds)", "type": "number", "min": 1, "max": 600, "step": 1},
        ],
    },
    "ask_user": {
        "label": "Ask the user", "icon": "?",
        "description": ("Ask the user a short decision question with 2 to 4 concrete "
                        "options and an optional free-text answer, for an ambiguous, "
                        "subjective or visual brief instead of guessing."),
        "danger": False, "config": {"timeout": 300},
        "params": [
            {"key": "question", "label": "Question", "type": "template", "rows": 2},
            {"key": "options", "label": "Options", "type": "json", "rows": 3,
             "help": "A JSON list of 2 to 4 concrete labels unless free text is allowed."},
            {"key": "allow_free_text", "label": "Allow a free-text answer", "type": "boolean"},
            {"key": "timeout", "label": "Wait at most (seconds)", "type": "number",
             "min": 1, "max": 3600, "step": 1},
        ],
    },
}

DEFAULT_NODE_DATA = {
    "start": {},
    "end": {"output": "{{ last }}"},
    "llm": {"model": "", "system": "", "prompt": "", "format": "text",
            "temperature": 0.7, "max_tokens": 512, "fallback_model": ""},
    "agent": {"model": "", "system": "", "goal": "", "abilities": [], "max_iterations": 6,
              "temperature": 0.3, "max_tokens": 1024, "fallback_model": ""},
    "swarm": {"model": "", "leader_model": "", "system": "", "goal": "",
              "criteria": "", "agents": [], "tools": [], "strategy": "auto", "rounds": 1,
              "effort": "", "adaptive_effort": True, "reflection": True, "delegate": "",
              "max_agents": 16, "max_steps": 6, "max_seconds": 240, "checks": [],
              "write": False, "memory": True, "ipc": True},
    "tool": {"ability": "", "input": {}},
    "condition": {"expression": "true"},
    "assert": {"expression": "true", "message": ""},
    "validate": {"target": "", "schema": {"type": "object"}, "mode": "fail"},
    "transform": {"template": "", "format": "text", "assign": {}},
    "delay": {"seconds": 1},
    "human": {"prompt": "", "kind": "approve", "choices": [], "default": "", "timeout": 3600},
    "subagent": {"agent": "", "input": "{{ last }}"},
    "foreach": {"items": "{{ last }}", "agent": "", "input": "{{ item }}", "max_items": 20},
    "memory": {"action": "set", "key": "", "value": ""},
    "note": {"text": ""},
}
HUMAN_KINDS = ("approve", "text", "choice")
# Node types that must lead somewhere; ``end`` and ``condition`` are checked separately.
_FLOWING_TYPES = frozenset(NODE_TYPES) - {"end", "condition"}

DEFAULT_SETTINGS = {
    "max_steps": 100,
    "timeout": 120,
    "on_error": "stop",
    "max_output_chars": 60000,
    "autonomous": False,
}

DEFAULT_SWARM = {
    "max_agents": DEFAULT_SWARM_AGENTS,
    "max_steps": 8,
    "max_rounds": 2,
    "max_seconds": 300,
    "max_messages": 200,
    "max_message_chars": 4000,
    "max_memory_entries": 120,
    "max_memory_chars": 8000,
    "max_context_chars": 400000,
    "max_agent_context_chars": 96000,
    "max_context_item_chars": 32000,
    "max_model_concurrency": 32,
    "max_tool_concurrency": 64,
    "allow_write": False,
    "allow_ipc": True,
    "shared_memory": True,
}


class AMLValidationError(ValueError):
    def __init__(self, errors, warnings=None):
        self.errors = errors if isinstance(errors, list) else [errors]
        self.warnings = warnings or []
        super().__init__("; ".join(self.errors))


def slugify(value: str, fallback: str = "agent") -> str:
    slug = _SLUG.sub("-", str(value).lower()).strip("-")
    return slug or fallback


def new_id(prefix: str = "n") -> str:
    return f"{prefix}-{int(time.time() * 1000):x}-{int.from_bytes(os.urandom(2), 'big'):x}"


def parse_document(text: str) -> dict:
    if text.isascii():
        oversized = len(text) > MAX_DOCUMENT_BYTES
    else:
        oversized = len(text.encode("utf-8")) > MAX_DOCUMENT_BYTES
    if oversized:
        raise AMLValidationError("AML document exceeds 1 MB")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # optional
        except ImportError as error:
            raise AMLValidationError(
                "Invalid JSON; install PyYAML to import YAML AML"
            ) from error
        try:
            value = yaml.safe_load(text)
        except Exception as error:  # noqa: BLE001 - YAML parser errors vary
            raise AMLValidationError(f"Invalid JSON or YAML: {error}") from error
    if not isinstance(value, dict):
        raise AMLValidationError("AML document must be an object")
    return value


def normalize_agent(document: dict) -> dict:
    if not isinstance(document, dict):
        raise AMLValidationError("Agent document must be an object")
    name = str(document.get("name") or "Untitled agent").strip()[:120] or "Untitled agent"
    agent_id = slugify(document.get("id") or name)
    abilities = []
    seen_abilities = set()
    raw_abilities = document.get("abilities")
    for index, item in enumerate(raw_abilities if isinstance(raw_abilities, list) else []):
        if not isinstance(item, dict):
            continue
        ability_type = str(item.get("type") or "").strip()
        ability_id = slugify(item.get("id") or f"{ability_type}-{index}", "ability")
        if ability_id in seen_abilities:
            raise AMLValidationError(f"Duplicate ability id: {ability_id}")
        seen_abilities.add(ability_id)
        defaults = ABILITY_TYPES.get(ability_type, {}).get("config", {})
        config = dict(defaults)
        if isinstance(item.get("config"), dict):
            config.update(item["config"])
        abilities.append({
            "id": ability_id,
            "type": ability_type,
            "label": str(item.get("label") or ABILITY_TYPES.get(ability_type, {}).get("label") or ability_type),
            "enabled": item.get("enabled", True) is True,
            "config": config,
        })
    nodes = []
    node_ids = set()
    raw_nodes = document.get("nodes")
    for index, item in enumerate(raw_nodes if isinstance(raw_nodes, list) else []):
        if not isinstance(item, dict):
            continue
        node_type = str(item.get("type") or "").strip()
        node_id = slugify(item.get("id") or f"{node_type}-{index}", "node")
        if node_id in node_ids:
            raise AMLValidationError(f"Duplicate node id: {node_id}")
        node_ids.add(node_id)
        data = dict(DEFAULT_NODE_DATA.get(node_type, {}))
        if isinstance(item.get("data"), dict):
            data.update(item["data"])
        nodes.append({
            "id": node_id,
            "type": node_type,
            "label": str(item.get("label") or NODE_TYPES.get(node_type, {}).get("label") or node_type)[:80],
            "x": _number(item.get("x"), 80.0),
            "y": _number(item.get("y"), 80.0),
            "data": data,
        })
    edges = []
    seen_edges = set()
    raw_edges = document.get("edges")
    for item in raw_edges if isinstance(raw_edges, list) else []:
        if not isinstance(item, dict):
            continue
        source, target = str(item.get("from") or ""), str(item.get("to") or "")
        when = str(item.get("when") or "always")
        key = (source, target, when)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        edge = {"from": source, "to": target, "when": when}
        if item.get("label"):
            edge["label"] = str(item["label"])[:80]
        edges.append(edge)
    settings = dict(DEFAULT_SETTINGS)
    if isinstance(document.get("settings"), dict):
        settings.update(document["settings"])
    schedule = document.get("schedule") if isinstance(document.get("schedule"), dict) else {}
    schedule = {
        "enabled": schedule.get("enabled", False) is True,
        "type": str(schedule.get("type") or "manual"),
        "interval_minutes": _number(schedule.get("interval_minutes"), 60.0),
        "cron": str(schedule.get("cron") or ""),
        "once_at": str(schedule.get("once_at") or ""),
        "input": schedule.get("input") if isinstance(schedule.get("input"), dict) else {},
    }
    trigger = document.get("trigger") if isinstance(document.get("trigger"), dict) else {}
    input_schema = {}
    if isinstance(document.get("input_schema"), dict):
        try:
            input_schema = json.loads(json.dumps(document["input_schema"], ensure_ascii=False))
        except (TypeError, ValueError):
            input_schema = {}
    return {
        "aml": AML_VERSION,
        "kind": "agent",
        "id": agent_id,
        "name": name,
        "description": str(document.get("description") or "")[:2000],
        "version": str(document.get("version") or "1.0.0")[:40],
        "icon": str(document.get("icon") or "◈")[:4],
        "model": str(document.get("model") or "").strip(),
        "model_settings": document.get("model_settings") if isinstance(document.get("model_settings"), dict) else {},
        "vars": _initial_vars(document.get("vars")),
        "input_schema": input_schema,
        "swarm": _swarm_policy(document.get("swarm")),
        "settings": {
            "max_steps": int(_number(settings.get("max_steps"), 100.0)),
            "timeout": int(_number(settings.get("timeout"), 120.0)),
            "on_error": str(settings.get("on_error") or "stop"),
            "max_output_chars": int(_number(settings.get("max_output_chars"), 60000.0)),
            "autonomous": settings.get("autonomous") is True,
        },
        "abilities": abilities,
        "nodes": nodes,
        "edges": edges,
        "trigger": {"type": str(trigger.get("type") or "manual")},
        "schedule": schedule,
        "created": str(document.get("created") or "") or datetime.now().isoformat(timespec="seconds"),
        "updated": datetime.now().isoformat(timespec="seconds"),
    }


def _number(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _initial_vars(value):
    """Top-level starting variables: plain JSON, bounded so a document stays portable."""
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, item in list(value.items())[:100]:
        name = str(key).strip()[:80]
        if not name:
            continue
        try:
            result[name] = json.loads(json.dumps(item, ensure_ascii=False, default=str))
        except (TypeError, ValueError):
            result[name] = str(item)
    return result


def _swarm_policy(value) -> dict:
    """Document-wide swarm defaults and security caps; a swarm node may narrow them."""
    result = dict(DEFAULT_SWARM)
    if not isinstance(value, dict):
        return result
    for key in ("max_agents", "max_steps", "max_rounds", "max_seconds",
                "max_messages", "max_message_chars", "max_memory_entries",
                "max_memory_chars", "max_context_chars", "max_agent_context_chars",
                "max_context_item_chars", "max_model_concurrency", "max_tool_concurrency"):
        result[key] = int(_number(value.get(key), float(DEFAULT_SWARM[key])))
    result["max_agents"] = max(1, min(MAX_SWARM_AGENTS, result["max_agents"]))
    for key in ("allow_write", "allow_ipc", "shared_memory"):
        result[key] = value.get(key, DEFAULT_SWARM[key]) is True
    return result


def validate_agent(document: dict, known_agent_ids: set[str] | None = None) -> dict:
    """Normalize and check an AML document.

    Returns ``{"ok", "errors", "warnings", "issues", "agent"}``.  ``issues`` is the
    structured form — each entry names the node, edge or field it concerns so a
    designer can pin it to the canvas; ``errors``/``warnings`` are the same
    messages as plain strings.
    """
    agent = normalize_agent(document)
    issues: list[dict] = []

    def problem(level: str, message: str, node=None, edge=None, field=None) -> None:
        issues.append({"level": level, "message": message, "node": node, "edge": edge, "field": field})

    def error(message, **where):
        problem("error", message, **where)

    def warning(message, **where):
        problem("warning", message, **where)

    # Normalisation is lossy on purpose.  Report malformed raw entries here so a
    # document cannot silently become valid after its bad pieces were dropped.
    for section, child_key in (("abilities", "config"), ("nodes", "data"), ("edges", None)):
        raw_section = document.get(section)
        if raw_section is not None and not isinstance(raw_section, list):
            error(f"{section} must be an array", field=section)
            continue
        for index, item in enumerate(raw_section or []):
            if not isinstance(item, dict):
                error(f"{section}[{index}] must be an object", field=section)
                continue
            if child_key and child_key in item and not isinstance(item[child_key], dict):
                error(f"{section}[{index}].{child_key} must be an object", field=section)
    raw_abilities = document.get("abilities")
    for index, item in enumerate(raw_abilities if isinstance(raw_abilities, list) else []):
        if isinstance(item, dict) and "enabled" in item and not isinstance(item["enabled"], bool):
            error(f"abilities[{index}].enabled must be true or false", field="abilities")
    raw_schedule = document.get("schedule")
    if raw_schedule is not None and not isinstance(raw_schedule, dict):
        error("schedule must be an object", field="schedule")
    elif isinstance(raw_schedule, dict) and "enabled" in raw_schedule \
            and not isinstance(raw_schedule["enabled"], bool):
        error("schedule.enabled must be true or false", field="schedule")
    raw_settings = document.get("model_settings")
    if raw_settings is not None and not isinstance(raw_settings, dict):
        error("model_settings must be an object", field="model_settings")
    elif isinstance(raw_settings, dict):
        if "top_p" in raw_settings:
            try:
                top_p = float(raw_settings["top_p"])
                if not math.isfinite(top_p) or not 0.01 <= top_p <= 1:
                    raise ValueError
            except (TypeError, ValueError):
                error("model_settings.top_p must be between 0.01 and 1",
                      field="model_settings")
        if "device" in raw_settings and not isinstance(raw_settings["device"], str):
            error("model_settings.device must be a string", field="model_settings")

    declared = str(document.get("aml") or AML_VERSION)
    if declared not in SUPPORTED_VERSIONS:
        warning(f"Document declares AML {declared}; this runtime implements {AML_VERSION}")
    if document.get("kind") is not None and str(document["kind"]).strip() != "agent":
        error("AML kind must be agent", field="kind")
    raw_input_schema = document.get("input_schema")
    if raw_input_schema is not None:
        if not isinstance(raw_input_schema, dict):
            error("input_schema must be a JSON schema object", field="input_schema")
        else:
            for issue in schema_errors(raw_input_schema):
                error(f"input_schema: {issue}", field="input_schema")
    raw_settings = document.get("settings")
    if isinstance(raw_settings, dict) and "autonomous" in raw_settings \
            and not isinstance(raw_settings["autonomous"], bool):
        error("settings.autonomous must be true or false", field="settings")
    raw_vars = document.get("vars")
    if raw_vars is not None and not isinstance(raw_vars, dict):
        error("vars must be a JSON object", field="vars")
    elif isinstance(raw_vars, dict):
        if len(raw_vars) > 100:
            error("vars may contain at most 100 keys", field="vars")
        for key in raw_vars:
            if not str(key).strip() or len(str(key)) > 80:
                error("Every vars key must be 1-80 characters", field="vars")
                break
    if not agent["name"]:
        error("Agent name is required")
    if agent["settings"]["on_error"] not in {"stop", "continue"}:
        error("settings.on_error must be stop or continue")
    autonomous = agent["settings"].get("autonomous") is True
    steps_high = AUTONOMOUS_MAX_ITERATIONS if autonomous else 1000
    timeout_high = AUTONOMOUS_MAX_SECONDS if autonomous else 3600
    if not 1 <= agent["settings"]["max_steps"] <= steps_high:
        error(f"settings.max_steps must be between 1 and {steps_high}")
    if not 1 <= agent["settings"]["timeout"] <= timeout_high:
        error(f"settings.timeout must be between 1 and {timeout_high} seconds")
    if not 1000 <= agent["settings"]["max_output_chars"] <= 1_000_000:
        error("settings.max_output_chars must be between 1000 and 1000000")
    raw_swarm = document.get("swarm")
    if raw_swarm is not None and not isinstance(raw_swarm, dict):
        error("swarm must be a JSON object", field="swarm")
    policy = agent["swarm"]
    for key, low, high in (("max_agents", 1, MAX_SWARM_AGENTS), ("max_steps", 1, 24),
                           ("max_rounds", 0, 4), ("max_seconds", 10, 3600),
                           ("max_messages", 0, 1000), ("max_message_chars", 200, 20000),
                           ("max_memory_entries", 0, 1000), ("max_memory_chars", 200, 100000),
                           ("max_context_chars", 0, 2_000_000),
                           ("max_agent_context_chars", 0, 500_000),
                           ("max_context_item_chars", 500, 200_000),
                           ("max_model_concurrency", 1, 64),
                           ("max_tool_concurrency", 1, 128)):
        if not low <= policy[key] <= high:
            error(f"swarm.{key} must be between {low} and {high}", field="swarm")
    if isinstance(raw_swarm, dict):
        for key in ("allow_write", "allow_ipc", "shared_memory"):
            if key in raw_swarm and not isinstance(raw_swarm[key], bool):
                error(f"swarm.{key} must be true or false", field="swarm")
    ability_ids = {item["id"] for item in agent["abilities"]}
    ability_types = {item["id"]: item["type"] for item in agent["abilities"]}
    for ability in agent["abilities"]:
        if ability["type"] not in ABILITY_TYPES:
            error(f"Ability {ability['id']} has unknown type {ability['type']}")
    nodes = {node["id"]: node for node in agent["nodes"]}
    if not nodes:
        error("Agent needs at least one node")
    starts = [node for node in agent["nodes"] if node["type"] == "start"]
    ends = [node for node in agent["nodes"] if node["type"] == "end"]
    if len(starts) != 1:
        error("Agent must have exactly one start node")
    if not ends:
        error("Agent needs at least one end node")
    known_agent_ids = known_agent_ids or set()
    for node in agent["nodes"]:
        node_type, node_id = node["type"], node["id"]
        if node_type not in NODE_TYPES:
            error(f"Node {node_id} has unknown type {node_type}", node=node_id)
            continue
        data = node["data"]
        if node_type == "tool":
            if not data.get("ability"):
                error(f"Ability node {node_id} needs an ability id", node=node_id, field="ability")
            elif data["ability"] not in ability_ids:
                error(f"Node {node_id} references missing ability {data['ability']}",
                      node=node_id, field="ability")
        if node_type in {"subagent", "foreach"}:
            what = "Agent" if node_type == "subagent" else "For-each"
            if not data.get("agent"):
                error(f"{what} node {node_id} needs a target agent id", node=node_id, field="agent")
            elif data["agent"] == agent["id"]:
                error(f"{what} node {node_id} cannot call itself", node=node_id, field="agent")
            elif known_agent_ids and data["agent"] not in known_agent_ids:
                warning(f"{what} node {node_id} references agent {data['agent']} which does not exist yet",
                        node=node_id, field="agent")
        if node_type == "foreach":
            try:
                if not 1 <= int(data.get("max_items", 20)) <= 200:
                    error(f"For-each node {node_id} max_items must be between 1 and 200",
                          node=node_id, field="max_items")
            except (TypeError, ValueError, OverflowError):
                error(f"For-each node {node_id} max_items must be a number", node=node_id, field="max_items")
        if node_type == "condition":
            try:
                sample = _sample_context()
                sample["nodes"] = {
                    other: {"text": "", "result": False, "value": None, "output": ""} for other in nodes
                }
                sample["vars"] = {"example": True}
                evaluate_expression(str(data.get("expression") or "true"), sample, lenient=True)
            except Exception as failure:  # noqa: BLE001
                error(f"Condition node {node_id}: {failure}", node=node_id, field="expression")
        if node_type == "assert":
            try:
                sample = _sample_context()
                sample["nodes"] = {
                    other: {"text": "", "result": False, "value": None, "output": ""} for other in nodes
                }
                sample["vars"] = {"example": True}
                evaluate_expression(str(data.get("expression") or "true"), sample, lenient=True)
            except Exception as failure:  # noqa: BLE001
                error(f"Assert node {node_id}: {failure}", node=node_id, field="expression")
        if node_type == "validate":
            mode = str(data.get("mode") or "fail")
            if mode not in {"fail", "warn"}:
                error(f"Validate node {node_id} mode must be fail or warn",
                      node=node_id, field="mode")
            schema = data.get("schema")
            if not isinstance(schema, dict):
                error(f"Validate node {node_id} needs a JSON schema object",
                      node=node_id, field="schema")
            else:
                for issue in schema_errors(schema):
                    error(f"Validate node {node_id} schema: {issue}",
                          node=node_id, field="schema")
        if node_type == "delay":
            try:
                if not 0 <= float(data.get("seconds", 0)) <= 300:
                    error(f"Delay node {node_id} must be between 0 and 300 seconds",
                          node=node_id, field="seconds")
            except (TypeError, ValueError):
                error(f"Delay node {node_id} seconds must be a number", node=node_id, field="seconds")
        if node_type == "human":
            kind = data.get("kind", "approve")
            if kind not in HUMAN_KINDS:
                error(f"Human node {node_id} kind must be approve, text, or choice",
                      node=node_id, field="kind")
            choices = data.get("choices")
            if kind == "choice" and not (isinstance(choices, list) and choices):
                error(f"Human node {node_id} needs a list of choices", node=node_id, field="choices")
            try:
                if not 0 <= float(data.get("timeout", 3600)) <= 86400:
                    error(f"Human node {node_id} timeout must be between 0 and 86400 seconds",
                          node=node_id, field="timeout")
            except (TypeError, ValueError):
                error(f"Human node {node_id} timeout must be a number", node=node_id, field="timeout")
        if node_type == "agent":
            iterations_high = AUTONOMOUS_MAX_ITERATIONS if autonomous else 40
            try:
                if not 1 <= int(data.get("max_iterations", 6)) <= iterations_high:
                    error(f"AI agent node {node_id} max_iterations must be between "
                          f"1 and {iterations_high}",
                          node=node_id, field="max_iterations")
            except (TypeError, ValueError, OverflowError):
                error(f"AI agent node {node_id} max_iterations must be a number",
                      node=node_id, field="max_iterations")
            chosen = data.get("abilities") or []
            if not isinstance(chosen, list):
                error(f"AI agent node {node_id} abilities must be a list of ability ids",
                      node=node_id, field="abilities")
                chosen = []
            for ability_id in chosen:
                if not isinstance(ability_id, str):
                    error(f"Node {node_id} ability ids must be strings",
                          node=node_id, field="abilities")
                elif ability_id not in ability_ids:
                    error(f"Node {node_id} references missing ability {ability_id}",
                          node=node_id, field="abilities")
            if not ability_ids:
                warning(f"AI agent node {node_id} has no abilities to use; it will answer like a plain LLM call",
                        node=node_id, field="abilities")
        if node_type == "swarm":
            _validate_swarm_node(node, data, ability_types, policy, error, warning)
        if node_type in {"llm", "agent"}:
            fallback = data.get("fallback_model")
            if not isinstance(fallback, str):
                error(f"Node {node_id} fallback_model must be a model id string",
                      node=node_id, field="fallback_model")
            elif fallback.strip() and fallback.strip() == str(
                    data.get("model") or agent.get("model") or "").strip():
                warning(f"Node {node_id} fallback_model is the same as its main model and "
                        "will not be used", node=node_id, field="fallback_model")
        if node_type in {"llm", "agent", "swarm"} and not agent["model"] and not str(data.get("model") or ""):
            label = {"llm": "LLM", "agent": "AI agent", "swarm": "Swarm"}[node_type]
            warning(f"{label} node {node_id} has no model; the run will use the first available chat model",
                    node=node_id, field="model")
        if node_type == "llm" and data.get("format", "text") not in {"text", "json"}:
            error(f"LLM node {node_id} format must be text or json", node=node_id, field="format")
    node_ids = set(nodes)
    for edge in agent["edges"]:
        pair = [edge["from"], edge["to"]]
        if edge["from"] not in node_ids:
            error(f"Edge starts at missing node {edge['from']}", edge=pair)
        if edge["to"] not in node_ids:
            error(f"Edge points at missing node {edge['to']}", edge=pair)
        if edge["when"] not in {"always", "true", "false"}:
            error(f"Edge {edge['from']}→{edge['to']} has invalid when={edge['when']}", edge=pair)
    for node in agent["nodes"]:
        outgoing = [edge for edge in agent["edges"] if edge["from"] == node["id"]]
        if node["type"] == "condition":
            branches = {edge["when"] for edge in outgoing}
            if "true" not in branches or "false" not in branches:
                warning(f"Condition {node['id']} does not define both true and false branches",
                        node=node["id"])
        elif node["type"] in _FLOWING_TYPES:
            if not outgoing:
                warning(f"Node {node['id']} has no outgoing edge", node=node["id"])
            elif len(outgoing) > 1:
                warning(
                    f"Node {node['id']} has {len(outgoing)} outgoing edges; only the first "
                    f"(to {outgoing[0]['to']}) is followed. Use a condition to branch",
                    node=node["id"],
                )
    reachable = _reachable(nodes, agent["edges"], starts[0]["id"] if starts else None)
    for node in agent["nodes"]:
        if node["id"] not in reachable:
            warning(f"Node {node['id']} is unreachable from start", node=node["id"])
    if _has_cycle(nodes, agent["edges"]):
        warning("The flow contains a cycle; max_steps protects the run but make sure it terminates")
    for node in agent["nodes"]:
        if node["type"] not in {"llm", "agent", "swarm"}:
            continue
        for key, low, high in (("temperature", 0, 5), ("max_tokens", 1, 131072),
                               ("retry", 0, 5), ("retry_delay", 0, 60)):
            if key not in node["data"] or node["data"][key] in (None, ""):
                continue
            try:
                value = float(node["data"][key])
                if not math.isfinite(value) or not low <= value <= high:
                    raise ValueError
            except (TypeError, ValueError):
                error(f"Node {node['id']} {key} must be between {low} and {high}",
                      node=node["id"], field=key)
    if agent["schedule"]["enabled"]:
        if agent["schedule"]["type"] == "manual":
            error("Enable a schedule type (interval, cron, or once) or disable the schedule",
                  field="schedule")
        for message in _validate_schedule(agent["schedule"]):
            error(message, field="schedule")
        schedule_inputs = validate_input(agent, agent["schedule"].get("input"))
        if schedule_inputs:
            detail = "; ".join(
                f"{issue['path']}: {issue['message']}" for issue in schedule_inputs[:3]
            )
            warning(f"schedule.input does not match input_schema: {detail}", field="schedule")
    if any(ability["type"] == "shell.exec" for ability in agent["abilities"]):
        warning("This agent requests shell access; it stays disabled unless MARIANA_AGENT_ALLOW_SHELL=1")
    errors = [issue["message"] for issue in issues if issue["level"] == "error"]
    warnings = [issue["message"] for issue in issues if issue["level"] == "warning"]
    return {"ok": not errors, "errors": errors, "warnings": warnings, "issues": issues, "agent": agent}


def validate_input(agent: dict, value) -> list[dict]:
    """Return schema violations for a run input against an agent's input_schema.

    An absent or empty schema accepts every JSON value.  The errors use the
    same ``{path, rule, message}`` shape as a ``validate`` node, so AMP can
    expose them unchanged.
    """
    schema = agent.get("input_schema") if isinstance(agent, dict) else None
    if not isinstance(schema, dict) or not schema:
        return []
    return validate_value(value, schema)


def _validate_swarm_node(node: dict, data: dict, ability_types: dict[str, str], policy: dict,
                         error, warning) -> None:
    """Check a swarm node against the language and the document-wide swarm policy."""
    node_id = node["id"]
    strategy = str(data.get("strategy") or "auto")
    if strategy not in SWARM_STRATEGIES:
        error(f"Swarm node {node_id} strategy must be one of {', '.join(SWARM_STRATEGIES)}",
              node=node_id, field="strategy")
    try:
        rounds = int(data.get("rounds", 1))
        if not 0 <= rounds <= 4:
            error(f"Swarm node {node_id} rounds must be between 0 and 4",
                  node=node_id, field="rounds")
        elif rounds > policy["max_rounds"]:
            warning(f"Swarm node {node_id} asks for {rounds} feedback rounds; "
                    f"swarm.max_rounds caps it at {policy['max_rounds']}",
                    node=node_id, field="rounds")
    except (TypeError, ValueError, OverflowError):
        error(f"Swarm node {node_id} rounds must be a number", node=node_id, field="rounds")
    for key, low, high in (("max_agents", 1, MAX_SWARM_AGENTS), ("max_steps", 1, 12),
                           ("max_seconds", 10, 1800)):
        try:
            value = int(data.get(key, DEFAULT_NODE_DATA["swarm"][key]))
            if not low <= value <= high:
                error(f"Swarm node {node_id} {key} must be between {low} and {high}",
                      node=node_id, field=key)
            elif key == "max_agents" and value > policy["max_agents"]:
                warning(f"Swarm node {node_id} may use at most {policy['max_agents']} agents "
                        "because of the document's swarm policy", node=node_id, field=key)
            elif key == "max_steps" and value > policy["max_steps"]:
                warning(f"Swarm node {node_id} max_steps is capped at {policy['max_steps']} "
                        "by the document's swarm policy", node=node_id, field=key)
            elif key == "max_seconds" and value > policy["max_seconds"]:
                warning(f"Swarm node {node_id} time budget is capped at {policy['max_seconds']} s "
                        "by the document's swarm policy", node=node_id, field=key)
        except (TypeError, ValueError, OverflowError):
            error(f"Swarm node {node_id} {key} must be a number", node=node_id, field=key)
    for key in ("write", "memory", "ipc", "reflection", "adaptive_effort"):
        if key in data and data[key] is not None and not isinstance(data[key], bool):
            error(f"Swarm node {node_id} {key} must be true or false", node=node_id, field=key)
    delegate = data.get("delegate")
    if delegate not in (None, "", "true", "false", True, False):
        error(f"Swarm node {node_id} delegate must be empty, true or false",
              node=node_id, field="delegate")
    effort = str(data.get("effort") or "")
    if effort not in {"", "low", "medium", "high"}:
        error(f"Swarm node {node_id} effort must be empty, low, medium or high",
              node=node_id, field="effort")
    checks = data.get("checks")
    if checks not in (None, "", []):
        if isinstance(checks, str):
            checks = [checks]
        if not isinstance(checks, list):
            error(f"Swarm node {node_id} checks must be a list of commands",
                  node=node_id, field="checks")
        else:
            if len(checks) > 6:
                error(f"Swarm node {node_id} allows at most 6 checks",
                      node=node_id, field="checks")
            for command in checks:
                if not isinstance(command, str) or not command.strip():
                    error(f"Swarm node {node_id} checks must be non-empty commands",
                          node=node_id, field="checks")
                elif len(command) > 500:
                    error(f"Swarm node {node_id} checks are limited to 500 characters",
                          node=node_id, field="checks")
    tools = data.get("tools") or []
    if not isinstance(tools, list):
        error(f"Swarm node {node_id} tools must be a list of ability ids",
              node=node_id, field="tools")
        tools = []
    for ability_id in tools:
        if not isinstance(ability_id, str):
            error(f"Swarm node {node_id} ability ids must be strings",
                  node=node_id, field="tools")
        elif ability_id != "*" and ability_id not in ability_types:
            error(f"Node {node_id} references missing ability {ability_id}",
                  node=node_id, field="tools")
    write = data.get("write") is True
    if write and not policy["allow_write"]:
        error(f"Swarm node {node_id} asks to edit files, but swarm.allow_write is false; "
              "set it to true at the top of the document or disable write",
              node=node_id, field="write")
    if write:
        chosen = list(ability_types) if "*" in tools else tools if tools else list(ability_types)
        write_abilities = {ability_id for ability_id in chosen
                           if isinstance(ability_id, str)
                           and ability_types.get(ability_id) in
                           {"file.write", "file.edit", "file.delete", "file.patch",
                            "file.move", "file.copy", "csv.write", "archive.extract",
                            "archive.create", "shell.exec",
                            "env.create", "env.run", "script.run", "browser.act",
                            "browser.screenshot", "browser.dom", "browser.eval",
                            "browser.context", "browser.session", "download.fetch"}}
        if not write_abilities:
            warning(f"Swarm node {node_id} allows writing, but no write ability is granted",
                    node=node_id, field="write")
    agents = data.get("agents") or []
    if isinstance(agents, str):
        try:
            agents = json.loads(agents)
        except json.JSONDecodeError:
            if "{{" in agents:
                agents = []  # rendered from the flow context at run time
            else:
                agents = None
    if agents is not None and not isinstance(agents, list):
        error(f"Swarm node {node_id} agents must be a JSON list", node=node_id, field="agents")
        agents = []
    if len(agents) > MAX_SWARM_AGENTS:
        error(f"Swarm node {node_id} may define at most {MAX_SWARM_AGENTS} agents",
              node=node_id, field="agents")
    for index, item in enumerate(agents[:MAX_SWARM_AGENTS]):
        if isinstance(item, str):
            if not item.strip():
                error(f"Swarm node {node_id} agent {index + 1} has an empty task",
                      node=node_id, field="agents")
        elif isinstance(item, dict):
            if not str(item.get("task") or item.get("goal") or "").strip():
                error(f"Swarm node {node_id} agent {index + 1} needs a task",
                      node=node_id, field="agents")
            depends_on = item.get("depends_on")
            if depends_on is not None:
                if (not isinstance(depends_on, list)
                        or any(not isinstance(dep, str) for dep in depends_on)):
                    error(f"Swarm node {node_id} agent {index + 1} depends_on must be a "
                          "list of agent ids", node=node_id, field="agents")
                elif item.get("id") and str(item["id"]) in depends_on:
                    error(f"Swarm node {node_id} agent {index + 1} cannot depend on itself",
                          node=node_id, field="agents")
            if "plan" in item and not isinstance(item["plan"], (list, dict)):
                warning(f"Swarm node {node_id} agent {index + 1} plan should be a step list",
                        node=node_id, field="agents")
        else:
            error(f"Swarm node {node_id} agent {index + 1} must be a task string or an object",
                  node=node_id, field="agents")
    if data.get("ipc") is False:
        warning(f"Swarm node {node_id} disables agent-to-agent messages; members only share the blackboard",
                node=node_id, field="ipc")


def _schedule_moment(value) -> datetime:
    """Parse an ISO schedule time as a naive local datetime.

    Aware values (``Z`` or an offset) are converted to local time so they can be
    compared with ``datetime.now()``; the previous code accepted them during
    validation and then raised a ``TypeError`` on every scheduler tick.
    """
    text = str(value or "").strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is not None:
        moment = moment.astimezone().replace(tzinfo=None)
    return moment


def _validate_schedule(schedule: dict) -> list[str]:
    kind = schedule.get("type")
    errors = []
    if kind == "interval":
        if not 1 <= float(schedule.get("interval_minutes", 0)) <= 525600:
            errors.append("Schedule interval must be between 1 minute and 1 year")
    elif kind == "cron":
        try:
            parse_cron(schedule.get("cron", ""))
        except ValueError as error:
            errors.append(str(error))
    elif kind == "once":
        try:
            _schedule_moment(schedule.get("once_at", ""))
        except ValueError:
            errors.append("Schedule once_at must be an ISO date-time")
    elif kind not in {"manual", "interval", "cron", "once"}:
        errors.append("Schedule type must be manual, interval, cron, or once")
    return errors


def _reachable(nodes: dict, edges: list[dict], start_id: str | None) -> set[str]:
    if not start_id:
        return set()
    outgoing: dict[str, list[str]] = {}
    for edge in edges:
        outgoing.setdefault(edge["from"], []).append(edge["to"])
    seen, stack = set(), [start_id]
    while stack:
        node = stack.pop()
        if node in seen or node not in nodes:
            continue
        seen.add(node)
        stack.extend(outgoing.get(node, []))
    return seen


def _has_cycle(nodes: dict, edges: list[dict]) -> bool:
    """Cycle check without recursion: long valid flows must not hit the limit."""
    outgoing: dict[str, list[str]] = {}
    for edge in edges:
        outgoing.setdefault(edge["from"], []).append(edge["to"])
    state: dict[str, int] = {}  # 0 unseen, 1 on the stack, 2 done
    for root in nodes:
        if state.get(root, 0):
            continue
        state[root] = 1
        stack = [(root, iter(outgoing.get(root, [])))]
        while stack:
            node, children = stack[-1]
            try:
                child = next(children)
            except StopIteration:
                state[node] = 2
                stack.pop()
                continue
            child_state = state.get(child, 0)
            if child_state == 1:
                return True
            if child_state == 0:
                state[child] = 1
                stack.append((child, iter(outgoing.get(child, []))))
    return False


# ---------------------------------------------------------------------------
# Safe expressions and templates
# ---------------------------------------------------------------------------
class ExpressionError(ValueError):
    pass


#: Largest string/list/tuple/dict an expression may produce.  Without a bound,
#: ``'x' * 10**9`` allocates a gigabyte before any caller sees the result.
MAX_EXPRESSION_RESULT = 100_000


def _check_expression_size(value):
    if isinstance(value, (str, bytes, list, tuple, dict, set)) \
            and len(value) > MAX_EXPRESSION_RESULT:
        raise ExpressionError(
            f"Expression result is too large (max {MAX_EXPRESSION_RESULT} items)")
    return value


def _stringify(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


@lru_cache(maxsize=256)
def _expression_pattern(pattern: str) -> re.Pattern:
    return re.compile(pattern)


def _matches(value, pattern) -> bool:
    if len(str(pattern)) > 300:
        raise ExpressionError("Regular expression is too long")
    return _expression_pattern(str(pattern)).search(str(value)) is not None


def _get_path(value, path: str, default=None):
    current = value
    for part in str(path).split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, (list, tuple)) and part.isdigit():
            try:
                current = current[int(part)]
            except IndexError:
                return default
        else:
            return default
    return current


_HELPERS = {
    "contains": lambda value, needle: str(needle) in str(value),
    "startswith": lambda value, prefix: str(value).startswith(str(prefix)),
    "endswith": lambda value, suffix: str(value).endswith(str(suffix)),
    "lower": lambda value: str(value).lower(),
    "upper": lambda value: str(value).upper(),
    "trim": lambda value: str(value).strip(),
    "split": lambda value, sep=None: str(value).split(sep),
    "join": lambda values, sep="": str(sep).join(str(item) for item in values),
    "len": lambda value: len(value),
    "length": lambda value: len(value),
    "str": lambda value: _stringify(value),
    "int": lambda value: int(value),
    "float": lambda value: float(value),
    "bool": lambda value: bool(value),
    "json": lambda value: json.loads(value) if isinstance(value, str) else value,
    "dumps": lambda value: json.dumps(value, ensure_ascii=False),
    "coalesce": lambda *values: next((value for value in values if value not in (None, "")), None),
    "matches": _matches,
    "get": _get_path,
    "now": lambda: datetime.now().isoformat(timespec="seconds"),
    "today": lambda: datetime.now().date().isoformat(),
    "min": min,
    "max": max,
    "round": round,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
}

_ALLOWED_METHODS = {
    str: {"lower", "upper", "strip", "lstrip", "rstrip", "startswith", "endswith",
          "split", "replace", "find", "count", "join"},
    dict: {"get", "keys", "values", "items"},
    list: {"count", "index"},
}


def _sample_context() -> dict:
    return {
        "input": {"message": "hello", "value": 1},
        "vars": {"example": True},
        "last": "hello",
        "nodes": {"start": {"message": "hello"}},
        "agent": {"id": "example", "name": "Example"},
        "now": "2026-01-01T00:00:00",
    }


@lru_cache(maxsize=256)
def _parsed_expression(expression: str):
    return ast.parse(expression, mode="eval")


class _SafeEvaluator(ast.NodeVisitor):
    def __init__(self, context: dict, lenient: bool = False):
        self.context = context
        self.helpers = _HELPERS
        self.lenient = lenient

    def evaluate(self, expression: str):
        if len(expression) > 800:
            raise ExpressionError("Expression is too long (max 800 characters)")
        try:
            tree = _parsed_expression(expression)
        except SyntaxError as error:
            raise ExpressionError(f"Invalid expression: {error.msg}") from error
        try:
            return _check_expression_size(self.visit(tree.body))
        except ExpressionError:
            raise
        except Exception as error:  # noqa: BLE001 - arithmetic/type errors are expression failures
            if self.lenient:
                return None
            raise ExpressionError(f"Expression failed: {error}") from error

    def generic_visit(self, node):
        raise ExpressionError(f"Unsupported expression element: {type(node).__name__}")

    def visit_Constant(self, node):
        return node.value

    def visit_Name(self, node):
        if node.id in {"true", "false", "null"}:
            return {"true": True, "false": False, "null": None}[node.id]
        if node.id in self.context:
            return self.context[node.id]
        if node.id in self.helpers:
            return self.helpers[node.id]
        if self.lenient:
            return None
        raise ExpressionError(f"Unknown name: {node.id}")

    def visit_List(self, node):
        return [self.visit(item) for item in node.elts]

    def visit_Tuple(self, node):
        return tuple(self.visit(item) for item in node.elts)

    def visit_Dict(self, node):
        return {self.visit(key): self.visit(value) for key, value in zip(node.keys, node.values)}

    def visit_Attribute(self, node):
        value = self.visit(node.value)
        if isinstance(value, dict) and node.attr in value:
            return value[node.attr]
        if self.lenient:
            return None
        raise ExpressionError(f"Cannot read .{node.attr} from {type(value).__name__}")

    def visit_Subscript(self, node):
        value = self.visit(node.value)
        key = self.visit(node.slice)
        try:
            return value[key]
        except (KeyError, IndexError, TypeError) as error:
            if self.lenient:
                return None
            raise ExpressionError(f"Invalid index: {error}") from error

    def visit_Slice(self, node):
        return slice(
            self.visit(node.lower) if node.lower else None,
            self.visit(node.upper) if node.upper else None,
            self.visit(node.step) if node.step else None,
        )

    def visit_UnaryOp(self, node):
        value = self.visit(node.operand)
        if isinstance(node.op, ast.Not):
            return not value
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return +value
        raise ExpressionError("Unsupported unary operator")

    def visit_BinOp(self, node):
        left, right = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return _check_expression_size(left + right)
        if isinstance(node.op, ast.Sub):
            return _check_expression_size(left - right)
        if isinstance(node.op, ast.Mult):
            for sequence, count in ((left, right), (right, left)):
                if (isinstance(sequence, (str, list, tuple)) and isinstance(count, int)
                        and len(sequence) * max(0, count) > MAX_EXPRESSION_RESULT):
                    raise ExpressionError(
                        f"Expression result is too large (max {MAX_EXPRESSION_RESULT} items)")
            return _check_expression_size(left * right)
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return _check_expression_size(left % right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ExpressionError("Exponent is too large")
            return left ** right
        raise ExpressionError("Unsupported binary operator")

    def visit_BoolOp(self, node):
        """``and``/``or`` as in Python: short-circuit and return the deciding operand.

        ``{{ input.name or 'anonymous' }}`` therefore yields the name, not ``True``,
        and ``a and a.b`` never evaluates ``a.b`` when ``a`` is empty.
        """
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise ExpressionError("Unsupported boolean operator")
        stop_on = isinstance(node.op, ast.Or)
        value = None
        for operand in node.values:
            value = self.visit(operand)
            if bool(value) == stop_on:
                return value
        return value

    def visit_Compare(self, node):
        left = self.visit(node.left)
        for operation, comparator in zip(node.ops, node.comparators):
            right = self.visit(comparator)
            if not _compare(operation, left, right):
                return False
            left = right
        return True

    def visit_IfExp(self, node):
        return self.visit(node.body) if self.visit(node.test) else self.visit(node.orelse)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name):
            if node.func.id not in self.helpers:
                raise ExpressionError(f"Unknown function: {node.func.id}")
            function = self.helpers[node.func.id]
        elif isinstance(node.func, ast.Attribute):
            owner = self.visit(node.func.value)
            allowed = _ALLOWED_METHODS.get(type(owner))
            if not allowed or node.func.attr not in allowed:
                raise ExpressionError(f"Method .{node.func.attr} is not allowed")
            function = getattr(owner, node.func.attr)
        else:
            raise ExpressionError("Only named helpers and safe methods can be called")
        args = [self.visit(arg) for arg in node.args]
        kwargs = {
            keyword.arg: self.visit(keyword.value)
            for keyword in node.keywords if keyword.arg
        }
        try:
            result = function(*args, **kwargs)
        except ExpressionError:
            raise
        except Exception as error:  # noqa: BLE001 - surface a readable expression error
            if self.lenient:
                return None
            raise ExpressionError(f"Expression failed: {error}") from error
        if isinstance(result, (str, int, float, bool, list, tuple, dict)) or result is None:
            return _check_expression_size(result)
        if type(result).__name__ in {"dict_keys", "dict_values", "dict_items"}:
            return _check_expression_size(list(result))
        raise ExpressionError("Expression returned an unsupported value")


def _compare(operation, left, right) -> bool:
    if isinstance(operation, ast.Eq):
        return left == right
    if isinstance(operation, ast.NotEq):
        return left != right
    if isinstance(operation, ast.Lt):
        return left < right
    if isinstance(operation, ast.LtE):
        return left <= right
    if isinstance(operation, ast.Gt):
        return left > right
    if isinstance(operation, ast.GtE):
        return left >= right
    if isinstance(operation, ast.In):
        return left in right
    if isinstance(operation, ast.NotIn):
        return left not in right
    if isinstance(operation, ast.Is):
        return left is right
    if isinstance(operation, ast.IsNot):
        return left is not right
    raise ExpressionError("Unsupported comparison")


def evaluate_expression(expression: str, context: dict, lenient: bool = False):
    return _SafeEvaluator(context, lenient=lenient).evaluate(expression)


_TEMPLATE_PATTERN = re.compile(r"\{\{\s*(.+?)\s*\}\}", re.S)


def render_template(value, context: dict):
    if not isinstance(value, str):
        return value
    if "{{" not in value:
        return value
    stripped = value.strip()
    # A whole-string expression may legally contain braces (dict/list literals),
    # but more than one opening marker always means interpolation.
    if stripped.startswith("{{") and stripped.endswith("}}") and stripped.count("{{") == 1:
        try:
            return evaluate_expression(stripped[2:-2].strip(), context)
        except ExpressionError as error:
            raise ExpressionError(f"Template {value!r}: {error}") from error

    def replace(found):
        try:
            return _stringify(evaluate_expression(found.group(1), context))
        except ExpressionError as error:
            raise ExpressionError(f"Template {found.group(0)!r}: {error}") from error

    return _TEMPLATE_PATTERN.sub(replace, value)


def render_data(value, context: dict):
    if isinstance(value, str):
        return render_template(value, context)
    if isinstance(value, list):
        return [render_data(item, context) for item in value]
    if isinstance(value, dict):
        return {key: render_data(item, context) for key, item in value.items()}
    return value


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------
_MONTHS = {name: index for index, name in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
)}
_WEEKDAYS = {
    name: (index + 1) % 7
    for index, name in enumerate(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])
}


def _cron_field(text: str, minimum: int, maximum: int, names: dict | None = None) -> tuple[set[int], bool]:
    text = text.strip().lower()
    if names:
        for name, value in names.items():
            text = re.sub(rf"\b{name}\b", str(value), text)
    values: set[int] = set()
    restricted = text != "*"
    for part in text.split(","):
        step = 1
        if "/" in part:
            part, step_text = part.split("/", 1)
            step = int(step_text)
            if step <= 0:
                raise ValueError("Cron step must be positive")
        if part in {"*", ""}:
            start, end = minimum, maximum
        elif "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
        else:
            start = end = int(part)
        if start < minimum or end > maximum or start > end:
            raise ValueError(f"Cron value {part} is outside {minimum}-{maximum}")
        values.update(range(start, end + 1, step))
    if not values:
        raise ValueError("Cron field is empty")
    return values, restricted


def parse_cron(expression: str) -> dict:
    fields = str(expression).split()
    if len(fields) != 5:
        raise ValueError("Cron expression must have 5 fields: minute hour day month weekday")
    minute, _ = _cron_field(fields[0], 0, 59)
    hour, _ = _cron_field(fields[1], 0, 23)
    day, day_restricted = _cron_field(fields[2], 1, 31)
    month, _ = _cron_field(fields[3], 1, 12, _MONTHS)
    weekday, weekday_restricted = _cron_field(fields[4], 0, 7, _WEEKDAYS)
    # Standard cron accepts both 0 and 7 for Sunday.  Map the value after the
    # field is parsed so a range such as 5-7 keeps Friday and Saturday instead
    # of becoming 5-0.
    weekday = {0 if value == 7 else value for value in weekday}
    return {
        "minute": minute, "hour": hour, "day": day, "month": month,
        "weekday": weekday, "day_restricted": day_restricted,
        "weekday_restricted": weekday_restricted,
    }


def _cron_matches(moment: datetime, fields: dict) -> bool:
    if moment.minute not in fields["minute"] or moment.hour not in fields["hour"]:
        return False
    if moment.month not in fields["month"]:
        return False
    day_ok = moment.day in fields["day"]
    weekday_ok = (moment.weekday() + 1) % 7 in fields["weekday"]
    if fields["day_restricted"] and fields["weekday_restricted"]:
        return day_ok or weekday_ok
    return day_ok and weekday_ok


def next_cron(expression: str, after: datetime | None = None) -> datetime:
    fields = parse_cron(expression)
    moment = (after or datetime.now()).replace(second=0, microsecond=0) + timedelta(minutes=1)
    # Scan candidate days rather than every minute.  Eight years covers the next
    # leap day, while a day whose date fields cannot match costs one iteration.
    last_day = (moment + timedelta(days=366 * 8)).date()
    day = moment.date()
    hours = sorted(fields["hour"])
    minutes = sorted(fields["minute"])
    while day <= last_day:
        month_ok = day.month in fields["month"]
        day_ok = day.day in fields["day"]
        weekday_ok = ((day.weekday() + 1) % 7) in fields["weekday"]
        date_ok = ((day_ok or weekday_ok)
                   if fields["day_restricted"] and fields["weekday_restricted"]
                   else day_ok and weekday_ok)
        if month_ok and date_ok:
            midnight = datetime.combine(day, datetime.min.time())
            for hour in hours:
                for minute in minutes:
                    candidate = midnight.replace(hour=hour, minute=minute)
                    if candidate >= moment:
                        return candidate
        day += timedelta(days=1)
    raise ValueError("Cron expression never matches in the next eight years")


def next_run_at(agent: dict, after: datetime | None = None,
                last_run: datetime | None = None) -> datetime | None:
    schedule = agent.get("schedule")
    if not isinstance(schedule, dict) or not schedule.get("enabled"):
        return None
    now = after or datetime.now()
    kind = schedule.get("type", "manual")
    if kind == "interval":
        minutes = max(1.0, float(schedule.get("interval_minutes", 60)))
        base = last_run or now
        candidate = base + timedelta(minutes=minutes)
        if candidate <= now:
            candidate = now + timedelta(minutes=minutes)
        return candidate
    if kind == "cron":
        return next_cron(schedule.get("cron", ""), now)
    if kind == "once":
        try:
            moment = _schedule_moment(schedule.get("once_at", ""))
        except ValueError:
            return None
        return moment if moment > now else None
    return None


def summarize(agent: dict) -> dict:
    nodes = agent.get("nodes")
    edges = agent.get("edges")
    abilities = agent.get("abilities")
    schedule = agent.get("schedule")
    return {
        "id": agent.get("id"),
        "name": agent.get("name"),
        "description": agent.get("description", ""),
        "icon": agent.get("icon", "◈"),
        "version": agent.get("version", "1.0.0"),
        "model": agent.get("model", ""),
        "nodes": len(nodes) if isinstance(nodes, (list, tuple)) else 0,
        "edges": len(edges) if isinstance(edges, (list, tuple)) else 0,
        "abilities": len(abilities) if isinstance(abilities, (list, tuple)) else 0,
        "schedule": schedule if isinstance(schedule, dict) else {},
        "updated": agent.get("updated", ""),
        "created": agent.get("created", ""),
    }
