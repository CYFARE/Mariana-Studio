#!/usr/bin/env python3
"""Expose a running Mariana Studio as a read-only Model Context Protocol server.

The Studio process owns the loopback HTTP API; this stdio server is a thin,
bounded client an external MCP host (Claude Desktop, Zed, another agent) can
launch to inspect Studio state without sharing files or listening on a port:

    python scripts/mcp_server.py --url http://127.0.0.1:8765 --token <session>

Newline-delimited JSON-RPC 2.0 is spoken on stdin/stdout; logs go to stderr.
Tools are read-only unless ``--allow-actions`` is passed, which adds one
bounded approval-decision tool.  Non-loopback Studio URLs are refused unless
``--allow-remote`` is explicit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "Mariana Studio"
SERVER_VERSION = "1.0"
TIMEOUT = 20.0
MAX_LINES = 2_000_000
MAX_TEXT = 60_000
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _clean(value, limit: int = 200) -> str:
    return str(value if value is not None else "").strip()[:limit]


def _required(args: dict, key: str) -> str:
    value = _clean(args.get(key))
    if not value:
        raise ValueError(f"Missing required argument: {key}")
    return value


class StudioClient:
    """Small bounded loopback HTTP client for the Studio API."""

    def __init__(self, base_url: str, token: str = "", timeout: float = TIMEOUT,
                 allow_remote: bool = False):
        parsed = urllib.parse.urlparse(str(base_url or ""))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Studio URL must be a full http(s) URL")
        if parsed.hostname.lower() not in LOOPBACK and not allow_remote:
            raise ValueError(
                "Refusing a non-loopback Studio URL; pass --allow-remote to allow it")
        self.base = str(base_url).rstrip("/")
        self.token = str(token or "").strip()
        self.timeout = max(1.0, min(120.0, float(timeout or TIMEOUT)))

    def request(self, method: str, path: str, payload=None) -> tuple[int, object]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json", "User-Agent": "mariana-mcp/1.0"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(MAX_LINES)
                status = int(response.status)
        except urllib.error.HTTPError as error:
            raw = error.read(MAX_LINES)
            status = int(error.code)
        except (urllib.error.URLError, OSError) as error:
            raise RuntimeError(f"Studio request failed: {error}") from None
        text = raw.decode("utf-8", errors="replace")
        try:
            return status, json.loads(text)
        except json.JSONDecodeError:
            return status, text[:MAX_TEXT]

    def call(self, method: str, path: str, payload=None):
        status, body = self.request(method, path, payload)
        if status >= 400:
            detail = body.get("error") if isinstance(body, dict) else str(body)
            raise RuntimeError(f"Studio returned HTTP {status}: {detail}")
        return body


def _query(**fields) -> str:
    cleaned = {key: value for key, value in fields.items()
               if value not in (None, "")}
    return ("?" + urllib.parse.urlencode(cleaned)) if cleaned else ""


def tool_definitions(allow_actions: bool = False) -> list[dict]:
    tools = [
        {
            "name": "studio_health",
            "description": "Studio liveness, version, uptime and active request counts.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "studio_workspaces",
            "description": "List IDE workspaces opened or managed by Studio.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "studio_sessions",
            "description": "List IDE conversations for one workspace.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                },
                "required": ["workspace_id"],
            },
        },
        {
            "name": "studio_session",
            "description": "Read one IDE conversation (messages, plan, usage).",
            "inputSchema": {
                "type": "object",
                "properties": {"session_id": {"type": "string"}},
                "required": ["session_id"],
            },
        },
        {
            "name": "studio_traffic_stats",
            "description": "Captured HTTP/browser traffic totals, hosts and queue health.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "studio_traffic_search",
            "description": "Full-text search captured requests and responses.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "host": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["query"],
            },
        },
        {
            "name": "studio_traffic_surface",
            "description": "Deduplicated route inventory from captured traffic.",
            "inputSchema": {
                "type": "object",
                "properties": {"host": {"type": "string"}},
            },
        },
        {
            "name": "studio_approvals_pending",
            "description": "List approval and agent-question requests waiting for a decision.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "studio_telemetry_summary",
            "description": "LLM usage, cache and context-composition shares per model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "minimum": 1, "maximum": 365},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
        },
    ]
    if allow_actions:
        tools.append({
            "name": "studio_approval_decide",
            "description": "Resolve one waiting Studio approval (allow, deny or allow_thread).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "request_id": {"type": "string"},
                    "decision": {"type": "string",
                                 "enum": ["allow", "deny", "allow_thread"]},
                    "answer": {"type": "string"},
                },
                "required": ["request_id", "decision"],
            },
        })
    return tools


def call_tool(client: StudioClient, name: str, arguments: dict,
              allow_actions: bool = False):
    args = arguments if isinstance(arguments, dict) else {}
    if name == "studio_health":
        return client.call("GET", "/api/health")
    if name == "studio_workspaces":
        return client.call("GET", "/api/ide/workspaces")
    if name == "studio_sessions":
        workspace_id = urllib.parse.quote(_required(args, "workspace_id"), safe="")
        limit = max(1, min(200, int(args.get("limit") or 50)))
        return client.call(
            "GET", f"/api/ide/workspaces/{workspace_id}/sessions{_query(limit=limit)}")
    if name == "studio_session":
        session_id = urllib.parse.quote(_required(args, "session_id"), safe="")
        return client.call("GET", f"/api/ide/sessions/{session_id}")
    if name == "studio_traffic_stats":
        return client.call("GET", "/api/traffic/stats")
    if name == "studio_traffic_search":
        query = _required(args, "query")
        limit = max(1, min(100, int(args.get("limit") or 25)))
        return client.call(
            "GET", "/api/traffic/search" + _query(
                q=query, host=_clean(args.get("host")), limit=limit))
    if name == "studio_traffic_surface":
        return client.call(
            "GET", "/api/traffic/surface" + _query(host=_clean(args.get("host"))))
    if name == "studio_approvals_pending":
        return client.call("GET", "/api/approvals/pending")
    if name == "studio_telemetry_summary":
        days = max(1, min(365, int(args.get("days") or 7)))
        limit = max(1, min(100, int(args.get("limit") or 20)))
        return client.call(
            "GET", "/api/llm/telemetry" + _query(days=days, limit=limit))
    if name == "studio_approval_decide":
        if not allow_actions:
            raise ValueError(
                "This MCP server is read-only; restart it with --allow-actions to decide approvals")
        request_id = urllib.parse.quote(_required(args, "request_id"), safe="")
        decision = _clean(args.get("decision"), 20)
        if decision not in {"allow", "deny", "allow_thread"}:
            raise ValueError("decision must be allow, deny or allow_thread")
        payload = {"decision": decision}
        if args.get("answer") is not None:
            payload["answer"] = str(args["answer"])[:2_000]
        return client.call("POST", f"/api/approvals/{request_id}/decide", payload)
    raise ValueError(f"Unknown tool: {name}")


def _write(message: dict, sink=None) -> None:
    target = sink or sys.stdout
    target.write(json.dumps(message, ensure_ascii=False, default=str) + "\n")
    target.flush()


def _result(identifier, result) -> dict:
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


def _error(identifier, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": identifier,
            "error": {"code": code, "message": str(message)[:500]}}


def serve(client: StudioClient, stdin=None, stdout=None, allow_actions: bool = False) -> int:
    """Serve JSON-RPC on ``stdin``/``stdout`` (defaults to the process streams)."""
    source = stdin or sys.stdin
    sink = stdout or sys.stdout
    tools = tool_definitions(allow_actions)

    def emit(message: dict) -> None:
        _write(message, sink)
    for raw in source:
        line = str(raw).strip()
        if not line:
            continue
        identifier = None
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            emit(_error(None, -32700, "Parse error"))
            continue
        if not isinstance(message, dict):
            emit(_error(None, -32600, "Invalid request"))
            continue
        identifier = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if method.startswith("notifications/") or (identifier is None and method != "ping"):
            continue
        try:
            if method == "initialize":
                response = _result(identifier, {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                })
            elif method == "ping":
                response = _result(identifier, {})
            elif method == "tools/list":
                response = _result(identifier, {"tools": tools})
            elif method == "tools/call":
                name = str(params.get("name") or "")
                arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
                if name not in {tool["name"] for tool in tools}:
                    response = _result(identifier, {
                        "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                        "isError": True,
                    })
                else:
                    try:
                        value = call_tool(client, name, arguments, allow_actions=allow_actions)
                        text = json.dumps(value, ensure_ascii=False, default=str)
                        if len(text) > MAX_TEXT:
                            text = text[:MAX_TEXT] + "\n… (truncated)"
                        response = _result(identifier, {
                            "content": [{"type": "text", "text": text}], "isError": False})
                    except Exception as failure:  # noqa: BLE001 - report in band
                        response = _result(identifier, {
                            "content": [{"type": "text", "text": str(failure)[:MAX_TEXT]}],
                            "isError": True,
                        })
            else:
                response = _error(identifier, -32601, f"Method not found: {method}")
        except Exception as failure:  # noqa: BLE001 - keep the protocol alive
            response = _error(identifier, -32603, str(failure))
        emit(response)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Mariana Studio MCP server (stdio)")
    parser.add_argument("--url", default=os.environ.get("MARIANA_STUDIO_URL",
                                                       "http://127.0.0.1:8765"))
    parser.add_argument("--token", default=os.environ.get("MARIANA_STUDIO_TOKEN", ""))
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    parser.add_argument("--allow-actions", action="store_true",
                        help="Expose the bounded approval-decision tool")
    parser.add_argument("--allow-remote", action="store_true",
                        help="Allow a non-loopback Studio URL")
    args = parser.parse_args(argv)
    try:
        client = StudioClient(args.url, args.token, timeout=args.timeout,
                              allow_remote=args.allow_remote)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    try:
        return serve(client, allow_actions=args.allow_actions)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
