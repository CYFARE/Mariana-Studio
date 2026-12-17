"""User-defined tools (command, HTTP and local script) exposed to agents.

Tools are configured by the server owner in Settings or the HTTP API, never by
the model.  Each tool has a small typed parameter schema; its command argv or
request is rendered from those parameters without a shell, secrets are protected
at rest by :class:`~mariana.studio.vault.SecretVault`, and execution still goes
through the normal permission policy and server OS opt-in.  Outputs are bounded
and redacted before returning to a model.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ..agents.envguard import redact_text, sanitize_environment
from ..agents.permissions import check_permission
from ..workspace import ensure_workspace, read_json, write_json
from .errors import BadRequestError, ConflictError, NotFoundError
from .validation import text

TOOL_ID = re.compile(r"custom-[a-z0-9][a-z0-9-]{0,47}\Z")
PARAM_KEY = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,39}\Z")
KINDS = ("command", "http", "script")
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
PARAM_TYPES = ("string", "text", "number", "boolean", "select")
MAX_TOOLS = 100
MAX_PARAMS = 20
MAX_SCRIPT_BYTES = 128_000
MAX_OUTPUT_CHARS = 30_000
MAX_HTTP_BYTES = 200_000
DEFAULT_TIMEOUT = 30.0
MAX_TIMEOUT = 120.0
_PRIVATE_META = {"169.254.169.254", "fd00:ec2::254"}


def _clean_id(value) -> str:
    identifier = str(value or "").strip().lower()
    if identifier.startswith("custom:"):
        identifier = identifier[len("custom:"):]
    if not identifier:
        identifier = f"custom-{int(time.time() * 1000) % 10_000_000:07d}"
    if not identifier.startswith("custom-"):
        identifier = "custom-" + identifier
    if not TOOL_ID.fullmatch(identifier):
        raise BadRequestError(
            "Custom tool ids use lowercase letters, digits and dashes after 'custom-'")
    return identifier


def _qualified(tool_id: str) -> str:
    identifier = str(tool_id or "")
    if identifier.startswith("custom-"):
        identifier = identifier[len("custom-"):]
    return f"custom:{identifier}"


def _render_template(template, params: dict):
    """Replace ``{{name}}`` placeholders in one argv token or URL/header value."""
    def replace(match):
        key = match.group(1).strip()
        value = params.get(key, "")
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, default=str)
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value if value is not None else "")[:2_000]

    return re.sub(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}", replace, str(template or ""))


def _coerce_params(definition: dict, arguments) -> dict:
    schema = definition.get("params") or []
    values = dict(arguments) if isinstance(arguments, dict) else {"input": arguments}
    clean = {}
    unknown = []
    known = {field["key"] for field in schema}
    for key in values:
        if key not in known and key not in {"input"}:
            unknown.append(str(key))
    for field in schema:
        key = field["key"]
        raw = values.get(key, field.get("default"))
        if raw in (None, ""):
            if field.get("required"):
                raise BadRequestError(f"Custom tool parameter {key!r} is required")
            if "default" in field:
                raw = field["default"]
            else:
                continue
        kind = field.get("type") or "string"
        if kind in {"number", "integer"}:
            try:
                number_value = float(raw)
            except (TypeError, ValueError):
                raise BadRequestError(f"Custom tool parameter {key!r} must be a number") from None
            clean[key] = int(number_value) if number_value.is_integer() else number_value
        elif kind == "boolean":
            if isinstance(raw, bool):
                clean[key] = raw
            elif str(raw).strip().lower() in {"1", "true", "yes", "on"}:
                clean[key] = True
            elif str(raw).strip().lower() in {"0", "false", "no", "off", ""}:
                clean[key] = False
            else:
                raise BadRequestError(f"Custom tool parameter {key!r} must be true or false")
        elif kind == "select":
            options = [str(item[0] if isinstance(item, (list, tuple)) else item)
                       for item in field.get("options") or []]
            value = str(raw)
            if options and value not in options:
                raise BadRequestError(
                    f"Custom tool parameter {key!r} must be one of: {', '.join(options)}")
            clean[key] = value[:2_000]
        else:
            clean[key] = str(raw)[:8_000]
    return clean


def _private_host(url: str) -> bool:
    text = str(url or "")
    if "\\" in text or any(ord(char) < 0x20 or ord(char) == 0x7f for char in text):
        return True
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return True
    host = parsed.hostname.lower().rstrip(".")
    if host in {"localhost", *_PRIVATE_META} or host.endswith(".localhost"):
        return True
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        canonical = getattr(literal, "ipv4_mapped", None) or literal
        if str(canonical) in _PRIVATE_META or not canonical.is_global:
            return True
        if not literal.is_global:
            return True
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        for item in socket.getaddrinfo(host, port):
            address = ipaddress.ip_address(item[4][0])
            canonical = getattr(address, "ipv4_mapped", None) or address
            if str(canonical) in _PRIVATE_META or not canonical.is_global:
                return True
    except (socket.gaierror, ValueError, OSError):
        # Fail closed when the name cannot be resolved.
        return True
    return False


def _host_matches(host: str, pattern: str) -> bool:
    host = str(host or "").lower().rstrip(".")
    pattern = str(pattern or "").lower().strip().rstrip(".")
    if not host or not pattern:
        return False
    if pattern.startswith("*."):
        suffix = pattern[1:]
        return host.endswith(suffix) and len(host) > len(suffix)
    return host == pattern


def _check_network_policy(url: str, sandbox: dict | None) -> str:
    if not isinstance(sandbox, dict):
        return ""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return "Invalid URL port"
    deny = [str(item).strip() for item in sandbox.get("network_deny") or [] if str(item).strip()]
    allow = [str(item).strip() for item in sandbox.get("network_allow") or [] if str(item).strip()]
    for pattern in deny:
        host_pattern, _, port_pattern = pattern.partition(":")
        if _host_matches(host, host_pattern) and (not port_pattern or str(port) == port_pattern):
            return f"Network policy blocks host {host}"
    if allow:
        for pattern in allow:
            host_pattern, _, port_pattern = pattern.partition(":")
            if _host_matches(host, host_pattern) and (not port_pattern or str(port) == port_pattern):
                return ""
        return f"Network policy allows only: {', '.join(allow[:8])}"
    return ""


_SENSITIVE_REDIRECT_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key",
})


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect target and drop credentials on origin changes."""

    def __init__(self, os_access: bool, sandbox: dict | None):
        super().__init__()
        self.os_access = bool(os_access)
        self.sandbox = sandbox

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, str(newurl or ""))
        problem = _check_network_policy(target, self.sandbox)
        if problem:
            raise urllib.error.URLError(problem)
        if not self.os_access and _private_host(target):
            raise urllib.error.URLError(
                "Private addresses are blocked; enable OS access to allow them")
        redirected = super().redirect_request(req, fp, code, msg, headers, target)
        if redirected is not None:
            old = urllib.parse.urlparse(req.full_url)
            new = urllib.parse.urlparse(target)
            old_origin = (old.scheme.lower(), (old.hostname or "").lower(),
                          old.port or (443 if old.scheme == "https" else 80))
            new_origin = (new.scheme.lower(), (new.hostname or "").lower(),
                          new.port or (443 if new.scheme == "https" else 80))
            if old_origin != new_origin:
                for key in list(redirected.headers):
                    if key.lower() in _SENSITIVE_REDIRECT_HEADERS:
                        redirected.remove_header(key)
        return redirected


class _GuardedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, connection):
        super().__init__()
        self._connection = connection

    def http_open(self, req):
        return self.do_open(self._connection, req)


class _GuardedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, connection):
        super().__init__()
        self._connection = connection

    def https_open(self, req):
        return self.do_open(self._connection, req, context=self._context)


def _guarded_connection(base, os_access: bool):
    """Re-check the connected peer so DNS rebinding cannot reach private hosts."""

    class Guarded(base):
        def connect(self):
            super().connect()
            if os_access:
                return
            try:
                address = self.sock.getpeername()[0]
            except (AttributeError, OSError):
                return
            try:
                ip = ipaddress.ip_address(address)
                canonical = getattr(ip, "ipv4_mapped", None) or ip
                blocked = (str(canonical) in _PRIVATE_META
                           or not canonical.is_global or not ip.is_global)
            except ValueError:
                blocked = True
            if blocked:
                self.close()
                raise urllib.error.URLError(
                    "Private addresses are blocked; enable OS access to allow them")

    Guarded.__name__ = f"Guarded{base.__name__}"
    return Guarded


class CustomToolStore:
    """Validated custom tool definitions, secret protection and bounded execution."""

    def __init__(self, root: Path, settings=None, vault=None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.path = self.workspace / "custom-tools.json"
        self.scripts_dir = self.workspace / "custom-tools" / "scripts"
        self._settings = settings if callable(settings) else (lambda: settings or {})
        self.vault = vault
        self._closed = False
        self._load()

    def _load(self) -> list[dict]:
        stored = read_json(self.path, {})
        if self.vault is not None and isinstance(stored, dict):
            try:
                stored = self.vault.unprotect(stored)
            except Exception:  # noqa: BLE001 - a corrupt secret must not brick tools
                pass
        items = stored.get("tools") if isinstance(stored, dict) else []
        if not isinstance(items, list):
            items = []
        tools = [dict(item) for item in items[:MAX_TOOLS]
                 if isinstance(item, dict) and TOOL_ID.fullmatch(str(item.get("id") or ""))]
        return tools

    def _save(self, tools: list[dict]) -> None:
        payload = {"version": 1, "updated": time.time(), "tools": tools[:MAX_TOOLS]}
        if self.vault is not None:
            payload = self.vault.protect(payload)
        write_json(self.path, payload, mode=0o600)

    def _tools(self) -> list[dict]:
        return self._load()

    # -- validation -------------------------------------------------------
    def _clean(self, body: dict, *, existing: dict | None = None, identifier=None) -> dict:
        if not isinstance(body, dict):
            raise BadRequestError("A custom tool must be a JSON object")
        base = dict(existing or {})
        merged = {**base, **body}
        tool_id = str(identifier or base.get("id") or body.get("id") or "").strip()
        if identifier:
            if not TOOL_ID.fullmatch(tool_id):
                raise BadRequestError("A valid custom tool id is required")
        else:
            tool_id = _clean_id(tool_id)
        kind = str(merged.get("kind") or "command").strip().lower()
        if kind not in KINDS:
            raise BadRequestError("Custom tool kind must be command, http or script")
        name = text(merged, "name", "", 120).strip()
        if not name:
            raise BadRequestError("Give the custom tool a name")
        description = text(merged, "description", "", 600).strip()
        params = []
        raw_params = merged.get("params") if isinstance(merged.get("params"), list) else []
        for field in raw_params[:MAX_PARAMS]:
            if not isinstance(field, dict):
                continue
            key = str(field.get("key") or "").strip()
            if not PARAM_KEY.fullmatch(key):
                raise BadRequestError("Custom tool parameter keys are identifiers")
            ptype = str(field.get("type") or "string").strip().lower()
            if ptype not in PARAM_TYPES:
                ptype = "string"
            item = {
                "key": key, "label": str(field.get("label") or key)[:120],
                "type": ptype, "required": bool(field.get("required")),
            }
            if "default" in field:
                item["default"] = field["default"]
            if ptype == "select" and isinstance(field.get("options"), list):
                item["options"] = field["options"][:50]
            params.append(item)
        config_raw = merged.get("config") if isinstance(merged.get("config"), dict) else {}
        if existing and isinstance(existing.get("config"), dict):
            config_raw = {**existing["config"], **config_raw}
        config = dict(config_raw)
        if kind == "command":
            command = config.get("command")
            if isinstance(command, list):
                argv = [str(item)[:2_000] for item in command[:100] if str(item)]
            elif isinstance(command, str) and command.strip():
                try:
                    argv = shlex.split(command)[:100]
                except ValueError as error:
                    raise BadRequestError(f"Custom tool command is invalid: {error}") from None
            else:
                argv = []
            if not argv:
                raise BadRequestError("A command custom tool needs config.command")
            config = {"command": argv, "timeout": self._timeout(config.get("timeout")),
                      "cwd": str(config.get("cwd") or "")[:400],
                      "env": self._string_map(config.get("env"), "env"),
                      "env_allow": self._string_list(config.get("env_allow"))}
        elif kind == "http":
            url = str(config.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                raise BadRequestError("An HTTP custom tool needs an http(s) config.url")
            method = str(config.get("method") or "GET").upper()
            if method not in METHODS:
                raise BadRequestError("Custom tool method must be GET, POST, PUT, PATCH or DELETE")
            config = {
                "url": url[:2_000], "method": method,
                "headers": self._string_map(config.get("headers"), "headers"),
                "body": str(config.get("body") or "")[:8_000],
                "timeout": self._timeout(config.get("timeout")),
            }
        else:
            code = body.get("code") if isinstance(body.get("code"), str) else (
                config.get("code") if isinstance(config.get("code"), str) else None)
            script_name = str(config.get("script") or f"{tool_id}.py").strip()
            if "/" in script_name or "\\" in script_name or script_name.startswith("."):
                raise BadRequestError("Custom script must be a file name inside the scripts folder")
            if code is not None:
                if len(code.encode("utf-8")) > MAX_SCRIPT_BYTES:
                    raise BadRequestError("Custom script code is too large")
                self.scripts_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                target = self.scripts_dir / script_name
                temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
                temporary.write_text(code, encoding="utf-8")
                os.replace(temporary, target)
            else:
                target = self.scripts_dir / script_name
                if not target.is_file():
                    raise BadRequestError(
                        "A script custom tool needs code or an existing script file")
            config = {"script": script_name, "timeout": self._timeout(config.get("timeout")),
                      "env": self._string_map(config.get("env"), "env"),
                      "cwd": str(config.get("cwd") or "")[:400]}
        now = time.time()
        return {
            "id": tool_id, "name": name, "description": description, "kind": kind,
            "enabled": merged.get("enabled", True) is not False,
            "params": params, "config": config,
            "created": float(base.get("created") or now), "updated": now,
        }

    @staticmethod
    def _timeout(value) -> float:
        try:
            return max(1.0, min(MAX_TIMEOUT, float(value or DEFAULT_TIMEOUT)))
        except (TypeError, ValueError):
            return DEFAULT_TIMEOUT

    @staticmethod
    def _string_map(value, field: str) -> dict:
        if value in (None, ""):
            return {}
        if not isinstance(value, dict):
            raise BadRequestError(f"Custom tool config.{field} must be an object")
        return {str(key)[:120]: str(item)[:4_000]
                for key, item in list(value.items())[:50] if str(key).strip()}

    @staticmethod
    def _string_list(value) -> list:
        if not isinstance(value, list):
            return []
        return [str(item)[:100] for item in value[:128] if str(item).strip()]

    # -- CRUD -------------------------------------------------------------
    @staticmethod
    def _public(item: dict) -> dict:
        config = dict(item.get("config") or {})
        headers = config.pop("headers", None)
        env = config.pop("env", None)
        result = {**item, "config": config}
        if headers is not None:
            result["has_headers"] = bool(headers)
        if env is not None:
            result["has_env"] = bool(env)
        return result

    def list(self) -> dict:
        items = [self._public(item) for item in self._tools()]
        return {"tools": items, "count": len(items)}

    def get(self, tool_id: str) -> dict:
        wanted = _clean_id(tool_id) if str(tool_id or "").strip() else ""
        if not TOOL_ID.fullmatch(wanted):
            raise NotFoundError("That custom tool was not found")
        item = next((entry for entry in self._tools() if entry.get("id") == wanted), None)
        if item is None:
            raise NotFoundError("That custom tool was not found")
        return item

    def describe(self, tool_id: str) -> dict:
        """One custom tool with secret fields reduced to presence flags."""
        return self._public(self.get(tool_id))

    def create(self, body: dict) -> dict:
        tools = self._tools()
        if len(tools) >= MAX_TOOLS:
            raise ConflictError(f"At most {MAX_TOOLS} custom tools are allowed")
        tool = self._clean(body)
        if any(item.get("id") == tool["id"] for item in tools):
            raise ConflictError(f"Custom tool {tool['id']} already exists")
        tools.append(tool)
        self._save(tools)
        return self._public(tool)

    def update(self, tool_id: str, body: dict) -> dict:
        tools = self._tools()
        wanted = _clean_id(tool_id)
        index = next((position for position, item in enumerate(tools)
                      if item.get("id") == wanted), None)
        if index is None:
            raise NotFoundError("That custom tool was not found")
        updated = self._clean(body, existing=tools[index], identifier=tools[index]["id"])
        tools[index] = updated
        self._save(tools)
        return self._public(updated)

    def delete(self, tool_id: str) -> dict:
        tools = self._tools()
        wanted = _clean_id(tool_id)
        kept = [item for item in tools if item.get("id") != wanted]
        if len(kept) == len(tools):
            raise NotFoundError("That custom tool was not found")
        self._save(kept)
        return {"deleted": True, "id": wanted}

    # -- catalog ----------------------------------------------------------
    def catalog(self) -> list[dict]:
        """Tool definitions in the Studio/AML tool shape (metadata only)."""
        items = []
        for tool in self._tools():
            if tool.get("enabled", True) is False:
                continue
            qualified = _qualified(tool["id"])
            items.append({
                "id": qualified, "type": qualified,
                "label": tool.get("name") or tool["id"],
                "description": tool.get("description") or "",
                "params": list(tool.get("params") or []),
                "config": {}, "enabled": True,
            })
        return items

    # -- execution --------------------------------------------------------
    def preview(self, tool_id: str, arguments: dict | None = None) -> dict:
        tool = self.get(tool_id)
        values = _coerce_params(tool, arguments or {})
        kind = tool["kind"]
        config = tool.get("config") or {}
        if kind == "command":
            argv = [_render_template(token, values) for token in config.get("command") or []]
            return {"kind": kind, "argv": argv, "params": values}
        if kind == "http":
            url = _render_template(config.get("url") or "", values)
            if config.get("method", "GET") in {"GET", "DELETE"} and values:
                query = urllib.parse.urlencode(
                    {key: value for key, value in values.items()
                     if not isinstance(value, (dict, list))})
                if query:
                    url += ("&" if "?" in url else "?") + query
            return {"kind": kind, "method": config.get("method", "GET"), "url": url,
                    "params": values}
        script = self.scripts_dir / str(config.get("script") or "")
        return {"kind": kind, "script": script.name, "params": values}

    def execute(self, tool_id: str, arguments: dict | None, *, permissions=None,
                confirm=None, os_access: bool = False, workspace_root: Path | None = None,
                cancelled=None, sandbox: dict | None = None) -> tuple[dict, bool]:
        tool = self.get(tool_id)
        if tool.get("enabled", True) is False:
            return {"error": f"Custom tool {tool['id']} is disabled"}, False
        try:
            values = _coerce_params(tool, arguments or {})
        except BadRequestError as failure:
            return {"error": str(failure)}, False
        qualified = _qualified(tool["id"])
        decision, reason = check_permission(qualified, values, permissions)
        if decision == "deny":
            return {"error": reason or f"{qualified} is denied by the tool permission policy",
                    "permission": "deny"}, False
        if decision == "confirm":
            approved = False
            if confirm is not None:
                try:
                    approved = bool(confirm(qualified, values, reason))
                except Exception:
                    approved = False
            if not approved:
                return {"error": reason or "The user denied this custom tool call.",
                        "permission": "confirm"}, False
        if cancelled is not None and cancelled.is_set():
            return {"error": "Custom tool cancelled"}, False
        kind = tool["kind"]
        if kind == "http":
            return self._run_http(tool, values, os_access, sandbox)
        if not os_access:
            return {"error": "Command and script custom tools require OS access on this server"}, False
        if kind == "command":
            return self._run_command(tool, values, workspace_root, cancelled, sandbox)
        return self._run_script(tool, values, workspace_root, cancelled, sandbox)

    @staticmethod
    def _env_allow(config: dict, sandbox: dict | None) -> list[str]:
        names = [str(item) for item in config.get("env_allow") or [] if str(item).strip()]
        if isinstance(sandbox, dict):
            names.extend(str(item) for item in sandbox.get("env_allow") or []
                         if str(item).strip())
        return names

    @staticmethod
    def _resource_preexec(sandbox: dict | None):
        if os.name != "posix" or not isinstance(sandbox, dict):
            return None
        memory_mb = max(0, int(sandbox.get("memory_mb") or 0))
        cpu_seconds = max(0, int(sandbox.get("cpu_seconds") or 0))
        if not memory_mb and not cpu_seconds:
            return None

        def apply_limits() -> None:
            try:
                import resource
            except ImportError:  # pragma: no cover
                return
            if cpu_seconds and hasattr(resource, "RLIMIT_CPU"):
                try:
                    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
                except (ValueError, OSError):
                    pass
            if memory_mb and hasattr(resource, "RLIMIT_AS"):
                limit = memory_mb * 1024 * 1024
                try:
                    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
                except (ValueError, OSError):
                    pass

        return apply_limits

    def _cwd(self, tool: dict, workspace_root: Path | None) -> Path:
        base = Path(workspace_root).resolve() if workspace_root else self.workspace
        configured = str((tool.get("config") or {}).get("cwd") or "").strip()
        target = (base / configured).resolve() if configured else base
        try:
            target.relative_to(self.workspace if workspace_root is None else base)
        except ValueError:
            raise BadRequestError("Custom tool cwd must stay inside its workspace") from None
        if not target.is_dir():
            raise BadRequestError("Custom tool cwd does not exist")
        return target

    def _run_command(self, tool: dict, values: dict, workspace_root: Path | None,
                     cancelled, sandbox: dict | None = None) -> tuple[dict, bool]:
        config = tool.get("config") or {}
        argv = [_render_template(token, values) for token in config.get("command") or []]
        env = sanitize_environment(os.environ, keep=self._env_allow(config, sandbox),
                                   extra=config.get("env"))
        env["MARIANA_TOOL_ARGS"] = json.dumps(values, ensure_ascii=False, default=str)
        try:
            cwd = self._cwd(tool, workspace_root)
        except BadRequestError as failure:
            return {"error": str(failure)}, False
        started = time.monotonic()
        try:
            completed = subprocess.run(
                argv, cwd=str(cwd), env=env, capture_output=True, text=True,
                errors="replace", timeout=config.get("timeout", DEFAULT_TIMEOUT),
                check=False, shell=False, preexec_fn=self._resource_preexec(sandbox))
        except subprocess.TimeoutExpired:
            return {"error": "Custom tool timed out", "ok": False}, False
        except OSError as failure:
            return {"error": f"Custom tool could not start: {failure}"}, False
        ok = completed.returncode == 0
        return {
            "ok": ok, "returncode": completed.returncode,
            "stdout": redact_text(completed.stdout or "", limit=MAX_OUTPUT_CHARS),
            "stderr": redact_text(completed.stderr or "", limit=10_000),
            "elapsed": round(time.monotonic() - started, 3),
        }, ok

    def _run_script(self, tool: dict, values: dict, workspace_root: Path | None,
                    cancelled, sandbox: dict | None = None) -> tuple[dict, bool]:
        config = tool.get("config") or {}
        script = (self.scripts_dir / str(config.get("script") or "")).resolve()
        try:
            script.relative_to(self.scripts_dir.resolve())
        except ValueError:
            return {"error": "Custom script path escapes the scripts folder"}, False
        if not script.is_file():
            return {"error": "The custom tool script file is missing"}, False
        env = sanitize_environment(os.environ, keep=self._env_allow(config, sandbox),
                                   extra=config.get("env"))
        env["MARIANA_TOOL_ARGS"] = json.dumps(values, ensure_ascii=False, default=str)
        try:
            cwd = self._cwd(tool, workspace_root)
        except BadRequestError as failure:
            return {"error": str(failure)}, False
        started = time.monotonic()
        try:
            completed = subprocess.run(
                [sys.executable, str(script)], cwd=str(cwd), env=env,
                capture_output=True, text=True, errors="replace",
                timeout=config.get("timeout", DEFAULT_TIMEOUT), check=False, shell=False,
                preexec_fn=self._resource_preexec(sandbox))
        except subprocess.TimeoutExpired:
            return {"error": "Custom tool timed out", "ok": False}, False
        except OSError as failure:
            return {"error": f"Custom script could not start: {failure}"}, False
        ok = completed.returncode == 0
        return {
            "ok": ok, "returncode": completed.returncode,
            "stdout": redact_text(completed.stdout or "", limit=MAX_OUTPUT_CHARS),
            "stderr": redact_text(completed.stderr or "", limit=10_000),
            "elapsed": round(time.monotonic() - started, 3),
        }, ok

    def _run_http(self, tool: dict, values: dict, os_access: bool,
                  sandbox: dict | None = None) -> tuple[dict, bool]:
        config = tool.get("config") or {}
        method = str(config.get("method") or "GET").upper()
        url = _render_template(config.get("url") or "", values)
        if not os_access and _private_host(url):
            return {"error": "Private addresses are blocked; enable OS access to allow them"}, False
        network_problem = _check_network_policy(url, sandbox)
        if network_problem:
            return {"error": network_problem}, False
        headers = {str(key): _render_template(value, values)
                   for key, value in (config.get("headers") or {}).items()}
        headers.setdefault("User-Agent", "Mariana-Studio/1.0")
        data = None
        if method in {"GET", "DELETE"}:
            if values:
                query = urllib.parse.urlencode(
                    {key: value for key, value in values.items()
                     if not isinstance(value, (dict, list))})
                if query:
                    url += ("&" if "?" in url else "?") + query
        else:
            body = _render_template(config.get("body") or "", values) if config.get("body") else ""
            payload = body if body else values
            if isinstance(payload, str) and payload.strip().startswith(("{", "[")):
                data = payload.encode("utf-8")
            else:
                data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                headers.setdefault("Content-Type", "application/json")
        started = time.monotonic()
        try:
            request = urllib.request.Request(url, data=data, headers=headers, method=method)
            opener = urllib.request.build_opener(
                _SafeRedirectHandler(os_access, sandbox),
                _GuardedHTTPHandler(_guarded_connection(http.client.HTTPConnection, os_access)),
                _GuardedHTTPSHandler(_guarded_connection(http.client.HTTPSConnection, os_access)))
            with opener.open(request, timeout=config.get("timeout", DEFAULT_TIMEOUT)) as response:
                raw = response.read(MAX_HTTP_BYTES + 1)
                status = int(response.status or 200)
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as error:
            raw = error.read(MAX_HTTP_BYTES)
            status = int(error.code or 0)
            content_type = error.headers.get("Content-Type", "") if error.headers else ""
        except (urllib.error.URLError, OSError, ValueError) as failure:
            return {"error": f"Custom HTTP tool failed: {failure}"}, False
        text_value = redact_text(raw[:MAX_HTTP_BYTES].decode("utf-8", errors="replace"),
                                 limit=MAX_OUTPUT_CHARS)
        result = {
            "ok": 200 <= status < 400, "status": status, "url": url, "method": method,
            "content_type": content_type, "body": text_value,
            "truncated": len(raw) > MAX_HTTP_BYTES,
            "elapsed": round(time.monotonic() - started, 3),
        }
        if "json" in content_type.lower():
            try:
                result["json"] = json.loads(text_value)
            except json.JSONDecodeError:
                pass
        return result, result["ok"]


__all__ = ["CustomToolStore"]
