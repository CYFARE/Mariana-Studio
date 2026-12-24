"""Repository architecture inventory and conformance checks.

This module is deliberately dependency-free: it inspects source files with the
standard library only, so agents and tests can orient in the repository without
importing Studio services or agent runtimes.

The contract it enforces is the one in ``AGENTS.md`` and
``docs/architecture.md``:

* core model modules do not depend on Studio or agents;
* agents do not depend on Studio;
* Studio services do not depend on HTTP transport types;
* every API module is registered exactly once and every route handler carries
  a docstring and the ``(app, request)`` signature;
* every frontend view is loaded, rendered, routed and registered under the same
  name, and every local JS/CSS asset is part of the assembled page;
* every service class is registered with ``Studio`` for lifecycle management;
* every AML ability has exactly one ``_AbilityRunner`` executor, and every IDE
  mode only exposes known tools.

Run ``python scripts/architecture.py`` (or ``--json``) for a live inventory.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIRS = frozenset({
    "trained-model", "models", "datasets", "exports", "backups", "agent-workspace",
})
SERVICE_SUFFIXES = ("Service", "Manager", "Store", "Registry", "Monitor")
SERVICE_DYNAMIC_IDE_TOOLS = frozenset({"agent.swarm"})
ROUTE_METHODS = frozenset({"get", "post", "put", "patch", "delete"})
_API_ROUTE = re.compile(r"/[a-z0-9/{}/_-]+")
_REGISTER = re.compile(r"Studio\.views\.register\(\s*[\"']([a-z0-9-]+)[\"']")
_SCRIPT = re.compile(r"<script\b[^>]*\bsrc=[\"']([^\"']+)[\"']", re.IGNORECASE)
_STYLE = re.compile(
    r"<link\b[^>]*\brel=[\"']stylesheet[\"'][^>]*\bhref=[\"']([^\"']+)[\"']", re.IGNORECASE)
_INCLUDE = re.compile(r"<!--\s*include\s+([a-z0-9/_-]+\.html)\s*-->")
_NAV = re.compile(r"data-view=[\"']([a-z0-9-]+)[\"']")
_OFF_ORIGIN = re.compile(r"(?:src|href)=[\"'](?:https?:)?//", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    """One architecture contract violation or actionable warning."""

    code: str
    message: str
    path: str = ""
    line: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _assignment(tree: ast.Module, name: str) -> ast.expr | None:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == name:
            return node.value
    return None


def _import_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        return [node.module or ""]
    return []


def _depends_on(name: str, package: str) -> bool:
    parts = [part for part in name.split(".") if part]
    return package in parts


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _string_list(node: ast.expr | None) -> list[str]:
    if node is None:
        return []
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError):
        return []
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item) for item in value if isinstance(item, str)]


def check_core_boundaries(root: Path) -> list[Finding]:
    """Core modules may only import Studio/agents lazily inside CLI handlers."""
    findings: list[Finding] = []
    for path in sorted((root / "mariana").glob("*.py")):
        tree = _parse(path)
        for node in tree.body:
            for name in _import_names(node):
                if _depends_on(name, "studio") or _depends_on(name, "agents"):
                    findings.append(Finding(
                        "core_boundary",
                        f"core module imports {name!r} at module level; keep the core "
                        "torch-free and independent of Studio/agents, or move the import "
                        "inside the CLI command that needs it",
                        _relative(path, root), getattr(node, "lineno", 0)))
    return findings


def check_agent_boundaries(root: Path) -> list[Finding]:
    """Agent runtime modules never import Studio."""
    findings: list[Finding] = []
    for path in sorted((root / "mariana" / "agents").glob("*.py")):
        tree = _parse(path)
        for node in ast.walk(tree):
            for name in _import_names(node):
                if _depends_on(name, "studio"):
                    findings.append(Finding(
                        "agent_boundary",
                        f"agent module imports Studio module {name!r}; agents speak "
                        "abilities and services, never HTTP or Studio types",
                        _relative(path, root), getattr(node, "lineno", 0)))
    return findings


def check_studio_boundaries(root: Path) -> list[Finding]:
    """Studio services do not import transport request/response types."""
    findings: list[Finding] = []
    studio = root / "mariana" / "studio"
    for path in sorted(studio.glob("*.py")):
        if path.name in {"__init__.py", "http.py", "server.py", "assets.py", "app.py"}:
            continue
        tree = _parse(path)
        for node in ast.walk(tree):
            names = _import_names(node)
            for name in names:
                if name in {"http"} or name.endswith("studio.http") or ".http" in name:
                    findings.append(Finding(
                        "studio_boundary",
                        "a service imports HTTP transport types; handlers own the wire "
                        "format and services take plain Python values",
                        _relative(path, root), getattr(node, "lineno", 0)))
    return findings


def check_api_contract(root: Path) -> list[Finding]:
    """Every API module is registered once and its handlers follow the contract."""
    findings: list[Finding] = []
    api = root / "mariana" / "studio" / "api"
    init = api / "__init__.py"
    if not init.is_file():
        return [Finding("api_missing", "no API package found", _relative(init, root))]
    tree = _parse(init)
    order = _string_list(_assignment(tree, "API_MODULE_ORDER"))
    if not order:
        findings.append(Finding(
            "api_registry",
            "api/__init__.py must declare API_MODULE_ORDER as a tuple of module names",
            _relative(init, root)))
    seen_order: set[str] = set()
    for name in order:
        if name in seen_order:
            findings.append(Finding(
                "api_registry", f"API module {name!r} is listed more than once",
                _relative(init, root)))
        seen_order.add(name)
        if not (api / f"{name}.py").is_file():
            findings.append(Finding(
                "api_registry", f"API_MODULE_ORDER names missing module {name!r}",
                _relative(init, root)))
    modules = sorted(path.stem for path in api.glob("*.py") if path.name != "__init__.py")
    for name in modules:
        if name not in seen_order:
            findings.append(Finding(
                "api_registry",
                f"api/{name}.py is not listed in API_MODULE_ORDER, so its routes are "
                "never registered",
                _relative(api / f"{name}.py", root)))
    routes: dict[tuple[str, str], str] = {}
    for name in modules:
        path = api / f"{name}.py"
        module_tree = _parse(path)
        if not ast.get_docstring(module_tree):
            findings.append(Finding(
                "api_docstring", "API module needs a module docstring stating its resource",
                _relative(path, root)))
        if _assignment(module_tree, "router") is None:
            findings.append(Finding(
                "api_router", "API module must define router = Router()",
                _relative(path, root)))
        for node in module_tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call) or not isinstance(
                        decorator.func, ast.Attribute):
                    continue
                if not isinstance(decorator.func.value, ast.Name) \
                        or decorator.func.value.id != "router" \
                        or decorator.func.attr not in ROUTE_METHODS:
                    continue
                method = decorator.func.attr.upper()
                pattern = decorator.args[0].value if decorator.args \
                    and isinstance(decorator.args[0], ast.Constant) else ""
                if not isinstance(pattern, str) or not pattern:
                    findings.append(Finding(
                        "api_route", "route decorator needs a literal path pattern",
                        _relative(path, root), node.lineno))
                    continue
                if not (pattern.startswith("/api/") or pattern.startswith("/v1/")) \
                        or not _API_ROUTE.fullmatch(pattern):
                    findings.append(Finding(
                        "api_route",
                        f"route {pattern!r} must start with /api/ or /v1/ and use only "
                        "lower-case letters, digits, _ - / and {parameters}",
                        _relative(path, root), node.lineno))
                key = (method, pattern)
                if key in routes:
                    findings.append(Finding(
                        "api_route",
                        f"duplicate route {method} {pattern} (also in {routes[key]})",
                        _relative(path, root), node.lineno))
                else:
                    routes[key] = f"{name}.py"
                args = [arg.arg for arg in node.args.args]
                if args[:2] != ["app", "request"]:
                    findings.append(Finding(
                        "api_handler",
                        f"handler {node.name} must take (app, request) first",
                        _relative(path, root), node.lineno))
                if not ast.get_docstring(node):
                    findings.append(Finding(
                        "api_handler",
                        f"handler {node.name} needs a one-line docstring (route summary)",
                        _relative(path, root), node.lineno))
    return findings


def check_frontend_contract(root: Path) -> list[Finding]:
    """One assembled page: every view and asset is wired under one name."""
    findings: list[Finding] = []
    web = root / "mariana" / "studio" / "web"
    index = web / "index.html"
    if not index.is_file():
        return [Finding("frontend_missing", "no web/index.html found", _relative(index, root))]
    text = index.read_text(encoding="utf-8")
    scripts = _SCRIPT.findall(text)
    styles = _STYLE.findall(text)
    includes = _INCLUDE.findall(text)
    nav = _NAV.findall(text)

    expected_scripts = sorted(
        f"/js/{path.name}" for path in (web / "js").glob("*.js")
    ) + sorted(f"/js/views/{path.name}" for path in (web / "js" / "views").glob("*.js"))
    expected_styles = sorted(f"/css/{path.name}" for path in (web / "css").glob("*.css"))
    expected_views = sorted(f"views/{path.name}" for path in (web / "views").glob("*.html"))

    def duplicates(values: list[str]) -> set[str]:
        seen: set[str] = set()
        repeated: set[str] = set()
        for value in values:
            if value in seen:
                repeated.add(value)
            seen.add(value)
        return repeated

    for label, actual, expected, code in (
        ("script", scripts, expected_scripts, "frontend_script"),
        ("stylesheet", styles, expected_styles, "frontend_style"),
        ("view include", includes, expected_views, "frontend_include"),
    ):
        for value in sorted(duplicates(actual)):
            findings.append(Finding(code, f"{label} {value!r} is included more than once",
                                    _relative(index, root)))
        for value in sorted(set(expected) - set(actual)):
            findings.append(Finding(
                code, f"{label} {value!r} exists but is not included in index.html",
                _relative(index, root)))
        for value in sorted(set(actual) - set(expected)):
            findings.append(Finding(
                code, f"{label} {value!r} points at a missing file",
                _relative(index, root)))
    if _OFF_ORIGIN.search(text):
        findings.append(Finding(
            "frontend_off_origin",
            "index.html loads a remote script or stylesheet; keep the frontend offline",
            _relative(index, root)))

    views: dict[str, Path] = {}
    for script in (web / "js" / "views").glob("*.js"):
        name = script.stem
        views[name] = script
        source = script.read_text(encoding="utf-8")
        names = _REGISTER.findall(source)
        if len(names) != 1:
            findings.append(Finding(
                "view_registration",
                f"view module must call Studio.views.register exactly once (found "
                f"{len(names)})",
                _relative(script, root)))
        elif names[0] != name:
            findings.append(Finding(
                "view_registration",
                f"view registers as {names[0]!r} but its file is {name}.js",
                _relative(script, root)))
        view_html = web / "views" / f"{name}.html"
        if not view_html.is_file():
            findings.append(Finding(
                "view_section",
                f"view {name!r} has no matching views/{name}.html",
                _relative(script, root)))
            continue
        markup = view_html.read_text(encoding="utf-8")
        if f'id="{name}-view"' not in markup and f"id='{name}-view'" not in markup:
            findings.append(Finding(
                "view_section",
                f"views/{name}.html must contain section id=\"{name}-view\"",
                _relative(view_html, root)))
    view_names = set(views)
    for target in sorted(set(nav)):
        if target not in view_names:
            findings.append(Finding(
                "view_nav", f"navigation links to unknown view {target!r}",
                _relative(index, root)))
    for target in sorted(duplicates(nav)):
        findings.append(Finding(
            "view_nav", f"navigation links to view {target!r} more than once",
            _relative(index, root)))
    return findings


def check_service_contract(root: Path) -> list[Finding]:
    """Studio services are documented and registered for automatic shutdown."""
    findings: list[Finding] = []
    studio = root / "mariana" / "studio"
    app_path = studio / "app.py"
    if not app_path.is_file():
        return [Finding("service_missing", "no Studio app container found",
                        _relative(app_path, root))]
    service_classes: dict[str, tuple[Path, bool]] = {}
    for path in sorted(studio.glob("*.py")):
        if path.name in {"__init__.py", "app.py"}:
            continue
        tree = _parse(path)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) \
                    or not node.name.endswith(SERVICE_SUFFIXES):
                continue
            methods = {item.name for item in node.body
                       if isinstance(item, ast.FunctionDef)}
            service_classes[node.name] = (path, "close" in methods)
            if not ast.get_docstring(node):
                findings.append(Finding(
                    "service_docstring", f"service class {node.name} needs a docstring",
                    _relative(path, root), node.lineno))
    app_tree = _parse(app_path)
    studio_class = next((node for node in app_tree.body
                         if isinstance(node, ast.ClassDef) and node.name == "Studio"), None)
    if studio_class is None:
        return findings + [Finding("service_container", "app.py must define class Studio",
                                   _relative(app_path, root))]
    methods = {item.name: item for item in studio_class.body
               if isinstance(item, ast.FunctionDef)}
    init = methods.get("__init__")
    close = methods.get("close")
    registered: set[str] = set()
    if init is not None:
        for node in ast.walk(init):
            if isinstance(node, ast.Call) and _call_name(node.func) == "_service" \
                    and len(node.args) >= 2:
                name = _call_name(node.args[1])
                if name:
                    registered.add(name)
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Attribute) \
                            and isinstance(target.value, ast.Name) \
                            and target.value.id == "self" and isinstance(node.value, ast.Call):
                        name = _call_name(node.value)
                        if name in service_classes:
                            findings.append(Finding(
                                "service_registration",
                                f"service {name} is assigned directly; register it with "
                                "self._service(name, service) so shutdown closes it",
                                _relative(app_path, root), node.lineno))
        if not any(isinstance(node, ast.Call) and _call_name(node.func) == "_service"
                   for node in ast.walk(init)):
            findings.append(Finding(
                "service_registration",
                "Studio must register services through self._service(...)",
                _relative(app_path, root)))
    if "_service" not in methods:
        findings.append(Finding(
            "service_registration", "Studio needs a _service(name, service) helper",
            _relative(app_path, root)))
    if close is None:
        findings.append(Finding("service_close", "Studio needs close()",
                                _relative(app_path, root)))
    elif not any(isinstance(node, ast.Attribute) and node.attr == "_services"
                 for node in ast.walk(close)):
        findings.append(Finding(
            "service_close",
            "Studio.close must close every registered service for the life of the process",
            _relative(app_path, root)))
    for name, (path, _closable) in sorted(service_classes.items()):
        if name not in registered:
            findings.append(Finding(
                "service_registration",
                f"service {name} in {path.name} is not registered with Studio; add it "
                "through self._service(name, service) in Studio.__init__",
                _relative(path, root)))
    return findings


def check_ability_contract(root: Path) -> list[Finding]:
    """Every AML ability has one executor and every IDE mode uses known tools."""
    findings: list[Finding] = []
    aml_path = root / "mariana" / "agents" / "aml.py"
    tools_path = root / "mariana" / "agents" / "tools.py"
    ide_path = root / "mariana" / "studio" / "ide.py"
    if not aml_path.is_file() or not tools_path.is_file():
        return [Finding("ability_missing",
                        "mariana/agents/aml.py and tools.py are required",
                        _relative(aml_path, root))]
    aml_tree = _parse(aml_path)
    ability_node = _assignment(aml_tree, "ABILITY_TYPES")
    if not isinstance(ability_node, ast.Dict):
        return [Finding("ability_registry", "ABILITY_TYPES must be a dict literal",
                        _relative(aml_path, root))]
    abilities: list[str] = []
    for key, value in zip(ability_node.keys, ability_node.values):
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            findings.append(Finding("ability_registry", "ABILITY_TYPES keys must be strings",
                                    _relative(aml_path, root)))
            continue
        name = key.value
        abilities.append(name)
        if not isinstance(value, ast.Dict):
            continue
        keys = {item.value for item in value.keys
                if isinstance(item, ast.Constant) and isinstance(item.value, str)}
        for required in ("label", "description", "params"):
            if required not in keys:
                findings.append(Finding(
                    "ability_metadata",
                    f"ability {name!r} is missing metadata key {required!r}",
                    _relative(aml_path, root)))
    tools_tree = _parse(tools_path)
    runner = next((node for node in tools_tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "_AbilityRunner"), None)
    if runner is None:
        return findings + [Finding("ability_executor",
                                   "tools.py must define class _AbilityRunner",
                                   _relative(tools_path, root))]
    public = {node.name for node in runner.body
              if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")}
    expected = {name.replace(".", "_") for name in abilities}
    for name in sorted(expected - public):
        findings.append(Finding(
            "ability_executor", f"ability {name.replace('_', '.')} has no _AbilityRunner "
            "executor method", _relative(tools_path, root)))
    for name in sorted(public - expected):
        findings.append(Finding(
            "ability_executor", f"_AbilityRunner.{name} does not match an ABILITY_TYPES id",
            _relative(tools_path, root)))
    if ide_path.is_file():
        ide_tree = _parse(ide_path)
        info_node = _assignment(ide_tree, "_IDE_TOOL_INFO")
        info_keys: set[str] = set()
        if isinstance(info_node, ast.Dict):
            for key, value in zip(info_node.keys, info_node.values):
                if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                    continue
                info_keys.add(key.value)
                if isinstance(value, ast.Dict):
                    keys = {item.value for item in value.keys
                            if isinstance(item, ast.Constant) and isinstance(item.value, str)}
                    for required in ("label", "description"):
                        if required not in keys:
                            findings.append(Finding(
                                "ide_tool_metadata",
                                f"IDE tool {key.value!r} is missing {required!r}",
                                _relative(ide_path, root)))
        known = set(abilities) | info_keys | SERVICE_DYNAMIC_IDE_TOOLS
        mode_node = _assignment(ide_tree, "MODE_INFO")
        if isinstance(mode_node, ast.Dict):
            for mode_key, mode_value in zip(mode_node.keys, mode_node.values):
                if not isinstance(mode_key, ast.Constant) \
                        or not isinstance(mode_value, ast.Dict):
                    continue
                for field, field_value in zip(mode_value.keys, mode_value.values):
                    if not isinstance(field, ast.Constant) or field.value != "tools":
                        continue
                    if not isinstance(field_value, (ast.Tuple, ast.List)):
                        continue
                    for item in field_value.elts:
                        if isinstance(item, ast.Constant) and isinstance(item.value, str) \
                                and item.value not in known:
                            findings.append(Finding(
                                "ide_tool_mode",
                                f"IDE mode {mode_key.value!r} exposes unknown tool "
                                f"{item.value!r}; add its metadata or remove the id",
                                _relative(ide_path, root)))
    return findings


def audit(root: Path | None = None) -> list[Finding]:
    """Run every architecture contract check and return deterministic findings."""
    base = Path(root or ROOT).resolve()
    findings: list[Finding] = []
    findings.extend(check_core_boundaries(base))
    findings.extend(check_agent_boundaries(base))
    findings.extend(check_studio_boundaries(base))
    findings.extend(check_api_contract(base))
    findings.extend(check_frontend_contract(base))
    findings.extend(check_service_contract(base))
    findings.extend(check_ability_contract(base))
    return sorted(findings, key=lambda item: (item.path, item.line, item.code, item.message))


def inventory(root: Path | None = None) -> dict:
    """A compact orientation map for agents and tooling."""
    base = Path(root or ROOT).resolve()
    studio = base / "mariana" / "studio"
    api = studio / "api"
    web = studio / "web"
    api_modules = []
    for path in sorted(api.glob("*.py")):
        if path.name == "__init__.py":
            continue
        tree = _parse(path)
        routes = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                routes += sum(
                    1 for decorator in node.decorator_list
                    if isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and isinstance(decorator.func.value, ast.Name)
                    and decorator.func.value.id == "router"
                    and decorator.func.attr in ROUTE_METHODS)
        api_modules.append({"name": path.stem, "routes": routes})
    services = []
    for path in sorted(studio.glob("*.py")):
        if path.name in {"__init__.py", "app.py"}:
            continue
        tree = _parse(path)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith(SERVICE_SUFFIXES):
                services.append({
                    "name": node.name,
                    "module": path.stem,
                    "docstring": bool(ast.get_docstring(node)),
                })
    views = []
    for path in sorted((web / "js" / "views").glob("*.js")):
        views.append({
            "name": path.stem,
            "script": f"/js/views/{path.name}",
            "html": f"views/{path.stem}.html",
        })
    js_modules = sorted(f"/js/{path.name}" for path in (web / "js").glob("*.js"))
    css_modules = sorted(f"/css/{path.name}" for path in (web / "css").glob("*.css"))
    abilities: list[str] = []
    aml = base / "mariana" / "agents" / "aml.py"
    if aml.is_file():
        node = _assignment(_parse(aml), "ABILITY_TYPES")
        if isinstance(node, ast.Dict):
            abilities = [key.value for key in node.keys
                         if isinstance(key, ast.Constant) and isinstance(key.value, str)]
    docs = sorted(path.name for path in (base / "docs").glob("*.md"))
    tests = sorted(path.name for path in (base / "tests").glob("test_*.py"))
    return {
        "root": str(base),
        "layers": ["mariana/*.py", "mariana/studio/", "mariana/studio/api/",
                   "mariana/studio/web/", "mariana/agents/", "scripts/", "tests/", "docs/"],
        "api_modules": api_modules,
        "services": services,
        "views": views,
        "js_modules": js_modules,
        "css_modules": css_modules,
        "abilities": abilities,
        "docs": docs,
        "test_files": tests,
        "counts": {
            "api_modules": len(api_modules),
            "routes": sum(item["routes"] for item in api_modules),
            "services": len(services),
            "views": len(views),
            "js_modules": len(js_modules),
            "css_modules": len(css_modules),
            "abilities": len(abilities),
            "test_files": len(tests),
            "docs": len(docs),
        },
    }


def report(root: Path | None = None, *, routes: list[dict] | None = None) -> str:
    """Human-readable orientation report with the audit result."""
    base = Path(root or ROOT).resolve()
    data = inventory(base)
    findings = audit(base)
    counts = data["counts"]
    lines = [
        "Mariana Studio architecture",
        f"Root: {data['root']}",
        "",
        "Inventory:",
        f"  API modules: {counts['api_modules']} ({counts['routes']} routes)",
        f"  Studio services: {counts['services']}",
        f"  Frontend views: {counts['views']} ({counts['js_modules']} JS, "
        f"{counts['css_modules']} CSS modules)",
        f"  Agent abilities: {counts['abilities']}",
        f"  Tests: {counts['test_files']} files · Docs: {counts['docs']} pages",
        "",
        "API modules:",
        "  " + ", ".join(f"{item['name']}({item['routes']})"
                         for item in data["api_modules"]),
        "Views:",
        "  " + ", ".join(f"{item['name']}" for item in data["views"]),
        "Services:",
        "  " + ", ".join(f"{item['name']}[{item['module']}]"
                         for item in data["services"]),
    ]
    if routes is not None:
        lines.extend(["", f"Registered routes: {len(routes)}"])
    lines.append("")
    if findings:
        lines.append(f"Architecture audit: FAILED ({len(findings)} finding(s))")
        for finding in findings:
            location = f"{finding.path}:{finding.line}" if finding.line \
                else finding.path or "repository"
            lines.append(f"  [{finding.code}] {location}: {finding.message}")
    else:
        lines.append("Architecture audit: OK (no findings)")
    return "\n".join(lines)


__all__ = [
    "Finding", "ROOT", "audit", "check_ability_contract", "check_agent_boundaries",
    "check_api_contract", "check_core_boundaries", "check_frontend_contract",
    "check_service_contract", "check_studio_boundaries", "inventory", "report",
]
