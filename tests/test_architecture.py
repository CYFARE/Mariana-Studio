"""Executable architecture contracts and the repository orientation inventory."""

from __future__ import annotations

from mariana import architecture


def test_the_repository_passes_the_architecture_audit():
    findings = architecture.audit()
    assert findings == [], "\n".join(
        f"{item.path}:{item.line} [{item.code}] {item.message}" for item in findings)


def test_inventory_maps_every_layer_and_reports_orientation():
    data = architecture.inventory()
    counts = data["counts"]
    assert counts["api_modules"] >= 30
    assert counts["routes"] >= 300
    assert counts["services"] >= 20
    assert counts["views"] == 9
    assert counts["abilities"] >= 49
    names = {item["name"] for item in data["api_modules"]}
    assert {"browser", "ide", "jobs", "system", "workbench"} <= names
    assert {item["name"] for item in data["views"]} == {
        "agents", "deploy", "finetune", "home", "ide", "models", "settings",
        "skills", "train"}
    assert {"browser.act", "browser.dom", "browser.context", "file.read"} \
        <= set(data["abilities"])
    report = architecture.report()
    for heading in ("Mariana Studio architecture", "Inventory:", "API modules:",
                    "Views:", "Services:", "Architecture audit: OK"):
        assert heading in report


def test_api_contract_detects_unregistered_modules_and_bad_handlers(tmp_path):
    api = tmp_path / "mariana" / "studio" / "api"
    api.mkdir(parents=True)
    (api / "__init__.py").write_text(
        '"""API package."""\n\nAPI_MODULE_ORDER = ("good", "ghost")\n', encoding="utf-8")
    (api / "good.py").write_text(
        '"""Good routes."""\n\n'
        'router = Router()\n\n'
        '@router.get("/api/good")\n'
        'def read_good(app, request):\n'
        '    """Read good."""\n'
        '    return {}\n\n'
        '@router.post("/api/good")\n'
        'def bad(app):\n'
        '    return {}\n',
        encoding="utf-8")
    (api / "extra.py").write_text(
        '"""Extra routes."""\n\nrouter = Router()\n', encoding="utf-8")
    findings = architecture.check_api_contract(tmp_path)
    codes = [item.code for item in findings]
    assert codes.count("api_registry") >= 2  # ghost missing file + extra unregistered
    assert "api_handler" in codes
    assert any("bad" in item.message for item in findings
               if item.code == "api_handler")


def test_frontend_contract_requires_one_name_for_view_html_js_and_index(tmp_path):
    web = tmp_path / "mariana" / "studio" / "web"
    (web / "js" / "views").mkdir(parents=True)
    (web / "views").mkdir(parents=True)
    (web / "css").mkdir(parents=True)
    (web / "index.html").write_text(
        '<!doctype html><html><body>'
        '<nav><a class="nav-item" data-view="home" href="#/home">Home</a></nav>'
        '<!-- include views/home.html -->'
        '<link rel="stylesheet" href="/css/base.css">'
        '<script src="/js/api.js"></script>'
        '<script src="/js/views/home.js"></script>'
        '</body></html>',
        encoding="utf-8")
    (web / "js" / "api.js").write_text("", encoding="utf-8")
    (web / "js" / "views" / "home.js").write_text(
        'Studio.views.register("home", { title: "Home" });', encoding="utf-8")
    (web / "views" / "home.html").write_text(
        '<section id="home-view"></section>', encoding="utf-8")
    (web / "css" / "base.css").write_text("", encoding="utf-8")
    assert architecture.check_frontend_contract(tmp_path) == []

    (web / "views" / "extra.html").write_text(
        '<section id="extra-view"></section>', encoding="utf-8")
    (web / "js" / "views" / "extra.js").write_text(
        'Studio.views.register("wrong", { title: "Extra" });', encoding="utf-8")
    codes = {item.code for item in architecture.check_frontend_contract(tmp_path)}
    assert {"frontend_include", "frontend_script", "view_registration"} <= codes


def test_service_contract_requires_registration_through_the_container(tmp_path):
    studio = tmp_path / "mariana" / "studio"
    studio.mkdir(parents=True)
    (studio / "widgets.py").write_text(
        '"""Widget services."""\n\n'
        'class WidgetService:\n'
        '    """A registered widget service."""\n\n'
        'class OrphanService:\n'
        '    """A service that was never wired into Studio."""\n',
        encoding="utf-8")
    (studio / "app.py").write_text(
        '"""Studio container."""\n\n'
        'class Studio:\n'
        '    """Container."""\n\n'
        '    def __init__(self):\n'
        '        self._services = []\n'
        '        self._service("widgets", WidgetService())\n\n'
        '    def _service(self, name, service):\n'
        '        self._services.append((name, service))\n'
        '        return service\n\n'
        '    def close(self):\n'
        '        for _name, service in reversed(self._services):\n'
        '            if hasattr(service, "close"):\n'
        '                service.close()\n',
        encoding="utf-8")
    findings = architecture.check_service_contract(tmp_path)
    assert [item.code for item in findings] == ["service_registration"]
    assert "OrphanService" in findings[0].message


def test_ability_contract_matches_metadata_to_executors(tmp_path):
    agents = tmp_path / "mariana" / "agents"
    agents.mkdir(parents=True)
    (agents / "aml.py").write_text(
        '"""AML metadata."""\n\n'
        'ABILITY_TYPES = {\n'
        '    "demo.run": {"label": "Demo", "description": "Run demo", "params": []},\n'
        '    "demo.missing": {"label": "Missing", "description": "No runner", "params": []},\n'
        '}\n',
        encoding="utf-8")
    (agents / "tools.py").write_text(
        '"""Tool executors."""\n\n'
        'class _AbilityRunner:\n'
        '    def demo_run(self, params, context):\n'
        '        return {}\n\n'
        '    def orphan(self, params, context):\n'
        '        return {}\n',
        encoding="utf-8")
    findings = architecture.check_ability_contract(tmp_path)
    messages = [item.message for item in findings]
    assert any("demo.missing" in message and "no _AbilityRunner" in message
               for message in messages)
    assert any("orphan" in message and "does not match" in message for message in messages)
