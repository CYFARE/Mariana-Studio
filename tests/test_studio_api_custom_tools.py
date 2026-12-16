"""HTTP routes for custom tools: CRUD, catalog and preview/test."""

from __future__ import annotations

from tests.helpers import request, request_error, studio


def test_custom_tool_routes_crud_catalog_and_preview(tmp_path):
    with studio(tmp_path) as (server, base):
        created = request(base + "/api/custom-tools", {
            "id": "greet", "name": "Greet", "description": "Say hi",
            "kind": "command",
            "params": [{"key": "name", "type": "string", "required": True}],
            "config": {"command": ["printf", "{{name}}"],
                       "env": {"TOKEN": "secret-value"}},
        })
        tool = created["tool"]
        assert tool["id"] == "custom-greet" and tool["has_env"] is True
        assert "secret-value" not in str(tool)

        listed = request(base + "/api/custom-tools")
        assert listed["count"] == 1
        fetched = request(base + "/api/custom-tools/custom-greet")
        assert fetched["tool"]["name"] == "Greet"

        catalog = request(base + "/api/custom-tools/catalog")
        assert catalog["tools"][0]["id"] == "custom:greet"
        assert catalog["tools"][0]["params"][0]["key"] == "name"

        preview = request(base + "/api/custom-tools/custom-greet/test", {
            "arguments": {"name": "Ada"}})
        assert preview["preview"]["argv"] == ["printf", "Ada"]

        updated = request(base + "/api/custom-tools/custom-greet", {
            "description": "Say hi again"}, method="PUT")
        assert updated["tool"]["description"] == "Say hi again"
        assert updated["tool"]["has_env"] is True

        assert request(base + "/api/custom-tools/custom-greet",
                       method="DELETE") == {"deleted": True, "id": "custom-greet"}
        status, error = request_error(base + "/api/custom-tools/custom-greet")
        assert status == 404
        status, error = request_error(base + "/api/custom-tools", {
            "name": "Broken", "kind": "command", "config": {}})
        assert status == 400
