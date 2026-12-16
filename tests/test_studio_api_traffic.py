"""HTTP routes for captured traffic: list, search, surface, HAR, replay and delete."""

from __future__ import annotations

from tests.helpers import request, request_error, studio


def test_traffic_routes_cover_list_get_search_surface_har_and_delete(tmp_path):
    with studio(tmp_path) as (server, base):
        app = server.app
        first = app.traffic.record_exchange(
            method="POST", url="https://api.example.test/v1/items?limit=5",
            status=201, request_headers={"Content-Type": "application/json"},
            request_body=b'{"name":"needle"}',
            response_headers={"Content-Type": "application/json"},
            response_body=b'{"id":1}', source="http", session_id="s1")
        second = app.traffic.record_exchange(
            method="GET", url="https://cdn.example.test/app.js", status=200,
            response_body=b"console.log(1)", source="browser")

        listed = request(base + "/api/traffic")
        assert listed["total"] == 2
        assert [item["id"] for item in listed["exchanges"]] == [second["id"], first["id"]]

        filtered = request(base + "/api/traffic?host=api.example.test&method=POST")
        assert filtered["total"] == 1

        stats = request(base + "/api/traffic/stats")
        assert stats["exchanges"] == 2

        found = request(base + "/api/traffic/search?q=needle")
        assert found["count"] == 1 and found["exchanges"][0]["id"] == first["id"]

        surface = request(base + "/api/traffic/surface?host=api.example.test")
        assert surface["route_count"] == 1
        assert surface["routes"][0]["template"] == "/v1/items?limit=<limit>"

        full = request(base + f"/api/traffic/{first['id']}")
        assert full["exchange"]["request_body"] == '{"name":"needle"}'

        har = request(base + "/api/traffic/har")
        assert har["log"]["version"] == "1.2" and len(har["log"]["entries"]) == 2

        imported = request(base + "/api/traffic/har", {"har": har})
        assert imported["imported"] == 2 and imported["skipped"] == 0

        assert request(base + f"/api/traffic/{second['id']}", method="DELETE") == {
            "deleted": True, "id": second["id"]}
        status, error = request_error(base + f"/api/traffic/{second['id']}")
        assert status == 404

        cleared = request(base + "/api/traffic", method="DELETE")
        assert cleared["deleted"] == 3
        assert request(base + "/api/traffic")["total"] == 0
        assert request(base + "/api/traffic/prune", {})["deleted"] == 0
