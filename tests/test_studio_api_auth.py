"""Authentication HTTP routes and the server-wide access-control gate."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from tests.helpers import studio

OPERATOR_PASSWORD = "operator strong password"
VIEWER_PASSWORD = "viewer strong password"


def call(base, path, payload=None, method=None, cookie=""):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    request = urllib.request.Request(
        base + path, data=data, headers=headers,
        method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
            content_type = response.headers.get("Content-Type", "")
            value = json.loads(body) if "application/json" in content_type else body.decode()
            return response.status, value, response.headers.get("Set-Cookie", "")
    except urllib.error.HTTPError as error:
        body = error.read()
        try:
            value = json.loads(body)
        except json.JSONDecodeError:
            value = {"error": body.decode("utf-8", "replace")}
        return error.code, value, error.headers.get("Set-Cookie", "")


def session_cookie(set_cookie: str) -> str:
    return set_cookie.split(";", 1)[0]


def enable_access_control(tmp_path):
    folder = tmp_path / "agent-workspace"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(
        json.dumps({"access_control": {"enabled": True}}), encoding="utf-8")


def login(base, username="admin", password="admin"):
    status, body, set_cookie = call(
        base, "/api/auth/login", {"username": username, "password": password})
    return status, body, session_cookie(set_cookie)


def test_default_admin_signs_in_and_unlocks_studio(tmp_path):
    enable_access_control(tmp_path)
    with studio(tmp_path) as (_, base):
        status, body, _ = call(base, "/api/auth/status")
        assert status == 200 and body["auth"]["enabled"] is True
        assert body["auth"]["configured"] is True and body["auth"]["authenticated"] is False

        status, body, _ = call(base, "/api/settings")
        assert status == 401 and body["code"] == "unauthorized"

        status, body, cookie = login(base)
        assert status == 200, body
        assert body["user"]["username"] == "admin" and body["user"]["role"] == "admin"
        assert cookie.startswith("mariana_session=")

        status, body, _ = call(base, "/api/settings", cookie=cookie)
        assert status == 200 and "settings" in body
        status, body, _ = call(base, "/api/auth/status", cookie=cookie)
        assert body["auth"]["authenticated"] is True
        assert body["auth"]["user"]["username"] == "admin"


def test_login_cookie_is_secure_behind_a_tls_proxy(tmp_path):
    enable_access_control(tmp_path)
    with studio(tmp_path) as (_, base):
        request = urllib.request.Request(
            base + "/api/auth/login",
            data=json.dumps({"username": "admin", "password": "admin"}).encode(),
            headers={"Content-Type": "application/json", "X-Forwarded-Proto": "https"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            cookie = response.headers.get("Set-Cookie", "")
        assert "mariana_session=" in cookie and "Secure" in cookie
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie


def test_admin_cruds_users_and_roles_without_other_restrictions(tmp_path):
    enable_access_control(tmp_path)
    with studio(tmp_path) as (_, base):
        status, _, admin = login(base)
        assert status == 200
        created = {}
        for username, password, role in (
            ("editor", OPERATOR_PASSWORD, "operator"),
            ("reader", VIEWER_PASSWORD, "viewer"),
        ):
            status, body, _ = call(base, "/api/auth/users", {
                "username": username, "password": password, "role": role,
            }, cookie=admin)
            assert status == 201, body
            created[username] = body["user"]

        status, body, _ = call(base, "/api/auth/users", cookie=admin)
        assert {item["username"] for item in body["users"]} == {"admin", "editor", "reader"}

        status, _, operator = login(base, "editor", OPERATOR_PASSWORD)
        assert status == 200
        status, _, viewer = login(base, "reader", VIEWER_PASSWORD)
        assert status == 200

        # Every signed-in account may use the workspaces.
        for index, cookie in enumerate((operator, viewer)):
            status, body, _ = call(base, "/api/ide/workspaces", {
                "name": f"shared-{index}", "template": "empty",
            }, cookie=cookie)
            assert status == 201, body

        # Only administrators change settings or manage accounts.
        status, body, _ = call(base, "/api/settings", {"idle_unload_minutes": 4},
                               method="PUT", cookie=operator)
        assert status == 403 and body["code"] == "admin_required"
        status, body, _ = call(base, "/api/auth/users", cookie=operator)
        assert status == 403 and body["code"] == "admin_required"

        status, body, _ = call(
            base, f"/api/auth/users/{created['reader']['id']}", {"role": "operator"},
            method="PATCH", cookie=admin)
        assert status == 200 and body["user"]["role"] == "operator"
        status, body, _ = call(
            base, f"/api/auth/users/{created['editor']['id']}", {"disabled": True},
            method="PATCH", cookie=admin)
        assert status == 200 and body["user"]["disabled"] is True
        status, body, _ = call(
            base, f"/api/auth/users/{created['editor']['id']}", method="DELETE", cookie=admin)
        assert status == 200 and body["deleted"] is True

        # An administrator may delete even the last admin; the default account
        # is recreated when the account list is empty and sign-in is still on.
        status, body, _ = call(
            base, f"/api/auth/users/{created['reader']['id']}", method="DELETE", cookie=admin)
        assert status == 200 and body["deleted"] is True
        status, body, _ = call(base, "/api/auth/users", cookie=admin)
        admin_id = next(item["id"] for item in body["users"] if item["username"] == "admin")
        status, body, _ = call(
            base, f"/api/auth/users/{admin_id}", method="DELETE", cookie=admin)
        assert status == 200
        status, body, _ = call(base, "/api/auth/status")
        assert body["auth"]["configured"] is True
        status, body, _ = login(base)
        assert status == 200, body
        assert body["user"]["username"] == "admin"


def test_logout_and_health_probe(tmp_path):
    enable_access_control(tmp_path)
    with studio(tmp_path) as (_, base):
        status, _, cookie = login(base)
        assert status == 200
        status, body, cleared = call(base, "/api/auth/logout", {}, cookie=cookie)
        assert status == 200 and "Max-Age=0" in cleared
        status, body, _ = call(base, "/api/settings", cookie=cookie)
        assert status == 401 and body["code"] == "unauthorized"
        status, body, _ = call(base, "/api/health")
        assert status == 200 and body["status"] == "ok"


def test_locked_session_blocks_the_api_until_the_password_unlocks_it(tmp_path):
    enable_access_control(tmp_path)
    with studio(tmp_path) as (_, base):
        status, _, cookie = login(base)
        assert status == 200

        status, body, _ = call(base, "/api/auth/lock", {}, cookie=cookie)
        assert status == 200 and body["auth"]["locked"] is True

        status, body, _ = call(base, "/api/settings", cookie=cookie)
        assert status == 423 and body["code"] == "locked"
        status, body, _ = call(base, "/api/auth/status", cookie=cookie)
        assert status == 200 and body["auth"]["locked"] is True

        status, body, _ = call(base, "/api/auth/unlock", {"password": "wrong"}, cookie=cookie)
        assert status == 403 and "password is incorrect" in body["error"]
        status, body, _ = call(base, "/api/auth/unlock", {"password": "admin"}, cookie=cookie)
        assert status == 200 and body["auth"]["locked"] is False
        status, body, _ = call(base, "/api/settings", cookie=cookie)
        assert status == 200 and "settings" in body

        # Logout stays available while locked, so a lock is never a trap.
        call(base, "/api/auth/lock", {}, cookie=cookie)
        status, body, cleared = call(base, "/api/auth/logout", {}, cookie=cookie)
        assert status == 200 and "Max-Age=0" in cleared
        status, body, _ = call(base, "/api/settings", cookie=cookie)
        assert status == 401 and body["code"] == "unauthorized"


def test_wrong_password_is_reported_without_revealing_accounts(tmp_path):
    enable_access_control(tmp_path)
    with studio(tmp_path) as (_, base):
        status, body, _ = call(base, "/api/auth/login", {
            "username": "admin", "password": "wrong password",
        })
        assert status == 403 and "username or password is incorrect" in body["error"]
        status, body, _ = call(base, "/api/auth/login", {
            "username": "ghost", "password": "wrong password",
        })
        assert status == 403 and "username or password is incorrect" in body["error"]


def test_enabling_sign_in_seeds_the_default_administrator(tmp_path):
    with studio(tmp_path) as (_, base):
        status, body, _ = call(base, "/api/auth/status")
        assert status == 200 and body["auth"]["enabled"] is False
        status, body, _ = call(base, "/api/settings", {
            "access_control": {"enabled": True},
        }, method="PUT")
        assert status == 200, body

        # The write completed while owner mode was active; the new gate applies
        # to the next request, and admin/admin is available immediately.
        status, body, _ = call(base, "/api/settings")
        assert status == 401 and body["code"] == "unauthorized"
        status, body, _ = login(base)
        assert status == 200 and body["user"]["username"] == "admin"
