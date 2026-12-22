"""User access control: default admin, password hashing, sessions and roles."""

from __future__ import annotations

import time

import pytest

from mariana.studio.auth import AuthService, SESSION_COOKIE, SESSION_MAX_AGE
from mariana.studio.settings import SettingsStore


class Clock:
    def __init__(self, value: float = 1_000.0):
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def service(tmp_path, *, enabled=True, **policy):
    store = SettingsStore(tmp_path)
    store.update({"access_control": {"enabled": enabled, **policy}})
    return AuthService(tmp_path, settings=store.get), store


def test_enabling_sign_in_creates_a_hashed_admin_admin(tmp_path):
    auth, _ = service(tmp_path)
    assert auth.configured() is True
    assert [(user["username"], user["role"]) for user in auth.users()] == [("admin", "admin")]
    token, user = auth.authenticate("admin", "admin")
    assert user["role"] == "admin"
    assert auth.verify(token)["username"] == "admin"
    assert auth.status(token)["authenticated"] is True
    # An existing account list is never overwritten.
    auth.create_user("editor", "distinctive-secret", "operator")
    assert auth.ensure_default() is None
    stored = (tmp_path / "agent-workspace" / "auth" / "users.json").read_text(encoding="utf-8")
    assert "distinctive-secret" not in stored
    with pytest.raises(Exception, match="already exists"):
        auth.create_user("admin", "another password", "operator")


def test_owner_mode_has_no_accounts_until_sign_in_is_enabled(tmp_path):
    auth, store = service(tmp_path, enabled=False)
    assert auth.users() == []
    assert auth.ensure_default() is None
    store.update({"access_control": {"enabled": True}})
    assert auth.ensure_default()["username"] == "admin"
    assert auth.authenticate("admin", "admin")[1]["role"] == "admin"


def test_legacy_session_policy_is_ignored_without_breaking_the_gate(tmp_path):
    store = SettingsStore(tmp_path)
    store.update({"access_control": {"enabled": True}})
    record = store.get()
    record["access_control"]["session_minutes"] = "not a number"
    auth = AuthService(tmp_path, settings=lambda: record)
    assert auth.policy() == {"enabled": True}
    assert auth.status("")["authenticated"] is False
    assert auth.inspect("", "/api/jobs", "GET") == (None, "login")


def test_unknown_user_and_wrong_password_share_one_message(tmp_path):
    auth, _ = service(tmp_path)
    with pytest.raises(Exception, match="username or password is incorrect"):
        auth.authenticate("admin", "wrong password")
    with pytest.raises(Exception, match="username or password is incorrect"):
        auth.authenticate("nobody", "admin")


def test_unknown_accounts_still_run_password_hashing(tmp_path, monkeypatch):
    from mariana.studio import auth as auth_module

    calls = []
    original = auth_module._hash_password

    def spy(password, salt, iterations):
        calls.append((password, salt, iterations))
        return original(password, salt, iterations)

    monkeypatch.setattr(auth_module, "_hash_password", spy)
    auth, _ = service(tmp_path)
    with pytest.raises(Exception, match="username or password is incorrect"):
        auth.authenticate("nobody", "admin")
    assert calls and calls[-1][1] == auth_module._DUMMY_SALT


def test_roles_do_not_restrict_workspaces_but_admin_manages_accounts(tmp_path):
    auth, _ = service(tmp_path)
    auth.create_user("editor", "operator password", "operator")
    auth.create_user("reader", "viewer password", "viewer")
    # Short passwords are accepted; no complexity policy applies.
    auth.create_user("short", "x", "viewer")
    assert auth.authenticate("short", "x")[1]["username"] == "short"

    assert auth.inspect(None, "/api/models", "GET") == (None, "login")
    assert auth.inspect("", "/api/models", "GET")[1] == "login"

    operator_token, operator = auth.authenticate("editor", "operator password")
    assert operator["role"] == "operator"
    assert auth.inspect(operator_token, "/api/models", "POST")[1] == ""
    assert auth.inspect(operator_token, "/api/jobs", "POST")[1] == ""
    assert auth.inspect(operator_token, "/api/settings", "PUT")[1] == "admin"
    assert auth.inspect(operator_token, "/api/auth/users", "GET")[1] == "admin"
    assert auth.inspect(operator_token, "/api/auth/users", "POST")[1] == "admin"

    viewer_token, viewer = auth.authenticate("reader", "viewer password")
    assert viewer["role"] == "viewer"
    # Viewer is a label, not a read-only policy: only admins manage accounts.
    assert auth.inspect(viewer_token, "/api/models", "POST")[1] == ""
    assert auth.inspect(viewer_token, "/api/ide/workspaces", "POST")[1] == ""
    assert auth.inspect(viewer_token, "/api/auth/users", "GET")[1] == "admin"

    admin_token, admin = auth.authenticate("admin", "admin")
    assert admin["role"] == "admin"
    assert auth.inspect(admin_token, "/api/settings", "PUT")[1] == ""
    assert auth.inspect(admin_token, "/api/auth/users", "POST")[1] == ""


def test_non_admin_accounts_do_not_block_the_default_administrator(tmp_path):
    auth, _ = service(tmp_path)
    admin = auth.users()[0]
    auth.create_user("editor", "operator password", "operator")
    auth.delete_user(admin["id"])
    assert all(user["role"] != "admin" for user in auth.users())
    assert auth.status("")["configured"] is True
    users = {user["username"]: user for user in auth.users()}
    assert users["admin"]["role"] == "admin" and users["admin"]["disabled"] is False
    assert auth.authenticate("admin", "admin")[1]["role"] == "admin"


def test_an_existing_admin_account_is_promoted_and_re_enabled(tmp_path):
    auth, _ = service(tmp_path)
    auth.delete_user(auth.users()[0]["id"])
    account = auth.create_user("admin", "custom password", "viewer")
    auth.update_user(account["id"], {"disabled": True})
    auth.status("")
    promoted = next(user for user in auth.users() if user["username"] == "admin")
    assert promoted["role"] == "admin" and promoted["disabled"] is False
    assert auth.authenticate("admin", "custom password")[1]["role"] == "admin"


def test_administrators_can_be_demoted_and_removed_and_default_is_recreated(tmp_path):
    auth, _ = service(tmp_path)
    admin = auth.users()[0]
    assert auth.update_user(admin["id"], {"role": "viewer"})["role"] == "viewer"
    assert auth.delete_user(admin["id"])["deleted"] is True
    assert auth.users() == []
    # Sign-in is still enabled, so the next status recreates admin/admin.
    assert auth.status("")["configured"] is True
    assert auth.users()[0]["username"] == "admin"
    assert auth.authenticate("admin", "admin")[1]["role"] == "admin"


def test_failed_attempts_do_not_lock_out_and_sessions_do_not_expire(tmp_path):
    clock = Clock()
    auth, _ = service(tmp_path)
    auth._clock = clock
    for _ in range(10):
        with pytest.raises(Exception, match="incorrect"):
            auth.authenticate("admin", "wrong password")
    # Failed attempts never lock the account out.
    token, _ = auth.authenticate("admin", "admin")
    assert auth.verify(token) is not None
    # A decade of debugging time must not sign the user out.
    clock.advance(10 * 365 * 24 * 60 * 60)
    assert auth.verify(token) is not None


def test_lock_is_per_session_and_unlocks_with_the_account_password(tmp_path):
    auth, _ = service(tmp_path)
    token, user = auth.authenticate("admin", "admin")
    locked = auth.lock(token)
    assert locked["authenticated"] is True and locked["locked"] is True
    assert auth.locked(token) is True
    assert auth.inspect(token, "/api/models", "GET") == (user, "locked")
    assert auth.inspect(token, "/api/auth/status", "GET")[1] == ""
    assert auth.inspect(token, "/api/auth/unlock", "POST")[1] == ""
    with pytest.raises(Exception, match="password is incorrect"):
        auth.unlock(token, "wrong password")
    assert auth.locked(token) is True
    assert auth.unlock(token, "admin")["locked"] is False
    assert auth.inspect(token, "/api/models", "GET")[1] == ""


def test_sessions_and_their_lock_survive_a_service_restart(tmp_path):
    auth, store = service(tmp_path)
    token, _ = auth.authenticate("admin", "admin")
    auth.lock(token)
    restarted = AuthService(tmp_path, settings=store.get)
    assert restarted.verify(token)["username"] == "admin"
    assert restarted.status(token)["locked"] is True
    assert restarted.unlock(token, "admin")["locked"] is False
    # The raw token is never written to disk; only its digest is stored.
    sessions = (tmp_path / "agent-workspace" / "auth" / "sessions.json").read_text(
        encoding="utf-8")
    assert token not in sessions


def test_disabled_accounts_cannot_sign_in_and_live_sessions_end(tmp_path):
    auth, store = service(tmp_path)
    editor = auth.create_user("editor", "operator password", "operator")
    token, _ = auth.authenticate("editor", "operator password")
    auth.update_user(editor["id"], {"disabled": True})
    assert auth.verify(token) is None
    assert AuthService(tmp_path, settings=store.get).verify(token) is None
    with pytest.raises(Exception, match="incorrect"):
        auth.authenticate("editor", "operator password")
    assert any(user["username"] == "admin" for user in auth.users())


def test_cookie_and_token_parsing(tmp_path):
    auth, _ = service(tmp_path)
    cookie = AuthService.clear_cookie()
    assert SESSION_COOKIE in cookie and "Max-Age=0" in cookie
    session = auth.cookie("token-value")
    assert f"Max-Age={SESSION_MAX_AGE}" in session
    headers = {"Cookie": f"theme=dark; {SESSION_COOKIE}=token-value"}
    assert AuthService.token_from(headers) == "token-value"
    assert AuthService.token_from({"Authorization": "Bearer direct-token"}) == "direct-token"
    assert AuthService.token_from({}) == ""


def test_time_is_monotonic_for_new_sessions(tmp_path):
    auth, _ = service(tmp_path)
    before = time.time()
    token, _ = auth.authenticate("admin", "admin")
    assert auth.verify(token) is not None
    assert time.time() >= before
