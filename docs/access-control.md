# Access control

Studio is a local application. Its optional **user access control** adds a
sign-in gate so an RDP session or a publicly reachable Studio still asks for a
password. It is authentication first: every signed-in account can use the
workspaces, and administrators manage accounts, roles and Studio settings.

## Enabling it

1. Open **Settings → Access**.
2. Enable **Require sign-in** and save.
3. Studio immediately requires a session. Sign in with the default account
   `admin` / `admin`, then change its password under **Your password**.

Enabling sign-in ensures an enabled administrator exists. If the account list
has no enabled administrator, the default `admin`/`admin` account is created; an
existing account named `admin` is promoted and re-enabled instead of duplicated.
The check also runs on status and sign-in, so losing the last administrator is
never a dead end.

## Accounts and roles

Administrators create, list, edit and remove accounts, reset passwords and
change roles. Role values are labels; they do not restrict the workspaces:

| Role | Use Studio | Manage accounts and settings |
| --- | --- | --- |
| `admin` | yes | yes |
| `operator` | yes | no |
| `viewer` | yes | no |

There is no read-only viewer policy, no minimum password length, no failed-attempt
lockout and no last-administrator rule. An administrator may demote or delete
themselves; if no enabled administrator remains and sign-in is still enabled,
the default `admin` / `admin` account is created or promoted again.

## Sessions

- Passwords are hashed with PBKDF2-HMAC-SHA256 and a per-user random salt.
- Sessions are random 256-bit tokens. Only the SHA-256 digest is stored, in
  `agent-workspace/auth/sessions.json`, so sessions and their lock state survive
  a Studio restart. The file cannot be used to impersonate a browser.
- **Sessions never expire.** Studio is an R&D workstation; a long debugging,
  training or agent run must not be interrupted by a timeout. The cookie is
  `HttpOnly`, `SameSite=Strict`, `Path=/` with a ten-year `Max-Age`, and
  `Authorization: Bearer <token>` is also accepted.
- Failed sign-ins use one identical message for an unknown user, a disabled
  account and a wrong password.
- Disabling an account, changing its password or deleting it ends that account's
  live sessions. Logout ends the current session explicitly.

## Locking

The topbar lock button (and **Lock Studio** in the account menu) puts an opaque,
modal lock screen over the workspace. It is deliberately not a logout:

- jobs, training, agents, terminal processes, team rooms and open streams keep
  running;
- the HTTP layer marks that session locked and answers every non-lock API route
  with `423 Locked` (`code: "locked"`), including `GET` requests, so a script or
  a second tab cannot interact with Studio through the API;
- native dialogs, menus and floating panels are closed before the lock appears,
  and the lock is a top-layer `<dialog>` that blocks pointer, keyboard, context
  menu and drop events; Escape does not dismiss it;
- only `/api/auth/status`, `/api/auth/unlock`, `/api/auth/logout` and
  `/api/health` remain reachable. Unlock verifies the signed-in account's
  password; five wrong attempts add a short cooldown. Logout is always available
  from the lock screen, so the lock can never trap a user.

A locked session on one tab is locked for every tab sharing the same cookie.
Enabling access control is required: when the gate is off there is no account
password to verify, so the lock control is hidden.

## Enforcement

The HTTP layer checks the session before dispatch. Static files stay public so
the page can render its sign-in and lock screens. While access control is on,
only the handshake routes listed below are public; every other API route needs a
live session. Writes to `/api/settings` and all `/api/auth/users` routes require
the `admin` role; every other Studio route is available to every signed-in
account.

The wire shape of a refusal is the standard error object with
`code: "unauthorized"`, `"admin_required"` or `"locked"` (HTTP 423).

## Recovery

If the administrator password is lost, you have two options:

- If no enabled administrator exists, the next status or sign-in creates the
  default `admin` / `admin` account (or promotes an existing account named
  `admin`).
- Otherwise, stop Studio and edit `agent-workspace/settings.json`:

```json
{"access_control": {"enabled": false}}
```

Restart Studio, open **Settings → Access**, and reset the account. This is
intentionally a filesystem-level recovery step; anyone with write access to the
workspace already controls the server.

## Routes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/auth/status` | sign-in state, lock state and current user |
| POST | `/api/auth/login` / `logout` | session lifecycle |
| POST | `/api/auth/lock` / `unlock` | lock or password-unlock this session |
| GET/POST | `/api/auth/users` | list / add accounts (admin) |
| PATCH/DELETE | `/api/auth/users/{id}` | change / remove an account (admin) |
| POST | `/api/auth/password` | change your own password |

## Tests

`tests/test_studio_auth.py` covers the default account, hashing, roles,
non-expiring sessions, persistent sessions, locking and account recovery.
`tests/test_studio_api_auth.py` covers the HTTP gate, the 423 lock response,
unlock and logout, admin CRUD and enabling sign-in from owner mode.
