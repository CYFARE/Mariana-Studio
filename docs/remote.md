# Remote servers and folders

Studio can work against folders on remote machines over SSH, SFTP, SCP, FTP and
FTPS.  Remote files are opened as normal IDE workspaces backed by a local mirror,
so reading, searching, snapshots, agent edits, terminals and Git stay at local
speed; saving pushes back to the server in the background and pulls remote
changes with conflict detection.  Direct file, search and command tools are also
available to the API, the IDE agent and Chat.

## Connections

Connections are saved in `agent-workspace/remote/connections.json` (mode `0600`).
Passwords and key passphrases are encrypted at rest with the Studio secret vault
(`enc:v1:`, keys come from `MARIANA_SECRET_KEY` or
`agent-workspace/secret.key`).  Connections are returned with `has_password` and
`has_passphrase` flags; the values are never sent back or written to logs.

| Field | Meaning |
| --- | --- |
| `name` | Display name (max 80 characters). |
| `protocol` | `ssh`, `sftp`, `scp`, `ftp` or `ftps`. |
| `host`, `port` | Host name or address and port; defaults are 22 (SSH/SFTP/SCP) and 21 (FTP/FTPS). |
| `username` | Login name. FTP uses `anonymous` when empty. |
| `auth` | `agent`, `key` or `password`. FTP/FTPS always use password authentication. |
| `key_path` | Private key path for `auth=key` (the file is expanded and checked on use). |
| `password`, `passphrase` | Write-only credentials. A blank value on update keeps the stored one; `clear_password`/`clear_passphrase` remove it. |
| `base_path` | Folder every operation is relative to: `.` (login folder), a relative folder, or an absolute path. Paths outside it are rejected. |
| `known_hosts` | Optional OpenSSH `UserKnownHostsFile`. |
| `strict_host_key` | Default `true` uses `StrictHostKeyChecking=yes`; `false` uses `accept-new`. |
| `verify_tls` | FTPS certificate verification (default `true`). |
| `timeout` | Connect/request timeout in seconds (1–300). |
| `enabled` | Disabled connections stay saved but refuse operations. |

Saving a connection validates the protocol, host, port, authentication fields and
base path.  Deleting a connection that a remote workspace uses requires
`force=true`; mirrored workspaces stay local.

### Protocol behaviour

- **FTP / FTPS** use the standard library (`ftplib.FTP`, `ftplib.FTP_TLS`).
  Listings prefer `MLSD` with `LIST` fallback, transfers are binary with a
  persistent connection, and FTPS negotiates protected data channels.  FTP has
  no command execution.
- **SSH, SFTP and SCP** use the system OpenSSH client binaries with fixed
  argument lists, no shell interpolation, `BatchMode=yes`, `LogLevel=ERROR`, a
  sanitized environment (the SSH agent socket is intentionally preserved),
  bounded output and process-group termination on timeout.  Listings and
  transfers are batched: an SFTP tree scan uses one client process per directory
  breadth level and batched uploads/downloads share one process, which keeps
  remote folder browsing and synchronisation fast.
  - `ssh` connections support SFTP file operations and remote commands.
  - `sftp` connections support file operations only.
  - `scp` connections use `scp` for transfers and SFTP for listing, rename and
    atomic replacement.  SCP paths containing whitespace or shell
    metacharacters are rejected; use SFTP for such names.
- **Password or passphrase SSH** needs the optional `paramiko` package
  (`pip install paramiko` or `pip install -r requirements-remote.txt`).  Without
  it, key and ssh-agent connections work with OpenSSH alone and password auth
  returns an actionable install hint.

## Remote workspaces (mirrored folders)

Opening a remote folder through **IDE → More → Remote servers and folders…**
creates a managed IDE workspace whose files mirror the remote folder:

1. The server validates the connection and remote folder, then writes a
   `.mariana-ide.json` manifest with a `remote` link (`connection_id`, `path`,
   `auto_sync`, extra `exclude` patterns, `last_sync`, `last_error`).
2. A pull sync job copies files into `agent-workspace/ide/workspaces/<id>`.
3. The workspace behaves like any other IDE project: tree, search, symbols,
   sessions, snapshots, agent edits and terminal all run locally.
4. Local file writes, deletes, folder creation and moves are pushed in the
   background when `auto_sync` is enabled (debounced, with conflict detection).
5. `Pull`, `Push`, `Sync`, auto-sync and `Detach` are available in the remote
   panel and through the API.

```mermaid
graph LR
    Server[Remote server] <-- SFTP/SCP/FTP --> Sync[RemoteService sync]
    Sync <-- files --> Mirror[IDE workspace mirror]
    Mirror <-- edits --> IDE[IDE / agents]
    IDE -- save/delete --> Auto[Auto-sync queue]
    Auto -- upload/delete --> Server
```

Default excludes are `.git`, `.hg`, `.svn`, `node_modules`, `__pycache__`,
`.venv`, `venv`, `.pytest_cache`, `.mypy_cache`, `*.pyc`, the manifest and
temporary `.mariana-*` files; additional patterns can be stored per workspace.
Symlinks are skipped.  Sync state lives in `agent-workspace/remote/state/<id>.json`
(mode `0600`) and tracks remote size/mtime and local size/mtime per file.

### Sync directions and conflicts

`POST /api/remote/workspaces/{id}/sync` starts a `remote-sync` job through the
job registry.  The result carries counts (`downloaded`, `uploaded`,
`deleted_local`, `deleted_remote`, bytes), bounded `conflicts`, `skipped` and
`errors`, and a `planned` summary/`actions` list for `dry_run`.

| Option | Values | Meaning |
| --- | --- | --- |
| `direction` | `both` (default), `pull`, `push` | Which side may write. `pull` also restores locally missing files; `push` uploads local files even when the remote copy disappeared. |
| `conflict` | `skip` (default), `local`, `remote` | What to do when both sides changed. `skip` records the path in `pending_conflicts` and leaves both sides untouched. |
| `prune` | `false` (default) | Propagate deletions: delete remote files removed locally on push/both, and delete local files removed remotely on pull/both. |
| `dry_run` | `false` | Build the plan without transferring or changing state. |

Auto-sync protects conflicts independently: a local save is only pushed when the
remote file still matches the last synced remote size/mtime; otherwise the path
is recorded in `pending_conflicts` and left alone.  Deletions are only pushed
for files tracked in the sync state.

Detaching a workspace removes the remote link and sync state but keeps the local
mirror.  Deleting the workspace removes both the mirror and its state.

### Precision and limits

- The OpenSSH `sftp` batch client formats listing timestamps to the minute (or
  year for older files).  Size changes and later syncs are still detected; for
  second-precision metadata and password auth install `paramiko`.  FTP `MLSD`
  and paramiko report full timestamps.
- Settings bound transfers (`remote.max_transfer_bytes`, default 32 MB), tree
  scans (`remote.max_tree_entries`, default 10,000), connect timeout (15 s),
  command timeout (120 s) and auto-sync default.
- Remote scratch files live under `agent-workspace/remote/tmp/` and temporary
  local files are renamed into place atomically.

## Direct operations

The same service exposes direct operations without creating a mirror:

- `list_dir`, `stat`, `tree`, `read_file` (UTF-8 text or base64 for binary),
  `write_file` (text or base64, atomic temp+rename), `create_folder`,
  `move_path`, `delete_path` (recursive opt-in), and bounded `search` across file
  contents with literal or regular-expression matching.
- `exec_command` runs one command on an SSH connection inside the connection's
  base folder (or a subfolder) and returns stdout, stderr, exit code, truncation
  and duration.  It requires OS access (`allow_os_access` or
  `MARIANA_AGENT_ALLOW_SHELL=1`) and is limited by `remote.command_timeout`.
- Paths are always relative to the connection's `base_path`; absolute paths,
  `..` escapes, NUL/control characters and overlong paths are rejected.

## Security

- Connections are encrypted at rest; secrets are write-only and omitted from
  errors and logs.
- Every child process receives a sanitized environment; provider/Studio keys are
  removed.  Commands use argument arrays (never a local shell), bound output,
  cap time and kill the process group on timeout.
- Host key verification is on by default.  Changing a server fingerprint fails
  with an actionable message.
- Remote commands and all `remote.*` agent tools are gated behind the server's
  OS access opt-in.  Agent calls pass through the normal tool permission policy.
- Direct reads and writes are bounded by `remote.max_transfer_bytes`; agent
  observations truncate large files and output.

## Agent tools

The IDE and Chat offer these service tools when OS access is enabled and a
remote connection exists (Chat also needs OS access tools):

| Tool | Inputs | Use |
| --- | --- | --- |
| `remote.list` | `connection_id` (optional), `path` (optional) | List saved connections, or one remote folder. |
| `remote.read` | `connection_id`, `path`, `max_bytes` (optional) | Read one remote file (text or base64). |
| `remote.search` | `connection_id`, `query`, `path`/`regex`/`limit` (optional) | Bounded remote content search. |
| `remote.write` | `connection_id`, `path`, `content` | Create or replace a remote file atomically. |
| `remote.exec` | `connection_id`, `command`, `cwd`/`timeout` (optional) | Run one bounded SSH command. |
| `remote.sync` (IDE) | `workspace_id` (optional), `direction`, `conflict`, `prune`, `dry_run` | Sync a mirrored remote workspace. |

In IDE modes, `remote.list`, `remote.read` and `remote.search` are read tools
(Ask/Edit/Auto); `remote.write` and `remote.sync` are offered in Edit/Auto;
`remote.exec` only in Auto.  All are hidden when OS access is off.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/remote` | Overview: connections, remote workspaces, protocols, binaries, settings, OS access. |
| GET/POST | `/api/remote/connections` | List; create (201). |
| GET/PUT/DELETE | `/api/remote/connections/{id}` | Read; update; delete (`force=true` when linked). |
| POST | `/api/remote/connections/{id}/test` | Verify authentication and the base folder, returning latency and entry count. |
| GET | `/api/remote/connections/{id}/ls` | List one folder (`path` relative to base). |
| GET | `/api/remote/connections/{id}/tree` | Bounded flat tree (`path`, `limit`, `depth`). |
| GET | `/api/remote/connections/{id}/stat` | Entry metadata. |
| GET/PUT/DELETE | `/api/remote/connections/{id}/file` | Read, atomically write, delete (`recursive` opt-in). |
| POST | `/api/remote/connections/{id}/folder` | Create a folder and parents. |
| POST | `/api/remote/connections/{id}/move` | Rename/move. |
| POST | `/api/remote/connections/{id}/search` | Content search. |
| POST | `/api/remote/connections/{id}/exec` | Run an SSH command (OS access required). |
| GET/POST | `/api/remote/workspaces` | List mirrored workspaces; open a remote folder (starts an initial pull job). |
| GET/PUT | `/api/remote/workspaces/{id}` | Status/link/conflicts; update `auto_sync`, `exclude` or `name`. |
| POST | `/api/remote/workspaces/{id}/sync` | Start a sync job (202). |
| POST | `/api/remote/workspaces/{id}/detach` | Remove the link and keep the local mirror. |

## Settings

The `remote` section is validated with the rest of the settings document:

```json
{
  "remote": {
    "enabled": true,
    "strict_host_key": true,
    "auto_sync": true,
    "connect_timeout": 15,
    "command_timeout": 120,
    "max_transfer_bytes": 33554432,
    "max_tree_entries": 10000
  }
}
```

`enabled: false` blocks network operations while keeping saved connections.
New connections inherit `strict_host_key`; new remote workspaces inherit
`auto_sync`.  Partial saves merge with the stored section.

## Verification

```bash
python -m pytest tests/test_studio_remote.py tests/test_studio_remote_protocols.py tests/test_studio_api_remote.py -q
```

The tests run against local fake OpenSSH executables and an in-process FTP
server on `127.0.0.1:0`; no network or remote host is used.
