# Fast large downloads for agents

`download.fetch` moves a large public file into an agent sandbox. It is an
ability, so it follows the same permission, sandbox and write-scope rules as
`file.write`; a model cannot choose an arbitrary destination outside the
workspace.

## Built-in parallel transfer

The default path needs no extra tool and no operating-system change:

1. A `HEAD` request, then a one-byte ranged `GET`, establishes the size and
   whether the server supports byte ranges.
2. The file is preallocated as `name.part` and split into up to 16 disjoint
   ranges. One worker per range writes at its own offset.
3. A `name.part.json` manifest records completed ranges. A cancelled or
   interrupted transfer resumes the missing ranges instead of starting over.
4. The size and optional SHA-256 are verified, then the part file is moved into
   place atomically. A checksum mismatch removes the file.

Use a folder as `path` to derive the name from `Content-Disposition`, the URL,
or the content type. `connections` is bounded to 1–16; a server without range
support falls back to one stream.

```json
{
  "tool": "download.fetch",
  "input": {
    "url": "https://example.org/releases/model.bin",
    "path": "models/",
    "connections": 8,
    "sha256": "<64 hex characters>"
  }
}
```

## Installed Linux and Windows tools

When OS access is enabled, the ability inspects the native tools installed on
the current platform and asks each candidate for its own help output first. A
command is assembled only from options that output documents. `env.inspect`
reports the same toolchains under `transfer`, `archive` and `checksum`:

| Tool | Platform | Parallel | Resume | What is used |
| --- | --- | :--: | :--: | --- |
| `aria2c` | Linux, Windows, macOS | yes | yes | `--split`, `--max-connection-per-server`, `--min-split-size`, `--continue`, `--dir`, `--out`, optional `--header` |
| `axel` | Linux, Windows, macOS | yes | no | `-n`/`--num-connections`, `-o`/`--output`, optional `-q`, `-H` |
| `lftp` | Linux, macOS | yes | yes | `pget -n <connections>`, `-c`, `-o`, with lftp-safe quoting |
| `bits` | Windows | no | no | `Start-BitsTransfer -Source/-Destination`; values travel in environment variables, not argv |
| `powershell` | Windows, Linux/macOS with `pwsh` | no | no | `Invoke-WebRequest -Uri/-OutFile`, `-UseBasicParsing` when documented |
| `curl` | Linux, Windows, macOS | no | yes | `--location`, `--fail`, `--retry`, `--continue-at -`, `--output`, optional `--header` |
| `wget` / `wget2` | Linux, Windows, macOS | no | yes | `--continue`, `--tries`, `--timeout`, `--output-document`, optional `--header` |
| `bitsadmin` | Windows | no | no | `/transfer`, `/download`, `/priority`, destination path |
| `certutil` | Windows | no | no | `-urlcache -split -f` |
| built-in | any | yes | yes | parallel HTTP ranges and the `.part` manifest |

If the help does not confirm the options a tool needs, that tool is skipped.
Custom headers are passed only to tools whose help documents a header option;
a tool that cannot pass them is skipped in `auto` or rejected when named. The
process is started without a shell, in the destination folder, with a
deadline and cancellation; the result reports the argv that ran. A transfer
carrying `Authorization`, `Cookie`, `Proxy-Authorization` or another sensitive
header never goes to an external process, because the value would be visible in
the process list; it stays on the built-in path.

## Choice and fallback

`tool` accepts `auto` (the default), `builtin`, and every name in the table
above. `auto` prefers a true multi-connection tool (`aria2c`, `axel` or `lftp`)
when OS access allows it, then uses the built-in parallel transfer. A
non-parallel native tool such as BITS, curl or wget is used only when named
explicitly, because the built-in transfer is faster for a large single file. A
failed tool leaves a warning and the built-in transfer runs instead; completed
ranges survive a later retry.

`probe: true` returns the installed tools for the platform, their `parallel`,
`resume` and `native` flags, and the selected command without writing bytes.

## Limits

- Public addresses only unless the server has OS access or the ability config
  explicitly opts into private targets.
- The deadline defaults to 120 s and is bounded by the project-command ceiling
  (600 s). A large transfer belongs in a background job when the caller cannot
  wait.
- The result includes `path`, `bytes`, `sha256`, `tool`, `parallel`, `native`,
  `platform`, `connections`, `ranges`, `resumed`, `verified`, `seconds`,
  `content_type` and, when a native tool ran, `command`.
