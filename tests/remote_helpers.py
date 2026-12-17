"""Test doubles for remote transports: fake OpenSSH scripts and a local FTP server.

These are boundaries, not mocks of Studio code: the fake ``ssh``/``sftp``/``scp``
executables run real filesystem operations under a temporary directory, and the
FTP server speaks enough of the protocol for :mod:`ftplib` to exercise the real
FTP transport end to end without a network or a daemon dependency.
"""

from __future__ import annotations

import json
import os
import socketserver
import stat
import sys
import threading
import time
from pathlib import Path

from mariana.studio.ide import IdeService
from mariana.studio.remote import RemoteService


def make_remote(root: Path, *, settings=None, jobs=None, ide=None):
    """A lightweight IDE + RemoteService pair with no model gateway."""
    settings = settings or (lambda: {})
    if ide is None:
        ide = IdeService(root, gateway=None, settings=settings)
    remote = RemoteService(root, settings=settings, ide=ide, jobs=jobs)
    ide.remote = remote
    return ide, remote


FAKE_SFTP = r'''
import json
import os
import shutil
import stat as stat_module
import sys
import time
from pathlib import Path


def log_invocation():
    target = os.environ.get("FAKE_REMOTE_LOG")
    if not target:
        return
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"tool": "sftp", "argv": sys.argv[1:]}) + "\n")


def split_line(line):
    tokens = []
    current = []
    quoted = False
    index = 0
    while index < len(line):
        char = line[index]
        if quoted:
            if char == "\\" and index + 1 < len(line):
                nxt = line[index + 1]
                if nxt in ('"', "\\", "*", "?", "[", "]", "{", "}"):
                    current.append(nxt)
                    index += 2
                    continue
                current.append(char)
                index += 1
                continue
            if char == '"':
                quoted = False
                index += 1
                continue
            current.append(char)
            index += 1
            continue
        if char.isspace():
            if current:
                tokens.append("".join(current))
                current = []
            index += 1
            continue
        if char == '"':
            quoted = True
            index += 1
            continue
        current.append(char)
        index += 1
    if current or quoted:
        tokens.append("".join(current))
    return tokens


def format_entry(path, display):
    info = path.lstat()
    name = display
    if stat_module.S_ISLNK(info.st_mode):
        name = f"{display} -> {os.readlink(path)}"
    stamp = time.localtime(info.st_mtime)
    if abs(time.time() - info.st_mtime) < 180 * 86400:
        date = time.strftime("%b %e %H:%M", stamp)
    else:
        date = time.strftime("%b %e  %Y", stamp)
    mode = stat_module.filemode(info.st_mode)
    return f"{mode}    1 user     group    {info.st_size:8d} {date} {name}"


def parse_args(argv):
    batch = "-"
    index = 0
    value_options = {"-b", "-P", "-o", "-i", "-F", "-S", "-s", "-c", "-D",
                     "-J", "-l", "-B", "-R", "-X", "-m"}
    while index < len(argv):
        arg = argv[index]
        if arg in value_options and index + 1 < len(argv):
            if arg == "-b":
                batch = argv[index + 1]
            index += 2
            continue
        if arg.startswith("-") and arg != "-":
            index += 1
            continue
        index += 1
    return batch


def main():
    log_invocation()
    batch = parse_args(sys.argv[1:])
    if batch == "-":
        lines = sys.stdin.read().splitlines()
    else:
        lines = Path(batch).read_text(encoding="utf-8").splitlines()
    cwd = "/"
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        ignore = False
        if line.startswith("-") and not line.startswith("--"):
            ignore = True
            line = line[1:].strip()
        tokens = split_line(line)
        if not tokens:
            continue
        command = tokens[0].lower()
        args = tokens[1:]

        def fail(message):
            sys.stderr.write(f"sftp: {message}\n")
            sys.stderr.flush()
            if not ignore:
                sys.exit(1)

        if command == "pwd":
            print("Remote working directory: /fake/remote", flush=True)
            continue
        if command == "cd":
            if args:
                path = args[0]
                cwd = path if path.startswith("/") else os.path.join(cwd, path)
            continue
        if command == "mkdir":
            flags = [item for item in args if item.startswith("-")]
            paths = [item for item in args if not item.startswith("-")]
            parents = any("p" in flag for flag in flags)
            if not paths:
                fail("mkdir: missing path")
                continue
            target = Path(paths[0])
            try:
                if parents:
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.mkdir()
            except OSError as error:
                fail(f"mkdir {target}: {error}")
            continue
        if command == "ls":
            flags = [item for item in args if item.startswith("-")]
            paths = [item for item in args if not item.startswith("-")]
            show_all = any("a" in flag for flag in flags)
            target = Path(paths[0]) if paths else Path(cwd)
            if not target.exists() and not target.is_symlink():
                fail(f"ls {target}: No such file or directory")
                continue
            if target.is_dir():
                rows = [(entry, entry.name) for entry in
                        sorted(target.iterdir(), key=lambda item: item.name)]
                if show_all:
                    rows = [(target, "."), (target.parent, "..")] + rows
                for item, display in rows:
                    try:
                        print(format_entry(item, display), flush=True)
                    except OSError:
                        pass
            else:
                print(format_entry(target, target.name), flush=True)
            continue
        if command in ("get", "reget"):
            paths = [item for item in args if not item.startswith("-")]
            if not paths:
                fail(f"{command}: missing path")
                continue
            source = Path(paths[0])
            destination = Path(paths[1]) if len(paths) > 1 else Path(source.name)
            try:
                shutil.copy2(source, destination)
            except OSError as error:
                fail(f"{command} {source}: {error}")
            continue
        if command in ("put", "reput"):
            paths = [item for item in args if not item.startswith("-")]
            if not paths:
                fail(f"{command}: missing path")
                continue
            source = Path(paths[0])
            destination = Path(paths[1]) if len(paths) > 1 else Path(source.name)
            try:
                if not source.is_file():
                    raise FileNotFoundError(str(source))
                if not destination.parent.is_dir():
                    raise FileNotFoundError(str(destination.parent))
                shutil.copy2(source, destination)
            except OSError as error:
                fail(f"{command} {destination}: {error}")
            continue
        if command == "rm":
            paths = [item for item in args if not item.startswith("-")]
            if not paths:
                fail("rm: missing path")
                continue
            target = Path(paths[0])
            try:
                if target.is_dir() and not target.is_symlink():
                    raise IsADirectoryError(str(target))
                target.unlink()
            except OSError as error:
                fail(f"rm {target}: {error}")
            continue
        if command == "rmdir":
            paths = [item for item in args if not item.startswith("-")]
            if not paths:
                fail("rmdir: missing path")
                continue
            target = Path(paths[0])
            try:
                target.rmdir()
            except OSError as error:
                fail(f"rmdir {target}: {error}")
            continue
        if command == "rename":
            paths = [item for item in args if not item.startswith("-")]
            if len(paths) < 2:
                fail("rename: missing path")
                continue
            try:
                os.replace(paths[0], paths[1])
            except OSError as error:
                fail(f"rename {paths[0]}: {error}")
            continue
        if command in ("quit", "bye", "exit"):
            break
        fail(f"unknown command {command}")


main()
'''

FAKE_SSH = r'''
import json
import os
import sys


def main():
    log_target = os.environ.get("FAKE_REMOTE_LOG")
    if log_target:
        with open(log_target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"tool": "ssh", "argv": sys.argv[1:]}) + "\n")
    argv = sys.argv[1:]
    value_options = {"-o", "-p", "-i", "-l", "-F", "-J", "-W", "-c", "-m",
                     "-b", "-E", "-e", "-S", "-B", "-D", "-I", "-L", "-R",
                     "-Q", "-O", "-w"}
    index = 0
    target = None
    while index < len(argv):
        arg = argv[index]
        if target is None and arg in value_options and index + 1 < len(argv):
            index += 2
            continue
        if target is None and arg.startswith("-") and arg != "-":
            index += 1
            continue
        if target is None:
            target = arg
            index += 1
            continue
        break
    if target is None or index >= len(argv):
        sys.exit(0)
    command = " ".join(argv[index:])
    os.execvp("/bin/sh", ["sh", "-c", command])


main()
'''

FAKE_SCP = r'''
import json
import os
import shutil
import sys


def main():
    log_target = os.environ.get("FAKE_REMOTE_LOG")
    if log_target:
        with open(log_target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"tool": "scp", "argv": sys.argv[1:]}) + "\n")
    argv = sys.argv[1:]
    value_options = {"-o", "-P", "-i", "-F", "-J", "-c", "-l", "-S", "-T"}
    remaining = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in value_options and index + 1 < len(argv):
            index += 2
            continue
        if arg.startswith("-") and arg != "-":
            index += 1
            continue
        remaining.append(arg)
        index += 1
    if len(remaining) < 2:
        sys.stderr.write("scp: missing operand\n")
        sys.exit(1)

    def local_path(value):
        if ":" in value and not value.startswith("/"):
            return value.split(":", 1)[1]
        return value

    source = local_path(remaining[0])
    destination = local_path(remaining[1])
    try:
        if not os.path.isfile(source):
            raise FileNotFoundError(source)
        parent = os.path.dirname(destination)
        if parent and not os.path.isdir(parent):
            raise FileNotFoundError(parent)
        shutil.copy2(source, destination)
    except OSError as error:
        sys.stderr.write(f"scp: {error}\n")
        sys.exit(1)


main()
'''


def install_fake_openssh(directory: Path) -> Path:
    """Write fake ssh, sftp and scp executables and return their directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, source in (("sftp", FAKE_SFTP), ("ssh", FAKE_SSH), ("scp", FAKE_SCP)):
        path = directory / name
        # The doubles import only the standard library; -S skips site startup.
        path.write_text(f"#!{sys.executable} -S\n{source}", encoding="utf-8")
        path.chmod(0o755)
    return directory


def read_log(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _create_listener():
    import socket

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    return listener


class _FtpHandler(socketserver.StreamRequestHandler):
    def setup(self):
        super().setup()
        self.remote_cwd = "/"
        self.pasv_socket = None
        self.rename_from = None
        self.username = ""

    def finish(self):
        if self.pasv_socket is not None:
            try:
                self.pasv_socket.close()
            except OSError:
                pass
        return super().finish()

    def reply(self, line: str) -> None:
        self.wfile.write((line + "\r\n").encode("utf-8"))
        self.wfile.flush()

    def resolve(self, value: str) -> Path | None:
        value = value.strip().strip('"') or "."
        if value.startswith("/"):
            relative = value.lstrip("/")
        else:
            relative = os.path.join(self.remote_cwd.lstrip("/"), value)
        candidate = (self.server.root / relative).resolve()
        try:
            candidate.relative_to(self.server.root.resolve())
        except ValueError:
            return None
        return candidate

    def accept_data(self):
        if self.pasv_socket is None:
            return None
        self.pasv_socket.settimeout(5)
        try:
            connection, _address = self.pasv_socket.accept()
        except OSError:
            connection = None
        finally:
            try:
                self.pasv_socket.close()
            except OSError:
                pass
            self.pasv_socket = None
        return connection

    def long_listing(self, path: Path) -> list[str]:
        lines = []
        for entry in sorted(path.iterdir(), key=lambda item: item.name):
            info = entry.lstat()
            mode = stat.filemode(info.st_mode)
            name = entry.name
            if stat.S_ISLNK(info.st_mode):
                name = f"{name} -> {os.readlink(entry)}"
            stamp = time.strftime("%b %e %H:%M", time.gmtime(info.st_mtime))
            lines.append(
                f"{mode}    1 user     group    {info.st_size:8d} {stamp} {name}")
        return lines

    def mlsd_line(self, entry: Path) -> str:
        info = entry.lstat()
        if stat.S_ISDIR(info.st_mode):
            kind = "dir"
        elif stat.S_ISLNK(info.st_mode):
            kind = "OS.unix=slink"
        else:
            kind = "file"
        modify = time.strftime("%Y%m%d%H%M%S", time.gmtime(info.st_mtime))
        return f"type={kind};size={info.st_size};modify={modify}; {entry.name}"

    def send_data(self, payload) -> None:
        connection = self.accept_data()
        if connection is None:
            self.reply("425 Can't open data connection")
            return
        try:
            if isinstance(payload, (bytes, bytearray)):
                connection.sendall(bytes(payload))
            else:
                connection.sendall(str(payload).encode("utf-8"))
        finally:
            connection.close()
        self.reply("226 Transfer complete")

    def handle(self):
        self.reply("220 Mariana test FTP ready")
        while True:
            raw = self.rfile.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            command, _, argument = line.partition(" ")
            command = command.upper()
            argument = argument.strip()
            if command == "USER":
                self.username = argument
                self.reply("331 Password required")
            elif command == "PASS":
                if self.server.accepts(self.username, argument):
                    self.reply("230 Logged in")
                else:
                    self.reply("530 Login incorrect")
            elif command == "QUIT":
                self.reply("221 Bye")
                break
            elif command == "NOOP":
                self.reply("200 OK")
            elif command == "TYPE":
                self.reply("200 Type set")
            elif command == "OPTS":
                self.reply("200 MLST OPTS")
            elif command == "PWD":
                self.reply(f'257 "{self.remote_cwd}" is current directory')
            elif command == "CWD":
                target = self.resolve(argument)
                if target is None or not target.is_dir():
                    self.reply("550 No such directory")
                else:
                    relative = target.relative_to(self.server.root.resolve()).as_posix()
                    self.remote_cwd = "/" if relative in ("", ".") else "/" + relative
                    self.reply("250 Directory changed")
            elif command == "PASV":
                if self.pasv_socket is not None:
                    try:
                        self.pasv_socket.close()
                    except OSError:
                        pass
                self.pasv_socket = _create_listener()
                port = self.pasv_socket.getsockname()[1]
                p1, p2 = port // 256, port % 256
                self.reply(f"227 Entering Passive Mode (127,0,0,1,{p1},{p2})")
            elif command == "MLSD":
                target = self.resolve(argument or ".")
                if target is None or not target.is_dir():
                    self.reply("550 No such directory")
                    continue
                self.reply("150 Here comes the directory listing")
                with self.server.lock:
                    lines = "".join(self.mlsd_line(entry) + "\r\n"
                                    for entry in sorted(target.iterdir(),
                                                        key=lambda item: item.name))
                self.send_data(lines)
            elif command == "LIST":
                target = self.resolve(argument or ".")
                if target is None or not target.exists():
                    self.reply("550 No such file or directory")
                    continue
                self.reply("150 Here comes the directory listing")
                with self.server.lock:
                    if target.is_dir():
                        lines = [line + "\r\n" for line in self.long_listing(target)]
                    else:
                        lines = [line + "\r\n" for line in self.long_listing(target.parent)
                                 if line.split()[-1] == target.name]
                self.send_data("".join(lines))
            elif command == "SIZE":
                target = self.resolve(argument)
                if target is None or not target.is_file():
                    self.reply("550 No such file")
                else:
                    self.reply(f"213 {target.stat().st_size}")
            elif command == "MDTM":
                target = self.resolve(argument)
                if target is None or not target.exists():
                    self.reply("550 No such file")
                else:
                    stamp = time.strftime("%Y%m%d%H%M%S", time.gmtime(target.stat().st_mtime))
                    self.reply(f"213 {stamp}")
            elif command == "RETR":
                target = self.resolve(argument)
                if target is None or not target.is_file():
                    self.reply("550 No such file")
                    continue
                self.reply("150 Opening data connection")
                self.send_data(target.read_bytes())
            elif command == "STOR":
                target = self.resolve(argument)
                if target is None or not target.parent.is_dir():
                    self.reply("550 Cannot store there")
                    continue
                self.reply("150 Ok to send data")
                connection = self.accept_data()
                if connection is None:
                    self.reply("425 Can't open data connection")
                    continue
                chunks = []
                try:
                    while True:
                        chunk = connection.recv(65_536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                finally:
                    connection.close()
                with self.server.lock:
                    target.write_bytes(b"".join(chunks))
                self.reply("226 Transfer complete")
            elif command == "DELE":
                target = self.resolve(argument)
                if target is None or not target.is_file():
                    self.reply("550 No such file")
                else:
                    target.unlink()
                    self.reply("250 Deleted")
            elif command == "MKD":
                target = self.resolve(argument)
                if target is None:
                    self.reply("550 Bad path")
                else:
                    try:
                        target.mkdir()
                        self.reply(f'257 "{argument}" created')
                    except OSError:
                        self.reply("550 Could not create directory")
            elif command == "RMD":
                target = self.resolve(argument)
                if target is None:
                    self.reply("550 Bad path")
                else:
                    try:
                        target.rmdir()
                        self.reply("250 Removed")
                    except OSError:
                        self.reply("550 Could not remove directory")
            elif command == "RNFR":
                target = self.resolve(argument)
                if target is None or not target.exists():
                    self.reply("550 No such file")
                else:
                    self.rename_from = target
                    self.reply("350 Ready for RNTO")
            elif command == "RNTO":
                target = self.resolve(argument)
                if target is None or self.rename_from is None:
                    self.reply("550 Bad rename")
                else:
                    try:
                        os.replace(self.rename_from, target)
                        self.reply("250 Renamed")
                    except OSError:
                        self.reply("550 Rename failed")
                    self.rename_from = None
            else:
                self.reply("502 Command not implemented")


class _ThreadedServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class FtpTestServer:
    """A tiny FTP server rooted at ``root`` with optional credentials."""

    def __init__(self, root: Path, username: str | None = "user", password: str = "pass"):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.username = username
        self.password = password
        self.lock = threading.Lock()
        self._server = None
        self._thread = None

    def accepts(self, username: str, password: str) -> bool:
        if self.username is None:
            return True
        return username == self.username and password == self.password

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    def __enter__(self):
        self._server = _ThreadedServer(("127.0.0.1", 0), _FtpHandler)
        self._server.root = self.root
        self._server.lock = self.lock
        self._server.accepts = self.accepts
        self._thread = threading.Thread(
            target=lambda: self._server.serve_forever(poll_interval=0.01),
            name="test-ftp-server", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return False


def fake_openssh(monkeypatch, tmp_path: Path, root: Path | None = None):
    """Install fake OpenSSH clients on PATH and return ``(log_path, bin_dir)``."""
    bin_dir = install_fake_openssh(tmp_path / "fake-bin")
    log_path = tmp_path / "remote-log.jsonl"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_REMOTE_LOG", str(log_path))
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
    return log_path, bin_dir
