"""The Studio HTTP server: transport, static files and request security.

Everything specific to HTTP lives here: parsing, the security checks that keep
other web pages from driving a local Studio, writing JSON / text / server-sent
events, and mapping exceptions to the one error shape.  Behaviour lives in the
services reached through ``api/``.
"""

from __future__ import annotations

import atexit
import ipaddress
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .api import router
from .app import NAME, Studio
from .assets import CONTENT_SECURITY_POLICY, read_asset_entry
from ..browser_runtime import system_chromium
from ..device import pick_device
from .errors import (
    STATUS_CODES,
    BadRequestError,
    ForbiddenError,
    LockedError,
    NotFoundError,
    StudioError,
    TooLargeError,
    UnavailableError,
)
from .http import HARD_BODY_LIMIT, JSON_TYPE, EventStream, Request, Response

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
WILDCARD_HOSTS = frozenset({"", "0.0.0.0", "::"})
WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
MAX_ACTIVE_STREAMS = 64
# StreamRequestHandler leaves the socket unbuffered by default, so every header
# line and the body become separate writes.  Buffering coalesces them and
# TCP_NODELAY removes the ~40 ms Nagle/delayed-ACK stall measured on loopback
# keep-alive connections for small JSON responses.
WRITE_BUFFER_BYTES = 64 * 1024
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
BASE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), display-capture=(self), geolocation=(), "
                         "microphone=(self)",
}


def _is_loopback_host(host: str) -> bool:
    """True for ``localhost`` and every address in the IPv4/IPv6 loopback range."""
    value = str(host or "").strip().lower().strip("[]")
    if value == "localhost":
        return True
    if not value:
        return False  # an empty bind address means every interface, not loopback
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def _require_bind_permission(host: str, allow_remote: bool) -> None:
    """Fail closed when a non-loopback bind was not explicitly requested.

    Studio has no authentication.  Binding a wildcard or LAN address used to be
    possible with only a warning; that turns any local automation server into an
    unauthenticated remote execution surface.  A reverse proxy on loopback keeps
    the supported remote deployment path working.
    """
    if _is_loopback_host(host) or allow_remote:
        return
    if os.environ.get("MARIANA_ALLOW_REMOTE", "").strip().lower() in {"1", "true", "yes"}:
        return
    raise SystemExit(
        f"Refusing to listen on {host!r}: Studio has no authentication. "
        "Keep the default loopback bind and put an authenticating reverse proxy in "
        "front, or pass --allow-remote (or MARIANA_ALLOW_REMOTE=1) if you accept "
        "that every device which can reach this port can run jobs and agents."
    )


def _hostname(authority: str) -> str:
    """The host part of ``host:port``, ``[v6]:port`` or a bare host."""
    authority = authority.strip().lower()
    if authority.startswith("["):
        return authority[1:authority.find("]")] if "]" in authority else authority
    return authority.rsplit(":", 1)[0] if authority.count(":") == 1 else authority


def _route_label(handler) -> str:
    """A low-cardinality telemetry label for one API handler."""
    module = getattr(handler, "__module__", "api").rsplit(".", 1)[-1]
    name = getattr(handler, "__name__", "handler")
    return f"{module}.{name}"[:80]


def make_handler(app: Studio, bind_host: str):
    allowed_hosts = LOOPBACK_HOSTS | {bind_host.lower()}
    exposed = bind_host in WILDCARD_HOSTS  # the user chose to listen on every interface

    class Handler(BaseHTTPRequestHandler):
        server_version = "MarianaStudio"
        sys_version = ""
        # Keep-alive amortises the connection setup across the many small
        # scripts and stylesheets the page loads.
        protocol_version = "HTTP/1.1"
        # Coalesce status line, headers and body, and send small responses at
        # once instead of waiting for a delayed ACK (see WRITE_BUFFER_BYTES).
        wbufsize = WRITE_BUFFER_BYTES
        disable_nagle_algorithm = True

        # -- security ----------------------------------------------------
        def _check_origin(self, method: str) -> None:
            """Refuse requests another web page could have triggered.

            A page on any site can make the browser send requests to
            ``127.0.0.1``.  Requiring a loopback ``Host`` defeats DNS rebinding;
            requiring a same-origin ``Origin`` and a JSON body on writes defeats
            cross-site request forgery (a JSON content type forces a preflight
            that this server never approves).
            """
            host = self.headers.get("Host")
            if host and not exposed and _hostname(host) not in allowed_hosts:
                raise ForbiddenError(
                    "This Studio only answers requests addressed to localhost"
                )
            origin = self.headers.get("Origin")
            if origin and origin != "null":
                parsed = urlparse(origin)
                if not host or parsed.netloc.lower() != host.lower():
                    raise ForbiddenError("Cross-origin requests are not allowed")
            elif origin == "null" and method in WRITE_METHODS:
                raise ForbiddenError("Cross-origin requests are not allowed")
            if method in WRITE_METHODS:
                if self.headers.get("Sec-Fetch-Site", "same-origin") == "cross-site":
                    raise ForbiddenError("Cross-origin requests are not allowed")
                length = self.headers.get("Content-Length")
                content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if length not in (None, "0") and content_type != "application/json":
                    raise BadRequestError("Send JSON with Content-Type: application/json")

        # -- reading -----------------------------------------------------
        def _read_body(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                raise BadRequestError("Invalid content length") from None
            if length < 0:
                raise BadRequestError("Invalid content length")
            if length > HARD_BODY_LIMIT:
                raise TooLargeError("Request is too large")
            return self.rfile.read(length) if length else b""

        # -- writing -----------------------------------------------------
        def _base_headers(self) -> dict:
            """Security and correlation headers shared by every response."""
            request_id = getattr(self, "_request_id", "") or uuid.uuid4().hex[:16]
            return {**BASE_HEADERS, "X-Request-ID": request_id}

        def _send(self, status: int, body: bytes, content_type: str, headers: dict | None = None):
            self._response_status = status
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in {**self._base_headers(), **(headers or {})}.items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_error(self, error: StudioError) -> None:
            if error.status == 500:
                # Exception text can contain paths, prompts or credentials. The
                # operator gets the traceback on stderr; the browser gets a
                # stable message plus the correlation id needed to find it.
                payload_value = {
                    "error": ("Studio hit an internal error. Retry the request; if it keeps "
                              "happening, check the server log with the request id in this "
                              "response."),
                    "code": error.code,
                    "detail": {"request_id": getattr(self, "_request_id", "")},
                }
            else:
                payload_value = error.payload()
            payload = json.dumps(payload_value, ensure_ascii=False).encode("utf-8")
            self.close_connection = True
            self._send(error.status, payload, JSON_TYPE,
                       {"Cache-Control": "no-store", "Connection": "close"})

        def _send_not_modified(self, content_type: str, headers: dict) -> None:
            """A bodyless 304 that still carries the validators a client needs."""
            self._response_status = 304
            self.send_response(304)
            self.send_header("Content-Type", content_type)
            for name, value in {**self._base_headers(), **headers}.items():
                self.send_header(name, value)
            self.end_headers()

        @staticmethod
        def _etag_matches(header: str | None, etag: str) -> bool:
            if not header:
                return False
            values = [value.strip() for value in header.split(",")]
            if "*" in values:
                return True
            wanted = etag.removeprefix("W/")
            return any(value.removeprefix("W/") == wanted for value in values)

        def _send_stream(self, stream: EventStream) -> None:
            if app.telemetry.active_streams() >= MAX_ACTIVE_STREAMS:
                raise UnavailableError(
                    "Too many live Studio streams are open; close another tab and retry.")
            self._response_status = 200
            self._streamed = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.close_connection = True
            for name, value in self._base_headers().items():
                self.send_header(name, value)
            self.end_headers()
            events = iter(stream.events)
            app.telemetry.stream_started()
            try:
                for event in events:
                    if event is None:
                        chunk = ": keep-alive\n\n"
                    elif isinstance(event, str):
                        chunk = f"data: {event}\n\n"
                    else:
                        chunk = f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                    self.wfile.write(chunk.encode("utf-8", "replace"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass  # the client went away; stop producing
            finally:
                try:
                    close = getattr(events, "close", None)
                    if close:
                        close()
                finally:
                    app.telemetry.stream_finished()

        # -- access control ---------------------------------------------
        def _check_access(self, method: str, path: str) -> None:
            """Enforce the optional user access control policy for API routes.

            Static files stay public so the page can render its sign-in screen;
            every API route except the auth handshake and the health probe needs
            a live session.  When access control is off this is a no-op.
            """
            service = getattr(app, "auth", None)
            if service is None or not service.enabled:
                return
            if service.is_public(path, method):
                return
            token = service.token_from(self.headers)
            _, denial = service.inspect(token, path, method)
            if not denial:
                return
            if denial == "login":
                raise StudioError(
                    "Sign in to continue. Studio is locked by its access-control policy.",
                    status=401, code="unauthorized")
            if denial == "locked":
                raise LockedError(
                    "Studio is locked. Unlock it from the lock screen with your account "
                    "password; running jobs and streams keep working.")
            if denial == "admin":
                raise StudioError(
                    "Only an administrator can change Studio settings and accounts.",
                    status=403, code="admin_required")
            raise StudioError(
                "Sign in to continue. Studio is locked by its access-control policy.",
                status=401, code="unauthorized")

        # -- dispatch ----------------------------------------------------
        def _handle(self, method: str) -> None:
            started = time.monotonic()
            self._response_status: int | None = None
            self._streamed = False
            incoming = self.headers.get("X-Request-ID") or ""
            self._request_id = (incoming if _REQUEST_ID.fullmatch(incoming)
                                else uuid.uuid4().hex[:16])
            app.telemetry.request_started()
            route = "unmatched"
            try:
                self._check_origin(method)
                path = urlparse(self.path).path
                if method in {"GET", "HEAD"} and not path.startswith(("/api/", "/v1/")):
                    route = "static"
                    asset = read_asset_entry(path)
                    if asset is None:
                        raise NotFoundError("Not found")
                    headers = {
                        "Cache-Control": "no-cache",
                        "ETag": asset.etag,
                        "Last-Modified": formatdate(asset.modified, usegmt=True),
                        "Vary": "Accept-Encoding",
                    }
                    if asset.content_type.startswith("text/html"):
                        headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
                    if self._etag_matches(self.headers.get("If-None-Match"), asset.etag):
                        return self._send_not_modified(asset.content_type, headers)
                    compressed = (asset.gzip is not None
                                  and "gzip" in (self.headers.get("Accept-Encoding") or "").lower())
                    if compressed:
                        headers["Content-Encoding"] = "gzip"
                    return self._send(200, asset.gzip if compressed else asset.body,
                                      asset.content_type, headers)
                self._check_access(method, path)
                handler, params = router.resolve("GET" if method == "HEAD" else method, path)
                route = _route_label(handler)
                request = Request(method, self.path, self.headers, self._read_body(), params)
                result = handler(app, request)
                if isinstance(result, EventStream):
                    return self._send_stream(result)
                if not isinstance(result, Response):
                    result = Response.json(result)
                headers = {"Cache-Control": "no-store", **result.headers}
                if result.content_type.startswith("text/"):
                    headers.setdefault("Content-Security-Policy", "default-src 'none'")
                self._send(result.status, result.body, result.content_type, headers)
            except StudioError as error:
                self._send_error(error)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except (ValueError, OSError) as error:
                # Services signal bad input with ValueError; unreadable paths raise OSError.
                self._send_error(BadRequestError(str(error) or type(error).__name__))
            except Exception as error:  # noqa: BLE001 - last resort; never leak a traceback
                print(f"[{self._request_id}] {method} {route} failed", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                self._send_error(StudioError(
                    f"Internal error: {type(error).__name__}: {error}",
                    status=500, code=STATUS_CODES[500],
                ))
            finally:
                app.telemetry.request_finished(
                    route, method, self._response_status or 200,
                    time.monotonic() - started, streamed=self._streamed,
                )

        # -- connection lifecycle ----------------------------------------
        def handle_one_request(self):  # noqa: N802 - http.server naming
            """Contain a client that disconnects while buffered bytes flush.

            ``_handle`` catches broken pipes raised during dispatch, but with a
            buffered ``wfile`` the final flush happens in this base method,
            outside that try block.  Treat it as a closed connection instead of
            letting socketserver print a traceback for every closed tab.
            """
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def finish(self) -> None:
            try:
                super().finish()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            finally:
                # A failed buffered close may leave the read side open.
                for stream in (self.wfile, self.rfile):
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass

        def do_GET(self):  # noqa: N802 - http.server naming
            self._handle("GET")

        def do_HEAD(self):  # noqa: N802
            self._handle("HEAD")

        def do_POST(self):  # noqa: N802
            self._handle("POST")

        def do_PUT(self):  # noqa: N802
            self._handle("PUT")

        def do_PATCH(self):  # noqa: N802
            self._handle("PATCH")

        def do_DELETE(self):  # noqa: N802
            self._handle("DELETE")

        def do_OPTIONS(self):  # noqa: N802
            # No CORS: a preflight is never approved, so cross-origin writes cannot proceed.
            self._send_error(ForbiddenError("Cross-origin requests are not allowed"))

        def log_message(self, format, *args):  # noqa: A002 - http.server signature
            return

    return Handler


class StudioServer(ThreadingHTTPServer):
    """A threading HTTP server that owns a :class:`Studio` application."""

    daemon_threads = True
    allow_reuse_address = True
    # The browser opens several parallel connections for one page load; the
    # socketserver default of 5 is too shallow to accept them without retries.
    request_queue_size = 128

    def __init__(self, address, app: Studio):
        self.app = app
        super().__init__(address, make_handler(app, address[0]))
        app.port = self.server_address[1]
        # Short names kept for callers and tests that reach into the services.
        self.manager = app.training
        self.gateway = app.gateway
        self.agents = app.agents

    def server_close(self):
        try:
            self.app.close()
        finally:
            super().server_close()


def make_server(host: str = "127.0.0.1", port: int = 8765, root=None,
               allow_remote: bool = False) -> StudioServer:
    """Create (but do not start) a Studio server rooted at ``root``.

    A non-loopback bind requires ``allow_remote`` or ``MARIANA_ALLOW_REMOTE=1``;
    the default fails closed because Studio has no authentication.
    """
    _require_bind_permission(host, allow_remote)
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    return StudioServer((host, port), Studio(root))


def _warm_start(app: Studio) -> None:
    """Resolve CUDA and scan model sources before the browser asks for them.

    The first ``/api/state`` would otherwise initialise CUDA, and the first
    ``/api/models`` would probe local servers and model folders.  Both are
    read-only and safe to run beside the accept loop; a failure only leaves the
    first request to do the work itself.
    """
    try:
        pick_device("auto")
        app.monitor.snapshot()
    except Exception:  # noqa: BLE001 - warmup is best effort
        pass
    try:
        app.gateway.catalog()
    except Exception:  # noqa: BLE001 - a broken source must not affect boot
        pass


def _resume_interrupted(app: Studio) -> None:
    """Continue autonomous conversations left running by a previous Studio process."""
    try:
        app.ide.resume_interrupted()
    except Exception:  # noqa: BLE001 - a resume failure must not stop the server
        pass


def _check_dependencies(app: Studio) -> None:
    """Check optional requirement groups on every start and install what is missing.

    The frontend opens the installer panel automatically too.  This server-side
    check covers headless starts and starts one pip job before the page loads;
    a platform-rejected package or an externally managed Python is reported
    with guidance instead of being retried on every start.
    """
    try:
        result = app.dependencies.startup_check()
    except Exception:  # noqa: BLE001 - dependency checks must not stop the server
        return
    if result.get("started"):
        print(f"{NAME}: installing missing Python requirement groups in the background "
              f"({', '.join(result.get('missing') or [])}).")
    elif result.get("missing") and not result.get("can_install", True):
        hint = str((result.get("environment") or {}).get("hint") or "").strip()
        if hint:
            print(f"{NAME}: optional Python dependencies are missing. {hint}")


def _open_studio_window(url: str) -> None:
    """Open Studio as a standalone app window, falling back to a browser tab.

    Chrome, Chromium and Edge accept ``--app=URL`` and draw a chromeless window
    titled by the PWA manifest instead of a tab. The launcher is detached so
    Studio keeps owning its own process and shutdown path.
    """
    binary = system_chromium()
    if binary:
        options: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name != "nt":
            options["start_new_session"] = True
        try:
            subprocess.Popen([binary, f"--app={url}"], **options)  # noqa: S603
        except OSError:
            pass
        else:
            return
    webbrowser.open(url)


def run(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True,
        allow_remote: bool = False, root: str | Path | None = None) -> None:
    """Serve Studio until interrupted, releasing models and runtimes on every exit path."""
    server = make_server(host, port, root=root, allow_remote=allow_remote)
    server.app.updates.start()  # automatic release check after boot; never blocks
    threading.Thread(target=_check_dependencies, args=(server.app,),
                     name="studio-dependencies", daemon=True).start()
    threading.Thread(target=_warm_start, args=(server.app,),
                     name="studio-warmup", daemon=True).start()
    threading.Thread(target=_resume_interrupted, args=(server.app,),
                     name="studio-resume", daemon=True).start()
    url = f"http://{host if host not in WILDCARD_HOSTS else '127.0.0.1'}:{server.server_address[1]}"
    print(f"{NAME}: {url}")
    if not _is_loopback_host(host):
        print("Warning: listening on a non-loopback interface. Studio has no authentication; "
              "anyone who can reach this port can run training jobs, agents and optional shell "
              "commands. Put it behind an authenticating reverse proxy or a trusted network.")
    print("Press Ctrl+C to stop.")
    if open_browser:
        opener = threading.Timer(0.5, lambda: _open_studio_window(url))
        opener.daemon = True
        opener.start()

    stopping = threading.Event()

    def request_stop(*_args) -> None:
        if stopping.is_set():
            return
        stopping.set()
        # shutdown() waits for serve_forever(), so it must run outside this thread.
        threading.Thread(target=server.shutdown, name="studio-shutdown", daemon=True).start()

    previous: dict[int, object] = {}
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            previous[number] = signal.signal(number, request_stop)
        except (ValueError, OSError):
            pass  # not running in the main thread
    # Covers interpreter exits that bypass serve_forever's finally block.
    close_server = server.server_close
    atexit.register(close_server)
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        atexit.unregister(close_server)
        for number, handler in previous.items():
            try:
                signal.signal(number, handler)
            except (ValueError, OSError, TypeError):
                pass
        server.shutdown()
        server.server_close()
