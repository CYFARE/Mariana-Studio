"""Check GitHub releases and update the git checkout that runs Studio.

Studio never blocks a request on GitHub or on git: checks and updates run on
daemon threads, and the update itself is a normal :class:`~.jobs.Job` so the
job centre streams its output.  A completed update asks for a restart whenever
the checkout's version changed, because the running process still holds the
previous code.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

from .. import __version__
from ..update import (
    GIT_ENVIRONMENT,
    RELEASES_URL,
    UpdateError,
    apply_packaged_update,
    apply_update,
    check_for_update,
    fetch_latest_release,
    git_available,
    install_details,
    is_git_checkout,
    is_newer,
    local_version,
    packaged_preflight,
    preflight_update,
    relaunch_process,
)
from .errors import BadRequestError, ConflictError, UnavailableError

CACHE_SECONDS = 600.0
MIN_RETRY_SECONDS = 120.0
MAX_RETRY_SECONDS = 3600.0
DEFAULT_INTERVAL_HOURS = 6.0
MAX_INTERVAL_HOURS = 168.0


def _restart_disabled() -> bool:
    return os.environ.get("MARIANA_NO_RESTART", "").strip().lower() in {
        "1", "true", "yes", "on"}


def _restart_arguments() -> list[str]:
    """The argv that reruns this Studio process.

    ``python -m mariana studio`` leaves ``.../mariana/__main__.py`` in
    ``sys.argv[0]``.  Running that file directly breaks its relative imports,
    so a runpy start is restored as ``-m mariana`` instead.
    """
    script = Path(sys.argv[0]) if sys.argv else Path()
    if script.name == "__main__.py" and script.parent.name == "mariana":
        return [sys.executable, "-m", "mariana", *sys.argv[1:]]
    return [sys.executable, *sys.argv]


class UpdateService:
    """Cached release status plus one background git update job at a time."""

    def __init__(self, root: Path, registry, settings):
        self.root = Path(root).resolve()
        self.registry = registry
        self.settings = settings
        self.fetch = fetch_latest_release
        self.run_git = None  # optional runner override; None uses subprocess
        self._lock = threading.RLock()
        self._result: dict | None = None
        self._checked_at = 0.0
        self._thread: threading.Thread | None = None
        self._restart_required = False
        self._installed_version: str | None = None
        self._closed = False
        self._failures = 0
        self._retry_at = 0.0
        self._stop = threading.Event()
        self._timer: threading.Thread | None = None

    # -- checks ----------------------------------------------------------
    def start(self) -> None:
        """Run the automatic check now and keep re-checking on a bounded interval."""
        if self._auto_check():
            self.start_check()
        with self._lock:
            if self._closed or self._timer is not None:
                return
            self._timer = threading.Thread(
                target=self._auto_loop, name="studio-update-timer", daemon=True,
            )
            self._timer.start()

    def _interval(self) -> float:
        try:
            hours = float((self.settings() or {}).get(
                "update_check_hours", DEFAULT_INTERVAL_HOURS))
        except Exception:  # noqa: BLE001 - a settings failure must not stop the timer
            hours = DEFAULT_INTERVAL_HOURS
        return max(3600.0, min(MAX_INTERVAL_HOURS, hours) * 3600.0)

    def _next_wait(self) -> float:
        """Seconds until the next automatic check, honouring a failure backoff."""
        wait = self._interval()
        with self._lock:
            retry = self._retry_at - time.monotonic()
        if retry <= 0:
            return wait
        return min(wait, max(1.0, retry))

    def _auto_loop(self) -> None:
        while not self._stop.wait(self._next_wait()):
            if self._closed or not self._auto_check():
                continue
            try:
                self.start_check()
            except Exception:  # noqa: BLE001 - the next interval retries
                continue

    def _auto_check(self) -> bool:
        try:
            return bool(self.settings().get("check_for_updates", True))
        except Exception:  # noqa: BLE001 - a settings failure must not block the check
            return True

    def _cache_fresh(self) -> bool:
        # A failed check is never "fresh": its retry window is the backoff below,
        # not the normal cache lifetime, so the timer can try again after it.
        if self._result is None or self._result.get("error"):
            return False
        return time.monotonic() - self._checked_at < CACHE_SECONDS

    def start_check(self, force: bool = False) -> bool:
        """Start one background check; return whether a thread was started."""
        with self._lock:
            if self._closed:
                return False
            if self._thread is not None and self._thread.is_alive():
                return False
            if not force and time.monotonic() < self._retry_at:
                return False
            if not force and self._cache_fresh():
                return False
            self._thread = threading.Thread(
                target=self._check, name="studio-update-check", daemon=True,
            )
            self._thread.start()
            return True

    def _check(self) -> dict:
        try:
            result = check_for_update(self.root, fetch=self.fetch)
            if self._installed_version:
                latest = result.get("latest_version")
                result["local_version"] = self._installed_version
                result["update_available"] = bool(
                    latest and is_newer(latest, self._installed_version))
            details = install_details()
            try:
                if details["format"] == "checkout":
                    result["preflight"] = preflight_update(self.root, runner=self.run_git)
                else:
                    result["preflight"] = packaged_preflight(
                        result.get("release"), details=details)
            except Exception as error:  # noqa: BLE001 - a preflight must not fail the check
                result["preflight"] = {
                    "checkout": details["format"] == "checkout",
                    "format": details["format"],
                    "ok": False, "reasons": [str(error)],
                }
            with self._lock:
                if result.get("error"):
                    self._failures += 1
                    delay = min(MAX_RETRY_SECONDS,
                                MIN_RETRY_SECONDS * (2 ** (self._failures - 1)))
                    self._retry_at = time.monotonic() + delay
                    result["retry_in"] = delay
                else:
                    self._failures = 0
                    self._retry_at = 0.0
        except Exception as error:  # noqa: BLE001 - a failed check must settle visibly
            with self._lock:
                self._failures += 1
                delay = min(MAX_RETRY_SECONDS,
                            MIN_RETRY_SECONDS * (2 ** (self._failures - 1)))
                self._retry_at = time.monotonic() + delay
            result = {
                "local_version": local_version(self.root), "latest_version": None,
                "update_available": False, "release": None, "checked_at": time.time(),
                "error": f"Could not check for updates: {error}", "ok": False,
                "retry_in": delay,
            }
        with self._lock:
            self._result = result
            self._checked_at = time.monotonic()
        return result

    def status(self) -> dict:
        """The cached result, local git facts and the latest update job."""
        auto = self._auto_check()
        with self._lock:
            unchecked = self._result is None and not self._closed
        if unchecked and auto:
            self.start_check()
        with self._lock:
            result = self._result
            checking = bool(self._thread is not None and self._thread.is_alive())
            retry_in = max(0.0, self._retry_at - time.monotonic())

        local = self._current_version()
        details = install_details()
        latest_job = max(
            (job for job in self.registry.list() if job.get("kind") == "update"),
            key=lambda item: item.get("created") or 0, default=None,
        )
        packaged = details["format"] != "checkout"
        restart_command = (" ".join(details["launcher"]) if packaged
                           else " ".join(_restart_arguments()))
        return {
            "local_version": local,
            "running_version": __version__,
            "latest_version": (result or {}).get("latest_version"),
            "update_available": bool(result and result.get("update_available")),
            "release": (result or {}).get("release"),
            "preflight": (result or {}).get("preflight"),
            "checked_at": (result or {}).get("checked_at"),
            "error": (result or {}).get("error"),
            "retry_in": round(retry_in, 1),
            "checking": checking,
            "auto_check": auto,
            "restart_required": self._restart_required or local != __version__,
            "restart_command": restart_command,
            "git": {"available": git_available(), "checkout": is_git_checkout(self.root)},
            "install": {
                "format": details["format"],
                "can_self_update": details["can_self_update"],
                "reasons": details["reasons"],
                "target": details["target"],
                "launcher": details["launcher"],
            },
            "releases_url": RELEASES_URL,
            "job": latest_job,
        }

    def _current_version(self) -> str:
        return self._installed_version or local_version(self.root)

    # -- update ----------------------------------------------------------
    def apply(self) -> dict:
        """Start the update job for this install format (or return the running one)."""
        current = self._current_version()
        with self._lock:
            if self._closed:
                raise ConflictError("Studio is shutting down; start it again by hand")
            if self._thread is not None and self._thread.is_alive():
                raise ConflictError("An update check is still running; try again once it finishes")
            active = self.registry.active("update")
            if active:
                return {"job": active[0], "started": False}
            result = self._result
            if result is None:
                raise ConflictError("Studio has not checked for updates yet; check for updates first")
            if result.get("error"):
                raise ConflictError("The last update check failed; fix the connection and check again")
            if not result.get("update_available"):
                raise ConflictError(f"Mariana Studio {current} is already up to date")

        details = install_details()
        if details["format"] == "checkout":
            return self._apply_checkout()

        # The packaged preflight touches the filesystem; keep it outside the
        # manager lock so a status request never waits for it.
        plan = packaged_preflight((self._result or {}).get("release"), details=details)
        if not plan.get("ok"):
            reasons = ", ".join(plan.get("reasons") or ["this build cannot update in place"])
            raise ConflictError(
                f"This {details['format']} build cannot update automatically: {reasons}.")

        with self._lock:
            if self._closed:
                raise ConflictError("Studio is shutting down; start it again by hand")
            if self._thread is not None and self._thread.is_alive():
                raise ConflictError(
                    "An update check started while preparing the update; try again once it finishes")
            active = self.registry.active("update")
            if active:
                return {"job": active[0], "started": False}
            result = self._result
            if result is None or not result.get("update_available"):
                raise ConflictError(
                    "The update status changed while preparing the job; check for updates again")
            release = result.get("release") or {}
            job = self.registry.create("update", "Update Mariana Studio", meta={
                "from": result.get("local_version"),
                "to": result.get("latest_version"),
                "tag": release.get("tag"),
                "view": "models",
                "format": details["format"],
                "asset": plan.get("asset"),
            })
            self.registry.start(
                job, lambda current_job: self._apply_packaged_job(
                    current_job, release, plan))
        return {"job": job.snapshot(), "started": True}

    def _apply_checkout(self) -> dict:
        """Start the git fast-forward job after a local preflight."""
        if not is_git_checkout(self.root):
            raise BadRequestError(
                f"This copy is not a git checkout; download the new release from {RELEASES_URL}"
            )
        if self.run_git is None and not git_available():
            raise UnavailableError(
                "git is not installed; install git and try again, or download the new release"
            )
        preflight = preflight_update(self.root, runner=self.run_git)
        if not preflight.get("ok"):
            reasons = ", ".join(preflight.get("reasons") or ["the checkout is not ready"])
            hint = (" Switch from a detached HEAD to a branch (git switch main), then try again."
                   if preflight.get("detached") else "")
            raise ConflictError(f"The checkout cannot be updated: {reasons}.{hint}")

        with self._lock:
            if self._closed:
                raise ConflictError("Studio is shutting down; start it again by hand")
            if self._thread is not None and self._thread.is_alive():
                raise ConflictError(
                    "An update check started while preparing the update; try again once it finishes")
            active = self.registry.active("update")
            if active:
                return {"job": active[0], "started": False}
            result = self._result
            if result is None or not result.get("update_available"):
                raise ConflictError(
                    "The update status changed while preparing the job; check for updates again")
            release = result.get("release") or {}
            job = self.registry.create("update", "Update Mariana Studio", meta={
                "from": result.get("local_version"),
                "to": result.get("latest_version"),
                "tag": release.get("tag"),
                "view": "models",
                "format": "checkout",
            })
            self.registry.start(job, self._apply_job)
        return {"job": job.snapshot(), "started": True}

    def _apply_job(self, job) -> dict:
        def run(command: list[str], on_line=None) -> tuple[int, str]:
            lines: list[str] = []

            def collect(line: str) -> None:
                text = str(line).rstrip()
                if text:
                    lines.append(text)
                if on_line:
                    on_line(text)

            # Restoring the user's stashed work is a cleanup step: it must still
            # run after a cancel request terminated the update itself.
            restoring = command[:3] == ["git", "stash", "pop"]
            code = self.registry.run_process(
                job, command, cwd=self.root,
                env=GIT_ENVIRONMENT,
                on_line=collect,
                check_cancel=not restoring,
            )
            return code, "\n".join(lines)

        def step(index: int, label: str) -> None:
            job.update(stage=label, current=max(0, index - 1), total=3, unit="step")

        try:
            outcome = apply_update(self.root, runner=self.run_git or run, on_step=step)
        except UpdateError as error:
            if job.cancel_requested:
                # The job registry records a cancelled job without its error, so
                # keep the cleanup failure (for example a failed stash restore) in
                # the log where the user can still find it.
                job.log(f"WARNING: {error}")
            raise RuntimeError(str(error)) from None

        with self._lock:
            self._result = None
            self._checked_at = 0.0
            # A later no-op update must not erase a restart that an earlier
            # update already required but the user has not performed yet.
            self._restart_required = self._restart_required or bool(outcome.get("updated"))
        warning = str(outcome.get("warning") or "").strip()
        if outcome.get("updated"):
            outcome["auto_restart"] = not _restart_disabled()
            stage = "Update installed — restart Studio"
            if warning:
                stage = "Update installed — local changes kept in git stash"
        else:
            stage = "Already up to date"
            if warning:
                stage = "Already up to date — local changes kept in git stash"
        job.update(stage=stage, current=3, total=3, unit="step")
        if warning:
            job.update(warning=warning)
        return outcome

    def _apply_packaged_job(self, job, release: dict, plan: dict) -> dict:
        """Download and install the release asset inside one background job."""
        def step(index: int, label: str) -> None:
            job.update(stage=label, current=max(0, index - 1), total=3, unit="step")

        def progress(downloaded: int, total: int | None) -> None:
            if total:
                job.update(current=downloaded, total=total, unit="bytes")
            else:
                job.update(stage=f"Downloading… {downloaded / 1_048_576:.1f} MiB")

        try:
            outcome = apply_packaged_update(
                self.root, release, plan=plan, work_directory=self.root,
                on_line=lambda line: job.log(str(line).rstrip()),
                on_step=step, on_progress=progress,
                check_cancel=lambda: job.cancel_requested)
        except UpdateError as error:
            if job.cancel_requested:
                job.log(f"WARNING: {error}")
            raise RuntimeError(str(error)) from None

        with self._lock:
            self._result = None
            self._checked_at = 0.0
            self._restart_required = self._restart_required or bool(outcome.get("updated"))
            if outcome.get("updated") and str(outcome.get("version") or "").strip():
                self._installed_version = str(outcome["version"]).strip()
        warning = str(outcome.get("warning") or "").strip()
        if outcome.get("updated"):
            outcome["auto_restart"] = not _restart_disabled()
            stage = "Update installed — restart Studio"
        else:
            stage = "Already up to date"
        job.update(stage=stage, current=3, total=3, unit="step")
        if warning:
            job.update(warning=warning)
        return outcome

    # -- lifecycle -------------------------------------------------------
    def restart(self) -> dict:
        """Replace the running Studio process with a fresh one.

        The response is sent before the process image is replaced, so the
        browser can show its reconnect notice.  A checkout reuses ``sys.argv``;
        a packaged build relaunches its outer AppImage, binary, Flatpak, app
        bundle or executable with the launcher arguments recorded at startup.
        """
        if _restart_disabled():
            raise ConflictError(
                "Restart is disabled in this environment (MARIANA_NO_RESTART=1); "
                "stop and start Studio by hand.")
        with self._lock:
            if self._closed:
                raise ConflictError("Studio is shutting down; start it again by hand")
        details = install_details()
        if details["format"] == "checkout":
            command = _restart_arguments()
            thread = threading.Thread(
                target=self._restart_process, name="studio-restart", daemon=True)
        else:
            if not details["launcher"]:
                reasons = "; ".join(details["reasons"] or []) or "the launcher command is unknown"
                raise ConflictError(
                    f"Cannot restart this build automatically: {reasons}. "
                    "Start mstudio again by hand.")
            command = list(details["launcher"])
            thread = threading.Thread(
                target=self._restart_packaged_process,
                args=(command, details["format"]),
                name="studio-restart", daemon=True)
        thread.start()
        return {"restarting": True, "command": " ".join(command)}

    def _restart_process(self) -> None:
        time.sleep(0.8)  # let the HTTP response and its SSE close reach the browser
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001 - flushing must not block the restart
            pass
        os.execv(sys.executable, _restart_arguments())

    def _restart_packaged_process(self, command: list[str], install_format: str) -> None:
        time.sleep(0.8)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001 - flushing must not block the restart
            pass
        try:
            relaunch_process(command, install_format)
        except (UpdateError, OSError) as error:
            print(f"studio: could not restart Mariana Studio: {error}",
                  file=sys.stderr, flush=True)

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop.set()
