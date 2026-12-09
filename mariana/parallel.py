"""Lane-aware, order-preserving parallelism for pure-Python work.

Mariana ships two interpreter lanes.  On a verified free-threaded CPython
(``.venv-nogil``) CPU-bound Python runs in threads, so every core can execute
bytecode at once and the workers share the process's caches.  On the standard
GIL build the same work uses a process pool, because threads would serialise.
I/O-bound work always stays on threads: the operating system releases the GIL
while a read or write waits, so processes would only add start-up and copy
costs.

Callers pass a module-level function and plain data.  :func:`map_ordered`
preserves input order, stays serial for batches too small to amortise a pool,
and falls back to threads when a function cannot be pickled.  Set
``MARIANA_PARALLEL=off`` to force serial execution, or ``threads``/``processes``
to pin a lane while benchmarking.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import TypeVar

from .runtime import free_threaded, gil_enabled

T = TypeVar("T")
R = TypeVar("R")

PARALLEL_ENV = "MARIANA_PARALLEL"
DEFAULT_MAX_WORKERS = 16
THREAD_MIN_ITEMS = 8
PROCESS_MIN_ITEMS = 64
_SERIAL_NAMES = frozenset({"", "0", "false", "no", "off", "serial", "none"})
_THREAD_NAMES = frozenset({"thread", "threads"})
_PROCESS_NAMES = frozenset({"process", "processes", "multiprocessing", "mp"})


def available_cpus() -> int:
    """Usable logical CPUs, honouring the process affinity mask where present."""
    try:
        affinity = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return max(1, int(os.cpu_count() or 1))
    return max(1, len(affinity))


def worker_count(workers: int | None = None, *, limit: int = DEFAULT_MAX_WORKERS) -> int:
    """The bounded worker count for one call."""
    if workers is not None:
        return max(1, min(int(workers), available_cpus()))
    return max(1, min(available_cpus(), max(1, int(limit))))


def parallel_mode(cpu_bound: bool = True) -> str:
    """Resolve ``serial``, ``threads`` or ``processes`` for this interpreter.

    ``MARIANA_PARALLEL`` wins when set.  Otherwise CPU-bound work uses threads
    only when the interpreter is genuinely free-threaded; a free-threaded build
    started with ``PYTHON_GIL=1`` falls back to processes like the GIL build.
    """
    choice = os.environ.get(PARALLEL_ENV, "auto").strip().lower()
    if choice in _SERIAL_NAMES:
        return "serial"
    if choice in _THREAD_NAMES:
        return "threads"
    if choice in _PROCESS_NAMES:
        return "processes"
    if not cpu_bound:
        return "threads"
    return "threads" if free_threaded() and not gil_enabled() else "processes"


def _picklable(value: object) -> bool:
    try:
        pickle.dumps(value)
    except (AttributeError, pickle.PicklingError, TypeError):
        return False
    return True


def _process_context() -> multiprocessing.context.BaseContext | None:
    """A context that is safe to start from the Studio server's worker threads.

    Forkserver/spawn import the parent's ``__main__`` by path.  A stdin REPL,
    ``python -c`` and a frozen application have no importable path, so the
    caller falls back to threads instead of emitting a child traceback.
    """
    main_file = getattr(sys.modules.get("__main__"), "__file__", "") or ""
    if not main_file or main_file.startswith("<") or not os.path.isfile(main_file):
        return None
    method = "spawn" if os.name == "nt" or sys.platform == "darwin" else "forkserver"
    try:
        return multiprocessing.get_context(method)
    except ValueError:  # a stripped-down build without the preferred starter
        return multiprocessing.get_context()


def _thread_map(function: Callable[[T], R], values: list[T], workers: int) -> list[R]:
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mariana-par") as pool:
        return list(pool.map(function, values))


def map_ordered(
    function: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int | None = None,
    cpu_bound: bool = True,
    min_items: int | None = None,
) -> list[R]:
    """Apply ``function`` to every item, preserving input order.

    ``cpu_bound`` selects the lane: threads on a free-threaded interpreter for
    CPU work, processes on the GIL build, and always threads for I/O.  Batches
    below ``min_items`` run serially because pool start-up would dominate.
    """
    values = list(items)
    if not values:
        return []
    mode = parallel_mode(cpu_bound)
    if mode == "serial":
        return [function(value) for value in values]
    count = worker_count(workers)
    if count < 2:
        return [function(value) for value in values]
    if min_items is None:
        threshold = THREAD_MIN_ITEMS if mode == "threads" else PROCESS_MIN_ITEMS
    else:
        threshold = max(0, int(min_items))
    if len(values) < threshold:
        return [function(value) for value in values]
    if mode == "processes" and not _picklable(function):
        mode = "threads"
    if mode == "threads":
        return _thread_map(function, values, count)

    try:
        context = _process_context()
        if context is None:
            return _thread_map(function, values, count)
        pool = ProcessPoolExecutor(max_workers=count, mp_context=context)
    except (ImportError, NotImplementedError, OSError, RuntimeError):
        return _thread_map(function, values, count)
    with pool:
        # A small chunk keeps every worker fed without one giant pickle.
        chunk = max(1, len(values) // (count * 4))
        try:
            results = pool.map(function, values, chunksize=chunk)
            first = next(results)
        except (BrokenProcessPool, ConnectionResetError, EOFError):
            # Forkserver/spawn cannot always start from a stdin REPL or a frozen
            # parent.  The work is read-only by contract, so run it in threads.
            return _thread_map(function, values, count)
        return [first, *results]


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "PARALLEL_ENV",
    "PROCESS_MIN_ITEMS",
    "THREAD_MIN_ITEMS",
    "available_cpus",
    "map_ordered",
    "parallel_mode",
    "worker_count",
]
