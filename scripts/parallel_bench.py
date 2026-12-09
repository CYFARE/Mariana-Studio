#!/usr/bin/env python3
"""Compare the GIL and free-threaded (nogil) Mariana interpreters.

The benchmark uses only torch-free Mariana modules so the same workload runs in
both lanes: parsing a model tool-call reply, validating an AML document and
compressing a report.  ``speedup`` is serial time divided by four/eight-thread
time on the same interpreter; values above 1 mean the threads are useful.

Examples
--------
    python scripts/parallel_bench.py
    python scripts/parallel_bench.py --tasks 8000 --workers 8 --json
    .venv-nogil/bin/python scripts/parallel_bench.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPLY = json.dumps({"calls": [
    {"tool": "file.read", "input": {"path": "src/module.py", "start_line": 10, "end_line": 120}},
]})
AGENT = {
    "name": "bench",
    "mode": "ask",
    "nodes": [
        {"id": "start", "type": "tool", "tool": "file.read",
         "input": {"path": "a.py"}, "next": "end"},
        {"id": "end", "type": "final", "input": "done"},
    ],
    "tools": ["file.read"],
}
TEXT = "the quick brown fox jumps over the lazy dog " * 80


def _import_workload():
    """Import the pure-Python pieces; fail clearly instead of importing torch."""
    from mariana.agents.aml import validate_agent
    from mariana.agents.compression import compress_text
    from mariana.agents.runtime import parse_model_action

    return parse_model_action, validate_agent, compress_text


def _unit(parse_model_action, validate_agent, compress_text) -> int:
    _action, calls = parse_model_action(REPLY)
    validate_agent(AGENT)
    compress_text(TEXT, 500)
    return len(calls)


def run_serial(tasks: int) -> float:
    parse_model_action, validate_agent, compress_text = _import_workload()
    started = time.perf_counter()
    for _ in range(tasks):
        _unit(parse_model_action, validate_agent, compress_text)
    return time.perf_counter() - started


def run_threaded(tasks: int, workers: int) -> float:
    parse_model_action, validate_agent, compress_text = _import_workload()

    def work(_index: int) -> int:
        return _unit(parse_model_action, validate_agent, compress_text)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, range(tasks)))
    return time.perf_counter() - started


def measure(tasks: int, workers: int) -> dict:
    serial = run_serial(tasks)
    threaded = run_threaded(tasks, workers)
    gil = True
    checker = getattr(sys, "_is_gil_enabled", None)
    if checker is not None:
        gil = bool(checker())
    return {
        "executable": sys.executable,
        "version": platform.python_version(),
        "free_threaded": bool(sysconfig_gil_disabled()),
        "gil_enabled": gil,
        "tasks": tasks,
        "workers": workers,
        "serial_seconds": round(serial, 3),
        "threaded_seconds": round(threaded, 3),
        "speedup": round(serial / threaded, 2) if threaded else 0.0,
        "tasks_per_second": round(tasks / threaded, 1) if threaded else 0.0,
    }


def sysconfig_gil_disabled() -> bool:
    import sysconfig

    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tasks", type=int, default=6000,
                        help="work units; the same count runs serially and in threads")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4),
                        help="thread count for the parallel half")
    parser.add_argument("--json", action="store_true", help="one JSON object on stdout")
    args = parser.parse_args(argv)
    tasks = max(1, args.tasks)
    workers = max(1, args.workers)
    result = measure(tasks, workers)
    if args.json:
        print(json.dumps(result))
        return 0
    lane = "nogil" if result["free_threaded"] and not result["gil_enabled"] else "GIL"
    print(f"Mariana parallel benchmark ({lane})")
    print(f"  python    {result['version']}  {result['executable']}")
    print(f"  workload  {tasks} parses, AML validations and compressions")
    print(f"  serial    {result['serial_seconds']:.3f}s")
    print(f"  threaded  {result['threaded_seconds']:.3f}s across {workers} threads")
    print(f"  speedup   {result['speedup']:.2f}x")
    print(f"  rate      {result['tasks_per_second']:.1f} tasks/s")
    if result["speedup"] < 1.2:
        print("  note      this lane does not scale; keep it on the GIL interpreter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
