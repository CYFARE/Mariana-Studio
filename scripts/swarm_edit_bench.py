#!/usr/bin/env python3
"""Measure the large-swarm code-edit pipeline without a model or a GPU.

Standalone: ``python scripts/swarm_edit_bench.py`` (add ``--json`` for a
machine-readable report).  The script builds throwaway workspaces under the
system temporary directory and measures, in order:

* raw disk I/O (atomic write, read, stat, SHA-256, unified diff) for a file;
* the IDE edit path (snapshot, ability write, review diff, diagnostics) for a
  plain text file and for a Python file, with and without a preview pass;
* a parallel write batch over disjoint files (the ``_run_tool_batch`` path);
* the swarm tool path (``_member_tool``) with a no-op executor and with the
  real IDE executor, so worker overhead is separated from file work.

Times are medians in milliseconds, or wall time for the whole batch/wave.
Nothing touches the network or the repository's runtime directories.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mariana.agents.swarm import SwarmCoordinator, SwarmLimits, SwarmMember  # noqa: E402
from mariana.studio import ide as ide_module  # noqa: E402
from mariana.studio.ide import IdeRun, IdeService  # noqa: E402
from mariana.studio.review import parse_hunks  # noqa: E402


class NullGateway:
    """A gateway that is never called; the benchmark drives tools directly."""

    def catalog(self, force=False):
        return []

    def stream(self, config, cancelled=None):
        yield {"type": "done", "reply": "{}", "usage": {}}

    def chat(self, config):
        return {"reply": "{}", "usage": {}}


def python_source(bytes_wanted: int) -> str:
    """Deterministic Python source at least ``bytes_wanted`` bytes long."""
    chunks: list[str] = []
    total = 0
    index = 0
    while total < bytes_wanted:
        chunk = (
            f"def function_{index:06d}(value):\n"
            f"    total = value + {index}\n"
            f"    return total\n"
        )
        chunks.append(chunk)
        total += len(chunk)
        index += 1
    return "\n".join(chunks) + "\n"


def text_source(bytes_wanted: int) -> str:
    """Deterministic unique-line text at least ``bytes_wanted`` bytes long."""
    chunks: list[str] = []
    total = 0
    index = 0
    while total < bytes_wanted:
        line = f"value_{index:06d} = item + {index}  # benchmark filler line\n"
        chunks.append(line)
        total += len(line)
        index += 1
    return "".join(chunks)


def median_ms(samples: list[float]) -> float:
    return round(statistics.median(samples) * 1000.0, 3)


def _edit_for(suffix: str, path: str, index: int) -> dict:
    if suffix == ".py":
        return {"path": path, "old": f"    total = value + {index}\n",
                "new": "    total = value * 2\n"}
    return {"path": path, "old": f"value_{index:06d} = item + {index}  #",
            "new": f"value_{index:06d} = item * 2  #"}


def _benchmark_raw_io(sizes: list[int]) -> dict:
    result: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="mariana-io-") as folder:
        root = Path(folder)
        for size in sizes:
            source = (text_source(size) if size >= 4096 * 16
                      else python_source(size))
            payload = source.encode("utf-8")
            target = root / f"file-{size}.bin"
            target.write_bytes(payload)

            write_samples: list[float] = []
            for _ in range(7):
                started = time.perf_counter()
                temporary = root / "swap.tmp"
                temporary.write_bytes(payload)
                os.replace(temporary, target)
                write_samples.append(time.perf_counter() - started)

            read_samples: list[float] = []
            for _ in range(7):
                started = time.perf_counter()
                target.read_bytes()
                read_samples.append(time.perf_counter() - started)

            hash_samples: list[float] = []
            for _ in range(7):
                started = time.perf_counter()
                hashlib.sha256(payload).hexdigest()
                hash_samples.append(time.perf_counter() - started)

            before = source.splitlines(keepends=True)
            edit = _edit_for(".py", "file.py", 10)
            after_text = source.replace(edit["old"], edit["new"], 1)
            after = after_text.splitlines(keepends=True)
            diff_samples: list[float] = []
            diff_text = ""
            for _ in range(5):
                started = time.perf_counter()
                diff_text = "".join(difflib.unified_diff(
                    before, after, fromfile="a/file.py", tofile="b/file.py", n=3))
                diff_samples.append(time.perf_counter() - started)
            parse_samples: list[float] = []
            for _ in range(5):
                started = time.perf_counter()
                parse_hunks(diff_text)
                parse_samples.append(time.perf_counter() - started)
            result[str(size)] = {
                "bytes": len(payload),
                "atomic_write_ms": median_ms(write_samples),
                "read_ms": median_ms(read_samples),
                "sha256_ms": median_ms(hash_samples),
                "difflib_ms": median_ms(diff_samples),
                "parse_hunks_ms": median_ms(parse_samples),
            }
    return result


class Probe:
    """Time the IDE edit path and the phases inside it, across threads."""

    _PHASE_ATTRS = (
        "_prepare_change_locked", "_preview_write_change", "_record_change_locked",
        "diagnostics", "_drop_workspace_caches", "_watch_note_write",
    )

    def __init__(self, service: IdeService):
        self.service = service
        self.lock = threading.Lock()
        self.totals: dict[str, float] = Counter()
        self.counts: dict[str, int] = Counter()
        self._restore: list[tuple[str, object, object]] = []

    def __enter__(self) -> "Probe":
        for name in self._PHASE_ATTRS:
            original = getattr(self.service, name)

            def wrap(*args, _name=name, _original=original, **kwargs):
                started = time.perf_counter()
                try:
                    return _original(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter() - started
                    with self.lock:
                        self.totals[_name] += elapsed
                        self.counts[_name] += 1

            setattr(self.service, name, wrap)
            self._restore.append((name, original, wrap))
        original_ability = ide_module.execute_ability

        def ability_wrap(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original_ability(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                with self.lock:
                    self.totals["execute_ability"] += elapsed
                    self.counts["execute_ability"] += 1

        ide_module.execute_ability = ability_wrap
        self._ability_restore = original_ability
        return self

    def __exit__(self, *exc) -> None:
        for name, original, _wrap in self._restore:
            setattr(self.service, name, original)
        ide_module.execute_ability = self._ability_restore

    def reset(self) -> None:
        with self.lock:
            self.totals.clear()
            self.counts.clear()

    def snapshot(self, calls: int) -> dict:
        with self.lock:
            return {
                name: round(seconds / max(1, calls) * 1000.0, 3)
                for name, seconds in self.totals.items()
            }


def _workspace_for(service: IdeService, name: str):
    workspace = service.create_workspace(name, template="python")
    return workspace, service.workspace_path(workspace["id"])


def _benchmark_ide(sizes: list[int], repeats: int) -> dict:
    result: dict[str, dict] = {}
    for suffix, maker in ((".txt", text_source), (".py", python_source)):
        per_size: dict[str, dict] = {}
        for size in sizes:
            source = maker(size)
            service = IdeService(Path(tempfile.mkdtemp(prefix="mariana-ide-")),
                                 NullGateway(), skills_roots=[])
            try:
                workspace, root = _workspace_for(service, "bench")
                workspace_id = workspace["id"]
                tools = {tool["id"]: tool for tool in
                         service._tools_for_mode("edit", workspace_id)}
                name = f"bench{suffix}"
                (root / name).write_text(source, encoding="utf-8")
                next_index = [10]

                def run_edits(count: int, preview: bool) -> tuple[float, dict]:
                    run = IdeRun("bench-run", "bench-session", workspace_id, "bench")
                    session = {"id": "bench-session", "mode": "edit", "changes": {}}
                    with Probe(service) as probe:
                        started = time.perf_counter()
                        for _offset in range(count):
                            index = next_index[0]
                            next_index[0] += 1
                            observation, ok, _change, _args = \
                                service._execute_defined_tool(
                                    run, workspace_id, session, tools["file.edit"],
                                    "file.edit", _edit_for(suffix, name, index),
                                    call_id=("call" if preview else ""))
                            if not ok:
                                raise RuntimeError(observation)
                        elapsed = time.perf_counter() - started
                    return elapsed, probe.snapshot(count)

                # Warm the service (settings, manifests, caches) once.
                run_edits(1, False)
                edit_times: list[float] = []
                breakdown: dict = {}
                for _ in range(max(1, repeats)):
                    elapsed, phases = run_edits(1, False)
                    edit_times.append(elapsed)
                    breakdown = phases
                preview_times: list[float] = []
                preview_breakdown: dict = {}
                for _ in range(1):
                    elapsed, phases = run_edits(1, True)
                    preview_times.append(elapsed)
                    preview_breakdown = phases

                write_times: list[float] = []
                for _ in range(max(1, repeats)):
                    content = source + f"\n# write {time.monotonic_ns()}\n"
                    run = IdeRun("bench-write-run", "bench-write-session",
                                 workspace_id, "bench")
                    session = {"id": "bench-write-session", "mode": "edit",
                               "changes": {}}
                    started = time.perf_counter()
                    observation, ok, _change, _args = service._execute_defined_tool(
                        run, workspace_id, session, tools["file.write"], "file.write",
                        {"path": "written" + suffix, "content": content})
                    if not ok:
                        raise RuntimeError(observation)
                    write_times.append(time.perf_counter() - started)
                per_size[str(size)] = {
                    "bytes": len(source.encode("utf-8")),
                    "edit_ms": median_ms(edit_times),
                    "edit_preview_ms": median_ms(preview_times),
                    "write_ms": median_ms(write_times),
                    "edit_breakdown_ms": breakdown,
                    "edit_preview_breakdown_ms": preview_breakdown,
                }
            finally:
                service.close()
        result[suffix] = per_size
    return result


def _benchmark_batch(sizes: list[int], workers: int, repeats: int) -> dict:
    result: dict[str, dict] = {}
    for suffix, maker in ((".txt", text_source), (".py", python_source)):
        per_size: dict[str, dict] = {}
        for size in sizes:
            service = IdeService(Path(tempfile.mkdtemp(prefix="mariana-batch-")),
                                 NullGateway(), skills_roots=[])
            try:
                workspace, root = _workspace_for(service, "batch")
                workspace_id = workspace["id"]
                tools = list(service._tools_for_mode("edit", workspace_id))
                names = [f"file_{index:02d}{suffix}" for index in range(workers)]
                for name in names:
                    source = maker(size)
                    (root / name).write_text(source, encoding="utf-8")
                run = IdeRun("bench-batch-run", "bench-batch-session",
                             workspace_id, "batch")
                session = {"id": "bench-batch-session", "mode": "edit", "changes": {}}
                elapsed_samples: list[float] = []
                for iteration in range(repeats):
                    calls = [{"tool": "file.edit",
                              "input": _edit_for(suffix, name, 10 + iteration)}
                             for name in names]
                    started = time.perf_counter()
                    outcomes = service._run_tool_batch(
                        run, workspace_id, session, tools, calls, iteration,
                        Counter(), excluded=[], failed=set())
                    if len(outcomes) != len(calls) or any(
                            not item.get("ok") for item in outcomes):
                        raise RuntimeError(f"batch failed: {outcomes}")
                    elapsed_samples.append(time.perf_counter() - started)
                per_size[str(size)] = {
                    "workers": workers,
                    "parallel_writes": len(calls),
                    "wall_ms": median_ms(elapsed_samples),
                }
            finally:
                service.close()
        result[suffix] = per_size
    return result


def _benchmark_swarm(size: int, agents: int, workers: int) -> dict:
    suffix = ".py"
    source = python_source(size)
    outcomes: dict[str, dict] = {}
    for mode in ("noop", "ide"):
        service = IdeService(Path(tempfile.mkdtemp(prefix="mariana-swarm-")),
                             NullGateway(), skills_roots=[])
        try:
            workspace, root = _workspace_for(service, "swarm")
            workspace_id = workspace["id"]
            tools = list(service._tools_for_mode("edit", workspace_id))
            names = [f"member_{index:02d}{suffix}" for index in range(agents)]
            for name in names:
                (root / name).write_text(source, encoding="utf-8")
            run = IdeRun("bench-swarm-run", "bench-swarm-session",
                         workspace_id, "swarm")
            session = {"id": "bench-swarm-session", "mode": "edit", "changes": {}}
            if mode == "noop":
                def executor(member, tool_id, arguments):
                    return ({"path": arguments.get("path"), "changed": True,
                             "written": True, "ok": True}, True)
            else:
                executor = service._swarm_executor(
                    run, workspace_id, session, tools, None)
            limits = SwarmLimits(
                max_agents=min(64, max(1, agents)),
                max_steps=4, max_rounds=0, max_seconds=120.0,
                max_tool_concurrency=max(1, min(128, workers)),
            )
            coordinator = SwarmCoordinator(
                gateway=NullGateway(), swarm_id="bench-swarm", goal="edit",
                model="bench", tools=tools, executor=executor,
                limits=limits, allow_write=True, workspace=root,
            )
            members = []
            for index, name in enumerate(names):
                member = SwarmMember(
                    id=f"m{index:02d}", label=f"Member {index}", role="editor",
                    task="edit", tools=[tool["id"] for tool in tools],
                    writes=["*"], read_only=False,
                )
                members.append(member)
                coordinator._members.append(member)
                coordinator._by_id[member.id] = member

            started = time.perf_counter()
            latencies: list[float] = []
            lock = threading.Lock()
            slots = threading.BoundedSemaphore(max(1, workers))
            errors: list[BaseException] = []

            def work(member: SwarmMember, name: str) -> None:
                with slots:
                    try:
                        call_started = time.perf_counter()
                        counts: dict[str, int] = {}
                        result = coordinator._member_tool(
                            member,
                            {"tool": "file.edit",
                             "input": _edit_for(suffix, name, 10)},
                            counts, iteration=0)
                        elapsed = time.perf_counter() - call_started
                        with lock:
                            latencies.append(elapsed)
                        if "failed" in result[:40]:
                            raise RuntimeError(result[:400])
                    except BaseException as failure:  # noqa: BLE001
                        with lock:
                            errors.append(failure)

            threads = [threading.Thread(target=work, args=(member, name),
                                        name=f"bench-{member.id}", daemon=True)
                       for member, name in zip(members, names)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=300)
            wall = time.perf_counter() - started
            if errors:
                raise RuntimeError(f"{mode} swarm failed: {errors[0]}")
            outcomes[mode] = {
                "agents": len(members), "lanes": workers,
                "bytes": len(source.encode("utf-8")),
                "wall_ms": round(wall * 1000.0, 3),
                "median_call_ms": median_ms(latencies),
                "max_call_ms": round(max(latencies) * 1000.0, 3),
                "cache": coordinator._cache_stats(),
            }
        finally:
            service.close()
    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark swarm code-edit bottlenecks")
    parser.add_argument("--mode", default="all",
                        choices=["all", "io", "ide", "batch", "swarm"])
    parser.add_argument("--sizes", default="16384,131072,1048576",
                        help="comma-separated payload sizes in bytes")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-workers", type=int, default=8)
    parser.add_argument("--swarm-size", type=int, default=65536)
    parser.add_argument("--swarm-agents", type=int, default=32)
    parser.add_argument("--swarm-workers", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",") if value.strip()]
    report: dict = {
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
        },
    }
    if args.mode in {"all", "io"}:
        report["io"] = _benchmark_raw_io(sizes)
    if args.mode in {"all", "ide"}:
        report["ide"] = _benchmark_ide(sizes, args.repeats)
    if args.mode in {"all", "batch"}:
        report["batch"] = _benchmark_batch(
            sizes, min(8, max(1, args.batch_workers)), args.repeats)
    if args.mode in {"all", "swarm"}:
        report["swarm"] = _benchmark_swarm(
            args.swarm_size, args.swarm_agents, args.swarm_workers)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
