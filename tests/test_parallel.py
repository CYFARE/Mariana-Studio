"""Lane-aware ordered parallelism: mode selection, bounds and fallbacks."""

from __future__ import annotations

import pytest

from mariana import parallel


def _square(value: int) -> int:
    return value * value


def test_map_ordered_preserves_order_serially_and_in_threads(monkeypatch):
    values = list(range(40))
    monkeypatch.setenv(parallel.PARALLEL_ENV, "off")
    assert parallel.map_ordered(_square, values) == [value * value for value in values]
    monkeypatch.setenv(parallel.PARALLEL_ENV, "threads")
    assert parallel.map_ordered(_square, values, workers=4) == [
        value * value for value in values
    ]


def test_mode_prefers_threads_only_on_a_real_nogil_lane(monkeypatch):
    monkeypatch.delenv(parallel.PARALLEL_ENV, raising=False)
    monkeypatch.setattr(parallel, "free_threaded", lambda: True)
    monkeypatch.setattr(parallel, "gil_enabled", lambda: False)
    assert parallel.parallel_mode(cpu_bound=True) == "threads"
    monkeypatch.setattr(parallel, "gil_enabled", lambda: True)
    assert parallel.parallel_mode(cpu_bound=True) == "processes"
    assert parallel.parallel_mode(cpu_bound=False) == "threads"


def test_environment_and_worker_bounds(monkeypatch):
    monkeypatch.setenv(parallel.PARALLEL_ENV, "serial")
    assert parallel.parallel_mode() == "serial"
    monkeypatch.setenv(parallel.PARALLEL_ENV, "processes")
    assert parallel.parallel_mode() == "processes"
    assert 1 <= parallel.worker_count(0) <= parallel.available_cpus()
    assert parallel.worker_count(10_000) == parallel.available_cpus()


def test_small_batches_and_unpicklable_functions_stay_correct(monkeypatch):
    monkeypatch.setenv(parallel.PARALLEL_ENV, "processes")
    # Fewer items than the process threshold: serial, no pool.
    assert parallel.map_ordered(_square, [1, 2, 3], min_items=64) == [1, 4, 9]
    # A closure cannot cross a process boundary; the mapper must fall back to threads.
    assert parallel.map_ordered(lambda value: value + 1, range(8), workers=4,
                                min_items=1) == list(range(1, 9))


def test_empty_input_never_starts_a_pool(monkeypatch):
    monkeypatch.setenv(parallel.PARALLEL_ENV, "threads")
    assert parallel.map_ordered(_square, []) == []


def test_a_parent_without_an_importable_main_path_uses_threads(monkeypatch):
    monkeypatch.setenv(parallel.PARALLEL_ENV, "processes")
    monkeypatch.setattr(parallel, "_process_context", lambda: None)
    assert parallel.map_ordered(_square, range(8), workers=2, min_items=1) == [
        value * value for value in range(8)]


@pytest.mark.parametrize("choice", ["threads", "processes"])
def test_forced_lane_returns_the_same_result(monkeypatch, choice):
    monkeypatch.setenv(parallel.PARALLEL_ENV, choice)
    values = list(range(16))
    expected = [value * value for value in values]
    if choice == "processes":
        # The test module is importable under pytest's forkserver/spawn child.
        assert parallel.map_ordered(_square, values, workers=2, min_items=1) == expected
    else:
        assert parallel.map_ordered(_square, values, workers=2, min_items=1) == expected
