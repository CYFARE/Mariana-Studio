"""The GIL/nogil threaded benchmark's JSON contract."""

from __future__ import annotations

import json

import parallel_bench


def test_measure_reports_both_halves_and_the_speedup():
    result = parallel_bench.measure(2, workers=2)
    assert result["tasks"] == 2 and result["workers"] == 2
    assert result["serial_seconds"] > 0 and result["threaded_seconds"] > 0
    assert result["speedup"] > 0 and result["tasks_per_second"] > 0
    assert result["version"] and result["executable"]
    assert result["free_threaded"] == parallel_bench.sysconfig_gil_disabled()


def test_cli_json_is_one_machine_readable_object(capsys):
    assert parallel_bench.main(["--json", "--tasks", "1", "--workers", "1"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["tasks"] == 1 and "gil_enabled" in data
