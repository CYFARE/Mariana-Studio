"""Host and accelerator memory guards used before allocation-heavy work."""

from __future__ import annotations

import pytest

from mariana import memory


def test_snapshot_reports_a_consistent_host_memory_view():
    info = memory.snapshot()
    assert info["total"] >= info["available"] >= 0
    assert info["used"] == max(0, info["total"] - info["available"])
    assert 0.0 <= info["percent"] <= 100.0
    assert isinstance(info["source"], str)


def test_describe_bytes_is_readable():
    assert memory.describe_bytes(512) == "512 B"
    assert memory.describe_bytes(2 * memory.MIB) == "2.0 MB"
    assert memory.describe_bytes(3 * memory.GIB) == "3.0 GB"


def test_oom_classification_covers_python_torch_and_accelerator_messages():
    assert memory.is_oom_error(MemoryError("allocation failed"))
    assert memory.is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert memory.is_oom_error(RuntimeError("MPS backend out of memory"))
    assert memory.is_oom_error(RuntimeError("std::bad_alloc"))
    assert not memory.is_oom_error(ValueError("bad number"))
    assert not memory.is_oom_error(None)


def test_oom_hint_names_the_accelerator_and_an_action():
    hint = memory.oom_hint(RuntimeError("CUDA out of memory"), "Training")
    assert "Training ran out of GPU memory" in hint
    assert "reduce the batch size" in hint
    assert "RuntimeError" in hint  # the original detail is preserved

    host = memory.oom_hint(MemoryError("cannot allocate memory"), "The export")
    assert "The export ran out of memory" in host
    assert "Close large applications" in host


def test_check_refuses_a_reservation_above_the_safe_budget(monkeypatch):
    monkeypatch.delenv("MARIANA_ALLOW_LOW_MEMORY", raising=False)
    with pytest.raises(memory.MemoryPressureError, match="smaller model"):
        memory.check(900, what="Loading a model", available=1_000, reserve=500,
                     suggestions=("Use a smaller model.",))


def test_check_accepts_a_fitting_reservation_and_an_unknown_probe(monkeypatch):
    monkeypatch.delenv("MARIANA_ALLOW_LOW_MEMORY", raising=False)
    assert memory.check(400, what="Loading a model", available=1_000, reserve=500) is True
    assert memory.check(10**12, what="Loading a model", available=0) is True


def test_the_low_memory_override_returns_false_instead_of_raising(monkeypatch):
    monkeypatch.setenv("MARIANA_ALLOW_LOW_MEMORY", "1")
    assert memory.check(900, what="Loading a model", available=1_000, reserve=500) is False


def test_training_estimate_grows_with_batch_and_can_exclude_resident_weights():
    base = memory.estimate_training_bytes(
        1_000_000, batch=1, ctx=128, layers=4, dim=64, include_weights=False)
    larger = memory.estimate_training_bytes(
        1_000_000, batch=8, ctx=128, layers=4, dim=64, include_weights=False)
    assert base["weights"] == 0
    assert larger["total"] > base["total"]
    assert larger["activations"] > base["activations"]

    resident = memory.estimate_training_bytes(
        1_000_000, batch=1, ctx=128, layers=4, dim=64, precision="fp32")
    assert resident["weights"] == 4_000_000
    assert resident["total"] > base["total"]
