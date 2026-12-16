"""Dynamic default run budgets derived from the model context window."""

from __future__ import annotations

from mariana.studio.run_budget import dynamic_run_budget, effective_context_tokens


def test_unknown_context_keeps_the_standard_defaults():
    basis = dynamic_run_budget(0, base_steps=24, base_seconds=900)
    assert basis["context_known"] is False
    assert basis["max_steps"] == 24 and basis["max_seconds"] == 900
    assert basis["step_extension"] == 24 and basis["auto_continue_steps"] == 40
    assert "did not report" in basis["reason"]
    assert dynamic_run_budget(None)["max_steps"] == 24
    assert dynamic_run_budget(-5)["context_known"] is False


def test_reference_window_produces_the_reference_budget():
    basis = dynamic_run_budget(128_000, output_limit=4_096,
                               base_steps=24, base_seconds=900)
    assert basis["context_known"] is True
    assert basis["context_window"] == 128_000
    assert basis["max_steps"] == 24 and basis["max_seconds"] == 900
    assert basis["step_factor"] == 1.0 and basis["time_factor"] == 1.0


def test_larger_context_allows_more_steps_and_smaller_context_less():
    small = dynamic_run_budget(8_192, output_limit=4_096)
    large = dynamic_run_budget(1_000_000, output_limit=8_192)
    assert small["max_steps"] < 24 and small["max_seconds"] < 900
    assert small["max_steps"] >= 4 and small["max_seconds"] >= 30
    assert large["max_steps"] > 24 and large["max_seconds"] > 900
    assert large["max_steps"] <= 48 and large["max_seconds"] <= 1_800
    assert large["context_window"] == 1_000_000 and large["output_limit"] == 8_192
    assert large["step_extension"] > small["step_extension"]


def test_output_reservation_and_byte_windows_are_accounted_for():
    normal = dynamic_run_budget(128_000, output_limit=4_096)
    heavy = dynamic_run_budget(128_000, output_limit=64_000)
    assert heavy["output_limit"] == 64_000
    assert heavy["max_steps"] < normal["max_steps"]
    assert heavy["max_seconds"] < normal["max_seconds"]
    # DRV-LM windows are denominated in bytes; four bytes approximate one token.
    assert effective_context_tokens(8_192, "bytes") == 2_048
    assert effective_context_tokens(8_192, "tokens") == 8_192
    byte_basis = dynamic_run_budget(64 * 1024 * 1024, unit="bytes", output_limit=512)
    assert byte_basis["source_unit"] == "bytes" and byte_basis["unit"] == "tokens"
    assert byte_basis["context_window"] == 16_777_216
    assert byte_basis["max_steps"] == 48  # factor clamps at 2x


def test_limits_are_clamped_to_the_callers_range():
    tight = dynamic_run_budget(4_000_000, base_steps=24, base_seconds=900,
                               min_steps=2, max_steps=30, min_seconds=20, max_seconds=500)
    assert tight["max_steps"] == 30 and tight["max_seconds"] == 500
    assert tight["step_extension"] <= 30 and tight["auto_continue_steps"] <= 30
    floor = dynamic_run_budget(512, base_steps=24, base_seconds=900,
                               min_steps=6, min_seconds=60, max_steps=4096,
                               max_seconds=3600)
    assert floor["max_steps"] >= 6 and floor["max_seconds"] >= 60
