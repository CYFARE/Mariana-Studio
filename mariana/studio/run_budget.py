"""Dynamic default step and time budgets derived from a model's context window.

The defaults scale smoothly with the usable context (context window minus the
model's output reservation) so a small-window model gets modest budgets while a
large-context model can take more steps per run.  Explicit request values and
profile overrides always win; an unknown window keeps the standard defaults.
"""

from __future__ import annotations

BASE_CONTEXT_TOKENS = 128_000
BASE_OUTPUT_TOKENS = 4_096
FACTOR_FLOOR = 0.5
FACTOR_CEILING = 2.0
STEP_EXPONENT = 0.25
TIME_EXPONENT = 0.20


def effective_context_tokens(context_window, unit: str = "tokens") -> int:
    """The usable context in tokens; DRV-LM-style byte windows are divided by four."""
    try:
        window = int(context_window or 0)
    except (TypeError, ValueError, OverflowError):
        window = 0
    if window <= 0:
        return 0
    return max(1, window // 4) if str(unit or "").lower() == "bytes" else window


def dynamic_run_budget(context_window=0, *, unit: str = "tokens", output_limit=0,
                       base_steps: int = 24, base_seconds: int = 900,
                       min_steps: int = 4, max_steps: int = 4_096,
                       min_seconds: int = 30, max_seconds: int = 3_600,
                       step_extension: int = 24,
                       auto_continue_steps: int = 40) -> dict:
    """Return default limits and the explanation a UI can display.

    ``context_window`` is the resolved model window (0 when the model did not
    report one) and ``output_limit`` is the per-step output setting.  The step
    factor is ``ratio ** 0.25`` and the time factor ``ratio ** 0.20`` (clamped
    to 0.5–2.0), where ``ratio`` compares the usable context with a 128k-token
    reference model carrying a 4,096-token output reserve.
    """
    raw_unit = "bytes" if str(unit or "").lower() == "bytes" else "tokens"
    tokens = effective_context_tokens(context_window, raw_unit)
    known = tokens > 0
    if not known:
        tokens = BASE_CONTEXT_TOKENS
    try:
        reserve = max(0, int(output_limit or 0))
    except (TypeError, ValueError, OverflowError):
        reserve = 0
    if raw_unit == "bytes":
        reserve *= 4  # a token needs roughly four bytes of DRV input
    reserve = min(reserve, max(0, tokens // 2))
    usable = max(1024, tokens - reserve)
    baseline = max(1024, BASE_CONTEXT_TOKENS - BASE_OUTPUT_TOKENS)
    ratio = usable / baseline if known else 1.0
    step_factor = max(FACTOR_FLOOR, min(FACTOR_CEILING, ratio ** STEP_EXPONENT))
    time_factor = max(FACTOR_FLOOR, min(FACTOR_CEILING, ratio ** TIME_EXPONENT))
    steps = max(min_steps, min(max_steps, int(round(base_steps * step_factor))))
    seconds = max(min_seconds, min(max_seconds, int(round(base_seconds * time_factor))))
    extension = max(1, min(max_steps, int(round(step_extension * step_factor))))
    auto_steps = max(1, min(max_steps, int(round(auto_continue_steps * step_factor))))
    if known:
        reason = (f"{steps} steps / {seconds}s from a {tokens:,}-token context "
                  f"(output reserve {reserve:,}, step factor {step_factor:.2f}x)")
    else:
        reason = (f"{steps} steps / {seconds}s: the model did not report a context "
                  "window, using the standard defaults")
    return {
        "max_steps": steps,
        "max_seconds": seconds,
        "step_extension": extension,
        "auto_continue_steps": auto_steps,
        "context_window": tokens,
        "context_known": known,
        "unit": "tokens",
        "source_unit": raw_unit,
        "output_limit": reserve,
        "usable": usable,
        "step_factor": round(step_factor, 3),
        "time_factor": round(time_factor, 3),
        "reason": reason,
    }
