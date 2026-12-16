"""LLM telemetry and model-health routes."""

from __future__ import annotations

from ..errors import BadRequestError, NotFoundError
from ..http import Router

router = Router()


@router.get("/api/llm/telemetry")
def read_llm_telemetry(app, request):
    """Usage, cache and context-composition shares per model."""
    return app.llm_telemetry.summary(
        days=request.int_arg("days", 7, 1, 365),
        limit=request.int_arg("limit", 20, 1, 100),
    )


@router.get("/api/llm/telemetry/calls")
def list_llm_calls(app, request):
    """Recent individual model calls, optionally filtered."""
    return app.llm_telemetry.calls(
        limit=request.int_arg("limit", 50, 1, 200),
        offset=request.int_arg("offset", 0, 0, 1_000_000),
        model=request.arg("model"),
        lane=request.arg("lane"),
        status=request.arg("status"),
    )


@router.get("/api/llm/telemetry/calls/{id}")
def read_llm_call(app, request):
    """One model call record, including opt-in redacted bodies."""
    try:
        identifier = int(request.params["id"])
    except (TypeError, ValueError):
        raise BadRequestError("call id must be a number") from None
    try:
        return {"call": app.llm_telemetry.get_call(identifier)}
    except LookupError:
        raise NotFoundError("That LLM call record was not found") from None


@router.delete("/api/llm/telemetry")
def clear_llm_telemetry(app, request):
    """Delete all recorded model-call telemetry."""
    return app.llm_telemetry.clear()


@router.post("/api/llm/telemetry/prune")
def prune_llm_telemetry(app, request):
    """Apply retention and row caps immediately."""
    return app.llm_telemetry.prune()


@router.get("/api/models/health")
def read_model_health(app, request):
    """Circuit-breaker state for every model that has failed recently."""
    return app.gateway.failover.health()


@router.post("/api/models/health/reset")
def reset_model_health(app, request):
    """Clear one model's or every model's failover cooldown."""
    body = request.json
    app.gateway.failover.reset(str(body.get("model") or "") or None)
    return app.gateway.failover.health()
