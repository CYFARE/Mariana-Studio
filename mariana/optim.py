"""Eager optimizer construction without the torch.compile import cost.

PyTorch 2.15 decorates ``Optimizer.add_param_group``/``zero_grad``/``state_dict``/
``load_state_dict`` and ``Adam.step`` with lazy ``torch._disable_dynamo`` wrappers.
The first eager call imports ``torch._dynamo`` and Inductor, which costs about a
second per training subprocess even though nothing is compiled.  Training loops
invoke the optimizer outside a compiled graph, so the underlying eager methods
are equivalent; ``adamw`` replaces the wrappers on the torch classes once and
constructs the ordinary ``torch.optim.AdamW``.
"""

from __future__ import annotations

_EAGER_METHODS = ("add_param_group", "zero_grad", "state_dict", "load_state_dict")
_EAGER_READY = False


def _ensure_eager_optimizer() -> None:
    """Drop the lazy Dynamo wrappers from the optimizer methods used eagerly."""
    global _EAGER_READY
    if _EAGER_READY:
        return
    import torch
    from torch.optim import Adam, Optimizer

    for name in _EAGER_METHODS:
        method = getattr(Optimizer, name, None)
        original = getattr(method, "__wrapped__", None)
        if original is not None:
            setattr(Optimizer, name, original)

    original_step = getattr(Adam.step, "__wrapped__", None)
    if original_step is not None:
        def _eager_step(self, *args, **kwargs):
            previous = torch.is_grad_enabled()
            torch.set_grad_enabled(bool(self.defaults.get("differentiable", False)))
            try:
                return original_step(self, *args, **kwargs)
            finally:
                torch.set_grad_enabled(previous)

        _eager_step.__name__ = "step"
        _eager_step.__doc__ = original_step.__doc__
        Adam.step = _eager_step
    _EAGER_READY = True


def adamw(parameters, *, fused: bool | None = None, **options):
    """``torch.optim.AdamW`` without importing ``torch._dynamo`` for eager steps."""
    import torch

    _ensure_eager_optimizer()
    kwargs = dict(options)
    if fused is not None:
        kwargs["fused"] = fused
    if fused:
        try:
            return torch.optim.AdamW(parameters, **kwargs)
        except (TypeError, RuntimeError):
            kwargs.pop("fused", None)
    return torch.optim.AdamW(parameters, **kwargs)
