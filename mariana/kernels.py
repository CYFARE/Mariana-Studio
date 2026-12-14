"""Optional fused kernels for the model's hottest elementwise stages.

The CUDA implementation lives in :mod:`mariana.kernels_triton` and is imported
lazily, so a CPU-only install never pays for (or requires) Triton.  Every entry
point returns ``None`` when the fused path does not apply -- CPU tensors, a
missing Triton build, ONNX export, ``torch.compile`` tracing, unsupported
shapes, or ``MARIANA_DISABLE_FUSED_KERNELS=1`` -- and the caller keeps its
portable PyTorch expression.  That keeps the kernels an accelerator, never a
correctness dependency.

Two stages are fused:

* **Interleaved RoPE** (``fused_rope``) -- one kernel replaces four strided
  elementwise passes, and the forward/backward rotation share the same kernel.
* **SwiGLU** (``fused_swiglu``) -- ``silu(gate) * up`` in a single pass.  The
  eager form writes and re-reads a full hidden-state tensor between two
  kernels; the backward pass fuses both input gradients as well.
"""

from __future__ import annotations

import os

import torch

_DISABLE_ENV = "MARIANA_DISABLE_FUSED_KERNELS"
_DISABLED_NAMES = frozenset({"1", "true", "yes", "on"})
# Below this many elements the launch overhead outweighs the saved memory
# traffic (measured on a laptop RTX 4060); single-token decoding stays eager.
_SWIGLU_MIN_ELEMENTS = 1 << 15
_ROPE_MIN_ELEMENTS = 1 << 12
_ROPE_MAX_HALF = 256
_BACKEND = None
_BROKEN = False
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _enabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() not in _DISABLED_NAMES


def _can_trace() -> bool:
    """Whether a custom kernel may run in the current execution mode."""
    if torch.onnx.is_in_onnx_export():
        return False
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    return not (is_compiling is not None and is_compiling())


def _backend():
    """The Triton backend module, or ``None`` when it is unavailable."""
    global _BACKEND
    if _BACKEND is None:
        try:
            from . import kernels_triton as backend

            _BACKEND = backend
        except Exception:  # no Triton, no CUDA toolchain, or an unsupported build
            _BACKEND = False
    return _BACKEND or None


class _RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _backend().rope_apply(x, cos, sin, 1)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        # The inverse rotation is the same kernel with the sine negated.
        return _backend().rope_apply(grad, cos, sin, -1), None, None


class _SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        return _backend().swiglu_apply(gate, up)

    @staticmethod
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        return _backend().swiglu_backward(gate, up, grad)


def fused_rope(x, cos, sin):
    """Rotate interleaved pairs on CUDA, or return ``None`` for the fallback.

    ``cos``/``sin`` must be ``(B, 1, T, D/2)`` (the layout produced by
    :func:`mariana.rope.precompute_rope`).  They are treated as constants and
    may be float32 while ``x`` is fp16/bf16 (the model computes the tables in
    fp32 under autocast).
    """
    global _BROKEN
    if _BROKEN or not _enabled() or not _can_trace():
        return None
    if not x.is_cuda or x.dtype not in _SUPPORTED_DTYPES:
        return None
    if x.numel() < _ROPE_MIN_ELEMENTS:
        return None
    if x.dim() != 4 or x.shape[-1] < 2 or x.shape[-1] % 2:
        return None
    half = x.shape[-1] // 2
    if half > _ROPE_MAX_HALF:
        return None
    if cos.shape != sin.shape or cos.dim() != 4 or cos.device != x.device:
        return None
    if cos.dtype != sin.dtype:
        return None
    if cos.dtype != x.dtype and cos.dtype != torch.float32:
        return None
    if (
        cos.shape[0] != x.shape[0]
        or cos.shape[1] != 1
        or cos.shape[2] != x.shape[2]
        or cos.shape[3] != half
    ):
        return None
    if cos.requires_grad or sin.requires_grad:
        return None
    if _backend() is None:
        return None
    try:
        return _RoPEFunction.apply(x, cos, sin)
    except Exception:
        # An unsupported driver/toolchain must degrade to the torch path, not
        # break generation.  Remember the failure so the fallback is stable.
        _BROKEN = True
        return None


def fused_swiglu(gate, up):
    """Return ``silu(gate) * up`` from one fused CUDA pass, or ``None``."""
    global _BROKEN
    if _BROKEN or not _enabled() or not _can_trace():
        return None
    if not (gate.is_cuda and up.is_cuda) or gate.dtype != up.dtype:
        return None
    if gate.dtype not in _SUPPORTED_DTYPES or gate.shape != up.shape:
        return None
    if gate.numel() < _SWIGLU_MIN_ELEMENTS:
        return None
    if not (gate.is_contiguous() and up.is_contiguous()):
        return None
    if _backend() is None:
        return None
    try:
        return _SwiGLUFunction.apply(gate, up)
    except Exception:
        _BROKEN = True
        return None


__all__ = ["fused_rope", "fused_swiglu"]
