"""Triton implementations behind :mod:`mariana.kernels` (CUDA only).

This module is imported lazily on the first CUDA use, so the rest of Mariana
never imports Triton.  The kernels compute in fp32 internally and cast back to
the input dtype; that is at least as accurate as the eager bf16/fp16 path and
avoids intermediate half-precision rounding inside one rotation/product.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    n_t, half, n_heads,
    sx_b, sx_h, sx_t, sx_d,
    sc_b, sc_t, sc_d,
    so_b, so_h, so_t, so_d,
    sign: tl.constexpr,
    round_products: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tb = tl.cdiv(n_t, BLOCK_T)
    bh = pid // n_tb
    tb = pid % n_tb
    b = bh // n_heads
    h = bh % n_heads
    ts = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    js = tl.arange(0, BLOCK_HALF)
    mask = (ts[:, None] < n_t) & (js[None, :] < half)

    x1_off = (b * sx_b + h * sx_h) + ts[:, None] * sx_t + (2 * js)[None, :] * sx_d
    x2_off = x1_off + sx_d
    c_off = b * sc_b + ts[:, None] * sc_t + js[None, :] * sc_d

    x1 = tl.load(x_ptr + x1_off, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + x2_off, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + c_off, mask=mask, other=0.0).to(tl.float32) * sign

    # Round each product/op to the element dtype exactly like the eager
    # sequence of elementwise kernels does when the tables share the activation
    # dtype.  A float32 table promotes the products instead, so the kernel
    # keeps fp32 and rounds only the output.  This keeps the fused output
    # bit-comparable with the portable path.
    dtype = out_ptr.dtype.element_ty
    if round_products:
        p1 = (x1 * c).to(dtype).to(tl.float32)
        p2 = (x2 * s).to(dtype).to(tl.float32)
        p3 = (x1 * s).to(dtype).to(tl.float32)
        p4 = (x2 * c).to(dtype).to(tl.float32)
    else:
        p1, p2 = x1 * c, x2 * s
        p3, p4 = x1 * s, x2 * c
    o1 = (p1 - p2).to(dtype)
    o2 = (p3 + p4).to(dtype)

    o_base = (b * so_b + h * so_h) + ts[:, None] * so_t
    tl.store(out_ptr + o_base + (2 * js)[None, :] * so_d, o1, mask=mask)
    tl.store(out_ptr + o_base + (2 * js + 1)[None, :] * so_d, o2, mask=mask)


def rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               sign: int) -> torch.Tensor:
    """Rotate interleaved dimension pairs; ``sign=-1`` applies the inverse."""
    batch, heads, length, dim = x.shape
    half = dim // 2
    block_half = triton.next_power_of_2(half)
    # Keep one program near 1k elements: enough vectorisation without
    # spilling the tile for wide heads.
    block_t = max(1, min(32, 1024 // block_half))
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    cos_b, _, cos_t, cos_d = cos.stride()
    grid = (batch * heads * triton.cdiv(length, block_t),)
    _rope_kernel[grid](
        x, cos, sin, out,
        length, half, heads,
        *x.stride(), cos_b, cos_t, cos_d, *out.stride(),
        sign, cos.dtype == x.dtype, block_t, block_half,
        num_warps=4,
    )
    return out


@triton.jit
def _swiglu_fwd_kernel(g_ptr, u_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    gate = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(u_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    # Eager exports the silu tensor (rounded to the element dtype) before the
    # multiply; matching that keeps the fused forward numerically identical.
    dtype = out_ptr.dtype.element_ty
    hidden = (gate * sig).to(dtype).to(tl.float32)
    out = (hidden * up).to(dtype)
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def _swiglu_bwd_kernel(g_ptr, u_ptr, dout_ptr, dg_ptr, du_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    gate = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(u_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    du = dout * (gate * sig)
    dg = dout * up * sig * (1.0 + gate * (1.0 - sig))
    dtype = dg_ptr.dtype.element_ty
    tl.store(dg_ptr + offsets, dg.to(dtype), mask=mask)
    tl.store(du_ptr + offsets, du.to(dtype), mask=mask)


_SWIGLU_BLOCK = 2048


def swiglu_apply(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(gate)
    n = gate.numel()
    _swiglu_fwd_kernel[(triton.cdiv(n, _SWIGLU_BLOCK),)](
        gate, up, out, n, _SWIGLU_BLOCK, num_warps=8
    )
    return out


def swiglu_backward(gate: torch.Tensor, up: torch.Tensor,
                    grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d_gate = torch.empty_like(gate)
    d_up = torch.empty_like(up)
    n = gate.numel()
    # The kernel indexes flat contiguous storage; an upstream transpose view
    # must not be read with the wrong strides.
    grad = grad.contiguous()
    _swiglu_bwd_kernel[(triton.cdiv(n, _SWIGLU_BLOCK),)](
        gate, up, grad, d_gate, d_up, n, _SWIGLU_BLOCK, num_warps=8
    )
    return d_gate, d_up


__all__ = ["rope_apply", "swiglu_apply", "swiglu_backward"]
