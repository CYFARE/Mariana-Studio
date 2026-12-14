"""Optional fused kernels: dispatch, correctness and portable fallbacks."""

from __future__ import annotations

import pytest
import torch

from mariana import kernels
from mariana.rope import (
    apply_rope,
    build_rope_angles,
    precompute_rope,
    rotate_pairs,
)


def _reference_rope(x, cos, sin):
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rotate_pairs_matches_the_portable_expression(dtype):
    torch.manual_seed(0)
    batch, heads, length, dim = 2, 4, 16, 32
    x = torch.randn(batch, heads, length, dim, dtype=dtype)
    cos = torch.randn(batch, 1, length, dim // 2, dtype=dtype)
    sin = torch.randn(batch, 1, length, dim // 2, dtype=dtype)
    expected = _reference_rope(x, cos, sin)
    actual = rotate_pairs(x, cos, sin)
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_rotate_pairs_gradient_matches_the_portable_expression():
    """The fp32 complex fast path must keep the exact inverse rotation."""
    torch.manual_seed(0)
    batch, heads, length, dim = 2, 4, 16, 32
    x = torch.randn(batch, heads, length, dim, requires_grad=True)
    cos = torch.randn(batch, 1, length, dim // 2)
    sin = torch.randn(batch, 1, length, dim // 2)
    reference = _reference_rope(x, cos, sin)
    actual = rotate_pairs(x, cos, sin)
    ref_grad = torch.autograd.grad(reference.square().sum(), x)[0]
    act_grad = torch.autograd.grad(actual.square().sum(), x)[0]
    torch.testing.assert_close(act_grad, ref_grad, atol=1e-5, rtol=1e-5)


def test_apply_rope_uses_the_shared_cos_sin_tables():
    torch.manual_seed(0)
    dim, length, batch, heads = 32, 12, 2, 4
    angles_pos, angles_time = build_rope_angles(dim, length, 4)
    times = torch.randint(0, 4, (batch, length))
    x = torch.randn(batch, heads, length, dim)
    tables = precompute_rope(angles_pos[:length], angles_time, times)
    expected = _reference_rope(x, *tables)
    actual = apply_rope(x, angles_pos[:length], angles_time, times, cos_sin=tables)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_fused_kernels_are_optional_on_cpu():
    """A CPU-only process must never need Triton or a GPU."""
    gate = torch.randn(2, 4, 4096)
    up = torch.randn(2, 4, 4096)
    assert kernels.fused_swiglu(gate, up) is None
    x = torch.randn(1, 4, 8, 32)
    cos = torch.rand(1, 1, 8, 16)
    sin = torch.rand(1, 1, 8, 16)
    assert kernels.fused_rope(x, cos, sin) is None


def test_disable_switch_forces_the_fallback(monkeypatch):
    monkeypatch.setenv("MARIANA_DISABLE_FUSED_KERNELS", "1")
    x = torch.randn(1, 4, 8, 32, device="cpu")
    cos = torch.rand(1, 1, 8, 16)
    sin = torch.rand(1, 1, 8, 16)
    assert kernels.fused_rope(x, cos, sin) is None
    assert not kernels._enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused kernels need CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_fused_rope_matches_the_portable_path(dtype):
    if kernels._backend() is None:
        pytest.skip("Triton is not installed")
    torch.manual_seed(0)
    batch, heads, length, dim = 2, 4, 32, 32
    x = torch.randn(batch, heads, length, dim, device="cuda", dtype=dtype)
    # The model computes the tables in fp32 even under autocast.
    cos = torch.rand(batch, 1, length, dim // 2, device="cuda")
    sin = torch.rand(batch, 1, length, dim // 2, device="cuda")
    expected = _reference_rope(x, cos, sin)
    actual = kernels.fused_rope(x, cos, sin)
    assert actual is not None
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-3, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused kernels need CUDA")
def test_cuda_fused_rope_backward_matches_the_portable_path():
    if kernels._backend() is None:
        pytest.skip("Triton is not installed")
    torch.manual_seed(0)
    x = torch.randn(2, 4, 32, 32, device="cuda", dtype=torch.bfloat16)
    cos = torch.rand(2, 1, 32, 16, device="cuda")
    sin = torch.rand(2, 1, 32, 16, device="cuda")
    ref_x = x.detach().clone().requires_grad_(True)
    got_x = x.detach().clone().requires_grad_(True)
    reference = _reference_rope(ref_x, cos, sin)
    actual = kernels.fused_rope(got_x, cos, sin)
    ref_grad = torch.autograd.grad(reference.float().square().sum(), ref_x)[0]
    got_grad = torch.autograd.grad(actual.float().square().sum(), got_x)[0]
    torch.testing.assert_close(
        got_grad.float(), ref_grad.float(), atol=0.1, rtol=5e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused kernels need CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_fused_swiglu_matches_the_portable_path(dtype):
    if kernels._backend() is None:
        pytest.skip("Triton is not installed")
    torch.manual_seed(0)
    gate = torch.randn(4, 256, 512, device="cuda", dtype=dtype, requires_grad=True)
    up = torch.randn(4, 256, 512, device="cuda", dtype=dtype, requires_grad=True)
    fused = kernels.fused_swiglu(gate, up)
    assert fused is not None

    ref_gate = gate.detach().clone().requires_grad_(True)
    ref_up = up.detach().clone().requires_grad_(True)
    expected = torch.nn.functional.silu(ref_gate.clone(), inplace=True) * ref_up
    torch.testing.assert_close(fused.float(), expected.float(), atol=2e-3, rtol=2e-2)

    ref_grads = torch.autograd.grad(expected.float().square().sum(), (ref_gate, ref_up))
    got_grads = torch.autograd.grad(fused.float().square().sum(), (gate, up))
    for got, ref in zip(got_grads, ref_grads):
        torch.testing.assert_close(got.float(), ref.float(), atol=0.5, rtol=5e-2)
