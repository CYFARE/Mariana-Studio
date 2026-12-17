"""2-D Rotary Position Embedding (position axis + diffusion-time axis).

Design notes
------------
* **Position axis is full-spectrum and LLaMA-exact.**  Every dimension pair
  ``j`` rotates with frequency ``base_pos ** (-j / half)`` which is identical
  to the standard LLaMA schedule ``theta ** (-2j / head_dim)``.  When the
  diffusion time bucket is 0 (committed / AR tokens) the model therefore
  reduces *exactly* to a vanilla LLaMA transformer -- this is what makes
  lossless GGUF/ONNX export of the AR decoding path possible.

* **Time axis rotates only the odd pair slots** (frequency schedule with a
  much smaller base).  It acts as an additive extra rotation, so it carries
  the noise-level signal without disturbing the positional geometry.

Internally the interleaved (GPT-J style) pair layout is used; the export
code permutes Q/K weights into the half-split (NeoX/LLaMA) layout.
"""

from __future__ import annotations

import torch

from .kernels import fused_rope


def build_rope_angles(
    dim: int,
    pos_len: int,
    time_len: int,
    base_pos: float = 10000.0,
    base_time: float = 100.0,
):
    """Return ``(angles_pos, angles_time)`` of shape ``(len, dim//2)``.

    ``angles_pos[j]  = pos * base_pos  ** (-j / half)``          (all slots)
    ``angles_time[j] = t   * base_time ** (-(j//2) / half)``     (odd slots only)
    """
    half = dim // 2
    quarter = dim // 4
    j = torch.arange(half, dtype=torch.float32)
    freq_pos = 1.0 / (base_pos ** (j / half))

    i_time = torch.arange(quarter, dtype=torch.float32)
    freq_time = 1.0 / (base_time ** (i_time / half))

    pos = torch.arange(pos_len, dtype=torch.float32)
    time = torch.arange(time_len, dtype=torch.float32)

    angles_pos = torch.outer(pos, freq_pos)  # (pos_len, half)

    angles_time = torch.zeros(time_len, half, dtype=torch.float32)
    angles_time[:, 1::2] = torch.outer(time, freq_time)

    return angles_pos, angles_time


def precompute_rope(angles_pos, angles_time, times):
    """Return shared ``(cos, sin)`` tensors for one model forward.

    RoPE used to recompute these identical values for Q and K in every block.
    Computing them once per forward removes 2 x n_layers trigonometric passes
    without changing the rotation or its checkpoint/export semantics.
    """
    ang_pos = angles_pos.unsqueeze(0).unsqueeze(1)  # (1, 1, T, half)
    ang_time = angles_time[times].unsqueeze(1)      # (B, 1, T, half)
    angles = ang_pos + ang_time
    return torch.cos(angles), torch.sin(angles)


def rotate_pairs(x, cos, sin, use_fused=True):
    """Rotate interleaved dimension pairs of ``x`` by ``(cos, sin)``.

    Three implementations, chosen once per call:

    * a fused Triton kernel on CUDA (:mod:`mariana.kernels`) when
      ``use_fused`` is true;
    * a complex64 multiply in fp32 -- one kernel tree instead of four strided
      elementwise passes, measured 3-14x faster than the slice form;
    * the portable slice assignment used everywhere else (ONNX, compile,
      bf16/fp16 on CPU, non-CPU devices without a fused backend).

    ``cos``/``sin`` broadcast against ``x[..., 0::2]``: in the model they are
    ``(B, 1, T, D/2)``.  The fused paths treat them as constants.
    """
    fast = fused_rope(x, cos, sin) if use_fused else None
    if fast is not None:
        return fast

    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if (
        not torch.onnx.is_in_onnx_export()
        and not (is_compiling is not None and is_compiling())
        and x.dtype == torch.float32
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and x.shape[-1] % 2 == 0
        and x.device.type in ("cpu", "cuda")
    ):
        half = x.shape[-1] // 2
        pairs = x.contiguous().unflatten(-1, (half, 2))
        rotated = torch.view_as_complex(pairs) * torch.complex(cos, sin)
        return torch.view_as_real(rotated).flatten(-2)

    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    x_out = torch.empty_like(x)
    x_out[..., 0::2] = x1 * cos - x2 * sin
    x_out[..., 1::2] = x1 * sin + x2 * cos
    return x_out


def apply_rope(x, angles_pos, angles_time, times, cos_sin=None):
    """Rotate adjacent (interleaved) dimension pairs.

    x:      (B, H, T, D)
    times:  (B, T) integer time-bucket indices
    cos_sin: optional values from :func:`precompute_rope`
    """
    if cos_sin is None:
        cos_sin = precompute_rope(angles_pos, angles_time, times)
    cos, sin = cos_sin
    return rotate_pairs(x, cos, sin)


def interleaved_to_neox_permutation(head_dim: int) -> torch.Tensor:
    """Permutation that maps interleaved pair layout to half-split (NeoX).

    Applying ``w[perm]`` to the rows of a Q/K projection converts weights
    trained with the interleaved convention into the layout llama.cpp /
    GGUF / HF-LLaMA expect, without changing the math.
    """
    perm = list(range(0, head_dim, 2)) + list(range(1, head_dim, 2))
    assert len(perm) == head_dim
    return torch.tensor(perm, dtype=torch.long)
