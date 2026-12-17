from __future__ import annotations

import importlib.util
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels import fused_swiglu
from ..rope import rotate_pairs


def _flex_attention_installed() -> bool:
    try:
        return importlib.util.find_spec("torch.nn.attention.flex_attention") is not None
    except (ImportError, ValueError):  # pragma: no cover - broken/older torch
        return False


HAS_FLEX = _flex_attention_installed()
flex_attention = None


def _flex_attention_kernel():
    """Load FlexAttention on first use; the import pulls in torch.compile."""
    global flex_attention, HAS_FLEX
    if flex_attention is not None:
        return flex_attention
    if not HAS_FLEX:
        return None
    try:
        from torch.nn.attention.flex_attention import flex_attention as kernel
    except Exception:  # pragma: no cover - torch without the kernel
        HAS_FLEX = False
        return None
    flex_attention = kernel
    return kernel


def is_compiling() -> bool:
    """Whether Dynamo is tracing the current call (without importing it eagerly)."""
    compiler = getattr(torch, "compiler", None)
    check = getattr(compiler, "is_compiling", None)
    return bool(check()) if check is not None else False


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self._cast_weight = None

    def forward(self, x):
        weight = self.weight
        if weight.dtype != x.dtype:
            weight = self._cast(weight, x)
        return F.rms_norm(x, (x.shape[-1],), weight, 1e-6)

    def _cast(self, weight, x):
        # Under autocast, cast the fp32 norm weight once per inference pass
        # instead of allocating a copy in every block and level evaluation.
        # Gradients need the cast op in the graph, so training keeps the
        # original per-call cast; the version/pointer key refreshes the cached
        # copy after an optimizer step, checkpoint load, or device move.
        if torch.is_grad_enabled() or is_compiling():
            return weight.to(x.dtype)
        key = (x.dtype, x.device, weight.data_ptr(), weight._version, weight.shape)
        cached = self._cast_weight
        if cached is not None and cached[0] == key:
            return cached[1]
        casted = weight.to(x.dtype)
        self._cast_weight = (key, casted)
        return casted


class Rotary(nn.Module):
    def __init__(self, dim: int, base: float):
        super().__init__()
        self.register_buffer(
            "inv_freq",
            1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)),
            persistent=False,
        )

    def tables(self, positions):
        angles = positions.to(self.inv_freq.dtype).unsqueeze(-1) * self.inv_freq
        return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    def forward(self, x, positions, tables=None):
        cos, sin = self.tables(positions) if tables is None else tables
        # Small fp32 inference batches are launch-bound: the eager complex
        # path costs less CPU than dispatching the Triton kernel on this size.
        use_fused = not (x.dtype == torch.float32 and x.numel() < 1 << 18)
        return rotate_pairs(x, cos, sin, use_fused=use_fused)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_mult: int, dropout: float, rope_base: float,
                 residual_layers: int | None = None):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = Rotary(self.head_dim, rope_base)
        hidden = mlp_mult * dim
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        if residual_layers is not None:
            std = 0.02 / math.sqrt(2 * residual_layers)
            nn.init.normal_(self.out.weight, std=std)
            nn.init.normal_(self.down.weight, std=std)

    def forward(self, x, positions, mask=None, past_kv=None, return_kv=False,
                block_mask=None, score_mod=None, rope_tables=None, segments=None):
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        q, k = self.q_norm(q), self.k_norm(k)
        q = self.rope(q, positions, rope_tables)
        k = self.rope(k, positions, rope_tables)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        if segments is not None:
            attended = segmented_attention(q, k, v, segments)
        else:
            kernel = (_flex_attention_kernel()
                      if block_mask is not None and HAS_FLEX else None)
            if kernel is not None:
                options = {} if score_mod is None else {"score_mod": score_mod}
                attended = kernel(q, k, v, block_mask=block_mask, **options)
            else:
                attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attended = attended.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.out(attended))
        h = self.norm2(x)
        gate, up = self.gate(h), self.up(h)
        mixed = fused_swiglu(gate, up)
        if mixed is None:
            mixed = F.silu(gate) * up
        x = x + self.drop(self.down(mixed))
        if return_kv:
            return x, (k, v)
        return x


def segmented_attention(q, k, v, segments):
    """Run independent attention blocks without a dense block-diagonal mask.

    ``segments`` lists ``(length, mask)`` in sequence order.  The first segment
    is the prompt, which attends only to itself; every later segment is one
    hierarchy level and attends to the prompt plus itself.  ``mask`` broadcasts
    over the query/head dimensions (or is ``None``).

    Splitting instead of slicing keeps autograd efficient: split backward
    concatenates the segment gradients once, while independent slices each
    allocate a full-sequence zero tensor and add into it.
    """
    lengths = [length for length, _ in segments]
    q_parts = torch.split(q, lengths, dim=2)
    k_parts = torch.split(k, lengths, dim=2)
    v_parts = torch.split(v, lengths, dim=2)
    prompt_k, prompt_v = k_parts[0], v_parts[0]
    outputs = []
    for index, (_, mask) in enumerate(segments):
        if index == 0:
            keys, values = prompt_k, prompt_v
        else:
            keys = torch.cat((prompt_k, k_parts[index]), dim=2)
            values = torch.cat((prompt_v, v_parts[index]), dim=2)
        outputs.append(F.scaled_dot_product_attention(
            q_parts[index], keys, values, attn_mask=mask,
        ))
    return torch.cat(outputs, dim=2)


class ZeroConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, padding=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return x + self.conv(x.transpose(1, 2)).transpose(1, 2)


def resize(x, length: int, mode: str = "area"):
    if x.shape[1] == length:
        return x
    return F.interpolate(
        x.transpose(1, 2), size=length, mode=mode,
        align_corners=False if mode == "linear" else None,
    ).transpose(1, 2)


def sample_logits(logits, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be finite and in (0, 1]")
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    if top_k > 0:
        k = min(top_k, logits.shape[-1])
        threshold = logits.topk(k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < threshold, -torch.inf)
    if top_p < 1.0:
        sorted_logits, indices = logits.sort(dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = probs.cumsum(-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        logits = torch.full_like(logits, -torch.inf).scatter(-1, indices, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1).flatten(0, -2), 1).view(logits.shape[:-1])


def mbr_select(candidates: torch.Tensor) -> torch.Tensor:
    if candidates.ndim != 3:
        raise ValueError("candidates must have shape (candidates, batch, length)")
    if candidates.shape[0] < 1:
        raise ValueError("at least one candidate is required")
    if candidates.shape[0] == 1:
        return candidates[0]
    same = (candidates[:, None] == candidates[None, :]).float().mean(-1)
    scores = (same.sum(0) - 1.0) / (candidates.shape[0] - 1)
    return candidates[scores.argmax(0), torch.arange(candidates.shape[1], device=candidates.device)]
