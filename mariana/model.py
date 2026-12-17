"""Mariana DRV-LM model.

Architectural upgrades over the original single-file version (see
``architecture.txt``):

* **adaLN-zero timestep conditioning** (DiT-style FiLM scale/shift/gate on
  every block) instead of a plain additive time embedding.  The modulation
  is computed *relative to the t=0 baseline*, so committed/AR tokens (time
  bucket 0) get an exact identity transform -- this keeps the AR path
  bit-exact exportable to vanilla-LLaMA formats (GGUF/ONNX).
* **Full-spectrum LLaMA-exact position RoPE** + additive time-axis rotation
  on odd pair slots (see ``rope.py``).
* **Recurrent-depth core with inference-time adaptive halting**: the shared
  core blocks loop ``max_loops`` times, exiting early when the hidden state
  converges (cheap "deep recursive thinking").  Training samples the loop
  count (loop dropout) so every depth is a valid compute point.
* **Optional sparse-MoE FFN** (top-k routing, Switch-style load balancing) with
  exact grouped CUDA AMP GEMMs and fused gate/up projections; CPU/fp32/compile
  paths retain per-expert reference kernels.
* **Multi-token-prediction head** for lookahead supervision.
* **Verifier head** scoring per-token draft acceptance (BCE-trained).
* Optional **latent thought** (``cfg.use_latent``): the legacy private discrete
  code or SAINT's adaptive discrete/continuous hierarchical memory. SAINT also
  adds zero-gated cross-attention used only by diffusion drafts; ordinary AR and
  exported models never read the private memory.
* Optional **CF-LoopT** (``cfg.cf_loopt``): depth-conditioned loop
  embeddings, gated input injection, and a cross-frequency fast/slow state
  coupled across the shared core iterations. Loop probes add any-depth
  supervision through the tied LM head. Off by default, so the baseline
  recurrence and every existing checkpoint remain unchanged.
* Optional **FlexAttention** kernel path for the hybrid training mask, with
  automatic SDPA fallback.
* Optional **QuietAttention** (``cfg.quiet_attention``): softmax\u2081 attention
  with one implicit zero key/value, so a head can abstain instead of forcing
  weight onto every visible token.  Off by default; changes the trained
  function, so existing checkpoints and the GGUF export path stay untouched.
* Fused **RMSNorm** and RoPE cosine/sine tables computed once per forward and
  shared by Q, K, and every block (explicit RMSNorm retained for ONNX export).
"""

from __future__ import annotations

import importlib.util

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cf_loopt import CrossFrequencyLoop
from .config import Config
from .kernels import fused_swiglu
from .rope import apply_rope, build_rope_angles, precompute_rope


def _flex_attention_installed() -> bool:
    try:
        return importlib.util.find_spec("torch.nn.attention.flex_attention") is not None
    except (ImportError, ValueError):  # pragma: no cover - broken/older torch
        return False


# Importing ``flex_attention`` pulls in the torch.compile stack (Dynamo and
# Inductor), which costs about a second on every training subprocess.  Probe
# the module without executing it and load it only when a block mask is used.
HAS_FLEX = _flex_attention_installed()
flex_attention = None
AuxRequest = None


def _flex_attention_kernel():
    """Return the FlexAttention callable, importing it on first use."""
    global flex_attention, AuxRequest, HAS_FLEX
    if flex_attention is not None:
        return flex_attention
    if not HAS_FLEX:
        return None
    try:
        from torch.nn.attention.flex_attention import flex_attention as kernel
    except Exception:  # pragma: no cover - torch without the kernel
        HAS_FLEX = False
        return None
    try:  # newer torch returns auxiliary outputs via AuxRequest
        from torch.nn.attention.flex_attention import AuxRequest as request
    except Exception:  # pragma: no cover - older torch uses return_lse=True
        request = None
    AuxRequest = request
    flex_attention = kernel
    return kernel


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # The native fused kernel avoids several eager reductions and temporaries.
        # Keep the explicit form for ONNX, whose opset-17 exporter cannot lower
        # aten::rms_norm, and for runtimes without a native implementation.
        if torch.onnx.is_in_onnx_export():
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        hidden = cfg.mlp_mult * cfg.dim
        self.fc1 = nn.Linear(cfg.dim, hidden, bias=False)  # gate
        self.fc2 = nn.Linear(cfg.dim, hidden, bias=False)  # up
        self.fc3 = nn.Linear(hidden, cfg.dim, bias=False)  # down

    def forward(self, x):
        gate = self.fc1(x)
        up = self.fc2(x)
        # One fused pass replaces silu's write/read cycle; the fallback keeps
        # the in-place SiLU because both inputs are private temporaries here.
        hidden = fused_swiglu(gate, up)
        if hidden is None:
            hidden = F.silu(gate, inplace=True) * up
        return self.fc3(hidden)


class LatentCrossAttention(nn.Module):
    """Draft-only attention from byte tokens into the private thought memory."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.nh = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.norm = RMSNorm(cfg.dim)
        self.q = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.v = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.o = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(cfg.dim))

    def forward(self, x, memory, memory_mask, draft_mask):
        B, T, D = x.shape
        M = memory.shape[1]
        h = self.norm(x)
        q = self.q(h).view(B, T, self.nh, self.head_dim).transpose(1, 2)
        k = self.k(memory).view(B, M, self.nh, self.head_dim).transpose(1, 2)
        v = self.v(memory).view(B, M, self.nh, self.head_dim).transpose(1, 2)
        allow = memory_mask[:, None, None, :].expand(B, 1, T, M)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return x + self.gate * self.o(out) * draft_mask.unsqueeze(-1)


class LatentRefinerBlock(nn.Module):
    """A residual self-attention/FFN pass over the continuous thought slots."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = nn.MultiheadAttention(
            cfg.dim, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg)
        self.gate1 = nn.Parameter(torch.zeros(cfg.dim))
        self.gate2 = nn.Parameter(torch.zeros(cfg.dim))

    def forward(self, x, valid):
        h = self.norm1(x)
        attended, _ = self.attn(
            h, h, h, key_padding_mask=~valid, need_weights=False
        )
        x = x + self.gate1 * attended
        x = x + self.gate2 * self.mlp(self.norm2(x))
        return x * valid.unsqueeze(-1)


class KVCacheLayer:
    """Preallocated key/value storage for one attention layer.

    Decoding used to concatenate the whole prefix for every new token, copying
    O(context) bytes per layer per step.  The buffer doubles when needed and
    writes only the new rows; ``truncate`` moves the logical end back for
    speculative rejection without touching the allocation.
    """

    __slots__ = ("key", "value", "length", "capacity")

    def __init__(self):
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None
        self.length = 0
        self.capacity = 0

    def _grow(self, template: torch.Tensor, needed: int) -> None:
        batch, heads, _, head_dim = template.shape
        capacity = max(16, needed, self.capacity * 2)
        key = template.new_empty((batch, heads, capacity, head_dim))
        value = template.new_empty((batch, heads, capacity, head_dim))
        if self.length:
            key[:, :, : self.length].copy_(self.key[:, :, : self.length])
            value[:, :, : self.length].copy_(self.value[:, :, : self.length])
        self.key, self.value, self.capacity = key, value, capacity

    def _append(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.length
        needed = start + key.shape[2]
        if (self.key is None or self.key.shape[0] != key.shape[0]
                or self.key.shape[1] != key.shape[1]
                or self.key.shape[3] != key.shape[3]
                or self.key.dtype != key.dtype or self.key.device != key.device
                or needed > self.capacity):
            # Reallocation only happens on growth or a shape/dtype change, not
            # once per decoded token.
            if self.key is not None and self.capacity:
                self._grow(key, max(needed, self.capacity))
            else:
                self._grow(key, needed)
        self.key[:, :, start:needed].copy_(key)
        self.value[:, :, start:needed].copy_(value)
        self.length = needed
        return self.key[:, :, :needed], self.value[:, :, :needed]

    def set(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.length = 0
        return self._append(key, value)

    def extend(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._append(key, value)

    def view(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key is None:
            raise RuntimeError("KV cache has no prefill yet")
        return self.key[:, :, : self.length], self.value[:, :, : self.length]

    def truncate(self, length: int) -> None:
        self.length = max(0, min(self.length, int(length)))

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.view()[index]


class GrowingKVCache:
    """Per-layer growable KV storage returned by ``grow_cache=True``."""

    def __init__(self, layers: int):
        self.layers = [KVCacheLayer() for _ in range(max(0, int(layers)))]

    def __len__(self) -> int:
        return len(self.layers)

    def __iter__(self):
        return (layer.view() for layer in self.layers)

    def __getitem__(self, index: int):
        return self.layers[index].view()

    @property
    def length(self) -> int:
        return self.layers[0].length if self.layers else 0

    def layer(self, index: int) -> KVCacheLayer:
        return self.layers[index]

    def truncate(self, length: int) -> None:
        for layer in self.layers:
            layer.truncate(length)


def _grouped_weight_grad(x, grad, weight, offsets):
    """Per-expert ``x_e.T @ grad_e`` from the routing offsets.

    The grouped forward no longer needs the expert sizes on the host, so the
    one unavoidable read happens here in the backward instead of stalling the
    forward.  Four well-sized expert GEMMs beat a padded batched GEMM on the
    reference GPU; keeping them serial per expert avoids the padding copies.
    """
    starts = torch.cat((offsets.new_zeros(1), offsets[:-1]))
    sizes = (offsets - starts).tolist()
    grad_weight = torch.zeros_like(weight)
    start = 0
    for expert, size in enumerate(sizes):
        end = start + size
        if size:
            grad_weight[expert] = x[start:end].T @ grad[start:end]
        start = end
    return grad_weight


def _grouped_mm_forward(ctx, x, weight, offsets):
    ctx.save_for_backward(x, weight, offsets)
    return torch._grouped_mm(x, weight, offs=offsets)


def _grouped_mm_backward(ctx, grad):
    x, weight, offsets = ctx.saved_tensors
    grad_x = torch._grouped_mm(grad, weight.transpose(-2, -1), offs=offsets)
    grad_weight = _grouped_weight_grad(x, grad, weight, offsets)
    return grad_x, grad_weight, None


class GroupedMMBF16(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.bfloat16)
    def forward(ctx, x, weight, offsets):
        return _grouped_mm_forward(ctx, x, weight, offsets)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad):
        return _grouped_mm_backward(ctx, grad)


class GroupedMMFP16(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float16)
    def forward(ctx, x, weight, offsets):
        return _grouped_mm_forward(ctx, x, weight, offsets)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad):
        return _grouped_mm_backward(ctx, grad)


class SparseMoEFFN(nn.Module):
    """Top-k routed SwiGLU experts with Switch-style load-balancing loss."""

    def __init__(self, cfg: Config):
        super().__init__()
        E, dim = cfg.moe_experts, cfg.dim
        hidden = cfg.mlp_mult * cfg.dim
        self.k = cfg.moe_topk
        self.n_experts = E
        self.router = nn.Linear(dim, E, bias=False)
        self.gate = nn.Parameter(torch.empty(E, dim, hidden))
        self.up = nn.Parameter(torch.empty(E, dim, hidden))
        self.down = nn.Parameter(torch.empty(E, hidden, dim))
        for p in (self.gate, self.up, self.down):
            nn.init.normal_(p, std=0.02)
        self.grouped = getattr(cfg, "grouped_moe", True) and hasattr(torch, "_grouped_mm")
        self._gate_up_cache = None

    def _fused_gate_up(self):
        version = (self.gate._version, self.up._version)
        if self._gate_up_cache is None or self._gate_up_cache[0] != version:
            self._gate_up_cache = (version, torch.cat((self.gate, self.up), dim=2))
        return self._gate_up_cache[1]

    def _load_from_state_dict(self, *args, **kwargs):
        self._gate_up_cache = None
        super()._load_from_state_dict(*args, **kwargs)

    def _apply(self, fn, recurse=True):
        # Device/dtype moves replace the expert parameters.  Module._apply does
        # not move this derived tensor, so a stale cache would keep the old
        # device (a multi-GPU crash) or old precision.
        self._gate_up_cache = None
        return super()._apply(fn, recurse)

    # Tracing the grouped-GEMM custom autograd into a compiled graph breaks its
    # backward on this torch build.  A graph break keeps the grouped CUDA
    # kernels eager while Inductor still compiles attention, norms and the
    # residual path around them.  See ``disable_sparse_moe_compilation``: the
    # decorator imports Dynamo/Inductor, so it is attached only before compile.
    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = probs.topk(self.k, dim=-1)
        top_w = top_w / top_w.sum(-1, keepdim=True).clamp_min(1e-9)
        counts = torch.bincount(top_i.reshape(-1), minlength=self.n_experts)

        use_grouped = (
            self.grouped and x.is_cuda and torch.is_autocast_enabled("cuda")
            and not torch._dynamo.is_compiling()
        )
        grouped_mm = None
        if use_grouped:
            # Only the reduced-precision AMP dtypes have a matching kernel.
            # dtype=float32 autocast means full precision, so selecting the
            # fp16 kernel there silently loses precision.
            dtype = torch.get_autocast_dtype("cuda")
            if dtype == torch.bfloat16:
                grouped_mm = GroupedMMBF16
            elif dtype == torch.float16:
                grouped_mm = GroupedMMFP16
            else:
                use_grouped = False
        if use_grouped:
            offsets = counts.cumsum(0, dtype=torch.int32)
            order = torch.argsort(top_i.reshape(-1))
            sorted_x = flat[order // self.k]
            gate_up = grouped_mm.apply(
                sorted_x, self._fused_gate_up(), offsets
            )
            gate, up = gate_up.split(self.gate.shape[2], dim=-1)
            # ``gate`` is a view of the split GEMM output, so the fused kernel
            # is selected only when it can work on contiguous inputs; the
            # eager fallback must not modify the view in place.
            hidden = fused_swiglu(gate, up)
            if hidden is None:
                hidden = F.silu(gate) * up
            sorted_out = grouped_mm.apply(hidden, self.down, offsets)
            sorted_weights = top_w.reshape(-1)[order]
            out = torch.zeros_like(flat)
            out.index_add_(
                0, order // self.k, sorted_out * sorted_weights.unsqueeze(-1)
            )
        else:
            out = torch.zeros_like(flat)
            if torch.onnx.is_in_onnx_export():
                # The TorchScript ONNX exporter has no Sort operator, so keep
                # the portable per-expert scan on the export path.
                for e in range(self.n_experts):
                    sel = top_i == e
                    idx, slot = sel.nonzero(as_tuple=True)
                    if idx.numel() == 0:
                        continue
                    xe = flat[idx]
                    gate = xe @ self.gate[e]
                    up = xe @ self.up[e]
                    hidden = fused_swiglu(gate, up)
                    if hidden is None:
                        hidden = F.silu(gate, inplace=True) * up
                    ye = hidden @ self.down[e]
                    out.index_add_(
                        0, idx, ye * top_w[idx, slot].unsqueeze(-1)
                    )
            else:
                # Sort once into per-expert runs instead of scanning the full
                # token set with ``top_i == e`` for every expert.  The stable
                # sort keeps ascending token order inside an expert, matching
                # ``nonzero``.
                order = torch.argsort(top_i.reshape(-1), stable=True)
                sizes = counts.tolist()
                sorted_flat = flat[order // self.k]
                sorted_weight = top_w.reshape(-1)[order]
                start = 0
                for e, size in enumerate(sizes):
                    if not size:
                        continue
                    end = start + size
                    xe = sorted_flat[start:end]
                    gate = xe @ self.gate[e]
                    up = xe @ self.up[e]
                    hidden = fused_swiglu(gate, up)
                    if hidden is None:
                        hidden = F.silu(gate, inplace=True) * up
                    ye = hidden @ self.down[e]
                    out.index_add_(
                        0, order[start:end] // self.k,
                        ye * sorted_weight[start:end].unsqueeze(-1),
                    )
                    start = end

        f = counts.float() / counts.sum().clamp_min(1.0)
        lb = self.n_experts * (f * probs.mean(0)).sum()
        return out.view(B, T, D), lb


_SPARSE_MOE_COMPILE_DISABLED = False


def disable_sparse_moe_compilation() -> None:
    """Keep the grouped-GEMM MoE forward eager inside ``torch.compile`` graphs.

    ``torch.compiler.disable`` imports Dynamo/Inductor, which eager training
    never needs; call this right before compiling a model that uses MoE.
    """
    global _SPARSE_MOE_COMPILE_DISABLED
    if _SPARSE_MOE_COMPILE_DISABLED:
        return
    SparseMoEFFN.forward = torch.compiler.disable(SparseMoEFFN.forward)
    _SPARSE_MOE_COMPILE_DISABLED = True


# ---------------------------------------------------------------------------
# Transformer block with adaLN-zero conditioning
# ---------------------------------------------------------------------------
def _flex_attention_lse(q, k, v, block_mask):
    """FlexAttention output plus its logsumexp, across torch versions."""
    kernel = _flex_attention_kernel()
    if kernel is None:
        raise ValueError(
            "quiet attention received a FlexAttention block mask but "
            "flex_attention is unavailable; pass the explicit boolean "
            "attention mask instead"
        )
    if AuxRequest is not None:
        out, aux = kernel(
            q, k, v, block_mask=block_mask, return_aux=AuxRequest(lse=True)
        )
        return out, aux.lse
    out, lse = kernel(q, k, v, block_mask=block_mask, return_lse=True)
    return out, lse


def _quiet_attention(q, k, v, mask, block_mask=None):
    """Attention with a softmax\u2081 (QuietAttention) normaliser.

    ``softmax1(s)_i = exp(s_i) / (1 + sum_j exp(s_j))`` is exactly vanilla
    softmax over one extra zero score: ``exp(0) = 1`` joins the denominator
    and the matching zero value leaves the numerator alone.  Appending the
    virtual key/value per call costs one extra column and keeps SDPA's fused
    kernels.  A head whose real scores are all very negative therefore
    returns ~0 -- it can abstain -- instead of being forced to spread weight
    over the visible keys.  This is the outlier-suppression property from
    Evan Miller (2023) and the Qualcomm "Quantizable Transformers" paper.

    FlexAttention already computes the logsumexp, so the same result follows
    from ``out * exp(lse)/(exp(lse)+1) = out * sigmoid(lse)`` with no extra
    key column.  Fully masked rows give ``lse = -inf`` and an exact zero
    output, where vanilla softmax attention would produce NaN.
    """
    if block_mask is not None:
        out, lse = _flex_attention_lse(q, k, v, block_mask)
        return out * torch.sigmoid(lse.to(out.dtype)).unsqueeze(-1)

    if mask is not None:
        # A mask whose last axis already includes the null column is accepted
        # as-is; that lets MarianaLM build the causal mask once per forward
        # instead of every block copying it.  Any other length is a bug in the
        # caller, not something to guess around.
        keys = k.shape[-2]
        if mask.shape[-1] == keys:
            # Bool masks spell "attend" as True; additive masks use 0.0.
            sink = (
                mask.new_ones(mask.shape[:-1] + (1,))
                if mask.dtype == torch.bool
                else mask.new_zeros(mask.shape[:-1] + (1,))
            )
            mask = torch.cat([mask, sink], dim=-1)
        elif mask.shape[-1] != keys + 1:
            raise ValueError(
                f"quiet attention mask has {mask.shape[-1]} columns for "
                f"{keys} keys; expected {keys} or {keys + 1} with the null key"
            )
    # K and V share one null row: same shape, dtype and device by construction.
    null = k.new_zeros(k.shape[:-2] + (1, k.shape[-1]))
    k = torch.cat([k, null], dim=-2)
    v = torch.cat([v, null], dim=-2)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
    )


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.head_dim
        self.nh = cfg.n_heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.o = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.ln1 = RMSNorm(cfg.dim)
        self.ln2 = RMSNorm(cfg.dim)
        if cfg.use_moe:
            self.mlp = SparseMoEFFN(cfg)
        else:
            self.mlp = SwiGLU(cfg)
        self.dropout = nn.Dropout(cfg.dropout)
        if cfg.use_latent and cfg.latent_saint and cfg.latent_diffusion:
            self.latent_attn = LatentCrossAttention(cfg)
        if cfg.use_adaln:
            # produces (scale1, shift1, gate1, scale2, shift2, gate2) deltas
            self.adaln = nn.Linear(cfg.dim, 6 * cfg.dim, bias=True)
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)

    def _modulate(self, h, scale, shift):
        # addcmul fuses the scale-and-shift into one kernel; the naive form
        # materialised a temporary for (1 + scale) and then a second one for
        # the product on every block of every forward.
        return torch.addcmul(shift, h, 1.0 + scale)

    def forward(
        self,
        x,
        cond,                 # (B, T, dim) adaLN delta (0 at time bucket 0)
        angles_pos,
        angles_time,
        times,
        mask=None,            # bool (B,1,T,S), True = attend
        kv_cache=None,
        return_kv=False,
        block_mask=None,      # FlexAttention BlockMask (full-seq training only)
        rope=None,            # shared (cos, sin), computed once by MarianaLM
        latent_memory=None,
        latent_memory_mask=None,
        draft_mask=None,
        causal_attn: bool = False,
        cond_table=None,      # (n_time_buckets, dim) shared per-bucket delta
    ):
        B, T, _ = x.shape
        lb = None
        conditioned = cond is not None or cond_table is not None

        if cond_table is not None:
            # ``times`` selects one of a small number of bucket vectors, so
            # projecting the bucket table once per block replaces a token-sized
            # dim -> 6*dim GEMM (and its backward) with a tiny GEMM plus lookup.
            mod_table = F.linear(cond_table, self.adaln.weight)
            index = times.clamp(0, mod_table.shape[0] - 1)
            mod = F.embedding(index, mod_table)
            s1, b1, g1, s2, b2, g2 = mod.chunk(6, dim=-1)
        elif cond is not None:
            # ``cond`` is already relative to the t=0 baseline, so the linear
            # bias cancels and is omitted: ``adaln(cond) - bias`` equals
            # ``cond @ W.T``.  When the caller asserts zero conditioning the
            # whole projection is skipped (the AR path uses an exact identity).
            mod = F.linear(cond, self.adaln.weight)
            s1, b1, g1, s2, b2, g2 = mod.chunk(6, dim=-1)
        else:
            s1 = b1 = g1 = s2 = b2 = g2 = 0.0

        residual = x
        h = self._modulate(self.ln1(x), s1, b1) if conditioned else self.ln1(x)

        qkv = self.qkv(h).view(B, T, 3, self.nh, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # absolute positions: new tokens start after the cached prefix
        if isinstance(kv_cache, KVCacheLayer):
            cached_length = kv_cache.length
        else:
            cached_length = kv_cache[0].shape[2] if kv_cache is not None else 0
        off = cached_length
        ap = angles_pos[off : off + T]

        if rope is None:
            rope = precompute_rope(ap, angles_time, times)
        q = apply_rope(q, ap, angles_time, times, rope)
        k = apply_rope(k, ap, angles_time, times, rope)

        if isinstance(kv_cache, KVCacheLayer):
            if return_kv:
                # Decode writes the new rows once; no prefix copy.
                k, v = kv_cache.extend(k, v)
            else:
                # Draft/verify passes are read-only: extend attention over a
                # temporary view without committing block tokens to the cache.
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
        elif kv_cache is not None:
            ck, cv = kv_cache
            k = torch.cat([ck, k], dim=2)
            v = torch.cat([cv, v], dim=2)

        if self.cfg.quiet_attention:
            out = _quiet_attention(q, k, v, mask, block_mask)
        elif block_mask is not None and (kernel := _flex_attention_kernel()) is not None:
            out = kernel(q, k, v, block_mask=block_mask)
        elif causal_attn and cached_length == 0:
            # No mask tensor at all: SDPA can dispatch this to the fused
            # FlashAttention kernel instead of the memory-efficient mask path.
            # A growable cache is present but empty during prefill, so decide
            # from its length rather than from ``kv_cache is None``.
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=True
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
            )
        out = out.transpose(1, 2).contiguous().view(B, T, self.cfg.dim)
        out = self.o(out)
        gated = self.dropout(out)
        x = (
            torch.addcmul(residual, gated, 1.0 + g1)
            if conditioned else residual + gated
        )

        if latent_memory is not None:
            if not hasattr(self, "latent_attn"):
                raise ValueError("latent memory requires a SAINT diffusion model")
            if latent_memory_mask is None or draft_mask is None:
                raise ValueError("latent memory mask and draft mask are required")
            x = self.latent_attn(x, latent_memory, latent_memory_mask, draft_mask)

        residual = x
        h = self._modulate(self.ln2(x), s2, b2) if conditioned else self.ln2(x)
        if isinstance(self.mlp, SparseMoEFFN):
            mlp_out, lb = self.mlp(h)
        else:
            mlp_out = self.mlp(h)
        gated = self.dropout(mlp_out)
        x = (
            torch.addcmul(residual, gated, 1.0 + g2)
            if conditioned else residual + gated
        )

        if return_kv:
            return x, (k, v), lb
        return x, lb


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class MarianaLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        if cfg.latent_topdown and not (cfg.use_latent and cfg.latent_saint):
            raise ValueError(
                "latent_topdown requires a SAINT model (use_latent=True and "
                "latent_saint=True); train with --latent-v2 or disable it"
            )
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.time_emb = nn.Embedding(cfg.n_time_buckets, cfg.dim)
        self.region_emb = nn.Embedding(2, cfg.dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.dim, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, cfg.dim)
        )

        self.pre = nn.ModuleList([Block(cfg) for _ in range(cfg.n_pre)])
        self.core = nn.ModuleList([Block(cfg) for _ in range(cfg.n_core)])
        self.post = nn.ModuleList([Block(cfg) for _ in range(cfg.n_post)])

        self.ln = RMSNorm(cfg.dim)
        self.verifier = nn.Linear(cfg.dim, 1, bias=False)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        self.mtp_head = (
            nn.Linear(cfg.dim, cfg.vocab_size, bias=False) if cfg.use_mtp else None
        )

        # --- private latent alphabet ------------------------------------------
        # These parameters are deliberately outside the byte vocabulary: the
        # symbols can only be emitted into the thought channel, never as text,
        # and the exported AR path never touches them.
        if cfg.use_latent:
            self.thought_bos = nn.Parameter(torch.empty(cfg.dim))
            self.thought_pos = nn.Embedding(cfg.n_thoughts, cfg.dim)
            if cfg.latent_saint:
                self.n_latent_parents = (
                    cfg.n_thoughts + cfg.latent_block_size - 1
                ) // cfg.latent_block_size
                self.codebook = nn.Embedding(cfg.n_latent_symbols + 2, cfg.dim)
                self.latent_head = nn.Linear(
                    cfg.dim, cfg.n_latent_symbols + 1, bias=False
                )
                self.continuous_head = nn.Linear(
                    cfg.dim, 2 * cfg.latent_continuous_slots * cfg.dim
                )
                self.continuous_pos = nn.Embedding(
                    cfg.n_thoughts * cfg.latent_continuous_slots, cfg.dim
                )
                self.continuous_norm = RMSNorm(cfg.dim)
                self.latent_refiners = nn.ModuleList(
                    LatentRefinerBlock(cfg) for _ in range(cfg.latent_refine_steps)
                )
                self.parent_proj = nn.Linear(2 * cfg.dim, cfg.dim)
                self.parent_pos = nn.Embedding(self.n_latent_parents, cfg.dim)
                self.parent_codebook = nn.Embedding(cfg.n_latent_symbols, cfg.dim)
                self.parent_head = nn.Linear(cfg.dim, cfg.n_latent_symbols, bias=False)
                self.parent_readout = nn.Linear(cfg.dim, cfg.n_latent_symbols, bias=False)
                self.grammar_pair = nn.Linear(3 * cfg.dim, cfg.dim)
                self.grammar_head = nn.Linear(
                    cfg.dim, cfg.n_latent_symbols + 1, bias=False
                )
                self.order_head = nn.Linear(3 * cfg.dim, 2)
                self.latent_value = nn.Sequential(
                    nn.Linear(cfg.dim, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, 1)
                )
                self.latent_type = nn.Embedding(3, cfg.dim)
                if cfg.latent_topdown:
                    # Zero-gated parent -> child readout.  The scalar gate keeps
                    # the initial forward identical to the flat SAINT memory;
                    # the projection starts learning once the gate leaves zero.
                    self.parent_to_child = nn.Linear(cfg.dim, cfg.dim, bias=False)
                    self.parent_gate = nn.Parameter(torch.zeros(1))
            else:
                self.codebook = nn.Embedding(cfg.n_latent_symbols, cfg.dim)
                self.latent_head = nn.Linear(cfg.dim, cfg.n_latent_symbols, bias=False)

        head_dim = cfg.head_dim
        position_len = cfg.ctx_len * 2
        if cfg.use_latent and cfg.latent_saint:
            memory_len = (
                cfg.n_thoughts * (1 + cfg.latent_continuous_slots)
                + self.n_latent_parents
            )
            position_len = max(
                position_len, memory_len + cfg.ctx_len - cfg.n_thoughts
            )
        ap, at = build_rope_angles(
            head_dim, position_len, cfg.n_time_buckets,
            cfg.rope_base_pos, cfg.rope_base_time,
        )
        self.register_buffer("angles_pos", ap, persistent=False)
        self.register_buffer("angles_time", at, persistent=False)

        self.apply(self._init_weights)
        self._rescale_residual_init()
        if cfg.use_latent:
            nn.init.normal_(self.thought_bos, std=0.02)
        # Attach CF-LoopT only after the shared model has been initialised. Its
        # construction consumes RNG, and doing it earlier would give a same-seed
        # CF run different shared weights than its baseline arm.
        self.cf_loopt = CrossFrequencyLoop(cfg) if cfg.cf_loopt else None

    # -- init -----------------------------------------------------------------
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # re-assert adaLN-zero after generic init
        for blk in list(self.pre) + list(self.core) + list(self.post):
            if self.cfg.use_adaln:
                nn.init.zeros_(blk.adaln.weight)
                nn.init.zeros_(blk.adaln.bias)

    def _rescale_residual_init(self):
        # GPT-2 style: shrink residual-path output projections by depth
        if self.cfg.n_layers <= 0:
            return
        scale = 0.02 / (2 * self.cfg.n_layers) ** 0.5
        for blk in list(self.pre) + list(self.core) + list(self.post):
            nn.init.normal_(blk.o.weight, std=scale)
            if isinstance(blk.mlp, SwiGLU):
                nn.init.normal_(blk.mlp.fc3.weight, std=scale)
            else:
                nn.init.normal_(blk.mlp.down, std=scale)

    # -- conditioning -----------------------------------------------------------
    def _baseline_time_features(self):
        """``time_mlp(t=0)`` for the relative conditioning.

        Decoding calls this once per generated token while the weights are
        frozen.  Under ``torch.inference_mode`` on CUDA the result is cached and
        invalidated by parameter version, which removes two tiny GEMMs and a
        SiLU launch from every cached step.  Training (and CPU, where the tuple
        bookkeeping is not cheaper than the arithmetic) always recomputes it so
        the graph stays exact.
        """
        weight = self.time_emb.weight
        if not (torch.is_inference_mode_enabled() and weight.is_cuda):
            return self.time_mlp(weight[0])
        tracked = (
            weight,
            self.time_mlp[0].weight, self.time_mlp[0].bias,
            self.time_mlp[2].weight, self.time_mlp[2].bias,
        )
        key = tuple((id(t), t._version) for t in tracked)
        cached = getattr(self, "_baseline_time_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        value = self.time_mlp(weight[0])
        self._baseline_time_cache = (key, value)
        return value

    def _cond_delta(self, times):
        """adaLN input relative to the t=0 baseline (exact identity at t=0)."""
        emb = self.time_emb(times.clamp(0, self.cfg.n_time_buckets - 1))
        return self.time_mlp(emb) - self._baseline_time_features()

    def _cond_table(self):
        """Per-bucket adaLN input relative to the t=0 baseline.

        The conditioning depends only on the discrete time bucket, so evaluating
        the time MLP once over the bucket table and indexing by ``times`` is
        equivalent to evaluating it on every token and avoids a token-sized
        GEMM (plus its backward) on every step.
        """
        baseline = self._baseline_time_features()
        table = self.time_mlp(self.time_emb.weight) - baseline
        # Bucket 0 is the t=0 baseline, which must be an exact identity.
        return torch.cat((table.new_zeros(1, table.shape[-1]), table[1:]), dim=0)

    # -- forward ------------------------------------------------------------------
    def blocks_for_loops(self, n_loops: int):
        return list(self.pre) + list(self.core) * n_loops + list(self.post)

    def forward(
        self,
        tokens=None,
        times=None,
        region=None,
        mask=None,
        kv_cache=None,
        return_kv=False,
        n_loops=None,
        block_mask=None,
        halt_tol: float = 0.0,
        exit_threshold: float = 0.0,
        need_hidden: bool = False,
        input_embeds=None,
        latent_memory=None,
        latent_memory_mask=None,
        return_loop_logits: bool = False,
        causal_attn: bool = False,
        grow_cache: bool = False,
        need_verify: bool = True,
        zero_conditioning: bool = False,
    ):
        """Returns ``(logits, verify, extras)``.

        Pass either integer ``tokens`` or pre-embedded ``input_embeds``.  The
        latter is how latent symbols enter the model: they are vectors from the
        private codebook rather than rows of the byte embedding table.

        ``extras`` may contain ``kv`` (a list of ``(k, v)`` pairs, or a
        :class:`GrowingKVCache` when ``grow_cache`` is set), ``hidden`` (final
        normalised hidden states), ``loop_logits`` (intermediate CF-LoopT
        probes when ``return_loop_logits`` is set), ``loop_exit_logits``
        (the matching halting logits) and ``moe_lb`` (summed load-balancing
        loss).

        ``grow_cache`` opts into preallocated, doubling KV storage for cached
        decoding: ``extend`` writes only the new rows instead of concatenating
        the whole prefix on every token.  It requires ``return_kv`` for the
        prefill pass that creates the cache.

        ``causal_attn`` lets a caller pass the exact causal mask as a flag
        instead of a tensor.  The fused FlashAttention kernel is substantially
        faster than the masked memory-efficient path, and the math is
        identical because ``is_causal=True`` is the same lower-triangular
        mask.  It cannot be combined with a KV cache, whose query/key lengths
        differ and need an explicit alignment mask.

        ``need_verify=False`` skips the auxiliary verifier head.  Generation
        and latent preprocessing never read it, and the head is otherwise one
        extra projection per call; training keeps the default ``True``.

        ``zero_conditioning`` asserts that every ``times`` and ``region`` entry
        is zero.  The relative embeddings and the adaLN delta are then exactly
        zero, so the whole per-block modulation projection is skipped.  This is
        the clean AR path used by generation and latent decoding; callers that
        cannot guarantee it must leave the default ``False``.
        """
        if causal_attn and kv_cache is not None:
            raise ValueError(
                "causal_attn cannot be combined with a KV cache; pass the "
                "explicit attention mask used by cached decoding instead"
            )
        if grow_cache and not return_kv and kv_cache is None:
            raise ValueError(
                "grow_cache requires return_kv on the pass that creates the cache"
            )
        if grow_cache and kv_cache is not None and not isinstance(kv_cache, GrowingKVCache):
            raise ValueError(
                "grow_cache cannot extend a list cache; omit it or pass the "
                "GrowingKVCache returned by a previous prefill"
            )
        if n_loops is None:
            n_loops = self.cfg.max_loops
        n_loops = int(n_loops)
        if n_loops < 1:
            raise ValueError(f"n_loops must be at least 1; got {n_loops}")
        if self.cf_loopt is not None and n_loops > self.cfg.max_loops:
            raise ValueError(
                f"n_loops must be between 1 and max_loops "
                f"({self.cfg.max_loops}) for CF-LoopT; got {n_loops}"
            )
        if (kv_cache is not None or return_kv) and n_loops != self.cfg.max_loops:
            raise ValueError(
                "KV-cached forward passes must use n_loops == max_loops "
                f"({self.cfg.max_loops}) so every flattened layer has exactly "
                f"one cache entry; got {n_loops}"
            )
        if return_loop_logits and self.cf_loopt is None:
            raise ValueError(
                "return_loop_logits requires a CF-LoopT model (cfg.cf_loopt=True)"
            )
        if halt_tol < 0.0:
            raise ValueError(f"halt_tol must be zero or greater; got {halt_tol}")
        if not 0.0 <= exit_threshold <= 1.0:
            raise ValueError(
                f"exit_threshold must be between 0 and 1; got {exit_threshold}"
            )
        if exit_threshold > 0.0 and self.cf_loopt is None:
            raise ValueError(
                "exit_threshold requires a CF-LoopT model (cfg.cf_loopt=True)"
            )
        if input_embeds is not None and tokens is not None:
            raise ValueError("pass either tokens or input_embeds, not both")
        if input_embeds is None and tokens is None:
            raise ValueError("tokens or input_embeds is required")
        if times is None or region is None:
            raise ValueError("times and region are required")

        # Embeddings are defined *relative* to the t=0 / region=0 baseline, so
        # the committed/AR path uses exactly tok_emb (+ nothing else) and the
        # tied LM head is exact.  This is what makes the AR path losslessly
        # exportable as a vanilla LLaMA-architecture model.
        base = self.tok_emb(tokens) if tokens is not None else input_embeds
        cond_table = None
        if zero_conditioning:
            # Relative embeddings are exactly zero for the clean AR path.
            x = base
            cond = None
        else:
            # Build the delta tables (tiny: buckets x dim) instead of
            # subtracting the baseline from every (batch, time, dim) row.
            time_delta = self.time_emb.weight - self.time_emb.weight[0]
            region_delta = self.region_emb.weight - self.region_emb.weight[0]
            x = (
                base
                + F.embedding(times.clamp(0, self.cfg.n_time_buckets - 1), time_delta)
                + F.embedding(region, region_delta)
            )
            cond = None
            cond_table = self._cond_table() if self.cfg.use_adaln else None

        if self.cfg.quiet_attention and causal_attn:
            # ``is_causal=True`` cannot reserve the extra null-key column, so
            # materialise the extended lower-triangular mask once for this
            # forward; every block reuses it instead of copying its own.
            T = x.shape[1]
            causal = torch.ones(T, T + 1, dtype=torch.bool, device=x.device).tril()
            causal[:, -1] = True  # the null key is visible to every query
            mask = causal.unsqueeze(0).unsqueeze(0)
            causal_attn = False

        extras: dict = {}
        growing_input = isinstance(kv_cache, GrowingKVCache)
        if return_kv:
            if growing_input:
                new_cache = kv_cache
            elif grow_cache:
                new_cache = GrowingKVCache(len(self.blocks_for_loops(n_loops)))
            else:
                new_cache = []
        else:
            new_cache = None
        moe_lb = 0.0
        layer = 0
        if growing_input:
            off = kv_cache.length
        else:
            off = kv_cache[0][0].shape[2] if kv_cache is not None and len(kv_cache) else 0
        required_positions = off + x.shape[1]
        angles_pos = self.angles_pos
        if required_positions > angles_pos.shape[0]:
            angles_pos, _ = build_rope_angles(
                self.cfg.head_dim, required_positions, self.cfg.n_time_buckets,
                self.cfg.rope_base_pos, self.cfg.rope_base_time,
            )
            angles_pos = angles_pos.to(device=x.device, dtype=self.angles_pos.dtype)
        rope = precompute_rope(
            angles_pos[off:required_positions], self.angles_time, times
        )
        # One cast for the whole forward: the draft mask was recomputed inside
        # every block, which is a full tensor allocation per layer per loop.
        # It is only read by SAINT's draft cross-attention.
        draft_mask = region.bool() if latent_memory is not None else None

        def run_block(block, x, cache):
            nonlocal moe_lb, layer
            if return_kv:
                x, kv, lb = block(
                    x, cond, angles_pos, self.angles_time, times,
                    mask, cache, True, block_mask, rope,
                    latent_memory, latent_memory_mask, draft_mask,
                    causal_attn, cond_table,
                )
                if not isinstance(new_cache, GrowingKVCache):
                    new_cache.append(kv)
            else:
                x, lb = block(
                    x, cond, angles_pos, self.angles_time, times,
                    mask, cache, False, block_mask, rope,
                    latent_memory, latent_memory_mask, draft_mask,
                    causal_attn, cond_table,
                )
            if lb is not None:
                moe_lb = moe_lb + lb
            layer += 1
            return x

        def cache_for(_layer):
            if isinstance(kv_cache, GrowingKVCache):
                return kv_cache.layer(_layer)
            if isinstance(new_cache, GrowingKVCache):
                return new_cache.layer(_layer)
            return kv_cache[_layer] if kv_cache is not None else None

        for blk in self.pre:
            x = run_block(blk, x, cache_for(layer))

        # Never halt while a KV cache is involved: the cache length must
        # always match the canonical depth (pre + core*max_loops + post).
        # The learned exit policy is likewise cache-free and eval-only; a
        # random or uncalibrated head must not change training forwards.
        can_halt = (
            halt_tol > 0.0 and kv_cache is None and not return_kv and not self.training
        )
        can_exit = (
            exit_threshold > 0.0
            and self.cf_loopt is not None
            and kv_cache is None
            and not return_kv
            and not self.training
        )
        x_prev = None
        slow = x
        loop_logits = []
        loop_exit_logits = []
        for loop_index in range(n_loops):
            if self.cf_loopt is not None:
                x = self.cf_loopt.prepare(x, base, loop_index)
            for blk in self.core:
                x = run_block(blk, x, cache_for(layer))
            if self.cf_loopt is not None:
                x, slow = self.cf_loopt.couple(x, slow, loop_index)
                # The final loop is scored after the post blocks and the main
                # LM loss; probes cover the depths that would otherwise exit
                # without supervision. The exit head shares the probe hidden
                # state so agreement and halting are calibrated on one view.
                if loop_index < n_loops - 1 and (return_loop_logits or can_exit):
                    hidden = self.ln(x)
                    exit_logits = self.cf_loopt.exit_head(hidden).squeeze(-1)
                    if return_loop_logits:
                        loop_logits.append(self.lm_head(hidden))
                        loop_exit_logits.append(exit_logits)
                    if can_exit and float(
                        torch.sigmoid(exit_logits).mean()
                    ) >= exit_threshold:
                        break
            if can_halt:
                if x_prev is not None and (x - x_prev).abs().max().item() < halt_tol:
                    break
                x_prev = x

        for blk in self.post:
            x = run_block(blk, x, cache_for(layer))

        h = self.ln(x)
        logits = self.lm_head(h)
        verify = self.verifier(h).squeeze(-1) if need_verify else None
        if return_kv:
            extras["kv"] = new_cache
        if need_hidden:
            extras["hidden"] = h
        if return_loop_logits:
            extras["loop_logits"] = loop_logits
            extras["loop_exit_logits"] = loop_exit_logits
        if isinstance(moe_lb, torch.Tensor):
            extras["moe_lb"] = moe_lb
        return logits, verify, extras
