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
* Fused **RMSNorm** and RoPE cosine/sine tables computed once per forward and
  shared by Q, K, and every block (explicit RMSNorm retained for ONNX export).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cf_loopt import CrossFrequencyLoop
from .config import Config
from .rope import apply_rope, build_rope_angles, precompute_rope

try:  # FlexAttention is available in torch >= 2.5
    from torch.nn.attention.flex_attention import flex_attention

    HAS_FLEX = True
except Exception:  # pragma: no cover
    flex_attention = None
    HAS_FLEX = False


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
        # The gate projection is consumed only by this product, so the fused
        # in-place SiLU avoids a full-size temporary and one kernel launch.
        return self.fc3(F.silu(self.fc1(x), inplace=True) * self.fc2(x))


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
    # residual path around them.
    @torch.compiler.disable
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
            # ``gate`` is a view of the split GEMM output, so it must not be
            # modified in place.
            hidden = F.silu(gate) * up
            sorted_out = grouped_mm.apply(hidden, self.down, offsets)
            sorted_weights = top_w.reshape(-1)[order]
            out = torch.zeros_like(flat)
            out.index_add_(
                0, order // self.k, sorted_out * sorted_weights.unsqueeze(-1)
            )
        else:
            out = torch.zeros_like(flat)
            for e in range(self.n_experts):
                sel = top_i == e
                idx, slot = sel.nonzero(as_tuple=True)
                if idx.numel() == 0:
                    continue
                xe = flat[idx]
                he = F.silu(xe @ self.gate[e]) * (xe @ self.up[e])
                ye = he @ self.down[e]
                out.index_add_(0, idx, ye * top_w[idx, slot].unsqueeze(-1))

        f = counts.float() / counts.sum().clamp_min(1.0)
        lb = self.n_experts * (f * probs.mean(0)).sum()
        return out.view(B, T, D), lb


# ---------------------------------------------------------------------------
# Transformer block with adaLN-zero conditioning
# ---------------------------------------------------------------------------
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
    ):
        B, T, _ = x.shape
        lb = None

        if self.cfg.use_adaln:
            # ``cond`` is already relative to the t=0 baseline.  Subtract the
            # linear bias as well: otherwise a trained bias would make the
            # modulation non-identity at t=0 and break lossless AR export.
            mod = self.adaln(cond)
            if self.adaln.bias is not None:
                mod = mod - self.adaln.bias
            s1, b1, g1, s2, b2, g2 = mod.chunk(6, dim=-1)
        else:
            s1 = b1 = g1 = s2 = b2 = g2 = 0.0

        residual = x
        h = self._modulate(self.ln1(x), s1, b1) if self.cfg.use_adaln else self.ln1(x)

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

        if block_mask is not None and HAS_FLEX:
            out = flex_attention(q, k, v, block_mask=block_mask)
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
            if self.cfg.use_adaln else residual + gated
        )

        if latent_memory is not None:
            if not hasattr(self, "latent_attn"):
                raise ValueError("latent memory requires a SAINT diffusion model")
            if latent_memory_mask is None or draft_mask is None:
                raise ValueError("latent memory mask and draft mask are required")
            x = self.latent_attn(x, latent_memory, latent_memory_mask, draft_mask)

        residual = x
        h = self._modulate(self.ln2(x), s2, b2) if self.cfg.use_adaln else self.ln2(x)
        if isinstance(self.mlp, SparseMoEFFN):
            mlp_out, lb = self.mlp(h)
        else:
            mlp_out = self.mlp(h)
        gated = self.dropout(mlp_out)
        x = (
            torch.addcmul(residual, gated, 1.0 + g2)
            if self.cfg.use_adaln else residual + gated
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
    def _cond_delta(self, times):
        """adaLN input relative to the t=0 baseline (exact identity at t=0)."""
        emb = self.time_emb(times.clamp(0, self.cfg.n_time_buckets - 1))
        base = self.time_emb.weight[0]
        return self.time_mlp(emb) - self.time_mlp(base)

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
        x = base + (
            self.time_emb(times.clamp(0, self.cfg.n_time_buckets - 1))
            - self.time_emb.weight[0]
        ) + (self.region_emb(region) - self.region_emb.weight[0])
        cond = self._cond_delta(times) if self.cfg.use_adaln else None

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

        def run_block(block, x, cache):
            nonlocal moe_lb, layer
            if return_kv:
                x, kv, lb = block(
                    x, cond, angles_pos, self.angles_time, times,
                    mask, cache, True, block_mask, rope,
                    latent_memory, latent_memory_mask, region.bool(),
                    causal_attn,
                )
                if not isinstance(new_cache, GrowingKVCache):
                    new_cache.append(kv)
            else:
                x, lb = block(
                    x, cond, angles_pos, self.angles_time, times,
                    mask, cache, False, block_mask, rope,
                    latent_memory, latent_memory_mask, region.bool(),
                    causal_attn,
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
        verify = self.verifier(h).squeeze(-1)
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
