"""The DRV-LM model: forward shapes, KV-cache exactness, recurrent depth."""

from __future__ import annotations

import pytest
import torch

from mariana.config import Config
from mariana.model import GrowingKVCache, MarianaLM
from mariana.train import make_block_mask


def tiny_cfg() -> Config:
    return Config(
        ctx_len=32, dim=64, n_heads=4, n_pre=1, n_core=1, n_post=1,
        max_loops=2, block_size=16, mlp_mult=2,
    )


def test_forward_shapes():
    cfg = tiny_cfg()
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    times = torch.zeros(2, cfg.ctx_len, dtype=torch.long)
    region = torch.zeros(2, cfg.ctx_len, dtype=torch.long)
    mask = make_block_mask(cfg.ctx_len, 16, cfg.block_size).unsqueeze(0).unsqueeze(0)
    logits, verify, extras = model(x, times, region, mask, need_hidden=True)
    assert logits.shape == (2, cfg.ctx_len, cfg.vocab_size)
    assert verify.shape == (2, cfg.ctx_len)
    assert "hidden" in extras


def test_causal_attention_flag_matches_the_explicit_mask():
    """``causal_attn`` must be exactly the lower-triangular mask.

    The trainer uses the flag so SDPA can launch FlashAttention; the explicit
    mask path remains the reference and the export/generation fallback.
    """
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    causal = torch.tril(torch.ones(cfg.ctx_len, cfg.ctx_len)).bool().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        flagged, _, _ = model(x, zeros, zeros, None, causal_attn=True)
        explicit, _, _ = model(x, zeros, zeros, causal)
    torch.testing.assert_close(flagged, explicit, atol=1e-4, rtol=1e-4)


def test_causal_attention_flag_is_rejected_with_a_kv_cache():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (1, 4))
    zeros = torch.zeros_like(x)
    with torch.no_grad():
        with pytest.raises(ValueError, match="cannot be combined with a KV cache"):
            model(x, zeros, zeros, None, kv_cache=[], causal_attn=True)


def test_causal_flag_prefill_produces_an_exact_kv_cache():
    """The flag is allowed with ``return_kv`` and keeps cached decode exact."""
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    T = 12
    x = torch.randint(0, 256, (1, T))
    zeros = torch.zeros(1, T, dtype=torch.long)
    with torch.no_grad():
        full, _, _ = model(x, zeros, zeros, None, causal_attn=True)
        t0 = torch.zeros(1, 6, dtype=torch.long)
        logits, _, ex = model(
            x[:, :6], t0, t0, None, return_kv=True, causal_attn=True
        )
        kv = ex["kv"]
        outs = [logits[:, -1]]
        for i in range(6, T):
            tok = x[:, i : i + 1]
            t1 = torch.zeros(1, 1, dtype=torch.long)
            m1 = torch.ones(1, 1, 1, i + 1, dtype=torch.bool)
            logits, _, ex = model(tok, t1, t1, m1, kv_cache=kv, return_kv=True)
            kv = ex["kv"]
            outs.append(logits[:, -1])
        cached = torch.stack(outs, dim=1)
    torch.testing.assert_close(cached, full[:, 5:T], atol=1e-4, rtol=1e-4)


def test_growable_cache_matches_a_full_forward_and_grows():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    T = cfg.ctx_len
    x = torch.randint(0, 256, (1, T))
    zeros = torch.zeros(1, T, dtype=torch.long)
    with torch.no_grad():
        full, _, _ = model(x, zeros, zeros, None, causal_attn=True)
        logits, _, extras = model(
            x[:, :2], zeros[:, :2], zeros[:, :2], None,
            return_kv=True, causal_attn=True, grow_cache=True,
        )
        kv = extras["kv"]
        assert isinstance(kv, GrowingKVCache) and len(kv) == cfg.n_layers
        outs = [logits[:, -1]]
        for i in range(2, T):
            mask = torch.ones(1, 1, 1, i + 1, dtype=torch.bool)
            t1 = torch.zeros(1, 1, dtype=torch.long)
            logits, _, extras = model(
                x[:, i : i + 1], t1, t1, mask, kv_cache=kv, return_kv=True
            )
            kv = extras["kv"]
            outs.append(logits[:, -1])
        cached = torch.stack(outs, dim=1)
    assert kv.length == T
    torch.testing.assert_close(cached, full[:, 1:T], atol=1e-4, rtol=1e-4)

    # Truncating moves the logical end back; the next write reuses the buffer.
    with torch.no_grad():
        kv.truncate(6)
        first_mask = torch.ones(1, 1, 1, 7, dtype=torch.bool)
        t1 = torch.zeros(1, 1, dtype=torch.long)
        first, _, _ = model(
            x[:, 6:7], t1, t1, first_mask, kv_cache=kv, return_kv=True
        )
        kv.truncate(6)
        second, _, _ = model(
            x[:, 6:7], t1, t1, first_mask, kv_cache=kv, return_kv=True
        )
    torch.testing.assert_close(first[:, -1], second[:, -1], atol=1e-5, rtol=1e-5)


def test_growable_cache_rejects_a_list_cache():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (1, 4))
    zeros = torch.zeros_like(x)
    with torch.no_grad(), pytest.raises(ValueError, match="cannot extend a list cache"):
        model(x, zeros, zeros, None, kv_cache=[], return_kv=True, grow_cache=True)


def test_kv_cache_consistency():
    """Cached decode must match a full forward pass (AR path exactness)."""
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    T = 12
    x = torch.randint(0, 256, (1, T))
    zeros = torch.zeros(1, T, dtype=torch.long)
    causal = torch.tril(torch.ones(T, T)).bool().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        full_logits, _, _ = model(x, zeros, zeros, causal)
        # prefill first half, decode rest token by token
        t0 = torch.zeros(1, 6, dtype=torch.long)
        m0 = torch.tril(torch.ones(6, 6)).bool().unsqueeze(0).unsqueeze(0)
        logits, _, ex = model(x[:, :6], t0, t0, m0, return_kv=True)
        kv = ex["kv"]
        outs = [logits[:, -1]]
        for i in range(6, T):
            tok = x[:, i : i + 1]
            t1 = torch.zeros(1, 1, dtype=torch.long)
            m1 = torch.ones(1, 1, 1, i + 1, dtype=torch.bool)
            logits, _, ex = model(tok, t1, t1, m1, kv_cache=kv, return_kv=True)
            kv = ex["kv"]
            outs.append(logits[:, -1])
        cached = torch.stack(outs, dim=1)  # logits at positions 5..T-1
    torch.testing.assert_close(cached, full_logits[:, 5:T], atol=1e-4, rtol=1e-4)


def test_loop_dropout_and_halting():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (1, cfg.ctx_len))
    zeros = torch.zeros(1, cfg.ctx_len, dtype=torch.long)
    causal = torch.tril(torch.ones(cfg.ctx_len, cfg.ctx_len)).bool().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        for n in (1, 2):
            logits, _, _ = model(x, zeros, zeros, causal, n_loops=n)
            assert logits.shape[-1] == cfg.vocab_size
        logits, _, _ = model(x, zeros, zeros, causal, halt_tol=1e-3)
        assert torch.isfinite(logits).all()


def test_zero_block_model_initializes_without_dividing_by_zero():
    cfg = Config(
        ctx_len=16, dim=32, n_heads=4, n_pre=0, n_core=0, n_post=0,
        max_loops=1, block_size=8, mlp_mult=2,
    )
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (1, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    causal = torch.tril(torch.ones(cfg.ctx_len, cfg.ctx_len)).bool().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits, _, _ = model(x, zeros, zeros, causal)
    assert logits.shape == (1, cfg.ctx_len, cfg.vocab_size)
    assert torch.isfinite(logits).all()
