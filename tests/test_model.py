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


def test_adaln_bucket_table_matches_token_conditioning():
    """Projecting the 64-entry bucket table once is the token-level identity."""
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    times = torch.randint(0, cfg.n_time_buckets, (2, cfg.ctx_len))
    table = model._cond_table()
    token = model._cond_delta(times)
    assert torch.equal(table[0], torch.zeros_like(table[0]))
    torch.testing.assert_close(table[times], token, atol=1e-6, rtol=1e-6)
    block = model.pre[0]
    x = torch.randn(2, cfg.ctx_len, cfg.dim)
    angles_pos = model.angles_pos[: cfg.ctx_len]
    with torch.no_grad():
        bucketed, _ = block(
            x, None, angles_pos, model.angles_time, times, cond_table=table
        )
        explicit, _ = block(
            x, token, angles_pos, model.angles_time, times
        )
    torch.testing.assert_close(bucketed, explicit, atol=1e-6, rtol=1e-6)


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


def test_need_verify_false_skips_only_the_verifier_head():
    """Generation discards ``verify``; skipping it must not change logits."""
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    with torch.no_grad():
        logits, verify, _ = model(x, zeros, zeros)
        skipped, no_verify, _ = model(x, zeros, zeros, need_verify=False)
    assert verify is not None and verify.shape == (2, cfg.ctx_len)
    assert no_verify is None
    torch.testing.assert_close(skipped, logits, atol=0.0, rtol=0.0)


def test_zero_conditioning_shortcut_is_an_exact_ar_identity():
    """The AR fast path must skip adaLN without changing a single value."""
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    with torch.no_grad():
        reference = model(x, zeros, zeros)[0]
        shortcut = model(x, zeros, zeros, zero_conditioning=True)[0]
    torch.testing.assert_close(shortcut, reference, atol=0.0, rtol=0.0)


def test_region_embedding_is_applied_relative_to_its_baseline():
    """Shifting both rows keeps the delta; only the relative offset is read."""
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (1, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    region = torch.zeros_like(x)
    region[:, 1::2] = 1
    with torch.no_grad():
        before = model(x, zeros, region)[0]
        model.region_emb.weight[0].add_(3.0)
        model.region_emb.weight[1].add_(3.0)
        after = model(x, zeros, region)[0]
    torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-5)


def test_inference_baseline_conditioning_cache_tracks_weight_updates():
    """A cached ``time_mlp(t=0)`` must not survive an in-place weight change."""
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    # adaLN is zero-initialised; give it signal so the conditioning is read.
    with torch.no_grad():
        for block in model.blocks_for_loops(1):
            block.adaln.weight.normal_(std=0.02)
    x = torch.randint(0, 256, (1, cfg.ctx_len))
    times = torch.zeros_like(x)
    times[:, 1::2] = 2  # a non-zero bucket makes the adaLN delta non-zero
    region = torch.zeros_like(x)
    with torch.inference_mode():
        before = model(x, times, region)[0]
        cached = model(x, times, region)[0]
        model.time_mlp[2].weight.add_(0.5)
        after = model(x, times, region)[0]
    torch.testing.assert_close(cached, before, atol=0.0, rtol=0.0)
    assert not torch.equal(after, before)


# ---------------------------------------------------------------------------
# QuietAttention (softmax1)
# ---------------------------------------------------------------------------
def quiet_cfg() -> Config:
    cfg = tiny_cfg()
    cfg.quiet_attention = True
    return cfg


def test_quiet_attention_matches_the_softmax_one_reference():
    """The sink column is exactly softmax1, including a fully masked row."""
    from mariana.model import _quiet_attention

    torch.manual_seed(0)
    B, H, T, S, D = 2, 3, 5, 7, 4
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    mask = torch.rand(B, 1, T, S) > 0.25
    mask[0, 0, 0] = False  # one row has no visible keys at all
    out = _quiet_attention(q, k, v, mask)

    scores = q @ k.transpose(-1, -2) / (D ** 0.5)
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.exp()
    reference = (weights @ v) / (weights.sum(-1, keepdim=True) + 1.0)
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)

    # Vanilla softmax would produce NaN here; quiet attention abstains at 0.
    assert torch.isfinite(out[0, 0, 0]).all()
    assert out[0, 0, 0].abs().max() == 0.0


def test_quiet_attention_rejects_a_mismatched_mask():
    from mariana.model import _quiet_attention

    q = torch.randn(1, 1, 2, 4)
    k = torch.randn(1, 1, 5, 4)
    v = torch.randn(1, 1, 5, 4)
    with pytest.raises(ValueError, match=r"expected 5 or 6"):
        _quiet_attention(q, k, v, torch.ones(1, 1, 2, 3, dtype=torch.bool))


def test_quiet_attention_is_opt_in_and_changes_the_trained_function():
    torch.manual_seed(0)
    plain_cfg = tiny_cfg()
    assert not plain_cfg.quiet_attention
    assert not Config.from_dict({}).quiet_attention

    plain = MarianaLM(plain_cfg).eval()
    quiet = MarianaLM(quiet_cfg()).eval()
    quiet.load_state_dict(plain.state_dict())  # no new parameters

    x = torch.randint(0, 256, (2, plain_cfg.ctx_len))
    zeros = torch.zeros_like(x)
    with torch.no_grad():
        before = plain(x, zeros, zeros, causal_attn=True)[0]
        after = quiet(x, zeros, zeros, causal_attn=True)[0]
    assert not torch.allclose(before, after, atol=1e-3, rtol=1e-3)


def test_quiet_attention_causal_flag_matches_the_explicit_sink_mask():
    cfg = quiet_cfg()
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    T = cfg.ctx_len
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    with torch.no_grad():
        flagged = model(x, zeros, zeros, None, causal_attn=True)[0]
        explicit = model(x, zeros, zeros, causal.unsqueeze(0).unsqueeze(0))[0]
    torch.testing.assert_close(flagged, explicit, atol=1e-5, rtol=1e-5)


def test_quiet_attention_kv_cache_matches_a_full_forward():
    cfg = quiet_cfg()
    model = MarianaLM(cfg).eval()
    T = 12
    x = torch.randint(0, 256, (1, T))
    zeros = torch.zeros(1, T, dtype=torch.long)
    with torch.no_grad():
        full, _, _ = model(x, zeros, zeros, None, causal_attn=True)
        t0 = torch.zeros(1, 6, dtype=torch.long)
        logits, _, extras = model(
            x[:, :6], t0, t0, None, return_kv=True, causal_attn=True
        )
        kv = extras["kv"]
        outs = [logits[:, -1]]
        for i in range(6, T):
            tok = x[:, i : i + 1]
            t1 = torch.zeros(1, 1, dtype=torch.long)
            m1 = torch.ones(1, 1, 1, i + 1, dtype=torch.bool)
            logits, _, extras = model(tok, t1, t1, m1, kv_cache=kv, return_kv=True)
            kv = extras["kv"]
            outs.append(logits[:, -1])
        cached = torch.stack(outs, dim=1)
    torch.testing.assert_close(cached, full[:, 5:T], atol=1e-4, rtol=1e-4)


def test_quiet_attention_gradients_reach_the_qkv_projection():
    cfg = quiet_cfg()
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    mask = make_block_mask(cfg.ctx_len, 16, cfg.block_size)
    logits, _, _ = model(x, zeros, zeros, mask.unsqueeze(0).unsqueeze(0))
    logits.float().pow(2).mean().backward()
    grad = model.pre[0].qkv.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_quiet_attention_flex_attention_matches_the_explicit_mask():
    """The LSE rescale keeps FlexAttention's kernel while staying exact."""
    pytest.importorskip("torch.nn.attention.flex_attention")
    from mariana.model import HAS_FLEX

    if not HAS_FLEX:
        pytest.skip("FlexAttention is unavailable")
    from mariana.train import build_flex_block_mask

    cfg = quiet_cfg()
    model = MarianaLM(cfg).eval()
    T = 16
    x = torch.randint(0, 256, (2, T))
    zeros = torch.zeros_like(x)
    block_mask = build_flex_block_mask(
        torch.tensor([T, T]), T, cfg.block_size, torch.device("cpu")
    )
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    with torch.no_grad():
        flexed = model(x, zeros, zeros, None, block_mask=block_mask)[0]
        explicit = model(x, zeros, zeros, causal.unsqueeze(0).unsqueeze(0))[0]
    torch.testing.assert_close(flexed, explicit, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SDPA parity")
def test_quiet_attention_fused_sdpa_matches_the_reference_on_cuda():
    """The sink column must survive PyTorch's fused CUDA attention backends."""
    from mariana.model import _quiet_attention

    torch.manual_seed(0)
    B, H, T, S, D = 2, 4, 16, 16, 32
    q = torch.randn(B, H, T, D, device="cuda")
    k = torch.randn(B, H, S, D, device="cuda")
    v = torch.randn(B, H, S, D, device="cuda")
    mask = torch.tril(torch.ones(T, S, dtype=torch.bool, device="cuda"))
    out = _quiet_attention(q, k, v, mask.unsqueeze(0).unsqueeze(0))
    scores = q @ k.transpose(-1, -2) / (D ** 0.5)
    weights = scores.masked_fill(~mask, float("-inf")).exp()
    reference = (weights @ v) / (weights.sum(-1, keepdim=True) + 1.0)
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)
