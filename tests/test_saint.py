"""SAINT adaptive hierarchical thought: policy, grammar, memory, and AR/export invariance."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from mariana import saint
from mariana.cli import cfg_from_args, parse_args
from mariana.config import Config
from mariana.export.compat import to_llama_state
from mariana.export.onnx_export import ARWrapper
import mariana.generate as generation
from mariana.latent import generate_latent, latent_batch_loss, summarize
from mariana.model import MarianaLM
from mariana.saint import (
    _attention_mask,
    _cached_byte_forward,
    build_memory,
    make_grammar_batch,
    memory_prefill,
    prompt_memory,
)
from mariana.train import make_causal_mask


def tiny_cfg() -> Config:
    return Config(
        ctx_len=64,
        dim=32,
        n_heads=4,
        n_pre=1,
        n_core=1,
        n_post=1,
        max_loops=1,
        block_size=8,
        mlp_mult=2,
        use_latent=True,
        latent_saint=True,
        n_latent_symbols=16,
        n_thoughts=4,
        latent_min_thoughts=1,
        latent_local_window=8,
        latent_continuous_slots=2,
        latent_refine_steps=1,
        latent_recall_prob=0.0,
        latent_grammar_prob=0.0,
        latent_window_dropout=0.0,
    )


def test_saint_shapes_masks_and_hierarchy():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    context = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        sym = summarize(model, context, cfg, torch.device("cpu"))
        memory, memory_mask = build_memory(model, sym, cfg)

    N, S, C = cfg.n_thoughts, cfg.n_latent_symbols, cfg.latent_continuous_slots
    assert sym["symbols"].shape == (2, N)
    assert sym["logits"].shape == (2, N, S + 1)
    assert sym["continuous"].shape == (2, N, C, cfg.dim)
    assert sym["parent_symbols"].shape == (2, model.n_latent_parents)
    assert sym["lengths"].dtype == torch.long
    torch.testing.assert_close(sym["lengths"], sym["content_mask"].sum(dim=1))
    expected_parents = (sym["lengths"] + cfg.latent_block_size - 1) // cfg.latent_block_size
    torch.testing.assert_close(sym["parent_mask"].sum(dim=1), expected_parents)
    expected_memory = sym["lengths"] * (1 + C) + expected_parents
    torch.testing.assert_close(memory_mask.sum(dim=1), expected_memory)
    assert int(sym["symbols"].max()) <= S + 1
    assert torch.isfinite(memory).all()


def test_eos_is_real_and_stops_encoder_and_generation():
    cfg = replace(tiny_cfg(), n_thoughts=5, latent_min_thoughts=2)
    model = MarianaLM(cfg).eval()

    def force_eos(_module, _args, output):
        output = output.clone()
        output[..., cfg.n_latent_symbols] = 10.0
        return output

    handle = model.latent_head.register_forward_hook(force_eos)
    try:
        context = torch.randint(0, 256, (2, 24))
        with torch.no_grad():
            sym = summarize(model, context, cfg, torch.device("cpu"))
        assert sym["n_steps"] == 3
        assert sym["terminated"].all()
        torch.testing.assert_close(sym["lengths"], torch.full((2,), 2))
        assert (sym["symbols"][:, 2] == cfg.n_latent_symbols).all()
        assert (sym["symbols"][:, 3:] == cfg.n_latent_symbols + 1).all()
        assert sym["content_mask"][:, :2].all()
        assert not sym["content_mask"][:, 2:].any()

        out, symbols, stats = generate_latent(
            model, b"HELLO", cfg, torch.device("cpu"),
            max_new_tokens=2, temperature=0.0,
        )
    finally:
        handle.remove()
    assert len(out) == 2
    assert symbols.shape == (1, 3)  # two content actions plus EOS
    assert stats["n_thoughts"] == 2
    assert stats["max_thoughts"] == 5
    assert stats["stopped"] is True
    assert stats["n_steps"] == 3


def test_minimum_length_eos_has_finite_grammar_and_policy_losses():
    cfg = replace(tiny_cfg(), latent_min_thoughts=2)
    model = MarianaLM(cfg).train()

    def force_eos(_module, _args, output):
        result = output * 0.0
        result[..., cfg.n_latent_symbols] = 10.0
        return result

    handle = model.latent_head.register_forward_hook(force_eos)
    try:
        x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
        losses = latent_batch_loss(model, x, cfg, torch.device("cpu"), training=True)
    finally:
        handle.remove()
    assert float(losses["lat_len"]) == 2.0
    for key in ("lat_grammar", "lat_rl", "lat_total"):
        assert torch.isfinite(losses[key]), key
    losses["lat_total"].backward()
    assert torch.isfinite(model.latent_head.weight.grad).all()


def test_cached_decode_preserves_masked_memory_and_matches_full_forward():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()

    def force_eos(_module, _args, output):
        output = output.clone()
        output[..., cfg.n_latent_symbols] = 10.0
        return output

    handle = model.latent_head.register_forward_hook(force_eos)
    try:
        with torch.no_grad():
            sym = summarize(
                model, torch.randint(0, 256, (1, 24)), cfg, torch.device("cpu")
            )
            memory, memory_mask = build_memory(model, sym, cfg)
            local = torch.randint(0, 256, (1, cfg.latent_local_window))
            local[:, 0] = cfg.bos_token
            token = torch.tensor([[65]])
            byte_in = torch.cat([local, token], dim=1)
            emb = torch.cat([memory, model.tok_emb(byte_in)], dim=1)
            zeros = torch.zeros(1, emb.shape[1], dtype=torch.long)
            full, _, _ = model(
                input_embeds=emb, times=zeros, region=zeros,
                mask=_attention_mask(memory_mask, byte_in.shape[1]),
            )
            _, kv, _ = memory_prefill(model, memory, memory_mask, local, cfg)
            cached, _, _ = _cached_byte_forward(
                model, token, kv, memory_mask, byte_in.shape[1]
            )
    finally:
        handle.remove()
    assert not memory_mask.all(), "test requires EOS/PAD memory positions"
    torch.testing.assert_close(cached[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)


def test_all_saint_losses_backpropagate():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).train()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    losses = latent_batch_loss(model, x, cfg, torch.device("cpu"), training=True)
    for key in (
        "lat_cont", "lat_grammar", "lat_pair", "lat_order", "lat_hier",
        "lat_rl", "lat_value", "lat_reward", "lat_kl", "lat_len", "lat_total",
    ):
        assert torch.isfinite(losses[key]), key
    losses["lat_total"].backward()
    for parameter in (
        model.latent_head.weight,
        model.codebook.weight,
        model.continuous_head.weight,
        model.parent_head.weight,
        model.parent_readout.weight,
        model.grammar_pair.weight,
        model.order_head.weight,
        model.latent_value[-1].weight,
    ):
        assert parameter.grad is not None
        assert parameter.grad.abs().sum() > 0


def test_policy_gradient_alone_trains_symbol_policy_including_eos_row():
    cfg = tiny_cfg()
    for name in (
        "w_latent", "w_latent_entropy", "w_latent_grammar", "w_latent_hierarchy",
        "w_latent_value", "w_latent_kl", "w_latent_policy_entropy", "w_moe_lb",
    ):
        setattr(cfg, name, 0.0)
    cfg.w_latent_rl = 1.0
    model = MarianaLM(cfg).train()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    losses = latent_batch_loss(model, x, cfg, torch.device("cpu"), training=True)
    torch.testing.assert_close(losses["lat_total"], losses["lat_rl"])
    losses["lat_total"].backward()
    grad = model.latent_head.weight.grad
    assert grad is not None and grad.abs().sum() > 0
    assert grad[cfg.n_latent_symbols].abs().sum() > 0
    parent_grad = model.parent_head.weight.grad
    assert parent_grad is not None and parent_grad.abs().sum() > 0


def test_synthetic_curriculum_memory_does_not_condition_natural_diffusion():
    cfg = replace(
        tiny_cfg(), n_latent_symbols=256, n_thoughts=8,
        latent_local_window=12, latent_recall_pairs=2,
        latent_continuous_slots=1, latent_refine_steps=0,
        latent_recall_prob=1.0,
    )
    model = MarianaLM(cfg).train()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    recall = latent_batch_loss(model, x, cfg, torch.device("cpu"), training=True)
    assert float(recall["lat_recall"]) == 1.0
    assert recall["diffusion_memory"] is None
    assert recall["diffusion_memory_mask"] is None

    cfg.latent_recall_prob = 0.0
    cfg.latent_grammar_prob = 1.0
    grammar = latent_batch_loss(model, x, cfg, torch.device("cpu"), training=True)
    assert float(grammar["lat_grammar_task"]) == 1.0
    assert grammar["diffusion_memory"] is None

    cfg.latent_grammar_prob = 0.0
    natural = latent_batch_loss(
        model, x, cfg, torch.device("cpu"), cutoff=32, training=False
    )
    assert natural["diffusion_memory"] is not None
    assert natural["diffusion_memory_mask"] is not None


def test_compositional_grammar_batch_computes_exact_operator_results():
    cfg = replace(
        tiny_cfg(), n_latent_symbols=256, n_thoughts=8,
        latent_local_window=12, latent_recall_pairs=2,
    )
    key_scores = torch.arange(240, dtype=torch.float32).unsqueeze(0)
    order_scores = torch.tensor([[0.1, 0.2]])
    values = torch.tensor([[10, 20]])
    right_indices = torch.tensor([[0, 1]])
    operations = torch.tensor([[0, 3]])
    with (
        patch("mariana.saint.torch.rand", side_effect=[key_scores, order_scores]),
        patch(
            "mariana.saint.torch.randint",
            side_effect=[values, right_indices, operations],
        ),
        patch("mariana.saint.random.randint", side_effect=[30, 5]),
    ):
        x, cutoff = make_grammar_batch(1, cfg, torch.device("cpu"), cfg.ctx_len)

    assert cutoff == 30
    assert x.shape == (1, 32)
    # Left queries reverse the table; right operands independently use [0, 1].
    torch.testing.assert_close(x[0, 5:9], torch.tensor([255, 10, 254, 20]))
    torch.testing.assert_close(
        x[0, 18:24], torch.tensor([254, 1, 255, 255, 4, 254])
    )
    assert x[0, 18] != x[0, 20] and x[0, 21] != x[0, 23]
    # Query 0: 20 XOR 10 = 30. Query 1: rotate 10 left by (20 & 7) = 160.
    torch.testing.assert_close(x[0, cutoff:], torch.tensor([30, 160]))


def test_channel_dropout_never_removes_both_channels():
    cfg = replace(tiny_cfg(), latent_discrete_dropout=1.0, latent_continuous_dropout=1.0)
    model = MarianaLM(cfg).eval()
    context = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        sym = summarize(model, context, cfg, torch.device("cpu"), training=True)
        _, mask = build_memory(model, sym, cfg, training=True)
    N, C = cfg.n_thoughts, cfg.latent_continuous_slots
    assert not mask[:, :N].any()
    assert not mask[:, N + N * C:].any()
    assert mask[:, N:N + N * C].any(dim=1).all()


def test_long_prompt_uses_same_slice_for_memory_and_ar():
    cfg = replace(tiny_cfg(), latent_continuous_slots=1, latent_refine_steps=0)
    model = MarianaLM(cfg).eval()
    seen = {}

    def memory_spy(model, prompt, cfg, device, *args, **kwargs):
        result = prompt_memory(model, prompt, cfg, device, *args, **kwargs)
        seen["memory"] = result[3][0, 1:].tolist()
        return result

    real_prefill = generation.prefill

    def prefill_spy(model, tokens, device, cfg, **kwargs):
        seen["ar"] = tokens[0, 1:].tolist()
        return real_prefill(model, tokens, device, cfg, **kwargs)

    with (
        patch("mariana.saint.prompt_memory", side_effect=memory_spy),
        patch("mariana.generate.prefill", side_effect=prefill_spy),
    ):
        generation.draft_refine_verify(
            model, bytes(range(100)), max_new_tokens=2, n_steps=1,
            temperature=0.0, draft_temperature=0.0,
            device=torch.device("cpu"), cfg=cfg,
        )
    expected = list(range(48, 100))
    assert seen["memory"] == expected
    assert seen["ar"] == expected


def test_extended_memory_training_and_generation_beyond_position_table():
    cfg = replace(
        tiny_cfg(), n_thoughts=20, latent_continuous_slots=4,
        latent_refine_steps=0,
    )
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (1, cfg.ctx_len + 1))
    losses = latent_batch_loss(
        model, x, cfg, torch.device("cpu"), cutoff=27, training=False,
    )
    assert torch.isfinite(losses["lat_total"])
    assert model.angles_pos.shape[0] >= 154

    model.eval()
    out, _, _ = generate_latent(
        model, b"HELLO", cfg, torch.device("cpu"),
        max_new_tokens=cfg.ctx_len, temperature=0.0,
    )
    assert len(out) == cfg.ctx_len


def test_critic_loss_is_independent_of_policy_gradient_switch():
    cfg = replace(tiny_cfg(), w_latent_rl=0.0, w_latent_value=0.5)
    model = MarianaLM(cfg).train()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    losses = latent_batch_loss(model, x, cfg, torch.device("cpu"), training=True)
    assert float(losses["lat_rl"].detach()) == 0.0
    assert float(losses["lat_value"].detach()) > 0.0
    losses["lat_total"].backward()
    grad = model.latent_value[-1].weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_latent_cross_attention_is_draft_only():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    for block in list(model.pre) + list(model.core) + list(model.post):
        with torch.no_grad():
            block.latent_attn.gate.fill_(0.1)
    tokens = torch.randint(0, 256, (2, 12))
    memory = torch.randn(2, 6, cfg.dim)
    memory_mask = torch.ones(2, 6, dtype=torch.bool)
    causal = make_causal_mask(12).unsqueeze(0).unsqueeze(0)
    zeros = torch.zeros(2, 12, dtype=torch.long)
    ones = torch.ones(2, 12, dtype=torch.long)
    with torch.no_grad():
        clean, _, _ = model(tokens, zeros, zeros, causal)
        clean_conditioned, _, _ = model(
            tokens, zeros, zeros, causal,
            latent_memory=memory, latent_memory_mask=memory_mask,
        )
        draft, _, _ = model(tokens, ones, ones, causal)
        draft_conditioned, _, _ = model(
            tokens, ones, ones, causal,
            latent_memory=memory, latent_memory_mask=memory_mask,
        )
    torch.testing.assert_close(clean, clean_conditioned, atol=0.0, rtol=0.0)
    assert not torch.allclose(draft, draft_conditioned)


def test_saint_ar_path_and_llama_export_are_unchanged():
    cfg = tiny_cfg()
    plain_cfg = replace(cfg, use_latent=False, latent_saint=False)
    plain = MarianaLM(plain_cfg).eval()
    saint = MarianaLM(cfg).eval()
    plain_sd = plain.state_dict()
    common = {
        key: value for key, value in saint.state_dict().items()
        if key in plain_sd and plain_sd[key].shape == value.shape
    }
    plain.load_state_dict(common, strict=False)
    tokens = torch.randint(0, 256, (1, 12))
    zeros = torch.zeros(1, 12, dtype=torch.long)
    causal = make_causal_mask(12).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        expected, _, _ = plain(tokens, zeros, zeros, causal)
        actual, _, _ = saint(tokens, zeros, zeros, causal)
        wrapped = ARWrapper(saint)(tokens)
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual, wrapped, atol=1e-5, rtol=1e-5)
    llama = to_llama_state(saint.state_dict(), cfg)
    assert "token_embd.weight" in llama
    assert not any("parent" in key or "continuous" in key for key in llama)


def test_saint_v2_ar_path_and_llama_export_are_unchanged():
    """The v2 tree must stay off the AR path and out of the LLaMA state."""
    cfg = replace(
        tiny_cfg(), latent_topdown=True, latent_prefix_prob=0.5,
        latent_parent_only_prob=0.1, w_latent_code_recon=0.05,
    )
    plain_cfg = replace(
        cfg, use_latent=False, latent_saint=False, latent_topdown=False
    )
    plain = MarianaLM(plain_cfg).eval()
    model = MarianaLM(cfg).eval()
    plain_sd = plain.state_dict()
    common = {
        key: value for key, value in model.state_dict().items()
        if key in plain_sd and plain_sd[key].shape == value.shape
    }
    plain.load_state_dict(common, strict=False)
    tokens = torch.randint(0, 256, (1, 12))
    zeros = torch.zeros(1, 12, dtype=torch.long)
    causal = make_causal_mask(12).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        expected, _, _ = plain(tokens, zeros, zeros, causal)
        actual, _, _ = model(tokens, zeros, zeros, causal)
        wrapped = ARWrapper(model)(tokens)
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual, wrapped, atol=1e-5, rtol=1e-5)
    llama = to_llama_state(model.state_dict(), cfg)
    assert not any(
        "parent_to_child" in key or "parent_gate" in key for key in llama
    )


def test_cli_opts_into_saint_and_preserves_legacy_config():
    args = parse_args(["train", "--latent"])
    assert cfg_from_args(args).latent_saint
    args = parse_args(["train", "--latent", "--latent-legacy"])
    assert not cfg_from_args(args).latent_saint
    args = parse_args(["train", "--latent", "--no-latent-diffusion"])
    assert not cfg_from_args(args).latent_diffusion
    assert not Config.from_dict({"use_latent": True}).latent_saint


def test_grammar_next_symbol_loss_targets_the_sampled_step():
    logits = torch.zeros(1, 3, 4)
    logits[0, 0, 1] = 30.0
    logits[0, 1, 2] = 30.0
    logits[0, 2, 3] = 30.0
    symbols = torch.tensor([[1, 2, 3]])
    actions = torch.ones(1, 3, dtype=torch.bool)
    loss = saint._next_symbol_loss(logits, symbols, actions, eos=3)
    assert float(loss) < 1e-4
    shifted = saint._next_symbol_loss(
        logits[:, :-1], symbols[:, 1:], actions[:, 1:], eos=3
    )
    assert float(shifted) > 10.0


def test_order_loss_ignores_equal_adjacent_symbols():
    cfg = tiny_cfg()
    model = MarianaLM(cfg)
    B, N, eos = 1, 3, cfg.n_latent_symbols
    sym = {
        "grammar_logits": torch.randn(B, N, eos + 1),
        "action_mask": torch.ones(B, N, dtype=torch.bool),
        "content_mask": torch.ones(B, N, dtype=torch.bool),
        "symbols": torch.zeros(B, N, dtype=torch.long),
        "symbol_embeds": torch.randn(B, N, cfg.dim),
        "parent_symbols": torch.zeros(B, model.n_latent_parents, dtype=torch.long),
        "parent_logits": torch.randn(B, model.n_latent_parents, eos),
        "parent_mask": torch.ones(B, model.n_latent_parents, dtype=torch.bool),
    }
    _, pair, order = saint._grammar_losses(model, sym, cfg)
    assert torch.isfinite(pair)
    assert float(order.detach()) == 0.0


def test_grammar_batch_skips_windows_too_narrow_for_a_triple():
    cfg = replace(tiny_cfg(), latent_local_window=2)
    assert make_grammar_batch(2, cfg, torch.device("cpu"), cfg.ctx_len) is None


def test_over_subscribed_latent_curricula_are_rejected():
    cfg = replace(tiny_cfg(), latent_recall_prob=1.0, latent_grammar_prob=1.0)
    model = MarianaLM(cfg)
    with pytest.raises(ValueError, match="at most 1"):
        latent_batch_loss(
            model, torch.zeros(1, cfg.ctx_len, dtype=torch.long),
            cfg, torch.device("cpu"),
        )


def test_saint_memory_context_stays_before_the_diffusion_draft(monkeypatch):
    cfg = replace(
        tiny_cfg(), latent_recall_prob=0.0, latent_grammar_prob=0.0,
        latent_discrete_dropout=0.0, latent_continuous_dropout=0.0,
    )
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    floor = cfg.n_thoughts + cfg.latent_local_window + 1
    calls = []

    def upper(_low, high):
        calls.append((_low, high))
        return high

    monkeypatch.setattr(saint.random, "randint", upper)
    result = latent_batch_loss(
        model, x, cfg, torch.device("cpu"), training=True, diffusion_floor=floor,
    )
    assert result["context_len"] <= floor
    assert result["diffusion_memory"] is not None
    assert calls and all(high <= floor for _, high in calls)


def test_saint_memory_is_dropped_when_the_draft_precedes_the_context():
    cfg = replace(tiny_cfg(), latent_recall_prob=0.0, latent_grammar_prob=0.0)
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len))
    floor = cfg.n_thoughts + cfg.latent_local_window - 2
    result = latent_batch_loss(
        model, x, cfg, torch.device("cpu"), training=True, diffusion_floor=floor,
    )
    assert result["context_len"] > floor
    assert result["diffusion_memory"] is None
    assert result["diffusion_memory_mask"] is None


# ---------------------------------------------------------------------------
# SAINT v2: prefix training, hierarchy dropout, top-down tree, code readout
# ---------------------------------------------------------------------------
def test_saint_v2_prefix_training_truncates_memory_and_pads_masks():
    cfg = replace(tiny_cfg(), latent_prefix_prob=1.0)
    model = MarianaLM(cfg).train()
    context = torch.randint(0, 256, (2, 24))
    with patch("mariana.saint.random.random", return_value=0.0), \
         patch("mariana.saint.random.randint", return_value=1):
        sym = saint.summarize_saint(
            model, context, cfg, torch.device("cpu"), True, 1.0
        )
    assert sym["n_steps"] == 1
    assert sym["lengths"].max() <= 1
    # The prefix is a real cut, not a view that still leaks later thoughts.
    assert not sym["action_mask"][:, 1:].any()
    assert not sym["content_mask"][:, 1:].any()
    assert not sym["parent_mask"][:, 1:].any()

    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    model.zero_grad()
    with patch("mariana.saint.random.random", return_value=0.0), \
         patch("mariana.saint.random.randint", return_value=1):
        result = saint.latent_batch_loss_saint(
            model, x, cfg, torch.device("cpu")
        )
    assert torch.isfinite(result["lat_total"])
    assert float(result["lat_steps"]) == 1.0
    result["lat_total"].backward()


def test_saint_v2_parent_only_dropout_keeps_the_hierarchy():
    cfg = replace(
        tiny_cfg(), latent_parent_only_prob=1.0,
        latent_discrete_dropout=0.0, latent_continuous_dropout=0.0,
    )
    model = MarianaLM(cfg).eval()
    context = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        sym = saint.summarize_saint(
            model, context, cfg, torch.device("cpu"), False, 0.0
        )
        _, mask = build_memory(model, sym, cfg, training=True)
    N, C = cfg.n_thoughts, cfg.latent_continuous_slots
    assert not mask[:, :N].any()
    assert not mask[:, N:N + N * C].any()
    assert mask[:, N + N * C:].any(dim=1).all()


def test_saint_v2_topdown_is_zero_gated_then_live():
    torch.manual_seed(0)
    base_cfg = tiny_cfg()
    base = MarianaLM(base_cfg).eval()
    top_cfg = replace(tiny_cfg(), latent_topdown=True)
    top = MarianaLM(top_cfg).eval()
    missing, unexpected = top.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {
        "parent_gate", "parent_to_child.weight",
    }
    assert top.parent_gate.item() == 0.0

    context = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        before = saint.summarize_saint(
            base, context, base_cfg, torch.device("cpu"), False, 0.0
        )
        gated = saint.summarize_saint(
            top, context, top_cfg, torch.device("cpu"), False, 0.0
        )
    torch.testing.assert_close(
        gated["continuous"], before["continuous"], atol=0.0, rtol=0.0
    )

    top.train()
    with torch.no_grad():
        top.parent_gate.fill_(0.5)
    live = saint.summarize_saint(
        top, context, top_cfg, torch.device("cpu"), True, 1.0
    )
    live["continuous"].pow(2).mean().backward()
    assert top.parent_gate.grad is not None
    assert top.parent_to_child.weight.grad is not None
    assert top.parent_to_child.weight.grad.abs().sum() > 0

    with torch.no_grad():
        changed = saint.summarize_saint(
            top, context, top_cfg, torch.device("cpu"), False, 0.0
        )
    assert not torch.allclose(gated["continuous"], changed["continuous"])


def test_saint_v2_is_autocast_safe():
    """The fp32 top-down gate must not promote the bf16 memory."""
    cfg = replace(
        tiny_cfg(), latent_topdown=True, w_latent_code_recon=0.05
    )
    model = MarianaLM(cfg).train()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = saint.latent_batch_loss_saint(
            model, x, cfg, torch.device("cpu")
        )
    assert torch.isfinite(result["lat_total"])
    assert result["lat_total"].dtype == torch.float32
    result["lat_total"].backward()
    assert model.parent_gate.grad is not None


def test_saint_v2_parent_code_reconstruction_reaches_the_codebook():
    cfg = replace(tiny_cfg(), w_latent_code_recon=0.5, latent_topdown=True)
    model = MarianaLM(cfg).train()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    result = saint.latent_batch_loss_saint(
        model, x, cfg, torch.device("cpu")
    )
    assert torch.isfinite(result["lat_hier_code"])
    assert float(result["lat_hier_code"].detach()) > 0.0
    assert "lat_gate" in result and result["lat_gate"].abs() < 1.0
    model.zero_grad()
    result["lat_hier_code"].backward()
    grad = model.parent_codebook.weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_saint_v2_new_parameters_are_opt_in():
    plain = MarianaLM(tiny_cfg())
    plain_keys = plain.state_dict()
    assert "parent_gate" not in plain_keys
    assert not any("parent_to_child" in key for key in plain_keys)

    top = MarianaLM(replace(tiny_cfg(), latent_topdown=True))
    top_keys = top.state_dict()
    assert "parent_gate" in top_keys
    assert "parent_to_child.weight" in top_keys


def test_saint_v2_cli_and_config_round_trip():
    v2 = cfg_from_args(parse_args(["train", "--latent-v2"]))
    assert v2.use_latent and v2.latent_saint
    assert v2.latent_topdown
    assert v2.latent_prefix_prob == pytest.approx(0.5)
    assert v2.latent_parent_only_prob == pytest.approx(0.1)
    assert v2.w_latent_code_recon == pytest.approx(0.05)
    restored = Config.from_dict(v2.to_dict())
    assert restored.latent_topdown
    assert restored.latent_prefix_prob == pytest.approx(0.5)

    plain = cfg_from_args(parse_args(["train", "--latent"]))
    assert not plain.latent_topdown
    assert plain.latent_prefix_prob == 0.0
    assert not Config.from_dict({}).latent_topdown

    overridden = cfg_from_args(parse_args([
        "train", "--latent-v2", "--latent-prefix-prob", "0.25",
        "--latent-parent-only-prob", "0.0", "--w-latent-code-recon", "1.0",
    ]))
    assert overridden.latent_prefix_prob == pytest.approx(0.25)
    assert overridden.latent_parent_only_prob == 0.0
    assert overridden.w_latent_code_recon == pytest.approx(1.0)

    with pytest.raises(SystemExit, match="drop --latent-legacy"):
        cfg_from_args(parse_args(["train", "--latent-v2", "--latent-legacy"]))
    with pytest.raises(SystemExit, match="require --latent"):
        cfg_from_args(parse_args(["train", "--latent-topdown"]))


def test_saint_v2_rejects_invalid_knobs():
    context = torch.randint(0, 256, (1, 24))
    for field, value, match in (
        ("latent_prefix_prob", 1.5, "latent_prefix_prob"),
        ("latent_parent_only_prob", -0.1, "latent_parent_only_prob"),
        ("w_latent_code_recon", -1.0, "w_latent_code_recon"),
    ):
        cfg = replace(tiny_cfg(), **{field: value})
        model = MarianaLM(cfg)
        with pytest.raises(ValueError, match=match):
            saint.summarize_saint(
                model, context, cfg, torch.device("cpu"), False, 0.0
            )

    with pytest.raises(ValueError, match="requires a SAINT model"):
        MarianaLM(replace(tiny_cfg(), latent_saint=False, latent_topdown=True))

    legacy = replace(tiny_cfg(), latent_saint=False, latent_prefix_prob=0.5)
    legacy_model = MarianaLM(legacy)
    with pytest.raises(ValueError, match="requires the SAINT path"):
        saint.summarize_saint(
            legacy_model, context, legacy, torch.device("cpu"), False, 0.0
        )
