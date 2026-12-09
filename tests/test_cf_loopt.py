"""CF-LoopT: cross-frequency loop state, depth sampling and any-depth probes."""

from __future__ import annotations

import math
import random

import pytest
import torch

from mariana.cf_loopt import (
    cf_loop_losses,
    cf_parameter_count,
    sample_loop_count,
)
from mariana.cli import cfg_from_args, cmd_train, parse_args
from mariana.config import Config
from mariana.device import Amp
from mariana.generate import ar_generate, draft_refine_verify
from mariana.model import MarianaLM
from mariana.train import (
    corrupt_batch,
    hybrid_losses,
    make_causal_mask,
    save_checkpoint,
    train as train_model,
    train_step,
)


def tiny_cfg(**overrides) -> Config:
    values = dict(
        ctx_len=32,
        dim=64,
        n_heads=4,
        n_pre=1,
        n_core=1,
        n_post=1,
        max_loops=2,
        block_size=8,
        mlp_mult=2,
        fast_train=True,
        loop_dropout=False,
    )
    values.update(overrides)
    return Config(**values)


def causal_mask(cfg: Config) -> torch.Tensor:
    return make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0)


def test_cf_loopt_is_off_by_default():
    assert not Config().cf_loopt
    model = MarianaLM(tiny_cfg())
    assert model.cf_loopt is None
    assert not any(key.startswith("cf_loopt.") for key in model.state_dict())


def test_zero_initialised_cf_loopt_matches_the_baseline_forward():
    """Every new CF path is zero-gated, so warm starts begin at the base model."""
    baseline_cfg = tiny_cfg(cf_loopt=False)
    torch.manual_seed(0)
    baseline = MarianaLM(baseline_cfg).eval()

    cf_cfg = tiny_cfg(cf_loopt=True)
    torch.manual_seed(1)
    model = MarianaLM(cf_cfg).eval()
    incompatible = model.load_state_dict(baseline.state_dict(), strict=False)
    assert incompatible.unexpected_keys == []
    assert all(key.startswith("cf_loopt.") for key in incompatible.missing_keys)

    x = torch.randint(0, 256, (2, cf_cfg.ctx_len))
    zeros = torch.zeros_like(x)
    with torch.no_grad():
        expected, _, _ = baseline(x, zeros, zeros, causal_mask(cf_cfg))
        actual, _, _ = model(x, zeros, zeros, causal_mask(cf_cfg))
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(model.cf_loopt.film) == 0

    # The exit head is auxiliary: calibrating it must not move the main path.
    with torch.no_grad():
        model.cf_loopt.exit_head.bias.fill_(5.0)
        biased, _, _ = model(x, zeros, zeros, causal_mask(cf_cfg))
    torch.testing.assert_close(biased, expected, atol=1e-6, rtol=1e-6)


def test_cf_loopt_preserves_same_seed_base_initialisation():
    """Baseline and CF arms must start from identical shared weights."""
    torch.manual_seed(11)
    baseline = MarianaLM(tiny_cfg(cf_loopt=False))
    torch.manual_seed(11)
    model = MarianaLM(tiny_cfg(cf_loopt=True))
    baseline_state = baseline.state_dict()
    model_state = model.state_dict()
    assert set(baseline_state) <= set(model_state)
    for key, value in baseline_state.items():
        torch.testing.assert_close(model_state[key], value, atol=0, rtol=0)


def test_cf_loopt_preserves_same_seed_init_with_latent_thought():
    overrides = dict(use_latent=True, latent_saint=True, n_thoughts=2,
                     n_latent_symbols=8, latent_continuous_slots=1,
                     latent_block_size=1)
    torch.manual_seed(13)
    baseline = MarianaLM(tiny_cfg(cf_loopt=False, **overrides))
    torch.manual_seed(13)
    model = MarianaLM(tiny_cfg(cf_loopt=True, **overrides))
    baseline_state = baseline.state_dict()
    model_state = model.state_dict()
    for key, value in baseline_state.items():
        torch.testing.assert_close(model_state[key], value, atol=0, rtol=0)


def test_cf_loopt_keeps_cached_decode_exact():
    cfg = tiny_cfg(cf_loopt=True, max_loops=3)
    model = MarianaLM(cfg).eval()
    with torch.no_grad():
        model.cf_loopt.loop_embed.normal_(0.0, 0.02)
        model.cf_loopt.inject.normal_(0.0, 0.02)
        model.cf_loopt.gate.fill_(0.1)
        model.cf_loopt.rate_logits.normal_(0.0, 0.1)
        model.cf_loopt.mix.weight.normal_(0.0, 0.02)

    T = 10
    x = torch.randint(0, 256, (1, T))
    zeros = torch.zeros(1, T, dtype=torch.long)
    full_mask = torch.tril(torch.ones(T, T, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        full, _, _ = model(x, zeros, zeros, full_mask)
        t0 = torch.zeros(1, 4, dtype=torch.long)
        prefill_mask = torch.tril(torch.ones(4, 4, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        logits, _, extras = model(x[:, :4], t0, t0, prefill_mask, return_kv=True)
        kv = extras["kv"]
        outs = [logits[:, -1]]
        for index in range(4, T):
            ones = torch.ones(1, 1, 1, index + 1, dtype=torch.bool)
            step = torch.zeros(1, 1, dtype=torch.long)
            logits, _, extras = model(
                x[:, index : index + 1], step, step, ones,
                kv_cache=kv, return_kv=True,
            )
            kv = extras["kv"]
            outs.append(logits[:, -1])
    cached = torch.stack(outs, dim=1)
    torch.testing.assert_close(cached, full[:, 3:T], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("fast", [True, False])
def test_cf_loopt_any_depth_losses_backpropagate(fast):
    cfg = tiny_cfg(cf_loopt=True, fast_train=fast)
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (3, cfg.ctx_len + 1))
    inputs, targets, originals, times, region, mask, flex = corrupt_batch(x, cfg)
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal_mask(cfg), cfg.max_loops,
    )
    assert "cf_depth" in losses and "cf_entropy" in losses
    assert "cf_consistency" in losses
    assert "cf_exit" in losses and "cf_ponder" in losses
    assert "cf_prior" in losses
    assert torch.isfinite(losses["cf_depth"])
    assert torch.isfinite(losses["cf_entropy"])
    assert torch.isfinite(losses["cf_consistency"])
    assert torch.isfinite(losses["cf_exit"])
    assert torch.isfinite(losses["cf_ponder"])
    assert torch.isfinite(losses["cf_prior"])
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert model.cf_loopt.loop_embed.grad is not None
    assert model.cf_loopt.loop_embed.grad.abs().sum() > 0
    assert model.cf_loopt.film.grad is not None
    assert model.cf_loopt.film.grad.abs().sum() > 0
    assert model.cf_loopt.exit_head.weight.grad is not None
    assert model.cf_loopt.exit_head.weight.grad.abs().sum() > 0


def test_legacy_cf_probes_follow_the_sampled_depth():
    cfg = tiny_cfg(cf_loopt=True, fast_train=False)
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (3, cfg.ctx_len + 1))
    inputs, targets, originals, times, region, mask, flex = corrupt_batch(x, cfg)
    causal = causal_mask(cfg)
    shallow = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, 1,
    )
    assert "cf_depth" not in shallow and "cf_consistency" not in shallow
    deep = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, 2,
    )
    assert "cf_depth" in deep and "cf_consistency" in deep
    assert "cf_exit" in deep and "cf_ponder" in deep and "cf_prior" in deep
    assert torch.isfinite(deep["cf_consistency"])
    assert torch.isfinite(deep["cf_exit"]) and torch.isfinite(deep["cf_ponder"])
    assert torch.isfinite(deep["cf_prior"])
    assert "cf_exit" not in shallow and "cf_ponder" not in shallow


def test_legacy_probes_are_exact_ar_on_the_clean_prefix():
    cfg = tiny_cfg(cf_loopt=True, fast_train=False)
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    inputs, _, originals, times, region, mask, _ = corrupt_batch(x, cfg)
    zeros = torch.zeros_like(region)
    with torch.no_grad():
        _, _, hybrid = model(
            inputs, times, region, mask, n_loops=cfg.max_loops,
            return_loop_logits=True,
        )
        _, _, clean = model(
            originals, zeros, zeros, causal_mask(cfg), n_loops=cfg.max_loops,
            return_loop_logits=True,
        )
    prefix = region == 0
    assert hybrid["loop_logits"] and clean["loop_logits"]
    for hybrid_probe, clean_probe in zip(
        hybrid["loop_logits"], clean["loop_logits"]
    ):
        torch.testing.assert_close(
            hybrid_probe[prefix], clean_probe[prefix], atol=1e-5, rtol=1e-5,
        )


def test_cf_consistency_matches_the_stop_gradient_final_distribution():
    torch.manual_seed(3)
    final = torch.randn(2, 3, 5)
    targets = torch.zeros(2, 3, dtype=torch.long)
    mask = torch.ones(2, 3, dtype=torch.bool)
    matching = cf_loop_losses(
        [final.clone()], targets, mask, final_logits=final,
    )
    assert float(matching["cf_consistency"]) == pytest.approx(0.0, abs=1e-6)
    shifted = cf_loop_losses(
        [final.roll(1, dims=-1)], targets, mask, final_logits=final,
    )
    assert float(shifted["cf_consistency"]) > 0


def test_cf_consistency_validates_teacher_shape_and_vocab():
    targets = torch.zeros(2, 3, dtype=torch.long)
    mask = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="final logits must be"):
        cf_loop_losses(
            [torch.randn(2, 3, 5)], targets, mask,
            final_logits=torch.randn(2, 4, 5),
        )
    with pytest.raises(ValueError, match="share one vocabulary"):
        cf_loop_losses(
            [torch.randn(2, 3, 5)], targets, mask,
            final_logits=torch.randn(2, 3, 6),
        )


def test_cf_probe_losses_can_be_disabled_without_disabling_the_state():
    cfg = tiny_cfg(
        cf_loopt=True, w_cf_depth=0.0, w_cf_entropy=0.0, w_cf_consistency=0.0,
        w_cf_exit=0.0, w_cf_ponder=0.0, w_cf_prior=0.0,
    )
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    inputs, targets, originals, times, region, mask, flex = corrupt_batch(x, cfg)
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal_mask(cfg), cfg.max_loops,
    )
    assert not any(key.startswith("cf_") for key in losses)
    losses["total"].backward()


def test_cf_exit_losses_validate_teacher_and_shape():
    probes = [torch.randn(2, 3, 5)]
    targets = torch.zeros(2, 3, dtype=torch.long)
    mask = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="needs final_logits"):
        cf_loop_losses(probes, targets, mask, exit_logits=[torch.randn(2, 3)])
    with pytest.raises(ValueError, match="same intermediate depths"):
        cf_loop_losses(
            probes, targets, mask, final_logits=torch.randn(2, 3, 5),
            exit_logits=[torch.randn(2, 3), torch.randn(2, 3)],
        )
    with pytest.raises(ValueError, match=r"exit logits must be \(batch, time\)"):
        cf_loop_losses(
            probes, targets, mask, final_logits=torch.randn(2, 3, 5),
            exit_logits=[torch.randn(2, 3, 1)],
        )


def test_cf_ponder_counts_every_survival_path():
    targets = torch.zeros(1, 1, dtype=torch.long)
    mask = torch.ones(1, 1, dtype=torch.bool)
    final = torch.randn(1, 1, 5)
    probes = [torch.randn(1, 1, 5), torch.randn(1, 1, 5)]

    def ponder(first: float, second: float) -> float:
        exits = [torch.full((1, 1), first), torch.full((1, 1), second)]
        result = cf_loop_losses(
            probes, targets, mask, final_logits=final, exit_logits=exits,
        )
        assert torch.isfinite(result["cf_exit"])
        return float(result["cf_ponder"])

    # Halt at depth 2 with certainty, or never halt and pay the final depth.
    assert ponder(-30.0, 30.0) == pytest.approx(2.0, abs=1e-3)
    assert ponder(-30.0, -30.0) == pytest.approx(3.0, abs=1e-3)


def test_cf_prior_matches_geometric_policy_and_penalises_never_halting():
    targets = torch.zeros(1, 1, dtype=torch.long)
    mask = torch.ones(1, 1, dtype=torch.bool)
    final = torch.randn(1, 1, 5)
    probes = [torch.randn(1, 1, 5), torch.randn(1, 1, 5)]

    # q = 0.5 at every probe with lambda = 0.5 reproduces the truncated
    # geometric prior exactly: [0.5, 0.25, 0.25] over depths 1..3.
    matching = cf_loop_losses(
        probes, targets, mask, final_logits=final,
        exit_logits=[torch.zeros(1, 1), torch.zeros(1, 1)],
        prior_lambda=0.5,
    )
    assert float(matching["cf_prior"]) == pytest.approx(0.0, abs=1e-5)

    # Never halting puts all mass at depth 3, whose prior mass is 0.5**2.
    never = cf_loop_losses(
        probes, targets, mask, final_logits=final,
        exit_logits=[torch.full((1, 1), -30.0), torch.full((1, 1), -30.0)],
        prior_lambda=0.5,
    )
    assert float(never["cf_prior"]) == pytest.approx(
        -math.log(0.25), abs=1e-3,
    )

    with pytest.raises(ValueError, match="prior_lambda must be between"):
        cf_loop_losses(
            probes, targets, mask, final_logits=final,
            exit_logits=[torch.zeros(1, 1), torch.zeros(1, 1)],
            prior_lambda=1.0,
        )


def test_cf_loopt_adaptive_halting_is_eval_only_and_cache_free():
    cfg = tiny_cfg(cf_loopt=True, max_loops=3)
    model = MarianaLM(cfg).eval()
    with torch.no_grad():
        model.cf_loopt.exit_head.bias.fill_(20.0)
    x = torch.randint(0, 256, (1, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    mask = causal_mask(cfg)
    with torch.no_grad():
        full, _, full_extras = model(x, zeros, zeros, mask)
        early, _, extras = model(
            x, zeros, zeros, mask, exit_threshold=0.9, return_loop_logits=True,
        )
    assert early.shape == full.shape and torch.isfinite(early).all()
    assert not torch.allclose(early, full)
    assert 0 < len(extras["loop_logits"]) < cfg.max_loops - 1
    assert len(extras["loop_exit_logits"]) == len(extras["loop_logits"])
    assert "loop_logits" not in full_extras

    # A KV cache needs the canonical depth, so the threshold must be ignored.
    with torch.no_grad():
        cached, _, cached_extras = model(
            x, zeros, zeros, mask, return_kv=True, exit_threshold=0.9,
        )
    torch.testing.assert_close(cached, full)
    assert len(cached_extras["kv"]) == cfg.n_layers

    # Training forwards never halt, even when a threshold is supplied.
    model.train()
    with torch.no_grad():
        trained, _, trained_extras = model(
            x, zeros, zeros, mask, exit_threshold=0.9,
        )
    torch.testing.assert_close(trained, full)
    assert "loop_logits" not in trained_extras

    with pytest.raises(ValueError, match="between 0 and 1"):
        model(x, zeros, zeros, mask, exit_threshold=1.5)
    with pytest.raises(ValueError, match="requires a CF-LoopT model"):
        MarianaLM(tiny_cfg())(x, zeros, zeros, mask, exit_threshold=0.5)


def test_cf_loop_sampling_curriculum_and_full_depth_floor():
    cfg = tiny_cfg(
        cf_loopt=True, max_loops=4, loop_dropout=True,
        cf_loop_curriculum=True, cf_full_depth_prob=0.25,
    )
    rng = random.Random(0)
    early = [sample_loop_count(cfg, 0, 100, rng) for _ in range(400)]
    late = [sample_loop_count(cfg, 99, 100, rng) for _ in range(400)]
    assert set(early) <= {1, 2, 4}
    assert 4 in early, "the full-depth floor must be exercised from the first step"
    assert set(late) <= {1, 2, 3, 4}
    assert 4 in late and any(depth < 4 for depth in late)

    cfg.cf_full_depth_prob = 0.0
    early_no_floor = [sample_loop_count(cfg, 0, 100, rng) for _ in range(100)]
    assert set(early_no_floor) <= {1, 2}

    cfg.loop_dropout = False
    assert sample_loop_count(cfg, 0, 100, rng) == 4


def test_cf_loop_losses_validate_shapes_and_allow_an_empty_probe_list():
    assert cf_loop_losses([], torch.zeros(2, 3, dtype=torch.long),
                          torch.zeros(2, 3, dtype=torch.bool)) == {}
    with pytest.raises(ValueError, match="matching AR mask"):
        cf_loop_losses(
            [torch.randn(2, 3, 5)], torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 4, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="probe shape"):
        cf_loop_losses(
            [torch.randn(2, 4, 5)], torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match=r"must be \(batch, time, vocab\)"):
        cf_loop_losses(
            [torch.randn(2, 3)], torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, dtype=torch.bool),
        )


def test_cf_parameter_estimate_matches_the_module():
    cfg = tiny_cfg(cf_loopt=True, max_loops=3)
    model = MarianaLM(cfg)
    actual = sum(parameter.numel() for parameter in model.cf_loopt.parameters())
    assert actual == cf_parameter_count(cfg)


def test_cf_loopt_accepts_pre_embedded_inputs():
    cfg = tiny_cfg(cf_loopt=True)
    model = MarianaLM(cfg)
    embeds = torch.randn(1, 8, cfg.dim, requires_grad=True)
    zeros = torch.zeros(1, 8, dtype=torch.long)
    mask = torch.tril(torch.ones(8, 8, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
    logits, _, _ = model(
        input_embeds=embeds, times=zeros, region=zeros, mask=mask,
        n_loops=cfg.max_loops,
    )
    logits.sum().backward()
    assert embeds.grad is not None
    assert model.cf_loopt.inject.grad is not None


def test_cached_forwards_require_the_canonical_loop_count():
    for enabled in (False, True):
        cfg = tiny_cfg(cf_loopt=enabled)
        model = MarianaLM(cfg)
        x = torch.randint(0, 256, (1, 8))
        zeros = torch.zeros_like(x)
        mask = torch.tril(torch.ones(8, 8, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        with pytest.raises(ValueError, match="n_loops == max_loops"):
            model(x, zeros, zeros, mask, n_loops=1, return_kv=True)


def test_invalid_loop_count_and_probe_request_are_rejected():
    cfg = tiny_cfg(cf_loopt=True)
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (1, cfg.ctx_len))
    zeros = torch.zeros_like(x)
    with pytest.raises(ValueError, match="at least 1"):
        model(x, zeros, zeros, causal_mask(cfg), n_loops=0)
    with pytest.raises(ValueError, match="n_loops must be between"):
        model(x, zeros, zeros, causal_mask(cfg), n_loops=cfg.max_loops + 1)

    baseline = MarianaLM(tiny_cfg())
    with pytest.raises(ValueError, match="requires a CF-LoopT model"):
        baseline(x, zeros, zeros, causal_mask(cfg), return_loop_logits=True)


@pytest.mark.parametrize("fast", [True, False])
def test_cf_loopt_composes_with_moe_mtp_and_saint(fast):
    """The optional DRV techniques share one step without shape or key clashes."""
    cfg = tiny_cfg(
        cf_loopt=True, fast_train=fast, use_moe=True, moe_experts=2,
        moe_topk=1, grouped_moe=False, use_mtp=True, use_latent=True,
        latent_saint=True, n_thoughts=2, n_latent_symbols=8,
        latent_local_window=8, latent_continuous_slots=1, latent_block_size=1,
        latent_refine_steps=0, latent_grammar_prob=0.0,
        latent_recall_prob=0.0, latent_window_dropout=0.0,
        cf_full_depth_prob=1.0,
    )
    model = MarianaLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xb = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    losses = train_step(
        model, xb, torch.device("cpu"), cfg, Amp(torch.device("cpu")),
        causal_mask(cfg), False, 0.0, 1, True, optimizer, 0, 1,
    )
    for key in (
        "ar", "diff", "mtp", "lat", "moe_lb", "cf_depth", "cf_entropy",
        "cf_exit", "cf_ponder", "cf_prior", "total",
    ):
        assert key in losses, key
        assert torch.isfinite(losses[key]), key
    assert model.cf_loopt is not None
    assert any(name.startswith("cf_loopt.") for name in model.state_dict())
    if not fast:
        assert "moe_lb_ar" in losses
        assert torch.isfinite(losses["moe_lb_ar"])


def test_cf_loopt_training_reduces_loss():
    torch.manual_seed(0)
    cfg = tiny_cfg(cf_loopt=True, cf_full_depth_prob=1.0)
    model = MarianaLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 256, (8, cfg.ctx_len + 1))
    causal = causal_mask(cfg)
    first = last = None
    for _ in range(8):
        inputs, targets, originals, times, region, mask, flex = corrupt_batch(x, cfg)
        losses = hybrid_losses(
            model, inputs, targets, originals, times, region, mask, flex,
            cfg, causal, cfg.max_loops,
        )
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()
        first = first or float(losses["total"].detach())
        last = float(losses["total"].detach())
    assert last < first, f"CF-LoopT loss did not decrease: {first} -> {last}"


def test_cf_loopt_generation_uses_cached_decode():
    cfg = tiny_cfg(cf_loopt=True, block_size=4, n_time_buckets=16)
    model = MarianaLM(cfg).eval()
    out, _, _, _ = draft_refine_verify(
        model, b"abc", max_new_tokens=2, draft_len=2, n_steps=1,
        temperature=0.0, cfg=cfg, adaptive_draft=False,
    )
    assert isinstance(out, bytes) and out
    out_ar, _, _ = ar_generate(
        model, b"abc", max_new_tokens=2, temperature=0.0, cfg=cfg,
    )
    assert isinstance(out_ar, bytes) and out_ar


def test_cf_loopt_cli_wiring_and_defaults():
    args = parse_args([
        "train", "--fast", "--cf-loopt",
        "--w-cf-depth", "0.3", "--w-cf-entropy", "0.02",
        "--w-cf-consistency", "0.07",
        "--w-cf-exit", "0.11", "--w-cf-ponder", "0.012",
        "--w-cf-prior", "0.013", "--cf-prior-lambda", "0.7",
        "--cf-halt-threshold", "0.75",
        "--no-cf-curriculum", "--cf-full-depth-prob", "0.5",
    ])
    cfg = cfg_from_args(args)
    assert cfg.cf_loopt
    assert cfg.w_cf_depth == pytest.approx(0.3)
    assert cfg.w_cf_entropy == pytest.approx(0.02)
    assert cfg.w_cf_consistency == pytest.approx(0.07)
    assert cfg.w_cf_exit == pytest.approx(0.11)
    assert cfg.w_cf_ponder == pytest.approx(0.012)
    assert cfg.w_cf_prior == pytest.approx(0.013)
    assert cfg.cf_prior_lambda == pytest.approx(0.7)
    assert cfg.cf_halt_threshold == pytest.approx(0.75)
    assert not cfg.cf_loop_curriculum
    assert cfg.cf_full_depth_prob == pytest.approx(0.5)

    plain = cfg_from_args(parse_args(["train"]))
    assert not plain.cf_loopt
    assert plain.w_cf_depth == pytest.approx(0.2)
    assert plain.w_cf_consistency == pytest.approx(0.05)
    assert plain.w_cf_exit == pytest.approx(0.1)
    assert plain.w_cf_ponder == pytest.approx(0.01)
    assert plain.w_cf_prior == pytest.approx(0.01)
    assert plain.cf_prior_lambda == pytest.approx(0.5)
    assert plain.cf_halt_threshold == pytest.approx(0.0)
    assert not Config.from_dict({}).cf_loopt


def test_cf_loopt_rejects_non_finite_loss_weights():
    args = parse_args(["train", "--cf-loopt", "--w-cf-depth", "nan", "--steps", "1"])
    with pytest.raises(ValueError, match="finite"):
        train_model(args, cfg_from_args(args), torch.device("cpu"))
    for flag in ("--w-cf-exit", "--w-cf-ponder", "--w-cf-prior"):
        args = parse_args(["train", "--cf-loopt", flag, "nan", "--steps", "1"])
        with pytest.raises(ValueError, match="finite"):
            train_model(args, cfg_from_args(args), torch.device("cpu"))
    args = parse_args([
        "train", "--cf-loopt", "--cf-prior-lambda", "1.0", "--steps", "1",
    ])
    with pytest.raises(ValueError, match="exclusive"):
        train_model(args, cfg_from_args(args), torch.device("cpu"))
    args = parse_args([
        "train", "--cf-loopt", "--cf-halt-threshold", "1.5", "--steps", "1",
    ])
    with pytest.raises(ValueError, match="between 0 and 1"):
        train_model(args, cfg_from_args(args), torch.device("cpu"))


def test_ncm_training_rejects_cf_loopt_flags():
    from mariana.cli import _cmd_ncm_train

    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--cf-loopt"]))
    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--w-cf-depth", "0.3"]))
    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--w-cf-consistency", "0.05"]))
    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--w-cf-exit", "0.1"]))
    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--w-cf-ponder", "0.01"]))
    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--w-cf-prior", "0.01"]))
    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--cf-prior-lambda", "0.5"]))
    with pytest.raises(SystemExit, match="DRV-LM-only"):
        _cmd_ncm_train(parse_args(["train", "--ncm", "--cf-halt-threshold", "0.5"]))


def test_cf_loopt_warm_starts_from_a_base_checkpoint(tmp_path):
    cfg = tiny_cfg(cf_loopt=False, fast_train=True, cf_loop_curriculum=False)
    torch.manual_seed(0)
    base_model = MarianaLM(cfg)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=1e-3)
    base_path = tmp_path / "base.pt"
    save_checkpoint(
        base_path, base_model, optimizer, cfg, 0, Amp(torch.device("cpu")), False
    )
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(bytes(range(100)) * 20)
    output = tmp_path / "cf.pt"
    args = parse_args([
        "train", "--fast", "--cf-loopt",
        "--init-from", str(base_path), "--checkpoint", str(output),
        "--data", str(corpus), "--steps", "1", "--batch", "2",
        "--eval-every", "200", "--no-gen", "--device", "cpu",
    ])
    cmd_train(args)
    saved = torch.load(output, weights_only=False)
    assert saved["cfg"]["cf_loopt"] is True
    assert any(key.startswith("cf_loopt.") for key in saved["model"])


def test_cf_loopt_resumes_its_own_checkpoint(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(bytes(range(100)) * 20)
    checkpoint = tmp_path / "cf.pt"
    common = [
        "train", "--fast", "--cf-loopt", "--data", str(corpus),
        "--checkpoint", str(checkpoint), "--batch", "2", "--ctx", "16",
        "--dim", "32", "--heads", "4", "--n-pre", "1", "--n-core", "1",
        "--n-post", "1", "--loops", "2", "--block-size", "8",
        "--eval-every", "200", "--no-gen", "--device", "cpu",
    ]
    first = parse_args(common + ["--steps", "1"])
    cmd_train(first)
    with pytest.raises(SystemExit, match="max_loops=2"):
        cmd_train(parse_args(common + ["--steps", "2", "--resume", "--loops", "3"]))
    second = parse_args(common + ["--steps", "2", "--resume"])
    cmd_train(second)
    saved = torch.load(checkpoint, weights_only=False)
    assert saved["step"] == 2
    assert saved["cfg"]["cf_loopt"] is True
    assert any(key.startswith("cf_loopt.") for key in saved["model"])


def test_cf_loopt_resume_migrates_pre_film_checkpoint(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(bytes(range(100)) * 20)
    checkpoint = tmp_path / "cf.pt"
    common = [
        "train", "--fast", "--cf-loopt", "--data", str(corpus),
        "--checkpoint", str(checkpoint), "--batch", "2", "--ctx", "16",
        "--dim", "32", "--heads", "4", "--n-pre", "1", "--n-core", "1",
        "--n-post", "1", "--loops", "2", "--block-size", "8",
        "--eval-every", "200", "--no-gen", "--device", "cpu",
    ]
    cmd_train(parse_args(common + ["--steps", "1"]))

    saved = torch.load(checkpoint, weights_only=False)
    removed = [
        key for key in saved["model"]
        if key.startswith(("cf_loopt.film", "cf_loopt.exit_head."))
    ]
    assert removed
    for key in removed:
        del saved["model"][key]
    saved.pop("optimizer", None)
    torch.save(saved, checkpoint)

    cmd_train(parse_args(common + ["--steps", "2", "--resume"]))
    upgraded = torch.load(checkpoint, weights_only=False)
    assert upgraded["step"] == 2
    assert "cf_loopt.film" in upgraded["model"]
    assert "cf_loopt.exit_head.weight" in upgraded["model"]
    film = upgraded["model"]["cf_loopt.film"]
    assert film.shape == (2, 64) and torch.isfinite(film).all()


def test_cf_loopt_resume_rejects_unrelated_missing_keys(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(bytes(range(100)) * 20)
    checkpoint = tmp_path / "cf.pt"
    common = [
        "train", "--fast", "--cf-loopt", "--data", str(corpus),
        "--checkpoint", str(checkpoint), "--batch", "2", "--ctx", "16",
        "--dim", "32", "--heads", "4", "--n-pre", "1", "--n-core", "1",
        "--n-post", "1", "--loops", "2", "--block-size", "8",
        "--eval-every", "200", "--no-gen", "--device", "cpu",
    ]
    cmd_train(parse_args(common + ["--steps", "1"]))

    saved = torch.load(checkpoint, weights_only=False)
    del saved["model"]["cf_loopt.loop_embed"]
    torch.save(saved, checkpoint)

    with pytest.raises(ValueError, match="does not match the current model"):
        cmd_train(parse_args(common + ["--steps", "2", "--resume"]))
